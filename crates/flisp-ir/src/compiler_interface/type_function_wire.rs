use super::{check_depth, check_type_function_id, spend, Decoder, Encoder, WireResult};
use crate::{TypeConstExpr, TypeConstExprKind, TypeConstOp, TypeExpr, TypeFunctionDef, TypeFunctionParam, TypeParamKind};
use flisp_common::{Span, SymbolId};
use std::collections::HashMap;

const PARAM_KINDS: &[TypeParamKind] = &[TypeParamKind::Type, TypeParamKind::I64, TypeParamKind::Bool];
const CONST_OPS: &[TypeConstOp] = {
    use TypeConstOp::*;
    &[Add, Sub, Mul, Div, Rem, Eq, Ne, Lt, Le, Gt, Ge, Not, And, Or]
};
const LOCAL_PREFIX: &str = "\0.fli-type-local:";

type ConstBindings = Vec<(SymbolId, TypeConstExpr)>;

#[derive(Clone, Copy, PartialEq, Eq)]
enum LocalKind {
    Type,
    Value,
}

impl From<TypeParamKind> for LocalKind {
    fn from(kind: TypeParamKind) -> Self {
        match kind {
            TypeParamKind::Type => Self::Type,
            TypeParamKind::I64 | TypeParamKind::Bool => Self::Value,
        }
    }
}

#[derive(Default)]
struct EncoderLocals {
    next: usize,
    active: HashMap<SymbolId, (usize, LocalKind)>,
}

impl EncoderLocals {
    fn bind_unique(&mut self, name: SymbolId, kind: LocalKind) -> WireResult<()> {
        if self.active.insert(name, (self.next, kind)).is_some() {
            return Err("duplicate local binding key in interface type function".into());
        }
        self.next += 1;
        Ok(())
    }

    fn bind_shadowing(&mut self, name: SymbolId, kind: LocalKind) -> Option<(usize, LocalKind)> {
        let prev = self.active.insert(name, (self.next, kind));
        self.next += 1;
        prev
    }

    fn restore(&mut self, saved: Vec<(SymbolId, Option<(usize, LocalKind)>)>) {
        for (name, prev) in saved.into_iter().rev() {
            match prev {
                Some(entry) => {
                    self.active.insert(name, entry);
                }
                None => {
                    self.active.remove(&name);
                }
            }
        }
    }
}

// Ordinals increase throughout a function, including after a scope has ended.
// Retain holes to distinguish expired references from references in scope.
type DecoderLocals = Vec<Option<(SymbolId, LocalKind)>>;

fn check_local_kind(actual: LocalKind, expected: LocalKind) -> WireResult<()> {
    if actual != expected {
        return Err("wrong local reference kind in interface type function".into());
    }
    Ok(())
}

fn const_op_arity(op: TypeConstOp) -> usize {
    if op == TypeConstOp::Not { 1 } else { 2 }
}

impl Encoder<'_> {
    pub(super) fn type_function(&mut self, def: &TypeFunctionDef) -> WireResult<()> {
        let mut locals = EncoderLocals::default();
        self.symbol(def.name)?;
        self.list(&def.params, |out, param| {
            locals.bind_unique(param.name, param.kind.into())?;
            out.discriminant(PARAM_KINDS, &param.kind)
        })?;
        self.type_expr(&def.body, &mut locals, 0)
    }

    fn type_expr(&mut self, expr: &TypeExpr, locals: &mut EncoderLocals, depth: usize) -> WireResult<()> {
        check_depth(depth)?;
        spend(&mut self.remaining, 1)?;
        let next = depth + 1;
        match expr {
            TypeExpr::Named(name, _) => match locals.active.get(name) {
                Some(&(index, kind)) => {
                    check_local_kind(kind, LocalKind::Type)?;
                    self.tag(1);
                    self.index(index)
                }
                None => {
                    self.tag(0);
                    self.literal_type_name(*name)
                }
            },
            TypeExpr::Nominal(id, _) => {
                if id.0 as usize >= self.types.len() {
                    return Err("invalid interface nominal ID".into());
                }
                self.tag(2);
                self.word(id.0);
                Ok(())
            }
            TypeExpr::TypeFn(index, _) => {
                check_type_function_id(*index, self.type_function_count)?;
                self.tag(3);
                self.index(*index)
            }
            TypeExpr::App(head, args, _) => {
                self.tag(4);
                self.type_expr(head, locals, next)?;
                self.list(args, |out, arg| out.type_expr(arg, locals, next))
            }
            TypeExpr::Value(value) => {
                self.tag(5);
                self.const_expr(value, locals, next)
            }
            TypeExpr::If { condition, then_ty, else_ty, .. } => {
                self.tag(6);
                self.const_expr(condition, locals, next)?;
                self.type_expr(then_ty, locals, next)?;
                self.type_expr(else_ty, locals, next)
            }
            TypeExpr::Let { bindings, body, .. } => {
                self.tag(7);
                let saved = self.const_bindings(bindings, locals, next)?;
                self.type_expr(body, locals, next)?;
                locals.restore(saved);
                Ok(())
            }
            TypeExpr::Fn { params, arity, rest, ret, effects, .. } => {
                self.tag(8);
                self.list(params, |out, param| out.type_expr(param, locals, next))?;
                self.arity(params.len(), arity)?;
                self.flag(rest.is_some());
                if let Some(rest) = rest {
                    self.type_expr(rest, locals, next)?;
                }
                self.type_expr(ret, locals, next)?;
                self.flag(effects.is_some());
                if let Some(effects) = effects {
                    self.effects(effects.concrete)?;
                    self.list(&effects.vars, |out, var| out.symbol(*var))?;
                }
                Ok(())
            }
            TypeExpr::Qualified { module, name, .. } => {
                // In a lazy branch this may survive solely for a diagnostic
                // when selected. Qualified expressions never consult ambient scopes.
                self.tag(9);
                self.symbol(*module)?;
                self.symbol(*name)
            }
        }
    }

    fn literal_type_name(&mut self, name: SymbolId) -> WireResult<()> {
        if name.0 as usize >= self.syms.len() {
            return Err("invalid symbol in interface declaration".into());
        }
        let name = self.syms.resolve(name);
        check_literal_type_name(name)?;
        self.name(name)
    }

    fn const_expr(&mut self, expr: &TypeConstExpr, locals: &mut EncoderLocals, depth: usize) -> WireResult<()> {
        check_depth(depth)?;
        spend(&mut self.remaining, 1)?;
        let next = depth + 1;
        use TypeConstExprKind::*;
        match &expr.kind {
            Int(value) => {
                self.tag(0);
                self.bytes.extend_from_slice(&value.to_le_bytes());
            }
            Bool(value) => {
                self.tag(1);
                self.flag(*value);
            }
            Var(name) => {
                self.tag(2);
                let &(index, kind) = locals.active.get(name).ok_or("unbound local reference in interface type function")?;
                check_local_kind(kind, LocalKind::Value)?;
                self.index(index)?;
            }
            Op(op, args) => {
                self.tag(3);
                self.discriminant(CONST_OPS, op)?;
                if args.len() != const_op_arity(*op) {
                    return Err("invalid interface compile-time operation arity".into());
                }
                for arg in args {
                    self.const_expr(arg, locals, next)?;
                }
            }
            If(condition, yes, no) => {
                self.tag(4);
                self.const_expr(condition, locals, next)?;
                self.const_expr(yes, locals, next)?;
                self.const_expr(no, locals, next)?;
            }
            Let(bindings, body) => {
                self.tag(5);
                let saved = self.const_bindings(bindings, locals, next)?;
                self.const_expr(body, locals, next)?;
                locals.restore(saved);
            }
        }
        Ok(())
    }

    fn const_bindings(
        &mut self,
        bindings: &[(SymbolId, TypeConstExpr)],
        locals: &mut EncoderLocals,
        depth: usize,
    ) -> WireResult<Vec<(SymbolId, Option<(usize, LocalKind)>)>> {
        // Parallel let: none of the new bindings are in scope in any RHS,
        // while shadowing an outer parameter or outer let binding is allowed.
        self.list(bindings, |out, (_, rhs)| out.const_expr(rhs, locals, depth))?;
        let mut seen = std::collections::HashSet::with_capacity(bindings.len());
        let mut saved = Vec::with_capacity(bindings.len());
        for (name, _) in bindings {
            if !seen.insert(*name) {
                return Err("duplicate local binding key in interface type function".into());
            }
            saved.push((*name, locals.bind_shadowing(*name, LocalKind::Value)));
        }
        Ok(saved)
    }
}

impl Decoder<'_, '_> {
    pub(super) fn type_function(&mut self) -> WireResult<TypeFunctionDef> {
        let mut locals = Vec::new();
        let name = self.symbol()?;
        let params = self.list(1, |input| {
            let kind = input.discriminant(PARAM_KINDS)?;
            let name = input.fresh_local();
            locals.push(Some((name, kind.into())));
            Ok(TypeFunctionParam { name, kind })
        })?;
        let body = self.type_expr(&mut locals, 0)?;
        Ok(TypeFunctionDef { name, params, body, span: Span::DUMMY })
    }

    fn fresh_local(&mut self) -> SymbolId {
        let mut name = format!("{LOCAL_PREFIX}{}", self.syms.len());
        while self.syms.lookup(&name).is_some() {
            name.push(' ');
        }
        self.syms.intern(&name)
    }

    fn local(&mut self, locals: &DecoderLocals, kind: LocalKind) -> WireResult<SymbolId> {
        let index = self.index()?;
        let &(symbol, actual) = locals.get(index).and_then(Option::as_ref)
            .ok_or("unbound local reference in interface type function")?;
        check_local_kind(actual, kind)?;
        Ok(symbol)
    }

    fn type_expr(&mut self, locals: &mut DecoderLocals, depth: usize) -> WireResult<TypeExpr> {
        check_depth(depth)?;
        spend(&mut self.remaining, 1)?;
        let next = depth + 1;
        let span = Span::DUMMY;
        Ok(match self.tag()? {
            0 => {
                let name = self.name()?;
                check_literal_type_name(name)?;
                TypeExpr::Named(self.syms.intern(name), span)
            }
            1 => TypeExpr::Named(self.local(locals, LocalKind::Type)?, span),
            2 => TypeExpr::Nominal(self.type_id()?, span),
            3 => {
                let index = self.index()?;
                check_type_function_id(index, self.type_function_count)?;
                TypeExpr::TypeFn(index, span)
            }
            4 => {
                let head = Box::new(self.type_expr(locals, next)?);
                let args = self.list(1, |input| input.type_expr(locals, next))?;
                TypeExpr::App(head, args, span)
            }
            5 => TypeExpr::Value(self.const_expr(locals, next)?),
            6 => TypeExpr::If {
                condition: self.const_expr(locals, next)?,
                then_ty: Box::new(self.type_expr(locals, next)?),
                else_ty: Box::new(self.type_expr(locals, next)?),
                span,
            },
            7 => {
                let (bindings, start) = self.const_bindings(locals, next)?;
                let body = Box::new(self.type_expr(locals, next)?);
                locals[start..start + bindings.len()].fill(None);
                TypeExpr::Let { bindings, body, span }
            }
            8 => {
                let params = self.list(1, |input| input.type_expr(locals, next))?;
                let arity = self.arity(params.len())?;
                let rest = if self.flag()? { Some(Box::new(self.type_expr(locals, next)?)) } else { None };
                let ret = Box::new(self.type_expr(locals, next)?);
                let effects = if self.flag()? {
                    let concrete = self.effects()?;
                    let vars = self.list(1, |input| input.symbol())?;
                    Some(crate::EffectRowExpr { concrete, vars })
                } else {
                    None
                };
                TypeExpr::Fn { params, arity, rest, ret, effects, span }
            }
            9 => TypeExpr::Qualified { module: self.symbol()?, name: self.symbol()?, span },
            tag => return Err(format!("invalid .fli type expression tag {tag}")),
        })
    }

    fn const_expr(&mut self, locals: &mut DecoderLocals, depth: usize) -> WireResult<TypeConstExpr> {
        check_depth(depth)?;
        spend(&mut self.remaining, 1)?;
        let next = depth + 1;
        use TypeConstExprKind::*;
        let kind = match self.tag()? {
            0 => {
                let (bytes, _) = self.data[self.cursor..].split_first_chunk::<8>().ok_or("truncated .fli compile-time integer")?;
                self.cursor += 8;
                Int(i64::from_le_bytes(*bytes))
            }
            1 => Bool(self.flag()?),
            2 => Var(self.local(locals, LocalKind::Value)?),
            3 => {
                let op = self.discriminant(CONST_OPS)?;
                Op(op, self.collect(const_op_arity(op), |input| input.const_expr(locals, next))?)
            }
            4 => If(
                Box::new(self.const_expr(locals, next)?),
                Box::new(self.const_expr(locals, next)?),
                Box::new(self.const_expr(locals, next)?),
            ),
            5 => {
                let (bindings, start) = self.const_bindings(locals, next)?;
                let body = Box::new(self.const_expr(locals, next)?);
                locals[start..start + bindings.len()].fill(None);
                Let(bindings, body)
            }
            tag => return Err(format!("invalid .fli compile-time expression tag {tag}")),
        };
        Ok(TypeConstExpr { kind, span: Span::DUMMY })
    }

    fn const_bindings(&mut self, locals: &mut DecoderLocals, depth: usize) -> WireResult<(ConstBindings, usize)> {
        let bindings = self.list(1, |input| {
            let rhs = input.const_expr(locals, depth)?;
            Ok((input.fresh_local(), rhs))
        })?;
        let start = locals.len();
        locals.extend(bindings.iter().map(|&(name, _)| Some((name, LocalKind::Value))));
        Ok((bindings, start))
    }
}

fn check_literal_type_name(name: &str) -> WireResult<()> {
    // Literal names must never forge a local reference by spelling its key.
    if name.starts_with(LOCAL_PREFIX) {
        return Err("invalid literal type name in interface type function".into());
    }
    Ok(())
}
