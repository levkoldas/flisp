use crate::{
    FloatWidth, HandleKind, IntWidth, Type, TypeConstExpr, TypeConstExprKind, TypeConstOp, TypeDef, TypeExpr,
    TypeFunctionDef, TypeFunctionParam, TypeParamKind, native_element_stride,
};
use flisp_common::{Diagnostic, DiagnosticBag, EffectRow, EffectSet, Span, SymbolId, SymbolInterner};
use std::collections::HashMap;

const MAX_EXPANSION_DEPTH: usize = 128;
const MAX_EXPANSION_WORK: usize = 32_768;
// Packed arrays use two header words and at most seven bytes of tail padding.
pub(crate) const MAX_ARRAY_PAYLOAD_BYTES: u64 = i64::MAX as u64 - 16 - 7;

type Result<T, E = Diagnostic> = std::result::Result<T, E>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Value {
    Int(i64),
    Bool(bool),
}

impl Value {
    fn int(self, span: Span) -> Result<i64> {
        match self {
            Self::Int(n) => Ok(n),
            Self::Bool(_) => Err(error(span, "expected an I64 compile-time value, found Bool")),
        }
    }

    fn boolean(self, span: Span) -> Result<bool> {
        match self {
            Self::Bool(b) => Ok(b),
            Self::Int(_) => Err(error(span, "expected a Bool compile-time value, found I64")),
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
enum Argument {
    Type(Type),
    Value(Value),
}

struct CachedType {
    ty: Type,
    shape: TypeShape,
}

/// Memoize applications by declaration identity and normalized arguments, with
/// an in-progress entry for cycle detection. The owner scopes this cache to one
/// declaration graph (including its type and inference variable identities).
/// Hash-table lookup is expected constant time aside from hashing the key;
/// storage is proportional to the distinct argument and result trees.
/// https://rustc-dev-guide.rust-lang.org/query.html
#[derive(Default)]
pub struct TypeResolutionCache {
    applications: HashMap<usize, HashMap<Vec<Argument>, Option<CachedType>>>,
}

impl TypeResolutionCache {
    pub fn resolve(
        &mut self,
        expr: &TypeExpr,
        params: &[(SymbolId, Type)],
        defs: &[TypeDef],
        functions: &[TypeFunctionDef],
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Type {
        let mut resolver = Resolver { defs, functions, syms, cache: self, work: MAX_EXPANSION_WORK };
        let env = Bindings { ordinary_types: params, params: &[], args: &[], locals: None };
        match resolver.resolve_type(expr, env, 0) {
            Ok(ty) => ty,
            Err(diagnostic) => {
                diags.push(diagnostic);
                Type::Any
            }
        }
    }
}

struct Resolver<'a> {
    defs: &'a [TypeDef],
    functions: &'a [TypeFunctionDef],
    syms: &'a SymbolInterner,
    cache: &'a mut TypeResolutionCache,
    work: usize,
}

#[derive(Clone, Copy)]
struct Bindings<'a> {
    ordinary_types: &'a [(SymbolId, Type)],
    params: &'a [TypeFunctionParam],
    args: &'a [Argument],
    locals: Option<&'a ConstScope<'a>>,
}

struct ConstScope<'a> {
    bindings: &'a [(SymbolId, Value)],
    parent: Option<&'a ConstScope<'a>>,
}

impl Bindings<'_> {
    fn argument(&self, name: SymbolId) -> Option<&Argument> {
        self.params.iter().zip(self.args).find_map(|(param, arg)| (param.name == name).then_some(arg))
    }

    fn value(&self, name: SymbolId) -> Option<Value> {
        let mut scope = self.locals;
        while let Some(current) = scope {
            if let Some((_, value)) = current.bindings.iter().find(|(sym, _)| *sym == name) {
                return Some(*value);
            }
            scope = current.parent;
        }
        match self.argument(name) {
            Some(Argument::Value(value)) => Some(*value),
            _ => None,
        }
    }
}

impl Resolver<'_> {
    fn step(&mut self, depth: usize, span: Span) -> Result<()> {
        if depth >= MAX_EXPANSION_DEPTH {
            return Err(error(span, "type computation exceeded the expansion depth limit"));
        }
        charge(&mut self.work, 1, span)
    }

    fn resolve_type(&mut self, expr: &TypeExpr, env: Bindings<'_>, depth: usize) -> Result<Type> {
        let span = expr.span();
        self.step(depth, span)?;
        let next = depth + 1;
        match expr {
            TypeExpr::Fn { params, arity, rest, ret, effects, .. } => Ok(Type::Fn {
                params: self.resolve_types(params, env, next)?,
                arity: arity.clone(),
                rest: rest.as_ref().map(|ty| self.resolve_type(ty, env, next).map(Box::new)).transpose()?,
                ret: Box::new(self.resolve_type(ret, env, next)?),
                effects: effects.as_ref().map_or_else(|| EffectRow::concrete(EffectSet::TOP), |r| r.to_effect_row()),
            }),
            TypeExpr::If { condition, then_ty, else_ty, .. } => {
                let condition_value = self.eval_value(condition, env, next)?.boolean(condition.span)?;
                self.resolve_type(if condition_value { then_ty } else { else_ty }, env, next)
            }
            TypeExpr::Let { bindings, body, .. } => {
                let bindings = self.eval_bindings(bindings, env, next)?;
                let scope = ConstScope { bindings: &bindings, parent: env.locals };
                self.resolve_type(body, Bindings { locals: Some(&scope), ..env }, next)
            }
            TypeExpr::App(head, args, _) => self.apply(head, args, env, next),
            TypeExpr::Value(_) => Err(error(span, "expected a type, found a compile-time value")),
            head => self.apply(head, &[], env, next),
        }
    }

    fn resolve_types(&mut self, exprs: &[TypeExpr], env: Bindings<'_>, depth: usize) -> Result<Vec<Type>> {
        exprs.iter().map(|expr| self.resolve_type(expr, env, depth)).collect()
    }

    fn apply(&mut self, head: &TypeExpr, args: &[TypeExpr], env: Bindings<'_>, depth: usize) -> Result<Type> {
        let span = head.span();
        match head {
            TypeExpr::Nominal(id, _) => {
                let def = &self.defs[id.0 as usize];
                arity(self.syms.resolve(def.name), def.type_params.len(), args.len(), span)?;
                Ok(Type::Named { def: *id, args: self.resolve_types(args, env, depth)? })
            }
            TypeExpr::TypeFn(id, _) => self.apply_function(*id, args, env, depth, span),
            TypeExpr::Named(name, _) => {
                let spelling = self.syms.resolve(*name);
                if let Some(ty) = env.ordinary_types.iter().find_map(|(n, ty)| (*n == *name).then_some(ty)) {
                    arity(spelling, 0, args.len(), span)?;
                    return self.copy_type_at(ty, depth, span);
                }
                if let Some(arg) = env.argument(*name) {
                    arity(spelling, 0, args.len(), span)?;
                    return match arg {
                        Argument::Type(ty) => self.copy_type_at(ty, depth, span),
                        Argument::Value(_) => Err(error(span, format!("`{spelling}` is a value, not a type"))),
                    };
                }
                if let Some(ty) = primitive(spelling) {
                    arity(spelling, 0, args.len(), span)?;
                    return Ok(ty);
                }
                if spelling == "Array" {
                    arity(spelling, 2, args.len(), span)?;
                    let elem = self.resolve_type(&args[0], env, depth)?;
                    let len_expr = &args[1];
                    let len = self.value_argument(len_expr, env, depth)?.int(len_expr.span())?;
                    let len = u64::try_from(len).map_err(|_| error(len_expr.span(), "array length must not be negative"))?;
                    let stride = u64::from(native_element_stride(&elem));
                    if len > MAX_ARRAY_PAYLOAD_BYTES / stride {
                        return Err(error(len_expr.span(), "array length exceeds the native object size limit"));
                    }
                    return Ok(Type::Array { elem: Box::new(elem), len });
                }
                let constructor: fn(Box<Type>) -> Type = match spelling {
                    "Cell" => Type::Cell,
                    "Buffer" => Type::Buffer,
                    "Slice" => Type::Slice,
                    "ReadSlice" => Type::ReadSlice,
                    "FrozenBuffer" => Type::FrozenBuffer,
                    "Continuation" => Type::Continuation,
                    "Channel" => Type::Channel,
                    "Task" => Type::Task,
                    _ => return Err(error(span, format!("unknown type `{spelling}`"))),
                };
                arity(spelling, 1, args.len(), span)?;
                Ok(constructor(Box::new(self.resolve_type(&args[0], env, depth)?)))
            }
            TypeExpr::Qualified { module, name, .. } => Err(error(span, format!(
                "unknown type `{}::{}`", self.syms.resolve(*module), self.syms.resolve(*name),
            ))),
            _ => Err(error(span, "invalid type application head")),
        }
    }

    fn apply_function(
        &mut self, id: usize, exprs: &[TypeExpr], env: Bindings<'_>, depth: usize, span: Span,
    ) -> Result<Type> {
        let functions = self.functions;
        let def = &functions[id];
        let name = self.syms.resolve(def.name);
        arity(name, def.params.len(), exprs.len(), span)?;
        let mut args = Vec::with_capacity(exprs.len());
        for (param, expr) in def.params.iter().zip(exprs) {
            args.push(match param.kind {
                TypeParamKind::Type => Argument::Type(self.resolve_type(expr, env, depth)?),
                TypeParamKind::I64 => Argument::Value(Value::Int(self.value_argument(expr, env, depth)?.int(expr.span())?)),
                TypeParamKind::Bool => Argument::Value(Value::Bool(self.value_argument(expr, env, depth)?.boolean(expr.span())?)),
            });
        }
        let entries = self.cache.applications.entry(id).or_default();
        if let Some(entry) = entries.get(&args) {
            let entry = entry.as_ref().ok_or_else(|| error(span, format!("cyclic type computation `{name}`")))?;
            entry.shape.charge(&mut self.work, depth, span)?;
            return Ok(entry.ty.clone());
        }
        // Cache hits and insertion charge for copying type trees, so memoization
        // cannot hide exponential output growth behind a small step count.
        for arg in &args {
            if let Argument::Type(ty) = arg {
                TypeShape::of(ty).charge(&mut self.work, depth, span)?;
            }
        }
        entries.insert(args.clone(), None);
        let bindings = Bindings { ordinary_types: &[], params: &def.params, args: &args, locals: None };
        let result = self.resolve_type(&def.body, bindings, depth).and_then(|ty| {
            let shape = TypeShape::of(&ty);
            shape.charge(&mut self.work, depth, span)?;
            Ok((ty, shape))
        });
        let entries = self.cache.applications.get_mut(&id).unwrap();
        match result {
            Ok((ty, shape)) => {
                *entries.get_mut(&args).unwrap() = Some(CachedType { ty: ty.clone(), shape });
                Ok(ty)
            }
            Err(err) => {
                entries.remove(&args);
                Err(err)
            }
        }
    }

    fn copy_type_at(&mut self, ty: &Type, depth: usize, span: Span) -> Result<Type> {
        TypeShape::of(ty).charge(&mut self.work, depth, span)?;
        Ok(ty.clone())
    }

    fn value_argument(&mut self, expr: &TypeExpr, env: Bindings<'_>, depth: usize) -> Result<Value> {
        match expr {
            TypeExpr::Value(value) => self.eval_value(value, env, depth),
            _ => Err(error(expr.span(), "expected a compile-time value argument, found a type")),
        }
    }

    fn eval_bindings(&mut self, bindings: &[(SymbolId, TypeConstExpr)], env: Bindings<'_>, depth: usize) -> Result<Vec<(SymbolId, Value)>> {
        bindings.iter().map(|(name, init)| Ok((*name, self.eval_value(init, env, depth)?))).collect()
    }

    fn eval_value(&mut self, expr: &TypeConstExpr, env: Bindings<'_>, depth: usize) -> Result<Value> {
        use TypeConstExprKind::*;
        self.step(depth, expr.span)?;
        let next = depth + 1;
        match &expr.kind {
            Int(value) => Ok(Value::Int(*value)),
            Bool(value) => Ok(Value::Bool(*value)),
            Var(name) => env.value(*name).ok_or_else(|| error(expr.span, format!(
                "`{}` is not a compile-time value binding", self.syms.resolve(*name),
            ))),
            If(test, yes, no) => {
                let value = self.eval_value(test, env, next)?.boolean(test.span)?;
                self.eval_value(if value { yes } else { no }, env, next)
            }
            Let(bindings, body) => {
                let bindings = self.eval_bindings(bindings, env, next)?;
                let scope = ConstScope { bindings: &bindings, parent: env.locals };
                self.eval_value(body, Bindings { locals: Some(&scope), ..env }, next)
            }
            Op(op, args) => self.eval_op(*op, args, env, next, expr.span),
        }
    }

    fn eval_op(&mut self, op: TypeConstOp, args: &[TypeConstExpr], env: Bindings<'_>, depth: usize, span: Span) -> Result<Value> {
        use TypeConstOp::*;
        if let (Not, [arg]) = (op, args) {
            return Ok(Value::Bool(!self.eval_value(arg, env, depth)?.boolean(arg.span)?));
        }
        let [lhs, rhs] = args else {
            return Err(error(span, "invalid arity in compile-time operation"));
        };
        let left = self.eval_value(lhs, env, depth)?;
        if matches!(op, And | Or) {
            let left = left.boolean(lhs.span)?;
            if left == (op == Or) {
                return Ok(Value::Bool(left));
            }
            return Ok(Value::Bool(self.eval_value(rhs, env, depth)?.boolean(rhs.span)?));
        }
        let right = self.eval_value(rhs, env, depth)?;
        if matches!(op, Eq | Ne) {
            if std::mem::discriminant(&left) != std::mem::discriminant(&right) {
                return Err(error(span, "compile-time equality requires operands of the same kind"));
            }
            return Ok(Value::Bool((left == right) == (op == Eq)));
        }
        let (a, b) = (left.int(lhs.span)?, right.int(rhs.span)?);
        let result = match op {
            Add => a.checked_add(b),
            Sub => a.checked_sub(b),
            Mul => a.checked_mul(b),
            Div | Rem if b == 0 => return Err(error(rhs.span, "division by zero in type computation")),
            Div => a.checked_div(b),
            Rem => a.checked_rem(b),
            Lt => return Ok(Value::Bool(a < b)),
            Le => return Ok(Value::Bool(a <= b)),
            Gt => return Ok(Value::Bool(a > b)),
            Ge => return Ok(Value::Bool(a >= b)),
            Not | And | Or | Eq | Ne => unreachable!("operation handled by kind"),
        };
        result.map(Value::Int).ok_or_else(|| error(span, "I64 overflow in type computation"))
    }
}

fn charge(work: &mut usize, cost: usize, span: Span) -> Result<()> {
    *work = work.checked_sub(cost).ok_or_else(|| error(span, "type computation exceeded the expansion work limit"))?;
    Ok(())
}

fn arity(name: &str, count: usize, supplied: usize, span: Span) -> Result<()> {
    if count == supplied {
        Ok(())
    } else {
        Err(error(span, format!("type `{name}` expects {count} type argument(s), got {supplied}")))
    }
}

fn error(span: Span, message: impl Into<String>) -> Diagnostic {
    Diagnostic::error(message).with_code("E0205").with_span(span, "")
}

struct TypeShape {
    nodes: usize,
    height: usize,
}

impl TypeShape {
    fn of(ty: &Type) -> Self {
        let mut shape = Self { nodes: 1, height: 1 };
        let mut child = |ty: &Type| {
            let subtree = Self::of(ty);
            shape.nodes += subtree.nodes;
            shape.height = shape.height.max(1 + subtree.height);
        };
        match ty {
            Type::Cell(elem) | Type::Buffer(elem) | Type::Array { elem, .. } | Type::Slice(elem)
            | Type::ReadSlice(elem) | Type::FrozenBuffer(elem) | Type::ScratchSlice { elem, .. }
            | Type::Continuation(elem) | Type::Channel(elem) | Type::Task(elem) => child(elem),
            Type::Named { args, .. } => args.iter().for_each(&mut child),
            Type::Fn { params, rest, ret, .. } => {
                params.iter().for_each(&mut child);
                if let Some(rest) = rest {
                    child(rest);
                }
                child(ret);
            }
            _ => {}
        }
        shape
    }

    fn charge(&self, work: &mut usize, depth: usize, span: Span) -> Result<()> {
        if depth + self.height > MAX_EXPANSION_DEPTH {
            return Err(error(span, "type computation exceeded the expansion depth limit"));
        }
        charge(work, self.nodes, span)
    }
}

fn primitive(name: &str) -> Option<Type> {
    Some(match name {
        "Unit" => Type::Unit,
        "Bool" => Type::Bool,
        "Never" => Type::Never,
        "Char" => Type::Char,
        "I8" => Type::Int(IntWidth::I8),
        "I16" => Type::Int(IntWidth::I16),
        "I32" => Type::Int(IntWidth::I32),
        "I64" => Type::Int(IntWidth::I64),
        "U8" => Type::Int(IntWidth::U8),
        "U16" => Type::Int(IntWidth::U16),
        "U32" => Type::Int(IntWidth::U32),
        "U64" => Type::Int(IntWidth::U64),
        "ISize" => Type::Int(IntWidth::ISize),
        "USize" => Type::Int(IntWidth::USize),
        "F32" => Type::Float(FloatWidth::F32),
        "F64" => Type::Float(FloatWidth::F64),
        "BigInt" => Type::BigInt,
        "String" => Type::String,
        "Symbol" => Type::Symbol,
        "Datum" => Type::Datum,
        "Syntax" => Type::Syntax,
        "Any" => Type::Any,
        "Environment" => Type::Environment,
        "Operative" => Type::Operative,
        "TaskScope" => Type::TaskScope,
        "FileHandle" => Type::Handle(HandleKind::File),
        "TcpListener" => Type::Handle(HandleKind::TcpListener),
        "TcpStream" => Type::Handle(HandleKind::TcpStream),
        "ProcessHandle" => Type::Handle(HandleKind::Process),
        _ => return None,
    })
}
