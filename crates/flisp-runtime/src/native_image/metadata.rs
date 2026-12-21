use flisp_common::{BigInt, EffectRow, EffectSet, EffectVarId, FileId, Fingerprint, OriginId, Span, SymbolId};
use flisp_ir::{
    BindingId, EffectRowExpr, FieldDef, FloatWidth, FnArity, HandleKind, IntWidth, ProtocolDef,
    ProtocolId, ProtocolImpl, ProtocolMethodDef, RecordDef, RegionId, SumDef, Type, TypeConstExpr,
    TypeConstExprKind, TypeConstOp, TypeDef, TypeDefKind, TypeExpr, TypeFunctionDef,
    TypeFunctionParam, TypeId, TypeParamKind, TypeVarId, VariantDef,
};
use flisp_syntax::{Datum, FloatSuffix, IntSuffix, ScopeId, ScopeSet, Syntax, SyntaxKind};
use std::sync::Arc;

const INT_WIDTHS: [IntWidth; 10] = {
    use IntWidth::*;
    [I8, I16, I32, I64, U8, U16, U32, U64, ISize, USize]
};
const FLOAT_WIDTHS: [FloatWidth; 2] = [FloatWidth::F32, FloatWidth::F64];
const HANDLES: [HandleKind; 4] = {
    use HandleKind::*;
    [File, TcpListener, TcpStream, Process]
};
const INT_SUFFIXES: [IntSuffix; 12] = {
    use IntSuffix::*;
    [None, I8, I16, I32, I64, U8, U16, U32, U64, ISize, USize, BigInt]
};
const FLOAT_SUFFIXES: [FloatSuffix; 3] = [FloatSuffix::None, FloatSuffix::F32, FloatSuffix::F64];
const TYPE_PARAM_KINDS: [TypeParamKind; 3] = [TypeParamKind::Type, TypeParamKind::I64, TypeParamKind::Bool];
const TYPE_CONST_OPS: [TypeConstOp; 14] = {
    use TypeConstOp::*;
    [Add, Sub, Mul, Div, Rem, Eq, Ne, Lt, Le, Gt, Ge, Not, And, Or]
};

#[derive(Default)]
pub(super) struct Encoder(pub Vec<u8>);

impl Encoder {
    pub fn byte(&mut self, x: u8) { self.0.push(x); }
    pub fn word(&mut self, x: u32) { self.0.extend_from_slice(&x.to_le_bytes()); }
    pub fn quad(&mut self, x: u64) { self.0.extend_from_slice(&x.to_le_bytes()); }
    pub fn index(&mut self, x: usize) { self.quad(x as u64); }
    pub fn bool(&mut self, x: bool) { self.byte(u8::from(x)); }
    pub fn string(&mut self, x: &str) { self.bytes(x.as_bytes()); }
    pub fn bytes(&mut self, x: &[u8]) {
        self.index(x.len());
        self.0.extend_from_slice(x);
    }
    pub fn list<T>(&mut self, xs: &[T], mut write: impl FnMut(&mut Self, &T)) {
        self.index(xs.len());
        for x in xs { write(self, x); }
    }
    pub fn option<T>(&mut self, x: Option<T>, write: impl FnOnce(&mut Self, T)) {
        self.bool(x.is_some());
        if let Some(x) = x { write(self, x); }
    }
    fn variant<T: Copy + PartialEq>(&mut self, values: &[T], value: T) {
        self.byte(values.iter().position(|x| value == *x).expect("metadata enum must be exhaustive") as u8);
    }
    pub fn bigint(&mut self, x: &BigInt) {
        self.bool(x.is_negative());
        self.list(x.limbs(), |out, &limb| out.quad(limb));
    }
    pub fn ty(&mut self, ty: &Type) {
        use Type::*;
        match ty {
            Unit => self.byte(0), Bool => self.byte(1), Never => self.byte(2), Char => self.byte(3),
            Int(w) => { self.byte(4); self.variant(&INT_WIDTHS, *w); }
            Float(w) => { self.byte(5); self.variant(&FLOAT_WIDTHS, *w); }
            BigInt => self.byte(6), String => self.byte(7), Symbol => self.byte(8), Datum => self.byte(9),
            Syntax => self.byte(10), Any => self.byte(11), Environment => self.byte(12), Operative => self.byte(13),
            Cell(t) => { self.byte(14); self.ty(t); }
            Buffer(t) => { self.byte(15); self.ty(t); }
            Array { elem, len } => { self.byte(16); self.quad(*len); self.ty(elem); }
            Slice(t) => { self.byte(17); self.ty(t); }
            ReadSlice(t) => { self.byte(18); self.ty(t); }
            FrozenBuffer(t) => { self.byte(19); self.ty(t); }
            ScratchSlice { region, elem } => { self.byte(20); self.word(region.0); self.ty(elem); }
            Continuation(t) => { self.byte(21); self.ty(t); }
            Channel(t) => { self.byte(22); self.ty(t); }
            Task(t) => { self.byte(23); self.ty(t); }
            TaskScope => self.byte(24),
            Handle(kind) => { self.byte(25); self.variant(&HANDLES, *kind); }
            Fn { params, arity, rest, ret, effects } => {
                self.byte(26);
                self.list(params, Self::ty);
                self.index(arity.optional);
                self.list(&arity.keys, |out, key| out.word(key.0));
                self.option(rest.as_deref(), Self::ty);
                self.ty(ret);
                self.word(u32::from(effects.concrete.bits()));
                self.list(&effects.vars, |out, var| out.word(var.0));
            }
            Named { def, args } => { self.byte(27); self.word(def.0); self.list(args, Self::ty); }
            Var(var) => { self.byte(28); self.word(var.0); }
            GenericParam(param) => { self.byte(29); self.word(*param); }
        }
    }
    pub fn type_def(&mut self, td: &TypeDef) {
        self.word(td.id.0);
        self.0.extend_from_slice(&td.identity.0);
        self.0.extend_from_slice(&td.abi_identity.0);
        self.word(td.name.0);
        self.list(&td.type_params, |out, s| out.word(s.0));
        self.type_def_kind(&td.kind);
        self.bool(td.derived_eq);
        self.bool(td.is_sendable);
    }
    fn type_def_kind(&mut self, kind: &TypeDefKind) {
        match kind {
            TypeDefKind::Record(rec) => {
                self.byte(0);
                self.list(&rec.fields, |out, f| {
                    out.word(f.name.0);
                    out.ty(&f.ty);
                    out.bool(f.mutable);
                });
            }
            TypeDefKind::Sum(sum) => {
                self.byte(1);
                self.list(&sum.variants, |out, v| {
                    out.word(v.name.0);
                    out.word(v.tag);
                    out.list(&v.fields, Self::ty);
                });
            }
            TypeDefKind::Opaque { underlying } => {
                self.byte(2);
                self.option(underlying.as_deref(), Self::type_def_kind);
            }
        }
    }
    fn span(&mut self, sp: Span) {
        self.word(sp.file.0);
        self.word(sp.start);
        self.word(sp.end);
    }
    fn effect_row_expr(&mut self, er: &EffectRowExpr) {
        self.word(u32::from(er.concrete.bits()));
        self.list(&er.vars, |out, s| out.word(s.0));
    }
    fn type_const_expr(&mut self, expr: &TypeConstExpr) {
        self.span(expr.span);
        match &expr.kind {
            TypeConstExprKind::Int(v) => { self.byte(0); self.quad(*v as u64); }
            TypeConstExprKind::Bool(b) => { self.byte(1); self.bool(*b); }
            TypeConstExprKind::Var(s) => { self.byte(2); self.word(s.0); }
            TypeConstExprKind::Op(op, args) => {
                self.byte(3);
                self.variant(&TYPE_CONST_OPS, *op);
                self.list(args, Self::type_const_expr);
            }
            TypeConstExprKind::If(c, t, e) => {
                self.byte(4);
                self.type_const_expr(c);
                self.type_const_expr(t);
                self.type_const_expr(e);
            }
            TypeConstExprKind::Let(binds, body) => {
                self.byte(5);
                self.list(binds, |out, (s, v)| { out.word(s.0); out.type_const_expr(v); });
                self.type_const_expr(body);
            }
        }
    }
    fn type_expr(&mut self, expr: &TypeExpr) {
        match expr {
            TypeExpr::Named(s, sp) => { self.byte(0); self.word(s.0); self.span(*sp); }
            TypeExpr::Nominal(id, sp) => { self.byte(1); self.word(id.0); self.span(*sp); }
            TypeExpr::TypeFn(idx, sp) => { self.byte(2); self.index(*idx); self.span(*sp); }
            TypeExpr::Qualified { module, name, span } => {
                self.byte(3); self.word(module.0); self.word(name.0); self.span(*span);
            }
            TypeExpr::App(head, args, sp) => {
                self.byte(4); self.type_expr(head); self.list(args, Self::type_expr); self.span(*sp);
            }
            TypeExpr::Value(v) => { self.byte(5); self.type_const_expr(v); }
            TypeExpr::If { condition, then_ty, else_ty, span } => {
                self.byte(6);
                self.type_const_expr(condition);
                self.type_expr(then_ty);
                self.type_expr(else_ty);
                self.span(*span);
            }
            TypeExpr::Let { bindings, body, span } => {
                self.byte(7);
                self.list(bindings, |out, (s, v)| { out.word(s.0); out.type_const_expr(v); });
                self.type_expr(body);
                self.span(*span);
            }
            TypeExpr::Fn { params, arity, rest, ret, effects, span } => {
                self.byte(8);
                self.list(params, Self::type_expr);
                self.index(arity.optional);
                self.list(&arity.keys, |out, k| out.word(k.0));
                self.option(rest.as_deref(), Self::type_expr);
                self.type_expr(ret);
                self.option(effects.as_ref(), Self::effect_row_expr);
                self.span(*span);
            }
        }
    }
    pub fn type_function_def(&mut self, tf: &TypeFunctionDef) {
        self.word(tf.name.0);
        self.list(&tf.params, |out, p| {
            out.word(p.name.0);
            out.variant(&TYPE_PARAM_KINDS, p.kind);
        });
        self.type_expr(&tf.body);
        self.span(tf.span);
    }
    pub fn protocol_def(&mut self, pd: &ProtocolDef) {
        self.word(pd.id.0);
        self.0.extend_from_slice(&pd.identity.0);
        self.word(pd.name.0);
        self.word(pd.type_param.0);
        self.list(&pd.methods, |out, m| {
            out.word(m.name.0);
            out.word(m.binding_id.0);
            out.list(&m.params, Self::type_expr);
            out.index(m.arity.optional);
            out.list(&m.arity.keys, |o, k| o.word(k.0));
            out.option(m.rest.as_ref(), Self::type_expr);
            out.type_expr(&m.ret);
            out.option(m.effects.as_ref(), Self::effect_row_expr);
            out.span(m.span);
        });
        self.span(pd.span);
    }
    pub fn protocol_impl(&mut self, pi: &ProtocolImpl) {
        self.word(pi.proto_id.0);
        self.list(&pi.type_params, |out, s| out.word(s.0));
        self.list(&pi.protocol_bounds, |out, &(idx, pid)| { out.word(idx); out.word(pid.0); });
        self.type_expr(&pi.target_type);
        self.list(&pi.method_bindings, |out, &(s, bid)| { out.word(s.0); out.word(bid.0); });
        self.span(pi.span);
    }
    pub fn datum(&mut self, datum: &Datum) {
        // The cdr spine is emitted iteratively even for a long ordinary list.
        let mut tail = datum;
        loop {
            match tail {
                Datum::Nil => self.byte(0),
                Datum::Bool(x) => { self.byte(1); self.bool(*x); }
                Datum::Char(x) => { self.byte(2); self.word(*x as u32); }
                Datum::Int(x, suffix) => { self.byte(3); self.variant(&INT_SUFFIXES, *suffix); self.bigint(x); }
                Datum::Float(x, suffix) => { self.byte(4); self.variant(&FLOAT_SUFFIXES, *suffix); self.quad(x.to_bits()); }
                Datum::String(x) => { self.byte(5); self.string(x); }
                Datum::Symbol(name) => { self.byte(6); self.word(name.0); }
                Datum::QualifiedSymbol { module, name } => { self.byte(7); self.word(module.0); self.word(name.0); }
                Datum::Pair(first, rest) => { self.byte(8); self.datum(first); tail = rest; continue; }
            }
            break;
        }
    }
    pub fn syntax(&mut self, stx: &Syntax) {
        let span = stx.span();
        self.word(span.file.0);
        self.word(span.start);
        self.word(span.end);
        self.word(stx.origin().0);
        self.option(stx.resolved(), Self::word);
        self.list(stx.scopes().as_slice(), |out, id| out.word(id.0));
        match stx.kind() {
            SyntaxKind::Nil => self.byte(0),
            SyntaxKind::Bool(x) => { self.byte(1); self.bool(*x); }
            SyntaxKind::Char(x) => { self.byte(2); self.word(*x as u32); }
            SyntaxKind::Int(x, suffix) => { self.byte(3); self.variant(&INT_SUFFIXES, *suffix); self.bigint(x); }
            SyntaxKind::Float(x, suffix) => { self.byte(4); self.variant(&FLOAT_SUFFIXES, *suffix); self.quad(x.to_bits()); }
            SyntaxKind::String(x) => { self.byte(5); self.string(x); }
            SyntaxKind::Symbol(name) => { self.byte(6); self.word(name.0); }
            SyntaxKind::QualifiedSymbol { module, name } => { self.byte(7); self.word(module.0); self.word(name.0); }
            SyntaxKind::List(xs) => { self.byte(8); self.list(xs, Self::syntax); }
            SyntaxKind::DottedList(xs, tail) => { self.byte(9); self.list(xs, Self::syntax); self.syntax(tail); }
        }
    }
}

pub(super) struct Decoder<'a> {
    bytes: &'a [u8],
    symbols: usize,
    declarations: usize,
    type_functions: usize,
    type_depth: usize,
    depth: u32,
}

type Decoded<T> = Result<T, String>;

impl<'a> Decoder<'a> {
    pub fn new(bytes: &'a [u8]) -> Self { Self { bytes, symbols: 0, declarations: 0, type_functions: 0, type_depth: 0, depth: 0 } }
    pub fn set_symbol_count(&mut self, symbols: usize) { self.symbols = symbols; }
    pub fn finish(self) -> Decoded<()> {
        if self.bytes.is_empty() { Ok(()) } else { Err("trailing native image data".into()) }
    }
    fn take(&mut self, n: usize) -> Decoded<&'a [u8]> {
        let Some((prefix, rest)) = self.bytes.split_at_checked(n) else { return Err("truncated native image metadata".into()) };
        self.bytes = rest;
        Ok(prefix)
    }
    pub fn byte(&mut self) -> Decoded<u8> { Ok(self.take(1)?[0]) }
    pub fn word(&mut self) -> Decoded<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    pub fn quad(&mut self) -> Decoded<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    pub fn index(&mut self) -> Decoded<usize> { usize::try_from(self.quad()?).map_err(|_| "native image index overflows host size".into()) }
    pub fn bool(&mut self) -> Decoded<bool> {
        match self.byte()? { 0 => Ok(false), 1 => Ok(true), _ => Err("invalid native image boolean".into()) }
    }
    pub fn bytes(&mut self) -> Decoded<&'a [u8]> {
        let n = self.index()?;
        self.take(n)
    }
    pub fn string(&mut self) -> Decoded<&'a str> {
        std::str::from_utf8(self.bytes()?).map_err(|_| "invalid UTF-8 in native image metadata".into())
    }
    pub fn length(&mut self, min_size: usize) -> Decoded<usize> {
        let n = self.index()?;
        if n > self.bytes.len() / min_size { Err("invalid native image list length".into()) } else { Ok(n) }
    }
    pub fn list<T>(&mut self, min_size: usize, mut read: impl FnMut(&mut Self) -> Decoded<T>) -> Decoded<Vec<T>> {
        let n = self.length(min_size)?;
        let mut xs = Vec::with_capacity(n);
        for _ in 0..n { xs.push(read(self)?); }
        Ok(xs)
    }
    pub fn option<T>(&mut self, read: impl FnOnce(&mut Self) -> Decoded<T>) -> Decoded<Option<T>> {
        if self.bool()? { Ok(Some(read(self)?)) } else { Ok(None) }
    }
    fn variant<T: Copy>(&mut self, variants: &[T]) -> Decoded<T> {
        variants.get(self.byte()? as usize).copied().ok_or_else(|| "unknown native image enum tag".into())
    }
    fn descend<T>(&mut self, read: impl FnOnce(&mut Self) -> Decoded<T>) -> Decoded<T> {
        // Deep ordinary lists are iterative. Bound only structural recursion
        // so corrupt metadata cannot overflow the loader's native stack.
        if self.depth == 512 { return Err("native image metadata nests too deeply".into()) }
        self.depth += 1;
        let result = read(self);
        self.depth -= 1;
        result
    }
    fn symbol(&mut self) -> Decoded<SymbolId> {
        let id = self.word()?;
        if (id as usize) < self.symbols { Ok(SymbolId(id)) } else { Err("unknown symbol index in native image".into()) }
    }
    fn char(&mut self) -> Decoded<char> {
        char::from_u32(self.word()?).ok_or_else(|| "invalid Unicode scalar in native image".into())
    }
    pub fn bigint(&mut self) -> Decoded<BigInt> {
        let negative = self.bool()?;
        let limbs = self.list(8, Self::quad)?;
        if limbs.last() == Some(&0) || (negative && limbs.is_empty()) {
            return Err("noncanonical BigInt in native image".into());
        }
        Ok(BigInt::from_sign_and_limbs(negative, limbs))
    }
    fn arity(&mut self, params: usize) -> Decoded<FnArity> {
        let optional = self.index()?;
        let keys = self.list(4, Self::symbol)?;
        if optional.checked_add(keys.len()).is_none_or(|n| n > params) {
            return Err("invalid callable arity in native image".into());
        }
        Ok(FnArity { optional, keys, nullable_payloads: Vec::new() })
    }
    pub fn type_arguments(&mut self) -> Decoded<Vec<Type>> {
        let count = self.length(1)?;
        if count >= flisp_opt::monomorph::MAX_EXPANSION_WORK {
            return Err("native image type exceeds the expansion work limit".into());
        }
        (0..count).map(|_| self.ty()).collect()
    }
    fn boxed_ty(&mut self) -> Decoded<Box<Type>> { Ok(Box::new(self.ty()?)) }
    pub fn ty(&mut self) -> Decoded<Type> {
        if self.type_depth >= flisp_opt::monomorph::MAX_SPECIALIZATION_DEPTH {
            return Err("native image type nests too deeply".into());
        }
        self.type_depth += 1;
        let result = self.read_ty();
        self.type_depth -= 1;
        result
    }
    fn read_ty(&mut self) -> Decoded<Type> {
        use Type::*;
        Ok(match self.byte()? {
            0 => Unit, 1 => Bool, 2 => Never, 3 => Char,
            4 => Int(self.variant(&INT_WIDTHS)?), 5 => Float(self.variant(&FLOAT_WIDTHS)?),
            6 => BigInt, 7 => String, 8 => Symbol, 9 => Datum, 10 => Syntax, 11 => Any, 12 => Environment, 13 => Operative,
            14 => Cell(self.boxed_ty()?), 15 => Buffer(self.boxed_ty()?),
            16 => { let len = self.quad()?; let elem = self.boxed_ty()?; Array { elem, len } }
            17 => Slice(self.boxed_ty()?), 18 => ReadSlice(self.boxed_ty()?), 19 => FrozenBuffer(self.boxed_ty()?),
            20 => ScratchSlice { region: RegionId(self.word()?), elem: self.boxed_ty()? },
            21 => Continuation(self.boxed_ty()?), 22 => Channel(self.boxed_ty()?), 23 => Task(self.boxed_ty()?), 24 => TaskScope,
            25 => Handle(self.variant(&HANDLES)?),
            26 => {
                let params = self.type_arguments()?;
                let arity = self.arity(params.len())?;
                let rest = self.option(Self::boxed_ty)?;
                let ret = self.boxed_ty()?;
                let bits = self.word()?;
                if bits > u32::from(EffectSet::TOP.bits()) { return Err("invalid native image effect set".into()) }
                let concrete = EffectSet(bits as u16);
                let vars = self.list(4, |input| Ok(EffectVarId(input.word()?)))?;
                Fn { params, arity, rest, ret, effects: EffectRow { concrete, vars } }
            }
            27 => Named { def: TypeId(self.word()?), args: self.type_arguments()? },
            28 => Var(TypeVarId(self.word()?)), 29 => GenericParam(self.word()?),
            _ => return Err("unknown native image type tag".into()),
        })
    }
    pub fn type_def(&mut self) -> Decoded<TypeDef> {
        let id = TypeId(self.word()?);
        let identity_bytes: [u8; 32] = self.take(32)?.try_into().unwrap();
        let abi_identity_bytes: [u8; 32] = self.take(32)?.try_into().unwrap();
        let name = self.symbol()?;
        let type_params = self.list(4, Self::symbol)?;
        let kind = self.type_def_kind()?;
        let derived_eq = self.bool()?;
        let is_sendable = self.bool()?;
        Ok(TypeDef {
            id,
            identity: Fingerprint(identity_bytes),
            abi_identity: Fingerprint(abi_identity_bytes),
            name,
            type_params,
            kind,
            derived_eq,
            is_sendable,
        })
    }
    fn type_def_kind(&mut self) -> Decoded<TypeDefKind> {
        self.descend(|this| match this.byte()? {
            0 => {
                let fields = this.list(6, |input| {
                    let name = input.symbol()?;
                    let ty = input.ty()?;
                    let mutable = input.bool()?;
                    Ok(FieldDef { name, ty, mutable })
                })?;
                Ok(TypeDefKind::Record(RecordDef { fields }))
            }
            1 => {
                let variants = this.list(16, |input| {
                    let name = input.symbol()?;
                    let tag = input.word()?;
                    let fields = input.list(1, Self::ty)?;
                    Ok(VariantDef { name, tag, fields })
                })?;
                Ok(TypeDefKind::Sum(SumDef { variants }))
            }
            2 => {
                let underlying = this.option(Self::type_def_kind)?.map(Box::new);
                Ok(TypeDefKind::Opaque { underlying })
            }
            _ => Err("unknown native image type def kind tag".into()),
        })
    }
    fn read_span(&mut self) -> Decoded<Span> {
        Ok(Span::new(FileId(self.word()?), self.word()?, self.word()?))
    }
    fn effect_row_expr(&mut self) -> Decoded<EffectRowExpr> {
        let bits = self.word()?;
        if bits > u32::from(EffectSet::TOP.bits()) {
            return Err("invalid native image effect set".into());
        }
        let concrete = EffectSet(bits as u16);
        let vars = self.list(4, Self::symbol)?;
        Ok(EffectRowExpr { concrete, vars })
    }
    fn type_const_expr(&mut self) -> Decoded<TypeConstExpr> {
        self.descend(|this| {
            let span = this.read_span()?;
            let kind = match this.byte()? {
                0 => TypeConstExprKind::Int(this.quad()? as i64),
                1 => TypeConstExprKind::Bool(this.bool()?),
                2 => TypeConstExprKind::Var(this.symbol()?),
                3 => {
                    let op = this.variant(&TYPE_CONST_OPS)?;
                    let args = this.list(13, Self::type_const_expr)?;
                    TypeConstExprKind::Op(op, args)
                }
                4 => TypeConstExprKind::If(
                    Box::new(this.type_const_expr()?),
                    Box::new(this.type_const_expr()?),
                    Box::new(this.type_const_expr()?),
                ),
                5 => {
                    let binds = this.list(17, |i| Ok((i.symbol()?, i.type_const_expr()?)))?;
                    let body = Box::new(this.type_const_expr()?);
                    TypeConstExprKind::Let(binds, body)
                }
                _ => return Err("unknown native image type const expr tag".into()),
            };
            Ok(TypeConstExpr { kind, span })
        })
    }
    fn type_expr(&mut self) -> Decoded<TypeExpr> {
        self.descend(|this| match this.byte()? {
            0 => Ok(TypeExpr::Named(this.symbol()?, this.read_span()?)),
            1 => {
                let id = TypeId(this.word()?);
                if id.0 as usize >= this.declarations { return Err("invalid native type declaration reference".into()); }
                Ok(TypeExpr::Nominal(id, this.read_span()?))
            }
            2 => {
                let id = this.index()?;
                if id >= this.type_functions { return Err("invalid native type function reference".into()); }
                Ok(TypeExpr::TypeFn(id, this.read_span()?))
            }
            3 => Ok(TypeExpr::Qualified {
                module: this.symbol()?,
                name: this.symbol()?,
                span: this.read_span()?,
            }),
            4 => Ok(TypeExpr::App(
                Box::new(this.type_expr()?),
                this.list(1, Self::type_expr)?,
                this.read_span()?,
            )),
            5 => Ok(TypeExpr::Value(this.type_const_expr()?)),
            6 => Ok(TypeExpr::If {
                condition: this.type_const_expr()?,
                then_ty: Box::new(this.type_expr()?),
                else_ty: Box::new(this.type_expr()?),
                span: this.read_span()?,
            }),
            7 => Ok(TypeExpr::Let {
                bindings: this.list(17, |i| Ok((i.symbol()?, i.type_const_expr()?)))?,
                body: Box::new(this.type_expr()?),
                span: this.read_span()?,
            }),
            8 => {
                let params = this.list(1, Self::type_expr)?;
                let arity = this.arity(params.len())?;
                let rest = this.option(Self::type_expr)?.map(Box::new);
                let ret = Box::new(this.type_expr()?);
                let effects = this.option(Self::effect_row_expr)?;
                let span = this.read_span()?;
                Ok(TypeExpr::Fn { params, arity, rest, ret, effects, span })
            }
            _ => Err("unknown native image type expr tag".into()),
        })
    }
    pub fn type_functions(&mut self, declarations: usize) -> Decoded<Vec<TypeFunctionDef>> {
        self.declarations = declarations;
        self.type_functions = self.length(37)?;
        (0..self.type_functions).map(|_| self.type_function_def()).collect()
    }
    fn type_function_def(&mut self) -> Decoded<TypeFunctionDef> {
        let name = self.symbol()?;
        let params = self.list(5, |i| Ok(TypeFunctionParam {
            name: i.symbol()?,
            kind: i.variant(&TYPE_PARAM_KINDS)?,
        }))?;
        let body = self.type_expr()?;
        let span = self.read_span()?;
        Ok(TypeFunctionDef { name, params, body, span })
    }
    pub fn protocol_def(&mut self) -> Decoded<ProtocolDef> {
        let id = ProtocolId(self.word()?);
        let identity_bytes: [u8; 32] = self.take(32)?.try_into().unwrap();
        let name = self.symbol()?;
        let type_param = self.symbol()?;
        let methods = self.list(24, |i| {
            let name = i.symbol()?;
            let binding_id = BindingId(i.word()?);
            let params = i.list(1, Self::type_expr)?;
            let arity = i.arity(params.len())?;
            let rest = i.option(Self::type_expr)?;
            let ret = i.type_expr()?;
            let effects = i.option(Self::effect_row_expr)?;
            let span = i.read_span()?;
            Ok(ProtocolMethodDef {
                name,
                binding_id,
                params,
                arity,
                rest,
                ret,
                effects,
                span,
            })
        })?;
        let span = self.read_span()?;
        Ok(ProtocolDef { id, identity: Fingerprint(identity_bytes), name, type_param, methods, span })
    }
    pub fn protocol_impl(&mut self) -> Decoded<ProtocolImpl> {
        let proto_id = ProtocolId(self.word()?);
        let type_params = self.list(4, Self::symbol)?;
        let protocol_bounds = self.list(8, |i| Ok((i.word()?, ProtocolId(i.word()?))))?;
        let target_type = self.type_expr()?;
        let method_bindings = self.list(8, |i| Ok((i.symbol()?, BindingId(i.word()?))))?;
        let span = self.read_span()?;
        Ok(ProtocolImpl { proto_id, type_params, protocol_bounds, target_type, method_bindings, span })
    }
    pub fn datum(&mut self) -> Decoded<Datum> { self.descend(Self::read_datum) }
    fn read_datum(&mut self) -> Decoded<Datum> {
        let mut heads = Vec::new();
        let mut tail = loop {
            break match self.byte()? {
                0 => Datum::Nil,
                1 => Datum::Bool(self.bool()?),
                2 => Datum::Char(self.char()?),
                3 => { let suffix = self.variant(&INT_SUFFIXES)?; Datum::Int(self.bigint()?, suffix) }
                4 => { let suffix = self.variant(&FLOAT_SUFFIXES)?; Datum::Float(f64::from_bits(self.quad()?), suffix) }
                5 => Datum::String(Arc::from(self.string()?)),
                6 => Datum::Symbol(self.symbol()?),
                7 => Datum::QualifiedSymbol { module: self.symbol()?, name: self.symbol()? },
                8 => { heads.push(Arc::new(self.datum()?)); continue; }
                _ => return Err("unknown native image datum tag".into()),
            }
        };
        for head in heads.into_iter().rev() { tail = Datum::Pair(head, Arc::new(tail)); }
        Ok(tail)
    }
    pub fn syntax(&mut self) -> Decoded<Syntax> { self.descend(Self::read_syntax) }
    fn read_syntax(&mut self) -> Decoded<Syntax> {
        let span = Span::new(FileId(self.word()?), self.word()?, self.word()?);
        let origin = OriginId(self.word()?);
        let resolved = self.option(Self::word)?;
        let scopes = ScopeSet::from_iter(self.list(4, |input| Ok(ScopeId(input.word()?)))?);
        let kind = match self.byte()? {
            0 => SyntaxKind::Nil,
            1 => SyntaxKind::Bool(self.bool()?),
            2 => SyntaxKind::Char(self.char()?),
            3 => { let suffix = self.variant(&INT_SUFFIXES)?; SyntaxKind::Int(self.bigint()?, suffix) }
            4 => { let suffix = self.variant(&FLOAT_SUFFIXES)?; SyntaxKind::Float(f64::from_bits(self.quad()?), suffix) }
            5 => SyntaxKind::String(Arc::from(self.string()?)),
            6 => SyntaxKind::Symbol(self.symbol()?),
            7 => SyntaxKind::QualifiedSymbol { module: self.symbol()?, name: self.symbol()? },
            8 => SyntaxKind::List(Arc::from(self.list(26, Self::syntax)?)),
            9 => SyntaxKind::DottedList(Arc::from(self.list(26, Self::syntax)?), self.syntax()?),
            _ => return Err("unknown native image syntax tag".into()),
        };
        let syntax = Syntax::new(kind, span, origin, scopes);
        Ok(if let Some(id) = resolved { syntax.with_resolved(id) } else { syntax })
    }
}
