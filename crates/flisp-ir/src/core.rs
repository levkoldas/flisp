use crate::ids::{BindingId, ModuleId, ProtocolId, RegionId, TypeId};
use crate::intrinsic::Intrinsic;
use crate::types::{FloatWidth, FnArity, IntWidth, Type, TypeDef};
use flisp_common::{BigInt, EffectRow, EffectSet, EffectVarId, Fingerprint, OriginId, Sha256, Span, SymbolId};

/// Surface effect row annotation before resolution (`! Pure`, `! {Read | e}`, `! e`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct EffectRowExpr {
    pub concrete: EffectSet,
    pub vars: Vec<SymbolId>,
}

impl EffectRowExpr {
    pub fn concrete(set: EffectSet) -> Self {
        Self { concrete: set, vars: Vec::new() }
    }

    pub fn to_effect_row(&self) -> EffectRow {
        EffectRow {
            concrete: self.concrete,
            vars: self.vars.iter().map(|s| EffectVarId(s.0)).collect(),
        }
    }
}
use flisp_syntax::{Datum, FloatSuffix, IntSuffix, Syntax};
use std::sync::Arc;

/// Surface type expression before resolution to `Type`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeExpr {
    Named(SymbolId, Span),
    Nominal(TypeId, Span),
    TypeFn(usize, Span),
    Qualified {
        module: SymbolId,
        name: SymbolId,
        span: Span,
    },
    App(Box<TypeExpr>, Vec<TypeExpr>, Span),
    /// A compile-time value argument, never a value-level expression.
    Value(TypeConstExpr),
    If {
        condition: TypeConstExpr,
        then_ty: Box<TypeExpr>,
        else_ty: Box<TypeExpr>,
        span: Span,
    },
    Let {
        bindings: Vec<(SymbolId, TypeConstExpr)>,
        body: Box<TypeExpr>,
        span: Span,
    },
    Fn {
        params: Vec<TypeExpr>,
        arity: FnArity,
        rest: Option<Box<TypeExpr>>,
        ret: Box<TypeExpr>,
        effects: Option<EffectRowExpr>,
        span: Span,
    },
}

impl TypeExpr {
    pub fn span(&self) -> Span {
        match self {
            Self::Named(_, span)
            | Self::Nominal(_, span)
            | Self::TypeFn(_, span)
            | Self::App(_, _, span)
            | Self::Qualified { span, .. }
            | Self::If { span, .. }
            | Self::Let { span, .. }
            | Self::Fn { span, .. } => *span,
            Self::Value(value) => value.span,
        }
    }

    /// Rebase a checked expression into a different declaration graph.
    /// A compiled import uses the importing form as the diagnostic location.
    pub fn map_references(
        &mut self, nominal: &mut impl FnMut(TypeId) -> TypeId,
        type_function: &mut impl FnMut(usize) -> usize, imported_at: Option<Span>,
    ) {
        let span = match self {
            Self::Named(_, span) | Self::Qualified { span, .. } => span,
            Self::Nominal(id, span) => {
                *id = nominal(*id);
                span
            }
            Self::TypeFn(id, span) => {
                *id = type_function(*id);
                span
            }
            Self::App(head, args, span) => {
                head.map_references(nominal, type_function, imported_at);
                for arg in args { arg.map_references(nominal, type_function, imported_at); }
                span
            }
            Self::Value(value) => {
                if let Some(span) = imported_at { value.rebase_spans(span); }
                return;
            }
            Self::If { condition, then_ty, else_ty, span } => {
                if let Some(span) = imported_at { condition.rebase_spans(span); }
                then_ty.map_references(nominal, type_function, imported_at);
                else_ty.map_references(nominal, type_function, imported_at);
                span
            }
            Self::Let { bindings, body, span } => {
                if let Some(span) = imported_at {
                    for (_, value) in bindings { value.rebase_spans(span); }
                }
                body.map_references(nominal, type_function, imported_at);
                span
            }
            Self::Fn { params, rest, ret, span, .. } => {
                for param in params { param.map_references(nominal, type_function, imported_at); }
                if let Some(rest) = rest { rest.map_references(nominal, type_function, imported_at); }
                ret.map_references(nominal, type_function, imported_at);
                span
            }
        };
        if let Some(imported_at) = imported_at { *span = imported_at; }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeConstExpr {
    pub kind: TypeConstExprKind,
    pub span: Span,
}

impl TypeConstExpr {
    fn rebase_spans(&mut self, span: Span) {
        self.span = span;
        match &mut self.kind {
            TypeConstExprKind::Int(_) | TypeConstExprKind::Bool(_) | TypeConstExprKind::Var(_) => {}
            TypeConstExprKind::Op(_, args) => {
                for arg in args { arg.rebase_spans(span); }
            }
            TypeConstExprKind::If(condition, a, b) => {
                condition.rebase_spans(span);
                a.rebase_spans(span);
                b.rebase_spans(span);
            }
            TypeConstExprKind::Let(bindings, body) => {
                for (_, value) in bindings { value.rebase_spans(span); }
                body.rebase_spans(span);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeConstExprKind {
    Int(i64),
    Bool(bool),
    Var(SymbolId),
    Op(TypeConstOp, Vec<TypeConstExpr>),
    If(Box<TypeConstExpr>, Box<TypeConstExpr>, Box<TypeConstExpr>),
    Let(Vec<(SymbolId, TypeConstExpr)>, Box<TypeConstExpr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeConstOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Not,
    And,
    Or,
}

/// Literal constant in Core AST / Typed Core.
#[derive(Clone, Debug)]
pub enum Literal {
    Unit,
    Bool(bool),
    Char(char),
    Int(BigInt, IntSuffix),
    Float(f64, FloatSuffix),
    String(Arc<str>),
    Symbol(SymbolId),
    Datum(Datum),
    Syntax(Syntax),
}

/// Pattern in `match` expression.
#[derive(Clone, Debug)]
pub enum Pattern {
    Wildcard(Span),
    Bind(BindingId),
    Literal(Literal, Span),
    Variant {
        type_id: TypeId,
        variant_tag: u32,
        subpatterns: Vec<Pattern>,
        span: Span,
    },
    Record {
        type_id: TypeId,
        fields: Vec<(SymbolId, Pattern)>,
        span: Span,
    },
}

#[derive(Clone, Debug)]
pub struct Param {
    pub id: BindingId,
    pub name: SymbolId,
    pub ty: Option<TypeExpr>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct DefaultParam {
    pub param: Param,
    pub default: CoreExpr,
    pub supplied: Option<Param>,
}

#[derive(Clone, Debug)]
pub struct MatchArm {
    pub pattern: Pattern,
    pub guard: Option<CoreExpr>,
    pub body: CoreExpr,
    pub span: Span,
}

/// Post-expansion, name-resolved Core Expression (Section 2).
#[derive(Clone, Debug)]
pub struct CoreExpr {
    pub kind: CoreExprKind,
    pub span: Span,
    pub origin: OriginId,
}

#[derive(Clone, Debug)]
pub enum CoreExprKind {
    Lit(Literal),
    Var {
        id: BindingId,
        name: SymbolId,
    },
    Fn {
        params: Vec<Param>,
        destructures: Vec<(BindingId, SymbolId, Pattern, Span)>,
        optional: Vec<DefaultParam>,
        rest_param: Option<Param>,
        keywords: Vec<(SymbolId, DefaultParam)>,
        ret_ty: Option<TypeExpr>,
        effects: Option<EffectRowExpr>,
        body: Box<CoreExpr>,
    },
    App {
        callee: Box<CoreExpr>,
        args: Vec<CoreExpr>,
        keywords: Vec<(SymbolId, CoreExpr)>,
    },
    If {
        cond: Box<CoreExpr>,
        then_branch: Box<CoreExpr>,
        else_branch: Box<CoreExpr>,
    },
    Let {
        id: BindingId,
        name: SymbolId,
        ty: Option<TypeExpr>,
        init: Box<CoreExpr>,
        body: Box<CoreExpr>,
    },
    LetRec {
        bindings: Vec<(BindingId, SymbolId, Option<TypeExpr>, CoreExpr)>,
        body: Box<CoreExpr>,
    },
    Begin(Vec<CoreExpr>),
    /// Type annotation `(the Type expr)`.
    Ann {
        expr: Box<CoreExpr>,
        ty: TypeExpr,
    },
    /// Compiler-recognized intrinsic call.
    Intrinsic {
        op: Intrinsic,
        type_args: Vec<TypeExpr>,
        args: Vec<CoreExpr>,
    },
    /// Construct record `(make-record Type field-exprs...)`.
    MakeRecord {
        type_id: TypeId,
        fields: Vec<CoreExpr>,
    },
    /// Read record field.
    FieldGet {
        target: Box<CoreExpr>,
        type_id: TypeId,
        field_idx: usize,
    },
    /// Mutate mutable record field.
    FieldSet {
        target: Box<CoreExpr>,
        type_id: TypeId,
        field_idx: usize,
        value: Box<CoreExpr>,
    },
    /// Construct sum variant.
    MakeVariant {
        type_id: TypeId,
        tag: u32,
        fields: Vec<CoreExpr>,
    },
    /// Pattern match on sum/record/scalar.
    Match {
        scrutinee: Box<CoreExpr>,
        arms: Vec<MatchArm>,
    },
    /// Raise exception value.
    Raise(Box<CoreExpr>),
    /// Handle exception `(try body (catch (e Type) handler))`.
    Try {
        body: Box<CoreExpr>,
        err_id: BindingId,
        err_name: SymbolId,
        err_ty: Option<TypeExpr>,
        handler: Box<CoreExpr>,
    },
    /// Continuation delimiter `(with-delimiter body)`.
    WithDelimiter {
        body: Box<CoreExpr>,
    },
    /// Capture delimited continuation `(call/cc (fn (k) body))`.
    CallCC {
        func: Box<CoreExpr>,
    },
    /// Dynamic extent with enter/exit hooks (Section 4.2).
    WithExtent {
        enter: Box<CoreExpr>,
        body: Box<CoreExpr>,
        exit: Box<CoreExpr>,
        protected: bool,
    },
    /// Scoped temporary pointer-free storage `(with-scratch (buf elem-type len) body)`.
    WithScratch {
        region: RegionId,
        buf_id: BindingId,
        buf_name: SymbolId,
        elem_ty: TypeExpr,
        len: Box<CoreExpr>,
        body: Box<CoreExpr>,
    },
    /// Structured task scope `(with-task-scope (scope) body)`.
    WithTaskScope {
        scope_id: BindingId,
        scope_name: SymbolId,
        body: Box<CoreExpr>,
    },
    /// Construct first-class runtime operative `(vau (p ...) env RetTy body)`.
    Vau {
        syntax_params: Vec<(BindingId, SymbolId)>,
        env_param: (BindingId, SymbolId),
        ret_ty: Option<TypeExpr>,
        body: Box<CoreExpr>,
    },
    /// Explicit operative invocation `(operate op env arg-syntax ...)`.
    Operate {
        operative: Box<CoreExpr>,
        env: Box<CoreExpr>,
        operands: Vec<Syntax>,
    },
    /// (Value lookup, exposed lexical identity, name), in source order.
    CaptureEnv {
        bindings: Vec<(BindingId, BindingId, SymbolId)>,
    },
    /// `try-cast` / `expect` with explicit target type.
    TryCast {
        target_ty: TypeExpr,
        value: Box<CoreExpr>,
    },
    Expect {
        target_ty: TypeExpr,
        value: Box<CoreExpr>,
    },
}

#[derive(Clone, Debug)]
pub struct CoreDef {
    pub id: BindingId,
    pub name: SymbolId,
    pub exported: bool,
    pub type_params: Vec<SymbolId>,
    /// Required protocols, keyed by index into `type_params`.
    pub protocol_bounds: Vec<(u32, ProtocolId)>,
    pub ty: Option<TypeExpr>,
    pub init: CoreExpr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct ImportSpec {
    pub module_name: SymbolId,
    pub alias: Option<SymbolId>,
    pub is_compile_time: bool,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeFunctionDef {
    pub name: SymbolId,
    pub params: Vec<TypeFunctionParam>,
    pub body: TypeExpr,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeFunctionParam {
    pub name: SymbolId,
    pub kind: TypeParamKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeParamKind {
    Type,
    I64,
    Bool,
}

#[derive(Clone, Debug)]
pub struct ProtocolMethodDef {
    pub name: SymbolId,
    pub binding_id: BindingId,
    pub params: Vec<TypeExpr>,
    pub arity: FnArity,
    pub rest: Option<TypeExpr>,
    pub ret: TypeExpr,
    pub effects: Option<EffectRowExpr>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct ProtocolDef {
    pub id: ProtocolId,
    pub identity: Fingerprint,
    pub name: SymbolId,
    pub type_param: SymbolId,
    pub methods: Vec<ProtocolMethodDef>,
    pub span: Span,
}

impl ProtocolDef {
    pub fn declaration_identity(module: &str, name: &str, occurrence: u32) -> Fingerprint {
        let mut key = Sha256::new();
        key.update_str("Flisp protocol declaration");
        key.update_str(module);
        key.update_str(name);
        key.update_u32(occurrence);
        key.finalize()
    }
}

#[derive(Clone, Debug)]
pub struct ProtocolImpl {
    pub proto_id: ProtocolId,
    pub type_params: Vec<SymbolId>,
    pub protocol_bounds: Vec<(u32, ProtocolId)>,
    pub target_type: TypeExpr,
    pub method_bindings: Vec<(SymbolId, BindingId)>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct CoreModule {
    pub id: ModuleId,
    pub name: SymbolId,
    pub imports: Vec<ImportSpec>,
    pub exports: Vec<SymbolId>,
    pub type_defs: Vec<TypeDef>,
    pub type_functions: Vec<TypeFunctionDef>,
    pub protocol_defs: Vec<ProtocolDef>,
    pub protocol_impls: Vec<ProtocolImpl>,
    pub defs: Vec<CoreDef>,
}

// ---------------------------------------------------------------------------
// Typed Core IR (Output of Stage 2: Type & Effect Elaboration)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum TypedLiteral {
    Unit,
    /// Inaccessible payload of an omitted ABI slot; its presence flag is false.
    Absent,
    Bool(bool),
    Char(char),
    Int(i128, IntWidth),
    UInt(u64, IntWidth),
    Float(f64, FloatWidth),
    BigInt(BigInt),
    String(Arc<str>),
    Symbol(SymbolId),
    Datum(Datum),
    Syntax(Syntax),
}

#[derive(Clone, Debug)]
pub struct TypedParam {
    pub id: BindingId,
    pub name: SymbolId,
    pub ty: Type,
    pub span: Span,
}

/// Validated scalar pattern. Numeric patterns have the type of their occurrence;
/// the source suffix is used for type checking, not for runtime comparison.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MatchLiteral {
    Unit,
    Bool(bool),
    Char(char),
    Int(BigInt),
    Float(u64),
    String(Arc<str>),
}

/// A constructor's identity within a typed match column.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatchLiteralKey<'a> {
    IntWord(u64),
    Float(u64),
    Exact(&'a MatchLiteral),
}

impl MatchLiteral {
    /// Native bits after rounding to the occurrence's width and identifying
    /// positive and negative zero, as with numeric equality.
    pub fn float_bits(bits: u64, width: FloatWidth) -> u64 {
        let value = f64::from_bits(bits);
        match width {
            FloatWidth::F32 => {
                let value = value as f32;
                if value == 0.0 { 0 } else { u64::from(value.to_bits()) }
            }
            FloatWidth::F64 => {
                if value == 0.0 { 0 } else { bits }
            }
        }
    }

    pub fn key(&self, ty: &Type) -> MatchLiteralKey<'_> {
        match (self, ty) {
            (Self::Int(n), Type::Int(width)) => MatchLiteralKey::IntWord(if width.is_signed() {
                n.to_i64().expect("checked signed pattern") as u64
            } else {
                n.to_u64().expect("checked unsigned pattern")
            }),
            (Self::Float(bits), Type::Float(width)) =>
                MatchLiteralKey::Float(Self::float_bits(*bits, *width)),
            _ => MatchLiteralKey::Exact(self),
        }
    }
}

/// Checked destructuring uses physical field indices, independent of source
/// order and of the concrete instantiation of a nominal type.
#[derive(Clone, Debug)]
pub enum TypedPattern {
    Wildcard,
    Bind(BindingId),
    Literal(MatchLiteral),
    Variant { tag: u32, fields: Vec<TypedPattern> },
    Record(Vec<(usize, TypedPattern)>),
}

#[derive(Clone, Debug)]
pub struct TypedMatchArm {
    pub pattern: TypedPattern,
    pub guard: Option<TypedExpr>,
    pub body: TypedExpr,
}

#[derive(Clone, Debug)]
pub struct TypedExpr {
    pub kind: TypedExprKind,
    pub ty: Type,
    pub effects: EffectSet,
    pub is_tail: bool,
    pub span: Span,
    pub origin: OriginId,
}

#[derive(Clone, Debug)]
pub enum TypedExprKind {
    Lit(TypedLiteral),
    Var {
        id: BindingId,
        name: SymbolId,
        /// Concrete or outer-polymorphic type arguments instantiated at this reference.
        type_args: Vec<Type>,
    },
    Fn {
        /// Fixed ABI slots, including presence flags and the packed rest buffer.
        params: Vec<TypedParam>,
        ret_ty: Type,
        effect_row: EffectRow,
        body: Box<TypedExpr>,
    },
    App {
        callee: Box<TypedExpr>,
        args: Vec<TypedExpr>,
    },
    If {
        cond: Box<TypedExpr>,
        then_branch: Box<TypedExpr>,
        else_branch: Box<TypedExpr>,
    },
    Let {
        id: BindingId,
        name: SymbolId,
        generic_params: std::ops::Range<u32>,
        init: Box<TypedExpr>,
        body: Box<TypedExpr>,
    },
    LetRec {
        bindings: Vec<(BindingId, SymbolId, Type, TypedExpr)>,
        body: Box<TypedExpr>,
    },
    Begin(Vec<TypedExpr>),
    Intrinsic {
        op: Intrinsic,
        type_args: Vec<Type>,
        args: Vec<TypedExpr>,
    },
    MakeRecord {
        type_id: TypeId,
        type_args: Vec<Type>,
        fields: Vec<TypedExpr>,
    },
    FieldGet {
        target: Box<TypedExpr>,
        type_id: TypeId,
        field_idx: usize,
    },
    FieldSet {
        target: Box<TypedExpr>,
        type_id: TypeId,
        field_idx: usize,
        value: Box<TypedExpr>,
    },
    MakeVariant {
        type_id: TypeId,
        type_args: Vec<Type>,
        tag: u32,
        fields: Vec<TypedExpr>,
    },
    Match {
        scrutinee: Box<TypedExpr>,
        arms: Vec<TypedMatchArm>,
    },
    Raise(Box<TypedExpr>),
    Try {
        body: Box<TypedExpr>,
        err_id: BindingId,
        err_name: SymbolId,
        err_ty: Type,
        handler: Box<TypedExpr>,
    },
    WithDelimiter {
        body: Box<TypedExpr>,
    },
    CallCC {
        func: Box<TypedExpr>,
    },
    WithExtent {
        enter: Box<TypedExpr>,
        body: Box<TypedExpr>,
        exit: Box<TypedExpr>,
        protected: bool,
    },
    WithScratch {
        region: RegionId,
        buf_id: BindingId,
        buf_name: SymbolId,
        elem_ty: Type,
        len: Box<TypedExpr>,
        body: Box<TypedExpr>,
    },
    WithTaskScope {
        scope_id: BindingId,
        scope_name: SymbolId,
        body: Box<TypedExpr>,
    },
    Vau {
        syntax_params: Vec<(BindingId, SymbolId)>,
        env_param: (BindingId, SymbolId),
        ret_ty: Type,
        body: Box<TypedExpr>,
    },
    Operate {
        operative: Box<TypedExpr>,
        env: Box<TypedExpr>,
        operands: Vec<Syntax>,
    },
    CaptureEnv {
        bindings: Vec<TypedEnvBinding>,
    },
    TryCast {
        target_ty: Type,
        value: Box<TypedExpr>,
    },
    Expect {
        target_ty: Type,
        value: Box<TypedExpr>,
    },
}

#[derive(Clone, Debug)]
pub struct TypedEnvBinding {
    /// SSA construction looks up the specialized binding.
    pub lookup_id: BindingId,
    /// Runtime and static eval match binding identities recorded in Syntax.
    pub source_id: BindingId,
    pub name: SymbolId,
    pub ty: Type,
}

#[derive(Clone, Debug)]
pub struct TypedProtocolDef {
    pub id: ProtocolId,
    pub identity: Fingerprint,
    pub name: SymbolId,
    pub methods: Vec<(SymbolId, BindingId, Type)>,
}

#[derive(Clone, Debug)]
pub struct TypedProtocolImpl {
    pub proto_id: ProtocolId,
    pub num_type_params: usize,
    pub protocol_bounds: Vec<(u32, ProtocolId)>,
    pub target_type: Type,
    pub method_bindings: Vec<(SymbolId, BindingId)>,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct TypedDef {
    pub id: BindingId,
    pub name: SymbolId,
    pub exported: bool,
    pub type_params: Vec<SymbolId>,
    pub num_type_params: usize,
    pub ty: Type,
    pub effects: EffectSet,
    pub init: TypedExpr,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct TypedModule {
    pub id: ModuleId,
    pub name: SymbolId,
    pub type_defs: Vec<TypeDef>,
    pub protocol_defs: Vec<TypedProtocolDef>,
    pub protocol_impls: Vec<TypedProtocolImpl>,
    pub defs: Vec<TypedDef>,
    /// Explicitly declared concrete effect bounds on top-level `Fn` definitions
    /// (for post-monomorphization `BigInt` allocation bound enforcement).
    pub declared_fn_effects: std::collections::HashMap<BindingId, EffectSet>,
    /// Explicitly declared concrete effect bounds on nested local `Fn` expressions,
    /// keyed by source `Span` (preserved across monomorphization clones).
    pub declared_local_fn_effects: std::collections::HashMap<Span, EffectSet>,
}
