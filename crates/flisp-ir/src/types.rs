use crate::ids::{RegionId, TypeId, TypeVarId};
use flisp_common::{BigInt, EffectRow, EffectVarId, Fingerprint, Sha256, SymbolId, SymbolInterner};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum IntWidth {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    ISize,
    USize,
}

impl IntWidth {
    pub const fn is_signed(self) -> bool {
        matches!(
            self,
            IntWidth::I8 | IntWidth::I16 | IntWidth::I32 | IntWidth::I64 | IntWidth::ISize
        )
    }

    pub const fn bits(self) -> u32 {
        match self {
            IntWidth::I8 | IntWidth::U8 => 8,
            IntWidth::I16 | IntWidth::U16 => 16,
            IntWidth::I32 | IntWidth::U32 => 32,
            IntWidth::I64 | IntWidth::U64 | IntWidth::ISize | IntWidth::USize => 64,
        }
    }

    pub const fn bytes(self) -> usize {
        (self.bits() / 8) as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            IntWidth::I8 => "I8",
            IntWidth::I16 => "I16",
            IntWidth::I32 => "I32",
            IntWidth::I64 => "I64",
            IntWidth::U8 => "U8",
            IntWidth::U16 => "U16",
            IntWidth::U32 => "U32",
            IntWidth::U64 => "U64",
            IntWidth::ISize => "ISize",
            IntWidth::USize => "USize",
        }
    }

    pub fn fits(self, v: &BigInt) -> bool {
        let (min, max) = match self {
            IntWidth::I8 => (BigInt::from_i64(i8::MIN as i64), BigInt::from_i64(i8::MAX as i64)),
            IntWidth::I16 => (BigInt::from_i64(i16::MIN as i64), BigInt::from_i64(i16::MAX as i64)),
            IntWidth::I32 => (BigInt::from_i64(i32::MIN as i64), BigInt::from_i64(i32::MAX as i64)),
            IntWidth::I64 | IntWidth::ISize => (BigInt::from_i64(i64::MIN), BigInt::from_i64(i64::MAX)),
            IntWidth::U8 => (BigInt::zero(), BigInt::from_u64(u8::MAX as u64)),
            IntWidth::U16 => (BigInt::zero(), BigInt::from_u64(u16::MAX as u64)),
            IntWidth::U32 => (BigInt::zero(), BigInt::from_u64(u32::MAX as u64)),
            IntWidth::U64 | IntWidth::USize => (BigInt::zero(), BigInt::from_u64(u64::MAX)),
        };
        v >= &min && v <= &max
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum FloatWidth {
    F32,
    F64,
}

impl FloatWidth {
    pub const fn bits(self) -> u32 {
        match self {
            FloatWidth::F32 => 32,
            FloatWidth::F64 => 64,
        }
    }

    pub const fn bytes(self) -> usize {
        (self.bits() / 8) as usize
    }

    pub const fn name(self) -> &'static str {
        match self {
            FloatWidth::F32 => "F32",
            FloatWidth::F64 => "F64",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub enum HandleKind {
    File,
    TcpListener,
    TcpStream,
    Process,
}

/// Shape of the fixed callable slots. Their types are stored in declaration order:
/// required positionals, optional positionals, then keywords.
#[derive(Clone, Debug, Default, Eq, PartialEq, Hash)]
pub struct FnArity {
    pub optional: usize,
    pub keys: Vec<SymbolId>,
    /// For CPS-flattened function types (where `optional == 0 && keys.is_empty()` and
    /// ABI presence/payload pairs plus continuation `k` have been flattened into `params`),
    /// lists the indices in `params` that correspond to optional/keyword payload slots.
    pub nullable_payloads: Vec<u32>,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub enum Type {
    Unit,
    Bool,
    Never,
    Char,
    Int(IntWidth),
    Float(FloatWidth),
    BigInt,
    String,
    Symbol,
    Datum,
    Syntax,
    Any,
    Environment,
    Operative,
    Cell(Box<Type>),
    Buffer(Box<Type>),
    Array { elem: Box<Type>, len: u64 },
    Slice(Box<Type>),
    ReadSlice(Box<Type>),
    FrozenBuffer(Box<Type>),
    /// Region-indexed scoped scratch slice (cannot escape `with-scratch`!).
    ScratchSlice {
        region: RegionId,
        elem: Box<Type>,
    },
    Continuation(Box<Type>),
    Channel(Box<Type>),
    Task(Box<Type>),
    TaskScope,
    Handle(HandleKind),
    Fn {
        params: Vec<Type>,
        arity: FnArity,
        rest: Option<Box<Type>>,
        ret: Box<Type>,
        effects: EffectRow,
    },
    /// User-defined record, sum, or opaque type instantiation.
    Named {
        def: TypeId,
        args: Vec<Type>,
    },
    /// Inference variable (resolved via unification).
    Var(TypeVarId),
    /// Quantified generic type parameter index in a `TypeScheme`.
    GenericParam(u32),
}

impl Type {
    /// Translate nominal table indices after moving a checked interface
    /// into another module graph. Type sharing through nominal edges is not
    /// followed: recursive definitions still take one pass over their fields.
    pub fn rebase_nominals(&mut self, ids: &[TypeId]) {
        self.map_nominals(&mut |id| ids[id.0 as usize]);
    }

    pub fn map_nominals(&mut self, map: &mut impl FnMut(TypeId) -> TypeId) {
        self.map_applications(&mut |id, _| *id = map(*id));
    }

    pub fn map_applications(&mut self, map: &mut impl FnMut(&mut TypeId, &mut Vec<Type>)) {
        match self {
            Type::Named { def, args } => {
                map(def, args);
                for arg in args { arg.map_applications(map); }
            }
            Type::Fn { params, rest, ret, .. } => {
                for param in params { param.map_applications(map); }
                if let Some(rest) = rest { rest.map_applications(map); }
                ret.map_applications(map);
            }
            Type::Cell(t) | Type::Buffer(t) | Type::Slice(t) | Type::ReadSlice(t)
            | Type::FrozenBuffer(t) | Type::Continuation(t) | Type::Channel(t) | Type::Task(t)
            | Type::Array { elem: t, .. } | Type::ScratchSlice { elem: t, .. } => t.map_applications(map),
            _ => {}
        }
    }

    /// Link contract for a concrete type and every nominal layout it carries.
    /// Each definition is emitted once, in first-use order: O(V + E) over the
    /// reachable type graph. Edges use canonical declaration identities rather
    /// than local numbering, so recursive layouts terminate without losing
    /// identity. https://github.com/swiftlang/swift/blob/main/docs/ABI/Mangling.rst
    pub fn linkage_contract(&self, defs: &[TypeDef], syms: &SymbolInterner) -> Fingerprint {
        let mut key = TypeIdentity {
            hash: Sha256::new(), defs, syms, effects: HashMap::new(), regions: HashMap::new(),
            nominals: Some(NominalWalk::default()), abi_mode: false,
        };
        key.ty(self);
        let mut i = 0;
        while let Some(&id) = key.nominals.as_ref().and_then(|walk| walk.queue.get(i)) {
            i += 1;
            let def = &defs[id.0 as usize];
            key.hash.update(&[1]);
            key.hash.update(&def.identity.0);
            key.kind(&def.kind);
        }
        key.hash.update(&[0]);
        key.hash.finalize()
    }

    /// Hash an ABI-canonical type descriptor into `hash`, preserving scalar signedness,
    /// fixed array lengths, nominal `abi_identity`, and `Capture` vs direct-style callable ABI,
    /// while erasing non-`Capture` effects and effect variables.
    pub fn abi_field_contract(&self, defs: &[TypeDef], syms: &SymbolInterner, hash: &mut Sha256) {
        let mut key = TypeIdentity {
            hash: Sha256::new(), defs, syms, effects: HashMap::new(), regions: HashMap::new(),
            nominals: None, abi_mode: true,
        };
        key.ty(self);
        hash.update(&key.hash.finalize().0);
    }

    pub fn is_scalar(&self) -> bool {
        matches!(
            self,
            Type::Unit | Type::Bool | Type::Never | Type::Char | Type::Int(_) | Type::Float(_) | Type::Symbol
        )
    }

    pub fn is_heap_ref(&self) -> bool {
        matches!(
            self,
            Type::BigInt
                | Type::String
                | Type::Datum
                | Type::Syntax
                | Type::Environment
                | Type::Operative
                | Type::Cell(_)
                | Type::Buffer(_)
                | Type::Array { .. }
                | Type::FrozenBuffer(_)
                | Type::Continuation(_)
                | Type::Channel(_)
                | Type::Task(_)
                | Type::TaskScope
                | Type::Handle(_)
                | Type::Fn { .. }
                | Type::Named { .. }
        )
    }

    /// Returns true if the value fits in a single unboxed 64-bit register (scalar or ref).
    pub fn is_word_sized(&self) -> bool {
        self.is_scalar() || self.is_heap_ref()
    }

    pub fn contains_region(&self, target: RegionId) -> bool {
        match self {
            Type::ScratchSlice { region, elem } => *region == target || elem.contains_region(target),
            Type::Cell(t)
            | Type::Buffer(t)
            | Type::Array { elem: t, .. }
            | Type::Slice(t)
            | Type::ReadSlice(t)
            | Type::FrozenBuffer(t)
            | Type::Continuation(t)
            | Type::Channel(t)
            | Type::Task(t) => t.contains_region(target),
            Type::Fn { params, rest, ret, .. } => {
                params.iter().any(|p| p.contains_region(target))
                    || rest.as_ref().map(|r| r.contains_region(target)).unwrap_or(false)
                    || ret.contains_region(target)
            }
            Type::Named { args, .. } => args.iter().any(|a| a.contains_region(target)),
            _ => false,
        }
    }

    pub fn contains_any_scratch(&self) -> bool {
        self.contains_any_scratch_inner(None, &mut std::collections::HashSet::new())
    }

    pub fn contains_any_scratch_with_defs(&self, defs: &[TypeDef]) -> bool {
        self.contains_any_scratch_inner(Some(defs), &mut std::collections::HashSet::new())
    }

    /// Returns whether values of this type may safely cross isolate boundaries.
    /// Unresolved `Type::Var` / `Type::GenericParam` return `true` tentatively and are
    /// re-validated after unification and monomorphization.
    pub fn is_sendable(&self, defs: &[TypeDef]) -> bool {
        self.is_sendable_inner(defs, &mut std::collections::HashSet::new(), 0)
    }

    fn subst_generic_params(&self, args: &[Type]) -> Type {
        if args.is_empty() {
            return self.clone();
        }
        match self {
            Type::GenericParam(idx) => args.get(*idx as usize).cloned().unwrap_or_else(|| self.clone()),
            Type::Cell(t) => Type::Cell(Box::new(t.subst_generic_params(args))),
            Type::Buffer(t) => Type::Buffer(Box::new(t.subst_generic_params(args))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(elem.subst_generic_params(args)), len: *len },
            Type::Slice(t) => Type::Slice(Box::new(t.subst_generic_params(args))),
            Type::ReadSlice(t) => Type::ReadSlice(Box::new(t.subst_generic_params(args))),
            Type::FrozenBuffer(t) => Type::FrozenBuffer(Box::new(t.subst_generic_params(args))),
            Type::ScratchSlice { region, elem } => {
                Type::ScratchSlice { region: *region, elem: Box::new(elem.subst_generic_params(args)) }
            }
            Type::Continuation(t) => Type::Continuation(Box::new(t.subst_generic_params(args))),
            Type::Channel(t) => Type::Channel(Box::new(t.subst_generic_params(args))),
            Type::Task(t) => Type::Task(Box::new(t.subst_generic_params(args))),
            Type::Named { def, args: inner } => Type::Named {
                def: *def,
                args: inner.iter().map(|a| a.subst_generic_params(args)).collect(),
            },
            Type::Fn { params, arity, rest, ret, effects } => Type::Fn {
                params: params.iter().map(|p| p.subst_generic_params(args)).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(r.subst_generic_params(args))),
                ret: Box::new(ret.subst_generic_params(args)),
                effects: effects.clone(),
            },
            _ => self.clone(),
        }
    }

    fn is_sendable_inner(
        &self,
        defs: &[TypeDef],
        visiting: &mut std::collections::HashSet<(TypeId, Vec<Type>)>,
        depth: usize,
    ) -> bool {
        const MAX_SENDABLE_DEPTH: usize = 64;
        if depth >= MAX_SENDABLE_DEPTH {
            return false;
        }
        match self {
            Type::Unit
            | Type::Bool
            | Type::Never
            | Type::Char
            | Type::Int(_)
            | Type::Float(_)
            | Type::BigInt
            | Type::String
            | Type::Symbol
            | Type::Datum
            | Type::Syntax
            | Type::Any
            | Type::Var(_)
            | Type::GenericParam(_)
            | Type::Handle(HandleKind::TcpListener | HandleKind::TcpStream) => true,
            Type::FrozenBuffer(e) | Type::Channel(e) => e.is_sendable_inner(defs, visiting, depth + 1),
            Type::Named { def, args } => {
                let Some(td) = defs.get(def.0 as usize) else {
                    return false;
                };
                if !td.is_sendable {
                    return false;
                }
                let key = (*def, args.clone());
                if !visiting.insert(key.clone()) {
                    return true;
                }
                let ok = args.iter().all(|a| a.is_sendable_inner(defs, visiting, depth + 1))
                    && match td.kind.effective() {
                        TypeDefKind::Record(rec) => rec.fields.iter().all(|f| {
                            !f.mutable
                                && f.ty
                                    .subst_generic_params(args)
                                    .is_sendable_inner(defs, visiting, depth + 1)
                        }),
                        TypeDefKind::Sum(sum) => sum.variants.iter().all(|v| {
                            v.fields.iter().all(|ft| {
                                ft.subst_generic_params(args)
                                    .is_sendable_inner(defs, visiting, depth + 1)
                            })
                        }),
                        TypeDefKind::Opaque { .. } => false,
                    };
                visiting.remove(&key);
                ok
            }
            Type::Cell(_)
            | Type::Buffer(_)
            | Type::Array { .. }
            | Type::Slice(_)
            | Type::ReadSlice(_)
            | Type::ScratchSlice { .. }
            | Type::Fn { .. }
            | Type::Continuation(_)
            | Type::Environment
            | Type::Operative
            | Type::Task(_)
            | Type::TaskScope
            | Type::Handle(HandleKind::File | HandleKind::Process) => false,
        }
    }

    fn contains_any_scratch_inner(
        &self,
        defs: Option<&[TypeDef]>,
        visiting: &mut std::collections::HashSet<TypeId>,
    ) -> bool {
        match self {
            Type::ScratchSlice { .. } => true,
            Type::Cell(t)
            | Type::Buffer(t)
            | Type::Array { elem: t, .. }
            | Type::Slice(t)
            | Type::ReadSlice(t)
            | Type::FrozenBuffer(t)
            | Type::Continuation(t)
            | Type::Channel(t)
            | Type::Task(t) => t.contains_any_scratch_inner(defs, visiting),
            Type::Fn { params, rest, ret, .. } => {
                params.iter().any(|p| p.contains_any_scratch_inner(defs, visiting))
                    || rest.as_ref().is_some_and(|r| r.contains_any_scratch_inner(defs, visiting))
                    || ret.contains_any_scratch_inner(defs, visiting)
            }
            Type::Named { def, args } => {
                if args.iter().any(|a| a.contains_any_scratch_inner(defs, visiting)) {
                    return true;
                }
                if let Some(defs) = defs {
                    if visiting.insert(*def) {
                        let found = defs.get(def.0 as usize).is_some_and(|td| match td.kind.effective() {
                            TypeDefKind::Record(rec) => rec
                                .fields
                                .iter()
                                .any(|f| f.ty.contains_any_scratch_inner(Some(defs), visiting)),
                            TypeDefKind::Sum(sum) => sum.variants.iter().any(|v| {
                                v.fields
                                    .iter()
                                    .any(|f| f.contains_any_scratch_inner(Some(defs), visiting))
                            }),
                            TypeDefKind::Opaque { .. } => false,
                        });
                        visiting.remove(def);
                        if found {
                            return true;
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    pub fn format(&self, syms: &SymbolInterner, defs: &[TypeDef]) -> String {
        let mut out = String::new();
        self.write_fmt(&mut out, syms, defs, None);
        out
    }

    /// Formats this type with alpha-normalized effect and region variable IDs
    /// (`e0`, `e1`, ...; `r0`, `r1`, ...) in first-use order, matching `linkage_contract`.
    pub fn format_canonical(&self, syms: &SymbolInterner, defs: &[TypeDef]) -> String {
        let mut out = String::new();
        let mut norm = CanonicalVarFmt::default();
        self.write_fmt(&mut out, syms, defs, Some(&mut norm));
        out
    }

    fn write_fmt(
        &self,
        out: &mut String,
        syms: &SymbolInterner,
        defs: &[TypeDef],
        mut norm: Option<&mut CanonicalVarFmt>,
    ) {
        match self {
            Type::Unit => out.push_str("Unit"),
            Type::Bool => out.push_str("Bool"),
            Type::Never => out.push_str("Never"),
            Type::Char => out.push_str("Char"),
            Type::Int(w) => out.push_str(w.name()),
            Type::Float(w) => out.push_str(w.name()),
            Type::BigInt => out.push_str("BigInt"),
            Type::String => out.push_str("String"),
            Type::Symbol => out.push_str("Symbol"),
            Type::Datum => out.push_str("Datum"),
            Type::Syntax => out.push_str("Syntax"),
            Type::Any => out.push_str("Any"),
            Type::Environment => out.push_str("Environment"),
            Type::Operative => out.push_str("Operative"),
            Type::Cell(t) => {
                out.push_str("(Cell ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::Buffer(t) => {
                out.push_str("(Buffer ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::Array { elem, len } => {
                out.push_str("(Array ");
                elem.write_fmt(out, syms, defs, norm.as_deref_mut());
                let _ = write!(out, " {len})");
            }
            Type::Slice(t) => {
                out.push_str("(Slice ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::ReadSlice(t) => {
                out.push_str("(ReadSlice ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::FrozenBuffer(t) => {
                out.push_str("(FrozenBuffer ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::ScratchSlice { region, elem } => {
                if let Some(n) = norm.as_deref_mut() {
                    let r = n.region(*region);
                    let _ = write!(out, "(ScratchSlice r{r} ");
                } else {
                    let _ = write!(out, "(ScratchSlice {region} ");
                }
                elem.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::Continuation(t) => {
                out.push_str("(Continuation ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::Channel(t) => {
                out.push_str("(Channel ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::Task(t) => {
                out.push_str("(Task ");
                t.write_fmt(out, syms, defs, norm.as_deref_mut());
                out.push(')');
            }
            Type::TaskScope => out.push_str("TaskScope"),
            Type::Handle(k) => {
                let _ = write!(out, "Handle::{k:?}");
            }
            Type::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
            } => {
                out.push_str("(Fn (");
                let positional = params.len() - arity.keys.len();
                let required = positional - arity.optional;
                let mut sep = "";
                for (i, p) in params[..positional].iter().enumerate() {
                    out.push_str(sep);
                    if i == required {
                        out.push_str("&optional ");
                    }
                    p.write_fmt(out, syms, defs, norm.as_deref_mut());
                    sep = " ";
                }
                if let Some(r) = rest {
                    out.push_str(sep);
                    out.push_str("&rest ");
                    r.write_fmt(out, syms, defs, norm.as_deref_mut());
                    sep = " ";
                }
                if !arity.keys.is_empty() {
                    out.push_str(sep);
                    out.push_str("&key");
                    for (key, ty) in arity.keys.iter().zip(&params[positional..]) {
                        let _ = write!(out, " ({} ", syms.resolve(*key));
                        ty.write_fmt(out, syms, defs, norm.as_deref_mut());
                        out.push(')');
                    }
                }
                out.push_str(") ");
                ret.write_fmt(out, syms, defs, norm.as_deref_mut());
                if !effects.concrete.is_pure() || !effects.vars.is_empty() {
                    out.push_str(" ! ");
                    let mut first = true;
                    if !effects.concrete.is_pure() {
                        let _ = write!(out, "{}", effects.concrete);
                        first = false;
                    }
                    if let Some(n) = norm.as_deref_mut() {
                        for vid in n.effect_row(&effects.vars) {
                            if !first {
                                out.push_str(" | ");
                            }
                            let _ = write!(out, "e{vid}");
                            first = false;
                        }
                    } else {
                        for v in &effects.vars {
                            if !first {
                                out.push_str(" | ");
                            }
                            let _ = write!(out, "e{}", v.0);
                            first = false;
                        }
                    }
                }
                out.push(')');
            }
            Type::Named { def, args } => {
                let name = defs
                    .get(def.0 as usize)
                    .map(|d| syms.resolve(d.name))
                    .unwrap_or("<type>");
                if args.is_empty() {
                    out.push_str(name);
                } else {
                    out.push('(');
                    out.push_str(name);
                    for a in args {
                        out.push(' ');
                        a.write_fmt(out, syms, defs, norm.as_deref_mut());
                    }
                    out.push(')');
                }
            }
            Type::Var(v) => {
                let _ = write!(out, "{v}");
            }
            Type::GenericParam(i) => {
                let _ = write!(out, "'T{i}");
            }
        }
    }

    pub fn children(&self) -> impl Iterator<Item = &Type> {
        let (args, rest, ret): (&[Type], _, _) = match self {
            Type::Cell(t) | Type::Buffer(t) | Type::Slice(t) | Type::ReadSlice(t)
            | Type::FrozenBuffer(t) | Type::Continuation(t) | Type::Channel(t) | Type::Task(t)
            | Type::Array { elem: t, .. } | Type::ScratchSlice { elem: t, .. } => (std::slice::from_ref(t.as_ref()), None, None),
            Type::Fn { params, rest, ret, .. } => (params, rest.as_deref(), Some(ret.as_ref())),
            Type::Named { args, .. } => (args, None, None),
            _ => (&[], None, None),
        };
        args.iter().chain(rest).chain(ret)
    }

    pub fn has_generic_or_var(&self) -> bool {
        matches!(self, Type::Var(_) | Type::GenericParam(_)) || self.children().any(Type::has_generic_or_var)
    }

    pub fn needs_exact_native_tag(&self) -> bool {
        matches!(
            self,
            Type::Array { .. }
                | Type::Fn { .. }
                | Type::Cell(_)
                | Type::Buffer(_)
                | Type::Slice(_)
                | Type::ReadSlice(_)
                | Type::FrozenBuffer(_)
                | Type::ScratchSlice { .. }
                | Type::Continuation(_)
                | Type::Channel(_)
                | Type::Task(_)
                | Type::Named { .. }
        )
    }
}

/// Rank-1 polymorphic type scheme.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypeScheme {
    pub type_params: Vec<SymbolId>,
    pub effect_params: Vec<EffectVarId>,
    pub body: Type,
}

impl TypeScheme {
    pub fn mono(ty: Type) -> Self {
        Self {
            type_params: Vec::new(),
            effect_params: Vec::new(),
            body: ty,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FieldDef {
    pub name: SymbolId,
    pub ty: Type,
    pub mutable: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RecordDef {
    pub fields: Vec<FieldDef>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VariantDef {
    pub name: SymbolId,
    pub tag: u32,
    pub fields: Vec<Type>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SumDef {
    pub variants: Vec<VariantDef>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum TypeDefKind {
    Record(RecordDef),
    Sum(SumDef),
    Opaque { underlying: Option<Box<TypeDefKind>> },
}

impl TypeDefKind {
    /// Unwraps any `Opaque { underlying: Some(..) }` layers to reach the concrete representation.
    pub fn effective(&self) -> &TypeDefKind {
        let mut cur = self;
        while let TypeDefKind::Opaque { underlying: Some(inner) } = cur {
            cur = inner;
        }
        cur
    }

    pub fn effective_mut(&mut self) -> &mut TypeDefKind {
        let mut cur = self;
        while let TypeDefKind::Opaque { underlying: Some(inner) } = cur {
            cur = inner;
        }
        cur
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypeDef {
    pub id: TypeId,
    /// Exact nominal linkage identity (preserves effect rows for `Any` casts).
    pub identity: Fingerprint,
    /// ABI-canonical nominal identity (erases non-`Capture` effects and effect vars
    /// inside `Type::Fn` arguments so effect-polymorphic nominals share one WasmGC layout).
    pub abi_identity: Fingerprint,
    pub name: SymbolId,
    pub type_params: Vec<SymbolId>,
    pub kind: TypeDefKind,
    pub derived_eq: bool,
    pub is_sendable: bool,
}

impl TypeDef {
    pub fn rebase_nominals(&mut self, ids: &[TypeId]) {
        self.map_nominals(&mut |id| ids[id.0 as usize]);
    }

    pub fn map_nominals(&mut self, map: &mut impl FnMut(TypeId) -> TypeId) {
        self.id = map(self.id);
        self.map_field_applications(&mut |id, _| *id = map(*id));
    }

    pub fn map_field_applications(&mut self, map: &mut impl FnMut(&mut TypeId, &mut Vec<Type>)) {
        fn fields(kind: &mut TypeDefKind, map: &mut impl FnMut(&mut TypeId, &mut Vec<Type>)) {
            match kind {
                TypeDefKind::Record(record) => {
                    for field in &mut record.fields { field.ty.map_applications(map); }
                }
                TypeDefKind::Sum(sum) => {
                    for field in sum.variants.iter_mut().flat_map(|variant| &mut variant.fields) {
                        field.map_applications(map);
                    }
                }
                TypeDefKind::Opaque { underlying } => {
                    if let Some(kind) = underlying { fields(kind, map); }
                }
            }
        }
        fields(&mut self.kind, map);
    }

    pub fn declaration_identity(module: &str, name: &str, occurrence: u32) -> Fingerprint {
        let mut key = Sha256::new();
        key.update_str("Flisp nominal declaration");
        key.update_str(module);
        key.update_str(name);
        key.update_u32(occurrence);
        key.finalize()
    }

    /// Identity of a concrete instance, not a hash of its display name.
    /// Nominals identify their declaration without recursively expanding
    /// fields, so a recursive type uses the same identity at each occurrence.
    /// https://github.com/swiftlang/swift/blob/main/docs/ABI/Mangling.rst
    pub fn specialized_identity(&self, args: &[Type], defs: &[TypeDef], syms: &SymbolInterner) -> Fingerprint {
        let mut key = TypeIdentity {
            hash: Sha256::new(), defs, syms, effects: HashMap::new(), regions: HashMap::new(),
            nominals: None, abi_mode: false,
        };
        key.hash.update_str("Flisp nominal application");
        key.hash.update(&self.identity.0);
        key.types(args);
        key.hash.finalize()
    }

    /// ABI-canonical nominal identity for a concrete specialization, erasing non-`Capture`
    /// effects and effect variables inside `Type::Fn` arguments.
    pub fn specialized_abi_identity(&self, args: &[Type], defs: &[TypeDef], syms: &SymbolInterner) -> Fingerprint {
        let mut key = TypeIdentity {
            hash: Sha256::new(), defs, syms, effects: HashMap::new(), regions: HashMap::new(),
            nominals: None, abi_mode: true,
        };
        key.hash.update_str("Flisp nominal application");
        key.hash.update(&self.abi_identity.0);
        key.types(args);
        key.hash.finalize()
    }
}

#[derive(Default)]
struct CanonicalVarFmt {
    effects: HashMap<EffectVarId, u32>,
    regions: HashMap<RegionId, u32>,
}

impl CanonicalVarFmt {
    fn effect_row(&mut self, vars: &[EffectVarId]) -> Vec<u32> {
        let mut out = Vec::with_capacity(vars.len());
        let mut unseen = Vec::new();
        for &v in vars {
            if let Some(&id) = self.effects.get(&v) {
                out.push(id);
            } else {
                unseen.push(v);
            }
        }
        for v in unseen {
            let next = self.effects.len() as u32;
            let id = *self.effects.entry(v).or_insert(next);
            out.push(id);
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    fn region(&mut self, var: RegionId) -> u32 {
        let next = self.regions.len() as u32;
        *self.regions.entry(var).or_insert(next)
    }
}

#[derive(Default)]
struct NominalWalk {
    seen: HashSet<TypeId>,
    queue: Vec<TypeId>,
}

struct TypeIdentity<'a> {
    hash: Sha256,
    defs: &'a [TypeDef],
    syms: &'a SymbolInterner,
    effects: HashMap<EffectVarId, u64>,
    regions: HashMap<RegionId, u64>,
    nominals: Option<NominalWalk>,
    abi_mode: bool,
}

impl TypeIdentity<'_> {
    fn kind(&mut self, kind: &TypeDefKind) {
        match kind {
            TypeDefKind::Record(record) => {
                self.hash.update(&[0]);
                self.hash.update_u64(record.fields.len() as u64);
                for field in &record.fields {
                    self.hash.update_str(self.syms.resolve(field.name));
                    self.hash.update(&[u8::from(field.mutable)]);
                    self.ty(&field.ty);
                }
            }
            TypeDefKind::Sum(sum) => {
                self.hash.update(&[1]);
                self.hash.update_u64(sum.variants.len() as u64);
                for variant in &sum.variants {
                    self.hash.update_str(self.syms.resolve(variant.name));
                    self.hash.update_u32(variant.tag);
                    self.types(&variant.fields);
                }
            }
            TypeDefKind::Opaque { underlying } => {
                self.hash.update(&[2, u8::from(underlying.is_some())]);
                if let Some(kind) = underlying { self.kind(kind); }
            }
        }
    }

    fn types(&mut self, types: &[Type]) {
        self.hash.update_u64(types.len() as u64);
        for ty in types { self.ty(ty); }
    }

    fn variable<T: Eq + std::hash::Hash>(seen: &mut HashMap<T, u64>, var: T) -> u64 {
        let i = seen.len() as u64;
        *seen.entry(var).or_insert(i)
    }

    fn ty(&mut self, ty: &Type) {
        use Type::*;
        let tag = match ty {
            Unit => 0, Bool => 1, Never => 2, Char => 3, Int(_) => 4, Float(_) => 5,
            BigInt => 6, String => 7, Symbol => 8, Datum => 9, Syntax => 10, Any => 11,
            Environment => 12, Operative => 13, Cell(_) => 14, Buffer(_) => 15, Array { .. } => 16,
            Slice(_) => 17, ReadSlice(_) => 18, FrozenBuffer(_) => 19, ScratchSlice { .. } => 20,
            Continuation(_) => 21, Channel(_) => 22, Task(_) => 23, TaskScope => 24,
            Handle(_) => 25, Fn { .. } => 26, Named { .. } => 27, GenericParam(_) => 28,
            Var(_) => unreachable!("inference variable in a concrete type identity"),
        };
        self.hash.update(&[tag]);
        match ty {
            Int(width) => self.hash.update(&[*width as u8]),
            Float(width) => self.hash.update(&[*width as u8]),
            Handle(kind) => self.hash.update(&[*kind as u8]),
            Cell(elem) | Buffer(elem) | Slice(elem) | ReadSlice(elem) | FrozenBuffer(elem)
            | Continuation(elem) | Channel(elem) | Task(elem) => self.ty(elem),
            Array { elem, len } => {
                self.hash.update_u64(*len);
                self.ty(elem);
            }
            ScratchSlice { region, elem } => {
                self.hash.update_u64(Self::variable(&mut self.regions, *region));
                self.ty(elem);
            }
            Named { def, args } => {
                let fp = if self.abi_mode {
                    self.defs[def.0 as usize].abi_identity.0
                } else {
                    self.defs[def.0 as usize].identity.0
                };
                self.hash.update(&fp);
                if let Some(walk) = &mut self.nominals && walk.seen.insert(*def) {
                    walk.queue.push(*def);
                }
                self.types(args);
            }
            Fn { params, arity, rest, ret, effects } => {
                self.hash.update_u64(arity.optional as u64);
                self.hash.update_u64(arity.keys.len() as u64);
                for &keyword in &arity.keys { self.hash.update_str(self.syms.resolve(keyword)); }
                self.hash.update(&[u8::from(rest.is_some())]);
                if let Some(rest) = rest { self.ty(rest); }
                self.types(params);
                self.ty(ret);
                if self.abi_mode {
                    self.hash.update(&[u8::from(effects.concrete.contains(flisp_common::Effect::Capture))]);
                } else {
                    self.hash.update_u32(u32::from(effects.concrete.bits()));
                    let mut mapped = Vec::with_capacity(effects.vars.len());
                    let mut unseen = Vec::new();
                    for &var in &effects.vars {
                        if let Some(&id) = self.effects.get(&var) {
                            mapped.push(id);
                        } else {
                            unseen.push(var);
                        }
                    }
                    for var in unseen {
                        mapped.push(Self::variable(&mut self.effects, var));
                    }
                    mapped.sort_unstable();
                    mapped.dedup();
                    self.hash.update_u64(mapped.len() as u64);
                    for id in mapped {
                        self.hash.update_u64(id);
                    }
                }
            }
            GenericParam(id) => self.hash.update_u32(*id),
            _ => {}
        }
    }
}
