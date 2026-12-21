use crate::ids::{BindingId, BlockId, DescId, FuncId, TypeId, ValueId};
use crate::intrinsic::Intrinsic;
use crate::layout::TypeDescriptor;
use crate::types::{FloatWidth, HandleKind, IntWidth, Type, TypeDef};
use flisp_common::{BigInt, EffectSet, Fingerprint, OriginId, SymbolId, SymbolInterner};
use flisp_syntax::{Datum, Syntax};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const EXACT_TYPE_TAG: u64 = 1 << 63;
const EXACT_TYPE_TAG_REF: u64 = 1 << 62;
pub const NATIVE_FN_TAG_BIT: u8 = 61;
const NATIVE_FN_TAG: u64 = 1 << NATIVE_FN_TAG_BIT;
const EXACT_TYPE_FAMILY_SHIFT: u32 = 55;
const EXACT_TYPE_FAMILY_MASK: u64 = 0x3F;
const EXACT_TYPE_INDEX_LIMIT: u64 = 1u64 << EXACT_TYPE_FAMILY_SHIFT;
const FN_EFFECT_MASK: u64 = u16::MAX as u64;

/// Built-in family code (0 = Named, 1..=39 = built-in tag) embedded in exact non-callable tags.
pub fn native_type_family(ty: &Type) -> u8 {
    let raw = native_type_tag(ty);
    if raw <= 39 { raw as u8 } else { 0 }
}

/// Number a symbolic tag in the current image. Callables share an invariant
/// slot shape but keep their own effect bits for the inline subset check.
/// Non-callable exact tags pack a 6-bit built-in family code in bits 55..=60.
pub fn exact_native_type_tag(
    index: u64,
    reference: bool,
    family: u8,
    effects: Option<EffectSet>,
) -> Option<u64> {
    let bits = EXACT_TYPE_TAG | if reference { EXACT_TYPE_TAG_REF } else { 0 };
    match effects {
        Some(effects) if index < NATIVE_FN_TAG >> u16::BITS => {
            Some(bits | NATIVE_FN_TAG | (index << u16::BITS) | u64::from(effects.bits()))
        }
        None if index < EXACT_TYPE_INDEX_LIMIT => {
            let fam = (u64::from(family) & EXACT_TYPE_FAMILY_MASK) << EXACT_TYPE_FAMILY_SHIFT;
            Some(bits | fam | index)
        }
        _ => None,
    }
}
/// Deterministic 54-bit exact-tag index (with bit 54 set so it never collides with
/// sequential indices `0..2^54`) derived from a type's canonical SHA-256 `Fingerprint`.
pub fn exact_tag_id_from_fingerprint(fp: Fingerprint) -> u64 {
    let lo = u64::from_le_bytes(fp.0[0..8].try_into().unwrap());
    (1u64 << 54) | (lo & ((1u64 << 54) - 1))
}

/// Deterministic 44-bit exact callable shape index (with bit 44 set so it never collides with
/// sequential callable indices `0..2^44`) derived from a callable shape's SHA-256 `Fingerprint`.
pub fn exact_fn_shape_id_from_fingerprint(fp: Fingerprint) -> u64 {
    let lo = u64::from_le_bytes(fp.0[0..8].try_into().unwrap());
    (1u64 << 44) | (lo & ((1u64 << 44) - 1))
}

fn type_is_structural_builtin(ty: &Type) -> bool {
    match ty {
        Type::Named { .. } | Type::Var(_) | Type::GenericParam(_) => false,
        Type::Fn { params, arity, rest, ret, .. } => {
            arity.keys.is_empty()
                && params.iter().all(type_is_structural_builtin)
                && rest.as_deref().is_none_or(type_is_structural_builtin)
                && type_is_structural_builtin(ret)
        }
        Type::Cell(t)
        | Type::Buffer(t)
        | Type::Array { elem: t, .. }
        | Type::FrozenBuffer(t)
        | Type::Slice(t)
        | Type::ReadSlice(t)
        | Type::ScratchSlice { elem: t, .. }
        | Type::Continuation(t)
        | Type::Channel(t)
        | Type::Task(t) => type_is_structural_builtin(t),
        _ => true,
    }
}

/// Exact identities for dynamic casts involving arrays and callable signatures.
/// A callable tag contains its invariant slot shape and its effect upper bound.
/// This makes a checked cast a masked comparison, including in standalone code.
#[derive(Default)]
pub struct NativeTypeTags {
    tags: HashMap<Arc<Type>, u64>,
    types: Vec<Arc<Type>>,
    by_tag: HashMap<u64, Arc<Type>>,
    fn_shapes: HashMap<Type, usize>,
    fn_types: HashMap<u64, Arc<Type>>,
    type_defs: Vec<TypeDef>,
    syms: SymbolInterner,
    has_context: bool,
}

impl NativeTypeTags {
    pub fn with_context(type_defs: &[TypeDef], syms: &SymbolInterner) -> Self {
        Self {
            type_defs: type_defs.to_vec(),
            syms: syms.clone(),
            has_context: true,
            ..Self::default()
        }
    }

    pub fn tag(&mut self, ty: &Type) -> u64 {
        if !ty.needs_exact_native_tag() {
            return native_type_tag(ty);
        }
        if let Some(&tag) = self.tags.get(ty) {
            return tag;
        }
        let ty = Arc::new(ty.clone());
        let reference = type_is_gc_heap_ref(&ty);
        let tag = if let Type::Fn { effects, .. } = ty.as_ref() {
            let mut shape = ty.as_ref().clone();
            let Type::Fn { effects: shape_effects, .. } = &mut shape else { unreachable!() };
            *shape_effects = flisp_common::EffectRow::pure();
            let index = if self.has_context || type_is_structural_builtin(&shape) {
                exact_fn_shape_id_from_fingerprint(shape.linkage_contract(&self.type_defs, &self.syms))
            } else {
                let next = self.fn_shapes.len();
                *self.fn_shapes.entry(shape).or_insert(next) as u64
            };
            let tag = exact_native_type_tag(index, reference, 24, Some(effects.upper_bound()))
                .expect("native callable type table exhausted");
            self.fn_types.entry(tag).or_insert_with(|| ty.clone());
            tag
        } else {
            let index = if self.has_context || type_is_structural_builtin(&ty) {
                exact_tag_id_from_fingerprint(ty.linkage_contract(&self.type_defs, &self.syms))
            } else {
                self.types.len() as u64
            };
            let family = native_type_family(&ty);
            let tag = exact_native_type_tag(index, reference, family, None)
                .expect("native type table exhausted");
            self.types.push(ty.clone());
            self.by_tag.insert(tag, ty.clone());
            tag
        };
        self.tags.insert(ty, tag);
        tag
    }

    /// Types in registration order for recreating the same native tag table.
    /// Callable records are ordered by shape index and then their effect bits.
    pub fn exact_types(&self) -> Vec<(u64, &Type)> {
        let mut types = Vec::with_capacity(self.types.len() + self.fn_types.len());
        types.extend(self.types.iter().map(|ty| (self.tags[ty], ty.as_ref())));
        types.extend(self.fn_types.iter().map(|(&tag, ty)| (tag, ty.as_ref())));
        types[self.types.len()..].sort_unstable_by_key(|&(tag, _)| tag);
        types
    }

    pub fn resolve(&self, tag: u64) -> Option<&Type> {
        if tag & EXACT_TYPE_TAG == 0 {
            None
        } else if tag & NATIVE_FN_TAG != 0 {
            self.fn_types.get(&tag).map(Arc::as_ref)
        } else {
            self.by_tag.get(&tag).map(Arc::as_ref)
        }
    }
}

pub const fn native_cast_mask(expected: u64) -> u64 {
    if expected & NATIVE_FN_TAG != 0 { !(expected & FN_EFFECT_MASK) } else { u64::MAX }
}

pub const fn native_cast_matches(actual: u64, expected: u64) -> bool {
    (actual ^ expected) & native_cast_mask(expected) == 0
}

/// Whether the payload of a native `Any` box must be traced.
pub fn native_tag_is_gc_heap_ref(tag: u64) -> bool {
    if tag & EXACT_TYPE_TAG != 0 {
        tag & EXACT_TYPE_TAG_REF != 0
    } else {
        matches!(tag, 17 | 23 | 24 | 25 | 26 | 28 | 29 | 30 | 34) || tag >= 0x1_0000_0000
    }
}

pub fn native_tag_is_exact(tag: u64) -> bool {
    tag & EXACT_TYPE_TAG != 0
}

/// Native representation tag for built-ins, or the construction family for an array.
/// Use `NativeTypeTags::tag` when checking run-time type identity.
pub fn native_type_tag(ty: &Type) -> u64 {
    match ty {
        Type::Unit => 1,
        Type::Bool => 2,
        Type::Char => 3,
        Type::Int(IntWidth::I8) => 4,
        Type::Int(IntWidth::I16) => 5,
        Type::Int(IntWidth::I32) => 6,
        Type::Int(IntWidth::I64) => 7,
        Type::Int(IntWidth::ISize) => 8,
        Type::Int(IntWidth::U8) => 9,
        Type::Int(IntWidth::U16) => 10,
        Type::Int(IntWidth::U32) => 11,
        Type::Int(IntWidth::U64) => 12,
        Type::Int(IntWidth::USize) => 13,
        Type::Float(FloatWidth::F32) => 14,
        Type::Float(FloatWidth::F64) => 15,
        Type::BigInt => 16,
        Type::String => 17,
        Type::Symbol => 18,
        Type::Datum => 19,
        Type::Syntax => 20,
        Type::Environment => 21,
        Type::Operative => 22,
        Type::Continuation(_) => 23,
        Type::Fn { .. } => 24,
        Type::Cell(_) => 25,
        Type::Buffer(_) => 26,
        Type::FrozenBuffer(_) => 27,
        Type::Slice(_) => 28,
        Type::ReadSlice(_) => 29,
        Type::Any => 30,
        Type::ScratchSlice { .. } => 31,
        Type::Channel(_) => 32,
        Type::Task(_) => 33,
        Type::Array { .. } => 34,
        Type::TaskScope => 35,
        Type::Handle(HandleKind::File) => 36,
        Type::Handle(HandleKind::TcpListener) => 37,
        Type::Handle(HandleKind::TcpStream) => 38,
        Type::Handle(HandleKind::Process) => 39,
        Type::Named { def, .. } => 0x1_0000_0000u64 | (def.0 as u64),
        _ => 30,
    }
}

pub fn native_type_tag_name(tag: u64) -> &'static str {
    match tag {
        1 => "Unit",
        2 => "Bool",
        3 => "Char",
        4 => "I8",
        5 => "I16",
        6 => "I32",
        7 => "I64",
        8 => "ISize",
        9 => "U8",
        10 => "U16",
        11 => "U32",
        12 => "U64",
        13 => "USize",
        14 => "F32",
        15 => "F64",
        16 => "BigInt",
        17 => "String",
        18 => "Symbol",
        19 => "Datum",
        20 => "Syntax",
        21 => "Environment",
        22 => "Operative",
        23 => "Continuation",
        24 => "Fn",
        25 => "Cell",
        26 => "Buffer",
        27 => "FrozenBuffer",
        28 => "Slice",
        29 => "ReadSlice",
        30 => "Any",
        31 => "ScratchBuffer",
        32 => "Channel",
        33 => "Task",
        34 => "Array",
        35 => "TaskScope",
        36 => "FileHandle",
        37 => "TcpListener",
        38 => "TcpStream",
        39 => "ProcessHandle",
        _ => "Named",
    }
}

/// Returns true if a value of this `Type` holds a managed GC `HeapRef` pointer
/// that must be traced & updated on relocation in native shadow root frames.
pub fn type_is_gc_heap_ref(ty: &Type) -> bool {
    matches!(
        ty,
        Type::String
            | Type::Cell(_)
            | Type::Buffer(_)
            | Type::Array { .. }
            | Type::Slice(_)
            | Type::ReadSlice(_)
            | Type::Named { .. }
            | Type::Fn { .. }
            | Type::Continuation(_)
            | Type::Any
    )
}

/// ABI entry convention chosen for an SSA function based on its effect summary (Section 7.2).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum EntryConvention {
    /// Registers & stack slots, direct unboxed scalar call/return, `musttail` / `jmp` tail calls.
    TypedNative,
    /// Native frames whose effects permit continuation capture or suspension.
    Resumable,
}

#[derive(Clone, Debug)]
pub enum SsaConst {
    Unit,
    Bool(bool),
    Char(char),
    Int(i64, IntWidth),
    UInt(u64, IntWidth),
    Float(f64, FloatWidth),
    BigInt(BigInt),
    String(String),
    Symbol(SymbolId),
    Datum(Datum),
    Syntax(Syntax),
    FuncRef(FuncId),
    NullRef,
}

pub fn wrapped_int(bits: u64, width: IntWidth) -> SsaConst {
    let shift = 64 - width.bits();
    let bits = bits << shift;
    if width.is_signed() {
        SsaConst::Int((bits as i64) >> shift, width)
    } else {
        SsaConst::UInt(bits >> shift, width)
    }
}

pub fn fold_int_binary(op: Intrinsic, x: u64, y: u64, width: IntWidth) -> Option<SsaConst> {
    let bits = match op {
        Intrinsic::IntAdd => x.wrapping_add(y),
        Intrinsic::IntSub => x.wrapping_sub(y),
        Intrinsic::IntMul => x.wrapping_mul(y),
        Intrinsic::BitAnd => x & y,
        Intrinsic::BitOr => x | y,
        Intrinsic::BitXor => x ^ y,
        Intrinsic::Eq => return Some(SsaConst::Bool(x == y)),
        Intrinsic::Ne => return Some(SsaConst::Bool(x != y)),
        Intrinsic::Lt | Intrinsic::Le | Intrinsic::Gt | Intrinsic::Ge => {
            let cmp = if width.is_signed() { (x as i64).cmp(&(y as i64)) } else { x.cmp(&y) };
            return Some(SsaConst::Bool(match op {
                Intrinsic::Lt => cmp.is_lt(),
                Intrinsic::Le => !cmp.is_gt(),
                Intrinsic::Gt => cmp.is_gt(),
                Intrinsic::Ge => !cmp.is_lt(),
                _ => unreachable!(),
            }));
        }
        _ => return None,
    };
    Some(wrapped_int(bits, width))
}

#[derive(Clone, Debug)]
pub enum InstOp {
    Const(SsaConst),
    Copy(ValueId),
    /// Fixed-width wrapping/IEEE/etc. arithmetic & intrinsics
    Intrinsic {
        op: Intrinsic,
        args: Vec<ValueId>,
    },
    /// Checked buffer/slice load (may raise BoundsError)
    CheckedLoad {
        slice: ValueId,
        index: ValueId,
        elem_ty: Type,
    },
    /// Unchecked buffer/slice load (after BCE proves `0 <= index < len`!)
    UncheckedLoad {
        base_ptr: ValueId,
        index: ValueId,
        elem_stride: u32,
        elem_ty: Type,
    },
    /// Checked buffer/slice store
    CheckedStore {
        slice: ValueId,
        index: ValueId,
        value: ValueId,
        elem_ty: Type,
    },
    /// Unchecked buffer/slice store (after BCE proves bounds!)
    UncheckedStore {
        base_ptr: ValueId,
        index: ValueId,
        value: ValueId,
        elem_stride: u32,
        elem_ty: Type,
    },
    /// Hoistable extraction of slice's data pointer (owner + offset * stride).
    /// Must NOT stay live across a GC safepoint!
    SliceDataPtr {
        slice: ValueId,
        elem_stride: u32,
    },
    /// Hoistable extraction of slice length.
    SliceLen(ValueId),
    /// Heap allocation of record/sum/closure/cell/buffer
    AllocRecord {
        type_id: TypeId,
        desc_id: DescId,
        fields: Vec<ValueId>,
    },
    AllocSum {
        type_id: TypeId,
        desc_id: DescId,
        tag: u32,
        fields: Vec<ValueId>,
    },
    LoadField {
        obj: ValueId,
        offset: u32,
        ty: Type,
    },
    StoreField {
        obj: ValueId,
        offset: u32,
        value: ValueId,
        needs_write_barrier: bool,
    },
    LoadTag(ValueId),
    /// Load field `index` from a heap-allocated sum variant (`[header | tag | field0 | ...]`).
    LoadVariantField {
        obj: ValueId,
        index: u32,
        ty: Type,
    },
    /// Closure allocation capturing free variables.
    MakeClosure {
        func: FuncId,
        captures: Vec<ValueId>,
    },
    /// Load captured variable `index` from closure environment pointer (`[header | code | arity | cap0 | ...]`).
    LoadCapture {
        env_ptr: ValueId,
        index: u32,
    },
    /// Patch a captured slot in a freshly allocated recursive closure (`letrec`).
    PatchClosureCapture {
        closure: ValueId,
        index: u32,
        value: ValueId,
    },
    CallDirect {
        func: FuncId,
        args: Vec<ValueId>,
    },
    CallIndirect {
        callee: ValueId,
        args: Vec<ValueId>,
    },
    Box {
        value: ValueId,
        desc_id: DescId,
    },
    Expect {
        value: ValueId,
        desc_id: DescId,
    },
    TryCast {
        value: ValueId,
        target_ty: Type,
    },
    /// Native zero-cost exception handler: invokes `body_closure()`, catching raises into `handler_closure(err)`.
    TryCatch {
        body_closure: ValueId,
        handler_closure: ValueId,
        error_type: Type,
    },
    /// Native continuation delimiter: records stack watermark and invokes `body_closure()`.
    WithDelimiter {
        body_closure: ValueId,
    },
    /// Native multi-shot delimited continuation capture: snapshots stack slice + regs + extents and invokes `receiver_closure(k)`.
    CallCC {
        receiver_closure: ValueId,
    },
    /// Continuation-reentrant dynamic extent enter & exit (body runs natively between them!).
    PushExtent {
        enter: ValueId,
        exit: ValueId,
        protected: bool,
    },
    PopExtent,
    /// Scoped scratch buffer allocation & protected extent scope.
    EnterScratch {
        elem_stride: u32,
        len: ValueId,
    },
    ExitScratch,
    /// First-class runtime `vau` operative backed by a native compiled function!
    MakeVau {
        func: FuncId,
        captures: Vec<ValueId>,
        syntax_param_count: u32,
    },
    /// Capture explicit lexical bindings into a first-class `Environment` (preserving exact static `Type` for native `eval`!).
    CaptureEnv {
        entries: Vec<(BindingId, SymbolId, Type, ValueId)>,
    },
    /// Invoke a first-class runtime `Operative` with unevaluated `Syntax` operands and `Environment`.
    Operate {
        operative: ValueId,
        env: ValueId,
        operands: Vec<Syntax>,
    },
    /// Branchless conditional selection: `if cond != 0 { then_val } else { else_val }`.
    /// Lowers to `cmov` on x86-64, `csel` on AArch64, and `select` in LLVM IR.
    Select {
        cond: ValueId,
        then_val: ValueId,
        else_val: ValueId,
    },
    /// Reference to module-level global binding.
    LoadGlobal(BindingId),
    StoreGlobal(BindingId, ValueId),
}

#[derive(Clone, Debug)]
pub struct SsaInst {
    pub result: ValueId,
    pub ty: Type,
    pub op: InstOp,
    pub effect: EffectSet,
    pub origin: OriginId,
}

#[derive(Clone, Debug)]
pub enum Terminator {
    Jump {
        target: BlockId,
        args: Vec<ValueId>,
    },
    Branch {
        cond: ValueId,
        then_bb: BlockId,
        then_args: Vec<ValueId>,
        else_bb: BlockId,
        else_args: Vec<ValueId>,
    },
    Switch {
        scrutinee: ValueId,
        cases: Vec<(u32, BlockId, Vec<ValueId>)>,
        default: (BlockId, Vec<ValueId>),
    },
    Return(ValueId),
    TailCallDirect {
        func: FuncId,
        args: Vec<ValueId>,
        origin: OriginId,
    },
    TailCallIndirect {
        callee: ValueId,
        args: Vec<ValueId>,
        origin: OriginId,
    },
    Raise(ValueId),
    Unreachable,
}

pub fn visit_inst_operands(op: &InstOp, mut visit: impl FnMut(ValueId)) {
    match op {
        InstOp::Const(_) | InstOp::LoadGlobal(_) | InstOp::PopExtent | InstOp::ExitScratch => {}
        InstOp::Copy(v)
        | InstOp::SliceLen(v)
        | InstOp::SliceDataPtr { slice: v, .. }
        | InstOp::LoadField { obj: v, .. }
        | InstOp::LoadTag(v)
        | InstOp::LoadVariantField { obj: v, .. }
        | InstOp::LoadCapture { env_ptr: v, .. }
        | InstOp::Box { value: v, .. }
        | InstOp::Expect { value: v, .. }
        | InstOp::TryCast { value: v, .. }
        | InstOp::WithDelimiter { body_closure: v }
        | InstOp::CallCC {
            receiver_closure: v,
        }
        | InstOp::EnterScratch { len: v, .. }
        | InstOp::StoreGlobal(_, v) => visit(*v),
        InstOp::Intrinsic { args, .. }
        | InstOp::AllocRecord { fields: args, .. }
        | InstOp::AllocSum { fields: args, .. }
        | InstOp::MakeClosure { captures: args, .. }
        | InstOp::MakeVau { captures: args, .. }
        | InstOp::CallDirect { args, .. } => args.iter().copied().for_each(visit),
        InstOp::CaptureEnv { entries } => entries.iter().for_each(|(_, _, _, v)| visit(*v)),
        InstOp::CallIndirect { callee, args } => {
            visit(*callee);
            args.iter().copied().for_each(visit);
        }
        InstOp::CheckedLoad { slice, index, .. } => [*slice, *index].into_iter().for_each(visit),
        InstOp::UncheckedLoad { base_ptr, index, .. } => [*base_ptr, *index].into_iter().for_each(visit),
        InstOp::CheckedStore {
            slice,
            index,
            value,
            ..
        } => [*slice, *index, *value].into_iter().for_each(visit),
        InstOp::UncheckedStore {
            base_ptr,
            index,
            value,
            ..
        } => [*base_ptr, *index, *value].into_iter().for_each(visit),
        InstOp::StoreField { obj, value, .. }
        | InstOp::PatchClosureCapture {
            closure: obj,
            value,
            ..
        }
        | InstOp::TryCatch {
            body_closure: obj,
            handler_closure: value,
            ..
        }
        | InstOp::PushExtent {
            enter: obj,
            exit: value,
            ..
        }
        | InstOp::Operate {
            operative: obj,
            env: value,
            ..
        } => {
            visit(*obj);
            visit(*value);
        }
        InstOp::Select {
            cond,
            then_val,
            else_val,
        } => [*cond, *then_val, *else_val].into_iter().for_each(visit),
    }
}

pub fn visit_term_operands(term: &Terminator, mut visit: impl FnMut(ValueId)) {
    match term {
        Terminator::Jump { args, .. } | Terminator::TailCallDirect { args, .. } => args.iter().copied().for_each(visit),
        Terminator::Branch { cond, then_args, else_args, .. } => {
            visit(*cond);
            then_args.iter().chain(else_args).copied().for_each(visit);
        }
        Terminator::Switch { scrutinee, cases, default } => {
            visit(*scrutinee);
            cases.iter().flat_map(|(_, _, args)| args).chain(&default.1).copied().for_each(visit);
        }
        Terminator::Return(v) | Terminator::Raise(v) => visit(*v),
        Terminator::TailCallIndirect { callee, args, .. } => {
            visit(*callee);
            args.iter().copied().for_each(visit);
        }
        Terminator::Unreachable => {}
    }
}

impl Terminator {
    /// Preserve the source of a tail transfer even when it has no value-producing instructions.
    pub fn tail_origin(&self) -> Option<OriginId> {
        match *self {
            Self::TailCallDirect { origin, .. } | Self::TailCallIndirect { origin, .. } => Some(origin),
            _ => None,
        }
    }

    pub fn successors(&self) -> impl Iterator<Item = BlockId> + Clone + '_ {
        let mut next = 0;
        std::iter::from_fn(move || {
            let block = self.successor(next)?;
            next += 1;
            Some(block)
        })
    }

    fn successor(&self, index: usize) -> Option<BlockId> {
        match self {
            Self::Jump { target, .. } if index == 0 => Some(*target),
            Self::Branch { then_bb, .. } if index == 0 => Some(*then_bb),
            Self::Branch { else_bb, .. } if index == 1 => Some(*else_bb),
            Self::Switch { cases, default, .. } => match index.cmp(&cases.len()) {
                std::cmp::Ordering::Less => Some(cases[index].1),
                std::cmp::Ordering::Equal => Some(default.0),
                std::cmp::Ordering::Greater => None,
            },
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct BasicBlock {
    pub id: BlockId,
    pub params: Vec<(ValueId, Type)>,
    pub insts: Vec<SsaInst>,
    pub term: Terminator,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LaneOp {
    Load { stream: u8, field: u8 },
    Splat(u64),
    Parameter(u8),
    Binary { op: Intrinsic, lhs: u8, rhs: u8 },
    Shift { left: bool, value: u8, bits: u8 },
    Select { mask: u8, yes: u8, no: u8 },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorSink {
    Reduce { op: Intrinsic, init: u64 },
    Store { stream: u8, backward: bool },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VectorPlan {
    pub element: Type,
    pub seed: Option<u8>,
    pub length_stream: u8,
    pub equal_lengths: bool,
    pub stride: u8,
    pub lanes: Vec<LaneOp>,
    pub sink: VectorSink,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ByteTransform {
    Copy,
    Shift { start: u8, width: u8, delta: u8 },
    Replace { target: CopyOperand, replacement: CopyOperand },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ByteMap {
    pub source: ValueId,
    pub destination: ValueId,
    pub index: ValueId,
    pub end: ValueId,
    pub transform: ByteTransform,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CopyOperand {
    Immediate(u64),
    Value(ValueId),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CopyStream {
    pub base: ValueId,
    pub offset: CopyOperand,
    pub data_pointer: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TransferSource {
    Copy { stream: CopyStream, backward: bool, check_overlap: bool },
    Fill(CopyOperand),
}

impl TransferSource {
    pub fn stream(self) -> Option<CopyStream> {
        match self {
            Self::Copy { stream, .. } => Some(stream),
            Self::Fill(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BufferTransfer {
    pub source: TransferSource,
    pub destination: CopyStream,
    pub low: CopyOperand,
    pub high: CopyOperand,
    pub stride: u32,
}

impl BufferTransfer {
    pub fn min_elements(&self) -> u32 {
        let bytes: u32 = match self.source {
            TransferSource::Fill(_) => 4,
            TransferSource::Copy { .. } => 16,
        };
        bytes.div_ceil(self.stride)
    }
}

/// Proven vectorizable loop idioms discovered by the SSA loop recognizer.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum LoopVectorIdiom {
    BufferTransfer { preheader: BlockId, header: BlockId, exit: BlockId, plan: BufferTransfer },
    ByteMap { preheader: BlockId, header: BlockId, exit: BlockId, map: ByteMap },
    VectorLoop { header: BlockId, plan: Box<VectorPlan> },
    LoopRegion {
        preheader: BlockId,
        header: BlockId,
        exit: BlockId,
        base: ValueId,
        length: ValueId,
        accumulator: ValueId,
        plan: Box<VectorPlan>,
    },
    /// Packed modular sum of affine qwords, optionally flooring each signed lane at zero.
    U64SumReduction {
        header: BlockId,
        slice_param: ValueId,
        init_acc: ValueId,
        scale: u64,
        bias: u64,
        clamp_negative: bool,
    },
    /// Elementwise wrapping map `dst[i] = scale * src[i] + bias`. A native
    /// fast path must preserve traversal order for overlap and failed bounds.
    U64AffineTransform {
        header: BlockId,
        dst: ValueId,
        src: ValueId,
        backward: bool,
        scale: u64,
        bias: u64,
    },
    /// Zero-extend packed U8 elements and sum them in the 64-bit modular ring.
    ByteSumReduction {
        header: BlockId,
        slice_param: ValueId,
        init_acc: ValueId,
    },
    /// Packed byte equality count: `for i in 0..len(bs) { cnt += (bs[i] == needle) }`.
    ByteCountScan {
        header: BlockId,
        slice_param: ValueId,
        needle: ValueId,
        init_cnt: ValueId,
    },
    ByteFindScan {
        header: BlockId,
        start: Option<ValueId>,
        slice_param: ValueId,
        needle: ValueId,
        not_found: ValueId,
    },
}

#[derive(Clone, Debug)]
pub struct SsaFunction {
    pub id: FuncId,
    pub binding_id: BindingId,
    pub name: String,
    pub params: Vec<(ValueId, Type)>,
    pub param_names: Vec<String>,
    pub ret_ty: Type,
    pub effects: EffectSet,
    pub entry_conv: EntryConvention,
    /// Empty for a typed declaration whose body is supplied by a linked object.
    pub blocks: Vec<BasicBlock>,
    pub next_value: u32,
    pub is_exported: bool,
    /// True if param #0 is the closure/operative environment pointer (`MakeClosure` / `MakeVau`).
    pub is_closure_fn: bool,
    /// Parameter indices in `params` corresponding to `&optional` or `&key` payload slots,
    /// which callers may omit (passing `SsaConst::NullRef` for reference types when `present == false`).
    pub optional_payload_params: Vec<u32>,
    pub vectorizable_loops: Vec<BlockId>,
    pub vector_idioms: Vec<LoopVectorIdiom>,
}

impl SsaFunction {
    pub fn can_lift_captures(&self, captures: usize) -> bool {
        self.is_closure_fn && self.params.len() + captures <= 1_000
    }

    pub fn has_body(&self) -> bool {
        !self.blocks.is_empty()
    }

    pub fn fresh_value(&mut self) -> ValueId {
        let id = ValueId(self.next_value);
        self.next_value += 1;
        id
    }

    pub fn block(&self, id: BlockId) -> &BasicBlock {
        &self.blocks[id.0 as usize]
    }

    pub fn block_mut(&mut self, id: BlockId) -> &mut BasicBlock {
        &mut self.blocks[id.0 as usize]
    }

    /// Build a complete map from every SSA `ValueId` (params, block params, inst results) to its `Type`.
    pub fn val_type_map(&self) -> HashMap<ValueId, Type> {
        let mut map = HashMap::with_capacity(self.next_value as usize);
        for &(v, ref t) in &self.params {
            map.insert(v, t.clone());
        }
        for bb in &self.blocks {
            for &(v, ref t) in &bb.params {
                map.insert(v, t.clone());
            }
            for inst in &bb.insts {
                map.insert(inst.result, inst.ty.clone());
            }
        }
        map
    }

    /// Compute CFG predecessor lists for each block.
    pub fn predecessors(&self) -> Vec<Vec<BlockId>> {
        let mut preds = vec![Vec::new(); self.blocks.len()];
        for bb in &self.blocks {
            for succ in bb.term.successors() {
                let idx = succ.0 as usize;
                // This source's edges are contiguous in every destination list.
                if idx < preds.len() && preds[idx].last() != Some(&bb.id) {
                    preds[idx].push(bb.id);
                }
            }
        }
        preds
    }

    /// Compute Reverse Post-Order (RPO) of reachable blocks from entry block `bb0`.
    pub fn rpo(&self) -> Vec<BlockId> {
        let n = self.blocks.len();
        match n {
            0 => return Vec::new(),
            1 => return vec![BlockId(0)],
            _ => {}
        }
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        let mut stack = vec![(BlockId(0), 0)];
        visited[0] = true;
        // Each frame retains its next edge. A recursive DFS here makes CFG
        // depth depend on the compiler thread's stack size.
        while let Some((block, next)) = stack.last_mut() {
            if let Some(successor) = self.block(*block).term.successor(*next) {
                *next += 1;
                if let Some(seen) = visited.get_mut(successor.0 as usize)
                    && !*seen
                {
                    *seen = true;
                    stack.push((successor, 0));
                }
            } else {
                postorder.push(*block);
                stack.pop();
            }
        }
        postorder.reverse();
        postorder
    }
}

/// Cooper-Harvey-Kennedy fast iterative dominator tree with dense block-indexed storage
/// and O(1) Euler-tour `(tin, tout)` dominance queries.
#[derive(Clone, Debug)]
pub struct DomTree {
    /// Immediate dominator for each block (`None` if unreachable; entry dominates itself).
    pub idom: Vec<Option<BlockId>>,
    /// Precomputed dominator tree children in RPO order for O(N) scoped traversals.
    pub children: Vec<Vec<BlockId>>,
    /// Euler-tour entry and exit timestamps for O(1) `dominates(a, b)`.
    tin: Vec<u32>,
    tout: Vec<u32>,
    pub rpo: Vec<BlockId>,
}

impl DomTree {
    pub fn compute(func: &SsaFunction) -> Self {
        let num_blocks = func.blocks.len();
        let rpo = func.rpo();
        let preds = func.predecessors();
        let mut rpo_num = vec![usize::MAX; num_blocks];
        for (i, &b) in rpo.iter().enumerate() {
            rpo_num[b.0 as usize] = i;
        }
        let mut idom: Vec<Option<BlockId>> = vec![None; num_blocks];
        let mut children: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
        let mut tin = vec![0u32; num_blocks];
        let mut tout = vec![0u32; num_blocks];
        if rpo.is_empty() {
            return Self { idom, children, tin, tout, rpo };
        }
        let entry = rpo[0];
        idom[entry.0 as usize] = Some(entry);

        let intersect = |mut b1: BlockId,
                         mut b2: BlockId,
                         idom: &[Option<BlockId>],
                         rpo_num: &[usize]|
         -> BlockId {
            while b1 != b2 {
                while rpo_num[b1.0 as usize] > rpo_num[b2.0 as usize] {
                    b1 = idom[b1.0 as usize].unwrap();
                }
                while rpo_num[b2.0 as usize] > rpo_num[b1.0 as usize] {
                    b2 = idom[b2.0 as usize].unwrap();
                }
            }
            b1
        };

        let mut changed = true;
        while changed {
            changed = false;
            for &b in &rpo[1..] {
                let mut new_idom = None;
                for &p in &preds[b.0 as usize] {
                    if idom[p.0 as usize].is_some() {
                        new_idom = Some(match new_idom {
                            None => p,
                            Some(cur) => intersect(p, cur, &idom, &rpo_num),
                        });
                    }
                }
                if let Some(d) = new_idom {
                    if idom[b.0 as usize] != Some(d) {
                        idom[b.0 as usize] = Some(d);
                        changed = true;
                    }
                }
            }
        }
        for &b in &rpo {
            if let Some(parent) = idom[b.0 as usize] {
                if parent != b {
                    children[parent.0 as usize].push(b);
                }
            }
        }
        // Iterative Euler tour on the dominator tree (safe on arbitrarily deep trees).
        let mut timer = 0u32;
        let mut stack: Vec<(BlockId, usize)> = Vec::with_capacity(rpo.len());
        stack.push((entry, 0));
        while let Some((node, next_child)) = stack.last_mut() {
            let ni = node.0 as usize;
            if *next_child == 0 {
                timer += 1;
                tin[ni] = timer;
            }
            if *next_child < children[ni].len() {
                let child = children[ni][*next_child];
                *next_child += 1;
                stack.push((child, 0));
            } else {
                tout[ni] = timer;
                stack.pop();
            }
        }
        Self { idom, children, tin, tout, rpo }
    }

    #[inline]
    pub fn is_reachable(&self, b: BlockId) -> bool {
        self.idom.get(b.0 as usize).is_some_and(Option::is_some)
    }

    #[inline]
    pub fn children_of(&self, b: BlockId) -> &[BlockId] {
        self.children.get(b.0 as usize).map_or(&[], Vec::as_slice)
    }

    /// O(1) dominance check using Euler-tour intervals.
    #[inline]
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let (ai, bi) = (a.0 as usize, b.0 as usize);
        if ai >= self.tin.len() || bi >= self.tin.len() {
            return false;
        }
        if self.idom[ai].is_none() || self.idom[bi].is_none() {
            return false;
        }
        self.tin[ai] <= self.tin[bi] && self.tout[bi] <= self.tout[ai]
    }
}

#[derive(Clone, Debug)]
pub struct NaturalLoop {
    pub header: BlockId,
    pub latches: Vec<BlockId>,
    pub body: HashSet<BlockId>,
}

/// Detect all natural loops via back-edges (`latch -> header` where `header` dominates `latch`).
pub fn find_natural_loops(func: &SsaFunction, dom: &DomTree) -> Vec<NaturalLoop> {
    let preds = func.predecessors();
    let mut loop_map: HashMap<BlockId, NaturalLoop> = HashMap::new();

    for bb in &func.blocks {
        if !dom.is_reachable(bb.id) {
            continue;
        }
        for succ in bb.term.successors() {
            if dom.dominates(succ, bb.id) {
                let entry = loop_map.entry(succ).or_insert_with(|| NaturalLoop {
                    header: succ,
                    latches: Vec::new(),
                    body: HashSet::from([succ]),
                });
                if !entry.latches.contains(&bb.id) {
                    entry.latches.push(bb.id);
                }
                // Reverse DFS from latch to header to collect reachable loop body
                let mut stack = vec![bb.id];
                while let Some(cur) = stack.pop() {
                    if entry.body.insert(cur) {
                        for &p in &preds[cur.0 as usize] {
                            if dom.is_reachable(p) {
                                stack.push(p);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut loops: Vec<NaturalLoop> = loop_map.into_values().collect();
    loops.sort_by_key(|l| l.header.0);
    loops
}

#[derive(Clone, Debug)]
pub struct SsaModule {
    pub name: String,
    pub descriptors: Vec<TypeDescriptor>,
    pub functions: Vec<SsaFunction>,
    pub entry_func: Option<FuncId>,
    /// Synthesized `__module_init` function initializing top-level non-function `def` bindings.
    pub init_func: Option<FuncId>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpo_handles_deep_cycles_without_duplicate_predecessors() {
        let depth = 60_000;
        let mut blocks = Vec::with_capacity(depth as usize + 1);
        for i in 0..depth {
            let term = if i == 0 {
                Terminator::Switch {
                    scrutinee: ValueId(0), cases: vec![(0, BlockId(1), vec![]), (1, BlockId(1), vec![])],
                    default: (BlockId(1), vec![]),
                }
            } else {
                Terminator::Jump { target: BlockId(if i + 1 < depth { i + 1 } else { 1 }), args: vec![] }
            };
            blocks.push(BasicBlock { id: BlockId(i), params: vec![], insts: vec![], term });
        }
        blocks.push(BasicBlock { id: BlockId(depth), params: vec![], insts: vec![], term: Terminator::Unreachable });
        let func = SsaFunction {
            id: FuncId(0), binding_id: BindingId(0), name: "deep".into(),
            params: vec![(ValueId(0), Type::Int(crate::IntWidth::U32))],
            param_names: vec!["x".into()],
            ret_ty: Type::Unit,
            effects: EffectSet::PURE, entry_conv: EntryConvention::TypedNative,
            blocks, next_value: 1, is_exported: false, is_closure_fn: false,
            optional_payload_params: vec![],
            vectorizable_loops: vec![], vector_idioms: vec![],
        };
        assert!(func.rpo().into_iter().eq((0..depth).map(BlockId)));
        assert_eq!(func.predecessors()[1], [BlockId(0), BlockId(depth - 1)]);
    }
}
