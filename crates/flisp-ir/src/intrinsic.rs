use crate::{IntWidth, Type, TypeDef};
use flisp_common::{EffectSet, SymbolInterner};

/// Compiler-recognized typed intrinsics with declared memory and effect contracts.
#[repr(u16)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Intrinsic {
    // Fixed-width integer arithmetic (wrapping modulo type width)
    IntAdd,
    IntSub,
    IntMul,
    IntDiv, // raises on 0 or MIN/-1
    IntRem, // raises on 0 or MIN/-1
    IntNeg,

    // Checked & saturating overflow-aware integer ops (Section 3.1)
    CheckedAdd,
    CheckedSub,
    CheckedMul,
    SaturatingAdd,
    SaturatingSub,
    SaturatingMul,

    // Comparisons
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,

    // Bit operations (shift >= width raises)
    BitAnd,
    BitOr,
    BitXor,
    BitNot,
    Shl,
    Shr,
    Clz,
    Ctz,
    Popcnt,
    Rotl,
    Rotr,

    // IEEE-754 floating point (round-to-nearest-even, no implicit reassoc/fma)
    FAdd,
    FSub,
    FMul,
    FDiv,
    FNeg,
    FSqrt,
    Fma,
    FAbs,
    FFloor,
    FCeil,
    FMin,
    FMax,
    FSin,
    FCos,
    FExp,
    FLog,
    ReduceOrdered,
    ReduceFast,

    // Exact BigInt arithmetic
    BigAdd,
    BigSub,
    BigMul,
    BigDiv,
    BigRem,
    BigNeg,
    BigPow,
    BigFromI64,
    BigToI64,
    BigToString,
    BigHash,

    // Explicit conversions & bit reinterpretation
    IntCast,
    IntToFloat,
    FloatToInt,
    FloatCast,
    BitcastF64ToU64,
    BitcastU64ToF64,
    BitcastF32ToU32,
    BitcastU32ToF32,
    CharToU32,
    U32ToChar,

    // Boolean
    BoolNot,

    // Mutable cells
    CellNew,
    CellGet,
    CellSet,

    // Packed Buffers, Slices, ReadSlices, FrozenBuffers
    BufNew,
    BufNewZeroed,
    BufLen,
    BufRef,
    BufSet,
    BufAsSlice,
    BufAsReadSlice,
    BufFreeze,
    FrozenLen,
    FrozenRef,
    FrozenAsReadSlice,
    SliceLen,
    SliceRef,
    SliceSet,
    SliceSub,
    SliceCopy,
    SliceFill,
    ScratchAlloc,
    ScratchLen,
    ScratchRef,
    ScratchSet,

    // Strings & Symbols
    StrByteLen,
    StrCharCount,
    StrByteAt,
    StrConcat,
    StrSlice,
    StrEq,
    StrLt,
    StrContains,
    StrStartsWith,
    StrEndsWith,
    StrIndexOf,
    StrTrim,
    StrParseI64,
    StrParseF64,
    StrFromI64,
    StrFromU64,
    StrFromF64,
    StrFromBool,
    StrFromChar,
    StrFromBytes,
    StrToBytes,
    SymName,
    SymIntern,

    // Object identity & structural equality
    Identical,
    StructuralEq,
    IdentityHash,

    // Dynamic Any boundary
    Box,
    TryCast,
    Expect,
    AnyTypeName,

    // Reflection, Syntax, Datum, Environment, Eval
    MakeEnv,
    EnvDefine,
    EnvLookup,
    Eval,
    /// Read a validated environment slot during a compiled eval entry prologue.
    EvalCapture,
    SyntaxToDatum,
    DatumToSyntax,
    DatumCons,
    DatumAppend,
    SyntaxCons,
    SyntaxAppend,
    SyntaxIsIdent,
    FreeIdentEq,
    BoundIdentEq,

    // Concurrency & Isolates
    SpawnIsolate,
    SpawnTask,
    TaskAwait,
    TaskYield,
    TaskCancel,
    CheckCancelled,
    ScopeEnter,
    ScopeExitNormal,
    ScopeExitCancel,
    ScopeSpawn,
    ScopeCancel,
    ScopeCancelled,
    ChanNew,
    ChanSend,
    ChanRecv,
    ChanTryRecv,
    ChanClose,
    SleepMs,

    // OS I/O, Filesystem, Process & Runtime
    Print,
    Println,
    Eprint,
    Eprintln,
    FlushStdout,
    ReadLine,
    StdinReadAll,
    ArgsCount,
    ArgsGet,
    EnvGet,
    EnvHas,
    EnvSet,
    ProcessExit,
    FileRead,
    FileWrite,
    FileAppend,
    FileExists,
    FileDelete,
    FileSize,
    FileReadBytes,
    FileWriteBytes,
    PublishArtifact,
    ResolveRegularFile,
    ExecutablePath,
    DirList,
    DirCreate,
    IsDir,
    IsFile,
    Cwd,
    ClockMonotonicNs,
    ClockWallNs,
    EntropyU64,
    TcpListen,
    TcpAccept,
    TcpConnect,
    TcpRead,
    TcpWrite,
    HandleClose,
    ProcRun,
    GcCollect,
    GcLiveBytes,

    // Explicit SIMD vector ops (with scalar equivalents)
    V4U64Add,
    V4F64Add,
    V4F64Mul,
    V4F64Fma,
    BufClear,
    MakeArray,
    ArrayLength,
    ArrayRef,
    ArraySet,

    // Internal standalone OS-thread, lock, and W^X JIT runtime intrinsics
    NativeThreadSpawn,
    NativeThreadJoin,
    NativeThreadCancel,
    NativeThreadIsCancelled,
    NativeIsWorkerThread,
    NativeLockAcquire,
    NativeLockRelease,
    NativeChanUnlockWait,
    NativeChanNotify,
    NativeIsolateExport,
    NativeIsolateImport,
    NativeRawAlloc,
    NativeRawLoad,
    NativeRawStore,
    NativeJitCompile,
    NativeJitCall,
    // Internal WasmGC Worker isolate & SharedArrayBuffer channel platform intrinsics
    WasmIsoSpawn,
    WasmIsoJoin,
    WasmIsoPayload,
    WasmIsoResult,
    WasmChanNew,
    WasmChanSend,
    WasmChanRecv,
    WasmChanClose,
    WasmHostCall,
    WasmHostArg,
    WasmHostRet,
}

impl Intrinsic {
    /// Resolve source arithmetic operators to the instruction for their inferred representation.
    /// Unresolved types retain the operator until concrete specialization.
    pub fn for_numeric_result(self, ty: &Type) -> Option<Self> {
        use Intrinsic::*;
        Some(match (self, ty) {
            (IntAdd, Type::Float(_)) => FAdd,
            (IntSub, Type::Float(_)) => FSub,
            (IntMul, Type::Float(_)) => FMul,
            (IntDiv, Type::Float(_)) => FDiv,
            (IntNeg, Type::Float(_)) => FNeg,
            (IntAdd, Type::BigInt) => BigAdd,
            (IntSub, Type::BigInt) => BigSub,
            (IntMul, Type::BigInt) => BigMul,
            (IntDiv, Type::BigInt) => BigDiv,
            (IntRem, Type::BigInt) => BigRem,
            (IntNeg, Type::BigInt) => BigNeg,
            (IntRem, Type::Float(_))
            | (SaturatingAdd | SaturatingSub | SaturatingMul | BitAnd | BitOr | BitXor | BitNot,
               Type::Float(_) | Type::BigInt) => return None,
            (
                IntAdd | IntSub | IntMul | IntDiv | IntRem | IntNeg
                | SaturatingAdd | SaturatingSub | SaturatingMul
                | BitAnd | BitOr | BitXor | BitNot
                | Shl | Shr | Rotl | Rotr,
                other,
            ) if !matches!(other, Type::Int(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never) => {
                return None;
            }
            _ => self,
        })
    }

    /// Validate concrete operand and result types for intrinsics whose initial check
    /// permitted unresolved `Type::Var` / `Type::GenericParam`.
    /// Called post-unification in the type checker and post-specialization in monomorphization.
    pub fn validate_concrete_types(
        self,
        arg_tys: &[&Type],
        ret_ty: &Type,
        type_defs: &[TypeDef],
        syms: &SymbolInterner,
    ) -> Option<(&'static str, String)> {
        use Intrinsic::*;
        let is_unresolved = |t: &Type| {
            matches!(t, Type::Var(_) | Type::GenericParam(_) | Type::Never)
        };
        let fmt = |t: &Type| t.format(syms, type_defs);
        let a0 = arg_tys.first().copied();
        match self {
            ReduceOrdered | ReduceFast => {
                if !is_unresolved(ret_ty) && !matches!(ret_ty, Type::Int(_) | Type::Float(_)) {
                    return Some(("E0201", format!("reduction requires fixed-width integer or float elements, found `{}`", fmt(ret_ty))));
                }
            }
            BufLen => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::Buffer(_)) {
                    return Some(("E0201", format!("expected a Buffer, found `{}`", fmt(t))));
                }
            }
            BufRef => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    match t {
                        Type::Buffer(elem) => {
                            if !is_unresolved(elem) && !is_unresolved(ret_ty) && elem.as_ref() != ret_ty {
                                return Some(("E0201", format!(
                                    "indexed access element type mismatch: Buffer has element `{}`, expected `{}`",
                                    fmt(elem), fmt(ret_ty)
                                )));
                            }
                        }
                        _ => return Some(("E0201", format!("expected a Buffer, found `{}`", fmt(t)))),
                    }
                }
            }
            FrozenLen => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::FrozenBuffer(_)) {
                    return Some(("E0201", format!("expected a FrozenBuffer, found `{}`", fmt(t))));
                }
            }
            FrozenRef => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    match t {
                        Type::FrozenBuffer(elem) => {
                            if !is_unresolved(elem) && !is_unresolved(ret_ty) && elem.as_ref() != ret_ty {
                                return Some(("E0201", format!(
                                    "indexed access element type mismatch: FrozenBuffer has element `{}`, expected `{}`",
                                    fmt(elem), fmt(ret_ty)
                                )));
                            }
                        }
                        _ => return Some(("E0201", format!("expected a FrozenBuffer, found `{}`", fmt(t)))),
                    }
                }
            }
            ScratchLen => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::ScratchSlice { .. }) {
                    return Some(("E0201", format!("expected a ScratchSlice, found `{}`", fmt(t))));
                }
            }
            ScratchRef => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    match t {
                        Type::ScratchSlice { elem, .. } => {
                            if !is_unresolved(elem) && !is_unresolved(ret_ty) && elem.as_ref() != ret_ty {
                                return Some(("E0201", format!(
                                    "indexed access element type mismatch: ScratchSlice has element `{}`, expected `{}`",
                                    fmt(elem), fmt(ret_ty)
                                )));
                            }
                        }
                        _ => return Some(("E0201", format!("expected a ScratchSlice, found `{}`", fmt(t)))),
                    }
                }
            }
            ScratchSet => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    match t {
                        Type::ScratchSlice { elem, .. } => {
                            if let Some(val_ty) = arg_tys.get(2).copied()
                                && !is_unresolved(elem)
                                && !is_unresolved(val_ty)
                                && elem.as_ref() != val_ty
                            {
                                return Some(("E0201", format!(
                                    "indexed mutation element type mismatch: ScratchSlice has element `{}`, found `{}`",
                                    fmt(elem), fmt(val_ty)
                                )));
                            }
                        }
                        _ => return Some(("E0201", format!("expected a ScratchSlice, found `{}`", fmt(t)))),
                    }
                }
            }
            SliceLen => {
                if let Some(t) = a0
                    && !is_unresolved(t)
                    && !matches!(
                        t,
                        Type::Buffer(_)
                            | Type::Slice(_)
                            | Type::ReadSlice(_)
                            | Type::FrozenBuffer(_)
                            | Type::ScratchSlice { .. }
                    )
                {
                    return Some(("E0201", format!("expected a Buffer/Slice/ScratchSlice, found `{}`", fmt(t))));
                }
            }
            SliceRef => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    let elem = match t {
                        Type::Buffer(e)
                        | Type::Slice(e)
                        | Type::ReadSlice(e)
                        | Type::FrozenBuffer(e)
                        | Type::ScratchSlice { elem: e, .. } => e,
                        _ => return Some(("E0201", format!("expected a Buffer/Slice/ScratchSlice, found `{}`", fmt(t)))),
                    };
                    if !is_unresolved(elem) && !is_unresolved(ret_ty) && elem.as_ref() != ret_ty {
                        return Some(("E0201", format!(
                            "indexed access element type mismatch: container has element `{}`, expected `{}`",
                            fmt(elem), fmt(ret_ty)
                        )));
                    }
                }
            }
            BufSet => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    match t {
                        Type::ReadSlice(_) | Type::FrozenBuffer(_) => {
                            return Some(("E0215", "cannot mutate read-only slice or frozen buffer".into()));
                        }
                        Type::Buffer(elem) => {
                            if let Some(val_ty) = arg_tys.get(2).copied()
                                && !is_unresolved(elem)
                                && !is_unresolved(val_ty)
                                && elem.as_ref() != val_ty
                            {
                                return Some(("E0201", format!(
                                    "indexed mutation element type mismatch: Buffer has element `{}`, found `{}`",
                                    fmt(elem), fmt(val_ty)
                                )));
                            }
                        }
                        _ => {
                            return Some(("E0201", format!("indexed mutation requires a mutable Buffer, found `{}`", fmt(t))));
                        }
                    }
                }
            }
            SliceSet => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    match t {
                        Type::ReadSlice(_) | Type::FrozenBuffer(_) => {
                            return Some(("E0215", "cannot mutate read-only slice or frozen buffer".into()));
                        }
                        Type::Buffer(elem) | Type::Slice(elem) | Type::ScratchSlice { elem, .. } => {
                            if let Some(val_ty) = arg_tys.get(2).copied()
                                && !is_unresolved(elem)
                                && !is_unresolved(val_ty)
                                && elem.as_ref() != val_ty
                            {
                                return Some(("E0201", format!(
                                    "indexed mutation element type mismatch: container has element `{}`, found `{}`",
                                    fmt(elem), fmt(val_ty)
                                )));
                            }
                        }
                        _ => {
                            return Some(("E0201", format!("indexed mutation requires a mutable Buffer/Slice/ScratchSlice, found `{}`", fmt(t))));
                        }
                    }
                }
            }
            ChanSend => {
                if let Some(val_ty) = arg_tys.get(1).copied() && !val_ty.is_sendable(type_defs) {
                    return Some((
                        "E0230",
                        format!(
                            "type `{}` is not sendable across isolates (cannot send mutable cells, closures, continuations, environments, or scratch slices)",
                            fmt(val_ty)
                        ),
                    ));
                }
            }
            SpawnIsolate => {
                if let Type::Task(ret_elem) = ret_ty && !ret_elem.is_sendable(type_defs) {
                    return Some((
                        "E0230",
                        format!(
                            "isolate return type `{}` is not sendable across isolate boundaries",
                            fmt(ret_elem)
                        ),
                    ));
                }
            }
            BufNewZeroed => {
                if let Type::Buffer(elem) = ret_ty && elem.contains_any_scratch_with_defs(type_defs) {
                    return Some(("E0210", "cannot store a scratch slice inside a Buffer".into()));
                }
            }
            MakeArray => {
                if let Type::Array { elem, .. } = ret_ty && elem.contains_any_scratch_with_defs(type_defs) {
                    return Some(("E0210", "cannot store a scratch slice in an Array".into()));
                }
            }
            SliceCopy => {
                if let Some(dst) = a0 && !is_unresolved(dst) && !matches!(dst, Type::Slice(_)) {
                    return Some(("E0201", format!("`slice-copy!` destination must be a mutable Slice, found `{}`", fmt(dst))));
                }
                if let Some(src) = arg_tys.get(1).copied() && !is_unresolved(src) {
                    if !matches!(src, Type::Slice(_) | Type::ReadSlice(_) | Type::Buffer(_) | Type::FrozenBuffer(_)) {
                        return Some(("E0201", format!("`slice-copy!` source must be a Slice/ReadSlice/Buffer/FrozenBuffer, found `{}`", fmt(src))));
                    }
                }
            }
            HandleClose => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::Handle(_)) {
                    return Some(("E0201", format!("`handle-close!` requires a Handle, found `{}`", fmt(t))));
                }
            }
            StrFromBytes => {
                if let Some(t) = a0 && !is_unresolved(t) {
                    let ok = match t {
                        Type::Buffer(e) | Type::Slice(e) | Type::ReadSlice(e) | Type::FrozenBuffer(e) => {
                            is_unresolved(e) || **e == Type::Int(IntWidth::U8)
                        }
                        _ => false,
                    };
                    if !ok {
                        return Some((
                            "E0201",
                            format!("`bytes->string` requires a packed U8 Buffer/Slice/FrozenBuffer, found `{}`", fmt(t)),
                        ));
                    }
                }
            }
            Shl | Shr | Rotl | Rotr | Clz | Ctz | Popcnt | BitAnd | BitOr | BitXor | BitNot
            | CheckedAdd | CheckedSub | CheckedMul | SaturatingAdd | SaturatingSub | SaturatingMul => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::Int(_)) {
                    return Some((
                        "E0201",
                        format!("integer bitwise/checked intrinsic requires a fixed-width integer, found `{}`", fmt(t)),
                    ));
                }
            }
            IntCast => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::Int(_)) {
                    return Some(("E0201", format!("integer cast requires a fixed-width integer, found `{}`", fmt(t))));
                }
                if !is_unresolved(ret_ty) && !matches!(ret_ty, Type::Int(_)) {
                    return Some(("E0201", format!("integer cast target must be a fixed-width integer, found `{}`", fmt(ret_ty))));
                }
            }
            FloatCast => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::Float(_)) {
                    return Some(("E0201", format!("float cast requires a floating-point value, found `{}`", fmt(t))));
                }
                if !is_unresolved(ret_ty) && !matches!(ret_ty, Type::Float(_)) {
                    return Some(("E0201", format!("float cast target must be a floating-point type, found `{}`", fmt(ret_ty))));
                }
            }
            IntToFloat => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::Int(_)) {
                    return Some(("E0201", format!("int->float requires a fixed-width integer, found `{}`", fmt(t))));
                }
                if !is_unresolved(ret_ty) && !matches!(ret_ty, Type::Float(_)) {
                    return Some(("E0201", format!("int->float target must be a floating-point type, found `{}`", fmt(ret_ty))));
                }
            }
            FloatToInt => {
                if let Some(t) = a0 && !is_unresolved(t) && !matches!(t, Type::Float(_)) {
                    return Some(("E0201", format!("float->int requires a floating-point value, found `{}`", fmt(t))));
                }
                if !is_unresolved(ret_ty) && !matches!(ret_ty, Type::Int(_)) {
                    return Some(("E0201", format!("float->int target must be a fixed-width integer, found `{}`", fmt(ret_ty))));
                }
            }
            Lt | Le | Gt | Ge => {
                if let Some(t) = a0
                    && !is_unresolved(t)
                    && !matches!(t, Type::Int(_) | Type::Float(_) | Type::BigInt | Type::Char | Type::String)
                {
                    return Some((
                        "E0201",
                        format!("ordering comparison requires a numeric, Char, or String operand, found `{}`", fmt(t)),
                    ));
                }
            }
            Eq | Ne => {
                if let Some(t) = a0
                    && !is_unresolved(t)
                    && !matches!(
                        t,
                        Type::Int(_)
                            | Type::Float(_)
                            | Type::BigInt
                            | Type::Bool
                            | Type::Char
                            | Type::String
                            | Type::Symbol
                            | Type::Unit
                    )
                {
                    return Some((
                        "E0201",
                        format!("equality comparison `=`/`!=` requires a primitive value type, found `{}`", fmt(t)),
                    ));
                }
            }
            _ => {}
        }
        None
    }

    /// Operand whose layout must be a non-array packed collection.
    pub fn non_array_storage_arg(self) -> Option<usize> {
        use Intrinsic::*;
        match self {
            BufLen | FrozenLen | SliceLen | ScratchLen | BufRef | FrozenRef | SliceRef
            | ScratchRef | BufSet | SliceSet | ScratchSet | SliceSub | StrFromBytes => Some(0),
            _ => None,
        }
    }

    pub fn effect(self) -> EffectSet {
        use Intrinsic::*;
        match self {
            IntAdd | IntSub | IntMul | IntNeg | SaturatingAdd | SaturatingSub | SaturatingMul
            | Eq | Ne | Lt | Le | Gt | Ge | BitAnd | BitOr | BitXor | BitNot | Clz | Ctz
            | Popcnt | Rotl | Rotr | FAdd | FSub | FMul | FDiv | FNeg | FSqrt | Fma | FAbs
            | FFloor | FCeil | FMin | FMax | FSin | FCos | FExp | FLog
            | IntCast | IntToFloat | FloatToInt | FloatCast | BitcastF64ToU64
            | BitcastU64ToF64 | BitcastF32ToU32 | BitcastU32ToF32 | CharToU32 | BoolNot
            | BufLen | FrozenLen | SliceLen | ScratchLen | ArrayLength | StrByteLen | StrCharCount | StrEq
            | StrLt | StrContains | StrStartsWith | StrEndsWith | StrIndexOf
            | Identical | IdentityHash | AnyTypeName | BigHash => EffectSet::PURE,

            ReduceOrdered | ReduceFast => EffectSet::READ,
            V4U64Add | V4F64Add | V4F64Mul | V4F64Fma => EffectSet::READ.union(EffectSet::ALLOC),

            IntDiv | IntRem | Shl | Shr | U32ToChar | Expect | StrParseI64 | StrParseF64 => {
                EffectSet::RAISE
            }

            CheckedAdd | CheckedSub | CheckedMul | BigAdd | BigSub | BigMul | BigNeg | BigPow
            | BigFromI64 | BigToString | StrConcat | StrTrim | StrFromI64
            | StrFromU64 | StrFromF64 | StrFromBool | StrFromChar | StrToBytes
            | Box | TryCast | SymName | SymIntern | SyntaxToDatum | DatumToSyntax
            | DatumCons | DatumAppend | SyntaxCons | SyntaxAppend
            | BufAsSlice | BufAsReadSlice
            | FrozenAsReadSlice => EffectSet::ALLOC,

            StrFromBytes => EffectSet::READ.union(EffectSet::ALLOC),

            BigDiv | BigRem | BigToI64 | StrByteAt | StrSlice => EffectSet::ALLOC.union(EffectSet::RAISE),

            CellNew | BufNew | BufNewZeroed | MakeArray | MakeEnv | ChanNew => EffectSet::ALLOC,
            CellGet => EffectSet::READ,
            CellSet => EffectSet::WRITE,
            BufRef | SliceRef | FrozenRef | ScratchRef | ArrayRef => EffectSet::READ.union(EffectSet::RAISE),
            BufSet | BufClear | SliceSet | ScratchSet | ArraySet => EffectSet::WRITE.union(EffectSet::RAISE),
            SliceSub => EffectSet::ALLOC.union(EffectSet::RAISE),
            SliceCopy => EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::RAISE),
            SliceFill => EffectSet::WRITE,
            SyntaxIsIdent | FreeIdentEq | BoundIdentEq => EffectSet::PURE,
            BufFreeze => EffectSet::READ.union(EffectSet::ALLOC),
            ScratchAlloc => EffectSet::ALLOC.union(EffectSet::RAISE),
            StructuralEq => EffectSet::READ,
            EnvDefine => EffectSet::WRITE.union(EffectSet::ALLOC),
            EnvLookup => EffectSet::READ.union(EffectSet::RAISE),
            Eval => EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND),
            EvalCapture => EffectSet::READ,
            SpawnIsolate | SpawnTask | ScopeSpawn => {
                EffectSet::ALLOC.union(EffectSet::IO).union(EffectSet::RAISE)
            }
            ScopeEnter => EffectSet::ALLOC.union(EffectSet::WRITE),
            ScopeExitNormal | ScopeExitCancel => {
                EffectSet::SUSPEND.union(EffectSet::WRITE).union(EffectSet::RAISE)
            }
            TaskAwait | TaskYield | ChanRecv | SleepMs => {
                EffectSet::SUSPEND.union(EffectSet::READ).union(EffectSet::RAISE)
            }
            ChanTryRecv => EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::ALLOC),
            ChanSend => EffectSet::SUSPEND.union(EffectSet::WRITE).union(EffectSet::RAISE),
            ScopeCancel => EffectSet::WRITE.union(EffectSet::RAISE),
            TaskCancel | ChanClose => EffectSet::WRITE,
            ScopeCancelled => EffectSet::READ.union(EffectSet::RAISE),
            CheckCancelled => EffectSet::READ.union(EffectSet::RAISE),
            Print | Println | Eprint | Eprintln | FlushStdout | ReadLine | StdinReadAll
            | ArgsCount | ArgsGet | EnvGet | EnvHas | EnvSet | ProcessExit | FileRead
            | FileWrite | FileAppend | FileExists | FileDelete | FileSize | FileReadBytes
            | FileWriteBytes | PublishArtifact | ResolveRegularFile | ExecutablePath
            | DirList | DirCreate | IsDir | IsFile | Cwd | ClockMonotonicNs
            | ClockWallNs | EntropyU64 | TcpListen | TcpAccept | TcpConnect | TcpRead
            | TcpWrite | HandleClose | ProcRun => {
                EffectSet::IO.union(EffectSet::ALLOC).union(EffectSet::RAISE)
            }
            GcCollect => EffectSet::ALLOC,
            GcLiveBytes => EffectSet::READ,
            NativeThreadSpawn
            | NativeThreadJoin
            | NativeIsolateExport
            | NativeIsolateImport
            | NativeRawAlloc
            | NativeJitCompile
            | NativeJitCall
            | WasmIsoSpawn
            | WasmIsoJoin
            | WasmIsoPayload
            | WasmIsoResult
            | WasmChanNew
            | WasmChanSend
            | WasmChanRecv
            | WasmChanClose
            | WasmHostCall
            | WasmHostArg
            | WasmHostRet => {
                EffectSet::IO.union(EffectSet::ALLOC).union(EffectSet::RAISE)
            }
            NativeIsWorkerThread | NativeThreadIsCancelled | NativeRawLoad => EffectSet::READ,
            NativeLockAcquire
            | NativeLockRelease
            | NativeThreadCancel
            | NativeChanUnlockWait
            | NativeChanNotify
            | NativeRawStore => EffectSet::WRITE,
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        use Intrinsic::*;
        Some(match name {
            "+" => IntAdd,
            "-" => IntSub,
            "*" => IntMul,
            "/" => IntDiv,
            "%" | "rem" => IntRem,
            "neg" => IntNeg,
            "checked-add" => CheckedAdd,
            "checked-sub" => CheckedSub,
            "checked-mul" => CheckedMul,
            "saturating-add" => SaturatingAdd,
            "saturating-sub" => SaturatingSub,
            "saturating-mul" => SaturatingMul,
            "=" | "==" => Eq,
            "!=" | "/=" => Ne,
            "<" => Lt,
            "<=" => Le,
            ">" => Gt,
            ">=" => Ge,
            "bit-and" => BitAnd,
            "bit-or" => BitOr,
            "bit-xor" => BitXor,
            "bit-not" => BitNot,
            "shl" => Shl,
            "shr" => Shr,
            "clz" => Clz,
            "ctz" => Ctz,
            "popcnt" => Popcnt,
            "rotl" => Rotl,
            "rotr" => Rotr,
            "f+" => FAdd,
            "f-" => FSub,
            "f*" => FMul,
            "f/" => FDiv,
            "fneg" => FNeg,
            "sqrt" => FSqrt,
            "fma" => Fma,
            "fabs" => FAbs,
            "floor" => FFloor,
            "ceil" => FCeil,
            "fmin" => FMin,
            "fmax" => FMax,
            "sin" => FSin,
            "cos" => FCos,
            "exp" => FExp,
            "log" => FLog,
            "reduce-ordered" => ReduceOrdered,
            "reduce-fast" => ReduceFast,
            "big+" => BigAdd,
            "big-" => BigSub,
            "big*" => BigMul,
            "big/" => BigDiv,
            "big%" => BigRem,
            "big-neg" => BigNeg,
            "big-pow" => BigPow,
            "i64->bigint" => BigFromI64,
            "bigint->i64" => BigToI64,
            "bigint->string" => BigToString,
            "bigint-hash" => BigHash,
            "as-i8" | "as-i16" | "as-i32" | "as-i64" | "as-u8" | "as-u16" | "as-u32"
            | "as-u64" | "as-isize" | "as-usize" => IntCast,
            "int->float" => IntToFloat,
            "float->int" => FloatToInt,
            "float-cast" => FloatCast,
            "bitcast-f64-u64" => BitcastF64ToU64,
            "bitcast-u64-f64" => BitcastU64ToF64,
            "bitcast-f32-u32" => BitcastF32ToU32,
            "bitcast-u32-f32" => BitcastU32ToF32,
            "char->u32" => CharToU32,
            "u32->char" => U32ToChar,
            "not" => BoolNot,
            "cell" => CellNew,
            "cell-get" => CellGet,
            "cell-set!" => CellSet,
            "make-buffer" => BufNew,
            "make-zeroed-buffer" => BufNewZeroed,
            "buffer-length" => BufLen,
            "buffer-ref" => BufRef,
            "buffer-set!" => BufSet,
            "make-array" => MakeArray,
            "array-length" => ArrayLength,
            "array-ref" => ArrayRef,
            "array-set!" => ArraySet,
            "buffer-clear!" => BufClear,
            "buffer->slice" => BufAsSlice,
            "buffer->read-slice" => BufAsReadSlice,
            "freeze-buffer" => BufFreeze,
            "frozen-length" => FrozenLen,
            "frozen-ref" => FrozenRef,
            "frozen->read-slice" => FrozenAsReadSlice,
            "length" => SliceLen,
            "ref" => SliceRef,
            "set!" => SliceSet,
            "subslice" => SliceSub,
            "slice-copy!" => SliceCopy,
            "slice-fill!" => SliceFill,
            "scratch-alloc" => ScratchAlloc,
            "scratch-length" => ScratchLen,
            "scratch-ref" => ScratchRef,
            "scratch-set!" => ScratchSet,
            "string-byte-len" => StrByteLen,
            "string-char-count" => StrCharCount,
            "string-byte-at" => StrByteAt,
            "string-concat" => StrConcat,
            "string-slice" => StrSlice,
            "string=?" => StrEq,
            "string<?" => StrLt,
            "string-contains?" => StrContains,
            "string-starts-with?" => StrStartsWith,
            "string-ends-with?" => StrEndsWith,
            "string-index-of" => StrIndexOf,
            "string-trim" => StrTrim,
            "string->i64" => StrParseI64,
            "string->f64" => StrParseF64,
            "i64->string" => StrFromI64,
            "u64->string" => StrFromU64,
            "f64->string" => StrFromF64,
            "bool->string" => StrFromBool,
            "char->string" => StrFromChar,
            "bytes->string" => StrFromBytes,
            "string->bytes" => StrToBytes,
            "symbol->string" => SymName,
            "string->symbol" => SymIntern,
            "identical?" => Identical,
            "equal?" => StructuralEq,
            "identity-hash" => IdentityHash,
            "box" => Box,
            "try-cast" => TryCast,
            "expect" => Expect,
            "any-type-name" => AnyTypeName,
            "make-environment" => MakeEnv,
            "env-define!" => EnvDefine,
            "env-lookup" => EnvLookup,
            "eval" => Eval,
            "syntax->datum" => SyntaxToDatum,
            "datum->syntax" => DatumToSyntax,
            "datum-cons" => DatumCons,
            "datum-append" => DatumAppend,
            "syntax-cons" => SyntaxCons,
            "syntax-append" => SyntaxAppend,
            "identifier?" => SyntaxIsIdent,
            "free-identifier=?" => FreeIdentEq,
            "bound-identifier=?" => BoundIdentEq,
            "spawn-isolate" => SpawnIsolate,
            "spawn-task" => SpawnTask,
            "await" => TaskAwait,
            "yield" => TaskYield,
            "cancel-task!" => TaskCancel,
            "check-cancelled!" => CheckCancelled,
            "scope-spawn" => ScopeSpawn,
            "scope-cancel!" => ScopeCancel,
            "scope-cancelled?" => ScopeCancelled,
            "make-channel" => ChanNew,
            "channel-send!" => ChanSend,
            "channel-recv!" => ChanRecv,
            "channel-try-recv!" => ChanTryRecv,
            "channel-close!" => ChanClose,
            "sleep-ms" => SleepMs,
            "print" => Print,
            "println" => Println,
            "eprint" => Eprint,
            "eprintln" => Eprintln,
            "flush-stdout!" => FlushStdout,
            "read-line" => ReadLine,
            "stdin-read-all" => StdinReadAll,
            "args-count" => ArgsCount,
            "args-get" => ArgsGet,
            "env-get" => EnvGet,
            "env-has?" => EnvHas,
            "env-set!" => EnvSet,
            "process-exit!" => ProcessExit,
            "file-read" => FileRead,
            "file-write" => FileWrite,
            "file-append" => FileAppend,
            "file-exists?" => FileExists,
            "file-delete!" => FileDelete,
            "file-size" => FileSize,
            "file-read-bytes" => FileReadBytes,
            "file-write-bytes" => FileWriteBytes,
            "publish-artifact!" => PublishArtifact,
            "resolve-regular-file" => ResolveRegularFile,
            "executable-path" => ExecutablePath,
            "dir-list" => DirList,
            "dir-create!" => DirCreate,
            "is-dir?" => IsDir,
            "is-file?" => IsFile,
            "cwd" => Cwd,
            "clock-monotonic-ns" => ClockMonotonicNs,
            "clock-wall-ns" => ClockWallNs,
            "entropy-u64" => EntropyU64,
            "tcp-listen" => TcpListen,
            "tcp-accept" => TcpAccept,
            "tcp-connect" => TcpConnect,
            "tcp-read" => TcpRead,
            "tcp-write" => TcpWrite,
            "handle-close!" => HandleClose,
            "process-run" => ProcRun,
            "gc-collect!" => GcCollect,
            "gc-live-bytes" => GcLiveBytes,
            "v4-u64-add" => V4U64Add,
            "v4-f64-add" => V4F64Add,
            "v4-f64-mul" => V4F64Mul,
            "v4-f64-fma" => V4F64Fma,
            "__rt-thread-spawn" => NativeThreadSpawn,
            "__rt-thread-join" => NativeThreadJoin,
            "__rt-thread-cancel" => NativeThreadCancel,
            "__rt-thread-is-cancelled" => NativeThreadIsCancelled,
            "__rt-is-worker-thread" => NativeIsWorkerThread,
            "__rt-lock-acquire!" => NativeLockAcquire,
            "__rt-lock-release!" => NativeLockRelease,
            "__rt-chan-unlock-wait!" => NativeChanUnlockWait,
            "__rt-chan-notify!" => NativeChanNotify,
            "__rt-isolate-export" => NativeIsolateExport,
            "__rt-isolate-import" => NativeIsolateImport,
            "__rt-raw-alloc" => NativeRawAlloc,
            "__rt-raw-load" => NativeRawLoad,
            "__rt-raw-store!" => NativeRawStore,
            "__rt-jit-compile" => NativeJitCompile,
            "__rt-jit-call" => NativeJitCall,
            "__rt-wasm-iso-spawn" => WasmIsoSpawn,
            "__rt-wasm-iso-join" => WasmIsoJoin,
            "__rt-wasm-iso-payload" => WasmIsoPayload,
            "__rt-wasm-iso-result" => WasmIsoResult,
            "__rt-wasm-chan-new" => WasmChanNew,
            "__rt-wasm-chan-send" => WasmChanSend,
            "__rt-wasm-chan-recv" => WasmChanRecv,
            "__rt-wasm-chan-close" => WasmChanClose,
            "__rt-wasm-host-call" => WasmHostCall,
            "__rt-wasm-host-arg" => WasmHostArg,
            "__rt-wasm-host-ret" => WasmHostRet,
            _ => return None,
        })
    }
}
