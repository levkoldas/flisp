use flisp_common::BigInt;
use flisp_ir::{InstOp, Intrinsic, SsaFunction, Type, ValueId};
use flisp_syntax::{Datum, Syntax};
use std::collections::{HashMap, HashSet};

/// Fixed-layout register snapshot used by native `try`/`raise` unwinding
/// and multi-shot delimited `call/cc` stack restoration.
#[cfg(all(windows, target_arch = "x86_64"))]
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SavedRegs {
    pub rbx: u64,               // +0
    pub rbp: u64,               // +8
    pub rdi: u64,               // +16
    pub rsi: u64,               // +24
    pub r12: u64,               // +32
    pub r13: u64,               // +40
    pub r14: u64,               // +48
    pub r15: u64,               // +56
    pub rsp: u64,               // +64
    pub rip: u64,               // +72
    pub xmm6_15: [[u8; 16]; 10], // +80..+240 (Win64 callee-saved XMM6..XMM15)
}

#[cfg(all(windows, target_arch = "x86_64"))]
impl Default for SavedRegs {
    fn default() -> Self {
        Self {
            rbx: 0,
            rbp: 0,
            rdi: 0,
            rsi: 0,
            r12: 0,
            r13: 0,
            r14: 0,
            r15: 0,
            rsp: 0,
            rip: 0,
            xmm6_15: [[0u8; 16]; 10],
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SavedRegs {
    pub x19_28: [u64; 10], // +0..+80
    pub x29: u64,          // +80
    pub x30: u64,          // +88
    pub sp: u64,           // +96
    pub pc: u64,           // +104
    pub d8_15: [u64; 8],   // +112..+176 (AAPCS64 callee-saved D8..D15)
}

#[cfg(not(any(all(windows, target_arch = "x86_64"), target_arch = "aarch64")))]
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SavedRegs {
    pub rbx: u64, // +0
    pub rbp: u64, // +8
    pub rdi: u64, // +16
    pub rsi: u64, // +24
    pub r12: u64, // +32
    pub r13: u64, // +40
    pub r14: u64, // +48
    pub r15: u64, // +56
    pub rsp: u64, // +64
    pub rip: u64, // +72
}

impl SavedRegs {
    #[inline]
    pub fn frame_ptr(&self) -> u64 {
        #[cfg(target_arch = "aarch64")]
        { self.x29 }
        #[cfg(not(target_arch = "aarch64"))]
        { self.rbp }
    }

    #[inline]
    pub fn return_addr(&self) -> u64 {
        #[cfg(target_arch = "aarch64")]
        { self.pc }
        #[cfg(not(target_arch = "aarch64"))]
        { self.rip }
    }

    #[inline]
    pub fn stack_ptr(&self) -> u64 {
        #[cfg(target_arch = "aarch64")]
        { self.sp }
        #[cfg(not(target_arch = "aarch64"))]
        { self.rsp }
    }

    #[inline]
    pub fn set_return_addr(&mut self, addr: u64) {
        #[cfg(target_arch = "aarch64")]
        { self.pc = addr; }
        #[cfg(not(target_arch = "aarch64"))]
        { self.rip = addr; }
    }

    #[inline]
    pub fn set_handler_closure_reg(&mut self, addr: u64) {
        #[cfg(target_arch = "aarch64")]
        { self.x19_28[1] = addr; } // x20 in try_enter
        #[cfg(not(target_arch = "aarch64"))]
        { self.r13 = addr; } // r13 in try_enter
    }
}

/// Heap-allocated control-transfer plan consumed by `native_longjmp_or_restore`.
/// Lives inside `NativeRuntime` (NEVER on the OS stack!), so stack copying cannot clobber it.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default)]
pub struct RestorePlan {
    /// Destination stack address for continuation stack restore (`0` for pure exception longjmp).
    pub dst_rsp: u64,    // +0
    /// Heap source pointer for captured stack bytes.
    pub src_ptr: u64,    // +8
    /// Number of bytes to copy (`0` for exception longjmp, `> 0` for continuation restore).
    pub copy_len: u64,   // +16
    /// Value delivered in `RAX` at the resume / catch point.
    pub return_val: u64, // +24
    /// Registers restored before jumping to `regs.rip`.
    pub regs: SavedRegs, // +32 .. +112
}

/// Henderson-style shadow GC root frame linked on the native stack ONLY for functions
/// that hold GC heap references across safepoints (ZERO overhead for pure/numeric/SIMD kernels!).
///
/// On the native stack this header is followed by `count` 8-byte reference slots.
/// `live` points into immutable JIT code data to a bitmap for the current safepoint.
#[repr(C)]
#[derive(Debug)]
pub struct GcShadowFrame {
    pub prev: *mut GcShadowFrame,
    pub count: u64,
    pub live: *const u64,
}

/// Raw entry passed from native `CaptureEnv` to `rt_capture_env`.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct CaptureEntryRaw {
    pub binding_id: u32,
    pub symbol_id: u32,
    /// Index into `ModuleConstPool::eval_types` giving the exact static `Type`!
    pub type_idx: u64,
    pub value: u64,
}

/// Error codes raised directly by inline native traps (`div 0`, `MIN/-1`, shift `>= width`, bounds).
#[repr(u32)]
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum NativeTrapCode {
    DivByZero = 1,
    SignedOverflow = 2,
    ShiftOutOfRange = 3,
    BoundsOutOfRange = 4,
    TypeMismatch = 5,
    InvalidUnicodeScalar = 6,
    NullReference = 7,
}

/// Base offsets into the live `NativeRuntime` constant pools so dynamically compiled
/// `eval` and REPL modules append cleanly without ever colliding with earlier modules!
#[derive(Copy, Clone, Debug, Default)]
pub struct ConstPoolBase {
    pub strings: usize,
    pub bigints: usize,
    pub datums: usize,
    pub syntaxes: usize,
    pub operate_operands: usize,
    pub eval_types: usize,
}

/// Constant pool carried alongside a compiled native module for non-immediate constants
/// (`String`, `BigInt`, `Datum`, `Syntax`, `Operate` operand lists, and `CaptureEnv` types).
#[derive(Clone, Debug, Default)]
pub struct ModuleConstPool {
    pub strings: Vec<String>,
    pub bigints: Vec<BigInt>,
    pub datums: Vec<Datum>,
    pub syntaxes: Vec<Syntax>,
    pub operate_operands: Vec<Vec<Syntax>>,
    pub eval_types: Vec<Type>,
}

pub(crate) const fn aggregate_base(hosted: bool) -> u32 {
    if hosted { flisp_gc::HEADER_SIZE as u32 } else { 16 }
}

pub(crate) fn allocation_key(func: &flisp_ir::SsaFunction, inst: &flisp_ir::SsaInst) -> u32 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let mut hash = DefaultHasher::new();
    (func.id, &func.name, inst.result, inst.origin).hash(&mut hash);
    (hash.finish() as u32).max(1)
}

pub(crate) fn constructor_token(func: &flisp_ir::SsaFunction, inst: &flisp_ir::SsaInst, profile: bool) -> u64 {
    if profile { u64::from(inst.origin.0) } else { u64::from(allocation_key(func, inst)) << 32 }
}

pub struct PackedEquality {
    pub family: u64,
    pub stride: usize,
    pub float: bool,
}

impl PackedEquality {
    pub fn new(family: u64, elem: &Type) -> Option<Self> {
        if !matches!(elem, Type::Unit | Type::Bool | Type::Char | Type::Int(_) | Type::Symbol | Type::Float(_)) {
            return None;
        }
        Some(Self {
            family, stride: flisp_ir::native_element_stride(elem) as usize, float: matches!(elem, Type::Float(_)),
        })
    }

    pub(crate) fn select(hosted: bool, op: Intrinsic, args: &[ValueId], types: &HashMap<ValueId, Type>) -> Option<Self> {
        if !hosted || op != Intrinsic::StructuralEq { return None; }
        let ty = &types[args.first()?];
        let (Type::Slice(elem) | Type::ReadSlice(elem) | Type::Buffer(elem)
            | Type::Array { elem, .. } | Type::FrozenBuffer(elem)) = ty else { return None };
        Self::new(flisp_ir::native_type_tag(ty), elem)
    }

    pub(crate) fn encode(&self) -> u64 {
        self.family | ((self.stride as u64) << 8) | (u64::from(self.float) << 12)
    }

    pub fn decode(tag: u64) -> Option<Self> {
        if !(0x100..0x2000).contains(&tag) { return None; }
        Some(Self { family: tag & 255, stride: ((tag >> 8) & 15) as usize, float: tag & 0x1000 != 0 })
    }
}

pub(crate) fn buffer_layout(elem: &Type) -> u64 {
    let stride = u64::from(flisp_ir::native_element_stride(elem));
    let is_ref = flisp_ir::type_is_gc_heap_ref(elem);
    let is_float = matches!(elem, Type::Float(_));
    let is_signed = matches!(elem, Type::Int(w) if w.is_signed());
    let standalone_ref = is_ref || matches!(elem, Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_) | Type::BigInt);
    stride | (u64::from(is_ref) << 8) | (u64::from(is_float) << 9)
        | (u64::from(is_signed) << 10) | (u64::from(standalone_ref) << 11)
}

pub fn native_buffer_descriptor(extra: u64) -> flisp_ir::DescId {
    use flisp_gc::BuiltInDescs;
    match extra & 0xFF {
        1 => BuiltInDescs::BUF_U8,
        2 => BuiltInDescs::BUF_PACKED16,
        4 => BuiltInDescs::BUF_PACKED32,
        8 if extra & (1 << 8) != 0 => BuiltInDescs::BUF_REF,
        8 if extra & (1 << 9) != 0 => BuiltInDescs::BUF_F64,
        8 if extra & (1 << 10) != 0 => BuiltInDescs::BUF_I64,
        8 => BuiltInDescs::BUF_U64,
        _ => unreachable!("invalid packed buffer layout"),
    }
}

pub const TAKE_BYTE_BUFFER: u64 = 1 << 32;

pub(crate) fn terminal_byte_buffers(
    func: &SsaFunction, hosted: bool, uses: &HashMap<ValueId, usize>,
) -> HashSet<ValueId> {
    let mut candidates = HashMap::new();
    if hosted && func.effects.allows_native_entry() {
        for block in &func.blocks {
            let flisp_ir::Terminator::Return(ret) = block.term else { continue };
            let Some(last) = block.insts.last() else { continue };
            if last.result == ret && let InstOp::Intrinsic { op: Intrinsic::StrFromBytes, args } = &last.op {
                candidates.insert(args[0], (ret, false, 1usize));
            }
        }
    }
    if candidates.is_empty() { return HashSet::new(); }
    let mut memory_uses = HashMap::new();
    for inst in func.blocks.iter().flat_map(|block| &block.insts) {
        if let InstOp::UncheckedLoad { base_ptr, .. } | InstOp::UncheckedStore { base_ptr, .. } = inst.op {
            *memory_uses.entry(base_ptr).or_insert(0usize) += 1;
        }
    }
    for inst in func.blocks.iter().flat_map(|block| &block.insts) {
        if !inst.effect.allows_native_entry() { return HashSet::new(); }
        match &inst.op {
            InstOp::Intrinsic { op: Intrinsic::BufNew | Intrinsic::BufNewZeroed | Intrinsic::StrToBytes, .. }
                if matches!(&inst.ty, Type::Buffer(t) if **t == Type::Int(flisp_ir::IntWidth::U8)) =>
            {
                if let Some((_, fresh, _)) = candidates.get_mut(&inst.result) { *fresh = true; }
            }
            InstOp::SliceDataPtr { slice, .. } if uses.get(&inst.result) == memory_uses.get(&inst.result) => {
                if let Some((_, _, count)) = candidates.get_mut(slice) { *count += 1; }
            }
            InstOp::CheckedLoad { slice, .. } | InstOp::CheckedStore { slice, .. } | InstOp::SliceLen(slice) => {
                if let Some((_, _, count)) = candidates.get_mut(slice) { *count += 1; }
            }
            _ => {}
        }
    }
    candidates.into_iter().filter_map(|(source, (ret, fresh, count))| {
        (fresh && uses.get(&source) == Some(&count)).then_some(ret)
    }).collect()
}

pub const VIEW_FIRST: u32 = 16;
pub const VIEW_SECOND: u32 = 24;
pub const VIEW_RANGE: u64 = 0x80;

pub const EXACT_POW10: [f64; 23] = [
    1.0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11,
    1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];

pub const fn decimal_binary_exponent(scale: i32) -> i32 {
    scale * 217_706 >> 16
}

pub const MIN_DECIMAL_SCALE: i32 = -342;
pub const MAX_DECIMAL_SCALE: i32 = 308;

#[inline]
pub fn normalized_decimal_power(scale: i32) -> u64 {
    const LEN: usize = (MAX_DECIMAL_SCALE - MIN_DECIMAL_SCALE + 1) as usize;
    static POWERS: [u64; LEN] = {
        let mut table = [0; LEN];
        let mut step = -1;
        while step <= 1 {
            let mut lower = 1u128 << 122;
            let mut upper = lower;
            let mut q = 0;
            while q >= MIN_DECIMAL_SCALE && q <= MAX_DECIMAL_SCALE {
                assert!(lower >> 122 == 1 && upper >> 59 == lower >> 59);
                table[(q - MIN_DECIMAL_SCALE) as usize] = (lower >> 59) as u64;
                let shift = (decimal_binary_exponent(q + step) - decimal_binary_exponent(q)).unsigned_abs();
                if step < 0 {
                    lower = (lower << shift) / 10;
                    upper = (upper << shift).div_ceil(10);
                } else {
                    lower = (lower * 10) >> shift;
                    upper = (upper * 10).div_ceil(1 << shift);
                }
                q += step;
            }
            step += 2;
        }
        table
    };
    POWERS[(scale - MIN_DECIMAL_SCALE) as usize]
}

pub const POOL_STRING: u64 = 0x80;
pub const STRING_RANGE: u64 = 0x40;
pub const TRIM_STRING: u64 = 0x20;

pub(crate) enum NeedleSource {
    Imm(u8),
    Reg(u8),
}

pub(crate) enum ScanResult {
    Count(u64),
    Find { miss: Option<i64>, range: Option<[u8; 2]> },
}

pub(crate) fn byte_scan(
    func: &SsaFunction, constants: &HashMap<ValueId, i64>, regs: &[u8], runtime: bool,
) -> Option<(NeedleSource, ScanResult)> {
    use flisp_ir::LoopVectorIdiom::{ByteCountScan, ByteFindScan};
    let (first, ty) = func.params.first()?;
    let extra = usize::from(!runtime && *ty != Type::String);
    let register = |id| {
        let index = func.params.iter().position(|p| p.0 == id)?;
        regs.get(index + extra).copied()
    };
    let (needle, result) = match &func.vector_idioms[0] {
        ByteCountScan { slice_param, needle, init_cnt, .. } if slice_param == first => {
            (needle, ScanResult::Count(*constants.get(init_cnt)? as u64))
        }
        ByteFindScan { slice_param, needle, not_found, start, .. } if slice_param == first => {
            let miss = constants.get(not_found).copied();
            let range = if let Some(lo) = start {
                Some([register(*lo)?, register(*not_found)?])
            } else {
                if miss.is_none() && !func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                    i.result == *not_found && (matches!(i.op, InstOp::SliceLen(s) if s == *first)
                        || matches!(&i.op, InstOp::Intrinsic { op: Intrinsic::StrByteLen, args } if args == &[*first]))
                }) { return None; }
                None
            };
            (needle, ScanResult::Find { miss, range })
        }
        _ => return None,
    };
    if func.params.len() > 2 && !matches!(result, ScanResult::Find { range: Some(_), .. }) { return None; }
    let needle = match constants.get(needle) {
        Some(&byte) => NeedleSource::Imm(byte as u8),
        None => NeedleSource::Reg(register(*needle)?),
    };
    Some((needle, result))
}

pub(crate) enum LiteralOp<'a> {
    Constant(u64),
    Compare(ValueId, &'a [u8]),
    Window { source: ValueId, lo: ValueId, hi: ValueId, consumer: WindowConsumer<'a> },
}

#[derive(Clone, Copy)]
pub(crate) enum WindowConsumer<'a> {
    ByteLen,
    ByteAt(ValueId),
    Compare(&'a [u8]),
}

#[derive(Default)]
pub(crate) struct StringPlan<'a> {
    pub inline: HashMap<ValueId, LiteralOp<'a>>,
    pub pooled: HashMap<ValueId, u64>,
}

impl<'a> StringPlan<'a> {
    pub fn build(
        func: &SsaFunction, mut literals: HashMap<ValueId, (&'a str, usize)>,
        uses: &HashMap<ValueId, usize>, skipped: &mut HashSet<ValueId>,
        folded: &HashMap<ValueId, FoldedIntrinsic>, mut pool: Option<(&mut ModuleConstPool, ConstPoolBase)>,
    ) -> Self {
        use Intrinsic::*;
        let mut plan = Self::default();
        if literals.is_empty() && folded.is_empty() { return plan; }
        for inst in func.blocks.iter().flat_map(|b| &b.insts) {
            let InstOp::Intrinsic { op, args } = &inst.op else { continue };
            if skipped.contains(&inst.result) { continue; }
            let plan_call = folded.get(&inst.result);
            let (op, args) = plan_call.map_or((op, args), |call| (&call.op, &call.args));
            if !matches!(op, StrByteLen | StrCharCount | StrEq | StructuralEq | StrLt | StrContains
                | StrStartsWith | StrEndsWith | StrIndexOf | StrConcat | StrSlice | StrTrim | StrToBytes
                | StrParseI64 | StrParseF64 | SymIntern)
                && !(*op == StrByteAt && plan_call.is_some()) { continue; }
            let get = |v| literals.get(&v).map(|&(text, _)| text);
            let lhs = get(args[0]);
            let rhs = args.get(1).and_then(|&v| get(v));
            if let Some(call) = plan_call && (call.extra == STRING_RANGE || call.extra == STRING_RANGE << 8) {
                let input = usize::from(call.extra != STRING_RANGE);
                let key = if input == 0 { rhs } else { lhs };
                let consumer = match op {
                    StrByteLen => Some(WindowConsumer::ByteLen),
                    StrByteAt => Some(WindowConsumer::ByteAt(args[1])),
                    StrIndexOf | StrContains if input == 0 => key.filter(|s| s.len() <= 2)
                        .map(|s| WindowConsumer::Compare(s.as_bytes())),
                    StrEq | StrStartsWith | StrEndsWith if matches!(op, StrEq) || input == 0 => {
                        key.filter(|s| s.len() <= 16 && (*op == StrEq || !s.is_empty()))
                            .map(|s| WindowConsumer::Compare(s.as_bytes()))
                    }
                    _ => None,
                };
                if let Some(consumer) = consumer
                    && (get(args[input]).is_none() || uses.get(&args[input]) != Some(&1))
                {
                    let [lo, hi] = args[args.len() - 2..] else { unreachable!() };
                    plan.inline.insert(inst.result, LiteralOp::Window { source: args[input], lo, hi, consumer });
                    if matches!(consumer, WindowConsumer::Compare(_)) {
                        literals.get_mut(&args[1 - input]).unwrap().1 += 1;
                    }
                    continue;
                }
            }
            if lhs.is_none() && rhs.is_none() && *op != StrConcat { continue; }
            let constant = match (*op, lhs, rhs) {
                _ if plan_call.is_some() => None,
                (StrStartsWith | StrEndsWith | StrContains, _, Some("")) => Some(1),
                (StrIndexOf, _, Some("")) => Some(0),
                (StrByteLen, Some(s), _) => Some(s.len() as u64),
                (StrCharCount, Some(s), _) => Some(s.chars().count() as u64),
                (StrParseI64, Some(s), _) if pool.is_some() => s.trim().parse::<i64>().ok().map(|v| v as u64),
                (StrParseF64, Some(s), _) if pool.is_some() => s.trim().parse::<f64>().ok().filter(|v| v.is_finite()).map(f64::to_bits),
                (StrEq | StructuralEq, Some(a), Some(b)) => Some((a == b) as u64),
                (StrLt, Some(a), Some(b)) => Some((a < b) as u64),
                (StrContains, Some(a), Some(b)) => Some(a.contains(b) as u64),
                (StrStartsWith, Some(a), Some(b)) => Some(a.starts_with(b) as u64),
                (StrEndsWith, Some(a), Some(b)) => Some(a.ends_with(b) as u64),
                (StrIndexOf, Some(a), Some(b)) => Some(a.find(b).map_or(u64::MAX, |i| i as u64)),
                _ => None,
            };
            if let Some(bits) = constant {
                plan.inline.insert(inst.result, LiteralOp::Constant(bits));
                for v in args {
                    if let Some((_, count)) = literals.get_mut(v) { *count += 1; }
                }
                continue;
            }
            let test = match (*op, lhs, rhs) {
                (StrIndexOf | StrContains, _, Some(s)) if s.len() <= 2 => Some((0, s)),
                (StrEq | StructuralEq | StrStartsWith | StrEndsWith, _, Some(s)) => Some((0, s)),
                (StrEq | StructuralEq, Some(s), _) => Some((1, s)),
                _ => None,
            };
            if plan_call.is_none() && let Some((input, text)) = test && text.len() <= 16 {
                plan.inline.insert(inst.result, LiteralOp::Compare(args[input], text.as_bytes()));
                literals.get_mut(&args[1 - input]).unwrap().1 += 1;
            } else if *op != StructuralEq && let Some((pool, base)) = &mut pool {
                for v in args {
                    if uses.get(v) == Some(&1) && let Some((text, count)) = literals.get_mut(v) {
                        plan.pooled.insert(*v, (base.strings + pool.strings.len()) as u64);
                        pool.strings.push((*text).to_owned());
                        *count += 1;
                    }
                }
            }
        }
        skipped.extend(literals.into_iter().filter_map(|(v, (_, n))| (uses.get(&v) == Some(&n)).then_some(v)));
        plan
    }
}

pub(crate) fn literal_words(bytes: &[u8]) -> impl Iterator<Item = (i32, &[u8])> {
    let width = 1 << bytes.len().min(8).ilog2();
    let last = bytes.len() - width;
    std::iter::once((0, &bytes[..width])).chain((last != 0).then_some((last as i32, &bytes[last..])))
}

pub(crate) struct FoldedIntrinsic {
    pub op: Intrinsic,
    pub args: Vec<ValueId>,
    pub extra: u64,
}

pub(crate) struct Reduction {
    pub source: ValueId,
    pub seed: Option<ValueId>,
    pub bounds: Option<[ValueId; 2]>,
    pub log: u8,
    pub vectorize: bool,
}

impl Reduction {
    pub fn new(op: Intrinsic, ty: &Type, args: &[ValueId], plan: Option<&FoldedIntrinsic>) -> Self {
        let inputs = plan.map_or(args, |p| &p.args);
        let bounds = match inputs[args.len()..] {
            [] => None,
            [lo, hi] => Some([lo, hi]),
            _ => unreachable!(),
        };
        Self {
            source: inputs[0], seed: args.get(1).copied(), bounds,
            log: flisp_ir::native_element_stride(ty).trailing_zeros() as u8,
            vectorize: op == Intrinsic::ReduceFast || matches!(ty, Type::Int(_)),
        }
    }
}

fn transparent_operand(inst: &flisp_ir::SsaInst) -> bool {
    use Intrinsic::*;
    inst.effect.is_pure() && matches!(inst.op,
        InstOp::Const(_) | InstOp::Copy(_) | InstOp::Select { .. } | InstOp::SliceLen(_)
        | InstOp::Intrinsic { op: IntCast | IntAdd | IntSub | IntMul | IntNeg
            | BitAnd | BitOr | BitXor | BitNot | StrByteLen | BufLen | SliceLen | FrozenLen, .. })
}

fn fold_text(
    op: Intrinsic, args: &[ValueId], preceding: &[flisp_ir::SsaInst], types: &HashMap<ValueId, Type>,
    uses: &HashMap<ValueId, usize>, skipped: &mut HashSet<ValueId>,
) -> Option<FoldedIntrinsic> {
    use Intrinsic::*;
    const LIMIT: usize = size_of::<u64>();
    if !args.iter().any(|v| uses.get(v) == Some(&1) && types[v] == Type::String) { return None; }
    let mut parts = Vec::new();
    let mut views = [(false, None); LIMIT];
    let mut first_checked = LIMIT;
    for producer in preceding.iter().rev() {
        if transparent_operand(producer) {
            continue;
        }
        let current = if parts.is_empty() { args } else { &parts };
        if matches!(producer.op, InstOp::Const(flisp_ir::SsaConst::String(_)))
            && uses.get(&producer.result) == Some(&1) && current.contains(&producer.result)
        {
            continue;
        }
        let InstOp::Intrinsic { op: source, args: inputs } = &producer.op else { break };
        if uses.get(&producer.result) != Some(&1) { break; }
        let Some(i) = current.iter().position(|&v| v == producer.result) else { break };
        if views[i].1.is_some() { break; }
        match source {
            StrSlice if i < first_checked => {
                first_checked = i;
                views[i].1 = Some([inputs[1], inputs[2]]);
            }
            StrTrim => views[i].0 = true,
            StrFromI64 | StrFromU64 | StrFromBool | StrFromChar | StrFromF64
                if op == StrConcat && !views[i].0 => {}
            StrConcat if op == StrConcat && !views[i].0 && current.len() < LIMIT => {
                views.copy_within(i..current.len(), i + 1);
                if i < first_checked && first_checked < LIMIT { first_checked += 1; }
            }
            _ => break,
        }
        if parts.is_empty() {
            parts.reserve_exact(if op == StrConcat { LIMIT } else { args.len() + 4 });
            parts.extend_from_slice(args);
        }
        parts[i] = inputs[0];
        if *source == StrConcat { parts.insert(i + 1, inputs[1]); }
        skipped.insert(producer.result);
    }
    if parts.is_empty() { return None; }
    let mut extra = 0;
    for (i, (trim, bounds)) in views.into_iter().take(parts.len()).enumerate() {
        let mut tag = if op == StrConcat && types[&parts[i]] != Type::String {
            flisp_ir::native_type_tag(&types[&parts[i]])
        } else { 0 };
        if trim { tag |= TRIM_STRING; }
        if let Some(range) = bounds {
            tag |= STRING_RANGE;
            parts.extend_from_slice(&range);
        }
        extra |= tag << (i * 8);
    }
    Some(FoldedIntrinsic { op, args: parts, extra })
}

pub(crate) fn fold_intrinsics(
    func: &SsaFunction, hosted: bool, types: &HashMap<ValueId, Type>,
    uses: &HashMap<ValueId, usize>, skipped: &mut HashSet<ValueId>,
) -> HashMap<ValueId, FoldedIntrinsic> {
    use crate::x86_64::intrinsic_extra_info;
    use Intrinsic::*;
    let mut plans = HashMap::new();
    for block in &func.blocks {
        for (index, inst) in block.insts.iter().enumerate().rev() {
            let InstOp::Intrinsic { op, args } = &inst.op else { continue };
            if skipped.contains(&inst.result) || !hosted && !matches!(op, ReduceOrdered | ReduceFast) { continue; }
            let mut parts = Vec::new();
            let mut extra = 0;
            if matches!(op, StrConcat | StrCharCount | StrByteLen | StrByteAt | StrEq | StrLt | StrStartsWith
                | StrEndsWith | StrIndexOf | StrContains | StrTrim | StrParseI64 | StrParseF64 | StrToBytes | SymIntern)
                || *op == StructuralEq && types[&args[0]] == Type::String
            {
                let call = if *op == StructuralEq { StrEq } else { *op };
                if let Some(plan) = fold_text(call, args, &block.insts[..index], types, uses, skipped) {
                    plans.insert(inst.result, plan);
                }
                continue;
            }
            let equality = PackedEquality::select(hosted, *op, args, types);
            let positions: &[usize] = match op {
                StructuralEq if equality.is_some() => &[1, 0],
                SliceCopy => &[1, 0],
                SliceSub | SliceFill | StrFromBytes | ReduceOrdered | ReduceFast => &[0],
                FileWriteBytes | PublishArtifact => &[1],
                _ => continue,
            };
            let mut previous = block.insts[..index].iter().rev().filter(|inst| !transparent_operand(inst)).peekable();
            let mut windows = [None; 2];
            for &pos in positions {
                let mut value = args[pos];
                while let Some(&producer) = previous.peek() {
                    if producer.result != value || uses.get(&value) != Some(&1) { break; }
                    match &producer.op {
                        InstOp::Intrinsic { op: SliceSub, args: inputs }
                            if *op != SliceSub && windows[pos].is_none() => {
                            windows[pos] = Some([inputs[1], inputs[2]]);
                            value = inputs[0];
                        }
                        InstOp::Intrinsic { op: BufAsSlice | BufAsReadSlice | FrozenAsReadSlice, args: inputs } => {
                            value = inputs[0];
                        }
                        _ => break,
                    }
                    skipped.insert(producer.result);
                    previous.next();
                }
                if value == args[pos] { continue; }
                if parts.is_empty() {
                    parts.reserve_exact(args.len() + positions.len() * 2);
                    parts.extend_from_slice(args);
                }
                parts[pos] = value;
                if matches!(op, SliceSub | SliceCopy | SliceFill | StructuralEq) {
                    let tag = flisp_ir::native_type_tag(&types[&value]);
                    let window = if windows[pos].is_some() { VIEW_RANGE } else { 0 };
                    extra |= (tag | window) << if pos == 0 { VIEW_FIRST } else { VIEW_SECOND };
                }
            }
            for bounds in windows.into_iter().flatten() { parts.extend_from_slice(&bounds); }
            if !parts.is_empty() {
                let operands = if extra == 0 { &parts } else { args };
                extra |= equality.map_or_else(|| intrinsic_extra_info(*op, &inst.ty, operands, types), |p| p.encode());
                plans.insert(inst.result, FoldedIntrinsic { op: *op, args: parts, extra });
            }
        }
    }
    plans
}

macro_rules! runtime_helpers {
    ($($id:literal => $helper:ident: $field:ident),+ $(,)?) => {
        /// Function pointer table supplied by the runtime in the executing process.
        #[repr(C)]
        #[derive(Copy, Clone, Debug, Default)]
        pub struct RuntimeSymbols {
            $(pub $field: usize,)+
        }

        /// Symbolic runtime import in the private hosted native image format.
        #[repr(u8)]
        #[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
        pub enum RuntimeHelper {
            $($helper = $id,)+
        }

        impl RuntimeHelper {
            pub const fn id(self) -> u8 {
                self as u8
            }

            pub const fn from_id(id: u8) -> Option<Self> {
                match id {
                    $($id => Some(Self::$helper),)+
                    _ => None,
                }
            }

            pub(crate) fn address(self, syms: &RuntimeSymbols) -> usize {
                match self {
                    $(Self::$helper => syms.$field,)+
                }
            }
        }
    };
}

runtime_helpers! {
     1 => ShadowPush: rt_shadow_push,
     2 => ShadowPop: rt_shadow_pop,
     3 => AllocRecord: rt_alloc_record,
     4 => AllocSum: rt_alloc_sum,
     5 => AllocClosure: rt_alloc_closure,
     6 => PatchClosure: rt_patch_closure,
     7 => AllocString: rt_alloc_string,
     8 => WriteBarrier: rt_write_barrier,
     9 => LoadGlobal: rt_load_global,
    10 => StoreGlobal: rt_store_global,
    11 => ConstString: rt_const_string,
    12 => ConstBigInt: rt_const_bigint,
    13 => ConstDatum: rt_const_datum,
    14 => ConstSyntax: rt_const_syntax,
    15 => Box: rt_box,
    16 => TryCast: rt_try_cast,
    17 => Intrinsic: rt_intrinsic,
    18 => MakeVau: rt_make_vau,
    19 => CaptureEnv: rt_capture_env,
    20 => PrepareOperate: rt_prepare_operate,
    21 => PrepareEval: rt_prepare_eval,
    22 => PushExtent: rt_push_extent,
    23 => PopExtent: rt_pop_extent,
    24 => EnterScratch: rt_enter_scratch,
    25 => ExitScratch: rt_exit_scratch,
    26 => Raise: rt_raise,
    27 => RaiseTrap: rt_raise_trap,
    28 => TryPush: rt_try_push,
    29 => TryPop: rt_try_pop,
    30 => DelimPush: rt_delim_push,
    31 => DelimPop: rt_delim_pop,
    32 => CallccCapture: rt_callcc_capture,
    33 => ContPrepareInvoke: rt_cont_prepare_invoke,
    34 => SetTopError: rt_set_top_error,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RuntimeFixup {
    pub offset: usize,
    pub helper: RuntimeHelper,
}
