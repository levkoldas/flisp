use flisp_common::BigInt;
use flisp_ir::Type;
use flisp_syntax::{Datum, Syntax};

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

/// Fixup for the zero `imm64` at a hosted x86-64 runtime call site.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct RuntimeFixup {
    pub offset: usize,
    pub helper: RuntimeHelper,
}
