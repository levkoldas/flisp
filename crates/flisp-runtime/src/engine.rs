#[path = "reflective.rs"]
mod reflective;

use crate::allocation_profile::{AllocationProfileRow, SourceProvenance};
use crate::continuation_trace::{ContinuationAction, ContinuationTrace, StackSnapshot};
use crate::native_image::NativeProgram;
use crate::value::{ElemKind, RuntimeError, Value};
use flisp_codegen::runtime_abi::{EXACT_POW10, POOL_STRING, PackedEquality, STRING_RANGE, TRIM_STRING, native_buffer_descriptor};
use flisp_codegen::{
    CaptureEntryRaw, ConstPoolBase, GcShadowFrame, JitModule, NativeTrapCode, RestorePlan,
    RuntimeInstrumentation, RuntimeSymbols, SavedRegs,
};
use flisp_common::{
    BigInt, DiagnosticBag, OriginId, OriginTable, SourceMap, SymbolId, SymbolInterner, TargetTriple,
};
use flisp_expand::{ExpandConfig, ExpandOutput, load_and_expand_graph};
use flisp_gc::{
    BuiltInDescs, GcAny, Heap, HeapConfig, HeapRef, RootSet, ScratchMark, SharedBuffer, header_desc_id,
};
use flisp_ir::{
    BindingId, IntWidth, Intrinsic, NativeTypeTags, SsaModule, Type, native_bitmap_words,
    native_cast_matches, native_field_words, native_pointer_indices, native_tag_is_exact,
    native_tag_is_gc_heap_ref, native_type_tag_name, type_is_gc_heap_ref,
};
use flisp_opt::{Optimization, monomorphize_module};
use flisp_syntax::{Datum, Syntax, SyntaxKind};
use flisp_types::TypeChecker;
use std::boxed::Box as StdBox;
use std::cell::Cell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt::NumBuffer;
use std::io::{self, BufRead, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};

/// Serializes process environment reads/writes and subprocess spawning so `env-set!`
/// never races with `env-get`, `env-has?`, or `process-run` across isolates.
static ENV_LOCK: RwLock<()> = RwLock::new(());
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_PACKED_PAYLOAD: usize = isize::MAX as usize - 23; // header, length, worst-case padding

thread_local! {
    static CURRENT_RT: Cell<*mut NativeRuntime> = const { Cell::new(std::ptr::null_mut()) };
}

struct RuntimeGuard {
    prev: *mut NativeRuntime,
}

impl RuntimeGuard {
    fn enter(rt: &mut NativeRuntime) -> Self {
        let prev = CURRENT_RT.with(|c| {
            let old = c.get();
            c.set(rt as *mut NativeRuntime);
            old
        });
        Self { prev }
    }
}

impl Drop for RuntimeGuard {
    fn drop(&mut self) {
        CURRENT_RT.with(|c| c.set(self.prev));
    }
}

#[inline]
unsafe fn active_rt<'a>() -> &'a mut NativeRuntime {
    let ptr = CURRENT_RT.with(|c| c.get());
    assert!(!ptr.is_null(), "native Flisp code invoked without active NativeRuntime");
    unsafe { &mut *ptr }
}

#[derive(Clone, Debug)]
pub struct RuntimeConfig {
    pub heap: HeapConfig,
    pub task_id: u64,
    pub stream_stdout: bool,
    pub argv: Vec<String>,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            heap: HeapConfig::default(),
            task_id: 1,
            stream_stdout: false,
            argv: Vec::new(),
        }
    }
}

/// Interner-independent datum representation for cross-isolate channel & task transfer.
#[derive(Clone, Debug)]
enum SendableDatum {
    Nil,
    Bool(bool),
    Char(char),
    Int(BigInt, flisp_syntax::IntSuffix),
    Float(f64, flisp_syntax::FloatSuffix),
    String(Arc<str>),
    Symbol(String),
    QualifiedSymbol { module: String, name: String },
    Pair(Arc<SendableDatum>, Arc<SendableDatum>),
}

impl SendableDatum {
    fn from_datum(d: &Datum, syms: &SymbolInterner) -> Self {
        match d {
            Datum::Nil => Self::Nil,
            Datum::Bool(b) => Self::Bool(*b),
            Datum::Char(c) => Self::Char(*c),
            Datum::Int(v, s) => Self::Int(v.clone(), *s),
            Datum::Float(v, s) => Self::Float(*v, *s),
            Datum::String(s) => Self::String(s.clone()),
            Datum::Symbol(id) => Self::Symbol(syms.resolve(*id).to_owned()),
            Datum::QualifiedSymbol { module, name } => Self::QualifiedSymbol {
                module: syms.resolve(*module).to_owned(),
                name: syms.resolve(*name).to_owned(),
            },
            Datum::Pair(a, b) => Self::Pair(
                Arc::new(Self::from_datum(a, syms)),
                Arc::new(Self::from_datum(b, syms)),
            ),
        }
    }

    fn to_datum(&self, syms: &mut SymbolInterner) -> Datum {
        match self {
            Self::Nil => Datum::Nil,
            Self::Bool(b) => Datum::Bool(*b),
            Self::Char(c) => Datum::Char(*c),
            Self::Int(v, s) => Datum::Int(v.clone(), *s),
            Self::Float(v, s) => Datum::Float(*v, *s),
            Self::String(s) => Datum::String(s.clone()),
            Self::Symbol(name) => Datum::Symbol(syms.intern(name)),
            Self::QualifiedSymbol { module, name } => Datum::QualifiedSymbol {
                module: syms.intern(module),
                name: syms.intern(name),
            },
            Self::Pair(a, b) => Datum::Pair(
                Arc::new(a.to_datum(syms)),
                Arc::new(b.to_datum(syms)),
            ),
        }
    }
}

/// Thread-safe value transfer envelope for cross-isolate channels and spawned native tasks.
/// Never stores raw pointers into another isolate. Only primitive frozen buffers share bytes.
#[derive(Clone, Debug)]
enum SendableVal {
    Scalar { tag: u64, raw: u64 },
    String(String),
    BigInt(BigInt),
    Symbol(String),
    Datum(SendableDatum),
    FrozenBuffer { shared: Arc<SharedBuffer>, tag: u64 },
    FrozenValues { slots: Vec<usize>, values: Vec<SendableVal>, tag: u64, references: bool },
    Record { fields: Vec<SendableVal>, bitmap: Vec<u64> },
    Sum { tag: u64, fields: Vec<SendableVal>, bitmap: Vec<u64> },
    AnyBox { type_tag: u64, inner: StdBox<SendableVal> },
    Closure { code_ptr: usize, bitmap: Vec<u64>, captures: Vec<SendableVal> },
    /// DAG-preserving graph envelope: each referenced heap object appears once in `nodes`.
    Graph { nodes: Vec<SendableVal>, root: usize },
    NodeRef(usize),
}

/// Wakes a resource wait, or forwards cancellation while joining a child scope.
trait CancelWake: Send + Sync {
    fn wake(&self);
}

#[derive(Default)]
struct Cancellation {
    cancelled: AtomicBool,
    wake: Mutex<Option<Arc<dyn CancelWake>>>,
    sleep: Condvar,
}

impl Cancellation {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn check(&self) -> Result<(), RuntimeError> {
        if self.is_cancelled() {
            Err(RuntimeError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn cancel(&self) {
        let target = {
            let wake = self.wake.lock().unwrap();
            if self.cancelled.swap(true, Ordering::AcqRel) {
                return;
            }
            self.sleep.notify_all();
            wake.clone()
        };
        if let Some(target) = target {
            target.wake();
        }
    }

    fn register(&self, target: Arc<dyn CancelWake>) -> CancelRegistration<'_> {
        let mut wake = self.wake.lock().unwrap();
        debug_assert!(wake.is_none());
        if self.is_cancelled() {
            drop(wake);
            target.wake();
        } else {
            *wake = Some(target);
        }
        CancelRegistration(self)
    }

    fn sleep(&self, duration: Duration) -> Result<(), RuntimeError> {
        let _guard = self
            .sleep
            .wait_timeout_while(self.wake.lock().unwrap(), duration, |_| !self.is_cancelled())
            .unwrap();
        self.check()
    }
}

struct CancelRegistration<'a>(&'a Cancellation);

impl Drop for CancelRegistration<'_> {
    fn drop(&mut self) {
        self.0.wake.lock().unwrap().take();
    }
}

struct NativeChanInner {
    queue: VecDeque<SendableVal>,
    capacity: usize,
    closed: bool,
    rendezvous_in_flight: bool,
    rendezvous_seq: u64,
    rendezvous_acked: u64,
}

struct NativeChan {
    inner: Mutex<NativeChanInner>,
    not_empty: Condvar,
    not_full: Condvar,
}

impl NativeChan {
    fn new(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(NativeChanInner {
                queue: VecDeque::new(),
                capacity,
                closed: false,
                rendezvous_in_flight: false,
                rendezvous_seq: 0,
                rendezvous_acked: 0,
            }),
            not_empty: Condvar::new(),
            not_full: Condvar::new(),
        }
    }

    fn send(
        self: &Arc<Self>,
        val: SendableVal,
        cancel: Option<&Cancellation>,
    ) -> Result<(), RuntimeError> {
        let _registration = cancel.map(|c| c.register(self.clone()));
        let mut g = self.inner.lock().unwrap();
        if g.capacity == 0 {
            // True unbuffered rendezvous: block until a receiver accepts this exact message.
            loop {
                cancel.map_or(Ok(()), Cancellation::check)?;
                if g.closed {
                    return Err(RuntimeError::ChannelClosed);
                }
                if !g.rendezvous_in_flight {
                    break;
                }
                g = self.not_full.wait(g).unwrap();
            }
            g.rendezvous_in_flight = true;
            g.rendezvous_seq += 1;
            let my_seq = g.rendezvous_seq;
            g.queue.push_back(val);
            self.not_empty.notify_one();
            loop {
                if g.rendezvous_acked >= my_seq {
                    return Ok(());
                }
                if let Err(err) = cancel.map_or(Ok(()), Cancellation::check) {
                    if g.rendezvous_acked < my_seq {
                        g.queue.pop_back();
                        g.rendezvous_in_flight = false;
                        self.not_full.notify_one();
                        return Err(err);
                    }
                    return Ok(());
                }
                if g.closed {
                    if g.rendezvous_acked < my_seq {
                        g.queue.pop_back();
                        g.rendezvous_in_flight = false;
                        self.not_full.notify_all();
                        return Err(RuntimeError::ChannelClosed);
                    }
                    return Ok(());
                }
                g = self.not_full.wait(g).unwrap();
            }
        }
        loop {
            cancel.map_or(Ok(()), Cancellation::check)?;
            if g.closed {
                return Err(RuntimeError::ChannelClosed);
            }
            if g.queue.len() < g.capacity {
                break;
            }
            g = self.not_full.wait(g).unwrap();
        }
        g.queue.push_back(val);
        self.not_empty.notify_one();
        Ok(())
    }

    fn recv(self: &Arc<Self>, cancel: Option<&Cancellation>) -> Result<SendableVal, RuntimeError> {
        let _registration = cancel.map(|c| c.register(self.clone()));
        let mut g = self.inner.lock().unwrap();
        loop {
            cancel.map_or(Ok(()), Cancellation::check)?;
            if !g.queue.is_empty() || g.closed {
                break;
            }
            g = self.not_empty.wait(g).unwrap();
        }
        if let Some(v) = g.queue.pop_front() {
            if g.capacity == 0 {
                g.rendezvous_in_flight = false;
                g.rendezvous_acked = g.rendezvous_seq;
                self.not_full.notify_all();
            } else {
                self.not_full.notify_one();
            }
            Ok(v)
        } else {
            Err(RuntimeError::ChannelClosed)
        }
    }

    fn try_recv(&self) -> Option<SendableVal> {
        let mut g = self.inner.lock().unwrap();
        let v = g.queue.pop_front();
        if v.is_some() {
            if g.capacity == 0 {
                g.rendezvous_in_flight = false;
                g.rendezvous_acked = g.rendezvous_seq;
                self.not_full.notify_all();
            } else {
                self.not_full.notify_one();
            }
        }
        v
    }

    fn close(&self) -> bool {
        let mut g = self.inner.lock().unwrap();
        g.closed = true;
        self.not_empty.notify_all();
        self.not_full.notify_all();
        g.queue.is_empty()
    }

    fn is_closed_and_empty(&self) -> bool {
        let g = self.inner.lock().unwrap();
        g.closed && g.queue.is_empty()
    }
}

impl CancelWake for NativeChan {
    fn wake(&self) {
        // Synchronize with the cancellation check immediately before condvar wait.
        let _guard = self.inner.lock().unwrap();
        self.not_empty.notify_all();
        self.not_full.notify_all();
    }
}

struct NativeTaskHandle {
    cancelled: Arc<Cancellation>,
    result: Mutex<Option<Result<SendableVal, RuntimeError>>>,
    stdout: Mutex<Vec<String>>,
    done_cv: Condvar,
}

impl NativeTaskHandle {
    fn new() -> Self {
        Self {
            cancelled: Arc::new(Cancellation::default()),
            result: Mutex::new(None),
            stdout: Mutex::new(Vec::new()),
            done_cv: Condvar::new(),
        }
    }

    fn finish(&self, res: Result<SendableVal, RuntimeError>) {
        let mut g = self.result.lock().unwrap();
        *g = Some(res);
        self.done_cv.notify_all();
    }

    fn finish_with_stdout(&self, res: Result<SendableVal, RuntimeError>, stdout: Vec<String>) {
        if !stdout.is_empty() {
            self.stdout.lock().unwrap().extend(stdout);
        }
        self.finish(res);
    }

    fn take_stdout(&self) -> Vec<String> {
        std::mem::take(&mut *self.stdout.lock().unwrap())
    }

    fn await_result(
        self: &Arc<Self>,
        cancel: Option<&Cancellation>,
    ) -> Result<SendableVal, RuntimeError> {
        let _registration = cancel.map(|c| c.register(self.clone()));
        let mut g = self.result.lock().unwrap();
        loop {
            cancel.map_or(Ok(()), Cancellation::check)?;
            if let Some(result) = g.as_ref() {
                return result.clone();
            }
            g = self.done_cv.wait(g).unwrap();
        }
    }
}

impl CancelWake for NativeTaskHandle {
    fn wake(&self) {
        let _guard = self.result.lock().unwrap();
        self.done_cv.notify_all();
    }
}

#[derive(Default)]
struct NativeScope {
    state: Mutex<NativeScopeState>,
}

#[derive(Default)]
struct NativeScopeState {
    children: Vec<Arc<Cancellation>>,
    cancelled: bool,
    failure: Option<RuntimeError>,
}

impl NativeScopeState {
    fn cancel(&mut self) {
        if !self.cancelled {
            self.cancelled = true;
            for child in &self.children {
                child.cancel();
            }
        }
    }
}

impl NativeScope {
    fn enroll(&self, child: &Arc<Cancellation>) -> Result<(), RuntimeError> {
        let mut state = self.state.lock().unwrap();
        if state.cancelled {
            return Err(state.failure.clone().unwrap_or(RuntimeError::Cancelled));
        }
        state.children.push(child.clone());
        Ok(())
    }

    fn child_failed(&self, err: &RuntimeError) {
        if !matches!(err, RuntimeError::Cancelled) {
            let mut state = self.state.lock().unwrap();
            if state.failure.is_none() {
                state.failure = Some(err.clone());
                state.cancel();
            }
        }
    }

    fn cancel(&self) {
        self.state.lock().unwrap().cancel();
    }
}

impl CancelWake for NativeScope {
    fn wake(&self) {
        self.cancel();
    }
}

#[derive(Default)]
struct ActiveTaskScope {
    scope: Arc<NativeScope>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

/// Process-wide shared concurrency & OS-handle registry shared across spawned isolated `NativeRuntime`s.
struct SharedConcurrency {
    next_handle: AtomicU64,
    next_task_id: AtomicU64,
    type_tags: Mutex<NativeTypeTags>,
    channels: Mutex<HashMap<u64, Arc<NativeChan>>>,
    tasks: Mutex<HashMap<u64, Arc<NativeTaskHandle>>>,
    tcp_listeners: Mutex<HashMap<u64, TcpListener>>,
    tcp_streams: Mutex<HashMap<u64, TcpStream>>,
}

impl SharedConcurrency {
    fn new() -> Self {
        Self {
            next_handle: AtomicU64::new(1),
            next_task_id: AtomicU64::new(2),
            type_tags: Mutex::default(),
            channels: Mutex::new(HashMap::new()),
            tasks: Mutex::new(HashMap::new()),
            tcp_listeners: Mutex::new(HashMap::new()),
            tcp_streams: Mutex::new(HashMap::new()),
        }
    }

    fn alloc_handle(&self) -> u64 {
        self.next_handle.fetch_add(1, Ordering::Relaxed)
    }

    fn alloc_task_id(&self) -> u64 {
        self.next_task_id.fetch_add(1, Ordering::Relaxed)
    }
}

const HANDLE_DOMAIN_MASK: u64 = 0xFF00_0000_0000_0000;
const HANDLE_INDEX_MASK: u64 = 0x00FF_FFFF_FFFF_FFFF;
const BIGINT_DOMAIN: u64 = 0xB100_0000_0000_0000;
const DATUM_DOMAIN: u64 = 0xD400_0000_0000_0000;
const SYNTAX_DOMAIN: u64 = 0x5700_0000_0000_0000;
const ENV_DOMAIN: u64 = 0xE100_0000_0000_0000;
const OP_DOMAIN: u64 = 0x0F00_0000_0000_0000;

#[derive(Clone, Debug)]
struct HandlerFrame {
    id: u64,
    saved_regs: SavedRegs,
    handler_closure: HeapRef,
    expected_tag: u64,
    extent_depth: usize,
    delim_depth: usize,
    temp_roots_depth: usize,
    shadow_top: *mut GcShadowFrame,
}

#[derive(Clone, Debug)]
struct DelimFrame {
    id: u64,
    delim_rsp: u64,
    extent_depth: usize,
    handler_depth: usize,
}

#[derive(Copy, Clone, Debug)]
struct NativeExtent {
    id: u64,
    kind: ExtentKind,
}

#[derive(Copy, Clone, Debug)]
enum ExtentKind {
    Wind {
        enter: HeapRef,
        exit: HeapRef,
        protected: bool,
    },
    Scratch(ScratchMark),
    TaskScope(u64),
}

impl ExtentKind {
    fn visit_roots(&mut self, visit: &mut dyn FnMut(&mut HeapRef)) {
        if let Self::Wind { enter, exit, .. } = self {
            if !enter.is_null() {
                visit(enter);
            }
            if !exit.is_null() {
                visit(exit);
            }
        }
    }
}

#[derive(Clone, Debug)]
struct NativeContinuation {
    task_id: u64,
    delim_id: u64,
    /// Whether the resumed value `T` of this `Continuation[T]` is a GC `HeapRef`.
    val_is_gc_ref: bool,
    /// Weak pointer to the GC-managed `BuiltInDescs::CONT` object owning this slot.
    /// Updated by `RootSet::sweep_weak` on relocation; cleared & reclaimed when unreachable.
    weak_obj: HeapRef,
    dst_rsp: u64,
    /// 8-byte aligned copy of `[dst_rsp .. delim_rsp)` so GC updates shadow-frame `HeapRef` slots directly in place!
    stack_words: Vec<u64>,
    stack_byte_len: usize,
    saved_regs: SavedRegs,
    saved_shadow_top: *mut GcShadowFrame,
    saved_temp_roots_depth: usize,
    extents: Vec<NativeExtent>,
    handlers: Vec<HandlerFrame>,
    nested_delimiters: Vec<DelimFrame>,
}

#[derive(Clone, Debug)]
pub(super) struct NativeEnvEntry {
    pub(super) binding_id: BindingId,
    pub(super) symbol_id: SymbolId,
    pub(super) ty: Type,
    pub(super) value: u64,
}

#[derive(Clone, Debug)]
pub(super) struct NativeEnv {
    pub(super) entries: Vec<NativeEnvEntry>,
}

#[derive(Copy, Clone, Debug)]
pub(super) struct NativeOperative {
    closure_obj: HeapRef,
    syn_arity: u32,
}

/// GC-managed slice layout matching `[+0: header | +8: len | +16: data_ptr | +24: owner | +32: byte_offset | +40: stride]`.
#[repr(C)]
struct NativeSliceObj {
    header: u64,
    len: usize,
    data_ptr: *mut u8,
    owner: HeapRef,
    byte_offset: usize,
    stride: usize,
}

struct PackedView {
    owner: HeapRef,
    external: *mut u8,
    byte_offset: usize,
    len: usize,
}

impl PackedView {
    #[inline]
    fn managed(owner: HeapRef) -> Self {
        Self {
            owner, external: std::ptr::null_mut(), byte_offset: 0,
            len: unsafe { owner.read_var_len() },
        }
    }

    #[inline]
    fn data(&self) -> *mut u8 {
        if self.owner.is_null() { self.external }
        else { unsafe { self.owner.var_data_ptr().add(self.byte_offset) } }
    }

    #[inline]
    fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.data(), self.len) }
    }

    #[inline]
    fn window(mut self, bounds: &[u64], stride: usize) -> Result<Self, RuntimeError> {
        if let [lo, hi] = *bounds {
            let (start, end) = (lo as usize, hi as usize);
            if start > end || end > self.len {
                return Err(RuntimeError::BoundsOutOfRange { index: end, len: self.len });
            }
            let skip = start * stride;
            if self.owner.is_null() { self.external = unsafe { self.external.add(skip) }; }
            self.byte_offset += skip;
            self.len = end - start;
        }
        Ok(self)
    }
}

/// Stable heap-allocated frozen-buffer descriptor matching `[+0: header | +8: len | +16: data_ptr]`.
#[repr(C)]
struct NativeFrozenObj {
    header: u64,
    len: usize,
    data_ptr: *const u8,
    stride: usize,
    tag: u64,
    backing: FrozenBacking,
}

enum FrozenBacking {
    Shared(Arc<SharedBuffer>),
    Local(HeapRef),
}

impl NativeFrozenObj {
    fn bytes(&self) -> &[u8] {
        // The runtime owns the immutable storage and rebases data_ptr after GC.
        unsafe { std::slice::from_raw_parts(self.data_ptr, self.len * self.stride) }
    }

    fn local_words(&self) -> &[u64] {
        debug_assert_eq!(self.stride, std::mem::size_of::<u64>());
        unsafe { std::slice::from_raw_parts(self.data_ptr.cast(), self.len) }
    }

    fn owner(&self) -> HeapRef {
        match self.backing {
            FrozenBacking::Local(owner) => owner,
            FrozenBacking::Shared(_) => HeapRef::NULL,
        }
    }
}

/// 100% Native Execution Runtime (zero bytecode VM, zero tree-walking evaluator!).
/// Executes every Flisp program, REPL input, unknown `vau`, runtime `eval`, exception,
/// dynamic extent, and multi-shot delimited continuation as fully-optimized native x86-64 machine code!
pub struct NativeRuntime {
    pub heap: Heap,
    pub task_id: u64,
    pub stdout: Vec<String>,
    pub syms: SymbolInterner,
    pub stream_stdout: bool,
    pub argv: Vec<String>,
    pub module_search_paths: Vec<std::path::PathBuf>,
    optimization: Optimization,
    source_provenance: Option<SourceProvenance>,
    profile_allocations: bool,
    continuation_traces: Option<Arc<Mutex<Vec<ContinuationTrace>>>>,

    // Loaded native executable modules (Arc-shared immutable code pages across spawned OS threads!)
    modules: Vec<Arc<JitModule>>,
    exec_restore_addr: usize,
    shared: Arc<SharedConcurrency>,
    cancel_flag: Option<Arc<Cancellation>>,

    // Merged module constant pools (indexed by ConstPoolBase offsets)
    const_strings: Vec<String>,
    const_bigints: Vec<BigInt>,
    const_datums: Vec<Datum>,
    const_syntaxes: Vec<Syntax>,
    const_operate_operands: Vec<Vec<Syntax>>,
    const_eval_types: Vec<Type>,

    // Runtime globals: BindingId.0 -> (raw_u64, is_gc_ref)
    globals: HashMap<u32, (u64, bool)>,

    // Henderson shadow GC root stack head (0 overhead for pure/numeric kernels!)
    shadow_top: *mut GcShadowFrame,
    /// Temporary GC roots protected across nested runtime hooks (e.g. `rt_push_extent`).
    temp_roots: Vec<HeapRef>,

    // Native control-flow stacks
    handlers: Vec<HandlerFrame>,
    delimiters: Vec<DelimFrame>,
    live_delimiters: HashSet<u64>,
    extents: Vec<NativeExtent>,
    task_scopes: HashMap<u64, ActiveTaskScope>,
    continuations: Vec<Option<NativeContinuation>>,
    free_continuations: Vec<usize>,
    next_id: u64,

    // Stable heap-allocated RestorePlan & pending structured error
    restore_plan: Box<RestorePlan>,
    pending_error: Option<RuntimeError>,

    // Managed non-GC handle tables (with GC-traced internal HeapRefs!)
    bigints: Vec<BigInt>,
    datums: Vec<Datum>,
    syntaxes: Vec<Syntax>,
    envs: Vec<NativeEnv>,
    operatives: Vec<NativeOperative>,
    frozen_bufs: HashMap<u64, Box<NativeFrozenObj>>,
    local_frozen_addrs: Vec<u64>,

    // Runtime reflective compilation owns a disjoint range of lexical IDs.
    next_eval_binding: u32,
    eval_type_defs: Vec<flisp_ir::TypeDef>,
    eval_instances: Arc<flisp_opt::monomorph::NominalInstances>,
    eval_type_functions: Vec<flisp_ir::TypeFunctionDef>,
    eval_protocol_defs: Vec<flisp_ir::ProtocolDef>,
    eval_protocol_impls: Vec<flisp_ir::ProtocolImpl>,
    monotonic_epoch: std::time::Instant,
}

/// Precise GC `RootSet` tracing:
/// 1. Every active native Henderson `GcShadowFrame` on the OS stack
/// 2. Every `GcShadowFrame` captured inside every suspended multi-shot `NativeContinuation`!
/// 3. Active & captured dynamic extent closures (`enter`/`exit`)
/// 4. Module globals, captured `Environment` entries, `Operative` closures, and `Slice` owners
/// 5. Optional in-flight temporary roots being allocated!
struct NativeRoots<'a> {
    shadow_top: *mut GcShadowFrame,
    temp_roots: &'a mut [HeapRef],
    handlers: &'a mut [HandlerFrame],
    globals: &'a mut HashMap<u32, (u64, bool)>,
    extents: &'a mut [NativeExtent],
    continuations: &'a mut [Option<NativeContinuation>],
    free_continuations: &'a mut Vec<usize>,
    envs: &'a mut [NativeEnv],
    operatives: &'a mut [NativeOperative],
    frozen_bufs: &'a mut HashMap<u64, Box<NativeFrozenObj>>,
    local_frozen_addrs: &'a [u64],
    extra: &'a mut [HeapRef],
}

/// The frame header and slots must be readable within the active stack or its saved copy.
unsafe fn visit_shadow_frame(
    frame: *mut GcShadowFrame,
    available_slots: usize,
    visitor: &mut dyn FnMut(&mut HeapRef),
) -> *mut GcShadowFrame {
    let (prev, count, live) = unsafe { ((*frame).prev, (*frame).count, (*frame).live) };
    if live.is_null() {
        return prev;
    }
    let slots = unsafe { frame.add(1).cast::<HeapRef>() };
    let count = (count as usize).min(available_slots);
    for i in 0..count.div_ceil(64) {
        let mut word = unsafe { *live.add(i) };
        while word != 0 {
            let index = i * 64 + word.trailing_zeros() as usize;
            if index >= count {
                break;
            }
            let slot = unsafe { &mut *slots.add(index) };
            if !slot.is_null() {
                visitor(slot);
            }
            word &= word - 1;
        }
    }
    prev
}

impl<'a> RootSet for NativeRoots<'a> {
    fn visit_roots(&mut self, visitor: &mut dyn FnMut(&mut HeapRef)) {
        // 1. Active native shadow GC stack frames
        let mut cur = self.shadow_top;
        while !cur.is_null() {
            cur = unsafe { visit_shadow_frame(cur, usize::MAX, visitor) };
        }

        // 2. Unkeyed continuations (if any); weak-keyed continuations are traced via ephemerons below.
        for cont in self.continuations.iter_mut().flatten() {
            if cont.weak_obj.is_null() {
                visit_continuation_roots(cont, visitor);
            }
        }

        // 3. Active dynamic extents & exception handler closures
        for h in self.handlers.iter_mut() {
            if !h.handler_closure.is_null() {
                visitor(&mut h.handler_closure);
            }
        }
        for ext in self.extents.iter_mut() {
            ext.kind.visit_roots(visitor);
        }

        // 4. Module globals (pass direct pointer into HashMap slot so GC updates IN PLACE!)
        for (val, is_ref) in self.globals.values_mut() {
            if *is_ref && *val != 0 {
                unsafe {
                    let slot = &mut *(val as *mut u64 as *mut HeapRef);
                    visitor(slot);
                }
            }
        }

        // 5. Captured runtime environments (pass direct pointer into entry.value so GC updates IN PLACE!)
        for env in self.envs.iter_mut() {
            for e in &mut env.entries {
                if type_is_gc_heap_ref(&e.ty) && e.value != 0 {
                    unsafe {
                        let slot = &mut *(&mut e.value as *mut u64 as *mut HeapRef);
                        visitor(slot);
                    }
                }
            }
        }

        // 6. Runtime operatives
        for op in self.operatives.iter_mut() {
            if !op.closure_obj.is_null() {
                visitor(&mut op.closure_obj);
            }
        }

        // 7. Local heap-backed frozen buffers (slices are first-class GC objects!).
        for &addr in self.local_frozen_addrs {
            if let Some(frozen) = self.frozen_bufs.get_mut(&addr) {
                if let FrozenBacking::Local(owner) = &mut frozen.backing {
                    visitor(owner);
                }
            }
        }

        // 8. In-flight temporary roots
        for r in self.temp_roots.iter_mut() {
            if !r.is_null() {
                visitor(r);
            }
        }
        for r in self.extra.iter_mut() {
            if !r.is_null() {
                visitor(r);
            }
        }
    }

    fn visit_any_roots(&mut self, _visitor: &mut dyn FnMut(&mut GcAny)) {}

    fn visit_ephemerons(
        &mut self,
        is_key_live: &mut dyn FnMut(HeapRef) -> bool,
        visit_val: &mut dyn FnMut(&mut HeapRef),
    ) {
        for cont in self.continuations.iter_mut().flatten() {
            if !cont.weak_obj.is_null() && is_key_live(cont.weak_obj) {
                visit_continuation_roots(cont, visit_val);
            }
        }
    }

    fn sweep_weak(&mut self, is_live: &mut dyn FnMut(&mut HeapRef) -> bool) {
        for (idx, slot) in self.continuations.iter_mut().enumerate() {
            let dead = match slot {
                Some(cont) if !cont.weak_obj.is_null() => !is_live(&mut cont.weak_obj),
                _ => false,
            };
            if dead {
                *slot = None;
                self.free_continuations.push(idx);
            }
        }
    }
}

fn visit_continuation_roots(cont: &mut NativeContinuation, visitor: &mut dyn FnMut(&mut HeapRef)) {
    for ext in &mut cont.extents {
        ext.kind.visit_roots(visitor);
    }
    for h in &mut cont.handlers {
        if !h.handler_closure.is_null() {
            visitor(&mut h.handler_closure);
        }
    }
    let mut address = cont.saved_shadow_top as u64;
    let header = std::mem::size_of::<GcShadowFrame>();
    let base_ptr = cont.stack_words.as_mut_ptr().cast::<u8>();
    // The links are original OS stack addresses; the slots live in the saved copy.
    while let Some(off) = address.checked_sub(cont.dst_rsp).map(|n| n as usize) {
        if off % 8 != 0 {
            break;
        }
        let Some(end) = off.checked_add(header) else {
            break;
        };
        let Some(slots_bytes) = cont.stack_byte_len.checked_sub(end) else {
            break;
        };
        let frame = unsafe { base_ptr.add(off).cast::<GcShadowFrame>() };
        let next = unsafe { visit_shadow_frame(frame, slots_bytes / 8, visitor) } as u64;
        debug_assert!(next == 0 || next > address);
        address = next;
    }
}

impl NativeRuntime {
    pub fn new(config: RuntimeConfig) -> Self {
        Self {
            heap: Heap::new(config.heap),
            task_id: config.task_id,
            stdout: Vec::new(),
            syms: SymbolInterner::new(),
            stream_stdout: config.stream_stdout,
            argv: config.argv,
            module_search_paths: Vec::new(),
            optimization: Optimization::default(),
            source_provenance: None,
            profile_allocations: false,
            continuation_traces: None,
            modules: Vec::new(),
            exec_restore_addr: 0,
            shared: Arc::new(SharedConcurrency::new()),
            cancel_flag: None,
            const_strings: Vec::new(),
            const_bigints: Vec::new(),
            const_datums: Vec::new(),
            const_syntaxes: Vec::new(),
            const_operate_operands: Vec::new(),
            const_eval_types: Vec::new(),
            globals: HashMap::new(),
            shadow_top: std::ptr::null_mut(),
            temp_roots: Vec::new(),
            handlers: Vec::new(),
            delimiters: Vec::new(),
            live_delimiters: HashSet::new(),
            extents: Vec::new(),
            task_scopes: HashMap::new(),
            continuations: Vec::new(),
            free_continuations: Vec::new(),
            next_id: 1,
            restore_plan: Box::new(RestorePlan::default()),
            pending_error: None,
            bigints: Vec::new(),
            datums: Vec::new(),
            syntaxes: Vec::new(),
            envs: Vec::new(),
            operatives: Vec::new(),
            frozen_bufs: HashMap::new(),
            local_frozen_addrs: Vec::new(),
            next_eval_binding: 0x7000_0000,
            eval_type_defs: Vec::new(),
            eval_instances: Arc::default(),
            eval_type_functions: Vec::new(),
            eval_protocol_defs: Vec::new(),
            eval_protocol_impls: Vec::new(),
            monotonic_epoch: std::time::Instant::now(),
        }
    }

    pub fn set_optimization(&mut self, optimization: Optimization) {
        self.optimization = optimization;
    }

    /// Track managed allocations in this isolate. Enable before compiling source.
    pub fn enable_allocation_profile(&mut self) {
        self.profile_allocations = true;
        self.source_provenance.get_or_insert_with(SourceProvenance::default);
    }

    pub fn enable_continuation_tracing(&mut self) {
        self.source_provenance.get_or_insert_with(SourceProvenance::default);
        self.continuation_traces.get_or_insert_with(Default::default);
    }

    pub fn take_continuation_traces(&mut self) -> Vec<ContinuationTrace> {
        self.continuation_traces.as_ref().map_or_else(Vec::new, |traces| {
            std::mem::take(&mut *traces.lock().unwrap())
        })
    }

    fn trace_continuation(&self, id: usize, action: ContinuationAction) {
        let (Some(traces), Some(provenance)) = (&self.continuation_traces, &self.source_provenance) else { return };
        let Some(continuation) = self.continuations.get(id).and_then(|c| c.as_ref()) else { return };
        let snapshot = StackSnapshot {
            rsp: continuation.dst_rsp,
            registers: continuation.saved_regs,
            words: &continuation.stack_words,
            len: continuation.stack_byte_len,
        };
        let frames = snapshot.frames(&self.modules, provenance);
        traces.lock().unwrap().push(ContinuationTrace { action, task: self.task_id, continuation: id, frames });
    }

    /// Managed-heap allocations grouped by source position and allocated type.
    pub fn allocation_profile(&self) -> Vec<AllocationProfileRow> {
        self.source_provenance.as_ref().map_or_else(Vec::new, |profile| profile.report(&self.heap))
    }

    fn fresh_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn const_pool_base(&self) -> ConstPoolBase {
        ConstPoolBase {
            strings: self.const_strings.len(),
            bigints: self.const_bigints.len(),
            datums: self.const_datums.len(),
            syntaxes: self.const_syntaxes.len(),
            operate_operands: self.const_operate_operands.len(),
            eval_types: self.const_eval_types.len(),
        }
    }

    pub fn runtime_symbols() -> RuntimeSymbols {
        RuntimeSymbols {
            rt_shadow_push: rt_shadow_push as *const () as usize,
            rt_shadow_pop: rt_shadow_pop as *const () as usize,
            rt_alloc_record: rt_alloc_record as *const () as usize,
            rt_alloc_sum: rt_alloc_sum as *const () as usize,
            rt_alloc_closure: rt_alloc_closure as *const () as usize,
            rt_patch_closure: rt_patch_closure as *const () as usize,
            rt_alloc_string: rt_alloc_string_raw as *const () as usize,
            rt_write_barrier: rt_write_barrier as *const () as usize,
            rt_load_global: rt_load_global as *const () as usize,
            rt_store_global: rt_store_global as *const () as usize,
            rt_const_string: rt_const_string as *const () as usize,
            rt_const_bigint: rt_const_bigint as *const () as usize,
            rt_const_datum: rt_const_datum as *const () as usize,
            rt_const_syntax: rt_const_syntax as *const () as usize,
            rt_box: rt_box as *const () as usize,
            rt_try_cast: rt_try_cast as *const () as usize,
            rt_intrinsic: rt_intrinsic as *const () as usize,
            rt_make_vau: rt_make_vau as *const () as usize,
            rt_capture_env: rt_capture_env as *const () as usize,
            rt_prepare_operate: rt_prepare_operate as *const () as usize,
            rt_prepare_eval: reflective::rt_prepare_eval as *const () as usize,
            rt_push_extent: rt_push_extent as *const () as usize,
            rt_pop_extent: rt_pop_extent as *const () as usize,
            rt_enter_scratch: rt_enter_scratch as *const () as usize,
            rt_exit_scratch: rt_exit_scratch as *const () as usize,
            rt_raise: rt_raise as *const () as usize,
            rt_raise_trap: rt_raise_trap as *const () as usize,
            rt_try_push: rt_try_push as *const () as usize,
            rt_try_pop: rt_try_pop as *const () as usize,
            rt_delim_push: rt_delim_push as *const () as usize,
            rt_delim_pop: rt_delim_pop as *const () as usize,
            rt_callcc_capture: rt_callcc_capture as *const () as usize,
            rt_cont_prepare_invoke: rt_cont_prepare_invoke as *const () as usize,
            rt_set_top_error: rt_set_top_error as *const () as usize,
        }
    }

    /// Compile an `SsaModule` to 100%-native x86-64 machine code linked against this runtime,
    /// register its constant pool, and keep its executable pages live.
    pub fn load_ssa(&mut self, ssa: &SsaModule) -> Result<usize, RuntimeError> {
        self.load_native_ssa(ssa, false)
    }

    fn load_native_ssa(&mut self, ssa: &SsaModule, profile_allocations: bool) -> Result<usize, RuntimeError> {
        let base = self.const_pool_base();
        let jit = JitModule::compile_with_runtime(
            ssa, Self::runtime_symbols(), base, &mut self.shared.type_tags.lock().unwrap(),
            RuntimeInstrumentation { allocations: profile_allocations, frames: self.continuation_traces.is_some() },
        ).map_err(RuntimeError::Internal)?;
        Ok(self.install_native_module(jit))
    }

    fn install_native_module(&mut self, mut jit: JitModule) -> usize {
        let pool = jit.take_const_pool();
        self.const_strings.extend(pool.strings);
        self.const_bigints.extend(pool.bigints);
        self.const_datums.extend(pool.datums);
        self.const_syntaxes.extend(pool.syntaxes);
        self.const_operate_operands.extend(pool.operate_operands);
        self.const_eval_types.extend(pool.eval_types);
        if self.exec_restore_addr == 0 {
            self.exec_restore_addr =
                unsafe { jit.code_base().add(jit.trampolines().exec_restore) as usize };
        }
        let idx = self.modules.len();
        self.modules.push(Arc::new(jit));
        idx
    }

    /// Compile Flisp source code (resolving any multi-file `(import ...)` dependencies!)
    /// with **FULL optimizations** (`expand -> typecheck -> peval -> lower -> full SSA opt -> native x86-64`)
    /// and execute `__module_init` + `main` (if present) 100% natively on the CPU!
    pub fn compile_and_run_source(
        &mut self,
        module_name: &str,
        file_name: &str,
        src: &str,
    ) -> Result<Value, RuntimeError> {
        self.compile_and_run_expanded(|config, paths, sm, syms, origins, diags| {
            load_and_expand_graph(
                module_name, Some(std::path::Path::new(file_name)), src, paths, config, sm, syms,
                origins, diags,
            )
        })
    }

    /// Stateful incremental REPL evaluation: preserves live runtime global bindings
    /// (including mutated `Cell`s and `Buffer`s) across prompts without re-executing
    /// previously evaluated `def` initializers. Globals are keyed by `(owner_module, name)`
    /// so REPL bindings never collide with imported module globals of the same name.
    pub fn compile_and_run_repl_step(
        &mut self,
        src: &str,
        live_globals: &mut HashMap<(String, String), (u64, bool)>,
        redefined_names: &[&str],
        clear_seed: bool,
    ) -> Result<Value, RuntimeError> {
        let mut sources = SourceMap::new();
        let mut local_origins = OriginTable::new();
        let mut diags = DiagnosticBag::new();
        let expanded = load_and_expand_graph(
            "repl",
            Some(std::path::Path::new("<repl>")),
            src,
            &self.module_search_paths,
            ExpandConfig { target: TargetTriple::host(), ..ExpandConfig::default() },
            &mut sources,
            &mut self.syms,
            &mut local_origins,
            &mut diags,
        );
        if diags.has_errors() {
            return Err(RuntimeError::InvalidSyntax(diags.render_all(
                &sources,
                Some(&local_origins),
                Some(&self.syms),
            )));
        }
        let mut tc = TypeChecker::new();
        let mut typed = tc.check_module(&expanded.module, &self.syms, &mut diags).module;
        if diags.has_errors() {
            return Err(RuntimeError::InvalidSyntax(diags.render_all(
                &sources,
                Some(&local_origins),
                Some(&self.syms),
            )));
        }
        let report = monomorphize_module(&mut typed, &mut self.syms, &mut diags);
        if diags.has_errors() {
            return Err(RuntimeError::InvalidSyntax(diags.render_all(
                &sources,
                Some(&local_origins),
                Some(&self.syms),
            )));
        }

        // Preserve already-evaluated non-function globals without re-running their initializers,
        // namespaced by `(owner_module, name)` so imported module globals never collide with REPL defs.
        let mut tracked_defs: Vec<((String, String), u32)> = Vec::new();
        for def in &mut typed.defs {
            if matches!(def.init.kind, flisp_ir::TypedExprKind::Fn { .. }) {
                continue;
            }
            let owner = expanded
                .imported_definitions
                .get(&def.id)
                .map(|sym| self.syms.resolve(*sym).to_owned())
                .unwrap_or_else(|| "repl".to_owned());
            let name = self.syms.resolve(def.name).to_owned();
            let key = (owner.clone(), name.clone());
            if !(owner == "repl" && name == "__repl_res") {
                tracked_defs.push((key.clone(), def.id.0));
            }
            let is_redefined =
                owner == "repl" && redefined_names.iter().any(|&r| r == name.as_str());
            if !clear_seed && !is_redefined && let Some(&saved) = live_globals.get(&key) {
                self.globals.insert(def.id.0, saved);
                let span = def.init.span;
                let origin = def.init.origin;
                def.effects = flisp_common::EffectSet::READ;
                def.init = flisp_ir::TypedExpr {
                    kind: flisp_ir::TypedExprKind::Var {
                        id: def.id,
                        name: def.name,
                        type_args: Vec::new(),
                    },
                    ty: def.ty.clone(),
                    effects: flisp_common::EffectSet::READ,
                    is_tail: false,
                    span,
                    origin,
                };
            }
        }

        let (ssa, _, _) = self.optimization.lower(&mut typed, &mut self.syms);
        if !typed.type_defs.is_empty() {
            self.eval_type_defs = typed.type_defs.clone();
            self.eval_instances = Arc::new(report.instances);
        }
        if !expanded.module.type_functions.is_empty() {
            self.eval_type_functions = expanded.module.type_functions.clone();
        }
        if !expanded.module.protocol_defs.is_empty() {
            self.eval_protocol_defs = expanded.module.protocol_defs.clone();
        }
        if !expanded.module.protocol_impls.is_empty() {
            self.eval_protocol_impls = expanded.module.protocol_impls.clone();
        }
        // Root EVERY existing HeapRef in `live_globals` across the step (even redefined or
        // type-replaced keys) so a moving GC before an error can never leave stale HeapRefs!
        let root_base = self.temp_roots.len();
        let mut pinned_keys: Vec<(String, String)> = Vec::new();
        for (k, &(raw, is_ref)) in live_globals.iter() {
            if is_ref && raw != 0 {
                pinned_keys.push(k.clone());
                self.temp_roots.push(HeapRef(raw as usize));
            }
        }
        let run_res = self.run_native_ssa(&ssa, false);
        // Sync back GC-relocated HeapRefs for all prior live_globals before truncating temp_roots.
        for (i, k) in pinned_keys.into_iter().enumerate() {
            if let Some(slot) = live_globals.get_mut(&k) {
                slot.0 = self.temp_roots[root_base + i].0 as u64;
            }
        }
        self.temp_roots.truncate(root_base);
        if run_res.is_ok() {
            if clear_seed {
                live_globals.clear();
            } else {
                for &r in redefined_names {
                    live_globals.remove(&("repl".to_owned(), r.to_owned()));
                }
            }
            for (key, bid) in &tracked_defs {
                if let Some(&entry) = self.globals.get(bid) {
                    live_globals.insert(key.clone(), entry);
                }
            }
        }
        run_res
    }

    /// Reset all live REPL session state (globals, handle tables, continuations, and heap).
    pub fn reset_session(&mut self) {
        self.globals.clear();
        self.temp_roots.clear();
        self.handlers.clear();
        self.delimiters.clear();
        self.live_delimiters.clear();
        self.extents.clear();
        self.continuations.clear();
        self.free_continuations.clear();
        self.bigints.clear();
        self.datums.clear();
        self.syntaxes.clear();
        self.envs.clear();
        self.operatives.clear();
        self.frozen_bufs.clear();
        self.local_frozen_addrs.clear();
        self.eval_type_defs.clear();
        self.eval_instances = Arc::default();
        self.eval_type_functions.clear();
        self.eval_protocol_defs.clear();
        self.eval_protocol_impls.clear();
        self.stdout.clear();
        self.heap = Heap::new(self.heap.config.clone());
    }

    /// Start a shipped native program without reading or recompiling its source.
    pub fn run_native_program(&mut self, program: NativeProgram) -> Result<Value, RuntimeError> {
        if !self.modules.is_empty() {
            return Err(RuntimeError::Internal("native program requires a new runtime".into()));
        }
        let NativeProgram {
            code,
            symbols,
            tags,
            eval_type_defs,
            eval_instances,
            eval_type_functions,
            eval_protocol_defs,
            eval_protocol_impls,
            init,
            main,
            optimization,
        } = program;
        let jit = JitModule::from_runtime_image(code, &Self::runtime_symbols()).map_err(RuntimeError::Internal)?;
        self.syms = symbols;
        *self.shared.type_tags.lock().unwrap() = tags;
        self.eval_type_defs = eval_type_defs;
        self.eval_instances = Arc::new(eval_instances);
        self.eval_type_functions = eval_type_functions;
        self.eval_protocol_defs = eval_protocol_defs;
        self.eval_protocol_impls = eval_protocol_impls;
        self.optimization = optimization;
        let module = self.install_native_module(jit);
        self.run_installed_entries(module, init.as_ref(), main.as_ref())
    }

    fn compile_and_run_expanded(
        &mut self,
        expand: impl FnOnce(
            ExpandConfig,
            &[std::path::PathBuf],
            &mut SourceMap,
            &mut SymbolInterner,
            &mut OriginTable,
            &mut DiagnosticBag,
        ) -> ExpandOutput,
    ) -> Result<Value, RuntimeError> {
        let mut sources = SourceMap::new();
        let mut local_origins = OriginTable::new();
        let (sm, origins) = match &mut self.source_provenance {
            Some(profile) => (&mut profile.sources, &mut profile.origins),
            None => (&mut sources, &mut local_origins),
        };
        let mut diags = DiagnosticBag::new();
        let expanded = expand(
            ExpandConfig {
                target: TargetTriple::host(),
                ..ExpandConfig::default()
            },
            &self.module_search_paths,
            sm,
            &mut self.syms,
            origins,
            &mut diags,
        );
        if diags.has_errors() {
            return Err(RuntimeError::InvalidSyntax(diags.render_all(
                sm,
                Some(origins),
                Some(&self.syms),
            )));
        }
        let mut tc = TypeChecker::new();
        let mut typed = tc
            .check_module(&expanded.module, &self.syms, &mut diags)
            .module;
        if diags.has_errors() {
            return Err(RuntimeError::InvalidSyntax(diags.render_all(
                sm,
                Some(origins),
                Some(&self.syms),
            )));
        }
        let report = monomorphize_module(&mut typed, &mut self.syms, &mut diags);
        if diags.has_errors() {
            return Err(RuntimeError::InvalidSyntax(diags.render_all(
                sm,
                Some(origins),
                Some(&self.syms),
            )));
        }
        if self.stream_stdout && !diags.items().is_empty() {
            eprint!("{}", diags.render_all(sm, Some(origins), Some(&self.syms)));
        }
        let (mut ssa, _, _) = if self.continuation_traces.is_some() {
            self.optimization.lower_debug(&mut typed, &mut self.syms, origins)
        } else {
            self.optimization.lower(&mut typed, &mut self.syms)
        };
        if !typed.type_defs.is_empty() {
            self.eval_type_defs = typed.type_defs.clone();
            self.eval_instances = Arc::new(report.instances);
        }
        if !expanded.module.type_functions.is_empty() {
            self.eval_type_functions = expanded.module.type_functions.clone();
        }
        if !expanded.module.protocol_defs.is_empty() {
            self.eval_protocol_defs = expanded.module.protocol_defs.clone();
        }
        if !expanded.module.protocol_impls.is_empty() {
            self.eval_protocol_impls = expanded.module.protocol_impls.clone();
        }
        let profiling = self.register_allocation_sites(&mut ssa, &typed.type_defs);
        self.run_native_ssa(&ssa, profiling)
    }

    fn register_allocation_sites(&mut self, ssa: &mut SsaModule, defs: &[flisp_ir::TypeDef]) -> bool {
        let Some(profile) = &mut self.source_provenance else { return false };
        if !self.profile_allocations { return false; }
        profile.register(ssa, &self.syms, defs);
        true
    }

    /// Load and run an already-compiled `SsaModule` 100% natively!
    pub fn run_ssa_module(&mut self, ssa: &SsaModule) -> Result<Value, RuntimeError> {
        self.run_native_ssa(ssa, false)
    }

    fn run_native_ssa(&mut self, ssa: &SsaModule, profile_allocations: bool) -> Result<Value, RuntimeError> {
        let mod_idx = self.load_native_ssa(ssa, profile_allocations)?;
        let result_type = |id: flisp_ir::FuncId| &ssa.functions[id.0 as usize].ret_ty;
        self.run_installed_entries(mod_idx, ssa.init_func.map(result_type), ssa.entry_func.map(result_type))
    }

    fn run_installed_entries(&mut self, mod_idx: usize, init: Option<&Type>, main: Option<&Type>) -> Result<Value, RuntimeError> {
        let mut init_raw = 0;
        if init.is_some() {
            let init_ptr = self.modules[mod_idx]
                .fn_ptr("__module_init")
                .ok_or_else(|| RuntimeError::Internal("missing __module_init".into()))?;
            init_raw = self.invoke_top_level(mod_idx, init_ptr, 0, 0)?;
        }

        if let Some(ret_ty) = main {
            let main_ptr = self.modules[mod_idx]
                .fn_ptr("main")
                .ok_or_else(|| RuntimeError::Internal("missing main".into()))?;
            let raw = self.invoke_top_level(mod_idx, main_ptr, 0, 0)?;
            Ok(self.decode_value(raw, ret_ty))
        } else {
            Ok(self.decode_value(init_raw, init.unwrap_or(&Type::Unit)))
        }
    }

    /// Invoke a named 0-arg native function from the most recently loaded module.
    pub fn call_named_0(&mut self, name: &str, ret_ty: &Type) -> Result<Value, RuntimeError> {
        let (mod_idx, ptr) = self
            .modules
            .iter()
            .enumerate()
            .rev()
            .find_map(|(i, m)| m.fn_ptr(name).map(|p| (i, p)))
            .ok_or_else(|| RuntimeError::UnboundName(name.into()))?;
        let raw = self.invoke_top_level(mod_idx, ptr, 0, 0)?;
        Ok(self.decode_value(raw, ret_ty))
    }

    /// Safely invoke a native x86-64 function pointer through `top_level_call` trampoline.
    fn invoke_top_level(
        &mut self,
        mod_idx: usize,
        fn_ptr: *const u8,
        arg0: u64,
        arg1: u64,
    ) -> Result<u64, RuntimeError> {
        self.pending_error = None;
        let top_ptr = unsafe {
            self.modules[mod_idx]
                .code_base()
                .add(self.modules[mod_idx].trampolines().top_level_call)
        };
        let top_fn: extern "C" fn(u64, u64, u64) -> u64 = unsafe { std::mem::transmute(top_ptr) };
        let res = {
            let _guard = RuntimeGuard::enter(self);
            top_fn(fn_ptr as u64, arg0, arg1)
        };
        self.heap.flush_allocations();
        if let Some(err) = self.pending_error.take() {
            Err(err)
        } else {
            Ok(res)
        }
    }

    /// Decode a raw 64-bit native return value using its static Flisp `Type` into a `Value`.
    pub fn decode_value(&self, raw: u64, ty: &Type) -> Value {
        match ty {
            Type::Unit => Value::Unit,
            Type::Bool => Value::Bool(raw != 0),
            Type::Char => Value::Char(char::from_u32(raw as u32).unwrap_or('\0')),
            Type::Int(IntWidth::I8) => Value::I8(raw as i8),
            Type::Int(IntWidth::I16) => Value::I16(raw as i16),
            Type::Int(IntWidth::I32) => Value::I32(raw as i32),
            Type::Int(IntWidth::I64) => Value::I64(raw as i64),
            Type::Int(IntWidth::ISize) => Value::ISize(raw as isize),
            Type::Int(IntWidth::U8) => Value::U8(raw as u8),
            Type::Int(IntWidth::U16) => Value::U16(raw as u16),
            Type::Int(IntWidth::U32) => Value::U32(raw as u32),
            Type::Int(IntWidth::U64) => Value::U64(raw),
            Type::Int(IntWidth::USize) => Value::USize(raw as usize),
            Type::Float(flisp_ir::FloatWidth::F32) => Value::F32(f32::from_bits(raw as u32)),
            Type::Float(flisp_ir::FloatWidth::F64) => Value::F64(f64::from_bits(raw)),
            Type::BigInt => {
                if let Some(b) = self.get_bigint(raw) {
                    Value::BigInt(b.clone())
                } else {
                    Value::BigInt(BigInt::zero())
                }
            }
            Type::Symbol => Value::Symbol(SymbolId(raw as u32)),
            Type::String => Value::String(HeapRef(raw as usize)),
            Type::Datum => {
                if let Some(d) = self.get_datum(raw) {
                    Value::Datum(d.clone())
                } else {
                    Value::Unit
                }
            }
            Type::Syntax => {
                if let Some(s) = self.get_syntax(raw) {
                    Value::Syntax(s.clone())
                } else {
                    Value::Unit
                }
            }
            Type::Cell(_) => Value::Cell(HeapRef(raw as usize)),
            Type::Fn { .. } => Value::Closure(HeapRef(raw as usize)),
            Type::Continuation(_) => Value::Continuation(HeapRef(raw as usize)),
            Type::Operative => Value::Operative(raw),
            Type::Environment => Value::Environment(raw),
            Type::Buffer(elem) => {
                let obj = HeapRef(raw as usize);
                let len = if obj.is_null() {
                    0
                } else {
                    unsafe { obj.read_var_len() }
                };
                Value::Buffer {
                    obj,
                    elem: elem_kind_from_ty(elem),
                    len,
                }
            }
            Type::Array { len, .. } => Value::Array { obj: HeapRef(raw as usize), len: *len },
            Type::FrozenBuffer(elem) => {
                if raw == 0 { return Value::Unit; }
                let Some(fb) = self.frozen_bufs.get(&raw) else {
                    return Value::Unit;
                };
                let elem = elem_kind_from_ty(elem);
                match &fb.backing {
                    FrozenBacking::Shared(buf) => Value::FrozenBuffer { buf: buf.clone(), elem },
                    FrozenBacking::Local(_) => Value::LocalFrozenBuffer { len: fb.len, elem },
                }
            }
            Type::Any => {
                if raw == 0 {
                    return Value::Any(Box::new(Value::Unit));
                }
                let hr = HeapRef(raw as usize);
                let tag = unsafe { *(hr.payload_ptr() as *const u64) };
                let payload = unsafe { *(hr.payload_ptr().add(8) as *const u64) };
                Value::Any(Box::new(self.decode_tagged(tag, payload)))
            }
            Type::Named { def, .. } => Value::Record {
                type_id: *def,
                obj: HeapRef(raw as usize),
                fields: vec![],
            },
            _ => Value::RawWord(raw),
        }
    }

    fn decode_tagged(&self, tag: u64, payload: u64) -> Value {
        if native_tag_is_exact(tag) {
            if let Some(ty) = self.shared.type_tags.lock().unwrap().resolve(tag) {
                return self.decode_value(payload, ty);
            }
        }
        match tag {
            1 => Value::Unit,
            2 => Value::Bool(payload != 0),
            3 => Value::Char(char::from_u32(payload as u32).unwrap_or('\0')),
            4 => Value::I8(payload as i8),
            5 => Value::I16(payload as i16),
            6 => Value::I32(payload as i32),
            7 => Value::I64(payload as i64),
            8 => Value::ISize(payload as isize),
            9 => Value::U8(payload as u8),
            10 => Value::U16(payload as u16),
            11 => Value::U32(payload as u32),
            12 => Value::U64(payload),
            13 => Value::USize(payload as usize),
            14 => Value::F32(f32::from_bits(payload as u32)),
            15 => Value::F64(f64::from_bits(payload)),
            16 => self.decode_value(payload, &Type::BigInt),
            17 => Value::String(HeapRef(payload as usize)),
            18 => Value::Symbol(SymbolId(payload as u32)),
            19 => self.decode_value(payload, &Type::Datum),
            20 => self.decode_value(payload, &Type::Syntax),
            21 => Value::Environment(payload),
            22 => Value::Operative(payload),
            23 => Value::Continuation(HeapRef(payload as usize)),
            24 => Value::Closure(HeapRef(payload as usize)),
            25 => Value::Cell(HeapRef(payload as usize)),
            34 => {
                let obj = HeapRef(payload as usize);
                Value::Array { obj, len: unsafe { obj.read_var_len() } as u64 }
            }
            _ => Value::RawWord(payload),
        }
    }

    fn type_tag_name(&self, tag: u64) -> std::borrow::Cow<'static, str> {
        if native_tag_is_exact(tag) {
            if let Some(ty) = self.shared.type_tags.lock().unwrap().resolve(tag) {
                return ty.format(&self.syms, &[]).into();
            }
        }
        native_type_tag_name(tag).into()
    }

    // ---- Internal allocation helpers with full NativeRoots tracing ----

    #[inline]
    pub(super) fn push_bigint(&mut self, b: BigInt) -> u64 {
        self.bigints.push(b);
        BIGINT_DOMAIN | (self.bigints.len() as u64)
    }

    #[inline]
    pub(super) fn get_bigint(&self, h: u64) -> Option<&BigInt> {
        if (h & HANDLE_DOMAIN_MASK) == BIGINT_DOMAIN {
            self.bigints.get(((h & HANDLE_INDEX_MASK).saturating_sub(1)) as usize)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn push_datum(&mut self, d: Datum) -> u64 {
        self.datums.push(d);
        DATUM_DOMAIN | (self.datums.len() as u64)
    }

    #[inline]
    pub(super) fn get_datum(&self, h: u64) -> Option<&Datum> {
        if (h & HANDLE_DOMAIN_MASK) == DATUM_DOMAIN {
            self.datums.get(((h & HANDLE_INDEX_MASK).saturating_sub(1)) as usize)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn push_syntax(&mut self, s: Syntax) -> u64 {
        self.syntaxes.push(s);
        SYNTAX_DOMAIN | (self.syntaxes.len() as u64)
    }

    #[inline]
    pub(super) fn get_syntax(&self, h: u64) -> Option<&Syntax> {
        if (h & HANDLE_DOMAIN_MASK) == SYNTAX_DOMAIN {
            self.syntaxes.get(((h & HANDLE_INDEX_MASK).saturating_sub(1)) as usize)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn push_env(&mut self, env: NativeEnv) -> u64 {
        self.envs.push(env);
        ENV_DOMAIN | (self.envs.len() as u64)
    }

    #[inline]
    pub(super) fn get_env(&self, h: u64) -> Option<&NativeEnv> {
        if (h & HANDLE_DOMAIN_MASK) == ENV_DOMAIN {
            self.envs.get(((h & HANDLE_INDEX_MASK).saturating_sub(1)) as usize)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn get_env_mut(&mut self, h: u64) -> Option<&mut NativeEnv> {
        if (h & HANDLE_DOMAIN_MASK) == ENV_DOMAIN {
            self.envs.get_mut(((h & HANDLE_INDEX_MASK).saturating_sub(1)) as usize)
        } else {
            None
        }
    }

    #[inline]
    pub(super) fn push_operative(&mut self, op: NativeOperative) -> u64 {
        self.operatives.push(op);
        OP_DOMAIN | (self.operatives.len() as u64)
    }

    #[inline]
    pub(super) fn get_operative(&self, h: u64) -> Option<NativeOperative> {
        if (h & HANDLE_DOMAIN_MASK) == OP_DOMAIN {
            self.operatives.get(((h & HANDLE_INDEX_MASK).saturating_sub(1)) as usize).copied()
        } else {
            None
        }
    }

    #[inline]
    fn packed_view(&self, value: u64, tag: u64) -> Result<PackedView, RuntimeError> {
        Ok(match tag {
            26 | 34 => PackedView::managed(HeapRef(value as usize)),
            27 => {
                let Some(frozen) = self.frozen_bufs.get(&value) else {
                    return Err(RuntimeError::TypeMismatch {
                        expected: "FrozenBuffer".into(), found: "invalid handle".into(),
                    });
                };
                PackedView {
                    owner: frozen.owner(), external: frozen.data_ptr.cast_mut(), byte_offset: 0, len: frozen.len,
                }
            }
            0 | 28 | 29 => {
                let slice = unsafe { &*(value as *const NativeSliceObj) };
                PackedView {
                    owner: slice.owner, external: slice.data_ptr, byte_offset: slice.byte_offset, len: slice.len,
                }
            }
            _ => unreachable!("invalid packed view tag {tag}"),
        })
    }

    #[inline]
    fn alloc_native_slice(&mut self, mut view: PackedView, stride: usize, origin: OriginId) -> u64 {
        let obj = self.with_roots(std::slice::from_mut(&mut view.owner), |heap, roots| {
            heap.alloc_fixed(BuiltInDescs::NATIVE_SLICE, origin, roots)
        });
        unsafe {
            let slice = obj.as_ptr().cast::<NativeSliceObj>();
            (*slice).len = view.len;
            (*slice).data_ptr = view.data();
            (*slice).owner = view.owner;
            (*slice).byte_offset = view.byte_offset;
            (*slice).stride = stride;
        }
        if !view.owner.is_null() {
            self.heap.write_barrier(obj, view.owner);
        }
        obj.0 as u64
    }

    #[inline]
    fn refresh_view_ptrs(&mut self) {
        for &addr in &self.local_frozen_addrs {
            if let Some(frozen) = self.frozen_bufs.get_mut(&addr) {
                if let FrozenBacking::Local(owner) = frozen.backing {
                    frozen.data_ptr = owner.var_data_ptr();
                }
            }
        }
    }

    #[inline]
    fn with_roots<R>(&mut self, extra: &mut [HeapRef], action: impl FnOnce(&mut Heap, &mut NativeRoots<'_>) -> R) -> R {
        // See LLVM statepoints: derived pointers are rebuilt after relocation,
        // not on allocation fast paths. The collector traces and rewrites the
        // owning roots before we recreate these interior addresses.
        // https://llvm.org/docs/Statepoints.html
        self.heap.flush_allocations();
        let before = (self.heap.stats.minor_collections, self.heap.stats.major_collections);
        let mut roots = NativeRoots {
            shadow_top: self.shadow_top,
            temp_roots: &mut self.temp_roots,
            handlers: &mut self.handlers,
            globals: &mut self.globals,
            extents: &mut self.extents,
            continuations: &mut self.continuations,
            free_continuations: &mut self.free_continuations,
            envs: &mut self.envs,
            operatives: &mut self.operatives,
            frozen_bufs: &mut self.frozen_bufs,
            local_frozen_addrs: &self.local_frozen_addrs,
            extra,
        };
        let result = action(&mut self.heap, &mut roots);
        if before != (self.heap.stats.minor_collections, self.heap.stats.major_collections) {
            self.refresh_view_ptrs();
        }
        result
    }

    fn check_packed_allocation(&self, len: usize, stride: usize) -> Result<(), RuntimeError> {
        // The native packed-buffer descriptor adds a header, length and at
        // most seven bytes of alignment. Keep pointer arithmetic in range.
        if len.checked_mul(stride).is_none_or(|bytes| bytes > MAX_PACKED_PAYLOAD) {
            return Err(RuntimeError::Arithmetic("packed allocation size exceeds addressable memory".into()));
        }
        Ok(())
    }

    fn alloc_var_rooted(
        &mut self,
        desc: flisp_ir::DescId,
        len: usize,
        origin: OriginId,
        extra: &mut [HeapRef],
    ) -> HeapRef {
        if let Some(obj) = unsafe { self.heap.try_alloc_packed::<true>(desc, len, origin) } {
            return obj;
        }
        self.with_roots(extra, |heap, roots| heap.alloc_var(desc, len, origin, roots))
    }

    fn alloc_native_words(
        &mut self,
        desc: flisp_ir::DescId,
        prefix: &[u64],
        fields: &mut [u64],
        bitmap: &[u64],
        origin: OriginId,
        site: u32,
    ) -> u64 {
        self.with_roots(&mut [], |heap, roots| {
            heap.alloc_native_words(desc, prefix, fields, bitmap, origin, site, roots).0 as u64
        })
    }

    fn alloc_native_option(&mut self, some: Option<(u64, u64)>, origin: OriginId) -> u64 {
        match some {
            Some((value, bitmap)) => {
                self.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[1], &mut [value], &[bitmap], origin, 0)
            }
            None => self.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[0], &mut [], &[], origin, 0),
        }
    }

    #[inline]
    unsafe fn alloc_uninit_var_rooted(
        &mut self,
        desc: flisp_ir::DescId,
        len: usize,
        origin: OriginId,
        extra: &mut [HeapRef],
    ) -> HeapRef {
        if let Some(obj) = unsafe { self.heap.try_alloc_packed::<false>(desc, len, origin) } {
            return obj;
        }
        unsafe { self.alloc_uninit_var_slow(desc, len, origin, extra) }
    }

    #[inline(never)]
    unsafe fn alloc_uninit_var_slow(
        &mut self, desc: flisp_ir::DescId, len: usize, origin: OriginId, extra: &mut [HeapRef],
    ) -> HeapRef {
        let obj = self.with_roots(extra, |heap, roots| unsafe { heap.alloc_uninit_var(desc, len, origin, roots) });
        if cfg!(debug_assertions) && desc == BuiltInDescs::BUF_REF {
            let header = unsafe { obj.read_header() };
            debug_assert!(flisp_gc::header_space(header) == flisp_gc::SpaceKind::Nursery
                || flisp_gc::object::header_is_remembered(header));
        }
        obj
    }

    #[inline]
    fn copy_string_bytes(
        &mut self, mut source: PackedView, descriptor: flisp_ir::DescId, origin: OriginId,
    ) -> HeapRef {
        let result = unsafe {
            self.alloc_uninit_var_rooted(descriptor, source.len, origin, std::slice::from_mut(&mut source.owner))
        };
        unsafe { move_bytes(source.data(), result.var_data_ptr(), source.len) };
        result
    }

    #[inline(always)]
    fn text_view(&self, value: u64, tag: u64, bounds: &mut &[u64]) -> Result<PackedView, RuntimeError> {
        if tag & 0xff == 0 {
            return Ok(PackedView::managed(HeapRef(value as usize)));
        }
        let (byte_offset, text) = string_part(&self.heap, &self.const_strings, value, tag, bounds)?;
        let pooled = tag & POOL_STRING != 0;
        Ok(PackedView {
            owner: if pooled { HeapRef::NULL } else { HeapRef(value as usize) },
            external: if pooled { text.as_ptr().cast_mut() } else { std::ptr::null_mut() },
            byte_offset, len: text.len(),
        })
    }

    fn concat_strings<const WINDOWS: bool>(
        &mut self, a: u64, b: u64, tags: u64, mut bounds: &[u64], origin: OriginId,
    ) -> Result<HeapRef, RuntimeError> {
        let mask = if WINDOWS { 0xff } else { POOL_STRING };
        let mut left = self.text_view(a, tags & mask, &mut bounds)?;
        let mut right = self.text_view(b, (tags >> 8) & mask, &mut bounds)?;
        let len = left.len + right.len;
        self.check_packed_allocation(len, 1)?;
        let mut sources = [left.owner, right.owner];
        let result = unsafe { self.alloc_uninit_var_rooted(BuiltInDescs::STRING, len, origin, &mut sources) };
        [left.owner, right.owner] = sources;
        unsafe {
            move_bytes(left.data(), result.var_data_ptr(), left.len);
            move_bytes(right.data(), result.var_data_ptr().add(left.len), right.len);
        }
        Ok(result)
    }

    #[inline(never)]
    fn concat_scalar<const INTEGER: bool>(
        &mut self, mut source: HeapRef, value: u64, tag: u64, prepend: bool, origin: OriginId,
    ) -> Result<HeapRef, RuntimeError> {
        let mut buffer;
        let scalar = if INTEGER {
            ScalarText::Number(Decimal::from_tag(value, tag))
        } else {
            buffer = FloatBuffer::EMPTY;
            ScalarText::from_tag(value, tag, &mut buffer)
        };
        let text_len = unsafe { source.read_var_len() };
        let width = scalar.len();
        let len = text_len + width;
        self.check_packed_allocation(len, 1)?;
        let result = unsafe {
            self.alloc_uninit_var_rooted(BuiltInDescs::STRING, len, origin, std::slice::from_mut(&mut source))
        };
        let (text_at, scalar_at) = if prepend { (width, 0) } else { (0, text_len) };
        unsafe {
            let dst = result.var_data_ptr();
            scalar.write(dst.add(scalar_at));
            move_bytes(source.var_data_ptr(), dst.add(text_at), text_len);
        }
        Ok(result)
    }

    #[inline]
    fn string_from_bytes(&mut self, args: &[u64], representation: u64, origin: OriginId) -> Result<HeapRef, RuntimeError> {
        let take = representation & flisp_codegen::runtime_abi::TAKE_BYTE_BUFFER != 0;
        let tag = representation & !flisp_codegen::runtime_abi::TAKE_BYTE_BUFFER;
        let view = self.packed_view(args[0], tag)?.window(&args[1..], 1)?;
        let bytes = view.bytes();
        if !short_ascii(bytes) && let Err(error) = std::str::from_utf8(bytes) {
            return self.string_from_invalid_bytes(view, error.valid_up_to(), origin);
        }
        if take {
            debug_assert!(tag == 26 && args.len() == 1);
            unsafe { view.owner.seal_utf8_buffer() };
            return Ok(view.owner);
        }
        self.check_packed_allocation(view.len, 1)?;
        Ok(self.copy_string_bytes(view, BuiltInDescs::STRING, origin))
    }

    #[cold]
    fn string_from_invalid_bytes(
        &mut self, mut view: PackedView, prefix: usize, origin: OriginId,
    ) -> Result<HeapRef, RuntimeError> {
        let bytes = view.bytes();
        const REPLACEMENT: &[u8] = "\u{fffd}".as_bytes();
        // Utf8Chunks implements the same replacement semantics as
        // String::from_utf8_lossy. Size then write directly in O(n) time and
        // O(1) auxiliary space, including on malformed inputs.
        // https://doc.rust-lang.org/std/str/struct.Utf8Chunks.html
        let len = bytes[prefix..].utf8_chunks().fold(prefix, |len, chunk| {
            len.saturating_add(chunk.valid().len() + if chunk.invalid().is_empty() { 0 } else { REPLACEMENT.len() })
        });
        self.check_packed_allocation(len, 1)?;
        let result = unsafe {
            self.alloc_uninit_var_rooted(BuiltInDescs::STRING, len, origin, std::slice::from_mut(&mut view.owner))
        };
        let bytes = view.bytes();
        unsafe {
            let output = result.var_data_ptr();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), output, prefix);
            let mut pos = prefix;
            for chunk in bytes[prefix..].utf8_chunks() {
                let valid = chunk.valid().as_bytes();
                std::ptr::copy_nonoverlapping(valid.as_ptr(), output.add(pos), valid.len());
                pos += valid.len();
                if !chunk.invalid().is_empty() {
                    std::ptr::copy_nonoverlapping(REPLACEMENT.as_ptr(), output.add(pos), REPLACEMENT.len());
                    pos += REPLACEMENT.len();
                }
            }
            debug_assert_eq!(pos, len);
        }
        Ok(result)
    }

    fn read_file_packed(&mut self, mut path: HeapRef, text: bool, origin: OriginId) -> Result<HeapRef, RuntimeError> {
        let result = (|| {
            let mut file = std::fs::File::open(self.heap.read_string(path))?;
            // File size is advisory, just as in std::fs::read. Neither an
            // empty hint (procfs/streams) nor a concurrent resize defines EOF.
            // https://doc.rust-lang.org/std/fs/fn.read.html
            let size = match file.metadata() {
                Ok(meta) => meta.len(),
                Err(_) => 0,
            };
            let hint = usize::try_from(size).ok().filter(|&n| n <= MAX_PACKED_PAYLOAD)
                .ok_or_else(packed_file_too_large)?;
            let descriptor = if text { BuiltInDescs::STRING } else { BuiltInDescs::BUF_U8 };
            let result = self.read_sized_file(&mut file, hint, descriptor, origin, &mut path)?;
            if text {
                let bytes = unsafe { std::slice::from_raw_parts(result.var_data_ptr(), result.read_var_len()) };
                std::str::from_utf8(bytes).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            }
            Ok(result)
        })();
        result.map_err(|e: io::Error| {
            let action = if text { "read" } else { "read-bytes" };
            RuntimeError::Io(format!("{action} `{}`: {e}", self.heap.read_string(path)))
        })
    }

    fn read_sized_file(
        &mut self, reader: &mut impl Read, capacity: usize, descriptor: flisp_ir::DescId,
        origin: OriginId, path: &mut HeapRef,
    ) -> io::Result<HeapRef> {
        // Read a stable regular file directly into its final heap allocation.
        // No GC may run while a Rust slice borrows the new object's payload.
        let prefix = if capacity == 0 {
            HeapRef::NULL
        } else {
            self.alloc_var_rooted(descriptor, capacity, origin, std::slice::from_mut(path))
        };
        let mut filled = 0;
        if !prefix.is_null() {
            let dst = unsafe { std::slice::from_raw_parts_mut(prefix.var_data_ptr(), capacity) };
            while filled < capacity {
                let n = read_retry(reader, &mut dst[filled..])?;
                if n == 0 {
                    break;
                }
                filled += n;
            }
        }

        let mut tail = Vec::new();
        if filled == capacity {
            // Probe EOF without growing or copying the regular-file buffer.
            let mut byte = [0];
            if read_retry(reader, &mut byte)? == 0 {
                if !prefix.is_null() {
                    return Ok(prefix);
                }
            } else {
                tail.push(byte[0]);
                reader.read_to_end(&mut tail)?;
            }
        }

        let size = filled.checked_add(tail.len()).filter(|&n| n <= MAX_PACKED_PAYLOAD)
            .ok_or_else(packed_file_too_large)?;
        // Never shorten a managed object's length header: the collector uses
        // it to step to the next object. Copy only on a size-hint miss.
        let mut roots = [*path, prefix];
        let result = unsafe { self.alloc_uninit_var_rooted(descriptor, size, origin, &mut roots) };
        *path = roots[0];
        unsafe {
            if filled != 0 {
                std::ptr::copy_nonoverlapping(roots[1].var_data_ptr(), result.var_data_ptr(), filled);
            }
            if !tail.is_empty() {
                std::ptr::copy_nonoverlapping(tail.as_ptr(), result.var_data_ptr().add(filled), tail.len());
            }
        }
        Ok(result)
    }

    fn alloc_fixed_rooted(
        &mut self,
        desc: flisp_ir::DescId,
        origin: OriginId,
        extra: &mut [HeapRef],
    ) -> HeapRef {
        self.with_roots(extra, |heap, roots| heap.alloc_fixed(desc, origin, roots))
    }

    #[inline(never)]
    fn concat_parts<const N: usize, const VIEWS: bool>(
        &mut self, args: &[u64], tags: u64, mut bounds: &[u64], origin: OriginId,
    ) -> Result<HeapRef, RuntimeError> {
        let mut scalars = [None; N];
        let mut floats = [FloatBuffer::EMPTY; N];
        let mut ranges = [(0usize, 0usize); N];
        let mut sources = [HeapRef::NULL; N];
        let sources = &mut sources[..args.len()];
        let mut len = 0usize;
        for (i, ((&arg, tag), buffer)) in args.iter().zip(tags.to_le_bytes()).zip(&mut floats).enumerate() {
            let tag = u64::from(tag);
            let width = if VIEWS && tag & (STRING_RANGE | TRIM_STRING) != 0 {
                let (start, text) = string_part(&self.heap, &self.const_strings, arg, tag, &mut bounds)?;
                ranges[i] = (start, text.len());
                if tag & POOL_STRING == 0 {
                    sources[i] = HeapRef(arg as usize);
                }
                text.len()
            } else if tag == 0 {
                let source = HeapRef(arg as usize);
                sources[i] = source;
                unsafe { source.read_var_len() }
            } else if tag == POOL_STRING {
                self.const_strings[arg as usize].len()
            } else {
                let scalar = ScalarText::from_tag(arg, tag, buffer);
                scalars[i] = Some(scalar);
                scalar.len()
            };
            len = len.saturating_add(width);
        }
        self.check_packed_allocation(len, 1)?;
        let result = unsafe { self.alloc_uninit_var_rooted(BuiltInDescs::STRING, len, origin, sources) };
        let mut offset = 0;
        for (i, ((&arg, &scalar), &source)) in args.iter().zip(&scalars).zip(sources.iter()).enumerate() {
            let dst = unsafe { result.var_data_ptr().add(offset) };
            if let Some(scalar) = scalar {
                unsafe { scalar.write(dst) };
                offset += scalar.len();
            } else {
                let text = if source.is_null() {
                    &self.const_strings[arg as usize]
                } else {
                    self.heap.read_string(source)
                };
                let (start, len) = if VIEWS && tags & ((STRING_RANGE | TRIM_STRING) << (i * 8)) != 0 {
                    ranges[i]
                } else { (0, text.len()) };
                unsafe { move_bytes(text.as_ptr().add(start), dst, len) };
                offset += len;
            }
        }
        debug_assert_eq!(offset, len);
        Ok(result)
    }

    #[inline(never)]
    fn string_from_scalar(&mut self, value: u64, tag: u64, origin: OriginId) -> HeapRef {
        let mut buffer = FloatBuffer::EMPTY;
        let scalar = ScalarText::from_tag(value, tag, &mut buffer);
        let result = unsafe { self.alloc_uninit_var_rooted(BuiltInDescs::STRING, scalar.len(), origin, &mut []) };
        unsafe { scalar.write(result.var_data_ptr()) };
        result
    }

    #[inline]
    fn alloc_stored_string(&mut self, source: StoredString, origin: OriginId) -> HeapRef {
        let s: &str = match source {
            StoredString::Literal(idx) => &self.const_strings[idx],
            StoredString::Symbol(id) => self.syms.resolve(id),
            StoredString::Argument(idx) => &self.argv[idx],
        };
        let len = s.len();
        let ptr = s.as_ptr();
        let result = unsafe { self.alloc_uninit_var_rooted(BuiltInDescs::STRING, len, origin, &mut []) };
        unsafe { move_bytes(ptr, result.var_data_ptr(), len) };
        result
    }

    fn alloc_string_rooted(&mut self, s: &str, origin: OriginId) -> HeapRef {
        let result = unsafe { self.alloc_uninit_var_rooted(BuiltInDescs::STRING, s.len(), origin, &mut []) };
        unsafe { move_bytes(s.as_ptr(), result.var_data_ptr(), s.len()) };
        result
    }

    /// Invoke a 0-arg native closure (`[+16: code_ptr]`) directly on the CPU!
    #[inline]
    fn call_closure_0(&self, closure: HeapRef) -> u64 {
        if closure.is_null() {
            return 0;
        }
        let code_ptr = unsafe { *(closure.as_ptr().add(16) as *const u64) };
        let f: extern "C" fn(u64) -> u64 = unsafe { std::mem::transmute(code_ptr) };
        f(closure.0 as u64)
    }

    fn task_scope(&self, id: u64) -> Result<&ActiveTaskScope, RuntimeError> {
        self.task_scopes.get(&id).ok_or(RuntimeError::InactiveTaskScope)
    }

    fn enter_task_scope(&mut self) -> u64 {
        let id = self.shared.alloc_handle();
        self.task_scopes.insert(id, ActiveTaskScope::default());
        let extent_id = self.fresh_id();
        self.extents.push(NativeExtent {
            id: extent_id,
            kind: ExtentKind::TaskScope(id),
        });
        id
    }

    fn close_task_scope(&mut self, id: u64, abandoning: bool) -> Result<(), RuntimeError> {
        let ActiveTaskScope { scope, threads } = self
            .task_scopes
            .remove(&id)
            .expect("an active extent owns its task scope");
        if abandoning {
            scope.cancel();
        }
        let _registration = self.cancel_flag.as_ref().map(|c| c.register(scope.clone()));
        for thread in threads {
            if thread.join().is_err() {
                scope.child_failed(&RuntimeError::Internal("native task panicked".into()));
            }
        }
        if let Some(err) = scope.state.lock().unwrap().failure.take() {
            return Err(err);
        }
        self.cancel_flag.as_ref().map_or(Ok(()), |c| c.check())
    }

    fn exit_extent(&mut self, ext: NativeExtent) {
        match ext.kind {
            ExtentKind::Wind { exit, .. } => {
                self.call_closure_0(exit);
            }
            ExtentKind::Scratch(mark) => self.heap.scratch.exit_scope(mark),
            ExtentKind::TaskScope(id) => {
                // An existing exception or control transfer takes precedence over child errors.
                let _ = self.close_task_scope(id, true);
            }
        }
    }

    /// Unwind to the nearest compatible handler. Common Lisp's HANDLER-CASE
    /// only enters a clause that accepts the condition's type; a miss must
    /// not turn the condition into a cast error or run that clause's effects.
    /// https://www.lispworks.com/documentation/HyperSpec/Body/m_hand_1.htm
    fn prepare_unwind_plan(&mut self, err: RuntimeError, boxed_err: u64) -> *const RestorePlan {
        // Keep `boxed_err` and `handler_closure` rooted across exit hooks (which may trigger stress_gc!)
        let base_tmp = self.temp_roots.len();
        let boxed = HeapRef(boxed_err as usize);
        self.temp_roots.push(boxed);
        let actual = if boxed.is_null() { 0 } else { unsafe { *boxed.payload_ptr().cast::<u64>() } };

        // Locate the nearest compatible handler WITHOUT popping it yet, so if an exit hook
        // raises during unwinding, the target/top-level handler remains installed (preventing
        // panics across `extern "C"`).
        let target_idx = (0..self.handlers.len())
            .rev()
            .find(|&idx| {
                let tag = self.handlers[idx].expected_tag;
                tag == 0 || native_cast_matches(actual, tag)
            })
            .expect("native raise without top-level handler");
        // Discard skipped incompatible handlers above `target_idx`, keeping `target_idx` alive.
        self.handlers.truncate(target_idx + 1);
        let handler_extent_depth = self.handlers[target_idx].extent_depth;
        let handler_closure = self.handlers[target_idx].handler_closure;
        self.temp_roots.push(handler_closure);

        // Move `err` out of this Rust stack frame BEFORE calling `exit_extent` so zero live
        // `Drop` values sit on the stack if an exit hook longjmps!
        if target_idx == 0 {
            self.pending_error = Some(err);
        } else {
            drop(err);
        }

        // Close abandoned extents from innermost to outermost.
        while self.extents.len() > handler_extent_depth {
            let ext = self.extents.pop().unwrap();
            self.exit_extent(ext);
        }
        // Now pop the matched handler frame safely.
        let mut handler = self.handlers.pop().expect("matched handler preserved across exit hooks");
        // Expire abandoned continuation delimiters and reclaim their captured stacks immediately.
        while self.delimiters.len() > handler.delim_depth {
            let d = self.delimiters.pop().unwrap();
            self.live_delimiters.remove(&d.id);
            self.reclaim_continuations_for_delimiter(d.id);
        }
        // Restore shadow GC root chain to handler frame.
        self.shadow_top = handler.shadow_top;

        // Re-read possibly GC-relocated handler_closure & boxed_err!
        let fresh_handler_cl = self.temp_roots[base_tmp + 1];
        let fresh_boxed_err = self.temp_roots[base_tmp];
        self.temp_roots.truncate(handler.temp_roots_depth.min(base_tmp));
        if !fresh_handler_cl.is_null() {
            handler.saved_regs.set_handler_closure_reg(fresh_handler_cl.0 as u64);
        }

        *self.restore_plan = RestorePlan {
            dst_rsp: 0,
            src_ptr: 0,
            copy_len: 0,
            return_val: if handler.expected_tag == 0 {
                fresh_boxed_err.0 as u64
            } else {
                unsafe { *fresh_boxed_err.payload_ptr().add(8).cast::<u64>() }
            },
            regs: handler.saved_regs,
        };
        &*self.restore_plan as *const RestorePlan
    }

    fn reclaim_continuations_for_delimiter(&mut self, delim_id: u64) {
        for (idx, slot) in self.continuations.iter_mut().enumerate() {
            if slot.as_ref().is_some_and(|c| c.delim_id == delim_id) {
                *slot = None;
                self.free_continuations.push(idx);
            }
        }
    }

    pub(super) fn prepare_error_plan(&mut self, err: RuntimeError) -> *const RestorePlan {
        let msg = err.to_string();
        let sref = self.alloc_string_rooted(&msg, OriginId::DUMMY);
        let boxed = self.box_value(17 /* String */, sref.0 as u64, OriginId::DUMMY);
        self.prepare_unwind_plan(err, boxed)
    }

    /// Execute a previously built `*const RestorePlan` with zero live Rust `Drop` values on the stack.
    #[inline(never)]
    pub(super) fn exec_restore_plan(&self, plan: *const RestorePlan) -> ! {
        let exec_fn: extern "C" fn(*const RestorePlan) -> ! =
            unsafe { std::mem::transmute(self.exec_restore_addr) };
        exec_fn(plan)
    }

    fn box_value(&mut self, type_tag: u64, payload: u64, origin: OriginId) -> u64 {
        let is_ref = native_tag_is_gc_heap_ref(type_tag);
        let mut extra = if is_ref {
            [HeapRef(payload as usize)]
        } else {
            [HeapRef::NULL]
        };
        let obj = self.alloc_fixed_rooted(BuiltInDescs::NATIVE_ANY_BOX, origin, &mut extra);
        let updated_payload = if is_ref { extra[0].0 as u64 } else { payload };
        unsafe {
            let p = obj.payload_ptr() as *mut u64;
            *p = type_tag;
            *p.add(1) = updated_payload;
        }
        if is_ref {
            self.heap.write_barrier(obj, extra[0]);
        }
        obj.0 as u64
    }

    /// True recursive structural equality (`equal?`) across strings, BigInts, records, sum variants,
    /// buffers, slices, frozen buffers, `Any` boxes, datums, floats, and scalars — with cycle detection!
    fn deep_equal(&self, type_tag: u64, a: u64, b: u64) -> bool {
        let mut seen = HashSet::new();
        self.deep_equal_inner(type_tag, a, b, &mut seen)
    }

    #[inline]
    fn string_equal(&self, a: u64, b: u64) -> bool {
        a == b || (a != 0 && b != 0
            && self.heap.read_string(HeapRef(a as usize)) == self.heap.read_string(HeapRef(b as usize)))
    }

    fn deep_equal_inner(
        &self,
        type_tag: u64,
        a: u64,
        b: u64,
        seen: &mut HashSet<(usize, usize)>,
    ) -> bool {
        if native_tag_is_exact(type_tag) {
            let tags = self.shared.type_tags.lock().unwrap();
            if let Some(ty) = tags.resolve(type_tag) {
                if let Type::Slice(elem) | Type::ReadSlice(elem) | Type::Buffer(elem)
                    | Type::Array { elem, .. } | Type::FrozenBuffer(elem) = ty
                {
                    let family = flisp_ir::native_type_tag(ty);
                    let elem = elem.as_ref().clone();
                    drop(tags);
                    return self.deep_equal_sequence(family, &elem, a, b, seen);
                }
                let ty = ty.clone();
                drop(tags);
                return self.deep_equal_typed_inner(&ty, a, b, seen);
            }
        }
        match type_tag {
            // IEEE-754 f64 / f32 equality (-0.0 == +0.0, NaN != NaN)
            14 => f32::from_bits(a as u32) == f32::from_bits(b as u32),
            15 => f64::from_bits(a) == f64::from_bits(b),
            // Exact BigInt
            16 => {
                if a == b {
                    return true;
                }
                match (self.get_bigint(a), self.get_bigint(b)) {
                    (Some(x), Some(y)) => x == y,
                    _ => false,
                }
            }
            // String
            17 => self.string_equal(a, b),
            // Datum
            19 => {
                if a == b {
                    return true;
                }
                match (self.get_datum(a), self.get_datum(b)) {
                    (Some(x), Some(y)) => x == y,
                    _ => false,
                }
            }
            // FrozenBuffer (fallback when exact type tag unavailable)
            27 => {
                if a == b {
                    return true;
                }
                if a == 0 || b == 0 {
                    return false;
                }
                let (Some(left), Some(right)) = (self.frozen_bufs.get(&a), self.frozen_bufs.get(&b)) else {
                    return false;
                };
                if left.len != right.len || left.tag != right.tag {
                    return false;
                }
                match left.backing {
                    FrozenBacking::Shared(_) => {
                        match left.tag {
                            15 => unsafe { float_equal::<f64, 4>(left.data_ptr, right.data_ptr, left.len) },
                            14 => unsafe { float_equal::<f32, 8>(left.data_ptr, right.data_ptr, left.len) },
                            _ => left.bytes() == right.bytes(),
                        }
                    }
                    FrozenBacking::Local(_) => left.local_words().iter().zip(right.local_words()).all(|(&l, &r)| {
                        self.deep_equal_inner(left.tag, l, r, seen)
                    }),
                }
            }
            // Slice / ReadSlice (fallback when exact type tag unavailable)
            28 | 29 => {
                if a == b {
                    return true;
                }
                if a == 0 || b == 0 {
                    return false;
                }
                if !seen.insert((a as usize, b as usize)) {
                    return true;
                }
                let sa = unsafe { &*(a as *const NativeSliceObj) };
                let sb = unsafe { &*(b as *const NativeSliceObj) };
                let stride = sa.stride.max(1);
                if sa.len != sb.len || stride != sb.stride.max(1) {
                    return false;
                }
                if !sa.owner.is_null() && !sb.owner.is_null() {
                    let da = header_desc_id(unsafe { sa.owner.read_header() });
                    let db = header_desc_id(unsafe { sb.owner.read_header() });
                    if da == BuiltInDescs::BUF_F64 && db == BuiltInDescs::BUF_F64 {
                        return unsafe { float_equal::<f64, 4>(sa.data_ptr, sb.data_ptr, sa.len) };
                    }
                    if da == BuiltInDescs::BUF_REF && db == BuiltInDescs::BUF_REF {
                        let pa = sa.data_ptr as *const HeapRef;
                        let pb = sb.data_ptr as *const HeapRef;
                        return (0..sa.len).all(|i| {
                            self.deep_equal_heap_inner(unsafe { *pa.add(i) }, unsafe { *pb.add(i) }, seen)
                        });
                    }
                }
                unsafe {
                    std::slice::from_raw_parts(sa.data_ptr, sa.len * stride)
                        == std::slice::from_raw_parts(sb.data_ptr, sb.len * stride)
                }
            }
            // Any box
            30 => {
                if a == 0 || b == 0 {
                    return a == b;
                }
                if !seen.insert((a as usize, b as usize)) {
                    return true;
                }
                let ha = HeapRef(a as usize);
                let hb = HeapRef(b as usize);
                let (ta, pa) = unsafe {
                    let p = ha.payload_ptr() as *const u64;
                    (*p, *p.add(1))
                };
                let (tb, pb) = unsafe {
                    let p = hb.payload_ptr() as *const u64;
                    (*p, *p.add(1))
                };
                ta == tb && self.deep_equal_inner(ta, pa, pb, seen)
            }
            // Non-generic Named (Record / Sum): resolve TypeId directly for exact typed equality!
            t if t >= 0x1_0000_0000 => {
                let ty = flisp_ir::Type::Named {
                    def: flisp_ir::TypeId((t & 0xFFFF_FFFF) as u32),
                    args: Vec::new(),
                };
                self.deep_equal_typed_inner(&ty, a, b, seen)
            }
            // Packed collection fallback when exact type tag unavailable.
            26 | 34 => {
                if a == b {
                    return true;
                }
                if a == 0 || b == 0 {
                    return false;
                }
                self.deep_equal_heap_inner(HeapRef(a as usize), HeapRef(b as usize), seen)
            }
            // All scalars, handles, closures, cells
            _ => a == b,
        }
    }

    fn subst_type_params(ty: &flisp_ir::Type, args: &[flisp_ir::Type]) -> flisp_ir::Type {
        if args.is_empty() {
            return ty.clone();
        }
        match ty {
            flisp_ir::Type::GenericParam(i) => args.get(*i as usize).cloned().unwrap_or_else(|| ty.clone()),
            flisp_ir::Type::Buffer(e) => flisp_ir::Type::Buffer(Box::new(Self::subst_type_params(e, args))),
            flisp_ir::Type::FrozenBuffer(e) => flisp_ir::Type::FrozenBuffer(Box::new(Self::subst_type_params(e, args))),
            flisp_ir::Type::Slice(e) => flisp_ir::Type::Slice(Box::new(Self::subst_type_params(e, args))),
            flisp_ir::Type::ReadSlice(e) => flisp_ir::Type::ReadSlice(Box::new(Self::subst_type_params(e, args))),
            flisp_ir::Type::Array { elem, len } => flisp_ir::Type::Array {
                elem: Box::new(Self::subst_type_params(elem, args)),
                len: *len,
            },
            flisp_ir::Type::Cell(e) => flisp_ir::Type::Cell(Box::new(Self::subst_type_params(e, args))),
            flisp_ir::Type::Named { def, args: nargs } => flisp_ir::Type::Named {
                def: *def,
                args: nargs.iter().map(|a| Self::subst_type_params(a, args)).collect(),
            },
            _ => ty.clone(),
        }
    }

    fn sequence_pair(&self, family: u64, a: u64, b: u64) -> Option<(*const u8, *const u8, usize)> {
        let (pa, pb, len, other_len) = match family {
            28 | 29 => {
                let left = unsafe { &*(a as *const NativeSliceObj) };
                let right = unsafe { &*(b as *const NativeSliceObj) };
                (left.data_ptr.cast_const(), right.data_ptr.cast_const(), left.len, right.len)
            }
            26 | 34 => {
                let left = HeapRef(a as usize);
                let right = HeapRef(b as usize);
                let lengths = unsafe { (left.read_var_len(), right.read_var_len()) };
                (left.var_data_ptr().cast_const(), right.var_data_ptr().cast_const(), lengths.0, lengths.1)
            }
            27 => {
                let (left, right) = (self.frozen_bufs.get(&a)?, self.frozen_bufs.get(&b)?);
                if matches!(left.backing, FrozenBacking::Shared(_)) != matches!(right.backing, FrozenBacking::Shared(_)) {
                    return None;
                }
                (left.data_ptr, right.data_ptr, left.len, right.len)
            }
            _ => unreachable!("invalid packed sequence type"),
        };
        (len == other_len).then_some((pa, pb, len))
    }

    #[inline]
    fn packed_equal(&self, layout: PackedEquality, a: u64, b: u64) -> bool {
        if a == 0 || b == 0 { return a == b; }
        if a == b && !layout.float { return true; }
        let Some((pa, pb, len)) = self.sequence_pair(layout.family, a, b) else { return false };
        Self::packed_data_equal(layout, pa, pb, len)
    }

    #[inline]
    fn packed_data_equal(layout: PackedEquality, pa: *const u8, pb: *const u8, len: usize) -> bool {
        if len == 0 { return true; }
        unsafe {
            if layout.float {
                if layout.stride == 4 {
                    float_equal::<f32, 8>(pa, pb, len)
                } else {
                    float_equal::<f64, 4>(pa, pb, len)
                }
            } else {
                let bytes = len * layout.stride;
                std::slice::from_raw_parts(pa, bytes) == std::slice::from_raw_parts(pb, bytes)
            }
        }
    }

    fn deep_equal_sequence(
        &self,
        family: u64,
        elem: &Type,
        a: u64,
        b: u64,
        seen: &mut HashSet<(usize, usize)>,
    ) -> bool {
        if let Some(layout) = PackedEquality::new(family, elem) {
            return self.packed_equal(layout, a, b);
        }
        if a == 0 || b == 0 { return a == b; }
        if !seen.insert((a as usize, b as usize)) { return true; }
        let Some((pa, pb, len)) = self.sequence_pair(family, a, b) else { return false };
        let wa = pa.cast::<u64>();
        let wb = pb.cast::<u64>();
        (0..len).all(|i| {
            let (va, vb) = unsafe { (wa.add(i).read_unaligned(), wb.add(i).read_unaligned()) };
            self.deep_equal_typed_inner(elem, va, vb, seen)
        })
    }

    fn deep_equal_typed_inner(
        &self,
        ty: &flisp_ir::Type,
        a: u64,
        b: u64,
        seen: &mut HashSet<(usize, usize)>,
    ) -> bool {
        match ty {
            flisp_ir::Type::Float(flisp_ir::FloatWidth::F32) => {
                f32::from_bits(a as u32) == f32::from_bits(b as u32)
            }
            flisp_ir::Type::Float(flisp_ir::FloatWidth::F64) => {
                f64::from_bits(a) == f64::from_bits(b)
            }
            flisp_ir::Type::BigInt => self.deep_equal_inner(16, a, b, seen),
            flisp_ir::Type::String => self.deep_equal_inner(17, a, b, seen),
            flisp_ir::Type::Datum => self.deep_equal_inner(19, a, b, seen),
            flisp_ir::Type::Any => self.deep_equal_inner(30, a, b, seen),
            Type::Slice(elem) | Type::ReadSlice(elem) | Type::Buffer(elem)
            | Type::Array { elem, .. } | Type::FrozenBuffer(elem) => {
                self.deep_equal_sequence(flisp_ir::native_type_tag(ty), elem, a, b, seen)
            }
            flisp_ir::Type::Named { def: def_id, args } => {
                if a == 0 || b == 0 {
                    return a == b;
                }
                let ha = HeapRef(a as usize);
                let hb = HeapRef(b as usize);
                if let Some(def) = self.eval_type_defs.iter().find(|d| d.id == *def_id) {
                    if !seen.insert((ha.0, hb.0)) {
                        return true;
                    }
                    match def.kind.effective() {
                        flisp_ir::TypeDefKind::Opaque { .. } => return a == b,
                        flisp_ir::TypeDefKind::Record(rec) => {
                            let (fa, _) = unsafe { self.heap.native_fields(ha) };
                            let (fb, _) = unsafe { self.heap.native_fields(hb) };
                            if fa.len() != rec.fields.len() || fb.len() != rec.fields.len() {
                                return false;
                            }
                            return rec.fields.iter().enumerate().all(|(i, f)| {
                                let fty = Self::subst_type_params(&f.ty, args);
                                self.deep_equal_typed_inner(&fty, fa[i], fb[i], seen)
                            });
                        }
                        flisp_ir::TypeDefKind::Sum(sum) => {
                            let ta = unsafe { ha.payload_ptr().cast::<u64>().read() };
                            let tb = unsafe { hb.payload_ptr().cast::<u64>().read() };
                            if ta != tb {
                                return false;
                            }
                            let Some(variant) = sum.variants.iter().find(|v| u64::from(v.tag) == ta) else {
                                return false;
                            };
                            let (fa, _) = unsafe { self.heap.native_fields(ha) };
                            let (fb, _) = unsafe { self.heap.native_fields(hb) };
                            if fa.len() != variant.fields.len() || fb.len() != variant.fields.len() {
                                return false;
                            }
                            return variant.fields.iter().enumerate().all(|(i, fty)| {
                                let inst = Self::subst_type_params(fty, args);
                                self.deep_equal_typed_inner(&inst, fa[i], fb[i], seen)
                            });
                        }
                    }
                }
                self.deep_equal_heap_inner(ha, hb, seen)
            }
            _ => a == b,
        }
    }

    fn deep_equal_heap_inner(
        &self,
        ha: HeapRef,
        hb: HeapRef,
        seen: &mut HashSet<(usize, usize)>,
    ) -> bool {
        if ha == hb {
            return true;
        }
        if ha.is_null() || hb.is_null() {
            return false;
        }
        let da = header_desc_id(unsafe { ha.read_header() });
        let db = header_desc_id(unsafe { hb.read_header() });
        if da != db {
            return false;
        }
        if da == BuiltInDescs::STRING {
            return self.heap.read_string(ha) == self.heap.read_string(hb);
        }
        if !seen.insert((ha.0, hb.0)) {
            return true;
        }
        if da == BuiltInDescs::NATIVE_ANY_BOX {
            let (ta, pa, tb, pb) = unsafe {
                let qa = ha.payload_ptr() as *const u64;
                let qb = hb.payload_ptr() as *const u64;
                (*qa, *qa.add(1), *qb, *qb.add(1))
            };
            if ta != tb {
                return false;
            }
            if native_tag_is_gc_heap_ref(ta) {
                return self.deep_equal_heap_inner(HeapRef(pa as usize), HeapRef(pb as usize), seen);
            }
            return self.deep_equal_inner(ta, pa, pb, seen);
        }
        if matches!(da, BuiltInDescs::NATIVE_RECORD | BuiltInDescs::NATIVE_SUM) {
            if da == BuiltInDescs::NATIVE_SUM
                && unsafe { ha.payload_ptr().cast::<u64>().read() != hb.payload_ptr().cast::<u64>().read() }
            {
                return false;
            }
            let (fields_a, bitmap_a) = unsafe { self.heap.native_fields(ha) };
            let (fields_b, bitmap_b) = unsafe { self.heap.native_fields(hb) };
            if fields_a.len() != fields_b.len() || *bitmap_a != *bitmap_b {
                return false;
            }
            let mut start = 0;
            for index in native_pointer_indices(&bitmap_a) {
                if fields_a[start..index] != fields_b[start..index]
                    || !self.deep_equal_heap_inner(
                        HeapRef(fields_a[index] as usize),
                        HeapRef(fields_b[index] as usize),
                        seen,
                    )
                {
                    return false;
                }
                start = index + 1;
            }
            return fields_a[start..] == fields_b[start..];
        }
        if da == BuiltInDescs::BUF_F64 {
            let len = unsafe { ha.read_var_len() };
            if len != unsafe { hb.read_var_len() } {
                return false;
            }
            return unsafe { float_equal::<f64, 4>(ha.var_data_ptr(), hb.var_data_ptr(), len) };
        }
        if da != BuiltInDescs::BUF_REF && let Some(stride) = BuiltInDescs::packed_stride(da) {
            let len = unsafe { ha.read_var_len() };
            let nbytes = len * stride;
            return unsafe {
                len == hb.read_var_len()
                    && std::slice::from_raw_parts(ha.var_data_ptr(), nbytes)
                        == std::slice::from_raw_parts(hb.var_data_ptr(), nbytes)
            };
        }
        if da == BuiltInDescs::BUF_REF {
            let la = unsafe { ha.read_var_len() };
            let lb = unsafe { hb.read_var_len() };
            if la != lb {
                return false;
            }
            let pa = ha.var_data_ptr() as *const HeapRef;
            let pb = hb.var_data_ptr() as *const HeapRef;
            for i in 0..la {
                if !self.deep_equal_heap_inner(unsafe { *pa.add(i) }, unsafe { *pb.add(i) }, seen) {
                    return false;
                }
            }
            return true;
        }
        ha == hb
    }

    /// Serialize any sendable value for cross-thread channel transfer or isolate task spawning,
    /// preserving internal DAG sharing across immutable heap objects.
    fn serialize_sendable(&self, raw: u64, type_tag: u64) -> Result<SendableVal, RuntimeError> {
        if type_tag == 17 {
            return Ok(SendableVal::String(self.heap.read_string(HeapRef(raw as usize)).to_owned()));
        }
        let mut nodes = Vec::new();
        let mut seen = HashMap::new();
        let mut visiting = HashSet::new();
        let val = self.serialize_sendable_graph(raw, type_tag, &mut nodes, &mut seen, &mut visiting)?;
        if nodes.is_empty() {
            Ok(val)
        } else if let SendableVal::NodeRef(root) = val {
            Ok(SendableVal::Graph { nodes, root })
        } else {
            let root = nodes.len();
            nodes.push(val);
            Ok(SendableVal::Graph { nodes, root })
        }
    }

    fn serialize_sendable_graph(
        &self,
        raw: u64,
        type_tag: u64,
        nodes: &mut Vec<SendableVal>,
        seen: &mut HashMap<usize, usize>,
        visiting: &mut HashSet<usize>,
    ) -> Result<SendableVal, RuntimeError> {
        match type_tag {
            16 => {
                let b = self
                    .get_bigint(raw)
                    .cloned()
                    .unwrap_or_else(BigInt::zero);
                Ok(SendableVal::BigInt(b))
            }
            18 => Ok(SendableVal::Symbol(self.syms.resolve(SymbolId(raw as u32)).to_owned())),
            19 => {
                let d = self
                    .get_datum(raw)
                    .cloned()
                    .unwrap_or(Datum::Nil);
                Ok(SendableVal::Datum(SendableDatum::from_datum(&d, &self.syms)))
            }
            27 if raw != 0 => {
                let frozen = self.frozen_bufs.get(&raw).ok_or_else(|| RuntimeError::TypeMismatch {
                    expected: "FrozenBuffer".into(),
                    found: "invalid handle".into(),
                })?;
                self.serialize_frozen(frozen)
            }
            37 | 38 => Ok(SendableVal::Scalar { tag: type_tag, raw }),
            20..=26 | 28 | 29 | 31 | 33 | 34 | 35 | 36 | 39 => Err(RuntimeError::NonSendable(
                native_type_tag_name(type_tag).into(),
            )),
            17 | 30 => self.serialize_heap_obj_graph(HeapRef(raw as usize), false, nodes, seen, visiting),
            t if native_tag_is_exact(t) => {
                let resolved = self.shared.type_tags.lock().unwrap().resolve(t).cloned();
                match resolved {
                    Some(Type::FrozenBuffer(_)) if raw != 0 => {
                        let frozen = self.frozen_bufs.get(&raw).ok_or_else(|| RuntimeError::TypeMismatch {
                            expected: "FrozenBuffer".into(),
                            found: "invalid handle".into(),
                        })?;
                        self.serialize_frozen(frozen)
                    }
                    Some(Type::Channel(_)) => Ok(SendableVal::Scalar { tag: t, raw }),
                    Some(Type::Named { def, args }) => self.serialize_named_heap_obj_graph(
                        HeapRef(raw as usize),
                        def,
                        &args,
                        nodes,
                        seen,
                        visiting,
                    ),
                    _ => Err(RuntimeError::NonSendable(self.type_tag_name(t).into_owned())),
                }
            }
            t if t >= 0x1_0000_0000 => self.serialize_named_heap_obj_graph(
                HeapRef(raw as usize),
                flisp_ir::TypeId((t & 0xFFFF_FFFF) as u32),
                &[],
                nodes,
                seen,
                visiting,
            ),
            _ => {
                // Untyped closure capture or fallback record field: check off-heap handle domains
                // and frozen handles so BigInt/Datum copy cleanly and Syntax/Env/Operative are rejected.
                if type_tag == 0 {
                    if let Some(frozen) = self.frozen_bufs.get(&raw) {
                        return self.serialize_frozen(frozen);
                    }
                    match raw & HANDLE_DOMAIN_MASK {
                        BIGINT_DOMAIN => {
                            if let Some(b) = self.get_bigint(raw) {
                                return Ok(SendableVal::BigInt(b.clone()));
                            }
                        }
                        DATUM_DOMAIN => {
                            if let Some(d) = self.get_datum(raw) {
                                return Ok(SendableVal::Datum(SendableDatum::from_datum(d, &self.syms)));
                            }
                        }
                        SYNTAX_DOMAIN => return Err(RuntimeError::NonSendable("Syntax".into())),
                        ENV_DOMAIN => return Err(RuntimeError::NonSendable("Environment".into())),
                        OP_DOMAIN => return Err(RuntimeError::NonSendable("Operative".into())),
                        _ => {}
                    }
                }
                Ok(SendableVal::Scalar { tag: type_tag, raw })
            }
        }
    }

    fn serialize_named_heap_obj_graph(
        &self,
        hr: HeapRef,
        def_id: flisp_ir::TypeId,
        type_args: &[Type],
        nodes: &mut Vec<SendableVal>,
        seen: &mut HashMap<usize, usize>,
        visiting: &mut HashSet<usize>,
    ) -> Result<SendableVal, RuntimeError> {
        if hr.is_null() {
            return Ok(SendableVal::Scalar { tag: 1, raw: 0 });
        }
        if let Some(&idx) = seen.get(&hr.0) {
            return Ok(SendableVal::NodeRef(idx));
        }
        if !visiting.insert(hr.0) {
            return Err(RuntimeError::NonSendable("cyclic object graph".into()));
        }
        let res = self.serialize_named_heap_obj_graph_inner(hr, def_id, type_args, nodes, seen, visiting);
        visiting.remove(&hr.0);
        res
    }

    fn serialize_named_heap_obj_graph_inner(
        &self,
        hr: HeapRef,
        def_id: flisp_ir::TypeId,
        type_args: &[Type],
        nodes: &mut Vec<SendableVal>,
        seen: &mut HashMap<usize, usize>,
        visiting: &mut HashSet<usize>,
    ) -> Result<SendableVal, RuntimeError> {
        let Some(td) = self.eval_type_defs.iter().find(|d| d.id == def_id) else {
            visiting.remove(&hr.0);
            return self.serialize_heap_obj_graph(hr, false, nodes, seen, visiting);
        };
        let desc = header_desc_id(unsafe { hr.read_header() });
        match (desc, td.kind.effective()) {
            (BuiltInDescs::NATIVE_RECORD, flisp_ir::TypeDefKind::Record(rec)) => {
                let (fields, bitmap) = unsafe { self.heap.native_fields(hr) };
                if fields.len() != rec.fields.len() {
                    visiting.remove(&hr.0);
                    return self.serialize_heap_obj_graph(hr, false, nodes, seen, visiting);
                }
                let mut sfields = Vec::with_capacity(fields.len());
                for (&word, fdef) in fields.iter().zip(rec.fields.iter()) {
                    let fty = Self::subst_type_params(&fdef.ty, type_args);
                    let ftag = self.shared.type_tags.lock().unwrap().tag(&fty);
                    sfields.push(self.serialize_sendable_graph(word, ftag, nodes, seen, visiting)?);
                }
                let idx = nodes.len();
                nodes.push(SendableVal::Record {
                    fields: sfields,
                    bitmap: bitmap.to_vec(),
                });
                seen.insert(hr.0, idx);
                Ok(SendableVal::NodeRef(idx))
            }
            (BuiltInDescs::NATIVE_SUM, flisp_ir::TypeDefKind::Sum(sum)) => {
                let tag = unsafe { hr.payload_ptr().cast::<u64>().read() };
                let (fields, bitmap) = unsafe { self.heap.native_fields(hr) };
                let Some(variant) = sum.variants.iter().find(|v| v.tag as u64 == tag) else {
                    visiting.remove(&hr.0);
                    return self.serialize_heap_obj_graph(hr, false, nodes, seen, visiting);
                };
                if fields.len() != variant.fields.len() {
                    visiting.remove(&hr.0);
                    return self.serialize_heap_obj_graph(hr, false, nodes, seen, visiting);
                }
                let mut sfields = Vec::with_capacity(fields.len());
                for (&word, fty_raw) in fields.iter().zip(variant.fields.iter()) {
                    let fty = Self::subst_type_params(fty_raw, type_args);
                    let ftag = self.shared.type_tags.lock().unwrap().tag(&fty);
                    sfields.push(self.serialize_sendable_graph(word, ftag, nodes, seen, visiting)?);
                }
                let idx = nodes.len();
                nodes.push(SendableVal::Sum {
                    tag,
                    fields: sfields,
                    bitmap: bitmap.to_vec(),
                });
                seen.insert(hr.0, idx);
                Ok(SendableVal::NodeRef(idx))
            }
            _ => {
                visiting.remove(&hr.0);
                self.serialize_heap_obj_graph(hr, false, nodes, seen, visiting)
            }
        }
    }

    fn serialize_frozen(&self, frozen: &NativeFrozenObj) -> Result<SendableVal, RuntimeError> {
        let owner = match &frozen.backing {
            FrozenBacking::Local(owner) => *owner,
            FrozenBacking::Shared(shared) => {
                return Ok(SendableVal::FrozenBuffer { shared: shared.clone(), tag: frozen.tag });
            }
        };
        let references = header_desc_id(unsafe { owner.read_header() }) == BuiltInDescs::BUF_REF;
        let mut seen = HashMap::new();
        let mut values = Vec::new();
        let mut slots = Vec::with_capacity(frozen.len);
        for &item in frozen.local_words() {
            let slot = match seen.entry(item) {
                std::collections::hash_map::Entry::Occupied(existing) => *existing.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let index = values.len();
                    let value = if references && item == 0 {
                        SendableVal::Scalar { tag: frozen.tag, raw: 0 }
                    } else {
                        self.serialize_sendable(item, frozen.tag)?
                    };
                    values.push(value);
                    *entry.insert(index)
                }
            };
            slots.push(slot);
        }
        Ok(SendableVal::FrozenValues { slots, values, tag: frozen.tag, references })
    }

    fn store_frozen(&mut self, backing: FrozenBacking, len: usize, stride: usize, tag: u64) -> u64 {
        let is_local = matches!(backing, FrozenBacking::Local(_));
        let data_ptr = match &backing {
            FrozenBacking::Shared(shared) => shared.bytes.as_ptr(),
            FrozenBacking::Local(owner) => owner.var_data_ptr(),
        };
        let object = Box::new(NativeFrozenObj { header: 0, len, data_ptr, stride, tag, backing });
        let address = (&*object as *const NativeFrozenObj) as u64;
        self.frozen_bufs.insert(address, object);
        if is_local {
            self.local_frozen_addrs.push(address);
        }
        address
    }

    fn serialize_heap_obj(&self, hr: HeapRef, allow_closure: bool) -> Result<SendableVal, RuntimeError> {
        let mut nodes = Vec::new();
        let mut seen = HashMap::new();
        let mut visiting = HashSet::new();
        let val = self.serialize_heap_obj_graph(hr, allow_closure, &mut nodes, &mut seen, &mut visiting)?;
        if nodes.is_empty() {
            Ok(val)
        } else if let SendableVal::NodeRef(root) = val {
            Ok(SendableVal::Graph { nodes, root })
        } else {
            let root = nodes.len();
            nodes.push(val);
            Ok(SendableVal::Graph { nodes, root })
        }
    }

    fn serialize_heap_obj_graph(
        &self,
        hr: HeapRef,
        allow_closure: bool,
        nodes: &mut Vec<SendableVal>,
        seen: &mut HashMap<usize, usize>,
        visiting: &mut HashSet<usize>,
    ) -> Result<SendableVal, RuntimeError> {
        if hr.is_null() {
            return Ok(SendableVal::Scalar { tag: 1, raw: 0 });
        }
        if let Some(&idx) = seen.get(&hr.0) {
            return Ok(SendableVal::NodeRef(idx));
        }
        if !visiting.insert(hr.0) {
            return Err(RuntimeError::NonSendable("cyclic object graph".into()));
        }
        let res = self.serialize_heap_obj_graph_inner(hr, allow_closure, nodes, seen, visiting);
        visiting.remove(&hr.0);
        res
    }

    fn serialize_heap_obj_graph_inner(
        &self,
        hr: HeapRef,
        allow_closure: bool,
        nodes: &mut Vec<SendableVal>,
        seen: &mut HashMap<usize, usize>,
        visiting: &mut HashSet<usize>,
    ) -> Result<SendableVal, RuntimeError> {
        let desc = header_desc_id(unsafe { hr.read_header() });
        if desc == BuiltInDescs::STRING {
            let idx = nodes.len();
            nodes.push(SendableVal::String(self.heap.read_string(hr).to_owned()));
            seen.insert(hr.0, idx);
            return Ok(SendableVal::NodeRef(idx));
        }
        if desc == BuiltInDescs::NATIVE_ANY_BOX {
            let (tag, payload) = unsafe {
                let p = hr.payload_ptr() as *const u64;
                (*p, *p.add(1))
            };
            let inner = self.serialize_sendable_graph(payload, tag, nodes, seen, visiting)?;
            let idx = nodes.len();
            nodes.push(SendableVal::AnyBox {
                type_tag: tag,
                inner: StdBox::new(inner),
            });
            seen.insert(hr.0, idx);
            return Ok(SendableVal::NodeRef(idx));
        }
        if matches!(desc, BuiltInDescs::NATIVE_RECORD | BuiltInDescs::NATIVE_SUM) {
            let (words, mask) = unsafe { self.heap.native_fields(hr) };
            let fields = self.serialize_native_fields_graph(words, &mask, false, nodes, seen, visiting)?;
            let bitmap = mask.to_vec();
            let idx = nodes.len();
            nodes.push(if desc == BuiltInDescs::NATIVE_SUM {
                let tag = unsafe { hr.payload_ptr().cast::<u64>().read() };
                SendableVal::Sum { tag, fields, bitmap }
            } else {
                SendableVal::Record { fields, bitmap }
            });
            seen.insert(hr.0, idx);
            return Ok(SendableVal::NodeRef(idx));
        }
        if allow_closure && desc == BuiltInDescs::NATIVE_CLOSURE {
            let data = unsafe { std::slice::from_raw_parts(hr.var_data_ptr().cast::<u64>(), hr.read_var_len()) };
            let code_ptr = data[0] as usize;
            let (captures, bitmap) = data[1..].split_at(native_field_words(data.len() - 1));
            let scaptures = self.serialize_native_fields_graph(captures, bitmap, true, nodes, seen, visiting)?;
            let idx = nodes.len();
            nodes.push(SendableVal::Closure {
                code_ptr,
                captures: scaptures,
                bitmap: bitmap.to_vec(),
            });
            seen.insert(hr.0, idx);
            return Ok(SendableVal::NodeRef(idx));
        }
        if desc == BuiltInDescs::NATIVE_SLICE {
            return Err(RuntimeError::NonSendable("Slice".into()));
        }
        Err(RuntimeError::NonSendable(format!(
            "heap object desc={}",
            desc.0
        )))
    }

    fn serialize_native_fields_graph(
        &self,
        fields: &[u64],
        bitmap: &[u64],
        allow_closure: bool,
        nodes: &mut Vec<SendableVal>,
        seen: &mut HashMap<usize, usize>,
        visiting: &mut HashSet<usize>,
    ) -> Result<Vec<SendableVal>, RuntimeError> {
        let mut pointers = native_pointer_indices(bitmap).peekable();
        let mut values = Vec::with_capacity(fields.len());
        for (index, &word) in fields.iter().enumerate() {
            values.push(if pointers.next_if_eq(&index).is_some() {
                self.serialize_heap_obj_graph(HeapRef(word as usize), allow_closure, nodes, seen, visiting)?
            } else {
                self.serialize_sendable_graph(word, 0, nodes, seen, visiting)?
            });
        }
        Ok(values)
    }

    fn materialize_native_fields(
        &mut self,
        desc: flisp_ir::DescId,
        prefix: &[u64],
        fields: &[SendableVal],
        bitmap: &[u64],
        origin: OriginId,
        graph_base: Option<usize>,
    ) -> u64 {
        let roots_base = self.temp_roots.len();
        let mut pointers = native_pointer_indices(bitmap).peekable();
        let mut words = Vec::with_capacity(fields.len());
        for (index, field) in fields.iter().enumerate() {
            let word = self.materialize_sendable_inner(field, origin, graph_base);
            if pointers.next_if_eq(&index).is_some() {
                self.temp_roots.push(HeapRef(word as usize));
                words.push(0);
            } else {
                words.push(word);
            }
        }
        for (index, root) in native_pointer_indices(bitmap).zip(&self.temp_roots[roots_base..]) {
            words[index] = root.0 as u64;
        }
        self.temp_roots.truncate(roots_base);
        self.alloc_native_words(desc, prefix, &mut words, bitmap, origin, 0)
    }

    /// Materialize a `SendableVal` directly onto this isolate's own GC heap!
    fn materialize_sendable(&mut self, val: &SendableVal, origin: OriginId) -> u64 {
        self.materialize_sendable_inner(val, origin, None)
    }

    fn materialize_sendable_inner(
        &mut self,
        val: &SendableVal,
        origin: OriginId,
        graph_base: Option<usize>,
    ) -> u64 {
        match val {
            SendableVal::Scalar { raw, .. } => *raw,
            SendableVal::String(s) => self.alloc_string_rooted(s, origin).0 as u64,
            SendableVal::BigInt(b) => self.push_bigint(b.clone()),
            SendableVal::Datum(d) => {
                let localized = d.to_datum(&mut self.syms);
                self.push_datum(localized)
            }
            SendableVal::Symbol(name) => u64::from(self.syms.intern(name).0),
            SendableVal::FrozenBuffer { shared, tag } => self.store_frozen(
                FrozenBacking::Shared(shared.clone()), shared.len, shared.elem_stride as usize, *tag,
            ),
            SendableVal::FrozenValues { slots, values, tag, references } => {
                let base = self.temp_roots.len();
                let mut words = Vec::new();
                if !references { words.reserve_exact(values.len()); }
                for value in values {
                    let word = self.materialize_sendable_inner(value, origin, graph_base);
                    if *references {
                        self.temp_roots.push(HeapRef(word as usize));
                    } else {
                        words.push(word);
                    }
                }
                let desc = if *references { BuiltInDescs::BUF_REF } else { BuiltInDescs::BUF_U64 };
                let owner = unsafe { self.alloc_uninit_var_rooted(desc, slots.len(), origin, &mut []) };
                let destination = owner.var_data_ptr().cast::<u64>();
                for (i, &slot) in slots.iter().enumerate() {
                    let word = if *references { self.temp_roots[base + slot].0 as u64 } else { words[slot] };
                    unsafe { destination.add(i).write(word); }
                }
                self.temp_roots.truncate(base);
                self.store_frozen(FrozenBacking::Local(owner), slots.len(), 8, *tag)
            }
            SendableVal::AnyBox { type_tag, inner } => {
                let pay = self.materialize_sendable_inner(inner, origin, graph_base);
                self.box_value(*type_tag, pay, origin)
            }
            SendableVal::Record { fields, bitmap } => {
                self.materialize_native_fields(BuiltInDescs::NATIVE_RECORD, &[], fields, bitmap, origin, graph_base)
            }
            SendableVal::Sum { tag, fields, bitmap } => {
                self.materialize_native_fields(BuiltInDescs::NATIVE_SUM, &[*tag], fields, bitmap, origin, graph_base)
            }
            SendableVal::Closure { code_ptr, bitmap, captures } => {
                self.materialize_native_fields(BuiltInDescs::NATIVE_CLOSURE, &[*code_ptr as u64], captures, bitmap, origin, graph_base)
            }
            SendableVal::Graph { nodes, root } => {
                let base = self.temp_roots.len();
                self.temp_roots.resize(base + nodes.len(), HeapRef::NULL);
                for (i, node) in nodes.iter().enumerate() {
                    let word = self.materialize_sendable_inner(node, origin, Some(base));
                    // Nodes in `Graph` are heap objects (String, Record, Sum, AnyBox) or NodeRef;
                    // keep them rooted in `temp_roots` so GC relocations update shared DAG slots.
                    if matches!(
                        node,
                        SendableVal::String(_)
                            | SendableVal::Record { .. }
                            | SendableVal::Sum { .. }
                            | SendableVal::AnyBox { .. }
                            | SendableVal::Closure { .. }
                            | SendableVal::NodeRef(_)
                    ) {
                        self.temp_roots[base + i] = HeapRef(word as usize);
                    } else if i == *root {
                        self.temp_roots.truncate(base);
                        return word;
                    }
                }
                let result = self.temp_roots[base + *root].0 as u64;
                self.temp_roots.truncate(base);
                result
            }
            SendableVal::NodeRef(idx) => {
                let base = graph_base.expect("NodeRef outside SendableVal::Graph");
                self.temp_roots[base + *idx].0 as u64
            }
        }
    }

    /// Spawn a true OS-thread isolated `NativeRuntime` executing a Flisp 0-arg closure natively on the CPU!
    fn spawn_native_task(
        &mut self,
        closure_raw: u64,
        ret_type_tag: u64,
        scope_id: Option<u64>,
    ) -> Result<u64, RuntimeError> {
        let scope = scope_id.map(|id| self.task_scope(id).map(|s| s.scope.clone())).transpose()?;
        if let Some(cancel) = &self.cancel_flag {
            cancel.check()?;
        }
        let closure_env = self.serialize_heap_obj(HeapRef(closure_raw as usize), true)?;
        let code_ptr = match &closure_env {
            SendableVal::Closure { code_ptr, .. } => *code_ptr,
            SendableVal::Graph { nodes, root } => match &nodes[*root] {
                SendableVal::Closure { code_ptr, .. } => *code_ptr,
                _ => {
                    return Err(RuntimeError::TypeMismatch {
                        expected: "Fn".into(),
                        found: "non-closure".into(),
                    });
                }
            },
            _ => {
                return Err(RuntimeError::TypeMismatch {
                    expected: "Fn".into(),
                    found: "non-closure".into(),
                });
            }
        };
        // Snapshot sendable module globals for worker isolate
        let mut sendable_globals: Vec<(u32, SendableVal, bool)> = Vec::new();
        for (&bid, &(val, is_ref)) in &self.globals {
            let snapshot = if is_ref {
                self.serialize_heap_obj(HeapRef(val as usize), true)
            } else {
                self.serialize_sendable(val, 0)
            };
            if let Ok(value) = snapshot {
                sendable_globals.push((bid, value, is_ref));
            }
        }

        let handle_id = self.shared.alloc_handle();
        let worker_task_id = self.shared.alloc_task_id();
        let task_handle = Arc::new(NativeTaskHandle::new());
        let worker_cancel = task_handle.cancelled.clone();
        if let Some(scope) = &scope {
            scope.enroll(&worker_cancel)?;
        }
        let worker_handle = task_handle.clone();

        let modules = self.modules.clone();
        let exec_restore_addr = self.exec_restore_addr;
        let const_strings = self.const_strings.clone();
        let const_bigints = self.const_bigints.clone();
        let const_datums = self.const_datums.clone();
        let const_syntaxes = self.const_syntaxes.clone();
        let const_operate_operands = self.const_operate_operands.clone();
        let const_eval_types = self.const_eval_types.clone();
        let syms = self.syms.clone();
        let shared = self.shared.clone();
        let stream_stdout = self.stream_stdout;
        let argv = self.argv.clone();
        let heap_cfg = self.heap.config.clone();
        let search_paths = self.module_search_paths.clone();
        let optimization = self.optimization;
        let continuation_traces = self.continuation_traces.clone();
        let source_provenance = if continuation_traces.is_some() { self.source_provenance.clone() } else { None };
        let eval_type_defs = self.eval_type_defs.clone();
        let eval_instances = Arc::clone(&self.eval_instances);
        let eval_type_functions = self.eval_type_functions.clone();
        let eval_protocol_defs = self.eval_protocol_defs.clone();
        let eval_protocol_impls = self.eval_protocol_impls.clone();

        let thread = std::thread::Builder::new().spawn(move || {
            if let Err(err) = worker_cancel.check() {
                worker_handle.finish(Err(err));
                return;
            }
            let mut worker = NativeRuntime {
                heap: Heap::new(heap_cfg),
                task_id: worker_task_id,
                stdout: Vec::new(),
                syms,
                stream_stdout,
                argv,
                module_search_paths: search_paths,
                optimization,
                source_provenance,
                profile_allocations: false,
                continuation_traces,
                modules,
                exec_restore_addr,
                shared,
                cancel_flag: Some(worker_cancel),
                const_strings,
                const_bigints,
                const_datums,
                const_syntaxes,
                const_operate_operands,
                const_eval_types,
                globals: HashMap::new(),
                shadow_top: std::ptr::null_mut(),
                temp_roots: Vec::new(),
                handlers: Vec::new(),
                delimiters: Vec::new(),
                live_delimiters: HashSet::new(),
                extents: Vec::new(),
                task_scopes: HashMap::new(),
                continuations: Vec::new(),
                free_continuations: Vec::new(),
                next_id: 1,
                restore_plan: StdBox::new(RestorePlan::default()),
                pending_error: None,
                bigints: Vec::new(),
                datums: Vec::new(),
                syntaxes: Vec::new(),
                envs: Vec::new(),
                operatives: Vec::new(),
                frozen_bufs: HashMap::new(),
                local_frozen_addrs: Vec::new(),
                next_eval_binding: 0x7000_0000,
                eval_type_defs,
                eval_instances,
                eval_type_functions,
                eval_protocol_defs,
                eval_protocol_impls,
                monotonic_epoch: std::time::Instant::now(),
            };
            for (bid, sv, is_ref) in sendable_globals {
                let raw = worker.materialize_sendable(&sv, OriginId::DUMMY);
                worker.globals.insert(bid, (raw, is_ref));
            }
            let cl_ptr = worker.materialize_sendable(&closure_env, OriginId::DUMMY);
            let res = match worker.invoke_top_level(0, code_ptr as *const u8, cl_ptr, 0) {
                Ok(raw) => worker.serialize_sendable(raw, ret_type_tag),
                Err(e) => Err(e),
            };
            let worker_out = if !stream_stdout { std::mem::take(&mut worker.stdout) } else { Vec::new() };
            if let (Some(scope), Err(err)) = (scope, &res) {
                scope.child_failed(err);
            }
            worker_handle.finish_with_stdout(res, worker_out);
        }).map_err(|err| RuntimeError::Io(err.to_string()))?;
        if let Some(id) = scope_id {
            self.task_scopes.get_mut(&id).unwrap().threads.push(thread);
        }
        self.shared.tasks.lock().unwrap().insert(handle_id, task_handle);

        Ok(handle_id)
    }

}

enum StoredString {
    Literal(usize),
    Symbol(SymbolId),
    Argument(usize),
}

const MAX_FLOAT_BYTES: usize = "-0.".len() + 323 + 17;
#[derive(Clone, Copy)]
struct FloatBuffer {
    bytes: [std::mem::MaybeUninit<u8>; MAX_FLOAT_BYTES],
    len: usize,
}

impl FloatBuffer {
    const EMPTY: Self = Self { bytes: [std::mem::MaybeUninit::uninit(); MAX_FLOAT_BYTES], len: 0 };
}

impl std::fmt::Write for FloatBuffer {
    fn write_str(&mut self, text: &str) -> std::fmt::Result {
        let end = self.len + text.len();
        self.bytes[self.len..end].write_copy_of_slice(text.as_bytes());
        self.len = end;
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum ScalarText<'a> {
    Number(Decimal),
    Fixed(Decimal, u32),
    Bytes(&'a [u8]),
    Character(char),
}

impl<'a> ScalarText<'a> {
    #[inline]
    fn from_tag(value: u64, tag: u64, buffer: &'a mut FloatBuffer) -> Self {
        match tag {
            2 => Self::Bytes(if value == 0 { b"false" } else { b"true" }),
            3 => Self::Character(char::from_u32(value as u32).unwrap_or(char::REPLACEMENT_CHARACTER)),
            7 | 12 => Self::Number(Decimal::from_tag(value, tag)),
            15 => Self::float(f64::from_bits(value), buffer),
            _ => unreachable!("invalid scalar text tag {tag}"),
        }
    }

    #[inline]
    fn float(value: f64, buffer: &'a mut FloatBuffer) -> Self {
        let magnitude = value.abs();
        if magnitude <= (1u64 << f64::MANTISSA_DIGITS) as f64 {
            let integer = magnitude as i64;
            if integer as f64 == magnitude {
                return Self::Number(Decimal::from_magnitude(integer as u64, value.is_sign_negative()));
            }
            if magnitude < 1e9 {
                let scaled = magnitude * 1e6;
                let units = scaled as i64;
                if units as f64 == scaled && scaled / 1e6 == magnitude {
                    let mut units = units as u64;
                    let mut places = 6;
                    for (factor, count) in [(10_000, 4), (100, 2), (10, 1)] {
                        if units.is_multiple_of(factor) {
                            units /= factor;
                            places -= count;
                        }
                    }
                    return Self::Fixed(Decimal::from_magnitude(units, value.is_sign_negative()), places);
                }
            }
        }
        Self::full_float(value, buffer)
    }

    #[inline(never)]
    fn full_float(value: f64, buffer: &'a mut FloatBuffer) -> Self {
        std::fmt::write(buffer, format_args!("{value}")).expect("writing to the float buffer is infallible");
        Self::Bytes(unsafe { std::slice::from_raw_parts(buffer.bytes.as_ptr().cast(), buffer.len) })
    }

    #[inline]
    fn len(self) -> usize {
        match self {
            Self::Number(n) => n.len(),
            Self::Fixed(n, places) => n.digits.max(places + 1) as usize + 1 + usize::from(n.negative),
            Self::Bytes(bytes) => bytes.len(),
            Self::Character(ch) => ch.len_utf8(),
        }
    }

    #[inline(always)]
    unsafe fn write(self, dst: *mut u8) {
        unsafe {
            match self {
                Self::Number(n) => n.write(dst),
                Self::Fixed(n, places) if n.digits > places => {
                    n.write(dst);
                    let point = dst.add(n.len() - places as usize);
                    std::ptr::copy(point, point.add(1), places as usize);
                    point.write(b'.');
                }
                Self::Fixed(n, places) => {
                    if n.negative { dst.write(b'-'); }
                    let start = dst.add(usize::from(n.negative));
                    let zeros = (places - n.digits) as usize;
                    start.write(b'0');
                    start.add(1).write(b'.');
                    start.add(2).write_bytes(b'0', zeros);
                    Decimal { negative: false, ..n }.write(start.add(2 + zeros));
                }
                Self::Bytes(bytes) => move_bytes(bytes.as_ptr(), dst, bytes.len()),
                Self::Character(ch) => {
                    let mut bytes = [0; 4];
                    let text = ch.encode_utf8(&mut bytes);
                    std::ptr::copy_nonoverlapping(text.as_ptr(), dst, text.len());
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Decimal {
    magnitude: u64,
    digits: u32,
    negative: bool,
}

impl Decimal {
    #[inline]
    fn new(value: u64, signed: bool) -> Self {
        let negative = signed && (value as i64) < 0;
        let magnitude = if negative { value.wrapping_neg() } else { value };
        Self::from_magnitude(magnitude, negative)
    }

    #[inline]
    fn from_magnitude(magnitude: u64, negative: bool) -> Self {
        const DIGIT_BIAS: [u128; 64] = {
            let mut bias = [0; 64];
            let mut bit = 0;
            while bit < bias.len() {
                let digits = (1u64 << bit).ilog10() + 1;
                bias[bit] = ((digits as u128 + 1) << 64) - 10u128.pow(digits);
                bit += 1;
            }
            bias
        };
        let bias = DIGIT_BIAS[(magnitude | 1).ilog2() as usize];
        let digits = ((bias + magnitude as u128) >> 64) as u32;
        Self { magnitude, digits, negative }
    }

    #[inline]
    fn from_tag(value: u64, tag: u64) -> Self {
        match tag {
            7 => Self::new(value, true),
            12 => Self::new(value, false),
            _ => unreachable!("invalid hosted concatenation tag {tag}"),
        }
    }

    fn len(self) -> usize {
        self.digits as usize + usize::from(self.negative)
    }

    #[inline(always)]
    unsafe fn write(self, dst: *mut u8) {
        const PAIRS: [[u8; 2]; 100] = {
            let mut table = [[0; 2]; 100];
            let mut i = 0;
            while i < table.len() {
                table[i] = [b'0' + (i / 10) as u8, b'0' + (i % 10) as u8];
                i += 1;
            }
            table
        };
        let out = unsafe { std::slice::from_raw_parts_mut(dst.cast::<std::mem::MaybeUninit<u8>>(), self.len()) };
        let digits = if self.negative {
            out[0].write(b'-');
            &mut out[1..]
        } else {
            out
        };
        let quad = |dst: &mut [std::mem::MaybeUninit<u8>; 4], value: u32| {
            dst[..2].write_copy_of_slice(&PAIRS[(value / 100) as usize]);
            dst[2..].write_copy_of_slice(&PAIRS[(value % 100) as usize]);
        };
        let mut n = self.magnitude;
        let (head, blocks) = digits.as_rchunks_mut::<8>();
        for block in blocks.iter_mut().rev() {
            let r = (n % 100_000_000) as u32;
            n /= 100_000_000;
            let [left, right] = block.as_chunks_mut::<4>().0 else { unreachable!() };
            quad(left, r / 10_000);
            quad(right, r % 10_000);
        }
        let mut n = n as u32;
        let (head, quads) = head.as_rchunks_mut::<4>();
        if let [last] = quads {
            quad(last, n % 10_000);
            n /= 10_000;
        }
        let (first, pairs) = head.as_rchunks_mut::<2>();
        if let [pair] = pairs {
            pair.write_copy_of_slice(&PAIRS[(n % 100) as usize]);
            n /= 100;
        }
        if let [digit] = first {
            digit.write(b'0' + n as u8);
        }
    }
}

#[inline]
fn decimal_sign(bytes: &[u8]) -> (bool, &[u8]) {
    match bytes {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        bytes => (false, bytes),
    }
}

fn scale_decimal(mantissa: u64, scale: i32) -> Option<f64> {
    use flisp_codegen::runtime_abi::{MAX_DECIMAL_SCALE, MIN_DECIMAL_SCALE, decimal_binary_exponent, normalized_decimal_power};
    if mantissa == 0 || scale < MIN_DECIMAL_SCALE { return Some(0.0); }
    if scale > MAX_DECIMAL_SCALE { return Some(f64::INFINITY); }
    let zeros = mantissa.leading_zeros();
    let power = normalized_decimal_power(scale);
    let normalized = mantissa << zeros;
    let product = u128::from(normalized) * u128::from(power);
    let high = (product >> 64) as u64;
    let top = (high >> 63) as i32;
    let exponent = decimal_binary_exponent(scale) + 63 - zeros as i32 + top;
    if exponent > 1023 { return Some(f64::INFINITY); }
    if exponent < -1075 { return None; }
    let guard = 9 + top + (-1022 - exponent).max(0);
    let halfway = 1 << guard;
    let discarded = high & (halfway | (halfway - 1));
    let up = if discarded == halfway {
        product as u64 != 0 || !(0..=27).contains(&scale) || high & (halfway << 1) != 0
    } else if discarded == halfway - 1 && (product as u64).checked_add(normalized).is_none() {
        return None;
    } else {
        discarded > halfway
    };
    let rounded = ((high >> guard) >> 1) + u64::from(up);
    Some(f64::from_bits((((exponent + 1022).max(0) as u64) << 52) + rounded))
}

#[inline]
fn skip_decimal_zeros(mut bytes: &[u8]) -> &[u8] {
    while let Some((group, rest)) = bytes.split_first_chunk::<16>() {
        if group != &[b'0'; 16] { break; }
        bytes = rest;
    }
    while let [b'0', rest @ ..] = bytes { bytes = rest; }
    bytes
}

#[inline]
fn parse_short_float(text: &str) -> Option<f64> {
    let (negative, bytes) = decimal_sign(text.as_bytes());
    let digits = if bytes.len() > 19 { skip_decimal_zeros(bytes) } else { bytes };
    let (mut mantissa, mut rest) = decimal_prefix(digits, 0, 19);
    let integer_digits = digits.len() - rest.len();
    let has_integer = bytes.len() != rest.len();
    let mut scale = 0i32;
    if integer_digits == 19 {
        let tail = skip_decimal_zeros(rest);
        scale = i32::try_from(rest.len() - tail.len()).ok()?;
        rest = tail;
    }
    if let [b'.', fraction @ ..] = rest {
        let remaining = if mantissa == 0 { 19 } else { 19 - integer_digits };
        let digits = if mantissa == 0 && fraction.len() > 19 { skip_decimal_zeros(fraction) } else { fraction };
        (mantissa, rest) = decimal_prefix(digits, mantissa, remaining);
        let places = fraction.len() - rest.len();
        if !has_integer && places == 0 { return None; }
        scale -= i32::try_from(places).ok()?;
        if digits.len() - rest.len() == remaining { rest = skip_decimal_zeros(rest); }
    } else if !has_integer {
        return None;
    }
    if let [b'e' | b'E', exponent @ ..] = rest {
        let (subtract, exponent) = decimal_sign(exponent);
        let exponent = if exponent.len() > 3 {
            let rest = skip_decimal_zeros(exponent);
            if rest.is_empty() { b"0" } else { rest }
        } else { exponent };
        let exponent = match *exponent {
            [a @ b'0'..=b'9'] => i32::from(a - b'0'),
            [a @ b'0'..=b'9', b @ b'0'..=b'9'] => i32::from((a - b'0') * 10 + (b - b'0')),
            [a @ b'0'..=b'9', b @ b'0'..=b'9', c @ b'0'..=b'9'] => {
                i32::from(a - b'0') * 100 + i32::from((b - b'0') * 10 + (c - b'0'))
            }
            _ => return None,
        };
        scale = scale.checked_add(if subtract { -exponent } else { exponent })?;
    } else if !rest.is_empty() {
        return None;
    }
    let n = mantissa as f64;
    let magnitude = if scale == 0 {
        n
    } else if let Some(&power) = EXACT_POW10.get(scale.unsigned_abs() as usize)
        && (mantissa <= 1 << f64::MANTISSA_DIGITS || n as u64 == mantissa)
    {
        if scale < 0 { n / power } else { n * power }
    } else {
        scale_decimal(mantissa, scale)?
    };
    Some(if negative { -magnitude } else { magnitude })
}

fn parse_signed_decimal(text: &str) -> Option<i64> {
    let (negative, digits) = decimal_sign(text.as_bytes());
    if digits.is_empty() { return None; }
    let digits = if digits.len() > 19 {
        let (padding, significant) = digits.split_at(digits.len() - 19);
        let (lines, tail) = padding.as_chunks::<64>();
        let (blocks, tail) = tail.as_chunks::<16>();
        if lines.iter().any(|line| *line != [b'0'; 64])
            || blocks.iter().any(|block| *block != [b'0'; 16])
            || tail.iter().any(|&b| b != b'0')
        {
            return None;
        }
        significant
    } else {
        digits
    };
    let (magnitude, []) = decimal_prefix(digits, 0, 19) else { return None };
    if magnitude > i64::MAX as u64 + u64::from(negative) { return None; }
    Some(if negative { magnitude.wrapping_neg() as i64 } else { magnitude as i64 })
}

#[inline]
fn decimal_prefix(input: &[u8], mut magnitude: u64, limit: usize) -> (u64, &[u8]) {
    let end = input.len().min(limit);
    let mut digits = &input[..end];
    while let Some((block, rest)) = digits.split_first_chunk::<8>() {
        let bytes = u64::from_le_bytes(*block);
        let lanes = bytes.wrapping_sub(0x3030_3030_3030_3030);
        if (lanes | bytes.wrapping_add(0x4646_4646_4646_4646)) & 0x8080_8080_8080_8080 != 0 {
            break;
        }
        let pairs = lanes * 10 + (lanes >> 8);
        let mask = 0x0000_00ff_0000_00ff;
        let even = (pairs & mask).wrapping_mul((1_000_000 << 32) | 100);
        let odd = ((pairs >> 16) & mask).wrapping_mul((10_000 << 32) | 1);
        magnitude = magnitude * 100_000_000 + (even.wrapping_add(odd) >> 32);
        digits = rest;
    }
    if let Some((block, rest)) = digits.split_first_chunk::<4>() {
        let bytes = u32::from_le_bytes(*block);
        let lanes = bytes.wrapping_sub(0x3030_3030);
        if (lanes | bytes.wrapping_add(0x4646_4646)) & 0x8080_8080 == 0 {
            let pairs = lanes * 10 + (lanes >> 8);
            let quad = (pairs & 0xff) * 100 + ((pairs >> 16) & 0xff);
            magnitude = magnitude * 10_000 + u64::from(quad);
            digits = rest;
        }
    }
    while let Some((&byte, rest)) = digits.split_first() {
        let digit = byte.wrapping_sub(b'0');
        if digit > 9 { break; }
        magnitude = magnitude * 10 + u64::from(digit);
        digits = rest;
    }
    (magnitude, &input[end - digits.len()..])
}

#[inline(always)]
fn string_part<'a>(
    heap: &'a Heap, pool: &'a [String], value: u64, tag: u64, bounds: &mut &[u64],
) -> Result<(usize, &'a str), RuntimeError> {
    let mut text = if tag & POOL_STRING != 0 { &pool[value as usize] } else { heap.read_string(HeapRef(value as usize)) };
    let mut start = 0;
    if tag & STRING_RANGE != 0 {
        let (range, rest) = bounds.split_at(2);
        *bounds = rest;
        start = range[0] as usize;
        let end = range[1] as usize;
        text = text.get(start..end).ok_or(RuntimeError::BoundsOutOfRange { index: end, len: text.len() })?;
    }
    if tag & TRIM_STRING != 0 {
        let (skip, trimmed) = trimmed_text(text);
        start += skip;
        text = trimmed;
    }
    Ok((start, text))
}

#[inline]
fn trimmed_text(text: &str) -> (usize, &str) {
    let bytes = text.as_bytes();
    if bytes.is_empty() || (bytes[0].is_ascii_graphic() & bytes[bytes.len() - 1].is_ascii_graphic()) {
        return (0, text);
    }
    let mut tail = text.trim_ascii_start();
    if matches!(tail.as_bytes().first(), Some(0x0b | 0x80..=0xff)) {
        tail = tail.trim_start();
    }
    let mut body = tail.trim_ascii_end();
    if matches!(body.as_bytes().last(), Some(0x0b | 0x80..=0xff)) {
        body = body.trim_end();
    }
    (text.len() - tail.len(), body)
}

#[inline]
unsafe fn move_elements(
    src: *const u8, count: usize, dst: *mut u8, capacity: usize, stride: usize,
) -> Result<(), RuntimeError> {
    if count > capacity {
        return Err(RuntimeError::BoundsOutOfRange { index: count, len: capacity });
    }
    if !std::ptr::eq(src, dst) && count != 0 {
        unsafe { move_bytes(src, dst, count * stride) };
    }
    Ok(())
}

#[inline]
unsafe fn move_bytes(src: *const u8, dst: *mut u8, len: usize) {
    #[inline]
    unsafe fn ends<const N: usize>(src: *const u8, dst: *mut u8, len: usize) {
        unsafe {
            let head = src.cast::<[u8; N]>().read_unaligned();
            let tail = src.add(len - N).cast::<[u8; N]>().read_unaligned();
            dst.cast::<[u8; N]>().write_unaligned(head);
            dst.add(len - N).cast::<[u8; N]>().write_unaligned(tail);
        }
    }
    unsafe {
        match len {
            0 => {}
            1 => dst.write(src.read()),
            2..=3 => ends::<2>(src, dst, len),
            4..=7 => ends::<4>(src, dst, len),
            8..=15 => ends::<8>(src, dst, len),
            16..=32 => ends::<16>(src, dst, len),
            _ => std::ptr::copy(src, dst, len),
        }
    }
}

#[inline]
fn zero_byte_candidates(word: u64) -> u64 {
    word.wrapping_sub(0x0101_0101_0101_0101) & !word & 0x8080_8080_8080_8080
}

#[inline]
fn short_equal(a: &[u8], b: &[u8]) -> bool {
    debug_assert_eq!(a.len(), b.len());
    match b.len() {
        2..=4 => a.first_chunk::<2>() == b.first_chunk() && a.last_chunk::<2>() == b.last_chunk(),
        5..=8 => a.first_chunk::<4>() == b.first_chunk() && a.last_chunk::<4>() == b.last_chunk(),
        9..=16 => a.first_chunk::<8>() == b.first_chunk() && a.last_chunk::<8>() == b.last_chunk(),
        _ => unreachable!(),
    }
}

fn find_short(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let last = haystack.len().checked_sub(needle.len())?;
    #[cfg(target_arch = "x86_64")]
    if last >= 15 {
        if last >= 31 && is_x86_feature_detected!("avx2") {
            return unsafe { find_avx2(haystack, needle) };
        }
        use std::arch::x86_64::{_mm_and_si128, _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_set1_epi8};
        let matches = |at: usize, byte: u8| unsafe {
            let block = _mm_loadu_si128(haystack.as_ptr().add(at).cast());
            _mm_cmpeq_epi8(block, _mm_set1_epi8(byte as i8))
        };
        return search_candidates::<16>(haystack, needle, |i, a, j, b| unsafe {
            _mm_movemask_epi8(_mm_and_si128(matches(i, a), matches(j, b))) as u32
        });
    }
    if last < 7 {
        return haystack.windows(needle.len()).position(|part| short_equal(part, needle));
    }
    let first = needle[0];
    let offset = needle.iter().rposition(|&b| b != first).unwrap_or(needle.len() - 1);
    let head = u64::from_le_bytes([first; 8]);
    let tail = u64::from_le_bytes([needle[offset]; 8]);
    let word = |at: usize| u64::from_le_bytes(*haystack[at..].first_chunk().unwrap());
    let mut start = 0;
    loop {
        let mut candidates = zero_byte_candidates((word(start) ^ head) | (word(start + offset) ^ tail));
        while candidates != 0 {
            let i = start + candidates.trailing_zeros() as usize / 8;
            if needle.len() == 2 || short_equal(&haystack[i..i + needle.len()], needle) { return Some(i); }
            candidates &= candidates - 1;
        }
        if start == last - 7 { return None; }
        start = (start + 8).min(last - 7);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_avx2(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    use std::arch::x86_64::{
        _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
    };
    let matches = |at: usize, byte: u8| {
        let block = unsafe { _mm256_loadu_si256(haystack.as_ptr().add(at).cast()) };
        _mm256_cmpeq_epi8(block, _mm256_set1_epi8(byte as i8))
    };
    search_candidates::<32>(haystack, needle, |i, a, j, b| {
        _mm256_movemask_epi8(_mm256_and_si256(matches(i, a), matches(j, b))) as u32
    })
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn search_candidates<const N: usize>(
    haystack: &[u8], needle: &[u8], mask: impl Fn(usize, u8, usize, u8) -> u32,
) -> Option<usize> {
    debug_assert!((2..=16).contains(&needle.len()) && haystack.len() >= needle.len() + N - 1);
    let first = needle[0];
    let Some(offset) = needle.iter().rposition(|&b| b != first) else {
        let shifts = [1, 2, 4, 8].map(|width| width.min(needle.len().saturating_sub(width)));
        let width = if haystack.len() >= 2 * N { 2 * N } else { N };
        let run = |at| {
            let mut bits = u64::from(mask(at, first, at, first));
            if width > N { bits |= u64::from(mask(at + N, first, at + N, first)) << N; }
            for shift in shifts { bits &= bits >> shift; }
            (bits != 0).then(|| at + bits.trailing_zeros() as usize)
        };
        let end = haystack.len() - width;
        let mut at = 0;
        while at < end {
            if let Some(i) = run(at) { return Some(i); }
            at += width + 1 - needle.len();
        }
        return run(end);
    };
    let second = needle[offset];
    let probe = |at| mask(at, first, at + offset, second);
    let end = haystack.len() - needle.len() + 1 - N;
    let mut at = 0;
    loop {
        let mut bits = loop {
            if at >= end {
                let overlap = at - end;
                at = end;
                break probe(end) & (u32::MAX << overlap);
            }
            let bits = probe(at);
            if bits != 0 { break bits; }
            at += N;
        };
        if bits == 0 { return None; }
        if needle.len() == 2 || bits.is_power_of_two() {
            let i = at + bits.trailing_zeros() as usize;
            if needle.len() == 2 || short_equal(&haystack[i..i + needle.len()], needle) { return Some(i); }
        } else {
            for (j, &byte) in needle.iter().enumerate().skip(1) {
                bits &= mask(at + j, byte, at + j, byte);
                if bits == 0 { break; }
            }
            if bits != 0 { return Some(at + bits.trailing_zeros() as usize); }
        }
        if at == end { return None; }
        at += N;
    }
}

#[inline]
fn find_ascii(text: &str, byte: u8) -> Option<usize> {
    let bytes = text.as_bytes();
    match bytes.len() {
        0..=7 => bytes.iter().position(|&b| b == byte),
        8..=16 => {
            let needle = u64::from_le_bytes([byte; 8]);
            let first = |chunk| {
                let diff = u64::from_le_bytes(chunk) ^ needle;
                let hits = zero_byte_candidates(diff);
                (hits != 0).then(|| hits.trailing_zeros() as usize / 8)
            };
            first(*bytes.first_chunk().unwrap()).or_else(|| {
                first(*bytes.last_chunk().unwrap()).map(|i| bytes.len() - 8 + i)
            })
        }
        _ => text.find(char::from(byte)),
    }
}

fn short_ascii(bytes: &[u8]) -> bool {
    match bytes.len() {
        17..=32 => {
            let head = u128::from_ne_bytes(*bytes.first_chunk().unwrap());
            let tail = u128::from_ne_bytes(*bytes.last_chunk().unwrap());
            (head | tail) & u128::from_ne_bytes([0x80; 16]) == 0
        }
        8..=16 => {
            let head = u64::from_ne_bytes(*bytes.first_chunk().unwrap());
            let tail = u64::from_ne_bytes(*bytes.last_chunk().unwrap());
            (head | tail) & 0x8080_8080_8080_8080 == 0
        }
        4..=7 => {
            let head = u32::from_ne_bytes(*bytes.first_chunk().unwrap());
            let tail = u32::from_ne_bytes(*bytes.last_chunk().unwrap());
            (head | tail) & 0x8080_8080 == 0
        }
        0..=3 => bytes.iter().all(u8::is_ascii),
        _ => false,
    }
}

#[inline]
unsafe fn float_equal<T: Copy + PartialEq, const N: usize>(left: *const u8, right: *const u8, len: usize) -> bool {
    let a = left.cast::<T>();
    let b = right.cast::<T>();
    let mut i = 0;
    while len - i >= N {
        let (x, y) = unsafe { (a.add(i).cast::<[T; N]>().read_unaligned(), b.add(i).cast::<[T; N]>().read_unaligned()) };
        let mut same = true;
        for j in 0..N { same &= x[j] == y[j]; }
        if !same { return false; }
        i += N;
    }
    (i..len).all(|j| unsafe { a.add(j).read_unaligned() == b.add(j).read_unaligned() })
}

unsafe fn fill_packed(data: *mut u8, len: usize, stride: usize, value: u64) {
    unsafe fn fill<const N: usize>(data: *mut u8, len: usize, word: [u8; N]) {
        if word == [word[0]; N] {
            unsafe { data.write_bytes(word[0], len * N) };
        } else {
            let words = data.cast::<[u8; N]>();
            for i in 0..len {
                unsafe { words.add(i).write(word) };
            }
        }
    }
    unsafe {
        match stride {
            1 => data.write_bytes(value as u8, len),
            2 => fill(data, len, (value as u16).to_ne_bytes()),
            4 => fill(data, len, (value as u32).to_ne_bytes()),
            8 => fill(data, len, value.to_ne_bytes()),
            _ => unreachable!("invalid packed buffer layout"),
        }
    }
}

fn elem_kind_from_ty(ty: &Type) -> ElemKind {
    match ty {
        Type::Int(IntWidth::U8 | IntWidth::I8) | Type::Bool => ElemKind::U8,
        Type::Int(IntWidth::I64 | IntWidth::ISize) => ElemKind::I64,
        Type::Int(IntWidth::U64 | IntWidth::USize) => ElemKind::U64,
        Type::Float(_) => ElemKind::F64,
        Type::Any => ElemKind::Any,
        _ if type_is_gc_heap_ref(ty) => ElemKind::Ref,
        _ => ElemKind::U64,
    }
}

// ===========================================================================
// `extern "C"` Runtime Entry Points Called Directly by Native x86-64 Code
// ===========================================================================

unsafe extern "C" fn rt_shadow_push(frame: *mut GcShadowFrame) -> *mut flisp_gc::nursery::AllocationWindow {
    let rt = unsafe { active_rt() };
    if !frame.is_null() {
        unsafe { (*frame).prev = rt.shadow_top };
        rt.shadow_top = frame;
    }
    rt.heap.allocation_window()
}

unsafe extern "C" fn rt_shadow_pop() {
    let rt = unsafe { active_rt() };
    if !rt.shadow_top.is_null() {
        rt.shadow_top = unsafe { (*rt.shadow_top).prev };
    }
}

unsafe extern "C" fn rt_alloc_record(
    num_fields: u64,
    bitmap_ptr: *const u64,
    fields_ptr: *mut u64,
    site: u64,
) -> u64 {
    let rt = unsafe { active_rt() };
    let n = num_fields as usize;
    let bw = native_bitmap_words(n);
    let fields = if n == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(fields_ptr, n) } };
    let bitmap = if bw == 0 { &[] } else { unsafe { std::slice::from_raw_parts(bitmap_ptr, bw) } };
    rt.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], fields, bitmap, OriginId(site as u32), (site >> 32) as u32)
}

unsafe extern "C" fn rt_alloc_sum(
    tag: u64,
    num_fields: u64,
    bitmap_ptr: *const u64,
    fields_ptr: *mut u64,
    site: u64,
) -> u64 {
    let rt = unsafe { active_rt() };
    let n = num_fields as usize;
    let bw = native_bitmap_words(n);
    let fields = if n == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(fields_ptr, n) } };
    let bitmap = if bw == 0 { &[] } else { unsafe { std::slice::from_raw_parts(bitmap_ptr, bw) } };
    rt.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[tag], fields, bitmap, OriginId(site as u32), (site >> 32) as u32)
}

unsafe extern "C" fn rt_alloc_closure(
    code_ptr: u64,
    bitmap_ptr: *const u64,
    num_caps: u64,
    caps_ptr: *mut u64,
    site: u32,
) -> u64 {
    let rt = unsafe { active_rt() };
    let n = num_caps as usize;
    let bw = native_bitmap_words(n);
    let captures = if n == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(caps_ptr, n) } };
    let bitmap = if bw == 0 { &[] } else { unsafe { std::slice::from_raw_parts(bitmap_ptr, bw) } };
    rt.alloc_native_words(BuiltInDescs::NATIVE_CLOSURE, &[code_ptr], captures, bitmap, OriginId(site), 0)
}

unsafe extern "C" fn rt_patch_closure(closure: u64, idx: u64, value: u64) {
    let rt = unsafe { active_rt() };
    let obj = HeapRef(closure as usize);
    let index = idx as usize;
    let word_bits = u64::BITS as usize;
    let is_ref = unsafe {
        let fields = native_field_words(obj.read_var_len() - 1);
        let captures = obj.var_data_ptr().cast::<u64>().add(1);
        captures.add(index).write(value);
        // Preserve the exact GC pointer bitmap initialized at `MakeClosure`:
        // `letrec` may patch scalar/handle siblings as well as GC references.
        ((*captures.add(fields + index / word_bits)) & (1u64 << (index % word_bits))) != 0
    };
    if is_ref {
        rt.heap.write_barrier(obj, HeapRef(value as usize));
    }
}

unsafe extern "C" fn rt_alloc_string_raw(ptr: *const u8, len: usize) -> u64 {
    let rt = unsafe { active_rt() };
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let s = std::str::from_utf8(slice).unwrap_or("");
    rt.alloc_string_rooted(s, OriginId::DUMMY).0 as u64
}

unsafe extern "C" fn rt_write_barrier(owner: u64, val: u64, slot: usize) {
    let rt = unsafe { active_rt() };
    rt.heap
        .write_barrier_at(HeapRef(owner as usize), HeapRef(val as usize), slot);
}

unsafe extern "C" fn rt_load_global(bid: u64) -> u64 {
    let rt = unsafe { active_rt() };
    rt.globals.get(&(bid as u32)).map(|(v, _)| *v).unwrap_or(0)
}

unsafe extern "C" fn rt_store_global(bid: u64, val: u64, is_ref: u64) {
    let rt = unsafe { active_rt() };
    rt.globals.insert(bid as u32, (val, is_ref != 0));
}

unsafe extern "C" fn rt_const_string(idx: u64, site: u32) -> u64 {
    let rt = unsafe { active_rt() };
    rt.alloc_stored_string(StoredString::Literal(idx as usize), OriginId(site)).0 as u64
}

unsafe extern "C" fn rt_const_bigint(idx: u64) -> u64 {
    let rt = unsafe { active_rt() };
    let b = rt.const_bigints[idx as usize].clone();
    rt.push_bigint(b)
}

unsafe extern "C" fn rt_const_datum(idx: u64) -> u64 {
    let rt = unsafe { active_rt() };
    let d = rt.const_datums[idx as usize].clone();
    rt.push_datum(d)
}

unsafe extern "C" fn rt_const_syntax(idx: u64) -> u64 {
    let rt = unsafe { active_rt() };
    let s = rt.const_syntaxes[idx as usize].clone();
    rt.push_syntax(s)
}

unsafe extern "C" fn rt_box(type_tag: u64, payload: u64, site: u32) -> u64 {
    let rt = unsafe { active_rt() };
    rt.box_value(type_tag, payload, OriginId(site))
}

unsafe extern "C" fn rt_try_cast(boxed_any: u64, expected_tag: u64, site: u32) -> u64 {
    let rt = unsafe { active_rt() };
    let hr = HeapRef(boxed_any as usize);
    if !hr.is_null() {
        let actual_tag = unsafe { *(hr.payload_ptr() as *const u64) };
        if native_cast_matches(actual_tag, expected_tag) {
            let payload = unsafe { *(hr.payload_ptr().add(8) as *const u64) };
            let bitmap = native_tag_is_gc_heap_ref(actual_tag) as u64;
            return rt.alloc_native_option(Some((payload, bitmap)), OriginId(site));
        }
    }
    rt.alloc_native_option(None, OriginId(site))
}

unsafe extern "C" fn rt_make_vau(
    code_ptr: u64,
    bitmap_ptr: *const u64,
    shape: u64,
    caps_ptr: *mut u64,
    site: u32,
) -> u64 {
    let syn_arity = (shape >> 32) as u32;
    let num_caps = shape & 0xFFFF_FFFF;
    let cl = unsafe { rt_alloc_closure(code_ptr, bitmap_ptr, num_caps, caps_ptr, site) };
    let rt = unsafe { active_rt() };
    rt.push_operative(NativeOperative {
        closure_obj: HeapRef(cl as usize),
        syn_arity,
    })
}

unsafe extern "C" fn rt_capture_env(count: u64, entries_ptr: *const CaptureEntryRaw) -> u64 {
    let rt = unsafe { active_rt() };
    let n = count as usize;
    let mut entries = Vec::with_capacity(n);
    for i in 0..n {
        let raw = unsafe { *entries_ptr.add(i) };
        let ty = rt
            .const_eval_types
            .get(raw.type_idx as usize)
            .cloned()
            .unwrap_or(Type::Any);
        entries.push(NativeEnvEntry {
            binding_id: BindingId(raw.binding_id),
            symbol_id: SymbolId(raw.symbol_id),
            ty,
            value: raw.value,
        });
    }
    rt.push_env(NativeEnv { entries })
}

impl NativeRuntime {
    fn prepare_operate_checked(&mut self, op_handle: u64, operands_idx: u64, out: *mut u64) -> Result<(), RuntimeError> {
        let Some(op) = self.get_operative(op_handle) else {
            return Err(RuntimeError::TypeMismatch {
                expected: "Operative".into(), found: "invalid handle".into(),
            });
        };
        let operands = &self.const_operate_operands[operands_idx as usize];
        if operands.len() != op.syn_arity as usize {
            return Err(RuntimeError::TypeMismatch {
                expected: format!("{} operative operands", op.syn_arity),
                found: format!("{} operands", operands.len()),
            });
        }
        let first_idx = self.syntaxes.len() + 1;
        self.syntaxes.extend(operands.iter().cloned());
        unsafe {
            out.write(op.closure_obj.0 as u64);
            for index in 0..operands.len() {
                out.add(index + 1).write(SYNTAX_DOMAIN | ((first_idx + index) as u64));
            }
        }
        Ok(())
    }

    fn enter_scratch_checked(&mut self, elem_stride: u64, len: u64) -> Result<u64, RuntimeError> {
        let Some(total_bytes) = (len as usize)
            .checked_mul(elem_stride as usize)
            .and_then(|n| n.checked_add(16))
        else {
            return Err(RuntimeError::Internal("scratch allocation size overflow".into()));
        };
        let mark = self.heap.scratch.enter_scope();
        let ptr = match self.heap.scratch.alloc(total_bytes, 8) {
            Ok(p) => p,
            Err(msg) => {
                self.heap.scratch.exit_scope(mark);
                return Err(RuntimeError::Internal(msg.into()));
            }
        };
        unsafe {
            *(ptr as *mut u64) = 0;
            *(ptr.add(8) as *mut usize) = len as usize;
        }
        let ext_id = self.fresh_id();
        self.extents.push(NativeExtent {
            id: ext_id,
            kind: ExtentKind::Scratch(mark),
        });
        Ok(ptr as u64)
    }
}

/// Materialize operand handles in the compiled caller's outgoing call area.
/// The actual call uses the normal native ABI, including stack arguments.
unsafe extern "C" fn rt_prepare_operate(op_handle: u64, operands_idx: u64, out: *mut u64) {
    let rt = unsafe { active_rt() };
    let plan = match rt.prepare_operate_checked(op_handle, operands_idx, out) {
        Ok(()) => return,
        Err(err) => rt.prepare_error_plan(err),
    };
    rt.exec_restore_plan(plan)
}

unsafe extern "C" fn rt_push_extent(enter: u64, exit: u64, protected: u64) {
    let rt = unsafe { active_rt() };
    let base = rt.temp_roots.len();
    rt.temp_roots.push(HeapRef(enter as usize));
    rt.temp_roots.push(HeapRef(exit as usize));
    let id = rt.fresh_id();
    let enter_hr = rt.temp_roots[base];
    if !enter_hr.is_null() {
        rt.call_closure_0(enter_hr);
    }
    // Re-read possibly GC-relocated enter/exit closures from temp_roots!
    let updated_enter = rt.temp_roots[base];
    let updated_exit = rt.temp_roots[base + 1];
    rt.temp_roots.truncate(base);
    rt.extents.push(NativeExtent {
        id,
        kind: ExtentKind::Wind {
            enter: updated_enter,
            exit: updated_exit,
            protected: protected != 0,
        },
    });
}

unsafe extern "C" fn rt_pop_extent() {
    let rt = unsafe { active_rt() };
    if let Some(ext) = rt.extents.pop() {
        rt.exit_extent(ext);
    }
}

unsafe extern "C" fn rt_enter_scratch(elem_stride: u64, len: u64) -> u64 {
    let rt = unsafe { active_rt() };
    let plan = match rt.enter_scratch_checked(elem_stride, len) {
        Ok(ptr) => return ptr,
        Err(err) => rt.prepare_error_plan(err),
    };
    rt.exec_restore_plan(plan)
}

unsafe extern "C" fn rt_exit_scratch() {
    let rt = unsafe { active_rt() };
    let extent = rt.extents.pop().expect("scratch exit without an active extent");
    rt.exit_extent(extent);
}

unsafe extern "C" fn rt_try_push(
    saved_regs_ptr: *const SavedRegs,
    catch_rip: u64,
    handler_closure: u64,
    expected_tag: u64,
) {
    let rt = unsafe { active_rt() };
    let mut regs = unsafe { *saved_regs_ptr };
    regs.set_return_addr(catch_rip);
    let id = rt.fresh_id();
    rt.handlers.push(HandlerFrame {
        id,
        saved_regs: regs,
        handler_closure: HeapRef(handler_closure as usize),
        expected_tag,
        extent_depth: rt.extents.len(),
        delim_depth: rt.delimiters.len(),
        temp_roots_depth: rt.temp_roots.len(),
        shadow_top: rt.shadow_top,
    });
}

unsafe extern "C" fn rt_try_pop() {
    let rt = unsafe { active_rt() };
    rt.handlers.pop();
}

unsafe extern "C" fn rt_delim_push(delim_rsp: u64) -> u64 {
    let rt = unsafe { active_rt() };
    let id = rt.fresh_id();
    rt.delimiters.push(DelimFrame {
        id,
        delim_rsp,
        extent_depth: rt.extents.len(),
        handler_depth: rt.handlers.len(),
    });
    rt.live_delimiters.insert(id);
    id
}

unsafe extern "C" fn rt_delim_pop(delim_id: u64) {
    let rt = unsafe { active_rt() };
    rt.live_delimiters.remove(&delim_id);
    rt.reclaim_continuations_for_delimiter(delim_id);
    if let Some(pos) = rt.delimiters.iter().rposition(|d| d.id == delim_id) {
        let dropped: Vec<u64> = rt.delimiters.drain(pos..).map(|d| d.id).collect();
        for did in dropped {
            rt.live_delimiters.remove(&did);
            rt.reclaim_continuations_for_delimiter(did);
        }
    }
}

unsafe extern "C" fn rt_callcc_capture(
    saved_regs_ptr: *const SavedRegs,
    site: u32,
    invoke_cont_addr: u64,
    receiver_slot: *mut u64,
) -> u64 {
    let rt = unsafe { active_rt() };
    let Some(delim) = rt.delimiters.last().cloned() else {
        let plan = rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
        return (plan as u64) | 1;
    };
    for ext in &rt.extents[delim.extent_depth..] {
        if !matches!(ext.kind, ExtentKind::Wind { protected: false, .. }) {
            let plan = rt.prepare_error_plan(RuntimeError::ProtectedExtentCapture);
            return (plan as u64) | 1;
        }
    }
    let saved_regs = unsafe { *saved_regs_ptr };
    let current_rsp = saved_regs.stack_ptr();
    let len = delim.delim_rsp.saturating_sub(current_rsp) as usize;
    let words_len = (len + 7) / 8;
    let mut stack_words = vec![0u64; words_len];
    if len > 0 {
        unsafe {
            std::ptr::copy_nonoverlapping(
                current_rsp as *const u8,
                stack_words.as_mut_ptr() as *mut u8,
                len,
            );
        }
    }
    let saved_extents = rt.extents[delim.extent_depth..].to_vec();
    let saved_handlers = rt.handlers[delim.handler_depth..].to_vec();
    let delim_pos = rt.delimiters.len() - 1;
    let saved_nested_delims = rt.delimiters[delim_pos + 1..].to_vec();
    let val_is_gc_ref = (site & 0x8000_0000) != 0;
    let origin_site = site & 0x7FFF_FFFF;
    let cont_entry = NativeContinuation {
        task_id: rt.task_id,
        delim_id: delim.id,
        val_is_gc_ref,
        weak_obj: HeapRef::NULL,
        dst_rsp: current_rsp,
        stack_words,
        stack_byte_len: len,
        saved_regs,
        saved_shadow_top: rt.shadow_top,
        saved_temp_roots_depth: rt.temp_roots.len(),
        extents: saved_extents,
        handlers: saved_handlers,
        nested_delimiters: saved_nested_delims,
    };
    let cont_idx = if let Some(free_idx) = rt.free_continuations.pop() {
        rt.continuations[free_idx] = Some(cont_entry);
        free_idx
    } else {
        let idx = rt.continuations.len();
        rt.continuations.push(Some(cont_entry));
        idx
    };
    let cont_id = cont_idx as u64;
    rt.trace_continuation(cont_idx, ContinuationAction::Capture);
    let mut recv_root = [HeapRef(unsafe { *receiver_slot } as usize)];
    let obj = rt.alloc_var_rooted(BuiltInDescs::CONT, 2, OriginId(origin_site), &mut recv_root);
    if let Some(slot) = rt.continuations[cont_idx].as_mut() {
        slot.weak_obj = obj;
    }
    unsafe {
        *receiver_slot = recv_root[0].0 as u64;
        let data = obj.var_data_ptr() as *mut u64;
        *data = invoke_cont_addr;
        *data.add(1) = cont_id;
    }
    obj.0 as u64
}

unsafe extern "C" fn rt_cont_prepare_invoke(cont_ptr: u64, val: u64) -> *const RestorePlan {
    let rt = unsafe { active_rt() };
    let obj = HeapRef(cont_ptr as usize);
    let cont_id = unsafe { *(obj.var_data_ptr().add(8) as *const u64) } as usize;
    let Some(c) = rt.continuations.get(cont_id).and_then(|s| s.as_ref()) else {
        return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
    };
    if c.weak_obj != obj {
        return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
    }
    let (task_id, delim_id, val_is_gc_ref, dst_rsp, saved_regs, saved_shadow_top, saved_temp_roots_depth, dst_len) = (
        c.task_id,
        c.delim_id,
        c.val_is_gc_ref,
        c.dst_rsp,
        c.saved_regs,
        c.saved_shadow_top,
        c.saved_temp_roots_depth,
        c.extents.len(),
    );
    if task_id != rt.task_id {
        return rt.prepare_error_plan(RuntimeError::CrossTaskContinuation);
    }
    if !rt.live_delimiters.contains(&delim_id) {
        return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
    }
    let Some(delim_pos) = rt.delimiters.iter().rposition(|d| d.id == delim_id) else {
        return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
    };
    let delim = rt.delimiters[delim_pos].clone();

    // Clear any stale `pending_error` in case an extent exit hook escaped via continuation.
    rt.pending_error = None;
    // Keep the invoked continuation object and any typed GC-ref resume value rooted across extent hooks.
    let base_tmp = rt.temp_roots.len();
    rt.temp_roots.push(obj);
    let val_rooted = val_is_gc_ref && val != 0;
    if val_rooted {
        rt.temp_roots.push(HeapRef(val as usize));
    }

    // Compute LCA between active extents above delimiter and target continuation extents!
    let cur_len = rt.extents.len().saturating_sub(delim.extent_depth);
    let mut lca = 0usize;
    while lca < cur_len
        && lca < dst_len
        && rt.extents[delim.extent_depth + lca].id
            == rt.continuations[cont_id].as_ref().unwrap().extents[lca].id
    {
        lca += 1;
    }

    // 1. Run exit hooks from innermost abandoned extent outward to LCA!
    // Drop any abandoned exception handlers installed inside each popped extent BEFORE
    // running its exit hook (and before running destination enter hooks), so an exception
    // in a hook can never be caught inside an already-exited extent or corrupt extent depth.
    while rt.extents.len() > delim.extent_depth + lca {
        let ext = rt.extents.pop().unwrap();
        let new_depth = rt.extents.len();
        while rt.handlers.last().is_some_and(|h| h.extent_depth > new_depth) {
            rt.handlers.pop();
        }
        rt.exit_extent(ext);
    }

    // 1b. Immediately after unwinding abandoned caller extents (and BEFORE running destination
    // `enter` hooks!), drop abandoned nested delimiters above `delim_pos` and truncate abandoned
    // caller `try` handlers down to the shared live prefix with `c.handlers` so a caller `try`
    // at LCA depth cannot wrongly intercept exceptions raised by destination `enter` hooks!
    if delim_pos < rt.delimiters.len() && rt.delimiters[delim_pos].id == delim.id {
        let dropped_delims: Vec<u64> = rt.delimiters.drain(delim_pos + 1..).map(|d| d.id).collect();
        for dropped_id in dropped_delims {
            rt.live_delimiters.remove(&dropped_id);
            rt.reclaim_continuations_for_delimiter(dropped_id);
        }
    }
    if let Some(c_now) = rt.continuations.get(cont_id).and_then(|s| s.as_ref()) {
        let mut shared_h = 0usize;
        while delim.handler_depth + shared_h < rt.handlers.len()
            && shared_h < c_now.handlers.len()
            && rt.handlers[delim.handler_depth + shared_h].id == c_now.handlers[shared_h].id
        {
            shared_h += 1;
        }
        rt.handlers.truncate(delim.handler_depth + shared_h);
    } else {
        rt.temp_roots.truncate(base_tmp);
        return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
    }

    // 2. Run enter hooks along destination suffix from outermost to innermost!
    // Re-check `rt.continuations[cont_id]` after each hook in case a hook expired the delimiter!
    for i in lca..dst_len {
        let enter_opt = match rt.continuations.get(cont_id).and_then(|s| s.as_ref()) {
            Some(c) if i < c.extents.len() => match c.extents[i].kind {
                ExtentKind::Wind { enter, .. } => Some(enter),
                _ => None,
            },
            _ => {
                rt.temp_roots.truncate(base_tmp);
                return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
            }
        };
        if let Some(enter) = enter_opt {
            rt.call_closure_0(enter);
            // Push this wind extent immediately after its enter hook succeeds (re-reading
            // from `rt.continuations[cont_id]` so any GC-relocated exit closure is fresh).
            // If a subsequent enter hook raises, the unwinder will execute its exit hook.
            match rt.continuations.get(cont_id).and_then(|s| s.as_ref()) {
                Some(c) if i < c.extents.len() => rt.extents.push(c.extents[i].clone()),
                _ => {
                    rt.temp_roots.truncate(base_tmp);
                    return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
                }
            }
        }
    }

    let val = if val_rooted {
        rt.temp_roots[base_tmp + 1].0 as u64
    } else {
        val
    };
    // Truncate `temp_roots` back to the captured continuation's depth (never leaking roots
    // pushed by an abandoned exit/enter hook that escaped via continuation!).
    rt.temp_roots.truncate(saved_temp_roots_depth.min(base_tmp));

    // 3. Restore active extent stack, exception handlers, nested delimiters, & GC shadow-stack head!
    let Some((fresh_extents, fresh_handlers, fresh_delims, src_ptr, copy_len)) = rt
        .continuations
        .get(cont_id)
        .and_then(|s| s.as_ref())
        .map(|c| {
            (
                c.extents.clone(),
                c.handlers.clone(),
                c.nested_delimiters.clone(),
                c.stack_words.as_ptr() as u64,
                c.stack_byte_len as u64,
            )
        })
    else {
        return rt.prepare_error_plan(RuntimeError::ExpiredDelimiter);
    };
    rt.extents.truncate(delim.extent_depth);
    rt.extents.extend(fresh_extents);
    rt.handlers.truncate(delim.handler_depth);
    rt.handlers.extend(fresh_handlers);
    if delim_pos < rt.delimiters.len() && rt.delimiters[delim_pos].id == delim.id {
        let dropped_delims: Vec<u64> = rt.delimiters.drain(delim_pos + 1..).map(|d| d.id).collect();
        for dropped_id in dropped_delims {
            rt.live_delimiters.remove(&dropped_id);
            rt.reclaim_continuations_for_delimiter(dropped_id);
        }
    }
    for restored in fresh_delims {
        rt.live_delimiters.insert(restored.id);
        rt.delimiters.push(restored);
    }
    rt.shadow_top = saved_shadow_top;
    rt.trace_continuation(cont_id, ContinuationAction::Resume);

    // 4. Populate RestorePlan pointing directly at `rt.continuations[cont_id].stack_words`!
    *rt.restore_plan = RestorePlan {
        dst_rsp,
        src_ptr,
        copy_len,
        return_val: val,
        regs: saved_regs,
    };
    &*rt.restore_plan as *const RestorePlan
}

unsafe extern "C" fn rt_raise(boxed_err: u64) -> *const RestorePlan {
    let rt = unsafe { active_rt() };
    let err = {
        let val = rt.decode_value(boxed_err, &Type::Any);
        RuntimeError::UserRaised(val.display(&rt.heap, &rt.syms))
    };
    rt.prepare_unwind_plan(err, boxed_err)
}

unsafe extern "C" fn rt_raise_trap(trap_code: u64, detail: u64, context: u64) -> *const RestorePlan {
    let rt = unsafe { active_rt() };
    let err = match trap_code as u32 {
        x if x == NativeTrapCode::DivByZero as u32 => {
            RuntimeError::Arithmetic("division by zero".into())
        }
        x if x == NativeTrapCode::SignedOverflow as u32 => {
            RuntimeError::Arithmetic("signed integer division overflow (MIN / -1)".into())
        }
        x if x == NativeTrapCode::ShiftOutOfRange as u32 => {
            RuntimeError::Arithmetic(format!("shift count {detail} out of range"))
        }
        x if x == NativeTrapCode::BoundsOutOfRange as u32 => RuntimeError::BoundsOutOfRange {
            index: detail as usize,
            len: context as usize,
        },
        x if x == NativeTrapCode::TypeMismatch as u32 => RuntimeError::TypeMismatch {
            expected: rt.type_tag_name(detail).into_owned(),
            found: rt.type_tag_name(context).into_owned(),
        },
        x if x == NativeTrapCode::InvalidUnicodeScalar as u32 => {
            RuntimeError::Arithmetic("invalid Unicode scalar".into())
        }
        x if x == NativeTrapCode::NullReference as u32 => {
            RuntimeError::UserRaised(
                "NullReferenceError: attempted to read uninitialized reference buffer element".into(),
            )
        }
        _ => RuntimeError::Internal(format!("native trap code {trap_code}")),
    };
    rt.prepare_error_plan(err)
}

unsafe extern "C" fn rt_set_top_error(boxed_err: u64) {
    let rt = unsafe { active_rt() };
    if rt.pending_error.is_none() {
        let val = rt.decode_value(boxed_err, &Type::Any);
        let msg = val.display(&rt.heap, &rt.syms);
        rt.pending_error = Some(RuntimeError::UserRaised(msg));
    }
}

unsafe extern "C" fn rt_intrinsic(
    op_id: u64,
    arity: u64,
    args_ptr: *const u64,
    extra: u64,
) -> u64 {
    let rt = unsafe { active_rt() };
    let args = unsafe { std::slice::from_raw_parts(args_ptr, arity as usize) };
    let op: Intrinsic = unsafe { std::mem::transmute(op_id as u16) };
    let origin = OriginId((op_id >> 32) as u32);
    let plan = match dispatch_intrinsic(rt, op, args, extra, origin) {
        Ok(val) => return val,
        Err(err) => rt.prepare_error_plan(err),
    };
    // Every Rust Drop value from `dispatch_intrinsic` and `err` has already been dropped!
    rt.exec_restore_plan(plan)
}

fn dispatch_intrinsic(
    rt: &mut NativeRuntime,
    op: Intrinsic,
    args: &[u64],
    extra: u64,
    origin: OriginId,
) -> Result<u64, RuntimeError> {
    use Intrinsic::*;
    use flisp_codegen::runtime_abi::{VIEW_FIRST, VIEW_RANGE, VIEW_SECOND};
    let out: u64 = match op {
        BufNewZeroed | BufNew => {
            let len = args[0] as usize;
            let stride = (extra & 0xFF) as usize;
            rt.check_packed_allocation(len, stride)?;
            let desc = native_buffer_descriptor(extra);
            if op == BufNewZeroed || args[1] == 0 {
                rt.alloc_var_rooted(desc, len, origin, &mut []).0 as u64
            } else {
                let is_ref = desc == BuiltInDescs::BUF_REF;
                let mut reference = HeapRef(args[1] as usize);
                let roots = if is_ref { std::slice::from_mut(&mut reference) } else { &mut [] };
                let buf = unsafe { rt.alloc_uninit_var_rooted(desc, len, origin, roots) };
                let value = if is_ref { reference.0 as u64 } else { args[1] };
                unsafe { fill_packed(buf.var_data_ptr(), len, stride, value) };
                buf.0 as u64
            }
        }
        BufAsSlice | BufAsReadSlice | FrozenAsReadSlice | SliceSub => {
            let stride = (extra & 0xff) as usize;
            let tag = match op {
                FrozenAsReadSlice => 27,
                SliceSub => extra >> VIEW_FIRST,
                _ => 26,
            };
            let view = rt.packed_view(args[0], tag)?.window(&args[1..], stride)?;
            rt.alloc_native_slice(view, stride, origin)
        }
        SliceCopy | SliceFill if extra < 0x100 => {
            let dst = unsafe { &*(args[0] as *const NativeSliceObj) };
            let stride = extra as usize;
            if op == SliceCopy {
                let src = unsafe { &*(args[1] as *const NativeSliceObj) };
                unsafe { move_elements(src.data_ptr, src.len, dst.data_ptr, dst.len, stride)? };
            } else {
                unsafe { fill_packed(dst.data_ptr, dst.len, stride, args[1]) };
            }
            0
        }
        SliceCopy | SliceFill | StructuralEq if op != StructuralEq || (0x1_0000..=0xffff_ffff).contains(&extra) => {
            let layout = (op == StructuralEq).then(|| PackedEquality::decode(extra & 0xffff).unwrap());
            let stride = layout.as_ref().map_or((extra & 0xff) as usize, |p| p.stride);
            let mut ranges = &args[2..];
            let mut operand = |value, shift: u32| {
                let kind = (extra >> shift) & 0xff;
                let bounds = if kind & VIEW_RANGE != 0 {
                    let (bounds, rest) = ranges.split_at(2);
                    ranges = rest;
                    bounds
                } else { &[] };
                rt.packed_view(value, kind & !VIEW_RANGE)?.window(bounds, stride)
            };
            let dst = operand(args[0], VIEW_FIRST)?;
            let data = dst.data();
            if let Some(layout) = layout {
                let src = operand(args[1], VIEW_SECOND)?;
                return Ok((dst.len == src.len && NativeRuntime::packed_data_equal(layout, data, src.data(), dst.len)) as u64);
            }
            if op == SliceCopy {
                let src = operand(args[1], VIEW_SECOND)?;
                let from = src.data();
                unsafe { move_elements(from, src.len, data, dst.len, stride)? };
                if extra & (1 << 8) != 0 && from != data && src.len != 0 {
                    let slots = unsafe { std::slice::from_raw_parts(data.cast::<HeapRef>(), src.len) };
                    rt.heap.write_barrier_copy(dst.owner, src.owner, from as usize, slots);
                }
            } else {
                unsafe { fill_packed(data, dst.len, stride, args[1]) };
                if extra & (1 << 8) != 0 {
                    rt.heap.write_barrier_fill(dst.owner, HeapRef(args[1] as usize), data as usize, dst.len);
                }
            }
            0
        }
        StructuralEq if extra == 17 => rt.string_equal(args[0], args[1]) as u64,
        StructuralEq => (match PackedEquality::decode(extra) {
            Some(layout) => rt.packed_equal(layout, args[0], args[1]),
            None => rt.deep_equal(extra, args[0], args[1]),
        }) as u64,
        StrSlice | StrTrim | StrToBytes => {
            let tag = match op {
                StrSlice => extra | STRING_RANGE,
                StrTrim => extra | TRIM_STRING,
                _ => extra,
            };
            let source = rt.text_view(args[0], tag, &mut &args[1..])?;
            let desc = if op == StrToBytes { BuiltInDescs::BUF_U8 } else { BuiltInDescs::STRING };
            rt.copy_string_bytes(source, desc, origin).0 as u64
        }
        StrEq if extra == 0 => rt.string_equal(args[0], args[1]) as u64,
        StrEq if extra & 0xff == 0 && args[0] == 0 || extra >> 8 == 0 && args[1] == 0 => {
            let other = usize::from(extra & 0xff == 0);
            string_part(&rt.heap, &rt.const_strings, args[other], extra >> (other * 8), &mut &args[2..])?;
            0
        }
        StrEq | StrLt | StrContains | StrStartsWith | StrEndsWith | StrIndexOf => {
            let mut bounds = &args[2..];
            let (_, a) = string_part(&rt.heap, &rt.const_strings, args[0], extra, &mut bounds)?;
            let (_, b) = string_part(&rt.heap, &rt.const_strings, args[1], extra >> 8, &mut bounds)?;
            match op {
                StrEq => (a == b) as u64,
                StrLt => (a < b) as u64,
                StrStartsWith => a.starts_with(b) as u64,
                StrEndsWith => a.ends_with(b) as u64,
                StrContains | StrIndexOf if (1..=16).contains(&b.len()) => {
                    let hit = if b.len() == 1 {
                        find_ascii(a, b.as_bytes()[0])
                    } else {
                        find_short(a.as_bytes(), b.as_bytes())
                    };
                    if op == StrContains { hit.is_some() as u64 } else { hit.map_or(u64::MAX, |i| i as u64) }
                }
                StrContains => a.contains(b) as u64,
                StrIndexOf => a.find(b).map_or(u64::MAX, |i| i as u64),
                _ => unreachable!(),
            }
        }
        StrParseI64 | StrParseF64 => {
            let (_, s) = string_part(&rt.heap, &rt.const_strings, args[0], extra | TRIM_STRING, &mut &args[1..])?;
            if op == StrParseI64 {
                parse_signed_decimal(s)
                    .ok_or_else(|| RuntimeError::InvalidSyntax(format!("cannot parse `{s}` as I64")))? as u64
            } else {
                parse_short_float(s).or_else(|| s.parse().ok())
                    .ok_or_else(|| RuntimeError::InvalidSyntax(format!("cannot parse `{s}` as F64")))?.to_bits()
            }
        }
        StrCharCount | StrByteLen | StrByteAt | SymIntern => {
            let arity = if op == StrByteAt { 2 } else { 1 };
            let (_, s) = string_part(&rt.heap, &rt.const_strings, args[0], extra, &mut &args[arity..])?;
            match op {
                StrCharCount => s.chars().count() as u64,
                StrByteLen => s.len() as u64,
                StrByteAt => {
                    let index = args[1] as usize;
                    u64::from(*s.as_bytes().get(index).ok_or(RuntimeError::BoundsOutOfRange { index, len: s.len() })?)
                }
                SymIntern => rt.syms.intern(s).0 as u64,
                _ => unreachable!(),
            }
        }
        StrFromF64 => rt.string_from_scalar(args[0], 15, origin).0 as u64,
        StrFromBool => rt.string_from_scalar(args[0], 2, origin).0 as u64,
        StrFromChar => rt.string_from_scalar(args[0], 3, origin).0 as u64,
        SymName => {
            let id = SymbolId(args[0] as u32);
            rt.alloc_stored_string(StoredString::Symbol(id), origin).0 as u64
        }
        StrConcat => match args {
            &[a, b] if extra & !(POOL_STRING * 0x0101) == 0 => rt.concat_strings::<false>(a, b, extra, &[], origin)?,
            &[value, text] if matches!(extra, 7 | 12) => {
                rt.concat_scalar::<true>(HeapRef(text as usize), value, extra, true, origin)?
            }
            &[text, value] if matches!(extra, 0x700 | 0xc00) => {
                rt.concat_scalar::<true>(HeapRef(text as usize), value, extra >> 8, false, origin)?
            }
            &[value, text] if matches!(extra, 2 | 3 | 15) => {
                rt.concat_scalar::<false>(HeapRef(text as usize), value, extra, true, origin)?
            }
            &[text, value] if matches!(extra, 0x200 | 0x300 | 0xf00) => {
                rt.concat_scalar::<false>(HeapRef(text as usize), value, extra >> 8, false, origin)?
            }
            _ if extra & ((STRING_RANGE | TRIM_STRING) * 0x0101_0101_0101_0101) != 0 => {
                let ranges = (extra & (STRING_RANGE * 0x0101_0101_0101_0101)).count_ones() as usize;
                let (parts, bounds) = args.split_at(args.len() - ranges * 2);
                match parts {
                    &[a, b] if extra & !((POOL_STRING | STRING_RANGE | TRIM_STRING) * 0x0101) == 0 => {
                        rt.concat_strings::<true>(a, b, extra, bounds, origin)?
                    }
                    [_, _] => rt.concat_parts::<2, true>(parts, extra, bounds, origin)?,
                    _ => rt.concat_parts::<8, true>(parts, extra, bounds, origin)?,
                }
            }
            [_, _] => rt.concat_parts::<2, false>(args, extra, &[], origin)?,
            [_, _, _] => rt.concat_parts::<3, false>(args, extra, &[], origin)?,
            _ => rt.concat_parts::<8, false>(args, extra, &[], origin)?,
        }.0 as u64,
        StrFromBytes => rt.string_from_bytes(args, extra, origin)?.0 as u64,
        StrFromI64 | StrFromU64 => {
            let number = Decimal::new(args[0], op == StrFromI64);
            let result = unsafe { rt.alloc_uninit_var_rooted(BuiltInDescs::STRING, number.len(), origin, &mut []) };
            unsafe { number.write(result.var_data_ptr()) };
            result.0 as u64
        }
        _ => return dispatch_general_intrinsic(rt, op, args, extra, origin),
    };
    Ok(out)
}

fn dispatch_general_intrinsic(
    rt: &mut NativeRuntime,
    op: Intrinsic,
    args: &[u64],
    extra: u64,
    origin: OriginId,
) -> Result<u64, RuntimeError> {
    use Intrinsic::*;
    let out = match op {
        // ---- Mutable Cells ----
        CellNew => {
            let is_ref = extra != 0;
            let init = args[0];
            let mut tmp = if is_ref {
                [HeapRef(init as usize)]
            } else {
                [HeapRef::NULL]
            };
            let desc = if is_ref {
                BuiltInDescs::CELL_REF
            } else {
                BuiltInDescs::CELL_SCALAR
            };
            let cell = rt.alloc_fixed_rooted(desc, origin, &mut tmp);
            let final_v = if is_ref { tmp[0].0 as u64 } else { init };
            unsafe {
                *(cell.payload_ptr() as *mut u64) = final_v;
            }
            if is_ref {
                rt.heap.write_barrier(cell, tmp[0]);
            }
            cell.0 as u64
        }
        CellSet => {
            let cell = HeapRef(args[0] as usize);
            let val = args[1];
            unsafe {
                *(cell.payload_ptr() as *mut u64) = val;
            }
            if extra != 0 {
                rt.heap.write_barrier(cell, HeapRef(val as usize));
            }
            0
        }

        BufFreeze => {
            let mut source = [HeapRef(args[0] as usize)];
            let stride = (extra & 0xff) as usize;
            let tag = extra >> 8;
            let len = unsafe { source[0].read_var_len() };
            let backing = if matches!(tag, 1..=15) {
                let bytes = unsafe { std::slice::from_raw_parts(source[0].var_data_ptr(), len * stride) };
                FrozenBacking::Shared(Arc::new(SharedBuffer {
                    elem_stride: stride as u32, len, bytes: Arc::from(bytes),
                }))
            } else {
                let desc = header_desc_id(unsafe { source[0].read_header() });
                let owner = unsafe { rt.alloc_uninit_var_rooted(desc, len, origin, &mut source) };
                unsafe { std::ptr::copy_nonoverlapping(source[0].var_data_ptr(), owner.var_data_ptr(), len * stride); }
                FrozenBacking::Local(owner)
            };
            rt.store_frozen(backing, len, stride, tag)
        }

        // ---- Exact BigInt Arithmetic ----
        BigFromI64 => rt.push_bigint(BigInt::from_i64(args[0] as i64)),
        BigToI64 => {
            let b = rt
                .get_bigint(args[0])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?;
            match b.to_i64() {
                Some(v) => v as u64,
                None => return Err(RuntimeError::Arithmetic("BigInt out of I64 range".into())),
            }
        }
        BigToString => {
            let b = rt
                .get_bigint(args[0])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?;
            if let Some(value) = b.to_i128() {
                rt.alloc_string_rooted(value.format_into(&mut NumBuffer::new()), origin).0 as u64
            } else {
                rt.alloc_string_rooted(&b.to_str_radix(10), origin).0 as u64
            }
        }
        BigHash => {
            let b = rt
                .get_bigint(args[0])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?;
            let limbs = b.limbs();
            let mut n_u32 = limbs.len() * 2;
            while n_u32 > 0 {
                let w = limbs[(n_u32 - 1) / 2];
                let part = if (n_u32 - 1) % 2 == 0 { w as u32 } else { (w >> 32) as u32 };
                if part == 0 {
                    n_u32 -= 1;
                } else {
                    break;
                }
            }
            let sign: u64 = if b.is_negative() && n_u32 > 0 { 1 } else { 0 };
            let mut h: u64 = 0xcbf29ce484222325_u64;
            h = (h ^ sign).wrapping_mul(0x100000001b3_u64);
            for i in 0..n_u32 {
                let w = limbs[i / 2];
                let part = if i % 2 == 0 { w as u32 } else { (w >> 32) as u32 };
                h = (h ^ u64::from(part)).wrapping_mul(0x100000001b3_u64);
            }
            h ^= h >> 30;
            h = h.wrapping_mul(0xbf58476d1ce4e5b9_u64);
            h ^= h >> 27;
            h = h.wrapping_mul(0x94d049bb133111eb_u64);
            h ^= h >> 31;
            h
        }
        BigAdd | BigSub | BigMul | BigDiv | BigRem => {
            let a = rt
                .get_bigint(args[0])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?
                .clone();
            let b = rt
                .get_bigint(args[1])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?
                .clone();
            let res = match op {
                BigAdd => &a + &b,
                BigSub => &a - &b,
                BigMul => &a * &b,
                BigDiv => match a.div_rem(&b) {
                    Ok((q, _)) => q,
                    Err(_) => return Err(RuntimeError::Arithmetic("BigInt division by zero".into())),
                },
                BigRem => match a.div_rem(&b) {
                    Ok((_, r)) => r,
                    Err(_) => return Err(RuntimeError::Arithmetic("BigInt remainder by zero".into())),
                },
                _ => unreachable!(),
            };
            rt.push_bigint(res)
        }
        BigNeg => {
            let a = -rt
                .get_bigint(args[0])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?;
            rt.push_bigint(a)
        }
        BigPow => {
            let a = rt
                .get_bigint(args[0])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?
                .clone();
            let Ok(exp) = u32::try_from(args[1]) else {
                return Err(RuntimeError::Arithmetic("BigInt exponent out of range".into()));
            };
            let res = a.pow(exp);
            rt.push_bigint(res)
        }
        Eq | Ne | Lt | Le | Gt | Ge if extra == 16 => {
            let a = rt
                .get_bigint(args[0])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?;
            let b = rt
                .get_bigint(args[1])
                .ok_or_else(|| RuntimeError::TypeMismatch { expected: "BigInt".into(), found: "invalid handle".into() })?;
            let res = match op {
                Eq => a == b,
                Ne => a != b,
                Lt => a < b,
                Le => a <= b,
                Gt => a > b,
                Ge => a >= b,
                _ => unreachable!(),
            };
            res as u64
        }

        // ---- IEEE-754 Float Math & Conversions ----
        Fma => {
            if extra == 14 {
                exact_fma_f32(
                    f32::from_bits(args[0] as u32),
                    f32::from_bits(args[1] as u32),
                    f32::from_bits(args[2] as u32),
                )
                .to_bits() as u64
            } else {
                exact_fma_f64(
                    f64::from_bits(args[0]),
                    f64::from_bits(args[1]),
                    f64::from_bits(args[2]),
                )
                .to_bits()
            }
        }
        FAbs => {
            if extra == 14 {
                f32::from_bits(args[0] as u32).abs().to_bits() as u64
            } else {
                f64::from_bits(args[0]).abs().to_bits()
            }
        }
        FFloor => {
            if extra == 14 {
                f32::from_bits(args[0] as u32).floor().to_bits() as u64
            } else {
                f64::from_bits(args[0]).floor().to_bits()
            }
        }
        FCeil => {
            if extra == 14 {
                f32::from_bits(args[0] as u32).ceil().to_bits() as u64
            } else {
                f64::from_bits(args[0]).ceil().to_bits()
            }
        }
        FMin => {
            if extra == 14 {
                f32::from_bits(args[0] as u32).min(f32::from_bits(args[1] as u32)).to_bits() as u64
            } else {
                f64::from_bits(args[0]).min(f64::from_bits(args[1])).to_bits()
            }
        }
        FMax => {
            if extra == 14 {
                f32::from_bits(args[0] as u32).max(f32::from_bits(args[1] as u32)).to_bits() as u64
            } else {
                f64::from_bits(args[0]).max(f64::from_bits(args[1])).to_bits()
            }
        }
        FSin => {
            if extra == 14 {
                (exact_trig_f64(f32::from_bits(args[0] as u32) as f64, 0) as f32).to_bits() as u64
            } else {
                exact_trig_f64(f64::from_bits(args[0]), 0).to_bits()
            }
        }
        FCos => {
            if extra == 14 {
                (exact_trig_f64(f32::from_bits(args[0] as u32) as f64, 1) as f32).to_bits() as u64
            } else {
                exact_trig_f64(f64::from_bits(args[0]), 1).to_bits()
            }
        }
        FExp => {
            if extra == 14 {
                f32::from_bits(args[0] as u32).exp().to_bits() as u64
            } else {
                f64::from_bits(args[0]).exp().to_bits()
            }
        }
        FLog => {
            if extra == 14 {
                f32::from_bits(args[0] as u32).ln().to_bits() as u64
            } else {
                f64::from_bits(args[0]).ln().to_bits()
            }
        }
        IntToFloat => {
            let src_tag = extra >> 8;
            let dst_tag = extra & 0xFF;
            let f64_val = match src_tag {
                4 => (args[0] as i8) as f64,
                5 => (args[0] as i16) as f64,
                6 => (args[0] as i32) as f64,
                9 => (args[0] as u8) as f64,
                10 => (args[0] as u16) as f64,
                11 => (args[0] as u32) as f64,
                12 | 13 => args[0] as f64,
                _ => (args[0] as i64) as f64,
            };
            if dst_tag == 14 {
                (f64_val as f32).to_bits() as u64
            } else {
                f64_val.to_bits()
            }
        }
        FloatToInt => {
            let src_tag = extra >> 8;
            let dst_tag = extra & 0xFF;
            let v = if src_tag == 14 {
                f32::from_bits(args[0] as u32) as f64
            } else {
                f64::from_bits(args[0])
            };
            match dst_tag {
                4 => (v as i8 as i64) as u64,
                5 => (v as i16 as i64) as u64,
                6 => (v as i32 as i64) as u64,
                9 => (v as u8) as u64,
                10 => (v as u16) as u64,
                11 => (v as u32) as u64,
                12 | 13 => v as u64,
                _ => (v as i64) as u64,
            }
        }
        FloatCast => {
            let src_tag = extra >> 8;
            let dst_tag = extra & 0xFF;
            match (src_tag, dst_tag) {
                (14, 15) => (f32::from_bits(args[0] as u32) as f64).to_bits(),
                (15, 14) => (f64::from_bits(args[0]) as f32).to_bits() as u64,
                _ => args[0],
            }
        }
        U32ToChar => match char::from_u32(args[0] as u32) {
            Some(c) => c as u64,
            None => return Err(RuntimeError::Arithmetic("invalid Unicode scalar".into())),
        },

        // ---- Bitwise & Checked/Saturating Integer Ops ----
        Clz => match extra {
            4 | 9 => (args[0] as u8).leading_zeros() as u64,
            5 | 10 => (args[0] as u16).leading_zeros() as u64,
            6 | 11 => (args[0] as u32).leading_zeros() as u64,
            _ => args[0].leading_zeros() as u64,
        },
        Ctz => match extra {
            4 | 9 => (args[0] as u8).trailing_zeros() as u64,
            5 | 10 => (args[0] as u16).trailing_zeros() as u64,
            6 | 11 => (args[0] as u32).trailing_zeros() as u64,
            _ => args[0].trailing_zeros() as u64,
        },
        Popcnt => match extra {
            4 | 9 => (args[0] as u8).count_ones() as u64,
            5 | 10 => (args[0] as u16).count_ones() as u64,
            6 | 11 => (args[0] as u32).count_ones() as u64,
            _ => args[0].count_ones() as u64,
        },
        Rotl | Rotr => {
            let left = op == Rotl;
            let k = args[1] as u32;
            match extra {
                4 | 9 => {
                    let v = args[0] as u8;
                    let r = if left { v.rotate_left(k) } else { v.rotate_right(k) };
                    if extra == 4 { (r as i8 as i64) as u64 } else { r as u64 }
                }
                5 | 10 => {
                    let v = args[0] as u16;
                    let r = if left { v.rotate_left(k) } else { v.rotate_right(k) };
                    if extra == 5 { (r as i16 as i64) as u64 } else { r as u64 }
                }
                6 | 11 => {
                    let v = args[0] as u32;
                    let r = if left { v.rotate_left(k) } else { v.rotate_right(k) };
                    if extra == 6 { (r as i32 as i64) as u64 } else { r as u64 }
                }
                _ => if left { args[0].rotate_left(k) } else { args[0].rotate_right(k) },
            }
        }
        SaturatingAdd | SaturatingSub | SaturatingMul => match (op, extra) {
            (SaturatingAdd, 4) => ((args[0] as i8).saturating_add(args[1] as i8) as i64) as u64,
            (SaturatingSub, 4) => ((args[0] as i8).saturating_sub(args[1] as i8) as i64) as u64,
            (SaturatingMul, 4) => ((args[0] as i8).saturating_mul(args[1] as i8) as i64) as u64,
            (SaturatingAdd, 5) => ((args[0] as i16).saturating_add(args[1] as i16) as i64) as u64,
            (SaturatingSub, 5) => ((args[0] as i16).saturating_sub(args[1] as i16) as i64) as u64,
            (SaturatingMul, 5) => ((args[0] as i16).saturating_mul(args[1] as i16) as i64) as u64,
            (SaturatingAdd, 6) => ((args[0] as i32).saturating_add(args[1] as i32) as i64) as u64,
            (SaturatingSub, 6) => ((args[0] as i32).saturating_sub(args[1] as i32) as i64) as u64,
            (SaturatingMul, 6) => ((args[0] as i32).saturating_mul(args[1] as i32) as i64) as u64,
            (SaturatingAdd, 9) => (args[0] as u8).saturating_add(args[1] as u8) as u64,
            (SaturatingSub, 9) => (args[0] as u8).saturating_sub(args[1] as u8) as u64,
            (SaturatingMul, 9) => (args[0] as u8).saturating_mul(args[1] as u8) as u64,
            (SaturatingAdd, 10) => (args[0] as u16).saturating_add(args[1] as u16) as u64,
            (SaturatingSub, 10) => (args[0] as u16).saturating_sub(args[1] as u16) as u64,
            (SaturatingMul, 10) => (args[0] as u16).saturating_mul(args[1] as u16) as u64,
            (SaturatingAdd, 11) => (args[0] as u32).saturating_add(args[1] as u32) as u64,
            (SaturatingSub, 11) => (args[0] as u32).saturating_sub(args[1] as u32) as u64,
            (SaturatingMul, 11) => (args[0] as u32).saturating_mul(args[1] as u32) as u64,
            (SaturatingAdd, 12 | 13) => args[0].saturating_add(args[1]),
            (SaturatingSub, 12 | 13) => args[0].saturating_sub(args[1]),
            (SaturatingMul, 12 | 13) => args[0].saturating_mul(args[1]),
            (SaturatingAdd, _) => (args[0] as i64).saturating_add(args[1] as i64) as u64,
            (SaturatingSub, _) => (args[0] as i64).saturating_sub(args[1] as i64) as u64,
            (SaturatingMul, _) => (args[0] as i64).saturating_mul(args[1] as i64) as u64,
            _ => unreachable!(),
        },
        CheckedAdd | CheckedSub | CheckedMul => {
            let res: Option<u64> = match (op, extra) {
                (CheckedAdd, 4) => (args[0] as i8).checked_add(args[1] as i8).map(|v| (v as i64) as u64),
                (CheckedSub, 4) => (args[0] as i8).checked_sub(args[1] as i8).map(|v| (v as i64) as u64),
                (CheckedMul, 4) => (args[0] as i8).checked_mul(args[1] as i8).map(|v| (v as i64) as u64),
                (CheckedAdd, 5) => (args[0] as i16).checked_add(args[1] as i16).map(|v| (v as i64) as u64),
                (CheckedSub, 5) => (args[0] as i16).checked_sub(args[1] as i16).map(|v| (v as i64) as u64),
                (CheckedMul, 5) => (args[0] as i16).checked_mul(args[1] as i16).map(|v| (v as i64) as u64),
                (CheckedAdd, 6) => (args[0] as i32).checked_add(args[1] as i32).map(|v| (v as i64) as u64),
                (CheckedSub, 6) => (args[0] as i32).checked_sub(args[1] as i32).map(|v| (v as i64) as u64),
                (CheckedMul, 6) => (args[0] as i32).checked_mul(args[1] as i32).map(|v| (v as i64) as u64),
                (CheckedAdd, 9) => (args[0] as u8).checked_add(args[1] as u8).map(u64::from),
                (CheckedSub, 9) => (args[0] as u8).checked_sub(args[1] as u8).map(u64::from),
                (CheckedMul, 9) => (args[0] as u8).checked_mul(args[1] as u8).map(u64::from),
                (CheckedAdd, 10) => (args[0] as u16).checked_add(args[1] as u16).map(u64::from),
                (CheckedSub, 10) => (args[0] as u16).checked_sub(args[1] as u16).map(u64::from),
                (CheckedMul, 10) => (args[0] as u16).checked_mul(args[1] as u16).map(u64::from),
                (CheckedAdd, 11) => (args[0] as u32).checked_add(args[1] as u32).map(u64::from),
                (CheckedSub, 11) => (args[0] as u32).checked_sub(args[1] as u32).map(u64::from),
                (CheckedMul, 11) => (args[0] as u32).checked_mul(args[1] as u32).map(u64::from),
                (CheckedAdd, 12 | 13) => args[0].checked_add(args[1]),
                (CheckedSub, 12 | 13) => args[0].checked_sub(args[1]),
                (CheckedMul, 12 | 13) => args[0].checked_mul(args[1]),
                (CheckedAdd, _) => (args[0] as i64).checked_add(args[1] as i64).map(|v| v as u64),
                (CheckedSub, _) => (args[0] as i64).checked_sub(args[1] as i64).map(|v| v as u64),
                (CheckedMul, _) => (args[0] as i64).checked_mul(args[1] as i64).map(|v| v as u64),
                _ => unreachable!(),
            };
            rt.alloc_native_option(res.map(|v| (v, 0)), origin)
        }

        // ---- Identity & True Deep Structural Equality ----
        Identical => (args[0] == args[1]) as u64,
        IdentityHash => rt.heap.identity_hash(HeapRef(args[0] as usize)),
        AnyTypeName => {
            let hr = HeapRef(args[0] as usize);
            let tag = if hr.is_null() {
                1
            } else {
                unsafe { *(hr.payload_ptr() as *const u64) }
            };
            let name = rt.type_tag_name(tag);
            rt.alloc_string_rooted(&name, origin).0 as u64
        }

        // ---- Reflection, Environments & 100%-Native `eval`! ----
        EvalCapture => rt
            .get_env(args[0])
            .ok_or_else(|| RuntimeError::TypeMismatch { expected: "Environment".into(), found: "invalid handle".into() })?
            .entries
            .get(args[1] as usize)
            .ok_or_else(|| RuntimeError::BoundsOutOfRange {
                index: args[1] as usize,
                len: rt.get_env(args[0]).map_or(0, |e| e.entries.len()),
            })?
            .value,
        MakeEnv => rt.push_env(NativeEnv { entries: vec![] }),
        EnvDefine => {
            let sym = SymbolId(args[1] as u32);
            let val = args[2];
            if let Some(env) = rt.get_env_mut(args[0]) {
                env.entries.push(NativeEnvEntry {
                    binding_id: BindingId(0),
                    symbol_id: sym,
                    ty: Type::Any,
                    value: val,
                });
            }
            0
        }
        EnvLookup => {
            let sym = SymbolId(args[1] as u32);
            if let Some(env) = rt.get_env(args[0]) {
                if let Some(e) = env.entries.iter().rev().find(|e| e.symbol_id == sym) {
                    let val = e.value;
                    if e.ty == Type::Any {
                        return Ok(val);
                    }
                    let tag = rt.shared.type_tags.lock().unwrap().tag(&e.ty);
                    return Ok(rt.box_value(tag, val, origin));
                }
            }
            let name = rt.syms.resolve(sym).to_owned();
            return Err(RuntimeError::UnboundName(name));
        }
        SyntaxToDatum => {
            let d = rt
                .get_syntax(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
                .to_datum();
            rt.push_datum(d)
        }
        DatumToSyntax => {
            let context = rt
                .get_syntax(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
                .clone();
            let datum = rt
                .get_datum(args[1])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid datum handle".into()))?
                .clone();
            rt.push_syntax(Syntax::from_datum(&datum, &context))
        }
        DatumCons => {
            let head = rt
                .get_datum(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid datum handle".into()))?
                .clone();
            let tail = rt
                .get_datum(args[1])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid datum handle".into()))?
                .clone();
            rt.push_datum(Datum::Pair(Arc::new(head), Arc::new(tail)))
        }
        DatumAppend => {
            fn append_datum(a: &Datum, b: Datum) -> Datum {
                match a {
                    Datum::Nil => b,
                    Datum::Pair(h, t) => Datum::Pair(h.clone(), Arc::new(append_datum(t, b))),
                    other => Datum::Pair(Arc::new(other.clone()), Arc::new(b)),
                }
            }
            let a = rt
                .get_datum(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid datum handle".into()))?
                .clone();
            let b = rt
                .get_datum(args[1])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid datum handle".into()))?
                .clone();
            rt.push_datum(append_datum(&a, b))
        }
        SyntaxCons => {
            let head = rt
                .get_syntax(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
                .clone();
            let tail = rt
                .get_syntax(args[1])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
                .clone();
            let mut items = vec![head];
            match tail.kind() {
                SyntaxKind::List(xs) => items.extend(xs.iter().cloned()),
                SyntaxKind::Nil => {}
                _ => {
                    let s = Syntax::new(
                        SyntaxKind::DottedList(Arc::from(items), tail.clone()),
                        tail.span(),
                        tail.origin(),
                        tail.scopes().clone(),
                    );
                    return Ok(rt.push_syntax(s));
                }
            }
            rt.push_syntax(Syntax::list(items, tail.span(), tail.origin(), tail.scopes().clone()))
        }
        SyntaxAppend => {
            let a = rt
                .get_syntax(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
                .clone();
            let b = rt
                .get_syntax(args[1])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
                .clone();
            let mut items = Vec::new();
            match a.kind() {
                SyntaxKind::List(xs) => items.extend(xs.iter().cloned()),
                SyntaxKind::Nil => {}
                _ => items.push(a),
            }
            match b.kind() {
                SyntaxKind::List(xs) => items.extend(xs.iter().cloned()),
                SyntaxKind::Nil => {}
                _ => {
                    let s = Syntax::new(
                        SyntaxKind::DottedList(Arc::from(items), b.clone()),
                        b.span(),
                        b.origin(),
                        b.scopes().clone(),
                    );
                    return Ok(rt.push_syntax(s));
                }
            }
            rt.push_syntax(Syntax::list(items, b.span(), b.origin(), b.scopes().clone()))
        }
        SyntaxIsIdent => {
            rt.get_syntax(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
                .is_identifier() as u64
        }
        FreeIdentEq | BoundIdentEq => {
            let a = rt
                .get_syntax(args[0])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?;
            let b = rt
                .get_syntax(args[1])
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?;
            if op == FreeIdentEq {
                a.free_identifier_eq(b) as u64
            } else {
                a.bound_identifier_eq(b) as u64
            }
        }

        // ---- Multi-Core Structured Concurrency & Channels ----
        ChanNew => {
            let cap = if !args.is_empty() { args[0] as usize } else { 0 };
            let id = rt.shared.alloc_handle();
            rt.shared
                .channels
                .lock()
                .unwrap()
                .insert(id, Arc::new(NativeChan::new(cap)));
            id
        }
        ChanSend => {
            let id = args[0];
            let chan = rt.shared.channels.lock().unwrap().get(&id).cloned();
            let Some(chan) = chan else {
                return Err(RuntimeError::ChannelClosed);
            };
            let sval = rt.serialize_sendable(args[1], extra)?;
            chan.send(sval, rt.cancel_flag.as_deref())?;
            0
        }
        ChanRecv => {
            let id = args[0];
            let chan = rt.shared.channels.lock().unwrap().get(&id).cloned();
            let Some(chan) = chan else {
                return Err(RuntimeError::ChannelClosed);
            };
            let result = chan.recv(rt.cancel_flag.as_deref());
            if chan.is_closed_and_empty() {
                rt.shared.channels.lock().unwrap().remove(&id);
            }
            let sval = result?;
            rt.materialize_sendable(&sval, origin)
        }
        ChanTryRecv => {
            let id = args[0];
            let chan = rt.shared.channels.lock().unwrap().get(&id).cloned();
            let popped = chan.as_ref().and_then(|c| c.try_recv());
            if let Some(ref c) = chan
                && c.is_closed_and_empty()
            {
                rt.shared.channels.lock().unwrap().remove(&id);
            }
            match popped {
                Some(sval) => {
                    let raw = rt.materialize_sendable(&sval, origin);
                    let tag = match &sval {
                        SendableVal::Scalar { tag, .. } if *tag != 0 => *tag,
                        SendableVal::String(_) => 17,
                        SendableVal::BigInt(_) => 16,
                        SendableVal::Symbol(_) => 18,
                        SendableVal::FrozenBuffer { .. } | SendableVal::FrozenValues { .. } => 27,
                        SendableVal::AnyBox { .. } => return Ok(raw),
                        SendableVal::Graph { nodes, root }
                            if matches!(nodes.get(*root), Some(SendableVal::AnyBox { .. })) =>
                        {
                            return Ok(raw)
                        }
                        _ => extra,
                    };
                    rt.box_value(tag, raw, origin)
                }
                None => rt.box_value(1 /* Unit */, 0, origin),
            }
        }
        ChanClose => {
            let id = args[0];
            let mut chans = rt.shared.channels.lock().unwrap();
            if let Some(chan) = chans.get(&id).cloned()
                && chan.close()
            {
                chans.remove(&id);
            }
            0
        }
        ScopeEnter => rt.enter_task_scope(),
        ScopeExitNormal => {
            let id = args[0];
            if !rt.task_scopes.contains_key(&id) {
                // Already cancelled and joined on a CPS continuation exit out of the scope.
                return Ok(0);
            }
            let extent = rt.extents.pop().expect("scope exit without an active extent");
            assert!(
                matches!(extent.kind, ExtentKind::TaskScope(active) if active == id),
                "task scopes must close in extent order"
            );
            rt.close_task_scope(id, false)?;
            0
        }
        ScopeExitCancel => {
            let id = args[0];
            if !rt.task_scopes.contains_key(&id) {
                return Ok(0);
            }
            if let Some(pos) = rt
                .extents
                .iter()
                .rposition(|e| matches!(e.kind, ExtentKind::TaskScope(active) if active == id))
            {
                rt.extents.remove(pos);
            }
            let _ = rt.close_task_scope(id, true);
            0
        }
        ScopeCancel | ScopeCancelled => match rt.task_scope(args[0]) {
            Ok(handle) if op == ScopeCancel => {
                handle.scope.cancel();
                0
            }
            Ok(handle) => handle.scope.state.lock().unwrap().cancelled as u64,
            Err(err) => return Err(err),
        },
        SpawnTask | SpawnIsolate | ScopeSpawn => {
            let (scope, closure) = if op == ScopeSpawn {
                (Some(args[0]), args[1])
            } else {
                (None, args[0])
            };
            rt.spawn_native_task(closure, extra, scope)?
        }
        TaskAwait => {
            let id = args[0];
            let handle = rt.shared.tasks.lock().unwrap().get(&id).cloned();
            let Some(handle) = handle else {
                return Err(RuntimeError::Internal("invalid task handle".into()));
            };
            let result = handle.await_result(rt.cancel_flag.as_deref());
            if !rt.stream_stdout {
                rt.stdout.extend(handle.take_stdout());
            }
            drop(handle);
            let sval = result?;
            rt.materialize_sendable(&sval, origin)
        }
        TaskCancel => {
            let id = args[0];
            let handle = rt.shared.tasks.lock().unwrap().get(&id).cloned();
            if let Some(handle) = handle {
                handle.cancelled.cancel();
            }
            0
        }
        CheckCancelled => {
            if rt.cancel_flag.as_ref().is_some_and(|f| f.is_cancelled()) {
                return Err(RuntimeError::Cancelled);
            }
            0
        }
        TaskYield => {
            std::thread::yield_now();
            if rt.cancel_flag.as_ref().is_some_and(|f| f.is_cancelled()) {
                return Err(RuntimeError::Cancelled);
            }
            0
        }
        SleepMs => {
            let duration = Duration::from_millis(args[0]);
            if let Some(cancel) = &rt.cancel_flag {
                cancel.sleep(duration)?;
            } else {
                std::thread::sleep(duration);
            }
            0
        }

        // ---- OS I/O, Streaming Stdout/Stderr, Stdin, Args, Env, Filesystem, Process & TCP ----
        Print | Println | Eprint | Eprintln => {
            let suffix = if matches!(op, Println | Eprintln) { "\n" } else { "" };
            let text = match rt.decode_tagged(extra, args[0]) {
                Value::String(hr) => std::borrow::Cow::Borrowed(rt.heap.read_string(hr)),
                other => std::borrow::Cow::Owned(other.display(&rt.heap, &rt.syms)),
            };
            if matches!(op, Eprint | Eprintln) {
                eprint!("{text}{suffix}");
                let _ = std::io::stderr().flush();
            } else if rt.stream_stdout {
                print!("{text}{suffix}");
                let _ = std::io::stdout().flush();
            } else {
                let mut output = match text {
                    std::borrow::Cow::Borrowed(s) => {
                        let mut out = String::with_capacity(s.len() + suffix.len());
                        out.push_str(s);
                        out
                    }
                    std::borrow::Cow::Owned(s) => s,
                };
                output.push_str(suffix);
                rt.stdout.push(output);
            }
            0
        }
        FlushStdout => {
            let _ = std::io::stdout().flush();
            0
        }
        ReadLine => {
            let mut line = String::new();
            match std::io::stdin().lock().read_line(&mut line) {
                Ok(_) => {
                    while line.ends_with('\n') || line.ends_with('\r') {
                        line.pop();
                    }
                    rt.alloc_string_rooted(&line, origin).0 as u64
                }
                Err(e) => return Err(RuntimeError::Io(format!("read-line: {e}"))),
            }
        }
        StdinReadAll => {
            let mut buf = String::new();
            match std::io::stdin().read_to_string(&mut buf) {
                Ok(_) => rt.alloc_string_rooted(&buf, origin).0 as u64,
                Err(e) => return Err(RuntimeError::Io(format!("stdin-read-all: {e}"))),
            }
        }
        ArgsCount => rt.argv.len() as u64,
        ArgsGet => {
            let idx = args[0] as usize;
            if idx >= rt.argv.len() {
                return Err(RuntimeError::BoundsOutOfRange {
                    index: idx,
                    len: rt.argv.len(),
                });
            }
            rt.alloc_stored_string(StoredString::Argument(idx), origin).0 as u64
        }
        EnvGet => {
            let key = rt.heap.read_string(HeapRef(args[0] as usize));
            let val = {
                let _guard = ENV_LOCK.read().unwrap_or_else(|e| e.into_inner());
                std::env::var(key).unwrap_or_default()
            };
            rt.alloc_string_rooted(&val, origin).0 as u64
        }
        EnvHas => {
            let key = rt.heap.read_string(HeapRef(args[0] as usize));
            let _guard = ENV_LOCK.read().unwrap_or_else(|e| e.into_inner());
            std::env::var_os(key).is_some() as u64
        }
        EnvSet => {
            let key = rt.heap.read_string(HeapRef(args[0] as usize));
            let val = rt.heap.read_string(HeapRef(args[1] as usize));
            if key.is_empty() || key.contains('=') || key.contains('\0') || val.contains('\0') {
                return Err(RuntimeError::Io("env-set!: invalid environment variable name or value".into()));
            }
            let _guard = ENV_LOCK.write().unwrap_or_else(|e| e.into_inner());
            unsafe {
                std::env::set_var(key, val);
            }
            0
        }
        ProcessExit => {
            std::process::exit(args[0] as i32);
        }
        ProcRun => {
            let cmd = rt.heap.read_string(HeapRef(args[0] as usize));
            let out = {
                let _guard = ENV_LOCK.read().unwrap_or_else(|e| e.into_inner());
                if cfg!(windows) {
                    Command::new("cmd").args(["/C", cmd]).output()
                } else {
                    Command::new("sh").args(["-c", cmd]).output()
                }
            };
            match out {
                Ok(o) => {
                    if o.status.success() {
                        let s = String::from_utf8_lossy(&o.stdout);
                        rt.alloc_string_rooted(&s, origin).0 as u64
                    } else {
                        let err = String::from_utf8_lossy(&o.stderr);
                        return Err(RuntimeError::Io(format!(
                            "process `{cmd}` exited with {:?}: {err}",
                            o.status.code()
                        )));
                    }
                }
                Err(e) => return Err(RuntimeError::Io(format!("process `{cmd}`: {e}"))),
            }
        }
        FileRead | FileReadBytes => {
            rt.read_file_packed(HeapRef(args[0] as usize), op == FileRead, origin)?.0 as u64
        }
        FileWrite => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            let content = rt.heap.read_string(HeapRef(args[1] as usize));
            if let Err(e) = std::fs::write(path, content) {
                return Err(RuntimeError::Io(format!("write `{path}`: {e}")));
            }
            0
        }
        FileAppend => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            let content = rt.heap.read_string(HeapRef(args[1] as usize));
            match std::fs::OpenOptions::new().create(true).append(true).open(path) {
                Ok(mut f) => {
                    if let Err(e) = f.write_all(content.as_bytes()) {
                        return Err(RuntimeError::Io(format!("append `{path}`: {e}")));
                    }
                }
                Err(e) => return Err(RuntimeError::Io(format!("append `{path}`: {e}"))),
            }
            0
        }
        FileExists => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            std::path::Path::new(path).exists() as u64
        }
        FileDelete => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            let p = std::path::Path::new(path);
            let res = if p.is_dir() {
                std::fs::remove_dir_all(p)
            } else {
                std::fs::remove_file(p)
            };
            if let Err(e) = res {
                return Err(RuntimeError::Io(format!("delete `{path}`: {e}")));
            }
            0
        }
        FileSize => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            match std::fs::metadata(path) {
                Ok(m) => m.len(),
                Err(e) => return Err(RuntimeError::Io(format!("stat `{path}`: {e}"))),
            }
        }
        FileWriteBytes => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            let view = rt.packed_view(args[1], extra)?.window(&args[2..], 1)?;
            if let Err(e) = std::fs::write(path, view.bytes()) {
                return Err(RuntimeError::Io(format!("write-bytes `{path}`: {e}")));
            }
            0
        }
        PublishArtifact => {
            use flisp_common::artifact_output::StagedArtifact;
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            let view = rt.packed_view(args[1], extra)?.window(&args[3..], 1)?;
            let result = StagedArtifact::write(std::path::Path::new(path), view.bytes(), args[2] != 0)
                .and_then(StagedArtifact::publish);
            if let Err(error) = result {
                return Err(RuntimeError::Io(error));
            }
            0
        }
        ResolveRegularFile => {
            let directory = rt.heap.read_string(HeapRef(args[0] as usize));
            let name = rt.heap.read_string(HeapRef(args[1] as usize));
            let path = std::path::Path::new(directory).join(name);
            match path.metadata() {
                Ok(metadata) if metadata.is_file() => {
                    match path.canonicalize() {
                        Ok(file) => match file.to_str() {
                            Some(text) => rt.alloc_string_rooted(text, origin).0 as u64,
                            None => return Err(RuntimeError::Io(format!("non-UTF-8 source path `{}`", file.display()))),
                        },
                        Err(error) => return Err(RuntimeError::Io(format!("resolve `{}`: {error}", path.display()))),
                    }
                }
                Ok(_) => rt.alloc_string_rooted("", origin).0 as u64,
                Err(error) if matches!(error.kind(), io::ErrorKind::NotFound | io::ErrorKind::NotADirectory) =>
                    rt.alloc_string_rooted("", origin).0 as u64,
                Err(error) => return Err(RuntimeError::Io(format!("stat `{}`: {error}", path.display()))),
            }
        }
        ExecutablePath => {
            match std::env::current_exe().and_then(std::fs::canonicalize) {
                Ok(path) => match path.to_str() {
                    Some(text) => rt.alloc_string_rooted(text, origin).0 as u64,
                    None => return Err(RuntimeError::Io(format!("non-UTF-8 executable path `{}`", path.display()))),
                },
                Err(error) => return Err(RuntimeError::Io(format!("resolve executable: {error}"))),
            }
        }
        NativeThreadSpawn
        | NativeThreadCancel
        | NativeThreadIsCancelled
        | NativeIsWorkerThread
        | NativeLockAcquire
        | NativeLockRelease
        | NativeChanUnlockWait
        | NativeChanNotify => 0,
        NativeThreadJoin
        | NativeIsolateExport
        | NativeIsolateImport
        | NativeRawAlloc
        | NativeRawLoad
        | NativeRawStore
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
            return Err(RuntimeError::Io("internal standalone native intrinsic called in hosted mode".into()));
        }
        DirList => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            let mut names = Vec::new();
            match std::fs::read_dir(path) {
                Ok(rd) => {
                    for entry in rd.flatten() {
                        names.push(entry.file_name().to_string_lossy().into_owned());
                    }
                    names.sort();
                }
                Err(e) => return Err(RuntimeError::Io(format!("dir-list `{path}`: {e}"))),
            }
            let base_tmp = rt.temp_roots.len();
            for n in &names {
                let sr = rt.alloc_string_rooted(n, origin);
                rt.temp_roots.push(sr);
            }
            let buf = rt.alloc_var_rooted(BuiltInDescs::BUF_REF, names.len(), origin, &mut []);
            unsafe {
                let p = buf.var_data_ptr() as *mut HeapRef;
                for i in 0..names.len() {
                    let sr = rt.temp_roots[base_tmp + i];
                    *p.add(i) = sr;
                    rt.heap.write_barrier(buf, sr);
                }
            }
            rt.temp_roots.truncate(base_tmp);
            buf.0 as u64
        }
        DirCreate => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            if let Err(e) = std::fs::create_dir_all(path) {
                return Err(RuntimeError::Io(format!("dir-create `{path}`: {e}")));
            }
            0
        }
        IsDir => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            std::path::Path::new(path).is_dir() as u64
        }
        IsFile => {
            let path = rt.heap.read_string(HeapRef(args[0] as usize));
            std::path::Path::new(path).is_file() as u64
        }
        Cwd => match std::env::current_dir() {
            Ok(p) => rt.alloc_string_rooted(&p.to_string_lossy(), origin).0 as u64,
            Err(e) => return Err(RuntimeError::Io(format!("cwd: {e}"))),
        },
        TcpListen => {
            let addr = rt.heap.read_string(HeapRef(args[0] as usize));
            match TcpListener::bind(addr) {
                Ok(l) => {
                    let id = rt.shared.alloc_handle();
                    rt.shared.tcp_listeners.lock().unwrap().insert(id, l);
                    id
                }
                Err(e) => return Err(RuntimeError::Io(format!("tcp-listen `{addr}`: {e}"))),
            }
        }
        TcpAccept => {
            let lid = args[0];
            let listener = rt.shared.tcp_listeners.lock().unwrap().get(&lid).and_then(|l| l.try_clone().ok());
            let Some(listener) = listener else {
                return Err(RuntimeError::Io("invalid tcp listener handle".into()));
            };
            match listener.accept() {
                Ok((stream, _)) => {
                    let sid = rt.shared.alloc_handle();
                    rt.shared.tcp_streams.lock().unwrap().insert(sid, stream);
                    sid
                }
                Err(e) => return Err(RuntimeError::Io(format!("tcp-accept: {e}"))),
            }
        }
        TcpConnect => {
            let addr = rt.heap.read_string(HeapRef(args[0] as usize));
            match TcpStream::connect(addr) {
                Ok(stream) => {
                    let sid = rt.shared.alloc_handle();
                    rt.shared.tcp_streams.lock().unwrap().insert(sid, stream);
                    sid
                }
                Err(e) => return Err(RuntimeError::Io(format!("tcp-connect `{addr}`: {e}"))),
            }
        }
        TcpRead => {
            let sid = args[0];
            let max_bytes = (args[1] as usize).clamp(1, 16 * 1024 * 1024);
            let stream_opt = rt
                .shared
                .tcp_streams
                .lock()
                .unwrap()
                .get(&sid)
                .and_then(|s| s.try_clone().ok());
            let Some(mut stream) = stream_opt else {
                return Err(RuntimeError::Io("invalid tcp stream handle".into()));
            };
            let mut buf = vec![0u8; max_bytes];
            match stream.read(&mut buf) {
                Ok(n) => {
                    let s = String::from_utf8_lossy(&buf[..n]);
                    rt.alloc_string_rooted(&s, origin).0 as u64
                }
                Err(e) => return Err(RuntimeError::Io(format!("tcp-read: {e}"))),
            }
        }
        TcpWrite => {
            let sid = args[0];
            let data = rt.heap.read_string(HeapRef(args[1] as usize)).as_bytes();
            let stream_opt = rt
                .shared
                .tcp_streams
                .lock()
                .unwrap()
                .get(&sid)
                .and_then(|s| s.try_clone().ok());
            let Some(mut stream) = stream_opt else {
                return Err(RuntimeError::Io("invalid tcp stream handle".into()));
            };
            match stream.write(data) {
                Ok(n) => n as u64,
                Err(e) => return Err(RuntimeError::Io(format!("tcp-write: {e}"))),
            }
        }
        HandleClose => {
            let id = args[0];
            rt.shared.tcp_streams.lock().unwrap().remove(&id);
            rt.shared.tcp_listeners.lock().unwrap().remove(&id);
            rt.shared.tasks.lock().unwrap().remove(&id);
            if let Some(ch) = rt.shared.channels.lock().unwrap().remove(&id) {
                ch.close();
            }
            0
        }
        ClockMonotonicNs => rt.monotonic_epoch.elapsed().as_nanos() as u64,
        ClockWallNs => SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0),
        EntropyU64 => os_entropy_u64()?,
        GcCollect => {
            rt.with_roots(&mut [], |heap, roots| heap.collect_major(roots));
            0
        }
        GcLiveBytes => {
            rt.heap.flush_allocations();
            rt.heap.stats.current_live_bytes as u64
        }
        V4U64Add | V4F64Add | V4F64Mul | V4F64Fma => {
            let mut roots = if op == V4F64Fma {
                [HeapRef(args[0] as usize), HeapRef(args[1] as usize), HeapRef(args[2] as usize)]
            } else {
                [HeapRef(args[0] as usize), HeapRef(args[1] as usize), HeapRef::NULL]
            };
            let desc = if op == V4U64Add {
                BuiltInDescs::BUF_U64
            } else {
                BuiltInDescs::BUF_F64
            };
            let out = unsafe { rt.alloc_uninit_var_rooted(desc, 4, origin, &mut roots) };
            unsafe {
                let a = roots[0].var_data_ptr() as *const u64;
                let b = roots[1].var_data_ptr() as *const u64;
                let d = out.var_data_ptr() as *mut u64;
                match op {
                    V4U64Add => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            use std::arch::x86_64::*;
                            let a0 = _mm_loadu_si128(a as *const __m128i);
                            let b0 = _mm_loadu_si128(b as *const __m128i);
                            let a1 = _mm_loadu_si128(a.add(2) as *const __m128i);
                            let b1 = _mm_loadu_si128(b.add(2) as *const __m128i);
                            _mm_storeu_si128(d as *mut __m128i, _mm_add_epi64(a0, b0));
                            _mm_storeu_si128(d.add(2) as *mut __m128i, _mm_add_epi64(a1, b1));
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        for i in 0..4 {
                            *d.add(i) = (*a.add(i)).wrapping_add(*b.add(i));
                        }
                    }
                    V4F64Add => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            use std::arch::x86_64::*;
                            let a0 = _mm_loadu_pd(a as *const f64);
                            let b0 = _mm_loadu_pd(b as *const f64);
                            let a1 = _mm_loadu_pd(a.add(2) as *const f64);
                            let b1 = _mm_loadu_pd(b.add(2) as *const f64);
                            _mm_storeu_pd(d as *mut f64, _mm_add_pd(a0, b0));
                            _mm_storeu_pd(d.add(2) as *mut f64, _mm_add_pd(a1, b1));
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        for i in 0..4 {
                            *d.add(i) = (f64::from_bits(*a.add(i)) + f64::from_bits(*b.add(i))).to_bits();
                        }
                    }
                    V4F64Mul => {
                        #[cfg(target_arch = "x86_64")]
                        {
                            use std::arch::x86_64::*;
                            let a0 = _mm_loadu_pd(a as *const f64);
                            let b0 = _mm_loadu_pd(b as *const f64);
                            let a1 = _mm_loadu_pd(a.add(2) as *const f64);
                            let b1 = _mm_loadu_pd(b.add(2) as *const f64);
                            _mm_storeu_pd(d as *mut f64, _mm_mul_pd(a0, b0));
                            _mm_storeu_pd(d.add(2) as *mut f64, _mm_mul_pd(a1, b1));
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        for i in 0..4 {
                            *d.add(i) = (f64::from_bits(*a.add(i)) * f64::from_bits(*b.add(i))).to_bits();
                        }
                    }
                    V4F64Fma => {
                        let c = roots[2].var_data_ptr() as *const u64;
                        #[cfg(target_arch = "x86_64")]
                        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                            #[target_feature(enable = "avx2,fma")]
                            unsafe fn avx2_fma4(a: *const f64, b: *const f64, c: *const f64, d: *mut f64) {
                                use std::arch::x86_64::*;
                                unsafe {
                                    let va = _mm256_loadu_pd(a);
                                    let vb = _mm256_loadu_pd(b);
                                    let vc = _mm256_loadu_pd(c);
                                    _mm256_storeu_pd(d, _mm256_fmadd_pd(va, vb, vc));
                                }
                            }
                            avx2_fma4(a as *const f64, b as *const f64, c as *const f64, d as *mut f64);
                        } else {
                            for i in 0..4 {
                                let av = f64::from_bits(*a.add(i));
                                let bv = f64::from_bits(*b.add(i));
                                let cv = f64::from_bits(*c.add(i));
                                *d.add(i) = exact_fma_f64(av, bv, cv).to_bits();
                            }
                        }
                        #[cfg(not(target_arch = "x86_64"))]
                        for i in 0..4 {
                            *d.add(i) = exact_fma_f64(
                                f64::from_bits(*a.add(i)),
                                f64::from_bits(*b.add(i)),
                                f64::from_bits(*c.add(i)),
                            )
                            .to_bits();
                        }
                    }
                    _ => unreachable!(),
                }
            }
            out.0 as u64
        }
        other => {
            return Err(RuntimeError::Internal(format!("unhandled hosted intrinsic `{other:?}`")));
        }
    };
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn hw_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    use std::arch::x86_64::{_mm_cvtsd_f64, _mm_fmadd_sd, _mm_set_sd};
    _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
unsafe fn hw_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    use std::arch::x86_64::{_mm_cvtss_f32, _mm_fmadd_ss, _mm_set_ss};
    _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c)))
}

fn exact_fma_f32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        return unsafe { hw_fma_f32(a, b, c) };
    }
    if c.is_infinite() && a.is_finite() && b.is_finite() {
        return c;
    }
    let (ad, bd, cd) = (f64::from(a), f64::from(b), f64::from(c));
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || ad == 0.0 || bd == 0.0 || cd == 0.0 {
        return (ad * bd + cd) as f32;
    }
    let p = ad * bd;
    let s = p + cd;
    let v = s - p;
    let t = (p - (s - v)) + (cd - v);
    let s_odd = if s != 0.0 && t != 0.0 && (s.to_bits() & 1) == 0 {
        let sb = s.to_bits();
        if (s > 0.0 && t > 0.0) || (s < 0.0 && t < 0.0) {
            f64::from_bits(sb + 1)
        } else {
            f64::from_bits(sb - 1)
        }
    } else {
        s
    };
    s_odd as f32
}

fn exact_fma_f64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("fma") {
        return unsafe { hw_fma_f64(a, b, c) };
    }
    if c.is_infinite() && a.is_finite() && b.is_finite() {
        return c;
    }
    if !a.is_finite() || !b.is_finite() || !c.is_finite() || a == 0.0 || b == 0.0 {
        return a * b + c;
    }
    if c == 0.0 {
        return a * b;
    }
    fn ldexp(mut v: f64, mut e: i64) -> f64 {
        while e > 1023 {
            v *= f64::from_bits(0x7FE0_0000_0000_0000);
            e -= 1023;
        }
        while e < -1022 {
            v *= f64::from_bits(0x0010_0000_0000_0000);
            e += 1022;
        }
        v * f64::from_bits(((e + 1023) as u64) << 52)
    }
    fn unbiased_exp(x: f64) -> i64 {
        let be = ((x.to_bits() >> 52) & 0x7FF) as i64;
        if be == 0 {
            let norm = x * f64::from_bits(0x4350_0000_0000_0000);
            (((norm.to_bits() >> 52) & 0x7FF) as i64) - 1077
        } else {
            be - 1023
        }
    }
    fn norm_mant(x: f64) -> f64 {
        let bits = x.to_bits();
        let nbits = if ((bits >> 52) & 0x7FF) == 0 {
            (x * f64::from_bits(0x4350_0000_0000_0000)).to_bits()
        } else {
            bits
        };
        f64::from_bits((nbits & 0x800F_FFFF_FFFF_FFFF) | 0x3FF0_0000_0000_0000)
    }
    let (ea, eb, ec) = (unbiased_exp(a), unbiased_exp(b), unbiased_exp(c));
    let p_exp = ea + eb;
    if ec > p_exp + 60 {
        return c;
    }
    let (am, bm) = (norm_mant(a), norm_mant(b));
    let split = 134_217_729.0_f64;
    let ca = split * am;
    let a_hi = ca - (ca - am);
    let a_lo = am - a_hi;
    let cb = split * bm;
    let b_hi = cb - (cb - bm);
    let b_lo = bm - b_hi;
    let p_hi = am * bm;
    let p_lo = (((a_hi * b_hi - p_hi) + a_hi * b_lo) + a_lo * b_hi) + a_lo * b_lo;
    let c_s = if ec < p_exp - 110 {
        let eps = f64::from_bits(0x3910_0000_0000_0000);
        if c < 0.0 { -eps } else { eps }
    } else {
        ldexp(c, -p_exp)
    };
    let s = p_hi + c_s;
    let v = s - p_hi;
    let t = (p_hi - (s - v)) + (c_s - v);
    let u = t + p_lo;
    let v2 = u - t;
    let w = (t - (u - v2)) + (p_lo - v2);
    let u_odd = if u != 0.0 && w != 0.0 && (u.to_bits() & 1) == 0 {
        let ub = u.to_bits();
        if (u > 0.0 && w > 0.0) || (u < 0.0 && w < 0.0) {
            f64::from_bits(ub + 1)
        } else {
            f64::from_bits(ub - 1)
        }
    } else {
        u
    };
    let r_hi = s + u_odd;
    if r_hi == 0.0 {
        return if w == 0.0 { 0.0 } else { ldexp(w, p_exp) };
    }
    let final_exp = unbiased_exp(r_hi) + p_exp;
    if (-1075..-1022).contains(&final_exp) {
        let r0 = s + u;
        let v0 = r0 - s;
        let e0 = (s - (r0 - v0)) + (u - v0);
        let ehi = e0 + w;
        let ve = ehi - e0;
        let elo = (e0 - (ehi - ve)) + (w - ve);
        let r1 = r0 + ehi;
        let v1 = r1 - r0;
        let d1 = (r0 - (r1 - v1)) + (ehi - v1);
        let sticky = if d1 != 0.0 { d1 } else { elo };
        let fe1 = unbiased_exp(r1) + p_exp;
        if fe1 >= -1022 {
            return ldexp(r1, p_exp);
        }
        if fe1 == -1023 {
            let rb = r1.to_bits();
            let sign = rb & 0x8000_0000_0000_0000;
            let sig53 = (rb & 0x000F_FFFF_FFFF_FFFF) | 0x0010_0000_0000_0000;
            let q0 = sig53 >> 1;
            let same_sign = (r1 > 0.0 && sticky > 0.0) || (r1 < 0.0 && sticky < 0.0);
            let inc = if (sig53 & 1) == 0 {
                0
            } else if sticky != 0.0 {
                u64::from(same_sign)
            } else {
                q0 & 1
            };
            return f64::from_bits(sign | (q0 + inc));
        }
        let r_odd = if sticky != 0.0 && (r1.to_bits() & 1) == 0 {
            let rb = r1.to_bits();
            if (r1 > 0.0 && sticky > 0.0) || (r1 < 0.0 && sticky < 0.0) {
                f64::from_bits(rb + 1)
            } else {
                f64::from_bits(rb - 1)
            }
        } else {
            r1
        };
        let fe_odd = unbiased_exp(r_odd) + p_exp;
        let r_norm = norm_mant(r_odd);
        let mid_scale = f64::from_bits(((fe_odd + 54 + 1023) as u64) << 52);
        let sub_scale = f64::from_bits(0x3C90_0000_0000_0000);
        return (r_norm * mid_scale) * sub_scale;
    }
    ldexp(r_hi, p_exp)
}

fn read_retry(reader: &mut impl Read, dst: &mut [u8]) -> io::Result<usize> {
    loop {
        match reader.read(dst) {
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            result => return result,
        }
    }
}

/// Read 64 bits of cryptographic entropy directly from the OS CSPRNG.
fn os_entropy_u64() -> Result<u64, RuntimeError> {
    let mut buf = [0u8; 8];
    #[cfg(windows)]
    {
        #[link(name = "bcrypt")]
        unsafe extern "system" {
            fn BCryptGenRandom(
                h_algorithm: *mut std::ffi::c_void,
                pb_buffer: *mut u8,
                cb_buffer: u32,
                dw_flags: u32,
            ) -> i32;
        }
        const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
        let status = unsafe {
            BCryptGenRandom(
                std::ptr::null_mut(),
                buf.as_mut_ptr(),
                buf.len() as u32,
                BCRYPT_USE_SYSTEM_PREFERRED_RNG,
            )
        };
        if status != 0 {
            return Err(RuntimeError::Io(format!(
                "BCryptGenRandom failed with NTSTATUS 0x{:08X}",
                status as u32
            )));
        }
        return Ok(u64::from_ne_bytes(buf));
    }
    #[cfg(unix)]
    {
        use std::io::Read;
        let mut f = std::fs::File::open("/dev/urandom")
            .map_err(|e| RuntimeError::Io(format!("failed to open /dev/urandom: {e}")))?;
        f.read_exact(&mut buf)
            .map_err(|e| RuntimeError::Io(format!("failed to read /dev/urandom: {e}")))?;
        return Ok(u64::from_ne_bytes(buf));
    }
    #[cfg(not(any(windows, unix)))]
    {
        Err(RuntimeError::Io("OS CSPRNG not available on this target".into()))
    }
}

/// Exact IEEE-754 sin (`q_off = 0`) / cos (`q_off = 1`) with Payne-Hanek range reduction
/// for `|x| >= 2^20` (avoids x87 `fsin`/`fcos` catastrophic breakdown on MinGW-w64).
fn exact_trig_f64(x: f64, q_off: i32) -> f64 {
    if !x.is_finite() {
        return f64::NAN;
    }
    let ax = x.abs();
    if ax < 1_048_576.0 {
        return if q_off == 0 { x.sin() } else { x.cos() };
    }
    const TWO_OVER_PI: [u32; 40] = [
        0xa2f9_836e, 0x4e44_1529, 0xfc27_57d1, 0xf534_ddc0, 0xdb62_9599, 0x3c43_9041, 0xfe51_63ab, 0xdebb_c561,
        0xb724_6e3a, 0x424d_d2e0, 0x0649_2eea, 0x09d1_921c, 0xfe1d_eb1c, 0xb129_a73e, 0xe882_35f5, 0x2ebb_4484,
        0xe99c_7026, 0xb45f_7e41, 0x3991_d639, 0x8353_39f4, 0x9c84_5f8b, 0xbdf9_283b, 0x1ff8_97ff, 0xde05_980f,
        0xef2f_118b, 0x5a0a_6d1f, 0x6d36_7ecf, 0x27cb_09b7, 0x4f46_3f66, 0x9e5f_ea2d, 0x7527_bac7, 0xebe5_f17b,
        0x3d07_39f7, 0x8a52_92ea, 0x6bfb_5fb1, 0x1f8d_5d08, 0x5603_3046, 0xfc7b_6bab, 0xf0cf_bc20, 0x9af4_361d,
    ];
    let bits = ax.to_bits();
    let be = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let m = (bits & 0x000F_FFFF_FFFF_FFFF) | 0x0010_0000_0000_0000;
    let m_lo = m & 0xFFFF_FFFF;
    let m_hi = m >> 32;
    let e = be - 52;
    let k0 = if e >= 2 { (e - 2) / 32 } else { 0 };
    let s = (k0 + 7) * 32 - e;
    let mut p = [0u64; 10];
    let add_limb = |p: &mut [u64; 10], mut pos: usize, mut c: u64| {
        while c != 0 && pos < 10 {
            let sum = p[pos] + c;
            p[pos] = sum & 0xFFFF_FFFF;
            c = sum >> 32;
            pos += 1;
        }
    };
    for j in 0..7usize {
        let w = TWO_OVER_PI[(k0 as usize) + (6 - j)] as u64;
        let p0 = w * m_lo;
        let p1 = w * m_hi;
        add_limb(&mut p, j, p0 & 0xFFFF_FFFF);
        add_limb(&mut p, j + 1, p0 >> 32);
        add_limb(&mut p, j + 1, p1 & 0xFFFF_FFFF);
        add_limb(&mut p, j + 2, p1 >> 32);
    }
    let u32_at = |bit_pos: i32| -> u64 {
        let wi = (bit_pos / 32) as usize;
        let bi = (bit_pos % 32) as u32;
        ((p[wi] | (p[wi + 1] << 32)) >> bi) & 0xFFFF_FFFF
    };
    let q_raw = (u32_at(s) & 3) as i32;
    let f128: u128 = ((u32_at(s - 32) as u128) << 96)
        | ((u32_at(s - 64) as u128) << 64)
        | ((u32_at(s - 96) as u128) << 32)
        | (u32_at(s - 128) as u128);
    let f_neg = f128 >= (1u128 << 127);
    let q1 = if f_neg { (q_raw + 1) & 3 } else { q_raw };
    let g128 = if f_neg { f128.wrapping_neg() } else { f128 };
    let r_mag = if g128 == 0 {
        0.0
    } else {
        let lz = g128.leading_zeros() as i32;
        let norm = g128 << lz;
        let top53 = (norm >> 75) as u64;
        let rem53 = ((norm >> 22) & ((1u128 << 53) - 1)) as u64;
        let f_hi = (top53 as f64) * 2.0f64.powi(-53 - lz);
        let f_lo = (rem53 as f64) * 2.0f64.powi(-106 - lz);
        let pio2_hi = f64::from_bits(0x3FF9_21FB_5444_2D18);
        let pio2_lo = f64::from_bits(0x3C91_A626_3314_5C07);
        f_hi * pio2_hi + (f_hi * pio2_lo + f_lo * pio2_hi)
    };
    let mut r = if f_neg { -r_mag } else { r_mag };
    let q = if x < 0.0 {
        r = -r;
        ((-q1) + q_off) & 3
    } else {
        (q1 + q_off) & 3
    };
    match q {
        0 => r.sin(),
        1 => r.cos(),
        2 => -r.sin(),
        _ => -r.cos(),
    }
}

fn packed_file_too_large() -> io::Error {
    io::Error::new(io::ErrorKind::OutOfMemory, "file exceeds the packed allocation size limit")
}

#[cfg(test)]
mod packed_sequence_tests {
    use super::*;

    fn run(rt: &mut NativeRuntime, op: Intrinsic, args: &[u64], extra: u64) -> u64 {
        dispatch_intrinsic(rt, op, args, extra, OriginId::DUMMY).unwrap()
    }

    #[test]
    fn short_moves_match_snapshot_semantics_at_every_overlap() {
        let original = std::array::from_fn::<_, 96, _>(|i| (i * 41) as u8);
        for n in 0..=40 {
            for offset in 0..=n + 1 {
                for (src, dst) in [(offset, 0), (0, offset)] {
                    let mut actual = original;
                    let mut expected = original;
                    expected[dst..dst + n].copy_from_slice(&original[src..src + n]);
                    let ptr = actual.as_mut_ptr();
                    unsafe { move_bytes(ptr.add(src), ptr.add(dst), n) };
                    assert_eq!(actual, expected, "{src} -> {dst}, len {n}");
                }
            }
        }
    }

    #[test]
    fn overlapping_subslices_preserve_patterns_and_reject_short_destinations_before_writing() {
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        for stride in [1, 2, 4, 8] {
            let pattern = 0x8877_6655_4433_2211u64;
            let buf = run(&mut rt, Intrinsic::BufNew, &[5, pattern], stride);
            let all = run(&mut rt, Intrinsic::BufAsSlice, &[buf], stride);
            let middle = run(&mut rt, Intrinsic::SliceSub, &[all, 1, 4], stride);
            let tail = run(&mut rt, Intrinsic::SliceSub, &[all, 2, 5], stride);
            run(&mut rt, Intrinsic::SliceFill, &[middle, u64::MAX], stride);
            run(&mut rt, Intrinsic::SliceCopy, &[middle, tail], stride);
            let err = dispatch_intrinsic(&mut rt, Intrinsic::SliceCopy, &[middle, all], stride, OriginId::DUMMY);
            assert!(matches!(err, Err(RuntimeError::BoundsOutOfRange { index: 5, len: 3 })));
            let width = stride as usize;
            let bytes = unsafe { std::slice::from_raw_parts(HeapRef(buf as usize).var_data_ptr(), 5 * width) };
            for (chunk, expected) in bytes.chunks_exact(width).zip([pattern, u64::MAX, u64::MAX, pattern, pattern]) {
                assert_eq!(chunk, &expected.to_le_bytes()[..width]);
            }
        }
    }

    #[test]
    fn frozen_reference_copy_tracks_old_destination_slots_and_nulls_across_gc() {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { los_threshold: 256, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        let layout = 8 | (1 << 8);
        let mut roots = [HeapRef(run(&mut rt, Intrinsic::BufNewZeroed, &[4096], layout) as usize)];
        rt.with_roots(&mut roots, |heap, roots| heap.collect_minor(roots));
        let text = rt.alloc_string_rooted("young", OriginId::DUMMY);
        let source = run(&mut rt, Intrinsic::BufNew, &[40, text.0 as u64], layout);
        unsafe { HeapRef(source as usize).var_data_ptr().cast::<HeapRef>().add(5).write(HeapRef::NULL) };
        let frozen = run(&mut rt, Intrinsic::BufFreeze, &[source], 8 | (17 << 8));
        let from = run(&mut rt, Intrinsic::FrozenAsReadSlice, &[frozen], 8);
        let all = run(&mut rt, Intrinsic::BufAsSlice, &[roots[0].0 as u64], 8);
        let dst = run(&mut rt, Intrinsic::SliceSub, &[all, 1021, 1063], 8);
        run(&mut rt, Intrinsic::SliceCopy, &[dst, from], layout);
        rt.with_roots(&mut roots, |heap, roots| heap.collect_minor(roots));
        let words = unsafe { std::slice::from_raw_parts(roots[0].var_data_ptr().cast::<u64>(), 4096) };
        assert_eq!(&words[1021..1061], rt.frozen_bufs[&frozen].local_words());
        assert_eq!((words[1020], words[1026], words[1061]), (0, 0, 0));
        assert!(rt.heap.contains_ptr(HeapRef(words[1060] as usize)));
        assert_eq!(rt.heap.read_string(HeapRef(words[1060] as usize)), "young");
        let empty = run(&mut rt, Intrinsic::BufNewZeroed, &[40], layout);
        let tag = rt.shared.type_tags.lock().unwrap().tag(&Type::Buffer(Box::new(Type::String)));
        assert!(!rt.deep_equal(tag, empty, rt.frozen_bufs[&frozen].owner().0 as u64));
    }

    #[test]
    fn bulk_cards_trace_only_young_destinations_after_overlapping_reference_copies() {
        for (src, dst, copied) in [(0, 996, 2019), (996, 0, 27)] {
            let mut rt = NativeRuntime::new(RuntimeConfig::default());
            let layout = 8 | (1 << 8);
            let mut roots = [HeapRef(run(&mut rt, Intrinsic::BufNewZeroed, &[2053], layout) as usize)];
            rt.with_roots(&mut roots, |heap, roots| heap.collect_minor(roots));
            let before = rt.heap.stats.remembered_buffer_slots;
            let all = run(&mut rt, Intrinsic::BufAsSlice, &[roots[0].0 as u64], 8);
            let seed = run(&mut rt, Intrinsic::SliceSub, &[all, 1023, 1025], 8);
            let from = run(&mut rt, Intrinsic::SliceSub, &[all, src, src + 1057], 8);
            let to = run(&mut rt, Intrinsic::SliceSub, &[all, dst, dst + 1057], 8);
            let young = rt.alloc_string_rooted("alias", OriginId::DUMMY);
            let hash = rt.heap.identity_hash(young);
            run(&mut rt, Intrinsic::SliceFill, &[seed, young.0 as u64], layout);
            run(&mut rt, Intrinsic::SliceCopy, &[to, from], layout);
            rt.with_roots(&mut roots, |heap, roots| heap.collect_minor(roots));
            assert_eq!(rt.heap.stats.write_barrier_hits, 1);
            assert_eq!(rt.heap.stats.remembered_buffer_slots - before, 3 * 16);
            let words = unsafe { std::slice::from_raw_parts(roots[0].var_data_ptr().cast::<HeapRef>(), 2053) };
            assert_eq!((words[1023], words[1024]), (HeapRef::NULL, HeapRef::NULL));
            assert_eq!(words[copied], words[copied + 1]);
            assert_ne!(words[copied], young);
            assert_eq!(rt.heap.identity_hash(words[copied]), hash);
            let before = rt.heap.stats.remembered_buffer_slots;
            rt.with_roots(&mut roots, |heap, roots| heap.collect_major(roots));
            assert_eq!(rt.heap.stats.remembered_buffer_slots - before, 16);
            let moved = unsafe { roots[0].var_data_ptr().cast::<HeapRef>().add(copied).read() };
            assert_eq!(rt.heap.read_string(moved), "alias");
        }
    }

    #[test]
    fn bulk_cards_skip_old_and_null_references_without_hiding_a_partial_tail() {
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        let layout = 8 | (1 << 8);
        let mut roots = [
            HeapRef(run(&mut rt, Intrinsic::BufNewZeroed, &[1029], layout) as usize),
            rt.alloc_string_rooted("old", OriginId::DUMMY),
        ];
        for _ in 0..3 {
            rt.with_roots(&mut roots, |heap, roots| heap.collect_minor(roots));
        }
        let all = run(&mut rt, Intrinsic::BufAsSlice, &[roots[0].0 as u64], 8);
        let dst = run(&mut rt, Intrinsic::SliceSub, &[all, 980, 1029], 8);
        let buf = run(&mut rt, Intrinsic::BufNew, &[49, roots[1].0 as u64], layout);
        let src = run(&mut rt, Intrinsic::BufAsReadSlice, &[buf], 8);
        let data = HeapRef(buf as usize).var_data_ptr().cast::<HeapRef>();
        unsafe { data.add(47).write(HeapRef::NULL) };
        run(&mut rt, Intrinsic::SliceFill, &[all, roots[1].0 as u64], layout);
        run(&mut rt, Intrinsic::SliceCopy, &[dst, src], layout);
        assert_eq!(rt.heap.stats.write_barrier_hits, 0);
        let young = rt.alloc_string_rooted("tail", OriginId::DUMMY);
        unsafe { data.add(48).write(young) };
        run(&mut rt, Intrinsic::SliceCopy, &[dst, src], layout);
        let before = rt.heap.stats.remembered_buffer_slots;
        rt.with_roots(&mut roots, |heap, roots| heap.collect_minor(roots));
        assert_eq!(rt.heap.stats.remembered_buffer_slots - before, 5);
        assert_eq!(rt.heap.stats.write_barrier_hits, 1);
        let data = roots[0].var_data_ptr().cast::<HeapRef>();
        assert_eq!(unsafe { data.add(1026).read() }, roots[1]);
        assert_eq!(unsafe { data.add(1027).read() }, HeapRef::NULL);
        assert_eq!(rt.heap.read_string(unsafe { data.add(1028).read() }), "tail");
    }

    #[test]
    fn floating_sequences_compare_numbers_even_for_aliases_and_unaligned_views() {
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        for (width, tag, stride, neg_zero, nan) in [
            (flisp_ir::FloatWidth::F32, 14, 4, u64::from((-0.0f32).to_bits()), u64::from(f32::NAN.to_bits())),
            (flisp_ir::FloatWidth::F64, 15, 8, (-0.0f64).to_bits(), f64::NAN.to_bits()),
        ] {
            let elem = Type::Float(width);
            let sequence = rt.shared.type_tags.lock().unwrap().tag(&Type::FrozenBuffer(Box::new(elem.clone())));
            let view = rt.shared.type_tags.lock().unwrap().tag(&Type::ReadSlice(Box::new(elem)));
            let mut freeze = |value| {
                let buf = run(&mut rt, Intrinsic::BufNew, &[1, value], stride | (1 << 9));
                run(&mut rt, Intrinsic::BufFreeze, &[buf], stride | (tag << 8))
            };
            let positive = freeze(0);
            let negative = freeze(neg_zero);
            let not_number = freeze(nan);
            assert!(rt.deep_equal(sequence, positive, negative));
            assert!(!rt.deep_equal(sequence, not_number, not_number));
            let mut storage = [0u64; 2];
            let ptr = unsafe { storage.as_mut_ptr().cast::<u8>().add(1) };
            let unaligned = PackedView { owner: HeapRef::NULL, external: ptr, byte_offset: 0, len: 1 };
            let raw = rt.alloc_native_slice(unaligned, stride as usize, OriginId::DUMMY);
            let read = run(&mut rt, Intrinsic::FrozenAsReadSlice, &[negative], stride);
            assert!(rt.deep_equal(view, raw, read));
            unsafe { ptr.cast::<u64>().write_unaligned(nan) };
            assert!(!rt.deep_equal(view, raw, raw));
        }
    }

    #[test]
    fn recursive_any_buffers_compare_beyond_back_edges() {
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        let tag = rt.shared.type_tags.lock().unwrap().tag(&Type::Buffer(Box::new(Type::Any)));
        let layout = 8 | (1 << 8);
        let mut cycle = || {
            let buf = run(&mut rt, Intrinsic::BufNewZeroed, &[2], layout);
            let sl = run(&mut rt, Intrinsic::BufAsSlice, &[buf], 8);
            let boxed = rt.box_value(tag, buf, OriginId::DUMMY);
            run(&mut rt, Intrinsic::SliceFill, &[sl, boxed], layout);
            (buf, sl)
        };
        let (left, _) = cycle();
        let (right, sl) = cycle();
        assert!(rt.deep_equal(tag, left, right));
        let last = run(&mut rt, Intrinsic::SliceSub, &[sl, 1, 2], 8);
        let boxed = rt.box_value(7, 42, OriginId::DUMMY);
        run(&mut rt, Intrinsic::SliceFill, &[last, boxed], layout);
        assert!(!rt.deep_equal(tag, left, right));
    }
}

#[cfg(test)]
mod packed_text_tests {
    use super::*;

    #[test]
    fn packed_search_checks_interiors_and_borrowed_lanes_in_match_order() {
        for key in ["aa", "λ", "\0a", "a\0a", "界", "aaba", "aaaba", "aaaaaa", "abλaba", "aaaaaaba"] {
            for len in 0..=49 {
                let mut text = "a".repeat(len);
                for at in 0..=len {
                    text.insert_str(at, key);
                    for end in text.char_indices().map(|(i, _)| i).chain([text.len()]) {
                        let input = &text[..end];
                        assert_eq!(find_short(input.as_bytes(), key.as_bytes()), input.find(key), "{input:?}, {key:?}");
                    }
                    text.replace_range(at..at + key.len(), "");
                }
            }
        }
        for text in ["aaaaba\x60bc\x60aaa", "aa\x60aab\x60ba", "aaaaaaaaaaaaaaa", "xababacaba\0"] {
            for key in ["aab", "aba", "aaa", "abac", "a\0"] {
                assert_eq!(find_short(text.as_bytes(), key.as_bytes()), text.find(key));
            }
        }
    }

    #[test]
    fn search_preserves_the_first_match_across_runs_and_dense_false_hits() {
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        let mut check = |pattern: &str, key: &str| {
            let prefix = pattern.repeat(128 / pattern.len());
            let input = format!("λ{prefix}{key}{key}");
            let key_arg = rt.alloc_string_rooted(key, OriginId::DUMMY).0 as u64;
            let text_arg = rt.const_strings.len() as u64;
            rt.const_strings.push(input);
            for start in 2..=33 {
                for end in 2 + prefix.len()..=2 + prefix.len() + 2 * key.len() {
                    let Some(text) = rt.const_strings[text_arg as usize].get(start..end) else { continue; };
                    let expected = text.find(key);
                    let args = [text_arg, key_arg, start as u64, end as u64];
                    let tag = POOL_STRING | STRING_RANGE;
                    let index = dispatch_intrinsic(&mut rt, Intrinsic::StrIndexOf, &args, tag, OriginId::DUMMY).unwrap();
                    let found = dispatch_intrinsic(&mut rt, Intrinsic::StrContains, &args, tag, OriginId::DUMMY).unwrap();
                    assert_eq!(index, expected.map_or(u64::MAX, |i| i as u64), "{key:?} {start}..{end}");
                    assert_eq!(found, expected.is_some() as u64, "{key:?} {start}..{end}");
                }
            }
        };
        for width in 2..=16 {
            let key = "a".repeat(width);
            check(&format!("{}b", &key[1..]), &key);
        }
        check("ab", "abaaabab");
        check("a", "abaaaaaaaaaaaaaa");
        check("λλ界", "λλλλ界");
    }

    #[test]
    fn ascii_search_keeps_the_first_hit_across_overlapping_words_and_utf8() {
        for byte in 0..=127u8 {
            for len in 0..=18 {
                let mut input = [byte ^ 1; 20];
                for pos in (0..=len).rev() {
                    input[pos + 1] = byte;
                    let text = std::str::from_utf8(&input[1..1 + len]).unwrap();
                    assert_eq!(find_ascii(text, byte), text.find(char::from(byte)));
                }
            }
        }
        for text in ["λ\0界\0λ", "界界λ\0λa", "λa界λ界λ界\0", "λλλλλλλλλ"] {
            for byte in [0, b'a', 127] {
                assert_eq!(find_ascii(text, byte), text.find(char::from(byte)));
            }
        }
    }

    #[test]
    fn short_ascii_checks_all_bytes_before_sealing() {
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        for len in 0..=33 {
            for bad in 0..=len {
                let mut input = [b'a'; 34];
                input[bad] = 0xff;
                let bytes = &input[..len];
                let source = runtime.alloc_var_rooted(BuiltInDescs::BUF_U8, len, OriginId::DUMMY, &mut []);
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), source.var_data_ptr(), len) };
                let take = 26 | flisp_codegen::runtime_abi::TAKE_BYTE_BUFFER;
                let output = runtime.string_from_bytes(&[source.0 as u64], take, OriginId::DUMMY).unwrap();
                let actual = unsafe { std::slice::from_raw_parts(output.var_data_ptr(), output.read_var_len()) };
                assert_eq!(actual, String::from_utf8_lossy(bytes).as_bytes(), "len={len}, bad={bad}");
                assert_eq!(header_desc_id(unsafe { output.read_header() }), BuiltInDescs::STRING);
            }
        }
    }

    #[test]
    fn display_handles_binary64_extremes_and_bigints_beyond_two_limbs() {
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        for value in [
            -0.0, 0.0, -1.0, 1.25, -0.000001, 0.00101, -12.000125, 0.1, 999999999.999999,
            9007199254740991.0, -9007199254740992.0, 9007199254740994.0, 0.1f64.next_up(),
            -f64::from_bits(1), f64::from_bits(2), f64::MIN_POSITIVE,
            f64::MAX, f64::MIN, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ] {
            let out = dispatch_intrinsic(&mut rt, Intrinsic::StrFromF64, &[value.to_bits()], 0, OriginId::DUMMY).unwrap();
            assert_eq!(rt.heap.read_string(HeapRef(out as usize)), value.to_string());
        }
        for n in [
            BigInt::zero(), BigInt::from_u64(u64::MAX), BigInt::from_i128(i128::MIN),
            BigInt::from_i128(i128::MAX), &BigInt::one() << 127, -(&BigInt::one() << 191),
        ] {
            let expected = n.to_string();
            let id = rt.push_bigint(n);
            let out = dispatch_intrinsic(&mut rt, Intrinsic::BigToString, &[id], 0, OriginId::DUMMY).unwrap();
            assert_eq!(rt.heap.read_string(HeapRef(out as usize)), expected);
        }
    }

    #[test]
    fn exact_decimal_scaling_matches_binary64_rounding_at_power_boundaries() {
        for coefficient in [
            "0", "-0.0", "1.", ".5", "-.001", "+125.5", "12345678.9", "999999999",
            "0.12345678901234", "-1234.5678901234", "9007199254740991", "9007199254740992", "9007199254740993",
        ] {
            for power in -25..=45 {
                let text = format!("{coefficient}E{power:+}");
                let parsed = parse_short_float(&text).or_else(|| text.parse().ok()).unwrap();
                assert_eq!(parsed.to_bits(), text.parse::<f64>().unwrap().to_bits(), "{text}");
            }
        }
    }

    #[test]
    fn decimal_products_match_binary64_across_normal_and_extreme_scales() {
        for text in [
            "1e-30", "-0e999", "-1e-999", "1e309", "5e-324", "-3e-324", "1234567890123456789e-106",
            "0.1234567890123456789e-10", "0.1234567890123456789e-100",
            "9007199254740993e-0000", "9999999999999999000000.000000000000000000000000000000e-00000008",
            "-000000000000000000000000000000012.5e+00000000000003", "000000000000000000000000.0",
            ".00000000000000000000000000000125e30", "100000000000000000000000000000000000000000000000000000000",
            "1e23", "3e23", "5e23", "1e-23",
        ] {
            assert_eq!(parse_short_float(text).unwrap().to_bits(), text.parse::<f64>().unwrap().to_bits(), "{text}");
        }
        for power in -343..=309 {
            for coefficient in [
                "1", "-5", "125", "-0.125", "0.00000000000000001", "42.12345678901234567",
                "9007199254740993", "-9007199254740995", "1234567890123456789", "9999999999999999999",
                "1.7976931348623157", "2.2250738585072014", "4.9406564584124654",
            ] {
                let text = format!("{coefficient}e{power:+}");
                let parsed = parse_short_float(&text).or_else(|| text.parse().ok()).unwrap();
                assert_eq!(parsed.to_bits(), text.parse::<f64>().unwrap().to_bits(), "{text}");
            }
        }
    }

    #[test]
    fn trimming_retains_unicode_rules_and_exact_parse_diagnostics() {
        let mut rt = NativeRuntime::new(RuntimeConfig::default());
        for input in [
            "7", "\u{b}+7\u{a0}", "\u{3000}-3.5e2\r", "\u{2003}bad\u{b}", "7\u{2003}8", "", " ", "+", "-",
            ".", "-.", "e23", ".e-1", "1e", "1E+", "1.2.3", "1e1.2", "1e+9x", "1e03", "1e-00003",
            "-0", "-00000000", "-0.0", "1e-324", "1.5e-324", "1.0", "Infinity", "-Infinity", "NaN",
            " \t\u{b}12345678.75\u{a0} \r", "\u{2003} +12345678E-4\u{b}\n", "  12345678e+  ",
            "00000001", "999999999999999", "1000000000000000", "9007199254740993", "9999999.000001",
            "9999999999999999999", "999999999999999999.9", "900719925474099.3", ".00000000000000001",
            "-.1234567890123456", "12345678.12345678", "1234.5678e-12", "-0000.00000000e+12",
            "000000000000000000000", "  +0009223372036854775807 ", "-0009223372036854775808",
            "+9223372036854775808", "-9223372036854775809", "18446744073709551616", "00000000界00000000",
            "-000000000000000000000000000000000000009223372036854775808", "000000000000000000000x000000000000000000000001",
            "000000000000000100000000000000000000", "900719925474099.4", "900719925474099.5", "-1000000000000000001",
            "1e37", "-1e38", "-0e44", "900719925474099e23", "900719925474100e23",
            "0000000000000000000.00000000x", "1234567890123456789000.02", "0000000000000000000000000000e--10",
            "-0000000000000000000.000000000000000001234567890123456789000e+00000000000000009",
        ] {
            let source = rt.alloc_string_rooted(input, OriginId::DUMMY).0 as u64;
            let text = input.trim();
            for (op, kind, expected) in [
                (Intrinsic::StrParseI64, "I64", text.parse::<i64>().ok().map(|n| n as u64)),
                (Intrinsic::StrParseF64, "F64", text.parse::<f64>().ok().map(f64::to_bits)),
            ] {
                let actual = dispatch_intrinsic(&mut rt, op, &[source], 0, OriginId::DUMMY);
                match expected {
                    Some(value) => assert_eq!(actual.unwrap(), value),
                    None => assert!(matches!(actual, Err(RuntimeError::InvalidSyntax(s))
                        if s == format!("cannot parse `{text}` as {kind}"))),
                }
            }
            let out = dispatch_intrinsic(&mut rt, Intrinsic::StrTrim, &[source], 0, OriginId::DUMMY).unwrap();
            assert_eq!(rt.heap.read_string(HeapRef(out as usize)), text);
        }
    }

    #[test]
    fn byte_slices_check_both_boundaries_and_preserve_printed_data_through_collection() {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            stream_stdout: false,
            ..RuntimeConfig::default()
        });
        let source = rt.alloc_string_rooted("λa\0界", OriginId::DUMMY).0 as u64;
        for (start, end) in [(1, 1), (1, 3), (0, 6), (4, 2), (0, 8)] {
            let result = dispatch_intrinsic(&mut rt, Intrinsic::StrSlice, &[source, start, end], 0, OriginId::DUMMY);
            assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index, len: 7 }) if index == end as usize));
        }
        let slice = dispatch_intrinsic(&mut rt, Intrinsic::StrSlice, &[source, 2, 7], 0, OriginId::DUMMY).unwrap();
        dispatch_intrinsic(&mut rt, Intrinsic::Println, &[slice], 17, OriginId::DUMMY).unwrap();
        rt.with_roots(&mut [], |heap, roots| heap.collect_major(roots));
        assert_eq!(rt.stdout, ["a\0界\n"]);
    }

    #[test]
    fn concat_validates_windows_in_order_and_rebases_each_owner() {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        let left = "! \u{2003}λ\0\t?";
        let right = "x界\0";
        rt.const_strings.extend([left.to_owned(), right.to_owned()]);
        for a_pool in [0, POOL_STRING] {
            for b_pool in [0, POOL_STRING] {
                let a = rt.alloc_string_rooted(left, OriginId::DUMMY);
                rt.temp_roots.push(a);
                let b = rt.alloc_string_rooted(right, OriginId::DUMMY);
                let a = rt.temp_roots.pop().unwrap();
                let a = if a_pool == 0 { a.0 as u64 } else { 0 };
                let b = if b_pool == 0 { b.0 as u64 } else { 1 };
                let tags = a_pool | STRING_RANGE | TRIM_STRING | ((b_pool | STRING_RANGE) << 8);
                for (end, expected_index, expected_len) in [(3, 3, left.len()), (9, 2, right.len())] {
                    let args = [a, b, 1, end, 1, 2];
                    let error = dispatch_intrinsic(&mut rt, Intrinsic::StrConcat, &args, tags, OriginId::DUMMY);
                    assert!(matches!(error, Err(RuntimeError::BoundsOutOfRange { index, len })
                        if index == expected_index && len == expected_len));
                }
                let args = [a, b, 1, 9, 1, 4];
                let out = dispatch_intrinsic(&mut rt, Intrinsic::StrConcat, &args, tags, OriginId::DUMMY).unwrap();
                assert_eq!(rt.heap.read_string(HeapRef(out as usize)), "λ\0界");
            }
        }
    }

    #[test]
    fn mixed_concat_handles_high_tag_windows_and_full_width_numbers() {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        rt.const_strings.extend(["! λ ?".to_owned(), ":".to_owned()]);
        let window = STRING_RANGE | TRIM_STRING;
        let pooled = POOL_STRING | window;
        let s = rt.alloc_string_rooted("!界?", OriginId::DUMMY).0 as u64;
        let args = [0, i64::MIN as u64, s, 1, u64::MAX, s, 1, 0, 1, 5, 1, 4, 1, 5];
        let tags = u64::from_le_bytes([
            pooled as u8, 7, STRING_RANGE as u8, POOL_STRING as u8, 12, 0, POOL_STRING as u8, pooled as u8,
        ]);
        let out = dispatch_intrinsic(&mut rt, Intrinsic::StrConcat, &args, tags, OriginId::DUMMY).unwrap();
        assert_eq!(rt.heap.read_string(HeapRef(out as usize)), format!("λ{}界:{}!界?:λ", i64::MIN, u64::MAX));
        for (args, tags, expected) in [
            ([0, i64::MIN as u64, 1, 5], pooled | (7 << 8), format!("λ{}", i64::MIN)),
            ([u64::MAX, 0, 1, 5], 12 | (pooled << 8), format!("{}λ", u64::MAX)),
        ] {
            let out = dispatch_intrinsic(&mut rt, Intrinsic::StrConcat, &args, tags, OriginId::DUMMY).unwrap();
            assert_eq!(rt.heap.read_string(HeapRef(out as usize)), expected);
        }
    }

    #[test]
    fn unaligned_fields_keep_exact_bytes_and_adjacent_parts_through_collection() {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        let text = "!0123456789abcdefghijklmnopqrstuvwxyz";
        for len in 0..text.len() {
            let input = rt.alloc_string_rooted(text, OriginId::DUMMY);
            let source = rt.text_view(input.0 as u64, STRING_RANGE, &mut &[1, 1 + len as u64][..]).unwrap();
            let field = rt.copy_string_bytes(source, BuiltInDescs::BUF_U8, OriginId::DUMMY);
            let string = rt.string_from_bytes(&[field.0 as u64], 26, OriginId::DUMMY).unwrap();
            let parts = [123, string.0 as u64, u64::MAX];
            let tags = 7 | (12 << 16);
            let out = dispatch_intrinsic(&mut rt, Intrinsic::StrConcat, &parts, tags, OriginId::DUMMY).unwrap();
            let output = HeapRef(out as usize);
            let bytes = unsafe { std::slice::from_raw_parts(output.var_data_ptr(), output.read_var_len()) };
            assert_eq!(bytes, format!("123{}{}", &text[1..1 + len], u64::MAX).as_bytes());
        }
    }

    #[test]
    fn formatted_scalars_and_checked_windows_share_a_moving_allocation() {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        let tags = u64::from_le_bytes([15, 2, 3, STRING_RANGE as u8, 15, 15, 7, 15]);
        let source = rt.alloc_string_rooted("-界-", OriginId::DUMMY);
        let args = [f64::MAX.to_bits(), 1, 'λ' as u64, source.0 as u64, 1, (-0.0f64).to_bits(),
            i64::MIN as u64, 0.0125f64.to_bits(), 1, 4];
        let out = dispatch_intrinsic(&mut rt, Intrinsic::StrConcat, &args, tags, OriginId::DUMMY).unwrap();
        assert_eq!(rt.heap.read_string(HeapRef(out as usize)),
            format!("{}trueλ界{}-0{}0.0125", f64::MAX, f64::from_bits(1), i64::MIN));
    }

    #[test]
    fn decimal_strings_cover_each_width_and_adjacent_signed_operands() {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        for power in 0..=19 {
            let threshold = 10u64.pow(power);
            for value in [threshold - 1, threshold, threshold + 1] {
                let out = dispatch_intrinsic(&mut rt, Intrinsic::StrFromU64, &[value], 0, OriginId::DUMMY).unwrap();
                assert_eq!(rt.heap.read_string(HeapRef(out as usize)), value.to_string());
                for n in [value as i64, (value as i64).wrapping_neg()] {
                    let out = dispatch_intrinsic(&mut rt, Intrinsic::StrFromI64, &[n as u64], 0, OriginId::DUMMY).unwrap();
                    assert_eq!(rt.heap.read_string(HeapRef(out as usize)), n.to_string());
                    let parsed = dispatch_intrinsic(&mut rt, Intrinsic::StrParseI64, &[out], 0, OriginId::DUMMY).unwrap();
                    assert_eq!(parsed as i64, n);
                }
            }
        }
        let sep = rt.alloc_string_rooted("λ", OriginId::DUMMY).0 as u64;
        let args = [sep, i64::MIN as u64, u64::MAX, sep, 0, 10_001, sep, -1i64 as u64];
        let tags = u64::from_le_bytes([0, 7, 12, 0, 12, 7, 0, 7]);
        let out = dispatch_intrinsic(&mut rt, Intrinsic::StrConcat, &args, tags, OriginId::DUMMY).unwrap();
        assert_eq!(rt.heap.read_string(HeapRef(out as usize)), format!("λ{}{}λ010001λ-1", i64::MIN, u64::MAX));
    }

    #[test]
    fn signed_decimal_rejects_nondigits_in_each_block_and_tail() {
        for pad in [15, 16, 17, 63, 64, 65, 127, 128, 129, 257] {
            let text = format!("-{}9223372036854775808", "0".repeat(pad));
            assert_eq!(parse_signed_decimal(&text), Some(i64::MIN));
            for i in 1..=pad {
                let mut invalid = text.clone();
                invalid.replace_range(i..=i, "1");
                assert_eq!(parse_signed_decimal(&invalid), None, "{invalid}");
            }
        }
        for len in 1..=19 {
            for i in 0..len {
                for byte in [0, b'/', b':', b'+', b'-', 127] {
                    let mut input = *b"+1234567890123456789";
                    input[i + 1] = byte;
                    let text = std::str::from_utf8(&input[..=len]).unwrap();
                    assert_eq!(parse_signed_decimal(text), None, "{text:?}");
                    assert_eq!(parse_short_float(text), None, "{text:?}");
                }
            }
        }
    }

    #[test]
    fn decimal_pairs_preserve_full_width_in_both_orders() {
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        for (tag, value, digits) in [(7, i64::MIN as u64, "-9223372036854775808"), (12, u64::MAX, "18446744073709551615")] {
            for text in ["", "λ\0界"] {
                let s = runtime.alloc_string_rooted(text, OriginId::DUMMY).0 as u64;
                let prefix = dispatch_intrinsic(&mut runtime, Intrinsic::StrConcat, &[value, s], tag, OriginId::DUMMY).unwrap();
                assert_eq!(runtime.heap.read_string(HeapRef(prefix as usize)), format!("{digits}{text}"));
                let s = runtime.alloc_string_rooted(text, OriginId::DUMMY).0 as u64;
                let suffix = dispatch_intrinsic(&mut runtime, Intrinsic::StrConcat, &[s, value], tag << 8, OriginId::DUMMY).unwrap();
                assert_eq!(runtime.heap.read_string(HeapRef(suffix as usize)), format!("{text}{digits}"));
            }
        }
    }
}

#[cfg(test)]
mod packed_file_tests {
    use super::*;

    #[test]
    fn size_hints_never_decide_which_bytes_are_returned() {
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        let mut path = runtime.alloc_string_rooted("test path", OriginId::DUMMY);
        for (hint, data) in [(0, &b""[..]), (0, &b"a\0b"[..]), (1, &b"a\0b"[..]), (3, &b"a\0b"[..]), (9, &b"a\0b"[..])] {
            let result = runtime.read_sized_file(
                &mut io::Cursor::new(data), hint, BuiltInDescs::BUF_U8, OriginId::DUMMY, &mut path,
            ).unwrap();
            let mut roots = [path, result];
            runtime.with_roots(&mut roots, |heap, roots| heap.collect_major(roots));
            path = roots[0];
            let bytes = unsafe { std::slice::from_raw_parts(roots[1].var_data_ptr(), roots[1].read_var_len()) };
            assert_eq!(bytes, data, "hint {hint}");
            assert_eq!(runtime.heap.read_string(path), "test path");
        }
    }
}
