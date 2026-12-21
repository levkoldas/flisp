use crate::DebugSources;
use crate::elf::{BASE_VADDR, BSS_VADDR, PAGE_SIZE, build_elf64_executable_full};
use crate::elf::{LINK_START_BYTES, build_elf64_executable_with_bss};
use crate::linker::{ScalarDataLayout, append_initializers, branch26};
use crate::runtime_abi::{ConstPoolBase, ModuleConstPool, NativeTrapCode, RuntimeFixup, RuntimeHelper, RuntimeSymbols};
use crate::trampolines::emit_x86_64_restore;
use crate::x86_64::cpu;
use crate::x86_64::{
    CallingConv, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX, RSI, RSP,
    CompiledX86_64, X86_64Codegen, patch_runtime_calls_rel32,
};
use flisp_common::{EffectRow, SymbolInterner, TargetTriple};
use flisp_ir::{
    BindingId, FuncId, InstOp, IntWidth, Intrinsic, SsaConst, SsaModule, StackMapEntry,
    NativeConstant, NativeObjectData, NativeReference, NativeRelocation,
    Terminator, Type, TypeDescriptor,
    NativeTypeReference, TypeDef, type_is_gc_heap_ref,
};
use std::collections::{HashMap, HashSet};

/// Fixed `.text` virtual base address for standalone static Linux ELF64 executables.
pub const LINUX_TEXT_VADDR: u64 = BASE_VADDR + PAGE_SIZE; // 0x0040_1000

// Offsets within the 256 KiB runtime data segment reserved below the text base.
const BSS_ARGC: u64 = BSS_VADDR; // +0:   u64 argc
const BSS_ARGV: u64 = BSS_VADDR + 8; // +8:   u64 argv (**u8)
const BSS_HEAP_CUR: u64 = BSS_VADDR + 16; // +16:  u64 bump heap cursor
const BSS_HEAP_END: u64 = BSS_VADDR + 24; // +24:  u64 bump heap end
const BSS_SHADOW_TOP: u64 = BSS_VADDR + 32; // +32:  u64 GcShadowFrame*
const BSS_SCRATCH_CUR: u64 = BSS_VADDR + 40; // +40:  u64 scratch arena cursor
const BSS_SCRATCH_SP: u64 = BSS_VADDR + 48; // +48:  u64 scratch mark depth
const BSS_HANDLER_SP: u64 = BSS_VADDR + 56; // +56:  u64 try handler depth
const BSS_DELIM_SP: u64 = BSS_VADDR + 64; // +64:  u64 delimiter stack depth
const BSS_DELIM_NEXT: u64 = BSS_VADDR + 72; // +72:  u64 next delim_id
const BSS_CONT_COUNT: u64 = BSS_VADDR + 80; // +80:  u64 captured continuation count
const BSS_EXTENT_SP: u64 = BSS_VADDR + 88; // +88:  u64 dynamic extent depth
const BSS_RODATA_STRS: u64 = BSS_VADDR + 96; // +96:  u64 pointer to .rodata string table
const BSS_TOP_ERR: u64 = BSS_VADDR + 104; // +104: u64 uncaught top-level error flag
const BSS_SCRATCH_END: u64 = BSS_VADDR + 112;
const BSS_RESTORE_PLAN: u64 = BSS_VADDR + 128; // +128..+256: RestorePlan (112 bytes)
const BSS_RUNTIME_SCRATCH: u64 = BSS_VADDR + 256; // 128 bytes for formatter and syscalls
const BSS_DECIMAL_END: u64 = BSS_RUNTIME_SCRATCH + 128;
const BSS_ENVP: u64 = BSS_VADDR + 384; // +384: u64 envp (**u8)
const BSS_HEAP_BASE: u64 = BSS_VADDR + 392; // +392: u64 initial Immix heap base
const BSS_HEAP_ALLOCATED: u64 = BSS_VADDR + 400; // +400: u64 live/allocated bytes
const BSS_STACK_TOP: u64 = BSS_VADDR + 408; // +408: u64 initial RSP captured at _start
const BSS_LINE_MARKS: u64 = BSS_VADDR + 416; // +416: u64 pointer to Immix line-mark bitmap
const BSS_MARK_STACK: u64 = BSS_VADDR + 424; // +424: u64 pointer to GC DFS mark stack
const BSS_IMMIX_SCAN_LINE: u64 = BSS_VADDR + 432; // +432: u64 next Immix line index for hole search
const BSS_GC_EPOCH: u64 = BSS_VADDR + 440; // +440: u64 monotonic GC epoch (zero-sweep coloring)
const BSS_LARGE_LIST: u64 = BSS_VADDR + 448; // +448: u64 head of mmap-backed large-object list
const BSS_HEAP_LIVE_BYTES: u64 = BSS_VADDR + 456; // +456: u64 live bytes computed by last GC
const BSS_REMSET_COUNT: u64 = BSS_VADDR + 464; // +464: u64 Sticky-Immix remembered-set count
const BSS_MINOR_COUNT: u64 = BSS_VADDR + 472; // +472: u64 consecutive sticky minor GCs since major
const BSS_REMSET_OVERFLOW: u64 = BSS_VADDR + 480; // +480: u64 remembered-set overflow flag
const BSS_IMMIX_LIMIT_LINE: u64 = BSS_VADDR + 488; // +488: u64 active Immix collection horizon (lines)
const BSS_SCRATCH_MARKS: u64 = BSS_VADDR + 512; // 256 * 8B = 2 KiB
const BSS_BLOCK_META: u64 = BSS_VADDR + 3072; // +3072: u64 pointer to Immix per-block metadata (32 KiB)
const BSS_GC_EVAC_ACTIVE: u64 = BSS_VADDR + 3080; // +3080: u64 1 while Major GC opportunistic evacuation is active
const BSS_REF_BUF_COUNT: u64 = BSS_VADDR + 3088; // +3088: u64 count of live REF_BUF_HEADER buffers in Pass 1
const BSS_EVAC_COUNT: u64 = BSS_VADDR + 3096; // +3096: u64 cumulative opportunistically evacuated objects
const BSS_EVAC_CUR: u64 = BSS_VADDR + 3104; // +3104: u64 current evacuation target bump cursor
const BSS_EVAC_END: u64 = BSS_VADDR + 3112; // +3112: u64 current evacuation target block end
const BSS_EVAC_NEXT_BLK: u64 = BSS_VADDR + 3120; // +3120: u64 next Immix block to inspect for clean evac target
const BSS_EVAC_ABORTED: u64 = BSS_VADDR + 3128; // +3128: u64 1 if evac ran out of clean target blocks
const BSS_ISO_IS_WORKER: u64 = BSS_VADDR + 3136; // +3136: u64 0 = main isolate, 1 = worker isolate
const BSS_ISO_HEAP_BYTES: u64 = BSS_VADDR + 3144; // +3144: u64 isolate Immix heap reserve bytes
const BSS_ISO_TOTAL_LINES: u64 = BSS_VADDR + 3152; // +3152: u64 isolate total Immix lines
const BSS_CHAN_LOCK: u64 = BSS_VADDR + 3160; // +3160: u64 atomic TTAS spinlock protecting shared channels (global)
const BSS_ISO_MARK_STACK_CAP: u64 = BSS_VADDR + 3168; // +3168: u64 isolate DFS mark stack capacity
const BSS_ISO_REF_BUF_OFFSET: u64 = BSS_VADDR + 3176; // +3176: u64 isolate Pass-2 ref_buf byte offset
const BSS_ISO_REGION_BASE: u64 = BSS_VADDR + 3184; // +3184: u64 isolate mmap region base (for worker munmap)
const BSS_ISO_JIT_LIST: u64 = BSS_VADDR + 3192; // +3192: u64 isolate persistent W^X JIT RX page linked list
const BSS_ENV_LIST: u64 = BSS_VADDR + 3200; // +3200: u64 head of GC-immune mmap env overlay list
const BSS_ENV_CUR: u64 = BSS_VADDR + 3208; // +3208: u64 current bump cursor inside env overlay mmap page
const BSS_ENV_END: u64 = BSS_VADDR + 3216; // +3216: u64 end of current env overlay mmap page
const BSS_MARK_OVERFLOW: u64 = BSS_VADDR + 3224; // +3224: u64 1 if GC mark stack overflowed (gray rescan)
const BSS_ID_HASH_NEXT: u64 = BSS_VADDR + 3232; // +3232: u64 monotonic 30-bit identity hash seed counter
const BSS_ISO_CTX: u64 = BSS_VADDR + 3240; // +3240: u64 worker thread ctx pointer (0 on main, per-isolate)
const BSS_CHAN_EPOCH: u64 = BSS_VADDR + 3248; // +3248: u32/u64 futex epoch word for cross-thread wakeups (global)
const BSS_ACTIVE_CTXS: u64 = BSS_VADDR + 3256; // +3256: u64 per-isolate active spawned worker ctx list
const BSS_NEXT_EXTENT_ID: u64 = BSS_VADDR + 3264; // +3264: u64 monotonic dynamic-extent instance ID
const BSS_NEXT_HANDLER_ID: u64 = BSS_VADDR + 3272; // +3272: u64 monotonic exception-handler instance ID
const BSS_FLJX_GLOBALS_LIST: u64 = BSS_VADDR + 3280; // +3280: u64 per-isolate linked list of FLJX RW GC-traced global blocks
const WORKER_CTX_BYTES: i64 = 81920; // 80 KiB worker ctx: header + 8192 globals + 8192 1-byte tags
const WORKER_CTX_GLOBALS_OFF: i32 = 64;
const WORKER_CTX_TAGS_OFF: i32 = 65600; // 0 = raw/rodata, 1 = slab, 3 = Cell(raw), 4 = Cell(slab)
const BSS_RT_TABLE: u64 = BSS_VADDR + 3328; // +3328..+3616: 36 qwords global RuntimeHelper table for FLJX eval images

/// Length-prefixed ASCII table of Flisp built-in type names indexed by `0..=39`
/// (`0 = "Named"`, `1..=39 = native_type_tag_name(tag)`).
pub(crate) fn native_type_name_table() -> Vec<u8> {
    let mut out = Vec::with_capacity(320);
    for idx in 0..=39u64 {
        let name = if idx == 0 {
            "Named"
        } else {
            flisp_ir::native_type_tag_name(idx)
        };
        out.push(name.len() as u8);
        out.extend_from_slice(name.as_bytes());
    }
    out
}
const BSS_HANDLERS: u64 = BSS_VADDR + 4096; // 64 * 128B = 8 KiB
const BSS_DELIMS: u64 = BSS_VADDR + 12288; // 64 * 32B = 2 KiB
const BSS_EXTENTS: u64 = BSS_VADDR + 16384; // 64 * 32B = 2 KiB
const BSS_CONTS: u64 = BSS_VADDR + 20480; // 128 * 128B = 16 KiB
const BSS_GLOBALS: u64 = BSS_VADDR + 40960; // 8192 * 8B = 64 KiB (global)
const BSS_CONT_SNAPS: u64 = BSS_VADDR + 106496; // 128 * 16B = 2 KiB: (ext_snap_ptr, handler_snap_ptr) per continuation (per-isolate)
const BSS_REMSET: u64 = BSS_VADDR + 131072; // 8192 * 8B = 64 KiB Sticky-Immix remembered set (per-isolate)
const ISOLATE_STATE_BYTES: i64 = 196_608; // 192 KiB per-isolate state (0..BSS_REMSET+64KiB)
const REMSET_CAPACITY: i32 = 8192;
const STRING_HEADER: u64 = 7;
const ANY_BOX_HEADER: u64 = 32;
const CLOSURE_HEADER: u64 = 31;
const RECORD_HEADER: u64 = 33;
const SUM_HEADER: u64 = 34;
const BIGINT_HEADER: u64 = 36;
const PTR_FREE_BUF_HEADER: u64 = 37;
const REF_BUF_HEADER: u64 = 38;
const CELL_HEADER: u64 = 39;
const SLICE_HEADER: u64 = 40;
const PTR_FREE_FROZEN_HEADER: u64 = 41;
const REF_FROZEN_HEADER: u64 = 42;
const GC_MAGIC_HI: u64 = 0x464C_4958; // "FLIX"
const SLAB_MAGIC: u64 = 0x534C_4142_0000_0001; // "SLAB" | 1
const IMMIX_NUM_BLOCKS: i64 = 32768; // 1 GiB demand-paged virtual reserve (32 KiB Immix blocks)
const IMMIX_HEAP_BYTES: i64 = IMMIX_NUM_BLOCKS * 32768;
const IMMIX_TOTAL_LINES: i64 = IMMIX_NUM_BLOCKS * 256; // 8,388,608 lines (128 B each)
const IMMIX_INITIAL_LIMIT_LINES: i64 = 1536 * 256; // 48 MiB initial GC trigger horizon
const IMMIX_LARGE_THRESHOLD: i64 = 16384; // > 16 KiB goes to mmap-backed large list
const MARK_STACK_BYTES: i64 = 32 * 1024 * 1024;
const MARK_STACK_CAP: i64 = (MARK_STACK_BYTES / 2) / 8; // lower 16 MiB = DFS worklist
const REF_BUF_STACK_OFFSET: i64 = MARK_STACK_BYTES / 2; // upper 16 MiB = Pass-2 ref_bufs
const SCRATCH_BYTES: i64 = 8 * 1024 * 1024;
const STARTUP_MMAP_BYTES: i64 = IMMIX_HEAP_BYTES
    + IMMIX_TOTAL_LINES
    + IMMIX_NUM_BLOCKS
    + MARK_STACK_BYTES
    + SCRATCH_BYTES
    + ISOLATE_STATE_BYTES;
// Worker isolate private Immix arena (64 MiB virtual reserve, 4 MiB initial GC horizon, demand-paged)
const WORKER_NUM_BLOCKS: i64 = 2048;
const WORKER_HEAP_BYTES: i64 = WORKER_NUM_BLOCKS * 32768; // 64 MiB
const WORKER_TOTAL_LINES: i64 = WORKER_NUM_BLOCKS * 256; // 524,288 lines
const WORKER_INITIAL_LIMIT_LINES: i64 = 128 * 256; // 4 MiB initial GC trigger horizon
const WORKER_MARK_STACK_BYTES: i64 = 4 * 1024 * 1024; // 4 MiB (2 MiB DFS + 2 MiB ref_bufs)
const WORKER_MARK_STACK_CAP: i64 = (WORKER_MARK_STACK_BYTES / 2) / 8;
const WORKER_REF_BUF_OFFSET: i64 = WORKER_MARK_STACK_BYTES / 2;
const WORKER_SCRATCH_BYTES: i64 = 1024 * 1024; // 1 MiB
const WORKER_MMAP_BYTES: i64 = WORKER_HEAP_BYTES
    + WORKER_TOTAL_LINES
    + WORKER_NUM_BLOCKS
    + WORKER_MARK_STACK_BYTES
    + WORKER_SCRATCH_BYTES
    + ISOLATE_STATE_BYTES;
const HANDLER_CAPACITY: i32 = 64;
const DELIM_CAPACITY: i32 = 64;
const EXTENT_CAPACITY: i32 = 64;
const CONT_CAPACITY: i32 = 128;
const SCRATCH_MARK_CAPACITY: i32 = 256;

/// Result of building a complete standalone static Linux ELF64 executable with embedded runtime.
#[derive(Clone, Debug)]
pub struct StandaloneElfOutput {
    pub elf_bytes: Vec<u8>,
    pub runtime_size: usize,
    pub user_code_size: usize,
    pub rodata_size: usize,
    pub stack_maps: Vec<StackMapEntry>,
}

/// Re-index live `LoadGlobal`/`StoreGlobal` bindings into dense `0..N` slots so
/// large multi-module programs never overflow the static BSS global table simply
/// because earlier lexical/function bindings advanced the raw `BindingId` counter.
fn compact_standalone_globals(module: &SsaModule) -> Result<SsaModule, String> {
    let mut compacted = module.clone();
    let mut map: HashMap<BindingId, BindingId> = HashMap::new();
    let mut next_id: u32 = 0;
    for f in &mut compacted.functions {
        for block in &mut f.blocks {
            for inst in &mut block.insts {
                match &mut inst.op {
                    InstOp::LoadGlobal(id) | InstOp::StoreGlobal(id, _) => {
                        let mapped = *map.entry(*id).or_insert_with(|| {
                            let assigned = BindingId(next_id);
                            next_id += 1;
                            assigned
                        });
                        *id = mapped;
                    }
                    _ => {}
                }
            }
        }
    }
    if next_id > 8192 {
        return Err(format!(
            "program uses {next_id} standalone globals, exceeding the 8192-slot standalone table"
        ));
    }
    Ok(compacted)
}

/// Build a self-contained static Linux ELF64 executable for the target's supported subset.
pub fn build_standalone_linux_elf(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    target: TargetTriple,
    descriptors: &[TypeDescriptor],
    meta_bytes: &[u8],
    debug: Option<DebugSources<'_>>,
) -> Result<StandaloneElfOutput, String> {
    if !target.is_linux() {
        return Err(static_error(target, "requires a Linux --target"));
    }
    let compacted = compact_standalone_globals(module).map_err(|e| static_error(target, e))?;
    let functions = validate_static_executable(&compacted, target)?;
    match target {
        TargetTriple::LinuxX86_64 => build_standalone_x86_64_linux_elf(&compacted, type_defs, syms, &functions, target, descriptors, meta_bytes, debug),
        TargetTriple::LinuxAarch64 => build_standalone_aarch64_linux_elf(&compacted, type_defs, syms, &functions, target, descriptors, meta_bytes, debug),
        _ => unreachable!("validated Linux target"),
    }
}

/// Emit a standalone Windows PE32+ executable (runtime-free for pure scalar
/// programs, or with the embedded Win64 runtime when managed/IO features are used).
pub fn build_standalone_windows_pe(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    debug: Option<DebugSources<'_>>,
) -> Result<Vec<u8>, String> {
    let target = TargetTriple::WindowsX86_64;
    let compacted = compact_standalone_globals(module).map_err(|e| static_error(target, e))?;
    let functions = validate_static_executable(&compacted, target)?;
    let needs_runtime = functions.iter().any(|id| {
        let f = &compacted.functions[id.0 as usize];
        validate_static_function(f, target, StaticMode::Scalar, |_| {}).is_err()
    });
    if needs_runtime {
        return crate::windows_rt::build_standalone_managed_windows_pe(&compacted, type_defs, syms, &functions, debug)
            .map_err(|e| static_error(target, e));
    }
    let mut cg = X86_64Codegen::new(CallingConv::Win64);
    if debug.is_some() {
        cg.collect_debug_locations();
    }
    let mut compiled = cg.compile_subset(&compacted, &functions).map_err(|e| static_error(target, e))?;
    let init = compacted.init_func.map(|id| compiled.func_id_offsets[&id]);
    let pre_stub_len = compiled.code.len();
    let entry = match (compacted.entry_func, init) {
        (Some(main), init) => append_initializers(
            &mut compiled.code,
            target,
            init.as_slice(),
            compiled.func_id_offsets[&main],
        )
        .map_err(|e| static_error(target, e))?,
        (None, Some(init)) => init,
        (None, None) => unreachable!("validated static entry"),
    };
    if compiled.code.len() > pre_stub_len {
        // Win64 `.pdata` entry for the appended initializer dispatcher (`sub rsp, 40; call init; add rsp, 40; jmp main`).
        compiled.unwind_info.push(crate::x86_64::PeUnwindInfo {
            start_offset: entry,
            end_offset: compiled.code.len(),
            prolog_size: 4,
            has_frame_pointer: false,
            fp_set_offset: 0,
            fp_offset: 0,
            pre_fp_alloc: 0,
            pre_fp_alloc_offset: 0,
            frame_size: 40,
            saved_regs: Vec::new(),
        });
    }
    let pdata_len = crate::pe::compute_pdata_size(
        crate::pe::ENTRY_STUB_LEN,
        crate::pe::CODE_OFFSET,
        &compiled.unwind_info,
    );
    let layout = ScalarDataLayout::new_with_pdata(target, compiled.code.len(), pdata_len);
    let mut globals = HashMap::new();
    for &(site, binding) in &compiled.global_relocations {
        let next_offset = globals.len() * 8;
        let offset = *globals.entry(binding).or_insert(next_offset);
        layout.patch(&mut compiled.code, site, offset).map_err(|e| static_error(target, e))?;
    }
    let bss_bytes = globals.len() * 8;
    crate::pe::build_pe64_executable_debug(&compiled, entry, bss_bytes, debug)
}

fn static_error(target: TargetTriple, detail: impl std::fmt::Display) -> String {
    format!("standalone build ({target}) does not support this program: {detail}; use `flisp bundle` on a supported host for an executable with the full runtime")
}

// Only entry/init and their direct callees and address-taken functions are part of a
// standalone executable. Unused imports are not required to fit the target subset.
fn validate_static_executable(
    module: &SsaModule,
    target: TargetTriple,
) -> Result<HashSet<FuncId>, String> {
    let function = |id: FuncId| {
        module.functions.get(id.0 as usize).filter(|f| f.id == id)
    };
    let entry = module.entry_func.or(module.init_func).and_then(function)
        .ok_or_else(|| static_error(target, "no `main` or top-level initializer"))?;
    if !entry.params.is_empty() {
        return Err(static_error(target, "`main` must take no parameters"));
    }
    if !matches!(entry.ret_ty, Type::Unit | Type::Int(_)) {
        return Err(static_error(target, format!("`{}` returns {:?}; expected Unit or an integer process exit status", entry.name, entry.ret_ty)));
    }
    let mode = StaticMode::Standalone;
    // The scalar image path relocates globals directly, with no runtime table.
    let mut queue = Vec::new();
    let mut visited = HashSet::new();
    queue.push(entry.id);
    visited.insert(entry.id);
    if let Some(init) = module.init_func.filter(|init| visited.insert(*init)) {
        queue.push(init);
    }
    let mut i = 0;
    while let Some(&id) = queue.get(i) {
        i += 1;
        let f = function(id).ok_or_else(|| static_error(target, format!("unresolved function {}", id.0)))?;
        validate_static_function(f, target, mode, |id| {
            if visited.insert(id) {
                queue.push(id);
            }
        }).map_err(|e| static_error(target, e))?;
    }
    Ok(visited)
}

/// Objects may omit direct callees; their bodies are supplied at link time.
/// Return whether the function needs managed codegen rather than scalar codegen.
pub fn validate_object_function(
    function: &flisp_ir::SsaFunction, target: TargetTriple, enqueue: impl FnMut(FuncId),
) -> Result<bool, String> {
    let mode = if matches!(
        target,
        TargetTriple::LinuxX86_64 | TargetTriple::WindowsX86_64 | TargetTriple::LinuxAarch64
    ) {
        StaticMode::ManagedObject
    } else {
        StaticMode::Scalar
    };
    validate_static_function(function, target, mode, enqueue)
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum StaticMode {
    Scalar,
    Standalone,
    ManagedObject,
}

fn validate_static_function(
    f: &flisp_ir::SsaFunction, target: TargetTriple, mode: StaticMode, mut enqueue: impl FnMut(FuncId),
) -> Result<bool, String> {
    let arm = target == TargetTriple::LinuxAarch64;
    let scalar_type = if arm { crate::aarch64::supports_scalar_type } else { x86_scalar_type };
    let unsupported = |feature: &dyn std::fmt::Display| format!("{feature} in `{}`", f.name);
    let object = mode == StaticMode::ManagedObject;
    let scalar_only = mode == StaticMode::Scalar;
    let value_type = if object { x86_object_value_type } else { scalar_type };
    // Lifted closure bodies have an implicit environment word. No such
    // parameter is part of an exported function's contract.
    let params = f.params.get(usize::from(object && f.is_closure_fn)..)
        .ok_or_else(|| unsupported(&"closure entry without an environment parameter"))?;
    if (object || scalar_only) && (params.iter().any(|(_, ty)| !value_type(ty)) || !value_type(&f.ret_ty)) {
        return Err(unsupported(&if scalar_only { "non-scalar function signature" } else { "unsupported native object signature" }));
    }
    let mut managed = object && (f.is_closure_fn || params.iter().any(|(_, ty)| !scalar_type(ty)) || !scalar_type(&f.ret_ty));
    let mut types = None;
    for bid in f.rpo() {
        let block = f.block(bid);
        for (_, ty) in &block.params {
            if scalar_only && !scalar_type(ty) {
                return Err(unsupported(&"non-scalar block argument"));
            }
            if object && !value_type(ty) {
                return Err(unsupported(&"unsupported native object block argument"));
            }
            managed |= object && !scalar_type(ty);
        }
        for inst in &block.insts {
            match &inst.op {
                InstOp::Intrinsic { op, args } => {
                    let supported = if scalar_only {
                        let types = types.get_or_insert_with(|| f.val_type_map());
                        if arm {
                            crate::aarch64::supports_intrinsic(*op, args.iter().map(|id| &types[id]), &inst.ty)
                        } else {
                            crate::regalloc::intrinsic_is_inline_x86_64(*op) && args.iter().all(|id| scalar_type(&types[id]))
                        }
                    } else {
                        use Intrinsic::*;
                        match op {
                            Print | Println | Eprint | Eprintln => args.first()
                                .and_then(|id| types.get_or_insert_with(|| f.val_type_map()).get(id))
                                .is_some_and(|ty| matches!(ty, Type::String | Type::Int(_) | Type::BigInt)),
                            FileWrite | FileWriteBytes | PublishArtifact => {
                                let types = types.get_or_insert_with(|| f.val_type_map());
                                match args.as_slice() {
                                    [path, data] | [path, data, _] if types[path] == Type::String => match &types[data] {
                                        Type::String => *op == FileWrite,
                                        Type::Buffer(elem) | Type::Array { elem, .. } | Type::Slice(elem)
                                        | Type::ReadSlice(elem) | Type::FrozenBuffer(elem) => {
                                            matches!(*op, FileWriteBytes | PublishArtifact) && **elem == Type::Int(IntWidth::U8)
                                        }
                                        _ => false,
                                    },
                                    _ => false,
                                }
                            }
                            FileRead | FileReadBytes | FileAppend | FileSize
                            | FileExists | FileDelete | DirCreate | DirList | IsDir | IsFile
                            | Cwd | ReadLine | StdinReadAll | ProcRun | SleepMs | ExecutablePath | ResolveRegularFile
                            | EnvHas | EnvGet | EnvSet
                            | TcpListen | TcpAccept | TcpConnect | TcpRead | TcpWrite | HandleClose
                            | NativeThreadSpawn | NativeThreadJoin | NativeThreadCancel | NativeThreadIsCancelled | NativeIsWorkerThread
                            | NativeLockAcquire | NativeLockRelease | NativeChanUnlockWait | NativeChanNotify
                            | NativeIsolateExport | NativeIsolateImport
                            | NativeRawAlloc | NativeRawLoad | NativeRawStore
                            | NativeJitCompile | NativeJitCall => true,
                            ProcessExit | ArgsCount | ArgsGet | StrEq | Identical | IdentityHash | AnyTypeName | FlushStdout |
                            CellNew | CellGet | CellSet | BufNew | BufNewZeroed | BufAsSlice | BufAsReadSlice |
                            BufFreeze | FrozenAsReadSlice | SliceSub | ReduceOrdered | ReduceFast | ClockMonotonicNs | ClockWallNs | EntropyU64 |
                            GcCollect | GcLiveBytes | StrConcat | StrByteLen | StrByteAt | StrFromBytes |
                            BigAdd | BigSub | BigMul | BigDiv | BigRem | BigNeg | BigPow |
                            BigFromI64 | BigToI64 | BigToString | BigHash |
                            V4U64Add | V4F64Add | V4F64Mul => true,
                            V4F64Fma if arm => true,
                            Eq | Ne | Lt | Le | Gt | Ge | StructuralEq
                                if args.first()
                                    .and_then(|id| types.get_or_insert_with(|| f.val_type_map()).get(id))
                                    == Some(&Type::BigInt) => true,
                            _ if arm => {
                                let types = types.get_or_insert_with(|| f.val_type_map());
                                crate::aarch64::supports_intrinsic(*op, args.iter().map(|id| &types[id]), &inst.ty)
                            }
                            _ => crate::regalloc::intrinsic_is_inline_x86_64(*op)
                                && (!object || args.iter().all(|id| scalar_type(&types.get_or_insert_with(|| f.val_type_map())[id]))),
                        }
                    };
                    if !supported {
                        return Err(unsupported(&format_args!("intrinsic {op:?}")));
                    }
                    let is_inline = if arm {
                        let types = types.get_or_insert_with(|| f.val_type_map());
                        crate::aarch64::supports_intrinsic(*op, args.iter().map(|id| &types[id]), &inst.ty)
                    } else {
                        crate::regalloc::intrinsic_is_inline_x86_64(*op)
                    };
                    let is_bigint_cmp = matches!(op, Intrinsic::Eq | Intrinsic::Ne | Intrinsic::Lt | Intrinsic::Le | Intrinsic::Gt | Intrinsic::Ge)
                        && args.first().and_then(|id| types.get_or_insert_with(|| f.val_type_map()).get(id)) == Some(&Type::BigInt);
                    managed |= object && (!is_inline || is_bigint_cmp || matches!(op, Intrinsic::StrByteLen | Intrinsic::StrByteAt));
                }
                InstOp::Const(SsaConst::BigInt(_)) if !scalar_only => {
                    managed |= object;
                }
                InstOp::Const(SsaConst::Datum(_) | SsaConst::Syntax(_))
                | InstOp::MakeVau { .. } | InstOp::CaptureEnv { .. } | InstOp::Operate { .. } => {
                    return Err(unsupported(&"runtime syntax, eval, or vau"));
                }
                InstOp::LoadGlobal(_) if scalar_only || object => {}
                InstOp::StoreGlobal(_, value) if scalar_only || object => {
                    let ty = &types.get_or_insert_with(|| f.val_type_map())[value];
                    if !value_type(ty) {
                        return Err(unsupported(&format_args!("unsupported global value {ty:?}")));
                    }
                }
                InstOp::LoadGlobal(id) | InstOp::StoreGlobal(id, _) if id.0 >= 8192 => {
                    return Err(unsupported(&"global binding outside the static table"));
                }
                InstOp::CallDirect { func, .. } => enqueue(*func),
                InstOp::Const(SsaConst::FuncRef(func)) if !scalar_only => {
                    enqueue(*func);
                    managed |= object;
                }
                InstOp::MakeClosure { func, .. } if !scalar_only => {
                    enqueue(*func);
                    managed |= object;
                }
                InstOp::Const(SsaConst::String(_) | SsaConst::NullRef)
                | InstOp::CallIndirect { .. }
                | InstOp::LoadCapture { .. } | InstOp::PatchClosureCapture { .. }
                | InstOp::Box { .. } | InstOp::TryCast { .. } | InstOp::Expect { .. }
                | InstOp::TryCatch { .. }
                | InstOp::EnterScratch { .. } | InstOp::ExitScratch
                | InstOp::AllocRecord { .. } | InstOp::AllocSum { .. }
                | InstOp::LoadField { .. } | InstOp::StoreField { .. }
                | InstOp::LoadTag(_) | InstOp::LoadVariantField { .. }
                | InstOp::SliceLen(_) | InstOp::SliceDataPtr { .. }
                | InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. }
                | InstOp::UncheckedLoad { .. } | InstOp::UncheckedStore { .. } if object => managed = true,
                InstOp::Const(SsaConst::Unit | SsaConst::Bool(_) | SsaConst::Int(..) | SsaConst::UInt(..)
                    | SsaConst::Float(..) | SsaConst::Char(_) | SsaConst::Symbol(_))
                | InstOp::Copy(_) | InstOp::Select { .. } => {}
                op if scalar_only || object => return Err(unsupported(&format_args!("instruction {op:?}"))),
                _ => {}
            }
            if object && let InstOp::TryCatch { error_type, .. } = &inst.op
                && !value_type(error_type)
            {
                return Err(unsupported(&format_args!("unsupported exception filter {error_type:?}")));
            }
            if (scalar_only || object) && !value_type(&inst.ty)
                && !(object && inst.ty == Type::Never && matches!(inst.op, InstOp::Intrinsic { op: Intrinsic::ProcessExit, .. }))
            {
                return Err(unsupported(&format_args!("value of type {:?}", inst.ty)));
            }
            managed |= object && !scalar_type(&inst.ty);
        }
        match &block.term {
            Terminator::TailCallDirect { func, .. } => enqueue(*func),
            Terminator::TailCallIndirect { .. } if object => managed = true,
            Terminator::Raise(_) if object => managed = true,
            Terminator::Jump { .. } | Terminator::Return(_) | Terminator::Unreachable => {}
            Terminator::Branch { then_args, else_args, .. }
                if arm || object || (then_args.is_empty() && else_args.is_empty()) => {}
            Terminator::Switch { .. } if object => {}
            term if scalar_only || object => return Err(unsupported(&format_args!("terminator {term:?}"))),
            _ => {}
        }
    }
    Ok(managed)
}

fn x86_scalar_type(ty: &Type) -> bool {
    matches!(ty, Type::Unit | Type::Bool | Type::Char | Type::Int(_) | Type::Float(_))
}

/// Every supported value occupies one call slot; records, sums, and functions
/// are pointers. The package contract checks nominal identities and layouts.
pub fn x86_object_value_type(ty: &Type) -> bool {
    match ty {
        Type::String | Type::BigInt | Type::Any | Type::Symbol | Type::Handle(_) | Type::Named { .. } => true,
        Type::Cell(elem) | Type::Array { elem, .. } | Type::Buffer(elem) | Type::FrozenBuffer(elem)
        | Type::Slice(elem) | Type::ReadSlice(elem) | Type::ScratchSlice { elem, .. } => {
            x86_object_value_type(elem)
        }
        Type::Fn { params, rest, ret, .. } => {
            params.iter().all(x86_object_value_type) && x86_object_value_type(ret)
                && rest.as_deref().is_none_or(x86_object_value_type)
        }
        _ => x86_scalar_type(ty),
    }
}

pub fn compile_x86_64_object(
    cc: CallingConv, ssa: &SsaModule, selected: &HashSet<FuncId>, managed: bool, defs: &[TypeDef], syms: &SymbolInterner,
    debug: Option<DebugSources<'_>>,
) -> Result<(CompiledX86_64, NativeObjectData, flisp_ir::PackageDebugInfo), String> {
    let mut cg = if managed { X86_64Codegen::new_object(cc) } else { X86_64Codegen::new(cc) };
    if debug.is_some() {
        cg.collect_debug_locations();
    }
    let mut compiled = cg.compile_subset(ssa, selected)?;
    let pkg_debug = match (compiled.locations.as_ref(), debug) {
        (Some(locs), Some(dbg)) => locs.to_package_debug(dbg),
        _ => flisp_ir::PackageDebugInfo::default(),
    };
    let constants = std::mem::take(&mut compiled.object_constants);
    let helpers = std::mem::take(&mut compiled.runtime_fixups);
    let type_sites = std::mem::take(&mut compiled.object_type_sites);
    let types = std::mem::take(&mut compiled.object_types).into_iter().map(|mut ty| {
        let reference = type_is_gc_heap_ref(&ty);
        let family = flisp_ir::native_type_family(&ty);
        let callable_effects = if let Type::Fn { effects, .. } = &mut ty {
            let upper = effects.upper_bound();
            *effects = EffectRow::pure();
            Some(upper)
        } else {
            None
        };
        NativeTypeReference { shape: ty.linkage_contract(defs, syms), reference, family, callable_effects }
    }).collect();
    let unwind_functions = if cc == CallingConv::Win64 {
        compiled
            .unwind_info
            .iter()
            .filter_map(|u| {
                Some(flisp_ir::PackageUnwindFunction {
                    start_offset: u32::try_from(u.start_offset).ok()?,
                    end_offset: u32::try_from(u.end_offset).ok()?,
                    prolog_size: u.prolog_size,
                    has_frame_pointer: u.has_frame_pointer,
                    fp_set_offset: u.fp_set_offset,
                    fp_offset: u.fp_offset,
                    pre_fp_alloc: u.pre_fp_alloc,
                    pre_fp_alloc_offset: u.pre_fp_alloc_offset,
                    frame_size: u.frame_size,
                    saved_regs: u.saved_regs.clone(),
                })
            })
            .collect()
    } else {
        Vec::new()
    };
    let mut object = NativeObjectData {
        constants: Vec::with_capacity(constants.len()),
        types,
        relocations: Vec::with_capacity(constants.len() + helpers.len() + type_sites.len() + compiled.cpu_fixups.len()),
        unwind_functions,
    };
    let offset = |site| u32::try_from(site).map_err(|_| "native relocation offset exceeds object format");
    for (site, constant) in constants {
        let index = u32::try_from(object.constants.len()).map_err(|_| "too many native constants")?;
        object.constants.push(constant);
        object.relocations.push(NativeRelocation { offset: offset(site)?, target: NativeReference::Constant(index) });
    }
    for site in compiled.cpu_fixups.drain(..) {
        object.relocations.push(NativeRelocation { offset: offset(site)?, target: NativeReference::RuntimeHelper(cpu::CPU_SLOT) });
    }
    for RuntimeFixup { offset: site, helper } in helpers {
        object.relocations.push(NativeRelocation { offset: offset(site)?, target: NativeReference::RuntimeHelper(helper.id()) });
    }
    for (site, index) in type_sites {
        object.relocations.push(NativeRelocation { offset: offset(site)?, target: NativeReference::TypeTag(index) });
    }
    object.relocations.sort_unstable_by_key(|r| r.offset);
    Ok((compiled, object, pkg_debug))
}

pub fn compile_aarch64_object(
    ssa: &SsaModule, selected: &HashSet<FuncId>, managed: bool, defs: &[TypeDef], syms: &SymbolInterner,
    debug: Option<DebugSources<'_>>,
) -> Result<(crate::aarch64::CompiledAarch64, NativeObjectData, flisp_ir::PackageDebugInfo), String> {
    let mut cg = if managed { crate::aarch64::Aarch64Codegen::new_object() } else { crate::aarch64::Aarch64Codegen::new() };
    if debug.is_some() {
        cg.collect_debug_locations();
    }
    let mut compiled = cg.compile_subset(ssa, selected)?;
    let pkg_debug = match (compiled.locations.as_ref(), debug) {
        (Some(locs), Some(dbg)) => locs.to_package_debug(dbg),
        _ => flisp_ir::PackageDebugInfo::default(),
    };
    let constants = std::mem::take(&mut compiled.object_constants);
    let helpers = std::mem::take(&mut compiled.runtime_fixups);
    let type_sites = std::mem::take(&mut compiled.object_type_sites);
    let types = std::mem::take(&mut compiled.object_types).into_iter().map(|mut ty| {
        let reference = type_is_gc_heap_ref(&ty);
        let family = flisp_ir::native_type_family(&ty);
        let callable_effects = if let Type::Fn { effects, .. } = &mut ty {
            let upper = effects.upper_bound();
            *effects = EffectRow::pure();
            Some(upper)
        } else {
            None
        };
        NativeTypeReference { shape: ty.linkage_contract(defs, syms), reference, family, callable_effects }
    }).collect();
    let mut object = NativeObjectData {
        constants: Vec::with_capacity(constants.len()),
        types,
        relocations: Vec::with_capacity(constants.len() + helpers.len() + type_sites.len()),
        unwind_functions: Vec::new(),
    };
    let offset = |site| u32::try_from(site).map_err(|_| "native relocation offset exceeds object format");
    for (site, constant) in constants {
        let index = u32::try_from(object.constants.len()).map_err(|_| "too many native constants")?;
        object.constants.push(constant);
        object.relocations.push(NativeRelocation { offset: offset(site)?, target: NativeReference::Constant(index) });
    }
    for (site, helper) in helpers {
        object.relocations.push(NativeRelocation { offset: offset(site)?, target: NativeReference::RuntimeHelper(helper.id()) });
    }
    for (site, index) in type_sites {
        object.relocations.push(NativeRelocation { offset: offset(site)?, target: NativeReference::TypeTag(index) });
    }
    object.relocations.sort_unstable_by_key(|r| r.offset);
    Ok((compiled, object, pkg_debug))
}

pub(crate) struct LinuxRuntime {
    syms: RuntimeSymbols,
    unsupported_helper: usize,
    init_call_patch: usize,
    main_call_patch: usize,
    rodata_ptr_imm_patch: usize,
}

impl LinuxRuntime {
    pub(crate) fn patch_startup(
        &self, text: &mut [u8], init: Option<usize>, entry: usize, rodata_address: u64,
    ) -> Result<(), String> {
        let patch_call = |text: &mut [u8], field: usize, target: usize| {
            let disp = i32::try_from(target as i64 - field as i64 - 4)
                .map_err(|_| "entry or initializer out of x86-64 call range")?;
            text[field..field + 4].copy_from_slice(&disp.to_le_bytes());
            Ok::<_, String>(())
        };
        if let Some(init) = init {
            patch_call(text, self.init_call_patch, init)?;
        } else {
            text[self.init_call_patch - 1..self.init_call_patch + 4].fill(0x90);
        }
        patch_call(text, self.main_call_patch, entry)?;
        text[self.rodata_ptr_imm_patch..self.rodata_ptr_imm_patch + 8].copy_from_slice(&rodata_address.to_le_bytes());
        Ok(())
    }

    pub(crate) fn patch_helper(&self, text: &mut [u8], code_base: usize, offset: usize, id: u8) -> Result<(), String> {
        if id == cpu::CPU_SLOT {
            return cpu::patch_cpu_load(text, offset, BSS_RT_TABLE as i64 - code_base as i64);
        }
        let helper = RuntimeHelper::from_id(id).ok_or_else(|| format!("unknown native runtime helper {id}"))?;
        // The linked object ABI uses image-wide, relocated globals and constant
        // addresses. The standalone helper variants take local table indices.
        if matches!(
            helper,
            RuntimeHelper::ConstString | RuntimeHelper::ConstBigInt
        ) || helper.address(&self.syms) == self.unsupported_helper
        {
            return Err(format!("unsupported linked native runtime helper {helper:?}"));
        }
        patch_runtime_calls_rel32(text, code_base, &[RuntimeFixup { offset, helper }], &self.syms)
    }
}

pub(crate) fn linked_global_address(bytes: usize) -> Result<u64, String> {
    if bytes as u64 > 8192 * 8 {
        return Err("linked globals exceed the Linux runtime 8192-slot global table".into());
    }
    Ok(BSS_GLOBALS)
}

pub(crate) fn start_linux_text() -> (Vec<u8>, LinuxRuntime) {
    let (mut code, runtime) = emit_x86_64_linux_runtime(LINUX_TEXT_VADDR);
    code.resize(code.len().next_multiple_of(16), 0x90);
    (code, runtime)
}

pub(crate) fn linux_rodata_address(text_len: usize) -> u64 {
    BASE_VADDR + align_up(PAGE_SIZE as usize + text_len, PAGE_SIZE as usize) as u64
}

fn build_standalone_x86_64_linux_elf(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    functions: &HashSet<FuncId>,
    target: TargetTriple,
    descriptors: &[TypeDescriptor],
    meta_bytes: &[u8],
    debug: Option<DebugSources<'_>>,
) -> Result<StandaloneElfOutput, String> {
    let (mut full_text, rt) = start_linux_text();
    let user_base_off = full_text.len();

    let mut cg = X86_64Codegen::new_relocatable_runtime(CallingConv::SysV, ConstPoolBase::default());
    if debug.is_some() {
        cg.collect_debug_locations();
    }
    let mut compiled = cg.compile_functions(
        module.functions.iter().filter(|f| functions.contains(&f.id)),
        &mut flisp_ir::NativeTypeTags::with_context(type_defs, syms),
    )?;
    let code_base = LINUX_TEXT_VADDR as usize + user_base_off;
    patch_runtime_calls_rel32(&mut compiled.code, code_base, &compiled.runtime_fixups, &rt.syms)?;
    for site in compiled.cpu_fixups {
        rt.patch_helper(&mut compiled.code, code_base, site, cpu::CPU_SLOT)?;
    }
    let user_code_size = compiled.code.len();

    // 3. Patch `_start` to call the initializer and/or zero-argument main.
    let init_target = module.entry_func.and(module.init_func)
        .and_then(|id| compiled.func_id_offsets.get(&id))
        .map(|&offset| user_base_off + offset);
    let entry = module.entry_func.or(module.init_func).expect("validated static entry");
    let main_target = user_base_off + compiled.func_id_offsets[&entry];

    full_text.extend_from_slice(&compiled.code);
    let rodata_vaddr = linux_rodata_address(full_text.len());
    let rodata = build_rodata_const_pool(&compiled.const_pool, rodata_vaddr);
    rt.patch_startup(&mut full_text, init_target, main_target, rodata_vaddr)?;

    // Adjust stack map PC offsets by `user_base_off`
    let stack_maps: Vec<StackMapEntry> = compiled
        .stack_maps
        .into_iter()
        .map(|mut sm| {
            sm.pc_offset += user_base_off as u32;
            sm
        })
        .collect();

    let emit = |lines: &[crate::elf::DebugLineSequence<'_>]| {
        build_elf64_executable_full(target, &full_text, &rodata, descriptors, &stack_maps, meta_bytes, lines)
    };
    let elf_bytes = match (debug, &compiled.locations) {
        (Some(debug), Some(locations)) => locations.with_resolved(user_base_off, debug, emit),
        _ => emit(&[]),
    };

    Ok(StandaloneElfOutput {
        elf_bytes,
        runtime_size: user_base_off,
        user_code_size,
        rodata_size: rodata.len(),
        stack_maps,
    })
}

fn build_standalone_aarch64_linux_elf(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    functions: &HashSet<FuncId>,
    target: TargetTriple,
    descriptors: &[TypeDescriptor],
    meta_bytes: &[u8],
    debug: Option<DebugSources<'_>>,
) -> Result<StandaloneElfOutput, String> {
    let needs_runtime = functions.iter().any(|id| {
        let f = &module.functions[id.0 as usize];
        validate_static_function(f, target, StaticMode::Scalar, |_| {}).is_err()
    });
    if needs_runtime {
        let (mut full_text, rt) = crate::aarch64_rt::start_aarch64_linux_text();
        let user_base_off = full_text.len();
        let mut cg = crate::aarch64::Aarch64Codegen::new_with_runtime(rt.syms, ConstPoolBase::default());
        if debug.is_some() {
            cg.collect_debug_locations();
        }
        let compiled = cg
            .compile_functions_managed(
                module.functions.iter().filter(|f| functions.contains(&f.id)),
                &mut flisp_ir::NativeTypeTags::with_context(type_defs, syms),
            )
            .map_err(|e| static_error(target, e))?;
        let user_code_size = compiled.code.len();
        let init_target = module
            .entry_func
            .and(module.init_func)
            .and_then(|id| compiled.func_id_offsets.get(&id))
            .map(|&offset| user_base_off + offset);
        let entry = module.entry_func.or(module.init_func).expect("validated static entry");
        let main_target = user_base_off + compiled.func_id_offsets[&entry];

        full_text.extend_from_slice(&compiled.code);
        let rodata_vaddr = linux_rodata_address(full_text.len());
        let rodata = crate::aarch64_rt::build_aarch64_rodata_const_pool(&compiled.const_pool, rodata_vaddr);
        rt.patch_startup(&mut full_text, init_target, main_target, rodata_vaddr)?;

        let stack_maps: Vec<StackMapEntry> = compiled
            .stack_maps
            .into_iter()
            .map(|mut sm| {
                sm.pc_offset += user_base_off as u32;
                sm
            })
            .collect();
        let emit = |lines: &[crate::elf::DebugLineSequence<'_>]| {
            build_elf64_executable_full(target, &full_text, &rodata, descriptors, &stack_maps, meta_bytes, lines)
        };
        let elf_bytes = match (debug, &compiled.locations) {
            (Some(debug), Some(locations)) => locations.with_resolved(user_base_off, debug, emit),
            _ => emit(&[]),
        };
        return Ok(StandaloneElfOutput {
            elf_bytes,
            runtime_size: user_base_off,
            user_code_size,
            rodata_size: rodata.len(),
            stack_maps,
        });
    }

    let mut cg = crate::aarch64::Aarch64Codegen::new();
    if debug.is_some() {
        cg.collect_debug_locations();
    }
    let mut compiled = cg.compile_subset(module, functions).map_err(|e| static_error(target, e))?;
    let (entry, bss_bytes) = finalize_scalar_program(
        module, target, &mut compiled.code, &compiled.func_id_offsets, &compiled.global_relocations, 0,
    ).map_err(|e| static_error(target, e))?;
    branch26(i64::from(LINK_START_BYTES) + entry as i64).map_err(|e| static_error(target, e))?;
    let emit = |lines: &[crate::elf::DebugLineSequence<'_>]| {
        build_elf64_executable_with_bss(
            target, &compiled.code, entry, descriptors, &compiled.stack_maps, meta_bytes, bss_bytes, lines,
        )
    };
    let elf_bytes = match (debug, &compiled.locations) {
        (Some(debug), Some(locations)) => locations.with_resolved(LINK_START_BYTES as usize, debug, emit),
        _ => emit(&[]),
    };

    Ok(StandaloneElfOutput {
        elf_bytes,
        runtime_size: LINK_START_BYTES as usize,
        user_code_size: compiled.code.len(),
        rodata_size: 0,
        stack_maps: compiled.stack_maps,
    })
}

fn finalize_scalar_program(
    module: &SsaModule,
    target: TargetTriple,
    code: &mut Vec<u8>,
    offsets: &HashMap<FuncId, usize>,
    relocations: &[(usize, BindingId)],
    pdata_len: usize,
) -> Result<(usize, usize), String> {
    let init = module.init_func.map(|id| offsets[&id]);
    let entry = match (module.entry_func, init) {
        (Some(main), init) => append_initializers(code, target, init.as_slice(), offsets[&main])?,
        (None, Some(init)) => init,
        (None, None) => unreachable!("validated static entry"),
    };
    let layout = ScalarDataLayout::new_with_pdata(target, code.len(), pdata_len);
    let mut globals = HashMap::new();
    for &(site, binding) in relocations {
        let next_offset = globals.len() * 8;
        let offset = *globals.entry(binding).or_insert(next_offset);
        layout.patch(code, site, offset)?;
    }
    Ok((entry, globals.len() * 8))
}

/// Build `.rodata` containing:
/// - `[0..8)`:   virtual address of string pointer table
/// - `[8..16)`:  virtual address of BigInt pointer table
/// - `[16 .. )`: pointer tables followed by 8-byte aligned String and BigInt objects
fn build_rodata_const_pool(pool: &ModuleConstPool, rodata_vaddr: u64) -> Vec<u8> {
    let ns = pool.strings.len();
    let nb = pool.bigints.len();
    let str_table_off = 16usize;
    let big_table_off = str_table_off + ns * 8;
    let mut ro = vec![0u8; big_table_off + nb * 8];
    ro[0..8].copy_from_slice(&(rodata_vaddr + str_table_off as u64).to_le_bytes());
    ro[8..16].copy_from_slice(&(rodata_vaddr + big_table_off as u64).to_le_bytes());
    for (i, s) in pool.strings.iter().enumerate() {
        let offset = append_string_object(&mut ro, s);
        let obj_vaddr = rodata_vaddr + offset as u64;
        let slot = str_table_off + i * 8;
        ro[slot..slot + 8].copy_from_slice(&obj_vaddr.to_le_bytes());
    }
    for (i, b) in pool.bigints.iter().enumerate() {
        let (neg, limbs) = crate::x86_64_bigint::bigint_to_u32_limbs(b);
        let offset = crate::x86_64_bigint::append_bigint_object(&mut ro, neg, &limbs);
        let obj_vaddr = rodata_vaddr + offset as u64;
        let slot = big_table_off + i * 8;
        ro[slot..slot + 8].copy_from_slice(&obj_vaddr.to_le_bytes());
    }
    ro
}

pub(crate) fn append_object_constant(ro: &mut Vec<u8>, constant: &NativeConstant, code_address: u64) -> usize {
    match constant {
        NativeConstant::String(s) => append_string_object(ro, s),
        NativeConstant::BigInt { negative, limbs } => {
            crate::x86_64_bigint::append_bigint_object(ro, *negative, limbs)
        }
        NativeConstant::ClosedFunction { entry } => {
            let offset = ro.len().next_multiple_of(8);
            ro.resize(offset, 0);
            // Same object as rt_alloc_closure with no captures or bitmap words.
            for word in [CLOSURE_HEADER, 1, code_address + u64::from(*entry)] {
                ro.extend_from_slice(&word.to_le_bytes());
            }
            offset
        }
    }
}

pub(crate) fn append_string_object(ro: &mut Vec<u8>, s: &str) -> usize {
    let offset = ro.len().next_multiple_of(8);
    ro.resize(offset, 0);
    ro.extend_from_slice(&STRING_HEADER.to_le_bytes());
    ro.extend_from_slice(&(s.len() as u64).to_le_bytes());
    ro.extend_from_slice(s.as_bytes());
    ro.push(0); // Linux path syscalls also consume these strings as C strings.
    offset
}

// =============================================================================
// Embedded Static x86-64 Linux Syscall Runtime Encoder (SysV ABI, zero libc!)
// =============================================================================

fn emit_x86_64_linux_runtime(base_vaddr: u64) -> (Vec<u8>, LinuxRuntime) {
    let mut c: Vec<u8> = Vec::with_capacity(4096);
    let align16 = |buf: &mut Vec<u8>| {
        while buf.len() % 16 != 0 {
            buf.push(0x90);
        }
    };
    let vaddr = |buf: &Vec<u8>| -> usize { (base_vaddr as usize) + buf.len() };

    // -------------------------------------------------------------------------
    // 0. `_start` at `base_vaddr` (entry point!)
    // -------------------------------------------------------------------------
    // Save argc=[rsp], argv=rsp+8, envp=argv+(argc+1)*8 into BSS
    mov_rm(&mut c, RAX, RSP, 0);
    mov_abs_store(&mut c, BSS_ARGC, RAX);
    // lea rcx, [rsp + 8]
    c.extend_from_slice(&[0x48, 0x8D, 0x4C, 0x24, 0x08]);
    mov_abs_store(&mut c, BSS_ARGV, RCX);
    // envp = argv + (argc + 1) * 8
    c.extend_from_slice(&[0x48, 0x8D, 0x54, 0xC1, 0x08]); // lea rdx, [rcx + rax*8 + 8]
    mov_abs_store(&mut c, BSS_ENVP, RDX);
    // Align rsp to 16 bytes
    c.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16

    // Store .rodata string table pointer into BSS_RODATA_STRS (patched once rodata_vaddr is known!)
    c.extend_from_slice(&[0x48, 0xB8]); // mov rax, imm64
    let rodata_ptr_imm_patch = c.len();
    c.extend_from_slice(&0u64.to_le_bytes());
    mov_abs_store(&mut c, BSS_RODATA_STRS, RAX);

    // Reserve main isolate's private Immix heap + metadata + mark stack + scratch + IsolateState
    mov_ri64(&mut c, RSI, STARTUP_MMAP_BYTES);
    let startup_mmap_failed = emit_anon_mmap(&mut c);
    mov_rr(&mut c, RBX, RAX); // save region base across arch_prctl
    mov_ri64(&mut c, RSI, STARTUP_MMAP_BYTES - ISOLATE_STATE_BYTES);
    add_rr(&mut c, RSI, RBX); // main_iso ptr
    mov_mr(&mut c, RSI, 0, RSI); // [main_iso + 0] = main_iso (ISO_SELF for fs:[0])
    mov_ri64(&mut c, RDI, 0x1002); // ARCH_SET_FS
    emit_syscall(&mut c, 158); // SYS_arch_prctl(ARCH_SET_FS, main_iso)
    // Hardware TLS fs: now points to main_iso!
    mov_abs_store(&mut c, BSS_STACK_TOP, RSP);
    mov_rr(&mut c, RAX, RBX);
    mov_abs_store(&mut c, BSS_ISO_REGION_BASE, RAX);
    mov_abs_store(&mut c, BSS_HEAP_BASE, RAX);
    mov_abs_store(&mut c, BSS_HEAP_CUR, RAX);
    mov_rr(&mut c, RDX, RAX);
    mov_ri64(&mut c, RCX, IMMIX_INITIAL_LIMIT_LINES * 128);
    add_rr(&mut c, RDX, RCX);
    mov_abs_store(&mut c, BSS_HEAP_END, RDX);
    mov_ri64(&mut c, RCX, IMMIX_HEAP_BYTES);
    mov_abs_store(&mut c, BSS_ISO_HEAP_BYTES, RCX);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_LINE_MARKS, RAX);
    mov_ri64(&mut c, RCX, IMMIX_TOTAL_LINES);
    mov_abs_store(&mut c, BSS_ISO_TOTAL_LINES, RCX);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_BLOCK_META, RAX);
    mov_ri64(&mut c, RCX, IMMIX_NUM_BLOCKS);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_MARK_STACK, RAX);
    mov_ri64(&mut c, RCX, MARK_STACK_CAP);
    mov_abs_store(&mut c, BSS_ISO_MARK_STACK_CAP, RCX);
    mov_ri64(&mut c, RCX, REF_BUF_STACK_OFFSET);
    mov_abs_store(&mut c, BSS_ISO_REF_BUF_OFFSET, RCX);
    mov_ri64(&mut c, RCX, MARK_STACK_BYTES);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_SCRATCH_CUR, RAX);
    mov_ri64(&mut c, RCX, SCRATCH_BYTES);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_SCRATCH_END, RAX);
    mov_ri64(&mut c, RAX, IMMIX_INITIAL_LIMIT_LINES);
    mov_abs_store(&mut c, BSS_IMMIX_SCAN_LINE, RAX);
    mov_abs_store(&mut c, BSS_IMMIX_LIMIT_LINE, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_GC_EPOCH, RAX);
    mov_abs_store(&mut c, BSS_ISO_IS_WORKER, RAX);
    mov_ri64(&mut c, RAX, 1);
    mov_abs_store(&mut c, BSS_DELIM_NEXT, RAX);

    // Populate global BSS_RT_TABLE for FLJX eval images compiled by the Rust compiler.
    let init_rt_table_call = {
        c.push(0xE8);
        let p = c.len();
        c.extend_from_slice(&0i32.to_le_bytes());
        p
    };

    // Call `__module_init` (patched or NOP'd)
    c.push(0xE8);
    let init_call_patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());

    // Call `main` (patched)
    c.push(0xE8);
    let main_call_patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());

    // SYS_exit_group(rax)
    mov_rr(&mut c, RDI, RAX);
    mov_ri64(&mut c, RAX, 231); // SYS_exit_group
    c.extend_from_slice(&[0x0F, 0x05]);
    c.push(0xF4); // hlt

    // -------------------------------------------------------------------------
    // 1. Lock-Free Per-Isolate Immix Allocator `bump_alloc(bytes: rdi) -> rax`
    //    16-byte hidden GC prefix: [raw+0]=total_size, [raw+8]=(GC_MAGIC_HI<<32)|epoch
    //    Returns user_ptr = raw + 16 (16-byte aligned, zeroed payload!).
    //    Preserves rsi, rdx, rcx, r8, r9, and all callee-saved registers.
    // -------------------------------------------------------------------------
    align16(&mut c);
    let bump_alloc_off = c.len();
    // total = align16(rdi + 16) = (rdi + 31) & -16
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 31]); // add rdi, 31
    let align_overflow = emit_jcc_rel32(&mut c, 0x82); // jc
    c.extend_from_slice(&[0x48, 0x83, 0xE7, 0xF0]); // and rdi, -16
    cmp_ri32(&mut c, RDI, IMMIX_LARGE_THRESHOLD as i32);
    let too_large = emit_jcc_rel32(&mut c, 0x87); // ja -> large_alloc
    mov_abs_load(&mut c, RAX, BSS_HEAP_CUR);
    test_rr(&mut c, RAX, RAX);
    let no_cur_hole = emit_jcc_rel32(&mut c, 0x84); // jz -> slow_path
    mov_rr(&mut c, R11, RAX);
    add_rr(&mut c, R11, RDI);
    let cursor_overflow = emit_jcc_rel32(&mut c, 0x82); // jc
    mov_abs_load(&mut c, R10, BSS_HEAP_END);
    cmp_rr(&mut c, R11, R10);
    let heap_exhausted = emit_jcc_rel32(&mut c, 0x87); // ja -> slow_path
    // Fast path commit:
    mov_abs_store(&mut c, BSS_HEAP_CUR, R11);
    mov_abs_load(&mut c, R10, BSS_HEAP_ALLOCATED);
    add_rr(&mut c, R10, RDI);
    mov_abs_store(&mut c, BSS_HEAP_ALLOCATED, R10);
    mov_mr(&mut c, RAX, 0, RDI); // [raw+0] = total_size
    mov_ri64(&mut c, R10, (GC_MAGIC_HI << 32) as i64);
    mov_mr(&mut c, RAX, 8, R10); // [raw+8] = magic|0
    mov_abs_load(&mut c, R10, BSS_GC_EPOCH);
    test_rr(&mut c, R10, R10);
    let fast_fresh = emit_jcc_rel32(&mut c, 0x84); // jz: pre-first-GC pages already OS-zeroed!
    // Zero recycled payload [raw+16 .. raw+total] while preserving rcx
    c.extend_from_slice(&[0x51, 0x50]); // push rcx; push rax
    mov_rr(&mut c, RCX, RDI);
    lea_rm(&mut c, RDI, RAX, 16);
    c.extend_from_slice(&[0x48, 0x83, 0xE9, 16, 0x48, 0xC1, 0xE9, 3]); // sub rcx,16; shr rcx,3
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]); // cld; rep stosq
    c.extend_from_slice(&[0x58, 0x59]); // pop rax; pop rcx
    patch_rel32_here(&mut c, fast_fresh);
    add_ri32(&mut c, RAX, 16);
    c.push(0xC3); // ret

    // Slow path: Immix hole finder -> GC collect -> large/overflow mmap fallback.
    // Push 11 regs (rbx, rbp, rsi, rdx, rcx, r8, r9, r12, r13, r14, r15) -> RSP%16==0!
    let gc_collect_call_patch;
    patch_rel32_here(&mut c, no_cur_hole);
    patch_rel32_here(&mut c, heap_exhausted);
    c.extend_from_slice(&[
        0x53, 0x55, 0x56, 0x52, 0x51, 0x41, 0x50, 0x41, 0x51, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56,
        0x41, 0x57,
    ]);
    mov_rr(&mut c, R12, RDI); // total_size
    lea_rm(&mut c, R13, R12, 127);
    c.extend_from_slice(&[0x49, 0xC1, 0xED, 7]); // r13 = lines_needed = (total + 127) >> 7
    xor_rr(&mut c, R14, R14); // r14 = did_gc = 0

    let scan_hole_loop = c.len();
    mov_abs_load(&mut c, R15, BSS_IMMIX_SCAN_LINE);
    mov_abs_load(&mut c, RDI, BSS_LINE_MARKS);
    mov_abs_load(&mut c, RSI, BSS_IMMIX_LIMIT_LINE);

    let line_find_zero = c.len();
    cmp_rr(&mut c, R15, RSI);
    let scan_exhausted = emit_jcc_rel32(&mut c, 0x83); // jae
    c.extend_from_slice(&[0x42, 0x80, 0x3C, 0x3F, 0x00]); // cmp byte [rdi+r15], 0
    let line_is_free = emit_jcc_rel32(&mut c, 0x84); // je
    add_ri32(&mut c, R15, 1);
    jmp_local(&mut c, line_find_zero);

    patch_rel32_here(&mut c, line_is_free);
    mov_rr(&mut c, RBX, R15); // run_start
    mov_rr(&mut c, R10, R15);
    c.extend_from_slice(&[0x49, 0x81, 0xCA, 0xFF, 0x00, 0x00, 0x00]); // or r10, 255
    add_ri32(&mut c, R10, 1); // block_end = (run_start | 255) + 1
    let run_extend = c.len();
    cmp_rr(&mut c, R15, R10);
    let run_done_blk = emit_jcc_rel32(&mut c, 0x83); // jae
    c.extend_from_slice(&[0x42, 0x80, 0x3C, 0x3F, 0x00]); // cmp byte [rdi+r15], 0
    let run_done_marked = emit_jcc_rel32(&mut c, 0x85); // jne
    add_ri32(&mut c, R15, 1);
    jmp_local(&mut c, run_extend);

    patch_rel32_here(&mut c, run_done_blk);
    patch_rel32_here(&mut c, run_done_marked);
    mov_rr(&mut c, RAX, R15);
    sub_rr(&mut c, RAX, RBX);
    cmp_rr(&mut c, RAX, R13);
    let hole_too_small = emit_jcc_rel32(&mut c, 0x82); // jb
    // Hole found! [run_start .. r15)
    mov_abs_store(&mut c, BSS_IMMIX_SCAN_LINE, R15);
    mov_abs_load(&mut c, R10, BSS_HEAP_BASE);
    c.extend_from_slice(&[0x48, 0xC1, 0xE3, 7]); // shl rbx, 7
    add_rr(&mut c, RBX, R10); // cur = heap_base + run_start*128
    c.extend_from_slice(&[0x49, 0xC1, 0xE7, 7]); // shl r15, 7
    add_rr(&mut c, R15, R10); // end = heap_base + r15*128
    mov_rr(&mut c, R11, RBX);
    add_rr(&mut c, R11, R12);
    mov_abs_store(&mut c, BSS_HEAP_CUR, R11);
    mov_abs_store(&mut c, BSS_HEAP_END, R15);
    mov_abs_load(&mut c, R10, BSS_HEAP_ALLOCATED);
    add_rr(&mut c, R10, R12);
    mov_abs_store(&mut c, BSS_HEAP_ALLOCATED, R10);
    // Zero payload [rbx+16 .. rbx+r12]
    lea_rm(&mut c, RDI, RBX, 16);
    mov_rr(&mut c, RCX, R12);
    c.extend_from_slice(&[0x48, 0x83, 0xE9, 16, 0x48, 0xC1, 0xE9, 3]);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]);
    mov_mr(&mut c, RBX, 0, R12);
    mov_ri64(&mut c, R10, (GC_MAGIC_HI << 32) as i64);
    mov_mr(&mut c, RBX, 8, R10);
    lea_rm(&mut c, RAX, RBX, 16);
    let slow_epilogue = c.len();
    c.extend_from_slice(&[
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x41, 0x59, 0x41, 0x58, 0x59, 0x5A, 0x5E,
        0x5D, 0x5B, 0xC3,
    ]);

    patch_rel32_here(&mut c, hole_too_small);
    jmp_local(&mut c, line_find_zero);

    // Exhausted all Immix lines on this isolate's private heap:
    //   r14 == 0 -> attempt auto Sticky-Immix minor/major GC (rdi=0)
    //   r14 == 1 -> force full Major Immix GC (rdi=1)
    //   r14 >= 2 -> fall back to OS large mmap
    patch_rel32_here(&mut c, scan_exhausted);
    cmp_ri32(&mut c, R14, 2);
    let already_collected = emit_jcc_rel32(&mut c, 0x83); // jae -> large_alloc_saved
    mov_rr(&mut c, RDI, R14);
    add_ri32(&mut c, R14, 1);
    c.push(0xE8);
    gc_collect_call_patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    jmp_local(&mut c, scan_hole_loop);

    // Large / overflow allocation path via SYS_mmap, linked onto isolate's BSS_LARGE_LIST.
    // Layout: [raw+0]=next, [raw+8]=os_size, [raw+16]=total_size|(1<<62), [raw+24]=magic|0, user=raw+32.
    patch_rel32_here(&mut c, too_large);
    c.extend_from_slice(&[
        0x53, 0x55, 0x56, 0x52, 0x51, 0x41, 0x50, 0x41, 0x51, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56,
        0x41, 0x57,
    ]);
    mov_rr(&mut c, R12, RDI); // total_size
    patch_rel32_here(&mut c, already_collected);
    lea_rm(&mut c, RBX, R12, 16 + PAGE_SIZE as i32 - 1);
    and_ri32(&mut c, RBX, !(PAGE_SIZE as i32 - 1)); // page-aligned os_size for munmap
    mov_rr(&mut c, RSI, RBX);
    let refilling_mmap_failed = emit_anon_mmap(&mut c);
    mov_abs_load(&mut c, R10, BSS_LARGE_LIST);
    mov_mr(&mut c, RAX, 0, R10); // next
    mov_mr(&mut c, RAX, 8, RBX); // os_size
    mov_ri64(&mut c, R10, 1i64 << 62);
    c.extend_from_slice(&[0x4D, 0x09, 0xE2]); // or r10, r12
    mov_mr(&mut c, RAX, 16, R10); // [user-16] = total_size | IS_LARGE
    mov_ri64(&mut c, R10, (GC_MAGIC_HI << 32) as i64);
    mov_mr(&mut c, RAX, 24, R10); // [user-8] = magic | 0
    mov_abs_store(&mut c, BSS_LARGE_LIST, RAX);
    mov_abs_load(&mut c, R10, BSS_HEAP_ALLOCATED);
    add_rr(&mut c, R10, R12);
    mov_abs_store(&mut c, BSS_HEAP_ALLOCATED, R10);
    add_ri32(&mut c, RAX, 32);
    jmp_local(&mut c, slow_epilogue);

    let allocation_failed = c.len();
    for jump in [startup_mmap_failed, align_overflow, cursor_overflow, refilling_mmap_failed] {
        patch_rel32(&mut c, jump, allocation_failed);
    }
    mov_ri64(&mut c, RDI, 2);
    mov_ri64(&mut c, RAX, 231); // SYS_exit_group
    c.extend_from_slice(&[0x0F, 0x05, 0xF4]); // syscall; hlt

    // -------------------------------------------------------------------------
    // 1a. Cross-Isolate Deep Graph Export & Import (`rt_isolate_export` / `rt_isolate_import`)
    //     Lock-free Cheney BFS serialization into/from mmap-allocated transfer slabs.
    //     Tagging: handle & 1 == 0 -> zero-copy pass-through; handle & 1 == 1 -> slab | 1.
    // -------------------------------------------------------------------------
    align16(&mut c);
    let is_in_my_heap_off = c.len();
    test_rr(&mut c, RAX, RAX);
    let ih_no1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xA8, 0x0F]); // test al, 15
    let ih_no2 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RCX, RAX);
    sub_rr(&mut c, RCX, R15);
    cmp_ri32(&mut c, RCX, 16);
    let ih_chk_large1 = emit_jcc_rel32(&mut c, 0x82);
    cmp_rr(&mut c, RCX, R14);
    let ih_chk_large2 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let ih_yes1 = emit_jcc_rel32(&mut c, 0x88); // js
    c.extend_from_slice(&[0x48, 0xC1, 0xEA, 32]); // shr rdx, 32
    cmp_ri32(&mut c, RDX, GC_MAGIC_HI as i32);
    let ih_yes2 = emit_jcc_rel32(&mut c, 0x84);
    let ih_no_jmp1 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ih_chk_large1);
    patch_rel32_here(&mut c, ih_chk_large2);
    mov_ri64(&mut c, RCX, 0x10000);
    cmp_rr(&mut c, RAX, RCX);
    let ih_no3 = emit_jcc_rel32(&mut c, 0x82);
    mov_abs_load(&mut c, RCX, BSS_LARGE_LIST);
    let ih_large_lp = c.len();
    test_rr(&mut c, RCX, RCX);
    let ih_no4 = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, RDX, RCX, 32);
    cmp_rr(&mut c, RDX, RAX);
    let ih_yes3 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RCX, RCX, 0);
    jmp_local(&mut c, ih_large_lp);
    for j in [ih_yes1, ih_yes2, ih_yes3] {
        patch_rel32_here(&mut c, j);
    }
    mov_ri64(&mut c, R10, 1);
    c.push(0xC3);
    for j in [ih_no1, ih_no2, ih_no3, ih_no4, ih_no_jmp1] {
        patch_rel32_here(&mut c, j);
    }
    xor_rr(&mut c, R10, R10);
    c.push(0xC3);

    align16(&mut c);
    let export_enqueue_off = c.len();
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let eq_ret1 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let eq_ret2 = emit_jcc_rel32(&mut c, 0x88);
    mov_abs_load(&mut c, R10, BSS_ISO_MARK_STACK_CAP);
    c.extend_from_slice(&[0x49, 0xD1, 0xEA]); // shr r10, 1
    cmp_rr(&mut c, RBP, R10);
    let eq_ov = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, eq_ov, allocation_failed);
    mov_rm32(&mut c, R10, RAX, -16); // clean 32-bit sz (masks hash/dirty/gray bits)
    mov_rr(&mut c, RCX, RBP);
    add_rr(&mut c, RCX, RBP);
    add_rr(&mut c, RCX, RBP);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_rr(&mut c, RCX, R13);
    lea_rm(&mut c, R11, R12, 16);
    mov_mr(&mut c, RCX, 0, RAX);
    mov_mr(&mut c, RCX, 8, RDX);
    mov_mr(&mut c, RCX, 16, R11);
    mov_ri64(&mut c, RDX, 1i64 << 63);
    c.extend_from_slice(&[0x49, 0x09, 0xD3]);
    mov_mr(&mut c, RAX, -8, R11);
    add_rr(&mut c, R12, R10);
    add_ri32(&mut c, RBP, 1);
    patch_rel32_here(&mut c, eq_ret1);
    patch_rel32_here(&mut c, eq_ret2);
    c.push(0xC3);

    // `rt_isolate_export(val: rdi) -> rax` (SysV ABI; rejects capturing closures)
    align16(&mut c);
    let rt_isolate_export_off = c.len();
    xor_rr(&mut c, RSI, RSI); // allow_closures = 0
    let exp_entry_jmp = emit_jmp_rel32(&mut c);

    // `rt_isolate_export_closure(val: rdi) -> rax` (SysV ABI; deep-exports isolate entry closure + captures)
    align16(&mut c);
    let rt_isolate_export_closure_off = c.len();
    mov_ri64(&mut c, RSI, 1); // allow_closures = 1
    patch_rel32_here(&mut c, exp_entry_jmp);
    // Push 6 callee-saved regs (rbx, rbp, r12..r15) -> RSP%16==8; sub rsp, 24 -> RSP%16==0 ([rsp+0]=slab, [rsp+8]=allow_closures)
    c.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 24]);
    mov_mr(&mut c, RSP, 8, RSI); // save allow_closures flag
    mov_abs_load(&mut c, R15, BSS_HEAP_BASE);
    mov_abs_load(&mut c, R14, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE6, 7]); // shl r14, 7 (committed Immix bytes)
    mov_abs_load(&mut c, R13, BSS_MARK_STACK);
    mov_rr(&mut c, RAX, RDI);
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let exp_passthrough = emit_jcc_rel32(&mut c, 0x84);
    mov_ri64(&mut c, R12, 64);
    xor_rr(&mut c, RBP, RBP);
    xor_rr(&mut c, RBX, RBX);
    call_local(&mut c, export_enqueue_off);
    let exp_bfs_lp = c.len();
    cmp_rr(&mut c, RBX, RBP);
    let exp_bfs_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]);
    add_rr(&mut c, RCX, R13);
    mov_rm(&mut c, RSI, RCX, 0);
    add_ri32(&mut c, RBX, 1);
    mov_rm(&mut c, RAX, RSI, 0);
    cmp_ri32(&mut c, RAX, STRING_HEADER as i32);
    let exp_pf1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, BIGINT_HEADER as i32);
    let exp_pf2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let exp_pf_frozen = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let exp_ref_frozen = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_BUF_HEADER as i32);
    let exp_nonsend_pbuf = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, CELL_HEADER as i32);
    let exp_nonsend1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, SLICE_HEADER as i32);
    let exp_nonsend_slice = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, CLOSURE_HEADER as i32);
    let exp_not_clo = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDX, RSI, 8);
    cmp_ri32(&mut c, RDX, 1);
    let exp_pf4 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RSP, 8); // allow_closures flag
    test_rr(&mut c, RDX, RDX);
    let exp_clo_as_sum = emit_jcc_rel32(&mut c, 0x85);
    let exp_nonsend2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_not_clo);
    cmp_ri32(&mut c, RAX, RECORD_HEADER as i32);
    let exp_is_rec = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, SUM_HEADER as i32);
    let exp_is_sum = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, ANY_BOX_HEADER as i32);
    let exp_is_any = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_BUF_HEADER as i32);
    let exp_nonsend_rbuf = emit_jcc_rel32(&mut c, 0x84);
    mov_rm32(&mut c, R9, RSI, -16);
    add_ri32(&mut c, R9, -16);
    add_rr(&mut c, R9, RSI);
    lea_rm(&mut c, R8, RSI, 8);
    let exp_range_ready1 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_is_rec);
    lea_rm(&mut c, R8, RSI, 16);
    mov_rm(&mut c, R9, RSI, 8);
    let exp_bm_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_is_sum);
    patch_rel32_here(&mut c, exp_clo_as_sum);
    lea_rm(&mut c, R8, RSI, 24);
    mov_rm(&mut c, R9, RSI, 8);
    add_ri32(&mut c, R9, -1);
    patch_rel32_here(&mut c, exp_bm_ready);
    xor_rr(&mut c, R10, R10);
    let exp_bw_lp = c.len();
    mov_rr(&mut c, RCX, R9);
    sub_rr(&mut c, RCX, R10);
    mov_rr(&mut c, RDX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]);
    cmp_rr(&mut c, RCX, RDX);
    let exp_bw_done = emit_jcc_rel32(&mut c, 0x86);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, exp_bw_lp);
    patch_rel32_here(&mut c, exp_bw_done);
    mov_rr(&mut c, R9, RCX);
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 3]);
    add_rr(&mut c, R11, R8);
    xor_rr(&mut c, R10, R10);
    let exp_bm_lp = c.len();
    cmp_rr(&mut c, R10, R9);
    let exp_bm_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]);
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xCB]);
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]);
    let exp_bm_skip = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4B, 0x8B, 0x04, 0xD0]);
    c.extend_from_slice(&[0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]);
    call_local(&mut c, export_enqueue_off);
    c.extend_from_slice(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58]);
    patch_rel32_here(&mut c, exp_bm_skip);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, exp_bm_lp);
    patch_rel32_here(&mut c, exp_is_any);
    mov_rm(&mut c, RCX, RSI, 8);
    cmp_ri32(&mut c, RCX, 15);
    let exp_any_sc1 = emit_jcc_rel32(&mut c, 0x86);
    cmp_ri32(&mut c, RCX, 18);
    let exp_any_sc2 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RCX, -36);
    cmp_ri32(&mut c, RCX, 3);
    let exp_any_sc3 = emit_jcc_rel32(&mut c, 0x86);
    lea_rm(&mut c, R8, RSI, 16);
    lea_rm(&mut c, R9, RSI, 24);
    let exp_range_ready2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_ref_frozen);
    lea_rm(&mut c, R8, RSI, 24);
    mov_rm(&mut c, R9, RSI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 3]);
    add_rr(&mut c, R9, R8);
    patch_rel32_here(&mut c, exp_range_ready1);
    patch_rel32_here(&mut c, exp_range_ready2);
    let exp_slot_lp = c.len();
    cmp_rr(&mut c, R8, R9);
    let exp_slot_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RAX, R8, 0);
    call_local(&mut c, export_enqueue_off);
    add_ri32(&mut c, R8, 8);
    jmp_local(&mut c, exp_slot_lp);
    for j in [exp_pf1, exp_pf2, exp_pf_frozen, exp_pf4, exp_any_sc1, exp_any_sc2, exp_any_sc3, exp_bm_done, exp_slot_done] {
        patch_rel32_here(&mut c, j);
    }
    jmp_local(&mut c, exp_bfs_lp);
    patch_rel32_here(&mut c, exp_nonsend_pbuf);
    patch_rel32_here(&mut c, exp_nonsend_rbuf);
    patch_rel32_here(&mut c, exp_nonsend1);
    patch_rel32_here(&mut c, exp_nonsend_slice);
    patch_rel32_here(&mut c, exp_nonsend2);
    mov_ri64(&mut c, RAX, -1);
    mov_mr(&mut c, RSP, 0, RAX);
    let exp_nonsend_jmp = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_bfs_done);

    // Pass 2: mmap exact-size Transfer Slab
    lea_rm(&mut c, RBX, R12, 4095);
    c.extend_from_slice(&[0x48, 0x81, 0xE3, 0x00, 0xF0, 0xFF, 0xFF]);
    mov_rr(&mut c, RSI, RBX);
    let exp_mmap_fail = emit_anon_mmap(&mut c);
    patch_rel32(&mut c, exp_mmap_fail, allocation_failed);
    mov_mr(&mut c, RSP, 0, RAX);
    mov_ri64(&mut c, R10, SLAB_MAGIC as i64);
    mov_mr(&mut c, RAX, 0, R10);
    mov_mr(&mut c, RAX, 8, RBX);
    mov_mr(&mut c, RAX, 16, R12);
    mov_ri64(&mut c, R10, 80);
    mov_mr(&mut c, RAX, 24, R10);
    mov_mr(&mut c, RAX, 32, RBP);

    xor_rr(&mut c, RBX, RBX);
    let exp_cp_lp = c.len();
    cmp_rr(&mut c, RBX, RBP);
    let exp_cp_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]);
    add_rr(&mut c, RCX, R13);
    mov_rm(&mut c, R12, RCX, 0);
    mov_rm(&mut c, R11, RCX, 16);
    mov_rm32(&mut c, R10, R12, -16);
    mov_rm(&mut c, RAX, RSP, 0);
    mov_rr(&mut c, RDI, RAX);
    add_rr(&mut c, RDI, R11);
    add_ri32(&mut c, RDI, -16);
    lea_rm(&mut c, RSI, R12, -16);
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]);
    mov_rm(&mut c, RDI, RSP, 0);
    add_rr(&mut c, RDI, R11);
    mov_mr(&mut c, RDI, -16, R10);
    mov_ri64(&mut c, RAX, (GC_MAGIC_HI << 32) as i64);
    mov_mr(&mut c, RDI, -8, RAX);
    mov_rm(&mut c, RAX, RDI, 0);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let exp_is_pf_fb = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let exp_not_fb = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, exp_is_pf_fb);
    lea_rm(&mut c, RDX, RDI, 24);
    mov_mr(&mut c, RDI, 16, RDX);
    patch_rel32_here(&mut c, exp_not_fb);
    cmp_ri32(&mut c, RAX, STRING_HEADER as i32);
    let exp_rel_pf1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, BIGINT_HEADER as i32);
    let exp_rel_pf2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_BUF_HEADER as i32);
    let exp_rel_pf3 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let exp_rel_pf4 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let exp_rel_rfb = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, CLOSURE_HEADER as i32);
    let exp_rel_clo = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, RECORD_HEADER as i32);
    let exp_rel_rec = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, SUM_HEADER as i32);
    let exp_rel_sum = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, ANY_BOX_HEADER as i32);
    let exp_rel_any = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_BUF_HEADER as i32);
    let exp_rel_refbuf = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, R8, RDI, 8);
    lea_rm(&mut c, R9, R10, -16);
    add_rr(&mut c, R9, RDI);
    let exp_rel_ready1 = emit_jmp_rel32(&mut c);
    // Bitmap-precise RECORD (fields @ +16) / SUM & CLOSURE (prefix @ +16, fields/captures @ +24)
    patch_rel32_here(&mut c, exp_rel_rec);
    lea_rm(&mut c, R8, RDI, 16);
    mov_rm(&mut c, R9, RDI, 8);
    let exp_rel_bm_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_rel_sum);
    patch_rel32_here(&mut c, exp_rel_clo);
    lea_rm(&mut c, R8, RDI, 24);
    mov_rm(&mut c, R9, RDI, 8);
    add_ri32(&mut c, R9, -1);
    patch_rel32_here(&mut c, exp_rel_bm_ready);
    xor_rr(&mut c, RSI, RSI); // bwords = 0
    let exp_rbw_lp = c.len();
    mov_rr(&mut c, RCX, R9);
    sub_rr(&mut c, RCX, RSI);
    mov_rr(&mut c, RDX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]);
    cmp_rr(&mut c, RCX, RDX);
    let exp_rbw_done = emit_jcc_rel32(&mut c, 0x86);
    add_ri32(&mut c, RSI, 1);
    jmp_local(&mut c, exp_rbw_lp);
    patch_rel32_here(&mut c, exp_rbw_done);
    mov_rr(&mut c, R9, RCX);
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 3]);
    add_rr(&mut c, R11, R8);
    xor_rr(&mut c, RSI, RSI);
    let exp_rbm_lp = c.len();
    cmp_rr(&mut c, RSI, R9);
    let exp_rbm_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]);
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xCB]); // mov rax, [r11 + rcx*8]
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let exp_rbm_skip1 = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xF0]); // mov rax, [r8 + rsi*8]
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let exp_rbm_skip2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let exp_rbm_skip3 = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, RCX, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x48, 0x21, 0xCA]);
    mov_rm(&mut c, RCX, RSP, 0);
    add_rr(&mut c, RDX, RCX);
    c.extend_from_slice(&[0x49, 0x89, 0x14, 0xF0]); // mov [r8 + rsi*8], rdx
    patch_rel32_here(&mut c, exp_rbm_skip1);
    patch_rel32_here(&mut c, exp_rbm_skip2);
    patch_rel32_here(&mut c, exp_rbm_skip3);
    add_ri32(&mut c, RSI, 1);
    jmp_local(&mut c, exp_rbm_lp);
    patch_rel32_here(&mut c, exp_rel_any);
    mov_rm(&mut c, RCX, RDI, 8);
    cmp_ri32(&mut c, RCX, 15);
    let exp_rel_any_sc1 = emit_jcc_rel32(&mut c, 0x86);
    cmp_ri32(&mut c, RCX, 18);
    let exp_rel_any_sc2 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RCX, -36);
    cmp_ri32(&mut c, RCX, 3);
    let exp_rel_any_sc3 = emit_jcc_rel32(&mut c, 0x86);
    lea_rm(&mut c, R8, RDI, 16);
    lea_rm(&mut c, R9, RDI, 24);
    let exp_rel_ready2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_rel_rfb);
    lea_rm(&mut c, R8, RDI, 24);
    mov_rm(&mut c, R9, RDI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 3]);
    add_rr(&mut c, R9, R8);
    let exp_rel_ready3 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_rel_refbuf);
    lea_rm(&mut c, R8, RDI, 16);
    mov_rm(&mut c, R9, RDI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 3]);
    add_rr(&mut c, R9, R8);
    patch_rel32_here(&mut c, exp_rel_ready1);
    patch_rel32_here(&mut c, exp_rel_ready2);
    patch_rel32_here(&mut c, exp_rel_ready3);
    let exp_rel_lp = c.len();
    cmp_rr(&mut c, R8, R9);
    let exp_rel_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RAX, R8, 0);
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let exp_rel_skip1 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let exp_rel_skip2 = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, RCX, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x48, 0x21, 0xCA]);
    mov_rm(&mut c, RCX, RSP, 0);
    add_rr(&mut c, RDX, RCX);
    mov_mr(&mut c, R8, 0, RDX);
    patch_rel32_here(&mut c, exp_rel_skip1);
    patch_rel32_here(&mut c, exp_rel_skip2);
    add_ri32(&mut c, R8, 8);
    jmp_local(&mut c, exp_rel_lp);
    for j in [exp_rel_pf1, exp_rel_pf2, exp_rel_pf3, exp_rel_pf4, exp_rel_any_sc1, exp_rel_any_sc2, exp_rel_any_sc3, exp_rbm_done, exp_rel_done] {
        patch_rel32_here(&mut c, j);
    }
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, exp_cp_lp);
    patch_rel32_here(&mut c, exp_cp_done);

    patch_rel32_here(&mut c, exp_nonsend_jmp);
    xor_rr(&mut c, RBX, RBX);
    let exp_rst_lp = c.len();
    cmp_rr(&mut c, RBX, RBP);
    let exp_rst_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]);
    add_rr(&mut c, RCX, R13);
    mov_rm(&mut c, RAX, RCX, 0);
    mov_rm(&mut c, RDX, RCX, 8);
    mov_mr(&mut c, RAX, -8, RDX);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, exp_rst_lp);
    patch_rel32_here(&mut c, exp_rst_done);

    mov_rm(&mut c, RAX, RSP, 0);
    c.extend_from_slice(&[0x48, 0x83, 0xC8, 0x01]);
    patch_rel32_here(&mut c, exp_passthrough);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 24, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    // `rt_isolate_import(handle: rdi) -> rax` (SysV ABI)
    align16(&mut c);
    let rt_isolate_import_off = c.len();
    // Guard against `-1` (u64::MAX) non-sendable sentinel before masking bit 0 and dereferencing!
    cmp_ri32(&mut c, RDI, -1);
    let imp_not_sentinel = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RAX, RDI);
    c.push(0xC3);
    patch_rel32_here(&mut c, imp_not_sentinel);
    c.extend_from_slice(&[0x40, 0xF6, 0xC7, 0x01]); // test dil, 1
    let imp_is_slab = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RAX, RDI);
    c.push(0xC3);
    patch_rel32_here(&mut c, imp_is_slab);
    mov_ri64(&mut c, RAX, 0x10000);
    cmp_rr(&mut c, RDI, RAX);
    let imp_ptr_ok = emit_jcc_rel32(&mut c, 0x83); // jae
    mov_rr(&mut c, RAX, RDI);
    c.push(0xC3);
    patch_rel32_here(&mut c, imp_ptr_ok);
    c.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 8]);
    mov_rr(&mut c, R12, RDI);
    c.extend_from_slice(&[0x49, 0x83, 0xE4, 0xFE]); // and r12, -2
    mov_rm(&mut c, RAX, R12, 0);
    mov_ri64(&mut c, RDX, SLAB_MAGIC as i64);
    cmp_rr(&mut c, RAX, RDX);
    let imp_magic_ok = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RAX, RDI);
    let imp_bad_magic = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, imp_magic_ok);
    mov_rm(&mut c, R13, R12, 16);
    add_rr(&mut c, R13, R12);
    mov_rm(&mut c, R14, R12, 32);
    xor_rr(&mut c, RBP, RBP);
    xor_rr(&mut c, R15, R15);
    cmp_ri32(&mut c, R14, 1);
    let imp_single_obj = emit_jcc_rel32(&mut c, 0x86);
    mov_rr(&mut c, RDI, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]); // shl rdi, 3
    add_ri32(&mut c, RDI, 16);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RBP, RAX);
    xor_rr(&mut c, R10, R10); // header = 0 (pinned conservative scan of all imported slots!)
    mov_mr(&mut c, RBP, 0, R10);
    mov_mr(&mut c, RBP, 8, R14);
    lea_rm(&mut c, R15, RBP, 16);
    patch_rel32_here(&mut c, imp_single_obj);

    lea_rm(&mut c, RBX, R12, 64);
    let imp_p1_lp = c.len();
    cmp_rr(&mut c, RBX, R13);
    let imp_p1_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, R8, RBX, 0);
    lea_rm(&mut c, RDI, R8, -16);
    call_local(&mut c, bump_alloc_off);
    mov_mr(&mut c, RBX, 8, RAX);
    test_rr(&mut c, R15, R15);
    let imp_no_pin = emit_jcc_rel32(&mut c, 0x84);
    mov_mr(&mut c, R15, 0, RAX);
    add_ri32(&mut c, R15, 8);
    // Sticky-Immix write barrier for `pin_holder` (RBP): if a mid-Pass-1 minor GC matured
    // `pin_holder`, record it in BSS_REMSET so a subsequent minor GC traces newly appended objects.
    // Preserves RAX (new_user), R8 (sz), RBX, R12..R15, RBP.
    mov_abs_load(&mut c, R9, BSS_GC_EPOCH);
    test_rr(&mut c, R9, R9);
    let p1_wb_d1 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RCX, RBP, -8);
    mov_rr(&mut c, R10, RCX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]); // shr r10, 32
    cmp_ri32(&mut c, R10, GC_MAGIC_HI as i32);
    let p1_wb_d2 = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x44, 0x39, 0xC9]); // cmp ecx, r9d
    let p1_wb_d3 = emit_jcc_rel32(&mut c, 0x85); // pin_holder still young -> skip
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x65, 0xF0, 61]); // bt qword [rbp - 16], 61
    let p1_wb_d4 = emit_jcc_rel32(&mut c, 0x82); // jc -> already remembered
    mov_abs_load(&mut c, R10, BSS_REMSET_COUNT);
    cmp_ri32(&mut c, R10, REMSET_CAPACITY);
    let p1_wb_ov = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x6D, 0xF0, 61]); // bts qword [rbp - 16], 61
    mov_abs_lea(&mut c, R11, BSS_REMSET);
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_rr(&mut c, RCX, R11);
    mov_mr(&mut c, RCX, 0, RBP);
    add_ri32(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_REMSET_COUNT, R10);
    let p1_wb_d5 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, p1_wb_ov);
    mov_ri64(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_REMSET_OVERFLOW, R10);
    for j in [p1_wb_d1, p1_wb_d2, p1_wb_d3, p1_wb_d4, p1_wb_d5] {
        patch_rel32_here(&mut c, j);
    }
    patch_rel32_here(&mut c, imp_no_pin);
    mov_rr(&mut c, RDI, RAX);
    lea_rm(&mut c, RSI, RBX, 16);
    lea_rm(&mut c, RCX, R8, -16);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]);
    add_rr(&mut c, RBX, R8);
    jmp_local(&mut c, imp_p1_lp);
    patch_rel32_here(&mut c, imp_p1_done);

    lea_rm(&mut c, R14, R12, 80);
    lea_rm(&mut c, RBX, R12, 64);
    let imp_p2_lp = c.len();
    cmp_rr(&mut c, RBX, R13);
    let imp_p2_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, R10, RBX, 0);
    mov_rm(&mut c, RDI, RBX, 8);
    lea_rm(&mut c, RSI, RBX, 16);
    mov_rm(&mut c, RAX, RDI, 0);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let imp_is_pf_fb = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let imp_not_fb = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, imp_is_pf_fb);
    lea_rm(&mut c, RDX, RDI, 24);
    mov_mr(&mut c, RDI, 16, RDX);
    patch_rel32_here(&mut c, imp_not_fb);
    cmp_ri32(&mut c, RAX, STRING_HEADER as i32);
    let imp_pf1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, BIGINT_HEADER as i32);
    let imp_pf2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_BUF_HEADER as i32);
    let imp_pf3 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let imp_pf4 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let imp_rfb = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, CLOSURE_HEADER as i32);
    let imp_clo = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, RECORD_HEADER as i32);
    let imp_rec = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, SUM_HEADER as i32);
    let imp_sum = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, ANY_BOX_HEADER as i32);
    let imp_any = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_BUF_HEADER as i32);
    let imp_refbuf = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, R8, RDI, 8);
    lea_rm(&mut c, R9, R10, -16);
    add_rr(&mut c, R9, RDI);
    let imp_rng1 = emit_jmp_rel32(&mut c);
    // Bitmap-precise RECORD / SUM & CLOSURE fixup (preserves R10=sz, R12..R14, RBX, RBP!)
    patch_rel32_here(&mut c, imp_rec);
    lea_rm(&mut c, R8, RDI, 16);
    mov_rm(&mut c, R9, RDI, 8);
    let imp_bm_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, imp_sum);
    patch_rel32_here(&mut c, imp_clo);
    lea_rm(&mut c, R8, RDI, 24);
    mov_rm(&mut c, R9, RDI, 8);
    add_ri32(&mut c, R9, -1);
    patch_rel32_here(&mut c, imp_bm_ready);
    xor_rr(&mut c, RSI, RSI);
    let imp_bw_lp = c.len();
    mov_rr(&mut c, RCX, R9);
    sub_rr(&mut c, RCX, RSI);
    mov_rr(&mut c, RDX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]);
    cmp_rr(&mut c, RCX, RDX);
    let imp_bw_done = emit_jcc_rel32(&mut c, 0x86);
    add_ri32(&mut c, RSI, 1);
    jmp_local(&mut c, imp_bw_lp);
    patch_rel32_here(&mut c, imp_bw_done);
    mov_rr(&mut c, R9, RCX);
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 3]);
    add_rr(&mut c, R11, R8);
    xor_rr(&mut c, RSI, RSI);
    let imp_bm_lp = c.len();
    cmp_rr(&mut c, RSI, R9);
    let imp_bm_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]);
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xCB]); // mov rax, [r11 + rcx*8]
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let imp_bm_skip1 = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xF0]); // mov rax, [r8 + rsi*8]
    c.extend_from_slice(&[0xA8, 0x0F]);
    let imp_bm_skip2 = emit_jcc_rel32(&mut c, 0x85);
    cmp_rr(&mut c, RAX, R14);
    let imp_bm_skip3 = emit_jcc_rel32(&mut c, 0x82);
    cmp_rr(&mut c, RAX, R13);
    let imp_bm_skip4 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RDX, RAX, -8);
    c.extend_from_slice(&[0x49, 0x89, 0x14, 0xF0]); // mov [r8 + rsi*8], rdx
    patch_rel32_here(&mut c, imp_bm_skip1);
    patch_rel32_here(&mut c, imp_bm_skip2);
    patch_rel32_here(&mut c, imp_bm_skip3);
    patch_rel32_here(&mut c, imp_bm_skip4);
    add_ri32(&mut c, RSI, 1);
    jmp_local(&mut c, imp_bm_lp);
    patch_rel32_here(&mut c, imp_any);
    mov_rm(&mut c, RCX, RDI, 8);
    cmp_ri32(&mut c, RCX, 15);
    let imp_any_sc1 = emit_jcc_rel32(&mut c, 0x86);
    cmp_ri32(&mut c, RCX, 18);
    let imp_any_sc2 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RCX, -36);
    cmp_ri32(&mut c, RCX, 3);
    let imp_any_sc3 = emit_jcc_rel32(&mut c, 0x86);
    lea_rm(&mut c, R8, RDI, 16);
    lea_rm(&mut c, R9, RDI, 24);
    let imp_rng2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, imp_rfb);
    lea_rm(&mut c, R8, RDI, 24);
    mov_rm(&mut c, R9, RDI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 3]);
    add_rr(&mut c, R9, R8);
    let imp_rng3 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, imp_refbuf);
    lea_rm(&mut c, R8, RDI, 16);
    mov_rm(&mut c, R9, RDI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 3]);
    add_rr(&mut c, R9, R8);
    patch_rel32_here(&mut c, imp_rng1);
    patch_rel32_here(&mut c, imp_rng2);
    patch_rel32_here(&mut c, imp_rng3);
    let imp_sl_lp = c.len();
    cmp_rr(&mut c, R8, R9);
    let imp_sl_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RAX, R8, 0);
    c.extend_from_slice(&[0xA8, 0x0F]);
    let imp_sl_next1 = emit_jcc_rel32(&mut c, 0x85);
    cmp_rr(&mut c, RAX, R14);
    let imp_sl_next2 = emit_jcc_rel32(&mut c, 0x82);
    cmp_rr(&mut c, RAX, R13);
    let imp_sl_next3 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RDX, RAX, -8);
    mov_mr(&mut c, R8, 0, RDX);
    patch_rel32_here(&mut c, imp_sl_next1);
    patch_rel32_here(&mut c, imp_sl_next2);
    patch_rel32_here(&mut c, imp_sl_next3);
    add_ri32(&mut c, R8, 8);
    jmp_local(&mut c, imp_sl_lp);
    patch_rel32_here(&mut c, imp_bm_done);
    patch_rel32_here(&mut c, imp_sl_done);
    // Sticky-Immix write barrier for Pass 2: if a mid-Pass-1 GC matured `obj` (RDI) while later
    // Pass 1 objects started young, record mature `obj` in BSS_REMSET so minor GC scans its children.
    mov_abs_load(&mut c, R8, BSS_GC_EPOCH);
    test_rr(&mut c, R8, R8);
    let imp_wb_d1 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RDI, -8);
    mov_rr(&mut c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 32]);
    cmp_ri32(&mut c, R9, GC_MAGIC_HI as i32);
    let imp_wb_d2 = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x44, 0x39, 0xC0]); // cmp eax, r8d
    let imp_wb_d3 = emit_jcc_rel32(&mut c, 0x85); // young -> skip
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x67, 0xF0, 61]); // bt qword [rdi - 16], 61
    let imp_wb_d4 = emit_jcc_rel32(&mut c, 0x82); // jc -> already remembered
    mov_abs_load(&mut c, R9, BSS_REMSET_COUNT);
    cmp_ri32(&mut c, R9, REMSET_CAPACITY);
    let imp_wb_ov = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x6F, 0xF0, 61]); // bts qword [rdi - 16], 61
    mov_abs_lea(&mut c, R8, BSS_REMSET);
    mov_rr(&mut c, RAX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 3]);
    add_rr(&mut c, RAX, R8);
    mov_mr(&mut c, RAX, 0, RDI);
    add_ri32(&mut c, R9, 1);
    mov_abs_store(&mut c, BSS_REMSET_COUNT, R9);
    let imp_wb_d5 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, imp_wb_ov);
    mov_ri64(&mut c, R9, 1);
    mov_abs_store(&mut c, BSS_REMSET_OVERFLOW, R9);
    for j in [imp_wb_d1, imp_wb_d2, imp_wb_d3, imp_wb_d4, imp_wb_d5, imp_pf1, imp_pf2, imp_pf3, imp_pf4, imp_any_sc1, imp_any_sc2, imp_any_sc3] {
        patch_rel32_here(&mut c, j);
    }
    add_rr(&mut c, RBX, R10);
    jmp_local(&mut c, imp_p2_lp);
    patch_rel32_here(&mut c, imp_p2_done);

    mov_rm(&mut c, RBX, R12, 72); // root_new
    mov_rr(&mut c, RDI, R12);
    mov_rm(&mut c, RSI, R12, 8); // slab_os_size
    emit_syscall(&mut c, 11); // SYS_munmap
    mov_rr(&mut c, RAX, RBX);
    patch_rel32_here(&mut c, imp_bad_magic);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 8, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    // -------------------------------------------------------------------------
    // 1b. Sticky-Immix Generational + Opportunistic-Evacuating GC `gc_collect()`
    //     Pass 1 marks roots & pins blocks referenced by conservative sources /
    //     non-REF_BUF objects; Pass 2 (Major GC) evacuates surviving objects from
    //     fragmented unpinned blocks into clean 32 KiB target blocks via bit-63
    //     forwarding pointers and frees evacuated blocks immediately!
    // -------------------------------------------------------------------------
    align16(&mut c);
    let gc_mark_nopin_off = c.len();
    xor_rr(&mut c, R11, R11); // pin = 0
    let mc_to_common = emit_jmp_rel32(&mut c);

    align16(&mut c);
    let gc_mark_candidate_off = c.len();
    mov_ri64(&mut c, R11, 1); // pin = 1
    patch_rel32_here(&mut c, mc_to_common);
    // Candidate in RAX, pin in R11; r12d=cur_epoch, r13=mark_stack, r14=mark_sp, r15=heap_base.
    // Clobbers rax, rcx, rdx, r10, r11 ONLY.
    c.extend_from_slice(&[0xA8, 0x0F]); // test al, 15
    let mc_ret1 = emit_jcc_rel32(&mut c, 0x85); // jnz
    test_rr(&mut c, RAX, RAX);
    let mc_ret2 = emit_jcc_rel32(&mut c, 0x84); // jz
    mov_rr(&mut c, RCX, RAX);
    sub_rr(&mut c, RCX, R15);
    cmp_ri32(&mut c, RCX, 16);
    let mc_check_large1 = emit_jcc_rel32(&mut c, 0x82); // jb
    mov_abs_load(&mut c, R10, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, RCX, R10);
    let mc_check_large2 = emit_jcc_rel32(&mut c, 0x83); // jae
    mov_rm(&mut c, RDX, RAX, -8);
    mov_rr(&mut c, R10, RDX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]); // shr r10, 32
    cmp_ri32(&mut c, R10, GC_MAGIC_HI as i32);
    let mc_ret3 = emit_jcc_rel32(&mut c, 0x85); // jne
    // Pin target block if pin != 0 (even if already marked!)
    test_rr(&mut c, R11, R11);
    let mc_no_pin = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, R10, RCX, -16);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 15]); // shr r10, 15
    mov_abs_load(&mut c, R11, BSS_BLOCK_META);
    c.extend_from_slice(&[0x43, 0x80, 0x0C, 0x13, 0x02]); // or byte [r11 + r10], 2
    patch_rel32_here(&mut c, mc_no_pin);
    c.extend_from_slice(&[0x44, 0x39, 0xE2]); // cmp edx, r12d
    let mc_ret4 = emit_jcc_rel32(&mut c, 0x84); // je (already marked)
    c.extend_from_slice(&[0x44, 0x89, 0x60, 0xF8]); // mov [rax-8], r12d
    mov_rm32(&mut c, R10, RAX, -16);
    mov_abs_load(&mut c, R11, BSS_HEAP_LIVE_BYTES);
    add_rr(&mut c, R11, R10);
    mov_abs_store(&mut c, BSS_HEAP_LIVE_BYTES, R11);
    mov_rm32(&mut c, R10, RAX, -16); // reload clean 32-bit total_size
    c.extend_from_slice(&[0x48, 0x83, 0xE9, 16]);
    mov_rr(&mut c, R11, RCX);
    add_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x49, 0x83, 0xEB, 1]);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 7, 0x49, 0xC1, 0xEB, 7]);
    mov_abs_load(&mut c, RDX, BSS_LINE_MARKS);
    let mc_line_loop = c.len();
    cmp_rr(&mut c, RCX, R11);
    let mc_line_done = emit_jcc_rel32(&mut c, 0x87); // ja
    c.extend_from_slice(&[0xC6, 0x04, 0x0A, 0x01]); // mov byte [rdx+rcx], 1
    add_ri32(&mut c, RCX, 1);
    jmp_local(&mut c, mc_line_loop);
    patch_rel32_here(&mut c, mc_line_done);
    let mc_push_work = c.len();
    mov_abs_load(&mut c, R10, BSS_ISO_MARK_STACK_CAP);
    cmp_rr(&mut c, R14, R10);
    let mc_overflow = emit_jcc_rel32(&mut c, 0x83); // jae
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xF5, 0x00]); // mov [r13 + r14*8], rax
    add_ri32(&mut c, R14, 1);
    let mc_done_jmp = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, mc_overflow);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x68, 0xF0, 63]); // bts qword [rax - 16], 63 (GRAY)
    mov_ri64(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_MARK_OVERFLOW, R10);
    xor_rr(&mut c, R10, R10);
    mov_abs_store(&mut c, BSS_GC_EVAC_ACTIVE, R10);
    let mc_done = c.len();
    for j in [mc_ret1, mc_ret2, mc_ret3, mc_ret4, mc_done_jmp] {
        patch_rel32(&mut c, j, mc_done);
    }
    c.push(0xC3);

    patch_rel32_here(&mut c, mc_check_large1);
    patch_rel32_here(&mut c, mc_check_large2);
    mov_ri64(&mut c, RCX, 0x10000);
    cmp_rr(&mut c, RAX, RCX);
    let mc_large_small = emit_jcc_rel32(&mut c, 0x82); // jb
    mov_abs_load(&mut c, RCX, BSS_LARGE_LIST);
    let mc_large_loop = c.len();
    test_rr(&mut c, RCX, RCX);
    let mc_large_miss = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, RDX, RCX, 32);
    cmp_rr(&mut c, RDX, RAX);
    let mc_large_hit = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RCX, RCX, 0);
    jmp_local(&mut c, mc_large_loop);
    patch_rel32_here(&mut c, mc_large_small);
    patch_rel32_here(&mut c, mc_large_miss);
    c.push(0xC3);
    patch_rel32_here(&mut c, mc_large_hit);
    mov_rm(&mut c, RDX, RAX, -8);
    c.extend_from_slice(&[0x44, 0x39, 0xE2]); // cmp edx, r12d
    let mc_large_marked = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x44, 0x89, 0x60, 0xF8]); // mov [rax-8], r12d
    mov_rm32(&mut c, R10, RAX, -16);
    mov_abs_load(&mut c, R11, BSS_HEAP_LIVE_BYTES);
    add_rr(&mut c, R11, R10);
    mov_abs_store(&mut c, BSS_HEAP_LIVE_BYTES, R11);
    jmp_local(&mut c, mc_push_work);
    patch_rel32_here(&mut c, mc_large_marked);
    c.push(0xC3);

    align16(&mut c);
    let gc_collect_off = c.len();
    patch_rel32(&mut c, gc_collect_call_patch, gc_collect_off);
    // Push 11 regs -> RSP%16==0
    c.extend_from_slice(&[
        0x53, 0x55, 0x57, 0x56, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56,
        0x41, 0x57,
    ]);
    // 1. Sticky-Immix mode selection (`rdi`: 0 = auto sticky minor if eligible, 1 = force major)
    xor_rr(&mut c, R14, R14); // mark_sp = 0
    mov_abs_store(&mut c, BSS_MARK_OVERFLOW, R14);
    mov_abs_load(&mut c, R13, BSS_MARK_STACK);
    mov_abs_load(&mut c, R15, BSS_HEAP_BASE);
    test_rr(&mut c, RDI, RDI);
    let do_major1 = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, R12, BSS_GC_EPOCH);
    test_rr(&mut c, R12, R12);
    let do_major2 = emit_jcc_rel32(&mut c, 0x84);
    mov_abs_load(&mut c, RAX, BSS_REMSET_OVERFLOW);
    test_rr(&mut c, RAX, RAX);
    let do_major3 = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, RAX, BSS_MINOR_COUNT);
    cmp_ri32(&mut c, RAX, 4);
    let do_major4 = emit_jcc_rel32(&mut c, 0x83);
    mov_abs_load(&mut c, RAX, BSS_HEAP_LIVE_BYTES);
    mov_abs_load(&mut c, RDX, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]); // rdx = (limit_lines * 128) / 2
    cmp_rr(&mut c, RAX, RDX);
    let do_major5 = emit_jcc_rel32(&mut c, 0x83);

    // --- MINOR (STICKY) GC PATH ---
    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_GC_EVAC_ACTIVE, RAX);
    mov_abs_store(&mut c, BSS_REF_BUF_COUNT, RAX);
    mov_abs_load(&mut c, RAX, BSS_MINOR_COUNT);
    add_ri32(&mut c, RAX, 1);
    mov_abs_store(&mut c, BSS_MINOR_COUNT, RAX);
    mov_abs_load(&mut c, RCX, BSS_REMSET_COUNT);
    mov_abs_lea(&mut c, RBX, BSS_REMSET);
    xor_rr(&mut c, R8, R8);
    let rs_loop = c.len();
    cmp_rr(&mut c, R8, RCX);
    let rs_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x04, 0xC3]); // mov rax, [rbx + r8*8]
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x70, 0xF0, 61]); // btr qword [rax - 16], 61 (clear dirty bit)
    mov_abs_load(&mut c, R10, BSS_ISO_MARK_STACK_CAP);
    cmp_rr(&mut c, R14, R10);
    let rs_full = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xF5, 0x00]); // mov [r13 + r14*8], rax
    add_ri32(&mut c, R14, 1);
    patch_rel32_here(&mut c, rs_full);
    add_ri32(&mut c, R8, 1);
    jmp_local(&mut c, rs_loop);
    patch_rel32_here(&mut c, rs_done);
    let mode_ready = emit_jmp_rel32(&mut c);

    // --- MAJOR (FULL) GC PATH ---
    for j in [do_major1, do_major2, do_major3, do_major4, do_major5] {
        patch_rel32_here(&mut c, j);
    }
    // Clear bit 61 (OBJ_REMEMBERED_BIT) on all currently remembered objects before marking/evacuating.
    mov_abs_load(&mut c, RCX, BSS_REMSET_COUNT);
    mov_abs_lea(&mut c, RBX, BSS_REMSET);
    xor_rr(&mut c, R8, R8);
    let maj_rs_loop = c.len();
    cmp_rr(&mut c, R8, RCX);
    let maj_rs_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x04, 0xC3]); // mov rax, [rbx + r8*8]
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x70, 0xF0, 61]); // btr qword [rax - 16], 61
    add_ri32(&mut c, R8, 1);
    jmp_local(&mut c, maj_rs_loop);
    patch_rel32_here(&mut c, maj_rs_done);
    mov_abs_load(&mut c, R12, BSS_GC_EPOCH);
    add_ri32(&mut c, R12, 1);
    mov_abs_store(&mut c, BSS_GC_EPOCH, R12);
    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_MINOR_COUNT, RAX);
    mov_abs_store(&mut c, BSS_REMSET_OVERFLOW, RAX);
    mov_abs_store(&mut c, BSS_HEAP_LIVE_BYTES, RAX);
    mov_abs_store(&mut c, BSS_REF_BUF_COUNT, RAX);
    mov_ri64(&mut c, RAX, 1);
    mov_abs_store(&mut c, BSS_GC_EVAC_ACTIVE, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_abs_load(&mut c, RDI, BSS_LINE_MARKS);
    mov_abs_load(&mut c, RCX, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]); // shr rcx, 3
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]);
    mov_abs_load(&mut c, RDI, BSS_BLOCK_META);
    mov_abs_load(&mut c, RCX, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 8]); // shr rcx, 8 (active blocks)
    c.extend_from_slice(&[0xFC, 0xF3, 0xAA]); // cld; rep stosb
    patch_rel32_here(&mut c, mode_ready);

    let emit_scan_range = |c: &mut Vec<u8>| {
        let lp = c.len();
        cmp_rr(c, RBX, R8);
        let done = emit_jcc_rel32(c, 0x83); // jae
        mov_rm(c, RAX, RBX, 0);
        call_local(c, gc_mark_candidate_off);
        add_ri32(c, RBX, 8);
        jmp_local(c, lp);
        patch_rel32_here(c, done);
    };

    // 4a. Scan native stack [rsp .. BSS_STACK_TOP)
    mov_rr(&mut c, RBX, RSP);
    mov_abs_load(&mut c, R8, BSS_STACK_TOP);
    emit_scan_range(&mut c);

    // 4b. Scan Henderson shadow stack (BSS_SHADOW_TOP)
    mov_abs_load(&mut c, RSI, BSS_SHADOW_TOP);
    let sh_loop = c.len();
    test_rr(&mut c, RSI, RSI);
    let sh_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R9, RSI, 16); // live bitmap ptr
    test_rr(&mut c, R9, R9);
    let sh_next = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R8, RSI, 8); // count
    xor_rr(&mut c, RBX, RBX);
    let sh_slot_loop = c.len();
    cmp_rr(&mut c, RBX, R8);
    let sh_slots_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]); // word_idx = idx >> 6
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC9]); // mov rax, [r9 + rcx*8]
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let sh_dead_slot = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x8B, 0x44, 0xDE, 24]); // mov rax, [rsi + rbx*8 + 24]
    call_local(&mut c, gc_mark_candidate_off);
    patch_rel32_here(&mut c, sh_dead_slot);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, sh_slot_loop);
    patch_rel32_here(&mut c, sh_slots_done);
    patch_rel32_here(&mut c, sh_next);
    mov_rm(&mut c, RSI, RSI, 0);
    jmp_local(&mut c, sh_loop);
    patch_rel32_here(&mut c, sh_done);

    // 4c. Scan isolate globals: main scans BSS_GLOBALS; workers scan private fs:[0]+(BSS_GLOBALS-BSS_VADDR)!
    mov_abs_load(&mut c, RAX, BSS_ISO_IS_WORKER);
    test_rr(&mut c, RAX, RAX);
    let gc_worker_globals = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RBX, BSS_GLOBALS as i64);
    let gc_glob_scan = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, gc_worker_globals);
    emit_fs_iso_ptr(&mut c, RBX);
    lea_rm(&mut c, RBX, RBX, (BSS_GLOBALS - BSS_VADDR) as i32);
    patch_rel32_here(&mut c, gc_glob_scan);
    lea_rm(&mut c, R8, RBX, 8192 * 8);
    emit_scan_range(&mut c);

    // 4c2. Scan per-isolate FLJX dynamic global tables (`BSS_FLJX_GLOBALS_LIST`)
    mov_abs_load(&mut c, RSI, BSS_FLJX_GLOBALS_LIST);
    let gc_fljx_g_lp = c.len();
    test_rr(&mut c, RSI, RSI);
    let gc_fljx_g_done = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, RBX, RSI, 24);
    mov_rm(&mut c, R8, RSI, 16); // count
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 3]); // shl r8, 3
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);
    mov_rm(&mut c, RSI, RSI, 0); // next
    jmp_local(&mut c, gc_fljx_g_lp);
    patch_rel32_here(&mut c, gc_fljx_g_done);

    // 4d. Scan BSS_HANDLERS (BSS_HANDLER_SP * 128B)
    mov_abs_lea(&mut c, RBX, BSS_HANDLERS);
    mov_abs_load(&mut c, R8, BSS_HANDLER_SP);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 7]);
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);

    // 4e. Scan BSS_EXTENTS (BSS_EXTENT_SP * 32B)
    mov_abs_lea(&mut c, RBX, BSS_EXTENTS);
    mov_abs_load(&mut c, R8, BSS_EXTENT_SP);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 5]);
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);

    // 4f. Scan BSS_CONTS (BSS_CONT_COUNT * 128B) and BSS_CONT_SNAPS (BSS_CONT_COUNT * 16B)
    mov_abs_lea(&mut c, RBX, BSS_CONTS);
    mov_abs_load(&mut c, R8, BSS_CONT_COUNT);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 7]);
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);
    mov_abs_lea(&mut c, RBX, BSS_CONT_SNAPS);
    mov_abs_load(&mut c, R8, BSS_CONT_COUNT);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 4]);
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);

    // 4g. Pin active spawned worker thread closures (prevents UAF & evacuation on detached/running isolates!)
    mov_abs_load(&mut c, RBX, BSS_ACTIVE_CTXS);
    let ctx_scan_lp = c.len();
    test_rr(&mut c, RBX, RBX);
    let ctx_scan_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RBX, 16); // ctx.done
    test_rr(&mut c, RAX, RAX);
    let ctx_scan_skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RAX, RBX, 0); // ctx.closure
    call_local(&mut c, gc_mark_candidate_off);
    patch_rel32_here(&mut c, ctx_scan_skip);
    mov_rm(&mut c, RBX, RBX, 48); // ctx.next_active
    jmp_local(&mut c, ctx_scan_lp);
    patch_rel32_here(&mut c, ctx_scan_done);

    // 5. Drain DFS Mark Worklist (Pass 1)
    let work_loop = c.len();
    test_rr(&mut c, R14, R14);
    let work_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x49, 0x83, 0xEE, 1]); // dec r14
    c.extend_from_slice(&[0x4B, 0x8B, 0x74, 0xF5, 0x00]); // mov rsi, [r13 + r14*8]
    mov_rm(&mut c, RAX, RSI, 0);
    cmp_ri32(&mut c, RAX, STRING_HEADER as i32);
    let skip_pf1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, BIGINT_HEADER as i32);
    let skip_pf2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_BUF_HEADER as i32);
    let skip_pf3 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_BUF_HEADER as i32);
    let is_ref_buf = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, RECORD_HEADER as i32);
    let is_rec_hdr = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, SUM_HEADER as i32);
    let is_sum_hdr = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, CLOSURE_HEADER as i32);
    let is_clo_hdr = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, ANY_BOX_HEADER as i32);
    let is_any_hdr = emit_jcc_rel32(&mut c, 0x84);
    // Pin own Immix block for header == 0 or FrozenBuffer (self-interior data_ptr at +16)
    test_rr(&mut c, RAX, RAX);
    let pin_own1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let pin_own2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let hdr_nonzero = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, pin_own1);
    patch_rel32_here(&mut c, pin_own2);
    mov_rr(&mut c, RCX, RSI);
    sub_rr(&mut c, RCX, R15);
    cmp_ri32(&mut c, RCX, 16);
    let hdr0_not_immix1 = emit_jcc_rel32(&mut c, 0x82);
    mov_abs_load(&mut c, R10, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, RCX, R10);
    let hdr0_not_immix2 = emit_jcc_rel32(&mut c, 0x83);
    lea_rm(&mut c, R10, RCX, -16);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 15]); // shr r10, 15
    mov_abs_load(&mut c, R11, BSS_BLOCK_META);
    c.extend_from_slice(&[0x43, 0x80, 0x0C, 0x13, 0x02]); // or byte [r11 + r10], 2
    patch_rel32_here(&mut c, hdr0_not_immix1);
    patch_rel32_here(&mut c, hdr0_not_immix2);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let skip_pf4 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let not_ref_frozen = emit_jcc_rel32(&mut c, 0x85);
    lea_rm(&mut c, RBX, RSI, 24);
    mov_rm(&mut c, R8, RSI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 3]);
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);
    let work_next_jmp3 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, not_ref_frozen);
    patch_rel32_here(&mut c, hdr_nonzero);
    mov_rm32(&mut c, R8, RSI, -16);
    c.extend_from_slice(&[0x49, 0x83, 0xE8, 16]); // user_size = total_size - 16
    lea_rm(&mut c, RBX, RSI, 8);
    add_rr(&mut c, R8, RSI);
    emit_scan_range(&mut c);
    let work_next_jmp = emit_jmp_rel32(&mut c);

    patch_rel32_here(&mut c, is_any_hdr);
    mov_rm(&mut c, RCX, RSI, 8);
    cmp_ri32(&mut c, RCX, 15);
    let skip_any_sc1 = emit_jcc_rel32(&mut c, 0x86);
    cmp_ri32(&mut c, RCX, 18);
    let skip_any_sc2 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RCX, -36);
    cmp_ri32(&mut c, RCX, 3);
    let skip_any_sc3 = emit_jcc_rel32(&mut c, 0x86);
    lea_rm(&mut c, RBX, RSI, 16);
    lea_rm(&mut c, R8, RSI, 24);
    emit_scan_range(&mut c);
    let work_next_jmp4 = emit_jmp_rel32(&mut c);

    // Bitmap-precise tracing for RECORD (fields @ +16), SUM / CLOSURE (prefix @ +16, fields @ +24)
    patch_rel32_here(&mut c, is_rec_hdr);
    lea_rm(&mut c, RBX, RSI, 16);
    mov_rm(&mut c, R8, RSI, 8);
    let bm_hdr_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, is_sum_hdr);
    patch_rel32_here(&mut c, is_clo_hdr);
    lea_rm(&mut c, RBX, RSI, 24);
    mov_rm(&mut c, R8, RSI, 8);
    add_ri32(&mut c, R8, -1);
    patch_rel32_here(&mut c, bm_hdr_ready);
    xor_rr(&mut c, R9, R9);
    let bm_bw_lp = c.len();
    mov_rr(&mut c, RCX, R8);
    sub_rr(&mut c, RCX, R9);
    mov_rr(&mut c, RDX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]);
    cmp_rr(&mut c, RCX, RDX);
    let bm_bw_done = emit_jcc_rel32(&mut c, 0x86);
    add_ri32(&mut c, R9, 1);
    jmp_local(&mut c, bm_bw_lp);
    patch_rel32_here(&mut c, bm_bw_done);
    mov_rr(&mut c, R8, RCX);
    mov_rr(&mut c, RDI, R8);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]);
    add_rr(&mut c, RDI, RBX);
    xor_rr(&mut c, R9, R9);
    let bm_field_lp = c.len();
    cmp_rr(&mut c, R9, R8);
    let bm_field_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]);
    c.extend_from_slice(&[0x48, 0x8B, 0x04, 0xCF]); // mov rax, [rdi + rcx*8]
    mov_rr(&mut c, RCX, R9);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let bm_skip_scalar = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x04, 0xCB]); // mov rax, [rbx + r9*8]
    c.extend_from_slice(&[0x41, 0x51, 0x41, 0x50, 0x57]); // push r9, r8, rdi
    call_local(&mut c, gc_mark_candidate_off);
    c.extend_from_slice(&[0x5F, 0x41, 0x58, 0x41, 0x59]); // pop rdi, r8, r9
    patch_rel32_here(&mut c, bm_skip_scalar);
    add_ri32(&mut c, R9, 1);
    jmp_local(&mut c, bm_field_lp);
    patch_rel32_here(&mut c, bm_field_done);
    let work_next_jmp2 = emit_jmp_rel32(&mut c);

    // REF_BUF_HEADER: record in ref_bufs & scan element slots WITHOUT pinning!
    patch_rel32_here(&mut c, is_ref_buf);
    mov_abs_load(&mut c, RAX, BSS_GC_EVAC_ACTIVE);
    test_rr(&mut c, RAX, RAX);
    let rb_no_record = emit_jcc_rel32(&mut c, 0x84);
    mov_abs_load(&mut c, R10, BSS_REF_BUF_COUNT);
    mov_abs_load(&mut c, R11, BSS_ISO_MARK_STACK_CAP);
    cmp_rr(&mut c, R10, R11);
    let rb_overflow = emit_jcc_rel32(&mut c, 0x83);
    mov_abs_load(&mut c, R11, BSS_ISO_REF_BUF_OFFSET);
    add_rr(&mut c, R11, R13);
    c.extend_from_slice(&[0x4B, 0x89, 0x34, 0xD3]); // mov [r11 + r10*8], rsi
    add_ri32(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_REF_BUF_COUNT, R10);
    let rb_rec_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, rb_overflow);
    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_GC_EVAC_ACTIVE, RAX);
    patch_rel32_here(&mut c, rb_no_record);
    patch_rel32_here(&mut c, rb_rec_done);
    mov_rm(&mut c, R8, RSI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 3]); // shl r8, 3
    lea_rm(&mut c, RBX, RSI, 16);
    add_rr(&mut c, R8, RBX);
    let rb_scan_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let rb_scan_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RAX, RBX, 0);
    call_local(&mut c, gc_mark_nopin_off);
    add_ri32(&mut c, RBX, 8);
    jmp_local(&mut c, rb_scan_lp);
    patch_rel32_here(&mut c, rb_scan_done);

    for j in [
        skip_pf1, skip_pf2, skip_pf3, skip_pf4,
        skip_any_sc1, skip_any_sc2, skip_any_sc3,
        work_next_jmp, work_next_jmp2, work_next_jmp3, work_next_jmp4,
    ] {
        patch_rel32_here(&mut c, j);
    }
    jmp_local(&mut c, work_loop);
    patch_rel32_here(&mut c, work_done);

    // 5a. Mark-stack overflow gray-rescan loop
    mov_abs_load(&mut c, RAX, BSS_MARK_OVERFLOW);
    test_rr(&mut c, RAX, RAX);
    let no_mark_overflow = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_MARK_OVERFLOW, RAX);
    mov_abs_load(&mut c, RDI, BSS_LINE_MARKS);
    mov_abs_load(&mut c, R8, BSS_IMMIX_LIMIT_LINE);
    xor_rr(&mut c, RBX, RBX);
    let ov_line_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let ov_line_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x80, 0x3C, 0x1F, 0x00]); // cmp byte [rdi + rbx], 0
    let ov_line_skip = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 7]);
    add_rr(&mut c, RCX, R15);
    lea_rm(&mut c, RDX, RCX, 128);
    let ov_slot_lp = c.len();
    cmp_rr(&mut c, RCX, RDX);
    let ov_slot_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RAX, RCX, 0);
    test_rr(&mut c, RAX, RAX);
    let ov_not_gray = emit_jcc_rel32(&mut c, 0x89);
    mov_rm(&mut c, R9, RCX, 8);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]);
    cmp_ri32(&mut c, R10, GC_MAGIC_HI as i32);
    let ov_not_obj1 = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x45, 0x39, 0xE1]);
    let ov_not_obj2 = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, R10, BSS_ISO_MARK_STACK_CAP);
    cmp_rr(&mut c, R14, R10);
    let ov_stack_full = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x31, 63]); // btr qword [rcx], 63
    lea_rm(&mut c, RAX, RCX, 16);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xF5, 0x00]);
    add_ri32(&mut c, R14, 1);
    let ov_next_slot = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ov_stack_full);
    mov_ri64(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_MARK_OVERFLOW, R10);
    let ov_break_im = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ov_not_gray);
    patch_rel32_here(&mut c, ov_not_obj1);
    patch_rel32_here(&mut c, ov_not_obj2);
    patch_rel32_here(&mut c, ov_next_slot);
    add_ri32(&mut c, RCX, 16);
    jmp_local(&mut c, ov_slot_lp);
    patch_rel32_here(&mut c, ov_slot_done);
    patch_rel32_here(&mut c, ov_line_skip);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, ov_line_lp);
    patch_rel32_here(&mut c, ov_line_done);
    mov_abs_load(&mut c, RCX, BSS_LARGE_LIST);
    let ov_lg_lp = c.len();
    test_rr(&mut c, RCX, RCX);
    let ov_lg_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RCX, 16);
    test_rr(&mut c, RAX, RAX);
    let ov_lg_skip = emit_jcc_rel32(&mut c, 0x89);
    mov_abs_load(&mut c, R10, BSS_ISO_MARK_STACK_CAP);
    cmp_rr(&mut c, R14, R10);
    let ov_lg_full = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x71, 16, 63]); // btr qword [rcx + 16], 63
    lea_rm(&mut c, RAX, RCX, 32);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xF5, 0x00]);
    add_ri32(&mut c, R14, 1);
    let ov_lg_next = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ov_lg_full);
    mov_ri64(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_MARK_OVERFLOW, R10);
    let ov_break_lg = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ov_lg_skip);
    patch_rel32_here(&mut c, ov_lg_next);
    mov_rm(&mut c, RCX, RCX, 0);
    jmp_local(&mut c, ov_lg_lp);
    patch_rel32_here(&mut c, ov_lg_done);
    patch_rel32_here(&mut c, ov_break_im);
    patch_rel32_here(&mut c, ov_break_lg);
    test_rr(&mut c, R14, R14);
    let ov_restart = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32(&mut c, ov_restart, work_loop);
    patch_rel32_here(&mut c, no_mark_overflow);

    // 5b. Immix Opportunistic Evacuation (Pass 2, Major GC only)
    mov_abs_load(&mut c, RAX, BSS_GC_EVAC_ACTIVE);
    test_rr(&mut c, RAX, RAX);
    let evac_skip1 = emit_jcc_rel32(&mut c, 0x84);
    mov_abs_load(&mut c, RAX, BSS_REF_BUF_COUNT);
    test_rr(&mut c, RAX, RAX);
    let evac_skip2 = emit_jcc_rel32(&mut c, 0x84);

    mov_abs_load(&mut c, RDI, BSS_LINE_MARKS);
    mov_abs_load(&mut c, RSI, BSS_BLOCK_META);
    mov_abs_load(&mut c, R8, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE8, 8]); // active_blocks
    xor_rr(&mut c, RBX, RBX); // blk = 0
    xor_rr(&mut c, R9, R9); // free_blocks = 0
    xor_rr(&mut c, R14, R14); // cand_blocks = 0
    let blk_scan_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let blk_scan_done = emit_jcc_rel32(&mut c, 0x83);
    xor_rr(&mut c, RCX, RCX); // live_lines = 0
    xor_rr(&mut c, RDX, RDX); // holes = 0
    mov_ri64(&mut c, R11, 1); // prev_marked = 1
    mov_rr(&mut c, R10, RBX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 8]); // r10 = blk * 256
    lea_rm(&mut c, RAX, R10, 256);
    let ln_cnt_lp = c.len();
    cmp_rr(&mut c, R10, RAX);
    let ln_cnt_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x42, 0x80, 0x3C, 0x17, 0x00]); // cmp byte [rdi + r10], 0
    let ln_is_free = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RCX, 1);
    mov_ri64(&mut c, R11, 1);
    let ln_next_jmp = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ln_is_free);
    test_rr(&mut c, R11, R11);
    let ln_already_hole = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RDX, 1);
    xor_rr(&mut c, R11, R11);
    patch_rel32_here(&mut c, ln_already_hole);
    patch_rel32_here(&mut c, ln_next_jmp);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, ln_cnt_lp);
    patch_rel32_here(&mut c, ln_cnt_done);

    test_rr(&mut c, RCX, RCX);
    let blk_has_live = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, R9, 1);
    let blk_next1 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, blk_has_live);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x1E]); // movzx eax, byte [rsi + rbx]
    test_rr(&mut c, RAX, RAX);
    let blk_is_pinned = emit_jcc_rel32(&mut c, 0x85);
    cmp_ri32(&mut c, RDX, 2);
    let blk_mark_cand = emit_jcc_rel32(&mut c, 0x83);
    cmp_ri32(&mut c, RCX, 224);
    let blk_not_frag = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32_here(&mut c, blk_mark_cand);
    c.extend_from_slice(&[0xC6, 0x04, 0x1E, 0x01]); // mov byte [rsi + rbx], 1
    add_ri32(&mut c, R14, 1);
    patch_rel32_here(&mut c, blk_next1);
    patch_rel32_here(&mut c, blk_is_pinned);
    patch_rel32_here(&mut c, blk_not_frag);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, blk_scan_lp);
    patch_rel32_here(&mut c, blk_scan_done);

    test_rr(&mut c, R9, R9);
    let evac_skip3 = emit_jcc_rel32(&mut c, 0x84);
    test_rr(&mut c, R14, R14);
    let have_cands = emit_jcc_rel32(&mut c, 0x85);
    cmp_ri32(&mut c, R9, 2);
    let evac_skip4 = emit_jcc_rel32(&mut c, 0x82);
    xor_rr(&mut c, RBX, RBX);
    let fb_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let fb_done1 = emit_jcc_rel32(&mut c, 0x83);
    cmp_rr(&mut c, R14, R9);
    let fb_done2 = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x1E]);
    test_rr(&mut c, RAX, RAX);
    let fb_skip1 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, R10, RBX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 8]);
    lea_rm(&mut c, RAX, R10, 256);
    let fb_ln_lp = c.len();
    cmp_rr(&mut c, R10, RAX);
    let fb_skip2 = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x42, 0x80, 0x3C, 0x17, 0x00]);
    let fb_found_live = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, fb_ln_lp);
    patch_rel32_here(&mut c, fb_found_live);
    c.extend_from_slice(&[0xC6, 0x04, 0x1E, 0x01]);
    add_ri32(&mut c, R14, 1);
    patch_rel32_here(&mut c, fb_skip1);
    patch_rel32_here(&mut c, fb_skip2);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, fb_lp);
    patch_rel32_here(&mut c, fb_done1);
    patch_rel32_here(&mut c, fb_done2);
    test_rr(&mut c, R14, R14);
    let evac_skip5 = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, have_cands);

    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_EVAC_CUR, RAX);
    mov_abs_store(&mut c, BSS_EVAC_END, RAX);
    mov_abs_store(&mut c, BSS_EVAC_NEXT_BLK, RAX);
    mov_abs_store(&mut c, BSS_EVAC_ABORTED, RAX);

    xor_rr(&mut c, RBP, RBP);
    let p2_buf_lp = c.len();
    mov_abs_load(&mut c, RAX, BSS_REF_BUF_COUNT);
    cmp_rr(&mut c, RBP, RAX);
    let p2_bufs_done = emit_jcc_rel32(&mut c, 0x83);
    mov_abs_load(&mut c, R11, BSS_ISO_REF_BUF_OFFSET);
    add_rr(&mut c, R11, R13);
    c.extend_from_slice(&[0x49, 0x8B, 0x1C, 0xEB]); // mov rbx, [r11 + rbp*8]
    mov_rm(&mut c, RDX, RBX, -8);
    test_rr(&mut c, RDX, RDX);
    let buf_not_fwd = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_ri64(&mut c, R10, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x4C, 0x21, 0xD2]);
    mov_rr(&mut c, RBX, RDX);
    patch_rel32_here(&mut c, buf_not_fwd);

    mov_rm(&mut c, R9, RBX, 8);
    xor_rr(&mut c, R8, R8);
    let p2_slot_lp = c.len();
    cmp_rr(&mut c, R8, R9);
    let p2_slots_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x44, 0xC3, 0x10]); // mov rax, [rbx + r8*8 + 16]
    c.extend_from_slice(&[0xA8, 0x0F]);
    let s_next1 = emit_jcc_rel32(&mut c, 0x85);
    test_rr(&mut c, RAX, RAX);
    let s_next2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RCX, RAX);
    sub_rr(&mut c, RCX, R15);
    cmp_ri32(&mut c, RCX, 16);
    let s_next3 = emit_jcc_rel32(&mut c, 0x82);
    mov_abs_load(&mut c, R10, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, RCX, R10);
    let s_next4 = emit_jcc_rel32(&mut c, 0x83);
    lea_rm(&mut c, R10, RCX, -16);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 15]);
    mov_abs_load(&mut c, RSI, BSS_BLOCK_META);
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x0C, 0x16]); // movzx ecx, byte [rsi + r10]
    cmp_ri32(&mut c, RCX, 1);
    let s_next5 = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let s_not_fwd = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, R10, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x4C, 0x21, 0xD2]);
    let s_write_slot = emit_jmp_rel32(&mut c);

    patch_rel32_here(&mut c, s_not_fwd);
    mov_abs_load(&mut c, R10, BSS_EVAC_ABORTED);
    test_rr(&mut c, R10, R10);
    let s_next6 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, R10, RDX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]);
    cmp_ri32(&mut c, R10, GC_MAGIC_HI as i32);
    let s_next7 = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x44, 0x39, 0xE2]);
    let s_next8 = emit_jcc_rel32(&mut c, 0x85);

    mov_rm32(&mut c, R14, RAX, -16);
    mov_abs_load(&mut c, RDI, BSS_EVAC_CUR);
    mov_rr(&mut c, R11, RDI);
    add_rr(&mut c, R11, R14);
    mov_abs_load(&mut c, R10, BSS_EVAC_END);
    cmp_rr(&mut c, R11, R10);
    let evac_has_room = emit_jcc_rel32(&mut c, 0x86); // jbe

    mov_abs_load(&mut c, R10, BSS_EVAC_NEXT_BLK);
    mov_abs_load(&mut c, RCX, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 8]);
    mov_abs_load(&mut c, RDI, BSS_LINE_MARKS);
    let find_tgt_lp = c.len();
    cmp_rr(&mut c, R10, RCX);
    let no_tgt_blk = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x14, 0x16]); // movzx edx, byte [rsi + r10]
    test_rr(&mut c, RDX, RDX);
    let tgt_busy1 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RDX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 8]);
    add_rr(&mut c, RDX, RDI);
    mov_ri64(&mut c, R11, 32);
    let tgt_chk_lp = c.len();
    test_rr(&mut c, R11, R11);
    let tgt_is_clean = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDI, RDX, 0);
    test_rr(&mut c, RDI, RDI);
    let tgt_busy2 = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RDX, 8);
    add_ri32(&mut c, R11, -1);
    jmp_local(&mut c, tgt_chk_lp);
    patch_rel32_here(&mut c, tgt_busy2);
    mov_abs_load(&mut c, RDI, BSS_LINE_MARKS);
    patch_rel32_here(&mut c, tgt_busy1);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, find_tgt_lp);

    patch_rel32_here(&mut c, no_tgt_blk);
    mov_ri64(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_EVAC_ABORTED, R10);
    let s_next9 = emit_jmp_rel32(&mut c);

    patch_rel32_here(&mut c, tgt_is_clean);
    c.extend_from_slice(&[0x42, 0xC6, 0x04, 0x16, 0x04]); // mov byte [rsi + r10], 4
    mov_rr(&mut c, RDI, R10); // capture t_blk before mov_abs_store
    lea_rm(&mut c, RCX, R10, 1);
    mov_abs_store(&mut c, BSS_EVAC_NEXT_BLK, RCX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 15]); // shl rdi, 15
    add_rr(&mut c, RDI, R15);
    lea_rm(&mut c, R10, RDI, 32768);
    mov_abs_store(&mut c, BSS_EVAC_END, R10);
    mov_rr(&mut c, R11, RDI);
    add_rr(&mut c, R11, R14);

    patch_rel32_here(&mut c, evac_has_room);
    mov_abs_store(&mut c, BSS_EVAC_CUR, R11);
    lea_rm(&mut c, RDX, RDI, 16);
    lea_rm(&mut c, RSI, RAX, -16);
    mov_rr(&mut c, RCX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]);
    mov_ri64(&mut c, R10, 1i64 << 63);
    mov_rr(&mut c, R11, RDX);
    c.extend_from_slice(&[0x4D, 0x09, 0xD3]); // or r11, r10
    mov_mr(&mut c, RAX, -8, R11);
    lea_rm(&mut c, RCX, RDX, -16);
    sub_rr(&mut c, RCX, R15);
    mov_rr(&mut c, R11, RCX);
    add_rr(&mut c, R11, R14);
    c.extend_from_slice(&[0x49, 0x83, 0xEB, 1]);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 7, 0x49, 0xC1, 0xEB, 7]);
    mov_abs_load(&mut c, RSI, BSS_LINE_MARKS);
    let ev_ln_lp = c.len();
    cmp_rr(&mut c, RCX, R11);
    let ev_ln_done = emit_jcc_rel32(&mut c, 0x87);
    c.extend_from_slice(&[0xC6, 0x04, 0x0E, 0x01]);
    add_ri32(&mut c, RCX, 1);
    jmp_local(&mut c, ev_ln_lp);
    patch_rel32_here(&mut c, ev_ln_done);
    mov_abs_load(&mut c, R10, BSS_EVAC_COUNT);
    add_ri32(&mut c, R10, 1);
    mov_abs_store(&mut c, BSS_EVAC_COUNT, R10);

    patch_rel32_here(&mut c, s_write_slot);
    cmp_rr(&mut c, RAX, RBX);
    let not_self_ref = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RBX, RDX);
    patch_rel32_here(&mut c, not_self_ref);
    c.extend_from_slice(&[0x4A, 0x89, 0x54, 0xC3, 0x10]);

    for j in [s_next1, s_next2, s_next3, s_next4, s_next5, s_next6, s_next7, s_next8, s_next9] {
        patch_rel32_here(&mut c, j);
    }
    add_ri32(&mut c, R8, 1);
    jmp_local(&mut c, p2_slot_lp);
    patch_rel32_here(&mut c, p2_slots_done);
    add_ri32(&mut c, RBP, 1);
    jmp_local(&mut c, p2_buf_lp);
    patch_rel32_here(&mut c, p2_bufs_done);

    mov_abs_load(&mut c, RAX, BSS_EVAC_ABORTED);
    test_rr(&mut c, RAX, RAX);
    let evac_skip_clear = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, RSI, BSS_BLOCK_META);
    mov_abs_load(&mut c, R8, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE8, 8]);
    xor_rr(&mut c, RBX, RBX);
    let clr_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let clr_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x1E]);
    cmp_ri32(&mut c, RAX, 1);
    let clr_next = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, RDI, BSS_LINE_MARKS);
    mov_rr(&mut c, R10, RBX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 8]);
    add_rr(&mut c, RDI, R10);
    mov_ri64(&mut c, RCX, 32);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]);
    patch_rel32_here(&mut c, clr_next);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, clr_lp);
    patch_rel32_here(&mut c, clr_done);

    for j in [evac_skip1, evac_skip2, evac_skip3, evac_skip4, evac_skip5, evac_skip_clear] {
        patch_rel32_here(&mut c, j);
    }

    // 6. Sweep BSS_LARGE_LIST: SYS_munmap(11) any unmarked large objects!
    mov_abs_lea(&mut c, RBX, BSS_LARGE_LIST);
    let large_sweep_loop = c.len();
    mov_rm(&mut c, RSI, RBX, 0);
    test_rr(&mut c, RSI, RSI);
    let large_sweep_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RSI, 24);
    c.extend_from_slice(&[0x44, 0x39, 0xE2]); // cmp edx, r12d
    let large_keep = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RSI, 0);
    mov_mr(&mut c, RBX, 0, RAX);
    mov_rr(&mut c, RDI, RSI);
    mov_rm(&mut c, RSI, RSI, 8); // os_size
    emit_syscall(&mut c, 11); // SYS_munmap
    jmp_local(&mut c, large_sweep_loop);
    patch_rel32_here(&mut c, large_keep);
    mov_rr(&mut c, RBX, RSI);
    jmp_local(&mut c, large_sweep_loop);
    patch_rel32_here(&mut c, large_sweep_done);

    // 7. Clear remembered set, reset Immix hole scanner & set BSS_HEAP_ALLOCATED = BSS_HEAP_LIVE_BYTES
    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_REMSET_COUNT, RAX);
    mov_abs_store(&mut c, BSS_HEAP_CUR, RAX);
    mov_abs_store(&mut c, BSS_HEAP_END, RAX);
    mov_abs_store(&mut c, BSS_IMMIX_SCAN_LINE, RAX);
    mov_abs_load(&mut c, RAX, BSS_HEAP_LIVE_BYTES);
    mov_abs_store(&mut c, BSS_HEAP_ALLOCATED, RAX);
    // Adaptive heap horizon: monotonically grow clamp(max(old_limit, align_block(live_bytes * 2)), 48 MiB, 1 GiB)
    c.extend_from_slice(&[0x48, 0xC1, 0xE8, 6]); // rax = (live_bytes * 2) >> 7
    add_ri32(&mut c, RAX, 511);
    c.extend_from_slice(&[0x48, 0x81, 0xE0, 0x00, 0xFF, 0xFF, 0xFF]); // and rax, -256
    mov_abs_load(&mut c, RDX, BSS_IMMIX_LIMIT_LINE);
    cmp_rr(&mut c, RAX, RDX);
    let lim_ge_min = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RAX, RDX);
    patch_rel32_here(&mut c, lim_ge_min);
    mov_abs_load(&mut c, RDX, BSS_ISO_TOTAL_LINES);
    cmp_rr(&mut c, RAX, RDX);
    let lim_le_max = emit_jcc_rel32(&mut c, 0x86);
    mov_rr(&mut c, RAX, RDX);
    patch_rel32_here(&mut c, lim_le_max);
    mov_abs_store(&mut c, BSS_IMMIX_LIMIT_LINE, RAX);
    c.extend_from_slice(&[
        0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x5E, 0x5F,
        0x5D, 0x5B, 0xC3,
    ]);

    // -------------------------------------------------------------------------
    // 2. Per-Isolate `rt_shadow_push(frame: rdi)` & `rt_shadow_pop()` & `rt_write_barrier`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_shadow_push = vaddr(&c);
    mov_abs_load(&mut c, RAX, BSS_SHADOW_TOP);
    mov_mr(&mut c, RDI, 0, RAX); // frame.prev = shadow_top
    mov_abs_store(&mut c, BSS_SHADOW_TOP, RDI);
    c.push(0xC3);

    align16(&mut c);
    let rt_shadow_pop = vaddr(&c);
    mov_abs_load(&mut c, RAX, BSS_SHADOW_TOP);
    test_rr(&mut c, RAX, RAX);
    let spop_empty = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RAX, 0); // rax = frame.prev
    mov_abs_store(&mut c, BSS_SHADOW_TOP, RAX);
    patch_rel32_here(&mut c, spop_empty);
    c.push(0xC3);

    // Sticky-Immix generational write barrier: `rt_write_barrier(owner: rdi, val: rsi)`
    align16(&mut c);
    let rt_write_barrier = vaddr(&c);
    let mut wb_ret = Vec::new();
    test_rr(&mut c, RDI, RDI);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84));
    c.extend_from_slice(&[0x40, 0xF6, 0xC7, 0x0F]); // test dil, 15
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85));
    test_rr(&mut c, RSI, RSI);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84));
    c.extend_from_slice(&[0x40, 0xF6, 0xC6, 0x0F]); // test sil, 15
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85));
    mov_abs_load(&mut c, R8, BSS_GC_EPOCH);
    test_rr(&mut c, R8, R8);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84));
    mov_rm(&mut c, RAX, RDI, -8);
    mov_rr(&mut c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 32]);
    cmp_ri32(&mut c, R9, GC_MAGIC_HI as i32);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85));
    c.extend_from_slice(&[0x44, 0x39, 0xC0]); // cmp eax, r8d
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85)); // owner is young -> fast return!
    mov_abs_load(&mut c, R9, BSS_HEAP_BASE);
    mov_rr(&mut c, R10, RSI);
    sub_rr(&mut c, R10, R9);
    cmp_ri32(&mut c, R10, 16);
    let wb_ni1 = emit_jcc_rel32(&mut c, 0x82);
    mov_abs_load(&mut c, R11, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 7]); // shl r11, 7 (committed Immix bytes)
    cmp_rr(&mut c, R10, R11);
    let wb_ni2 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RAX, RSI, -8);
    c.extend_from_slice(&[0x44, 0x39, 0xC0]);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84)); // val already mature
    let wb_rec = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, wb_ni1);
    patch_rel32_here(&mut c, wb_ni2);
    mov_abs_load(&mut c, R10, BSS_LARGE_LIST);
    test_rr(&mut c, R10, R10);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84));
    mov_ri64(&mut c, R11, 0x10000);
    cmp_rr(&mut c, RSI, R11);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x82));
    patch_rel32_here(&mut c, wb_rec);
    // O(1) owner deduplication via bit 61 (`OBJ_REMEMBERED_BIT`) in `[owner - 16]`
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x67, 0xF0, 61]); // bt qword [rdi - 16], 61
    wb_ret.push(emit_jcc_rel32(&mut c, 0x82)); // jc wb_end (already remembered!)
    mov_abs_load(&mut c, R9, BSS_REMSET_COUNT);
    cmp_ri32(&mut c, R9, REMSET_CAPACITY);
    let wb_ov = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x6F, 0xF0, 61]); // bts qword [rdi - 16], 61
    mov_abs_lea(&mut c, R10, BSS_REMSET);
    c.extend_from_slice(&[0x4B, 0x89, 0x3C, 0xCA]); // mov [r10 + r9*8], rdi
    add_ri32(&mut c, R9, 1);
    mov_abs_store(&mut c, BSS_REMSET_COUNT, R9);
    wb_ret.push(emit_jmp_rel32(&mut c));
    patch_rel32_here(&mut c, wb_ov);
    mov_ri64(&mut c, R9, 1);
    mov_abs_store(&mut c, BSS_REMSET_OVERFLOW, R9);
    let wb_end = c.len();
    for j in wb_ret {
        patch_rel32(&mut c, j, wb_end);
    }
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 3. `rt_load_global(bid: rdi) -> rax` & `rt_store_global(bid: rdi, val: rsi)`
    //    Main uses BSS_GLOBALS; workers use private TLS fs:[0] + (BSS_GLOBALS - BSS_VADDR)!
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_load_global = vaddr(&c);
    c.extend_from_slice(&[0x48, 0x81, 0xE7]);
    c.extend_from_slice(&8191u32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]);
    mov_abs_load(&mut c, R10, BSS_ISO_IS_WORKER);
    test_rr(&mut c, R10, R10);
    let lg_worker = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RAX, BSS_GLOBALS as i64);
    let lg_do = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, lg_worker);
    emit_fs_iso_ptr(&mut c, RAX);
    lea_rm(&mut c, RAX, RAX, (BSS_GLOBALS - BSS_VADDR) as i32);
    patch_rel32_here(&mut c, lg_do);
    add_rr(&mut c, RAX, RDI);
    mov_rm(&mut c, RAX, RAX, 0);
    c.push(0xC3);

    align16(&mut c);
    let rt_store_global = vaddr(&c);
    c.extend_from_slice(&[0x48, 0x81, 0xE7]);
    c.extend_from_slice(&8191u32.to_le_bytes());
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]);
    mov_abs_load(&mut c, R10, BSS_ISO_IS_WORKER);
    test_rr(&mut c, R10, R10);
    let sg_worker = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RAX, BSS_GLOBALS as i64);
    let sg_do = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, sg_worker);
    emit_fs_iso_ptr(&mut c, RAX);
    lea_rm(&mut c, RAX, RAX, (BSS_GLOBALS - BSS_VADDR) as i32);
    patch_rel32_here(&mut c, sg_do);
    add_rr(&mut c, RAX, RDI);
    mov_mr(&mut c, RAX, 0, RSI);
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 4. `rt_const_string(idx: rdi)` & `rt_const_bigint(idx: rdi)` (O(1) `.rodata` lookup)
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_const_string = vaddr(&c);
    mov_abs_load(&mut c, RAX, BSS_RODATA_STRS);
    mov_rm(&mut c, RAX, RAX, 0); // strings table vaddr
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]); // shl rdi, 3
    add_rr(&mut c, RAX, RDI);
    mov_rm(&mut c, RAX, RAX, 0);
    c.push(0xC3);

    align16(&mut c);
    let rt_const_bigint = vaddr(&c);
    mov_abs_load(&mut c, RAX, BSS_RODATA_STRS);
    mov_rm(&mut c, RAX, RAX, 8); // bigints table vaddr
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]); // shl rdi, 3
    add_rr(&mut c, RAX, RDI);
    mov_rm(&mut c, RAX, RAX, 0);
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 5. `rt_alloc_string(ptr: rdi, len: rsi) -> rax`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_alloc_string = vaddr(&c);
    // push rbx; push r12; push r13
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55]);
    mov_rr(&mut c, R12, RDI); // src
    mov_rr(&mut c, R13, RSI); // len
    // bytes = len + 24
    c.extend_from_slice(&[0x49, 0x8D, 0x7D, 24]); // lea rdi, [r13 + 24]
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RBX, RAX);
    mov_ri64(&mut c, RAX, STRING_HEADER as i64);
    mov_mr(&mut c, RBX, 0, RAX);
    mov_mr(&mut c, RBX, 8, R13); // len
    // rep movsb: rdi = rbx+16, rsi = r12, rcx = r13
    c.extend_from_slice(&[0x48, 0x8D, 0x7B, 16]); // lea rdi, [rbx + 16]
    mov_rr(&mut c, RSI, R12);
    mov_rr(&mut c, RCX, R13);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // mov byte ptr [rdi], 0 (NUL terminate)
    mov_rr(&mut c, RAX, RBX);
    c.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // 5a. `rt_clone_bigint(ro_ptr: rdi) -> rax` (clones immutable rodata BigInt onto isolate GC heap)
    align16(&mut c);
    let rt_clone_bigint = vaddr(&c);
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55]); // push rbx, r12, r13
    mov_rr(&mut c, R12, RDI); // src rodata BigInt
    c.extend_from_slice(&[0x45, 0x8B, 0x6C, 0x24, 0x08]); // mov r13d, [r12 + 8] (limb count)
    c.extend_from_slice(&[0x49, 0xC1, 0xE5, 2]); // shl r13, 2
    add_ri32(&mut c, R13, 16); // payload_bytes = 16 + len * 4
    mov_rr(&mut c, RDI, R13);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RBX, RAX);
    mov_rr(&mut c, RDI, RBX);
    mov_rr(&mut c, RSI, R12);
    mov_rr(&mut c, RCX, R13);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    mov_rr(&mut c, RAX, RBX);
    c.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    align16(&mut c);
    let utf8_lossy_off = emit_utf8_lossy_x86_64(&mut c);

    // -------------------------------------------------------------------------
    // 6–8. Aggregate helpers adapt their SysV arguments to the common allocator.
    // -------------------------------------------------------------------------
    align16(&mut c);
    let alloc_aggregate_off = c.len();
    emit_alloc_aggregate(&mut c, bump_alloc_off);

    // `rt_alloc_record(n: rdi, bitmap_ptr: rsi, fields_ptr: rdx) -> rax`
    align16(&mut c);
    let rt_alloc_record = vaddr(&c);
    mov_rr(&mut c, RCX, RDX);
    mov_rr(&mut c, RDX, RSI);
    mov_rr(&mut c, RSI, RDI);
    mov_ri64(&mut c, RDI, 33); // NATIVE_RECORD
    xor_rr(&mut c, R9, R9); // no prefix
    jmp_local(&mut c, alloc_aggregate_off);

    // `rt_alloc_sum(tag: rdi, n: rsi, bitmap_ptr: rdx, fields_ptr: rcx) -> rax`
    align16(&mut c);
    let rt_alloc_sum = vaddr(&c);
    mov_rr(&mut c, R8, RDI); // tag prefix
    mov_ri64(&mut c, RDI, 34); // NATIVE_SUM
    mov_ri64(&mut c, R9, 1);
    jmp_local(&mut c, alloc_aggregate_off);

    // `rt_alloc_closure(code_ptr: rdi, bitmap_ptr: rsi, n: rdx, caps_ptr: rcx) -> rax`
    align16(&mut c);
    let rt_alloc_closure = vaddr(&c);
    mov_rr(&mut c, R8, RDI); // code pointer prefix
    mov_ri64(&mut c, RDI, CLOSURE_HEADER as i64);
    c.extend_from_slice(&[0x48, 0x87, 0xD6]); // xchg rsi, rdx
    mov_ri64(&mut c, R9, 1);
    jmp_local(&mut c, alloc_aggregate_off);

    // -------------------------------------------------------------------------
    // 9. `rt_patch_closure(cl: rdi, idx: rsi, val: rdx)`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_patch_closure = vaddr(&c);
    mov_rr(&mut c, R9, RDI); // preserve owner for write barrier
    c.extend_from_slice(&[0x48, 0xC1, 0xE6, 3]); // shl rsi, 3
    add_rr(&mut c, R9, RSI);
    mov_mr(&mut c, R9, 24, RDX);
    mov_rr(&mut c, RSI, RDX); // (rdi=closure, rsi=val)
    jmp_local(&mut c, rt_write_barrier - (base_vaddr as usize));

    // -------------------------------------------------------------------------
    // 10. `rt_box(type_tag: rdi, payload: rsi) -> rax`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_box = vaddr(&c);
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55]); // push r12, r13
    mov_rr(&mut c, R12, RDI);
    mov_rr(&mut c, R13, RSI);
    mov_ri64(&mut c, RDI, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, ANY_BOX_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, R12);
    mov_mr(&mut c, RAX, 16, R13);
    c.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    // -------------------------------------------------------------------------
    // 11. `rt_try_cast(boxed: rdi, expected_tag: rsi)` -> Option payload.
    // -------------------------------------------------------------------------
    c.resize(c.len().next_multiple_of(8), 0x90);
    let try_cast_ref_bitmap_vaddr = vaddr(&c);
    c.extend_from_slice(&1u64.to_le_bytes()); // 1-bit GC bitmap for heap-ref payloads in Some(payload)
    align16(&mut c);
    let rt_try_cast = vaddr(&c);
    // SysV (boxed: rdi, expected_tag: rsi). Produce Some(payload) or None.
    c.extend_from_slice(&[0x48, 0x85, 0xFF]); // test rdi, rdi
    let null = emit_jcc_rel32(&mut c, 0x84); // je .none
    mov_rm(&mut c, RAX, RDI, 8);
    emit_native_tag_difference(&mut c, RAX, RSI, RCX);
    let none = emit_jcc_rel32(&mut c, 0x85); // jne .none
    // .some: pass 1-bit ref bitmap when actual_tag is a heap reference (>= 16 && != 18 && !(36..=39))
    mov_rm(&mut c, RAX, RDI, 8);
    c.extend_from_slice(&[0x48, 0x8D, 0x4F, 16]); // lea rcx, [rdi + 16]
    xor_rr(&mut c, RDX, RDX);
    cmp_ri32(&mut c, RAX, 16);
    let tc_scalar1 = emit_jcc_rel32(&mut c, 0x82); // jb
    cmp_ri32(&mut c, RAX, 18);
    let tc_scalar2 = emit_jcc_rel32(&mut c, 0x84); // je (Symbol)
    cmp_ri32(&mut c, RAX, 36);
    let tc_is_ref = emit_jcc_rel32(&mut c, 0x82); // jb
    cmp_ri32(&mut c, RAX, 39);
    let tc_scalar3 = emit_jcc_rel32(&mut c, 0x86); // jbe (OS handles 36..=39)
    patch_rel32_here(&mut c, tc_is_ref);
    mov_ri64(&mut c, RDX, try_cast_ref_bitmap_vaddr as i64);
    patch_rel32_here(&mut c, tc_scalar1);
    patch_rel32_here(&mut c, tc_scalar2);
    patch_rel32_here(&mut c, tc_scalar3);
    mov_ri64(&mut c, RDI, 1);
    mov_ri64(&mut c, RSI, 1);
    jmp_local(&mut c, rt_alloc_sum - (base_vaddr as usize));
    // .none:
    patch_rel32_here(&mut c, null);
    patch_rel32_here(&mut c, none);
    xor_rr(&mut c, RDI, RDI);
    xor_rr(&mut c, RSI, RSI);
    xor_rr(&mut c, RDX, RDX);
    xor_rr(&mut c, RCX, RCX);
    jmp_local(&mut c, rt_alloc_sum - (base_vaddr as usize));

    // -------------------------------------------------------------------------
    // 12. Native `try`/`raise`/`with-delimiter`/`call/cc`/`extent`/`scratch` Linux runtime!
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_try_push = vaddr(&c);
    // (saved_regs_ptr: rdi, catch_rip: rsi, handler_cl: rdx, expected_tag: rcx)
    // The closure is already in saved r13. The tag occupies the word after SavedRegs.
    mov_abs_load(&mut c, RAX, BSS_HANDLER_SP);
    cmp_ri32(&mut c, RAX, HANDLER_CAPACITY);
    let handlers_full = emit_jcc_rel32(&mut c, 0x83); // jae
    patch_rel32(&mut c, handlers_full, allocation_failed);
    mov_rr(&mut c, R8, RAX);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax
    mov_abs_store(&mut c, BSS_HANDLER_SP, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 7]); // shl r8, 7 (*128)
    mov_abs_lea(&mut c, R9, BSS_HANDLERS);
    add_rr(&mut c, R8, R9);
    // Copy nine saved registers; the catch address and filter are explicit.
    for i in 0..9 {
        mov_rm(&mut c, RAX, RDI, i * 8);
        mov_mr(&mut c, R8, i * 8, RAX);
    }
    mov_mr(&mut c, R8, 72, RSI); // saved_rip = catch_rip
    mov_mr(&mut c, R8, 80, RCX); // zero is the Any catch-all filter
    mov_abs_load(&mut c, RAX, BSS_SHADOW_TOP);
    mov_mr(&mut c, R8, 88, RAX);
    mov_abs_load(&mut c, RAX, BSS_SCRATCH_SP);
    mov_mr(&mut c, R8, 96, RAX);
    mov_abs_load(&mut c, RAX, BSS_EXTENT_SP);
    mov_mr(&mut c, R8, 104, RAX);
    mov_abs_load(&mut c, RAX, BSS_NEXT_HANDLER_ID);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax (1-based handler_id)
    mov_abs_store(&mut c, BSS_NEXT_HANDLER_ID, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 16]); // shl rax, 16
    mov_abs_load(&mut c, R9, BSS_DELIM_SP);
    c.extend_from_slice(&[0x4C, 0x09, 0xC8]); // or rax, r9 -> (handler_id << 16) | delim_sp
    mov_mr(&mut c, R8, 112, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R8, 120, RAX);
    c.push(0xC3);

    align16(&mut c);
    let rt_try_pop = vaddr(&c);
    mov_abs_load(&mut c, RAX, BSS_HANDLER_SP);
    c.extend_from_slice(&[0x48, 0x85, 0xC0]);
    let done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]); // dec rax
    mov_abs_store(&mut c, BSS_HANDLER_SP, RAX);
    patch_rel32_here(&mut c, done);
    c.push(0xC3);

    align16(&mut c);
    let rt_raise = vaddr(&c);
    // (boxed_err: rdi) -> *const RestorePlan
    xor_rr(&mut c, RSI, RSI); // explicit user raises are not reported here
    let ordinary_raise = emit_jmp_rel32(&mut c);
    let raise_diagnostic_off = c.len();
    mov_ri64(&mut c, RSI, 1);
    patch_rel32_here(&mut c, ordinary_raise);
    mov_abs_load(&mut c, RAX, BSS_HANDLER_SP);
    let find_handler = c.len();
    c.extend_from_slice(&[0x48, 0x85, 0xC0]);
    let has_handler = emit_jcc_rel32(&mut c, 0x85);
    // No matching handler. Runtime diagnostics use a boxed String.
    test_rr(&mut c, RSI, RSI);
    let silent = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RSI, RDI, 16);
    mov_rm(&mut c, RDX, RSI, 8);
    add_ri32(&mut c, RSI, 16);
    mov_ri64(&mut c, RDI, 2);
    emit_syscall(&mut c, 1); // SYS_write
    emit_linux_newline(&mut c, 2);
    patch_rel32_here(&mut c, silent);
    mov_ri64(&mut c, RDI, 1);
    mov_ri64(&mut c, RAX, 231);
    c.extend_from_slice(&[0x0F, 0x05, 0xF4]); // exit_group; hlt
    // .has_handler:
    patch_rel32_here(&mut c, has_handler);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]); // dec rax
    mov_rr(&mut c, R8, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 7]); // shl r8, 7 (*128)
    mov_abs_lea(&mut c, R9, BSS_HANDLERS);
    add_rr(&mut c, R8, R9);
    mov_rm(&mut c, RCX, R8, 80); // expected tag
    c.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx
    let catch_all = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0x85, 0xFF]); // test rdi, rdi
    let missing_value = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32(&mut c, missing_value, find_handler);
    mov_rm(&mut c, RDX, RDI, 8); // actual tag
    emit_native_tag_difference(&mut c, RDX, RCX, R10);
    let mismatch = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32(&mut c, mismatch, find_handler);
    mov_rm(&mut c, RDI, RDI, 16); // matching typed handler receives the unboxed payload
    patch_rel32_here(&mut c, catch_all);
    // Keep matched handler slot `idx` alive (`BSS_HANDLER_SP = idx + 1`) and store `err` at `[R8 + 120]`
    // so any `try` or GC triggered inside dynamic-extent exit hooks cannot overwrite or collect it!
    lea_rm(&mut c, R11, RAX, 1);
    mov_abs_store(&mut c, BSS_HANDLER_SP, R11);
    mov_mr(&mut c, R8, 120, RDI);
    // Unwind any dynamic extents entered inside the unwound `try` body (running exit hooks!)
    mov_rm(&mut c, R10, R8, 104); // saved_extent_sp
    mov_abs_load(&mut c, R11, BSS_EXTENT_SP);
    cmp_rr(&mut c, R11, R10);
    let ext_ok = emit_jcc_rel32(&mut c, 0x86); // jbe ext_ok
    // Preserve r8 (handler slot), rax (handler idx), r10 (saved_extent_sp) in callee-saved regs (16B aligned).
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56]); // push r12, r13, r14 (24B + 8B ret = 32B aligned)
    mov_rr(&mut c, R12, R8);
    mov_rr(&mut c, R13, RAX);
    mov_rr(&mut c, R14, R10);
    let ext_loop = c.len();
    mov_abs_load(&mut c, RAX, BSS_EXTENT_SP);
    cmp_rr(&mut c, RAX, R14);
    let ext_done = emit_jcc_rel32(&mut c, 0x86); // jbe ext_done
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]); // dec rax
    mov_abs_store(&mut c, BSS_EXTENT_SP, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // *32
    mov_abs_lea(&mut c, R9, BSS_EXTENTS);
    add_rr(&mut c, RAX, R9);
    mov_rm(&mut c, RDI, RAX, 8); // exit closure
    test_rr(&mut c, RDI, RDI);
    let ext_skip_call = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RDI, 16); // code ptr
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    patch_rel32_here(&mut c, ext_skip_call);
    let ext_back = emit_jmp_rel32(&mut c);
    patch_rel32(&mut c, ext_back, ext_loop);
    patch_rel32_here(&mut c, ext_done);
    mov_rr(&mut c, R8, R12);
    mov_rr(&mut c, RAX, R13);
    c.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C]); // pop r14, r13, r12
    patch_rel32_here(&mut c, ext_ok);
    // Now pop matched handler `idx`, reload possibly GC-relocated `err`, and unwind shadow/scratch/delim.
    mov_abs_store(&mut c, BSS_HANDLER_SP, RAX);
    mov_rm(&mut c, RDI, R8, 120);
    mov_rm(&mut c, RAX, R8, 88);
    mov_abs_store(&mut c, BSS_SHADOW_TOP, RAX);
    // O(1) unwind of any active `with-scratch` frames entered inside the unwound `try` body
    mov_rm(&mut c, R10, R8, 96); // saved_scratch_sp
    mov_abs_load(&mut c, R11, BSS_SCRATCH_SP);
    cmp_rr(&mut c, R11, R10);
    let scratch_ok = emit_jcc_rel32(&mut c, 0x86); // jbe scratch_ok
    mov_abs_store(&mut c, BSS_SCRATCH_SP, R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 3]); // shl r10, 3
    mov_abs_lea(&mut c, R11, BSS_SCRATCH_MARKS);
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, R10, R10, 0);
    mov_abs_store(&mut c, BSS_SCRATCH_CUR, R10);
    patch_rel32_here(&mut c, scratch_ok);
    // Expire any abandoned delimiters entered inside the unwound `try` body
    mov_rm(&mut c, R10, R8, 112); // (handler_id << 16) | saved_delim_sp
    and_ri32(&mut c, R10, 0xFFFF); // saved_delim_sp
    mov_abs_load(&mut c, R11, BSS_DELIM_SP);
    cmp_rr(&mut c, R11, R10);
    let delim_ok = emit_jcc_rel32(&mut c, 0x86); // jbe delim_ok
    mov_abs_store(&mut c, BSS_DELIM_SP, R10);
    patch_rel32_here(&mut c, delim_ok);
    mov_abs_lea(&mut c, R9, BSS_RESTORE_PLAN);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R9, 0, RAX); // dst_rsp = 0
    mov_mr(&mut c, R9, 8, RAX); // src_ptr = 0
    mov_mr(&mut c, R9, 16, RAX); // copy_len = 0
    mov_mr(&mut c, R9, 24, RDI); // boxed Any or checked payload
    for i in 0..10 {
        mov_rm(&mut c, RAX, R8, i * 8);
        mov_mr(&mut c, R9, 32 + i * 8, RAX);
    }
    mov_rr(&mut c, RAX, R9);
    c.push(0xC3);

    let rt_raise_trap = base_vaddr as usize
        + emit_raise_native_trap(&mut c, base_vaddr, bump_alloc_off, raise_diagnostic_off,
            rt_box - base_vaddr as usize, rt_raise - base_vaddr as usize);

    align16(&mut c);
    let rt_set_top_error = vaddr(&c);
    mov_abs_store(&mut c, BSS_TOP_ERR, RDI);
    c.push(0xC3);

    align16(&mut c);
    let rt_delim_push = vaddr(&c);
    // (delim_rsp: rdi) -> delim_id (1-based, never 0)
    mov_abs_load(&mut c, RAX, BSS_DELIM_NEXT);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax
    mov_abs_store(&mut c, BSS_DELIM_NEXT, RAX);
    mov_rr(&mut c, R8, RAX);
    mov_abs_load(&mut c, R9, BSS_DELIM_SP);
    cmp_ri32(&mut c, R9, DELIM_CAPACITY);
    let delim_overflow = emit_jcc_rel32(&mut c, 0x83); // jae allocation_failed
    patch_rel32(&mut c, delim_overflow, allocation_failed);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xFF, 0xC1]);
    mov_abs_store(&mut c, BSS_DELIM_SP, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 5]); // *32
    mov_abs_lea(&mut c, R11, BSS_DELIMS);
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 0, R8); // id
    mov_mr(&mut c, R10, 8, RDI); // delim_rsp
    mov_abs_load(&mut c, R11, BSS_EXTENT_SP);
    mov_mr(&mut c, R10, 16, R11); // extent_depth
    mov_rr(&mut c, RAX, R8);
    c.push(0xC3);

    align16(&mut c);
    let rt_delim_pop = vaddr(&c);
    mov_abs_load(&mut c, RAX, BSS_DELIM_SP);
    test_rr(&mut c, RAX, RAX);
    let dp_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    mov_abs_store(&mut c, BSS_DELIM_SP, RAX);
    // Read popped delimiter's id and reclaim trailing BSS_CONTS slots bound to it.
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // *32
    mov_abs_lea(&mut c, R8, BSS_DELIMS);
    add_rr(&mut c, RAX, R8);
    mov_rm(&mut c, RDX, RAX, 0); // popped_delim_id
    mov_abs_lea(&mut c, R9, BSS_CONTS);
    let dp_reclaim_lp = c.len();
    mov_abs_load(&mut c, RAX, BSS_CONT_COUNT);
    test_rr(&mut c, RAX, RAX);
    let dp_reclaim_done1 = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, R8, RAX, -1);
    mov_rr(&mut c, R10, R8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // *128
    add_rr(&mut c, R10, R9);
    mov_rm(&mut c, R11, R10, 112); // cont.delim_id
    cmp_rr(&mut c, R11, RDX);
    let dp_reclaim_done2 = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_store(&mut c, BSS_CONT_COUNT, R8);
    jmp_local(&mut c, dp_reclaim_lp);
    patch_rel32_here(&mut c, dp_reclaim_done1);
    patch_rel32_here(&mut c, dp_reclaim_done2);
    patch_rel32_here(&mut c, dp_done);
    c.push(0xC3);

    let err_no_delim = emit_boxed_error(
        &mut c,
        base_vaddr,
        "ExpiredDelimiter: call/cc requires an enclosing with-delimiter",
    );
    let err_prot_cap = emit_boxed_error(
        &mut c,
        base_vaddr,
        "ProtectedExtentCapture: cannot capture continuation across protected extent",
    );
    let err_exp_invoke = emit_boxed_error(
        &mut c,
        base_vaddr,
        "ExpiredDelimiter: cannot invoke continuation after its delimiter exited",
    );

    // `rt_callcc_capture(saved_regs: rdi, cur_rsp: rsi, invoke_cont: rdx, recv_slot: rcx) -> cont_obj | (RestorePlan | 1)`
    align16(&mut c);
    let rt_callcc_capture = vaddr(&c);
    // 5 callee-saved pushes + 8B return address = 48B (16B aligned); sub rsp, 16 keeps 16B alignment ([rsp+0]=delim_id)
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 16]);
    mov_rr(&mut c, R12, RDI); // saved_regs
    mov_rr(&mut c, R13, RSI); // cur_rsp
    mov_rr(&mut c, R14, RDX); // invoke_cont_addr
    // Read top delimiter's delim_rsp (raise catchable ExpiredDelimiter if BSS_DELIM_SP == 0)
    mov_abs_load(&mut c, RAX, BSS_DELIM_SP);
    test_rr(&mut c, RAX, RAX);
    let no_delim = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8, 0x48, 0xC1, 0xE0, 5]); // (sp-1)*32
    mov_abs_lea(&mut c, R8, BSS_DELIMS);
    add_rr(&mut c, R8, RAX);
    mov_rm(&mut c, RAX, R8, 0); // delim_id
    mov_mr(&mut c, RSP, 0, RAX);
    mov_rm(&mut c, R15, R8, 8); // r15 = delim_rsp
    // Reject capture across any protected extent above delim.extent_depth
    mov_rm(&mut c, R9, R8, 16); // r9 = delim.extent_depth
    mov_abs_load(&mut c, R10, BSS_EXTENT_SP);
    let prot_loop = c.len();
    cmp_rr(&mut c, R9, R10);
    let prot_done = emit_jcc_rel32(&mut c, 0x83); // jae prot_done
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 5]); // *32
    mov_abs_lea(&mut c, RAX, BSS_EXTENTS);
    add_rr(&mut c, R11, RAX);
    mov_rm(&mut c, RAX, R11, 16); // protected flag
    test_rr(&mut c, RAX, RAX);
    let prot_fail = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x49, 0xFF, 0xC1]); // inc r9
    jmp_local(&mut c, prot_loop);
    patch_rel32_here(&mut c, prot_done);
    // len = delim_rsp - cur_rsp; allocate len + 8 with an 8-byte zero header so Major GC scans stack_buf conservatively!
    mov_rr(&mut c, RDI, R15);
    sub_rr(&mut c, RDI, R13);
    mov_rr(&mut c, RBX, RDI); // rbx = copy_len
    add_ri32(&mut c, RDI, 8);
    call_local(&mut c, bump_alloc_off); // rax = stack_buf (GC object base)
    mov_rr(&mut c, R15, RAX); // r15 = stack_buf
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R15, 0, RAX); // 8-byte zero header for conservative GC scan
    // Copy stack slice [cur_rsp .. delim_rsp) into stack_buf + 8
    mov_rr(&mut c, RDI, R15);
    add_ri32(&mut c, RDI, 8);
    mov_rr(&mut c, RSI, R13);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    // Allocate entry in BSS_CONTS: try tail, else reuse any expired slot whose delim_id is no longer live
    mov_abs_load(&mut c, R8, BSS_CONT_COUNT);
    cmp_ri32(&mut c, R8, CONT_CAPACITY);
    let cont_scan_expired = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, R9, R8);
    c.extend_from_slice(&[0x49, 0xFF, 0xC0]);
    mov_abs_store(&mut c, BSS_CONT_COUNT, R8);
    let cont_slot_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, cont_scan_expired);
    xor_rr(&mut c, R9, R9);
    mov_abs_load(&mut c, RCX, BSS_DELIM_SP);
    mov_abs_lea(&mut c, RSI, BSS_DELIMS);
    let cs_outer = c.len();
    cmp_ri32(&mut c, R9, CONT_CAPACITY);
    let cont_overflow = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, cont_overflow, allocation_failed);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]);
    mov_abs_lea(&mut c, R11, BSS_CONTS);
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, RAX, R10, 112); // candidate delim_id
    xor_rr(&mut c, RDI, RDI);
    let cs_inner = c.len();
    cmp_rr(&mut c, RDI, RCX);
    let cs_reusable = emit_jcc_rel32(&mut c, 0x83); // not in live delims -> reuse R9!
    mov_rr(&mut c, RDX, RDI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 5]);
    add_rr(&mut c, RDX, RSI);
    mov_rm(&mut c, RDX, RDX, 0);
    cmp_rr(&mut c, RDX, RAX);
    let cs_still_live = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RDI, 1);
    jmp_local(&mut c, cs_inner);
    patch_rel32_here(&mut c, cs_still_live);
    add_ri32(&mut c, R9, 1);
    jmp_local(&mut c, cs_outer);
    patch_rel32_here(&mut c, cs_reusable);
    patch_rel32_here(&mut c, cont_slot_ready);
    // Fill BSS_CONTS[r9]: [0]=dst_rsp, [8]=src_ptr, [16]=copy_len, [24..104]=SavedRegs,
    // [104]=shadow_top, [112]=delim_id, [120]=packed(handler|extent<<16|scratch<<32|delim<<48)
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // *128
    mov_abs_lea(&mut c, R11, BSS_CONTS);
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 0, R13); // dst_rsp
    mov_mr(&mut c, R10, 8, R15); // src_ptr
    mov_mr(&mut c, R10, 16, RBX); // copy_len
    for i in 0..10 {
        mov_rm(&mut c, RAX, R12, i * 8);
        mov_mr(&mut c, R10, 24 + i * 8, RAX);
    }
    mov_abs_load(&mut c, RAX, BSS_SHADOW_TOP);
    mov_mr(&mut c, R10, 104, RAX);
    mov_rm(&mut c, RAX, RSP, 0); // delim_id
    mov_mr(&mut c, R10, 112, RAX);
    mov_abs_load(&mut c, RAX, BSS_HANDLER_SP);
    mov_abs_load(&mut c, RDX, BSS_EXTENT_SP);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 16]); // shl rdx, 16
    c.extend_from_slice(&[0x48, 0x09, 0xD0]); // or rax, rdx
    mov_abs_load(&mut c, RDX, BSS_SCRATCH_SP);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 32]); // shl rdx, 32
    c.extend_from_slice(&[0x48, 0x09, 0xD0]); // or rax, rdx
    mov_abs_load(&mut c, RDX, BSS_DELIM_SP);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 48]); // shl rdx, 48
    c.extend_from_slice(&[0x48, 0x09, 0xD0]); // or rax, rdx
    mov_mr(&mut c, R10, 120, RAX);
    // Snapshot active dynamic extents & exception handlers into GC-pinned (header=0) buffers
    // stored in BSS_CONT_SNAPS[cont_id * 16] = (ext_snap_ptr, handler_snap_ptr).
    mov_rr(&mut c, R12, R9); // cont_id
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 4]); // *16
    mov_abs_lea(&mut c, R11, BSS_CONT_SNAPS);
    add_rr(&mut c, R10, R11);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R10, 0, RAX);
    mov_mr(&mut c, R10, 8, RAX);
    // Snapshot BSS_EXTENTS[0..BSS_EXTENT_SP] if non-empty
    mov_abs_load(&mut c, RAX, BSS_EXTENT_SP);
    test_rr(&mut c, RAX, RAX);
    let cap_no_ext = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // ext_bytes = ext_sp * 32
    mov_rr(&mut c, RBX, RAX);
    lea_rm(&mut c, RDI, RBX, 8);
    call_local(&mut c, bump_alloc_off);
    xor_rr(&mut c, RCX, RCX);
    mov_mr(&mut c, RAX, 0, RCX); // header = 0 (GC pinned conservative scan)
    lea_rm(&mut c, RDI, RAX, 8);
    mov_abs_lea(&mut c, RSI, BSS_EXTENTS);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3, 0xFC, 0xF3, 0x48, 0xA5]); // rep movsq
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 4]);
    mov_abs_lea(&mut c, R11, BSS_CONT_SNAPS);
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 0, RAX); // ext_snap_ptr
    patch_rel32_here(&mut c, cap_no_ext);
    // Snapshot BSS_HANDLERS[0..BSS_HANDLER_SP] if non-empty
    mov_abs_load(&mut c, RAX, BSS_HANDLER_SP);
    test_rr(&mut c, RAX, RAX);
    let cap_no_hdl = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 7]); // hdl_bytes = hdl_sp * 128
    mov_rr(&mut c, RBX, RAX);
    lea_rm(&mut c, RDI, RBX, 8);
    call_local(&mut c, bump_alloc_off);
    xor_rr(&mut c, RCX, RCX);
    mov_mr(&mut c, RAX, 0, RCX); // header = 0 (GC pinned conservative scan)
    lea_rm(&mut c, RDI, RAX, 8);
    mov_abs_lea(&mut c, RSI, BSS_HANDLERS);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3, 0xFC, 0xF3, 0x48, 0xA5]); // rep movsq
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 4]);
    mov_abs_lea(&mut c, R11, BSS_CONT_SNAPS);
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 8, RAX); // handler_snap_ptr
    patch_rel32_here(&mut c, cap_no_hdl);
    // Allocate 40-byte CONT heap object: [0]=hdr, [8]=3, [16]=invoke_cont_addr, [24]=cont_id(r12), [32]=delim_id
    mov_ri64(&mut c, RDI, 40);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, 29); // CONT
    mov_mr(&mut c, RAX, 0, RCX);
    mov_ri64(&mut c, RCX, 3);
    mov_mr(&mut c, RAX, 8, RCX);
    mov_mr(&mut c, RAX, 16, R14); // invoke_cont_addr
    mov_mr(&mut c, RAX, 24, R12); // cont_id
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // *128
    mov_abs_lea(&mut c, R11, BSS_CONTS);
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, RCX, R10, 112); // owning delim_id
    mov_mr(&mut c, RAX, 32, RCX);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 16, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
    patch_rel32_here(&mut c, no_delim);
    mov_ri64(&mut c, RDI, err_no_delim);
    let cap_raise = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, prot_fail);
    mov_ri64(&mut c, RDI, err_prot_cap);
    patch_rel32_here(&mut c, cap_raise);
    call_local(&mut c, raise_diagnostic_off);
    c.extend_from_slice(&[0x48, 0x83, 0xC8, 0x01]); // or rax, 1 (tagged RestorePlan)
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 16, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // `rt_cont_prepare_invoke(cont_obj: rdi, val: rsi) -> *const RestorePlan`
    align16(&mut c);
    let rt_cont_prepare_invoke = vaddr(&c);
    // push rbx, r12, r13, r14, r15 (5 pushes -> RSP%16==0); sub rsp, 16 ([rsp+0]=val GC-rooted, [rsp+8]=saved_ext_sp)
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 16]);
    mov_mr(&mut c, RSP, 0, RSI); // root val across dynamic-wind exit/enter hooks
    mov_rm(&mut c, R14, RDI, 24); // cont_id
    mov_rm(&mut c, R8, RDI, 32); // expected delim_id token
    mov_abs_load(&mut c, RAX, BSS_CONT_COUNT);
    cmp_rr(&mut c, R14, RAX);
    let ci_oob_expired = emit_jcc_rel32(&mut c, 0x83); // jae -> expired
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 7]); // *128
    mov_abs_lea(&mut c, R12, BSS_CONTS);
    add_rr(&mut c, R12, RAX); // R12 = cont_entry
    // Verify slot still belongs to this continuation's captured delim_id (prevents slot-reuse ABA!)
    mov_rm(&mut c, R9, R12, 112); // slot delim_id
    cmp_rr(&mut c, R9, R8);
    let ci_gen_expired = emit_jcc_rel32(&mut c, 0x85); // jne -> expired
    // Verify continuation's delimiter is still active in BSS_DELIMS[0..BSS_DELIM_SP)
    mov_abs_load(&mut c, RCX, BSS_DELIM_SP);
    mov_abs_lea(&mut c, R10, BSS_DELIMS);
    xor_rr(&mut c, R11, R11);
    let ci_delim_lp = c.len();
    cmp_rr(&mut c, R11, RCX);
    let ci_delim_expired = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RAX, R11);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]);
    add_rr(&mut c, RAX, R10);
    mov_rm(&mut c, RDX, RAX, 0);
    cmp_rr(&mut c, RDX, R9);
    let ci_delim_ok = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, R11, 1);
    jmp_local(&mut c, ci_delim_lp);
    patch_rel32_here(&mut c, ci_oob_expired);
    patch_rel32_here(&mut c, ci_gen_expired);
    patch_rel32_here(&mut c, ci_delim_expired);
    mov_ri64(&mut c, RDI, err_exp_invoke);
    call_local(&mut c, raise_diagnostic_off);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 16, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
    patch_rel32_here(&mut c, ci_delim_ok);
    // Load ext_snap_ptr (R15) and saved_extent_sp ([rsp+8])
    mov_rm(&mut c, R10, R12, 120); // packed
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 16]);
    and_ri32(&mut c, R10, 0xFFFF); // saved_extent_sp
    mov_mr(&mut c, RSP, 8, R10);
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 4]); // cont_id * 16
    mov_abs_lea(&mut c, R11, BSS_CONT_SNAPS);
    add_rr(&mut c, RAX, R11);
    mov_rm(&mut c, R15, RAX, 0); // ext_snap_ptr
    // 1. Find exact common-prefix length `common` (R13) by comparing monotonic extent_ids at [+24]
    xor_rr(&mut c, R13, R13);
    test_rr(&mut c, R15, R15);
    let ci_cp_done0 = emit_jcc_rel32(&mut c, 0x84);
    mov_abs_load(&mut c, RBX, BSS_EXTENT_SP);
    mov_abs_lea(&mut c, R9, BSS_EXTENTS);
    let ci_cp_lp = c.len();
    cmp_rr(&mut c, R13, RBX);
    let ci_cp_done1 = emit_jcc_rel32(&mut c, 0x83);
    cmp_rr(&mut c, R13, R10);
    let ci_cp_done2 = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RAX, R13);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // i * 32
    mov_rr(&mut c, RCX, RAX);
    add_rr(&mut c, RCX, R9);
    mov_rm(&mut c, RCX, RCX, 24); // cur extent_id
    add_rr(&mut c, RAX, R15);
    mov_rm(&mut c, RDX, RAX, 32); // snap extent_id (snap + 8 + i*32 + 24)
    cmp_rr(&mut c, RCX, RDX);
    let ci_cp_done3 = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, R13, 1);
    jmp_local(&mut c, ci_cp_lp);
    for j in [ci_cp_done0, ci_cp_done1, ci_cp_done2, ci_cp_done3] {
        patch_rel32_here(&mut c, j);
    }
    // 2. Exit phase (LIFO): pop and call `exit` for all extents above `common` (R13)
    let ci_ext_lp = c.len();
    mov_abs_load(&mut c, RAX, BSS_EXTENT_SP);
    cmp_rr(&mut c, RAX, R13);
    let ci_ext_done = emit_jcc_rel32(&mut c, 0x86);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    mov_abs_store(&mut c, BSS_EXTENT_SP, RAX);
    // Drop abandoned exception handlers installed inside this popped extent (h.extent_sp > RAX)
    let ci_hdl_lp = c.len();
    mov_abs_load(&mut c, R10, BSS_HANDLER_SP);
    test_rr(&mut c, R10, R10);
    let ci_hdl_done1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x49, 0xFF, 0xCA]); // dec r10
    mov_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 7]); // *128
    mov_abs_lea(&mut c, R8, BSS_HANDLERS);
    add_rr(&mut c, R11, R8);
    mov_rm(&mut c, R8, R11, 104); // h.extent_sp
    cmp_rr(&mut c, R8, RAX);
    let ci_hdl_done2 = emit_jcc_rel32(&mut c, 0x86); // jbe (<= new_extent_sp)
    mov_abs_store(&mut c, BSS_HANDLER_SP, R10);
    jmp_local(&mut c, ci_hdl_lp);
    patch_rel32_here(&mut c, ci_hdl_done1);
    patch_rel32_here(&mut c, ci_hdl_done2);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]);
    mov_abs_lea(&mut c, R9, BSS_EXTENTS);
    add_rr(&mut c, RAX, R9);
    mov_rm(&mut c, RDI, RAX, 8);
    test_rr(&mut c, RDI, RDI);
    let ci_ext_skip = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RDI, 16);
    c.extend_from_slice(&[0xFF, 0xD0]);
    patch_rel32_here(&mut c, ci_ext_skip);
    jmp_local(&mut c, ci_ext_lp);
    patch_rel32_here(&mut c, ci_ext_done);
    // 2b. Drop abandoned caller `try` handlers (including at LCA depth) & nested delimiters BEFORE `enter` hooks!
    mov_rm(&mut c, R9, R12, 120);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 48]); // saved_delim_sp
    mov_abs_load(&mut c, R11, BSS_DELIM_SP);
    cmp_rr(&mut c, R11, R10);
    let ci_pre_dl_ok = emit_jcc_rel32(&mut c, 0x86);
    mov_abs_store(&mut c, BSS_DELIM_SP, R10);
    patch_rel32_here(&mut c, ci_pre_dl_ok);
    and_ri32(&mut c, R9, 0xFFFF); // saved_handler_sp
    mov_abs_load(&mut c, R10, BSS_HANDLER_SP);
    xor_rr(&mut c, R11, R11); // shared_h = 0
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 4]);
    mov_abs_lea(&mut c, RSI, BSS_CONT_SNAPS);
    add_rr(&mut c, RAX, RSI);
    mov_rm(&mut c, RSI, RAX, 8); // handler_snap_ptr
    test_rr(&mut c, RSI, RSI);
    let ci_sh_done0 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RSI, 8);
    mov_abs_lea(&mut c, RDI, BSS_HANDLERS);
    let ci_sh_lp = c.len();
    cmp_rr(&mut c, R11, R10);
    let ci_sh_done1 = emit_jcc_rel32(&mut c, 0x83);
    cmp_rr(&mut c, R11, R9);
    let ci_sh_done2 = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RAX, R11);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 7]); // *128
    mov_rr(&mut c, RCX, RDI);
    add_rr(&mut c, RCX, RAX);
    mov_rr(&mut c, RDX, RSI);
    add_rr(&mut c, RDX, RAX);
    mov_rm(&mut c, R8, RCX, 112); // live (handler_id << 16) | delim_sp
    mov_rm(&mut c, RAX, RDX, 112); // snap (handler_id << 16) | delim_sp
    cmp_rr(&mut c, R8, RAX);
    let ci_sh_done3 = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, R11, 1);
    jmp_local(&mut c, ci_sh_lp);
    for j in [ci_sh_done0, ci_sh_done1, ci_sh_done2, ci_sh_done3] {
        patch_rel32_here(&mut c, j);
    }
    mov_abs_store(&mut c, BSS_HANDLER_SP, R11);
    // 3. Enter phase (FIFO): re-enter captured extents from `common` (R13) up to `saved_extent_sp` ([rsp+8])
    let ci_ent_lp = c.len();
    mov_rm(&mut c, RBX, RSP, 8); // saved_extent_sp
    cmp_rr(&mut c, R13, RBX);
    let ci_ent_done = emit_jcc_rel32(&mut c, 0x83);
    test_rr(&mut c, R15, R15);
    let ci_ent_done2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RAX, R13);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]);
    lea_rm(&mut c, RBX, R15, 8);
    add_rr(&mut c, RBX, RAX); // &ext_snap[i]
    mov_rm(&mut c, RDI, RBX, 0); // enter closure
    test_rr(&mut c, RDI, RDI);
    let ci_ent_skip = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RDI, 16);
    c.extend_from_slice(&[0xFF, 0xD0]);
    patch_rel32_here(&mut c, ci_ent_skip);
    mov_abs_load(&mut c, RAX, BSS_EXTENT_SP);
    cmp_ri32(&mut c, RAX, EXTENT_CAPACITY);
    let ci_ent_ov = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, ci_ent_ov, allocation_failed);
    mov_rr(&mut c, R9, RAX);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]);
    mov_abs_store(&mut c, BSS_EXTENT_SP, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 5]);
    mov_abs_lea(&mut c, R10, BSS_EXTENTS);
    add_rr(&mut c, R9, R10);
    mov_rm(&mut c, RAX, RBX, 0);
    mov_mr(&mut c, R9, 0, RAX);
    mov_rm(&mut c, RAX, RBX, 8);
    mov_mr(&mut c, R9, 8, RAX);
    mov_rm(&mut c, RAX, RBX, 16);
    mov_mr(&mut c, R9, 16, RAX);
    mov_rm(&mut c, RAX, RBX, 24);
    mov_mr(&mut c, R9, 24, RAX);
    add_ri32(&mut c, R13, 1);
    jmp_local(&mut c, ci_ent_lp);
    patch_rel32_here(&mut c, ci_ent_done);
    patch_rel32_here(&mut c, ci_ent_done2);
    // 4. Restore captured exception handlers BSS_HANDLERS[0..saved_handler_sp] from handler_snap_ptr
    mov_rm(&mut c, R10, R12, 120);
    and_ri32(&mut c, R10, 0xFFFF); // saved_handler_sp
    mov_abs_store(&mut c, BSS_HANDLER_SP, R10);
    test_rr(&mut c, R10, R10);
    let ci_h_empty = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 4]);
    mov_abs_lea(&mut c, R11, BSS_CONT_SNAPS);
    add_rr(&mut c, RAX, R11);
    mov_rm(&mut c, RSI, RAX, 8); // handler_snap_ptr
    test_rr(&mut c, RSI, RSI);
    let ci_h_empty2 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RSI, 8);
    mov_abs_lea(&mut c, RDI, BSS_HANDLERS);
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 4, 0xFC, 0xF3, 0x48, 0xA5]); // (hdl_sp * 16) qwords = hdl_sp * 128B
    patch_rel32_here(&mut c, ci_h_empty);
    patch_rel32_here(&mut c, ci_h_empty2);
    // 5. Restore shadow_top, scratch_sp, delim_sp
    mov_rm(&mut c, RAX, R12, 104);
    mov_abs_store(&mut c, BSS_SHADOW_TOP, RAX);
    mov_rm(&mut c, RCX, R12, 120); // packed
    mov_rr(&mut c, R10, RCX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]);
    and_ri32(&mut c, R10, 0xFFFF); // saved_scratch_sp
    mov_abs_load(&mut c, R11, BSS_SCRATCH_SP);
    cmp_rr(&mut c, R11, R10);
    let ci_sc_ok = emit_jcc_rel32(&mut c, 0x86);
    mov_abs_store(&mut c, BSS_SCRATCH_SP, R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 3]);
    mov_abs_lea(&mut c, R11, BSS_SCRATCH_MARKS);
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, R10, R10, 0);
    mov_abs_store(&mut c, BSS_SCRATCH_CUR, R10);
    patch_rel32_here(&mut c, ci_sc_ok);
    mov_rr(&mut c, R10, RCX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 48]); // saved_delim_sp
    mov_abs_load(&mut c, R11, BSS_DELIM_SP);
    cmp_rr(&mut c, R11, R10);
    let ci_dl_ok = emit_jcc_rel32(&mut c, 0x86);
    mov_abs_store(&mut c, BSS_DELIM_SP, R10);
    patch_rel32_here(&mut c, ci_dl_ok);
    mov_abs_lea(&mut c, R9, BSS_RESTORE_PLAN);
    mov_rm(&mut c, RAX, R12, 0);
    mov_mr(&mut c, R9, 0, RAX); // dst_rsp
    mov_rm(&mut c, RAX, R12, 8);
    add_ri32(&mut c, RAX, 8); // skip 8-byte zero GC header on stack_buf
    mov_mr(&mut c, R9, 8, RAX); // src_ptr
    mov_rm(&mut c, RAX, R12, 16);
    mov_mr(&mut c, R9, 16, RAX); // copy_len
    mov_rm(&mut c, RSI, RSP, 0); // reload GC-rooted val
    mov_mr(&mut c, R9, 24, RSI); // return_val = val
    for i in 0..10 {
        mov_rm(&mut c, RAX, R12, 24 + i * 8);
        mov_mr(&mut c, R9, 32 + i * 8, RAX);
    }
    mov_rr(&mut c, RAX, R9);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 16, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // `rt_push_extent(enter: rdi, exit: rsi, protected: rdx)` & `rt_pop_extent()`
    // Calls `enter()` FIRST, and only pushes the extent onto BSS_EXTENTS if `enter()` returns normally.
    align16(&mut c);
    let rt_push_extent = vaddr(&c);
    // push r12, r13, r14 (odd -> RSP%16==0); sub rsp, 16 ([rsp+0]=enter, [rsp+8]=exit GC-rooted)
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x48, 0x83, 0xEC, 16]);
    mov_mr(&mut c, RSP, 0, RDI);
    mov_mr(&mut c, RSP, 8, RSI);
    mov_rr(&mut c, R14, RDX);
    test_rr(&mut c, RDI, RDI);
    let no_enter = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RDI, 16);
    c.extend_from_slice(&[0xFF, 0xD0]); // call enter(enter)
    patch_rel32_here(&mut c, no_enter);
    mov_rm(&mut c, R12, RSP, 0);
    mov_rm(&mut c, R13, RSP, 8);
    mov_abs_load(&mut c, RAX, BSS_EXTENT_SP);
    cmp_ri32(&mut c, RAX, EXTENT_CAPACITY);
    let ext_overflow = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, ext_overflow, allocation_failed);
    mov_rr(&mut c, R8, RAX);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]);
    mov_abs_store(&mut c, BSS_EXTENT_SP, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 5]); // *32
    mov_abs_lea(&mut c, R9, BSS_EXTENTS);
    add_rr(&mut c, R8, R9);
    mov_mr(&mut c, R8, 0, R12);
    mov_mr(&mut c, R8, 8, R13);
    mov_mr(&mut c, R8, 16, R14);
    mov_abs_load(&mut c, RAX, BSS_NEXT_EXTENT_ID);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax (1-based unique extent_id)
    mov_abs_store(&mut c, BSS_NEXT_EXTENT_ID, RAX);
    mov_mr(&mut c, R8, 24, RAX);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 16, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    align16(&mut c);
    let rt_pop_extent = vaddr(&c);
    c.extend_from_slice(&[0x41, 0x54]); // push r12
    mov_abs_load(&mut c, RAX, BSS_EXTENT_SP);
    test_rr(&mut c, RAX, RAX);
    let pe_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    mov_abs_store(&mut c, BSS_EXTENT_SP, RAX);
    // Drop abandoned exception handlers installed inside this popped extent (h.extent_sp > RAX)
    let ci_hdl_lp = c.len();
    mov_abs_load(&mut c, R10, BSS_HANDLER_SP);
    test_rr(&mut c, R10, R10);
    let ci_hdl_done1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x49, 0xFF, 0xCA]); // dec r10
    mov_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 7]); // *128
    mov_abs_lea(&mut c, R8, BSS_HANDLERS);
    add_rr(&mut c, R11, R8);
    mov_rm(&mut c, R8, R11, 104); // h.extent_sp
    cmp_rr(&mut c, R8, RAX);
    let ci_hdl_done2 = emit_jcc_rel32(&mut c, 0x86); // jbe (<= new_extent_sp)
    mov_abs_store(&mut c, BSS_HANDLER_SP, R10);
    jmp_local(&mut c, ci_hdl_lp);
    patch_rel32_here(&mut c, ci_hdl_done1);
    patch_rel32_here(&mut c, ci_hdl_done2);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]);
    mov_abs_lea(&mut c, R8, BSS_EXTENTS);
    add_rr(&mut c, R8, RAX);
    mov_rm(&mut c, R12, R8, 8); // exit closure
    test_rr(&mut c, R12, R12);
    let pe_no_exit = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RDI, R12);
    mov_rm(&mut c, RAX, R12, 16);
    c.extend_from_slice(&[0xFF, 0xD0]);
    patch_rel32_here(&mut c, pe_done);
    patch_rel32_here(&mut c, pe_no_exit);
    c.extend_from_slice(&[0x41, 0x5C, 0xC3]);

    // `rt_enter_scratch(stride: rdi, len: rsi) -> ptr` & `rt_exit_scratch()`
    align16(&mut c);
    let rt_enter_scratch = vaddr(&c);
    // Reserve a bounded, aligned extent before publishing its scope mark.
    mov_abs_load(&mut c, R8, BSS_SCRATCH_CUR);
    mov_abs_load(&mut c, R9, BSS_SCRATCH_SP);
    cmp_ri32(&mut c, R9, SCRATCH_MARK_CAPACITY);
    let marks_full = emit_jcc_rel32(&mut c, 0x83); // jae
    emit_checked_var_size(&mut c, RSI, RDI, 31, allocation_failed);
    c.extend_from_slice(&[0x48, 0x83, 0xE0, 0xF0]); // and rax, -16
    add_rr(&mut c, RAX, R8);
    let scratch_ptr_overflow = emit_jcc_rel32(&mut c, 0x82); // jc
    mov_abs_load(&mut c, R10, BSS_SCRATCH_END);
    cmp_rr(&mut c, RAX, R10);
    let scratch_full = emit_jcc_rel32(&mut c, 0x87); // ja
    for jump in [marks_full, scratch_ptr_overflow, scratch_full] {
        patch_rel32(&mut c, jump, allocation_failed);
    }
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xFF, 0xC1]);
    mov_abs_store(&mut c, BSS_SCRATCH_SP, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 3]);
    mov_abs_lea(&mut c, R11, BSS_SCRATCH_MARKS);
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 0, R8);
    mov_abs_store(&mut c, BSS_SCRATCH_CUR, RAX);
    mov_mr(&mut c, R8, 8, RSI); // [ptr + 8] = len
    mov_rr(&mut c, RAX, R8);
    c.push(0xC3);

    align16(&mut c);
    let rt_exit_scratch = vaddr(&c);
    mov_abs_load(&mut c, RAX, BSS_SCRATCH_SP);
    test_rr(&mut c, RAX, RAX);
    let es_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    mov_abs_store(&mut c, BSS_SCRATCH_SP, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 3]);
    mov_abs_lea(&mut c, R8, BSS_SCRATCH_MARKS);
    add_rr(&mut c, R8, RAX);
    mov_rm(&mut c, RAX, R8, 0);
    mov_abs_store(&mut c, BSS_SCRATCH_CUR, RAX);
    patch_rel32_here(&mut c, es_done);
    c.push(0xC3);

    align16(&mut c);
    let restore_off = c.len();
    emit_x86_64_restore(&mut c);
    let bad_file_path = emit_boxed_error(&mut c, base_vaddr, "IoError: file path contains NUL");
    let buf_ovf_err = emit_boxed_error(&mut c, base_vaddr, "OutOfMemory: buffer size overflow");
    let nonsend_iso_err = emit_boxed_error(&mut c, base_vaddr, "SendabilityError: cannot transfer non-sendable value across isolate boundary");
    let net_io_err = emit_boxed_error(&mut c, base_vaddr, "IoError: network/process operation failed");
    let parse_ipv4_port_off = emit_parse_ipv4_port_x86_64(&mut c);
    let resolve_addr_off = emit_linux_resolve_addr_x86_64(&mut c, base_vaddr, parse_ipv4_port_off);
    let rm_dir_at_off = emit_linux_rm_dir_at_x86_64(&mut c);
    let file_read_off = emit_file_read(
        &mut c, base_vaddr, bump_alloc_off, raise_diagnostic_off, restore_off, bad_file_path,
    );
    let file_write_off = emit_file_write(
        &mut c, base_vaddr, raise_diagnostic_off, restore_off, bad_file_path,
    );
    let delete_err = emit_boxed_error(&mut c, base_vaddr, "IoError: cannot delete file");
    let dir_err = emit_boxed_error(&mut c, base_vaddr, "IoError: cannot create directory");
    let big_div_err = emit_boxed_error(&mut c, base_vaddr, "ArithmeticError: BigInt division by zero");
    let big_rem_err = emit_boxed_error(&mut c, base_vaddr, "ArithmeticError: BigInt remainder by zero");
    let big_range_err = emit_boxed_error(&mut c, base_vaddr, "ArithmeticError: BigInt out of I64 range");
    let [raise_big_div, raise_big_rem, raise_big_range] = [big_div_err, big_rem_err, big_range_err].map(|err| {
        align16(&mut c);
        let off = c.len();
        c.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]); // align rsp
        mov_ri64(&mut c, RDI, err);
        call_local(&mut c, raise_diagnostic_off);
        mov_rr(&mut c, R11, RAX);
        jmp_local(&mut c, restore_off);
        off
    });
    let big_rt = crate::x86_64_bigint::emit_x86_64_bigint_runtime(
        &mut c, bump_alloc_off, raise_big_div, raise_big_rem, raise_big_range,
    );

    // -------------------------------------------------------------------------
    // 13. `rt_intrinsic(op: rdi, argc: rsi, argv_ptr: rdx, extra: rcx) -> rax`
    //     Handles Linux syscalls (Print/Println/Eprint/Eprintln/ProcessExit/ArgsCount/ClockMonotonicNs),
    //     CellNew/CellSet, BufNew/BufAsSlice/BufAsReadSlice/BufFreeze/FrozenAsReadSlice, StrEq/StrConcat!
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_intrinsic = vaddr(&c);
    // Prologue: push rbp; mov rbp, rsp; push rbx; push r12; push r13; push r14; push r15 (48B -> 16B aligned after sub 8!)
    c.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 8]);
    mov_rr(&mut c, R12, RDI); // op
    mov_rr(&mut c, R13, RSI); // argc
    mov_rr(&mut c, R14, RDX); // argv_ptr
    mov_rr(&mut c, R15, RCX); // extra

    let mut done_jumps: Vec<usize> = Vec::new();
    let emit_ret_jmp = |buf: &mut Vec<u8>, jumps: &mut Vec<usize>| {
        buf.push(0xE9);
        jumps.push(buf.len());
        buf.extend_from_slice(&0i32.to_le_bytes());
    };

    // Case: Print / Println / Eprint / Eprintln -> Linux SYS_write(fd=1 or 2, ptr, len)!
    for (op_val, fd, newline) in [
        (Intrinsic::Print as u32, 1i64, false),
        (Intrinsic::Println as u32, 1i64, true),
        (Intrinsic::Eprint as u32, 2i64, false),
        (Intrinsic::Eprintln as u32, 2i64, true),
    ] {
        cmp_ri32(&mut c, R12, op_val as i32);
        let skip = emit_jcc_rel32(&mut c, 0x85); // jne
        // Load arg0 = [r14]
        mov_rm(&mut c, RBX, R14, 0);
        // If extra == 16 (BigInt): convert to String first!
        cmp_ri32(&mut c, R15, 16);
        let not_big = emit_jcc_rel32(&mut c, 0x85);
        mov_rr(&mut c, RDI, RBX);
        call_local(&mut c, big_rt.to_string);
        mov_rr(&mut c, RBX, RAX);
        mov_ri64(&mut c, R15, 17);
        patch_rel32_here(&mut c, not_big);
        // If extra == 17 (String): write [rbx+16], len=[rbx+8] directly via SYS_write!
        cmp_ri32(&mut c, R15, 17);
        let not_str = emit_jcc_rel32(&mut c, 0x85);
        mov_ri64(&mut c, RAX, 1); // SYS_write
        mov_ri64(&mut c, RDI, fd);
        c.extend_from_slice(&[0x48, 0x8D, 0x73, 16]); // lea rsi, [rbx+16]
        mov_rm(&mut c, RDX, RBX, 8);
        c.extend_from_slice(&[0x0F, 0x05]);
        let after_val = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, not_str);
        // Integer decimal print via BSS_ITOA_BUF!
        emit_write_integer_linux(&mut c, RBX, fd);
        patch_rel32_here(&mut c, after_val);
        if newline {
            emit_linux_newline(&mut c, fd);
        }
        xor_rr(&mut c, RAX, RAX);
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: ProcessExit -> SYS_exit_group(args[0])
    cmp_ri32(&mut c, R12, Intrinsic::ProcessExit as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0);
    mov_ri64(&mut c, RAX, 231);
    c.extend_from_slice(&[0x0F, 0x05]);
    patch_rel32_here(&mut c, skip);

    // Case: ArgsCount -> BSS_ARGC
    cmp_ri32(&mut c, R12, Intrinsic::ArgsCount as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, RAX, BSS_ARGC);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ArgsGet(idx) -> read C-string argv[idx], compute strlen, allocate Flisp String!
    cmp_ri32(&mut c, R12, Intrinsic::ArgsGet as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0); // idx
    mov_abs_load(&mut c, R9, BSS_ARGC);
    c.extend_from_slice(&[0x4D, 0x39, 0xC8]); // cmp r8, r9
    let in_bounds = emit_jcc_rel32(&mut c, 0x82);
    mov_ri64(&mut c, RDI, 1);
    mov_ri64(&mut c, RAX, 231); // SYS_exit_group for invalid index
    c.extend_from_slice(&[0x0F, 0x05]);
    patch_rel32_here(&mut c, in_bounds);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 3]); // shl r8, 3
    mov_abs_load(&mut c, R9, BSS_ARGV);
    add_rr(&mut c, R9, R8);
    mov_rm(&mut c, RDI, R9, 0); // rdi = char* cstr
    // Compute strlen in rsi
    xor_rr(&mut c, RSI, RSI);
    let strlen_loop = c.len();
    // cmp byte ptr [rdi + rsi], 0; je .strlen_done; inc rsi; jmp strlen_loop
    c.extend_from_slice(&[0x80, 0x3C, 0x37, 0x00]); // cmp byte [rdi+rsi], 0
    let strlen_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC6]); // inc rsi
    jmp_local(&mut c, strlen_loop);
    patch_rel32_here(&mut c, strlen_done);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StrEq(a, b) -> compare lengths then `repe cmpsb`
    cmp_ri32(&mut c, R12, Intrinsic::StrEq as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, R9, R14, 8);
    mov_rm(&mut c, RCX, R8, 8); // lenA
    mov_rm(&mut c, R10, R9, 8); // lenB
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0x4C, 0x39, 0xD1]); // cmp rcx, r10
    let ne_len = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x49, 0x8D, 0x70, 16]); // lea rsi, [r8+16]
    c.extend_from_slice(&[0x49, 0x8D, 0x79, 16]); // lea rdi, [r9+16]
    c.extend_from_slice(&[0x48, 0x85, 0xC9]); // test rcx, rcx (if len==0 -> equal!)
    let eq_zero = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA6]); // cld; repe cmpsb
    let ne_bytes = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, eq_zero);
    mov_ri64(&mut c, RAX, 1);
    patch_rel32_here(&mut c, ne_len);
    patch_rel32_here(&mut c, ne_bytes);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Text and binary use the same reader and writer. Only reading text validates UTF-8.
    for (text, binary, handler) in [
        (Intrinsic::FileRead, Intrinsic::FileReadBytes, file_read_off),
        (Intrinsic::FileWrite, Intrinsic::FileWriteBytes, file_write_off),
    ] {
        cmp_ri32(&mut c, R12, text as i32);
        let text = emit_jcc_rel32(&mut c, 0x84);
        cmp_ri32(&mut c, R12, binary as i32);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        patch_rel32_here(&mut c, text);
        call_local(&mut c, handler);
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: CellNew -> 16-byte heap cell `[header | init]`
    cmp_ri32(&mut c, R12, Intrinsic::CellNew as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDI, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, CELL_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_rm(&mut c, RCX, R14, 0);
    mov_mr(&mut c, RAX, 8, RCX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: CellSet -> `[args[0] + 8] = args[1]`
    cmp_ri32(&mut c, R12, Intrinsic::CellSet as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0);
    mov_rm(&mut c, RSI, R14, 8);
    mov_mr(&mut c, RDI, 8, RSI);
    call_local(&mut c, rt_write_barrier - (base_vaddr as usize));
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // BufNew(len, init) and BufNewZeroed(len) share the zeroed heap allocation path.
    cmp_ri32(&mut c, R12, Intrinsic::BufNew as i32);
    let alloc = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, R12, Intrinsic::BufNewZeroed as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    let buf_ovf_skip = emit_jmp_rel32(&mut c);
    let buf_ovf_raise_off = c.len();
    mov_ri64(&mut c, RDI, buf_ovf_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, buf_ovf_skip);
    patch_rel32_here(&mut c, alloc);
    mov_rm(&mut c, RBX, R14, 0); // len
    mov_rr(&mut c, RDI, R15);
    c.extend_from_slice(&[0x48, 0x81, 0xE7]);
    c.extend_from_slice(&0xFFu32.to_le_bytes()); // stride
    mov_rr(&mut c, R8, RDI); // preserve stride for the fill
    emit_checked_var_size(&mut c, RBX, RDI, 16, buf_ovf_raise_off);
    // Reject near-u64::MAX byte counts that would overflow bump_alloc's header/page rounding (+31/+4111)
    mov_ri64(&mut c, RCX, (u64::MAX - 4143) as i64);
    cmp_rr(&mut c, RAX, RCX);
    jcc_local(&mut c, 0x87, buf_ovf_raise_off);
    mov_rr(&mut c, RDI, RAX);
    call_local(&mut c, bump_alloc_off);
    mov_mr(&mut c, RAX, 8, RBX); // len
    mov_ri64(&mut c, RCX, PTR_FREE_BUF_HEADER as i64);
    c.extend_from_slice(&[0x41, 0xF7, 0xC7, 0x00, 0x09, 0x00, 0x00]); // test r15d, 0x900 (is_ref | is_standalone_ref)
    let buf_ptr_free = emit_jcc_rel32(&mut c, 0x84); // jz (scalar buffer)
    mov_ri64(&mut c, RCX, REF_BUF_HEADER as i64);
    patch_rel32_here(&mut c, buf_ptr_free);
    mov_mr(&mut c, RAX, 0, RCX);
    cmp_ri32(&mut c, R12, Intrinsic::BufNewZeroed as i32);
    let zeroed = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, R9, RAX); // preserve buffer pointer
    c.extend_from_slice(&[0x48, 0x8D, 0x78, 16]); // lea rdi, [rax + 16]
    mov_rm(&mut c, RAX, R14, 8); // init
    mov_rr(&mut c, RCX, RBX); // len
    c.push(0xFC); // cld
    let mut filled = [0; 3];
    for (i, (stride, store)) in [(1, &[0xF3, 0xAA][..]), (2, &[0xF3, 0x66, 0xAB]), (4, &[0xF3, 0xAB])].into_iter().enumerate() {
        cmp_ri32(&mut c, R8, stride);
        let next = emit_jcc_rel32(&mut c, 0x85);
        c.extend_from_slice(store);
        filled[i] = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, next);
    }
    c.extend_from_slice(&[0xF3, 0x48, 0xAB]); // rep stosq
    for jump in filled {
        patch_rel32_here(&mut c, jump);
    }
    mov_rr(&mut c, RAX, R9);
    patch_rel32_here(&mut c, zeroed);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: BufAsSlice / BufAsReadSlice -> 32-byte descriptor `[SLICE_HEADER | len | owner+16 | owner]`
    for op_val in [
        Intrinsic::BufAsSlice as u32,
        Intrinsic::BufAsReadSlice as u32,
    ] {
        cmp_ri32(&mut c, R12, op_val as i32);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        mov_rm(&mut c, RBX, R14, 0); // owner
        mov_ri64(&mut c, RDI, 32);
        call_local(&mut c, bump_alloc_off);
        mov_ri64(&mut c, RCX, SLICE_HEADER as i64);
        mov_mr(&mut c, RAX, 0, RCX);
        mov_rm(&mut c, RCX, RBX, 8); // len
        mov_mr(&mut c, RAX, 8, RCX);
        c.extend_from_slice(&[0x48, 0x8D, 0x4B, 16]); // lea rcx, [rbx + 16]
        mov_mr(&mut c, RAX, 16, RCX);
        mov_mr(&mut c, RAX, 24, RBX); // retain owner across GC
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // SliceSub receives range-checked start/end from the shared x86 lowering.
    cmp_ri32(&mut c, R12, Intrinsic::SliceSub as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0);
    mov_rm(&mut c, R8, R14, 8); // start
    mov_rm(&mut c, R9, R14, 16); // end
    sub_rr(&mut c, R9, R8);
    c.extend_from_slice(&[0x4D, 0x0F, 0xAF, 0xC7]); // imul r8, r15 (stride)
    mov_ri64(&mut c, RDI, 32);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, SLICE_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, R9);
    mov_rm(&mut c, RCX, RBX, 16);
    add_rr(&mut c, RCX, R8);
    mov_mr(&mut c, RAX, 16, RCX);
    mov_rm(&mut c, RCX, RBX, 24);
    mov_mr(&mut c, RAX, 24, RCX); // preserve owner across GC
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Frozen buffers own a copy, so subsequent mutation of the input cannot affect them.
    cmp_ri32(&mut c, R12, Intrinsic::BufFreeze as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x41, 0x81, 0xe7, 0xff, 0, 0, 0]); // and r15d, 0xff (stride)
    mov_rm(&mut c, RBX, R14, 0); // owner
    mov_rm(&mut c, R8, RBX, 8); // len
    mov_rr(&mut c, RCX, R8);
    c.extend_from_slice(&[0x49, 0x0F, 0xAF, 0xCF]); // imul rcx, r15 (stride)
    mov_rr(&mut c, RDI, RCX);
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 24]); // descriptor + bytes
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RDX, PTR_FREE_FROZEN_HEADER as i64);
    mov_rm(&mut c, R10, RBX, 0);
    cmp_ri32(&mut c, R10, REF_BUF_HEADER as i32);
    let bf_is_pf = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDX, REF_FROZEN_HEADER as i64);
    patch_rel32_here(&mut c, bf_is_pf);
    mov_mr(&mut c, RAX, 0, RDX);
    mov_mr(&mut c, RAX, 8, R8);
    c.extend_from_slice(&[0x48, 0x8D, 0x78, 24]); // lea rdi, [rax + 24]
    mov_mr(&mut c, RAX, 16, RDI);
    c.extend_from_slice(&[0x48, 0x8D, 0x73, 16]); // lea rsi, [rbx + 16]
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // FrozenAsReadSlice: allocate 32B slice descriptor `[SLICE_HEADER | len | data_ptr | fb]` so SliceSub retains fb!
    cmp_ri32(&mut c, R12, Intrinsic::FrozenAsReadSlice as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0); // fb
    mov_ri64(&mut c, RDI, 32);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, SLICE_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_rm(&mut c, RCX, RBX, 8); // len
    mov_mr(&mut c, RAX, 8, RCX);
    mov_rm(&mut c, RCX, RBX, 16); // data_ptr
    mov_mr(&mut c, RAX, 16, RCX);
    mov_mr(&mut c, RAX, 24, RBX); // owner = fb!
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);
    // Case: ClockMonotonicNs -> SYS_clock_gettime(1, scratch) -> sec*1e9 + nsec
    cmp_ri32(&mut c, R12, Intrinsic::ClockMonotonicNs as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RAX, 228); // SYS_clock_gettime
    mov_ri64(&mut c, RDI, 1); // CLOCK_MONOTONIC
    mov_abs_lea(&mut c, RSI, BSS_RUNTIME_SCRATCH);
    c.extend_from_slice(&[0x0F, 0x05]);
    mov_abs_load(&mut c, RAX, BSS_RUNTIME_SCRATCH);
    mov_ri64(&mut c, RCX, 1_000_000_000);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
    mov_abs_load(&mut c, RCX, BSS_RUNTIME_SCRATCH + 8);
    add_rr(&mut c, RAX, RCX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StrConcat(a, b) -> allocate new String `[7 | lenA+lenB | bytesA | bytesB | 0]`
    cmp_ri32(&mut c, R12, Intrinsic::StrConcat as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0); // a
    mov_rm(&mut c, R9, R14, 8); // b
    mov_rm(&mut c, R10, R8, 8); // lenA
    mov_rm(&mut c, R11, R9, 8); // lenB
    mov_rr(&mut c, RDI, R10);
    add_rr(&mut c, RDI, R11);
    mov_rr(&mut c, RBX, RDI); // total_len
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 24]);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, RBX);
    mov_rr(&mut c, RBX, RAX); // save result
    // Copy A
    mov_rm(&mut c, R8, R14, 0);
    c.extend_from_slice(&[0x48, 0x8D, 0x7B, 16]); // lea rdi, [rbx+16]
    c.extend_from_slice(&[0x49, 0x8D, 0x70, 16]); // lea rsi, [r8+16]
    mov_rm(&mut c, RCX, R8, 8);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    // Copy B
    mov_rm(&mut c, R9, R14, 8);
    c.extend_from_slice(&[0x49, 0x8D, 0x71, 16]); // lea rsi, [r9+16]
    mov_rm(&mut c, RCX, R9, 8);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // NUL
    mov_rr(&mut c, RAX, RBX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: Identical(a, b) -> a == b
    cmp_ri32(&mut c, R12, Intrinsic::Identical as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, R9, R14, 8);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0x4D, 0x39, 0xC8, 0x0F, 0x94, 0xC0]); // cmp r8, r9; sete al
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: IdentityHash(obj) -> stable header-cached 30-bit seed (preserved across GC evacuation!)
    cmp_ri32(&mut c, R12, Intrinsic::IdentityHash as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RAX, R14, 0);
    test_rr(&mut c, RAX, RAX);
    let idh_direct1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xA8, 0x0F]);
    let idh_direct2 = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, R8, BSS_HEAP_BASE);
    mov_rr(&mut c, R9, RAX);
    sub_rr(&mut c, R9, R8);
    cmp_ri32(&mut c, R9, 16);
    let idh_direct3 = emit_jcc_rel32(&mut c, 0x82);
    mov_abs_load(&mut c, R10, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, R9, R10);
    let idh_direct4 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, R8, RAX, -8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE8, 32]);
    cmp_ri32(&mut c, R8, GC_MAGIC_HI as i32);
    let idh_direct5 = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, RAX, -16);
    mov_rr(&mut c, R9, R8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 32]);
    c.extend_from_slice(&[0x49, 0x81, 0xE1]);
    c.extend_from_slice(&0x1FFF_FFFFu32.to_le_bytes()); // and r9, 0x1fffffff (bits 32..=60; bit 61 = remembered)
    test_rr(&mut c, R9, R9);
    let idh_have_seed = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, R9, BSS_ID_HASH_NEXT);
    add_ri32(&mut c, R9, 1);
    c.extend_from_slice(&[0x49, 0x81, 0xE1]);
    c.extend_from_slice(&0x1FFF_FFFFu32.to_le_bytes());
    test_rr(&mut c, R9, R9);
    let idh_nonzero = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, R9, 1);
    patch_rel32_here(&mut c, idh_nonzero);
    mov_abs_store(&mut c, BSS_ID_HASH_NEXT, R9);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 32]);
    c.extend_from_slice(&[0x4D, 0x09, 0xD0]); // or r8, r10
    mov_mr(&mut c, RAX, -16, R8);
    patch_rel32_here(&mut c, idh_have_seed);
    mov_rr(&mut c, RAX, R9);
    patch_rel32_here(&mut c, idh_direct1);
    patch_rel32_here(&mut c, idh_direct2);
    patch_rel32_here(&mut c, idh_direct3);
    patch_rel32_here(&mut c, idh_direct4);
    patch_rel32_here(&mut c, idh_direct5);
    mov_rr(&mut c, RCX, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 30]);
    xor_rr(&mut c, RAX, RCX);
    mov_ri64(&mut c, RCX, 0xbf58476d1ce4e5b9u64 as i64);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]);
    mov_rr(&mut c, RCX, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 27]);
    xor_rr(&mut c, RAX, RCX);
    mov_ri64(&mut c, RCX, 0x94d049bb133111ebu64 as i64);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StrFromBytes(buf: Buffer/FrozenBuffer/Slice/ReadSlice U8) -> String
    // Lossy WHATWG maximal-subpart U+FFFD UTF-8 decoding (matches hosted Utf8Chunks, non-raising).
    cmp_ri32(&mut c, R12, Intrinsic::StrFromBytes as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, RDX, R8, 8); // len
    c.extend_from_slice(&[0x49, 0x8D, 0x70, 16]); // lea rsi, [r8 + 16] (default inline Buffer)
    cmp_ri32(&mut c, R15, 27); // FrozenBuffer=27, Slice=28, ReadSlice=29 store indirect data_ptr at +16
    let sfb_inline1 = emit_jcc_rel32(&mut c, 0x82);
    cmp_ri32(&mut c, R15, 29);
    let sfb_inline2 = emit_jcc_rel32(&mut c, 0x87);
    mov_rm(&mut c, RSI, R8, 16);
    patch_rel32_here(&mut c, sfb_inline1);
    patch_rel32_here(&mut c, sfb_inline2);
    add_rr(&mut c, RDX, RSI); // rdx = src_end
    xor_rr(&mut c, RDI, RDI); // measure-only pass
    call_local(&mut c, utf8_lossy_off); // rax = out_len, rdx = any_bad
    mov_rr(&mut c, RBX, RAX); // save out_len
    test_rr(&mut c, RDX, RDX);
    let sfb_lossy = emit_jcc_rel32(&mut c, 0x85);
    // Fast path: 100% valid UTF-8
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, RSI, R8, 8);
    c.extend_from_slice(&[0x49, 0x8D, 0x78, 16]); // lea rdi, [r8 + 16]
    cmp_ri32(&mut c, R15, 27);
    let sfb_f1 = emit_jcc_rel32(&mut c, 0x82);
    cmp_ri32(&mut c, R15, 29);
    let sfb_f2 = emit_jcc_rel32(&mut c, 0x87);
    mov_rm(&mut c, RDI, R8, 16);
    patch_rel32_here(&mut c, sfb_f1);
    patch_rel32_here(&mut c, sfb_f2);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    emit_ret_jmp(&mut c, &mut done_jumps);
    // Slow path: allocate out_len and decode with WHATWG U+FFFD maximal subparts
    patch_rel32_here(&mut c, sfb_lossy);
    lea_rm(&mut c, RDI, RBX, 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R12, RAX); // str_obj
    mov_ri64(&mut c, RAX, STRING_HEADER as i64);
    mov_mr(&mut c, R12, 0, RAX);
    mov_mr(&mut c, R12, 8, RBX);
    mov_rm(&mut c, R8, R14, 0); // reload source after potential GC
    mov_rm(&mut c, RDX, R8, 8);
    c.extend_from_slice(&[0x49, 0x8D, 0x70, 16]); // lea rsi, [r8 + 16]
    cmp_ri32(&mut c, R15, 27);
    let sfb_s1 = emit_jcc_rel32(&mut c, 0x82);
    cmp_ri32(&mut c, R15, 29);
    let sfb_s2 = emit_jcc_rel32(&mut c, 0x87);
    mov_rm(&mut c, RSI, R8, 16);
    patch_rel32_here(&mut c, sfb_s1);
    patch_rel32_here(&mut c, sfb_s2);
    add_rr(&mut c, RDX, RSI);
    lea_rm(&mut c, RDI, R12, 16);
    call_local(&mut c, utf8_lossy_off);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // mov byte [rdi], 0
    mov_rr(&mut c, RAX, R12);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FlushStdout -> no-op returning 0 (unbuffered raw SYS_write)
    cmp_ri32(&mut c, R12, Intrinsic::FlushStdout as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: GcCollect -> invoke full Major Immix mark-region collector!
    cmp_ri32(&mut c, R12, Intrinsic::GcCollect as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDI, 1); // force_major = 1
    call_local(&mut c, gc_collect_off);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: GcLiveBytes -> BSS_HEAP_ALLOCATED
    cmp_ri32(&mut c, R12, Intrinsic::GcLiveBytes as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, RAX, BSS_HEAP_ALLOCATED);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FileExists / IsDir / IsFile via SYS_newfstatat (262)
    for (op_val, mode) in [
        (Intrinsic::FileExists as u32, 0),
        (Intrinsic::IsDir as u32, 1),
        (Intrinsic::IsFile as u32, 2),
    ] {
        cmp_ri32(&mut c, R12, op_val as i32);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        add_ri32(&mut c, RSP, -160); // 144B struct stat (16B aligned)
        mov_rm(&mut c, R8, R14, 0);
        mov_ri64(&mut c, RDI, -100); // AT_FDCWD
        lea_rm(&mut c, RSI, R8, 16);
        mov_rr(&mut c, RDX, RSP);
        xor_rr(&mut c, R10, R10);
        emit_syscall(&mut c, 262); // SYS_newfstatat
        test_rr(&mut c, RAX, RAX);
        let stat_fail = emit_jcc_rel32(&mut c, 0x88); // js
        match mode {
            0 => {
                mov_ri64(&mut c, RAX, 1);
            }
            1 => {
                mov_rm(&mut c, RAX, RSP, 24); // st_mode (u32 in low 32 bits)
                and_ri32(&mut c, RAX, 0o170000);
                cmp_ri32(&mut c, RAX, 0o040000); // S_IFDIR
                xor_rr(&mut c, RAX, RAX);
                c.extend_from_slice(&[0x0F, 0x94, 0xC0]); // sete al
            }
            _ => {
                mov_rm(&mut c, RAX, RSP, 24);
                and_ri32(&mut c, RAX, 0o170000);
                cmp_ri32(&mut c, RAX, 0o100000); // S_IFREG
                xor_rr(&mut c, RAX, RAX);
                c.extend_from_slice(&[0x0F, 0x94, 0xC0]); // sete al
            }
        }
        let stat_ok = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, stat_fail);
        xor_rr(&mut c, RAX, RAX);
        patch_rel32_here(&mut c, stat_ok);
        add_ri32(&mut c, RSP, 160);
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: FileDelete -> rm_dir_at(AT_FDCWD, path) (files and directories recursively!)
    cmp_ri32(&mut c, R12, Intrinsic::FileDelete as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_ri64(&mut c, RDI, -100);
    lea_rm(&mut c, RSI, R8, 16);
    call_local(&mut c, rm_dir_at_off);
    test_rr(&mut c, RAX, RAX);
    let del_ok = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_ri64(&mut c, RDI, delete_err);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, del_ok);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: DirCreate -> SYS_mkdirat(258, AT_FDCWD, path, 0o755)
    cmp_ri32(&mut c, R12, Intrinsic::DirCreate as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_ri64(&mut c, RDI, -100);
    lea_rm(&mut c, RSI, R8, 16);
    mov_ri64(&mut c, RDX, 0o755);
    emit_syscall(&mut c, 258); // SYS_mkdirat
    test_rr(&mut c, RAX, RAX);
    let dir_ok = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_ri64(&mut c, RDI, dir_err);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, dir_ok);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: SleepMs(ms) -> SYS_nanosleep(35)
    cmp_ri32(&mut c, R12, Intrinsic::SleepMs as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RAX, R14, 0); // ms
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, RCX, 1000);
    c.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx -> rax=sec, rdx=rem_ms
    mov_ri64(&mut c, RCX, 1_000_000);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xD1]); // imul rdx, rcx -> tv_nsec
    mov_abs_lea(&mut c, RDI, BSS_RUNTIME_SCRATCH);
    mov_mr(&mut c, RDI, 0, RAX);
    mov_mr(&mut c, RDI, 8, RDX);
    xor_rr(&mut c, RSI, RSI);
    emit_interruptible_syscall(&mut c, 35); // SYS_nanosleep
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: AnyTypeName(any_box) -> String
    cmp_ri32(&mut c, R12, Intrinsic::AnyTypeName as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    let tbl = native_type_name_table();
    let over_tbl = emit_jmp_rel32(&mut c);
    let tbl_off = c.len();
    c.extend_from_slice(&tbl);
    patch_rel32_here(&mut c, over_tbl);
    // Load tag from AnyBox [+8]; map 1..=39 -> idx, exact fn bit 61 -> 24 ("Fn"),
    // exact non-fn bit 63 -> bits 55..=60 family (0..=39), else 0 ("Named").
    mov_rm(&mut c, R8, R14, 0);
    mov_ri64(&mut c, RCX, 1); // null -> Unit (1)
    test_rr(&mut c, R8, R8);
    let atn_have = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, R8, 8);
    mov_rr(&mut c, RCX, RAX);
    cmp_ri32(&mut c, RAX, 1);
    let atn_nonbuiltin1 = emit_jcc_rel32(&mut c, 0x82); // jb
    cmp_ri32(&mut c, RAX, 39);
    let atn_have2 = emit_jcc_rel32(&mut c, 0x86); // jbe
    patch_rel32_here(&mut c, atn_nonbuiltin1);
    xor_rr(&mut c, RCX, RCX); // default 0 ("Named")
    test_rr(&mut c, RAX, RAX); // exact tags have bit 63 (sign bit) set
    let atn_have_named = emit_jcc_rel32(&mut c, 0x89); // jns -> plain Named tag
    mov_rr(&mut c, RDX, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xEA, 61]); // shr rdx, 61
    c.extend_from_slice(&[0x48, 0x83, 0xE2, 1]); // and rdx, 1
    test_rr(&mut c, RDX, RDX);
    let atn_nonfn = emit_jcc_rel32(&mut c, 0x84); // jz
    mov_ri64(&mut c, RCX, 24); // 24 ("Fn")
    let atn_have_fn = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, atn_nonfn);
    // Extract 6-bit family at bits 55..=60; clamp >39 to 0 ("Named")
    mov_rr(&mut c, RCX, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 55]); // shr rcx, 55
    c.extend_from_slice(&[0x48, 0x83, 0xE1, 0x3F]); // and rcx, 0x3f
    cmp_ri32(&mut c, RCX, 39);
    let atn_have3 = emit_jcc_rel32(&mut c, 0x86); // jbe
    xor_rr(&mut c, RCX, RCX);
    patch_rel32_here(&mut c, atn_have);
    patch_rel32_here(&mut c, atn_have2);
    patch_rel32_here(&mut c, atn_have_named);
    patch_rel32_here(&mut c, atn_have_fn);
    patch_rel32_here(&mut c, atn_have3);
    // lea rdi, [rip + (tbl_off - next_rip)]
    c.extend_from_slice(&[0x48, 0x8D, 0x3D]);
    let disp_pos = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    let disp = (tbl_off as i64 - (disp_pos + 4) as i64) as i32;
    c[disp_pos..disp_pos + 4].copy_from_slice(&disp.to_le_bytes());
    let atn_walk = c.len();
    movzx_byte(&mut c, RSI, RDI, 0);
    test_rr(&mut c, RCX, RCX);
    let atn_found = emit_jcc_rel32(&mut c, 0x84);
    add_rr(&mut c, RDI, RSI);
    add_ri32(&mut c, RDI, 1);
    add_ri32(&mut c, RCX, -1);
    jmp_local(&mut c, atn_walk);
    patch_rel32_here(&mut c, atn_found);
    add_ri32(&mut c, RDI, 1);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: EnvHas(key) / EnvGet(key) -> check BSS_ENV_LIST overlay first, then scan BSS_ENVP
    for is_get in [false, true] {
        let op = if is_get { Intrinsic::EnvGet as i32 } else { Intrinsic::EnvHas as i32 };
        cmp_ri32(&mut c, R12, op);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        mov_rm(&mut c, RBX, R14, 0); // key String
        mov_rm(&mut c, R9, RBX, 8); // key_len

        // 1. Scan GC-immune in-process env overlay list: [next | klen | vlen | key_bytes | val_bytes]
        mov_abs_load(&mut c, R8, BSS_ENV_LIST);
        let ov_loop = c.len();
        test_rr(&mut c, R8, R8);
        let ov_done = emit_jcc_rel32(&mut c, 0x84);
        mov_rm(&mut c, RAX, R8, 8); // node.klen
        cmp_rr(&mut c, RAX, R9);
        let ov_next1 = emit_jcc_rel32(&mut c, 0x85);
        lea_rm(&mut c, RSI, RBX, 16);
        lea_rm(&mut c, RDI, R8, 24);
        mov_rr(&mut c, RCX, R9);
        test_rr(&mut c, RCX, RCX);
        let ov_zero = emit_jcc_rel32(&mut c, 0x84);
        c.extend_from_slice(&[0xFC, 0xF3, 0xA6]); // repe cmpsb
        let ov_next2 = emit_jcc_rel32(&mut c, 0x85);
        patch_rel32_here(&mut c, ov_zero);
        if is_get {
            lea_rm(&mut c, RDI, R8, 24);
            add_rr(&mut c, RDI, R9);
            mov_rm(&mut c, RSI, R8, 16);
            call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
        } else {
            mov_ri64(&mut c, RAX, 1);
        }
        let ov_hit_done = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, ov_next1);
        patch_rel32_here(&mut c, ov_next2);
        mov_rm(&mut c, R8, R8, 0);
        jmp_local(&mut c, ov_loop);
        patch_rel32_here(&mut c, ov_done);

        // 2. Fall back to process envp
        mov_abs_load(&mut c, R8, BSS_ENVP);
        let env_loop = c.len();
        mov_rm(&mut c, R10, R8, 0); // entry = *envp
        test_rr(&mut c, R10, R10);
        let env_missing = emit_jcc_rel32(&mut c, 0x84);
        // Compare key_len bytes: [rbx+16..] vs [r10..]
        lea_rm(&mut c, RSI, RBX, 16);
        mov_rr(&mut c, RDI, R10);
        mov_rr(&mut c, RCX, R9);
        test_rr(&mut c, RCX, RCX);
        let env_zero_key = emit_jcc_rel32(&mut c, 0x84);
        c.extend_from_slice(&[0xFC, 0xF3, 0xA6]); // repe cmpsb
        let env_no_match = emit_jcc_rel32(&mut c, 0x85);
        patch_rel32_here(&mut c, env_zero_key);
        // Next byte must be '=' (0x3D)
        movzx_byte(&mut c, RAX, RDI, 0);
        cmp_ri32(&mut c, RAX, b'=' as i32);
        let env_found = emit_jcc_rel32(&mut c, 0x84);
        patch_rel32_here(&mut c, env_no_match);
        add_ri32(&mut c, R8, 8);
        jmp_local(&mut c, env_loop);

        patch_rel32_here(&mut c, env_found);
        if is_get {
            add_ri32(&mut c, RDI, 1); // value C-string ptr
            xor_rr(&mut c, RSI, RSI);
            let vlen_loop = c.len();
            c.extend_from_slice(&[0x80, 0x3C, 0x37, 0x00]); // cmp byte [rdi+rsi], 0
            let vlen_done = emit_jcc_rel32(&mut c, 0x84);
            add_ri32(&mut c, RSI, 1);
            jmp_local(&mut c, vlen_loop);
            patch_rel32_here(&mut c, vlen_done);
            call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
        } else {
            mov_ri64(&mut c, RAX, 1);
        }
        let env_done = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, env_missing);
        if is_get {
            mov_ri64(&mut c, RDI, 24);
            call_local(&mut c, bump_alloc_off);
            mov_ri64(&mut c, RCX, STRING_HEADER as i64);
            mov_mr(&mut c, RAX, 0, RCX);
        } else {
            xor_rr(&mut c, RAX, RAX);
        }
        patch_rel32_here(&mut c, env_done);
        patch_rel32_here(&mut c, ov_hit_done);
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: ClockWallNs -> SYS_clock_gettime(CLOCK_REALTIME=0, &timespec)
    cmp_ri32(&mut c, R12, Intrinsic::ClockWallNs as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDI, 0); // CLOCK_REALTIME
    mov_abs_lea(&mut c, RSI, BSS_RUNTIME_SCRATCH);
    emit_syscall(&mut c, 228); // SYS_clock_gettime
    mov_abs_lea(&mut c, R8, BSS_RUNTIME_SCRATCH);
    mov_rm(&mut c, RAX, R8, 0); // tv_sec
    mov_ri64(&mut c, RCX, 1_000_000_000);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
    mov_rm(&mut c, RDX, R8, 8); // tv_nsec
    add_rr(&mut c, RAX, RDX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: EntropyU64 -> SYS_getrandom(318, BSS_RUNTIME_SCRATCH, 8, 0)
    cmp_ri32(&mut c, R12, Intrinsic::EntropyU64 as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_lea(&mut c, RDI, BSS_RUNTIME_SCRATCH);
    mov_ri64(&mut c, RSI, 8);
    xor_rr(&mut c, RDX, RDX);
    emit_syscall(&mut c, 318); // SYS_getrandom
    mov_abs_load(&mut c, RAX, BSS_RUNTIME_SCRATCH);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: Arbitrary-precision BigInt intrinsics
    for (op_val, target, arity, extra_rdx) in [
        (Intrinsic::BigFromI64 as i32, big_rt.from_i64, 1, None),
        (Intrinsic::BigToI64 as i32, big_rt.to_i64, 1, None),
        (Intrinsic::BigToString as i32, big_rt.to_string, 1, None),
        (Intrinsic::BigHash as i32, big_rt.hash, 1, None),
        (Intrinsic::BigNeg as i32, big_rt.neg, 1, None),
        (Intrinsic::BigAdd as i32, big_rt.add, 2, None),
        (Intrinsic::BigSub as i32, big_rt.sub, 2, None),
        (Intrinsic::BigMul as i32, big_rt.mul, 2, None),
        (Intrinsic::BigDiv as i32, big_rt.div_rem, 2, Some(0i64)),
        (Intrinsic::BigRem as i32, big_rt.div_rem, 2, Some(1i64)),
        (Intrinsic::BigPow as i32, big_rt.pow, 2, None),
    ] {
        cmp_ri32(&mut c, R12, op_val);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        mov_rm(&mut c, RDI, R14, 0);
        if arity == 2 {
            mov_rm(&mut c, RSI, R14, 8);
        }
        if let Some(d) = extra_rdx {
            mov_ri64(&mut c, RDX, d);
        }
        call_local(&mut c, target);
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: BigInt comparisons (Eq/Ne/Lt/Le/Gt/Ge/StructuralEq when extra == 16)
    for (op_val, setcc) in [
        (Intrinsic::Eq as i32, 0x94u8),          // sete
        (Intrinsic::StructuralEq as i32, 0x94u8), // sete
        (Intrinsic::Ne as i32, 0x95u8),          // setne
        (Intrinsic::Lt as i32, 0x9Cu8),          // setl
        (Intrinsic::Le as i32, 0x9Eu8),          // setle
        (Intrinsic::Gt as i32, 0x9Fu8),          // setg
        (Intrinsic::Ge as i32, 0x9Du8),          // setge
    ] {
        cmp_ri32(&mut c, R12, op_val);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        mov_rm(&mut c, RDI, R14, 0);
        mov_rm(&mut c, RSI, R14, 8);
        call_local(&mut c, big_rt.cmp);
        test_rr(&mut c, RAX, RAX);
        c.extend_from_slice(&[0x0F, setcc, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]); // setcc al; movzx rax, al
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: PublishArtifact(path, bytes, exec) -> write + optional chmod 0755
    cmp_ri32(&mut c, R12, Intrinsic::PublishArtifact as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    call_local(&mut c, file_write_off);
    cmp_ri32(&mut c, R13, 3);
    let pub_no_chmod = emit_jcc_rel32(&mut c, 0x8C); // jl
    mov_rm(&mut c, RAX, R14, 16);
    test_rr(&mut c, RAX, RAX);
    let pub_no_chmod2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, R8, 16);
    mov_ri64(&mut c, RSI, 0o755);
    emit_syscall(&mut c, 90); // SYS_chmod
    patch_rel32_here(&mut c, pub_no_chmod);
    patch_rel32_here(&mut c, pub_no_chmod2);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: Cwd -> SYS_getcwd(79)
    cmp_ri32(&mut c, R12, Intrinsic::Cwd as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -4096);
    mov_rr(&mut c, RDI, RSP);
    mov_ri64(&mut c, RSI, 4096);
    mov_ri64(&mut c, RAX, 79); // SYS_getcwd
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let cwd_ok = emit_jcc_rel32(&mut c, 0x8F); // jg
    add_ri32(&mut c, RSP, 4096);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, cwd_ok);
    add_ri32(&mut c, RAX, -1); // exclude NUL
    mov_rr(&mut c, RDI, RSP);
    mov_rr(&mut c, RSI, RAX);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    add_ri32(&mut c, RSP, 4096);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ExecutablePath -> SYS_readlink(89)("/proc/self/exe", buf, 4096)
    cmp_ri32(&mut c, R12, Intrinsic::ExecutablePath as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -4112); // 16B "/proc/self/exe\0" + 4096B buf
    mov_ri64(&mut c, RAX, u64::from_le_bytes(*b"/proc/se") as i64);
    mov_mr(&mut c, RSP, 0, RAX);
    mov_ri64(&mut c, RAX, u64::from_le_bytes(*b"lf/exe\0\0") as i64);
    mov_mr(&mut c, RSP, 8, RAX);
    mov_rr(&mut c, RDI, RSP);
    lea_rm(&mut c, RSI, RSP, 16);
    mov_ri64(&mut c, RDX, 4096);
    emit_syscall(&mut c, 89); // SYS_readlink
    test_rr(&mut c, RAX, RAX);
    let ep_ok = emit_jcc_rel32(&mut c, 0x8F);
    xor_rr(&mut c, RAX, RAX);
    patch_rel32_here(&mut c, ep_ok);
    lea_rm(&mut c, RDI, RSP, 16);
    mov_rr(&mut c, RSI, RAX);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    add_ri32(&mut c, RSP, 4112);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ResolveRegularFile(root, rel) -> join + SYS_newfstatat(262) S_IFREG
    cmp_ri32(&mut c, R12, Intrinsic::ResolveRegularFile as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -4256); // 4096B joined + 160B stat
    mov_rm(&mut c, R8, R14, 0); // root
    mov_rm(&mut c, R9, R14, 8); // rel
    mov_rr(&mut c, RDI, RSP);
    mov_rm(&mut c, RCX, R8, 8);
    test_rr(&mut c, RCX, RCX);
    let rrf_no_root = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, R9, 8);
    test_rr(&mut c, RAX, RAX);
    let rrf_join = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x41, 16]);
    cmp_ri32(&mut c, RAX, b'/' as i32);
    let rrf_abs = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, rrf_join);
    // Bounds check: root.len < 4096 && rel.len < 4096 && root.len + rel.len + 2 <= 4096
    mov_rm(&mut c, RAX, R8, 8);
    cmp_ri32(&mut c, RAX, 4096);
    let rrf_ov1 = emit_jcc_rel32(&mut c, 0x83); // jae
    mov_rm(&mut c, RDX, R9, 8);
    cmp_ri32(&mut c, RDX, 4096);
    let rrf_ov2 = emit_jcc_rel32(&mut c, 0x83); // jae
    add_rr(&mut c, RAX, RDX);
    add_ri32(&mut c, RAX, 2);
    cmp_ri32(&mut c, RAX, 4096);
    let rrf_ov3 = emit_jcc_rel32(&mut c, 0x87); // ja
    lea_rm(&mut c, RSI, R8, 16);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0x0F, 0xB6, 0x47, 0xFF]);
    cmp_ri32(&mut c, RAX, b'/' as i32);
    let rrf_sep = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xC6, 0x07, b'/']);
    add_ri32(&mut c, RDI, 1);
    patch_rel32_here(&mut c, rrf_sep);
    patch_rel32_here(&mut c, rrf_no_root);
    patch_rel32_here(&mut c, rrf_abs);
    mov_rm(&mut c, RCX, R9, 8);
    cmp_ri32(&mut c, RCX, 4096);
    let rrf_ov4 = emit_jcc_rel32(&mut c, 0x83); // jae
    lea_rm(&mut c, RSI, R9, 16);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // NUL
    mov_rr(&mut c, RBX, RDI);
    sub_rr(&mut c, RBX, RSP); // rbx = joined len
    mov_ri64(&mut c, RDI, -100);
    mov_rr(&mut c, RSI, RSP);
    lea_rm(&mut c, RDX, RSP, 4096);
    xor_rr(&mut c, R10, R10);
    emit_syscall(&mut c, 262); // SYS_newfstatat
    test_rr(&mut c, RAX, RAX);
    let rrf_miss1 = emit_jcc_rel32(&mut c, 0x88); // js
    mov_rm(&mut c, RAX, RSP, 4096 + 24);
    and_ri32(&mut c, RAX, 0o170000);
    cmp_ri32(&mut c, RAX, 0o100000); // S_IFREG
    let rrf_miss2 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RDI, RSP);
    mov_rr(&mut c, RSI, RBX);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    let rrf_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, rrf_ov1);
    patch_rel32_here(&mut c, rrf_ov2);
    patch_rel32_here(&mut c, rrf_ov3);
    patch_rel32_here(&mut c, rrf_ov4);
    patch_rel32_here(&mut c, rrf_miss1);
    patch_rel32_here(&mut c, rrf_miss2);
    mov_rr(&mut c, RDI, RSP);
    xor_rr(&mut c, RSI, RSI);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    patch_rel32_here(&mut c, rrf_done);
    add_ri32(&mut c, RSP, 4256);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: EnvSet(key, val) -> prepend GC-immune overlay node [next | klen | vlen | key | val]
    cmp_ri32(&mut c, R12, Intrinsic::EnvSet as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0); // key String
    mov_rm(&mut c, R13, R14, 8); // val String
    mov_rm(&mut c, R8, RBX, 8); // klen
    mov_rm(&mut c, R9, R13, 8); // vlen
    lea_rm(&mut c, R15, R8, 31); // need = align8(24 + klen + vlen)
    add_rr(&mut c, R15, R9);
    c.extend_from_slice(&[0x49, 0x83, 0xE7, !7i8 as u8]); // and r15, -8
    mov_abs_load(&mut c, RAX, BSS_ENV_CUR);
    mov_rr(&mut c, R10, RAX);
    add_rr(&mut c, R10, R15);
    mov_abs_load(&mut c, R11, BSS_ENV_END);
    cmp_rr(&mut c, R10, R11);
    let env_have_room = emit_jcc_rel32(&mut c, 0x86); // jbe
    // mmap(NULL, max(65536, need), PROT_READ|PROT_WRITE=3, MAP_PRIVATE|MAP_ANON=0x22, -1, 0)
    mov_ri64(&mut c, RSI, 65536);
    cmp_rr(&mut c, R15, RSI);
    let env_use_64k = emit_jcc_rel32(&mut c, 0x86);
    mov_rr(&mut c, RSI, R15);
    patch_rel32_here(&mut c, env_use_64k);
    c.push(0x56); // push rsi
    xor_rr(&mut c, RDI, RDI);
    mov_ri64(&mut c, RDX, 3);
    mov_ri64(&mut c, R10, 0x22);
    mov_ri64(&mut c, R8, -1);
    xor_rr(&mut c, R9, R9);
    emit_syscall(&mut c, 9); // SYS_mmap
    c.push(0x5E); // pop rsi
    mov_rr(&mut c, R11, RAX);
    add_rr(&mut c, R11, RSI);
    mov_abs_store(&mut c, BSS_ENV_END, R11);
    mov_rr(&mut c, R10, RAX);
    add_rr(&mut c, R10, R15);
    patch_rel32_here(&mut c, env_have_room);
    mov_abs_store(&mut c, BSS_ENV_CUR, R10);
    // Populate node at RAX: [next | klen | vlen | key_bytes | val_bytes]
    mov_abs_load(&mut c, RDX, BSS_ENV_LIST);
    mov_mr(&mut c, RAX, 0, RDX);
    mov_rm(&mut c, R8, RBX, 8);
    mov_rm(&mut c, R9, R13, 8);
    mov_mr(&mut c, RAX, 8, R8);
    mov_mr(&mut c, RAX, 16, R9);
    lea_rm(&mut c, RDI, RAX, 24);
    lea_rm(&mut c, RSI, RBX, 16);
    mov_rr(&mut c, RCX, R8);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb (key)
    lea_rm(&mut c, RSI, R13, 16);
    mov_rr(&mut c, RCX, R9);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb (val)
    mov_abs_store(&mut c, BSS_ENV_LIST, RAX);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FileSize(path) -> SYS_newfstatat(262) st_size at +48
    cmp_ri32(&mut c, R12, Intrinsic::FileSize as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -160);
    mov_rm(&mut c, R8, R14, 0);
    mov_ri64(&mut c, RDI, -100); // AT_FDCWD
    lea_rm(&mut c, RSI, R8, 16);
    mov_rr(&mut c, RDX, RSP);
    xor_rr(&mut c, R10, R10);
    mov_ri64(&mut c, RAX, 262);
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let fs_ok = emit_jcc_rel32(&mut c, 0x89); // jns
    add_ri32(&mut c, RSP, 160);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, fs_ok);
    mov_rm(&mut c, RAX, RSP, 48); // st_size
    add_ri32(&mut c, RSP, 160);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FileAppend(path, content) -> SYS_openat(O_WRONLY|O_CREAT|O_APPEND=0x441) + write + close
    cmp_ri32(&mut c, R12, Intrinsic::FileAppend as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_ri64(&mut c, RDI, -100);
    lea_rm(&mut c, RSI, R8, 16);
    mov_ri64(&mut c, RDX, 0x441); // O_WRONLY|O_CREAT|O_APPEND
    mov_ri64(&mut c, R10, 0o644);
    mov_ri64(&mut c, RAX, 257); // SYS_openat
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let fa_ok = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, fa_ok);
    mov_rr(&mut c, RBX, RAX); // fd
    mov_rm(&mut c, R8, R14, 8); // content String
    lea_rm(&mut c, R13, R8, 16);
    mov_rm(&mut c, R15, R8, 8);
    let fa_loop = c.len();
    test_rr(&mut c, R15, R15);
    let fa_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RDI, RBX);
    mov_rr(&mut c, RSI, R13);
    mov_rr(&mut c, RDX, R15);
    mov_ri64(&mut c, RAX, 1); // SYS_write
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let fa_w_ok = emit_jcc_rel32(&mut c, 0x8F);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RAX, 3);
    c.extend_from_slice(&[0x0F, 0x05]);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, fa_w_ok);
    add_rr(&mut c, R13, RAX);
    sub_rr(&mut c, R15, RAX);
    jmp_local(&mut c, fa_loop);
    patch_rel32_here(&mut c, fa_done);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RAX, 3); // SYS_close
    c.extend_from_slice(&[0x0F, 0x05]);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ReadLine -> unbounded growing buffer reading 1 byte at a time until '\n' (strip '\r')
    cmp_ri32(&mut c, R12, Intrinsic::ReadLine as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -16);
    mov_ri64(&mut c, R15, 256); // cap
    lea_rm(&mut c, RDI, R15, 16);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R13, RAX); // buf (PTR_FREE_BUF_HEADER at +0, data at +16)
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, R13, 0, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R13, 8, RAX);
    xor_rr(&mut c, RBX, RBX); // len
    let rl_loop = c.len();
    xor_rr(&mut c, RDI, RDI); // fd 0
    mov_rr(&mut c, RSI, RSP); // 1-byte scratch
    mov_ri64(&mut c, RDX, 1);
    xor_rr(&mut c, RAX, RAX); // SYS_read
    c.extend_from_slice(&[0x0F, 0x05]);
    cmp_ri32(&mut c, RAX, 1);
    let rl_done1 = emit_jcc_rel32(&mut c, 0x85);
    movzx_byte(&mut c, RAX, RSP, 0);
    cmp_ri32(&mut c, RAX, 10);
    let rl_done2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, 13);
    let rl_skip_cr = emit_jcc_rel32(&mut c, 0x84);
    cmp_rr(&mut c, RBX, R15);
    let rl_has_cap = emit_jcc_rel32(&mut c, 0x82); // jb
    add_rr(&mut c, R15, R15); // cap *= 2
    lea_rm(&mut c, RDI, R15, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, R8, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, RAX, 0, R8);
    xor_rr(&mut c, R8, R8);
    mov_mr(&mut c, RAX, 8, R8);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, R13, 16);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb
    mov_rr(&mut c, R13, RAX);
    movzx_byte(&mut c, RAX, RSP, 0);
    patch_rel32_here(&mut c, rl_has_cap);
    c.extend_from_slice(&[0x41, 0x88, 0x44, 0x1D, 0x10]); // mov byte [r13 + rbx + 16], al
    c.extend_from_slice(&[0x48, 0xFF, 0xC3]); // inc rbx
    patch_rel32_here(&mut c, rl_skip_cr);
    jmp_local(&mut c, rl_loop);
    patch_rel32_here(&mut c, rl_done1);
    patch_rel32_here(&mut c, rl_done2);
    lea_rm(&mut c, RDI, R13, 16);
    mov_rr(&mut c, RSI, RBX);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    add_ri32(&mut c, RSP, 16);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StdinReadAll -> unbounded chunked SYS_read(0) until EOF -> String
    cmp_ri32(&mut c, R12, Intrinsic::StdinReadAll as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, R15, 4096); // cap
    lea_rm(&mut c, RDI, R15, 16);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R13, RAX); // buf (PTR_FREE_BUF_HEADER at +0, data at +16)
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, R13, 0, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R13, 8, RAX);
    xor_rr(&mut c, RBX, RBX); // len
    let sr_loop = c.len();
    cmp_rr(&mut c, RBX, R15);
    let sr_has_cap = emit_jcc_rel32(&mut c, 0x82); // jb
    add_rr(&mut c, R15, R15);
    lea_rm(&mut c, RDI, R15, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, R8, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, RAX, 0, R8);
    xor_rr(&mut c, R8, R8);
    mov_mr(&mut c, RAX, 8, R8);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, R13, 16);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb
    mov_rr(&mut c, R13, RAX);
    patch_rel32_here(&mut c, sr_has_cap);
    xor_rr(&mut c, RDI, RDI); // fd 0
    lea_rm(&mut c, RSI, R13, 16);
    add_rr(&mut c, RSI, RBX);
    mov_rr(&mut c, RDX, R15);
    sub_rr(&mut c, RDX, RBX);
    xor_rr(&mut c, RAX, RAX); // SYS_read
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let sr_done = emit_jcc_rel32(&mut c, 0x8E); // jle (0 = EOF, <0 = error)
    add_rr(&mut c, RBX, RAX);
    jmp_local(&mut c, sr_loop);
    patch_rel32_here(&mut c, sr_done);
    lea_rm(&mut c, RDI, R13, 16);
    mov_rr(&mut c, RSI, RBX);
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: DirList(path) -> openat + getdents64 -> dynamically grown Buffer String
    cmp_ri32(&mut c, R12, Intrinsic::DirList as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_ri64(&mut c, RDI, -100);
    lea_rm(&mut c, RSI, R8, 16);
    mov_ri64(&mut c, RDX, 0x10000); // O_RDONLY | O_DIRECTORY
    xor_rr(&mut c, R10, R10);
    mov_ri64(&mut c, RAX, 257); // SYS_openat
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let dl_ok = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, dl_ok);
    mov_rr(&mut c, RBX, RAX); // dir fd
    mov_ri64(&mut c, RDI, 16 + 128 * 8);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R13, RAX); // result Buffer String
    mov_ri64(&mut c, RAX, REF_BUF_HEADER as i64);
    mov_mr(&mut c, R13, 0, RAX);
    xor_rr(&mut c, R15, R15); // entry count
    add_ri32(&mut c, RSP, -8208); // 8192B getdents scratch + 16B cap slot
    mov_ri64(&mut c, RAX, 128);
    mov_mr(&mut c, RSP, 8192, RAX); // cap = 128
    let dl_read_loop = c.len();
    mov_rr(&mut c, RDI, RBX);
    mov_rr(&mut c, RSI, RSP);
    mov_ri64(&mut c, RDX, 8192);
    mov_ri64(&mut c, RAX, 217); // SYS_getdents64
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let dl_eof = emit_jcc_rel32(&mut c, 0x8E); // jle
    mov_rr(&mut c, R8, RAX); // nread
    xor_rr(&mut c, R9, R9); // pos
    let dl_ent_loop = c.len();
    cmp_rr(&mut c, R9, R8);
    let dl_ent_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8D, 0x3C, 0x0C]); // lea rdi, [rsp + r9]
    c.extend_from_slice(&[0x0F, 0xB7, 0x57, 16]); // movzx edx, word [rdi + 16] (d_reclen)
    add_ri32(&mut c, RDI, 19); // d_name
    movzx_byte(&mut c, RAX, RDI, 0);
    cmp_ri32(&mut c, RAX, 46);
    let dl_keep1 = emit_jcc_rel32(&mut c, 0x85);
    movzx_byte(&mut c, RAX, RDI, 1);
    test_rr(&mut c, RAX, RAX);
    let dl_skip_ent1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, 46);
    let dl_keep2 = emit_jcc_rel32(&mut c, 0x85);
    movzx_byte(&mut c, RAX, RDI, 2);
    test_rr(&mut c, RAX, RAX);
    let dl_skip_ent2 = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, dl_keep1);
    patch_rel32_here(&mut c, dl_keep2);
    // Dynamically double Buffer String if r15 == cap
    mov_rm(&mut c, RAX, RSP, 8192);
    cmp_rr(&mut c, R15, RAX);
    let dl_has_cap = emit_jcc_rel32(&mut c, 0x82); // jb
    c.extend_from_slice(&[0x52, 0x41, 0x50, 0x41, 0x51, 0x57]); // push rdx, r8, r9, rdi (even -> aligned!)
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 1]); // cap *= 2
    mov_mr(&mut c, RSP, 8192 + 32, RAX);
    mov_rr(&mut c, RDI, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]);
    add_ri32(&mut c, RDI, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, REF_BUF_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, R15);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, R13, 16);
    mov_rr(&mut c, RCX, R15);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]);
    mov_rr(&mut c, R13, RAX);
    c.extend_from_slice(&[0x5F, 0x41, 0x59, 0x41, 0x58, 0x5A]); // pop rdi, r9, r8, rdx
    patch_rel32_here(&mut c, dl_has_cap);
    xor_rr(&mut c, RSI, RSI);
    let dl_sl = c.len();
    c.extend_from_slice(&[0x80, 0x3C, 0x37, 0x00]); // cmp byte [rdi + rsi], 0
    let dl_sl_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC6]); // inc rsi
    jmp_local(&mut c, dl_sl);
    patch_rel32_here(&mut c, dl_sl_done);
    c.extend_from_slice(&[0x48, 0x83, 0xEC, 8, 0x52, 0x41, 0x50, 0x41, 0x51]); // sub rsp, 8 (16B align); push rdx, r8, r9
    call_local(&mut c, rt_alloc_string - (base_vaddr as usize));
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xFD, 16]); // mov [r13 + r15*8 + 16], rax
    c.extend_from_slice(&[0x49, 0xFF, 0xC7]); // inc r15
    mov_mr(&mut c, R13, 8, R15); // keep REF_BUF len live across subsequent GCs
    mov_rr(&mut c, RDI, R13);
    mov_rr(&mut c, RSI, RAX);
    call_local(&mut c, rt_write_barrier - (base_vaddr as usize));
    c.extend_from_slice(&[0x41, 0x59, 0x41, 0x58, 0x5A, 0x48, 0x83, 0xC4, 8]); // pop r9, r8, rdx; add rsp, 8
    patch_rel32_here(&mut c, dl_skip_ent1);
    patch_rel32_here(&mut c, dl_skip_ent2);
    add_rr(&mut c, R9, RDX);
    jmp_local(&mut c, dl_ent_loop);
    patch_rel32_here(&mut c, dl_ent_done);
    jmp_local(&mut c, dl_read_loop);
    patch_rel32_here(&mut c, dl_eof);
    add_ri32(&mut c, RSP, 8208);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RAX, 3); // SYS_close
    c.extend_from_slice(&[0x0F, 0x05]);
    mov_mr(&mut c, R13, 8, R15);
    mov_rr(&mut c, RAX, R13);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ProcRun(cmd) -> pipe2 + fork + merged envp (BSS_ENV_LIST overlays!) + execve + dynamic read + wait4
    cmp_ri32(&mut c, R12, Intrinsic::ProcRun as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -128);
    // [rsp+0..8]=pipefd[2], [rsp+8]=wait status, [rsp+16..48]=argv[4], [rsp+48..64]="/bin/sh\0-c\0", [rsp+64]=cap
    mov_rr(&mut c, RDI, RSP);
    xor_rr(&mut c, RSI, RSI);
    mov_ri64(&mut c, RAX, 293); // SYS_pipe2
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let pr_p_ok = emit_jcc_rel32(&mut c, 0x89);
    add_ri32(&mut c, RSP, 128);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, pr_p_ok);
    mov_ri64(&mut c, RAX, 57); // SYS_fork
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let pr_is_parent = emit_jcc_rel32(&mut c, 0x8F); // jg
    let pr_is_child = emit_jcc_rel32(&mut c, 0x84); // je
    // Fork failed: close both pipe FDs before raising.
    c.extend_from_slice(&[0x8B, 0x3C, 0x24]); // mov edi, [rsp]
    mov_ri64(&mut c, RAX, 3); // SYS_close
    c.extend_from_slice(&[0x0F, 0x05]);
    c.extend_from_slice(&[0x8B, 0x7C, 0x24, 4]); // mov edi, [rsp+4]
    mov_ri64(&mut c, RAX, 3); // SYS_close
    c.extend_from_slice(&[0x0F, 0x05]);
    add_ri32(&mut c, RSP, 128);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, pr_is_child);
    // Child: dup2(pipefd[1], 1); close(pipefd[0]); close(pipefd[1])
    c.extend_from_slice(&[0x8B, 0x7C, 0x24, 4]); // mov edi, [rsp+4]
    mov_ri64(&mut c, RSI, 1);
    mov_ri64(&mut c, RAX, 33); // SYS_dup2
    c.extend_from_slice(&[0x0F, 0x05]);
    c.extend_from_slice(&[0x8B, 0x3C, 0x24]); // mov edi, [rsp]
    mov_ri64(&mut c, RAX, 3);
    c.extend_from_slice(&[0x0F, 0x05]);
    c.extend_from_slice(&[0x8B, 0x7C, 0x24, 4]);
    mov_ri64(&mut c, RAX, 3);
    c.extend_from_slice(&[0x0F, 0x05]);
    // Build merged envp if BSS_ENV_LIST != 0 (preserving env-set! overlays in child processes!)
    mov_abs_load(&mut c, RDX, BSS_ENVP);
    mov_abs_load(&mut c, RBX, BSS_ENV_LIST);
    test_rr(&mut c, RBX, RBX);
    let pr_no_env_ov = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, R8, R8);
    mov_rr(&mut c, RCX, RDX);
    let pr_ce1 = c.len();
    mov_rm(&mut c, RAX, RCX, 0);
    test_rr(&mut c, RAX, RAX);
    let pr_ce1_done = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, R8, 1);
    add_ri32(&mut c, RCX, 8);
    jmp_local(&mut c, pr_ce1);
    patch_rel32_here(&mut c, pr_ce1_done);
    xor_rr(&mut c, R9, R9);
    xor_rr(&mut c, R10, R10);
    mov_rr(&mut c, RCX, RBX);
    let pr_ce2 = c.len();
    test_rr(&mut c, RCX, RCX);
    let pr_ce2_done = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, R9, 1);
    mov_rm(&mut c, RAX, RCX, 8);
    mov_rm(&mut c, R11, RCX, 16);
    add_rr(&mut c, RAX, R11);
    add_ri32(&mut c, RAX, 2);
    add_rr(&mut c, R10, RAX);
    mov_rm(&mut c, RCX, RCX, 0);
    jmp_local(&mut c, pr_ce2);
    patch_rel32_here(&mut c, pr_ce2_done);
    // Single GC-safe PTR_FREE_BUF_HEADER arena holding [header(16) | envp ptrs | "KEY=VAL\0" strings]
    // so zero heap allocations (and zero GC/write-barrier hazards) occur while populating envp.
    mov_rr(&mut c, RDI, R8);
    add_rr(&mut c, RDI, R9);
    add_ri32(&mut c, RDI, 1);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]);
    add_ri32(&mut c, RDI, 16);
    add_rr(&mut c, RDI, R10);
    c.extend_from_slice(&[0x41, 0x50, 0x41, 0x51]); // push r8, r9
    call_local(&mut c, bump_alloc_off);
    c.extend_from_slice(&[0x41, 0x59, 0x41, 0x58]); // pop r9, r8
    mov_rr(&mut c, R13, RAX);
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, R13, 0, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R13, 8, RAX);
    lea_rm(&mut c, RDI, R13, 16);
    mov_abs_load(&mut c, RSI, BSS_ENVP);
    mov_rr(&mut c, RCX, R8);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // rep movsq
    mov_rr(&mut c, R15, R8);
    add_rr(&mut c, R15, R9);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xFD, 0x10]); // mov [r13 + r15*8 + 16], rax
    mov_rr(&mut c, RDI, R15);
    add_ri32(&mut c, RDI, 1);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]);
    add_ri32(&mut c, RDI, 16);
    add_rr(&mut c, RDI, R13);
    let pr_ov_lp = c.len();
    test_rr(&mut c, RBX, RBX);
    let pr_ov_done = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, R15, -1);
    mov_rr(&mut c, RAX, RDI);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xFD, 0x10]); // mov [r13 + r15*8 + 16], rax
    lea_rm(&mut c, RSI, RBX, 24);
    mov_rm(&mut c, RCX, RBX, 8);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, b'=']);
    add_ri32(&mut c, RDI, 1);
    mov_rm(&mut c, RCX, RBX, 16);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]);
    add_ri32(&mut c, RDI, 1);
    mov_rm(&mut c, RBX, RBX, 0);
    jmp_local(&mut c, pr_ov_lp);
    patch_rel32_here(&mut c, pr_ov_done);
    lea_rm(&mut c, RDX, R13, 16);
    patch_rel32_here(&mut c, pr_no_env_ov);
    mov_ri64(&mut c, RAX, 0x0068732f6e69622f); // "/bin/sh\0"
    mov_mr(&mut c, RSP, 48, RAX);
    mov_ri64(&mut c, RAX, 0x000000000000632d); // "-c\0"
    mov_mr(&mut c, RSP, 56, RAX);
    lea_rm(&mut c, RDI, RSP, 48);
    mov_mr(&mut c, RSP, 16, RDI);
    lea_rm(&mut c, RAX, RSP, 56);
    mov_mr(&mut c, RSP, 24, RAX);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RAX, R8, 16);
    mov_mr(&mut c, RSP, 32, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 40, RAX);
    lea_rm(&mut c, RSI, RSP, 16);
    mov_ri64(&mut c, RAX, 59); // SYS_execve
    c.extend_from_slice(&[0x0F, 0x05]);
    mov_ri64(&mut c, RDI, 127);
    mov_ri64(&mut c, RAX, 231); // SYS_exit_group
    c.extend_from_slice(&[0x0F, 0x05]);
    patch_rel32_here(&mut c, pr_is_parent);
    mov_rr(&mut c, RBX, RAX); // pid
    c.extend_from_slice(&[0x8B, 0x7C, 0x24, 4]); // close write end
    mov_ri64(&mut c, RAX, 3);
    c.extend_from_slice(&[0x0F, 0x05]);
    mov_ri64(&mut c, RAX, 65536);
    mov_mr(&mut c, RSP, 64, RAX);
    mov_ri64(&mut c, RDI, 65536 + 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R13, RAX);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, R13, 0, RCX);
    xor_rr(&mut c, R15, R15);
    let pr_rd_loop = c.len();
    mov_rm(&mut c, RDX, RSP, 64);
    sub_rr(&mut c, RDX, R15);
    test_rr(&mut c, RDX, RDX);
    let pr_has_space = emit_jcc_rel32(&mut c, 0x8F);
    mov_rm(&mut c, RAX, RSP, 64);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 1]);
    mov_mr(&mut c, RSP, 64, RAX);
    lea_rm(&mut c, RDI, RAX, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, R13, 16);
    mov_rr(&mut c, RCX, R15);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    mov_rr(&mut c, R13, RAX);
    mov_rm(&mut c, RDX, RSP, 64);
    sub_rr(&mut c, RDX, R15);
    patch_rel32_here(&mut c, pr_has_space);
    c.extend_from_slice(&[0x8B, 0x3C, 0x24]); // pipefd[0]
    c.extend_from_slice(&[0x4B, 0x8D, 0x74, 0x3D, 16]); // lea rsi, [r13 + r15 + 16]
    xor_rr(&mut c, RAX, RAX); // SYS_read
    c.extend_from_slice(&[0x0F, 0x05]);
    cmp_ri32(&mut c, RAX, -4); // -EINTR
    let pr_rd_eintr = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32(&mut c, pr_rd_eintr, pr_rd_loop);
    test_rr(&mut c, RAX, RAX);
    let pr_rd_done2 = emit_jcc_rel32(&mut c, 0x8E);
    add_rr(&mut c, R15, RAX);
    jmp_local(&mut c, pr_rd_loop);
    patch_rel32_here(&mut c, pr_rd_done2);
    c.extend_from_slice(&[0x8B, 0x3C, 0x24]); // close pipefd[0]
    mov_ri64(&mut c, RAX, 3);
    c.extend_from_slice(&[0x0F, 0x05]);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 8, RAX); // zero wait status slot
    let pr_wait_lp = c.len();
    mov_rr(&mut c, RDI, RBX);
    lea_rm(&mut c, RSI, RSP, 8);
    xor_rr(&mut c, RDX, RDX);
    xor_rr(&mut c, R10, R10);
    mov_ri64(&mut c, RAX, 61); // SYS_wait4
    c.extend_from_slice(&[0x0F, 0x05]);
    cmp_ri32(&mut c, RAX, -4); // -EINTR
    let pr_wait_eintr = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32(&mut c, pr_wait_eintr, pr_wait_lp);
    c.extend_from_slice(&[0x8B, 0x4C, 0x24, 8]); // mov ecx, [rsp+8] (wait status)
    add_ri32(&mut c, RSP, 128);
    test_rr(&mut c, RAX, RAX);
    let pr_wait_err = emit_jcc_rel32(&mut c, 0x88); // js: wait4 returned < 0
    test_rr(&mut c, RCX, RCX);
    let pr_exit_ok = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, pr_wait_err);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, pr_exit_ok);
    mov_mr(&mut c, R13, 8, R15);
    c.extend_from_slice(&[0x43, 0xC6, 0x44, 0x3D, 16, 0x00]); // mov byte [r13 + r15 + 16], 0
    mov_rr(&mut c, RAX, R13);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: TcpListen(addr) -> socket + setsockopt(SO_REUSEADDR) + bind + listen -> fd
    cmp_ri32(&mut c, R12, Intrinsic::TcpListen as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -32);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, R8, 16);
    mov_rm(&mut c, RSI, R8, 8);
    mov_rr(&mut c, RDX, RSP);
    call_local(&mut c, resolve_addr_off);
    test_rr(&mut c, RAX, RAX);
    let tl_err1 = emit_jcc_rel32(&mut c, 0x84);
    mov_ri64(&mut c, RDI, 2); // AF_INET
    mov_ri64(&mut c, RSI, 1); // SOCK_STREAM
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, RAX, 41); // SYS_socket
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let tl_err2 = emit_jcc_rel32(&mut c, 0x88);
    mov_rr(&mut c, RBX, RAX);
    mov_ri64(&mut c, RAX, 1);
    mov_mr(&mut c, RSP, 16, RAX);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RSI, 1); // SOL_SOCKET
    mov_ri64(&mut c, RDX, 2); // SO_REUSEADDR
    lea_rm(&mut c, R10, RSP, 16);
    mov_ri64(&mut c, R8, 4);
    mov_ri64(&mut c, RAX, 54); // SYS_setsockopt
    c.extend_from_slice(&[0x0F, 0x05]);
    mov_rr(&mut c, RDI, RBX);
    mov_rr(&mut c, RSI, RSP);
    mov_ri64(&mut c, RDX, 16);
    mov_ri64(&mut c, RAX, 49); // SYS_bind
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let tl_err3 = emit_jcc_rel32(&mut c, 0x88);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RSI, 128);
    mov_ri64(&mut c, RAX, 50); // SYS_listen
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let tl_err4 = emit_jcc_rel32(&mut c, 0x88);
    add_ri32(&mut c, RSP, 32);
    mov_rr(&mut c, RAX, RBX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, tl_err3);
    patch_rel32_here(&mut c, tl_err4);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RAX, 3);
    c.extend_from_slice(&[0x0F, 0x05]);
    patch_rel32_here(&mut c, tl_err1);
    patch_rel32_here(&mut c, tl_err2);
    add_ri32(&mut c, RSP, 32);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, skip);

    // Case: TcpAccept(listener) -> SYS_accept(43)
    cmp_ri32(&mut c, R12, Intrinsic::TcpAccept as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0);
    xor_rr(&mut c, RSI, RSI);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, RAX, 43); // SYS_accept
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let ta_ok = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, ta_ok);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: TcpConnect(addr) -> socket + connect -> fd
    cmp_ri32(&mut c, R12, Intrinsic::TcpConnect as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -32);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, R8, 16);
    mov_rm(&mut c, RSI, R8, 8);
    mov_rr(&mut c, RDX, RSP);
    call_local(&mut c, resolve_addr_off);
    test_rr(&mut c, RAX, RAX);
    let tc_err1 = emit_jcc_rel32(&mut c, 0x84);
    mov_ri64(&mut c, RDI, 2);
    mov_ri64(&mut c, RSI, 1);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, RAX, 41); // SYS_socket
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let tc_err2 = emit_jcc_rel32(&mut c, 0x88);
    mov_rr(&mut c, RBX, RAX);
    mov_rr(&mut c, RDI, RBX);
    mov_rr(&mut c, RSI, RSP);
    mov_ri64(&mut c, RDX, 16);
    mov_ri64(&mut c, RAX, 42); // SYS_connect
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let tc_err3 = emit_jcc_rel32(&mut c, 0x88);
    add_ri32(&mut c, RSP, 32);
    mov_rr(&mut c, RAX, RBX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, tc_err3);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RAX, 3);
    c.extend_from_slice(&[0x0F, 0x05]);
    patch_rel32_here(&mut c, tc_err1);
    patch_rel32_here(&mut c, tc_err2);
    add_ri32(&mut c, RSP, 32);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, skip);

    // Case: TcpRead(fd, max_bytes) -> String
    cmp_ri32(&mut c, R12, Intrinsic::TcpRead as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0); // fd
    mov_rm(&mut c, R13, R14, 8); // max_bytes
    cmp_ri32(&mut c, R13, 1);
    let tr_ge1 = emit_jcc_rel32(&mut c, 0x83);
    mov_ri64(&mut c, R13, 1);
    patch_rel32_here(&mut c, tr_ge1);
    cmp_ri32(&mut c, R13, 1_048_576);
    let tr_le = emit_jcc_rel32(&mut c, 0x86);
    mov_ri64(&mut c, R13, 1_048_576);
    patch_rel32_here(&mut c, tr_le);
    lea_rm(&mut c, RDI, R13, 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R15, RAX);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, R15, 0, RCX);
    mov_rr(&mut c, RDI, RBX);
    lea_rm(&mut c, RSI, R15, 16);
    mov_rr(&mut c, RDX, R13);
    xor_rr(&mut c, RAX, RAX); // SYS_read
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let tr_ok = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, tr_ok);
    mov_mr(&mut c, R15, 8, RAX);
    c.extend_from_slice(&[0x41, 0xC6, 0x44, 0x07, 16, 0x00]); // mov byte [r15 + rax + 16], 0
    mov_rr(&mut c, RAX, R15);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: TcpWrite(fd, data) -> USize
    cmp_ri32(&mut c, R12, Intrinsic::TcpWrite as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0);
    mov_rm(&mut c, R8, R14, 8);
    lea_rm(&mut c, RSI, R8, 16);
    mov_rm(&mut c, RDX, R8, 8);
    mov_ri64(&mut c, RAX, 1); // SYS_write
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let tw_ok = emit_jcc_rel32(&mut c, 0x89);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, tw_ok);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: HandleClose(fd) -> SYS_close(3)
    cmp_ri32(&mut c, R12, Intrinsic::HandleClose as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0);
    mov_ri64(&mut c, RAX, 3); // SYS_close
    c.extend_from_slice(&[0x0F, 0x05]);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadSpawn(closure: (Fn () Any)) -> I64 (ctx ptr) via SYS_clone(56, CLONE_SETTLS)
    // Allocates a completely private Immix arena + IsolateState bound to the worker's hardware FS base!
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadSpawn as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0); // closure
    // Deep-export closure & all sendable captures on spawner thread so worker owns zero pointers into spawner heap!
    call_local(&mut c, rt_isolate_export_closure_off);
    cmp_ri32(&mut c, RAX, -1);
    let ts_fail_exp = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, R13, RAX); // exported closure slab handle
    mov_ri64(&mut c, RSI, WORKER_CTX_BYTES);
    let ts_ctx_fail = emit_anon_mmap(&mut c);
    mov_rr(&mut c, RBX, RAX); // ctx
    mov_mr(&mut c, RBX, 0, R13); // ctx.closure = exported slab handle
    mov_ri64(&mut c, RSI, 2 * 1024 * 1024); // 2 MiB private thread stack
    let ts_stk_fail = emit_anon_mmap(&mut c);
    mov_mr(&mut c, RBX, 24, RAX); // ctx.stack_base
    mov_ri64(&mut c, RSI, WORKER_MMAP_BYTES); // private worker Immix arena + IsolateState
    let ts_iso_fail = emit_anon_mmap(&mut c);
    mov_mr(&mut c, RBX, 32, RAX); // ctx.worker_region_base
    // Snapshot spawner's BSS_GLOBALS into ctx without leaking raw main-heap pointers!
    mov_abs_load(&mut c, R10, BSS_ISO_IS_WORKER);
    test_rr(&mut c, R10, R10);
    let ts_src_w = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, R12, BSS_GLOBALS as i64);
    let ts_src_ok = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_src_w);
    emit_fs_iso_ptr(&mut c, R12);
    lea_rm(&mut c, R12, R12, (BSS_GLOBALS - BSS_VADDR) as i32);
    patch_rel32_here(&mut c, ts_src_ok);
    mov_abs_load(&mut c, R15, BSS_HEAP_BASE);
    mov_abs_load(&mut c, R14, BSS_IMMIX_LIMIT_LINE);
    c.extend_from_slice(&[0x49, 0xC1, 0xE6, 7]); // shl r14, 7 (committed Immix bytes)
    xor_rr(&mut c, R13, R13); // i = 0
    let ts_gl_lp = c.len();
    cmp_ri32(&mut c, R13, 8192);
    let ts_gl_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4B, 0x8B, 0x04, 0xEC]); // mov rax, [r12 + r13*8]
    test_rr(&mut c, RAX, RAX);
    let ts_gl_next1 = emit_jcc_rel32(&mut c, 0x84);
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let ts_gl_heap = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x4A, 0x89, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    let ts_gl_next2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_gl_heap);
    mov_rm(&mut c, RDX, RAX, 0);
    cmp_ri32(&mut c, RDX, CELL_HEADER as i32);
    let ts_gl_not_cell = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RAX, RAX, 8);
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let ts_cell_heap = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x4A, 0x89, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    c.extend_from_slice(&[0x42, 0xC6, 0x84, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes());
    c.push(3);
    let ts_gl_next3 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_cell_heap);
    mov_rr(&mut c, RDI, RAX);
    call_local(&mut c, rt_isolate_export_off);
    cmp_ri32(&mut c, RAX, -1);
    let ts_gl_next5 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x4A, 0x89, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    c.extend_from_slice(&[0x42, 0xC6, 0x84, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes());
    c.push(4);
    let ts_gl_next6 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_gl_not_cell);
    mov_rr(&mut c, RDI, RAX);
    call_local(&mut c, rt_isolate_export_off);
    cmp_ri32(&mut c, RAX, -1);
    let ts_gl_next4 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x4A, 0x89, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    c.extend_from_slice(&[0x42, 0xC6, 0x84, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes());
    c.push(1);
    patch_rel32_here(&mut c, ts_gl_next1);
    patch_rel32_here(&mut c, ts_gl_next2);
    patch_rel32_here(&mut c, ts_gl_next3);
    patch_rel32_here(&mut c, ts_gl_next4);
    patch_rel32_here(&mut c, ts_gl_next5);
    patch_rel32_here(&mut c, ts_gl_next6);
    add_ri32(&mut c, R13, 1);
    jmp_local(&mut c, ts_gl_lp);
    patch_rel32_here(&mut c, ts_gl_done);
    mov_rm(&mut c, RAX, RBX, 32); // worker_region_base
    mov_ri64(&mut c, R8, WORKER_MMAP_BYTES - ISOLATE_STATE_BYTES);
    add_rr(&mut c, R8, RAX); // r8 = worker_iso (passed to CLONE_SETTLS!)
    mov_mr(&mut c, R8, 0, R8); // [worker_iso + 0] = worker_iso (ISO_SELF for fs:[0])
    mov_rm(&mut c, RSI, RBX, 24); // stack_base
    mov_ri64(&mut c, RDX, 2 * 1024 * 1024 - 16);
    add_rr(&mut c, RSI, RDX); // child_sp (16-byte aligned!)
    mov_mr(&mut c, RSI, 0, RBX); // [child_sp] = ctx
    // CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID
    // = 0x0039_0F00: kernel writes child TID into ctx.tid (+56) before returning, and atomically clears it
    // + futex-wakes it ONLY after the child thread has completely exited (zero stack-unmap UAF!).
    mov_ri64(&mut c, RDI, 0x0039_0F00);
    lea_rm(&mut c, RDX, RBX, 56); // ptid = &ctx.tid
    lea_rm(&mut c, R10, RBX, 56); // ctid = &ctx.tid
    // r8 already holds worker_iso!
    mov_ri64(&mut c, RAX, 56); // SYS_clone
    c.extend_from_slice(&[0x0F, 0x05]);
    test_rr(&mut c, RAX, RAX);
    let ts_is_parent = emit_jcc_rel32(&mut c, 0x85);
    // --- CHILD THREAD (fs: already points to worker_iso!) ---
    mov_rm(&mut c, RBX, RSP, 0);
    add_ri32(&mut c, RSP, 16);
    mov_abs_store(&mut c, BSS_STACK_TOP, RSP);
    mov_rm(&mut c, R12, RBX, 32); // worker_region_base
    mov_rr(&mut c, RAX, R12);
    mov_abs_store(&mut c, BSS_ISO_REGION_BASE, RAX);
    mov_abs_store(&mut c, BSS_HEAP_BASE, RAX);
    mov_abs_store(&mut c, BSS_HEAP_CUR, RAX);
    mov_rr(&mut c, RDX, RAX);
    mov_ri64(&mut c, RCX, WORKER_INITIAL_LIMIT_LINES * 128);
    add_rr(&mut c, RDX, RCX);
    mov_abs_store(&mut c, BSS_HEAP_END, RDX);
    mov_ri64(&mut c, RCX, WORKER_HEAP_BYTES);
    mov_abs_store(&mut c, BSS_ISO_HEAP_BYTES, RCX);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_LINE_MARKS, RAX);
    mov_ri64(&mut c, RCX, WORKER_TOTAL_LINES);
    mov_abs_store(&mut c, BSS_ISO_TOTAL_LINES, RCX);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_BLOCK_META, RAX);
    mov_ri64(&mut c, RCX, WORKER_NUM_BLOCKS);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_MARK_STACK, RAX);
    mov_ri64(&mut c, RCX, WORKER_MARK_STACK_CAP);
    mov_abs_store(&mut c, BSS_ISO_MARK_STACK_CAP, RCX);
    mov_ri64(&mut c, RCX, WORKER_REF_BUF_OFFSET);
    mov_abs_store(&mut c, BSS_ISO_REF_BUF_OFFSET, RCX);
    mov_ri64(&mut c, RCX, WORKER_MARK_STACK_BYTES);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_SCRATCH_CUR, RAX);
    mov_ri64(&mut c, RCX, WORKER_SCRATCH_BYTES);
    add_rr(&mut c, RAX, RCX);
    mov_abs_store(&mut c, BSS_SCRATCH_END, RAX);
    mov_ri64(&mut c, RAX, WORKER_INITIAL_LIMIT_LINES);
    mov_abs_store(&mut c, BSS_IMMIX_SCAN_LINE, RAX);
    mov_abs_store(&mut c, BSS_IMMIX_LIMIT_LINE, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_abs_store(&mut c, BSS_GC_EPOCH, RAX);
    mov_ri64(&mut c, RAX, 1);
    mov_abs_store(&mut c, BSS_ISO_IS_WORKER, RAX);
    mov_abs_store(&mut c, BSS_DELIM_NEXT, RAX);
    mov_abs_store(&mut c, BSS_ISO_CTX, RBX);
    // Populate worker's private TLS BSS_GLOBALS from ctx snapshot (tags 0, 1, 3, 4)
    emit_fs_iso_ptr(&mut c, R14);
    lea_rm(&mut c, R14, R14, (BSS_GLOBALS - BSS_VADDR) as i32);
    xor_rr(&mut c, R13, R13);
    let w_gl_lp = c.len();
    cmp_ri32(&mut c, R13, 8192);
    let w_gl_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x8C, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes());
    test_rr(&mut c, RCX, RCX);
    let w_gl_tag0 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RCX, 1);
    let w_gl_not1 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RDI, RAX);
    call_local(&mut c, rt_isolate_import_off);
    let w_gl_store1 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, w_gl_not1);
    cmp_ri32(&mut c, RCX, 3);
    let w_gl_tag3 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RDI, RAX);
    call_local(&mut c, rt_isolate_import_off);
    patch_rel32_here(&mut c, w_gl_tag3);
    mov_rr(&mut c, R15, RAX);
    mov_ri64(&mut c, RDI, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RDX, CELL_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RDX);
    mov_mr(&mut c, RAX, 8, R15);
    let w_gl_store2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, w_gl_tag0);
    test_rr(&mut c, RAX, RAX);
    let w_gl_next1 = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, w_gl_store1);
    patch_rel32_here(&mut c, w_gl_store2);
    c.extend_from_slice(&[0x4B, 0x89, 0x04, 0xEE]); // mov [r14 + r13*8], rax
    patch_rel32_here(&mut c, w_gl_next1);
    add_ri32(&mut c, R13, 1);
    jmp_local(&mut c, w_gl_lp);
    patch_rel32_here(&mut c, w_gl_done);
    // Import deep-exported entry closure & captures into worker's private Immix heap, then invoke closure(closure)
    mov_rm(&mut c, RDI, RBX, 0); // exported closure slab handle
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RBX, 0, RAX); // clear slab handle (freed by rt_isolate_import)
    call_local(&mut c, rt_isolate_import_off);
    mov_rr(&mut c, RDI, RAX); // arg0 = private closure in worker's own heap
    mov_rm(&mut c, RAX, RDI, 16); // code_ptr
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    // Export return value out of worker's private heap into an OS transfer slab
    mov_rr(&mut c, RDI, RAX);
    call_local(&mut c, rt_isolate_export_off);
    mov_mr(&mut c, RBX, 8, RAX); // ctx.result = exported_handle
    // Free all worker mmap-backed large objects
    mov_abs_load(&mut c, R13, BSS_LARGE_LIST);
    let wf_large_lp = c.len();
    test_rr(&mut c, R13, R13);
    let wf_large_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R14, R13, 0); // next
    mov_rr(&mut c, RDI, R13);
    mov_rm(&mut c, RSI, R13, 8); // os_size
    emit_syscall(&mut c, 11); // SYS_munmap
    mov_rr(&mut c, R13, R14);
    jmp_local(&mut c, wf_large_lp);
    patch_rel32_here(&mut c, wf_large_done);
    // Free all worker persistent W^X JIT pages
    mov_abs_load(&mut c, R13, BSS_ISO_JIT_LIST);
    let wf_jit_lp = c.len();
    test_rr(&mut c, R13, R13);
    let wf_jit_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R14, R13, 0); // next
    mov_rr(&mut c, RDI, R13);
    mov_rm(&mut c, RSI, R13, 8); // os_size
    emit_syscall(&mut c, 11); // SYS_munmap
    mov_rr(&mut c, R13, R14);
    jmp_local(&mut c, wf_jit_lp);
    patch_rel32_here(&mut c, wf_jit_done);
    // Free all worker FLJX global blocks
    mov_abs_load(&mut c, R13, BSS_FLJX_GLOBALS_LIST);
    let wf_fljx_g_lp = c.len();
    test_rr(&mut c, R13, R13);
    let wf_fljx_g_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R14, R13, 0); // next
    mov_rr(&mut c, RDI, R13);
    mov_rm(&mut c, RSI, R13, 8); // os_size
    emit_syscall(&mut c, 11); // SYS_munmap
    mov_rr(&mut c, R13, R14);
    jmp_local(&mut c, wf_fljx_g_lp);
    patch_rel32_here(&mut c, wf_fljx_g_done);
    // Free worker's entire private Immix arena + IsolateState (no fs: access after this!)
    mov_rr(&mut c, RDI, R12);
    mov_ri64(&mut c, RSI, WORKER_MMAP_BYTES);
    emit_syscall(&mut c, 11); // SYS_munmap
    mov_ri64(&mut c, RAX, 1);
    mov_mr(&mut c, RBX, 16, RAX); // ctx.done = 1
    lea_rm(&mut c, RDI, RBX, 16);
    mov_ri64(&mut c, RSI, 1); // FUTEX_WAKE
    mov_ri64(&mut c, RDX, 1);
    xor_rr(&mut c, R10, R10);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 202); // SYS_futex
    c.extend_from_slice(&[0x0F, 0x05]);
    // Also wake any waiter parked on BSS_CHAN_EPOCH
    mov_ri64(&mut c, RDI, BSS_CHAN_EPOCH as i64);
    c.extend_from_slice(&[0xF0, 0xFF, 0x07]); // lock inc dword [rdi]
    mov_ri64(&mut c, RSI, 1); // FUTEX_WAKE
    mov_ri64(&mut c, RDX, 0x7FFF_FFFF);
    xor_rr(&mut c, R10, R10);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 202); // SYS_futex
    c.extend_from_slice(&[0x0F, 0x05]);
    xor_rr(&mut c, RDI, RDI);
    mov_ri64(&mut c, RAX, 60); // SYS_exit (thread only!)
    c.extend_from_slice(&[0x0F, 0x05]);
    c.push(0xF4);
    // --- PARENT THREAD ---
    patch_rel32_here(&mut c, ts_is_parent);
    test_rr(&mut c, RAX, RAX);
    let ts_clone_ok = emit_jcc_rel32(&mut c, 0x89);
    // Free any exported global slabs (tag == 1 or 4) on SYS_clone failure
    xor_rr(&mut c, R13, R13);
    let ts_cl_lp = c.len();
    cmp_ri32(&mut c, R13, 8192);
    let ts_cl_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x8C, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes());
    cmp_ri32(&mut c, RCX, 1);
    let ts_cl_free = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RCX, 4);
    let ts_cl_skip = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, ts_cl_free);
    c.extend_from_slice(&[0x4A, 0x8B, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    c.extend_from_slice(&[0x48, 0x83, 0xE0, 0xFE]); // and rax, -2
    mov_rr(&mut c, RDI, RAX);
    mov_rm(&mut c, RSI, RAX, 8); // slab_os_size
    emit_syscall(&mut c, 11); // SYS_munmap
    patch_rel32_here(&mut c, ts_cl_skip);
    add_ri32(&mut c, R13, 1);
    jmp_local(&mut c, ts_cl_lp);
    patch_rel32_here(&mut c, ts_cl_done);
    mov_rm(&mut c, RDI, RBX, 32);
    mov_ri64(&mut c, RSI, WORKER_MMAP_BYTES);
    emit_syscall(&mut c, 11);
    patch_rel32_here(&mut c, ts_iso_fail);
    mov_rm(&mut c, RDI, RBX, 24);
    mov_ri64(&mut c, RSI, 2 * 1024 * 1024);
    emit_syscall(&mut c, 11);
    patch_rel32_here(&mut c, ts_stk_fail);
    mov_rm(&mut c, R13, RBX, 0); // preserve exported closure slab before freeing ctx
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RSI, WORKER_CTX_BYTES);
    emit_syscall(&mut c, 11);
    patch_rel32_here(&mut c, ts_ctx_fail);
    // Free exported closure transfer slab if present
    mov_rr(&mut c, RAX, R13);
    c.extend_from_slice(&[0xA8, 0x01]); // test al, 1
    let ts_cl_no_clo = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0x83, 0xE0, 0xFE]); // and rax, -2
    mov_rr(&mut c, RDI, RAX);
    mov_rm(&mut c, RSI, RAX, 8); // slab_os_size
    emit_syscall(&mut c, 11); // SYS_munmap
    patch_rel32_here(&mut c, ts_cl_no_clo);
    xor_rr(&mut c, RAX, RAX);
    let ts_done0 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_fail_exp);
    mov_ri64(&mut c, RAX, -1); // -1 -> non-sendable closure capture (SendabilityError)
    let ts_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_clone_ok);
    // Link ctx into per-isolate BSS_ACTIVE_CTXS so spawner GC pins ctx.closure while running!
    mov_abs_load(&mut c, R10, BSS_ACTIVE_CTXS);
    mov_mr(&mut c, RBX, 48, R10);
    mov_abs_store(&mut c, BSS_ACTIVE_CTXS, RBX);
    mov_rr(&mut c, RAX, RBX);
    patch_rel32_here(&mut c, ts_done0);
    patch_rel32_here(&mut c, ts_done);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadJoin(ctx: I64) -> Any
    //   ctx > 0: blocking wait on kernel CLONE_CHILD_CLEARTID futex;
    //   ctx < 0: non-blocking/timed poll (`-ctx` with bit 0 = 0 -> 0ms, bit 0 = 1 -> 1ms),
    //            returning boxed Bool(false) while still running, or importing result once done!
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadJoin as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0);
    test_rr(&mut c, RBX, RBX);
    let tj_blocking = emit_jcc_rel32(&mut c, 0x89); // jns -> blocking
    c.extend_from_slice(&[0x48, 0xF7, 0xDB]); // neg rbx
    mov_rr(&mut c, R13, RBX);
    and_ri32(&mut c, R13, 1); // wait_bit (0=0ms, 1=1ms)
    and_ri32(&mut c, RBX, -2); // real page-aligned ctx
    mov_rm32(&mut c, RDX, RBX, 56);
    test_rr(&mut c, RDX, RDX);
    let tj_poll_done1 = emit_jcc_rel32(&mut c, 0x84);
    test_rr(&mut c, R13, R13);
    let tj_still_running1 = emit_jcc_rel32(&mut c, 0x84);
    // 1ms timed FUTEX_WAIT(&ctx.tid, expected_tid, {0, 1_000_000})
    add_ri32(&mut c, RSP, -16);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 0, RAX); // tv_sec = 0
    mov_ri64(&mut c, RAX, 1_000_000);
    mov_mr(&mut c, RSP, 8, RAX); // tv_nsec = 1ms
    lea_rm(&mut c, RDI, RBX, 56);
    xor_rr(&mut c, RSI, RSI); // FUTEX_WAIT
    mov_rr(&mut c, R10, RSP); // timeout ptr
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 202); // SYS_futex
    c.extend_from_slice(&[0x0F, 0x05]);
    add_ri32(&mut c, RSP, 16);
    mov_rm32(&mut c, RDX, RBX, 56);
    test_rr(&mut c, RDX, RDX);
    let tj_poll_done2 = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, tj_still_running1);
    mov_ri64(&mut c, RDI, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, ANY_BOX_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_ri64(&mut c, RCX, 2); // Bool tag
    mov_mr(&mut c, RAX, 8, RCX);
    xor_rr(&mut c, RCX, RCX);
    mov_mr(&mut c, RAX, 16, RCX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, tj_blocking);
    let tj_wait = c.len();
    mov_rm32(&mut c, RDX, RBX, 56); // ctx.tid (zeroed by kernel ONLY after thread completely exits!)
    test_rr(&mut c, RDX, RDX);
    let tj_ready = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, RDI, RBX, 56);
    xor_rr(&mut c, RSI, RSI); // FUTEX_WAIT=0
    // rdx already holds expected tid
    xor_rr(&mut c, R10, R10);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 202); // SYS_futex
    c.extend_from_slice(&[0x0F, 0x05]);
    jmp_local(&mut c, tj_wait);
    patch_rel32_here(&mut c, tj_poll_done1);
    patch_rel32_here(&mut c, tj_poll_done2);
    patch_rel32_here(&mut c, tj_ready);
    // Unlink ctx from per-isolate BSS_ACTIVE_CTXS before freeing ctx!
    mov_abs_lea(&mut c, R10, BSS_ACTIVE_CTXS);
    let ul_lp = c.len();
    mov_rm(&mut c, RAX, R10, 0);
    test_rr(&mut c, RAX, RAX);
    let ul_done = emit_jcc_rel32(&mut c, 0x84);
    cmp_rr(&mut c, RAX, RBX);
    let ul_next = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDX, RAX, 48);
    mov_mr(&mut c, R10, 0, RDX);
    let ul_found = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ul_next);
    lea_rm(&mut c, R10, RAX, 48);
    jmp_local(&mut c, ul_lp);
    patch_rel32_here(&mut c, ul_done);
    patch_rel32_here(&mut c, ul_found);
    mov_rm(&mut c, R13, RBX, 8); // exported result handle
    mov_rm(&mut c, RDI, RBX, 24);
    mov_ri64(&mut c, RSI, 2 * 1024 * 1024);
    emit_syscall(&mut c, 11);
    mov_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, RSI, WORKER_CTX_BYTES);
    emit_syscall(&mut c, 11);
    cmp_ri32(&mut c, R13, -1);
    let tj_send_ok = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDI, nonsend_iso_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, tj_send_ok);
    mov_rr(&mut c, RDI, R13);
    call_local(&mut c, rt_isolate_import_off);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadCancel(ctx: I64) -> Unit
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadCancel as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RAX, R14, 0);
    test_rr(&mut c, RAX, RAX);
    let tc_done = emit_jcc_rel32(&mut c, 0x84);
    mov_ri64(&mut c, RCX, 1);
    mov_mr(&mut c, RAX, 40, RCX); // ctx.cancel_flag = 1
    mov_ri64(&mut c, RDI, BSS_CHAN_EPOCH as i64);
    c.extend_from_slice(&[0xF0, 0xFF, 0x07]); // lock inc dword [rdi]
    mov_ri64(&mut c, RSI, 1); // FUTEX_WAKE
    mov_ri64(&mut c, RDX, 0x7FFF_FFFF);
    xor_rr(&mut c, R10, R10);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 202); // SYS_futex
    c.extend_from_slice(&[0x0F, 0x05]);
    patch_rel32_here(&mut c, tc_done);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadIsCancelled() -> Bool
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadIsCancelled as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, RAX, BSS_ISO_CTX);
    test_rr(&mut c, RAX, RAX);
    let tic_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RAX, 40);
    patch_rel32_here(&mut c, tic_done);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeIsWorkerThread() -> Bool (single fs:[off] load!)
    cmp_ri32(&mut c, R12, Intrinsic::NativeIsWorkerThread as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_abs_load(&mut c, RAX, BSS_ISO_IS_WORKER);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeIsolateExport(val: Any) -> I64
    cmp_ri32(&mut c, R12, Intrinsic::NativeIsolateExport as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0);
    call_local(&mut c, rt_isolate_export_off);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeIsolateImport(handle: I64) -> Any
    cmp_ri32(&mut c, R12, Intrinsic::NativeIsolateImport as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDI, R14, 0);
    call_local(&mut c, rt_isolate_import_off);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeLockAcquire() -> Unit
    cmp_ri32(&mut c, R12, Intrinsic::NativeLockAcquire as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, R10, BSS_CHAN_LOCK as i64);
    let cl_acq = c.len();
    mov_ri64(&mut c, R11, 1);
    c.extend_from_slice(&[0x4D, 0x87, 0x1A]); // xchg [r10], r11
    test_rr(&mut c, R11, R11);
    let cl_got = emit_jcc_rel32(&mut c, 0x84);
    let cl_wait = c.len();
    c.extend_from_slice(&[0xF3, 0x90]); // pause
    c.extend_from_slice(&[0x49, 0x83, 0x3A, 0x00]); // cmp qword [r10], 0
    let cl_still = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32(&mut c, cl_still, cl_wait);
    jmp_local(&mut c, cl_acq);
    patch_rel32_here(&mut c, cl_got);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeLockRelease() -> Unit
    cmp_ri32(&mut c, R12, Intrinsic::NativeLockRelease as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, R10, BSS_CHAN_LOCK as i64);
    c.extend_from_slice(&[0x49, 0xC7, 0x02, 0, 0, 0, 0]); // mov qword [r10], 0
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeChanUnlockWait() -> Unit (caller holds BSS_CHAN_LOCK!)
    cmp_ri32(&mut c, R12, Intrinsic::NativeChanUnlockWait as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDI, BSS_CHAN_EPOCH as i64);
    c.extend_from_slice(&[0x8B, 0x17]); // mov edx, [rdi] (read epoch under lock!)
    mov_ri64(&mut c, R10, BSS_CHAN_LOCK as i64);
    c.extend_from_slice(&[0x49, 0xC7, 0x02, 0, 0, 0, 0]); // release BSS_CHAN_LOCK
    xor_rr(&mut c, RSI, RSI); // FUTEX_WAIT = 0
    xor_rr(&mut c, R10, R10); // timeout = NULL
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 202); // SYS_futex
    c.extend_from_slice(&[0x0F, 0x05]);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeChanNotify() -> Unit
    cmp_ri32(&mut c, R12, Intrinsic::NativeChanNotify as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDI, BSS_CHAN_EPOCH as i64);
    c.extend_from_slice(&[0xF0, 0xFF, 0x07]); // lock inc dword [rdi]
    mov_ri64(&mut c, RSI, 1); // FUTEX_WAKE
    mov_ri64(&mut c, RDX, 0x7FFF_FFFF);
    xor_rr(&mut c, R10, R10);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 202); // SYS_futex
    c.extend_from_slice(&[0x0F, 0x05]);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeRawAlloc(n_bytes: I64) -> I64 (zeroed off-GC-heap OS memory for shared channel rings)
    cmp_ri32(&mut c, R12, Intrinsic::NativeRawAlloc as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RSI, R14, 0);
    mov_ri64(&mut c, RAX, 256 * 1024 * 1024);
    cmp_rr(&mut c, RSI, RAX);
    let ra_ov = emit_jcc_rel32(&mut c, 0x87); // ja (unsigned > 256 MiB)
    patch_rel32(&mut c, ra_ov, allocation_failed);
    add_ri32(&mut c, RSI, PAGE_SIZE as i32 - 1);
    and_ri32(&mut c, RSI, !(PAGE_SIZE as i32 - 1));
    test_rr(&mut c, RSI, RSI);
    let ra_nz = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RSI, PAGE_SIZE as i64);
    patch_rel32_here(&mut c, ra_nz);
    let ra_fail = emit_anon_mmap(&mut c);
    patch_rel32(&mut c, ra_fail, allocation_failed);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeRawLoad(base: I64, idx: USize) -> I64
    cmp_ri32(&mut c, R12, Intrinsic::NativeRawLoad as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R10, R14, 0);
    mov_rm(&mut c, R11, R14, 8);
    c.extend_from_slice(&[0x4B, 0x8B, 0x04, 0xDA]); // mov rax, [r10 + r11*8]
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeRawStore(base: I64, idx: USize, val: I64) -> Unit
    cmp_ri32(&mut c, R12, Intrinsic::NativeRawStore as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R10, R14, 0);
    mov_rm(&mut c, R11, R14, 8);
    mov_rm(&mut c, RAX, R14, 16);
    c.extend_from_slice(&[0x4B, 0x89, 0x04, 0xDA]); // mov [r10 + r11*8], rax
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeJitCompile(fljx_buf: Buffer U8) -> I64
    // Loads a relocatable FLJX image emitted by the full optimizing Rust compiler (`flisp __compile-eval`),
    // patches runtime helper jump stubs from BSS_RT_TABLE, flips strict W^X RW -> RX, and returns entry ptr.
    cmp_ri32(&mut c, R12, Intrinsic::NativeJitCompile as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R10, R14, 0);
    mov_rm(&mut c, RAX, R10, 8);
    cmp_ri32(&mut c, RAX, 24);
    let jc_len_bad = emit_jcc_rel32(&mut c, 0x82); // jb
    lea_rm(&mut c, R13, R10, 16);
    c.extend_from_slice(&[0x41, 0x8B, 0x45, 0x00]); // mov eax, [r13+0]
    cmp_ri32(&mut c, RAX, crate::eval_image::FLJX_MAGIC as i32);
    let jc_magic_bad = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R11, R10, 8); // r11 = buf_len
    c.extend_from_slice(&[0x41, 0x8B, 0x55, 0x04]); // edx = entry_off
    c.extend_from_slice(&[0x41, 0x8B, 0x5D, 0x08]); // ebx = code_len
    c.extend_from_slice(&[0x45, 0x8B, 0x45, 0x0C]); // r8d = rodata_len
    c.extend_from_slice(&[0x45, 0x8B, 0x4D, 0x10]); // r9d = stub_count
    // Verify entry_off < code_len
    cmp_rr(&mut c, RDX, RBX);
    let jc_entry_bad = emit_jcc_rel32(&mut c, 0x83); // jae
    // Verify global_count <= 1_048_576
    c.extend_from_slice(&[0x41, 0x8B, 0x45, 0x14]); // eax = global_count
    cmp_ri32(&mut c, RAX, 1_048_576);
    let jc_gcnt_bad = emit_jcc_rel32(&mut c, 0x87); // ja
    // Verify 24 + code_len + rodata_len + stub_count * 4 <= buf_len
    mov_rr(&mut c, RAX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 2]);
    add_rr(&mut c, RAX, RBX);
    add_rr(&mut c, RAX, R8);
    add_ri32(&mut c, RAX, 24);
    cmp_rr(&mut c, RAX, R11);
    let jc_total_bad = emit_jcc_rel32(&mut c, 0x87); // ja
    mov_rr(&mut c, R15, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE7, 4]);
    add_rr(&mut c, R15, RBX);
    add_rr(&mut c, R15, R8);
    add_ri32(&mut c, R15, 32 + 4095);
    c.extend_from_slice(&[0x49, 0x81, 0xE7, 0x00, 0xF0, 0xFF, 0xFF]);
    mov_rr(&mut c, RSI, R15);
    let jc_mmap_fail = emit_anon_mmap(&mut c);
    mov_rr(&mut c, R14, RAX); // jit_page
    mov_abs_load(&mut c, R10, BSS_ISO_JIT_LIST);
    mov_mr(&mut c, R14, 0, R10);
    mov_mr(&mut c, R14, 8, R15);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R14, 16, RAX); // globals_node = 0
    mov_abs_load(&mut c, RAX, BSS_RT_TABLE);
    mov_mr(&mut c, R14, cpu::FLJX_CPU_OFFSET, RAX);
    // Allocate dedicated per-image RW GC-traced globals_node if global_count > 0
    c.extend_from_slice(&[0x41, 0x8B, 0x75, 0x14]); // mov esi, [r13+20] (global_count)
    test_rr(&mut c, RSI, RSI);
    let jc_no_globals = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xC1, 0xE6, 3]); // global_count * 8
    add_ri32(&mut c, RSI, 24 + 4095);
    c.extend_from_slice(&[0x48, 0x81, 0xE6, 0x00, 0xF0, 0xFF, 0xFF]); // and rsi, -4096
    let jc_gmmap_fail = emit_anon_mmap(&mut c);
    mov_mr(&mut c, RAX, 8, RSI); // [node+8] = os_size
    c.extend_from_slice(&[0x41, 0x8B, 0x55, 0x14]); // mov edx, [r13+20] (global_count)
    mov_mr(&mut c, RAX, 16, RDX); // [node+16] = count
    mov_mr(&mut c, R14, 16, RAX); // [page+16] = globals_node
    patch_rel32_here(&mut c, jc_no_globals);
    lea_rm(&mut c, RDI, R14, 32);
    lea_rm(&mut c, RSI, R13, 24);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0x45, 0x8B, 0x45, 0x0C]);
    c.extend_from_slice(&[0x45, 0x8B, 0x4D, 0x10]);
    mov_rr(&mut c, RDI, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 4]);
    add_rr(&mut c, RDI, RBX);
    lea_rm(&mut c, RDI, RDI, 32);
    add_rr(&mut c, RDI, R14);
    lea_rm(&mut c, RSI, R13, 24);
    add_rr(&mut c, RSI, RBX);
    mov_rr(&mut c, RCX, R8);
    c.extend_from_slice(&[0xF3, 0xA4]);
    lea_rm(&mut c, RDI, R14, 32);
    add_rr(&mut c, RDI, RBX);
    mov_ri64(&mut c, R10, BSS_RT_TABLE as i64);
    xor_rr(&mut c, RCX, RCX);
    let jc_stub_lp = c.len();
    cmp_rr(&mut c, RCX, R9);
    let jc_stub_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x8B, 0x04, 0x8E]);
    cmp_ri32(&mut c, RAX, 1);
    let jc_hid_zero = emit_jcc_rel32(&mut c, 0x82); // jb (hid == 0 invalid!)
    cmp_ri32(&mut c, RAX, 35);
    let jc_hid_bad = emit_jcc_rel32(&mut c, 0x87); // ja (hid > 35 invalid!)
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC2]);
    c.extend_from_slice(&[0x66, 0xC7, 0x07, 0x48, 0xB8]);
    mov_mr(&mut c, RDI, 2, RAX);
    c.extend_from_slice(&[0xC7, 0x47, 10, 0xFF, 0xE0, 0x90, 0x90]);
    c.extend_from_slice(&[0x66, 0xC7, 0x47, 14, 0x90, 0x90]);
    add_ri32(&mut c, RDI, 16);
    add_ri32(&mut c, RCX, 1);
    jmp_local(&mut c, jc_stub_lp);
    patch_rel32_here(&mut c, jc_stub_done);
    mov_rr(&mut c, RDI, R14);
    mov_rr(&mut c, RSI, R15);
    mov_ri64(&mut c, RDX, 5); // PROT_READ | PROT_EXEC (W^X!)
    emit_syscall(&mut c, 10);
    test_rr(&mut c, RAX, RAX);
    let jc_prot_ok = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, jc_hid_zero);
    patch_rel32_here(&mut c, jc_hid_bad);
    mov_rm(&mut c, RDI, R14, 16);
    test_rr(&mut c, RDI, RDI);
    let jc_err_nog = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RSI, RDI, 8);
    emit_syscall(&mut c, 11);
    patch_rel32_here(&mut c, jc_err_nog);
    patch_rel32_here(&mut c, jc_gmmap_fail);
    mov_rr(&mut c, RDI, R14);
    mov_rr(&mut c, RSI, R15);
    emit_syscall(&mut c, 11);
    patch_rel32_here(&mut c, jc_len_bad);
    patch_rel32_here(&mut c, jc_magic_bad);
    patch_rel32_here(&mut c, jc_entry_bad);
    patch_rel32_here(&mut c, jc_gcnt_bad);
    patch_rel32_here(&mut c, jc_total_bad);
    patch_rel32_here(&mut c, jc_mmap_fail);
    mov_ri64(&mut c, RDI, net_io_err as i64);
    call_local(&mut c, raise_diagnostic_off);
    mov_rr(&mut c, R11, RAX);
    jmp_local(&mut c, restore_off);
    patch_rel32_here(&mut c, jc_prot_ok);
    mov_abs_store(&mut c, BSS_ISO_JIT_LIST, R14);
    // Link globals_node onto per-isolate BSS_FLJX_GLOBALS_LIST if present
    mov_rm(&mut c, R10, R14, 16);
    test_rr(&mut c, R10, R10);
    let jc_skip_glink = emit_jcc_rel32(&mut c, 0x84);
    mov_abs_load(&mut c, R11, BSS_FLJX_GLOBALS_LIST);
    mov_mr(&mut c, R10, 0, R11);
    mov_abs_store(&mut c, BSS_FLJX_GLOBALS_LIST, R10);
    patch_rel32_here(&mut c, jc_skip_glink);
    c.extend_from_slice(&[0x41, 0x8B, 0x45, 0x04]);
    lea_rm(&mut c, RAX, RAX, 32);
    add_rr(&mut c, RAX, R14);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeJitCall(fn_ptr: I64, arg0, arg1) -> Any
    cmp_ri32(&mut c, R12, Intrinsic::NativeJitCall as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R10, R14, 0);
    mov_rm(&mut c, RDI, R14, 8);
    mov_rm(&mut c, RSI, R14, 16);
    c.extend_from_slice(&[0x41, 0xFF, 0xD2]);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Validation prevents unimplemented dispatch; fail closed if code generation ever disagrees.
    c.extend_from_slice(&[0x0F, 0x0B]); // ud2

    let done_off = c.len();
    for jp in done_jumps {
        patch_rel32(&mut c, jp, done_off);
    }
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 8, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0x5D, 0xC3]);

    // The hosted-only hooks cannot be reached from validated static code.
    align16(&mut c);
    let rt_unsupported = vaddr(&c);
    c.extend_from_slice(&[0x0F, 0x0B]); // ud2

    let syms = RuntimeSymbols {
        rt_shadow_push,
        rt_shadow_pop,
        rt_alloc_record,
        rt_alloc_sum,
        rt_alloc_closure,
        rt_patch_closure,
        rt_alloc_string,
        rt_write_barrier,
        rt_load_global,
        rt_store_global,
        rt_const_string,
        rt_const_bigint,
        rt_const_datum: rt_unsupported,
        rt_const_syntax: rt_unsupported,
        rt_box,
        rt_try_cast,
        rt_intrinsic,
        rt_make_vau: rt_unsupported,
        rt_capture_env: rt_unsupported,
        rt_prepare_operate: rt_unsupported,
        rt_prepare_eval: rt_unsupported,
        rt_push_extent,
        rt_pop_extent,
        rt_enter_scratch,
        rt_exit_scratch,
        rt_raise,
        rt_raise_trap,
        rt_try_push,
        rt_try_pop,
        rt_delim_push,
        rt_delim_pop,
        rt_callcc_capture,
        rt_cont_prepare_invoke,
        rt_set_top_error,
    };

    align16(&mut c);
    let rt_init_table_off = c.len();
    patch_rel32(&mut c, init_rt_table_call, rt_init_table_off);
    c.push(0x53);
    cpu::emit_cpu_probe(&mut c);
    mov_ri64(&mut c, R10, BSS_RT_TABLE as i64);
    mov_mr(&mut c, R10, i32::from(cpu::CPU_SLOT) * 8, R11);
    for id in 1u8..=34 {
        if let Some(h) = RuntimeHelper::from_id(id) {
            mov_ri64(&mut c, RAX, h.address(&syms) as i64);
            mov_mr(&mut c, R10, i32::from(id) * 8, RAX);
        }
    }
    mov_ri64(&mut c, RAX, rt_clone_bigint as i64);
    mov_mr(&mut c, R10, (crate::eval_image::FLJX_HELPER_CLONE_BIGINT as i32) * 8, RAX);
    c.extend_from_slice(&[0x5b, 0xc3]);

    (c, LinuxRuntime {
        unsupported_helper: rt_unsupported,
        syms,
        init_call_patch,
        main_call_patch,
        rodata_ptr_imm_patch,
    })
}

/// Emit `file-read`/`file-read-bytes` using rt_intrinsic's saved registers.
/// All buffers are allocated via the Immix GC (`bump_alloc`), so file contents are
/// first-class GC-managed objects (small files in Immix blocks, large files in `BSS_LARGE_LIST`).
fn emit_file_read(
    c: &mut Vec<u8>, base: u64, bump_alloc: usize, raise_io: usize, restore: usize, bad_path: i64,
) -> usize {
    const STAT_MODE: i32 = 24;
    const STAT_SIZE: i32 = 48;
    const FRAME: i32 = 152; // 144B struct stat + 8B alignment
    const HEADER: i32 = 16;
    const OVERHEAD: i32 = HEADER + 8; // 16B header + trailing NUL + alignment headroom
    let [open_error, read_error, close_error, encoding_error] = [
        "IoError: cannot open file for reading",
        "IoError: cannot read file",
        "IoError: cannot close file after reading",
        "IoError: file contents are not valid UTF-8",
    ].map(|message| emit_boxed_error(c, base, message));
    let validate_utf8 = emit_validate_utf8(c);
    let entry = c.len();
    add_ri32(c, RSP, -FRAME);
    let open_errors = emit_file_open(c, 0, 0); // O_RDONLY -> fd in RBX

    // Advisory fstat for initial capacity; defaults to 4096 bytes for pipes/special/empty files.
    mov_ri64(c, R15, 4096); // capacity in R15
    mov_rr(c, RDI, RBX);
    mov_rr(c, RSI, RSP);
    emit_syscall(c, 5); // SYS_fstat
    test_rr(c, RAX, RAX);
    let no_stat = emit_jcc_rel32(c, 0x88);
    mov_rm(c, RAX, RSP, STAT_MODE);
    and_ri32(c, RAX, 0o170000);
    cmp_ri32(c, RAX, 0o100000); // S_IFREG
    let not_regular = emit_jcc_rel32(c, 0x85);
    mov_rm(c, RAX, RSP, STAT_SIZE);
    test_rr(c, RAX, RAX);
    let no_size = emit_jcc_rel32(c, 0x8E);
    mov_rr(c, R15, RAX);
    for jump in [no_stat, not_regular, no_size] {
        patch_rel32_here(c, jump);
    }

    // Allocate initial GC-managed buffer [header | len | data... | NUL]
    lea_rm(c, RDI, R15, OVERHEAD);
    call_local(c, bump_alloc);
    mov_rr(c, R13, RAX); // R13 = object pointer
    mov_ri64(c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(c, R13, 0, RAX);
    xor_rr(c, RAX, RAX);
    mov_mr(c, R13, 8, RAX);
    xor_rr(c, R14, R14); // R14 = total bytes read

    let read_loop = c.len();
    mov_rr(c, RDX, R15);
    sub_rr(c, RDX, R14);
    let need_grow = emit_jcc_rel32(c, 0x8E); // jle -> grow buffer (capacity == len)
    lea_rm(c, RSI, R13, HEADER);
    add_rr(c, RSI, R14);
    mov_rr(c, RDI, RBX);
    emit_interruptible_syscall(c, 0); // SYS_read
    let read_failed = emit_jcc_rel32(c, 0x88);
    let eof = emit_jcc_rel32(c, 0x84);
    add_rr(c, R14, RAX);
    jmp_local(c, read_loop);

    // Grow GC buffer geometrically when capacity is filled (handles pipes / growing files)
    patch_rel32_here(c, need_grow);
    // Probe 1 byte before doubling so exact-sized fstat files don't reallocate!
    mov_rr(c, RDI, RBX);
    mov_rr(c, RSI, RSP); // reuse stack frame byte 0 as 1-byte probe
    mov_ri64(c, RDX, 1);
    emit_interruptible_syscall(c, 0); // SYS_read
    let probe_failed = emit_jcc_rel32(c, 0x88);
    let probe_eof = emit_jcc_rel32(c, 0x84);
    add_rr(c, R15, R15);
    add_ri32(c, R15, 4096);
    lea_rm(c, RDI, R15, OVERHEAD);
    call_local(c, bump_alloc);
    mov_rr(c, R8, RAX); // new object
    mov_ri64(c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(c, R8, 0, RAX);
    xor_rr(c, RAX, RAX);
    mov_mr(c, R8, 8, RAX);
    lea_rm(c, RDI, R8, HEADER);
    lea_rm(c, RSI, R13, HEADER);
    mov_rr(c, RCX, R14);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // copy existing bytes
    movzx_byte(c, RAX, RSP, 0);
    c.extend_from_slice(&[0x88, 0x07]); // store probed byte
    add_ri32(c, R14, 1);
    mov_rr(c, R13, R8);
    jmp_local(c, read_loop);

    patch_rel32_here(c, eof);
    patch_rel32_here(c, probe_eof);
    emit_file_close(c);
    test_rr(c, RAX, RAX);
    let close_failed = emit_jcc_rel32(c, 0x88);
    cmp_ri32(c, R12, Intrinsic::FileReadBytes as i32);
    let binary = emit_jcc_rel32(c, 0x84);
    lea_rm(c, RSI, R13, HEADER);
    mov_rr(c, RDX, RSI);
    add_rr(c, RDX, R14);
    call_local(c, validate_utf8);
    test_rr(c, RAX, RAX);
    let invalid_utf8 = emit_jcc_rel32(c, 0x84);
    mov_ri64(c, RCX, STRING_HEADER as i64);
    let header_ready = emit_jmp_rel32(c);
    patch_rel32_here(c, binary);
    mov_ri64(c, RCX, PTR_FREE_BUF_HEADER as i64);
    patch_rel32_here(c, header_ready);

    mov_mr(c, R13, 0, RCX);
    mov_mr(c, R13, 8, R14);
    lea_rm(c, RDI, R13, HEADER);
    add_rr(c, RDI, R14);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // NUL terminator
    mov_rr(c, RAX, R13);
    add_ri32(c, RSP, FRAME);
    c.push(0xC3);

    patch_rel32_here(c, read_failed);
    patch_rel32_here(c, probe_failed);
    emit_file_close(c);
    mov_ri64(c, RDI, read_error);
    let err_ready1 = emit_jmp_rel32(c);
    patch_rel32_here(c, close_failed);
    mov_ri64(c, RDI, close_error);
    let err_ready2 = emit_jmp_rel32(c);
    patch_rel32_here(c, invalid_utf8);
    mov_ri64(c, RDI, encoding_error);
    patch_rel32_here(c, err_ready1);
    patch_rel32_here(c, err_ready2);
    emit_file_raise(c, open_errors, bad_path, open_error, raise_io, restore);
    entry
}

/// Emit `file-write`/`file-write-bytes` using rt_intrinsic's saved registers.
fn emit_file_write(c: &mut Vec<u8>, base: u64, raise_io: usize, restore: usize, bad_path: i64) -> usize {
    let [open_error, write_error, close_error] = [
        "IoError: cannot open file for writing",
        "IoError: cannot write file",
        "IoError: cannot close file after writing",
    ].map(|message| emit_boxed_error(c, base, message));
    let entry = c.len();
    add_ri32(c, RSP, -8); // align the stack for the raise call
    let open_errors = emit_file_open(c, 0x241, 0o644); // O_WRONLY | O_CREAT | O_TRUNC

    mov_rm(c, RAX, R14, 8); // payload object
    mov_rm(c, RDX, RAX, 8); // logical byte length
    test_rr(c, RDX, RDX);
    let empty = emit_jcc_rel32(c, 0x84);
    // Native representation tags 27..=29 are FrozenBuffer/Slice/ReadSlice.
    // Their descriptor holds the data pointer for the actual view. String
    // (extra = 0), Buffer and Array have inline storage at the same offset.
    add_ri32(c, R15, -27);
    cmp_ri32(c, R15, 2);
    let inline = emit_jcc_rel32(c, 0x87); // ja
    mov_rm(c, RSI, RAX, 16);
    let data_ready = emit_jmp_rel32(c);
    patch_rel32_here(c, inline);
    lea_rm(c, RSI, RAX, 16);
    patch_rel32_here(c, data_ready);

    mov_rr(c, RDI, RBX);
    let write_loop = c.len();
    emit_interruptible_syscall(c, 1); // SYS_write
    let write_failed = emit_jcc_rel32(c, 0x8E); // negative errno or zero progress
    add_rr(c, RSI, RAX);
    sub_rr(c, RDX, RAX);
    jcc_local(c, 0x85, write_loop);

    patch_rel32_here(c, empty);
    emit_file_close(c);
    test_rr(c, RAX, RAX);
    let close_failed = emit_jcc_rel32(c, 0x88);
    xor_rr(c, RAX, RAX); // Unit
    add_ri32(c, RSP, 8);
    c.push(0xC3);

    patch_rel32_here(c, write_failed);
    emit_file_close(c); // preserve the write error even if cleanup fails
    mov_ri64(c, RDI, write_error);
    let raise_write_error = emit_jmp_rel32(c);
    patch_rel32_here(c, close_failed);
    mov_ri64(c, RDI, close_error);
    patch_rel32_here(c, raise_write_error);
    emit_file_raise(c, open_errors, bad_path, open_error, raise_io, restore);
    entry
}

/// Emit a static boxed String so a fixed diagnostic needs no allocation.
fn emit_boxed_error(c: &mut Vec<u8>, base: u64, message: &str) -> i64 {
    c.resize(c.len().next_multiple_of(16), 0);
    let address = base + c.len() as u64;
    c.extend_from_slice(&ANY_BOX_HEADER.to_le_bytes());
    c.extend_from_slice(&flisp_ir::native_type_tag(&Type::String).to_le_bytes());
    c.extend_from_slice(&(address + 32).to_le_bytes());
    c.extend_from_slice(&[0; 8]); // align the inline String to 16 bytes
    append_string_object(c, message);
    address as i64
}

fn emit_raise_native_trap(c: &mut Vec<u8>, base: u64, allocate: usize, report: usize,
                          box_value: usize, raise: usize) -> usize {
    let zero = emit_boxed_error(c, base, "ArithmeticError: division by zero");
    let overflow = emit_boxed_error(c, base, "ArithmeticError: signed integer division overflow (MIN / -1)");
    let invalid_char = emit_boxed_error(c, base, "ArithmeticError: invalid Unicode scalar");
    let null_ref = emit_boxed_error(
        c,
        base,
        "NullReferenceError: attempted to read uninitialized reference buffer element",
    );
    let [shift_prefix, shift_suffix, bounds_prefix, bounds_infix] = [
        "ArithmeticError: shift count ", " out of range",
        "BoundsError: index ", " out of bounds for length ",
    ].map(|text| {
        let address = (base + c.len() as u64) as i64;
        c.extend_from_slice(text.as_bytes());
        (address, text.len() as i32)
    });
    let prepend = |c: &mut Vec<u8>, (address, bytes): (i64, i32)| {
        add_ri32(c, R8, -bytes);
        mov_rr(c, RDI, R8);
        mov_ri64(c, RSI, address);
        mov_ri64(c, RCX, i64::from(bytes));
        c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    };
    let entry = c.len();
    for (trap, address) in [
        (NativeTrapCode::DivByZero, zero),
        (NativeTrapCode::SignedOverflow, overflow),
        (NativeTrapCode::InvalidUnicodeScalar, invalid_char),
        (NativeTrapCode::NullReference, null_ref),
    ] {
        cmp_ri32(c, RDI, trap as i32);
        let next = emit_jcc_rel32(c, 0x85);
        mov_ri64(c, RDI, address);
        jmp_local(c, report);
        patch_rel32_here(c, next);
    }

    // RDI = trap, RSI = unsigned index/count, RDX = bounds limit. Format
    // backward in scratch, then copy into one immutable, owned boxed String.
    // At most 85 bytes; conversion costs one division per emitted digit.
    // https://en.cppreference.com/w/cpp/utility/to_chars.html
    mov_abs_lea(c, R8, BSS_DECIMAL_END);
    mov_rr(c, R9, RSI); // preserve detail across string copies and division
    cmp_ri32(c, RDI, NativeTrapCode::ShiftOutOfRange as i32);
    let not_shift = emit_jcc_rel32(c, 0x85);
    prepend(c, shift_suffix);
    mov_rr(c, RAX, R9);
    emit_unsigned_decimal(c);
    prepend(c, shift_prefix);
    let formatted = emit_jmp_rel32(c);
    patch_rel32_here(c, not_shift);
    cmp_ri32(c, RDI, NativeTrapCode::BoundsOutOfRange as i32);
    let not_numeric = emit_jcc_rel32(c, 0x85);
    mov_rr(c, RAX, RDX);
    emit_unsigned_decimal(c);
    prepend(c, bounds_infix);
    mov_rr(c, RAX, R9);
    emit_unsigned_decimal(c);
    prepend(c, bounds_prefix);
    patch_rel32_here(c, formatted);
    mov_abs_lea(c, RSI, BSS_DECIMAL_END);
    sub_rr(c, RSI, R8);
    lea_rm(c, RDI, RSI, 49); // 32-byte box prefix + 16-byte String header + trailing NUL
    call_local(c, allocate); // retains RSI (length) and R8 (scratch begin)
    lea_rm(c, R10, RAX, 32);
    mov_ri64(c, RCX, ANY_BOX_HEADER as i64);
    mov_mr(c, RAX, 0, RCX);
    mov_ri64(c, RCX, flisp_ir::native_type_tag(&Type::String) as i64);
    mov_mr(c, RAX, 8, RCX);
    mov_mr(c, RAX, 16, R10);
    mov_ri64(c, RCX, STRING_HEADER as i64);
    mov_mr(c, R10, 0, RCX);
    mov_mr(c, R10, 8, RSI);
    mov_rr(c, RCX, RSI);
    mov_rr(c, RSI, R8);
    lea_rm(c, RDI, R10, 16);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    mov_rr(c, RDI, RAX);
    jmp_local(c, report);

    patch_rel32_here(c, not_numeric);
    mov_rr(c, RSI, RDI);
    mov_ri64(c, RDI, flisp_ir::native_type_tag(&Type::Int(IntWidth::I64)) as i64);
    call_local(c, box_value);
    mov_rr(c, RDI, RAX);
    jmp_local(c, raise);
    entry
}

/// Open rt_intrinsic's String path in RBX; return fixups for NUL and open errors.
fn emit_file_open(c: &mut Vec<u8>, flags: i64, mode: i64) -> [usize; 2] {
    mov_rm(c, RAX, R14, 0); // path object
    lea_rm(c, RSI, RAX, 16);
    mov_rm(c, RCX, RAX, 8);
    test_rr(c, RCX, RCX);
    let empty_path = emit_jcc_rel32(c, 0x84);
    mov_rr(c, RDI, RSI);
    xor_rr(c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF2, 0xAE]); // cld; repne scasb
    let nul_path = emit_jcc_rel32(c, 0x84);
    patch_rel32_here(c, empty_path);
    mov_ri64(c, RDI, -100); // AT_FDCWD
    mov_ri64(c, RDX, flags);
    mov_ri64(c, R10, mode);
    emit_interruptible_syscall(c, 257); // SYS_openat
    let open_failed = emit_jcc_rel32(c, 0x88);
    mov_rr(c, RBX, RAX); // fd
    [nul_path, open_failed]
}

/// Raise the boxed error in RDI, or select an error for either open fixup.
fn emit_file_raise(
    c: &mut Vec<u8>, [nul_path, open_failed]: [usize; 2],
    bad_path: i64, open_error: i64, raise_io: usize, restore: usize,
) {
    let raise_ready = emit_jmp_rel32(c);
    patch_rel32_here(c, nul_path);
    mov_ri64(c, RDI, bad_path);
    let raise_bad_path = emit_jmp_rel32(c);
    patch_rel32_here(c, open_failed);
    mov_ri64(c, RDI, open_error);
    patch_rel32_here(c, raise_ready);
    patch_rel32_here(c, raise_bad_path);
    call_local(c, raise_io);
    mov_rr(c, R11, RAX);
    jmp_local(c, restore);
}

fn emit_file_close(c: &mut Vec<u8>) {
    mov_rr(c, RDI, RBX);
    emit_syscall(c, 3); // SYS_close
}

fn emit_syscall(c: &mut Vec<u8>, nr: i64) {
    mov_ri64(c, RAX, nr);
    c.extend_from_slice(&[0x0F, 0x05]);
}

/// Retry -EINTR, with the syscall args untouched, then set flags from RAX.
fn emit_interruptible_syscall(c: &mut Vec<u8>, nr: i64) {
    let retry = c.len();
    emit_syscall(c, nr);
    cmp_ri32(c, RAX, -4); // EINTR
    let interrupted = emit_jcc_rel32(c, 0x84);
    patch_rel32(c, interrupted, retry);
    test_rr(c, RAX, RAX);
}

fn emit_linux_newline(c: &mut Vec<u8>, fd: i64) {
    mov_ri64(c, RAX, i64::from(b'\n'));
    mov_abs_store(c, BSS_RUNTIME_SCRATCH, RAX);
    mov_ri64(c, RDI, fd);
    mov_abs_lea(c, RSI, BSS_RUNTIME_SCRATCH);
    mov_ri64(c, RDX, 1);
    emit_syscall(c, 1); // SYS_write
}

/// Validate the bytes in [RSI, RDX), returning 1 for strict UTF-8.
pub(crate) fn emit_validate_utf8(c: &mut Vec<u8>) -> usize {
    let invalid = c.len();
    xor_rr(c, RAX, RAX);
    c.push(0xC3);
    let entry = c.len();
    mov_ri64(c, R10, 0x8080_8080_8080_8080u64 as i64);
    lea_rm(c, R11, RDX, -8); // last address from which a word load is safe
    let next_char = c.len();
    cmp_rr(c, RSI, R11);
    let short = emit_jcc_rel32(c, 0x87);
    mov_rm(c, RAX, RSI, 0);
    test_rr(c, RAX, R10);
    let not_ascii = emit_jcc_rel32(c, 0x85);
    add_ri32(c, RSI, 8);
    jmp_local(c, next_char);
    patch_rel32_here(c, short);
    patch_rel32_here(c, not_ascii);
    cmp_rr(c, RSI, RDX);
    let valid = emit_jcc_rel32(c, 0x84);
    movzx_byte(c, R8, RSI, 0);
    add_ri32(c, RSI, 1);
    cmp_ri32(c, R8, 0x80);
    let ascii = emit_jcc_rel32(c, 0x82);
    patch_rel32(c, ascii, next_char);
    cmp_ri32(c, R8, 0xC2);
    jcc_local(c, 0x82, invalid); // reject stray tails and C0/C1
    cmp_ri32(c, R8, 0xDF);
    let two = emit_jcc_rel32(c, 0x86);
    cmp_ri32(c, R8, 0xEF);
    let three = emit_jcc_rel32(c, 0x86);
    cmp_ri32(c, R8, 0xF4);
    jcc_local(c, 0x87, invalid);
    mov_ri64(c, RCX, 3);
    let four_ready = emit_jmp_rel32(c);
    patch_rel32_here(c, three);
    mov_ri64(c, RCX, 2);
    let three_ready = emit_jmp_rel32(c);
    patch_rel32_here(c, two);
    mov_ri64(c, RCX, 1);
    patch_rel32_here(c, four_ready);
    patch_rel32_here(c, three_ready);
    mov_rr(c, RAX, RDX);
    sub_rr(c, RAX, RSI);
    cmp_rr(c, RAX, RCX);
    jcc_local(c, 0x82, invalid); // truncated char
    movzx_byte(c, R9, RSI, 0);
    // RFC 3629 §4: bounds for the second byte of special sequences.
    for (lead, bound, outside) in [(0xE0, 0xA0, 0x82), (0xED, 0x9F, 0x87), (0xF0, 0x90, 0x82), (0xF4, 0x8F, 0x87)] {
        cmp_ri32(c, R8, lead);
        let other = emit_jcc_rel32(c, 0x85);
        cmp_ri32(c, R9, bound);
        jcc_local(c, outside, invalid);
        patch_rel32_here(c, other);
    }
    let tail = c.len();
    cmp_ri32(c, R9, 0x80);
    jcc_local(c, 0x82, invalid);
    cmp_ri32(c, R9, 0xBF);
    jcc_local(c, 0x87, invalid);
    add_ri32(c, RSI, 1);
    add_ri32(c, RCX, -1);
    let char_done = emit_jcc_rel32(c, 0x84);
    patch_rel32(c, char_done, next_char);
    movzx_byte(c, R9, RSI, 0);
    jmp_local(c, tail);
    patch_rel32_here(c, valid);
    mov_ri64(c, RAX, 1);
    c.push(0xC3);
    entry
}

/// WHATWG / Unicode §3.9 maximal-subpart U+FFFD lossy UTF-8 decoder (leaf helper).
/// Inputs: `RSI = src_ptr`, `RDX = src_end`, `RDI = dst_ptr` (0 for measure-only pass).
/// Outputs: `RAX = output_byte_len`, `RDX = any_replacement (0 or 1)`, `RDI = dst_end` (if `RDI != 0`).
/// Preserves `RBX`, `RBP`, `R12..R15`.
pub(crate) fn emit_utf8_lossy_x86_64(c: &mut Vec<u8>) -> usize {
    let entry = c.len();
    c.push(0x53); // push rbx
    xor_rr(c, RAX, RAX); // out_len = 0
    xor_rr(c, RBX, RBX); // any_bad = 0

    let loop_top = c.len();
    cmp_rr(c, RSI, RDX);
    let done = emit_jcc_rel32(c, 0x83); // jae done
    movzx_byte(c, R8, RSI, 0); // b0
    cmp_ri32(c, R8, 0x80);
    let non_ascii = emit_jcc_rel32(c, 0x83); // jae non_ascii
    test_rr(c, RDI, RDI);
    let skip_w1 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x44, 0x88, 0x07]); // mov [rdi], r8b
    add_ri32(c, RDI, 1);
    patch_rel32_here(c, skip_w1);
    add_ri32(c, RAX, 1);
    add_ri32(c, RSI, 1);
    jmp_local(c, loop_top);

    patch_rel32_here(c, non_ascii);
    mov_rr(c, RCX, RDX);
    sub_rr(c, RCX, RSI); // remaining >= 1
    let mut bad1_jmps = Vec::new();
    let mut bad2_jmps = Vec::new();
    let mut bad3_jmps = Vec::new();

    // 2-byte: 0xC2..=0xDF
    cmp_ri32(c, R8, 0xC2);
    bad1_jmps.push(emit_jcc_rel32(c, 0x82));
    cmp_ri32(c, R8, 0xDF);
    let check3 = emit_jcc_rel32(c, 0x87);
    cmp_ri32(c, RCX, 2);
    bad1_jmps.push(emit_jcc_rel32(c, 0x82));
    movzx_byte(c, R9, RSI, 1);
    mov_rr(c, R10, R9);
    and_ri32(c, R10, 0xC0);
    cmp_ri32(c, R10, 0x80);
    bad1_jmps.push(emit_jcc_rel32(c, 0x85));
    test_rr(c, RDI, RDI);
    let skip_w2 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x44, 0x88, 0x07, 0x44, 0x88, 0x4F, 1]); // mov [rdi], r8b; mov [rdi+1], r9b
    add_ri32(c, RDI, 2);
    patch_rel32_here(c, skip_w2);
    add_ri32(c, RAX, 2);
    add_ri32(c, RSI, 2);
    jmp_local(c, loop_top);

    // 3-byte: 0xE0..=0xEF
    patch_rel32_here(c, check3);
    cmp_ri32(c, R8, 0xEF);
    let check4 = emit_jcc_rel32(c, 0x87);
    cmp_ri32(c, RCX, 2);
    bad1_jmps.push(emit_jcc_rel32(c, 0x82));
    movzx_byte(c, R9, RSI, 1);
    mov_rr(c, R10, R9);
    and_ri32(c, R10, 0xC0);
    cmp_ri32(c, R10, 0x80);
    bad1_jmps.push(emit_jcc_rel32(c, 0x85));
    cmp_ri32(c, R8, 0xE0);
    let not_e0 = emit_jcc_rel32(c, 0x85);
    cmp_ri32(c, R9, 0xA0);
    bad1_jmps.push(emit_jcc_rel32(c, 0x82));
    patch_rel32_here(c, not_e0);
    cmp_ri32(c, R8, 0xED);
    let not_ed = emit_jcc_rel32(c, 0x85);
    cmp_ri32(c, R9, 0xA0);
    bad1_jmps.push(emit_jcc_rel32(c, 0x83));
    patch_rel32_here(c, not_ed);
    cmp_ri32(c, RCX, 3);
    bad2_jmps.push(emit_jcc_rel32(c, 0x82));
    movzx_byte(c, R10, RSI, 2);
    mov_rr(c, R11, R10);
    and_ri32(c, R11, 0xC0);
    cmp_ri32(c, R11, 0x80);
    bad2_jmps.push(emit_jcc_rel32(c, 0x85));
    test_rr(c, RDI, RDI);
    let skip_w3 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x44, 0x88, 0x07, 0x44, 0x88, 0x4F, 1, 0x44, 0x88, 0x57, 2]);
    add_ri32(c, RDI, 3);
    patch_rel32_here(c, skip_w3);
    add_ri32(c, RAX, 3);
    add_ri32(c, RSI, 3);
    jmp_local(c, loop_top);

    // 4-byte: 0xF0..=0xF4
    patch_rel32_here(c, check4);
    cmp_ri32(c, R8, 0xF4);
    bad1_jmps.push(emit_jcc_rel32(c, 0x87));
    cmp_ri32(c, RCX, 2);
    bad1_jmps.push(emit_jcc_rel32(c, 0x82));
    movzx_byte(c, R9, RSI, 1);
    mov_rr(c, R10, R9);
    and_ri32(c, R10, 0xC0);
    cmp_ri32(c, R10, 0x80);
    bad1_jmps.push(emit_jcc_rel32(c, 0x85));
    cmp_ri32(c, R8, 0xF0);
    let not_f0 = emit_jcc_rel32(c, 0x85);
    cmp_ri32(c, R9, 0x90);
    bad1_jmps.push(emit_jcc_rel32(c, 0x82));
    patch_rel32_here(c, not_f0);
    cmp_ri32(c, R8, 0xF4);
    let not_f4 = emit_jcc_rel32(c, 0x85);
    cmp_ri32(c, R9, 0x90);
    bad1_jmps.push(emit_jcc_rel32(c, 0x83));
    patch_rel32_here(c, not_f4);
    cmp_ri32(c, RCX, 3);
    bad2_jmps.push(emit_jcc_rel32(c, 0x82));
    movzx_byte(c, R10, RSI, 2);
    mov_rr(c, R11, R10);
    and_ri32(c, R11, 0xC0);
    cmp_ri32(c, R11, 0x80);
    bad2_jmps.push(emit_jcc_rel32(c, 0x85));
    cmp_ri32(c, RCX, 4);
    bad3_jmps.push(emit_jcc_rel32(c, 0x82));
    movzx_byte(c, R11, RSI, 3);
    mov_rr(c, RCX, R11);
    and_ri32(c, RCX, 0xC0);
    cmp_ri32(c, RCX, 0x80);
    bad3_jmps.push(emit_jcc_rel32(c, 0x85));
    test_rr(c, RDI, RDI);
    let skip_w4 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x44, 0x88, 0x07, 0x44, 0x88, 0x4F, 1, 0x44, 0x88, 0x57, 2, 0x44, 0x88, 0x5F, 3]);
    add_ri32(c, RDI, 4);
    patch_rel32_here(c, skip_w4);
    add_ri32(c, RAX, 4);
    add_ri32(c, RSI, 4);
    jmp_local(c, loop_top);

    for j in bad3_jmps { patch_rel32_here(c, j); }
    add_ri32(c, RSI, 3);
    let to_fffd3 = emit_jmp_rel32(c);

    for j in bad2_jmps { patch_rel32_here(c, j); }
    add_ri32(c, RSI, 2);
    let to_fffd2 = emit_jmp_rel32(c);

    for j in bad1_jmps { patch_rel32_here(c, j); }
    add_ri32(c, RSI, 1);

    patch_rel32_here(c, to_fffd3);
    patch_rel32_here(c, to_fffd2);
    mov_ri64(c, RBX, 1);
    test_rr(c, RDI, RDI);
    let skip_wf = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0xC6, 0x07, 0xEF, 0xC6, 0x47, 1, 0xBF, 0xC6, 0x47, 2, 0xBD]);
    add_ri32(c, RDI, 3);
    patch_rel32_here(c, skip_wf);
    add_ri32(c, RAX, 3);
    jmp_local(c, loop_top);

    patch_rel32_here(c, done);
    mov_rr(c, RDX, RBX);
    c.push(0x5B); // pop rbx
    c.push(0xC3);
    entry
}

/// Format the integer selected by the native type tag in R15 and write it with `SYS_write`.
fn emit_write_integer_linux(c: &mut Vec<u8>, val_reg: u8, fd: i64) {
    // R8 = end of decimal scratch, R9 = magnitude, R10 = is_neg.
    mov_rr(c, R9, val_reg);
    xor_rr(c, R10, R10);
    let unsigned_min = flisp_ir::native_type_tag(&Type::Int(IntWidth::U8)) as i32;
    cmp_ri32(c, R15, unsigned_min);
    let unsigned = emit_jcc_rel32(c, 0x83); // jae .pos (only integer tags reach here)
    // test r9, r9; jns .pos
    c.extend_from_slice(&[0x4D, 0x85, 0xC9, 0x79, 0x06]);
    c.extend_from_slice(&[0x49, 0xF7, 0xD9]); // neg r9
    c.extend_from_slice(&[0x41, 0xB2, 0x01]); // mov r10b, 1
    patch_rel32_here(c, unsigned);
    mov_abs_lea(c, R8, BSS_DECIMAL_END);
    mov_rr(c, RAX, R9);
    emit_unsigned_decimal(c);
    // If negative, prepend '-'
    c.extend_from_slice(&[0x4D, 0x85, 0xD2, 0x74, 0x07]); // test r10, r10; jz +7
    c.extend_from_slice(&[0x49, 0xFF, 0xC8]); // dec r8
    c.extend_from_slice(&[0x41, 0xC6, 0x00, b'-']); // mov byte ptr [r8], '-'
    // SYS_write(fd, r8, BSS_DECIMAL_END - r8)
    mov_abs_lea(c, RDX, BSS_DECIMAL_END);
    sub_rr(c, RDX, R8);
    mov_rr(c, RSI, R8);
    mov_ri64(c, RDI, fd);
    mov_ri64(c, RAX, 1); // SYS_write
    c.extend_from_slice(&[0x0F, 0x05]);
}

/// Write RAX as unsigned decimal backward from R8; leave R8 at the first digit.
pub(crate) fn emit_unsigned_decimal(c: &mut Vec<u8>) {
    mov_ri64(c, RCX, 10);
    let digit = c.len();
    xor_rr(c, RDX, RDX);
    c.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx
    c.extend_from_slice(&[0x80, 0xC2, b'0']); // add dl, '0'
    c.extend_from_slice(&[0x49, 0xFF, 0xC8, 0x41, 0x88, 0x10]); // dec r8; mov [r8], dl
    test_rr(c, RAX, RAX);
    jcc_local(c, 0x85, digit);
}

/// Allocate `[header | var_len | prefix? | fields... | bitmap...]`.
/// `rdi = header, rsi = n, rdx = bitmap_ptr, rcx = fields_ptr, r8 = prefix,
/// r9 = prefix words (0 or 1)`. The private bump allocator preserves rsi–r9 inputs.
fn emit_alloc_aggregate(c: &mut Vec<u8>, bump_alloc_off: usize) {
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55]); // push rbx, r12, r13
    mov_rr(c, RBX, RDI); // header
    mov_rr(c, R12, RSI);
    // native_bitmap_words(n) = (n + 63) / 64; n comes from the compiled operand count.
    c.extend_from_slice(&[0x49, 0x83, 0xC4, 63, 0x49, 0xC1, 0xEC, 6]); // add r12, 63; shr r12, 6
    mov_rr(c, R13, RSI);
    add_rr(c, R13, R12);
    add_rr(c, R13, R9); // var_len
    mov_rr(c, RDI, R13);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3, 0x48, 0x83, 0xC7, 16]); // 16 + var_len * 8
    call_local(c, bump_alloc_off);

    mov_mr(c, RAX, 0, RBX);
    mov_mr(c, RAX, 8, R13);
    c.extend_from_slice(&[0x48, 0x8D, 0x78, 16]); // lea rdi, [rax + 16]
    c.extend_from_slice(&[0x4D, 0x85, 0xC9]); // test r9, r9
    let no_prefix = emit_jcc_rel32(c, 0x84); // jz
    mov_mr(c, RDI, 0, R8);
    c.extend_from_slice(&[0x48, 0x83, 0xC7, 8]); // add rdi, 8
    patch_rel32_here(c, no_prefix);

    c.extend_from_slice(&[0x48, 0x87, 0xCE]); // xchg rsi, rcx: source fields and field count
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // cld; rep movsq
    mov_rr(c, RSI, RDX);
    c.extend_from_slice(&[0x48, 0x85, 0xF6]); // test rsi, rsi
    let no_bitmap = emit_jcc_rel32(c, 0x84); // jz
    mov_rr(c, RCX, R12);
    c.extend_from_slice(&[0xF3, 0x48, 0xA5]); // rep movsq: append bitmap words
    patch_rel32_here(c, no_bitmap);
    c.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]); // pop r13, r12, rbx; ret
}

// Map RSI zero-filled bytes. Linux raw syscalls return negative errno on
// failure. Test it before the caller uses the address. mmap(2) rounds up to
// pages and guarantees fresh anonymous pages are zero without a fill loop.
// https://man7.org/linux/man-pages/man2/mmap.2.html
fn emit_anon_mmap(code: &mut Vec<u8>) -> usize {
    mov_ri64(code, RAX, 9); // SYS_mmap
    xor_rr(code, RDI, RDI); // let Linux choose the address
    mov_ri64(code, RDX, 3); // PROT_READ | PROT_WRITE
    mov_ri64(code, R10, 0x22); // MAP_PRIVATE | MAP_ANONYMOUS
    mov_ri64(code, R8, -1);
    xor_rr(code, R9, R9);
    code.extend_from_slice(&[0x0F, 0x05, 0x48, 0x85, 0xC0]); // syscall; test rax, rax
    emit_jcc_rel32(code, 0x88) // js
}

// Set ZF when the boxed tag meets the expected identity and effect bound.
// `diff` enters with the actual tag; `expected` is preserved.
pub(crate) fn emit_native_tag_difference(c: &mut Vec<u8>, diff: u8, expected: u8, scratch: u8) {
    xor_rr(c, diff, expected);
    rex(c, true, 0, expected);
    c.extend_from_slice(&[0x0F, 0xBA, 0xE0 | (expected & 7), flisp_ir::NATIVE_FN_TAG_BIT]);
    let ordinary = emit_jcc_rel32(c, 0x83); // jnc
    rex(c, false, scratch, expected);
    c.extend_from_slice(&[0x0F, 0xB7, 0xC0 | ((scratch & 7) << 3) | (expected & 7)]);
    rex(c, true, 0, scratch);
    c.extend_from_slice(&[0xF7, 0xD0 | (scratch & 7)]); // not scratch
    rex(c, true, scratch, diff);
    c.extend_from_slice(&[0x21, 0xC0 | ((scratch & 7) << 3) | (diff & 7)]); // and diff, scratch
    patch_rel32_here(c, ordinary);
    rex(c, true, diff, diff);
    c.extend_from_slice(&[0x85, 0xC0 | ((diff & 7) << 3) | (diff & 7)]); // test diff, diff
}


/// RAX receives `len * stride + overhead`, after two unsigned overflow checks.
pub(crate) fn emit_checked_var_size(code: &mut Vec<u8>, len: u8, stride: u8, overhead: u8, failure: usize) {
    mov_rr(code, RAX, len);
    rex(code, true, 0, stride);
    code.extend_from_slice(&[0xF7, 0xE0 | (stride & 7)]); // mul stride -> rdx:rax
    let product = emit_jcc_rel32(code, 0x82); // jc
    code.extend_from_slice(&[0x48, 0x83, 0xC0, overhead]); // add rax, overhead
    let sum = emit_jcc_rel32(code, 0x82); // jc
    patch_rel32(code, product, failure);
    patch_rel32(code, sum, failure);
}

// ---- Minimal x86-64 helpers ----

fn align_up(v: usize, a: usize) -> usize {
    (v + a - 1) & !(a - 1)
}

pub(crate) fn rex(c: &mut Vec<u8>, w: bool, reg: u8, rm: u8) {
    let mut r = 0x40u8;
    if w {
        r |= 0x08;
    }
    if reg >= 8 {
        r |= 0x04;
    }
    if rm >= 8 {
        r |= 0x01;
    }
    if r != 0x40 {
        c.push(r);
    }
}

pub(crate) fn mov_rr(c: &mut Vec<u8>, dst: u8, src: u8) {
    if dst == src {
        return;
    }
    rex(c, true, src, dst);
    c.extend_from_slice(&[0x89, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

pub(crate) fn xor_rr(c: &mut Vec<u8>, dst: u8, src: u8) {
    rex(c, true, src, dst);
    c.extend_from_slice(&[0x31, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

pub(crate) fn add_rr(c: &mut Vec<u8>, dst: u8, src: u8) {
    rex(c, true, src, dst);
    c.extend_from_slice(&[0x01, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

pub(crate) fn sub_rr(c: &mut Vec<u8>, dst: u8, src: u8) {
    rex(c, true, src, dst);
    c.extend_from_slice(&[0x29, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

pub(crate) fn test_rr(c: &mut Vec<u8>, lhs: u8, rhs: u8) {
    rex(c, true, rhs, lhs);
    c.extend_from_slice(&[0x85, 0xC0 | ((rhs & 7) << 3) | (lhs & 7)]);
}

pub(crate) fn cmp_rr(c: &mut Vec<u8>, lhs: u8, rhs: u8) {
    rex(c, true, rhs, lhs);
    c.extend_from_slice(&[0x39, 0xC0 | ((rhs & 7) << 3) | (lhs & 7)]);
}

pub(crate) fn add_ri32(c: &mut Vec<u8>, dst: u8, imm: i32) {
    rex(c, true, 0, dst);
    if let Ok(short) = i8::try_from(imm) {
        c.extend_from_slice(&[0x83, 0xC0 | (dst & 7), short as u8]);
    } else {
        c.extend_from_slice(&[0x81, 0xC0 | (dst & 7)]);
        c.extend_from_slice(&imm.to_le_bytes());
    }
}

pub(crate) fn and_ri32(c: &mut Vec<u8>, dst: u8, imm: i32) {
    rex(c, true, 0, dst);
    c.extend_from_slice(&[0x81, 0xE0 | (dst & 7)]);
    c.extend_from_slice(&imm.to_le_bytes());
}

pub(crate) fn lea_rm(c: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    rex(c, true, dst, base);
    c.push(0x8D);
    modrm_disp(c, dst & 7, base, disp);
}

pub(crate) fn movzx_byte(c: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    rex(c, false, dst, base);
    c.extend_from_slice(&[0x0F, 0xB6]);
    modrm_disp(c, dst & 7, base, disp);
}
pub(crate) fn jcc_local(c: &mut Vec<u8>, cc: u8, target: usize) {
    let jump = emit_jcc_rel32(c, cc);
    patch_rel32(c, jump, target);
}


pub(crate) fn mov_ri64(c: &mut Vec<u8>, dst: u8, imm: i64) {
    rex(c, true, 0, dst);
    c.push(0xB8 + (dst & 7));
    c.extend_from_slice(&imm.to_le_bytes());
}

pub(crate) fn cmp_ri32(c: &mut Vec<u8>, reg: u8, imm: i32) {
    rex(c, true, 0, reg);
    c.extend_from_slice(&[0x81, 0xF8 | (reg & 7)]);
    c.extend_from_slice(&imm.to_le_bytes());
}

pub(crate) fn mov_rm(c: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    rex(c, true, dst, base);
    c.push(0x8B);
    modrm_disp(c, dst & 7, base, disp);
}

pub(crate) fn mov_mr(c: &mut Vec<u8>, base: u8, disp: i32, src: u8) {
    rex(c, true, src, base);
    c.push(0x89);
    modrm_disp(c, src & 7, base, disp);
}

fn mov_rm32(c: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    let r = u8::from(dst >= 8);
    let b = u8::from(base >= 8);
    if r != 0 || b != 0 {
        c.push(0x40 | (r << 2) | b);
    }
    c.push(0x8B);
    modrm_disp(c, dst & 7, base, disp);
}

fn emit_fs_iso_ptr(c: &mut Vec<u8>, dst: u8) {
    c.push(0x64); // FS prefix
    rex(c, true, dst, 0);
    c.extend_from_slice(&[0x8B, ((dst & 7) << 3) | 4, 0x25]);
    c.extend_from_slice(&0i32.to_le_bytes());
}

fn is_global_bss_linux(addr: u64) -> bool {
    matches!(
        addr,
        BSS_ARGC | BSS_ARGV | BSS_ENVP | BSS_RODATA_STRS | BSS_CHAN_LOCK | BSS_CHAN_EPOCH | BSS_GLOBALS | BSS_RT_TABLE
    )
}

fn mov_abs_lea(c: &mut Vec<u8>, dst: u8, addr: u64) {
    if !is_global_bss_linux(addr)
        && addr >= BSS_VADDR
        && addr < BSS_VADDR + (ISOLATE_STATE_BYTES as u64)
    {
        // Load isolate self-pointer from fs:[0], then add byte offset.
        c.push(0x64); // FS prefix
        rex(c, true, dst, 0);
        c.extend_from_slice(&[0x8B, ((dst & 7) << 3) | 4, 0x25]);
        c.extend_from_slice(&0i32.to_le_bytes());
        let off = (addr - BSS_VADDR) as i32;
        if off != 0 {
            lea_rm(c, dst, dst, off);
        }
        return;
    }
    mov_ri64(c, dst, addr as i64);
}

fn mov_abs_store(c: &mut Vec<u8>, addr: u64, src: u8) {
    if !is_global_bss_linux(addr)
        && addr >= BSS_VADDR
        && addr < BSS_VADDR + (ISOLATE_STATE_BYTES as u64)
    {
        // Single-instruction hardware TLS store: mov qword ptr fs:[off], src
        let off = (addr - BSS_VADDR) as i32;
        c.push(0x64); // FS prefix
        rex(c, true, src, 0);
        c.extend_from_slice(&[0x89, ((src & 7) << 3) | 4, 0x25]);
        c.extend_from_slice(&off.to_le_bytes());
        return;
    }
    let tmp = if src == R11 { R10 } else { R11 };
    mov_ri64(c, tmp, addr as i64);
    mov_mr(c, tmp, 0, src);
}

fn mov_abs_load(c: &mut Vec<u8>, dst: u8, addr: u64) {
    if !is_global_bss_linux(addr)
        && addr >= BSS_VADDR
        && addr < BSS_VADDR + (ISOLATE_STATE_BYTES as u64)
    {
        // Single-instruction hardware TLS load: mov dst, qword ptr fs:[off]
        let off = (addr - BSS_VADDR) as i32;
        c.push(0x64); // FS prefix
        rex(c, true, dst, 0);
        c.extend_from_slice(&[0x8B, ((dst & 7) << 3) | 4, 0x25]);
        c.extend_from_slice(&off.to_le_bytes());
        return;
    }
    mov_ri64(c, dst, addr as i64);
    mov_rm(c, dst, dst, 0);
}

fn modrm_disp(c: &mut Vec<u8>, reg: u8, base: u8, disp: i32) {
    let rm = base & 7;
    if disp == 0 && rm != 5 {
        c.push((reg << 3) | rm);
        if rm == 4 {
            c.push(0x24);
        }
    } else if (-128..=127).contains(&disp) {
        c.push(0x40 | (reg << 3) | rm);
        if rm == 4 {
            c.push(0x24);
        }
        c.push(disp as i8 as u8);
    } else {
        c.push(0x80 | (reg << 3) | rm);
        if rm == 4 {
            c.push(0x24);
        }
        c.extend_from_slice(&disp.to_le_bytes());
    }
}

pub(crate) fn call_local(c: &mut Vec<u8>, target_off: usize) {
    c.push(0xE8);
    let rel = (target_off as i64) - ((c.len() + 4) as i64);
    c.extend_from_slice(&(rel as i32).to_le_bytes());
}

pub(crate) fn jmp_local(c: &mut Vec<u8>, target_off: usize) {
    c.push(0xE9);
    let rel = (target_off as i64) - ((c.len() + 4) as i64);
    c.extend_from_slice(&(rel as i32).to_le_bytes());
}

pub(crate) fn emit_jcc_rel32(c: &mut Vec<u8>, cc: u8) -> usize {
    c.extend_from_slice(&[0x0F, cc]);
    let patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    patch
}

pub(crate) fn emit_jmp_rel32(c: &mut Vec<u8>) -> usize {
    c.push(0xE9);
    let patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    patch
}

pub(crate) fn patch_rel32(c: &mut [u8], patch_off: usize, target_off: usize) {
    let rel = (target_off as i64) - ((patch_off + 4) as i64);
    c[patch_off..patch_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
}

pub(crate) fn patch_rel32_here(c: &mut [u8], patch_off: usize) {
    let target_off = c.len();
    patch_rel32(c, patch_off, target_off);
}

/// Shared x86-64 helper: parses `"a.b.c.d:port"` or `"localhost:port"` into a 16-byte `sockaddr_in`.
/// Calling convention: `rdi = str_ptr`, `rsi = str_len`, `rdx = out_sockaddr_in`.
/// Returns `rax = 1` on success, `0` on parse error. Clobbers `rax, rcx, r8, r9, r10`.
pub(crate) fn emit_parse_ipv4_port_x86_64(c: &mut Vec<u8>) -> usize {
    while c.len() % 16 != 0 {
        c.push(0x90);
    }
    let start = c.len();
    xor_rr(c, RAX, RAX);
    mov_mr(c, RDX, 0, RAX);
    mov_mr(c, RDX, 8, RAX);
    c.extend_from_slice(&[0x66, 0xC7, 0x02, 0x02, 0x00]); // mov word [rdx], 2 (AF_INET)

    // Check "localhost:" prefix
    cmp_ri32(c, RSI, 10);
    let not_lh1 = emit_jcc_rel32(c, 0x82); // jb
    mov_ri64(c, RAX, 0x736f_686c_6163_6f6ci64); // "localhos"
    c.extend_from_slice(&[0x48, 0x3B, 0x07]); // cmp rax, [rdi]
    let not_lh2 = emit_jcc_rel32(c, 0x85);
    c.extend_from_slice(&[0x66, 0x81, 0x7F, 0x08, 0x74, 0x3A]); // cmp word [rdi+8], "t:"
    let not_lh3 = emit_jcc_rel32(c, 0x85);
    c.extend_from_slice(&[0xC7, 0x42, 0x04, 127, 0, 0, 1]); // 127.0.0.1
    mov_ri64(c, RCX, 10);
    let jmp_port = emit_jmp_rel32(c);

    patch_rel32_here(c, not_lh1);
    patch_rel32_here(c, not_lh2);
    patch_rel32_here(c, not_lh3);
    xor_rr(c, R8, R8); // octet index 0..3
    xor_rr(c, RCX, RCX); // byte index
    let mut fail_jumps = Vec::new();

    let octet_loop = c.len();
    xor_rr(c, R9, R9); // value
    xor_rr(c, R10, R10); // digit count
    let digit_loop = c.len();
    cmp_rr(c, RCX, RSI);
    let digit_end1 = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0F]); // movzx eax, byte [rdi + rcx]
    c.extend_from_slice(&[0x2C, 48, 0x3C, 9]); // sub al, '0'; cmp al, 9
    let digit_end2 = emit_jcc_rel32(c, 0x87); // ja
    c.extend_from_slice(&[0x4D, 0x6B, 0xC9, 10]); // imul r9, r9, 10
    c.extend_from_slice(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
    add_rr(c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xFF, 0xC2, 0x48, 0xFF, 0xC1]); // inc r10; inc rcx
    jmp_local(c, digit_loop);

    patch_rel32_here(c, digit_end1);
    patch_rel32_here(c, digit_end2);
    test_rr(c, R10, R10);
    fail_jumps.push(emit_jcc_rel32(c, 0x84));
    cmp_ri32(c, R9, 255);
    fail_jumps.push(emit_jcc_rel32(c, 0x87));
    c.extend_from_slice(&[0x46, 0x88, 0x4C, 0x02, 0x04]); // mov byte [rdx + r8 + 4], r9b
    cmp_rr(c, RCX, RSI);
    fail_jumps.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0F]); // movzx eax, byte [rdi + rcx]
    cmp_ri32(c, R8, 3);
    let expect_colon = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, 46]); // cmp al, '.'
    fail_jumps.push(emit_jcc_rel32(c, 0x85));
    c.extend_from_slice(&[0x48, 0xFF, 0xC1, 0x49, 0xFF, 0xC0]); // inc rcx; inc r8
    jmp_local(c, octet_loop);

    patch_rel32_here(c, expect_colon);
    c.extend_from_slice(&[0x3C, 58]); // cmp al, ':'
    fail_jumps.push(emit_jcc_rel32(c, 0x85));
    c.extend_from_slice(&[0x48, 0xFF, 0xC1]); // inc rcx

    patch_rel32_here(c, jmp_port);
    xor_rr(c, R9, R9);
    xor_rr(c, R10, R10);
    let port_loop = c.len();
    cmp_rr(c, RCX, RSI);
    let port_end = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0F]);
    c.extend_from_slice(&[0x2C, 48, 0x3C, 9]);
    fail_jumps.push(emit_jcc_rel32(c, 0x87));
    c.extend_from_slice(&[0x4D, 0x6B, 0xC9, 10]);
    c.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    add_rr(c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xFF, 0xC2, 0x48, 0xFF, 0xC1]);
    jmp_local(c, port_loop);

    patch_rel32_here(c, port_end);
    test_rr(c, R10, R10);
    fail_jumps.push(emit_jcc_rel32(c, 0x84));
    cmp_ri32(c, R9, 65535);
    fail_jumps.push(emit_jcc_rel32(c, 0x87));
    mov_rr(c, RAX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE8, 8]); // shr rax, 8
    c.extend_from_slice(&[0x88, 0x42, 2]); // mov byte [rdx + 2], al (port hi)
    c.extend_from_slice(&[0x44, 0x88, 0x4A, 3]); // mov byte [rdx + 3], r9b (port lo)
    mov_ri64(c, RAX, 1);
    c.push(0xC3);

    let fail_off = c.len();
    for jp in fail_jumps {
        patch_rel32(c, jp, fail_off);
    }
    xor_rr(c, RAX, RAX);
    c.push(0xC3);
    start
}

/// Pure zero-libc recursive file/directory delete helper on Linux x86-64:
/// `rm_dir_at(rdi = dirfd, rsi = rel_path_cstr) -> rax (0 on ok, negative errno on error)`.
fn emit_linux_rm_dir_at_x86_64(c: &mut Vec<u8>) -> usize {
    while c.len() % 16 != 0 {
        c.push(0x90);
    }
    let start = c.len();
    // Try SYS_unlinkat(dirfd, path, 0) first (fast path for regular files).
    xor_rr(c, RDX, RDX);
    emit_syscall(c, 263); // SYS_unlinkat
    test_rr(c, RAX, RAX);
    let ok_fast = emit_jcc_rel32(c, 0x89); // jns
    // Only recurse on -EISDIR (-21); any other error returns immediately.
    cmp_ri32(c, RAX, -21);
    let not_dir = emit_jcc_rel32(c, 0x85);
    // Prologue: push rbx, r12, r13, r14, r15 (5 pushes -> RSP%16==0); sub rsp, 2048
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    c.extend_from_slice(&[0x48, 0x81, 0xEC]);
    c.extend_from_slice(&2048u32.to_le_bytes());
    mov_rr(c, R12, RDI); // dirfd
    mov_rr(c, R13, RSI); // path
    // openat(dirfd, path, O_RDONLY | O_DIRECTORY (0x10000), 0)
    mov_ri64(c, RDX, 0x10000);
    xor_rr(c, R10, R10);
    emit_syscall(c, 257); // SYS_openat
    test_rr(c, RAX, RAX);
    let open_fail = emit_jcc_rel32(c, 0x88); // js
    mov_rr(c, RBX, RAX); // fd
    let gd_loop = c.len();
    mov_rr(c, RDI, RBX);
    mov_rr(c, RSI, RSP);
    mov_ri64(c, RDX, 2048);
    emit_syscall(c, 217); // SYS_getdents64
    cmp_ri32(c, RAX, 0);
    let gd_done = emit_jcc_rel32(c, 0x8E); // jle
    mov_rr(c, R14, RAX); // nread
    xor_rr(c, R15, R15); // off = 0
    let ent_loop = c.len();
    cmp_rr(c, R15, R14);
    let ent_done = emit_jcc_rel32(c, 0x83); // jae
    // d_reclen = *(u16*)(rsp + r15 + 16), d_name = rsp + r15 + 19
    lea_rm(c, RSI, RSP, 19);
    add_rr(c, RSI, R15);
    // Skip "." and ".."
    c.extend_from_slice(&[0x0F, 0xB6, 0x06]); // al = d_name[0]
    c.extend_from_slice(&[0x3C, b'.']);
    let not_d1 = emit_jcc_rel32(c, 0x85);
    c.extend_from_slice(&[0x0F, 0xB6, 0x46, 1]);
    c.extend_from_slice(&[0x84, 0xC0]);
    let skip_d1 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'.']);
    let not_d2 = emit_jcc_rel32(c, 0x85);
    c.extend_from_slice(&[0x0F, 0xB6, 0x46, 2]);
    c.extend_from_slice(&[0x84, 0xC0]);
    let skip_d2 = emit_jcc_rel32(c, 0x84);
    patch_rel32_here(c, not_d1);
    patch_rel32_here(c, not_d2);
    mov_rr(c, RDI, RBX);
    call_local(c, start); // recurse rm_dir_at(fd, d_name)
    patch_rel32_here(c, skip_d1);
    patch_rel32_here(c, skip_d2);
    // Advance r15 += *(u16*)(rsp + r15 + 16)
    lea_rm(c, RAX, RSP, 16);
    add_rr(c, RAX, R15);
    c.extend_from_slice(&[0x0F, 0xB7, 0x00]); // movzx eax, word [rax]
    add_rr(c, R15, RAX);
    jmp_local(c, ent_loop);
    patch_rel32_here(c, ent_done);
    jmp_local(c, gd_loop);
    patch_rel32_here(c, gd_done);
    // close(fd)
    mov_rr(c, RDI, RBX);
    emit_syscall(c, 3); // SYS_close
    // unlinkat(dirfd, path, AT_REMOVEDIR = 0x200)
    mov_rr(c, RDI, R12);
    mov_rr(c, RSI, R13);
    mov_ri64(c, RDX, 0x200);
    emit_syscall(c, 263);
    patch_rel32_here(c, open_fail);
    c.extend_from_slice(&[0x48, 0x81, 0xC4]);
    c.extend_from_slice(&2048u32.to_le_bytes());
    c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B]);
    patch_rel32_here(c, ok_fast);
    patch_rel32_here(c, not_dir);
    c.push(0xC3);
    start
}

/// Pure zero-libc Linux x86-64 address resolver (`rdi=str_ptr`, `rsi=str_len`, `rdx=out_sockaddr` -> `rax=1/0`).
/// Fast-paths `"localhost:port"` and `"a.b.c.d:port"`, then falls back to `/etc/hosts` lookup
/// and an RFC 1035 UDP DNS A-record query to the first IPv4 `nameserver` in `/etc/resolv.conf`.
fn emit_linux_resolve_addr_x86_64(c: &mut Vec<u8>, base_vaddr: u64, parse_ipv4_port_off: usize) -> usize {
    let hosts_path_vaddr = (base_vaddr + c.len() as u64) as i64;
    c.extend_from_slice(b"/etc/hosts\0");
    let resolv_path_vaddr = (base_vaddr + c.len() as u64) as i64;
    c.extend_from_slice(b"/etc/resolv.conf\0");
    let nameserver_kw_vaddr = (base_vaddr + c.len() as u64) as i64;
    c.extend_from_slice(b"nameserver");

    // Local helper: parse dotted-quad IPv4 at `(rdi=ptr, rsi=end_ptr)` into 4 bytes at `[rdx+0..4]`.
    // Returns `rax = new_ptr` (> 0) on success, `0` on failure. Clobbers rcx, r8, r9, r10.
    while c.len() % 16 != 0 {
        c.push(0x90);
    }
    let parse_ipv4_tok_off = c.len();
    xor_rr(c, R8, R8); // octet 0..3
    mov_rr(c, RCX, RDI); // cur
    let mut tok_fails = Vec::new();
    let tok_oct = c.len();
    xor_rr(c, R9, R9); // val
    xor_rr(c, R10, R10); // digits
    let tok_dig = c.len();
    cmp_rr(c, RCX, RSI);
    let tok_d_end1 = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x01]); // movzx eax, byte [rcx]
    c.extend_from_slice(&[0x2C, 48, 0x3C, 9]);
    let tok_d_end2 = emit_jcc_rel32(c, 0x87);
    c.extend_from_slice(&[0x4D, 0x6B, 0xC9, 10]);
    c.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    add_rr(c, R9, RAX);
    add_ri32(c, R10, 1);
    add_ri32(c, RCX, 1);
    jmp_local(c, tok_dig);
    patch_rel32_here(c, tok_d_end1);
    patch_rel32_here(c, tok_d_end2);
    test_rr(c, R10, R10);
    tok_fails.push(emit_jcc_rel32(c, 0x84));
    cmp_ri32(c, R9, 255);
    tok_fails.push(emit_jcc_rel32(c, 0x87));
    c.extend_from_slice(&[0x46, 0x88, 0x0C, 0x02]); // mov [rdx + r8], r9b
    cmp_ri32(c, R8, 3);
    let tok_last = emit_jcc_rel32(c, 0x84);
    cmp_rr(c, RCX, RSI);
    tok_fails.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x0F, 0xB6, 0x01]);
    c.extend_from_slice(&[0x3C, b'.']);
    tok_fails.push(emit_jcc_rel32(c, 0x85));
    add_ri32(c, RCX, 1);
    add_ri32(c, R8, 1);
    jmp_local(c, tok_oct);
    patch_rel32_here(c, tok_last);
    // Must end at end_ptr or whitespace (' ', '\t', '\r', '\n', '#')
    cmp_rr(c, RCX, RSI);
    let tok_ok1 = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x01]);
    c.extend_from_slice(&[0x3C, b' ']);
    let tok_ok2 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\t']);
    let tok_ok3 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\n']);
    let tok_ok4 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\r']);
    let tok_ok5 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'#']);
    tok_fails.push(emit_jcc_rel32(c, 0x85));
    for ok in [tok_ok1, tok_ok2, tok_ok3, tok_ok4, tok_ok5] {
        patch_rel32_here(c, ok);
    }
    mov_rr(c, RAX, RCX);
    c.push(0xC3);
    let tok_fail_off = c.len();
    for f in tok_fails {
        patch_rel32(c, f, tok_fail_off);
    }
    xor_rr(c, RAX, RAX);
    c.push(0xC3);

    while c.len() % 16 != 0 {
        c.push(0x90);
    }
    let start = c.len();
    // Save rdi, rsi, rdx around fast-path check; push rbx, r12, r13, r14, r15 (5 pushes -> RSP%16==0)
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    mov_rr(c, R12, RDI); // str_ptr
    mov_rr(c, R13, RSI); // str_len
    mov_rr(c, R14, RDX); // out_sockaddr
    call_local(c, parse_ipv4_port_off);
    test_rr(c, RAX, RAX);
    let fast_ok = emit_jcc_rel32(c, 0x85);

    // Reserve 5120 bytes on stack:
    // [rsp+0..4096]: file buffer (/etc/hosts then /etc/resolv.conf)
    // [rsp+4096..4608]: DNS query/response packet (512B)
    // [rsp+4608..4624]: ns_sockaddr (16B)
    // [rsp+4624..4632]: pollfd (8B)
    // [rsp+4632..4640]: parsed tmp ipv4 (4B)
    c.extend_from_slice(&[0x48, 0x81, 0xEC]);
    c.extend_from_slice(&5120u32.to_le_bytes());
    let mut slow_fails = Vec::new();

    // Find last ':' in str_ptr[0..str_len]
    mov_rr(c, RCX, R13);
    let colon_lp = c.len();
    test_rr(c, RCX, RCX);
    slow_fails.push(emit_jcc_rel32(c, 0x84));
    add_ri32(c, RCX, -1);
    c.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x04, 0x0C]); // movzx eax, byte [r12 + rcx]
    c.extend_from_slice(&[0x3C, b':']);
    let colon_found = emit_jcc_rel32(c, 0x84);
    jmp_local(c, colon_lp);
    patch_rel32_here(c, colon_found);
    // r15 = host_len = rcx; validate 1 <= host_len <= 253
    mov_rr(c, R15, RCX);
    test_rr(c, R15, R15);
    slow_fails.push(emit_jcc_rel32(c, 0x84));
    cmp_ri32(c, R15, 253);
    slow_fails.push(emit_jcc_rel32(c, 0x87));
    // Parse port from rcx+1..r13
    add_ri32(c, RCX, 1);
    xor_rr(c, R9, R9);
    xor_rr(c, R10, R10);
    let sp_port_lp = c.len();
    cmp_rr(c, RCX, R13);
    let sp_port_done = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x04, 0x0C]);
    c.extend_from_slice(&[0x2C, 48, 0x3C, 9]);
    slow_fails.push(emit_jcc_rel32(c, 0x87));
    c.extend_from_slice(&[0x4D, 0x6B, 0xC9, 10]);
    c.extend_from_slice(&[0x0F, 0xB6, 0xC0]);
    add_rr(c, R9, RAX);
    add_ri32(c, R10, 1);
    add_ri32(c, RCX, 1);
    jmp_local(c, sp_port_lp);
    patch_rel32_here(c, sp_port_done);
    test_rr(c, R10, R10);
    slow_fails.push(emit_jcc_rel32(c, 0x84));
    cmp_ri32(c, R9, 65535);
    slow_fails.push(emit_jcc_rel32(c, 0x87));
    // Initialize out_sockaddr: AF_INET + big-endian port
    xor_rr(c, RAX, RAX);
    mov_mr(c, R14, 0, RAX);
    mov_mr(c, R14, 8, RAX);
    c.extend_from_slice(&[0x41, 0x66, 0xC7, 0x06, 0x02, 0x00]); // mov word [r14], 2
    mov_rr(c, RAX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE8, 8]);
    c.extend_from_slice(&[0x41, 0x88, 0x46, 2]); // [r14+2] = port hi
    c.extend_from_slice(&[0x45, 0x88, 0x4E, 3]); // [r14+3] = port lo

    // ---- Step A: /etc/hosts lookup ----
    mov_ri64(c, RDI, -100);
    mov_ri64(c, RSI, hosts_path_vaddr);
    xor_rr(c, RDX, RDX);
    xor_rr(c, R10, R10);
    emit_syscall(c, 257); // SYS_openat
    test_rr(c, RAX, RAX);
    let hosts_skip = emit_jcc_rel32(c, 0x88); // js
    mov_rr(c, RBX, RAX); // fd
    mov_rr(c, RDI, RBX);
    mov_rr(c, RSI, RSP);
    mov_ri64(c, RDX, 4096);
    emit_syscall(c, 0); // SYS_read
    mov_rr(c, R13, RAX); // bytes read (reuse r13 now that host_len is in r15!)
    mov_rr(c, RDI, RBX);
    emit_syscall(c, 3); // SYS_close
    cmp_ri32(c, R13, 0);
    let hosts_empty = emit_jcc_rel32(c, 0x8E);
    // Scan lines: rbx = cur_ptr, r13 = end_ptr
    mov_rr(c, RBX, RSP);
    add_rr(c, R13, RSP);
    let h_line = c.len();
    cmp_rr(c, RBX, R13);
    let h_eof = emit_jcc_rel32(c, 0x83);
    // Skip spaces & tabs
    let h_ws = c.len();
    cmp_rr(c, RBX, R13);
    let h_eof2 = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x03]); // al = [rbx]
    c.extend_from_slice(&[0x3C, b' ']);
    let h_ws_step1 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\t']);
    let h_ws_done = emit_jcc_rel32(c, 0x85);
    patch_rel32_here(c, h_ws_step1);
    add_ri32(c, RBX, 1);
    jmp_local(c, h_ws);
    patch_rel32_here(c, h_ws_done);
    // Try parsing IPv4 at [rbx..r13] into [rsp+4632]
    mov_rr(c, RDI, RBX);
    mov_rr(c, RSI, R13);
    lea_rm(c, RDX, RSP, 4632);
    call_local(c, parse_ipv4_tok_off);
    test_rr(c, RAX, RAX);
    let h_next_line1 = emit_jcc_rel32(c, 0x84);
    mov_rr(c, RBX, RAX);
    // Scan alias tokens until '\n' or '#' or EOF
    let h_alias_lp = c.len();
    cmp_rr(c, RBX, R13);
    let h_eof3 = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x03]);
    c.extend_from_slice(&[0x3C, b' ']);
    let h_a_ws1 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\t']);
    let h_a_ws2 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\r']);
    let h_a_ws3 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\n']);
    let h_a_nl = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'#']);
    let h_next_line2 = emit_jcc_rel32(c, 0x84);
    // Alias starts at rbx; find its end in rcx
    mov_rr(c, RCX, RBX);
    let h_a_end = c.len();
    cmp_rr(c, RCX, R13);
    let h_a_done1 = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x01]);
    c.extend_from_slice(&[0x3C, b' ']);
    let h_a_done2 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\t']);
    let h_a_done3 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\n']);
    let h_a_done4 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\r']);
    let h_a_done5 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'#']);
    let h_a_done6 = emit_jcc_rel32(c, 0x84);
    add_ri32(c, RCX, 1);
    jmp_local(c, h_a_end);
    for d in [h_a_done1, h_a_done2, h_a_done3, h_a_done4, h_a_done5, h_a_done6] {
        patch_rel32_here(c, d);
    }
    mov_rr(c, RAX, RCX);
    sub_rr(c, RAX, RBX);
    cmp_rr(c, RAX, R15);
    let h_a_ne = emit_jcc_rel32(c, 0x85);
    // Case-insensitive compare [rbx..rcx] vs [r12..r12+r15]
    xor_rr(c, R8, R8);
    let h_cmp_lp = c.len();
    cmp_rr(c, R8, R15);
    let h_matched = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x04, 0x03]); // movzx eax, byte [rbx + r8]
    c.extend_from_slice(&[0x43, 0x0F, 0xB6, 0x14, 0x04]); // movzx edx, byte [r12 + r8]
    // Lowercase ASCII letters: if 'A'..'Z' add 32
    c.extend_from_slice(&[0x3C, b'A']);
    let lc1_skip = emit_jcc_rel32(c, 0x82);
    c.extend_from_slice(&[0x3C, b'Z']);
    let lc1_skip2 = emit_jcc_rel32(c, 0x87);
    c.extend_from_slice(&[0x0C, 0x20]);
    patch_rel32_here(c, lc1_skip);
    patch_rel32_here(c, lc1_skip2);
    c.extend_from_slice(&[0x80, 0xFA, b'A']);
    let lc2_skip = emit_jcc_rel32(c, 0x82);
    c.extend_from_slice(&[0x80, 0xFA, b'Z']);
    let lc2_skip2 = emit_jcc_rel32(c, 0x87);
    c.extend_from_slice(&[0x80, 0xCA, 0x20]);
    patch_rel32_here(c, lc2_skip);
    patch_rel32_here(c, lc2_skip2);
    cmp_rr(c, RAX, RDX);
    let h_a_ne2 = emit_jcc_rel32(c, 0x85);
    add_ri32(c, R8, 1);
    jmp_local(c, h_cmp_lp);
    patch_rel32_here(c, h_matched);
    // Copy 4-byte IPv4 from [rsp+4632] into [r14+4]!
    c.extend_from_slice(&[0x8B, 0x84, 0x24]);
    c.extend_from_slice(&4632u32.to_le_bytes()); // mov eax, [rsp+4632]
    c.extend_from_slice(&[0x41, 0x89, 0x46, 4]); // mov [r14+4], eax
    let slow_ok_hosts = emit_jmp_rel32(c);
    patch_rel32_here(c, h_a_ne);
    patch_rel32_here(c, h_a_ne2);
    mov_rr(c, RBX, RCX);
    jmp_local(c, h_alias_lp);
    patch_rel32_here(c, h_a_ws1);
    patch_rel32_here(c, h_a_ws2);
    patch_rel32_here(c, h_a_ws3);
    add_ri32(c, RBX, 1);
    jmp_local(c, h_alias_lp);
    patch_rel32_here(c, h_a_nl);
    add_ri32(c, RBX, 1);
    jmp_local(c, h_line);
    patch_rel32_here(c, h_next_line1);
    patch_rel32_here(c, h_next_line2);
    let h_skip_nl = c.len();
    cmp_rr(c, RBX, R13);
    let h_eof4 = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x03]);
    add_ri32(c, RBX, 1);
    c.extend_from_slice(&[0x3C, b'\n']);
    let h_found_nl = emit_jcc_rel32(c, 0x84);
    jmp_local(c, h_skip_nl);
    patch_rel32_here(c, h_found_nl);
    jmp_local(c, h_line);
    for e in [hosts_skip, hosts_empty, h_eof, h_eof2, h_eof3, h_eof4] {
        patch_rel32_here(c, e);
    }

    // ---- Step B: RFC 1035 UDP DNS A-record query via /etc/resolv.conf ----
    mov_ri64(c, RDI, -100);
    mov_ri64(c, RSI, resolv_path_vaddr);
    xor_rr(c, RDX, RDX);
    xor_rr(c, R10, R10);
    emit_syscall(c, 257);
    test_rr(c, RAX, RAX);
    slow_fails.push(emit_jcc_rel32(c, 0x88));
    mov_rr(c, RBX, RAX);
    mov_rr(c, RDI, RBX);
    mov_rr(c, RSI, RSP);
    mov_ri64(c, RDX, 4096);
    emit_syscall(c, 0);
    mov_rr(c, R13, RAX);
    mov_rr(c, RDI, RBX);
    emit_syscall(c, 3);
    cmp_ri32(c, R13, 0);
    slow_fails.push(emit_jcc_rel32(c, 0x8E));
    // Find "nameserver <ipv4>" in [rsp..rsp+r13]
    mov_rr(c, RBX, RSP);
    add_rr(c, R13, RSP);
    let r_line = c.len();
    cmp_rr(c, RBX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x83));
    let r_ws = c.len();
    cmp_rr(c, RBX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x0F, 0xB6, 0x03]);
    c.extend_from_slice(&[0x3C, b' ']);
    let r_ws1 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\t']);
    let r_ws_done = emit_jcc_rel32(c, 0x85);
    patch_rel32_here(c, r_ws1);
    add_ri32(c, RBX, 1);
    jmp_local(c, r_ws);
    patch_rel32_here(c, r_ws_done);
    // Check remaining >= 11 and prefix == "nameserver"
    mov_rr(c, RAX, R13);
    sub_rr(c, RAX, RBX);
    cmp_ri32(c, RAX, 11);
    let r_next1 = emit_jcc_rel32(c, 0x82);
    mov_ri64(c, RDI, nameserver_kw_vaddr);
    xor_rr(c, RCX, RCX);
    let r_kw_lp = c.len();
    cmp_ri32(c, RCX, 10);
    let r_kw_ok = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0B]); // [rbx+rcx]
    c.extend_from_slice(&[0x0F, 0xB6, 0x14, 0x0F]); // [rdi+rcx]
    cmp_rr(c, RAX, RDX);
    let r_next2 = emit_jcc_rel32(c, 0x85);
    add_ri32(c, RCX, 1);
    jmp_local(c, r_kw_lp);
    patch_rel32_here(c, r_kw_ok);
    add_ri32(c, RBX, 10);
    c.extend_from_slice(&[0x0F, 0xB6, 0x03]);
    c.extend_from_slice(&[0x3C, b' ']);
    let r_sp_ok1 = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\t']);
    let r_next3 = emit_jcc_rel32(c, 0x85);
    patch_rel32_here(c, r_sp_ok1);
    let r_ws2 = c.len();
    cmp_rr(c, RBX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x0F, 0xB6, 0x03]);
    c.extend_from_slice(&[0x3C, b' ']);
    let r_ws2a = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x3C, b'\t']);
    let r_ws2_done = emit_jcc_rel32(c, 0x85);
    patch_rel32_here(c, r_ws2a);
    add_ri32(c, RBX, 1);
    jmp_local(c, r_ws2);
    patch_rel32_here(c, r_ws2_done);
    // Prepare ns_sockaddr at [rsp+4608]: AF_INET, port 53 (0x00, 0x35), IPv4 at +4
    xor_rr(c, RAX, RAX);
    mov_mr(c, RSP, 4608, RAX);
    mov_mr(c, RSP, 4616, RAX);
    c.extend_from_slice(&[0x66, 0xC7, 0x84, 0x24]);
    c.extend_from_slice(&4608u32.to_le_bytes());
    c.extend_from_slice(&[0x02, 0x00]); // AF_INET
    c.extend_from_slice(&[0x66, 0xC7, 0x84, 0x24]);
    c.extend_from_slice(&4610u32.to_le_bytes());
    c.extend_from_slice(&[0x00, 0x35]); // port 53 big-endian
    mov_rr(c, RDI, RBX);
    mov_rr(c, RSI, R13);
    lea_rm(c, RDX, RSP, 4612);
    call_local(c, parse_ipv4_tok_off);
    test_rr(c, RAX, RAX);
    let ns_found = emit_jcc_rel32(c, 0x85);
    patch_rel32_here(c, r_next1);
    patch_rel32_here(c, r_next2);
    patch_rel32_here(c, r_next3);
    let r_skip_nl = c.len();
    cmp_rr(c, RBX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x0F, 0xB6, 0x03]);
    add_ri32(c, RBX, 1);
    c.extend_from_slice(&[0x3C, b'\n']);
    let r_nl_done = emit_jcc_rel32(c, 0x84);
    jmp_local(c, r_skip_nl);
    patch_rel32_here(c, r_nl_done);
    jmp_local(c, r_line);

    // Build RFC 1035 DNS A-record query packet at [rsp+4096]
    patch_rel32_here(c, ns_found);
    lea_rm(c, RDI, RSP, 4096);
    xor_rr(c, RAX, RAX);
    mov_mr(c, RDI, 0, RAX);
    mov_mr(c, RDI, 8, RAX);
    // ID=0x4B4C, Flags=0x0100 (RD=1), QDCOUNT=0x0001
    c.extend_from_slice(&[0xC7, 0x07, 0x4B, 0x4C, 0x01, 0x00]); // [rdi+0..4]
    c.extend_from_slice(&[0x66, 0xC7, 0x47, 4, 0x00, 0x01]); // QDCOUNT=1
    // Encode QNAME labels from host [r12..r12+r15] starting at r8 = 12
    mov_ri64(c, R8, 12);
    xor_rr(c, RCX, RCX); // src idx
    let qn_seg = c.len();
    cmp_rr(c, RCX, R15);
    let qn_done = emit_jcc_rel32(c, 0x83);
    mov_rr(c, R9, R8); // len_byte_pos
    add_ri32(c, R8, 1);
    xor_rr(c, R10, R10); // seg_len
    let qn_ch = c.len();
    cmp_rr(c, RCX, R15);
    let qn_ch_end = emit_jcc_rel32(c, 0x83);
    c.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x04, 0x0C]); // [r12+rcx]
    c.extend_from_slice(&[0x3C, b'.']);
    let qn_dot = emit_jcc_rel32(c, 0x84);
    cmp_ri32(c, R10, 63);
    slow_fails.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x42, 0x88, 0x04, 0x07]); // [rdi + r8] = al
    add_ri32(c, R8, 1);
    add_ri32(c, R10, 1);
    add_ri32(c, RCX, 1);
    jmp_local(c, qn_ch);
    patch_rel32_here(c, qn_dot);
    add_ri32(c, RCX, 1);
    patch_rel32_here(c, qn_ch_end);
    test_rr(c, R10, R10);
    slow_fails.push(emit_jcc_rel32(c, 0x84));
    c.extend_from_slice(&[0x46, 0x88, 0x14, 0x0F]); // [rdi + r9] = r10b
    jmp_local(c, qn_seg);
    patch_rel32_here(c, qn_done);
    // Append root label 0x00 + QTYPE=1 (0x00,0x01) + QCLASS=1 (0x00,0x01)
    c.extend_from_slice(&[0x42, 0xC6, 0x04, 0x07, 0x00]);
    c.extend_from_slice(&[0x42, 0xC7, 0x44, 0x07, 1, 0x00, 0x01, 0x00, 0x01]);
    add_ri32(c, R8, 5); // r8 = pkt_len
    mov_rr(c, R13, R8);

    // socket(AF_INET=2, SOCK_DGRAM=2, 0)
    mov_ri64(c, RDI, 2);
    mov_ri64(c, RSI, 2);
    xor_rr(c, RDX, RDX);
    emit_syscall(c, 41); // SYS_socket
    test_rr(c, RAX, RAX);
    slow_fails.push(emit_jcc_rel32(c, 0x88));
    mov_rr(c, RBX, RAX); // sock fd
    // sendto(sock, pkt, pkt_len, 0, &ns_sockaddr, 16)
    mov_rr(c, RDI, RBX);
    lea_rm(c, RSI, RSP, 4096);
    mov_rr(c, RDX, R13);
    xor_rr(c, R10, R10);
    lea_rm(c, R8, RSP, 4608);
    mov_ri64(c, R9, 16);
    emit_syscall(c, 44); // SYS_sendto
    test_rr(c, RAX, RAX);
    let dns_close_fail1 = emit_jcc_rel32(c, 0x88);
    // poll(&pollfd{fd: sock, events: POLLIN=1, revents: 0}, 1, 2000)
    c.extend_from_slice(&[0x89, 0x9C, 0x24]);
    c.extend_from_slice(&4624u32.to_le_bytes()); // mov [rsp+4624], ebx
    c.extend_from_slice(&[0xC7, 0x84, 0x24]);
    c.extend_from_slice(&4628u32.to_le_bytes());
    c.extend_from_slice(&[0x01, 0x00, 0x00, 0x00]); // events=1, revents=0
    lea_rm(c, RDI, RSP, 4624);
    mov_ri64(c, RSI, 1);
    mov_ri64(c, RDX, 2000);
    emit_syscall(c, 7); // SYS_poll
    cmp_ri32(c, RAX, 0);
    let dns_close_fail2 = emit_jcc_rel32(c, 0x8E);
    // recvfrom(sock, pkt, 512, 0, NULL, NULL)
    mov_rr(c, RDI, RBX);
    lea_rm(c, RSI, RSP, 4096);
    mov_ri64(c, RDX, 512);
    xor_rr(c, R10, R10);
    xor_rr(c, R8, R8);
    xor_rr(c, R9, R9);
    emit_syscall(c, 45); // SYS_recvfrom
    mov_rr(c, R13, RAX); // resp_len
    mov_rr(c, RDI, RBX);
    emit_syscall(c, 3); // SYS_close
    cmp_ri32(c, R13, 12);
    slow_fails.push(emit_jcc_rel32(c, 0x8C)); // jl
    // Parse DNS response in [rsp+4096..+r13]
    lea_rm(c, RDI, RSP, 4096);
    // Check ID == 0x4B, 0x4C and RCODE (resp[3] & 0x0F) == 0
    c.extend_from_slice(&[0x66, 0x81, 0x3F, 0x4B, 0x4C]);
    slow_fails.push(emit_jcc_rel32(c, 0x85));
    c.extend_from_slice(&[0x0F, 0xB6, 0x47, 3]);
    c.extend_from_slice(&[0x24, 0x0F]);
    let rcode_ok = emit_jcc_rel32(c, 0x84);
    slow_fails.push(emit_jmp_rel32(c));
    patch_rel32_here(c, rcode_ok);
    // qdcount in r9, ancount in r10
    c.extend_from_slice(&[0x0F, 0xB6, 0x47, 4]);
    c.extend_from_slice(&[0xC1, 0xE0, 8]);
    c.extend_from_slice(&[0x0F, 0xB6, 0x57, 5]);
    c.extend_from_slice(&[0x09, 0xD0]);
    mov_rr(c, R9, RAX);
    c.extend_from_slice(&[0x0F, 0xB6, 0x47, 6]);
    c.extend_from_slice(&[0xC1, 0xE0, 8]);
    c.extend_from_slice(&[0x0F, 0xB6, 0x57, 7]);
    c.extend_from_slice(&[0x09, 0xD0]);
    mov_rr(c, R10, RAX);
    test_rr(c, R10, R10);
    slow_fails.push(emit_jcc_rel32(c, 0x84));
    mov_ri64(c, RCX, 12); // offset
    // Skip qdcount questions
    let qd_lp = c.len();
    test_rr(c, R9, R9);
    let qd_done = emit_jcc_rel32(c, 0x84);
    let qn_skip = c.len();
    cmp_rr(c, RCX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0F]);
    test_rr(c, RAX, RAX);
    let qn_z = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0xA8, 0xC0]);
    let qn_ptr = emit_jcc_rel32(c, 0x85);
    add_rr(c, RCX, RAX);
    add_ri32(c, RCX, 1);
    jmp_local(c, qn_skip);
    patch_rel32_here(c, qn_ptr);
    add_ri32(c, RCX, 2);
    let qn_after_name = emit_jmp_rel32(c);
    patch_rel32_here(c, qn_z);
    add_ri32(c, RCX, 1);
    patch_rel32_here(c, qn_after_name);
    add_ri32(c, RCX, 4); // QTYPE + QCLASS
    add_ri32(c, R9, -1);
    jmp_local(c, qd_lp);
    patch_rel32_here(c, qd_done);
    // Scan ancount answers for TYPE=1 (A), CLASS=1 (IN), RDLENGTH=4
    let an_lp = c.len();
    test_rr(c, R10, R10);
    slow_fails.push(emit_jcc_rel32(c, 0x84));
    let an_name = c.len();
    cmp_rr(c, RCX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x83));
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x0F]);
    test_rr(c, RAX, RAX);
    let an_z = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0xA8, 0xC0]);
    let an_ptr = emit_jcc_rel32(c, 0x85);
    add_rr(c, RCX, RAX);
    add_ri32(c, RCX, 1);
    jmp_local(c, an_name);
    patch_rel32_here(c, an_ptr);
    add_ri32(c, RCX, 2);
    let an_after_name = emit_jmp_rel32(c);
    patch_rel32_here(c, an_z);
    add_ri32(c, RCX, 1);
    patch_rel32_here(c, an_after_name);
    // Need rcx + 10 <= r13
    lea_rm(c, RAX, RCX, 10);
    cmp_rr(c, RAX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x87));
    // rdlen = be16([rdi+rcx+8..+10]) in r8
    c.extend_from_slice(&[0x0F, 0xB6, 0x44, 0x0F, 8]);
    c.extend_from_slice(&[0xC1, 0xE0, 8]);
    c.extend_from_slice(&[0x0F, 0xB6, 0x54, 0x0F, 9]);
    c.extend_from_slice(&[0x09, 0xD0]);
    mov_rr(c, R8, RAX);
    lea_rm(c, RAX, RCX, 10);
    add_rr(c, RAX, R8);
    cmp_rr(c, RAX, R13);
    slow_fails.push(emit_jcc_rel32(c, 0x87));
    // Check TYPE == 1 (0x00,0x01) && CLASS == 1 (0x00,0x01) && RDLENGTH == 4
    c.extend_from_slice(&[0x81, 0x3C, 0x0F, 0x00, 0x01, 0x00, 0x01]);
    let an_skip = emit_jcc_rel32(c, 0x85);
    cmp_ri32(c, R8, 4);
    let an_skip2 = emit_jcc_rel32(c, 0x85);
    // Copy 4-byte IPv4 from [rdi+rcx+10] into [r14+4]
    c.extend_from_slice(&[0x8B, 0x44, 0x0F, 10]);
    c.extend_from_slice(&[0x41, 0x89, 0x46, 4]);
    let slow_ok_dns = emit_jmp_rel32(c);
    patch_rel32_here(c, an_skip);
    patch_rel32_here(c, an_skip2);
    add_ri32(c, RCX, 10);
    add_rr(c, RCX, R8);
    add_ri32(c, R10, -1);
    jmp_local(c, an_lp);

    // Close sock on sendto/poll error
    patch_rel32_here(c, dns_close_fail1);
    patch_rel32_here(c, dns_close_fail2);
    mov_rr(c, RDI, RBX);
    emit_syscall(c, 3);

    let slow_fail_off = c.len();
    for f in slow_fails {
        patch_rel32(c, f, slow_fail_off);
    }
    c.extend_from_slice(&[0x48, 0x81, 0xC4]);
    c.extend_from_slice(&5120u32.to_le_bytes());
    xor_rr(c, RAX, RAX);
    c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    patch_rel32_here(c, slow_ok_hosts);
    patch_rel32_here(c, slow_ok_dns);
    c.extend_from_slice(&[0x48, 0x81, 0xC4]);
    c.extend_from_slice(&5120u32.to_le_bytes());
    mov_ri64(c, RAX, 1);
    patch_rel32_here(c, fast_ok);
    c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);
    start
}
