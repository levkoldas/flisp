//! Embedded standalone Win64 runtime for PE32+ executables (zero C runtime / libc!).
//!
//! All references to `.bss`, `.rodata`, and Win32 IAT slots use RIP-relative
//! addressing, and all calls from user code to runtime helpers are patched into
//! `call rel32`, making the entire `.text` section 100% position-independent
//! under Windows High-Entropy ASLR.

use crate::DebugSources;
use crate::dwarf::{self, AddressSize};
use crate::linux_rt::{
    add_ri32, add_rr, and_ri32, append_string_object, call_local, cmp_ri32, cmp_rr,
    emit_checked_var_size, emit_jcc_rel32, emit_jmp_rel32, emit_native_tag_difference,
    emit_parse_ipv4_port_x86_64, emit_unsigned_decimal, emit_utf8_lossy_x86_64, emit_validate_utf8,
    jcc_local, jmp_local,
    lea_rm, mov_mr, mov_ri64, mov_rm, mov_rr, movzx_byte, patch_rel32, patch_rel32_here, rex,
    sub_rr, test_rr, xor_rr,
};
use crate::pe::{
    IMAGE_BASE, PeManagedLayout, TEXT_RVA, WinImport, build_pe64_managed_image,
    compute_pdata_size_with_rt,
};
use crate::runtime_abi::{ConstPoolBase, ModuleConstPool, NativeTrapCode, RuntimeHelper, RuntimeSymbols};
use crate::trampolines::emit_x86_64_restore;
use crate::x86_64::cpu;
use crate::x86_64::{
    CallingConv, PeUnwindInfo, R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RDX,
    RSI, RSP, X86_64Codegen, patch_runtime_calls_rel32,
};
use flisp_common::SymbolInterner;
use flisp_ir::{FuncId, IntWidth, Intrinsic, SsaModule, Type, TypeDef};
use std::collections::HashSet;

pub(crate) const WIN_BSS_SIZE: usize = 256 * 1024;

// Offsets within the 256 KiB `.bss` section.
const BSS_ARGC: usize = 0; // +0:   u64 argc
const BSS_HEAP_CUR: usize = 16; // +16:  u64 bump heap cursor
const BSS_HEAP_END: usize = 24; // +24:  u64 bump heap end
const BSS_SHADOW_TOP: usize = 32; // +32:  u64 GcShadowFrame*
const BSS_SCRATCH_CUR: usize = 40; // +40:  u64 scratch arena cursor
const BSS_SCRATCH_SP: usize = 48; // +48:  u64 scratch mark depth
const BSS_HANDLER_SP: usize = 56; // +56:  u64 try handler depth
const BSS_DELIM_SP: usize = 64; // +64:  u64 delimiter stack depth
const BSS_DELIM_NEXT: usize = 72; // +72:  u64 next delim_id
const BSS_CONT_COUNT: usize = 80; // +80:  u64 captured continuation count
const BSS_EXTENT_SP: usize = 88; // +88:  u64 dynamic extent depth
const BSS_HEAP_BASE: usize = 96; // +96:  u64 initial heap base
const BSS_TOP_ERR: usize = 104; // +104: u64 uncaught top-level error flag
const BSS_SCRATCH_END: usize = 112; // +112: u64 scratch arena end
const BSS_HEAP_ALLOCATED: usize = 120; // +120: u64 cumulative allocated bytes
const BSS_RESTORE_PLAN: usize = 128; // +128..+256: RestorePlan (112 bytes)
const BSS_RUNTIME_SCRATCH: usize = 256; // +256..+384: 128 bytes for formatting & Win32 I/O
const BSS_DECIMAL_END: usize = BSS_RUNTIME_SCRATCH + 128;
const BSS_QPC_FREQ: usize = 384; // +384: u64 cached QueryPerformanceFrequency
const BSS_IO_TMP: usize = 392; // +392: u64 scratch dword/qword for WriteFile/ReadFile/GetFileSizeEx
const BSS_STACK_TOP: usize = 400; // +400: u64 initial RSP captured at _start
const BSS_LINE_MARKS: usize = 408; // +408: u64 pointer to Immix line-mark bitmap
const BSS_MARK_STACK: usize = 416; // +416: u64 pointer to GC DFS mark stack
const BSS_IMMIX_SCAN_LINE: usize = 424; // +424: u64 next Immix line index for hole search
const BSS_GC_EPOCH: usize = 432; // +432: u64 monotonic GC epoch (zero-sweep coloring)
const BSS_LARGE_LIST: usize = 440; // +440: u64 head of OS-backed large-object list
const BSS_HEAP_LIVE_BYTES: usize = 448; // +448: u64 live bytes computed by last GC
const BSS_WSA_INIT: usize = 456; // +456: u64 Winsock2 WSAStartup initialized flag
const BSS_REMSET_COUNT: usize = 464; // +464: u64 Sticky-Immix remembered-set count
const BSS_MINOR_COUNT: usize = 472; // +472: u64 consecutive sticky minor GCs since major
const BSS_REMSET_OVERFLOW: usize = 480; // +480: u64 remembered-set overflow flag
const BSS_IMMIX_LIMIT_LINE: usize = 488; // +488: u64 active Immix collection horizon (lines)
const BSS_SCRATCH_MARKS: usize = 512; // 256 * 8B = 2 KiB
const BSS_BLOCK_META: usize = 3072; // +3072: u64 pointer to Immix per-block metadata (32 KiB)
const BSS_GC_EVAC_ACTIVE: usize = 3080; // +3080: u64 1 while Major GC opportunistic evacuation is active
const BSS_REF_BUF_COUNT: usize = 3088; // +3088: u64 count of live REF_BUF_HEADER buffers in Pass 1
const BSS_EVAC_COUNT: usize = 3096; // +3096: u64 cumulative opportunistically evacuated objects
const BSS_EVAC_CUR: usize = 3104; // +3104: u64 current evacuation target bump cursor
const BSS_EVAC_END: usize = 3112; // +3112: u64 current evacuation target block end
const BSS_EVAC_NEXT_BLK: usize = 3120; // +3120: u64 next Immix block to inspect for clean evac target
const BSS_EVAC_ABORTED: usize = 3128; // +3128: u64 1 if evac ran out of clean target blocks (opportunistic)
const BSS_ISO_IS_WORKER: usize = 3136; // +3136: u64 0 = main isolate, 1 = worker isolate
const BSS_ISO_HEAP_BYTES: usize = 3144; // +3144: u64 isolate Immix heap reserve bytes
const BSS_ISO_TOTAL_LINES: usize = 3152; // +3152: u64 isolate total Immix lines
const BSS_CHAN_LOCK: usize = 3160; // +3160: u64 Win32 SRWLOCK protecting shared channels (global)
const BSS_TLS_SLOT: usize = 3168; // +3168: u64 Win32 TlsAlloc() slot index (global)
const BSS_TLS_GS_OFF: usize = 3176; // +3176: u64 TEB offset (0x1480+slot*8, or bit 31 | (slot-64)*8) (global)
const BSS_ISO_MARK_STACK_CAP: usize = 3184; // +3184: u64 isolate DFS mark stack entry capacity
const BSS_ISO_REF_BUF_OFFSET: usize = 3192; // +3192: u64 isolate Pass-2 ref_buf stack byte offset
const BSS_ISO_REGION_BASE: usize = 3200; // +3200: u64 isolate VirtualAlloc region base (for worker free)
const BSS_ISO_JIT_LIST: usize = 3208; // +3208: u64 isolate persistent W^X JIT RX page linked list
const BSS_MARK_OVERFLOW: usize = 3216; // +3216: u64 1 if GC mark stack overflowed (triggers gray rescan)
const BSS_ID_HASH_NEXT: usize = 3224; // +3224: u64 monotonic 30-bit identity hash seed counter
const BSS_ISO_CTX: usize = 3232; // +3232: u64 worker thread ctx pointer (0 on main, per-isolate)
const BSS_CHAN_CV: usize = 3240; // +3240: u64 Win32 CONDITION_VARIABLE for cross-thread wake (global)
const BSS_ACTIVE_CTXS: usize = 3248; // +3248: u64 per-isolate active spawned worker ctx list
const BSS_NEXT_EXTENT_ID: usize = 3256; // +3256: u64 monotonic dynamic-extent instance ID
const BSS_NEXT_HANDLER_ID: usize = 3264; // +3264: u64 monotonic exception-handler instance ID
const BSS_FLJX_GLOBALS_LIST: usize = 3272; // +3272: u64 per-isolate linked list of FLJX RW GC-traced global blocks
const WORKER_CTX_BYTES: i64 = 81920; // 80 KiB worker ctx: header + 8192 globals + 8192 1-byte tags
const WORKER_CTX_GLOBALS_OFF: i32 = 64;
const WORKER_CTX_TAGS_OFF: i32 = 65600; // 0 = raw/rodata, 1 = slab, 3 = Cell(raw), 4 = Cell(slab)
const BSS_RT_TABLE: usize = 3328; // +3328..+3616: 36 qwords global RuntimeHelper table for FLJX eval images
const BSS_HANDLERS: usize = 4096; // 64 * 128B = 8 KiB
const BSS_DELIMS: usize = 12288; // 64 * 32B = 2 KiB
const BSS_EXTENTS: usize = 16384; // 64 * 32B = 2 KiB
const BSS_CONTS: usize = 20480; // 128 * 128B = 16 KiB
const BSS_ARGV_SLOTS: usize = 36864; // 512 * 8B = 4 KiB (Flisp String pointers, global)
pub(crate) const BSS_GLOBALS: usize = 40960; // 8192 * 8B = 64 KiB (global)
const BSS_CONT_SNAPS: usize = 106496; // 128 * 16B = 2 KiB: (ext_snap_ptr, handler_snap_ptr) per continuation (per-isolate)
const BSS_REMSET: usize = 131072; // 8192 * 8B = 64 KiB Sticky-Immix remembered set (per-isolate)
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
const IMMIX_HEAP_BYTES: i64 = IMMIX_NUM_BLOCKS * 32768; // 1,073,741,824 bytes
const IMMIX_TOTAL_LINES: i64 = IMMIX_NUM_BLOCKS * 256; // 8,388,608 lines (128 B each)
const IMMIX_INITIAL_LIMIT_LINES: i64 = 1536 * 256; // 48 MiB initial GC trigger horizon
const IMMIX_LARGE_THRESHOLD: i64 = 16384; // > 16 KiB goes to OS-backed large list
const MARK_STACK_BYTES: i64 = 32 * 1024 * 1024;
const MARK_STACK_CAP: i64 = (MARK_STACK_BYTES / 2) / 8; // 2,097,152 entries (lower 16 MiB)
const REF_BUF_STACK_OFFSET: i64 = MARK_STACK_BYTES / 2; // upper 16 MiB for Pass-2 ref_bufs
const SCRATCH_BYTES: i64 = 8 * 1024 * 1024;
const STARTUP_VIRTUAL_BYTES: i64 = IMMIX_HEAP_BYTES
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
const WORKER_VIRTUAL_BYTES: i64 = WORKER_HEAP_BYTES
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
const ARGV_CAPACITY: i32 = 512;

#[derive(Clone, Copy, Debug)]
enum WinPatchTarget {
    Bss(usize),
    Rodata(usize),
    Iat(WinImport),
}

/// Embedded Win64 runtime metadata for finalizing standalone or linked PE32+ executables.
pub(crate) struct WindowsRuntime {
    pub syms: RuntimeSymbols,
    pub unsupported_helper: usize,
    pub unwind_info: Vec<PeUnwindInfo>,
    init_call_patch: usize,
    main_call_patch: usize,
    patches: Vec<(usize, WinPatchTarget)>,
}

impl WindowsRuntime {
    pub(crate) fn patch_startup(
        &self,
        text: &mut [u8],
        init: Option<usize>,
        entry: usize,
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
        Ok(())
    }

    pub(crate) fn patch_helper(
        &mut self,
        text: &mut [u8],
        code_base: usize,
        offset: usize,
        id: u8,
    ) -> Result<(), String> {
        if id == cpu::CPU_SLOT {
            cpu::validate_cpu_load(text, offset)?;
            self.patches.push((code_base + offset, WinPatchTarget::Bss(BSS_RT_TABLE)));
            return Ok(());
        }
        let helper = RuntimeHelper::from_id(id)
            .ok_or_else(|| format!("unknown native runtime helper {id}"))?;
        if matches!(
            helper,
            RuntimeHelper::ConstString | RuntimeHelper::ConstBigInt
        ) || helper.address(&self.syms) == self.unsupported_helper
        {
            return Err(format!("unsupported linked native runtime helper {helper:?}"));
        }
        patch_runtime_calls_rel32(
            text,
            code_base,
            &[crate::runtime_abi::RuntimeFixup { offset, helper }],
            &self.syms,
        )
    }

    pub(crate) fn finalize_rip_patches(
        &self,
        text: &mut [u8],
        layout: &PeManagedLayout,
    ) -> Result<(), String> {
        for &(disp_off, target) in &self.patches {
            let target_rva = match target {
                WinPatchTarget::Bss(off) => layout.bss_rva + off,
                WinPatchTarget::Rodata(off) => layout.rodata_rva + off,
                WinPatchTarget::Iat(imp) => layout.iat_slot_rva(imp),
            };
            let next_rip_rva = layout.text_rva + disp_off + 4;
            let disp = i32::try_from(target_rva as i64 - next_rip_rva as i64)
                .map_err(|_| "Windows PE32+ RIP-relative displacement out of range")?;
            text[disp_off..disp_off + 4].copy_from_slice(&disp.to_le_bytes());
        }
        Ok(())
    }
}

pub(crate) fn start_windows_text() -> (Vec<u8>, WindowsRuntime) {
    let (mut code, rt) = emit_x86_64_windows_runtime();
    code.resize(code.len().next_multiple_of(16), 0x90);
    (code, rt)
}

pub(crate) fn windows_linked_global_offset(bytes: usize) -> Result<usize, String> {
    if bytes > 8192 * 8 {
        return Err("linked globals exceed the Windows runtime 8192-slot global table".into());
    }
    Ok(BSS_GLOBALS)
}

/// Build a self-contained managed Windows PE32+ executable with embedded Win64 runtime.
pub(crate) fn build_standalone_managed_windows_pe(
    module: &SsaModule,
    type_defs: &[TypeDef],
    syms: &SymbolInterner,
    functions: &HashSet<FuncId>,
    debug: Option<DebugSources<'_>>,
) -> Result<Vec<u8>, String> {
    let (mut full_text, mut rt) = start_windows_text();
    let user_base_off = full_text.len();

    let mut cg = X86_64Codegen::new_relocatable_runtime(CallingConv::Win64, ConstPoolBase::default());
    if debug.is_some() {
        cg.collect_debug_locations();
    }
    let mut compiled = cg.compile_functions(
        module.functions.iter().filter(|f| functions.contains(&f.id)),
        &mut flisp_ir::NativeTypeTags::with_context(type_defs, syms),
    )?;
    patch_runtime_calls_rel32(&mut compiled.code, user_base_off, &compiled.runtime_fixups, &rt.syms)?;
    for site in compiled.cpu_fixups {
        rt.patch_helper(&mut compiled.code, user_base_off, site, cpu::CPU_SLOT)?;
    }

    let init_target = module
        .entry_func
        .and(module.init_func)
        .and_then(|id| compiled.func_id_offsets.get(&id))
        .map(|&offset| user_base_off + offset);
    let entry = module.entry_func.or(module.init_func).expect("validated static entry");
    let main_target = user_base_off + compiled.func_id_offsets[&entry];

    full_text.extend_from_slice(&compiled.code);
    rt.patch_startup(&mut full_text, init_target, main_target)?;

    // Build position-independent `.rodata` string pool:
    // `[0 .. N*8)`: u64 byte offsets relative to `.rodata` base
    // `[N*8 .. )`:  8-byte aligned Flisp String objects `[STRING_HEADER | len | utf8 | 0]`
    let rodata = build_windows_rodata_const_pool(&compiled.const_pool);
    let entry_end = if user_base_off > 0 { user_base_off } else { full_text.len().min(0x40) };
    let pdata_size = compute_pdata_size_with_rt(entry_end, user_base_off, &rt.unwind_info, &compiled.unwind_info);
    let layout = PeManagedLayout::compute(full_text.len(), rodata.len(), &[], WIN_BSS_SIZE, pdata_size)?;
    rt.finalize_rip_patches(&mut full_text, &layout)?;

    let sections = debug.zip(compiled.locations.as_ref()).and_then(|(debug, locations)| {
        locations.with_resolved(user_base_off, debug, |sequences| {
            dwarf::encode(
                sequences,
                IMAGE_BASE + TEXT_RVA as u64,
                full_text.len(),
                1,
                AddressSize::Bits64,
            )
        })
    });
    build_pe64_managed_image(
        &full_text,
        &rodata,
        &layout,
        user_base_off,
        &rt.unwind_info,
        &compiled.unwind_info,
        sections.as_ref(),
    )
}

fn build_windows_rodata_const_pool(pool: &ModuleConstPool) -> Vec<u8> {
    let ns = pool.strings.len();
    let nb = pool.bigints.len();
    if ns == 0 && nb == 0 {
        return Vec::new();
    }
    let str_table_off = 16usize;
    let big_table_off = str_table_off + ns * 8;
    let mut ro = vec![0u8; big_table_off + nb * 8];
    ro[0..8].copy_from_slice(&(str_table_off as u64).to_le_bytes());
    ro[8..16].copy_from_slice(&(big_table_off as u64).to_le_bytes());
    for (i, s) in pool.strings.iter().enumerate() {
        let offset = append_string_object(&mut ro, s) as u64;
        let slot = str_table_off + i * 8;
        ro[slot..slot + 8].copy_from_slice(&offset.to_le_bytes());
    }
    for (i, b) in pool.bigints.iter().enumerate() {
        let (neg, limbs) = crate::x86_64_bigint::bigint_to_u32_limbs(b);
        let offset = crate::x86_64_bigint::append_bigint_object(&mut ro, neg, &limbs) as u64;
        let slot = big_table_off + i * 8;
        ro[slot..slot + 8].copy_from_slice(&offset.to_le_bytes());
    }
    ro
}

// ---- RIP-relative & Per-Isolate Inline TLS Helpers ----

fn is_global_bss(off: usize) -> bool {
    matches!(
        off,
        BSS_ARGC
            | BSS_QPC_FREQ
            | BSS_WSA_INIT
            | BSS_CHAN_LOCK
            | BSS_CHAN_CV
            | BSS_TLS_SLOT
            | BSS_TLS_GS_OFF
            | BSS_ARGV_SLOTS
            | BSS_GLOBALS
            | BSS_RT_TABLE
    )
}

/// 32-bit zero-extending memory load `mov dst32, [base + disp]` (masks bits 32..63 cleanly).
fn mov_rm32(c: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    let r = u8::from(dst >= 8);
    let b = u8::from(base >= 8);
    if r != 0 || b != 0 {
        c.push(0x40 | (r << 2) | b);
    }
    c.push(0x8B);
    let reg = dst & 7;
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

/// Inline Win64 TLS load supporting BOTH direct TEB slots (`0..64` at `gs:[0x1480 + slot*8]`)
/// and Win64 expansion slots (`64..1088` via `gs:[0x1780]` `TEB.TlsExpansionSlots`, signaled by
/// bit 31 in `BSS_TLS_GS_OFF`). Clobbers ONLY `dst` and RFLAGS.
fn emit_get_iso(c: &mut Vec<u8>, patches: &mut Vec<(usize, WinPatchTarget)>, dst: u8) {
    if dst >= 8 {
        c.push(0x44); // REX.R (32-bit zero-extending mov dst_d, [rip + BSS_TLS_GS_OFF])
    }
    c.extend_from_slice(&[0x8B, ((dst & 7) << 3) | 5]);
    patches.push((c.len(), WinPatchTarget::Bss(BSS_TLS_GS_OFF)));
    c.extend_from_slice(&0i32.to_le_bytes());
    // test dst_d, dst_d (bit 31 -> SF=1 for expansion slots >= 64)
    if dst >= 8 {
        c.push(0x45);
    }
    c.extend_from_slice(&[0x85, 0xC0 | ((dst & 7) << 3) | (dst & 7)]);
    c.push(0x78); // js rel8 -> expansion path
    let js_disp_pos = c.len();
    c.push(0);
    // Fast path (slot < 64): mov dst, gs:[dst]
    c.push(0x65); // GS segment override -> TEB.TlsSlots[slot]
    rex(c, true, dst, dst);
    c.push(0x8B);
    let rm = dst & 7;
    if rm == 4 {
        c.extend_from_slice(&[((dst & 7) << 3) | 4, 0x24]);
    } else if rm == 5 {
        c.extend_from_slice(&[0x40 | ((dst & 7) << 3) | 5, 0x00]);
    } else {
        c.push(((dst & 7) << 3) | rm);
    }
    c.push(0xEB); // jmp rel8 -> done
    let jmp_disp_pos = c.len();
    c.push(0);
    // Expansion path (64 <= slot < 1088): dst = *(gs:[0x1780] + (dst & 0x7FFF_FFFF))
    let exp_start = c.len();
    c[js_disp_pos] = (exp_start - (js_disp_pos + 1)) as u8;
    if dst >= 8 {
        c.push(0x41);
    }
    c.extend_from_slice(&[0x81, 0xE0 | (dst & 7), 0xFF, 0xFF, 0xFF, 0x7F]); // and dst_d, 0x7FFF_FFFF
    c.push(0x65); // GS override
    rex(c, true, dst, 0);
    c.extend_from_slice(&[0x03, ((dst & 7) << 3) | 0x04, 0x25]); // add dst, gs:[0x1780]
    c.extend_from_slice(&0x1780i32.to_le_bytes());
    mov_rm(c, dst, dst, 0);
    let done = c.len();
    c[jmp_disp_pos] = (done - (jmp_disp_pos + 1)) as u8;
}

fn emit_rip_lea(c: &mut Vec<u8>, patches: &mut Vec<(usize, WinPatchTarget)>, dst: u8, target: WinPatchTarget) {
    if let WinPatchTarget::Bss(off) = target {
        if !is_global_bss(off) {
            emit_get_iso(c, patches, dst);
            lea_rm(c, dst, dst, off as i32);
            return;
        }
    }
    rex(c, true, dst, 0);
    c.extend_from_slice(&[0x8D, ((dst & 7) << 3) | 5]);
    patches.push((c.len(), target));
    c.extend_from_slice(&0i32.to_le_bytes());
}

fn emit_rip_load(c: &mut Vec<u8>, patches: &mut Vec<(usize, WinPatchTarget)>, dst: u8, target: WinPatchTarget) {
    if let WinPatchTarget::Bss(off) = target {
        if !is_global_bss(off) {
            emit_get_iso(c, patches, dst);
            mov_rm(c, dst, dst, off as i32);
            return;
        }
    }
    rex(c, true, dst, 0);
    c.extend_from_slice(&[0x8B, ((dst & 7) << 3) | 5]);
    patches.push((c.len(), target));
    c.extend_from_slice(&0i32.to_le_bytes());
}

fn emit_rip_store(c: &mut Vec<u8>, patches: &mut Vec<(usize, WinPatchTarget)>, target: WinPatchTarget, src: u8) {
    if let WinPatchTarget::Bss(off) = target {
        if !is_global_bss(off) {
            debug_assert!(src != RSP, "move RSP to a GPR before storing into TLS IsolateState");
            let tmp = if src == R10 { R11 } else { R10 };
            c.extend_from_slice(&[0x41, 0x50 + (tmp & 7)]); // push tmp
            emit_get_iso(c, patches, tmp);
            mov_mr(c, tmp, off as i32, src);
            c.extend_from_slice(&[0x41, 0x58 + (tmp & 7)]); // pop tmp
            return;
        }
    }
    rex(c, true, src, 0);
    c.extend_from_slice(&[0x89, ((src & 7) << 3) | 5]);
    patches.push((c.len(), target));
    c.extend_from_slice(&0i32.to_le_bytes());
}

fn emit_iat_call(c: &mut Vec<u8>, patches: &mut Vec<(usize, WinPatchTarget)>, imp: WinImport) {
    c.extend_from_slice(&[0xFF, 0x15]);
    patches.push((c.len(), WinPatchTarget::Iat(imp)));
    c.extend_from_slice(&0i32.to_le_bytes());
}

fn emit_lea_text_local(c: &mut Vec<u8>, dst: u8, target_off: usize) {
    rex(c, true, dst, 0);
    c.extend_from_slice(&[0x8D, ((dst & 7) << 3) | 5]);
    let rel = (target_off as i64) - ((c.len() + 4) as i64);
    c.extend_from_slice(&(rel as i32).to_le_bytes());
}

// =============================================================================
// Embedded Static Win64 Runtime Encoder (Microsoft x64 ABI, zero libc!)
// =============================================================================

fn emit_x86_64_windows_runtime() -> (Vec<u8>, WindowsRuntime) {
    let mut c: Vec<u8> = Vec::with_capacity(8192);
    let mut patches: Vec<(usize, WinPatchTarget)> = Vec::new();
    let align16 = |buf: &mut Vec<u8>| {
        while buf.len() % 16 != 0 {
            buf.push(0x90);
        }
    };

    // -------------------------------------------------------------------------
    // 0. `_start` at offset 0 (PE32+ entry point)
    //    Windows enters with RSP % 16 == 8.
    //    `sub rsp, 40` aligns RSP to 16 bytes + 32-byte Win64 shadow space.
    // -------------------------------------------------------------------------
    c.extend_from_slice(&[0x48, 0x83, 0xEC, 40]); // sub rsp, 40
    // 0a. Allocate Win32 TLS slot (supports direct TEB slots 0..63 AND expansion slots 64..1087).
    emit_iat_call(&mut c, &mut patches, WinImport::TlsAlloc);
    c.extend_from_slice(&[0x89, 0xC0]); // zero-extend eax -> rax
    c.extend_from_slice(&[0x83, 0xF8, 0xFF]); // cmp eax, -1 (TLS_OUT_OF_INDEXES)
    let tls_not_oom = emit_jcc_rel32(&mut c, 0x85); // jne
    c.extend_from_slice(&[0x0F, 0x0B]); // ud2
    patch_rel32_here(&mut c, tls_not_oom);
    cmp_ri32(&mut c, RAX, 1088);
    let tls_slot_ok = emit_jcc_rel32(&mut c, 0x82); // jb
    c.extend_from_slice(&[0x0F, 0x0B]); // ud2
    patch_rel32_here(&mut c, tls_slot_ok);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_TLS_SLOT), RAX);
    cmp_ri32(&mut c, RAX, 64);
    let tls_is_exp = emit_jcc_rel32(&mut c, 0x83); // jae
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 3]); // shl rax, 3
    add_ri32(&mut c, RAX, 0x1480);
    let tls_store_off = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, tls_is_exp);
    add_ri32(&mut c, RAX, -64);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 3]); // (slot - 64) * 8
    c.extend_from_slice(&[0x0D, 0x00, 0x00, 0x00, 0x80]); // or eax, 0x8000_0000
    patch_rel32_here(&mut c, tls_store_off);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_TLS_GS_OFF), RAX);

    // 0b. Reserve main isolate's 1.12 GiB contiguous virtual range (MEM_RESERVE only — zero commit
    //     charge for unused Immix blocks!), then commit ONLY the initial active heap horizon +
    //     metadata/mark-stack/scratch/IsolateState. Future heap growth commits on demand in gc_collect.
    xor_rr(&mut c, RCX, RCX);
    mov_ri64(&mut c, RDX, STARTUP_VIRTUAL_BYTES);
    mov_ri64(&mut c, R8, 0x2000); // MEM_RESERVE
    mov_ri64(&mut c, R9, 0x04); // PAGE_READWRITE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let startup_alloc_failed = emit_jcc_rel32(&mut c, 0x84); // jz
    mov_rr(&mut c, RBX, RAX); // save region base across commits & TlsSetValue
    // Commit initial Immix heap horizon (IMMIX_INITIAL_LIMIT_LINES * 128)
    mov_rr(&mut c, RCX, RBX);
    mov_ri64(&mut c, RDX, IMMIX_INITIAL_LIMIT_LINES * 128);
    mov_ri64(&mut c, R8, 0x1000); // MEM_COMMIT
    mov_ri64(&mut c, R9, 0x04); // PAGE_READWRITE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let startup_alloc_failed2 = emit_jcc_rel32(&mut c, 0x84); // jz
    // Commit metadata + mark stack + scratch + IsolateState [RBX + IMMIX_HEAP_BYTES .. end)
    mov_ri64(&mut c, RCX, IMMIX_HEAP_BYTES);
    add_rr(&mut c, RCX, RBX);
    mov_ri64(&mut c, RDX, STARTUP_VIRTUAL_BYTES - IMMIX_HEAP_BYTES);
    mov_ri64(&mut c, R8, 0x1000); // MEM_COMMIT
    mov_ri64(&mut c, R9, 0x04); // PAGE_READWRITE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let startup_alloc_failed3 = emit_jcc_rel32(&mut c, 0x84); // jz
    mov_ri64(&mut c, RDX, STARTUP_VIRTUAL_BYTES - ISOLATE_STATE_BYTES);
    add_rr(&mut c, RDX, RBX); // main_iso ptr
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_TLS_SLOT));
    emit_iat_call(&mut c, &mut patches, WinImport::TlsSetValue);
    // Now hardware TLS `gs:[BSS_TLS_GS_OFF]` points to main_iso!
    mov_rr(&mut c, RAX, RSP);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_STACK_TOP), RAX);
    mov_rr(&mut c, RAX, RBX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_REGION_BASE), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_BASE), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_CUR), RAX);
    mov_rr(&mut c, RDX, RAX);
    mov_ri64(&mut c, RCX, IMMIX_INITIAL_LIMIT_LINES * 128);
    add_rr(&mut c, RDX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_END), RDX);
    mov_ri64(&mut c, RCX, IMMIX_HEAP_BYTES);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_HEAP_BYTES), RCX);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_LINE_MARKS), RAX);
    mov_ri64(&mut c, RCX, IMMIX_TOTAL_LINES);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_TOTAL_LINES), RCX);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_BLOCK_META), RAX);
    mov_ri64(&mut c, RCX, IMMIX_NUM_BLOCKS);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MARK_STACK), RAX);
    mov_ri64(&mut c, RCX, MARK_STACK_CAP);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP), RCX);
    mov_ri64(&mut c, RCX, REF_BUF_STACK_OFFSET);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_REF_BUF_OFFSET), RCX);
    mov_ri64(&mut c, RCX, MARK_STACK_BYTES);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_CUR), RAX);
    mov_ri64(&mut c, RCX, SCRATCH_BYTES);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_END), RAX);
    mov_ri64(&mut c, RAX, IMMIX_INITIAL_LIMIT_LINES);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_IMMIX_SCAN_LINE), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE), RAX);
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_GC_EPOCH), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_IS_WORKER), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_CTX), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ACTIVE_CTXS), RAX);
    // Win32 SRWLOCK (BSS_CHAN_LOCK) and CONDITION_VARIABLE (BSS_CHAN_CV) are zero-initialized in .bss!
    mov_ri64(&mut c, RAX, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_NEXT), RAX);

    // Parse command line into BSS_ARGV_SLOTS / BSS_ARGC.
    let parse_argv_call = {
        c.push(0xE8);
        let p = c.len();
        c.extend_from_slice(&0i32.to_le_bytes());
        p
    };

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

    // ExitProcess(eax)
    c.extend_from_slice(&[0x89, 0xC1]); // mov ecx, eax
    emit_iat_call(&mut c, &mut patches, WinImport::ExitProcess);
    c.extend_from_slice(&[0x0F, 0x0B]); // ud2

    // -------------------------------------------------------------------------
    // 1. Lock-Free Per-Isolate Immix Allocator `bump_alloc(bytes: rcx) -> rax`
    //    16-byte hidden GC prefix: [raw+0]=total_size, [raw+8]=(GC_MAGIC_HI<<32)|epoch
    //    Returns user_ptr = raw + 16 (16-byte aligned, zeroed payload!).
    //    Preserves all non-volatile regs AND rdx, r8, r9!
    // -------------------------------------------------------------------------
    align16(&mut c);
    let bump_alloc_off = c.len();
    // total = align16(rcx + 16) = (rcx + 31) & -16
    c.extend_from_slice(&[0x48, 0x83, 0xC1, 31]); // add rcx, 31
    let align_overflow = emit_jcc_rel32(&mut c, 0x82); // jc
    c.extend_from_slice(&[0x48, 0x83, 0xE1, 0xF0]); // and rcx, -16
    cmp_ri32(&mut c, RCX, IMMIX_LARGE_THRESHOLD as i32);
    let too_large = emit_jcc_rel32(&mut c, 0x87); // ja -> large_alloc
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HEAP_CUR));
    test_rr(&mut c, RAX, RAX);
    let no_cur_hole = emit_jcc_rel32(&mut c, 0x84); // jz -> slow_path
    mov_rr(&mut c, R11, RAX);
    add_rr(&mut c, R11, RCX);
    let cursor_overflow = emit_jcc_rel32(&mut c, 0x82); // jc
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HEAP_END));
    cmp_rr(&mut c, R11, R10);
    let heap_exhausted = emit_jcc_rel32(&mut c, 0x87); // ja -> slow_path
    // Fast path commit:
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_CUR), R11);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED));
    add_rr(&mut c, R10, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED), R10);
    mov_mr(&mut c, RAX, 0, RCX); // [raw+0] = total_size
    mov_ri64(&mut c, R10, (GC_MAGIC_HI << 32) as i64);
    mov_mr(&mut c, RAX, 8, R10); // [raw+8] = magic|0
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_GC_EPOCH));
    test_rr(&mut c, R10, R10);
    let fast_fresh = emit_jcc_rel32(&mut c, 0x84); // jz: pre-first-GC pages already OS-zeroed!
    // Zero recycled payload [raw+16 .. raw+total]
    c.extend_from_slice(&[0x57, 0x50]); // push rdi; push rax
    lea_rm(&mut c, RDI, RAX, 16);
    c.extend_from_slice(&[0x48, 0x83, 0xE9, 16, 0x48, 0xC1, 0xE9, 3]); // sub rcx,16; shr rcx,3
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]); // cld; rep stosq
    c.extend_from_slice(&[0x58, 0x5F]); // pop rax; pop rdi
    patch_rel32_here(&mut c, fast_fresh);
    add_ri32(&mut c, RAX, 16);
    c.push(0xC3); // ret

    // Slow path: Immix hole finder -> GC collect -> large/overflow fallback.
    // Push 11 regs (rbx, rbp, rdi, rsi, rdx, r8, r9, r12, r13, r14, r15) -> RSP%16==0; sub rsp, 32.
    let gc_collect_call_patch;
    patch_rel32_here(&mut c, no_cur_hole);
    patch_rel32_here(&mut c, heap_exhausted);
    c.extend_from_slice(&[
        0x53, 0x55, 0x57, 0x56, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56,
        0x41, 0x57, 0x48, 0x83, 0xEC, 32,
    ]);
    mov_rr(&mut c, R12, RCX); // total_size
    lea_rm(&mut c, R13, R12, 127);
    c.extend_from_slice(&[0x49, 0xC1, 0xED, 7]); // r13 = lines_needed = (total + 127) >> 7
    xor_rr(&mut c, R14, R14); // r14 = did_gc = 0

    let scan_hole_loop = c.len();
    emit_rip_load(&mut c, &mut patches, R15, WinPatchTarget::Bss(BSS_IMMIX_SCAN_LINE));
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    emit_rip_load(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));

    let line_find_zero = c.len();
    cmp_rr(&mut c, R15, RSI);
    let scan_exhausted = emit_jcc_rel32(&mut c, 0x83); // jae
    // if line_marks[r15] != 0: r15++, continue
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
    sub_rr(&mut c, RAX, RBX); // run_lines = r15 - run_start
    cmp_rr(&mut c, RAX, R13);
    let hole_too_small = emit_jcc_rel32(&mut c, 0x82); // jb -> continue scanning
    // Hole found! [run_start .. r15)
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_IMMIX_SCAN_LINE), R15);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HEAP_BASE));
    c.extend_from_slice(&[0x48, 0xC1, 0xE3, 7]); // shl rbx, 7
    add_rr(&mut c, RBX, R10); // cur = heap_base + run_start*128
    c.extend_from_slice(&[0x49, 0xC1, 0xE7, 7]); // shl r15, 7
    add_rr(&mut c, R15, R10); // end = heap_base + r15*128
    mov_rr(&mut c, R11, RBX);
    add_rr(&mut c, R11, R12);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_CUR), R11);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_END), R15);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED));
    add_rr(&mut c, R10, R12);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED), R10);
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
        0x48, 0x83, 0xC4, 32, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x41, 0x59, 0x41,
        0x58, 0x5A, 0x5E, 0x5F, 0x5D, 0x5B, 0xC3,
    ]);

    patch_rel32_here(&mut c, hole_too_small);
    jmp_local(&mut c, line_find_zero);

    // Exhausted all Immix lines on this isolate's private heap:
    //   r14 == 0 -> attempt auto Sticky-Immix minor/major GC (rcx=0)
    //   r14 == 1 -> force full Major Immix GC (rcx=1)
    //   r14 >= 2 -> fall back to OS-backed large allocation
    patch_rel32_here(&mut c, scan_exhausted);
    cmp_ri32(&mut c, R14, 2);
    let already_collected = emit_jcc_rel32(&mut c, 0x83); // jae -> large_alloc_saved
    mov_rr(&mut c, RCX, R14); // 0 on first pass (sticky minor), 1 on second pass (major)
    add_ri32(&mut c, R14, 1);
    c.push(0xE8);
    gc_collect_call_patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    jmp_local(&mut c, scan_hole_loop);

    // Large / overflow allocation path via VirtualAlloc, linked onto isolate's BSS_LARGE_LIST.
    // Layout: [raw+0]=next, [raw+8]=os_size, [raw+16]=total_size|(1<<62), [raw+24]=magic|0, user=raw+32.
    patch_rel32_here(&mut c, too_large);
    c.extend_from_slice(&[
        0x53, 0x55, 0x57, 0x56, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56,
        0x41, 0x57, 0x48, 0x83, 0xEC, 32,
    ]);
    mov_rr(&mut c, R12, RCX); // total_size (includes 16B; we add 16 more for list header)
    patch_rel32_here(&mut c, already_collected);
    lea_rm(&mut c, RBX, R12, 16); // os_size = total_size + 16
    xor_rr(&mut c, RCX, RCX);
    mov_rr(&mut c, RDX, RBX);
    mov_ri64(&mut c, R8, 0x3000);
    mov_ri64(&mut c, R9, 0x04);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let refill_failed = emit_jcc_rel32(&mut c, 0x84); // jz
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_LARGE_LIST));
    mov_mr(&mut c, RAX, 0, R10); // next
    mov_mr(&mut c, RAX, 8, RBX); // os_size
    mov_ri64(&mut c, R10, 1i64 << 62);
    c.extend_from_slice(&[0x4D, 0x09, 0xE2]); // or r10, r12
    mov_mr(&mut c, RAX, 16, R10); // [user-16] = total_size | IS_LARGE
    mov_ri64(&mut c, R10, (GC_MAGIC_HI << 32) as i64);
    mov_mr(&mut c, RAX, 24, R10); // [user-8] = magic | 0
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_LARGE_LIST), RAX);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED));
    add_rr(&mut c, R10, R12);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED), R10);
    add_ri32(&mut c, RAX, 32);
    jmp_local(&mut c, slow_epilogue);

    let allocation_failed = c.len();
    for jump in [
        startup_alloc_failed,
        startup_alloc_failed2,
        startup_alloc_failed3,
        align_overflow,
        cursor_overflow,
        refill_failed,
    ] {
        patch_rel32(&mut c, jump, allocation_failed);
    }
    c.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0, 0x48, 0x83, 0xEC, 32]); // align & reserve shadow
    mov_ri64(&mut c, RCX, 2);
    emit_iat_call(&mut c, &mut patches, WinImport::ExitProcess);
    c.extend_from_slice(&[0x0F, 0x0B]);

    // Win64 OS-thread isolate entry trampoline: `DWORD WINAPI win_thread_trampoline(ctx: rcx)`
    // ctx layout: `[+0]=closure, [+8]=exported_result_handle, [+16]=done, [+24]=HANDLE`
    // Allocates a completely private Immix heap + IsolateState, binds it via Win32 TLS,
    // runs the closure with zero heap locks, exports the return value into an OS transfer
    // slab, frees the entire worker arena + large objects + JIT pages, and returns 0.
    align16(&mut c);
    let win_thread_trampoline_off = c.len();
    // Push 5 non-volatiles (rbx, r12, r13, r14, r15) -> RSP%16==0; sub rsp, 32 (shadow space)
    c.extend_from_slice(&[
        0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 32,
    ]);
    mov_rr(&mut c, RBX, RCX); // ctx
    xor_rr(&mut c, RCX, RCX);
    mov_ri64(&mut c, RDX, WORKER_VIRTUAL_BYTES);
    mov_ri64(&mut c, R8, 0x3000); // MEM_COMMIT | MEM_RESERVE
    mov_ri64(&mut c, R9, 0x04); // PAGE_READWRITE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let worker_alloc_failed = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32(&mut c, worker_alloc_failed, allocation_failed);
    mov_rr(&mut c, R12, RAX); // worker region base
    mov_ri64(&mut c, RDX, WORKER_VIRTUAL_BYTES - ISOLATE_STATE_BYTES);
    add_rr(&mut c, RDX, R12); // worker_iso ptr
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_TLS_SLOT));
    emit_iat_call(&mut c, &mut patches, WinImport::TlsSetValue);
    // Hardware TLS gs:[BSS_TLS_GS_OFF] now points to worker_iso!
    mov_rr(&mut c, RAX, RSP);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_STACK_TOP), RAX);
    mov_rr(&mut c, RAX, R12);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_REGION_BASE), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_BASE), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_CUR), RAX);
    mov_rr(&mut c, RDX, RAX);
    mov_ri64(&mut c, RCX, WORKER_INITIAL_LIMIT_LINES * 128);
    add_rr(&mut c, RDX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_END), RDX);
    mov_ri64(&mut c, RCX, WORKER_HEAP_BYTES);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_HEAP_BYTES), RCX);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_LINE_MARKS), RAX);
    mov_ri64(&mut c, RCX, WORKER_TOTAL_LINES);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_TOTAL_LINES), RCX);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_BLOCK_META), RAX);
    mov_ri64(&mut c, RCX, WORKER_NUM_BLOCKS);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MARK_STACK), RAX);
    mov_ri64(&mut c, RCX, WORKER_MARK_STACK_CAP);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP), RCX);
    mov_ri64(&mut c, RCX, WORKER_REF_BUF_OFFSET);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_REF_BUF_OFFSET), RCX);
    mov_ri64(&mut c, RCX, WORKER_MARK_STACK_BYTES);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_CUR), RAX);
    mov_ri64(&mut c, RCX, WORKER_SCRATCH_BYTES);
    add_rr(&mut c, RAX, RCX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_END), RAX);
    mov_ri64(&mut c, RAX, WORKER_INITIAL_LIMIT_LINES);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_IMMIX_SCAN_LINE), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE), RAX);
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_GC_EPOCH), RAX);
    mov_ri64(&mut c, RAX, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_IS_WORKER), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_NEXT), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_CTX), RBX);
    // Populate worker's private TLS BSS_GLOBALS from ctx snapshot:
    //   - tag == 0 -> copy scalar / .rodata pointer directly (non-sendable main-heap slots are 0)
    //   - tag == 1 -> rt_isolate_import into worker's private heap (and free transfer slab)
    //   - tag == 3 -> allocate fresh private 16B Cell holding raw scalar/.rodata
    //   - tag == 4 -> rt_isolate_import inner value & allocate fresh private 16B Cell wrapping it
    emit_get_iso(&mut c, &mut patches, R14);
    lea_rm(&mut c, R14, R14, BSS_GLOBALS as i32);
    xor_rr(&mut c, R13, R13); // i = 0
    let w_gl_lp = c.len();
    cmp_ri32(&mut c, R13, 8192);
    let w_gl_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]); // mov rax, [rbx + r13*8 + 64]
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x8C, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes()); // movzx ecx, byte [rbx + r13 + 65600]
    test_rr(&mut c, RCX, RCX);
    let w_gl_tag0 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RCX, 1);
    let w_gl_not1 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RCX, RAX);
    c.push(0xE8);
    let worker_import_call_patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    let w_gl_store1 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, w_gl_not1);
    cmp_ri32(&mut c, RCX, 3);
    let w_gl_tag3 = emit_jcc_rel32(&mut c, 0x84);
    // tag == 4: import inner slab first, then wrap in fresh private Cell
    mov_rr(&mut c, RCX, RAX);
    c.push(0xE8);
    let worker_import_call_patch2 = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    patch_rel32_here(&mut c, w_gl_tag3);
    // Wrap RAX in a fresh private 16-byte Cell on worker's heap
    mov_rr(&mut c, R15, RAX);
    mov_ri64(&mut c, RCX, 16);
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
    // Import deep-exported entry closure & all its captures into worker's private Immix heap, then invoke closure(closure)
    mov_rm(&mut c, RCX, RBX, 0); // exported closure slab handle
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RBX, 0, RAX); // clear slab handle (freed by rt_isolate_import)
    c.push(0xE8);
    let worker_import_call_patch3 = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    mov_rr(&mut c, RCX, RAX); // arg0 = private closure in worker's own heap
    mov_rm(&mut c, RAX, RCX, 16); // code_ptr = [closure + 16]
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    // Deep-export return value out of worker's private heap into an OS transfer slab
    mov_rr(&mut c, RCX, RAX);
    c.push(0xE8);
    let worker_export_call_patch = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    mov_mr(&mut c, RBX, 8, RAX); // ctx.result = exported_handle
    // Free all worker OS-backed large objects
    emit_rip_load(&mut c, &mut patches, R13, WinPatchTarget::Bss(BSS_LARGE_LIST));
    let wf_large_lp = c.len();
    test_rr(&mut c, R13, R13);
    let wf_large_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R14, R13, 0); // next
    mov_rr(&mut c, RCX, R13);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000); // MEM_RELEASE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    mov_rr(&mut c, R13, R14);
    jmp_local(&mut c, wf_large_lp);
    patch_rel32_here(&mut c, wf_large_done);
    // Free all worker persistent W^X JIT pages
    emit_rip_load(&mut c, &mut patches, R13, WinPatchTarget::Bss(BSS_ISO_JIT_LIST));
    let wf_jit_lp = c.len();
    test_rr(&mut c, R13, R13);
    let wf_jit_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R14, R13, 0); // next
    mov_rr(&mut c, RCX, R13);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    mov_rr(&mut c, R13, R14);
    jmp_local(&mut c, wf_jit_lp);
    patch_rel32_here(&mut c, wf_jit_done);
    // Free all worker FLJX global blocks
    emit_rip_load(&mut c, &mut patches, R13, WinPatchTarget::Bss(BSS_FLJX_GLOBALS_LIST));
    let wf_fljx_g_lp = c.len();
    test_rr(&mut c, R13, R13);
    let wf_fljx_g_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R14, R13, 0); // next
    mov_rr(&mut c, RCX, R13);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    mov_rr(&mut c, R13, R14);
    jmp_local(&mut c, wf_fljx_g_lp);
    patch_rel32_here(&mut c, wf_fljx_g_done);
    // Free worker's entire private Immix heap + IsolateState region
    mov_rr(&mut c, RCX, R12);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    emit_iat_call(&mut c, &mut patches, WinImport::AcquireSRWLockExclusive);
    mov_ri64(&mut c, RAX, 1);
    mov_mr(&mut c, RBX, 16, RAX); // ctx.done = 1
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    emit_iat_call(&mut c, &mut patches, WinImport::ReleaseSRWLockExclusive);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_CV));
    emit_iat_call(&mut c, &mut patches, WinImport::WakeAllConditionVariable);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[
        0x48, 0x83, 0xC4, 32, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3,
    ]);

    // -------------------------------------------------------------------------
    // 1a. Cross-Isolate Deep Graph Export & Import (`rt_isolate_export` / `rt_isolate_import`)
    //     Lock-free Cheney BFS serialization into/from OS-allocated transfer slabs.
    //     Tagging: handle & 1 == 0 -> zero-copy pass-through; handle & 1 == 1 -> slab | 1.
    // -------------------------------------------------------------------------
    // Internal helper `is_in_my_heap`: candidate in RAX, R15=heap_base, R14=heap_bytes.
    // Returns R10 = 1 if candidate is a heap object in current isolate, else 0.
    // Clobbers RCX, RDX, R10 ONLY.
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
    let ih_yes1 = emit_jcc_rel32(&mut c, 0x88); // js: bit 63 set (already visited in Pass 1)
    c.extend_from_slice(&[0x48, 0xC1, 0xEA, 32]); // shr rdx, 32
    cmp_ri32(&mut c, RDX, GC_MAGIC_HI as i32);
    let ih_yes2 = emit_jcc_rel32(&mut c, 0x84);
    let ih_no_jmp1 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ih_chk_large1);
    patch_rel32_here(&mut c, ih_chk_large2);
    mov_ri64(&mut c, RCX, 0x10000);
    cmp_rr(&mut c, RAX, RCX);
    let ih_no3 = emit_jcc_rel32(&mut c, 0x82);
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_LARGE_LIST));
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

    // Internal helper `export_enqueue`: candidate in RAX; R15=heap_base, R14=heap_bytes,
    // R13=mark_stack, R12=total_bytes, RBP=count. Clobbers RCX, RDX, R10, R11.
    align16(&mut c);
    let export_enqueue_off = c.len();
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let eq_ret1 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let eq_ret2 = emit_jcc_rel32(&mut c, 0x88); // js -> already visited
    // Check mark_stack capacity: RBP < (BSS_ISO_MARK_STACK_CAP >> 1)
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP));
    c.extend_from_slice(&[0x49, 0xD1, 0xEA]); // shr r10, 1
    cmp_rr(&mut c, RBP, R10);
    let eq_ov = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, eq_ov, allocation_failed);
    mov_rm32(&mut c, R10, RAX, -16); // clean 32-bit sz (masks hash/dirty/gray bits)
    // entry_ptr = r13 + rbp * 24
    mov_rr(&mut c, RCX, RBP);
    add_rr(&mut c, RCX, RBP);
    add_rr(&mut c, RCX, RBP);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_rr(&mut c, RCX, R13);
    lea_rm(&mut c, R11, R12, 16); // rel_off = total_bytes + 16
    mov_mr(&mut c, RCX, 0, RAX); // orig_ptr
    mov_mr(&mut c, RCX, 8, RDX); // saved_hdr
    mov_mr(&mut c, RCX, 16, R11); // slab_rel_off
    mov_ri64(&mut c, RDX, 1i64 << 63);
    c.extend_from_slice(&[0x49, 0x09, 0xD3]); // or r11, rdx
    mov_mr(&mut c, RAX, -8, R11); // tag [orig - 8] = (1<<63) | rel_off
    add_rr(&mut c, R12, R10); // total_bytes += sz
    add_ri32(&mut c, RBP, 1); // count += 1
    patch_rel32_here(&mut c, eq_ret1);
    patch_rel32_here(&mut c, eq_ret2);
    c.push(0xC3);

    // `rt_isolate_export(val: rcx) -> rax` (rejects capturing closures)
    align16(&mut c);
    let rt_isolate_export_off = c.len();
    patch_rel32(&mut c, worker_export_call_patch, rt_isolate_export_off);
    xor_rr(&mut c, RDX, RDX); // allow_closures = 0
    let exp_entry_jmp = emit_jmp_rel32(&mut c);

    // `rt_isolate_export_closure(val: rcx) -> rax` (deep-exports isolate entry closure + sendable captures)
    align16(&mut c);
    let rt_isolate_export_closure_off = c.len();
    mov_ri64(&mut c, RDX, 1); // allow_closures = 1
    patch_rel32_here(&mut c, exp_entry_jmp);
    // Push 8 non-volatiles -> RSP%16==8; sub rsp, 56 -> RSP%16==0 ([rsp+32] = slab, [rsp+40] = allow_closures)
    c.extend_from_slice(&[
        0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC,
        56,
    ]);
    mov_mr(&mut c, RSP, 40, RDX); // save allow_closures flag
    emit_rip_load(&mut c, &mut patches, R15, WinPatchTarget::Bss(BSS_HEAP_BASE));
    emit_rip_load(&mut c, &mut patches, R14, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE6, 7]); // shl r14, 7 (committed Immix bytes)
    emit_rip_load(&mut c, &mut patches, R13, WinPatchTarget::Bss(BSS_MARK_STACK));
    mov_rr(&mut c, RAX, RCX);
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let exp_passthrough = emit_jcc_rel32(&mut c, 0x84);
    // Pass 1: BFS discovery
    mov_ri64(&mut c, R12, 64); // total_bytes = 64B slab header
    xor_rr(&mut c, RBP, RBP); // count = 0
    xor_rr(&mut c, RBX, RBX); // scan_idx = 0
    call_local(&mut c, export_enqueue_off);
    let exp_bfs_lp = c.len();
    cmp_rr(&mut c, RBX, RBP);
    let exp_bfs_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]);
    add_rr(&mut c, RCX, R13);
    mov_rm(&mut c, RSI, RCX, 0); // obj
    add_ri32(&mut c, RBX, 1);
    mov_rm(&mut c, RAX, RSI, 0); // hdr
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
    // Reject non-sendable mutable cells, buffers/arrays, slices, & capturing closures (0-capture closures are immutable code pointers)
    cmp_ri32(&mut c, RAX, CELL_HEADER as i32);
    let exp_nonsend1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, SLICE_HEADER as i32);
    let exp_nonsend_slice = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, CLOSURE_HEADER as i32);
    let exp_not_clo = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDX, RSI, 8); // var_len: 1 iff 0 captures (just code_ptr)
    cmp_ri32(&mut c, RDX, 1);
    let exp_pf4 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RSP, 40); // allow_closures flag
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
    // General fallback aggregate: [rsi+8 .. rsi+user_size)
    mov_rm32(&mut c, R9, RSI, -16);
    add_ri32(&mut c, R9, -16);
    add_rr(&mut c, R9, RSI);
    lea_rm(&mut c, R8, RSI, 8);
    let exp_range_ready1 = emit_jmp_rel32(&mut c);
    // Bitmap-precise RECORD (fields @ +16) / SUM & CLOSURE (prefix @ +16, fields/captures @ +24)
    patch_rel32_here(&mut c, exp_is_rec);
    lea_rm(&mut c, R8, RSI, 16);
    mov_rm(&mut c, R9, RSI, 8); // rem = var_len
    let exp_bm_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_is_sum);
    patch_rel32_here(&mut c, exp_clo_as_sum);
    lea_rm(&mut c, R8, RSI, 24);
    mov_rm(&mut c, R9, RSI, 8);
    add_ri32(&mut c, R9, -1); // rem = var_len - 1
    patch_rel32_here(&mut c, exp_bm_ready);
    // Compute bwords = smallest k with (rem - k) <= k * 64 -> n = rem - k
    xor_rr(&mut c, R10, R10); // bwords = 0
    let exp_bw_lp = c.len();
    mov_rr(&mut c, RCX, R9);
    sub_rr(&mut c, RCX, R10); // rem - bwords
    mov_rr(&mut c, RDX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]); // bwords * 64
    cmp_rr(&mut c, RCX, RDX);
    let exp_bw_done = emit_jcc_rel32(&mut c, 0x86); // jbe
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, exp_bw_lp);
    patch_rel32_here(&mut c, exp_bw_done);
    // r9 = n = rem - bwords; r11 = bitmap_ptr = r8 + n*8; r10 = idx = 0
    mov_rr(&mut c, R9, RCX);
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 3]); // shl r11, 3
    add_rr(&mut c, R11, R8);
    xor_rr(&mut c, R10, R10);
    let exp_bm_lp = c.len();
    cmp_rr(&mut c, R10, R9);
    let exp_bm_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]); // idx >> 6
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xCB]); // mov rax, [r11 + rcx*8]
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let exp_bm_skip = emit_jcc_rel32(&mut c, 0x83); // jae (bit 0)
    c.extend_from_slice(&[0x4B, 0x8B, 0x04, 0xD0]); // mov rax, [r8 + r10*8]
    // Preserve r8, r9, r10, r11 across export_enqueue (it uses rcx/rdx/rax/r11/r10)
    c.extend_from_slice(&[0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]); // push r8..r11
    call_local(&mut c, export_enqueue_off);
    c.extend_from_slice(&[0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58]); // pop r11..r8
    patch_rel32_here(&mut c, exp_bm_skip);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, exp_bm_lp);
    patch_rel32_here(&mut c, exp_is_any);
    // Skip scalar Any payloads (tags 1..=15, 18=Symbol, 36..=39=Handle) so integer bits are never traced as heap refs!
    mov_rm(&mut c, RCX, RSI, 8);
    cmp_ri32(&mut c, RCX, 15);
    let exp_any_sc1 = emit_jcc_rel32(&mut c, 0x86); // jbe -> scalar
    cmp_ri32(&mut c, RCX, 18);
    let exp_any_sc2 = emit_jcc_rel32(&mut c, 0x84); // je -> Symbol
    add_ri32(&mut c, RCX, -36);
    cmp_ri32(&mut c, RCX, 3);
    let exp_any_sc3 = emit_jcc_rel32(&mut c, 0x86); // jbe -> Handle(36..=39)
    lea_rm(&mut c, R8, RSI, 16);
    lea_rm(&mut c, R9, RSI, 24);
    let exp_range_ready2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_ref_frozen);
    lea_rm(&mut c, R8, RSI, 24);
    mov_rm(&mut c, R9, RSI, 8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 3]); // len * 8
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
    let exp_nonsend_jmp;
    patch_rel32_here(&mut c, exp_nonsend_pbuf);
    patch_rel32_here(&mut c, exp_nonsend_rbuf);
    patch_rel32_here(&mut c, exp_nonsend1);
    patch_rel32_here(&mut c, exp_nonsend_slice);
    patch_rel32_here(&mut c, exp_nonsend2);
    mov_ri64(&mut c, RAX, -1);
    mov_mr(&mut c, RSP, 32, RAX);
    exp_nonsend_jmp = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, exp_bfs_done);

    // Pass 2: Allocate exact-size Transfer Slab via VirtualAlloc
    lea_rm(&mut c, RBX, R12, 4095);
    c.extend_from_slice(&[0x48, 0x81, 0xE3, 0x00, 0xF0, 0xFF, 0xFF]); // and rbx, -4096
    xor_rr(&mut c, RCX, RCX);
    mov_rr(&mut c, RDX, RBX);
    mov_ri64(&mut c, R8, 0x3000);
    mov_ri64(&mut c, R9, 0x04);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let exp_alloc_fail = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32(&mut c, exp_alloc_fail, allocation_failed);
    mov_mr(&mut c, RSP, 32, RAX); // save slab ptr
    mov_ri64(&mut c, R10, SLAB_MAGIC as i64);
    mov_mr(&mut c, RAX, 0, R10);
    mov_mr(&mut c, RAX, 8, RBX); // slab_os_size
    mov_mr(&mut c, RAX, 16, R12); // total_used_bytes
    mov_ri64(&mut c, R10, 80);
    mov_mr(&mut c, RAX, 24, R10); // root_rel_off
    mov_mr(&mut c, RAX, 32, RBP); // obj_count

    // Copy & relocate every discovered object into slab
    xor_rr(&mut c, RBX, RBX);
    let exp_cp_lp = c.len();
    cmp_rr(&mut c, RBX, RBP);
    let exp_cp_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    add_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]);
    add_rr(&mut c, RCX, R13);
    mov_rm(&mut c, R12, RCX, 0); // orig_ptr
    mov_rm(&mut c, R11, RCX, 16); // rel_off
    mov_rm32(&mut c, R10, R12, -16); // clean 32-bit sz
    mov_rm(&mut c, RAX, RSP, 32); // slab
    mov_rr(&mut c, RDI, RAX);
    add_rr(&mut c, RDI, R11); // dst_user = slab + rel_off
    add_ri32(&mut c, RDI, -16); // dst_raw
    lea_rm(&mut c, RSI, R12, -16); // orig_raw
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]); // shr rcx, 3
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // cld; rep movsq
    mov_rm(&mut c, RDI, RSP, 32);
    add_rr(&mut c, RDI, R11); // dst_user
    mov_mr(&mut c, RDI, -16, R10); // clean sz
    mov_ri64(&mut c, RAX, (GC_MAGIC_HI << 32) as i64);
    mov_mr(&mut c, RDI, -8, RAX);
    // Exact FrozenBuffer self-interior pointer relocation (PTR_FREE_FROZEN_HEADER / REF_FROZEN_HEADER)
    mov_rm(&mut c, RAX, RDI, 0);
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let exp_is_pf_fb = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, REF_FROZEN_HEADER as i32);
    let exp_not_fb = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, exp_is_pf_fb);
    lea_rm(&mut c, RDX, RDI, 24);
    mov_mr(&mut c, RDI, 16, RDX);
    patch_rel32_here(&mut c, exp_not_fb);
    // Relocate pointer slots in dst_user (bitmap-precise for RECORD / SUM so raw scalars are never touched!)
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
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]); // bwords * 64
    cmp_rr(&mut c, RCX, RDX);
    let exp_rbw_done = emit_jcc_rel32(&mut c, 0x86); // jbe
    add_ri32(&mut c, RSI, 1);
    jmp_local(&mut c, exp_rbw_lp);
    patch_rel32_here(&mut c, exp_rbw_done);
    mov_rr(&mut c, R9, RCX); // n = rem - bwords
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 3]); // n * 8
    add_rr(&mut c, R11, R8); // bitmap_ptr
    xor_rr(&mut c, RSI, RSI); // idx = 0
    let exp_rbm_lp = c.len();
    cmp_rr(&mut c, RSI, R9);
    let exp_rbm_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]); // idx >> 6
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xCB]); // mov rax, [r11 + rcx*8]
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let exp_rbm_skip1 = emit_jcc_rel32(&mut c, 0x83); // jae (bit 0)
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xF0]); // mov rax, [r8 + rsi*8]
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let exp_rbm_skip2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let exp_rbm_skip3 = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_ri64(&mut c, RCX, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x48, 0x21, 0xCA]); // and rdx, rcx
    mov_rm(&mut c, RCX, RSP, 32); // slab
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
    let exp_rel_skip2 = emit_jcc_rel32(&mut c, 0x89); // jns -> not in export set
    mov_ri64(&mut c, RCX, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x48, 0x21, 0xCA]); // and rdx, rcx -> q_rel
    mov_rm(&mut c, RCX, RSP, 32); // slab
    add_rr(&mut c, RDX, RCX); // slab + q_rel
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

    // Restore Pass: put original GC headers back on sender's heap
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
    mov_rm(&mut c, RAX, RCX, 0); // orig_ptr
    mov_rm(&mut c, RDX, RCX, 8); // saved_hdr
    mov_mr(&mut c, RAX, -8, RDX);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, exp_rst_lp);
    patch_rel32_here(&mut c, exp_rst_done);

    mov_rm(&mut c, RAX, RSP, 32); // slab
    c.extend_from_slice(&[0x48, 0x83, 0xC8, 0x01]); // or rax, 1 -> slab | 1
    patch_rel32_here(&mut c, exp_passthrough);
    c.extend_from_slice(&[
        0x48, 0x83, 0xC4, 56, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D,
        0x5B, 0xC3,
    ]);

    // `rt_isolate_import(handle: rcx) -> rax`
    align16(&mut c);
    let rt_isolate_import_off = c.len();
    patch_rel32(&mut c, worker_import_call_patch, rt_isolate_import_off);
    patch_rel32(&mut c, worker_import_call_patch2, rt_isolate_import_off);
    patch_rel32(&mut c, worker_import_call_patch3, rt_isolate_import_off);
    // Guard against `-1` (u64::MAX) non-sendable sentinel before masking bit 0 and dereferencing!
    cmp_ri32(&mut c, RCX, -1);
    let imp_not_sentinel = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RAX, RCX);
    c.push(0xC3);
    patch_rel32_here(&mut c, imp_not_sentinel);
    c.extend_from_slice(&[0xF6, 0xC1, 0x01]); // test cl, 1
    let imp_is_slab = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RAX, RCX);
    c.push(0xC3); // zero-copy pass-through!
    patch_rel32_here(&mut c, imp_is_slab);
    mov_ri64(&mut c, RAX, 0x10000);
    cmp_rr(&mut c, RCX, RAX);
    let imp_ptr_ok = emit_jcc_rel32(&mut c, 0x83); // jae
    mov_rr(&mut c, RAX, RCX);
    c.push(0xC3);
    patch_rel32_here(&mut c, imp_ptr_ok);
    c.extend_from_slice(&[
        0x53, 0x55, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC,
        40,
    ]);
    mov_rr(&mut c, R12, RCX);
    c.extend_from_slice(&[0x49, 0x83, 0xE4, 0xFE]); // and r12, -2 -> slab
    mov_rm(&mut c, RAX, R12, 0);
    mov_ri64(&mut c, RDX, SLAB_MAGIC as i64);
    cmp_rr(&mut c, RAX, RDX);
    let imp_magic_ok = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RAX, RCX);
    let imp_bad_magic = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, imp_magic_ok);
    mov_rm(&mut c, R13, R12, 16); // total_used
    add_rr(&mut c, R13, R12); // slab_end = slab + total_used
    mov_rm(&mut c, R14, R12, 32); // obj_count
    xor_rr(&mut c, RBP, RBP); // pin_holder = 0
    xor_rr(&mut c, R15, R15); // pin_cursor = 0
    cmp_ri32(&mut c, R14, 1);
    let imp_single_obj = emit_jcc_rel32(&mut c, 0x86); // jbe
    // Allocate header=0 pin_holder so mid-import GC marks AND pins every already-allocated object
    // (header=0 scans every word in [obj+8 .. user_size) with pin=1, preventing both UAF and evacuation!).
    mov_rr(&mut c, RCX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_ri32(&mut c, RCX, 16);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RBP, RAX);
    xor_rr(&mut c, R10, R10); // header = 0 (pinned conservative scan of all slots)
    mov_mr(&mut c, RBP, 0, R10);
    mov_mr(&mut c, RBP, 8, R14);
    lea_rm(&mut c, R15, RBP, 16);
    patch_rel32_here(&mut c, imp_single_obj);

    // Pass 1: Allocate & copy every slab object onto receiver's Immix heap
    lea_rm(&mut c, RBX, R12, 64); // cur_rec = slab + 64
    let imp_p1_lp = c.len();
    cmp_rr(&mut c, RBX, R13);
    let imp_p1_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, R8, RBX, 0); // sz
    lea_rm(&mut c, RCX, R8, -16); // user_size
    call_local(&mut c, bump_alloc_off);
    mov_mr(&mut c, RBX, 8, RAX); // forwarding ptr [rec + 8] = new_user
    test_rr(&mut c, R15, R15);
    let imp_no_pin = emit_jcc_rel32(&mut c, 0x84);
    mov_mr(&mut c, R15, 0, RAX);
    add_ri32(&mut c, R15, 8);
    // Sticky-Immix write barrier for `pin_holder` (RBP): if a mid-Pass-1 minor GC matured
    // `pin_holder`, record it in BSS_REMSET so a subsequent minor GC traces newly appended objects.
    // Preserves RAX (new_user), R8 (sz), RBX, R12..R15, RBP.
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_GC_EPOCH));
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
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_REMSET_COUNT));
    cmp_ri32(&mut c, R10, REMSET_CAPACITY);
    let p1_wb_ov = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x6D, 0xF0, 61]); // bts qword [rbp - 16], 61
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_REMSET));
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_rr(&mut c, RCX, R11);
    mov_mr(&mut c, RCX, 0, RBP);
    add_ri32(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_COUNT), R10);
    let p1_wb_d5 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, p1_wb_ov);
    mov_ri64(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_OVERFLOW), R10);
    for j in [p1_wb_d1, p1_wb_d2, p1_wb_d3, p1_wb_d4, p1_wb_d5] {
        patch_rel32_here(&mut c, j);
    }
    patch_rel32_here(&mut c, imp_no_pin);
    mov_rr(&mut c, RDI, RAX);
    lea_rm(&mut c, RSI, RBX, 16);
    lea_rm(&mut c, RCX, R8, -16);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]); // shr rcx, 3
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // cld; rep movsq
    add_rr(&mut c, RBX, R8);
    jmp_local(&mut c, imp_p1_lp);
    patch_rel32_here(&mut c, imp_p1_done);

    // Pass 2: Fixup slab-internal pointers & FrozenBuffer self-interior pointers
    lea_rm(&mut c, R14, R12, 80); // slab_min = slab + 80
    lea_rm(&mut c, RBX, R12, 64); // cur_rec = slab + 64
    let imp_p2_lp = c.len();
    cmp_rr(&mut c, RBX, R13);
    let imp_p2_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, R10, RBX, 0); // sz
    mov_rm(&mut c, RDI, RBX, 8); // new_user
    lea_rm(&mut c, RSI, RBX, 16); // slab_user
    mov_rm(&mut c, RAX, RDI, 0); // hdr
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
    xor_rr(&mut c, RSI, RSI); // bwords = 0
    let imp_bw_lp = c.len();
    mov_rr(&mut c, RCX, R9);
    sub_rr(&mut c, RCX, RSI);
    mov_rr(&mut c, RDX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]);
    cmp_rr(&mut c, RCX, RDX);
    let imp_bw_done = emit_jcc_rel32(&mut c, 0x86); // jbe
    add_ri32(&mut c, RSI, 1);
    jmp_local(&mut c, imp_bw_lp);
    patch_rel32_here(&mut c, imp_bw_done);
    mov_rr(&mut c, R9, RCX); // n
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 3]);
    add_rr(&mut c, R11, R8); // bitmap_ptr
    xor_rr(&mut c, RSI, RSI); // idx = 0
    let imp_bm_lp = c.len();
    cmp_rr(&mut c, RSI, R9);
    let imp_bm_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]);
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xCB]); // mov rax, [r11 + rcx*8]
    mov_rr(&mut c, RCX, RSI);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let imp_bm_skip1 = emit_jcc_rel32(&mut c, 0x83); // jae
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xF0]); // mov rax, [r8 + rsi*8]
    c.extend_from_slice(&[0xA8, 0x0F]); // test al, 15
    let imp_bm_skip2 = emit_jcc_rel32(&mut c, 0x85);
    cmp_rr(&mut c, RAX, R14);
    let imp_bm_skip3 = emit_jcc_rel32(&mut c, 0x82);
    cmp_rr(&mut c, RAX, R13);
    let imp_bm_skip4 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RDX, RAX, -8); // target_new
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
    c.extend_from_slice(&[0xA8, 0x0F]); // test al, 15
    let imp_sl_next1 = emit_jcc_rel32(&mut c, 0x85);
    cmp_rr(&mut c, RAX, R14); // >= slab_min
    let imp_sl_next2 = emit_jcc_rel32(&mut c, 0x82);
    cmp_rr(&mut c, RAX, R13); // < slab_end
    let imp_sl_next3 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RDX, RAX, -8); // target_new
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
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_GC_EPOCH));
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
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_REMSET_COUNT));
    cmp_ri32(&mut c, R9, REMSET_CAPACITY);
    let imp_wb_ov = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x6F, 0xF0, 61]); // bts qword [rdi - 16], 61
    emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_REMSET));
    mov_rr(&mut c, RAX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 3]);
    add_rr(&mut c, RAX, R8);
    mov_mr(&mut c, RAX, 0, RDI);
    add_ri32(&mut c, R9, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_COUNT), R9);
    let imp_wb_d5 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, imp_wb_ov);
    mov_ri64(&mut c, R9, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_OVERFLOW), R9);
    for j in [imp_wb_d1, imp_wb_d2, imp_wb_d3, imp_wb_d4, imp_wb_d5, imp_pf1, imp_pf2, imp_pf3, imp_pf4, imp_any_sc1, imp_any_sc2, imp_any_sc3] {
        patch_rel32_here(&mut c, j);
    }
    add_rr(&mut c, RBX, R10);
    jmp_local(&mut c, imp_p2_lp);
    patch_rel32_here(&mut c, imp_p2_done);

    mov_rm(&mut c, RBX, R12, 72); // root_new = [slab + 64 + 8]
    mov_rr(&mut c, RCX, R12);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000); // MEM_RELEASE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    mov_rr(&mut c, RAX, RBX);
    patch_rel32_here(&mut c, imp_bad_magic);
    c.extend_from_slice(&[
        0x48, 0x83, 0xC4, 40, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5D,
        0x5B, 0xC3,
    ]);

    // -------------------------------------------------------------------------
    // 1b. Sticky-Immix Generational + Opportunistic-Evacuating GC `gc_collect()`
    //     Pass 1: Marks roots from native stack, Henderson shadow stack, globals,
    //     argv, handlers, extents, and continuations; pins blocks referenced by
    //     any conservative source or non-REF_BUF object; records live REF_BUF_HEADER
    //     buffers in `MARK_STACK + 16 MiB`.
    //     Pass 2 (Major GC): Identifies fragmented unpinned blocks (`EVAC_CANDIDATE`),
    //     evacuates surviving objects from them into clean 32 KiB target blocks via
    //     bit-63 forwarding pointers, rewrites REF_BUF slots (preserving `identical?`),
    //     opportunistically falls back if target blocks run out, and reclaims entire
    //     evacuated blocks immediately by zeroing their 256-line `LINE_MARKS` slices.
    // -------------------------------------------------------------------------
    align16(&mut c);
    let gc_mark_nopin_off = c.len();
    xor_rr(&mut c, R11, R11); // pin = 0 (from REF_BUF_HEADER element slot)
    let mc_to_common = emit_jmp_rel32(&mut c);

    align16(&mut c);
    let gc_mark_candidate_off = c.len();
    mov_ri64(&mut c, R11, 1); // pin = 1 (conservative root or non-REF_BUF object)
    patch_rel32_here(&mut c, mc_to_common);
    // Internal helper: candidate in RAX, pin in R11; r12d=cur_epoch, r13=mark_stack, r14=mark_sp, r15=heap_base.
    // Clobbers rax, rcx, rdx, r10, r11 ONLY.
    c.extend_from_slice(&[0xA8, 0x0F]); // test al, 15
    let mc_ret1 = emit_jcc_rel32(&mut c, 0x85); // jnz
    test_rr(&mut c, RAX, RAX);
    let mc_ret2 = emit_jcc_rel32(&mut c, 0x84); // jz
    mov_rr(&mut c, RCX, RAX);
    sub_rr(&mut c, RCX, R15);
    cmp_ri32(&mut c, RCX, 16);
    let mc_check_large1 = emit_jcc_rel32(&mut c, 0x82); // jb
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, RCX, R10);
    let mc_check_large2 = emit_jcc_rel32(&mut c, 0x83); // jae
    // In Immix block space: check [rax-8] high 32 == GC_MAGIC_HI
    mov_rm(&mut c, RDX, RAX, -8);
    mov_rr(&mut c, R10, RDX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]); // shr r10, 32
    cmp_ri32(&mut c, R10, GC_MAGIC_HI as i32);
    let mc_ret3 = emit_jcc_rel32(&mut c, 0x85); // jne
    // Pin target block if pin != 0 (MUST happen even if already marked!)
    test_rr(&mut c, R11, R11);
    let mc_no_pin = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, R10, RCX, -16);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 15]); // shr r10, 15 (block_idx)
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_BLOCK_META));
    c.extend_from_slice(&[0x43, 0x80, 0x0C, 0x13, 0x02]); // or byte [r11 + r10], 2 (PINNED)
    patch_rel32_here(&mut c, mc_no_pin);
    // Skip if already marked in current epoch
    c.extend_from_slice(&[0x44, 0x39, 0xE2]); // cmp edx, r12d
    let mc_ret4 = emit_jcc_rel32(&mut c, 0x84); // je (already marked)
    // Mark epoch in dword [rax-8]
    c.extend_from_slice(&[0x44, 0x89, 0x60, 0xF8]); // mov [rax-8], r12d
    mov_rm32(&mut c, R10, RAX, -16); // clean 32-bit total_size (masks hash + dirty + gray bits!)
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_HEAP_LIVE_BYTES));
    add_rr(&mut c, R11, R10);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_LIVE_BYTES), R11);
    // Mark spanned 128-byte lines: rcx = (rax-16-r15)>>7 .. r11 = (rax-16+r10-1-r15)>>7
    c.extend_from_slice(&[0x48, 0x83, 0xE9, 16]); // rcx = rax - 16 - r15
    mov_rr(&mut c, R11, RCX);
    add_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x49, 0x83, 0xEB, 1]); // sub r11, 1
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 7, 0x49, 0xC1, 0xEB, 7]); // shr rcx,7; shr r11,7
    emit_rip_load(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_LINE_MARKS));
    let mc_line_loop = c.len();
    cmp_rr(&mut c, RCX, R11);
    let mc_line_done = emit_jcc_rel32(&mut c, 0x87); // ja
    c.extend_from_slice(&[0xC6, 0x04, 0x0A, 0x01]); // mov byte [rdx+rcx], 1
    add_ri32(&mut c, RCX, 1);
    jmp_local(&mut c, mc_line_loop);
    patch_rel32_here(&mut c, mc_line_done);
    // Push rax onto mark stack if r14 < BSS_ISO_MARK_STACK_CAP; on overflow set GRAY bit 63 on
    // [rax - 16] and BSS_MARK_OVERFLOW = 1 so gc_collect rescans after draining the stack!
    let mc_push_work = c.len();
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP));
    cmp_rr(&mut c, R14, R10);
    let mc_overflow = emit_jcc_rel32(&mut c, 0x83); // jae
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xF5, 0x00]); // mov [r13 + r14*8], rax
    add_ri32(&mut c, R14, 1);
    let mc_done_jmp = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, mc_overflow);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x68, 0xF0, 63]); // bts qword [rax - 16], 63 (GRAY)
    mov_ri64(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MARK_OVERFLOW), R10);
    xor_rr(&mut c, R10, R10);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_GC_EVAC_ACTIVE), R10);
    let mc_done = c.len();
    for j in [mc_ret1, mc_ret2, mc_ret3, mc_ret4, mc_done_jmp] {
        patch_rel32(&mut c, j, mc_done);
    }
    c.push(0xC3); // ret

    // Check large-object list (skip small integer constants < 0x10000 immediately)
    patch_rel32_here(&mut c, mc_check_large1);
    patch_rel32_here(&mut c, mc_check_large2);
    mov_ri64(&mut c, RCX, 0x10000);
    cmp_rr(&mut c, RAX, RCX);
    let mc_large_small = emit_jcc_rel32(&mut c, 0x82); // jb
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_LARGE_LIST));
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
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_HEAP_LIVE_BYTES));
    add_rr(&mut c, R11, R10);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_LIVE_BYTES), R11);
    jmp_local(&mut c, mc_push_work);
    patch_rel32_here(&mut c, mc_large_marked);
    c.push(0xC3);

    align16(&mut c);
    let gc_collect_off = c.len();
    patch_rel32(&mut c, gc_collect_call_patch, gc_collect_off);
    // Push 11 regs -> RSP%16==0, sub rsp, 32
    c.extend_from_slice(&[
        0x53, 0x55, 0x57, 0x56, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56,
        0x41, 0x57, 0x48, 0x83, 0xEC, 32,
    ]);
    // 1. Sticky-Immix mode selection (`rcx`: 0 = auto sticky minor if eligible, 1 = force major):
    //    Minor GC preserves mature epoch marks & LINE_MARKS, scans roots + BSS_REMSET,
    //    promotes young survivors in-place, and reclaims unmarked young lines without touching mature data!
    xor_rr(&mut c, R14, R14); // mark_sp = 0
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MARK_OVERFLOW), R14);
    emit_rip_load(&mut c, &mut patches, R13, WinPatchTarget::Bss(BSS_MARK_STACK));
    emit_rip_load(&mut c, &mut patches, R15, WinPatchTarget::Bss(BSS_HEAP_BASE));
    test_rr(&mut c, RCX, RCX);
    let do_major1 = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, R12, WinPatchTarget::Bss(BSS_GC_EPOCH));
    test_rr(&mut c, R12, R12);
    let do_major2 = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_REMSET_OVERFLOW));
    test_rr(&mut c, RAX, RAX);
    let do_major3 = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_MINOR_COUNT));
    cmp_ri32(&mut c, RAX, 4);
    let do_major4 = emit_jcc_rel32(&mut c, 0x83); // jae
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HEAP_LIVE_BYTES));
    emit_rip_load(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]); // rdx = (limit_lines * 128) / 2
    cmp_rr(&mut c, RAX, RDX);
    let do_major5 = emit_jcc_rel32(&mut c, 0x83); // jae

    // --- MINOR (STICKY) GC PATH ---
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_GC_EVAC_ACTIVE), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REF_BUF_COUNT), RAX);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_MINOR_COUNT));
    add_ri32(&mut c, RAX, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MINOR_COUNT), RAX);
    // Push all remembered mature owners directly onto mark stack so their payloads are scanned for young targets!
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_REMSET_COUNT));
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_REMSET));
    xor_rr(&mut c, R8, R8);
    let rs_loop = c.len();
    cmp_rr(&mut c, R8, RCX);
    let rs_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x04, 0xC3]); // mov rax, [rbx + r8*8]
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x70, 0xF0, 61]); // btr qword [rax - 16], 61
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP));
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
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_REMSET_COUNT));
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_REMSET));
    xor_rr(&mut c, R8, R8);
    let maj_rs_loop = c.len();
    cmp_rr(&mut c, R8, RCX);
    let maj_rs_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x04, 0xC3]); // mov rax, [rbx + r8*8]
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x70, 0xF0, 61]); // btr qword [rax - 16], 61
    add_ri32(&mut c, R8, 1);
    jmp_local(&mut c, maj_rs_loop);
    patch_rel32_here(&mut c, maj_rs_done);
    emit_rip_load(&mut c, &mut patches, R12, WinPatchTarget::Bss(BSS_GC_EPOCH));
    add_ri32(&mut c, R12, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_GC_EPOCH), R12);
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MINOR_COUNT), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_OVERFLOW), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_LIVE_BYTES), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REF_BUF_COUNT), RAX);
    mov_ri64(&mut c, RAX, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_GC_EVAC_ACTIVE), RAX);
    // Zero active prefix of LINE_MARKS (limit_lines / 8 qwords)
    xor_rr(&mut c, RAX, RAX);
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]); // shr rcx, 3
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]);
    // Zero active prefix of BLOCK_META (limit_lines >> 8 bytes)
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_BLOCK_META));
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 8]); // shr rcx, 8 (active blocks)
    c.extend_from_slice(&[0xFC, 0xF3, 0xAA]); // cld; rep stosb
    patch_rel32_here(&mut c, mode_ready);

    // Helper closure to scan a contiguous word range [rbx .. r8)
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
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_STACK_TOP));
    emit_scan_range(&mut c);

    // 4b. Scan Henderson shadow stack (BSS_SHADOW_TOP linked list)
    emit_rip_load(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_SHADOW_TOP));
    let sh_loop = c.len();
    test_rr(&mut c, RSI, RSI);
    let sh_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R9, RSI, 16); // live bitmap ptr
    test_rr(&mut c, R9, R9);
    let sh_next = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, R8, RSI, 8); // count
    xor_rr(&mut c, RBX, RBX); // idx = 0
    let sh_slot_loop = c.len();
    cmp_rr(&mut c, RBX, R8);
    let sh_slots_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]); // word_idx = idx >> 6
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC9]); // mov rax, [r9 + rcx*8]
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let sh_dead_slot = emit_jcc_rel32(&mut c, 0x83); // jae (CF==0 -> bit clear)
    c.extend_from_slice(&[0x48, 0x8B, 0x44, 0xDE, 24]); // mov rax, [rsi + rbx*8 + 24]
    call_local(&mut c, gc_mark_candidate_off);
    patch_rel32_here(&mut c, sh_dead_slot);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, sh_slot_loop);
    patch_rel32_here(&mut c, sh_slots_done);
    patch_rel32_here(&mut c, sh_next);
    mov_rm(&mut c, RSI, RSI, 0); // prev
    jmp_local(&mut c, sh_loop);
    patch_rel32_here(&mut c, sh_done);

    // 4c-4d. Scan isolate globals: main scans PE .bss BSS_GLOBALS + BSS_ARGV_SLOTS;
    //        workers scan their private TLS IsolateState + BSS_GLOBALS!
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_ISO_IS_WORKER));
    test_rr(&mut c, RAX, RAX);
    let gc_worker_globals = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_GLOBALS));
    lea_rm(&mut c, R8, RBX, 8192 * 8);
    emit_scan_range(&mut c);

    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_ARGV_SLOTS));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_ARGC));
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 3]); // shl r8, 3
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);
    let gc_globals_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, gc_worker_globals);
    emit_get_iso(&mut c, &mut patches, RBX);
    lea_rm(&mut c, RBX, RBX, BSS_GLOBALS as i32);
    lea_rm(&mut c, R8, RBX, 8192 * 8);
    emit_scan_range(&mut c);
    patch_rel32_here(&mut c, gc_globals_done);

    // 4d2. Scan per-isolate FLJX dynamic global tables (`BSS_FLJX_GLOBALS_LIST`)
    emit_rip_load(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_FLJX_GLOBALS_LIST));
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

    // 4e. Scan BSS_HANDLERS (BSS_HANDLER_SP * 128B)
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_HANDLERS));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_HANDLER_SP));
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 7]); // shl r8, 7
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);

    // 4f. Scan BSS_EXTENTS (BSS_EXTENT_SP * 32B)
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_EXTENTS));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_EXTENT_SP));
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 5]); // shl r8, 5
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);

    // 4g. Scan BSS_CONTS (BSS_CONT_COUNT * 128B) and BSS_CONT_SNAPS (BSS_CONT_COUNT * 16B)
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_CONTS));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_CONT_COUNT));
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 7]);
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_CONT_SNAPS));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_CONT_COUNT));
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 4]);
    add_rr(&mut c, R8, RBX);
    emit_scan_range(&mut c);

    // 4h. Pin active spawned worker thread closures (prevents UAF & evacuation on detached/running isolates!)
    emit_rip_load(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_ACTIVE_CTXS));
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
    c.extend_from_slice(&[0x4B, 0x8B, 0x74, 0xF5, 0x00]); // mov rsi, [r13 + r14*8] (obj)
    mov_rm(&mut c, RAX, RSI, 0); // header tag
    cmp_ri32(&mut c, RAX, STRING_HEADER as i32);
    let skip_ptr_free1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, BIGINT_HEADER as i32);
    let skip_ptr_free2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, PTR_FREE_BUF_HEADER as i32);
    let skip_ptr_free3 = emit_jcc_rel32(&mut c, 0x84);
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
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, RCX, R10);
    let hdr0_not_immix2 = emit_jcc_rel32(&mut c, 0x83);
    lea_rm(&mut c, R10, RCX, -16);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 15]); // shr r10, 15
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_BLOCK_META));
    c.extend_from_slice(&[0x43, 0x80, 0x0C, 0x13, 0x02]); // or byte [r11 + r10], 2 (PINNED)
    patch_rel32_here(&mut c, hdr0_not_immix1);
    patch_rel32_here(&mut c, hdr0_not_immix2);
    // PTR_FREE_FROZEN_HEADER: pinned for self-interior pointer, zero payload scanning!
    cmp_ri32(&mut c, RAX, PTR_FREE_FROZEN_HEADER as i32);
    let skip_ptr_free4 = emit_jcc_rel32(&mut c, 0x84);
    // REF_FROZEN_HEADER: pinned for self-interior pointer, scan only element slots [rsi+24 .. rsi+24+len*8)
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
    // Scan payload qwords [rsi+8 .. rsi+user_size) with PINNED marking
    mov_rm32(&mut c, R8, RSI, -16);
    c.extend_from_slice(&[0x49, 0x83, 0xE8, 16]); // user_size = total_size - 16
    lea_rm(&mut c, RBX, RSI, 8);
    add_rr(&mut c, R8, RSI); // end = rsi + user_size
    emit_scan_range(&mut c);
    let work_next_jmp = emit_jmp_rel32(&mut c);

    // ANY_BOX_HEADER: skip scalar tags (1..=15, 18, 36..=39); scan only [rsi+16..rsi+24) for heap refs!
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

    // Bitmap-precise tracing for RECORD (fields @ +16), SUM / CLOSURE (prefix @ +16, fields @ +24):
    // never falsely scans scalar i64/f64 fields as pointers!
    patch_rel32_here(&mut c, is_rec_hdr);
    lea_rm(&mut c, RBX, RSI, 16);
    mov_rm(&mut c, R8, RSI, 8); // rem = var_len
    let bm_hdr_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, is_sum_hdr);
    patch_rel32_here(&mut c, is_clo_hdr);
    lea_rm(&mut c, RBX, RSI, 24);
    mov_rm(&mut c, R8, RSI, 8);
    add_ri32(&mut c, R8, -1); // rem = var_len - 1
    patch_rel32_here(&mut c, bm_hdr_ready);
    // bwords = smallest k with (rem - k) <= k * 64 -> n = rem - k
    xor_rr(&mut c, R9, R9);
    let bm_bw_lp = c.len();
    mov_rr(&mut c, RCX, R8);
    sub_rr(&mut c, RCX, R9);
    mov_rr(&mut c, RDX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 6]); // k * 64
    cmp_rr(&mut c, RCX, RDX);
    let bm_bw_done = emit_jcc_rel32(&mut c, 0x86); // jbe
    add_ri32(&mut c, R9, 1);
    jmp_local(&mut c, bm_bw_lp);
    patch_rel32_here(&mut c, bm_bw_done);
    // r8 = n = rem - bwords; rdi = bitmap_ptr = rbx + n*8; r9 = idx = 0
    mov_rr(&mut c, R8, RCX);
    mov_rr(&mut c, RDI, R8);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 3]); // shl rdi, 3
    add_rr(&mut c, RDI, RBX);
    xor_rr(&mut c, R9, R9);
    let bm_field_lp = c.len();
    cmp_rr(&mut c, R9, R8);
    let bm_field_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RCX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 6]); // idx >> 6
    c.extend_from_slice(&[0x48, 0x8B, 0x04, 0xCF]); // mov rax, [rdi + rcx*8]
    mov_rr(&mut c, RCX, R9);
    c.extend_from_slice(&[0x48, 0x0F, 0xA3, 0xC8]); // bt rax, rcx
    let bm_skip_scalar = emit_jcc_rel32(&mut c, 0x83); // jae (bit 0)
    c.extend_from_slice(&[0x4A, 0x8B, 0x04, 0xCB]); // mov rax, [rbx + r9*8]
    c.extend_from_slice(&[0x41, 0x51, 0x41, 0x50, 0x57]); // push r9, r8, rdi
    call_local(&mut c, gc_mark_candidate_off);
    c.extend_from_slice(&[0x5F, 0x41, 0x58, 0x41, 0x59]); // pop rdi, r8, r9
    patch_rel32_here(&mut c, bm_skip_scalar);
    add_ri32(&mut c, R9, 1);
    jmp_local(&mut c, bm_field_lp);
    patch_rel32_here(&mut c, bm_field_done);
    let work_next_jmp2 = emit_jmp_rel32(&mut c);

    // REF_BUF_HEADER: record in ref_bufs (when evac active) & scan element slots WITHOUT pinning!
    patch_rel32_here(&mut c, is_ref_buf);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_GC_EVAC_ACTIVE));
    test_rr(&mut c, RAX, RAX);
    let rb_no_record = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_REF_BUF_COUNT));
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP));
    cmp_rr(&mut c, R10, R11);
    let rb_overflow = emit_jcc_rel32(&mut c, 0x83);
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_ISO_REF_BUF_OFFSET));
    add_rr(&mut c, R11, R13);
    c.extend_from_slice(&[0x4B, 0x89, 0x34, 0xD3]); // mov [r11 + r10*8], rsi
    add_ri32(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REF_BUF_COUNT), R10);
    let rb_rec_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, rb_overflow);
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_GC_EVAC_ACTIVE), RAX);
    patch_rel32_here(&mut c, rb_no_record);
    patch_rel32_here(&mut c, rb_rec_done);
    // Scan element slots [rsi+16 .. rsi+16+len*8) with gc_mark_nopin_off
    mov_rm(&mut c, R8, RSI, 8); // len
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
        skip_ptr_free1, skip_ptr_free2, skip_ptr_free3, skip_ptr_free4,
        skip_any_sc1, skip_any_sc2, skip_any_sc3,
        work_next_jmp, work_next_jmp2, work_next_jmp3, work_next_jmp4,
    ] {
        patch_rel32_here(&mut c, j);
    }
    jmp_local(&mut c, work_loop);
    patch_rel32_here(&mut c, work_done);

    // 5a. Mark-stack overflow gray-rescan loop (zero cost when BSS_MARK_OVERFLOW == 0):
    //     Re-enqueues any live Immix or large object whose bit 63 in [obj - 16] was set on overflow.
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_MARK_OVERFLOW));
    test_rr(&mut c, RAX, RAX);
    let no_mark_overflow = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MARK_OVERFLOW), RAX);
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    xor_rr(&mut c, RBX, RBX); // line idx
    let ov_line_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let ov_line_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x80, 0x3C, 0x1F, 0x00]); // cmp byte [rdi + rbx], 0
    let ov_line_skip = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 7]); // line_idx * 128
    add_rr(&mut c, RCX, R15); // raw ptr
    lea_rm(&mut c, RDX, RCX, 128); // line end
    let ov_slot_lp = c.len();
    cmp_rr(&mut c, RCX, RDX);
    let ov_slot_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, RAX, RCX, 0);
    test_rr(&mut c, RAX, RAX);
    let ov_not_gray = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_rm(&mut c, R9, RCX, 8);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]);
    cmp_ri32(&mut c, R10, GC_MAGIC_HI as i32);
    let ov_not_obj1 = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x45, 0x39, 0xE1]); // cmp r9d, r12d
    let ov_not_obj2 = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP));
    cmp_rr(&mut c, R14, R10);
    let ov_stack_full = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x31, 63]); // btr qword [rcx], 63
    lea_rm(&mut c, RAX, RCX, 16);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xF5, 0x00]); // mov [r13 + r14*8], rax
    add_ri32(&mut c, R14, 1);
    let ov_next_slot = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ov_stack_full);
    mov_ri64(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MARK_OVERFLOW), R10);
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
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_LARGE_LIST));
    let ov_lg_lp = c.len();
    test_rr(&mut c, RCX, RCX);
    let ov_lg_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RCX, 16);
    test_rr(&mut c, RAX, RAX);
    let ov_lg_skip = emit_jcc_rel32(&mut c, 0x89); // jns
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_MARK_STACK_CAP));
    cmp_rr(&mut c, R14, R10);
    let ov_lg_full = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x71, 16, 63]); // btr qword [rcx + 16], 63
    lea_rm(&mut c, RAX, RCX, 32);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xF5, 0x00]);
    add_ri32(&mut c, R14, 1);
    let ov_lg_next = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ov_lg_full);
    mov_ri64(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_MARK_OVERFLOW), R10);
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
    //     Selects fragmented unpinned blocks from current LINE_MARKS + BLOCK_META,
    //     evacuates surviving objects into clean 32 KiB target blocks with bit-63
    //     forwarding pointers, updates all REF_BUF_HEADER slots, and frees entire
    //     evacuated blocks immediately by zeroing their LINE_MARKS slices.
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_GC_EVAC_ACTIVE));
    test_rr(&mut c, RAX, RAX);
    let evac_skip1 = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_REF_BUF_COUNT));
    test_rr(&mut c, RAX, RAX);
    let evac_skip2 = emit_jcc_rel32(&mut c, 0x84);

    // Scan active blocks [0 .. active_blocks) to classify free blocks & unpinned EVAC_CANDIDATEs
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    emit_rip_load(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_BLOCK_META));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE8, 8]); // r8 = active_blocks = limit_lines >> 8
    xor_rr(&mut c, RBX, RBX); // blk = 0
    xor_rr(&mut c, R9, R9); // free_blocks = 0
    xor_rr(&mut c, R14, R14); // cand_blocks = 0
    let blk_scan_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let blk_scan_done = emit_jcc_rel32(&mut c, 0x83);
    // Count live_lines (RCX) & holes (RDX) in block RBX (lines [rbx*256 .. rbx*256+256))
    xor_rr(&mut c, RCX, RCX); // live_lines = 0
    xor_rr(&mut c, RDX, RDX); // holes = 0
    mov_ri64(&mut c, R11, 1); // prev_marked = 1
    mov_rr(&mut c, R10, RBX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 8]); // r10 = blk * 256
    lea_rm(&mut c, RAX, R10, 256); // end_line
    let ln_cnt_lp = c.len();
    cmp_rr(&mut c, R10, RAX);
    let ln_cnt_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x42, 0x80, 0x3C, 0x17, 0x00]); // cmp byte [rdi + r10], 0
    let ln_is_free = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RCX, 1); // live_lines++
    mov_ri64(&mut c, R11, 1); // prev_marked = 1
    let ln_next_jmp = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ln_is_free);
    test_rr(&mut c, R11, R11);
    let ln_already_hole = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RDX, 1); // holes++
    xor_rr(&mut c, R11, R11); // prev_marked = 0
    patch_rel32_here(&mut c, ln_already_hole);
    patch_rel32_here(&mut c, ln_next_jmp);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, ln_cnt_lp);
    patch_rel32_here(&mut c, ln_cnt_done);

    // If live_lines == 0 -> free_blocks++
    test_rr(&mut c, RCX, RCX);
    let blk_has_live = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, R9, 1);
    let blk_next1 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, blk_has_live);
    // Check if unpinned: BLOCK_META[rbx] == 0
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x1E]); // movzx eax, byte [rsi + rbx]
    test_rr(&mut c, RAX, RAX);
    let blk_is_pinned = emit_jcc_rel32(&mut c, 0x85);
    // Mark EVAC_CANDIDATE if holes >= 2 || live_lines < 224
    cmp_ri32(&mut c, RDX, 2);
    let blk_mark_cand = emit_jcc_rel32(&mut c, 0x83); // jae
    cmp_ri32(&mut c, RCX, 224);
    let blk_not_frag = emit_jcc_rel32(&mut c, 0x83); // jae
    patch_rel32_here(&mut c, blk_mark_cand);
    c.extend_from_slice(&[0xC6, 0x04, 0x1E, 0x01]); // mov byte [rsi + rbx], 1 (EVAC_CANDIDATE)
    add_ri32(&mut c, R14, 1);
    patch_rel32_here(&mut c, blk_next1);
    patch_rel32_here(&mut c, blk_is_pinned);
    patch_rel32_here(&mut c, blk_not_frag);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, blk_scan_lp);
    patch_rel32_here(&mut c, blk_scan_done);

    // Must have >= 1 clean free block to evacuate into!
    test_rr(&mut c, R9, R9);
    let evac_skip3 = emit_jcc_rel32(&mut c, 0x84);
    // Fallback for dense line-level internal fragmentation (every line has live+dead small objs):
    // If cand_blocks == 0 && free_blocks >= 2, pick up to free_blocks unpinned live blocks!
    test_rr(&mut c, R14, R14);
    let have_cands = emit_jcc_rel32(&mut c, 0x85);
    cmp_ri32(&mut c, R9, 2);
    let evac_skip4 = emit_jcc_rel32(&mut c, 0x82); // jb
    xor_rr(&mut c, RBX, RBX);
    let fb_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let fb_done1 = emit_jcc_rel32(&mut c, 0x83);
    cmp_rr(&mut c, R14, R9);
    let fb_done2 = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x1E]); // movzx eax, byte [rsi + rbx]
    test_rr(&mut c, RAX, RAX);
    let fb_skip1 = emit_jcc_rel32(&mut c, 0x85);
    // Check if block has at least 1 marked line
    mov_rr(&mut c, R10, RBX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 8]);
    lea_rm(&mut c, RAX, R10, 256);
    let fb_ln_lp = c.len();
    cmp_rr(&mut c, R10, RAX);
    let fb_skip2 = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x42, 0x80, 0x3C, 0x17, 0x00]); // cmp byte [rdi + r10], 0
    let fb_found_live = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, fb_ln_lp);
    patch_rel32_here(&mut c, fb_found_live);
    c.extend_from_slice(&[0xC6, 0x04, 0x1E, 0x01]); // mov byte [rsi + rbx], 1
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

    // Initialize Pass-2 evacuation cursor state in BSS
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_CUR), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_END), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_NEXT_BLK), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_ABORTED), RAX);

    // Iterate over all recorded REF_BUF_HEADER objects: rbp = 0 .. BSS_REF_BUF_COUNT
    xor_rr(&mut c, RBP, RBP);
    let p2_buf_lp = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_REF_BUF_COUNT));
    cmp_rr(&mut c, RBP, RAX);
    let p2_bufs_done = emit_jcc_rel32(&mut c, 0x83);
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_ISO_REF_BUF_OFFSET));
    add_rr(&mut c, R11, R13);
    c.extend_from_slice(&[0x49, 0x8B, 0x1C, 0xEB]); // mov rbx, [r11 + rbp*8] (cur_buf)
    // Follow forwarding pointer if cur_buf itself was already evacuated
    mov_rm(&mut c, RDX, RBX, -8);
    test_rr(&mut c, RDX, RDX);
    let buf_not_fwd = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_ri64(&mut c, R10, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x4C, 0x21, 0xD2]); // and rdx, r10
    mov_rr(&mut c, RBX, RDX);
    patch_rel32_here(&mut c, buf_not_fwd);

    // Iterate slots r8 = 0 .. r9 ([rbx + 8] = len)
    mov_rm(&mut c, R9, RBX, 8);
    xor_rr(&mut c, R8, R8);
    let p2_slot_lp = c.len();
    cmp_rr(&mut c, R8, R9);
    let p2_slots_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x4A, 0x8B, 0x44, 0xC3, 0x10]); // mov rax, [rbx + r8*8 + 16]
    c.extend_from_slice(&[0xA8, 0x0F]); // test al, 15
    let s_next1 = emit_jcc_rel32(&mut c, 0x85);
    test_rr(&mut c, RAX, RAX);
    let s_next2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RCX, RAX);
    sub_rr(&mut c, RCX, R15);
    cmp_ri32(&mut c, RCX, 16);
    let s_next3 = emit_jcc_rel32(&mut c, 0x82);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, RCX, R10);
    let s_next4 = emit_jcc_rel32(&mut c, 0x83);
    // Check BLOCK_META[(rcx - 16) >> 15] == 1 (unpinned EVAC_CANDIDATE)
    lea_rm(&mut c, R10, RCX, -16);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 15]); // shr r10, 15
    emit_rip_load(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_BLOCK_META));
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x0C, 0x16]); // movzx ecx, byte [rsi + r10]
    cmp_ri32(&mut c, RCX, 1);
    let s_next5 = emit_jcc_rel32(&mut c, 0x85);
    // Check [rax - 8]: bit 63 set -> already forwarded!
    mov_rm(&mut c, RDX, RAX, -8);
    test_rr(&mut c, RDX, RDX);
    let s_not_fwd = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_ri64(&mut c, R10, 0x7FFF_FFFF_FFFF_FFFFi64);
    c.extend_from_slice(&[0x4C, 0x21, 0xD2]); // and rdx, r10 -> new_addr
    let s_write_slot = emit_jmp_rel32(&mut c);

    // Not yet forwarded: if evac_aborted != 0, leave unmoved; else verify live & copy!
    patch_rel32_here(&mut c, s_not_fwd);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_EVAC_ABORTED));
    test_rr(&mut c, R10, R10);
    let s_next6 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, R10, RDX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]); // shr r10, 32
    cmp_ri32(&mut c, R10, GC_MAGIC_HI as i32);
    let s_next7 = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x44, 0x39, 0xE2]); // cmp edx, r12d
    let s_next8 = emit_jcc_rel32(&mut c, 0x85); // not live in cur epoch

    // Live object `rax` to evacuate! `r14 = total_size = [rax - 16]` (32-bit clean size)
    mov_rm32(&mut c, R14, RAX, -16);
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_EVAC_CUR));
    mov_rr(&mut c, R11, RDI);
    add_rr(&mut c, R11, R14);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_EVAC_END));
    cmp_rr(&mut c, R11, R10);
    let evac_has_room = emit_jcc_rel32(&mut c, 0x86); // jbe

    // Find next completely clean free target block (`BLOCK_META[t] == 0` && all 256 lines == 0)
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_EVAC_NEXT_BLK));
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 8]); // rcx = active_blocks
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    let find_tgt_lp = c.len();
    cmp_rr(&mut c, R10, RCX);
    let no_tgt_blk = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x42, 0x0F, 0xB6, 0x14, 0x16]); // movzx edx, byte [rsi + r10]
    test_rr(&mut c, RDX, RDX);
    let tgt_busy1 = emit_jcc_rel32(&mut c, 0x85);
    // Verify all 256 bytes of LINE_MARKS[r10*256 .. r10*256+256) are 0 (32 qwords!)
    mov_rr(&mut c, RDX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 8]); // rdx = r10 * 256
    add_rr(&mut c, RDX, RDI); // &LINE_MARKS[r10*256]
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
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    patch_rel32_here(&mut c, tgt_busy1);
    add_ri32(&mut c, R10, 1);
    jmp_local(&mut c, find_tgt_lp);

    // Opportunistic fallback: out of clean target blocks -> set BSS_EVAC_ABORTED = 1
    patch_rel32_here(&mut c, no_tgt_blk);
    mov_ri64(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_ABORTED), R10);
    let s_next9 = emit_jmp_rel32(&mut c);

    // Clean target block `r10` found! Mark EVAC_TARGET (4) and set BSS_EVAC_CUR/END
    patch_rel32_here(&mut c, tgt_is_clean);
    c.extend_from_slice(&[0x42, 0xC6, 0x04, 0x16, 0x04]); // mov byte [rsi + r10], 4 (EVAC_TARGET)
    lea_rm(&mut c, R11, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_NEXT_BLK), R11);
    mov_rr(&mut c, RDI, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 15]); // shl rdi, 15
    add_rr(&mut c, RDI, R15); // new_raw = heap_base + t_blk * 32768
    lea_rm(&mut c, R10, RDI, 32768);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_END), R10);
    mov_rr(&mut c, R11, RDI);
    add_rr(&mut c, R11, R14);

    // Copy object [rax - 16 .. rax - 16 + r14) -> [rdi .. rdi + r14)
    patch_rel32_here(&mut c, evac_has_room);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_CUR), R11);
    lea_rm(&mut c, RDX, RDI, 16); // rdx = new_user_addr
    lea_rm(&mut c, RSI, RAX, -16); // src = old_raw
    mov_rr(&mut c, RCX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3]); // qwords = total_size >> 3
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // cld; rep movsq
    // Install forwarding pointer at [old_obj - 8] = (1<<63) | new_user_addr
    mov_ri64(&mut c, R10, 1i64 << 63);
    mov_rr(&mut c, R11, RDX);
    c.extend_from_slice(&[0x4D, 0x09, 0xD3]); // or r11, r10
    mov_mr(&mut c, RAX, -8, R11);
    // Mark spanned 128-byte lines of new copy [new_raw .. new_raw + r14 - 1] in LINE_MARKS
    lea_rm(&mut c, RCX, RDX, -16);
    sub_rr(&mut c, RCX, R15); // new_raw - heap_base
    mov_rr(&mut c, R11, RCX);
    add_rr(&mut c, R11, R14);
    c.extend_from_slice(&[0x49, 0x83, 0xEB, 1]); // sub r11, 1
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 7, 0x49, 0xC1, 0xEB, 7]); // shr rcx,7; shr r11,7
    emit_rip_load(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    let ev_ln_lp = c.len();
    cmp_rr(&mut c, RCX, R11);
    let ev_ln_done = emit_jcc_rel32(&mut c, 0x87);
    c.extend_from_slice(&[0xC6, 0x04, 0x0E, 0x01]); // mov byte [rsi + rcx], 1
    add_ri32(&mut c, RCX, 1);
    jmp_local(&mut c, ev_ln_lp);
    patch_rel32_here(&mut c, ev_ln_done);
    // Increment BSS_EVAC_COUNT
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_EVAC_COUNT));
    add_ri32(&mut c, R10, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EVAC_COUNT), R10);

    // Update slot in cur_buf (and update cur_buf itself if self-referenced!)
    patch_rel32_here(&mut c, s_write_slot);
    cmp_rr(&mut c, RAX, RBX);
    let not_self_ref = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RBX, RDX);
    patch_rel32_here(&mut c, not_self_ref);
    c.extend_from_slice(&[0x4A, 0x89, 0x54, 0xC3, 0x10]); // mov [rbx + r8*8 + 16], rdx

    for j in [s_next1, s_next2, s_next3, s_next4, s_next5, s_next6, s_next7, s_next8, s_next9] {
        patch_rel32_here(&mut c, j);
    }
    add_ri32(&mut c, R8, 1);
    jmp_local(&mut c, p2_slot_lp);
    patch_rel32_here(&mut c, p2_slots_done);
    add_ri32(&mut c, RBP, 1);
    jmp_local(&mut c, p2_buf_lp);
    patch_rel32_here(&mut c, p2_bufs_done);

    // If evacuation completed without aborting, reclaim ALL evacuated blocks immediately!
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EVAC_ABORTED));
    test_rr(&mut c, RAX, RAX);
    let evac_skip_clear = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_BLOCK_META));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE8, 8]); // active_blocks
    xor_rr(&mut c, RBX, RBX);
    let clr_lp = c.len();
    cmp_rr(&mut c, RBX, R8);
    let clr_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x0F, 0xB6, 0x04, 0x1E]); // movzx eax, byte [rsi + rbx]
    cmp_ri32(&mut c, RAX, 1);
    let clr_next = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_LINE_MARKS));
    mov_rr(&mut c, R10, RBX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 8]); // r10 = blk * 256
    add_rr(&mut c, RDI, R10);
    mov_ri64(&mut c, RCX, 32); // 32 qwords = 256 bytes
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]); // cld; rep stosq
    patch_rel32_here(&mut c, clr_next);
    add_ri32(&mut c, RBX, 1);
    jmp_local(&mut c, clr_lp);
    patch_rel32_here(&mut c, clr_done);

    for j in [evac_skip1, evac_skip2, evac_skip3, evac_skip4, evac_skip5, evac_skip_clear] {
        patch_rel32_here(&mut c, j);
    }

    // 6. Sweep BSS_LARGE_LIST: VirtualFree any unmarked large objects!
    emit_rip_lea(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_LARGE_LIST));
    let large_sweep_loop = c.len();
    mov_rm(&mut c, RSI, RBX, 0);
    test_rr(&mut c, RSI, RSI);
    let large_sweep_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RDX, RSI, 24); // [user-8] = magic|epoch
    c.extend_from_slice(&[0x44, 0x39, 0xE2]); // cmp edx, r12d
    let large_keep = emit_jcc_rel32(&mut c, 0x84);
    // Dead large object: unlink and VirtualFree(rsi, 0, MEM_RELEASE=0x8000)
    mov_rm(&mut c, RAX, RSI, 0);
    mov_mr(&mut c, RBX, 0, RAX);
    mov_rr(&mut c, RCX, RSI);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    jmp_local(&mut c, large_sweep_loop);
    patch_rel32_here(&mut c, large_keep);
    mov_rr(&mut c, RBX, RSI);
    jmp_local(&mut c, large_sweep_loop);
    patch_rel32_here(&mut c, large_sweep_done);

    // 7. Clear remembered set, reset Immix hole scanner & set BSS_HEAP_ALLOCATED = BSS_HEAP_LIVE_BYTES
    xor_rr(&mut c, RAX, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_COUNT), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_CUR), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_END), RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_IMMIX_SCAN_LINE), RAX);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HEAP_LIVE_BYTES));
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED), RAX);
    // Adaptive heap horizon: monotonically grow clamp(max(old_limit, align_block(live_bytes * 2)), 48 MiB, 1 GiB)
    c.extend_from_slice(&[0x48, 0xC1, 0xE8, 6]); // rax = (live_bytes * 2) >> 7
    add_ri32(&mut c, RAX, 511);
    c.extend_from_slice(&[0x48, 0x81, 0xE0, 0x00, 0xFF, 0xFF, 0xFF]); // and rax, -256
    emit_rip_load(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    cmp_rr(&mut c, RAX, RDX);
    let lim_ge_min = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RAX, RDX);
    patch_rel32_here(&mut c, lim_ge_min);
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_ISO_TOTAL_LINES));
    cmp_rr(&mut c, RAX, R8);
    let lim_le_max = emit_jcc_rel32(&mut c, 0x86);
    mov_rr(&mut c, RAX, R8);
    patch_rel32_here(&mut c, lim_le_max);
    // Demand-commit newly expanded Immix heap pages [old_limit*128 .. new_limit*128)
    cmp_rr(&mut c, RAX, RDX);
    let no_grow_commit = emit_jcc_rel32(&mut c, 0x86); // jbe
    mov_rr(&mut c, RBX, RAX); // save new_limit
    mov_rr(&mut c, RCX, RDX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 7]); // old_bytes = old_limit * 128
    add_rr(&mut c, RCX, R15); // addr = heap_base + old_bytes
    mov_rr(&mut c, RDX, RBX);
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    sub_rr(&mut c, RDX, R8);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 7]); // delta_bytes = (new_limit - old_limit) * 128
    mov_ri64(&mut c, R8, 0x1000); // MEM_COMMIT
    mov_ri64(&mut c, R9, 0x04); // PAGE_READWRITE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let grow_ok = emit_jcc_rel32(&mut c, 0x85);
    // Commit failed: keep previous committed horizon so bump_alloc never touches uncommitted pages.
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    let grow_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, grow_ok);
    mov_rr(&mut c, RAX, RBX);
    patch_rel32_here(&mut c, grow_done);
    patch_rel32_here(&mut c, no_grow_commit);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE), RAX);
    c.extend_from_slice(&[
        0x48, 0x83, 0xC4, 32, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x41, 0x59, 0x41,
        0x58, 0x5A, 0x5E, 0x5F, 0x5D, 0x5B, 0xC3,
    ]);

    // -------------------------------------------------------------------------
    // 2. Per-Isolate `rt_shadow_push(frame: rcx)` & `rt_shadow_pop()` & `rt_write_barrier()`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_shadow_push = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_SHADOW_TOP));
    mov_mr(&mut c, RCX, 0, RAX);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SHADOW_TOP), RCX);
    c.push(0xC3);

    align16(&mut c);
    let rt_shadow_pop = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_SHADOW_TOP));
    test_rr(&mut c, RAX, RAX);
    let shadow_empty = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RAX, 0);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SHADOW_TOP), RAX);
    patch_rel32_here(&mut c, shadow_empty);
    c.push(0xC3);

    // Sticky-Immix generational write barrier: `rt_write_barrier(owner: rcx, val: rdx)`
    // Fast-path (~6 cycles): if owner is young (epoch != BSS_GC_EPOCH), return immediately.
    // If owner is mature and val is a young heap pointer, append owner to isolate's BSS_REMSET.
    align16(&mut c);
    let rt_write_barrier = c.len();
    let mut wb_ret = Vec::new();
    test_rr(&mut c, RCX, RCX);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84));
    c.extend_from_slice(&[0xF6, 0xC1, 0x0F]); // test cl, 15
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85));
    test_rr(&mut c, RDX, RDX);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84));
    c.extend_from_slice(&[0xF6, 0xC2, 0x0F]); // test dl, 15
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85));
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_GC_EPOCH));
    test_rr(&mut c, R8, R8);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84)); // no mature objects yet
    // Check owner header: [rcx - 8] must have GC_MAGIC_HI and epoch == r8d
    mov_rm(&mut c, RAX, RCX, -8);
    mov_rr(&mut c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 32]); // shr r9, 32
    cmp_ri32(&mut c, R9, GC_MAGIC_HI as i32);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85));
    c.extend_from_slice(&[0x44, 0x39, 0xC0]); // cmp eax, r8d
    wb_ret.push(emit_jcc_rel32(&mut c, 0x85)); // owner is young -> fast return!
    // Owner is MATURE. Check if val is in isolate's Immix heap:
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_HEAP_BASE));
    mov_rr(&mut c, R10, RDX);
    sub_rr(&mut c, R10, R9);
    cmp_ri32(&mut c, R10, 16);
    let wb_val_not_immix1 = emit_jcc_rel32(&mut c, 0x82);
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 7]); // shl r11, 7 (committed Immix bytes)
    cmp_rr(&mut c, R10, R11);
    let wb_val_not_immix2 = emit_jcc_rel32(&mut c, 0x83);
    // val is in Immix heap: check if val is already mature
    mov_rm(&mut c, RAX, RDX, -8);
    c.extend_from_slice(&[0x44, 0x39, 0xC0]); // cmp eax, r8d
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84)); // already mature -> return
    let wb_record = emit_jmp_rel32(&mut c);
    // val not in Immix heap: only record if large list is non-empty and val >= 0x10000
    patch_rel32_here(&mut c, wb_val_not_immix1);
    patch_rel32_here(&mut c, wb_val_not_immix2);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_LARGE_LIST));
    test_rr(&mut c, R10, R10);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x84));
    mov_ri64(&mut c, R11, 0x10000);
    cmp_rr(&mut c, RDX, R11);
    wb_ret.push(emit_jcc_rel32(&mut c, 0x82));
    // Record owner in isolate's private BSS_REMSET (completely lock-free, O(1) bit-61 dedup!)
    patch_rel32_here(&mut c, wb_record);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x61, 0xF0, 61]); // bt qword [rcx - 16], 61
    wb_ret.push(emit_jcc_rel32(&mut c, 0x82)); // jc wb_end (already remembered!)
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_REMSET_COUNT));
    cmp_ri32(&mut c, R9, REMSET_CAPACITY);
    let wb_overflow = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x48, 0x0F, 0xBA, 0x69, 0xF0, 61]); // bts qword [rcx - 16], 61
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_REMSET));
    c.extend_from_slice(&[0x4B, 0x89, 0x0C, 0xCA]); // mov [r10 + r9*8], rcx
    add_ri32(&mut c, R9, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_COUNT), R9);
    wb_ret.push(emit_jmp_rel32(&mut c));
    patch_rel32_here(&mut c, wb_overflow);
    mov_ri64(&mut c, R9, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_REMSET_OVERFLOW), R9);
    let wb_end = c.len();
    for j in wb_ret {
        patch_rel32(&mut c, j, wb_end);
    }
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 3. `rt_load_global(bid: rcx)` & `rt_store_global(bid: rcx, val: rdx)`
    //    Main isolate uses PE .bss BSS_GLOBALS; workers use private TLS IsolateState + BSS_GLOBALS!
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_load_global = c.len();
    and_ri32(&mut c, RCX, 8191);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_IS_WORKER));
    test_rr(&mut c, R10, R10);
    let lg_worker = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_GLOBALS));
    let lg_do = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, lg_worker);
    emit_get_iso(&mut c, &mut patches, RAX);
    lea_rm(&mut c, RAX, RAX, BSS_GLOBALS as i32);
    patch_rel32_here(&mut c, lg_do);
    add_rr(&mut c, RAX, RCX);
    mov_rm(&mut c, RAX, RAX, 0);
    c.push(0xC3);

    align16(&mut c);
    let rt_store_global = c.len();
    and_ri32(&mut c, RCX, 8191);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_IS_WORKER));
    test_rr(&mut c, R10, R10);
    let sg_worker = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_GLOBALS));
    let sg_do = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, sg_worker);
    emit_get_iso(&mut c, &mut patches, RAX);
    lea_rm(&mut c, RAX, RAX, BSS_GLOBALS as i32);
    patch_rel32_here(&mut c, sg_do);
    add_rr(&mut c, RAX, RCX);
    mov_mr(&mut c, RAX, 0, RDX);
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 4. `rt_const_string(idx: rcx)` & `rt_const_bigint(idx: rcx)` (RIP-relative `.rodata`)
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_const_string = c.len();
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Rodata(0));
    mov_rm(&mut c, R11, R10, 0); // strings table offset
    add_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_rr(&mut c, R11, RCX);
    mov_rm(&mut c, RAX, R11, 0);
    add_rr(&mut c, RAX, R10);
    c.push(0xC3);

    align16(&mut c);
    let rt_const_bigint = c.len();
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Rodata(0));
    mov_rm(&mut c, R11, R10, 8); // bigints table offset
    add_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_rr(&mut c, R11, RCX);
    mov_rm(&mut c, RAX, R11, 0);
    add_rr(&mut c, RAX, R10);
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 5. `rt_alloc_string(ptr: rcx, len: rdx) -> rax`
    //    Preserves non-volatile rbx, rdi, rsi, r12, r13.
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_alloc_string = c.len();
    // push rbx, rdi, rsi, r12, r13 (5 pushes -> RSP%16==0!)
    c.extend_from_slice(&[0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55]);
    mov_rr(&mut c, R12, RCX); // src
    mov_rr(&mut c, R13, RDX); // len
    lea_rm(&mut c, RCX, R13, 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RBX, RAX);
    mov_ri64(&mut c, RAX, STRING_HEADER as i64);
    mov_mr(&mut c, RBX, 0, RAX);
    mov_mr(&mut c, RBX, 8, R13);
    lea_rm(&mut c, RDI, RBX, 16);
    mov_rr(&mut c, RSI, R12);
    mov_rr(&mut c, RCX, R13);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // mov byte [rdi], 0
    mov_rr(&mut c, RAX, RBX);
    c.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);

    // 5a. `rt_clone_bigint(ro_ptr: rcx) -> rax` (clones immutable rodata BigInt onto isolate GC heap)
    align16(&mut c);
    let rt_clone_bigint = c.len();
    c.extend_from_slice(&[0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55]); // push rbx, rdi, rsi, r12, r13
    mov_rr(&mut c, R12, RCX); // src rodata BigInt
    c.extend_from_slice(&[0x45, 0x8B, 0x6C, 0x24, 0x08]); // mov r13d, [r12 + 8] (limb count)
    c.extend_from_slice(&[0x49, 0xC1, 0xE5, 2]); // shl r13, 2
    add_ri32(&mut c, R13, 16); // payload_bytes = 16 + len * 4
    mov_rr(&mut c, RCX, R13);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RBX, RAX);
    mov_rr(&mut c, RDI, RBX);
    mov_rr(&mut c, RSI, R12);
    mov_rr(&mut c, RCX, R13);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    mov_rr(&mut c, RAX, RBX);
    c.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);

    // -------------------------------------------------------------------------
    // 5b. Internal `parse_argv()`: tokenize GetCommandLineA() into BSS_ARGV_SLOTS
    // -------------------------------------------------------------------------
    align16(&mut c);
    let parse_argv_off = c.len();
    patch_rel32(&mut c, parse_argv_call, parse_argv_off);
    // push rbx, r12, r13, r14, r15 (5 pushes -> RSP%16==0); sub rsp, 32
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 32]);
    emit_iat_call(&mut c, &mut patches, WinImport::GetCommandLineA);
    mov_rr(&mut c, R12, RAX); // cursor p
    xor_rr(&mut c, R13, R13); // argc = 0
    emit_rip_lea(&mut c, &mut patches, R14, WinPatchTarget::Bss(BSS_ARGV_SLOTS));

    let argv_skip_ws = c.len();
    movzx_byte(&mut c, RAX, R12, 0);
    cmp_ri32(&mut c, RAX, 0);
    let argv_done = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, b' ' as i32);
    let argv_ws1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, b'\t' as i32);
    let argv_ws2 = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, argv_ws1);
    add_ri32(&mut c, R12, 1);
    jmp_local(&mut c, argv_skip_ws);

    patch_rel32_here(&mut c, argv_ws2);
    cmp_ri32(&mut c, R13, ARGV_CAPACITY);
    let argv_full = emit_jcc_rel32(&mut c, 0x83); // jae done
    cmp_ri32(&mut c, RAX, b'"' as i32);
    let argv_unquoted = emit_jcc_rel32(&mut c, 0x85);
    // Quoted token: skip opening quote, scan to closing '"' or NUL
    add_ri32(&mut c, R12, 1);
    mov_rr(&mut c, RBX, R12); // start
    let q_loop = c.len();
    movzx_byte(&mut c, RAX, R12, 0);
    cmp_ri32(&mut c, RAX, 0);
    let q_end_nul = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, b'"' as i32);
    let q_end_quote = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, R12, 1);
    jmp_local(&mut c, q_loop);
    patch_rel32_here(&mut c, q_end_quote);
    mov_rr(&mut c, R15, R12);
    sub_rr(&mut c, R15, RBX); // len
    add_ri32(&mut c, R12, 1); // skip closing quote
    let q_store = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, q_end_nul);
    mov_rr(&mut c, R15, R12);
    sub_rr(&mut c, R15, RBX);
    let q_store2 = emit_jmp_rel32(&mut c);

    // Unquoted token: scan to space, tab, or NUL
    patch_rel32_here(&mut c, argv_unquoted);
    mov_rr(&mut c, RBX, R12);
    let uq_loop = c.len();
    movzx_byte(&mut c, RAX, R12, 0);
    cmp_ri32(&mut c, RAX, 0);
    let uq_done1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, b' ' as i32);
    let uq_done2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, b'\t' as i32);
    let uq_done3 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, R12, 1);
    jmp_local(&mut c, uq_loop);
    for j in [uq_done1, uq_done2, uq_done3] {
        patch_rel32_here(&mut c, j);
    }
    mov_rr(&mut c, R15, R12);
    sub_rr(&mut c, R15, RBX);

    patch_rel32_here(&mut c, q_store);
    patch_rel32_here(&mut c, q_store2);
    mov_rr(&mut c, RCX, RBX);
    mov_rr(&mut c, RDX, R15);
    call_local(&mut c, rt_alloc_string);
    mov_rr(&mut c, R10, R13);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 3]); // shl r10, 3
    add_rr(&mut c, R10, R14);
    mov_mr(&mut c, R10, 0, RAX);
    add_ri32(&mut c, R13, 1);
    jmp_local(&mut c, argv_skip_ws);

    patch_rel32_here(&mut c, argv_done);
    patch_rel32_here(&mut c, argv_full);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ARGC), R13);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 32, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // -------------------------------------------------------------------------
    // 6-8. Aggregate allocator (Win64 internal calling convention):
    //      `r10 = header, rcx = n, rdx = bitmap_ptr, r8 = fields_ptr,
    //       r9 = prefix, r11 = has_prefix (0 or 1)`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let alloc_aggregate_off = c.len();
    // push rbx, rdi, rsi, r12, r13, r14, r15 (7 pushes -> RSP%16==0!)
    c.extend_from_slice(&[0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    mov_rr(&mut c, RBX, R10); // header
    mov_rr(&mut c, R14, RCX); // n
    mov_rr(&mut c, R15, RDX); // bitmap_ptr
    mov_rr(&mut c, RSI, R8); // fields_ptr
    mov_rr(&mut c, R12, R14);
    c.extend_from_slice(&[0x49, 0x83, 0xC4, 63, 0x49, 0xC1, 0xEC, 6]); // bitmap_words = (n+63)>>6
    mov_rr(&mut c, R13, R14);
    add_rr(&mut c, R13, R12);
    add_rr(&mut c, R13, R11); // var_len
    mov_rr(&mut c, RCX, R13);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3, 0x48, 0x83, 0xC1, 16]); // 16 + var_len*8
    // Preserve r9 (prefix) and r11 (has_prefix) across bump_alloc!
    // Wait: bump_alloc clobbers r11! Save r11 in RDI temporarily, r9 is preserved by bump_alloc.
    mov_rr(&mut c, RDI, R11);
    call_local(&mut c, bump_alloc_off);
    mov_mr(&mut c, RAX, 0, RBX);
    mov_mr(&mut c, RAX, 8, R13);
    mov_rr(&mut c, R10, RDI); // has_prefix
    lea_rm(&mut c, RDI, RAX, 16);
    test_rr(&mut c, R10, R10);
    let no_prefix = emit_jcc_rel32(&mut c, 0x84);
    mov_mr(&mut c, RDI, 0, R9);
    add_ri32(&mut c, RDI, 8);
    patch_rel32_here(&mut c, no_prefix);
    mov_rr(&mut c, RCX, R14); // field count
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // cld; rep movsq (fields)
    mov_rr(&mut c, RSI, R15); // bitmap_ptr
    test_rr(&mut c, RSI, RSI);
    let no_bitmap = emit_jcc_rel32(&mut c, 0x84); // jz
    mov_rr(&mut c, RCX, R12); // bitmap_words
    c.extend_from_slice(&[0xF3, 0x48, 0xA5]); // rep movsq (bitmap)
    patch_rel32_here(&mut c, no_bitmap);
    c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);

    // `rt_alloc_record(n: rcx, bitmap_ptr: rdx, fields_ptr: r8) -> rax`
    align16(&mut c);
    let rt_alloc_record = c.len();
    mov_ri64(&mut c, R10, 33); // NATIVE_RECORD
    xor_rr(&mut c, R11, R11); // no prefix
    jmp_local(&mut c, alloc_aggregate_off);

    // `rt_alloc_sum(tag: rcx, n: rdx, bitmap_ptr: r8, fields_ptr: r9) -> rax`
    align16(&mut c);
    let rt_alloc_sum = c.len();
    mov_rr(&mut c, RAX, RCX); // tag
    mov_rr(&mut c, RCX, RDX); // n
    mov_rr(&mut c, RDX, R8); // bitmap_ptr
    mov_rr(&mut c, R8, R9); // fields_ptr
    mov_rr(&mut c, R9, RAX); // prefix = tag
    mov_ri64(&mut c, R10, 34); // NATIVE_SUM
    mov_ri64(&mut c, R11, 1);
    jmp_local(&mut c, alloc_aggregate_off);

    // `rt_alloc_closure(code_ptr: rcx, bitmap_ptr: rdx, n: r8, caps_ptr: r9) -> rax`
    align16(&mut c);
    let rt_alloc_closure = c.len();
    mov_rr(&mut c, RAX, RCX); // code_ptr
    mov_rr(&mut c, RCX, R8); // n
    // rdx is already bitmap_ptr
    mov_rr(&mut c, R8, R9); // caps_ptr
    mov_rr(&mut c, R9, RAX); // prefix = code_ptr
    mov_ri64(&mut c, R10, CLOSURE_HEADER as i64);
    mov_ri64(&mut c, R11, 1);
    jmp_local(&mut c, alloc_aggregate_off);

    // -------------------------------------------------------------------------
    // 9. `rt_patch_closure(cl: rcx, idx: rdx, val: r8)`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_patch_closure = c.len();
    mov_rr(&mut c, R9, RCX); // preserve owner for write barrier
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 3]); // shl rdx, 3
    add_rr(&mut c, R9, RDX);
    mov_mr(&mut c, R9, 24, R8);
    mov_rr(&mut c, RDX, R8); // (rcx=closure, rdx=val)
    jmp_local(&mut c, rt_write_barrier);

    // -------------------------------------------------------------------------
    // 10. `rt_box(type_tag: rcx, payload: rdx) -> rax`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_box = c.len();
    // push r12, r13 (even -> sub rsp, 8 to align)
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 8]);
    mov_rr(&mut c, R12, RCX);
    mov_rr(&mut c, R13, RDX);
    mov_ri64(&mut c, RCX, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, ANY_BOX_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, R12);
    mov_mr(&mut c, RAX, 16, R13);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 8, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    // -------------------------------------------------------------------------
    // 11. `rt_try_cast(boxed: rcx, expected_tag: rdx) -> Option payload`
    // -------------------------------------------------------------------------
    c.resize(c.len().next_multiple_of(8), 0x90);
    let try_cast_ref_bitmap_off = c.len();
    c.extend_from_slice(&1u64.to_le_bytes()); // 1-bit GC bitmap for heap-ref payloads in Some(payload)
    align16(&mut c);
    let rt_try_cast = c.len();
    test_rr(&mut c, RCX, RCX);
    let null = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RCX, 8);
    emit_native_tag_difference(&mut c, RAX, RDX, R8);
    let none = emit_jcc_rel32(&mut c, 0x85);
    // Some(payload): pass 1-bit ref bitmap when actual_tag is a heap reference (>= 16 && != 18 && !(36..=39))
    mov_rm(&mut c, RAX, RCX, 8);
    lea_rm(&mut c, R9, RCX, 16);
    xor_rr(&mut c, R8, R8);
    cmp_ri32(&mut c, RAX, 16);
    let tc_scalar1 = emit_jcc_rel32(&mut c, 0x82); // jb
    cmp_ri32(&mut c, RAX, 18);
    let tc_scalar2 = emit_jcc_rel32(&mut c, 0x84); // je (Symbol)
    cmp_ri32(&mut c, RAX, 36);
    let tc_is_ref = emit_jcc_rel32(&mut c, 0x82); // jb
    cmp_ri32(&mut c, RAX, 39);
    let tc_scalar3 = emit_jcc_rel32(&mut c, 0x86); // jbe (OS handles 36..=39)
    patch_rel32_here(&mut c, tc_is_ref);
    emit_lea_text_local(&mut c, R8, try_cast_ref_bitmap_off);
    patch_rel32_here(&mut c, tc_scalar1);
    patch_rel32_here(&mut c, tc_scalar2);
    patch_rel32_here(&mut c, tc_scalar3);
    mov_ri64(&mut c, RCX, 1);
    mov_ri64(&mut c, RDX, 1);
    jmp_local(&mut c, rt_alloc_sum);
    patch_rel32_here(&mut c, null);
    patch_rel32_here(&mut c, none);
    xor_rr(&mut c, RCX, RCX);
    xor_rr(&mut c, RDX, RDX);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    jmp_local(&mut c, rt_alloc_sum);

    // -------------------------------------------------------------------------
    // 12. Native `try`/`raise`/`with-delimiter`/`call/cc`/`extent`/`scratch`
    // -------------------------------------------------------------------------
    // `rt_try_push(saved_regs: rcx, catch_rip: rdx, handler_cl: r8, expected_tag: r9)`
    align16(&mut c);
    let rt_try_push = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HANDLER_SP));
    cmp_ri32(&mut c, RAX, HANDLER_CAPACITY);
    let handlers_full = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, handlers_full, allocation_failed);
    mov_rr(&mut c, R10, RAX);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (*128)
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_HANDLERS));
    add_rr(&mut c, R10, R11);
    for i in 0..9 {
        mov_rm(&mut c, RAX, RCX, i * 8);
        mov_mr(&mut c, R10, i * 8, RAX);
    }
    mov_mr(&mut c, R10, 72, RDX); // saved_rip = catch_rip
    mov_mr(&mut c, R10, 80, R9); // expected_tag (0 = Any catch-all)
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_SHADOW_TOP));
    mov_mr(&mut c, R10, 88, RAX);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_SCRATCH_SP));
    mov_mr(&mut c, R10, 96, RAX);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    mov_mr(&mut c, R10, 104, RAX);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_NEXT_HANDLER_ID));
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax (1-based handler_id)
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_NEXT_HANDLER_ID), RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 16]); // shl rax, 16
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_DELIM_SP));
    c.extend_from_slice(&[0x4C, 0x09, 0xD8]); // or rax, r11 -> (handler_id << 16) | delim_sp
    mov_mr(&mut c, R10, 112, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R10, 120, RAX);
    c.push(0xC3);

    align16(&mut c);
    let rt_try_pop = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HANDLER_SP));
    test_rr(&mut c, RAX, RAX);
    let pop_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]); // dec rax
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), RAX);
    patch_rel32_here(&mut c, pop_done);
    c.push(0xC3);

    // `rt_raise(boxed_err: rcx) -> *const RestorePlan`
    align16(&mut c);
    let rt_raise = c.len();
    xor_rr(&mut c, RDX, RDX); // silent on uncaught user raise
    let ordinary_raise = emit_jmp_rel32(&mut c);
    let raise_diagnostic_off = c.len();
    mov_ri64(&mut c, RDX, 1); // print diagnostic on uncaught runtime trap / IO error
    patch_rel32_here(&mut c, ordinary_raise);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HANDLER_SP));
    let find_handler = c.len();
    test_rr(&mut c, RAX, RAX);
    let has_handler = emit_jcc_rel32(&mut c, 0x85);
    // Uncaught! Print diagnostic to stderr if rdx != 0, then ExitProcess(1).
    test_rr(&mut c, RDX, RDX);
    let silent_exit = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0, 0x48, 0x83, 0xEC, 48]);
    mov_rm(&mut c, R12, RCX, 16); // Flisp String ptr
    // GetStdHandle(STD_ERROR_HANDLE = -12)
    mov_ri64(&mut c, RCX, -12);
    emit_iat_call(&mut c, &mut patches, WinImport::GetStdHandle);
    mov_rr(&mut c, R13, RAX);
    // WriteFile(stderr, str+16, len, &BSS_IO_TMP, NULL)
    mov_rr(&mut c, RCX, R13);
    lea_rm(&mut c, RDX, R12, 16);
    mov_rm(&mut c, R8, R12, 8);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_IO_TMP));
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::WriteFile);
    // Write newline
    mov_ri64(&mut c, RAX, i64::from(b'\n'));
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_RUNTIME_SCRATCH), RAX);
    mov_rr(&mut c, RCX, R13);
    emit_rip_lea(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_RUNTIME_SCRATCH));
    mov_ri64(&mut c, R8, 1);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_IO_TMP));
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::WriteFile);
    patch_rel32_here(&mut c, silent_exit);
    c.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0, 0x48, 0x83, 0xEC, 32]);
    mov_ri64(&mut c, RCX, 1);
    emit_iat_call(&mut c, &mut patches, WinImport::ExitProcess);
    c.extend_from_slice(&[0x0F, 0x0B]);

    patch_rel32_here(&mut c, has_handler);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]); // dec rax
    mov_rr(&mut c, R8, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 7]); // *128
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_HANDLERS));
    add_rr(&mut c, R8, R9);
    mov_rm(&mut c, R10, R8, 80); // expected_tag
    test_rr(&mut c, R10, R10);
    let catch_all = emit_jcc_rel32(&mut c, 0x84);
    test_rr(&mut c, RCX, RCX);
    let missing_val = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32(&mut c, missing_val, find_handler);
    mov_rm(&mut c, R11, RCX, 8); // actual_tag
    emit_native_tag_difference(&mut c, R11, R10, R9);
    let mismatch = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32(&mut c, mismatch, find_handler);
    mov_rm(&mut c, RCX, RCX, 16); // unbox payload for matching typed handler
    patch_rel32_here(&mut c, catch_all);
    // Keep matched handler slot `idx` alive (`BSS_HANDLER_SP = idx + 1`) and root `err` at `[R8 + 120]`
    // so any `try` or GC inside dynamic-extent exit hooks cannot overwrite or collect it!
    lea_rm(&mut c, R11, RAX, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), R11);
    mov_mr(&mut c, R8, 120, RCX);
    // Unwind any dynamic extents entered inside the unwound `try` body (running exit hooks!)
    mov_rm(&mut c, R10, R8, 104); // saved_extent_sp
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_EXTENT_SP));
    cmp_rr(&mut c, R11, R10);
    let ext_ok = emit_jcc_rel32(&mut c, 0x86); // jbe ext_ok
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56]); // push r12, r13, r14 (24B + 8B ret = 32B)
    c.extend_from_slice(&[0x48, 0x83, 0xEC, 0x20]); // sub rsp, 32 (Win64 shadow space; 16B aligned)
    mov_rr(&mut c, R12, R8);
    mov_rr(&mut c, R13, RAX); // preserve matched handler idx
    mov_rr(&mut c, R14, R10);
    let ext_loop = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    cmp_rr(&mut c, RAX, R14);
    let ext_done = emit_jcc_rel32(&mut c, 0x86); // jbe ext_done
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]); // dec rax
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EXTENT_SP), RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // *32
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_EXTENTS));
    add_rr(&mut c, RAX, R9);
    mov_rm(&mut c, RCX, RAX, 8); // exit closure
    test_rr(&mut c, RCX, RCX);
    let ext_skip_call = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RCX, 16); // code ptr
    c.extend_from_slice(&[0xFF, 0xD0]); // call rax
    patch_rel32_here(&mut c, ext_skip_call);
    let ext_back = emit_jmp_rel32(&mut c);
    patch_rel32(&mut c, ext_back, ext_loop);
    patch_rel32_here(&mut c, ext_done);
    mov_rr(&mut c, R8, R12);
    mov_rr(&mut c, RAX, R13);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 0x20]); // add rsp, 32
    c.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C]); // pop r14, r13, r12
    patch_rel32_here(&mut c, ext_ok);
    // Now pop matched handler `idx`, reload possibly GC-relocated `err`, and unwind shadow/scratch/delim.
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), RAX);
    mov_rm(&mut c, RCX, R8, 120);
    mov_rm(&mut c, RAX, R8, 88);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SHADOW_TOP), RAX);
    // O(1) unwind of any active `with-scratch` frames entered inside the unwound `try` body
    mov_rm(&mut c, R10, R8, 96); // saved_scratch_sp
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_SCRATCH_SP));
    cmp_rr(&mut c, R11, R10);
    let scratch_ok = emit_jcc_rel32(&mut c, 0x86); // jbe scratch_ok
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_SP), R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 3]); // shl r10, 3
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_SCRATCH_MARKS));
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, R10, R10, 0);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_CUR), R10);
    patch_rel32_here(&mut c, scratch_ok);
    // Expire any abandoned delimiters entered inside the unwound `try` body
    mov_rm(&mut c, R10, R8, 112); // (handler_id << 16) | saved_delim_sp
    and_ri32(&mut c, R10, 0xFFFF); // saved_delim_sp
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_DELIM_SP));
    cmp_rr(&mut c, R11, R10);
    let delim_ok = emit_jcc_rel32(&mut c, 0x86); // jbe delim_ok
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_SP), R10);
    patch_rel32_here(&mut c, delim_ok);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_RESTORE_PLAN));
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R9, 0, RAX);
    mov_mr(&mut c, R9, 8, RAX);
    mov_mr(&mut c, R9, 16, RAX);
    mov_mr(&mut c, R9, 24, RCX);
    for i in 0..10 {
        mov_rm(&mut c, RAX, R8, i * 8);
        mov_mr(&mut c, R9, 32 + i * 8, RAX);
    }
    mov_rr(&mut c, RAX, R9);
    c.push(0xC3);

    // Helper: `box_and_raise_diagnostic(str_ptr: rcx) -> *const RestorePlan`
    align16(&mut c);
    let box_static_str_raise_off = c.len();
    c.extend_from_slice(&[0x48, 0x83, 0xEC, 40]); // align + shadow
    mov_rr(&mut c, RDX, RCX);
    mov_ri64(&mut c, RCX, flisp_ir::native_type_tag(&Type::String) as i64);
    call_local(&mut c, rt_box);
    mov_rr(&mut c, RCX, RAX);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 40]);
    jmp_local(&mut c, raise_diagnostic_off);

    // `rt_raise_trap(trap_code: rcx, detail: rdx, context: r8) -> *const RestorePlan`
    let rt_raise_trap = emit_win_raise_trap(
        &mut c,
        &mut patches,
        bump_alloc_off,
        box_static_str_raise_off,
        rt_box,
        raise_diagnostic_off,
    );

    align16(&mut c);
    let rt_set_top_error = c.len();
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_TOP_ERR), RCX);
    c.push(0xC3);

    // `rt_delim_push(delim_rsp: rcx) -> delim_id` (1-based, never 0)
    align16(&mut c);
    let rt_delim_push = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_DELIM_NEXT));
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_NEXT), RAX);
    mov_rr(&mut c, R8, RAX);
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_DELIM_SP));
    cmp_ri32(&mut c, R9, DELIM_CAPACITY);
    let delim_overflow = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, delim_overflow, allocation_failed);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xFF, 0xC1]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_SP), R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 5]); // *32
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_DELIMS));
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 0, R8);
    mov_mr(&mut c, R10, 8, RCX);
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_EXTENT_SP));
    mov_mr(&mut c, R10, 16, R11);
    mov_rr(&mut c, RAX, R8);
    c.push(0xC3);

    align16(&mut c);
    let rt_delim_pop = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_DELIM_SP));
    test_rr(&mut c, RAX, RAX);
    let dpop_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_SP), RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // *32
    emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_DELIMS));
    add_rr(&mut c, RAX, R8);
    mov_rm(&mut c, RDX, RAX, 0); // popped_delim_id
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_CONTS));
    let dp_reclaim_lp = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_CONT_COUNT));
    test_rr(&mut c, RAX, RAX);
    let dp_reclaim_done1 = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, R8, RAX, -1);
    mov_rr(&mut c, R10, R8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // *128
    add_rr(&mut c, R10, R9);
    mov_rm(&mut c, R11, R10, 112); // cont.delim_id
    cmp_rr(&mut c, R11, RDX);
    let dp_reclaim_done2 = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_CONT_COUNT), R8);
    jmp_local(&mut c, dp_reclaim_lp);
    patch_rel32_here(&mut c, dp_reclaim_done1);
    patch_rel32_here(&mut c, dp_reclaim_done2);
    patch_rel32_here(&mut c, dpop_done);
    c.push(0xC3);

    let err_no_delim_str = emit_static_string(
        &mut c,
        "ExpiredDelimiter: call/cc requires an enclosing with-delimiter",
    );
    let err_prot_cap_str = emit_static_string(
        &mut c,
        "ProtectedExtentCapture: cannot capture continuation across protected extent",
    );
    let err_exp_invoke_str = emit_static_string(
        &mut c,
        "ExpiredDelimiter: cannot invoke continuation after its delimiter exited",
    );

    // `rt_callcc_capture(saved_regs: rcx, _arg1: rdx, invoke_cont: r8, recv_slot: r9) -> cont_obj | (RestorePlan | 1)`
    // Reads `saved_rsp` from `[saved_regs + 64]` so it works for both standalone & linked objects!
    align16(&mut c);
    let rt_callcc_capture = c.len();
    // push rbx, rdi, rsi, r12, r13, r14, r15 (7 pushes -> RSP%16==0); sub rsp, 48 ([rsp+32]=delim_id, [rsp..32]=Win64 shadow)
    c.extend_from_slice(&[0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 48]);
    mov_rr(&mut c, R12, RCX); // saved_regs
    mov_rm(&mut c, R13, RCX, 64); // cur_rsp = saved_regs.rsp
    mov_rr(&mut c, R14, R8); // invoke_cont_addr
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_DELIM_SP));
    test_rr(&mut c, RAX, RAX);
    let no_delim = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8, 0x48, 0xC1, 0xE0, 5]); // (sp-1)*32
    emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_DELIMS));
    add_rr(&mut c, R8, RAX);
    mov_rm(&mut c, RAX, R8, 0); // delim_id
    mov_mr(&mut c, RSP, 32, RAX);
    mov_rm(&mut c, R15, R8, 8); // delim_rsp
    // Reject capture across any protected extent above delim.extent_depth
    mov_rm(&mut c, R9, R8, 16);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_EXTENT_SP));
    let prot_loop = c.len();
    cmp_rr(&mut c, R9, R10);
    let prot_done = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, R11, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 5]);
    emit_rip_lea(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENTS));
    add_rr(&mut c, R11, RAX);
    mov_rm(&mut c, RAX, R11, 16);
    test_rr(&mut c, RAX, RAX);
    let prot_fail = emit_jcc_rel32(&mut c, 0x85);
    c.extend_from_slice(&[0x49, 0xFF, 0xC1]);
    jmp_local(&mut c, prot_loop);
    patch_rel32_here(&mut c, prot_done);
    // len = delim_rsp - cur_rsp; allocate len + 8 with an 8-byte zero header so Major GC scans stack_buf conservatively!
    mov_rr(&mut c, RCX, R15);
    sub_rr(&mut c, RCX, R13);
    mov_rr(&mut c, RBX, RCX);
    add_ri32(&mut c, RCX, 8);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R15, RAX); // stack_buf (GC object base)
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R15, 0, RAX); // 8-byte zero header for conservative GC scan
    mov_rr(&mut c, RDI, R15);
    add_ri32(&mut c, RDI, 8);
    mov_rr(&mut c, RSI, R13);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb
    // Allocate entry in BSS_CONTS: try tail, else reuse any expired slot whose delim_id is no longer live
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_CONT_COUNT));
    cmp_ri32(&mut c, R8, CONT_CAPACITY);
    let cont_scan_expired = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, R9, R8);
    c.extend_from_slice(&[0x49, 0xFF, 0xC0]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_CONT_COUNT), R8);
    let cont_slot_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, cont_scan_expired);
    xor_rr(&mut c, R9, R9);
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_DELIM_SP));
    emit_rip_lea(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_DELIMS));
    let cs_outer = c.len();
    cmp_ri32(&mut c, R9, CONT_CAPACITY);
    let cont_overflow = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, cont_overflow, allocation_failed);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]);
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONTS));
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, RAX, R10, 112); // candidate delim_id
    xor_rr(&mut c, RDI, RDI);
    let cs_inner = c.len();
    cmp_rr(&mut c, RDI, RCX);
    let cs_reusable = emit_jcc_rel32(&mut c, 0x83);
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
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // *128
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONTS));
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 0, R13);
    mov_mr(&mut c, R10, 8, R15);
    mov_mr(&mut c, R10, 16, RBX);
    for i in 0..10 {
        mov_rm(&mut c, RAX, R12, i * 8);
        mov_mr(&mut c, R10, 24 + i * 8, RAX);
    }
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_SHADOW_TOP));
    mov_mr(&mut c, R10, 104, RAX);
    mov_rm(&mut c, RAX, RSP, 32); // delim_id
    mov_mr(&mut c, R10, 112, RAX);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HANDLER_SP));
    emit_rip_load(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 16, 0x48, 0x09, 0xD0]);
    emit_rip_load(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_SCRATCH_SP));
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 32, 0x48, 0x09, 0xD0]);
    emit_rip_load(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_DELIM_SP));
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 48, 0x48, 0x09, 0xD0]);
    mov_mr(&mut c, R10, 120, RAX);
    mov_rr(&mut c, R12, R9); // cont_id (R12 preserved across bump_alloc_off)
    // Snapshot active dynamic extents & exception handlers into GC-pinned (header=0) buffers
    // stored in BSS_CONT_SNAPS[cont_id * 16] = (ext_snap_ptr, handler_snap_ptr).
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 4]); // *16
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONT_SNAPS));
    add_rr(&mut c, R10, R11);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R10, 0, RAX);
    mov_mr(&mut c, R10, 8, RAX);
    // Snapshot BSS_EXTENTS[0..BSS_EXTENT_SP] if non-empty
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    test_rr(&mut c, RAX, RAX);
    let cap_no_ext = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // ext_bytes = ext_sp * 32
    mov_rr(&mut c, RBX, RAX);
    lea_rm(&mut c, RCX, RBX, 8); // 8B zero header + ext_bytes
    call_local(&mut c, bump_alloc_off);
    xor_rr(&mut c, RCX, RCX);
    mov_mr(&mut c, RAX, 0, RCX); // header = 0 (GC pinned conservative scan)
    lea_rm(&mut c, RDI, RAX, 8);
    emit_rip_lea(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_EXTENTS));
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3, 0xFC, 0xF3, 0x48, 0xA5]); // rep movsq
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 4]);
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONT_SNAPS));
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 0, RAX); // ext_snap_ptr
    patch_rel32_here(&mut c, cap_no_ext);
    // Snapshot BSS_HANDLERS[0..BSS_HANDLER_SP] if non-empty
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HANDLER_SP));
    test_rr(&mut c, RAX, RAX);
    let cap_no_hdl = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 7]); // hdl_bytes = hdl_sp * 128
    mov_rr(&mut c, RBX, RAX);
    lea_rm(&mut c, RCX, RBX, 8); // 8B zero header + hdl_bytes
    call_local(&mut c, bump_alloc_off);
    xor_rr(&mut c, RCX, RCX);
    mov_mr(&mut c, RAX, 0, RCX); // header = 0 (GC pinned conservative scan)
    lea_rm(&mut c, RDI, RAX, 8);
    emit_rip_lea(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_HANDLERS));
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 3, 0xFC, 0xF3, 0x48, 0xA5]); // rep movsq
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 4]);
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONT_SNAPS));
    add_rr(&mut c, R10, R11);
    mov_mr(&mut c, R10, 8, RAX); // handler_snap_ptr
    patch_rel32_here(&mut c, cap_no_hdl);
    mov_ri64(&mut c, RCX, 40);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, 29);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_ri64(&mut c, RCX, 3);
    mov_mr(&mut c, RAX, 8, RCX);
    mov_mr(&mut c, RAX, 16, R14);
    mov_mr(&mut c, RAX, 24, R12);
    // Stamp owning delim_id at [cont_obj + 32] so reused BSS_CONTS slots cannot ABA-alias an expired continuation.
    mov_rr(&mut c, R10, R12);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // *128
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONTS));
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, RCX, R10, 112);
    mov_mr(&mut c, RAX, 32, RCX);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 48, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);
    patch_rel32_here(&mut c, no_delim);
    emit_lea_text_local(&mut c, RCX, err_no_delim_str);
    let cap_raise = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, prot_fail);
    emit_lea_text_local(&mut c, RCX, err_prot_cap_str);
    patch_rel32_here(&mut c, cap_raise);
    call_local(&mut c, box_static_str_raise_off);
    c.extend_from_slice(&[0x48, 0x83, 0xC8, 0x01]); // or rax, 1 (tagged RestorePlan)
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 48, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);

    // `rt_cont_prepare_invoke(cont_obj: rcx, val: rdx) -> *const RestorePlan`
    align16(&mut c);
    let rt_cont_prepare_invoke = c.len();
    // push rbx, rdi, rsi, r12, r13, r14, r15 (7 pushes -> RSP%16==0); sub rsp, 48 ([rsp+32]=val GC-rooted, [rsp+40]=saved_ext_sp)
    c.extend_from_slice(&[0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 48]);
    mov_mr(&mut c, RSP, 32, RDX); // root val on OS stack across dynamic-wind exit/enter hooks!
    mov_rm(&mut c, R14, RCX, 24); // cont_id
    mov_rm(&mut c, R8, RCX, 32); // expected delim_id token
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_CONT_COUNT));
    cmp_rr(&mut c, R14, RAX);
    let ci_oob_expired = emit_jcc_rel32(&mut c, 0x83); // jae -> expired
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 7]); // *128
    emit_rip_lea(&mut c, &mut patches, R12, WinPatchTarget::Bss(BSS_CONTS));
    add_rr(&mut c, R12, RAX); // R12 = cont_entry
    // Verify slot still belongs to this continuation's captured delim_id (prevents slot-reuse ABA!)
    mov_rm(&mut c, R9, R12, 112); // slot delim_id
    cmp_rr(&mut c, R9, R8);
    let ci_gen_expired = emit_jcc_rel32(&mut c, 0x85); // jne -> expired
    // Verify continuation's delimiter is still active in BSS_DELIMS[0..BSS_DELIM_SP)
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_DELIM_SP));
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_DELIMS));
    xor_rr(&mut c, R11, R11);
    let ci_delim_lp = c.len();
    cmp_rr(&mut c, R11, RCX);
    let ci_delim_expired = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, RAX, R11);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]);
    add_rr(&mut c, RAX, R10);
    mov_rm(&mut c, RAX, RAX, 0);
    cmp_rr(&mut c, RAX, R9);
    let ci_delim_ok = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, R11, 1);
    jmp_local(&mut c, ci_delim_lp);
    patch_rel32_here(&mut c, ci_oob_expired);
    patch_rel32_here(&mut c, ci_gen_expired);
    patch_rel32_here(&mut c, ci_delim_expired);
    emit_lea_text_local(&mut c, RCX, err_exp_invoke_str);
    call_local(&mut c, box_static_str_raise_off);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 48, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);
    patch_rel32_here(&mut c, ci_delim_ok);
    // Load ext_snap_ptr (R15) and saved_extent_sp ([rsp+40])
    mov_rm(&mut c, R10, R12, 120);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 16]);
    and_ri32(&mut c, R10, 0xFFFF); // saved_extent_sp
    mov_mr(&mut c, RSP, 40, R10);
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 4]); // cont_id * 16
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONT_SNAPS));
    add_rr(&mut c, RAX, R11);
    mov_rm(&mut c, R15, RAX, 0); // ext_snap_ptr (0 if saved_extent_sp == 0)
    // 1. Find exact common-prefix length `common` (R13) by comparing monotonic extent_ids at [+24]
    xor_rr(&mut c, R13, R13);
    test_rr(&mut c, R15, R15);
    let ci_cp_done0 = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_load(&mut c, &mut patches, RBX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_EXTENTS));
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
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    cmp_rr(&mut c, RAX, R13);
    let ci_ext_done = emit_jcc_rel32(&mut c, 0x86);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EXTENT_SP), RAX);
    // Drop abandoned exception handlers installed inside this popped extent (h.extent_sp > RAX)
    let ci_hdl_lp = c.len();
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HANDLER_SP));
    test_rr(&mut c, R10, R10);
    let ci_hdl_done1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x49, 0xFF, 0xCA]); // dec r10
    mov_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 7]); // *128
    emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_HANDLERS));
    add_rr(&mut c, R11, R8);
    mov_rm(&mut c, R8, R11, 104); // h.extent_sp
    cmp_rr(&mut c, R8, RAX);
    let ci_hdl_done2 = emit_jcc_rel32(&mut c, 0x86); // jbe (<= new_extent_sp)
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), R10);
    jmp_local(&mut c, ci_hdl_lp);
    patch_rel32_here(&mut c, ci_hdl_done1);
    patch_rel32_here(&mut c, ci_hdl_done2);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_EXTENTS));
    add_rr(&mut c, RAX, R9);
    mov_rm(&mut c, RCX, RAX, 8);
    test_rr(&mut c, RCX, RCX);
    let ci_ext_skip = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RCX, 16);
    c.extend_from_slice(&[0xFF, 0xD0]);
    patch_rel32_here(&mut c, ci_ext_skip);
    jmp_local(&mut c, ci_ext_lp);
    patch_rel32_here(&mut c, ci_ext_done);
    // 2b. Drop abandoned caller `try` handlers (including at LCA depth) & nested delimiters BEFORE `enter` hooks!
    // Keep only the shared live prefix of BSS_HANDLERS matching `handler_snap_ptr` on `(saved_rip, saved_rsp)`.
    mov_rm(&mut c, R9, R12, 120);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 48]); // saved_delim_sp
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_DELIM_SP));
    cmp_rr(&mut c, R11, R10);
    let ci_pre_dl_ok = emit_jcc_rel32(&mut c, 0x86);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_SP), R10);
    patch_rel32_here(&mut c, ci_pre_dl_ok);
    and_ri32(&mut c, R9, 0xFFFF); // saved_handler_sp
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HANDLER_SP));
    xor_rr(&mut c, R11, R11); // shared_h = 0
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 4]);
    emit_rip_lea(&mut c, &mut patches, RSI, WinPatchTarget::Bss(BSS_CONT_SNAPS));
    add_rr(&mut c, RAX, RSI);
    mov_rm(&mut c, RSI, RAX, 8); // handler_snap_ptr
    test_rr(&mut c, RSI, RSI);
    let ci_sh_done0 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RSI, 8); // skip 8B zero header
    emit_rip_lea(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_HANDLERS));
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
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), R11);
    // 3. Enter phase (FIFO): re-enter captured extents from `common` (R13) up to `saved_extent_sp` ([rsp+40])
    let ci_ent_lp = c.len();
    mov_rm(&mut c, RBX, RSP, 40); // saved_extent_sp
    cmp_rr(&mut c, R13, RBX);
    let ci_ent_done = emit_jcc_rel32(&mut c, 0x83);
    test_rr(&mut c, R15, R15);
    let ci_ent_done2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RAX, R13);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]); // i * 32
    lea_rm(&mut c, RBX, R15, 8);
    add_rr(&mut c, RBX, RAX); // &ext_snap[i]
    mov_rm(&mut c, RCX, RBX, 0); // enter closure
    test_rr(&mut c, RCX, RCX);
    let ci_ent_skip = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RCX, 16);
    c.extend_from_slice(&[0xFF, 0xD0]);
    patch_rel32_here(&mut c, ci_ent_skip);
    // Push extent entry onto BSS_EXTENTS after `enter` succeeds
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    cmp_ri32(&mut c, RAX, EXTENT_CAPACITY);
    let ci_ent_ov = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, ci_ent_ov, allocation_failed);
    mov_rr(&mut c, R9, RAX);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EXTENT_SP), RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 5]);
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_EXTENTS));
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
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), R10);
    test_rr(&mut c, R10, R10);
    let ci_h_empty = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RAX, R14);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 4]);
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_CONT_SNAPS));
    add_rr(&mut c, RAX, R11);
    mov_rm(&mut c, RSI, RAX, 8); // handler_snap_ptr
    test_rr(&mut c, RSI, RSI);
    let ci_h_empty2 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RSI, 8); // skip 8B zero header
    emit_rip_lea(&mut c, &mut patches, RDI, WinPatchTarget::Bss(BSS_HANDLERS));
    mov_rr(&mut c, RCX, R10);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 4, 0xFC, 0xF3, 0x48, 0xA5]); // (hdl_sp * 16) qwords = hdl_sp * 128B
    patch_rel32_here(&mut c, ci_h_empty);
    patch_rel32_here(&mut c, ci_h_empty2);
    // 5. Restore shadow_top, scratch_sp, delim_sp
    mov_rm(&mut c, RAX, R12, 104);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SHADOW_TOP), RAX);
    mov_rm(&mut c, RCX, R12, 120); // packed
    mov_rr(&mut c, R10, RCX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 32]);
    and_ri32(&mut c, R10, 0xFFFF); // saved_scratch_sp
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_SCRATCH_SP));
    cmp_rr(&mut c, R11, R10);
    let ci_sc_ok = emit_jcc_rel32(&mut c, 0x86);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_SP), R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 3]);
    emit_rip_lea(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_SCRATCH_MARKS));
    add_rr(&mut c, R10, R11);
    mov_rm(&mut c, R10, R10, 0);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_CUR), R10);
    patch_rel32_here(&mut c, ci_sc_ok);
    mov_rr(&mut c, R10, RCX);
    c.extend_from_slice(&[0x49, 0xC1, 0xEA, 48]); // saved_delim_sp
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_DELIM_SP));
    cmp_rr(&mut c, R11, R10);
    let ci_dl_ok = emit_jcc_rel32(&mut c, 0x86);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_DELIM_SP), R10);
    patch_rel32_here(&mut c, ci_dl_ok);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_RESTORE_PLAN));
    mov_rm(&mut c, RAX, R12, 0);
    mov_mr(&mut c, R9, 0, RAX);
    mov_rm(&mut c, RAX, R12, 8);
    add_ri32(&mut c, RAX, 8); // skip 8-byte zero GC header on stack_buf
    mov_mr(&mut c, R9, 8, RAX);
    mov_rm(&mut c, RAX, R12, 16);
    mov_mr(&mut c, R9, 16, RAX);
    mov_rm(&mut c, RDX, RSP, 32); // reload GC-rooted val
    mov_mr(&mut c, R9, 24, RDX);
    for i in 0..10 {
        mov_rm(&mut c, RAX, R12, 24 + i * 8);
        mov_mr(&mut c, R9, 32 + i * 8, RAX);
    }
    mov_rr(&mut c, RAX, R9);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 48, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);

    // `rt_push_extent(enter: rcx, exit: rdx, protected: r8)`
    // Calls `enter()` FIRST, and only pushes the extent onto BSS_EXTENTS if `enter()` returns normally.
    align16(&mut c);
    let rt_push_extent = c.len();
    // push r12, r13, r14 (odd -> RSP%16==0) + sub rsp, 48 ([rsp+32]=enter, [rsp+40]=exit GC-rooted, [rsp..32]=shadow)
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x48, 0x83, 0xEC, 48]);
    mov_mr(&mut c, RSP, 32, RCX);
    mov_mr(&mut c, RSP, 40, RDX);
    mov_rr(&mut c, R14, R8);
    test_rr(&mut c, RCX, RCX);
    let no_enter = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RCX, 16);
    c.extend_from_slice(&[0xFF, 0xD0]); // call enter(enter)
    patch_rel32_here(&mut c, no_enter);
    mov_rm(&mut c, R12, RSP, 32);
    mov_rm(&mut c, R13, RSP, 40);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    cmp_ri32(&mut c, RAX, EXTENT_CAPACITY);
    let ext_overflow = emit_jcc_rel32(&mut c, 0x83);
    patch_rel32(&mut c, ext_overflow, allocation_failed);
    mov_rr(&mut c, R9, RAX);
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EXTENT_SP), RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE1, 5]); // *32
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_EXTENTS));
    add_rr(&mut c, R9, R10);
    mov_mr(&mut c, R9, 0, R12);
    mov_mr(&mut c, R9, 8, R13);
    mov_mr(&mut c, R9, 16, R14);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_NEXT_EXTENT_ID));
    c.extend_from_slice(&[0x48, 0xFF, 0xC0]); // inc rax (1-based unique extent_id)
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_NEXT_EXTENT_ID), RAX);
    mov_mr(&mut c, R9, 24, RAX);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 48, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    // `rt_pop_extent()`
    align16(&mut c);
    let rt_pop_extent = c.len();
    // push r12 (odd -> RSP%16==0) + sub rsp, 32
    c.extend_from_slice(&[0x41, 0x54, 0x48, 0x83, 0xEC, 32]);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_EXTENT_SP));
    test_rr(&mut c, RAX, RAX);
    let pop_ext_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_EXTENT_SP), RAX);
    // Drop abandoned exception handlers installed inside this popped extent (h.extent_sp > RAX)
    let ci_hdl_lp = c.len();
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_HANDLER_SP));
    test_rr(&mut c, R10, R10);
    let ci_hdl_done1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x49, 0xFF, 0xCA]); // dec r10
    mov_rr(&mut c, R11, R10);
    c.extend_from_slice(&[0x49, 0xC1, 0xE3, 7]); // *128
    emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_HANDLERS));
    add_rr(&mut c, R11, R8);
    mov_rm(&mut c, R8, R11, 104); // h.extent_sp
    cmp_rr(&mut c, R8, RAX);
    let ci_hdl_done2 = emit_jcc_rel32(&mut c, 0x86); // jbe (<= new_extent_sp)
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_HANDLER_SP), R10);
    jmp_local(&mut c, ci_hdl_lp);
    patch_rel32_here(&mut c, ci_hdl_done1);
    patch_rel32_here(&mut c, ci_hdl_done2);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 5]);
    emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_EXTENTS));
    add_rr(&mut c, R8, RAX);
    mov_rm(&mut c, R12, R8, 8);
    test_rr(&mut c, R12, R12);
    let no_exit = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RCX, R12);
    mov_rm(&mut c, RAX, R12, 16);
    c.extend_from_slice(&[0xFF, 0xD0]);
    patch_rel32_here(&mut c, no_exit);
    patch_rel32_here(&mut c, pop_ext_done);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 32, 0x41, 0x5C, 0xC3]);

    // `rt_enter_scratch(stride: rcx, len: rdx) -> ptr`
    align16(&mut c);
    let rt_enter_scratch = c.len();
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_SCRATCH_CUR));
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_SCRATCH_SP));
    cmp_ri32(&mut c, R9, SCRATCH_MARK_CAPACITY);
    let marks_full = emit_jcc_rel32(&mut c, 0x83);
    mov_rr(&mut c, R11, RDX); // preserve len across mul (which overwrites rdx:rax!)
    emit_checked_var_size(&mut c, R11, RCX, 31, allocation_failed);
    c.extend_from_slice(&[0x48, 0x83, 0xE0, 0xF0]); // and rax, -16
    add_rr(&mut c, RAX, R8);
    let scratch_ptr_overflow = emit_jcc_rel32(&mut c, 0x82);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_SCRATCH_END));
    cmp_rr(&mut c, RAX, R10);
    let scratch_full = emit_jcc_rel32(&mut c, 0x87);
    for jump in [marks_full, scratch_ptr_overflow, scratch_full] {
        patch_rel32(&mut c, jump, allocation_failed);
    }
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xFF, 0xC1]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_SP), R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 3]);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_SCRATCH_MARKS));
    add_rr(&mut c, R10, RCX);
    mov_mr(&mut c, R10, 0, R8);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_CUR), RAX);
    mov_mr(&mut c, R8, 8, R11); // [ptr + 8] = len
    mov_rr(&mut c, RAX, R8);
    c.push(0xC3);

    align16(&mut c);
    let rt_exit_scratch = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_SCRATCH_SP));
    test_rr(&mut c, RAX, RAX);
    let exit_sc_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC8]);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_SP), RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 3]);
    emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_SCRATCH_MARKS));
    add_rr(&mut c, R8, RAX);
    mov_rm(&mut c, RAX, R8, 0);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_SCRATCH_CUR), RAX);
    patch_rel32_here(&mut c, exit_sc_done);
    c.push(0xC3);

    align16(&mut c);
    let restore_off = c.len();
    emit_x86_64_restore(&mut c);

    // Helper: `win_write_handle(handle: rcx, ptr: rdx, len: r8)`
    align16(&mut c);
    let win_write_all_off = c.len();
    // push rbx, r12, r13 (3 pushes -> RSP%16==0); sub rsp, 48
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 48]);
    mov_rr(&mut c, RBX, RCX); // handle
    mov_rr(&mut c, R12, RDX); // ptr
    mov_rr(&mut c, R13, R8); // remaining
    let w_loop = c.len();
    test_rr(&mut c, R13, R13);
    let w_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RCX, RBX);
    mov_rr(&mut c, RDX, R12);
    mov_rr(&mut c, R8, R13);
    cmp_ri32(&mut c, R8, 0x4000_0000);
    let w_small = emit_jcc_rel32(&mut c, 0x86); // jbe
    mov_ri64(&mut c, R8, 0x4000_0000);
    patch_rel32_here(&mut c, w_small);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_IO_TMP));
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX); // lpOverlapped = NULL
    emit_iat_call(&mut c, &mut patches, WinImport::WriteFile);
    test_rr(&mut c, RAX, RAX);
    let w_fail = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_IO_TMP));
    c.extend_from_slice(&[0x41, 0x8B, 0x02]); // mov eax, dword [r10] (zero-extended to rax)
    test_rr(&mut c, RAX, RAX);
    let w_zero = emit_jcc_rel32(&mut c, 0x84);
    add_rr(&mut c, R12, RAX);
    sub_rr(&mut c, R13, RAX);
    jmp_local(&mut c, w_loop);
    patch_rel32_here(&mut c, w_done);
    mov_ri64(&mut c, RAX, 1);
    let w_ret = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, w_fail);
    patch_rel32_here(&mut c, w_zero);
    xor_rr(&mut c, RAX, RAX);
    patch_rel32_here(&mut c, w_ret);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 48, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // Embedded static IO error strings (plain Flisp String objects, 0 pointers!)
    let bad_file_path_str = emit_static_string(&mut c, "IoError: file path contains NUL");
    let buf_ovf_err_str = emit_static_string(&mut c, "OutOfMemory: buffer size overflow");
    let nonsend_iso_err_str = emit_static_string(&mut c, "SendabilityError: cannot transfer non-sendable value across isolate boundary");
    let open_read_err_str = emit_static_string(&mut c, "IoError: cannot open file for reading");
    let read_err_str = emit_static_string(&mut c, "IoError: cannot read file");
    let utf8_err_str = emit_static_string(&mut c, "IoError: file contents are not valid UTF-8");
    let open_write_err_str = emit_static_string(&mut c, "IoError: cannot open file for writing");
    let write_err_str = emit_static_string(&mut c, "IoError: cannot write file");
    let delete_err_str = emit_static_string(&mut c, "IoError: cannot delete file");
    let dir_err_str = emit_static_string(&mut c, "IoError: cannot create directory");
    let net_io_err_str = emit_static_string(&mut c, "IoError: network/process operation failed");
    let parse_ipv4_port_off = emit_parse_ipv4_port_x86_64(&mut c);

    // Full WinSock2 address resolver: fast IPv4/localhost path + real OS DNS via getaddrinfo(AF_INET).
    // Input: rdi = addr bytes, rsi = addr byte len, rdx = sockaddr_in* (16B); returns rax = 1 ok / 0 fail.
    align16(&mut c);
    let resolve_addr_win_off = c.len();
    // Push rbx, r12, r13, r14, r15 (5 pushes -> RSP%16==0); sub rsp, 416 (16B aligned):
    // [rsp+0..32]: shadow, [rsp+32]: res_ptr, [rsp+40..88]: ADDRINFOA hints (48B),
    // [rsp+96..352]: host cstr (256B), [rsp+352..384]: port cstr (32B)
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    add_ri32(&mut c, RSP, -416);
    mov_rr(&mut c, R12, RDI); // addr ptr
    mov_rr(&mut c, R13, RSI); // addr len
    mov_rr(&mut c, R14, RDX); // sockaddr_out
    call_local(&mut c, parse_ipv4_port_off);
    test_rr(&mut c, RAX, RAX);
    let raw_fast_ok = emit_jcc_rel32(&mut c, 0x85);
    // Find last ':' in addr[0..r13)
    mov_rr(&mut c, RCX, R13);
    let raw_find_col = c.len();
    test_rr(&mut c, RCX, RCX);
    let raw_fail1 = emit_jcc_rel32(&mut c, 0x84);
    add_ri32(&mut c, RCX, -1);
    c.extend_from_slice(&[0x41, 0x80, 0x3C, 0x0C, b':']); // cmp byte [r12 + rcx], ':'
    let raw_found_col = emit_jcc_rel32(&mut c, 0x84);
    jmp_local(&mut c, raw_find_col);
    patch_rel32_here(&mut c, raw_found_col);
    // Validate host_len = rcx in 1..=255 and port_len = r13 - rcx - 1 in 1..=15
    test_rr(&mut c, RCX, RCX);
    let raw_fail2 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RCX, 255);
    let raw_fail3 = emit_jcc_rel32(&mut c, 0x87);
    mov_rr(&mut c, R15, R13);
    sub_rr(&mut c, R15, RCX);
    add_ri32(&mut c, R15, -1); // port_len
    test_rr(&mut c, R15, R15);
    let raw_fail4 = emit_jcc_rel32(&mut c, 0x8E);
    cmp_ri32(&mut c, R15, 15);
    let raw_fail5 = emit_jcc_rel32(&mut c, 0x87);
    // Copy host + NUL -> [rsp+96]
    mov_rr(&mut c, RBX, RCX); // save colon index
    lea_rm(&mut c, RDI, RSP, 96);
    mov_rr(&mut c, RSI, R12);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]);
    // Copy port + NUL -> [rsp+352]
    lea_rm(&mut c, RDI, RSP, 352);
    lea_rm(&mut c, RSI, R12, 1);
    add_rr(&mut c, RSI, RBX);
    mov_rr(&mut c, RCX, R15);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]);
    // Zero hints [rsp+40..88] and res_ptr [rsp+32]
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX);
    lea_rm(&mut c, RDI, RSP, 40);
    mov_ri64(&mut c, RCX, 6);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]);
    // hints.ai_family = AF_INET (2) @ +4, ai_socktype = SOCK_STREAM (1) @ +8, ai_protocol = IPPROTO_TCP (6) @ +12
    c.extend_from_slice(&[0xC7, 0x44, 0x24, 44, 2, 0, 0, 0]);
    c.extend_from_slice(&[0xC7, 0x44, 0x24, 48, 1, 0, 0, 0]);
    c.extend_from_slice(&[0xC7, 0x44, 0x24, 52, 6, 0, 0, 0]);
    lea_rm(&mut c, RCX, RSP, 96);  // nodename
    lea_rm(&mut c, RDX, RSP, 352); // servname
    lea_rm(&mut c, R8, RSP, 40);   // hints
    lea_rm(&mut c, R9, RSP, 32);   // &res
    emit_iat_call(&mut c, &mut patches, WinImport::GetAddrInfo);
    c.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    let raw_fail6 = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, RSP, 32); // res
    test_rr(&mut c, RBX, RBX);
    let raw_fail7 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RSI, RBX, 32); // res->ai_addr
    test_rr(&mut c, RSI, RSI);
    let raw_free_fail = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RSI, 0);
    mov_mr(&mut c, R14, 0, RAX);
    mov_rm(&mut c, RAX, RSI, 8);
    mov_mr(&mut c, R14, 8, RAX);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::FreeAddrInfo);
    mov_ri64(&mut c, RAX, 1);
    let raw_done_ok = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, raw_free_fail);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::FreeAddrInfo);
    for j in [raw_fail1, raw_fail2, raw_fail3, raw_fail4, raw_fail5, raw_fail6, raw_fail7] {
        patch_rel32_here(&mut c, j);
    }
    xor_rr(&mut c, RAX, RAX);
    patch_rel32_here(&mut c, raw_fast_ok);
    patch_rel32_here(&mut c, raw_done_ok);
    add_ri32(&mut c, RSP, 416);
    c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // Lazy Winsock2 WSAStartup(0x0202, &wsadata) helper (preserves callee-saved regs, Win64 aligned)
    align16(&mut c);
    let ensure_wsa_off = c.len();
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_WSA_INIT));
    test_rr(&mut c, RAX, RAX);
    let wsa_ready = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -456); // 8B align + 32B shadow + 416B WSADATA
    mov_ri64(&mut c, RCX, 0x0202);
    lea_rm(&mut c, RDX, RSP, 32);
    emit_iat_call(&mut c, &mut patches, WinImport::WSAStartup);
    mov_ri64(&mut c, RAX, 1);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_WSA_INIT), RAX);
    add_ri32(&mut c, RSP, 456);
    patch_rel32_here(&mut c, wsa_ready);
    c.push(0xC3);

    // Helper: `rm_dir_win(rcx = path_cstr) -> rax (nonzero = ok, 0 = fail)`
    // Recursively deletes a directory and all its contents via FindFirstFileA / DeleteFileA / RemoveDirectoryA.
    let rm_dir_win_off = {
        align16(&mut c);
        let entry = c.len();
        // Prologue: push rbx, rdi, rsi, r12, r13, r14, r15 (7 pushes -> RSP%16==0); sub rsp, 1024
        // Stack layout: [rsp+0..32]=shadow, [rsp+32..352]=WIN32_FIND_DATAA (320B), [rsp+352..992]=child_path (640B)
        c.extend_from_slice(&[0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
        c.extend_from_slice(&[0x48, 0x81, 0xEC]);
        c.extend_from_slice(&1024u32.to_le_bytes());
        mov_rr(&mut c, R12, RCX); // r12 = dir path C-string
        // Build `<dir>\*` in [rsp+352]
        lea_rm(&mut c, RDI, RSP, 352);
        mov_rr(&mut c, RSI, R12);
        xor_rr(&mut c, R13, R13); // r13 = dir_len
        let cp_lp = c.len();
        c.extend_from_slice(&[0x0F, 0xB6, 0x06]); // movzx eax, byte [rsi]
        c.extend_from_slice(&[0x84, 0xC0]); // test al, al
        let cp_done = emit_jcc_rel32(&mut c, 0x84);
        cmp_ri32(&mut c, R13, 600);
        let cp_too_long = emit_jcc_rel32(&mut c, 0x83);
        c.extend_from_slice(&[0x88, 0x07]); // mov [rdi], al
        add_ri32(&mut c, RSI, 1);
        add_ri32(&mut c, RDI, 1);
        add_ri32(&mut c, R13, 1);
        jmp_local(&mut c, cp_lp);
        patch_rel32_here(&mut c, cp_done);
        // Append `\*\0`
        c.extend_from_slice(&[0xC6, 0x07, b'\\', 0xC6, 0x47, 1, b'*', 0xC6, 0x47, 2, 0]);
        // FindFirstFileA(pattern, &find_data)
        lea_rm(&mut c, RCX, RSP, 352);
        lea_rm(&mut c, RDX, RSP, 32);
        emit_iat_call(&mut c, &mut patches, WinImport::FindFirstFileA);
        mov_rr(&mut c, R14, RAX); // hFind
        cmp_ri32(&mut c, R14, -1);
        let no_entries = emit_jcc_rel32(&mut c, 0x84);
        let find_lp = c.len();
        // cFileName is at WIN32_FIND_DATAA + 44 => [rsp + 32 + 44] = [rsp + 76]
        lea_rm(&mut c, RSI, RSP, 76);
        // Skip "." and ".."
        c.extend_from_slice(&[0x0F, 0xB6, 0x06]); // al = name[0]
        c.extend_from_slice(&[0x3C, b'.']);
        let not_dot = emit_jcc_rel32(&mut c, 0x85);
        c.extend_from_slice(&[0x0F, 0xB6, 0x46, 1]); // al = name[1]
        c.extend_from_slice(&[0x84, 0xC0]);
        let skip_cur1 = emit_jcc_rel32(&mut c, 0x84); // "."
        c.extend_from_slice(&[0x3C, b'.']);
        let not_dot2 = emit_jcc_rel32(&mut c, 0x85);
        c.extend_from_slice(&[0x0F, 0xB6, 0x46, 2]); // al = name[2]
        c.extend_from_slice(&[0x84, 0xC0]);
        let skip_cur2 = emit_jcc_rel32(&mut c, 0x84); // ".."
        patch_rel32_here(&mut c, not_dot);
        patch_rel32_here(&mut c, not_dot2);
        // Build `<dir>\<name>` at [rsp+352] (prefix `<dir>\` is already at [rsp+352..352+r13+1])
        lea_rm(&mut c, RDI, RSP, 353);
        add_rr(&mut c, RDI, R13);
        mov_rr(&mut c, RBX, R13);
        let nm_lp = c.len();
        c.extend_from_slice(&[0x0F, 0xB6, 0x06]);
        c.extend_from_slice(&[0x88, 0x07]);
        c.extend_from_slice(&[0x84, 0xC0]);
        let nm_done = emit_jcc_rel32(&mut c, 0x84);
        cmp_ri32(&mut c, RBX, 635);
        let nm_full = emit_jcc_rel32(&mut c, 0x83);
        add_ri32(&mut c, RSI, 1);
        add_ri32(&mut c, RDI, 1);
        add_ri32(&mut c, RBX, 1);
        jmp_local(&mut c, nm_lp);
        patch_rel32_here(&mut c, nm_full);
        c.extend_from_slice(&[0xC6, 0x07, 0]);
        patch_rel32_here(&mut c, nm_done);
        // Check dwFileAttributes at [rsp+32] & 0x10 (FILE_ATTRIBUTE_DIRECTORY)
        c.extend_from_slice(&[0x8B, 0x44, 0x24, 32]); // mov eax, [rsp+32]
        c.extend_from_slice(&[0xA8, 0x10]); // test al, 0x10
        let is_file_entry = emit_jcc_rel32(&mut c, 0x84);
        lea_rm(&mut c, RCX, RSP, 352);
        call_local(&mut c, entry); // recurse!
        let next_entry_jmp = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, is_file_entry);
        lea_rm(&mut c, RCX, RSP, 352);
        emit_iat_call(&mut c, &mut patches, WinImport::DeleteFileA);
        patch_rel32_here(&mut c, next_entry_jmp);
        patch_rel32_here(&mut c, skip_cur1);
        patch_rel32_here(&mut c, skip_cur2);
        mov_rr(&mut c, RCX, R14);
        lea_rm(&mut c, RDX, RSP, 32);
        emit_iat_call(&mut c, &mut patches, WinImport::FindNextFileA);
        test_rr(&mut c, RAX, RAX);
        let more_entries = emit_jcc_rel32(&mut c, 0x85);
        patch_rel32(&mut c, more_entries, find_lp);
        mov_rr(&mut c, RCX, R14);
        emit_iat_call(&mut c, &mut patches, WinImport::FindClose);
        patch_rel32_here(&mut c, no_entries);
        mov_rr(&mut c, RCX, R12);
        emit_iat_call(&mut c, &mut patches, WinImport::RemoveDirectoryA);
        let done_rm = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, cp_too_long);
        xor_rr(&mut c, RAX, RAX);
        patch_rel32_here(&mut c, done_rm);
        c.extend_from_slice(&[0x48, 0x81, 0xC4]);
        c.extend_from_slice(&1024u32.to_le_bytes());
        c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B, 0xC3]);
        entry
    };
    let big_div_str = emit_static_string(&mut c, "ArithmeticError: BigInt division by zero");
    let big_rem_str = emit_static_string(&mut c, "ArithmeticError: BigInt remainder by zero");
    let big_range_str = emit_static_string(&mut c, "ArithmeticError: BigInt out of I64 range");
    let validate_utf8_off = emit_validate_utf8(&mut c);
    align16(&mut c);
    let utf8_lossy_off = emit_utf8_lossy_x86_64(&mut c);

    // Bridge `rdi -> rcx` so shared x86-64 BigInt helpers call Windows `bump_alloc`!
    align16(&mut c);
    let alloc_rdi_bridge = c.len();
    mov_rr(&mut c, RCX, RDI);
    jmp_local(&mut c, bump_alloc_off);

    let [raise_big_div, raise_big_rem, raise_big_range] = [big_div_str, big_rem_str, big_range_str].map(|str_off| {
        align16(&mut c);
        let off = c.len();
        c.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0, 0x48, 0x83, 0xEC, 32]); // align + Win64 shadow
        emit_lea_text_local(&mut c, RCX, str_off);
        call_local(&mut c, box_static_str_raise_off);
        mov_rr(&mut c, R11, RAX);
        jmp_local(&mut c, restore_off);
        off
    });
    let big_rt = crate::x86_64_bigint::emit_x86_64_bigint_runtime(
        &mut c, alloc_rdi_bridge, raise_big_div, raise_big_rem, raise_big_range,
    );

    // -------------------------------------------------------------------------
    // 13. `rt_intrinsic(op: rcx, argc: rdx, argv_ptr: r8, extra: r9) -> rax`
    // -------------------------------------------------------------------------
    align16(&mut c);
    let rt_intrinsic = c.len();
    // Win64 ABI frame-pointer prolog: push rbp + 7 non-volatile regs (rbx, rdi, rsi, r12..r15),
    // align with `sub rsp, 8` (pre_fp_alloc=8), establish `lea rbp, [rsp+64]` (fp_offset=4) BEFORE
    // `sub rsp, 48`, so `UWOP_SET_FPREG` resets `RSP` before popping saved regs even inside
    // dynamic-`RSP` intrinsic branches (`Cwd`, `DirList`, `ResolveRegularFile`, `ProcRun`, etc.).
    // Total local/outgoing area below r15 = 8 + 48 = 56B (RSP%16==0, supports 7-arg CreateFileA).
    c.extend_from_slice(&[
        0x55,                                           // +0..+1:   push rbp
        0x53, 0x57, 0x56,                               // +1..+4:   push rbx, rdi, rsi
        0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, // +4..+12:  push r12..r15
        0x48, 0x83, 0xEC, 8,                            // +12..+16: sub rsp, 8
        0x48, 0x8D, 0x6C, 0x24, 64,                     // +16..+21: lea rbp, [rsp+64]
        0x48, 0x83, 0xEC, 48,                           // +21..+25: sub rsp, 48
    ]);
    mov_rr(&mut c, R12, RCX); // op
    mov_rr(&mut c, R13, RDX); // argc
    mov_rr(&mut c, R14, R8); // argv_ptr
    mov_rr(&mut c, R15, R9); // extra

    let mut done_jumps: Vec<usize> = Vec::new();
    let emit_ret_jmp = |buf: &mut Vec<u8>, jumps: &mut Vec<usize>| {
        buf.push(0xE9);
        jumps.push(buf.len());
        buf.extend_from_slice(&0i32.to_le_bytes());
    };

    // Helper closure to raise a static string error via box_static_str_raise_off + restore_off
    let emit_raise_static = |buf: &mut Vec<u8>, str_off: usize| {
        emit_lea_text_local(buf, RCX, str_off);
        call_local(buf, box_static_str_raise_off);
        mov_rr(buf, R11, RAX);
        jmp_local(buf, restore_off);
    };

    // Case: Print / Println / Eprint / Eprintln
    for (op_val, std_handle, newline) in [
        (Intrinsic::Print as u32, -11i64, false),
        (Intrinsic::Println as u32, -11i64, true),
        (Intrinsic::Eprint as u32, -12i64, false),
        (Intrinsic::Eprintln as u32, -12i64, true),
    ] {
        cmp_ri32(&mut c, R12, op_val as i32);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        mov_rm(&mut c, RBX, R14, 0); // arg0
        cmp_ri32(&mut c, R15, 16); // Type::BigInt tag (convert BEFORE GetStdHandle so RDI is never clobbered!)
        let not_big = emit_jcc_rel32(&mut c, 0x85);
        mov_rr(&mut c, RDI, RBX);
        call_local(&mut c, big_rt.to_string);
        mov_rr(&mut c, RBX, RAX);
        mov_ri64(&mut c, R15, 17);
        patch_rel32_here(&mut c, not_big);
        mov_ri64(&mut c, RCX, std_handle);
        emit_iat_call(&mut c, &mut patches, WinImport::GetStdHandle);
        mov_rr(&mut c, RDI, RAX); // handle
        cmp_ri32(&mut c, R15, 17); // Type::String tag
        let not_str = emit_jcc_rel32(&mut c, 0x85);
        mov_rr(&mut c, RCX, RDI);
        lea_rm(&mut c, RDX, RBX, 16);
        mov_rm(&mut c, R8, RBX, 8);
        call_local(&mut c, win_write_all_off);
        let after_val = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, not_str);
        // Format integer into BSS_DECIMAL_END backward
        mov_rr(&mut c, R9, RBX);
        xor_rr(&mut c, R10, R10);
        let unsigned_min = flisp_ir::native_type_tag(&Type::Int(IntWidth::U8)) as i32;
        cmp_ri32(&mut c, R15, unsigned_min);
        let is_unsigned = emit_jcc_rel32(&mut c, 0x83);
        test_rr(&mut c, R9, R9);
        let is_pos = emit_jcc_rel32(&mut c, 0x89); // jns
        c.extend_from_slice(&[0x49, 0xF7, 0xD9]); // neg r9
        mov_ri64(&mut c, R10, 1);
        patch_rel32_here(&mut c, is_unsigned);
        patch_rel32_here(&mut c, is_pos);
        emit_rip_lea(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_DECIMAL_END));
        mov_rr(&mut c, RAX, R9);
        emit_unsigned_decimal(&mut c);
        test_rr(&mut c, R10, R10);
        let no_sign = emit_jcc_rel32(&mut c, 0x84);
        c.extend_from_slice(&[0x49, 0xFF, 0xC8, 0x41, 0xC6, 0x00, b'-']);
        patch_rel32_here(&mut c, no_sign);
        mov_rr(&mut c, RCX, RDI);
        mov_rr(&mut c, RDX, R8);
        emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_DECIMAL_END));
        sub_rr(&mut c, R10, R8);
        mov_rr(&mut c, R8, R10);
        call_local(&mut c, win_write_all_off);
        patch_rel32_here(&mut c, after_val);
        if newline {
            mov_ri64(&mut c, RAX, i64::from(b'\n'));
            emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_RUNTIME_SCRATCH), RAX);
            mov_rr(&mut c, RCX, RDI);
            emit_rip_lea(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_RUNTIME_SCRATCH));
            mov_ri64(&mut c, R8, 1);
            call_local(&mut c, win_write_all_off);
        }
        xor_rr(&mut c, RAX, RAX);
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: FlushStdout
    cmp_ri32(&mut c, R12, Intrinsic::FlushStdout as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RCX, -11);
    emit_iat_call(&mut c, &mut patches, WinImport::GetStdHandle);
    mov_rr(&mut c, RCX, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::FlushFileBuffers);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ProcessExit
    cmp_ri32(&mut c, R12, Intrinsic::ProcessExit as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    emit_iat_call(&mut c, &mut patches, WinImport::ExitProcess);
    patch_rel32_here(&mut c, skip);

    // Case: ArgsCount
    cmp_ri32(&mut c, R12, Intrinsic::ArgsCount as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_ARGC));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ArgsGet(idx) -> BSS_ARGV_SLOTS[idx]
    cmp_ri32(&mut c, R12, Intrinsic::ArgsGet as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_ARGC));
    cmp_rr(&mut c, R8, R9);
    let in_bounds = emit_jcc_rel32(&mut c, 0x82); // jb
    mov_ri64(&mut c, RCX, 1);
    emit_iat_call(&mut c, &mut patches, WinImport::ExitProcess);
    patch_rel32_here(&mut c, in_bounds);
    c.extend_from_slice(&[0x49, 0xC1, 0xE0, 3]);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_ARGV_SLOTS));
    add_rr(&mut c, R9, R8);
    mov_rm(&mut c, RAX, R9, 0);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StrEq(a, b)
    cmp_ri32(&mut c, R12, Intrinsic::StrEq as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, R9, R14, 8);
    mov_rm(&mut c, RCX, R8, 8);
    mov_rm(&mut c, R10, R9, 8);
    xor_rr(&mut c, RAX, RAX);
    cmp_rr(&mut c, RCX, R10);
    let ne_len = emit_jcc_rel32(&mut c, 0x85);
    lea_rm(&mut c, RSI, R8, 16);
    lea_rm(&mut c, RDI, R9, 16);
    test_rr(&mut c, RCX, RCX);
    let eq_zero = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA6]); // cld; repe cmpsb
    let ne_bytes = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, eq_zero);
    mov_ri64(&mut c, RAX, 1);
    patch_rel32_here(&mut c, ne_len);
    patch_rel32_here(&mut c, ne_bytes);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StrConcat(a, b)
    cmp_ri32(&mut c, R12, Intrinsic::StrConcat as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, R9, R14, 8);
    mov_rm(&mut c, R10, R8, 8);
    mov_rm(&mut c, R11, R9, 8);
    mov_rr(&mut c, RCX, R10);
    add_rr(&mut c, RCX, R11);
    mov_rr(&mut c, RBX, RCX); // total_len
    add_ri32(&mut c, RCX, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, RBX);
    mov_rr(&mut c, RBX, RAX);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, RBX, 16);
    lea_rm(&mut c, RSI, R8, 16);
    mov_rm(&mut c, RCX, R8, 8);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    mov_rm(&mut c, R9, R14, 8);
    lea_rm(&mut c, RSI, R9, 16);
    mov_rm(&mut c, RCX, R9, 8);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]);
    mov_rr(&mut c, RAX, RBX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FileRead / FileReadBytes
    cmp_ri32(&mut c, R12, Intrinsic::FileRead as i32);
    let fr_match = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, R12, Intrinsic::FileReadBytes as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, fr_match);
    // Validate no embedded NUL in path
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, R8, 16);
    mov_rm(&mut c, RCX, R8, 8);
    test_rr(&mut c, RCX, RCX);
    let fr_path_ok = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF2, 0xAE]); // cld; repne scasb
    let fr_bad_path = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, fr_path_ok);
    // CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL)
    lea_rm(&mut c, RCX, R8, 16);
    mov_ri64(&mut c, RDX, 0x8000_0000u32 as i64);
    mov_ri64(&mut c, R8, 1);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 3); // OPEN_EXISTING
    mov_mr(&mut c, RSP, 32, RAX);
    mov_ri64(&mut c, RAX, 0x80); // FILE_ATTRIBUTE_NORMAL
    mov_mr(&mut c, RSP, 40, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 48, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::CreateFileA);
    cmp_ri32(&mut c, RAX, -1);
    let fr_open_fail = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RBX, RAX); // handle
    // GetFileSizeEx(handle, &BSS_IO_TMP)
    mov_rr(&mut c, RCX, RBX);
    emit_rip_lea(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_IO_TMP));
    emit_iat_call(&mut c, &mut patches, WinImport::GetFileSizeEx);
    test_rr(&mut c, RAX, RAX);
    let fr_size_fail = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_load(&mut c, &mut patches, R13, WinPatchTarget::Bss(BSS_IO_TMP)); // file_size
    lea_rm(&mut c, RCX, R13, 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RDI, RAX); // object ptr
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, RDI, 0, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RDI, 8, RAX);
    xor_rr(&mut c, RSI, RSI); // bytes_read_total = 0
    let fr_loop = c.len();
    cmp_rr(&mut c, RSI, R13);
    let fr_eof = emit_jcc_rel32(&mut c, 0x83); // jae
    mov_rr(&mut c, RCX, RBX);
    lea_rm(&mut c, RDX, RDI, 16);
    add_rr(&mut c, RDX, RSI);
    mov_rr(&mut c, R8, R13);
    sub_rr(&mut c, R8, RSI);
    cmp_ri32(&mut c, R8, 0x4000_0000);
    let fr_small = emit_jcc_rel32(&mut c, 0x86);
    mov_ri64(&mut c, R8, 0x4000_0000);
    patch_rel32_here(&mut c, fr_small);
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_IO_TMP));
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::ReadFile);
    test_rr(&mut c, RAX, RAX);
    let fr_read_fail = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_IO_TMP));
    c.extend_from_slice(&[0x41, 0x8B, 0x02]); // mov eax, dword [r10]
    test_rr(&mut c, RAX, RAX);
    let fr_eof2 = emit_jcc_rel32(&mut c, 0x84);
    add_rr(&mut c, RSI, RAX);
    jmp_local(&mut c, fr_loop);

    patch_rel32_here(&mut c, fr_eof);
    patch_rel32_here(&mut c, fr_eof2);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    // Validate UTF-8 if FileRead
    cmp_ri32(&mut c, R12, Intrinsic::FileReadBytes as i32);
    let fr_binary = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RBX, RSI); // preserve total_len across validate_utf8 (which clobbers rsi!)
    lea_rm(&mut c, RSI, RDI, 16);
    mov_rr(&mut c, RDX, RSI);
    add_rr(&mut c, RDX, RBX);
    call_local(&mut c, validate_utf8_off);
    test_rr(&mut c, RAX, RAX);
    let fr_bad_utf8 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RSI, RBX);
    mov_ri64(&mut c, RAX, STRING_HEADER as i64);
    let fr_hdr_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, fr_binary);
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    patch_rel32_here(&mut c, fr_hdr_done);
    mov_mr(&mut c, RDI, 0, RAX);
    mov_mr(&mut c, RDI, 8, RSI);
    lea_rm(&mut c, R10, RDI, 16);
    add_rr(&mut c, R10, RSI);
    c.extend_from_slice(&[0x41, 0xC6, 0x02, 0x00]); // mov byte [r10], 0
    mov_rr(&mut c, RAX, RDI);
    emit_ret_jmp(&mut c, &mut done_jumps);

    patch_rel32_here(&mut c, fr_bad_path);
    emit_raise_static(&mut c, bad_file_path_str);
    patch_rel32_here(&mut c, fr_open_fail);
    emit_raise_static(&mut c, open_read_err_str);
    patch_rel32_here(&mut c, fr_size_fail);
    patch_rel32_here(&mut c, fr_read_fail);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    emit_raise_static(&mut c, read_err_str);
    patch_rel32_here(&mut c, fr_bad_utf8);
    emit_raise_static(&mut c, utf8_err_str);
    patch_rel32_here(&mut c, skip);

    // Case: FileWrite / FileWriteBytes
    cmp_ri32(&mut c, R12, Intrinsic::FileWrite as i32);
    let fw_match = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, R12, Intrinsic::FileWriteBytes as i32);
    let fwb_match = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, R12, Intrinsic::PublishArtifact as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, fw_match);
    patch_rel32_here(&mut c, fwb_match);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, R8, 16);
    mov_rm(&mut c, RCX, R8, 8);
    test_rr(&mut c, RCX, RCX);
    let fw_path_ok = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0xFC, 0xF2, 0xAE]);
    let fw_bad_path = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, fw_path_ok);
    // CreateFileA(path, GENERIC_WRITE, 0, NULL, CREATE_ALWAYS=2, FILE_ATTRIBUTE_NORMAL=0x80, NULL)
    lea_rm(&mut c, RCX, R8, 16);
    mov_ri64(&mut c, RDX, 0x4000_0000);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 2); // CREATE_ALWAYS
    mov_mr(&mut c, RSP, 32, RAX);
    mov_ri64(&mut c, RAX, 0x80);
    mov_mr(&mut c, RSP, 40, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 48, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::CreateFileA);
    cmp_ri32(&mut c, RAX, -1);
    let fw_open_fail = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RBX, RAX);
    mov_rm(&mut c, RAX, R14, 8); // payload object
    mov_rm(&mut c, R8, RAX, 8); // byte length
    // Extra 27..=29 are FrozenBuffer/Slice/ReadSlice (pointer at [rax+16]); others are inline at rax+16.
    mov_rr(&mut c, R10, R15);
    add_ri32(&mut c, R10, -27);
    cmp_ri32(&mut c, R10, 2);
    let fw_inline = emit_jcc_rel32(&mut c, 0x87);
    mov_rm(&mut c, RDX, RAX, 16);
    let fw_ptr_ready = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, fw_inline);
    lea_rm(&mut c, RDX, RAX, 16);
    patch_rel32_here(&mut c, fw_ptr_ready);
    mov_rr(&mut c, RCX, RBX);
    call_local(&mut c, win_write_all_off);
    mov_rr(&mut c, RDI, RAX); // save write result
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    test_rr(&mut c, RDI, RDI);
    let fw_write_fail = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, fw_bad_path);
    emit_raise_static(&mut c, bad_file_path_str);
    patch_rel32_here(&mut c, fw_open_fail);
    emit_raise_static(&mut c, open_write_err_str);
    patch_rel32_here(&mut c, fw_write_fail);
    emit_raise_static(&mut c, write_err_str);
    patch_rel32_here(&mut c, skip);

    // Case: FileExists / IsDir / IsFile via GetFileAttributesA
    for (op_val, mode) in [
        (Intrinsic::FileExists as u32, 0),
        (Intrinsic::IsDir as u32, 1),
        (Intrinsic::IsFile as u32, 2),
    ] {
        cmp_ri32(&mut c, R12, op_val as i32);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        mov_rm(&mut c, R8, R14, 0);
        lea_rm(&mut c, RCX, R8, 16);
        emit_iat_call(&mut c, &mut patches, WinImport::GetFileAttributesA);
        // INVALID_FILE_ATTRIBUTES == 0xFFFF_FFFF (in eax)
        c.extend_from_slice(&[0x83, 0xF8, 0xFF]); // cmp eax, -1
        let invalid = emit_jcc_rel32(&mut c, 0x84);
        match mode {
            0 => {
                mov_ri64(&mut c, RAX, 1);
            }
            1 => {
                c.extend_from_slice(&[0xA9, 0x10, 0x00, 0x00, 0x00]); // test eax, 0x10 (FILE_ATTRIBUTE_DIRECTORY)
                c.extend_from_slice(&[0x0F, 0x95, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]); // setnz al; movzx rax, al
            }
            _ => {
                c.extend_from_slice(&[0xA9, 0x10, 0x00, 0x00, 0x00]);
                c.extend_from_slice(&[0x0F, 0x94, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]); // setz al; movzx rax, al
            }
        }
        let ok = emit_jmp_rel32(&mut c);
        patch_rel32_here(&mut c, invalid);
        xor_rr(&mut c, RAX, RAX);
        patch_rel32_here(&mut c, ok);
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: FileDelete (files and directories recursively)
    cmp_ri32(&mut c, R12, Intrinsic::FileDelete as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RBX, R8, 16); // path C-string
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::DeleteFileA);
    test_rr(&mut c, RAX, RAX);
    let del_ok = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::GetFileAttributesA);
    cmp_ri32(&mut c, RAX, -1);
    let del_err1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xA8, 0x10]); // test al, FILE_ATTRIBUTE_DIRECTORY
    let del_err2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RCX, RBX);
    call_local(&mut c, rm_dir_win_off);
    test_rr(&mut c, RAX, RAX);
    let del_ok2 = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32_here(&mut c, del_err1);
    patch_rel32_here(&mut c, del_err2);
    emit_raise_static(&mut c, delete_err_str);
    patch_rel32_here(&mut c, del_ok);
    patch_rel32_here(&mut c, del_ok2);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: DirCreate
    cmp_ri32(&mut c, R12, Intrinsic::DirCreate as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RCX, R8, 16);
    xor_rr(&mut c, RDX, RDX);
    emit_iat_call(&mut c, &mut patches, WinImport::CreateDirectoryA);
    test_rr(&mut c, RAX, RAX);
    let dir_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, dir_err_str);
    patch_rel32_here(&mut c, dir_ok);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: CellNew
    cmp_ri32(&mut c, R12, Intrinsic::CellNew as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RCX, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, CELL_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_rm(&mut c, RCX, R14, 0);
    mov_mr(&mut c, RAX, 8, RCX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: CellSet
    cmp_ri32(&mut c, R12, Intrinsic::CellSet as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    mov_rm(&mut c, RDX, R14, 8);
    mov_mr(&mut c, RCX, 8, RDX);
    call_local(&mut c, rt_write_barrier);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: BufNew / BufNewZeroed
    cmp_ri32(&mut c, R12, Intrinsic::BufNew as i32);
    let alloc = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, R12, Intrinsic::BufNewZeroed as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    let buf_ovf_skip = emit_jmp_rel32(&mut c);
    let buf_ovf_raise_off = c.len();
    emit_raise_static(&mut c, buf_ovf_err_str);
    patch_rel32_here(&mut c, buf_ovf_skip);
    patch_rel32_here(&mut c, alloc);
    mov_rm(&mut c, RBX, R14, 0); // len
    mov_rr(&mut c, R8, R15);
    and_ri32(&mut c, R8, 0xFF); // stride
    emit_checked_var_size(&mut c, RBX, R8, 16, buf_ovf_raise_off);
    // Reject near-u64::MAX byte counts that would overflow bump_alloc's header/page rounding (+31/+4111)
    mov_ri64(&mut c, RCX, (u64::MAX - 4143) as i64);
    cmp_rr(&mut c, RAX, RCX);
    jcc_local(&mut c, 0x87, buf_ovf_raise_off);
    mov_rr(&mut c, RCX, RAX);
    call_local(&mut c, bump_alloc_off);
    mov_mr(&mut c, RAX, 8, RBX);
    mov_ri64(&mut c, RCX, PTR_FREE_BUF_HEADER as i64);
    c.extend_from_slice(&[0x41, 0xF7, 0xC7, 0x00, 0x09, 0x00, 0x00]); // test r15d, 0x900 (is_ref | is_standalone_ref)
    let buf_ptr_free = emit_jcc_rel32(&mut c, 0x84); // jz (scalar buffer)
    mov_ri64(&mut c, RCX, REF_BUF_HEADER as i64);
    patch_rel32_here(&mut c, buf_ptr_free);
    mov_mr(&mut c, RAX, 0, RCX);
    cmp_ri32(&mut c, R12, Intrinsic::BufNewZeroed as i32);
    let zeroed = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, R9, RAX);
    lea_rm(&mut c, RDI, RAX, 16);
    mov_rm(&mut c, RAX, R14, 8); // init
    mov_rr(&mut c, RCX, RBX);
    c.push(0xFC); // cld
    let mut filled = [0; 3];
    for (i, (stride, store)) in [
        (1, &[0xF3, 0xAA][..]),
        (2, &[0xF3, 0x66, 0xAB]),
        (4, &[0xF3, 0xAB]),
    ]
    .into_iter()
    .enumerate()
    {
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

    // Case: BufAsSlice / BufAsReadSlice (32B: [+0]=SLICE_HEADER, [+8]=len, [+16]=data_ptr, [+24]=owner_ptr for GC)
    for op_val in [Intrinsic::BufAsSlice as u32, Intrinsic::BufAsReadSlice as u32] {
        cmp_ri32(&mut c, R12, op_val as i32);
        let skip = emit_jcc_rel32(&mut c, 0x85);
        mov_rm(&mut c, RBX, R14, 0);
        mov_ri64(&mut c, RCX, 32);
        call_local(&mut c, bump_alloc_off);
        mov_ri64(&mut c, RCX, SLICE_HEADER as i64);
        mov_mr(&mut c, RAX, 0, RCX);
        mov_rm(&mut c, RCX, RBX, 8);
        mov_mr(&mut c, RAX, 8, RCX);
        lea_rm(&mut c, RCX, RBX, 16);
        mov_mr(&mut c, RAX, 16, RCX);
        mov_mr(&mut c, RAX, 24, RBX); // keep backing buffer live for GC!
        emit_ret_jmp(&mut c, &mut done_jumps);
        patch_rel32_here(&mut c, skip);
    }

    // Case: SliceSub (32B: [+0]=SLICE_HEADER, preserves [+24]=owner_ptr for GC)
    cmp_ri32(&mut c, R12, Intrinsic::SliceSub as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0);
    mov_rm(&mut c, R8, R14, 8);
    mov_rm(&mut c, R9, R14, 16);
    sub_rr(&mut c, R9, R8);
    c.extend_from_slice(&[0x4D, 0x0F, 0xAF, 0xC7]); // imul r8, r15 (stride)
    mov_ri64(&mut c, RCX, 32);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, SLICE_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, R9);
    mov_rm(&mut c, RCX, RBX, 16);
    add_rr(&mut c, RCX, R8);
    mov_mr(&mut c, RAX, 16, RCX);
    mov_rm(&mut c, RCX, RBX, 24);
    mov_mr(&mut c, RAX, 24, RCX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: BufFreeze
    cmp_ri32(&mut c, R12, Intrinsic::BufFreeze as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    and_ri32(&mut c, R15, 0xFF);
    mov_rm(&mut c, RBX, R14, 0);
    mov_rm(&mut c, R8, RBX, 8);
    mov_rr(&mut c, R9, R8);
    c.extend_from_slice(&[0x4D, 0x0F, 0xAF, 0xCF]); // imul r9, r15
    lea_rm(&mut c, RCX, R9, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, PTR_FREE_FROZEN_HEADER as i64);
    mov_rm(&mut c, R10, RBX, 0);
    cmp_ri32(&mut c, R10, REF_BUF_HEADER as i32);
    let bf_is_pf = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RCX, REF_FROZEN_HEADER as i64);
    patch_rel32_here(&mut c, bf_is_pf);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, R8);
    lea_rm(&mut c, RDI, RAX, 24);
    mov_mr(&mut c, RAX, 16, RDI);
    lea_rm(&mut c, RSI, RBX, 16);
    mov_rr(&mut c, RCX, R9);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FrozenAsReadSlice (32B slice descriptor with [+0]=SLICE_HEADER, [+24]=owner=fb so SliceSub retains fb!)
    cmp_ri32(&mut c, R12, Intrinsic::FrozenAsReadSlice as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0); // fb
    mov_ri64(&mut c, RCX, 32);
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

    // Case: Identical
    cmp_ri32(&mut c, R12, Intrinsic::Identical as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, R9, R14, 8);
    xor_rr(&mut c, RAX, RAX);
    c.extend_from_slice(&[0x4D, 0x39, 0xC8, 0x0F, 0x94, 0xC0]);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: IdentityHash(obj) -> stable header-cached 30-bit seed (preserved across GC evacuation!)
    //       mixed via splitmix64. Non-Immix / static / large objects hash their address directly.
    cmp_ri32(&mut c, R12, Intrinsic::IdentityHash as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RAX, R14, 0); // obj
    test_rr(&mut c, RAX, RAX);
    let idh_direct1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xA8, 0x0F]); // test al, 15
    let idh_direct2 = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, R8, WinPatchTarget::Bss(BSS_HEAP_BASE));
    mov_rr(&mut c, R9, RAX);
    sub_rr(&mut c, R9, R8);
    cmp_ri32(&mut c, R9, 16);
    let idh_direct3 = emit_jcc_rel32(&mut c, 0x82);
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 7]); // shl r10, 7 (committed Immix bytes)
    cmp_rr(&mut c, R9, R10);
    let idh_direct4 = emit_jcc_rel32(&mut c, 0x83);
    mov_rm(&mut c, R8, RAX, -8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE8, 32]); // shr r8, 32
    cmp_ri32(&mut c, R8, GC_MAGIC_HI as i32);
    let idh_direct5 = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, RAX, -16);
    mov_rr(&mut c, R9, R8);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 32]); // shr r9, 32
    and_ri32(&mut c, R9, 0x1FFF_FFFF);
    test_rr(&mut c, R9, R9);
    let idh_have_seed = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_ID_HASH_NEXT));
    add_ri32(&mut c, R9, 1);
    and_ri32(&mut c, R9, 0x1FFF_FFFF);
    test_rr(&mut c, R9, R9);
    let idh_nonzero = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, R9, 1);
    patch_rel32_here(&mut c, idh_nonzero);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ID_HASH_NEXT), R9);
    mov_rr(&mut c, R10, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE2, 32]); // shl r10, 32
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
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 30]); // shr rcx, 30
    xor_rr(&mut c, RAX, RCX);
    mov_ri64(&mut c, RCX, 0xbf58476d1ce4e5b9u64 as i64);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
    mov_rr(&mut c, RCX, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 27]); // shr rcx, 27
    xor_rr(&mut c, RAX, RCX);
    mov_ri64(&mut c, RCX, 0x94d049bb133111ebu64 as i64);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: AnyTypeName(any_box) -> String
    cmp_ri32(&mut c, R12, Intrinsic::AnyTypeName as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    let tbl = crate::linux_rt::native_type_name_table();
    let over_tbl = emit_jmp_rel32(&mut c);
    let tbl_off = c.len();
    c.extend_from_slice(&tbl);
    patch_rel32_here(&mut c, over_tbl);
    mov_rm(&mut c, R8, R14, 0);
    mov_ri64(&mut c, R9, 1); // null -> Unit
    test_rr(&mut c, R8, R8);
    let atn_have = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, R8, 8);
    mov_rr(&mut c, R9, RAX);
    cmp_ri32(&mut c, RAX, 1);
    let atn_nonbuiltin = emit_jcc_rel32(&mut c, 0x82);
    cmp_ri32(&mut c, RAX, 39);
    let atn_have2 = emit_jcc_rel32(&mut c, 0x86);
    patch_rel32_here(&mut c, atn_nonbuiltin);
    xor_rr(&mut c, R9, R9); // 0 ("Named")
    test_rr(&mut c, RAX, RAX);
    let atn_have_named = emit_jcc_rel32(&mut c, 0x89); // jns
    mov_rr(&mut c, RDX, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xEA, 61]); // shr rdx, 61
    c.extend_from_slice(&[0x48, 0x83, 0xE2, 1]); // and rdx, 1
    test_rr(&mut c, RDX, RDX);
    let atn_nonfn = emit_jcc_rel32(&mut c, 0x84);
    mov_ri64(&mut c, R9, 24); // 24 ("Fn")
    let atn_have_fn = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, atn_nonfn);
    mov_rr(&mut c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 55]); // shr r9, 55
    c.extend_from_slice(&[0x49, 0x83, 0xE1, 0x3F]); // and r9, 0x3f
    cmp_ri32(&mut c, R9, 39);
    let atn_have3 = emit_jcc_rel32(&mut c, 0x86);
    xor_rr(&mut c, R9, R9);
    patch_rel32_here(&mut c, atn_have);
    patch_rel32_here(&mut c, atn_have2);
    patch_rel32_here(&mut c, atn_have_named);
    patch_rel32_here(&mut c, atn_have_fn);
    patch_rel32_here(&mut c, atn_have3);
    // lea rcx, [rip + (tbl_off - next_rip)]
    c.extend_from_slice(&[0x48, 0x8D, 0x0D]);
    let disp_pos = c.len();
    c.extend_from_slice(&0i32.to_le_bytes());
    let disp = (tbl_off as i64 - (disp_pos + 4) as i64) as i32;
    c[disp_pos..disp_pos + 4].copy_from_slice(&disp.to_le_bytes());
    let atn_walk = c.len();
    movzx_byte(&mut c, RDX, RCX, 0);
    test_rr(&mut c, R9, R9);
    let atn_found = emit_jcc_rel32(&mut c, 0x84);
    add_rr(&mut c, RCX, RDX);
    add_ri32(&mut c, RCX, 1);
    add_ri32(&mut c, R9, -1);
    jmp_local(&mut c, atn_walk);
    patch_rel32_here(&mut c, atn_found);
    add_ri32(&mut c, RCX, 1);
    call_local(&mut c, rt_alloc_string);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StrFromBytes(buf: Buffer/FrozenBuffer/Slice/ReadSlice U8) -> String
    // Lossy WHATWG maximal-subpart U+FFFD UTF-8 decoding (matches hosted Utf8Chunks, non-raising).
    cmp_ri32(&mut c, R12, Intrinsic::StrFromBytes as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0); // source container
    mov_rm(&mut c, RDX, R8, 8); // len
    lea_rm(&mut c, RSI, R8, 16); // default inline Buffer payload ptr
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
    mov_rm(&mut c, RDX, R8, 8);
    lea_rm(&mut c, RCX, R8, 16);
    cmp_ri32(&mut c, R15, 27);
    let sfb_f1 = emit_jcc_rel32(&mut c, 0x82);
    cmp_ri32(&mut c, R15, 29);
    let sfb_f2 = emit_jcc_rel32(&mut c, 0x87);
    mov_rm(&mut c, RCX, R8, 16);
    patch_rel32_here(&mut c, sfb_f1);
    patch_rel32_here(&mut c, sfb_f2);
    call_local(&mut c, rt_alloc_string);
    emit_ret_jmp(&mut c, &mut done_jumps);
    // Slow path: allocate out_len and decode with WHATWG U+FFFD maximal subparts
    patch_rel32_here(&mut c, sfb_lossy);
    lea_rm(&mut c, RCX, RBX, 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R12, RAX); // str_obj
    mov_ri64(&mut c, RAX, STRING_HEADER as i64);
    mov_mr(&mut c, R12, 0, RAX);
    mov_mr(&mut c, R12, 8, RBX);
    mov_rm(&mut c, R8, R14, 0); // reload source after potential GC
    mov_rm(&mut c, RDX, R8, 8);
    lea_rm(&mut c, RSI, R8, 16);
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

    // Case: GcCollect -> invoke full Major Immix mark-region collector!
    cmp_ri32(&mut c, R12, Intrinsic::GcCollect as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RCX, 1); // force_major = 1
    call_local(&mut c, gc_collect_off);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: GcLiveBytes -> BSS_HEAP_ALLOCATED
    cmp_ri32(&mut c, R12, Intrinsic::GcLiveBytes as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_HEAP_ALLOCATED));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ClockMonotonicNs -> QueryPerformanceCounter * 1e9 / QueryPerformanceFrequency
    cmp_ri32(&mut c, R12, Intrinsic::ClockMonotonicNs as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_QPC_FREQ));
    test_rr(&mut c, RAX, RAX);
    let has_freq = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_QPC_FREQ));
    emit_iat_call(&mut c, &mut patches, WinImport::QueryPerformanceFrequency);
    patch_rel32_here(&mut c, has_freq);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_IO_TMP));
    emit_iat_call(&mut c, &mut patches, WinImport::QueryPerformanceCounter);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_IO_TMP));
    mov_ri64(&mut c, RCX, 1_000_000_000);
    c.extend_from_slice(&[0x48, 0xF7, 0xE1]); // mul rcx -> rdx:rax
    emit_rip_load(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_QPC_FREQ));
    c.extend_from_slice(&[0x48, 0xF7, 0xF1]); // div rcx -> rax
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ClockWallNs -> (GetSystemTimeAsFileTime - 116444736000000000) * 100
    cmp_ri32(&mut c, R12, Intrinsic::ClockWallNs as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_IO_TMP));
    emit_iat_call(&mut c, &mut patches, WinImport::GetSystemTimeAsFileTime);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_IO_TMP));
    mov_ri64(&mut c, RCX, 116_444_736_000_000_000i64);
    sub_rr(&mut c, RAX, RCX);
    mov_ri64(&mut c, RCX, 100);
    c.extend_from_slice(&[0x48, 0x0F, 0xAF, 0xC1]); // imul rax, rcx
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: EntropyU64 -> BCryptGenRandom(NULL, &BSS_IO_TMP, 8, BCRYPT_USE_SYSTEM_PREFERRED_RNG=2)
    cmp_ri32(&mut c, R12, Intrinsic::EntropyU64 as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    xor_rr(&mut c, RCX, RCX);
    emit_rip_lea(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_IO_TMP));
    mov_ri64(&mut c, R8, 8);
    mov_ri64(&mut c, R9, 2);
    emit_iat_call(&mut c, &mut patches, WinImport::BCryptGenRandom);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_IO_TMP));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: SleepMs -> Sleep(ms)
    cmp_ri32(&mut c, R12, Intrinsic::SleepMs as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    emit_iat_call(&mut c, &mut patches, WinImport::Sleep);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: EnvHas(key) -> GetEnvironmentVariableA(key, NULL, 0) != 0
    cmp_ri32(&mut c, R12, Intrinsic::EnvHas as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RCX, R8, 16);
    xor_rr(&mut c, RDX, RDX);
    xor_rr(&mut c, R8, R8);
    emit_iat_call(&mut c, &mut patches, WinImport::GetEnvironmentVariableA);
    c.extend_from_slice(&[0x85, 0xC0, 0x0F, 0x95, 0xC0, 0x48, 0x0F, 0xB6, 0xC0]); // test eax, eax; setnz al; movzx rax, al
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: EnvGet(key) -> String ("" if unset)
    cmp_ri32(&mut c, R12, Intrinsic::EnvGet as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0); // key String
    lea_rm(&mut c, RCX, RBX, 16);
    xor_rr(&mut c, RDX, RDX);
    xor_rr(&mut c, R8, R8);
    emit_iat_call(&mut c, &mut patches, WinImport::GetEnvironmentVariableA);
    c.extend_from_slice(&[0x89, 0xC0]); // zero-extend eax -> rax
    mov_rr(&mut c, R13, RAX); // required size incl NUL (0 if missing)
    let env_retry = c.len();
    lea_rm(&mut c, RCX, R13, 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RDI, RAX);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, RDI, 0, RCX);
    test_rr(&mut c, R13, R13);
    let env_empty = emit_jcc_rel32(&mut c, 0x84);
    lea_rm(&mut c, RCX, RBX, 16);
    lea_rm(&mut c, RDX, RDI, 16);
    mov_rr(&mut c, R8, R13);
    emit_iat_call(&mut c, &mut patches, WinImport::GetEnvironmentVariableA);
    c.extend_from_slice(&[0x89, 0xC0]); // zero-extend actual length (or required size if grown) -> rax
    cmp_rr(&mut c, RAX, R13);
    let env_fits = emit_jcc_rel32(&mut c, 0x82); // jb: rax < r13 -> succeeded and fit
    mov_rr(&mut c, R13, RAX); // variable grew concurrently: reallocate with new required size
    jmp_local(&mut c, env_retry);
    patch_rel32_here(&mut c, env_fits);
    mov_mr(&mut c, RDI, 8, RAX);
    let env_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, env_empty);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RDI, 8, RAX);
    patch_rel32_here(&mut c, env_done);
    mov_rr(&mut c, RAX, RDI);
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
        (Intrinsic::Eq as i32, 0x94u8),
        (Intrinsic::StructuralEq as i32, 0x94u8),
        (Intrinsic::Ne as i32, 0x95u8),
        (Intrinsic::Lt as i32, 0x9Cu8),
        (Intrinsic::Le as i32, 0x9Eu8),
        (Intrinsic::Gt as i32, 0x9Fu8),
        (Intrinsic::Ge as i32, 0x9Du8),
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

    // Case: Cwd -> GetCurrentDirectoryA
    cmp_ri32(&mut c, R12, Intrinsic::Cwd as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_win64_sub_rsp_probed(&mut c, 4128); // 32B shadow + 4096B buf (16B aligned, page-probed)
    mov_ri64(&mut c, RCX, 4096);
    lea_rm(&mut c, RDX, RSP, 32);
    emit_iat_call(&mut c, &mut patches, WinImport::GetCurrentDirectoryA);
    c.extend_from_slice(&[0x89, 0xC0]); // zero-extend eax -> rax
    test_rr(&mut c, RAX, RAX);
    let cwd_err1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, 4096);
    let cwd_ok = emit_jcc_rel32(&mut c, 0x82); // jb: 0 < rax < 4096
    patch_rel32_here(&mut c, cwd_err1);
    add_ri32(&mut c, RSP, 4128);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, cwd_ok);
    lea_rm(&mut c, RCX, RSP, 32);
    mov_rr(&mut c, RDX, RAX);
    call_local(&mut c, rt_alloc_string);
    add_ri32(&mut c, RSP, 4128);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ExecutablePath -> GetModuleFileNameA(NULL, buf, 4096)
    cmp_ri32(&mut c, R12, Intrinsic::ExecutablePath as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_win64_sub_rsp_probed(&mut c, 4128); // 32B shadow + 4096B buf (page-probed)
    xor_rr(&mut c, RCX, RCX);
    lea_rm(&mut c, RDX, RSP, 32);
    mov_ri64(&mut c, R8, 4096);
    emit_iat_call(&mut c, &mut patches, WinImport::GetModuleFileNameA);
    c.extend_from_slice(&[0x89, 0xC0]);
    test_rr(&mut c, RAX, RAX);
    let exe_err1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, 4096);
    let exe_ok = emit_jcc_rel32(&mut c, 0x82); // jb: 0 < rax < 4096 (no truncation)
    patch_rel32_here(&mut c, exe_err1);
    add_ri32(&mut c, RSP, 4128);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, exe_ok);
    lea_rm(&mut c, RCX, RSP, 32);
    mov_rr(&mut c, RDX, RAX);
    call_local(&mut c, rt_alloc_string);
    add_ri32(&mut c, RSP, 4128);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ResolveRegularFile(root, rel) -> join + GetFileAttributesA + GetFullPathNameA
    cmp_ri32(&mut c, R12, Intrinsic::ResolveRegularFile as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    // Stack: 32B shadow + 4096B joined + 4096B full = 8224B (16B aligned, page-probed)
    emit_win64_sub_rsp_probed(&mut c, 8224);
    mov_rm(&mut c, R8, R14, 0); // root String
    mov_rm(&mut c, R9, R14, 8); // rel String
    lea_rm(&mut c, RDI, RSP, 32); // dst = joined
    mov_rm(&mut c, RCX, R8, 8); // root.len
    test_rr(&mut c, RCX, RCX);
    let rrf_no_root = emit_jcc_rel32(&mut c, 0x84);
    // Check if rel starts with '/', '\', or drive letter 'X:'
    mov_rm(&mut c, RAX, R9, 8);
    test_rr(&mut c, RAX, RAX);
    let rrf_do_join = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x41, 16]); // movzx eax, byte [r9+16]
    cmp_ri32(&mut c, RAX, b'/' as i32);
    let rrf_abs1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, b'\\' as i32);
    let rrf_abs2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, R9, 8);
    cmp_ri32(&mut c, RAX, 2);
    let rrf_do_join2 = emit_jcc_rel32(&mut c, 0x8C); // jl
    c.extend_from_slice(&[0x41, 0x0F, 0xB6, 0x41, 17]); // movzx eax, byte [r9+17]
    cmp_ri32(&mut c, RAX, b':' as i32);
    let rrf_abs3 = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, rrf_do_join);
    patch_rel32_here(&mut c, rrf_do_join2);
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
    // Copy root bytes
    lea_rm(&mut c, RSI, R8, 16);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    // Append '\\' if last char of root wasn't '/' or '\\'
    c.extend_from_slice(&[0x0F, 0xB6, 0x47, 0xFF]); // movzx eax, byte [rdi-1]
    cmp_ri32(&mut c, RAX, b'/' as i32);
    let rrf_has_sep1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, b'\\' as i32);
    let rrf_has_sep2 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xC6, 0x07, b'\\']); // mov byte [rdi], '\\'
    add_ri32(&mut c, RDI, 1);
    patch_rel32_here(&mut c, rrf_has_sep1);
    patch_rel32_here(&mut c, rrf_has_sep2);
    patch_rel32_here(&mut c, rrf_no_root);
    patch_rel32_here(&mut c, rrf_abs1);
    patch_rel32_here(&mut c, rrf_abs2);
    patch_rel32_here(&mut c, rrf_abs3);
    // Bounds check for rel-only path as well: rel.len < 4096
    mov_rm(&mut c, RCX, R9, 8);
    cmp_ri32(&mut c, RCX, 4096);
    let rrf_ov4 = emit_jcc_rel32(&mut c, 0x83); // jae
    // Append rel bytes + NUL
    lea_rm(&mut c, RSI, R9, 16);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // NUL
    // Check GetFileAttributesA(joined)
    lea_rm(&mut c, RCX, RSP, 32);
    emit_iat_call(&mut c, &mut patches, WinImport::GetFileAttributesA);
    cmp_ri32(&mut c, RAX, -1); // INVALID_FILE_ATTRIBUTES
    let rrf_not_found1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0xA9, 0x10, 0x00, 0x00, 0x00]); // test eax, FILE_ATTRIBUTE_DIRECTORY
    let rrf_not_found2 = emit_jcc_rel32(&mut c, 0x85);
    // GetFullPathNameA(joined, 4096, full, NULL)
    lea_rm(&mut c, RCX, RSP, 32);
    mov_ri64(&mut c, RDX, 4096);
    lea_rm(&mut c, R8, RSP, 4128);
    xor_rr(&mut c, R9, R9);
    emit_iat_call(&mut c, &mut patches, WinImport::GetFullPathNameA);
    c.extend_from_slice(&[0x89, 0xC0]);
    test_rr(&mut c, RAX, RAX);
    let rrf_not_found3 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, 4096);
    let rrf_not_found4 = emit_jcc_rel32(&mut c, 0x83); // jae (required size >= 4096)
    lea_rm(&mut c, RCX, RSP, 4128);
    mov_rr(&mut c, RDX, RAX);
    call_local(&mut c, rt_alloc_string);
    let rrf_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, rrf_ov1);
    patch_rel32_here(&mut c, rrf_ov2);
    patch_rel32_here(&mut c, rrf_ov3);
    patch_rel32_here(&mut c, rrf_ov4);
    patch_rel32_here(&mut c, rrf_not_found1);
    patch_rel32_here(&mut c, rrf_not_found2);
    patch_rel32_here(&mut c, rrf_not_found3);
    patch_rel32_here(&mut c, rrf_not_found4);
    lea_rm(&mut c, RCX, RSP, 32);
    xor_rr(&mut c, RDX, RDX);
    call_local(&mut c, rt_alloc_string);
    patch_rel32_here(&mut c, rrf_done);
    add_ri32(&mut c, RSP, 8224);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: EnvSet(key, val) -> SetEnvironmentVariableA
    cmp_ri32(&mut c, R12, Intrinsic::EnvSet as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    mov_rm(&mut c, R9, R14, 8);
    lea_rm(&mut c, RCX, R8, 16);
    lea_rm(&mut c, RDX, R9, 16);
    emit_iat_call(&mut c, &mut patches, WinImport::SetEnvironmentVariableA);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FileSize(path) -> CreateFileA + GetFileSizeEx + CloseHandle
    cmp_ri32(&mut c, R12, Intrinsic::FileSize as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RCX, R8, 16);
    mov_ri64(&mut c, RDX, 0x8000_0000u32 as i64); // GENERIC_READ
    mov_ri64(&mut c, R8, 7); // FILE_SHARE_READ|WRITE|DELETE
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 3); // OPEN_EXISTING
    mov_mr(&mut c, RSP, 32, RAX);
    mov_ri64(&mut c, RAX, 0x80);
    mov_mr(&mut c, RSP, 40, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 48, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::CreateFileA);
    cmp_ri32(&mut c, RAX, -1);
    let fs_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, open_read_err_str);
    patch_rel32_here(&mut c, fs_ok);
    mov_rr(&mut c, RBX, RAX);
    mov_rr(&mut c, RCX, RBX);
    emit_rip_lea(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_IO_TMP));
    emit_iat_call(&mut c, &mut patches, WinImport::GetFileSizeEx);
    mov_rr(&mut c, R13, RAX); // save BOOL result across CloseHandle
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    test_rr(&mut c, R13, R13);
    let fs_sz_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, read_err_str);
    patch_rel32_here(&mut c, fs_sz_ok);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_IO_TMP));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: FileAppend(path, content) -> CreateFileA(OPEN_ALWAYS) + SetFilePointerEx(FILE_END) + write_all
    cmp_ri32(&mut c, R12, Intrinsic::FileAppend as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RCX, R8, 16);
    mov_ri64(&mut c, RDX, 0x4000_0004i64); // GENERIC_WRITE | FILE_APPEND_DATA
    mov_ri64(&mut c, R8, 7);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 4); // OPEN_ALWAYS
    mov_mr(&mut c, RSP, 32, RAX);
    mov_ri64(&mut c, RAX, 0x80);
    mov_mr(&mut c, RSP, 40, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 48, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::CreateFileA);
    cmp_ri32(&mut c, RAX, -1);
    let fa_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, open_write_err_str);
    patch_rel32_here(&mut c, fa_ok);
    mov_rr(&mut c, RBX, RAX);
    mov_rr(&mut c, RCX, RBX);
    xor_rr(&mut c, RDX, RDX);
    xor_rr(&mut c, R8, R8);
    mov_ri64(&mut c, R9, 2); // FILE_END
    emit_iat_call(&mut c, &mut patches, WinImport::SetFilePointerEx);
    mov_rm(&mut c, R10, R14, 8);
    mov_rr(&mut c, RCX, RBX);
    lea_rm(&mut c, RDX, R10, 16);
    mov_rm(&mut c, R8, R10, 8);
    call_local(&mut c, win_write_all_off);
    mov_rr(&mut c, R13, RAX);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    test_rr(&mut c, R13, R13);
    let fa_w_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, write_err_str);
    patch_rel32_here(&mut c, fa_w_ok);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ReadLine -> GetStdHandle(-10) + unbounded growing buffer reading 1 byte until '\n'
    cmp_ri32(&mut c, R12, Intrinsic::ReadLine as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -64); // 48B outgoing + 16B scratch (1-byte buf at +48, bytesRead at +56)
    mov_ri64(&mut c, RCX, -10); // STD_INPUT_HANDLE
    emit_iat_call(&mut c, &mut patches, WinImport::GetStdHandle);
    mov_rr(&mut c, R15, RAX); // stdin handle
    mov_ri64(&mut c, R13, 256); // cap
    lea_rm(&mut c, RCX, R13, 16);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RSI, RAX); // buf (RSI is callee-saved on Win64; PTR_FREE_BUF_HEADER at +0, data at +16)
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, RSI, 0, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSI, 8, RAX);
    xor_rr(&mut c, RBX, RBX); // len
    let rl_loop = c.len();
    mov_rr(&mut c, RCX, R15);
    lea_rm(&mut c, RDX, RSP, 48); // 1-byte buf
    mov_ri64(&mut c, R8, 1);
    lea_rm(&mut c, R9, RSP, 56); // bytes read dword
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::ReadFile);
    test_rr(&mut c, RAX, RAX);
    let rl_done1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x8B, 0x44, 0x24, 56]); // mov eax, [rsp + 56]
    test_rr(&mut c, RAX, RAX);
    let rl_done2 = emit_jcc_rel32(&mut c, 0x84);
    movzx_byte(&mut c, RAX, RSP, 48);
    cmp_ri32(&mut c, RAX, 10);
    let rl_done3 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, 13);
    let rl_skip_cr = emit_jcc_rel32(&mut c, 0x84);
    cmp_rr(&mut c, RBX, R13);
    let rl_has_cap = emit_jcc_rel32(&mut c, 0x82); // jb
    add_rr(&mut c, R13, R13); // cap *= 2
    lea_rm(&mut c, RCX, R13, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, R8, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, RAX, 0, R8);
    xor_rr(&mut c, R8, R8);
    mov_mr(&mut c, RAX, 8, R8);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, RSI, 16);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb (rsi -> rdi)
    mov_rr(&mut c, RSI, RAX);
    movzx_byte(&mut c, RAX, RSP, 48);
    patch_rel32_here(&mut c, rl_has_cap);
    c.extend_from_slice(&[0x88, 0x44, 0x1E, 0x10]); // mov byte [rsi + rbx + 16], al
    c.extend_from_slice(&[0x48, 0xFF, 0xC3]); // inc rbx
    patch_rel32_here(&mut c, rl_skip_cr);
    jmp_local(&mut c, rl_loop);
    patch_rel32_here(&mut c, rl_done1);
    patch_rel32_here(&mut c, rl_done2);
    patch_rel32_here(&mut c, rl_done3);
    lea_rm(&mut c, RCX, RSI, 16);
    mov_rr(&mut c, RDX, RBX);
    call_local(&mut c, rt_alloc_string);
    add_ri32(&mut c, RSP, 64);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: StdinReadAll -> GetStdHandle(-10) + unbounded chunked ReadFile until EOF -> String
    cmp_ri32(&mut c, R12, Intrinsic::StdinReadAll as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -64); // 48B outgoing + bytesRead at +56
    mov_ri64(&mut c, RCX, -10);
    emit_iat_call(&mut c, &mut patches, WinImport::GetStdHandle);
    mov_rr(&mut c, R15, RAX);
    mov_ri64(&mut c, R13, 4096); // cap
    lea_rm(&mut c, RCX, R13, 16);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, RSI, RAX); // buf (PTR_FREE_BUF_HEADER at +0, data at +16)
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, RSI, 0, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSI, 8, RAX);
    xor_rr(&mut c, RBX, RBX); // len
    let sr_loop = c.len();
    cmp_rr(&mut c, RBX, R13);
    let sr_has_cap = emit_jcc_rel32(&mut c, 0x82); // jb
    add_rr(&mut c, R13, R13);
    lea_rm(&mut c, RCX, R13, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, R8, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, RAX, 0, R8);
    xor_rr(&mut c, R8, R8);
    mov_mr(&mut c, RAX, 8, R8);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, RSI, 16);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb
    mov_rr(&mut c, RSI, RAX);
    patch_rel32_here(&mut c, sr_has_cap);
    mov_rr(&mut c, RCX, R15);
    lea_rm(&mut c, RDX, RSI, 16);
    add_rr(&mut c, RDX, RBX);
    mov_rr(&mut c, R8, R13);
    sub_rr(&mut c, R8, RBX);
    lea_rm(&mut c, R9, RSP, 56);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::ReadFile);
    test_rr(&mut c, RAX, RAX);
    let sr_done1 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x8B, 0x44, 0x24, 56]); // mov eax, [rsp + 56]
    test_rr(&mut c, RAX, RAX);
    let sr_done2 = emit_jcc_rel32(&mut c, 0x84);
    add_rr(&mut c, RBX, RAX);
    jmp_local(&mut c, sr_loop);
    patch_rel32_here(&mut c, sr_done1);
    patch_rel32_here(&mut c, sr_done2);
    lea_rm(&mut c, RCX, RSI, 16);
    mov_rr(&mut c, RDX, RBX);
    call_local(&mut c, rt_alloc_string);
    add_ri32(&mut c, RSP, 64);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: DirList(path) -> FindFirstFileA / FindNextFileA -> dynamically grown Buffer String
    cmp_ri32(&mut c, R12, Intrinsic::DirList as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_win64_sub_rsp_probed(&mut c, 4496); // 32B shadow + 4096B pattern + 352B WIN32_FIND_DATAA + 16B cap slot (page-probed)
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RSI, R8, 16);
    mov_rm(&mut c, RCX, R8, 8);
    cmp_ri32(&mut c, RCX, 4090);
    let dl_len_ok = emit_jcc_rel32(&mut c, 0x86);
    mov_ri64(&mut c, RCX, 4090);
    patch_rel32_here(&mut c, dl_len_ok);
    lea_rm(&mut c, RDI, RSP, 32);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // rep movsb
    c.extend_from_slice(&[0xC6, 0x07, b'\\', 0xC6, 0x47, 1, b'*', 0xC6, 0x47, 2, 0]);
    lea_rm(&mut c, RCX, RSP, 32);
    lea_rm(&mut c, RDX, RSP, 4128); // WIN32_FIND_DATAA
    emit_iat_call(&mut c, &mut patches, WinImport::FindFirstFileA);
    cmp_ri32(&mut c, RAX, -1);
    let dl_ok = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, 4496);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, dl_ok);
    mov_rr(&mut c, RBX, RAX); // hFind
    mov_ri64(&mut c, RAX, 128);
    mov_mr(&mut c, RSP, 4480, RAX); // cap = 128
    mov_ri64(&mut c, RCX, 16 + 128 * 8);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R13, RAX);
    mov_ri64(&mut c, RAX, REF_BUF_HEADER as i64);
    mov_mr(&mut c, R13, 0, RAX);
    xor_rr(&mut c, R15, R15);
    let dl_loop = c.len();
    lea_rm(&mut c, RDI, RSP, 4128 + 44); // cFileName
    movzx_byte(&mut c, RAX, RDI, 0);
    cmp_ri32(&mut c, RAX, 46);
    let dl_keep1 = emit_jcc_rel32(&mut c, 0x85);
    movzx_byte(&mut c, RAX, RDI, 1);
    test_rr(&mut c, RAX, RAX);
    let dl_skip1 = emit_jcc_rel32(&mut c, 0x84);
    cmp_ri32(&mut c, RAX, 46);
    let dl_keep2 = emit_jcc_rel32(&mut c, 0x85);
    movzx_byte(&mut c, RAX, RDI, 2);
    test_rr(&mut c, RAX, RAX);
    let dl_skip2 = emit_jcc_rel32(&mut c, 0x84);
    patch_rel32_here(&mut c, dl_keep1);
    patch_rel32_here(&mut c, dl_keep2);
    // Grow Buffer String dynamically if r15 == cap
    mov_rm(&mut c, RAX, RSP, 4480);
    cmp_rr(&mut c, R15, RAX);
    let dl_has_cap = emit_jcc_rel32(&mut c, 0x82); // jb
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 1]); // shl rax, 1 (new_cap = cap * 2)
    mov_mr(&mut c, RSP, 4480, RAX);
    mov_rr(&mut c, RCX, RAX);
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 3]); // shl rcx, 3
    add_ri32(&mut c, RCX, 16);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, REF_BUF_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_mr(&mut c, RAX, 8, R15);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, R13, 16);
    mov_rr(&mut c, RCX, R15);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xA5]); // cld; rep movsq
    mov_rr(&mut c, R13, RAX);
    lea_rm(&mut c, RDI, RSP, 4128 + 44); // reload cFileName
    patch_rel32_here(&mut c, dl_has_cap);
    xor_rr(&mut c, RDX, RDX);
    let dl_sl = c.len();
    c.extend_from_slice(&[0x80, 0x3C, 0x17, 0x00]); // cmp byte [rdi + rdx], 0
    let dl_sl_done = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0xFF, 0xC2]); // inc rdx
    jmp_local(&mut c, dl_sl);
    patch_rel32_here(&mut c, dl_sl_done);
    mov_rr(&mut c, RCX, RDI);
    call_local(&mut c, rt_alloc_string);
    c.extend_from_slice(&[0x4B, 0x89, 0x44, 0xFD, 16]); // mov [r13 + r15*8 + 16], rax
    c.extend_from_slice(&[0x49, 0xFF, 0xC7]); // inc r15
    mov_mr(&mut c, R13, 8, R15); // keep REF_BUF len live across subsequent GCs
    mov_rr(&mut c, RCX, R13);
    mov_rr(&mut c, RDX, RAX);
    call_local(&mut c, rt_write_barrier);
    patch_rel32_here(&mut c, dl_skip1);
    patch_rel32_here(&mut c, dl_skip2);
    mov_rr(&mut c, RCX, RBX);
    lea_rm(&mut c, RDX, RSP, 4128);
    emit_iat_call(&mut c, &mut patches, WinImport::FindNextFileA);
    test_rr(&mut c, RAX, RAX);
    let dl_more = emit_jcc_rel32(&mut c, 0x85);
    patch_rel32(&mut c, dl_more, dl_loop);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::FindClose);
    add_ri32(&mut c, RSP, 4496);
    mov_mr(&mut c, R13, 8, R15);
    mov_rr(&mut c, RAX, R13);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: ProcRun(cmd) -> CreatePipe + CreateProcessA("cmd.exe /C " + cmd) + dynamic ReadFile + WaitForSingleObject + GetExitCodeProcess
    // Keeps hStdError on STD_ERROR_HANDLE (never merges stderr into captured stdout) and grows capture buffer dynamically!
    cmp_ri32(&mut c, R12, Intrinsic::ProcRun as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -320);
    lea_rm(&mut c, RDI, RSP, 80);
    xor_rr(&mut c, RAX, RAX);
    mov_ri64(&mut c, RCX, 22);
    c.extend_from_slice(&[0xFC, 0xF3, 0x48, 0xAB]);
    mov_ri64(&mut c, RAX, 24);
    mov_mr(&mut c, RSP, 80, RAX); // sa.nLength = 24
    mov_ri64(&mut c, RAX, 1);
    mov_mr(&mut c, RSP, 96, RAX); // sa.bInheritHandle = TRUE
    lea_rm(&mut c, RCX, RSP, 104); // &hRead
    lea_rm(&mut c, RDX, RSP, 112); // &hWrite
    lea_rm(&mut c, R8, RSP, 80); // &sa
    xor_rr(&mut c, R9, R9);
    emit_iat_call(&mut c, &mut patches, WinImport::CreatePipe);
    test_rr(&mut c, RAX, RAX);
    let pr_p_ok = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, 320);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, pr_p_ok);
    mov_rm(&mut c, RCX, RSP, 104); // hRead
    mov_ri64(&mut c, RDX, 1); // HANDLE_FLAG_INHERIT
    xor_rr(&mut c, R8, R8);
    emit_iat_call(&mut c, &mut patches, WinImport::SetHandleInformation);
    mov_rm(&mut c, RBX, R14, 0); // cmd String
    mov_rm(&mut c, R13, RBX, 8); // cmd len
    lea_rm(&mut c, RCX, R13, 48); // 16B GC header + 11B "cmd.exe /C " + cmd + NUL + pad
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R15, RAX); // GC-managed PTR_FREE_BUF_HEADER cmdline buffer
    mov_ri64(&mut c, RAX, PTR_FREE_BUF_HEADER as i64);
    mov_mr(&mut c, R15, 0, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R15, 8, RAX);
    mov_ri64(&mut c, RAX, 0x2065_7865_2E64_6D63i64); // "cmd.exe "
    mov_mr(&mut c, R15, 16, RAX);
    c.extend_from_slice(&[0x41, 0xC6, 0x47, 24, b'/', 0x41, 0xC6, 0x47, 25, b'C', 0x41, 0xC6, 0x47, 26, b' ']);
    lea_rm(&mut c, RDI, R15, 27);
    lea_rm(&mut c, RSI, RBX, 16);
    mov_rr(&mut c, RCX, R13);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]); // NUL
    mov_ri64(&mut c, RAX, 104);
    mov_mr(&mut c, RSP, 120, RAX); // cb = 104
    mov_ri64(&mut c, RAX, 0x100); // STARTF_USESTDHANDLES
    c.extend_from_slice(&[0x89, 0x84, 0x24]);
    c.extend_from_slice(&(120i32 + 60).to_le_bytes()); // dwFlags at +60
    mov_ri64(&mut c, RCX, -10); // STD_INPUT_HANDLE
    emit_iat_call(&mut c, &mut patches, WinImport::GetStdHandle);
    mov_mr(&mut c, RSP, 120 + 80, RAX); // hStdInput
    mov_rm(&mut c, RAX, RSP, 112); // hWrite
    mov_mr(&mut c, RSP, 120 + 88, RAX); // hStdOutput
    mov_ri64(&mut c, RCX, -12); // STD_ERROR_HANDLE (do NOT merge stderr into captured stdout!)
    emit_iat_call(&mut c, &mut patches, WinImport::GetStdHandle);
    mov_mr(&mut c, RSP, 120 + 96, RAX); // hStdError
    xor_rr(&mut c, RCX, RCX);
    lea_rm(&mut c, RDX, R15, 16);
    xor_rr(&mut c, R8, R8);
    xor_rr(&mut c, R9, R9);
    mov_ri64(&mut c, RAX, 1); // bInheritHandles = TRUE
    mov_mr(&mut c, RSP, 32, RAX);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 40, RAX); // dwCreationFlags = 0
    mov_mr(&mut c, RSP, 48, RAX); // lpEnvironment = NULL
    mov_mr(&mut c, RSP, 56, RAX); // lpCurrentDirectory = NULL
    lea_rm(&mut c, RAX, RSP, 120);
    mov_mr(&mut c, RSP, 64, RAX); // &si
    lea_rm(&mut c, RAX, RSP, 224);
    mov_mr(&mut c, RSP, 72, RAX); // &pi
    emit_iat_call(&mut c, &mut patches, WinImport::CreateProcessA);
    mov_rr(&mut c, RBX, RAX);
    mov_rm(&mut c, RCX, RSP, 112);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    test_rr(&mut c, RBX, RBX);
    let pr_cp_ok = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, RSP, 104);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    add_ri32(&mut c, RSP, 320);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, pr_cp_ok);
    mov_ri64(&mut c, RAX, 65536);
    mov_mr(&mut c, RSP, 256, RAX);
    mov_ri64(&mut c, RCX, 65536 + 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R13, RAX);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, R13, 0, RCX);
    xor_rr(&mut c, R15, R15);
    let pr_rd_loop = c.len();
    mov_rm(&mut c, R8, RSP, 256); // cap
    sub_rr(&mut c, R8, R15); // remaining = cap - len
    test_rr(&mut c, R8, R8);
    let pr_has_space = emit_jcc_rel32(&mut c, 0x8F); // jg
    mov_rm(&mut c, RAX, RSP, 256);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 1]); // shl rax, 1
    mov_mr(&mut c, RSP, 256, RAX);
    lea_rm(&mut c, RCX, RAX, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    lea_rm(&mut c, RDI, RAX, 16);
    lea_rm(&mut c, RSI, R13, 16);
    mov_rr(&mut c, RCX, R15);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    mov_rr(&mut c, R13, RAX);
    mov_rm(&mut c, R8, RSP, 256);
    sub_rr(&mut c, R8, R15);
    patch_rel32_here(&mut c, pr_has_space);
    mov_rm(&mut c, RCX, RSP, 104); // hRead
    c.extend_from_slice(&[0x4B, 0x8D, 0x54, 0x3D, 16]); // lea rdx, [r13 + r15 + 16]
    lea_rm(&mut c, R9, RSP, 248);
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX);
    emit_iat_call(&mut c, &mut patches, WinImport::ReadFile);
    test_rr(&mut c, RAX, RAX);
    let pr_rd_done2 = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x8B, 0x84, 0x24]);
    c.extend_from_slice(&248i32.to_le_bytes());
    test_rr(&mut c, RAX, RAX);
    let pr_rd_done3 = emit_jcc_rel32(&mut c, 0x84);
    add_rr(&mut c, R15, RAX);
    jmp_local(&mut c, pr_rd_loop);
    patch_rel32_here(&mut c, pr_rd_done2);
    patch_rel32_here(&mut c, pr_rd_done3);
    mov_rm(&mut c, RCX, RSP, 104);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    mov_rm(&mut c, RCX, RSP, 224); // pi.hProcess
    mov_ri64(&mut c, RDX, 0xFFFF_FFFFu32 as i64); // INFINITE
    emit_iat_call(&mut c, &mut patches, WinImport::WaitForSingleObject);
    mov_rm(&mut c, RCX, RSP, 224);
    lea_rm(&mut c, RDX, RSP, 248);
    emit_iat_call(&mut c, &mut patches, WinImport::GetExitCodeProcess);
    mov_rm(&mut c, RCX, RSP, 224);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    mov_rm(&mut c, RCX, RSP, 232); // pi.hThread
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    c.extend_from_slice(&[0x8B, 0x84, 0x24]);
    c.extend_from_slice(&248i32.to_le_bytes()); // exit code
    add_ri32(&mut c, RSP, 320);
    test_rr(&mut c, RAX, RAX);
    let pr_exit_ok = emit_jcc_rel32(&mut c, 0x84);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, pr_exit_ok);
    mov_mr(&mut c, R13, 8, R15);
    c.extend_from_slice(&[0x43, 0xC6, 0x44, 0x3D, 16, 0x00]); // mov byte [r13 + r15 + 16], 0
    mov_rr(&mut c, RAX, R13);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: TcpListen(addr) -> WSAStartup + socket + setsockopt(SO_REUSEADDR) + bind + listen
    cmp_ri32(&mut c, R12, Intrinsic::TcpListen as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -64); // 48B outgoing + 16B sockaddr (16B aligned) -> [rsp+40]=arg5, [rsp+48..64]=sockaddr
    call_local(&mut c, ensure_wsa_off);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, R8, 16);
    mov_rm(&mut c, RSI, R8, 8);
    lea_rm(&mut c, RDX, RSP, 48);
    call_local(&mut c, resolve_addr_win_off);
    test_rr(&mut c, RAX, RAX);
    let tl_err1 = emit_jcc_rel32(&mut c, 0x84);
    mov_ri64(&mut c, RCX, 2); // AF_INET
    mov_ri64(&mut c, RDX, 1); // SOCK_STREAM
    mov_ri64(&mut c, R8, 6); // IPPROTO_TCP
    emit_iat_call(&mut c, &mut patches, WinImport::Socket);
    cmp_ri32(&mut c, RAX, -1);
    let tl_err2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RBX, RAX);
    mov_ri64(&mut c, RAX, 1);
    mov_mr(&mut c, RSP, 40, RAX); // reuseaddr optval = 1
    mov_rr(&mut c, RCX, RBX);
    mov_ri64(&mut c, RDX, 0xFFFF); // SOL_SOCKET
    mov_ri64(&mut c, R8, 4); // SO_REUSEADDR
    lea_rm(&mut c, R9, RSP, 40);
    mov_ri64(&mut c, RAX, 4);
    mov_mr(&mut c, RSP, 32, RAX); // arg5: optlen = 4
    emit_iat_call(&mut c, &mut patches, WinImport::Setsockopt);
    mov_rr(&mut c, RCX, RBX);
    lea_rm(&mut c, RDX, RSP, 48);
    mov_ri64(&mut c, R8, 16);
    emit_iat_call(&mut c, &mut patches, WinImport::Bind);
    c.extend_from_slice(&[0x85, 0xC0]); // test eax, eax
    let tl_err3 = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RCX, RBX);
    mov_ri64(&mut c, RDX, 128);
    emit_iat_call(&mut c, &mut patches, WinImport::Listen);
    c.extend_from_slice(&[0x85, 0xC0]);
    let tl_err4 = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, 64);
    mov_rr(&mut c, RAX, RBX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, tl_err3);
    patch_rel32_here(&mut c, tl_err4);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::Closesocket);
    patch_rel32_here(&mut c, tl_err1);
    patch_rel32_here(&mut c, tl_err2);
    add_ri32(&mut c, RSP, 64);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, skip);

    // Case: TcpAccept(listener) -> accept
    cmp_ri32(&mut c, R12, Intrinsic::TcpAccept as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    xor_rr(&mut c, RDX, RDX);
    xor_rr(&mut c, R8, R8);
    emit_iat_call(&mut c, &mut patches, WinImport::Accept);
    cmp_ri32(&mut c, RAX, -1);
    let ta_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, ta_ok);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: TcpConnect(addr) -> WSAStartup + socket + connect
    cmp_ri32(&mut c, R12, Intrinsic::TcpConnect as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, -64);
    call_local(&mut c, ensure_wsa_off);
    mov_rm(&mut c, R8, R14, 0);
    lea_rm(&mut c, RDI, R8, 16);
    mov_rm(&mut c, RSI, R8, 8);
    lea_rm(&mut c, RDX, RSP, 48);
    call_local(&mut c, resolve_addr_win_off);
    test_rr(&mut c, RAX, RAX);
    let tc_err1 = emit_jcc_rel32(&mut c, 0x84);
    mov_ri64(&mut c, RCX, 2);
    mov_ri64(&mut c, RDX, 1);
    mov_ri64(&mut c, R8, 6);
    emit_iat_call(&mut c, &mut patches, WinImport::Socket);
    cmp_ri32(&mut c, RAX, -1);
    let tc_err2 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RBX, RAX);
    mov_rr(&mut c, RCX, RBX);
    lea_rm(&mut c, RDX, RSP, 48);
    mov_ri64(&mut c, R8, 16);
    emit_iat_call(&mut c, &mut patches, WinImport::Connect);
    c.extend_from_slice(&[0x85, 0xC0]);
    let tc_err3 = emit_jcc_rel32(&mut c, 0x85);
    add_ri32(&mut c, RSP, 64);
    mov_rr(&mut c, RAX, RBX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, tc_err3);
    mov_rr(&mut c, RCX, RBX);
    emit_iat_call(&mut c, &mut patches, WinImport::Closesocket);
    patch_rel32_here(&mut c, tc_err1);
    patch_rel32_here(&mut c, tc_err2);
    add_ri32(&mut c, RSP, 64);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, skip);

    // Case: TcpRead(sock, max_bytes) -> recv -> String
    cmp_ri32(&mut c, R12, Intrinsic::TcpRead as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0);
    mov_rm(&mut c, R13, R14, 8);
    cmp_ri32(&mut c, R13, 1);
    let tr_ge1 = emit_jcc_rel32(&mut c, 0x83);
    mov_ri64(&mut c, R13, 1);
    patch_rel32_here(&mut c, tr_ge1);
    cmp_ri32(&mut c, R13, 1_048_576);
    let tr_le = emit_jcc_rel32(&mut c, 0x86);
    mov_ri64(&mut c, R13, 1_048_576);
    patch_rel32_here(&mut c, tr_le);
    lea_rm(&mut c, RCX, R13, 24);
    call_local(&mut c, bump_alloc_off);
    mov_rr(&mut c, R15, RAX);
    mov_ri64(&mut c, RCX, STRING_HEADER as i64);
    mov_mr(&mut c, R15, 0, RCX);
    mov_rr(&mut c, RCX, RBX);
    lea_rm(&mut c, RDX, R15, 16);
    mov_rr(&mut c, R8, R13);
    xor_rr(&mut c, R9, R9);
    emit_iat_call(&mut c, &mut patches, WinImport::Recv);
    c.extend_from_slice(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
    test_rr(&mut c, RAX, RAX);
    let tr_ok = emit_jcc_rel32(&mut c, 0x89);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, tr_ok);
    mov_mr(&mut c, R15, 8, RAX);
    c.extend_from_slice(&[0x41, 0xC6, 0x44, 0x07, 16, 0x00]); // mov byte [r15 + rax + 16], 0
    mov_rr(&mut c, RAX, R15);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: TcpWrite(sock, data) -> send -> USize
    cmp_ri32(&mut c, R12, Intrinsic::TcpWrite as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    mov_rm(&mut c, R10, R14, 8);
    lea_rm(&mut c, RDX, R10, 16);
    mov_rm(&mut c, R8, R10, 8);
    xor_rr(&mut c, R9, R9);
    emit_iat_call(&mut c, &mut patches, WinImport::Send);
    c.extend_from_slice(&[0x48, 0x63, 0xC0]); // movsxd rax, eax
    test_rr(&mut c, RAX, RAX);
    let tw_ok = emit_jcc_rel32(&mut c, 0x89);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, tw_ok);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: HandleClose(sock) -> closesocket
    cmp_ri32(&mut c, R12, Intrinsic::HandleClose as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    emit_iat_call(&mut c, &mut patches, WinImport::Closesocket);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadSpawn(closure: (Fn () Any)) -> I64 (ctx ptr)
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadSpawn as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0); // closure
    // Deep-export closure & all sendable captures on spawner thread so worker owns zero pointers into spawner heap!
    call_local(&mut c, rt_isolate_export_closure_off);
    cmp_ri32(&mut c, RAX, -1);
    let ts_fail_exp = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, R13, RAX); // exported closure handle (slab | 1, or passthrough)
    xor_rr(&mut c, RCX, RCX);
    mov_ri64(&mut c, RDX, WORKER_CTX_BYTES);
    mov_ri64(&mut c, R8, 0x3000);
    mov_ri64(&mut c, R9, 0x04);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let ts_fail1 = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RBX, RAX); // ctx
    mov_mr(&mut c, RBX, 0, R13); // ctx.closure = exported slab handle
    // Snapshot spawner's BSS_GLOBALS into ctx without leaking raw main-heap pointers!
    // Save R14 (args_ptr) not needed after reading args[0]; R12 = src_globals, R15 = heap_base, R14 = heap_bytes.
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_IS_WORKER));
    test_rr(&mut c, R10, R10);
    let ts_src_w = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, R12, WinPatchTarget::Bss(BSS_GLOBALS));
    let ts_src_ok = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_src_w);
    emit_get_iso(&mut c, &mut patches, R12);
    lea_rm(&mut c, R12, R12, BSS_GLOBALS as i32);
    patch_rel32_here(&mut c, ts_src_ok);
    emit_rip_load(&mut c, &mut patches, R15, WinPatchTarget::Bss(BSS_HEAP_BASE));
    emit_rip_load(&mut c, &mut patches, R14, WinPatchTarget::Bss(BSS_IMMIX_LIMIT_LINE));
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
    // Scalar / .rodata pointer: copy directly
    c.extend_from_slice(&[0x4A, 0x89, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    let ts_gl_next2 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_gl_heap);
    // Heap object in spawner's heap: handle Cell globals (tag 3/4) & immutable globals (tag 1)
    mov_rm(&mut c, RDX, RAX, 0);
    cmp_ri32(&mut c, RDX, CELL_HEADER as i32);
    let ts_gl_not_cell = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RAX, RAX, 8); // inner = cell.val
    call_local(&mut c, is_in_my_heap_off);
    test_rr(&mut c, R10, R10);
    let ts_cell_heap = emit_jcc_rel32(&mut c, 0x85);
    // Cell holding scalar / .rodata (tag = 3)
    c.extend_from_slice(&[0x4A, 0x89, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    c.extend_from_slice(&[0x42, 0xC6, 0x84, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes());
    c.push(3);
    let ts_gl_next3 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_cell_heap);
    // Cell holding sendable heap value (tag = 4)
    mov_rr(&mut c, RCX, RAX);
    call_local(&mut c, rt_isolate_export_off);
    cmp_ri32(&mut c, RAX, -1);
    let ts_gl_next5 = emit_jcc_rel32(&mut c, 0x84); // non-sendable cell inner -> leave 0!
    c.extend_from_slice(&[0x4A, 0x89, 0x44, 0xEB, WORKER_CTX_GLOBALS_OFF as u8]);
    c.extend_from_slice(&[0x42, 0xC6, 0x84, 0x2B]);
    c.extend_from_slice(&WORKER_CTX_TAGS_OFF.to_le_bytes());
    c.push(4);
    let ts_gl_next6 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_gl_not_cell);
    mov_rr(&mut c, RCX, RAX);
    call_local(&mut c, rt_isolate_export_off);
    cmp_ri32(&mut c, RAX, -1);
    let ts_gl_next4 = emit_jcc_rel32(&mut c, 0x84); // non-sendable -> leave 0!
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
    xor_rr(&mut c, RCX, RCX); // lpThreadAttributes = NULL
    xor_rr(&mut c, RDX, RDX); // dwStackSize = 0 (default)
    emit_lea_text_local(&mut c, R8, win_thread_trampoline_off); // lpStartAddress
    mov_rr(&mut c, R9, RBX); // lpParameter = ctx
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, RSP, 32, RAX); // dwCreationFlags = 0
    mov_mr(&mut c, RSP, 40, RAX); // lpThreadId = NULL
    emit_iat_call(&mut c, &mut patches, WinImport::CreateThread);
    test_rr(&mut c, RAX, RAX);
    let ts_ok = emit_jcc_rel32(&mut c, 0x85);
    // Free any exported global transfer slabs (tag == 1 or 4) before freeing ctx on spawn failure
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
    mov_rr(&mut c, RCX, RAX);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    patch_rel32_here(&mut c, ts_cl_skip);
    add_ri32(&mut c, R13, 1);
    jmp_local(&mut c, ts_cl_lp);
    patch_rel32_here(&mut c, ts_cl_done);
    // Free exported closure transfer slab if present
    mov_rm(&mut c, RAX, RBX, 0);
    c.extend_from_slice(&[0xA8, 0x01]); // test al, 1
    let ts_cl_no_clo = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0x83, 0xE0, 0xFE]); // and rax, -2
    mov_rr(&mut c, RCX, RAX);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    patch_rel32_here(&mut c, ts_cl_no_clo);
    mov_rr(&mut c, RCX, RBX);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    let ts_fail_zero = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_fail1);
    mov_rr(&mut c, RAX, R13);
    c.extend_from_slice(&[0xA8, 0x01]);
    let ts_fail1_no_clo = emit_jcc_rel32(&mut c, 0x84);
    c.extend_from_slice(&[0x48, 0x83, 0xE0, 0xFE]);
    mov_rr(&mut c, RCX, RAX);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    patch_rel32_here(&mut c, ts_fail1_no_clo);
    patch_rel32_here(&mut c, ts_fail_zero);
    xor_rr(&mut c, RAX, RAX); // 0 -> OS resource failure fallback
    let ts_done0 = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_fail_exp);
    mov_ri64(&mut c, RAX, -1); // -1 -> non-sendable closure capture (SendabilityError)
    let ts_done = emit_jmp_rel32(&mut c);
    patch_rel32_here(&mut c, ts_ok);
    mov_mr(&mut c, RBX, 24, RAX); // ctx.handle = HANDLE
    // Link ctx into per-isolate BSS_ACTIVE_CTXS so spawner GC pins ctx.closure while running!
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ACTIVE_CTXS));
    mov_mr(&mut c, RBX, 48, R10); // ctx.next_active = head
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ACTIVE_CTXS), RBX);
    mov_rr(&mut c, RAX, RBX); // return ctx ptr
    patch_rel32_here(&mut c, ts_done0);
    patch_rel32_here(&mut c, ts_done);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadJoin(ctx: I64) -> Any
    //   ctx > 0: blocking join (INFINITE);
    //   ctx < 0: non-blocking/timed poll (`-ctx` with bit 0 = 0 -> 0ms, bit 0 = 1 -> 1ms),
    //            returning boxed Bool(false) while still running, or importing result once done!
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadJoin as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0); // ctx or -(ctx | wait_bit)
    mov_ri64(&mut c, RDX, 0xFFFF_FFFF); // INFINITE
    test_rr(&mut c, RBX, RBX);
    let tj_blocking = emit_jcc_rel32(&mut c, 0x89); // jns -> blocking
    c.extend_from_slice(&[0x48, 0xF7, 0xDB]); // neg rbx
    mov_rr(&mut c, RDX, RBX);
    and_ri32(&mut c, RDX, 1); // 0ms or 1ms timeout
    and_ri32(&mut c, RBX, -2); // clear wait_bit -> page-aligned ctx ptr
    mov_rm(&mut c, RCX, RBX, 24); // HANDLE
    emit_iat_call(&mut c, &mut patches, WinImport::WaitForSingleObject);
    test_rr(&mut c, RAX, RAX); // WAIT_OBJECT_0 == 0
    let tj_poll_done = emit_jcc_rel32(&mut c, 0x84);
    // Still running: return GC-safe boxed Bool(false)
    mov_ri64(&mut c, RCX, 24);
    call_local(&mut c, bump_alloc_off);
    mov_ri64(&mut c, RCX, ANY_BOX_HEADER as i64);
    mov_mr(&mut c, RAX, 0, RCX);
    mov_ri64(&mut c, RCX, 2); // Bool tag
    mov_mr(&mut c, RAX, 8, RCX);
    xor_rr(&mut c, RCX, RCX);
    mov_mr(&mut c, RAX, 16, RCX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, tj_blocking);
    mov_rm(&mut c, RCX, RBX, 24); // HANDLE
    emit_iat_call(&mut c, &mut patches, WinImport::WaitForSingleObject);
    patch_rel32_here(&mut c, tj_poll_done);
    mov_rm(&mut c, RCX, RBX, 24);
    emit_iat_call(&mut c, &mut patches, WinImport::CloseHandle);
    // Unlink ctx from per-isolate BSS_ACTIVE_CTXS before freeing ctx!
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ACTIVE_CTXS));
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
    mov_rr(&mut c, RCX, RBX);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    cmp_ri32(&mut c, R13, -1);
    let tj_send_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, nonsend_iso_err_str);
    patch_rel32_here(&mut c, tj_send_ok);
    mov_rr(&mut c, RCX, R13);
    call_local(&mut c, rt_isolate_import_off);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeIsWorkerThread() -> Bool (single TLS load of BSS_ISO_IS_WORKER!)
    cmp_ri32(&mut c, R12, Intrinsic::NativeIsWorkerThread as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_ISO_IS_WORKER));
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeIsolateExport(val: Any) -> I64
    cmp_ri32(&mut c, R12, Intrinsic::NativeIsolateExport as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    call_local(&mut c, rt_isolate_export_off);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeIsolateImport(handle: I64) -> Any
    cmp_ri32(&mut c, R12, Intrinsic::NativeIsolateImport as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 0);
    call_local(&mut c, rt_isolate_import_off);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeLockAcquire() -> Unit (Win32 SRWLOCK AcquireSRWLockExclusive)
    cmp_ri32(&mut c, R12, Intrinsic::NativeLockAcquire as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    emit_iat_call(&mut c, &mut patches, WinImport::AcquireSRWLockExclusive);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadCancel(ctx: I64) -> Unit
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadCancel as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RBX, R14, 0);
    test_rr(&mut c, RBX, RBX);
    let tc_done = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    emit_iat_call(&mut c, &mut patches, WinImport::AcquireSRWLockExclusive);
    mov_ri64(&mut c, RCX, 1);
    mov_mr(&mut c, RBX, 40, RCX); // ctx.cancel_flag = 1 (under SRWLOCK -> zero lost wakeups!)
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    emit_iat_call(&mut c, &mut patches, WinImport::ReleaseSRWLockExclusive);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_CV));
    emit_iat_call(&mut c, &mut patches, WinImport::WakeAllConditionVariable);
    patch_rel32_here(&mut c, tc_done);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeThreadIsCancelled() -> Bool
    cmp_ri32(&mut c, R12, Intrinsic::NativeThreadIsCancelled as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_ISO_CTX));
    test_rr(&mut c, RAX, RAX);
    let tic_done = emit_jcc_rel32(&mut c, 0x84);
    mov_rm(&mut c, RAX, RAX, 40); // ctx.cancel_flag
    patch_rel32_here(&mut c, tic_done);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeLockRelease() -> Unit (Win32 SRWLOCK ReleaseSRWLockExclusive)
    cmp_ri32(&mut c, R12, Intrinsic::NativeLockRelease as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    emit_iat_call(&mut c, &mut patches, WinImport::ReleaseSRWLockExclusive);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeChanUnlockWait() -> Unit (caller holds SRWLOCK; atomically unlocks+waits via CV, returns unlocked!)
    cmp_ri32(&mut c, R12, Intrinsic::NativeChanUnlockWait as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_CV));
    emit_rip_lea(&mut c, &mut patches, RDX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    mov_ri64(&mut c, R8, 0xFFFF_FFFF); // INFINITE
    xor_rr(&mut c, R9, R9); // flags = 0 (exclusive SRWLOCK)
    emit_iat_call(&mut c, &mut patches, WinImport::SleepConditionVariableSRW);
    // SleepConditionVariableSRW re-acquires SRWLOCK before returning; release it so caller re-acquires cleanly.
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_LOCK));
    emit_iat_call(&mut c, &mut patches, WinImport::ReleaseSRWLockExclusive);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeChanNotify() -> Unit (Win32 WakeAllConditionVariable)
    cmp_ri32(&mut c, R12, Intrinsic::NativeChanNotify as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    emit_rip_lea(&mut c, &mut patches, RCX, WinPatchTarget::Bss(BSS_CHAN_CV));
    emit_iat_call(&mut c, &mut patches, WinImport::WakeAllConditionVariable);
    xor_rr(&mut c, RAX, RAX);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeRawAlloc(n_bytes: I64) -> I64 (zero-initialized OS VirtualAlloc block, off-GC-heap)
    cmp_ri32(&mut c, R12, Intrinsic::NativeRawAlloc as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RDX, R14, 0);
    mov_ri64(&mut c, RAX, 256 * 1024 * 1024);
    cmp_rr(&mut c, RDX, RAX);
    let ra_ov = emit_jcc_rel32(&mut c, 0x87); // ja (unsigned > 256 MiB)
    patch_rel32(&mut c, ra_ov, allocation_failed);
    test_rr(&mut c, RDX, RDX);
    let ra_nz = emit_jcc_rel32(&mut c, 0x85);
    mov_ri64(&mut c, RDX, 4096);
    patch_rel32_here(&mut c, ra_nz);
    xor_rr(&mut c, RCX, RCX);
    mov_ri64(&mut c, R8, 0x3000);
    mov_ri64(&mut c, R9, 0x04);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let ra_ok = emit_jcc_rel32(&mut c, 0x85);
    let ra_fail = emit_jmp_rel32(&mut c);
    patch_rel32(&mut c, ra_fail, allocation_failed);
    patch_rel32_here(&mut c, ra_ok);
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
    mov_rm(&mut c, R10, R14, 0); // fljx_buf
    mov_rm(&mut c, RAX, R10, 8); // buf_len
    cmp_ri32(&mut c, RAX, 24);
    let jc_len_ok = emit_jcc_rel32(&mut c, 0x83); // jae
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_len_ok);
    lea_rm(&mut c, R13, R10, 16); // src = fljx bytes
    c.extend_from_slice(&[0x41, 0x8B, 0x45, 0x00]); // mov eax, [r13+0]
    cmp_ri32(&mut c, RAX, crate::eval_image::FLJX_MAGIC as i32);
    let jc_magic_ok = emit_jcc_rel32(&mut c, 0x84);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_magic_ok);
    // Read entry_off (rdx), code_len (rbx), rodata_len (r8), stub_count (r9), global_count ([r13+20])
    mov_rm(&mut c, R11, R10, 8); // r11 = buf_len
    c.extend_from_slice(&[0x41, 0x8B, 0x55, 0x04]); // mov edx, [r13+4] (entry_off)
    c.extend_from_slice(&[0x41, 0x8B, 0x5D, 0x08]); // mov ebx, [r13+8] (code_len)
    c.extend_from_slice(&[0x45, 0x8B, 0x45, 0x0C]); // mov r8d, [r13+12] (rodata_len)
    c.extend_from_slice(&[0x45, 0x8B, 0x4D, 0x10]); // mov r9d, [r13+16] (stub_count)
    // Verify entry_off < code_len
    cmp_rr(&mut c, RDX, RBX);
    let jc_entry_ok = emit_jcc_rel32(&mut c, 0x82); // jb
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_entry_ok);
    // Verify global_count <= 1_048_576
    c.extend_from_slice(&[0x41, 0x8B, 0x45, 0x14]); // mov eax, [r13+20] (global_count)
    cmp_ri32(&mut c, RAX, 1_048_576);
    let jc_gcnt_ok = emit_jcc_rel32(&mut c, 0x86); // jbe
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_gcnt_ok);
    // Verify 24 + code_len + rodata_len + stub_count * 4 <= buf_len
    mov_rr(&mut c, RAX, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE0, 2]); // stub_count * 4
    add_rr(&mut c, RAX, RBX);
    add_rr(&mut c, RAX, R8);
    add_ri32(&mut c, RAX, 24);
    cmp_rr(&mut c, RAX, R11);
    let jc_total_ok = emit_jcc_rel32(&mut c, 0x86); // jbe
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_total_ok);
    // os_size = align4096(32 + code_len + stub_count*16 + rodata_len) in r15
    mov_rr(&mut c, R15, R9);
    c.extend_from_slice(&[0x49, 0xC1, 0xE7, 4]); // stub_count * 16
    add_rr(&mut c, R15, RBX);
    add_rr(&mut c, R15, R8);
    add_ri32(&mut c, R15, 32 + 4095);
    c.extend_from_slice(&[0x49, 0x81, 0xE7, 0x00, 0xF0, 0xFF, 0xFF]); // and r15, -4096
    xor_rr(&mut c, RCX, RCX);
    mov_rr(&mut c, RDX, R15);
    mov_ri64(&mut c, R8, 0x3000); // MEM_COMMIT | MEM_RESERVE
    mov_ri64(&mut c, R9, 0x04); // PAGE_READWRITE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let jc_alloc_ok = emit_jcc_rel32(&mut c, 0x85);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_alloc_ok);
    mov_rr(&mut c, R14, RAX); // jit_page
    emit_rip_load(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_ISO_JIT_LIST));
    mov_mr(&mut c, R14, 0, R10); // [page+0] = next
    mov_mr(&mut c, R14, 8, R15); // [page+8] = os_size
    xor_rr(&mut c, RAX, RAX);
    mov_mr(&mut c, R14, 16, RAX); // [page+16] = globals_node (0 if global_count == 0)
    emit_rip_load(&mut c, &mut patches, RAX, WinPatchTarget::Bss(BSS_RT_TABLE));
    mov_mr(&mut c, R14, cpu::FLJX_CPU_OFFSET, RAX);
    // Allocate dedicated per-image RW GC-traced globals_node if global_count > 0
    c.extend_from_slice(&[0x41, 0x8B, 0x75, 0x14]); // mov esi, [r13+20] (global_count)
    test_rr(&mut c, RSI, RSI);
    let jc_no_globals = emit_jcc_rel32(&mut c, 0x84);
    mov_rr(&mut c, RDX, RSI);
    c.extend_from_slice(&[0x48, 0xC1, 0xE2, 3]); // global_count * 8
    add_ri32(&mut c, RDX, 24 + 4095);
    c.extend_from_slice(&[0x48, 0x81, 0xE2, 0x00, 0xF0, 0xFF, 0xFF]); // and rdx, -4096
    mov_rr(&mut c, RDI, RDX); // save os_size
    xor_rr(&mut c, RCX, RCX);
    mov_ri64(&mut c, R8, 0x3000);
    mov_ri64(&mut c, R9, 0x04); // PAGE_READWRITE
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualAlloc);
    test_rr(&mut c, RAX, RAX);
    let jc_galloc_ok = emit_jcc_rel32(&mut c, 0x85);
    mov_rr(&mut c, RCX, R14);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_galloc_ok);
    mov_mr(&mut c, RAX, 8, RDI); // [node+8] = os_size
    mov_mr(&mut c, RAX, 16, RSI); // [node+16] = global_count
    mov_mr(&mut c, R14, 16, RAX); // [page+16] = globals_node
    patch_rel32_here(&mut c, jc_no_globals);
    // Copy code: src+24 -> page+32 (code_len bytes)
    lea_rm(&mut c, RDI, R14, 32);
    lea_rm(&mut c, RSI, R13, 24);
    mov_rr(&mut c, RCX, RBX);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
    // Copy rodata: src+24+code_len -> page+32+code_len+stub_count*16 (rodata_len bytes)
    c.extend_from_slice(&[0x45, 0x8B, 0x45, 0x0C]); // mov r8d, [r13+12] (rodata_len)
    c.extend_from_slice(&[0x45, 0x8B, 0x4D, 0x10]); // mov r9d, [r13+16] (stub_count)
    mov_rr(&mut c, RDI, R9);
    c.extend_from_slice(&[0x48, 0xC1, 0xE7, 4]); // stub_count * 16
    add_rr(&mut c, RDI, RBX);
    lea_rm(&mut c, RDI, RDI, 32);
    add_rr(&mut c, RDI, R14); // dst_rodata
    lea_rm(&mut c, RSI, R13, 24);
    add_rr(&mut c, RSI, RBX); // src_rodata
    mov_rr(&mut c, RCX, R8);
    c.extend_from_slice(&[0xF3, 0xA4]); // rep movsb
    // Patch stub_count 16-byte stubs at page+32+code_len from BSS_RT_TABLE[hid]
    // rsi is already at src + 24 + code_len + rodata_len = stub_ids[]!
    lea_rm(&mut c, RDI, R14, 32);
    add_rr(&mut c, RDI, RBX); // dst_stubs
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_RT_TABLE));
    xor_rr(&mut c, RCX, RCX); // k = 0
    let jc_stub_lp = c.len();
    cmp_rr(&mut c, RCX, R9);
    let jc_stub_done = emit_jcc_rel32(&mut c, 0x83);
    c.extend_from_slice(&[0x8B, 0x04, 0x8E]); // mov eax, [rsi + rcx*4] (hid)
    cmp_ri32(&mut c, RAX, 1);
    let jc_hid_zero = emit_jcc_rel32(&mut c, 0x82); // jb (hid == 0 invalid!)
    cmp_ri32(&mut c, RAX, 35);
    let jc_hid_ok = emit_jcc_rel32(&mut c, 0x86); // jbe (1..=35 valid)
    patch_rel32_here(&mut c, jc_hid_zero);
    mov_rm(&mut c, RCX, R14, 16);
    test_rr(&mut c, RCX, RCX);
    let jc_hid_nog = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    patch_rel32_here(&mut c, jc_hid_nog);
    mov_rr(&mut c, RCX, R14);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_hid_ok);
    c.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC2]); // mov rax, [r10 + rax*8] (helper addr)
    // Emit 16B stub: 48 B8 <imm64> FF E0 90 90 90 90
    c.extend_from_slice(&[0x66, 0xC7, 0x07, 0x48, 0xB8]); // mov word [rdi], 0xB848
    mov_mr(&mut c, RDI, 2, RAX);
    c.extend_from_slice(&[0xC7, 0x47, 10, 0xFF, 0xE0, 0x90, 0x90]); // mov dword [rdi+10], ...
    c.extend_from_slice(&[0x66, 0xC7, 0x47, 14, 0x90, 0x90]); // mov word [rdi+14], 0x9090
    add_ri32(&mut c, RDI, 16);
    add_ri32(&mut c, RCX, 1);
    jmp_local(&mut c, jc_stub_lp);
    patch_rel32_here(&mut c, jc_stub_done);
    // Flip page strictly RW -> RX (W^X!)
    mov_rr(&mut c, RCX, R14);
    mov_rr(&mut c, RDX, R15);
    mov_ri64(&mut c, R8, 0x20); // PAGE_EXECUTE_READ
    emit_rip_lea(&mut c, &mut patches, R9, WinPatchTarget::Bss(BSS_IO_TMP));
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualProtect);
    test_rr(&mut c, RAX, RAX);
    let jc_prot_ok = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, RCX, R14, 16);
    test_rr(&mut c, RCX, RCX);
    let jc_prot_nog = emit_jcc_rel32(&mut c, 0x84);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    patch_rel32_here(&mut c, jc_prot_nog);
    mov_rr(&mut c, RCX, R14);
    xor_rr(&mut c, RDX, RDX);
    mov_ri64(&mut c, R8, 0x8000);
    emit_iat_call(&mut c, &mut patches, WinImport::VirtualFree);
    emit_raise_static(&mut c, net_io_err_str);
    patch_rel32_here(&mut c, jc_prot_ok);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_ISO_JIT_LIST), R14);
    // Link globals_node onto per-isolate BSS_FLJX_GLOBALS_LIST if present
    mov_rm(&mut c, R10, R14, 16);
    test_rr(&mut c, R10, R10);
    let jc_skip_glink = emit_jcc_rel32(&mut c, 0x84);
    emit_rip_load(&mut c, &mut patches, R11, WinPatchTarget::Bss(BSS_FLJX_GLOBALS_LIST));
    mov_mr(&mut c, R10, 0, R11);
    emit_rip_store(&mut c, &mut patches, WinPatchTarget::Bss(BSS_FLJX_GLOBALS_LIST), R10);
    patch_rel32_here(&mut c, jc_skip_glink);
    // Return page + 32 + entry_off
    c.extend_from_slice(&[0x41, 0x8B, 0x45, 0x04]); // mov eax, [r13+4] (entry_off)
    lea_rm(&mut c, RAX, RAX, 32);
    add_rr(&mut c, RAX, R14);
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Case: NativeJitCall(fn_ptr: I64, arg0, arg1) -> Any
    // Direct call into code compiled by the full optimizing Rust compiler (carries its own GcShadowFrame).
    cmp_ri32(&mut c, R12, Intrinsic::NativeJitCall as i32);
    let skip = emit_jcc_rel32(&mut c, 0x85);
    mov_rm(&mut c, R10, R14, 0); // fn_ptr
    mov_rm(&mut c, RCX, R14, 8); // arg0 (Win64 ABI)
    mov_rm(&mut c, RDX, R14, 16); // arg1 (Win64 ABI)
    c.extend_from_slice(&[0x41, 0xFF, 0xD2]); // call r10
    emit_ret_jmp(&mut c, &mut done_jumps);
    patch_rel32_here(&mut c, skip);

    // Unimplemented intrinsic -> trap
    c.extend_from_slice(&[0x0F, 0x0B]);

    let done_off = c.len();
    for jp in done_jumps {
        patch_rel32(&mut c, jp, done_off);
    }
    c.extend_from_slice(&[
        0x48, 0x83, 0xC4, 56, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B,
        0x5D, 0xC3,
    ]);

    align16(&mut c);
    let rt_unsupported = c.len();
    c.extend_from_slice(&[0x0F, 0x0B]);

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

    // Emit PIC helper `rt_init_table()` populating global BSS_RT_TABLE[1..=34].
    align16(&mut c);
    let rt_init_table_off = c.len();
    patch_rel32(&mut c, init_rt_table_call, rt_init_table_off);
    c.push(0x53);
    cpu::emit_cpu_probe(&mut c);
    emit_rip_lea(&mut c, &mut patches, R10, WinPatchTarget::Bss(BSS_RT_TABLE));
    mov_mr(&mut c, R10, i32::from(cpu::CPU_SLOT) * 8, R11);
    for id in 1u8..=34 {
        if let Some(h) = RuntimeHelper::from_id(id) {
            emit_lea_text_local(&mut c, RAX, h.address(&syms));
            mov_mr(&mut c, R10, i32::from(id) * 8, RAX);
        }
    }
    emit_lea_text_local(&mut c, RAX, rt_clone_bigint);
    mov_mr(&mut c, R10, (crate::eval_image::FLJX_HELPER_CLONE_BIGINT as i32) * 8, RAX);
    c.extend_from_slice(&[0x5b, 0xc3]);

    // Build per-helper Win64 SEH unwind descriptors covering the embedded runtime `[0..c.len())`.
    // Each entry's end_offset extends up to the next distinct runtime entry so every PC inside
    // the runtime resolves to a valid RUNTIME_FUNCTION + UNWIND_INFO in `.pdata`.
    let mut rt_entries: Vec<(usize, u8, bool, u32, Vec<(u8, u8)>)> = vec![
        (0, 4, false, 40, Vec::new()), // _start
        (bump_alloc_off, 0, false, 0, Vec::new()),
        (gc_collect_off, 0, false, 0, Vec::new()),
        (rt_shadow_push, 0, false, 0, Vec::new()),
        (rt_shadow_pop, 0, false, 0, Vec::new()),
        (rt_alloc_record, 0, false, 0, Vec::new()),
        (rt_alloc_sum, 0, false, 0, Vec::new()),
        (rt_alloc_closure, 0, false, 0, Vec::new()),
        (rt_patch_closure, 0, false, 0, Vec::new()),
        (rt_alloc_string, 0, false, 0, Vec::new()),
        (rt_clone_bigint, 0, false, 0, Vec::new()),
        (rt_write_barrier, 0, false, 0, Vec::new()),
        (rt_load_global, 0, false, 0, Vec::new()),
        (rt_store_global, 0, false, 0, Vec::new()),
        (rt_const_string, 0, false, 0, Vec::new()),
        (rt_const_bigint, 0, false, 0, Vec::new()),
        (rt_box, 0, false, 0, Vec::new()),
        (rt_try_cast, 0, false, 0, Vec::new()),
        (rt_push_extent, 0, false, 0, Vec::new()),
        (rt_pop_extent, 0, false, 0, Vec::new()),
        (rt_enter_scratch, 0, false, 0, Vec::new()),
        (rt_exit_scratch, 0, false, 0, Vec::new()),
        (rt_raise, 0, false, 0, Vec::new()),
        (rt_raise_trap, 0, false, 0, Vec::new()),
        (rt_try_push, 0, false, 0, Vec::new()),
        (rt_try_pop, 0, false, 0, Vec::new()),
        (rt_delim_push, 0, false, 0, Vec::new()),
        (rt_delim_pop, 0, false, 0, Vec::new()),
        (rt_callcc_capture, 0, false, 0, Vec::new()),
        (rt_cont_prepare_invoke, 0, false, 0, Vec::new()),
        (rt_set_top_error, 0, false, 0, Vec::new()),
        (resolve_addr_win_off, 14, false, 416, vec![(1, RBX), (3, R12), (5, R13), (7, R14), (9, R15)]),
        (ensure_wsa_off, 0, false, 0, Vec::new()),
        (rm_dir_win_off, 18, false, 1024, vec![(1, RBX), (2, RDI), (3, RSI), (5, R12), (7, R13), (9, R14), (11, R15)]),
        (rt_intrinsic, 25, true, 48, vec![(2, RBX), (3, RDI), (4, RSI), (6, R12), (8, R13), (10, R14), (12, R15)]),
        (rt_unsupported, 0, false, 0, Vec::new()),
        (rt_init_table_off, 1, false, 0, vec![(1, RBX)]),
    ];
    rt_entries.sort_by_key(|e| e.0);
    rt_entries.dedup_by_key(|e| e.0);
    let rt_total_len = c.len();
    let mut unwind_info = Vec::with_capacity(rt_entries.len());
    for i in 0..rt_entries.len() {
        let (start_offset, prolog_size, has_frame_pointer, frame_size, ref saved_regs) = rt_entries[i];
        let end_offset = rt_entries.get(i + 1).map_or(rt_total_len, |next| next.0);
        if end_offset > start_offset {
            let is_intrinsic_fp = start_offset == rt_intrinsic && has_frame_pointer;
            unwind_info.push(PeUnwindInfo {
                start_offset,
                end_offset,
                prolog_size: prolog_size.min((end_offset - start_offset).min(255) as u8),
                has_frame_pointer,
                fp_set_offset: if is_intrinsic_fp { 21 } else if has_frame_pointer { 4 } else { 0 },
                fp_offset: if is_intrinsic_fp { 4 } else { 0 },
                pre_fp_alloc: if is_intrinsic_fp { 8 } else { 0 },
                pre_fp_alloc_offset: if is_intrinsic_fp { 16 } else { 0 },
                frame_size,
                saved_regs: saved_regs.clone(),
            });
        }
    }

    (
        c,
        WindowsRuntime {
            syms,
            unsupported_helper: rt_unsupported,
            unwind_info,
            init_call_patch,
            main_call_patch,
            patches,
        },
    )
}

fn emit_static_string(c: &mut Vec<u8>, s: &str) -> usize {
    c.resize(c.len().next_multiple_of(8), 0);
    let off = c.len();
    append_string_object(c, s);
    off
}

fn emit_win_raise_trap(
    c: &mut Vec<u8>,
    patches: &mut Vec<(usize, WinPatchTarget)>,
    bump_alloc_off: usize,
    box_static_str_raise_off: usize,
    rt_box_off: usize,
    raise_diagnostic_off: usize,
) -> usize {
    let zero_str = emit_static_string(c, "ArithmeticError: division by zero");
    let overflow_str =
        emit_static_string(c, "ArithmeticError: signed integer division overflow (MIN / -1)");
    let invalid_char_str = emit_static_string(c, "ArithmeticError: invalid Unicode scalar");
    let null_ref_str = emit_static_string(
        c,
        "NullReferenceError: attempted to read uninitialized reference buffer element",
    );
    let fallback_str = emit_static_string(c, "RuntimeError: native trap");
    let [shift_prefix, shift_suffix, bounds_prefix, bounds_infix] = [
        "ArithmeticError: shift count ",
        " out of range",
        "BoundsError: index ",
        " out of bounds for length ",
    ]
    .map(|text| {
        let off = c.len();
        c.extend_from_slice(text.as_bytes());
        (off, text.len() as i32)
    });

    // Helper: prepend static text at `off` (length `len`) before R8. Clobbers rdi, rsi, rcx.
    let prepend = |buf: &mut Vec<u8>, (off, len): (usize, i32)| {
        add_ri32(buf, R8, -len);
        mov_rr(buf, RDI, R8);
        emit_lea_text_local(buf, RSI, off);
        mov_ri64(buf, RCX, i64::from(len));
        buf.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    };

    c.resize(c.len().next_multiple_of(16), 0x90);
    let entry = c.len();
    for (trap, str_off) in [
        (NativeTrapCode::DivByZero, zero_str),
        (NativeTrapCode::SignedOverflow, overflow_str),
        (NativeTrapCode::InvalidUnicodeScalar, invalid_char_str),
        (NativeTrapCode::NullReference, null_ref_str),
    ] {
        cmp_ri32(c, RCX, trap as i32);
        let next = emit_jcc_rel32(c, 0x85);
        emit_lea_text_local(c, RCX, str_off);
        jmp_local(c, box_static_str_raise_off);
        patch_rel32_here(c, next);
    }

    // Format ShiftOutOfRange / BoundsOutOfRange into BSS_DECIMAL_END backward.
    // Win64 args: rcx = trap, rdx = detail, r8 = limit.
    // Push rbx, rdi, rsi, r12, r13 (5 pushes -> RSP%16==0); sub rsp, 32
    c.extend_from_slice(&[0x53, 0x57, 0x56, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 32]);
    mov_rr(c, R12, RCX); // trap
    mov_rr(c, R13, RDX); // detail
    mov_rr(c, RBX, R8); // limit
    emit_rip_lea(c, patches, R8, WinPatchTarget::Bss(BSS_DECIMAL_END));
    cmp_ri32(c, R12, NativeTrapCode::ShiftOutOfRange as i32);
    let not_shift = emit_jcc_rel32(c, 0x85);
    prepend(c, shift_suffix);
    mov_rr(c, RAX, R13);
    emit_unsigned_decimal(c);
    prepend(c, shift_prefix);
    let formatted = emit_jmp_rel32(c);
    patch_rel32_here(c, not_shift);
    cmp_ri32(c, R12, NativeTrapCode::BoundsOutOfRange as i32);
    let not_bounds = emit_jcc_rel32(c, 0x85);
    mov_rr(c, RAX, RBX);
    emit_unsigned_decimal(c);
    prepend(c, bounds_infix);
    mov_rr(c, RAX, R13);
    emit_unsigned_decimal(c);
    prepend(c, bounds_prefix);
    patch_rel32_here(c, formatted);
    // Allocate String of length (BSS_DECIMAL_END - r8)
    emit_rip_lea(c, patches, R12, WinPatchTarget::Bss(BSS_DECIMAL_END));
    sub_rr(c, R12, R8); // len
    mov_rr(c, R13, R8); // start ptr
    lea_rm(c, RCX, R12, 24);
    call_local(c, bump_alloc_off);
    mov_rr(c, RBX, RAX);
    mov_ri64(c, RCX, STRING_HEADER as i64);
    mov_mr(c, RBX, 0, RCX);
    mov_mr(c, RBX, 8, R12);
    lea_rm(c, RDI, RBX, 16);
    mov_rr(c, RSI, R13);
    mov_rr(c, RCX, R12);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    c.extend_from_slice(&[0xC6, 0x07, 0x00]);
    mov_ri64(c, RCX, flisp_ir::native_type_tag(&Type::String) as i64);
    mov_rr(c, RDX, RBX);
    call_local(c, rt_box_off);
    mov_rr(c, RCX, RAX);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 32, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B]);
    jmp_local(c, raise_diagnostic_off);

    patch_rel32_here(c, not_bounds);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 32, 0x41, 0x5D, 0x41, 0x5C, 0x5E, 0x5F, 0x5B]);
    emit_lea_text_local(c, RCX, fallback_str);
    jmp_local(c, box_static_str_raise_off);
    entry
}

/// Decrement `RSP` by `bytes` while touching every 4 KiB stack page so Win64's single
/// `PAGE_GUARD` page commits lazily without jumping into uncommitted stack memory.
fn emit_win64_sub_rsp_probed(c: &mut Vec<u8>, bytes: i32) {
    debug_assert!(bytes > 0 && bytes % 16 == 0);
    let mut rem = bytes;
    while rem >= 4096 {
        add_ri32(c, RSP, -4096);
        c.extend_from_slice(&[0x48, 0x85, 0x04, 0x24]); // test [rsp], rax
        rem -= 4096;
    }
    if rem > 0 {
        add_ri32(c, RSP, -rem);
        c.extend_from_slice(&[0x48, 0x85, 0x04, 0x24]); // test [rsp], rax
    }
}
