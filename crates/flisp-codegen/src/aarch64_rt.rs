//! Embedded standalone AArch64 Linux syscall runtime (AAPCS64, zero libc!)
//! and AArch64 control-transfer trampolines.

use crate::elf::BSS_VADDR;
use crate::linux_rt::{LINUX_TEXT_VADDR, append_string_object};
use crate::runtime_abi::{ModuleConstPool, NativeTrapCode, RuntimeHelper, RuntimeSymbols};
use crate::trampolines::TrampolineOffsets;
use flisp_ir::{IntWidth, Intrinsic, Type};

// Offsets within the 256 KiB runtime BSS segment at BSS_VADDR (0x003C_0000).
const BSS_ARGC: u64 = BSS_VADDR;
const BSS_ARGV: u64 = BSS_VADDR + 8;
const BSS_HEAP_CUR: u64 = BSS_VADDR + 16;
const BSS_HEAP_END: u64 = BSS_VADDR + 24;
const BSS_SHADOW_TOP: u64 = BSS_VADDR + 32;
const BSS_SCRATCH_CUR: u64 = BSS_VADDR + 40;
const BSS_SCRATCH_SP: u64 = BSS_VADDR + 48;
const BSS_HANDLER_SP: u64 = BSS_VADDR + 56;
const BSS_DELIM_SP: u64 = BSS_VADDR + 64;
const BSS_DELIM_NEXT: u64 = BSS_VADDR + 72;
const BSS_CONT_COUNT: u64 = BSS_VADDR + 80;
const BSS_EXTENT_SP: u64 = BSS_VADDR + 88;
const BSS_RODATA_STRS: u64 = BSS_VADDR + 96;
const BSS_TOP_ERR: u64 = BSS_VADDR + 104;
const BSS_SCRATCH_END: u64 = BSS_VADDR + 112;
const BSS_ENVP: u64 = BSS_VADDR + 120;
const BSS_HEAP_BASE: u64 = BSS_VADDR + 128;
const BSS_HEAP_ALLOCATED: u64 = BSS_VADDR + 136;
// AArch64 RestorePlan: 32B header (dst_sp, src_ptr, copy_len, ret_val)
//   + 22*8B SavedRegs (x19..x28, x29, x30, sp, pc, d8..d15) = 208B
const BSS_RESTORE_PLAN: u64 = BSS_VADDR + 160; // +160..+384 (224B)
const BSS_RUNTIME_SCRATCH: u64 = BSS_VADDR + 384; // +384..+512 (128B)
const BSS_DECIMAL_END: u64 = BSS_RUNTIME_SCRATCH + 128;
const BSS_STACK_TOP: u64 = BSS_VADDR + 512;
const BSS_LINE_MARKS: u64 = BSS_VADDR + 520;
const BSS_MARK_STACK: u64 = BSS_VADDR + 528;
const BSS_IMMIX_SCAN_LINE: u64 = BSS_VADDR + 536;
const BSS_GC_EPOCH: u64 = BSS_VADDR + 544;
const BSS_LARGE_LIST: u64 = BSS_VADDR + 552;
const BSS_HEAP_LIVE_BYTES: u64 = BSS_VADDR + 560;
const BSS_REMSET_COUNT: u64 = BSS_VADDR + 568;
const BSS_MINOR_COUNT: u64 = BSS_VADDR + 576;
const BSS_REMSET_OVERFLOW: u64 = BSS_VADDR + 584;
const BSS_IMMIX_LIMIT_LINE: u64 = BSS_VADDR + 592;
const BSS_SCRATCH_MARKS: u64 = BSS_VADDR + 1024; // 256 * 8B = 2 KiB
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
const BSS_ACTIVE_CTXS: u64 = BSS_VADDR + 3256; // +3256: u64 per-isolate active spawned worker ctx list (GC roots)
const BSS_NEXT_EXTENT_ID: u64 = BSS_VADDR + 3264; // +3264: u64 monotonic dynamic-wind extent identity counter (per-isolate)
const BSS_NEXT_HANDLER_ID: u64 = BSS_VADDR + 3272; // +3272: u64 monotonic exception-handler identity counter (per-isolate)
const BSS_FLJX_GLOBALS_LIST: u64 = BSS_VADDR + 3280; // +3280: u64 per-isolate linked list of FLJX RW GC-traced global blocks
const WORKER_CTX_BYTES: u64 = 81920; // 80 KiB worker ctx: header + 8192 globals + 8192 1-byte kind tags
const WORKER_CTX_GLOBALS_OFF: u64 = 64;
const WORKER_CTX_TAGS_OFF: u64 = 65600; // 0 = raw/rodata, 1 = transfer slab, 2 = 0-cap closure code_ptr
const BSS_RT_TABLE: u64 = BSS_VADDR + 3328; // +3328..+3616: 36 qwords global RuntimeHelper table for FLJX eval images
const BSS_HANDLERS: u64 = BSS_VADDR + 4096; // 64 * 160B (stride 256B -> 16 KiB)
const BSS_DELIMS: u64 = BSS_VADDR + 20480; // 64 * 32B = 2 KiB
const BSS_EXTENTS: u64 = BSS_VADDR + 24576; // 64 * 32B = 2 KiB
const BSS_CONTS: u64 = BSS_VADDR + 28672; // 128 * 256B = 32 KiB
const BSS_CONT_SNAPS: u64 = BSS_VADDR + 61440; // 128 * 16B = 2 KiB: [ext_snap_ptr, hdl_snap_ptr] per cont_id
pub(crate) const BSS_GLOBALS: u64 = BSS_VADDR + 65536; // 8192 * 8B = 64 KiB (global)
const BSS_REMSET: u64 = BSS_VADDR + 131072; // 8192 * 8B = 64 KiB Sticky-Immix remembered set (per-isolate)
const ISOLATE_STATE_BYTES: u64 = 196_608; // 192 KiB per-isolate state (0..BSS_REMSET+64KiB)
const REMSET_CAPACITY: u32 = 8192;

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
const IMMIX_NUM_BLOCKS: u64 = 32768; // 1 GiB demand-paged virtual reserve (32 KiB Immix blocks)
const IMMIX_HEAP_BYTES: u64 = IMMIX_NUM_BLOCKS * 32768;
const IMMIX_TOTAL_LINES: u64 = IMMIX_NUM_BLOCKS * 256; // 8,388,608 lines (128 B each)
const IMMIX_INITIAL_LIMIT_LINES: u64 = 1536 * 256; // 48 MiB initial GC trigger horizon
const IMMIX_LARGE_THRESHOLD: u64 = 16384; // > 16 KiB goes to mmap-backed large list
const MARK_STACK_BYTES: u64 = 32 * 1024 * 1024;
const MARK_STACK_CAP: u64 = (MARK_STACK_BYTES / 2) / 8; // lower 16 MiB = DFS worklist
const REF_BUF_STACK_OFFSET: u64 = MARK_STACK_BYTES / 2; // upper 16 MiB = Pass-2 ref_bufs
const SCRATCH_BYTES: u64 = 8 * 1024 * 1024;
const STARTUP_MMAP_BYTES: u64 = IMMIX_HEAP_BYTES
    + IMMIX_TOTAL_LINES
    + IMMIX_NUM_BLOCKS
    + MARK_STACK_BYTES
    + SCRATCH_BYTES
    + ISOLATE_STATE_BYTES;
// Worker isolate private Immix arena (64 MiB virtual reserve, 4 MiB initial GC horizon, demand-paged)
const WORKER_NUM_BLOCKS: u64 = 2048;
const WORKER_HEAP_BYTES: u64 = WORKER_NUM_BLOCKS * 32768; // 64 MiB
const WORKER_TOTAL_LINES: u64 = WORKER_NUM_BLOCKS * 256; // 524,288 lines
const WORKER_INITIAL_LIMIT_LINES: u64 = 128 * 256; // 4 MiB initial GC trigger horizon
const WORKER_MARK_STACK_BYTES: u64 = 4 * 1024 * 1024; // 4 MiB (2 MiB DFS + 2 MiB ref_bufs)
const WORKER_MARK_STACK_CAP: u64 = (WORKER_MARK_STACK_BYTES / 2) / 8;
const WORKER_REF_BUF_OFFSET: u64 = WORKER_MARK_STACK_BYTES / 2;
const WORKER_SCRATCH_BYTES: u64 = 1024 * 1024; // 1 MiB
const WORKER_MMAP_BYTES: u64 = WORKER_HEAP_BYTES
    + WORKER_TOTAL_LINES
    + WORKER_NUM_BLOCKS
    + WORKER_MARK_STACK_BYTES
    + WORKER_SCRATCH_BYTES
    + ISOLATE_STATE_BYTES;
const HANDLER_CAPACITY: u32 = 64;
const DELIM_CAPACITY: u32 = 64;
const EXTENT_CAPACITY: u32 = 64;
const CONT_CAPACITY: u32 = 128;
const SCRATCH_MARK_CAPACITY: u32 = 256;

// Linux AArch64 syscall numbers
const SYS_MKDIRAT: u64 = 34;
const SYS_UNLINKAT: u64 = 35;
const SYS_FCHMODAT: u64 = 53;
const SYS_OPENAT: u64 = 56;
const SYS_CLOSE: u64 = 57;
const SYS_READ: u64 = 63;
const SYS_WRITE: u64 = 64;
const SYS_NEWFSTATAT: u64 = 79;
const SYS_EXIT_GROUP: u64 = 94;
const SYS_NANOSLEEP: u64 = 101;
const SYS_CLOCK_GETTIME: u64 = 113;
const SYS_MUNMAP: u64 = 215;
const SYS_MMAP: u64 = 222;
const SYS_GETRANDOM: u64 = 278;

/// Metadata for patching standalone or linked AArch64 Linux ELF64 executables.
pub(crate) struct Aarch64LinuxRuntime {
    pub syms: RuntimeSymbols,
    pub unsupported_helper: usize,
    init_call_word: usize,
    main_call_word: usize,
    rodata_mov_word: usize,
}

impl Aarch64LinuxRuntime {
    pub(crate) fn patch_startup(
        &self,
        text: &mut [u8],
        init_byte_off: Option<usize>,
        entry_byte_off: usize,
        rodata_vaddr: u64,
    ) -> Result<(), String> {
        let patch_bl = |text: &mut [u8], word_idx: usize, target_byte: usize| -> Result<(), String> {
            let delta = (target_byte / 4) as i64 - word_idx as i64;
            if !(-(1 << 25)..(1 << 25)).contains(&delta) {
                return Err("AArch64 startup branch out of range".into());
            }
            let w = 0x9400_0000u32 | ((delta as u32) & 0x03FF_FFFF);
            text[word_idx * 4..word_idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
            Ok(())
        };
        if let Some(init) = init_byte_off {
            patch_bl(text, self.init_call_word, init)?;
        } else {
            text[self.init_call_word * 4..self.init_call_word * 4 + 4]
                .copy_from_slice(&0xD503_201Fu32.to_le_bytes()); // nop
        }
        patch_bl(text, self.main_call_word, entry_byte_off)?;
        // Patch 4-instruction movz/movk sequence for x0 = rodata_vaddr.
        let mut w = self.rodata_mov_word;
        for shift in [0u32, 16, 32, 48] {
            let chunk = ((rodata_vaddr >> shift) & 0xFFFF) as u32;
            let op = if shift == 0 { 0xD280_0000 } else { 0xF280_0000 | ((shift / 16) << 21) };
            let inst = op | (chunk << 5); // rd = x0
            text[w * 4..w * 4 + 4].copy_from_slice(&inst.to_le_bytes());
            w += 1;
        }
        Ok(())
    }

    pub(crate) fn patch_helper(
        &self,
        text: &mut [u8],
        code_base: usize,
        site_byte_off: usize,
        id: u8,
    ) -> Result<(), String> {
        let helper = RuntimeHelper::from_id(id)
            .ok_or_else(|| format!("unknown native runtime helper {id}"))?;
        if matches!(
            helper,
            RuntimeHelper::ConstString | RuntimeHelper::ConstBigInt
        ) || helper.address(&self.syms) == self.unsupported_helper
        {
            return Err(format!("unsupported linked native runtime helper {helper:?}"));
        }
        let target_vaddr = helper.address(&self.syms);
        let target_off = target_vaddr - LINUX_TEXT_VADDR as usize;
        let site_off = code_base + site_byte_off;
        if !site_off.is_multiple_of(4) || !target_off.is_multiple_of(4) {
            return Err("unaligned AArch64 runtime helper call".into());
        }
        let inst = u32::from_le_bytes(text[site_byte_off..site_byte_off + 4].try_into().unwrap());
        if inst != 0x9400_0000 {
            return Err("invalid AArch64 runtime helper call instruction".into());
        }
        let delta = (target_off as i64 - site_off as i64) / 4;
        if !(-(1 << 25)..(1 << 25)).contains(&delta) {
            return Err("AArch64 runtime helper call out of range".into());
        }
        let patched = 0x9400_0000u32 | ((delta as u32) & 0x03FF_FFFF);
        text[site_byte_off..site_byte_off + 4].copy_from_slice(&patched.to_le_bytes());
        Ok(())
    }
}

pub(crate) fn start_aarch64_linux_text() -> (Vec<u8>, Aarch64LinuxRuntime) {
    let (mut code, rt) = emit_aarch64_linux_runtime(LINUX_TEXT_VADDR);
    code.resize(code.len().next_multiple_of(16), 0);
    (code, rt)
}

pub(crate) fn aarch64_linked_global_address(bytes: usize) -> Result<u64, String> {
    if bytes as u64 > 8192 * 8 {
        return Err("linked globals exceed the AArch64 runtime 8192-slot global table".into());
    }
    Ok(BSS_GLOBALS)
}

pub(crate) fn build_aarch64_rodata_const_pool(pool: &ModuleConstPool, rodata_vaddr: u64) -> Vec<u8> {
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

// =============================================================================
// AArch64 Control-Transfer Trampolines (in user module code buffer)
// =============================================================================

/// Emit AArch64 native trampolines (`longjmp_or_restore`, `invoke_cont`, `raise`,
/// `raise_trap`, `with_delimiter`, `call_cc`, `try_enter`) directly into `words`.
pub(crate) fn emit_aarch64_trampolines(
    words: &mut Vec<u32>,
    runtime_fixups: &mut Vec<(usize, RuntimeHelper)>,
    standalone_syms: Option<&RuntimeSymbols>,
    hosted_runtime: bool,
) -> TrampolineOffsets {
    let mut off = TrampolineOffsets::default();
    let mut call_rt = |w: &mut Vec<u32>, helper: RuntimeHelper| {
        if let Some(syms) = standalone_syms {
            // Standalone: load fixed runtime address into x16 and `blr x16`.
            a64_mov_imm64(w, 16, helper.address(syms) as u64);
            a64_blr(w, 16);
        } else {
            // Linked object: emit placeholder `bl 0`, patched by linker.
            runtime_fixups.push((w.len() * 4, helper));
            w.push(0x9400_0000);
        }
    };

    // 1. `longjmp_or_restore`: expects `x11 = *const RestorePlan`
    //    RestorePlan layout:
    //      +0:  dst_sp
    //      +8:  src_ptr
    //      +16: copy_len
    //      +24: return_val
    //      +32..+112: x19..x28 (10 regs)
    //      +112: x29 (fp), +120: x30 (lr), +128: sp, +136: pc
    off.longjmp_or_restore = words.len() * 4;
    emit_aarch64_restore(words);

    // 1b. `exec_restore(x0 = plan)`
    off.exec_restore = words.len() * 4;
    a64_mov(words, 11, 0);
    a64_b_to(words, off.longjmp_or_restore / 4);

    // 2. `invoke_cont(x0 = cont_ptr, x1 = val) -> !`
    off.invoke_cont = words.len() * 4;
    a64_stp_pre(words, 29, 30);
    a64_mov_from_sp(words, 29);
    call_rt(words, RuntimeHelper::ContPrepareInvoke);
    a64_mov(words, 11, 0);
    a64_b_to(words, off.longjmp_or_restore / 4);

    // 3. `raise(x0 = boxed_err) -> !`
    off.raise = words.len() * 4;
    a64_stp_pre(words, 29, 30);
    a64_mov_from_sp(words, 29);
    call_rt(words, RuntimeHelper::Raise);
    a64_mov(words, 11, 0);
    a64_b_to(words, off.longjmp_or_restore / 4);

    // 4. `raise_trap(x0 = code, x1 = detail, x2 = context) -> !`
    off.raise_trap = words.len() * 4;
    a64_stp_pre(words, 29, 30);
    a64_mov_from_sp(words, 29);
    call_rt(words, RuntimeHelper::RaiseTrap);
    a64_mov(words, 11, 0);
    a64_b_to(words, off.longjmp_or_restore / 4);

    // 5. `with_delimiter(x0 = body_closure) -> x0`
    off.with_delimiter = words.len() * 4;
    a64_stp_pre(words, 29, 30);
    a64_mov_from_sp(words, 29);
    a64_stp_pre(words, 19, 20);
    a64_mov(words, 19, 0); // x19 = body_closure
    a64_mov_from_sp(words, 0);
    call_rt(words, RuntimeHelper::DelimPush);
    a64_mov(words, 20, 0); // x20 = delim_id
    a64_mov(words, 0, 19);
    a64_ldr(words, 16, 19, 16); // code_ptr
    a64_blr(words, 16);
    a64_mov(words, 19, 0); // save result
    a64_mov(words, 0, 20);
    call_rt(words, RuntimeHelper::DelimPop);
    a64_mov(words, 0, 19);
    a64_ldp_post(words, 19, 20);
    a64_ldp_post(words, 29, 30);
    a64_ret(words);

    // 6. `call_cc(x0 = receiver_closure) -> x0`
    off.call_cc = words.len() * 4;
    a64_mov_from_sp(words, 10); // caller's sp
    a64_mov(words, 11, 30); // caller's lr (resume pc)
    a64_stp_pre(words, 29, 30);
    a64_mov_from_sp(words, 29);
    a64_sub_sp(words, 208); // [sp+0..176]=SavedRegs(22*8 incl d8..d15), [sp+192]=receiver_slot
    a64_str(words, 0, 31, 192); // receiver_slot
    for (i, r) in (19u8..=28).enumerate() {
        a64_str(words, r, 31, (i * 8) as u32);
    }
    a64_ldr(words, 9, 29, 0); // caller's original x29
    a64_str(words, 9, 31, 80); // +80: fp
    a64_str(words, 11, 31, 88); // +88: lr
    a64_str(words, 10, 31, 96); // +96: saved_sp
    a64_str(words, 11, 31, 104); // +104: saved_pc
    for (i, d) in (8u8..=15).enumerate() {
        // str d{d}, [sp, #(112 + i*8)]
        let imm12 = (112u32 + (i as u32) * 8) / 8;
        words.push(0xFD00_0000 | (imm12 << 10) | (31 << 5) | u32::from(d));
    }
    a64_mov_from_sp(words, 0); // saved_regs_ptr
    if !hosted_runtime {
        a64_mov(words, 1, 10); // cur_sp (standalone ABI; hosted ABI preserves caller's alloc_site in x1)
    }
    a64_adr(words, 2, (off.invoke_cont as i64) - (words.len() * 4) as i64); // invoke_cont_addr
    a64_add_imm(words, 3, 31, 192); // recv_slot
    call_rt(words, RuntimeHelper::CallccCapture);
    // If bit 0 is set, CallccCapture returned a tagged *const RestorePlan (e.g. error/OOM).
    words.push(0x3600_0060); // tbz x0, #0, +3 (skip 2 insns)
    a64_sub_imm(words, 11, 0, 1); // clear bit 0 -> x11 = *const RestorePlan
    a64_b_to(words, off.longjmp_or_restore / 4);
    // Reload GC-updated receiver_closure, call receiver(cont_obj)
    a64_mov(words, 1, 0);
    a64_ldr(words, 0, 31, 192);
    a64_ldr(words, 16, 0, 16);
    a64_blr(words, 16);
    a64_add_sp(words, 208);
    a64_ldp_post(words, 29, 30);
    a64_ret(words);

    // 7. `try_enter(x0 = body_closure, x1 = handler_closure, x2 = expected_tag) -> x0`
    off.try_enter = words.len() * 4;
    a64_stp_pre(words, 29, 30);
    a64_mov_from_sp(words, 29);
    a64_stp_pre(words, 19, 20);
    a64_sub_sp(words, 192); // [sp+0..176] = SavedRegs (22*8 incl d8..d15)
    a64_mov(words, 19, 0); // x19 = body_closure
    a64_mov(words, 20, 1); // x20 = handler_closure
    for (i, r) in (19u8..=28).enumerate() {
        a64_str(words, r, 31, (i * 8) as u32);
    }
    a64_str(words, 29, 31, 80);
    a64_str(words, 30, 31, 88);
    a64_mov_from_sp(words, 9);
    a64_str(words, 9, 31, 96); // sp
    for (i, d) in (8u8..=15).enumerate() {
        let imm12 = (112u32 + (i as u32) * 8) / 8;
        words.push(0xFD00_0000 | (imm12 << 10) | (31 << 5) | u32::from(d));
    }
    // rt_try_push(x0=saved_regs, x1=catch_pc, x2=handler_cl, x3=expected_tag)
    a64_mov(words, 3, 2); // expected_tag
    a64_mov(words, 2, 20); // handler_cl
    let catch_adr_word = words.len();
    words.push(0x1000_0001); // adr x1, catch_pad (patched below)
    a64_mov_from_sp(words, 0);
    call_rt(words, RuntimeHelper::TryPush);

    // Call body_closure()
    a64_mov(words, 0, 19);
    a64_ldr(words, 16, 19, 16);
    a64_blr(words, 16);
    a64_mov(words, 19, 0);
    call_rt(words, RuntimeHelper::TryPop);
    a64_mov(words, 0, 19);
    let done_b_word = words.len();
    words.push(0x1400_0000); // b try_done

    // .catch_pad: x0 holds boxed Any or unboxed payload
    let catch_pad_word = words.len();
    patch_adr(words, catch_adr_word, 1, catch_pad_word);
    a64_mov(words, 1, 0);
    a64_mov(words, 0, 20);
    a64_ldr(words, 16, 20, 16);
    a64_blr(words, 16);

    let try_done_word = words.len();
    patch_b(words, done_b_word, try_done_word);
    a64_add_sp(words, 192);
    a64_ldp_post(words, 19, 20);
    a64_ldp_post(words, 29, 30);
    a64_ret(words);

    // 8. `top_level_call(x0 = fn_ptr, x1 = arg0, x2 = arg1) -> x0`
    //    Safely wraps Rust -> native AArch64 Flisp entry so uncaught exceptions/traps return cleanly!
    off.top_level_call = words.len() * 4;
    a64_stp_pre(words, 29, 30);
    a64_mov_from_sp(words, 29);
    a64_stp_pre(words, 19, 20);
    a64_stp_pre(words, 21, 22);
    a64_sub_sp(words, 192); // [sp+0..176] = SavedRegs (22*8 incl d8..d15)
    a64_mov(words, 19, 0); // x19 = fn_ptr
    a64_mov(words, 20, 1); // x20 = arg0
    a64_mov(words, 21, 2); // x21 = arg1
    for (i, r) in (19u8..=28).enumerate() {
        a64_str(words, r, 31, (i * 8) as u32);
    }
    a64_str(words, 29, 31, 80);
    a64_str(words, 30, 31, 88);
    a64_mov_from_sp(words, 9);
    a64_str(words, 9, 31, 96);
    for (i, d) in (8u8..=15).enumerate() {
        let imm12 = (112u32 + (i as u32) * 8) / 8;
        words.push(0xFD00_0000 | (imm12 << 10) | (31 << 5) | u32::from(d));
    }
    // rt_try_push(x0=saved_regs, x1=top_catch_pc, x2=0 (null handler_cl), x3=0 (catch-all))
    a64_mov_imm64(words, 2, 0);
    a64_mov_imm64(words, 3, 0);
    let top_catch_adr = words.len();
    words.push(0x1000_0001); // adr x1, top_catch_pad
    a64_mov_from_sp(words, 0);
    call_rt(words, RuntimeHelper::TryPush);
    // Push root delimiter covering the top-level call
    a64_mov_from_sp(words, 0);
    call_rt(words, RuntimeHelper::DelimPush);
    a64_mov(words, 22, 0); // x22 = root delim_id
    // Call fn_ptr(arg0, arg1)
    a64_mov(words, 0, 20);
    a64_mov(words, 1, 21);
    a64_blr(words, 19);
    a64_mov(words, 19, 0);
    a64_mov(words, 0, 22);
    call_rt(words, RuntimeHelper::DelimPop);
    call_rt(words, RuntimeHelper::TryPop);
    a64_mov(words, 0, 19);
    let top_done_b = words.len();
    words.push(0x1400_0000);
    // .top_catch_pad: uncaught raise reached top-level
    let top_catch_word = words.len();
    patch_adr(words, top_catch_adr, 1, top_catch_word);
    call_rt(words, RuntimeHelper::SetTopError);
    a64_mov_imm64(words, 0, 0);
    let top_done_word = words.len();
    patch_b(words, top_done_b, top_done_word);
    a64_add_sp(words, 192);
    a64_ldp_post(words, 21, 22);
    a64_ldp_post(words, 19, 20);
    a64_ldp_post(words, 29, 30);
    a64_ret(words);

    off
}

/// Shared AArch64 control-transfer consumer: `x11 = *const RestorePlan`.
fn emit_aarch64_restore(w: &mut Vec<u32>) {
    a64_ldr(w, 2, 11, 16); // copy_len
    let skip_cbz = w.len();
    w.push(0xB400_0002); // cbz x2, .skip_copy
    a64_ldr(w, 0, 11, 0); // dst_sp
    a64_ldr(w, 1, 11, 8); // src_ptr
    a64_mov_to_sp(w, 0); // switch sp to dst_sp before copying
    // Byte copy loop: while x2 != 0 { *x0++ = *x1++; x2--; }
    let cp_loop = w.len();
    // ldrb w3, [x1], #1 -> 0x3840_1423
    w.push(0x3840_1423);
    // strb w3, [x0], #1 -> 0x3800_1403
    w.push(0x3800_1403);
    a64_sub_imm(w, 2, 2, 1);
    a64_cbnz_to(w, 2, cp_loop);
    let skip_copy = w.len();
    patch_cbz(w, skip_cbz, 2, skip_copy);

    for (i, r) in (19u8..=28).enumerate() {
        a64_ldr(w, r, 11, 32 + (i * 8) as u32);
    }
    for (i, d) in (8u8..=15).enumerate() {
        // ldr d{d}, [x11, #(144 + i*8)]
        let imm12 = (144u32 + (i as u32) * 8) / 8;
        w.push(0xFD40_0000 | (imm12 << 10) | (11 << 5) | u32::from(d));
    }
    a64_ldr(w, 29, 11, 112);
    a64_ldr(w, 30, 11, 120);
    a64_ldr(w, 9, 11, 128);
    a64_mov_to_sp(w, 9);
    a64_ldr(w, 0, 11, 24); // return_val
    a64_ldr(w, 16, 11, 136); // target pc
    a64_br(w, 16);
}

// =============================================================================
// Embedded Static AArch64 Linux Syscall Runtime Encoder
// =============================================================================

fn emit_aarch64_linux_runtime(base_vaddr: u64) -> (Vec<u8>, Aarch64LinuxRuntime) {
    let mut w: Vec<u32> = Vec::with_capacity(2048);
    let vaddr = |buf: &Vec<u32>| -> usize { (base_vaddr as usize) + buf.len() * 4 };

    // -------------------------------------------------------------------------
    // 0. `_start` at offset 0
    // -------------------------------------------------------------------------
    // argc = [sp], argv = sp + 8, envp = argv + (argc + 1) * 8
    a64_ldr(&mut w, 0, 31, 0);
    a64_abs_store(&mut w, BSS_ARGC, 0, 9);
    a64_add_imm(&mut w, 1, 31, 8);
    a64_abs_store(&mut w, BSS_ARGV, 1, 9);
    a64_add_imm(&mut w, 2, 0, 1);
    a64_lsl_imm(&mut w, 2, 2, 3);
    a64_add(&mut w, 2, 1, 2);
    a64_abs_store(&mut w, BSS_ENVP, 2, 9);
    // Align sp to 16 bytes
    a64_mov_from_sp(&mut w, 9);
    a64_mov_imm64(&mut w, 10, !15u64);
    a64_and(&mut w, 9, 9, 10);
    a64_mov_to_sp(&mut w, 9);

    // Store .rodata base into BSS_RODATA_STRS (4 fixed movz/movk instructions patched later)
    let rodata_mov_word = w.len();
    for shift in [0u32, 16, 32, 48] {
        let op = if shift == 0 { 0xD280_0000 } else { 0xF280_0000 | ((shift / 16) << 21) };
        w.push(op); // x0
    }
    a64_abs_store(&mut w, BSS_RODATA_STRS, 0, 9);

    // Reserve main isolate's private Immix heap + metadata + mark stack + scratch + IsolateState
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 1, STARTUP_MMAP_BYTES);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let startup_mmap_fail = a64_tbnz_sign(&mut w, 0);
    a64_mov_imm64(&mut w, 1, STARTUP_MMAP_BYTES - ISOLATE_STATE_BYTES);
    a64_add(&mut w, 1, 0, 1); // main_iso
    w.push(0xD51B_D041); // msr tpidr_el0, x1
    // Hardware TLS tpidr_el0 now points to main_iso!
    a64_mov_from_sp(&mut w, 9);
    a64_abs_store(&mut w, BSS_STACK_TOP, 9, 10);
    a64_abs_store(&mut w, BSS_ISO_REGION_BASE, 0, 9);
    a64_abs_store(&mut w, BSS_HEAP_BASE, 0, 9);
    a64_abs_store(&mut w, BSS_HEAP_CUR, 0, 9);
    a64_mov_imm64(&mut w, 1, IMMIX_INITIAL_LIMIT_LINES * 128);
    a64_add(&mut w, 2, 0, 1);
    a64_abs_store(&mut w, BSS_HEAP_END, 2, 9);
    a64_mov_imm64(&mut w, 1, IMMIX_HEAP_BYTES);
    a64_abs_store(&mut w, BSS_ISO_HEAP_BYTES, 1, 9);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_LINE_MARKS, 0, 9);
    a64_mov_imm64(&mut w, 1, IMMIX_TOTAL_LINES);
    a64_abs_store(&mut w, BSS_ISO_TOTAL_LINES, 1, 9);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_BLOCK_META, 0, 9);
    a64_mov_imm64(&mut w, 1, IMMIX_NUM_BLOCKS);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_MARK_STACK, 0, 9);
    a64_mov_imm64(&mut w, 1, MARK_STACK_CAP);
    a64_abs_store(&mut w, BSS_ISO_MARK_STACK_CAP, 1, 9);
    a64_mov_imm64(&mut w, 1, REF_BUF_STACK_OFFSET);
    a64_abs_store(&mut w, BSS_ISO_REF_BUF_OFFSET, 1, 9);
    a64_mov_imm64(&mut w, 1, MARK_STACK_BYTES);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_SCRATCH_CUR, 0, 9);
    a64_mov_imm64(&mut w, 1, SCRATCH_BYTES);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_SCRATCH_END, 0, 9);
    a64_mov_imm64(&mut w, 0, IMMIX_INITIAL_LIMIT_LINES);
    a64_abs_store(&mut w, BSS_IMMIX_SCAN_LINE, 0, 9);
    a64_abs_store(&mut w, BSS_IMMIX_LIMIT_LINE, 0, 9);
    a64_abs_store(&mut w, BSS_GC_EPOCH, 31, 9);
    a64_abs_store(&mut w, BSS_ISO_IS_WORKER, 31, 9);
    a64_mov_imm64(&mut w, 0, 1);
    a64_abs_store(&mut w, BSS_DELIM_NEXT, 0, 9);

    let init_rt_table_word = w.len();
    w.push(0x9400_0000); // bl rt_init_table

    let init_call_word = w.len();
    w.push(0x9400_0000); // bl __module_init (or nop)
    let main_call_word = w.len();
    w.push(0x9400_0000); // bl main
    a64_syscall(&mut w, SYS_EXIT_GROUP);
    w.push(0xD420_0000); // brk #0

    // -------------------------------------------------------------------------
    // 1. Lock-Free Per-Isolate Immix Allocator `bump_alloc(x0 = bytes) -> x0`
    //    16-byte hidden GC prefix: [raw+0]=total_size, [raw+8]=(GC_MAGIC_HI<<32)|epoch
    //    Returns user_ptr = raw + 16 (16-byte aligned, zeroed payload!).
    //    Preserves x1..x7, x19..x28, x29, x30.
    // -------------------------------------------------------------------------
    let bump_alloc_word = w.len();
    // total = (x0 + 31) & !15 in x9 (reject unsigned wraparound!)
    w.push(0xB100_7C09); // adds x9, x0, #31
    let alloc_ovf1 = a64_bcond_placeholder(&mut w, 2); // b.cs -> allocation_failed
    a64_mov_imm64(&mut w, 10, !15u64);
    a64_and(&mut w, 9, 9, 10);
    a64_mov_imm64(&mut w, 10, IMMIX_LARGE_THRESHOLD);
    a64_cmp(&mut w, 9, 10);
    let too_large = a64_bcond_placeholder(&mut w, 8); // b.hi -> large_alloc
    a64_abs_load(&mut w, 10, BSS_HEAP_CUR);
    let no_cur_hole = a64_cbz_placeholder(&mut w, 10);
    w.push(0xAB09_014B); // adds x11, x10, x9
    let cur_ovf = a64_bcond_placeholder(&mut w, 2); // b.cs -> need_grow
    a64_abs_load(&mut w, 12, BSS_HEAP_END);
    a64_cmp(&mut w, 11, 12);
    let need_grow = a64_bcond_placeholder(&mut w, 8); // b.hi
    // Fast path commit:
    a64_abs_store(&mut w, BSS_HEAP_CUR, 11, 12);
    a64_abs_load(&mut w, 12, BSS_HEAP_ALLOCATED);
    a64_add(&mut w, 12, 12, 9);
    a64_abs_store(&mut w, BSS_HEAP_ALLOCATED, 12, 13);
    a64_str(&mut w, 9, 10, 0); // [raw+0] = total_size
    a64_mov_imm64(&mut w, 12, GC_MAGIC_HI << 32);
    a64_str(&mut w, 12, 10, 8); // [raw+8] = magic|0
    a64_abs_load(&mut w, 12, BSS_GC_EPOCH);
    let fast_fresh = a64_cbz_placeholder(&mut w, 12);
    // Zero recycled payload [x10+16 .. x10+x9)
    a64_add_imm(&mut w, 12, 10, 16);
    a64_sub_imm(&mut w, 13, 9, 16);
    let z_done = a64_cbz_placeholder(&mut w, 13);
    let z_loop = w.len();
    a64_str(&mut w, 31, 12, 0); // str xzr, [x12]
    a64_add_imm(&mut w, 12, 12, 8);
    a64_sub_imm(&mut w, 13, 13, 8);
    a64_cbnz_to(&mut w, 13, z_loop);
    patch_cbz_here(&mut w, z_done, 13);
    patch_cbz_here(&mut w, fast_fresh, 12);
    a64_add_imm(&mut w, 0, 10, 16);
    a64_ret(&mut w);

    // Slow path: Immix hole finder -> GC collect -> mmap large/overflow fallback.
    patch_cbz_here(&mut w, no_cur_hole, 10);
    patch_bcond_here(&mut w, cur_ovf);
    patch_bcond_here(&mut w, need_grow);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 1, 2);
    a64_stp_pre(&mut w, 3, 4);
    a64_stp_pre(&mut w, 5, 6);
    a64_stp_pre(&mut w, 7, 8);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_mov(&mut w, 19, 9); // x19 = total_size
    a64_add_imm(&mut w, 20, 19, 127);
    a64_lsr_imm(&mut w, 20, 20, 7); // x20 = lines_needed
    a64_mov_imm64(&mut w, 21, 0); // x21 = did_gc

    let scan_hole_loop = w.len();
    a64_abs_load(&mut w, 22, BSS_IMMIX_SCAN_LINE); // x22 = line idx
    a64_abs_load(&mut w, 23, BSS_LINE_MARKS); // x23 = line_marks
    a64_abs_load(&mut w, 24, BSS_IMMIX_LIMIT_LINE);

    let line_find_zero = w.len();
    a64_cmp(&mut w, 22, 24);
    let scan_exhausted = a64_bcond_placeholder(&mut w, 2); // b.hs
    w.push(0x3876_6AE9); // ldrb w9, [x23, x22]
    let line_is_free = a64_cbz_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 22, 22, 1);
    a64_b_to(&mut w, line_find_zero);

    patch_cbz_here(&mut w, line_is_free, 9);
    a64_mov(&mut w, 10, 22); // x10 = run_start
    a64_mov_imm64(&mut w, 11, 255);
    w.push(0xAA0B_014B); // orr x11, x10, x11
    a64_add_imm(&mut w, 11, 11, 1); // x11 = block_end
    let run_extend = w.len();
    a64_cmp(&mut w, 22, 11);
    let run_done_blk = a64_bcond_placeholder(&mut w, 2); // b.hs
    w.push(0x3876_6AE9); // ldrb w9, [x23, x22]
    let run_done_marked = a64_cbnz_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 22, 22, 1);
    a64_b_to(&mut w, run_extend);

    patch_bcond_here(&mut w, run_done_blk);
    patch_cbnz_here(&mut w, run_done_marked, 9);
    a64_sub(&mut w, 12, 22, 10); // run_lines
    a64_cmp(&mut w, 12, 20);
    let hole_too_small = a64_bcond_placeholder(&mut w, 3); // b.lo
    // Hole found! [x10 .. x22)
    a64_abs_store(&mut w, BSS_IMMIX_SCAN_LINE, 22, 13);
    a64_abs_load(&mut w, 13, BSS_HEAP_BASE);
    a64_lsl_imm(&mut w, 10, 10, 7);
    a64_add(&mut w, 10, 10, 13); // raw = heap_base + run_start*128
    a64_lsl_imm(&mut w, 11, 22, 7);
    a64_add(&mut w, 11, 11, 13); // end = heap_base + x22*128
    a64_add(&mut w, 12, 10, 19);
    a64_abs_store(&mut w, BSS_HEAP_CUR, 12, 14);
    a64_abs_store(&mut w, BSS_HEAP_END, 11, 14);
    a64_abs_load(&mut w, 12, BSS_HEAP_ALLOCATED);
    a64_add(&mut w, 12, 12, 19);
    a64_abs_store(&mut w, BSS_HEAP_ALLOCATED, 12, 14);
    // Zero payload [x10+16 .. x10+x19)
    a64_add_imm(&mut w, 12, 10, 16);
    a64_sub_imm(&mut w, 13, 19, 16);
    let sz_done = a64_cbz_placeholder(&mut w, 13);
    let sz_loop = w.len();
    a64_str(&mut w, 31, 12, 0);
    a64_add_imm(&mut w, 12, 12, 8);
    a64_sub_imm(&mut w, 13, 13, 8);
    a64_cbnz_to(&mut w, 13, sz_loop);
    patch_cbz_here(&mut w, sz_done, 13);
    a64_str(&mut w, 19, 10, 0);
    a64_mov_imm64(&mut w, 12, GC_MAGIC_HI << 32);
    a64_str(&mut w, 12, 10, 8);
    a64_add_imm(&mut w, 0, 10, 16);
    let slow_epilogue = w.len();
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 7, 8);
    a64_ldp_post(&mut w, 5, 6);
    a64_ldp_post(&mut w, 3, 4);
    a64_ldp_post(&mut w, 1, 2);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    patch_bcond_here(&mut w, hole_too_small);
    a64_b_to(&mut w, line_find_zero);

    patch_bcond_here(&mut w, scan_exhausted);
    a64_cmp_imm(&mut w, 21, 2);
    let already_collected = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_mov(&mut w, 0, 21); // 0 = sticky minor, 1 = forced major
    a64_add_imm(&mut w, 21, 21, 1);
    let gc_collect_call_word = w.len();
    w.push(0x9400_0000); // bl gc_collect
    a64_b_to(&mut w, scan_hole_loop);

    // Large / overflow allocation path via SYS_MMAP -> isolate's BSS_LARGE_LIST
    patch_bcond_here(&mut w, too_large);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 1, 2);
    a64_stp_pre(&mut w, 3, 4);
    a64_stp_pre(&mut w, 5, 6);
    a64_stp_pre(&mut w, 7, 8);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_mov(&mut w, 19, 9); // total_size
    patch_bcond_here(&mut w, already_collected);
    // os_size = align_4096(x19 + 16) in x20 (reject unsigned wraparound!)
    a64_mov_imm64(&mut w, 20, 4111); // 16 + 4095
    w.push(0xAB14_0274); // adds x20, x19, x20
    let refill_ovf = a64_bcond_placeholder(&mut w, 2); // b.cs -> allocation_failed
    a64_mov_imm64(&mut w, 9, !4095u64);
    a64_and(&mut w, 20, 20, 9);
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov(&mut w, 1, 20);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let refill_fail = a64_tbnz_sign(&mut w, 0);
    a64_abs_load(&mut w, 9, BSS_LARGE_LIST);
    a64_str(&mut w, 9, 0, 0); // next
    a64_str(&mut w, 20, 0, 8); // os_size
    a64_mov_imm64(&mut w, 9, 1u64 << 62);
    w.push(0xAA13_0129); // orr x9, x9, x19
    a64_str(&mut w, 9, 0, 16); // [user-16] = total_size | IS_LARGE
    a64_mov_imm64(&mut w, 9, GC_MAGIC_HI << 32);
    a64_str(&mut w, 9, 0, 24); // [user-8] = magic|0
    a64_abs_store(&mut w, BSS_LARGE_LIST, 0, 9);
    a64_abs_load(&mut w, 9, BSS_HEAP_ALLOCATED);
    a64_add(&mut w, 9, 9, 19);
    a64_abs_store(&mut w, BSS_HEAP_ALLOCATED, 9, 10);
    a64_add_imm(&mut w, 0, 0, 32);
    a64_b_to(&mut w, slow_epilogue);

    let allocation_failed = w.len();
    patch_tbnz(&mut w, startup_mmap_fail, allocation_failed);
    patch_bcond(&mut w, alloc_ovf1, allocation_failed);
    patch_bcond(&mut w, refill_ovf, allocation_failed);
    patch_tbnz(&mut w, refill_fail, allocation_failed);
    a64_mov_imm64(&mut w, 0, 2);
    a64_syscall(&mut w, SYS_EXIT_GROUP);
    w.push(0xD420_0000);

    // -------------------------------------------------------------------------
    // 1a. Cross-Isolate Deep Graph Export & Import (`rt_isolate_export` / `rt_isolate_import`)
    //     Lock-free Cheney BFS serialization into/from mmap-allocated transfer slabs.
    //     Tagging: handle & 1 == 0 -> zero-copy pass-through; handle & 1 == 1 -> slab | 1.
    // -------------------------------------------------------------------------
    // Internal helper `is_in_my_heap`: x0=cand, x19=heap_base, x20=heap_bytes.
    // Returns x9 = 1 if in isolate's heap, else 0. Clobbers x9, x10, x11 ONLY.
    let is_in_my_heap_word = w.len();
    let ih_no1 = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, 15);
    a64_and(&mut w, 9, 0, 9);
    let ih_no2 = a64_cbnz_placeholder(&mut w, 9);
    a64_sub(&mut w, 10, 0, 19);
    a64_cmp_imm(&mut w, 10, 16);
    let ih_chk_lg1 = a64_bcond_placeholder(&mut w, 3); // lo
    a64_cmp(&mut w, 10, 20);
    let ih_chk_lg2 = a64_bcond_placeholder(&mut w, 2); // hs
    a64_sub_imm(&mut w, 10, 0, 8);
    a64_ldr(&mut w, 11, 10, 0);
    let ih_yes1 = a64_tbnz_sign(&mut w, 11);
    a64_lsr_imm(&mut w, 11, 11, 32);
    a64_mov_imm64(&mut w, 10, GC_MAGIC_HI);
    a64_cmp(&mut w, 11, 10);
    let ih_yes2 = a64_bcond_placeholder(&mut w, 0);
    let ih_no_jmp1 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, ih_chk_lg1);
    patch_bcond_here(&mut w, ih_chk_lg2);
    a64_mov_imm64(&mut w, 10, 0x10000);
    a64_cmp(&mut w, 0, 10);
    let ih_no3 = a64_bcond_placeholder(&mut w, 3);
    a64_abs_load(&mut w, 10, BSS_LARGE_LIST);
    let ih_lg_lp = w.len();
    let ih_no4 = a64_cbz_placeholder(&mut w, 10);
    a64_add_imm(&mut w, 11, 10, 32);
    a64_cmp(&mut w, 11, 0);
    let ih_yes3 = a64_bcond_placeholder(&mut w, 0);
    a64_ldr(&mut w, 10, 10, 0);
    a64_b_to(&mut w, ih_lg_lp);
    patch_tbnz_here(&mut w, ih_yes1);
    patch_bcond_here(&mut w, ih_yes2);
    patch_bcond_here(&mut w, ih_yes3);
    a64_mov_imm64(&mut w, 9, 1);
    a64_ret(&mut w);
    patch_cbz_here(&mut w, ih_no1, 0);
    patch_cbnz_here(&mut w, ih_no2, 9);
    patch_bcond_here(&mut w, ih_no3);
    patch_cbz_here(&mut w, ih_no4, 10);
    patch_b_here(&mut w, ih_no_jmp1);
    a64_mov_imm64(&mut w, 9, 0);
    a64_ret(&mut w);

    // Internal helper `export_enqueue`: x0=cand, x19=heap_base, x20=heap_bytes,
    // x21=mark_stack, x22=total_bytes, x23=count. Clobbers x9..x15.
    let export_enqueue_word = w.len();
    a64_stp_pre(&mut w, 29, 30);
    a64_bl_to(&mut w, is_in_my_heap_word);
    let eq_ret1 = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 10, 0, 8);
    a64_ldr(&mut w, 11, 10, 0); // saved_hdr
    let eq_ret2 = a64_tbnz_sign(&mut w, 11);
    a64_abs_load(&mut w, 12, BSS_ISO_MARK_STACK_CAP);
    a64_lsr_imm(&mut w, 12, 12, 1);
    a64_cmp(&mut w, 23, 12);
    let eq_ov = a64_bcond_placeholder(&mut w, 2);
    patch_bcond(&mut w, eq_ov, allocation_failed);
    a64_sub_imm(&mut w, 12, 0, 16);
    a64_ldr(&mut w, 12, 12, 0);
    a64_mov_imm64(&mut w, 13, 0xFFFF_FFFF);
    a64_and(&mut w, 12, 12, 13); // sz
    // entry = x21 + x23 * 24
    a64_add(&mut w, 13, 23, 23);
    a64_add(&mut w, 13, 13, 23);
    a64_lsl_imm(&mut w, 13, 13, 3);
    a64_add(&mut w, 13, 21, 13);
    a64_add_imm(&mut w, 14, 22, 16); // rel_off
    a64_str(&mut w, 0, 13, 0);
    a64_str(&mut w, 11, 13, 8);
    a64_str(&mut w, 14, 13, 16);
    a64_mov_imm64(&mut w, 15, 1u64 << 63);
    a64_orr(&mut w, 14, 14, 15);
    a64_str(&mut w, 14, 10, 0); // [cand - 8] = (1<<63) | rel_off
    a64_add(&mut w, 22, 22, 12); // total_bytes += sz
    a64_add_imm(&mut w, 23, 23, 1); // count += 1
    patch_cbz_here(&mut w, eq_ret1, 9);
    patch_tbnz_here(&mut w, eq_ret2);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // `rt_isolate_export_closure(x0 = closure) -> x0` (deep-exports capturing closures too!)
    let rt_isolate_export_closure_word = w.len();
    a64_mov_imm64(&mut w, 1, 1);
    let exp_entry_common = a64_b_placeholder(&mut w);

    // `rt_isolate_export(x0 = val) -> x0`
    let rt_isolate_export_word = w.len();
    a64_mov_imm64(&mut w, 1, 0);
    patch_b_here(&mut w, exp_entry_common);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_stp_pre(&mut w, 25, 26);
    a64_stp_pre(&mut w, 27, 28);
    a64_sub_sp(&mut w, 16);
    a64_str(&mut w, 1, 31, 0); // [sp+0] = allow_closures (0 or 1)
    a64_abs_load(&mut w, 19, BSS_HEAP_BASE);
    a64_abs_load(&mut w, 20, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 20, 20, 7);
    a64_abs_load(&mut w, 21, BSS_MARK_STACK);
    a64_bl_to(&mut w, is_in_my_heap_word);
    let exp_passthrough = a64_cbz_placeholder(&mut w, 9);
    a64_mov_imm64(&mut w, 22, 64); // total_bytes
    a64_mov_imm64(&mut w, 23, 0); // count
    a64_mov_imm64(&mut w, 24, 0); // scan_idx
    a64_bl_to(&mut w, export_enqueue_word);
    let exp_bfs_lp = w.len();
    a64_cmp(&mut w, 24, 23);
    let exp_bfs_done = a64_bcond_placeholder(&mut w, 2);
    a64_add(&mut w, 9, 24, 24);
    a64_add(&mut w, 9, 9, 24);
    a64_lsl_imm(&mut w, 9, 9, 3);
    a64_add(&mut w, 9, 21, 9);
    a64_ldr(&mut w, 25, 9, 0); // obj
    a64_add_imm(&mut w, 24, 24, 1);
    a64_ldr(&mut w, 9, 25, 0); // hdr
    a64_cmp_imm(&mut w, 9, STRING_HEADER as u32);
    let exp_pf1 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, BIGINT_HEADER as u32);
    let exp_pf2 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, PTR_FREE_FROZEN_HEADER as u32);
    let exp_pf_frozen = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_FROZEN_HEADER as u32);
    let exp_ref_frozen = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, PTR_FREE_BUF_HEADER as u32);
    let exp_nonsend_pbuf = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, CELL_HEADER as u32);
    let exp_nonsend1 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, SLICE_HEADER as u32);
    let exp_nonsend_slice = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, CLOSURE_HEADER as u32);
    let exp_not_clo = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 25, 8);
    a64_cmp_imm(&mut w, 9, 1);
    let exp_pf4 = a64_bcond_placeholder(&mut w, 0);
    a64_ldr(&mut w, 10, 31, 0); // allow_closures
    let exp_clo_allow = a64_cbnz_placeholder(&mut w, 10);
    let exp_nonsend2 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_not_clo);
    a64_cmp_imm(&mut w, 9, RECORD_HEADER as u32);
    let exp_is_rec = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, SUM_HEADER as u32);
    let exp_is_sum = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, ANY_BOX_HEADER as u32);
    let exp_is_any = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_BUF_HEADER as u32);
    let exp_nonsend_rbuf = a64_bcond_placeholder(&mut w, 0);
    a64_sub_imm(&mut w, 10, 25, 16);
    a64_ldr32(&mut w, 27, 10, 0);
    a64_sub_imm(&mut w, 27, 27, 16);
    a64_add(&mut w, 27, 25, 27);
    a64_add_imm(&mut w, 26, 25, 8);
    let exp_rng1 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_is_rec);
    a64_add_imm(&mut w, 26, 25, 16);
    a64_ldr(&mut w, 27, 25, 8);
    let exp_bm_ready = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_is_sum);
    patch_cbnz_here(&mut w, exp_clo_allow, 10);
    a64_add_imm(&mut w, 26, 25, 24);
    a64_ldr(&mut w, 27, 25, 8);
    a64_sub_imm(&mut w, 27, 27, 1);
    patch_b_here(&mut w, exp_bm_ready);
    a64_mov_imm64(&mut w, 10, 0);
    let exp_bw_lp = w.len();
    a64_sub(&mut w, 11, 27, 10);
    a64_lsl_imm(&mut w, 12, 10, 6);
    a64_cmp(&mut w, 11, 12);
    let exp_bw_done = a64_bcond_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 10, 10, 1);
    a64_b_to(&mut w, exp_bw_lp);
    patch_bcond_here(&mut w, exp_bw_done);
    a64_mov(&mut w, 27, 11);
    a64_lsl_imm(&mut w, 9, 27, 3);
    a64_add(&mut w, 28, 26, 9);
    a64_mov_imm64(&mut w, 9, 0);
    let exp_bm_lp = w.len();
    a64_cmp(&mut w, 9, 27);
    let exp_bm_done = a64_bcond_placeholder(&mut w, 2);
    a64_lsr_imm(&mut w, 10, 9, 6);
    a64_lsl_imm(&mut w, 10, 10, 3);
    a64_add(&mut w, 10, 28, 10);
    a64_ldr(&mut w, 10, 10, 0);
    a64_mov_imm64(&mut w, 11, 63);
    a64_and(&mut w, 11, 9, 11);
    w.push(0x9AC0_2400 | (11 << 16) | (10 << 5) | 10);
    a64_mov_imm64(&mut w, 11, 1);
    a64_and(&mut w, 10, 10, 11);
    let exp_bm_skip = a64_cbz_placeholder(&mut w, 10);
    a64_lsl_imm(&mut w, 10, 9, 3);
    a64_add(&mut w, 10, 26, 10);
    a64_ldr(&mut w, 0, 10, 0);
    a64_stp_pre(&mut w, 9, 10);
    a64_bl_to(&mut w, export_enqueue_word);
    a64_ldp_post(&mut w, 9, 10);
    patch_cbz_here(&mut w, exp_bm_skip, 10);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, exp_bm_lp);
    patch_bcond_here(&mut w, exp_is_any);
    a64_ldr(&mut w, 10, 25, 8);
    a64_cmp_imm(&mut w, 10, 15);
    let exp_any_sc1 = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_cmp_imm(&mut w, 10, 18);
    let exp_any_sc2 = a64_bcond_placeholder(&mut w, 0); // b.eq
    a64_sub_imm(&mut w, 10, 10, 36);
    a64_cmp_imm(&mut w, 10, 3);
    let exp_any_sc3 = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_add_imm(&mut w, 26, 25, 16);
    a64_add_imm(&mut w, 27, 25, 24);
    let exp_rng2 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_ref_frozen);
    a64_add_imm(&mut w, 26, 25, 24);
    a64_ldr(&mut w, 27, 25, 8);
    a64_lsl_imm(&mut w, 27, 27, 3);
    a64_add(&mut w, 27, 26, 27);
    patch_b_here(&mut w, exp_rng1);
    patch_b_here(&mut w, exp_rng2);
    let exp_sl_lp = w.len();
    a64_cmp(&mut w, 26, 27);
    let exp_sl_done = a64_bcond_placeholder(&mut w, 2);
    a64_ldr(&mut w, 0, 26, 0);
    a64_bl_to(&mut w, export_enqueue_word);
    a64_add_imm(&mut w, 26, 26, 8);
    a64_b_to(&mut w, exp_sl_lp);
    patch_bcond_here(&mut w, exp_pf1);
    patch_bcond_here(&mut w, exp_pf2);
    patch_bcond_here(&mut w, exp_pf_frozen);
    patch_bcond_here(&mut w, exp_pf4);
    patch_bcond_here(&mut w, exp_any_sc1);
    patch_bcond_here(&mut w, exp_any_sc2);
    patch_bcond_here(&mut w, exp_any_sc3);
    patch_bcond_here(&mut w, exp_bm_done);
    patch_bcond_here(&mut w, exp_sl_done);
    a64_b_to(&mut w, exp_bfs_lp);
    patch_bcond_here(&mut w, exp_nonsend_pbuf);
    patch_bcond_here(&mut w, exp_nonsend_rbuf);
    patch_bcond_here(&mut w, exp_nonsend1);
    patch_bcond_here(&mut w, exp_nonsend_slice);
    patch_b_here(&mut w, exp_nonsend2);
    a64_mov_imm64(&mut w, 28, u64::MAX);
    let exp_nonsend_jmp = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_bfs_done);

    // Pass 2: mmap exact-size Transfer Slab (x28 = slab)
    a64_mov_imm64(&mut w, 9, 4095);
    a64_add(&mut w, 24, 22, 9);
    a64_mov_imm64(&mut w, 9, !4095u64);
    a64_and(&mut w, 24, 24, 9); // slab_os_size
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov(&mut w, 1, 24);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let exp_mmap_fail = a64_tbnz_sign(&mut w, 0);
    patch_tbnz(&mut w, exp_mmap_fail, allocation_failed);
    a64_mov(&mut w, 28, 0); // slab
    a64_mov_imm64(&mut w, 9, SLAB_MAGIC);
    a64_str(&mut w, 9, 28, 0);
    a64_str(&mut w, 24, 28, 8);
    a64_str(&mut w, 22, 28, 16);
    a64_mov_imm64(&mut w, 9, 80);
    a64_str(&mut w, 9, 28, 24);
    a64_str(&mut w, 23, 28, 32);

    a64_mov_imm64(&mut w, 24, 0); // idx
    let exp_cp_lp = w.len();
    a64_cmp(&mut w, 24, 23);
    let exp_cp_done = a64_bcond_placeholder(&mut w, 2);
    a64_add(&mut w, 9, 24, 24);
    a64_add(&mut w, 9, 9, 24);
    a64_lsl_imm(&mut w, 9, 9, 3);
    a64_add(&mut w, 9, 21, 9);
    a64_ldr(&mut w, 22, 9, 0); // orig_ptr
    a64_ldr(&mut w, 10, 9, 16); // rel_off
    a64_sub_imm(&mut w, 11, 22, 16); // orig_raw
    a64_ldr(&mut w, 25, 11, 0);
    a64_mov_imm64(&mut w, 12, 0xFFFF_FFFF);
    a64_and(&mut w, 25, 25, 12); // sz
    a64_add(&mut w, 26, 28, 10); // dst_user
    a64_sub_imm(&mut w, 12, 26, 16); // dst_raw
    a64_mov(&mut w, 13, 25); // bytes left
    let exp_m_lp = w.len();
    let exp_m_dn = a64_cbz_placeholder(&mut w, 13);
    a64_ldr(&mut w, 14, 11, 0);
    a64_str(&mut w, 14, 12, 0);
    a64_add_imm(&mut w, 11, 11, 8);
    a64_add_imm(&mut w, 12, 12, 8);
    a64_sub_imm(&mut w, 13, 13, 8);
    a64_b_to(&mut w, exp_m_lp);
    patch_cbz_here(&mut w, exp_m_dn, 13);
    a64_sub_imm(&mut w, 12, 26, 16);
    a64_str(&mut w, 25, 12, 0); // clean sz
    a64_mov_imm64(&mut w, 13, GC_MAGIC_HI << 32);
    a64_str(&mut w, 13, 12, 8);
    // Exact FrozenBuffer self-interior pointer fixup (PTR_FREE_FROZEN_HEADER / REF_FROZEN_HEADER)
    a64_ldr(&mut w, 9, 26, 0); // hdr
    a64_cmp_imm(&mut w, 9, PTR_FREE_FROZEN_HEADER as u32);
    let exp_is_pf_fb = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_FROZEN_HEADER as u32);
    let exp_nfb = a64_bcond_placeholder(&mut w, 1);
    patch_bcond_here(&mut w, exp_is_pf_fb);
    a64_add_imm(&mut w, 10, 26, 24);
    a64_str(&mut w, 10, 26, 16);
    patch_bcond_here(&mut w, exp_nfb);
    // Relocate pointer slots in dst_user (x26) — bitmap-precise for RECORD / SUM!
    a64_cmp_imm(&mut w, 9, STRING_HEADER as u32);
    let exp_rpf1 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, BIGINT_HEADER as u32);
    let exp_rpf2 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, PTR_FREE_BUF_HEADER as u32);
    let exp_rpf3 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, PTR_FREE_FROZEN_HEADER as u32);
    let exp_rpf_fb = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_FROZEN_HEADER as u32);
    let exp_rrfb = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, CLOSURE_HEADER as u32);
    let exp_rnot_clo = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 10, 26, 8);
    a64_cmp_imm(&mut w, 10, 1);
    let exp_rpf4 = a64_bcond_placeholder(&mut w, 0);
    let exp_rclo = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_rnot_clo);
    a64_cmp_imm(&mut w, 9, RECORD_HEADER as u32);
    let exp_rrec = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, SUM_HEADER as u32);
    let exp_rsum = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, ANY_BOX_HEADER as u32);
    let exp_rany = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_BUF_HEADER as u32);
    let exp_rrb = a64_bcond_placeholder(&mut w, 0);
    a64_add_imm(&mut w, 22, 26, 8);
    a64_sub_imm(&mut w, 27, 25, 16);
    a64_add(&mut w, 27, 26, 27);
    let exp_rr1 = a64_b_placeholder(&mut w);
    // Bitmap-precise RECORD (fields @ +16) / SUM & CLOSURE (fields @ +24)
    patch_bcond_here(&mut w, exp_rrec);
    a64_add_imm(&mut w, 22, 26, 16); // fields_base
    a64_ldr(&mut w, 27, 26, 8); // rem = var_len
    let exp_rbm_ready = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_rsum);
    patch_b_here(&mut w, exp_rclo);
    a64_add_imm(&mut w, 22, 26, 24);
    a64_ldr(&mut w, 27, 26, 8);
    a64_sub_imm(&mut w, 27, 27, 1);
    patch_b_here(&mut w, exp_rbm_ready);
    a64_mov_imm64(&mut w, 10, 0); // bwords
    let exp_rbw_lp = w.len();
    a64_sub(&mut w, 11, 27, 10);
    a64_lsl_imm(&mut w, 12, 10, 6);
    a64_cmp(&mut w, 11, 12);
    let exp_rbw_dn = a64_bcond_placeholder(&mut w, 9); // ls
    a64_add_imm(&mut w, 10, 10, 1);
    a64_b_to(&mut w, exp_rbw_lp);
    patch_bcond_here(&mut w, exp_rbw_dn);
    a64_mov(&mut w, 27, 11); // n = rem - bwords
    a64_lsl_imm(&mut w, 9, 27, 3);
    a64_add(&mut w, 13, 22, 9); // x13 = bitmap_ptr (preserved by is_in_my_heap!)
    a64_mov_imm64(&mut w, 14, 0); // x14 = idx (preserved by is_in_my_heap!)
    let exp_rbm_lp = w.len();
    a64_cmp(&mut w, 14, 27);
    let exp_rbm_dn = a64_bcond_placeholder(&mut w, 2); // hs
    a64_lsr_imm(&mut w, 10, 14, 6);
    a64_lsl_imm(&mut w, 10, 10, 3);
    a64_add(&mut w, 10, 13, 10);
    a64_ldr(&mut w, 10, 10, 0);
    a64_mov_imm64(&mut w, 11, 63);
    a64_and(&mut w, 11, 14, 11);
    w.push(0x9AC0_2400 | (11 << 16) | (10 << 5) | 10); // lsr x10, x10, x11
    a64_mov_imm64(&mut w, 11, 1);
    a64_and(&mut w, 10, 10, 11);
    let exp_rbm_sk1 = a64_cbz_placeholder(&mut w, 10);
    a64_lsl_imm(&mut w, 12, 14, 3);
    a64_add(&mut w, 12, 22, 12); // slot ptr (x12 preserved by is_in_my_heap!)
    a64_ldr(&mut w, 0, 12, 0);
    a64_bl_to(&mut w, is_in_my_heap_word);
    let exp_rbm_sk2 = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 10, 0, 8);
    a64_ldr(&mut w, 11, 10, 0);
    let exp_rbm_sk3 = a64_tbz_sign(&mut w, 11);
    a64_mov_imm64(&mut w, 10, 0x7FFF_FFFF_FFFF_FFFF);
    a64_and(&mut w, 11, 11, 10);
    a64_add(&mut w, 11, 28, 11);
    a64_str(&mut w, 11, 12, 0);
    patch_cbz_here(&mut w, exp_rbm_sk1, 10);
    patch_cbz_here(&mut w, exp_rbm_sk2, 9);
    patch_tbnz_here(&mut w, exp_rbm_sk3);
    a64_add_imm(&mut w, 14, 14, 1);
    a64_b_to(&mut w, exp_rbm_lp);
    patch_bcond_here(&mut w, exp_rany);
    a64_ldr(&mut w, 10, 26, 8);
    a64_cmp_imm(&mut w, 10, 15);
    let exp_rany_sc1 = a64_bcond_placeholder(&mut w, 9);
    a64_cmp_imm(&mut w, 10, 18);
    let exp_rany_sc2 = a64_bcond_placeholder(&mut w, 0);
    a64_sub_imm(&mut w, 10, 10, 36);
    a64_cmp_imm(&mut w, 10, 3);
    let exp_rany_sc3 = a64_bcond_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 22, 26, 16);
    a64_add_imm(&mut w, 27, 26, 24);
    let exp_rr2 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_rrfb);
    a64_add_imm(&mut w, 22, 26, 24);
    a64_ldr(&mut w, 27, 26, 8);
    a64_lsl_imm(&mut w, 27, 27, 3);
    a64_add(&mut w, 27, 22, 27);
    let exp_rr3 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, exp_rrb);
    a64_add_imm(&mut w, 22, 26, 16);
    a64_ldr(&mut w, 27, 26, 8);
    a64_lsl_imm(&mut w, 27, 27, 3);
    a64_add(&mut w, 27, 22, 27);
    patch_b_here(&mut w, exp_rr1);
    patch_b_here(&mut w, exp_rr2);
    patch_b_here(&mut w, exp_rr3);
    let exp_rl_lp = w.len();
    a64_cmp(&mut w, 22, 27);
    let exp_rl_dn = a64_bcond_placeholder(&mut w, 2);
    a64_ldr(&mut w, 0, 22, 0);
    a64_bl_to(&mut w, is_in_my_heap_word);
    let exp_rs1 = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 10, 0, 8);
    a64_ldr(&mut w, 11, 10, 0);
    let exp_rs2 = a64_tbz_sign(&mut w, 11);
    a64_mov_imm64(&mut w, 12, 0x7FFF_FFFF_FFFF_FFFF);
    a64_and(&mut w, 11, 11, 12);
    a64_add(&mut w, 11, 28, 11);
    a64_str(&mut w, 11, 22, 0);
    patch_cbz_here(&mut w, exp_rs1, 9);
    patch_tbnz_here(&mut w, exp_rs2);
    a64_add_imm(&mut w, 22, 22, 8);
    a64_b_to(&mut w, exp_rl_lp);
    patch_bcond_here(&mut w, exp_rpf1);
    patch_bcond_here(&mut w, exp_rpf2);
    patch_bcond_here(&mut w, exp_rpf3);
    patch_bcond_here(&mut w, exp_rpf_fb);
    patch_bcond_here(&mut w, exp_rpf4);
    patch_bcond_here(&mut w, exp_rany_sc1);
    patch_bcond_here(&mut w, exp_rany_sc2);
    patch_bcond_here(&mut w, exp_rany_sc3);
    patch_bcond_here(&mut w, exp_rbm_dn);
    patch_bcond_here(&mut w, exp_rl_dn);
    a64_add_imm(&mut w, 24, 24, 1);
    a64_b_to(&mut w, exp_cp_lp);
    patch_bcond_here(&mut w, exp_cp_done);

    // Restore Pass
    patch_b_here(&mut w, exp_nonsend_jmp);
    a64_mov_imm64(&mut w, 24, 0);
    let exp_rst_lp = w.len();
    a64_cmp(&mut w, 24, 23);
    let exp_rst_dn = a64_bcond_placeholder(&mut w, 2);
    a64_add(&mut w, 9, 24, 24);
    a64_add(&mut w, 9, 9, 24);
    a64_lsl_imm(&mut w, 9, 9, 3);
    a64_add(&mut w, 9, 21, 9);
    a64_ldr(&mut w, 10, 9, 0);
    a64_ldr(&mut w, 11, 9, 8);
    a64_sub_imm(&mut w, 10, 10, 8);
    a64_str(&mut w, 11, 10, 0);
    a64_add_imm(&mut w, 24, 24, 1);
    a64_b_to(&mut w, exp_rst_lp);
    patch_bcond_here(&mut w, exp_rst_dn);

    a64_mov_imm64(&mut w, 9, 1);
    a64_orr(&mut w, 0, 28, 9); // slab | 1
    patch_cbz_here(&mut w, exp_passthrough, 9);
    a64_add_sp(&mut w, 16);
    a64_ldp_post(&mut w, 27, 28);
    a64_ldp_post(&mut w, 25, 26);
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // `rt_isolate_import(x0 = handle) -> x0`
    let rt_isolate_import_word = w.len();
    // Guard against `-1` (u64::MAX) non-sendable sentinel before masking bit 0 and dereferencing!
    a64_mov_imm64(&mut w, 9, u64::MAX);
    a64_cmp(&mut w, 0, 9);
    let imp_not_sentinel = a64_bcond_placeholder(&mut w, 1); // b.ne
    a64_ret(&mut w);
    patch_bcond_here(&mut w, imp_not_sentinel);
    a64_mov_imm64(&mut w, 9, 1);
    a64_and(&mut w, 9, 0, 9);
    let imp_is_slab = a64_cbnz_placeholder(&mut w, 9);
    a64_ret(&mut w);
    patch_cbnz_here(&mut w, imp_is_slab, 9);
    a64_mov_imm64(&mut w, 9, 0x10000);
    a64_cmp(&mut w, 0, 9);
    let imp_ptr_ok = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_ret(&mut w);
    patch_bcond_here(&mut w, imp_ptr_ok);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_stp_pre(&mut w, 25, 26);
    a64_stp_pre(&mut w, 27, 28);
    a64_mov_imm64(&mut w, 9, !1u64);
    a64_and(&mut w, 19, 0, 9); // slab
    a64_ldr(&mut w, 9, 19, 0);
    a64_mov_imm64(&mut w, 10, SLAB_MAGIC);
    a64_cmp(&mut w, 9, 10);
    let imp_magic_ok = a64_bcond_placeholder(&mut w, 0);
    let imp_bad_magic = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, imp_magic_ok);
    a64_ldr(&mut w, 20, 19, 16);
    a64_add(&mut w, 20, 19, 20); // slab_end
    a64_ldr(&mut w, 21, 19, 32); // obj_count
    a64_mov_imm64(&mut w, 22, 0); // pin_holder
    a64_mov_imm64(&mut w, 23, 0); // pin_cursor
    a64_cmp_imm(&mut w, 21, 1);
    let imp_single = a64_bcond_placeholder(&mut w, 9); // ls
    a64_lsl_imm(&mut w, 0, 21, 3);
    a64_add_imm(&mut w, 0, 0, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 22, 0);
    a64_mov_imm64(&mut w, 9, 0); // header = 0 (pinned conservative scan of all imported slots!)
    a64_str(&mut w, 9, 22, 0);
    a64_str(&mut w, 21, 22, 8);
    a64_add_imm(&mut w, 23, 22, 16);
    patch_bcond_here(&mut w, imp_single);

    // Pass 1: Allocate & copy every slab object
    a64_add_imm(&mut w, 24, 19, 64); // cur_rec
    let imp_p1_lp = w.len();
    a64_cmp(&mut w, 24, 20);
    let imp_p1_dn = a64_bcond_placeholder(&mut w, 2);
    a64_ldr(&mut w, 25, 24, 0); // sz
    a64_sub_imm(&mut w, 0, 25, 16); // user_size
    a64_bl_to(&mut w, bump_alloc_word);
    a64_str(&mut w, 0, 24, 8); // forwarding ptr
    let imp_np = a64_cbz_placeholder(&mut w, 23);
    a64_str(&mut w, 0, 23, 0);
    a64_add_imm(&mut w, 23, 23, 8);
    // Sticky-Immix write barrier for `pin_holder` (x22): if a mid-Pass-1 minor GC matured
    // `pin_holder`, record it in BSS_REMSET so a subsequent minor GC traces newly appended objects.
    // Preserves x0 (new_user) and x19..x25.
    a64_abs_load(&mut w, 11, BSS_GC_EPOCH);
    let p1_wb_d1 = a64_cbz_placeholder(&mut w, 11);
    a64_sub_imm(&mut w, 12, 22, 8);
    a64_ldr(&mut w, 12, 12, 0); // [pin_holder - 8]
    a64_lsr_imm(&mut w, 13, 12, 32);
    a64_mov_imm64(&mut w, 14, GC_MAGIC_HI);
    a64_cmp(&mut w, 13, 14);
    let p1_wb_d2 = a64_bcond_placeholder(&mut w, 1); // b.ne
    a64_mov_imm64(&mut w, 14, 0xFFFF_FFFF);
    a64_and(&mut w, 13, 12, 14);
    a64_cmp(&mut w, 13, 11);
    let p1_wb_d3 = a64_bcond_placeholder(&mut w, 1); // b.ne (young -> skip)
    a64_sub_imm(&mut w, 10, 22, 16);
    a64_ldr(&mut w, 12, 10, 0);
    a64_mov_imm64(&mut w, 14, 1u64 << 61);
    a64_and(&mut w, 13, 12, 14);
    let p1_wb_d4 = a64_cbnz_placeholder(&mut w, 13); // already remembered
    a64_abs_load(&mut w, 13, BSS_REMSET_COUNT);
    a64_mov_imm64(&mut w, 15, REMSET_CAPACITY as u64);
    a64_cmp(&mut w, 13, 15);
    let p1_wb_ov = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_orr(&mut w, 12, 12, 14);
    a64_str(&mut w, 12, 10, 0);
    a64_abs_lea(&mut w, 14, BSS_REMSET);
    a64_lsl_imm(&mut w, 15, 13, 3);
    a64_add(&mut w, 14, 14, 15);
    a64_str(&mut w, 22, 14, 0);
    a64_add_imm(&mut w, 13, 13, 1);
    a64_abs_store(&mut w, BSS_REMSET_COUNT, 13, 14);
    let p1_wb_d5 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, p1_wb_ov);
    a64_mov_imm64(&mut w, 13, 1);
    a64_abs_store(&mut w, BSS_REMSET_OVERFLOW, 13, 14);
    patch_cbz_here(&mut w, p1_wb_d1, 11);
    patch_bcond_here(&mut w, p1_wb_d2);
    patch_bcond_here(&mut w, p1_wb_d3);
    patch_cbnz_here(&mut w, p1_wb_d4, 13);
    patch_b_here(&mut w, p1_wb_d5);
    patch_cbz_here(&mut w, imp_np, 23);
    a64_mov(&mut w, 10, 0);
    a64_add_imm(&mut w, 11, 24, 16);
    a64_sub_imm(&mut w, 12, 25, 16);
    let imp_m_lp = w.len();
    let imp_m_dn = a64_cbz_placeholder(&mut w, 12);
    a64_ldr(&mut w, 13, 11, 0);
    a64_str(&mut w, 13, 10, 0);
    a64_add_imm(&mut w, 10, 10, 8);
    a64_add_imm(&mut w, 11, 11, 8);
    a64_sub_imm(&mut w, 12, 12, 8);
    a64_b_to(&mut w, imp_m_lp);
    patch_cbz_here(&mut w, imp_m_dn, 12);
    a64_add(&mut w, 24, 24, 25);
    a64_b_to(&mut w, imp_p1_lp);
    patch_bcond_here(&mut w, imp_p1_dn);

    // Pass 2: Fixup slab-internal pointers & FrozenBuffer self-interior pointers
    a64_add_imm(&mut w, 21, 19, 80); // slab_min
    a64_add_imm(&mut w, 24, 19, 64); // cur_rec
    let imp_p2_lp = w.len();
    a64_cmp(&mut w, 24, 20);
    let imp_p2_dn = a64_bcond_placeholder(&mut w, 2);
    a64_ldr(&mut w, 25, 24, 0); // sz
    a64_ldr(&mut w, 26, 24, 8); // new_user
    a64_add_imm(&mut w, 10, 24, 16); // slab_user
    a64_ldr(&mut w, 9, 26, 0); // hdr
    a64_cmp_imm(&mut w, 9, PTR_FREE_FROZEN_HEADER as u32);
    let imp_is_pf_fb = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_FROZEN_HEADER as u32);
    let imp_nfb = a64_bcond_placeholder(&mut w, 1);
    patch_bcond_here(&mut w, imp_is_pf_fb);
    a64_add_imm(&mut w, 11, 26, 24);
    a64_str(&mut w, 11, 26, 16);
    patch_bcond_here(&mut w, imp_nfb);
    a64_cmp_imm(&mut w, 9, STRING_HEADER as u32);
    let imp_pf1 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, BIGINT_HEADER as u32);
    let imp_pf2 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, PTR_FREE_BUF_HEADER as u32);
    let imp_pf3 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, PTR_FREE_FROZEN_HEADER as u32);
    let imp_pf_fb = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_FROZEN_HEADER as u32);
    let imp_rfb = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, CLOSURE_HEADER as u32);
    let imp_not_clo = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 10, 26, 8);
    a64_cmp_imm(&mut w, 10, 1);
    let imp_pf4 = a64_bcond_placeholder(&mut w, 0);
    let imp_clo = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, imp_not_clo);
    a64_cmp_imm(&mut w, 9, RECORD_HEADER as u32);
    let imp_rec = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, SUM_HEADER as u32);
    let imp_sum = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, ANY_BOX_HEADER as u32);
    let imp_any = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_BUF_HEADER as u32);
    let imp_rb = a64_bcond_placeholder(&mut w, 0);
    a64_add_imm(&mut w, 27, 26, 8);
    a64_sub_imm(&mut w, 28, 25, 16);
    a64_add(&mut w, 28, 26, 28);
    let imp_r1 = a64_b_placeholder(&mut w);
    // Bitmap-precise RECORD / SUM & CLOSURE fixup (preserves x19..x26!)
    patch_bcond_here(&mut w, imp_rec);
    a64_add_imm(&mut w, 27, 26, 16); // fields_base
    a64_ldr(&mut w, 28, 26, 8); // rem
    let imp_bm_ready = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, imp_sum);
    patch_b_here(&mut w, imp_clo);
    a64_add_imm(&mut w, 27, 26, 24);
    a64_ldr(&mut w, 28, 26, 8);
    a64_sub_imm(&mut w, 28, 28, 1);
    patch_b_here(&mut w, imp_bm_ready);
    a64_mov_imm64(&mut w, 10, 0); // bwords
    let imp_bw_lp = w.len();
    a64_sub(&mut w, 11, 28, 10);
    a64_lsl_imm(&mut w, 12, 10, 6);
    a64_cmp(&mut w, 11, 12);
    let imp_bw_dn = a64_bcond_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 10, 10, 1);
    a64_b_to(&mut w, imp_bw_lp);
    patch_bcond_here(&mut w, imp_bw_dn);
    a64_mov(&mut w, 28, 11); // n
    a64_lsl_imm(&mut w, 9, 28, 3);
    a64_add(&mut w, 13, 27, 9); // bitmap_ptr
    a64_mov_imm64(&mut w, 14, 0); // idx
    let imp_bm_lp = w.len();
    a64_cmp(&mut w, 14, 28);
    let imp_bm_dn = a64_bcond_placeholder(&mut w, 2);
    a64_lsr_imm(&mut w, 10, 14, 6);
    a64_lsl_imm(&mut w, 10, 10, 3);
    a64_add(&mut w, 10, 13, 10);
    a64_ldr(&mut w, 10, 10, 0);
    a64_mov_imm64(&mut w, 11, 63);
    a64_and(&mut w, 11, 14, 11);
    w.push(0x9AC0_2400 | (11 << 16) | (10 << 5) | 10);
    a64_mov_imm64(&mut w, 11, 1);
    a64_and(&mut w, 10, 10, 11);
    let imp_bm_sk1 = a64_cbz_placeholder(&mut w, 10);
    a64_lsl_imm(&mut w, 15, 14, 3);
    a64_add(&mut w, 15, 27, 15); // slot ptr
    a64_ldr(&mut w, 10, 15, 0);
    a64_mov_imm64(&mut w, 11, 15);
    a64_and(&mut w, 11, 10, 11);
    let imp_bm_sk2 = a64_cbnz_placeholder(&mut w, 11);
    a64_cmp(&mut w, 10, 21); // >= slab_min
    let imp_bm_sk3 = a64_bcond_placeholder(&mut w, 3);
    a64_cmp(&mut w, 10, 20); // < slab_end
    let imp_bm_sk4 = a64_bcond_placeholder(&mut w, 2);
    a64_sub_imm(&mut w, 11, 10, 8);
    a64_ldr(&mut w, 12, 11, 0);
    a64_str(&mut w, 12, 15, 0);
    patch_cbz_here(&mut w, imp_bm_sk1, 10);
    patch_cbnz_here(&mut w, imp_bm_sk2, 11);
    patch_bcond_here(&mut w, imp_bm_sk3);
    patch_bcond_here(&mut w, imp_bm_sk4);
    a64_add_imm(&mut w, 14, 14, 1);
    a64_b_to(&mut w, imp_bm_lp);
    patch_bcond_here(&mut w, imp_any);
    a64_ldr(&mut w, 10, 26, 8);
    a64_cmp_imm(&mut w, 10, 15);
    let imp_any_sc1 = a64_bcond_placeholder(&mut w, 9);
    a64_cmp_imm(&mut w, 10, 18);
    let imp_any_sc2 = a64_bcond_placeholder(&mut w, 0);
    a64_sub_imm(&mut w, 10, 10, 36);
    a64_cmp_imm(&mut w, 10, 3);
    let imp_any_sc3 = a64_bcond_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 27, 26, 16);
    a64_add_imm(&mut w, 28, 26, 24);
    let imp_r2 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, imp_rfb);
    a64_add_imm(&mut w, 27, 26, 24);
    a64_ldr(&mut w, 28, 26, 8);
    a64_lsl_imm(&mut w, 28, 28, 3);
    a64_add(&mut w, 28, 27, 28);
    let imp_r3 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, imp_rb);
    a64_add_imm(&mut w, 27, 26, 16);
    a64_ldr(&mut w, 28, 26, 8);
    a64_lsl_imm(&mut w, 28, 28, 3);
    a64_add(&mut w, 28, 27, 28);
    patch_b_here(&mut w, imp_r1);
    patch_b_here(&mut w, imp_r2);
    patch_b_here(&mut w, imp_r3);
    let imp_sl_lp = w.len();
    a64_cmp(&mut w, 27, 28);
    let imp_sl_dn = a64_bcond_placeholder(&mut w, 2);
    a64_ldr(&mut w, 10, 27, 0);
    a64_mov_imm64(&mut w, 11, 15);
    a64_and(&mut w, 11, 10, 11);
    let imp_sn1 = a64_cbnz_placeholder(&mut w, 11);
    a64_cmp(&mut w, 10, 21);
    let imp_sn2 = a64_bcond_placeholder(&mut w, 3);
    a64_cmp(&mut w, 10, 20);
    let imp_sn3 = a64_bcond_placeholder(&mut w, 2);
    a64_sub_imm(&mut w, 11, 10, 8);
    a64_ldr(&mut w, 12, 11, 0);
    a64_str(&mut w, 12, 27, 0);
    patch_cbnz_here(&mut w, imp_sn1, 11);
    patch_bcond_here(&mut w, imp_sn2);
    patch_bcond_here(&mut w, imp_sn3);
    a64_add_imm(&mut w, 27, 27, 8);
    a64_b_to(&mut w, imp_sl_lp);
    patch_bcond_here(&mut w, imp_bm_dn);
    patch_bcond_here(&mut w, imp_sl_dn);
    // Sticky-Immix write barrier for Pass 2: if a mid-Pass-1 GC matured `obj` (x26) while later
    // Pass 1 objects started young, record mature `obj` in BSS_REMSET so minor GC scans its children.
    a64_abs_load(&mut w, 11, BSS_GC_EPOCH);
    let imp_wb_d1 = a64_cbz_placeholder(&mut w, 11);
    a64_sub_imm(&mut w, 12, 26, 8);
    a64_ldr(&mut w, 12, 12, 0); // [obj - 8]
    a64_lsr_imm(&mut w, 13, 12, 32);
    a64_mov_imm64(&mut w, 14, GC_MAGIC_HI);
    a64_cmp(&mut w, 13, 14);
    let imp_wb_d2 = a64_bcond_placeholder(&mut w, 1); // b.ne
    a64_mov_imm64(&mut w, 14, 0xFFFF_FFFF);
    a64_and(&mut w, 13, 12, 14);
    a64_cmp(&mut w, 13, 11);
    let imp_wb_d3 = a64_bcond_placeholder(&mut w, 1); // b.ne (young -> skip)
    a64_sub_imm(&mut w, 10, 26, 16);
    a64_ldr(&mut w, 12, 10, 0);
    a64_mov_imm64(&mut w, 14, 1u64 << 61);
    a64_and(&mut w, 13, 12, 14);
    let imp_wb_d4 = a64_cbnz_placeholder(&mut w, 13); // already remembered
    a64_abs_load(&mut w, 13, BSS_REMSET_COUNT);
    a64_mov_imm64(&mut w, 15, REMSET_CAPACITY as u64);
    a64_cmp(&mut w, 13, 15);
    let imp_wb_ov = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_orr(&mut w, 12, 12, 14);
    a64_str(&mut w, 12, 10, 0);
    a64_abs_lea(&mut w, 14, BSS_REMSET);
    a64_lsl_imm(&mut w, 15, 13, 3);
    a64_add(&mut w, 14, 14, 15);
    a64_str(&mut w, 26, 14, 0);
    a64_add_imm(&mut w, 13, 13, 1);
    a64_abs_store(&mut w, BSS_REMSET_COUNT, 13, 14);
    let imp_wb_d5 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, imp_wb_ov);
    a64_mov_imm64(&mut w, 13, 1);
    a64_abs_store(&mut w, BSS_REMSET_OVERFLOW, 13, 14);
    patch_cbz_here(&mut w, imp_wb_d1, 11);
    patch_bcond_here(&mut w, imp_wb_d2);
    patch_bcond_here(&mut w, imp_wb_d3);
    patch_cbnz_here(&mut w, imp_wb_d4, 13);
    patch_b_here(&mut w, imp_wb_d5);
    patch_bcond_here(&mut w, imp_pf1);
    patch_bcond_here(&mut w, imp_pf2);
    patch_bcond_here(&mut w, imp_pf3);
    patch_bcond_here(&mut w, imp_pf_fb);
    patch_bcond_here(&mut w, imp_pf4);
    patch_bcond_here(&mut w, imp_any_sc1);
    patch_bcond_here(&mut w, imp_any_sc2);
    patch_bcond_here(&mut w, imp_any_sc3);
    a64_add(&mut w, 24, 24, 25);
    a64_b_to(&mut w, imp_p2_lp);
    patch_bcond_here(&mut w, imp_p2_dn);

    a64_ldr(&mut w, 24, 19, 72); // root_new
    a64_mov(&mut w, 0, 19);
    a64_ldr(&mut w, 1, 19, 8); // slab_os_size
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov(&mut w, 0, 24);
    patch_b_here(&mut w, imp_bad_magic);
    a64_ldp_post(&mut w, 27, 28);
    a64_ldp_post(&mut w, 25, 26);
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // -------------------------------------------------------------------------
    // 1b. Sticky-Immix Generational + Opportunistic-Evacuating GC `gc_collect()`
    //     Helper `gc_mark_candidate`: x0=cand, x1=pin(0/1), x19=cur_epoch,
    //     x20=mark_stack, x21=mark_sp, x22=heap_base. Clobbers x0, x1, x9..x15 ONLY.
    // -------------------------------------------------------------------------
    let gc_mark_nopin_word = w.len();
    a64_mov_imm64(&mut w, 1, 0);
    let mc_to_common = a64_b_placeholder(&mut w);

    let gc_mark_word = w.len();
    a64_mov_imm64(&mut w, 1, 1);
    patch_b_here(&mut w, mc_to_common);
    // Must be non-zero and 16-byte aligned
    let mc_z = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, 15);
    a64_and(&mut w, 9, 0, 9);
    let mc_unaligned = a64_cbnz_placeholder(&mut w, 9);
    a64_sub(&mut w, 9, 0, 22); // offset = cand - heap_base
    a64_cmp_imm(&mut w, 9, 16);
    let mc_chk_lg1 = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_abs_load(&mut w, 10, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 10, 10, 7);
    a64_cmp(&mut w, 9, 10);
    let mc_chk_lg2 = a64_bcond_placeholder(&mut w, 2); // b.hs
    // In Immix space: raw = x0 - 16 -> x11
    a64_sub_imm(&mut w, 11, 0, 16);
    a64_ldr(&mut w, 12, 11, 8); // [raw+8] = magic<<32 | epoch
    a64_lsr_imm(&mut w, 13, 12, 32);
    a64_mov_imm64(&mut w, 14, GC_MAGIC_HI);
    a64_cmp(&mut w, 13, 14);
    let mc_bad_magic = a64_bcond_placeholder(&mut w, 1); // b.ne
    // Pin target block if x1 != 0 (MUST happen even if already marked!)
    let mc_no_pin = a64_cbz_placeholder(&mut w, 1);
    a64_sub_imm(&mut w, 13, 9, 16);
    a64_lsr_imm(&mut w, 13, 13, 15); // block_idx
    a64_abs_load(&mut w, 14, BSS_BLOCK_META);
    a64_ldrb_reg(&mut w, 15, 14, 13);
    a64_mov_imm64(&mut w, 10, 2);
    a64_orr(&mut w, 15, 15, 10);
    a64_strb_reg(&mut w, 15, 14, 13);
    patch_cbz_here(&mut w, mc_no_pin, 1);
    a64_mov_imm64(&mut w, 14, 0xFFFF_FFFF);
    a64_and(&mut w, 13, 12, 14); // old epoch
    a64_cmp(&mut w, 13, 19);
    let mc_already = a64_bcond_placeholder(&mut w, 0); // b.eq
    // Write new header word: (GC_MAGIC_HI << 32) | x19
    a64_mov_imm64(&mut w, 14, GC_MAGIC_HI << 32);
    w.push(0xAA13_01CE); // orr x14, x14, x19
    a64_str(&mut w, 14, 11, 8);
    a64_ldr32(&mut w, 12, 11, 0); // clean 32-bit total_size (masks hash/dirty/gray bits)
    a64_abs_load(&mut w, 13, BSS_HEAP_LIVE_BYTES);
    a64_add(&mut w, 13, 13, 12);
    a64_abs_store(&mut w, BSS_HEAP_LIVE_BYTES, 13, 14);
    // Mark spanned 128-byte lines: x9=(cand-16-base)>>7 .. x10=(cand-16+total-1-base)>>7
    a64_sub_imm(&mut w, 9, 9, 16);
    a64_add(&mut w, 10, 9, 12);
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_lsr_imm(&mut w, 9, 9, 7);
    a64_lsr_imm(&mut w, 10, 10, 7);
    a64_abs_load(&mut w, 13, BSS_LINE_MARKS);
    a64_mov_imm64(&mut w, 14, 1);
    let mc_ll = w.len();
    a64_cmp(&mut w, 9, 10);
    let mc_ld = a64_bcond_placeholder(&mut w, 8); // b.hi
    w.push(0x3829_69AE); // strb w14, [x13, x9]
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, mc_ll);
    patch_bcond_here(&mut w, mc_ld);
    let mc_push_work = w.len();
    a64_abs_load(&mut w, 14, BSS_ISO_MARK_STACK_CAP);
    a64_cmp(&mut w, 21, 14);
    let mc_full = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsl_imm(&mut w, 14, 21, 3);
    a64_add(&mut w, 14, 20, 14);
    a64_str(&mut w, 0, 14, 0);
    a64_add_imm(&mut w, 21, 21, 1);
    let mc_done_jmp = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, mc_full);
    // Set GRAY bit 63 in [x0 - 16] and BSS_MARK_OVERFLOW = 1 for rescan after worklist drain
    a64_sub_imm(&mut w, 13, 0, 16);
    a64_ldr(&mut w, 14, 13, 0);
    a64_mov_imm64(&mut w, 15, 1u64 << 63);
    a64_orr(&mut w, 14, 14, 15);
    a64_str(&mut w, 14, 13, 0);
    a64_mov_imm64(&mut w, 15, 1);
    a64_abs_store(&mut w, BSS_MARK_OVERFLOW, 15, 14);
    a64_abs_store(&mut w, BSS_GC_EVAC_ACTIVE, 31, 14);
    let mc_ret = w.len();
    patch_cbz(&mut w, mc_z, 0, mc_ret);
    patch_cbnz(&mut w, mc_unaligned, 9, mc_ret);
    patch_bcond(&mut w, mc_bad_magic, mc_ret);
    patch_bcond(&mut w, mc_already, mc_ret);
    patch_b(&mut w, mc_done_jmp, mc_ret);
    a64_ret(&mut w);

    // Check large-object list
    patch_bcond_here(&mut w, mc_chk_lg1);
    patch_bcond_here(&mut w, mc_chk_lg2);
    a64_abs_load(&mut w, 9, BSS_LARGE_LIST);
    let mc_lg_loop = w.len();
    let mc_lg_miss = a64_cbz_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 10, 9, 32);
    a64_cmp(&mut w, 10, 0);
    let mc_lg_hit = a64_bcond_placeholder(&mut w, 0); // b.eq
    a64_ldr(&mut w, 9, 9, 0);
    a64_b_to(&mut w, mc_lg_loop);
    patch_cbz_here(&mut w, mc_lg_miss, 9);
    a64_ret(&mut w);
    patch_bcond_here(&mut w, mc_lg_hit);
    a64_ldr(&mut w, 12, 9, 24); // [user-8]
    a64_mov_imm64(&mut w, 14, 0xFFFF_FFFF);
    a64_and(&mut w, 13, 12, 14);
    a64_cmp(&mut w, 13, 19);
    let mc_lg_marked = a64_bcond_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 14, GC_MAGIC_HI << 32);
    w.push(0xAA13_01CE); // orr x14, x14, x19
    a64_str(&mut w, 14, 9, 24);
    a64_ldr32(&mut w, 12, 9, 16); // clean 32-bit total_size
    a64_abs_load(&mut w, 13, BSS_HEAP_LIVE_BYTES);
    a64_add(&mut w, 13, 13, 12);
    a64_abs_store(&mut w, BSS_HEAP_LIVE_BYTES, 13, 14);
    a64_b_to(&mut w, mc_push_work);
    patch_bcond_here(&mut w, mc_lg_marked);
    a64_ret(&mut w);

    // `gc_collect()`
    let gc_collect_word = w.len();
    // Patch bl gc_collect inside bump_alloc slow path
    {
        let delta = gc_collect_word as i64 - gc_collect_call_word as i64;
        w[gc_collect_call_word] = 0x9400_0000 | ((delta as u32) & 0x03FF_FFFF);
    }
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_stp_pre(&mut w, 25, 26);
    a64_stp_pre(&mut w, 27, 28);
    // 1. Sticky-Immix mode selection (`x0`: 0 = auto sticky minor if eligible, 1 = force major)
    a64_abs_load(&mut w, 20, BSS_MARK_STACK);
    a64_mov_imm64(&mut w, 21, 0);
    a64_abs_store(&mut w, BSS_MARK_OVERFLOW, 31, 9);
    a64_abs_load(&mut w, 22, BSS_HEAP_BASE);
    let do_major1 = a64_cbnz_placeholder(&mut w, 0);
    a64_abs_load(&mut w, 19, BSS_GC_EPOCH);
    let do_major2 = a64_cbz_placeholder(&mut w, 19);
    a64_abs_load(&mut w, 9, BSS_REMSET_OVERFLOW);
    let do_major3 = a64_cbnz_placeholder(&mut w, 9);
    a64_abs_load(&mut w, 9, BSS_MINOR_COUNT);
    a64_cmp_imm(&mut w, 9, 4);
    let do_major4 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_abs_load(&mut w, 9, BSS_HEAP_LIVE_BYTES);
    a64_abs_load(&mut w, 10, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 10, 10, 6); // (limit_lines * 128) / 2
    a64_cmp(&mut w, 9, 10);
    let do_major5 = a64_bcond_placeholder(&mut w, 2); // b.hs

    // --- MINOR (STICKY) GC PATH ---
    a64_abs_store(&mut w, BSS_GC_EVAC_ACTIVE, 31, 9);
    a64_abs_store(&mut w, BSS_REF_BUF_COUNT, 31, 9);
    a64_abs_load(&mut w, 9, BSS_MINOR_COUNT);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_MINOR_COUNT, 9, 10);
    a64_abs_load(&mut w, 9, BSS_REMSET_COUNT);
    a64_abs_lea(&mut w, 10, BSS_REMSET);
    a64_mov_imm64(&mut w, 11, 0);
    a64_abs_load(&mut w, 14, BSS_ISO_MARK_STACK_CAP);
    let rs_loop = w.len();
    a64_cmp(&mut w, 11, 9);
    let rs_done = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 12, 11, 3);
    a64_add(&mut w, 12, 10, 12);
    a64_ldr(&mut w, 13, 12, 0); // owner
    // Clear bit 61 (OBJ_REMEMBERED_BIT) in `[owner - 16]`
    a64_sub_imm(&mut w, 15, 13, 16);
    a64_ldr(&mut w, 16, 15, 0);
    a64_mov_imm64(&mut w, 17, !(1u64 << 61));
    a64_and(&mut w, 16, 16, 17);
    a64_str(&mut w, 16, 15, 0);
    a64_cmp(&mut w, 21, 14);
    let rs_full = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 15, 21, 3);
    a64_add(&mut w, 15, 20, 15);
    a64_str(&mut w, 13, 15, 0);
    a64_add_imm(&mut w, 21, 21, 1);
    patch_bcond_here(&mut w, rs_full);
    a64_add_imm(&mut w, 11, 11, 1);
    a64_b_to(&mut w, rs_loop);
    patch_bcond_here(&mut w, rs_done);
    let mode_ready = a64_b_placeholder(&mut w);

    // --- MAJOR (FULL) GC PATH ---
    patch_cbnz_here(&mut w, do_major1, 0);
    patch_cbz_here(&mut w, do_major2, 19);
    patch_cbnz_here(&mut w, do_major3, 9);
    patch_bcond_here(&mut w, do_major4);
    patch_bcond_here(&mut w, do_major5);
    // Clear bit 61 (OBJ_REMEMBERED_BIT) on all currently remembered objects before marking/evacuating.
    a64_abs_load(&mut w, 9, BSS_REMSET_COUNT);
    a64_abs_lea(&mut w, 10, BSS_REMSET);
    a64_mov_imm64(&mut w, 11, 0);
    a64_mov_imm64(&mut w, 17, !(1u64 << 61));
    let maj_rs_loop = w.len();
    a64_cmp(&mut w, 11, 9);
    let maj_rs_done = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 12, 11, 3);
    a64_add(&mut w, 12, 10, 12);
    a64_ldr(&mut w, 13, 12, 0);
    a64_sub_imm(&mut w, 15, 13, 16);
    a64_ldr(&mut w, 16, 15, 0);
    a64_and(&mut w, 16, 16, 17);
    a64_str(&mut w, 16, 15, 0);
    a64_add_imm(&mut w, 11, 11, 1);
    a64_b_to(&mut w, maj_rs_loop);
    patch_bcond_here(&mut w, maj_rs_done);
    a64_abs_load(&mut w, 19, BSS_GC_EPOCH);
    a64_add_imm(&mut w, 19, 19, 1);
    a64_abs_store(&mut w, BSS_GC_EPOCH, 19, 9);
    a64_abs_store(&mut w, BSS_MINOR_COUNT, 31, 9);
    a64_abs_store(&mut w, BSS_REMSET_OVERFLOW, 31, 9);
    a64_abs_store(&mut w, BSS_HEAP_LIVE_BYTES, 31, 9);
    a64_abs_store(&mut w, BSS_REF_BUF_COUNT, 31, 9);
    a64_mov_imm64(&mut w, 9, 1);
    a64_abs_store(&mut w, BSS_GC_EVAC_ACTIVE, 9, 10);
    a64_abs_load(&mut w, 9, BSS_LINE_MARKS);
    a64_abs_load(&mut w, 10, BSS_IMMIX_LIMIT_LINE);
    let lm_loop = w.len();
    a64_str(&mut w, 31, 9, 0);
    a64_add_imm(&mut w, 9, 9, 8);
    a64_sub_imm(&mut w, 10, 10, 8);
    a64_cbnz_to(&mut w, 10, lm_loop);
    // Zero active prefix of BLOCK_META (limit_lines >> 8 bytes)
    a64_abs_load(&mut w, 9, BSS_BLOCK_META);
    a64_abs_load(&mut w, 10, BSS_IMMIX_LIMIT_LINE);
    a64_lsr_imm(&mut w, 10, 10, 8);
    let bm_loop = w.len();
    w.push(0x3900_013F); // strb wzr, [x9]
    a64_add_imm(&mut w, 9, 9, 1);
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_cbnz_to(&mut w, 10, bm_loop);
    let mode_ready_w = w.len();
    patch_b(&mut w, mode_ready, mode_ready_w);

    // Helper: scan range [x23 .. x24)
    let emit_a64_scan_range = |w: &mut Vec<u32>| {
        let lp = w.len();
        a64_cmp(w, 23, 24);
        let done = a64_bcond_placeholder(w, 2); // b.hs
        a64_ldr(w, 0, 23, 0);
        a64_bl_to(w, gc_mark_word);
        a64_add_imm(w, 23, 23, 8);
        a64_b_to(w, lp);
        patch_bcond_here(w, done);
    };

    // 4a. Scan native stack [sp .. BSS_STACK_TOP)
    a64_mov_from_sp(&mut w, 23);
    a64_abs_load(&mut w, 24, BSS_STACK_TOP);
    emit_a64_scan_range(&mut w);

    // 4b. Scan Henderson shadow stack (BSS_SHADOW_TOP)
    a64_abs_load(&mut w, 25, BSS_SHADOW_TOP);
    let sh_loop = w.len();
    let sh_done = a64_cbz_placeholder(&mut w, 25);
    a64_ldr(&mut w, 26, 25, 16); // bitmap ptr
    let sh_next = a64_cbz_placeholder(&mut w, 26);
    a64_ldr(&mut w, 27, 25, 8); // count
    a64_mov_imm64(&mut w, 28, 0); // idx
    let sh_sl = w.len();
    a64_cmp(&mut w, 28, 27);
    let sh_sd = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsr_imm(&mut w, 9, 28, 6); // word_idx
    a64_lsl_imm(&mut w, 9, 9, 3);
    a64_add(&mut w, 9, 26, 9);
    a64_ldr(&mut w, 10, 9, 0); // bitmap word
    a64_mov_imm64(&mut w, 11, 63);
    a64_and(&mut w, 11, 28, 11); // bit_idx
    // lsr x10, x10, x11 -> 0x9AC0_2400 | (rm<<16) | (rn<<5) | rd
    w.push(0x9AC0_2400 | (11 << 16) | (10 << 5) | 10);
    a64_mov_imm64(&mut w, 11, 1);
    a64_and(&mut w, 10, 10, 11);
    let sh_dead = a64_cbz_placeholder(&mut w, 10);
    a64_lsl_imm(&mut w, 9, 28, 3);
    a64_add(&mut w, 9, 25, 9);
    a64_ldr(&mut w, 0, 9, 24);
    a64_bl_to(&mut w, gc_mark_word);
    patch_cbz_here(&mut w, sh_dead, 10);
    a64_add_imm(&mut w, 28, 28, 1);
    a64_b_to(&mut w, sh_sl);
    patch_bcond_here(&mut w, sh_sd);
    patch_cbz_here(&mut w, sh_next, 26);
    a64_ldr(&mut w, 25, 25, 0);
    a64_b_to(&mut w, sh_loop);
    patch_cbz_here(&mut w, sh_done, 25);

    // 4c. Scan isolate globals: main scans BSS_GLOBALS; workers scan private tpidr_el0 + 65536!
    a64_abs_load(&mut w, 9, BSS_ISO_IS_WORKER);
    let gc_worker_globals = a64_cbnz_placeholder(&mut w, 9);
    a64_mov_imm64(&mut w, 23, BSS_GLOBALS);
    let gc_glob_go = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, gc_worker_globals, 9);
    a64_worker_globals_lea(&mut w, 23);
    patch_b_here(&mut w, gc_glob_go);
    a64_mov_imm64(&mut w, 24, 8192 * 8);
    a64_add(&mut w, 24, 23, 24);
    emit_a64_scan_range(&mut w);

    // 4c2. Scan per-isolate FLJX dynamic global tables (`BSS_FLJX_GLOBALS_LIST`)
    a64_abs_load(&mut w, 25, BSS_FLJX_GLOBALS_LIST);
    let gc_fljx_g_lp = w.len();
    let gc_fljx_g_dn = a64_cbz_placeholder(&mut w, 25);
    a64_add_imm(&mut w, 23, 25, 24);
    a64_ldr(&mut w, 24, 25, 16); // count
    a64_lsl_imm(&mut w, 24, 24, 3);
    a64_add(&mut w, 24, 23, 24);
    emit_a64_scan_range(&mut w);
    a64_ldr(&mut w, 25, 25, 0); // next
    a64_b_to(&mut w, gc_fljx_g_lp);
    patch_cbz_here(&mut w, gc_fljx_g_dn, 25);

    // 4d. Scan BSS_HANDLERS (BSS_HANDLER_SP * 256B)
    a64_abs_lea(&mut w, 23, BSS_HANDLERS);
    a64_abs_load(&mut w, 24, BSS_HANDLER_SP);
    a64_lsl_imm(&mut w, 24, 24, 8);
    a64_add(&mut w, 24, 23, 24);
    emit_a64_scan_range(&mut w);

    // 4e. Scan BSS_EXTENTS (BSS_EXTENT_SP * 32B)
    a64_abs_lea(&mut w, 23, BSS_EXTENTS);
    a64_abs_load(&mut w, 24, BSS_EXTENT_SP);
    a64_lsl_imm(&mut w, 24, 24, 5);
    a64_add(&mut w, 24, 23, 24);
    emit_a64_scan_range(&mut w);

    // 4f. Scan BSS_CONTS (BSS_CONT_COUNT * 256B)
    a64_abs_lea(&mut w, 23, BSS_CONTS);
    a64_abs_load(&mut w, 24, BSS_CONT_COUNT);
    a64_lsl_imm(&mut w, 24, 24, 8);
    a64_add(&mut w, 24, 23, 24);
    emit_a64_scan_range(&mut w);

    // 4f2. Scan BSS_CONT_SNAPS (BSS_CONT_COUNT * 16B: extent & handler snapshots)
    a64_abs_lea(&mut w, 23, BSS_CONT_SNAPS);
    a64_abs_load(&mut w, 24, BSS_CONT_COUNT);
    a64_lsl_imm(&mut w, 24, 24, 4);
    a64_add(&mut w, 24, 23, 24);
    emit_a64_scan_range(&mut w);

    // 4g. Pin active spawned worker thread closures (prevents UAF & evacuation on detached/running isolates!)
    a64_abs_load(&mut w, 23, BSS_ACTIVE_CTXS);
    let ctx_scan_lp = w.len();
    let ctx_scan_dn = a64_cbz_placeholder(&mut w, 23);
    a64_add_imm(&mut w, 10, 23, 16);
    w.push(0xC8DF_FD49); // ldar x9, [x10] (ctx.done)
    let ctx_scan_sk = a64_cbnz_placeholder(&mut w, 9);
    a64_ldr(&mut w, 0, 23, 0); // ctx.closure
    a64_bl_to(&mut w, gc_mark_word);
    patch_cbnz_here(&mut w, ctx_scan_sk, 9);
    a64_ldr(&mut w, 23, 23, 48); // ctx.next_active
    a64_b_to(&mut w, ctx_scan_lp);
    patch_cbz_here(&mut w, ctx_scan_dn, 23);

    // 5. Drain DFS Mark Worklist (Pass 1)
    let wk_loop = w.len();
    let wk_done = a64_cbz_placeholder(&mut w, 21);
    a64_sub_imm(&mut w, 21, 21, 1);
    a64_lsl_imm(&mut w, 9, 21, 3);
    a64_add(&mut w, 9, 20, 9);
    a64_ldr(&mut w, 25, 9, 0); // x25 = obj
    a64_ldr(&mut w, 9, 25, 0); // header tag
    a64_cmp_imm(&mut w, 9, STRING_HEADER as u32);
    let pf1 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, BIGINT_HEADER as u32);
    let pf2 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, PTR_FREE_BUF_HEADER as u32);
    let pf3 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_BUF_HEADER as u32);
    let is_ref_buf = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, RECORD_HEADER as u32);
    let is_rec_hdr = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, SUM_HEADER as u32);
    let is_sum_hdr = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, CLOSURE_HEADER as u32);
    let is_clo_hdr = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, ANY_BOX_HEADER as u32);
    let is_any_hdr = a64_bcond_placeholder(&mut w, 0);
    // Pin own Immix block for header == 0 or FrozenBuffer (self-interior data_ptr at +16)
    let pin_own1 = a64_cbz_placeholder(&mut w, 9);
    a64_cmp_imm(&mut w, 9, PTR_FREE_FROZEN_HEADER as u32);
    let pin_own2 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_FROZEN_HEADER as u32);
    let hdr_nz = a64_bcond_placeholder(&mut w, 1);
    patch_cbz_here(&mut w, pin_own1, 9);
    patch_bcond_here(&mut w, pin_own2);
    a64_sub(&mut w, 10, 25, 22);
    a64_cmp_imm(&mut w, 10, 16);
    let h0_skip1 = a64_bcond_placeholder(&mut w, 3);
    a64_abs_load(&mut w, 11, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 11, 11, 7);
    a64_cmp(&mut w, 10, 11);
    let h0_skip2 = a64_bcond_placeholder(&mut w, 2);
    a64_sub_imm(&mut w, 10, 10, 16);
    a64_lsr_imm(&mut w, 10, 10, 15);
    a64_abs_load(&mut w, 11, BSS_BLOCK_META);
    a64_ldrb_reg(&mut w, 12, 11, 10);
    a64_mov_imm64(&mut w, 13, 2);
    a64_orr(&mut w, 12, 12, 13);
    a64_strb_reg(&mut w, 12, 11, 10);
    patch_bcond_here(&mut w, h0_skip1);
    patch_bcond_here(&mut w, h0_skip2);
    a64_cmp_imm(&mut w, 9, PTR_FREE_FROZEN_HEADER as u32);
    let pf4 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, REF_FROZEN_HEADER as u32);
    let not_ref_fb = a64_bcond_placeholder(&mut w, 1);
    a64_add_imm(&mut w, 23, 25, 24);
    a64_ldr(&mut w, 24, 25, 8);
    a64_lsl_imm(&mut w, 24, 24, 3);
    a64_add(&mut w, 24, 23, 24);
    emit_a64_scan_range(&mut w);
    let wk_next3 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, not_ref_fb);
    patch_bcond_here(&mut w, hdr_nz);
    a64_sub_imm(&mut w, 9, 25, 16);
    a64_ldr32(&mut w, 24, 9, 0); // clean 32-bit total_size
    a64_sub_imm(&mut w, 24, 24, 16); // user_size
    a64_add_imm(&mut w, 23, 25, 8);
    a64_add(&mut w, 24, 25, 24);
    emit_a64_scan_range(&mut w);
    let wk_next = a64_b_placeholder(&mut w);

    patch_bcond_here(&mut w, is_any_hdr);
    a64_ldr(&mut w, 10, 25, 8);
    a64_cmp_imm(&mut w, 10, 15);
    let any_sc1 = a64_bcond_placeholder(&mut w, 9);
    a64_cmp_imm(&mut w, 10, 18);
    let any_sc2 = a64_bcond_placeholder(&mut w, 0);
    a64_sub_imm(&mut w, 10, 10, 36);
    a64_cmp_imm(&mut w, 10, 3);
    let any_sc3 = a64_bcond_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 23, 25, 16);
    a64_add_imm(&mut w, 24, 25, 24);
    emit_a64_scan_range(&mut w);
    let wk_next4 = a64_b_placeholder(&mut w);

    // Bitmap-precise tracing for RECORD (fields @ +16), SUM / CLOSURE (prefix @ +16, fields @ +24)
    patch_bcond_here(&mut w, is_rec_hdr);
    a64_add_imm(&mut w, 23, 25, 16); // fields_base
    a64_ldr(&mut w, 24, 25, 8);      // rem = var_len
    let bm_hdr_ready = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, is_sum_hdr);
    patch_bcond_here(&mut w, is_clo_hdr);
    a64_add_imm(&mut w, 23, 25, 24);
    a64_ldr(&mut w, 24, 25, 8);
    a64_sub_imm(&mut w, 24, 24, 1);  // rem = var_len - 1
    patch_b_here(&mut w, bm_hdr_ready);
    a64_mov_imm64(&mut w, 9, 0); // bwords = 0
    let bm_bw_lp = w.len();
    a64_sub(&mut w, 10, 24, 9);  // rem - bwords
    a64_lsl_imm(&mut w, 11, 9, 6); // bwords * 64
    a64_cmp(&mut w, 10, 11);
    let bm_bw_dn = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, bm_bw_lp);
    patch_bcond_here(&mut w, bm_bw_dn);
    a64_mov(&mut w, 24, 10);       // x24 = n
    a64_lsl_imm(&mut w, 26, 24, 3);
    a64_add(&mut w, 26, 23, 26);   // x26 = bitmap_ptr
    a64_mov_imm64(&mut w, 27, 0);  // x27 = idx
    let bm_fl_lp = w.len();
    a64_cmp(&mut w, 27, 24);
    let bm_fl_dn = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsr_imm(&mut w, 9, 27, 6); // idx >> 6
    a64_lsl_imm(&mut w, 9, 9, 3);
    a64_add(&mut w, 9, 26, 9);
    a64_ldr(&mut w, 10, 9, 0);     // bitmap word
    a64_mov_imm64(&mut w, 11, 63);
    a64_and(&mut w, 11, 27, 11);   // idx & 63
    w.push(0x9ACB_254A);           // lsr x10, x10, x11
    a64_mov_imm64(&mut w, 12, 1);
    a64_and(&mut w, 10, 10, 12);
    let bm_skip_sc = a64_cbz_placeholder(&mut w, 10);
    a64_lsl_imm(&mut w, 9, 27, 3);
    a64_add(&mut w, 9, 23, 9);
    a64_ldr(&mut w, 0, 9, 0);
    a64_bl_to(&mut w, gc_mark_word);
    patch_cbz_here(&mut w, bm_skip_sc, 10);
    a64_add_imm(&mut w, 27, 27, 1);
    a64_b_to(&mut w, bm_fl_lp);
    patch_bcond_here(&mut w, bm_fl_dn);
    let wk_next2 = a64_b_placeholder(&mut w);

    // REF_BUF_HEADER: record in ref_bufs & scan element slots WITHOUT pinning!
    patch_bcond_here(&mut w, is_ref_buf);
    a64_abs_load(&mut w, 9, BSS_GC_EVAC_ACTIVE);
    let rb_no_rec = a64_cbz_placeholder(&mut w, 9);
    a64_abs_load(&mut w, 10, BSS_REF_BUF_COUNT);
    a64_abs_load(&mut w, 11, BSS_ISO_MARK_STACK_CAP);
    a64_cmp(&mut w, 10, 11);
    let rb_ovf = a64_bcond_placeholder(&mut w, 2);
    a64_abs_load(&mut w, 11, BSS_ISO_REF_BUF_OFFSET);
    a64_add(&mut w, 11, 20, 11);
    a64_lsl_imm(&mut w, 12, 10, 3);
    a64_add(&mut w, 11, 11, 12);
    a64_str(&mut w, 25, 11, 0);
    a64_add_imm(&mut w, 10, 10, 1);
    a64_abs_store(&mut w, BSS_REF_BUF_COUNT, 10, 12);
    let rb_rec_done = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, rb_ovf);
    a64_abs_store(&mut w, BSS_GC_EVAC_ACTIVE, 31, 12);
    patch_cbz_here(&mut w, rb_no_rec, 9);
    patch_b_here(&mut w, rb_rec_done);
    a64_ldr(&mut w, 24, 25, 8);
    a64_lsl_imm(&mut w, 24, 24, 3);
    a64_add_imm(&mut w, 23, 25, 16);
    a64_add(&mut w, 24, 23, 24);
    let rb_sc_lp = w.len();
    a64_cmp(&mut w, 23, 24);
    let rb_sc_done = a64_bcond_placeholder(&mut w, 2);
    a64_ldr(&mut w, 0, 23, 0);
    a64_bl_to(&mut w, gc_mark_nopin_word);
    a64_add_imm(&mut w, 23, 23, 8);
    a64_b_to(&mut w, rb_sc_lp);
    patch_bcond_here(&mut w, rb_sc_done);

    for j in [pf1, pf2, pf3, pf4, any_sc1, any_sc2, any_sc3] {
        patch_bcond_here(&mut w, j);
    }
    patch_b_here(&mut w, wk_next);
    patch_b_here(&mut w, wk_next2);
    patch_b_here(&mut w, wk_next3);
    patch_b_here(&mut w, wk_next4);
    a64_b_to(&mut w, wk_loop);
    patch_cbz_here(&mut w, wk_done, 21);

    // 5a. Mark-stack overflow gray-rescan loop
    a64_abs_load(&mut w, 9, BSS_MARK_OVERFLOW);
    let no_mark_ovf = a64_cbz_placeholder(&mut w, 9);
    a64_abs_store(&mut w, BSS_MARK_OVERFLOW, 31, 9);
    a64_abs_load(&mut w, 23, BSS_LINE_MARKS);
    a64_abs_load(&mut w, 24, BSS_IMMIX_LIMIT_LINE);
    a64_mov_imm64(&mut w, 25, 0); // line idx
    let ov_ln_lp = w.len();
    a64_cmp(&mut w, 25, 24);
    let ov_ln_dn = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 9, 23, 25);
    let ov_ln_sk = a64_cbz_placeholder(&mut w, 9);
    a64_lsl_imm(&mut w, 26, 25, 7);
    a64_add(&mut w, 26, 26, 22); // raw ptr
    a64_add_imm(&mut w, 27, 26, 128);
    let ov_sl_lp = w.len();
    a64_cmp(&mut w, 26, 27);
    let ov_sl_dn = a64_bcond_placeholder(&mut w, 2);
    a64_ldr(&mut w, 9, 26, 0);
    let ov_not_g = a64_tbz_sign(&mut w, 9); // tbz x9, #63 -> skip if not gray
    a64_ldr(&mut w, 10, 26, 8);
    a64_lsr_imm(&mut w, 11, 10, 32);
    a64_mov_imm64(&mut w, 12, GC_MAGIC_HI);
    a64_cmp(&mut w, 11, 12);
    let ov_no1 = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 12, 0xFFFF_FFFF);
    a64_and(&mut w, 11, 10, 12);
    a64_cmp(&mut w, 11, 19);
    let ov_no2 = a64_bcond_placeholder(&mut w, 1);
    a64_abs_load(&mut w, 12, BSS_ISO_MARK_STACK_CAP);
    a64_cmp(&mut w, 21, 12);
    let ov_st_full = a64_bcond_placeholder(&mut w, 2);
    a64_mov_imm64(&mut w, 12, 0x7FFF_FFFF_FFFF_FFFF);
    a64_and(&mut w, 9, 9, 12);
    a64_str(&mut w, 9, 26, 0);
    a64_add_imm(&mut w, 10, 26, 16);
    a64_lsl_imm(&mut w, 11, 21, 3);
    a64_add(&mut w, 11, 20, 11);
    a64_str(&mut w, 10, 11, 0);
    a64_add_imm(&mut w, 21, 21, 1);
    let ov_nx_sl = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, ov_st_full);
    a64_mov_imm64(&mut w, 12, 1);
    a64_abs_store(&mut w, BSS_MARK_OVERFLOW, 12, 13);
    let ov_brk_im = a64_b_placeholder(&mut w);
    patch_tbnz_here(&mut w, ov_not_g);
    patch_bcond_here(&mut w, ov_no1);
    patch_bcond_here(&mut w, ov_no2);
    patch_b_here(&mut w, ov_nx_sl);
    a64_add_imm(&mut w, 26, 26, 16);
    a64_b_to(&mut w, ov_sl_lp);
    patch_bcond_here(&mut w, ov_sl_dn);
    patch_cbz_here(&mut w, ov_ln_sk, 9);
    a64_add_imm(&mut w, 25, 25, 1);
    a64_b_to(&mut w, ov_ln_lp);
    patch_bcond_here(&mut w, ov_ln_dn);
    a64_abs_load(&mut w, 26, BSS_LARGE_LIST);
    let ov_lg_lp = w.len();
    let ov_lg_dn = a64_cbz_placeholder(&mut w, 26);
    a64_ldr(&mut w, 9, 26, 16);
    let ov_lg_sk = a64_tbz_sign(&mut w, 9);
    a64_abs_load(&mut w, 12, BSS_ISO_MARK_STACK_CAP);
    a64_cmp(&mut w, 21, 12);
    let ov_lg_fl = a64_bcond_placeholder(&mut w, 2);
    a64_mov_imm64(&mut w, 12, 0x7FFF_FFFF_FFFF_FFFF);
    a64_and(&mut w, 9, 9, 12);
    a64_str(&mut w, 9, 26, 16);
    a64_add_imm(&mut w, 10, 26, 32);
    a64_lsl_imm(&mut w, 11, 21, 3);
    a64_add(&mut w, 11, 20, 11);
    a64_str(&mut w, 10, 11, 0);
    a64_add_imm(&mut w, 21, 21, 1);
    let ov_lg_nx = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, ov_lg_fl);
    a64_mov_imm64(&mut w, 12, 1);
    a64_abs_store(&mut w, BSS_MARK_OVERFLOW, 12, 13);
    let ov_brk_lg = a64_b_placeholder(&mut w);
    patch_tbnz_here(&mut w, ov_lg_sk);
    patch_b_here(&mut w, ov_lg_nx);
    a64_ldr(&mut w, 26, 26, 0);
    a64_b_to(&mut w, ov_lg_lp);
    patch_cbz_here(&mut w, ov_lg_dn, 26);
    patch_b_here(&mut w, ov_brk_im);
    patch_b_here(&mut w, ov_brk_lg);
    let ov_none_pushed = a64_cbz_placeholder(&mut w, 21);
    a64_b_to(&mut w, wk_loop);
    patch_cbz_here(&mut w, ov_none_pushed, 21);
    patch_cbz_here(&mut w, no_mark_ovf, 9);

    // 5b. Immix Opportunistic Evacuation (Pass 2, Major GC only)
    a64_abs_load(&mut w, 9, BSS_GC_EVAC_ACTIVE);
    let ev_skip1 = a64_cbz_placeholder(&mut w, 9);
    a64_abs_load(&mut w, 9, BSS_REF_BUF_COUNT);
    let ev_skip2 = a64_cbz_placeholder(&mut w, 9);

    a64_abs_load(&mut w, 23, BSS_LINE_MARKS);
    a64_abs_load(&mut w, 28, BSS_BLOCK_META);
    a64_abs_load(&mut w, 24, BSS_IMMIX_LIMIT_LINE);
    a64_lsr_imm(&mut w, 24, 24, 8); // active_blocks
    a64_mov_imm64(&mut w, 25, 0); // blk = 0
    a64_mov_imm64(&mut w, 26, 0); // free_blocks = 0
    a64_mov_imm64(&mut w, 27, 0); // cand_blocks = 0
    let blk_sc_lp = w.len();
    a64_cmp(&mut w, 25, 24);
    let blk_sc_done = a64_bcond_placeholder(&mut w, 2);
    a64_mov_imm64(&mut w, 9, 0); // live_lines
    a64_mov_imm64(&mut w, 10, 0); // holes
    a64_mov_imm64(&mut w, 11, 1); // prev_marked
    a64_lsl_imm(&mut w, 12, 25, 8);
    a64_add_imm(&mut w, 13, 12, 256);
    let ln_c_lp = w.len();
    a64_cmp(&mut w, 12, 13);
    let ln_c_done = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 14, 23, 12);
    let ln_free = a64_cbz_placeholder(&mut w, 14);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_mov_imm64(&mut w, 11, 1);
    let ln_nx = a64_b_placeholder(&mut w);
    patch_cbz_here(&mut w, ln_free, 14);
    let ln_alr = a64_cbz_placeholder(&mut w, 11);
    a64_add_imm(&mut w, 10, 10, 1);
    a64_mov_imm64(&mut w, 11, 0);
    patch_cbz_here(&mut w, ln_alr, 11);
    patch_b_here(&mut w, ln_nx);
    a64_add_imm(&mut w, 12, 12, 1);
    a64_b_to(&mut w, ln_c_lp);
    patch_bcond_here(&mut w, ln_c_done);

    let blk_live = a64_cbnz_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 26, 26, 1);
    let blk_n1 = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, blk_live, 9);
    a64_ldrb_reg(&mut w, 14, 28, 25);
    let blk_pin = a64_cbnz_placeholder(&mut w, 14);
    a64_cmp_imm(&mut w, 10, 2);
    let blk_mc = a64_bcond_placeholder(&mut w, 2);
    a64_cmp_imm(&mut w, 9, 224);
    let blk_nf = a64_bcond_placeholder(&mut w, 2);
    patch_bcond_here(&mut w, blk_mc);
    a64_mov_imm64(&mut w, 14, 1);
    a64_strb_reg(&mut w, 14, 28, 25);
    a64_add_imm(&mut w, 27, 27, 1);
    patch_b_here(&mut w, blk_n1);
    patch_cbnz_here(&mut w, blk_pin, 14);
    patch_bcond_here(&mut w, blk_nf);
    a64_add_imm(&mut w, 25, 25, 1);
    a64_b_to(&mut w, blk_sc_lp);
    patch_bcond_here(&mut w, blk_sc_done);

    let ev_skip3 = a64_cbz_placeholder(&mut w, 26);
    let have_c = a64_cbnz_placeholder(&mut w, 27);
    a64_cmp_imm(&mut w, 26, 2);
    let ev_skip4 = a64_bcond_placeholder(&mut w, 3);
    a64_mov_imm64(&mut w, 25, 0);
    let fb_lp = w.len();
    a64_cmp(&mut w, 25, 24);
    let fb_d1 = a64_bcond_placeholder(&mut w, 2);
    a64_cmp(&mut w, 27, 26);
    let fb_d2 = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 14, 28, 25);
    let fb_s1 = a64_cbnz_placeholder(&mut w, 14);
    a64_lsl_imm(&mut w, 12, 25, 8);
    a64_add_imm(&mut w, 13, 12, 256);
    let fb_ln = w.len();
    a64_cmp(&mut w, 12, 13);
    let fb_s2 = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 14, 23, 12);
    let fb_fl = a64_cbnz_placeholder(&mut w, 14);
    a64_add_imm(&mut w, 12, 12, 1);
    a64_b_to(&mut w, fb_ln);
    patch_cbnz_here(&mut w, fb_fl, 14);
    a64_mov_imm64(&mut w, 14, 1);
    a64_strb_reg(&mut w, 14, 28, 25);
    a64_add_imm(&mut w, 27, 27, 1);
    patch_cbnz_here(&mut w, fb_s1, 14);
    patch_bcond_here(&mut w, fb_s2);
    a64_add_imm(&mut w, 25, 25, 1);
    a64_b_to(&mut w, fb_lp);
    patch_bcond_here(&mut w, fb_d1);
    patch_bcond_here(&mut w, fb_d2);
    let ev_skip5 = a64_cbz_placeholder(&mut w, 27);
    patch_cbnz_here(&mut w, have_c, 27);

    a64_abs_store(&mut w, BSS_EVAC_CUR, 31, 9);
    a64_abs_store(&mut w, BSS_EVAC_END, 31, 9);
    a64_abs_store(&mut w, BSS_EVAC_NEXT_BLK, 31, 9);
    a64_abs_store(&mut w, BSS_EVAC_ABORTED, 31, 9);

    a64_mov_imm64(&mut w, 23, 0); // ref_buf_idx
    a64_abs_load(&mut w, 24, BSS_REF_BUF_COUNT);
    let p2_b_lp = w.len();
    a64_cmp(&mut w, 23, 24);
    let p2_b_done = a64_bcond_placeholder(&mut w, 2);
    a64_abs_load(&mut w, 9, BSS_ISO_REF_BUF_OFFSET);
    a64_add(&mut w, 9, 20, 9);
    a64_lsl_imm(&mut w, 10, 23, 3);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 25, 9, 0); // x25 = cur_buf
    a64_sub_imm(&mut w, 9, 25, 8);
    a64_ldr(&mut w, 10, 9, 0);
    let buf_nf = a64_tbz_sign(&mut w, 10);
    a64_mov_imm64(&mut w, 11, 0x7FFF_FFFF_FFFF_FFFF);
    a64_and(&mut w, 25, 10, 11);
    patch_tbnz_here(&mut w, buf_nf);

    a64_ldr(&mut w, 27, 25, 8); // len
    a64_mov_imm64(&mut w, 26, 0); // slot_idx
    let p2_s_lp = w.len();
    a64_cmp(&mut w, 26, 27);
    let p2_s_done = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 9, 26, 3);
    a64_add(&mut w, 9, 25, 9);
    a64_ldr(&mut w, 0, 9, 16); // x0 = slot
    let s_n1 = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, 15);
    a64_and(&mut w, 9, 0, 9);
    let s_n2 = a64_cbnz_placeholder(&mut w, 9);
    a64_sub(&mut w, 9, 0, 22);
    a64_cmp_imm(&mut w, 9, 16);
    let s_n3 = a64_bcond_placeholder(&mut w, 3);
    a64_abs_load(&mut w, 10, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 10, 10, 7);
    a64_cmp(&mut w, 9, 10);
    let s_n4 = a64_bcond_placeholder(&mut w, 2);
    a64_sub_imm(&mut w, 10, 9, 16);
    a64_lsr_imm(&mut w, 10, 10, 15);
    a64_ldrb_reg(&mut w, 11, 28, 10);
    a64_cmp_imm(&mut w, 11, 1);
    let s_n5 = a64_bcond_placeholder(&mut w, 1);
    a64_sub_imm(&mut w, 9, 0, 8);
    a64_ldr(&mut w, 10, 9, 0); // [slot - 8]
    let s_nf = a64_tbz_sign(&mut w, 10);
    a64_mov_imm64(&mut w, 11, 0x7FFF_FFFF_FFFF_FFFF);
    a64_and(&mut w, 1, 10, 11); // x1 = new_addr
    let s_ws = a64_b_placeholder(&mut w);

    patch_tbnz_here(&mut w, s_nf);
    a64_abs_load(&mut w, 11, BSS_EVAC_ABORTED);
    let s_n6 = a64_cbnz_placeholder(&mut w, 11);
    a64_lsr_imm(&mut w, 11, 10, 32);
    a64_mov_imm64(&mut w, 12, GC_MAGIC_HI);
    a64_cmp(&mut w, 11, 12);
    let s_n7 = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 12, 0xFFFF_FFFF);
    a64_and(&mut w, 11, 10, 12);
    a64_cmp(&mut w, 11, 19);
    let s_n8 = a64_bcond_placeholder(&mut w, 1);

    a64_sub_imm(&mut w, 9, 0, 16);
    a64_ldr32(&mut w, 2, 9, 0); // x2 = clean 32-bit total_size
    a64_abs_load(&mut w, 3, BSS_EVAC_CUR);
    a64_add(&mut w, 4, 3, 2);
    a64_abs_load(&mut w, 5, BSS_EVAC_END);
    a64_cmp(&mut w, 4, 5);
    let ev_room = a64_bcond_placeholder(&mut w, 9); // b.ls

    a64_abs_load(&mut w, 9, BSS_EVAC_NEXT_BLK);
    a64_abs_load(&mut w, 10, BSS_IMMIX_LIMIT_LINE);
    a64_lsr_imm(&mut w, 10, 10, 8);
    a64_abs_load(&mut w, 11, BSS_LINE_MARKS);
    let ft_lp = w.len();
    a64_cmp(&mut w, 9, 10);
    let no_tb = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 12, 28, 9);
    let tb_b1 = a64_cbnz_placeholder(&mut w, 12);
    a64_lsl_imm(&mut w, 12, 9, 8);
    a64_add(&mut w, 12, 11, 12);
    a64_mov_imm64(&mut w, 13, 32);
    let tc_lp = w.len();
    let tc_ok = a64_cbz_placeholder(&mut w, 13);
    a64_ldr(&mut w, 14, 12, 0);
    let tb_b2 = a64_cbnz_placeholder(&mut w, 14);
    a64_add_imm(&mut w, 12, 12, 8);
    a64_sub_imm(&mut w, 13, 13, 1);
    a64_b_to(&mut w, tc_lp);
    patch_cbnz_here(&mut w, tb_b1, 12);
    patch_cbnz_here(&mut w, tb_b2, 14);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, ft_lp);

    patch_bcond_here(&mut w, no_tb);
    a64_mov_imm64(&mut w, 9, 1);
    a64_abs_store(&mut w, BSS_EVAC_ABORTED, 9, 10);
    let s_n9 = a64_b_placeholder(&mut w);

    patch_cbz_here(&mut w, tc_ok, 13);
    a64_mov_imm64(&mut w, 12, 4);
    a64_strb_reg(&mut w, 12, 28, 9);
    a64_add_imm(&mut w, 12, 9, 1);
    a64_abs_store(&mut w, BSS_EVAC_NEXT_BLK, 12, 13);
    a64_lsl_imm(&mut w, 3, 9, 15);
    a64_add(&mut w, 3, 22, 3); // new_raw
    a64_mov_imm64(&mut w, 12, 32768);
    a64_add(&mut w, 12, 3, 12);
    a64_abs_store(&mut w, BSS_EVAC_END, 12, 13);
    a64_add(&mut w, 4, 3, 2);

    patch_bcond_here(&mut w, ev_room);
    a64_abs_store(&mut w, BSS_EVAC_CUR, 4, 12);
    a64_add_imm(&mut w, 1, 3, 16); // x1 = new_user_addr
    // Copy x2 bytes from [x0-16] to [x3]
    a64_sub_imm(&mut w, 9, 0, 16);
    a64_mov(&mut w, 10, 3);
    a64_mov(&mut w, 11, 2);
    let cp_lp = w.len();
    let cp_done = a64_cbz_placeholder(&mut w, 11);
    a64_ldr(&mut w, 12, 9, 0);
    a64_str(&mut w, 12, 10, 0);
    a64_add_imm(&mut w, 9, 9, 8);
    a64_add_imm(&mut w, 10, 10, 8);
    a64_sub_imm(&mut w, 11, 11, 8);
    a64_b_to(&mut w, cp_lp);
    patch_cbz_here(&mut w, cp_done, 11);
    // Install forwarding pointer [x0 - 8] = (1<<63) | x1
    a64_mov_imm64(&mut w, 12, 1u64 << 63);
    a64_orr(&mut w, 12, 1, 12);
    a64_sub_imm(&mut w, 9, 0, 8);
    a64_str(&mut w, 12, 9, 0);
    // Mark spanned 128B lines of new copy in LINE_MARKS
    a64_sub(&mut w, 9, 3, 22);
    a64_add(&mut w, 10, 9, 2);
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_lsr_imm(&mut w, 9, 9, 7);
    a64_lsr_imm(&mut w, 10, 10, 7);
    a64_abs_load(&mut w, 11, BSS_LINE_MARKS);
    a64_mov_imm64(&mut w, 12, 1);
    let el_lp = w.len();
    a64_cmp(&mut w, 9, 10);
    let el_done = a64_bcond_placeholder(&mut w, 8);
    a64_strb_reg(&mut w, 12, 11, 9);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, el_lp);
    patch_bcond_here(&mut w, el_done);
    a64_abs_load(&mut w, 9, BSS_EVAC_COUNT);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_EVAC_COUNT, 9, 10);

    patch_b_here(&mut w, s_ws);
    a64_cmp(&mut w, 0, 25);
    let not_sr = a64_bcond_placeholder(&mut w, 1);
    a64_mov(&mut w, 25, 1);
    patch_bcond_here(&mut w, not_sr);
    a64_lsl_imm(&mut w, 9, 26, 3);
    a64_add(&mut w, 9, 25, 9);
    a64_str(&mut w, 1, 9, 16);

    patch_cbz_here(&mut w, s_n1, 0);
    patch_cbnz_here(&mut w, s_n2, 9);
    patch_bcond_here(&mut w, s_n3);
    patch_bcond_here(&mut w, s_n4);
    patch_bcond_here(&mut w, s_n5);
    patch_cbnz_here(&mut w, s_n6, 11);
    patch_bcond_here(&mut w, s_n7);
    patch_bcond_here(&mut w, s_n8);
    patch_b_here(&mut w, s_n9);
    a64_add_imm(&mut w, 26, 26, 1);
    a64_b_to(&mut w, p2_s_lp);
    patch_bcond_here(&mut w, p2_s_done);
    a64_add_imm(&mut w, 23, 23, 1);
    a64_b_to(&mut w, p2_b_lp);
    patch_bcond_here(&mut w, p2_b_done);

    // Reclaim evacuated blocks immediately if !evac_aborted
    a64_abs_load(&mut w, 9, BSS_EVAC_ABORTED);
    let ev_sc = a64_cbnz_placeholder(&mut w, 9);
    a64_abs_load(&mut w, 23, BSS_LINE_MARKS);
    a64_abs_load(&mut w, 24, BSS_IMMIX_LIMIT_LINE);
    a64_lsr_imm(&mut w, 24, 24, 8);
    a64_mov_imm64(&mut w, 25, 0);
    let cl_lp = w.len();
    a64_cmp(&mut w, 25, 24);
    let cl_done = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 9, 28, 25);
    a64_cmp_imm(&mut w, 9, 1);
    let cl_nx = a64_bcond_placeholder(&mut w, 1);
    a64_lsl_imm(&mut w, 10, 25, 8);
    a64_add(&mut w, 10, 23, 10);
    a64_mov_imm64(&mut w, 11, 32);
    let clz = w.len();
    a64_str(&mut w, 31, 10, 0);
    a64_add_imm(&mut w, 10, 10, 8);
    a64_sub_imm(&mut w, 11, 11, 1);
    a64_cbnz_to(&mut w, 11, clz);
    patch_bcond_here(&mut w, cl_nx);
    a64_add_imm(&mut w, 25, 25, 1);
    a64_b_to(&mut w, cl_lp);
    patch_bcond_here(&mut w, cl_done);

    patch_cbz_here(&mut w, ev_skip1, 9);
    patch_cbz_here(&mut w, ev_skip2, 9);
    patch_cbz_here(&mut w, ev_skip3, 26);
    patch_bcond_here(&mut w, ev_skip4);
    patch_cbz_here(&mut w, ev_skip5, 27);
    patch_cbnz_here(&mut w, ev_sc, 9);

    // 6. Sweep BSS_LARGE_LIST: SYS_MUNMAP any unmarked large objects
    a64_abs_lea(&mut w, 23, BSS_LARGE_LIST); // prev_ptr = &BSS_LARGE_LIST
    let lg_loop = w.len();
    a64_ldr(&mut w, 24, 23, 0); // cur = *prev_ptr
    let lg_done = a64_cbz_placeholder(&mut w, 24);
    a64_ldr(&mut w, 9, 24, 24); // [user-8]
    a64_mov_imm64(&mut w, 10, 0xFFFF_FFFF);
    a64_and(&mut w, 9, 9, 10);
    a64_cmp(&mut w, 9, 19);
    let lg_keep = a64_bcond_placeholder(&mut w, 0); // b.eq
    a64_ldr(&mut w, 9, 24, 0); // next
    a64_str(&mut w, 9, 23, 0); // *prev_ptr = next
    a64_mov(&mut w, 0, 24);
    a64_ldr(&mut w, 1, 24, 8); // os_size
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_b_to(&mut w, lg_loop);
    patch_bcond_here(&mut w, lg_keep);
    a64_mov(&mut w, 23, 24);
    a64_b_to(&mut w, lg_loop);
    patch_cbz_here(&mut w, lg_done, 24);

    // 7. Clear remembered set, reset Immix hole scanner & set BSS_HEAP_ALLOCATED = BSS_HEAP_LIVE_BYTES
    a64_abs_store(&mut w, BSS_REMSET_COUNT, 31, 9);
    a64_abs_store(&mut w, BSS_HEAP_CUR, 31, 9);
    a64_abs_store(&mut w, BSS_HEAP_END, 31, 9);
    a64_abs_store(&mut w, BSS_IMMIX_SCAN_LINE, 31, 9);
    a64_abs_load(&mut w, 9, BSS_HEAP_LIVE_BYTES);
    a64_abs_store(&mut w, BSS_HEAP_ALLOCATED, 9, 10);
    // Adaptive heap horizon: monotonically grow clamp(max(old_limit, align_block(live_bytes * 2)), 48 MiB, 1 GiB)
    a64_lsr_imm(&mut w, 9, 9, 6); // (live_bytes * 2) >> 7
    a64_add_imm(&mut w, 9, 9, 511);
    a64_mov_imm64(&mut w, 10, !255u64);
    a64_and(&mut w, 9, 9, 10);
    a64_abs_load(&mut w, 10, BSS_IMMIX_LIMIT_LINE);
    a64_cmp(&mut w, 9, 10);
    let lim_ge = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_mov(&mut w, 9, 10);
    patch_bcond_here(&mut w, lim_ge);
    a64_abs_load(&mut w, 10, BSS_ISO_TOTAL_LINES);
    a64_cmp(&mut w, 9, 10);
    let lim_le = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_mov(&mut w, 9, 10);
    patch_bcond_here(&mut w, lim_le);
    a64_abs_store(&mut w, BSS_IMMIX_LIMIT_LINE, 9, 10);
    a64_ldp_post(&mut w, 27, 28);
    a64_ldp_post(&mut w, 25, 26);
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // -------------------------------------------------------------------------
    // 2. Per-Isolate Shadow stack & write barrier
    // -------------------------------------------------------------------------
    let rt_shadow_push = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_SHADOW_TOP);
    a64_str(&mut w, 9, 0, 0);
    a64_abs_store(&mut w, BSS_SHADOW_TOP, 0, 9);
    a64_ret(&mut w);

    let rt_shadow_pop = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_SHADOW_TOP);
    let spop_empty = a64_cbz_placeholder(&mut w, 9);
    a64_ldr(&mut w, 9, 9, 0);
    a64_abs_store(&mut w, BSS_SHADOW_TOP, 9, 10);
    patch_cbz_here(&mut w, spop_empty, 9);
    a64_ret(&mut w);

    // Sticky-Immix generational write barrier: `rt_write_barrier(x0=owner, x1=val)`
    let rt_write_barrier = vaddr(&w);
    let mut wb_ret_bcond = Vec::new();
    let wb_z0 = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, 15);
    a64_and(&mut w, 10, 0, 9);
    let wb_u0 = a64_cbnz_placeholder(&mut w, 10);
    let wb_z1 = a64_cbz_placeholder(&mut w, 1);
    a64_and(&mut w, 10, 1, 9);
    let wb_u1 = a64_cbnz_placeholder(&mut w, 10);
    a64_abs_load(&mut w, 11, BSS_GC_EPOCH);
    let wb_ep0 = a64_cbz_placeholder(&mut w, 11);
    a64_sub_imm(&mut w, 12, 0, 8);
    a64_ldr(&mut w, 12, 12, 0); // [owner - 8]
    a64_lsr_imm(&mut w, 13, 12, 32);
    a64_mov_imm64(&mut w, 14, GC_MAGIC_HI);
    a64_cmp(&mut w, 13, 14);
    wb_ret_bcond.push(a64_bcond_placeholder(&mut w, 1));
    a64_mov_imm64(&mut w, 14, 0xFFFF_FFFF);
    a64_and(&mut w, 13, 12, 14);
    a64_cmp(&mut w, 13, 11);
    wb_ret_bcond.push(a64_bcond_placeholder(&mut w, 1)); // owner is young -> fast return!
    a64_abs_load(&mut w, 12, BSS_HEAP_BASE);
    a64_sub(&mut w, 13, 1, 12);
    a64_cmp_imm(&mut w, 13, 16);
    let wb_ni1 = a64_bcond_placeholder(&mut w, 3);
    a64_abs_load(&mut w, 15, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 15, 15, 7);
    a64_cmp(&mut w, 13, 15);
    let wb_ni2 = a64_bcond_placeholder(&mut w, 2);
    a64_sub_imm(&mut w, 12, 1, 8);
    a64_ldr(&mut w, 12, 12, 0);
    a64_and(&mut w, 13, 12, 14);
    a64_cmp(&mut w, 13, 11);
    wb_ret_bcond.push(a64_bcond_placeholder(&mut w, 0)); // val already mature
    let wb_rec = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, wb_ni1);
    patch_bcond_here(&mut w, wb_ni2);
    a64_abs_load(&mut w, 12, BSS_LARGE_LIST);
    let wb_no_lg = a64_cbz_placeholder(&mut w, 12);
    a64_mov_imm64(&mut w, 15, 0x10000);
    a64_cmp(&mut w, 1, 15);
    wb_ret_bcond.push(a64_bcond_placeholder(&mut w, 3));
    let wb_rec_w = w.len();
    patch_b(&mut w, wb_rec, wb_rec_w);
    // O(1) owner deduplication via bit 61 (`OBJ_REMEMBERED_BIT`) in `[owner - 16]`
    a64_sub_imm(&mut w, 16, 0, 16);
    a64_ldr(&mut w, 17, 16, 0);
    a64_lsr_imm(&mut w, 14, 17, 61);
    a64_mov_imm64(&mut w, 15, 1);
    a64_and(&mut w, 14, 14, 15);
    let wb_already = a64_cbnz_placeholder(&mut w, 14);
    a64_abs_load(&mut w, 12, BSS_REMSET_COUNT);
    a64_mov_imm64(&mut w, 15, REMSET_CAPACITY as u64);
    a64_cmp(&mut w, 12, 15);
    let wb_ov = a64_bcond_placeholder(&mut w, 2);
    a64_mov_imm64(&mut w, 15, 1u64 << 61);
    a64_orr(&mut w, 17, 17, 15);
    a64_str(&mut w, 17, 16, 0);
    a64_lsl_imm(&mut w, 13, 12, 3);
    a64_abs_lea(&mut w, 14, BSS_REMSET);
    a64_add(&mut w, 14, 14, 13);
    a64_str(&mut w, 0, 14, 0);
    a64_add_imm(&mut w, 12, 12, 1);
    a64_abs_store(&mut w, BSS_REMSET_COUNT, 12, 14);
    let wb_done_b = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, wb_ov);
    a64_mov_imm64(&mut w, 12, 1);
    a64_abs_store(&mut w, BSS_REMSET_OVERFLOW, 12, 14);
    let wb_end = w.len();
    patch_cbz(&mut w, wb_z0, 0, wb_end);
    patch_cbnz(&mut w, wb_u0, 10, wb_end);
    patch_cbz(&mut w, wb_z1, 1, wb_end);
    patch_cbnz(&mut w, wb_u1, 10, wb_end);
    patch_cbz(&mut w, wb_ep0, 11, wb_end);
    patch_cbz(&mut w, wb_no_lg, 12, wb_end);
    patch_cbnz(&mut w, wb_already, 14, wb_end);
    patch_b(&mut w, wb_done_b, wb_end);
    for j in wb_ret_bcond {
        patch_bcond(&mut w, j, wb_end);
    }
    a64_ret(&mut w);

    // -------------------------------------------------------------------------
    // 3. Globals & ConstString (Main -> BSS_GLOBALS, Worker -> tpidr_el0 + 65536)
    // -------------------------------------------------------------------------
    let rt_load_global = vaddr(&w);
    a64_mov_imm64(&mut w, 9, 8191);
    a64_and(&mut w, 0, 0, 9);
    a64_lsl_imm(&mut w, 0, 0, 3);
    a64_abs_load(&mut w, 10, BSS_ISO_IS_WORKER);
    let lg_w = a64_cbnz_placeholder(&mut w, 10);
    a64_mov_imm64(&mut w, 9, BSS_GLOBALS);
    let lg_go = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, lg_w, 10);
    a64_worker_globals_lea(&mut w, 9);
    patch_b_here(&mut w, lg_go);
    a64_add(&mut w, 9, 9, 0);
    a64_ldr(&mut w, 0, 9, 0);
    a64_ret(&mut w);

    let rt_store_global = vaddr(&w);
    a64_mov_imm64(&mut w, 9, 8191);
    a64_and(&mut w, 0, 0, 9);
    a64_lsl_imm(&mut w, 0, 0, 3);
    a64_abs_load(&mut w, 10, BSS_ISO_IS_WORKER);
    let sg_w = a64_cbnz_placeholder(&mut w, 10);
    a64_mov_imm64(&mut w, 9, BSS_GLOBALS);
    let sg_go = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, sg_w, 10);
    a64_worker_globals_lea(&mut w, 9);
    patch_b_here(&mut w, sg_go);
    a64_add(&mut w, 9, 9, 0);
    a64_str(&mut w, 1, 9, 0);
    a64_ret(&mut w);

    let rt_const_string = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_RODATA_STRS);
    a64_ldr(&mut w, 9, 9, 0); // strings table vaddr
    a64_lsl_imm(&mut w, 0, 0, 3);
    a64_add(&mut w, 9, 9, 0);
    a64_ldr(&mut w, 0, 9, 0);
    a64_ret(&mut w);

    let rt_const_bigint = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_RODATA_STRS);
    a64_ldr(&mut w, 9, 9, 8); // bigints table vaddr
    a64_lsl_imm(&mut w, 0, 0, 3);
    a64_add(&mut w, 9, 9, 0);
    a64_ldr(&mut w, 0, 9, 0);
    a64_ret(&mut w);

    // -------------------------------------------------------------------------
    // 4. `rt_alloc_string(x0 = ptr, x1 = len) -> x0`
    // -------------------------------------------------------------------------
    let rt_alloc_string = vaddr(&w);
    let rt_alloc_string_word = w.len();
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_mov(&mut w, 19, 0); // src
    a64_mov(&mut w, 20, 1); // len
    a64_add_imm(&mut w, 0, 20, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, STRING_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 20, 0, 8);
    a64_add_imm(&mut w, 10, 0, 16); // dst
    a64_mov(&mut w, 11, 19); // src
    a64_mov(&mut w, 12, 20); // remaining
    let s_done = a64_cbz_placeholder(&mut w, 12);
    let s_loop = w.len();
    w.push(0x3840_156D); // ldrb w13, [x11], #1
    w.push(0x3800_154D); // strb w13, [x10], #1
    a64_sub_imm(&mut w, 12, 12, 1);
    a64_cbnz_to(&mut w, 12, s_loop);
    patch_cbz_here(&mut w, s_done, 12);
    w.push(0x3900_015F); // strb wzr, [x10] (NUL)
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // 4a2. `rt_clone_bigint(ro_ptr: x0) -> x0` (clones immutable rodata BigInt onto isolate GC heap)
    let rt_clone_bigint = vaddr(&w);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_mov(&mut w, 19, 0); // src rodata BigInt
    w.push(0xB940_0A74); // ldr w20, [x19, #8] (limb count)
    a64_lsl_imm(&mut w, 20, 20, 2);
    a64_add_imm(&mut w, 20, 20, 16); // payload_bytes = 16 + len * 4
    a64_mov(&mut w, 0, 20);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 10, 0); // dst
    a64_mov(&mut w, 11, 19); // src
    a64_mov(&mut w, 12, 20); // remaining
    let cb_loop = w.len();
    w.push(0x3840_156D); // ldrb w13, [x11], #1
    w.push(0x3800_154D); // strb w13, [x10], #1
    a64_sub_imm(&mut w, 12, 12, 1);
    a64_cbnz_to(&mut w, 12, cb_loop);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // 4b. WHATWG / Unicode §3.9 maximal-subpart U+FFFD lossy UTF-8 decoder (leaf helper)
    //     Inputs: x0 = src_ptr, x1 = src_end, x2 = dst_ptr (0 for measure-only)
    //     Outputs: x0 = out_len, x1 = any_bad (0 or 1), x2 = dst_end
    let utf8_lossy_word = emit_utf8_lossy_a64(&mut w);

    // -------------------------------------------------------------------------
    // 5. Aggregate allocator:
    //    `x0 = header, x1 = n, x2 = bitmap_ptr, x3 = fields_ptr, x4 = prefix, x5 = has_prefix`
    // -------------------------------------------------------------------------
    let alloc_agg_word = w.len();
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_mov(&mut w, 19, 0); // header
    a64_mov(&mut w, 20, 1); // n
    a64_mov(&mut w, 21, 2); // bitmap_ptr
    a64_mov(&mut w, 22, 3); // fields_ptr
    a64_mov(&mut w, 23, 4); // prefix
    a64_mov(&mut w, 24, 5); // has_prefix
    // bitmap_words = (n + 63) >> 6
    a64_add_imm(&mut w, 9, 20, 63);
    a64_lsr_imm(&mut w, 9, 9, 6);
    a64_add(&mut w, 10, 20, 9);
    a64_add(&mut w, 10, 10, 24); // var_len in x10
    a64_mov(&mut w, 1, 9); // preserve bitmap_words across bump_alloc
    a64_mov(&mut w, 2, 10); // preserve var_len across bump_alloc
    a64_lsl_imm(&mut w, 0, 10, 3);
    a64_add_imm(&mut w, 0, 0, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_str(&mut w, 19, 0, 0);
    a64_str(&mut w, 2, 0, 8); // var_len
    a64_add_imm(&mut w, 10, 0, 16); // dst cursor
    let no_pref = a64_cbz_placeholder(&mut w, 24);
    a64_str(&mut w, 23, 10, 0);
    a64_add_imm(&mut w, 10, 10, 8);
    patch_cbz_here(&mut w, no_pref, 24);
    // Copy n fields
    a64_mov(&mut w, 11, 22);
    a64_mov(&mut w, 12, 20);
    let nf_done = a64_cbz_placeholder(&mut w, 12);
    let nf_loop = w.len();
    w.push(0xF840_856D); // ldr x13, [x11], #8
    w.push(0xF800_854D); // str x13, [x10], #8
    a64_sub_imm(&mut w, 12, 12, 1);
    a64_cbnz_to(&mut w, 12, nf_loop);
    patch_cbz_here(&mut w, nf_done, 12);
    // Copy bitmap_words (in x1) if bitmap_ptr != 0
    let nb_done1 = a64_cbz_placeholder(&mut w, 1);
    let nb_done2 = a64_cbz_placeholder(&mut w, 21);
    a64_mov(&mut w, 11, 21);
    a64_mov(&mut w, 12, 1);
    let nb_loop = w.len();
    w.push(0xF840_856D);
    w.push(0xF800_854D);
    a64_sub_imm(&mut w, 12, 12, 1);
    a64_cbnz_to(&mut w, 12, nb_loop);
    patch_cbz_here(&mut w, nb_done1, 1);
    patch_cbz_here(&mut w, nb_done2, 21);
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // `rt_alloc_record(x0=n, x1=bitmap, x2=fields)`
    let rt_alloc_record = vaddr(&w);
    a64_mov(&mut w, 3, 2);
    a64_mov(&mut w, 2, 1);
    a64_mov(&mut w, 1, 0);
    a64_mov_imm64(&mut w, 0, 33);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_b_to(&mut w, alloc_agg_word);

    // `rt_alloc_sum(x0=tag, x1=n, x2=bitmap, x3=fields)`
    let rt_alloc_sum = vaddr(&w);
    let rt_alloc_sum_word = w.len();
    a64_mov(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 0, 34);
    a64_mov_imm64(&mut w, 5, 1);
    a64_b_to(&mut w, alloc_agg_word);

    // `rt_alloc_closure(x0=code_ptr, x1=bitmap, x2=n, x3=caps)`
    let rt_alloc_closure = vaddr(&w);
    a64_mov(&mut w, 4, 0);
    a64_mov(&mut w, 9, 1);
    a64_mov(&mut w, 1, 2);
    a64_mov(&mut w, 2, 9);
    a64_mov_imm64(&mut w, 0, CLOSURE_HEADER);
    a64_mov_imm64(&mut w, 5, 1);
    a64_b_to(&mut w, alloc_agg_word);

    // `rt_patch_closure(x0=cl, x1=idx, x2=val)`
    let rt_patch_closure = vaddr(&w);
    a64_lsl_imm(&mut w, 1, 1, 3);
    a64_add(&mut w, 9, 0, 1);
    a64_str(&mut w, 2, 9, 24);
    a64_mov(&mut w, 1, 2); // (x0=closure, x1=val)
    a64_b_to(&mut w, (rt_write_barrier - base_vaddr as usize) / 4);

    // `rt_box(x0=tag, x1=payload) -> x0`
    let rt_box = vaddr(&w);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_mov(&mut w, 19, 0);
    a64_mov(&mut w, 20, 1);
    a64_mov_imm64(&mut w, 0, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, ANY_BOX_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 19, 0, 8);
    a64_str(&mut w, 20, 0, 16);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // `rt_try_cast(x0=boxed, x1=expected_tag) -> Option payload`
    if w.len() % 2 != 0 {
        w.push(0xD503_201F); // nop (8-byte align static bitmap)
    }
    let try_cast_ref_bitmap_vaddr = vaddr(&w);
    w.push(1u32);
    w.push(0u32); // 1u64 GC bitmap for heap-ref payloads in Some(payload)
    let rt_try_cast = vaddr(&w);
    let tc_null = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 9, 0, 8); // actual tag
    emit_a64_tag_diff(&mut w, 9, 1, 10);
    let tc_none = a64_cbnz_placeholder(&mut w, 9);
    // Some(payload): pass 1-bit ref bitmap when actual_tag is a heap reference (>= 16 && != 18 && !(36..=39))
    a64_ldr(&mut w, 9, 0, 8); // reload actual tag
    a64_add_imm(&mut w, 3, 0, 16); // &payload
    a64_mov_imm64(&mut w, 2, 0);
    a64_cmp_imm(&mut w, 9, 16);
    let tc_sc1 = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_cmp_imm(&mut w, 9, 18);
    let tc_sc2 = a64_bcond_placeholder(&mut w, 0); // b.eq (Symbol)
    a64_cmp_imm(&mut w, 9, 36);
    let tc_is_ref = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_cmp_imm(&mut w, 9, 39);
    let tc_sc3 = a64_bcond_placeholder(&mut w, 9); // b.ls (OS handles 36..=39)
    patch_bcond_here(&mut w, tc_is_ref);
    a64_mov_imm64(&mut w, 2, try_cast_ref_bitmap_vaddr as u64);
    patch_bcond_here(&mut w, tc_sc1);
    patch_bcond_here(&mut w, tc_sc2);
    patch_bcond_here(&mut w, tc_sc3);
    a64_mov_imm64(&mut w, 0, 1);
    a64_mov_imm64(&mut w, 1, 1);
    a64_b_to(&mut w, rt_alloc_sum_word);
    patch_cbz_here(&mut w, tc_null, 0);
    patch_cbnz_here(&mut w, tc_none, 9);
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 1, 0);
    a64_mov_imm64(&mut w, 2, 0);
    a64_mov_imm64(&mut w, 3, 0);
    a64_b_to(&mut w, rt_alloc_sum_word);

    // -------------------------------------------------------------------------
    // 6. Exception / Delimiter / CallCC / Extent / Scratch helpers
    // -------------------------------------------------------------------------
    // `rt_try_push(x0=saved_regs, x1=catch_pc, x2=handler_cl, x3=expected_tag)`
    let rt_try_push = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_HANDLER_SP);
    a64_cmp_imm(&mut w, 9, HANDLER_CAPACITY);
    let h_full = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_add_imm(&mut w, 10, 9, 1);
    a64_abs_store(&mut w, BSS_HANDLER_SP, 10, 11);
    a64_lsl_imm(&mut w, 9, 9, 8); // *256
    a64_abs_lea(&mut w, 10, BSS_HANDLERS);
    a64_add(&mut w, 9, 9, 10);
    for i in 0..13u32 {
        a64_ldr(&mut w, 10, 0, i * 8);
        a64_str(&mut w, 10, 9, i * 8);
    }
    a64_str(&mut w, 1, 9, 104); // saved_pc = catch_pc
    a64_str(&mut w, 3, 9, 112); // expected_tag
    a64_abs_load(&mut w, 10, BSS_SHADOW_TOP);
    a64_str(&mut w, 10, 9, 120);
    a64_abs_load(&mut w, 10, BSS_SCRATCH_SP);
    a64_str(&mut w, 10, 9, 128);
    a64_abs_load(&mut w, 10, BSS_EXTENT_SP);
    a64_str(&mut w, 10, 9, 136);
    a64_abs_load(&mut w, 10, BSS_DELIM_SP);
    a64_str(&mut w, 10, 9, 208);
    // Preserve AAPCS64 callee-saved d8..d15 (+112..+176 in SavedRegs -> +144..+208 in handler slot)
    for i in 0..8u32 {
        a64_ldr(&mut w, 10, 0, 112 + i * 8);
        a64_str(&mut w, 10, 9, 144 + i * 8);
    }
    a64_mov_imm64(&mut w, 10, 0);
    a64_str(&mut w, 10, 9, 216); // clear err stash slot for GC hygiene
    a64_abs_load(&mut w, 10, BSS_NEXT_HANDLER_ID);
    a64_add_imm(&mut w, 10, 10, 1); // 1-based monotonic handler_id
    a64_abs_store(&mut w, BSS_NEXT_HANDLER_ID, 10, 11);
    a64_str(&mut w, 10, 9, 224); // handler_id
    a64_ret(&mut w);
    patch_bcond(&mut w, h_full, allocation_failed);

    let rt_try_pop = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_HANDLER_SP);
    let tp_done = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_HANDLER_SP, 9, 10);
    patch_cbz_here(&mut w, tp_done, 9);
    a64_ret(&mut w);

    // `rt_raise(x0 = boxed_err) -> *const RestorePlan`
    let rt_raise = vaddr(&w);
    a64_mov_imm64(&mut w, 1, 0);
    let ord_raise = a64_b_placeholder(&mut w);
    let raise_diag_word = w.len();
    a64_mov_imm64(&mut w, 1, 1);
    patch_b_here(&mut w, ord_raise);
    a64_abs_load(&mut w, 9, BSS_HANDLER_SP);
    let find_h = w.len();
    let has_h = a64_cbnz_placeholder(&mut w, 9);
    // Uncaught: print boxed String if x1 != 0, then exit_group(1)
    let silent = a64_cbz_placeholder(&mut w, 1);
    a64_ldr(&mut w, 10, 0, 16); // String ptr
    a64_mov_imm64(&mut w, 0, 2); // stderr
    a64_add_imm(&mut w, 1, 10, 16);
    a64_ldr(&mut w, 2, 10, 8);
    a64_syscall(&mut w, SYS_WRITE);
    a64_mov_imm64(&mut w, 9, u64::from(b'\n'));
    a64_abs_store(&mut w, BSS_RUNTIME_SCRATCH, 9, 10);
    a64_mov_imm64(&mut w, 0, 2);
    a64_abs_lea(&mut w, 1, BSS_RUNTIME_SCRATCH);
    a64_mov_imm64(&mut w, 2, 1);
    a64_syscall(&mut w, SYS_WRITE);
    patch_cbz_here(&mut w, silent, 1);
    a64_mov_imm64(&mut w, 0, 1);
    a64_syscall(&mut w, SYS_EXIT_GROUP);
    w.push(0xD420_0000);

    patch_cbnz_here(&mut w, has_h, 9);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_lsl_imm(&mut w, 10, 9, 8); // *256
    a64_abs_lea(&mut w, 11, BSS_HANDLERS);
    a64_add(&mut w, 10, 10, 11);
    a64_ldr(&mut w, 12, 10, 112); // expected_tag
    let catch_all = a64_cbz_placeholder(&mut w, 12);
    let miss_null = a64_cbz_placeholder(&mut w, 0);
    patch_cbz(&mut w, miss_null, 0, find_h);
    a64_ldr(&mut w, 13, 0, 8); // actual_tag
    emit_a64_tag_diff(&mut w, 13, 12, 14);
    let miss_tag = a64_cbnz_placeholder(&mut w, 13);
    patch_cbnz(&mut w, miss_tag, 13, find_h);
    a64_ldr(&mut w, 0, 0, 16); // unbox payload
    patch_cbz_here(&mut w, catch_all, 12);
    // Keep matched handler slot `idx` alive (`BSS_HANDLER_SP = idx + 1`) and root `err` at `[x10 + 216]`
    // so any `try` or GC inside dynamic-extent exit hooks cannot overwrite or collect it!
    a64_add_imm(&mut w, 11, 9, 1);
    a64_abs_store(&mut w, BSS_HANDLER_SP, 11, 12);
    a64_str(&mut w, 0, 10, 216);
    // Unwind any dynamic extents entered inside the unwound `try` body (running exit hooks!)
    a64_ldr(&mut w, 11, 10, 136); // saved_extent_sp
    a64_abs_load(&mut w, 12, BSS_EXTENT_SP);
    a64_cmp(&mut w, 12, 11);
    let ext_ok = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_mov(&mut w, 19, 10); // handler slot
    a64_mov(&mut w, 20, 9);  // matched handler idx
    a64_mov(&mut w, 21, 11); // saved_extent_sp
    let ext_loop = w.len();
    a64_abs_load(&mut w, 9, BSS_EXTENT_SP);
    a64_cmp(&mut w, 9, 21);
    let ext_done = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_EXTENT_SP, 9, 10);
    // Drop abandoned exception handlers installed inside this popped extent (h.extent_sp > x9)
    let ci_hdl_lp = w.len();
    a64_abs_load(&mut w, 10, BSS_HANDLER_SP);
    let ci_hdl_dn1 = a64_cbz_placeholder(&mut w, 10);
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_lsl_imm(&mut w, 11, 10, 8); // *256
    a64_abs_lea(&mut w, 12, BSS_HANDLERS);
    a64_add(&mut w, 11, 11, 12);
    a64_ldr(&mut w, 12, 11, 136); // h.extent_sp
    a64_cmp(&mut w, 12, 9);
    let ci_hdl_dn2 = a64_bcond_placeholder(&mut w, 9); // b.ls (<= new_extent_sp)
    a64_abs_store(&mut w, BSS_HANDLER_SP, 10, 13);
    a64_b_to(&mut w, ci_hdl_lp);
    patch_cbz_here(&mut w, ci_hdl_dn1, 10);
    patch_bcond_here(&mut w, ci_hdl_dn2);
    a64_lsl_imm(&mut w, 9, 9, 5); // *32
    a64_abs_lea(&mut w, 10, BSS_EXTENTS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 0, 9, 8); // exit closure
    let ext_skip_call = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 16, 0, 16); // code ptr
    w.push(0xD63F_0200); // blr x16
    patch_cbz_here(&mut w, ext_skip_call, 0);
    a64_b_to(&mut w, ext_loop);
    patch_bcond_here(&mut w, ext_done);
    a64_mov(&mut w, 10, 19);
    a64_mov(&mut w, 9, 20);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    patch_bcond_here(&mut w, ext_ok);
    // Now pop matched handler `idx`, reload possibly GC-relocated `err`, and unwind shadow/scratch/delim.
    a64_abs_store(&mut w, BSS_HANDLER_SP, 9, 11);
    a64_ldr(&mut w, 0, 10, 216);
    a64_ldr(&mut w, 11, 10, 120);
    a64_abs_store(&mut w, BSS_SHADOW_TOP, 11, 12);
    // O(1) unwind of any active `with-scratch` frames entered inside the unwound `try` body
    a64_ldr(&mut w, 11, 10, 128); // saved_scratch_sp
    a64_abs_load(&mut w, 12, BSS_SCRATCH_SP);
    a64_cmp(&mut w, 12, 11);
    let scratch_ok = a64_bcond_placeholder(&mut w, 9); // b.ls (unsigned <=)
    a64_abs_store(&mut w, BSS_SCRATCH_SP, 11, 12);
    a64_lsl_imm(&mut w, 11, 11, 3);
    a64_abs_lea(&mut w, 12, BSS_SCRATCH_MARKS);
    a64_add(&mut w, 11, 11, 12);
    a64_ldr(&mut w, 11, 11, 0);
    a64_abs_store(&mut w, BSS_SCRATCH_CUR, 11, 12);
    patch_bcond_here(&mut w, scratch_ok);
    // Expire any abandoned delimiters entered inside the unwound `try` body
    a64_ldr(&mut w, 11, 10, 208); // saved_delim_sp
    a64_abs_load(&mut w, 12, BSS_DELIM_SP);
    a64_cmp(&mut w, 12, 11);
    let delim_ok = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_abs_store(&mut w, BSS_DELIM_SP, 11, 12);
    patch_bcond_here(&mut w, delim_ok);
    a64_abs_lea(&mut w, 11, BSS_RESTORE_PLAN);
    a64_mov_imm64(&mut w, 12, 0);
    a64_str(&mut w, 12, 11, 0);
    a64_str(&mut w, 12, 11, 8);
    a64_str(&mut w, 12, 11, 16);
    a64_str(&mut w, 0, 11, 24);
    for i in 0..14u32 {
        a64_ldr(&mut w, 12, 10, i * 8);
        a64_str(&mut w, 12, 11, 32 + i * 8);
    }
    for i in 0..8u32 {
        a64_ldr(&mut w, 12, 10, 144 + i * 8);
        a64_str(&mut w, 12, 11, 144 + i * 8);
    }
    a64_mov(&mut w, 0, 11);
    a64_ret(&mut w);

    // `rt_raise_trap(x0=code, x1=detail, x2=context)`
    let trap_div_zero = emit_a64_boxed_error(&mut w, base_vaddr, "ArithmeticError: division by zero");
    let trap_overflow = emit_a64_boxed_error(
        &mut w,
        base_vaddr,
        "ArithmeticError: signed integer division overflow (MIN / -1)",
    );
    let trap_shift = emit_a64_boxed_error(&mut w, base_vaddr, "ArithmeticError: shift count out of range");
    let trap_bounds = emit_a64_boxed_error(&mut w, base_vaddr, "BoundsError: index out of bounds");
    let trap_invalid_char = emit_a64_boxed_error(&mut w, base_vaddr, "ArithmeticError: invalid Unicode scalar");
    let trap_null_ref = emit_a64_boxed_error(
        &mut w,
        base_vaddr,
        "NullReferenceError: attempted to read uninitialized reference buffer element",
    );
    let trap_type_mismatch = emit_a64_boxed_error(&mut w, base_vaddr, "TypeError: runtime type mismatch");
    let trap_generic = emit_a64_boxed_error(&mut w, base_vaddr, "RuntimeError: native trap");
    let rt_raise_trap = vaddr(&w);
    for (code, addr) in [
        (NativeTrapCode::DivByZero, trap_div_zero),
        (NativeTrapCode::SignedOverflow, trap_overflow),
        (NativeTrapCode::ShiftOutOfRange, trap_shift),
        (NativeTrapCode::BoundsOutOfRange, trap_bounds),
        (NativeTrapCode::InvalidUnicodeScalar, trap_invalid_char),
        (NativeTrapCode::NullReference, trap_null_ref),
        (NativeTrapCode::TypeMismatch, trap_type_mismatch),
    ] {
        a64_cmp_imm(&mut w, 0, code as u32);
        let skip = a64_bcond_placeholder(&mut w, 1); // b.ne
        a64_mov_imm64(&mut w, 0, addr);
        a64_b_to(&mut w, raise_diag_word);
        patch_bcond_here(&mut w, skip);
    }
    a64_mov_imm64(&mut w, 0, trap_generic);
    a64_b_to(&mut w, raise_diag_word);

    let rt_set_top_error = vaddr(&w);
    a64_abs_store(&mut w, BSS_TOP_ERR, 0, 9);
    a64_ret(&mut w);

    let rt_delim_push = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_DELIM_NEXT);
    a64_add_imm(&mut w, 9, 9, 1); // 1-based delim_id, never 0
    a64_abs_store(&mut w, BSS_DELIM_NEXT, 9, 11);
    a64_abs_load(&mut w, 10, BSS_DELIM_SP);
    a64_cmp_imm(&mut w, 10, DELIM_CAPACITY);
    let d_full = a64_bcond_placeholder(&mut w, 2);
    patch_bcond(&mut w, d_full, allocation_failed);
    a64_add_imm(&mut w, 11, 10, 1);
    a64_abs_store(&mut w, BSS_DELIM_SP, 11, 12);
    a64_lsl_imm(&mut w, 10, 10, 5); // *32
    a64_abs_lea(&mut w, 11, BSS_DELIMS);
    a64_add(&mut w, 10, 10, 11);
    a64_str(&mut w, 9, 10, 0);
    a64_str(&mut w, 0, 10, 8);
    a64_abs_load(&mut w, 11, BSS_EXTENT_SP);
    a64_str(&mut w, 11, 10, 16);
    a64_mov(&mut w, 0, 9);
    a64_ret(&mut w);

    let rt_delim_pop = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_DELIM_SP);
    let dp_done = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_DELIM_SP, 9, 10);
    // Reclaim trailing BSS_CONTS slots bound to the popped delimiter id.
    a64_lsl_imm(&mut w, 9, 9, 5);
    a64_abs_lea(&mut w, 10, BSS_DELIMS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 11, 9, 0); // popped_delim_id
    a64_abs_lea(&mut w, 12, BSS_CONTS);
    let dp_rc_lp = w.len();
    a64_abs_load(&mut w, 13, BSS_CONT_COUNT);
    let dp_rc_d1 = a64_cbz_placeholder(&mut w, 13);
    a64_sub_imm(&mut w, 14, 13, 1);
    a64_lsl_imm(&mut w, 15, 14, 8); // *256
    a64_add(&mut w, 15, 15, 12);
    a64_ldr(&mut w, 16, 15, 208); // cont.delim_id
    a64_cmp(&mut w, 16, 11);
    let dp_rc_d2 = a64_bcond_placeholder(&mut w, 1); // b.ne
    a64_abs_store(&mut w, BSS_CONT_COUNT, 14, 15);
    a64_b_to(&mut w, dp_rc_lp);
    patch_cbz_here(&mut w, dp_rc_d1, 13);
    patch_bcond_here(&mut w, dp_rc_d2);
    patch_cbz_here(&mut w, dp_done, 9);
    a64_ret(&mut w);

    let err_no_delim = emit_a64_boxed_error(
        &mut w,
        base_vaddr,
        "ExpiredDelimiter: call/cc requires an enclosing with-delimiter",
    );
    let err_prot_cap = emit_a64_boxed_error(
        &mut w,
        base_vaddr,
        "ProtectedExtentCapture: cannot capture continuation across protected extent",
    );
    let err_exp_invoke = emit_a64_boxed_error(
        &mut w,
        base_vaddr,
        "ExpiredDelimiter: cannot invoke continuation after its delimiter exited",
    );

    // `rt_callcc_capture(x0=saved_regs, x1=cur_sp, x2=invoke_cont, x3=recv_slot)`
    let rt_callcc_capture = vaddr(&w);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_mov(&mut w, 19, 0); // saved_regs
    a64_ldr(&mut w, 20, 0, 96); // cur_sp = saved_regs.sp
    a64_mov(&mut w, 21, 2); // invoke_cont_addr
    a64_abs_load(&mut w, 9, BSS_DELIM_SP);
    let no_delim = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_lsl_imm(&mut w, 9, 9, 5);
    a64_abs_lea(&mut w, 10, BSS_DELIMS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 23, 9, 0); // delim_id
    a64_ldr(&mut w, 22, 9, 8); // delim_sp
    // Reject capture across any protected dynamic extent inside this delimiter!
    a64_ldr(&mut w, 10, 9, 16); // delim_extent_sp
    a64_abs_load(&mut w, 11, BSS_EXTENT_SP);
    a64_abs_lea(&mut w, 12, BSS_EXTENTS);
    let prot_loop = w.len();
    a64_cmp(&mut w, 10, 11);
    let prot_done = a64_bcond_placeholder(&mut w, 2); // b.hs (unsigned >=)
    a64_lsl_imm(&mut w, 13, 10, 5); // *32
    a64_add(&mut w, 13, 13, 12);
    a64_ldr(&mut w, 14, 13, 16); // protected flag
    let prot_hit = a64_cbnz_placeholder(&mut w, 14);
    a64_add_imm(&mut w, 10, 10, 1);
    a64_b_to(&mut w, prot_loop);
    patch_bcond_here(&mut w, prot_done);
    a64_sub(&mut w, 22, 22, 20); // copy_len
    a64_add_imm(&mut w, 0, 22, 8); // copy_len + 8 (8-byte zero header for conservative GC scan)
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 10, 0);
    a64_str(&mut w, 10, 0, 0); // [stack_buf + 0] = 0u64 header
    // Copy stack [cur_sp .. cur_sp+copy_len) into x0 + 8
    a64_add_imm(&mut w, 10, 0, 8);
    a64_mov(&mut w, 11, 20);
    a64_mov(&mut w, 12, 22);
    let cc_done = a64_cbz_placeholder(&mut w, 12);
    let cc_loop = w.len();
    w.push(0x3840_156D);
    w.push(0x3800_154D);
    a64_sub_imm(&mut w, 12, 12, 1);
    a64_cbnz_to(&mut w, 12, cc_loop);
    patch_cbz_here(&mut w, cc_done, 12);
    // Allocate slot in BSS_CONTS: try tail, else reuse any expired slot whose delim_id is no longer live
    a64_abs_load(&mut w, 9, BSS_CONT_COUNT);
    a64_cmp_imm(&mut w, 9, CONT_CAPACITY);
    let cc_scan_exp = a64_bcond_placeholder(&mut w, 2);
    a64_add_imm(&mut w, 10, 9, 1);
    a64_abs_store(&mut w, BSS_CONT_COUNT, 10, 11);
    let cc_slot_ok = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, cc_scan_exp);
    a64_mov_imm64(&mut w, 9, 0);
    a64_abs_load(&mut w, 12, BSS_DELIM_SP);
    a64_abs_lea(&mut w, 13, BSS_DELIMS);
    a64_abs_lea(&mut w, 14, BSS_CONTS);
    let cs_outer = w.len();
    a64_cmp_imm(&mut w, 9, CONT_CAPACITY);
    let cc_full = a64_bcond_placeholder(&mut w, 2);
    patch_bcond(&mut w, cc_full, allocation_failed);
    a64_lsl_imm(&mut w, 10, 9, 8);
    a64_add(&mut w, 10, 10, 14);
    a64_ldr(&mut w, 15, 10, 208); // candidate delim_id
    a64_mov_imm64(&mut w, 16, 0);
    let cs_inner = w.len();
    a64_cmp(&mut w, 16, 12);
    let cs_reuse = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 17, 16, 5);
    a64_add(&mut w, 17, 17, 13);
    a64_ldr(&mut w, 17, 17, 0);
    a64_cmp(&mut w, 17, 15);
    let cs_live = a64_bcond_placeholder(&mut w, 0); // b.eq
    a64_add_imm(&mut w, 16, 16, 1);
    a64_b_to(&mut w, cs_inner);
    patch_bcond_here(&mut w, cs_live);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, cs_outer);
    patch_bcond_here(&mut w, cs_reuse);
    patch_b_here(&mut w, cc_slot_ok);
    // Fill BSS_CONTS[x9]
    a64_lsl_imm(&mut w, 10, 9, 8); // *256
    a64_abs_lea(&mut w, 11, BSS_CONTS);
    a64_add(&mut w, 10, 10, 11);
    a64_str(&mut w, 20, 10, 0); // dst_sp
    a64_str(&mut w, 0, 10, 8); // src_ptr
    a64_str(&mut w, 22, 10, 16); // copy_len
    for i in 0..22u32 {
        a64_ldr(&mut w, 11, 19, i * 8);
        a64_str(&mut w, 11, 10, 24 + i * 8);
    }
    a64_abs_load(&mut w, 11, BSS_SHADOW_TOP);
    a64_str(&mut w, 11, 10, 200);
    a64_str(&mut w, 23, 10, 208); // delim_id
    a64_abs_load(&mut w, 11, BSS_HANDLER_SP);
    a64_abs_load(&mut w, 12, BSS_EXTENT_SP);
    a64_lsl_imm(&mut w, 12, 12, 16);
    a64_orr(&mut w, 11, 11, 12);
    a64_abs_load(&mut w, 12, BSS_SCRATCH_SP);
    a64_lsl_imm(&mut w, 12, 12, 32);
    a64_orr(&mut w, 11, 11, 12);
    a64_abs_load(&mut w, 12, BSS_DELIM_SP);
    a64_lsl_imm(&mut w, 12, 12, 48);
    a64_orr(&mut w, 11, 11, 12);
    a64_str(&mut w, 11, 10, 216);
    a64_mov(&mut w, 19, 9); // cont_id
    // Snapshot BSS_EXTENTS[0..extent_sp] and BSS_HANDLERS[0..handler_sp] into GC-pinned zero-header blocks
    a64_lsl_imm(&mut w, 23, 19, 4); // cont_id * 16
    a64_abs_lea(&mut w, 24, BSS_CONT_SNAPS);
    a64_add(&mut w, 23, 23, 24); // x23 = &BSS_CONT_SNAPS[cont_id]
    a64_str(&mut w, 31, 23, 0);
    a64_str(&mut w, 31, 23, 8);
    a64_abs_load(&mut w, 22, BSS_EXTENT_SP);
    let cc_no_ext = a64_cbz_placeholder(&mut w, 22);
    a64_lsl_imm(&mut w, 22, 22, 5); // extent_sp * 32
    a64_add_imm(&mut w, 0, 22, 8); // 8B zero header + payload
    a64_bl_to(&mut w, bump_alloc_word);
    a64_str(&mut w, 31, 0, 0); // header = 0 (GC-pinned conservative scan)
    a64_str(&mut w, 0, 23, 0); // BSS_CONT_SNAPS[cont_id].ext_snap = x0
    a64_add_imm(&mut w, 10, 0, 8);
    a64_abs_lea(&mut w, 11, BSS_EXTENTS);
    a64_mov(&mut w, 12, 22);
    let cc_ex_lp = w.len();
    a64_ldr(&mut w, 13, 11, 0);
    a64_str(&mut w, 13, 10, 0);
    a64_add_imm(&mut w, 11, 11, 8);
    a64_add_imm(&mut w, 10, 10, 8);
    a64_sub_imm(&mut w, 12, 12, 8);
    a64_cbnz_to(&mut w, 12, cc_ex_lp);
    patch_cbz_here(&mut w, cc_no_ext, 22);
    a64_abs_load(&mut w, 22, BSS_HANDLER_SP);
    let cc_no_hdl = a64_cbz_placeholder(&mut w, 22);
    a64_lsl_imm(&mut w, 22, 22, 8); // handler_sp * 256
    a64_add_imm(&mut w, 0, 22, 8);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_str(&mut w, 31, 0, 0); // header = 0
    a64_str(&mut w, 0, 23, 8); // BSS_CONT_SNAPS[cont_id].hdl_snap = x0
    a64_add_imm(&mut w, 10, 0, 8);
    a64_abs_lea(&mut w, 11, BSS_HANDLERS);
    a64_mov(&mut w, 12, 22);
    let cc_hd_lp = w.len();
    a64_ldr(&mut w, 13, 11, 0);
    a64_str(&mut w, 13, 10, 0);
    a64_add_imm(&mut w, 11, 11, 8);
    a64_add_imm(&mut w, 10, 10, 8);
    a64_sub_imm(&mut w, 12, 12, 8);
    a64_cbnz_to(&mut w, 12, cc_hd_lp);
    patch_cbz_here(&mut w, cc_no_hdl, 22);
    a64_mov_imm64(&mut w, 0, 40);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, 29);
    a64_str(&mut w, 9, 0, 0);
    a64_mov_imm64(&mut w, 9, 3);
    a64_str(&mut w, 9, 0, 8);
    a64_str(&mut w, 21, 0, 16);
    a64_str(&mut w, 19, 0, 24);
    // Stamp owning delim_id at [cont_obj + 32] to prevent slot-reuse ABA!
    a64_lsl_imm(&mut w, 10, 19, 8);
    a64_abs_lea(&mut w, 11, BSS_CONTS);
    a64_add(&mut w, 10, 10, 11);
    a64_ldr(&mut w, 9, 10, 208);
    a64_str(&mut w, 9, 0, 32);
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);
    patch_cbz_here(&mut w, no_delim, 9);
    a64_mov_imm64(&mut w, 0, err_no_delim);
    let cap_raise_b = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, prot_hit, 14);
    a64_mov_imm64(&mut w, 0, err_prot_cap);
    patch_b_here(&mut w, cap_raise_b);
    a64_bl_to(&mut w, raise_diag_word);
    a64_mov_imm64(&mut w, 9, 1);
    a64_orr(&mut w, 0, 0, 9); // tagged *const RestorePlan | 1
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // `rt_cont_prepare_invoke(x0=cont_obj, x1=val)`
    let rt_cont_prepare_invoke = vaddr(&w);
    a64_ldr(&mut w, 9, 0, 24); // cont_id
    a64_ldr(&mut w, 17, 0, 32); // expected delim_id token
    a64_abs_load(&mut w, 10, BSS_CONT_COUNT);
    a64_cmp(&mut w, 9, 10);
    let ci_oob_exp = a64_bcond_placeholder(&mut w, 2); // b.hs -> expired
    a64_lsl_imm(&mut w, 10, 9, 8);
    a64_abs_lea(&mut w, 11, BSS_CONTS);
    a64_add(&mut w, 10, 10, 11); // x10 = cont_slot
    // Verify slot still belongs to this continuation's captured delim_id (prevents slot-reuse ABA!)
    a64_ldr(&mut w, 11, 10, 208); // slot delim_id
    a64_cmp(&mut w, 11, 17);
    let ci_gen_exp = a64_bcond_placeholder(&mut w, 1); // b.ne -> expired
    // Verify continuation's delimiter is still active in BSS_DELIMS[0..BSS_DELIM_SP)
    a64_abs_load(&mut w, 12, BSS_DELIM_SP);
    a64_abs_lea(&mut w, 13, BSS_DELIMS);
    a64_mov_imm64(&mut w, 14, 0);
    let ci_dl_lp = w.len();
    a64_cmp(&mut w, 14, 12);
    let ci_dl_exp = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 15, 14, 5);
    a64_add(&mut w, 15, 15, 13);
    a64_ldr(&mut w, 16, 15, 0);
    a64_cmp(&mut w, 16, 11);
    let ci_dl_ok = a64_bcond_placeholder(&mut w, 0); // b.eq
    a64_add_imm(&mut w, 14, 14, 1);
    a64_b_to(&mut w, ci_dl_lp);
    patch_bcond_here(&mut w, ci_oob_exp);
    patch_bcond_here(&mut w, ci_gen_exp);
    patch_bcond_here(&mut w, ci_dl_exp);
    a64_mov_imm64(&mut w, 0, err_exp_invoke);
    a64_b_to(&mut w, raise_diag_word);
    patch_bcond_here(&mut w, ci_dl_ok);
    // Full R7RS dynamic-wind common-prefix transition (exit LIFO, then enter FIFO) + handler restore!
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_stp_pre(&mut w, 25, 26);
    a64_mov(&mut w, 19, 10); // cont_slot
    a64_mov(&mut w, 20, 1); // val (GC-rooted in callee-saved x20 across exit/enter!)
    a64_mov(&mut w, 21, 9); // cont_id
    a64_ldr(&mut w, 22, 19, 216); // packed
    a64_lsr_imm(&mut w, 22, 22, 16);
    a64_mov_imm64(&mut w, 9, 0xFFFF);
    a64_and(&mut w, 22, 22, 9); // x22 = saved_extent_sp
    a64_lsl_imm(&mut w, 9, 21, 4);
    a64_abs_lea(&mut w, 10, BSS_CONT_SNAPS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 23, 9, 0); // x23 = ext_snap
    // Compute common prefix length x24
    a64_mov_imm64(&mut w, 24, 0);
    let ci_no_snap = a64_cbz_placeholder(&mut w, 23);
    a64_abs_load(&mut w, 10, BSS_EXTENT_SP); // cur_extent_sp
    a64_abs_lea(&mut w, 11, BSS_EXTENTS);
    a64_add_imm(&mut w, 12, 23, 8); // ext_snap payload
    let ci_cp_lp = w.len();
    a64_cmp(&mut w, 24, 10);
    let ci_cp_dn1 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_cmp(&mut w, 24, 22);
    let ci_cp_dn2 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsl_imm(&mut w, 13, 24, 5);
    a64_add(&mut w, 14, 11, 13);
    a64_ldr(&mut w, 14, 14, 24); // cur.id
    a64_add(&mut w, 15, 12, 13);
    a64_ldr(&mut w, 15, 15, 24); // saved.id
    a64_cmp(&mut w, 14, 15);
    let ci_cp_dn3 = a64_bcond_placeholder(&mut w, 1); // b.ne
    a64_add_imm(&mut w, 24, 24, 1);
    a64_b_to(&mut w, ci_cp_lp);
    patch_cbz_here(&mut w, ci_no_snap, 23);
    patch_bcond_here(&mut w, ci_cp_dn1);
    patch_bcond_here(&mut w, ci_cp_dn2);
    patch_bcond_here(&mut w, ci_cp_dn3);
    // Step A: exit extents [common .. cur_extent_sp) LIFO
    let ci_ext_lp = w.len();
    a64_abs_load(&mut w, 9, BSS_EXTENT_SP);
    a64_cmp(&mut w, 9, 24);
    let ci_ext_done = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_EXTENT_SP, 9, 10);
    // Drop abandoned exception handlers installed inside this popped extent (h.extent_sp > x9)
    let ci_hdl_lp = w.len();
    a64_abs_load(&mut w, 10, BSS_HANDLER_SP);
    let ci_hdl_dn1 = a64_cbz_placeholder(&mut w, 10);
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_lsl_imm(&mut w, 11, 10, 8); // *256
    a64_abs_lea(&mut w, 12, BSS_HANDLERS);
    a64_add(&mut w, 11, 11, 12);
    a64_ldr(&mut w, 12, 11, 136); // h.extent_sp
    a64_cmp(&mut w, 12, 9);
    let ci_hdl_dn2 = a64_bcond_placeholder(&mut w, 9); // b.ls (<= new_extent_sp)
    a64_abs_store(&mut w, BSS_HANDLER_SP, 10, 13);
    a64_b_to(&mut w, ci_hdl_lp);
    patch_cbz_here(&mut w, ci_hdl_dn1, 10);
    patch_bcond_here(&mut w, ci_hdl_dn2);
    a64_lsl_imm(&mut w, 9, 9, 5);
    a64_abs_lea(&mut w, 10, BSS_EXTENTS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 0, 9, 8);
    let ci_ext_skip = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 16, 0, 16);
    w.push(0xD63F_0200); // blr x16
    patch_cbz_here(&mut w, ci_ext_skip, 0);
    a64_b_to(&mut w, ci_ext_lp);
    patch_bcond_here(&mut w, ci_ext_done);
    // Step A2: Drop abandoned caller `try` handlers (including at LCA depth) & nested delimiters BEFORE `enter` hooks!
    a64_ldr(&mut w, 13, 19, 216); // packed
    a64_lsr_imm(&mut w, 11, 13, 48); // saved_delim_sp
    a64_abs_load(&mut w, 12, BSS_DELIM_SP);
    a64_cmp(&mut w, 12, 11);
    let ci_pre_dl_ok = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_abs_store(&mut w, BSS_DELIM_SP, 11, 12);
    patch_bcond_here(&mut w, ci_pre_dl_ok);
    a64_mov_imm64(&mut w, 14, 0xFFFF);
    a64_and(&mut w, 9, 13, 14); // x9 = saved_handler_sp
    a64_abs_load(&mut w, 10, BSS_HANDLER_SP); // x10 = cur_handler_sp
    a64_mov_imm64(&mut w, 11, 0); // x11 = shared_h
    a64_lsl_imm(&mut w, 12, 21, 4);
    a64_abs_lea(&mut w, 14, BSS_CONT_SNAPS);
    a64_add(&mut w, 12, 12, 14);
    a64_ldr(&mut w, 12, 12, 8); // x12 = handler_snap_ptr
    let ci_sh_dn0 = a64_cbz_placeholder(&mut w, 12);
    a64_add_imm(&mut w, 12, 12, 8); // skip 8B zero header
    a64_abs_lea(&mut w, 13, BSS_HANDLERS);
    let ci_sh_lp = w.len();
    a64_cmp(&mut w, 11, 10);
    let ci_sh_dn1 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_cmp(&mut w, 11, 9);
    let ci_sh_dn2 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsl_imm(&mut w, 14, 11, 8); // *256
    a64_add(&mut w, 15, 13, 14);
    a64_add(&mut w, 16, 12, 14);
    a64_ldr(&mut w, 17, 15, 224); // live handler_id
    a64_ldr(&mut w, 14, 16, 224); // snap handler_id
    a64_cmp(&mut w, 17, 14);
    let ci_sh_dn3 = a64_bcond_placeholder(&mut w, 1); // b.ne
    a64_add_imm(&mut w, 11, 11, 1);
    a64_b_to(&mut w, ci_sh_lp);
    patch_cbz_here(&mut w, ci_sh_dn0, 12);
    for j in [ci_sh_dn1, ci_sh_dn2, ci_sh_dn3] {
        patch_bcond_here(&mut w, j);
    }
    a64_abs_store(&mut w, BSS_HANDLER_SP, 11, 12);
    // Step B: re-enter extents [common .. saved_extent_sp) FIFO (call enter BEFORE pushing!)
    let ci_ent_skip_all = a64_cbz_placeholder(&mut w, 23);
    a64_mov(&mut w, 25, 24); // i = common
    let ci_ent_lp = w.len();
    a64_cmp(&mut w, 25, 22);
    let ci_ent_dn = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsl_imm(&mut w, 9, 25, 5);
    a64_add_imm(&mut w, 10, 23, 8);
    a64_add(&mut w, 26, 10, 9); // x26 = &ext_snap[i]
    a64_ldr(&mut w, 0, 26, 0); // enter closure
    let ci_ent_no_fn = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 16, 0, 16);
    w.push(0xD63F_0200); // blr x16
    patch_cbz_here(&mut w, ci_ent_no_fn, 0);
    a64_abs_load(&mut w, 9, BSS_EXTENT_SP);
    a64_cmp_imm(&mut w, 9, EXTENT_CAPACITY);
    let ci_ent_full = a64_bcond_placeholder(&mut w, 2);
    patch_bcond(&mut w, ci_ent_full, allocation_failed);
    a64_add_imm(&mut w, 10, 9, 1);
    a64_abs_store(&mut w, BSS_EXTENT_SP, 10, 11);
    a64_lsl_imm(&mut w, 9, 9, 5);
    a64_abs_lea(&mut w, 10, BSS_EXTENTS);
    a64_add(&mut w, 9, 9, 10);
    for off in [0u32, 8, 16, 24] {
        a64_ldr(&mut w, 11, 26, off);
        a64_str(&mut w, 11, 9, off);
    }
    a64_add_imm(&mut w, 25, 25, 1);
    a64_b_to(&mut w, ci_ent_lp);
    patch_bcond_here(&mut w, ci_ent_dn);
    patch_cbz_here(&mut w, ci_ent_skip_all, 23);
    // Restore shadow_top, handler stack (exact snapshot), scratch_sp, delim_sp
    a64_ldr(&mut w, 11, 19, 200);
    a64_abs_store(&mut w, BSS_SHADOW_TOP, 11, 12);
    a64_ldr(&mut w, 13, 19, 216); // packed
    a64_mov_imm64(&mut w, 14, 0xFFFF);
    a64_and(&mut w, 11, 13, 14); // saved_handler_sp
    a64_abs_store(&mut w, BSS_HANDLER_SP, 11, 12);
    let ci_hdl_z = a64_cbz_placeholder(&mut w, 11);
    a64_lsl_imm(&mut w, 9, 21, 4);
    a64_abs_lea(&mut w, 10, BSS_CONT_SNAPS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 9, 9, 8); // hdl_snap
    let ci_hdl_ns = a64_cbz_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 9, 9, 8);
    a64_abs_lea(&mut w, 10, BSS_HANDLERS);
    a64_lsl_imm(&mut w, 12, 11, 8); // saved_handler_sp * 256
    let ci_hd_lp = w.len();
    a64_ldr(&mut w, 15, 9, 0);
    a64_str(&mut w, 15, 10, 0);
    a64_add_imm(&mut w, 9, 9, 8);
    a64_add_imm(&mut w, 10, 10, 8);
    a64_sub_imm(&mut w, 12, 12, 8);
    a64_cbnz_to(&mut w, 12, ci_hd_lp);
    patch_cbz_here(&mut w, ci_hdl_z, 11);
    patch_cbz_here(&mut w, ci_hdl_ns, 9);
    a64_lsr_imm(&mut w, 11, 13, 32);
    a64_and(&mut w, 11, 11, 14); // saved_scratch_sp
    a64_abs_load(&mut w, 12, BSS_SCRATCH_SP);
    a64_cmp(&mut w, 12, 11);
    let ci_sc_ok = a64_bcond_placeholder(&mut w, 9);
    a64_abs_store(&mut w, BSS_SCRATCH_SP, 11, 12);
    a64_lsl_imm(&mut w, 11, 11, 3);
    a64_abs_lea(&mut w, 12, BSS_SCRATCH_MARKS);
    a64_add(&mut w, 11, 11, 12);
    a64_ldr(&mut w, 11, 11, 0);
    a64_abs_store(&mut w, BSS_SCRATCH_CUR, 11, 12);
    patch_bcond_here(&mut w, ci_sc_ok);
    a64_lsr_imm(&mut w, 11, 13, 48); // saved_delim_sp
    a64_abs_load(&mut w, 12, BSS_DELIM_SP);
    a64_cmp(&mut w, 12, 11);
    let ci_dl_ok2 = a64_bcond_placeholder(&mut w, 9);
    a64_abs_store(&mut w, BSS_DELIM_SP, 11, 12);
    patch_bcond_here(&mut w, ci_dl_ok2);
    a64_abs_lea(&mut w, 10, BSS_RESTORE_PLAN);
    a64_ldr(&mut w, 11, 19, 0);
    a64_str(&mut w, 11, 10, 0);
    a64_ldr(&mut w, 11, 19, 8);
    a64_add_imm(&mut w, 11, 11, 8); // skip 8-byte zero GC header on stack_buf
    a64_str(&mut w, 11, 10, 8);
    a64_ldr(&mut w, 11, 19, 16);
    a64_str(&mut w, 11, 10, 16);
    a64_str(&mut w, 20, 10, 24);
    for i in 0..22u32 {
        a64_ldr(&mut w, 11, 19, 24 + i * 8);
        a64_str(&mut w, 11, 10, 32 + i * 8);
    }
    a64_mov(&mut w, 0, 10);
    a64_ldp_post(&mut w, 25, 26);
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // `rt_push_extent(x0=enter, x1=exit, x2=protected)` & `rt_pop_extent()`
    // Calls enter() BEFORE pushing onto BSS_EXTENTS so an exception in enter() never runs exit()!
    let rt_push_extent = vaddr(&w);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_mov(&mut w, 19, 0);
    a64_mov(&mut w, 20, 1);
    a64_mov(&mut w, 21, 2);
    let no_en = a64_cbz_placeholder(&mut w, 19);
    a64_mov(&mut w, 0, 19);
    a64_ldr(&mut w, 16, 19, 16);
    a64_blr(&mut w, 16);
    patch_cbz_here(&mut w, no_en, 19);
    a64_abs_load(&mut w, 9, BSS_EXTENT_SP);
    a64_cmp_imm(&mut w, 9, EXTENT_CAPACITY);
    let e_full = a64_bcond_placeholder(&mut w, 2);
    patch_bcond(&mut w, e_full, allocation_failed);
    a64_add_imm(&mut w, 10, 9, 1);
    a64_abs_store(&mut w, BSS_EXTENT_SP, 10, 11);
    a64_abs_load(&mut w, 12, BSS_NEXT_EXTENT_ID);
    a64_add_imm(&mut w, 12, 12, 1);
    a64_abs_store(&mut w, BSS_NEXT_EXTENT_ID, 12, 11);
    a64_lsl_imm(&mut w, 9, 9, 5);
    a64_abs_lea(&mut w, 10, BSS_EXTENTS);
    a64_add(&mut w, 9, 9, 10);
    a64_str(&mut w, 19, 9, 0);
    a64_str(&mut w, 20, 9, 8);
    a64_str(&mut w, 21, 9, 16);
    a64_str(&mut w, 12, 9, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    let rt_pop_extent = vaddr(&w);
    a64_stp_pre(&mut w, 29, 30);
    a64_abs_load(&mut w, 9, BSS_EXTENT_SP);
    let ep_done = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_EXTENT_SP, 9, 10);
    // Drop abandoned exception handlers installed inside this popped extent (h.extent_sp > x9)
    let ci_hdl_lp = w.len();
    a64_abs_load(&mut w, 10, BSS_HANDLER_SP);
    let ci_hdl_dn1 = a64_cbz_placeholder(&mut w, 10);
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_lsl_imm(&mut w, 11, 10, 8); // *256
    a64_abs_lea(&mut w, 12, BSS_HANDLERS);
    a64_add(&mut w, 11, 11, 12);
    a64_ldr(&mut w, 12, 11, 136); // h.extent_sp
    a64_cmp(&mut w, 12, 9);
    let ci_hdl_dn2 = a64_bcond_placeholder(&mut w, 9); // b.ls (<= new_extent_sp)
    a64_abs_store(&mut w, BSS_HANDLER_SP, 10, 13);
    a64_b_to(&mut w, ci_hdl_lp);
    patch_cbz_here(&mut w, ci_hdl_dn1, 10);
    patch_bcond_here(&mut w, ci_hdl_dn2);
    a64_lsl_imm(&mut w, 9, 9, 5);
    a64_abs_lea(&mut w, 10, BSS_EXTENTS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 0, 9, 8);
    let no_ex = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 16, 0, 16);
    a64_blr(&mut w, 16);
    patch_cbz_here(&mut w, no_ex, 0);
    patch_cbz_here(&mut w, ep_done, 9);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    // `rt_enter_scratch(x0=stride, x1=len) -> x0` & `rt_exit_scratch()`
    let rt_enter_scratch = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_SCRATCH_CUR);
    a64_abs_load(&mut w, 10, BSS_SCRATCH_SP);
    a64_cmp_imm(&mut w, 10, SCRATCH_MARK_CAPACITY);
    let sm_full = a64_bcond_placeholder(&mut w, 2);
    patch_bcond(&mut w, sm_full, allocation_failed);
    // Checked 128-bit multiply + upper-bound guard (scratch arena <= 8 MiB) so add #31 & cur+size never wrap u64!
    w.push(0x9BC0_7C00 | (1 << 16) | (0 << 5) | 12); // umulh x12, x0, x1
    a64_cmp_imm(&mut w, 12, 0);
    let mul_hi_ov = a64_bcond_placeholder(&mut w, 1); // b.ne
    patch_bcond(&mut w, mul_hi_ov, allocation_failed);
    a64_mul(&mut w, 11, 0, 1);
    a64_mov_imm64(&mut w, 12, 16 * 1024 * 1024);
    a64_cmp(&mut w, 11, 12);
    let size_too_big = a64_bcond_placeholder(&mut w, 8); // b.hi
    patch_bcond(&mut w, size_too_big, allocation_failed);
    a64_add_imm(&mut w, 11, 11, 31);
    a64_mov_imm64(&mut w, 12, !15u64);
    a64_and(&mut w, 11, 11, 12);
    a64_add(&mut w, 11, 9, 11);
    a64_abs_load(&mut w, 12, BSS_SCRATCH_END);
    a64_cmp(&mut w, 11, 12);
    let sc_full = a64_bcond_placeholder(&mut w, 8);
    patch_bcond(&mut w, sc_full, allocation_failed);
    a64_add_imm(&mut w, 12, 10, 1);
    a64_abs_store(&mut w, BSS_SCRATCH_SP, 12, 13);
    a64_lsl_imm(&mut w, 10, 10, 3);
    a64_abs_lea(&mut w, 12, BSS_SCRATCH_MARKS);
    a64_add(&mut w, 10, 10, 12);
    a64_str(&mut w, 9, 10, 0);
    a64_abs_store(&mut w, BSS_SCRATCH_CUR, 11, 12);
    a64_str(&mut w, 1, 9, 8);
    a64_mov(&mut w, 0, 9);
    a64_ret(&mut w);

    let rt_exit_scratch = vaddr(&w);
    a64_abs_load(&mut w, 9, BSS_SCRATCH_SP);
    let es_done = a64_cbz_placeholder(&mut w, 9);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_abs_store(&mut w, BSS_SCRATCH_SP, 9, 10);
    a64_lsl_imm(&mut w, 9, 9, 3);
    a64_abs_lea(&mut w, 10, BSS_SCRATCH_MARKS);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 9, 9, 0);
    a64_abs_store(&mut w, BSS_SCRATCH_CUR, 9, 10);
    patch_cbz_here(&mut w, es_done, 9);
    a64_ret(&mut w);

    // -------------------------------------------------------------------------
    // 7. `rt_intrinsic(x0=op, x1=argc, x2=argv_ptr, x3=extra) -> x0`
    // -------------------------------------------------------------------------
    let io_open_read_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: cannot open file for reading");
    let io_open_write_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: cannot open file for writing");
    let io_bad_path_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: file path contains interior NUL byte");
    let io_read_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: cannot read file");
    let io_write_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: cannot write file");
    let io_close_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: cannot close file");
    let io_utf8_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: file contents are not valid UTF-8");
    let io_delete_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: cannot delete file");
    let io_dir_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: cannot create directory");
    let net_io_err = emit_a64_boxed_error(&mut w, base_vaddr, "IoError: network/process operation failed");
    let buf_ovf_err = emit_a64_boxed_error(&mut w, base_vaddr, "OutOfMemory: buffer size overflow");
    let nonsend_iso_err = emit_a64_boxed_error(&mut w, base_vaddr, "SendabilityError: cannot transfer non-sendable value across isolate boundary");
    let check_path_no_nul_word = emit_a64_check_path_no_nul(&mut w);
    let validate_utf8_a64_word = emit_a64_validate_utf8(&mut w);
    let parse_ipv4_port_word = emit_parse_ipv4_port_arm64(&mut w);
    let resolve_addr_word = emit_linux_resolve_addr_arm64(&mut w, base_vaddr, parse_ipv4_port_word);
    let rm_dir_at_word = emit_linux_rm_dir_at_arm64(&mut w);
    let big_div_err = emit_a64_boxed_error(&mut w, base_vaddr, "ArithmeticError: BigInt division by zero");
    let big_rem_err = emit_a64_boxed_error(&mut w, base_vaddr, "ArithmeticError: BigInt remainder by zero");
    let big_range_err = emit_a64_boxed_error(&mut w, base_vaddr, "ArithmeticError: BigInt out of I64 range");
    let restore_word = w.len();
    emit_aarch64_restore(&mut w);

    let [raise_big_div, raise_big_rem, raise_big_range] = [big_div_err, big_rem_err, big_range_err].map(|err| {
        let word = w.len();
        a64_mov_imm64(&mut w, 0, err);
        a64_bl_to(&mut w, raise_diag_word);
        a64_mov(&mut w, 11, 0);
        a64_b_to(&mut w, restore_word);
        word
    });
    let big_rt = crate::aarch64_bigint::emit_aarch64_bigint_runtime(
        &mut w, bump_alloc_word, raise_big_div, raise_big_rem, raise_big_range,
    );

    let rt_intrinsic = vaddr(&w);
    a64_stp_pre(&mut w, 29, 30);
    a64_stp_pre(&mut w, 19, 20);
    a64_stp_pre(&mut w, 21, 22);
    a64_stp_pre(&mut w, 23, 24);
    a64_stp_pre(&mut w, 25, 26);
    a64_stp_pre(&mut w, 27, 28);
    a64_mov(&mut w, 19, 0); // op
    a64_mov(&mut w, 20, 1); // argc
    a64_mov(&mut w, 21, 2); // argv_ptr
    a64_mov(&mut w, 22, 3); // extra

    let mut done_jumps = Vec::new();

    // Print / Println / Eprint / Eprintln
    for (op_val, fd, nl) in [
        (Intrinsic::Print as u32, 1u64, false),
        (Intrinsic::Println as u32, 1u64, true),
        (Intrinsic::Eprint as u32, 2u64, false),
        (Intrinsic::Eprintln as u32, 2u64, true),
    ] {
        a64_cmp_imm(&mut w, 19, op_val);
        let skip = a64_bcond_placeholder(&mut w, 1);
        a64_ldr(&mut w, 10, 21, 0); // arg0
        a64_cmp_imm(&mut w, 22, 16); // BigInt tag
        let not_big = a64_bcond_placeholder(&mut w, 1);
        a64_mov(&mut w, 0, 10);
        a64_bl_to(&mut w, big_rt.to_string);
        a64_mov(&mut w, 10, 0);
        a64_mov_imm64(&mut w, 22, 17);
        patch_bcond_here(&mut w, not_big);
        a64_cmp_imm(&mut w, 22, 17); // String tag
        let not_str = a64_bcond_placeholder(&mut w, 1);
        a64_mov_imm64(&mut w, 0, fd);
        a64_add_imm(&mut w, 1, 10, 16);
        a64_ldr(&mut w, 2, 10, 8);
        a64_syscall(&mut w, SYS_WRITE);
        let after_val = a64_b_placeholder(&mut w);
        patch_bcond_here(&mut w, not_str);
        // Format integer in x10 into BSS_DECIMAL_END backward
        a64_mov(&mut w, 11, 10);
        a64_mov_imm64(&mut w, 12, 0); // is_neg
        let unsigned_min = flisp_ir::native_type_tag(&Type::Int(IntWidth::U8)) as u32;
        a64_cmp_imm(&mut w, 22, unsigned_min);
        let is_uns = a64_bcond_placeholder(&mut w, 2); // b.hs
        let is_pos = a64_tbz_sign(&mut w, 11);
        a64_sub(&mut w, 11, 31, 11); // neg x11
        a64_mov_imm64(&mut w, 12, 1);
        patch_bcond_here(&mut w, is_uns);
        patch_tbnz_here(&mut w, is_pos);
        a64_abs_lea(&mut w, 13, BSS_DECIMAL_END);
        a64_mov_imm64(&mut w, 14, 10);
        let d_loop = w.len();
        a64_udiv(&mut w, 15, 11, 14);
        a64_msub(&mut w, 16, 15, 14, 11); // rem
        a64_add_imm(&mut w, 16, 16, u32::from(b'0'));
        a64_sub_imm(&mut w, 13, 13, 1);
        w.push(0x3900_01B0); // strb w16, [x13]
        a64_mov(&mut w, 11, 15);
        a64_cbnz_to(&mut w, 11, d_loop);
        let no_sign = a64_cbz_placeholder(&mut w, 12);
        a64_sub_imm(&mut w, 13, 13, 1);
        a64_mov_imm64(&mut w, 16, u64::from(b'-'));
        w.push(0x3900_01B0);
        patch_cbz_here(&mut w, no_sign, 12);
        a64_mov_imm64(&mut w, 0, fd);
        a64_mov(&mut w, 1, 13);
        a64_abs_lea(&mut w, 2, BSS_DECIMAL_END);
        a64_sub(&mut w, 2, 2, 13);
        a64_syscall(&mut w, SYS_WRITE);
        patch_b_here(&mut w, after_val);
        if nl {
            a64_mov_imm64(&mut w, 9, u64::from(b'\n'));
            a64_abs_store(&mut w, BSS_RUNTIME_SCRATCH, 9, 10);
            a64_mov_imm64(&mut w, 0, fd);
            a64_abs_lea(&mut w, 1, BSS_RUNTIME_SCRATCH);
            a64_mov_imm64(&mut w, 2, 1);
            a64_syscall(&mut w, SYS_WRITE);
        }
        a64_mov_imm64(&mut w, 0, 0);
        done_jumps.push(a64_b_placeholder(&mut w));
        patch_bcond_here(&mut w, skip);
    }

    // ProcessExit
    a64_cmp_imm(&mut w, 19, Intrinsic::ProcessExit as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    a64_syscall(&mut w, SYS_EXIT_GROUP);
    patch_bcond_here(&mut w, skip);

    // ArgsCount
    a64_cmp_imm(&mut w, 19, Intrinsic::ArgsCount as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_abs_load(&mut w, 0, BSS_ARGC);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // ArgsGet(idx)
    a64_cmp_imm(&mut w, 19, Intrinsic::ArgsGet as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_abs_load(&mut w, 10, BSS_ARGC);
    a64_cmp(&mut w, 9, 10);
    let ok = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_mov_imm64(&mut w, 0, 1);
    a64_syscall(&mut w, SYS_EXIT_GROUP);
    patch_bcond_here(&mut w, ok);
    a64_abs_load(&mut w, 10, BSS_ARGV);
    a64_lsl_imm(&mut w, 9, 9, 3);
    a64_add(&mut w, 10, 10, 9);
    a64_ldr(&mut w, 0, 10, 0); // cstr
    a64_mov_imm64(&mut w, 1, 0);
    let sl_loop = w.len();
    w.push(0x3861_6809); // ldrb w9, [x0, x1]
    let sl_done = a64_cbz_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 1, 1, 1);
    a64_b_to(&mut w, sl_loop);
    patch_cbz_here(&mut w, sl_done, 9);
    a64_bl_to(&mut w, rt_alloc_string_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // StrEq(a, b)
    a64_cmp_imm(&mut w, 19, Intrinsic::StrEq as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_ldr(&mut w, 10, 21, 8);
    a64_ldr(&mut w, 11, 9, 8);
    a64_ldr(&mut w, 12, 10, 8);
    a64_mov_imm64(&mut w, 0, 0);
    a64_cmp(&mut w, 11, 12);
    let ne1 = a64_bcond_placeholder(&mut w, 1);
    a64_add_imm(&mut w, 9, 9, 16);
    a64_add_imm(&mut w, 10, 10, 16);
    let eq_done = a64_cbz_placeholder(&mut w, 11);
    let eq_loop = w.len();
    w.push(0x3840_152D); // ldrb w13, [x9], #1
    w.push(0x3840_154E); // ldrb w14, [x10], #1
    a64_cmp(&mut w, 13, 14);
    let ne2 = a64_bcond_placeholder(&mut w, 1);
    a64_sub_imm(&mut w, 11, 11, 1);
    a64_cbnz_to(&mut w, 11, eq_loop);
    patch_cbz_here(&mut w, eq_done, 11);
    a64_mov_imm64(&mut w, 0, 1);
    patch_bcond_here(&mut w, ne1);
    patch_bcond_here(&mut w, ne2);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // StrConcat(a, b)
    a64_cmp_imm(&mut w, 19, Intrinsic::StrConcat as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_ldr(&mut w, 10, 21, 8);
    a64_ldr(&mut w, 1, 9, 8);
    a64_ldr(&mut w, 2, 10, 8);
    a64_add(&mut w, 3, 1, 2); // total_len
    a64_add_imm(&mut w, 0, 3, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, STRING_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 3, 0, 8);
    a64_add_imm(&mut w, 10, 0, 16);
    a64_ldr(&mut w, 11, 21, 0);
    a64_add_imm(&mut w, 11, 11, 16);
    let ca_done = a64_cbz_placeholder(&mut w, 1);
    let ca_loop = w.len();
    w.push(0x3840_156D);
    w.push(0x3800_154D);
    a64_sub_imm(&mut w, 1, 1, 1);
    a64_cbnz_to(&mut w, 1, ca_loop);
    patch_cbz_here(&mut w, ca_done, 1);
    a64_ldr(&mut w, 11, 21, 8);
    a64_add_imm(&mut w, 11, 11, 16);
    let cb_done = a64_cbz_placeholder(&mut w, 2);
    let cb_loop = w.len();
    w.push(0x3840_156D);
    w.push(0x3800_154D);
    a64_sub_imm(&mut w, 2, 2, 1);
    a64_cbnz_to(&mut w, 2, cb_loop);
    patch_cbz_here(&mut w, cb_done, 2);
    w.push(0x3900_015F); // NUL
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // FileRead / FileReadBytes (NUL-checked path, EINTR retry, geometric growth, error checks, strict UTF-8 for FileRead)
    a64_cmp_imm(&mut w, 19, Intrinsic::FileRead as u32);
    let fr_go = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 19, Intrinsic::FileReadBytes as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    patch_bcond_here(&mut w, fr_go);
    a64_ldr(&mut w, 10, 21, 0); // path
    a64_mov(&mut w, 0, 10);
    a64_bl_to(&mut w, check_path_no_nul_word);
    let fr_bad_path = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 10, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64); // AT_FDCWD
    a64_add_imm(&mut w, 1, 10, 16);
    a64_mov_imm64(&mut w, 2, 0); // O_RDONLY
    a64_mov_imm64(&mut w, 3, 0);
    a64_syscall(&mut w, SYS_OPENAT);
    let fr_open_fail = a64_tbnz_sign(&mut w, 0);
    a64_mov(&mut w, 1, 0); // fd in x1
    a64_mov_imm64(&mut w, 0, 4096 + 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 2, 0); // obj ptr in x2
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 2, 0);
    a64_str(&mut w, 31, 2, 8);
    a64_mov_imm64(&mut w, 3, 0); // total read
    a64_mov_imm64(&mut w, 4, 4096); // cap
    let fr_loop = w.len();
    a64_sub(&mut w, 10, 4, 3);
    let fr_need_grow = a64_cbz_placeholder(&mut w, 10);
    a64_add_imm(&mut w, 9, 2, 16);
    a64_add(&mut w, 9, 9, 3);
    a64_stp_pre(&mut w, 1, 2);
    a64_stp_pre(&mut w, 3, 4);
    a64_mov(&mut w, 0, 1);
    a64_mov(&mut w, 1, 9);
    a64_mov(&mut w, 2, 10);
    a64_syscall(&mut w, SYS_READ);
    a64_ldp_post(&mut w, 3, 4);
    a64_ldp_post(&mut w, 1, 2);
    let fr_eof = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, (-4i64) as u64); // -EINTR
    a64_cmp(&mut w, 0, 9);
    let fr_eintr = a64_bcond_placeholder(&mut w, 0);
    patch_bcond(&mut w, fr_eintr, fr_loop);
    let fr_read_err = a64_tbnz_sign(&mut w, 0);
    a64_add(&mut w, 3, 3, 0);
    a64_b_to(&mut w, fr_loop);
    // Geometric growth on full buffer (probe 1 byte first to avoid unnecessary realloc at EOF)
    patch_cbz_here(&mut w, fr_need_grow, 10);
    w.push(0xD100_43FF); // sub sp, sp, #16
    let fr_probe_lp = w.len();
    a64_stp_pre(&mut w, 1, 2);
    a64_stp_pre(&mut w, 3, 4);
    a64_mov(&mut w, 0, 1);
    w.push(0x9100_83E1); // add x1, sp, #32 (probe byte slot above saved pairs)
    a64_mov_imm64(&mut w, 2, 1);
    a64_syscall(&mut w, SYS_READ);
    a64_ldp_post(&mut w, 3, 4);
    a64_ldp_post(&mut w, 1, 2);
    let fr_probe_eof = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, (-4i64) as u64);
    a64_cmp(&mut w, 0, 9);
    let fr_probe_eintr = a64_bcond_placeholder(&mut w, 0);
    patch_bcond(&mut w, fr_probe_eintr, fr_probe_lp);
    let fr_probe_err = a64_tbnz_sign(&mut w, 0);
    // Grow: new_cap = cap * 2 + 4096
    a64_add(&mut w, 4, 4, 4);
    a64_mov_imm64(&mut w, 9, 4096);
    a64_add(&mut w, 4, 4, 9);
    a64_add_imm(&mut w, 0, 4, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 31, 0, 8);
    // Copy x3 bytes from x2+16 to x0+16, append probed byte from [sp]
    a64_add_imm(&mut w, 10, 0, 16);
    a64_add_imm(&mut w, 11, 2, 16);
    a64_mov(&mut w, 12, 3);
    let fr_cp_dn = a64_cbz_placeholder(&mut w, 12);
    let fr_cp_lp = w.len();
    w.push(0x3840_156D); // ldrb w13, [x11], #1
    w.push(0x3800_154D); // strb w13, [x10], #1
    a64_sub_imm(&mut w, 12, 12, 1);
    a64_cbnz_to(&mut w, 12, fr_cp_lp);
    patch_cbz_here(&mut w, fr_cp_dn, 12);
    w.push(0x3940_03ED); // ldrb w13, [sp]
    w.push(0x3900_014D); // strb w13, [x10]
    w.push(0x9100_43FF); // add sp, sp, #16
    a64_add_imm(&mut w, 3, 3, 1);
    a64_mov(&mut w, 2, 0);
    a64_b_to(&mut w, fr_loop);
    patch_cbz_here(&mut w, fr_probe_eof, 0);
    w.push(0x9100_43FF); // add sp, sp, #16
    patch_cbz_here(&mut w, fr_eof, 0);
    a64_stp_pre(&mut w, 2, 3);
    a64_mov(&mut w, 0, 1);
    a64_syscall(&mut w, SYS_CLOSE);
    a64_ldp_post(&mut w, 2, 3);
    let fr_close_fail = a64_tbnz_sign(&mut w, 0);
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_cmp_imm(&mut w, 19, Intrinsic::FileReadBytes as u32);
    let fr_is_bytes = a64_bcond_placeholder(&mut w, 0);
    a64_stp_pre(&mut w, 2, 3);
    a64_add_imm(&mut w, 0, 2, 16);
    a64_mov(&mut w, 1, 3);
    a64_bl_to(&mut w, validate_utf8_a64_word);
    a64_ldp_post(&mut w, 2, 3);
    let fr_bad_utf8 = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, STRING_HEADER);
    patch_bcond_here(&mut w, fr_is_bytes);
    a64_str(&mut w, 9, 2, 0);
    a64_str(&mut w, 3, 2, 8);
    a64_add_imm(&mut w, 10, 2, 16);
    a64_add(&mut w, 10, 10, 3);
    w.push(0x3900_015F);
    a64_mov(&mut w, 0, 2);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_tbnz_here(&mut w, fr_probe_err);
    w.push(0x9100_43FF); // add sp, sp, #16
    patch_tbnz_here(&mut w, fr_read_err);
    a64_mov(&mut w, 0, 1);
    a64_syscall(&mut w, SYS_CLOSE);
    a64_mov_imm64(&mut w, 0, io_read_err);
    let fr_raise_b1 = a64_b_placeholder(&mut w);
    patch_cbz_here(&mut w, fr_bad_path, 0);
    a64_mov_imm64(&mut w, 0, io_bad_path_err);
    let fr_raise_b2 = a64_b_placeholder(&mut w);
    patch_tbnz_here(&mut w, fr_close_fail);
    a64_mov_imm64(&mut w, 0, io_close_err);
    let fr_raise_b3 = a64_b_placeholder(&mut w);
    patch_cbz_here(&mut w, fr_bad_utf8, 0);
    a64_mov_imm64(&mut w, 0, io_utf8_err);
    let fr_raise_b4 = a64_b_placeholder(&mut w);
    patch_tbnz_here(&mut w, fr_open_fail);
    a64_mov_imm64(&mut w, 0, io_open_read_err);
    patch_b_here(&mut w, fr_raise_b1);
    patch_b_here(&mut w, fr_raise_b2);
    patch_b_here(&mut w, fr_raise_b3);
    patch_b_here(&mut w, fr_raise_b4);
    a64_bl_to(&mut w, raise_diag_word);
    a64_mov(&mut w, 11, 0);
    a64_b_to(&mut w, restore_word);
    patch_bcond_here(&mut w, skip);

    // FileWrite / FileWriteBytes / PublishArtifact (NUL-checked path, EINTR retry, write/close error checks)
    a64_cmp_imm(&mut w, 19, Intrinsic::FileWrite as u32);
    let fw_go = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 19, Intrinsic::FileWriteBytes as u32);
    let fwb_go = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 19, Intrinsic::PublishArtifact as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    patch_bcond_here(&mut w, fw_go);
    patch_bcond_here(&mut w, fwb_go);
    a64_ldr(&mut w, 10, 21, 0);
    a64_mov(&mut w, 0, 10);
    a64_bl_to(&mut w, check_path_no_nul_word);
    let fw_bad_path = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 10, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 10, 16);
    a64_mov_imm64(&mut w, 2, 0x241); // O_WRONLY|O_CREAT|O_TRUNC
    a64_mov_imm64(&mut w, 3, 0o644);
    a64_syscall(&mut w, SYS_OPENAT);
    let fw_open_fail = a64_tbnz_sign(&mut w, 0);
    a64_mov(&mut w, 1, 0); // fd
    a64_ldr(&mut w, 10, 21, 8); // payload
    a64_ldr(&mut w, 2, 10, 8); // len
    a64_sub_imm(&mut w, 11, 22, 27);
    a64_cmp_imm(&mut w, 11, 2);
    let fw_inline = a64_bcond_placeholder(&mut w, 8); // b.hi
    a64_ldr(&mut w, 3, 10, 16);
    let fw_ptr_ok = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, fw_inline);
    a64_add_imm(&mut w, 3, 10, 16);
    patch_b_here(&mut w, fw_ptr_ok);
    let fw_loop = w.len();
    let fw_done = a64_cbz_placeholder(&mut w, 2);
    a64_stp_pre(&mut w, 1, 2);
    a64_stp_pre(&mut w, 3, 4);
    a64_mov(&mut w, 0, 1);
    a64_mov(&mut w, 1, 3);
    a64_syscall(&mut w, SYS_WRITE);
    a64_ldp_post(&mut w, 3, 4);
    a64_ldp_post(&mut w, 1, 2);
    a64_mov_imm64(&mut w, 9, (-4i64) as u64);
    a64_cmp(&mut w, 0, 9);
    let fw_eintr = a64_bcond_placeholder(&mut w, 0);
    patch_bcond(&mut w, fw_eintr, fw_loop);
    let fw_write_fail = a64_tbnz_sign(&mut w, 0);
    a64_add(&mut w, 3, 3, 0);
    a64_sub(&mut w, 2, 2, 0);
    a64_b_to(&mut w, fw_loop);
    patch_cbz_here(&mut w, fw_done, 2);
    a64_mov(&mut w, 0, 1);
    a64_syscall(&mut w, SYS_CLOSE);
    let fw_close_fail = a64_tbnz_sign(&mut w, 0);
    // PublishArtifact(path, bytes, exec): apply 0o755 via SYS_FCHMODAT when exec != 0.
    a64_cmp_imm(&mut w, 19, Intrinsic::PublishArtifact as u32);
    let pub_no_chmod1 = a64_bcond_placeholder(&mut w, 1);
    a64_cmp_imm(&mut w, 20, 3);
    let pub_no_chmod2 = a64_bcond_placeholder(&mut w, 11); // b.lt
    a64_ldr(&mut w, 9, 21, 16);
    let pub_no_chmod3 = a64_cbz_placeholder(&mut w, 9);
    a64_ldr(&mut w, 10, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64); // AT_FDCWD
    a64_add_imm(&mut w, 1, 10, 16); // cstr path
    a64_mov_imm64(&mut w, 2, 0o755);
    a64_mov_imm64(&mut w, 3, 0);
    a64_syscall(&mut w, SYS_FCHMODAT);
    let pub_chmod_fail = a64_tbnz_sign(&mut w, 0);
    patch_bcond_here(&mut w, pub_no_chmod1);
    patch_bcond_here(&mut w, pub_no_chmod2);
    patch_cbz_here(&mut w, pub_no_chmod3, 9);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_tbnz_here(&mut w, fw_write_fail);
    a64_mov(&mut w, 0, 1);
    a64_syscall(&mut w, SYS_CLOSE);
    patch_tbnz_here(&mut w, pub_chmod_fail);
    a64_mov_imm64(&mut w, 0, io_write_err);
    let fw_raise_b1 = a64_b_placeholder(&mut w);
    patch_cbz_here(&mut w, fw_bad_path, 0);
    a64_mov_imm64(&mut w, 0, io_bad_path_err);
    let fw_raise_b2 = a64_b_placeholder(&mut w);
    patch_tbnz_here(&mut w, fw_close_fail);
    a64_mov_imm64(&mut w, 0, io_close_err);
    let fw_raise_b3 = a64_b_placeholder(&mut w);
    patch_tbnz_here(&mut w, fw_open_fail);
    a64_mov_imm64(&mut w, 0, io_open_write_err);
    patch_b_here(&mut w, fw_raise_b1);
    patch_b_here(&mut w, fw_raise_b2);
    patch_b_here(&mut w, fw_raise_b3);
    a64_bl_to(&mut w, raise_diag_word);
    a64_mov(&mut w, 11, 0);
    a64_b_to(&mut w, restore_word);
    patch_bcond_here(&mut w, skip);

    // CellNew
    a64_cmp_imm(&mut w, 19, Intrinsic::CellNew as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 0, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, CELL_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_ldr(&mut w, 9, 21, 0);
    a64_str(&mut w, 9, 0, 8);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // CellSet
    a64_cmp_imm(&mut w, 19, Intrinsic::CellSet as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    a64_ldr(&mut w, 1, 21, 8);
    a64_str(&mut w, 1, 0, 8);
    a64_bl_to(&mut w, (rt_write_barrier - base_vaddr as usize) / 4);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // BufNew / BufNewZeroed
    a64_cmp_imm(&mut w, 19, Intrinsic::BufNew as u32);
    let bn_go = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 19, Intrinsic::BufNewZeroed as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    patch_bcond_here(&mut w, bn_go);
    a64_ldr(&mut w, 1, 21, 0); // len
    a64_mov_imm64(&mut w, 2, 0xFF);
    a64_and(&mut w, 2, 22, 2); // stride
    w.push(0x9BC2_7C29); // umulh x9, x1, x2
    a64_mul(&mut w, 0, 1, 2);
    let bn_ovf1 = a64_cbnz_placeholder(&mut w, 9);
    w.push(0xB100_4000); // adds x0, x0, #16
    let bn_ovf2 = a64_bcond_placeholder(&mut w, 2); // b.cs (carry)
    a64_mov_imm64(&mut w, 9, u64::MAX - 4143);
    a64_cmp(&mut w, 0, 9);
    let bn_size_ok = a64_bcond_placeholder(&mut w, 9); // b.ls (<= max safe bump_alloc size)
    patch_cbnz_here(&mut w, bn_ovf1, 9);
    patch_bcond_here(&mut w, bn_ovf2);
    a64_mov_imm64(&mut w, 0, buf_ovf_err);
    a64_bl_to(&mut w, raise_diag_word);
    a64_mov(&mut w, 11, 0);
    a64_b_to(&mut w, restore_word);
    patch_bcond_here(&mut w, bn_size_ok);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_str(&mut w, 1, 0, 8);
    a64_mov_imm64(&mut w, 10, PTR_FREE_BUF_HEADER);
    a64_mov_imm64(&mut w, 9, 0x900);
    a64_and(&mut w, 9, 22, 9); // meta & 0x900 (is_ref | is_standalone_ref)
    let bn_ptr_free = a64_cbz_placeholder(&mut w, 9);
    a64_mov_imm64(&mut w, 10, REF_BUF_HEADER);
    patch_cbz_here(&mut w, bn_ptr_free, 9);
    a64_str(&mut w, 10, 0, 0);
    a64_cmp_imm(&mut w, 19, Intrinsic::BufNewZeroed as u32);
    let bn_zero = a64_bcond_placeholder(&mut w, 0);
    a64_ldr(&mut w, 9, 21, 8); // init
    a64_add_imm(&mut w, 10, 0, 16);
    let bn_empty = a64_cbz_placeholder(&mut w, 1);
    let bn_loop = w.len();
    a64_cmp_imm(&mut w, 2, 1);
    let s1 = a64_bcond_placeholder(&mut w, 1);
    w.push(0x3900_0149); // strb w9, [x10]
    let d1 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, s1);
    a64_cmp_imm(&mut w, 2, 2);
    let s2 = a64_bcond_placeholder(&mut w, 1);
    w.push(0x7900_0149); // strh w9, [x10]
    let d2 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, s2);
    a64_cmp_imm(&mut w, 2, 4);
    let s4 = a64_bcond_placeholder(&mut w, 1);
    w.push(0xB900_0149); // str w9, [x10]
    let d4 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, s4);
    a64_str(&mut w, 9, 10, 0);
    for j in [d1, d2, d4] {
        patch_b_here(&mut w, j);
    }
    a64_add(&mut w, 10, 10, 2);
    a64_sub_imm(&mut w, 1, 1, 1);
    a64_cbnz_to(&mut w, 1, bn_loop);
    patch_cbz_here(&mut w, bn_empty, 1);
    patch_bcond_here(&mut w, bn_zero);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // BufAsSlice / BufAsReadSlice (32B: [+0]=SLICE_HEADER, [+8]=len, [+16]=data_ptr, [+24]=owner)
    for op_val in [Intrinsic::BufAsSlice as u32, Intrinsic::BufAsReadSlice as u32] {
        a64_cmp_imm(&mut w, 19, op_val);
        let skip = a64_bcond_placeholder(&mut w, 1);
        a64_ldr(&mut w, 1, 21, 0); // owner
        a64_mov_imm64(&mut w, 0, 32);
        a64_bl_to(&mut w, bump_alloc_word);
        a64_mov_imm64(&mut w, 9, SLICE_HEADER);
        a64_str(&mut w, 9, 0, 0);
        a64_ldr(&mut w, 9, 1, 8);
        a64_str(&mut w, 9, 0, 8);
        a64_add_imm(&mut w, 9, 1, 16);
        a64_str(&mut w, 9, 0, 16);
        a64_str(&mut w, 1, 0, 24);
        done_jumps.push(a64_b_placeholder(&mut w));
        patch_bcond_here(&mut w, skip);
    }

    // SliceSub (32B: [+0]=SLICE_HEADER, preserves [+24]=owner)
    a64_cmp_imm(&mut w, 19, Intrinsic::SliceSub as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 1, 21, 0);
    a64_ldr(&mut w, 2, 21, 8); // start
    a64_ldr(&mut w, 3, 21, 16); // end
    a64_sub(&mut w, 3, 3, 2);
    a64_mul(&mut w, 2, 2, 22); // start * stride
    a64_mov_imm64(&mut w, 0, 32);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, SLICE_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 3, 0, 8);
    a64_ldr(&mut w, 9, 1, 16);
    a64_add(&mut w, 9, 9, 2);
    a64_str(&mut w, 9, 0, 16);
    a64_ldr(&mut w, 9, 1, 24);
    a64_str(&mut w, 9, 0, 24);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // BufFreeze
    a64_cmp_imm(&mut w, 19, Intrinsic::BufFreeze as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 9, 0xFF);
    a64_and(&mut w, 22, 22, 9);
    a64_ldr(&mut w, 1, 21, 0);
    a64_ldr(&mut w, 2, 1, 8); // len
    a64_mul(&mut w, 3, 2, 22); // byte_len
    a64_add_imm(&mut w, 0, 3, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 10, PTR_FREE_FROZEN_HEADER);
    a64_ldr(&mut w, 9, 1, 0);
    a64_cmp_imm(&mut w, 9, REF_BUF_HEADER as u32);
    let bf_is_pf = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 10, REF_FROZEN_HEADER);
    patch_bcond_here(&mut w, bf_is_pf);
    a64_str(&mut w, 10, 0, 0);
    a64_str(&mut w, 2, 0, 8);
    a64_add_imm(&mut w, 10, 0, 24);
    a64_str(&mut w, 10, 0, 16);
    a64_add_imm(&mut w, 11, 1, 16);
    let bf_done = a64_cbz_placeholder(&mut w, 3);
    let bf_loop = w.len();
    w.push(0x3840_156D);
    w.push(0x3800_154D);
    a64_sub_imm(&mut w, 3, 3, 1);
    a64_cbnz_to(&mut w, 3, bf_loop);
    patch_cbz_here(&mut w, bf_done, 3);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // FrozenAsReadSlice (32B slice descriptor `[SLICE_HEADER | len | data_ptr | fb]` so SliceSub retains fb!)
    a64_cmp_imm(&mut w, 19, Intrinsic::FrozenAsReadSlice as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 1, 21, 0); // fb
    a64_mov_imm64(&mut w, 0, 32);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, SLICE_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_ldr(&mut w, 9, 1, 8); // len
    a64_str(&mut w, 9, 0, 8);
    a64_ldr(&mut w, 9, 1, 16); // data_ptr
    a64_str(&mut w, 9, 0, 16);
    a64_str(&mut w, 1, 0, 24); // owner = fb!
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // Identical
    a64_cmp_imm(&mut w, 19, Intrinsic::Identical as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_ldr(&mut w, 10, 21, 8);
    a64_cmp(&mut w, 9, 10);
    w.push(0x9A9F_17E0); // cset x0, eq
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // IdentityHash(obj) -> stable 30-bit header-cached seed (preserved across GC evacuation!) + splitmix64
    a64_cmp_imm(&mut w, 19, Intrinsic::IdentityHash as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    let idh_d1 = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, 15);
    a64_and(&mut w, 9, 0, 9);
    let idh_d2 = a64_cbnz_placeholder(&mut w, 9);
    a64_abs_load(&mut w, 9, BSS_HEAP_BASE);
    a64_sub(&mut w, 10, 0, 9);
    a64_cmp_imm(&mut w, 10, 16);
    let idh_d3 = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_abs_load(&mut w, 11, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 11, 11, 7);
    a64_cmp(&mut w, 10, 11);
    let idh_d4 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_sub_imm(&mut w, 11, 0, 16);
    a64_ldr(&mut w, 12, 11, 8);
    a64_lsr_imm(&mut w, 12, 12, 32);
    a64_mov_imm64(&mut w, 13, GC_MAGIC_HI);
    a64_cmp(&mut w, 12, 13);
    let idh_d5 = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 12, 11, 0); // [obj - 16]
    a64_lsr_imm(&mut w, 13, 12, 32);
    a64_mov_imm64(&mut w, 14, 0x1FFF_FFFF);
    a64_and(&mut w, 13, 13, 14);
    let idh_have = a64_cbnz_placeholder(&mut w, 13);
    a64_abs_load(&mut w, 13, BSS_ID_HASH_NEXT);
    a64_add_imm(&mut w, 13, 13, 1);
    a64_and(&mut w, 13, 13, 14);
    let idh_nz = a64_cbnz_placeholder(&mut w, 13);
    a64_mov_imm64(&mut w, 13, 1);
    patch_cbnz_here(&mut w, idh_nz, 13);
    a64_abs_store(&mut w, BSS_ID_HASH_NEXT, 13, 15);
    a64_lsl_imm(&mut w, 15, 13, 32);
    a64_orr(&mut w, 12, 12, 15);
    a64_str(&mut w, 12, 11, 0);
    patch_cbnz_here(&mut w, idh_have, 13);
    a64_mov(&mut w, 0, 13);
    patch_cbz_here(&mut w, idh_d1, 0);
    patch_cbnz_here(&mut w, idh_d2, 9);
    patch_bcond_here(&mut w, idh_d3);
    patch_bcond_here(&mut w, idh_d4);
    patch_bcond_here(&mut w, idh_d5);
    a64_lsr_imm(&mut w, 9, 0, 30);
    w.push(0xCA09_0000); // eor x0, x0, x9
    a64_mov_imm64(&mut w, 9, 0xbf58476d1ce4e5b9u64);
    w.push(0x9B09_7C00); // mul x0, x0, x9
    a64_lsr_imm(&mut w, 9, 0, 27);
    w.push(0xCA09_0000); // eor x0, x0, x9
    a64_mov_imm64(&mut w, 9, 0x94d049bb133111ebu64);
    w.push(0x9B09_7C00); // mul x0, x0, x9
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // StrFromBytes(buf: Buffer/FrozenBuffer/Slice/ReadSlice U8) -> String
    // Lossy WHATWG maximal-subpart U+FFFD UTF-8 decoding (matches hosted Utf8Chunks, non-raising).
    a64_cmp_imm(&mut w, 19, Intrinsic::StrFromBytes as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_add_imm(&mut w, 0, 9, 16); // default inline Buffer payload ptr
    a64_cmp_imm(&mut w, 22, 27); // FrozenBuffer=27, Slice=28, ReadSlice=29 store indirect data_ptr at +16
    let sfb_inline1 = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_cmp_imm(&mut w, 22, 29);
    let sfb_inline2 = a64_bcond_placeholder(&mut w, 8); // b.hi
    a64_ldr(&mut w, 0, 9, 16);
    patch_bcond_here(&mut w, sfb_inline1);
    patch_bcond_here(&mut w, sfb_inline2);
    a64_ldr(&mut w, 1, 9, 8);
    a64_add(&mut w, 1, 0, 1); // src_end
    a64_mov_imm64(&mut w, 2, 0); // measure-only
    a64_bl_to(&mut w, utf8_lossy_word); // x0 = out_len, x1 = any_bad
    a64_mov(&mut w, 23, 0); // save out_len
    let sfb_lossy = a64_cbnz_placeholder(&mut w, 1);
    // Fast path: 100% valid UTF-8
    a64_ldr(&mut w, 9, 21, 0);
    a64_add_imm(&mut w, 0, 9, 16);
    a64_cmp_imm(&mut w, 22, 27);
    let sfb_f1 = a64_bcond_placeholder(&mut w, 3);
    a64_cmp_imm(&mut w, 22, 29);
    let sfb_f2 = a64_bcond_placeholder(&mut w, 8);
    a64_ldr(&mut w, 0, 9, 16);
    patch_bcond_here(&mut w, sfb_f1);
    patch_bcond_here(&mut w, sfb_f2);
    a64_ldr(&mut w, 1, 9, 8);
    a64_bl_to(&mut w, rt_alloc_string_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    // Slow path: allocate out_len and decode with WHATWG U+FFFD maximal subparts
    patch_cbnz_here(&mut w, sfb_lossy, 1);
    a64_add_imm(&mut w, 0, 23, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 24, 0); // str_obj
    a64_mov_imm64(&mut w, 9, STRING_HEADER);
    a64_str(&mut w, 9, 24, 0);
    a64_str(&mut w, 23, 24, 8);
    a64_ldr(&mut w, 9, 21, 0); // reload source after potential GC
    a64_add_imm(&mut w, 0, 9, 16);
    a64_cmp_imm(&mut w, 22, 27);
    let sfb_s1 = a64_bcond_placeholder(&mut w, 3);
    a64_cmp_imm(&mut w, 22, 29);
    let sfb_s2 = a64_bcond_placeholder(&mut w, 8);
    a64_ldr(&mut w, 0, 9, 16);
    patch_bcond_here(&mut w, sfb_s1);
    patch_bcond_here(&mut w, sfb_s2);
    a64_ldr(&mut w, 1, 9, 8);
    a64_add(&mut w, 1, 0, 1);
    a64_add_imm(&mut w, 2, 24, 16);
    a64_bl_to(&mut w, utf8_lossy_word);
    w.push(0x3900_005F); // strb wzr, [x2, #0]
    a64_mov(&mut w, 0, 24);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // FlushStdout
    a64_cmp_imm(&mut w, 19, Intrinsic::FlushStdout as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // GcCollect -> invoke full Major Immix mark-region collector!
    a64_cmp_imm(&mut w, 19, Intrinsic::GcCollect as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 0, 1); // force_major = 1
    a64_bl_to(&mut w, gc_collect_word);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // GcLiveBytes
    a64_cmp_imm(&mut w, 19, Intrinsic::GcLiveBytes as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_abs_load(&mut w, 0, BSS_HEAP_ALLOCATED);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // FileExists / IsDir / IsFile via SYS_NEWFSTATAT (79)
    // AArch64 struct stat is 128 bytes; st_mode (u32) is at offset +16.
    for (op_val, mode) in [
        (Intrinsic::FileExists as u32, 0),
        (Intrinsic::IsDir as u32, 1),
        (Intrinsic::IsFile as u32, 2),
    ] {
        a64_cmp_imm(&mut w, 19, op_val);
        let skip = a64_bcond_placeholder(&mut w, 1);
        a64_sub_sp(&mut w, 128);
        a64_ldr(&mut w, 10, 21, 0);
        a64_mov_imm64(&mut w, 0, (-100i64) as u64);
        a64_add_imm(&mut w, 1, 10, 16);
        a64_mov_from_sp(&mut w, 2);
        a64_mov_imm64(&mut w, 3, 0);
        a64_syscall(&mut w, SYS_NEWFSTATAT);
        let st_fail = a64_tbnz_sign(&mut w, 0);
        match mode {
            0 => {
                a64_mov_imm64(&mut w, 0, 1);
            }
            1 => {
                w.push(0xB940_13E9); // ldr w9, [sp, #16]
                a64_mov_imm64(&mut w, 10, 0o170000);
                a64_and(&mut w, 9, 9, 10);
                a64_mov_imm64(&mut w, 10, 0o040000);
                a64_cmp(&mut w, 9, 10);
                w.push(0x9A9F_17E0); // cset x0, eq
            }
            _ => {
                w.push(0xB940_13E9); // ldr w9, [sp, #16]
                a64_mov_imm64(&mut w, 10, 0o170000);
                a64_and(&mut w, 9, 9, 10);
                a64_mov_imm64(&mut w, 10, 0o100000);
                a64_cmp(&mut w, 9, 10);
                w.push(0x9A9F_17E0); // cset x0, eq
            }
        }
        let st_ok = a64_b_placeholder(&mut w);
        patch_tbnz_here(&mut w, st_fail);
        a64_mov_imm64(&mut w, 0, 0);
        patch_b_here(&mut w, st_ok);
        a64_add_sp(&mut w, 128);
        done_jumps.push(a64_b_placeholder(&mut w));
        patch_bcond_here(&mut w, skip);
    }

    // FileDelete -> recursive rm_dir_at(AT_FDCWD, path) (files & directories!)
    a64_cmp_imm(&mut w, 19, Intrinsic::FileDelete as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 10, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 10, 16);
    a64_bl_to(&mut w, rm_dir_at_word);
    let del_ok = a64_tbz_sign(&mut w, 0);
    a64_mov_imm64(&mut w, 0, io_delete_err);
    a64_bl_to(&mut w, raise_diag_word);
    a64_mov(&mut w, 11, 0);
    a64_b_to(&mut w, restore_word);
    patch_tbnz_here(&mut w, del_ok);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // DirCreate -> SYS_MKDIRAT (34)
    a64_cmp_imm(&mut w, 19, Intrinsic::DirCreate as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 10, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 10, 16);
    a64_mov_imm64(&mut w, 2, 0o755);
    a64_syscall(&mut w, SYS_MKDIRAT);
    let dir_ok = a64_tbz_sign(&mut w, 0);
    a64_mov_imm64(&mut w, 0, io_dir_err);
    a64_bl_to(&mut w, raise_diag_word);
    a64_mov(&mut w, 11, 0);
    a64_b_to(&mut w, restore_word);
    patch_tbnz_here(&mut w, dir_ok);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // SleepMs(ms) -> SYS_NANOSLEEP (101)
    a64_cmp_imm(&mut w, 19, Intrinsic::SleepMs as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0); // ms
    a64_mov_imm64(&mut w, 10, 1000);
    a64_udiv(&mut w, 11, 9, 10); // tv_sec
    a64_msub(&mut w, 12, 11, 10, 9); // rem_ms
    a64_mov_imm64(&mut w, 10, 1_000_000);
    a64_mul(&mut w, 12, 12, 10); // tv_nsec
    a64_abs_store(&mut w, BSS_RUNTIME_SCRATCH, 11, 13);
    a64_abs_store(&mut w, BSS_RUNTIME_SCRATCH + 8, 12, 13);
    a64_abs_lea(&mut w, 0, BSS_RUNTIME_SCRATCH);
    a64_mov_imm64(&mut w, 1, 0);
    a64_syscall(&mut w, SYS_NANOSLEEP);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // AnyTypeName(any_box) -> String
    a64_cmp_imm(&mut w, 19, Intrinsic::AnyTypeName as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    let mut tbl = crate::linux_rt::native_type_name_table();
    while !tbl.len().is_multiple_of(4) {
        tbl.push(0);
    }
    let over_tbl = a64_b_placeholder(&mut w);
    let tbl_word = w.len();
    for chunk in tbl.chunks_exact(4) {
        w.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    patch_b_here(&mut w, over_tbl);
    a64_ldr(&mut w, 9, 21, 0);
    a64_mov_imm64(&mut w, 10, 1); // null -> Unit (1)
    let atn_have = a64_cbz_placeholder(&mut w, 9);
    a64_ldr(&mut w, 11, 9, 8);
    a64_mov(&mut w, 10, 11);
    a64_cmp_imm(&mut w, 11, 1);
    let atn_nonb = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_cmp_imm(&mut w, 11, 39);
    let atn_have2 = a64_bcond_placeholder(&mut w, 9); // b.ls
    patch_bcond_here(&mut w, atn_nonb);
    a64_mov_imm64(&mut w, 10, 0); // default 0 ("Named")
    // Check bit 63 (EXACT_TYPE_TAG): lsr x12, x11, #63
    w.push(0xD37F_FC00 | (11 << 5) | 12);
    let atn_have_named = a64_cbz_placeholder(&mut w, 12);
    // Check bit 61 (exact Fn tag) -> 24 ("Fn"), else bits 55..=60 family
    w.push(0xD37D_FC00 | (11 << 5) | 12); // lsr x12, x11, #61
    w.push(0x9240_018C); // and x12, x12, #1
    let atn_nonfn = a64_cbz_placeholder(&mut w, 12);
    a64_mov_imm64(&mut w, 10, 24);
    let atn_have_fn = a64_b_placeholder(&mut w);
    patch_cbz_here(&mut w, atn_nonfn, 12);
    // ubfx x10, x11, #55, #6 -> lsr x10, x11, #55; and x10, x10, #0x3f
    w.push(0xD377_FC00 | (11 << 5) | 10); // lsr x10, x11, #55
    w.push(0x9240_154A); // and x10, x10, #0x3f (immr=0, imms=5)
    a64_cmp_imm(&mut w, 10, 39);
    let atn_have3 = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_mov_imm64(&mut w, 10, 0);
    patch_cbz_here(&mut w, atn_have, 9);
    patch_bcond_here(&mut w, atn_have2);
    patch_cbz_here(&mut w, atn_have_named, 12);
    patch_b_here(&mut w, atn_have_fn);
    patch_bcond_here(&mut w, atn_have3);
    // adr x0, tbl_word
    let adr_delta = ((tbl_word as i64 - w.len() as i64) * 4) as u32;
    w.push(0x1000_0000 | ((adr_delta & 3) << 29) | (((adr_delta >> 2) & 0x7FFFF) << 5));
    let atn_walk = w.len();
    w.push(0x3940_0001); // ldrb w1, [x0]
    let atn_found = a64_cbz_placeholder(&mut w, 10);
    a64_add(&mut w, 0, 0, 1);
    a64_add_imm(&mut w, 0, 0, 1);
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_b_to(&mut w, atn_walk);
    patch_cbz_here(&mut w, atn_found, 10);
    a64_add_imm(&mut w, 0, 0, 1);
    a64_bl_to(&mut w, rt_alloc_string_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // EnvHas / EnvGet -> check BSS_ENV_LIST overlay first, then scan BSS_ENVP
    for is_get in [false, true] {
        let op = if is_get { Intrinsic::EnvGet as u32 } else { Intrinsic::EnvHas as u32 };
        a64_cmp_imm(&mut w, 19, op);
        let skip = a64_bcond_placeholder(&mut w, 1);
        a64_ldr(&mut w, 1, 21, 0); // key String
        a64_ldr(&mut w, 2, 1, 8); // key_len

        // 1. Scan GC-immune env overlay list: [next | klen | vlen | key | val]
        a64_abs_load(&mut w, 3, BSS_ENV_LIST);
        let ov_loop = w.len();
        let ov_done = a64_cbz_placeholder(&mut w, 3);
        a64_ldr(&mut w, 4, 3, 8); // node.klen
        a64_cmp(&mut w, 4, 2);
        let ov_n1 = a64_bcond_placeholder(&mut w, 1);
        a64_add_imm(&mut w, 9, 1, 16);
        a64_add_imm(&mut w, 10, 3, 24);
        a64_mov(&mut w, 11, 2);
        let ov_z = a64_cbz_placeholder(&mut w, 11);
        let ov_cmp = w.len();
        w.push(0x3840_152C); // ldrb w12, [x9], #1
        w.push(0x3840_154D); // ldrb w13, [x10], #1
        a64_cmp(&mut w, 12, 13);
        let ov_n2 = a64_bcond_placeholder(&mut w, 1);
        a64_sub_imm(&mut w, 11, 11, 1);
        a64_cbnz_to(&mut w, 11, ov_cmp);
        patch_cbz_here(&mut w, ov_z, 11);
        if is_get {
            a64_add_imm(&mut w, 0, 3, 24);
            a64_add(&mut w, 0, 0, 2);
            a64_ldr(&mut w, 1, 3, 16);
            a64_bl_to(&mut w, rt_alloc_string_word);
        } else {
            a64_mov_imm64(&mut w, 0, 1);
        }
        let ov_hit = a64_b_placeholder(&mut w);
        patch_bcond_here(&mut w, ov_n1);
        patch_bcond_here(&mut w, ov_n2);
        a64_ldr(&mut w, 3, 3, 0);
        a64_b_to(&mut w, ov_loop);
        patch_cbz_here(&mut w, ov_done, 3);

        // 2. Fall back to process envp
        a64_abs_load(&mut w, 3, BSS_ENVP);
        let eloop = w.len();
        a64_ldr(&mut w, 4, 3, 0); // entry = *envp
        let emiss = a64_cbz_placeholder(&mut w, 4);
        a64_add_imm(&mut w, 9, 1, 16); // key ptr
        a64_mov(&mut w, 10, 4); // entry ptr
        a64_mov(&mut w, 11, 2); // remaining
        let ecmp_done = a64_cbz_placeholder(&mut w, 11);
        let ecmp_loop = w.len();
        w.push(0x3840_152C); // ldrb w12, [x9], #1
        w.push(0x3840_154D); // ldrb w13, [x10], #1
        a64_cmp(&mut w, 12, 13);
        let eno = a64_bcond_placeholder(&mut w, 1);
        a64_sub_imm(&mut w, 11, 11, 1);
        a64_cbnz_to(&mut w, 11, ecmp_loop);
        patch_cbz_here(&mut w, ecmp_done, 11);
        w.push(0x3940_014C); // ldrb w12, [x10]
        a64_cmp_imm(&mut w, 12, u32::from(b'='));
        let efound = a64_bcond_placeholder(&mut w, 0);
        patch_bcond_here(&mut w, eno);
        a64_add_imm(&mut w, 3, 3, 8);
        a64_b_to(&mut w, eloop);

        patch_bcond_here(&mut w, efound);
        if is_get {
            a64_add_imm(&mut w, 0, 10, 1); // value ptr
            a64_mov_imm64(&mut w, 1, 0);
            let vl_loop = w.len();
            w.push(0x3861_6809); // ldrb w9, [x0, x1]
            let vl_done = a64_cbz_placeholder(&mut w, 9);
            a64_add_imm(&mut w, 1, 1, 1);
            a64_b_to(&mut w, vl_loop);
            patch_cbz_here(&mut w, vl_done, 9);
            a64_bl_to(&mut w, rt_alloc_string_word);
        } else {
            a64_mov_imm64(&mut w, 0, 1);
        }
        let edone = a64_b_placeholder(&mut w);
        patch_cbz_here(&mut w, emiss, 4);
        if is_get {
            a64_mov_imm64(&mut w, 0, 24);
            a64_bl_to(&mut w, bump_alloc_word);
            a64_mov_imm64(&mut w, 9, STRING_HEADER);
            a64_str(&mut w, 9, 0, 0);
        } else {
            a64_mov_imm64(&mut w, 0, 0);
        }
        patch_b_here(&mut w, edone);
        patch_b_here(&mut w, ov_hit);
        done_jumps.push(a64_b_placeholder(&mut w));
        patch_bcond_here(&mut w, skip);
    }

    // ClockMonotonicNs / ClockWallNs
    for (op_val, clk_id) in [
        (Intrinsic::ClockMonotonicNs as u32, 1u64),
        (Intrinsic::ClockWallNs as u32, 0u64),
    ] {
        a64_cmp_imm(&mut w, 19, op_val);
        let skip = a64_bcond_placeholder(&mut w, 1);
        a64_mov_imm64(&mut w, 0, clk_id);
        a64_abs_lea(&mut w, 1, BSS_RUNTIME_SCRATCH);
        a64_syscall(&mut w, SYS_CLOCK_GETTIME);
        a64_abs_load(&mut w, 0, BSS_RUNTIME_SCRATCH);
        a64_mov_imm64(&mut w, 9, 1_000_000_000);
        a64_mul(&mut w, 0, 0, 9);
        a64_abs_load(&mut w, 9, BSS_RUNTIME_SCRATCH + 8);
        a64_add(&mut w, 0, 0, 9);
        done_jumps.push(a64_b_placeholder(&mut w));
        patch_bcond_here(&mut w, skip);
    }

    // EntropyU64
    a64_cmp_imm(&mut w, 19, Intrinsic::EntropyU64 as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_abs_lea(&mut w, 0, BSS_RUNTIME_SCRATCH);
    a64_mov_imm64(&mut w, 1, 8);
    a64_mov_imm64(&mut w, 2, 0);
    a64_syscall(&mut w, SYS_GETRANDOM);
    a64_abs_load(&mut w, 0, BSS_RUNTIME_SCRATCH);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // Arbitrary-precision BigInt intrinsics
    for (op_val, target, arity, extra_x2) in [
        (Intrinsic::BigFromI64 as u32, big_rt.from_i64, 1, None),
        (Intrinsic::BigToI64 as u32, big_rt.to_i64, 1, None),
        (Intrinsic::BigToString as u32, big_rt.to_string, 1, None),
        (Intrinsic::BigHash as u32, big_rt.hash, 1, None),
        (Intrinsic::BigNeg as u32, big_rt.neg, 1, None),
        (Intrinsic::BigAdd as u32, big_rt.add, 2, None),
        (Intrinsic::BigSub as u32, big_rt.sub, 2, None),
        (Intrinsic::BigMul as u32, big_rt.mul, 2, None),
        (Intrinsic::BigDiv as u32, big_rt.div_rem, 2, Some(0u64)),
        (Intrinsic::BigRem as u32, big_rt.div_rem, 2, Some(1u64)),
        (Intrinsic::BigPow as u32, big_rt.pow, 2, None),
    ] {
        a64_cmp_imm(&mut w, 19, op_val);
        let skip = a64_bcond_placeholder(&mut w, 1);
        a64_ldr(&mut w, 0, 21, 0);
        if arity == 2 {
            a64_ldr(&mut w, 1, 21, 8);
        }
        if let Some(v2) = extra_x2 {
            a64_mov_imm64(&mut w, 2, v2);
        }
        a64_bl_to(&mut w, target);
        done_jumps.push(a64_b_placeholder(&mut w));
        patch_bcond_here(&mut w, skip);
    }

    // BigInt comparisons (Eq/Ne/Lt/Le/Gt/Ge/StructuralEq)
    for (op_val, cset_cond_inv) in [
        (Intrinsic::Eq as u32, 1u32),           // eq -> inv ne(1)
        (Intrinsic::StructuralEq as u32, 1u32), // eq
        (Intrinsic::Ne as u32, 0u32),           // ne -> inv eq(0)
        (Intrinsic::Lt as u32, 10u32),          // lt(11) -> inv ge(10)
        (Intrinsic::Le as u32, 12u32),          // le(13) -> inv gt(12)
        (Intrinsic::Gt as u32, 13u32),          // gt(12) -> inv le(13)
        (Intrinsic::Ge as u32, 11u32),          // ge(10) -> inv lt(11)
    ] {
        a64_cmp_imm(&mut w, 19, op_val);
        let skip = a64_bcond_placeholder(&mut w, 1);
        a64_ldr(&mut w, 0, 21, 0);
        a64_ldr(&mut w, 1, 21, 8);
        a64_bl_to(&mut w, big_rt.cmp);
        a64_cmp_imm(&mut w, 0, 0);
        // cset x0, cond == csinc x0, xzr, xzr, invert(cond) -> 0x9A9F_07E0 | (inv<<12)
        w.push(0x9A9F_07E0 | (cset_cond_inv << 12));
        done_jumps.push(a64_b_placeholder(&mut w));
        patch_bcond_here(&mut w, skip);
    }

    let raise_net_err = |w: &mut Vec<u32>| {
        a64_mov_imm64(w, 0, net_io_err);
        a64_bl_to(w, raise_diag_word);
        a64_mov(w, 11, 0);
        a64_b_to(w, restore_word);
    };

    // Cwd -> SYS_getcwd (17)
    a64_cmp_imm(&mut w, 19, Intrinsic::Cwd as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 0, 16 + 4096);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 23, 0);
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 23, 0);
    a64_str(&mut w, 31, 23, 8);
    a64_add_imm(&mut w, 0, 23, 16);
    a64_mov_imm64(&mut w, 1, 4096);
    a64_syscall(&mut w, 17);
    a64_cmp_imm(&mut w, 0, 0);
    let ok = a64_bcond_placeholder(&mut w, 12); // gt
    raise_net_err(&mut w);
    patch_bcond_here(&mut w, ok);
    a64_sub_imm(&mut w, 1, 0, 1);
    a64_add_imm(&mut w, 0, 23, 16);
    a64_bl_to(&mut w, rt_alloc_string_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // ExecutablePath -> SYS_readlinkat(78)(AT_FDCWD, "/proc/self/exe", buf, 4096)
    a64_cmp_imm(&mut w, 19, Intrinsic::ExecutablePath as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 0, 32 + 4096);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 23, 0);
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 23, 0);
    a64_str(&mut w, 31, 23, 8);
    a64_mov_imm64(&mut w, 9, u64::from_le_bytes(*b"/proc/se"));
    a64_str(&mut w, 9, 23, 16);
    a64_mov_imm64(&mut w, 9, u64::from_le_bytes(*b"lf/exe\0\0"));
    a64_str(&mut w, 9, 23, 24);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 23, 16);
    a64_add_imm(&mut w, 2, 23, 32);
    a64_mov_imm64(&mut w, 3, 4096);
    a64_syscall(&mut w, 78); // SYS_readlinkat
    a64_cmp_imm(&mut w, 0, 0);
    let ep_ok = a64_bcond_placeholder(&mut w, 12);
    a64_mov_imm64(&mut w, 0, 0);
    patch_bcond_here(&mut w, ep_ok);
    a64_mov(&mut w, 1, 0);
    a64_add_imm(&mut w, 0, 23, 32);
    a64_bl_to(&mut w, rt_alloc_string_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // ResolveRegularFile(root, rel) -> join + SYS_newfstatat(79) S_IFREG
    a64_cmp_imm(&mut w, 19, Intrinsic::ResolveRegularFile as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 0, 16 + 4096);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 23, 0); // x23 = heap buf (PTR_FREE_BUF_HEADER at +0, joined path at +16)
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 23, 0);
    a64_str(&mut w, 31, 23, 8);
    a64_add_imm(&mut w, 24, 23, 16); // x24 = write ptr
    a64_ldr(&mut w, 25, 21, 0); // root
    a64_ldr(&mut w, 26, 21, 8); // rel
    a64_ldr(&mut w, 9, 25, 8); // root.len
    let rrf_no_root = a64_cbz_placeholder(&mut w, 9);
    a64_ldr(&mut w, 10, 26, 8);
    let rrf_join = a64_cbz_placeholder(&mut w, 10);
    w.push(0x3940_434B); // ldrb w11, [x26, #16]
    a64_cmp_imm(&mut w, 11, b'/' as u32);
    let rrf_abs = a64_bcond_placeholder(&mut w, 0);
    patch_cbz_here(&mut w, rrf_join, 10);
    // Bounds check: root.len < 4096 && rel.len < 4096 && root.len + rel.len + 2 <= 4096
    a64_mov_imm64(&mut w, 12, 4096);
    a64_cmp(&mut w, 9, 12);
    let rrf_ov1 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_ldr(&mut w, 10, 26, 8);
    a64_cmp(&mut w, 10, 12);
    let rrf_ov2 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_add(&mut w, 11, 9, 10);
    a64_add_imm(&mut w, 11, 11, 2);
    a64_cmp(&mut w, 11, 12);
    let rrf_ov3 = a64_bcond_placeholder(&mut w, 8); // b.hi
    a64_add_imm(&mut w, 10, 25, 16); // src = root+16
    let cp1_lp = w.len();
    let cp1_done = a64_cbz_placeholder(&mut w, 9);
    w.push(0x3940_014B); // ldrb w11, [x10]
    w.push(0x3900_030B); // strb w11, [x24]
    a64_add_imm(&mut w, 10, 10, 1);
    a64_add_imm(&mut w, 24, 24, 1);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, cp1_lp);
    patch_cbz_here(&mut w, cp1_done, 9);
    w.push(0x385F_F30B); // ldurb w11, [x24, #-1]
    a64_cmp_imm(&mut w, 11, b'/' as u32);
    let rrf_sep = a64_bcond_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 11, b'/' as u64);
    w.push(0x3900_030B); // strb w11, [x24]
    a64_add_imm(&mut w, 24, 24, 1);
    patch_bcond_here(&mut w, rrf_sep);
    patch_cbz_here(&mut w, rrf_no_root, 9);
    patch_bcond_here(&mut w, rrf_abs);
    a64_ldr(&mut w, 9, 26, 8); // rel.len
    a64_mov_imm64(&mut w, 12, 4096);
    a64_cmp(&mut w, 9, 12);
    let rrf_ov4 = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_add_imm(&mut w, 10, 26, 16);
    let cp2_lp = w.len();
    let cp2_done = a64_cbz_placeholder(&mut w, 9);
    w.push(0x3940_014B);
    w.push(0x3900_030B);
    a64_add_imm(&mut w, 10, 10, 1);
    a64_add_imm(&mut w, 24, 24, 1);
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, cp2_lp);
    patch_cbz_here(&mut w, cp2_done, 9);
    a64_mov_imm64(&mut w, 11, 0);
    w.push(0x3900_030B); // NUL
    a64_add_imm(&mut w, 10, 23, 16);
    a64_sub(&mut w, 24, 24, 10); // x24 = joined len
    a64_sub_sp(&mut w, 128);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 23, 16);
    a64_mov_from_sp(&mut w, 2);
    a64_mov_imm64(&mut w, 3, 0);
    a64_syscall(&mut w, SYS_NEWFSTATAT);
    let rrf_m1 = a64_tbnz_sign(&mut w, 0);
    w.push(0xB940_13E9); // ldr w9, [sp, #16] (st_mode)
    a64_mov_imm64(&mut w, 10, 0o170000);
    a64_and(&mut w, 9, 9, 10);
    a64_mov_imm64(&mut w, 10, 0o100000);
    a64_cmp(&mut w, 9, 10);
    let rrf_m2 = a64_bcond_placeholder(&mut w, 1);
    a64_add_sp(&mut w, 128);
    a64_add_imm(&mut w, 0, 23, 16);
    a64_mov(&mut w, 1, 24);
    a64_bl_to(&mut w, rt_alloc_string_word);
    let rrf_done = a64_b_placeholder(&mut w);
    patch_tbnz_here(&mut w, rrf_m1);
    patch_bcond_here(&mut w, rrf_m2);
    a64_add_sp(&mut w, 128);
    patch_bcond_here(&mut w, rrf_ov1);
    patch_bcond_here(&mut w, rrf_ov2);
    patch_bcond_here(&mut w, rrf_ov3);
    patch_bcond_here(&mut w, rrf_ov4);
    a64_add_imm(&mut w, 0, 23, 16);
    a64_mov_imm64(&mut w, 1, 0);
    a64_bl_to(&mut w, rt_alloc_string_word);
    patch_b_here(&mut w, rrf_done);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // EnvSet(key, val) -> prepend GC-immune overlay node [next | klen | vlen | key | val]
    a64_cmp_imm(&mut w, 19, Intrinsic::EnvSet as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 23, 21, 0); // key String
    a64_ldr(&mut w, 24, 21, 8); // val String
    a64_ldr(&mut w, 9, 23, 8); // klen
    a64_ldr(&mut w, 10, 24, 8); // vlen
    a64_add(&mut w, 25, 9, 10);
    a64_add_imm(&mut w, 25, 25, 31);
    a64_mov_imm64(&mut w, 11, !7u64);
    a64_and(&mut w, 25, 25, 11); // need = align8(24 + klen + vlen)
    a64_abs_load(&mut w, 26, BSS_ENV_CUR);
    a64_add(&mut w, 9, 26, 25);
    a64_abs_load(&mut w, 10, BSS_ENV_END);
    a64_cmp(&mut w, 9, 10);
    let env_ok = a64_bcond_placeholder(&mut w, 9); // b.ls
    a64_mov_imm64(&mut w, 1, 65536);
    a64_cmp(&mut w, 25, 1);
    let env_64k = a64_bcond_placeholder(&mut w, 9);
    a64_mov(&mut w, 1, 25);
    patch_bcond_here(&mut w, env_64k);
    a64_mov(&mut w, 26, 1); // save map size
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 2, 3); // PROT_READ|PROT_WRITE
    a64_mov_imm64(&mut w, 3, 0x22); // MAP_PRIVATE|MAP_ANON
    a64_mov_imm64(&mut w, 4, (-1i64) as u64);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 222); // SYS_mmap
    a64_add(&mut w, 10, 0, 26);
    a64_abs_store(&mut w, BSS_ENV_END, 10, 11);
    a64_mov(&mut w, 26, 0);
    a64_add(&mut w, 9, 26, 25);
    patch_bcond_here(&mut w, env_ok);
    a64_abs_store(&mut w, BSS_ENV_CUR, 9, 11);
    a64_abs_load(&mut w, 9, BSS_ENV_LIST);
    a64_str(&mut w, 9, 26, 0);
    a64_ldr(&mut w, 9, 23, 8); // klen
    a64_ldr(&mut w, 10, 24, 8); // vlen
    a64_str(&mut w, 9, 26, 8);
    a64_str(&mut w, 10, 26, 16);
    a64_add_imm(&mut w, 11, 26, 24); // dst
    a64_add_imm(&mut w, 12, 23, 16); // key src
    let k_done = a64_cbz_placeholder(&mut w, 9);
    let k_cp = w.len();
    w.push(0x3840_158D); // ldrb w13, [x12], #1
    w.push(0x3800_156D); // strb w13, [x11], #1
    a64_sub_imm(&mut w, 9, 9, 1);
    a64_cbnz_to(&mut w, 9, k_cp);
    patch_cbz_here(&mut w, k_done, 9);
    a64_add_imm(&mut w, 12, 24, 16); // val src
    let v_done = a64_cbz_placeholder(&mut w, 10);
    let v_cp = w.len();
    w.push(0x3840_158D); // ldrb w13, [x12], #1
    w.push(0x3800_156D); // strb w13, [x11], #1
    a64_sub_imm(&mut w, 10, 10, 1);
    a64_cbnz_to(&mut w, 10, v_cp);
    patch_cbz_here(&mut w, v_done, 10);
    a64_abs_store(&mut w, BSS_ENV_LIST, 26, 11);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // FileSize -> SYS_newfstatat (79) st_size at +48
    a64_cmp_imm(&mut w, 19, Intrinsic::FileSize as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_sub_sp(&mut w, 160);
    a64_ldr(&mut w, 9, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 9, 16);
    a64_mov_from_sp(&mut w, 2);
    a64_mov_imm64(&mut w, 3, 0);
    a64_syscall(&mut w, 79);
    let ok = a64_tbz_sign(&mut w, 0);
    a64_add_sp(&mut w, 160);
    raise_net_err(&mut w);
    patch_tbnz_here(&mut w, ok);
    a64_mov_from_sp(&mut w, 9);
    a64_ldr(&mut w, 0, 9, 48);
    a64_add_sp(&mut w, 160);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // FileAppend -> openat(56, O_WRONLY|O_CREAT|O_APPEND=0x441) + write(64) + close(57)
    a64_cmp_imm(&mut w, 19, Intrinsic::FileAppend as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 9, 16);
    a64_mov_imm64(&mut w, 2, 0x441);
    a64_mov_imm64(&mut w, 3, 0o644);
    a64_syscall(&mut w, 56);
    let ok = a64_tbz_sign(&mut w, 0);
    raise_net_err(&mut w);
    patch_tbnz_here(&mut w, ok);
    a64_mov(&mut w, 23, 0); // fd
    a64_ldr(&mut w, 9, 21, 8);
    a64_add_imm(&mut w, 24, 9, 16);
    a64_ldr(&mut w, 25, 9, 8);
    let fa_loop = w.len();
    let fa_done = a64_cbz_placeholder(&mut w, 25);
    a64_mov(&mut w, 0, 23);
    a64_mov(&mut w, 1, 24);
    a64_mov(&mut w, 2, 25);
    a64_syscall(&mut w, 64);
    a64_cmp_imm(&mut w, 0, 0);
    let w_ok = a64_bcond_placeholder(&mut w, 12);
    a64_mov(&mut w, 0, 23);
    a64_syscall(&mut w, 57);
    raise_net_err(&mut w);
    patch_bcond_here(&mut w, w_ok);
    a64_add(&mut w, 24, 24, 0);
    a64_sub(&mut w, 25, 25, 0);
    a64_b_to(&mut w, fa_loop);
    patch_cbz_here(&mut w, fa_done, 25);
    a64_mov(&mut w, 0, 23);
    a64_syscall(&mut w, 57);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // ReadLine -> unbounded growing buffer reading 1 byte from fd 0 until '\n'
    a64_cmp_imm(&mut w, 19, Intrinsic::ReadLine as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 25, 256); // cap
    a64_add_imm(&mut w, 0, 25, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 23, 0); // buf (PTR_FREE_BUF_HEADER at +0, data at +16)
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 23, 0);
    a64_str(&mut w, 31, 23, 8);
    a64_mov_imm64(&mut w, 24, 0); // len
    a64_sub_sp(&mut w, 16);
    let rl_loop = w.len();
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_from_sp(&mut w, 1);
    a64_mov_imm64(&mut w, 2, 1);
    a64_syscall(&mut w, 63);
    a64_cmp_imm(&mut w, 0, 1);
    let rl_d1 = a64_bcond_placeholder(&mut w, 1);
    a64_mov_from_sp(&mut w, 9);
    w.push(0x3940_012A); // ldrb w10, [x9]
    a64_cmp_imm(&mut w, 10, 10);
    let rl_d2 = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 10, 13);
    let rl_cr = a64_bcond_placeholder(&mut w, 0);
    a64_cmp(&mut w, 24, 25);
    let rl_has_cap = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_mov(&mut w, 26, 10); // save byte
    a64_add(&mut w, 25, 25, 25);
    a64_add_imm(&mut w, 0, 25, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 31, 0, 8);
    a64_add_imm(&mut w, 11, 0, 16);
    a64_add_imm(&mut w, 12, 23, 16);
    a64_mov(&mut w, 13, 24);
    let rl_cp_z = a64_cbz_placeholder(&mut w, 13);
    let rl_cp = w.len();
    w.push(0x3840_158E); // ldrb w14, [x12], #1
    w.push(0x3800_156E); // strb w14, [x11], #1
    a64_sub_imm(&mut w, 13, 13, 1);
    a64_cbnz_to(&mut w, 13, rl_cp);
    patch_cbz_here(&mut w, rl_cp_z, 13);
    a64_mov(&mut w, 23, 0);
    a64_mov(&mut w, 10, 26);
    patch_bcond_here(&mut w, rl_has_cap);
    a64_add_imm(&mut w, 11, 23, 16);
    a64_add(&mut w, 11, 11, 24);
    w.push(0x3900_016A); // strb w10, [x11]
    a64_add_imm(&mut w, 24, 24, 1);
    patch_bcond_here(&mut w, rl_cr);
    a64_b_to(&mut w, rl_loop);
    patch_bcond_here(&mut w, rl_d1);
    patch_bcond_here(&mut w, rl_d2);
    a64_add_sp(&mut w, 16);
    a64_add_imm(&mut w, 0, 23, 16);
    a64_mov(&mut w, 1, 24);
    a64_bl_to(&mut w, rt_alloc_string_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // StdinReadAll -> unbounded chunked read(63) from fd 0 until EOF -> String
    a64_cmp_imm(&mut w, 19, Intrinsic::StdinReadAll as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 25, 4096); // cap
    a64_add_imm(&mut w, 0, 25, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 23, 0); // buf (PTR_FREE_BUF_HEADER at +0, data at +16)
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 23, 0);
    a64_str(&mut w, 31, 23, 8);
    a64_mov_imm64(&mut w, 24, 0); // len
    let sr_loop = w.len();
    a64_cmp(&mut w, 24, 25);
    let sr_has_cap = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_add(&mut w, 25, 25, 25);
    a64_add_imm(&mut w, 0, 25, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 31, 0, 8);
    a64_add_imm(&mut w, 11, 0, 16);
    a64_add_imm(&mut w, 12, 23, 16);
    a64_mov(&mut w, 13, 24);
    let sr_cp_z = a64_cbz_placeholder(&mut w, 13);
    let sr_cp = w.len();
    w.push(0x3840_158E); // ldrb w14, [x12], #1
    w.push(0x3800_156E); // strb w14, [x11], #1
    a64_sub_imm(&mut w, 13, 13, 1);
    a64_cbnz_to(&mut w, 13, sr_cp);
    patch_cbz_here(&mut w, sr_cp_z, 13);
    a64_mov(&mut w, 23, 0);
    patch_bcond_here(&mut w, sr_has_cap);
    a64_mov_imm64(&mut w, 0, 0);
    a64_add_imm(&mut w, 1, 23, 16);
    a64_add(&mut w, 1, 1, 24);
    a64_sub(&mut w, 2, 25, 24);
    a64_syscall(&mut w, 63);
    a64_cmp_imm(&mut w, 0, 0);
    let sr_done = a64_bcond_placeholder(&mut w, 13); // b.le
    a64_add(&mut w, 24, 24, 0);
    a64_b_to(&mut w, sr_loop);
    patch_bcond_here(&mut w, sr_done);
    a64_add_imm(&mut w, 0, 23, 16);
    a64_mov(&mut w, 1, 24);
    a64_bl_to(&mut w, rt_alloc_string_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // DirList -> openat(56, O_RDONLY|O_DIRECTORY=0x4000) + getdents64(61) -> dynamically grown Buffer String
    a64_cmp_imm(&mut w, 19, Intrinsic::DirList as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_mov_imm64(&mut w, 0, (-100i64) as u64);
    a64_add_imm(&mut w, 1, 9, 16);
    a64_mov_imm64(&mut w, 2, 0x4000);
    a64_mov_imm64(&mut w, 3, 0);
    a64_syscall(&mut w, 56);
    let ok = a64_tbz_sign(&mut w, 0);
    raise_net_err(&mut w);
    patch_tbnz_here(&mut w, ok);
    a64_mov(&mut w, 23, 0);
    a64_sub_sp(&mut w, 16); // [sp+0] = cap
    a64_mov_imm64(&mut w, 9, 128);
    a64_mov_from_sp(&mut w, 10);
    a64_str(&mut w, 9, 10, 0);
    a64_mov_imm64(&mut w, 0, 16 + 128 * 8);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 24, 0);
    a64_mov_imm64(&mut w, 9, REF_BUF_HEADER);
    a64_str(&mut w, 9, 24, 0);
    a64_mov_imm64(&mut w, 25, 0);
    a64_mov_imm64(&mut w, 0, 16 + 8192);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 26, 0);
    a64_mov_imm64(&mut w, 9, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 9, 26, 0);
    a64_str(&mut w, 31, 26, 8);
    let dl_rd = w.len();
    a64_mov(&mut w, 0, 23);
    a64_add_imm(&mut w, 1, 26, 16);
    a64_mov_imm64(&mut w, 2, 8192);
    a64_syscall(&mut w, 61);
    a64_cmp_imm(&mut w, 0, 0);
    let dl_eof = a64_bcond_placeholder(&mut w, 13);
    a64_mov(&mut w, 27, 0);
    a64_mov_imm64(&mut w, 28, 0);
    let dl_ent = w.len();
    a64_cmp(&mut w, 28, 27);
    let dl_ent_done = a64_bcond_placeholder(&mut w, 2);
    a64_add_imm(&mut w, 9, 26, 16);
    a64_add(&mut w, 9, 9, 28);
    w.push(0x7940_212A); // ldrh w10, [x9, #16]
    a64_add_imm(&mut w, 11, 9, 19);
    w.push(0x3940_016C); // ldrb w12, [x11]
    a64_cmp_imm(&mut w, 12, 46);
    let dl_k1 = a64_bcond_placeholder(&mut w, 1);
    w.push(0x3940_056C); // ldrb w12, [x11, #1]
    let dl_s1 = a64_cbz_placeholder(&mut w, 12);
    a64_cmp_imm(&mut w, 12, 46);
    let dl_k2 = a64_bcond_placeholder(&mut w, 1);
    w.push(0x3940_096C); // ldrb w12, [x11, #2]
    let dl_s2 = a64_cbz_placeholder(&mut w, 12);
    patch_bcond_here(&mut w, dl_k1);
    patch_bcond_here(&mut w, dl_k2);
    a64_mov_from_sp(&mut w, 12);
    a64_ldr(&mut w, 13, 12, 0);
    a64_cmp(&mut w, 25, 13);
    let dl_cap_ok = a64_bcond_placeholder(&mut w, 3); // b.lo
    a64_stp_pre(&mut w, 10, 11);
    a64_lsl_imm(&mut w, 13, 13, 1);
    a64_mov_from_sp(&mut w, 12);
    a64_str(&mut w, 13, 12, 16);
    a64_lsl_imm(&mut w, 0, 13, 3);
    a64_add_imm(&mut w, 0, 0, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 12, REF_BUF_HEADER);
    a64_str(&mut w, 12, 0, 0);
    a64_str(&mut w, 25, 0, 8);
    a64_mov_imm64(&mut w, 12, 0);
    let dl_cp_lp = w.len();
    a64_cmp(&mut w, 12, 25);
    let dl_cp_dn = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 13, 12, 3);
    a64_add_imm(&mut w, 13, 13, 16);
    a64_add(&mut w, 14, 24, 13);
    a64_ldr(&mut w, 15, 14, 0);
    a64_add(&mut w, 14, 0, 13);
    a64_str(&mut w, 15, 14, 0);
    a64_add_imm(&mut w, 12, 12, 1);
    a64_b_to(&mut w, dl_cp_lp);
    patch_bcond_here(&mut w, dl_cp_dn);
    a64_mov(&mut w, 24, 0);
    a64_ldp_post(&mut w, 10, 11);
    patch_bcond_here(&mut w, dl_cap_ok);
    a64_mov_imm64(&mut w, 13, 0);
    let dl_sl = w.len();
    a64_add(&mut w, 14, 11, 13);
    w.push(0x3940_01CF); // ldrb w15, [x14]
    let dl_sl_done = a64_cbz_placeholder(&mut w, 15);
    a64_add_imm(&mut w, 13, 13, 1);
    a64_b_to(&mut w, dl_sl);
    patch_cbz_here(&mut w, dl_sl_done, 15);
    a64_stp_pre(&mut w, 10, 11);
    a64_mov(&mut w, 0, 11);
    a64_mov(&mut w, 1, 13);
    a64_bl_to(&mut w, rt_alloc_string_word);
    a64_lsl_imm(&mut w, 12, 25, 3);
    a64_add_imm(&mut w, 12, 12, 16);
    a64_add(&mut w, 12, 24, 12);
    a64_str(&mut w, 0, 12, 0);
    a64_add_imm(&mut w, 25, 25, 1);
    a64_str(&mut w, 25, 24, 8); // keep REF_BUF len live across subsequent GCs
    a64_mov(&mut w, 1, 0);
    a64_mov(&mut w, 0, 24);
    a64_bl_to(&mut w, ((rt_write_barrier as u64 - base_vaddr) / 4) as usize);
    a64_ldp_post(&mut w, 10, 11);
    patch_cbz_here(&mut w, dl_s1, 12);
    patch_cbz_here(&mut w, dl_s2, 12);
    a64_add(&mut w, 28, 28, 10);
    a64_b_to(&mut w, dl_ent);
    patch_bcond_here(&mut w, dl_ent_done);
    a64_b_to(&mut w, dl_rd);
    patch_bcond_here(&mut w, dl_eof);
    a64_add_sp(&mut w, 16);
    a64_mov(&mut w, 0, 23);
    a64_syscall(&mut w, 57);
    a64_str(&mut w, 25, 24, 8);
    a64_mov(&mut w, 0, 24);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // ProcRun(cmd) -> pipe2(59) + clone(220, SIGCHLD=17) + dup3(24) + merged envp + execve(221) + dynamic read(63) + wait4(260)
    a64_cmp_imm(&mut w, 19, Intrinsic::ProcRun as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_sub_sp(&mut w, 128);
    a64_mov_from_sp(&mut w, 0);
    a64_mov_imm64(&mut w, 1, 0);
    a64_syscall(&mut w, 59);
    let ok = a64_tbz_sign(&mut w, 0);
    a64_add_sp(&mut w, 128);
    raise_net_err(&mut w);
    patch_tbnz_here(&mut w, ok);
    a64_mov_imm64(&mut w, 0, 17);
    a64_mov_imm64(&mut w, 1, 0);
    a64_mov_imm64(&mut w, 2, 0);
    a64_mov_imm64(&mut w, 3, 0);
    a64_mov_imm64(&mut w, 4, 0);
    a64_syscall(&mut w, 220);
    a64_cmp_imm(&mut w, 0, 0);
    let pr_parent = a64_bcond_placeholder(&mut w, 12);
    let pr_child = a64_bcond_placeholder(&mut w, 0);
    // Clone failed: close both pipe FDs before raising.
    a64_mov_from_sp(&mut w, 9);
    w.push(0xB940_0120); // ldr w0, [x9] (pipefd[0])
    a64_syscall(&mut w, 57); // SYS_close
    a64_mov_from_sp(&mut w, 9);
    w.push(0xB940_0520); // ldr w0, [x9, #4] (pipefd[1])
    a64_syscall(&mut w, 57); // SYS_close
    a64_add_sp(&mut w, 128);
    raise_net_err(&mut w);
    patch_bcond_here(&mut w, pr_child);
    a64_mov_from_sp(&mut w, 9);
    w.push(0xB940_0520);
    a64_mov_imm64(&mut w, 1, 1);
    a64_mov_imm64(&mut w, 2, 0);
    a64_syscall(&mut w, 24);
    w.push(0xB940_0120);
    a64_syscall(&mut w, 57);
    w.push(0xB940_0520);
    a64_syscall(&mut w, 57);
    a64_abs_load(&mut w, 24, BSS_ENVP);
    a64_abs_load(&mut w, 25, BSS_ENV_LIST);
    let pr_no_ov = a64_cbz_placeholder(&mut w, 25);
    a64_mov_imm64(&mut w, 26, 0);
    a64_mov(&mut w, 10, 24);
    let pr_c1 = w.len();
    a64_ldr(&mut w, 11, 10, 0);
    let pr_c1d = a64_cbz_placeholder(&mut w, 11);
    a64_add_imm(&mut w, 26, 26, 1);
    a64_add_imm(&mut w, 10, 10, 8);
    a64_b_to(&mut w, pr_c1);
    patch_cbz_here(&mut w, pr_c1d, 11);
    a64_mov_imm64(&mut w, 27, 0);
    a64_mov_imm64(&mut w, 28, 0);
    a64_mov(&mut w, 10, 25);
    let pr_c2 = w.len();
    let pr_c2d = a64_cbz_placeholder(&mut w, 10);
    a64_add_imm(&mut w, 27, 27, 1);
    a64_ldr(&mut w, 11, 10, 8);
    a64_ldr(&mut w, 12, 10, 16);
    a64_add(&mut w, 11, 11, 12);
    a64_add_imm(&mut w, 11, 11, 2);
    a64_add(&mut w, 28, 28, 11);
    a64_ldr(&mut w, 10, 10, 0);
    a64_b_to(&mut w, pr_c2);
    patch_cbz_here(&mut w, pr_c2d, 10);
    // Single GC-safe PTR_FREE_BUF_HEADER arena holding [header(16) | envp ptrs | "KEY=VAL\0" strings]
    a64_add(&mut w, 0, 26, 27);
    a64_add_imm(&mut w, 0, 0, 1);
    a64_lsl_imm(&mut w, 0, 0, 3);
    a64_add_imm(&mut w, 0, 0, 16);
    a64_add(&mut w, 0, 0, 28);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 23, 0);
    a64_mov_imm64(&mut w, 10, PTR_FREE_BUF_HEADER);
    a64_str(&mut w, 10, 23, 0);
    a64_str(&mut w, 31, 23, 8);
    a64_add_imm(&mut w, 15, 23, 16);
    a64_mov_imm64(&mut w, 10, 0);
    let pr_cp_orig = w.len();
    a64_cmp(&mut w, 10, 26);
    let pr_cp_od = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 11, 10, 3);
    a64_add(&mut w, 12, 24, 11);
    a64_ldr(&mut w, 13, 12, 0);
    a64_add(&mut w, 12, 15, 11);
    a64_str(&mut w, 13, 12, 0);
    a64_add_imm(&mut w, 10, 10, 1);
    a64_b_to(&mut w, pr_cp_orig);
    patch_bcond_here(&mut w, pr_cp_od);
    a64_add(&mut w, 28, 26, 27);
    a64_lsl_imm(&mut w, 11, 28, 3);
    a64_add(&mut w, 12, 15, 11);
    a64_str(&mut w, 31, 12, 0);
    a64_add_imm(&mut w, 12, 12, 8);
    let pr_ov_lp = w.len();
    let pr_ov_dn = a64_cbz_placeholder(&mut w, 25);
    a64_sub_imm(&mut w, 28, 28, 1);
    a64_lsl_imm(&mut w, 11, 28, 3);
    a64_add(&mut w, 9, 15, 11);
    a64_str(&mut w, 12, 9, 0);
    a64_ldr(&mut w, 10, 25, 8);
    a64_add_imm(&mut w, 11, 25, 24);
    a64_mov_imm64(&mut w, 13, 0);
    let pr_ck = w.len();
    a64_cmp(&mut w, 13, 10);
    let pr_ckd = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 14, 11, 13);
    a64_strb_reg(&mut w, 14, 12, 13);
    a64_add_imm(&mut w, 13, 13, 1);
    a64_b_to(&mut w, pr_ck);
    patch_bcond_here(&mut w, pr_ckd);
    a64_add(&mut w, 12, 12, 10);
    a64_mov_imm64(&mut w, 14, b'=' as u64);
    w.push(0x3900_018E); // strb w14, [x12]
    a64_add_imm(&mut w, 12, 12, 1);
    a64_add(&mut w, 11, 11, 10);
    a64_ldr(&mut w, 10, 25, 16);
    a64_mov_imm64(&mut w, 13, 0);
    let pr_cv = w.len();
    a64_cmp(&mut w, 13, 10);
    let pr_cvd = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 14, 11, 13);
    a64_strb_reg(&mut w, 14, 12, 13);
    a64_add_imm(&mut w, 13, 13, 1);
    a64_b_to(&mut w, pr_cv);
    patch_bcond_here(&mut w, pr_cvd);
    a64_add(&mut w, 12, 12, 10);
    w.push(0x3900_019F); // strb wzr, [x12]
    a64_add_imm(&mut w, 12, 12, 1);
    a64_ldr(&mut w, 25, 25, 0);
    a64_b_to(&mut w, pr_ov_lp);
    patch_cbz_here(&mut w, pr_ov_dn, 25);
    a64_mov(&mut w, 24, 15);
    patch_cbz_here(&mut w, pr_no_ov, 25);
    a64_mov_from_sp(&mut w, 9);
    a64_mov_imm64(&mut w, 10, 0x0068_732f_6e69_622f);
    a64_str(&mut w, 10, 9, 48);
    a64_mov_imm64(&mut w, 10, 0x0000_0000_0000_632d);
    a64_str(&mut w, 10, 9, 56);
    a64_add_imm(&mut w, 0, 9, 48);
    a64_str(&mut w, 0, 9, 16);
    a64_add_imm(&mut w, 10, 9, 56);
    a64_str(&mut w, 10, 9, 24);
    a64_ldr(&mut w, 11, 21, 0);
    a64_add_imm(&mut w, 11, 11, 16);
    a64_str(&mut w, 11, 9, 32);
    a64_mov_imm64(&mut w, 10, 0);
    a64_str(&mut w, 10, 9, 40);
    a64_add_imm(&mut w, 1, 9, 16);
    a64_mov(&mut w, 2, 24);
    a64_syscall(&mut w, 221);
    a64_mov_imm64(&mut w, 0, 127);
    a64_syscall(&mut w, 94);
    patch_bcond_here(&mut w, pr_parent);
    a64_mov(&mut w, 23, 0);
    a64_mov_from_sp(&mut w, 9);
    w.push(0xB940_0520);
    a64_syscall(&mut w, 57);
    a64_mov_imm64(&mut w, 26, 65536);
    a64_mov_imm64(&mut w, 0, 65536 + 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 24, 0);
    a64_mov_imm64(&mut w, 9, STRING_HEADER);
    a64_str(&mut w, 9, 24, 0);
    a64_mov_imm64(&mut w, 25, 0);
    let pr_rd = w.len();
    a64_sub(&mut w, 2, 26, 25);
    let pr_has_sp = a64_cbnz_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 26, 26, 1);
    a64_add_imm(&mut w, 0, 26, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, STRING_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_add_imm(&mut w, 10, 24, 16);
    a64_add_imm(&mut w, 11, 0, 16);
    a64_mov_imm64(&mut w, 12, 0);
    let pr_cp = w.len();
    a64_cmp(&mut w, 12, 25);
    let pr_cpd = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 13, 10, 12);
    a64_strb_reg(&mut w, 13, 11, 12);
    a64_add_imm(&mut w, 12, 12, 1);
    a64_b_to(&mut w, pr_cp);
    patch_bcond_here(&mut w, pr_cpd);
    a64_mov(&mut w, 24, 0);
    a64_sub(&mut w, 2, 26, 25);
    patch_cbnz_here(&mut w, pr_has_sp, 2);
    a64_mov_from_sp(&mut w, 9);
    w.push(0xB940_0120);
    a64_add(&mut w, 1, 24, 25);
    a64_add_imm(&mut w, 1, 1, 16);
    a64_syscall(&mut w, 63);
    a64_mov_imm64(&mut w, 9, (-4i64) as u64); // -EINTR
    a64_cmp(&mut w, 0, 9);
    let pr_rd_eintr = a64_bcond_placeholder(&mut w, 0);
    patch_bcond(&mut w, pr_rd_eintr, pr_rd);
    a64_cmp_imm(&mut w, 0, 0);
    let pr_rd2 = a64_bcond_placeholder(&mut w, 13);
    a64_add(&mut w, 25, 25, 0);
    a64_b_to(&mut w, pr_rd);
    patch_bcond_here(&mut w, pr_rd2);
    a64_mov_from_sp(&mut w, 9);
    w.push(0xB940_0120);
    a64_syscall(&mut w, 57);
    a64_mov_from_sp(&mut w, 9);
    a64_str(&mut w, 31, 9, 8); // zero wait status slot
    let pr_wait_lp = w.len();
    a64_mov(&mut w, 0, 23);
    a64_mov_from_sp(&mut w, 1);
    a64_add_imm(&mut w, 1, 1, 8);
    a64_mov_imm64(&mut w, 2, 0);
    a64_mov_imm64(&mut w, 3, 0);
    a64_syscall(&mut w, 260); // SYS_wait4
    a64_mov_imm64(&mut w, 9, (-4i64) as u64); // -EINTR
    a64_cmp(&mut w, 0, 9);
    let pr_wait_eintr = a64_bcond_placeholder(&mut w, 0);
    patch_bcond(&mut w, pr_wait_eintr, pr_wait_lp);
    a64_mov_from_sp(&mut w, 9);
    w.push(0xB940_092A); // ldr w10, [x9, #8] (wait status)
    a64_add_sp(&mut w, 128);
    let pr_wait_err = a64_tbnz_sign(&mut w, 0);
    let pr_ex_ok = a64_cbz_placeholder(&mut w, 10);
    patch_tbnz_here(&mut w, pr_wait_err);
    raise_net_err(&mut w);
    patch_cbz_here(&mut w, pr_ex_ok, 10);
    a64_str(&mut w, 25, 24, 8);
    a64_add(&mut w, 9, 24, 25);
    w.push(0x3900_413F);
    a64_mov(&mut w, 0, 24);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // TcpListen(addr) -> socket(198)+setsockopt(208)+bind(200)+listen(201)
    a64_cmp_imm(&mut w, 19, Intrinsic::TcpListen as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_sub_sp(&mut w, 32);
    a64_ldr(&mut w, 9, 21, 0);
    a64_add_imm(&mut w, 0, 9, 16);
    a64_ldr(&mut w, 1, 9, 8);
    a64_mov_from_sp(&mut w, 2);
    a64_bl_to(&mut w, resolve_addr_word);
    let tl_e1 = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 0, 2);
    a64_mov_imm64(&mut w, 1, 1);
    a64_mov_imm64(&mut w, 2, 0);
    a64_syscall(&mut w, 198);
    let tl_e2 = a64_tbnz_sign(&mut w, 0);
    a64_mov(&mut w, 23, 0);
    a64_mov_from_sp(&mut w, 9);
    a64_mov_imm64(&mut w, 10, 1);
    a64_str(&mut w, 10, 9, 16);
    a64_mov(&mut w, 0, 23);
    a64_mov_imm64(&mut w, 1, 1);
    a64_mov_imm64(&mut w, 2, 2);
    a64_add_imm(&mut w, 3, 9, 16);
    a64_mov_imm64(&mut w, 4, 4);
    a64_syscall(&mut w, 208);
    a64_mov(&mut w, 0, 23);
    a64_mov_from_sp(&mut w, 1);
    a64_mov_imm64(&mut w, 2, 16);
    a64_syscall(&mut w, 200);
    let tl_e3 = a64_tbnz_sign(&mut w, 0);
    a64_mov(&mut w, 0, 23);
    a64_mov_imm64(&mut w, 1, 128);
    a64_syscall(&mut w, 201);
    let tl_e4 = a64_tbnz_sign(&mut w, 0);
    a64_add_sp(&mut w, 32);
    a64_mov(&mut w, 0, 23);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_tbnz_here(&mut w, tl_e3);
    patch_tbnz_here(&mut w, tl_e4);
    a64_mov(&mut w, 0, 23);
    a64_syscall(&mut w, 57);
    patch_cbz_here(&mut w, tl_e1, 0);
    patch_tbnz_here(&mut w, tl_e2);
    a64_add_sp(&mut w, 32);
    raise_net_err(&mut w);
    patch_bcond_here(&mut w, skip);

    // TcpAccept(listener) -> accept(202)
    a64_cmp_imm(&mut w, 19, Intrinsic::TcpAccept as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    a64_mov_imm64(&mut w, 1, 0);
    a64_mov_imm64(&mut w, 2, 0);
    a64_syscall(&mut w, 202);
    let ok = a64_tbz_sign(&mut w, 0);
    raise_net_err(&mut w);
    patch_tbnz_here(&mut w, ok);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // TcpConnect(addr) -> socket(198)+connect(203)
    a64_cmp_imm(&mut w, 19, Intrinsic::TcpConnect as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_sub_sp(&mut w, 32);
    a64_ldr(&mut w, 9, 21, 0);
    a64_add_imm(&mut w, 0, 9, 16);
    a64_ldr(&mut w, 1, 9, 8);
    a64_mov_from_sp(&mut w, 2);
    a64_bl_to(&mut w, resolve_addr_word);
    let tc_e1 = a64_cbz_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 0, 2);
    a64_mov_imm64(&mut w, 1, 1);
    a64_mov_imm64(&mut w, 2, 0);
    a64_syscall(&mut w, 198);
    let tc_e2 = a64_tbnz_sign(&mut w, 0);
    a64_mov(&mut w, 23, 0);
    a64_mov(&mut w, 0, 23);
    a64_mov_from_sp(&mut w, 1);
    a64_mov_imm64(&mut w, 2, 16);
    a64_syscall(&mut w, 203);
    let tc_e3 = a64_tbnz_sign(&mut w, 0);
    a64_add_sp(&mut w, 32);
    a64_mov(&mut w, 0, 23);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_tbnz_here(&mut w, tc_e3);
    a64_mov(&mut w, 0, 23);
    a64_syscall(&mut w, 57);
    patch_cbz_here(&mut w, tc_e1, 0);
    patch_tbnz_here(&mut w, tc_e2);
    a64_add_sp(&mut w, 32);
    raise_net_err(&mut w);
    patch_bcond_here(&mut w, skip);

    // TcpRead(fd, max_bytes) -> read(63) -> String
    a64_cmp_imm(&mut w, 19, Intrinsic::TcpRead as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 23, 21, 0);
    a64_ldr(&mut w, 24, 21, 8);
    a64_cmp_imm(&mut w, 24, 1);
    let tr_ge = a64_bcond_placeholder(&mut w, 2);
    a64_mov_imm64(&mut w, 24, 1);
    patch_bcond_here(&mut w, tr_ge);
    a64_mov_imm64(&mut w, 9, 1_048_576);
    a64_cmp(&mut w, 24, 9);
    let tr_le = a64_bcond_placeholder(&mut w, 9);
    a64_mov(&mut w, 24, 9);
    patch_bcond_here(&mut w, tr_le);
    a64_add_imm(&mut w, 0, 24, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov(&mut w, 25, 0);
    a64_mov_imm64(&mut w, 9, STRING_HEADER);
    a64_str(&mut w, 9, 25, 0);
    a64_mov(&mut w, 0, 23);
    a64_add_imm(&mut w, 1, 25, 16);
    a64_mov(&mut w, 2, 24);
    a64_syscall(&mut w, 63);
    let ok = a64_tbz_sign(&mut w, 0);
    raise_net_err(&mut w);
    patch_tbnz_here(&mut w, ok);
    a64_str(&mut w, 0, 25, 8);
    a64_add(&mut w, 9, 25, 0);
    w.push(0x3900_413F);
    a64_mov(&mut w, 0, 25);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // TcpWrite(fd, data) -> write(64) -> USize
    a64_cmp_imm(&mut w, 19, Intrinsic::TcpWrite as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    a64_ldr(&mut w, 9, 21, 8);
    a64_add_imm(&mut w, 1, 9, 16);
    a64_ldr(&mut w, 2, 9, 8);
    a64_syscall(&mut w, 64);
    let ok = a64_tbz_sign(&mut w, 0);
    raise_net_err(&mut w);
    patch_tbnz_here(&mut w, ok);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // HandleClose(fd) -> close(57)
    a64_cmp_imm(&mut w, 19, Intrinsic::HandleClose as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    a64_syscall(&mut w, 57);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeThreadSpawn(closure: (Fn () Any)) -> I64 (ctx ptr) via SYS_clone(220, CLONE_SETTLS)
    // Allocates a completely private Immix arena + IsolateState bound to the worker's tpidr_el0!
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeThreadSpawn as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 23, 21, 0); // closure
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 1, WORKER_CTX_BYTES);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let ts_ctx_fail = a64_tbnz_sign(&mut w, 0);
    a64_mov(&mut w, 24, 0); // ctx
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 1, 2 * 1024 * 1024);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let ts_stk_fail = a64_tbnz_sign(&mut w, 0);
    a64_str(&mut w, 0, 24, 24); // ctx.stack_base
    // Deep-export closure & its captures into an isolated transfer slab (zero cross-heap pointers!)
    a64_mov(&mut w, 0, 23);
    a64_bl_to(&mut w, rt_isolate_export_closure_word);
    a64_str(&mut w, 0, 24, 0); // ctx.closure = exported slab | 1 (or raw non-heap closure)
    a64_mov_imm64(&mut w, 9, u64::MAX);
    a64_cmp(&mut w, 0, 9);
    let ts_clo_fail = a64_bcond_placeholder(&mut w, 0); // b.eq -> non-sendable closure, clean up and return 0
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 1, WORKER_MMAP_BYTES);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let ts_iso_fail = a64_tbnz_sign(&mut w, 0);
    a64_str(&mut w, 0, 24, 32); // ctx.worker_region_base
    // Snapshot spawner's BSS_GLOBALS into ctx without leaking raw main-heap pointers!
    // x19=heap_base, x20=heap_bytes (for is_in_my_heap_word), x21=src_globals, x22=ctx+64, x25=ctx+65600, x26=idx, x27=8192
    a64_abs_load(&mut w, 19, BSS_HEAP_BASE);
    a64_abs_load(&mut w, 20, BSS_IMMIX_LIMIT_LINE);
    a64_lsl_imm(&mut w, 20, 20, 7);
    a64_abs_load(&mut w, 9, BSS_ISO_IS_WORKER);
    let ts_src_w = a64_cbnz_placeholder(&mut w, 9);
    a64_mov_imm64(&mut w, 21, BSS_GLOBALS);
    let ts_src_ok = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, ts_src_w, 9);
    a64_worker_globals_lea(&mut w, 21);
    patch_b_here(&mut w, ts_src_ok);
    a64_mov_imm64(&mut w, 9, WORKER_CTX_GLOBALS_OFF);
    a64_add(&mut w, 22, 24, 9);
    a64_mov_imm64(&mut w, 9, WORKER_CTX_TAGS_OFF);
    a64_add(&mut w, 25, 24, 9);
    a64_mov_imm64(&mut w, 26, 0);
    a64_mov_imm64(&mut w, 27, 8192);
    let ts_gl_lp = w.len();
    a64_cmp(&mut w, 26, 27);
    let ts_gl_done = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsl_imm(&mut w, 9, 26, 3);
    a64_add(&mut w, 10, 21, 9);
    a64_ldr(&mut w, 0, 10, 0); // x0 = src_globals[i]
    let ts_gl_next1 = a64_cbz_placeholder(&mut w, 0);
    a64_bl_to(&mut w, is_in_my_heap_word);
    let ts_gl_heap = a64_cbnz_placeholder(&mut w, 9);
    // Scalar / .rodata pointer: copy directly (tag stays 0)
    a64_lsl_imm(&mut w, 9, 26, 3);
    a64_add(&mut w, 10, 22, 9);
    a64_str(&mut w, 0, 10, 0);
    let ts_gl_next2 = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, ts_gl_heap, 9);
    a64_ldr(&mut w, 9, 0, 0); // hdr
    a64_cmp_imm(&mut w, 9, CELL_HEADER as u32);
    let ts_gl_not_cell = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 0, 8); // inner = cell.val
    a64_bl_to(&mut w, is_in_my_heap_word);
    let ts_cell_heap = a64_cbnz_placeholder(&mut w, 9);
    // Cell holding scalar/.rodata (tag = 3)
    a64_lsl_imm(&mut w, 10, 26, 3);
    a64_add(&mut w, 10, 22, 10);
    a64_str(&mut w, 0, 10, 0);
    a64_add(&mut w, 10, 25, 26);
    a64_mov_imm64(&mut w, 9, 3);
    w.push(0x3900_0000 | (10 << 5) | 9);
    let ts_gl_next3 = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, ts_cell_heap, 9);
    // Cell holding sendable heap value (tag = 4)
    a64_bl_to(&mut w, rt_isolate_export_word);
    a64_mov_imm64(&mut w, 9, u64::MAX);
    a64_cmp(&mut w, 0, 9);
    let ts_gl_next5 = a64_bcond_placeholder(&mut w, 0);
    a64_lsl_imm(&mut w, 10, 26, 3);
    a64_add(&mut w, 10, 22, 10);
    a64_str(&mut w, 0, 10, 0);
    a64_add(&mut w, 10, 25, 26);
    a64_mov_imm64(&mut w, 9, 4);
    w.push(0x3900_0000 | (10 << 5) | 9);
    let ts_gl_next6 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, ts_gl_not_cell);
    a64_bl_to(&mut w, rt_isolate_export_word);
    a64_mov_imm64(&mut w, 9, u64::MAX); // -1
    a64_cmp(&mut w, 0, 9);
    let ts_gl_next4 = a64_bcond_placeholder(&mut w, 0); // b.eq -> non-sendable, leave 0!
    a64_lsl_imm(&mut w, 10, 26, 3);
    a64_add(&mut w, 10, 22, 10);
    a64_str(&mut w, 0, 10, 0);
    a64_add(&mut w, 10, 25, 26);
    a64_mov_imm64(&mut w, 9, 1); // tag = 1 (transfer slab)
    w.push(0x3900_0000 | (10 << 5) | 9); // strb w9, [x10]
    patch_cbz_here(&mut w, ts_gl_next1, 0);
    patch_b_here(&mut w, ts_gl_next2);
    patch_b_here(&mut w, ts_gl_next3);
    patch_bcond_here(&mut w, ts_gl_next4);
    patch_bcond_here(&mut w, ts_gl_next5);
    patch_b_here(&mut w, ts_gl_next6);
    a64_add_imm(&mut w, 26, 26, 1);
    a64_b_to(&mut w, ts_gl_lp);
    patch_bcond_here(&mut w, ts_gl_done);
    a64_ldr(&mut w, 0, 24, 32); // worker_region_base
    a64_mov_imm64(&mut w, 3, WORKER_MMAP_BYTES - ISOLATE_STATE_BYTES);
    a64_add(&mut w, 3, 0, 3); // x3 = worker_iso (CLONE_SETTLS tls arg on AArch64!)
    a64_ldr(&mut w, 1, 24, 24); // stack_base
    a64_mov_imm64(&mut w, 9, 2 * 1024 * 1024 - 16);
    a64_add(&mut w, 1, 1, 9); // child_sp (16-byte aligned!)
    a64_str(&mut w, 24, 1, 0); // [child_sp] = ctx
    // CLONE_VM|CLONE_FS|CLONE_FILES|CLONE_SIGHAND|CLONE_THREAD|CLONE_SETTLS|CLONE_PARENT_SETTID|CLONE_CHILD_CLEARTID
    // = 0x0039_0F00: kernel writes child TID into ctx.tid (+56) before returning, and clears+futex-wakes ONLY after thread exit!
    a64_mov_imm64(&mut w, 0, 0x0039_0F00);
    // x1 already holds child_sp, x3 already holds worker_iso!
    a64_add_imm(&mut w, 2, 24, 56); // ptid = &ctx.tid
    a64_add_imm(&mut w, 4, 24, 56); // ctid = &ctx.tid
    a64_syscall(&mut w, 220); // SYS_clone
    let ts_parent = a64_cbnz_placeholder(&mut w, 0);
    // --- CHILD THREAD (tpidr_el0 already points to worker_iso!) ---
    a64_mov_from_sp(&mut w, 9);
    a64_ldr(&mut w, 24, 9, 0); // ctx
    a64_add_sp(&mut w, 16);
    a64_mov_from_sp(&mut w, 9);
    a64_abs_store(&mut w, BSS_STACK_TOP, 9, 10);
    a64_ldr(&mut w, 25, 24, 32); // x25 = worker_region_base
    a64_mov(&mut w, 0, 25);
    a64_abs_store(&mut w, BSS_ISO_REGION_BASE, 0, 9);
    a64_abs_store(&mut w, BSS_HEAP_BASE, 0, 9);
    a64_abs_store(&mut w, BSS_HEAP_CUR, 0, 9);
    a64_mov_imm64(&mut w, 1, WORKER_INITIAL_LIMIT_LINES * 128);
    a64_add(&mut w, 2, 0, 1);
    a64_abs_store(&mut w, BSS_HEAP_END, 2, 9);
    a64_mov_imm64(&mut w, 1, WORKER_HEAP_BYTES);
    a64_abs_store(&mut w, BSS_ISO_HEAP_BYTES, 1, 9);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_LINE_MARKS, 0, 9);
    a64_mov_imm64(&mut w, 1, WORKER_TOTAL_LINES);
    a64_abs_store(&mut w, BSS_ISO_TOTAL_LINES, 1, 9);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_BLOCK_META, 0, 9);
    a64_mov_imm64(&mut w, 1, WORKER_NUM_BLOCKS);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_MARK_STACK, 0, 9);
    a64_mov_imm64(&mut w, 1, WORKER_MARK_STACK_CAP);
    a64_abs_store(&mut w, BSS_ISO_MARK_STACK_CAP, 1, 9);
    a64_mov_imm64(&mut w, 1, WORKER_REF_BUF_OFFSET);
    a64_abs_store(&mut w, BSS_ISO_REF_BUF_OFFSET, 1, 9);
    a64_mov_imm64(&mut w, 1, WORKER_MARK_STACK_BYTES);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_SCRATCH_CUR, 0, 9);
    a64_mov_imm64(&mut w, 1, WORKER_SCRATCH_BYTES);
    a64_add(&mut w, 0, 0, 1);
    a64_abs_store(&mut w, BSS_SCRATCH_END, 0, 9);
    a64_mov_imm64(&mut w, 0, WORKER_INITIAL_LIMIT_LINES);
    a64_abs_store(&mut w, BSS_IMMIX_SCAN_LINE, 0, 9);
    a64_abs_store(&mut w, BSS_IMMIX_LIMIT_LINE, 0, 9);
    a64_abs_store(&mut w, BSS_GC_EPOCH, 31, 9);
    a64_mov_imm64(&mut w, 0, 1);
    a64_abs_store(&mut w, BSS_ISO_IS_WORKER, 0, 9);
    a64_abs_store(&mut w, BSS_DELIM_NEXT, 0, 9);
    a64_abs_store(&mut w, BSS_ISO_CTX, 24, 9);
    // Populate worker's private TLS BSS_GLOBALS from ctx snapshot (importing slabs & 0-cap closures)
    // x21=worker_globals, x22=ctx+64, x23=ctx+65600, x26=idx, x27=8192
    a64_worker_globals_lea(&mut w, 21);
    a64_mov_imm64(&mut w, 9, WORKER_CTX_GLOBALS_OFF);
    a64_add(&mut w, 22, 24, 9);
    a64_mov_imm64(&mut w, 9, WORKER_CTX_TAGS_OFF);
    a64_add(&mut w, 23, 24, 9);
    a64_mov_imm64(&mut w, 26, 0);
    a64_mov_imm64(&mut w, 27, 8192);
    let w_cg_lp = w.len();
    a64_cmp(&mut w, 26, 27);
    let w_cg_dn = a64_bcond_placeholder(&mut w, 2); // b.hs
    a64_lsl_imm(&mut w, 9, 26, 3);
    a64_add(&mut w, 10, 22, 9);
    a64_ldr(&mut w, 0, 10, 0);
    a64_add(&mut w, 10, 23, 26);
    w.push(0x3940_0000 | (10 << 5) | 9); // ldrb w9, [x10]
    let w_cg_tag0 = a64_cbz_placeholder(&mut w, 9);
    a64_cmp_imm(&mut w, 9, 1);
    let w_cg_not1 = a64_bcond_placeholder(&mut w, 1);
    a64_bl_to(&mut w, rt_isolate_import_word);
    let w_cg_store1 = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, w_cg_not1);
    a64_cmp_imm(&mut w, 9, 3);
    let w_cg_tag3 = a64_bcond_placeholder(&mut w, 0);
    a64_bl_to(&mut w, rt_isolate_import_word);
    patch_bcond_here(&mut w, w_cg_tag3);
    a64_mov(&mut w, 28, 0);
    a64_mov_imm64(&mut w, 0, 16);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, CELL_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_str(&mut w, 28, 0, 8);
    let w_cg_store2 = a64_b_placeholder(&mut w);
    patch_cbz_here(&mut w, w_cg_tag0, 9);
    let w_cg_next = a64_cbz_placeholder(&mut w, 0);
    patch_b_here(&mut w, w_cg_store1);
    patch_b_here(&mut w, w_cg_store2);
    a64_lsl_imm(&mut w, 9, 26, 3);
    a64_add(&mut w, 10, 21, 9);
    a64_str(&mut w, 0, 10, 0);
    patch_cbz_here(&mut w, w_cg_next, 0);
    a64_add_imm(&mut w, 26, 26, 1);
    a64_b_to(&mut w, w_cg_lp);
    patch_bcond_here(&mut w, w_cg_dn);
    // Import worker's deep-exported closure into its own private heap & invoke closure(closure)
    a64_ldr(&mut w, 0, 24, 0); // ctx.closure (slab | 1 or raw ptr)
    a64_str(&mut w, 31, 24, 0); // clear slab handle
    a64_bl_to(&mut w, rt_isolate_import_word); // x0 = private-heap closure
    a64_ldr(&mut w, 9, 0, 16); // code_ptr
    w.push(0xD63F_0120); // blr x9
    // Deep-export return value into OS transfer slab
    a64_bl_to(&mut w, rt_isolate_export_word);
    a64_str(&mut w, 0, 24, 8); // ctx.result = exported_handle
    // Free all worker mmap-backed large objects
    a64_abs_load(&mut w, 26, BSS_LARGE_LIST);
    let wf_lg_lp = w.len();
    let wf_lg_dn = a64_cbz_placeholder(&mut w, 26);
    a64_ldr(&mut w, 27, 26, 0); // next
    a64_mov(&mut w, 0, 26);
    a64_ldr(&mut w, 1, 26, 8); // os_size
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov(&mut w, 26, 27);
    a64_b_to(&mut w, wf_lg_lp);
    patch_cbz_here(&mut w, wf_lg_dn, 26);
    // Free all worker persistent W^X JIT pages
    a64_abs_load(&mut w, 26, BSS_ISO_JIT_LIST);
    let wf_jit_lp = w.len();
    let wf_jit_dn = a64_cbz_placeholder(&mut w, 26);
    a64_ldr(&mut w, 27, 26, 0); // next
    a64_mov(&mut w, 0, 26);
    a64_ldr(&mut w, 1, 26, 8); // os_size
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov(&mut w, 26, 27);
    a64_b_to(&mut w, wf_jit_lp);
    patch_cbz_here(&mut w, wf_jit_dn, 26);
    // Free all worker FLJX global blocks
    a64_abs_load(&mut w, 26, BSS_FLJX_GLOBALS_LIST);
    let wf_fljx_g_lp = w.len();
    let wf_fljx_g_dn = a64_cbz_placeholder(&mut w, 26);
    a64_ldr(&mut w, 27, 26, 0); // next
    a64_mov(&mut w, 0, 26);
    a64_ldr(&mut w, 1, 26, 8); // os_size
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov(&mut w, 26, 27);
    a64_b_to(&mut w, wf_fljx_g_lp);
    patch_cbz_here(&mut w, wf_fljx_g_dn, 26);
    // Free worker's entire private Immix arena + IsolateState (no tpidr_el0 access after this!)
    a64_mov(&mut w, 0, 25);
    a64_mov_imm64(&mut w, 1, WORKER_MMAP_BYTES);
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov_imm64(&mut w, 9, 1);
    a64_add_imm(&mut w, 10, 24, 16);
    w.push(0xC89F_FD49); // stlr x9, [x10] (ctx.done = 1)
    a64_add_imm(&mut w, 0, 24, 16);
    a64_mov_imm64(&mut w, 1, 1); // FUTEX_WAKE
    a64_mov_imm64(&mut w, 2, 1);
    a64_mov_imm64(&mut w, 3, 0);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 98); // SYS_futex
    // Also wake any waiter parked on BSS_CHAN_EPOCH
    a64_mov_imm64(&mut w, 10, BSS_CHAN_EPOCH);
    let we_inc = w.len();
    w.push(0x885F_FD49); // ldaxr w9, [x10]
    a64_add_imm(&mut w, 9, 9, 1);
    w.push(0x880B_FD49); // stlxr w11, w9, [x10]
    a64_cbnz_to(&mut w, 11, we_inc);
    a64_mov(&mut w, 0, 10);
    a64_mov_imm64(&mut w, 1, 1); // FUTEX_WAKE
    a64_mov_imm64(&mut w, 2, 0x7FFF_FFFF);
    a64_mov_imm64(&mut w, 3, 0);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 98); // SYS_futex
    a64_mov_imm64(&mut w, 0, 0);
    a64_syscall(&mut w, 93); // SYS_exit (thread only!)
    w.push(0xD420_0000);
    // --- PARENT THREAD ---
    patch_cbnz_here(&mut w, ts_parent, 0);
    let ts_ok = a64_tbz_sign(&mut w, 0);
    // Free any exported global slabs on SYS_clone failure
    a64_mov_imm64(&mut w, 9, WORKER_CTX_GLOBALS_OFF);
    a64_add(&mut w, 22, 24, 9);
    a64_mov_imm64(&mut w, 9, WORKER_CTX_TAGS_OFF);
    a64_add(&mut w, 25, 24, 9);
    a64_mov_imm64(&mut w, 26, 0);
    a64_mov_imm64(&mut w, 27, 8192);
    let ts_cl_lp = w.len();
    a64_cmp(&mut w, 26, 27);
    let ts_cl_dn = a64_bcond_placeholder(&mut w, 2);
    a64_add(&mut w, 10, 25, 26);
    w.push(0x3940_0000 | (10 << 5) | 9); // ldrb w9, [x10]
    a64_cmp_imm(&mut w, 9, 1);
    let ts_cl_fr = a64_bcond_placeholder(&mut w, 0);
    a64_cmp_imm(&mut w, 9, 4);
    let ts_cl_sk = a64_bcond_placeholder(&mut w, 1);
    patch_bcond_here(&mut w, ts_cl_fr);
    a64_lsl_imm(&mut w, 9, 26, 3);
    a64_add(&mut w, 10, 22, 9);
    a64_ldr(&mut w, 0, 10, 0);
    a64_mov_imm64(&mut w, 9, !1u64);
    a64_and(&mut w, 0, 0, 9);
    a64_ldr(&mut w, 1, 0, 8);
    a64_syscall(&mut w, SYS_MUNMAP);
    patch_bcond_here(&mut w, ts_cl_sk);
    a64_add_imm(&mut w, 26, 26, 1);
    a64_b_to(&mut w, ts_cl_lp);
    patch_bcond_here(&mut w, ts_cl_dn);
    a64_ldr(&mut w, 0, 24, 32);
    a64_mov_imm64(&mut w, 1, WORKER_MMAP_BYTES);
    a64_syscall(&mut w, SYS_MUNMAP);
    patch_tbnz_here(&mut w, ts_iso_fail);
    // Free exported closure slab if bit 0 set (and not u64::MAX)
    a64_ldr(&mut w, 0, 24, 0);
    a64_mov_imm64(&mut w, 9, u64::MAX);
    a64_cmp(&mut w, 0, 9);
    let ts_no_cslab1 = a64_bcond_placeholder(&mut w, 0);
    a64_mov_imm64(&mut w, 9, 1);
    a64_and(&mut w, 9, 0, 9);
    let ts_no_cslab2 = a64_cbz_placeholder(&mut w, 9);
    a64_mov_imm64(&mut w, 9, !1u64);
    a64_and(&mut w, 0, 0, 9);
    a64_ldr(&mut w, 1, 0, 8);
    a64_syscall(&mut w, SYS_MUNMAP);
    patch_bcond_here(&mut w, ts_no_cslab1);
    patch_cbz_here(&mut w, ts_no_cslab2, 9);
    a64_ldr(&mut w, 0, 24, 24);
    a64_mov_imm64(&mut w, 1, 2 * 1024 * 1024);
    a64_syscall(&mut w, SYS_MUNMAP);
    patch_tbnz_here(&mut w, ts_stk_fail);
    a64_mov(&mut w, 0, 24);
    a64_mov_imm64(&mut w, 1, WORKER_CTX_BYTES);
    a64_syscall(&mut w, SYS_MUNMAP);
    patch_tbnz_here(&mut w, ts_ctx_fail);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    // Non-sendable closure capture: release stack and ctx, return -1 (SendabilityError).
    patch_bcond_here(&mut w, ts_clo_fail);
    a64_ldr(&mut w, 0, 24, 24);
    a64_mov_imm64(&mut w, 1, 2 * 1024 * 1024);
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov(&mut w, 0, 24);
    a64_mov_imm64(&mut w, 1, WORKER_CTX_BYTES);
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov_imm64(&mut w, 0, u64::MAX);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_tbnz_here(&mut w, ts_ok);
    // Link ctx into per-isolate BSS_ACTIVE_CTXS so spawner GC pins ctx.closure while running!
    a64_abs_load(&mut w, 9, BSS_ACTIVE_CTXS);
    a64_str(&mut w, 9, 24, 48);
    a64_abs_store(&mut w, BSS_ACTIVE_CTXS, 24, 10);
    a64_mov(&mut w, 0, 24);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeThreadJoin(ctx: I64) -> Any
    //   ctx > 0: blocking wait on kernel CLONE_CHILD_CLEARTID futex;
    //   ctx < 0: non-blocking/timed poll (`-ctx` with bit 0 = 0 -> 0ms, bit 0 = 1 -> 1ms),
    //            returning boxed Bool(false) while still running, or importing result once done!
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeThreadJoin as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 24, 21, 0);
    let tj_blocking = a64_tbz_sign(&mut w, 24);
    w.push(0xCB18_03F8); // neg x24, x24
    a64_mov_imm64(&mut w, 9, 1);
    a64_and(&mut w, 25, 24, 9); // wait_bit
    a64_mov_imm64(&mut w, 9, !1u64);
    a64_and(&mut w, 24, 24, 9); // real page-aligned ctx
    a64_add_imm(&mut w, 10, 24, 56);
    w.push(0x88DF_FD49); // ldar w9, [x10]
    let tj_poll_ok1 = a64_cbz_placeholder(&mut w, 9);
    let tj_still_run1 = a64_cbz_placeholder(&mut w, 25);
    // 1ms timed FUTEX_WAIT(&ctx.tid, expected_tid, {0, 1_000_000})
    w.push(0xD100_43FF); // sub sp, sp, #16
    a64_mov_imm64(&mut w, 11, 1_000_000);
    a64_str(&mut w, 31, 31, 0);
    a64_str(&mut w, 11, 31, 8);
    a64_mov(&mut w, 0, 10);
    a64_mov_imm64(&mut w, 1, 0);
    a64_mov(&mut w, 2, 9);
    a64_mov_from_sp(&mut w, 3);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 98); // SYS_futex
    w.push(0x9100_43FF); // add sp, sp, #16
    a64_add_imm(&mut w, 10, 24, 56);
    w.push(0x88DF_FD49); // ldar w9, [x10]
    let tj_poll_ok2 = a64_cbz_placeholder(&mut w, 9);
    patch_cbz_here(&mut w, tj_still_run1, 25);
    a64_mov_imm64(&mut w, 0, 24);
    a64_bl_to(&mut w, bump_alloc_word);
    a64_mov_imm64(&mut w, 9, ANY_BOX_HEADER);
    a64_str(&mut w, 9, 0, 0);
    a64_mov_imm64(&mut w, 9, 2); // Bool tag
    a64_str(&mut w, 9, 0, 8);
    a64_str(&mut w, 31, 0, 16);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_tbnz_here(&mut w, tj_blocking);
    let tj_lp = w.len();
    a64_add_imm(&mut w, 10, 24, 56); // &ctx.tid
    w.push(0x88DF_FD49); // ldar w9, [x10] (kernel zeroes ctx.tid ONLY after thread completely exits!)
    let tj_ok = a64_cbz_placeholder(&mut w, 9);
    a64_mov(&mut w, 0, 10);
    a64_mov_imm64(&mut w, 1, 0); // FUTEX_WAIT
    a64_mov(&mut w, 2, 9); // expected tid
    a64_mov_imm64(&mut w, 3, 0);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 98); // SYS_futex
    a64_b_to(&mut w, tj_lp);
    patch_cbz_here(&mut w, tj_poll_ok1, 9);
    patch_cbz_here(&mut w, tj_poll_ok2, 9);
    patch_cbz_here(&mut w, tj_ok, 9);
    // Unlink ctx from per-isolate BSS_ACTIVE_CTXS before freeing ctx!
    a64_abs_lea(&mut w, 10, BSS_ACTIVE_CTXS);
    let ul_lp = w.len();
    a64_ldr(&mut w, 9, 10, 0);
    let ul_dn = a64_cbz_placeholder(&mut w, 9);
    a64_cmp(&mut w, 9, 24);
    let ul_nx = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 11, 9, 48);
    a64_str(&mut w, 11, 10, 0);
    let ul_fd = a64_b_placeholder(&mut w);
    patch_bcond_here(&mut w, ul_nx);
    a64_add_imm(&mut w, 10, 9, 48);
    a64_b_to(&mut w, ul_lp);
    patch_cbz_here(&mut w, ul_dn, 9);
    patch_b_here(&mut w, ul_fd);
    a64_ldr(&mut w, 25, 24, 8); // exported result handle
    a64_ldr(&mut w, 0, 24, 24);
    a64_mov_imm64(&mut w, 1, 2 * 1024 * 1024);
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov(&mut w, 0, 24);
    a64_mov_imm64(&mut w, 1, WORKER_CTX_BYTES);
    a64_syscall(&mut w, SYS_MUNMAP);
    a64_mov_imm64(&mut w, 9, u64::MAX);
    a64_cmp(&mut w, 25, 9);
    let tj_send_ok = a64_bcond_placeholder(&mut w, 1); // b.ne
    a64_mov_imm64(&mut w, 0, nonsend_iso_err);
    a64_bl_to(&mut w, raise_diag_word);
    a64_mov(&mut w, 11, 0);
    a64_b_to(&mut w, restore_word);
    patch_bcond_here(&mut w, tj_send_ok);
    a64_mov(&mut w, 0, 25);
    a64_bl_to(&mut w, rt_isolate_import_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeThreadCancel(ctx: I64) -> Unit
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeThreadCancel as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    let tc_done = a64_cbz_placeholder(&mut w, 9);
    a64_add_imm(&mut w, 10, 9, 40);
    a64_mov_imm64(&mut w, 11, 1);
    w.push(0xC89F_FD4B); // stlr x11, [x10] (ctx.cancel_flag = 1)
    a64_mov_imm64(&mut w, 10, BSS_CHAN_EPOCH);
    let tc_inc = w.len();
    w.push(0x885F_FD49); // ldaxr w9, [x10]
    a64_add_imm(&mut w, 9, 9, 1);
    w.push(0x880B_FD49); // stlxr w11, w9, [x10]
    a64_cbnz_to(&mut w, 11, tc_inc);
    a64_mov(&mut w, 0, 10);
    a64_mov_imm64(&mut w, 1, 1); // FUTEX_WAKE
    a64_mov_imm64(&mut w, 2, 0x7FFF_FFFF);
    a64_mov_imm64(&mut w, 3, 0);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 98); // SYS_futex
    patch_cbz_here(&mut w, tc_done, 9);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeThreadIsCancelled() -> Bool
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeThreadIsCancelled as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_abs_load(&mut w, 0, BSS_ISO_CTX);
    let tic_done = a64_cbz_placeholder(&mut w, 0);
    a64_add_imm(&mut w, 10, 0, 40);
    w.push(0xC8DF_FD40); // ldar x0, [x10]
    patch_cbz_here(&mut w, tic_done, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeIsWorkerThread() -> Bool (single TLS load from tpidr_el0!)
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeIsWorkerThread as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_abs_load(&mut w, 0, BSS_ISO_IS_WORKER);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeIsolateExport(val: Any) -> I64
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeIsolateExport as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    a64_bl_to(&mut w, rt_isolate_export_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeIsolateImport(handle: I64) -> Any
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeIsolateImport as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 0, 21, 0);
    a64_bl_to(&mut w, rt_isolate_import_word);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeLockAcquire() -> Unit
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeLockAcquire as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 10, BSS_CHAN_LOCK);
    a64_mov_imm64(&mut w, 13, 1);
    let cl_acq = w.len();
    w.push(0xC85F_FD4B); // ldaxr x11, [x10]
    let cl_busy = a64_cbnz_placeholder(&mut w, 11);
    w.push(0xC80C_FD4D); // stlxr w12, x13, [x10]
    a64_cbnz_to(&mut w, 12, cl_acq);
    let cl_got = a64_b_placeholder(&mut w);
    patch_cbnz_here(&mut w, cl_busy, 11);
    w.push(0xD503_203F); // yield
    a64_b_to(&mut w, cl_acq);
    patch_b_here(&mut w, cl_got);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeLockRelease() -> Unit
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeLockRelease as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 10, BSS_CHAN_LOCK);
    w.push(0xC89F_FD5F); // stlr xzr, [x10]
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeChanUnlockWait() -> Unit (caller holds BSS_CHAN_LOCK!)
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeChanUnlockWait as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 0, BSS_CHAN_EPOCH);
    a64_ldr32(&mut w, 2, 0, 0); // w2 = epoch (read under lock!)
    a64_mov_imm64(&mut w, 10, BSS_CHAN_LOCK);
    w.push(0xC89F_FD5F); // stlr xzr, [x10] (release lock)
    a64_mov_imm64(&mut w, 1, 0); // FUTEX_WAIT
    a64_mov_imm64(&mut w, 3, 0);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 98); // SYS_futex
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeChanNotify() -> Unit
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeChanNotify as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 10, BSS_CHAN_EPOCH);
    let cn_inc = w.len();
    w.push(0x885F_FD49); // ldaxr w9, [x10]
    a64_add_imm(&mut w, 9, 9, 1);
    w.push(0x880B_FD49); // stlxr w11, w9, [x10]
    a64_cbnz_to(&mut w, 11, cn_inc);
    a64_mov(&mut w, 0, 10);
    a64_mov_imm64(&mut w, 1, 1); // FUTEX_WAKE
    a64_mov_imm64(&mut w, 2, 0x7FFF_FFFF);
    a64_mov_imm64(&mut w, 3, 0);
    a64_mov_imm64(&mut w, 4, 0);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, 98); // SYS_futex
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeRawAlloc(n_bytes) -> I64 (zero-initialized OS mmap block, off-GC-heap)
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeRawAlloc as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 1, 21, 0);
    a64_mov_imm64(&mut w, 9, 256 * 1024 * 1024);
    a64_cmp(&mut w, 1, 9);
    let ra_ov = a64_bcond_placeholder(&mut w, 8); // b.hi (unsigned > 256 MiB)
    patch_bcond(&mut w, ra_ov, allocation_failed);
    a64_mov_imm64(&mut w, 9, 4095);
    a64_add(&mut w, 1, 1, 9);
    a64_mov_imm64(&mut w, 9, !4095u64);
    a64_and(&mut w, 1, 1, 9);
    let ra_nz = a64_cbnz_placeholder(&mut w, 1);
    a64_mov_imm64(&mut w, 1, 4096);
    patch_cbnz_here(&mut w, ra_nz, 1);
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 2, 3); // PROT_READ | PROT_WRITE
    a64_mov_imm64(&mut w, 3, 0x22); // MAP_PRIVATE | MAP_ANONYMOUS
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let ra_fail = a64_tbnz_sign(&mut w, 0);
    patch_tbnz(&mut w, ra_fail, allocation_failed);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeRawLoad(ptr, idx) -> I64
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeRawLoad as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_ldr(&mut w, 10, 21, 8);
    a64_lsl_imm(&mut w, 10, 10, 3);
    a64_add(&mut w, 9, 9, 10);
    a64_ldr(&mut w, 0, 9, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeRawStore(ptr, idx, val) -> Unit
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeRawStore as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_ldr(&mut w, 10, 21, 8);
    a64_ldr(&mut w, 11, 21, 16);
    a64_lsl_imm(&mut w, 10, 10, 3);
    a64_add(&mut w, 9, 9, 10);
    a64_str(&mut w, 11, 9, 0);
    a64_mov_imm64(&mut w, 0, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeJitCompile(fljx_buf: Buffer U8) -> I64
    // Loads a relocatable FLJX image emitted by the full optimizing Rust compiler (`flisp __compile-eval`),
    // patches AArch64 16B trampoline stubs from BSS_RT_TABLE, flips strict W^X RW -> RX + I-cache flush.
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeJitCompile as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_ldr(&mut w, 15, 9, 8); // x15 = buf_len
    a64_cmp_imm(&mut w, 15, 24);
    let jc_len_bad = a64_bcond_placeholder(&mut w, 3);
    a64_add_imm(&mut w, 24, 9, 16);
    w.push(0xB940_030A);
    a64_mov_imm64(&mut w, 11, u64::from(crate::eval_image::FLJX_MAGIC));
    a64_cmp(&mut w, 10, 11);
    let jc_magic_bad = a64_bcond_placeholder(&mut w, 1);
    w.push(0xB940_070A); // ldr w10, [x24, #4] (entry_off)
    w.push(0xB940_0B17); // ldr w23, [x24, #8] (code_len)
    w.push(0xB940_0F16); // ldr w22, [x24, #12] (rodata_len)
    w.push(0xB940_131C); // ldr w28, [x24, #16] (stub_count)
    // Verify entry_off < code_len
    a64_cmp(&mut w, 10, 23);
    let jc_entry_bad = a64_bcond_placeholder(&mut w, 2); // b.hs
    // Verify global_count <= 1_048_576
    w.push(0xB940_170A); // ldr w10, [x24, #20] (global_count)
    a64_mov_imm64(&mut w, 11, 1_048_576);
    a64_cmp(&mut w, 10, 11);
    let jc_gcnt_bad = a64_bcond_placeholder(&mut w, 8); // b.hi
    // Verify 24 + code_len + rodata_len + stub_count * 4 <= buf_len (x15)
    a64_lsl_imm(&mut w, 10, 28, 2);
    a64_add(&mut w, 10, 10, 23);
    a64_add(&mut w, 10, 10, 22);
    a64_add_imm(&mut w, 10, 10, 24);
    a64_cmp(&mut w, 10, 15);
    let jc_total_bad = a64_bcond_placeholder(&mut w, 8); // b.hi
    a64_lsl_imm(&mut w, 25, 28, 4);
    a64_add(&mut w, 25, 25, 23);
    a64_add(&mut w, 25, 25, 22);
    a64_mov_imm64(&mut w, 10, 32 + 4095);
    a64_add(&mut w, 25, 25, 10);
    a64_mov_imm64(&mut w, 10, !4095u64);
    a64_and(&mut w, 25, 25, 10);
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov(&mut w, 1, 25);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let jc_mf = a64_tbnz_sign(&mut w, 0);
    a64_mov(&mut w, 26, 0);
    a64_abs_load(&mut w, 9, BSS_ISO_JIT_LIST);
    a64_str(&mut w, 9, 26, 0);
    a64_str(&mut w, 25, 26, 8);
    a64_mov_imm64(&mut w, 9, 0);
    a64_str(&mut w, 9, 26, 16); // [page+16] = globals_node (0)
    a64_str(&mut w, 9, 26, 24);
    // Allocate dedicated per-image RW GC-traced globals_node if global_count > 0
    w.push(0xB940_170A); // ldr w10, [x24, #20] (global_count)
    let jc_no_globals = a64_cbz_placeholder(&mut w, 10);
    a64_lsl_imm(&mut w, 1, 10, 3);
    a64_mov_imm64(&mut w, 11, 24 + 4095);
    a64_add(&mut w, 1, 1, 11);
    a64_mov_imm64(&mut w, 11, !4095u64);
    a64_and(&mut w, 1, 1, 11);
    a64_mov(&mut w, 27, 1); // save globals os_size in x27
    a64_mov_imm64(&mut w, 0, 0);
    a64_mov_imm64(&mut w, 2, 3);
    a64_mov_imm64(&mut w, 3, 0x22);
    a64_mov_imm64(&mut w, 4, u64::MAX);
    a64_mov_imm64(&mut w, 5, 0);
    a64_syscall(&mut w, SYS_MMAP);
    let jc_gmf = a64_tbnz_sign(&mut w, 0);
    a64_str(&mut w, 27, 0, 8); // [node+8] = os_size
    w.push(0xB940_170A); // ldr w10, [x24, #20] (global_count)
    a64_str(&mut w, 10, 0, 16); // [node+16] = count
    a64_str(&mut w, 0, 26, 16); // [page+16] = globals_node
    patch_cbz_here(&mut w, jc_no_globals, 10);
    a64_add_imm(&mut w, 27, 26, 32);
    a64_add_imm(&mut w, 11, 24, 24);
    a64_mov_imm64(&mut w, 9, 0);
    let jc_cp1 = w.len();
    a64_cmp(&mut w, 9, 23);
    let jc_cp1_d = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 10, 11, 9);
    a64_strb_reg(&mut w, 10, 27, 9);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, jc_cp1);
    patch_bcond_here(&mut w, jc_cp1_d);
    a64_add(&mut w, 11, 11, 23);
    a64_lsl_imm(&mut w, 12, 28, 4);
    a64_add(&mut w, 12, 12, 23);
    a64_add(&mut w, 12, 27, 12);
    a64_mov_imm64(&mut w, 9, 0);
    let jc_cp2 = w.len();
    a64_cmp(&mut w, 9, 22);
    let jc_cp2_d = a64_bcond_placeholder(&mut w, 2);
    a64_ldrb_reg(&mut w, 10, 11, 9);
    a64_strb_reg(&mut w, 10, 12, 9);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, jc_cp2);
    patch_bcond_here(&mut w, jc_cp2_d);
    a64_add(&mut w, 11, 11, 22);
    a64_add(&mut w, 12, 27, 23);
    a64_mov_imm64(&mut w, 13, BSS_RT_TABLE);
    a64_mov_imm64(&mut w, 9, 0);
    let jc_st_lp = w.len();
    a64_cmp(&mut w, 9, 28);
    let jc_st_d = a64_bcond_placeholder(&mut w, 2);
    a64_lsl_imm(&mut w, 10, 9, 2);
    a64_add(&mut w, 10, 11, 10);
    w.push(0xB940_014A); // ldr w10, [x10] (hid)
    a64_cmp_imm(&mut w, 10, 1);
    let jc_hid_zero = a64_bcond_placeholder(&mut w, 3); // b.lo (hid == 0 invalid!)
    a64_cmp_imm(&mut w, 10, 35);
    let jc_hid_bad = a64_bcond_placeholder(&mut w, 8); // b.hi (hid > 35 invalid!)
    a64_lsl_imm(&mut w, 10, 10, 3);
    a64_add(&mut w, 10, 13, 10);
    a64_ldr(&mut w, 10, 10, 0);
    a64_mov_imm64(&mut w, 14, 0xD61F_0200_5800_0050u64);
    a64_str(&mut w, 14, 12, 0);
    a64_str(&mut w, 10, 12, 8);
    a64_add_imm(&mut w, 12, 12, 16);
    a64_add_imm(&mut w, 9, 9, 1);
    a64_b_to(&mut w, jc_st_lp);
    patch_bcond_here(&mut w, jc_st_d);
    a64_mov(&mut w, 0, 26);
    a64_mov(&mut w, 1, 25);
    a64_mov_imm64(&mut w, 2, 5);
    a64_syscall(&mut w, 226);
    let jc_ok = a64_cbz_placeholder(&mut w, 0);
    patch_bcond_here(&mut w, jc_hid_zero);
    patch_bcond_here(&mut w, jc_hid_bad);
    a64_ldr(&mut w, 0, 26, 16);
    let jc_err_nog = a64_cbz_placeholder(&mut w, 0);
    a64_ldr(&mut w, 1, 0, 8);
    a64_syscall(&mut w, SYS_MUNMAP);
    patch_cbz_here(&mut w, jc_err_nog, 0);
    patch_tbnz_here(&mut w, jc_gmf);
    a64_mov(&mut w, 0, 26);
    a64_mov(&mut w, 1, 25);
    a64_syscall(&mut w, SYS_MUNMAP);
    patch_bcond_here(&mut w, jc_len_bad);
    patch_bcond_here(&mut w, jc_magic_bad);
    patch_bcond_here(&mut w, jc_entry_bad);
    patch_bcond_here(&mut w, jc_gcnt_bad);
    patch_bcond_here(&mut w, jc_total_bad);
    patch_tbnz_here(&mut w, jc_mf);
    raise_net_err(&mut w);
    patch_cbz_here(&mut w, jc_ok, 0);
    a64_mov(&mut w, 9, 26);
    a64_add(&mut w, 10, 26, 25);
    let jc_dc_lp = w.len();
    a64_cmp(&mut w, 9, 10);
    let jc_dc_d = a64_bcond_placeholder(&mut w, 2);
    w.push(0xD50B_7B29);
    a64_add_imm(&mut w, 9, 9, 16);
    a64_b_to(&mut w, jc_dc_lp);
    patch_bcond_here(&mut w, jc_dc_d);
    w.push(0xD503_3B9F);
    a64_mov(&mut w, 9, 26);
    let jc_ic_lp = w.len();
    a64_cmp(&mut w, 9, 10);
    let jc_ic_d = a64_bcond_placeholder(&mut w, 2);
    w.push(0xD50B_7529);
    a64_add_imm(&mut w, 9, 9, 16);
    a64_b_to(&mut w, jc_ic_lp);
    patch_bcond_here(&mut w, jc_ic_d);
    w.push(0xD503_3B9F);
    w.push(0xD503_3FDF);
    a64_abs_store(&mut w, BSS_ISO_JIT_LIST, 26, 9);
    // Link globals_node onto per-isolate BSS_FLJX_GLOBALS_LIST if present
    a64_ldr(&mut w, 10, 26, 16);
    let jc_skip_glink = a64_cbz_placeholder(&mut w, 10);
    a64_abs_load(&mut w, 11, BSS_FLJX_GLOBALS_LIST);
    a64_str(&mut w, 11, 10, 0);
    a64_abs_store(&mut w, BSS_FLJX_GLOBALS_LIST, 10, 11);
    patch_cbz_here(&mut w, jc_skip_glink, 10);
    w.push(0xB940_0700);
    a64_add(&mut w, 0, 27, 0);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    // NativeJitCall(fn_ptr: I64, arg0, arg1) -> Any
    a64_cmp_imm(&mut w, 19, Intrinsic::NativeJitCall as u32);
    let skip = a64_bcond_placeholder(&mut w, 1);
    a64_ldr(&mut w, 9, 21, 0);
    a64_ldr(&mut w, 0, 21, 8);
    a64_ldr(&mut w, 1, 21, 16);
    w.push(0xD63F_0120);
    done_jumps.push(a64_b_placeholder(&mut w));
    patch_bcond_here(&mut w, skip);

    w.push(0xD420_0000); // brk #0 on unsupported intrinsic

    let done_word = w.len();
    for j in done_jumps {
        patch_b(&mut w, j, done_word);
    }
    a64_ldp_post(&mut w, 27, 28);
    a64_ldp_post(&mut w, 25, 26);
    a64_ldp_post(&mut w, 23, 24);
    a64_ldp_post(&mut w, 21, 22);
    a64_ldp_post(&mut w, 19, 20);
    a64_ldp_post(&mut w, 29, 30);
    a64_ret(&mut w);

    let rt_unsupported = vaddr(&w);
    w.push(0xD420_0000);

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

    let rt_init_table_word = w.len();
    patch_b(&mut w, init_rt_table_word, rt_init_table_word);
    a64_mov_imm64(&mut w, 10, BSS_RT_TABLE);
    for id in 1u8..=34 {
        if let Some(h) = RuntimeHelper::from_id(id) {
            a64_mov_imm64(&mut w, 9, h.address(&syms) as u64);
            a64_str(&mut w, 9, 10, u32::from(id) * 8);
        }
    }
    a64_mov_imm64(&mut w, 9, rt_clone_bigint as u64);
    a64_str(&mut w, 9, 10, crate::eval_image::FLJX_HELPER_CLONE_BIGINT * 8);
    a64_ret(&mut w);

    let mut bytes = Vec::with_capacity(w.len() * 4);
    for word in w {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    (
        bytes,
        Aarch64LinuxRuntime {
            syms,
            unsupported_helper: rt_unsupported,
            init_call_word,
            main_call_word,
            rodata_mov_word,
        },
    )
}

fn emit_a64_boxed_error(w: &mut Vec<u32>, base: u64, msg: &str) -> u64 {
    while (w.len() * 4) % 16 != 0 {
        w.push(0xD503_201F);
    }
    let addr = base + (w.len() * 4) as u64;
    let mut raw = Vec::new();
    raw.extend_from_slice(&ANY_BOX_HEADER.to_le_bytes());
    raw.extend_from_slice(&flisp_ir::native_type_tag(&Type::String).to_le_bytes());
    raw.extend_from_slice(&(addr + 32).to_le_bytes());
    raw.extend_from_slice(&[0u8; 8]);
    append_string_object(&mut raw, msg);
    raw.resize(raw.len().next_multiple_of(4), 0);
    for chunk in raw.chunks_exact(4) {
        w.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    addr
}

/// Set `diff` to 0 when the boxed tag matches `expected` (including callable effect bound).
fn emit_a64_tag_diff(w: &mut Vec<u32>, diff: u8, expected: u8, scratch: u8) {
    a64_eor(w, diff, diff, expected);
    // tbz expected, #NATIVE_FN_TAG_BIT, ordinary
    let bit = flisp_ir::NATIVE_FN_TAG_BIT as u32;
    let tbz = 0x3600_0000 | ((bit >> 5) << 31) | ((bit & 31) << 19) | u32::from(expected);
    let ord = w.len();
    w.push(tbz);
    // Clear low 16-bit effect bits in diff that are allowed by expected
    a64_mov_imm64(w, scratch, 0xFFFF);
    a64_and(w, scratch, expected, scratch);
    // bic diff, diff, scratch -> 0x8A20_0000
    w.push(0x8A20_0000 | (u32::from(scratch) << 16) | (u32::from(diff) << 5) | u32::from(diff));
    patch_tbnz_here(w, ord);
}

// ---- Minimal AArch64 instruction encoders ----

fn a64_mov(w: &mut Vec<u32>, dst: u8, src: u8) {
    if dst != src {
        w.push(0xAA00_03E0 | (u32::from(src) << 16) | u32::from(dst));
    }
}
fn a64_mov_from_sp(w: &mut Vec<u32>, dst: u8) {
    w.push(0x9100_03E0 | u32::from(dst));
}
fn a64_mov_to_sp(w: &mut Vec<u32>, src: u8) {
    w.push(0x9100_001F | (u32::from(src) << 5));
}
fn a64_mov_imm64(w: &mut Vec<u32>, dst: u8, imm: u64) {
    let lo = (imm & 0xFFFF) as u32;
    w.push(0xD280_0000 | (lo << 5) | u32::from(dst));
    for shift in [16u32, 32, 48] {
        let chunk = ((imm >> shift) & 0xFFFF) as u32;
        if chunk != 0 {
            w.push(0xF280_0000 | ((shift / 16) << 21) | (chunk << 5) | u32::from(dst));
        }
    }
}
fn a64_add(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x8B00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn a64_sub(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0xCB00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn a64_and(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x8A00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn a64_eor(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0xCA00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn a64_mul(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x9B00_7C00 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn a64_udiv(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x9AC0_0800 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn a64_msub(w: &mut Vec<u32>, d: u8, n: u8, m: u8, a: u8) {
    w.push(0x9B00_8000 | (u32::from(m) << 16) | (u32::from(a) << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn a64_add_imm(w: &mut Vec<u32>, d: u8, n: u8, imm12: u32) {
    w.push(0x9100_0000 | ((imm12 & 0xFFF) << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn a64_sub_imm(w: &mut Vec<u32>, d: u8, n: u8, imm12: u32) {
    w.push(0xD100_0000 | ((imm12 & 0xFFF) << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn a64_sub_sp(w: &mut Vec<u32>, bytes: u32) {
    a64_sub_imm(w, 31, 31, bytes);
}
fn a64_add_sp(w: &mut Vec<u32>, bytes: u32) {
    a64_add_imm(w, 31, 31, bytes);
}
fn a64_lsl_imm(w: &mut Vec<u32>, d: u8, n: u8, shift: u32) {
    let immr = (64 - shift) & 63;
    let imms = 63 - shift;
    w.push(0xD340_0000 | (immr << 16) | (imms << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn a64_lsr_imm(w: &mut Vec<u32>, d: u8, n: u8, shift: u32) {
    w.push(0xD340_FC00 | (shift << 16) | (u32::from(n) << 5) | u32::from(d));
}
fn a64_cmp(w: &mut Vec<u32>, a: u8, b: u8) {
    w.push(0xEB00_001F | (u32::from(b) << 16) | (u32::from(a) << 5));
}
fn a64_cmp_imm(w: &mut Vec<u32>, a: u8, imm12: u32) {
    w.push(0xF100_001F | ((imm12 & 0xFFF) << 10) | (u32::from(a) << 5));
}
fn a64_ldr(w: &mut Vec<u32>, d: u8, base: u8, byte_off: u32) {
    w.push(0xF940_0000 | ((byte_off / 8) << 10) | (u32::from(base) << 5) | u32::from(d));
}
fn a64_str(w: &mut Vec<u32>, src: u8, base: u8, byte_off: u32) {
    w.push(0xF900_0000 | ((byte_off / 8) << 10) | (u32::from(base) << 5) | u32::from(src));
}
fn a64_stp_pre(w: &mut Vec<u32>, a: u8, b: u8) {
    w.push(0xA9BF_03E0 | (u32::from(b) << 10) | u32::from(a));
}
fn a64_ldp_post(w: &mut Vec<u32>, a: u8, b: u8) {
    w.push(0xA8C1_03E0 | (u32::from(b) << 10) | u32::from(a));
}
fn a64_ldr32(w: &mut Vec<u32>, dst: u8, base: u8, off: u32) {
    debug_assert_eq!(off % 4, 0);
    w.push(0xB940_0000 | ((off / 4) << 10) | (u32::from(base) << 5) | u32::from(dst));
}
fn a64_worker_globals_lea(w: &mut Vec<u32>, dst: u8) {
    w.push(0xD53B_D040 | u32::from(dst)); // mrs x{dst}, tpidr_el0
    let hi = ((BSS_GLOBALS - BSS_VADDR) >> 12) as u32;
    w.push(0x9140_0000 | (hi << 10) | (u32::from(dst) << 5) | u32::from(dst));
}
fn is_global_bss_a64(addr: u64) -> bool {
    matches!(
        addr,
        BSS_ARGC | BSS_ARGV | BSS_ENVP | BSS_RODATA_STRS | BSS_CHAN_LOCK | BSS_CHAN_EPOCH | BSS_GLOBALS | BSS_RT_TABLE
    )
}

fn a64_abs_lea(w: &mut Vec<u32>, dst: u8, addr: u64) {
    if !is_global_bss_a64(addr)
        && addr >= BSS_VADDR
        && addr < BSS_VADDR + ISOLATE_STATE_BYTES
    {
        w.push(0xD53B_D040 | u32::from(dst)); // mrs x{dst}, tpidr_el0
        let off = (addr - BSS_VADDR) as u32;
        let hi = (off >> 12) & 0xFFF;
        let lo = off & 0xFFF;
        if hi != 0 {
            w.push(0x9140_0000 | (hi << 10) | (u32::from(dst) << 5) | u32::from(dst));
        }
        if lo != 0 {
            a64_add_imm(w, dst, dst, lo);
        }
        return;
    }
    a64_mov_imm64(w, dst, addr);
}

fn a64_abs_load(w: &mut Vec<u32>, dst: u8, addr: u64) {
    if !is_global_bss_a64(addr)
        && addr >= BSS_VADDR
        && addr < BSS_VADDR + ISOLATE_STATE_BYTES
    {
        let off = (addr - BSS_VADDR) as u32;
        if off < 32768 && off % 8 == 0 {
            w.push(0xD53B_D040 | u32::from(dst)); // mrs x{dst}, tpidr_el0
            a64_ldr(w, dst, dst, off);
        } else {
            a64_abs_lea(w, dst, addr);
            a64_ldr(w, dst, dst, 0);
        }
        return;
    }
    a64_mov_imm64(w, dst, addr);
    a64_ldr(w, dst, dst, 0);
}

fn a64_abs_store(w: &mut Vec<u32>, addr: u64, src: u8, scratch: u8) {
    if !is_global_bss_a64(addr)
        && addr >= BSS_VADDR
        && addr < BSS_VADDR + ISOLATE_STATE_BYTES
    {
        let off = (addr - BSS_VADDR) as u32;
        if off < 32768 && off % 8 == 0 {
            w.push(0xD53B_D040 | u32::from(scratch)); // mrs x{scratch}, tpidr_el0
            a64_str(w, src, scratch, off);
        } else {
            a64_abs_lea(w, scratch, addr);
            a64_str(w, src, scratch, 0);
        }
        return;
    }
    a64_mov_imm64(w, scratch, addr);
    a64_str(w, src, scratch, 0);
}
fn a64_syscall(w: &mut Vec<u32>, nr: u64) {
    a64_mov_imm64(w, 8, nr);
    w.push(0xD400_0001); // svc #0
}
fn a64_blr(w: &mut Vec<u32>, reg: u8) {
    w.push(0xD63F_0000 | (u32::from(reg) << 5));
}
fn a64_br(w: &mut Vec<u32>, reg: u8) {
    w.push(0xD61F_0000 | (u32::from(reg) << 5));
}
fn a64_ret(w: &mut Vec<u32>) {
    w.push(0xD65F_03C0);
}
fn a64_b_to(w: &mut Vec<u32>, target_word: usize) {
    let delta = target_word as i64 - w.len() as i64;
    w.push(0x1400_0000 | ((delta as u32) & 0x03FF_FFFF));
}
fn a64_bl_to(w: &mut Vec<u32>, target_word: usize) {
    let delta = target_word as i64 - w.len() as i64;
    w.push(0x9400_0000 | ((delta as u32) & 0x03FF_FFFF));
}
fn a64_b_placeholder(w: &mut Vec<u32>) -> usize {
    let pos = w.len();
    w.push(0x1400_0000);
    pos
}
fn patch_b(w: &mut [u32], pos: usize, target: usize) {
    let delta = target as i64 - pos as i64;
    w[pos] = (w[pos] & 0xFC00_0000) | ((delta as u32) & 0x03FF_FFFF);
}
fn patch_b_here(w: &mut [u32], pos: usize) {
    let target = w.len();
    patch_b(w, pos, target);
}
fn a64_orr(w: &mut Vec<u32>, rd: u8, rn: u8, rm: u8) {
    w.push(0xAA00_0000 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rd));
}
fn a64_ldrb_reg(w: &mut Vec<u32>, rt: u8, rn: u8, rm: u8) {
    w.push(0x3860_6800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
}
fn a64_strb_reg(w: &mut Vec<u32>, rt: u8, rn: u8, rm: u8) {
    w.push(0x3820_6800 | (u32::from(rm) << 16) | (u32::from(rn) << 5) | u32::from(rt));
}
fn a64_bcond_placeholder(w: &mut Vec<u32>, cond: u8) -> usize {
    let pos = w.len();
    w.push(0x5400_0000 | u32::from(cond));
    pos
}
fn patch_bcond(w: &mut [u32], pos: usize, target: usize) {
    let delta = target as i64 - pos as i64;
    w[pos] = (w[pos] & 0xFF00_001F) | (((delta as u32) & 0x7FFFF) << 5);
}
fn patch_bcond_here(w: &mut [u32], pos: usize) {
    let target = w.len();
    patch_bcond(w, pos, target);
}
fn a64_cbz_placeholder(w: &mut Vec<u32>, reg: u8) -> usize {
    let pos = w.len();
    w.push(0xB400_0000 | u32::from(reg));
    pos
}
fn a64_cbnz_placeholder(w: &mut Vec<u32>, reg: u8) -> usize {
    let pos = w.len();
    w.push(0xB500_0000 | u32::from(reg));
    pos
}
fn a64_cbnz_to(w: &mut Vec<u32>, reg: u8, target: usize) {
    let delta = target as i64 - w.len() as i64;
    w.push(0xB500_0000 | (((delta as u32) & 0x7FFFF) << 5) | u32::from(reg));
}
fn patch_cbz(w: &mut [u32], pos: usize, reg: u8, target: usize) {
    let delta = target as i64 - pos as i64;
    w[pos] = 0xB400_0000 | (((delta as u32) & 0x7FFFF) << 5) | u32::from(reg);
}
fn patch_cbz_here(w: &mut [u32], pos: usize, reg: u8) {
    let target = w.len();
    patch_cbz(w, pos, reg, target);
}
fn patch_cbnz(w: &mut [u32], pos: usize, reg: u8, target: usize) {
    let delta = target as i64 - pos as i64;
    w[pos] = 0xB500_0000 | (((delta as u32) & 0x7FFFF) << 5) | u32::from(reg);
}
fn patch_cbnz_here(w: &mut [u32], pos: usize, reg: u8) {
    let target = w.len();
    patch_cbnz(w, pos, reg, target);
}
fn a64_tbnz_sign(w: &mut Vec<u32>, reg: u8) -> usize {
    let pos = w.len();
    // tbnz xreg, #63, rel14 -> 0xB7F8_0000 | reg
    w.push(0xB7F8_0000 | u32::from(reg));
    pos
}
fn a64_tbz_sign(w: &mut Vec<u32>, reg: u8) -> usize {
    let pos = w.len();
    // tbz xreg, #63, rel14 -> 0xB6F8_0000 | reg
    w.push(0xB6F8_0000 | u32::from(reg));
    pos
}
fn patch_tbnz(w: &mut [u32], pos: usize, target: usize) {
    let delta = target as i64 - pos as i64;
    w[pos] = (w[pos] & 0xFFF8_001F) | (((delta as u32) & 0x3FFF) << 5);
}
fn patch_tbnz_here(w: &mut [u32], pos: usize) {
    let target = w.len();
    patch_tbnz(w, pos, target);
}
fn a64_adr(w: &mut Vec<u32>, rd: u8, byte_delta: i64) {
    let imm = byte_delta as u32;
    let immlo = imm & 3;
    let immhi = (imm >> 2) & 0x7FFFF;
    w.push(0x1000_0000 | (immlo << 29) | (immhi << 5) | u32::from(rd));
}
fn patch_adr(w: &mut [u32], pos: usize, rd: u8, target_word: usize) {
    let byte_delta = (target_word as i64 - pos as i64) * 4;
    let imm = byte_delta as u32;
    w[pos] = 0x1000_0000 | ((imm & 3) << 29) | (((imm >> 2) & 0x7FFFF) << 5) | u32::from(rd);
}

/// Parses `"a.b.c.d:port"` or `"localhost:port"` into a 16-byte `sockaddr_in`.
/// Calling convention: `x0 = str_ptr`, `x1 = str_len`, `x2 = out_sockaddr_in`.
/// Returns `x0 = 1` on success, `0` on parse error.
fn emit_parse_ipv4_port_arm64(w: &mut Vec<u32>) -> usize {
    let start = w.len();
    a64_mov_imm64(w, 9, 0);
    a64_str(w, 9, 2, 0);
    a64_str(w, 9, 2, 8);
    a64_mov_imm64(w, 9, 2); // AF_INET
    w.push(0x7900_0049); // strh w9, [x2]
    let mut fails = Vec::new();
    a64_cmp_imm(w, 1, 10);
    let not_lh1 = a64_bcond_placeholder(w, 3); // lo
    a64_ldr(w, 9, 0, 0);
    a64_mov_imm64(w, 10, 0x736f_686c_6163_6f6c);
    a64_cmp(w, 9, 10);
    let not_lh2 = a64_bcond_placeholder(w, 1);
    w.push(0x7940_1009); // ldrh w9, [x0, #8]
    a64_mov_imm64(w, 10, 0x3a74);
    a64_cmp(w, 9, 10);
    let not_lh3 = a64_bcond_placeholder(w, 1);
    a64_mov_imm64(w, 9, 0x0100_007f);
    w.push(0xB900_0449); // str w9, [x2, #4]
    a64_mov_imm64(w, 11, 10);
    let jmp_port = a64_b_placeholder(w);

    patch_bcond_here(w, not_lh1);
    patch_bcond_here(w, not_lh2);
    patch_bcond_here(w, not_lh3);
    a64_mov_imm64(w, 11, 0);
    a64_mov_imm64(w, 12, 0);
    a64_mov_imm64(w, 16, 10);
    let oct_loop = w.len();
    a64_mov_imm64(w, 13, 0);
    a64_mov_imm64(w, 14, 0);
    let dig_loop = w.len();
    a64_cmp(w, 11, 1);
    let dig_e1 = a64_bcond_placeholder(w, 2);
    a64_add(w, 15, 0, 11);
    w.push(0x3940_01E9); // ldrb w9, [x15]
    a64_sub_imm(w, 9, 9, 48);
    a64_cmp_imm(w, 9, 9);
    let dig_e2 = a64_bcond_placeholder(w, 8);
    a64_mul(w, 13, 13, 16);
    a64_add(w, 13, 13, 9);
    a64_add_imm(w, 14, 14, 1);
    a64_add_imm(w, 11, 11, 1);
    a64_b_to(w, dig_loop);
    patch_bcond_here(w, dig_e1);
    patch_bcond_here(w, dig_e2);
    fails.push(a64_cbz_placeholder(w, 14));
    a64_cmp_imm(w, 13, 255);
    fails.push(a64_bcond_placeholder(w, 8));
    a64_add(w, 15, 2, 12);
    w.push(0x3900_11ED); // strb w13, [x15, #4]
    a64_cmp(w, 11, 1);
    fails.push(a64_bcond_placeholder(w, 2));
    a64_add(w, 15, 0, 11);
    w.push(0x3940_01E9); // ldrb w9, [x15]
    a64_cmp_imm(w, 12, 3);
    let exp_col = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 9, 46);
    fails.push(a64_bcond_placeholder(w, 1));
    a64_add_imm(w, 11, 11, 1);
    a64_add_imm(w, 12, 12, 1);
    a64_b_to(w, oct_loop);
    patch_bcond_here(w, exp_col);
    a64_cmp_imm(w, 9, 58);
    fails.push(a64_bcond_placeholder(w, 1));
    a64_add_imm(w, 11, 11, 1);

    let port_target = w.len();
    patch_b(w, jmp_port, port_target);
    a64_mov_imm64(w, 13, 0);
    a64_mov_imm64(w, 14, 0);
    a64_mov_imm64(w, 16, 10);
    let port_loop = w.len();
    a64_cmp(w, 11, 1);
    let port_end = a64_bcond_placeholder(w, 2);
    a64_add(w, 15, 0, 11);
    w.push(0x3940_01E9); // ldrb w9, [x15]
    a64_sub_imm(w, 9, 9, 48);
    a64_cmp_imm(w, 9, 9);
    fails.push(a64_bcond_placeholder(w, 8));
    a64_mul(w, 13, 13, 16);
    a64_add(w, 13, 13, 9);
    a64_add_imm(w, 14, 14, 1);
    a64_add_imm(w, 11, 11, 1);
    a64_b_to(w, port_loop);
    patch_bcond_here(w, port_end);
    fails.push(a64_cbz_placeholder(w, 14));
    a64_mov_imm64(w, 9, 65535);
    a64_cmp(w, 13, 9);
    fails.push(a64_bcond_placeholder(w, 8));
    a64_lsr_imm(w, 9, 13, 8);
    w.push(0x3900_0849); // strb w9, [x2, #2]
    w.push(0x3900_0C4D); // strb w13, [x2, #3]
    a64_mov_imm64(w, 0, 1);
    a64_ret(w);

    let fail_w = w.len();
    for f in fails {
        let insn = w[f];
        let delta = ((fail_w as i32 - f as i32) & 0x7FFFF) as u32;
        w[f] = insn | (delta << 5);
    }
    a64_mov_imm64(w, 0, 0);
    a64_ret(w);
    start
}

/// Pure zero-libc recursive file/directory delete helper on Linux AArch64:
/// `rm_dir_at(x0 = dirfd, x1 = rel_path_cstr) -> x0 (0 on ok, negative errno on error)`.
fn emit_linux_rm_dir_at_arm64(w: &mut Vec<u32>) -> usize {
    const SYS_GETDENTS64: u64 = 61;
    let start = w.len();
    a64_stp_pre(w, 29, 30);
    a64_mov_from_sp(w, 29);
    a64_stp_pre(w, 19, 20);
    a64_mov(w, 19, 0); // x19 = dirfd
    a64_mov(w, 20, 1); // x20 = rel_path_cstr
    // Fast path: SYS_UNLINKAT(dirfd, path, 0)
    a64_mov_imm64(w, 2, 0);
    a64_syscall(w, SYS_UNLINKAT);
    let ok_fast = a64_tbz_sign(w, 0);
    // Check if -EISDIR (-21)
    a64_mov_imm64(w, 9, (-21i64) as u64);
    a64_cmp(w, 0, 9);
    let not_dir = a64_bcond_placeholder(w, 1); // b.ne
    // Directory path: save x21..x24, reserve 2048B stack buffer for getdents64
    a64_stp_pre(w, 21, 22);
    a64_stp_pre(w, 23, 24);
    a64_sub_sp(w, 2048);
    // SYS_OPENAT(dirfd, path, O_RDONLY | O_DIRECTORY=0x4000, 0)
    a64_mov(w, 0, 19);
    a64_mov(w, 1, 20);
    a64_mov_imm64(w, 2, 0x4000);
    a64_mov_imm64(w, 3, 0);
    a64_syscall(w, SYS_OPENAT);
    let open_err = a64_tbnz_sign(w, 0);
    a64_mov(w, 21, 0); // x21 = child_dirfd
    // Iterate directory entries via SYS_GETDENTS64
    let gd_loop = w.len();
    a64_mov(w, 0, 21);
    a64_mov_from_sp(w, 1);
    a64_mov_imm64(w, 2, 2048);
    a64_syscall(w, SYS_GETDENTS64);
    let gd_err = a64_tbnz_sign(w, 0);
    let gd_eof = a64_cbz_placeholder(w, 0);
    a64_mov_from_sp(w, 23); // x23 = cur dirent64
    a64_add(w, 24, 23, 0); // x24 = buf end
    let ent_loop = w.len();
    a64_cmp(w, 23, 24);
    let ent_done = a64_bcond_placeholder(w, 2); // b.hs
    a64_add_imm(w, 1, 23, 19); // x1 = d_name
    // Skip "." and ".."
    w.push(0x3940_0029); // ldrb w9, [x1, #0]
    a64_cmp_imm(w, 9, u32::from(b'.'));
    let do_rec1 = a64_bcond_placeholder(w, 1); // b.ne
    w.push(0x3940_0429); // ldrb w9, [x1, #1]
    let skip1 = a64_cbz_placeholder(w, 9);
    a64_cmp_imm(w, 9, u32::from(b'.'));
    let do_rec2 = a64_bcond_placeholder(w, 1); // b.ne
    w.push(0x3940_0829); // ldrb w9, [x1, #2]
    let skip2 = a64_cbz_placeholder(w, 9);
    patch_bcond_here(w, do_rec1);
    patch_bcond_here(w, do_rec2);
    // Recurse on child entry: rm_dir_at(child_dirfd, d_name)
    a64_mov(w, 0, 21);
    a64_bl_to(w, start);
    let rec_err = a64_tbnz_sign(w, 0);
    patch_cbz_here(w, skip1, 9);
    patch_cbz_here(w, skip2, 9);
    w.push(0x7940_22EA); // ldrh w10, [x23, #16] (d_reclen)
    a64_add(w, 23, 23, 10);
    a64_b_to(w, ent_loop);
    patch_bcond_here(w, ent_done);
    a64_b_to(w, gd_loop);
    // Error while child_dirfd open: close and propagate negative errno
    patch_tbnz_here(w, gd_err);
    patch_tbnz_here(w, rec_err);
    a64_mov(w, 22, 0);
    a64_mov(w, 0, 21);
    a64_syscall(w, SYS_CLOSE);
    a64_mov(w, 0, 22);
    let dir_err_exit = a64_b_placeholder(w);
    // EOF: close child_dirfd and unlink directory itself with AT_REMOVEDIR (0x200)
    patch_cbz_here(w, gd_eof, 0);
    a64_mov(w, 0, 21);
    a64_syscall(w, SYS_CLOSE);
    a64_mov(w, 0, 19);
    a64_mov(w, 1, 20);
    a64_mov_imm64(w, 2, 0x200);
    a64_syscall(w, SYS_UNLINKAT);
    patch_tbnz_here(w, open_err);
    patch_b_here(w, dir_err_exit);
    a64_add_sp(w, 2048);
    a64_ldp_post(w, 23, 24);
    a64_ldp_post(w, 21, 22);
    patch_tbnz_here(w, ok_fast);
    patch_bcond_here(w, not_dir);
    a64_ldp_post(w, 19, 20);
    a64_ldp_post(w, 29, 30);
    a64_ret(w);
    start
}

/// Pure zero-libc Linux AArch64 address resolver (`x0=str_ptr`, `x1=str_len`, `x2=out_sockaddr` -> `x0=1/0`).
fn emit_linux_resolve_addr_arm64(w: &mut Vec<u32>, base_vaddr: u64, parse_ipv4_port_word: usize) -> usize {
    let hosts_path_vaddr = base_vaddr + (w.len() * 4) as u64;
    for chunk in b"/etc/hosts\0\0".chunks_exact(4) {
        w.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    let resolv_path_vaddr = base_vaddr + (w.len() * 4) as u64;
    for chunk in b"/etc/resolv.conf\0\0\0\0".chunks_exact(4) {
        w.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    let nameserver_kw_vaddr = base_vaddr + (w.len() * 4) as u64;
    for chunk in b"nameserver\0\0".chunks_exact(4) {
        w.push(u32::from_le_bytes(chunk.try_into().unwrap()));
    }
    // Helper: parse IPv4 token at (x0=ptr, x1=end) into [x2+0..4]; returns x0=new_ptr or 0.
    let parse_tok_word = w.len();
    a64_mov_imm64(w, 9, 0); // octet 0..3
    a64_mov(w, 10, 0); // cur
    let mut tok_fails = Vec::new();
    let tok_oct = w.len();
    a64_mov_imm64(w, 11, 0); // val
    a64_mov_imm64(w, 12, 0); // digits
    let tok_dig = w.len();
    a64_cmp(w, 10, 1);
    let td1 = a64_bcond_placeholder(w, 2); // b.hs
    w.push(0x3940_014D); // ldrb w13, [x10]
    a64_sub_imm(w, 14, 13, 48);
    a64_cmp_imm(w, 14, 9);
    let td2 = a64_bcond_placeholder(w, 8); // b.hi
    a64_mov_imm64(w, 15, 10);
    w.push(0x9B0F_7D6B); // mul x11, x11, x15
    a64_add(w, 11, 11, 14);
    a64_add_imm(w, 12, 12, 1);
    a64_add_imm(w, 10, 10, 1);
    a64_b_to(w, tok_dig);
    patch_bcond_here(w, td1);
    patch_bcond_here(w, td2);
    tok_fails.push(a64_cbz_placeholder(w, 12));
    a64_cmp_imm(w, 11, 255);
    tok_fails.push(a64_bcond_placeholder(w, 8)); // b.hi
    a64_strb_reg(w, 11, 2, 9);
    a64_cmp_imm(w, 9, 3);
    let tok_last = a64_bcond_placeholder(w, 0); // b.eq
    a64_cmp(w, 10, 1);
    tok_fails.push(a64_bcond_placeholder(w, 2)); // b.hs
    w.push(0x3940_014D); // ldrb w13, [x10]
    a64_cmp_imm(w, 13, u32::from(b'.'));
    tok_fails.push(a64_bcond_placeholder(w, 1)); // b.ne
    a64_add_imm(w, 10, 10, 1);
    a64_add_imm(w, 9, 9, 1);
    a64_b_to(w, tok_oct);
    patch_bcond_here(w, tok_last);
    a64_cmp(w, 10, 1);
    let tok_ok1 = a64_bcond_placeholder(w, 2);
    w.push(0x3940_014D); // ldrb w13, [x10]
    a64_cmp_imm(w, 13, u32::from(b' '));
    let tok_ok2 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 13, u32::from(b'\t'));
    let tok_ok3 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 13, u32::from(b'\n'));
    let tok_ok4 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 13, u32::from(b'\r'));
    let tok_ok5 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 13, u32::from(b'#'));
    tok_fails.push(a64_bcond_placeholder(w, 1));
    for ok in [tok_ok1, tok_ok2, tok_ok3, tok_ok4, tok_ok5] {
        patch_bcond_here(w, ok);
    }
    a64_mov(w, 0, 10);
    a64_ret(w);
    let tok_fail_w = w.len();
    for f in tok_fails {
        let d = (tok_fail_w as i64 - f as i64) as u32;
        if (w[f] & 0x7F00_0000) == 0x3400_0000 {
            w[f] |= (d & 0x7FFFF) << 5;
        } else {
            w[f] |= (d & 0x7FFFF) << 5;
        }
    }
    a64_mov_imm64(w, 0, 0);
    a64_ret(w);

    let start = w.len();
    a64_stp_pre(w, 29, 30);
    a64_mov_from_sp(w, 29);
    a64_stp_pre(w, 19, 20);
    a64_stp_pre(w, 21, 22);
    a64_stp_pre(w, 23, 24);
    a64_stp_pre(w, 25, 26);
    a64_mov(w, 19, 0); // str_ptr
    a64_mov(w, 20, 1); // str_len
    a64_mov(w, 21, 2); // out_sockaddr
    a64_bl_to(w, parse_ipv4_port_word);
    let fast_ok = a64_cbnz_placeholder(w, 0);
    // Reserve 5120 bytes on stack via sub sp, sp, #4096; sub sp, sp, #1024
    // Layout: [sp+0..4096]=file_buf, [sp+4096..4608]=dns_pkt, [sp+4608..4624]=ns_sockaddr,
    //         [sp+4624..4632]=pollfd, [sp+4632..4648]=timespec{2,0}, [sp+4648..4652]=tmp_ipv4
    w.push(0xD140_07FF); // sub sp, sp, #4096 (imm12=1, sh=1)
    a64_sub_sp(w, 1024);
    let mut fails = Vec::new();
    // Find last ':' in [x19..x19+x20]
    a64_mov(w, 9, 20);
    let col_lp = w.len();
    fails.push(a64_cbz_placeholder(w, 9));
    a64_sub_imm(w, 9, 9, 1);
    a64_ldrb_reg(w, 10, 19, 9);
    a64_cmp_imm(w, 10, u32::from(b':'));
    let col_found = a64_bcond_placeholder(w, 0);
    a64_b_to(w, col_lp);
    patch_bcond_here(w, col_found);
    a64_mov(w, 22, 9); // x22 = host_len
    fails.push(a64_cbz_placeholder(w, 22));
    a64_cmp_imm(w, 22, 253);
    fails.push(a64_bcond_placeholder(w, 8));
    // Parse port from x9+1..x20
    a64_add_imm(w, 9, 9, 1);
    a64_mov_imm64(w, 11, 0);
    a64_mov_imm64(w, 12, 0);
    let p_lp = w.len();
    a64_cmp(w, 9, 20);
    let p_done = a64_bcond_placeholder(w, 2);
    a64_ldrb_reg(w, 10, 19, 9);
    a64_sub_imm(w, 10, 10, 48);
    a64_cmp_imm(w, 10, 9);
    fails.push(a64_bcond_placeholder(w, 8));
    a64_mov_imm64(w, 13, 10);
    w.push(0x9B0D_7D6B); // mul x11, x11, x13
    a64_add(w, 11, 11, 10);
    a64_add_imm(w, 12, 12, 1);
    a64_add_imm(w, 9, 9, 1);
    a64_b_to(w, p_lp);
    patch_bcond_here(w, p_done);
    fails.push(a64_cbz_placeholder(w, 12));
    a64_mov_imm64(w, 13, 65535);
    a64_cmp(w, 11, 13);
    fails.push(a64_bcond_placeholder(w, 8));
    // Init out_sockaddr: AF_INET + port
    a64_mov_imm64(w, 9, 0);
    a64_str(w, 9, 21, 0);
    a64_str(w, 9, 21, 8);
    a64_mov_imm64(w, 9, 2);
    w.push(0x7900_02A9); // strh w9, [x21]
    a64_lsr_imm(w, 9, 11, 8);
    w.push(0x3900_0AA9); // strb w9, [x21, #2]
    w.push(0x3900_0EAB); // strb w11, [x21, #3]

    // x25 = sp + 4096 (base for pkt / structs)
    a64_mov_from_sp(w, 25);
    a64_mov_imm64(w, 9, 4096);
    a64_add(w, 25, 25, 9);

    // Step A: /etc/hosts
    a64_mov_imm64(w, 0, (-100i64) as u64);
    a64_mov_imm64(w, 1, hosts_path_vaddr);
    a64_mov_imm64(w, 2, 0);
    a64_mov_imm64(w, 3, 0);
    a64_syscall(w, SYS_OPENAT);
    let h_skip = a64_tbnz_sign(w, 0);
    a64_mov(w, 23, 0); // fd
    a64_mov_from_sp(w, 1);
    a64_mov_imm64(w, 2, 4096);
    a64_syscall(w, SYS_READ);
    a64_mov(w, 24, 0); // nread
    a64_mov(w, 0, 23);
    a64_syscall(w, SYS_CLOSE);
    a64_cmp_imm(w, 24, 0);
    let h_empty = a64_bcond_placeholder(w, 13); // b.le
    a64_mov_from_sp(w, 23); // cur
    a64_add(w, 24, 23, 24); // end
    let hl_lp = w.len();
    a64_cmp(w, 23, 24);
    let h_eof1 = a64_bcond_placeholder(w, 2);
    let h_ws = w.len();
    a64_cmp(w, 23, 24);
    let h_eof2 = a64_bcond_placeholder(w, 2);
    w.push(0x3940_02EA); // ldrb w10, [x23]
    a64_cmp_imm(w, 10, u32::from(b' '));
    let hws1 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\t'));
    let hws_d = a64_bcond_placeholder(w, 1);
    patch_bcond_here(w, hws1);
    a64_add_imm(w, 23, 23, 1);
    a64_b_to(w, h_ws);
    patch_bcond_here(w, hws_d);
    a64_mov(w, 0, 23);
    a64_mov(w, 1, 24);
    a64_add_imm(w, 2, 25, 552); // sp+4648 = tmp_ipv4
    a64_bl_to(w, parse_tok_word);
    let h_nl1 = a64_cbz_placeholder(w, 0);
    a64_mov(w, 23, 0);
    let ha_lp = w.len();
    a64_cmp(w, 23, 24);
    let h_eof3 = a64_bcond_placeholder(w, 2);
    w.push(0x3940_02EA);
    a64_cmp_imm(w, 10, u32::from(b' '));
    let haw1 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\t'));
    let haw2 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\r'));
    let haw3 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\n'));
    let ha_nl = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'#'));
    let h_nl2 = a64_bcond_placeholder(w, 0);
    a64_mov(w, 9, 23);
    let ha_end = w.len();
    a64_cmp(w, 9, 24);
    let had1 = a64_bcond_placeholder(w, 2);
    w.push(0x3940_012A); // ldrb w10, [x9]
    a64_cmp_imm(w, 10, u32::from(b' '));
    let had2 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\t'));
    let had3 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\n'));
    let had4 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\r'));
    let had5 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'#'));
    let had6 = a64_bcond_placeholder(w, 0);
    a64_add_imm(w, 9, 9, 1);
    a64_b_to(w, ha_end);
    for d in [had1, had2, had3, had4, had5, had6] {
        patch_bcond_here(w, d);
    }
    a64_sub(w, 10, 9, 23);
    a64_cmp(w, 10, 22);
    let ha_ne1 = a64_bcond_placeholder(w, 1);
    a64_mov_imm64(w, 11, 0);
    let hc_lp = w.len();
    a64_cmp(w, 11, 22);
    let h_match = a64_bcond_placeholder(w, 2);
    a64_ldrb_reg(w, 12, 23, 11);
    a64_ldrb_reg(w, 13, 19, 11);
    a64_cmp_imm(w, 12, u32::from(b'A'));
    let lc1a = a64_bcond_placeholder(w, 3);
    a64_cmp_imm(w, 12, u32::from(b'Z'));
    let lc1b = a64_bcond_placeholder(w, 8);
    a64_add_imm(w, 12, 12, 32);
    patch_bcond_here(w, lc1a);
    patch_bcond_here(w, lc1b);
    a64_cmp_imm(w, 13, u32::from(b'A'));
    let lc2a = a64_bcond_placeholder(w, 3);
    a64_cmp_imm(w, 13, u32::from(b'Z'));
    let lc2b = a64_bcond_placeholder(w, 8);
    a64_add_imm(w, 13, 13, 32);
    patch_bcond_here(w, lc2a);
    patch_bcond_here(w, lc2b);
    a64_cmp(w, 12, 13);
    let ha_ne2 = a64_bcond_placeholder(w, 1);
    a64_add_imm(w, 11, 11, 1);
    a64_b_to(w, hc_lp);
    patch_bcond_here(w, h_match);
    // Copy 4B IPv4 from [x25+552] to [x21+4]
    a64_add_imm(w, 9, 25, 552);
    w.push(0xB940_012A); // ldr w10, [x9]
    w.push(0xB900_06AA); // str w10, [x21, #4]
    let ok_hosts = a64_b_placeholder(w);
    patch_bcond_here(w, ha_ne1);
    patch_bcond_here(w, ha_ne2);
    a64_mov(w, 23, 9);
    a64_b_to(w, ha_lp);
    patch_bcond_here(w, haw1);
    patch_bcond_here(w, haw2);
    patch_bcond_here(w, haw3);
    a64_add_imm(w, 23, 23, 1);
    a64_b_to(w, ha_lp);
    patch_bcond_here(w, ha_nl);
    a64_add_imm(w, 23, 23, 1);
    a64_b_to(w, hl_lp);
    patch_cbz_here(w, h_nl1, 0);
    patch_bcond_here(w, h_nl2);
    let h_sk = w.len();
    a64_cmp(w, 23, 24);
    let h_eof4 = a64_bcond_placeholder(w, 2);
    w.push(0x3940_02EA);
    a64_add_imm(w, 23, 23, 1);
    a64_cmp_imm(w, 10, u32::from(b'\n'));
    let h_sk_d = a64_bcond_placeholder(w, 0);
    a64_b_to(w, h_sk);
    patch_bcond_here(w, h_sk_d);
    a64_b_to(w, hl_lp);
    patch_tbnz_here(w, h_skip);
    for e in [h_empty, h_eof1, h_eof2, h_eof3, h_eof4] {
        patch_bcond_here(w, e);
    }

    // Step B: /etc/resolv.conf + UDP DNS A-record query
    a64_mov_imm64(w, 0, (-100i64) as u64);
    a64_mov_imm64(w, 1, resolv_path_vaddr);
    a64_mov_imm64(w, 2, 0);
    a64_mov_imm64(w, 3, 0);
    a64_syscall(w, SYS_OPENAT);
    let r_ofail = a64_tbnz_sign(w, 0);
    a64_mov(w, 23, 0);
    a64_mov_from_sp(w, 1);
    a64_mov_imm64(w, 2, 4096);
    a64_syscall(w, SYS_READ);
    a64_mov(w, 24, 0);
    a64_mov(w, 0, 23);
    a64_syscall(w, SYS_CLOSE);
    a64_cmp_imm(w, 24, 0);
    fails.push(a64_bcond_placeholder(w, 13));
    a64_mov_from_sp(w, 23);
    a64_add(w, 24, 23, 24);
    let rl_lp = w.len();
    a64_cmp(w, 23, 24);
    fails.push(a64_bcond_placeholder(w, 2));
    let r_ws = w.len();
    a64_cmp(w, 23, 24);
    fails.push(a64_bcond_placeholder(w, 2));
    w.push(0x3940_02EA);
    a64_cmp_imm(w, 10, u32::from(b' '));
    let rw1 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\t'));
    let rwd = a64_bcond_placeholder(w, 1);
    patch_bcond_here(w, rw1);
    a64_add_imm(w, 23, 23, 1);
    a64_b_to(w, r_ws);
    patch_bcond_here(w, rwd);
    a64_sub(w, 9, 24, 23);
    a64_cmp_imm(w, 9, 11);
    let r_n1 = a64_bcond_placeholder(w, 3);
    a64_mov_imm64(w, 14, nameserver_kw_vaddr);
    a64_mov_imm64(w, 9, 0);
    let r_kw = w.len();
    a64_cmp_imm(w, 9, 10);
    let r_kw_ok = a64_bcond_placeholder(w, 2);
    a64_ldrb_reg(w, 10, 23, 9);
    a64_ldrb_reg(w, 11, 14, 9);
    a64_cmp(w, 10, 11);
    let r_n2 = a64_bcond_placeholder(w, 1);
    a64_add_imm(w, 9, 9, 1);
    a64_b_to(w, r_kw);
    patch_bcond_here(w, r_kw_ok);
    a64_add_imm(w, 23, 23, 10);
    w.push(0x3940_02EA);
    a64_cmp_imm(w, 10, u32::from(b' '));
    let rsp1 = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\t'));
    let r_n3 = a64_bcond_placeholder(w, 1);
    patch_bcond_here(w, rsp1);
    let r_ws2 = w.len();
    a64_cmp(w, 23, 24);
    fails.push(a64_bcond_placeholder(w, 2));
    w.push(0x3940_02EA);
    a64_cmp_imm(w, 10, u32::from(b' '));
    let rwa = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 10, u32::from(b'\t'));
    let rwb = a64_bcond_placeholder(w, 1);
    patch_bcond_here(w, rwa);
    a64_add_imm(w, 23, 23, 1);
    a64_b_to(w, r_ws2);
    patch_bcond_here(w, rwb);
    // Init ns_sockaddr at [x25+512]
    a64_add_imm(w, 26, 25, 512);
    a64_mov_imm64(w, 9, 0);
    a64_str(w, 9, 26, 0);
    a64_str(w, 9, 26, 8);
    a64_mov_imm64(w, 9, 2);
    w.push(0x7900_0349); // strh w9, [x26]
    a64_mov_imm64(w, 9, 0x3500);
    w.push(0x7900_0749); // strh w9, [x26, #2] (port 53 BE)
    a64_mov(w, 0, 23);
    a64_mov(w, 1, 24);
    a64_add_imm(w, 2, 26, 4);
    a64_bl_to(w, parse_tok_word);
    let ns_ok = a64_cbnz_placeholder(w, 0);
    patch_bcond_here(w, r_n1);
    patch_bcond_here(w, r_n2);
    patch_bcond_here(w, r_n3);
    let r_sk = w.len();
    a64_cmp(w, 23, 24);
    fails.push(a64_bcond_placeholder(w, 2));
    w.push(0x3940_02EA);
    a64_add_imm(w, 23, 23, 1);
    a64_cmp_imm(w, 10, u32::from(b'\n'));
    let r_sk_d = a64_bcond_placeholder(w, 0);
    a64_b_to(w, r_sk);
    patch_bcond_here(w, r_sk_d);
    a64_b_to(w, rl_lp);

    patch_cbnz_here(w, ns_ok, 0);
    // Build DNS query at [x25+0..512]
    a64_mov_imm64(w, 9, 0);
    a64_str(w, 9, 25, 0);
    a64_str(w, 9, 25, 8);
    a64_mov_imm64(w, 9, 0x0100_0001_0001_4C4Bu64); // ID=4B,4C Flags=01,00 QD=00,01 (bytes 0..6)
    w.push(0xF900_0329); // str x9, [x25] (wait: exact bytes: [0]=4B,[1]=4C,[2]=01,[3]=00,[4]=00,[5]=01,[6]=00,[7]=00)
    w.pop();
    a64_mov_imm64(w, 9, 0x0000_0100_0001_4C4Bu64);
    a64_str(w, 9, 25, 0);
    a64_mov_imm64(w, 9, 12); // out idx
    a64_mov_imm64(w, 10, 0); // src idx
    let qn_s = w.len();
    a64_cmp(w, 10, 22);
    let qn_d = a64_bcond_placeholder(w, 2);
    a64_mov(w, 11, 9);
    a64_add_imm(w, 9, 9, 1);
    a64_mov_imm64(w, 12, 0);
    let qn_c = w.len();
    a64_cmp(w, 10, 22);
    let qn_ce = a64_bcond_placeholder(w, 2);
    a64_ldrb_reg(w, 13, 19, 10);
    a64_cmp_imm(w, 13, u32::from(b'.'));
    let qn_dot = a64_bcond_placeholder(w, 0);
    a64_cmp_imm(w, 12, 63);
    fails.push(a64_bcond_placeholder(w, 2));
    a64_strb_reg(w, 13, 25, 9);
    a64_add_imm(w, 9, 9, 1);
    a64_add_imm(w, 12, 12, 1);
    a64_add_imm(w, 10, 10, 1);
    a64_b_to(w, qn_c);
    patch_bcond_here(w, qn_dot);
    a64_add_imm(w, 10, 10, 1);
    patch_bcond_here(w, qn_ce);
    fails.push(a64_cbz_placeholder(w, 12));
    a64_strb_reg(w, 12, 25, 11);
    a64_b_to(w, qn_s);
    patch_bcond_here(w, qn_d);
    a64_mov_imm64(w, 13, 0);
    a64_strb_reg(w, 13, 25, 9);
    a64_add_imm(w, 9, 9, 1);
    a64_strb_reg(w, 13, 25, 9);
    a64_add_imm(w, 9, 9, 1);
    a64_mov_imm64(w, 14, 1);
    a64_strb_reg(w, 14, 25, 9);
    a64_add_imm(w, 9, 9, 1);
    a64_strb_reg(w, 13, 25, 9);
    a64_add_imm(w, 9, 9, 1);
    a64_strb_reg(w, 14, 25, 9);
    a64_add_imm(w, 9, 9, 1);
    a64_mov(w, 24, 9); // pkt_len

    // socket(2, 2, 0) -> SYS 198
    a64_mov_imm64(w, 0, 2);
    a64_mov_imm64(w, 1, 2);
    a64_mov_imm64(w, 2, 0);
    a64_syscall(w, 198);
    let s_fail = a64_tbnz_sign(w, 0);
    a64_mov(w, 23, 0);
    // sendto(sock, x25, pkt_len, 0, x26, 16) -> SYS 206
    a64_mov(w, 0, 23);
    a64_mov(w, 1, 25);
    a64_mov(w, 2, 24);
    a64_mov_imm64(w, 3, 0);
    a64_mov(w, 4, 26);
    a64_mov_imm64(w, 5, 16);
    a64_syscall(w, 206);
    let d_cf1 = a64_tbnz_sign(w, 0);
    // ppoll(&pollfd[x25+528], 1, &timespec[x25+536]{2, 0}, NULL, 0) -> SYS 73
    a64_add_imm(w, 9, 25, 528);
    w.push(0xB900_0137); // str w23, [x9]
    a64_mov_imm64(w, 10, 1);
    w.push(0xB900_052A); // str w10, [x9, #4] (events=1, revents=0)
    a64_add_imm(w, 10, 25, 536);
    a64_mov_imm64(w, 11, 2);
    a64_str(w, 11, 10, 0);
    a64_mov_imm64(w, 11, 0);
    a64_str(w, 11, 10, 8);
    a64_mov(w, 0, 9);
    a64_mov_imm64(w, 1, 1);
    a64_mov(w, 2, 10);
    a64_mov_imm64(w, 3, 0);
    a64_mov_imm64(w, 4, 0);
    a64_syscall(w, 73); // SYS_ppoll
    a64_cmp_imm(w, 0, 0);
    let d_cf2 = a64_bcond_placeholder(w, 13); // b.le
    // recvfrom(sock, x25, 512, 0, NULL, NULL) -> SYS 207
    a64_mov(w, 0, 23);
    a64_mov(w, 1, 25);
    a64_mov_imm64(w, 2, 512);
    a64_mov_imm64(w, 3, 0);
    a64_mov_imm64(w, 4, 0);
    a64_mov_imm64(w, 5, 0);
    a64_syscall(w, 207);
    a64_mov(w, 24, 0);
    a64_mov(w, 0, 23);
    a64_syscall(w, SYS_CLOSE);
    a64_cmp_imm(w, 24, 12);
    fails.push(a64_bcond_placeholder(w, 11)); // b.lt
    // Check ID=0x4B, 0x4C and RCODE==0
    w.push(0x7940_0329); // ldrh w9, [x25]
    a64_mov_imm64(w, 10, 0x4C4B);
    a64_cmp(w, 9, 10);
    fails.push(a64_bcond_placeholder(w, 1));
    w.push(0x3940_0F29); // ldrb w9, [x25, #3]
    a64_mov_imm64(w, 10, 0x0F);
    a64_and(w, 9, 9, 10);
    let rcode_bad = a64_cbnz_placeholder(w, 9);
    // qdcount in x11, ancount in x12
    w.push(0x3940_1329); // [x25+4]
    w.push(0x3940_172A); // [x25+5]
    a64_lsl_imm(w, 9, 9, 8);
    a64_add(w, 11, 9, 10);
    w.push(0x3940_1B29); // [x25+6]
    w.push(0x3940_1F2A); // [x25+7]
    a64_lsl_imm(w, 9, 9, 8);
    a64_add(w, 12, 9, 10);
    fails.push(a64_cbz_placeholder(w, 12));
    a64_mov_imm64(w, 9, 12);
    // Skip qdcount questions
    let qdl = w.len();
    let qdd = a64_cbz_placeholder(w, 11);
    let qns = w.len();
    a64_cmp(w, 9, 24);
    fails.push(a64_bcond_placeholder(w, 2));
    a64_ldrb_reg(w, 10, 25, 9);
    let qnz = a64_cbz_placeholder(w, 10);
    a64_mov_imm64(w, 13, 0xC0);
    a64_and(w, 13, 10, 13);
    let qnp = a64_cbnz_placeholder(w, 13);
    a64_add(w, 9, 9, 10);
    a64_add_imm(w, 9, 9, 1);
    a64_b_to(w, qns);
    patch_cbnz_here(w, qnp, 13);
    a64_add_imm(w, 9, 9, 2);
    let qna = a64_b_placeholder(w);
    patch_cbz_here(w, qnz, 10);
    a64_add_imm(w, 9, 9, 1);
    patch_b_here(w, qna);
    a64_add_imm(w, 9, 9, 4);
    a64_sub_imm(w, 11, 11, 1);
    a64_b_to(w, qdl);
    patch_cbz_here(w, qdd, 11);
    // Scan ancount answers
    let anl = w.len();
    fails.push(a64_cbz_placeholder(w, 12));
    let ann = w.len();
    a64_cmp(w, 9, 24);
    fails.push(a64_bcond_placeholder(w, 2));
    a64_ldrb_reg(w, 10, 25, 9);
    let anz = a64_cbz_placeholder(w, 10);
    a64_mov_imm64(w, 13, 0xC0);
    a64_and(w, 13, 10, 13);
    let anp = a64_cbnz_placeholder(w, 13);
    a64_add(w, 9, 9, 10);
    a64_add_imm(w, 9, 9, 1);
    a64_b_to(w, ann);
    patch_cbnz_here(w, anp, 13);
    a64_add_imm(w, 9, 9, 2);
    let ana = a64_b_placeholder(w);
    patch_cbz_here(w, anz, 10);
    a64_add_imm(w, 9, 9, 1);
    patch_b_here(w, ana);
    a64_add_imm(w, 13, 9, 10);
    a64_cmp(w, 13, 24);
    fails.push(a64_bcond_placeholder(w, 8));
    // rdlen in x14
    a64_add_imm(w, 10, 9, 8);
    a64_ldrb_reg(w, 14, 25, 10);
    a64_lsl_imm(w, 14, 14, 8);
    a64_add_imm(w, 10, 9, 9);
    a64_ldrb_reg(w, 15, 25, 10);
    a64_add(w, 14, 14, 15);
    a64_add(w, 13, 13, 14);
    a64_cmp(w, 13, 24);
    fails.push(a64_bcond_placeholder(w, 8));
    // Check TYPE=1, CLASS=1, RDLEN=4
    a64_add(w, 15, 25, 9);
    w.push(0xB940_01EA); // ldr w10, [x15]
    a64_mov_imm64(w, 13, 0x0100_0100);
    a64_cmp(w, 10, 13);
    let ans1 = a64_bcond_placeholder(w, 1);
    a64_cmp_imm(w, 14, 4);
    let ans2 = a64_bcond_placeholder(w, 1);
    // Copy 4B IPv4 from [x15+10..+14] to [x21+4..+8]
    for b in 0..4u32 {
        a64_mov_imm64(w, 13, u64::from(10 + b));
        a64_ldrb_reg(w, 10, 15, 13);
        a64_mov_imm64(w, 13, u64::from(4 + b));
        a64_strb_reg(w, 10, 21, 13);
    }
    let ok_dns = a64_b_placeholder(w);
    patch_bcond_here(w, ans1);
    patch_bcond_here(w, ans2);
    a64_add_imm(w, 9, 9, 10);
    a64_add(w, 9, 9, 14);
    a64_sub_imm(w, 12, 12, 1);
    a64_b_to(w, anl);

    patch_tbnz_here(w, d_cf1);
    patch_bcond_here(w, d_cf2);
    a64_mov(w, 0, 23);
    a64_syscall(w, SYS_CLOSE);

    patch_tbnz_here(w, r_ofail);
    patch_tbnz_here(w, s_fail);
    patch_cbnz_here(w, rcode_bad, 9);
    let fail_w = w.len();
    for f in fails {
        let d = (fail_w as i64 - f as i64) as u32;
        w[f] |= (d & 0x7FFFF) << 5;
    }
    a64_add_sp(w, 1024);
    w.push(0x9140_07FF); // add sp, sp, #4096
    a64_mov_imm64(w, 0, 0);
    a64_ldp_post(w, 25, 26);
    a64_ldp_post(w, 23, 24);
    a64_ldp_post(w, 21, 22);
    a64_ldp_post(w, 19, 20);
    a64_ldp_post(w, 29, 30);
    a64_ret(w);

    patch_b_here(w, ok_hosts);
    patch_b_here(w, ok_dns);
    a64_add_sp(w, 1024);
    w.push(0x9140_07FF); // add sp, sp, #4096
    a64_mov_imm64(w, 0, 1);
    patch_cbnz_here(w, fast_ok, 0);
    a64_ldp_post(w, 25, 26);
    a64_ldp_post(w, 23, 24);
    a64_ldp_post(w, 21, 22);
    a64_ldp_post(w, 19, 20);
    a64_ldp_post(w, 29, 30);
    a64_ret(w);
    start
}

/// Check that Flisp String `x0` contains no interior NUL byte. Returns `x0 = 1` if valid, `0` otherwise.
fn emit_a64_check_path_no_nul(w: &mut Vec<u32>) -> usize {
    let start = w.len();
    a64_ldr(w, 10, 0, 8); // len
    a64_add_imm(w, 9, 0, 16); // ptr
    let lp = w.len();
    let ok = a64_cbz_placeholder(w, 10);
    w.push(0x3840_152B); // ldrb w11, [x9], #1
    let bad = a64_cbz_placeholder(w, 11);
    a64_sub_imm(w, 10, 10, 1);
    a64_b_to(w, lp);
    patch_cbz_here(w, ok, 10);
    a64_mov_imm64(w, 0, 1);
    a64_ret(w);
    patch_cbz_here(w, bad, 11);
    a64_mov_imm64(w, 0, 0);
    a64_ret(w);
    start
}

/// Strict RFC 3629 §4 UTF-8 validator: `(x0=ptr, x1=len) -> x0 (1=valid, 0=invalid)`.
fn emit_a64_validate_utf8(w: &mut Vec<u32>) -> usize {
    let invalid = w.len();
    a64_mov_imm64(w, 0, 0);
    a64_ret(w);
    let entry = w.len();
    a64_add(w, 1, 0, 1); // x1 = end
    let next_char = w.len();
    a64_cmp(w, 0, 1);
    let valid = a64_bcond_placeholder(w, 2); // b.hs
    w.push(0x3840_1409); // ldrb w9, [x0], #1 (lead byte)
    a64_cmp_imm(w, 9, 0x80);
    let ascii = a64_bcond_placeholder(w, 3); // b.lo
    patch_bcond(w, ascii, next_char);
    a64_cmp_imm(w, 9, 0xC2);
    let bad1 = a64_bcond_placeholder(w, 3); // b.lo
    patch_bcond(w, bad1, invalid);
    a64_cmp_imm(w, 9, 0xDF);
    let two = a64_bcond_placeholder(w, 9); // b.ls
    a64_cmp_imm(w, 9, 0xEF);
    let three = a64_bcond_placeholder(w, 9); // b.ls
    a64_cmp_imm(w, 9, 0xF4);
    let bad2 = a64_bcond_placeholder(w, 8); // b.hi
    patch_bcond(w, bad2, invalid);
    a64_mov_imm64(w, 10, 3); // 3 tail bytes
    let four_ready = a64_b_placeholder(w);
    patch_bcond_here(w, three);
    a64_mov_imm64(w, 10, 2); // 2 tail bytes
    let three_ready = a64_b_placeholder(w);
    patch_bcond_here(w, two);
    a64_mov_imm64(w, 10, 1); // 1 tail byte
    patch_b_here(w, four_ready);
    patch_b_here(w, three_ready);
    a64_sub(w, 11, 1, 0); // rem = end - cur
    a64_cmp(w, 11, 10);
    let trunc = a64_bcond_placeholder(w, 3); // b.lo
    patch_bcond(w, trunc, invalid);
    w.push(0x3940_000C); // ldrb w12, [x0] (first tail byte)
    for (lead, bound, cond) in [(0xE0u32, 0xA0u32, 3u8), (0xED, 0x9F, 8), (0xF0, 0x90, 3), (0xF4, 0x8F, 8)] {
        a64_cmp_imm(w, 9, lead);
        let other = a64_bcond_placeholder(w, 1); // b.ne
        a64_cmp_imm(w, 12, bound);
        let bad_b = a64_bcond_placeholder(w, cond);
        patch_bcond(w, bad_b, invalid);
        patch_bcond_here(w, other);
    }
    let tail_lp = w.len();
    a64_cmp_imm(w, 12, 0x80);
    let bad_t1 = a64_bcond_placeholder(w, 3);
    patch_bcond(w, bad_t1, invalid);
    a64_cmp_imm(w, 12, 0xBF);
    let bad_t2 = a64_bcond_placeholder(w, 8);
    patch_bcond(w, bad_t2, invalid);
    a64_add_imm(w, 0, 0, 1);
    a64_sub_imm(w, 10, 10, 1);
    let char_done = a64_cbz_placeholder(w, 10);
    w.push(0x3940_000C); // ldrb w12, [x0]
    a64_b_to(w, tail_lp);
    patch_cbz_here(w, char_done, 10);
    a64_b_to(w, next_char);
    patch_bcond_here(w, valid);
    a64_mov_imm64(w, 0, 1);
    a64_ret(w);
    entry
}

/// WHATWG / Unicode §3.9 maximal-subpart U+FFFD lossy UTF-8 decoder (AArch64 leaf helper).
/// Inputs: `x0 = src_ptr`, `x1 = src_end`, `x2 = dst_ptr` (0 for measure-only pass).
/// Outputs: `x0 = output_byte_len`, `x1 = any_replacement (0 or 1)`, `x2 = dst_end` (if `x2 != 0`).
fn emit_utf8_lossy_a64(w: &mut Vec<u32>) -> usize {
    let ldrb = |w: &mut Vec<u32>, rt: u32, rn: u32, imm: u32| {
        w.push(0x3940_0000 | ((imm & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31));
    };
    let strb = |w: &mut Vec<u32>, rt: u32, rn: u32, imm: u32| {
        w.push(0x3900_0000 | ((imm & 0xFFF) << 10) | ((rn & 31) << 5) | (rt & 31));
    };
    let entry = w.len();
    a64_mov_imm64(w, 3, 0); // out_len
    a64_mov_imm64(w, 4, 0); // any_bad
    a64_mov_imm64(w, 11, 0xC0); // continuation mask

    let loop_top = w.len();
    a64_cmp(w, 0, 1);
    let done = a64_bcond_placeholder(w, 2); // b.hs
    ldrb(w, 5, 0, 0); // x5 = b0
    a64_cmp_imm(w, 5, 0x80);
    let non_ascii = a64_bcond_placeholder(w, 2); // b.hs
    let skip_w1 = a64_cbz_placeholder(w, 2);
    strb(w, 5, 2, 0);
    a64_add_imm(w, 2, 2, 1);
    patch_cbz_here(w, skip_w1, 2);
    a64_add_imm(w, 3, 3, 1);
    a64_add_imm(w, 0, 0, 1);
    a64_b_to(w, loop_top);

    patch_bcond_here(w, non_ascii);
    a64_sub(w, 9, 1, 0); // x9 = rem >= 1
    let mut bad1_jmps = Vec::new();
    let mut bad2_jmps = Vec::new();
    let mut bad3_jmps = Vec::new();

    // 2-byte: 0xC2..=0xDF
    a64_cmp_imm(w, 5, 0xC2);
    bad1_jmps.push(a64_bcond_placeholder(w, 3)); // b.lo
    a64_cmp_imm(w, 5, 0xDF);
    let check3 = a64_bcond_placeholder(w, 8); // b.hi
    a64_cmp_imm(w, 9, 2);
    bad1_jmps.push(a64_bcond_placeholder(w, 3));
    ldrb(w, 6, 0, 1); // b1
    a64_and(w, 10, 6, 11);
    a64_cmp_imm(w, 10, 0x80);
    bad1_jmps.push(a64_bcond_placeholder(w, 1));
    let skip_w2 = a64_cbz_placeholder(w, 2);
    strb(w, 5, 2, 0);
    strb(w, 6, 2, 1);
    a64_add_imm(w, 2, 2, 2);
    patch_cbz_here(w, skip_w2, 2);
    a64_add_imm(w, 3, 3, 2);
    a64_add_imm(w, 0, 0, 2);
    a64_b_to(w, loop_top);

    // 3-byte: 0xE0..=0xEF
    patch_bcond_here(w, check3);
    a64_cmp_imm(w, 5, 0xEF);
    let check4 = a64_bcond_placeholder(w, 8); // b.hi
    a64_cmp_imm(w, 9, 2);
    bad1_jmps.push(a64_bcond_placeholder(w, 3));
    ldrb(w, 6, 0, 1); // b1
    a64_and(w, 10, 6, 11);
    a64_cmp_imm(w, 10, 0x80);
    bad1_jmps.push(a64_bcond_placeholder(w, 1));
    a64_cmp_imm(w, 5, 0xE0);
    let not_e0 = a64_bcond_placeholder(w, 1);
    a64_cmp_imm(w, 6, 0xA0);
    bad1_jmps.push(a64_bcond_placeholder(w, 3));
    patch_bcond_here(w, not_e0);
    a64_cmp_imm(w, 5, 0xED);
    let not_ed = a64_bcond_placeholder(w, 1);
    a64_cmp_imm(w, 6, 0xA0);
    bad1_jmps.push(a64_bcond_placeholder(w, 2)); // b.hs
    patch_bcond_here(w, not_ed);
    a64_cmp_imm(w, 9, 3);
    bad2_jmps.push(a64_bcond_placeholder(w, 3));
    ldrb(w, 7, 0, 2); // b2
    a64_and(w, 10, 7, 11);
    a64_cmp_imm(w, 10, 0x80);
    bad2_jmps.push(a64_bcond_placeholder(w, 1));
    let skip_w3 = a64_cbz_placeholder(w, 2);
    strb(w, 5, 2, 0);
    strb(w, 6, 2, 1);
    strb(w, 7, 2, 2);
    a64_add_imm(w, 2, 2, 3);
    patch_cbz_here(w, skip_w3, 2);
    a64_add_imm(w, 3, 3, 3);
    a64_add_imm(w, 0, 0, 3);
    a64_b_to(w, loop_top);

    // 4-byte: 0xF0..=0xF4
    patch_bcond_here(w, check4);
    a64_cmp_imm(w, 5, 0xF4);
    bad1_jmps.push(a64_bcond_placeholder(w, 8));
    a64_cmp_imm(w, 9, 2);
    bad1_jmps.push(a64_bcond_placeholder(w, 3));
    ldrb(w, 6, 0, 1); // b1
    a64_and(w, 10, 6, 11);
    a64_cmp_imm(w, 10, 0x80);
    bad1_jmps.push(a64_bcond_placeholder(w, 1));
    a64_cmp_imm(w, 5, 0xF0);
    let not_f0 = a64_bcond_placeholder(w, 1);
    a64_cmp_imm(w, 6, 0x90);
    bad1_jmps.push(a64_bcond_placeholder(w, 3));
    patch_bcond_here(w, not_f0);
    a64_cmp_imm(w, 5, 0xF4);
    let not_f4 = a64_bcond_placeholder(w, 1);
    a64_cmp_imm(w, 6, 0x90);
    bad1_jmps.push(a64_bcond_placeholder(w, 2)); // b.hs
    patch_bcond_here(w, not_f4);
    a64_cmp_imm(w, 9, 3);
    bad2_jmps.push(a64_bcond_placeholder(w, 3));
    ldrb(w, 7, 0, 2); // b2
    a64_and(w, 10, 7, 11);
    a64_cmp_imm(w, 10, 0x80);
    bad2_jmps.push(a64_bcond_placeholder(w, 1));
    a64_cmp_imm(w, 9, 4);
    bad3_jmps.push(a64_bcond_placeholder(w, 3));
    ldrb(w, 8, 0, 3); // b3
    a64_and(w, 10, 8, 11);
    a64_cmp_imm(w, 10, 0x80);
    bad3_jmps.push(a64_bcond_placeholder(w, 1));
    let skip_w4 = a64_cbz_placeholder(w, 2);
    strb(w, 5, 2, 0);
    strb(w, 6, 2, 1);
    strb(w, 7, 2, 2);
    strb(w, 8, 2, 3);
    a64_add_imm(w, 2, 2, 4);
    patch_cbz_here(w, skip_w4, 2);
    a64_add_imm(w, 3, 3, 4);
    a64_add_imm(w, 0, 0, 4);
    a64_b_to(w, loop_top);

    for j in bad3_jmps { patch_bcond_here(w, j); }
    a64_add_imm(w, 0, 0, 3);
    let to_fffd3 = a64_b_placeholder(w);

    for j in bad2_jmps { patch_bcond_here(w, j); }
    a64_add_imm(w, 0, 0, 2);
    let to_fffd2 = a64_b_placeholder(w);

    for j in bad1_jmps { patch_bcond_here(w, j); }
    a64_add_imm(w, 0, 0, 1);

    patch_b_here(w, to_fffd3);
    patch_b_here(w, to_fffd2);
    a64_mov_imm64(w, 4, 1);
    let skip_wf = a64_cbz_placeholder(w, 2);
    a64_mov_imm64(w, 10, 0xEF);
    strb(w, 10, 2, 0);
    a64_mov_imm64(w, 10, 0xBF);
    strb(w, 10, 2, 1);
    a64_mov_imm64(w, 10, 0xBD);
    strb(w, 10, 2, 2);
    a64_add_imm(w, 2, 2, 3);
    patch_cbz_here(w, skip_wf, 2);
    a64_add_imm(w, 3, 3, 3);
    a64_b_to(w, loop_top);

    patch_bcond_here(w, done);
    a64_mov(w, 0, 3);
    a64_mov(w, 1, 4);
    a64_ret(w);
    entry
}
