use crate::runtime_abi::{RuntimeFixup, RuntimeHelper, RuntimeSymbols};
use crate::x86_64::{
    CallingConv, R10, R11, R12, R13, R14, R15, RAX, RBP, RBX, RCX, RDI, RSI, RSP, emit_runtime_call,
};

/// Byte offsets of the native x86-64 runtime trampolines emitted into the module's code buffer.
#[derive(Copy, Clone, Debug, Default)]
pub struct TrampolineOffsets {
    /// Core `RestorePlan` consumer: expects `*const RestorePlan` in `R11`.
    pub longjmp_or_restore: usize,
    /// C-callable `extern "C" fn(plan: *const RestorePlan) -> !` (moves `a0 -> R11` and jumps to `longjmp_or_restore`).
    pub exec_restore: usize,
    /// `extern "C" fn(body_closure: u64) -> u64`
    pub with_delimiter: usize,
    /// `extern "C" fn(receiver_closure: u64) -> u64`
    pub call_cc: usize,
    /// Closure-compatible entry `extern "C" fn(cont_ptr: u64, val: u64) -> !`
    pub invoke_cont: usize,
    /// `extern "C" fn(body_closure: u64, handler_closure: u64) -> u64`
    pub try_enter: usize,
    /// `extern "C" fn(boxed_err: u64) -> !`
    pub raise: usize,
    /// `extern "C" fn(trap_code: u32, detail: u64) -> !`
    pub raise_trap: usize,
    /// `extern "C" fn(fn_ptr: u64, arg0: u64, arg1: u64) -> u64` (top-level Rust -> Flisp guard)
    pub top_level_call: usize,
}

/// Emit the shared control transfer from a `RestorePlan` in R11.
pub(crate) fn emit_x86_64_restore(code: &mut Vec<u8>) {
    emit_x86_64_restore_with_xmm(code, false);
}

fn emit_x86_64_restore_with_xmm(code: &mut Vec<u8>, restore_xmm: bool) {
    // mov rcx, [r11 + 16]
    emit_mov_rm(code, RCX, R11, 16);
    // test rcx, rcx
    code.extend_from_slice(&[0x48, 0x85, 0xC9]);
    // jz .skip_copy (rel8 patched below)
    code.extend_from_slice(&[0x74, 0x00]);
    let jz_skip_pos = code.len() - 1;
    // mov rdi, [r11 + 0]  (dst_rsp)
    emit_mov_rm(code, RDI, R11, 0);
    // mov rsi, [r11 + 8]  (src_ptr)
    emit_mov_rm(code, RSI, R11, 8);
    // mov rsp, rdi        (switch rsp to dst_rsp — zero stack touches during rep movsb!)
    emit_mov_rr(code, RSP, RDI);
    // cld ; rep movsb
    code.extend_from_slice(&[0xFC, 0xF3, 0xA4]);
    let skip_copy_off = code.len();
    code[jz_skip_pos] = (skip_copy_off - (jz_skip_pos + 1)) as u8;

    // Restore Win64 callee-saved XMM6..XMM15 when returning into a hosted Win64 Rust/Flisp frame.
    if restore_xmm {
        for i in 0..10u8 {
            emit_movdqu_rm(code, 6 + i, R11, 112 + i32::from(i) * 16);
        }
    }

    // Restore all callee-saved registers & rsp, load return_val into rax, jump to regs.rip!
    emit_mov_rm(code, RBX, R11, 32);
    emit_mov_rm(code, RBP, R11, 40);
    emit_mov_rm(code, RDI, R11, 48);
    emit_mov_rm(code, RSI, R11, 56);
    emit_mov_rm(code, R12, R11, 64);
    emit_mov_rm(code, R13, R11, 72);
    emit_mov_rm(code, R14, R11, 80);
    emit_mov_rm(code, R15, R11, 88);
    emit_mov_rm(code, RSP, R11, 96);
    emit_mov_rm(code, RAX, R11, 24);
    // jmp qword ptr [r11 + 104]   (41 FF 63 68)
    code.extend_from_slice(&[0x41, 0xFF, 0x63, 104]);
}

/// Emit all native x86-64 control-transfer trampolines directly into `code`.
/// Implements zero-cost native `try`/`raise` unwinding and true multi-shot delimited `call/cc`
/// stack-segment capture & restoration on both Win64 and SysV x86-64!
pub(crate) fn emit_x86_64_trampolines(
    code: &mut Vec<u8>,
    fixups: &mut Vec<RuntimeFixup>,
    cc: CallingConv,
    standalone_symbols: Option<&RuntimeSymbols>,
    hosted_runtime: bool,
) -> TrampolineOffsets {
    let mut off = TrampolineOffsets::default();
    let arg_regs = cc.arg_regs();
    let (a0, a1, a2, a3) = (arg_regs[0], arg_regs[1], arg_regs[2], arg_regs[3]);

    let align16 = |buf: &mut Vec<u8>| {
        while buf.len() % 16 != 0 {
            buf.push(0x90);
        }
    };

    let mut call_runtime = |code: &mut Vec<u8>, helper| {
        emit_runtime_call(code, fixups, standalone_symbols, helper);
    };

    let save_xmm = hosted_runtime && cc == CallingConv::Win64;

    // -----------------------------------------------------------------------
    // 1. `longjmp_or_restore`: expects `r11 = *const RestorePlan`
    //    RestorePlan layout:
    //      +0:  dst_rsp
    //      +8:  src_ptr
    //      +16: copy_len
    //      +24: return_val
    //      +32..+112: SavedRegs { rbx, rbp, rdi, rsi, r12, r13, r14, r15, rsp, rip }
    //      (+112..+272: Win64 hosted XMM6..XMM15)
    // -----------------------------------------------------------------------
    align16(code);
    off.longjmp_or_restore = code.len();
    emit_x86_64_restore_with_xmm(code, save_xmm);

    // -----------------------------------------------------------------------
    // 1b. `exec_restore(plan_ptr: a0) -> !`: C-callable entry to `longjmp_or_restore`
    // -----------------------------------------------------------------------
    align16(code);
    off.exec_restore = code.len();
    emit_mov_rr(code, R11, a0);
    emit_jmp_rel32(code, off.longjmp_or_restore);

    // -----------------------------------------------------------------------
    // 2. `invoke_cont(cont_ptr: a0, val: a1) -> !`
    //    Closure-compatible entry point stored at `[cont + 8]`!
    // -----------------------------------------------------------------------
    align16(code);
    off.invoke_cont = code.len();
    // Prologue: push rbp; mov rbp, rsp; sub rsp, 32 (16B aligned + 32B Win64 shadow!)
    code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 32]);
    // a0 = cont_ptr, a1 = val already in place! Call rt_cont_prepare_invoke(a0, a1) -> *const RestorePlan
    call_runtime(code, RuntimeHelper::ContPrepareInvoke);
    // r11 = rax (RestorePlan pointer); jump directly to longjmp_or_restore!
    emit_mov_rr(code, R11, RAX);
    emit_jmp_rel32(code, off.longjmp_or_restore);

    // -----------------------------------------------------------------------
    // 3. `raise(boxed_err: a0) -> !`
    // -----------------------------------------------------------------------
    align16(code);
    off.raise = code.len();
    code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 32]);
    call_runtime(code, RuntimeHelper::Raise);
    emit_mov_rr(code, R11, RAX);
    emit_jmp_rel32(code, off.longjmp_or_restore);

    // -----------------------------------------------------------------------
    // 4. `raise_trap(trap_code: a0, detail: a1, context: a2) -> !`
    // -----------------------------------------------------------------------
    align16(code);
    off.raise_trap = code.len();
    code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x48, 0x83, 0xEC, 32]);
    call_runtime(code, RuntimeHelper::RaiseTrap);
    emit_mov_rr(code, R11, RAX);
    emit_jmp_rel32(code, off.longjmp_or_restore);

    // -----------------------------------------------------------------------
    // 5. `with_delimiter(body_closure: a0) -> u64`
    //    Pushes delimiter watermark at `rsp` (strictly below our own frame!),
    //    calls `body_closure()`, pops delimiter on return!
    // -----------------------------------------------------------------------
    align16(code);
    off.with_delimiter = code.len();
    // push rbp; mov rbp, rsp; push r12; push r13; sub rsp, 32  (16B aligned + 32B shadow!)
    code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 32]);
    emit_mov_rr(code, R12, a0); // r12 = body_closure
    // Call rt_delim_push(delim_rsp = rsp)
    emit_mov_rr(code, a0, RSP);
    call_runtime(code, RuntimeHelper::DelimPush);
    emit_mov_rr(code, R13, RAX); // r13 = delim_id
    // Call body_closure(): a0 = r12, call [r12 + 16]
    emit_mov_rr(code, a0, R12);
    emit_mov_rm(code, RAX, R12, 16);
    code.extend_from_slice(&[0xFF, 0xD0]); // call rax
    // Save return value in r12, pop delimiter r13
    emit_mov_rr(code, R12, RAX);
    emit_mov_rr(code, a0, R13);
    call_runtime(code, RuntimeHelper::DelimPop);
    emit_mov_rr(code, RAX, R12);
    // add rsp, 32; pop r13; pop r12; pop rbp; ret
    code.extend_from_slice(&[0x48, 0x83, 0xC4, 32, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0xC3]);

    // -----------------------------------------------------------------------
    // 6. `call_cc(receiver_closure: a0 [, allocation_site: a1]) -> u64`
    //    Captures caller's exact `SavedRegs` (including caller's `rbp`, `r12`, `rsp+8`, `[rsp]`)
    //    and raw stack slice `[rsp+8 .. delim_rsp)`, then calls `receiver_closure(cont)`!
    // -----------------------------------------------------------------------
    align16(code);
    off.call_cc = code.len();
    // Before pushing anything:
    //   r10 = [rsp]      (caller's return address `saved_rip`)
    //   r11 = rsp + 8    (caller's `saved_rsp`)
    emit_mov_rm(code, R10, RSP, 0);
    // lea r11, [rsp + 8]  (4C 8D 5C 24 08)
    code.extend_from_slice(&[0x4C, 0x8D, 0x5C, 0x24, 0x08]);
    // push rbp; mov rbp, rsp; push r12; sub rsp, frame_sub (16B aligned! [rbp-16]=receiver_slot, SavedRegs below it, 32B shadow at [rsp..rsp+32])
    let cc_frame_sub: u32 = if save_xmm { 280 } else { 120 };
    let cc_saved_off: i32 = if save_xmm { -256 } else { -96 };
    code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x41, 0x54]);
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&cc_frame_sub.to_le_bytes());
    emit_mov_mr(code, RBP, -16, a0); // save receiver_closure at [rbp - 16] so rt_callcc_capture can GC-root & update it!

    // Populate SavedRegs at [rbp + cc_saved_off]:
    emit_mov_mr(code, RBP, cc_saved_off, RBX);       // +0: rbx
    emit_mov_rm(code, RAX, RBP, 0);                  // caller's original rbp
    emit_mov_mr(code, RBP, cc_saved_off + 8, RAX);   // +8: rbp
    emit_mov_mr(code, RBP, cc_saved_off + 16, RDI);  // +16: rdi
    emit_mov_mr(code, RBP, cc_saved_off + 24, RSI);  // +24: rsi
    emit_mov_rm(code, RAX, RBP, -8);                 // caller's original r12 (pushed right after rbp!)
    emit_mov_mr(code, RBP, cc_saved_off + 32, RAX);  // +32: r12
    emit_mov_mr(code, RBP, cc_saved_off + 40, R13);  // +40: r13
    emit_mov_mr(code, RBP, cc_saved_off + 48, R14);  // +48: r14
    emit_mov_mr(code, RBP, cc_saved_off + 56, R15);  // +56: r15
    emit_mov_mr(code, RBP, cc_saved_off + 64, R11);  // +64: saved_rsp
    emit_mov_mr(code, RBP, cc_saved_off + 72, R10);  // +72: saved_rip
    if save_xmm {
        for i in 0..10u8 {
            emit_movdqu_mr(code, RBP, cc_saved_off + 80 + i32::from(i) * 16, 6 + i);
        }
    }

    // The hosted runtime already has saved_rsp in SavedRegs, so forward the
    // caller's allocation site unchanged in a1. Standalone keeps its own ABI.
    emit_lea_rbp(code, a0, cc_saved_off);
    if !hosted_runtime {
        emit_mov_rr(code, a1, R11);
    }
    emit_lea_rip_rel(code, a2, off.invoke_cont);
    emit_lea_rbp(code, a3, -16);
    call_runtime(code, RuntimeHelper::CallccCapture);
    code.extend_from_slice(&[0xA8, 0x01]); // test al, 1
    code.extend_from_slice(&[0x74, 0x09]); // jz .ok
    let jz_ok_pos = code.len() - 1;
    code.extend_from_slice(&[0x48, 0x83, 0xE0, 0xFE]); // and rax, -2
    emit_mov_rr(code, R11, RAX);
    emit_jmp_rel32(code, off.longjmp_or_restore);
    let ok_off = code.len();
    code[jz_ok_pos] = (ok_off - (jz_ok_pos + 1)) as u8;

    // Reload GC-updated receiver_closure from [rbp - 16] into r12, then call receiver_closure(cont_handle)!
    emit_mov_rm(code, R12, RBP, -16);
    emit_mov_rr(code, a1, RAX);
    emit_mov_rr(code, a0, R12);
    emit_mov_rm(code, RAX, R12, 16);
    code.extend_from_slice(&[0xFF, 0xD0]); // call rax
    // Normal return from receiver_closure:
    code.extend_from_slice(&[0x48, 0x81, 0xC4]);
    code.extend_from_slice(&cc_frame_sub.to_le_bytes());
    code.extend_from_slice(&[0x41, 0x5C, 0x5D, 0xC3]);

    // -----------------------------------------------------------------------
    // 7. `try_enter(body_closure: a0, handler_closure: a1, expected_tag: a2) -> u64`
    // -----------------------------------------------------------------------
    align16(code);
    off.try_enter = code.len();
    // push rbp; mov rbp, rsp; push r12; push r13; sub rsp, try_frame_sub (16B aligned!)
    let try_frame_sub: u32 = if save_xmm { 288 } else { 128 };
    let try_saved_off: i32 = if save_xmm { -272 } else { -112 };
    code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x41, 0x54, 0x41, 0x55]);
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&try_frame_sub.to_le_bytes());
    emit_mov_rr(code, R12, a0); // r12 = body_closure
    emit_mov_rr(code, R13, a1); // r13 = handler_closure

    // Save current regs (with r12/r13 ALREADY set, rsp/rbp at THIS frame!) for catch landing pad:
    emit_mov_mr(code, RBP, try_saved_off, RBX);      // +0
    emit_mov_mr(code, RBP, try_saved_off + 8, RBP);  // +8
    emit_mov_mr(code, RBP, try_saved_off + 16, RDI); // +16
    emit_mov_mr(code, RBP, try_saved_off + 24, RSI); // +24
    emit_mov_mr(code, RBP, try_saved_off + 32, R12); // +32
    emit_mov_mr(code, RBP, try_saved_off + 40, R13); // +40
    emit_mov_mr(code, RBP, try_saved_off + 48, R14); // +48
    emit_mov_mr(code, RBP, try_saved_off + 56, R15); // +56
    emit_mov_mr(code, RBP, try_saved_off + 64, RSP); // +64
    if save_xmm {
        for i in 0..10u8 {
            emit_movdqu_mr(code, RBP, try_saved_off + 80 + i32::from(i) * 16, 6 + i);
        }
    }
    // +72 (rip) filled via a1 = lea [rip + catch_pad]; pass handler_closure in a2 so rt.handlers GC-roots it!
    emit_lea_rbp(code, a0, try_saved_off);
    let catch_lea_patch = emit_lea_rip_patchable(code, a1);
    emit_mov_rr(code, a3, a2); // zero catches Any; nonzero selects a concrete type
    emit_mov_rr(code, a2, R13);
    call_runtime(code, RuntimeHelper::TryPush);

    // Call body_closure(): a0 = r12, call [r12 + 16]
    emit_mov_rr(code, a0, R12);
    emit_mov_rm(code, RAX, R12, 16);
    code.extend_from_slice(&[0xFF, 0xD0]);
    // Normal return: save result in r12, pop handler, return r12
    emit_mov_rr(code, R12, RAX);
    call_runtime(code, RuntimeHelper::TryPop);
    emit_mov_rr(code, RAX, R12);
    // jmp .try_done
    code.push(0xE9);
    let try_done_patch = code.len();
    code.extend_from_slice(&0i32.to_le_bytes());

    // .catch_pad: rax holds the boxed Any or the already-checked native payload.
    let catch_pad_off = code.len();
    patch_rel32(code, catch_lea_patch, catch_pad_off);
    emit_mov_rr(code, a1, RAX);
    emit_mov_rr(code, a0, R13);
    emit_mov_rm(code, RAX, R13, 16);
    code.extend_from_slice(&[0xFF, 0xD0]);

    let try_done_off = code.len();
    patch_rel32(code, try_done_patch, try_done_off);
    code.extend_from_slice(&[0x48, 0x81, 0xC4]);
    code.extend_from_slice(&try_frame_sub.to_le_bytes());
    code.extend_from_slice(&[0x41, 0x5D, 0x41, 0x5C, 0x5D, 0xC3]);

    // -----------------------------------------------------------------------
    // 8. `top_level_call(fn_ptr: a0, arg0: a1, arg1: a2) -> u64`
    //    Safely wraps Rust -> native Flisp entry so uncaught exceptions / traps
    //    return cleanly to Rust instead of crashing!
    // -----------------------------------------------------------------------
    align16(code);
    off.top_level_call = code.len();
    // push rbp; mov rbp, rsp; push r12; push r13; push r14; push r15; sub rsp, top_frame_sub (16B aligned!)
    let top_frame_sub: u32 = if save_xmm { 288 } else { 128 };
    let top_saved_off: i32 = if save_xmm { -280 } else { -120 };
    code.extend_from_slice(&[0x55, 0x48, 0x89, 0xE5, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    code.extend_from_slice(&[0x48, 0x81, 0xEC]);
    code.extend_from_slice(&top_frame_sub.to_le_bytes());
    emit_mov_rr(code, R12, a0); // fn_ptr
    emit_mov_rr(code, R13, a1); // arg0
    emit_mov_rr(code, R14, a2); // arg1

    // Save SavedRegs at [rbp + top_saved_off] (below 4 pushed regs at -8..-32)
    emit_mov_mr(code, RBP, top_saved_off, RBX);
    emit_mov_mr(code, RBP, top_saved_off + 8, RBP);
    emit_mov_mr(code, RBP, top_saved_off + 16, RDI);
    emit_mov_mr(code, RBP, top_saved_off + 24, RSI);
    emit_mov_mr(code, RBP, top_saved_off + 32, R12);
    emit_mov_mr(code, RBP, top_saved_off + 40, R13);
    emit_mov_mr(code, RBP, top_saved_off + 48, R14);
    emit_mov_mr(code, RBP, top_saved_off + 56, R15);
    emit_mov_mr(code, RBP, top_saved_off + 64, RSP);
    if save_xmm {
        for i in 0..10u8 {
            emit_movdqu_mr(code, RBP, top_saved_off + 80 + i32::from(i) * 16, 6 + i);
        }
    }

    emit_lea_rbp(code, a0, top_saved_off);
    let top_catch_patch = emit_lea_rip_patchable(code, a1);
    code.extend_from_slice(&[0x4D, 0x31, 0xC0]); // xor r8, r8 (handler_closure = null for top_level_call)
    if a2 != crate::x86_64::R8 {
        emit_mov_rr(code, a2, crate::x86_64::R8);
    }
    emit_mov_rr(code, a3, a2); // the host guard catches every error
    call_runtime(code, RuntimeHelper::TryPush);

    // Push root delimiter covering the entire top-level call!
    emit_mov_rr(code, a0, RSP);
    call_runtime(code, RuntimeHelper::DelimPush);
    emit_mov_rr(code, R15, RAX); // root delim_id

    // Call fn_ptr(arg0, arg1)
    emit_mov_rr(code, a0, R13);
    emit_mov_rr(code, a1, R14);
    code.extend_from_slice(&[0x41, 0xFF, 0xD4]); // call r12

    // Normal return: save rax in r12, pop root delim & top handler
    emit_mov_rr(code, R12, RAX);
    emit_mov_rr(code, a0, R15);
    call_runtime(code, RuntimeHelper::DelimPop);
    call_runtime(code, RuntimeHelper::TryPop);
    emit_mov_rr(code, RAX, R12);
    code.push(0xE9);
    let top_done_patch = code.len();
    code.extend_from_slice(&0i32.to_le_bytes());

    // .top_catch_pad: uncaught raise reached top-level!
    let top_catch_off = code.len();
    patch_rel32(code, top_catch_patch, top_catch_off);
    emit_mov_rr(code, a0, RAX);
    call_runtime(code, RuntimeHelper::SetTopError);
    // return 0
    code.extend_from_slice(&[0x31, 0xC0]);

    let top_done_off = code.len();
    patch_rel32(code, top_done_patch, top_done_off);
    code.extend_from_slice(&[0x48, 0x81, 0xC4]);
    code.extend_from_slice(&top_frame_sub.to_le_bytes());
    code.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0xC3]);

    off
}

// ---- Minimal local x86-64 encoders for trampolines ----

fn emit_rex(code: &mut Vec<u8>, w: bool, reg: u8, rm: u8) {
    let mut rex = 0x40u8;
    if w {
        rex |= 0x08;
    }
    if reg >= 8 {
        rex |= 0x04;
    }
    if rm >= 8 {
        rex |= 0x01;
    }
    if rex != 0x40 {
        code.push(rex);
    }
}

fn emit_mov_rr(code: &mut Vec<u8>, dst: u8, src: u8) {
    if dst == src {
        return;
    }
    emit_rex(code, true, src, dst);
    code.extend_from_slice(&[0x89, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

fn emit_mov_rm(code: &mut Vec<u8>, dst: u8, base: u8, disp: i32) {
    emit_rex(code, true, dst, base);
    code.push(0x8B);
    emit_modrm_disp(code, dst & 7, base, disp);
}

fn emit_mov_mr(code: &mut Vec<u8>, base: u8, disp: i32, src: u8) {
    emit_rex(code, true, src, base);
    code.push(0x89);
    emit_modrm_disp(code, src & 7, base, disp);
}

fn emit_movdqu_mr(code: &mut Vec<u8>, base: u8, disp: i32, xmm: u8) {
    code.push(0xF3);
    emit_rex(code, false, xmm, base);
    code.extend_from_slice(&[0x0F, 0x7F]);
    emit_modrm_disp(code, xmm & 7, base, disp);
}

fn emit_movdqu_rm(code: &mut Vec<u8>, xmm: u8, base: u8, disp: i32) {
    code.push(0xF3);
    emit_rex(code, false, xmm, base);
    code.extend_from_slice(&[0x0F, 0x6F]);
    emit_modrm_disp(code, xmm & 7, base, disp);
}

fn emit_lea_rbp(code: &mut Vec<u8>, dst: u8, disp: i32) {
    emit_rex(code, true, dst, RBP);
    code.push(0x8D);
    emit_modrm_disp(code, dst & 7, RBP, disp);
}

fn emit_modrm_disp(code: &mut Vec<u8>, reg_field: u8, base: u8, disp: i32) {
    let rm = base & 7;
    if disp == 0 && rm != 5 {
        code.push((reg_field << 3) | rm);
        if rm == 4 {
            code.push(0x24);
        }
    } else if (-128..=127).contains(&disp) {
        code.push(0x40 | (reg_field << 3) | rm);
        if rm == 4 {
            code.push(0x24);
        }
        code.push(disp as i8 as u8);
    } else {
        code.push(0x80 | (reg_field << 3) | rm);
        if rm == 4 {
            code.push(0x24);
        }
        code.extend_from_slice(&disp.to_le_bytes());
    }
}

fn emit_jmp_rel32(code: &mut Vec<u8>, target: usize) {
    code.push(0xE9);
    let rel = (target as i64) - ((code.len() + 4) as i64);
    code.extend_from_slice(&(rel as i32).to_le_bytes());
}

fn emit_lea_rip_rel(code: &mut Vec<u8>, dst: u8, target: usize) {
    emit_rex(code, true, dst, 0);
    code.extend_from_slice(&[0x8D, ((dst & 7) << 3) | 0x05]);
    let rel = (target as i64) - ((code.len() + 4) as i64);
    code.extend_from_slice(&(rel as i32).to_le_bytes());
}

fn emit_lea_rip_patchable(code: &mut Vec<u8>, dst: u8) -> usize {
    emit_rex(code, true, dst, 0);
    code.extend_from_slice(&[0x8D, ((dst & 7) << 3) | 0x05]);
    let patch = code.len();
    code.extend_from_slice(&0i32.to_le_bytes());
    patch
}

fn patch_rel32(code: &mut [u8], patch_off: usize, target_off: usize) {
    let rel = (target_off as i64) - ((patch_off + 4) as i64);
    code[patch_off..patch_off + 4].copy_from_slice(&(rel as i32).to_le_bytes());
}
