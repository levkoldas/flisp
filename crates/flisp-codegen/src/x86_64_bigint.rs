//! Shared x86-64 arbitrary-precision `BigInt` runtime (used by both Windows PE32+ and Linux ELF64).
//!
//! Canonical object layout (16-byte aligned in Immix heap, 8-byte aligned in `.rodata`):
//!   - `[obj + 0]`:  `u64` header = `BIGINT_HEADER` (36, pointer-free for Immix GC!)
//!   - `[obj + 8]`:  `u32` limb count `len` (normalized: no trailing zero limbs; 0 has `len = 0`)
//!   - `[obj + 12]`: `u32` sign (`0` = non-negative, `1` = negative; always `0` when `len == 0`)
//!   - `[obj + 16 + 4*i]`: `u32` little-endian base-2^32 limbs
//!
//! Calling convention for all internal helpers in this module:
//!   - Args in `rdi, rsi, rdx, rcx`; result in `rax`.
//!   - Preserves `rbx, rbp, r12, r13, r14, r15` (and keeps RSP 16-byte aligned before calls).

use crate::linux_rt::{
    add_ri32, add_rr, call_local, cmp_ri32, cmp_rr, emit_jcc_rel32, emit_jmp_rel32, jmp_local,
    lea_rm, mov_mr, mov_ri64, mov_rm, mov_rr, patch_rel32, patch_rel32_here, rex, sub_rr,
    test_rr, xor_rr,
};
use crate::x86_64::{R8, R9, R10, R11, R12, R13, R14, R15, RAX, RBX, RCX, RDI, RDX, RSI, RSP};

pub(crate) const BIGINT_HEADER: u64 = 36;
const STRING_HEADER: u64 = 7;

/// Entry-point offsets (relative to runtime code buffer start) for x86-64 BigInt helpers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct X86BigIntRuntime {
    pub from_i64: usize,
    pub to_i64: usize,
    pub neg: usize,
    pub cmp: usize,
    pub add: usize,
    pub sub: usize,
    pub mul: usize,
    pub div_rem: usize,
    pub pow: usize,
    pub to_string: usize,
    pub hash: usize,
}

pub(crate) fn bigint_to_u32_limbs(b: &flisp_common::BigInt) -> (bool, Vec<u32>) {
    let mut limbs = Vec::with_capacity(b.limbs().len() * 2);
    for &w in b.limbs() {
        limbs.push(w as u32);
        limbs.push((w >> 32) as u32);
    }
    while limbs.last() == Some(&0) {
        limbs.pop();
    }
    let neg = b.is_negative() && !limbs.is_empty();
    (neg, limbs)
}

/// Append a canonical 8-byte aligned BigInt constant object to `.rodata`.
pub(crate) fn append_bigint_object(ro: &mut Vec<u8>, negative: bool, limbs: &[u32]) -> usize {
    let mut len = limbs.len();
    while len > 0 && limbs[len - 1] == 0 {
        len -= 1;
    }
    let sign: u32 = if negative && len > 0 { 1 } else { 0 };
    let offset = ro.len().next_multiple_of(8);
    ro.resize(offset, 0);
    ro.extend_from_slice(&BIGINT_HEADER.to_le_bytes());
    ro.extend_from_slice(&(len as u32).to_le_bytes());
    ro.extend_from_slice(&sign.to_le_bytes());
    for &limb in &limbs[..len] {
        ro.extend_from_slice(&limb.to_le_bytes());
    }
    offset
}

// ---- Local x86-64 dword / indexed limb helpers ----

fn align16(c: &mut Vec<u8>) {
    while c.len() % 16 != 0 {
        c.push(0x90);
    }
}

/// `mov dst32, dword [base + disp8]` (zero-extends to 64-bit `dst`).
fn mov_load_u32_disp(c: &mut Vec<u8>, dst: u8, base: u8, disp: i8) {
    rex(c, false, dst, base);
    if (base & 7) == 4 {
        c.extend_from_slice(&[0x8B, 0x44 | ((dst & 7) << 3), 0x24, disp as u8]);
    } else {
        c.extend_from_slice(&[0x8B, 0x40 | ((dst & 7) << 3) | (base & 7), disp as u8]);
    }
}

/// `mov dword [base + disp8], src32`.
fn mov_store_u32_disp(c: &mut Vec<u8>, base: u8, disp: i8, src: u8) {
    rex(c, false, src, base);
    if (base & 7) == 4 {
        c.extend_from_slice(&[0x89, 0x44 | ((src & 7) << 3), 0x24, disp as u8]);
    } else {
        c.extend_from_slice(&[0x89, 0x40 | ((src & 7) << 3) | (base & 7), disp as u8]);
    }
}

/// `mov dst32, dword [base + idx*4 + 16]` (zero-extends limb to 64-bit `dst`).
/// Requires `idx != RSP (4)`.
fn load_limb(c: &mut Vec<u8>, dst: u8, base: u8, idx: u8) {
    debug_assert_ne!(idx, RSP);
    let mut r = 0x40u8;
    if dst >= 8 { r |= 0x04; }
    if idx >= 8 { r |= 0x02; }
    if base >= 8 { r |= 0x01; }
    if r != 0x40 { c.push(r); }
    let modrm = 0x44 | ((dst & 7) << 3);
    let sib = (2 << 6) | ((idx & 7) << 3) | (base & 7);
    c.extend_from_slice(&[0x8B, modrm, sib, 16]);
}

/// `mov dword [base + idx*4 + 16], src32`.
/// Requires `idx != RSP (4)`.
fn store_limb(c: &mut Vec<u8>, base: u8, idx: u8, src: u8) {
    debug_assert_ne!(idx, RSP);
    let mut r = 0x40u8;
    if src >= 8 { r |= 0x04; }
    if idx >= 8 { r |= 0x02; }
    if base >= 8 { r |= 0x01; }
    if r != 0x40 { c.push(r); }
    let modrm = 0x44 | ((src & 7) << 3);
    let sib = (2 << 6) | ((idx & 7) << 3) | (base & 7);
    c.extend_from_slice(&[0x89, modrm, sib, 16]);
}

fn shl_ri8(c: &mut Vec<u8>, reg: u8, shift: u8) {
    rex(c, true, 0, reg);
    c.extend_from_slice(&[0xC1, 0xE0 | (reg & 7), shift]);
}

fn shr_ri8(c: &mut Vec<u8>, reg: u8, shift: u8) {
    rex(c, true, 0, reg);
    c.extend_from_slice(&[0xC1, 0xE8 | (reg & 7), shift]);
}

fn sar_ri8(c: &mut Vec<u8>, reg: u8, shift: u8) {
    rex(c, true, 0, reg);
    c.extend_from_slice(&[0xC1, 0xF8 | (reg & 7), shift]);
}

fn imul_rr(c: &mut Vec<u8>, dst: u8, src: u8) {
    rex(c, true, dst, src);
    c.extend_from_slice(&[0x0F, 0xAF, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
}

fn or_rr(c: &mut Vec<u8>, dst: u8, src: u8) {
    rex(c, true, src, dst);
    c.extend_from_slice(&[0x09, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

fn and_rr(c: &mut Vec<u8>, dst: u8, src: u8) {
    rex(c, true, src, dst);
    c.extend_from_slice(&[0x21, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
}

/// Emit the complete arbitrary-precision x86-64 BigInt runtime into `c`.
///
/// - `alloc_rdi_off`: allocates `rdi` zeroed bytes -> `rax` (preserves callee-saved regs).
/// - `raise_div_zero_off`, `raise_rem_zero_off`, `raise_range_off`: never-returning error hooks.
pub(crate) fn emit_x86_64_bigint_runtime(
    c: &mut Vec<u8>,
    alloc_rdi_off: usize,
    raise_div_zero_off: usize,
    raise_rem_zero_off: usize,
    raise_range_off: usize,
) -> X86BigIntRuntime {
    // -------------------------------------------------------------------------
    // Helper 0: `bi_alloc(len: rdi, sign: rsi) -> rax`
    // Allocates `16 + len * 4` bytes, initializes header=36, len, sign.
    // Preserves rbx, rbp, r12..r15.
    // -------------------------------------------------------------------------
    align16(c);
    let bi_alloc_off = c.len();
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 8]); // push r12, r13; sub rsp, 8
    mov_rr(c, R12, RDI); // len
    mov_rr(c, R13, RSI); // sign
    shl_ri8(c, RDI, 2);
    add_ri32(c, RDI, 16);
    call_local(c, alloc_rdi_off);
    mov_ri64(c, RCX, BIGINT_HEADER as i64);
    mov_mr(c, RAX, 0, RCX);
    mov_store_u32_disp(c, RAX, 8, R12);
    mov_store_u32_disp(c, RAX, 12, R13);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 8, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    // -------------------------------------------------------------------------
    // Helper 1: `bi_normalize(obj: rdi) -> rax` (in-place strip trailing zeros; len==0 => sign=0)
    // -------------------------------------------------------------------------
    align16(c);
    let bi_norm_off = c.len();
    mov_rr(c, RAX, RDI);
    mov_load_u32_disp(c, RCX, RAX, 8); // len
    let n_loop = c.len();
    test_rr(c, RCX, RCX);
    let n_zero = emit_jcc_rel32(c, 0x84);
    lea_rm(c, RDX, RCX, -1);
    load_limb(c, R8, RAX, RDX);
    test_rr(c, R8, R8);
    let n_done = emit_jcc_rel32(c, 0x85);
    mov_rr(c, RCX, RDX);
    jmp_local(c, n_loop);
    patch_rel32_here(c, n_zero);
    xor_rr(c, RDX, RDX);
    mov_store_u32_disp(c, RAX, 12, RDX); // sign = 0 when len == 0
    patch_rel32_here(c, n_done);
    mov_store_u32_disp(c, RAX, 8, RCX);
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 2. `bi_from_i64(val: rdi) -> rax`
    // -------------------------------------------------------------------------
    align16(c);
    let from_i64 = c.len();
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 8]);
    test_rr(c, RDI, RDI);
    let fi_nonzero = emit_jcc_rel32(c, 0x85);
    xor_rr(c, RDI, RDI);
    xor_rr(c, RSI, RSI);
    call_local(c, bi_alloc_off);
    let fi_ret = emit_jmp_rel32(c);
    patch_rel32_here(c, fi_nonzero);
    xor_rr(c, R13, R13); // sign = 0
    mov_rr(c, R12, RDI); // mag
    test_rr(c, R12, R12);
    let fi_pos = emit_jcc_rel32(c, 0x89); // jns
    mov_ri64(c, R13, 1);
    c.extend_from_slice(&[0x49, 0xF7, 0xDC]); // neg r12 (handles i64::MIN cleanly!)
    patch_rel32_here(c, fi_pos);
    mov_rr(c, RAX, R12);
    shr_ri8(c, RAX, 32);
    mov_ri64(c, RDI, 1);
    test_rr(c, RAX, RAX);
    let fi_one = emit_jcc_rel32(c, 0x84);
    mov_ri64(c, RDI, 2);
    patch_rel32_here(c, fi_one);
    mov_rr(c, RSI, R13);
    call_local(c, bi_alloc_off);
    mov_store_u32_disp(c, RAX, 16, R12);
    shr_ri8(c, R12, 32);
    test_rr(c, R12, R12);
    let fi_done = emit_jcc_rel32(c, 0x84);
    mov_store_u32_disp(c, RAX, 20, R12);
    patch_rel32_here(c, fi_done);
    patch_rel32_here(c, fi_ret);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 8, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    // -------------------------------------------------------------------------
    // 3. `bi_to_i64(b: rdi) -> rax` (calls raise_range_off on overflow)
    // -------------------------------------------------------------------------
    align16(c);
    let to_i64 = c.len();
    mov_load_u32_disp(c, RCX, RDI, 8); // len
    test_rr(c, RCX, RCX);
    let ti_nz = emit_jcc_rel32(c, 0x85);
    xor_rr(c, RAX, RAX);
    c.push(0xC3);
    patch_rel32_here(c, ti_nz);
    cmp_ri32(c, RCX, 2);
    let ti_oob1 = emit_jcc_rel32(c, 0x87); // ja
    mov_load_u32_disp(c, RAX, RDI, 16); // lo
    cmp_ri32(c, RCX, 2);
    let ti_one = emit_jcc_rel32(c, 0x85);
    mov_load_u32_disp(c, RDX, RDI, 20); // hi
    shl_ri8(c, RDX, 32);
    or_rr(c, RAX, RDX);
    patch_rel32_here(c, ti_one);
    mov_load_u32_disp(c, R8, RDI, 12); // sign
    test_rr(c, R8, R8);
    let ti_neg = emit_jcc_rel32(c, 0x85);
    mov_ri64(c, RDX, i64::MAX);
    cmp_rr(c, RAX, RDX);
    let ti_oob2 = emit_jcc_rel32(c, 0x87); // ja
    c.push(0xC3);
    patch_rel32_here(c, ti_neg);
    mov_ri64(c, RDX, i64::MIN);
    cmp_rr(c, RAX, RDX);
    let ti_oob3 = emit_jcc_rel32(c, 0x87); // ja (unsigned > 0x8000_0000_0000_0000)
    c.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
    c.push(0xC3);
    for j in [ti_oob1, ti_oob2, ti_oob3] {
        patch_rel32(c, j, raise_range_off);
    }

    // -------------------------------------------------------------------------
    // 4. `bi_neg(a: rdi) -> rax`
    // -------------------------------------------------------------------------
    align16(c);
    let neg = c.len();
    mov_load_u32_disp(c, RCX, RDI, 8);
    test_rr(c, RCX, RCX);
    let ng_nz = emit_jcc_rel32(c, 0x85);
    mov_rr(c, RAX, RDI);
    c.push(0xC3);
    patch_rel32_here(c, ng_nz);
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x48, 0x83, 0xEC, 8]);
    mov_rr(c, R12, RDI); // a
    mov_rr(c, R13, RCX); // len
    mov_load_u32_disp(c, RSI, R12, 12);
    c.extend_from_slice(&[0x48, 0x83, 0xF6, 1]); // xor rsi, 1
    mov_rr(c, RDI, R13);
    call_local(c, bi_alloc_off);
    lea_rm(c, RDI, RAX, 16);
    lea_rm(c, RSI, R12, 16);
    mov_rr(c, RCX, R13);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA5]); // cld; rep movsd
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 8, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    // -------------------------------------------------------------------------
    // 5. `bi_cmp_abs(a: rdi, b: rsi) -> rax (-1, 0, +1)` & `bi_cmp(a: rdi, b: rsi) -> rax`
    // -------------------------------------------------------------------------
    align16(c);
    let cmp_abs_off = c.len();
    mov_load_u32_disp(c, R8, RDI, 8);
    mov_load_u32_disp(c, R9, RSI, 8);
    cmp_rr(c, R8, R9);
    let ca_lt = emit_jcc_rel32(c, 0x82); // jb
    let ca_gt = emit_jcc_rel32(c, 0x87); // ja
    mov_rr(c, RCX, R8);
    let ca_loop = c.len();
    test_rr(c, RCX, RCX);
    let ca_eq = emit_jcc_rel32(c, 0x84);
    add_ri32(c, RCX, -1);
    load_limb(c, R10, RDI, RCX);
    load_limb(c, R11, RSI, RCX);
    cmp_rr(c, R10, R11);
    let ca_l2 = emit_jcc_rel32(c, 0x82);
    let ca_g2 = emit_jcc_rel32(c, 0x87);
    jmp_local(c, ca_loop);
    patch_rel32_here(c, ca_eq);
    xor_rr(c, RAX, RAX);
    c.push(0xC3);
    patch_rel32_here(c, ca_lt);
    patch_rel32_here(c, ca_l2);
    mov_ri64(c, RAX, -1);
    c.push(0xC3);
    patch_rel32_here(c, ca_gt);
    patch_rel32_here(c, ca_g2);
    mov_ri64(c, RAX, 1);
    c.push(0xC3);

    align16(c);
    let cmp = c.len();
    mov_load_u32_disp(c, R8, RDI, 12); // sa
    mov_load_u32_disp(c, R9, RSI, 12); // sb
    cmp_rr(c, R8, R9);
    let cm_same = emit_jcc_rel32(c, 0x84);
    test_rr(c, R8, R8);
    let cm_pos = emit_jcc_rel32(c, 0x84);
    mov_ri64(c, RAX, -1);
    c.push(0xC3);
    patch_rel32_here(c, cm_pos);
    mov_ri64(c, RAX, 1);
    c.push(0xC3);
    patch_rel32_here(c, cm_same);
    // Tail-save r8 (sign) across cmp_abs
    c.extend_from_slice(&[0x41, 0x50]); // push r8
    call_local(c, cmp_abs_off);
    c.extend_from_slice(&[0x41, 0x58]); // pop r8
    test_rr(c, R8, R8);
    let cm_ret = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x48, 0xF7, 0xD8]); // neg rax
    patch_rel32_here(c, cm_ret);
    c.push(0xC3);

    // -------------------------------------------------------------------------
    // 6. `bi_add_abs(a: rdi, b: rsi, sign: rdx) -> rax`
    // -------------------------------------------------------------------------
    align16(c);
    let add_abs_off = c.len();
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]); // 5 pushes -> aligned
    mov_rr(c, R12, RDI); // a
    mov_rr(c, R13, RSI); // b
    mov_load_u32_disp(c, R14, R12, 8); // la
    mov_load_u32_disp(c, R15, R13, 8); // lb
    mov_rr(c, RBX, R14);
    cmp_rr(c, R14, R15);
    let aa_keep = emit_jcc_rel32(c, 0x83); // jae
    mov_rr(c, RBX, R15); // maxl
    patch_rel32_here(c, aa_keep);
    lea_rm(c, RDI, RBX, 1);
    mov_rr(c, RSI, RDX); // sign
    call_local(c, bi_alloc_off);
    // Loop i = 0 .. maxl-1 with carry in r9
    xor_rr(c, RCX, RCX);
    xor_rr(c, R9, R9);
    let aa_loop = c.len();
    cmp_rr(c, RCX, RBX);
    let aa_done = emit_jcc_rel32(c, 0x83);
    mov_rr(c, R8, R9); // sum = carry
    cmp_rr(c, RCX, R14);
    let aa_no_a = emit_jcc_rel32(c, 0x83);
    load_limb(c, R10, R12, RCX);
    add_rr(c, R8, R10);
    patch_rel32_here(c, aa_no_a);
    cmp_rr(c, RCX, R15);
    let aa_no_b = emit_jcc_rel32(c, 0x83);
    load_limb(c, R10, R13, RCX);
    add_rr(c, R8, R10);
    patch_rel32_here(c, aa_no_b);
    store_limb(c, RAX, RCX, R8);
    mov_rr(c, R9, R8);
    shr_ri8(c, R9, 32);
    add_ri32(c, RCX, 1);
    jmp_local(c, aa_loop);
    patch_rel32_here(c, aa_done);
    store_limb(c, RAX, RBX, R9);
    mov_rr(c, RDI, RAX);
    call_local(c, bi_norm_off);
    c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // -------------------------------------------------------------------------
    // 7. `bi_sub_abs(a: rdi, b: rsi, sign: rdx) -> rax` (assumes |a| >= |b|)
    // -------------------------------------------------------------------------
    align16(c);
    let sub_abs_off = c.len();
    c.extend_from_slice(&[0x53, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57]);
    mov_rr(c, R12, RDI); // a
    mov_rr(c, R13, RSI); // b
    mov_load_u32_disp(c, R14, R12, 8); // la
    mov_load_u32_disp(c, R15, R13, 8); // lb
    mov_rr(c, RDI, R14);
    mov_rr(c, RSI, RDX);
    call_local(c, bi_alloc_off);
    xor_rr(c, RCX, RCX);
    xor_rr(c, R9, R9); // borrow
    let sa_loop = c.len();
    cmp_rr(c, RCX, R14);
    let sa_done = emit_jcc_rel32(c, 0x83);
    load_limb(c, R8, R12, RCX);
    sub_rr(c, R8, R9);
    cmp_rr(c, RCX, R15);
    let sa_no_b = emit_jcc_rel32(c, 0x83);
    load_limb(c, R10, R13, RCX);
    sub_rr(c, R8, R10);
    patch_rel32_here(c, sa_no_b);
    store_limb(c, RAX, RCX, R8);
    mov_rr(c, R9, R8);
    shr_ri8(c, R9, 63); // borrow = sign bit
    add_ri32(c, RCX, 1);
    jmp_local(c, sa_loop);
    patch_rel32_here(c, sa_done);
    mov_rr(c, RDI, RAX);
    call_local(c, bi_norm_off);
    c.extend_from_slice(&[0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5B, 0xC3]);

    // -------------------------------------------------------------------------
    // 8. `bi_add(a: rdi, b: rsi) -> rax` & `bi_sub(a: rdi, b: rsi) -> rax`
    // -------------------------------------------------------------------------
    align16(c);
    let add = c.len();
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56]); // 3 pushes -> aligned
    mov_rr(c, R12, RDI);
    mov_rr(c, R13, RSI);
    mov_load_u32_disp(c, R14, R12, 12); // sa
    mov_load_u32_disp(c, R8, R13, 12); // sb
    cmp_rr(c, R14, R8);
    let ad_diff = emit_jcc_rel32(c, 0x85);
    mov_rr(c, RDX, R14);
    call_local(c, add_abs_off);
    let ad_ret1 = emit_jmp_rel32(c);
    patch_rel32_here(c, ad_diff);
    call_local(c, cmp_abs_off);
    test_rr(c, RAX, RAX);
    let ad_nz = emit_jcc_rel32(c, 0x85);
    xor_rr(c, RDI, RDI);
    xor_rr(c, RSI, RSI);
    call_local(c, bi_alloc_off);
    let ad_ret2 = emit_jmp_rel32(c);
    patch_rel32_here(c, ad_nz);
    let ad_blt = emit_jcc_rel32(c, 0x88); // js (|a| < |b|)
    mov_rr(c, RDI, R12);
    mov_rr(c, RSI, R13);
    mov_rr(c, RDX, R14);
    call_local(c, sub_abs_off);
    let ad_ret3 = emit_jmp_rel32(c);
    patch_rel32_here(c, ad_blt);
    mov_rr(c, RDI, R13);
    mov_rr(c, RSI, R12);
    mov_load_u32_disp(c, RDX, R13, 12);
    call_local(c, sub_abs_off);
    for j in [ad_ret1, ad_ret2, ad_ret3] {
        patch_rel32_here(c, j);
    }
    c.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    align16(c);
    let sub = c.len();
    c.extend_from_slice(&[0x41, 0x54]); // push r12 -> aligned
    mov_rr(c, R12, RDI);
    mov_rr(c, RDI, RSI);
    call_local(c, neg);
    mov_rr(c, RDI, R12);
    mov_rr(c, RSI, RAX);
    call_local(c, add);
    c.extend_from_slice(&[0x41, 0x5C, 0xC3]);

    // -------------------------------------------------------------------------
    // 9. `bi_mul(a: rdi, b: rsi) -> rax` (Adaptive Schoolbook + Karatsuba!)
    //    Helpers: `bi_slice(a: rdi, start: rsi, end: rdx) -> rax`,
    //             `bi_shift_add(dst: rdi, src: rsi, shift: rdx)`
    // -------------------------------------------------------------------------
    align16(c);
    let bi_slice_off = c.len();
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56]); // 3 pushes -> aligned
    mov_rr(c, R12, RDI); // src
    mov_rr(c, R13, RSI); // start
    mov_load_u32_disp(c, RAX, R12, 8); // len
    cmp_rr(c, RDX, RAX);
    let sl_ok = emit_jcc_rel32(c, 0x86); // jbe
    mov_rr(c, RDX, RAX);
    patch_rel32_here(c, sl_ok);
    cmp_rr(c, R13, RDX);
    let sl_nonempty = emit_jcc_rel32(c, 0x82); // jb
    xor_rr(c, RDI, RDI);
    xor_rr(c, RSI, RSI);
    call_local(c, bi_alloc_off);
    let sl_ret = emit_jmp_rel32(c);
    patch_rel32_here(c, sl_nonempty);
    mov_rr(c, R14, RDX);
    sub_rr(c, R14, R13); // count
    mov_rr(c, RDI, R14);
    xor_rr(c, RSI, RSI);
    call_local(c, bi_alloc_off);
    lea_rm(c, RDI, RAX, 16);
    mov_rr(c, RCX, R13);
    shl_ri8(c, RCX, 2);
    lea_rm(c, RSI, R12, 16);
    add_rr(c, RSI, RCX);
    mov_rr(c, RCX, R14);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA5]); // rep movsd
    mov_rr(c, RDI, RAX);
    call_local(c, bi_norm_off);
    patch_rel32_here(c, sl_ret);
    c.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    align16(c);
    let bi_shift_add_off = c.len();
    // (dst: rdi, src: rsi, shift: rdx)
    mov_load_u32_disp(c, R8, RSI, 8); // src_len
    xor_rr(c, RCX, RCX); // i = 0
    xor_rr(c, R9, R9); // carry = 0
    let sha_loop = c.len();
    cmp_rr(c, RCX, R8);
    let sha_carry = emit_jcc_rel32(c, 0x83);
    mov_rr(c, R10, RDX);
    add_rr(c, R10, RCX); // idx = shift + i
    load_limb(c, RAX, RDI, R10);
    load_limb(c, R11, RSI, RCX);
    add_rr(c, RAX, R11);
    add_rr(c, RAX, R9);
    store_limb(c, RDI, R10, RAX);
    mov_rr(c, R9, RAX);
    shr_ri8(c, R9, 32);
    add_ri32(c, RCX, 1);
    jmp_local(c, sha_loop);
    patch_rel32_here(c, sha_carry);
    mov_rr(c, R10, RDX);
    add_rr(c, R10, R8);
    let sha_cloop = c.len();
    test_rr(c, R9, R9);
    let sha_done = emit_jcc_rel32(c, 0x84);
    load_limb(c, RAX, RDI, R10);
    add_rr(c, RAX, R9);
    store_limb(c, RDI, R10, RAX);
    mov_rr(c, R9, RAX);
    shr_ri8(c, R9, 32);
    add_ri32(c, R10, 1);
    jmp_local(c, sha_cloop);
    patch_rel32_here(c, sha_done);
    c.push(0xC3);

    align16(c);
    let mul = c.len();
    // Prologue: push rbx, rbp, r12, r13, r14, r15 (6 pushes -> RSP%16==8); sub rsp, 72 -> RSP%16==0
    // Stack slots: [rsp+0]=a0, [rsp+8]=a1, [rsp+16]=b0, [rsp+24]=b1, [rsp+32]=z0, [rsp+40]=z2, [rsp+48]=m, [rsp+56]=res_sign
    c.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 72]);
    mov_rr(c, R12, RDI); // a
    mov_rr(c, R13, RSI); // b
    mov_load_u32_disp(c, R14, R12, 8); // la
    mov_load_u32_disp(c, R15, R13, 8); // lb
    mov_load_u32_disp(c, RAX, R12, 12);
    mov_load_u32_disp(c, RDX, R13, 12);
    c.extend_from_slice(&[0x48, 0x31, 0xD0]); // xor rax, rdx
    mov_mr(c, RSP, 56, RAX); // res_sign
    test_rr(c, R14, R14);
    let mu_zero1 = emit_jcc_rel32(c, 0x84);
    test_rr(c, R15, R15);
    let mu_zero2 = emit_jcc_rel32(c, 0x84);

    // If la >= 32 && lb >= 32: Karatsuba!
    cmp_ri32(c, R14, 32);
    let mu_school1 = emit_jcc_rel32(c, 0x82);
    cmp_ri32(c, R15, 32);
    let mu_school2 = emit_jcc_rel32(c, 0x82);

    // m = (max(la, lb) + 1) >> 1
    mov_rr(c, RAX, R14);
    cmp_rr(c, R14, R15);
    let mu_mkeep = emit_jcc_rel32(c, 0x83);
    mov_rr(c, RAX, R15);
    patch_rel32_here(c, mu_mkeep);
    add_ri32(c, RAX, 1);
    shr_ri8(c, RAX, 1);
    mov_mr(c, RSP, 48, RAX); // m
    mov_rr(c, RBX, RAX);

    mov_rr(c, RDI, R12); xor_rr(c, RSI, RSI); mov_rr(c, RDX, RBX); call_local(c, bi_slice_off); mov_mr(c, RSP, 0, RAX);
    mov_rr(c, RDI, R12); mov_rr(c, RSI, RBX); mov_rr(c, RDX, R14); call_local(c, bi_slice_off); mov_mr(c, RSP, 8, RAX);
    mov_rr(c, RDI, R13); xor_rr(c, RSI, RSI); mov_rr(c, RDX, RBX); call_local(c, bi_slice_off); mov_mr(c, RSP, 16, RAX);
    mov_rr(c, RDI, R13); mov_rr(c, RSI, RBX); mov_rr(c, RDX, R15); call_local(c, bi_slice_off); mov_mr(c, RSP, 24, RAX);

    // z0 = a0 * b0, z2 = a1 * b1
    mov_rm(c, RDI, RSP, 0); mov_rm(c, RSI, RSP, 16); call_local(c, mul); mov_mr(c, RSP, 32, RAX);
    mov_rm(c, RDI, RSP, 8); mov_rm(c, RSI, RSP, 24); call_local(c, mul); mov_mr(c, RSP, 40, RAX);
    // s1 = a0 + a1, s2 = b0 + b1, z1 = s1*s2 - z0 - z2
    mov_rm(c, RDI, RSP, 0); mov_rm(c, RSI, RSP, 8); xor_rr(c, RDX, RDX); call_local(c, add_abs_off); mov_rr(c, R12, RAX);
    mov_rm(c, RDI, RSP, 16); mov_rm(c, RSI, RSP, 24); xor_rr(c, RDX, RDX); call_local(c, add_abs_off);
    mov_rr(c, RDI, R12); mov_rr(c, RSI, RAX); call_local(c, mul);
    mov_rr(c, RDI, RAX); mov_rm(c, RSI, RSP, 32); xor_rr(c, RDX, RDX); call_local(c, sub_abs_off);
    mov_rr(c, RDI, RAX); mov_rm(c, RSI, RSP, 40); xor_rr(c, RDX, RDX); call_local(c, sub_abs_off);
    mov_rr(c, R13, RAX); // z1

    mov_rr(c, RDI, R14); add_rr(c, RDI, R15);
    mov_rm(c, RSI, RSP, 56); // res_sign
    call_local(c, bi_alloc_off);
    mov_rr(c, R12, RAX); // out
    mov_rr(c, RDI, R12); mov_rm(c, RSI, RSP, 32); xor_rr(c, RDX, RDX); call_local(c, bi_shift_add_off);
    mov_rr(c, RDI, R12); mov_rr(c, RSI, R13); mov_rm(c, RDX, RSP, 48); call_local(c, bi_shift_add_off);
    mov_rr(c, RDI, R12); mov_rm(c, RSI, RSP, 40); mov_rm(c, RDX, RSP, 48); add_rr(c, RDX, RDX); call_local(c, bi_shift_add_off);
    mov_rr(c, RDI, R12); call_local(c, bi_norm_off);
    let mu_ret1 = emit_jmp_rel32(c);

    // Schoolbook O(la * lb)
    patch_rel32_here(c, mu_school1);
    patch_rel32_here(c, mu_school2);
    mov_rr(c, RDI, R14); add_rr(c, RDI, R15);
    mov_rm(c, RSI, RSP, 56);
    call_local(c, bi_alloc_off);
    mov_rr(c, RBX, RAX); // out
    xor_rr(c, R8, R8); // i = 0
    let ms_i = c.len();
    cmp_rr(c, R8, R14);
    let ms_done = emit_jcc_rel32(c, 0x83);
    load_limb(c, R9, R12, R8); // ai
    xor_rr(c, R10, R10); // carry = 0
    xor_rr(c, RCX, RCX); // j = 0
    let ms_j = c.len();
    cmp_rr(c, RCX, R15);
    let ms_jdone = emit_jcc_rel32(c, 0x83);
    load_limb(c, RAX, R13, RCX); // b[j]
    imul_rr(c, RAX, R9); // ai * b[j]
    mov_rr(c, R11, R8);
    add_rr(c, R11, RCX); // i + j
    load_limb(c, RDX, RBX, R11);
    add_rr(c, RAX, RDX);
    add_rr(c, RAX, R10);
    store_limb(c, RBX, R11, RAX);
    mov_rr(c, R10, RAX);
    shr_ri8(c, R10, 32);
    add_ri32(c, RCX, 1);
    jmp_local(c, ms_j);
    patch_rel32_here(c, ms_jdone);
    mov_rr(c, R11, R8);
    add_rr(c, R11, R15);
    store_limb(c, RBX, R11, R10);
    add_ri32(c, R8, 1);
    jmp_local(c, ms_i);
    patch_rel32_here(c, ms_done);
    mov_rr(c, RDI, RBX);
    call_local(c, bi_norm_off);
    let mu_ret2 = emit_jmp_rel32(c);

    patch_rel32_here(c, mu_zero1);
    patch_rel32_here(c, mu_zero2);
    xor_rr(c, RDI, RDI);
    xor_rr(c, RSI, RSI);
    call_local(c, bi_alloc_off);

    patch_rel32_here(c, mu_ret1);
    patch_rel32_here(c, mu_ret2);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 72, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    // -------------------------------------------------------------------------
    // 10. `bi_div_rem(a: rdi, b: rsi, want_rem: rdx) -> rax`
    //     1-limb fast path + Full Knuth Algorithm D (TAOCP Vol. 2 §4.3.1)!
    // -------------------------------------------------------------------------
    align16(c);
    let div_rem = c.len();
    // 6 pushes + sub rsp, 120 -> RSP%16==0
    // Stack: [rsp+0]=a, [rsp+8]=b, [rsp+16]=want_rem, [rsp+24]=m, [rsp+32]=n,
    //        [rsp+40]=un, [rsp+48]=vn, [rsp+56]=q, [rsp+64]=s, [rsp+72]=rs,
    //        [rsp+80]=v1, [rsp+88]=v2, [rsp+96]=qhat, [rsp+104]=rhat
    c.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 120]);
    mov_mr(c, RSP, 0, RDI);
    mov_mr(c, RSP, 8, RSI);
    mov_mr(c, RSP, 16, RDX);
    mov_load_u32_disp(c, R14, RDI, 8); // m
    mov_load_u32_disp(c, R15, RSI, 8); // n
    mov_mr(c, RSP, 24, R14);
    mov_mr(c, RSP, 32, R15);

    test_rr(c, R15, R15);
    let dr_nz = emit_jcc_rel32(c, 0x85);
    test_rr(c, RDX, RDX);
    let dr_dz = emit_jcc_rel32(c, 0x84);
    jmp_local(c, raise_rem_zero_off);
    patch_rel32_here(c, dr_dz);
    jmp_local(c, raise_div_zero_off);
    patch_rel32_here(c, dr_nz);

    // If |a| < |b|: return (want_rem ? a : 0)
    call_local(c, cmp_abs_off);
    test_rr(c, RAX, RAX);
    let dr_ge = emit_jcc_rel32(c, 0x89); // jns (>= 0)
    mov_rm(c, RDX, RSP, 16);
    test_rr(c, RDX, RDX);
    let dr_ret_zero = emit_jcc_rel32(c, 0x84);
    mov_rm(c, RAX, RSP, 0);
    let dr_ret1 = emit_jmp_rel32(c);
    patch_rel32_here(c, dr_ret_zero);
    xor_rr(c, RDI, RDI);
    xor_rr(c, RSI, RSI);
    call_local(c, bi_alloc_off);
    let dr_ret2 = emit_jmp_rel32(c);
    patch_rel32_here(c, dr_ge);

    // 1-limb divisor fast path (n == 1)
    cmp_ri32(c, R15, 1);
    let dr_multi = emit_jcc_rel32(c, 0x85);
    mov_rm(c, R12, RSP, 0); // a
    mov_rm(c, R13, RSP, 8); // b
    mov_load_u32_disp(c, R8, R12, 12); // sa
    mov_load_u32_disp(c, R9, R13, 12); // sb
    c.extend_from_slice(&[0x4D, 0x31, 0xC8]); // xor r8, r9 (q_sign)
    mov_rr(c, RDI, R14);
    mov_rr(c, RSI, R8);
    call_local(c, bi_alloc_off);
    mov_rr(c, RBX, RAX); // q
    mov_load_u32_disp(c, R9, R13, 16); // d
    xor_rr(c, RDX, RDX); // rem = 0
    mov_rr(c, RCX, R14); // i = m
    let d1_loop = c.len();
    test_rr(c, RCX, RCX);
    let d1_done = emit_jcc_rel32(c, 0x84);
    add_ri32(c, RCX, -1);
    mov_rr(c, RAX, RDX);
    shl_ri8(c, RAX, 32);
    load_limb(c, R10, R12, RCX);
    or_rr(c, RAX, R10);
    xor_rr(c, RDX, RDX);
    c.extend_from_slice(&[0x49, 0xF7, 0xF1]); // div r9 -> rax=q_i, rdx=rem
    store_limb(c, RBX, RCX, RAX);
    jmp_local(c, d1_loop);
    patch_rel32_here(c, d1_done);
    mov_rm(c, R8, RSP, 16); // want_rem
    test_rr(c, R8, R8);
    let d1_ret_q = emit_jcc_rel32(c, 0x84);
    mov_rr(c, R13, RDX); // save rem
    mov_ri64(c, RDI, 1);
    mov_load_u32_disp(c, RSI, R12, 12); // sa
    call_local(c, bi_alloc_off);
    mov_store_u32_disp(c, RAX, 16, R13);
    mov_rr(c, RDI, RAX);
    call_local(c, bi_norm_off);
    let dr_ret3 = emit_jmp_rel32(c);
    patch_rel32_here(c, d1_ret_q);
    mov_rr(c, RDI, RBX);
    call_local(c, bi_norm_off);
    let dr_ret4 = emit_jmp_rel32(c);

    // Multi-limb Knuth Algorithm D (n >= 2, m >= n)
    patch_rel32_here(c, dr_multi);
    // D1: s = clz32(b[n-1]) using bsr!
    mov_rm(c, R13, RSP, 8);
    lea_rm(c, RCX, R15, -1);
    load_limb(c, RAX, R13, RCX); // b[n-1] (nonzero)
    c.extend_from_slice(&[0x0F, 0xBD, 0xC0]); // bsr eax, eax
    mov_ri64(c, RDX, 31);
    sub_rr(c, RDX, RAX); // s = 31 - bsr(b[n-1])
    mov_mr(c, RSP, 64, RDX); // s
    mov_ri64(c, RAX, 32);
    sub_rr(c, RAX, RDX);
    mov_mr(c, RSP, 72, RAX); // rs = 32 - s

    // Allocate vn[n], un[m+1], q[m-n+1]
    mov_rr(c, RDI, R15); xor_rr(c, RSI, RSI); call_local(c, bi_alloc_off); mov_mr(c, RSP, 48, RAX);
    lea_rm(c, RDI, R14, 1); xor_rr(c, RSI, RSI); call_local(c, bi_alloc_off); mov_mr(c, RSP, 40, RAX);
    mov_rm(c, R12, RSP, 0);
    mov_rm(c, R13, RSP, 8);
    mov_load_u32_disp(c, R8, R12, 12);
    mov_load_u32_disp(c, R9, R13, 12);
    c.extend_from_slice(&[0x4D, 0x31, 0xC8]); // q_sign
    mov_rr(c, RDI, R14); sub_rr(c, RDI, R15); add_ri32(c, RDI, 1);
    mov_rr(c, RSI, R8);
    call_local(c, bi_alloc_off);
    mov_mr(c, RSP, 56, RAX);

    // Shift left vn = b << s, un = a << s
    mov_rm(c, R12, RSP, 40); // un
    mov_rm(c, R13, RSP, 48); // vn
    mov_rm(c, R8, RSP, 64); // s
    test_rr(c, R8, R8);
    let kd_shift = emit_jcc_rel32(c, 0x85);
    // s == 0: copy directly
    lea_rm(c, RDI, R13, 16); mov_rm(c, RSI, RSP, 8); add_ri32(c, RSI, 16); mov_rr(c, RCX, R15);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA5]);
    lea_rm(c, RDI, R12, 16); mov_rm(c, RSI, RSP, 0); add_ri32(c, RSI, 16); mov_rr(c, RCX, R14);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA5]);
    let kd_norm_done = emit_jmp_rel32(c);

    patch_rel32_here(c, kd_shift);
    // Shift b -> vn (r8 = s, r9 = rs)
    mov_rm(c, R9, RSP, 72);
    mov_rm(c, RBX, RSP, 8); // b
    lea_rm(c, R10, R15, -1); // i = n - 1
    let shv_loop = c.len();
    test_rr(c, R10, R10);
    let shv_last = emit_jcc_rel32(c, 0x84);
    load_limb(c, RAX, RBX, R10);
    mov_rr(c, RCX, R8);
    c.extend_from_slice(&[0xD3, 0xE0]); // shl eax, cl
    lea_rm(c, R11, R10, -1);
    load_limb(c, RDX, RBX, R11);
    mov_rr(c, RCX, R9);
    c.extend_from_slice(&[0xD3, 0xEA]); // shr edx, cl
    or_rr(c, RAX, RDX);
    store_limb(c, R13, R10, RAX);
    mov_rr(c, R10, R11);
    jmp_local(c, shv_loop);
    patch_rel32_here(c, shv_last);
    mov_load_u32_disp(c, RAX, RBX, 16);
    mov_rr(c, RCX, R8);
    c.extend_from_slice(&[0xD3, 0xE0]);
    mov_store_u32_disp(c, R13, 16, RAX);

    // Shift a -> un (un[m] = a[m-1] >> rs)
    mov_rm(c, RBX, RSP, 0); // a
    lea_rm(c, R10, R14, -1);
    load_limb(c, RAX, RBX, R10);
    mov_rr(c, RCX, R9);
    c.extend_from_slice(&[0xD3, 0xE8]); // shr eax, cl
    store_limb(c, R12, R14, RAX);
    let shu_loop = c.len();
    test_rr(c, R10, R10);
    let shu_last = emit_jcc_rel32(c, 0x84);
    load_limb(c, RAX, RBX, R10);
    mov_rr(c, RCX, R8);
    c.extend_from_slice(&[0xD3, 0xE0]);
    lea_rm(c, R11, R10, -1);
    load_limb(c, RDX, RBX, R11);
    mov_rr(c, RCX, R9);
    c.extend_from_slice(&[0xD3, 0xEA]);
    or_rr(c, RAX, RDX);
    store_limb(c, R12, R10, RAX);
    mov_rr(c, R10, R11);
    jmp_local(c, shu_loop);
    patch_rel32_here(c, shu_last);
    mov_load_u32_disp(c, RAX, RBX, 16);
    mov_rr(c, RCX, R8);
    c.extend_from_slice(&[0xD3, 0xE0]);
    mov_store_u32_disp(c, R12, 16, RAX);
    patch_rel32_here(c, kd_norm_done);

    // Cache v1 = vn[n-1], v2 = vn[n-2]
    lea_rm(c, RCX, R15, -1);
    load_limb(c, RAX, R13, RCX);
    mov_mr(c, RSP, 80, RAX); // v1
    lea_rm(c, RCX, R15, -2);
    load_limb(c, RAX, R13, RCX);
    mov_mr(c, RSP, 88, RAX); // v2

    // D2: j = m - n down to 0 (in rbx)
    mov_rr(c, RBX, R14);
    sub_rr(c, RBX, R15);
    let kd_j_loop = c.len();
    test_rr(c, RBX, RBX);
    let kd_j_done = emit_jcc_rel32(c, 0x88); // js (j < 0)

    // D3: num = (un[j+n] << 32) | un[j+n-1]; qhat = num / v1; rhat = num % v1
    mov_rr(c, R8, RBX); add_rr(c, R8, R15);
    load_limb(c, RAX, R12, R8);
    shl_ri8(c, RAX, 32);
    add_ri32(c, R8, -1);
    load_limb(c, R9, R12, R8);
    or_rr(c, RAX, R9);
    mov_rm(c, R10, RSP, 80); // v1
    xor_rr(c, RDX, RDX);
    c.extend_from_slice(&[0x49, 0xF7, 0xF2]); // div r10 -> rax=qhat, rdx=rhat
    mov_rr(c, R8, RAX); // qhat
    mov_rr(c, R9, RDX); // rhat
    mov_rm(c, R11, RSP, 88); // v2
    mov_rr(c, RCX, RBX); add_rr(c, RCX, R15); add_ri32(c, RCX, -2);
    load_limb(c, RDI, R12, RCX); // un[j+n-2]
    let kd_refine = c.len();
    mov_ri64(c, RAX, 0x1_0000_0000);
    cmp_rr(c, R8, RAX);
    let kd_dec = emit_jcc_rel32(c, 0x83); // jae (qhat >= 2^32)
    mov_rr(c, RAX, R8);
    imul_rr(c, RAX, R11); // qhat * v2
    mov_rr(c, RDX, R9);
    shl_ri8(c, RDX, 32);
    or_rr(c, RDX, RDI); // (rhat << 32) | un[j+n-2]
    cmp_rr(c, RAX, RDX);
    let kd_ref_done = emit_jcc_rel32(c, 0x86); // jbe -> done
    patch_rel32_here(c, kd_dec);
    add_ri32(c, R8, -1);
    add_rr(c, R9, R10);
    mov_ri64(c, RAX, 0x1_0000_0000);
    cmp_rr(c, R9, RAX);
    let kd_ref_done2 = emit_jcc_rel32(c, 0x83); // jae
    jmp_local(c, kd_refine);
    patch_rel32_here(c, kd_ref_done);
    patch_rel32_here(c, kd_ref_done2);
    mov_mr(c, RSP, 96, R8); // save qhat

    // D4: Multiply-subtract un[j..j+n] -= qhat * vn[0..n]
    xor_rr(c, R9, R9); // k = 0
    xor_rr(c, RCX, RCX); // i = 0
    let kd_d4 = c.len();
    cmp_rr(c, RCX, R15);
    let kd_d4_done = emit_jcc_rel32(c, 0x83);
    load_limb(c, RAX, R13, RCX); // vn[i]
    imul_rr(c, RAX, R8); // p = qhat * vn[i]
    mov_rr(c, R10, RBX); add_rr(c, R10, RCX); // j + i
    load_limb(c, RDX, R12, R10); // un[j+i]
    sub_rr(c, RDX, R9); // - k
    mov_rr(c, R11, RAX);
    mov_ri64(c, RSI, 0xFFFF_FFFF);
    and_rr(c, R11, RSI);
    sub_rr(c, RDX, R11); // t = un[j+i] - k - (p & 0xFFFFFFFF)
    store_limb(c, R12, R10, RDX);
    shr_ri8(c, RAX, 32); // p >>> 32
    sar_ri8(c, RDX, 32); // t >> 32 (arithmetic)
    sub_rr(c, RAX, RDX);
    mov_rr(c, R9, RAX); // new k
    add_ri32(c, RCX, 1);
    jmp_local(c, kd_d4);
    patch_rel32_here(c, kd_d4_done);

    mov_rr(c, R10, RBX); add_rr(c, R10, R15);
    load_limb(c, RDX, R12, R10);
    sub_rr(c, RDX, R9); // t = un[j+n] - k
    store_limb(c, R12, R10, RDX);

    // D5/D6: store q[j] = qhat; if t < 0, decrement q[j] and add vn back
    mov_rm(c, RAX, RSP, 56); // q
    store_limb(c, RAX, RBX, R8);
    test_rr(c, RDX, RDX);
    let kd_d6_skip = emit_jcc_rel32(c, 0x89); // jns
    add_ri32(c, R8, -1);
    store_limb(c, RAX, RBX, R8);
    xor_rr(c, R9, R9); // carry = 0
    xor_rr(c, RCX, RCX);
    let kd_d6_loop = c.len();
    cmp_rr(c, RCX, R15);
    let kd_d6_done = emit_jcc_rel32(c, 0x83);
    mov_rr(c, R10, RBX); add_rr(c, R10, RCX);
    load_limb(c, RAX, R12, R10);
    load_limb(c, R11, R13, RCX);
    add_rr(c, RAX, R11);
    add_rr(c, RAX, R9);
    store_limb(c, R12, R10, RAX);
    mov_rr(c, R9, RAX);
    shr_ri8(c, R9, 32);
    add_ri32(c, RCX, 1);
    jmp_local(c, kd_d6_loop);
    patch_rel32_here(c, kd_d6_done);
    mov_rr(c, R10, RBX); add_rr(c, R10, R15);
    load_limb(c, RAX, R12, R10);
    add_rr(c, RAX, R9);
    store_limb(c, R12, R10, RAX);
    patch_rel32_here(c, kd_d6_skip);

    add_ri32(c, RBX, -1);
    jmp_local(c, kd_j_loop);
    patch_rel32_here(c, kd_j_done);

    // Return q or unnormalized rem
    mov_rm(c, R8, RSP, 16); // want_rem
    test_rr(c, R8, R8);
    let kd_ret_q = emit_jcc_rel32(c, 0x84);
    mov_rr(c, RDI, R15);
    mov_rm(c, RAX, RSP, 0);
    mov_load_u32_disp(c, RSI, RAX, 12); // sa
    call_local(c, bi_alloc_off);
    mov_rr(c, RBX, RAX); // rem
    mov_rm(c, R8, RSP, 64); // s
    test_rr(c, R8, R8);
    let kd_unsh = emit_jcc_rel32(c, 0x85);
    lea_rm(c, RDI, RBX, 16); lea_rm(c, RSI, R12, 16); mov_rr(c, RCX, R15);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA5]);
    let kd_rem_done = emit_jmp_rel32(c);
    patch_rel32_here(c, kd_unsh);
    mov_rm(c, R9, RSP, 72); // rs
    xor_rr(c, R10, R10); // i = 0
    lea_rm(c, R11, R15, -1); // n - 1
    let kd_rloop = c.len();
    cmp_rr(c, R10, R11);
    let kd_rlast = emit_jcc_rel32(c, 0x83);
    load_limb(c, RAX, R12, R10);
    mov_rr(c, RCX, R8);
    c.extend_from_slice(&[0xD3, 0xE8]); // shr eax, cl
    lea_rm(c, RDI, R10, 1);
    load_limb(c, RDX, R12, RDI);
    mov_rr(c, RCX, R9);
    c.extend_from_slice(&[0xD3, 0xE2]); // shl edx, cl
    or_rr(c, RAX, RDX);
    store_limb(c, RBX, R10, RAX);
    mov_rr(c, R10, RDI);
    jmp_local(c, kd_rloop);
    patch_rel32_here(c, kd_rlast);
    load_limb(c, RAX, R12, R11);
    mov_rr(c, RCX, R8);
    c.extend_from_slice(&[0xD3, 0xE8]);
    store_limb(c, RBX, R11, RAX);
    patch_rel32_here(c, kd_rem_done);
    mov_rr(c, RDI, RBX);
    call_local(c, bi_norm_off);
    let dr_ret5 = emit_jmp_rel32(c);

    patch_rel32_here(c, kd_ret_q);
    mov_rm(c, RDI, RSP, 56);
    call_local(c, bi_norm_off);

    for j in [dr_ret1, dr_ret2, dr_ret3, dr_ret4, dr_ret5] {
        patch_rel32_here(c, j);
    }
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 120, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    // -------------------------------------------------------------------------
    // 11. `bi_pow(base: rdi, exp: rsi) -> rax`
    // -------------------------------------------------------------------------
    align16(c);
    let pow = c.len();
    // Reject negative exponents and exponents > u32::MAX cleanly (prevents OOM/hang on exp < 0).
    mov_rr(c, RAX, RSI);
    shr_ri8(c, RAX, 32);
    test_rr(c, RAX, RAX);
    let pw_bad_exp = emit_jcc_rel32(c, 0x85);
    patch_rel32(c, pw_bad_exp, raise_range_off);
    c.extend_from_slice(&[0x41, 0x54, 0x41, 0x55, 0x41, 0x56]); // 3 pushes -> aligned
    mov_rr(c, R12, RDI); // cur = base
    mov_rr(c, R13, RSI); // exp
    mov_ri64(c, RDI, 1);
    call_local(c, from_i64);
    mov_rr(c, R14, RAX); // res = 1
    let pw_loop = c.len();
    test_rr(c, R13, R13);
    let pw_done = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x41, 0xF7, 0xC5, 0x01, 0x00, 0x00, 0x00]); // test r13d, 1
    let pw_even = emit_jcc_rel32(c, 0x84);
    mov_rr(c, RDI, R14);
    mov_rr(c, RSI, R12);
    call_local(c, mul);
    mov_rr(c, R14, RAX);
    patch_rel32_here(c, pw_even);
    shr_ri8(c, R13, 1);
    test_rr(c, R13, R13);
    let pw_done2 = emit_jcc_rel32(c, 0x84);
    mov_rr(c, RDI, R12);
    mov_rr(c, RSI, R12);
    call_local(c, mul);
    mov_rr(c, R12, RAX);
    jmp_local(c, pw_loop);
    patch_rel32_here(c, pw_done);
    patch_rel32_here(c, pw_done2);
    mov_rr(c, RAX, R14);
    c.extend_from_slice(&[0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0xC3]);

    // -------------------------------------------------------------------------
    // 12. `bi_to_string(b: rdi) -> rax (*String)` (base-10^9 chunked!)
    // -------------------------------------------------------------------------
    align16(c);
    let to_string = c.len();
    // 6 pushes + sub rsp, 40 -> RSP%16==0
    // Stack: [rsp+0]=sign, [rsp+8]=work, [rsp+16]=chunks, [rsp+24]=nchunks, [rsp+32]=top_digits
    c.extend_from_slice(&[0x53, 0x55, 0x41, 0x54, 0x41, 0x55, 0x41, 0x56, 0x41, 0x57, 0x48, 0x83, 0xEC, 40]);
    mov_rr(c, R12, RDI);
    mov_load_u32_disp(c, R14, R12, 8); // wlen
    mov_load_u32_disp(c, RAX, R12, 12); // sign
    mov_mr(c, RSP, 0, RAX);
    test_rr(c, R14, R14);
    let ts_nz = emit_jcc_rel32(c, 0x85);
    mov_ri64(c, RDI, 24);
    call_local(c, alloc_rdi_off);
    mov_ri64(c, RCX, STRING_HEADER as i64);
    mov_mr(c, RAX, 0, RCX);
    mov_ri64(c, RCX, 1);
    mov_mr(c, RAX, 8, RCX);
    c.extend_from_slice(&[0xC6, 0x40, 16, b'0']); // mov byte [rax+16], '0'
    let ts_ret0 = emit_jmp_rel32(c);

    patch_rel32_here(c, ts_nz);
    // Allocate work copy (as BigInt with wlen limbs)
    mov_rr(c, RDI, R14); xor_rr(c, RSI, RSI); call_local(c, bi_alloc_off);
    mov_mr(c, RSP, 8, RAX);
    lea_rm(c, RDI, RAX, 16); lea_rm(c, RSI, R12, 16); mov_rr(c, RCX, R14);
    c.extend_from_slice(&[0xFC, 0xF3, 0xA5]);
    // Allocate chunks array (capacity = wlen + (wlen >> 3) + 2 limbs)
    mov_rr(c, RDI, R14); shr_ri8(c, RDI, 3); add_rr(c, RDI, R14); add_ri32(c, RDI, 2);
    xor_rr(c, RSI, RSI);
    call_local(c, bi_alloc_off);
    mov_mr(c, RSP, 16, RAX);
    mov_rr(c, R13, RAX); // chunks
    mov_rm(c, R12, RSP, 8); // work
    xor_rr(c, R15, R15); // nchunks = 0
    mov_ri64(c, R9, 1_000_000_000);

    // Divide work by 10^9 repeatedly
    let ts_outer = c.len();
    test_rr(c, R14, R14);
    let ts_odone = emit_jcc_rel32(c, 0x84);
    xor_rr(c, RDX, RDX); // rem = 0
    mov_rr(c, RCX, R14); // i = wlen
    let ts_inner = c.len();
    test_rr(c, RCX, RCX);
    let ts_idone = emit_jcc_rel32(c, 0x84);
    add_ri32(c, RCX, -1);
    mov_rr(c, RAX, RDX);
    shl_ri8(c, RAX, 32);
    load_limb(c, R8, R12, RCX);
    or_rr(c, RAX, R8);
    xor_rr(c, RDX, RDX);
    c.extend_from_slice(&[0x49, 0xF7, 0xF1]); // div r9 -> rax=q, rdx=rem
    store_limb(c, R12, RCX, RAX);
    jmp_local(c, ts_inner);
    patch_rel32_here(c, ts_idone);
    store_limb(c, R13, R15, RDX);
    add_ri32(c, R15, 1);
    let ts_trim = c.len();
    test_rr(c, R14, R14);
    let ts_tdone = emit_jcc_rel32(c, 0x84);
    lea_rm(c, RCX, R14, -1);
    load_limb(c, RAX, R12, RCX);
    test_rr(c, RAX, RAX);
    let ts_tdone2 = emit_jcc_rel32(c, 0x85);
    mov_rr(c, R14, RCX);
    jmp_local(c, ts_trim);
    patch_rel32_here(c, ts_tdone);
    patch_rel32_here(c, ts_tdone2);
    jmp_local(c, ts_outer);
    patch_rel32_here(c, ts_odone);

    // Count digits in top chunk chunks[nchunks-1]
    lea_rm(c, RCX, R15, -1);
    load_limb(c, RBX, R13, RCX); // top
    mov_ri64(c, R8, 1); // top_digits
    mov_rr(c, RAX, RBX);
    mov_ri64(c, R10, 10);
    let ts_cnt = c.len();
    cmp_ri32(c, RAX, 10);
    let ts_cdone = emit_jcc_rel32(c, 0x82); // jb
    xor_rr(c, RDX, RDX);
    c.extend_from_slice(&[0x49, 0xF7, 0xF2]); // div r10
    add_ri32(c, R8, 1);
    jmp_local(c, ts_cnt);
    patch_rel32_here(c, ts_cdone);
    mov_mr(c, RSP, 32, R8);

    // total_len = sign + top_digits + (nchunks - 1) * 9
    lea_rm(c, RAX, R15, -1);
    mov_ri64(c, RCX, 9);
    imul_rr(c, RAX, RCX);
    add_rr(c, RAX, R8);
    mov_rm(c, RDX, RSP, 0); // sign
    add_rr(c, RAX, RDX);
    mov_rr(c, R14, RAX); // total_len

    // Allocate String `[STRING_HEADER | total_len | chars... | 0]`
    lea_rm(c, RDI, R14, 24);
    call_local(c, alloc_rdi_off);
    mov_rr(c, R12, RAX); // out String
    mov_ri64(c, RCX, STRING_HEADER as i64);
    mov_mr(c, R12, 0, RCX);
    mov_mr(c, R12, 8, R14);
    mov_rm(c, RDX, RSP, 0);
    test_rr(c, RDX, RDX);
    let ts_nosign = emit_jcc_rel32(c, 0x84);
    c.extend_from_slice(&[0x41, 0xC6, 0x44, 0x24, 16, b'-']); // mov byte [r12+16], '-'
    patch_rel32_here(c, ts_nosign);

    // Fill backward from rdi = &out[16 + total_len]
    lea_rm(c, RDI, R12, 16);
    add_rr(c, RDI, R14);
    mov_ri64(c, R10, 10);
    xor_rr(c, R8, R8); // chunk idx = 0
    lea_rm(c, R9, R15, -1); // nchunks - 1
    let ts_cloop = c.len();
    cmp_rr(c, R8, R9);
    let ts_top = emit_jcc_rel32(c, 0x83);
    load_limb(c, RAX, R13, R8);
    mov_ri64(c, RCX, 9);
    let ts_d9 = c.len();
    xor_rr(c, RDX, RDX);
    c.extend_from_slice(&[0x49, 0xF7, 0xF2]); // div r10
    add_ri32(c, RDX, i32::from(b'0'));
    add_ri32(c, RDI, -1);
    c.extend_from_slice(&[0x88, 0x17]); // mov [rdi], dl
    add_ri32(c, RCX, -1);
    let ts_d9_done = emit_jcc_rel32(c, 0x84);
    jmp_local(c, ts_d9);
    patch_rel32_here(c, ts_d9_done);
    add_ri32(c, R8, 1);
    jmp_local(c, ts_cloop);

    patch_rel32_here(c, ts_top);
    mov_rr(c, RAX, RBX); // top chunk
    mov_rm(c, RCX, RSP, 32); // top_digits
    let ts_dt = c.len();
    xor_rr(c, RDX, RDX);
    c.extend_from_slice(&[0x49, 0xF7, 0xF2]);
    add_ri32(c, RDX, i32::from(b'0'));
    add_ri32(c, RDI, -1);
    c.extend_from_slice(&[0x88, 0x17]);
    add_ri32(c, RCX, -1);
    let ts_dt_done = emit_jcc_rel32(c, 0x84);
    jmp_local(c, ts_dt);
    patch_rel32_here(c, ts_dt_done);

    mov_rr(c, RAX, R12);
    patch_rel32_here(c, ts_ret0);
    c.extend_from_slice(&[0x48, 0x83, 0xC4, 40, 0x41, 0x5F, 0x41, 0x5E, 0x41, 0x5D, 0x41, 0x5C, 0x5D, 0x5B, 0xC3]);

    // ------------------------------------------------------------------------
    // 11. hash(rdi = a) -> rax: u64 (O(limbs) zero-alloc FNV-1a + SplitMix64)
    // ------------------------------------------------------------------------
    align16(c);
    let hash = c.len();
    mov_load_u32_disp(c, R8, RDI, 8);   // len
    mov_load_u32_disp(c, R9, RDI, 12);  // sign (canonical: 0 if len == 0)
    mov_ri64(c, RAX, 0xcbf29ce484222325_u64 as i64);
    mov_ri64(c, R10, 0x100000001b3_u64 as i64);
    xor_rr(c, RAX, R9);
    imul_rr(c, RAX, R10);
    xor_rr(c, RCX, RCX);
    let h_loop = c.len();
    cmp_rr(c, RCX, R8);
    let h_done = emit_jcc_rel32(c, 0x83); // jae done
    load_limb(c, R11, RDI, RCX);
    xor_rr(c, RAX, R11);
    imul_rr(c, RAX, R10);
    add_ri32(c, RCX, 1);
    jmp_local(c, h_loop);
    patch_rel32_here(c, h_done);
    // SplitMix64 finalizer: h ^= h >> 30; h *= c1; h ^= h >> 27; h *= c2; h ^= h >> 31
    mov_rr(c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 30]); // shr r9, 30
    xor_rr(c, RAX, R9);
    mov_ri64(c, R10, 0xbf58476d1ce4e5b9_u64 as i64);
    imul_rr(c, RAX, R10);
    mov_rr(c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 27]); // shr r9, 27
    xor_rr(c, RAX, R9);
    mov_ri64(c, R10, 0x94d049bb133111eb_u64 as i64);
    imul_rr(c, RAX, R10);
    mov_rr(c, R9, RAX);
    c.extend_from_slice(&[0x49, 0xC1, 0xE9, 31]); // shr r9, 31
    xor_rr(c, RAX, R9);
    c.push(0xC3);

    X86BigIntRuntime {
        from_i64,
        to_i64,
        neg,
        cmp,
        add,
        sub,
        mul,
        div_rem,
        pow,
        to_string,
        hash,
    }
}
