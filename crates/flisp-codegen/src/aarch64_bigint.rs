//! Arbitrary-precision `BigInt` runtime for standalone & linked AArch64 Linux ELF64.
//!
//! Uses the exact same canonical object layout as `x86_64_bigint.rs`:
//!   - `[obj + 0]`:  `u64` header = `BIGINT_HEADER` (36, pointer-free for Immix GC!)
//!   - `[obj + 8]`:  `u32` limb count `len` (normalized; 0 has `len = 0`)
//!   - `[obj + 12]`: `u32` sign (`0` = non-negative, `1` = negative; always `0` when `len == 0`)
//!   - `[obj + 16 + 4*i]`: `u32` little-endian base-2^32 limbs
//!
//! Calling convention for all helpers: AAPCS64 (`x0..x3` args, `x0` result, preserves `x19..x28, x29, x30`).

use crate::x86_64_bigint::BIGINT_HEADER;

const STRING_HEADER: u64 = 7;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Aarch64BigIntRuntime {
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

// ---- Minimal AArch64 instruction encoders ----

fn mov(w: &mut Vec<u32>, d: u8, s: u8) {
    if d != s {
        w.push(0xAA00_03E0 | (u32::from(s) << 16) | u32::from(d));
    }
}
fn mov_imm64(w: &mut Vec<u32>, d: u8, imm: u64) {
    w.push(0xD280_0000 | (((imm & 0xFFFF) as u32) << 5) | u32::from(d));
    for sh in [16u32, 32, 48] {
        let ch = ((imm >> sh) & 0xFFFF) as u32;
        if ch != 0 {
            w.push(0xF280_0000 | ((sh / 16) << 21) | (ch << 5) | u32::from(d));
        }
    }
}
fn add(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x8B00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn sub(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0xCB00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn and(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x8A00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn orr(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0xAA00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn eor(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0xCA00_0000 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn mul(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x9B00_7C00 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn udiv(w: &mut Vec<u32>, d: u8, a: u8, b: u8) {
    w.push(0x9AC0_0800 | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(d));
}
fn msub(w: &mut Vec<u32>, d: u8, n: u8, m: u8, a: u8) {
    w.push(0x9B00_8000 | (u32::from(m) << 16) | (u32::from(a) << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn add_imm(w: &mut Vec<u32>, d: u8, n: u8, imm12: u32) {
    w.push(0x9100_0000 | ((imm12 & 0xFFF) << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn sub_imm(w: &mut Vec<u32>, d: u8, n: u8, imm12: u32) {
    w.push(0xD100_0000 | ((imm12 & 0xFFF) << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn lsl_imm(w: &mut Vec<u32>, d: u8, n: u8, s: u32) {
    w.push(0xD340_0000 | (((64 - s) & 63) << 16) | ((63 - s) << 10) | (u32::from(n) << 5) | u32::from(d));
}
fn lsr_imm(w: &mut Vec<u32>, d: u8, n: u8, s: u32) {
    w.push(0xD340_FC00 | (s << 16) | (u32::from(n) << 5) | u32::from(d));
}
fn asr_imm(w: &mut Vec<u32>, d: u8, n: u8, s: u32) {
    w.push(0x9340_FC00 | (s << 16) | (u32::from(n) << 5) | u32::from(d));
}
fn lslv32(w: &mut Vec<u32>, d: u8, n: u8, m: u8) {
    w.push(0x1AC0_2000 | (u32::from(m) << 16) | (u32::from(n) << 5) | u32::from(d));
}
fn lsrv32(w: &mut Vec<u32>, d: u8, n: u8, m: u8) {
    w.push(0x1AC0_2400 | (u32::from(m) << 16) | (u32::from(n) << 5) | u32::from(d));
}
fn clz32(w: &mut Vec<u32>, d: u8, n: u8) {
    w.push(0x5AC0_1000 | (u32::from(n) << 5) | u32::from(d));
}
fn cmp(w: &mut Vec<u32>, a: u8, b: u8) {
    w.push(0xEB00_001F | (u32::from(b) << 16) | (u32::from(a) << 5));
}
fn cmp_imm(w: &mut Vec<u32>, a: u8, imm12: u32) {
    w.push(0xF100_001F | ((imm12 & 0xFFF) << 10) | (u32::from(a) << 5));
}
fn ldr64(w: &mut Vec<u32>, d: u8, base: u8, off: u32) {
    w.push(0xF940_0000 | ((off / 8) << 10) | (u32::from(base) << 5) | u32::from(d));
}
fn str64(w: &mut Vec<u32>, s: u8, base: u8, off: u32) {
    w.push(0xF900_0000 | ((off / 8) << 10) | (u32::from(base) << 5) | u32::from(s));
}
fn ldr32(w: &mut Vec<u32>, d: u8, base: u8, off: u32) {
    w.push(0xB940_0000 | ((off / 4) << 10) | (u32::from(base) << 5) | u32::from(d));
}
fn str32(w: &mut Vec<u32>, s: u8, base: u8, off: u32) {
    w.push(0xB900_0000 | ((off / 4) << 10) | (u32::from(base) << 5) | u32::from(s));
}
/// Load u32 limb `[base + 16 + idx*4]` into `d` (zero-extended to 64-bit). Uses `tmp` as scratch.
fn load_limb(w: &mut Vec<u32>, d: u8, base: u8, idx: u8, tmp: u8) {
    add_imm(w, tmp, base, 16);
    // ldr w<d>, [x<tmp>, x<idx>, lsl #2] -> 0xB860_7800 | (idx<<16) | (tmp<<5) | d
    w.push(0xB860_7800 | (u32::from(idx) << 16) | (u32::from(tmp) << 5) | u32::from(d));
}
/// Store u32 limb `s` into `[base + 16 + idx*4]`. Uses `tmp` as scratch.
fn store_limb(w: &mut Vec<u32>, base: u8, idx: u8, s: u8, tmp: u8) {
    add_imm(w, tmp, base, 16);
    // str w<s>, [x<tmp>, x<idx>, lsl #2] -> 0xB820_7800 | (idx<<16) | (tmp<<5) | s
    w.push(0xB820_7800 | (u32::from(idx) << 16) | (u32::from(tmp) << 5) | u32::from(s));
}
fn stp_pre(w: &mut Vec<u32>, a: u8, b: u8) {
    w.push(0xA9BF_03E0 | (u32::from(b) << 10) | u32::from(a));
}
fn ldp_post(w: &mut Vec<u32>, a: u8, b: u8) {
    w.push(0xA8C1_03E0 | (u32::from(b) << 10) | u32::from(a));
}
fn ret(w: &mut Vec<u32>) { w.push(0xD65F_03C0); }
fn b_to(w: &mut Vec<u32>, target: usize) {
    let d = target as i64 - w.len() as i64;
    w.push(0x1400_0000 | ((d as u32) & 0x03FF_FFFF));
}
fn bl_to(w: &mut Vec<u32>, target: usize) {
    let d = target as i64 - w.len() as i64;
    w.push(0x9400_0000 | ((d as u32) & 0x03FF_FFFF));
}
fn b_ph(w: &mut Vec<u32>) -> usize { let p = w.len(); w.push(0x1400_0000); p }
fn patch_b_here(w: &mut [u32], p: usize) {
    let d = w.len() as i64 - p as i64;
    w[p] = 0x1400_0000 | ((d as u32) & 0x03FF_FFFF);
}
fn bcond_ph(w: &mut Vec<u32>, cond: u8) -> usize {
    let p = w.len(); w.push(0x5400_0000 | u32::from(cond)); p
}
fn patch_bcond(w: &mut [u32], p: usize, t: usize) {
    let d = t as i64 - p as i64;
    w[p] = (w[p] & 0xFF00_001F) | (((d as u32) & 0x7FFFF) << 5);
}
fn patch_bcond_here(w: &mut [u32], p: usize) { let t = w.len(); patch_bcond(w, p, t); }
fn cbz_ph(w: &mut Vec<u32>, r: u8) -> usize { let p = w.len(); w.push(0xB400_0000 | u32::from(r)); p }
fn cbnz_ph(w: &mut Vec<u32>, r: u8) -> usize { let p = w.len(); w.push(0xB500_0000 | u32::from(r)); p }
fn patch_cbz_here(w: &mut [u32], p: usize, r: u8) {
    let d = w.len() as i64 - p as i64;
    w[p] = 0xB400_0000 | (((d as u32) & 0x7FFFF) << 5) | u32::from(r);
}
fn patch_cbnz_here(w: &mut [u32], p: usize, r: u8) {
    let d = w.len() as i64 - p as i64;
    w[p] = 0xB500_0000 | (((d as u32) & 0x7FFFF) << 5) | u32::from(r);
}
fn tbnz_sign(w: &mut Vec<u32>, r: u8) -> usize { let p = w.len(); w.push(0xB7F8_0000 | u32::from(r)); p }
fn tbz_sign(w: &mut Vec<u32>, r: u8) -> usize { let p = w.len(); w.push(0xB6F8_0000 | u32::from(r)); p }
fn patch_tb_here(w: &mut [u32], p: usize) {
    let d = w.len() as i64 - p as i64;
    w[p] = (w[p] & 0xFFF8_001F) | (((d as u32) & 0x3FFF) << 5);
}

/// Emit the complete arbitrary-precision AArch64 BigInt runtime into `w`.
/// Returns word indices of all exported helpers.
pub(crate) fn emit_aarch64_bigint_runtime(
    w: &mut Vec<u32>,
    bump_alloc_word: usize,
    raise_div_zero_word: usize,
    raise_rem_zero_word: usize,
    raise_range_word: usize,
) -> Aarch64BigIntRuntime {
    // 0. `bi_alloc(x0=len, x1=sign) -> x0`
    let bi_alloc = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    mov(w, 19, 0);
    mov(w, 20, 1);
    lsl_imm(w, 0, 19, 2);
    add_imm(w, 0, 0, 16);
    bl_to(w, bump_alloc_word);
    mov_imm64(w, 9, BIGINT_HEADER);
    str64(w, 9, 0, 0);
    str32(w, 19, 0, 8);
    str32(w, 20, 0, 12);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 1. `bi_norm(x0=obj) -> x0`
    let bi_norm = w.len();
    ldr32(w, 9, 0, 8); // len
    let n_loop = w.len();
    let n_z = cbz_ph(w, 9);
    sub_imm(w, 10, 9, 1);
    load_limb(w, 11, 0, 10, 12);
    let n_done = cbnz_ph(w, 11);
    mov(w, 9, 10);
    b_to(w, n_loop);
    patch_cbz_here(w, n_z, 9);
    str32(w, 31, 0, 12); // sign = 0
    patch_cbnz_here(w, n_done, 11);
    str32(w, 9, 0, 8);
    ret(w);

    // 2. `bi_from_i64(x0=val) -> x0`
    let from_i64 = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    let fi_nz = cbnz_ph(w, 0);
    mov_imm64(w, 0, 0);
    mov_imm64(w, 1, 0);
    bl_to(w, bi_alloc);
    let fi_r1 = b_ph(w);
    patch_cbnz_here(w, fi_nz, 0);
    mov(w, 19, 0); // mag
    mov_imm64(w, 20, 0); // sign
    let fi_pos = tbz_sign(w, 19);
    sub(w, 19, 31, 19);
    mov_imm64(w, 20, 1);
    patch_tb_here(w, fi_pos);
    lsr_imm(w, 9, 19, 32);
    mov_imm64(w, 0, 1);
    let fi_one = cbz_ph(w, 9);
    mov_imm64(w, 0, 2);
    patch_cbz_here(w, fi_one, 9);
    mov(w, 1, 20);
    bl_to(w, bi_alloc);
    str32(w, 19, 0, 16);
    lsr_imm(w, 9, 19, 32);
    let fi_d = cbz_ph(w, 9);
    str32(w, 9, 0, 20);
    patch_cbz_here(w, fi_d, 9);
    patch_b_here(w, fi_r1);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 3. `bi_to_i64(x0=b) -> x0`
    let to_i64 = w.len();
    ldr32(w, 9, 0, 8); // len
    let ti_nz = cbnz_ph(w, 9);
    mov_imm64(w, 0, 0);
    ret(w);
    patch_cbnz_here(w, ti_nz, 9);
    cmp_imm(w, 9, 2);
    let ti_o1 = bcond_ph(w, 8); // b.hi
    ldr32(w, 10, 0, 16); // lo
    cmp_imm(w, 9, 2);
    let ti_one = bcond_ph(w, 1); // b.ne
    ldr32(w, 11, 0, 20); // hi
    lsl_imm(w, 11, 11, 32);
    orr(w, 10, 10, 11);
    patch_bcond_here(w, ti_one);
    ldr32(w, 12, 0, 12); // sign
    let ti_neg = cbnz_ph(w, 12);
    mov_imm64(w, 11, i64::MAX as u64);
    cmp(w, 10, 11);
    let ti_o2 = bcond_ph(w, 8);
    mov(w, 0, 10);
    ret(w);
    patch_cbnz_here(w, ti_neg, 12);
    mov_imm64(w, 11, i64::MIN as u64);
    cmp(w, 10, 11);
    let ti_o3 = bcond_ph(w, 8);
    sub(w, 0, 31, 10);
    ret(w);
    for j in [ti_o1, ti_o2, ti_o3] {
        patch_bcond(w, j, raise_range_word);
    }

    // 4. `bi_neg(x0=a) -> x0`
    let neg = w.len();
    ldr32(w, 9, 0, 8);
    let ng_nz = cbnz_ph(w, 9);
    ret(w);
    patch_cbnz_here(w, ng_nz, 9);
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    mov(w, 19, 0);
    mov(w, 20, 9);
    ldr32(w, 1, 19, 12);
    mov_imm64(w, 9, 1);
    eor(w, 1, 1, 9);
    mov(w, 0, 20);
    bl_to(w, bi_alloc);
    mov_imm64(w, 9, 0);
    let ng_lp = w.len();
    cmp(w, 9, 20);
    let ng_dn = bcond_ph(w, 2); // b.hs
    load_limb(w, 10, 19, 9, 11);
    store_limb(w, 0, 9, 10, 11);
    add_imm(w, 9, 9, 1);
    b_to(w, ng_lp);
    patch_bcond_here(w, ng_dn);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 5. `bi_cmp_abs(x0=a, x1=b) -> x0 (-1, 0, +1)` & `bi_cmp(x0=a, x1=b) -> x0`
    let cmp_abs = w.len();
    ldr32(w, 9, 0, 8);
    ldr32(w, 10, 1, 8);
    cmp(w, 9, 10);
    let ca_l = bcond_ph(w, 3); // b.lo
    let ca_g = bcond_ph(w, 8); // b.hi
    let ca_lp = w.len();
    let ca_e = cbz_ph(w, 9);
    sub_imm(w, 9, 9, 1);
    load_limb(w, 11, 0, 9, 13);
    load_limb(w, 12, 1, 9, 13);
    cmp(w, 11, 12);
    let ca_l2 = bcond_ph(w, 3);
    let ca_g2 = bcond_ph(w, 8);
    b_to(w, ca_lp);
    patch_cbz_here(w, ca_e, 9);
    mov_imm64(w, 0, 0);
    ret(w);
    patch_bcond_here(w, ca_l);
    patch_bcond_here(w, ca_l2);
    mov_imm64(w, 0, u64::MAX);
    ret(w);
    patch_bcond_here(w, ca_g);
    patch_bcond_here(w, ca_g2);
    mov_imm64(w, 0, 1);
    ret(w);

    let cmp_fn = w.len();
    ldr32(w, 9, 0, 12); // sa
    ldr32(w, 10, 1, 12); // sb
    cmp(w, 9, 10);
    let cm_eq = bcond_ph(w, 0);
    let cm_pos = cbz_ph(w, 9);
    mov_imm64(w, 0, u64::MAX);
    ret(w);
    patch_cbz_here(w, cm_pos, 9);
    mov_imm64(w, 0, 1);
    ret(w);
    patch_bcond_here(w, cm_eq);
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    mov(w, 19, 9);
    bl_to(w, cmp_abs);
    let cm_r = cbz_ph(w, 19);
    sub(w, 0, 31, 0);
    patch_cbz_here(w, cm_r, 19);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 6. `bi_add_abs(x0=a, x1=b, x2=sign) -> x0`
    let add_abs = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    stp_pre(w, 23, 24);
    mov(w, 19, 0);
    mov(w, 20, 1);
    ldr32(w, 21, 19, 8); // la
    ldr32(w, 22, 20, 8); // lb
    mov(w, 23, 21);
    cmp(w, 21, 22);
    let aa_k = bcond_ph(w, 2); // b.hs
    mov(w, 23, 22);
    patch_bcond_here(w, aa_k);
    add_imm(w, 0, 23, 1);
    mov(w, 1, 2);
    bl_to(w, bi_alloc);
    mov_imm64(w, 9, 0); // i
    mov_imm64(w, 10, 0); // carry
    let aa_lp = w.len();
    cmp(w, 9, 23);
    let aa_dn = bcond_ph(w, 2);
    mov(w, 11, 10);
    cmp(w, 9, 21);
    let aa_na = bcond_ph(w, 2);
    load_limb(w, 12, 19, 9, 13);
    add(w, 11, 11, 12);
    patch_bcond_here(w, aa_na);
    cmp(w, 9, 22);
    let aa_nb = bcond_ph(w, 2);
    load_limb(w, 12, 20, 9, 13);
    add(w, 11, 11, 12);
    patch_bcond_here(w, aa_nb);
    store_limb(w, 0, 9, 11, 13);
    lsr_imm(w, 10, 11, 32);
    add_imm(w, 9, 9, 1);
    b_to(w, aa_lp);
    patch_bcond_here(w, aa_dn);
    store_limb(w, 0, 23, 10, 13);
    bl_to(w, bi_norm);
    ldp_post(w, 23, 24);
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 7. `bi_sub_abs(x0=a, x1=b, x2=sign) -> x0`
    let sub_abs = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    mov(w, 19, 0);
    mov(w, 20, 1);
    ldr32(w, 21, 19, 8);
    ldr32(w, 22, 20, 8);
    mov(w, 0, 21);
    mov(w, 1, 2);
    bl_to(w, bi_alloc);
    mov_imm64(w, 9, 0);
    mov_imm64(w, 10, 0); // borrow
    let sa_lp = w.len();
    cmp(w, 9, 21);
    let sa_dn = bcond_ph(w, 2);
    load_limb(w, 11, 19, 9, 13);
    sub(w, 11, 11, 10);
    cmp(w, 9, 22);
    let sa_nb = bcond_ph(w, 2);
    load_limb(w, 12, 20, 9, 13);
    sub(w, 11, 11, 12);
    patch_bcond_here(w, sa_nb);
    store_limb(w, 0, 9, 11, 13);
    lsr_imm(w, 10, 11, 63);
    add_imm(w, 9, 9, 1);
    b_to(w, sa_lp);
    patch_bcond_here(w, sa_dn);
    bl_to(w, bi_norm);
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 8. `bi_add(x0=a, x1=b) -> x0` & `bi_sub(x0=a, x1=b) -> x0`
    let add_fn = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    mov(w, 19, 0);
    mov(w, 20, 1);
    ldr32(w, 21, 19, 12);
    ldr32(w, 22, 20, 12);
    cmp(w, 21, 22);
    let ad_df = bcond_ph(w, 1);
    mov(w, 2, 21);
    bl_to(w, add_abs);
    let ad_r1 = b_ph(w);
    patch_bcond_here(w, ad_df);
    bl_to(w, cmp_abs);
    let ad_nz = cbnz_ph(w, 0);
    mov_imm64(w, 0, 0);
    mov_imm64(w, 1, 0);
    bl_to(w, bi_alloc);
    let ad_r2 = b_ph(w);
    patch_cbnz_here(w, ad_nz, 0);
    let ad_lt = tbnz_sign(w, 0);
    mov(w, 0, 19); mov(w, 1, 20); mov(w, 2, 21);
    bl_to(w, sub_abs);
    let ad_r3 = b_ph(w);
    patch_tb_here(w, ad_lt);
    mov(w, 0, 20); mov(w, 1, 19); mov(w, 2, 22);
    bl_to(w, sub_abs);
    for j in [ad_r1, ad_r2, ad_r3] { patch_b_here(w, j); }
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    let sub_fn = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    mov(w, 19, 0);
    mov(w, 0, 1);
    bl_to(w, neg);
    mov(w, 1, 0);
    mov(w, 0, 19);
    bl_to(w, add_fn);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 9. `bi_mul(x0=a, x1=b) -> x0` (Adaptive Schoolbook + Karatsuba!)
    let bi_slice = w.len();
    // (x0=src, x1=start, x2=end) -> x0
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    mov(w, 19, 0);
    mov(w, 20, 1);
    ldr32(w, 9, 19, 8);
    cmp(w, 2, 9);
    let sl_ok = bcond_ph(w, 9); // b.ls
    mov(w, 2, 9);
    patch_bcond_here(w, sl_ok);
    cmp(w, 20, 2);
    let sl_ne = bcond_ph(w, 3); // b.lo
    mov_imm64(w, 0, 0); mov_imm64(w, 1, 0); bl_to(w, bi_alloc);
    let sl_r = b_ph(w);
    patch_bcond_here(w, sl_ne);
    sub(w, 21, 2, 20);
    mov(w, 0, 21); mov_imm64(w, 1, 0); bl_to(w, bi_alloc);
    mov_imm64(w, 9, 0);
    let sl_lp = w.len();
    cmp(w, 9, 21);
    let sl_dn = bcond_ph(w, 2);
    add(w, 10, 20, 9);
    load_limb(w, 11, 19, 10, 12);
    store_limb(w, 0, 9, 11, 12);
    add_imm(w, 9, 9, 1);
    b_to(w, sl_lp);
    patch_bcond_here(w, sl_dn);
    bl_to(w, bi_norm);
    patch_b_here(w, sl_r);
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    let bi_shift_add = w.len();
    // (x0=dst, x1=src, x2=shift)
    ldr32(w, 9, 1, 8);
    mov_imm64(w, 10, 0); // i
    mov_imm64(w, 11, 0); // carry
    let sha_lp = w.len();
    cmp(w, 10, 9);
    let sha_c = bcond_ph(w, 2);
    add(w, 12, 2, 10);
    load_limb(w, 13, 0, 12, 15);
    load_limb(w, 14, 1, 10, 15);
    add(w, 13, 13, 14);
    add(w, 13, 13, 11);
    store_limb(w, 0, 12, 13, 15);
    lsr_imm(w, 11, 13, 32);
    add_imm(w, 10, 10, 1);
    b_to(w, sha_lp);
    patch_bcond_here(w, sha_c);
    add(w, 12, 2, 9);
    let sha_cl = w.len();
    let sha_dn = cbz_ph(w, 11);
    load_limb(w, 13, 0, 12, 15);
    add(w, 13, 13, 11);
    store_limb(w, 0, 12, 13, 15);
    lsr_imm(w, 11, 13, 32);
    add_imm(w, 12, 12, 1);
    b_to(w, sha_cl);
    patch_cbz_here(w, sha_dn, 11);
    ret(w);

    let mul_fn = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    stp_pre(w, 23, 24);
    stp_pre(w, 25, 26);
    stp_pre(w, 27, 28);
    sub_imm(w, 31, 31, 64); // [sp+0..48]: a0,a1,b0,b1,z0,z2,m,sign
    mov(w, 19, 0); // a
    mov(w, 20, 1); // b
    ldr32(w, 21, 19, 8); // la
    ldr32(w, 22, 20, 8); // lb
    ldr32(w, 9, 19, 12);
    ldr32(w, 10, 20, 12);
    eor(w, 23, 9, 10); // res_sign
    let mu_z1 = cbz_ph(w, 21);
    let mu_z2 = cbz_ph(w, 22);

    // Adaptive Karatsuba if la >= 32 && lb >= 32
    cmp_imm(w, 21, 32);
    let mu_s1 = bcond_ph(w, 3);
    cmp_imm(w, 22, 32);
    let mu_s2 = bcond_ph(w, 3);

    mov(w, 24, 21);
    cmp(w, 21, 22);
    let mu_mk = bcond_ph(w, 2);
    mov(w, 24, 22);
    patch_bcond_here(w, mu_mk);
    add_imm(w, 24, 24, 1);
    lsr_imm(w, 24, 24, 1); // m

    mov(w, 0, 19); mov_imm64(w, 1, 0); mov(w, 2, 24); bl_to(w, bi_slice); mov(w, 25, 0); // a0
    mov(w, 0, 19); mov(w, 1, 24); mov(w, 2, 21); bl_to(w, bi_slice); mov(w, 26, 0); // a1
    mov(w, 0, 20); mov_imm64(w, 1, 0); mov(w, 2, 24); bl_to(w, bi_slice); mov(w, 27, 0); // b0
    mov(w, 0, 20); mov(w, 1, 24); mov(w, 2, 22); bl_to(w, bi_slice); mov(w, 28, 0); // b1

    mov(w, 0, 25); mov(w, 1, 27); bl_to(w, mul_fn); str64(w, 0, 31, 0); // z0
    mov(w, 0, 26); mov(w, 1, 28); bl_to(w, mul_fn); str64(w, 0, 31, 8); // z2
    mov(w, 0, 25); mov(w, 1, 26); mov_imm64(w, 2, 0); bl_to(w, add_abs); mov(w, 25, 0);
    mov(w, 0, 27); mov(w, 1, 28); mov_imm64(w, 2, 0); bl_to(w, add_abs);
    mov(w, 1, 0); mov(w, 0, 25); bl_to(w, mul_fn);
    ldr64(w, 1, 31, 0); mov_imm64(w, 2, 0); bl_to(w, sub_abs);
    ldr64(w, 1, 31, 8); mov_imm64(w, 2, 0); bl_to(w, sub_abs);
    mov(w, 25, 0); // z1

    add(w, 0, 21, 22); mov(w, 1, 23); bl_to(w, bi_alloc); mov(w, 26, 0); // out
    mov(w, 0, 26); ldr64(w, 1, 31, 0); mov_imm64(w, 2, 0); bl_to(w, bi_shift_add);
    mov(w, 0, 26); mov(w, 1, 25); mov(w, 2, 24); bl_to(w, bi_shift_add);
    mov(w, 0, 26); ldr64(w, 1, 31, 8); add(w, 2, 24, 24); bl_to(w, bi_shift_add);
    mov(w, 0, 26); bl_to(w, bi_norm);
    let mu_r1 = b_ph(w);

    // Schoolbook
    patch_bcond_here(w, mu_s1);
    patch_bcond_here(w, mu_s2);
    add(w, 0, 21, 22); mov(w, 1, 23); bl_to(w, bi_alloc);
    mov_imm64(w, 9, 0); // i
    let ms_i = w.len();
    cmp(w, 9, 21);
    let ms_dn = bcond_ph(w, 2);
    load_limb(w, 10, 19, 9, 15); // ai
    mov_imm64(w, 11, 0); // carry
    mov_imm64(w, 12, 0); // j
    let ms_j = w.len();
    cmp(w, 12, 22);
    let ms_jd = bcond_ph(w, 2);
    load_limb(w, 13, 20, 12, 15);
    mul(w, 13, 13, 10);
    add(w, 14, 9, 12);
    load_limb(w, 16, 0, 14, 15);
    add(w, 13, 13, 16);
    add(w, 13, 13, 11);
    store_limb(w, 0, 14, 13, 15);
    lsr_imm(w, 11, 13, 32);
    add_imm(w, 12, 12, 1);
    b_to(w, ms_j);
    patch_bcond_here(w, ms_jd);
    add(w, 14, 9, 22);
    store_limb(w, 0, 14, 11, 15);
    add_imm(w, 9, 9, 1);
    b_to(w, ms_i);
    patch_bcond_here(w, ms_dn);
    bl_to(w, bi_norm);
    let mu_r2 = b_ph(w);

    patch_cbz_here(w, mu_z1, 21);
    patch_cbz_here(w, mu_z2, 22);
    mov_imm64(w, 0, 0); mov_imm64(w, 1, 0); bl_to(w, bi_alloc);

    patch_b_here(w, mu_r1);
    patch_b_here(w, mu_r2);
    add_imm(w, 31, 31, 64);
    ldp_post(w, 27, 28);
    ldp_post(w, 25, 26);
    ldp_post(w, 23, 24);
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 10. `bi_div_rem(x0=a, x1=b, x2=want_rem) -> x0` (1-limb + Knuth D)
    let div_rem = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    stp_pre(w, 23, 24);
    stp_pre(w, 25, 26);
    stp_pre(w, 27, 28);
    sub_imm(w, 31, 31, 64); // [sp+0]=a, [sp+8]=b, [sp+16]=want_rem, [sp+24]=q, [sp+32]=s, [sp+40]=rs, [sp+48]=v1, [sp+56]=v2
    str64(w, 0, 31, 0);
    str64(w, 1, 31, 8);
    str64(w, 2, 31, 16);
    ldr32(w, 21, 0, 8); // m
    ldr32(w, 22, 1, 8); // n

    let dr_nz = cbnz_ph(w, 22);
    let dr_dz = cbz_ph(w, 2);
    b_to(w, raise_rem_zero_word);
    patch_cbz_here(w, dr_dz, 2);
    b_to(w, raise_div_zero_word);
    patch_cbnz_here(w, dr_nz, 22);

    bl_to(w, cmp_abs);
    let dr_ge = tbz_sign(w, 0);
    ldr64(w, 9, 31, 16);
    let dr_rz = cbz_ph(w, 9);
    ldr64(w, 0, 31, 0);
    let dr_r1 = b_ph(w);
    patch_cbz_here(w, dr_rz, 9);
    mov_imm64(w, 0, 0); mov_imm64(w, 1, 0); bl_to(w, bi_alloc);
    let dr_r2 = b_ph(w);
    patch_tb_here(w, dr_ge);

    // 1-limb divisor fast path
    cmp_imm(w, 22, 1);
    let dr_ml = bcond_ph(w, 1);
    ldr64(w, 19, 31, 0); // a
    ldr64(w, 20, 31, 8); // b
    ldr32(w, 9, 19, 12);
    ldr32(w, 10, 20, 12);
    eor(w, 1, 9, 10);
    mov(w, 0, 21);
    bl_to(w, bi_alloc);
    mov(w, 23, 0); // q
    ldr32(w, 24, 20, 16); // d
    mov_imm64(w, 25, 0); // rem
    mov(w, 9, 21); // i = m
    let d1_lp = w.len();
    let d1_dn = cbz_ph(w, 9);
    sub_imm(w, 9, 9, 1);
    lsl_imm(w, 10, 25, 32);
    load_limb(w, 11, 19, 9, 13);
    orr(w, 10, 10, 11);
    udiv(w, 12, 10, 24);
    msub(w, 25, 12, 24, 10);
    store_limb(w, 23, 9, 12, 13);
    b_to(w, d1_lp);
    patch_cbz_here(w, d1_dn, 9);
    ldr64(w, 9, 31, 16);
    let d1_q = cbz_ph(w, 9);
    mov_imm64(w, 0, 1); ldr32(w, 1, 19, 12); bl_to(w, bi_alloc);
    str32(w, 25, 0, 16);
    bl_to(w, bi_norm);
    let dr_r3 = b_ph(w);
    patch_cbz_here(w, d1_q, 9);
    mov(w, 0, 23); bl_to(w, bi_norm);
    let dr_r4 = b_ph(w);

    // Knuth Algorithm D (n >= 2)
    patch_bcond_here(w, dr_ml);
    ldr64(w, 20, 31, 8); // b
    sub_imm(w, 9, 22, 1);
    load_limb(w, 10, 20, 9, 11);
    clz32(w, 25, 10); // s
    mov_imm64(w, 9, 32);
    sub(w, 26, 9, 25); // rs
    str64(w, 25, 31, 32);
    str64(w, 26, 31, 40);

    mov(w, 0, 22); mov_imm64(w, 1, 0); bl_to(w, bi_alloc); mov(w, 20, 0); // vn
    add_imm(w, 0, 21, 1); mov_imm64(w, 1, 0); bl_to(w, bi_alloc); mov(w, 19, 0); // un
    ldr64(w, 9, 31, 0); ldr32(w, 10, 9, 12);
    ldr64(w, 9, 31, 8); ldr32(w, 11, 9, 12);
    eor(w, 1, 10, 11);
    sub(w, 0, 21, 22); add_imm(w, 0, 0, 1);
    bl_to(w, bi_alloc);
    str64(w, 0, 31, 24); // q

    // Normalize vn, un
    ldr64(w, 23, 31, 0); // orig a
    ldr64(w, 24, 31, 8); // orig b
    let kd_sh = cbnz_ph(w, 25);
    mov_imm64(w, 9, 0);
    let cpv = w.len(); cmp(w, 9, 22); let cpvd = bcond_ph(w, 2);
    load_limb(w, 10, 24, 9, 11); store_limb(w, 20, 9, 10, 11); add_imm(w, 9, 9, 1); b_to(w, cpv);
    patch_bcond_here(w, cpvd);
    mov_imm64(w, 9, 0);
    let cpu = w.len(); cmp(w, 9, 21); let cpud = bcond_ph(w, 2);
    load_limb(w, 10, 23, 9, 11); store_limb(w, 19, 9, 10, 11); add_imm(w, 9, 9, 1); b_to(w, cpu);
    patch_bcond_here(w, cpud);
    let kd_nd = b_ph(w);

    patch_cbnz_here(w, kd_sh, 25);
    sub_imm(w, 9, 22, 1);
    let sv = w.len(); let svl = cbz_ph(w, 9);
    load_limb(w, 10, 24, 9, 13); lslv32(w, 10, 10, 25);
    sub_imm(w, 11, 9, 1); load_limb(w, 12, 24, 11, 13); lsrv32(w, 12, 12, 26);
    orr(w, 10, 10, 12); store_limb(w, 20, 9, 10, 13); mov(w, 9, 11); b_to(w, sv);
    patch_cbz_here(w, svl, 9);
    ldr32(w, 10, 24, 16); lslv32(w, 10, 10, 25); str32(w, 10, 20, 16);

    sub_imm(w, 9, 21, 1);
    load_limb(w, 10, 23, 9, 13); lsrv32(w, 10, 10, 26); store_limb(w, 19, 21, 10, 13);
    let su = w.len(); let sul = cbz_ph(w, 9);
    load_limb(w, 10, 23, 9, 13); lslv32(w, 10, 10, 25);
    sub_imm(w, 11, 9, 1); load_limb(w, 12, 23, 11, 13); lsrv32(w, 12, 12, 26);
    orr(w, 10, 10, 12); store_limb(w, 19, 9, 10, 13); mov(w, 9, 11); b_to(w, su);
    patch_cbz_here(w, sul, 9);
    ldr32(w, 10, 23, 16); lslv32(w, 10, 10, 25); str32(w, 10, 19, 16);
    patch_b_here(w, kd_nd);

    // Cache v1 = x27, v2 = x28
    sub_imm(w, 9, 22, 1); load_limb(w, 27, 20, 9, 10);
    sub_imm(w, 9, 22, 2); load_limb(w, 28, 20, 9, 10);

    // Main loop j = m - n down to 0 in x23
    sub(w, 23, 21, 22);
    let jl = w.len();
    let jd = tbnz_sign(w, 23);

    // D3: qhat = x24, rhat = x25
    add(w, 9, 23, 22);
    load_limb(w, 10, 19, 9, 12); lsl_imm(w, 10, 10, 32);
    sub_imm(w, 9, 9, 1); load_limb(w, 11, 19, 9, 12); orr(w, 10, 10, 11);
    udiv(w, 24, 10, 27);
    msub(w, 25, 24, 27, 10);
    sub_imm(w, 9, 9, 1); load_limb(w, 26, 19, 9, 12); // un[j+n-2]
    let rf = w.len();
    mov_imm64(w, 9, 0x1_0000_0000);
    cmp(w, 24, 9);
    let rf_dec = bcond_ph(w, 2); // b.hs
    mul(w, 10, 24, 28);
    lsl_imm(w, 11, 25, 32); orr(w, 11, 11, 26);
    cmp(w, 10, 11);
    let rf_dn1 = bcond_ph(w, 9); // b.ls
    patch_bcond_here(w, rf_dec);
    sub_imm(w, 24, 24, 1);
    add(w, 25, 25, 27);
    mov_imm64(w, 9, 0x1_0000_0000);
    cmp(w, 25, 9);
    let rf_dn2 = bcond_ph(w, 2);
    b_to(w, rf);
    patch_bcond_here(w, rf_dn1);
    patch_bcond_here(w, rf_dn2);

    // D4: Multiply-subtract
    mov_imm64(w, 25, 0); // k
    mov_imm64(w, 9, 0); // i
    mov_imm64(w, 16, 0xFFFF_FFFF);
    let d4 = w.len();
    cmp(w, 9, 22);
    let d4d = bcond_ph(w, 2);
    load_limb(w, 10, 20, 9, 15);
    mul(w, 10, 10, 24); // p
    add(w, 11, 23, 9);
    load_limb(w, 12, 19, 11, 15);
    sub(w, 12, 12, 25);
    and(w, 13, 10, 16);
    sub(w, 12, 12, 13); // t
    store_limb(w, 19, 11, 12, 15);
    lsr_imm(w, 10, 10, 32);
    asr_imm(w, 12, 12, 32);
    sub(w, 25, 10, 12);
    add_imm(w, 9, 9, 1);
    b_to(w, d4);
    patch_bcond_here(w, d4d);

    add(w, 11, 23, 22);
    load_limb(w, 12, 19, 11, 15);
    sub(w, 12, 12, 25); // t
    store_limb(w, 19, 11, 12, 15);

    // D5/D6
    ldr64(w, 14, 31, 24); // q
    store_limb(w, 14, 23, 24, 15);
    let d6s = tbz_sign(w, 12);
    sub_imm(w, 24, 24, 1);
    store_limb(w, 14, 23, 24, 15);
    mov_imm64(w, 25, 0); // carry
    mov_imm64(w, 9, 0);
    let d6l = w.len();
    cmp(w, 9, 22);
    let d6d = bcond_ph(w, 2);
    add(w, 11, 23, 9);
    load_limb(w, 10, 19, 11, 15);
    load_limb(w, 13, 20, 9, 15);
    add(w, 10, 10, 13);
    add(w, 10, 10, 25);
    store_limb(w, 19, 11, 10, 15);
    lsr_imm(w, 25, 10, 32);
    add_imm(w, 9, 9, 1);
    b_to(w, d6l);
    patch_bcond_here(w, d6d);
    add(w, 11, 23, 22);
    load_limb(w, 10, 19, 11, 15);
    add(w, 10, 10, 25);
    store_limb(w, 19, 11, 10, 15);
    patch_tb_here(w, d6s);

    sub_imm(w, 23, 23, 1);
    b_to(w, jl);
    patch_tb_here(w, jd);

    // Return q or rem
    ldr64(w, 9, 31, 16);
    let kdq = cbz_ph(w, 9);
    mov(w, 0, 22);
    ldr64(w, 9, 31, 0); ldr32(w, 1, 9, 12);
    bl_to(w, bi_alloc);
    mov(w, 23, 0); // rem
    ldr64(w, 25, 31, 32); // s
    ldr64(w, 26, 31, 40); // rs
    let kdu = cbnz_ph(w, 25);
    mov_imm64(w, 9, 0);
    let cpr = w.len(); cmp(w, 9, 22); let cprd = bcond_ph(w, 2);
    load_limb(w, 10, 19, 9, 11); store_limb(w, 23, 9, 10, 11); add_imm(w, 9, 9, 1); b_to(w, cpr);
    patch_bcond_here(w, cprd);
    let kdrd = b_ph(w);

    patch_cbnz_here(w, kdu, 25);
    mov_imm64(w, 9, 0);
    sub_imm(w, 14, 22, 1);
    let rlp = w.len(); cmp(w, 9, 14); let rld = bcond_ph(w, 2);
    load_limb(w, 10, 19, 9, 13); lsrv32(w, 10, 10, 25);
    add_imm(w, 11, 9, 1); load_limb(w, 12, 19, 11, 13); lslv32(w, 12, 12, 26);
    orr(w, 10, 10, 12); store_limb(w, 23, 9, 10, 13); mov(w, 9, 11); b_to(w, rlp);
    patch_bcond_here(w, rld);
    load_limb(w, 10, 19, 14, 13); lsrv32(w, 10, 10, 25); store_limb(w, 23, 14, 10, 13);
    patch_b_here(w, kdrd);
    mov(w, 0, 23); bl_to(w, bi_norm);
    let dr_r5 = b_ph(w);

    patch_cbz_here(w, kdq, 9);
    ldr64(w, 0, 31, 24); bl_to(w, bi_norm);

    for j in [dr_r1, dr_r2, dr_r3, dr_r4, dr_r5] { patch_b_here(w, j); }
    add_imm(w, 31, 31, 64);
    ldp_post(w, 27, 28);
    ldp_post(w, 25, 26);
    ldp_post(w, 23, 24);
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 11. `bi_pow(x0=base, x1=exp) -> x0`
    let pow = w.len();
    // Reject negative exponents and exponents > u32::MAX cleanly (prevents OOM/hang on exp < 0).
    lsr_imm(w, 9, 1, 32);
    cmp_imm(w, 9, 0);
    let pw_bad_exp = bcond_ph(w, 1); // b.ne
    patch_bcond(w, pw_bad_exp, raise_range_word);
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    mov(w, 19, 0);
    mov(w, 20, 1);
    mov_imm64(w, 0, 1); bl_to(w, from_i64); mov(w, 21, 0);
    let pwl = w.len();
    let pwd1 = cbz_ph(w, 20);
    mov_imm64(w, 9, 1); and(w, 9, 20, 9);
    let pwe = cbz_ph(w, 9);
    mov(w, 0, 21); mov(w, 1, 19); bl_to(w, mul_fn); mov(w, 21, 0);
    patch_cbz_here(w, pwe, 9);
    lsr_imm(w, 20, 20, 1);
    let pwd2 = cbz_ph(w, 20);
    mov(w, 0, 19); mov(w, 1, 19); bl_to(w, mul_fn); mov(w, 19, 0);
    b_to(w, pwl);
    patch_cbz_here(w, pwd1, 20);
    patch_cbz_here(w, pwd2, 20);
    mov(w, 0, 21);
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 12. `bi_to_string(x0=b) -> x0 (*String)` (base-10^9 chunked!)
    let to_string = w.len();
    stp_pre(w, 29, 30);
    stp_pre(w, 19, 20);
    stp_pre(w, 21, 22);
    stp_pre(w, 23, 24);
    stp_pre(w, 25, 26);
    mov(w, 19, 0);
    ldr32(w, 21, 19, 8); // wlen
    ldr32(w, 22, 19, 12); // sign
    let ts_nz = cbnz_ph(w, 21);
    mov_imm64(w, 0, 24); bl_to(w, bump_alloc_word);
    mov_imm64(w, 9, STRING_HEADER); str64(w, 9, 0, 0);
    mov_imm64(w, 9, 1); str64(w, 9, 0, 8);
    mov_imm64(w, 9, u64::from(b'0')); w.push(0x3900_4009); // strb w9, [x0, #16]
    let ts_r0 = b_ph(w);

    patch_cbnz_here(w, ts_nz, 21);
    mov(w, 0, 21); mov_imm64(w, 1, 0); bl_to(w, bi_alloc); mov(w, 20, 0); // work
    mov_imm64(w, 9, 0);
    let tscp = w.len(); cmp(w, 9, 21); let tscpd = bcond_ph(w, 2);
    load_limb(w, 10, 19, 9, 11); store_limb(w, 20, 9, 10, 11); add_imm(w, 9, 9, 1); b_to(w, tscp);
    patch_bcond_here(w, tscpd);

    lsr_imm(w, 0, 21, 3); add(w, 0, 0, 21); add_imm(w, 0, 0, 2);
    mov_imm64(w, 1, 0); bl_to(w, bi_alloc); mov(w, 23, 0); // chunks
    mov_imm64(w, 24, 0); // nchunks
    mov_imm64(w, 25, 1_000_000_000);

    let tso = w.len();
    let tsod = cbz_ph(w, 21);
    mov_imm64(w, 9, 0); // rem
    mov(w, 10, 21); // i
    let tsi = w.len();
    let tsid = cbz_ph(w, 10);
    sub_imm(w, 10, 10, 1);
    lsl_imm(w, 11, 9, 32);
    load_limb(w, 12, 20, 10, 14);
    orr(w, 11, 11, 12);
    udiv(w, 13, 11, 25);
    msub(w, 9, 13, 25, 11);
    store_limb(w, 20, 10, 13, 14);
    b_to(w, tsi);
    patch_cbz_here(w, tsid, 10);
    store_limb(w, 23, 24, 9, 14);
    add_imm(w, 24, 24, 1);
    let tstr = w.len();
    let tstd1 = cbz_ph(w, 21);
    sub_imm(w, 10, 21, 1);
    load_limb(w, 11, 20, 10, 14);
    let tstd2 = cbnz_ph(w, 11);
    mov(w, 21, 10);
    b_to(w, tstr);
    patch_cbz_here(w, tstd1, 21);
    patch_cbnz_here(w, tstd2, 11);
    b_to(w, tso);
    patch_cbz_here(w, tsod, 21);

    // top = chunks[nchunks-1], count top_digits in x26
    sub_imm(w, 9, 24, 1);
    load_limb(w, 25, 23, 9, 10); // top
    mov_imm64(w, 26, 1);
    mov(w, 10, 25);
    mov_imm64(w, 11, 10);
    let tsc = w.len();
    cmp_imm(w, 10, 10);
    let tscd = bcond_ph(w, 3);
    udiv(w, 10, 10, 11);
    add_imm(w, 26, 26, 1);
    b_to(w, tsc);
    patch_bcond_here(w, tscd);

    // total_len = sign + top_digits + (nchunks-1)*9 in x21
    sub_imm(w, 9, 24, 1);
    mov_imm64(w, 10, 9);
    mul(w, 9, 9, 10);
    add(w, 9, 9, 26);
    add(w, 21, 9, 22);
    add_imm(w, 0, 21, 24);
    bl_to(w, bump_alloc_word);
    mov(w, 19, 0); // out String
    mov_imm64(w, 9, STRING_HEADER); str64(w, 9, 19, 0);
    str64(w, 21, 19, 8);
    let tsns = cbz_ph(w, 22);
    mov_imm64(w, 9, u64::from(b'-'));
    w.push(0x3900_4269); // strb w9, [x19, #16]
    patch_cbz_here(w, tsns, 22);

    // Fill backward from x9 = out + 16 + total_len
    add_imm(w, 9, 19, 16);
    add(w, 9, 9, 21);
    mov_imm64(w, 10, 10);
    mov_imm64(w, 11, 0); // chunk idx
    sub_imm(w, 12, 24, 1);
    let tscl = w.len();
    cmp(w, 11, 12);
    let tstop = bcond_ph(w, 2);
    load_limb(w, 13, 23, 11, 15);
    mov_imm64(w, 14, 9);
    let tsd9 = w.len();
    udiv(w, 15, 13, 10);
    msub(w, 16, 15, 10, 13);
    add_imm(w, 16, 16, u32::from(b'0'));
    sub_imm(w, 9, 9, 1);
    w.push(0x3900_0130); // strb w16, [x9]
    mov(w, 13, 15);
    sub_imm(w, 14, 14, 1);
    let tsd9d = cbz_ph(w, 14);
    b_to(w, tsd9);
    patch_cbz_here(w, tsd9d, 14);
    add_imm(w, 11, 11, 1);
    b_to(w, tscl);

    patch_bcond_here(w, tstop);
    mov(w, 13, 25);
    mov(w, 14, 26);
    let tsdt = w.len();
    udiv(w, 15, 13, 10);
    msub(w, 16, 15, 10, 13);
    add_imm(w, 16, 16, u32::from(b'0'));
    sub_imm(w, 9, 9, 1);
    w.push(0x3900_0130);
    mov(w, 13, 15);
    sub_imm(w, 14, 14, 1);
    let tsdtd = cbz_ph(w, 14);
    b_to(w, tsdt);
    patch_cbz_here(w, tsdtd, 14);

    mov(w, 0, 19);
    patch_b_here(w, ts_r0);
    ldp_post(w, 25, 26);
    ldp_post(w, 23, 24);
    ldp_post(w, 21, 22);
    ldp_post(w, 19, 20);
    ldp_post(w, 29, 30);
    ret(w);

    // 11. hash(x0 = a) -> x0: u64 (O(limbs) zero-alloc FNV-1a + SplitMix64)
    let hash = w.len();
    ldr32(w, 1, 0, 8);  // len
    ldr32(w, 2, 0, 12); // sign
    mov_imm64(w, 3, 0xcbf29ce484222325_u64);
    mov_imm64(w, 4, 0x100000001b3_u64);
    eor(w, 3, 3, 2);
    mul(w, 3, 3, 4);
    mov_imm64(w, 5, 0);
    let hloop = w.len();
    cmp(w, 5, 1);
    let hdone = bcond_ph(w, 2); // b.hs done
    load_limb(w, 6, 0, 5, 9);
    eor(w, 3, 3, 6);
    mul(w, 3, 3, 4);
    add_imm(w, 5, 5, 1);
    b_to(w, hloop);
    patch_bcond_here(w, hdone);
    lsr_imm(w, 6, 3, 30);
    eor(w, 3, 3, 6);
    mov_imm64(w, 4, 0xbf58476d1ce4e5b9_u64);
    mul(w, 3, 3, 4);
    lsr_imm(w, 6, 3, 27);
    eor(w, 3, 3, 6);
    mov_imm64(w, 4, 0x94d049bb133111eb_u64);
    mul(w, 3, 3, 4);
    lsr_imm(w, 6, 3, 31);
    eor(w, 0, 3, 6);
    ret(w);

    Aarch64BigIntRuntime {
        from_i64,
        to_i64,
        neg,
        cmp: cmp_fn,
        add: add_fn,
        sub: sub_fn,
        mul: mul_fn,
        div_rem,
        pow,
        to_string,
        hash,
    }
}
