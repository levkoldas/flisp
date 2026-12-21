use super::*;
use flisp_ir::ByteTransform;

#[derive(Default)]
pub(super) struct DecimalSites {
    floats: Vec<usize>,
    wide_integers: Vec<usize>,
    padded_integers: Vec<usize>,
    loads: Vec<(usize, usize)>,
}

impl X86_64Codegen {
    pub(super) fn emit_buffer_transfer(
        &mut self,
        plan: &flisp_ir::BufferTransfer,
        locations: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) -> [Option<usize>; 7] {
        use flisp_ir::CopyOperand::{Immediate, Value};
        let load = |cg: &mut Self, operand, reg| match operand {
            Immediate(k) => cg.emit_mov_ri64(reg, k as i64),
            Value(v) => cg.load_val(v, reg, locations, slots),
        };
        self.annotate(format_args!("  ; [SSE2 buffer transfer stride={} {:?}]\n", plan.stride, plan.source));
        let mut fallback = [None; 7];
        load(self, plan.high, RAX);
        if plan.low != Immediate(0) {
            load(self, plan.low, R10);
            self.emit_sub_rr(RAX, R10);
            fallback[0] = Some(self.emit_jcc_rel32_placeholder(0x82));
        }
        self.emit_cmp_ri8(RAX, plan.min_elements() as i8);
        fallback[1] = Some(self.emit_jcc_rel32_placeholder(0x82));
        let scale = plan.stride.trailing_zeros() as u8;
        if scale != 0 {
            self.code.extend([0x48, 0xc1, 0xe0, scale]);
        }
        self.code.extend([0x66, 0x48, 0x0f, 0x6e, 0xd0]);
        for (stream, ptr, guard) in [(plan.source.stream(), R10, 2), (Some(plan.destination), R11, 4)] {
            let Some(stream) = stream else { continue };
            load(self, plan.high, RAX);
            if stream.offset != Immediate(0) {
                match stream.offset {
                    Immediate(k) if k <= 127 => self.emit_add_ri8(RAX, k as i8),
                    operand => {
                        load(self, operand, ptr);
                        self.emit_add_rr(RAX, ptr);
                    }
                }
                fallback[guard] = Some(self.emit_jcc_rel32_placeholder(0x82));
            }
            self.load_val(stream.base, ptr, locations, slots);
            let disp = if stream.data_pointer {
                0
            } else {
                self.emit_cmp_rm(RAX, ptr, 8);
                fallback[guard + 1] = Some(self.emit_jcc_rel32_placeholder(0x87));
                16
            };
            self.emit_rex(true, ptr, RAX, ptr);
            self.code.push(0x8d);
            self.emit_sib_disp(ptr, ptr, RAX, scale, disp);
        }
        self.code.extend([0x66, 0x48, 0x0f, 0x7e, 0xd0]);
        let (backward, check_overlap) = match plan.source {
            flisp_ir::TransferSource::Copy { backward, check_overlap, .. } => (backward, check_overlap),
            flisp_ir::TransferSource::Fill(seed) => {
                if seed == Immediate(0) {
                    self.emit_affine_xmm_rr(0xef, 0, 0);
                } else {
                    load(self, seed, R10);
                    self.emit_sse2_splat(0, R10, u32::from(scale));
                }
                self.emit_mov_rr(R10, R11);
                self.emit_sub_rr(R10, RAX);
                let tails = [4, 8].map(|bytes| {
                    if plan.stride > bytes { return None; }
                    self.emit_cmp_ri8(RAX, bytes as i8 * 2);
                    let larger = self.emit_jcc_rel32_placeholder(0x83);
                    if bytes == 4 {
                        self.code.extend([0x66, 0x41, 0x0f, 0x7e, 0x02]);
                        self.code.extend([0x66, 0x41, 0x0f, 0x7e, 0x43, 0xfc]);
                    } else {
                        self.emit_affine_mem(R10, None, 0, false, true);
                        self.emit_affine_mem(R11, None, -8, false, true);
                    }
                    let done = self.emit_jcc_rel32_placeholder(0x82);
                    self.patch_rel32(larger, self.code.len());
                    Some(done)
                });
                self.emit_cmp_ri8(RAX, 64);
                let short = self.emit_jcc_rel32_placeholder(0x82);
                let wide = self.code.len();
                for offset in [0, 16, 32, 48] {
                    self.emit_affine_mem(R10, None, offset, false, false);
                }
                self.emit_add_ri8(R10, 64);
                self.emit_sub_ri8(RAX, 64);
                self.emit_cmp_ri8(RAX, 64);
                let more = self.emit_jcc_rel32_placeholder(0x83);
                self.patch_rel32(more, wide);
                self.patch_rel32(short, self.code.len());
                self.emit_sub_ri8(R11, 16);
                self.emit_cmp_rr(R10, R11);
                let last = self.emit_jcc_rel32_placeholder(0x83);
                let narrow = self.code.len();
                self.emit_affine_mem(R10, None, 0, false, false);
                self.emit_add_ri8(R10, 16);
                self.emit_cmp_rr(R10, R11);
                let more = self.emit_jcc_rel32_placeholder(0x82);
                self.patch_rel32(more, narrow);
                self.patch_rel32(last, self.code.len());
                self.emit_affine_mem(R11, None, 0, false, false);
                for done in tails.into_iter().flatten() { self.patch_rel32(done, self.code.len()); }
                return fallback;
            }
        };
        if check_overlap {
            let (a, b) = if backward { (R10, R11) } else { (R11, R10) };
            self.emit_sub_rr(a, b);
            self.emit_cmp_rr(a, RAX);
            fallback[6] = Some(self.emit_jcc_rel32_placeholder(0x82));
            self.emit_add_rr(a, b);
        }
        if backward {
            self.emit_sub_rr(R10, RAX);
            self.emit_sub_rr(R11, RAX);
            self.code.extend([0xf3, 0x41, 0x0f, 0x6f, 0x0a]);
            self.emit_sub_ri8(RAX, 16);
        } else {
            self.code.extend([0xf3, 0x41, 0x0f, 0x6f, 0x4a, 0xf0]);
            self.code.extend([0x48, 0xf7, 0xd8]);
        }
        let next = self.code.len();
        self.code.extend([0xf3, 0x41, 0x0f, 0x6f]);
        self.emit_sib(0, R10, RAX, 0);
        self.code.extend([0xf3, 0x41, 0x0f, 0x7f]);
        self.emit_sib(0, R11, RAX, 0);
        let cc = if backward {
            self.emit_sub_ri8(RAX, 16);
            0x77
        } else {
            self.emit_add_ri8(RAX, 16);
            self.emit_cmp_ri8(RAX, -16);
            0x7c
        };
        let rel = i8::try_from(next as isize - self.code.len() as isize - 2).unwrap();
        self.code.extend([cc, rel as u8, 0xf3, 0x41, 0x0f, 0x7f]);
        self.emit_modrm_disp(1, R11, if backward { 0 } else { -16 });
        fallback
    }

    pub(super) fn emit_byte_map(
        &mut self,
        map: &flisp_ir::ByteMap,
        locations: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) -> [usize; 2] {
        self.annotate(format_args!("  ; [SSE2 byte map {:?}]\n", map.transform));
        self.load_val(map.end, RAX, locations, slots);
        self.load_val(map.index, R11, locations, slots);
        self.emit_sub_rr(RAX, R11);
        let reversed = self.emit_jcc_rel32_placeholder(0x82);
        self.emit_cmp_ri8(RAX, 8);
        let scalar = self.emit_jcc_rel32_placeholder(0x82);
        let splat = |cg: &mut Self, reg, operand| match operand {
            flisp_ir::CopyOperand::Immediate(byte) => {
                cg.emit_mov_ri64(R10, byte as i64 * 0x0101_0101);
                cg.emit_sse2_splat(reg, R10, 2);
            }
            flisp_ir::CopyOperand::Value(v) => {
                let src = cg.load_to_reg_or(v, R10, locations, slots);
                cg.emit_sse2_splat(reg, src, 0);
            }
        };
        match map.transform {
            ByteTransform::Copy => {}
            ByteTransform::Shift { start, width, delta } => {
                for (reg, byte) in [(2, 128u8.wrapping_sub(start)), (3, width.wrapping_add(127)), (4, delta)] {
                    splat(self, reg, flisp_ir::CopyOperand::Immediate(byte.into()));
                }
            }
            ByteTransform::Replace { target, replacement } => {
                splat(self, 2, target);
                splat(self, 3, replacement);
                self.emit_affine_xmm_rr(0xef, 3, 2);
            }
        }
        self.load_val(map.source, R10, locations, slots);
        self.emit_add_rr(R10, R11);
        self.load_val(map.destination, R11, locations, slots);
        self.emit_cmp_ri8(RAX, 16);
        let wide = self.emit_jcc_rel32_placeholder(0x83);
        self.emit_map_packets(8, map.transform);
        self.code.push(0xe9);
        let done = self.code.len();
        self.code.extend([0; 4]);
        self.patch_rel32(wide, self.code.len());
        self.emit_map_packets(16, map.transform);
        self.patch_rel32(done, self.code.len());
        [reversed, scalar]
    }

    fn emit_map_packets(&mut self, width: i8, transform: ByteTransform) {
        let next = self.code.len();
        self.emit_sub_ri8(RAX, width);
        let full = self.emit_jcc_rel32_placeholder(0x83);
        self.emit_xor_rr(RAX, RAX);
        self.patch_rel32(full, self.code.len());
        let load = if width == 8 { 0x7e } else { 0x6f };
        self.code.extend([0xf3, 0x41, 0x0f, load]);
        self.emit_sib_disp8(0, R10, RAX, 0, 16);
        match transform {
            ByteTransform::Copy => {}
            ByteTransform::Shift { .. } => {
                self.emit_affine_xmm_rr(0x6f, 1, 0);
                self.emit_affine_xmm_rr(0xfc, 1, 2);
                self.emit_affine_xmm_rr(0x64, 1, 3);
                self.emit_affine_xmm_rr(0xdf, 1, 4);
                self.emit_affine_xmm_rr(0xfc, 0, 1);
            }
            ByteTransform::Replace { .. } => {
                self.emit_affine_xmm_rr(0x6f, 1, 0);
                self.emit_affine_xmm_rr(0x74, 1, 2);
                self.emit_affine_xmm_rr(0xdb, 1, 3);
                self.emit_affine_xmm_rr(0xef, 0, 1);
            }
        }
        let (prefix, store) = if width == 8 { (0x66, 0xd6) } else { (0xf3, 0x7f) };
        self.code.extend([prefix, 0x41, 0x0f, store]);
        self.emit_sib_disp8(0, R11, RAX, 0, 16);
        self.emit_test_rr(RAX, RAX);
        let more = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(more, next);
    }

    fn emit_forward_jump(&mut self) -> usize {
        self.code.push(0xe9);
        let at = self.code.len();
        self.code.extend([0; 4]);
        at
    }

    fn emit_decimal_trim(&mut self, trim: usize, retry: bool) {
        self.code.extend([0x41, 0x80, 0x3c, 0x03, b' ']);
        let leading = self.emit_jcc_rel32_placeholder(0x86);
        self.code.extend([0x41, 0x80, 0x7b, 7, b' ']);
        let clean = self.emit_jcc_rel32_placeholder(0x87);
        self.patch_rel32(leading, self.code.len());
        self.emit_call_local(trim);
        let valid = self.emit_jcc_rel32_placeholder(0x83);
        if retry {
            self.patch_rel32(clean, self.code.len());
            self.code.push(0xf9);
        }
        self.code.push(0xc3);
        if !retry { self.patch_rel32(clean, self.code.len()); }
        self.patch_rel32(valid, self.code.len());
    }

    fn emit_trim_helper(&mut self) {
        let empty = [false, true].map(|trailing| {
            let start = self.code.len();
            if trailing {
                self.code.extend([0x45, 0x0f, 0xb6, 0x53, 7]);
            } else {
                self.code.extend([0x45, 0x0f, 0xb6, 0x14, 0x03]);
            }
            self.code.extend([0x41, 0x80, 0xfa, b' ']);
            let space = self.emit_jcc_rel32_placeholder(0x84);
            self.code.extend([0x41, 0x83, 0xea, 9, 0x41, 0x83, 0xfa, 4]);
            let stop = self.emit_jcc_rel32_placeholder(0x87);
            self.patch_rel32(space, self.code.len());
            if trailing { self.emit_sub_ri8(R11, 1); }
            self.emit_add_ri8(RAX, 1);
            self.emit_cmp_ri8(RAX, 8);
            let more = self.emit_jcc_rel32_placeholder(0x85);
            self.patch_rel32(more, start);
            let empty = self.emit_forward_jump();
            self.patch_rel32(stop, self.code.len());
            empty
        });
        self.code.extend([0xf8, 0xc3]);
        for patch in empty { self.patch_rel32(patch, self.code.len()); }
        self.code.extend([0xf9, 0xc3]);
    }

    fn emit_decimal_sign(&mut self) -> usize {
        self.code.extend([0xf3, 0x41, 0x0f, 0x7e, 0x03]);
        self.emit_load_element_disp(R10, R11, RAX, &Type::Int(IntWidth::U8), 0);
        self.emit_sub_ri8(R10, b'+' as i8);
        self.code.extend([0x41, 0xf7, 0xc2, 0xfd, 0xff, 0xff, 0xff]);
        let unsigned = self.emit_jcc_rel32_placeholder(0x85);
        self.emit_add_ri8(RAX, 1);
        self.patch_rel32(unsigned, self.code.len());
        self.emit_cmp_ri8(RAX, 7);
        self.emit_jcc_rel32_placeholder(0x87)
    }

    fn emit_decimal_exponent(&mut self) -> [usize; 3] {
        self.emit_affine_xmm_rr(0xef, 4, 4);
        self.code.extend([0x45, 0x8b, 0x53, 0x03]);
        self.code.extend([0x41, 0x81, 0xe2, 0xdf, 0xdf, 0xdf, 0xdf]);
        self.code.extend([0x41, 0x81, 0xf2, b'E', b'E', b'E', b'E']);
        self.code.extend([0x66, 0x41, 0x0f, 0x6e, 0xca]);
        self.emit_affine_xmm_rr(0x74, 1, 4);
        self.code.extend([0x66, 0x44, 0x0f, 0xd7, 0xd1, 0x41, 0xf6, 0xc2, 15]);
        let plain = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_add_rr(RAX, R11);
        self.code.extend([0x66, 0x48, 0x0f, 0x6e, 0xe8]);
        self.code.extend([0x41, 0x0f, 0xb6, 0x43, 7]);
        self.emit_sub_ri8(RAX, b'0' as i8);
        self.emit_cmp_ri8(RAX, 9);
        let nondigit = self.emit_jcc_rel32_placeholder(0x87);
        self.code.extend([0x45, 0x0f, 0xb6, 0x53, 6]);
        self.emit_sub_ri8(R10, b'0' as i8);
        self.emit_cmp_ri8(R10, 9);
        let single = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_imul_rri32(R10, R10, 10);
        self.emit_add_rr(RAX, R10);
        self.emit_sub_ri8(R11, 1);
        self.code.extend([0x45, 0x0f, 0xb6, 0x53, 6]);
        self.emit_sub_ri8(R10, b'0' as i8);
        self.emit_cmp_ri8(R10, 9);
        let double = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_imul_rri32(R10, R10, 100);
        self.emit_add_rr(RAX, R10);
        self.emit_sub_ri8(R11, 1);
        for patch in [single, double] { self.patch_rel32(patch, self.code.len()); }
        self.code.extend([0x41, 0x80, 0x7b, 6, b'-']);
        let not_negative = self.emit_jcc_rel32_placeholder(0x85);
        self.code.extend([0xf7, 0xd8]);
        let negative = self.emit_forward_jump();
        self.patch_rel32(not_negative, self.code.len());
        self.code.extend([0x41, 0x80, 0x7b, 6, b'+']);
        let unsigned = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(negative, self.code.len());
        self.emit_sub_ri8(R11, 1);
        self.patch_rel32(unsigned, self.code.len());
        self.code.extend([0x45, 0x0f, 0xb6, 0x53, 6, 0x41, 0x83, 0xca, 0x20]);
        self.emit_cmp_ri8(R10, b'e' as i8);
        let marker = self.emit_jcc_rel32_placeholder(0x85);
        self.emit_sub_ri8(R11, 2);
        self.code.extend([0x66, 0x0f, 0x6e, 0xe0, 0x66, 0x48, 0x0f, 0x7e, 0xe8]);
        self.emit_sub_rr(RAX, R11);
        self.emit_cmp_ri8(RAX, 8);
        let empty = self.emit_jcc_rel32_placeholder(0x8d);
        self.patch_rel32(plain, self.code.len());
        [nondigit, marker, empty]
    }

    fn emit_decimal_point(&mut self) -> [usize; 2] {
        self.code.extend([0x66, 0x49, 0x0f, 0x7e, 0xcb]);
        self.emit_test_rr(R11, R11);
        let integer = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_cmp_ri8(RAX, 56);
        let point_only = self.emit_jcc_rel32_placeholder(0x84);
        self.code.extend([0x4d, 0x0f, 0xbc, 0xdb, 0x41, 0x83, 0xe3, 0xf8]);
        self.code.extend([0x66, 0x41, 0x0f, 0x6e, 0xd3]);
        let point = b'.'.wrapping_sub(b'0') - 9;
        self.emit_mov_ri64(RAX, i64::from(point));
        self.code.extend([0x66, 0x0f, 0x6e, 0xd8]);
        self.emit_affine_xmm_rr(0xf3, 3, 2);
        self.emit_affine_xmm_rr(0xef, 1, 3);
        self.code.extend([0x66, 0x48, 0x0f, 0x7e, 0xc8]);
        self.emit_test_rr(RAX, RAX);
        let invalid = self.emit_jcc_rel32_placeholder(0x85);
        self.emit_affine_xmm_rr(0x76, 1, 1);
        self.emit_affine_xmm_rr(0xf3, 1, 2);
        self.emit_affine_xmm_rr(0x6f, 2, 1);
        self.emit_affine_xmm_rr(0xdf, 1, 0);
        self.emit_affine_xmm_shift(true, 1, 8);
        self.emit_affine_xmm_shift(true, 2, 8);
        self.emit_affine_xmm_rr(0xdb, 0, 2);
        self.emit_affine_xmm_rr(0xeb, 0, 1);
        self.emit_shr_ri(R11, 3);
        self.code.extend([0x41, 0x83, 0xf3, 0x07]);
        self.patch_rel32(integer, self.code.len());
        [point_only, invalid]
    }

    fn emit_decimal_scale(&mut self) -> (usize, usize, usize) {
        let limit = (crate::runtime_abi::EXACT_POW10.len() - 1) as i8;
        self.code.extend([0x66, 0x0f, 0x7e, 0xe0, 0x41, 0x29, 0xc3]);
        let powers = self.emit_lea_rip_patchable(RAX);
        let unscaled = self.emit_jcc_rel32_placeholder(0x84);
        let multiply = self.emit_jcc_rel32_placeholder(0x88);
        self.emit_cmp_ri8(R11, limit);
        let small = self.emit_jcc_rel32_placeholder(0x87);
        self.code.extend([0xf2, 0x42, 0x0f, 0x5e, 0x04, 0xd8]);
        let divided = self.emit_forward_jump();
        self.patch_rel32(multiply, self.code.len());
        self.code.extend([0x41, 0xf7, 0xdb]);
        self.emit_cmp_ri8(R11, limit);
        let direct = self.emit_jcc_rel32_placeholder(0x86);
        self.emit_cmp_ri8(R11, 2 * limit);
        let large = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_sub_ri8(R11, limit);
        self.emit_affine_xmm_rr(0x6f, 1, 0);
        self.code.extend([0xf2, 0x42, 0x0f, 0x59, 0x0c, 0xd8]);
        self.code.extend([0x66, 0x0f, 0x2e, 0x88]);
        self.code.extend((8 * (i32::from(limit) + 1)).to_le_bytes());
        let inexact = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_affine_xmm_rr(0x6f, 0, 1);
        self.emit_mov_ri64(R11, i64::from(limit));
        self.patch_rel32(direct, self.code.len());
        self.code.extend([0xf2, 0x42, 0x0f, 0x59, 0x04, 0xd8]);
        for patch in [divided, unscaled] { self.patch_rel32(patch, self.code.len()); }
        self.code.extend([0x66, 0x48, 0x0f, 0x7e, 0xc0]);
        let sign = self.code.len();
        self.emit_cmp_ri8(R10, (b'-' - b'+') as i8);
        let positive = self.emit_jcc_rel32_placeholder(0x85);
        self.code.extend([0x48, 0x0f, 0xba, 0xf8, 0x3f]);
        self.patch_rel32(positive, self.code.len());
        self.code.extend([0xf8, 0xc3]);
        self.patch_rel32(inexact, self.code.len());
        self.emit_add_ri8(R11, limit);
        let restored = self.emit_forward_jump();
        self.patch_rel32(small, self.code.len());
        self.code.extend([0x41, 0xf7, 0xdb]);
        for patch in [large, restored] { self.patch_rel32(patch, self.code.len()); }
        self.code.extend([0xf2, 0x48, 0x0f, 0x2c, 0xc0]);
        (powers, sign, self.emit_forward_jump())
    }

    fn emit_decimal_product(&mut self, sign: usize) {
        use crate::runtime_abi::{MAX_DECIMAL_SCALE, MIN_DECIMAL_SCALE, decimal_binary_exponent, normalized_decimal_power};
        const STEP: i32 = 16;
        const BIAS: i32 = -MIN_DECIMAL_SCALE;
        const GROUPS: i32 = (MAX_DECIMAL_SCALE + BIAS) / STEP + 1;
        const EXPONENTS: i32 = (GROUPS + STEP) * 8;
        const HALF: i32 = 1 << 10;
        const ERROR: i32 = 3 << 2;
        self.annotate(format_args!("    ; [decimal product: normalized coarse and fine powers]\n"));
        self.emit_test_rr(RAX, RAX);
        let zero = self.emit_jcc_rel32_placeholder(0x84);
        self.patch_rel32(zero, sign);
        self.code.extend([0x41, 0x81, 0xc3]);
        self.code.extend(BIAS.to_le_bytes());
        self.emit_cmp_ri32(R11, MAX_DECIMAL_SCALE + BIAS);
        let outside = self.emit_jcc_rel32_placeholder(0x87);
        for reg in [RCX, RDX, R10] { self.emit_push(reg); }
        let factors = self.emit_lea_rip_patchable(R10);
        self.code.extend([0x48, 0x0f, 0xbd, 0xc8, 0x83, 0xf1, 63, 0x48, 0xd3, 0xe0]);
        self.emit_mov_rr(RDX, R11);
        self.emit_shr_ri(R11, STEP.trailing_zeros() as u8);
        self.code.extend([0x83, 0xe2, (STEP - 1) as u8]);
        for (index, offset) in [(R11, 0), (RDX, GROUPS)] {
            self.emit_rex(false, RCX, index, R10);
            self.code.push(0x2b);
            self.emit_sib_disp(RCX, R10, index, 2, EXPONENTS + offset * 4);
        }
        for (index, offset) in [(RDX, GROUPS), (R11, 0)] {
            if index == R11 { self.emit_mov_rr(RAX, RDX); }
            self.emit_rex(true, 4, index, R10);
            self.code.push(0xf7);
            self.emit_sib_disp(4, R10, index, 3, offset * 8);
        }
        self.code.extend([0x48, 0x0f, 0xbd, 0xc2, 0x29, 0xc1, 0xf7, 0xd9, 0x41, 0x89, 0xcb]);
        self.code.extend([0x89, 0xc1, 0x83, 0xf1, 63, 0x48, 0xd3, 0xe2]);
        self.code.extend([0x45, 0x85, 0xdb]);
        let normal = self.emit_jcc_rel32_placeholder(0x89);
        self.code.extend([0x44, 0x89, 0xd9, 0xf7, 0xd9]);
        self.emit_xor_rr(R11, R11);
        self.emit_cmp_ri8(RCX, f64::MANTISSA_DIGITS as i8);
        let tiny = self.emit_jcc_rel32_placeholder(0x87);
        self.code.extend([0x48, 0xd3, 0xea]);
        let shifted = self.emit_forward_jump();
        self.patch_rel32(tiny, self.code.len());
        self.emit_xor_rr(RDX, RDX);
        for patch in [normal, shifted] { self.patch_rel32(patch, self.code.len()); }
        self.emit_mov_rr(RAX, RDX);
        self.code.extend([0x81, 0xe2]);
        self.code.extend((2 * HALF - 1).to_le_bytes());
        self.emit_sub_ri32(RDX, HALF - ERROR);
        self.emit_cmp_ri8(RDX, ERROR as i8);
        for reg in [R10, RDX, RCX] { self.emit_pop(reg); }
        let ambiguous = self.emit_jcc_rel32_placeholder(0x86);
        self.emit_cmp_ri32(R11, 2045);
        let extreme = self.emit_jcc_rel32_placeholder(0x87);
        self.code.extend([0x49, 0xc1, 0xe3, 52]);
        self.emit_shr_ri(RAX, 11);
        self.code.extend([0x4c, 0x11, 0xd8]);
        let rounded = self.emit_forward_jump();
        self.patch_rel32(rounded, sign);
        self.patch_rel32(outside, self.code.len());
        self.emit_mov_ri64(RAX, 0);
        self.code.extend([0x45, 0x85, 0xdb]);
        let underflow = self.emit_jcc_rel32_placeholder(0x88);
        self.patch_rel32(underflow, sign);
        self.patch_rel32(extreme, self.code.len());
        self.emit_mov_ri64(RAX, f64::INFINITY.to_bits() as i64);
        let overflow = self.emit_forward_jump();
        self.patch_rel32(overflow, sign);
        self.patch_rel32(ambiguous, self.code.len());
        self.code.extend([0xf9, 0xc3]);
        self.code.resize(self.code.len().next_multiple_of(8), 0);
        self.patch_rel32(factors, self.code.len());
        let scales = (MIN_DECIMAL_SCALE..=MAX_DECIMAL_SCALE).step_by(STEP as usize).chain(0..STEP);
        for q in scales.clone() { self.code.extend(normalized_decimal_power(q).to_le_bytes()); }
        for (i, q) in scales.enumerate() {
            let offset = if i < GROUPS as usize { 1024 } else { 0 };
            self.code.extend((decimal_binary_exponent(q) + offset).to_le_bytes());
        }
    }

    fn emit_float_prefix(&mut self) {
        self.emit_push(RCX);
        self.emit_affine_xmm_rr(0xef, 3, 3);
        let next = self.code.len();
        self.emit_load_element_disp(RCX, R11, RAX, &Type::Int(IntWidth::U8), -8);
        self.emit_cmp_ri8(RCX, b'.' as i8);
        let point = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_sub_ri8(RCX, b'0' as i8);
        self.emit_cmp_ri8(RCX, 9);
        let invalid = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_imul_rri32(R10, R10, 10);
        self.emit_add_rr(R10, RCX);
        let digit = self.emit_forward_jump();
        self.patch_rel32(point, self.code.len());
        self.code.extend([0x66, 0x0f, 0x7e, 0xd9]);
        self.emit_test_rr(RCX, RCX);
        let multiple = self.emit_jcc_rel32_placeholder(0x85);
        self.emit_mov_ri64(RCX, 15);
        self.emit_sub_rr(RCX, RAX);
        self.code.extend([0x66, 0x0f, 0x6e, 0xd9]);
        self.patch_rel32(digit, self.code.len());
        self.emit_add_ri8(RAX, 1);
        let more = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(more, next);
        self.emit_cmp_ri32(R10, 999);
        let fits = self.emit_jcc_rel32_placeholder(0x86);
        for patch in [invalid, multiple] { self.patch_rel32(patch, self.code.len()); }
        self.emit_pop(RCX);
        self.code.extend([0xf9, 0xc3]);
        self.patch_rel32(fits, self.code.len());
        self.emit_pop(RCX);
        self.emit_affine_xmm_rr(0xfa, 4, 3);
        self.emit_affine_xmm_rr(0x62, 4, 3);
        self.emit_mov_rr(RAX, R10);
    }

    fn emit_integer_prefix(&mut self) -> [usize; 3] {
        self.emit_cmp_ri8(RAX, -2);
        let one = self.emit_jcc_rel32_placeholder(0x87);
        let two = self.emit_jcc_rel32_placeholder(0x84);
        let mut errors = [0; 3];
        for (slot, displacement) in errors.iter_mut().zip([-11i8, -10, -9]) {
            match displacement {
                -10 => self.patch_rel32(two, self.code.len()),
                -9 => self.patch_rel32(one, self.code.len()),
                _ => {}
            }
            self.code.extend([0x41, 0x0f, 0xb6, 0x43, displacement as u8, 0x83, 0xe8, b'0', 0x83, 0xf8, 9]);
            *slot = self.emit_jcc_rel32_placeholder(0x87);
            if displacement != -11 { self.emit_add_rr(RAX, R10); }
            if displacement != -9 { self.emit_imul_rri32(R10, RAX, 10); }
        }
        errors
    }

    fn emit_decimal_prefix(&mut self, float: bool) -> [Option<usize>; 4] {
        self.emit_affine_xmm_rr(0xef, 5, 5);
        self.emit_add_ri8(RAX, 8);
        self.emit_cmp_ri8(RAX, 7);
        let fits = self.emit_jcc_rel32_placeholder(0x86);
        self.emit_cmp_ri8(RAX, if float { -4 } else { -3 });
        let length = self.emit_jcc_rel32_placeholder(0x82);
        self.code.extend([0x66, 0x41, 0x0f, 0x6e, 0xd2]);
        let four = float.then(|| {
            self.code.extend([0x66, 0x48, 0x0f, 0x6e, 0xc8]);
            self.emit_jcc_rel32_placeholder(0x84)
        });
        self.emit_mov_ri64(R10, 0);
        let mut errors = self.emit_integer_prefix().map(Some);
        if let Some(four) = four {
            let digits = self.emit_forward_jump();
            for patch in errors.into_iter().flatten().chain([four]) {
                self.patch_rel32(patch, self.code.len());
            }
            self.code.extend([0x66, 0x48, 0x0f, 0x7e, 0xc8]);
            self.emit_mov_ri64(R10, 0);
            self.emit_float_prefix();
            self.patch_rel32(digits, self.code.len());
            errors = [None; 3];
        }
        self.emit_mov_ri64(R10, if float { 1_000_000_000_000_000 } else { 10_000_000_000_000_000 });
        self.emit_imul_rr(RAX, R10);
        if float {
            self.code.extend([0x66, 0x48, 0x0f, 0x6e, 0xd8]);
            self.emit_imul_rri32(RAX, RAX, 10);
        }
        self.code.extend([0x66, 0x48, 0x0f, 0x6e, 0xe8]);
        if float { self.emit_affine_xmm_rr(0x6c, 5, 3); }
        self.code.extend([0x66, 0x41, 0x0f, 0x7e, 0xd2]);
        self.emit_mov_ri64(RAX, 0);
        self.patch_rel32(fits, self.code.len());
        self.code.extend([0xf3, 0x41, 0x0f, 0x6f, 0x43, 0xf8]);
        [Some(length), errors[0], errors[1], errors[2]]
    }

    fn emit_wide_decimal_point(&mut self, sites: &mut DecimalSites) -> [usize; 2] {
        let integer = self.emit_jcc_rel32_placeholder(0x84);
        self.code.extend([0x66, 0x49, 0x0f, 0x6e, 0xdb]);
        self.code.extend([0x66, 0x49, 0x0f, 0x7e, 0xe3]);
        self.emit_shr_ri(R11, 32);
        self.code.extend([0x41, 0xf7, 0xdb, 0x44, 0x09, 0xd8]);
        self.code.extend([0x44, 0x8d, 0x58, 0xff, 0x41, 0x85, 0xc3]);
        let multiple = self.emit_jcc_rel32_placeholder(0x85);
        self.code.extend([0x66, 0x49, 0x0f, 0x7e, 0xdb, 0x0f, 0xbc, 0xc0]);
        self.code.extend([0x41, 0x80, 0x7c, 0x03, 0xf8, b'.']);
        let invalid = self.emit_jcc_rel32_placeholder(0x85);
        self.emit_sse2_splat(2, RAX, 0);
        self.emit_decimal_constant(sites, 0x64, 2, 5);
        self.emit_affine_xmm_rr(0x6f, 1, 0);
        self.code.extend([0x66, 0x0f, 0x73, 0xf9, 1]);
        self.emit_affine_xmm_rr(0xdb, 1, 2);
        self.emit_affine_xmm_rr(0xdf, 2, 0);
        self.emit_affine_xmm_rr(0x6f, 0, 1);
        self.emit_affine_xmm_rr(0xeb, 0, 2);
        self.code.extend([0x83, 0xf0, 15, 0x66, 0x0f, 0x6e, 0xd8]);
        self.emit_affine_xmm_rr(0xfa, 4, 3);
        self.code.extend([0x66, 0x0f, 0x73, 0xdd, 8]);
        self.patch_rel32(integer, self.code.len());
        [multiple, invalid]
    }

    fn emit_decimal_constant(&mut self, sites: &mut DecimalSites, opcode: u8, dst: u8, slot: usize) {
        self.code.extend([0x66, 0x0f, opcode, (dst << 3) | 5]);
        sites.loads.push((self.code.len(), slot));
        self.code.extend([0; 4]);
    }

    fn emit_decimal_digits(&mut self, float: bool, wide: bool, sites: &mut DecimalSites) -> [Option<usize>; 2] {
        self.code.extend([0xc1, 0xe0, 3, 0x66, 0x0f, 0x6e, 0xc8]);
        self.emit_affine_xmm_rr(0x76, 2, 2);
        self.emit_affine_xmm_rr(0xf3, 2, 1);
        if wide {
            self.emit_affine_xmm_rr(0x76, 3, 3);
            self.emit_affine_xmm_rr(0x6c, 2, 3);
        }
        self.emit_decimal_constant(sites, 0xf8, 0, 0);
        self.emit_affine_xmm_rr(0xdb, 0, 2);
        self.emit_affine_xmm_rr(0x6f, 1, 0);
        self.emit_decimal_constant(sites, 0xd8, 1, 1);
        if wide {
            self.emit_affine_xmm_rr(0xef, 3, 3);
            self.emit_affine_xmm_rr(0x74, 1, 3);
            self.code.extend([0x66, 0x0f, 0xd7, 0xc1, 0x35, 0xff, 0xff, 0, 0]);
        }
        let (point, invalid) = if float {
            let [point, invalid] = if wide { self.emit_wide_decimal_point(sites) } else { self.emit_decimal_point() };
            (Some(point), invalid)
        } else {
            if !wide {
                self.code.extend([0x66, 0x48, 0x0f, 0x7e, 0xc8]);
                self.emit_test_rr(RAX, RAX);
            }
            (None, self.emit_jcc_rel32_placeholder(0x85))
        };
        self.emit_affine_xmm_rr(0xef, 2, 2);
        if wide {
            self.emit_affine_xmm_rr(0x6f, 1, 0);
            self.emit_affine_xmm_rr(0x68, 1, 2);
            self.emit_decimal_constant(sites, 0xf5, 1, 2);
        }
        self.emit_affine_xmm_rr(0x60, 0, 2);
        self.emit_decimal_constant(sites, 0xf5, 0, 2);
        self.emit_affine_xmm_rr(0x6b, 0, u8::from(wide));
        self.emit_decimal_constant(sites, 0xf5, 0, 3);
        self.emit_affine_xmm_rr(0x6b, 0, 0);
        self.emit_decimal_constant(sites, 0xf5, 0, 4);
        if wide {
            self.code.extend([0x66, 0x48, 0x0f, 0x7e, 0xc0, 0x66, 0x41, 0x0f, 0x7e, 0xc3]);
            self.emit_imul_rri32(R11, R11, 100_000_000);
            self.emit_shr_ri(RAX, 32);
            self.emit_add_rr(RAX, R11);
            self.code.extend([0x66, 0x49, 0x0f, 0x7e, 0xeb]);
            self.emit_add_rr(RAX, R11);
        } else if !float {
            self.code.extend([0x66, 0x0f, 0x7e, 0xc0]);
        }
        [point, Some(invalid)]
    }

    pub(super) fn emit_decimal_helpers(&mut self, mut sites: DecimalSites) -> Result<(), String> {
        if sites.floats.is_empty() && sites.wide_integers.is_empty() { return Ok(()); }
        let trim = self.code.len();
        self.emit_trim_helper();
        if !sites.wide_integers.is_empty() {
            for &patch in &sites.padded_integers { self.try_patch_rel32(patch, self.code.len())?; }
            self.emit_decimal_trim(trim, true);
            let done = self.emit_integer_decimal(&mut sites);
            self.code.extend([0xf9, 0xc3]);
            self.patch_rel32(done, self.code.len());
            self.code.extend([0xf8, 0xc3]);
            self.code.resize(self.code.len().next_multiple_of(16), 0x90);
            for &patch in &sites.wide_integers { self.try_patch_rel32(patch, self.code.len())?; }
            let prefix = self.emit_decimal_prefix(false);
            let failures = self.emit_decimal_digits(false, true, &mut sites);
            let overflow = self.emit_jcc_rel32_placeholder(0x88);
            self.code.extend([0xf8, 0xc3]);
            for patch in prefix.into_iter().flatten().chain(failures.into_iter().flatten()).chain([overflow]) {
                self.patch_rel32(patch, self.code.len());
            }
            self.code.extend([0xf9, 0xc3]);
        }
        if !sites.floats.is_empty() {
            self.code.resize(self.code.len().next_multiple_of(16), 0x90);
            for &patch in &sites.floats { self.try_patch_rel32(patch, self.code.len())?; }
            self.annotate(format_args!("\n  ; [SSE2 decimal: signed significand and exponent]\n"));
            self.emit_decimal_trim(trim, false);
            let exponent = self.emit_decimal_exponent();
            let long = self.emit_decimal_sign();
            let digits = self.emit_decimal_digits(true, false, &mut sites);
            self.code.extend([0xf3, 0x0f, 0xe6, 0xc0]);
            let scale_start = self.code.len();
            let (powers, sign, product) = self.emit_decimal_scale();
            self.patch_rel32(long, self.code.len());
            let prefix = self.emit_decimal_prefix(true);
            let wide = self.emit_decimal_digits(true, true, &mut sites);
            let unsigned = self.emit_jcc_rel32_placeholder(0x88);
            self.code.extend([0xf2, 0x48, 0x0f, 0x2a, 0xc0]);
            self.code.extend([0x66, 0x41, 0x0f, 0x7e, 0xe3, 0x45, 0x85, 0xdb]);
            let unscaled = self.emit_jcc_rel32_placeholder(0x84);
            self.patch_rel32(unscaled, scale_start);
            self.code.extend([0xf2, 0x4c, 0x0f, 0x2c, 0xd8]);
            self.emit_cmp_rr(RAX, R11);
            let inexact = self.emit_jcc_rel32_placeholder(0x85);
            self.emit_mov_ri64(R11, 0);
            let scaled = self.emit_forward_jump();
            self.patch_rel32(scaled, scale_start);
            self.patch_rel32(unsigned, self.code.len());
            self.code.extend([0x66, 0x41, 0x0f, 0x7e, 0xe3, 0x45, 0x85, 0xdb]);
            let unsigned_scaled = self.emit_jcc_rel32_placeholder(0x85);
            self.code.extend([0x41, 0x89, 0xc3, 0x41, 0x83, 0xe3, 1, 0x48, 0xd1, 0xe8, 0x4c, 0x09, 0xd8]);
            self.code.extend([0xf2, 0x48, 0x0f, 0x2a, 0xc0, 0xf2, 0x0f, 0x58, 0xc0]);
            self.emit_mov_ri64(R11, 0);
            let doubled = self.emit_forward_jump();
            self.patch_rel32(doubled, scale_start);
            for patch in exponent.into_iter().chain(digits.into_iter().chain(wide).flatten())
                .chain(prefix.into_iter().flatten())
            {
                self.patch_rel32(patch, self.code.len());
            }
            self.code.extend([0xf9, 0xc3]);
            for patch in [inexact, unsigned_scaled] { self.patch_rel32(patch, self.code.len()); }
            self.code.extend([0x66, 0x41, 0x0f, 0x7e, 0xe3]);
            self.patch_rel32(product, self.code.len());
            self.emit_decimal_product(sign);
            self.patch_rel32(powers, self.code.len());
            for power in crate::runtime_abi::EXACT_POW10 { self.code.extend(power.to_le_bytes()); }
            self.code.extend(((1u64 << f64::MANTISSA_DIGITS) as f64).to_le_bytes());
        }
        if !sites.loads.is_empty() {
            self.code.resize(self.code.len().next_multiple_of(16), 0);
            let base = self.code.len();
            self.code.extend([b'0'; 16]);
            self.code.extend([9; 16]);
            for scale in [10u32, 100, 10_000] {
                let pair = ((1 << 16) | scale).to_le_bytes();
                for _ in 0..4 { self.code.extend(pair); }
            }
            if !sites.floats.is_empty() { self.code.extend((-1i8..15).map(|i| i as u8)); }
            for (patch, slot) in sites.loads { self.try_patch_rel32(patch, base + slot * 16)?; }
        }
        Ok(())
    }

    fn emit_integer_decimal(&mut self, sites: &mut DecimalSites) -> usize {
        let long = self.emit_decimal_sign();
        let digits = self.emit_decimal_digits(false, false, sites);
        let sign = self.code.len();
        self.emit_cmp_ri8(R10, (b'-' - b'+') as i8);
        let positive = self.emit_jcc_rel32_placeholder(0x85);
        self.code.extend([0x48, 0xf7, 0xd8]);
        self.patch_rel32(positive, self.code.len());
        let done = self.emit_forward_jump();
        self.patch_rel32(long, self.code.len());
        self.code.push(0xe8);
        sites.wide_integers.push(self.code.len());
        self.code.extend([0; 4]);
        let valid = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(valid, sign);
        for patch in digits.into_iter().flatten() { self.patch_rel32(patch, self.code.len()); }
        done
    }

    pub(super) fn emit_short_decimal(
        &mut self, float: bool, window: bool, sites: &mut DecimalSites, load: impl Fn(&mut Self),
    ) -> (usize, Option<usize>) {
        let kind = if float { "F64" } else { "I64" };
        self.annotate(format_args!("  ; [SSE2 decimal: {kind}]\n"));
        load(self);
        let past = window.then(|| {
            self.emit_cmp_rm(R11, R10, 8);
            self.emit_jcc_rel32_placeholder(0x87)
        });
        self.emit_sub_rr(RAX, R11);
        let reversed = window.then(|| self.emit_jcc_rel32_placeholder(0x83));
        self.emit_add_ri8(RAX, 64);
        self.emit_cmp_ri8(RAX, 63);
        let length = self.emit_jcc_rel32_placeholder(0x87);
        self.emit_sub_ri8(RAX, 56);
        let address = [0x4f, 0x8d, 0x5c, 0x1a, 0x08];
        self.code.extend(address);
        let done = if float {
            self.code.push(0xe8);
            sites.floats.push(self.code.len());
            self.code.extend([0; 4]);
            (self.emit_jcc_rel32_placeholder(0x83), None)
        } else {
            let fast = self.emit_integer_decimal(sites);
            load(self);
            self.emit_sub_rr(RAX, R11);
            self.emit_add_ri8(RAX, 8);
            self.code.extend(address);
            self.code.push(0xe8);
            sites.padded_integers.push(self.code.len());
            self.code.extend([0; 4]);
            (fast, Some(self.emit_jcc_rel32_placeholder(0x83)))
        };
        for at in [past, reversed, Some(length)].into_iter().flatten() { self.patch_rel32(at, self.code.len()); }
        done
    }

    fn emit_wide_literal_search(&mut self, bytes: &[u8], contains: bool) -> Option<(usize, usize)> {
        if !self.cpu.can_avx2() { return None; }
        self.emit_cmp_ri8(R11, 63);
        let short = self.emit_jcc_rel32_placeholder(0x82);
        let token = self.begin_avx2()?;
        self.emit_sub_ri8(R11, 63);
        self.emit_add_rr(R11, R10);
        if !contains { self.vex128_rr(0x106e, 5, 0, R10); }
        for (i, &b) in bytes.iter().enumerate() {
            let reg = 1 + i as u8;
            self.emit_mov_ri64(RAX, i64::from(b));
            self.vex128_rr(0x6e, reg, 0, RAX);
            self.vex_rr(0x178, reg, 0, reg);
        }
        let packet = self.code.len();
        for (dst, offset) in [(0, 16), (3, 48)] {
            self.vex_mem(0x74, dst, 1, R10, offset);
            if bytes.len() == 2 {
                self.vex_mem(0x74, 4, 2, R10, offset + 1);
                self.vex_rr(0xdb, dst, dst, 4);
            }
        }
        self.vex_rr(0xeb, 4, 0, 3);
        let found = self.emit_byte_mask_hit(4);
        self.emit_cmp_rr(R10, R11);
        let exhausted = self.emit_jcc_rel32_placeholder(0x83);
        self.emit_add_ri8(R10, 64);
        self.emit_cmp_rr(R10, R11);
        self.emit_cmov_rr(0x87, R10, R11);
        let back = i8::try_from(packet as isize - self.code.len() as isize - 2).unwrap();
        self.code.extend([0xeb, back as u8]);
        self.patch_rel32(exhausted, self.code.len());
        self.vzeroupper();
        let miss = self.emit_forward_jump();
        self.patch_rel32(found, self.code.len());
        if !contains {
            self.vex_rr(0xd7, RAX, 0, 0);
            self.vex_rr(0xd7, R11, 0, 3);
            self.code.extend([0x49, 0xc1, 0xe3, 32]);
            self.emit_or_rr(RAX, R11);
            self.code.extend([0x48, 0x0f, 0xbc, 0xc0]);
            self.vex128_rr(0x107e, 5, 0, R11);
            self.emit_sub_rr(R10, R11);
            self.emit_add_rr(RAX, R10);
        }
        self.vzeroupper();
        let hit = self.emit_forward_jump();
        self.end_avx2(token);
        self.patch_rel32(short, self.code.len());
        Some((hit, miss))
    }

    pub(super) fn emit_literal_search(&mut self, bytes: &[u8], contains: bool) {
        self.annotate(format_args!("  ; [literal search {bytes:x?}]\n"));
        self.emit_mov_ri64(RAX, 0);
        self.emit_sub_ri8(R11, bytes.len() as i8);
        let empty = self.emit_jcc_rel32_placeholder(0x82);
        let wide = self.emit_wide_literal_search(bytes, contains);
        self.emit_cmp_ri8(R11, 15);
        let short = self.emit_jcc_rel32_placeholder(0x82);
        self.emit_sub_ri8(R11, 15);
        self.code.extend([0x66, 0x49, 0x0f, 0x6e, 0xeb]);
        for (i, &b) in bytes.iter().enumerate() {
            self.emit_mov_ri64(RAX, i64::from(u32::from_le_bytes([b; 4])));
            self.emit_sse2_splat(1 + i as u8, RAX, 2);
        }
        self.emit_mov_ri64(RAX, 0);
        let packet = self.code.len();
        self.code.extend([0xf3, 0x41, 0x0f, 0x6f]);
        self.emit_sib_disp(0, R10, RAX, 0, 16);
        self.emit_affine_xmm_rr(0x74, 0, 1);
        if bytes.len() == 2 {
            self.code.extend([0xf3, 0x41, 0x0f, 0x6f]);
            self.emit_sib_disp(3, R10, RAX, 0, 17);
            self.emit_affine_xmm_rr(0x74, 3, 2);
            self.emit_affine_xmm_rr(0xdb, 0, 3);
        }
        self.code.extend([0x66, 0x44, 0x0f, 0xd7, 0xd8]);
        self.emit_test_rr(R11, R11);
        let found = self.emit_jcc_rel32_placeholder(0x85);
        self.code.extend([0x66, 0x49, 0x0f, 0x7e, 0xeb]);
        self.emit_cmp_rr(RAX, R11);
        let exhausted = self.emit_jcc_rel32_placeholder(0x83);
        self.emit_add_ri8(RAX, 16);
        self.emit_cmp_rr(RAX, R11);
        self.emit_cmov_rr(0x87, RAX, R11);
        let back = i8::try_from(packet as isize - self.code.len() as isize - 2).unwrap();
        self.code.extend([0xeb, back as u8]);

        let scalar = self.code.len();
        self.patch_rel32(short, scalar);
        if bytes.len() == 2 { self.code.push(0x66); }
        self.code.extend([0x41, if bytes.len() == 1 { 0x80 } else { 0x81 }]);
        self.emit_sib_disp(7, R10, RAX, 0, 16);
        self.code.extend_from_slice(bytes);
        let matched = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_add_ri8(RAX, 1);
        self.emit_cmp_rr(RAX, R11);
        let again = self.emit_jcc_rel32_placeholder(0x86);
        self.patch_rel32(again, scalar);
        if let Some((_, miss)) = wide { self.patch_rel32(miss, self.code.len()); }
        self.patch_rel32(empty, self.code.len());
        self.patch_rel32(exhausted, self.code.len());
        self.emit_mov_ri64(RAX, if contains { 0 } else { -1 });
        self.code.push(0xe9);
        let done = self.code.len();
        self.code.extend([0; 4]);
        self.patch_rel32(found, self.code.len());
        if !contains {
            self.code.extend([0x45, 0x0f, 0xbc, 0xdb]);
            self.emit_add_rr(RAX, R11);
        }
        if let Some((hit, _)) = wide { self.patch_rel32(hit, self.code.len()); }
        self.patch_rel32(matched, self.code.len());
        if contains { self.emit_mov_ri64(RAX, 1); }
        self.patch_rel32(done, self.code.len());
    }

    fn emit_avx2_byte_splat(&mut self) {
        self.vex128_rr(0x6e, 5, 0, R10);
        self.vex_rr(0x178, 5, 0, 5);
    }

    pub(super) fn emit_byte_count_tail(&mut self) {
        self.emit_test_rr(R9, R9);
        let done = self.emit_jcc_rel32_placeholder(0x84);
        let tail = self.code.len();
        self.code
            .extend([0x31, 0xc9, 0x45, 0x38, 0x10, 0x0f, 0x94, 0xc1]);
        self.emit_add_rr(RAX, RCX);
        self.emit_add_ri8(R8, 1);
        self.emit_sub_ri8(R9, 1);
        let more = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(more, tail);
        self.patch_rel32(done, self.code.len());
    }

    pub(super) fn emit_avx2_byte_count(&mut self, init_cnt: u64) {
        self.annotate(format_args!(
            "  ; [AVX2 4x-unrolled vpcmpeqb+vpsubb+vpsadbw byte-count scanner]\n"
        ));
        self.emit_mov_ri64(RAX, 0);
        self.emit_cmp_ri8(R9, 16);
        let scalar = self.emit_jcc_rel32_placeholder(0x82);
        self.emit_avx2_byte_splat();
        self.vex_rr(0xef, 0, 0, 0);
        self.emit_cmp_ri32(R9, 128);
        let small = self.emit_jcc_rel32_placeholder(0x82);
        self.emit_mov_rr(RCX, R8);
        self.code.extend([0xf7, 0xd9, 0x83, 0xe1, 31]);
        let aligned = self.emit_jcc_rel32_placeholder(0x84);
        self.vex128_rr(0x6e, 2, 0, RCX);
        self.vex_rr(0x178, 2, 0, 2);
        let indices = self.vex_rip(0x64, 2, 2);
        self.vex_mem(0x74, 1, 5, R8, 0);
        self.vex_rr(0xdb, 1, 1, 2);
        self.vex_rr(0xf8, 1, 0, 1);
        self.vex_rr(0xf6, 0, 1, 0);
        self.emit_add_rr(R8, RCX);
        self.emit_sub_rr(R9, RCX);
        self.patch_rel32(aligned, self.code.len());
        self.emit_mov_rr(R11, R9);
        self.code.extend([0x49, 0x83, 0xe3, 0x80]);
        let short = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_sub_rr(R9, R11);

        let batch = self.code.len();
        const MAX_BATCH_BYTES: i64 = (u8::MAX / 2) as i64 * 128;
        self.emit_mov_ri64(RCX, MAX_BATCH_BYTES);
        self.emit_cmp_rr(R11, RCX);
        self.code.extend([0x49, 0x0f, 0x42, 0xcb]);
        self.emit_sub_rr(R11, RCX);
        self.emit_add_rr(RCX, R8);
        self.vex_rr(0xef, 1, 1, 1);
        self.vex_rr(0xef, 2, 2, 2);
        self.align_code_32();
        let inner = self.code.len();
        for offset in [0, 64] {
            self.vex_mem(0x74, 3, 5, R8, offset);
            self.vex_mem(0x74, 4, 5, R8, offset + 32);
            self.vex_rr(0xf8, 1, 1, 3);
            self.vex_rr(0xf8, 2, 2, 4);
        }
        self.emit_sub_ri8(R8, -128);
        self.emit_cmp_rr(R8, RCX);
        let repeat = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(repeat, inner);
        self.vex_rr(0xef, 3, 3, 3);
        self.vex_rr(0xf6, 1, 1, 3);
        self.vex_rr(0xf6, 2, 2, 3);
        self.vex_rr(0xd4, 1, 1, 2);
        self.vex_rr(0xd4, 0, 0, 1);
        self.emit_test_rr(R11, R11);
        let another = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(another, batch);

        self.emit_cmp_ri8(R9, 16);
        let reduce = self.emit_jcc_rel32_placeholder(0x82);
        self.patch_rel32(small, self.code.len());
        self.patch_rel32(short, self.code.len());
        self.vex_rr(0xef, 1, 1, 1);
        self.vex_rr(0xef, 2, 2, 2);
        self.emit_sub_ri8(R9, 32);
        let partial = self.emit_jcc_rel32_placeholder(0x82);
        let remainder = self.code.len();
        self.vex_mem(0x74, 3, 5, R8, 0);
        self.vex_rr(0xf8, 1, 1, 3);
        self.emit_add_ri8(R8, 32);
        self.emit_sub_ri8(R9, 32);
        let more = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(more, remainder);
        self.patch_rel32(partial, self.code.len());
        self.emit_add_ri8(R9, 32);
        self.emit_cmp_ri8(R9, 16);
        let flush = self.emit_jcc_rel32_placeholder(0x82);
        self.vex128_mem(0x74, 3, 5, R8, 0);
        self.vex_rr(0xf8, 1, 1, 3);
        self.emit_add_ri8(R8, 16);
        self.emit_sub_ri8(R9, 16);
        self.patch_rel32(flush, self.code.len());
        self.vex_rr(0xf6, 1, 1, 2);
        self.vex_rr(0xd4, 0, 0, 1);
        self.patch_rel32(reduce, self.code.len());
        self.avx_horizontal(0xd4, 0, 1, RAX);
        self.patch_rel32(scalar, self.code.len());
        self.emit_byte_count_tail();
        if init_cnt != 0 {
            self.emit_mov_ri64(R10, init_cnt as i64);
            self.emit_add_rr(RAX, R10);
        }
        self.vzeroupper();
        self.emit_ret();
        self.patch_rel32(indices, self.code.len());
        self.code.extend(0..32);
    }

    pub(super) fn emit_byte_find_tail(&mut self) -> usize {
        self.emit_cmp_rr(RAX, R9);
        let empty = self.emit_jcc_rel32_placeholder(0x83);
        let tail = self.code.len();
        self.code.extend([0x45, 0x38, 0x14, 0x00]);
        let hit = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_add_ri8(RAX, 1);
        self.emit_cmp_rr(RAX, R9);
        let more = self.emit_jcc_rel32_placeholder(0x82);
        self.patch_rel32(more, tail);
        self.patch_rel32(empty, self.code.len());
        hit
    }

    fn emit_byte_mask_hit(&mut self, mask: u8) -> usize {
        self.vex_rr(0xd7, RAX, 0, mask);
        self.emit_test_rr(RAX, RAX);
        self.emit_jcc_rel32_placeholder(0x85)
    }

    fn emit_byte_mask_pair(&mut self, first: u8) {
        self.vex_rr(0xd7, RAX, 0, first);
        self.vex_rr(0xd7, RDX, 0, first + 1);
        self.code.extend([0x48, 0xc1, 0xe2, 32]);
        self.emit_or_rr(RAX, RDX);
    }

    pub(super) fn emit_avx2_byte_find(&mut self, not_found: Option<i64>, bounded: bool) {
        self.annotate(format_args!("  ; [AVX2 4x-unrolled byte-find-scan]\n"));
        if bounded { self.emit_sub_rr(R9, R11); }
        self.emit_cmp_ri8(R9, 16);
        let scalar = self.emit_jcc_rel32_placeholder(0x82);
        self.emit_avx2_byte_splat();
        if bounded {
            self.emit_mov_rr(RAX, R8);
            self.emit_add_rr(R8, R11);
            self.emit_mov_rr(R11, RAX);
        } else {
            self.emit_mov_rr(R11, R8);
        }
        self.emit_mov_rr(RDX, R8);
        self.emit_add_rr(RDX, R9);
        self.emit_cmp_ri8(R9, 32);
        let short = self.emit_jcc_rel32_placeholder(0x82);
        self.vex_mem(0x74, 0, 5, R8, 0);
        let first_hit = self.emit_byte_mask_hit(0);
        self.emit_add_ri8(R8, 32);
        self.emit_cmp_ri32(R9, 128);
        let small = self.emit_jcc_rel32_placeholder(0x82);
        self.code.extend([0x49, 0x83, 0xe0, 0xe0]);
        self.emit_lea_mem(RCX, RDX, -128);
        self.emit_cmp_rr(R8, RCX);
        let residual = self.emit_jcc_rel32_placeholder(0x87);
        self.align_code_32();
        let groups = self.code.len();
        for i in 0..4 {
            self.vex_mem(0x74, i, 5, R8, i32::from(i) * 32);
        }
        self.vex_rr(0xeb, 4, 0, 1);
        self.vex_rr(0xeb, 3, 2, 3);
        self.vex_rr(0xeb, 4, 4, 3);
        let group_hit = self.emit_byte_mask_hit(4);
        self.emit_sub_ri8(R8, -128);
        self.emit_cmp_rr(R8, RCX);
        let more = self.emit_jcc_rel32_placeholder(0x86);
        self.patch_rel32(more, groups);

        self.patch_rel32(small, self.code.len());
        self.patch_rel32(residual, self.code.len());
        self.emit_cmp_rr(R8, RDX);
        let exact = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_lea_mem(R10, RDX, -32);
        let remainder = self.code.len();
        self.emit_cmp_rr(R8, R10);
        self.code.extend([0x4d, 0x0f, 0x47, 0xc2]);
        self.vex_mem(0x74, 0, 5, R8, 0);
        let tail_hit = self.emit_byte_mask_hit(0);
        self.emit_add_ri8(R8, 32);
        self.emit_cmp_rr(R8, RDX);
        let next = self.emit_jcc_rel32_placeholder(0x82);
        self.patch_rel32(next, remainder);
        let miss = self.code.len();
        self.patch_rel32(exact, miss);
        match not_found {
            Some(value) => self.emit_mov_ri64(RAX, value),
            None if bounded => {
                self.emit_mov_rr(RAX, RDX);
                self.emit_sub_rr(RAX, R11);
            }
            None => self.emit_mov_rr(RAX, R9),
        }
        let done = self.code.len();
        self.vzeroupper();
        self.emit_ret();

        self.patch_rel32(group_hit, self.code.len());
        self.emit_byte_mask_pair(0);
        let first_pair = self.emit_jcc_rel32_placeholder(0x85);
        self.emit_add_ri8(R8, 64);
        self.emit_byte_mask_pair(2);
        let hit = self.code.len();
        for branch in [first_hit, tail_hit, first_pair] {
            self.patch_rel32(branch, hit);
        }
        self.code.extend([0x48, 0x0f, 0xbc, 0xc0]);
        self.emit_sub_rr(R8, R11);
        self.emit_add_rr(RAX, R8);
        self.vzeroupper();
        self.emit_ret();

        self.patch_rel32(short, self.code.len());
        self.vex128_mem(0x74, 0, 5, R8, 0);
        let head_hit = self.emit_byte_mask_hit(0);
        self.patch_rel32(head_hit, hit);
        self.emit_lea_mem(R8, RDX, -16);
        self.vex128_mem(0x74, 0, 5, R8, 0);
        let end_hit = self.emit_byte_mask_hit(0);
        self.patch_rel32(end_hit, hit);
        let no_match = self.emit_jcc_rel32_placeholder(0x84);
        self.patch_rel32(no_match, miss);

        self.patch_rel32(scalar, self.code.len());
        if bounded {
            self.emit_add_rr(R9, R11);
            self.emit_mov_rr(RAX, R11);
        } else {
            self.emit_mov_ri64(RAX, 0);
        }
        let found = self.emit_byte_find_tail();
        self.patch_rel32(found, done);
        if let Some(value) = not_found {
            self.emit_mov_ri64(RAX, value);
        }
        self.vzeroupper();
        self.emit_ret();
    }
}
