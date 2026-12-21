use super::*;

impl X86_64Codegen {
    fn zmm_add(&mut self, dst: u8, src: u8) {
        self.code.extend_from_slice(&[
            0x62, 0xf1, 0xfd ^ (dst << 3), 0x48, 0xd4, 0xc0 | (dst << 3) | src,
        ]);
    }

    fn zmm_sum_packet(&mut self, acc: u8, bytes: bool) {
        if bytes {
            self.code.extend_from_slice(&[0x62, 0xd1, 0x5d, 0x48, 0xf6]);
            self.emit_modrm_disp(5, R8, i32::from(acc));
            self.zmm_add(acc, 5);
        } else {
            self.code.extend_from_slice(&[0x62, 0xd1, 0xfd ^ (acc << 3), 0x48, 0xd4]);
            self.emit_modrm_disp(acc, R8, i32::from(acc));
        }
    }

    pub(super) fn avx512_sum(&mut self, init: u64, scale: u64, bias: u64, bytes: bool) -> bool {
        let Some(token) = self.begin_avx512() else {
            return false;
        };
        self.annotate(format_args!(
            "  ; [AVX512 4x-unrolled {} sum, masked tail]\n",
            if bytes { "vpsadbw" } else { "vpaddq" }
        ));
        if bias != 0 {
            self.emit_mov_rr(R11, R9);
        }
        self.vex128_rr(0xef, 0, 0, 0);
        if bytes {
            self.vex128_rr(0xef, 4, 4, 4);
        }
        let packet = if bytes { 64 } else { 8 };
        let group = i32::from(packet) * 4;
        self.emit_sub_ri32(R9, group);
        let short = self.emit_jcc_rel32_placeholder(0x82);
        for i in 1..4 {
            self.vex128_rr(0xef, i, i, i);
        }
        self.align_code_32();
        let top = self.code.len();
        for i in 0..4 {
            self.zmm_sum_packet(i, bytes);
        }
        self.emit_add_ri32(R8, 256);
        self.emit_sub_ri32(R9, group);
        let repeat = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(repeat, top);
        self.zmm_add(0, 1);
        self.zmm_add(2, 3);
        self.zmm_add(0, 2);

        self.patch_rel32(short, self.code.len());
        self.emit_add_ri32(R9, group - i32::from(packet));
        let partial = self.emit_jcc_rel32_placeholder(0x88);
        let residual = self.code.len();
        self.zmm_sum_packet(0, bytes);
        self.emit_add_ri8(R8, 64);
        self.emit_sub_ri8(R9, packet);
        let repeat = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(repeat, residual);
        self.patch_rel32(partial, self.code.len());
        self.emit_add_ri8(R9, packet);
        let full = self.emit_jcc_rel32_placeholder(0x84);
        self.emit_mov_rr(RCX, R9);
        self.emit_mov_ri64(RAX, 1);
        self.code.extend_from_slice(&[0x48, 0xd3, 0xe0]);
        self.emit_sub_ri8(RAX, 1);
        self.code.extend_from_slice(&[0xc4, 0xe1, 0xfb, 0x92, 0xc8]);
        if bytes {
            self.code.extend_from_slice(&[0x62, 0xd1, 0x7f, 0xc9, 0x6f, 0x28]);
            self.code.extend_from_slice(&[0x62, 0xf1, 0x5d, 0x48, 0xf6, 0xed]);
            self.zmm_add(0, 5);
        } else {
            self.code.extend_from_slice(&[0x62, 0xd1, 0xfd, 0x49, 0xd4, 0x00]);
        }
        self.patch_rel32(full, self.code.len());
        self.code.extend_from_slice(&[0x62, 0xf3, 0xfd, 0x48, 0x3b, 0xc1, 1]);
        self.vex_rr(0xd4, 0, 0, 1);
        self.avx_horizontal(0xd4, 0, 1, RAX);
        self.vzeroupper();
        self.emit_sum_result(init, scale, bias);
        self.end_avx512(token)
    }
}
