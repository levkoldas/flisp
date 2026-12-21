use super::*;

impl X86_64Codegen {
    fn vex(&mut self, op: u16, wide: bool, reg: u8, lhs: u8, rm: u8) {
        let map = ((op >> 8) & 3) as u8 + 1;
        let prefix = [1, 2, 0, 3][usize::from(op >> 10 & 3)];
        let fields = (!lhs & 15) << 3 | u8::from(wide) << 2 | prefix;
        let r = (!reg & 8) << 4;
        if map == 1 && rm < 8 && op & 0x1000 == 0 {
            self.code.extend_from_slice(&[0xc5, r | fields, op as u8]);
        } else {
            let b = (!rm & 8) << 2;
            let w = ((op >> 5) & 0x80) as u8;
            self.code
                .extend_from_slice(&[0xc4, r | 0x40 | b | map, w | fields, op as u8]);
        }
    }

    pub(super) fn vex_rr(&mut self, op: u16, dst: u8, lhs: u8, rhs: u8) {
        self.vex(op, true, dst, lhs, rhs);
        self.code.push(0xc0 | (dst & 7) << 3 | (rhs & 7));
    }

    pub(super) fn vex128_rr(&mut self, op: u16, dst: u8, lhs: u8, rhs: u8) {
        self.vex(op, false, dst, lhs, rhs);
        self.code.push(0xc0 | (dst & 7) << 3 | (rhs & 7));
    }

    pub(super) fn vex_mem(&mut self, op: u16, dst: u8, lhs: u8, base: u8, disp: i32) {
        self.vex(op, true, dst, lhs, base);
        self.emit_modrm_disp(dst, base, disp);
    }

    pub(super) fn vex128_mem(&mut self, op: u16, dst: u8, lhs: u8, base: u8, disp: i32) {
        self.vex(op, false, dst, lhs, base);
        self.emit_modrm_disp(dst, base, disp);
    }

    pub(super) fn vex_rip(&mut self, op: u16, dst: u8, lhs: u8) -> usize {
        self.vex(op, true, dst, lhs, 5);
        self.code.push((dst & 7) << 3 | 5);
        let field = self.code.len();
        self.code.extend([0; 4]);
        field
    }

    pub(super) fn vzeroupper(&mut self) {
        self.code.extend_from_slice(&[0xc5, 0xf8, 0x77]);
    }

    pub(super) fn avx_horizontal(&mut self, op: u16, acc: u8, tmp: u8, dst: u8) {
        self.avx_fold(op, acc, tmp);
        self.vex128_rr(0x107e, acc, 0, dst);
    }

    pub(super) fn avx_fold(&mut self, op: u16, acc: u8, tmp: u8) {
        self.vex_rr(0x239, acc, 0, tmp);
        self.code.push(1);
        self.vex128_rr(op, acc, acc, tmp);
        self.vex128_rr(0x70, tmp, 0, acc);
        self.code.push(0x4e);
        self.vex128_rr(op, acc, acc, tmp);
    }
}
