use super::*;
use flisp_ir::{ByteTransform, LaneOp, VectorPlan, VectorSink};

const BASE: [u8; 2] = [8, 10];
const ACC: u8 = 25;
const LANES: [&str; 4] = ["16b", "8h", "4s", "2d"];
const UNUSED: u8 = u8::MAX;

fn operands(op: LaneOp) -> impl Iterator<Item = u8> {
    match op {
        LaneOp::Binary { lhs, rhs, .. } => [Some(lhs), Some(rhs), None],
        LaneOp::Shift { value, .. } => [Some(value), None, None],
        LaneOp::Select { mask, yes, no } => [Some(mask), Some(yes), Some(no)],
        _ => [None; 3],
    }
    .into_iter()
    .flatten()
}

struct Schedule<'a> {
    plan: &'a VectorPlan,
    streams: usize,
    loads: [bool; 2],
    regs: [u8; 32],
    size: u32,
    unroll: u8,
}

impl<'a> Schedule<'a> {
    fn new(func: &SsaFunction, plan: &'a VectorPlan) -> Option<Self> {
        use Intrinsic::*;
        let streams = func.params.iter().take_while(|(_, ty)| matches!(ty, Type::Slice(_) | Type::ReadSlice(_))).count();
        let float = match plan.element {
            Type::Int(IntWidth::USize | IntWidth::ISize) => return None,
            Type::Int(_) => false,
            Type::Float(_) => true,
            _ => return None,
        };
        let bytes = native_element_stride(&plan.element);
        let parameter = |p: u8| {
            usize::from(p) >= streams && func.params.get(usize::from(p)).is_some_and(|(_, ty)| {
                *ty == plan.element || (!float && matches!(ty, Type::Int(w) if w.bits() == bytes * 8))
            })
        };
        if func.is_closure_fn || !(1..=2).contains(&streams) || usize::from(plan.length_stream) >= streams
            || !(1..=32).contains(&plan.lanes.len())
            || !(plan.stride == 1 || (!float && bytes == 8 && matches!(plan.stride, 2 | 4)))
            || !func.params[..streams].iter().all(|(_, ty)| matches!(ty, Type::Slice(t) | Type::ReadSlice(t) if **t == plan.element))
            || !func.params[streams..].iter().all(|(_, ty)| supports_scalar_type(ty))
        {
            return None;
        }
        match plan.sink {
            VectorSink::Reduce { op: IntAdd | IntMul | BitAnd | BitOr | BitXor, .. }
                if !float && matches!(func.ret_ty, Type::Int(w) if w.bits() == bytes * 8)
                    && plan.seed.is_none_or(parameter) => {}
            VectorSink::Store { stream, .. } if plan.stride == 1 && plan.seed.is_none()
                && func.ret_ty == Type::Unit && usize::from(stream) < streams
                && matches!(func.params[usize::from(stream)].1, Type::Slice(_)) => {}
            _ => return None,
        }
        let mut last = [0; 32];
        let mut loads = [false; 2];
        let mut regs = [UNUSED; 32];
        let mut cost = match plan.sink {
            VectorSink::Reduce { op: IntMul, .. } if bytes == 8 => 7,
            _ => 0,
        };
        last[plan.lanes.len() - 1] = plan.lanes.len();
        for (i, &lane) in plan.lanes.iter().enumerate().rev() {
            if last[i] == 0 {
                continue;
            }
            for src in operands(lane).map(usize::from) {
                if src >= i {
                    return None;
                }
                last[src] = last[src].max(i);
            }
            match lane {
                LaneOp::Parameter(p) if parameter(p) => {}
                LaneOp::Splat(_) => {}
                LaneOp::Load { stream, field } if usize::from(stream) < streams && field < plan.stride => {
                    loads[usize::from(stream)] = true;
                    regs[i] = stream * plan.stride + field;
                    if regs[i + 1..].contains(&regs[i]) {
                        return None;
                    }
                    cost += 1;
                }
                LaneOp::Binary { op: FAdd | FSub | FMul | FDiv, .. } if float => cost += 1,
                LaneOp::Binary { op: BitAnd | BitOr | BitXor, .. } => cost += 1,
                LaneOp::Binary { op: IntAdd | IntSub | Eq | Gt, .. } if !float => cost += 1,
                LaneOp::Binary { op: IntMul, .. } if !float => cost += if bytes == 8 { 7 } else { 1 },
                LaneOp::Shift { bits, .. } if !float && u32::from(bits) < bytes * 8 => cost += 1,
                LaneOp::Select { .. } if !float => cost += 1,
                _ => return None,
            }
        }
        let mut free = ((1u32 << ACC) - 1) & !0xff00;
        for (stream, &load) in loads.iter().enumerate() {
            if load {
                free &= !(((1 << plan.stride) - 1) << (stream * usize::from(plan.stride)));
            }
        }
        let alloc = |free: &mut u32| {
            let reg = free.trailing_zeros() as u8;
            *free &= free.wrapping_sub(1);
            (reg < 32).then_some(reg)
        };
        for (i, lane) in plan.lanes.iter().enumerate() {
            if last[i] != 0 && matches!(lane, LaneOp::Splat(_) | LaneOp::Parameter(_)) {
                regs[i] = alloc(&mut free)?;
                last[i] = usize::MAX;
            }
        }
        for (i, &lane) in plan.lanes.iter().enumerate() {
            if last[i] == 0 || regs[i] != UNUSED {
                continue;
            }
            for src in operands(lane).map(usize::from) {
                if last[src] == i {
                    free |= 1 << regs[src];
                }
            }
            regs[i] = alloc(&mut free)?;
        }
        let unroll = if cost > 16 { 1 } else if cost > 6 || plan.stride == 4 { 2 } else { 4 };
        Some(Self { plan, streams, loads, regs, size: bytes.trailing_zeros(), unroll })
    }

    fn lanes(&self) -> &'static str {
        LANES[self.size as usize]
    }

    fn scalar(&self) -> char {
        ['b', 'h', 's', 'd'][self.size as usize]
    }

    fn backward(&self) -> bool {
        matches!(self.plan.sink, VectorSink::Store { backward: true, .. })
    }
}

impl Aarch64Codegen {
    pub(super) fn emit_reduction(&mut self, sum: &crate::runtime_abi::Reduction, ty: &Type, dst: u8, seed: u8) {
        let size = u32::from(sum.log);
        let width = if size == 3 { FloatWidth::F64 } else { FloatWidth::F32 };
        let scalar = ['b', 'h', 's', 'd'][size as usize];
        let float = matches!(ty, Type::Float(_));
        let add = |cg: &mut Self| {
            if float {
                cg.emit(0x1e21_2800 | ((size & 1) << 22), format_args!("fadd {scalar}0, {scalar}0, {scalar}1"));
            } else {
                cg.emit(0x5ee1_8400, "add d0, d0, d1");
            }
        };
        if sum.seed.is_some() { self.emit_fp_mov(width, true, seed, 0); }
        else { self.emit_neon_movi_zero(0); }
        if sum.vectorize {
            let lanes = ["16b", "8h", "4s", "2d"][size as usize];
            let (word, op) = if float { (0x4e20_d400 | ((size & 1) << 22), "fadd") }
                else { (0x4e20_8400 | (size << 22), "add") };
            let advance = |cg: &mut Self, bytes: u32| {
                cg.emit_add_imm(10, 10, bytes);
                let count = bytes >> size;
                cg.emit(0xd100_0129 | (count << 10), format_args!("sub x9, x9, #{count}"));
            };
            let count = 16 >> size;
            self.emit_cmp_imm(9, count, false);
            let short = self.emit_neon_bcond(3);
            self.emit_neon_ldr_q(1, 10, 0);
            advance(self, 16);
            self.emit_cmp_imm(9, 3 * count, false);
            let few = self.emit_neon_bcond(3);
            for i in 0..3 { self.emit_neon_ldr_q(i + 2, 10, u32::from(i) * 16); }
            advance(self, 48);
            for packets in [4u8, 1] {
                if packets == 1 { self.patch_neon_bcond(few, self.words.len()); }
                let n = u32::from(packets) * count;
                self.emit_cmp_imm(9, n, false);
                let done = self.emit_neon_bcond(3);
                let top = self.words.len();
                for i in 0..packets {
                    self.emit_neon_ldr_q(16 + i, 10, u32::from(i) * 16);
                    self.neon_rrr(word, op, lanes, i + 1, i + 1, 16 + i);
                }
                advance(self, u32::from(packets) * 16);
                self.emit_cmp_imm(9, n, false);
                let repeat = self.emit_neon_bcond(2);
                self.patch_neon_bcond(repeat, top);
                self.patch_neon_bcond(done, self.words.len());
                if packets == 4 {
                    for (a, b) in [(1, 3), (2, 4), (1, 2)] { self.neon_rrr(word, op, lanes, a, a, b); }
                }
            }
            if float {
                if size == 2 { self.emit(0x6e21_d421, "faddp v1.4s, v1.4s, v1.4s"); }
                self.emit(0x7e30_d821 | ((size & 1) << 22), format_args!("faddp {scalar}1, v1.2{scalar}"));
            } else {
                self.neon_sum_lanes(1, size, scalar, lanes);
            }
            add(self);
            self.patch_neon_bcond(short, self.words.len());
        }
        let empty = self.emit_neon_cbz(9);
        let top = self.words.len();
        let bytes = 1 << size;
        self.emit(0x3c40_0541 | (size << 30) | (bytes << 12), format_args!("ldr {scalar}1, [x10], #{bytes}"));
        add(self);
        self.emit(0xd100_0529, "sub x9, x9, #1");
        self.emit_neon_cbnz_to(9, top);
        self.patch_neon_cbz(empty, self.words.len());
        self.emit_fp_mov(width, false, dst, 0);
        if let Type::Int(w) = ty { self.emit_extend(dst, dst, *w); }
    }

    fn neon_sum_lanes(&mut self, reg: u8, size: u32, scalar: char, lanes: &str) {
        let acc = u32::from(reg);
        if size == 3 {
            self.emit(0x5ef1_b800 | (acc << 5) | acc, format_args!("addp d{reg}, v{reg}.2d"));
        } else {
            self.emit(0x4e31_b800 | (size << 22) | (acc << 5) | acc,
                format_args!("addv {scalar}{reg}, v{reg}.{lanes}"));
        }
    }

    pub(super) fn emit_neon_buffer_transfer(
        &mut self, plan: &flisp_ir::BufferTransfer, slots: &HashMap<ValueId, Location>, saved: u32,
    ) -> [Option<usize>; 7] {
        use flisp_ir::CopyOperand::{Immediate, Value};
        let load = |cg: &mut Self, operand, scratch| match operand {
            Immediate(k) => {
                cg.emit_mov_imm64(scratch, k);
                scratch
            }
            Value(v) => cg.load_value(v, slots, scratch, saved),
        };
        let mut fallback = [None; 7];
        let high = load(self, plan.high, 16);
        if plan.low == Immediate(0) {
            self.emit_mov_rr(9, high);
        } else {
            let low = load(self, plan.low, 17);
            self.emit_xrr(0xeb00_0000, "subs", 9, high, low);
            fallback[0] = Some(self.emit_neon_bcond(3));
        }
        self.emit_cmp_imm(9, plan.min_elements(), false);
        fallback[1] = Some(self.emit_neon_bcond(3));
        let scale = plan.stride.trailing_zeros();
        if scale != 0 {
            self.emit_bitfield(9, 9, IntWidth::USize, 64 - scale, 63 - scale);
        }
        for (stream, ptr, guard) in [(plan.source.stream(), 10, 2), (Some(plan.destination), 11, 4)] {
            let Some(stream) = stream else { continue };
            let end = if stream.offset == Immediate(0) {
                high
            } else {
                let offset = load(self, stream.offset, 17);
                self.emit_xrr(0xab00_0000, "adds", 17, high, offset);
                fallback[guard] = Some(self.emit_neon_bcond(2));
                17
            };
            let base = self.load_value(stream.base, slots, ptr, saved);
            if !stream.data_pointer {
                self.emit_ldr_offset(8, base, 8);
                self.emit_cmp(end, 8);
                fallback[guard + 1] = Some(self.emit_neon_bcond(8));
            }
            self.emit(0x8b00_0000 | (u32::from(end) << 16) | (scale << 10) | (u32::from(base) << 5) | u32::from(ptr),
                format_args!("add x{ptr}, x{base}, x{end}, lsl #{scale}"));
            if !stream.data_pointer {
                self.emit_add_imm(ptr, ptr, 16);
            }
        }
        let (backward, check_overlap) = match plan.source {
            flisp_ir::TransferSource::Copy { backward, check_overlap, .. } => (backward, check_overlap),
            flisp_ir::TransferSource::Fill(seed) => {
                if seed == Immediate(0) {
                    self.emit_neon_movi_zero(0);
                } else {
                    let value = load(self, seed, 10);
                    self.neon_dup(scale, 0, value);
                }
                self.emit_xrr(0xcb00_0000, "sub", 10, 11, 9);
                let tails = [4, 8].map(|bytes| {
                    if plan.stride > bytes { return None; }
                    self.emit_cmp_imm(9, bytes * 2, false);
                    let larger = self.emit_neon_bcond(2);
                    if bytes == 4 {
                        self.emit(0xbd00_0140, "str s0, [x10]");
                        self.emit(0xbc1f_c160, "stur s0, [x11, #-4]");
                    } else {
                        self.emit_neon_str_d(0, 10);
                        self.emit(0xfc1f_8160, "stur d0, [x11, #-8]");
                    }
                    let done = self.emit_neon_bcond(3);
                    self.patch_neon_bcond(larger, self.words.len());
                    Some(done)
                });
                self.emit_cmp_imm(9, 64, false);
                let short = self.emit_neon_bcond(3);
                let wide = self.words.len();
                for _ in 0..2 {
                    self.emit(0xac81_0140, "stp q0, q0, [x10], #32");
                }
                self.emit(0xd101_0129, "sub x9, x9, #64");
                self.emit_cmp_imm(9, 64, false);
                let more = self.emit_neon_bcond(2);
                self.patch_neon_bcond(more, wide);
                self.patch_neon_bcond(short, self.words.len());
                self.emit_cmp_imm(9, 16, false);
                let last = self.emit_neon_bcond(9);
                let narrow = self.words.len();
                self.emit(0x3c81_0540, "str q0, [x10], #16");
                self.emit(0xd100_4129, "sub x9, x9, #16");
                self.emit_cmp_imm(9, 16, false);
                let more = self.emit_neon_bcond(8);
                self.patch_neon_bcond(more, narrow);
                self.patch_neon_bcond(last, self.words.len());
                self.emit(0x3c9f_0160, "stur q0, [x11, #-16]");
                for done in tails.into_iter().flatten() { self.patch_neon_bcond(done, self.words.len()); }
                return fallback;
            }
        };
        if check_overlap {
            let (a, b) = if backward { (10, 11) } else { (11, 10) };
            self.emit_xrr(0xcb00_0000, "sub", 17, a, b);
            self.emit_cmp(17, 9);
            fallback[6] = Some(self.emit_neon_bcond(3));
        }
        if backward {
            self.emit_xrr(0xcb00_0000, "sub", 10, 10, 9);
            self.emit_xrr(0xcb00_0000, "sub", 11, 11, 9);
            self.emit_neon_ldr_q(1, 10, 0);
            self.emit(0xd100_4129, "sub x9, x9, #16");
        } else {
            self.emit(0x3cdf_0141, "ldur q1, [x10, #-16]");
            self.emit_xrr(0xcb00_0000, "sub", 9, 31, 9);
        }
        let next = self.words.len();
        self.emit(0x3ce9_6940, "ldr q0, [x10, x9]");
        self.emit(0x3ca9_6960, "str q0, [x11, x9]");
        let more = if backward {
            self.emit(0xf100_4129, "subs x9, x9, #16");
            self.emit_neon_bcond(8)
        } else {
            self.emit_add_imm(9, 9, 16);
            self.emit_cmp_imm(9, 16, true);
            self.emit_neon_bcond(11)
        };
        self.patch_neon_bcond(more, next);
        if backward {
            self.emit_neon_str_q(1, 11, 0);
        } else {
            self.emit(0x3c9f_0161, "stur q1, [x11, #-16]");
        }
        fallback
    }

    pub(super) fn emit_neon_byte_map(
        &mut self, map: &flisp_ir::ByteMap, slots: &HashMap<ValueId, Location>, saved: u32,
    ) -> [usize; 2] {
        let end = self.load_value(map.end, slots, 9, saved);
        let index = self.load_value(map.index, slots, 11, saved);
        self.emit_xrr(0xeb00_0000, "subs", 9, end, index);
        let reversed = self.emit_neon_bcond(3);
        self.emit_cmp_imm(9, 8, false);
        let scalar = self.emit_neon_bcond(3);
        let src = self.load_value(map.source, slots, 10, saved);
        self.emit_xrr(0x8b00_0000, "add", 10, src, index);
        self.emit_add_imm(10, 10, 16);
        let dst = self.load_value(map.destination, slots, 11, saved);
        self.emit_add_imm(11, dst, 16);
        let splat = |cg: &mut Self, reg: u8, operand| match operand {
            flisp_ir::CopyOperand::Immediate(byte) => {
                let bits = byte as u32;
                let imm = ((bits >> 5) << 16) | ((bits & 31) << 5);
                cg.emit(0x4f00_e400 | imm | u32::from(reg), format_args!("movi v{reg}.16b, #{byte}"));
            }
            flisp_ir::CopyOperand::Value(v) => {
                let src = cg.load_value(v, slots, 16, saved);
                cg.neon_dup(0, reg, src);
            }
        };
        match map.transform {
            ByteTransform::Copy => {}
            ByteTransform::Shift { start, width, delta } => {
                for (reg, byte) in [(2, start), (3, width), (4, delta)] {
                    splat(self, reg, flisp_ir::CopyOperand::Immediate(byte.into()));
                }
            }
            ByteTransform::Replace { target, replacement } => {
                splat(self, 2, target);
                splat(self, 3, replacement);
            }
        }
        self.emit_cmp_imm(9, 16, false);
        let wide = self.emit_neon_bcond(2);
        self.emit_neon_map_packets(8, map.transform);
        let done = self.words.len();
        self.emit(0x1400_0000, "b .map_done");
        self.patch_neon_bcond(wide, self.words.len());
        self.emit_neon_map_packets(16, map.transform);
        self.words[done] |= (self.words.len() - done) as u32;
        [reversed, scalar]
    }

    fn emit_neon_map_packets(&mut self, width: u32, transform: ByteTransform) {
        let next = self.words.len();
        self.emit(0xf100_0129 | width << 10, format_args!("subs x9, x9, #{width}"));
        self.emit(0x9a9f_2129, "csel x9, x9, xzr, hs");
        let (load, store, size) = if width == 8 {
            (0xfc69_6940, 0xfc29_6960, 'd')
        } else {
            (0x3ce9_6940, 0x3ca9_6960, 'q')
        };
        self.emit(load, format_args!("ldr {size}0, [x10, x9]"));
        match transform {
            ByteTransform::Copy => {}
            ByteTransform::Shift { .. } => {
                self.neon_rrr(0x6e20_8400, "sub", "16b", 1, 0, 2);
                self.neon_rrr(0x6e20_3400, "cmhi", "16b", 1, 3, 1);
                self.neon_rrr(0x4e20_1c00, "and", "16b", 1, 1, 4);
                self.neon_rrr(0x4e20_8400, "add", "16b", 0, 0, 1);
            }
            ByteTransform::Replace { .. } => {
                self.neon_rrr(0x6e20_8c00, "cmeq", "16b", 1, 0, 2);
                self.neon_rrr(0x6ea0_1c00, "bit", "16b", 0, 3, 1);
            }
        }
        self.emit(store, format_args!("str {size}0, [x11, x9]"));
        let more = self.emit_neon_bcond(8);
        self.patch_neon_bcond(more, next);
    }

    fn neon_rrr(&mut self, word: u32, name: &str, lanes: &str, dst: u8, a: u8, b: u8) {
        self.emit(word | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(dst),
            format_args!("{name} v{dst}.{lanes}, v{a}.{lanes}, v{b}.{lanes}"));
    }

    fn neon_mul_2d(&mut self, dst: u8, a: u8, b: u8) {
        self.emit(0x0ea1_281e | (u32::from(a) << 5), format_args!("xtn v30.2s, v{a}.2d"));
        if a == b {
            self.emit(0x0f20_841f | (u32::from(a) << 5), format_args!("shrn v31.2s, v{a}.2d, #32"));
            self.emit(0x2ebf_c3c0 | u32::from(dst), format_args!("umull v{dst}.2d, v30.2s, v31.2s"));
            self.emit_neon_shl_2d(dst, dst, 33);
            self.emit(0x2ebe_83c0 | u32::from(dst), format_args!("umlal v{dst}.2d, v30.2s, v30.2s"));
        } else {
            self.emit(0x4ea0_081d | (u32::from(a) << 5), format_args!("rev64 v29.4s, v{a}.4s"));
            self.emit(0x0ea1_281f | (u32::from(b) << 5), format_args!("xtn v31.2s, v{b}.2d"));
            self.neon_rrr(0x4ea0_9c00, "mul", "4s", 29, 29, b);
            self.neon_rrr(0x4ea0_bc00, "addp", "4s", 29, 29, 29);
            self.emit(0x2ea1_3ba0 | u32::from(dst), format_args!("shll v{dst}.2d, v29.2s, #32"));
            self.emit(0x2ebf_83c0 | u32::from(dst), format_args!("umlal v{dst}.2d, v30.2s, v31.2s"));
        }
    }

    fn neon_binary(&mut self, s: &Schedule, op: Intrinsic, dst: u8, a: u8, b: u8, scalar: bool) {
        use Intrinsic::*;
        let size = s.size << 22;
        let (word, name, lanes) = match op {
            IntAdd => (0x4e20_8400 | size, "add", s.lanes()),
            IntSub => (0x6e20_8400 | size, "sub", s.lanes()),
            IntMul if s.size == 3 => return self.neon_mul_2d(dst, a, b),
            IntMul => (0x4e20_9c00 | size, "mul", s.lanes()),
            BitAnd => (0x4e20_1c00, "and", "16b"),
            BitOr => (0x4ea0_1c00, "orr", "16b"),
            BitXor => (0x6e20_1c00, "eor", "16b"),
            Eq => (0x6e20_8c00 | size, "cmeq", s.lanes()),
            Gt => (0x4e20_3400 | size, "cmgt", s.lanes()),
            FAdd | FSub | FMul | FDiv if scalar => {
                let ty = &s.plan.element;
                let Some(ScalarOp::FloatAlu(w, word, name)) = ScalarOp::select(op, [ty, ty].into_iter(), ty) else { unreachable!() };
                let (fmt, fp, _) = fp_format(w);
                self.emit(word | fmt | (u32::from(b) << 16) | (u32::from(a) << 5) | u32::from(dst),
                    format_args!("{name} {fp}{dst}, {fp}{a}, {fp}{b}"));
                return;
            }
            FAdd => (0x4e20_d400 | (size & (1 << 22)), "fadd", s.lanes()),
            FSub => (0x4ea0_d400 | (size & (1 << 22)), "fsub", s.lanes()),
            FMul => (0x6e20_dc00 | (size & (1 << 22)), "fmul", s.lanes()),
            FDiv => (0x6e20_fc00 | (size & (1 << 22)), "fdiv", s.lanes()),
            _ => unreachable!(),
        };
        self.neon_rrr(word, name, lanes, dst, a, b);
    }

    fn neon_packet(&mut self, s: &Schedule, offset: u32, acc: u8, scalar: bool) {
        let stride = s.plan.stride;
        for (stream, &base) in BASE[..s.streams].iter().enumerate() {
            if !s.loads[stream] {
                continue;
            }
            let r = stream as u8 * stride;
            let address = (u32::from(base) << 5) | u32::from(r);
            if stride > 1 {
                let (word, name, step) = match (stride, scalar) {
                    (2, false) => (0x4cdf_8c00, "ld2", 32),
                    (4, false) => (0x4cdf_0c00, "ld4", 64),
                    (2, true) => (0x4dff_cc00, "ld2r", 16),
                    (4, true) => (0x4dff_ec00, "ld4r", 32),
                    _ => unreachable!(),
                };
                self.emit(word | address, format_args!("{name} {{v{r}.2d-v{}.2d}}, [x{base}], #{step}", r + stride - 1));
            } else if scalar {
                self.emit(0x3d40_0000 | (s.size << 30) | address, format_args!("ldr {}{r}, [x{base}]", s.scalar()));
            } else {
                self.emit_neon_ldr_q(r, base, offset);
            }
        }
        let reg = |i: u8| s.regs[usize::from(i)];
        for (i, &lane) in s.plan.lanes.iter().enumerate() {
            let dst = s.regs[i];
            if dst == UNUSED {
                continue;
            }
            match lane {
                LaneOp::Binary { op, lhs, rhs } => self.neon_binary(s, op, dst, reg(lhs), reg(rhs), scalar),
                LaneOp::Shift { left, value, bits } => {
                    let src = reg(value);
                    if bits == 0 {
                        self.emit_neon_shl_2d(dst, src, 0);
                        continue;
                    }
                    let width = 8 << s.size;
                    let (word, name, imm) = if left {
                        (0x4f00_5400, "shl", width + u32::from(bits))
                    } else {
                        (0x6f00_0400, "ushr", 2 * width - u32::from(bits))
                    };
                    let lanes = s.lanes();
                    self.emit(word | (imm << 16) | (u32::from(src) << 5) | u32::from(dst),
                        format_args!("{name} v{dst}.{lanes}, v{src}.{lanes}, #{bits}"));
                }
                LaneOp::Select { mask, yes, no } => {
                    let (mask, yes, no) = (reg(mask), reg(yes), reg(no));
                    if dst == no {
                        self.neon_rrr(0x6ea0_1c00, "bit", "16b", dst, yes, mask);
                    } else if dst == yes {
                        self.neon_rrr(0x6ee0_1c00, "bif", "16b", dst, no, mask);
                    } else {
                        self.emit_neon_shl_2d(dst, mask, 0);
                        self.neon_rrr(0x6e60_1c00, "bsl", "16b", dst, yes, no);
                    }
                }
                _ => {}
            }
        }
        let result = s.regs[s.plan.lanes.len() - 1];
        match s.plan.sink {
            VectorSink::Store { stream, .. } => {
                let base = BASE[usize::from(stream)];
                if scalar {
                    self.emit(0x3d00_0000 | (s.size << 30) | (u32::from(base) << 5) | u32::from(result),
                        format_args!("str {}{result}, [x{base}]", s.scalar()));
                } else {
                    self.emit_neon_str_q(result, base, offset);
                }
            }
            VectorSink::Reduce { op, .. } => self.neon_binary(s, op, acc, acc, result, scalar),
        }
    }

    fn neon_repeat(&mut self, s: &Schedule, packets: u8, scalar: bool) {
        let bytes = if scalar { 1 << s.size } else { 16 * u32::from(packets) };
        let step = (bytes >> s.size) * u32::from(s.plan.stride);
        let subs = 0xf100_0129 | (step << 10);
        self.emit(subs, format_args!("subs x9, x9, #{step}"));
        let skip = self.emit_neon_bcond(3);
        let top = self.words.len();
        if s.backward() {
            for &base in &BASE[..s.streams] {
                self.emit(0xd100_0000 | (bytes << 10) | (u32::from(base) << 5) | u32::from(base),
                    format_args!("sub x{base}, x{base}, #{bytes}"));
            }
        }
        for p in 0..packets {
            let offset = if s.backward() { packets - 1 - p } else { p };
            self.neon_packet(s, u32::from(offset) * 16, ACC + p, scalar);
        }
        if scalar && s.size == 3 {
            self.patch_neon_bcond(skip, self.words.len());
            return;
        }
        if !s.backward() && s.plan.stride == 1 {
            for &base in &BASE[..s.streams] {
                self.emit_add_imm(base, base, bytes);
            }
        }
        self.emit(subs, format_args!("subs x9, x9, #{step}"));
        let repeat = self.emit_neon_bcond(2);
        self.patch_neon_bcond(repeat, top);
        self.patch_neon_bcond(skip, self.words.len());
        if !scalar {
            self.emit_add_imm(9, 9, step);
        }
    }

    fn neon_horizontal(&mut self, s: &Schedule, op: Intrinsic) {
        let acc = u32::from(ACC);
        if op == Intrinsic::IntAdd {
            self.neon_sum_lanes(ACC, s.size, s.scalar(), s.lanes());
        } else {
            for shift in (s.size..=3).rev() {
                let n = 1 << shift;
                self.emit(0x6e00_0000 | (acc << 16) | (n << 11) | (acc << 5) | (acc + 1),
                    format_args!("ext v{}.16b, v{ACC}.16b, v{ACC}.16b, #{n}", ACC + 1));
                self.neon_binary(s, op, ACC, ACC, ACC + 1, false);
            }
        }
    }

    fn neon_parameter(&mut self, s: &Schedule, p: u8) -> u8 {
        let word = usize::from(p) + if self.has_runtime { 0 } else { s.streams };
        if let Some(&reg) = ARG_REGS.get(word) {
            reg
        } else {
            self.emit_stack(true, 11, ((word - ARG_REGS.len()) * 8) as u32);
            11
        }
    }

    pub(super) fn neon_dup(&mut self, size: u32, dst: u8, src: u8) {
        let gp = if size == 3 { 'x' } else { 'w' };
        self.emit(0x4e00_0c00 | (1 << (16 + size)) | (u32::from(src) << 5) | u32::from(dst),
            format_args!("dup v{dst}.{}, {gp}{src}", LANES[size as usize]));
    }

    pub(super) fn try_emit_neon_plan(&mut self, func: &SsaFunction, plan: &VectorPlan) -> bool {
        let Some(s) = Schedule::new(func, plan) else { return false };
        let start = self.words.len() * 4;
        let primary = plan.length_stream;
        let mut misses = [None; 2];
        if self.has_runtime {
            self.emit_ldr_offset(9, primary, 8);
        } else {
            self.emit_mov_rr(9, primary * 2 + 1);
        }
        if s.streams == 2 {
            let other = 1 - primary;
            let length = if self.has_runtime {
                self.emit_ldr_offset(11, other, 8);
                11
            } else {
                other * 2 + 1
            };
            self.emit_cmp(length, 9);
            misses[0] = Some(self.emit_neon_bcond(if plan.equal_lengths { 1 } else { 3 }));
        }
        for (i, &base) in BASE[..s.streams].iter().enumerate() {
            if self.has_runtime {
                self.emit_ldr_offset(base, i as u8, 16);
            } else {
                self.emit_mov_rr(base, i as u8 * 2);
            }
        }
        if s.streams == 2 && let VectorSink::Store { stream, backward } = plan.sink {
            let later = usize::from(stream) ^ usize::from(backward);
            self.emit_xrr(0xeb00_0000, "subs", 11, BASE[later], BASE[1 - later]);
            let ordered = self.emit_neon_bcond(9);
            self.emit(0xeb4b_013f | (s.size << 10), format_args!("cmp x9, x11, lsr #{}", s.size));
            misses[1] = Some(self.emit_neon_bcond(8));
            self.patch_neon_bcond(ordered, self.words.len());
        }
        if s.backward() {
            for &base in &BASE[..s.streams] {
                self.emit(0x8b09_0000 | (s.size << 10) | (u32::from(base) << 5) | u32::from(base),
                    format_args!("add x{base}, x{base}, x9, lsl #{}", s.size));
            }
        }
        for (i, &lane) in plan.lanes.iter().enumerate() {
            let dst = s.regs[i];
            if dst == UNUSED {
                continue;
            }
            match lane {
                LaneOp::Parameter(p) => {
                    let src = self.neon_parameter(&s, p);
                    self.neon_dup(s.size, dst, src);
                }
                LaneOp::Splat(0) => self.emit_neon_movi_zero(dst),
                LaneOp::Splat(bits) => {
                    self.emit_mov_imm64(11, bits);
                    self.neon_dup(s.size, dst, 11);
                }
                _ => {}
            }
        }
        if let VectorSink::Reduce { op, .. } = plan.sink {
            if op == Intrinsic::IntMul {
                self.emit_mov_imm64(11, 1);
            }
            for reg in ACC..ACC + s.unroll {
                match op {
                    Intrinsic::BitAnd => self.emit(0x4f07_e7e0 | u32::from(reg), format_args!("movi v{reg}.16b, #255")),
                    Intrinsic::IntMul => self.neon_dup(s.size, reg, 11),
                    _ => self.emit_neon_movi_zero(reg),
                }
            }
        }
        if s.unroll > 1 {
            self.neon_repeat(&s, s.unroll, false);
            if let VectorSink::Reduce { op, .. } = plan.sink {
                let mut active = s.unroll;
                while active > 1 {
                    active /= 2;
                    for reg in ACC..ACC + active {
                        self.neon_binary(&s, op, reg, reg, reg + active, false);
                    }
                }
            }
        }
        self.neon_repeat(&s, 1, false);
        if let VectorSink::Reduce { op, .. } = plan.sink {
            self.neon_horizontal(&s, op);
        }
        self.neon_repeat(&s, 1, true);
        match plan.sink {
            VectorSink::Store { .. } => self.emit_mov_imm64(0, 0),
            VectorSink::Reduce { op, init } => {
                let Type::Int(width) = func.ret_ty else { unreachable!() };
                self.emit_fp_mov(FloatWidth::F64, false, 0, ACC);
                let identity = match op {
                    Intrinsic::BitAnd => u64::MAX,
                    Intrinsic::IntMul => 1,
                    _ => 0,
                };
                if plan.seed.is_some() || init != identity {
                    let src = if let Some(p) = plan.seed {
                        self.neon_parameter(&s, p)
                    } else {
                        self.emit_mov_imm64(11, init);
                        11
                    };
                    let ty = &func.ret_ty;
                    let Some(ScalarOp::IntAlu(word, name, _)) = ScalarOp::select(op, [ty, ty].into_iter(), ty) else { unreachable!() };
                    self.emit_xrr(word, name, 0, 0, src);
                }
                self.emit_extend(0, 0, width);
            }
        }
        let arity = func.params.len() + if self.has_runtime { 0 } else { s.streams };
        self.emit_adjust_sp(stack_arg_bytes(arity), true);
        self.emit(0xd65f_03c0, "ret");
        for miss in misses.into_iter().flatten() {
            self.patch_neon_bcond(miss, self.words.len());
        }
        self.record_simd(func, start);
        s.streams == 1
    }
}
