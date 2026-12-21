use super::*;
use flisp_ir::{LaneOp, VectorPlan, VectorSink};

fn opcode(op: Intrinsic, log: u8, scalar: bool) -> u16 {
    let index = log as usize;
    match op {
        Intrinsic::IntAdd => [0xfc, 0xfd, 0xfe, 0xd4][index],
        Intrinsic::IntSub => [0xf8, 0xf9, 0xfa, 0xfb][index],
        Intrinsic::IntMul => [0, 0xd5, 0x140, 0][index],
        Intrinsic::BitXor => 0xef,
        Intrinsic::BitOr => 0xeb,
        Intrinsic::BitAnd => 0xdb,
        Intrinsic::Eq => [0x74, 0x75, 0x76, 0x129][index],
        Intrinsic::Gt => [0x64, 0x65, 0x66, 0x137][index],
        Intrinsic::FAdd | Intrinsic::FSub | Intrinsic::FMul | Intrinsic::FDiv => {
            let prefix = match (log, scalar) {
                (2, false) => 0x800,
                (3, false) => 0,
                (2, true) => 0x400,
                _ => 0xc00,
            };
            prefix
                | match op {
                    Intrinsic::FAdd => 0x58,
                    Intrinsic::FSub => 0x5c,
                    Intrinsic::FMul => 0x59,
                    _ => 0x5e,
                }
        }
        _ => unreachable!(),
    }
}

fn operands(op: LaneOp, mut visit: impl FnMut(u8)) {
    match op {
        LaneOp::Binary { lhs, rhs, .. } => {
            visit(lhs);
            visit(rhs);
        }
        LaneOp::Shift { value, .. } => visit(value),
        LaneOp::Select { mask, yes, no } => {
            visit(mask);
            visit(yes);
            visit(no);
        }
        LaneOp::Parameter(_) | LaneOp::Splat(_) | LaneOp::Load { .. } => {}
    }
}

struct Schedule<'a> {
    plan: &'a VectorPlan,
    regs: [u8; 32],
    fields: [[u8; 4]; 2],
    temp: u8,
    acc: u8,
    unroll: u8,
    streams: u8,
    log: u8,
    dq: bool,
    seed: u8,
}

impl<'a> Schedule<'a> {
    fn new(plan: &'a VectorPlan, streams: u8, cc: CallingConv, dq: bool) -> Option<Self> {
        let log = native_element_stride(&plan.element).trailing_zeros() as u8;
        let limit = if cc == CallingConv::Win64 { 6 } else { 16 } - u8::from(plan.seed.is_some());
        let mul_temp = if log == 0 || log == 3 && !dq { 2 } else { 0 };
        let mut last = [0; 32];
        let mut scratch = match (plan.stride, plan.sink) {
            (4, _) => 5,
            (1, VectorSink::Store { .. }) => 0,
            _ => 1,
        };
        if matches!(
            plan.sink,
            VectorSink::Reduce {
                op: Intrinsic::IntMul,
                ..
            }
        ) {
            scratch = scratch.max(mul_temp + 1);
        }
        let mut cost = 0;
        last[plan.lanes.len() - 1] = plan.lanes.len();
        for (i, &op) in plan.lanes.iter().enumerate().rev() {
            if last[i] == 0 {
                continue;
            }
            operands(op, |x| last[x as usize] = last[x as usize].max(i));
            match op {
                LaneOp::Binary {
                    op: Intrinsic::IntMul,
                    ..
                } => {
                    scratch = scratch.max(mul_temp);
                    cost += if mul_temp == 0 { 2 } else { 8 };
                }
                LaneOp::Shift { .. } if log == 0 => {
                    scratch = scratch.max(1);
                    cost += 5;
                }
                LaneOp::Load { .. } => cost += plan.stride,
                LaneOp::Parameter(_) | LaneOp::Splat(_) => {}
                _ => cost += 1,
            }
        }
        let mut regs = [u8::MAX; 32];
        let mut fields = [[u8::MAX; 4]; 2];
        let mut live = 0u32;
        let mut alloc = |i: usize, live: &mut u32| {
            let r = live.trailing_ones() as u8;
            if r >= limit {
                return None;
            }
            *live |= 1 << r;
            regs[i] = r;
            Some(r)
        };
        for (i, &op) in plan.lanes.iter().enumerate() {
            if last[i] == 0 {
                continue;
            }
            match op {
                LaneOp::Splat(_) | LaneOp::Parameter(_) => {
                    alloc(i, &mut live)?;
                    last[i] = usize::MAX;
                }
                LaneOp::Load { stream, field } => {
                    fields[stream as usize][field as usize] = alloc(i, &mut live)?;
                }
                _ => {}
            }
        }
        let mut peak = live.count_ones() as u8;
        for (i, &op) in plan.lanes.iter().enumerate() {
            if last[i] == 0
                || matches!(
                    op,
                    LaneOp::Splat(_) | LaneOp::Parameter(_) | LaneOp::Load { .. }
                )
            {
                continue;
            }
            operands(op, |x| {
                if last[x as usize] == i {
                    live &= !(1 << regs[x as usize]);
                }
            });
            let r = live.trailing_ones() as u8;
            if r >= limit {
                return None;
            }
            regs[i] = r;
            live |= 1 << r;
            peak = peak.max(r + 1);
        }
        let acc = peak + scratch;
        if acc > limit {
            return None;
        }
        let available = match plan.sink {
            VectorSink::Reduce { .. } => limit - acc,
            VectorSink::Store { .. } => 4,
        };
        let unroll = match available {
            0 => return None,
            1 => 1,
            2..=3 => 2,
            _ if cost > 18 || plan.stride == 4 || log == 0 => 2,
            _ => 4,
        };
        Some(Self {
            plan,
            regs,
            fields,
            temp: peak,
            acc,
            unroll,
            streams,
            log,
            dq,
            seed: limit,
        })
    }
}

impl X86_64Codegen {
    pub(super) fn emit_reduction(&mut self, sum: &crate::runtime_abi::Reduction, ty: &Type) {
        let float = matches!(ty, Type::Float(_));
        self.annotate(format_args!("  ; [packed sum {ty:?}, vectorize={}]\n", sum.vectorize));
        if sum.seed.is_some() {
            self.code.extend_from_slice(&[0x66, 0x48, 0x0f, 0x6e, 0xc0]);
        } else {
            self.emit_affine_xmm_rr(0xef, 0, 0);
        }
        if sum.vectorize {
            let op = opcode(if float { Intrinsic::FAdd } else { Intrinsic::IntAdd }, sum.log, false);
            let fixed = self.begin_avx2().is_some_and(|token| {
                self.sum_packets(op, sum.log, true);
                self.end_avx2(token)
            });
            if !fixed { self.sum_packets(op, sum.log, false); }
        }
        if !float { self.code.extend_from_slice(&[0x66, 0x48, 0x0f, 0x7e, 0xc0]); }
        self.emit_test_rr(R11, R11);
        let empty = self.emit_jcc_rel32_placeholder(0x84);
        let top = self.code.len();
        if float {
            self.code.extend_from_slice(&[if sum.log == 3 { 0xf2 } else { 0xf3 }, 0x41, 0x0f, 0x58, 0x02]);
        } else {
            if sum.log == 1 { self.code.push(0x66); }
            self.emit_rex(sum.log == 3, RAX, 0, R10);
            self.code.extend_from_slice(&[if sum.log == 0 { 0x02 } else { 0x03 }, 0x02]);
        }
        self.emit_add_ri8(R10, 1 << sum.log);
        self.emit_sub_ri8(R11, 1);
        let repeat = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(repeat, top);
        self.patch_rel32(empty, self.code.len());
        match ty {
            Type::Int(w) => self.normalize_int(RAX, *w),
            Type::Float(FloatWidth::F32) => self.code.extend_from_slice(&[0x66, 0x0f, 0x7e, 0xc0]),
            Type::Float(FloatWidth::F64) => self.code.extend_from_slice(&[0x66, 0x48, 0x0f, 0x7e, 0xc0]),
            _ => unreachable!(),
        }
    }

    fn sum_packets(&mut self, op: u16, log: u8, wide: bool) {
        let bytes = if wide { 32 } else { 16 };
        let lanes = bytes >> log;
        let add = |cg: &mut Self, a: u8, b: u8| {
            if op == 0x858 {
                cg.code.extend_from_slice(&[0x0f, 0x58, 0xc0 | (a << 3) | b]);
            } else {
                cg.emit_affine_xmm_rr(op as u8, a, b);
            }
        };
        let load = |cg: &mut Self, r: u8, offset| {
            if wide {
                cg.vex_mem(0x46f, r, 0, R10, offset);
            } else {
                cg.code.extend_from_slice(&[0xf3, 0x41, 0x0f, 0x6f]);
                cg.emit_modrm_disp(r, R10, offset);
            }
        };
        let accumulate = |cg: &mut Self, r: u8, offset| {
            if wide {
                cg.vex_mem(op, r, r, R10, offset);
            } else {
                load(cg, 5, offset);
                add(cg, r, 5);
            }
        };
        let advance = |cg: &mut Self, count| {
            cg.avx_advance(1, bytes * count);
            if let Ok(n) = i8::try_from(lanes * count) { cg.emit_sub_ri8(R11, n); }
            else { cg.emit_sub_ri32(R11, lanes * count); }
        };
        self.emit_cmp_ri8(R11, lanes as i8);
        let short = self.emit_jcc_rel32_placeholder(0x82);
        load(self, 1, 0);
        advance(self, 1);
        self.emit_cmp_ri8(R11, (lanes * 3) as i8);
        let few = self.emit_jcc_rel32_placeholder(0x82);
        for i in 0..3 { load(self, 2 + i, i32::from(i) * bytes); }
        advance(self, 3);
        self.emit_cmp_ri32(R11, lanes * 4);
        let fold = self.emit_jcc_rel32_placeholder(0x82);
        let top = self.code.len();
        for i in 0..4 { accumulate(self, 1 + i, i32::from(i) * bytes); }
        advance(self, 4);
        self.emit_cmp_ri32(R11, lanes * 4);
        let repeat = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(repeat, top);
        self.patch_rel32(fold, self.code.len());
        for (a, b) in [(1, 3), (2, 4), (1, 2)] {
            if wide { self.vex_rr(op, a, a, b); } else { add(self, a, b); }
        }
        self.patch_rel32(few, self.code.len());
        self.emit_cmp_ri8(R11, lanes as i8);
        let tail = self.emit_jcc_rel32_placeholder(0x82);
        let top = self.code.len();
        accumulate(self, 1, 0);
        advance(self, 1);
        self.emit_cmp_ri8(R11, lanes as i8);
        let repeat = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(repeat, top);
        self.patch_rel32(tail, self.code.len());
        if wide {
            self.vex_rr(0x239, 1, 0, 2);
            self.code.push(1);
            self.vex128_rr(op, 1, 1, 2);
            self.vzeroupper();
        }
        for i in (log..=3).rev() {
            self.emit_affine_xmm_rr(0x6f, 2, 1);
            self.code.extend_from_slice(&[0x66, 0x0f, 0x73, 0xda, 1 << i]);
            add(self, 1, 2);
        }
        add(self, 0, 1);
        self.patch_rel32(short, self.code.len());
    }

    fn packed_shift(&mut self, log: u8, dst: u8, src: u8, left: bool, bits: u8) {
        self.vex_rr(0x70 + u16::from(log), if left { 6 } else { 2 }, dst, src);
        self.code.push(bits);
    }

    fn byte_shift(&mut self, dst: u8, src: u8, left: bool, bits: u8, t: u8) {
        self.packed_shift(1, t, src, !left, 8);
        self.packed_shift(1, t, t, left, 8 + bits);
        self.packed_shift(1, dst, src, left, 8 + bits);
        self.packed_shift(1, dst, dst, !left, 8);
        self.vex_rr(0xeb, dst, dst, t);
    }

    fn avx_mul(&mut self, dst: u8, a: u8, b: u8, t: u8) {
        self.packed_shift(3, t, a, false, 32);
        self.vex_rr(0xf4, t, t, b);
        if a == b {
            self.packed_shift(3, t, t, true, 33);
        } else {
            self.packed_shift(3, t + 1, b, false, 32);
            self.vex_rr(0xf4, t + 1, t + 1, a);
            self.vex_rr(0xd4, t, t, t + 1);
            self.packed_shift(3, t, t, true, 32);
        }
        self.vex_rr(0xf4, dst, a, b);
        self.vex_rr(0xd4, dst, dst, t);
    }

    fn avx_binary(&mut self, s: &Schedule, op: Intrinsic, dst: u8, a: u8, b: u8, scalar: bool) {
        let t = s.temp;
        match (op, s.log) {
            (Intrinsic::IntMul, 3) if s.dq => {
                self.code.extend_from_slice(&[
                    0x62,
                    0xf2 ^ ((dst & 8) << 4) ^ ((b & 8) << 2),
                    0xfd ^ (a << 3),
                    0x28,
                    0x40,
                    0xc0 | ((dst & 7) << 3) | (b & 7),
                ]);
            }
            (Intrinsic::IntMul, 3) => self.avx_mul(dst, a, b, t),
            (Intrinsic::IntMul, 0) => {
                self.packed_shift(1, t, a, false, 8);
                self.packed_shift(1, t + 1, b, false, 8);
                self.vex_rr(0xd5, t, t, t + 1);
                self.packed_shift(1, t, t, true, 8);
                self.vex_rr(0xd5, dst, a, b);
                self.packed_shift(1, dst, dst, true, 8);
                self.packed_shift(1, dst, dst, false, 8);
                self.vex_rr(0xeb, dst, dst, t);
            }
            _ if scalar && matches!(s.plan.element, Type::Float(_)) => {
                self.vex128_rr(opcode(op, s.log, true), dst, a, b)
            }
            _ => self.vex_rr(opcode(op, s.log, false), dst, a, b),
        }
    }

    fn avx_splat(&mut self, log: u8, dst: u8, src: u8) {
        self.vex128_rr(0x106e, dst, 0, src);
        self.vex_rr([0x178, 0x179, 0x158, 0x159][log as usize], dst, 0, dst);
    }

    fn avx_parameters(&mut self, s: &Schedule) {
        let extra = if self.has_runtime { 0 } else { s.streams };
        let regs = self.cc.arg_regs();
        let arg = |p: u8| regs[usize::from(p + extra)];
        if let Some(p) = s.plan.seed {
            self.vex128_rr(0x106e, s.seed, 0, arg(p));
        }
        for (i, &op) in s.plan.lanes.iter().enumerate() {
            if let LaneOp::Parameter(p) = op
                && s.regs[i] != u8::MAX
            {
                self.avx_splat(s.log, s.regs[i], arg(p));
            }
        }
    }

    fn avx_constants(&mut self, s: &Schedule, scratch: u8) {
        for (i, &op) in s.plan.lanes.iter().enumerate() {
            if let LaneOp::Splat(bits) = op
                && s.regs[i] != u8::MAX
            {
                let reg = s.regs[i];
                match bits {
                    0 => self.vex_rr(0xef, reg, reg, reg),
                    u64::MAX => self.vex_rr(0x76, reg, reg, reg),
                    _ => {
                        self.emit_mov_ri64(scratch, bits as i64);
                        self.avx_splat(s.log, reg, scratch);
                    }
                }
            }
        }
    }

    fn avx_inputs(&mut self, s: &Schedule, disp: i32, scalar: bool) {
        for stream in 0..s.streams as usize {
            let base = [R10, R11][stream];
            let fields = s.fields[stream];
            let t = s.temp;
            if scalar {
                for (j, r) in fields.into_iter().enumerate() {
                    if r != u8::MAX {
                        match s.log {
                            0 | 1 => {
                                self.vex128_mem(
                                    if s.log == 0 { 0x220 } else { 0xc4 },
                                    r,
                                    r,
                                    base,
                                    disp,
                                );
                                self.code.push(0);
                            }
                            2 => self.vex128_mem(0x6e, r, 0, base, disp),
                            _ => self.vex128_mem(0x47e, r, 0, base, disp + 8 * j as i32),
                        }
                    }
                }
            } else if s.plan.stride == 1 {
                if fields[0] != u8::MAX {
                    self.vex_mem(0x46f, fields[0], 0, base, disp);
                }
            } else if s.plan.stride == 2 {
                let [lo, hi, _, _] = fields;
                let a = if lo != u8::MAX { lo } else { hi };
                if a == u8::MAX {
                    continue;
                }
                self.vex_mem(0x46f, a, 0, base, disp);
                self.vex_mem(0x46f, t, 0, base, disp + 32);
                if lo != u8::MAX && hi != u8::MAX {
                    self.vex_rr(0x6d, hi, lo, t);
                    self.vex_rr(0x6c, lo, lo, t);
                } else {
                    self.vex_rr(if lo != u8::MAX { 0x6c } else { 0x6d }, a, a, t);
                }
            } else {
                if fields == [u8::MAX; 4] {
                    continue;
                }
                for i in 0..4 {
                    self.vex_mem(0x46f, t + i, 0, base, disp + 32 * i32::from(i));
                }
                for (j, r) in fields.into_iter().enumerate() {
                    if r == u8::MAX {
                        continue;
                    }
                    let op = if j & 1 == 0 { 0x6c } else { 0x6d };
                    self.vex_rr(op, r, t, t + 1);
                    self.vex_rr(op, t + 4, t + 2, t + 3);
                    self.vex_rr(0x246, r, r, t + 4);
                    self.code.push(if j < 2 { 0x20 } else { 0x31 });
                }
            }
        }
    }

    fn avx_packet(&mut self, s: &Schedule, disp: i32, acc: u8, scalar: bool) {
        self.avx_inputs(s, disp, scalar);
        let reg = |i: u8| s.regs[i as usize];
        for (i, &op) in s.plan.lanes.iter().enumerate() {
            let dst = s.regs[i];
            if dst == u8::MAX {
                continue;
            }
            match op {
                LaneOp::Binary { op, lhs, rhs } => {
                    self.avx_binary(s, op, dst, reg(lhs), reg(rhs), scalar)
                }
                LaneOp::Shift { left, value, bits } if s.log == 0 => {
                    self.byte_shift(dst, reg(value), left, bits, s.temp)
                }
                LaneOp::Shift { left, value, bits } => {
                    self.packed_shift(s.log, dst, reg(value), left, bits)
                }
                LaneOp::Select { mask, yes, no } => {
                    self.vex_rr(0x24c, dst, reg(no), reg(yes));
                    self.code.push(reg(mask) << 4);
                }
                _ => {}
            }
        }
        let result = s.regs[s.plan.lanes.len() - 1];
        match s.plan.sink {
            VectorSink::Store { stream, .. } => {
                let base = [R10, R11][stream as usize];
                if scalar {
                    match s.log {
                        0 | 1 => {
                            self.vex128_mem(0x214 + u16::from(s.log), result, 0, base, disp);
                            self.code.push(0);
                        }
                        2 => self.vex128_mem(0x7e, result, 0, base, disp),
                        _ => self.vex128_mem(0xd6, result, 0, base, disp),
                    }
                } else {
                    self.vex_mem(0x47f, result, 0, base, disp);
                }
            }
            VectorSink::Reduce { op, .. } => self.avx_binary(s, op, acc, acc, result, false),
        }
    }

    fn avx_advance(&mut self, streams: u8, bytes: i32) {
        for &base in &[R10, R11][..streams as usize] {
            if let Ok(n) = i8::try_from(bytes) {
                self.emit_add_ri8(base, n);
            } else if bytes == 128 {
                self.emit_sub_ri8(base, -128);
            } else {
                self.emit_add_ri32(base, bytes);
            }
        }
    }

    fn avx_align_store(&mut self, s: &Schedule, stream: u8, backward: bool) {
        let width = 1 << s.log;
        let base = [R10, R11][stream as usize];
        self.emit_cmp_ri8(RAX, (128 >> s.log) as i8);
        let small = self.emit_jcc_rel32_placeholder(0x82);
        let test = self.code.len();
        self.code
            .extend_from_slice(&[0x41, 0xf6, 0xc0 | (base & 7), 32 - width]);
        let aligned = self.emit_jcc_rel32_placeholder(0x84);
        if backward {
            self.avx_advance(s.streams, -i32::from(width));
        }
        self.avx_packet(s, 0, s.acc, true);
        if !backward {
            self.avx_advance(s.streams, i32::from(width));
        }
        self.emit_sub_ri8(RAX, 1);
        let more = self.emit_jcc_rel32_placeholder(0x85);
        self.patch_rel32(more, test);
        self.patch_rel32(aligned, self.code.len());
        self.patch_rel32(small, self.code.len());
    }

    fn avx_repeat(&mut self, s: &Schedule, packets: u8, scalar: bool, backward: bool) {
        let words = (if scalar { 1 } else { 32 >> s.log }) * s.plan.stride;
        let step = (words * packets) as i8;
        let bytes = i32::from(step) << s.log;
        self.emit_sub_ri8(RAX, step);
        let end = self.emit_jcc_rel32_placeholder(0x82);
        if packets > 1 {
            self.align_code_32();
        }
        let top = self.code.len();
        if backward {
            self.avx_advance(s.streams, -bytes);
        }
        for p in 0..packets {
            let i = if backward { packets - 1 - p } else { p };
            self.avx_packet(s, i32::from(i * words) << s.log, s.acc + p, scalar);
        }
        if !backward {
            self.avx_advance(s.streams, bytes);
        }
        self.emit_sub_ri8(RAX, step);
        let again = self.emit_jcc_rel32_placeholder(0x83);
        self.patch_rel32(again, top);
        self.patch_rel32(end, self.code.len());
        self.emit_add_ri8(RAX, step);
    }

    pub(super) fn avx_plan(&mut self, plan: &VectorPlan, streams: u8) -> bool {
        if !self.cpu.can_avx2() {
            return false;
        }
        let available = self.cc.arg_regs().len()
            - if self.has_runtime {
                2
            } else {
                streams as usize
            };
        if plan.seed.is_some_and(|p| p as usize >= available)
            || plan
                .lanes
                .iter()
                .any(|op| matches!(op,LaneOp::Parameter(p) if *p as usize>=available))
        {
            return false;
        }
        if matches!(plan.element, Type::Int(IntWidth::I64 | IntWidth::U64))
            && (matches!(
                plan.sink,
                VectorSink::Reduce {
                    op: Intrinsic::IntMul,
                    ..
                }
            ) || plan.lanes.iter().any(|op| {
                matches!(
                    op,
                    LaneOp::Binary {
                        op: Intrinsic::IntMul,
                        ..
                    }
                )
            }))
            && let Some(s) = Schedule::new(plan, streams, self.cc, true)
            && let Some(token) = self.begin_avx512()
        {
            self.avx_body(&s);
            if self.end_avx512(token) {
                return true;
            }
        }
        let Some(s) = Schedule::new(plan, streams, self.cc, false) else {
            return false;
        };
        let Some(token) = self.begin_avx2() else {
            return false;
        };
        self.avx_body(&s);
        self.end_avx2(token)
    }

    fn avx_body(&mut self, s: &Schedule) {
        let plan = s.plan;
        let streams = s.streams;
        self.annotate(format_args!(
            "  ; [{} {}x {:?} loop, stride {}]\n",
            if s.dq { "AVX512VL" } else { "AVX2" },
            s.unroll,
            plan.element,
            plan.stride
        ));
        let regs = self.cc.arg_regs();
        let words = if self.has_runtime { 1 } else { 2 };
        let primary = plan.length_stream as usize;
        let source = regs[primary * words];
        if self.has_runtime {
            self.emit_mov_rm(RAX, source, 8);
        } else {
            self.emit_mov_rr(RAX, regs[primary * words + 1]);
        }
        let mut misses = [None; 2];
        if streams == 2 {
            let other = (1 - primary) * words;
            let len = if self.has_runtime {
                self.emit_mov_rm(R10, regs[other], 8);
                R10
            } else {
                regs[other + 1]
            };
            self.emit_cmp_rr(len, RAX);
            misses[0] =
                Some(self.emit_jcc_rel32_placeholder(if plan.equal_lengths { 0x85 } else { 0x82 }));
        }
        let order = match plan.sink {
            VectorSink::Store { stream, backward } if streams == 2 => {
                Some(usize::from(stream) ^ usize::from(backward))
            }
            _ => None,
        };
        if !self.has_runtime
            && let Some(later) = order
        {
            let (a, b) = (regs[2 * later], regs[2 * (1 - later)]);
            self.emit_cmp_rr(a, b);
            let ordered = self.emit_jcc_rel32_placeholder(0x86);
            self.emit_mov_rr(RAX, a);
            self.emit_sub_rr(RAX, b);
            if s.log != 0 {
                self.code.extend_from_slice(&[0x48, 0xc1, 0xe8, s.log]);
            }
            self.emit_cmp_rr(RAX, regs[primary * 2 + 1]);
            misses[1] = Some(self.emit_jcc_rel32_placeholder(0x82));
            self.emit_mov_rr(RAX, regs[primary * 2 + 1]);
            self.patch_rel32(ordered, self.code.len());
        }
        if !self.has_runtime {
            self.avx_parameters(s);
        }
        self.emit_affine_slice_ptr(R10, regs[0]);
        if streams == 2 {
            self.emit_affine_slice_ptr(R11, regs[words]);
            if self.has_runtime
                && let Some(later) = order
            {
                misses[1] = Some(self.affine_overlap_guard(
                    [R10, R11][later],
                    [R11, R10][later],
                    regs[later],
                    s.log,
                ));
            }
        }
        if self.has_runtime {
            self.avx_parameters(s);
        }
        self.avx_loop(s, RCX);
        self.emit_ret();
        for miss in misses.into_iter().flatten() {
            self.patch_rel32(miss, self.code.len());
        }
    }

    pub(super) fn avx_affine(
        &mut self,
        dst: Option<usize>,
        backward: bool,
        init: u64,
        scale: u64,
        bias: u64,
    ) -> bool {
        if !self.cpu.can_avx2() {
            return false;
        }
        let stream = dst.map_or(0, |d| 1 - d as u8);
        let mut lanes = vec![LaneOp::Load { stream, field: 0 }];
        let mut push = |op| {
            lanes.push(op);
            (lanes.len() - 1) as u8
        };
        let mut value = match scale.count_ones() {
            0 => push(LaneOp::Splat(0)),
            1 if scale == 1 => 0,
            1 => push(LaneOp::Shift {
                left: true,
                value: 0,
                bits: scale.trailing_zeros() as u8,
            }),
            2 => {
                let lo = scale.trailing_zeros() as u8;
                let a = if lo == 0 {
                    0
                } else {
                    push(LaneOp::Shift {
                        left: true,
                        value: 0,
                        bits: lo,
                    })
                };
                let b = push(LaneOp::Shift {
                    left: true,
                    value: 0,
                    bits: (63 - scale.leading_zeros()) as u8,
                });
                push(LaneOp::Binary {
                    op: Intrinsic::IntAdd,
                    lhs: a,
                    rhs: b,
                })
            }
            _ => {
                let k = push(LaneOp::Splat(scale));
                push(LaneOp::Binary {
                    op: Intrinsic::IntMul,
                    lhs: 0,
                    rhs: k,
                })
            }
        };
        if bias != 0 {
            let k = push(LaneOp::Splat(bias));
            value = push(LaneOp::Binary {
                op: Intrinsic::IntAdd,
                lhs: value,
                rhs: k,
            });
        }
        let sink = if let Some(d) = dst {
            VectorSink::Store {
                stream: d as u8,
                backward,
            }
        } else {
            let zero = push(LaneOp::Splat(0));
            let mask = push(LaneOp::Binary {
                op: Intrinsic::Gt,
                lhs: value,
                rhs: zero,
            });
            push(LaneOp::Binary {
                op: Intrinsic::BitAnd,
                lhs: value,
                rhs: mask,
            });
            VectorSink::Reduce {
                op: Intrinsic::IntAdd,
                init,
            }
        };
        self.avx_plan(
            &VectorPlan {
                element: Type::Int(IntWidth::U64),
                seed: None,
                length_stream: stream,
                equal_lengths: false,
                stride: 1,
                lanes,
                sink,
            },
            if dst.is_some() { 2 } else { 1 },
        )
    }

    pub(super) fn avx_sum(&mut self, init: u64, scale: u64, bias: u64, bytes: bool) -> bool {
        if self.avx512_sum(init, scale, bias, bytes) {
            return true;
        }
        let Some(token) = self.begin_avx2() else {
            return false;
        };
        self.annotate(format_args!(
            "  ; [AVX2 4x-unrolled {} sum]\n",
            if bytes { "vpsadbw" } else { "vpaddq" }
        ));
        if bias != 0 {
            self.emit_mov_rr(R11, R9);
        }
        for i in 0..if bytes { 5 } else { 4 } {
            self.vex_rr(0xef, i, i, i);
        }
        let packet = if bytes { 32 } else { 4 };
        for count in [4, 1] {
            let n = packet * count;
            if n == 128 {
                self.emit_sub_ri32(R9, n);
            } else {
                self.emit_sub_ri8(R9, n as i8);
            }
            let short = self.emit_jcc_rel32_placeholder(0x82);
            if count == 4 {
                self.align_code_32();
            }
            let top = self.code.len();
            for i in 0..count as u8 {
                if bytes {
                    self.vex_mem(0xf6, 5, 4, R8, 32 * i32::from(i));
                    self.vex_rr(0xd4, i, i, 5);
                } else {
                    self.vex_mem(0xd4, i, i, R8, 32 * i32::from(i));
                }
            }
            if count == 4 {
                self.emit_sub_ri8(R8, -128);
            } else {
                self.emit_add_ri8(R8, 32);
            }
            if n == 128 {
                self.emit_sub_ri32(R9, n);
            } else {
                self.emit_sub_ri8(R9, n as i8);
            }
            let repeat = self.emit_jcc_rel32_placeholder(0x83);
            self.patch_rel32(repeat, top);
            self.patch_rel32(short, self.code.len());
            if n == 128 {
                self.emit_sub_ri8(R9, -128);
            } else {
                self.emit_add_ri8(R9, n as i8);
            }
        }
        if bytes {
            self.emit_cmp_ri8(R9, 16);
            let small = self.emit_jcc_rel32_placeholder(0x82);
            self.vex128_mem(0xf6, 5, 4, R8, 0);
            self.vex_rr(0xd4, 0, 0, 5);
            self.emit_add_ri8(R8, 16);
            self.emit_sub_ri8(R9, 16);
            self.patch_rel32(small, self.code.len());
        }
        self.vex_rr(0xd4, 0, 0, 1);
        self.vex_rr(0xd4, 2, 2, 3);
        self.vex_rr(0xd4, 0, 0, 2);
        self.avx_horizontal(0xd4, 0, 1, RAX);
        self.vzeroupper();
        self.emit_sum_tail(init, scale, bias, bytes);
        self.end_avx2(token)
    }

    fn avx_fold_lanes(&mut self, s: &Schedule, op: Intrinsic) {
        let a = s.acc;
        let t = if op == Intrinsic::IntMul {
            a - 1
        } else {
            s.temp
        };
        self.vex_rr(0x239, a, 0, t);
        self.code.push(1);
        self.avx_binary(s, op, a, a, t, false);
        for i in (s.log..=3).rev() {
            self.vex128_rr(0x73, 3, t, a);
            self.code.push(1 << i);
            self.avx_binary(s, op, a, a, t, false);
        }
    }

    fn apply_seed(&mut self, op: Intrinsic, seed: u8) {
        match op {
            Intrinsic::IntAdd => self.emit_add_rr(RAX, seed),
            Intrinsic::IntMul => self.emit_imul_rr(RAX, seed),
            Intrinsic::BitXor => self.emit_xor_rr(RAX, seed),
            Intrinsic::BitAnd => self.emit_and_rr(RAX, seed),
            Intrinsic::BitOr => self.emit_or_rr(RAX, seed),
            _ => unreachable!(),
        }
    }

    fn avx_loop(&mut self, s: &Schedule, scratch: u8) {
        self.avx_constants(s, scratch);
        let backward = matches!(s.plan.sink, VectorSink::Store { backward: true, .. });
        if backward {
            for &base in &[R10, R11][..s.streams as usize] {
                self.emit_rex(true, base, RAX, base);
                self.code.push(0x8d);
                self.emit_sib(base, base, RAX, s.log);
            }
        }
        if let VectorSink::Reduce { op, .. } = s.plan.sink {
            if op == Intrinsic::IntMul {
                self.emit_mov_ri64(scratch, 1);
                self.avx_splat(s.log, s.acc, scratch);
                for a in s.acc + 1..s.acc + s.unroll {
                    self.vex_rr(0x6f, a, 0, s.acc);
                }
            } else {
                for a in s.acc..s.acc + s.unroll {
                    self.vex_rr(if op == Intrinsic::BitAnd { 0x76 } else { 0xef }, a, a, a);
                }
            }
        }
        if let VectorSink::Store { stream, .. } = s.plan.sink
            && s.log >= 2
        {
            self.avx_align_store(s, stream, backward);
        }
        if s.unroll > 1 {
            self.avx_repeat(s, s.unroll, false, backward);
        }
        self.avx_repeat(s, 1, false, backward);
        if let VectorSink::Reduce { op, .. } = s.plan.sink {
            let mut n = s.unroll;
            while n > 1 {
                n /= 2;
                for a in s.acc..s.acc + n {
                    self.avx_binary(s, op, a, a, a + n, false);
                }
            }
            self.avx_fold_lanes(s, op);
        }
        self.avx_repeat(s, 1, true, backward);
        if let VectorSink::Reduce { op, init } = s.plan.sink {
            self.vex128_rr(0x107e, s.acc, 0, RAX);
            if s.plan.seed.is_some() {
                self.vex128_rr(0x107e, s.seed, 0, R10);
                self.apply_seed(op, R10);
            } else if init
                != match op {
                    Intrinsic::BitAnd => u64::MAX,
                    Intrinsic::IntMul => 1,
                    _ => 0,
                }
            {
                self.emit_mov_ri64(R10, init as i64);
                self.apply_seed(op, R10);
            }
            if let Type::Int(width) = s.plan.element {
                self.normalize_int(RAX, width);
            }
        } else {
            self.emit_xor_rr(RAX, RAX);
        }
        self.vzeroupper();
    }

    pub(super) fn avx_region(
        &mut self,
        func: &SsaFunction,
        idiom: &LoopVectorIdiom,
        locations: &HashMap<ValueId, Location>,
        slots: &HashMap<ValueId, i32>,
    ) -> Option<usize> {
        let LoopVectorIdiom::LoopRegion {
            base,
            length,
            accumulator,
            plan,
            ..
        } = idiom
        else {
            return None;
        };
        let VectorSink::Reduce { op, .. } = plan.sink else {
            return None;
        };
        let Type::Int(width) = plan.element else {
            return None;
        };
        let s = Schedule::new(plan, 1, self.cc, false)?;
        let token = self.begin_avx2()?;
        self.annotate(format_args!("  ; [AVX2 loop region {:?}]\n", width));
        for (i, &op) in plan.lanes.iter().enumerate() {
            if let LaneOp::Parameter(p) = op
                && s.regs[i] != u8::MAX
            {
                self.load_val(func.params[p as usize].0, R11, locations, slots);
                self.avx_splat(s.log, s.regs[i], R11);
            }
        }
        self.load_val(*base, R10, locations, slots);
        self.load_val(*length, RAX, locations, slots);
        self.avx_loop(&s, R11);
        self.load_val(*accumulator, R11, locations, slots);
        self.apply_seed(op, R11);
        self.normalize_int(RAX, width);
        self.store_val(*accumulator, RAX, locations, slots);
        Some(token)
    }
}
