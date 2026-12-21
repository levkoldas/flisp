use super::{
    ARRAY_GET, ARRAY_GET_U, ARRAY_SET, BlockId, EMPTY, END, F32, F64, FloatWidth, FunctionEmitter,
    GET, I32, I64, IntWidth, Intrinsic, LoopVectorIdiom, Result, SET, SIMD, SsaFunction, Type, USIZE,
    V128, VIEW_LENGTH, VIEW_OWNER, VIEW_START, ValueId, WasmType, index, int_const, slice_element_type,
    uleb,
};
use flisp_ir::{InstOp, LaneOp, Terminator, VectorPlan, VectorSink};
use std::borrow::Cow;

#[derive(Clone, Copy, PartialEq)]
struct Shape {
    scalar: u8,
    bits: u8,
    splat: u8,
    extract: u8,
}

impl Shape {
    fn of(ty: &Type) -> Option<Self> {
        let (scalar, bits, splat, extract) = match ty {
            Type::Int(IntWidth::I8 | IntWidth::U8) => (I32, 8, 0x0f, 0x16),
            Type::Int(IntWidth::I16 | IntWidth::U16) => (I32, 16, 0x10, 0x19),
            Type::Int(IntWidth::I32 | IntWidth::U32) => (I32, 32, 0x11, 0x1b),
            Type::Int(IntWidth::I64 | IntWidth::U64) => (I64, 64, 0x12, 0x1d),
            Type::Float(FloatWidth::F32) => (F32, 32, 0x13, 0x1f),
            Type::Float(FloatWidth::F64) => (F64, 64, 0x14, 0x21),
            _ => return None,
        };
        Some(Self { scalar, bits, splat, extract })
    }

    fn integer(self) -> bool {
        matches!(self.scalar, I32 | I64)
    }

    fn int_opcode(self, byte_op: u8) -> u8 {
        byte_op + 0x20 * (self.bits.trailing_zeros() as u8 - 3)
    }

    fn binary(self, e: &mut FunctionEmitter<'_, '_>, op: Intrinsic, a: usize, b: usize) {
        use Intrinsic::*;
        index(e.out, GET, a);
        index(e.out, GET, b);
        let code = match op {
            IntAdd => self.int_opcode(0x6e),
            IntSub => self.int_opcode(0x71),
            IntMul if self.bits == 8 => {
                simd(e.out, 0x9e);
                index(e.out, GET, a);
                index(e.out, GET, b);
                simd(e.out, 0x9f);
                simd(e.out, 0x0d);
                e.out.extend((0..32).step_by(2));
                return;
            }
            IntMul => self.int_opcode(0x75),
            BitAnd => 0x4e,
            BitOr => 0x50,
            BitXor => 0x51,
            Eq | Gt => {
                let eq = match self.bits { 8 => 0x23, 16 => 0x2d, 32 => 0x37, _ => 0xd6 };
                eq + if op == Eq { 0 } else if self.bits == 64 { 3 } else { 4 }
            }
            FAdd | FSub | FMul | FDiv => {
                let base = if self.scalar == F32 { 0xe4 } else { 0xf0 };
                base + match op { FAdd => 0, FSub => 1, FMul => 2, _ => 3 }
            }
            _ => unreachable!(),
        };
        simd(e.out, code);
    }
}

fn simd(out: &mut Vec<u8>, opcode: u8) {
    index(out, SIMD, usize::from(opcode));
}

pub(super) struct Packet<'a> {
    pub(super) header: BlockId,
    plan: Cow<'a, VectorPlan>,
    iv: ValueId,
    accumulator: Option<(ValueId, IntWidth)>,
    shape: Shape,
    streams: usize,
    live: u64,
    packed: bool,
    backward: bool,
    base: usize,
}

impl<'a> Packet<'a> {
    pub(super) const LOCAL_GROUPS: usize = 3;

    pub(super) fn new(func: &'a SsaFunction) -> Option<Self> {
        use Intrinsic::*;
        if func.is_closure_fn || !func.optional_payload_params.is_empty() {
            return None;
        }
        let (header, plan) = match func.vector_idioms.as_slice() {
            [LoopVectorIdiom::VectorLoop { header, plan } | LoopVectorIdiom::LoopRegion { header, plan, .. }] => {
                (*header, Cow::Borrowed(plan.as_ref()))
            }
            [LoopVectorIdiom::U64AffineTransform { header, dst, src, backward, scale, bias }] => {
                let stream = |v| u8::try_from(func.params.iter().position(|p| p.0 == v)?).ok();
                let src = stream(*src)?;
                let dst = stream(*dst)?;
                let element = slice_element_type(&func.params[usize::from(src)].1)?.clone();
                let mut lanes = Vec::with_capacity(5);
                lanes.push(LaneOp::Load { stream: src, field: 0 });
                for (op, value, identity) in [(IntMul, *scale, 1), (IntAdd, *bias, 0)] {
                    if value != identity {
                        let rhs = lanes.len() as u8;
                        lanes.push(LaneOp::Splat(value));
                        lanes.push(LaneOp::Binary { op, lhs: rhs - 1, rhs });
                    }
                }
                (*header, Cow::Owned(VectorPlan {
                    element, seed: None, length_stream: src, equal_lengths: false, stride: 1, lanes,
                    sink: VectorSink::Store { stream: dst, backward: *backward },
                }))
            }
            _ => return None,
        };
        let shape = Shape::of(&plan.element)?;
        let streams = func.params.iter().take_while(|(_, ty)| slice_element_type(ty) == Some(&plan.element)).count();
        if !(1..=2).contains(&streams) || usize::from(plan.length_stream) >= streams
            || !func.params[streams..].iter().all(|(_, ty)| matches!(ty, Type::Int(_) | Type::Float(_)))
            || !(plan.stride == 1 || (matches!(plan.stride, 2 | 4) && shape.scalar == I64))
            || !(1..=64).contains(&plan.lanes.len())
        {
            return None;
        }
        let block = func.blocks.get(header.0 as usize)?;
        let backward = match plan.sink {
            VectorSink::Store { backward, .. } => backward,
            VectorSink::Reduce { .. } => {
                let Terminator::Branch { cond, .. } = block.term else { return None };
                match block.insts.iter().find(|inst| inst.result == cond)?.op {
                    InstOp::Intrinsic { op: Lt, .. } => false,
                    InstOp::Intrinsic { op: Gt, .. } if plan.stride == 1 => true,
                    _ => return None,
                }
            }
        };
        let params = &block.params;
        let iv = params.iter().find(|(_, ty)| *ty == USIZE)?.0;
        let mut work = 0;
        let mut transfers = 0;
        let accumulator = match plan.sink {
            VectorSink::Reduce { op, .. } if params.len() == 2 && shape.integer()
                && matches!(op, IntAdd | IntMul | BitAnd | BitOr | BitXor) => {
                let (acc, ty) = params.iter().find(|(id, _)| *id != iv)?;
                let Type::Int(width) = *ty else { return None };
                if Shape::of(ty) != Some(shape) { return None; }
                work += 1;
                Some((*acc, width))
            }
            VectorSink::Store { stream, .. } if params.len() == 1 && plan.stride == 1
                && usize::from(stream) < streams && matches!(func.params[usize::from(stream)].1, Type::Slice(_)) => {
                transfers += 1;
                None
            }
            _ => return None,
        };
        let mut live = 1u64 << (plan.lanes.len() - 1);
        let mut packed = false;
        for (i, &lane) in plan.lanes.iter().enumerate().rev() {
            if live & (1 << i) == 0 { continue; }
            let mut input = |id: u8| {
                if usize::from(id) >= i { return None; }
                live |= 1 << id;
                Some(())
            };
            match lane {
                LaneOp::Load { stream, field } if usize::from(stream) < streams && field < plan.stride => transfers += 1,
                LaneOp::Parameter(p) if Shape::of(&func.params.get(usize::from(p))?.1) == Some(shape) => {}
                LaneOp::Splat(_) => {}
                LaneOp::Binary { op, lhs, rhs } => {
                    input(lhs)?;
                    input(rhs)?;
                    match op {
                        Eq | Gt if shape.integer() => packed = true,
                        IntMul if matches!(shape.bits, 8 | 64) && shape.integer() => transfers += 1,
                        IntAdd | IntSub | IntMul | BitAnd | BitOr | BitXor if shape.integer() => work += 1,
                        FAdd | FSub | FMul if !shape.integer() => work += 1,
                        FDiv | BitAnd | BitXor if !shape.integer() => packed = true,
                        _ => return None,
                    }
                }
                LaneOp::Shift { value, bits, .. } if shape.integer() && bits < shape.bits => {
                    input(value)?;
                    packed = true;
                }
                LaneOp::Select { mask, yes, no } if shape.integer() => {
                    input(mask)?;
                    input(yes)?;
                    input(no)?;
                    packed = true;
                }
                _ => return None,
            }
        }
        packed |= work > transfers;
        Some(Self { header, plan, iv, accumulator, shape, streams, live, packed, backward, base: 0 })
    }

    pub(super) fn declare(&mut self, e: &mut FunctionEmitter<'_, '_>) -> Result<()> {
        self.base = e.locals;
        uleb(e.out, self.streams);
        let owner = e.types.array_repr(&self.plan.element)?;
        e.value_type(owner, true);
        uleb(e.out, self.streams + 2);
        e.out.push(I32);
        let regs = self.live.count_ones() as usize + usize::from(self.packed && self.accumulator.is_some());
        uleb(e.out, regs);
        e.out.push(if self.packed { V128 } else { self.shape.scalar });
        e.locals += 2 * self.streams + 2 + regs;
        Ok(())
    }

    fn start(&self, stream: usize) -> usize { self.base + self.streams + stream }
    fn cursor(&self) -> usize { self.base + 2 * self.streams }
    fn reg(&self, id: u8) -> usize {
        self.cursor() + 2 + (self.live & ((1u64 << id) - 1)).count_ones() as usize
    }

    fn ops(&self) -> impl Iterator<Item = (usize, LaneOp)> + '_ {
        self.plan.lanes.iter().enumerate().filter(|(i, _)| self.live & (1 << i) != 0)
            .map(|(i, &lane)| (self.reg(i as u8), lane))
    }

    fn address(&self, out: &mut Vec<u8>, stream: u8, offset: u8) {
        let stream = usize::from(stream);
        index(out, GET, self.base + stream);
        index(out, GET, self.start(stream));
        index(out, GET, self.cursor());
        out.push(0x6a);
        if offset != 0 {
            int_const(out, I32, i64::from(offset));
            out.push(0x6a);
        }
    }

    fn constants(&self, out: &mut Vec<u8>) {
        for (dst, lane) in self.ops() {
            match lane {
                LaneOp::Parameter(p) => index(out, GET, usize::from(p)),
                LaneOp::Splat(bits) => match self.shape.scalar {
                    F32 => { out.push(0x43); out.extend((bits as u32).to_le_bytes()); }
                    F64 => { out.push(0x44); out.extend(bits.to_le_bytes()); }
                    kind => int_const(out, kind, bits as i64),
                },
                _ => continue,
            }
            if self.packed { simd(out, self.shape.splat); }
            index(out, SET, dst);
        }
    }

    fn body(&self, e: &mut FunctionEmitter<'_, '_>, heap: usize, offset: u8, lanes: u8) {
        let shape = self.shape;
        let load = if shape.bits < 32 { ARRAY_GET_U } else { ARRAY_GET };
        for (dst, lane) in self.ops() {
            match lane {
                LaneOp::Splat(_) | LaneOp::Parameter(_) => continue,
                LaneOp::Load { stream, field } => {
                    for i in 0..lanes {
                        self.address(e.out, stream, offset + field + i * self.plan.stride);
                        e.gc_index(load, heap);
                        if i != 0 {
                            e.out.extend([SIMD, shape.extract + 1, i]);
                        } else if self.packed {
                            simd(e.out, shape.splat);
                        }
                    }
                }
                LaneOp::Binary { op, lhs, rhs } => {
                    if self.packed {
                        shape.binary(e, op, self.reg(lhs), self.reg(rhs));
                    } else {
                        index(e.out, GET, self.reg(lhs));
                        index(e.out, GET, self.reg(rhs));
                        e.arithmetic(shape.scalar, op);
                    }
                }
                LaneOp::Shift { value, bits, left } => {
                    index(e.out, GET, self.reg(value));
                    int_const(e.out, I32, i64::from(bits));
                    simd(e.out, shape.int_opcode(if left { 0x6b } else { 0x6d }));
                }
                LaneOp::Select { mask, yes, no } => {
                    for id in [yes, no, mask] { index(e.out, GET, self.reg(id)); }
                    simd(e.out, 0x52);
                }
            }
            index(e.out, SET, dst);
        }
        let root = self.reg((self.plan.lanes.len() - 1) as u8);
        match self.plan.sink {
            VectorSink::Store { stream, .. } => {
                for i in 0..lanes {
                    self.address(e.out, stream, offset + i);
                    index(e.out, GET, root);
                    if self.packed { e.out.extend([SIMD, shape.extract, i]); }
                    e.gc_index(ARRAY_SET, heap);
                }
            }
            VectorSink::Reduce { op, .. } => {
                let acc = if self.packed { root + 1 } else { e.values[&self.accumulator.unwrap().0].local.unwrap() };
                if self.packed {
                    shape.binary(e, op, acc, root);
                } else {
                    index(e.out, GET, acc);
                    index(e.out, GET, root);
                    e.arithmetic(shape.scalar, op);
                }
                index(e.out, SET, acc);
            }
        }
    }

    pub(super) fn emit(&self, e: &mut FunctionEmitter<'_, '_>) -> Result<()> {
        let view = e.types.view_repr(&self.plan.element)?;
        let WasmType::Ref(heap) = e.types.array_repr(&self.plan.element)? else { unreachable!() };
        let cursor = self.cursor();
        let stop = cursor + 1;
        let backward = self.backward;
        let induction = e.value(self.iv)?.local.unwrap();
        let primary = usize::from(self.plan.length_stream);
        let lanes = if self.packed { 128 / self.shape.bits } else { 1 };
        let unroll = if self.packed { 1 } else if self.plan.stride > 1 { 2 } else { 4 };
        let step = i64::from(lanes * unroll * self.plan.stride);
        e.out.extend([0x02, EMPTY]);
        index(e.out, GET, induction);
        e.out.push(0xa7);
        index(e.out, SET, cursor);
        if self.streams == 2 {
            e.view_field(1 - primary, view, VIEW_LENGTH);
            e.view_field(primary, view, VIEW_LENGTH);
            e.out.extend([if self.plan.equal_lengths { 0x47 } else { 0x49 }, 0x0d, 0]);
        }
        if !backward { e.view_field(primary, view, VIEW_LENGTH); }
        index(e.out, GET, cursor);
        if !backward { e.out.push(0x6b); }
        index(e.out, 0x22, stop);
        int_const(e.out, I32, step);
        e.out.extend([0x49, 0x0d, 0]);
        for s in 0..self.streams {
            e.view_field(s, view, VIEW_OWNER);
            index(e.out, SET, self.base + s);
            e.view_field(s, view, VIEW_START);
            index(e.out, SET, self.start(s));
        }
        if self.packed && self.streams == 2 && let VectorSink::Store { stream, .. } = self.plan.sink {
            let later = usize::from(stream) ^ usize::from(backward);
            index(e.out, GET, self.base);
            index(e.out, GET, self.base + 1);
            e.out.push(0xd3);
            index(e.out, GET, self.start(later));
            index(e.out, GET, self.start(1 - later));
            e.out.push(0x6b);
            int_const(e.out, I32, 1);
            e.out.push(0x6b);
            int_const(e.out, I32, step - 1);
            e.out.extend([0x49, 0x71, 0x0d, 0]);
        }
        index(e.out, GET, stop);
        int_const(e.out, I32, if backward { step - 1 } else { -step });
        e.out.push(0x71);
        if !backward {
            index(e.out, GET, cursor);
            e.out.push(0x6a);
        }
        index(e.out, SET, stop);
        self.constants(e.out);
        let acc = self.reg((self.plan.lanes.len() - 1) as u8) + 1;
        if self.packed && let VectorSink::Reduce { op, .. } = self.plan.sink {
            let identity = match op { Intrinsic::BitAnd => -1, Intrinsic::IntMul => 1, _ => 0 };
            int_const(e.out, self.shape.scalar, identity);
            simd(e.out, self.shape.splat);
            index(e.out, SET, acc);
        }
        e.out.extend([0x03, EMPTY]);
        if backward {
            index(e.out, GET, cursor);
            int_const(e.out, I32, step);
            e.out.push(0x6b);
            index(e.out, SET, cursor);
        }
        for i in 0..unroll {
            let iteration = if backward { unroll - 1 - i } else { i };
            self.body(e, heap, iteration * self.plan.stride, lanes);
        }
        index(e.out, GET, cursor);
        if !backward {
            int_const(e.out, I32, step);
            e.out.push(0x6a);
            index(e.out, 0x22, cursor);
        }
        index(e.out, GET, stop);
        e.out.extend([0x47, 0x0d, 0, END]);
        index(e.out, GET, cursor);
        e.out.push(0xad);
        index(e.out, SET, induction);
        if let (Some((id, width)), VectorSink::Reduce { op, .. }) = (self.accumulator, self.plan.sink)
            && (self.packed || width.bits() < 32)
        {
            let dst = e.values[&id].local.unwrap();
            index(e.out, GET, dst);
            if self.packed {
                for i in 0..lanes {
                    index(e.out, GET, acc);
                    e.out.extend([SIMD, self.shape.extract, i]);
                    e.arithmetic(self.shape.scalar, op);
                }
            }
            e.normalize(width);
            index(e.out, SET, dst);
        }
        e.out.push(END);
        Ok(())
    }
}
