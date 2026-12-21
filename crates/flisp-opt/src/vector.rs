use super::*;
use flisp_ir::{
    BufferTransfer, ByteMap, ByteTransform, CopyOperand, CopyStream, LaneOp, NaturalLoop, TransferSource, VectorPlan,
    VectorSink, native_element_stride,
};

fn splat_bits(c: &SsaConst) -> Option<u64> {
    Some(match c {
        SsaConst::Unit => 0,
        SsaConst::Bool(v) => u64::from(*v),
        SsaConst::Char(v) => u64::from(*v),
        SsaConst::Float(x, FloatWidth::F32) => (*x as f32).to_bits() as u64,
        SsaConst::Float(x, FloatWidth::F64) => x.to_bits(),
        _ => const_as_i64(c)? as u64,
    })
}

fn lane_type(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Float(_)
            | Type::Int(
                IntWidth::I8
                    | IntWidth::U8
                    | IntWidth::I16
                    | IntWidth::U16
                    | IntWidth::I32
                    | IntWidth::U32
                    | IntWidth::I64
                    | IntWidth::U64
            )
    )
}

struct LoopInputs<'a> {
    element: &'a Type,
    func: &'a SsaFunction,
    defs: &'a HashMap<ValueId, &'a SsaInst>,
    constants: &'a HashMap<ValueId, i64>,
}

impl LoopInputs<'_> {
    fn stream(&self, id: ValueId) -> Option<u8> {
        self.func
            .params
            .iter()
            .position(|(v, ty)| {
                *v == id
                    && matches!(ty, Type::Slice(t) | Type::ReadSlice(t) if **t == *self.element)
            })
            .map(|i| i as u8)
    }

    fn compatible(&self, ty: &Type) -> bool {
        ty == self.element
            || matches!((ty, self.element), (Type::Int(a), Type::Int(b)) if lane_type(ty) && a.bits() == b.bits())
    }

    fn length(&self, id: ValueId) -> Option<u8> {
        let InstOp::SliceLen(slice) = self.defs.get(&id)?.op else {
            return None;
        };
        self.stream(slice)
    }

    fn data(&self, id: ValueId) -> Option<u8> {
        let InstOp::SliceDataPtr { slice, elem_stride } = self.defs.get(&id)?.op else {
            return None;
        };
        if elem_stride != native_element_stride(self.element) {
            return None;
        }
        self.stream(slice)
    }

    fn offset(&self, index: ValueId, iv: ValueId) -> Option<u8> {
        if index == iv {
            return Some(0);
        }
        let add = self.defs.get(&index)?;
        let InstOp::Intrinsic {
            op: Intrinsic::IntAdd,
            args,
        } = &add.op
        else {
            return None;
        };
        let &[x, y] = args.as_slice() else {
            return None;
        };
        let k = if x == iv {
            y
        } else if y == iv {
            x
        } else {
            return None;
        };
        u8::try_from(*self.constants.get(&k)?).ok()
    }

    fn length_guard(&self, pre: BlockId, primary: u8) -> Option<bool> {
        if pre == BlockId(0) {
            return Some(false);
        }
        let entry = self.func.block(BlockId(0));
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
            ..
        } = entry.term
        else {
            return None;
        };
        if (then_bb == pre) == (else_bb == pre) {
            return None;
        }
        let InstOp::Intrinsic { op, args } = &self.defs.get(&cond)?.op else {
            return None;
        };
        let &[x, y] = args.as_slice() else {
            return None;
        };
        let (a, b) = (self.length(x)?, self.length(y)?);
        if a == b {
            return None;
        }
        let positive = then_bb == pre;
        match op {
            Intrinsic::Eq if positive => Some(true),
            Intrinsic::Ne if !positive => Some(true),
            Intrinsic::Le if positive && primary == a => Some(false),
            Intrinsic::Ge if positive && primary == b => Some(false),
            Intrinsic::Gt if !positive && primary == a => Some(false),
            Intrinsic::Lt if !positive && primary == b => Some(false),
            _ => None,
        }
    }
}

struct Graph<'a> {
    inputs: LoopInputs<'a>,
    index: ValueId,
    stride: u8,
    values: HashMap<ValueId, u8>,
    lanes: Vec<LaneOp>,
}

impl Graph<'_> {
    fn push(&mut self, op: LaneOp) -> Option<u8> {
        if let Some(i) = self.lanes.iter().position(|p| *p == op) {
            return Some(i as u8);
        }
        if self.lanes.len() >= 32 {
            return None;
        }
        self.lanes.push(op);
        Some((self.lanes.len() - 1) as u8)
    }

    fn lane(&mut self, v: ValueId) -> Option<u8> {
        if let Some(&i) = self.values.get(&v) {
            return Some(i);
        }
        if let Some(p) = self
            .inputs
            .func
            .params
            .iter()
            .position(|(id, t)| *id == v && self.inputs.compatible(t))
        {
            return self.push(LaneOp::Parameter(u8::try_from(p).ok()?));
        }
        let inst = self.inputs.defs.get(&v)?;
        if !self.inputs.compatible(&inst.ty) {
            return None;
        }
        let InstOp::Const(ref c) = inst.op else {
            return None;
        };
        self.push(LaneOp::Splat(splat_bits(c)?))
    }

    fn load(&mut self, stream: u8, index: ValueId) -> Option<u8> {
        let field = self.inputs.offset(index, self.index)?;
        if field >= self.stride {
            return None;
        }
        self.push(LaneOp::Load { stream, field })
    }

    fn binary(&mut self, op: Intrinsic, lhs: u8, rhs: u8) -> Option<u8> {
        self.push(LaneOp::Binary { op, lhs, rhs })
    }

    fn operation(&mut self, inst: &SsaInst, op: Intrinsic, args: &[ValueId]) -> Option<u8> {
        use Intrinsic::*;
        let &a = args.first()?;
        let mut lhs = self.lane(a)?;
        let numeric = self.inputs.compatible(&inst.ty);
        let scalar = self.inputs.defs.get(&a).map(|def| &def.ty).or_else(|| {
            self.inputs
                .func
                .params
                .iter()
                .find(|(id, _)| *id == a)
                .map(|(_, t)| t)
        })?;
        if args.len() == 1 && numeric {
            return match op {
                IntCast if self.inputs.compatible(scalar) => Some(lhs),
                BitNot | IntNeg | FNeg | FAbs => {
                    let sign = 1u64 << (native_element_stride(self.inputs.element) * 8 - 1);
                    let (bits, kind) = match op {
                        BitNot => (u64::MAX, BitXor),
                        IntNeg => (0, IntSub),
                        FNeg => (sign, BitXor),
                        _ => (sign - 1, BitAnd),
                    };
                    let k = self.push(LaneOp::Splat(bits))?;
                    self.binary(kind, k, lhs)
                }
                _ => None,
            };
        }
        let &[_, b] = args else {
            return None;
        };
        if matches!(op, Shl | Shr) && numeric {
            let Type::Int(width) = inst.ty else {
                return None;
            };
            let bits = u8::try_from(*self.inputs.constants.get(&b)?).ok()?;
            if u32::from(bits) >= width.bits() {
                return None;
            }
            let shifted = self.push(LaneOp::Shift {
                left: op == Shl,
                value: lhs,
                bits,
            })?;
            if op == Shr && width.is_signed() && bits != 0 {
                let k = self.push(LaneOp::Splat(1u64 << (width.bits() - u32::from(bits) - 1)))?;
                let biased = self.binary(BitXor, shifted, k)?;
                return self.binary(IntSub, biased, k);
            }
            return Some(shifted);
        }
        let mut rhs = self.lane(b)?;
        match op {
            IntAdd | IntSub | IntMul | BitAnd | BitOr | BitXor | FAdd | FSub | FMul | FDiv
                if numeric =>
            {
                self.binary(op, lhs, rhs)
            }
            Eq | Ne | Lt | Le | Gt | Ge => {
                let Type::Int(w) = *scalar else {
                    return None;
                };
                let equal = matches!(op, Eq | Ne);
                if !equal && !w.is_signed() {
                    let sign = self.push(LaneOp::Splat(1u64 << (w.bits() - 1)))?;
                    lhs = self.binary(BitXor, lhs, sign)?;
                    rhs = self.binary(BitXor, rhs, sign)?;
                }
                if matches!(op, Lt | Ge) {
                    std::mem::swap(&mut lhs, &mut rhs);
                }
                let mask = self.binary(if equal { Eq } else { Gt }, lhs, rhs)?;
                if matches!(op, Le | Ge | Ne) {
                    let ones = self.push(LaneOp::Splat(u64::MAX))?;
                    self.binary(BitXor, mask, ones)
                } else {
                    Some(mask)
                }
            }
            _ => None,
        }
    }
}

fn escapes(func: &SsaFunction, lp: &NaturalLoop, local: impl Fn(ValueId) -> bool) -> bool {
    for block in func.blocks.iter().filter(|b| !lp.body.contains(&b.id)) {
        let mut leaks = false;
        let mut check = |v| leaks |= local(v);
        for inst in &block.insts {
            visit_inst_operands(&inst.op, &mut check);
        }
        visit_term_operands(&block.term, check);
        if leaks {
            return true;
        }
    }
    false
}

struct MemoryLoop<'a> {
    func: &'a SsaFunction,
    lp: &'a NaturalLoop,
    defs: &'a HashMap<ValueId, &'a SsaInst>,
    constants: &'a HashMap<ValueId, i64>,
}

impl MemoryLoop<'_> {
    fn ty(&self, v: ValueId) -> Option<&Type> {
        self.defs.get(&v).map(|i| &i.ty)
            .or_else(|| self.func.params.iter().find(|p| p.0 == v).map(|p| &p.1))
            .or_else(|| self.func.blocks.iter().flat_map(|b| &b.params).find(|p| p.0 == v).map(|p| &p.1))
    }

    fn binary(&self, v: ValueId) -> Option<(Intrinsic, ValueId, ValueId)> {
        let InstOp::Intrinsic { op, args } = &self.defs.get(&v)?.op else {
            return None;
        };
        let &[a, b] = args.as_slice() else { return None };
        Some((*op, a, b))
    }

    fn invariant(&self, v: ValueId, width: IntWidth, local: impl Fn(ValueId) -> bool) -> Option<CopyOperand> {
        if self.ty(v)? != &Type::Int(width) { return None; }
        if let Some(&k) = self.constants.get(&v) {
            Some(CopyOperand::Immediate(k as u64))
        } else {
            (!local(v)).then_some(CopyOperand::Value(v))
        }
    }

    fn transfer(&self, index: ValueId, limit: ValueId, next: ValueId, backward: bool) -> Option<BufferTransfer> {
        let latch = self.func.block(self.lp.latches[0]);
        let local = |v| v == index || v == self.func.block(self.lp.header).insts[0].result
            || latch.insts.iter().any(|i| i.result == v);
        let operand = |v| self.invariant(v, IntWidth::USize, local);
        let limit = operand(limit)?;
        let (op, a, b) = self.binary(next)?;
        let step = if backward { Intrinsic::IntSub } else { Intrinsic::IntAdd };
        if op != step || !((a == index && self.constants.get(&b) == Some(&1))
            || (!backward && b == index && self.constants.get(&a) == Some(&1)))
        {
            return None;
        }
        let first = if backward { next } else { index };
        let offset = |i| {
            if i == first {
                return Some(CopyOperand::Immediate(0));
            }
            if backward && i == index {
                return Some(CopyOperand::Immediate(1));
            }
            let (Intrinsic::IntAdd, left, right) = self.binary(i)? else { return None };
            if left == first { operand(right) } else if right == first { operand(left) } else { None }
        };
        let stream = |base, i, stride: Option<u32>, ty: &Type, read| {
            let offset = offset(i)?;
            let owner = if let Some(stride) = stride {
                let InstOp::SliceDataPtr { slice, elem_stride } = self.defs.get(&base)?.op else {
                    return None;
                };
                if stride != elem_stride || stride != native_element_stride(ty) {
                    return None;
                }
                slice
            } else {
                base
            };
            match self.ty(owner)? {
                Type::Buffer(t) if **t == *ty => {}
                Type::String if read && *ty == Type::Int(IntWidth::U8) => {}
                _ => return None,
            }
            if local(owner) {
                return None;
            }
            let data_pointer = stride.is_some() && !local(base);
            Some(CopyStream { base: if data_pointer { base } else { owner }, offset, data_pointer })
        };
        let mut source = None;
        let mut destination = None;
        for inst in &latch.insts {
            match &inst.op {
                InstOp::CheckedLoad { slice, index, elem_ty } if source.is_none() => {
                    source = Some((stream(*slice, *index, None, elem_ty, true)?, inst.result, elem_ty));
                }
                InstOp::UncheckedLoad { base_ptr, index, elem_stride, elem_ty } if source.is_none() => {
                    source = Some((stream(*base_ptr, *index, Some(*elem_stride), elem_ty, true)?, inst.result, elem_ty));
                }
                InstOp::Intrinsic { op: Intrinsic::StrByteAt, args } if source.is_none() => {
                    let &[s, i] = args.as_slice() else { return None };
                    source = Some((stream(s, i, None, &inst.ty, true)?, inst.result, &inst.ty));
                }
                InstOp::CheckedStore { slice, index, value, elem_ty } if destination.is_none() => {
                    destination = Some((stream(*slice, *index, None, elem_ty, false)?, *value, elem_ty));
                }
                InstOp::UncheckedStore { base_ptr, index, value, elem_stride, elem_ty } if destination.is_none() => {
                    destination = Some((stream(*base_ptr, *index, Some(*elem_stride), elem_ty, false)?, *value, elem_ty));
                }
                InstOp::Const(c) if inst.effect.is_pure() && splat_bits(c).is_some() => {}
                InstOp::SliceDataPtr { .. } | InstOp::Intrinsic { op: Intrinsic::IntAdd | Intrinsic::IntSub, .. }
                    if inst.effect.is_pure() => {}
                _ => return None,
            }
        }
        let (destination, stored, ty) = destination?;
        let packed = matches!(ty, Type::Int(_) | Type::Float(_) | Type::Char | Type::Bool);
        let source = if let Some((stream, loaded, input)) = source {
            if loaded != stored || input != ty || !packed { return None; }
            let check_overlap = match (stream.offset, destination.offset) {
                (CopyOperand::Immediate(src), CopyOperand::Immediate(dst)) => {
                    if backward { src > dst } else { dst > src }
                }
                (src, dst) => src != dst,
            } && self.ty(stream.base)? != &Type::String;
            TransferSource::Copy { stream, backward, check_overlap }
        } else {
            let seed = match self.defs.get(&stored).map(|inst| &inst.op) {
                Some(InstOp::Const(SsaConst::Unit)) => CopyOperand::Immediate(0),
                Some(InstOp::Const(c)) if packed => CopyOperand::Immediate(splat_bits(c)?),
                _ if packed && !local(stored) && self.ty(stored)? == ty => CopyOperand::Value(stored),
                _ => return None,
            };
            TransferSource::Fill(seed)
        };
        if escapes(self.func, self.lp, local) { return None; }
        let index = CopyOperand::Value(index);
        let (low, high) = if backward { (limit, index) } else { (index, limit) };
        Some(BufferTransfer { source, destination, low, high, stride: native_element_stride(ty) })
    }
}

pub(super) fn memory_region(
    func: &SsaFunction,
    lp: &NaturalLoop,
    preds: &[Vec<BlockId>],
    defs: &HashMap<ValueId, &SsaInst>,
    constants: &HashMap<ValueId, i64>,
) -> Option<LoopVectorIdiom> {
    let &[body] = lp.latches.as_slice() else {
        return None;
    };
    if lp.body.len() != 2 || preds[body.0 as usize].as_slice() != [lp.header] {
        return None;
    }
    let header = func.block(lp.header);
    let latch = func.block(body);
    let Terminator::Branch {
        cond,
        then_bb,
        then_args,
        else_bb,
        else_args,
    } = &header.term
    else {
        return None;
    };
    if *then_bb != body
        || !then_args.is_empty()
        || !else_args.is_empty()
        || lp.body.contains(else_bb)
        || !latch.params.is_empty()
        || !(1..=2).contains(&header.params.len())
        || header.insts.len() != 1
        || header.insts[0].result != *cond
        || !header.insts[0].effect.is_pure()
    {
        return None;
    }
    let preheader = loop_bounds::preheader(func, lp, preds)?;
    let Terminator::Jump { args: initial, .. } = &func.block(preheader).term else {
        return None;
    };
    let Terminator::Jump { target, args: back } = &latch.term else {
        return None;
    };
    if *target != header.id {
        return None;
    }
    let region = MemoryLoop { func, lp, defs, constants };
    let (cmp, index, end) = region.binary(*cond)?;
    if matches!(cmp, Intrinsic::Lt | Intrinsic::Gt)
        && matches!(header.params.as_slice(), [(iv, Type::Int(IntWidth::USize))] if *iv == index)
        && let [next] = back.as_slice()
        && let Some(plan) = region.transfer(index, end, *next, cmp == Intrinsic::Gt)
    {
        return Some(LoopVectorIdiom::BufferTransfer { preheader, header: lp.header, exit: *else_bb, plan });
    }
    if cmp != Intrinsic::Lt {
        return None;
    }
    let mut source = None;
    let mut destination = None;
    for inst in &latch.insts {
        match inst.op {
            InstOp::UncheckedLoad {
                base_ptr,
                index: i,
                elem_stride: 1,
                elem_ty: Type::Int(IntWidth::U8),
            } if source.is_none() && i == index && inst.effect == EffectSet::READ => {
                source = Some((base_ptr, inst.result));
            }
            InstOp::UncheckedStore {
                base_ptr,
                index,
                value,
                elem_stride: 1,
                elem_ty: Type::Int(IntWidth::U8),
            } if destination.is_none() && inst.effect == EffectSet::WRITE => {
                destination = Some((base_ptr, index, value));
            }
            InstOp::SliceDataPtr { .. }
            | InstOp::Const(SsaConst::UInt(..))
            | InstOp::Select { .. }
            | InstOp::Intrinsic {
                op: Intrinsic::IntAdd | Intrinsic::IntSub | Intrinsic::Lt | Intrinsic::Eq | Intrinsic::Ne,
                ..
            } if inst.effect.is_pure() => {}
            _ => return None,
        }
    }
    let (src, byte) = source?;
    let (dst, out, value) = destination?;
    let iv = |v| header.params.iter().position(|&(p, _)| p == v);
    if (index == out) != (header.params.len() == 1)
        || iv(index).is_none()
        || constants.get(&initial[iv(out)?]) != Some(&0)
        || constants.contains_key(&end)
    {
        return None;
    }
    for (&(v, ref ty), &next) in header.params.iter().zip(back) {
        if *ty != Type::Int(IntWidth::USize) {
            return None;
        }
        let (Intrinsic::IntAdd, a, b) = region.binary(next)? else {
            return None;
        };
        if !((a == v && constants.get(&b) == Some(&1)) || (b == v && constants.get(&a) == Some(&1)))
        {
            return None;
        }
    }
    let owner = |ptr| {
        let inst = latch.insts.iter().find(|i| i.result == ptr)?;
        let InstOp::SliceDataPtr {
            slice,
            elem_stride: 1,
        } = inst.op
        else {
            return None;
        };
        Some(slice)
    };
    let source = owner(src)?;
    let destination = owner(dst)?;
    if region.ty(source)? != &Type::String
        || !matches!(region.ty(destination)?, Type::Buffer(t) if **t == Type::Int(IntWidth::U8))
    {
        return None;
    }
    let local = |v| iv(v).is_some() || v == *cond || latch.insts.iter().any(|i| i.result == v);
    let transform = if value == byte {
        ByteTransform::Copy
    } else {
        let InstOp::Select { cond, then_val, else_val } = defs.get(&value)?.op else { return None };
        match region.binary(cond)? {
            (cmp @ (Intrinsic::Eq | Intrinsic::Ne), a, b) => {
                let (yes, no) = if cmp == Intrinsic::Eq { (then_val, else_val) } else { (else_val, then_val) };
                if no != byte { return None; }
                let target = if a == byte { b } else if b == byte { a } else { return None };
                let operand = |v| region.invariant(v, IntWidth::U8, local);
                ByteTransform::Replace { target: operand(target)?, replacement: operand(yes)? }
            }
            (Intrinsic::Lt, offset, limit) => {
                let (Intrinsic::IntSub, input, origin) = region.binary(offset)? else {
                    return None;
                };
                let (op, a, b) = region.binary(then_val)?;
                if input != byte || else_val != byte || a != byte || region.ty(offset)? != &Type::Int(IntWidth::U8)
                {
                    return None;
                }
                let literal = |v| u8::try_from(*constants.get(&v)?).ok();
                let delta = match op {
                    Intrinsic::IntAdd => literal(b)?,
                    Intrinsic::IntSub => literal(b)?.wrapping_neg(),
                    _ => return None,
                };
                let width = literal(limit)?;
                if width == 0 {
                    return None;
                }
                ByteTransform::Shift {
                    start: literal(origin)?,
                    width,
                    delta,
                }
            }
            _ => return None,
        }
    };
    if local(end) || local(source) || local(destination) || escapes(func, lp, local) {
        return None;
    }
    Some(LoopVectorIdiom::ByteMap {
        preheader,
        header: lp.header,
        exit: *else_bb,
        map: ByteMap {
            source,
            destination,
            index,
            end,
            transform,
        },
    })
}

pub(super) fn recognize(
    func: &SsaFunction,
    lp: &NaturalLoop,
    preds: &[Vec<BlockId>],
    defs: &HashMap<ValueId, &SsaInst>,
    constants: &HashMap<ValueId, i64>,
) -> Option<LoopVectorIdiom> {
    let (_, Type::Slice(elem) | Type::ReadSlice(elem)) = func.params.first()? else {
        return None;
    };
    let element = elem.as_ref();
    let inputs = LoopInputs {
        func,
        defs,
        constants,
        element,
    };
    let streams = func
        .params
        .iter()
        .take_while(|(v, _)| inputs.stream(*v).is_some())
        .count();
    if func.is_closure_fn
        || !lane_type(element)
        || !(1..=2).contains(&streams)
        || !func.params[streams..]
            .iter()
            .all(|(_, ty)| inputs.compatible(ty))
        || lp.body.len() != 2
    {
        return None;
    }
    let &[latch_id] = lp.latches.as_slice() else {
        return None;
    };
    let header = func.block(lp.header);
    let latch = func.block(latch_id);
    let mut incoming = preds[lp.header.0 as usize]
        .iter()
        .filter(|p| !lp.body.contains(p));
    let pre = func.block(*incoming.next()?);
    if incoming.next().is_some()
        || !latch.params.is_empty()
        || lp.body.contains(&BlockId(0))
        || header.params.len() > 2
    {
        return None;
    }
    let Terminator::Jump {
        target: start,
        args: init,
    } = &pre.term
    else {
        return None;
    };
    let Terminator::Jump {
        target: end,
        args: back,
    } = &latch.term
    else {
        return None;
    };
    let Terminator::Branch {
        cond,
        then_bb,
        then_args,
        else_bb,
        else_args,
    } = &header.term
    else {
        return None;
    };
    let exit = func.block(*else_bb);
    if *start != lp.header
        || *end != lp.header
        || *then_bb != latch_id
        || lp.body.contains(else_bb)
        || !then_args.is_empty()
        || !else_args.is_empty()
        || !exit.params.is_empty()
        || header.params.len() != init.len()
        || back.len() != init.len()
    {
        return None;
    }
    let idx = header
        .params
        .iter()
        .position(|(_, t)| *t == Type::Int(IntWidth::USize))?;
    let iv = header.params[idx].0;
    let InstOp::Intrinsic { op, args } = &defs.get(cond)?.op else {
        return None;
    };
    let &[x, y] = args.as_slice() else {
        return None;
    };
    let (length, index, stride, backward) = match op {
        Intrinsic::Lt if constants.get(&init[idx]) == Some(&0) => {
            let stride = inputs.offset(back[idx], iv)?;
            if !matches!(stride, 1 | 2 | 4)
                || inputs.offset(x, iv)? != stride - 1
                || (stride != 1 && !matches!(element, Type::Int(IntWidth::I64 | IntWidth::U64)))
            {
                return None;
            }
            (y, iv, stride, false)
        }
        Intrinsic::Gt if x == iv && constants.get(&y) == Some(&0) => {
            let InstOp::Intrinsic {
                op: Intrinsic::IntSub,
                args,
            } = &defs.get(&back[idx])?.op
            else {
                return None;
            };
            let &[i, one] = args.as_slice() else {
                return None;
            };
            if i != iv || constants.get(&one) != Some(&1) {
                return None;
            }
            (init[idx], back[idx], 1, true)
        }
        _ => return None,
    };
    let length_stream = inputs.length(length)?;
    let guard = inputs.length_guard(pre.id, length_stream);
    let prefix_ok = |inst: &SsaInst| match inst.op {
        InstOp::Const(_) => true,
        InstOp::SliceLen(_) => inputs.length(inst.result).is_some(),
        InstOp::SliceDataPtr { .. } => inputs.data(inst.result).is_some(),
        InstOp::Intrinsic { .. } => {
            pre.id != BlockId(0)
                && matches!(func.block(BlockId(0)).term,Terminator::Branch{cond,..} if cond==inst.result)
        }
        _ => false,
    };
    let returned = match exit.term {
        Terminator::Return(rv) => Some(rv),
        _ => None,
    };
    let acc = (header.params.len() == 2).then(|| header.params[1 - idx].0);
    let mut whole = guard.is_some()
        && pre.params.is_empty()
        && (pre.id == BlockId(0) || func.block(BlockId(0)).insts.iter().all(prefix_ok))
        && pre.insts.iter().all(prefix_ok)
        && exit
            .insts
            .iter()
            .all(|inst| matches!(inst.op, InstOp::Const(_)))
        && returned.is_some()
        && (acc.is_none() || returned == acc);
    let mut graph = Graph {
        inputs,
        index,
        stride,
        values: HashMap::new(),
        lanes: Vec::new(),
    };
    let mut base = None;
    let mut store = None;
    let bytes = native_element_stride(element);
    for block in [header, latch] {
        for inst in &block.insts {
            let result = inst.result;
            let lane = match &inst.op {
                InstOp::Const(_) => continue,
                InstOp::SliceLen(_) if graph.inputs.length(result).is_some() => continue,
                InstOp::SliceDataPtr { .. } if graph.inputs.data(result).is_some() => continue,
                InstOp::CheckedLoad { .. } | InstOp::UncheckedLoad { .. } => {
                    if block.id != latch_id || inst.ty != *element || store.is_some() {
                        return None;
                    }
                    match inst.op {
                        InstOp::UncheckedLoad {
                            base_ptr,
                            index,
                            elem_stride,
                            ..
                        } if elem_stride == bytes => {
                            base = Some(base_ptr);
                            graph.load(graph.inputs.data(base_ptr)?, index)?
                        }
                        InstOp::CheckedLoad { slice, index, .. } => {
                            graph.load(graph.inputs.stream(slice)?, index)?
                        }
                        _ => return None,
                    }
                }
                InstOp::CheckedStore {
                    index: at,
                    value,
                    elem_ty,
                    ..
                }
                | InstOp::UncheckedStore {
                    index: at,
                    value,
                    elem_ty,
                    ..
                } => {
                    if block.id != latch_id
                        || *at != index
                        || stride != 1
                        || elem_ty != element
                        || store.is_some()
                    {
                        return None;
                    }
                    let stream = match inst.op {
                        InstOp::UncheckedStore {
                            base_ptr,
                            elem_stride,
                            ..
                        } if elem_stride == bytes => graph.inputs.data(base_ptr)?,
                        InstOp::CheckedStore { slice, .. } => graph.inputs.stream(slice)?,
                        _ => return None,
                    };
                    store = Some((stream, graph.lane(*value)?));
                    continue;
                }
                InstOp::Intrinsic { op, args } => {
                    if result == *cond
                        || back.contains(&result)
                        || (inst.ty == Type::Int(IntWidth::USize)
                            && graph.inputs.offset(result, iv).is_some())
                    {
                        continue;
                    }
                    graph.operation(inst, *op, args)?
                }
                InstOp::Select {
                    cond,
                    then_val,
                    else_val,
                } if graph.inputs.compatible(&inst.ty) => {
                    let mask = graph.lane(*cond)?;
                    let yes = graph.lane(*then_val)?;
                    let no = graph.lane(*else_val)?;
                    graph.push(LaneOp::Select { mask, yes, no })?
                }
                _ => return None,
            };
            graph.values.insert(result, lane);
        }
    }
    let mut seed = None;
    let (sink, root) = if let Some((stream, root)) = store {
        if !whole
            || acc.is_some()
            || !matches!(defs.get(&returned?)?.op, InstOp::Const(SsaConst::Unit))
        {
            return None;
        }
        (VectorSink::Store { stream, backward }, root)
    } else {
        let acc = acc?;
        if !matches!(element, Type::Int(_)) || header.params[1 - idx].1 != *element {
            return None;
        }
        let InstOp::Intrinsic { op, args } = &defs.get(&back[1 - idx])?.op else {
            return None;
        };
        if !matches!(
            op,
            Intrinsic::IntAdd
                | Intrinsic::IntMul
                | Intrinsic::BitXor
                | Intrinsic::BitOr
                | Intrinsic::BitAnd
        ) {
            return None;
        }
        let &[a, b] = args.as_slice() else {
            return None;
        };
        let term = if a == acc {
            b
        } else if b == acc {
            a
        } else {
            return None;
        };
        let start = init[1 - idx];
        let init = if let Some(&k) = constants.get(&start) {
            k as u64
        } else {
            seed = func
                .params
                .iter()
                .position(|(p, _)| *p == start)
                .and_then(|p| u8::try_from(p).ok());
            whole &= seed.is_some();
            0
        };
        (VectorSink::Reduce { op: *op, init }, graph.lane(term)?)
    };
    graph.lanes.truncate(usize::from(root) + 1);
    if !graph
        .lanes
        .iter()
        .any(|op| matches!(op, LaneOp::Load { .. }))
    {
        return None;
    }
    let mut plan = Box::new(VectorPlan {
        element: element.clone(),
        length_stream,
        equal_lengths: guard == Some(true),
        stride,
        lanes: graph.lanes,
        seed,
        sink,
    });
    if whole {
        return Some(LoopVectorIdiom::VectorLoop {
            header: lp.header,
            plan,
        });
    }
    let accumulator = acc?;
    let base = base?;
    if streams != 1 || header.params[1 - idx].1 != *element {
        return None;
    }
    let local = |v| {
        v == iv
            || header
                .insts
                .iter()
                .chain(&latch.insts)
                .any(|i| i.result == v)
    };
    if local(base) || local(length) {
        return None;
    }
    if escapes(func, lp, local) {
        return None;
    }
    plan.seed = None;
    if let VectorSink::Reduce { op, init } = &mut plan.sink {
        *init = match op {
            Intrinsic::IntMul => 1,
            Intrinsic::BitAnd => u64::MAX,
            _ => 0,
        };
    }
    Some(LoopVectorIdiom::LoopRegion {
        preheader: pre.id,
        header: lp.header,
        exit: exit.id,
        base,
        length,
        accumulator,
        plan,
    })
}
