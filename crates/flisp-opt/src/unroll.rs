use super::loop_bounds::{LoopValues, limits, preheader};
use super::*;
use flisp_ir::{BasicBlock, NaturalLoop};

struct Reduction {
    index: usize,
    op: Intrinsic,
    width: IntWidth,
    identity: u64,
}

fn reduction(
    values: &LoopValues<'_>,
    header: &BasicBlock,
    latch: &BasicBlock,
    args: &[ValueId],
    iv: usize,
) -> Option<Reduction> {
    let single_use = |v| {
        let mut count = 0;
        let mut tally = |u| count += usize::from(u == v);
        for inst in &latch.insts {
            visit_inst_operands(&inst.op, &mut tally);
        }
        visit_term_operands(&latch.term, tally);
        count == 1
    };
    for (index, (acc, ty)) in header.params.iter().enumerate() {
        let Type::Int(width) = *ty else { continue };
        let acc = *acc;
        let next = args[index];
        if index == iv || values.block(next) != Some(latch.id) {
            continue;
        }
        let Some((op, a, b)) = values.binary(next) else {
            continue;
        };
        let identity = match op {
            Intrinsic::IntAdd | Intrinsic::BitOr | Intrinsic::BitXor => 0,
            Intrinsic::IntMul => 1,
            Intrinsic::BitAnd => u64::MAX,
            _ => continue,
        };
        if (a == acc || b == acc) && single_use(acc) && single_use(next) {
            return Some(Reduction {
                index,
                op,
                width,
                identity,
            });
        }
    }
    None
}

struct Plan {
    preheader: BlockId,
    header: BlockId,
    latch: BlockId,
    width: IntWidth,
    iv: usize,
    step: i128,
    test: ValueId,
    bias: i128,
    bound: ValueId,
    bound_constant: Option<i128>,
    align_end: bool,
    factor: usize,
    reduction: Option<Reduction>,
}

fn plan(
    func: &SsaFunction,
    values: &LoopValues<'_>,
    preds: &[Vec<BlockId>],
    lp: &NaturalLoop,
) -> Option<Plan> {
    let &[latch_id] = lp.latches.as_slice() else {
        return None;
    };
    if lp.body.len() != 2 || preds[latch_id.0 as usize].as_slice() != [lp.header] {
        return None;
    }
    let preheader = preheader(func, lp, preds)?;
    let header = func.block(lp.header);
    let latch = func.block(latch_id);
    let Terminator::Jump { args: init, .. } = &func.block(preheader).term else {
        unreachable!()
    };
    let Terminator::Jump { args, .. } = &latch.term else {
        return None;
    };
    let Terminator::Branch {
        cond,
        then_bb,
        then_args,
        else_bb,
        ..
    } = &header.term
    else {
        return None;
    };
    if *then_bb != latch_id
        || lp.body.contains(else_bb)
        || !then_args.is_empty()
        || !latch.params.is_empty()
        || header.params.len() > 3
        || latch.insts.len() > 16
    {
        return None;
    }
    let (cmp, a, b) = values.binary(*cond)?;
    let invariant = |v| values.block(v).is_none_or(|b| !lp.body.contains(&b));
    let (test, bound, ascending) = match cmp {
        Intrinsic::Lt | Intrinsic::Gt if invariant(b) => (a, b, cmp == Intrinsic::Lt),
        Intrinsic::Lt | Intrinsic::Gt if invariant(a) => (b, a, cmp == Intrinsic::Gt),
        _ => return None,
    };
    let (base, bias) = values.offset(test);
    let iv = header.params.iter().position(|&(p, _)| p == base)?;
    let width = values.width(base)?;
    if width.bits() != 64
        || values.width(bound) != Some(width)
        || header
            .insts
            .iter()
            .any(|i| !i.effect.is_pure() || (i.result != *cond && i.result != test))
    {
        return None;
    }
    let next = args[iv];
    let (root, step) = values.offset(next);
    if root != base || step == 0 || (step > 0) != ascending {
        return None;
    }
    let mut cost = 0;
    let mut loads = 0;
    let mut uses_cond = args.contains(cond);
    for inst in &latch.insts {
        if !inst.effect.is_subeffect_of(EffectSet::READ) {
            return None;
        }
        visit_inst_operands(&inst.op, |v| uses_cond |= v == *cond);
        cost += match inst.op {
            InstOp::UncheckedLoad { .. } | InstOp::LoadField { .. } => {
                loads += 1;
                2
            }
            InstOp::Select { .. }
            | InstOp::Intrinsic {
                op: Intrinsic::IntMul | Intrinsic::FMul,
                ..
            } => 2,
            InstOp::Intrinsic {
                op:
                    Intrinsic::IntAdd
                    | Intrinsic::IntSub
                    | Intrinsic::IntNeg
                    | Intrinsic::BitAnd
                    | Intrinsic::BitOr
                    | Intrinsic::BitXor
                    | Intrinsic::BitNot
                    | Intrinsic::Eq
                    | Intrinsic::Ne
                    | Intrinsic::Lt
                    | Intrinsic::Le
                    | Intrinsic::Gt
                    | Intrinsic::Ge
                    | Intrinsic::FAdd
                    | Intrinsic::FSub
                    | Intrinsic::IntCast
                    | Intrinsic::IntToFloat
                    | Intrinsic::FloatCast
                    | Intrinsic::Popcnt
                    | Intrinsic::Clz
                    | Intrinsic::Ctz
                    | Intrinsic::Rotl
                    | Intrinsic::Rotr,
                ..
            }
            | InstOp::Copy(_) => 1,
            _ => return None,
        };
    }
    if uses_cond || cost > 16 {
        return None;
    }
    let reduction = reduction(values, header, latch, args, iv);
    if loads == 0 && reduction.is_none() {
        return None;
    }
    let mut factor = if cost <= 10 && header.params.len() <= 2 && loads <= 3 {
        4
    } else {
        2
    };
    let (min, max) = limits(width);
    let bound_constant = values.constant(bound);
    if let (Some(start), Some(stop)) = (values.constant(init[iv]), bound_constant) {
        let first = min + (start + bias - min).rem_euclid(max - min + 1);
        let distance = if ascending {
            stop - first
        } else {
            first - stop
        };
        if distance <= step.abs() {
            return None;
        }
        if distance <= 3 * step.abs() {
            factor = 2;
        }
    }
    if step.abs() * (factor as i128 - 1) > max {
        return None;
    }
    Some(Plan {
        preheader,
        header: header.id,
        latch: latch_id,
        width,
        iv,
        step,
        test,
        bias,
        bound,
        bound_constant,
        align_end: step == 1 && bias == 0 && values.constant(init[iv]) == Some(0),
        factor,
        reduction,
    })
}

fn constant(func: &mut SsaFunction, block: BlockId, width: IntWidth, bits: u64) -> ValueId {
    let result = func.fresh_value();
    func.block_mut(block).insts.push(SsaInst {
        result,
        ty: Type::Int(width),
        op: InstOp::Const(wrapped_int(bits, width)),
        effect: EffectSet::PURE,
        origin: OriginId::DUMMY,
    });
    result
}

fn binary(
    func: &mut SsaFunction,
    block: BlockId,
    ty: Type,
    op: Intrinsic,
    a: ValueId,
    b: ValueId,
    origin: OriginId,
) -> ValueId {
    let result = func.fresh_value();
    func.block_mut(block).insts.push(SsaInst {
        result,
        ty,
        op: InstOp::Intrinsic {
            op,
            args: vec![a, b],
        },
        effect: EffectSet::PURE,
        origin,
    });
    result
}

impl Plan {
    fn end(&self, func: &mut SsaFunction, origin: OriginId) -> ValueId {
        let span = self.step * (self.factor as i128 - 1);
        let ph = self.preheader;
        if let Some(bound) = self.bound_constant {
            let (min, max) = limits(self.width);
            return constant(func, ph, self.width, (bound - span).clamp(min, max) as u64);
        }
        let (op, bits) = if self.align_end {
            (Intrinsic::BitAnd, !(self.factor as u64 - 1))
        } else if span > 0 {
            (Intrinsic::SaturatingSub, span as u64)
        } else {
            (Intrinsic::SaturatingAdd, -span as u64)
        };
        let k = constant(func, ph, self.width, bits);
        binary(func, ph, Type::Int(self.width), op, self.bound, k, origin)
    }

    fn apply(self, func: &mut SsaFunction) {
        let ph = self.preheader;
        let origin = func.block(self.header).insts.last().unwrap().origin;
        let end = self.end(func, origin);
        let hdr = BlockId(func.blocks.len() as u32);
        let body = BlockId(hdr.0 + 1);
        let merge = BlockId(hdr.0 + 2);
        for id in [hdr, body, merge] {
            func.blocks.push(BasicBlock {
                id,
                params: Vec::new(),
                insts: Vec::new(),
                term: Terminator::Unreachable,
            });
        }
        let n = func.block(self.header).params.len();
        let mut state = Vec::with_capacity(n + usize::from(self.reduction.is_some()));
        for i in 0..n {
            let v = func.fresh_value();
            let ty = func.block(self.header).params[i].1.clone();
            func.block_mut(hdr).params.push((v, ty));
            state.push(v);
        }
        let identity = self.reduction.as_ref().map(|r| {
            let v = func.fresh_value();
            func.block_mut(hdr).params.push((v, Type::Int(r.width)));
            state.push(v);
            constant(func, ph, r.width, r.identity)
        });
        let Terminator::Jump { target, args } = &mut func.block_mut(ph).term else {
            unreachable!()
        };
        *target = hdr;
        args.extend(identity);
        let mut tail = state[..n].to_vec();
        if let Some(r) = &self.reduction {
            tail[r.index] = binary(
                func,
                merge,
                Type::Int(r.width),
                r.op,
                state[r.index],
                state[n],
                origin,
            );
        }
        func.block_mut(merge).term = Terminator::Jump {
            target: self.header,
            args: tail,
        };
        let base = state[self.iv];
        let mut offsets = vec![(0i128, base)];
        let mut offset = |func: &mut SsaFunction, block, delta| {
            if let Some(&(_, id)) = offsets.iter().find(|&&(d, _)| d == delta) {
                return id;
            }
            let k = constant(func, ph, self.width, delta as u64);
            let id = binary(
                func,
                block,
                Type::Int(self.width),
                Intrinsic::IntAdd,
                base,
                k,
                origin,
            );
            offsets.push((delta, id));
            id
        };
        let tested = offset(func, hdr, self.bias);
        let cmp = if self.step > 0 {
            Intrinsic::Lt
        } else {
            Intrinsic::Gt
        };
        let cond = binary(func, hdr, Type::Bool, cmp, tested, end, origin);
        func.block_mut(hdr).term = Terminator::Branch {
            cond,
            then_bb: body,
            then_args: Vec::new(),
            else_bb: merge,
            else_args: Vec::new(),
        };
        let Terminator::Jump { args, .. } = &func.block(self.latch).term else {
            unreachable!()
        };
        let next = args[self.iv];
        let mut needs_test = args.contains(&self.test);
        let mut needs_next = args
            .iter()
            .enumerate()
            .any(|(i, &v)| i != self.iv && v == next);
        let src = &func.block(self.latch).insts;
        for inst in src {
            visit_inst_operands(&inst.op, |v| {
                needs_test |= v == self.test;
                needs_next |= v == next;
            });
        }
        let count = src.len();
        let mut map = HashMap::with_capacity(n + count + 1);
        for lane in 0..self.factor {
            map.clear();
            let delta = self.step * lane as i128;
            state[self.iv] = offset(func, body, delta);
            for (i, &(pv, _)) in func.block(self.header).params.iter().enumerate() {
                map.insert(pv, state[i]);
            }
            if needs_test {
                map.insert(self.test, offset(func, body, delta + self.bias));
            }
            if needs_next {
                map.insert(next, offset(func, body, delta + self.step));
            }
            for j in 0..count {
                let inst = &func.block(self.latch).insts[j];
                if inst.result == next {
                    continue;
                }
                let mut cloned = inst.clone();
                let result = func.fresh_value();
                rewrite_operands(&mut cloned.op, &map);
                map.insert(cloned.result, result);
                cloned.result = result;
                func.block_mut(body).insts.push(cloned);
            }
            if !needs_next && lane + 1 == self.factor {
                map.insert(next, offset(func, body, delta + self.step));
            }
            let Terminator::Jump { args, .. } = &func.block(self.latch).term else {
                unreachable!()
            };
            for (i, &arg) in args.iter().enumerate() {
                state[i] = map.get(&arg).copied().unwrap_or(arg);
            }
            if let Some(r) = &self.reduction {
                state.swap(r.index, n);
            }
        }
        func.block_mut(body).term = Terminator::Jump {
            target: hdr,
            args: state,
        };
    }
}

pub(super) fn run(func: &mut SsaFunction, specialized: &HashSet<BlockId>) {
    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    let mut eligible = loops
        .iter()
        .filter(|lp| lp.body.len() == 2 && !specialized.contains(&lp.header))
        .peekable();
    if eligible.peek().is_none() {
        return;
    }
    let preds = func.predecessors();
    let values = LoopValues::new(func);
    let plans: Vec<_> = eligible
        .filter_map(|lp| plan(func, &values, &preds, lp))
        .collect();
    for plan in plans {
        plan.apply(func);
    }
}
