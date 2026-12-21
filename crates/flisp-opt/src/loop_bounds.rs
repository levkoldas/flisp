use super::*;
use flisp_ir::{NaturalLoop, native_element_stride};

#[derive(Clone, Copy)]
struct Definition<'a> {
    ty: &'a Type,
    block: Option<BlockId>,
    inst: Option<&'a SsaInst>,
}

pub(super) struct LoopValues<'a> {
    defs: Vec<Option<Definition<'a>>>,
}

impl<'a> LoopValues<'a> {
    pub(super) fn new(func: &'a SsaFunction) -> Self {
        let mut defs = vec![None; func.next_value as usize];
        for (v, ty) in &func.params {
            defs[v.0 as usize] = Some(Definition {
                ty,
                block: None,
                inst: None,
            });
        }
        for bb in &func.blocks {
            let block = Some(bb.id);
            for (v, ty) in &bb.params {
                defs[v.0 as usize] = Some(Definition {
                    ty,
                    block,
                    inst: None,
                });
            }
            for inst in &bb.insts {
                defs[inst.result.0 as usize] = Some(Definition {
                    ty: &inst.ty,
                    block,
                    inst: Some(inst),
                });
            }
        }
        Self { defs }
    }

    fn def(&self, v: ValueId) -> Definition<'a> {
        self.defs[v.0 as usize].unwrap()
    }

    pub(super) fn block(&self, v: ValueId) -> Option<BlockId> {
        self.def(v).block
    }

    pub(super) fn width(&self, v: ValueId) -> Option<IntWidth> {
        match *self.def(v).ty {
            Type::Int(w) => Some(w),
            _ => None,
        }
    }

    fn op(&self, v: ValueId) -> Option<&'a InstOp> {
        Some(&self.def(v).inst?.op)
    }

    pub(super) fn binary(&self, v: ValueId) -> Option<(Intrinsic, ValueId, ValueId)> {
        let InstOp::Intrinsic { op, args } = self.op(v)? else {
            return None;
        };
        let &[a, b] = args.as_slice() else {
            return None;
        };
        Some((*op, a, b))
    }

    pub(super) fn constant(&self, v: ValueId) -> Option<i128> {
        match self.op(v)? {
            InstOp::Const(SsaConst::Int(k, _)) => Some(*k as i128),
            InstOp::Const(SsaConst::UInt(k, _)) => Some(*k as i128),
            _ => None,
        }
    }

    pub(super) fn offset(&self, mut v: ValueId) -> (ValueId, i128) {
        let mut offset = 0;
        while let Some((op @ (Intrinsic::IntAdd | Intrinsic::IntSub), a, b)) = self.binary(v) {
            if self.width(a) != self.width(v) || self.width(b) != self.width(v) {
                break;
            }
            if let Some(k) = self.constant(b) {
                offset += if op == Intrinsic::IntAdd { k } else { -k };
                v = a;
            } else if op == Intrinsic::IntAdd
                && let Some(k) = self.constant(a)
            {
                offset += k;
                v = b;
            } else {
                break;
            }
        }
        (v, offset)
    }

    fn allocation_len(&self, slice: ValueId) -> Option<ValueId> {
        match self.op(slice)? {
            InstOp::Intrinsic {
                op: Intrinsic::BufNew | Intrinsic::BufNewZeroed,
                args,
            } if matches!(self.def(slice).ty, Type::Buffer(_)) => Some(args[0]),
            _ => None,
        }
    }

    fn is_span(&self, span: ValueId, start: ValueId, end: ValueId) -> bool {
        if self.constant(start) == Some(0) && self.same(span, end) {
            return true;
        }
        if let Some((Intrinsic::IntSub, hi, lo)) = self.binary(span) {
            return self.same(hi, end) && self.same(lo, start);
        }
        matches!((self.constant(span), self.constant(start), self.constant(end)),
            (Some(n), Some(lo), Some(hi)) if hi - lo == n)
    }

    fn same(&self, a: ValueId, b: ValueId) -> bool {
        if a == b {
            return true;
        }
        if self.width(a) != self.width(b) {
            return false;
        }
        match (self.op(a), self.op(b)) {
            (Some(InstOp::SliceLen(x)), Some(InstOp::SliceLen(y))) => x == y,
            (
                Some(InstOp::Intrinsic { op: Intrinsic::StrByteLen, args: x }),
                Some(InstOp::Intrinsic { op: Intrinsic::StrByteLen, args: y }),
            ) => x == y,
            _ => self.constant(a).is_some_and(|k| self.constant(b) == Some(k)),
        }
    }
}

pub(super) fn preheader(
    func: &SsaFunction,
    lp: &NaturalLoop,
    preds: &[Vec<BlockId>],
) -> Option<BlockId> {
    let mut entries = preds[lp.header.0 as usize]
        .iter()
        .copied()
        .filter(|b| !lp.body.contains(b));
    let entry = entries.next()?;
    (entries.next().is_none()
        && matches!(func.block(entry).term,
        Terminator::Jump { target, .. } if target == lp.header))
    .then_some(entry)
}

pub(super) fn limits(w: IntWidth) -> (i128, i128) {
    let size = 1i128 << w.bits();
    if w.is_signed() {
        (-size / 2, size / 2 - 1)
    } else {
        (0, size - 1)
    }
}

struct Induction<'a> {
    lp: &'a NaturalLoop,
    start: ValueId,
    step: i128,
}

#[derive(Clone, Copy)]
struct Guard {
    edge: BlockId,
    lo: ValueId,
    hi: ValueId,
    strict: bool,
}

struct Bounds<'a> {
    values: LoopValues<'a>,
    dom: &'a DomTree,
    inductions: HashMap<ValueId, Induction<'a>>,
    guards: Vec<Guard>,
}

impl Bounds<'_> {
    fn even_span(&self, start: ValueId, end: ValueId) -> bool {
        let vals = &self.values;
        if let (Some(lo), Some(hi)) = (vals.constant(start), vals.constant(end)) {
            return (hi - lo) % 2 == 0;
        }
        self.guards.iter().any(|g| {
            if vals.constant(g.hi) != Some(0) || vals.width(g.lo) != Some(IntWidth::USize) {
                return false;
            }
            match vals.binary(g.lo) {
                Some((Intrinsic::IntRem, n, divisor)) => {
                    vals.constant(divisor) == Some(2) && vals.is_span(n, start, end)
                }
                Some((Intrinsic::BitAnd, a, b)) => {
                    vals.constant(b) == Some(1) && vals.is_span(a, start, end)
                        || vals.constant(a) == Some(1) && vals.is_span(b, start, end)
                }
                _ => false,
            }
        })
    }

    fn exact_steps(&self, ind: &Induction<'_>, edge: BlockId, end: ValueId) -> bool {
        self.values.block(end).is_none_or(|b| !ind.lp.body.contains(&b))
            && ind.lp.latches.iter().all(|&b| self.dom.dominates(edge, b))
            && (ind.step == 1
                || ind.step == 2
                    && self.values.width(end) == Some(IntWidth::USize)
                    && self.even_span(ind.start, end))
    }

    fn enter_edge(&mut self, edge: BlockId, condition: ValueId, truth: bool) {
        let mut pending = Vec::new();
        let mut first = Some(condition);
        while let Some(cond) = first.take().or_else(|| pending.pop()) {
            let vals = &self.values;
            if let Some(&InstOp::Select {
                cond,
                then_val,
                else_val,
            }) = vals.op(cond)
            {
                let (selected, excluded) = if truth {
                    (then_val, else_val)
                } else {
                    (else_val, then_val)
                };
                if matches!(vals.op(excluded), Some(InstOp::Const(SsaConst::Bool(b))) if *b != truth)
                {
                    pending.extend([cond, selected]);
                }
                continue;
            }
            let Some((op, a, b)) = vals.binary(cond) else {
                continue;
            };
            let Some(w) = vals.width(a) else { continue };
            if vals.width(b) != Some(w) {
                continue;
            }
            let guard = |lo, hi, strict| Guard { edge, lo, hi, strict };
            match (op, truth) {
                (Intrinsic::Lt, true) | (Intrinsic::Ge, false) => self.guards.push(guard(a, b, true)),
                (Intrinsic::Gt, true) | (Intrinsic::Le, false) => self.guards.push(guard(b, a, true)),
                (Intrinsic::Le, true) | (Intrinsic::Gt, false) => self.guards.push(guard(a, b, false)),
                (Intrinsic::Ge, true) | (Intrinsic::Lt, false) => self.guards.push(guard(b, a, false)),
                (Intrinsic::Eq, true) | (Intrinsic::Ne, false) => {
                    self.guards.extend([guard(a, b, false), guard(b, a, false)]);
                }
                (Intrinsic::Ne, true) | (Intrinsic::Eq, false) if !w.is_signed() => {
                    for (iv, stop) in [(a, b), (b, a)] {
                        if vals.constant(stop) == Some(0) {
                            self.guards.push(guard(stop, iv, true));
                        } else if let Some(ind) = self.inductions.get(&iv)
                            && (vals.constant(ind.start) == Some(0)
                                || self.guards.iter().any(|g| {
                                    vals.same(g.lo, ind.start) && vals.same(g.hi, stop)
                                }))
                            && self.exact_steps(ind, edge, stop)
                        {
                            self.guards.push(guard(iv, stop, true));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn lower(&self, v: ValueId) -> i128 {
        let vals = &self.values;
        if let Some(k) = vals.constant(v) {
            return k;
        }
        let (mut lower, _) = limits(vals.width(v).unwrap());
        for g in &self.guards {
            if vals.same(g.hi, v)
                && let Some(k) = vals.constant(g.lo)
            {
                lower = lower.max(k + i128::from(g.strict));
            }
        }
        lower
    }

    fn guarded_min(&self, g: Guard, base: ValueId, offset: i128) -> i128 {
        let vals = &self.values;
        let lower = self.lower(g.lo);
        let (min, max) = limits(vals.width(base).unwrap());
        let size = max - min + 1;
        let Some(ind) = self.inductions.get(&base) else {
            let scale = match vals.binary(base) {
                Some((Intrinsic::IntMul, a, b)) => vals.constant(a).or_else(|| vals.constant(b)),
                Some((Intrinsic::IntAdd, a, b)) if a == b => Some(2),
                _ => None,
            };
            let Some(scale) = scale else { return lower };
            let modulus = 1i128 << scale.trailing_zeros().min(size.trailing_zeros());
            return lower.max(min + (offset - min).rem_euclid(modulus));
        };
        let Some(start) = vals.constant(ind.start) else {
            return lower;
        };
        let init = min + (start + offset - min).rem_euclid(size);
        let step = ind.step;
        if step > 0
            && ind
                .lp
                .latches
                .iter()
                .all(|&b| self.dom.dominates(g.edge, b))
        {
            let ceiling = vals.constant(g.hi).unwrap_or(max) - i128::from(g.strict);
            let last = ceiling - (ceiling - init).rem_euclid(step);
            if last + step <= max {
                return lower.max(init);
            }
        }
        let modulus = (1i128 << step.trailing_zeros()).min(size);
        lower.max(min + (init - min).rem_euclid(modulus))
    }

    fn length_covers(&self, slice: ValueId, bound: ValueId, extra: i128) -> bool {
        let vals = &self.values;
        if let Type::Array { len, .. } = vals.def(slice).ty
            && let Some(k) = vals.constant(bound)
        {
            return k + extra <= *len as i128;
        }
        if let Some(len) = vals.allocation_len(slice) {
            if let (Some(n), Some(k)) = (vals.constant(len), vals.constant(bound)) {
                return k + extra <= n;
            }
            if extra <= 0 && vals.same(len, bound) {
                return true;
            }
        }
        if extra > 0 {
            return false;
        }
        match vals.op(slice) {
            Some(InstOp::Intrinsic {
                op: Intrinsic::SliceSub,
                args,
            }) if args.len() == 3
                && vals.constant(args[1]) == Some(0)
                && vals.same(args[2], bound) =>
            {
                true
            }
            _ => match vals.op(bound) {
                Some(InstOp::SliceLen(s)) => *s == slice,
                Some(InstOp::Intrinsic { op: Intrinsic::StrByteLen, args }) => args.as_slice() == [slice],
                _ => false,
            },
        }
    }

    fn covered(&self, slice: ValueId, bound: ValueId, extra: i128) -> bool {
        let vals = &self.values;
        if self.length_covers(slice, bound, extra) {
            return true;
        }
        let (base, offset) = vals.offset(bound);
        if offset < 0
            && self.lower(base) >= -offset
            && self.length_covers(slice, base, extra + offset)
        {
            return true;
        }
        if let Some(&InstOp::Select {
            cond,
            then_val,
            else_val,
        }) = vals.op(bound)
            && let Some((op, a, b)) = vals.binary(cond)
            && ((matches!(op, Intrinsic::Lt | Intrinsic::Le) && a == then_val && b == else_val)
                || (matches!(op, Intrinsic::Gt | Intrinsic::Ge) && b == then_val && a == else_val))
            && (self.length_covers(slice, a, extra) || self.length_covers(slice, b, extra))
        {
            return true;
        }
        self.guards.iter().any(|g| {
            vals.same(g.lo, bound) && self.length_covers(slice, g.hi, extra - i128::from(g.strict))
        })
    }

    fn window_covers(&self, slice: ValueId, index: ValueId, base: ValueId, offset: i128) -> bool {
        let vals = &self.values;
        let len = vals.allocation_len(slice);
        if len.is_none() && offset != 1 {
            return false;
        }
        let dst = self.inductions.get(&index);
        self.guards.iter().any(|g| {
            if !g.strict || vals.width(g.lo) != Some(IntWidth::USize) {
                return false;
            }
            let Some(ind) = self.inductions.get(&g.lo) else {
                return false;
            };
            let synchronized = dst.is_some_and(|dst| {
                dst.lp.header == ind.lp.header && dst.step == 1 && vals.constant(dst.start) == Some(0)
            });
            let fits = match ind.step {
                1 => len.is_some_and(|n| {
                    (synchronized || vals.is_span(index, ind.start, g.lo)) && vals.is_span(n, ind.start, g.hi)
                }),
                2 if base == g.lo && offset == 1 => self.covered(slice, g.hi, 0),
                2 => {
                    let Some((op, n, k)) = len.and_then(|v| vals.binary(v)) else {
                        return false;
                    };
                    synchronized && matches!((op, vals.constant(k)),
                            (Intrinsic::IntDiv, Some(2)) | (Intrinsic::Shr, Some(1)))
                        && vals.is_span(n, ind.start, g.hi)
                }
                _ => false,
            };
            fits && self.exact_steps(ind, g.edge, g.hi)
        })
    }

    fn in_bounds(&self, slice: ValueId, index: ValueId) -> bool {
        let vals = &self.values;
        let Some(width) = vals.width(index) else {
            return false;
        };
        if let Some(k) = vals.constant(index) {
            return k >= 0 && self.covered(slice, index, 1);
        }
        let (base, offset) = vals.offset(index);
        for &g in &self.guards {
            let (tested, bias) = vals.offset(g.lo);
            if tested != base {
                continue;
            }
            let delta = offset - bias;
            if width.is_signed() && delta > 0 {
                let max = limits(width).1;
                if vals.constant(g.hi).unwrap_or(max) - i128::from(g.strict) + delta > max {
                    continue;
                }
            }
            if (delta >= 0 && !width.is_signed() || self.guarded_min(g, base, bias) + delta >= 0)
                && self.covered(slice, g.hi, delta + i128::from(!g.strict))
            {
                return true;
            }
        }
        if width == IntWidth::USize && self.window_covers(slice, index, base, offset) {
            return true;
        }
        if let Some(ind) = self.inductions.get(&base)
            && ind.step < 0
            && offset < 0
            && self.covered(slice, ind.start, offset + 1)
        {
            return self.guards.iter().any(|g| {
                g.hi == base
                    && vals
                        .constant(g.lo)
                        .is_some_and(|k| k + i128::from(g.strict) >= -offset.min(ind.step))
                    && ind
                        .lp
                        .latches
                        .iter()
                        .all(|&b| self.dom.dominates(g.edge, b))
            });
        }
        false
    }
}

struct Rewrite {
    block: BlockId,
    position: usize,
    preheader: Option<BlockId>,
}

fn analyze(func: &SsaFunction, nullable: &[bool]) -> Vec<Rewrite> {
    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    let preds = func.predecessors();
    let values = LoopValues::new(func);
    let mut inductions = HashMap::new();
    let mut hoists = Vec::new();
    for lp in &loops {
        let Some(ph) = preheader(func, lp, &preds) else {
            continue;
        };
        let Terminator::Jump { args, .. } = &func.block(ph).term else {
            unreachable!()
        };
        if lp.body.iter().all(|&b| {
            func.block(b)
                .insts
                .iter()
                .all(|i| i.effect.is_safepoint_free())
        }) {
            hoists.push((lp, ph));
        }
        for (i, &(iv, _)) in func.block(lp.header).params.iter().enumerate() {
            if values.width(iv).is_none() {
                continue;
            }
            let step_at = |&b: &BlockId| {
                let Terminator::Jump { target, args } = &func.block(b).term else {
                    return None;
                };
                let (base, step) = values.offset(args[i]);
                (*target == lp.header && base == iv && step != 0).then_some(step)
            };
            if let Some(step) = step_at(&lp.latches[0])
                && lp.latches[1..].iter().all(|b| step_at(b) == Some(step))
            {
                inductions.insert(
                    iv,
                    Induction {
                        lp,
                        start: args[i],
                        step,
                    },
                );
            }
        }
    }
    let mut proof = Bounds {
        values,
        dom: &dom,
        inductions,
        guards: Vec::new(),
    };
    let mut rewrites = Vec::new();
    let mut stack = vec![(BlockId(0), 0)];
    while let Some((b, depth)) = stack.pop() {
        proof.guards.truncate(depth);
        if b != BlockId(0)
            && let &[p] = preds[b.0 as usize].as_slice()
            && let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } = func.block(p).term
            && then_bb != else_bb
        {
            proof.enter_edge(b, cond, then_bb == b);
        }
        stack.extend(
            dom.children_of(b)
                .iter()
                .map(|&child| (child, proof.guards.len())),
        );
        for (position, inst) in func.block(b).insts.iter().enumerate() {
            let (slice, index) = match &inst.op {
                InstOp::Intrinsic { op: Intrinsic::StrByteAt, args } => (args[0], args[1]),
                InstOp::CheckedLoad { slice, index, elem_ty }
                | InstOp::CheckedStore { slice, index, elem_ty, .. } if elem_ty.is_scalar() => {
                    (*slice, *index)
                }
                _ => continue,
            };
            if (!nullable.is_empty() && nullable[slice.0 as usize]) || !proof.in_bounds(slice, index) {
                continue;
            }
            let preheader = hoists.iter().find_map(|(lp, ph)| {
                (lp.body.contains(&b)
                    && proof
                        .values
                        .block(slice)
                        .is_none_or(|def| dom.dominates(def, *ph)))
                .then_some(*ph)
            });
            rewrites.push(Rewrite {
                block: b,
                position,
                preheader,
            });
        }
    }
    rewrites
}

pub(super) fn pass_range_analysis_and_bce(
    func: &mut SsaFunction,
    report: &mut OptReport,
    nullable: &[bool],
) {
    if !func.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        matches!(
            inst.op,
            InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. }
                | InstOp::Intrinsic { op: Intrinsic::StrByteAt, .. }
        )
    }) {
        return;
    }
    let mut pointers = HashMap::new();
    let mut local = Vec::new();
    for Rewrite {
        block,
        position,
        preheader,
    } in analyze(func, nullable)
    {
        let inst = &func.block(block).insts[position];
        let origin = inst.origin;
        let (slice, elem_ty) = match &inst.op {
            InstOp::Intrinsic { op: Intrinsic::StrByteAt, args } => (args[0], &Type::Int(IntWidth::U8)),
            InstOp::CheckedLoad { slice, elem_ty, .. }
            | InstOp::CheckedStore { slice, elem_ty, .. } => (*slice, elem_ty),
            _ => unreachable!(),
        };
        let elem_stride = native_element_stride(elem_ty);
        let mut pointer = || {
            let result = func.fresh_value();
            let inst = SsaInst {
                result,
                ty: Type::Int(IntWidth::USize),
                op: InstOp::SliceDataPtr { slice, elem_stride },
                effect: EffectSet::PURE,
                origin,
            };
            if let Some(ph) = preheader {
                func.block_mut(ph).insts.push(inst);
            } else {
                local.push((block, position, inst));
            }
            result
        };
        let base_ptr = match preheader {
            Some(ph) => *pointers
                .entry((ph, slice, elem_stride))
                .or_insert_with(pointer),
            None => pointer(),
        };
        let inst = &mut func.block_mut(block).insts[position];
        match &mut inst.op {
            InstOp::CheckedLoad { .. } | InstOp::Intrinsic { op: Intrinsic::StrByteAt, .. } => {
                let index = match &inst.op {
                    InstOp::CheckedLoad { index, .. } => *index,
                    InstOp::Intrinsic { args, .. } => args[1],
                    _ => unreachable!(),
                };
                inst.op = InstOp::UncheckedLoad {
                    base_ptr,
                    index,
                    elem_stride,
                    elem_ty: inst.ty.clone(),
                };
                inst.effect = EffectSet::READ;
            }
            InstOp::CheckedStore {
                index,
                value,
                elem_ty,
                ..
            } => {
                inst.op = InstOp::UncheckedStore {
                    base_ptr,
                    index: *index,
                    value: *value,
                    elem_stride,
                    elem_ty: elem_ty.clone(),
                };
                inst.effect = EffectSet::WRITE;
            }
            _ => unreachable!(),
        }
        report.bounds_checks_eliminated += 1;
    }
    let mut local = local.into_iter().peekable();
    while let Some(&(block, _, _)) = local.peek() {
        let insts = &mut func.block_mut(block).insts;
        let mut source = std::mem::take(insts).into_iter();
        insts.reserve(source.len() + 1);
        let mut cursor = 0;
        while let Some((_, position, ptr)) = local.next_if(|&(b, _, _)| b == block) {
            insts.extend(source.by_ref().take(position - cursor));
            insts.push(ptr);
            cursor = position;
        }
        insts.extend(source);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::tests::lower_for_test;

    fn optimized(src: &str) -> SsaFunction {
        let (mut module, _) = lower_for_test(src);
        optimize_ssa_module(&mut module, &OptConfig { enable_vectorize: false, ..Default::default() });
        module.functions.pop().unwrap()
    }

    fn accesses(f: &SsaFunction) -> [usize; 4] {
        let mut counts = [0; 4];
        for inst in f.blocks.iter().flat_map(|b| &b.insts) {
            let slot = match inst.op {
                InstOp::CheckedLoad { .. } | InstOp::Intrinsic { op: Intrinsic::StrByteAt, .. } => 0,
                InstOp::UncheckedLoad { .. } => 1,
                InstOp::CheckedStore { .. } => 2,
                InstOp::UncheckedStore { .. } => 3,
                _ => continue,
            };
            counts[slot] += 1;
        }
        counts
    }

    #[test]
    fn fresh_buffer_bounds_use_the_actual_extent_without_assuming_no_overflow() {
        for (allocation, guard, safe) in [
            ("(make-buffer n 1u8)", "(< i n)", true),
            ("(make-zeroed-buffer n)", "(!= i n)", true),
            ("(make-zeroed-buffer m)", "(< i n)", false),
            ("(make-zeroed-buffer (+ n 1usize))", "(< i n)", false),
            ("(make-buffer n 1u8)", "(<= i n)", false),
        ] {
            let src = format!(r#"
                (defn fill ((n USize) (m USize)) (Buffer U8)
                  (let ((out (the (Buffer U8) {allocation})))
                    (loop ((i 0usize))
                      (if {guard}
                          (begin (buffer-set! out i (+ (buffer-ref out i) 1u8))
                                 (recur (+ i 1usize))) out))))
            "#);
            assert_eq!(accesses(&optimized(&src)), if safe { [0, 1, 0, 1] } else { [1, 0, 1, 0] }, "{src}");
        }
    }

    #[test]
    fn offset_windows_require_matching_origins_and_nonwrapping_steps() {
        for (owner, guard, step, origin, expected) in [
            ("s", "<", 1, "start", [0, 1, 0, 1]),
            ("s", "!=", 1, "start", [0, 1, 0, 1]),
            ("other", "<", 1, "start", [1, 0, 0, 1]),
            ("s", "<", 1, "end", [0, 1, 1, 0]),
            ("s", "<", 2, "start", [0, 1, 1, 0]),
            ("s", "=", 1, "start", [1, 0, 1, 0]),
        ] {
            let src = format!(r#"
                (defn validate ((text String) (lo USize) (hi USize)) Unit
                  (if (or (> lo hi) (> hi (string-byte-len text))) (raise "range") ()))
                (defn copy ((s String) (other String) (start USize) (end USize)) String
                  (validate {owner} start end)
                  (let ((out (the (Buffer U8) (make-zeroed-buffer (- end start)))))
                    (loop ((i start))
                      (if ({guard} i end)
                          (begin (buffer-set! out (- i {origin}) (string-byte-at s i))
                                 (recur (+ i {step}usize)))
                          (bytes->string out)))))
            "#);
            assert_eq!(accesses(&optimized(&src)), expected, "{src}");
        }
    }

    #[test]
    fn relative_output_counter_must_cover_exactly_the_input_window() {
        for (start, step, size, guard, expected) in [
            (0, 1, "(- end start)", "<", [0, 1, 0, 1]),
            (0, 1, "(- end start)", "!=", [0, 1, 0, 1]),
            (1, 1, "(- end start)", "<", [0, 1, 1, 0]),
            (0, 2, "(- end start)", "<", [0, 1, 1, 0]),
            (0, 1, "(- end 1usize)", "<", [0, 1, 1, 0]),
        ] {
            let src = format!(r#"
                (defn copy ((s String) (start USize) (end USize)) (Buffer U8)
                  (if (or (> start end) (> end (string-byte-len s))) (raise "bounds") ())
                  (let ((out (the (Buffer U8) (make-zeroed-buffer {size}))))
                    (loop ((i start) (j {start}usize))
                      (if ({guard} i end)
                          (begin (buffer-set! out j (string-byte-at s i))
                                 (recur (+ i 1usize) (+ j {step}usize))) out))))
            "#);
            assert_eq!(accesses(&optimized(&src)), expected, "{src}");
        }
    }

    #[test]
    fn paired_reads_and_writes_require_even_span_and_synchronized_inductions() {
        for (parity, guard, size, next, expected) in [
            ("(!= (% n 2usize) 0usize)", "<", "(/ n 2usize)", 1, [0, 2, 0, 1]),
            ("(!= (bit-and n 1usize) 0usize)", "!=", "(shr n 1u32)", 1, [0, 2, 0, 1]),
            ("(= (% n 2usize) 0usize)", "<", "(/ n 2usize)", 1, [1, 1, 1, 0]),
            ("(!= (% end 2usize) 0usize)", "<", "(/ n 2usize)", 1, [1, 1, 1, 0]),
            ("false", "!=", "(/ n 2usize)", 1, [2, 0, 1, 0]),
            ("(!= (% n 2usize) 0usize)", "<", "(/ n 4usize)", 1, [0, 2, 1, 0]),
            ("(!= (% n 2usize) 0usize)", "<", "(/ n 2usize)", 2, [0, 2, 1, 0]),
        ] {
            let src = format!(r#"
                (defn pairs ((s String) (start USize) (end USize)) (Buffer U8)
                  (if (or (> start end) (> end (string-byte-len s))) (raise "range") ())
                  (let ((n (- end start)))
                    (if {parity} (raise "parity")
                        (let ((out (the (Buffer U8) (make-zeroed-buffer {size}))))
                          (loop ((i start) (dst 0usize))
                            (if ({guard} i end)
                                (let ((a (string-byte-at s i)) (b (string-byte-at s (+ i 1usize))))
                                  (buffer-set! out dst (bit-or a b))
                                  (recur (+ i 2usize) (+ dst {next}usize))) out))))))
            "#);
            assert_eq!(accesses(&optimized(&src)), expected, "{src}");
        }
    }

    #[test]
    fn changing_stop_and_nested_counters_do_not_prove_a_trip_count() {
        let changing = optimized(r#"
            (defn fill ((n USize)) (Buffer U8)
              (let ((out (make-buffer n 0u8)))
                (loop ((i 0usize) (stop n))
                  (if (!= i stop)
                      (begin (buffer-set! out i 1u8) (recur (+ i 1usize) (- stop 1usize))) out))))
        "#);
        assert_eq!(accesses(&changing), [0, 0, 1, 0]);
        let bypass = optimized(r#"
            (defn fill ((start USize) (end USize)) (Buffer U8)
              (let ((out (make-buffer (- end start) 0u8)))
                (loop ((i start))
                  (if (= i start) (recur (+ i 1usize))
                      (if (< i end)
                          (begin (buffer-set! out (- i start) 1u8) (recur (+ i 1usize))) out)))))
        "#);
        assert_eq!(accesses(&bypass), [0, 0, 1, 0]);
        let nested = optimized(r#"
            (defn fill ((n USize) (m USize)) (Buffer U8)
              (if (!= (% n 2usize) 0usize) (raise "odd") ())
              (let ((out (make-buffer (/ n 2usize) 0u8)))
                (loop ((i 0usize))
                  (if (< i n)
                      (begin
                        (loop ((dst 0usize))
                          (if (< dst m)
                              (begin (buffer-set! out dst 1u8) (recur (+ dst 1usize))) ()))
                        (recur (+ i 2usize))) out))))
        "#);
        assert_eq!(accesses(&nested), [0, 0, 1, 0]);
    }

    #[test]
    fn fresh_buffers_keep_reference_traps_and_recompute_pointers_after_gc() {
        let optional = optimized(r#"
            (defn first-byte ((fallback String) &optional (s String fallback)) U8
              (if (< 0usize (string-byte-len s)) (string-byte-at s 0usize) 0u8))
        "#);
        assert_eq!(accesses(&optional), [1, 0, 0, 0]);
        let refs = optimized(r#"
            (defn read-slot ((n USize) (i USize)) String
              (let ((b (the (Buffer String) (make-zeroed-buffer n))))
                (if (< i n) (buffer-ref b i) "empty")))
        "#);
        assert_eq!(accesses(&refs), [1, 0, 0, 0]);
        assert!(refs.effects.contains(Effect::Raise));
        let f = optimized(r#"
            (defn fill ((n USize)) (Buffer U8)
              (let ((out (make-buffer n 0u8)))
                (loop ((i 0usize))
                  (if (< i n)
                      (let ((b (buffer-ref out i)))
                        (gc-collect!)
                        (buffer-set! out i (+ b 1u8))
                        (recur (+ i 1usize))) out))))
        "#);
        assert_eq!(accesses(&f), [0, 1, 0, 1]);
        for block in &f.blocks {
            let mut live = None;
            for i in &block.insts {
                match i.op {
                    InstOp::SliceDataPtr { .. } => live = Some(i.result),
                    InstOp::UncheckedLoad { base_ptr, .. } | InstOp::UncheckedStore { base_ptr, .. } => {
                        assert_eq!(live, Some(base_ptr));
                    }
                    _ if !i.effect.is_safepoint_free() => live = None,
                    _ => {}
                }
            }
        }
    }
}
