use super::*;

#[derive(Clone, Copy, Eq, PartialEq, Hash)]
struct Slot {
    owner: ValueId,
    index: usize,
}

enum Access {
    Read(Slot),
    Write(Slot, ValueId),
}

fn access(inst: &SsaInst) -> Option<Access> {
    match &inst.op {
        InstOp::LoadField { obj, offset, ty }
            if offset.is_multiple_of(8) && ty == &inst.ty && inst.effect == EffectSet::READ =>
        {
            Some(Access::Read(Slot {
                owner: *obj,
                index: *offset as usize / 8,
            }))
        }
        InstOp::StoreField {
            obj, offset, value, ..
        } if offset.is_multiple_of(8)
            && inst.ty == Type::Unit
            && inst.effect == EffectSet::WRITE =>
        {
            Some(Access::Write(
                Slot {
                    owner: *obj,
                    index: *offset as usize / 8,
                },
                *value,
            ))
        }
        InstOp::Intrinsic {
            op: Intrinsic::CellGet,
            args,
        } if inst.effect == EffectSet::READ => {
            let &[obj] = args.as_slice() else { return None };
            Some(Access::Read(Slot {
                owner: obj,
                index: 0,
            }))
        }
        InstOp::Intrinsic {
            op: Intrinsic::CellSet,
            args,
        } if inst.ty == Type::Unit && inst.effect == EffectSet::WRITE => {
            let &[obj, value] = args.as_slice() else {
                return None;
            };
            Some(Access::Write(
                Slot {
                    owner: obj,
                    index: 0,
                },
                value,
            ))
        }
        _ => None,
    }
}

fn initial(inst: &SsaInst) -> Option<&[ValueId]> {
    if inst.effect != EffectSet::ALLOC {
        return None;
    }
    match &inst.op {
        InstOp::Intrinsic {
            op: Intrinsic::CellNew,
            args,
        } if args.len() == 1 => Some(args),
        InstOp::AllocRecord { fields, .. } => Some(fields),
        _ => None,
    }
}

fn candidates(func: &SsaFunction) -> Vec<bool> {
    let mut defs = vec![None; func.next_value as usize];
    let mut types = vec![None; defs.len()];
    let mut eligible = vec![false; defs.len()];
    for (v, ty) in &func.params {
        types[v.0 as usize] = Some(ty);
    }
    for block in &func.blocks {
        for (v, ty) in &block.params {
            types[v.0 as usize] = Some(ty);
        }
        for inst in &block.insts {
            let i = inst.result.0 as usize;
            if !inst.effect.allows_native_entry() {
                return Vec::new();
            }
            types[i] = Some(&inst.ty);
            defs[i] = initial(inst);
            match inst.op {
                InstOp::Intrinsic {
                    op: Intrinsic::CellNew,
                    ..
                } => eligible[i] = true,
                InstOp::StoreField { obj, .. } => eligible[obj.0 as usize] = true,
                _ => {}
            }
        }
    }
    for (flag, fields) in eligible.iter_mut().zip(&defs) {
        *flag &= fields.is_some();
    }
    let compatible = |slot: Slot, ty| {
        defs[slot.owner.0 as usize]
            .and_then(|xs| xs.get(slot.index))
            .is_some_and(|v| types[v.0 as usize] == ty)
    };
    for block in &func.blocks {
        for inst in &block.insts {
            match access(inst) {
                Some(Access::Read(slot)) => {
                    eligible[slot.owner.0 as usize] &= compatible(slot, Some(&inst.ty))
                }
                Some(Access::Write(slot, v)) => {
                    eligible[slot.owner.0 as usize] &= compatible(slot, types[v.0 as usize]);
                    eligible[v.0 as usize] = false;
                }
                None => visit_inst_operands(&inst.op, |v| eligible[v.0 as usize] = false),
            }
        }
        visit_term_operands(&block.term, |v| eligible[v.0 as usize] = false);
    }
    eligible
}

#[derive(Default)]
struct Flow {
    last: HashMap<(BlockId, Slot), ValueId>,
    incoming: HashMap<(BlockId, Slot), ValueId>,
    joins: Vec<(BlockId, Slot, usize)>,
    path: Vec<BlockId>,
}

impl Flow {
    fn entry(
        &mut self,
        func: &mut SsaFunction,
        preds: &[Vec<BlockId>],
        mut b: BlockId,
        slot: Slot,
        read: usize,
    ) -> ValueId {
        let value = loop {
            if let Some(&known) = self.incoming.get(&(b, slot)) {
                break known;
            }
            self.path.push(b);
            let sources = &preds[b.0 as usize];
            if let &[source] = sources.as_slice() {
                if let Some(&v) = self.last.get(&(source, slot)) {
                    break v;
                }
                b = source;
            } else {
                debug_assert!(sources.len() > 1);
                let v = func.fresh_value();
                self.joins.push((b, slot, read));
                break v;
            }
        };
        for block in self.path.drain(..) {
            self.incoming.insert((block, slot), value);
        }
        value
    }
}

pub(super) fn locals(func: &mut SsaFunction, report: &mut OptReport) {
    if !func.effects.allows_native_entry()
        || !func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.op,
                InstOp::StoreField { .. }
                    | InstOp::Intrinsic {
                        op: Intrinsic::CellNew,
                        ..
                    }
            )
        })
    {
        return;
    }
    let eligible = candidates(func);
    if !eligible.contains(&true) || func.rpo().len() != func.blocks.len() {
        return;
    }
    let mut flow = Flow::default();
    let mut reads = Vec::new();
    let mut unchanged = HashMap::new();
    for block in &mut func.blocks {
        let b = block.id;
        let mut pos = 0;
        block.insts.retain_mut(|inst| {
            if eligible[inst.result.0 as usize] {
                for (index, &v) in initial(inst).unwrap().iter().enumerate() {
                    let slot = Slot {
                        owner: inst.result,
                        index,
                    };
                    unchanged.entry(slot).or_insert(Some(v));
                    flow.last.insert((b, slot), v);
                }
                report.stack_allocs_promoted += 1;
                return false;
            }
            match access(inst) {
                Some(Access::Write(slot, v)) if eligible[slot.owner.0 as usize] => {
                    unchanged.insert(slot, None);
                    flow.last.insert((b, slot), v);
                    inst.op = InstOp::Const(SsaConst::Unit);
                    inst.effect = EffectSet::PURE;
                }
                Some(Access::Read(slot)) if eligible[slot.owner.0 as usize] => {
                    if let Some(&v) = flow.last.get(&(b, slot)) {
                        inst.op = InstOp::Copy(v);
                    } else {
                        reads.push((b, pos, slot));
                    }
                    inst.effect = EffectSet::PURE;
                    report.sra_loads_forwarded += 1;
                }
                _ => {}
            }
            pos += 1;
            true
        });
    }
    if reads.is_empty() {
        return;
    }
    let mut preds = None;
    for (read, &(b, pos, slot)) in reads.iter().enumerate() {
        let v = if let Some(v) = unchanged[&slot] {
            v
        } else {
            let preds = preds.get_or_insert_with(|| func.predecessors());
            flow.entry(func, preds, b, slot, read)
        };
        func.block_mut(b).insts[pos].op = InstOp::Copy(v);
    }
    let Some(preds) = preds else { return };
    let mut next = 0;
    while next < flow.joins.len() {
        let (target, slot, read) = flow.joins[next];
        let param = flow.incoming[&(target, slot)];
        let (source, pos, _) = reads[read];
        let ty = func.block(source).insts[pos].ty.clone();
        func.block_mut(target).params.push((param, ty));
        next += 1;
        for &b in &preds[target.0 as usize] {
            let v = if let Some(&v) = flow.last.get(&(b, slot)) {
                v
            } else {
                flow.entry(func, &preds, b, slot, read)
            };
            visit_edges_mut(&mut func.block_mut(b).term, |dest, args| {
                if dest == target {
                    args.push(v);
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::tests::lower_for_test;

    #[test]
    fn scalar_loop_state_needs_no_heap_or_memory_effects() {
        let (mut module, _) = lower_for_test(
            r#"
            (record State (mut value I64) (bias I64))
            (defn compute ((n I64) (seed I64)) I64
              (let ((state (make-State seed 7)) (prior (cell 1)))
                (loop ((i 0))
                  (if (< i n)
                      (let ((prev (State-value state)))
                        (if (< prev 0)
                            (set-State-value! state (- (cell-get prior) prev))
                            (set-State-value! state (+ (cell-get prior) prev)))
                        (cell-set! prior prev)
                        (recur (+ i 1)))
                      (+ (State-bias state) (+ (State-value state) (cell-get prior)))))))
        "#,
        );
        optimize_ssa_module(&mut module, &OptConfig::default());
        let f = &module.functions[0];
        assert!(f.effects.is_pure(), "{f:#?}");
        assert!(f.blocks.iter().any(|b| b.params.len() >= 3));
        assert!(!f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(
            i.op,
            InstOp::AllocRecord { .. }
                | InstOp::LoadField { .. }
                | InstOp::StoreField { .. }
                | InstOp::Intrinsic {
                    op: Intrinsic::CellNew | Intrinsic::CellSet | Intrinsic::CellGet,
                    ..
                }
        )));
    }

    #[test]
    fn merged_record_projections_share_the_branch_condition() {
        let (mut module, _) = lower_for_test(
            r#"
            (record Pair (a I64) (b I64))
            (defn choose ((ok Bool) (x I64) (y I64)) I64
              (let ((p (if ok (make-Pair x y) (make-Pair y x))))
                (- (Pair-a p) (Pair-b p))))
        "#,
        );
        optimize_ssa_module(&mut module, &OptConfig::default());
        let f = &module.functions[0];
        assert!(f.effects.is_pure());
        assert!(
            !f.blocks
                .iter()
                .any(|b| matches!(b.term, Terminator::Branch { .. }))
        );
        let choices: Vec<_> = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match i.op {
                InstOp::Select {
                    cond,
                    then_val,
                    else_val,
                } => Some((cond, then_val, else_val)),
                _ => None,
            })
            .collect();
        let (ok, x, y) = (f.params[0].0, f.params[1].0, f.params[2].0);
        assert!(choices.contains(&(ok, x, y)) && choices.contains(&(ok, y, x)));
    }
}
