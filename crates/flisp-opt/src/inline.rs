use flisp_common::{InlineFrameId, OriginId, OriginTable};
use flisp_ir::{
    BasicBlock, BlockId, EntryConvention, FuncId, InstOp, SsaFunction, SsaInst, SsaModule,
    Terminator, ValueId,
};
use std::collections::HashMap;

/// Bounded bottom-up SSA inlining for small, nonrecursive typed callees.
/// Tail sites inherit the original return path instead of adding a frame.
pub fn inline_ssa_module(module: &mut SsaModule, max_callee_insts: usize) -> usize {
    inline_ssa_with_origins(module, max_callee_insts, None)
}

pub(crate) fn inline_ssa_with_origins(
    module: &mut SsaModule,
    max_callee_insts: usize,
    mut origins: Option<&mut OriginTable>,
) -> usize {
    let n = module.functions.len();
    if n == 0 {
        return 0;
    }

    // 1. Identify directly or mutually recursive functions (skip as inline callees)
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (fi, func) in module.functions.iter().enumerate() {
        if !func.has_body() {
            continue;
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let InstOp::CallDirect { func: target, .. } = inst.op {
                    let ti = target.0 as usize;
                    if module.functions.get(ti).is_some_and(SsaFunction::has_body) {
                        adj[fi].push(ti);
                    }
                }
            }
            if let Terminator::TailCallDirect { func: target, .. } = bb.term {
                let ti = target.0 as usize;
                if module.functions.get(ti).is_some_and(SsaFunction::has_body) {
                    adj[fi].push(ti);
                }
            }
        }
    }

    if adj.iter().all(Vec::is_empty) {
        return 0;
    }
    let mut candidate = vec![false; n];
    for &callee in adj.iter().flatten() {
        candidate[callee] = true;
    }
    flisp_common::graph::for_each_component(&adj, |members| {
        if members.len() > 1 || adj[members[0]].contains(&members[0]) {
            for &member in members {
                candidate[member] = false;
            }
        }
    });

    let func_ret_tys: Vec<flisp_ir::Type> = module.functions.iter().map(|f| f.ret_ty.clone()).collect();
    const MIN_INLINE_COST: usize = 8;
    let mut total_inlined = 0usize;
    // Run up to 2 rounds so bottom-up transitive inlining catches A -> B -> C
    for _round in 0..2 {
        let mut round_inlined = 0usize;
        let costs: Vec<_> = module.functions.iter().enumerate().map(|(ti, callee)| {
            if !candidate[ti] || callee.entry_conv != EntryConvention::TypedNative
                || !callee.effects.allows_native_entry() || callee.blocks.len() > 8
            {
                return None;
            }
            let mut instructions = callee.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
            if instructions > max_callee_insts {
                return None;
            }
            if callee.blocks.len() > 1 && callee.effects.contains(flisp_common::Effect::Alloc) {
                for inst in callee.blocks.iter().flat_map(|b| &b.insts) {
                    if matches!(inst.op, InstOp::Intrinsic {
                        op: flisp_ir::Intrinsic::SliceCopy | flisp_ir::Intrinsic::SliceFill, ..
                    }) {
                        instructions += MIN_INLINE_COST - 1;
                        if instructions > max_callee_insts { return None; }
                    }
                }
            }
            let string_scan = callee.params.len() <= 2 && matches!(callee.ret_ty, flisp_ir::Type::Int(_))
                && matches!(callee.params.first(), Some((_, flisp_ir::Type::String)))
                && callee.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op, InstOp::SliceDataPtr { slice, .. }
                    if slice == callee.params[0].0));
            let avoid_loop = string_scan || callee.params.iter().any(|(_, t)| matches!(t, flisp_ir::Type::Slice(_) | flisp_ir::Type::ReadSlice(_)))
                || (callee.effects.contains(flisp_common::Effect::Alloc) && !checked_writer(callee));
            if avoid_loop && callee.blocks.len() > 1
                && !flisp_ir::find_natural_loops(callee, &flisp_ir::DomTree::compute(callee)).is_empty()
            {
                return None;
            }
            Some((instructions + callee.blocks.len()).max(MIN_INLINE_COST))
        }).collect();

        if costs.iter().all(Option::is_none) {
            break;
        }
        let snapshots: Vec<_> = module.functions.iter().zip(&costs)
            .map(|(f, cost)| cost.map(|_| f.clone())).collect();
        for fi in 0..n {
            if !module.functions[fi].has_body() {
                continue;
            }
            let mut remaining = max_callee_insts.saturating_mul(8);
            while remaining >= MIN_INLINE_COST {
                let call_site = find_inline_candidate(&module.functions[fi], &snapshots, &costs, remaining, fi);
                let Some((bb_idx, inst_idx, target_fid)) = call_site else {
                    break;
                };
                let callee = snapshots[target_fid.0 as usize].as_ref().expect("eligible callee has a body");
                inline_at_site(
                    &mut module.functions[fi],
                    bb_idx,
                    inst_idx,
                    callee,
                    &func_ret_tys,
                    origins.as_deref_mut(),
                );
                remaining -= costs[target_fid.0 as usize].unwrap();
                round_inlined += 1;
                total_inlined += 1;
            }
        }
        if round_inlined == 0 {
            break;
        }
    }
    total_inlined
}

fn checked_writer(func: &SsaFunction) -> bool {
    let mut writes = false;
    for block in &func.blocks {
        if matches!(block.term, Terminator::TailCallDirect { .. } | Terminator::TailCallIndirect { .. }) {
            return false;
        }
        for inst in &block.insts {
            match inst.op {
                InstOp::CheckedStore { .. } | InstOp::UncheckedStore { .. } => writes = true,
                InstOp::Intrinsic { op: flisp_ir::Intrinsic::StrByteAt, .. } => {}
                _ if inst.effect.contains(flisp_common::Effect::Alloc) => return false,
                _ => {}
            }
        }
    }
    writes
}

fn find_inline_candidate(
    caller: &SsaFunction,
    snapshots: &[Option<SsaFunction>],
    costs: &[Option<usize>],
    remaining: usize,
    caller_idx: usize,
) -> Option<(usize, Option<usize>, FuncId)> {
    let eligible = |fid: FuncId, argc| {
        let ti = fid.0 as usize;
        if ti == caller_idx || !matches!(costs.get(ti), Some(Some(cost)) if *cost <= remaining) {
            return false;
        }
        snapshots[ti].as_ref().is_some_and(|c| c.params.len() == argc)
    };
    for (bi, bb) in caller.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let InstOp::CallDirect { func, args } = &inst.op {
                if eligible(*func, args.len()) {
                    return Some((bi, Some(ii), *func));
                }
            }
        }
        if let Terminator::TailCallDirect { func, args, .. } = &bb.term {
            if eligible(*func, args.len()) {
                return Some((bi, None, *func));
            }
        }
    }
    None
}

/// Rebases any already-inlined children of a callee onto this new invocation.
struct InlineOrigins<'a> {
    table: &'a mut OriginTable,
    invocation: InlineFrameId,
    rebased: HashMap<InlineFrameId, InlineFrameId>,
}

impl InlineOrigins<'_> {
    fn clone_origin(&mut self, origin: OriginId) -> OriginId {
        let frame = match self.table.inline_parts(origin) {
            Some((_, frame)) => self.rebase_frame(frame),
            None => self.invocation,
        };
        self.table.push_inlined(origin, frame)
    }

    fn rebase_frame(&mut self, old: InlineFrameId) -> InlineFrameId {
        if let Some(&frame) = self.rebased.get(&old) {
            return frame;
        }
        let frame = self.table.inline_frame(old);
        let function = frame.function.clone();
        let call = self.clone_origin(frame.call);
        let new = self.table.push_inline_frame(function, call);
        self.rebased.insert(old, new);
        new
    }
}

/// Splice the callee into the caller, keeping tail calls in tail position.
pub(crate) fn inline_at_site(
    caller: &mut SsaFunction,
    bb_idx: usize,
    inst_idx: Option<usize>,
    callee: &SsaFunction,
    func_ret_tys: &[flisp_ir::Type],
    origins: Option<&mut OriginTable>,
) {
    let mut provenance = origins.map(|table| {
        let bb = &caller.blocks[bb_idx];
        let call = match inst_idx {
            Some(i) => bb.insts[i].origin,
            None => match &bb.term {
                Terminator::TailCallDirect { origin, .. } => *origin,
                _ => unreachable!("tail inline site"),
            },
        };
        let invocation = table.push_inline_frame(callee.name.clone(), call);
        InlineOrigins {
            table,
            invocation,
            rebased: HashMap::new(),
        }
    });
    let mut clone_origin = |origin| {
        provenance
            .as_mut()
            .map_or(origin, |debug| debug.clone_origin(origin))
    };
    let (call_args, continuation) = if let Some(inst_idx) = inst_idx {
        let cont = BlockId(caller.blocks.len() as u32);
        let bb = &mut caller.blocks[bb_idx];
        let insts = bb.insts.split_off(inst_idx + 1);
        let call = bb.insts.pop().expect("inline site has a call");
        let InstOp::CallDirect { args, .. } = call.op else { unreachable!("direct inline site") };
        let term = std::mem::replace(&mut bb.term, Terminator::Unreachable);
        caller.blocks.push(BasicBlock {
            id: cont,
            params: vec![(call.result, call.ty)],
            insts,
            term,
        });
        (args, Some(cont))
    } else {
        let term = std::mem::replace(&mut caller.blocks[bb_idx].term, Terminator::Unreachable);
        let Terminator::TailCallDirect { args, .. } = term else { unreachable!("tail inline site") };
        (args, None)
    };

    // 2. Allocate fresh BlockIds for every reachable block in `callee`
    let callee_rpo = callee.rpo();
    let mut bb_map: HashMap<BlockId, BlockId> = HashMap::new();
    for &cb in &callee_rpo {
        let new_id = BlockId(caller.blocks.len() as u32);
        bb_map.insert(cb, new_id);
        caller.blocks.push(BasicBlock {
            id: new_id,
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
    }

    // 3. Allocate fresh ValueIds for all callee values; map callee params -> call_args!
    let mut val_map = vec![None; callee.next_value as usize];
    let mut callee_val_tys = HashMap::new();
    let needs_indirect_types = continuation.is_some()
        && callee.blocks.iter().any(|bb| matches!(bb.term, Terminator::TailCallIndirect { .. }));
    let mut bind = |v: ValueId, ty: &flisp_ir::Type, mapped: ValueId| {
        val_map[v.0 as usize] = Some(mapped);
        if needs_indirect_types && let flisp_ir::Type::Fn { ret, .. } = ty {
            callee_val_tys.insert(v, (**ret).clone());
        }
    };
    for ((cp, ty), &arg) in callee.params.iter().zip(&call_args) {
        bind(*cp, ty, arg);
    }
    for &cb in &callee_rpo {
        let cbb = callee.block(cb);
        for (bp, ty) in &cbb.params {
            bind(*bp, ty, caller.fresh_value());
        }
        for inst in &cbb.insts {
            bind(inst.result, &inst.ty, caller.fresh_value());
        }
    }
    let map_v = |v: ValueId, vm: &[Option<ValueId>]| vm[v.0 as usize].unwrap();

    // 4. Populate cloned callee blocks
    for &cb in &callee_rpo {
        let cbb = callee.block(cb);
        let new_bid = bb_map[&cb];
        let new_params: Vec<(ValueId, flisp_ir::Type)> = cbb
            .params
            .iter()
            .map(|(v, t)| (map_v(*v, &val_map), t.clone()))
            .collect();
        let new_insts: Vec<SsaInst> = cbb
            .insts
            .iter()
            .map(|inst| SsaInst {
                result: map_v(inst.result, &val_map),
                ty: inst.ty.clone(),
                op: remap_op(&inst.op, &val_map),
                effect: inst.effect,
                origin: clone_origin(inst.origin),
            })
            .collect();
        let new_term = match &cbb.term {
            Terminator::Return(rv) => {
                let value = map_v(*rv, &val_map);
                match continuation {
                    Some(target) => Terminator::Jump { target, args: vec![value] },
                    None => Terminator::Return(value),
                }
            }
            Terminator::Jump { target, args } => Terminator::Jump {
                target: bb_map[target],
                args: args.iter().map(|v| map_v(*v, &val_map)).collect(),
            },
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => Terminator::Branch {
                cond: map_v(*cond, &val_map),
                then_bb: bb_map[then_bb],
                then_args: then_args.iter().map(|v| map_v(*v, &val_map)).collect(),
                else_bb: bb_map[else_bb],
                else_args: else_args.iter().map(|v| map_v(*v, &val_map)).collect(),
            },
            Terminator::Switch {
                scrutinee,
                cases,
                default,
            } => Terminator::Switch {
                scrutinee: map_v(*scrutinee, &val_map),
                cases: cases
                    .iter()
                    .map(|(tag, tb, a)| {
                        (*tag, bb_map[tb], a.iter().map(|v| map_v(*v, &val_map)).collect())
                    })
                    .collect(),
                default: (
                    bb_map[&default.0],
                    default.1.iter().map(|v| map_v(*v, &val_map)).collect(),
                ),
            },
            Terminator::Raise(v) => Terminator::Raise(map_v(*v, &val_map)),
            Terminator::TailCallDirect { func, args, origin } if continuation.is_none() => Terminator::TailCallDirect {
                func: *func,
                args: args.iter().map(|v| map_v(*v, &val_map)).collect(),
                origin: clone_origin(*origin),
            },
            Terminator::TailCallIndirect { callee, args, origin } if continuation.is_none() => Terminator::TailCallIndirect {
                callee: map_v(*callee, &val_map),
                args: args.iter().map(|v| map_v(*v, &val_map)).collect(),
                origin: clone_origin(*origin),
            },
            Terminator::TailCallDirect { func, args, origin } => {
                // Non-tail call site inlined a callee that ended in tail call -> emit CallDirect + jump to cont_bb!
                let cont_bb_id = continuation.expect("non-tail inline site");
                let target_ret_ty = func_ret_tys
                    .get(func.0 as usize)
                    .cloned()
                    .unwrap_or_else(|| callee.ret_ty.clone());
                let tmp = caller.fresh_value();
                caller.blocks[new_bid.0 as usize].params = new_params;
                caller.blocks[new_bid.0 as usize].insts = new_insts;
                caller.blocks[new_bid.0 as usize].insts.push(SsaInst {
                    result: tmp,
                    ty: target_ret_ty.clone(),
                    op: InstOp::CallDirect {
                        func: *func,
                        args: args.iter().map(|v| map_v(*v, &val_map)).collect(),
                    },
                    effect: callee.effects,
                    origin: clone_origin(*origin),
                });
                caller.blocks[new_bid.0 as usize].term =
                    if target_ret_ty == flisp_ir::Type::Never || callee.ret_ty == flisp_ir::Type::Never {
                        Terminator::Unreachable
                    } else {
                        Terminator::Jump {
                            target: cont_bb_id,
                            args: vec![tmp],
                        }
                    };
                continue;
            }
            Terminator::TailCallIndirect { callee: cv, args, origin } => {
                let cont_bb_id = continuation.expect("non-tail inline site");
                let target_ret_ty = callee_val_tys.get(cv).cloned().unwrap_or_else(|| callee.ret_ty.clone());
                let tmp = caller.fresh_value();
                caller.blocks[new_bid.0 as usize].params = new_params;
                caller.blocks[new_bid.0 as usize].insts = new_insts;
                caller.blocks[new_bid.0 as usize].insts.push(SsaInst {
                    result: tmp,
                    ty: target_ret_ty.clone(),
                    op: InstOp::CallIndirect {
                        callee: map_v(*cv, &val_map),
                        args: args.iter().map(|v| map_v(*v, &val_map)).collect(),
                    },
                    effect: callee.effects,
                    origin: clone_origin(*origin),
                });
                caller.blocks[new_bid.0 as usize].term =
                    if target_ret_ty == flisp_ir::Type::Never || callee.ret_ty == flisp_ir::Type::Never {
                        Terminator::Unreachable
                    } else {
                        Terminator::Jump {
                            target: cont_bb_id,
                            args: vec![tmp],
                        }
                    };
                continue;
            }
            Terminator::Unreachable => Terminator::Unreachable,
        };
        let dst_bb = &mut caller.blocks[new_bid.0 as usize];
        dst_bb.params = new_params;
        dst_bb.insts = new_insts;
        dst_bb.term = new_term;
    }

    // 5. Wire caller's split block to jump directly into cloned callee entry!
    let cloned_entry = bb_map[&callee_rpo[0]];
    caller.blocks[bb_idx].term = Terminator::Jump {
        target: cloned_entry,
        args: Vec::new(),
    };
}

fn remap_op(op: &InstOp, vm: &[Option<ValueId>]) -> InstOp {
    let m = |v: &ValueId| vm[v.0 as usize].unwrap();
    match op {
        InstOp::Const(c) => InstOp::Const(c.clone()),
        InstOp::Copy(v) => InstOp::Copy(m(v)),
        InstOp::Intrinsic { op, args } => InstOp::Intrinsic {
            op: *op,
            args: args.iter().map(m).collect(),
        },
        InstOp::CheckedLoad {
            slice,
            index,
            elem_ty,
        } => InstOp::CheckedLoad {
            slice: m(slice),
            index: m(index),
            elem_ty: elem_ty.clone(),
        },
        InstOp::UncheckedLoad {
            base_ptr,
            index,
            elem_stride,
            elem_ty,
        } => InstOp::UncheckedLoad {
            base_ptr: m(base_ptr),
            index: m(index),
            elem_stride: *elem_stride,
            elem_ty: elem_ty.clone(),
        },
        InstOp::CheckedStore {
            slice,
            index,
            value,
            elem_ty,
        } => InstOp::CheckedStore {
            slice: m(slice),
            index: m(index),
            value: m(value),
            elem_ty: elem_ty.clone(),
        },
        InstOp::UncheckedStore {
            base_ptr,
            index,
            value,
            elem_stride,
            elem_ty,
        } => InstOp::UncheckedStore {
            base_ptr: m(base_ptr),
            index: m(index),
            value: m(value),
            elem_stride: *elem_stride,
            elem_ty: elem_ty.clone(),
        },
        InstOp::SliceDataPtr { slice, elem_stride } => InstOp::SliceDataPtr {
            slice: m(slice),
            elem_stride: *elem_stride,
        },
        InstOp::SliceLen(v) => InstOp::SliceLen(m(v)),
        InstOp::AllocRecord {
            type_id,
            desc_id,
            fields,
        } => InstOp::AllocRecord {
            type_id: *type_id,
            desc_id: *desc_id,
            fields: fields.iter().map(m).collect(),
        },
        InstOp::AllocSum {
            type_id,
            desc_id,
            tag,
            fields,
        } => InstOp::AllocSum {
            type_id: *type_id,
            desc_id: *desc_id,
            tag: *tag,
            fields: fields.iter().map(m).collect(),
        },
        InstOp::LoadField { obj, offset, ty } => InstOp::LoadField {
            obj: m(obj),
            offset: *offset,
            ty: ty.clone(),
        },
        InstOp::StoreField {
            obj,
            offset,
            value,
            needs_write_barrier,
        } => InstOp::StoreField {
            obj: m(obj),
            offset: *offset,
            value: m(value),
            needs_write_barrier: *needs_write_barrier,
        },
        InstOp::LoadTag(v) => InstOp::LoadTag(m(v)),
        InstOp::LoadVariantField { obj, index, ty } => InstOp::LoadVariantField {
            obj: m(obj),
            index: *index,
            ty: ty.clone(),
        },
        InstOp::MakeClosure { func, captures } => InstOp::MakeClosure {
            func: *func,
            captures: captures.iter().map(m).collect(),
        },
        InstOp::LoadCapture { env_ptr, index } => InstOp::LoadCapture {
            env_ptr: m(env_ptr),
            index: *index,
        },
        InstOp::PatchClosureCapture {
            closure,
            index,
            value,
        } => InstOp::PatchClosureCapture {
            closure: m(closure),
            index: *index,
            value: m(value),
        },
        InstOp::CallDirect { func, args } => InstOp::CallDirect {
            func: *func,
            args: args.iter().map(m).collect(),
        },
        InstOp::CallIndirect { callee, args } => InstOp::CallIndirect {
            callee: m(callee),
            args: args.iter().map(m).collect(),
        },
        InstOp::Box {
            value,
            desc_id,
        } => InstOp::Box {
            value: m(value),
            desc_id: *desc_id,
        },
        InstOp::Expect {
            value,
            desc_id,
        } => InstOp::Expect {
            value: m(value),
            desc_id: *desc_id,
        },
        InstOp::TryCast {
            value,
            target_ty,
        } => InstOp::TryCast {
            value: m(value),
            target_ty: target_ty.clone(),
        },
        InstOp::TryCatch {
            body_closure,
            handler_closure,
            error_type,
        } => InstOp::TryCatch {
            body_closure: m(body_closure),
            handler_closure: m(handler_closure),
            error_type: error_type.clone(),
        },
        InstOp::WithDelimiter { body_closure } => InstOp::WithDelimiter {
            body_closure: m(body_closure),
        },
        InstOp::CallCC { receiver_closure } => InstOp::CallCC {
            receiver_closure: m(receiver_closure),
        },
        InstOp::PushExtent {
            enter,
            exit,
            protected,
        } => InstOp::PushExtent {
            enter: m(enter),
            exit: m(exit),
            protected: *protected,
        },
        InstOp::PopExtent => InstOp::PopExtent,
        InstOp::EnterScratch { elem_stride, len } => InstOp::EnterScratch {
            elem_stride: *elem_stride,
            len: m(len),
        },
        InstOp::ExitScratch => InstOp::ExitScratch,
        InstOp::MakeVau {
            func,
            captures,
            syntax_param_count,
        } => InstOp::MakeVau {
            func: *func,
            captures: captures.iter().map(m).collect(),
            syntax_param_count: *syntax_param_count,
        },
        InstOp::CaptureEnv { entries } => InstOp::CaptureEnv {
            entries: entries
                .iter()
                .map(|(bid, sym, ty, v)| (*bid, *sym, ty.clone(), m(v)))
                .collect(),
        },
        InstOp::Operate {
            operative,
            env,
            operands,
        } => InstOp::Operate {
            operative: m(operative),
            env: m(env),
            operands: operands.clone(),
        },
        InstOp::Select {
            cond,
            then_val,
            else_val,
        } => InstOp::Select {
            cond: m(cond),
            then_val: m(then_val),
            else_val: m(else_val),
        },
        InstOp::LoadGlobal(b) => InstOp::LoadGlobal(*b),
        InstOp::StoreGlobal(b, v) => InstOp::StoreGlobal(*b, m(v)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flisp_common::{EffectSet, FileId, Span, SymbolId};
    use flisp_ir::{BindingId, SsaConst, Type};

    fn function(id: u32, name: &str, insts: Vec<SsaInst>, term: Terminator) -> SsaFunction {
        SsaFunction {
            id: FuncId(id),
            binding_id: BindingId(id),
            name: name.into(),
            params: Vec::new(),
            param_names: Vec::new(),
            ret_ty: Type::Unit,
            effects: EffectSet::PURE,
            entry_conv: EntryConvention::TypedNative,
            next_value: insts.len() as u32,
            blocks: vec![BasicBlock { id: BlockId(0), params: Vec::new(), insts, term }],
            is_exported: false,
            is_closure_fn: false,
            optional_payload_params: Vec::new(),
            vectorizable_loops: Vec::new(),
            vector_idioms: Vec::new(),
        }
    }

    fn inst(result: u32, origin: OriginId, op: InstOp) -> SsaInst {
        SsaInst { result: ValueId(result), ty: Type::Unit, op, effect: EffectSet::PURE, origin }
    }

    fn tail(func: FuncId, origin: OriginId) -> Terminator {
        Terminator::TailCallDirect { func, args: Vec::new(), origin }
    }

    #[test]
    fn nested_inline_calls_share_frames_and_keep_macro_and_tail_locations() {
        let span = |start| Span::new(FileId(0), start, start + 1);
        let mut origins = OriginTable::new();
        let outer_call = origins.push_source(span(10));
        let middle_call = origins.push_source(span(20));
        let macro_leaf = origins.push_expanded(span(30), span(40), SymbolId(0), middle_call);
        let final_call = origins.push_source(span(50));
        let leaf = function(
            2,
            "leaf",
            vec![
                inst(0, macro_leaf, InstOp::Const(SsaConst::Unit)),
                inst(1, macro_leaf, InstOp::Const(SsaConst::Unit)),
            ],
            tail(FuncId(3), final_call),
        );
        let middle = function(1, "middle", Vec::new(), tail(leaf.id, middle_call));
        let outer = function(
            0,
            "outer",
            vec![inst(0, outer_call, InstOp::CallDirect { func: middle.id, args: Vec::new() })],
            Terminator::Return(ValueId(0)),
        );

        // Exercise both cloning an existing child and inlining at an already-inlined site.
        let ret_tys = [Type::Unit, Type::Unit, Type::Unit, Type::Unit];
        let mut bottom_up = outer.clone();
        let mut inlined_middle = middle.clone();
        inline_at_site(&mut inlined_middle, 0, None, &leaf, &ret_tys, Some(&mut origins));
        inline_at_site(&mut bottom_up, 0, Some(0), &inlined_middle, &ret_tys, Some(&mut origins));

        let mut top_down = outer;
        inline_at_site(&mut top_down, 0, Some(0), &middle, &ret_tys, Some(&mut origins));
        inline_at_site(&mut top_down, 2, Some(0), &leaf, &ret_tys, Some(&mut origins));

        let mut invocations = Vec::new();
        for caller in [&bottom_up, &top_down] {
            let block = caller.blocks.iter().find(|bb| bb.insts.len() == 3).unwrap();
            let mut stacks = Vec::new();
            for (inst, expected) in block.insts.iter().zip([span(30), span(30), span(50)]) {
                assert_eq!(origins.primary_span(inst.origin), expected);
                let mut frames = Vec::new();
                origins.visit_inline_frames(inst.origin, |id, frame| {
                    frames.push((id, frame.function.as_str(), origins.primary_span(frame.call)));
                });
                assert!(matches!(
                    frames.as_slice(),
                    [(_, "middle", outer), (_, "leaf", middle)]
                        if *outer == span(10) && *middle == span(20)
                ));
                stacks.push(frames);
            }
            assert_eq!(stacks[0], stacks[1]);
            assert_eq!(stacks[0], stacks[2]);
            assert_eq!(origins.chain(block.insts[0].origin), origins.chain(macro_leaf));
            assert!(matches!(block.insts[2].op, InstOp::CallDirect { func: FuncId(3), .. }));
            invocations.push(stacks[0][1].0);
        }
        assert_ne!(invocations[0], invocations[1]);
    }
}
