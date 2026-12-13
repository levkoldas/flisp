use crate::inline::inline_ssa_with_origins;
use flisp_common::{Effect, EffectSet, OriginId, OriginTable};
use flisp_ir::{
    BlockId, DomTree, EntryConvention, FloatWidth, InstOp, IntWidth, Intrinsic, LoopVectorIdiom,
    SsaConst, SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId, find_natural_loops,
    native_element_stride, type_is_gc_heap_ref, visit_inst_operands, visit_term_operands,
};
use std::collections::{HashMap, HashSet};

#[path = "dce.rs"]
mod dce;

#[derive(Clone, Debug)]
pub struct OptConfig {
    pub enable_inline: bool,
    pub max_inline_insts: usize,
    pub enable_sccp: bool,
    pub enable_cfg_if_convert: bool,
    pub enable_licm: bool,
    pub enable_bce: bool,
    pub enable_gvn_sra: bool,
    pub enable_escape: bool,
    pub enable_vectorize: bool,
    pub enable_dce: bool,
}

impl Default for OptConfig {
    fn default() -> Self {
        Self {
            enable_inline: true,
            max_inline_insts: 32,
            enable_sccp: true,
            enable_cfg_if_convert: true,
            enable_licm: true,
            enable_bce: true,
            enable_gvn_sra: true,
            enable_escape: true,
            enable_vectorize: true,
            enable_dce: true,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct OptReport {
    pub calls_inlined: usize,
    pub constants_folded: usize,
    pub diamonds_if_converted: usize,
    pub blocks_simplified: usize,
    pub insts_hoisted: usize,
    pub bounds_checks_eliminated: usize,
    pub gvn_eliminated: usize,
    pub sra_loads_forwarded: usize,
    pub stack_allocs_promoted: usize,
    pub write_barriers_elided: usize,
    pub vectorizable_loops: usize,
    pub vector_idioms_detected: usize,
    pub dead_insts_removed: usize,
}

/// Run the full fixed-point SSA optimization pipeline on an `SsaModule` (Section 6).
pub fn optimize_ssa_module(module: &mut SsaModule, config: &OptConfig) -> OptReport {
    optimize_ssa_with_origins(module, config, None)
}

pub fn optimize_ssa_with_origins(
    module: &mut SsaModule,
    config: &OptConfig,
    origins: Option<&mut OriginTable>,
) -> OptReport {
    let mut report = OptReport::default();
    if config.enable_escape {
        specialize_calls(module);
    }

    // Compute interprocedural effects BEFORE initial per-function passes so LICM and BCE
    // never hoist untraced interior pointers across GC-allocating callees (e.g. BigInt ops).
    refine_module_effects(module);

    // Pre-optimize callees once so inlining sees clean, compact bodies (e.g. if-converted `clamp-to-zero`!)
    for func in module.functions.iter_mut().filter(|f| f.has_body()) {
        run_func_passes(func, config, &mut report);
    }
    refine_module_effects(module);

    // Bottom-up SSA cross-function inlining
    if config.enable_inline {
        let inlined = inline_ssa_with_origins(module, config.max_inline_insts, origins);
        report.calls_inlined += inlined;
    }

    if config.enable_dce {
        dce::eliminate_dead_arguments(module, &mut report);
    }

    // Post-inline fixed-point optimization across all functions!
    for func in module.functions.iter_mut().filter(|f| f.has_body()) {
        for _round in 0..3 {
            let before = (
                report.constants_folded,
                report.diamonds_if_converted,
                report.blocks_simplified,
                report.insts_hoisted,
                report.bounds_checks_eliminated,
                report.gvn_eliminated,
                report.sra_loads_forwarded,
                report.dead_insts_removed,
            );
            run_func_passes(func, config, &mut report);
            let after = (
                report.constants_folded,
                report.diamonds_if_converted,
                report.blocks_simplified,
                report.insts_hoisted,
                report.bounds_checks_eliminated,
                report.gvn_eliminated,
                report.sra_loads_forwarded,
                report.dead_insts_removed,
            );
            if before == after {
                break;
            }
        }
        if config.enable_vectorize {
            pass_detect_vectorizable_loops(func, &mut report);
            pass_unroll_counted_loops(func, &mut report);
        }
    }
    // Interprocedural fixed-point effect refinement across the whole module (including self-recursion).
    refine_module_effects(module);
    report
}

fn specialize_calls(module: &mut SsaModule) {
    let mut allocations = vec![0usize; module.functions.len()];
    for f in &module.functions {
        for inst in f.blocks.iter().flat_map(|b| &b.insts) {
            if let InstOp::MakeClosure { func, .. } = inst.op {
                allocations[func.0 as usize] += 1;
            }
        }
    }
    for fi in 0..module.functions.len() {
        let caller = &module.functions[fi];
        let mut sites = HashMap::new();
        for inst in caller.blocks.iter().flat_map(|b| &b.insts) {
            match &inst.op {
                InstOp::MakeClosure { func, captures } if allocations[func.0 as usize] == 1
                    && module.functions[func.0 as usize].can_lift_captures(captures.len()) => {
                    sites.insert(inst.result, (*func, true));
                }
                InstOp::Const(SsaConst::FuncRef(func)) => {
                    sites.insert(inst.result, (*func, false));
                }
                _ => {}
            }
        }
        if sites.is_empty() { continue; }
        let mut escapes = |v| {
            if matches!(sites.get(&v), Some((_, true))) { sites.remove(&v); }
        };
        for block in &caller.blocks {
            for inst in &block.insts {
                match &inst.op {
                    InstOp::CallIndirect { args, .. } => args.iter().copied().for_each(&mut escapes),
                    op => visit_inst_operands(op, &mut escapes),
                }
            }
            match &block.term {
                Terminator::TailCallIndirect { args, .. } => args.iter().copied().for_each(&mut escapes),
                term => visit_term_operands(term, &mut escapes),
            }
        }
        if sites.is_empty() { continue; }
        let mut lifted = HashMap::new();
        for block in &mut module.functions[fi].blocks {
            block.insts.retain_mut(|inst| {
                if let InstOp::MakeClosure { captures, .. } = &mut inst.op && sites.contains_key(&inst.result) {
                    lifted.insert(inst.result, std::mem::take(captures));
                    return false;
                }
                true
            });
        }
        for (&site, captures) in &lifted {
            let (func, _) = sites[&site];
            let target = &mut module.functions[func.0 as usize];
            let env = target.params.remove(0).0;
            target.param_names.remove(0);
            for slot in &mut target.optional_payload_params { *slot -= 1; }
            target.is_closure_fn = false;
            let mut loaded = 0;
            for block in &mut target.blocks {
                block.insts.retain_mut(|inst| {
                    if let InstOp::LoadCapture { env_ptr, index } = inst.op && env_ptr == env {
                        assert_eq!(index as usize, loaded);
                        target.params.push((inst.result, std::mem::replace(&mut inst.ty, Type::Unit)));
                        target.param_names.push(String::new());
                        loaded += 1;
                        return false;
                    }
                    true
                });
            }
            assert_eq!(loaded, captures.len());
        }
        let direct = |callee: &ValueId, args: &mut Vec<ValueId>| {
            let &(func, closure) = sites.get(callee)?;
            if closure { args.extend_from_slice(&lifted[callee]); }
            Some((func, std::mem::take(args)))
        };
        for block in &mut module.functions[fi].blocks {
            for inst in &mut block.insts {
                if let InstOp::CallIndirect { callee, args } = &mut inst.op
                    && let Some((func, args)) = direct(callee, args)
                {
                    inst.op = InstOp::CallDirect { func, args };
                }
            }
            if let Terminator::TailCallIndirect { callee, args, origin } = &mut block.term
                && let Some((func, args)) = direct(callee, args)
            {
                block.term = Terminator::TailCallDirect { func, args, origin: *origin };
            }
        }
    }
}

fn run_func_passes(func: &mut SsaFunction, config: &OptConfig, report: &mut OptReport) {
    if config.enable_sccp {
        pass_sccp_and_simplify(func, report);
    }
    if config.enable_cfg_if_convert {
        pass_if_convert_diamonds(func, report);
        pass_simplify_cfg(func, report);
    }
    if config.enable_licm {
        pass_licm(func, report);
    }
    if config.enable_gvn_sra {
        pass_scalarize_rest_buffers(func, report);
    }
    if config.enable_bce {
        pass_range_analysis_and_bce(func, report);
    }
    if config.enable_gvn_sra {
        pass_gvn_and_sra(func, report);
    }
    if config.enable_escape {
        pass_escape_and_write_barriers(func, report);
    }
    if config.enable_dce {
        pass_dce(func, report);
    }
}

/// Pass 1: Wegman-Zadeck Sparse Conditional Constant Propagation (SCCP),
/// Algebraic Simplification & Canonicalization.
fn pass_sccp_and_simplify(func: &mut SsaFunction, report: &mut OptReport) {
    #[derive(Clone)]
    enum Lattice {
        Top,
        Const(SsaConst),
        Overdefined,
    }
    fn meet(a: &Lattice, b: &Lattice) -> Lattice {
        match (a, b) {
            (Lattice::Top, x) | (x, Lattice::Top) => x.clone(),
            (Lattice::Const(c1), Lattice::Const(c2)) if same_const(c1, c2) => {
                Lattice::Const(c1.clone())
            }
            _ => Lattice::Overdefined,
        }
    }
    fn lattice_changed(old: &Lattice, new: &Lattice) -> bool {
        !matches!(
            (old, new),
            (Lattice::Top, Lattice::Top)
                | (Lattice::Overdefined, Lattice::Overdefined)
        ) && !matches!((old, new), (Lattice::Const(a), Lattice::Const(b)) if same_const(a, b))
    }

    let val_types = func.val_type_map();
    let num_vals = func.next_value as usize;
    let num_blocks = func.blocks.len();
    let mut lat = vec![Lattice::Top; num_vals];
    for &(pv, _) in &func.params {
        if (pv.0 as usize) < num_vals {
            lat[pv.0 as usize] = Lattice::Overdefined;
        }
    }

    // Build def-use adjacency for SSA worklist propagation.
    let mut val_uses: HashMap<ValueId, Vec<(BlockId, Option<usize>)>> = HashMap::new();
    for bb in &func.blocks {
        for (iidx, inst) in bb.insts.iter().enumerate() {
            visit_inst_operands(&inst.op, |u| {
                val_uses.entry(u).or_default().push((bb.id, Some(iidx)));
            });
        }
        visit_term_operands(&bb.term, |u| {
            val_uses.entry(u).or_default().push((bb.id, None));
        });
    }

    let mut exec_blocks = vec![false; num_blocks];
    let mut exec_edges: HashSet<(BlockId, BlockId)> = HashSet::new();
    let mut incoming_exec: Vec<Vec<BlockId>> = vec![Vec::new(); num_blocks];
    let mut cfg_worklist: Vec<(Option<BlockId>, BlockId)> = vec![(None, BlockId(0))];
    let mut ssa_worklist: Vec<ValueId> = Vec::new();

    let eval_inst = |inst: &SsaInst, lat: &[Lattice]| -> Lattice {
        match &inst.op {
            InstOp::Const(c) => Lattice::Const(c.clone()),
            InstOp::Copy(src) => lat[src.0 as usize].clone(),
            InstOp::Select {
                cond,
                then_val,
                else_val,
            } => {
                if then_val == else_val {
                    lat[then_val.0 as usize].clone()
                } else {
                    match &lat[cond.0 as usize] {
                        Lattice::Top => Lattice::Top,
                        Lattice::Const(SsaConst::Bool(true)) => lat[then_val.0 as usize].clone(),
                        Lattice::Const(SsaConst::Bool(false)) => lat[else_val.0 as usize].clone(),
                        _ => meet(&lat[then_val.0 as usize], &lat[else_val.0 as usize]),
                    }
                }
            }
            InstOp::Intrinsic { op, args } => {
                if args.len() == 2 {
                    let (x, y) = (args[0], args[1]);
                    if x == y {
                        let float = matches!(val_types.get(&x), Some(Type::Float(_)));
                        match *op {
                            Intrinsic::IntSub | Intrinsic::BitXor => {
                                return Lattice::Const(zero_const_for(&inst.ty));
                            }
                            Intrinsic::BitAnd | Intrinsic::BitOr => return lat[x.0 as usize].clone(),
                            Intrinsic::Eq | Intrinsic::Le | Intrinsic::Ge if !float => {
                                return Lattice::Const(SsaConst::Bool(true));
                            }
                            Intrinsic::Lt | Intrinsic::Gt => {
                                return Lattice::Const(SsaConst::Bool(false));
                            }
                            Intrinsic::Ne if !float => {
                                return Lattice::Const(SsaConst::Bool(false));
                            }
                            _ => {}
                        }
                    }
                    let la = &lat[x.0 as usize];
                    let lb = &lat[y.0 as usize];
                    // Absorbing zero identities even if the other operand is Overdefined.
                    if matches!(op, Intrinsic::IntMul | Intrinsic::BitAnd) {
                        let is_zero = |l: &Lattice| {
                            matches!(l, Lattice::Const(c) if const_as_i64(c) == Some(0))
                        };
                        if is_zero(la) || is_zero(lb) {
                            return Lattice::Const(zero_const_for(&inst.ty));
                        }
                    }
                    match (la, lb) {
                        (Lattice::Const(ca), Lattice::Const(cb)) => fold_const_bin(*op, ca, cb)
                            .map(Lattice::Const)
                            .unwrap_or(Lattice::Overdefined),
                        (Lattice::Overdefined, _) | (_, Lattice::Overdefined) => {
                            Lattice::Overdefined
                        }
                        _ => Lattice::Top,
                    }
                } else if args.len() == 1 {
                    match &lat[args[0].0 as usize] {
                        Lattice::Top => Lattice::Top,
                        Lattice::Overdefined => Lattice::Overdefined,
                        Lattice::Const(ca) => {
                            let folded = match (*op, ca.clone()) {
                                (Intrinsic::IntNeg, SsaConst::Int(v, w)) => {
                                    Some(wrapped_int(v.wrapping_neg() as u64, w))
                                }
                                (Intrinsic::BoolNot, SsaConst::Bool(b)) => Some(SsaConst::Bool(!b)),
                                (Intrinsic::BitNot, SsaConst::Int(v, w)) => {
                                    Some(wrapped_int(!v as u64, w))
                                }
                                (Intrinsic::BitNot, SsaConst::UInt(v, w)) => {
                                    Some(wrapped_int(!v, w))
                                }
                                (Intrinsic::IntCast, c) => {
                                    if let Type::Int(w) = inst.ty {
                                        const_as_i64(&c).map(|bits| wrapped_int(bits as u64, w))
                                    } else {
                                        None
                                    }
                                }
                                (Intrinsic::FNeg, SsaConst::Float(v, w)) => {
                                    Some(rounded_float(-v, w))
                                }
                                (Intrinsic::FAbs, SsaConst::Float(v, w)) => {
                                    Some(rounded_float(v.abs(), w))
                                }
                                (Intrinsic::FSqrt, SsaConst::Float(v, w)) => {
                                    Some(match w {
                                        FloatWidth::F32 => SsaConst::Float(((v as f32).sqrt()) as f64, w),
                                        FloatWidth::F64 => SsaConst::Float(v.sqrt(), w),
                                    })
                                }
                                (Intrinsic::FFloor, SsaConst::Float(v, w)) => {
                                    Some(rounded_float(v.floor(), w))
                                }
                                (Intrinsic::FCeil, SsaConst::Float(v, w)) => {
                                    Some(rounded_float(v.ceil(), w))
                                }
                                (Intrinsic::FloatCast, SsaConst::Float(v, _)) => {
                                    if let Type::Float(w) = inst.ty {
                                        Some(rounded_float(v, w))
                                    } else {
                                        None
                                    }
                                }
                                _ => None,
                            };
                            folded.map(Lattice::Const).unwrap_or(Lattice::Overdefined)
                        }
                    }
                } else {
                    Lattice::Overdefined
                }
            }
            _ => Lattice::Overdefined,
        }
    };

    let visit_block_params = |bid: BlockId,
                              func: &SsaFunction,
                              incoming_exec: &[Vec<BlockId>],
                              lat: &mut [Lattice],
                              ssa_worklist: &mut Vec<ValueId>| {
        let bb = &func.blocks[bid.0 as usize];
        if bb.params.is_empty() {
            return;
        }
        for (pidx, &(pv, _)) in bb.params.iter().enumerate() {
            let mut acc = Lattice::Top;
            for &pred in &incoming_exec[bid.0 as usize] {
                for av in get_all_edge_args(&func.blocks[pred.0 as usize].term, bid, pidx) {
                    if av == pv {
                        continue;
                    }
                    acc = meet(&acc, &lat[av.0 as usize]);
                }
            }
            let merged = meet(&lat[pv.0 as usize], &acc);
            if lattice_changed(&lat[pv.0 as usize], &merged) {
                lat[pv.0 as usize] = merged;
                ssa_worklist.push(pv);
            }
        }
    };

    let visit_term = |bid: BlockId,
                      func: &SsaFunction,
                      lat: &[Lattice],
                      cfg_worklist: &mut Vec<(Option<BlockId>, BlockId)>| {
        match &func.blocks[bid.0 as usize].term {
            Terminator::Jump { target, .. } => {
                cfg_worklist.push((Some(bid), *target));
            }
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
                ..
            } => match &lat[cond.0 as usize] {
                Lattice::Top => {}
                Lattice::Const(SsaConst::Bool(true)) => cfg_worklist.push((Some(bid), *then_bb)),
                Lattice::Const(SsaConst::Bool(false)) => cfg_worklist.push((Some(bid), *else_bb)),
                _ => {
                    cfg_worklist.push((Some(bid), *then_bb));
                    cfg_worklist.push((Some(bid), *else_bb));
                }
            },
            Terminator::Switch {
                scrutinee,
                cases,
                default,
            } => match &lat[scrutinee.0 as usize] {
                Lattice::Top => {}
                Lattice::Const(c) if const_as_switch_key(c).is_some() => {
                    let v = const_as_switch_key(c).unwrap();
                    if let Some((_, tb, _)) = cases.iter().find(|(cv, _, _)| *cv == v) {
                        cfg_worklist.push((Some(bid), *tb));
                    } else {
                        cfg_worklist.push((Some(bid), default.0));
                    }
                }
                Lattice::Const(c) if matches!(c, SsaConst::Int(_, _) | SsaConst::UInt(_, _)) => {
                    cfg_worklist.push((Some(bid), default.0));
                }
                _ => {
                    for (_, tb, _) in cases {
                        cfg_worklist.push((Some(bid), *tb));
                    }
                    cfg_worklist.push((Some(bid), default.0));
                }
            },
            _ => {}
        }
    };

    while !cfg_worklist.is_empty() || !ssa_worklist.is_empty() {
        while let Some((from_opt, bid)) = cfg_worklist.pop() {
            if let Some(from) = from_opt {
                if !exec_edges.insert((from, bid)) {
                    continue;
                }
                incoming_exec[bid.0 as usize].push(from);
            }
            visit_block_params(bid, func, &incoming_exec, &mut lat, &mut ssa_worklist);
            if !exec_blocks[bid.0 as usize] {
                exec_blocks[bid.0 as usize] = true;
                for inst in &func.blocks[bid.0 as usize].insts {
                    let nv = eval_inst(inst, &lat);
                    let merged = meet(&lat[inst.result.0 as usize], &nv);
                    if lattice_changed(&lat[inst.result.0 as usize], &merged) {
                        lat[inst.result.0 as usize] = merged;
                        ssa_worklist.push(inst.result);
                    }
                }
                visit_term(bid, func, &lat, &mut cfg_worklist);
            }
        }
        while let Some(v) = ssa_worklist.pop() {
            if let Some(uses) = val_uses.get(&v) {
                for &(ubid, inst_opt) in uses {
                    if !exec_blocks[ubid.0 as usize] {
                        continue;
                    }
                    if let Some(iidx) = inst_opt {
                        let inst = &func.blocks[ubid.0 as usize].insts[iidx];
                        let nv = eval_inst(inst, &lat);
                        let merged = meet(&lat[inst.result.0 as usize], &nv);
                        if lattice_changed(&lat[inst.result.0 as usize], &merged) {
                            lat[inst.result.0 as usize] = merged;
                            ssa_worklist.push(inst.result);
                        }
                    } else {
                        visit_term(ubid, func, &lat, &mut cfg_worklist);
                        for succ in func.blocks[ubid.0 as usize].term.successors() {
                            if exec_edges.contains(&(ubid, succ)) {
                                visit_block_params(
                                    succ,
                                    func,
                                    &incoming_exec,
                                    &mut lat,
                                    &mut ssa_worklist,
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    let ssa_const_effect = |c: &SsaConst| match c {
        SsaConst::String(_) | SsaConst::BigInt(_) | SsaConst::Datum(_) | SsaConst::Syntax(_) => {
            EffectSet::ALLOC
        }
        _ => EffectSet::PURE,
    };

    // Materialize constant block parameters as fresh Const defs at the start of their defining block.
    let mut param_repl: HashMap<ValueId, ValueId> = HashMap::new();
    for bi in 0..func.blocks.len() {
        if !exec_blocks[bi] || func.blocks[bi].params.is_empty() {
            continue;
        }
        let mut prepended = Vec::new();
        let params_snapshot = func.blocks[bi].params.clone();
        for (pv, pty) in params_snapshot {
            if let Lattice::Const(c) = &lat[pv.0 as usize] {
                let fv = func.fresh_value();
                prepended.push(SsaInst {
                    result: fv,
                    ty: pty,
                    op: InstOp::Const(c.clone()),
                    effect: ssa_const_effect(c),
                    origin: OriginId::DUMMY,
                });
                param_repl.insert(pv, fv);
                report.constants_folded += 1;
            }
        }
        if !prepended.is_empty() {
            let old = std::mem::take(&mut func.blocks[bi].insts);
            prepended.extend(old);
            func.blocks[bi].insts = prepended;
        }
    }
    if !param_repl.is_empty() {
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                rewrite_operands(&mut inst.op, &param_repl);
            }
            rewrite_term(&mut bb.term, &param_repl);
        }
    }

    let const_of = |v: ValueId| -> Option<&SsaConst> {
        let idx = v.0 as usize;
        if idx < lat.len() {
            if let Lattice::Const(c) = &lat[idx] {
                return Some(c);
            }
        }
        None
    };

    // Rewrite instructions & terminators using converged SCCP facts + algebraic identities.
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        if !exec_blocks[bi] {
            continue;
        }
        for inst in &mut bb.insts {
            let idx = inst.result.0 as usize;
            if idx < lat.len() {
                if let Lattice::Const(c) = &lat[idx] {
                    if !matches!(inst.op, InstOp::Const(_)) && inst.effect.is_pure() {
                        inst.op = InstOp::Const(c.clone());
                        inst.effect = ssa_const_effect(c);
                        report.constants_folded += 1;
                        continue;
                    }
                }
            }
            match &mut inst.op {
                InstOp::Select {
                    cond,
                    then_val,
                    else_val,
                } => {
                    if then_val == else_val {
                        inst.op = InstOp::Copy(*then_val);
                        report.constants_folded += 1;
                    } else if let Some(SsaConst::Bool(b)) = const_of(*cond) {
                        let chosen = if *b { *then_val } else { *else_val };
                        inst.op = InstOp::Copy(chosen);
                        report.constants_folded += 1;
                    }
                }
                InstOp::Intrinsic { op, args } if args.len() == 2 => {
                    if matches!(
                        op,
                        Intrinsic::IntAdd
                            | Intrinsic::IntMul
                            | Intrinsic::BitAnd
                            | Intrinsic::BitOr
                            | Intrinsic::BitXor
                            | Intrinsic::Eq
                            | Intrinsic::Ne
                    ) {
                        let lhs_const = const_of(args[0]).is_some();
                        let rhs_const = const_of(args[1]).is_some();
                        if (lhs_const && !rhs_const)
                            || (!lhs_const && !rhs_const && args[0].0 > args[1].0)
                        {
                            args.swap(0, 1);
                        }
                    }
                    let (x, y) = (args[0], args[1]);
                    if x == y && matches!(op, Intrinsic::BitAnd | Intrinsic::BitOr) {
                        inst.op = InstOp::Copy(x);
                        inst.effect = EffectSet::PURE;
                        report.constants_folded += 1;
                    } else if let Some(rhs_int) = const_of(y).and_then(const_as_i64) {
                        match (*op, rhs_int) {
                            (
                                Intrinsic::IntAdd
                                | Intrinsic::IntSub
                                | Intrinsic::BitOr
                                | Intrinsic::BitXor,
                                0,
                            )
                            | (Intrinsic::IntMul, 1) => {
                                inst.op = InstOp::Copy(x);
                                inst.effect = EffectSet::PURE;
                                report.constants_folded += 1;
                            }
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
        }

        // Fold constant Branch and Switch terminators.
        match &bb.term {
            Terminator::Branch {
                cond,
                then_bb,
                then_args,
                else_bb,
                else_args,
            } => {
                if let Some(SsaConst::Bool(b)) = const_of(*cond) {
                    bb.term = if *b {
                        Terminator::Jump {
                            target: *then_bb,
                            args: then_args.clone(),
                        }
                    } else {
                        Terminator::Jump {
                            target: *else_bb,
                            args: else_args.clone(),
                        }
                    };
                    report.constants_folded += 1;
                }
            }
            Terminator::Switch {
                scrutinee,
                cases,
                default,
            } => {
                if let Some(c) = const_of(*scrutinee) {
                    if let Some(v) = const_as_switch_key(c) {
                        let (target, args) = cases
                            .iter()
                            .find(|(cv, _, _)| *cv == v)
                            .map(|(_, tb, a)| (*tb, a.clone()))
                            .unwrap_or_else(|| (default.0, default.1.clone()));
                        bb.term = Terminator::Jump { target, args };
                        report.constants_folded += 1;
                    } else if matches!(c, SsaConst::Int(_, _) | SsaConst::UInt(_, _)) {
                        bb.term = Terminator::Jump {
                            target: default.0,
                            args: default.1.clone(),
                        };
                        report.constants_folded += 1;
                    }
                }
            }
            _ => {}
        }
    }
    pass_prune_dead_block_params(func);
}

/// Remove unused block parameters and their matching incoming edge arguments.
fn pass_prune_dead_block_params(func: &mut SsaFunction) {
    if func.blocks.iter().all(|b| b.params.is_empty()) {
        return;
    }
    let mut used = vec![false; func.next_value as usize];
    for bb in &func.blocks {
        for inst in &bb.insts {
            visit_inst_operands(&inst.op, |v| used[v.0 as usize] = true);
        }
        visit_term_operands(&bb.term, |v| {
            used[v.0 as usize] = true;
        });
    }
    prune_block_params(func, &used);
}

fn prune_block_params(func: &mut SsaFunction, live: &[bool]) {
    let mut keep_masks: HashMap<BlockId, Vec<bool>> = HashMap::new();
    for bb in &mut func.blocks {
        if bb.params.is_empty() {
            continue;
        }
        let mask: Vec<bool> = bb.params.iter().map(|(pv, _)| live[pv.0 as usize]).collect();
        if mask.iter().any(|&k| !k) {
            let mut idx = 0;
            bb.params.retain(|_| {
                let k = mask[idx];
                idx += 1;
                k
            });
            keep_masks.insert(bb.id, mask);
        }
    }
    if keep_masks.is_empty() {
        return;
    }
    let filter_args = |target: BlockId, args: &mut Vec<ValueId>| {
        if let Some(mask) = keep_masks.get(&target) {
            let mut idx = 0;
            args.retain(|_| {
                let k = mask.get(idx).copied().unwrap_or(true);
                idx += 1;
                k
            });
        }
    };
    for bb in &mut func.blocks {
        match &mut bb.term {
            Terminator::Jump { target, args } => filter_args(*target, args),
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                filter_args(*then_bb, then_args);
                filter_args(*else_bb, else_args);
            }
            Terminator::Switch { cases, default, .. } => {
                for (_, tb, args) in cases {
                    filter_args(*tb, args);
                }
                filter_args(default.0, &mut default.1);
            }
            _ => {}
        }
    }
}

fn is_safe_to_speculate(inst: &SsaInst) -> bool {
    inst.effect.is_pure()
        && matches!(
            inst.op,
            InstOp::Const(_)
                | InstOp::Copy(_)
                | InstOp::Select { .. }
                | InstOp::SliceLen(_)
                | InstOp::Intrinsic { .. }
        )
}

/// Pass 2A: If-Conversion (Diamond CFG -> Branchless `InstOp::Select`!).
/// Transforms:
///   bbH: Branch(cond, bbT, bbE)
///   bbT: [<=4 pure insts]; Jump(bbM, [tv])  (or Return(tv))
///   bbE: [<=4 pure insts]; Jump(bbM, [ev])  (or Return(ev))
/// Into branchless straight-line `Select { cond, then_val: tv, else_val: ev }` inside `bbH`!
fn pass_if_convert_diamonds(func: &mut SsaFunction, report: &mut OptReport) {
    let preds = func.predecessors();

    for bi in 0..func.blocks.len() {
        let Terminator::Branch {
            cond,
            then_bb,
            ref then_args,
            else_bb,
            ref else_args,
        } = func.blocks[bi].term
        else {
            continue;
        };
        if !then_args.is_empty() || !else_args.is_empty() {
            continue;
        }
        let ti = then_bb.0 as usize;
        let ei = else_bb.0 as usize;
        if ti == 0 || ei == 0 || ti == bi || ei == bi || ti == ei {
            continue;
        }
        // Both arms must be exclusively entered from `bi` and contain only <= 4 pure instructions!
        if preds[ti].len() != 1 || preds[ei].len() != 1 {
            continue;
        }
        if func.blocks[ti].insts.len() > 4
            || func.blocks[ei].insts.len() > 4
            || !func.blocks[ti].params.is_empty()
            || !func.blocks[ei].params.is_empty()
        {
            continue;
        }
        if !func.blocks[ti].insts.iter().all(is_safe_to_speculate)
            || !func.blocks[ei].insts.iter().all(is_safe_to_speculate)
        {
            continue;
        }

        // Case 1: Both arms jump to the same merge block `bbM` with 1 argument
        let merge_case = match (&func.blocks[ti].term, &func.blocks[ei].term) {
            (
                Terminator::Jump {
                    target: mt,
                    args: ta,
                },
                Terminator::Jump {
                    target: me,
                    args: ea,
                },
            ) if mt == me && ta.len() == 1 && ea.len() == 1 => Some((*mt, ta[0], ea[0])),
            _ => None,
        };
        if let Some((merge_bb, tv, ev)) = merge_case {
            let sel_ty = func.blocks[merge_bb.0 as usize]
                .params
                .first()
                .map(|(_, t)| t.clone())
                .unwrap_or(Type::Int(IntWidth::I64));
            let t_insts = std::mem::take(&mut func.blocks[ti].insts);
            let e_insts = std::mem::take(&mut func.blocks[ei].insts);
            func.blocks[ti].term = Terminator::Unreachable;
            func.blocks[ei].term = Terminator::Unreachable;

            let sel_val = func.fresh_value();
            func.blocks[bi].insts.extend(t_insts);
            func.blocks[bi].insts.extend(e_insts);
            func.blocks[bi].insts.push(SsaInst {
                result: sel_val,
                ty: sel_ty,
                op: InstOp::Select {
                    cond,
                    then_val: tv,
                    else_val: ev,
                },
                effect: EffectSet::PURE,
                origin: OriginId::DUMMY,
            });
            func.blocks[bi].term = Terminator::Jump {
                target: merge_bb,
                args: vec![sel_val],
            };
            report.diamonds_if_converted += 1;
            continue;
        }

        // Case 2: Both arms directly `Return(tv)` / `Return(ev)` (e.g. `clamp-to-zero`, `min`, `max`, `abs`!)
        let ret_case = match (&func.blocks[ti].term, &func.blocks[ei].term) {
            (Terminator::Return(tv), Terminator::Return(ev)) => Some((*tv, *ev)),
            _ => None,
        };
        if let Some((tv, ev)) = ret_case {
            let sel_ty = func.ret_ty.clone();
            let t_insts = std::mem::take(&mut func.blocks[ti].insts);
            let e_insts = std::mem::take(&mut func.blocks[ei].insts);
            func.blocks[ti].term = Terminator::Unreachable;
            func.blocks[ei].term = Terminator::Unreachable;

            let sel_val = func.fresh_value();
            func.blocks[bi].insts.extend(t_insts);
            func.blocks[bi].insts.extend(e_insts);
            func.blocks[bi].insts.push(SsaInst {
                result: sel_val,
                ty: sel_ty,
                op: InstOp::Select {
                    cond,
                    then_val: tv,
                    else_val: ev,
                },
                effect: EffectSet::PURE,
                origin: OriginId::DUMMY,
            });
            func.blocks[bi].term = Terminator::Return(sel_val);
            report.diamonds_if_converted += 1;
        }
    }
}

/// Pass 2B: CFG Simplification:
/// 1. Prune unreachable blocks first so dead predecessors never block jump-chain merging.
/// 2. Merge linear chains (`bbA -> Jump(bbB)` where `bbB` has 1 predecessor and `bbB != bb0`)
/// 3. Compact `BlockId`s cleanly!
fn pass_simplify_cfg(func: &mut SsaFunction, report: &mut OptReport) {
    let compact = |func: &mut SsaFunction, report: &mut OptReport| {
        let reachable: Vec<BlockId> = func.rpo();
        if reachable.len() < func.blocks.len() {
            let mut old_to_new: HashMap<BlockId, BlockId> = HashMap::new();
            for (new_idx, &old_id) in reachable.iter().enumerate() {
                old_to_new.insert(old_id, BlockId(new_idx as u32));
            }
            let mut new_blocks = Vec::with_capacity(reachable.len());
            for &old_id in &reachable {
                let mut bb = func.blocks[old_id.0 as usize].clone();
                bb.id = old_to_new[&old_id];
                remap_term_blocks(&mut bb.term, &old_to_new);
                new_blocks.push(bb);
            }
            report.blocks_simplified += func.blocks.len() - new_blocks.len();
            func.blocks = new_blocks;
        }
    };

    compact(func, report);

    let n = func.blocks.len();
    let mut pred_edges = vec![0usize; n];
    for bb in &func.blocks {
        for succ in bb.term.successors() {
            pred_edges[succ.0 as usize] += 1;
        }
    }
    let mut absorbed = vec![false; n];
    let mut merged_any = false;
    for bi in 0..n {
        if absorbed[bi] {
            continue;
        }
        loop {
            let (target, args) = match &func.blocks[bi].term {
                Terminator::Jump { target, args } => (*target, args.clone()),
                _ => break,
            };
            let ti = target.0 as usize;
            if ti == 0 || ti == bi || absorbed[ti] || pred_edges[ti] != 1 {
                break;
            }
            let target_params = std::mem::take(&mut func.blocks[ti].params);
            let target_insts = std::mem::take(&mut func.blocks[ti].insts);
            let target_term =
                std::mem::replace(&mut func.blocks[ti].term, Terminator::Unreachable);
            for ((pv, pty), av) in target_params.into_iter().zip(args.into_iter()) {
                func.blocks[bi].insts.push(SsaInst {
                    result: pv,
                    ty: pty,
                    op: InstOp::Copy(av),
                    effect: EffectSet::PURE,
                    origin: OriginId::DUMMY,
                });
            }
            func.blocks[bi].insts.extend(target_insts);
            func.blocks[bi].term = target_term;
            absorbed[ti] = true;
            pred_edges[ti] = 0;
            merged_any = true;
            report.blocks_simplified += 1;
        }
    }

    if merged_any {
        compact(func, report);
    }
}

/// Pass 3: RPO Fixpoint Loop-Invariant Code Motion (LICM), including read-only `LoadField` hoisting.
fn pass_licm(func: &mut SsaFunction, report: &mut OptReport) {
    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    let preds = func.predecessors();

    for lp in loops {
        let preheaders: Vec<BlockId> = preds[lp.header.0 as usize]
            .iter()
            .copied()
            .filter(|p| !lp.body.contains(p))
            .collect();
        if preheaders.len() != 1 {
            continue;
        }
        let preheader = preheaders[0];
        // Never hoist speculative loads/pointers into a multi-successor branching predecessor.
        if !matches!(func.block(preheader).term, Terminator::Jump { target, .. } if target == lp.header) {
            continue;
        }

        let mut loop_defs: HashSet<ValueId> = HashSet::new();
        let mut loop_is_read_only = true;
        for &b in &lp.body {
            for &(pv, _) in &func.block(b).params {
                loop_defs.insert(pv);
            }
            for inst in &func.block(b).insts {
                loop_defs.insert(inst.result);
                if inst.effect.contains(Effect::Write)
                    || inst.effect.contains(Effect::Suspend)
                    || inst.effect.contains(Effect::Capture)
                    || inst.effect.contains(Effect::Io)
                    || matches!(
                        inst.op,
                        InstOp::CallDirect { .. }
                            | InstOp::CallIndirect { .. }
                            | InstOp::TryCatch { .. }
                            | InstOp::WithDelimiter { .. }
                            | InstOp::CallCC { .. }
                            | InstOp::PushExtent { .. }
                            | InstOp::PopExtent
                            | InstOp::Operate { .. }
                            | InstOp::StoreField { .. }
                            | InstOp::StoreGlobal(_, _)
                            | InstOp::CheckedStore { .. }
                            | InstOp::UncheckedStore { .. }
                            | InstOp::PatchClosureCapture { .. }
                    )
                {
                    loop_is_read_only = false;
                }
            }
        }

        let loop_is_safepoint_free = lp.body.iter().all(|&b| {
            func.block(b)
                .insts
                .iter()
                .all(|i| i.effect.is_safepoint_free())
        });

        // Order loop blocks in RPO so def->use chains hoist in a single sweep, and repeat to fixpoint.
        let body_blocks: Vec<BlockId> = dom
            .rpo
            .iter()
            .copied()
            .filter(|b| lp.body.contains(b))
            .collect();
        let mut hoisted = Vec::new();
        loop {
            let mut changed = false;
            for &b in &body_blocks {
                // Only `lp.header` is guaranteed to execute on every entry to the loop
                // (a `while` body can execute 0 times even if it dominates all latches).
                let always_executes = b == lp.header;
                let mut keep = Vec::new();
                let insts = std::mem::take(&mut func.block_mut(b).insts);
                for inst in insts {
                    let is_hoistable_op = (inst.effect.is_pure()
                        && matches!(
                            inst.op,
                            InstOp::Const(_)
                                | InstOp::SliceLen(_)
                                | InstOp::Intrinsic { .. }
                                | InstOp::Select { .. }
                        ))
                        || (loop_is_safepoint_free
                            && always_executes
                            && matches!(inst.op, InstOp::SliceDataPtr { .. }))
                        || (loop_is_read_only
                            && always_executes
                            && matches!(inst.op, InstOp::LoadField { .. }));
                    let mut can_hoist = is_hoistable_op;
                    if can_hoist {
                        visit_inst_operands(&inst.op, |v| can_hoist &= !loop_defs.contains(&v));
                    }
                    if can_hoist {
                        loop_defs.remove(&inst.result);
                        hoisted.push(inst);
                        report.insts_hoisted += 1;
                        changed = true;
                    } else {
                        keep.push(inst);
                    }
                }
                func.block_mut(b).insts = keep;
            }
            if !changed {
                break;
            }
        }
        func.block_mut(preheader).insts.extend(hoisted);
    }
}

/// Eliminate bounds checks on:
/// - Loop induction indices proven below a slice's, subslice's, or fixed-size array's length
/// - Constant in-bounds indices on fixed-size `(Array T N)`
/// - Non-loop accesses dominated by an explicit `< idx len` guard
fn pass_range_analysis_and_bce(func: &mut SsaFunction, report: &mut OptReport) {
    if !func.blocks.iter().flat_map(|b| &b.insts)
        .any(|inst| matches!(inst.op, InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. }))
    {
        return;
    }
    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    let preds = func.predecessors();
    let val_types = func.val_type_map();

    let mut len_to_slices: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut array_lens: HashMap<ValueId, u64> = HashMap::new();
    let mut val_defs = HashMap::new();

    for (&v, ty) in &val_types {
        if let Type::Array { len, .. } = ty {
            array_lens.insert(v, *len);
        }
    }

    let mut subslice_candidates: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
    for bb in &func.blocks {
        for (index, inst) in bb.insts.iter().enumerate() {
            val_defs.insert(inst.result, (bb.id, index));
            match &inst.op {
                InstOp::SliceLen(s) => {
                    len_to_slices.entry(inst.result).or_default().push(*s);
                }
                InstOp::Intrinsic { op: Intrinsic::SliceSub, args } if args.len() == 3 => {
                    // `(subslice parent start end)` has length `end - start`, which equals `end` only when `start == 0`.
                    subslice_candidates.push((inst.result, args[1], args[2]));
                }
                InstOp::Const(SsaConst::Int(v, _)) => {
                    const_ints.insert(inst.result, *v);
                }
                InstOp::Const(SsaConst::UInt(v, _)) => {
                    if let Ok(signed) = i64::try_from(*v) {
                        const_ints.insert(inst.result, signed);
                    }
                }
                _ => {}
            }
        }
    }
    for (sub_val, start_val, end_val) in subslice_candidates {
        if const_ints.get(&start_val) == Some(&0) {
            len_to_slices.entry(end_val).or_default().push(sub_val);
        }
    }

    let is_unsigned_index = |v: ValueId| -> bool {
        matches!(val_types.get(&v), Some(Type::Int(w)) if !w.is_signed())
    };
    let safe_unchecked_store = |elem_ty: &Type| -> bool {
        !type_is_gc_heap_ref(elem_ty)
            && !matches!(
                elem_ty,
                Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_) | Type::BigInt
            )
    };

    // Part 1: Loop-level BCE (with hoisted `SliceDataPtr` in loop preheader).
    for lp in loops {
        let preheaders: Vec<BlockId> = preds[lp.header.0 as usize]
            .iter()
            .copied()
            .filter(|p| !lp.body.contains(p))
            .collect();
        if preheaders.len() != 1 {
            continue;
        }
        let preheader = preheaders[0];
        // Never hoist speculative loads/pointers into a multi-successor branching predecessor.
        if !matches!(func.block(preheader).term, Terminator::Jump { target, .. } if target == lp.header) {
            continue;
        }

        let Terminator::Branch { cond, then_bb, else_bb, .. } = func.block(lp.header).term else {
            continue;
        };
        let Some(&(cblock, cindex)) = val_defs.get(&cond) else {
            continue;
        };
        let cond_inst = &func.block(cblock).insts[cindex];
        let InstOp::Intrinsic { op: cond_op, ref args } = cond_inst.op else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }

        let mut proven_accesses: Vec<(ValueId, ValueId)> = Vec::new(); // (slice, safe_index)
        let body_bb = then_bb;
        if then_bb == else_bb || preds[body_bb.0 as usize].len() != 1 {
            continue;
        }

        // Form (A) & (B): Ascending `Lt(iv, bound)`
        if cond_op == Intrinsic::Lt {
            let (iv, bound) = (args[0], args[1]);
            if let Some(iv_param_idx) = func
                .block(lp.header)
                .params
                .iter()
                .position(|(v, _)| *v == iv)
            {
                let init_ok = match &func.block(preheader).term {
                    Terminator::Jump { target, args } if *target == lp.header => args
                        .get(iv_param_idx)
                        .and_then(|v| const_ints.get(v))
                        .map(|&c| c >= 0)
                        .unwrap_or(false),
                    _ => false,
                };
                let latch_ok = init_ok
                    && lp.latches.iter().all(|&latch| {
                        let next_val = match &func.block(latch).term {
                            Terminator::Jump { target, args } if *target == lp.header => {
                                args.get(iv_param_idx).copied()
                            }
                            _ => None,
                        };
                        let Some(nv) = next_val else { return false };
                        if let Some(&(block, index)) = val_defs.get(&nv) {
                            if let InstOp::Intrinsic {
                                op: Intrinsic::IntAdd,
                                ref args,
                            } = func.block(block).insts[index].op
                            {
                                if args.len() == 2 {
                                    let (a, b) = (args[0], args[1]);
                                    return (a == iv && const_ints.get(&b) == Some(&1))
                                        || (b == iv && const_ints.get(&a) == Some(&1));
                                }
                            }
                        }
                        false
                    });
                if latch_ok {
                    if let Some(slices) = len_to_slices.get(&bound) {
                        for &s in slices {
                            proven_accesses.push((s, iv));
                        }
                    }
                    // Fixed-size `(Array T N)` bound proof: if `bound` is constant `c <= N`
                    if let Some(&c) = const_ints.get(&bound) {
                        if c >= 0 {
                            for (&arr, &arr_len) in &array_lens {
                                if (c as u64) <= arr_len {
                                    proven_accesses.push((arr, iv));
                                }
                            }
                        }
                    }
                    if let Some(&(bblk, bidx)) = val_defs.get(&bound) {
                        // Signed offset bound: `bound = SliceLen(s) - k` (I64, k >= 0)
                        let binst = &func.block(bblk).insts[bidx];
                        if binst.ty == Type::Int(IntWidth::I64) {
                            if let InstOp::Intrinsic {
                                op: Intrinsic::IntSub,
                                ref args,
                            } = binst.op
                            {
                                if args.len() == 2 {
                                    if let (Some(slices), Some(&k)) =
                                        (len_to_slices.get(&args[0]), const_ints.get(&args[1]))
                                    {
                                        if k >= 0 {
                                            for &s in slices {
                                                proven_accesses.push((s, iv));
                                            }
                                            for &b in &lp.body {
                                                for inst in &func.block(b).insts {
                                                    if let InstOp::Intrinsic {
                                                        op: Intrinsic::IntAdd,
                                                        ref args,
                                                    } = inst.op
                                                    {
                                                        if args.len() == 2 {
                                                            let off = if args[0] == iv {
                                                                const_ints.get(&args[1]).copied()
                                                            } else if args[1] == iv {
                                                                const_ints.get(&args[0]).copied()
                                                            } else {
                                                                None
                                                            };
                                                            if let Some(o) = off {
                                                                if (0..=k).contains(&o) {
                                                                    for &s in slices {
                                                                        proven_accesses.push((s, inst.result));
                                                                    }
                                                                }
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Form (C): Countdown `Gt(iv, 0)` | `Ne(iv, 0)` | `Lt(0, iv)`, init = `SliceLen(s)` or `Array len`, step `j = iv - 1`
        let countdown_iv = match cond_op {
            Intrinsic::Gt | Intrinsic::Ne if const_ints.get(&args[1]) == Some(&0) => Some(args[0]),
            Intrinsic::Lt | Intrinsic::Ne if const_ints.get(&args[0]) == Some(&0) => Some(args[1]),
            _ => None,
        };
        if let Some(iv) = countdown_iv {
            if let Some(iv_param_idx) = func
                .block(lp.header)
                .params
                .iter()
                .position(|(v, _)| *v == iv)
            {
                let init_val = match &func.block(preheader).term {
                    Terminator::Jump { target, args } if *target == lp.header => {
                        args.get(iv_param_idx).copied()
                    }
                    _ => None,
                };
                if let Some(init_v) = init_val {
                    let mut init_slices: Vec<ValueId> =
                        len_to_slices.get(&init_v).cloned().unwrap_or_default();
                    if let Some(&c) = const_ints.get(&init_v) {
                        if c >= 0 {
                            for (&arr, &arr_len) in &array_lens {
                                if (c as u64) <= arr_len {
                                    init_slices.push(arr);
                                }
                            }
                        }
                    }
                    if !init_slices.is_empty() {
                        let mut dec_vals = Vec::new();
                        let all_dec_1 = lp.latches.iter().all(|&latch| {
                            let next_val = match &func.block(latch).term {
                                Terminator::Jump { target, args } if *target == lp.header => {
                                    args.get(iv_param_idx).copied()
                                }
                                _ => None,
                            };
                            let Some(nv) = next_val else { return false };
                            if let Some(&(block, index)) = val_defs.get(&nv) {
                                if let InstOp::Intrinsic {
                                    op: Intrinsic::IntSub,
                                    ref args,
                                } = func.block(block).insts[index].op
                                {
                                    if args.len() == 2
                                        && args[0] == iv
                                        && const_ints.get(&args[1]) == Some(&1)
                                    {
                                        dec_vals.push(nv);
                                        return true;
                                    }
                                }
                            }
                            false
                        });
                        if all_dec_1 {
                            for s in init_slices {
                                for &dv in &dec_vals {
                                    proven_accesses.push((s, dv));
                                }
                            }
                        }
                    }
                }
            }
        }

        if proven_accesses.is_empty() {
            continue;
        }

        let mut hoisted_ptrs: HashMap<(ValueId, u32), ValueId> = HashMap::new();
        let mut body_blocks: Vec<BlockId> = lp.body.iter().copied().collect();
        body_blocks.sort_by_key(|b| b.0);

        let loop_is_safepoint_free = body_blocks.iter().all(|&b| {
            func.block(b)
                .insts
                .iter()
                .all(|i| i.effect.is_safepoint_free())
        });
        if !loop_is_safepoint_free {
            continue;
        }

        for b in body_blocks {
            if !dom.dominates(body_bb, b) {
                continue;
            }
            let n_insts = func.block(b).insts.len();
            for idx in 0..n_insts {
                let (slice, safe_index, elem_ty, stored) = match &func.block(b).insts[idx].op {
                    InstOp::CheckedLoad { slice, index, elem_ty }
                        if proven_accesses.contains(&(*slice, *index)) =>
                    {
                        (*slice, *index, elem_ty.clone(), None)
                    }
                    InstOp::CheckedStore { slice, index, value, elem_ty }
                        if proven_accesses.contains(&(*slice, *index)) && safe_unchecked_store(elem_ty) =>
                    {
                        (*slice, *index, elem_ty.clone(), Some(*value))
                    }
                    _ => continue,
                };
                let slice_is_loop_invariant = val_defs
                    .get(&slice)
                    .is_none_or(|&(def_bb, _)| !lp.body.contains(&def_bb))
                    && !lp.body.iter().any(|&lb| {
                        func.block(lb).params.iter().any(|(pv, _)| *pv == slice)
                    });
                if !slice_is_loop_invariant {
                    continue;
                }
                let elem_stride = native_element_stride(&elem_ty);
                let base_ptr = *hoisted_ptrs.entry((slice, elem_stride)).or_insert_with(|| {
                    let result = func.fresh_value();
                    func.block_mut(preheader).insts.push(SsaInst {
                        result,
                        ty: Type::Int(IntWidth::USize),
                        op: InstOp::SliceDataPtr { slice, elem_stride },
                        effect: EffectSet::PURE,
                        origin: OriginId::DUMMY,
                    });
                    result
                });
                let inst = &mut func.block_mut(b).insts[idx];
                if let Some(value) = stored {
                    inst.op = InstOp::UncheckedStore { base_ptr, index: safe_index, value, elem_stride, elem_ty };
                    inst.effect = EffectSet::WRITE;
                } else {
                    inst.op = InstOp::UncheckedLoad { base_ptr, index: safe_index, elem_stride, elem_ty };
                    inst.effect = EffectSet::READ;
                }
                report.bounds_checks_eliminated += 1;
            }
        }
    }

    // Part 2: Non-loop dominating bounds checks & constant fixed-size array indices.
    // Collect `(guard_bb, slice, idx)` facts proven on entry to single-predecessor `then_bb`s.
    let mut dom_guards: Vec<(BlockId, ValueId, ValueId)> = Vec::new();
    for bb in &func.blocks {
        let Terminator::Branch { cond, then_bb, else_bb, .. } = bb.term else {
            continue;
        };
        if then_bb == else_bb || preds[then_bb.0 as usize].len() != 1 {
            continue;
        }
        let Some(&(cblk, cidx)) = val_defs.get(&cond) else {
            continue;
        };
        let InstOp::Intrinsic { op: Intrinsic::Lt, ref args } = func.block(cblk).insts[cidx].op else {
            continue;
        };
        if args.len() != 2 {
            continue;
        }
        let (idx, bound) = (args[0], args[1]);
        let non_neg = is_unsigned_index(idx)
            || const_ints.get(&idx).is_some_and(|&c| c >= 0);
        if !non_neg {
            continue;
        }
        if let Some(slices) = len_to_slices.get(&bound) {
            for &s in slices {
                dom_guards.push((then_bb, s, idx));
            }
        }
        if let Some(&c) = const_ints.get(&bound) {
            if c >= 0 {
                for (&arr, &arr_len) in &array_lens {
                    if (c as u64) <= arr_len {
                        dom_guards.push((then_bb, arr, idx));
                    }
                }
            }
        }
    }

    for bi in 0..func.blocks.len() {
        let bid = BlockId(bi as u32);
        let has_checked = func.blocks[bi]
            .insts
            .iter()
            .any(|i| matches!(i.op, InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. }));
        if !has_checked {
            continue;
        }
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for mut inst in old_insts {
            let rewrite_info = match &inst.op {
                InstOp::CheckedLoad { slice, index, elem_ty } => {
                    let const_arr_ok = array_lens.get(slice).is_some_and(|&len| {
                        const_ints
                            .get(index)
                            .is_some_and(|&k| k >= 0 && (k as u64) < len)
                    });
                    let dom_ok = dom_guards
                        .iter()
                        .any(|&(gbb, gs, gi)| gs == *slice && gi == *index && dom.dominates(gbb, bid));
                    if const_arr_ok || dom_ok {
                        Some((*slice, *index, elem_ty.clone(), None))
                    } else {
                        None
                    }
                }
                InstOp::CheckedStore { slice, index, value, elem_ty } if safe_unchecked_store(elem_ty) => {
                    let const_arr_ok = array_lens.get(slice).is_some_and(|&len| {
                        const_ints
                            .get(index)
                            .is_some_and(|&k| k >= 0 && (k as u64) < len)
                    });
                    let dom_ok = dom_guards
                        .iter()
                        .any(|&(gbb, gs, gi)| gs == *slice && gi == *index && dom.dominates(gbb, bid));
                    if const_arr_ok || dom_ok {
                        Some((*slice, *index, elem_ty.clone(), Some(*value)))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((slice, safe_index, elem_ty, stored)) = rewrite_info {
                let elem_stride = native_element_stride(&elem_ty);
                let base_ptr = func.fresh_value();
                new_insts.push(SsaInst {
                    result: base_ptr,
                    ty: Type::Int(IntWidth::USize),
                    op: InstOp::SliceDataPtr { slice, elem_stride },
                    effect: EffectSet::PURE,
                    origin: inst.origin,
                });
                if let Some(value) = stored {
                    inst.op = InstOp::UncheckedStore { base_ptr, index: safe_index, value, elem_stride, elem_ty };
                    inst.effect = EffectSet::WRITE;
                } else {
                    inst.op = InstOp::UncheckedLoad { base_ptr, index: safe_index, elem_stride, elem_ty };
                    inst.effect = EffectSet::READ;
                }
                report.bounds_checks_eliminated += 1;
            }
            new_insts.push(inst);
        }
        func.blocks[bi].insts = new_insts;
    }
}

/// Promote private rest packs to SSA values after inlining. All writes must
/// occur in the allocation block; each fixed-index read sees the last such
/// write, or the final value from that block if the read is outside it.
fn pass_scalarize_rest_buffers(func: &mut SsaFunction, report: &mut OptReport) {
    let indices: HashMap<_, _> = func.blocks.iter().flat_map(|bb| &bb.insts).filter_map(|inst| {
        let InstOp::Const(SsaConst::UInt(n, IntWidth::USize)) = inst.op else { return None };
        Some((inst.result, n))
    }).collect();
    let alloc_spec = |inst: &SsaInst| -> Option<(u64, Option<ValueId>)> {
        match &inst.op {
            InstOp::Intrinsic { op: Intrinsic::BufNewZeroed, args }
                if matches!(inst.ty, Type::Buffer(_)) =>
            {
                let len = *args.first().and_then(|v| indices.get(v))?;
                Some((len, None))
            }
            InstOp::Intrinsic { op: Intrinsic::BufNew, args } => {
                if let Type::Array { len, .. } = inst.ty
                    && len <= 8
                    && args.len() == 2
                {
                    Some((len, Some(args[1])))
                } else {
                    None
                }
            }
            _ => None,
        }
    };
    if !func.blocks.iter().any(|bb| bb.insts.iter().any(|inst| alloc_spec(inst).is_some())) {
        return;
    }
    let val_types = func.val_type_map();

    enum Read {
        Length,
        Local(ValueId),
        Final(u64),
    }

    struct Pack {
        len: u64,
        block: BlockId,
        allocation: usize,
        blocked: bool,
        init_val: Option<ValueId>,
        slots: HashMap<u64, (Option<ValueId>, ValueId)>,
        overwritten: Vec<ValueId>,
        reads: Vec<(ValueId, Read)>,
    }
    let mut packs = HashMap::new();
    for bb in &func.blocks {
        for (i, inst) in bb.insts.iter().enumerate() {
            if let Some((len, init_val)) = alloc_spec(inst) {
                let mut slots = HashMap::new();
                if let Some(init) = init_val {
                    for slot_i in 0..len {
                        slots.insert(slot_i, (None, init));
                    }
                }
                packs.insert(inst.result, Pack {
                    len,
                    block: bb.id,
                    allocation: i,
                    blocked: false,
                    init_val,
                    slots,
                    overwritten: Vec::new(),
                    reads: Vec::new(),
                });
            }
        }
    }
    if packs.is_empty() {
        return;
    }
    for bb in &func.blocks {
        let mut reentry = None;
        for (i, inst) in bb.insts.iter().enumerate() {
            if !inst.effect.allows_native_entry() {
                reentry = Some(i);
            }
            match &inst.op {
                InstOp::SliceLen(slice) => {
                    if let Some(pack) = packs.get_mut(slice) {
                        pack.reads.push((inst.result, Read::Length));
                    }
                }
                InstOp::CheckedLoad { slice, index, .. } => {
                    if let Some(pack) = packs.get_mut(slice) {
                        if let Some(&index) = indices.get(index).filter(|&&n| n < pack.len) {
                            let read = if bb.id == pack.block {
                                pack.slots.get(&index).map(|&(_, value)| Read::Local(value))
                            } else {
                                Some(Read::Final(index))
                            };
                            if let Some(read) = read {
                                pack.reads.push((inst.result, read));
                            } else {
                                pack.blocked = true;
                            }
                        } else {
                            pack.blocked = true;
                        }
                    }
                }
                InstOp::CheckedStore { slice, index, value, elem_ty } => {
                    if let Some(pack) = packs.get_mut(slice) {
                        // Do not scalarize `BufClear` stores (which store a `Type::Unit` sentinel
                        // into a non-Unit buffer slot to clear/null the slot).
                        let type_matches = val_types.get(value) == Some(elem_ty);
                        if !type_matches {
                            pack.blocked = true;
                        } else if let Some(&index) = indices.get(index).filter(|&&n| n < pack.len) {
                            if pack.block != bb.id {
                                pack.blocked = true;
                            } else {
                                if let Some((Some(previous), _)) = pack.slots.insert(index, (Some(inst.result), *value)) {
                                    // A continuation restores earlier stack values, not older
                                    // contents of a heap object shared with it.
                                    if reentry.is_some_and(|at| at > pack.allocation) {
                                        pack.blocked = true;
                                    }
                                    pack.overwritten.push(previous);
                                } else if pack.init_val.is_some() && reentry.is_some_and(|at| at > pack.allocation) {
                                    pack.blocked = true;
                                }
                            }
                        } else {
                            pack.blocked = true;
                        }
                    }
                    if let Some(pack) = packs.get_mut(value) {
                        pack.blocked = true;
                    }
                }
                op => visit_inst_operands(op, |value| {
                    if let Some(pack) = packs.get_mut(&value) {
                        pack.blocked = true;
                    }
                }),
            }
        }
        visit_term_operands(&bb.term, |value| {
            if let Some(pack) = packs.get_mut(&value) {
                pack.blocked = true;
            }
        });
    }
    let mut removed = HashSet::new();
    let mut forwarded = HashMap::new();
    for (allocation, pack) in packs {
        if pack.blocked || pack.slots.len() as u64 != pack.len {
            continue;
        }
        for (result, read) in pack.reads {
            let op = match read {
                Read::Length => {
                    report.constants_folded += 1;
                    InstOp::Const(SsaConst::UInt(pack.len, IntWidth::USize))
                }
                Read::Local(value) => {
                    report.sra_loads_forwarded += 1;
                    InstOp::Copy(value)
                }
                Read::Final(index) => {
                    report.sra_loads_forwarded += 1;
                    InstOp::Copy(pack.slots[&index].1)
                }
            };
            forwarded.insert(result, op);
        }
        removed.insert(allocation);
        for store in pack.slots.into_values().filter_map(|(store, _)| store).chain(pack.overwritten) {
            forwarded.insert(store, InstOp::Const(SsaConst::Unit));
        }
    }
    if removed.is_empty() {
        return;
    }
    report.dead_insts_removed += removed.len();
    for bb in &mut func.blocks {
        bb.insts.retain_mut(|inst| {
            if let Some(op) = forwarded.remove(&inst.result) {
                inst.op = op;
                inst.effect = EffectSet::PURE;
            }
            !removed.contains(&inst.result)
        });
    }
}

/// Pass 5: O(N) Dominator-Tree-Scoped GVN + Scalar Replacement of Aggregates (SRA).
/// Uses a scoped stack walking `dom.children` (push on block entry, pop on exit):
/// - Eliminates duplicate pure ops (commutative-aware!), `Select`, `SliceLen`, `SliceDataPtr`
/// - Forwards `LoadField(obj, off)` directly to the SSA value stored by `AllocRecord`/`StoreField`!
fn pass_gvn_and_sra(func: &mut SsaFunction, report: &mut OptReport) {
    let dom = DomTree::compute(func);
    if dom.rpo.is_empty() {
        return;
    }

    #[derive(Clone, Eq, PartialEq, Hash)]
    enum GvnKey {
        SliceLen(ValueId),
        SliceDataPtr(ValueId, u32),
        Bin(Intrinsic, ValueId, ValueId, Type),
        Un(Intrinsic, ValueId, Type),
        Select(ValueId, ValueId, ValueId),
        FieldVal(ValueId, u32),
    }

    struct ScopedGvn {
        table: HashMap<GvnKey, ValueId>,
        repl: HashMap<ValueId, ValueId>,
    }

    // Count CFG predecessors per block so merge blocks / loop headers invalidate mutable `FieldVal` entries!
    let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
    for bb in &func.blocks {
        for succ in bb.term.successors() {
            *pred_counts.entry(succ).or_insert(0) += 1;
        }
    }

    enum GvnStep {
        Enter(BlockId),
        Exit(Vec<(GvnKey, Option<ValueId>)>),
    }

    let mut gvn = ScopedGvn {
        table: HashMap::new(),
        repl: HashMap::new(),
    };
    let mut stack = vec![GvnStep::Enter(dom.rpo[0])];
    while let Some(step) = stack.pop() {
        match step {
            GvnStep::Exit(undo) => {
                for (k, prev) in undo.into_iter().rev() {
                    match prev {
                        Some(v) => {
                            gvn.table.insert(k, v);
                        }
                        None => {
                            gvn.table.remove(&k);
                        }
                    }
                }
            }
            GvnStep::Enter(bid) => {
                let mut undo: Vec<(GvnKey, Option<ValueId>)> = Vec::new();
                let insert_scoped = |gvn: &mut ScopedGvn,
                                     undo: &mut Vec<(GvnKey, Option<ValueId>)>,
                                     k: GvnKey,
                                     v: ValueId| {
                    let prev = gvn.table.insert(k.clone(), v);
                    undo.push((k, prev));
                };

                if pred_counts.get(&bid).copied().unwrap_or(0) > 1 {
                    let field_keys: Vec<GvnKey> = gvn
                        .table
                        .keys()
                        .filter(|k| matches!(k, GvnKey::FieldVal(_, _) | GvnKey::SliceDataPtr(_, _)))
                        .cloned()
                        .collect();
                    for fk in field_keys {
                        let prev = gvn.table.remove(&fk);
                        undo.push((fk, prev));
                    }
                }

                let bb = func.block_mut(bid);
                for inst in &mut bb.insts {
                    rewrite_operands(&mut inst.op, &gvn.repl);

                    if !inst.effect.is_safepoint_free()
                        || matches!(
                            inst.op,
                            InstOp::AllocRecord { .. }
                                | InstOp::AllocSum { .. }
                                | InstOp::MakeClosure { .. }
                                | InstOp::CallDirect { .. }
                                | InstOp::CallIndirect { .. }
                                | InstOp::TryCatch { .. }
                                | InstOp::WithDelimiter { .. }
                                | InstOp::CallCC { .. }
                                | InstOp::Operate { .. }
                        )
                    {
                        let ptr_keys: Vec<GvnKey> = gvn
                            .table
                            .keys()
                            .filter(|k| matches!(k, GvnKey::SliceDataPtr(_, _)))
                            .cloned()
                            .collect();
                        for pk in ptr_keys {
                            let prev = gvn.table.remove(&pk);
                            undo.push((pk, prev));
                        }
                    }

                    if let InstOp::AllocRecord { ref fields, .. } = inst.op {
                        for (fi, &fv) in fields.iter().enumerate() {
                            insert_scoped(&mut gvn, &mut undo, GvnKey::FieldVal(inst.result, (fi as u32) * 8), fv);
                        }
                        continue;
                    }
                    if let InstOp::StoreField {
                        obj, offset, value, ..
                    } = inst.op
                    {
                        let aliased: Vec<GvnKey> = gvn
                            .table
                            .keys()
                            .filter(|k| matches!(k, GvnKey::FieldVal(other, off) if *other != obj && *off == offset))
                            .cloned()
                            .collect();
                        for ak in aliased {
                            let prev = gvn.table.remove(&ak);
                            undo.push((ak, prev));
                        }
                        insert_scoped(&mut gvn, &mut undo, GvnKey::FieldVal(obj, offset), value);
                        continue;
                    }
                    if inst.effect.contains(Effect::Suspend)
                        || inst.effect.contains(Effect::Capture)
                        || matches!(
                            inst.op,
                            InstOp::CallDirect { .. }
                                | InstOp::CallIndirect { .. }
                                | InstOp::TryCatch { .. }
                                | InstOp::WithDelimiter { .. }
                                | InstOp::CallCC { .. }
                                | InstOp::PushExtent { .. }
                                | InstOp::PopExtent
                                | InstOp::Operate { .. }
                                | InstOp::Intrinsic {
                                    op: Intrinsic::CellSet
                                        | Intrinsic::BufSet
                                        | Intrinsic::BufClear
                                        | Intrinsic::SliceSet
                                        | Intrinsic::SliceCopy
                                        | Intrinsic::SliceFill
                                        | Intrinsic::ScratchSet
                                        | Intrinsic::ArraySet
                                        | Intrinsic::Eval
                                        | Intrinsic::EvalCapture
                                        | Intrinsic::NativeJitCall
                                        | Intrinsic::NativeThreadJoin
                                        | Intrinsic::NativeLockAcquire
                                        | Intrinsic::NativeLockRelease
                                        | Intrinsic::NativeChanUnlockWait
                                        | Intrinsic::NativeRawStore,
                                    ..
                                }
                        )
                    {
                        let field_keys: Vec<GvnKey> = gvn
                            .table
                            .keys()
                            .filter(|k| matches!(k, GvnKey::FieldVal(_, _)))
                            .cloned()
                            .collect();
                        for fk in field_keys {
                            let prev = gvn.table.remove(&fk);
                            undo.push((fk, prev));
                        }
                        continue;
                    }
                    if let InstOp::LoadField { obj, offset, .. } = inst.op {
                        let fk = GvnKey::FieldVal(obj, offset);
                        if let Some(&known_val) = gvn.table.get(&fk) {
                            gvn.repl.insert(inst.result, known_val);
                            inst.op = InstOp::Copy(known_val);
                            inst.effect = EffectSet::PURE;
                            report.sra_loads_forwarded += 1;
                            continue;
                        }
                        insert_scoped(&mut gvn, &mut undo, fk, inst.result);
                        continue;
                    }

                    let key = match &inst.op {
                        InstOp::SliceLen(s) => Some(GvnKey::SliceLen(*s)),
                        InstOp::SliceDataPtr { slice, elem_stride } => {
                            Some(GvnKey::SliceDataPtr(*slice, *elem_stride))
                        }
                        InstOp::Intrinsic { op, args } if inst.effect.is_pure() && args.len() == 2 => {
                            Some(GvnKey::Bin(*op, args[0], args[1], inst.ty.clone()))
                        }
                        InstOp::Intrinsic { op, args } if inst.effect.is_pure() && args.len() == 1 => {
                            Some(GvnKey::Un(*op, args[0], inst.ty.clone()))
                        }
                        InstOp::Select {
                            cond,
                            then_val,
                            else_val,
                        } => Some(GvnKey::Select(*cond, *then_val, *else_val)),
                        _ => None,
                    };
                    if let Some(k) = key {
                        if let Some(&prev_v) = gvn.table.get(&k) {
                            gvn.repl.insert(inst.result, prev_v);
                            inst.op = InstOp::Copy(prev_v);
                            inst.effect = EffectSet::PURE;
                            report.gvn_eliminated += 1;
                            continue;
                        }
                        insert_scoped(&mut gvn, &mut undo, k, inst.result);
                    }
                }
                rewrite_term(&mut bb.term, &gvn.repl);

                stack.push(GvnStep::Exit(undo));
                for &child in dom.children_of(bid).iter().rev() {
                    stack.push(GvnStep::Enter(child));
                }
            }
        }
    }
}

/// Pass 6: Escape Analysis, Stack-Allocation Eligibility, and Write-Barrier Elision.
fn pass_escape_and_write_barriers(func: &mut SsaFunction, report: &mut OptReport) {
    let mut escaped: HashSet<ValueId> = HashSet::new();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                InstOp::CallDirect { args, .. }
                | InstOp::CallIndirect { args, .. }
                | InstOp::MakeClosure { captures: args, .. }
                | InstOp::MakeVau { captures: args, .. } => {
                    for &a in args {
                        escaped.insert(a);
                    }
                }
                InstOp::CaptureEnv { entries } => {
                    for (_, _, _, v) in entries {
                        escaped.insert(*v);
                    }
                }
                InstOp::StoreField { value, .. }
                | InstOp::PatchClosureCapture { value, .. }
                | InstOp::CheckedStore { value, .. }
                | InstOp::UncheckedStore { value, .. }
                | InstOp::StoreGlobal(_, value)
                | InstOp::Box { value, .. } => {
                    escaped.insert(*value);
                }
                InstOp::Intrinsic { op, args } => {
                    // Intrinsics that can store, compare identity of, or export references escape their operands.
                    if matches!(
                        op,
                        Intrinsic::CellNew
                            | Intrinsic::CellSet
                            | Intrinsic::BufNew
                            | Intrinsic::BufSet
                            | Intrinsic::SliceSet
                            | Intrinsic::SliceFill
                            | Intrinsic::ArraySet
                            | Intrinsic::MakeArray
                            | Intrinsic::Identical
                            | Intrinsic::StructuralEq
                            | Intrinsic::IdentityHash
                            | Intrinsic::ChanSend
                            | Intrinsic::SpawnTask
                            | Intrinsic::SpawnIsolate
                            | Intrinsic::ScopeSpawn
                            | Intrinsic::EnvDefine
                            | Intrinsic::Print
                            | Intrinsic::Println
                            | Intrinsic::Eprint
                            | Intrinsic::Eprintln
                            | Intrinsic::NativeIsolateExport
                            | Intrinsic::NativeJitCall
                            | Intrinsic::Eval
                            | Intrinsic::EvalCapture
                    ) {
                        for &a in args {
                            escaped.insert(a);
                        }
                    }
                }
                _ => {}
            }
        }
        match &bb.term {
            Terminator::Return(v) | Terminator::Raise(v) => {
                escaped.insert(*v);
            }
            Terminator::TailCallDirect { args, .. } | Terminator::TailCallIndirect { args, .. } => {
                for &a in args {
                    escaped.insert(a);
                }
            }
            _ => {}
        }
    }

    // Fixed-point propagation of escape through Copy, Select, block parameters,
    // and container allocations (if a container escapes, its fields escape).
    loop {
        let before = escaped.len();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if !escaped.contains(&inst.result) {
                    continue;
                }
                match &inst.op {
                    InstOp::Copy(src) => {
                        escaped.insert(*src);
                    }
                    InstOp::Select { then_val, else_val, .. } => {
                        escaped.insert(*then_val);
                        escaped.insert(*else_val);
                    }
                    InstOp::AllocRecord { fields, .. } | InstOp::AllocSum { fields, .. } => {
                        for &f in fields {
                            escaped.insert(f);
                        }
                    }
                    _ => {}
                }
            }
            match &bb.term {
                Terminator::Jump { target, args } => {
                    let params = &func.blocks[target.0 as usize].params;
                    for ((p, _), &a) in params.iter().zip(args.iter()) {
                        if escaped.contains(p) {
                            escaped.insert(a);
                        }
                    }
                }
                Terminator::Branch { then_bb, then_args, else_bb, else_args, .. } => {
                    let tp = &func.blocks[then_bb.0 as usize].params;
                    for ((p, _), &a) in tp.iter().zip(then_args.iter()) {
                        if escaped.contains(p) {
                            escaped.insert(a);
                        }
                    }
                    let ep = &func.blocks[else_bb.0 as usize].params;
                    for ((p, _), &a) in ep.iter().zip(else_args.iter()) {
                        if escaped.contains(p) {
                            escaped.insert(a);
                        }
                    }
                }
                Terminator::Switch { cases, default, .. } => {
                    for (_, target, args) in cases {
                        let params = &func.blocks[target.0 as usize].params;
                        for ((p, _), &a) in params.iter().zip(args.iter()) {
                            if escaped.contains(p) {
                                escaped.insert(a);
                            }
                        }
                    }
                    let dp = &func.blocks[default.0.0 as usize].params;
                    for ((p, _), &a) in dp.iter().zip(default.1.iter()) {
                        if escaped.contains(p) {
                            escaped.insert(a);
                        }
                    }
                }
                _ => {}
            }
        }
        if escaped.len() == before {
            break;
        }
    }

    // Identify non-escaping `AllocRecord`s whose ONLY remaining uses (if any) are `StoreField`
    // writes into that dead record (i.e. all `LoadField`s were forwarded by SRA).
    // Only those records can soundly drop `Effect::Alloc` (so DCE deletes them and their stores);
    // any record with remaining `LoadField` or other uses still allocates on the heap at runtime!
    let mut has_non_store_use: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                InstOp::StoreField { obj: _, value, .. } => {
                    has_non_store_use.insert(*value);
                }
                _ => visit_inst_operands(&inst.op, |v| {
                    has_non_store_use.insert(v);
                }),
            }
        }
        visit_term_operands(&bb.term, |v| {
            has_non_store_use.insert(v);
        });
    }
    let mut dead_records: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if matches!(inst.op, InstOp::AllocRecord { .. })
                && !escaped.contains(&inst.result)
                && !has_non_store_use.contains(&inst.result)
            {
                dead_records.insert(inst.result);
            }
        }
    }

    for bb in &mut func.blocks {
        // Track objects freshly allocated in THIS basic block with ZERO intervening GC safepoints
        // (guaranteed to still live in the nursery so write barriers on them are provably redundant!).
        let mut nursery_local: HashSet<ValueId> = HashSet::new();
        for inst in &mut bb.insts {
            match &mut inst.op {
                InstOp::AllocRecord { fields, .. } => {
                    if dead_records.contains(&inst.result) {
                        inst.effect = EffectSet::PURE;
                        report.stack_allocs_promoted += 1;
                    } else {
                        nursery_local.clear();
                        if fields.len() <= 32 {
                            nursery_local.insert(inst.result);
                        }
                    }
                }
                InstOp::StoreField {
                    obj,
                    needs_write_barrier,
                    ..
                } => {
                    if dead_records.contains(obj) {
                        inst.op = InstOp::Const(SsaConst::Unit);
                        inst.effect = EffectSet::PURE;
                    } else if *needs_write_barrier && nursery_local.contains(obj) {
                        *needs_write_barrier = false;
                        report.write_barriers_elided += 1;
                    }
                }
                _ => {
                    if inst.effect.contains(Effect::Alloc)
                        || inst.effect.contains(Effect::Suspend)
                        || matches!(
                            inst.op,
                            InstOp::PushExtent { .. }
                                | InstOp::PopExtent
                                | InstOp::CallDirect { .. }
                                | InstOp::CallIndirect { .. }
                                | InstOp::TryCatch { .. }
                                | InstOp::WithDelimiter { .. }
                                | InstOp::CallCC { .. }
                                | InstOp::Operate { .. }
                        )
                    {
                        nursery_local.clear();
                    }
                }
            }
        }
    }
}

/// Pass 7: Sound Loop Vectorization & Idiom Recognition.
fn pass_detect_vectorizable_loops(func: &mut SsaFunction, report: &mut OptReport) {
    func.vectorizable_loops.clear();
    func.vector_idioms.clear();
    if !func.blocks.iter().flat_map(|b| &b.insts)
        .any(|inst| match inst.op {
            InstOp::UncheckedLoad { .. } | InstOp::UncheckedStore { .. } => true,
            InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. } => func.blocks.len() == 4,
            _ => false,
        })
    {
        return;
    }
    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    if loops.is_empty() {
        return;
    }
    let preds = func.predecessors();

    // Index instruction defs & constants
    let mut defs = HashMap::new();
    let mut const_i64: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            defs.insert(inst.result, inst);
            if let InstOp::Const(ref c) = inst.op {
                if let Some(v) = const_as_i64(c) {
                    const_i64.insert(inst.result, v);
                }
            }
        }
    }

    for lp in loops {
        // This idiom has a guarded native path and keeps the checked scalar
        // loop for overlaps or bounds failures. Prove it before the general
        // safepoint/Raise filter, without relaxing that filter for other loops.
        if let Some(idiom) = recognize_affine_transform(func, &lp, &defs) {
            func.vectorizable_loops.push(lp.header);
            func.vector_idioms.push(idiom);
            report.vectorizable_loops += 1;
            report.vector_idioms_detected += 1;
            continue;
        }

        let mut has_unchecked_mem = false;
        let mut has_hazard = false;
        for &b in &lp.body {
            for inst in &func.block(b).insts {
                if !inst.effect.is_safepoint_free() || inst.effect.contains(Effect::Raise) {
                    has_hazard = true;
                }
                if matches!(
                    inst.op,
                    InstOp::UncheckedLoad { .. } | InstOp::UncheckedStore { .. }
                ) {
                    has_unchecked_mem = true;
                }
            }
        }
        if !has_unchecked_mem || has_hazard {
            continue;
        }

        func.vectorizable_loops.push(lp.header);
        report.vectorizable_loops += 1;

        // Try recognizing exact vector idioms with 100% soundness checks!
        if let Some(idiom) = recognize_loop_idiom(func, &lp, &preds, &defs, &const_i64)
            .or_else(|| recognize_byte_find_scan(func, &lp, &preds, &defs, &const_i64))
        {
            func.vector_idioms.push(idiom);
            report.vector_idioms_detected += 1;
        }
    }
}

fn recognize_affine_transform(
    func: &SsaFunction,
    lp: &flisp_ir::NaturalLoop,
    defs: &HashMap<ValueId, &SsaInst>,
) -> Option<LoopVectorIdiom> {
    // The fast path returns directly. There must be no other path to a
    // side effect or a second loop, and no carried state besides the index.
    let [latch_id] = lp.latches.as_slice() else { return None };
    let entry = func.block(BlockId(0));
    let header = func.block(lp.header);
    let latch = func.block(*latch_id);
    if func.blocks.len() != 4 || func.ret_ty != Type::Unit || lp.body.len() != 2
        || lp.body.contains(&entry.id) || !entry.params.is_empty() || !latch.params.is_empty()
    {
        return None;
    }
    let &[(iv, Type::Int(IntWidth::USize))] = header.params.as_slice() else { return None };
    let Terminator::Jump { target, args } = &entry.term else { return None };
    let &[start] = args.as_slice() else { return None };
    if *target != header.id {
        return None;
    }
    let Terminator::Jump { target, args } = &latch.term else { return None };
    let &[next] = args.as_slice() else { return None };
    if *target != header.id {
        return None;
    }
    let Terminator::Branch { cond, then_bb, then_args, else_bb, else_args } = &header.term
    else { return None };
    if *then_bb != latch.id || *else_bb == entry.id || lp.body.contains(else_bb)
        || !then_args.is_empty() || !else_args.is_empty()
    {
        return None;
    }
    let exit = func.block(*else_bb);
    let Terminator::Return(rv) = exit.term else { return None };
    let returned = defs.get(&rv)?;
    if !exit.params.is_empty() || returned.ty != Type::Unit
        || !matches!(returned.op, InstOp::Const(SsaConst::Unit))
    {
        return None;
    }

    let usize_const = |id, bits| matches!(defs.get(&id),
        Some(inst) if inst.ty == Type::Int(IntWidth::USize)
            && matches!(inst.op, InstOp::Const(SsaConst::UInt(v, IntWidth::USize)) if v == bits));
    let test = header.insts.iter().find(|inst| inst.result == *cond)?;
    let InstOp::Intrinsic { op, args } = &test.op else { return None };
    let &[test_iv, stop] = args.as_slice() else { return None };
    if test_iv != iv || test.ty != Type::Bool {
        return None;
    }
    let (len, backward, index) = match op {
        Intrinsic::Lt if usize_const(start, 0) => (stop, false, iv),
        Intrinsic::Gt if usize_const(stop, 0) => (start, true, next),
        _ => return None,
    };
    let len_inst = entry.insts.iter().find(|inst| inst.result == len)?;
    let InstOp::SliceLen(src) = len_inst.op else { return None };
    if len_inst.ty != Type::Int(IntWidth::USize) {
        return None;
    }
    let step = latch.insts.iter().find(|inst| inst.result == next)?;
    let InstOp::Intrinsic { op, args } = &step.op else { return None };
    let &[a, b] = args.as_slice() else { return None };
    if step.ty != Type::Int(IntWidth::USize) || !(match op {
        Intrinsic::IntAdd if !backward => (a == iv && usize_const(b, 1)) || (b == iv && usize_const(a, 1)),
        Intrinsic::IntSub if backward => a == iv && usize_const(b, 1),
        _ => false,
    }) {
        return None;
    }

    let qword = |ty: &Type| matches!(ty, Type::Int(IntWidth::I64 | IntWidth::U64));
    let param_ty = |id| func.params.iter().find(|(v, _)| *v == id).map(|(_, ty)| ty);
    let base_slice = |ptr| {
        let inst = defs.get(&ptr)?;
        match inst.op {
            InstOp::SliceDataPtr { slice, elem_stride: 8 } if inst.ty == Type::Int(IntWidth::USize) => Some(slice),
            _ => None,
        }
    };
    let load = latch.insts.iter().find(|inst|
        matches!(inst.op, InstOp::CheckedLoad { .. } | InstOp::UncheckedLoad { .. }))?;
    let (load_slice, load_index, load_ty, load_ptr, load_effect) = match &load.op {
        InstOp::CheckedLoad { slice, index, elem_ty } =>
            (*slice, *index, elem_ty, None, EffectSet::READ.union(EffectSet::RAISE)),
        InstOp::UncheckedLoad { base_ptr, index, elem_stride: 8, elem_ty } =>
            (base_slice(*base_ptr)?, *index, elem_ty, Some(*base_ptr), EffectSet::READ),
        _ => return None,
    };
    if load_slice != src || load_index != index || !qword(load_ty) || load.ty != *load_ty
        || !matches!(param_ty(src)?, Type::Slice(elem) | Type::ReadSlice(elem) if **elem == *load_ty)
    {
        return None;
    }
    let store = latch.insts.iter().find(|inst|
        matches!(inst.op, InstOp::CheckedStore { .. } | InstOp::UncheckedStore { .. }))?;
    let (dst, store_index, value, store_ty, store_ptr, store_effect) = match &store.op {
        InstOp::CheckedStore { slice, index, value, elem_ty } =>
            (*slice, *index, *value, elem_ty, None, EffectSet::WRITE.union(EffectSet::RAISE)),
        InstOp::UncheckedStore { base_ptr, index, value, elem_stride: 8, elem_ty } =>
            (base_slice(*base_ptr)?, *index, *value, elem_ty, Some(*base_ptr), EffectSet::WRITE),
        _ => return None,
    };
    if store_index != index || !qword(store_ty) || defs.get(&value)?.ty != *store_ty
        || store.ty != Type::Unit || !matches!(param_ty(dst)?, Type::Slice(elem) if **elem == *store_ty)
    {
        return None;
    }

    // Permit only these two memory sites and total primitive operations.
    // Effect summaries alone would miss pure calls that may never return,
    // and allowing another allocation, read, write or trap could erase it.
    for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
        let allowed = match inst.result {
            id if id == load.result => inst.effect.is_subeffect_of(load_effect),
            id if id == store.result => inst.effect.is_subeffect_of(store_effect),
            id if [len, *cond, next].contains(&id) || Some(id) == load_ptr || Some(id) == store_ptr =>
                inst.effect.is_pure(),
            _ => inst.effect.is_pure() && match &inst.op {
                InstOp::Const(SsaConst::Int(..) | SsaConst::UInt(..) | SsaConst::Unit | SsaConst::Bool(_)) => true,
                InstOp::Intrinsic { op: Intrinsic::IntAdd | Intrinsic::IntSub | Intrinsic::IntMul, args } =>
                    qword(&inst.ty) && args.len() == 2,
                _ => false,
            },
        };
        if !allowed {
            return None;
        }
    }

    let constant = |id| {
        let inst = defs.get(&id)?;
        match &inst.op {
            InstOp::Const(c @ (SsaConst::Int(_, IntWidth::I64) | SsaConst::UInt(_, IntWidth::U64)))
                if qword(&inst.ty) => const_as_i64(c).map(|c| c as u64),
            _ => None,
        }
    };
    let (scale, bias) = recognize_affine_map(&latch.insts, value, defs, constant, |inst| inst.result == load.result)?;
    Some(LoopVectorIdiom::U64AffineTransform { header: header.id, dst, src, backward, scale, bias })
}

fn qword_cast_source(inst: &SsaInst, defs: &HashMap<ValueId, &SsaInst>) -> Option<ValueId> {
    let InstOp::Intrinsic { op: Intrinsic::IntCast, args } = &inst.op else { return None; };
    let [src] = args.as_slice() else { return None; };
    let qword = |ty: &Type| matches!(ty, Type::Int(IntWidth::I64 | IntWidth::U64));
    (qword(&inst.ty) && qword(&defs.get(src)?.ty)).then_some(*src)
}

/// Recognize wrapping `a*x + b` in the 64-bit ring, where `x` is the
/// caller-proven element load. Instruction order is SSA definition order.
fn recognize_affine_map(
    insts: &[SsaInst],
    rhs: ValueId,
    defs: &HashMap<ValueId, &SsaInst>,
    constant: impl Fn(ValueId) -> Option<u64>,
    is_element_load: impl Fn(&SsaInst) -> bool,
) -> Option<(u64, u64)> {
    if defs.get(&rhs).is_some_and(|inst| is_element_load(inst)) {
        return Some((1, 0));
    }
    let mut terms = HashMap::<_, (u64, u64)>::new();
    for inst in insts {
        if !matches!(inst.ty, Type::Int(IntWidth::I64 | IntWidth::U64)) {
            continue;
        }
        let value = |id| terms.get(&id).copied().or_else(|| constant(id).map(|c| (0, c)));
        let term = match &inst.op {
            InstOp::Intrinsic { op, args } => match args.as_slice() {
                &[_] => qword_cast_source(inst, defs).and_then(value),
                &[x, y] => value(x).zip(value(y)).and_then(|((a, b), (c, d))| match op {
                    Intrinsic::IntAdd => Some((a.wrapping_add(c), b.wrapping_add(d))),
                    Intrinsic::IntSub => Some((a.wrapping_sub(c), b.wrapping_sub(d))),
                    Intrinsic::IntMul if c == 0 => Some((a.wrapping_mul(d), b.wrapping_mul(d))),
                    Intrinsic::IntMul if a == 0 => Some((c.wrapping_mul(b), d.wrapping_mul(b))),
                    _ => None,
                }),
                _ => None,
            },
            _ if is_element_load(inst) => Some((1, 0)),
            _ => None,
        };
        if let Some(term) = term {
            terms.insert(inst.result, term);
        }
    }
    terms.remove(&rhs)
}

fn clipped_qword(
    mut rhs: ValueId, defs: &HashMap<ValueId, &SsaInst>, constants: &HashMap<ValueId, i64>,
) -> Option<ValueId> {
    while let Some(src) = qword_cast_source(defs.get(&rhs)?, defs) {
        rhs = src;
    }
    let select = defs.get(&rhs)?;
    let InstOp::Select { cond, then_val, else_val } = select.op else { return None; };
    if select.ty != Type::Int(IntWidth::I64) { return None; }
    let zero = |id| constants.get(&id) == Some(&0);
    let (input, keep_when_true) = if zero(else_val) {
        (then_val, true)
    } else if zero(then_val) {
        (else_val, false)
    } else {
        return None;
    };
    let InstOp::Intrinsic { op, args } = &defs.get(&cond)?.op else { return None; };
    let [lhs, rhs] = args.as_slice() else { return None; };
    // At zero the two choices are equal, so strict and inclusive comparisons
    // have the same result. The sign test must be on the value being selected.
    let tests_nonnegative = match op {
        Intrinsic::Gt | Intrinsic::Ge if *lhs == input && zero(*rhs) => true,
        Intrinsic::Lt | Intrinsic::Le if *rhs == input && zero(*lhs) => true,
        Intrinsic::Lt | Intrinsic::Le if *lhs == input && zero(*rhs) => false,
        Intrinsic::Gt | Intrinsic::Ge if *rhs == input && zero(*lhs) => false,
        _ => return None,
    };
    (keep_when_true == tests_nonnegative).then_some(input)
}

fn recognize_loop_idiom(
    func: &SsaFunction,
    lp: &flisp_ir::NaturalLoop,
    preds: &[Vec<BlockId>],
    defs: &HashMap<ValueId, &SsaInst>,
    const_i64: &HashMap<ValueId, i64>,
) -> Option<LoopVectorIdiom> {
    // Requires single preheader & single latch block (`body_bb`)
    let preheaders: Vec<BlockId> = preds[lp.header.0 as usize]
        .iter()
        .copied()
        .filter(|p| !lp.body.contains(p))
        .collect();
    if preheaders.len() != 1 || lp.latches.len() != 1 {
        return None;
    }
    let preheader = preheaders[0];
    let latch = lp.latches[0];

    // Header must branch on `Lt(iv, SliceLen(slice_param))` -> (latch, exit_bb)
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
        ..
    } = func.block(lp.header).term
    else {
        return None;
    };
    if then_bb != latch {
        return None;
    }
    let cond_inst = defs.get(&cond)?;
    let InstOp::Intrinsic {
        op: Intrinsic::Lt,
        args: ref cargs,
    } = cond_inst.op
    else {
        return None;
    };
    if cargs.len() != 2 {
        return None;
    }
    let (iv, bound) = (cargs[0], cargs[1]);
    let InstOp::SliceLen(slice_param) = defs.get(&bound)?.op else {
        return None;
    };
    // Verify `slice_param` is a function slice parameter
    let slice_ty = func
        .params
        .iter()
        .find(|(v, _)| *v == slice_param)
        .map(|(_, t)| t)?;

    // Header must have 2 params: (iv, acc)
    let hparams = &func.block(lp.header).params;
    if hparams.len() != 2 {
        return None;
    }
    let iv_idx = hparams.iter().position(|(v, _)| *v == iv)?;
    let acc_idx = 1 - iv_idx;
    let acc = hparams[acc_idx].0;

    // Preheader must initialize `iv = 0` and `acc = init_acc`
    let Terminator::Jump {
        target: ph_t,
        args: ref ph_args,
    } = func.block(preheader).term
    else {
        return None;
    };
    if ph_t != lp.header || ph_args.len() != 2 {
        return None;
    }
    if const_i64.get(&ph_args[iv_idx]) != Some(&0) {
        return None;
    }
    let init_acc = ph_args[acc_idx];

    // Exit block must directly return `acc`
    if !matches!(func.block(else_bb).term, Terminator::Return(rv) if rv == acc) {
        return None;
    }
    // The backend replaces the entire function, not just the latch.
    if preheader != BlockId(0) || lp.body.len() != 2
        || !matches!(hparams[acc_idx].1, Type::Int(IntWidth::I64 | IntWidth::U64))
        || [preheader, lp.header, latch, else_bb].iter().flat_map(|&b| &func.block(b).insts)
            .any(|inst| {
                !inst.effect.is_subeffect_of(EffectSet::READ)
                    || matches!(
                        inst.op,
                        InstOp::CallDirect { .. }
                            | InstOp::CallIndirect { .. }
                            | InstOp::Operate { .. }
                            | InstOp::TryCatch { .. }
                            | InstOp::WithDelimiter { .. }
                            | InstOp::CallCC { .. }
                            | InstOp::PushExtent { .. }
                            | InstOp::PopExtent
                    )
            })
    {
        return None;
    }

    // Latch must jump back to `header` with `[next_iv, next_acc]` where `next_iv = iv + 1`
    let Terminator::Jump {
        target: l_t,
        args: ref l_args,
    } = func.block(latch).term
    else {
        return None;
    };
    if l_t != lp.header || l_args.len() != 2 {
        return None;
    }
    let next_iv = l_args[iv_idx];
    let next_acc = l_args[acc_idx];

    // Verify `next_iv == IntAdd(iv, 1)`
    let next_iv_ok = match &defs.get(&next_iv)?.op {
        InstOp::Intrinsic {
            op: Intrinsic::IntAdd,
            args,
        } if args.len() == 2 => {
            (args[0] == iv && const_i64.get(&args[1]) == Some(&1))
                || (args[1] == iv && const_i64.get(&args[0]) == Some(&1))
        }
        _ => false,
    };
    if !next_iv_ok {
        return None;
    }

    let element_load = |inst: &SsaInst, stride: u32| matches!(
        inst.op,
        InstOp::UncheckedLoad { base_ptr, index, elem_stride, .. } if index == iv && elem_stride == stride
        && matches!(defs.get(&base_ptr).map(|inst| &inst.op),
            Some(InstOp::SliceDataPtr { slice, .. }) if *slice == slice_param)
    );

    // The byte-count predicate may compare either operand against the load.
    let extract_byte_eq_needle = |cond_v: ValueId| -> Option<ValueId> {
        let eq_inst = defs.get(&cond_v)?;
        let InstOp::Intrinsic {
            op: Intrinsic::Eq,
            args: ref eargs,
        } = eq_inst.op
        else {
            return None;
        };
        if eargs.len() != 2 {
            return None;
        }
        let check_load = |cand: ValueId, other: ValueId| {
            defs.get(&cand).filter(|inst| element_load(inst, 1)).map(|_| other)
        };
        check_load(eargs[0], eargs[1]).or_else(|| check_load(eargs[1], eargs[0]))
    };

    let next_acc_inst = defs.get(&next_acc)?;

    // Idiom 2a: `ByteCountScan` via `next_acc = Select(Eq(buf[i], needle), IntAdd(acc, 1), acc)`
    // (produced from `(if (= (ref buf i) needle) (+ cnt 1) cnt)` after If-Conversion!)
    if matches!(slice_ty, Type::ReadSlice(e) | Type::Slice(e) if **e == Type::Int(IntWidth::U8))
        && let InstOp::Select {
            cond: sel_c,
            then_val,
            else_val,
        } = next_acc_inst.op
    {
        if else_val == acc {
            let is_acc_plus_1 = defs.get(&then_val).is_some_and(|ti| match &ti.op {
                InstOp::Intrinsic {
                    op: Intrinsic::IntAdd,
                    args,
                } if args.len() == 2 => {
                    (args[0] == acc && const_i64.get(&args[1]) == Some(&1))
                        || (args[1] == acc && const_i64.get(&args[0]) == Some(&1))
                }
                _ => false,
            });
            if is_acc_plus_1 {
                if let Some(needle) = extract_byte_eq_needle(sel_c) {
                    let needle_in_loop = lp.body.iter().any(|&b| {
                        func.block(b).params.iter().any(|&(p, _)| p == needle)
                            || func.block(b).insts.iter().any(|i| i.result == needle)
                    });
                    if !needle_in_loop {
                        return Some(LoopVectorIdiom::ByteCountScan {
                            header: lp.header,
                            slice_param,
                            needle,
                            init_cnt: init_acc,
                        });
                    }
                }
            }
        }
    }

    // Verify `next_acc == IntAdd(acc, rhs)` for U64SumReduction and Idiom 2b
    let InstOp::Intrinsic {
        op: Intrinsic::IntAdd,
        args: ref aargs,
    } = next_acc_inst.op
    else {
        return None;
    };
    if aargs.len() != 2 {
        return None;
    }
    let rhs = if aargs[0] == acc {
        aargs[1]
    } else if aargs[1] == acc {
        aargs[0]
    } else {
        return None;
    };

    // Without clipping, the backend can factor the map out of the reduction:
    // sum(a*x + b) = a*sum(x) + count*b in the 64-bit modular ring.
    if matches!(slice_ty, Type::ReadSlice(e) | Type::Slice(e)
        if matches!(**e, Type::Int(IntWidth::U64 | IntWidth::I64)))
    {
        let same_element_load = |inst: &SsaInst| element_load(inst, 8);
        let clipped = clipped_qword(rhs, defs, const_i64);
        let affine = recognize_affine_map(
            &func.block(latch).insts,
            clipped.unwrap_or(rhs),
            defs,
            |id| const_i64.get(&id).map(|&c| c as u64),
            same_element_load,
        );
        if let Some((scale, bias)) = affine.filter(|(scale, _)| *scale != 0) {
            return Some(LoopVectorIdiom::U64SumReduction {
                header: lp.header, slice_param, init_acc, scale, bias, clamp_negative: clipped.is_some(),
            });
        }
    }
    if let Some(rhs_inst) = defs.get(&rhs) {
        if matches!(slice_ty, Type::ReadSlice(e) | Type::Slice(e) if **e == Type::Int(IntWidth::U8))
            && matches!(rhs_inst.ty, Type::Int(IntWidth::U64 | IntWidth::I64))
            && let InstOp::Intrinsic { op: Intrinsic::IntCast, args } = &rhs_inst.op
            && let [byte] = args.as_slice()
            && defs.get(byte).is_some_and(|inst| inst.ty == Type::Int(IntWidth::U8) && element_load(inst, 1))
        {
            return Some(LoopVectorIdiom::ByteSumReduction {
                header: lp.header, slice_param, init_acc,
            });
        }
        // Idiom 2b: `ByteCountScan` -> `rhs = Select(Eq(UncheckedLoad(base, iv, stride=1), needle), 1, 0)`!
        if matches!(slice_ty, Type::ReadSlice(e) | Type::Slice(e) if **e == Type::Int(IntWidth::U8))
            && let InstOp::Select {
                cond: sel_c,
                then_val,
                else_val,
            } = rhs_inst.op
        {
            if const_i64.get(&then_val) == Some(&1) && const_i64.get(&else_val) == Some(&0) {
                if let Some(needle) = extract_byte_eq_needle(sel_c) {
                    let needle_in_loop = lp.body.iter().any(|&b| {
                        func.block(b).params.iter().any(|&(p, _)| p == needle)
                            || func.block(b).insts.iter().any(|i| i.result == needle)
                    });
                    if !needle_in_loop {
                        return Some(LoopVectorIdiom::ByteCountScan {
                            header: lp.header,
                            slice_param,
                            needle,
                            init_cnt: init_acc,
                        });
                    }
                }
            }
        }
    }

    None
}

/// Recognize first-index byte search:
/// `for i in 0..len(bs) { if bs[i] == needle { return i } } return not_found`
fn recognize_byte_find_scan(
    func: &SsaFunction,
    lp: &flisp_ir::NaturalLoop,
    preds: &[Vec<BlockId>],
    defs: &HashMap<ValueId, &SsaInst>,
    const_i64: &HashMap<ValueId, i64>,
) -> Option<LoopVectorIdiom> {
    let preheaders: Vec<BlockId> = preds[lp.header.0 as usize]
        .iter()
        .copied()
        .filter(|p| !lp.body.contains(p))
        .collect();
    if preheaders.len() != 1 || lp.latches.len() != 1 {
        return None;
    }
    let preheader = preheaders[0];
    if preheader != BlockId(0) {
        return None;
    }
    let latch = lp.latches[0];
    let hparams = &func.block(lp.header).params;
    if hparams.len() != 1 {
        return None;
    }
    let (iv, ref iv_ty) = hparams[0];
    if !matches!(iv_ty, Type::Int(IntWidth::USize | IntWidth::I64 | IntWidth::U64)) {
        return None;
    }
    // Preheader must jump to header with `iv = 0`.
    let Terminator::Jump { target: ph_t, args: ref ph_args } = func.block(preheader).term else {
        return None;
    };
    if ph_t != lp.header || ph_args.len() != 1 || const_i64.get(&ph_args[0]) != Some(&0) {
        return None;
    }
    // Header branches on `Lt(iv, SliceLen(slice_param))` -> (check_bb, not_found_bb)
    let Terminator::Branch { cond, then_bb: check_bb, else_bb: not_found_bb, .. } =
        func.block(lp.header).term
    else {
        return None;
    };
    let InstOp::Intrinsic { op: Intrinsic::Lt, args: ref cargs } = defs.get(&cond)?.op else {
        return None;
    };
    if cargs.len() != 2 || cargs[0] != iv {
        return None;
    }
    let InstOp::SliceLen(slice_param) = defs.get(&cargs[1])?.op else {
        return None;
    };
    let slice_ty = func.params.iter().find(|(v, _)| *v == slice_param).map(|(_, t)| t)?;
    if !matches!(slice_ty, Type::ReadSlice(e) | Type::Slice(e) if **e == Type::Int(IntWidth::U8)) {
        return None;
    }
    // `not_found_bb` returns a loop-invariant value `not_found`.
    let Terminator::Return(not_found) = func.block(not_found_bb).term else {
        return None;
    };
    let not_found_in_loop = lp.body.iter().any(|&b| {
        func.block(b).params.iter().any(|&(p, _)| p == not_found)
            || func.block(b).insts.iter().any(|i| i.result == not_found)
    });
    if not_found_in_loop {
        return None;
    }
    if !matches!(func.ret_ty, Type::Int(IntWidth::USize | IntWidth::I64 | IntWidth::U64)) {
        return None;
    }
    // `check_bb` branches on `Eq(bs[iv], needle)` -> (found_bb, step_bb) or `Ne` -> (step_bb, found_bb).
    let Terminator::Branch { cond: eq_c, then_bb: eq_then, else_bb: eq_else, .. } =
        func.block(check_bb).term
    else {
        return None;
    };
    let eq_inst = defs.get(&eq_c)?;
    let (eq_op, eq_args) = match &eq_inst.op {
        InstOp::Intrinsic { op: op @ (Intrinsic::Eq | Intrinsic::Ne), args } if args.len() == 2 => {
            (*op, args)
        }
        _ => return None,
    };
    let is_byte_load = |v: ValueId| -> bool {
        defs.get(&v).is_some_and(|inst| {
            matches!(
                inst.op,
                InstOp::UncheckedLoad { base_ptr, index, elem_stride: 1, .. }
                    if index == iv
                        && matches!(
                            defs.get(&base_ptr).map(|b| &b.op),
                            Some(InstOp::SliceDataPtr { slice, .. }) if *slice == slice_param
                        )
            )
        })
    };
    let needle = if is_byte_load(eq_args[0]) {
        eq_args[1]
    } else if is_byte_load(eq_args[1]) {
        eq_args[0]
    } else {
        return None;
    };
    // Needle must be loop-invariant (function param or constant defined outside the loop).
    let needle_is_param = func.params.iter().any(|(v, _)| *v == needle);
    let needle_is_const = const_i64.contains_key(&needle);
    if !needle_is_param && !needle_is_const {
        return None;
    }
    let (found_bb, step_bb) = if eq_op == Intrinsic::Eq {
        (eq_then, eq_else)
    } else {
        (eq_else, eq_then)
    };
    if step_bb != latch {
        return None;
    }
    // `found_bb` must return `iv` (or `IntCast(iv)`).
    let Terminator::Return(found_v) = func.block(found_bb).term else {
        return None;
    };
    let found_is_iv = found_v == iv
        || defs.get(&found_v).is_some_and(|inst| {
            matches!(
                &inst.op,
                InstOp::Intrinsic { op: Intrinsic::IntCast, args } if args.as_slice() == [iv]
            )
        });
    if !found_is_iv {
        return None;
    }
    // `step_bb` (`latch`) must jump to `lp.header` with `[iv + 1]`.
    let Terminator::Jump { target: l_t, args: ref l_args } = func.block(latch).term else {
        return None;
    };
    if l_t != lp.header || l_args.len() != 1 {
        return None;
    }
    let next_iv_ok = defs.get(&l_args[0]).is_some_and(|inst| {
        matches!(
            &inst.op,
            InstOp::Intrinsic { op: Intrinsic::IntAdd, args }
                if args.len() == 2
                    && ((args[0] == iv && const_i64.get(&args[1]) == Some(&1))
                        || (args[1] == iv && const_i64.get(&args[0]) == Some(&1)))
        )
    });
    if !next_iv_ok {
        return None;
    }
    // All instructions in the function must be read-only, call-free, and safepoint-free.
    if func.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        !inst.effect.is_subeffect_of(EffectSet::READ)
            || matches!(
                inst.op,
                InstOp::CallDirect { .. }
                    | InstOp::CallIndirect { .. }
                    | InstOp::Operate { .. }
                    | InstOp::TryCatch { .. }
                    | InstOp::WithDelimiter { .. }
                    | InstOp::CallCC { .. }
                    | InstOp::PushExtent { .. }
                    | InstOp::PopExtent
            )
    }) {
        return None;
    }
    Some(LoopVectorIdiom::ByteFindScan {
        header: lp.header,
        slice_param,
        needle,
        not_found,
    })
}

/// Pass 7B: General 4x Counted Loop Unrolling with Pointer-Load Hoisting (MLP)
/// and Dual-Accumulator Associative Reduction Splitting.
///
/// Targets compact read-only counted loops (`0..bound` step `+1`) that are not
/// already matched by a specialized SIMD vector idiom and contain slice/field loads.
fn pass_unroll_counted_loops(func: &mut SsaFunction, _report: &mut OptReport) {
    let specialized_headers: HashSet<BlockId> = func
        .vector_idioms
        .iter()
        .filter_map(|idiom| match idiom {
            LoopVectorIdiom::U64SumReduction { header, .. }
            | LoopVectorIdiom::ByteSumReduction { header, .. }
            | LoopVectorIdiom::ByteCountScan { header, .. }
            | LoopVectorIdiom::ByteFindScan { header, .. }
            | LoopVectorIdiom::U64AffineTransform { header, .. } => Some(*header),
        })
        .collect();

    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    if loops.is_empty() {
        return;
    }
    let preds = func.predecessors();

    let mut const_i64: HashMap<ValueId, i64> = HashMap::new();
    let mut def_loc: HashMap<ValueId, (BlockId, usize)> = HashMap::new();
    for bb in &func.blocks {
        for (iidx, inst) in bb.insts.iter().enumerate() {
            def_loc.insert(inst.result, (bb.id, iidx));
            if let InstOp::Const(ref c) = inst.op {
                if let Some(v) = const_as_i64(c) {
                    const_i64.insert(inst.result, v);
                }
            }
        }
    }

    let mut touched_blocks: HashSet<BlockId> = HashSet::new();
    for lp in loops {
        if specialized_headers.contains(&lp.header) || lp.body.len() != 2 || lp.latches.len() != 1 {
            continue;
        }
        let preheaders: Vec<BlockId> = preds[lp.header.0 as usize]
            .iter()
            .copied()
            .filter(|p| !lp.body.contains(p))
            .collect();
        if preheaders.len() != 1 {
            continue;
        }
        let preheader = preheaders[0];
        // Never hoist speculative loads/pointers into a multi-successor branching predecessor.
        if !matches!(func.block(preheader).term, Terminator::Jump { target, .. } if target == lp.header) {
            continue;
        }
        let latch = lp.latches[0];
        if latch == lp.header
            || touched_blocks.contains(&preheader)
            || touched_blocks.contains(&lp.header)
            || touched_blocks.contains(&latch)
        {
            continue;
        }

        // Verify preheader jumps cleanly to header and latch jumps back to header.
        let Terminator::Jump {
            target: ph_t,
            args: ph_args,
        } = func.block(preheader).term.clone()
        else {
            continue;
        };
        if ph_t != lp.header {
            continue;
        }
        let Terminator::Jump {
            target: l_t,
            args: l_args,
        } = func.block(latch).term.clone()
        else {
            continue;
        };
        if l_t != lp.header {
            continue;
        }

        // Verify header has only `cond = Lt(iv, bound)` and branches cleanly to `(latch, exit)`.
        let header_bb = func.block(lp.header);
        if header_bb.params.is_empty() || header_bb.params.len() > 3 || header_bb.insts.len() != 1 {
            continue;
        }
        let Terminator::Branch {
            cond,
            then_bb,
            ref then_args,
            ..
        } = header_bb.term
        else {
            continue;
        };
        if then_bb != latch || !then_args.is_empty() || header_bb.insts[0].result != cond {
            continue;
        }
        let InstOp::Intrinsic {
            op: Intrinsic::Lt,
            args: ref cargs,
        } = header_bb.insts[0].op
        else {
            continue;
        };
        if cargs.len() != 2 {
            continue;
        }
        let (iv, bound) = (cargs[0], cargs[1]);
        let Some(iv_idx) = header_bb.params.iter().position(|(v, _)| *v == iv) else {
            continue;
        };
        // `bound` MUST be loop-invariant so `end2 = bound & !1` in preheader dominates all uses!
        let bound_in_loop = header_bb.params.iter().any(|(v, _)| *v == bound)
            || def_loc.get(&bound).is_some_and(|&(b, _)| lp.body.contains(&b));
        if bound_in_loop {
            continue;
        }
        let iv_width = match header_bb.params[iv_idx].1 {
            Type::Int(w @ (IntWidth::USize | IntWidth::U64 | IntWidth::I64)) => w,
            _ => continue,
        };
        if const_i64.get(&ph_args[iv_idx]) != Some(&0) {
            continue;
        }

        // Verify latch is compact, read-only, safepoint-free, increments iv by +1, and has memory loads.
        let latch_bb = func.block(latch);
        if !latch_bb.params.is_empty() || latch_bb.insts.len() > 16 {
            continue;
        }
        let has_mem_load = latch_bb
            .insts
            .iter()
            .any(|i| matches!(i.op, InstOp::UncheckedLoad { .. } | InstOp::LoadField { .. }));
        let header_inst_defs: HashSet<ValueId> = header_bb.insts.iter().map(|i| i.result).collect();
        let latch_uses_header_inst = latch_bb.insts.iter().any(|i| {
            let mut uses_header = false;
            visit_inst_operands(&i.op, |v| uses_header |= header_inst_defs.contains(&v));
            uses_header
        });
        let latch_safe = has_mem_load
            && !latch_uses_header_inst
            && latch_bb.insts.iter().all(|i| {
                i.effect.is_subeffect_of(EffectSet::READ)
                    && !matches!(
                        i.op,
                        InstOp::CallDirect { .. } | InstOp::CallIndirect { .. }
                    )
            });
        if !latch_safe {
            continue;
        }

        // Verify `l_args[iv_idx] = IntAdd(iv, 1)` defined in `latch`.
        let next_iv = l_args[iv_idx];
        let Some(&(nblk, nidx)) = def_loc.get(&next_iv) else {
            continue;
        };
        if nblk != latch {
            continue;
        }
        let step_ok = match &latch_bb.insts[nidx].op {
            InstOp::Intrinsic {
                op: Intrinsic::IntAdd,
                args,
            } if args.len() == 2 => {
                (args[0] == iv && const_i64.get(&args[1]) == Some(&1))
                    || (args[1] == iv && const_ints_eq(&const_i64, args[0], 1))
            }
            _ => false,
        };
        if !step_ok {
            continue;
        }

        let hparams = header_bb.params.clone();
        let latch_insts = latch_bb.insts.clone();
        let cond_origin = header_bb.insts[0].origin;

        // Build 3 new blocks: `unroll_hdr`, `unroll_body`, `tail_preheader` (2x unrolled,
        // halving loop branch/increment overhead while keeping register pressure minimal!).
        let u_hdr_id = BlockId(func.blocks.len() as u32);
        let u_body_id = BlockId(func.blocks.len() as u32 + 1);
        let tail_ph_id = BlockId(func.blocks.len() as u32 + 2);

        let make_iv_const = |v: u64| -> SsaConst {
            if iv_width.is_signed() {
                SsaConst::Int(v as i64, iv_width)
            } else {
                SsaConst::UInt(v, iv_width)
            }
        };

        // Preheader: compute `end2 = bound & !1`, constants `1, 2`, and jump to `unroll_hdr`.
        let c_mask = func.fresh_value();
        let end2 = func.fresh_value();
        let c1 = func.fresh_value();
        let c2 = func.fresh_value();
        let iv_ty = Type::Int(iv_width);
        {
            let ph = func.block_mut(preheader);
            ph.insts.push(SsaInst {
                result: c_mask,
                ty: iv_ty.clone(),
                op: InstOp::Const(make_iv_const(!1u64)),
                effect: EffectSet::PURE,
                origin: OriginId::DUMMY,
            });
            ph.insts.push(SsaInst {
                result: end2,
                ty: iv_ty.clone(),
                op: InstOp::Intrinsic {
                    op: Intrinsic::BitAnd,
                    args: vec![bound, c_mask],
                },
                effect: EffectSet::PURE,
                origin: OriginId::DUMMY,
            });
            for (cv, val) in [(c1, 1u64), (c2, 2)] {
                ph.insts.push(SsaInst {
                    result: cv,
                    ty: iv_ty.clone(),
                    op: InstOp::Const(make_iv_const(val)),
                    effect: EffectSet::PURE,
                    origin: OriginId::DUMMY,
                });
            }
        }

        // Create unrolled header params & preheader jump args.
        let mut u_hdr_params: Vec<(ValueId, Type)> = Vec::new();
        let mut u_init_args: Vec<ValueId> = Vec::new();
        let mut param_map: Vec<ValueId> = vec![ValueId(0); hparams.len()];

        for (pidx, &(_, ref pty)) in hparams.iter().enumerate() {
            let v0 = func.fresh_value();
            u_hdr_params.push((v0, pty.clone()));
            u_init_args.push(ph_args[pidx]);
            param_map[pidx] = v0;
        }
        func.block_mut(preheader).term = Terminator::Jump {
            target: u_hdr_id,
            args: u_init_args,
        };

        let u_iv = param_map[iv_idx];
        let u_cond = func.fresh_value();
        let u_hdr_block = flisp_ir::BasicBlock {
            id: u_hdr_id,
            params: u_hdr_params,
            insts: vec![SsaInst {
                result: u_cond,
                ty: Type::Bool,
                op: InstOp::Intrinsic {
                    op: Intrinsic::Lt,
                    args: vec![u_iv, end2],
                },
                effect: EffectSet::PURE,
                origin: cond_origin,
            }],
            term: Terminator::Branch {
                cond: u_cond,
                then_bb: u_body_id,
                then_args: vec![],
                else_bb: tail_ph_id,
                else_args: vec![],
            },
        };

        // Build `unroll_body`: 2 lanes sequentially (minimal live registers; OoO ROB overlaps loads).
        let mut body_insts: Vec<SsaInst> = Vec::new();
        let iv1 = func.fresh_value();
        body_insts.push(SsaInst {
            result: iv1,
            ty: iv_ty.clone(),
            op: InstOp::Intrinsic {
                op: Intrinsic::IntAdd,
                args: vec![u_iv, c1],
            },
            effect: EffectSet::PURE,
            origin: OriginId::DUMMY,
        });
        let u_next_iv = func.fresh_value();
        body_insts.push(SsaInst {
            result: u_next_iv,
            ty: iv_ty.clone(),
            op: InstOp::Intrinsic {
                op: Intrinsic::IntAdd,
                args: vec![u_iv, c2],
            },
            effect: EffectSet::PURE,
            origin: OriginId::DUMMY,
        });
        let lane_ivs = [u_iv, iv1];
        let lane_next_ivs = [iv1, u_next_iv];
        let mut cur_state = param_map.clone();

        for lane in 0..2 {
            let mut lmap: HashMap<ValueId, ValueId> = HashMap::new();
            lmap.insert(iv, lane_ivs[lane]);
            lmap.insert(next_iv, lane_next_ivs[lane]);
            for (pidx, &(pv, _)) in hparams.iter().enumerate() {
                if pidx != iv_idx {
                    lmap.insert(pv, cur_state[pidx]);
                }
            }
            for (iidx, src_inst) in latch_insts.iter().enumerate() {
                if iidx == nidx {
                    continue;
                }
                let nv = func.fresh_value();
                let mut cloned = src_inst.clone();
                cloned.result = nv;
                rewrite_operands(&mut cloned.op, &lmap);
                lmap.insert(src_inst.result, nv);
                body_insts.push(cloned);
            }
            for pidx in 0..hparams.len() {
                if pidx != iv_idx {
                    cur_state[pidx] = lmap.get(&l_args[pidx]).copied().unwrap_or(l_args[pidx]);
                }
            }
        }

        let mut u_back_args: Vec<ValueId> = Vec::new();
        for pidx in 0..hparams.len() {
            if pidx == iv_idx {
                u_back_args.push(u_next_iv);
            } else {
                u_back_args.push(cur_state[pidx]);
            }
        }
        let u_body_block = flisp_ir::BasicBlock {
            id: u_body_id,
            params: vec![],
            insts: body_insts,
            term: Terminator::Jump {
                target: u_hdr_id,
                args: u_back_args,
            },
        };

        let tail_ph_block = flisp_ir::BasicBlock {
            id: tail_ph_id,
            params: vec![],
            insts: vec![],
            term: Terminator::Jump {
                target: lp.header,
                args: param_map,
            },
        };

        func.blocks.push(u_hdr_block);
        func.blocks.push(u_body_block);
        func.blocks.push(tail_ph_block);
        touched_blocks.insert(preheader);
        touched_blocks.insert(lp.header);
        touched_blocks.insert(latch);
    }
}

fn const_ints_eq(map: &HashMap<ValueId, i64>, v: ValueId, target: i64) -> bool {
    map.get(&v) == Some(&target)
}

/// Pass 8: Copy Propagation & Linear O(N) Def-Use Worklist Dead Code Elimination (DCE).
fn pass_dce(func: &mut SsaFunction, report: &mut OptReport) {
    // 1. Transitive copy propagation
    let mut copies: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let InstOp::Copy(src) = inst.op {
                let mut root = src;
                let mut guard = 0;
                while let Some(&next) = copies.get(&root) {
                    if next == root || guard > 64 {
                        break;
                    }
                    root = next;
                    guard += 1;
                }
                copies.insert(inst.result, root);
            }
        }
    }
    if !copies.is_empty() {
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                rewrite_operands(&mut inst.op, &copies);
            }
            rewrite_term(&mut bb.term, &copies);
        }
    }

    dce::eliminate_dead_values(func, report);
}

/// Module-wide interprocedural fixed-point effect refinement (including self-recursion).
fn refine_module_effects(module: &mut SsaModule) {
    let n = module.functions.len();
    if n == 0 {
        return;
    }
    // Build direct call graph and compute local (non-direct-call) effect floors once per function.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut local_effects: Vec<EffectSet> = Vec::with_capacity(n);
    for (fi, func) in module.functions.iter().enumerate() {
        if !func.has_body() {
            local_effects.push(func.effects);
            continue;
        }
        let mut eff = EffectSet::PURE;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst.op {
                    InstOp::CallDirect { func: callee, .. } => {
                        let ci = callee.0 as usize;
                        if ci != fi && ci < n {
                            adj[fi].push(ci);
                        }
                    }
                    _ => eff = eff.union(inst.effect),
                }
            }
            match bb.term {
                Terminator::Raise(_) => eff = eff.union(EffectSet::RAISE),
                Terminator::TailCallDirect { func: callee, .. } => {
                    let ci = callee.0 as usize;
                    if ci != fi && ci < n {
                        adj[fi].push(ci);
                    }
                }
                Terminator::TailCallIndirect { .. } => {
                    eff = eff.union(func.effects);
                }
                _ => {}
            }
        }
        local_effects.push(eff);
    }

    // Bottom-up Tarjan SCC propagation: acyclic functions converge in O(1); cyclic SCCs
    // union their component effects in a single pass.
    let mut effects = local_effects;
    flisp_common::graph::for_each_component(&adj, |scc| {
        if scc.len() == 1 {
            let fi = scc[0];
            if module.functions[fi].has_body() {
                let mut eff = effects[fi];
                for &ci in &adj[fi] {
                    eff = eff.union(effects[ci]);
                }
                effects[fi] = eff;
            }
        } else {
            let mut scc_eff = EffectSet::PURE;
            for &fi in scc {
                scc_eff = scc_eff.union(effects[fi]);
                for &ci in &adj[fi] {
                    scc_eff = scc_eff.union(effects[ci]);
                }
            }
            for &fi in scc {
                if module.functions[fi].has_body() {
                    effects[fi] = scc_eff;
                }
            }
        }
    });

    for fi in 0..n {
        if !module.functions[fi].has_body() {
            continue;
        }
        for bb in &mut module.functions[fi].blocks {
            for inst in &mut bb.insts {
                if let InstOp::CallDirect { func: callee, .. } = inst.op {
                    let ci = callee.0 as usize;
                    if ci < n {
                        inst.effect = effects[ci];
                    }
                }
            }
        }
        module.functions[fi].effects = effects[fi];
        if effects[fi].allows_native_entry() {
            module.functions[fi].entry_conv = EntryConvention::TypedNative;
        }
    }
}

// ---- Helpers ----

fn get_all_edge_args(term: &Terminator, target: BlockId, pidx: usize) -> Vec<ValueId> {
    let mut out = Vec::new();
    match term {
        Terminator::Jump { target: t, args } if *t == target => {
            if let Some(&v) = args.get(pidx) {
                out.push(v);
            }
        }
        Terminator::Branch {
            then_bb,
            then_args,
            else_bb,
            else_args,
            ..
        } => {
            if *then_bb == target {
                if let Some(&v) = then_args.get(pidx) {
                    out.push(v);
                }
            }
            if *else_bb == target {
                if let Some(&v) = else_args.get(pidx) {
                    out.push(v);
                }
            }
        }
        Terminator::Switch { cases, default, .. } => {
            for (_, tb, a) in cases {
                if *tb == target {
                    if let Some(&v) = a.get(pidx) {
                        out.push(v);
                    }
                }
            }
            if default.0 == target {
                if let Some(&v) = default.1.get(pidx) {
                    out.push(v);
                }
            }
        }
        _ => {}
    }
    out
}

fn same_const(a: &SsaConst, b: &SsaConst) -> bool {
    match (a, b) {
        (SsaConst::Unit, SsaConst::Unit) => true,
        (SsaConst::Bool(x), SsaConst::Bool(y)) => x == y,
        (SsaConst::Char(x), SsaConst::Char(y)) => x == y,
        (SsaConst::Int(x, w1), SsaConst::Int(y, w2)) => x == y && w1 == w2,
        (SsaConst::UInt(x, w1), SsaConst::UInt(y, w2)) => x == y && w1 == w2,
        (SsaConst::Float(x, w1), SsaConst::Float(y, w2)) => {
            w1 == w2 && x.to_bits() == y.to_bits()
        }
        (SsaConst::Symbol(x), SsaConst::Symbol(y)) => x == y,
        (SsaConst::FuncRef(x), SsaConst::FuncRef(y)) => x == y,
        _ => false,
    }
}

fn rounded_float(v: f64, width: FloatWidth) -> SsaConst {
    match width {
        FloatWidth::F32 => SsaConst::Float((v as f32) as f64, width),
        FloatWidth::F64 => SsaConst::Float(v, width),
    }
}

fn const_as_i64(c: &SsaConst) -> Option<i64> {
    match c {
        SsaConst::Int(v, _) => Some(*v),
        SsaConst::UInt(v, _) => Some(*v as i64),
        _ => None,
    }
}

fn const_as_switch_key(c: &SsaConst) -> Option<u32> {
    match c {
        SsaConst::Int(v, _) => u32::try_from(*v).ok(),
        SsaConst::UInt(v, _) => u32::try_from(*v).ok(),
        SsaConst::Char(ch) => Some(*ch as u32),
        _ => None,
    }
}

fn zero_const_for(ty: &Type) -> SsaConst {
    match ty {
        Type::Int(w) if !w.is_signed() => SsaConst::UInt(0, *w),
        Type::Int(w) => SsaConst::Int(0, *w),
        _ => SsaConst::Int(0, IntWidth::I64),
    }
}

fn wrapped_int(bits: u64, width: IntWidth) -> SsaConst {
    let shift = 64 - width.bits();
    let bits = bits << shift;
    if width.is_signed() {
        SsaConst::Int((bits as i64) >> shift, width)
    } else {
        SsaConst::UInt(bits >> shift, width)
    }
}

fn fold_const_bin(op: Intrinsic, a: &SsaConst, b: &SsaConst) -> Option<SsaConst> {
    if let (SsaConst::Float(x, w1), SsaConst::Float(y, w2)) = (a, b) {
        if w1 != w2 {
            return None;
        }
        return match *w1 {
            FloatWidth::F32 => {
                let (fx, fy) = (*x as f32, *y as f32);
                match op {
                    Intrinsic::FAdd => Some(SsaConst::Float((fx + fy) as f64, FloatWidth::F32)),
                    Intrinsic::FSub => Some(SsaConst::Float((fx - fy) as f64, FloatWidth::F32)),
                    Intrinsic::FMul => Some(SsaConst::Float((fx * fy) as f64, FloatWidth::F32)),
                    Intrinsic::FDiv => Some(SsaConst::Float((fx / fy) as f64, FloatWidth::F32)),
                    Intrinsic::Eq => Some(SsaConst::Bool(fx == fy)),
                    Intrinsic::Ne => Some(SsaConst::Bool(fx != fy)),
                    Intrinsic::Lt => Some(SsaConst::Bool(fx < fy)),
                    Intrinsic::Le => Some(SsaConst::Bool(fx <= fy)),
                    Intrinsic::Gt => Some(SsaConst::Bool(fx > fy)),
                    Intrinsic::Ge => Some(SsaConst::Bool(fx >= fy)),
                    _ => None,
                }
            }
            FloatWidth::F64 => match op {
                Intrinsic::FAdd => Some(SsaConst::Float(x + y, FloatWidth::F64)),
                Intrinsic::FSub => Some(SsaConst::Float(x - y, FloatWidth::F64)),
                Intrinsic::FMul => Some(SsaConst::Float(x * y, FloatWidth::F64)),
                Intrinsic::FDiv => Some(SsaConst::Float(x / y, FloatWidth::F64)),
                Intrinsic::Eq => Some(SsaConst::Bool(x == y)),
                Intrinsic::Ne => Some(SsaConst::Bool(x != y)),
                Intrinsic::Lt => Some(SsaConst::Bool(x < y)),
                Intrinsic::Le => Some(SsaConst::Bool(x <= y)),
                Intrinsic::Gt => Some(SsaConst::Bool(x > y)),
                Intrinsic::Ge => Some(SsaConst::Bool(x >= y)),
                _ => None,
            },
        };
    }
    let (x, y, width) = match (a, b) {
        (SsaConst::Int(x, width), SsaConst::Int(y, _)) => (*x as u64, *y as u64, *width),
        (SsaConst::UInt(x, width), SsaConst::UInt(y, _)) => (*x, *y, *width),
        _ => return None,
    };
    let bits = match op {
        Intrinsic::IntAdd => x.wrapping_add(y),
        Intrinsic::IntSub => x.wrapping_sub(y),
        Intrinsic::IntMul => x.wrapping_mul(y),
        Intrinsic::BitAnd => x & y,
        Intrinsic::BitOr => x | y,
        Intrinsic::BitXor => x ^ y,
        Intrinsic::Eq => return Some(SsaConst::Bool(x == y)),
        Intrinsic::Ne => return Some(SsaConst::Bool(x != y)),
        Intrinsic::Lt | Intrinsic::Le | Intrinsic::Gt | Intrinsic::Ge => {
            let cmp = if width.is_signed() { (x as i64).cmp(&(y as i64)) } else { x.cmp(&y) };
            return Some(SsaConst::Bool(match op {
                Intrinsic::Lt => cmp.is_lt(),
                Intrinsic::Le => !cmp.is_gt(),
                Intrinsic::Gt => cmp.is_gt(),
                Intrinsic::Ge => !cmp.is_lt(),
                _ => unreachable!(),
            }));
        }
        _ => return None,
    };
    Some(wrapped_int(bits, width))
}

fn remap_term_blocks(term: &mut Terminator, map: &HashMap<BlockId, BlockId>) {
    match term {
        Terminator::Jump { target, .. } => {
            if let Some(&nt) = map.get(target) {
                *target = nt;
            }
        }
        Terminator::Branch {
            then_bb, else_bb, ..
        } => {
            if let Some(&nt) = map.get(then_bb) {
                *then_bb = nt;
            }
            if let Some(&ne) = map.get(else_bb) {
                *else_bb = ne;
            }
        }
        Terminator::Switch { cases, default, .. } => {
            for (_, tb, _) in cases {
                if let Some(&nt) = map.get(tb) {
                    *tb = nt;
                }
            }
            if let Some(&nd) = map.get(&default.0) {
                default.0 = nd;
            }
        }
        _ => {}
    }
}

fn rewrite_val(v: &mut ValueId, repl: &HashMap<ValueId, ValueId>) {
    if let Some(&new_v) = repl.get(v) {
        *v = new_v;
    }
}

fn rewrite_operands(op: &mut InstOp, repl: &HashMap<ValueId, ValueId>) {
    match op {
        InstOp::Copy(v)
        | InstOp::SliceLen(v)
        | InstOp::SliceDataPtr { slice: v, .. }
        | InstOp::LoadField { obj: v, .. }
        | InstOp::LoadTag(v)
        | InstOp::LoadVariantField { obj: v, .. }
        | InstOp::LoadCapture { env_ptr: v, .. }
        | InstOp::Box { value: v, .. }
        | InstOp::Expect { value: v, .. }
        | InstOp::TryCast { value: v, .. }
        | InstOp::WithDelimiter { body_closure: v }
        | InstOp::CallCC {
            receiver_closure: v,
        }
        | InstOp::EnterScratch { len: v, .. }
        | InstOp::StoreGlobal(_, v) => rewrite_val(v, repl),
        InstOp::Intrinsic { args, .. }
        | InstOp::AllocRecord { fields: args, .. }
        | InstOp::AllocSum { fields: args, .. }
        | InstOp::MakeClosure { captures: args, .. }
        | InstOp::MakeVau { captures: args, .. }
        | InstOp::CallDirect { args, .. } => {
            for a in args {
                rewrite_val(a, repl);
            }
        }
        InstOp::CaptureEnv { entries } => {
            for (_, _, _, v) in entries {
                rewrite_val(v, repl);
            }
        }
        InstOp::CallIndirect { callee, args } => {
            rewrite_val(callee, repl);
            for a in args {
                rewrite_val(a, repl);
            }
        }
        InstOp::CheckedLoad { slice, index, .. } => {
            rewrite_val(slice, repl);
            rewrite_val(index, repl);
        }
        InstOp::UncheckedLoad { base_ptr, index, .. } => {
            rewrite_val(base_ptr, repl);
            rewrite_val(index, repl);
        }
        InstOp::CheckedStore {
            slice,
            index,
            value,
            ..
        } => {
            rewrite_val(slice, repl);
            rewrite_val(index, repl);
            rewrite_val(value, repl);
        }
        InstOp::UncheckedStore {
            base_ptr,
            index,
            value,
            ..
        } => {
            rewrite_val(base_ptr, repl);
            rewrite_val(index, repl);
            rewrite_val(value, repl);
        }
        InstOp::StoreField { obj, value, .. }
        | InstOp::PatchClosureCapture {
            closure: obj,
            value,
            ..
        }
        | InstOp::TryCatch {
            body_closure: obj,
            handler_closure: value,
            ..
        }
        | InstOp::PushExtent {
            enter: obj,
            exit: value,
            ..
        }
        | InstOp::Operate {
            operative: obj,
            env: value,
            ..
        } => {
            rewrite_val(obj, repl);
            rewrite_val(value, repl);
        }
        InstOp::Select {
            cond,
            then_val,
            else_val,
        } => {
            rewrite_val(cond, repl);
            rewrite_val(then_val, repl);
            rewrite_val(else_val, repl);
        }
        InstOp::Const(_) | InstOp::LoadGlobal(_) | InstOp::PopExtent | InstOp::ExitScratch => {}
    }
}

fn rewrite_term(term: &mut Terminator, repl: &HashMap<ValueId, ValueId>) {
    match term {
        Terminator::Jump { args, .. } | Terminator::TailCallDirect { args, .. } => {
            for a in args {
                rewrite_val(a, repl);
            }
        }
        Terminator::Branch {
            cond,
            then_args,
            else_args,
            ..
        } => {
            rewrite_val(cond, repl);
            for a in then_args {
                rewrite_val(a, repl);
            }
            for a in else_args {
                rewrite_val(a, repl);
            }
        }
        Terminator::Switch {
            scrutinee,
            cases,
            default,
        } => {
            rewrite_val(scrutinee, repl);
            for (_, _, a) in cases {
                for x in a {
                    rewrite_val(x, repl);
                }
            }
            for x in &mut default.1 {
                rewrite_val(x, repl);
            }
        }
        Terminator::Return(v) | Terminator::Raise(v) => rewrite_val(v, repl),
        Terminator::TailCallIndirect { callee, args, .. } => {
            rewrite_val(callee, repl);
            for a in args {
                rewrite_val(a, repl);
            }
        }
        Terminator::Unreachable => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::lower_to_ssa;
    use crate::monomorph::monomorphize_module;
    use crate::peval::partial_eval_module;
    use flisp_common::{DiagnosticBag, OriginTable, SourceMap, SymbolInterner};
    use flisp_expand::{ExpandConfig, Expander};
    use flisp_syntax::read_all;
    use flisp_types::TypeChecker;

    fn lower_for_test(src: &str) -> (SsaModule, crate::peval::PevalReport) {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("opt.fl", src);
        let mut syms = SymbolInterner::new();
        let mut origins = OriginTable::new();
        let mut diags = DiagnosticBag::new();
        let forms = read_all(fid, src, &mut syms, &mut origins, &mut diags);
        let mut exp = Expander::new(ExpandConfig::default(), &mut syms);
        let expanded = exp.expand_module("opt", &forms, &mut syms, &mut origins, &mut diags);
        let mut tc = TypeChecker::new();
        let mut typed = tc.check_module(&expanded.module, &syms, &mut diags).module;
        assert!(!diags.has_errors(), "{}", diags.render_all(&sm, Some(&origins), Some(&syms)));
        monomorphize_module(&mut typed, &mut syms, &mut diags);
        assert!(!diags.has_errors(), "{}", diags.render_all(&sm, Some(&origins), Some(&syms)));
        let preport = partial_eval_module(&mut typed, &mut syms, 64);
        (lower_to_ssa(&typed, &syms), preport)
    }

    fn compile_and_opt(src: &str) -> (SsaModule, crate::peval::PevalReport, OptReport) {
        let (mut ssa, preport) = lower_for_test(src);
        let oreport = optimize_ssa_module(&mut ssa, &OptConfig::default());
        (ssa, preport, oreport)
    }

    #[test]
    fn nonescaping_closures_pass_captures_directly_but_escaping_ones_retain_identity() {
        let (mut module, _) = lower_for_test(r#"
            (defn invoke ((x I64) (offset I64)) I64
              (let ((add (fn ((a I64)) I64 (+ a offset)))) (add (add x))))
            (defn keep ((x I64)) (Fn (I64) I64) (fn ((a I64)) I64 (+ a x)))
        "#);
        optimize_ssa_module(&mut module, &OptConfig { enable_inline: false, ..Default::default() });
        let invoke = module.functions.iter().find(|f| f.name == "invoke").unwrap();
        let block = &invoke.blocks[0];
        let Terminator::TailCallDirect { func, args, .. } = &block.term else { panic!("{block:?}") };
        let target = &module.functions[func.0 as usize];
        assert!(!target.is_closure_fn && target.params.len() == 2);
        assert_eq!(args[1], invoke.params[1].0);
        assert!(block.insts.iter().any(|i| matches!(&i.op, InstOp::CallDirect { func: id, args: a }
            if id == func && i.result == args[0] && a.as_slice() == [invoke.params[0].0, invoke.params[1].0])));
        assert!(invoke.effects.is_pure());
        let keep = module.functions.iter().find(|f| f.name == "keep").unwrap();
        assert!(keep.blocks[0].insts.iter().any(|i| matches!(&i.op, InstOp::MakeClosure { func, captures }
            if module.functions[func.0 as usize].is_closure_fn && captures.as_slice() == [keep.params[0].0])));
    }

    #[test]
    fn private_arguments_follow_recursive_forwarding_and_permutations() {
        let (ssa, _, _) = compile_and_opt(r#"
            (defn left ((dead I64) (keep I64) (n I64)) I64
              (if (= n 0) keep (right (- n 1) (+ dead 1) keep)))
            (defn right ((n I64) (dead I64) (keep I64)) I64
              (left dead keep n))
            (defn main ((seed I64) (n I64)) I64 (+ 5 (left 0 seed n)))
        "#);
        let get = |name| ssa.functions.iter().find(|f| f.name == name).unwrap();
        let (left, right, main) = (get("left"), get("right"), get("main"));
        assert_eq!(left.param_names, ["keep", "n"]);
        assert_eq!(right.param_names, ["n", "keep"]);
        assert!(!left.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i.op, InstOp::Intrinsic { op: Intrinsic::IntAdd, .. })
        }));
        assert!(matches!(&right.blocks[0].term, Terminator::TailCallDirect { func, args, .. }
            if *func == left.id && args.as_slice() == [right.params[1].0, right.params[0].0]));
        assert!(main.blocks[0].insts.iter().any(|inst| matches!(&inst.op,
            InstOp::CallDirect { func, args }
                if *func == left.id && args.as_slice() == [main.params[0].0, main.params[1].0])));
    }

    #[test]
    fn private_arguments_keep_effect_order_divergence_and_tail_origin() {
        let (mut ssa, _) = lower_for_test(r#"
            (def state (cell 0))
            (defn spin ((x I64)) I64 (spin x))
            (defn sink ((a I64) (b I64) (c I64) (n I64)) I64 n)
            (defn main ((n I64)) I64
              (sink (/ 8 n) (begin (cell-set! state 9) 2) (spin n) n))
        "#);
        let entry = ssa.entry_func.unwrap().0 as usize;
        let origin = ssa.functions[entry].blocks[0].term.tail_origin().unwrap();
        optimize_ssa_module(&mut ssa, &OptConfig { enable_inline: false, ..Default::default() });
        let spin = ssa.functions.iter().find(|f| f.name == "spin").unwrap();
        assert!(spin.params.is_empty());
        let main = &ssa.functions[entry];
        let block = &main.blocks[0];
        let effects: Vec<_> = block.insts.iter().filter_map(|i| match &i.op {
            InstOp::Intrinsic { op: Intrinsic::IntDiv, .. } => Some("divide"),
            InstOp::Intrinsic { op: Intrinsic::CellSet, .. } => Some("write"),
            InstOp::CallDirect { func, args } if *func == spin.id && args.is_empty() => Some("spin"),
            _ => None,
        }).collect();
        assert_eq!(effects, ["divide", "write", "spin"]);
        assert_eq!(block.term.tail_origin(), Some(origin));
        assert!(matches!(&block.term, Terminator::TailCallDirect { args, .. }
            if args.as_slice() == [main.params[0].0]));
    }

    #[test]
    fn private_arguments_keep_callable_and_linkage_contracts() {
        let (mut ssa, _) = lower_for_test(r#"
            (module opt
              (export published)
              (defn published ((unused I64)) I64 1)
              (defn imported ((unused I64)) I64 2)
              (defn captured ((unused I64)) I64 3)
              (def saved (box captured))
              (defn __eval_entry ((unused I64)) I64 4)
              (defn private ((unused I64)) I64 5)
              (defn main ((unused I64)) I64
                (+ (published 1) (+ (imported 2) (+ (captured 3) (+ (__eval_entry 4) (private 5)))))))
        "#);
        ssa.functions.iter_mut().find(|f| f.name == "imported").unwrap().blocks.clear();
        optimize_ssa_module(&mut ssa, &OptConfig { enable_inline: false, ..Default::default() });
        let arity = |name| ssa.functions.iter().find(|f| f.name == name).unwrap().params.len();
        for name in ["main", "published", "imported", "captured", "__eval_entry"] {
            assert_eq!(arity(name), 1, "{name}");
        }
        assert_eq!(arity("private"), 0);
    }

    #[test]
    fn private_arguments_follow_loop_carried_values() {
        let (mut ssa, _) = lower_for_test(r#"
            (defn finish ((unused I64) (n I64)) I64 n)
            (defn relay ((dead I64) (count I64)) I64
              (loop ((x dead) (i count))
                (if (= i 0) (finish x count) (recur (+ x 1) (- i 1)))))
            (defn main ((n I64)) I64 (relay 17 n))
        "#);
        optimize_ssa_module(&mut ssa, &OptConfig { enable_inline: false, ..Default::default() });
        let relay = ssa.functions.iter().find(|f| f.name == "relay").unwrap();
        assert_eq!(relay.param_names, ["count"]);
        let header = relay.blocks.iter().find(|b| !b.params.is_empty()).unwrap();
        assert_eq!(header.params.len(), 1);
        for block in &relay.blocks {
            if let Terminator::Jump { target, args } = &block.term && *target == header.id {
                assert_eq!(args.len(), 1);
            }
        }
        assert!(!relay.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i.op, InstOp::Intrinsic { op: Intrinsic::IntAdd, .. })
        }));
    }

    #[test]
    fn private_arguments_reindex_omitted_reference_payloads() {
        let (mut ssa, _) = lower_for_test(r#"
            (defn choose ((dead I64) (fallback String) &optional (s String fallback)) String s)
            (defn main ((x String)) String (choose 11 x))
        "#);
        optimize_ssa_module(&mut ssa, &OptConfig { enable_inline: false, ..Default::default() });
        let choose = ssa.functions.iter().find(|f| f.name == "choose").unwrap();
        assert_eq!(choose.optional_payload_params, [2]);
        assert_eq!(choose.params[2].1, Type::String);
        let main = &ssa.functions[ssa.entry_func.unwrap().0 as usize];
        let block = &main.blocks[0];
        let Terminator::TailCallDirect { args, .. } = &block.term else { panic!("missing tail call") };
        assert_eq!(args.len(), 3);
        assert_eq!(args[0], main.params[0].0);
        assert!(block.insts.iter().any(|i| i.result == args[2] && matches!(i.op, InstOp::Const(SsaConst::NullRef))));
    }

    #[test]
    fn nominal_applications_keep_distinct_providers_and_ignore_load_order() {
        fn compile(order: [&str; 2]) -> [flisp_common::Fingerprint; 4] {
            use flisp_ir::Type;
            let mut syms = SymbolInterner::new();
            let mut sm = SourceMap::new();
            let mut origins = OriginTable::new();
            let mut diags = DiagnosticBag::new();
            let mut exp = Expander::new(ExpandConfig::default(), &mut syms);
            let mut expand = |name: &str, text: &str| {
                let file = sm.add_file(name, text);
                let forms = read_all(file, text, &mut syms, &mut origins, &mut diags);
                exp.expand_module(name, &forms, &mut syms, &mut origins, &mut diags).module
            };
            for name in order {
                expand(name, &format!("(module providers::{name} (record X (value I64)))"));
            }
            let module = expand("client", r#"
                (module client
                  (import alpha a)
                  (import beta b)
                  (record (Parcel T) (value T))
                  (record Buf_I64 (value I64))
                  (defn left ((x (Parcel a::X))) Unit ())
                  (defn right ((x (Parcel b::X))) Unit ())
                  (defn named ((x (Parcel Buf_I64))) Unit ())
                  (defn buffer ((x (Parcel (Buffer I64)))) Unit ()))
            "#);
            let mut typed = TypeChecker::new().check_module(&module, &syms, &mut diags).module;
            monomorphize_module(&mut typed, &mut syms, &mut diags);
            assert!(!diags.has_errors(), "{}", diags.render_all(&sm, Some(&origins), Some(&syms)));
            ["left", "right", "named", "buffer"].map(|name| {
                let f = typed.defs.iter().find(|d| syms.resolve(d.name) == name).unwrap();
                let Type::Fn { params, .. } = &f.ty else { panic!("not a function") };
                let [Type::Named { def, .. }] = params.as_slice() else { panic!("not a nominal parameter") };
                typed.type_defs[def.0 as usize].identity
            })
        }
        let ab = compile(["alpha", "beta"]);
        assert_eq!(ab, compile(["beta", "alpha"]));
        assert_ne!(ab[0], ab[1], "same-spelled declarations from different modules collided");
        assert_ne!(ab[2], ab[3], "a nominal argument collided with a built-in buffer");
    }

    #[test]
    fn reference_kernel_sum_u64_eliminates_bounds_check_and_detects_sum_idiom() {
        let src = r#"
            (defn sum-u64 ((xs (ReadSlice U64))) U64
              (let ((n (length xs)))
                (loop ((i 0) (acc 0))
                  (if (< i n)
                      (recur (+ i 1) (+ acc (ref xs i)))
                      acc))))
        "#;
        let (ssa, _, oreport) = compile_and_opt(src);
        assert_eq!(oreport.bounds_checks_eliminated, 1);
        let f = &ssa.functions[0];
        assert_eq!(f.entry_conv, EntryConvention::TypedNative);
        assert!(!f.effects.contains(Effect::Raise));
        assert!(!f.effects.contains(Effect::Alloc));
        assert!(matches!(
            f.vector_idioms.as_slice(),
            [LoopVectorIdiom::U64SumReduction { .. }]
        ));
    }

    #[test]
    fn byte_sum_vectorizes_only_unsigned_loads() {
        for (element, recognized) in [("U8", true), ("I8", false)] {
            let src = format!(r#"
                (defn sum ((xs (ReadSlice {element}))) U64
                  (let ((n (length xs)))
                    (loop ((i 0) (sum 0u64))
                      (if (< i n)
                          (recur (+ i 1) (+ sum (as-u64 (ref xs i))))
                          sum))))
            "#);
            let (ssa, _, _) = compile_and_opt(&src);
            assert_eq!(ssa.functions[0].vector_idioms.iter().any(|op|
                matches!(op, LoopVectorIdiom::ByteSumReduction { .. })), recognized, "{element}");
        }
    }

    #[test]
    fn byte_count_if_converts_diamond_and_detects_simd_byte_scan_idiom() {
        let src = r#"
            (defn byte-count ((bs (ReadSlice U8))) U64
              (let ((n (length bs)))
                (loop ((i 0) (cnt 0u64))
                  (if (< i n)
                      (let ((b (ref bs i)))
                        (recur (+ i 1) (+ cnt (if (= b 42u8) 1u64 0u64))))
                      cnt))))
        "#;
        let (ssa, _, oreport) = compile_and_opt(src);
        assert!(oreport.diamonds_if_converted >= 1, "inner if must be if-converted to Select!");
        assert_eq!(oreport.bounds_checks_eliminated, 1);
        let f = &ssa.functions[0];
        assert!(
            matches!(
                f.vector_idioms.as_slice(),
                [LoopVectorIdiom::ByteCountScan { .. }]
            ),
            "expected ByteCountScan idiom, got {:?}",
            f.vector_idioms
        );
    }

    #[test]
    fn affine_transform_requires_exact_loop_and_effects() {
        for (entry_effect, extra_read, step, extra_param, extra_arg, expected) in [
            ("", "", 1, "", "", true),
            ("(make-buffer 1 0u64)", "", 1, "", "", false),
            ("", "(ref dst i)", 1, "", "", false),
            ("", "", 2, "", "", false),
            ("", "", 1, "(j 0usize)", "(+ j 1)", false),
        ] {
            let src = format!(r#"
                (defn transform ((dst (Slice U64)) (src (ReadSlice U64))) Unit
                  (begin {entry_effect}
                    (let ((n (length src)))
                      (loop ((i 0) {extra_param})
                        (if (< i n)
                            (begin
                              {extra_read}
                              (set! dst i (+ (* 3 (ref src i)) 1))
                              (recur (+ i {step}) {extra_arg}))
                            ())))))
            "#);
            let (ssa, _, _) = compile_and_opt(&src);
            let detected = ssa.functions[0].vector_idioms.iter().any(|idiom|
                matches!(idiom, LoopVectorIdiom::U64AffineTransform { .. }));
            assert_eq!(detected, expected, "{src}");
        }
    }

    #[test]
    fn ssa_inlining_and_if_conversion_collapse_clamp_loop_to_branchless() {
        let src = r#"
            (def runtime-if
              (vau (test yes no) env Any
                (if (expect Bool (eval test env))
                    (eval yes env)
                    (eval no env))))

            (defn clamp-to-zero ((x I64)) I64
              (expect I64
                (operate runtime-if (capture-environment x)
                  (< x 0) 0 x)))

            (defn bench-clamp ((n I64)) I64
              (loop ((i 0) (acc 0))
                (if (< i n)
                    (recur (+ i 1) (+ acc (clamp-to-zero (- i 500))))
                    acc)))
        "#;
        let (ssa, preport, oreport) = compile_and_opt(src);
        assert_eq!(preport.operatives_eliminated, 1);
        assert!(oreport.calls_inlined >= 1, "clamp-to-zero must be inlined into bench-clamp!");
        assert!(oreport.diamonds_if_converted >= 1, "clamp-to-zero must be if-converted to Select!");
        let bench = ssa.functions.iter().find(|f| f.name == "bench-clamp").unwrap();
        // Zero CallDirect instructions remain in bench-clamp!
        let remaining_calls: usize = bench
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i.op, InstOp::CallDirect { .. }))
            .count();
        assert_eq!(remaining_calls, 0);
    }

    #[test]
    fn sra_eliminates_non_escaping_record_allocation_completely() {
        let src = r#"
            (record Pt (x I64) (y I64))
            (defn sum-pt ((a I64) (b I64)) I64
              (let ((p (make-Pt a b)))
                (+ (Pt-x p) (Pt-y p))))
        "#;
        let (ssa, _, oreport) = compile_and_opt(src);
        assert_eq!(oreport.sra_loads_forwarded, 2, "both Pt-x and Pt-y must forward via SRA!");
        let f = ssa.functions.iter().find(|f| f.name == "sum-pt").unwrap();
        let allocs: usize = f
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .filter(|i| matches!(i.op, InstOp::AllocRecord { .. }))
            .count();
        assert_eq!(allocs, 0, "dead non-escaping AllocRecord must be completely eliminated by SRA + DCE!");
        assert!(f.effects.is_pure(), "sum-pt must refine to Pure! got {:?}", f.effects);
    }
}
