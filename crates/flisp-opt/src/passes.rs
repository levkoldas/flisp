use crate::inline::inline_ssa_with_origins;
use flisp_common::{Effect, EffectSet, OriginId, OriginTable};
use flisp_ir::{
    BlockId, DomTree, EntryConvention, FloatWidth, InstOp, IntWidth, Intrinsic, LoopVectorIdiom,
    SsaConst, SsaFunction, SsaInst, SsaModule, Terminator, Type, ValueId, find_natural_loops,
    fold_int_binary, visit_inst_operands, visit_term_operands, wrapped_int,
};
use std::collections::{HashMap, HashSet};

#[path = "dce.rs"]
mod dce;
#[path = "integer.rs"]
mod integer;
#[path = "aggregates.rs"]
mod aggregates;
#[path = "promote.rs"]
mod promote;
#[path = "vector.rs"]
mod vector;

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
        let mut origins = origins;
        report.calls_inlined += inline_ssa_with_origins(module, config.max_inline_insts, origins.as_deref_mut());
        if config.enable_gvn_sra && config.enable_escape {
            report.calls_inlined += aggregates::inline_producers(module, config.max_inline_insts, origins);
        }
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
                report.stack_allocs_promoted,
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
                report.stack_allocs_promoted,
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

fn forward_string_bytes(func: &mut SsaFunction, mut copies: HashMap<ValueId, ValueId>, report: &mut OptReport) {
    for block in &func.blocks {
        let mut escape = |v| { copies.remove(&v); };
        for inst in &block.insts {
            match &inst.op {
                InstOp::SliceLen(_) | InstOp::CheckedLoad { elem_ty: Type::Int(IntWidth::U8), .. } => {}
                op => visit_inst_operands(op, &mut escape),
            }
        }
        visit_term_operands(&block.term, escape);
        if copies.is_empty() { return; }
    }
    report.dead_insts_removed += copies.len();
    for block in &mut func.blocks {
        block.insts.retain_mut(|inst| {
            let (op, args) = match inst.op {
                InstOp::SliceLen(v) if let Some(&s) = copies.get(&v) => (Intrinsic::StrByteLen, vec![s]),
                InstOp::CheckedLoad { slice, index, .. } if let Some(&s) = copies.get(&slice) => {
                    (Intrinsic::StrByteAt, vec![s, index])
                }
                _ => return !copies.contains_key(&inst.result),
            };
            inst.op = InstOp::Intrinsic { op, args };
            inst.effect = op.effect();
            report.sra_loads_forwarded += 1;
            true
        });
    }
}

fn forward_whole_views(func: &mut SsaFunction, report: &mut OptReport) {
    let mut views = HashMap::new();
    let mut copies = HashMap::new();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let InstOp::Intrinsic {
            op: Intrinsic::BufAsSlice | Intrinsic::BufAsReadSlice | Intrinsic::FrozenAsReadSlice, args,
        } = &inst.op {
            views.insert(inst.result, (args[0], false));
        } else if let InstOp::Intrinsic { op: Intrinsic::StrToBytes, args } = &inst.op {
            copies.insert(inst.result, args[0]);
        }
    }
    if !views.is_empty() {
        forward_slice_owners(func, views, report);
    }
    if !copies.is_empty() {
        forward_string_bytes(func, copies, report);
    }
}

fn forward_slice_owners(func: &mut SsaFunction, mut views: HashMap<ValueId, (ValueId, bool)>, report: &mut OptReport) {
    let mark = |views: &mut HashMap<_, (_, bool)>, value: ValueId| {
        if let Some((_, used)) = views.get_mut(&value) { *used = true; }
    };
    for block in &mut func.blocks {
        for inst in &mut block.insts {
            let view = match &mut inst.op {
                InstOp::SliceLen(v) | InstOp::SliceDataPtr { slice: v, .. }
                | InstOp::CheckedLoad { slice: v, .. } | InstOp::CheckedStore { slice: v, .. } => Some(v),
                InstOp::Intrinsic { op: Intrinsic::StrFromBytes | Intrinsic::ReduceOrdered | Intrinsic::ReduceFast, args } => Some(&mut args[0]),
                InstOp::Intrinsic { op: Intrinsic::FileWriteBytes | Intrinsic::PublishArtifact, args } => Some(&mut args[1]),
                _ => None,
            };
            if let Some(v) = view {
                while let Some(&(owner, _)) = views.get(v) { *v = owner; }
            }
            visit_inst_operands(&inst.op, |v| mark(&mut views, v));
        }
        visit_term_operands(&block.term, |v| mark(&mut views, v));
    }
    for block in &mut func.blocks {
        block.insts.retain(|inst| {
            let dead = matches!(views.get(&inst.result), Some((_, false)));
            report.dead_insts_removed += usize::from(dead);
            !dead
        });
    }
}

fn run_func_passes(func: &mut SsaFunction, config: &OptConfig, report: &mut OptReport) {
    if config.enable_gvn_sra && config.enable_escape {
        forward_whole_views(func, report);
        promote::locals(func, report);
        aggregates::scalarize(func, report);
    }
    if config.enable_sccp {
        pass_sccp_and_simplify(func, report);
    }
    if config.enable_gvn_sra {
        pass_scalarize_rest_buffers(func, report);
    }
    let mut nullable = if config.enable_cfg_if_convert || config.enable_licm || config.enable_bce {
        aggregates::nullable_values(func)
    } else {
        Vec::new()
    };
    if config.enable_cfg_if_convert {
        pass_if_convert_diamonds(func, report, &mut nullable);
        pass_simplify_cfg(func, report);
    }
    if config.enable_licm {
        pass_licm(func, report, &nullable);
    }
    if config.enable_bce {
        pass_range_analysis_and_bce(func, report, &nullable);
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
        Int(integer::Facts),
        Overdefined,
    }
    impl Lattice {
        fn unknown(ty: &Type) -> Self {
            match ty {
                Type::Int(w) => Self::Int(integer::Facts::full(*w)),
                _ => Self::Overdefined,
            }
        }

        fn facts(&self) -> Option<integer::Facts> {
            match self {
                Self::Int(f) => Some(*f),
                Self::Const(c) => integer::Facts::constant(c),
                _ => None,
            }
        }

        fn integer(f: integer::Facts) -> Self {
            match f.exact() {
                Some(bits) => Self::Const(wrapped_int(bits, f.width)),
                None => Self::Int(f),
            }
        }
    }
    fn meet(a: &Lattice, b: &Lattice) -> Lattice {
        match (a, b) {
            (Lattice::Top, x) | (x, Lattice::Top) => x.clone(),
            (Lattice::Const(c1), Lattice::Const(c2)) if same_const(c1, c2) => {
                Lattice::Const(c1.clone())
            }
            _ => match (a.facts(), b.facts()) {
                (Some(x), Some(y)) if x.width == y.width => Lattice::Int(x.join(y)),
                _ => Lattice::Overdefined,
            },
        }
    }
    fn lattice_changed(old: &Lattice, new: &Lattice) -> bool {
        !matches!(
            (old, new),
            (Lattice::Top, Lattice::Top)
                | (Lattice::Overdefined, Lattice::Overdefined)
        ) && !matches!((old, new), (Lattice::Int(a), Lattice::Int(b)) if a == b)
            && !matches!((old, new), (Lattice::Const(a), Lattice::Const(b)) if same_const(a, b))
    }

    #[derive(Clone, Copy)]
    enum Use {
        Inst(BlockId, usize),
        Control(BlockId),
        Incoming(usize, ValueId),
    }

    let num_vals = func.next_value as usize;
    let num_blocks = func.blocks.len();
    let mut lat = vec![Lattice::Top; num_vals];
    let mut defs = vec![integer::Source::Other; num_vals];
    for (pv, ty) in &func.params {
        lat[pv.0 as usize] = Lattice::unknown(ty);
        defs[pv.0 as usize] = integer::Source::parameter(ty);
    }
    let mut heads = vec![None; num_vals];
    let mut uses = Vec::new();
    let mut add_use = |v: ValueId, usage| {
        let prev = heads[v.0 as usize].replace(uses.len());
        uses.push((usage, prev));
    };
    let mut starts = Vec::with_capacity(num_blocks + 1);
    let mut edges: Vec<(BlockId, &[ValueId])> = vec![(BlockId(0), &[])];
    for bb in &func.blocks {
        for (v, ty) in &bb.params {
            defs[v.0 as usize] = integer::Source::parameter(ty);
        }
        for (i, inst) in bb.insts.iter().enumerate() {
            defs[inst.result.0 as usize] = integer::Source::instruction(inst);
            visit_inst_operands(&inst.op, |v| add_use(v, Use::Inst(bb.id, i)));
        }
        match bb.term {
            Terminator::Branch { cond, .. } => add_use(cond, Use::Control(bb.id)),
            Terminator::Switch { scrutinee, .. } => add_use(scrutinee, Use::Control(bb.id)),
            _ => {}
        }
        starts.push(edges.len());
        visit_edges(&bb.term, |target, args| {
            for (&arg, &(param, _)) in args.iter().zip(&func.block(target).params) {
                if arg != param {
                    add_use(arg, Use::Incoming(edges.len(), param));
                }
            }
            edges.push((target, args));
        });
    }
    starts.push(edges.len());
    let mut exec_blocks = vec![false; num_blocks];
    let mut exec_edges = vec![false; edges.len()];
    let mut cfg_worklist = vec![0usize];
    let mut ssa_worklist = Vec::new();

    let eval_inst = |inst: &SsaInst, lat: &[Lattice]| -> Lattice {
        match &inst.op {
            InstOp::Const(SsaConst::String(_) | SsaConst::BigInt(_) | SsaConst::Datum(_)
                | SsaConst::Syntax(_) | SsaConst::FuncRef(_)) => Lattice::Overdefined,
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
                        let float = matches!(defs[x.0 as usize], integer::Source::Float);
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
                    if let (Lattice::Const(a), Lattice::Const(b)) = (la, lb)
                        && let Some(result) = fold_const_bin(*op, a, b)
                    {
                        return Lattice::Const(result);
                    }
                    if matches!(la, Lattice::Top) || matches!(lb, Lattice::Top) {
                        return Lattice::Top;
                    }
                    if let (Some(a), Some(b)) = (la.facts(), lb.facts()) {
                        match inst.ty {
                            Type::Bool => {
                                if let Some(truth) = a.compare(*op, b) {
                                    return Lattice::Const(SsaConst::Bool(truth));
                                }
                            }
                            Type::Int(w) if w == a.width => {
                                if let Some(f) = a.binary(*op, b) {
                                    return Lattice::integer(f);
                                }
                            }
                            _ => {}
                        }
                    }
                    Lattice::unknown(&inst.ty)
                } else if args.len() == 1 {
                    let src = &lat[args[0].0 as usize];
                    if let Type::Int(w) = inst.ty && let Some(a) = src.facts() {
                        return a.unary(*op, w).map(Lattice::integer).unwrap_or_else(|| Lattice::unknown(&inst.ty));
                    }
                    match src {
                        Lattice::Top => Lattice::Top,
                        Lattice::Int(_) | Lattice::Overdefined => Lattice::unknown(&inst.ty),
                        Lattice::Const(ca) => {
                            let folded = match (*op, ca.clone()) {
                                (Intrinsic::BoolNot, SsaConst::Bool(b)) => Some(SsaConst::Bool(!b)),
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
                            folded.map(Lattice::Const).unwrap_or_else(|| Lattice::unknown(&inst.ty))
                        }
                    }
                } else {
                    Lattice::unknown(&inst.ty)
                }
            }
            _ => Lattice::unknown(&inst.ty),
        }
    };

    let visit_term = |bid: BlockId, lat: &[Lattice], work: &mut Vec<usize>| {
        let i = bid.0 as usize;
        let first = starts[i];
        let selected = match &func.block(bid).term {
            Terminator::Branch { cond, .. } => match lat[cond.0 as usize] {
                Lattice::Top => return,
                Lattice::Const(SsaConst::Bool(truth)) => Some(usize::from(!truth)),
                _ => None,
            },
            Terminator::Switch { scrutinee, cases, .. } => match &lat[scrutinee.0 as usize] {
                Lattice::Top => return,
                Lattice::Const(c) => match const_as_switch_key(c) {
                    Some(key) => Some(cases.iter().position(|(k, _, _)| *k == key).unwrap_or(cases.len())),
                    None if matches!(c, SsaConst::Int(_, _) | SsaConst::UInt(_, _)) => Some(cases.len()),
                    None => None,
                },
                _ => None,
            },
            _ => None,
        };
        if let Some(index) = selected {
            work.push(first + index);
        } else {
            work.extend(first..starts[i + 1]);
        }
    };
    let update = |v: ValueId, fact: Lattice, lat: &mut [Lattice], work: &mut Vec<ValueId>, revisit: bool| {
        let old = &mut lat[v.0 as usize];
        let merged = meet(old, &fact);
        if lattice_changed(old, &merged) {
            *old = match (&*old, merged) {
                (Lattice::Int(_), Lattice::Int(f)) if revisit => Lattice::Int(integer::Facts::full(f.width)),
                (_, merged) => merged,
            };
            work.push(v);
        }
    };
    while !cfg_worklist.is_empty() || !ssa_worklist.is_empty() {
        while let Some(edge) = cfg_worklist.pop() {
            if std::mem::replace(&mut exec_edges[edge], true) {
                continue;
            }
            let (bid, args) = edges[edge];
            let block = func.block(bid);
            for (&arg, &(param, _)) in args.iter().zip(&block.params) {
                update(param, lat[arg.0 as usize].clone(), &mut lat, &mut ssa_worklist, false);
            }
            if !std::mem::replace(&mut exec_blocks[bid.0 as usize], true) {
                for inst in &block.insts {
                    update(inst.result, eval_inst(inst, &lat), &mut lat, &mut ssa_worklist, false);
                }
                visit_term(bid, &lat, &mut cfg_worklist);
            }
        }
        while let Some(v) = ssa_worklist.pop() {
            let mut head = heads[v.0 as usize];
            while let Some(i) = head {
                let (usage, next) = uses[i];
                head = next;
                match usage {
                    Use::Inst(bid, pos) if exec_blocks[bid.0 as usize] => {
                        let inst = &func.block(bid).insts[pos];
                        update(inst.result, eval_inst(inst, &lat), &mut lat, &mut ssa_worklist, false);
                    }
                    Use::Control(bid) if exec_blocks[bid.0 as usize] => {
                        visit_term(bid, &lat, &mut cfg_worklist);
                    }
                    Use::Incoming(edge, param) if exec_edges[edge] => {
                        update(param, lat[v.0 as usize].clone(), &mut lat, &mut ssa_worklist, true);
                    }
                    _ => {}
                }
            }
        }
    }

    // Materialize constant block parameters as fresh Const defs at the start of their defining block.
    let mut param_repl: HashMap<ValueId, ValueId> = HashMap::new();
    for bi in 0..func.blocks.len() {
        if !exec_blocks[bi] {
            continue;
        }
        let mut insts = std::mem::take(&mut func.blocks[bi].insts);
        let original_len = insts.len();
        for pi in 0..func.blocks[bi].params.len() {
            let pv = func.blocks[bi].params[pi].0;
            if let Lattice::Const(c) = &lat[pv.0 as usize] {
                let fv = func.fresh_value();
                insts.push(SsaInst {
                    result: fv,
                    ty: func.blocks[bi].params[pi].1.clone(),
                    op: InstOp::Const(c.clone()),
                    effect: EffectSet::PURE,
                    origin: OriginId::DUMMY,
                });
                param_repl.insert(pv, fv);
                report.constants_folded += 1;
            }
        }
        for i in 0..original_len {
            let inst = &mut insts[i];
            let Some(reduction) = integer::reduce(inst, &defs, |v| lat[v.0 as usize].facts()) else { continue };
            inst.effect = EffectSet::PURE;
            report.constants_folded += 1;
            match reduction {
                integer::Reduction::Copy(v) => inst.op = InstOp::Copy(v),
                integer::Reduction::Constant(c) => inst.op = InstOp::Const(c),
                integer::Reduction::Input(i, v) => {
                    let InstOp::Intrinsic { args, .. } = &mut inst.op else { unreachable!() };
                    args[i] = v;
                }
                integer::Reduction::Binary(new_op, lhs, bits, width) => {
                    let InstOp::Intrinsic { op, args } = &mut inst.op else { unreachable!() };
                    let result = func.fresh_value();
                    *op = new_op;
                    args[0] = lhs;
                    args[1] = result;
                    let origin = inst.origin;
                    insts.push(SsaInst {
                        result,
                        ty: Type::Int(width),
                        op: InstOp::Const(wrapped_int(bits, width)),
                        effect: EffectSet::PURE,
                        origin,
                    });
                }
            }
        }
        if insts.len() != original_len {
            insts.rotate_left(original_len);
        }
        func.blocks[bi].insts = insts;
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
        visit_edges_mut(&mut bb.term, &filter_args);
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
fn pass_if_convert_diamonds(func: &mut SsaFunction, report: &mut OptReport, nullable: &mut Vec<bool>) {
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
        let safe = |inst: &SsaInst| is_safe_to_speculate(inst) && !aggregates::reads_nullable(&inst.op, nullable);
        if !func.blocks[ti].insts.iter().all(safe) || !func.blocks[ei].insts.iter().all(safe) {
            continue;
        }

        if let (
            Terminator::Jump { target, args: left },
            Terminator::Jump { target: other, args: right },
        ) = (&func.blocks[ti].term, &func.blocks[ei].term)
            && target == other && left.len() == right.len()
        {
            let target = *target;
            let different = left.iter().zip(right).filter(|(a, b)| a != b).take(4).count();
            if different == 0 {
                func.blocks[bi].term = std::mem::replace(&mut func.blocks[ti].term, Terminator::Unreachable);
                func.blocks[ei].term = Terminator::Unreachable;
                report.blocks_simplified += 1;
                continue;
            }
            if different > 3 { continue; }
            let take_args = |term: &mut Terminator| {
                let Terminator::Jump { args, .. } = std::mem::replace(term, Terminator::Unreachable) else { unreachable!() };
                args
            };
            let mut args = take_args(&mut func.blocks[ti].term);
            let other = take_args(&mut func.blocks[ei].term);
            for arm in [ti, ei] {
                let insts = std::mem::take(&mut func.blocks[arm].insts);
                func.blocks[bi].insts.extend(insts);
            }
            for (i, (arg, ev)) in args.iter_mut().zip(other).enumerate() {
                let tv = *arg;
                if tv == ev { continue; }
                *arg = func.fresh_value();
                if !nullable.is_empty() {
                    nullable.push(nullable[tv.0 as usize] || nullable[ev.0 as usize]);
                }
                let ty = func.block(target).params[i].1.clone();
                func.blocks[bi].insts.push(SsaInst {
                    result: *arg, ty, op: InstOp::Select { cond, then_val: tv, else_val: ev },
                    effect: EffectSet::PURE, origin: OriginId::DUMMY,
                });
            }
            func.blocks[bi].term = Terminator::Jump { target, args };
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
            if !nullable.is_empty() {
                nullable.push(nullable[tv.0 as usize] || nullable[ev.0 as usize]);
            }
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
fn pass_licm(func: &mut SsaFunction, report: &mut OptReport, nullable: &[bool]) {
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
                    let mut can_hoist = is_hoistable_op && !aggregates::reads_nullable(&inst.op, nullable);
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

#[path = "loop_bounds.rs"]
mod loop_bounds;
use loop_bounds::pass_range_analysis_and_bce;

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
    let mut pointers = HashMap::new();
    for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
        if let InstOp::SliceDataPtr { slice, .. } = inst.op && packs.contains_key(&slice) {
            pointers.insert(inst.result, slice);
        }
    }
    let owner = |v: ValueId| pointers.get(&v).copied().unwrap_or(v);
    let escape = |packs: &mut HashMap<ValueId, Pack>, v| {
        if let Some(pack) = packs.get_mut(&owner(v)) { pack.blocked = true; }
    };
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
                InstOp::SliceDataPtr { .. } => {}
                InstOp::CheckedLoad { slice, index, .. }
                | InstOp::UncheckedLoad { base_ptr: slice, index, .. } => {
                    escape(&mut packs, *index);
                    if let Some(pack) = packs.get_mut(&owner(*slice)) {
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
                InstOp::CheckedStore { slice, index, value, elem_ty }
                | InstOp::UncheckedStore { base_ptr: slice, index, value, elem_ty, .. } => {
                    escape(&mut packs, *index);
                    escape(&mut packs, *value);
                    if let Some(pack) = packs.get_mut(&owner(*slice)) {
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
                }
                op => visit_inst_operands(op, |v| escape(&mut packs, v)),
            }
        }
        visit_term_operands(&bb.term, |v| escape(&mut packs, v));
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
    for (ptr, allocation) in pointers {
        if removed.contains(&allocation) { removed.insert(ptr); }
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
        Int(u64, IntWidth),
        SliceLen(ValueId),
        SliceDataPtr(ValueId, u32),
        Bin(Intrinsic, ValueId, ValueId, Type),
        Un(Intrinsic, ValueId, Type),
        Select(ValueId, ValueId, ValueId),
        Tag(ValueId),
        VariantField(ValueId, u32, Type),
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
                        InstOp::Const(SsaConst::Int(n, w)) => Some(GvnKey::Int(*n as u64, *w)),
                        InstOp::Const(SsaConst::UInt(n, w)) => Some(GvnKey::Int(*n, *w)),
                        InstOp::LoadTag(obj) if inst.effect.is_pure() => Some(GvnKey::Tag(*obj)),
                        InstOp::LoadVariantField { obj, index, ty } if inst.effect.is_pure() && ty == &inst.ty => {
                            Some(GvnKey::VariantField(*obj, *index, ty.clone()))
                        }
                        InstOp::SliceLen(s) => Some(GvnKey::SliceLen(*s)),
                        InstOp::SliceDataPtr { slice, elem_stride } => {
                            Some(GvnKey::SliceDataPtr(*slice, *elem_stride))
                        }
                        InstOp::Intrinsic { op, args } if inst.effect.is_pure() && args.len() == 2 => {
                            let (mut a, mut b) = (args[0], args[1]);
                            if a.0 > b.0 && matches!(op, Intrinsic::IntAdd | Intrinsic::IntMul
                                | Intrinsic::BitAnd | Intrinsic::BitOr | Intrinsic::BitXor
                                | Intrinsic::Eq | Intrinsic::Ne)
                            {
                                std::mem::swap(&mut a, &mut b);
                            }
                            Some(GvnKey::Bin(*op, a, b, inst.ty.clone()))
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
    if !func.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op, InstOp::AllocRecord { .. })) {
        return;
    }
    let mut dead_records = vec![false; func.next_value as usize];
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if matches!(inst.op, InstOp::AllocRecord { .. }) && inst.effect == EffectSet::ALLOC {
            dead_records[inst.result.0 as usize] = true;
        }
    }
    let mut used = |v: ValueId| dead_records[v.0 as usize] = false;
    for bb in &func.blocks {
        for inst in &bb.insts {
            match &inst.op {
                InstOp::StoreField { value, .. } => used(*value),
                _ => visit_inst_operands(&inst.op, &mut used),
            }
        }
        visit_term_operands(&bb.term, &mut used);
    }

    for bb in &mut func.blocks {
        // Track objects freshly allocated in THIS basic block with ZERO intervening GC safepoints
        // (guaranteed to still live in the nursery so write barriers on them are provably redundant!).
        let mut nursery_local = None;
        for inst in &mut bb.insts {
            match &mut inst.op {
                InstOp::AllocRecord { fields, .. } => {
                    if dead_records[inst.result.0 as usize] {
                        inst.effect = EffectSet::PURE;
                        report.stack_allocs_promoted += 1;
                    } else {
                        nursery_local = (fields.len() <= 32).then_some(inst.result);
                    }
                }
                InstOp::StoreField {
                    obj,
                    needs_write_barrier,
                    ..
                } => {
                    if dead_records[obj.0 as usize] {
                        inst.op = InstOp::Const(SsaConst::Unit);
                        inst.effect = EffectSet::PURE;
                    } else if *needs_write_barrier && nursery_local == Some(*obj) {
                        *needs_write_barrier = false;
                        report.write_barriers_elided += 1;
                    }
                }
                _ => {
                    if !inst.effect.is_safepoint_free()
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
                        nursery_local = None;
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
            InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. }
            | InstOp::Intrinsic { op: Intrinsic::StrByteAt, .. } => true,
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
        if let Some(idiom) = recognize_affine_transform(func, &lp, &defs)
            .or_else(|| vector::memory_region(func, &lp, &preds, &defs, &const_i64))
        {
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
        let safe = has_unchecked_mem && !has_hazard;
        let specialized = if safe {
            recognize_loop_idiom(func, &lp, &preds, &defs, &const_i64)
        } else {
            None
        };
        let idiom = specialized
            .or_else(|| recognize_byte_find_scan(func, &lp, &preds, &defs, &const_i64))
            .or_else(|| vector::recognize(func, &lp, &preds, &defs, &const_i64));
        if safe || idiom.is_some() {
            func.vectorizable_loops.push(lp.header);
            report.vectorizable_loops += 1;
        }
        if let Some(idiom) = idiom {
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

fn scan_owner(bound: &SsaInst) -> Option<ValueId> {
    match &bound.op {
        InstOp::SliceLen(slice) => Some(*slice),
        InstOp::Intrinsic { op: Intrinsic::StrByteLen, args } => Some(args[0]),
        _ => None,
    }
}

fn byte_sequence(ty: &Type) -> bool {
    matches!(ty, Type::String) || matches!(ty, Type::ReadSlice(e) | Type::Slice(e) if **e == Type::Int(IntWidth::U8))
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
    let slice_param = scan_owner(defs.get(&bound)?)?;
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
        || !matches!(hparams[iv_idx].1, Type::Int(IntWidth::I64 | IntWidth::U64 | IntWidth::USize))
        || !matches!(hparams[acc_idx].1, Type::Int(IntWidth::I64 | IntWidth::U64 | IntWidth::USize))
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
    if byte_sequence(slice_ty)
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
        if let Some((scale, bias)) = affine.filter(|(scale, _)| *scale != 0)
            && const_i64.contains_key(&init_acc)
        {
            return Some(LoopVectorIdiom::U64SumReduction {
                header: lp.header, slice_param, init_acc, scale, bias, clamp_negative: clipped.is_some(),
            });
        }
    }
    if let Some(rhs_inst) = defs.get(&rhs) {
        if byte_sequence(slice_ty)
            && matches!(rhs_inst.ty, Type::Int(IntWidth::U64 | IntWidth::I64 | IntWidth::USize))
            && let InstOp::Intrinsic { op: Intrinsic::IntCast, args } = &rhs_inst.op
            && let [byte] = args.as_slice()
            && defs.get(byte).is_some_and(|inst| inst.ty == Type::Int(IntWidth::U8) && element_load(inst, 1))
        {
            return Some(LoopVectorIdiom::ByteSumReduction {
                header: lp.header, slice_param, init_acc,
            });
        }
        // Idiom 2b: `ByteCountScan` -> `rhs = Select(Eq(UncheckedLoad(base, iv, stride=1), needle), 1, 0)`!
        if byte_sequence(slice_ty)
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
fn recognize_byte_find_scan(
    func: &SsaFunction,
    lp: &flisp_ir::NaturalLoop,
    preds: &[Vec<BlockId>],
    defs: &HashMap<ValueId, &SsaInst>,
    const_i64: &HashMap<ValueId, i64>,
) -> Option<LoopVectorIdiom> {
    let preheader = loop_bounds::preheader(func, lp, preds)?;
    if preheader != BlockId(0) || lp.latches.len() != 1 { return None; }
    let latch = lp.latches[0];
    let hparams = &func.block(lp.header).params;
    if hparams.len() != 1 {
        return None;
    }
    let (iv, ref iv_ty) = hparams[0];
    if !matches!(iv_ty, Type::Int(IntWidth::USize | IntWidth::I64 | IntWidth::U64)) {
        return None;
    }
    let Terminator::Jump { args: initial, .. } = &func.block(preheader).term else { return None };
    let &[first] = initial.as_slice() else { return None };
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
    let end = cargs[1];
    let start = (const_i64.get(&first) != Some(&0)).then_some(first);
    let slice_param = if start.is_some() {
        let index_param = |id| func.params.iter().any(|(v, ty)| *v == id && *ty == Type::Int(IntWidth::USize));
        if !index_param(first) || !index_param(end) || func.params.len() > 4
            || !matches!(func.params.first(), Some((_, Type::String)))
            || func.params[1..].iter().any(|(_, ty)| !matches!(ty, Type::Int(IntWidth::USize | IntWidth::U8)))
        {
            return None;
        }
        func.params[0].0
    } else {
        let owner = scan_owner(defs.get(&end)?)?;
        if !byte_sequence(&func.params.iter().find(|(v, _)| *v == owner)?.1) { return None; }
        owner
    };
    // `not_found_bb` returns a loop-invariant value `not_found`.
    let Terminator::Return(not_found) = func.block(not_found_bb).term else {
        return None;
    };
    if start.is_some() && not_found != end { return None; }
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
        if start.is_some() {
            return func.block(check_bb).insts.iter().any(|i| i.result == v
                && matches!(&i.op, InstOp::Intrinsic { op: Intrinsic::StrByteAt, args }
                    if args.as_slice() == [slice_param, iv]));
        }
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
    let (load, needle) = if is_byte_load(eq_args[0]) {
        (eq_args[0], eq_args[1])
    } else if is_byte_load(eq_args[1]) {
        (eq_args[1], eq_args[0])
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
    if func.blocks.iter().flat_map(|b| &b.insts).any(|inst| {
        if start.is_some() && inst.result == load { return false; }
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
        start,
    })
}

#[path = "unroll.rs"]
mod unroll;

fn pass_unroll_counted_loops(func: &mut SsaFunction, _report: &mut OptReport) {
    let specialized_headers: HashSet<BlockId> = func
        .vector_idioms
        .iter()
        .map(|idiom| match idiom {
            LoopVectorIdiom::VectorLoop { header, .. }
            | LoopVectorIdiom::BufferTransfer { header, .. }
            | LoopVectorIdiom::ByteMap { header, .. }
            | LoopVectorIdiom::LoopRegion { header, .. }
            | LoopVectorIdiom::U64SumReduction { header, .. }
            | LoopVectorIdiom::ByteSumReduction { header, .. }
            | LoopVectorIdiom::ByteCountScan { header, .. }
            | LoopVectorIdiom::ByteFindScan { header, .. }
            | LoopVectorIdiom::U64AffineTransform { header, .. } => *header,
        })
        .collect();

    unroll::run(func, &specialized_headers);
}

fn merge_identical_params(func: &SsaFunction, copies: &mut HashMap<ValueId, ValueId>) {
    if !func.blocks.iter().any(|b| b.params.len() > 1) { return; }
    let mut classes = vec![0usize; func.next_value as usize];
    let mut leaders = HashMap::new();
    for block in &func.blocks {
        visit_edges(&block.term, |target, args| {
            if args.len() < 2 { return; }
            leaders.clear();
            for (i, (&arg, &(param, _))) in args.iter().zip(&func.block(target).params).enumerate() {
                let class = &mut classes[param.0 as usize];
                let value = copies.get(&arg).copied().unwrap_or(arg);
                *class = *leaders.entry((*class, value)).or_insert(i + 1);
            }
        });
    }
    for block in &func.blocks {
        for (i, (param, ty)) in block.params.iter().enumerate().skip(1) {
            let leader = classes[param.0 as usize];
            if leader != 0 && leader <= i && block.params[leader - 1].1 == *ty {
                copies.insert(*param, block.params[leader - 1].0);
            }
        }
    }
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
    merge_identical_params(func, &mut copies);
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

fn visit_edges<'a>(term: &'a Terminator, mut edge: impl FnMut(BlockId, &'a [ValueId])) {
    match term {
        Terminator::Jump { target, args } => edge(*target, args),
        Terminator::Branch { then_bb, then_args, else_bb, else_args, .. } => {
            edge(*then_bb, then_args);
            edge(*else_bb, else_args);
        }
        Terminator::Switch { cases, default, .. } => {
            for (_, target, args) in cases {
                edge(*target, args);
            }
            edge(default.0, &default.1);
        }
        _ => {}
    }
}

fn visit_edges_mut(term: &mut Terminator, mut edge: impl FnMut(BlockId, &mut Vec<ValueId>)) {
    match term {
        Terminator::Jump { target, args } => edge(*target, args),
        Terminator::Branch { then_bb, then_args, else_bb, else_args, .. } => {
            edge(*then_bb, then_args);
            edge(*else_bb, else_args);
        }
        Terminator::Switch { cases, default, .. } => {
            for (_, target, args) in cases {
                edge(*target, args);
            }
            edge(default.0, &mut default.1);
        }
        _ => {}
    }
}

fn same_const(a: &SsaConst, b: &SsaConst) -> bool {
    match (a, b) {
        (SsaConst::Unit, SsaConst::Unit) | (SsaConst::NullRef, SsaConst::NullRef) => true,
        (SsaConst::Bool(x), SsaConst::Bool(y)) => x == y,
        (SsaConst::Char(x), SsaConst::Char(y)) => x == y,
        (SsaConst::Int(x, w1), SsaConst::Int(y, w2)) => x == y && w1 == w2,
        (SsaConst::UInt(x, w1), SsaConst::UInt(y, w2)) => x == y && w1 == w2,
        (SsaConst::Float(x, w1), SsaConst::Float(y, w2)) => {
            w1 == w2 && x.to_bits() == y.to_bits()
        }
        (SsaConst::Symbol(x), SsaConst::Symbol(y)) => x == y,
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
    fold_int_binary(op, x, y, width)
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

    pub(super) fn lower_for_test(src: &str) -> (SsaModule, crate::peval::PevalReport) {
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

    fn scalar_loop(src: &str) -> SsaFunction {
        let (mut module, _) = lower_for_test(src);
        optimize_ssa_module(&mut module, &OptConfig { enable_vectorize: false, ..Default::default() });
        module.functions.remove(0)
    }

    #[test]
    fn integer_facts_extract_packed_lanes_and_remove_lossless_conversions() {
        for expr in [
            "(as-u8 (bit-or (as-u16 x) (shl (as-u16 y) 8u32)))",
            "(as-u8 (shr (+ (shl (as-u16 x) 8u32) (as-u16 y)) 8u32))",
            "(as-u8 (bit-and (as-u32 (as-u16 x)) 255u32))",
            "(as-u8 (as-i64 (as-i16 x)))",
            "(as-u8 (shr (shl (as-i16 x) 7u32) 7u32))",
            "(as-u8 (% (as-u16 x) 300u16))",
        ] {
            let f = scalar_loop(&format!("(defn lane ((x U8) (y U8)) U8 {expr})"));
            assert!(matches!(f.blocks[0].term, Terminator::Return(v) if v == f.params[0].0), "{expr}");
            assert!(f.effects.is_pure(), "{expr}");
        }
    }

    #[test]
    fn integer_facts_fold_disjoint_comparisons_joins_and_selects() {
        for (expr, result) in [
            ("(= (bit-or x 8u8) 16u8)", false),
            ("(!= (bit-and (+ (* x 4u8) 1u8) 3u8) 1u8)", false),
            ("(<= (+ (* (as-u16 x) 10u16) 9u16) 2559u16)", true),
            ("(>= (as-i16 (as-i8 x)) -128i16)", true),
            ("(< (if c 32u8 41u8) 42u8)", true),
            ("(> (popcnt (bit-and x 85u8)) 4u32)", false),
            ("(= (if (> (shr x 4u32) 15u8) x 2u8) 2u8)", true),
            ("(= (shr -128i8 7u32) -1i8)", true),
        ] {
            let f = scalar_loop(&format!("(defn compare ((x U8) (c Bool)) Bool {expr})"));
            let block = &f.blocks[0];
            let Terminator::Return(v) = block.term else { panic!("{expr}") };
            assert!(block.insts.iter().any(|i| i.result == v && matches!(i.op,
                InstOp::Const(SsaConst::Bool(b)) if b == result)), "{expr}");
        }
    }

    #[test]
    fn integer_facts_preserve_shift_masks_sign_wrap_and_loop_exits() {
        for (expr, expected) in [("(shr (shl x 3u32) 3u32)", 31), ("(shl (shr x 3u32) 3u32)", 248)] {
            let f = scalar_loop(&format!("(defn extract ((x U8)) U8 {expr})"));
            let block = &f.blocks[0];
            let Terminator::Return(v) = block.term else { panic!("{expr}") };
            let def = |id| block.insts.iter().find(|i| i.result == id).unwrap();
            let InstOp::Intrinsic { op: Intrinsic::BitAnd, args } = &def(v).op else { panic!("{expr}") };
            assert_eq!(args[0], f.params[0].0);
            assert!(matches!(def(args[1]).op, InstOp::Const(SsaConst::UInt(n, IntWidth::U8)) if n == expected));
        }
        for expr in [
            "(< (as-i16 (as-i8 x)) 0i16)",
            "(= (+ x 1u8) 0u8)",
            "(= (* x 4u8) 0u8)",
            "(< (shr (shl (as-i16 x) 8u32) 8u32) 0i16)",
            "(>= z z)",
        ] {
            let f = scalar_loop(&format!("(defn compare ((x U8) (z F64)) Bool {expr})"));
            let block = &f.blocks[0];
            let Terminator::Return(v) = block.term else { panic!("{expr}") };
            assert!(block.insts.iter().any(|i| i.result == v && matches!(i.op, InstOp::Intrinsic { .. })), "{expr}");
        }
        let f = scalar_loop("(defn count () U8 (loop ((i 0u8)) (if (< i 200u8) (recur (+ i 1u8)) i)))");
        assert!(f.blocks.iter().any(|b| matches!(b.term, Terminator::Branch { .. })));
        assert!(f.blocks.iter().any(|b| matches!(b.term, Terminator::Return(_))));
    }

    #[test]
    fn integer_facts_keep_faults_and_writes_when_the_result_is_known() {
        let (ssa, _, _) = compile_and_opt(r#"
            (defn safe ((n U32)) U8 (shl 0u8 (bit-and n 7u32)))
            (defn wide ((n U32)) U8 (bit-and (shl 0u8 (bit-and n 15u32)) 0u8))
            (defn invalid ((x U8)) U8 (bit-and (shr x 8u32) 0u8))
            (defn divide ((x U8)) Bool (< (as-u16 (/ 1u8 x)) 256u16))
            (defn read-byte ((s String)) Bool (< (as-u16 (string-byte-at s 0usize)) 256u16))
            (defn write-byte ((xs (Slice U8)) (x U8)) Bool
              (< (as-u16 (begin (set! xs 0usize x) x)) 256u16))
        "#);
        let get = |name| ssa.functions.iter().find(|f| f.name == name).unwrap();
        assert!(get("safe").effects.is_pure());
        for name in ["safe", "wide", "invalid", "divide", "read-byte", "write-byte"] {
            let f = get(name);
            let block = &f.blocks[0];
            let Terminator::Return(v) = block.term else { panic!("{name}") };
            assert!(block.insts.iter().any(|i| i.result == v && matches!(i.op,
                InstOp::Const(SsaConst::UInt(0, IntWidth::U8) | SsaConst::Bool(true)))), "{name}");
            if name != "safe" {
                assert!(block.insts.iter().any(|i| i.effect.contains(Effect::Raise)), "{name}");
            }
        }
        assert!(get("write-byte").effects.contains(Effect::Write));
    }

    #[test]
    fn unsigned_power_of_two_reductions_preserve_width_and_remove_traps() {
        for w in [IntWidth::U8, IntWidth::U16, IntWidth::U32, IntWidth::U64, IntWidth::USize] {
            let ty = w.name();
            for n in [2u64, 1 << (w.bits() - 1)] {
                let src = format!(r#"
                    (defn quotient ((x {ty})) {ty} (/ x {n}))
                    (defn residue ((x {ty})) {ty} (% x {n}))
                "#);
                let (ssa, _, _) = compile_and_opt(&src);
                for (name, expected, value, width) in [
                    ("quotient", Intrinsic::Shr, u64::from(n.trailing_zeros()), IntWidth::U32),
                    ("residue", Intrinsic::BitAnd, n - 1, w),
                ] {
                    let f = ssa.functions.iter().find(|f| f.name == name).unwrap();
                    assert!(f.effects.is_pure(), "{src}");
                    let block = &f.blocks[0];
                    let Terminator::Return(result) = block.term else { panic!("{src}") };
                    let def = |id| block.insts.iter().find(|i| i.result == id).unwrap();
                    let InstOp::Intrinsic { op, args } = &def(result).op else { panic!("{src}") };
                    assert_eq!((*op, args[0]), (expected, f.params[0].0), "{src}");
                    assert_eq!(def(args[1]).ty, Type::Int(width));
                    assert!(matches!(def(args[1]).op, InstOp::Const(SsaConst::UInt(v, t))
                        if (v, t) == (value, width)), "{src}");
                }
            }
        }
    }

    #[test]
    fn unsigned_power_of_two_reductions_keep_observable_errors() {
        let (ssa, _, _) = compile_and_opt(r#"
            (defn same ((x U64)) U64 (/ x 1u64))
            (defn none ((x U64)) U64 (% x 1u64))
            (defn checked ((x U64)) U64 (% (/ 1u64 x) 1u64))
            (defn quotient ((x U64)) U64 (/ x 0u64))
            (defn residue ((x U64)) U64 (% x 0u64))
            (defn variable ((x USize) (n USize)) USize (% x n))
            (defn odd ((x U16)) U16 (/ x 3u16))
            (defn signed ((x I8)) I8 (/ x 2i8))
            (defn negative ((x I8)) I8 (% x 2i8))
            (defn overflow ((x I8)) I8 (/ x -1i8))
            (defn remainder ((x I8)) I8 (% x -1i8))
        "#);
        let get = |name| ssa.functions.iter().find(|f| f.name == name).unwrap();
        let same = get("same");
        assert!(same.effects.is_pure());
        let Terminator::Return(result) = same.blocks[0].term else { panic!() };
        assert!(result == same.params[0].0 || same.blocks[0].insts.iter().any(|i|
            i.result == result && matches!(i.op, InstOp::Copy(v) if v == same.params[0].0)));
        assert!(get("none").effects.is_pure());
        for name in ["none", "checked"] {
            let block = &get(name).blocks[0];
            let Terminator::Return(result) = block.term else { panic!() };
            assert!(block.insts.iter().any(|i| i.result == result && matches!(i.op,
                InstOp::Const(SsaConst::UInt(0, IntWidth::U64)))));
        }
        for name in ["checked", "quotient", "residue", "variable", "odd", "signed", "negative", "overflow", "remainder"] {
            let f = get(name);
            assert!(f.effects.contains(Effect::Raise), "{name}");
            assert!(f.blocks[0].insts.iter().any(|i| matches!(i.op, InstOp::Intrinsic {
                op: Intrinsic::IntDiv | Intrinsic::IntRem, ..
            })), "{name}");
        }
    }

    #[test]
    fn byte_copy_elision_exposes_a_bounds_proven_scan() {
        let f = scalar_loop(r#"
            (defn sum ((s String)) USize
              (let ((v (buffer->read-slice (string->bytes s))))
                (loop ((i 0usize) (acc 0usize))
                  (if (< i (length v))
                      (recur (+ i 1usize) (+ acc (as-usize (ref v i)))) acc))))
        "#);
        assert_eq!(f.effects, EffectSet::READ);
        assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op,
            InstOp::SliceDataPtr { slice, elem_stride: 1 } if slice == f.params[0].0)));
    }

    #[test]
    fn string_byte_bounds_require_the_same_owner_and_non_wrapping_iteration() {
        for (limit, start, condition, step, safe) in [
            ("s", "0usize", "!=", 1, true),
            ("s", "start", "<", 2, true),
            ("s", "start", "!=", 1, false),
            ("s", "0usize", "!=", 2, false),
            ("other", "0usize", "<", 1, false),
            ("s", "0usize", "<=", 1, false),
        ] {
            let src = format!(r#"
                (defn sum ((s String) (other String) (start USize)) U64
                  (loop ((i {start}) (acc 0u64))
                    (if ({condition} i (string-byte-len {limit}))
                        (recur (+ i {step}usize) (+ acc (as-u64 (string-byte-at s i)))) acc)))
            "#);
            let f = scalar_loop(&src);
            assert_eq!(f.effects.contains(Effect::Raise), !safe, "{src}");
            assert_eq!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op,
                InstOp::UncheckedLoad { elem_stride: 1, elem_ty: Type::Int(IntWidth::U8), .. })), safe, "{src}");
        }
    }

    #[test]
    fn loop_bounds_share_a_preheader_pointer_for_packed_pairs() {
        let f = scalar_loop(r#"
            (defn pairs ((xs (ReadSlice I64))) I64
              (loop ((i 0) (acc 0i64))
                (if (< (+ i 1) (length xs))
                    (recur (+ i 2) (+ acc (* (ref xs i) (ref xs (+ i 1)))))
                    acc)))
        "#);
        assert!(!f.effects.contains(Effect::Raise));
        let entry = &f.blocks[0];
        let ptr = entry.insts.iter().find(|i| matches!(i.op, InstOp::SliceDataPtr { .. })).unwrap();
        assert!(!entry.insts.iter().any(|i| matches!(i.op, InstOp::UncheckedLoad { .. })));
        let Terminator::Jump { target, .. } = entry.term else { panic!() };
        let Terminator::Branch { then_bb, .. } = f.block(target).term else { panic!() };
        assert_eq!(f.block(then_bb).insts.iter().filter(|i| matches!(i.op,
            InstOp::UncheckedLoad { base_ptr, .. } if base_ptr == ptr.result)).count(), 2);
    }

    #[test]
    fn loop_bounds_prove_the_guarded_window_not_wrapped_neighbors() {
        for (start, guard, next, index, safe) in [
            ("0usize", "(< (+ i 1) (length xs))", "(+ i 2)", "i", true),
            ("0usize", "(< (+ i 3) (length xs))", "(+ i 4)", "(+ i 2)", true),
            ("0usize", "(< (+ (* i 4) 3) (length xs))", "(+ i 1)", "(* i 4)", true),
            ("0usize", "(< (+ (* i 4) 3) (length xs))", "(+ i 1)", "(* 4 i)", true),
            ("0usize", "(< (+ (* i 4) 3) (length xs))", "(+ i 1)", "(* 8 i)", false),
            ("0usize", "(< (+ i 1) (length xs))", "(+ i 2)", "(+ i 2)", false),
            ("0usize", "(< (+ i 1) (length xs))", "(+ i 3)", "i", false),
            ("start", "(< (+ i 1) (length xs))", "(+ i 2)", "i", false),
            ("start", "(< (+ i 1) (length xs))", "(+ i 2)", "(+ i 1)", true),
            ("0usize", "(< i (- (length xs) 1))", "(+ i 1)", "i", false),
            ("0usize", "(and (> (length xs) 0) (< i (- (length xs) 1)))", "(+ i 1)", "(+ i 1)", true),
            ("(length xs)", "(>= i 2)", "(- i 2)", "(- i 2)", true),
            ("(length xs)", "(> i 0)", "(- i 2)", "(- i 1)", false),
            ("(length xs)", "(> i 0)", "(- i 1)", "i", false),
        ] {
            let src = format!(r#"
                (defn scan ((xs (ReadSlice I64)) (start USize)) I64
                  (loop ((i {start}) (acc 0i64))
                    (if {guard} (recur {next} (+ acc (ref xs {index}))) acc)))
            "#);
            let func = scalar_loop(&src);
            assert_eq!(func.effects.contains(Effect::Raise), !safe, "{src}");
            assert_eq!(func.blocks.iter().flat_map(|b| &b.insts).any(|i|
                matches!(i.op, InstOp::UncheckedLoad { .. })), safe, "{src}");
        }
    }

    #[test]
    fn loop_bounds_require_a_proof_for_each_slice() {
        for (predicate, limit, safe) in [
            ("(<= a b)", "a", true),
            ("(= a b)", "b", true),
            ("(>= a b)", "a", false),
            ("true", "(if (< a b) a b)", true),
            ("true", "(if (> a b) a b)", false),
        ] {
            let src = format!(r#"
                (defn zip ((xs (ReadSlice I64)) (ys (Slice I64))) Unit
                  (let ((a (length xs)) (b (length ys)))
                    (if {predicate}
                        (let ((n {limit}))
                          (loop ((i 0usize))
                            (if (< i n)
                                (begin (set! ys i (ref xs i)) (recur (+ i 1)))
                                ())))
                        ())))
            "#);
            let func = scalar_loop(&src);
            assert_eq!(func.effects.contains(Effect::Raise), !safe, "{src}");
            assert_eq!(func.blocks.iter().flat_map(|b| &b.insts).any(|i|
                matches!(i.op, InstOp::UncheckedStore { .. })), safe, "{src}");
        }
    }

    #[test]
    fn loop_unroll_preserves_wrapping_seeds_and_scalar_remainders() {
        fn execute(f: &SsaFunction, n: i64, seed: i64) -> i64 {
            let mut values = vec![None; f.next_value as usize];
            for (&(v, _), k) in f.params.iter().zip([n, seed]) {
                values[v.0 as usize] = Some(SsaConst::Int(k, IntWidth::I64));
            }
            let mut block = &f.blocks[0];
            for _ in 0..128 {
                for inst in &block.insts {
                    let value = match &inst.op {
                        InstOp::Const(c) => c.clone(),
                        InstOp::Intrinsic { op, args } => fold_const_bin(*op,
                            values[args[0].0 as usize].as_ref().unwrap(),
                            values[args[1].0 as usize].as_ref().unwrap()).unwrap(),
                        op => panic!("unexpected integer loop operation {op:?}"),
                    };
                    values[inst.result.0 as usize] = Some(value);
                }
                let (target, args) = match &block.term {
                    Terminator::Jump { target, args } => (target, args),
                    Terminator::Branch { cond, then_bb, then_args, else_bb, else_args } => {
                        let Some(SsaConst::Bool(taken)) = values[cond.0 as usize] else { panic!() };
                        if taken { (then_bb, then_args) } else { (else_bb, else_args) }
                    }
                    Terminator::Return(v) => return const_as_i64(values[v.0 as usize].as_ref().unwrap()).unwrap(),
                    term => panic!("unexpected loop terminator {term:?}"),
                };
                block = f.block(*target);
                let incoming: Vec<_> = args.iter().map(|v| values[v.0 as usize].clone().unwrap()).collect();
                assert_eq!(incoming.len(), block.params.len());
                for (&(p, _), value) in block.params.iter().zip(incoming) {
                    values[p.0 as usize] = Some(value);
                }
            }
            panic!("integer loop did not terminate")
        }

        for (start, guard, update, body) in [
            ("0i64", "(< i n)", "(+ i 1)", "(+ acc (* i i))"),
            ("n", "(> i 0)", "(- i 2)", "(* i acc)"),
            ("n", "(< (+ i 1) 21)", "(+ i 3)", "(+ acc (+ i 1))"),
        ] {
            let src = format!(r#"
                (defn reduce ((n I64) (seed I64)) I64
                  (loop ((i {start}) (acc seed))
                    (if {guard} (recur {update} {body}) acc)))
            "#);
            let scalar = scalar_loop(&src);
            let mut unrolled = scalar.clone();
            pass_unroll_counted_loops(&mut unrolled, &mut OptReport::default());
            let Terminator::Jump { target, .. } = unrolled.blocks[0].term else { panic!() };
            assert_eq!(unrolled.block(target).params.len(), 3, "{src}");
            for n in -2..=24 {
                let seed = i64::MAX - 4;
                assert_eq!(execute(&unrolled, n, seed), execute(&scalar, n, seed), "{src} n={n}");
            }
        }
    }

    #[test]
    fn loop_unroll_keeps_observable_partial_sums_serial() {
        let mut f = scalar_loop(r#"
            (defn prefix ((xs (ReadSlice I64))) I64
              (loop ((i 0usize) (sum 0i64) (previous 0i64))
                (if (< i (length xs))
                    (recur (+ i 1) (+ sum (ref xs i)) sum)
                    previous)))
        "#);
        pass_unroll_counted_loops(&mut f, &mut OptReport::default());
        let Terminator::Jump { target, .. } = f.blocks[0].term else { panic!() };
        let header = f.block(target);
        assert_eq!(header.params.len(), 3);
        let Terminator::Branch { then_bb, .. } = header.term else { panic!() };
        let latch = f.block(then_bb);
        let Terminator::Jump { args, .. } = &latch.term else { panic!() };
        let sums: Vec<_> = latch.insts.iter().filter(|i| i.ty == Type::Int(IntWidth::I64)
            && matches!(i.op, InstOp::Intrinsic { op: Intrinsic::IntAdd, .. })).collect();
        assert_eq!(sums.len(), 2);
        assert_eq!((args[1], args[2]), (sums[1].result, sums[0].result));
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
    fn eliminated_bounds_still_allow_private_storage_to_promote_after_inlining() {
        let f = scalar_loop(r#"
            (defn main ((x I64) (y I64)) I64
              (let ((b (the (Buffer I64) (make-zeroed-buffer 2))))
                (buffer-set! b 0 x)
                (buffer-set! b 1 y)
                (swap-sum b)))
            (defn swap-sum ((b (Buffer I64))) I64
              (let ((tmp (buffer-ref b 1)))
                (buffer-set! b 1 (buffer-ref b 0))
                (buffer-set! b 0 tmp)
                (- (buffer-ref b 0) (buffer-ref b 1))))
        "#);
        let insts: Vec<_> = f.blocks.iter().flat_map(|b| &b.insts).collect();
        assert!(f.effects.is_pure(), "{f:#?}");
        assert!(insts.iter().any(|i| matches!(&i.op,
            InstOp::Intrinsic { op: Intrinsic::IntSub, args } if args == &[f.params[1].0, f.params[0].0])), "{f:#?}");
        assert!(!insts.iter().any(|i| matches!(i.op, InstOp::SliceDataPtr { .. } | InstOp::UncheckedLoad { .. }
            | InstOp::UncheckedStore { .. } | InstOp::Intrinsic { op: Intrinsic::BufNewZeroed, .. })));
    }

    #[test]
    fn join_parameters_require_agreement_on_every_backedge() {
        let (mut ssa, _) = lower_for_test(r#"
            (defn combine ((n I64) (x I64)) I64
              (loop ((i n) (a x) (b x) (c x) (dead x))
                (if (= i 0) (+ a (- b c))
                    (let ((next (+ b i)))
                      (if (< i 3)
                          (recur (- i 1) next next next (+ dead i))
                          (recur (- i 1) c next next (+ dead i)))))))
        "#);
        let f = &mut ssa.functions[0];
        pass_dce(f, &mut OptReport::default());
        let Terminator::Jump { target, .. } = f.blocks[0].term else { panic!() };
        let header = f.block(target);
        assert_eq!(header.params.len(), 3, "{f:#?}");
        let mut edges = Vec::new();
        for block in &f.blocks {
            visit_edges(&block.term, |dest, args| {
                if dest == target { edges.push(args); }
            });
        }
        assert_eq!(edges.len(), 3);
        assert!(edges.iter().all(|args| args.len() == 3));
        assert_eq!(edges.iter().filter(|args| args[1] != args[2]).count(), 1);
        let sub = f.blocks.iter().flat_map(|bb| &bb.insts).find_map(|inst| match &inst.op {
            InstOp::Intrinsic { op: Intrinsic::IntSub, args } if args[0] == header.params[2].0 => Some(args),
            _ => None,
        }).unwrap();
        assert_eq!(sub[0], sub[1]);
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
    fn only_complete_string_scans_replace_the_function_body() {
        for (init, bound, found) in [("0usize", "s", true), ("1usize", "s", false), ("0usize", "other", false)] {
            let (module, _, _) = compile_and_opt(&format!(r#"
                (defn count ((s String) (other String)) USize
                  (loop ((i {init}) (n 0usize))
                    (if (< i (string-byte-len {bound}))
                        (recur (+ i 1usize) (+ n (if (= (string-byte-at s i) 97u8) 1usize 0usize))) n)))
            "#));
            assert_eq!(matches!(module.functions[0].vector_idioms.as_slice(),
                [LoopVectorIdiom::ByteCountScan { .. }]), found, "{init} {bound}");
        }
    }

    #[test]
    fn bounded_search_requires_the_same_limit_and_no_other_observable_access() {
        for (body, miss, fast) in [
            ("", "end", true), ("", "lo", false), ("(gc-collect!)", "end", false),
            ("(string-byte-at s end)", "end", false),
        ] {
            let (module, _, _) = compile_and_opt(&format!(r#"
                (defn find ((s String) (lo USize) (end USize) (b U8)) USize
                  (loop ((i lo))
                    (if (< i end) (begin {body} (if (= b (string-byte-at s i)) i (recur (+ i 1usize)))) {miss})))
            "#));
            assert_eq!(matches!(module.functions[0].vector_idioms.as_slice(),
                [LoopVectorIdiom::ByteFindScan { start: Some(_), .. }]), fast, "{body} {miss}");
        }
    }

    #[test]
    fn byte_maps_need_independent_windows_and_no_live_loop_state() {
        for (initial, step, transform, effect, result, expected) in [
            (0, 1, "b", "", "out", true),
            (0, 1, "(if (< (- b 65u8) 26u8) (+ b 32u8) b)", "", "out", true),
            (0, 1, "(if (= b 222u8) 255u8 b)", "", "out", true),
            (0, 1, "(if (!= target b) b replacement)", "", "out", true),
            (0, 1, "(if (= b target) replacement 0u8)", "", "out", false),
            (0, 1, "(if (= (+ b 1u8) target) replacement b)", "", "out", false),
            (0, 1, "(if (= b target) (+ b replacement) b)", "", "out", false),
            (1, 1, "b", "", "out", false),
            (0, 2, "b", "", "out", false),
            (0, 1, "b", "(gc-collect!)", "out", false),
            (0, 1, "(if (< (- b 65u8) 26u8) (+ b 32u8) 9u8)", "", "out", false),
            (0, 1, "b", "", "(begin (println i) out)", false),
        ] {
            let body = format!(r#"
                (defn copy ((s String) (start USize) (end USize) (target U8) (replacement U8)) (Buffer U8)
                  (if (or (> start end) (> end (string-byte-len s))) (raise "bounds") ())
                  (let ((out (the (Buffer U8) (make-zeroed-buffer (- end start)))))
                    (loop ((i start) (j {initial}usize))
                      (if (< i end)
                          (let ((b (string-byte-at s i)))
                            {effect}
                            (buffer-set! out j {transform})
                            (recur (+ i 1usize) (+ j {step}usize))) {result}))))
            "#);
            let (ssa, _, _) = compile_and_opt(&body);
            let f = &ssa.functions[0];
            assert_eq!(matches!(f.vector_idioms.as_slice(), [LoopVectorIdiom::ByteMap { .. }]), expected, "{body}");
        }
    }

    #[test]
    fn buffer_fills_require_invariant_bits_and_no_observable_iteration() {
        for (ty, write, result, expected) in [
            ("U32", "(buffer-set! b i seed)", "n", true),
            ("F32", "(buffer-set! b i -0.0f32)", "n", true),
            ("Bool", "(buffer-set! b i true)", "n", true),
            ("String", "(buffer-clear! b i)", "n", true),
            ("String", "(buffer-set! b i seed)", "n", false),
            ("USize", "(buffer-set! b i i)", "n", false),
            ("U8", "(buffer-set! b i seed)", "i", false),
            ("U8", "(gc-collect!) (buffer-set! b i seed)", "n", false),
            ("U8", "(buffer-ref b 3usize) (buffer-clear! b i)", "n", false),
        ] {
            let src = format!(r#"
                (defn paint ((b (Buffer {ty})) (n USize) (seed {ty})) USize
                  (loop ((i 0usize))
                    (if (< i n) (begin {write} (recur (+ i 1usize))) {result})))
            "#);
            let (ssa, _, _) = compile_and_opt(&src);
            let fills = ssa.functions[0].vector_idioms.iter().any(|idiom| matches!(idiom,
                LoopVectorIdiom::BufferTransfer { plan: flisp_ir::BufferTransfer {
                    source: flisp_ir::TransferSource::Fill(_), ..
                }, .. }));
            assert_eq!(fills, expected, "{src}");
        }
    }

    #[test]
    fn packed_copy_requires_unit_stride_and_no_observable_loop_state() {
        for (ty, step, effect, value, result, expected) in [
            ("U16", 1, "", "x", "n", true),
            ("F64", 1, "", "x", "n", true),
            ("String", 1, "", "x", "n", false),
            ("U16", 2, "", "x", "n", false),
            ("U16", 1, "(gc-collect!)", "x", "n", false),
            ("U16", 1, "(buffer-ref b 0usize)", "x", "n", false),
            ("U16", 1, "", "(+ x 1u16)", "n", false),
            ("U16", 1, "", "x", "i", false),
        ] {
            let src = format!(r#"
                (defn slide ((b (Buffer {ty})) (n USize) (start USize)) USize
                  (loop ((i 0usize))
                    (if (< i n)
                        (let ((x (buffer-ref b (+ start i))))
                          {effect}
                          (buffer-set! b i {value})
                          (recur (+ i {step}usize)))
                        {result})))
            "#);
            let (ssa, _, _) = compile_and_opt(&src);
            let regions = &ssa.functions[0].vector_idioms;
            assert_eq!(matches!(regions.as_slice(), [LoopVectorIdiom::BufferTransfer { .. }]), expected, "{src}");
        }
    }

    #[test]
    fn affine_transform_requires_exact_loop_and_effects() {
        for (entry_effect, extra_read, step, extra_param, extra_arg, expected) in [
            ("", "", 1, "", "", true),
            ("(make-buffer 1 0u64)", "", 1, "", "", false),
            ("", "(ref dst i)", 1, "", "", false),
            ("", "", 2, "", "", false),
            ("", "", 1, "(j 0usize)", "(+ j 1)", true),
            ("", "(ref dst j)", 1, "(j 0usize)", "(+ j 2)", false),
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
