use flisp_common::Effect;
use flisp_ir::{
    BlockId, DomTree, InstOp, Intrinsic, NaturalLoop, SsaConst, SsaFunction, Terminator, ValueId,
    find_natural_loops,
    type_is_gc_heap_ref, visit_inst_operands, visit_term_operands,
};
use std::collections::{HashMap, HashSet};

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Location {
    Reg(u8),
    StackSlot(i32),
}

/// Sequentialize a parallel assignment with distinct destinations. Counts
/// track which original destinations are still needed as sources. Removing
/// an acyclic move releases at most one other move; the remainder consists
/// of disjoint cycles and needs one scratch location.
///
/// Expected O(n) time and O(n) space, including fan-out and spill locations.
/// See https://compcertssa.gitlabpages.inria.fr/html/compcert.lib.Parmov.html
pub(crate) fn schedule_moves(
    moves: &mut Vec<(Location, Location)>,
    scratch: Location,
    mut emit: impl FnMut(Location, Location),
) {
    moves.retain(|(src, dst)| src != dst);
    match moves.as_slice() {
        [] => return,
        &[(src, dst)] => {
            emit(dst, src);
            moves.clear();
            return;
        }
        _ => {}
    }
    let writer: HashMap<_, _> = moves.iter().enumerate().map(|(i, &(_, dst))| (dst, i)).collect();
    debug_assert_eq!(writer.len(), moves.len(), "parallel destinations must be distinct");
    debug_assert!(moves.iter().all(|&(src, dst)| src != scratch && dst != scratch));
    const EMITTED: usize = usize::MAX;
    let mut uses = vec![0usize; moves.len()];
    for &(src, _) in &*moves {
        if let Some(&i) = writer.get(&src) {
            uses[i] += 1;
        }
    }
    for start in 0..moves.len() {
        let mut i = start;
        while uses[i] == 0 {
            let (src, dst) = moves[i];
            emit(dst, src);
            uses[i] = EMITTED;
            let Some(&writer) = writer.get(&src) else { break };
            uses[writer] -= 1;
            i = writer;
        }
    }
    for start in 0..moves.len() {
        if uses[start] == EMITTED {
            continue;
        }
        let (src, dst) = moves[start];
        emit(scratch, src);
        let mut i = writer[&src];
        while i != start {
            let (src, dst) = moves[i];
            emit(dst, src);
            uses[i] = EMITTED;
            i = writer[&src];
        }
        emit(dst, scratch);
        uses[start] = EMITTED;
    }
    moves.clear();
}

struct LiveInterval {
    val: ValueId,
    start: usize,
    end: usize,
    is_ref: bool,
    spans_call: bool,
    weight: u64,
}

pub(crate) struct RegAllocResult {
    pub locations: HashMap<ValueId, Location>,
    pub frame_bytes: u32,
    pub has_calls: bool,
    /// Ordered list of GC heap-ref `ValueId`s that MUST live in the `GcShadowFrame` slots
    /// (empty for pure/non-allocating kernels -> ZERO shadow-stack overhead!).
    pub(crate) gc_shadow_vals: Vec<(usize, ValueId)>,
    pub(crate) gc_shadow_count: usize,
    pub(crate) rpo: Vec<BlockId>,
    pub(crate) loops: Vec<flisp_ir::NaturalLoop>,
}

/// Returns true if an intrinsic executes purely inline in x86-64 without calling a runtime helper
/// (note: trapping ops like `IntDiv`/`Shl` only call `raise_trap` on error, which does not return).
pub fn intrinsic_is_inline_x86_64(op: Intrinsic) -> bool {
    use Intrinsic::*;
    matches!(
        op,
        IntAdd
            | IntSub
            | IntMul
            | IntDiv
            | IntRem
            | IntNeg
            | Eq
            | Ne
            | Lt
            | Le
            | Gt
            | Ge
            | BitAnd
            | BitOr
            | BitXor
            | BitNot
            | Shl
            | Shr
            | Rotl
            | Rotr
            | Clz
            | Ctz
            | Popcnt
            | SaturatingAdd
            | SaturatingSub
            | SaturatingMul
            | BoolNot
            | IntCast
            | IntToFloat
            | FloatToInt
            | FloatCast
            | FAdd
            | FSub
            | FMul
            | FDiv
            | FMin
            | FMax
            | FNeg
            | FAbs
            | FSqrt
            | FFloor
            | FCeil
            | BitcastF64ToU64
            | BitcastU64ToF64
            | BitcastF32ToU32
            | BitcastU32ToF32
            | CharToU32
            | U32ToChar
            | CellGet
            | StrByteLen
            | StrByteAt
    )
}

/// Returns true if emitting this SSA instruction emits a native `call` instruction
/// (clobbering caller-saved registers).
pub fn inst_clobbers_caller_saved(op: &InstOp) -> bool {
    match op {
        InstOp::Const(
            SsaConst::String(_)
            | SsaConst::BigInt(_)
            | SsaConst::Datum(_)
            | SsaConst::Syntax(_)
            | SsaConst::FuncRef(_),
        ) => true,
        InstOp::Const(_)
        | InstOp::Copy(_)
        | InstOp::SliceLen(_)
        | InstOp::SliceDataPtr { .. }
        | InstOp::UncheckedLoad { .. }
        | InstOp::UncheckedStore { .. }
        | InstOp::CheckedLoad { .. }
        | InstOp::LoadField { .. }
        | InstOp::LoadTag(_)
        | InstOp::LoadVariantField { .. }
        | InstOp::LoadCapture { .. }
        | InstOp::Select { .. } => false,
        InstOp::CheckedStore { elem_ty, .. } => {
            type_is_gc_heap_ref(elem_ty)
                || matches!(elem_ty, flisp_ir::Type::Slice(_) | flisp_ir::Type::ReadSlice(_) | flisp_ir::Type::FrozenBuffer(_) | flisp_ir::Type::BigInt)
        }
        InstOp::StoreField {
            needs_write_barrier,
            ..
        } => *needs_write_barrier,
        InstOp::Intrinsic { op, .. } => !intrinsic_is_inline_x86_64(*op),
        _ => true,
    }
}

/// Returns true if executing this SSA instruction may trigger a GC allocation / collection.
pub fn inst_may_gc(op: &InstOp) -> bool {
    match op {
        InstOp::Const(
            SsaConst::String(_)
            | SsaConst::BigInt(_)
            | SsaConst::Datum(_)
            | SsaConst::Syntax(_)
            | SsaConst::FuncRef(_),
        ) => true,
        InstOp::AllocRecord { .. }
        | InstOp::AllocSum { .. }
        | InstOp::MakeClosure { .. }
        | InstOp::MakeVau { .. }
        | InstOp::CaptureEnv { .. }
        | InstOp::Operate { .. }
        | InstOp::CallDirect { .. }
        | InstOp::CallIndirect { .. }
        | InstOp::Box { .. }
        | InstOp::TryCast { .. }
        | InstOp::TryCatch { .. }
        | InstOp::WithDelimiter { .. }
        | InstOp::CallCC { .. }
        | InstOp::PushExtent { .. }
        | InstOp::PopExtent
        | InstOp::EnterScratch { .. } => true,
        InstOp::Intrinsic { op, .. } => !intrinsic_is_inline_x86_64(*op),
        _ => false,
    }
}

#[derive(Default)]
struct FrameSlots(std::collections::BinaryHeap<std::cmp::Reverse<(usize, usize)>>);

impl FrameSlots {
    fn assign(&mut self, iv: &LiveInterval) -> usize {
        let slot = match self.0.peek() {
            Some(&std::cmp::Reverse((end, slot))) if end < iv.start => {
                self.0.pop();
                slot
            }
            _ => self.0.len(),
        };
        self.0.push(std::cmp::Reverse((iv.end, slot)));
        slot
    }
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub(crate) fn linear_scan_alloc_with_predicate(
    func: &SsaFunction,
    caller_saved_regs: &[u8],
    callee_saved_regs: &[u8],
    skip_vals: &HashSet<ValueId>,
    inline_intrinsic_override: Option<&dyn Fn(Intrinsic, &[ValueId], &flisp_ir::Type, &HashMap<ValueId, flisp_ir::Type>) -> bool>,
    managed: bool,
    tail_call_clobbers_caller_saved: bool,
    entry_regs: &[u8],
    return_reg: Option<u8>,
) -> RegAllocResult {
    let rpo = func.rpo();
    let val_types = func.val_type_map();
    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    let mut block_depth = vec![0u32; func.blocks.len()];
    for lp in &loops {
        for &b in &lp.body {
            block_depth[b.0 as usize] += 1;
        }
    }

    // Collect block-argument coalescing hints (edge arg <-> target block param).
    let mut hints: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
    let mut add_edge_hints = |target: BlockId, args: &[ValueId]| {
        for (&arg, &(param, _)) in args.iter().zip(&func.block(target).params) {
            if !skip_vals.contains(&arg) && !skip_vals.contains(&param) {
                hints.entry(arg).or_default().push(param);
                hints.entry(param).or_default().push(arg);
            }
        }
    };
    for &b in &rpo {
        match &func.block(b).term {
            Terminator::Jump { target, args } => add_edge_hints(*target, args),
            Terminator::Branch {
                then_bb,
                then_args,
                else_bb,
                else_args,
                ..
            } => {
                add_edge_hints(*then_bb, then_args);
                add_edge_hints(*else_bb, else_args);
            }
            Terminator::Switch { cases, default, .. } => {
                for (_, tb, a) in cases {
                    add_edge_hints(*tb, a);
                }
                add_edge_hints(default.0, &default.1);
            }
            _ => {}
        }
    }

    let mut result_hints = HashSet::new();
    let mut intervals: HashMap<ValueId, (usize, usize, bool, u64)> = HashMap::new();
    let mut pos = 0usize;
    let mut call_positions: Vec<usize> = Vec::new();
    let mut tail_call_positions: Vec<usize> = Vec::new();
    let mut gc_safepoint_positions: Vec<usize> = Vec::new();
    let mut expanded = ExpandedUses::new(func, skip_vals);

    let num_blocks = func.blocks.len();
    let max_val_id = func
        .params
        .iter()
        .map(|(v, _)| v.0)
        .chain(func.blocks.iter().flat_map(|bb| {
            bb.params
                .iter()
                .map(|(v, _)| v.0)
                .chain(bb.insts.iter().map(|i| i.result.0))
        }))
        .max()
        .map_or(0, |m| m as usize + 1);
    let bit_words = max_val_id.div_ceil(64).max(1);
    let mut block_defs: Vec<Vec<u64>> = vec![vec![0u64; bit_words]; num_blocks];
    let mut block_uses: Vec<Vec<u64>> = vec![vec![0u64; bit_words]; num_blocks];
    let set_bit = |bits: &mut [u64], v: ValueId| {
        let idx = v.0 as usize;
        if idx < bits.len() * 64 {
            bits[idx / 64] |= 1u64 << (idx % 64);
        }
    };
    let has_bit = |bits: &[u64], v: ValueId| -> bool {
        let idx = v.0 as usize;
        idx < bits.len() * 64 && (bits[idx / 64] & (1u64 << (idx % 64))) != 0
    };
    let mut bb_range: HashMap<u32, (usize, usize)> = HashMap::new();
    for &b in &rpo {
        let bi = b.0 as usize;
        let depth_w = 10u64.saturating_pow(block_depth[bi].min(6));
        pos += 1;
        let bb_start = pos;
        let bb = func.block(b);
        for &(pv, ref ty) in &bb.params {
            set_bit(&mut block_defs[bi], pv);
            intervals
                .entry(pv)
                .and_modify(|e| {
                    e.1 = e.1.max(pos);
                    e.3 = e.3.saturating_add(depth_w.saturating_mul(2));
                })
                .or_insert((pos, pos, type_is_gc_heap_ref(ty), depth_w.saturating_mul(2)));
        }
        for inst in &bb.insts {
            if return_reg.is_some() && matches!(inst.op, InstOp::CallDirect { .. } | InstOp::CallIndirect { .. }) {
                result_hints.insert(inst.result);
            }
            let use_pos = pos + 1;
            pos += 2;
            let is_bigint_cmp = inst_is_bigint_cmp(&inst.op, &val_types);
            let is_non_inline_intr = match (&inst.op, inline_intrinsic_override) {
                (InstOp::Intrinsic { op, args }, Some(pred)) => !pred(*op, args, &inst.ty, &val_types),
                _ => false,
            };
            if inst_clobbers_caller_saved(&inst.op) || is_bigint_cmp || is_non_inline_intr {
                call_positions.push(use_pos);
            }
            if managed && (inst_may_gc(&inst.op) || is_bigint_cmp || is_non_inline_intr || inst.effect.contains(Effect::Raise)) {
                gc_safepoint_positions.push(use_pos);
            }
            if skip_vals.contains(&inst.result) {
                continue;
            }
            for &u in expanded.inst(&inst.op) {
                if !has_bit(&block_defs[bi], u) {
                    set_bit(&mut block_uses[bi], u);
                }
                let is_ref = val_types.get(&u).is_some_and(type_is_gc_heap_ref);
                intervals
                    .entry(u)
                    .and_modify(|e| {
                        e.1 = e.1.max(use_pos);
                        e.3 = e.3.saturating_add(depth_w);
                    })
                    .or_insert((0, use_pos, is_ref, depth_w));
            }
            set_bit(&mut block_defs[bi], inst.result);
            intervals.insert(inst.result, (pos, pos, type_is_gc_heap_ref(&inst.ty), depth_w));
        }
        pos += 1;
        if managed && matches!(bb.term, Terminator::Raise(_)) {
            gc_safepoint_positions.push(pos);
        }
        if return_reg.is_some() && let Terminator::Return(v) = bb.term {
            result_hints.insert(v);
        }
        if tail_call_clobbers_caller_saved
            && matches!(bb.term, Terminator::TailCallDirect { .. } | Terminator::TailCallIndirect { .. })
        {
            tail_call_positions.push(pos);
        }
        for &u in expanded.term(&bb.term) {
            if !has_bit(&block_defs[bi], u) {
                set_bit(&mut block_uses[bi], u);
            }
            let is_ref = val_types.get(&u).is_some_and(type_is_gc_heap_ref);
            intervals
                .entry(u)
                .and_modify(|e| {
                    e.1 = e.1.max(pos);
                    e.3 = e.3.saturating_add(depth_w);
                })
                .or_insert((0, pos, is_ref, depth_w));
        }
        bb_range.insert(b.0, (bb_start, pos));
    }

    // Exact backward iterative CFG liveness via dense bitsets (O(B * V / 64)).
    let mut succ_param_masks: Vec<Vec<u64>> = vec![vec![0u64; bit_words]; num_blocks];
    for bb in &func.blocks {
        let bi = bb.id.0 as usize;
        for &(pv, _) in &bb.params {
            set_bit(&mut succ_param_masks[bi], pv);
        }
    }
    let mut live_in: Vec<Vec<u64>> = vec![vec![0u64; bit_words]; num_blocks];
    let mut live_out: Vec<Vec<u64>> = vec![vec![0u64; bit_words]; num_blocks];
    let mut out_tmp = vec![0u64; bit_words];
    let mut in_tmp = vec![0u64; bit_words];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().rev() {
            let bi = b.0 as usize;
            out_tmp.fill(0);
            for succ in func.block(b).term.successors() {
                let si = succ.0 as usize;
                for w in 0..bit_words {
                    out_tmp[w] |= live_in[si][w] & !succ_param_masks[si][w];
                }
            }
            let mut block_changed = false;
            for w in 0..bit_words {
                in_tmp[w] = block_uses[bi][w] | (out_tmp[w] & !block_defs[bi][w]);
                if out_tmp[w] != live_out[bi][w] || in_tmp[w] != live_in[bi][w] {
                    block_changed = true;
                }
            }
            if block_changed {
                live_out[bi].copy_from_slice(&out_tmp);
                live_in[bi].copy_from_slice(&in_tmp);
                changed = true;
            }
        }
    }

    // Extend live intervals over every block where a value is live-in or live-out.
    for &b in &rpo {
        let bi = b.0 as usize;
        let Some(&(bb_start, bb_end)) = bb_range.get(&b.0) else {
            continue;
        };
        for (w, &bits) in live_out[bi].iter().enumerate() {
            let mut rem = bits;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let v = ValueId((w * 64 + tz) as u32);
                if let Some(entry) = intervals.get_mut(&v) {
                    entry.1 = entry.1.max(bb_end);
                    if has_bit(&live_in[bi], v) {
                        entry.0 = entry.0.min(bb_start);
                    }
                }
            }
        }
        for (w, &bits) in live_in[bi].iter().enumerate() {
            let mut rem = bits;
            while rem != 0 {
                let tz = rem.trailing_zeros() as usize;
                rem &= rem - 1;
                let v = ValueId((w * 64 + tz) as u32);
                if let Some(entry) = intervals.get_mut(&v) {
                    entry.1 = entry.1.max(bb_start);
                }
            }
        }
    }

    let mut sorted: Vec<LiveInterval> = intervals
        .into_iter()
        .map(|(val, (start, end, is_ref, weight))| {
            let first = call_positions.partition_point(|&position| position <= start);
            let spans_regular_call = call_positions.get(first).is_some_and(|&position| position < end);
            LiveInterval {
                val,
                start,
                end,
                is_ref,
                spans_call: spans_regular_call,
                weight,
            }
        })
        .collect();
    sorted.sort_by_key(|iv| (iv.start, iv.val.0));

    // Safepoint-exact GC shadow-frame pinning: ONLY pin GC heap-ref values whose live interval
    // actually spans a GC safepoint! Short-lived refs between safepoints stay in registers.
    let mut gc_shadow_vals = Vec::new();
    let mut root_slots = FrameSlots::default();
    let mut gc_shadow_set: HashSet<ValueId> = HashSet::new();
    if managed && !gc_safepoint_positions.is_empty() {
        for iv in &sorted {
            if !iv.is_ref {
                continue;
            }
            let first_sp = gc_safepoint_positions.partition_point(|&p| p <= iv.start);
            let spans_sp = gc_safepoint_positions
                .get(first_sp)
                .is_some_and(|&p| p <= iv.end);
            if spans_sp && gc_shadow_set.insert(iv.val) {
                gc_shadow_vals.push((root_slots.assign(iv), iv.val));
            }
        }
    }

    if !gc_shadow_vals.is_empty() && !tail_call_positions.is_empty() {
        for iv in &mut sorted {
            let first = tail_call_positions.partition_point(|&p| p <= iv.start);
            iv.spans_call |= tail_call_positions.get(first).is_some_and(|&p| p <= iv.end);
        }
    }
    let incoming: HashMap<_, _> = func.params.iter().zip(entry_regs)
        .map(|(&(v, _), &r)| (v, r)).collect();
    let callee_set: HashSet<u8> = callee_saved_regs.iter().copied().collect();
    let mut free_caller: Vec<u8> = caller_saved_regs.iter().rev().copied().collect();
    let mut free_callee: Vec<u8> = callee_saved_regs.iter().rev().copied().collect();
    let mut active: Vec<(usize, u8, ValueId, u64)> = Vec::with_capacity(free_caller.len() + free_callee.len());
    let mut locations: HashMap<ValueId, Location> = HashMap::new();
    let mut has_spills = false;

    for iv in &sorted {
        if gc_shadow_set.contains(&iv.val) {
            continue;
        }

        let mut i = 0;
        while i < active.len() {
            if active[i].0 < iv.start {
                let (_, reg, _, _) = active.swap_remove(i);
                if callee_set.contains(&reg) {
                    free_callee.push(reg);
                } else {
                    free_caller.push(reg);
                }
            } else {
                i += 1;
            }
        }

        // Check coalescing partner hints before picking a generic free register.
        let mut hinted_reg = if !iv.spans_call {
            let preferred = if iv.start == 0 { incoming.get(&iv.val).copied() }
                else { return_reg.filter(|_| result_hints.contains(&iv.val)) };
            preferred.and_then(|pref| free_caller.iter().position(|&r| r == pref))
                .map(|pos| free_caller.remove(pos))
        } else {
            None
        };
        if hinted_reg.is_none() && let Some(partners) = hints.get(&iv.val) {
            for &partner in partners {
                if let Some(&Location::Reg(pref)) = locations.get(&partner) {
                    if !iv.spans_call {
                        if let Some(pos) = free_caller.iter().position(|&r| r == pref) {
                            hinted_reg = Some(free_caller.remove(pos));
                            break;
                        }
                    }
                    if let Some(pos) = free_callee.iter().position(|&r| r == pref) {
                        hinted_reg = Some(free_callee.remove(pos));
                        break;
                    }
                }
            }
        }

        let picked = hinted_reg.or_else(|| {
            if iv.spans_call {
                free_callee.pop()
            } else {
                free_caller.pop().or_else(|| free_callee.pop())
            }
        });

        if let Some(reg) = picked {
            locations.insert(iv.val, Location::Reg(reg));
            active.push((iv.end, reg, iv.val, iv.weight));
        } else {
            // Spill victim heuristic: prefer spilling the lowest loop-depth weight interval,
            // breaking ties by furthest end point.
            let victim_idx = active
                .iter()
                .enumerate()
                .filter(|(_, (_, reg, _, _))| !iv.spans_call || callee_set.contains(reg))
                .min_by_key(|(_, (end, _, _, w))| (*w, std::cmp::Reverse(*end)))
                .map(|(idx, _)| idx);

            if let Some(vi) = victim_idx {
                let (vend, _, _, vw) = active[vi];
                if vw < iv.weight || (vw == iv.weight && vend > iv.end) {
                    let (_, vreg, vval, _) = active.swap_remove(vi);
                    locations.insert(iv.val, Location::Reg(vreg));
                    locations.remove(&vval);
                    has_spills = true;
                    active.push((iv.end, vreg, iv.val, iv.weight));
                    continue;
                }
            }
            has_spills = true;
        }
    }

    let mut spill_slots = FrameSlots::default();
    if has_spills {
        for iv in &sorted {
            if gc_shadow_set.contains(&iv.val) || locations.contains_key(&iv.val) {
                continue;
            }
            let slot = spill_slots.assign(iv);
            locations.insert(iv.val, Location::StackSlot(-8 * (slot as i32 + 1)));
        }
    }
    let frame_bytes = spill_slots.0.len() as u32 * 8;

    RegAllocResult {
        locations,
        frame_bytes,
        has_calls: !call_positions.is_empty(),
        gc_shadow_vals,
        gc_shadow_count: root_slots.0.len(),
        rpo,
        loops,
    }
}

pub(crate) struct ShadowMaps {
    pub sites: HashMap<(BlockId, usize), usize>,
    pub masks: Vec<Vec<u64>>,
}

/// Backward CFG liveness for the actual GC slots, not the register allocator's
/// enclosing linear intervals. Block arguments are uses at the jump and defs
/// at the target. See https://llvm.org/docs/Statepoints.html.
pub(crate) fn shadow_maps_with_skip(
    func: &SsaFunction,
    order: &[BlockId],
    roots: &[(usize, ValueId)],
    skip_vals: &HashSet<ValueId>,
    inline_intrinsic_override: Option<
        &dyn Fn(Intrinsic, &[ValueId], &flisp_ir::Type, &HashMap<ValueId, flisp_ir::Type>) -> bool,
    >,
) -> ShadowMaps {
    let mut width = 0;
    let mut slots = vec![None; func.next_value as usize];
    for &(i, value) in roots {
        slots[value.0 as usize] = Some(i);
        width = width.max(i / 64 + 1);
    }
    let set = |bits: &mut [u64], value: ValueId| {
        if let Some(i) = slots[value.0 as usize] {
            bits[i / 64] |= 1 << (i % 64);
        }
    };
    let clear = |bits: &mut [u64], value: ValueId| {
        if let Some(i) = slots[value.0 as usize] {
            bits[i / 64] &= !(1 << (i % 64));
        }
    };
    let n = func.blocks.len();
    let mut kill = vec![0u64; n * width];
    let mut live_in = vec![0u64; n * width];
    let mut expanded = ExpandedUses::new(func, skip_vals);
    let preds = func.predecessors();
    for &id in order {
        let i = id.0 as usize;
        let block = func.block(id);
        let gen_row = &mut live_in[i * width..(i + 1) * width];
        let kill_row = &mut kill[i * width..(i + 1) * width];
        for &used in expanded.term(&block.term) {
            set(gen_row, used);
        }
        for inst in block.insts.iter().rev() {
            if skip_vals.contains(&inst.result) {
                continue;
            }
            set(kill_row, inst.result);
            clear(gen_row, inst.result);
            for &used in expanded.inst(&inst.op) {
                set(gen_row, used);
            }
        }
        for &(param, _) in &block.params {
            set(kill_row, param);
            clear(gen_row, param);
        }
    }

    let mut pending = order.to_vec();
    let mut queued = vec![false; n];
    let mut reachable = vec![false; n];
    for &id in order {
        reachable[id.0 as usize] = true;
        queued[id.0 as usize] = true;
    }
    while let Some(id) = pending.pop() {
        let i = id.0 as usize;
        queued[i] = false;
        let mut changed = false;
        let successors = func.block(id).term.successors();
        for word in 0..width {
            let out = successors.clone().fold(0, |v, s| v | live_in[s.0 as usize * width + word]);
            let row = i * width + word;
            let next = live_in[row] | (out & !kill[row]);
            changed |= next != live_in[row];
            live_in[row] = next;
        }
        if changed {
            for &p in &preds[i] {
                let index = p.0 as usize;
                if reachable[index] && !queued[index] {
                    queued[index] = true;
                    pending.push(p);
                }
            }
        }
    }

    let mut sites = HashMap::new();
    let mut unique = HashMap::<Vec<u64>, usize>::new();
    let mut live = vec![0; width];
    let mut save = |site, live: &[u64]| {
        let id = unique.get(live).copied().unwrap_or_else(|| {
            let id = unique.len();
            unique.insert(live.to_vec(), id);
            id
        });
        sites.insert(site, id);
    };
    let val_types = func.val_type_map();
    for &id in order {
        let block = func.block(id);
        live.fill(0);
        for succ in block.term.successors() {
            for (word, value) in live.iter_mut().enumerate() {
                *value |= live_in[succ.0 as usize * width + word];
            }
        }
        for &used in expanded.term(&block.term) {
            set(&mut live, used);
        }
        if matches!(block.term, Terminator::Raise(_) | Terminator::TailCallDirect { .. } | Terminator::TailCallIndirect { .. }) {
            save((id, block.insts.len()), &live);
        }
        for (i, inst) in block.insts.iter().enumerate().rev() {
            if skip_vals.contains(&inst.result) {
                continue;
            }
            clear(&mut live, inst.result);
            for &used in expanded.inst(&inst.op) {
                set(&mut live, used);
            }
            let non_inline_override = match &inst.op {
                InstOp::Intrinsic { op, args } => inline_intrinsic_override
                    .is_some_and(|pred| !pred(*op, args, &inst.ty, &val_types)),
                _ => false,
            };
            if inst_may_gc(&inst.op)
                || non_inline_override
                || inst_is_bigint_cmp(&inst.op, &val_types)
                || inst.effect.contains(Effect::Raise)
            {
                save((id, i), &live);
            }
        }
    }
    let mut masks = vec![Vec::new(); unique.len()];
    for (mask, id) in unique {
        masks[id] = mask;
    }
    ShadowMaps { sites, masks }
}

fn inst_is_bigint_cmp(op: &InstOp, val_types: &HashMap<ValueId, flisp_ir::Type>) -> bool {
    matches!(
        op,
        InstOp::Intrinsic {
            op: Intrinsic::Eq
                | Intrinsic::Ne
                | Intrinsic::Lt
                | Intrinsic::Le
                | Intrinsic::Gt
                | Intrinsic::Ge,
            args,
        } if args.first().and_then(|v| val_types.get(v)) == Some(&flisp_ir::Type::BigInt)
    )
}

struct ExpandedUses<'a> {
    folded: HashMap<ValueId, &'a InstOp>,
    values: Vec<ValueId>,
}

impl<'a> ExpandedUses<'a> {
    fn new(func: &'a SsaFunction, skip: &HashSet<ValueId>) -> Self {
        let mut folded = HashMap::with_capacity(skip.len());
        if !skip.is_empty() {
            for inst in func.blocks.iter().flat_map(|b| &b.insts) {
                if skip.contains(&inst.result) { folded.insert(inst.result, &inst.op); }
            }
        }
        Self { folded, values: Vec::new() }
    }

    fn inst(&mut self, op: &InstOp) -> &[ValueId] {
        self.values.clear();
        visit_inst_operands(op, |v| self.values.push(v));
        self.expand()
    }

    fn term(&mut self, term: &Terminator) -> &[ValueId] {
        self.values.clear();
        visit_term_operands(term, |v| self.values.push(v));
        self.expand()
    }

    fn expand(&mut self) -> &[ValueId] {
        if !self.folded.is_empty() {
            let mut i = 0;
            while i < self.values.len() {
                if let Some(op) = self.folded.get(&self.values[i]) {
                    self.values.swap_remove(i);
                    visit_inst_operands(op, |v| self.values.push(v));
                } else {
                    i += 1;
                }
            }
        }
        &self.values
    }
}

/// Greedy trace layout: prefer a not-yet-emitted successor inside the
/// innermost loop, using RPO to break ties. Keep the allocation order
/// independent of emission.
/// https://llvm.org/doxygen/MachineBlockPlacement_8cpp_source.html
pub(crate) fn loop_block_order(
    func: &SsaFunction, rpo: &[BlockId], loops: &[NaturalLoop],
) -> Option<Vec<BlockId>> {
    if loops.is_empty() { return None; }
    let mut layout = vec![(None, 0usize); func.blocks.len()];
    for (rank, &block) in rpo.iter().enumerate() {
        layout[block.0 as usize].0 = Some(rank);
    }
    for body in loops {
        for block in &body.body {
            layout[block.0 as usize].1 += 1;
        }
    }
    let mut order = Vec::with_capacity(rpo.len());
    for &root in rpo {
        let mut current = root;
        while layout[current.0 as usize].0.take().is_some() {
            order.push(current);
            let Some(next) = func.block(current).term.successors()
                .filter_map(|b| {
                    let (rank, depth) = layout[b.0 as usize];
                    rank.map(|rank| ((depth, std::cmp::Reverse(rank)), b))
                })
                .max_by_key(|(weight, _)| *weight)
                .map(|(_, block)| block) else { break };
            current = next;
        }
    }
    // Turn `guard, body..., latch, exit` into `body..., latch, guard, exit`
    // when the latch can fall through to the guard and the guard to the exit.
    // Entry still jumps to the guard, so a zero-trip loop skips the body.
    // https://llvm.org/docs/LoopTerminology.html#rotated-loops
    for (index, &block) in order.iter().enumerate() {
        layout[block.0 as usize].0 = Some(index);
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Placement { Keep, GuardedExit, Deferred, After(BlockId) }
    let mut plan = Vec::new();
    for region in loops {
        let &[latch] = region.latches.as_slice() else { continue };
        let header = region.header;
        if latch == header || !matches!(func.block(latch).term, Terminator::Jump { target, .. } if target == header) {
            continue;
        }
        let Terminator::Branch { then_bb, then_args, else_bb, else_args, .. } = &func.block(header).term else { continue };
        let (body, body_args, exit) = match (region.body.contains(then_bb), region.body.contains(else_bb)) {
            (true, false) => (*then_bb, then_args, *else_bb),
            (false, true) => (*else_bb, else_args, *then_bb),
            _ => continue,
        };
        let h = layout[header.0 as usize].0.unwrap();
        let l = layout[latch.0 as usize].0.unwrap();
        if h == 0 || h >= l || !body_args.is_empty()
            || order.get(h + 1) != Some(&body) || order.get(l + 1) != Some(&exit)
        {
            continue;
        }
        if plan.is_empty() {
            plan.resize(layout.len(), Placement::Keep);
        }
        let (h, l, e) = (header.0 as usize, latch.0 as usize, exit.0 as usize);
        if plan[h] != Placement::Keep || plan[l] != Placement::Keep || plan[e] == Placement::Deferred {
            continue;
        }
        plan[h] = Placement::Deferred;
        plan[l] = Placement::After(header);
        if plan[e] == Placement::Keep {
            plan[e] = Placement::GuardedExit;
        }
    }
    if plan.is_empty() {
        return Some(order);
    }
    let mut rotated = Vec::with_capacity(order.len());
    for block in order {
        match plan[block.0 as usize] {
            Placement::Deferred => {}
            Placement::After(header) => rotated.extend([block, header]),
            Placement::Keep | Placement::GuardedExit => rotated.push(block),
        }
    }
    Some(rotated)
}
