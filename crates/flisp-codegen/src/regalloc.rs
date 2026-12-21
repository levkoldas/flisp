use flisp_common::Effect;
use flisp_ir::{
    BlockId, DomTree, FuncId, InstOp, IntWidth, Intrinsic, NaturalLoop, SsaConst, SsaFunction,
    SsaInst, Terminator, Type, ValueId, find_natural_loops, type_is_gc_heap_ref,
    visit_inst_operands, visit_term_operands,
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
    gaps: Vec<(usize, usize)>,
    spans_call: bool,
    weight: u64,
}

impl LiveInterval {
    fn segments(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        let mut start = self.start;
        self.gaps.iter().copied().chain([(self.end, self.end)]).map(move |(end, next)| {
            let segment = (start, end);
            start = next;
            segment
        })
    }

    fn crosses(&self, sites: &[usize], inclusive: bool) -> bool {
        !sites.is_empty() && self.segments().any(|(start, end)| {
            let first = sites.partition_point(|&p| p <= start);
            sites.get(first).is_some_and(|&p| p < end || (inclusive && p == end))
        })
    }

    fn overlaps(&self, other: &Self) -> bool {
        if self.gaps.is_empty() && other.gaps.is_empty() {
            return self.start <= other.end && other.start <= self.end;
        }
        let mut right = other.segments().peekable();
        for (start, end) in self.segments() {
            while right.peek().is_some_and(|&(_, r)| r < start) {
                right.next();
            }
            if right.peek().is_some_and(|&(l, _)| l <= end) {
                return true;
            }
        }
        false
    }
}

struct Register {
    reg: u8,
    callee_saved: bool,
    active: Vec<usize>,
}

pub(crate) const MAX_GROUP: usize = 3;

pub(crate) struct BufferReservation {
    pub len: ValueId,
    pub seed: Option<ValueId>,
    pub log: u32,
    pub header: u64,
    pub counter: usize,
    pub fixed: Option<u32>,
}

impl BufferReservation {
    pub const MAX_PAYLOAD: u32 = 256;

    fn plan(inst: &SsaInst, constant: &dyn Fn(ValueId) -> Option<u64>) -> Option<Self> {
        let InstOp::Intrinsic { op, args } = &inst.op else { return None };
        let (len, seed) = match (op, args.as_slice()) {
            (Intrinsic::BufNewZeroed, &[n]) => (n, None),
            (Intrinsic::BufNew, &[n, value]) => (n, Some(value)),
            _ => return None,
        };
        let (Type::Buffer(elem) | Type::Array { elem, .. }) = &inst.ty else { return None };
        let layout = crate::runtime_abi::buffer_layout(elem);
        let desc = crate::runtime_abi::native_buffer_descriptor(layout);
        let log = layout.trailing_zeros();
        let fixed = match constant(len) {
            Some(n) if n > u64::from(Self::MAX_PAYLOAD >> log) => return None,
            Some(n) => Some(16 + ((n as u32) << log).next_multiple_of(8)),
            None => None,
        };
        Some(Self {
            len, seed: seed.filter(|&v| constant(v) != Some(0)), log, fixed,
            header: flisp_gc::object::make_header(desc, flisp_gc::SpaceKind::Nursery, 0),
            counter: flisp_gc::nursery::AllocationWindow::buffer_counter(desc),
        })
    }
}

fn constructor(inst: &SsaInst) -> Option<(Option<u32>, &[ValueId])> {
    const MAX_FIELDS: usize = 6;
    match &inst.op {
        InstOp::AllocRecord { fields, .. } if fields.len() <= MAX_FIELDS => Some((None, fields)),
        InstOp::AllocSum { tag, fields, .. } if fields.len() <= MAX_FIELDS => Some((Some(*tag), fields)),
        _ => None,
    }
}

pub(crate) struct Reservation<'a> {
    insts: &'a [SsaInst],
    pub largest: u32,
    pub total: u32,
    counts: [u32; 2],
    bytes: [u32; 2],
    samples: [(usize, u8); MAX_GROUP],
    distinct: usize,
}

impl<'a> Reservation<'a> {
    pub fn plan(func: &SsaFunction, insts: &'a [SsaInst]) -> Option<Self> {
        use flisp_gc::nursery::AllocationWindow;
        let mut group = Self {
            insts: &[], largest: 0, total: 0, counts: [0; 2], bytes: [0; 2],
            samples: [(0, 0); MAX_GROUP], distinct: 0,
        };
        let mut count = 0;
        for inst in insts.iter().take(MAX_GROUP) {
            let Some((tag, fields)) = constructor(inst) else { break };
            let kind = usize::from(tag.is_some());
            let size = (1 + kind + fields.len()) as u32 * 8;
            group.largest = group.largest.max(size);
            group.total += size;
            group.counts[kind] += 1;
            group.bytes[kind] += size;
            let key = crate::runtime_abi::allocation_key(func, inst);
            let offset = std::mem::offset_of!(AllocationWindow, countdown) + key as u8 as usize;
            if let Some((_, n)) = group.samples[..group.distinct].iter_mut().find(|(o, _)| *o == offset) {
                *n += 1;
            } else {
                group.samples[group.distinct] = (offset, 1);
                group.distinct += 1;
            }
            count += 1;
        }
        group.insts = &insts[..count];
        (count != 0).then_some(group)
    }

    pub fn samples(&self) -> &[(usize, u8)] {
        &self.samples[..self.distinct]
    }

    pub fn counters(&self) -> impl Iterator<Item = (usize, u32, u32)> {
        use flisp_gc::nursery::AllocationWindow;
        use std::mem::offset_of;
        [
            (offset_of!(AllocationWindow, records), self.counts[0], self.bytes[0]),
            (offset_of!(AllocationWindow, sums), self.counts[1], self.bytes[1]),
        ].into_iter().filter(|&(_, n, _)| n != 0)
    }

    pub fn objects(&self, types: &HashMap<ValueId, Type>)
        -> impl ExactSizeIterator<Item = (ValueId, u64, Option<u32>, &'a [ValueId])>
    {
        use flisp_gc::{BuiltInDescs, SpaceKind, inline_shape, object::make_header};
        self.insts.iter().map(move |inst| {
            let (tag, fields) = constructor(inst).unwrap();
            let desc = if tag.is_some() { BuiltInDescs::NATIVE_SUM } else { BuiltInDescs::NATIVE_RECORD };
            let mask = fields.iter().enumerate().fold(0, |mask, (bit, value)| {
                mask | (u64::from(type_is_gc_heap_ref(&types[value])) << bit)
            });
            let header = make_header(desc, SpaceKind::Nursery, 0) | inline_shape(fields.len(), mask).unwrap();
            (inst.result, header, tag, fields)
        })
    }
}

pub(crate) struct RegAllocResult {
    pub locations: HashMap<ValueId, Location>,
    pub slice_lengths: HashMap<ValueId, Location>,
    pub frame_bytes: u32,
    pub has_calls: bool,
    pub(crate) allocation_window: bool,
    pub(crate) buffers: HashMap<ValueId, BufferReservation>,
    pub(crate) cold_regs: Vec<(usize, u8)>,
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
            | ReduceOrdered
            | ReduceFast
    )
}

/// Returns true if emitting this SSA instruction emits a native `call` instruction
/// (clobbering caller-saved registers).
pub fn inst_clobbers_caller_saved(op: &InstOp, types: &HashMap<ValueId, Type>) -> bool {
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
        InstOp::CheckedStore { value, .. } if types[value] == Type::Unit => false,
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
        InstOp::Const(_) | InstOp::Copy(_) | InstOp::SliceLen(_) | InstOp::SliceDataPtr { .. }
        | InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. } | InstOp::UncheckedLoad { .. }
        | InstOp::UncheckedStore { .. } | InstOp::LoadField { .. } | InstOp::StoreField { .. }
        | InstOp::LoadTag(_) | InstOp::LoadVariantField { .. } | InstOp::LoadCapture { .. }
        | InstOp::PatchClosureCapture { .. } | InstOp::Expect { .. } | InstOp::ExitScratch
        | InstOp::Select { .. } | InstOp::LoadGlobal(_) | InstOp::StoreGlobal(_, _) => false,
    }
}

type InlineIntrinsic<'a> = dyn Fn(ValueId, Intrinsic, &[ValueId], &Type, &HashMap<ValueId, Type>) -> bool + 'a;

fn clobbers_registers(
    inst: &SsaInst, types: &HashMap<ValueId, Type>, inline: Option<&InlineIntrinsic<'_>>,
) -> bool {
    let InstOp::Intrinsic { op, args } = &inst.op else {
        return inst_clobbers_caller_saved(&inst.op, types);
    };
    if *op == Intrinsic::BufAsReadSlice && matches!(types.get(&args[0]), Some(Type::Slice(_))) {
        return false;
    }
    match inline {
        Some(pred) => !pred(inst.result, *op, args, &inst.ty, types) || inst_is_bigint_cmp(&inst.op, types),
        None => !intrinsic_is_inline_x86_64(*op) || inst_is_bigint_cmp(&inst.op, types),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShadowPoint {
    None,
    BeforeInputs,
    AfterStaging,
}

pub(crate) struct ShadowAnalysis {
    hosted: bool,
    no_safepoints: HashSet<FuncId>,
    in_range_shifts: HashSet<(FuncId, ValueId)>,
}

impl ShadowAnalysis {
    pub(crate) fn new<'a>(functions: impl Iterator<Item = &'a SsaFunction>, hosted: bool) -> Self {
        let mut analysis = Self {
            hosted, no_safepoints: HashSet::new(), in_range_shifts: HashSet::new(),
        };
        let mut callers = HashMap::<FuncId, Vec<FuncId>>::new();
        let portable = |_, op, args: &[ValueId], result: &Type, types: &HashMap<ValueId, Type>| {
            intrinsic_is_inline_x86_64(op)
                && crate::aarch64::supports_intrinsic(op, args.iter().map(|v| &types[v]), result)
        };
        for f in functions.filter(|f| f.has_body()) {
            let mut candidate = hosted && f.entry_conv == flisp_ir::EntryConvention::TypedNative
                && f.effects.is_safepoint_free();
            let mut types = None;
            let mut counts = None;
            for block in &f.blocks {
                for inst in &block.insts {
                    if let InstOp::Intrinsic { op: Intrinsic::Shl | Intrinsic::Shr, args } = &inst.op
                        && let Type::Int(width) = inst.ty
                        && let [_, rhs] = args.as_slice()
                    {
                        let counts = counts.get_or_insert_with(|| {
                            f.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| match i.op {
                                InstOp::Const(SsaConst::UInt(n, IntWidth::U32)) => Some((i.result, n)),
                                _ => None,
                            }).collect::<HashMap<_, _>>()
                        });
                        if counts.get(rhs).is_some_and(|&n| n < u64::from(width.bits())) {
                            analysis.in_range_shifts.insert((f.id, inst.result));
                        }
                    }
                    if !candidate { continue; }
                    if let InstOp::CallDirect { func, .. } = inst.op {
                        candidate = inst.effect.is_safepoint_free() && !inst.effect.contains(Effect::Raise);
                        if candidate {
                            callers.entry(func).or_default().push(f.id);
                        }
                        continue;
                    }
                    let helper = matches!(inst.op, InstOp::Intrinsic { .. })
                        && clobbers_registers(inst, types.get_or_insert_with(|| f.val_type_map()), Some(&portable));
                    candidate = analysis.point(f.id, inst, helper) == ShadowPoint::None;
                }
                if candidate {
                    match block.term {
                        Terminator::TailCallDirect { func, .. } => callers.entry(func).or_default().push(f.id),
                        Terminator::TailCallIndirect { .. } | Terminator::Raise(_) => candidate = false,
                        _ => {}
                    }
                }
            }
            if candidate {
                analysis.no_safepoints.insert(f.id);
            }
        }
        let mut pending: Vec<_> = callers.keys().copied()
            .filter(|id| !analysis.no_safepoints.contains(id)).collect();
        while let Some(id) = pending.pop() {
            if let Some(dependents) = callers.get(&id) {
                for caller in dependents {
                    if analysis.no_safepoints.remove(caller) {
                        pending.push(*caller);
                    }
                }
            }
        }
        analysis
    }

    pub(crate) fn may_trap(&self, func: FuncId, inst: &SsaInst) -> bool {
        match &inst.op {
            InstOp::CheckedLoad { .. } | InstOp::CheckedStore { .. } | InstOp::Expect { .. } => true,
            InstOp::UncheckedLoad { elem_ty, .. } => {
                type_is_gc_heap_ref(elem_ty) || matches!(elem_ty, Type::FrozenBuffer(_) | Type::BigInt)
            }
            InstOp::Intrinsic { op: Intrinsic::Shl | Intrinsic::Shr, .. } => {
                !self.in_range_shifts.contains(&(func, inst.result))
            }
            InstOp::Intrinsic { op: Intrinsic::IntDiv | Intrinsic::IntRem | Intrinsic::U32ToChar
                | Intrinsic::StrByteAt | Intrinsic::SliceSub, .. } => true,
            _ => false,
        }
    }

    fn point(&self, func: FuncId, inst: &SsaInst, calls: bool) -> ShadowPoint {
        if self.may_trap(func, inst) || !inst.effect.allows_native_entry()
            || (inst.effect.contains(Effect::Raise) && !self.in_range_shifts.contains(&(func, inst.result)))
        {
            return ShadowPoint::BeforeInputs;
        }
        match &inst.op {
            InstOp::AllocRecord { .. } | InstOp::AllocSum { .. } | InstOp::MakeClosure { .. }
            | InstOp::Intrinsic { op: Intrinsic::BufNew | Intrinsic::BufNewZeroed, .. }
                if self.hosted => ShadowPoint::AfterStaging,
            InstOp::CallDirect { func, .. } if inst.effect.is_safepoint_free()
                && self.no_safepoints.contains(func) => ShadowPoint::None,
            InstOp::Intrinsic { op: Intrinsic::StructuralEq | Intrinsic::StrCharCount | Intrinsic::StrEq | Intrinsic::StrLt
                | Intrinsic::StrStartsWith | Intrinsic::StrEndsWith | Intrinsic::StrIndexOf | Intrinsic::StrContains, .. }
                if self.hosted => ShadowPoint::None,
            InstOp::Intrinsic { .. } if !calls => ShadowPoint::None,
            InstOp::Intrinsic { .. } => ShadowPoint::BeforeInputs,
            op if inst_may_gc(op) => ShadowPoint::BeforeInputs,
            _ => ShadowPoint::None,
        }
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

#[allow(clippy::too_many_arguments)]
pub(crate) fn linear_scan_alloc_with_predicate(
    func: &SsaFunction,
    val_types: &HashMap<ValueId, Type>,
    caller_saved_regs: &[u8],
    callee_saved_regs: &[u8],
    skip_vals: &mut HashSet<ValueId>,
    inline_intrinsic_override: Option<&InlineIntrinsic<'_>>,
    managed: bool,
    tail_call_clobbers_caller_saved: bool,
    split_slices: bool,
    entry_regs: &[u8],
    return_reg: Option<u8>,
    allocation_constants: Option<&dyn Fn(ValueId) -> Option<u64>>,
    shadow: &ShadowAnalysis,
) -> RegAllocResult {
    let rpo = func.rpo();
    let dom = DomTree::compute(func);
    let loops = find_natural_loops(func, &dom);
    let mut block_depth = vec![0u32; func.blocks.len()];
    for lp in &loops {
        for &b in &lp.body {
            block_depth[b.0 as usize] += 1;
        }
    }

    let mut expanded = ExpandedUses::new(func, skip_vals);
    let mut value_count = func.next_value as usize;
    let mut abi_hints = HashMap::<ValueId, (u8, u64)>::new();
    let prefer = |hints: &mut HashMap<ValueId, (u8, u64)>, v, reg: Option<u8>, weight| {
        if let Some(reg) = reg {
            let hint = hints.entry(v).or_insert((reg, weight));
            if weight > hint.1 {
                *hint = (reg, weight);
            }
        }
    };
    let mut word = 0;
    for (v, ty) in &func.params {
        prefer(&mut abi_hints, *v, entry_regs.get(word).copied(), 1);
        word += 1;
        if split_slices && matches!(ty, flisp_ir::Type::Slice(_) | flisp_ir::Type::ReadSlice(_)) {
            let len = ValueId(value_count as u32);
            value_count += 1;
            expanded.lengths.insert(*v, len);
            prefer(&mut abi_hints, len, entry_regs.get(word).copied(), 1);
            word += 1;
        }
    }
    if !expanded.lengths.is_empty() {
        for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
            let source = match inst.op {
                InstOp::SliceLen(v) => expanded.lengths.get(&v).copied(),
                InstOp::SliceDataPtr { slice, .. } if expanded.lengths.contains_key(&slice) => Some(slice),
                _ => None,
            };
            if let Some(source) = source {
                expanded.aliases.insert(inst.result, source);
                skip_vals.insert(inst.result);
            }
        }
    }

    let width = value_count.div_ceil(64);
    let live_in = if let [entry] = rpo.as_slice() && func.block(*entry).term.successors().next().is_none() {
        Vec::new()
    } else {
        live_in_sets(func, &rpo, skip_vals, &mut expanded, width, |v| Some(v.0 as usize))
    };
    let mut live_out = vec![0u64; width];
    let mut hints = HashMap::<ValueId, Vec<(ValueId, u64)>>::new();
    let mut call_positions = Vec::new();
    let mut hot_calls = Vec::new();
    let mut cold_allocations = Vec::new();
    let mut buffers = HashMap::new();
    let mut tail_call_positions = Vec::new();
    let mut gc_safepoint_positions = Vec::new();
    let mut sorted = Vec::<LiveInterval>::with_capacity(val_types.len());
    let mut indices = vec![usize::MAX; value_count];
    let mut touch = |val: ValueId, block_start: usize, pos: usize, weight: u64, definition: bool| {
        let index = &mut indices[val.0 as usize];
        if *index == usize::MAX {
            *index = sorted.len();
            sorted.push(LiveInterval {
                val, start: if definition { pos } else { 0 }, end: pos,
                gaps: Vec::new(), spans_call: false, weight,
            });
        } else {
            let iv = &mut sorted[*index];
            if iv.end + 1 < block_start {
                iv.gaps.push((iv.end, block_start));
            }
            iv.end = pos;
            iv.weight = iv.weight.saturating_add(weight);
        }
    };
    let mut pos = 0;
    for &b in &rpo {
        let bb = func.block(b);
        let depth = block_depth[b.0 as usize];
        let frequency = 10u64.pow(depth.min(6));
        pos += 1;
        let start = pos;
        for &(v, _) in &bb.params {
            touch(v, start, pos, frequency, true);
        }
        let direct_hints = |args: &[ValueId], expanded: &ExpandedUses<'_>, abi_hints: &mut HashMap<ValueId, (u8, u64)>| {
            let mut word = 0;
            for &arg in args {
                if word >= entry_regs.len() { break; }
                prefer(abi_hints, expanded.canonical(arg), entry_regs.get(word).copied(), frequency);
                word += 1;
                if !managed && matches!(val_types.get(&arg), Some(flisp_ir::Type::Slice(_) | flisp_ir::Type::ReadSlice(_))) {
                    if let Some(&len) = expanded.lengths.get(&arg) {
                        prefer(abi_hints, len, entry_regs.get(word).copied(), frequency);
                    }
                    word += 1;
                }
            }
        };
        for inst in &bb.insts {
            if skip_vals.contains(&inst.result) { continue; }
            let use_pos = pos + 1;
            pos += 2;
            let calls = clobbers_registers(inst, val_types, inline_intrinsic_override);
            let point = if managed { expanded.shadow_point(shadow, func.id, inst, calls) } else { ShadowPoint::None };
            let cold = match (allocation_constants, point) {
                (Some(constant), ShadowPoint::AfterStaging) => {
                    if let Some(plan) = BufferReservation::plan(inst, constant) {
                        buffers.insert(inst.result, plan);
                        true
                    } else {
                        constructor(inst).is_some()
                    }
                }
                _ => false,
            };
            if calls {
                call_positions.push(use_pos);
                if allocation_constants.is_some() && !cold {
                    hot_calls.push(use_pos);
                }
            }
            match point {
                ShadowPoint::None => {}
                ShadowPoint::BeforeInputs => gc_safepoint_positions.push(use_pos),
                ShadowPoint::AfterStaging if cold => cold_allocations.push(pos),
                ShadowPoint::AfterStaging => gc_safepoint_positions.push(pos),
            }
            match &inst.op {
                InstOp::CallDirect { args, .. } => {
                    direct_hints(args, &expanded, &mut abi_hints);
                    prefer(&mut abi_hints, inst.result, return_reg, frequency);
                }
                InstOp::CallIndirect { .. } => prefer(&mut abi_hints, inst.result, return_reg, frequency),
                InstOp::Copy(src) => {
                    hints.entry(inst.result).or_default().push((expanded.canonical(*src), frequency));
                }
                InstOp::Intrinsic { op, args } if return_reg.is_none() && matches!(op,
                    Intrinsic::IntAdd | Intrinsic::IntSub | Intrinsic::IntMul | Intrinsic::IntCast |
                    Intrinsic::BitAnd | Intrinsic::BitOr | Intrinsic::BitXor
                ) => {
                    for &src in args.iter().take(if *op == Intrinsic::IntSub { 1 } else { 2 }) {
                        if !expanded.folded.contains_key(&src) {
                            hints.entry(inst.result).or_default().push((expanded.canonical(src), frequency));
                        }
                    }
                }
                _ => {}
            }
            for &v in expanded.inst(&inst.op) {
                touch(v, start, use_pos, frequency, false);
            }
            touch(inst.result, start, pos, frequency, true);
        }
        pos += 1;
        if managed && matches!(bb.term, Terminator::Raise(_)) {
            gc_safepoint_positions.push(pos);
        }
        if tail_call_clobbers_caller_saved
            && matches!(bb.term, Terminator::TailCallDirect { .. } | Terminator::TailCallIndirect { .. })
        {
            tail_call_positions.push(pos);
        }
        let mut edge = |target: BlockId, args: &[ValueId]| {
            let freq = 10u64.pow(depth.min(block_depth[target.0 as usize]).min(6));
            for (&a, &(param, _)) in args.iter().zip(&func.block(target).params) {
                let arg = expanded.canonical(a);
                if arg != param {
                    hints.entry(arg).or_default().push((param, 2 * freq));
                    hints.entry(param).or_default().push((arg, 2 * freq));
                }
            }
        };
        match &bb.term {
            Terminator::Return(v) => prefer(&mut abi_hints, expanded.canonical(*v), return_reg, frequency),
            Terminator::TailCallDirect { args, .. } => direct_hints(args, &expanded, &mut abi_hints),
            Terminator::Jump { target, args } => edge(*target, args),
            Terminator::Branch { then_bb, then_args, else_bb, else_args, .. } => {
                edge(*then_bb, then_args);
                edge(*else_bb, else_args);
            }
            Terminator::Switch { cases, default, .. } => {
                for (_, tb, a) in cases { edge(*tb, a); }
                edge(default.0, &default.1);
            }
            _ => {}
        }
        for &v in expanded.term(&bb.term) {
            touch(v, start, pos, frequency, false);
        }
        live_out.fill(0);
        for succ in bb.term.successors() {
            let row = succ.0 as usize * width;
            for (bits, &live) in live_out.iter_mut().zip(&live_in[row..row + width]) {
                *bits |= live;
            }
        }
        for (word, &bits) in live_out.iter().enumerate() {
            let mut bits = bits;
            while bits != 0 {
                let index = word * 64 + bits.trailing_zeros() as usize;
                bits &= bits - 1;
                touch(ValueId(index as u32), start, pos, 0, false);
            }
        }
    }
    sorted.sort_unstable_by_key(|iv| (iv.start, iv.val.0));
    let mut gc_shadow_vals = Vec::new();
    let mut root_slots = FrameSlots::default();
    let mut gc_shadow_set = HashSet::new();
    let mut cold_roots = Vec::new();
    for (index, iv) in sorted.iter_mut().enumerate() {
        let mut calls = &call_positions;
        if managed && val_types.get(&iv.val).is_some_and(type_is_gc_heap_ref) {
            if iv.crosses(&gc_safepoint_positions, true) {
                gc_shadow_set.insert(iv.val);
                gc_shadow_vals.push((root_slots.assign(iv), iv.val));
                continue;
            }
            if iv.crosses(&cold_allocations, true) {
                cold_roots.push(index);
                calls = &hot_calls;
            }
        }
        iv.spans_call = iv.crosses(calls, false);
        let length: usize = iv.segments().map(|(start, end)| end - start + 1).sum();
        iv.weight = (iv.weight.saturating_mul(1 << 24) / (length as u64 + 50)).max(1);
    }

    let mut registers: Vec<_> = caller_saved_regs.iter().chain(callee_saved_regs).enumerate()
        .map(|(i, &reg)| Register { reg, callee_saved: i >= caller_saved_regs.len(), active: Vec::new() })
        .collect();
    let mut locations = HashMap::with_capacity(sorted.len());
    for (i, iv) in sorted.iter().enumerate() {
        if gc_shadow_set.contains(&iv.val) { continue; }
        let preserved = iv.spans_call || ((!gc_shadow_vals.is_empty() || !cold_roots.is_empty()) && iv.crosses(&tail_call_positions, true));
        let mut scores = [0u64; 32];
        if let Some(&(reg, weight)) = abi_hints.get(&iv.val) {
            scores[reg as usize] = weight;
        }
        if let Some(partners) = hints.get(&iv.val) {
            for &(partner, weight) in partners {
                if let Some(&Location::Reg(reg)) = locations.get(&partner) {
                    scores[reg as usize] += weight;
                }
            }
        }
        let mut best = None;
        for (index, state) in registers.iter_mut().enumerate() {
            if preserved && !state.callee_saved { continue; }
            let mut cost = 0u64;
            state.active.retain(|&j| {
                let resident = &sorted[j];
                if resident.end < iv.start { return false; }
                if resident.overlaps(iv) {
                    cost = cost.saturating_add(resident.weight);
                }
                true
            });
            if cost != 0 && cost >= iv.weight { continue; }
            let rank = (cost, std::cmp::Reverse(scores[state.reg as usize]), index);
            if best.is_none_or(|old| rank < old) { best = Some(rank); }
        }
        if let Some((cost, _, index)) = best {
            let state = &mut registers[index];
            if cost != 0 {
                state.active.retain(|&j| {
                    if !sorted[j].overlaps(iv) { return true; }
                    locations.remove(&sorted[j].val);
                    false
                });
            }
            state.active.push(i);
            locations.insert(iv.val, Location::Reg(state.reg));
        }
    }

    let mut cold_regs = Vec::new();
    cold_roots.retain(|&i| {
        let iv = &sorted[i];
        if locations.contains_key(&iv.val) {
            return true;
        }
        gc_shadow_set.insert(iv.val);
        gc_shadow_vals.push((root_slots.assign(iv), iv.val));
        false
    });
    let mut gc_shadow_count = root_slots.0.len();
    for i in cold_roots {
        let val = sorted[i].val;
        let Location::Reg(reg) = locations[&val] else { unreachable!() };
        let slot = cold_regs.iter().find(|&&(_, r)| r == reg).map(|&(s, _)| s).unwrap_or_else(|| {
            let slot = gc_shadow_count;
            cold_regs.push((slot, reg));
            gc_shadow_count += 1;
            slot
        });
        gc_shadow_vals.push((slot, val));
    }
    let allocation_window = !buffers.is_empty() || (!cold_allocations.is_empty()
        && (gc_shadow_count != 0 || !loops.is_empty() || cold_allocations.len() > 1));
    let mut spill_slots = FrameSlots::default();
    if locations.len() + gc_shadow_set.len() != sorted.len() {
        for iv in &sorted {
            if gc_shadow_set.contains(&iv.val) || locations.contains_key(&iv.val) { continue; }
            let slot = spill_slots.assign(iv);
            locations.insert(iv.val, Location::StackSlot(-8 * (slot as i32 + 1)));
        }
    }
    for (alias, source) in expanded.aliases {
        if let Some(&loc) = locations.get(&source) {
            locations.insert(alias, loc);
        }
    }
    let slice_lengths = expanded.lengths.into_iter()
        .filter_map(|(slice, len)| locations.remove(&len).map(|loc| (slice, loc)))
        .collect();

    RegAllocResult {
        locations,
        slice_lengths,
        frame_bytes: spill_slots.0.len() as u32 * 8,
        has_calls: !call_positions.is_empty(),
        gc_shadow_vals,
        gc_shadow_count,
        allocation_window,
        buffers,
        cold_regs,
        rpo,
        loops,
    }
}

fn live_in_sets(
    func: &SsaFunction,
    order: &[BlockId],
    skip_vals: &HashSet<ValueId>,
    expanded: &mut ExpandedUses<'_>,
    width: usize,
    index: impl Fn(ValueId) -> Option<usize>,
) -> Vec<u64> {
    let set = |bits: &mut [u64], value: ValueId| {
        if let Some(i) = index(value) {
            bits[i / 64] |= 1 << (i % 64);
        }
    };
    let clear = |bits: &mut [u64], value: ValueId| {
        if let Some(i) = index(value) {
            bits[i / 64] &= !(1 << (i % 64));
        }
    };
    let n = func.blocks.len();
    let mut kill = vec![0u64; n * width];
    let mut live_in = vec![0u64; n * width];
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
    live_in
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
    val_types: &HashMap<ValueId, Type>,
    order: &[BlockId],
    roots: &[(usize, ValueId)],
    skip_vals: &HashSet<ValueId>,
    inline_intrinsic_override: Option<&InlineIntrinsic<'_>>,
    shadow: &ShadowAnalysis,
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
    let mut expanded = ExpandedUses::new(func, skip_vals);
    let live_in = live_in_sets(func, order, skip_vals, &mut expanded, width, |v| slots[v.0 as usize]);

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
        if matches!(block.term, Terminator::Raise(_))
            || (!shadow.hosted && matches!(block.term, Terminator::TailCallDirect { .. } | Terminator::TailCallIndirect { .. }))
        {
            save((id, block.insts.len()), &live);
        }
        for (i, inst) in block.insts.iter().enumerate().rev() {
            if skip_vals.contains(&inst.result) {
                continue;
            }
            let calls = clobbers_registers(inst, val_types, inline_intrinsic_override);
            let point = expanded.shadow_point(shadow, func.id, inst, calls);
            clear(&mut live, inst.result);
            if point == ShadowPoint::AfterStaging {
                save((id, i), &live);
            }
            for &used in expanded.inst(&inst.op) {
                set(&mut live, used);
            }
            if point == ShadowPoint::BeforeInputs {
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
    lengths: HashMap<ValueId, ValueId>,
    aliases: HashMap<ValueId, ValueId>,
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
        Self { folded, lengths: HashMap::new(), aliases: HashMap::new(), values: Vec::new() }
    }

    fn shadow_point(&self, shadow: &ShadowAnalysis, func: FuncId, inst: &SsaInst, calls: bool) -> ShadowPoint {
        if !self.folded.is_empty() && let InstOp::Intrinsic { op, args } = &inst.op
            && (matches!(op, Intrinsic::ReduceOrdered | Intrinsic::ReduceFast) && self.folded.contains_key(&args[0])
                || args.iter().any(|v| matches!(self.folded.get(v), Some(InstOp::Intrinsic {
                    op: Intrinsic::StrSlice | Intrinsic::StrTrim | Intrinsic::SliceSub, ..
                }))))
        {
            return if !calls && matches!(op, Intrinsic::StrEq | Intrinsic::StructuralEq | Intrinsic::StrStartsWith
                | Intrinsic::StrEndsWith | Intrinsic::StrIndexOf | Intrinsic::StrContains
                | Intrinsic::StrByteLen | Intrinsic::StrByteAt)
            { ShadowPoint::AfterStaging } else { ShadowPoint::BeforeInputs };
        }
        shadow.point(func, inst, calls)
    }

    fn canonical(&self, v: ValueId) -> ValueId {
        self.aliases.get(&v).copied().unwrap_or(v)
    }

    fn inst(&mut self, op: &InstOp) -> &[ValueId] {
        self.values.clear();
        visit_inst_operands(op, |v| self.values.push(v));
        if !self.lengths.is_empty() {
            match op {
                InstOp::CheckedLoad { slice, .. } | InstOp::CheckedStore { slice, .. } => {
                    self.values.extend(self.lengths.get(slice));
                }
                InstOp::CallDirect { args, .. }
                | InstOp::Intrinsic { op: Intrinsic::ReduceOrdered | Intrinsic::ReduceFast, args } => {
                    self.values.extend(args.iter().filter_map(|a| self.lengths.get(a)));
                }
                _ => {}
            }
        }
        self.expand()
    }

    fn term(&mut self, term: &Terminator) -> &[ValueId] {
        self.values.clear();
        visit_term_operands(term, |v| self.values.push(v));
        if !self.lengths.is_empty() && let Terminator::TailCallDirect { args, .. } = term {
            self.values.extend(args.iter().filter_map(|a| self.lengths.get(a)));
        }
        self.expand()
    }

    fn expand(&mut self) -> &[ValueId] {
        if !self.folded.is_empty() || !self.aliases.is_empty() {
            let mut i = 0;
            while i < self.values.len() {
                if let Some(op) = self.folded.get(&self.values[i]) {
                    self.values.swap_remove(i);
                    visit_inst_operands(op, |v| self.values.push(v));
                } else {
                    self.values[i] = self.canonical(self.values[i]);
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

#[cfg(test)]
mod tests {
    use super::*;
    use flisp_common::{EffectRow, EffectSet, OriginId};
    use flisp_ir::{BasicBlock, BindingId, DescId, EntryConvention, TypeId};

    fn inst(id: u32, ty: Type, op: InstOp, effect: EffectSet) -> SsaInst {
        SsaInst { result: ValueId(id), ty, op, effect, origin: OriginId::DUMMY }
    }

    fn function(id: u32, params: Vec<Type>, insts: Vec<SsaInst>, term: Terminator) -> SsaFunction {
        SsaFunction {
            id: FuncId(id), binding_id: BindingId(id), name: format!("f{id}"),
            next_value: (params.len() + insts.len()) as u32,
            ret_ty: params[0].clone(), param_names: vec![],
            params: params.into_iter().enumerate().map(|(i, ty)| (ValueId(i as u32), ty)).collect(),
            effects: EffectSet::PURE, entry_conv: EntryConvention::TypedNative,
            blocks: vec![BasicBlock { id: BlockId(0), params: vec![], insts, term }],
            is_exported: false, is_closure_fn: false, optional_payload_params: vec![],
            vectorizable_loops: vec![], vector_idioms: vec![],
        }
    }

    fn allocate(f: &SsaFunction, analysis: &ShadowAnalysis, arm: bool) -> (RegAllocResult, ShadowMaps) {
        let a64 = |_, op, args: &[ValueId], result: &Type, types: &HashMap<ValueId, Type>| {
            crate::aarch64::supports_intrinsic(op, args.iter().map(|v| &types[v]), result)
        };
        let inline = arm.then_some(&a64 as &InlineIntrinsic<'_>);
        let mut skip = HashSet::new();
        let types = f.val_type_map();
        let ra = linear_scan_alloc_with_predicate(
            f, &types, &[0, 1], &[19], &mut skip, inline, true, arm, false, &[0, 1], None, Some(&|_| None), analysis,
        );
        let maps = shadow_maps_with_skip(f, &types, &ra.rpo, &ra.gc_shadow_vals, &skip, inline, analysis);
        (ra, maps)
    }

    #[test]
    fn hosted_arm_checked_windows_root_owners_not_offsets_on_the_error_path() {
        use crate::{Aarch64Codegen, runtime_abi::RuntimeHelper};
        let size = Type::Int(IntWidth::USize);
        let call = |id, ty, op: Intrinsic, ids: &[u32]| inst(id, ty, InstOp::Intrinsic {
            op, args: ids.iter().copied().map(ValueId).collect(),
        }, op.effect());
        let mut f = function(0, vec![Type::String, size.clone(), size.clone(), Type::String], vec![
            call(4, Type::String, Intrinsic::StrSlice, &[0, 1, 2]),
            call(5, Type::String, Intrinsic::StrTrim, &[4]),
            call(6, Type::String, Intrinsic::StrSlice, &[3, 1, 2]),
            call(7, Type::Bool, Intrinsic::StrEq, &[5, 6]),
        ], Terminator::Return(ValueId(7)));
        f.ret_ty = Type::Bool;
        f.effects = Intrinsic::StrSlice.effect();
        let mut cg = Aarch64Codegen::new_hosted_relocatable(Default::default(), false);
        let image = cg.compile_functions_managed([&f].into_iter(), &mut Default::default()).unwrap();
        let [map] = image.stack_maps.as_slice() else { panic!("expected one checked comparison") };
        let [left, right] = map.live_ref_slots.as_slice() else { panic!("expected both source roots") };
        assert_ne!(left, right);
        assert!(map.live_ref_regs.is_empty());
        assert_eq!(image.runtime_fixups.iter().filter(|(_, h)| *h == RuntimeHelper::Intrinsic).count(), 1);
    }

    #[test]
    fn hosted_arm_decimal_concat_roots_only_string_inputs() {
        use crate::{Aarch64Codegen, runtime_abi::RuntimeHelper};
        let text = |id, op, args: &[u32]| inst(id, Type::String, InstOp::Intrinsic {
            op, args: args.iter().copied().map(ValueId).collect(),
        }, EffectSet::ALLOC);
        let mut f = function(1, vec![Type::String, Type::Int(IntWidth::I64), Type::Int(IntWidth::U64), Type::String], vec![
            text(4, Intrinsic::StrFromI64, &[1]),
            text(5, Intrinsic::StrConcat, &[0, 4]),
            text(6, Intrinsic::StrFromU64, &[2]),
            text(7, Intrinsic::StrConcat, &[5, 6]),
            text(8, Intrinsic::StrConcat, &[7, 3]),
        ], Terminator::Return(ValueId(8)));
        f.effects = EffectSet::ALLOC;
        let compile = |mut cg: Aarch64Codegen| {
            cg.compile_functions_managed([&f].into_iter(), &mut Default::default()).unwrap()
        };
        let standalone = compile(Aarch64Codegen::new_relocatable_runtime());
        let hosted = compile(Aarch64Codegen::new_hosted_relocatable(Default::default(), false));
        let calls = |image: &crate::CompiledAarch64| image.runtime_fixups.iter()
            .filter(|(_, helper)| *helper == RuntimeHelper::Intrinsic).count();
        assert_eq!(calls(&standalone), 5);
        assert_eq!(calls(&hosted), 1);
        let [map] = hosted.stack_maps.as_slice() else { panic!("expected one concat safepoint") };
        let [left, right] = map.live_ref_slots.as_slice() else { panic!("expected two live string inputs") };
        assert_ne!(left, right);
        assert!(map.live_ref_regs.is_empty());
    }

    #[test]
    fn colliding_constructors_check_the_combined_clock_before_reservation() {
        use crate::runtime_abi::allocation_key;
        let ty = Type::Named { def: TypeId(0), args: vec![] };
        let mut f = function(0, vec![ty.clone()], vec![], Terminator::Return(ValueId(0)));
        let mut seen = [None; 256];
        let (first, second) = (1..=257).find_map(|id| {
            let value = inst(id, ty.clone(), InstOp::AllocRecord {
                type_id: TypeId(0), desc_id: DescId(0), fields: vec![ValueId(0)],
            }, EffectSet::ALLOC);
            let bucket = allocation_key(&f, &value) as u8 as usize;
            seen[bucket].replace(id).map(|prior| (prior, id))
        }).unwrap();
        f.next_value = second + 1;
        f.effects = EffectSet::ALLOC;
        for id in [first, second] {
            f.blocks[0].insts.push(inst(id, ty.clone(), InstOp::AllocRecord {
                type_id: TypeId(0), desc_id: DescId(0), fields: vec![ValueId(0)],
            }, EffectSet::ALLOC));
        }
        let group = Reservation::plan(&f, &f.blocks[0].insts).unwrap();
        let [(offset, 2)] = group.samples() else { panic!("shared countdown must cover both reservations") };
        let mut arm = crate::Aarch64Codegen::new_hosted_relocatable(Default::default(), false);
        let out = arm.compile_functions_managed([&f].into_iter(), &mut Default::default()).unwrap();
        let body = &out.code[out.func_offsets[&f.name]..];
        let code: Vec<_> = body.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let load = code.iter().position(|w| *w == 0x3940_012b | ((*offset as u32) << 10)).unwrap();
        assert_eq!(code[load + 1], 0x7100_096b);
        assert_eq!(code[load + 2] & 0xff00_001f, 0x5400_0009);
        assert_eq!(code[load + 3], 0x3900_012b | ((*offset as u32) << 10));
        let fallback = load + 2 + ((code[load + 2] >> 5) & 0x7ffff) as usize;
        assert!(fallback > load + 3);
        assert_eq!(code[fallback - 1] & 0xfc00_0000, 0x1400_0000);
    }

    #[test]
    fn direct_call_proof_follows_tail_cycles_and_rejects_missing_or_collecting_bodies() {
        let params = vec![Type::String, Type::Bool];
        let args = || vec![ValueId(0), ValueId(1)];
        let tail = |id| Terminator::TailCallDirect { func: FuncId(id), args: args(), origin: OriginId::DUMMY };
        let caller = function(4, params.clone(), vec![inst(2, Type::String,
            InstOp::CallDirect { func: FuncId(9), args: args() }, EffectSet::PURE,
        )], Terminator::Return(ValueId(0)));
        let wrapper = function(9, params.clone(), vec![], tail(15));
        let mut leaf = function(15, params, vec![], Terminator::Branch {
            cond: ValueId(1), then_bb: BlockId(1), then_args: vec![], else_bb: BlockId(2), else_args: vec![],
        });
        leaf.blocks.push(BasicBlock { id: BlockId(1), params: vec![], insts: vec![], term: tail(9) });
        leaf.blocks.push(BasicBlock {
            id: BlockId(2), params: vec![], insts: vec![], term: Terminator::Return(ValueId(0)),
        });
        let safe = ShadowAnalysis::new([&caller, &wrapper, &leaf].into_iter(), true);
        let missing = ShadowAnalysis::new([&caller, &wrapper].into_iter(), true);
        leaf.blocks[2].insts.push(inst(2, Type::Unit,
            InstOp::Intrinsic { op: Intrinsic::GcCollect, args: vec![] }, EffectSet::ALLOC,
        ));
        leaf.next_value += 1;
        let collecting = ShadowAnalysis::new([&caller, &wrapper, &leaf].into_iter(), true);
        for arm in [false, true] {
            let (ra, maps) = allocate(&caller, &safe, arm);
            assert_eq!(ra.gc_shadow_count, 0);
            assert_eq!(ra.locations[&ValueId(0)], Location::Reg(19));
            assert!(maps.sites.is_empty());
            for unsafe_call in [&missing, &collecting] {
                let (ra, maps) = allocate(&caller, unsafe_call, arm);
                assert_eq!(ra.gc_shadow_vals, [(0, ValueId(0))]);
                assert_eq!(maps.masks[maps.sites[&(BlockId(0), 0)]], [1]);
            }
        }
    }

    #[test]
    fn staged_fields_die_at_construction_but_remain_live_across_capture() {
        let receiver = Type::Fn {
            params: vec![Type::Continuation(Box::new(Type::Unit))], arity: Default::default(),
            rest: None, ret: Box::new(Type::Unit), effects: EffectRow::pure(),
        };
        let mut params = vec![Type::String; 65];
        params.push(receiver);
        let fields: Vec<_> = (0..65).map(ValueId).collect();
        let aggregate = Type::Named { def: TypeId(0), args: vec![] };
        for op in [
            InstOp::AllocRecord { type_id: TypeId(0), desc_id: DescId(0), fields: fields.clone() },
            InstOp::AllocSum { type_id: TypeId(0), desc_id: DescId(0), tag: 3, fields },
        ] {
            let mut f = function(0, params.clone(), vec![
                inst(66, Type::Unit, InstOp::CallCC { receiver_closure: ValueId(65) }, EffectSet::CAPTURE),
                inst(67, aggregate.clone(), op, EffectSet::ALLOC),
            ], Terminator::Return(ValueId(64)));
            let hosted = ShadowAnalysis::new([&f].into_iter(), true);
            let standalone = ShadowAnalysis::new([&f].into_iter(), false);
            for arm in [false, true] {
                let (_, maps) = allocate(&f, &hosted, arm);
                assert_eq!(maps.masks[maps.sites[&(BlockId(0), 0)]], [u64::MAX, 3]);
                assert_eq!(maps.masks[maps.sites[&(BlockId(0), 1)]], [0, 1]);
                let (_, maps) = allocate(&f, &standalone, arm);
                assert_eq!(maps.masks[maps.sites[&(BlockId(0), 1)]], [u64::MAX, 1]);
            }
            f.blocks[0].insts.remove(0);
            for arm in [false, true] {
                let (ra, maps) = allocate(&f, &hosted, arm);
                assert_eq!(ra.gc_shadow_vals, [(0, ValueId(64))]);
                assert_eq!(maps.masks[maps.sites[&(BlockId(0), 0)]], [1]);
            }
        }
    }

    #[test]
    fn unchecked_reference_load_keeps_the_nonreturning_null_trap_rooted() {
        let size = Type::Int(IntWidth::USize);
        let buffer = Type::Buffer(Box::new(Type::String));
        let f = function(0, vec![Type::String, buffer, size.clone()], vec![
            inst(3, size, InstOp::SliceDataPtr { slice: ValueId(1), elem_stride: 8 }, EffectSet::PURE),
            inst(4, Type::String, InstOp::UncheckedLoad {
                base_ptr: ValueId(3), index: ValueId(2), elem_stride: 8, elem_ty: Type::String,
            }, EffectSet::READ),
        ], Terminator::Return(ValueId(0)));
        let analysis = ShadowAnalysis::new([&f].into_iter(), true);
        for arm in [false, true] {
            let (ra, maps) = allocate(&f, &analysis, arm);
            assert_eq!(ra.gc_shadow_vals, [(0, ValueId(0))]);
            assert_eq!(maps.masks[maps.sites[&(BlockId(0), 1)]], [1]);
        }
    }

    #[test]
    fn readonly_conversion_only_elides_the_frame_for_an_existing_slice() {
        let elem = Box::new(Type::String);
        for (input, allocates) in [(Type::Slice(elem.clone()), false), (Type::Buffer(elem.clone()), true)] {
            let f = function(0, vec![Type::String, input], vec![inst(2, Type::ReadSlice(elem.clone()),
                InstOp::Intrinsic { op: Intrinsic::BufAsReadSlice, args: vec![ValueId(1)] }, EffectSet::ALLOC,
            )], Terminator::Return(ValueId(0)));
            let analysis = ShadowAnalysis::new([&f].into_iter(), true);
            for arm in [false, true] {
                let (ra, maps) = allocate(&f, &analysis, arm);
                assert_eq!(ra.gc_shadow_count, if allocates { 2 } else { 0 });
                assert_eq!(maps.sites.contains_key(&(BlockId(0), 0)), allocates);
            }
        }
    }

    #[test]
    fn shift_masks_require_a_proven_in_range_count() {
        let byte = Type::Int(IntWidth::U8);
        for count in [7, 8, u32::MAX] {
            let f = function(0, vec![Type::String, byte.clone()], vec![
                inst(2, Type::Int(IntWidth::U32), InstOp::Const(SsaConst::UInt(count.into(), IntWidth::U32)), EffectSet::PURE),
                inst(3, byte.clone(), InstOp::Intrinsic { op: Intrinsic::Shr, args: vec![ValueId(1), ValueId(2)] }, EffectSet::PURE),
            ], Terminator::Return(ValueId(0)));
            let analysis = ShadowAnalysis::new([&f].into_iter(), true);
            for arm in [false, true] {
                let (ra, maps) = allocate(&f, &analysis, arm);
                assert_eq!(ra.gc_shadow_count, usize::from(count >= 8));
                assert_eq!(maps.sites.contains_key(&(BlockId(0), 1)), count >= 8);
            }
        }
    }
}
