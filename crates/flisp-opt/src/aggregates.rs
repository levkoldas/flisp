use super::*;
use crate::inline::inline_at_site;
use flisp_ir::{BasicBlock, FuncId};

fn transfers(func: &SsaFunction, mut transfer: impl FnMut(ValueId, ValueId)) {
    for block in &func.blocks {
        for inst in &block.insts {
            match inst.op {
                InstOp::Copy(src) => transfer(src, inst.result),
                InstOp::Select { then_val, else_val, .. } => {
                    transfer(then_val, inst.result);
                    transfer(else_val, inst.result);
                }
                _ => {}
            }
        }
        visit_edges(&block.term, |target, args| {
            for (&arg, &(param, _)) in args.iter().zip(&func.block(target).params) {
                transfer(arg, param);
            }
        });
    }
}

pub(super) fn nullable_values(func: &SsaFunction) -> Vec<bool> {
    let mut pending = Vec::new();
    for &slot in &func.optional_payload_params {
        let (v, ty) = &func.params[slot as usize];
        if !ty.is_scalar() {
            pending.push(*v);
        }
    }
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if matches!(inst.op, InstOp::Const(SsaConst::NullRef)) {
            pending.push(inst.result);
        }
    }
    if pending.is_empty() {
        return Vec::new();
    }
    let mut nullable = vec![false; func.next_value as usize];
    let mut heads = vec![None; nullable.len()];
    let mut edges = Vec::new();
    transfers(func, |src, dst| {
        let prev = heads[src.0 as usize].replace(edges.len());
        edges.push((dst, prev));
    });
    while let Some(v) = pending.pop() {
        if std::mem::replace(&mut nullable[v.0 as usize], true) {
            continue;
        }
        let mut edge = heads[v.0 as usize];
        while let Some(i) = edge {
            let (dst, next) = edges[i];
            pending.push(dst);
            edge = next;
        }
    }
    nullable
}

pub(super) fn reads_nullable(op: &InstOp, nullable: &[bool]) -> bool {
    if nullable.is_empty() {
        return false;
    }
    let may_be_null = |v: &ValueId| nullable[v.0 as usize];
    match op {
        InstOp::SliceLen(v) | InstOp::SliceDataPtr { slice: v, .. }
        | InstOp::LoadField { obj: v, .. } | InstOp::LoadTag(v)
        | InstOp::LoadVariantField { obj: v, .. } => may_be_null(v),
        InstOp::Intrinsic { args, .. } => args.iter().any(may_be_null),
        _ => false,
    }
}

struct Aliases(Vec<ValueId>);

impl Aliases {
    fn new(func: &SsaFunction) -> Self {
        let mut parent: Vec<_> = (0..func.next_value).map(ValueId).collect();
        let root = |mut v: ValueId, parent: &mut [ValueId]| {
            while parent[v.0 as usize] != v {
                let next = parent[v.0 as usize];
                parent[v.0 as usize] = parent[next.0 as usize];
                v = next;
            }
            v
        };
        transfers(func, |src, dst| {
            let a = root(src, &mut parent);
            let b = root(dst, &mut parent);
            parent[a.max(b).0 as usize] = a.min(b);
        });
        for i in 0..parent.len() {
            parent[i] = parent[parent[i].0 as usize];
        }
        Self(parent)
    }

    fn class(&self, v: ValueId) -> ValueId {
        self.0[v.0 as usize]
    }
}

#[derive(PartialEq, Eq)]
enum Lane {
    Tag,
    Site,
    Field(usize, Type),
}

impl Lane {
    fn ty(&self) -> Type {
        match self {
            Self::Tag | Self::Site => Type::Int(IntWidth::U32),
            Self::Field(_, ty) => ty.clone(),
        }
    }
}

#[derive(Default)]
struct Group {
    blocked: bool,
    escape: Option<(BlockId, ValueId)>,
    lanes: Vec<Lane>,
    first_field: HashMap<usize, usize>,
    sites: Vec<(BlockId, usize)>,
    materializations: Vec<SsaInst>,
}

impl Group {
    fn lane(&mut self, lane: Lane) -> usize {
        let i = self.lanes.len();
        if let Lane::Field(index, _) = &lane {
            let first = *self.first_field.entry(*index).or_insert(i);
            if first < i {
                if self.lanes[first] == lane {
                    return first;
                }
                if let Some(other) = self.lanes[first + 1..].iter().position(|l| *l == lane) {
                    return first + 1 + other;
                }
            }
        } else if let Some(existing) = self.lanes.iter().position(|l| *l == lane) {
            return existing;
        }
        self.lanes.push(lane);
        i
    }

    fn observe(&mut self, block: BlockId, v: ValueId) {
        self.blocked |= self.escape.is_some_and(|use_site| use_site != (block, v));
        self.escape = Some((block, v));
    }
}

fn cyclic_blocks(func: &SsaFunction) -> Vec<bool> {
    let edges: Vec<Vec<_>> = func.blocks.iter().map(|b| {
        b.term.successors().map(|id| id.0 as usize).collect()
    }).collect();
    let mut cyclic = vec![false; edges.len()];
    flisp_common::graph::for_each_component(&edges, |scc| {
        if scc.len() > 1 || edges[scc[0]].contains(&scc[0]) {
            for &block in scc {
                cyclic[block] = true;
            }
        }
    });
    cyclic
}

fn inactive(ty: &Type) -> SsaConst {
    match ty {
        Type::Unit => SsaConst::Unit,
        Type::Bool => SsaConst::Bool(false),
        Type::Char => SsaConst::Char('\0'),
        Type::Int(_) => zero_const_for(ty),
        Type::Float(w) => SsaConst::Float(0.0, *w),
        _ => SsaConst::NullRef,
    }
}

struct Constructor {
    inputs: Vec<Option<ValueId>>,
    field_slots: Vec<usize>,
    site: usize,
}

fn crosses_effect(func: &SsaFunction, group: &Group, escape: BlockId) -> bool {
    let fence = |i: &SsaInst| !i.effect.is_pure() || matches!(i.op,
        InstOp::CallDirect { .. } | InstOp::CallIndirect { .. } | InstOp::TryCatch { .. }
        | InstOp::WithDelimiter { .. } | InstOp::CallCC { .. } | InstOp::PushExtent { .. }
        | InstOp::PopExtent | InstOp::Operate { .. } | InstOp::EnterScratch { .. } | InstOp::ExitScratch);
    let mut pending = Vec::new();
    for &(b, pos) in &group.sites {
        let source = func.block(b);
        if source.insts[pos + 1..].iter().any(fence) {
            return true;
        }
        pending.extend(source.term.successors().map(|next| (next, false)));
    }
    let mut visited = HashSet::new();
    while let Some((b, crossed)) = pending.pop() {
        if b == escape {
            if crossed {
                return true;
            }
        } else if visited.insert((b, crossed)) {
            let block = func.block(b);
            let crossed = crossed || block.insts.iter().any(fence);
            pending.extend(block.term.successors().map(|next| (next, crossed)));
        }
    }
    false
}

fn ambiguous_field(actual: &Type, expected: &Type) -> bool {
    match (actual, expected) {
        (Type::Named { def: a, .. }, Type::Named { def: b, .. }) => a == b,
        (Type::Int(_), Type::Int(_)) | (Type::Float(_), Type::Float(_)) => false,
        (Type::Slice(_), Type::ReadSlice(_)) | (Type::ReadSlice(_), Type::Slice(_)) => true,
        _ => std::mem::discriminant(actual) == std::mem::discriminant(expected),
    }
}

fn plan_group(
    group: &mut Group,
    func: &SsaFunction,
    types: &[Option<&Type>],
    cyclic: &mut Option<Vec<bool>>,
    can_sink: bool,
    constructors: &mut HashMap<ValueId, Constructor>,
) {
    let ty = |v: ValueId| types[v.0 as usize].unwrap();
    let (first, pos) = group.sites[0];
    let record = matches!(func.block(first).insts[pos].op, InstOp::AllocRecord { .. });
    if record && group.escape.is_some() {
        group.blocked = true;
        return;
    }
    let mut distinct_tags = true;
    if !record && group.sites.len() > 1 {
        let mut layouts = HashMap::new();
        for &(b, pos) in &group.sites {
            let InstOp::AllocSum { tag, fields, .. } = &func.block(b).insts[pos].op else { unreachable!() };
            if let Some(previous) = layouts.insert(*tag, fields) {
                distinct_tags = false;
                if previous.len() != fields.len()
                    || previous.iter().zip(fields).any(|(&a, &b)| ty(a) != ty(b))
                {
                    group.blocked = true;
                    return;
                }
            }
        }
    }
    if let Some((block, v)) = group.escape {
        let (source, position) = group.sites[0];
        let direct = group.sites.len() == 1 && func.block(source).insts[position].result == v;
        let conditional = direct && func.block(source).term.successors().any(|b| b == block)
            && func.block(source).term.successors().any(|b| b != block);
        if !can_sink || (group.lanes.is_empty() && !conditional)
            || func.block(block).insts.iter().any(|i| i.result == v)
            || crosses_effect(func, group, block)
            || (cyclic.get_or_insert_with(|| cyclic_blocks(func))[block.0 as usize]
                && (!direct || func.blocks.iter().any(|b| {
                    b.id != source && b.term.successors().any(|target| target == block)
                })))
        {
            group.blocked = true;
            return;
        }
        if group.sites.len() > 1 && (!distinct_tags || !group.lanes.contains(&Lane::Tag)) {
            group.lanes.push(Lane::Site);
        }
        for site in 0..group.sites.len() {
            let (b, pos) = group.sites[site];
            let InstOp::AllocSum { fields, .. } = &func.block(b).insts[pos].op else { unreachable!() };
            for (i, &field) in fields.iter().enumerate() {
                group.lane(Lane::Field(i, ty(field).clone()));
            }
        }
    }
    for (site, &(b, pos)) in group.sites.iter().enumerate() {
        let inst = &func.block(b).insts[pos];
        let (InstOp::AllocSum { fields, .. } | InstOp::AllocRecord { fields, .. }) = &inst.op else { unreachable!() };
        let mut inputs = vec![None; group.lanes.len()];
        let mut field_slots = if group.escape.is_some() { vec![0; fields.len()] } else { Vec::new() };
        for (slot, lane) in group.lanes.iter().enumerate() {
            let Lane::Field(i, expected) = lane else { continue };
            let Some(&field) = fields.get(*i) else {
                if record {
                    group.blocked = true;
                    return;
                }
                continue;
            };
            let actual = ty(field);
            if actual == expected {
                inputs[slot] = Some(field);
                if group.escape.is_some() {
                    field_slots[*i] = slot;
                }
            } else if record || ambiguous_field(actual, expected) {
                group.blocked = true;
                return;
            }
        }
        constructors.insert(inst.result, Constructor { inputs, field_slots, site });
    }
}

fn expand_args(args: &mut Vec<ValueId>, parts: &HashMap<ValueId, Vec<ValueId>>) {
    if !args.iter().any(|v| parts.contains_key(v)) {
        return;
    }
    let old = std::mem::take(args);
    args.reserve(old.len());
    for v in old {
        if let Some(lanes) = parts.get(&v) {
            args.extend_from_slice(lanes);
        } else {
            args.push(v);
        }
    }
}

fn materialize(func: &mut SsaFunction, group: Group, parts: &HashMap<ValueId, Vec<ValueId>>) {
    let (block, value) = group.escape.unwrap();
    let mut allocs = group.materializations;
    if allocs.len() == 1 {
        let mut inst = allocs.pop().unwrap();
        inst.result = value;
        func.block_mut(block).insts.insert(0, inst);
        return;
    }
    let site = group.lanes.iter().position(|l| *l == Lane::Site);
    let selector = site.unwrap_or_else(|| group.lanes.iter().position(|l| *l == Lane::Tag).unwrap());
    let scrutinee = parts[&value][selector];
    let merge = BlockId(func.blocks.len() as u32);
    let entry = func.block_mut(block);
    let continuation = BasicBlock {
        id: merge,
        params: vec![(value, allocs[0].ty.clone())],
        insts: std::mem::take(&mut entry.insts),
        term: std::mem::replace(&mut entry.term, Terminator::Unreachable),
    };
    func.blocks.push(continuation);
    let mut cases = Vec::with_capacity(allocs.len());
    for (ordinal, mut inst) in allocs.into_iter().enumerate() {
        let InstOp::AllocSum { tag, .. } = inst.op else { unreachable!() };
        let key = if site.is_some() { ordinal as u32 } else { tag };
        let id = BlockId(func.blocks.len() as u32);
        let result = func.fresh_value();
        inst.result = result;
        func.blocks.push(BasicBlock {
            id,
            params: Vec::new(),
            insts: vec![inst],
            term: Terminator::Jump { target: merge, args: vec![result] },
        });
        cases.push((key, id, Vec::new()));
    }
    let (_, last, args) = cases.pop().unwrap();
    func.block_mut(block).term = Terminator::Switch { scrutinee, cases, default: (last, args) };
}

pub(super) fn scalarize(func: &mut SsaFunction, report: &mut OptReport) {
    let mut record = false;
    let mut projection = false;
    if !func.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        match i.op {
            InstOp::AllocSum { .. } => return true,
            InstOp::AllocRecord { .. } => record = true,
            InstOp::LoadField { .. } => projection = true,
            _ => {}
        }
        record && projection
    }) {
        return;
    }
    let aliases = Aliases::new(func);
    let mut groups = Vec::<Group>::new();
    let mut indices = vec![None; func.next_value as usize];
    let mut types = vec![None; func.next_value as usize];
    let mut can_sink = func.entry_conv == EntryConvention::TypedNative && func.effects.allows_native_entry();
    for (v, ty) in &func.params {
        types[v.0 as usize] = Some(ty);
    }
    for block in &func.blocks {
        for (v, ty) in &block.params {
            types[v.0 as usize] = Some(ty);
        }
        for (pos, inst) in block.insts.iter().enumerate() {
            types[inst.result.0 as usize] = Some(&inst.ty);
            if let InstOp::AllocSum { type_id, desc_id, .. } | InstOp::AllocRecord { type_id, desc_id, .. } = inst.op {
                let idx = *indices[aliases.class(inst.result).0 as usize].get_or_insert_with(|| {
                    groups.push(Group::default());
                    groups.len() - 1
                });
                let group = &mut groups[idx];
                group.blocked |= !matches!(inst.ty, Type::Named { def, .. } if def == type_id);
                if let Some(&(b, p)) = group.sites.first() {
                    let first = &func.block(b).insts[p];
                    group.blocked |= first.ty != inst.ty
                        || std::mem::discriminant(&first.op) != std::mem::discriminant(&inst.op)
                        || !matches!(first.op, InstOp::AllocSum { desc_id: id, .. }
                            | InstOp::AllocRecord { desc_id: id, .. } if id == desc_id);
                }
                group.sites.push((block.id, pos));
            }
            can_sink &= !matches!(inst.op, InstOp::SliceDataPtr { .. });
        }
    }
    let index = |v| indices[aliases.class(v).0 as usize];
    for &(v, _) in &func.params {
        if let Some(k) = index(v) {
            groups[k].blocked = true;
        }
    }
    let mut projections = HashMap::new();
    let mut direct = HashMap::new();
    for (i, ty) in types.iter().enumerate() {
        if let Some(k) = index(ValueId(i as u32)) {
            let (b, pos) = groups[k].sites[0];
            groups[k].blocked |= *ty != Some(&func.block(b).insts[pos].ty);
        }
    }
    for block in &func.blocks {
        for inst in &block.insts {
            if let Some(k) = index(inst.result) {
                groups[k].blocked |= match inst.op {
                    InstOp::AllocSum { .. } | InstOp::AllocRecord { .. } => inst.effect != EffectSet::ALLOC,
                    InstOp::Copy(_) | InstOp::Select { .. } => !inst.effect.is_pure(),
                    _ => true,
                };
            }
            match &inst.op {
                InstOp::Copy(_) | InstOp::Select { .. } => {}
                InstOp::LoadField { obj, offset, ty } if inst.effect == EffectSet::READ && ty == &inst.ty => {
                    if let Some(k) = index(*obj) {
                        let group = &mut groups[k];
                        let (b, pos) = group.sites[0];
                        group.blocked |= !offset.is_multiple_of(8)
                            || !matches!(func.block(b).insts[pos].op, InstOp::AllocRecord { .. });
                        let lane = group.lane(Lane::Field(*offset as usize / 8, ty.clone()));
                        projections.insert(inst.result, (*obj, lane));
                    }
                }
                InstOp::LoadTag(obj) | InstOp::LoadVariantField { obj, .. } if inst.effect.is_pure() => {
                    if let Some(k) = index(*obj) {
                        let group = &mut groups[k];
                        let lane = match &inst.op {
                            InstOp::LoadVariantField { index, ty, .. } if ty == &inst.ty => {
                                Lane::Field(*index as usize, ty.clone())
                            }
                            InstOp::LoadTag(_) if inst.ty == Type::Int(IntWidth::U32) => Lane::Tag,
                            _ => {
                                group.blocked = true;
                                continue;
                            }
                        };
                        let (b, pos) = group.sites[0];
                        let ctor = &func.block(b).insts[pos];
                        group.blocked |= !matches!(ctor.op, InstOp::AllocSum { .. });
                        if ctor.result == *obj && let InstOp::AllocSum { tag, fields, .. } = &ctor.op {
                            match &lane {
                                Lane::Tag => {
                                    direct.insert(inst.result, InstOp::Const(SsaConst::UInt(u64::from(*tag), IntWidth::U32)));
                                    continue;
                                }
                                Lane::Field(i, ty) if fields.get(*i).is_some_and(|v| types[v.0 as usize] == Some(ty)) => {
                                    direct.insert(inst.result, InstOp::Copy(fields[*i]));
                                    continue;
                                }
                                _ => {}
                            }
                        }
                        projections.insert(inst.result, (*obj, group.lane(lane)));
                    }
                }
                op => visit_inst_operands(op, |v| {
                    if let Some(k) = index(v) {
                        groups[k].observe(block.id, v);
                    }
                }),
            }
        }
        if !matches!(block.term, Terminator::Jump { .. } | Terminator::Branch { .. } | Terminator::Switch { .. }) {
            visit_term_operands(&block.term, |v| {
                if let Some(k) = index(v) {
                    groups[k].observe(block.id, v);
                }
            });
        }
    }
    let mut cyclic = None;
    let mut constructors = HashMap::new();
    for group in &mut groups {
        if !group.blocked {
            plan_group(group, func, &types, &mut cyclic, can_sink, &mut constructors);
        }
    }
    if !direct.is_empty() {
        for inst in func.blocks.iter_mut().flat_map(|b| &mut b.insts) {
            if let Some(op) = direct.remove(&inst.result) {
                inst.op = op;
                report.sra_loads_forwarded += 1;
            }
        }
    }
    if groups.iter().all(|g| g.blocked) {
        return;
    }
    let mut parts = HashMap::new();
    for value in (0..func.next_value).map(ValueId) {
        let Some(k) = index(value) else { continue };
        let group = &groups[k];
        if group.blocked { continue; }
        let source = constructors.get(&value);
        let ids: Vec<_> = (0..group.lanes.len()).map(|i| {
            source.and_then(|s| s.inputs[i]).unwrap_or_else(|| func.fresh_value())
        }).collect();
        parts.insert(value, ids);
    }
    for block in &mut func.blocks {
        if block.params.iter().any(|(v, _)| parts.contains_key(v)) {
            for (v, ty) in std::mem::take(&mut block.params) {
                if let Some(ids) = parts.get(&v) {
                    let group = &groups[index(v).unwrap()];
                    block.params.extend(ids.iter().zip(&group.lanes).map(|(&v, l)| (v, l.ty())));
                } else {
                    block.params.push((v, ty));
                }
            }
        }
        visit_edges_mut(&mut block.term, |_, args| expand_args(args, &parts));
        if !block.insts.iter().any(|i| parts.contains_key(&i.result) || projections.contains_key(&i.result)) {
            continue;
        }
        let old = std::mem::take(&mut block.insts);
        block.insts.reserve(old.len());
        for mut inst in old {
            if let Some(&(obj, lane)) = projections.get(&inst.result) && let Some(ids) = parts.get(&obj) {
                inst.op = InstOp::Copy(ids[lane]);
                inst.effect = EffectSet::PURE;
                report.sra_loads_forwarded += 1;
            }
            let Some(ids) = parts.get(&inst.result) else {
                block.insts.push(inst);
                continue;
            };
            let group = &mut groups[index(inst.result).unwrap()];
            if matches!(inst.op, InstOp::AllocRecord { .. }) {
                report.stack_allocs_promoted += 1;
                continue;
            }
            for (slot, (lane, &result)) in group.lanes.iter().zip(ids).enumerate() {
                let op = match &inst.op {
                    InstOp::Copy(v) => InstOp::Copy(parts[v][slot]),
                    InstOp::Select { cond, then_val, else_val } => InstOp::Select {
                        cond: *cond, then_val: parts[then_val][slot], else_val: parts[else_val][slot],
                    },
                    InstOp::AllocSum { tag, .. } => {
                        let ctor = &constructors[&inst.result];
                        if ctor.inputs[slot].is_some() { continue; }
                        InstOp::Const(match lane {
                            Lane::Tag => SsaConst::UInt(u64::from(*tag), IntWidth::U32),
                            Lane::Site => SsaConst::UInt(ctor.site as u64, IntWidth::U32),
                            Lane::Field(_, ty) => inactive(ty),
                        })
                    }
                    _ => unreachable!(),
                };
                block.insts.push(SsaInst { result, op, ty: lane.ty(), effect: EffectSet::PURE, origin: inst.origin });
            }
            if let InstOp::AllocSum { fields, .. } = &mut inst.op {
                if let Some((_, v)) = group.escape {
                    let slots = &constructors[&inst.result].field_slots;
                    for (field, &slot) in fields.iter_mut().zip(slots) {
                        *field = parts[&v][slot];
                    }
                    group.materializations.push(inst);
                } else {
                    report.stack_allocs_promoted += 1;
                }
            }
        }
    }
    for group in groups {
        if !group.materializations.is_empty() {
            materialize(func, group, &parts);
        }
    }
}

struct ProducerPlan {
    cost: usize,
    forwards: Vec<(usize, Option<usize>, FuncId)>,
}

fn producer_plan(module: &SsaModule, func: &SsaFunction, budget: usize) -> Option<ProducerPlan> {
    if !func.has_body() || func.entry_conv != EntryConvention::TypedNative || func.is_closure_fn
        || !func.effects.allows_native_entry() || !matches!(func.ret_ty, Type::Named { .. })
        || func.blocks.len() > budget || !func.blocks[0].params.is_empty()
    {
        return None;
    }
    let mut cost = func.blocks.len();
    let mut returns = Vec::new();
    let mut recursive = false;
    for block in &func.blocks {
        cost += block.insts.len();
        if cost > budget || block.term.successors().any(|b| b == BlockId(0)) {
            return None;
        }
        match &block.term {
            Terminator::Return(v) => returns.push(*v),
            Terminator::TailCallDirect { func: id, args, .. } if *id == func.id => {
                if args.len() != func.params.len() {
                    return None;
                }
                recursive = true;
            }
            Terminator::TailCallIndirect { .. } => return None,
            _ => {}
        }
    }
    if recursive {
        cost += 1 + func.params.len();
        if cost > budget {
            return None;
        }
    }
    let aliases = Aliases::new(func);
    let results: HashSet<_> = returns.into_iter().map(|v| aliases.class(v)).collect();
    let returned = |v| results.contains(&aliases.class(v));
    if func.params.iter().any(|&(v, _)| returned(v)) {
        return None;
    }
    let mut forwards = Vec::new();
    let mut constructed = false;
    let eligible = |id: FuncId, argc| module.functions.get(id.0 as usize)
        .is_some_and(|f| f.params.len() == argc && f.ret_ty == func.ret_ty);
    for (bi, block) in func.blocks.iter().enumerate() {
        for (ii, inst) in block.insts.iter().enumerate() {
            if matches!(inst.op, InstOp::CallDirect { func: id, .. } if id == func.id) {
                return None;
            }
            if returned(inst.result) {
                if inst.ty != func.ret_ty {
                    return None;
                }
                match &inst.op {
                    InstOp::AllocSum { fields, .. } | InstOp::AllocRecord { fields, .. }
                        if inst.effect == EffectSet::ALLOC => {
                        constructed = true;
                        cost += fields.len();
                        if cost > budget {
                            return None;
                        }
                    }
                    InstOp::Copy(_) | InstOp::Select { .. } if inst.effect.is_pure() => {}
                    InstOp::CallDirect { func, args } if eligible(*func, args.len()) => {
                        forwards.push((bi, Some(ii), *func));
                    }
                    _ => return None,
                }
            }
            if !matches!(inst.op, InstOp::Copy(_) | InstOp::Select { .. } | InstOp::LoadTag(_)
                | InstOp::LoadVariantField { .. } | InstOp::LoadField { .. })
            {
                let mut escapes = false;
                visit_inst_operands(&inst.op, |v| escapes |= returned(v));
                if escapes {
                    return None;
                }
            }
        }
        if let Terminator::TailCallDirect { func: target, args, .. } = &block.term {
            if !eligible(*target, args.len()) || args.iter().copied().any(returned) {
                return None;
            }
            if *target != func.id {
                forwards.push((bi, None, *target));
            }
        }
    }
    (constructed || !forwards.is_empty()).then_some(ProducerPlan { cost, forwards })
}

fn loop_worker(worker: &mut SsaFunction) {
    if !worker.blocks.iter().any(|b| matches!(b.term, Terminator::TailCallDirect { .. })) {
        return;
    }
    let header = BlockId(worker.blocks.len() as u32);
    let mut args = Vec::with_capacity(worker.params.len());
    for param in &mut worker.params {
        let v = ValueId(worker.next_value);
        worker.next_value += 1;
        worker.blocks[0].params.push((param.0, param.1.clone()));
        param.0 = v;
        args.push(v);
    }
    worker.blocks[0].id = header;
    let entry = BasicBlock {
        id: BlockId(0), params: Vec::new(), insts: Vec::new(),
        term: Terminator::Jump { target: header, args },
    };
    let body = std::mem::replace(&mut worker.blocks[0], entry);
    worker.blocks.push(body);
    for block in &mut worker.blocks {
        if let Terminator::TailCallDirect { args, .. } = &mut block.term {
            block.term = Terminator::Jump { target: header, args: std::mem::take(args) };
        }
    }
}

pub(super) fn inline_producers(module: &mut SsaModule, limit: usize, mut origins: Option<&mut OriginTable>) -> usize {
    let budget = limit.saturating_mul(4);
    let plans: Vec<_> = module.functions.iter().map(|f| producer_plan(module, f, budget)).collect();
    if plans.iter().all(Option::is_none) {
        return 0;
    }
    let deps: Vec<Vec<_>> = plans.iter().map(|p| p.iter().flat_map(|p| &p.forwards)
        .map(|(_, _, target)| target.0 as usize).collect()).collect();
    let mut costs = vec![None; plans.len()];
    let mut order = Vec::new();
    flisp_common::graph::for_each_component(&deps, |component| {
        let &[i] = component else { return };
        let Some(plan) = &plans[i] else { return };
        let cost = deps[i].iter().try_fold(plan.cost, |cost, &callee| cost.checked_add(costs[callee]?));
        if let Some(cost) = cost.filter(|&cost| cost <= budget) {
            costs[i] = Some(cost);
            order.push(i);
        }
    });
    if order.is_empty() {
        return 0;
    }
    let mut needed = vec![false; plans.len()];
    let mut sites = Vec::new();
    for (fi, caller) in module.functions.iter().enumerate() {
        let mut projected = Vec::new();
        let mut records = Vec::new();
        let mut calls = Vec::new();
        for (bi, block) in caller.blocks.iter().enumerate() {
            for (ii, inst) in block.insts.iter().enumerate() {
                match &inst.op {
                    InstOp::LoadTag(v) | InstOp::LoadVariantField { obj: v, .. } => projected.push(*v),
                    InstOp::LoadField { obj, .. } => records.push(*obj),
                    InstOp::CallDirect { func, args } if *func != caller.id => {
                        let ti = func.0 as usize;
                        if let Some(&Some(cost)) = costs.get(ti)
                            && module.functions[ti].params.len() == args.len()
                            && module.functions[ti].ret_ty == inst.ty
                        {
                            calls.push((bi, ii, *func, cost, inst.result));
                        }
                    }
                    _ => {}
                }
            }
        }
        if calls.is_empty() || (projected.is_empty() && records.is_empty()) {
            continue;
        }
        let aliases = Aliases::new(caller);
        let mut required: HashMap<_, _> = projected.into_iter().map(|v| (aliases.class(v), 0usize)).collect();
        if !records.is_empty() {
            let mut private: HashSet<_> = records.into_iter().map(|v| aliases.class(v)).collect();
            let mut escape = |v| { private.remove(&aliases.class(v)); };
            for block in &caller.blocks {
                for inst in &block.insts {
                    if !matches!(inst.op, InstOp::Copy(_) | InstOp::Select { .. } | InstOp::LoadField { .. }) {
                        visit_inst_operands(&inst.op, &mut escape);
                    }
                }
                if !matches!(block.term, Terminator::Jump { .. } | Terminator::Branch { .. } | Terminator::Switch { .. }) {
                    visit_term_operands(&block.term, &mut escape);
                }
            }
            required.extend(private.into_iter().map(|v| (v, 0)));
        }
        for &(param, _) in &caller.params {
            required.remove(&aliases.class(param));
        }
        for inst in caller.blocks.iter().flat_map(|b| &b.insts) {
            if !matches!(inst.op, InstOp::Copy(_) | InstOp::Select { .. } | InstOp::AllocSum { .. }
                | InstOp::AllocRecord { .. } | InstOp::CallDirect { .. })
            {
                required.remove(&aliases.class(inst.result));
            } else if let InstOp::CallDirect { func, args } = &inst.op {
                let ti = func.0 as usize;
                if *func == caller.id || costs.get(ti).is_none_or(Option::is_none)
                    || module.functions[ti].params.len() != args.len() || module.functions[ti].ret_ty != inst.ty
                {
                    required.remove(&aliases.class(inst.result));
                }
            }
        }
        for &(_, _, _, cost, result) in &calls {
            if let Some(total) = required.get_mut(&aliases.class(result)) {
                *total = total.saturating_add(cost);
            }
        }
        let mut remaining = budget;
        for (bi, ii, target, _, result) in calls {
            let Some(cost) = required.get_mut(&aliases.class(result)) else { continue };
            if *cost > remaining {
                continue;
            }
            remaining -= std::mem::take(cost);
            needed[target.0 as usize] = true;
            sites.push((fi, bi, ii, target));
        }
    }
    if sites.is_empty() {
        return 0;
    }
    for &i in order.iter().rev() {
        if needed[i] {
            for &callee in &deps[i] {
                needed[callee] = true;
            }
        }
    }
    let mut workers = HashMap::<FuncId, SsaFunction>::new();
    let mut count = sites.len();
    for i in order {
        if !needed[i] {
            continue;
        }
        let mut worker = module.functions[i].clone();
        for &(bi, ii, target) in plans[i].as_ref().unwrap().forwards.iter().rev() {
            inline_at_site(&mut worker, bi, ii, &workers[&target], &[], origins.as_deref_mut());
            count += 1;
        }
        loop_worker(&mut worker);
        workers.insert(worker.id, worker);
    }
    for (fi, bi, ii, target) in sites.into_iter().rev() {
        inline_at_site(&mut module.functions[fi], bi, Some(ii), &workers[&target], &[], origins.as_deref_mut());
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::passes::tests::lower_for_test;

    #[test]
    fn only_projected_record_workers_are_specialized_across_joins() {
        let (mut module, _) = lower_for_test(r#"
            (record Reply (id I64) (text String))
            (defn lookup ((n I64) (s String)) Reply
              (if (< n 0) (make-Reply -1 "unknown")
                  (if (= n 0) (make-Reply 0 s) (lookup (- n 1) s))))
            (defn inspect ((ok Bool) (n I64) (s String)) String
              (let ((r (if ok (lookup n s) (make-Reply 1 "rejected"))))
                (if (< (Reply-id r) 0) "missing" (Reply-text r))))
            (defn publish ((n I64) (s String) (dst (Cell Reply))) I64
              (let ((r (lookup n s))) (cell-set! dst r) (Reply-id r)))
        "#);
        optimize_ssa_module(&mut module, &OptConfig::default());
        let inspect = &module.functions[1];
        assert!(!find_natural_loops(inspect, &DomTree::compute(inspect)).is_empty());
        assert!(!inspect.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op,
            InstOp::CallDirect { .. } | InstOp::AllocRecord { .. } | InstOp::LoadField { .. })));
        assert!(module.functions[2].blocks.iter().flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, InstOp::CallDirect { .. })));
    }

    #[test]
    fn a_recursive_constructor_worker_keeps_the_external_return_contract() {
        let (mut module, _) = lower_for_test(r#"
            (data Search Miss (Hit String))
            (defn find ((n I64) (s String)) Search
              (if (< n 0) Miss (if (= n 0) (Hit s) (find (- n 1) s))))
            (defn consume ((n I64) (s String)) String
              (match (find n s) (Miss "missing") ((Hit text) text)))
        "#);
        let original = module.functions[0].ret_ty.clone();
        optimize_ssa_module(&mut module, &OptConfig::default());
        let producer = &module.functions[0];
        assert_eq!(producer.ret_ty, original);
        assert!(producer.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op, InstOp::AllocSum { .. })));
        let consumer = &module.functions[1];
        assert!(!find_natural_loops(consumer, &DomTree::compute(consumer)).is_empty());
        assert!(!consumer.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op,
            InstOp::CallDirect { .. } | InstOp::AllocSum { .. } | InstOp::LoadTag(_) | InstOp::LoadVariantField { .. })));
    }

    #[test]
    fn only_escape_edges_construct_and_each_site_keeps_its_origin() {
        let (mut module, _) = lower_for_test(r#"
            (data Packet Missing (Full I64))
            (defn keep ((condition Bool) (save Bool) (v I64) (dst (Cell Packet))) I64
              (let ((x (if condition (Full v) Missing)))
                (if save (begin (cell-set! dst x) 0)
                    (match x (Missing 1) ((Full n) n)))))
        "#);
        let f = &mut module.functions[0];
        let sites = |f: &SsaFunction| f.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| {
            if let InstOp::AllocSum { tag, .. } = i.op { Some((tag, i.origin)) } else { None }
        }).collect::<HashMap<_, _>>();
        let original = sites(f);
        scalarize(f, &mut OptReport::default());
        assert_eq!(sites(f), original);
        let dom = DomTree::compute(f);
        let escaped = f.blocks.iter().find_map(|b| match b.term {
            Terminator::Branch { cond, then_bb, .. } if cond == f.params[1].0 => Some(then_bb),
            _ => None,
        }).unwrap();
        for b in &f.blocks {
            for i in &b.insts {
                if matches!(i.op, InstOp::AllocSum { .. }) {
                    assert!(dom.dominates(escaped, b.id));
                }
                assert!(!matches!(i.op, InstOp::LoadTag(_) | InstOp::LoadVariantField { .. }));
            }
        }
    }

    #[test]
    fn same_tag_publishers_retain_both_source_origins() {
        let (mut module, _) = lower_for_test(r#"
            (data Packet (Full String))
            (defn use ((pick Bool) (save Bool) (dst (Cell Packet)) (a String) (b String)) String
              (let ((x (if pick (Full a) (Full b))))
                (if save (begin (cell-set! dst x) a)
                    (match x ((Full s) s)))))
        "#);
        let f = &mut module.functions[0];
        let origins = |f: &SsaFunction| f.blocks.iter().flat_map(|b| &b.insts)
            .filter(|i| matches!(i.op, InstOp::AllocSum { .. })).map(|i| i.origin).collect::<HashSet<_>>();
        let expected = origins(f);
        assert_eq!(expected.len(), 2);
        scalarize(f, &mut OptReport::default());
        assert_eq!(origins(f), expected);
        let publish = f.blocks.iter().find_map(|b| match b.term {
            Terminator::Branch { cond, then_bb, .. } if cond == f.params[1].0 => Some(then_bb),
            _ => None,
        }).unwrap();
        let dom = DomTree::compute(f);
        assert!(f.blocks.iter().filter(|b| b.insts.iter().any(|i| matches!(i.op, InstOp::AllocSum { .. })))
            .all(|b| dom.dominates(publish, b.id)));
    }

    #[test]
    fn conditional_publication_needs_no_eager_constructor() {
        let (mut module, _) = lower_for_test(r#"
            (data Boxed (Wrap I64))
            (defn write-if ((save Bool) (dst (Cell Boxed)) (v I64)) Unit
              (let ((x (Wrap v))) (if save (cell-set! dst x) ())))
        "#);
        let f = &mut module.functions[0];
        scalarize(f, &mut OptReport::default());
        let Terminator::Branch { then_bb, .. } = f.blocks[0].term else { panic!() };
        let allocations: Vec<_> = f.blocks.iter().filter(|b| {
            b.insts.iter().any(|i| matches!(i.op, InstOp::AllocSum { .. }))
        }).map(|b| b.id).collect();
        assert_eq!(allocations, [then_bb]);
    }

    #[test]
    fn copies_and_selects_keep_the_corresponding_payload() {
        let (mut module, _) = lower_for_test(r#"
            (data Packet (Wrap I64))
            (defn pick ((c Bool) (a I64) (b I64)) I64
              (let ((x (Wrap a)) (y (Wrap b)))
                (match (if c x y) ((Wrap n) n))))
        "#);
        let f = &mut module.functions[0];
        let name = f.fresh_value();
        let alias = f.fresh_value();
        let head = &mut f.blocks[0];
        let Terminator::Branch { cond, then_bb, .. } = head.term else { panic!() };
        let arms: Vec<_> = head.insts.iter().filter(|i| matches!(i.op, InstOp::AllocSum { .. })).collect();
        let select = SsaInst {
            result: name, ty: arms[0].ty.clone(), effect: EffectSet::PURE, origin: OriginId::DUMMY,
            op: InstOp::Select { cond, then_val: arms[0].result, else_val: arms[1].result },
        };
        let copy = SsaInst { result: alias, op: InstOp::Copy(name), ..select.clone() };
        head.insts.extend([select, copy]);
        let Terminator::Jump { target, .. } = f.block(then_bb).term else { panic!() };
        f.blocks[0].term = Terminator::Jump { target, args: vec![alias] };
        pass_simplify_cfg(f, &mut OptReport::default());
        optimize_ssa_module(&mut module, &OptConfig::default());
        let f = &module.functions[0];
        let Terminator::Return(v) = f.blocks[0].term else { panic!() };
        assert!(f.blocks[0].insts.iter().any(|i| i.result == v && matches!(i.op,
            InstOp::Select { cond, then_val, else_val }
            if (cond, then_val, else_val) == (f.params[0].0, f.params[1].0, f.params[2].0))));
    }

    #[test]
    fn a_borrowed_incoming_object_is_not_a_fresh_constructor() {
        let (mut module, _) = lower_for_test(r#"
            (data Packet Missing (Full I64))
            (defn choose ((keep Bool) (existing Packet) (n I64)) I64
              (match (if keep existing (Full n)) (Missing 0) ((Full x) x)))
        "#);
        let f = &mut module.functions[0];
        scalarize(f, &mut OptReport::default());
        assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op, InstOp::LoadTag(_))));
        assert!(f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op, InstOp::LoadVariantField { .. })));
    }

    #[test]
    fn forwarded_worker_and_tail_recursion_keep_only_the_public_sum_abi() {
        let (mut module, _) = lower_for_test(r#"
            (data Result Miss (Hit String))
            (defn search ((n I64) (s String)) Result
              (if (< n 0) Miss (if (= n 0) (Hit s) (search (- n 1) s))))
            (defn via ((ok Bool) (n I64) (s String)) Result
              (if ok (search n s) Miss))
            (defn inspect ((ok Bool) (n I64) (s String)) String
              (match (via ok n s) (Miss s) ((Hit found) found)))
        "#);
        let contract = module.functions[1].ret_ty.clone();
        refine_module_effects(&mut module);
        assert_eq!(inline_producers(&mut module, 32, None), 2);
        optimize_ssa_module(&mut module, &OptConfig { enable_inline: false, ..Default::default() });
        assert_eq!(module.functions[1].ret_ty, contract);
        let consumer = &module.functions[2];
        assert!(!find_natural_loops(consumer, &DomTree::compute(consumer)).is_empty());
        assert!(!consumer.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op,
            InstOp::CallDirect { .. } | InstOp::AllocSum { .. } | InstOp::LoadTag(_) | InstOp::LoadVariantField { .. })));
    }

    #[test]
    fn a_join_is_specialized_only_when_its_whole_family_fits() {
        let (mut module, _) = lower_for_test(r#"
            (data Result (Hit I64))
            (defn hit ((n I64)) Result (Hit n))
            (defn inspect ((take Bool) (x I64) (y I64)) I64
              (match (if take (hit x) (hit y)) ((Hit n) n)))
        "#);
        assert_eq!(inline_producers(&mut module, 1, None), 0);
        assert_eq!(inline_producers(&mut module, 2, None), 2);
        optimize_ssa_module(&mut module, &OptConfig { enable_inline: false, ..Default::default() });
        assert!(!module.functions[1].blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(i.op,
            InstOp::AllocSum { .. } | InstOp::LoadTag(_) | InstOp::LoadVariantField { .. })));
    }

    #[test]
    fn conditional_publication_does_not_move_allocation_past_a_trap_or_write() {
        let (mut module, _) = lower_for_test(r#"
            (data Packet (Full I64))
            (defn publish ((i USize) (src (Buffer Bool)) (trace (Cell I64)) (dst (Cell Packet))) Unit
              (let ((x (Full (cell-get trace))))
                (cell-set! trace 9)
                (if (buffer-ref src i) (cell-set! dst x) ())))
        "#);
        let f = &mut module.functions[0];
        scalarize(f, &mut OptReport::default());
        let insts = &f.blocks[0].insts;
        let allocation = insts.iter().position(|i| matches!(i.op, InstOp::AllocSum { .. })).unwrap();
        assert!(insts[allocation + 1..].iter().any(|i| matches!(i.op, InstOp::CheckedLoad { .. })));
        assert!(insts[allocation + 1..].iter().any(|i| i.effect.contains(Effect::Write)));
    }

    #[test]
    fn copying_a_literal_does_not_reallocate_its_identity() {
        let (mut module, _) = lower_for_test(r#"(defn literal () String "shared")"#);
        let f = &mut module.functions[0];
        let alias = f.fresh_value();
        let block = &mut f.blocks[0];
        let Terminator::Return(value) = block.term else { panic!() };
        block.insts.push(SsaInst {
            result: alias, ty: Type::String, op: InstOp::Copy(value), effect: EffectSet::PURE, origin: OriginId::DUMMY,
        });
        block.term = Terminator::Return(alias);
        pass_sccp_and_simplify(f, &mut OptReport::default());
        assert!(matches!(f.blocks[0].insts.last().unwrap().op, InstOp::Copy(v) if v == value));
    }
}
