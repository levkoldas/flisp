use super::{FnBuilder, LowerCtx};
use flisp_common::{EffectSet, OriginId};
use flisp_ir::{
    BindingId, BlockId, FloatWidth, InstOp, IntWidth, Intrinsic, MatchLiteral, MatchLiteralKey,
    SsaConst, Terminator, Type, TypeDef, TypeDefKind, TypedExpr, TypedMatchArm, TypedPattern, ValueId,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

pub(super) fn lower(
    builder: &mut FnBuilder,
    expr: &TypedExpr,
    scrutinee: &TypedExpr,
    arms: &[TypedMatchArm],
    in_tail: bool,
    ctx: &mut LowerCtx<'_>,
) -> ValueId {
    let subject = builder.lower_expr(scrutinee, false, ctx);
    if builder.is_terminated() || scrutinee.ty == Type::Never {
        return subject;
    }
    let failure = builder.new_block();
    let mut decision = Decision {
        origin: expr.origin,
        failure,
        projections: vec![Projection { step: None, ty: scrutinee.ty.clone(), effect: EffectSet::PURE }],
        occurrences: HashMap::new(),
        arms: (0..arms.len()).map(|_| Arm::default()).collect(),
        plans: HashMap::new(),
        leaves: Vec::new(),
    };
    let rows = arms.iter().enumerate().map(|(arm, expr)| {
        let mut row = Row { arm, tests: Vec::new() };
        decision.flatten(&expr.pattern, 0, &mut row, ctx.type_defs);
        row
    }).collect();
    let mut snapshot = Snapshot {
        values: vec![None; decision.projections.len()],
        loaded: Vec::new(),
        selected: Vec::new(),
    };
    snapshot.values[0] = Some(subject);
    decision.compile(builder, rows, arms, &mut snapshot);

    let merge = builder.new_block();
    let result = block_parameter(builder, merge, &expr.ty);
    decision.emit_arms(builder, arms, merge, in_tail && expr.is_tail, ctx);
    builder.cur_bb = merge;
    result
}

type Occurrence = usize;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Step {
    Variant { tag: u32, index: u32 },
    Record { offset: u32 },
}

struct Projection {
    step: Option<(Occurrence, Step)>,
    ty: Type,
    effect: EffectSet,
}

#[derive(Clone, Copy)]
enum Head<'a> {
    Tag(u32),
    Literal(&'a MatchLiteral),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum CaseKey<'a> {
    Tag(u32),
    Literal(MatchLiteralKey<'a>),
}

impl<'a> Head<'a> {
    fn key(self, ty: &Type) -> CaseKey<'a> {
        match self {
            Self::Tag(tag) => CaseKey::Tag(tag),
            Self::Literal(literal) => CaseKey::Literal(literal.key(ty)),
        }
    }
}

#[derive(Clone)]
struct Row<'a> {
    arm: usize,
    tests: Vec<(Occurrence, Head<'a>)>,
}

#[derive(Default)]
struct Arm {
    bindings: Vec<(BindingId, Occurrence)>,
    // A guard receives the union of slots live on its possible false paths,
    // as well as its own bindings. All slots are pre-guard SSA values.
    frame: BTreeSet<Occurrence>,
    routes: BTreeMap<u32, Option<usize>>,
}

struct Leaf {
    block: BlockId,
    plan: u32,
    first: usize,
    values: BTreeMap<Occurrence, ValueId>,
}

struct Snapshot {
    values: Vec<Option<ValueId>>,
    loaded: Vec<Occurrence>,
    selected: Vec<usize>,
}

struct Entry {
    block: BlockId,
    selector: Option<ValueId>,
    slots: BTreeMap<Occurrence, ValueId>,
}

struct Decision {
    origin: OriginId,
    failure: BlockId,
    projections: Vec<Projection>,
    occurrences: HashMap<(Occurrence, Step), Occurrence>,
    arms: Vec<Arm>,
    plans: HashMap<Vec<usize>, u32>,
    leaves: Vec<Leaf>,
}

impl Decision {
    fn intern(&mut self, parent: Occurrence, step: Step, ty: &Type, effect: EffectSet) -> Occurrence {
        *self.occurrences.entry((parent, step)).or_insert_with(|| {
            let id = self.projections.len();
            self.projections.push(Projection { step: Some((parent, step)), ty: ty.clone(), effect });
            id
        })
    }

    fn flatten<'a>(&mut self, pattern: &'a TypedPattern, at: Occurrence, row: &mut Row<'a>, defs: &[TypeDef]) {
        if self.projections[at].ty == Type::Never {
            return;
        }
        match pattern {
            TypedPattern::Wildcard | TypedPattern::Literal(MatchLiteral::Unit) => {}
            TypedPattern::Bind(binding) => self.arms[row.arm].bindings.push((*binding, at)),
            TypedPattern::Literal(literal) => row.tests.push((at, Head::Literal(literal))),
            TypedPattern::Variant { tag, fields } => {
                row.tests.push((at, Head::Tag(*tag)));
                let Type::Named { def, .. } = self.projections[at].ty else { unreachable!("typed variant") };
                let TypeDefKind::Sum(sum) = defs[def.0 as usize].kind.effective() else { unreachable!("typed variant") };
                let variant = sum.variants.iter().find(|variant| variant.tag == *tag).unwrap();
                for (index, (sub, ty)) in fields.iter().zip(&variant.fields).enumerate() {
                    if matches!(sub, TypedPattern::Wildcard) {
                        continue;
                    }
                    let child = self.intern(at, Step::Variant { tag: *tag, index: index as u32 }, ty, EffectSet::PURE);
                    self.flatten(sub, child, row, defs);
                }
            }
            TypedPattern::Record(fields) => {
                let Type::Named { def, .. } = self.projections[at].ty else { unreachable!("typed record") };
                let TypeDefKind::Record(record) = defs[def.0 as usize].kind.effective() else { unreachable!("typed record") };
                for (index, sub) in fields {
                    if matches!(sub, TypedPattern::Wildcard) {
                        continue;
                    }
                    let field = &record.fields[*index];
                    let effect = if field.mutable { EffectSet::READ } else { EffectSet::PURE };
                    let child = self.intern(at, Step::Record { offset: *index as u32 * 8 }, &field.ty, effect);
                    self.flatten(sub, child, row, defs);
                }
            }
        }
    }

    fn project(&self, b: &mut FnBuilder, state: &mut Snapshot, at: Occurrence) -> ValueId {
        if let Some(value) = state.values[at] {
            return value;
        }
        let projection = &self.projections[at];
        let (parent, step) = projection.step.expect("root is already available");
        let obj = self.project(b, state, parent);
        let ty = &projection.ty;
        let op = match step {
            Step::Variant { index, .. } => InstOp::LoadVariantField { obj, index, ty: ty.clone() },
            Step::Record { offset } => InstOp::LoadField { obj, offset, ty: ty.clone() },
        };
        let value = b.emit(ty.clone(), op, projection.effect, self.origin);
        state.values[at] = Some(value);
        state.loaded.push(at);
        value
    }

    // Specialize the ordered, sparse pattern matrix on a column selected from
    // the first undecided row. Its parent constructor tests have already passed,
    // so projecting the column is safe. Wildcard rows survive every branch.
    // As in Maranget's decision trees, each occurrence is discriminated and
    // loaded at most once on a path, and arm entry blocks are shared.
    // https://pauillac.inria.fr/~maranget/papers/ml05e-maranget.pdf
    fn compile(&mut self, b: &mut FnBuilder, rows: Vec<Row<'_>>, arms: &[TypedMatchArm], state: &mut Snapshot) {
        let loaded = state.loaded.len();
        let selected = state.selected.len();
        self.compile_branch(b, rows, arms, state);
        for at in state.loaded.drain(loaded..) {
            state.values[at] = None;
        }
        state.selected.truncate(selected);
    }

    fn compile_branch(&mut self, b: &mut FnBuilder, rows: Vec<Row<'_>>, arms: &[TypedMatchArm], state: &mut Snapshot) {
        let mut first = 0;
        while let Some(row) = rows.get(first).filter(|row| row.tests.is_empty()) {
            for &(_, at) in &self.arms[row.arm].bindings {
                self.project(b, state, at);
            }
            state.selected.push(row.arm);
            if arms[row.arm].guard.is_none() {
                self.finish(b, state);
                return;
            }
            first += 1;
        }
        if first >= rows.len() {
            self.finish(b, state);
            return;
        }
        // Maranget (2008) `qba` column-selection heuristic over immediately testable columns
        // in `rows[first]`: maximize neededness prefix `q`, then minimize branching factor `b`,
        // then minimize total sub-projection arity `a`.
        let at = self.select_column(&rows[first..]);
        let ty = self.projections[at].ty.clone();
        let value = self.project(b, state, at);
        let (cases, defaults) = partition(rows.into_iter().skip(first), at, &ty);
        match cases[0].0 {
            Head::Tag(_) => {
                let tag = b.emit(Type::Int(IntWidth::U32), InstOp::LoadTag(value), EffectSet::PURE, self.origin);
                let source = b.cur_bb;
                let mut branches = Vec::with_capacity(cases.len());
                for (head, explicit) in cases {
                    let Head::Tag(case) = head else { unreachable!("sum constructor") };
                    let block = b.new_block();
                    b.cur_bb = block;
                    self.compile(b, merge_case(explicit, &defaults), arms, state);
                    branches.push((case, block, Vec::new()));
                }
                let default = if defaults.is_empty() && state.selected.is_empty() {
                    self.failure
                } else {
                    let block = b.new_block();
                    b.cur_bb = block;
                    self.compile(b, defaults, arms, state);
                    block
                };
                b.cur_bb = source;
                b.terminate(Terminator::Switch { scrutinee: tag, cases: branches, default: (default, Vec::new()) });
            }
            Head::Literal(MatchLiteral::Bool(_)) => {
                let source = b.cur_bb;
                let then_bb = b.new_block();
                let else_bb = b.new_block();
                let mut explicit_rows = [Vec::new(), Vec::new()];
                for (head, explicit) in cases {
                    let Head::Literal(MatchLiteral::Bool(value)) = head else { unreachable!("boolean constructor") };
                    explicit_rows[*value as usize] = explicit;
                }
                for (block, explicit) in [else_bb, then_bb].into_iter().zip(explicit_rows) {
                    b.cur_bb = block;
                    self.compile(b, merge_case(explicit, &defaults), arms, state);
                }
                b.cur_bb = source;
                branch(b, value, then_bb, else_bb);
            }
            Head::Literal(_) => {
                // Emit O(1) jump-table `Terminator::Switch` for multi-case integer and Char literals.
                if cases.len() >= 2 && self.try_emit_literal_switch(b, value, &ty, &cases, &defaults, arms, state) {
                    return;
                }
                let float_bits = match ty {
                    Type::Float(width) => {
                        let (op, width) = match width {
                            FloatWidth::F32 => (Intrinsic::BitcastF32ToU32, IntWidth::U32),
                            FloatWidth::F64 => (Intrinsic::BitcastF64ToU64, IntWidth::U64),
                        };
                        let bits = b.emit(Type::Int(width), InstOp::Intrinsic { op, args: vec![value] }, EffectSet::PURE, self.origin);
                        Some((bits, width))
                    }
                    _ => None,
                };
                for (head, explicit) in cases {
                    let Head::Literal(lit) = head else { unreachable!("scalar literal") };
                    let cond = self.literal_test(b, value, &ty, lit, float_bits);
                    let matched = b.new_block();
                    let next = b.new_block();
                    branch(b, cond, matched, next);
                    b.cur_bb = matched;
                    self.compile(b, merge_case(explicit, &defaults), arms, state);
                    b.cur_bb = next;
                }
                self.compile(b, defaults, arms, state);
            }
        }
    }

    /// Maranget (2008) `qba` heuristic: among occurrences in `rows[0].tests` whose
    /// ancestor variant tags have already been discriminated, pick the column maximizing
    /// `(prefix_needed, Reverse(branch_factor), Reverse(sub_arity))`.
    fn select_column(&self, rows: &[Row<'_>]) -> Occurrence {
        let first = &rows[0];
        if first.tests.len() <= 1 {
            return first.tests[0].0;
        }
        let first_occs: std::collections::HashSet<Occurrence> =
            first.tests.iter().map(|&(occ, _)| occ).collect();
        let is_testable = |mut occ: Occurrence| -> bool {
            while let Some((parent, step)) = self.projections[occ].step {
                if matches!(step, Step::Variant { .. }) && first_occs.contains(&parent) {
                    return false;
                }
                occ = parent;
            }
            true
        };
        let mut best_occ = first.tests[0].0;
        let mut best_score: Option<(usize, std::cmp::Reverse<usize>, std::cmp::Reverse<usize>)> = None;
        for &(occ, _) in &first.tests {
            if !is_testable(occ) {
                continue;
            }
            let ty = &self.projections[occ].ty;
            // `q`: length of leading prefix of rows that test `occ`.
            let mut q = 0usize;
            for r in rows {
                if r.tests.iter().any(|&(o, _)| o == occ) {
                    q += 1;
                } else {
                    break;
                }
            }
            // `b`: distinct case keys tested on `occ` (+1 if any row is a wildcard on `occ`).
            let mut distinct = std::collections::HashSet::new();
            let mut has_default = false;
            for r in rows {
                if let Some(&(_, head)) = r.tests.iter().find(|&&(o, _)| o == occ) {
                    distinct.insert(head.key(ty));
                } else {
                    has_default = true;
                }
            }
            let b = distinct.len() + usize::from(has_default);
            // `a`: number of child projections rooted at `occ`.
            let a = self
                .projections
                .iter()
                .filter(|p| matches!(p.step, Some((parent, _)) if parent == occ))
                .count();
            let score = (q, std::cmp::Reverse(b), std::cmp::Reverse(a));
            if best_score.is_none_or(|cur| score > cur) {
                best_score = Some(score);
                best_occ = occ;
            }
        }
        best_occ
    }

    /// Lower multi-case `Char` and `u32`-representable integer literal matches to `Terminator::Switch`.
    fn try_emit_literal_switch(
        &mut self,
        b: &mut FnBuilder,
        value: ValueId,
        ty: &Type,
        cases: &[(Head<'_>, Vec<Row<'_>>)],
        defaults: &[Row<'_>],
        arms: &[TypedMatchArm],
        state: &mut Snapshot,
    ) -> bool {
        let (tags, needs_range_guard, max_tag): (Vec<u32>, bool, u32) = match ty {
            Type::Char => {
                let mut tags = Vec::with_capacity(cases.len());
                for (head, _) in cases {
                    let Head::Literal(MatchLiteral::Char(c)) = head else { return false };
                    tags.push(*c as u32);
                }
                (tags, false, 0)
            }
            Type::Int(w) => {
                let mut tags = Vec::with_capacity(cases.len());
                let mut max_v = 0u32;
                for (head, _) in cases {
                    let Head::Literal(MatchLiteral::Int(n)) = head else { return false };
                    let Some(u) = n.to_u64() else { return false };
                    let Ok(t) = u32::try_from(u) else { return false };
                    if t > max_v {
                        max_v = t;
                    }
                    tags.push(t);
                }
                let bijective_u32 = matches!(w, IntWidth::U8 | IntWidth::U16 | IntWidth::U32);
                (tags, !bijective_u32, max_v)
            }
            _ => return false,
        };

        let default_block = if defaults.is_empty() && state.selected.is_empty() {
            self.failure
        } else {
            let block = b.new_block();
            let saved = b.cur_bb;
            b.cur_bb = block;
            self.compile(b, defaults.to_vec(), arms, state);
            b.cur_bb = saved;
            block
        };

        let switch_bb = if needs_range_guard {
            let Type::Int(w) = *ty else { unreachable!() };
            let in_range_bb = b.new_block();
            let max_const = if w.is_signed() {
                SsaConst::Int(i64::from(max_tag), w)
            } else {
                SsaConst::UInt(u64::from(max_tag), w)
            };
            let max_v = b.emit(ty.clone(), InstOp::Const(max_const), EffectSet::PURE, self.origin);
            let le_max = b.emit(
                Type::Bool,
                InstOp::Intrinsic { op: Intrinsic::Le, args: vec![value, max_v] },
                EffectSet::PURE,
                self.origin,
            );
            let guard_cond = if w.is_signed() {
                let zero = b.emit(ty.clone(), InstOp::Const(SsaConst::Int(0, w)), EffectSet::PURE, self.origin);
                let ge_zero = b.emit(
                    Type::Bool,
                    InstOp::Intrinsic { op: Intrinsic::Ge, args: vec![value, zero] },
                    EffectSet::PURE,
                    self.origin,
                );
                b.emit(
                    Type::Bool,
                    InstOp::Intrinsic { op: Intrinsic::BitAnd, args: vec![ge_zero, le_max] },
                    EffectSet::PURE,
                    self.origin,
                )
            } else {
                le_max
            };
            branch(b, guard_cond, in_range_bb, default_block);
            b.cur_bb = in_range_bb;
            in_range_bb
        } else {
            b.cur_bb
        };

        let tag_val = match ty {
            Type::Char => b.emit(
                Type::Int(IntWidth::U32),
                InstOp::Intrinsic { op: Intrinsic::CharToU32, args: vec![value] },
                EffectSet::PURE,
                self.origin,
            ),
            Type::Int(IntWidth::U32) => value,
            Type::Int(_) => b.emit(
                Type::Int(IntWidth::U32),
                InstOp::Intrinsic { op: Intrinsic::IntCast, args: vec![value] },
                EffectSet::PURE,
                self.origin,
            ),
            _ => unreachable!(),
        };

        let mut branches = Vec::with_capacity(cases.len());
        for (tag, (_, explicit)) in tags.into_iter().zip(cases.iter()) {
            let block = b.new_block();
            b.cur_bb = block;
            self.compile(b, merge_case(explicit.clone(), defaults), arms, state);
            branches.push((tag, block, Vec::new()));
        }
        b.cur_bb = switch_bb;
        b.terminate(Terminator::Switch {
            scrutinee: tag_val,
            cases: branches,
            default: (default_block, Vec::new()),
        });
        true
    }

    fn literal_test(
        &self,
        b: &mut FnBuilder,
        mut value: ValueId,
        ty: &Type,
        lit: &MatchLiteral,
        float_bits: Option<(ValueId, IntWidth)>,
    ) -> ValueId {
        let (ty, constant, op, effects) = match (lit, ty) {
            (MatchLiteral::Int(n), Type::Int(w)) => {
                let constant = if w.is_signed() {
                    SsaConst::Int(n.to_i64().expect("checked signed pattern"), *w)
                } else {
                    SsaConst::UInt(n.to_u64().expect("checked unsigned pattern"), *w)
                };
                (ty.clone(), constant, Intrinsic::Eq, EffectSet::PURE)
            }
            (MatchLiteral::Int(n), Type::BigInt) => (Type::BigInt, SsaConst::BigInt(n.clone()), Intrinsic::StructuralEq, EffectSet::ALLOC),
            (MatchLiteral::String(s), Type::String) => (Type::String, SsaConst::String(s.to_string()), Intrinsic::StrEq, EffectSet::ALLOC),
            (MatchLiteral::Char(c), Type::Char) => (Type::Char, SsaConst::Char(*c), Intrinsic::Eq, EffectSet::PURE),
            (MatchLiteral::Float(f), Type::Float(w)) => {
                let (bits, width) = float_bits.expect("projected float bits");
                let ty = Type::Int(width);
                let literal = MatchLiteral::float_bits(*f, *w);
                value = if literal == 0 {
                    // IEEE +0.0 and -0.0 are equal, including packed F32 values.
                    let signless = (1 << (width.bits() - 1)) - 1;
                    let mask = b.emit(ty.clone(), InstOp::Const(SsaConst::UInt(signless, width)), EffectSet::PURE, self.origin);
                    b.emit(ty.clone(), InstOp::Intrinsic { op: Intrinsic::BitAnd, args: vec![bits, mask] }, EffectSet::PURE, self.origin)
                } else {
                    bits
                };
                (ty, SsaConst::UInt(literal, width), Intrinsic::Eq, EffectSet::PURE)
            }
            _ => unreachable!("checked scalar pattern and its type"),
        };
        let expected = b.emit(ty, InstOp::Const(constant), effects, self.origin);
        b.emit(Type::Bool, InstOp::Intrinsic { op, args: vec![value, expected] }, op.effect(), self.origin)
    }

    fn finish(&mut self, b: &mut FnBuilder, state: &Snapshot) {
        let Some(&first) = state.selected.first() else {
            jump(b, self.failure, Vec::new());
            return;
        };
        let next = self.plans.len() as u32;
        let plan = if let Some(&known) = self.plans.get(state.selected.as_slice()) {
            known
        } else {
            self.plans.insert(state.selected.clone(), next);
            let mut suffix = BTreeSet::new();
            let mut continuation = None;
            for &index in state.selected.iter().rev() {
                let arm = &mut self.arms[index];
                suffix.extend(arm.bindings.iter().map(|&(_, at)| at));
                arm.frame.extend(suffix.iter().copied());
                arm.routes.insert(next, continuation);
                continuation = Some(index);
            }
            next
        };
        let values = state.selected.iter().flat_map(|&index| self.arms[index].bindings.iter())
            .map(|&(_, at)| (at, state.values[at].expect("snapshot binding"))).collect();
        self.leaves.push(Leaf { block: b.cur_bb, plan, first, values });
    }

    // Structural decisions (including bindings) finish before the first guard.
    // After mutation only the chosen source-order guard/body chain runs, using
    // that snapshot. Block arguments carry exactly the slots live on false
    // continuations; the selector identifies which suffix to resume.
    fn emit_arms(&mut self, b: &mut FnBuilder, arms: &[TypedMatchArm], merge: BlockId, tail: bool, ctx: &mut LowerCtx<'_>) {
        let entries = self.arms.iter().zip(arms).map(|(arm, expr)| {
            if arm.routes.is_empty() {
                return None;
            }
            let block = b.new_block();
            let selector = (expr.guard.is_some() && arm.routes.len() > 1)
                .then(|| block_parameter(b, block, &Type::Int(IntWidth::U32)));
            let slots = arm.frame.iter().map(|&at| (at, block_parameter(b, block, &self.projections[at].ty))).collect();
            Some(Entry { block, selector, slots })
        }).collect::<Vec<_>>();
        for leaf in &self.leaves {
            b.cur_bb = leaf.block;
            let entry = entries[leaf.first].as_ref().unwrap();
            let args = self.arguments(b, entry, &leaf.values, leaf.plan);
            jump(b, entry.block, args);
        }

        for (index, expr) in arms.iter().enumerate() {
            let Some(entry) = &entries[index] else { continue };
            b.cur_bb = entry.block;
            let arm = &self.arms[index];
            let saved = b.env.clone();
            for &(binding, at) in &arm.bindings {
                b.env.insert(binding, entry.slots[&at]);
            }
            if let Some(guard) = &expr.guard {
                let cond = b.lower_expr(guard, false, ctx);
                if b.is_terminated() {
                    b.env = saved;
                    continue;
                }
                let matched = b.new_block();
                let failed = b.new_block();
                branch(b, cond, matched, failed);
                b.cur_bb = failed;
                if let Some(selector) = entry.selector {
                    let mut cases = Vec::with_capacity(arm.routes.len());
                    for (&plan, &next) in &arm.routes {
                        let (block, args) = self.route(b, next, &entries, &entry.slots, plan);
                        cases.push((plan, block, args));
                    }
                    b.terminate(Terminator::Switch { scrutinee: selector, cases, default: (self.failure, Vec::new()) });
                } else {
                    let (&plan, &next) = arm.routes.first_key_value().unwrap();
                    let (block, args) = self.route(b, next, &entries, &entry.slots, plan);
                    jump(b, block, args);
                }
                b.cur_bb = matched;
            }
            let value = b.lower_expr(&expr.body, tail, ctx);
            if !b.is_terminated() {
                if tail {
                    b.terminate(Terminator::Return(value));
                } else {
                    jump(b, merge, vec![value]);
                }
            }
            b.env = saved;
        }
    }

    fn route(
        &self,
        b: &mut FnBuilder,
        index: Option<usize>,
        entries: &[Option<Entry>],
        slots: &BTreeMap<Occurrence, ValueId>,
        plan: u32,
    ) -> (BlockId, Vec<ValueId>) {
        match index {
            Some(index) => {
                let entry = entries[index].as_ref().unwrap();
                (entry.block, self.arguments(b, entry, slots, plan))
            }
            None => (self.failure, Vec::new()),
        }
    }

    fn arguments(
        &self,
        b: &mut FnBuilder,
        entry: &Entry,
        slots: &BTreeMap<Occurrence, ValueId>,
        plan: u32,
    ) -> Vec<ValueId> {
        let mut args = Vec::with_capacity(entry.slots.len() + usize::from(entry.selector.is_some()));
        if entry.selector.is_some() {
            args.push(b.emit(Type::Int(IntWidth::U32), InstOp::Const(SsaConst::UInt(u64::from(plan), IntWidth::U32)), EffectSet::PURE, self.origin));
        }
        for at in entry.slots.keys() {
            args.push(slots.get(at).copied().unwrap_or_else(|| {
                // Slot belongs to another plan reaching this guard. A zero
                // representation keeps the block argument and stack map typed;
                // no selected guard/body can observe this inactive value.
                let ty = &self.projections[*at].ty;
                let empty = match ty {
                    Type::Unit => SsaConst::Unit,
                    Type::Bool => SsaConst::Bool(false),
                    Type::Char => SsaConst::Char('\0'),
                    Type::Int(w) if w.is_signed() => SsaConst::Int(0, *w),
                    Type::Int(w) => SsaConst::UInt(0, *w),
                    Type::Float(w) => SsaConst::Float(0.0, *w),
                    _ => SsaConst::NullRef,
                };
                b.emit(ty.clone(), InstOp::Const(empty), EffectSet::PURE, self.origin)
            }));
        }
        args
    }
}

fn partition<'a>(
    rows: impl Iterator<Item = Row<'a>>,
    at: Occurrence,
    ty: &Type,
) -> (Vec<(Head<'a>, Vec<Row<'a>>)>, Vec<Row<'a>>) {
    let mut cases = Vec::<(Head<'a>, Vec<Row<'a>>)>::new();
    let mut indices = HashMap::new();
    let mut defaults = Vec::new();
    for mut row in rows {
        if let Some(index) = row.tests.iter().position(|(occ, _)| *occ == at) {
            let (_, head) = row.tests.remove(index);
            let case = *indices.entry(head.key(ty)).or_insert_with(|| {
                cases.push((head, Vec::new()));
                cases.len() - 1
            });
            cases[case].1.push(row);
        } else {
            defaults.push(row);
        }
    }
    (cases, defaults)
}

fn merge_case<'a>(explicit: Vec<Row<'a>>, defaults: &[Row<'a>]) -> Vec<Row<'a>> {
    if defaults.is_empty() {
        return explicit;
    }
    let mut out = Vec::with_capacity(explicit.len() + defaults.len());
    let mut explicit = explicit.into_iter().peekable();
    for row in defaults {
        while explicit.peek().is_some_and(|e| e.arm < row.arm) {
            out.push(explicit.next().unwrap());
        }
        out.push(row.clone());
    }
    out.extend(explicit);
    out
}

fn block_parameter(b: &mut FnBuilder, block: BlockId, ty: &Type) -> ValueId {
    let value = b.fresh_value();
    b.func.block_mut(block).params.push((value, ty.clone()));
    b.val_types.insert(value, ty.clone());
    value
}

fn jump(b: &mut FnBuilder, target: BlockId, args: Vec<ValueId>) {
    b.terminate(Terminator::Jump { target, args });
}

fn branch(b: &mut FnBuilder, cond: ValueId, then_bb: BlockId, else_bb: BlockId) {
    b.terminate(Terminator::Branch { cond, then_bb, then_args: Vec::new(), else_bb, else_args: Vec::new() });
}
