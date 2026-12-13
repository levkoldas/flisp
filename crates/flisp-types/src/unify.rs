use flisp_common::{BigInt, Diagnostic, EffectRow, EffectSet, EffectVarId, Span, SymbolInterner};
use flisp_ir::{FloatWidth, IntWidth, Type, TypeDef, TypeVarId};
use std::collections::HashMap;

/// Bit tagging unification effect variables (distinguished from rigid/generic effect params).
const UNIFY_EFF_BIT: u32 = 1 << 31;

#[derive(Clone, Debug)]
enum EffectVarState {
    Bound {
        lower: EffectSet,
        rigid_vars: Vec<EffectVarId>,
        /// When unified in `UnifyMode::Identity` against a rigid/concrete row,
        /// this pins the exact canonical effect row so later merges cannot widen it.
        fixed: Option<EffectRow>,
        /// Upper bound (`R(?e) <= upper`) induced by `Identity` equations or
        /// directional `Expression` subeffecting (`actual <= expected`).
        upper: Option<EffectRow>,
        /// Directional Simple-sub outgoing edges (`self <= v`): lower bounds flow forward,
        /// upper bounds flow backward.
        upper_vars: Vec<EffectVarId>,
        /// Directional Simple-sub incoming edges (`v <= self`).
        lower_vars: Vec<EffectVarId>,
    },
    Link(EffectVarId),
}

#[derive(Clone, Debug)]
enum EffectConstraint {
    /// Bidirectional invariant effect equality (`lhs == rhs`).
    Eq(EffectRow, EffectRow),
    /// Directional subeffecting (`sub <= sup`, i.e., `actual <= expected`).
    Sub(EffectRow, EffectRow),
}

#[derive(Clone, Debug)]
pub(crate) enum EffectInstantiation {
    None,
    All,
    Only(Vec<EffectVarId>),
}

#[derive(Clone, Debug)]
enum VarState {
    Unbound { level: u32 },
    IntLit { level: u32, bounds: IntegerBounds },
    FloatLit { level: u32 },
    Link(Type),
}

// Every fixed-width integer type is an interval. Keep its two possible
// failing witnesses, not one arbitrary literal from the equivalence class.
#[derive(Clone, Debug)]
struct IntegerBounds {
    min: (BigInt, Span),
    max: Option<(BigInt, Span)>,
}

impl IntegerBounds {
    fn merge(&mut self, other: Self) {
        let (min, max) = (other.min, other.max);
        if min.0 < self.min.0 {
            let previous = std::mem::replace(&mut self.min, min);
            if self.max.is_none() {
                self.max = Some(previous);
            }
            if let Some(max) = max {
                self.extend_upper(max);
            }
        } else {
            self.extend_upper(max.unwrap_or(min));
        }
    }

    fn extend_upper(&mut self, value: (BigInt, Span)) {
        if value.0 > self.max.as_ref().unwrap_or(&self.min).0 {
            self.max = Some(value);
        }
    }

    fn check(&self, width: IntWidth) -> Result<(), Diagnostic> {
        for (value, span) in std::iter::once(&self.min).chain(self.max.iter()) {
            if !width.fits(value) {
                return Err(Diagnostic::error(format!(
                    "integer literal `{value}` is out of range for fixed-width type `{}`",
                    width.name()
                )).with_code("E0204").with_span(*span, "out-of-range integer literal"));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum UnifyMode {
    /// Top-level expression shape. The checker accounts for effects separately.
    Expression,
    /// A type argument or protocol head: no subtyping across representation boundaries.
    Identity,
}

/// Union-Find type unifier with level-based Hindley-Milner generalization
/// and contextual numeric literal range checking (Section 3.1).
#[derive(Clone, Debug, Default)]
pub struct Unifier {
    vars: Vec<VarState>,
    effect_vars: Vec<EffectVarState>,
    effect_constraints: Vec<EffectConstraint>,
    pub current_level: u32,
    literal_errors: Vec<Diagnostic>,
}

impl Unifier {
    pub fn new() -> Self {
        Self {
            vars: Vec::new(),
            effect_vars: Vec::new(),
            effect_constraints: Vec::new(),
            current_level: 0,
            literal_errors: Vec::new(),
        }
    }

    pub fn fresh_effect_var(&mut self) -> EffectVarId {
        let id = EffectVarId((self.effect_vars.len() as u32) | UNIFY_EFF_BIT);
        self.effect_vars.push(EffectVarState::Bound {
            lower: EffectSet::PURE,
            rigid_vars: Vec::new(),
            fixed: None,
            upper: None,
            upper_vars: Vec::new(),
            lower_vars: Vec::new(),
        });
        id
    }

    pub fn add_effect_var_lower(
        &mut self,
        v: EffectVarId,
        eff: EffectSet,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Option<Diagnostic> {
        if v.0 & UNIFY_EFF_BIT == 0 || eff == EffectSet::PURE {
            return None;
        }
        let root = self.effect_var_root(v);
        if root.0 & UNIFY_EFF_BIT != 0 {
            let idx = (root.0 & !UNIFY_EFF_BIT) as usize;
            if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) =
                self.effect_vars.get_mut(idx)
            {
                let next_lower = lower.union(eff);
                let violated = fixed
                    .as_ref()
                    .is_some_and(|f| !Self::row_fits_fixed(next_lower, rigid_vars, f))
                    || upper
                        .as_ref()
                        .is_some_and(|u| !Self::row_fits_fixed(next_lower, rigid_vars, u));
                *lower = next_lower;
                if violated {
                    let bound = fixed
                        .as_ref()
                        .or(upper.as_ref())
                        .map(|r| r.concrete)
                        .unwrap_or(EffectSet::PURE);
                    return Some(
                        Diagnostic::error(format!(
                            "function has effects `{next_lower}`, exceeding declared `{bound}`"
                        ))
                        .with_code("E0220")
                        .with_span(span, ""),
                    );
                }
            }
            let dummy = Type::Unit;
            if let Err(err) = self.propagate_effect_constraints(&dummy, &dummy, span, syms, defs) {
                return Some(
                    Diagnostic::error(format!(
                        "function has effects `{eff}`, exceeding expected effect bound"
                    ))
                    .with_code("E0220")
                    .with_span(err.labels.first().map(|l| l.span).unwrap_or(span), ""),
                );
            }
        }
        None
    }

    fn effect_var_root(&mut self, v: EffectVarId) -> EffectVarId {
        if v.0 & UNIFY_EFF_BIT == 0 {
            return v;
        }
        let idx = (v.0 & !UNIFY_EFF_BIT) as usize;
        if let Some(EffectVarState::Link(next)) = self.effect_vars.get(idx).cloned() {
            let root = self.effect_var_root(next);
            self.effect_vars[idx] = EffectVarState::Link(root);
            root
        } else {
            v
        }
    }

    pub fn resolve_effect_row(&mut self, row: &EffectRow) -> EffectRow {
        let mut concrete = row.concrete;
        let mut vars = Vec::new();
        for &v in &row.vars {
            let root = self.effect_var_root(v);
            let mut is_fixed = false;
            if root.0 & UNIFY_EFF_BIT != 0 {
                let idx = (root.0 & !UNIFY_EFF_BIT) as usize;
                if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, .. }) = self.effect_vars.get(idx).cloned() {
                    concrete = concrete.union(lower);
                    for rv in rigid_vars {
                        if !vars.contains(&rv) {
                            vars.push(rv);
                        }
                    }
                    if let Some(f) = fixed {
                        is_fixed = true;
                        concrete = concrete.union(f.concrete);
                        for rv in f.vars {
                            if !vars.contains(&rv) {
                                vars.push(rv);
                            }
                        }
                    }
                }
            }
            if !is_fixed && !vars.contains(&root) {
                vars.push(root);
            }
        }
        EffectRow { concrete, vars }
    }

    pub fn finalize_effect_row(&mut self, row: &EffectRow) -> EffectRow {
        let resolved = self.resolve_effect_row(row);
        // Any remaining unification effect vars resolve to their accumulated concrete + rigid bounds!
        let vars = resolved.vars.into_iter().filter(|v| v.0 & UNIFY_EFF_BIT == 0).collect();
        EffectRow { concrete: resolved.concrete, vars }
    }

    fn canonical_rigid_row(concrete: EffectSet, mut rigid: Vec<EffectVarId>) -> EffectRow {
        rigid.sort_unstable_by_key(|v| v.0);
        rigid.dedup();
        EffectRow { concrete, vars: rigid }
    }

    fn effect_mismatch_err(
        ta: &Type,
        tb: &Type,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Diagnostic {
        Diagnostic::error(format!(
            "type mismatch: expected `{}`, found `{}` (effect mismatch)",
            ta.format(syms, defs),
            tb.format(syms, defs),
        ))
        .with_code("E0220")
        .with_span(span, "")
    }

    fn row_fits_fixed(concrete: EffectSet, rigid: &[EffectVarId], fixed: &EffectRow) -> bool {
        concrete.is_subeffect_of(fixed.concrete)
            && rigid.iter().all(|rv| fixed.vars.contains(rv))
    }

    fn intersect_rows(a: &EffectRow, b: &EffectRow) -> EffectRow {
        let concrete = a.concrete.intersection(b.concrete);
        let vars: Vec<EffectVarId> = a
            .vars
            .iter()
            .copied()
            .filter(|v| b.vars.contains(v))
            .collect();
        Self::canonical_rigid_row(concrete, vars)
    }

    fn effective_var_upper(&self, idx: usize) -> Option<EffectRow> {
        match self.effect_vars.get(idx) {
            Some(EffectVarState::Bound { fixed: Some(f), upper: Some(u), .. }) => {
                Some(Self::intersect_rows(f, u))
            }
            Some(EffectVarState::Bound { fixed: Some(f), upper: None, .. }) => Some(f.clone()),
            Some(EffectVarState::Bound { fixed: None, upper: Some(u), .. }) => Some(u.clone()),
            _ => None,
        }
    }

    fn row_bounds(&mut self, row: &EffectRow) -> (EffectRow, Option<EffectRow>, Vec<EffectVarId>) {
        let resolved = self.resolve_effect_row(row);
        let unify_vars: Vec<EffectVarId> = resolved
            .vars
            .iter()
            .copied()
            .filter(|v| v.0 & UNIFY_EFF_BIT != 0)
            .collect();
        let rigid_vars: Vec<EffectVarId> = resolved
            .vars
            .iter()
            .copied()
            .filter(|v| v.0 & UNIFY_EFF_BIT == 0)
            .collect();
        let min_row = Self::canonical_rigid_row(resolved.concrete, rigid_vars);
        let mut max_concrete = min_row.concrete;
        let mut max_rigids = min_row.vars.clone();
        let mut bounded = true;
        for &u in &unify_vars {
            let root = self.effect_var_root(u);
            let idx = (root.0 & !UNIFY_EFF_BIT) as usize;
            if let Some(up) = self.effective_var_upper(idx) {
                max_concrete = max_concrete.union(up.concrete);
                for rv in up.vars {
                    if !max_rigids.contains(&rv) {
                        max_rigids.push(rv);
                    }
                }
            } else {
                bounded = false;
                break;
            }
        }
        let max_row = bounded.then(|| Self::canonical_rigid_row(max_concrete, max_rigids));
        (min_row, max_row, unify_vars)
    }

    fn tighten_var_upper(
        &mut self,
        u: EffectVarId,
        bound: &EffectRow,
        ta: &Type,
        tb: &Type,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Result<bool, Diagnostic> {
        let root = self.effect_var_root(u);
        let idx = (root.0 & !UNIFY_EFF_BIT) as usize;
        let Some(EffectVarState::Bound {
            lower,
            rigid_vars,
            fixed,
            upper,
            upper_vars,
            lower_vars,
        }) = self.effect_vars.get(idx).cloned()
        else {
            return Ok(false);
        };
        let new_upper = match upper {
            Some(ref cur) => Self::intersect_rows(cur, bound),
            None => bound.clone(),
        };
        if !Self::row_fits_fixed(lower, &rigid_vars, &new_upper) {
            return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
        }
        if let Some(ref f) = fixed {
            if !Self::row_fits_fixed(f.concrete, &f.vars, &new_upper) {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
        }
        let mut changed = upper.as_ref() != Some(&new_upper);
        let canon_lower = Self::canonical_rigid_row(lower, rigid_vars.clone());
        let new_fixed = if fixed.is_none() && canon_lower == new_upper {
            changed = true;
            Some(new_upper.clone())
        } else {
            fixed
        };
        if changed {
            self.effect_vars[idx] = EffectVarState::Bound {
                lower,
                rigid_vars,
                fixed: new_fixed,
                upper: Some(new_upper),
                upper_vars,
                lower_vars,
            };
        }
        Ok(changed)
    }

    fn add_subeffect_edge(&mut self, sub: EffectVarId, sup: EffectVarId) -> bool {
        let r_sub = self.effect_var_root(sub);
        let r_sup = self.effect_var_root(sup);
        if r_sub == r_sup {
            return false;
        }
        let i_sub = (r_sub.0 & !UNIFY_EFF_BIT) as usize;
        let i_sup = (r_sup.0 & !UNIFY_EFF_BIT) as usize;
        let mut changed = false;
        if let Some(EffectVarState::Bound { upper_vars, .. }) = self.effect_vars.get_mut(i_sub) {
            if !upper_vars.contains(&r_sup) {
                upper_vars.push(r_sup);
                changed = true;
            }
        }
        if let Some(EffectVarState::Bound { lower_vars, .. }) = self.effect_vars.get_mut(i_sup) {
            if !lower_vars.contains(&r_sub) {
                lower_vars.push(r_sub);
                changed = true;
            }
        }
        changed
    }

    fn can_var_carry_effect(&mut self, u: EffectVarId, eff: flisp_common::Effect) -> bool {
        let root = self.effect_var_root(u);
        let mut stack = vec![root];
        let mut visited = Vec::new();
        while let Some(cur) = stack.pop() {
            let cur = self.effect_var_root(cur);
            if visited.contains(&cur) {
                continue;
            }
            visited.push(cur);
            let idx = (cur.0 & !UNIFY_EFF_BIT) as usize;
            match self.effect_vars.get(idx).cloned() {
                Some(EffectVarState::Bound { fixed: Some(f), upper_vars, .. }) => {
                    if !f.concrete.contains(eff) {
                        return false;
                    }
                    // A fixed variable cannot grow; if it does not already carry `eff` at `root`, reject.
                    if cur == root {
                        return false;
                    }
                    stack.extend(upper_vars);
                }
                Some(EffectVarState::Bound { upper: Some(up), upper_vars, .. }) => {
                    if !up.concrete.contains(eff) {
                        return false;
                    }
                    stack.extend(upper_vars);
                }
                Some(EffectVarState::Bound { upper_vars, .. }) => {
                    stack.extend(upper_vars);
                }
                _ => return false,
            }
        }
        true
    }

    fn can_var_carry_rigid(&mut self, u: EffectVarId, rv: EffectVarId) -> bool {
        let root = self.effect_var_root(u);
        let mut stack = vec![root];
        let mut visited = Vec::new();
        while let Some(cur) = stack.pop() {
            let cur = self.effect_var_root(cur);
            if visited.contains(&cur) {
                continue;
            }
            visited.push(cur);
            let idx = (cur.0 & !UNIFY_EFF_BIT) as usize;
            match self.effect_vars.get(idx).cloned() {
                Some(EffectVarState::Bound { fixed: Some(f), upper_vars, .. }) => {
                    if !f.vars.contains(&rv) || cur == root {
                        return false;
                    }
                    stack.extend(upper_vars);
                }
                Some(EffectVarState::Bound { upper: Some(up), upper_vars, .. }) => {
                    if !up.vars.contains(&rv) {
                        return false;
                    }
                    stack.extend(upper_vars);
                }
                Some(EffectVarState::Bound { upper_vars, .. }) => {
                    stack.extend(upper_vars);
                }
                _ => return false,
            }
        }
        true
    }

    fn propagate_directed_sub(
        &mut self,
        sub: &EffectRow,
        sup: &EffectRow,
        ta: &Type,
        tb: &Type,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Result<bool, Diagnostic> {
        const ALL_EFFECTS: [(flisp_common::Effect, EffectSet); 7] = [
            (flisp_common::Effect::Alloc, EffectSet::ALLOC),
            (flisp_common::Effect::Read, EffectSet::READ),
            (flisp_common::Effect::Write, EffectSet::WRITE),
            (flisp_common::Effect::Raise, EffectSet::RAISE),
            (flisp_common::Effect::Io, EffectSet::IO),
            (flisp_common::Effect::Capture, EffectSet::CAPTURE),
            (flisp_common::Effect::Suspend, EffectSet::SUSPEND),
        ];
        let mut changed = false;
        let (min_sub, _, vars_sub) = self.row_bounds(sub);
        let (min_sup, max_sup, vars_sup) = self.row_bounds(sup);
        if let Some(ref ms) = max_sup {
            if !Self::row_fits_fixed(min_sub.concrete, &min_sub.vars, ms) {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
            for &u in &vars_sub {
                changed |= self.tighten_var_upper(u, ms, ta, tb, span, syms, defs)?;
            }
        }
        let missing_c = min_sub.concrete.without(min_sup.concrete);
        for (eff, single) in ALL_EFFECTS {
            if !missing_c.contains(eff) {
                continue;
            }
            let mut candidates: Vec<EffectVarId> = Vec::new();
            for &u in &vars_sup {
                let root = self.effect_var_root(u);
                if candidates.contains(&root) {
                    continue;
                }
                if self.can_var_carry_effect(root, eff) {
                    candidates.push(root);
                }
            }
            if candidates.is_empty() {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
            if candidates.len() == 1 {
                let idx = (candidates[0].0 & !UNIFY_EFF_BIT) as usize;
                if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) =
                    self.effect_vars.get_mut(idx)
                {
                    if !lower.contains(eff) {
                        *lower = lower.union(single);
                        if let Some(ref u) = *upper {
                            if !Self::row_fits_fixed(*lower, rigid_vars, u) {
                                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                            }
                            if fixed.is_none()
                                && Self::canonical_rigid_row(*lower, rigid_vars.clone()) == *u
                            {
                                *fixed = Some(u.clone());
                            }
                        }
                        changed = true;
                    }
                }
            }
        }
        for &rv in &min_sub.vars {
            if min_sup.vars.contains(&rv) {
                continue;
            }
            let mut candidates: Vec<EffectVarId> = Vec::new();
            for &u in &vars_sup {
                let root = self.effect_var_root(u);
                if candidates.contains(&root) {
                    continue;
                }
                if self.can_var_carry_rigid(root, rv) {
                    candidates.push(root);
                }
            }
            if candidates.is_empty() {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
            if candidates.len() == 1 {
                let idx = (candidates[0].0 & !UNIFY_EFF_BIT) as usize;
                if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) =
                    self.effect_vars.get_mut(idx)
                {
                    if !rigid_vars.contains(&rv) {
                        rigid_vars.push(rv);
                        if let Some(ref u) = *upper {
                            if !Self::row_fits_fixed(*lower, rigid_vars, u) {
                                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                            }
                            if fixed.is_none()
                                && Self::canonical_rigid_row(*lower, rigid_vars.clone()) == *u
                            {
                                *fixed = Some(u.clone());
                            }
                        }
                        changed = true;
                    }
                }
            }
        }
        Ok(changed)
    }

    fn propagate_effect_constraints(
        &mut self,
        ta: &Type,
        tb: &Type,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Result<(), Diagnostic> {
        loop {
            let mut changed = false;
            // 1. Directional Simple-sub edge propagation (`sub <= sup`):
            //    lower bounds flow forward (`sub -> sup`), upper bounds flow backward (`sup -> sub`).
            let n = self.effect_vars.len();
            for i in 0..n {
                let u = EffectVarId((i as u32) | UNIFY_EFF_BIT);
                let root_u = self.effect_var_root(u);
                if root_u != u {
                    continue;
                }
                let Some(EffectVarState::Bound {
                    lower: u_lower,
                    rigid_vars: u_rigids,
                    fixed: u_fixed,
                    upper_vars,
                    ..
                }) = self.effect_vars.get(i).cloned()
                else {
                    continue;
                };
                if upper_vars.is_empty() {
                    continue;
                }
                let (src_c, src_r) = match u_fixed {
                    Some(ref f) => (u_lower.union(f.concrete), {
                        let mut r = u_rigids.clone();
                        for &rv in &f.vars {
                            if !r.contains(&rv) {
                                r.push(rv);
                            }
                        }
                        r
                    }),
                    None => (u_lower, u_rigids),
                };
                for v in upper_vars {
                    let root_v = self.effect_var_root(v);
                    if root_v == root_u {
                        continue;
                    }
                    let v_idx = (root_v.0 & !UNIFY_EFF_BIT) as usize;
                    if let Some(EffectVarState::Bound {
                        lower: v_lower,
                        rigid_vars: v_rigids,
                        fixed: v_fixed,
                        upper: v_upper,
                        ..
                    }) = self.effect_vars.get_mut(v_idx)
                    {
                        let next_lower = v_lower.union(src_c);
                        let mut next_rigids = v_rigids.clone();
                        for &rv in &src_r {
                            if !next_rigids.contains(&rv) {
                                next_rigids.push(rv);
                            }
                        }
                        if let Some(ref f) = *v_fixed {
                            if !Self::row_fits_fixed(next_lower, &next_rigids, f) {
                                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                            }
                        }
                        if let Some(ref up) = *v_upper {
                            if !Self::row_fits_fixed(next_lower, &next_rigids, up) {
                                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                            }
                        }
                        if next_lower != *v_lower || next_rigids.len() != v_rigids.len() {
                            *v_lower = next_lower;
                            *v_rigids = next_rigids;
                            if let Some(ref up) = *v_upper {
                                if v_fixed.is_none()
                                    && Self::canonical_rigid_row(*v_lower, v_rigids.clone()) == *up
                                {
                                    *v_fixed = Some(up.clone());
                                }
                            }
                            changed = true;
                        }
                    }
                    if let Some(v_up) = self.effective_var_upper(v_idx) {
                        changed |= self.tighten_var_upper(root_u, &v_up, ta, tb, span, syms, defs)?;
                    }
                }
            }
            // 2. Multi-var equation & inequality propagation (`Eq` and `Sub`).
            let constraints = self.effect_constraints.clone();
            for c in constraints {
                match c {
                    EffectConstraint::Eq(lhs, rhs) => {
                        changed |= self.propagate_directed_sub(&lhs, &rhs, ta, tb, span, syms, defs)?;
                        changed |= self.propagate_directed_sub(&rhs, &lhs, ta, tb, span, syms, defs)?;
                    }
                    EffectConstraint::Sub(sub, sup) => {
                        changed |= self.propagate_directed_sub(&sub, &sup, ta, tb, span, syms, defs)?;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Ok(())
    }

    /// Resolve any remaining satisfiable multi-variable effect equations/inequalities before
    /// finalization (e.g., `{?e1, ?e2} = {Io}` -> assign `Io` to the lowest-ID admissible var).
    pub fn solve_remaining_effect_constraints(&mut self) {
        if self.effect_constraints.is_empty() {
            return;
        }
        const ALL_EFFECTS: [(flisp_common::Effect, EffectSet); 7] = [
            (flisp_common::Effect::Alloc, EffectSet::ALLOC),
            (flisp_common::Effect::Read, EffectSet::READ),
            (flisp_common::Effect::Write, EffectSet::WRITE),
            (flisp_common::Effect::Raise, EffectSet::RAISE),
            (flisp_common::Effect::Io, EffectSet::IO),
            (flisp_common::Effect::Capture, EffectSet::CAPTURE),
            (flisp_common::Effect::Suspend, EffectSet::SUSPEND),
        ];
        let dummy = Type::Unit;
        let empty_syms = SymbolInterner::new();
        loop {
            let _ = self.propagate_effect_constraints(
                &dummy,
                &dummy,
                Span::DUMMY,
                &empty_syms,
                &[],
            );
            let mut assigned = false;
            let constraints = self.effect_constraints.clone();
            'outer: for c in constraints {
                let pairs: Vec<(EffectRow, EffectRow)> = match c {
                    EffectConstraint::Eq(a, b) => vec![(a.clone(), b.clone()), (b, a)],
                    EffectConstraint::Sub(sub, sup) => vec![(sub, sup)],
                };
                for (sub, sup) in pairs {
                    let (min_sub, _, _) = self.row_bounds(&sub);
                    let (min_sup, _, vars_sup) = self.row_bounds(&sup);
                    let missing_c = min_sub.concrete.without(min_sup.concrete);
                    for (eff, single) in ALL_EFFECTS {
                        if !missing_c.contains(eff) {
                            continue;
                        }
                        let mut best: Option<EffectVarId> = None;
                        for &u in &vars_sup {
                            let root = self.effect_var_root(u);
                            if self.can_var_carry_effect(root, eff)
                                && best.is_none_or(|b| root.0 < b.0)
                            {
                                best = Some(root);
                            }
                        }
                        if let Some(pick) = best {
                            let idx = (pick.0 & !UNIFY_EFF_BIT) as usize;
                            if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) =
                                self.effect_vars.get_mut(idx)
                            {
                                *lower = lower.union(single);
                                if let Some(ref u) = *upper {
                                    if fixed.is_none()
                                        && Self::canonical_rigid_row(*lower, rigid_vars.clone()) == *u
                                    {
                                        *fixed = Some(u.clone());
                                    }
                                }
                                assigned = true;
                                break 'outer;
                            }
                        }
                    }
                    for &rv in &min_sub.vars {
                        if min_sup.vars.contains(&rv) {
                            continue;
                        }
                        let mut best: Option<EffectVarId> = None;
                        for &u in &vars_sup {
                            let root = self.effect_var_root(u);
                            if self.can_var_carry_rigid(root, rv)
                                && best.is_none_or(|b| root.0 < b.0)
                            {
                                best = Some(root);
                            }
                        }
                        if let Some(pick) = best {
                            let idx = (pick.0 & !UNIFY_EFF_BIT) as usize;
                            if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) =
                                self.effect_vars.get_mut(idx)
                            {
                                if !rigid_vars.contains(&rv) {
                                    rigid_vars.push(rv);
                                    if let Some(ref u) = *upper {
                                        if fixed.is_none()
                                            && Self::canonical_rigid_row(*lower, rigid_vars.clone()) == *u
                                        {
                                            *fixed = Some(u.clone());
                                        }
                                    }
                                    assigned = true;
                                    break 'outer;
                                }
                            }
                        }
                    }
                }
            }
            if !assigned {
                break;
            }
        }
    }

    fn unify_effect_rows_checked(
        &mut self,
        a: &EffectRow,
        b: &EffectRow,
        mode: UnifyMode,
        span: Span,
        ta: &Type,
        tb: &Type,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Result<(), Diagnostic> {
        let ra = self.resolve_effect_row(a);
        let rb = self.resolve_effect_row(b);
        let merged_concrete = ra.concrete.union(rb.concrete);
        let unify_vars_a: Vec<EffectVarId> = ra.vars.iter().copied().filter(|v| v.0 & UNIFY_EFF_BIT != 0).collect();
        let unify_vars_b: Vec<EffectVarId> = rb.vars.iter().copied().filter(|v| v.0 & UNIFY_EFF_BIT != 0).collect();
        let rigid_vars_a: Vec<EffectVarId> = ra.vars.iter().copied().filter(|v| v.0 & UNIFY_EFF_BIT == 0).collect();
        let rigid_vars_b: Vec<EffectVarId> = rb.vars.iter().copied().filter(|v| v.0 & UNIFY_EFF_BIT == 0).collect();
        let canon_a = Self::canonical_rigid_row(ra.concrete, rigid_vars_a.clone());
        let canon_b = Self::canonical_rigid_row(rb.concrete, rigid_vars_b.clone());

        if mode == UnifyMode::Identity && unify_vars_a.is_empty() && unify_vars_b.is_empty() {
            if canon_a != canon_b {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
            return Ok(());
        }

        // Directional Simple-sub expression subeffecting: `actual (b) <= expected (a)`.
        if mode == UnifyMode::Expression {
            if unify_vars_a.is_empty() && unify_vars_b.is_empty() {
                return Ok(());
            }
            if unify_vars_a.is_empty() {
                // Concrete/rigid expected row `canon_a` bounds every actual effect var `u <= canon_a`.
                if !Self::row_fits_fixed(rb.concrete, &rigid_vars_b, &canon_a) {
                    return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                }
                for &u in &unify_vars_b {
                    self.tighten_var_upper(u, &canon_a, ta, tb, span, syms, defs)?;
                }
                self.effect_constraints.push(EffectConstraint::Sub(rb, ra));
                return self.propagate_effect_constraints(ta, tb, span, syms, defs);
            }
            if unify_vars_a.len() == 1 {
                let r_sup = self.effect_var_root(unify_vars_a[0]);
                // `(rb.concrete | rigid_vars_b | unify_vars_b...) <= (ra.concrete | rigid_vars_a | r_sup)`
                let res_c = rb.concrete.without(ra.concrete);
                let res_r: Vec<EffectVarId> = rigid_vars_b
                    .iter()
                    .copied()
                    .filter(|rv| !rigid_vars_a.contains(rv))
                    .collect();
                let i_sup = (r_sup.0 & !UNIFY_EFF_BIT) as usize;
                if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) =
                    self.effect_vars.get_mut(i_sup)
                {
                    let next_lower = lower.union(res_c);
                    let mut next_rigids = rigid_vars.clone();
                    for &rv in &res_r {
                        if !next_rigids.contains(&rv) {
                            next_rigids.push(rv);
                        }
                    }
                    if let Some(ref f) = *fixed {
                        if !Self::row_fits_fixed(next_lower, &next_rigids, f) {
                            return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                        }
                    }
                    if let Some(ref up) = *upper {
                        if !Self::row_fits_fixed(next_lower, &next_rigids, up) {
                            return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                        }
                    }
                    *lower = next_lower;
                    *rigid_vars = next_rigids;
                }
                if ra.concrete.is_pure() && rigid_vars_a.is_empty() {
                    // Exact one-way Simple-sub edges `u_sub <= r_sup` (never symmetric!).
                    for &u_sub in &unify_vars_b {
                        self.add_subeffect_edge(u_sub, r_sup);
                    }
                } else {
                    self.effect_constraints.push(EffectConstraint::Sub(rb, ra));
                }
                return self.propagate_effect_constraints(ta, tb, span, syms, defs);
            }
            // Multi-var expected row (`unify_vars_a.len() > 1`): record directional inequality
            // and let unit propagation + admissibility filtering assign effects without over-constraining.
            self.effect_constraints.push(EffectConstraint::Sub(rb, ra));
            return self.propagate_effect_constraints(ta, tb, span, syms, defs);
        }

        // UnifyMode::Identity (`ra == rb`).
        let mut merged_rigid = rigid_vars_a.clone();
        for &rv in &rigid_vars_b {
            if !merged_rigid.contains(&rv) {
                merged_rigid.push(rv);
            }
        }

        let is_multi_var = unify_vars_a.len() > 1 || unify_vars_b.len() > 1;
        if is_multi_var
            || (!unify_vars_a.is_empty() && (!ra.concrete.is_pure() || !rigid_vars_a.is_empty()))
            || (!unify_vars_b.is_empty() && (!rb.concrete.is_pure() || !rigid_vars_b.is_empty()))
        {
            self.effect_constraints.push(EffectConstraint::Eq(ra.clone(), rb.clone()));
            return self.propagate_effect_constraints(ta, tb, span, syms, defs);
        }

        // Single-var `Identity` fast path: validate fixed/upper constraints before mutating state.
        let mut combined_fixed: Option<EffectRow> = None;
        let mut combined_upper: Option<EffectRow> = None;
        if unify_vars_a.is_empty() {
            if !Self::row_fits_fixed(rb.concrete, &rigid_vars_b, &canon_a) {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
            combined_fixed = Some(canon_a.clone());
            combined_upper = Some(canon_a.clone());
        } else if unify_vars_b.is_empty() {
            if !Self::row_fits_fixed(ra.concrete, &rigid_vars_a, &canon_b) {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
            combined_fixed = Some(canon_b.clone());
            combined_upper = Some(canon_b.clone());
        }

        for &u in unify_vars_a.iter().chain(unify_vars_b.iter()) {
            let root = self.effect_var_root(u);
            let idx = (root.0 & !UNIFY_EFF_BIT) as usize;
            if let Some(EffectVarState::Bound { fixed, upper, .. }) = self.effect_vars.get(idx).cloned() {
                if let Some(existing) = fixed {
                    if let Some(ref target) = combined_fixed {
                        if existing != *target {
                            return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                        }
                    } else {
                        combined_fixed = Some(existing.clone());
                    }
                    combined_upper = Some(match combined_upper {
                        Some(ref cur) => Self::intersect_rows(cur, &existing),
                        None => existing,
                    });
                }
                if let Some(up) = upper {
                    combined_upper = Some(match combined_upper {
                        Some(ref cur) => Self::intersect_rows(cur, &up),
                        None => up,
                    });
                }
            }
        }

        if let Some(ref f) = combined_fixed {
            if !Self::row_fits_fixed(merged_concrete, &merged_rigid, f) {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
        }
        if let Some(ref u) = combined_upper {
            if !Self::row_fits_fixed(merged_concrete, &merged_rigid, u) {
                return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
            }
            if let Some(ref f) = combined_fixed {
                if !Self::row_fits_fixed(f.concrete, &f.vars, u) {
                    return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                }
            }
        }

        for &u in &unify_vars_a {
            let root = self.effect_var_root(u);
            let idx = (root.0 & !UNIFY_EFF_BIT) as usize;
            if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) = self.effect_vars.get_mut(idx) {
                let next_lower = lower.union(rb.concrete);
                let mut next_rigids = rigid_vars.clone();
                for &rv in &rigid_vars_b {
                    if !next_rigids.contains(&rv) {
                        next_rigids.push(rv);
                    }
                }
                if let Some(ref f) = combined_fixed {
                    if !Self::row_fits_fixed(next_lower, &next_rigids, f) {
                        return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                    }
                    *fixed = Some(f.clone());
                }
                if let Some(ref up) = combined_upper {
                    if !Self::row_fits_fixed(next_lower, &next_rigids, up) {
                        return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                    }
                    *upper = Some(match upper {
                        Some(cur) => Self::intersect_rows(cur, up),
                        None => up.clone(),
                    });
                }
                *lower = next_lower;
                *rigid_vars = next_rigids;
            }
        }
        for &u in &unify_vars_b {
            let root = self.effect_var_root(u);
            let idx = (root.0 & !UNIFY_EFF_BIT) as usize;
            if let Some(EffectVarState::Bound { lower, rigid_vars, fixed, upper, .. }) = self.effect_vars.get_mut(idx) {
                let next_lower = lower.union(ra.concrete);
                let mut next_rigids = rigid_vars.clone();
                for &rv in &rigid_vars_a {
                    if !next_rigids.contains(&rv) {
                        next_rigids.push(rv);
                    }
                }
                if let Some(ref f) = combined_fixed {
                    if !Self::row_fits_fixed(next_lower, &next_rigids, f) {
                        return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                    }
                    *fixed = Some(f.clone());
                }
                if let Some(ref up) = combined_upper {
                    if !Self::row_fits_fixed(next_lower, &next_rigids, up) {
                        return Err(Self::effect_mismatch_err(ta, tb, span, syms, defs));
                    }
                    *upper = Some(match upper {
                        Some(cur) => Self::intersect_rows(cur, up),
                        None => up.clone(),
                    });
                }
                *lower = next_lower;
                *rigid_vars = next_rigids;
            }
        }
        if unify_vars_a.len() == 1 && unify_vars_b.len() == 1 {
            let r1 = self.effect_var_root(unify_vars_a[0]);
            let r2 = self.effect_var_root(unify_vars_b[0]);
            if r1 != r2 {
                let i1 = (r1.0 & !UNIFY_EFF_BIT) as usize;
                let i2 = (r2.0 & !UNIFY_EFF_BIT) as usize;
                let (mut uv, mut lv) = match self.effect_vars.get(i2) {
                    Some(EffectVarState::Bound { upper_vars, lower_vars, .. }) => {
                        (upper_vars.clone(), lower_vars.clone())
                    }
                    _ => (Vec::new(), Vec::new()),
                };
                if let Some(EffectVarState::Bound { upper_vars, lower_vars, .. }) =
                    self.effect_vars.get(i1).cloned()
                {
                    for v in upper_vars {
                        if v != r2 && v != r1 && !uv.contains(&v) {
                            uv.push(v);
                        }
                    }
                    for v in lower_vars {
                        if v != r2 && v != r1 && !lv.contains(&v) {
                            lv.push(v);
                        }
                    }
                }
                self.effect_vars[i2] = EffectVarState::Bound {
                    lower: merged_concrete,
                    rigid_vars: merged_rigid,
                    fixed: combined_fixed,
                    upper: combined_upper,
                    upper_vars: uv,
                    lower_vars: lv,
                };
                self.effect_vars[i1] = EffectVarState::Link(r2);
            }
        }
        if !unify_vars_a.is_empty() || !unify_vars_b.is_empty() {
            self.effect_constraints.push(EffectConstraint::Eq(ra, rb));
        }
        self.propagate_effect_constraints(ta, tb, span, syms, defs)?;
        Ok(())
    }

    fn instantiate_effect_vars_in(
        &mut self,
        ty: &Type,
        only: Option<&[EffectVarId]>,
        eff_map: &mut HashMap<EffectVarId, EffectVarId>,
    ) -> Type {
        match ty {
            Type::Cell(a) => Type::Cell(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::Buffer(a) => Type::Buffer(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(self.instantiate_effect_vars_in(elem, only, eff_map)), len: *len },
            Type::Slice(a) => Type::Slice(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::ReadSlice(a) => Type::ReadSlice(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::FrozenBuffer(a) => Type::FrozenBuffer(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::ScratchSlice { region, elem } => Type::ScratchSlice { region: *region, elem: Box::new(self.instantiate_effect_vars_in(elem, only, eff_map)) },
            Type::Continuation(a) => Type::Continuation(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::Channel(a) => Type::Channel(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::Task(a) => Type::Task(Box::new(self.instantiate_effect_vars_in(a, only, eff_map))),
            Type::Named { def, args } => Type::Named {
                def: *def,
                args: args.iter().map(|a| self.instantiate_effect_vars_in(a, only, eff_map)).collect(),
            },
            Type::Fn { params, arity, rest, ret, effects } => {
                let new_vars = effects.vars.iter().map(|&v| {
                    if v.0 & UNIFY_EFF_BIT != 0 {
                        v
                    } else if only.is_none_or(|allowed| allowed.contains(&v)) {
                        *eff_map.entry(v).or_insert_with(|| self.fresh_effect_var())
                    } else {
                        v
                    }
                }).collect();
                Type::Fn {
                    params: params.iter().map(|p| self.instantiate_effect_vars_in(p, only, eff_map)).collect(),
                    arity: arity.clone(),
                    rest: rest.as_ref().map(|r| Box::new(self.instantiate_effect_vars_in(r, only, eff_map))),
                    ret: Box::new(self.instantiate_effect_vars_in(ret, only, eff_map)),
                    effects: EffectRow { concrete: effects.concrete, vars: new_vars },
                }
            }
            other => other.clone(),
        }
    }

    pub fn enter_level(&mut self) {
        self.current_level += 1;
    }

    pub fn exit_level(&mut self) {
        self.current_level = self.current_level.saturating_sub(1);
    }

    pub fn fresh_var(&mut self) -> Type {
        let id = TypeVarId(self.vars.len() as u32);
        self.vars.push(VarState::Unbound {
            level: self.current_level,
        });
        Type::Var(id)
    }

    pub fn fresh_int_lit(&mut self, value: BigInt, span: Span) -> Type {
        let id = TypeVarId(self.vars.len() as u32);
        self.vars.push(VarState::IntLit {
            level: self.current_level,
            bounds: IntegerBounds { min: (value, span), max: None },
        });
        Type::Var(id)
    }

    pub fn fresh_float_lit(&mut self) -> Type {
        let id = TypeVarId(self.vars.len() as u32);
        self.vars.push(VarState::FloatLit {
            level: self.current_level,
        });
        Type::Var(id)
    }

    /// Resolve top-level links with path compression.
    pub fn resolve(&mut self, ty: &Type) -> Type {
        match ty {
            Type::Var(id) => match &self.vars[id.0 as usize] {
                VarState::Link(next) => {
                    let next = next.clone();
                    let root = self.resolve(&next);
                    self.vars[id.0 as usize] = VarState::Link(root.clone());
                    root
                }
                _ => Type::Var(*id),
            },
            other => other.clone(),
        }
    }

    /// Deeply follow `Type::Var` links and effect-row links without defaulting numeric
    /// literals or stripping live unification effect variables.
    pub fn resolve_links_only(&mut self, ty: &Type) -> Type {
        let t = self.resolve(ty);
        match t {
            Type::Cell(a) => Type::Cell(Box::new(self.resolve_links_only(&a))),
            Type::Buffer(a) => Type::Buffer(Box::new(self.resolve_links_only(&a))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(self.resolve_links_only(&elem)), len },
            Type::Slice(a) => Type::Slice(Box::new(self.resolve_links_only(&a))),
            Type::ReadSlice(a) => Type::ReadSlice(Box::new(self.resolve_links_only(&a))),
            Type::FrozenBuffer(a) => Type::FrozenBuffer(Box::new(self.resolve_links_only(&a))),
            Type::ScratchSlice { region, elem } => Type::ScratchSlice {
                region,
                elem: Box::new(self.resolve_links_only(&elem)),
            },
            Type::Continuation(a) => Type::Continuation(Box::new(self.resolve_links_only(&a))),
            Type::Channel(a) => Type::Channel(Box::new(self.resolve_links_only(&a))),
            Type::Task(a) => Type::Task(Box::new(self.resolve_links_only(&a))),
            Type::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
            } => Type::Fn {
                params: params.iter().map(|p| self.resolve_links_only(p)).collect(),
                arity,
                rest: rest.as_ref().map(|r| Box::new(self.resolve_links_only(r))),
                ret: Box::new(self.resolve_links_only(&ret)),
                effects: self.resolve_effect_row(&effects),
            },
            Type::Named { def, args } => Type::Named {
                def,
                args: args.iter().map(|a| self.resolve_links_only(a)).collect(),
            },
            other => other,
        }
    }

    /// Deeply resolve all type variables, defaulting unconstrained numeric literals
    /// to `I64` / `F64` per Section 3.1.
    pub fn finalize(&mut self, ty: &Type) -> Type {
        let t = self.resolve(ty);
        match t {
            Type::Var(id) => match &self.vars[id.0 as usize] {
                VarState::IntLit { bounds, .. } => {
                    if let Err(error) = bounds.check(IntWidth::I64) {
                        self.literal_errors.push(error);
                    }
                    let concrete = Type::Int(IntWidth::I64);
                    self.vars[id.0 as usize] = VarState::Link(concrete.clone());
                    concrete
                }
                VarState::FloatLit { .. } => {
                    let concrete = Type::Float(FloatWidth::F64);
                    self.vars[id.0 as usize] = VarState::Link(concrete.clone());
                    concrete
                }
                VarState::Link(_) => unreachable!("resolve returns a root"),
                VarState::Unbound { .. } => Type::Var(id),
            },
            Type::Cell(a) => Type::Cell(Box::new(self.finalize(&a))),
            Type::Buffer(a) => Type::Buffer(Box::new(self.finalize(&a))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(self.finalize(&elem)), len },
            Type::Slice(a) => Type::Slice(Box::new(self.finalize(&a))),
            Type::ReadSlice(a) => Type::ReadSlice(Box::new(self.finalize(&a))),
            Type::FrozenBuffer(a) => Type::FrozenBuffer(Box::new(self.finalize(&a))),
            Type::ScratchSlice { region, elem } => Type::ScratchSlice {
                region,
                elem: Box::new(self.finalize(&elem)),
            },
            Type::Continuation(a) => Type::Continuation(Box::new(self.finalize(&a))),
            Type::Channel(a) => Type::Channel(Box::new(self.finalize(&a))),
            Type::Task(a) => Type::Task(Box::new(self.finalize(&a))),
            Type::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
            } => Type::Fn {
                params: params.iter().map(|p| self.finalize(p)).collect(),
                arity,
                rest: rest.as_ref().map(|r| Box::new(self.finalize(r))),
                ret: Box::new(self.finalize(&ret)),
                effects: self.finalize_effect_row(&effects),
            },
            Type::Named { def, args } => Type::Named {
                def,
                args: args.iter().map(|a| self.finalize(a)).collect(),
            },
            other => other,
        }
    }

    pub(crate) fn drain_literal_errors(&mut self) -> impl Iterator<Item = Diagnostic> + '_ {
        self.literal_errors.drain(..)
    }

    /// Keep an unresolved qualified use monomorphic until its context determines its type.
    pub(crate) fn keep_monomorphic(&mut self, ty: &Type) {
        self.occurs_and_adjust(None, self.current_level, ty);
    }

    /// Occurs check + level adjustment to prevent infinite types and level escape.
    fn occurs_and_adjust(&mut self, var: Option<TypeVarId>, level: u32, ty: &Type) -> bool {
        let t = self.resolve(ty);
        match t {
            Type::Var(other) => {
                if Some(other) == var {
                    return true;
                }
                match &mut self.vars[other.0 as usize] {
                    VarState::Unbound { level: l }
                    | VarState::IntLit { level: l, .. }
                    | VarState::FloatLit { level: l } => {
                        if *l > level {
                            *l = level;
                        }
                    }
                    VarState::Link(_) => {}
                }
                false
            }
            Type::Cell(a)
            | Type::Buffer(a)
            | Type::Array { elem: a, .. }
            | Type::Slice(a)
            | Type::ReadSlice(a)
            | Type::FrozenBuffer(a)
            | Type::Continuation(a)
            | Type::Channel(a)
            | Type::Task(a) => self.occurs_and_adjust(var, level, &a),
            Type::ScratchSlice { elem, .. } => self.occurs_and_adjust(var, level, &elem),
            Type::Fn { params, rest, ret, .. } => {
                params.iter().any(|p| self.occurs_and_adjust(var, level, p))
                    || rest
                        .as_ref()
                        .map(|r| self.occurs_and_adjust(var, level, r))
                        .unwrap_or(false)
                    || self.occurs_and_adjust(var, level, &ret)
            }
            Type::Named { args, .. } => {
                args.iter().any(|a| self.occurs_and_adjust(var, level, a))
            }
            _ => false,
        }
    }

    pub fn unify(
        &mut self,
        a: &Type,
        b: &Type,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Result<(), Diagnostic> {
        self.unify_inner(a, b, span, syms, defs, UnifyMode::Expression)
    }

    pub(crate) fn patterns_overlap(
        &mut self,
        a: &Type,
        a_params: usize,
        b: &Type,
        b_params: usize,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> bool {
        let (a, _) = self.instantiate_with_args(a, 0..a_params as u32, &EffectInstantiation::All);
        let (b, _) = self.instantiate_with_args(b, 0..b_params as u32, &EffectInstantiation::All);
        let overlaps = self.unify_inner(&a, &b, span, syms, defs, UnifyMode::Identity).is_ok();
        self.vars.clear();
        self.effect_vars.clear();
        self.effect_constraints.clear();
        overlaps
    }

    fn unify_inner(
        &mut self,
        a: &Type,
        b: &Type,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
        mode: UnifyMode,
    ) -> Result<(), Diagnostic> {
        let ta = self.resolve(a);
        let tb = self.resolve(b);
        if ta == tb {
            return Ok(());
        }
        // `Never` (bottom type, e.g. from `raise`) is a subtype of any expected type (`Never <: T`),
        // never a supertype (`T <: Never` is unsound).
        if mode == UnifyMode::Expression && tb == Type::Never {
            return Ok(());
        }

        match (ta.clone(), tb.clone()) {
            (Type::Var(va), other) => self.bind_var(va, other, span, syms, defs),
            (other, Type::Var(vb)) => self.bind_var(vb, other, span, syms, defs),
            (Type::Cell(x), Type::Cell(y))
            | (Type::Buffer(x), Type::Buffer(y))
            | (Type::Slice(x), Type::Slice(y))
            | (Type::ReadSlice(x), Type::ReadSlice(y))
            | (Type::FrozenBuffer(x), Type::FrozenBuffer(y))
            | (Type::Continuation(x), Type::Continuation(y))
            | (Type::Channel(x), Type::Channel(y))
            | (Type::Task(x), Type::Task(y)) => self.unify_inner(&x, &y, span, syms, defs, UnifyMode::Identity),
            (Type::Array { elem: x, len: n }, Type::Array { elem: y, len: m }) if n == m => {
                self.unify_inner(&x, &y, span, syms, defs, UnifyMode::Identity)
            }
            (
                Type::ScratchSlice {
                    region: r1,
                    elem: e1,
                },
                Type::ScratchSlice {
                    region: r2,
                    elem: e2,
                },
            ) => {
                if r1 != r2 {
                    return Err(Diagnostic::error(format!(
                        "scratch region mismatch: `{r1}` cannot unify with `{r2}` (scratch views cannot escape their scope)"
                    ))
                    .with_code("E0210")
                    .with_span(span, ""));
                }
                self.unify_inner(&e1, &e2, span, syms, defs, UnifyMode::Identity)
            }
            (
                Type::Fn {
                    params: p1,
                    arity: a1,
                    rest: rest1,
                    ret: r1,
                    effects: e1,
                },
                Type::Fn {
                    params: p2,
                    arity: a2,
                    rest: rest2,
                    ret: r2,
                    effects: e2,
                },
            ) => {
                if a1 != a2 || p1.len() != p2.len() || rest1.is_some() != rest2.is_some() {
                    return Err(Diagnostic::error(format!(
                        "function arity mismatch: expected `{}`, found `{}`",
                        ta.format(syms, defs), tb.format(syms, defs),
                    ))
                    .with_code("E0202")
                    .with_span(span, ""));
                }
                for (x, y) in p1.iter().zip(p2.iter()) {
                    self.unify_inner(x, y, span, syms, defs, UnifyMode::Identity)?;
                }
                if let (Some(rx), Some(ry)) = (rest1, rest2) {
                    self.unify_inner(&rx, &ry, span, syms, defs, UnifyMode::Identity)?;
                }
                self.unify_inner(&r1, &r2, span, syms, defs, UnifyMode::Identity)?;
                self.unify_effect_rows_checked(&e1, &e2, mode, span, &ta, &tb, syms, defs)
            }
            (
                Type::Named { def: d1, args: a1 },
                Type::Named { def: d2, args: a2 },
            ) if d1 == d2 && a1.len() == a2.len() => {
                for (x, y) in a1.iter().zip(a2.iter()) {
                    self.unify_inner(x, y, span, syms, defs, UnifyMode::Identity)?;
                }
                Ok(())
            }
            _ => Err(Diagnostic::error(format!(
                "type mismatch: expected `{}`, found `{}`",
                ta.format(syms, defs),
                tb.format(syms, defs)
            ))
            .with_code("E0201")
            .with_span(span, "")),
        }
    }

    fn bind_var(
        &mut self,
        var: TypeVarId,
        target: Type,
        span: Span,
        syms: &SymbolInterner,
        defs: &[TypeDef],
    ) -> Result<(), Diagnostic> {
        match &self.vars[var.0 as usize] {
            VarState::Unbound { level } => {
                if self.occurs_and_adjust(Some(var), *level, &target) {
                    return Err(Diagnostic::error("infinite recursive type detected")
                        .with_code("E0203")
                        .with_span(span, ""));
                }
                self.vars[var.0 as usize] = VarState::Link(target);
                Ok(())
            }
            VarState::IntLit { bounds, level } => match &target {
                Type::Int(w) => {
                    bounds.check(*w)?;
                    self.vars[var.0 as usize] = VarState::Link(target);
                    Ok(())
                }
                Type::BigInt => {
                    self.vars[var.0 as usize] = VarState::Link(target);
                    Ok(())
                }
                Type::Var(other) => {
                    match &self.vars[other.0 as usize] {
                        VarState::Unbound { level: peer } => {
                            let new_level = (*level).min(*peer);
                            let VarState::IntLit { level, .. } = &mut self.vars[var.0 as usize] else { unreachable!() };
                            *level = new_level;
                            self.vars[other.0 as usize] = VarState::Link(Type::Var(var));
                            Ok(())
                        }
                        VarState::IntLit { .. } => {
                            let link = VarState::Link(Type::Var(*other));
                            let VarState::IntLit { bounds, level } =
                                std::mem::replace(&mut self.vars[var.0 as usize], link)
                            else { unreachable!() };
                            let VarState::IntLit { level: peer_level, bounds: peer } =
                                &mut self.vars[other.0 as usize]
                            else { unreachable!() };
                            *peer_level = (*peer_level).min(level);
                            peer.merge(bounds);
                            Ok(())
                        }
                        _ => Err(Diagnostic::error(format!(
                            "expected integer type for literal `{}`, found `{}`",
                            bounds.min.0, target.format(syms, defs)
                        ))
                        .with_code("E0201")
                        .with_span(span, "")),
                    }
                }
                _ => Err(Diagnostic::error(format!(
                    "expected integer type for literal `{}`, found `{}`",
                    bounds.min.0, target.format(syms, defs)
                ))
                .with_code("E0201")
                .with_span(span, "")),
            },
            VarState::FloatLit { level } => match &target {
                Type::Float(_) => {
                    self.vars[var.0 as usize] = VarState::Link(target);
                    Ok(())
                }
                Type::Var(other) => match &self.vars[other.0 as usize] {
                    VarState::Unbound { level: ol } => {
                        self.vars[var.0 as usize] = VarState::FloatLit {
                            level: (*level).min(*ol),
                        };
                        self.vars[other.0 as usize] = VarState::Link(Type::Var(var));
                        Ok(())
                    }
                    VarState::FloatLit { level: ol } => {
                        let min_level = (*level).min(*ol);
                        self.vars[other.0 as usize] = VarState::FloatLit { level: min_level };
                        self.vars[var.0 as usize] = VarState::Link(Type::Var(*other));
                        Ok(())
                    }
                    _ => Err(Diagnostic::error(format!(
                        "expected floating-point type, found `{}`",
                        target.format(syms, defs)
                    ))
                    .with_code("E0201")
                    .with_span(span, "")),
                },
                _ => Err(Diagnostic::error(format!(
                    "expected floating-point type, found `{}`",
                    target.format(syms, defs)
                ))
                .with_code("E0201")
                .with_span(span, "")),
            },
            VarState::Link(_) => unreachable!("bind_var only binds roots"),
        }
    }

    /// Generalize unbound variables created above `current_level` into rank-1 generic parameters.
    pub(crate) fn generalize(&mut self, ty: &Type, start: u32) -> (Vec<TypeVarId>, Type) {
        let mut gen_vars = Vec::new();
        let body = self.generalize_rec(ty, &mut gen_vars, start);
        (gen_vars, body)
    }

    fn generalize_rec(&mut self, ty: &Type, gen_vars: &mut Vec<TypeVarId>, start: u32) -> Type {
        let t = self.resolve(ty);
        match t {
            Type::Var(id) => match self.vars[id.0 as usize] {
                VarState::Unbound { level } if level > self.current_level => {
                    let idx = match gen_vars.iter().position(|&v| v == id) {
                        Some(i) => i,
                        None => {
                            let i = gen_vars.len();
                            gen_vars.push(id);
                            i
                        }
                    };
                    Type::GenericParam(start + idx as u32)
                }
                _ => Type::Var(id),
            },
            Type::Cell(a) => Type::Cell(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::Buffer(a) => Type::Buffer(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::Array { elem, len } => Type::Array {
                elem: Box::new(self.generalize_rec(&elem, gen_vars, start)),
                len,
            },
            Type::Slice(a) => Type::Slice(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::ReadSlice(a) => Type::ReadSlice(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::FrozenBuffer(a) => Type::FrozenBuffer(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::ScratchSlice { region, elem } => Type::ScratchSlice {
                region, elem: Box::new(self.generalize_rec(&elem, gen_vars, start)),
            },
            Type::Continuation(a) => Type::Continuation(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::Channel(a) => Type::Channel(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::Task(a) => Type::Task(Box::new(self.generalize_rec(&a, gen_vars, start))),
            Type::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
            } => Type::Fn {
                params: params
                    .iter()
                    .map(|p| self.generalize_rec(p, gen_vars, start))
                    .collect(),
                arity,
                rest: rest.as_ref().map(|r| Box::new(self.generalize_rec(r, gen_vars, start))),
                ret: Box::new(self.generalize_rec(&ret, gen_vars, start)),
                effects,
            },
            Type::Named { def, args } => Type::Named {
                def,
                args: args
                    .iter()
                    .map(|a| self.generalize_rec(a, gen_vars, start))
                    .collect(),
            },
            other => other,
        }
    }

    /// Instantiate a polymorphic type (and any polymorphic effect row variables allowed by `effects`)
    /// and return `(instantiated_type, fresh_type_arg_vars)`.
    pub(crate) fn instantiate_with_args(
        &mut self,
        ty: &Type,
        params: std::ops::Range<u32>,
        effects: &EffectInstantiation,
    ) -> (Type, Vec<Type>) {
        let (base, fresh) = if params.is_empty() {
            (ty.clone(), Vec::new())
        } else {
            let start = params.start;
            let fresh: Vec<Type> = params.map(|_| self.fresh_var()).collect();
            (Self::subst_generic_from(ty, start, &fresh), fresh)
        };
        let inst = match effects {
            EffectInstantiation::None => base,
            EffectInstantiation::All => {
                let mut eff_map = HashMap::new();
                self.instantiate_effect_vars_in(&base, None, &mut eff_map)
            }
            EffectInstantiation::Only(allowed) if !allowed.is_empty() => {
                let mut eff_map = HashMap::new();
                self.instantiate_effect_vars_in(&base, Some(allowed), &mut eff_map)
            }
            EffectInstantiation::Only(_) => base,
        };
        (inst, fresh)
    }

    /// Replace any `Type::Var(v)` matching `vars[i]` with `Type::GenericParam(i)`.
    pub(crate) fn remap_vars_to_generic(ty: &Type, vars: &[TypeVarId], start: u32) -> Type {
        match ty {
            Type::Var(v) => {
                if let Some(pos) = vars.iter().position(|x| x == v) {
                    Type::GenericParam(start + pos as u32)
                } else {
                    Type::Var(*v)
                }
            }
            Type::Cell(a) => Type::Cell(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::Buffer(a) => Type::Buffer(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::Array { elem, len } => Type::Array {
                elem: Box::new(Self::remap_vars_to_generic(elem, vars, start)),
                len: *len,
            },
            Type::Slice(a) => Type::Slice(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::ReadSlice(a) => Type::ReadSlice(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::FrozenBuffer(a) => Type::FrozenBuffer(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::ScratchSlice { region, elem } => Type::ScratchSlice {
                region: *region,
                elem: Box::new(Self::remap_vars_to_generic(elem, vars, start)),
            },
            Type::Continuation(a) => Type::Continuation(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::Channel(a) => Type::Channel(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::Task(a) => Type::Task(Box::new(Self::remap_vars_to_generic(a, vars, start))),
            Type::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
            } => Type::Fn {
                params: params.iter().map(|p| Self::remap_vars_to_generic(p, vars, start)).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(Self::remap_vars_to_generic(r, vars, start))),
                ret: Box::new(Self::remap_vars_to_generic(ret, vars, start)),
                effects: effects.clone(),
            },
            Type::Named { def, args } => Type::Named {
                def: *def,
                args: args.iter().map(|a| Self::remap_vars_to_generic(a, vars, start)).collect(),
            },
            other => other.clone(),
        }
    }

    pub fn subst_generic(ty: &Type, subst: &[Type]) -> Type {
        Self::subst_generic_from(ty, 0, subst)
    }

    fn subst_generic_from(ty: &Type, start: u32, subst: &[Type]) -> Type {
        match ty {
            Type::GenericParam(i) => i.checked_sub(start)
                .and_then(|offset| subst.get(offset as usize))
                .cloned()
                .unwrap_or_else(|| Type::GenericParam(*i)),
            Type::Cell(a) => Type::Cell(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::Buffer(a) => Type::Buffer(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::Array { elem, len } => Type::Array {
                elem: Box::new(Self::subst_generic_from(elem, start, subst)),
                len: *len,
            },
            Type::Slice(a) => Type::Slice(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::ReadSlice(a) => Type::ReadSlice(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::FrozenBuffer(a) => Type::FrozenBuffer(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::ScratchSlice { region, elem } => Type::ScratchSlice {
                region: *region,
                elem: Box::new(Self::subst_generic_from(elem, start, subst)),
            },
            Type::Continuation(a) => Type::Continuation(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::Channel(a) => Type::Channel(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::Task(a) => Type::Task(Box::new(Self::subst_generic_from(a, start, subst))),
            Type::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
            } => Type::Fn {
                params: params.iter().map(|p| Self::subst_generic_from(p, start, subst)).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(Self::subst_generic_from(r, start, subst))),
                ret: Box::new(Self::subst_generic_from(ret, start, subst)),
                effects: effects.clone(),
            },
            Type::Named { def, args } => Type::Named {
                def: *def,
                args: args.iter().map(|a| Self::subst_generic_from(a, start, subst)).collect(),
            },
            other => other.clone(),
        }
    }
}
