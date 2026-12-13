use crate::reflect::{has_polymorphism, mentions_binding};
use flisp_common::{DiagnosticBag, EffectSet, OriginTable, SymbolId, SymbolInterner};
use flisp_expand::Expander;
use flisp_ir::{
    BindingId, Intrinsic, Type, TypeDef, TypedDef, TypedEnvBinding, TypedExpr, TypedExprKind,
    TypedLiteral, TypedMatchArm, TypedModule, TypedParam, TypedPattern,
};
use flisp_syntax::{Datum, ScopeSet, Syntax};
use std::borrow::Cow;
use flisp_types::TypeChecker;
use std::{collections::{HashMap, HashSet}, rc::Rc};

#[derive(Clone, Debug, Default)]
pub struct PevalReport {
    pub operatives_eliminated: usize,
    pub evals_eliminated: usize,
    pub expects_eliminated: usize,
    pub closures_inlined: usize,
    pub specializations: usize,
}

impl PevalReport {
    pub fn merge(&mut self, other: &PevalReport) {
        self.operatives_eliminated += other.operatives_eliminated;
        self.evals_eliminated += other.evals_eliminated;
        self.expects_eliminated += other.expects_eliminated;
        self.closures_inlined += other.closures_inlined;
        self.specializations += other.specializations;
    }
}

#[derive(Clone)]
struct KnownVau {
    syntax_params: Vec<(BindingId, SymbolId)>,
    env_param: (BindingId, SymbolId),
    body: TypedExpr,
}

#[derive(Clone)]
struct KnownFn {
    params: Vec<(BindingId, SymbolId, Type)>,
    body: TypedExpr,
}

#[derive(Clone)]
enum StaticVal {
    Vau(Rc<KnownVau>),
    Syntax(Syntax),
    Datum(Datum),
    Env(Vec<TypedEnvBinding>),
    Expr(TypedExpr),
}

/// Kraken-style partial evaluator & higher-order callback specializer (Section 4.1 & Section 6).
struct PartialEvaluator<'a> {
    syms: &'a mut SymbolInterner,
    type_defs: &'a [TypeDef],
    next_reflective_id: u32,
    remaining_operatives: usize,
    known_vaus: HashMap<BindingId, Rc<KnownVau>>,
    known_fns: HashMap<BindingId, KnownFn>,
    pub report: PevalReport,
    max_specializations: usize,
}

impl<'a> PartialEvaluator<'a> {
    fn new(syms: &'a mut SymbolInterner, type_defs: &'a [TypeDef], max_specializations: usize) -> Self {
        Self {
            syms,
            type_defs,
            next_reflective_id: 1,
            remaining_operatives: max_specializations,
            known_vaus: HashMap::new(),
            known_fns: HashMap::new(),
            report: PevalReport::default(),
            max_specializations,
        }
    }

    fn optimize_definitions(&mut self, defs: &mut Vec<TypedDef>) {
        // Compute max existing BindingId across all defs (including params, locals, patterns,
        // and any IDs injected by previous peval / standalone_rt / concurrency_rt / cps passes)
        // so fresh alpha-renamed BindingIds can NEVER collide with any existing definition!
        let mut max_bid = 0u32;
        for def in defs.iter() {
            max_bid = max_bid.max(def.id.0);
            visit_all_binding_ids(&def.init, &mut |id| max_bid = max_bid.max(id.0));
        }
        self.next_reflective_id = max_bid.saturating_add(1);
        // Build top-level call graph (Tarjan SCC) so directly or mutually recursive functions
        // are NOT registered in `known_fns` for blind unrolling (preventing 128x HOF blowup).
        let def_idx: HashMap<BindingId, usize> = defs
            .iter()
            .enumerate()
            .map(|(i, d)| (d.id, i))
            .collect();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); defs.len()];
        let mut recursive_defs: HashSet<BindingId> = HashSet::new();
        for (i, def) in defs.iter().enumerate() {
            let mut refs = HashSet::new();
            collect_referenced_bindings(&def.init, &mut refs);
            if refs.contains(&def.id) {
                recursive_defs.insert(def.id);
            }
            for bid in refs {
                if let Some(&j) = def_idx.get(&bid) {
                    adj[i].push(j);
                }
            }
        }
        flisp_common::graph::for_each_component(&adj, |scc| {
            if scc.len() > 1 {
                for &i in scc {
                    recursive_defs.insert(defs[i].id);
                }
            }
        });

        // Pass 1: Discover all known top-level `vau` operatives and non-recursive small/HOF functions
        for def in defs.iter() {
            match &def.init.kind {
                TypedExprKind::Vau {
                    syntax_params,
                    env_param,
                    body,
                    ..
                } => {
                    self.known_vaus.insert(
                        def.id,
                        Rc::new(KnownVau {
                            syntax_params: syntax_params.clone(),
                            env_param: *env_param,
                            body: (**body).clone(),
                        }),
                    );
                }
                TypedExprKind::Fn { params, body, .. } => {
                    // Candidate for specialization / callback inlining if non-recursive and small or takes a Fn parameter
                    let takes_fn = params.iter().any(|p| matches!(p.ty, Type::Fn { .. }));
                    if !recursive_defs.contains(&def.id) && (takes_fn || expr_size(body) <= 24) {
                        self.known_fns.insert(
                            def.id,
                            KnownFn {
                                params: params.iter().map(|p| (p.id, p.name, p.ty.clone())).collect(),
                                body: (**body).clone(),
                            },
                        );
                    }
                }
                _ => {}
            }
        }

        // Pass 2: Partially evaluate every definition body (up to fixed point / 3 rounds)
        for def in defs.iter_mut() {
            let mut env = HashMap::new();
            for _ in 0..3 {
                let before = (
                    self.report.operatives_eliminated,
                    self.report.evals_eliminated,
                    self.report.expects_eliminated,
                    self.report.closures_inlined,
                );
                def.init = self.peval_expr(&def.init, &mut env);
                let after = (
                    self.report.operatives_eliminated,
                    self.report.evals_eliminated,
                    self.report.expects_eliminated,
                    self.report.closures_inlined,
                );
                if before == after {
                    break;
                }
            }
            def.effects = recompute_effects(&def.init);
        }
        self.remove_unused_operatives(defs);
    }

    fn remove_unused_operatives(&self, defs: &mut Vec<TypedDef>) {
        if self.known_vaus.is_empty() {
            return;
        }
        let mut live = HashSet::new();
        let mut pending = Vec::new();
        let indices: HashMap<_, _> = defs.iter().enumerate().filter_map(|(index, def)| {
            if self.known_vaus.contains_key(&def.id) {
                if def.exported && live.insert(def.id) {
                    pending.push(def.id);
                }
                Some((def.id, index))
            } else {
                mentions_binding(&def.init, |id| {
                    if self.known_vaus.contains_key(&id) && live.insert(id) {
                        pending.push(id);
                    }
                    false
                });
                None
            }
        }).collect();
        while let Some(id) = pending.pop() {
            mentions_binding(&defs[indices[&id]].init, |referenced| {
                if indices.contains_key(&referenced) && live.insert(referenced) {
                    pending.push(referenced);
                }
                false
            });
        }
        defs.retain(|def| !indices.contains_key(&def.id) || live.contains(&def.id));
    }

    fn fresh_binding_id(&mut self) -> BindingId {
        let id = BindingId(self.next_reflective_id);
        self.next_reflective_id += 1;
        id
    }

    fn alpha_rename_pattern(
        &mut self,
        pat: &TypedPattern,
        rename: &mut HashMap<BindingId, BindingId>,
    ) -> TypedPattern {
        match pat {
            TypedPattern::Wildcard => TypedPattern::Wildcard,
            TypedPattern::Literal(l) => TypedPattern::Literal(l.clone()),
            TypedPattern::Bind(id) => {
                let fresh = self.fresh_binding_id();
                rename.insert(*id, fresh);
                TypedPattern::Bind(fresh)
            }
            TypedPattern::Variant { tag, fields } => TypedPattern::Variant {
                tag: *tag,
                fields: fields
                    .iter()
                    .map(|f| self.alpha_rename_pattern(f, rename))
                    .collect(),
            },
            TypedPattern::Record(fields) => TypedPattern::Record(
                fields
                    .iter()
                    .map(|(i, f)| (*i, self.alpha_rename_pattern(f, rename)))
                    .collect(),
            ),
        }
    }

    /// Alpha-rename every bound `BindingId` introduced inside `expr` so inlining /
    /// beta-reduction / HOF specialization never creates colliding `BindingId`s.
    fn alpha_rename(
        &mut self,
        expr: &TypedExpr,
        rename: &HashMap<BindingId, BindingId>,
    ) -> TypedExpr {
        let mut out = expr.clone();
        out.kind = match &expr.kind {
            TypedExprKind::Lit(l) => TypedExprKind::Lit(l.clone()),
            TypedExprKind::Var { id, name, type_args } => TypedExprKind::Var {
                id: rename.get(id).copied().unwrap_or(*id),
                name: *name,
                type_args: type_args.clone(),
            },
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => {
                let mut inner = rename.clone();
                let new_params = params
                    .iter()
                    .map(|p| {
                        let fresh = self.fresh_binding_id();
                        inner.insert(p.id, fresh);
                        TypedParam { id: fresh, name: p.name, ty: p.ty.clone(), span: p.span }
                    })
                    .collect();
                TypedExprKind::Fn {
                    params: new_params,
                    ret_ty: ret_ty.clone(),
                    effect_row: effect_row.clone(),
                    body: Box::new(self.alpha_rename(body, &inner)),
                }
            }
            TypedExprKind::App { callee, args } => TypedExprKind::App {
                callee: Box::new(self.alpha_rename(callee, rename)),
                args: args.iter().map(|a| self.alpha_rename(a, rename)).collect(),
            },
            TypedExprKind::If { cond, then_branch, else_branch } => TypedExprKind::If {
                cond: Box::new(self.alpha_rename(cond, rename)),
                then_branch: Box::new(self.alpha_rename(then_branch, rename)),
                else_branch: Box::new(self.alpha_rename(else_branch, rename)),
            },
            TypedExprKind::Let { id, name, generic_params, init, body } => {
                let new_init = self.alpha_rename(init, rename);
                let mut inner = rename.clone();
                let fresh = self.fresh_binding_id();
                inner.insert(*id, fresh);
                TypedExprKind::Let {
                    id: fresh,
                    name: *name,
                    generic_params: generic_params.clone(),
                    init: Box::new(new_init),
                    body: Box::new(self.alpha_rename(body, &inner)),
                }
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut inner = rename.clone();
                let mut fresh_ids = Vec::with_capacity(bindings.len());
                for (bid, _, _, _) in bindings {
                    let fresh = self.fresh_binding_id();
                    inner.insert(*bid, fresh);
                    fresh_ids.push(fresh);
                }
                let new_bindings = bindings
                    .iter()
                    .zip(fresh_ids)
                    .map(|((_, bname, bty, binit), fresh)| {
                        (fresh, *bname, bty.clone(), self.alpha_rename(binit, &inner))
                    })
                    .collect();
                TypedExprKind::LetRec {
                    bindings: new_bindings,
                    body: Box::new(self.alpha_rename(body, &inner)),
                }
            }
            TypedExprKind::Begin(xs) => {
                TypedExprKind::Begin(xs.iter().map(|x| self.alpha_rename(x, rename)).collect())
            }
            TypedExprKind::Intrinsic { op, type_args, args } => TypedExprKind::Intrinsic {
                op: *op,
                type_args: type_args.clone(),
                args: args.iter().map(|a| self.alpha_rename(a, rename)).collect(),
            },
            TypedExprKind::MakeRecord { type_id, type_args, fields } => TypedExprKind::MakeRecord {
                type_id: *type_id,
                type_args: type_args.clone(),
                fields: fields.iter().map(|f| self.alpha_rename(f, rename)).collect(),
            },
            TypedExprKind::FieldGet { target, type_id, field_idx } => TypedExprKind::FieldGet {
                target: Box::new(self.alpha_rename(target, rename)),
                type_id: *type_id,
                field_idx: *field_idx,
            },
            TypedExprKind::FieldSet { target, type_id, field_idx, value } => TypedExprKind::FieldSet {
                target: Box::new(self.alpha_rename(target, rename)),
                type_id: *type_id,
                field_idx: *field_idx,
                value: Box::new(self.alpha_rename(value, rename)),
            },
            TypedExprKind::MakeVariant { type_id, type_args, tag, fields } => {
                TypedExprKind::MakeVariant {
                    type_id: *type_id,
                    type_args: type_args.clone(),
                    tag: *tag,
                    fields: fields.iter().map(|f| self.alpha_rename(f, rename)).collect(),
                }
            }
            TypedExprKind::Match { scrutinee, arms } => TypedExprKind::Match {
                scrutinee: Box::new(self.alpha_rename(scrutinee, rename)),
                arms: arms
                    .iter()
                    .map(|a| {
                        let mut inner = rename.clone();
                        let pat = self.alpha_rename_pattern(&a.pattern, &mut inner);
                        TypedMatchArm {
                            pattern: pat,
                            guard: a.guard.as_ref().map(|g| self.alpha_rename(g, &inner)),
                            body: self.alpha_rename(&a.body, &inner),
                        }
                    })
                    .collect(),
            },
            TypedExprKind::Raise(v) => TypedExprKind::Raise(Box::new(self.alpha_rename(v, rename))),
            TypedExprKind::Try { body, err_id, err_name, err_ty, handler } => {
                let new_body = self.alpha_rename(body, rename);
                let mut inner = rename.clone();
                let fresh = self.fresh_binding_id();
                inner.insert(*err_id, fresh);
                TypedExprKind::Try {
                    body: Box::new(new_body),
                    err_id: fresh,
                    err_name: *err_name,
                    err_ty: err_ty.clone(),
                    handler: Box::new(self.alpha_rename(handler, &inner)),
                }
            }
            TypedExprKind::WithDelimiter { body } => {
                TypedExprKind::WithDelimiter { body: Box::new(self.alpha_rename(body, rename)) }
            }
            TypedExprKind::CallCC { func } => {
                TypedExprKind::CallCC { func: Box::new(self.alpha_rename(func, rename)) }
            }
            TypedExprKind::WithExtent { enter, body, exit, protected } => TypedExprKind::WithExtent {
                enter: Box::new(self.alpha_rename(enter, rename)),
                body: Box::new(self.alpha_rename(body, rename)),
                exit: Box::new(self.alpha_rename(exit, rename)),
                protected: *protected,
            },
            TypedExprKind::WithScratch { region, buf_id, buf_name, elem_ty, len, body } => {
                let new_len = self.alpha_rename(len, rename);
                let mut inner = rename.clone();
                let fresh = self.fresh_binding_id();
                inner.insert(*buf_id, fresh);
                TypedExprKind::WithScratch {
                    region: *region,
                    buf_id: fresh,
                    buf_name: *buf_name,
                    elem_ty: elem_ty.clone(),
                    len: Box::new(new_len),
                    body: Box::new(self.alpha_rename(body, &inner)),
                }
            }
            TypedExprKind::WithTaskScope { scope_id, scope_name, body } => {
                let mut inner = rename.clone();
                let fresh = self.fresh_binding_id();
                inner.insert(*scope_id, fresh);
                TypedExprKind::WithTaskScope {
                    scope_id: fresh,
                    scope_name: *scope_name,
                    body: Box::new(self.alpha_rename(body, &inner)),
                }
            }
            TypedExprKind::Vau { syntax_params, env_param, ret_ty, body } => {
                let mut inner = rename.clone();
                let new_sp = syntax_params
                    .iter()
                    .map(|(bid, sym)| {
                        let fresh = self.fresh_binding_id();
                        inner.insert(*bid, fresh);
                        (fresh, *sym)
                    })
                    .collect();
                let fresh_env = self.fresh_binding_id();
                inner.insert(env_param.0, fresh_env);
                TypedExprKind::Vau {
                    syntax_params: new_sp,
                    env_param: (fresh_env, env_param.1),
                    ret_ty: ret_ty.clone(),
                    body: Box::new(self.alpha_rename(body, &inner)),
                }
            }
            TypedExprKind::CaptureEnv { bindings } => TypedExprKind::CaptureEnv {
                bindings: bindings
                    .iter()
                    .map(|b| TypedEnvBinding {
                        source_id: b.source_id,
                        lookup_id: rename.get(&b.lookup_id).copied().unwrap_or(b.lookup_id),
                        name: b.name,
                        ty: b.ty.clone(),
                    })
                    .collect(),
            },
            TypedExprKind::Operate { operative, env, operands } => TypedExprKind::Operate {
                operative: Box::new(self.alpha_rename(operative, rename)),
                env: Box::new(self.alpha_rename(env, rename)),
                operands: operands.clone(),
            },
            TypedExprKind::Expect { target_ty, value } => TypedExprKind::Expect {
                target_ty: target_ty.clone(),
                value: Box::new(self.alpha_rename(value, rename)),
            },
            TypedExprKind::TryCast { target_ty, value } => TypedExprKind::TryCast {
                target_ty: target_ty.clone(),
                value: Box::new(self.alpha_rename(value, rename)),
            },
        };
        out
    }

    fn peval_expr(
        &mut self,
        expr: &TypedExpr,
        senv: &mut HashMap<BindingId, StaticVal>,
    ) -> TypedExpr {
        let mut out = expr.clone();
        match &expr.kind {
            TypedExprKind::Var { id, .. } => {
                if let Some(StaticVal::Expr(value)) = senv.get(id).cloned() {
                    let empty = HashMap::new();
                    return self.alpha_rename(&value, &empty);
                }
            }
            TypedExprKind::Fn {
                params,
                ret_ty,
                effect_row,
                body,
            } => {
                let nb = self.peval_expr(body, senv);
                // Preserve `effect_row` and `out.ty` effects: Fn effect rows are part of the
                // runtime `Any` type tag (`expect`/`try-cast`) and direct-vs-CPS ABI selection.
                out.kind = TypedExprKind::Fn {
                    params: params.clone(),
                    ret_ty: ret_ty.clone(),
                    effect_row: effect_row.clone(),
                    body: Box::new(nb),
                };
            }
            TypedExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let nc = self.peval_expr(cond, senv);
                if let TypedExprKind::Lit(TypedLiteral::Bool(b)) = nc.kind {
                    let chosen = if b { then_branch } else { else_branch };
                    if can_preserve_expr_ty(chosen, &expr.ty) {
                        let mut folded = self.peval_expr(chosen, senv);
                        if can_preserve_expr_ty(&folded, &expr.ty) {
                            apply_preserved_expr_ty(&mut folded, &expr.ty);
                            return folded;
                        }
                    }
                }
                let nt = self.peval_expr(then_branch, senv);
                let ne = self.peval_expr(else_branch, senv);
                out.effects = nc.effects.union(nt.effects).union(ne.effects);
                out.kind = TypedExprKind::If {
                    cond: Box::new(nc),
                    then_branch: Box::new(nt),
                    else_branch: Box::new(ne),
                };
            }
            TypedExprKind::Let {
                id,
                name,
                generic_params,
                init,
                body,
            } => {
                let ni = self.peval_expr(init, senv);
                // A captured environment can be rebound through aliases. Only
                // propagate the environment of a speculative operative call;
                // if its identity remains observable that entire rewrite aborts.
                let known = self.known_vau(&ni, senv).map(StaticVal::Vau)
                    .or_else(|| match ni.ty {
                        Type::Syntax => static_syntax(&ni, senv).map(|syntax| StaticVal::Syntax(syntax.into_owned())),
                        Type::Datum => static_datum(&ni, senv).map(|datum| StaticVal::Datum(datum.into_owned())),
                        _ => None,
                    })
                    .or_else(|| match &ni.kind {
                        TypedExprKind::Var { id, .. } => match senv.get(id) {
                            Some(value @ StaticVal::Env(_)) => Some(value.clone()),
                            _ => None,
                        },
                        _ => None,
                    });
                let nb = if let Some(known) = known {
                    let previous = senv.insert(*id, known);
                    let nb = self.peval_expr(body, senv);
                    senv.remove(id);
                    if let Some(previous) = previous {
                        senv.insert(*id, previous);
                    }
                    if !mentions_binding(&nb, |used| used == *id) {
                        return nb;
                    }
                    nb
                } else {
                    self.peval_expr(body, senv)
                };
                out.effects = ni.effects.union(nb.effects);
                out.kind = TypedExprKind::Let {
                    id: *id,
                    name: *name,
                    generic_params: generic_params.clone(),
                    init: Box::new(ni),
                    body: Box::new(nb),
                };
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut nbs = Vec::with_capacity(bindings.len());
                let mut eff = EffectSet::PURE;
                for (bid, bname, bty, binit) in bindings {
                    let ni = self.peval_expr(binit, senv);
                    eff = eff.union(ni.effects);
                    nbs.push((*bid, *bname, bty.clone(), ni));
                }
                let nb = self.peval_expr(body, senv);
                out.effects = eff.union(nb.effects);
                out.kind = TypedExprKind::LetRec {
                    bindings: nbs,
                    body: Box::new(nb),
                };
            }
            TypedExprKind::Begin(xs) => {
                let nxs: Vec<TypedExpr> = xs.iter().map(|x| self.peval_expr(x, senv)).collect();
                out.effects = nxs.iter().fold(EffectSet::PURE, |a, b| a.union(b.effects));
                out.kind = TypedExprKind::Begin(nxs);
            }
            TypedExprKind::Operate { operative, env, operands } => {
                let operative = self.peval_expr(operative, senv);
                let env = self.peval_expr(env, senv);
                if let (Some(vau), Some(bindings)) = (self.known_vau(&operative, senv), static_env(&env, senv)) {
                    if vau.syntax_params.len() == operands.len() && self.remaining_operatives > 0 {
                        self.remaining_operatives -= 1;
                        let mut local = senv.clone();
                        let formal_ids: HashSet<_> = vau.syntax_params.iter().map(|(id, _)| *id)
                            .chain(std::iter::once(vau.env_param.0)).collect();
                        for ((id, _), syntax) in vau.syntax_params.iter().zip(operands) {
                            local.insert(*id, StaticVal::Syntax(syntax.clone()));
                        }
                        local.insert(vau.env_param.0, StaticVal::Env(bindings.to_vec()));
                        let report_before = self.report.clone();
                        let empty = HashMap::new();
                        let fresh_body = self.alpha_rename(&vau.body, &empty);
                        let reduced = self.peval_expr(&fresh_body, &mut local);
                        if !mentions_binding(&reduced, |id| formal_ids.contains(&id)) {
                            self.report.operatives_eliminated += 1;
                            return boxed_result(reduced, expr);
                        }
                        self.report = report_before;
                    }
                }
                out.kind = TypedExprKind::Operate {
                    operative: Box::new(operative), env: Box::new(env), operands: operands.clone(),
                };
            }
            TypedExprKind::Intrinsic { op: Intrinsic::Eval, args, .. } if args.len() == 2 => {
                if let (Some(syntax), Some(bindings)) = (static_code(&args[0], senv), static_env(&args[1], senv)) {
                    if let Some(evaled) = self.compile_known_syntax(&syntax, bindings, expr.origin) {
                        self.report.evals_eliminated += 1;
                        return boxed_result(evaled, expr);
                    }
                }
                let TypedExprKind::Intrinsic { args, .. } = &mut out.kind else { unreachable!() };
                for arg in args {
                    *arg = self.peval_expr(arg, senv);
                }
            }
            // Cancel `(expect T (box e))` when `e : T`, AND push `expect` into `if` arms!
            TypedExprKind::Expect { target_ty, value } => {
                let nv = self.peval_expr(value, senv);
                if nv.ty == Type::Never {
                    return nv;
                }
                // Direct box/expect cancellation: `(expect T (box e))` -> `e`
                if let TypedExprKind::Intrinsic {
                    op: Intrinsic::Box,
                    args,
                    ..
                } = &nv.kind
                {
                    if args.len() == 1 && args[0].ty == *target_ty {
                        self.report.expects_eliminated += 1;
                        let mut inner = args[0].clone();
                        inner.is_tail = expr.is_tail;
                        return inner;
                    }
                }
                // Push `(expect T (if c (box t) (box e)))` -> `(if c t e)`!
                if let TypedExprKind::If {
                    cond,
                    then_branch,
                    else_branch,
                } = &nv.kind
                {
                    let unwrap = |arm: &TypedExpr| -> Option<TypedExpr> {
                        if let TypedExprKind::Intrinsic {
                            op: Intrinsic::Box,
                            args,
                            ..
                        } = &arm.kind
                        {
                            if args.len() == 1 && args[0].ty == *target_ty {
                                return Some(args[0].clone());
                            }
                        }
                        None
                    };
                    if let (Some(mut ut), Some(mut ue)) = (unwrap(then_branch), unwrap(else_branch)) {
                        self.report.expects_eliminated += 1;
                        ut.is_tail = expr.is_tail;
                        ue.is_tail = expr.is_tail;
                        let eff = cond.effects.union(ut.effects).union(ue.effects);
                        return TypedExpr {
                            kind: TypedExprKind::If {
                                cond: cond.clone(),
                                then_branch: Box::new(ut),
                                else_branch: Box::new(ue),
                            },
                            ty: target_ty.clone(),
                            effects: eff,
                            is_tail: expr.is_tail,
                            span: expr.span,
                            origin: expr.origin,
                        };
                    }
                }
                out.kind = TypedExprKind::Expect {
                    target_ty: target_ty.clone(),
                    value: Box::new(nv),
                };
            }
            // Beta-reduction & Higher-order callback specialization!
            TypedExprKind::App { callee, args } => {
                let nc = self.peval_expr(callee, senv);
                let nargs: Vec<TypedExpr> = args.iter().map(|a| self.peval_expr(a, senv)).collect();

                // Direct beta-reduction of `((fn (p...) body) arg...)` -> nested `Let` (with alpha-renaming)!
                if let TypedExprKind::Fn { params, body, .. } = &nc.kind {
                    if params.len() == nargs.len() && can_preserve_expr_ty(body, &expr.ty) {
                        self.report.closures_inlined += 1;
                        let mut rename = HashMap::new();
                        let mut fresh_params = Vec::with_capacity(params.len());
                        for p in params {
                            let fresh = self.fresh_binding_id();
                            rename.insert(p.id, fresh);
                            fresh_params.push((fresh, p.name));
                        }
                        let mut wrapped = self.alpha_rename(body, &rename);
                        if !expr.is_tail {
                            clear_tail_flags(&mut wrapped);
                        }
                        apply_preserved_expr_ty(&mut wrapped, &expr.ty);
                        for ((pid, pname), arg) in fresh_params.into_iter().zip(nargs.into_iter()).rev() {
                            wrapped = TypedExpr {
                                ty: expr.ty.clone(),
                                effects: arg.effects.union(wrapped.effects),
                                is_tail: expr.is_tail,
                                span: expr.span,
                                origin: expr.origin,
                                kind: TypedExprKind::Let {
                                    id: pid,
                                    name: pname,
                                    generic_params: 0..0,
                                    init: Box::new(arg),
                                    body: Box::new(wrapped),
                                },
                            };
                        }
                        let mut reduced = self.peval_expr(&wrapped, senv);
                        if can_preserve_expr_ty(&reduced, &expr.ty) {
                            apply_preserved_expr_ty(&mut reduced, &expr.ty);
                        }
                        return reduced;
                    }
                }

                // Specialize known higher-order function when passed a known `Fn` callback (with alpha-renaming)!
                let has_known_fn_arg = nargs
                    .iter()
                    .any(|a| matches!(a.kind, TypedExprKind::Fn { .. }));
                if has_known_fn_arg && self.report.specializations < self.max_specializations {
                    if let TypedExprKind::Var { id, .. } = nc.kind {
                        if let Some(kfn) = self.known_fns.get(&id).cloned() {
                            if kfn.params.len() == nargs.len() && can_preserve_expr_ty(&kfn.body, &expr.ty) {
                                self.report.specializations += 1;
                                self.report.closures_inlined += 1;
                                let mut sub_env = senv.clone();
                                let mut rename = HashMap::new();
                                let mut residual_lets = Vec::new();
                                for ((pid, pname, _), arg) in kfn.params.iter().zip(nargs.into_iter()) {
                                    let fresh = self.fresh_binding_id();
                                    rename.insert(*pid, fresh);
                                    if matches!(arg.kind, TypedExprKind::Fn { .. })
                                        && var_used_only_as_callee(*pid, &kfn.body)
                                    {
                                        sub_env.insert(fresh, StaticVal::Expr(arg));
                                    } else {
                                        residual_lets.push((fresh, *pname, arg));
                                    }
                                }
                                let mut renamed_body = self.alpha_rename(&kfn.body, &rename);
                                if !expr.is_tail {
                                    clear_tail_flags(&mut renamed_body);
                                }
                                apply_preserved_expr_ty(&mut renamed_body, &expr.ty);
                                let mut body = self.peval_expr(&renamed_body, &mut sub_env);
                                if can_preserve_expr_ty(&body, &expr.ty) {
                                    apply_preserved_expr_ty(&mut body, &expr.ty);
                                }
                                for (pid, pname, arg) in residual_lets.into_iter().rev() {
                                    body = TypedExpr {
                                        ty: expr.ty.clone(),
                                        effects: arg.effects.union(body.effects),
                                        is_tail: expr.is_tail,
                                        span: expr.span,
                                        origin: expr.origin,
                                        kind: TypedExprKind::Let {
                                            id: pid,
                                            name: pname,
                                            generic_params: 0..0,
                                            init: Box::new(arg),
                                            body: Box::new(body),
                                        },
                                    };
                                }
                                return body;
                            }
                        }
                    }
                }

                let call_eff = match &nc.ty {
                    Type::Fn { effects, .. } => effects.upper_bound(),
                    Type::Continuation(_) => EffectSet::CAPTURE,
                    _ => expr.effects,
                };
                out.effects = expr
                    .effects
                    .union(call_eff)
                    .union(nc.effects)
                    .union(
                        nargs
                            .iter()
                            .fold(EffectSet::PURE, |a, b| a.union(b.effects)),
                    );
                out.kind = TypedExprKind::App {
                    callee: Box::new(nc),
                    args: nargs,
                };
            }
            TypedExprKind::Intrinsic {
                op,
                type_args,
                args,
            } => {
                if let Some(value) = static_identifier_query(*op, args, senv) {
                    out.kind = TypedExprKind::Lit(TypedLiteral::Bool(value));
                    out.effects = EffectSet::PURE;
                    return out;
                }
                let nargs: Vec<TypedExpr> = args.iter().map(|a| self.peval_expr(a, senv)).collect();
                let mut eff = op.effect();
                for a in &nargs {
                    eff = eff.union(a.effects);
                }
                out.effects = eff;
                out.kind = TypedExprKind::Intrinsic {
                    op: *op,
                    type_args: type_args.clone(),
                    args: nargs,
                };
            }
            TypedExprKind::MakeRecord {
                type_id,
                type_args,
                fields,
            } => {
                let nfields: Vec<TypedExpr> = fields.iter().map(|f| self.peval_expr(f, senv)).collect();
                out.kind = TypedExprKind::MakeRecord {
                    type_id: *type_id,
                    type_args: type_args.clone(),
                    fields: nfields,
                };
            }
            TypedExprKind::FieldGet {
                target,
                type_id,
                field_idx,
            } => {
                let nt = self.peval_expr(target, senv);
                out.kind = TypedExprKind::FieldGet {
                    target: Box::new(nt),
                    type_id: *type_id,
                    field_idx: *field_idx,
                };
            }
            TypedExprKind::FieldSet {
                target,
                type_id,
                field_idx,
                value,
            } => {
                let nt = self.peval_expr(target, senv);
                let nv = self.peval_expr(value, senv);
                out.kind = TypedExprKind::FieldSet {
                    target: Box::new(nt),
                    type_id: *type_id,
                    field_idx: *field_idx,
                    value: Box::new(nv),
                };
            }
            TypedExprKind::MakeVariant {
                type_id,
                type_args,
                tag,
                fields,
            } => {
                let nfields: Vec<TypedExpr> = fields.iter().map(|f| self.peval_expr(f, senv)).collect();
                out.kind = TypedExprKind::MakeVariant {
                    type_id: *type_id,
                    type_args: type_args.clone(),
                    tag: *tag,
                    fields: nfields,
                };
            }
            TypedExprKind::Match { scrutinee, arms } => {
                let ns = self.peval_expr(scrutinee, senv);
                let narms = arms
                    .iter()
                    .map(|a| flisp_ir::TypedMatchArm {
                        pattern: a.pattern.clone(),
                        guard: a.guard.as_ref().map(|g| self.peval_expr(g, senv)),
                        body: self.peval_expr(&a.body, senv),
                    })
                    .collect();
                out.kind = TypedExprKind::Match {
                    scrutinee: Box::new(ns),
                    arms: narms,
                };
            }
            _ => {
                // These nodes preserve their cleanup and transfer boundaries.
                // Only the child expressions change; no evaluation is moved
                // across a handler, delimiter, or resource lifetime.
                match &mut out.kind {
                    TypedExprKind::Raise(value) | TypedExprKind::CallCC { func: value }
                    | TypedExprKind::TryCast { value, .. }
                    | TypedExprKind::Vau { body: value, .. }
                    | TypedExprKind::WithDelimiter { body: value }
                    | TypedExprKind::WithTaskScope { body: value, .. } => {
                        **value = self.peval_expr(value, senv);
                    }
                    TypedExprKind::Try { body, err_ty, handler, .. } => {
                        **body = self.peval_expr(body, senv);
                        **handler = self.peval_expr(handler, senv);
                        // Only a catch-all `Any` handler discharges `Effect::Raise`.
                        let body_eff = if *err_ty == Type::Any {
                            body.effects.without(EffectSet::RAISE)
                        } else {
                            body.effects
                        };
                        out.effects = body_eff.union(handler.effects);
                    }
                    TypedExprKind::WithScratch { len, body, .. } => {
                        **len = self.peval_expr(len, senv);
                        **body = self.peval_expr(body, senv);
                    }
                    TypedExprKind::WithExtent { enter, body, exit, .. } => {
                        **enter = self.peval_expr(enter, senv);
                        **body = self.peval_expr(body, senv);
                        **exit = self.peval_expr(exit, senv);
                    }
                    _ => {}
                }
            }
        }
        out
    }

    fn known_vau(&self, expr: &TypedExpr, env: &HashMap<BindingId, StaticVal>) -> Option<Rc<KnownVau>> {
        match &expr.kind {
            TypedExprKind::Var { id, .. } => match env.get(id) {
                Some(StaticVal::Vau(vau)) => Some(vau.clone()),
                _ => self.known_vaus.get(id).cloned(),
            },
            TypedExprKind::Vau { syntax_params, env_param, body, .. } => Some(Rc::new(KnownVau {
                syntax_params: syntax_params.clone(), env_param: *env_param, body: (**body).clone(),
            })),
            _ => None,
        }
    }

    /// Reuse the same expansion and typing rules as dynamic eval. Residualize
    /// when the detached environment cannot prove this expression concrete.
    fn compile_known_syntax(
        &mut self,
        syn: &Syntax,
        env: &[TypedEnvBinding],
        call_origin: flisp_common::OriginId,
    ) -> Option<TypedExpr> {
        let mut diags = DiagnosticBag::new();
        let mut origins = OriginTable::new();
        let core = Expander::expand_reflective(
            syn, env, self.type_defs, &[], &[], &mut self.next_reflective_id, self.syms, &mut origins, &mut diags,
        ).ok()?;
        if diags.has_errors() {
            return None;
        }
        let mut typed = TypeChecker::new().check_reflective_expression(
            &core, env, self.type_defs, &mut self.next_reflective_id, self.syms, &mut diags,
        );
        if diags.has_errors() || has_polymorphism(&typed) {
            return None;
        }
        rewrite_origin(&mut typed, call_origin);
        Some(typed)
    }
}

// These facts describe immutable content, not runtime object identity. Keep
// the original conversions in the residual tree unless their uses disappear.
fn static_syntax<'a>(expr: &'a TypedExpr, env: &'a HashMap<BindingId, StaticVal>) -> Option<Cow<'a, Syntax>> {
    match &expr.kind {
        TypedExprKind::Lit(TypedLiteral::Syntax(syntax)) => Some(Cow::Borrowed(syntax)),
        TypedExprKind::Var { id, .. } => match env.get(id) {
            Some(StaticVal::Syntax(syntax)) => Some(Cow::Borrowed(syntax)),
            _ => None,
        },
        TypedExprKind::Intrinsic { op: Intrinsic::DatumToSyntax, args, .. } => {
            let [context, datum] = args.as_slice() else { return None };
            let context = static_syntax(context, env)?;
            let datum = static_datum(datum, env)?;
            Some(Cow::Owned(Syntax::from_datum(&datum, &context)))
        }
        _ => None,
    }
}

fn static_datum<'a>(expr: &'a TypedExpr, env: &'a HashMap<BindingId, StaticVal>) -> Option<Cow<'a, Datum>> {
    match &expr.kind {
        TypedExprKind::Lit(TypedLiteral::Datum(datum)) => Some(Cow::Borrowed(datum)),
        TypedExprKind::Var { id, .. } => match env.get(id) {
            Some(StaticVal::Datum(datum)) => Some(Cow::Borrowed(datum)),
            _ => None,
        },
        TypedExprKind::Intrinsic { op: Intrinsic::SyntaxToDatum, args, .. } => {
            let [syntax] = args.as_slice() else { return None };
            Some(Cow::Owned(static_syntax(syntax, env)?.to_datum()))
        }
        _ => None,
    }
}

fn static_identifier_query(op: Intrinsic, args: &[TypedExpr], env: &HashMap<BindingId, StaticVal>) -> Option<bool> {
    match (op, args) {
        (Intrinsic::SyntaxIsIdent, [syntax]) => Some(static_syntax(syntax, env)?.is_identifier()),
        (Intrinsic::FreeIdentEq | Intrinsic::BoundIdentEq, [left, right]) => {
            let left = static_syntax(left, env)?;
            let right = static_syntax(right, env)?;
            Some(if op == Intrinsic::FreeIdentEq {
                left.free_identifier_eq(&right)
            } else {
                left.bound_identifier_eq(&right)
            })
        }
        _ => None,
    }
}

fn static_code<'a>(expr: &'a TypedExpr, env: &'a HashMap<BindingId, StaticVal>) -> Option<Cow<'a, Syntax>> {
    match expr.ty {
        Type::Datum => {
            let datum = static_datum(expr, env)?;
            Some(Cow::Owned(Syntax::from_datum_parts(&datum, expr.span, expr.origin, &ScopeSet::empty())))
        }
        Type::Syntax => static_syntax(expr, env),
        _ => None,
    }
}

fn static_env<'a>(expr: &'a TypedExpr, env: &'a HashMap<BindingId, StaticVal>) -> Option<&'a [TypedEnvBinding]> {
    match &expr.kind {
        TypedExprKind::CaptureEnv { bindings } => Some(bindings),
        TypedExprKind::Var { id, .. } => match env.get(id) {
            Some(StaticVal::Env(bindings)) => Some(bindings),
            _ => None,
        },
        _ => None,
    }
}

fn clear_tail_flags(expr: &mut TypedExpr) {
    expr.is_tail = false;
    match &mut expr.kind {
        TypedExprKind::If { then_branch, else_branch, .. } => {
            clear_tail_flags(then_branch);
            clear_tail_flags(else_branch);
        }
        TypedExprKind::Let { body, .. }
        | TypedExprKind::LetRec { body, .. }
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::WithScratch { body, .. }
        | TypedExprKind::WithTaskScope { body, .. } => clear_tail_flags(body),
        TypedExprKind::Begin(xs) => {
            if let Some(last) = xs.last_mut() {
                clear_tail_flags(last);
            }
        }
        TypedExprKind::Match { arms, .. } => {
            for arm in arms {
                clear_tail_flags(&mut arm.body);
            }
        }
        TypedExprKind::Try { body, handler, .. } => {
            clear_tail_flags(body);
            clear_tail_flags(handler);
        }
        _ => {}
    }
}

fn boxed_result(mut value: TypedExpr, site: &TypedExpr) -> TypedExpr {
    if matches!(value.ty, Type::Any | Type::Never) {
        if !site.is_tail {
            clear_tail_flags(&mut value);
        }
        value.is_tail = site.is_tail;
        return value;
    }
    clear_tail_flags(&mut value);
    TypedExpr {
        effects: value.effects.union(EffectSet::ALLOC),
        kind: TypedExprKind::Intrinsic { op: Intrinsic::Box, type_args: vec![], args: vec![value] },
        ty: Type::Any,
        is_tail: site.is_tail,
        span: site.span,
        origin: site.origin,
    }
}

fn expr_size(e: &TypedExpr) -> usize {
    match &e.kind {
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } => 1,
        TypedExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => 1 + expr_size(cond) + expr_size(then_branch) + expr_size(else_branch),
        TypedExprKind::Let { init, body, .. } => 1 + expr_size(init) + expr_size(body),
        TypedExprKind::App { callee, args } => {
            1 + expr_size(callee) + args.iter().map(expr_size).sum::<usize>()
        }
        TypedExprKind::Intrinsic { args, .. } => 1 + args.iter().map(expr_size).sum::<usize>(),
        TypedExprKind::Begin(xs) => 1 + xs.iter().map(expr_size).sum::<usize>(),
        TypedExprKind::Fn { body, .. } => 2 + expr_size(body),
        _ => 10,
    }
}

pub fn recompute_effects(e: &TypedExpr) -> EffectSet {
    match &e.kind {
        TypedExprKind::Lit(lit) => match lit {
            TypedLiteral::BigInt(_)
            | TypedLiteral::String(_)
            | TypedLiteral::Datum(_)
            | TypedLiteral::Syntax(_) => EffectSet::ALLOC,
            _ => EffectSet::PURE,
        },
        TypedExprKind::Var { .. } => EffectSet::PURE,
        TypedExprKind::Fn { .. } | TypedExprKind::Vau { .. } | TypedExprKind::CaptureEnv { .. } => {
            EffectSet::ALLOC
        }
        TypedExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => recompute_effects(cond)
            .union(recompute_effects(then_branch))
            .union(recompute_effects(else_branch)),
        TypedExprKind::Let { init, body, .. } => {
            recompute_effects(init).union(recompute_effects(body))
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut eff = EffectSet::PURE;
            for (_, _, _, init) in bindings {
                eff = eff.union(recompute_effects(init));
            }
            eff.union(recompute_effects(body))
        }
        TypedExprKind::Begin(xs) => xs
            .iter()
            .fold(EffectSet::PURE, |a, b| a.union(recompute_effects(b))),
        TypedExprKind::App { callee, args } => {
            let call_eff = match &callee.ty {
                Type::Fn { effects, .. } => effects.upper_bound(),
                Type::Continuation(_) => EffectSet::CAPTURE,
                _ => e.effects,
            };
            args.iter()
                .fold(recompute_effects(callee).union(call_eff), |a, b| {
                    a.union(recompute_effects(b))
                })
        }
        TypedExprKind::Intrinsic { op, args, .. } => args
            .iter()
            .fold(op.effect(), |a, b| a.union(recompute_effects(b))),
        TypedExprKind::MakeRecord { fields, .. } | TypedExprKind::MakeVariant { fields, .. } => {
            fields
                .iter()
                .fold(EffectSet::ALLOC, |a, f| a.union(recompute_effects(f)))
        }
        TypedExprKind::FieldGet { target, .. } => {
            EffectSet::READ.union(recompute_effects(target))
        }
        TypedExprKind::FieldSet { target, value, .. } => EffectSet::WRITE
            .union(recompute_effects(target))
            .union(recompute_effects(value)),
        TypedExprKind::Match { scrutinee, arms } => {
            let mut eff = recompute_effects(scrutinee)
                .union(e.effects.intersection(EffectSet::READ.union(EffectSet::ALLOC)));
            for arm in arms {
                if let Some(ref g) = arm.guard {
                    eff = eff.union(recompute_effects(g));
                }
                eff = eff.union(recompute_effects(&arm.body));
            }
            eff
        }
        TypedExprKind::Raise(v) => EffectSet::RAISE.union(recompute_effects(v)),
        TypedExprKind::Try { body, err_ty, handler, .. } => {
            let be = recompute_effects(body);
            let body_eff = if *err_ty == Type::Any {
                be.without(EffectSet::RAISE)
            } else {
                be
            };
            body_eff.union(recompute_effects(handler))
        }
        TypedExprKind::Expect { value, .. } => EffectSet::RAISE.union(recompute_effects(value)),
        TypedExprKind::TryCast { value, .. } => EffectSet::ALLOC.union(recompute_effects(value)),
        TypedExprKind::WithScratch { len, body, .. } => recompute_effects(len)
            .union(recompute_effects(body))
            .union(EffectSet::ALLOC)
            .union(EffectSet::RAISE),
        TypedExprKind::WithTaskScope { body, .. } => Intrinsic::ScopeEnter
            .effect()
            .union(Intrinsic::ScopeExitNormal.effect())
            .union(recompute_effects(body)),
        TypedExprKind::WithDelimiter { body } => {
            recompute_effects(body).without(EffectSet::CAPTURE)
        }
        TypedExprKind::CallCC { func } => {
            let body_eff = match &func.kind {
                TypedExprKind::Fn { body, .. } => recompute_effects(body),
                _ => match &func.ty {
                    Type::Fn { effects, .. } => effects.upper_bound(),
                    _ => e.effects,
                },
            };
            EffectSet::CAPTURE
                .union(EffectSet::ALLOC)
                .union(recompute_effects(func))
                .union(body_eff)
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => recompute_effects(enter)
            .union(recompute_effects(body))
            .union(recompute_effects(exit))
            .union(e.effects),
        TypedExprKind::Operate { operative, env, .. } => EffectSet::TOP
            .without(EffectSet::CAPTURE)
            .without(EffectSet::SUSPEND)
            .union(recompute_effects(operative))
            .union(recompute_effects(env)),
    }
}

fn var_used_only_as_callee(target: BindingId, expr: &TypedExpr) -> bool {
    match &expr.kind {
        TypedExprKind::Lit(_) => true,
        TypedExprKind::Var { id, .. } => *id != target,
        TypedExprKind::App { callee, args } => {
            let callee_ok = match &callee.kind {
                TypedExprKind::Var { id, .. } if *id == target => true,
                _ => var_used_only_as_callee(target, callee),
            };
            callee_ok && args.iter().all(|a| var_used_only_as_callee(target, a))
        }
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => var_used_only_as_callee(target, body),
        TypedExprKind::If { cond, then_branch, else_branch } => {
            var_used_only_as_callee(target, cond)
                && var_used_only_as_callee(target, then_branch)
                && var_used_only_as_callee(target, else_branch)
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::Try { body, handler: init, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            var_used_only_as_callee(target, init) && var_used_only_as_callee(target, body)
        }
        TypedExprKind::LetRec { bindings, body } => {
            bindings.iter().all(|(_, _, _, e)| var_used_only_as_callee(target, e))
                && var_used_only_as_callee(target, body)
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            es.iter().all(|e| var_used_only_as_callee(target, e))
        }
        TypedExprKind::Match { scrutinee, arms } => {
            var_used_only_as_callee(target, scrutinee)
                && arms.iter().all(|a| {
                    a.guard.as_ref().is_none_or(|g| var_used_only_as_callee(target, g))
                        && var_used_only_as_callee(target, &a.body)
                })
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            var_used_only_as_callee(target, enter)
                && var_used_only_as_callee(target, body)
                && var_used_only_as_callee(target, exit)
        }
        TypedExprKind::CaptureEnv { bindings } => {
            bindings.iter().all(|b| b.lookup_id != target)
        }
    }
}

fn rewrite_origin(expr: &mut TypedExpr, origin: flisp_common::OriginId) {
    expr.origin = origin;
    match &mut expr.kind {
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => rewrite_origin(body, origin),
        TypedExprKind::App { callee, args } => {
            rewrite_origin(callee, origin);
            for a in args {
                rewrite_origin(a, origin);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            rewrite_origin(cond, origin);
            rewrite_origin(then_branch, origin);
            rewrite_origin(else_branch, origin);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::Try { body, handler: init, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            rewrite_origin(init, origin);
            rewrite_origin(body, origin);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, e) in bindings {
                rewrite_origin(e, origin);
            }
            rewrite_origin(body, origin);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                rewrite_origin(e, origin);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            rewrite_origin(scrutinee, origin);
            for a in arms {
                if let Some(g) = &mut a.guard {
                    rewrite_origin(g, origin);
                }
                rewrite_origin(&mut a.body, origin);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            rewrite_origin(enter, origin);
            rewrite_origin(body, origin);
            rewrite_origin(exit, origin);
        }
    }
}

fn collect_referenced_bindings(expr: &TypedExpr, out: &mut HashSet<BindingId>) {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => {
            out.insert(*id);
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                out.insert(b.lookup_id);
            }
        }
        TypedExprKind::Lit(_) => {}
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => collect_referenced_bindings(body, out),
        TypedExprKind::App { callee, args } => {
            collect_referenced_bindings(callee, out);
            for a in args {
                collect_referenced_bindings(a, out);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            collect_referenced_bindings(cond, out);
            collect_referenced_bindings(then_branch, out);
            collect_referenced_bindings(else_branch, out);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::Try { body, handler: init, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            collect_referenced_bindings(init, out);
            collect_referenced_bindings(body, out);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, e) in bindings {
                collect_referenced_bindings(e, out);
            }
            collect_referenced_bindings(body, out);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                collect_referenced_bindings(e, out);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            collect_referenced_bindings(scrutinee, out);
            for a in arms {
                if let Some(g) = &a.guard {
                    collect_referenced_bindings(g, out);
                }
                collect_referenced_bindings(&a.body, out);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            collect_referenced_bindings(enter, out);
            collect_referenced_bindings(body, out);
            collect_referenced_bindings(exit, out);
        }
    }
}

fn visit_pat_binding_ids(pat: &TypedPattern, f: &mut impl FnMut(BindingId)) {
    match pat {
        TypedPattern::Bind(id) => f(*id),
        TypedPattern::Variant { fields, .. } => {
            for p in fields {
                visit_pat_binding_ids(p, f);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, p) in fields {
                visit_pat_binding_ids(p, f);
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

fn visit_all_binding_ids(expr: &TypedExpr, f: &mut impl FnMut(BindingId)) {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => f(*id),
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                f(b.source_id);
                f(b.lookup_id);
            }
        }
        TypedExprKind::Lit(_) => {}
        TypedExprKind::Fn { params, body, .. } => {
            for p in params {
                f(p.id);
            }
            visit_all_binding_ids(body, f);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            for (id, _) in syntax_params {
                f(*id);
            }
            f(env_param.0);
            visit_all_binding_ids(body, f);
        }
        TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => visit_all_binding_ids(body, f),
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            f(*scope_id);
            visit_all_binding_ids(body, f);
        }
        TypedExprKind::App { callee, args } => {
            visit_all_binding_ids(callee, f);
            for a in args {
                visit_all_binding_ids(a, f);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            visit_all_binding_ids(cond, f);
            visit_all_binding_ids(then_branch, f);
            visit_all_binding_ids(else_branch, f);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            f(*id);
            visit_all_binding_ids(init, f);
            visit_all_binding_ids(body, f);
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            f(*err_id);
            visit_all_binding_ids(body, f);
            visit_all_binding_ids(handler, f);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            f(*buf_id);
            visit_all_binding_ids(len, f);
            visit_all_binding_ids(body, f);
        }
        TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            visit_all_binding_ids(init, f);
            visit_all_binding_ids(body, f);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (id, _, _, e) in bindings {
                f(*id);
                visit_all_binding_ids(e, f);
            }
            visit_all_binding_ids(body, f);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                visit_all_binding_ids(e, f);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            visit_all_binding_ids(scrutinee, f);
            for a in arms {
                visit_pat_binding_ids(&a.pattern, f);
                if let Some(g) = &a.guard {
                    visit_all_binding_ids(g, f);
                }
                visit_all_binding_ids(&a.body, f);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            visit_all_binding_ids(enter, f);
            visit_all_binding_ids(body, f);
            visit_all_binding_ids(exit, f);
        }
    }
}

fn can_preserve_expr_ty(expr: &TypedExpr, target: &Type) -> bool {
    if expr.ty == *target || expr.ty == Type::Never {
        return true;
    }
    match &expr.kind {
        TypedExprKind::Fn { .. } => match (&expr.ty, target) {
            (
                Type::Fn { params: ep, arity: ea, rest: er, ret: eret, .. },
                Type::Fn { params: tp, arity: ta, rest: tr, ret: tret, .. },
            ) => ep == tp && ea == ta && er == tr && eret == tret,
            _ => false,
        },
        TypedExprKind::Let { body, .. }
        | TypedExprKind::LetRec { body, .. }
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::WithScratch { body, .. }
        | TypedExprKind::WithTaskScope { body, .. } => can_preserve_expr_ty(body, target),
        TypedExprKind::Begin(es) => es.last().is_some_and(|last| can_preserve_expr_ty(last, target)),
        TypedExprKind::If { then_branch, else_branch, .. } => {
            can_preserve_expr_ty(then_branch, target) && can_preserve_expr_ty(else_branch, target)
        }
        TypedExprKind::Match { arms, .. } => arms.iter().all(|a| can_preserve_expr_ty(&a.body, target)),
        TypedExprKind::Try { body, handler, .. } => {
            can_preserve_expr_ty(body, target) && can_preserve_expr_ty(handler, target)
        }
        _ => false,
    }
}

fn apply_preserved_expr_ty(expr: &mut TypedExpr, target: &Type) {
    if expr.ty == *target || expr.ty == Type::Never {
        return;
    }
    expr.ty = target.clone();
    match &mut expr.kind {
        TypedExprKind::Fn { effect_row, .. } => {
            if let Type::Fn { effects, .. } = target {
                *effect_row = effects.clone();
            }
        }
        TypedExprKind::Let { body, .. }
        | TypedExprKind::LetRec { body, .. }
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::WithScratch { body, .. }
        | TypedExprKind::WithTaskScope { body, .. } => apply_preserved_expr_ty(body, target),
        TypedExprKind::Begin(es) => {
            if let Some(last) = es.last_mut() {
                apply_preserved_expr_ty(last, target);
            }
        }
        TypedExprKind::If { then_branch, else_branch, .. } => {
            apply_preserved_expr_ty(then_branch, target);
            apply_preserved_expr_ty(else_branch, target);
        }
        TypedExprKind::Match { arms, .. } => {
            for a in arms {
                apply_preserved_expr_ty(&mut a.body, target);
            }
        }
        TypedExprKind::Try { body, handler, .. } => {
            apply_preserved_expr_ty(body, target);
            apply_preserved_expr_ty(handler, target);
        }
        _ => {}
    }
}

pub fn partial_eval_module(
    module: &mut TypedModule,
    syms: &mut SymbolInterner,
    max_specializations: usize,
) -> PevalReport {
    let mut pe = PartialEvaluator::new(syms, &module.type_defs, max_specializations);
    pe.optimize_definitions(&mut module.defs);
    pe.report
}
