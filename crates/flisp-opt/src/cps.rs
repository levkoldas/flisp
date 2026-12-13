//! Effect-directed one-pass selective CPS + dynamic extent lowering for standalone targets.
//!
//! Lowers `WithDelimiter`, multi-shot `CallCC`, `(Continuation T)`, `WithExtent`, `WithResource`,
//! and `WithScratch` capture protection directly on monomorphized `TypedModule` IR before SSA
//! lowering, giving all standalone targets (WasmGC, x86-64, AArch64) identical, GC-safe
//! delimited continuations and O(depth) LCA dynamic extent unwinding/rewinding with zero
//! overhead on modules that do not use them.

use flisp_common::{Effect, EffectRow, EffectSet, Fingerprint, OriginId, Sha256, Span, SymbolId, SymbolInterner};
use flisp_ir::{
    BindingId, FieldDef, FnArity, ImportDeclaration, IntWidth, Intrinsic, RecordDef, Type, TypeDef,
    TypeDefKind, TypeId, TypedDef, TypedExpr, TypedExprKind, TypedLiteral, TypedMatchArm,
    TypedParam, TypedPattern, TypedModule,
};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum SnapStep {
    Field { type_id: TypeId, field_idx: usize, field_ty: Type },
    Variant { type_id: TypeId, tag: u32, field_idx: usize },
}

#[derive(Clone, Debug)]
enum SnapSource {
    Direct(BindingId, SymbolId, Type),
    Cell(BindingId, SymbolId, Type),
}

enum MatchSnapInit {
    Let(BindingId, SymbolId, TypedExpr),
    Stmt(TypedExpr),
}

/// Effects available to CPS-transformed functions (everything except `CAPTURE` and `SUSPEND`,
/// which are discharged/lowered away so concurrency and non-concurrency `.flpkg` units produce
/// identical canonical `EffectSet::TOP` linkage signatures).
fn non_capture_effects(eff: EffectSet) -> EffectSet {
    eff.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND)
}

fn non_capture_all() -> EffectRow {
    EffectRow::concrete(EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND))
}

fn hook_fn_type() -> Type {
    Type::Fn {
        params: Vec::new(),
        arity: FnArity::default(),
        rest: None,
        ret: Box::new(Type::Unit),
        effects: non_capture_all(),
    }
}

fn cont_param_ty(arg_ty: Type) -> Type {
    if arg_ty == Type::Never { Type::Unit } else { arg_ty }
}

fn cont_fn_type(arg_ty: Type) -> Type {
    let param_ty = cont_param_ty(arg_ty);
    Type::Fn {
        params: vec![param_ty],
        arity: FnArity::default(),
        rest: None,
        ret: Box::new(Type::Any),
        effects: non_capture_all(),
    }
}

fn has_concrete_capture(row: &EffectRow) -> bool {
    row.concrete.contains(Effect::Capture)
}

fn is_cps_fn_type(ty: &Type) -> bool {
    matches!(ty, Type::Fn { effects, .. } if has_concrete_capture(effects))
}

/// Entry point: lower continuations and dynamic extents in a monomorphized `TypedModule`,
/// also scanning and rewriting any imported `external_declarations` whose signatures use
/// `Capture` or `Continuation`. When `is_object` is true (separate `.flpkg` compilation),
/// exported and imported `EffectSet::TOP` signatures deterministically enable CPS so caller
/// and callee packages always agree on calling convention independently of local `call/cc` use.
/// Returns `true` if any lowering was performed.
pub fn lower_continuations(
    module: &mut TypedModule,
    syms: &mut SymbolInterner,
    external_declarations: &mut [ImportDeclaration],
    is_object: bool,
) -> bool {
    let scan = scan_module(module, external_declarations, is_object);
    if !scan.has_cont && !scan.has_extent {
        return false;
    }

    let (mut max_binding, mut used_bindings) = collect_bindings(module);
    for decl in external_declarations.iter() {
        used_bindings.insert(decl.id.0);
        max_binding = max_binding.max(decl.id.0);
    }
    let mut ctx = CpsCtx::new(module, syms, max_binding + 1, used_bindings, external_declarations);

    if !scan.has_cont {
        // Fast path: extent-only lowering (zero CPS overhead!).
        let defs = std::mem::take(&mut module.defs);
        module.defs = defs
            .into_iter()
            .map(|mut def| {
                def.init = ctx.lower_extent_only(def.init);
                def
            })
            .collect();
        return true;
    }

    // Full effect-directed selective CPS + parent-pointer LCA extent runtime!
    ctx.init_runtime(module);

    let main_sym = ctx.syms.intern("main");
    let eval_entry_sym = ctx.syms.intern("__eval_entry");
    let eval_host_cb_sym = ctx.syms.intern("__flisp_eval_host_cb");
    let mark_susp_k_sym = ctx.syms.intern("__conc_mark_susp_k!");
    let set_task_id_sym = ctx.syms.intern("__conc_set_task_id!");
    let is_ctrl_jump_sym = ctx.syms.intern("__conc_is_ctrl_jump");
    let conc_run_main_sym = ctx.syms.intern("__conc_run_main");

    // Rewrite existing nominal TypeDefs so any `Continuation(T)` or CPS `Fn` fields match!
    let existing_type_count = ctx.existing_type_count;
    let mut rewritten_defs = Vec::with_capacity(existing_type_count);
    for idx in 0..existing_type_count {
        let mut td = module.type_defs[idx].clone();
        ctx.rewrite_typedef(&mut td, module);
        rewritten_defs.push(td);
    }
    for (idx, td) in rewritten_defs.into_iter().enumerate() {
        module.type_defs[idx] = td;
    }

    let orig_defs = std::mem::take(&mut module.defs);
    let mut new_defs = ctx.build_runtime_defs(module);
    let rt_def_count = new_defs.len();

    for mut def in orig_defs {
        let is_direct_entry =
            def.name == main_sym || def.name == eval_entry_sym || def.name == eval_host_cb_sym;
        if def.name == mark_susp_k_sym {
            let expected_ty = def.ty.clone();
            let rewritten_ty = ctx.rewrite_type(&expected_ty, module);
            def.effects = non_capture_effects(def.effects);
            def.ty = rewritten_ty;
            def.init = ctx.build_mark_susp_k_fn(def.span, def.init.origin, module);
        } else if def.name == set_task_id_sym {
            let expected_ty = def.ty.clone();
            let rewritten_ty = ctx.rewrite_type(&expected_ty, module);
            def.effects = non_capture_effects(def.effects);
            def.ty = rewritten_ty;
            def.init = ctx.build_set_task_id_fn(def.span, def.init.origin);
        } else if def.name == is_ctrl_jump_sym {
            let expected_ty = def.ty.clone();
            let rewritten_ty = ctx.rewrite_type(&expected_ty, module);
            def.effects = non_capture_effects(def.effects);
            def.ty = rewritten_ty;
            def.init = ctx.build_is_ctrl_jump_fn(def.span, def.init.origin);
        } else if is_direct_entry {
            def.effects = non_capture_effects(def.effects);
            def.ty = ctx.rewrite_main_type(&def.ty, module);
            def.init = ctx.lower_main_def(def.init, module);
        } else {
            let expected_ty = def.ty.clone();
            let rewritten_ty = ctx.rewrite_type(&expected_ty, module);
            def.effects = non_capture_effects(def.effects);
            def.ty = rewritten_ty;
            let prev_sched = ctx.in_conc_run_main;
            ctx.in_conc_run_main = def.name == conc_run_main_sym;
            def.init = ctx.lower_direct_with_expected(def.init, &expected_ty, module);
            ctx.in_conc_run_main = prev_sched;
        }
        new_defs.push(def);
    }

    // Rewrite imported declaration signatures identically to local definitions so multi-package
    // CPS linking matches `Continuation` records, flattened keyword/rest params, and `Never`.
    for decl in external_declarations.iter_mut() {
        let orig_ty = decl.signature.ty.clone();
        decl.signature.ty = ctx.rewrite_type(&orig_ty, module);
        decl.signature.effects = non_capture_effects(decl.signature.effects);
        if let Some(entry) = &mut decl.signature.entry {
            let r_params: Vec<Type> =
                entry.params.iter().map(|p| ctx.rewrite_type(p, module)).collect();
            let r_ret = ctx.rewrite_type(&entry.ret, module);
            if is_cps_fn_type(&orig_ty) {
                let mut cps_params = r_params;
                cps_params.push(cont_fn_type(r_ret));
                entry.params = cps_params;
                entry.ret = Type::Any;
                entry.effects = EffectSet::TOP.without(EffectSet::CAPTURE).without(EffectSet::SUSPEND);
            } else {
                entry.params = r_params;
                entry.ret = r_ret;
                entry.effects = non_capture_effects(entry.effects);
            }
        }
    }

    // If lowering was pure closure-passing CPS (no delimiter/extent/continuation runtime defs
    // or synthesized TypeDefs referenced by any user def, declaration, or rewritten TypeDef),
    // prune unused CPS runtime globals and/or synthesized TypeDefs independently so `.flpkg`
    // initializers stay zero-overhead without leaving dangling TypeIds in user TypeDefs.
    if rt_def_count > 0 {
        let rt_bids: HashSet<BindingId> = new_defs[..rt_def_count].iter().map(|d| d.id).collect();
        let (rt_defs_used, rt_types_used) = user_defs_use_cps_runtime(
            &new_defs[rt_def_count..],
            external_declarations,
            &module.type_defs,
            existing_type_count,
            &rt_bids,
        );
        if !rt_defs_used {
            new_defs.drain(0..rt_def_count);
        }
        if !rt_types_used {
            module.type_defs.truncate(existing_type_count);
        }
    }

    // Restore accurate tail-position flags on all CPS-synthesized calls so
    // continuation invocations `(k v)` and CPS tail calls lower to proper
    // `TailCallDirect`/`TailCallIndirect` (O(1) native/WasmGC stack space).
    let _ = ctx.runtime_def_count;
    for def in &mut new_defs {
        mark_tail_calls(&mut def.init, true);
    }
    module.defs = new_defs;
    true
}

fn type_uses_rt_tid(
    ty: &Type,
    min_rt_tid: u32,
    type_defs: &[TypeDef],
    visiting: &mut HashSet<TypeId>,
) -> bool {
    match ty {
        Type::Named { def, args } => {
            if def.0 >= min_rt_tid
                || args.iter().any(|a| type_uses_rt_tid(a, min_rt_tid, type_defs, visiting))
            {
                return true;
            }
            if visiting.insert(*def) {
                if let Some(td) = type_defs.get(def.0 as usize) {
                    let hit = match td.kind.effective() {
                        TypeDefKind::Record(r) => r
                            .fields
                            .iter()
                            .any(|f| type_uses_rt_tid(&f.ty, min_rt_tid, type_defs, visiting)),
                        TypeDefKind::Sum(s) => s.variants.iter().any(|v| {
                            v.fields
                                .iter()
                                .any(|f| type_uses_rt_tid(f, min_rt_tid, type_defs, visiting))
                        }),
                        TypeDefKind::Opaque { .. } => false,
                    };
                    if hit {
                        return true;
                    }
                }
            }
            false
        }
        Type::Cell(t)
        | Type::Buffer(t)
        | Type::Array { elem: t, .. }
        | Type::Slice(t)
        | Type::ReadSlice(t)
        | Type::FrozenBuffer(t)
        | Type::ScratchSlice { elem: t, .. }
        | Type::Continuation(t)
        | Type::Channel(t)
        | Type::Task(t) => type_uses_rt_tid(t, min_rt_tid, type_defs, visiting),
        Type::Fn { params, rest, ret, .. } => {
            params.iter().any(|p| type_uses_rt_tid(p, min_rt_tid, type_defs, visiting))
                || rest
                    .as_ref()
                    .is_some_and(|r| type_uses_rt_tid(r, min_rt_tid, type_defs, visiting))
                || type_uses_rt_tid(ret, min_rt_tid, type_defs, visiting)
        }
        _ => false,
    }
}

fn expr_uses_cps_runtime(
    expr: &TypedExpr,
    rt_bids: &HashSet<BindingId>,
    min_rt_tid: u32,
    type_defs: &[TypeDef],
    defs_used: &mut bool,
    types_used: &mut bool,
) {
    if !*types_used && type_uses_rt_tid(&expr.ty, min_rt_tid, type_defs, &mut HashSet::new()) {
        *types_used = true;
    }
    if *defs_used && *types_used {
        return;
    }
    match &expr.kind {
        TypedExprKind::Var { id, type_args, .. } => {
            if rt_bids.contains(id) {
                *defs_used = true;
                *types_used = true;
            }
            if !*types_used
                && type_args
                    .iter()
                    .any(|t| type_uses_rt_tid(t, min_rt_tid, type_defs, &mut HashSet::new()))
            {
                *types_used = true;
            }
        }
        TypedExprKind::Lit(_) => {}
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                if rt_bids.contains(&b.lookup_id) {
                    *defs_used = true;
                    *types_used = true;
                }
                if !*types_used
                    && type_uses_rt_tid(&b.ty, min_rt_tid, type_defs, &mut HashSet::new())
                {
                    *types_used = true;
                }
            }
        }
        TypedExprKind::Fn { params, ret_ty, body, .. } => {
            if !*types_used
                && (params
                    .iter()
                    .any(|p| type_uses_rt_tid(&p.ty, min_rt_tid, type_defs, &mut HashSet::new()))
                    || type_uses_rt_tid(ret_ty, min_rt_tid, type_defs, &mut HashSet::new()))
            {
                *types_used = true;
            }
            expr_uses_cps_runtime(body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::App { callee, args } => {
            expr_uses_cps_runtime(callee, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            for a in args {
                expr_uses_cps_runtime(a, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            expr_uses_cps_runtime(cond, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(then_branch, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(else_branch, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::Let { init, body, .. } => {
            expr_uses_cps_runtime(init, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, ty, init) in bindings {
                if !*types_used && type_uses_rt_tid(ty, min_rt_tid, type_defs, &mut HashSet::new()) {
                    *types_used = true;
                }
                expr_uses_cps_runtime(init, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            }
            expr_uses_cps_runtime(body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::Begin(es) => {
            for e in es {
                expr_uses_cps_runtime(e, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            }
        }
        TypedExprKind::Intrinsic { args, type_args, .. } => {
            if !*types_used
                && type_args
                    .iter()
                    .any(|t| type_uses_rt_tid(t, min_rt_tid, type_defs, &mut HashSet::new()))
            {
                *types_used = true;
            }
            for a in args {
                expr_uses_cps_runtime(a, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            }
        }
        TypedExprKind::MakeRecord { type_id, fields, .. }
        | TypedExprKind::MakeVariant { type_id, fields, .. } => {
            if type_id.0 >= min_rt_tid {
                *types_used = true;
            }
            for f in fields {
                expr_uses_cps_runtime(f, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::WithTaskScope { body: target, .. } => {
            expr_uses_cps_runtime(target, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::TryCast { value, target_ty }
        | TypedExprKind::Expect { value, target_ty } => {
            if !*types_used
                && type_uses_rt_tid(target_ty, min_rt_tid, type_defs, &mut HashSet::new())
            {
                *types_used = true;
            }
            expr_uses_cps_runtime(value, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::FieldSet { target, value, .. } => {
            expr_uses_cps_runtime(target, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(value, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            expr_uses_cps_runtime(scrutinee, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            for a in arms {
                if let Some(g) = &a.guard {
                    expr_uses_cps_runtime(g, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
                }
                expr_uses_cps_runtime(&a.body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            }
        }
        TypedExprKind::Try { body, err_ty, handler, .. } => {
            if !*types_used && type_uses_rt_tid(err_ty, min_rt_tid, type_defs, &mut HashSet::new()) {
                *types_used = true;
            }
            expr_uses_cps_runtime(body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(handler, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            expr_uses_cps_runtime(enter, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(exit, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::WithScratch { len, body, elem_ty, .. } => {
            if !*types_used
                && type_uses_rt_tid(elem_ty, min_rt_tid, type_defs, &mut HashSet::new())
            {
                *types_used = true;
            }
            expr_uses_cps_runtime(len, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::Vau { ret_ty, body, .. } => {
            if !*types_used && type_uses_rt_tid(ret_ty, min_rt_tid, type_defs, &mut HashSet::new()) {
                *types_used = true;
            }
            expr_uses_cps_runtime(body, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            expr_uses_cps_runtime(operative, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
            expr_uses_cps_runtime(env, rt_bids, min_rt_tid, type_defs, defs_used, types_used);
        }
    }
}

fn user_defs_use_cps_runtime(
    user_defs: &[TypedDef],
    external_declarations: &[ImportDeclaration],
    type_defs: &[TypeDef],
    existing_type_count: usize,
    rt_bids: &HashSet<BindingId>,
) -> (bool, bool) {
    let min_rt_tid = existing_type_count as u32;
    let mut defs_used = false;
    let mut types_used = false;

    for td in &type_defs[..existing_type_count] {
        let hit = match td.kind.effective() {
            TypeDefKind::Record(r) => r
                .fields
                .iter()
                .any(|f| type_uses_rt_tid(&f.ty, min_rt_tid, type_defs, &mut HashSet::new())),
            TypeDefKind::Sum(s) => s.variants.iter().any(|v| {
                v.fields
                    .iter()
                    .any(|f| type_uses_rt_tid(f, min_rt_tid, type_defs, &mut HashSet::new()))
            }),
            TypeDefKind::Opaque { .. } => false,
        };
        if hit {
            types_used = true;
            break;
        }
    }
    if !types_used {
        for decl in external_declarations {
            if type_uses_rt_tid(&decl.signature.ty, min_rt_tid, type_defs, &mut HashSet::new()) {
                types_used = true;
                break;
            }
            if let Some(entry) = &decl.signature.entry {
                if entry
                    .params
                    .iter()
                    .any(|p| type_uses_rt_tid(p, min_rt_tid, type_defs, &mut HashSet::new()))
                    || type_uses_rt_tid(&entry.ret, min_rt_tid, type_defs, &mut HashSet::new())
                {
                    types_used = true;
                    break;
                }
            }
        }
    }
    for def in user_defs {
        if !types_used && type_uses_rt_tid(&def.ty, min_rt_tid, type_defs, &mut HashSet::new()) {
            types_used = true;
        }
        expr_uses_cps_runtime(
            &def.init,
            rt_bids,
            min_rt_tid,
            type_defs,
            &mut defs_used,
            &mut types_used,
        );
        if defs_used && types_used {
            break;
        }
    }
    (defs_used, types_used || defs_used)
}

/// Recompute `is_tail` across an AST after CPS rewriting.
fn mark_tail_calls(expr: &mut TypedExpr, in_tail: bool) {
    expr.is_tail = in_tail;
    match &mut expr.kind {
        TypedExprKind::Lit(_)
        | TypedExprKind::Var { .. }
        | TypedExprKind::CaptureEnv { .. } => {}
        TypedExprKind::Fn { body, .. } | TypedExprKind::Vau { body, .. } => {
            mark_tail_calls(body, true);
        }
        TypedExprKind::App { callee, args } => {
            mark_tail_calls(callee, false);
            for arg in args {
                mark_tail_calls(arg, false);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            mark_tail_calls(cond, false);
            mark_tail_calls(then_branch, in_tail);
            mark_tail_calls(else_branch, in_tail);
        }
        TypedExprKind::Let { init, body, .. } => {
            mark_tail_calls(init, false);
            mark_tail_calls(body, in_tail);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, init) in bindings {
                mark_tail_calls(init, false);
            }
            mark_tail_calls(body, in_tail);
        }
        TypedExprKind::Begin(exprs) => {
            let last = exprs.len().saturating_sub(1);
            for (i, e) in exprs.iter_mut().enumerate() {
                mark_tail_calls(e, in_tail && i == last);
            }
        }
        TypedExprKind::Intrinsic { args, .. }
        | TypedExprKind::MakeRecord { fields: args, .. }
        | TypedExprKind::MakeVariant { fields: args, .. } => {
            for a in args {
                mark_tail_calls(a, false);
            }
        }
        TypedExprKind::FieldGet { target, .. } => mark_tail_calls(target, false),
        TypedExprKind::FieldSet { target, value, .. } => {
            mark_tail_calls(target, false);
            mark_tail_calls(value, false);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            mark_tail_calls(scrutinee, false);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    mark_tail_calls(g, false);
                }
                mark_tail_calls(&mut arm.body, in_tail);
            }
        }
        TypedExprKind::Raise(inner)
        | TypedExprKind::WithDelimiter { body: inner }
        | TypedExprKind::CallCC { func: inner }
        | TypedExprKind::WithTaskScope { body: inner, .. }
        | TypedExprKind::TryCast { value: inner, .. }
        | TypedExprKind::Expect { value: inner, .. } => {
            mark_tail_calls(inner, false);
        }
        TypedExprKind::Try { body, handler, .. } => {
            mark_tail_calls(body, false);
            mark_tail_calls(handler, in_tail);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            mark_tail_calls(enter, false);
            mark_tail_calls(body, false);
            mark_tail_calls(exit, false);
        }
        TypedExprKind::WithScratch { len, body, .. } => {
            mark_tail_calls(len, false);
            mark_tail_calls(body, false);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            mark_tail_calls(operative, false);
            mark_tail_calls(env, false);
        }
    }
}

struct ModuleScan {
    has_cont: bool,
    has_extent: bool,
}

fn scan_module(
    module: &TypedModule,
    external_declarations: &[ImportDeclaration],
    is_object: bool,
) -> ModuleScan {
    let mut scan = ModuleScan { has_cont: false, has_extent: false };
    let mut visiting = HashSet::new();
    for decl in external_declarations {
        scan_type(&decl.signature.ty, &module.type_defs, is_object, &mut visiting, &mut scan);
        if let Some(entry) = &decl.signature.entry {
            if (entry.effects.contains(Effect::Capture) && entry.effects != EffectSet::TOP)
                || (is_object && is_cps_fn_type(&decl.signature.ty))
            {
                scan.has_cont = true;
            }
            for p in &entry.params {
                scan_type(p, &module.type_defs, is_object, &mut visiting, &mut scan);
            }
            scan_type(&entry.ret, &module.type_defs, is_object, &mut visiting, &mut scan);
        }
        if scan.has_cont && scan.has_extent {
            return scan;
        }
    }
    for def in &module.defs {
        let include_top = is_object && def.exported;
        if def.effects.contains(Effect::Capture) && (include_top || def.effects != EffectSet::TOP) {
            scan.has_cont = true;
        }
        scan_type(&def.ty, &module.type_defs, include_top, &mut visiting, &mut scan);
        scan_expr(&def.init, &module.type_defs, &mut visiting, &mut scan);
        if scan.has_cont && scan.has_extent {
            break;
        }
    }
    scan
}

fn scan_type(
    ty: &Type,
    type_defs: &[TypeDef],
    include_top: bool,
    visiting: &mut HashSet<TypeId>,
    scan: &mut ModuleScan,
) {
    match ty {
        Type::Continuation(_) => scan.has_cont = true,
        Type::Cell(t)
        | Type::Buffer(t)
        | Type::Array { elem: t, .. }
        | Type::Slice(t)
        | Type::ReadSlice(t)
        | Type::FrozenBuffer(t)
        | Type::ScratchSlice { elem: t, .. }
        | Type::Channel(t)
        | Type::Task(t) => scan_type(t, type_defs, include_top, visiting, scan),
        Type::Fn { params, rest, ret, effects, .. } => {
            if has_concrete_capture(effects) && (include_top || effects.concrete != EffectSet::TOP) {
                scan.has_cont = true;
            }
            for p in params {
                scan_type(p, type_defs, include_top, visiting, scan);
            }
            if let Some(r) = rest {
                scan_type(r, type_defs, include_top, visiting, scan);
            }
            scan_type(ret, type_defs, include_top, visiting, scan);
        }
        Type::Named { def, args } => {
            for a in args {
                scan_type(a, type_defs, include_top, visiting, scan);
            }
            if visiting.insert(*def) {
                if let Some(td) = type_defs.get(def.0 as usize) {
                    match td.kind.effective() {
                        TypeDefKind::Record(r) => {
                            for f in &r.fields {
                                scan_type(&f.ty, type_defs, include_top, visiting, scan);
                            }
                        }
                        TypeDefKind::Sum(s) => {
                            for v in &s.variants {
                                for f in &v.fields {
                                    scan_type(f, type_defs, include_top, visiting, scan);
                                }
                            }
                        }
                        TypeDefKind::Opaque { .. } => {}
                    }
                }
                visiting.remove(def);
            }
        }
        _ => {}
    }
}

fn scan_expr(
    expr: &TypedExpr,
    type_defs: &[TypeDef],
    visiting: &mut HashSet<TypeId>,
    scan: &mut ModuleScan,
) {
    scan_type(&expr.ty, type_defs, false, visiting, scan);
    match &expr.kind {
        TypedExprKind::WithDelimiter { body } => {
            scan.has_cont = true;
            scan_expr(body, type_defs, visiting, scan);
        }
        TypedExprKind::CallCC { func } => {
            scan.has_cont = true;
            scan_expr(func, type_defs, visiting, scan);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            scan.has_extent = true;
            scan_expr(enter, type_defs, visiting, scan);
            scan_expr(body, type_defs, visiting, scan);
            scan_expr(exit, type_defs, visiting, scan);
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
        TypedExprKind::Fn { params, ret_ty, body, .. } => {
            for p in params {
                scan_type(&p.ty, type_defs, false, visiting, scan);
            }
            scan_type(ret_ty, type_defs, false, visiting, scan);
            scan_expr(body, type_defs, visiting, scan);
        }
        TypedExprKind::App { callee, args } => {
            scan_expr(callee, type_defs, visiting, scan);
            for a in args {
                scan_expr(a, type_defs, visiting, scan);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            scan_expr(cond, type_defs, visiting, scan);
            scan_expr(then_branch, type_defs, visiting, scan);
            scan_expr(else_branch, type_defs, visiting, scan);
        }
        TypedExprKind::Let { init, body, .. } => {
            scan_expr(init, type_defs, visiting, scan);
            scan_expr(body, type_defs, visiting, scan);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, ty, init) in bindings {
                scan_type(ty, type_defs, false, visiting, scan);
                scan_expr(init, type_defs, visiting, scan);
            }
            scan_expr(body, type_defs, visiting, scan);
        }
        TypedExprKind::Begin(es) => {
            for e in es {
                scan_expr(e, type_defs, visiting, scan);
            }
        }
        TypedExprKind::Intrinsic { args, .. }
        | TypedExprKind::MakeRecord { fields: args, .. }
        | TypedExprKind::MakeVariant { fields: args, .. } => {
            for a in args {
                scan_expr(a, type_defs, visiting, scan);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => scan_expr(target, type_defs, visiting, scan),
        TypedExprKind::FieldSet { target, value, .. } => {
            scan_expr(target, type_defs, visiting, scan);
            scan_expr(value, type_defs, visiting, scan);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            scan_expr(scrutinee, type_defs, visiting, scan);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    scan_expr(g, type_defs, visiting, scan);
                }
                scan_expr(&arm.body, type_defs, visiting, scan);
            }
        }
        TypedExprKind::Try { body, err_ty, handler, .. } => {
            scan_type(err_ty, type_defs, false, visiting, scan);
            scan_expr(body, type_defs, visiting, scan);
            scan_expr(handler, type_defs, visiting, scan);
        }
        TypedExprKind::WithScratch { len, body, .. } => {
            scan_expr(len, type_defs, visiting, scan);
            scan_expr(body, type_defs, visiting, scan);
        }
        TypedExprKind::WithTaskScope { body, .. } | TypedExprKind::Vau { body, .. } => {
            scan_expr(body, type_defs, visiting, scan);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            scan_expr(operative, type_defs, visiting, scan);
            scan_expr(env, type_defs, visiting, scan);
        }
    }
}

fn collect_bindings(module: &TypedModule) -> (u32, HashSet<u32>) {
    let mut max_id = 0u32;
    let mut used = HashSet::new();
    for def in &module.defs {
        max_id = max_id.max(def.id.0);
        used.insert(def.id.0);
        visit_bindings(&def.init, &mut max_id, &mut used);
    }
    (max_id, used)
}

fn mark_binding(id: BindingId, max_id: &mut u32, used: &mut HashSet<u32>) {
    *max_id = (*max_id).max(id.0);
    used.insert(id.0);
}

fn visit_bindings(expr: &TypedExpr, max_id: &mut u32, used: &mut HashSet<u32>) {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => mark_binding(*id, max_id, used),
        TypedExprKind::Fn { params, body, .. } => {
            for p in params {
                mark_binding(p.id, max_id, used);
            }
            visit_bindings(body, max_id, used);
        }
        TypedExprKind::App { callee, args } => {
            visit_bindings(callee, max_id, used);
            for a in args {
                visit_bindings(a, max_id, used);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            visit_bindings(cond, max_id, used);
            visit_bindings(then_branch, max_id, used);
            visit_bindings(else_branch, max_id, used);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            mark_binding(*id, max_id, used);
            visit_bindings(init, max_id, used);
            visit_bindings(body, max_id, used);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (id, _, _, init) in bindings {
                mark_binding(*id, max_id, used);
                visit_bindings(init, max_id, used);
            }
            visit_bindings(body, max_id, used);
        }
        TypedExprKind::Begin(es) => {
            for e in es {
                visit_bindings(e, max_id, used);
            }
        }
        TypedExprKind::Intrinsic { args, .. }
        | TypedExprKind::MakeRecord { fields: args, .. }
        | TypedExprKind::MakeVariant { fields: args, .. } => {
            for a in args {
                visit_bindings(a, max_id, used);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => visit_bindings(target, max_id, used),
        TypedExprKind::FieldSet { target, value, .. } => {
            visit_bindings(target, max_id, used);
            visit_bindings(value, max_id, used);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            visit_bindings(scrutinee, max_id, used);
            for arm in arms {
                visit_pattern_bindings(&arm.pattern, max_id, used);
                if let Some(g) = &arm.guard {
                    visit_bindings(g, max_id, used);
                }
                visit_bindings(&arm.body, max_id, used);
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            mark_binding(*err_id, max_id, used);
            visit_bindings(body, max_id, used);
            visit_bindings(handler, max_id, used);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            visit_bindings(enter, max_id, used);
            visit_bindings(body, max_id, used);
            visit_bindings(exit, max_id, used);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            mark_binding(*buf_id, max_id, used);
            visit_bindings(len, max_id, used);
            visit_bindings(body, max_id, used);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            mark_binding(*scope_id, max_id, used);
            visit_bindings(body, max_id, used);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            for (id, _) in syntax_params {
                mark_binding(*id, max_id, used);
            }
            mark_binding(env_param.0, max_id, used);
            visit_bindings(body, max_id, used);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            visit_bindings(operative, max_id, used);
            visit_bindings(env, max_id, used);
        }
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn visit_pattern_bindings(pat: &flisp_ir::TypedPattern, max_id: &mut u32, used: &mut HashSet<u32>) {
    match pat {
        flisp_ir::TypedPattern::Bind(id) => {
            *max_id = (*max_id).max(id.0);
            used.insert(id.0);
        }
        flisp_ir::TypedPattern::Variant { fields, .. } => {
            for f in fields {
                visit_pattern_bindings(f, max_id, used);
            }
        }
        flisp_ir::TypedPattern::Record(fields) => {
            for (_, f) in fields {
                visit_pattern_bindings(f, max_id, used);
            }
        }
        flisp_ir::TypedPattern::Wildcard | flisp_ir::TypedPattern::Literal(_) => {}
    }
}

/// Checks whether an expression requires CPS evaluation (contains capture-producing forms
/// or calls a CPS function / continuation).
fn expr_needs_cps(expr: &TypedExpr) -> bool {
    match &expr.kind {
        TypedExprKind::WithDelimiter { .. } | TypedExprKind::CallCC { .. } => true,
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            // In CPS mode, every `WithExtent` participates in the LCA extent tree!
            let _ = (enter, body, exit);
            true
        }
        TypedExprKind::App { callee, args } => {
            matches!(callee.ty, Type::Continuation(_))
                || is_cps_fn_type(&callee.ty)
                || expr_needs_cps(callee)
                || args.iter().any(expr_needs_cps)
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            expr_needs_cps(cond) || expr_needs_cps(then_branch) || expr_needs_cps(else_branch)
        }
        TypedExprKind::Let { init, body, .. } => expr_needs_cps(init) || expr_needs_cps(body),
        TypedExprKind::LetRec { bindings, body } => {
            bindings.iter().any(|(_, _, _, init)| expr_needs_cps(init)) || expr_needs_cps(body)
        }
        TypedExprKind::Begin(es) => es.iter().any(expr_needs_cps),
        TypedExprKind::Intrinsic { args, .. }
        | TypedExprKind::MakeRecord { fields: args, .. }
        | TypedExprKind::MakeVariant { fields: args, .. } => args.iter().any(expr_needs_cps),
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => expr_needs_cps(target),
        TypedExprKind::FieldSet { target, value, .. } => {
            expr_needs_cps(target) || expr_needs_cps(value)
        }
        TypedExprKind::Match { scrutinee, arms } => {
            expr_needs_cps(scrutinee)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(expr_needs_cps) || expr_needs_cps(&a.body)
                })
        }
        TypedExprKind::Try { body, handler, .. } => {
            // Even if body doesn't directly capture, if it raises while inside dynamic extents
            // our `Try` unwinds extents via `__cps_transition`!
            expr_needs_cps(body) || expr_needs_cps(handler)
        }
        TypedExprKind::WithScratch { len, body, .. } => {
            expr_needs_cps(len) || expr_needs_cps(body)
        }
        TypedExprKind::WithTaskScope { body, .. } => expr_needs_cps(body),
        TypedExprKind::Operate { operative, env, .. } => {
            expr_needs_cps(operative) || expr_needs_cps(env)
        }
        // Lambdas/values themselves do not suspend the surrounding expression.
        TypedExprKind::Lit(_)
        | TypedExprKind::Var { .. }
        | TypedExprKind::Fn { .. }
        | TypedExprKind::Vau { .. }
        | TypedExprKind::CaptureEnv { .. } => false,
    }
}

/// One-pass Danvy-Filinski hybrid continuation (meta-level or reified runtime closure).
enum Cont<'a> {
    Meta(Box<dyn FnOnce(&mut CpsCtx<'a>, &mut TypedModule, TypedExpr) -> TypedExpr + 'a>),
    Obj(TypedExpr),
}

#[derive(Clone)]
struct RuntimeIds {
    delim_tid: TypeId,
    extent_tid: TypeId,
    ctrl_jump_tid: TypeId,
    nop_bid: BindingId,
    nop_sym: SymbolId,
    root_ext_bid: BindingId,
    root_ext_sym: SymbolId,
    root_delim_bid: BindingId,
    root_delim_sym: SymbolId,
    cur_ext_bid: BindingId,
    cur_ext_sym: SymbolId,
    next_id_bid: BindingId,
    next_id_sym: SymbolId,
    cur_delim_bid: BindingId,
    cur_delim_sym: SymbolId,
    cur_task_bid: BindingId,
    cur_task_sym: SymbolId,
    scratch_depth_bid: BindingId,
    scratch_depth_sym: SymbolId,
    susp_k_bid: BindingId,
    susp_k_sym: SymbolId,
    is_ctrl_jump_bid: BindingId,
    is_ctrl_jump_sym: SymbolId,
    push_ext_bid: BindingId,
    push_ext_sym: SymbolId,
    push_try_ext_bid: BindingId,
    push_try_ext_sym: SymbolId,
    pop_ext_bid: BindingId,
    pop_ext_sym: SymbolId,
    check_cap_bid: BindingId,
    check_cap_sym: SymbolId,
    rewind_bid: BindingId,
    rewind_sym: SymbolId,
    transition_bid: BindingId,
    transition_sym: SymbolId,
    run_handlers_bid: BindingId,
    run_handlers_sym: SymbolId,
}

struct CpsCtx<'a> {
    syms: &'a mut SymbolInterner,
    next_binding: u32,
    used_bindings: HashSet<u32>,
    existing_type_count: usize,
    runtime_def_count: usize,
    rt: Option<RuntimeIds>,
    cont_types: HashMap<Type, TypeId>,
    /// Original (pre-rewrite) field types of records and variants so we can coerce fields accurately.
    orig_record_fields: HashMap<TypeId, Vec<Type>>,
    orig_variant_fields: HashMap<(TypeId, u32), Vec<Type>>,
    /// Original (pre-rewrite) types of top-level defs so effect-widened `Var` references
    /// to direct (non-CPS) functions never mismatch the callee's actual ABI.
    orig_def_types: HashMap<BindingId, Type>,
    /// True while lowering `__conc_run_main`, whose scheduler `try` must catch non-scheduler
    /// `__CpsCtrlJump` escapes (e.g., from try-child fibers targeting a parked user delimiter).
    in_conc_run_main: bool,
}

impl<'a> CpsCtx<'a> {
    fn new(
        module: &TypedModule,
        syms: &'a mut SymbolInterner,
        next_binding: u32,
        used_bindings: HashSet<u32>,
        external_declarations: &[ImportDeclaration],
    ) -> Self {
        let mut orig_record_fields = HashMap::new();
        let mut orig_variant_fields = HashMap::new();
        for td in &module.type_defs {
            match td.kind.effective() {
                TypeDefKind::Record(r) => {
                    orig_record_fields.insert(td.id, r.fields.iter().map(|f| f.ty.clone()).collect());
                }
                TypeDefKind::Sum(s) => {
                    for v in &s.variants {
                        orig_variant_fields.insert((td.id, v.tag), v.fields.clone());
                    }
                }
                TypeDefKind::Opaque { .. } => {}
            }
        }
        let mut orig_def_types = HashMap::new();
        for decl in external_declarations {
            orig_def_types.insert(decl.id, decl.signature.ty.clone());
        }
        for d in &module.defs {
            orig_def_types.insert(d.id, d.ty.clone());
        }
        Self {
            syms,
            next_binding,
            used_bindings,
            existing_type_count: module.type_defs.len(),
            runtime_def_count: 0,
            rt: None,
            cont_types: HashMap::new(),
            orig_record_fields,
            orig_variant_fields,
            orig_def_types,
            in_conc_run_main: false,
        }
    }

    fn fresh_bid(&mut self) -> BindingId {
        let id = BindingId(self.next_binding);
        self.next_binding += 1;
        id
    }

    /// Allocate a `BindingId` within the standalone native static global table (`0..8192`).
    fn fresh_global_bid(&mut self) -> BindingId {
        for cand in (1u32..8192).rev() {
            if self.used_bindings.insert(cand) {
                return BindingId(cand);
            }
        }
        self.fresh_bid()
    }

    fn fresh_var(&mut self, prefix: &str) -> (BindingId, SymbolId) {
        let id = self.fresh_bid();
        let sym = self.syms.intern(&format!("{prefix}_{}", id.0));
        (id, sym)
    }

    fn hash_type_canonical(ty: &Type, type_defs: &[TypeDef], h: &mut Sha256) {
        match ty {
            Type::Unit => h.update(&[0]),
            Type::Bool => h.update(&[1]),
            Type::Never => h.update(&[2]),
            Type::Char => h.update(&[3]),
            Type::Int(w) => h.update(&[4, *w as u8]),
            Type::Float(w) => h.update(&[5, *w as u8]),
            Type::BigInt => h.update(&[6]),
            Type::String => h.update(&[7]),
            Type::Symbol => h.update(&[8]),
            Type::Datum => h.update(&[9]),
            Type::Syntax => h.update(&[10]),
            Type::Any => h.update(&[11]),
            Type::Environment => h.update(&[12]),
            Type::Operative => h.update(&[13]),
            Type::Cell(t) => {
                h.update(&[14]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::Buffer(t) => {
                h.update(&[15]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::Array { len, elem } => {
                h.update(&[16]);
                h.update_u64(*len);
                Self::hash_type_canonical(elem, type_defs, h);
            }
            Type::Slice(t) => {
                h.update(&[17]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::ReadSlice(t) => {
                h.update(&[18]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::FrozenBuffer(t) => {
                h.update(&[19]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::ScratchSlice { region, elem } => {
                h.update(&[20]);
                h.update_u32(region.0);
                Self::hash_type_canonical(elem, type_defs, h);
            }
            Type::Continuation(t) => {
                h.update(&[21]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::Channel(t) => {
                h.update(&[22]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::Task(t) => {
                h.update(&[23]);
                Self::hash_type_canonical(t, type_defs, h);
            }
            Type::TaskScope => h.update(&[24]),
            Type::Handle(hk) => h.update(&[25, *hk as u8]),
            Type::Fn { params, arity, rest, ret, effects } => {
                h.update(&[26]);
                h.update_u32(params.len() as u32);
                for p in params {
                    Self::hash_type_canonical(p, type_defs, h);
                }
                h.update_u32(arity.optional as u32);
                h.update_u32(arity.keys.len() as u32);
                h.update_u32(arity.nullable_payloads.len() as u32);
                for &slot in &arity.nullable_payloads {
                    h.update_u32(slot);
                }
                if let Some(r) = rest {
                    h.update(&[1]);
                    Self::hash_type_canonical(r, type_defs, h);
                } else {
                    h.update(&[0]);
                }
                Self::hash_type_canonical(ret, type_defs, h);
                h.update_u32(effects.concrete.bits() as u32);
            }
            Type::Named { def, args } => {
                h.update(&[27]);
                if let Some(td) = type_defs.get(def.0 as usize) {
                    h.update(&td.identity.0);
                } else {
                    h.update_u32(def.0);
                }
                h.update_u32(args.len() as u32);
                for a in args {
                    Self::hash_type_canonical(a, type_defs, h);
                }
            }
            Type::GenericParam(idx) => {
                h.update(&[28]);
                h.update_u32(*idx);
            }
            Type::Var(v) => {
                h.update(&[29]);
                h.update_u32(v.0);
            }
        }
    }

    fn push_record_type(
        &mut self,
        module: &mut TypedModule,
        name: &str,
        identity: Fingerprint,
        fields: Vec<(&str, Type, bool)>,
    ) -> TypeId {
        let tid = TypeId(module.type_defs.len() as u32);
        let sym = self.syms.intern(name);
        let rec_fields = fields
            .into_iter()
            .map(|(fname, ty, mutable)| FieldDef {
                name: self.syms.intern(fname),
                ty,
                mutable,
            })
            .collect();
        module.type_defs.push(TypeDef {
            id: tid,
            identity,
            abi_identity: identity,
            name: sym,
            type_params: Vec::new(),
            kind: TypeDefKind::Record(RecordDef { fields: rec_fields }),
            derived_eq: false,
            is_sendable: false,
        });
        tid
    }

    fn init_runtime(&mut self, module: &mut TypedModule) {
        let delim_tid = self.push_record_type(
            module,
            "__CpsDelim",
            TypeDef::declaration_identity("__flisp_cps_rt", "__CpsDelim", 0),
            vec![
                ("active", Type::Bool, true),
                ("base_depth", Type::Int(IntWidth::I64), false),
                ("task_id", Type::Int(IntWidth::I64), false),
                ("id", Type::Int(IntWidth::I64), false),
            ],
        );
        let delim_ty = Type::Named { def: delim_tid, args: Vec::new() };
        let extent_tid = self.push_record_type(
            module,
            "__CpsExtent",
            TypeDef::declaration_identity("__flisp_cps_rt", "__CpsExtent", 0),
            vec![
                ("id", Type::Int(IntWidth::I64), false),
                ("depth", Type::Int(IntWidth::I64), false),
                ("protected", Type::Bool, false),
                ("enter", hook_fn_type(), false),
                ("exit", hook_fn_type(), false),
                ("parent", Type::Any, false),
                ("has_handler", Type::Bool, false),
                ("handler_wrap", Type::Any, false),
            ],
        );
        let ctrl_jump_tid = self.push_record_type(
            module,
            "__CpsCtrlJump",
            TypeDef::declaration_identity("__flisp_cps_rt", "__CpsCtrlJump", 0),
            vec![
                ("kind", Type::Int(IntWidth::I64), false),
                ("target_depth", Type::Int(IntWidth::I64), false),
                ("target_delim", delim_ty, false),
                (
                    "thunk",
                    Type::Fn {
                        params: Vec::new(),
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Any),
                        effects: non_capture_all(),
                    },
                    false,
                ),
            ],
        );
        let (nop_bid, nop_sym) = (self.fresh_bid(), self.syms.intern("__cps_nop"));
        let (root_ext_bid, root_ext_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_root_ext"));
        let (root_delim_bid, root_delim_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_root_delim"));
        let (cur_ext_bid, cur_ext_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_cur_ext"));
        let (next_id_bid, next_id_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_next_id"));
        let (cur_delim_bid, cur_delim_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_cur_delim"));
        let (cur_task_bid, cur_task_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_cur_task_id"));
        let (scratch_depth_bid, scratch_depth_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_scratch_depth"));
        let (susp_k_bid, susp_k_sym) = (self.fresh_global_bid(), self.syms.intern("__cps_susp_k"));
        let (is_ctrl_jump_bid, is_ctrl_jump_sym) = (self.fresh_bid(), self.syms.intern("__cps_is_ctrl_jump"));
        let (push_ext_bid, push_ext_sym) = (self.fresh_bid(), self.syms.intern("__cps_push_ext"));
        let (push_try_ext_bid, push_try_ext_sym) = (self.fresh_bid(), self.syms.intern("__cps_push_try_ext"));
        let (pop_ext_bid, pop_ext_sym) = (self.fresh_bid(), self.syms.intern("__cps_pop_ext"));
        let (check_cap_bid, check_cap_sym) = (self.fresh_bid(), self.syms.intern("__cps_check_capture"));
        let (rewind_bid, rewind_sym) = (self.fresh_bid(), self.syms.intern("__cps_rewind"));
        let (transition_bid, transition_sym) = (self.fresh_bid(), self.syms.intern("__cps_transition"));
        let (run_handlers_bid, run_handlers_sym) = (self.fresh_bid(), self.syms.intern("__cps_run_handlers"));

        self.rt = Some(RuntimeIds {
            delim_tid,
            extent_tid,
            ctrl_jump_tid,
            nop_bid,
            nop_sym,
            root_ext_bid,
            root_ext_sym,
            root_delim_bid,
            root_delim_sym,
            cur_ext_bid,
            cur_ext_sym,
            next_id_bid,
            next_id_sym,
            cur_delim_bid,
            cur_delim_sym,
            cur_task_bid,
            cur_task_sym,
            scratch_depth_bid,
            scratch_depth_sym,
            susp_k_bid,
            susp_k_sym,
            is_ctrl_jump_bid,
            is_ctrl_jump_sym,
            push_ext_bid,
            push_ext_sym,
            push_try_ext_bid,
            push_try_ext_sym,
            pop_ext_bid,
            pop_ext_sym,
            check_cap_bid,
            check_cap_sym,
            rewind_bid,
            rewind_sym,
            transition_bid,
            transition_sym,
            run_handlers_bid,
            run_handlers_sym,
        });
    }

    fn delim_ty(&self) -> Type {
        Type::Named { def: self.rt.as_ref().unwrap().delim_tid, args: Vec::new() }
    }

    fn extent_ty(&self) -> Type {
        Type::Named { def: self.rt.as_ref().unwrap().extent_tid, args: Vec::new() }
    }

    fn cont_record_tid(&mut self, rewritten_arg_ty: &Type, module: &mut TypedModule) -> TypeId {
        if let Some(&tid) = self.cont_types.get(rewritten_arg_ty) {
            return tid;
        }
        let delim_ty = self.delim_ty();
        let extent_ty = self.extent_ty();
        let idx = self.cont_types.len();
        let name = format!("__CpsCont_{idx}");
        let mut h = Sha256::new();
        h.update_str("__flisp_cps_rt::__CpsCont::");
        Self::hash_type_canonical(rewritten_arg_ty, &module.type_defs, &mut h);
        let identity = h.finalize();
        let mut h_abi = Sha256::new();
        h_abi.update_str("__flisp_cps_rt::__CpsCont::");
        rewritten_arg_ty.abi_field_contract(&module.type_defs, self.syms, &mut h_abi);
        let abi_identity = h_abi.finalize();
        let tid = self.push_record_type(
            module,
            &name,
            identity,
            vec![
                ("delim", delim_ty, true),
                ("target_ext", extent_ty, true),
                ("k_fn", cont_fn_type(rewritten_arg_ty.clone()), true),
            ],
        );
        module.type_defs[tid.0 as usize].abi_identity = abi_identity;
        self.cont_types.insert(rewritten_arg_ty.clone(), tid);
        tid
    }

    /// Expand a logical `Type::Fn` parameter list into its exact flattened post-typecheck ABI slots:
    /// required params, `(Bool, T)` optional pairs, optional `(Buffer Rest)`, and `(Bool, T)` keyword pairs.
    fn abi_param_types(params: &[Type], arity: &FnArity, rest: Option<&Type>) -> Vec<Type> {
        let positional = params.len().saturating_sub(arity.keys.len());
        let required = positional.saturating_sub(arity.optional);
        let mut out = Vec::with_capacity(
            required + 2 * (arity.optional + arity.keys.len()) + usize::from(rest.is_some()),
        );
        for p in &params[..required] {
            out.push(p.clone());
        }
        for p in &params[required..positional] {
            out.push(Type::Bool);
            out.push(p.clone());
        }
        if let Some(r) = rest {
            out.push(Type::Buffer(Box::new(r.clone())));
        }
        for p in &params[positional..] {
            out.push(Type::Bool);
            out.push(p.clone());
        }
        out
    }

    fn abi_nullable_payloads(params: &[Type], arity: &FnArity, rest: Option<&Type>) -> Vec<u32> {
        if !arity.nullable_payloads.is_empty() {
            return arity.nullable_payloads.clone();
        }
        if arity.optional == 0 && arity.keys.is_empty() {
            return Vec::new();
        }
        let positional = params.len().saturating_sub(arity.keys.len());
        let required = positional.saturating_sub(arity.optional);
        let mut out = Vec::with_capacity(arity.optional + arity.keys.len());
        let mut slot = required;
        for _ in 0..arity.optional {
            out.push((slot + 1) as u32);
            slot += 2;
        }
        if rest.is_some() {
            slot += 1;
        }
        for _ in 0..arity.keys.len() {
            out.push((slot + 1) as u32);
            slot += 2;
        }
        out
    }

    fn intrinsic_expected_elem(op: Intrinsic, orig_res_ty: &Type, args: &[TypedExpr]) -> Option<(usize, Type)> {
        match op {
            Intrinsic::CellNew => {
                if let Type::Cell(e) = orig_res_ty {
                    return Some((0, (**e).clone()));
                }
            }
            Intrinsic::CellSet => {
                if let Some(first) = args.first()
                    && let Type::Cell(e) = &first.ty
                {
                    return Some((1, (**e).clone()));
                }
            }
            Intrinsic::BufNew => {
                if let Type::Buffer(e) = orig_res_ty {
                    return Some((1, (**e).clone()));
                }
            }
            Intrinsic::MakeArray => {
                if let Type::Array { elem: e, .. } = orig_res_ty {
                    return Some((0, (**e).clone()));
                }
            }
            Intrinsic::SliceFill => {
                if let Some(first) = args.first()
                    && let Type::Slice(e) = &first.ty
                {
                    return Some((1, (**e).clone()));
                }
            }
            Intrinsic::BufSet | Intrinsic::SliceSet | Intrinsic::ArraySet | Intrinsic::ScratchSet => {
                if let Some(first) = args.first() {
                    match &first.ty {
                        Type::Buffer(e)
                        | Type::Slice(e)
                        | Type::Array { elem: e, .. }
                        | Type::ScratchSlice { elem: e, .. } => {
                            return Some((2, (**e).clone()));
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        None
    }

    fn rewrite_type(&mut self, ty: &Type, module: &mut TypedModule) -> Type {
        match ty {
            Type::Continuation(inner) => {
                let r_inner = self.rewrite_type(inner, module);
                let tid = self.cont_record_tid(&r_inner, module);
                Type::Named { def: tid, args: Vec::new() }
            }
            Type::Fn { params, arity, rest, ret, effects } => {
                let r_params: Vec<Type> =
                    params.iter().map(|p| self.rewrite_type(p, module)).collect();
                let r_rest = rest.as_ref().map(|r| Box::new(self.rewrite_type(r, module)));
                let r_ret = self.rewrite_type(ret, module);
                if has_concrete_capture(effects) {
                    // Flatten ABI params before appending `k` so `arity.keys` never shifts onto `k`,
                    // while preserving optional/keyword payload slot indices for WasmGC nullable refs.
                    let nullable_payloads = Self::abi_nullable_payloads(&r_params, arity, r_rest.as_deref());
                    let mut cps_params = Self::abi_param_types(&r_params, arity, r_rest.as_deref());
                    cps_params.push(cont_fn_type(r_ret));
                    Type::Fn {
                        params: cps_params,
                        arity: FnArity { optional: 0, keys: Vec::new(), nullable_payloads },
                        rest: None,
                        ret: Box::new(Type::Any),
                        effects: non_capture_all(),
                    }
                } else {
                    Type::Fn {
                        params: r_params,
                        arity: arity.clone(),
                        rest: r_rest,
                        ret: Box::new(r_ret),
                        effects: effects.clone(),
                    }
                }
            }
            Type::Cell(t) => Type::Cell(Box::new(self.rewrite_type(t, module))),
            Type::Buffer(t) => Type::Buffer(Box::new(self.rewrite_type(t, module))),
            Type::Array { elem, len } => {
                Type::Array { elem: Box::new(self.rewrite_type(elem, module)), len: *len }
            }
            Type::Slice(t) => Type::Slice(Box::new(self.rewrite_type(t, module))),
            Type::ReadSlice(t) => Type::ReadSlice(Box::new(self.rewrite_type(t, module))),
            Type::FrozenBuffer(t) => Type::FrozenBuffer(Box::new(self.rewrite_type(t, module))),
            Type::ScratchSlice { region, elem } => {
                Type::ScratchSlice { region: *region, elem: Box::new(self.rewrite_type(elem, module)) }
            }
            Type::Channel(t) => Type::Channel(Box::new(self.rewrite_type(t, module))),
            Type::Task(t) => Type::Task(Box::new(self.rewrite_type(t, module))),
            Type::Named { def, args } => Type::Named {
                def: *def,
                args: args.iter().map(|a| self.rewrite_type(a, module)).collect(),
            },
            _ => ty.clone(),
        }
    }

    fn rewrite_main_type(&mut self, ty: &Type, module: &mut TypedModule) -> Type {
        match ty {
            Type::Fn { params, arity, rest, ret, effects } => Type::Fn {
                params: params.iter().map(|p| self.rewrite_type(p, module)).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(self.rewrite_type(r, module))),
                ret: Box::new(self.rewrite_type(ret, module)),
                effects: EffectRow::concrete(non_capture_effects(effects.upper_bound())),
            },
            _ => self.rewrite_type(ty, module),
        }
    }

    fn rewrite_typedef(&mut self, td: &mut TypeDef, module: &mut TypedModule) {
        match &mut td.kind {
            TypeDefKind::Record(r) => {
                for f in &mut r.fields {
                    f.ty = self.rewrite_type(&f.ty, module);
                }
            }
            TypeDefKind::Sum(s) => {
                for v in &mut s.variants {
                    for f in &mut v.fields {
                        *f = self.rewrite_type(f, module);
                    }
                }
            }
            TypeDefKind::Opaque { underlying } => {
                if let Some(u) = underlying {
                    let mut tmp = TypeDef {
                        id: td.id,
                        identity: td.identity,
                        abi_identity: td.abi_identity,
                        name: td.name,
                        type_params: Vec::new(),
                        kind: (**u).clone(),
                        derived_eq: false,
                        is_sendable: false,
                    };
                    self.rewrite_typedef(&mut tmp, module);
                    **u = tmp.kind;
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // AST construction helpers
    // -----------------------------------------------------------------------

    fn mk(kind: TypedExprKind, ty: Type, effects: EffectSet, span: Span, origin: OriginId) -> TypedExpr {
        TypedExpr { kind, ty, effects, is_tail: false, span, origin }
    }

    fn lit_unit(span: Span, origin: OriginId) -> TypedExpr {
        Self::mk(TypedExprKind::Lit(TypedLiteral::Unit), Type::Unit, EffectSet::PURE, span, origin)
    }

    fn lit_bool(v: bool, span: Span, origin: OriginId) -> TypedExpr {
        Self::mk(TypedExprKind::Lit(TypedLiteral::Bool(v)), Type::Bool, EffectSet::PURE, span, origin)
    }

    fn lit_i64(v: i64, span: Span, origin: OriginId) -> TypedExpr {
        Self::mk(
            TypedExprKind::Lit(TypedLiteral::Int(v as i128, IntWidth::I64)),
            Type::Int(IntWidth::I64),
            EffectSet::PURE,
            span,
            origin,
        )
    }

    fn lit_str(s: &str, span: Span, origin: OriginId) -> TypedExpr {
        Self::mk(
            TypedExprKind::Lit(TypedLiteral::String(Arc::from(s))),
            Type::String,
            EffectSet::PURE,
            span,
            origin,
        )
    }

    fn var(id: BindingId, name: SymbolId, ty: Type, span: Span, origin: OriginId) -> TypedExpr {
        Self::mk(
            TypedExprKind::Var { id, name, type_args: Vec::new() },
            ty,
            EffectSet::PURE,
            span,
            origin,
        )
    }

    fn to_any(expr: TypedExpr) -> TypedExpr {
        if expr.ty == Type::Any {
            return expr;
        }
        let span = expr.span;
        let origin = expr.origin;
        let eff = expr.effects.union(EffectSet::ALLOC);
        Self::mk(
            TypedExprKind::Intrinsic { op: Intrinsic::Box, type_args: Vec::new(), args: vec![expr] },
            Type::Any,
            eff,
            span,
            origin,
        )
    }

    fn from_any(expr: TypedExpr, target_ty: Type) -> TypedExpr {
        if target_ty == Type::Any {
            return expr;
        }
        let span = expr.span;
        let origin = expr.origin;
        let eff = expr.effects.union(EffectSet::RAISE);
        Self::mk(
            TypedExprKind::Expect { target_ty: target_ty.clone(), value: Box::new(expr) },
            target_ty,
            eff,
            span,
            origin,
        )
    }

    fn cell_new(val: TypedExpr) -> TypedExpr {
        let span = val.span;
        let origin = val.origin;
        let ty = Type::Cell(Box::new(val.ty.clone()));
        let eff = val.effects.union(EffectSet::ALLOC);
        Self::mk(
            TypedExprKind::Intrinsic { op: Intrinsic::CellNew, type_args: Vec::new(), args: vec![val] },
            ty,
            eff,
            span,
            origin,
        )
    }

    fn cell_get(cell: TypedExpr) -> TypedExpr {
        let span = cell.span;
        let origin = cell.origin;
        let elem = match &cell.ty {
            Type::Cell(t) => (**t).clone(),
            other => panic!("cell_get expected Cell, got {other:?}"),
        };
        let eff = cell.effects.union(EffectSet::READ);
        Self::mk(
            TypedExprKind::Intrinsic { op: Intrinsic::CellGet, type_args: Vec::new(), args: vec![cell] },
            elem,
            eff,
            span,
            origin,
        )
    }

    fn cell_set(cell: TypedExpr, val: TypedExpr) -> TypedExpr {
        let span = cell.span;
        let origin = cell.origin;
        let eff = cell.effects.union(val.effects).union(EffectSet::WRITE);
        Self::mk(
            TypedExprKind::Intrinsic { op: Intrinsic::CellSet, type_args: Vec::new(), args: vec![cell, val] },
            Type::Unit,
            eff,
            span,
            origin,
        )
    }

    fn let_expr(id: BindingId, name: SymbolId, init: TypedExpr, body: TypedExpr) -> TypedExpr {
        let span = body.span;
        let origin = body.origin;
        let ty = body.ty.clone();
        let eff = init.effects.union(body.effects);
        Self::mk(
            TypedExprKind::Let { id, name, generic_params: 0..0, init: Box::new(init), body: Box::new(body) },
            ty,
            eff,
            span,
            origin,
        )
    }

    fn begin_expr(exprs: Vec<TypedExpr>, span: Span, origin: OriginId) -> TypedExpr {
        let eff = exprs.iter().fold(EffectSet::PURE, |a, e| a.union(e.effects));
        let ty = exprs.last().map_or(Type::Unit, |e| e.ty.clone());
        Self::mk(TypedExprKind::Begin(exprs), ty, eff, span, origin)
    }

    fn field_get(target: TypedExpr, tid: TypeId, idx: usize, ty: Type) -> TypedExpr {
        let span = target.span;
        let origin = target.origin;
        let eff = target.effects.union(EffectSet::READ);
        Self::mk(
            TypedExprKind::FieldGet { target: Box::new(target), type_id: tid, field_idx: idx },
            ty,
            eff,
            span,
            origin,
        )
    }

    fn field_set(target: TypedExpr, tid: TypeId, idx: usize, val: TypedExpr) -> TypedExpr {
        let span = target.span;
        let origin = target.origin;
        let eff = target.effects.union(val.effects).union(EffectSet::WRITE);
        Self::mk(
            TypedExprKind::FieldSet {
                target: Box::new(target),
                type_id: tid,
                field_idx: idx,
                value: Box::new(val),
            },
            Type::Unit,
            eff,
            span,
            origin,
        )
    }

    fn app(callee: TypedExpr, args: Vec<TypedExpr>, ret_ty: Type, eff: EffectSet) -> TypedExpr {
        let span = callee.span;
        let origin = callee.origin;
        let total = args.iter().fold(callee.effects.union(eff), |a, x| a.union(x.effects));
        Self::mk(TypedExprKind::App { callee: Box::new(callee), args }, ret_ty, total, span, origin)
    }

    fn raise_str(msg: &str, ty: Type, span: Span, origin: OriginId) -> TypedExpr {
        Self::mk(
            TypedExprKind::Raise(Box::new(Self::lit_str(msg, span, origin))),
            ty,
            EffectSet::RAISE,
            span,
            origin,
        )
    }

    fn intrinsic_cmp(op: Intrinsic, a: TypedExpr, b: TypedExpr) -> TypedExpr {
        let span = a.span;
        let origin = a.origin;
        let eff = a.effects.union(b.effects);
        Self::mk(
            TypedExprKind::Intrinsic { op, type_args: Vec::new(), args: vec![a, b] },
            Type::Bool,
            eff,
            span,
            origin,
        )
    }

    fn intrinsic_i64(op: Intrinsic, a: TypedExpr, b: TypedExpr) -> TypedExpr {
        let span = a.span;
        let origin = a.origin;
        let eff = a.effects.union(b.effects);
        Self::mk(
            TypedExprKind::Intrinsic { op, type_args: Vec::new(), args: vec![a, b] },
            Type::Int(IntWidth::I64),
            eff,
            span,
            origin,
        )
    }

    fn bool_not(a: TypedExpr) -> TypedExpr {
        let span = a.span;
        let origin = a.origin;
        let eff = a.effects;
        Self::mk(
            TypedExprKind::Intrinsic { op: Intrinsic::BoolNot, type_args: Vec::new(), args: vec![a] },
            Type::Bool,
            eff,
            span,
            origin,
        )
    }

    /// Build the 10 compact pure-Flisp runtime definitions (globals + LCA extent helpers).
    fn build_runtime_defs(&mut self, _module: &TypedModule) -> Vec<TypedDef> {
        let sp = Span::DUMMY;
        let org = OriginId(0);
        let delim_tid = self.rt.as_ref().unwrap().delim_tid;
        let extent_tid = self.rt.as_ref().unwrap().extent_tid;
        let delim_ty = self.delim_ty();
        let extent_ty = self.extent_ty();
        let hook_ty = hook_fn_type();
        let i64_ty = Type::Int(IntWidth::I64);
        let eff_all_nc = non_capture_all().upper_bound();

        let rt = self.rt.as_ref().unwrap();
        let nop_bid = rt.nop_bid;
        let nop_sym = rt.nop_sym;
        let root_ext_bid = rt.root_ext_bid;
        let root_ext_sym = rt.root_ext_sym;
        let cur_ext_bid = rt.cur_ext_bid;
        let cur_ext_sym = rt.cur_ext_sym;
        let next_id_bid = rt.next_id_bid;
        let next_id_sym = rt.next_id_sym;
        let cur_delim_bid = rt.cur_delim_bid;
        let cur_delim_sym = rt.cur_delim_sym;
        let push_ext_bid = rt.push_ext_bid;
        let push_ext_sym = rt.push_ext_sym;
        let pop_ext_bid = rt.pop_ext_bid;
        let pop_ext_sym = rt.pop_ext_sym;
        let check_cap_bid = rt.check_cap_bid;
        let check_cap_sym = rt.check_cap_sym;
        let rewind_bid = rt.rewind_bid;
        let rewind_sym = rt.rewind_sym;
        let transition_bid = rt.transition_bid;
        let transition_sym = rt.transition_sym;

        let mut defs = Vec::new();

        // 1. (defn __cps_nop () Unit ())
        defs.push(TypedDef {
            id: nop_bid,
            name: nop_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: hook_ty.clone(),
            effects: EffectSet::PURE,
            init: Self::mk(
                TypedExprKind::Fn {
                    params: Vec::new(),
                    ret_ty: Type::Unit,
                    effect_row: non_capture_all(),
                    body: Box::new(Self::lit_unit(sp, org)),
                },
                hook_ty.clone(),
                EffectSet::PURE,
                sp,
                org,
            ),
            span: sp,
        });

        // 1b. (def __FLISP_CPS_RT_INIT false) — shared idempotent init guard for linked .flpkg objects
        let cps_init_bid = self.fresh_bid();
        let cps_init_sym = self.syms.intern("__FLISP_CPS_RT_INIT");
        defs.push(TypedDef {
            id: cps_init_bid,
            name: cps_init_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: Type::Bool,
            effects: EffectSet::PURE,
            init: Self::lit_bool(false, sp, org),
            span: sp,
        });

        // 2. (def __cps_root_ext __CpsExtent { id:0, depth:0, protected:false, enter:nop, exit:nop, parent:box(0) })
        let root_init = Self::mk(
            TypedExprKind::MakeRecord {
                type_id: extent_tid,
                type_args: Vec::new(),
                fields: vec![
                    Self::lit_i64(0, sp, org),
                    Self::lit_i64(0, sp, org),
                    Self::lit_bool(false, sp, org),
                    Self::var(nop_bid, nop_sym, hook_ty.clone(), sp, org),
                    Self::var(nop_bid, nop_sym, hook_ty.clone(), sp, org),
                    Self::to_any(Self::lit_i64(0, sp, org)),
                    Self::lit_bool(false, sp, org),
                    Self::to_any(Self::lit_unit(sp, org)),
                ],
            },
            extent_ty.clone(),
            EffectSet::ALLOC,
            sp,
            org,
        );
        defs.push(TypedDef {
            id: root_ext_bid,
            name: root_ext_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: extent_ty.clone(),
            effects: EffectSet::ALLOC,
            init: root_init,
            span: sp,
        });

        // 3. (def __cps_cur_ext (cell __cps_root_ext))
        let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
        defs.push(TypedDef {
            id: cur_ext_bid,
            name: cur_ext_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: cur_ext_ty.clone(),
            effects: EffectSet::ALLOC,
            init: Self::cell_new(Self::var(root_ext_bid, root_ext_sym, extent_ty.clone(), sp, org)),
            span: sp,
        });

        // 4. (def __cps_next_id (cell 1))
        let next_id_ty = Type::Cell(Box::new(i64_ty.clone()));
        defs.push(TypedDef {
            id: next_id_bid,
            name: next_id_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: next_id_ty.clone(),
            effects: EffectSet::ALLOC,
            init: Self::cell_new(Self::lit_i64(1, sp, org)),
            span: sp,
        });

        // 5. (def __cps_root_delim (__CpsDelim false 0 0 0)) & (def __cps_cur_delim (cell __cps_root_delim))
        let root_delim_bid = self.rt.as_ref().unwrap().root_delim_bid;
        let root_delim_sym = self.rt.as_ref().unwrap().root_delim_sym;
        let is_ctrl_jump_bid = self.rt.as_ref().unwrap().is_ctrl_jump_bid;
        let is_ctrl_jump_sym = self.rt.as_ref().unwrap().is_ctrl_jump_sym;
        let ctrl_jump_tid = self.rt.as_ref().unwrap().ctrl_jump_tid;
        let root_delim_init = Self::mk(
            TypedExprKind::MakeRecord {
                type_id: delim_tid,
                type_args: Vec::new(),
                fields: vec![
                    Self::lit_bool(false, sp, org),
                    Self::lit_i64(0, sp, org),
                    Self::lit_i64(0, sp, org),
                    Self::lit_i64(0, sp, org),
                ],
            },
            delim_ty.clone(),
            EffectSet::ALLOC,
            sp,
            org,
        );
        defs.push(TypedDef {
            id: root_delim_bid,
            name: root_delim_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: delim_ty.clone(),
            effects: EffectSet::ALLOC,
            init: root_delim_init,
            span: sp,
        });
        let cur_delim_ty = Type::Cell(Box::new(delim_ty.clone()));
        defs.push(TypedDef {
            id: cur_delim_bid,
            name: cur_delim_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: cur_delim_ty.clone(),
            effects: EffectSet::ALLOC,
            init: Self::cell_new(Self::var(root_delim_bid, root_delim_sym, delim_ty.clone(), sp, org)),
            span: sp,
        });

        // 5a. (defn __cps_is_ctrl_jump ((e Any)) Bool (try (begin (expect __CpsCtrlJump e) true) (catch (_ Any) false)))
        {
            let jump_ty = Type::Named { def: ctrl_jump_tid, args: Vec::new() };
            let (e_id, e_s) = self.fresh_var("__cj_e");
            let (ce_id, ce_s) = self.fresh_var("__cj_err");
            let fn_ty = Type::Fn {
                params: vec![Type::Any],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Bool),
                effects: non_capture_all(),
            };
            let body = Self::mk(
                TypedExprKind::Try {
                    body: Box::new(Self::begin_expr(
                        vec![
                            Self::from_any(Self::var(e_id, e_s, Type::Any, sp, org), jump_ty),
                            Self::lit_bool(true, sp, org),
                        ],
                        sp,
                        org,
                    )),
                    err_id: ce_id,
                    err_name: ce_s,
                    err_ty: Type::Any,
                    handler: Box::new(Self::lit_bool(false, sp, org)),
                },
                Type::Bool,
                eff_all_nc,
                sp,
                org,
            );
            defs.push(TypedDef {
                id: is_ctrl_jump_bid,
                name: is_ctrl_jump_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: fn_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: e_id, name: e_s, ty: Type::Any, span: sp }],
                        ret_ty: Type::Bool,
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    fn_ty,
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        // 5b. (def __cps_cur_task_id (cell 0))
        let cur_task_bid = self.rt.as_ref().unwrap().cur_task_bid;
        let cur_task_sym = self.rt.as_ref().unwrap().cur_task_sym;
        let push_try_ext_bid = self.rt.as_ref().unwrap().push_try_ext_bid;
        let push_try_ext_sym = self.rt.as_ref().unwrap().push_try_ext_sym;
        let run_handlers_bid = self.rt.as_ref().unwrap().run_handlers_bid;
        let run_handlers_sym = self.rt.as_ref().unwrap().run_handlers_sym;
        defs.push(TypedDef {
            id: cur_task_bid,
            name: cur_task_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: next_id_ty.clone(),
            effects: EffectSet::ALLOC,
            init: Self::cell_new(Self::lit_i64(0, sp, org)),
            span: sp,
        });

        // 5c. (def __cps_scratch_depth (cell 0))
        let scratch_depth_bid = self.rt.as_ref().unwrap().scratch_depth_bid;
        let scratch_depth_sym = self.rt.as_ref().unwrap().scratch_depth_sym;
        defs.push(TypedDef {
            id: scratch_depth_bid,
            name: scratch_depth_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: next_id_ty.clone(),
            effects: EffectSet::ALLOC,
            init: Self::cell_new(Self::lit_i64(0, sp, org)),
            span: sp,
        });

        // 5d. (def __cps_susp_k (cell (box ())))
        let susp_k_bid = self.rt.as_ref().unwrap().susp_k_bid;
        let susp_k_sym = self.rt.as_ref().unwrap().susp_k_sym;
        defs.push(TypedDef {
            id: susp_k_bid,
            name: susp_k_sym,
            exported: false,
            type_params: Vec::new(),
            num_type_params: 0,
            ty: Type::Cell(Box::new(Type::Any)),
            effects: EffectSet::ALLOC,
            init: Self::cell_new(Self::to_any(Self::lit_unit(sp, org))),
            span: sp,
        });

        // 6. (defn __cps_push_ext ((en Hook) (ex Hook) (prot Bool)) __CpsExtent ...)
        {
            let (en_id, en_s) = self.fresh_var("__en");
            let (ex_id, ex_s) = self.fresh_var("__ex");
            let (pr_id, pr_s) = self.fresh_var("__pr");
            let (cur_id, cur_s) = self.fresh_var("__cur");
            let (nid_id, nid_s) = self.fresh_var("__nid");
            let (node_id, node_s) = self.fresh_var("__node");

            let call_enter = Self::app(Self::var(en_id, en_s, hook_ty.clone(), sp, org), Vec::new(), Type::Unit, eff_all_nc);
            let get_cur = Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org));
            let get_nid = Self::cell_get(Self::var(next_id_bid, next_id_sym, next_id_ty.clone(), sp, org));
            let inc_nid = Self::cell_set(
                Self::var(next_id_bid, next_id_sym, next_id_ty.clone(), sp, org),
                Self::intrinsic_i64(
                    Intrinsic::IntAdd,
                    Self::var(nid_id, nid_s, i64_ty.clone(), sp, org),
                    Self::lit_i64(1, sp, org),
                ),
            );
            let cur_depth = Self::field_get(
                Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                extent_tid,
                1,
                i64_ty.clone(),
            );
            let make_node = Self::mk(
                TypedExprKind::MakeRecord {
                    type_id: extent_tid,
                    type_args: Vec::new(),
                    fields: vec![
                        Self::var(nid_id, nid_s, i64_ty.clone(), sp, org),
                        Self::intrinsic_i64(Intrinsic::IntAdd, cur_depth, Self::lit_i64(1, sp, org)),
                        Self::var(pr_id, pr_s, Type::Bool, sp, org),
                        Self::var(en_id, en_s, hook_ty.clone(), sp, org),
                        Self::var(ex_id, ex_s, hook_ty.clone(), sp, org),
                        Self::to_any(Self::var(cur_id, cur_s, extent_ty.clone(), sp, org)),
                        Self::lit_bool(false, sp, org),
                        Self::to_any(Self::lit_unit(sp, org)),
                    ],
                },
                extent_ty.clone(),
                EffectSet::ALLOC,
                sp,
                org,
            );
            let set_cur = Self::cell_set(
                Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org),
                Self::var(node_id, node_s, extent_ty.clone(), sp, org),
            );
            let body = Self::begin_expr(
                vec![
                    call_enter,
                    Self::let_expr(
                        cur_id,
                        cur_s,
                        get_cur,
                        Self::let_expr(
                            nid_id,
                            nid_s,
                            get_nid,
                            Self::begin_expr(
                                vec![
                                    inc_nid,
                                    Self::let_expr(
                                        node_id,
                                        node_s,
                                        make_node,
                                        Self::begin_expr(
                                            vec![set_cur, Self::var(node_id, node_s, extent_ty.clone(), sp, org)],
                                            sp,
                                            org,
                                        ),
                                    ),
                                ],
                                sp,
                                org,
                            ),
                        ),
                    ),
                ],
                sp,
                org,
            );
            let fn_ty = Type::Fn {
                params: vec![hook_ty.clone(), hook_ty.clone(), Type::Bool],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(extent_ty.clone()),
                effects: non_capture_all(),
            };
            defs.push(TypedDef {
                id: push_ext_bid,
                name: push_ext_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: fn_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: vec![
                            TypedParam { id: en_id, name: en_s, ty: hook_ty.clone(), span: sp },
                            TypedParam { id: ex_id, name: ex_s, ty: hook_ty.clone(), span: sp },
                            TypedParam { id: pr_id, name: pr_s, ty: Type::Bool, span: sp },
                        ],
                        ret_ty: extent_ty.clone(),
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    fn_ty,
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        // 7. (defn __cps_pop_ext () Unit ...)
        {
            let (cur_id, cur_s) = self.fresh_var("__cur");
            let get_cur = Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org));
            let depth = Self::field_get(
                Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                extent_tid,
                1,
                i64_ty.clone(),
            );
            let parent = Self::from_any(
                Self::field_get(
                    Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                    extent_tid,
                    5,
                    Type::Any,
                ),
                extent_ty.clone(),
            );
            let exit_fn = Self::field_get(
                Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                extent_tid,
                4,
                hook_ty.clone(),
            );
            let do_pop = Self::begin_expr(
                vec![
                    Self::cell_set(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org), parent),
                    Self::app(exit_fn, Vec::new(), Type::Unit, eff_all_nc),
                ],
                sp,
                org,
            );
            let body = Self::let_expr(
                cur_id,
                cur_s,
                get_cur,
                Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::intrinsic_cmp(Intrinsic::Gt, depth, Self::lit_i64(0, sp, org))),
                        then_branch: Box::new(do_pop),
                        else_branch: Box::new(Self::lit_unit(sp, org)),
                    },
                    Type::Unit,
                    eff_all_nc,
                    sp,
                    org,
                ),
            );
            let fn_ty = hook_ty.clone();
            defs.push(TypedDef {
                id: pop_ext_bid,
                name: pop_ext_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: fn_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Unit,
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    fn_ty,
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        // 8. (defn __cps_check_capture ((base I64)) Unit ...)
        {
            let (base_id, base_s) = self.fresh_var("__base");
            let (loop_id, loop_s) = self.fresh_var("__chk");
            let (cur_id, cur_s) = self.fresh_var("__cur");
            let loop_ty = Type::Fn {
                params: vec![extent_ty.clone()],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Unit),
                effects: non_capture_all(),
            };
            let cur_depth = Self::field_get(
                Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                extent_tid,
                1,
                i64_ty.clone(),
            );
            let cur_prot = Self::field_get(
                Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                extent_tid,
                2,
                Type::Bool,
            );
            let cur_parent = Self::from_any(
                Self::field_get(
                    Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                    extent_tid,
                    5,
                    Type::Any,
                ),
                extent_ty.clone(),
            );
            let loop_body = Self::mk(
                TypedExprKind::If {
                    cond: Box::new(Self::intrinsic_cmp(
                        Intrinsic::Gt,
                        cur_depth,
                        Self::var(base_id, base_s, i64_ty.clone(), sp, org),
                    )),
                    then_branch: Box::new(Self::mk(
                        TypedExprKind::If {
                            cond: Box::new(cur_prot),
                            then_branch: Box::new(Self::raise_str(
                                "ContinuationError: cannot capture continuation across protected resource extent",
                                Type::Unit,
                                sp,
                                org,
                            )),
                            else_branch: Box::new(Self::app(
                                Self::var(loop_id, loop_s, loop_ty.clone(), sp, org),
                                vec![cur_parent],
                                Type::Unit,
                                eff_all_nc,
                            )),
                        },
                        Type::Unit,
                        eff_all_nc,
                        sp,
                        org,
                    )),
                    else_branch: Box::new(Self::lit_unit(sp, org)),
                },
                Type::Unit,
                eff_all_nc,
                sp,
                org,
            );
            let loop_fn = Self::mk(
                TypedExprKind::Fn {
                    params: vec![TypedParam { id: cur_id, name: cur_s, ty: extent_ty.clone(), span: sp }],
                    ret_ty: Type::Unit,
                    effect_row: non_capture_all(),
                    body: Box::new(loop_body),
                },
                loop_ty.clone(),
                EffectSet::PURE,
                sp,
                org,
            );
            let body = Self::mk(
                TypedExprKind::LetRec {
                    bindings: vec![(loop_id, loop_s, loop_ty.clone(), loop_fn)],
                    body: Box::new(Self::app(
                        Self::var(loop_id, loop_s, loop_ty, sp, org),
                        vec![Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org))],
                        Type::Unit,
                        eff_all_nc,
                    )),
                },
                Type::Unit,
                eff_all_nc,
                sp,
                org,
            );
            let fn_ty = Type::Fn {
                params: vec![i64_ty.clone()],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Unit),
                effects: non_capture_all(),
            };
            defs.push(TypedDef {
                id: check_cap_bid,
                name: check_cap_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: fn_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: base_id, name: base_s, ty: i64_ty.clone(), span: sp }],
                        ret_ty: Type::Unit,
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    fn_ty,
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        // 9. (defn __cps_rewind ((lca_id I64) (node __CpsExtent)) Unit ...)
        //    Post-order enter from LCA down to target!
        let rewind_ty = Type::Fn {
            params: vec![i64_ty.clone(), extent_ty.clone()],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Unit),
            effects: non_capture_all(),
        };
        {
            let (lca_id, lca_s) = self.fresh_var("__lca");
            let (node_id, node_s) = self.fresh_var("__node");
            let node_oid = Self::field_get(
                Self::var(node_id, node_s, extent_ty.clone(), sp, org),
                extent_tid,
                0,
                i64_ty.clone(),
            );
            let node_parent = Self::from_any(
                Self::field_get(
                    Self::var(node_id, node_s, extent_ty.clone(), sp, org),
                    extent_tid,
                    5,
                    Type::Any,
                ),
                extent_ty.clone(),
            );
            let node_enter = Self::field_get(
                Self::var(node_id, node_s, extent_ty.clone(), sp, org),
                extent_tid,
                3,
                hook_ty.clone(),
            );
            let body = Self::mk(
                TypedExprKind::If {
                    cond: Box::new(Self::intrinsic_cmp(
                        Intrinsic::Eq,
                        node_oid,
                        Self::var(lca_id, lca_s, i64_ty.clone(), sp, org),
                    )),
                    then_branch: Box::new(Self::lit_unit(sp, org)),
                    else_branch: Box::new(Self::begin_expr(
                        vec![
                            Self::app(
                                Self::var(rewind_bid, rewind_sym, rewind_ty.clone(), sp, org),
                                vec![Self::var(lca_id, lca_s, i64_ty.clone(), sp, org), node_parent],
                                Type::Unit,
                                eff_all_nc,
                            ),
                            Self::app(node_enter, Vec::new(), Type::Unit, eff_all_nc),
                            Self::cell_set(
                                Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org),
                                Self::var(node_id, node_s, extent_ty.clone(), sp, org),
                            ),
                        ],
                        sp,
                        org,
                    )),
                },
                Type::Unit,
                eff_all_nc,
                sp,
                org,
            );
            defs.push(TypedDef {
                id: rewind_bid,
                name: rewind_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: rewind_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: vec![
                            TypedParam { id: lca_id, name: lca_s, ty: i64_ty.clone(), span: sp },
                            TypedParam { id: node_id, name: node_s, ty: extent_ty.clone(), span: sp },
                        ],
                        ret_ty: Type::Unit,
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    rewind_ty.clone(),
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        // 10. (defn __cps_transition ((target __CpsExtent)) I64 ...)
        //     O(depth) LCA: unwind current down to LCA (running exit hooks), rewind LCA down to target,
        //     and return `lca_depth` (>= 0) when no `try` handler was unwound above LCA, or
        //     `-(lca_depth + 1)` (< 0) when at least one `try` handler was unwound so callers unwind
        //     abandoned native `try` frames back to the target delimiter's driver before resuming!
        {
            let (tgt_id, tgt_s) = self.fresh_var("__tgt");
            let (orig_e_id, orig_e_s) = self.fresh_var("__orig_e");
            let (lca_fn_id, lca_fn_s) = self.fresh_var("__find_lca");
            let (has_h_fn_id, has_h_fn_s) = self.fresh_var("__has_h_above");
            let (he_id, he_s) = self.fresh_var("__he");
            let (hd_id, hd_s) = self.fresh_var("__hd");
            let (a_id, a_s) = self.fresh_var("__a");
            let (b_id, b_s) = self.fresh_var("__b");
            let (lca_node_id, lca_node_s) = self.fresh_var("__lca_node");
            let (lca_d_id, lca_d_s) = self.fresh_var("__lca_d");
            let (uw_h_id, uw_h_s) = self.fresh_var("__uw_h");

            let has_h_fn_ty = Type::Fn {
                params: vec![extent_ty.clone(), i64_ty.clone()],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Bool),
                effects: non_capture_all(),
            };
            let he_dep = Self::field_get(Self::var(he_id, he_s, extent_ty.clone(), sp, org), extent_tid, 1, i64_ty.clone());
            let he_has = Self::field_get(Self::var(he_id, he_s, extent_ty.clone(), sp, org), extent_tid, 6, Type::Bool);
            let he_par = Self::from_any(
                Self::field_get(Self::var(he_id, he_s, extent_ty.clone(), sp, org), extent_tid, 5, Type::Any),
                extent_ty.clone(),
            );
            let has_h_body = Self::mk(
                TypedExprKind::If {
                    cond: Box::new(Self::intrinsic_cmp(
                        Intrinsic::Le,
                        he_dep,
                        Self::var(hd_id, hd_s, i64_ty.clone(), sp, org),
                    )),
                    then_branch: Box::new(Self::lit_bool(false, sp, org)),
                    else_branch: Box::new(Self::mk(
                        TypedExprKind::If {
                            cond: Box::new(he_has),
                            then_branch: Box::new(Self::lit_bool(true, sp, org)),
                            else_branch: Box::new(Self::app(
                                Self::var(has_h_fn_id, has_h_fn_s, has_h_fn_ty.clone(), sp, org),
                                vec![he_par, Self::var(hd_id, hd_s, i64_ty.clone(), sp, org)],
                                Type::Bool,
                                eff_all_nc,
                            )),
                        },
                        Type::Bool,
                        eff_all_nc,
                        sp,
                        org,
                    )),
                },
                Type::Bool,
                eff_all_nc,
                sp,
                org,
            );
            let has_h_fn = Self::mk(
                TypedExprKind::Fn {
                    params: vec![
                        TypedParam { id: he_id, name: he_s, ty: extent_ty.clone(), span: sp },
                        TypedParam { id: hd_id, name: hd_s, ty: i64_ty.clone(), span: sp },
                    ],
                    ret_ty: Type::Bool,
                    effect_row: non_capture_all(),
                    body: Box::new(has_h_body),
                },
                has_h_fn_ty.clone(),
                EffectSet::PURE,
                sp,
                org,
            );

            let lca_fn_ty = Type::Fn {
                params: vec![extent_ty.clone(), extent_ty.clone()],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(extent_ty.clone()),
                effects: non_capture_all(),
            };
            let a_id_f = Self::field_get(Self::var(a_id, a_s, extent_ty.clone(), sp, org), extent_tid, 0, i64_ty.clone());
            let b_id_f = Self::field_get(Self::var(b_id, b_s, extent_ty.clone(), sp, org), extent_tid, 0, i64_ty.clone());
            let a_dep = Self::field_get(Self::var(a_id, a_s, extent_ty.clone(), sp, org), extent_tid, 1, i64_ty.clone());
            let b_dep = Self::field_get(Self::var(b_id, b_s, extent_ty.clone(), sp, org), extent_tid, 1, i64_ty.clone());
            let a_par = Self::from_any(
                Self::field_get(Self::var(a_id, a_s, extent_ty.clone(), sp, org), extent_tid, 5, Type::Any),
                extent_ty.clone(),
            );
            let b_par = Self::from_any(
                Self::field_get(Self::var(b_id, b_s, extent_ty.clone(), sp, org), extent_tid, 5, Type::Any),
                extent_ty.clone(),
            );
            let a_exit = Self::field_get(Self::var(a_id, a_s, extent_ty.clone(), sp, org), extent_tid, 4, hook_ty.clone());
            let a_par2 = Self::from_any(
                Self::field_get(Self::var(a_id, a_s, extent_ty.clone(), sp, org), extent_tid, 5, Type::Any),
                extent_ty.clone(),
            );
            let a_exit2 = Self::field_get(Self::var(a_id, a_s, extent_ty.clone(), sp, org), extent_tid, 4, hook_ty.clone());
            let b_par2 = Self::from_any(
                Self::field_get(Self::var(b_id, b_s, extent_ty.clone(), sp, org), extent_tid, 5, Type::Any),
                extent_ty.clone(),
            );

            // Step when a.depth > b.depth: unwind a, recurse (a.parent, b)
            let step_a = Self::begin_expr(
                vec![
                    Self::cell_set(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org), a_par.clone()),
                    Self::app(a_exit, Vec::new(), Type::Unit, eff_all_nc),
                    Self::app(
                        Self::var(lca_fn_id, lca_fn_s, lca_fn_ty.clone(), sp, org),
                        vec![a_par, Self::var(b_id, b_s, extent_ty.clone(), sp, org)],
                        extent_ty.clone(),
                        eff_all_nc,
                    ),
                ],
                sp,
                org,
            );
            // Step when b.depth > a.depth: recurse (a, b.parent)
            let step_b = Self::app(
                Self::var(lca_fn_id, lca_fn_s, lca_fn_ty.clone(), sp, org),
                vec![Self::var(a_id, a_s, extent_ty.clone(), sp, org), b_par],
                extent_ty.clone(),
                eff_all_nc,
            );
            // Step when a.depth == b.depth && a.id != b.id: unwind a, recurse (a.parent, b.parent)
            let step_both = Self::begin_expr(
                vec![
                    Self::cell_set(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org), a_par2.clone()),
                    Self::app(a_exit2, Vec::new(), Type::Unit, eff_all_nc),
                    Self::app(
                        Self::var(lca_fn_id, lca_fn_s, lca_fn_ty.clone(), sp, org),
                        vec![a_par2, b_par2],
                        extent_ty.clone(),
                        eff_all_nc,
                    ),
                ],
                sp,
                org,
            );

            let lca_body = Self::mk(
                TypedExprKind::If {
                    cond: Box::new(Self::intrinsic_cmp(Intrinsic::Gt, a_dep.clone(), b_dep.clone())),
                    then_branch: Box::new(step_a),
                    else_branch: Box::new(Self::mk(
                        TypedExprKind::If {
                            cond: Box::new(Self::intrinsic_cmp(Intrinsic::Gt, b_dep, a_dep)),
                            then_branch: Box::new(step_b),
                            else_branch: Box::new(Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::intrinsic_cmp(Intrinsic::Eq, a_id_f, b_id_f)),
                                    then_branch: Box::new(Self::var(a_id, a_s, extent_ty.clone(), sp, org)),
                                    else_branch: Box::new(step_both),
                                },
                                extent_ty.clone(),
                                eff_all_nc,
                                sp,
                                org,
                            )),
                        },
                        extent_ty.clone(),
                        eff_all_nc,
                        sp,
                        org,
                    )),
                },
                extent_ty.clone(),
                eff_all_nc,
                sp,
                org,
            );
            let lca_fn = Self::mk(
                TypedExprKind::Fn {
                    params: vec![
                        TypedParam { id: a_id, name: a_s, ty: extent_ty.clone(), span: sp },
                        TypedParam { id: b_id, name: b_s, ty: extent_ty.clone(), span: sp },
                    ],
                    ret_ty: extent_ty.clone(),
                    effect_row: non_capture_all(),
                    body: Box::new(lca_body),
                },
                lca_fn_ty.clone(),
                EffectSet::PURE,
                sp,
                org,
            );
            let lca_node_dep_f = Self::field_get(
                Self::var(lca_node_id, lca_node_s, extent_ty.clone(), sp, org),
                extent_tid,
                1,
                i64_ty.clone(),
            );
            let neg_lca_p1 = Self::mk(
                TypedExprKind::Intrinsic {
                    op: Intrinsic::IntSub,
                    type_args: Vec::new(),
                    args: vec![
                        Self::lit_i64(-1, sp, org),
                        Self::var(lca_d_id, lca_d_s, i64_ty.clone(), sp, org),
                    ],
                },
                i64_ty.clone(),
                EffectSet::PURE,
                sp,
                org,
            );
            let body = Self::mk(
                TypedExprKind::LetRec {
                    bindings: vec![
                        (lca_fn_id, lca_fn_s, lca_fn_ty.clone(), lca_fn),
                        (has_h_fn_id, has_h_fn_s, has_h_fn_ty.clone(), has_h_fn),
                    ],
                    body: Box::new(Self::let_expr(
                        orig_e_id,
                        orig_e_s,
                        Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org)),
                        Self::let_expr(
                            lca_node_id,
                            lca_node_s,
                            Self::app(
                                Self::var(lca_fn_id, lca_fn_s, lca_fn_ty, sp, org),
                                vec![
                                    Self::var(orig_e_id, orig_e_s, extent_ty.clone(), sp, org),
                                    Self::var(tgt_id, tgt_s, extent_ty.clone(), sp, org),
                                ],
                                extent_ty.clone(),
                                eff_all_nc,
                            ),
                            Self::let_expr(
                                lca_d_id,
                                lca_d_s,
                                lca_node_dep_f,
                                Self::let_expr(
                                    uw_h_id,
                                    uw_h_s,
                                    Self::app(
                                        Self::var(has_h_fn_id, has_h_fn_s, has_h_fn_ty, sp, org),
                                        vec![
                                            Self::var(orig_e_id, orig_e_s, extent_ty.clone(), sp, org),
                                            Self::var(lca_d_id, lca_d_s, i64_ty.clone(), sp, org),
                                        ],
                                        Type::Bool,
                                        eff_all_nc,
                                    ),
                                    Self::mk(
                                        TypedExprKind::If {
                                            cond: Box::new(Self::var(uw_h_id, uw_h_s, Type::Bool, sp, org)),
                                            then_branch: Box::new(neg_lca_p1),
                                            else_branch: Box::new(Self::var(lca_d_id, lca_d_s, i64_ty.clone(), sp, org)),
                                        },
                                        i64_ty.clone(),
                                        EffectSet::PURE,
                                        sp,
                                        org,
                                    ),
                                ),
                            ),
                        ),
                    )),
                },
                i64_ty.clone(),
                eff_all_nc,
                sp,
                org,
            );
            let fn_ty = Type::Fn {
                params: vec![extent_ty.clone()],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(i64_ty.clone()),
                effects: non_capture_all(),
            };
            defs.push(TypedDef {
                id: transition_bid,
                name: transition_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: fn_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: tgt_id, name: tgt_s, ty: extent_ty.clone(), span: sp }],
                        ret_ty: i64_ty.clone(),
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    fn_ty,
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        // 11. (defn __cps_push_try_ext ((wrap Any)) __CpsExtent ...)
        {
            let (wr_id, wr_s) = self.fresh_var("__hwrap");
            let (cur_id, cur_s) = self.fresh_var("__cur");
            let (nid_id, nid_s) = self.fresh_var("__nid");
            let (node_id, node_s) = self.fresh_var("__node");
            let get_cur = Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org));
            let get_nid = Self::cell_get(Self::var(next_id_bid, next_id_sym, next_id_ty.clone(), sp, org));
            let inc_nid = Self::cell_set(
                Self::var(next_id_bid, next_id_sym, next_id_ty.clone(), sp, org),
                Self::intrinsic_i64(
                    Intrinsic::IntAdd,
                    Self::var(nid_id, nid_s, i64_ty.clone(), sp, org),
                    Self::lit_i64(1, sp, org),
                ),
            );
            let cur_depth = Self::field_get(
                Self::var(cur_id, cur_s, extent_ty.clone(), sp, org),
                extent_tid,
                1,
                i64_ty.clone(),
            );
            let make_node = Self::mk(
                TypedExprKind::MakeRecord {
                    type_id: extent_tid,
                    type_args: Vec::new(),
                    fields: vec![
                        Self::var(nid_id, nid_s, i64_ty.clone(), sp, org),
                        Self::intrinsic_i64(Intrinsic::IntAdd, cur_depth, Self::lit_i64(1, sp, org)),
                        Self::lit_bool(false, sp, org),
                        Self::var(nop_bid, nop_sym, hook_ty.clone(), sp, org),
                        Self::var(nop_bid, nop_sym, hook_ty.clone(), sp, org),
                        Self::to_any(Self::var(cur_id, cur_s, extent_ty.clone(), sp, org)),
                        Self::lit_bool(true, sp, org),
                        Self::var(wr_id, wr_s, Type::Any, sp, org),
                    ],
                },
                extent_ty.clone(),
                EffectSet::ALLOC,
                sp,
                org,
            );
            let set_cur = Self::cell_set(
                Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), sp, org),
                Self::var(node_id, node_s, extent_ty.clone(), sp, org),
            );
            let body = Self::let_expr(
                cur_id,
                cur_s,
                get_cur,
                Self::let_expr(
                    nid_id,
                    nid_s,
                    get_nid,
                    Self::begin_expr(
                        vec![
                            inc_nid,
                            Self::let_expr(
                                node_id,
                                node_s,
                                make_node,
                                Self::begin_expr(
                                    vec![set_cur, Self::var(node_id, node_s, extent_ty.clone(), sp, org)],
                                    sp,
                                    org,
                                ),
                            ),
                        ],
                        sp,
                        org,
                    ),
                ),
            );
            let fn_ty = Type::Fn {
                params: vec![Type::Any],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(extent_ty.clone()),
                effects: non_capture_all(),
            };
            defs.push(TypedDef {
                id: push_try_ext_bid,
                name: push_try_ext_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: fn_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: wr_id, name: wr_s, ty: Type::Any, span: sp }],
                        ret_ty: extent_ty.clone(),
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    fn_ty,
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        // 12. (defn __cps_run_handlers ((ext __CpsExtent) (base_d I64) (thunk (Fn () Any))) Any ...)
        // Walks `ext` up to `base_d`, wrapping `thunk` inside every captured `try` handler (innermost first).
        {
            let thunk_ty = Type::Fn {
                params: Vec::new(),
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Any),
                effects: non_capture_all(),
            };
            let wrap_ty = Type::Fn {
                params: vec![thunk_ty.clone()],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Any),
                effects: non_capture_all(),
            };
            let run_ty = Type::Fn {
                params: vec![extent_ty.clone(), i64_ty.clone(), thunk_ty.clone()],
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(Type::Any),
                effects: non_capture_all(),
            };
            let (e_id, e_s) = self.fresh_var("__rext");
            let (bd_id, bd_s) = self.fresh_var("__rbd");
            let (th_id, th_s) = self.fresh_var("__rth");
            let (w_id, w_s) = self.fresh_var("__rw");
            let e_depth = Self::field_get(
                Self::var(e_id, e_s, extent_ty.clone(), sp, org),
                extent_tid,
                1,
                i64_ty.clone(),
            );
            let e_parent = Self::from_any(
                Self::field_get(Self::var(e_id, e_s, extent_ty.clone(), sp, org), extent_tid, 5, Type::Any),
                extent_ty.clone(),
            );
            let e_has_h = Self::field_get(
                Self::var(e_id, e_s, extent_ty.clone(), sp, org),
                extent_tid,
                6,
                Type::Bool,
            );
            let e_wrap = Self::from_any(
                Self::field_get(Self::var(e_id, e_s, extent_ty.clone(), sp, org), extent_tid, 7, Type::Any),
                wrap_ty.clone(),
            );
            let wrapped_th = Self::mk(
                TypedExprKind::Fn {
                    params: Vec::new(),
                    ret_ty: Type::Any,
                    effect_row: non_capture_all(),
                    body: Box::new(Self::app(
                        Self::var(w_id, w_s, wrap_ty, sp, org),
                        vec![Self::var(th_id, th_s, thunk_ty.clone(), sp, org)],
                        Type::Any,
                        eff_all_nc,
                    )),
                },
                thunk_ty.clone(),
                EffectSet::ALLOC,
                sp,
                org,
            );
            let next_th = Self::mk(
                TypedExprKind::If {
                    cond: Box::new(e_has_h),
                    then_branch: Box::new(Self::let_expr(w_id, w_s, e_wrap, wrapped_th)),
                    else_branch: Box::new(Self::var(th_id, th_s, thunk_ty.clone(), sp, org)),
                },
                thunk_ty.clone(),
                eff_all_nc,
                sp,
                org,
            );
            let recurse = Self::app(
                Self::var(run_handlers_bid, run_handlers_sym, run_ty.clone(), sp, org),
                vec![e_parent, Self::var(bd_id, bd_s, i64_ty.clone(), sp, org), next_th],
                Type::Any,
                eff_all_nc,
            );
            let run_body = Self::mk(
                TypedExprKind::If {
                    cond: Box::new(Self::intrinsic_cmp(
                        Intrinsic::Le,
                        e_depth,
                        Self::var(bd_id, bd_s, i64_ty.clone(), sp, org),
                    )),
                    then_branch: Box::new(Self::app(
                        Self::var(th_id, th_s, thunk_ty.clone(), sp, org),
                        Vec::new(),
                        Type::Any,
                        eff_all_nc,
                    )),
                    else_branch: Box::new(recurse),
                },
                Type::Any,
                eff_all_nc,
                sp,
                org,
            );
            defs.push(TypedDef {
                id: run_handlers_bid,
                name: run_handlers_sym,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: run_ty.clone(),
                effects: EffectSet::PURE,
                init: Self::mk(
                    TypedExprKind::Fn {
                        params: vec![
                            TypedParam { id: e_id, name: e_s, ty: extent_ty, span: sp },
                            TypedParam { id: bd_id, name: bd_s, ty: i64_ty, span: sp },
                            TypedParam { id: th_id, name: th_s, ty: thunk_ty, span: sp },
                        ],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(run_body),
                    },
                    run_ty,
                    EffectSet::PURE,
                    sp,
                    org,
                ),
                span: sp,
            });
        }

        self.runtime_def_count = defs.len();
        defs
    }

    // -----------------------------------------------------------------------
    // Fast-path extent-only lowering (no continuations in module)
    // -----------------------------------------------------------------------

    fn lower_extent_only(&mut self, mut expr: TypedExpr) -> TypedExpr {
        let span = expr.span;
        let origin = expr.origin;
        expr.kind = match expr.kind {
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                let enter = self.lower_extent_only(*enter);
                let body = self.lower_extent_only(*body);
                let exit = self.lower_extent_only(*exit);
                let res_ty = expr.ty.clone();
                let en_ty = enter.ty.clone();
                let bo_ty = body.ty.clone();
                let ex_ty = exit.ty.clone();
                let (en_id, en_s) = self.fresh_var("__en");
                let (bo_id, bo_s) = self.fresh_var("__bo");
                let (ex_id, ex_s) = self.fresh_var("__ex");
                let (r_id, r_s) = self.fresh_var("__r");
                let (err_id, err_s) = self.fresh_var("__e");
                let eff_all_nc = non_capture_all().upper_bound();

                let call_en = Self::app(Self::var(en_id, en_s, en_ty, span, origin), Vec::new(), Type::Unit, eff_all_nc);
                let call_bo = Self::app(Self::var(bo_id, bo_s, bo_ty, span, origin), Vec::new(), res_ty.clone(), eff_all_nc);
                let call_ex1 = Self::app(Self::var(ex_id, ex_s, ex_ty.clone(), span, origin), Vec::new(), Type::Unit, eff_all_nc);
                let call_ex2 = Self::app(Self::var(ex_id, ex_s, ex_ty, span, origin), Vec::new(), Type::Unit, eff_all_nc);
                let handler = Self::begin_expr(
                    vec![
                        call_ex2,
                        Self::mk(
                            TypedExprKind::Raise(Box::new(Self::var(err_id, err_s, Type::Any, span, origin))),
                            res_ty.clone(),
                            EffectSet::RAISE,
                            span,
                            origin,
                        ),
                    ],
                    span,
                    origin,
                );
                let try_expr = Self::mk(
                    TypedExprKind::Try {
                        body: Box::new(call_bo),
                        err_id,
                        err_name: err_s,
                        err_ty: Type::Any,
                        handler: Box::new(handler),
                    },
                    res_ty.clone(),
                    eff_all_nc,
                    span,
                    origin,
                );
                let run_with_exit = Self::let_expr(
                    r_id,
                    r_s,
                    try_expr,
                    Self::begin_expr(vec![call_ex1, Self::var(r_id, r_s, res_ty, span, origin)], span, origin),
                );
                return Self::let_expr(
                    en_id,
                    en_s,
                    enter,
                    Self::let_expr(
                        bo_id,
                        bo_s,
                        body,
                        Self::let_expr(
                            ex_id,
                            ex_s,
                            exit,
                            Self::begin_expr(vec![call_en, run_with_exit], span, origin),
                        ),
                    ),
                );
            }
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => TypedExprKind::Fn {
                params,
                ret_ty,
                effect_row,
                body: Box::new(self.lower_extent_only(*body)),
            },
            TypedExprKind::App { callee, args } => TypedExprKind::App {
                callee: Box::new(self.lower_extent_only(*callee)),
                args: args.into_iter().map(|a| self.lower_extent_only(a)).collect(),
            },
            TypedExprKind::If { cond, then_branch, else_branch } => TypedExprKind::If {
                cond: Box::new(self.lower_extent_only(*cond)),
                then_branch: Box::new(self.lower_extent_only(*then_branch)),
                else_branch: Box::new(self.lower_extent_only(*else_branch)),
            },
            TypedExprKind::Let { id, name, generic_params, init, body } => TypedExprKind::Let {
                id,
                name,
                generic_params,
                init: Box::new(self.lower_extent_only(*init)),
                body: Box::new(self.lower_extent_only(*body)),
            },
            TypedExprKind::LetRec { bindings, body } => TypedExprKind::LetRec {
                bindings: bindings
                    .into_iter()
                    .map(|(id, name, ty, init)| (id, name, ty, self.lower_extent_only(init)))
                    .collect(),
                body: Box::new(self.lower_extent_only(*body)),
            },
            TypedExprKind::Begin(es) => {
                TypedExprKind::Begin(es.into_iter().map(|e| self.lower_extent_only(e)).collect())
            }
            TypedExprKind::Intrinsic { op, type_args, args } => TypedExprKind::Intrinsic {
                op,
                type_args,
                args: args.into_iter().map(|a| self.lower_extent_only(a)).collect(),
            },
            TypedExprKind::MakeRecord { type_id, type_args, fields } => TypedExprKind::MakeRecord {
                type_id,
                type_args,
                fields: fields.into_iter().map(|f| self.lower_extent_only(f)).collect(),
            },
            TypedExprKind::FieldGet { target, type_id, field_idx } => TypedExprKind::FieldGet {
                target: Box::new(self.lower_extent_only(*target)),
                type_id,
                field_idx,
            },
            TypedExprKind::FieldSet { target, type_id, field_idx, value } => TypedExprKind::FieldSet {
                target: Box::new(self.lower_extent_only(*target)),
                type_id,
                field_idx,
                value: Box::new(self.lower_extent_only(*value)),
            },
            TypedExprKind::MakeVariant { type_id, type_args, tag, fields } => TypedExprKind::MakeVariant {
                type_id,
                type_args,
                tag,
                fields: fields.into_iter().map(|f| self.lower_extent_only(f)).collect(),
            },
            TypedExprKind::Match { scrutinee, arms } => TypedExprKind::Match {
                scrutinee: Box::new(self.lower_extent_only(*scrutinee)),
                arms: arms
                    .into_iter()
                    .map(|arm| TypedMatchArm {
                        pattern: arm.pattern,
                        guard: arm.guard.map(|g| self.lower_extent_only(g)),
                        body: self.lower_extent_only(arm.body),
                    })
                    .collect(),
            },
            TypedExprKind::Raise(v) => TypedExprKind::Raise(Box::new(self.lower_extent_only(*v))),
            TypedExprKind::Try { body, err_id, err_name, err_ty, handler } => TypedExprKind::Try {
                body: Box::new(self.lower_extent_only(*body)),
                err_id,
                err_name,
                err_ty,
                handler: Box::new(self.lower_extent_only(*handler)),
            },
            TypedExprKind::WithScratch { region, buf_id, buf_name, elem_ty, len, body } => {
                TypedExprKind::WithScratch {
                    region,
                    buf_id,
                    buf_name,
                    elem_ty,
                    len: Box::new(self.lower_extent_only(*len)),
                    body: Box::new(self.lower_extent_only(*body)),
                }
            }
            TypedExprKind::WithTaskScope { scope_id, scope_name, body } => TypedExprKind::WithTaskScope {
                scope_id,
                scope_name,
                body: Box::new(self.lower_extent_only(*body)),
            },
            TypedExprKind::TryCast { target_ty, value } => TypedExprKind::TryCast {
                target_ty,
                value: Box::new(self.lower_extent_only(*value)),
            },
            TypedExprKind::Expect { target_ty, value } => TypedExprKind::Expect {
                target_ty,
                value: Box::new(self.lower_extent_only(*value)),
            },
            TypedExprKind::Vau { syntax_params, env_param, ret_ty, body } => TypedExprKind::Vau {
                syntax_params,
                env_param,
                ret_ty,
                body: Box::new(self.lower_extent_only(*body)),
            },
            TypedExprKind::Operate { operative, env, operands } => TypedExprKind::Operate {
                operative: Box::new(self.lower_extent_only(*operative)),
                env: Box::new(self.lower_extent_only(*env)),
                operands,
            },
            other => other,
        };
        expr
    }

    // -----------------------------------------------------------------------
    // Effect-subtyping coercion between direct Fn and CPS Fn
    // -----------------------------------------------------------------------

    /// Returns true if `src` and `dst` have differing CPS calling conventions at top level or
    /// anywhere nested inside `Type::Fn` parameters/returns/rest.
    fn types_need_cps_coercion(src: &Type, dst: &Type) -> bool {
        match (src, dst) {
            (
                Type::Fn { params: sp, arity: sa, rest: sr, ret: sret, .. },
                Type::Fn { params: dp, arity: da, rest: dr, ret: dret, .. },
            ) => {
                if is_cps_fn_type(src) != is_cps_fn_type(dst) {
                    return true;
                }
                let s_abi = Self::abi_param_types(sp, sa, sr.as_deref());
                let d_abi = Self::abi_param_types(dp, da, dr.as_deref());
                if s_abi.len() == d_abi.len()
                    && d_abi
                        .iter()
                        .zip(s_abi.iter())
                        .any(|(dp_i, sp_i)| Self::types_need_cps_coercion(dp_i, sp_i))
                {
                    return true;
                }
                Self::types_need_cps_coercion(sret, dret)
            }
            _ => false,
        }
    }

    /// Recursively adapts function values across effect-subtyping boundaries (`Pure <: All`),
    /// handling top-level direct->CPS wrapping as well as contravariant parameter coercions and
    /// covariant return coercions for higher-order functions.
    fn coerce_to_expected(
        &mut self,
        expr: TypedExpr,
        orig_src_ty: &Type,
        orig_dst_ty: &Type,
        module: &mut TypedModule,
    ) -> TypedExpr {
        if !Self::types_need_cps_coercion(orig_src_ty, orig_dst_ty) {
            return expr;
        }
        let (
            Type::Fn { params: sp, arity: sa, rest: sr, ret: sret, .. },
            Type::Fn { params: dp, arity: da, rest: dr, ret: dret, .. },
        ) = (orig_src_ty, orig_dst_ty)
        else {
            return expr;
        };
        let src_cps = is_cps_fn_type(orig_src_ty);
        let dst_cps = is_cps_fn_type(orig_dst_ty);
        let span = expr.span;
        let origin = expr.origin;
        let s_abi = Self::abi_param_types(sp, sa, sr.as_deref());
        let d_abi = Self::abi_param_types(dp, da, dr.as_deref());
        if s_abi.len() != d_abi.len() {
            return expr;
        }
        let r_d_params: Vec<Type> = d_abi.iter().map(|p| self.rewrite_type(p, module)).collect();
        let r_s_ret = self.rewrite_type(sret, module);
        let r_d_ret = self.rewrite_type(dret, module);
        let (f_id, f_s) = self.fresh_var("__fn");
        let f_ty = expr.ty.clone();
        let mut fn_params = Vec::with_capacity(r_d_params.len() + usize::from(dst_cps));
        let mut call_args = Vec::with_capacity(r_d_params.len() + usize::from(src_cps));
        for ((r_pty, d_orig), s_orig) in r_d_params.iter().zip(d_abi.iter()).zip(s_abi.iter()) {
            let (pid, ps) = self.fresh_var("__p");
            fn_params.push(TypedParam { id: pid, name: ps, ty: r_pty.clone(), span });
            let p_var = Self::var(pid, ps, r_pty.clone(), span, origin);
            let coerced_p = self.coerce_to_expected(p_var, d_orig, s_orig, module);
            call_args.push(coerced_p);
        }
        let eff_nc = non_capture_all().upper_bound();
        let (body, ret_ty_wrapped, wrapped_ty) = if !src_cps && !dst_cps {
            let call_orig = Self::app(Self::var(f_id, f_s, f_ty, span, origin), call_args, r_s_ret, eff_nc);
            let coerced_ret = self.coerce_to_expected(call_orig, sret, dret, module);
            let w_ty = self.rewrite_type(orig_dst_ty, module);
            (coerced_ret, r_d_ret, w_ty)
        } else if src_cps && !dst_cps {
            // Effect-polymorphic CPS function instantiated at a non-capturing effect row:
            // supply an identity continuation and unbox the result back to direct style.
            let k_param_ty = cont_param_ty(r_s_ret.clone());
            let k_ty = cont_fn_type(r_s_ret.clone());
            let (rv_id, rv_s) = self.fresh_var("__rv");
            let rv_var = Self::var(rv_id, rv_s, k_param_ty.clone(), span, origin);
            let rv_val = if **sret == Type::Never {
                rv_var
            } else {
                self.coerce_to_expected(rv_var, sret, dret, module)
            };
            let id_k = Self::mk(
                TypedExprKind::Fn {
                    params: vec![TypedParam { id: rv_id, name: rv_s, ty: k_param_ty, span }],
                    ret_ty: Type::Any,
                    effect_row: non_capture_all(),
                    body: Box::new(Self::to_any(rv_val)),
                },
                k_ty,
                EffectSet::ALLOC,
                span,
                origin,
            );
            call_args.push(id_k);
            let call_any = Self::app(Self::var(f_id, f_s, f_ty, span, origin), call_args, Type::Any, eff_nc);
            let unboxed = Self::from_any(call_any, r_d_ret.clone());
            let w_ty = self.rewrite_type(orig_dst_ty, module);
            (unboxed, r_d_ret, w_ty)
        } else if !src_cps && dst_cps {
            let k_ty = cont_fn_type(r_d_ret.clone());
            let (k_id, k_s) = self.fresh_var("__k");
            fn_params.push(TypedParam { id: k_id, name: k_s, ty: k_ty.clone(), span });
            let call_orig = Self::app(Self::var(f_id, f_s, f_ty, span, origin), call_args, r_s_ret, eff_nc);
            let coerced_ret = self.coerce_to_expected(call_orig, sret, dret, module);
            let b = Self::app(Self::var(k_id, k_s, k_ty.clone(), span, origin), vec![coerced_ret], Type::Any, eff_nc);
            let mut wp = r_d_params;
            wp.push(k_ty);
            let nullable_payloads = Self::abi_nullable_payloads(dp, da, dr.as_deref());
            let w_ty = Type::Fn {
                params: wp,
                arity: FnArity { optional: 0, keys: Vec::new(), nullable_payloads },
                rest: None,
                ret: Box::new(Type::Any),
                effects: non_capture_all(),
            };
            (b, Type::Any, w_ty)
        } else {
            let k_ty = cont_fn_type(r_d_ret.clone());
            let (k_id, k_s) = self.fresh_var("__k");
            fn_params.push(TypedParam { id: k_id, name: k_s, ty: k_ty.clone(), span });
            let k_for_orig = if Self::types_need_cps_coercion(sret, dret) {
                let (rv_id, rv_s) = self.fresh_var("__rv");
                let rv_var = Self::var(rv_id, rv_s, r_s_ret.clone(), span, origin);
                let coerced_rv = self.coerce_to_expected(rv_var, sret, dret, module);
                Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: rv_id, name: rv_s, ty: r_s_ret.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::app(
                            Self::var(k_id, k_s, k_ty.clone(), span, origin),
                            vec![coerced_rv],
                            Type::Any,
                            eff_nc,
                        )),
                    },
                    cont_fn_type(r_s_ret),
                    EffectSet::ALLOC,
                    span,
                    origin,
                )
            } else {
                Self::var(k_id, k_s, k_ty.clone(), span, origin)
            };
            call_args.push(k_for_orig);
            let b = Self::app(Self::var(f_id, f_s, f_ty, span, origin), call_args, Type::Any, eff_nc);
            let mut wp = r_d_params;
            wp.push(k_ty);
            let nullable_payloads = Self::abi_nullable_payloads(dp, da, dr.as_deref());
            let w_ty = Type::Fn {
                params: wp,
                arity: FnArity { optional: 0, keys: Vec::new(), nullable_payloads },
                rest: None,
                ret: Box::new(Type::Any),
                effects: non_capture_all(),
            };
            (b, Type::Any, w_ty)
        };
        let wrapper = Self::mk(
            TypedExprKind::Fn {
                params: fn_params,
                ret_ty: ret_ty_wrapped,
                effect_row: non_capture_all(),
                body: Box::new(body),
            },
            wrapped_ty,
            EffectSet::ALLOC,
            span,
            origin,
        );
        Self::let_expr(f_id, f_s, expr, wrapper)
    }

    /// Adapt a `() -> Unit` hook (which might be CPS-typed if annotated `(Fn () Unit)`) into
    /// a direct `hook_fn_type()` thunk for `__cps_push_ext`.
    fn adapt_hook(&mut self, hook: TypedExpr, orig_hook_ty: &Type) -> TypedExpr {
        if !is_cps_fn_type(orig_hook_ty) {
            return hook;
        }
        let span = hook.span;
        let origin = hook.origin;
        let (h_id, h_s) = self.fresh_var("__hk");
        let (u_id, u_s) = self.fresh_var("__u");
        let h_ty = hook.ty.clone();
        let id_k = Self::mk(
            TypedExprKind::Fn {
                params: vec![TypedParam { id: u_id, name: u_s, ty: Type::Unit, span }],
                ret_ty: Type::Any,
                effect_row: non_capture_all(),
                body: Box::new(Self::to_any(Self::lit_unit(span, origin))),
            },
            cont_fn_type(Type::Unit),
            EffectSet::ALLOC,
            span,
            origin,
        );
        let eff_nc = non_capture_all().upper_bound();
        let call = Self::begin_expr(
            vec![
                Self::app(Self::var(h_id, h_s, h_ty, span, origin), vec![id_k], Type::Any, eff_nc),
                Self::lit_unit(span, origin),
            ],
            span,
            origin,
        );
        let thunk = Self::mk(
            TypedExprKind::Fn {
                params: Vec::new(),
                ret_ty: Type::Unit,
                effect_row: non_capture_all(),
                body: Box::new(call),
            },
            hook_fn_type(),
            EffectSet::ALLOC,
            span,
            origin,
        );
        Self::let_expr(h_id, h_s, hook, thunk)
    }

    fn build_mark_susp_k_fn(&mut self, span: Span, origin: OriginId, module: &mut TypedModule) -> TypedExpr {
        let cont_any_tid = self.cont_record_tid(&Type::Any, module);
        let cont_any_ty = Type::Named { def: cont_any_tid, args: Vec::new() };
        let rt = self.rt.as_ref().unwrap();
        let scratch_depth_bid = rt.scratch_depth_bid;
        let scratch_depth_sym = rt.scratch_depth_sym;
        let susp_k_bid = rt.susp_k_bid;
        let susp_k_sym = rt.susp_k_sym;
        let depth_cell_ty = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
        let susp_k_cell_ty = Type::Cell(Box::new(Type::Any));
        let (k_id, k_s) = self.fresh_var("__susp_k");
        let eff_row = EffectRow::concrete(
            EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::RAISE),
        );
        let fn_ty = Type::Fn {
            params: vec![cont_any_ty.clone()],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Unit),
            effects: eff_row.clone(),
        };
        let body = Self::mk(
            TypedExprKind::If {
                cond: Box::new(Self::intrinsic_cmp(
                    Intrinsic::Gt,
                    Self::cell_get(Self::var(scratch_depth_bid, scratch_depth_sym, depth_cell_ty, span, origin)),
                    Self::lit_i64(0, span, origin),
                )),
                then_branch: Box::new(Self::raise_str(
                    "ContinuationError: cannot suspend across with-scratch extent",
                    Type::Unit,
                    span,
                    origin,
                )),
                else_branch: Box::new(Self::cell_set(
                    Self::var(susp_k_bid, susp_k_sym, susp_k_cell_ty, span, origin),
                    Self::to_any(Self::var(k_id, k_s, cont_any_ty.clone(), span, origin)),
                )),
            },
            Type::Unit,
            EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::RAISE),
            span,
            origin,
        );
        Self::mk(
            TypedExprKind::Fn {
                params: vec![TypedParam { id: k_id, name: k_s, ty: cont_any_ty, span }],
                ret_ty: Type::Unit,
                effect_row: eff_row,
                body: Box::new(body),
            },
            fn_ty,
            EffectSet::PURE,
            span,
            origin,
        )
    }

    fn build_set_task_id_fn(&mut self, span: Span, origin: OriginId) -> TypedExpr {
        let rt = self.rt.as_ref().expect("CPS runtime initialized");
        let cur_task_bid = rt.cur_task_bid;
        let cur_task_sym = rt.cur_task_sym;
        let cur_task_ty = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
        let (id_bid, id_sym) = self.fresh_var("__tid");
        let eff_row = EffectRow::concrete(EffectSet::WRITE);
        let fn_ty = Type::Fn {
            params: vec![Type::Int(IntWidth::I64)],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Unit),
            effects: eff_row.clone(),
        };
        let body = Self::cell_set(
            Self::var(cur_task_bid, cur_task_sym, cur_task_ty, span, origin),
            Self::var(id_bid, id_sym, Type::Int(IntWidth::I64), span, origin),
        );
        Self::mk(
            TypedExprKind::Fn {
                params: vec![TypedParam { id: id_bid, name: id_sym, ty: Type::Int(IntWidth::I64), span }],
                ret_ty: Type::Unit,
                effect_row: eff_row,
                body: Box::new(body),
            },
            fn_ty,
            EffectSet::PURE,
            span,
            origin,
        )
    }

    fn build_is_ctrl_jump_fn(&mut self, span: Span, origin: OriginId) -> TypedExpr {
        let rt = self.rt.as_ref().expect("CPS runtime initialized");
        let is_cj_bid = rt.is_ctrl_jump_bid;
        let is_cj_sym = rt.is_ctrl_jump_sym;
        let is_cj_ty = Type::Fn {
            params: vec![Type::Any],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Bool),
            effects: non_capture_all(),
        };
        let (e_bid, e_sym) = self.fresh_var("__e");
        let eff_row = non_capture_all();
        let body = Self::app(
            Self::var(is_cj_bid, is_cj_sym, is_cj_ty.clone(), span, origin),
            vec![Self::var(e_bid, e_sym, Type::Any, span, origin)],
            Type::Bool,
            eff_row.upper_bound(),
        );
        Self::mk(
            TypedExprKind::Fn {
                params: vec![TypedParam { id: e_bid, name: e_sym, ty: Type::Any, span }],
                ret_ty: Type::Bool,
                effect_row: eff_row,
                body: Box::new(body),
            },
            is_cj_ty,
            EffectSet::PURE,
            span,
            origin,
        )
    }

    // -----------------------------------------------------------------------
    // Entry point (`main`) lowering — always keeps direct-style ABI!
    // -----------------------------------------------------------------------

    fn lower_main_def(&mut self, expr: TypedExpr, module: &mut TypedModule) -> TypedExpr {
        let span = expr.span;
        let origin = expr.origin;
        match expr.kind {
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => {
                let r_params: Vec<TypedParam> = params
                    .into_iter()
                    .map(|p| TypedParam { ty: self.rewrite_type(&p.ty, module), ..p })
                    .collect();
                let r_ret = self.rewrite_type(&ret_ty, module);
                let new_body = if expr_needs_cps(&body) {
                    let (v_id, v_s) = self.fresh_var("__main_v");
                    let k_param_ty = cont_param_ty(r_ret.clone());
                    let k_body = if r_ret == Type::Never {
                        Self::to_any(Self::lit_unit(span, origin))
                    } else {
                        Self::to_any(Self::var(v_id, v_s, k_param_ty.clone(), span, origin))
                    };
                    let id_k = Self::mk(
                        TypedExprKind::Fn {
                            params: vec![TypedParam { id: v_id, name: v_s, ty: k_param_ty, span }],
                            ret_ty: Type::Any,
                            effect_row: non_capture_all(),
                            body: Box::new(k_body),
                        },
                        cont_fn_type(r_ret.clone()),
                        EffectSet::ALLOC,
                        span,
                        origin,
                    );
                    let cps_res = self.lower_cps(*body, Cont::Obj(id_k), module);
                    Self::from_any(cps_res, r_ret.clone())
                } else {
                    self.lower_direct_with_expected(*body, &ret_ty, module)
                };
                let fn_ty = self.rewrite_main_type(&expr.ty, module);
                Self::mk(
                    TypedExprKind::Fn {
                        params: r_params,
                        ret_ty: r_ret,
                        effect_row: EffectRow::concrete(non_capture_effects(effect_row.upper_bound())),
                        body: Box::new(new_body),
                    },
                    fn_ty,
                    EffectSet::PURE,
                    span,
                    origin,
                )
            }
            _ => self.lower_direct(expr, module),
        }
    }

    // -----------------------------------------------------------------------
    // Direct-style lowering (for expressions that do not suspend)
    // -----------------------------------------------------------------------

    fn lower_direct_with_expected(
        &mut self,
        expr: TypedExpr,
        orig_expected_ty: &Type,
        module: &mut TypedModule,
    ) -> TypedExpr {
        let orig_src_ty = expr.ty.clone();
        let lowered = self.lower_direct(expr, module);
        self.coerce_to_expected(lowered, &orig_src_ty, orig_expected_ty, module)
    }

    fn lower_direct(&mut self, expr: TypedExpr, module: &mut TypedModule) -> TypedExpr {
        // If an expression in direct position actually needs CPS (e.g. a `WithDelimiter` or
        // `WithExtent` inside a direct function!), run it with an identity continuation and unbox!
        if expr_needs_cps(&expr) {
            let span = expr.span;
            let origin = expr.origin;
            let r_ty = self.rewrite_type(&expr.ty, module);
            let (v_id, v_s) = self.fresh_var("__dir_v");
            let k_param_ty = cont_param_ty(r_ty.clone());
            let k_body = if r_ty == Type::Never {
                Self::to_any(Self::lit_unit(span, origin))
            } else {
                Self::to_any(Self::var(v_id, v_s, k_param_ty.clone(), span, origin))
            };
            let id_k = Self::mk(
                TypedExprKind::Fn {
                    params: vec![TypedParam { id: v_id, name: v_s, ty: k_param_ty, span }],
                    ret_ty: Type::Any,
                    effect_row: non_capture_all(),
                    body: Box::new(k_body),
                },
                cont_fn_type(r_ty.clone()),
                EffectSet::ALLOC,
                span,
                origin,
            );
            let res_any = self.lower_cps(expr, Cont::Obj(id_k), module);
            return Self::from_any(res_any, r_ty);
        }

        let span = expr.span;
        let origin = expr.origin;
        let orig_ty = expr.ty.clone();
        let new_ty = self.rewrite_type(&orig_ty, module);
        let new_eff = non_capture_effects(expr.effects);

        let kind = match expr.kind {
            TypedExprKind::Lit(l) => TypedExprKind::Lit(l),
            TypedExprKind::Var { id, name, type_args } => {
                if let Some(def_ty) = self.orig_def_types.get(&id).cloned() {
                    if Self::types_need_cps_coercion(&def_ty, &orig_ty) {
                        let actual_ty = self.rewrite_type(&def_ty, module);
                        let raw_var = Self::mk(
                            TypedExprKind::Var {
                                id,
                                name,
                                type_args: type_args
                                    .iter()
                                    .map(|t| self.rewrite_type(t, module))
                                    .collect(),
                            },
                            actual_ty,
                            new_eff,
                            span,
                            origin,
                        );
                        return self.coerce_to_expected(raw_var, &def_ty, &orig_ty, module);
                    }
                }
                TypedExprKind::Var {
                    id,
                    name,
                    type_args: type_args.iter().map(|t| self.rewrite_type(t, module)).collect(),
                }
            }
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => {
                let mut r_params: Vec<TypedParam> = params
                    .into_iter()
                    .map(|p| TypedParam { ty: self.rewrite_type(&p.ty, module), ..p })
                    .collect();
                let r_ret = self.rewrite_type(&ret_ty, module);
                if has_concrete_capture(&effect_row) || is_cps_fn_type(&orig_ty) {
                    let (k_id, k_s) = self.fresh_var("__k");
                    let k_ty = cont_fn_type(r_ret.clone());
                    r_params.push(TypedParam { id: k_id, name: k_s, ty: k_ty.clone(), span });
                    let k_var = Self::var(k_id, k_s, k_ty, span, origin);
                    let cps_body = self.lower_cps_with_expected(*body, &ret_ty, Cont::Obj(k_var), module);
                    TypedExprKind::Fn {
                        params: r_params,
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(cps_body),
                    }
                } else {
                    let new_body = self.lower_direct_with_expected(*body, &ret_ty, module);
                    TypedExprKind::Fn {
                        params: r_params,
                        ret_ty: r_ret,
                        effect_row,
                        body: Box::new(new_body),
                    }
                }
            }
            TypedExprKind::App { callee, args } => {
                let orig_param_tys: Vec<Type> = match &callee.ty {
                    Type::Fn { params, arity, rest, .. } => Self::abi_param_types(params, arity, rest.as_deref()),
                    _ => Vec::new(),
                };
                let new_callee = self.lower_direct(*callee, module);
                let new_args = args
                    .into_iter()
                    .enumerate()
                    .map(|(i, a)| {
                        if let Some(exp) = orig_param_tys.get(i) {
                            self.lower_direct_with_expected(a, exp, module)
                        } else {
                            self.lower_direct(a, module)
                        }
                    })
                    .collect();
                TypedExprKind::App { callee: Box::new(new_callee), args: new_args }
            }
            TypedExprKind::If { cond, then_branch, else_branch } => TypedExprKind::If {
                cond: Box::new(self.lower_direct(*cond, module)),
                then_branch: Box::new(self.lower_direct_with_expected(*then_branch, &orig_ty, module)),
                else_branch: Box::new(self.lower_direct_with_expected(*else_branch, &orig_ty, module)),
            },
            TypedExprKind::Let { id, name, generic_params, init, body } => {
                let orig_init_ty = init.ty.clone();
                let new_init = self.lower_direct(*init, module);
                let prev = self.orig_def_types.insert(id, orig_init_ty);
                let new_body = self.lower_direct_with_expected(*body, &orig_ty, module);
                match prev {
                    Some(t) => { self.orig_def_types.insert(id, t); }
                    None => { self.orig_def_types.remove(&id); }
                }
                TypedExprKind::Let {
                    id,
                    name,
                    generic_params,
                    init: Box::new(new_init),
                    body: Box::new(new_body),
                }
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut prevs = Vec::with_capacity(bindings.len());
                for (id, _, ty, _) in &bindings {
                    prevs.push((*id, self.orig_def_types.insert(*id, ty.clone())));
                }
                let new_bindings = bindings
                    .into_iter()
                    .map(|(id, name, ty, init)| {
                        let r_ty = self.rewrite_type(&ty, module);
                        let new_init = self.lower_direct_with_expected(init, &ty, module);
                        (id, name, r_ty, new_init)
                    })
                    .collect();
                let new_body = self.lower_direct_with_expected(*body, &orig_ty, module);
                for (id, prev) in prevs.into_iter().rev() {
                    match prev {
                        Some(t) => { self.orig_def_types.insert(id, t); }
                        None => { self.orig_def_types.remove(&id); }
                    }
                }
                TypedExprKind::LetRec {
                    bindings: new_bindings,
                    body: Box::new(new_body),
                }
            }
            TypedExprKind::Begin(es) => {
                let len = es.len();
                let new_es = es
                    .into_iter()
                    .enumerate()
                    .map(|(i, e)| {
                        if i + 1 == len {
                            self.lower_direct_with_expected(e, &orig_ty, module)
                        } else {
                            self.lower_direct(e, module)
                        }
                    })
                    .collect();
                TypedExprKind::Begin(new_es)
            }
            TypedExprKind::Intrinsic { op, type_args, args } => {
                let new_type_args = type_args.iter().map(|t| self.rewrite_type(t, module)).collect();
                let mut new_args = self.lower_intrinsic_args_direct(op, &orig_ty, args, module);
                if self.rt.is_some() {
                    let thunk_idx = match op {
                        Intrinsic::SpawnTask => Some(0),
                        Intrinsic::ScopeSpawn => Some(1),
                        _ => None,
                    };
                    if let Some(idx) = thunk_idx && let Some(slot) = new_args.get_mut(idx) {
                        let tmp = Self::lit_unit(slot.span, slot.origin);
                        let orig_thunk = std::mem::replace(slot, tmp);
                        *slot = self.wrap_task_thunk_with_id(orig_thunk);
                    }
                }
                if op == Intrinsic::NativeThreadSpawn && self.rt.is_some() {
                    let mut hoisted: Vec<(BindingId, SymbolId, TypedExpr)> = Vec::with_capacity(new_args.len());
                    let mut arg_vars: Vec<TypedExpr> = Vec::with_capacity(new_args.len());
                    for (idx, arg) in new_args.into_iter().enumerate() {
                        let a_ty = arg.ty.clone();
                        let a_span = arg.span;
                        let a_origin = arg.origin;
                        let tmp_id = self.fresh_bid();
                        let tmp_sym = self.syms.intern(&format!("__spawn_arg_{idx}"));
                        hoisted.push((tmp_id, tmp_sym, arg));
                        arg_vars.push(Self::var(tmp_id, tmp_sym, a_ty, a_span, a_origin));
                    }
                    let node = Self::mk(
                        TypedExprKind::Intrinsic { op, type_args: new_type_args, args: arg_vars },
                        new_ty.clone(),
                        new_eff,
                        span,
                        origin,
                    );
                    let mut wrapped = self.wrap_native_thread_spawn_clean_cps(node);
                    for (tmp_id, tmp_sym, init) in hoisted.into_iter().rev() {
                        wrapped = Self::let_expr(tmp_id, tmp_sym, init, wrapped);
                    }
                    return wrapped;
                }
                TypedExprKind::Intrinsic { op, type_args: new_type_args, args: new_args }
            }
            TypedExprKind::MakeRecord { type_id, type_args, fields } => {
                let expected = self.orig_record_fields.get(&type_id).cloned().unwrap_or_default();
                let new_fields = fields
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| {
                        if let Some(exp) = expected.get(i) {
                            self.lower_direct_with_expected(f, exp, module)
                        } else {
                            self.lower_direct(f, module)
                        }
                    })
                    .collect();
                TypedExprKind::MakeRecord {
                    type_id,
                    type_args: type_args.iter().map(|t| self.rewrite_type(t, module)).collect(),
                    fields: new_fields,
                }
            }
            TypedExprKind::FieldGet { target, type_id, field_idx } => TypedExprKind::FieldGet {
                target: Box::new(self.lower_direct(*target, module)),
                type_id,
                field_idx,
            },
            TypedExprKind::FieldSet { target, type_id, field_idx, value } => {
                let exp = self
                    .orig_record_fields
                    .get(&type_id)
                    .and_then(|fs| fs.get(field_idx))
                    .cloned();
                let new_target = self.lower_direct(*target, module);
                let new_val = if let Some(exp) = exp {
                    self.lower_direct_with_expected(*value, &exp, module)
                } else {
                    self.lower_direct(*value, module)
                };
                TypedExprKind::FieldSet {
                    target: Box::new(new_target),
                    type_id,
                    field_idx,
                    value: Box::new(new_val),
                }
            }
            TypedExprKind::MakeVariant { type_id, type_args, tag, fields } => {
                let expected = self.orig_variant_fields.get(&(type_id, tag)).cloned().unwrap_or_default();
                let new_fields = fields
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| {
                        if let Some(exp) = expected.get(i) {
                            self.lower_direct_with_expected(f, exp, module)
                        } else {
                            self.lower_direct(f, module)
                        }
                    })
                    .collect();
                TypedExprKind::MakeVariant {
                    type_id,
                    type_args: type_args.iter().map(|t| self.rewrite_type(t, module)).collect(),
                    tag,
                    fields: new_fields,
                }
            }
            TypedExprKind::Match { scrutinee, arms } => TypedExprKind::Match {
                scrutinee: Box::new(self.lower_direct(*scrutinee, module)),
                arms: arms
                    .into_iter()
                    .map(|arm| TypedMatchArm {
                        pattern: arm.pattern,
                        guard: arm.guard.map(|g| self.lower_direct(g, module)),
                        body: self.lower_direct_with_expected(arm.body, &orig_ty, module),
                    })
                    .collect(),
            },
            TypedExprKind::Raise(v) => TypedExprKind::Raise(Box::new(self.lower_direct(*v, module))),
            TypedExprKind::Try { body, err_id, err_name, err_ty, handler } => {
                // Even in direct position, save & restore dynamic extent stack on catch, and
                // never allow user `catch (e Any)` to intercept internal `__CpsCtrlJump` unwinds!
                let r_err_ty = self.rewrite_type(&err_ty, module);
                let new_body = self.lower_direct_with_expected(*body, &orig_ty, module);
                let new_handler = self.lower_direct_with_expected(*handler, &orig_ty, module);
                let rt = self.rt.as_ref().unwrap();
                let cur_ext_bid = rt.cur_ext_bid;
                let cur_ext_sym = rt.cur_ext_sym;
                let transition_bid = rt.transition_bid;
                let transition_sym = rt.transition_sym;
                let is_cj_bid = rt.is_ctrl_jump_bid;
                let is_cj_sym = rt.is_ctrl_jump_sym;
                let extent_ty = self.extent_ty();
                let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
                let trans_ty = Type::Fn {
                    params: vec![extent_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: non_capture_all(),
                };
                let (saved_id, saved_s) = self.fresh_var("__ext");
                let raw_saved_init = Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty, span, origin));
                let raw_unwind = Self::app(
                    Self::var(transition_bid, transition_sym, trans_ty, span, origin),
                    vec![Self::var(saved_id, saved_s, extent_ty, span, origin)],
                    Type::Int(IntWidth::I64),
                    non_capture_all().upper_bound(),
                );
                let user_handler = Self::begin_expr(vec![raw_unwind, new_handler], span, origin);
                let wrapped_handler = if r_err_ty == Type::Any {
                    let is_cj_ty = Type::Fn {
                        params: vec![Type::Any],
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Bool),
                        effects: non_capture_all(),
                    };
                    let check_cj = Self::app(
                        Self::var(is_cj_bid, is_cj_sym, is_cj_ty, span, origin),
                        vec![Self::var(err_id, err_name, Type::Any, span, origin)],
                        Type::Bool,
                        non_capture_all().upper_bound(),
                    );
                    Self::mk(
                        TypedExprKind::If {
                            cond: Box::new(check_cj),
                            then_branch: Box::new(Self::mk(
                                TypedExprKind::Raise(Box::new(Self::var(err_id, err_name, Type::Any, span, origin))),
                                user_handler.ty.clone(),
                                EffectSet::RAISE,
                                span,
                                origin,
                            )),
                            else_branch: Box::new(user_handler),
                        },
                        new_ty.clone(),
                        non_capture_all().upper_bound(),
                        span,
                        origin,
                    )
                } else {
                    user_handler
                };
                let try_expr = Self::mk(
                    TypedExprKind::Try {
                        body: Box::new(new_body),
                        err_id,
                        err_name,
                        err_ty: r_err_ty,
                        handler: Box::new(wrapped_handler),
                    },
                    new_ty,
                    new_eff.union(EffectSet::READ).union(EffectSet::WRITE),
                    span,
                    origin,
                );
                return Self::let_expr(saved_id, saved_s, raw_saved_init, try_expr);
            }
            TypedExprKind::WithScratch { region, buf_id, buf_name, elem_ty, len, body } => {
                let r_elem = self.rewrite_type(&elem_ty, module);
                TypedExprKind::WithScratch {
                    region,
                    buf_id,
                    buf_name,
                    elem_ty: r_elem,
                    len: Box::new(self.lower_direct(*len, module)),
                    body: Box::new(self.lower_direct_with_expected(*body, &orig_ty, module)),
                }
            }
            TypedExprKind::WithTaskScope { scope_id, scope_name, body } => TypedExprKind::WithTaskScope {
                scope_id,
                scope_name,
                body: Box::new(self.lower_direct_with_expected(*body, &orig_ty, module)),
            },
            TypedExprKind::TryCast { target_ty, value } => TypedExprKind::TryCast {
                target_ty: self.rewrite_type(&target_ty, module),
                value: Box::new(self.lower_direct(*value, module)),
            },
            TypedExprKind::Expect { target_ty, value } => TypedExprKind::Expect {
                target_ty: self.rewrite_type(&target_ty, module),
                value: Box::new(self.lower_direct(*value, module)),
            },
            TypedExprKind::Vau { syntax_params, env_param, ret_ty, body } => TypedExprKind::Vau {
                syntax_params,
                env_param,
                ret_ty: self.rewrite_type(&ret_ty, module),
                body: Box::new(self.lower_direct_with_expected(*body, &ret_ty, module)),
            },
            TypedExprKind::Operate { operative, env, operands } => TypedExprKind::Operate {
                operative: Box::new(self.lower_direct(*operative, module)),
                env: Box::new(self.lower_direct(*env, module)),
                operands,
            },
            TypedExprKind::CaptureEnv { bindings } => TypedExprKind::CaptureEnv {
                bindings: bindings
                    .into_iter()
                    .map(|mut b| {
                        b.ty = self.rewrite_type(&b.ty, module);
                        b
                    })
                    .collect(),
            },
            TypedExprKind::WithDelimiter { .. }
            | TypedExprKind::CallCC { .. }
            | TypedExprKind::WithExtent { .. } => unreachable!("handled by expr_needs_cps"),
        };

        Self::mk(kind, new_ty, new_eff, span, origin)
    }

    fn lower_intrinsic_args_direct(
        &mut self,
        op: Intrinsic,
        orig_res_ty: &Type,
        args: Vec<TypedExpr>,
        module: &mut TypedModule,
    ) -> Vec<TypedExpr> {
        let expected_elem = Self::intrinsic_expected_elem(op, orig_res_ty, &args);
        let is_thread_spawn_cps = op == Intrinsic::NativeThreadSpawn
            && args.first().is_some_and(|a| is_cps_fn_type(&a.ty));
        let mut lowered: Vec<TypedExpr> = args
            .into_iter()
            .enumerate()
            .map(|(i, a)| {
                if let Some((idx, ref exp)) = expected_elem
                    && idx == i
                {
                    self.lower_direct_with_expected(a, exp, module)
                } else {
                    self.lower_direct(a, module)
                }
            })
            .collect();
        if is_thread_spawn_cps && let Some(first) = lowered.first_mut() {
            let tmp = Self::lit_unit(first.span, first.origin);
            let cps_thunk = std::mem::replace(first, tmp);
            *first = self.wrap_cps_thread_thunk(cps_thunk);
        }
        lowered
    }

    /// Temporarily reset all per-thread CPS globals (`__cps_cur_ext`, `__cps_cur_delim`,
    /// `__cps_scratch_depth`, `__cps_susp_k`, `__cps_cur_task_id`) while `NativeThreadSpawn`
    /// snapshots `BSS_GLOBALS` for a new OS worker thread, then restore the parent's values
    /// unconditionally (including on exception) so workers always start with clean sendable CPS state.
    fn wrap_native_thread_spawn_clean_cps(&mut self, spawn_expr: TypedExpr) -> TypedExpr {
        let Some(rt) = self.rt.clone() else {
            return spawn_expr;
        };
        let span = spawn_expr.span;
        let origin = spawn_expr.origin;
        let ret_ty = spawn_expr.ty.clone();
        let eff = spawn_expr.effects.union(EffectSet::READ).union(EffectSet::WRITE);
        let extent_ty = Type::Named { def: rt.extent_tid, args: Vec::new() };
        let delim_ty = Type::Named { def: rt.delim_tid, args: Vec::new() };
        let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
        let cur_delim_ty = Type::Cell(Box::new(delim_ty.clone()));
        let depth_cell_ty = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
        let task_cell_ty = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
        let susp_cell_ty = Type::Cell(Box::new(Type::Any));
        let (saved_ext_id, saved_ext_s) = self.fresh_var("__saved_ext");
        let (saved_del_id, saved_del_s) = self.fresh_var("__saved_del");
        let (saved_dep_id, saved_dep_s) = self.fresh_var("__saved_dep");
        let (saved_susp_id, saved_susp_s) = self.fresh_var("__saved_susp");
        let (saved_task_id, saved_task_s) = self.fresh_var("__saved_task");
        let (res_id, res_s) = self.fresh_var("__spawn_res");
        let (err_id, err_s) = self.fresh_var("__spawn_err");
        let cur_ext_var = || Self::var(rt.cur_ext_bid, rt.cur_ext_sym, cur_ext_ty.clone(), span, origin);
        let root_ext_var = Self::var(rt.root_ext_bid, rt.root_ext_sym, extent_ty.clone(), span, origin);
        let cur_del_var = || Self::var(rt.cur_delim_bid, rt.cur_delim_sym, cur_delim_ty.clone(), span, origin);
        let root_del_var = Self::var(rt.root_delim_bid, rt.root_delim_sym, delim_ty.clone(), span, origin);
        let depth_var = || Self::var(rt.scratch_depth_bid, rt.scratch_depth_sym, depth_cell_ty.clone(), span, origin);
        let susp_var = || Self::var(rt.susp_k_bid, rt.susp_k_sym, susp_cell_ty.clone(), span, origin);
        let task_var = || Self::var(rt.cur_task_bid, rt.cur_task_sym, task_cell_ty.clone(), span, origin);
        let mk_restore = || {
            vec![
                Self::cell_set(cur_ext_var(), Self::var(saved_ext_id, saved_ext_s, extent_ty.clone(), span, origin)),
                Self::cell_set(cur_del_var(), Self::var(saved_del_id, saved_del_s, delim_ty.clone(), span, origin)),
                Self::cell_set(depth_var(), Self::var(saved_dep_id, saved_dep_s, Type::Int(IntWidth::I64), span, origin)),
                Self::cell_set(susp_var(), Self::var(saved_susp_id, saved_susp_s, Type::Any, span, origin)),
                Self::cell_set(task_var(), Self::var(saved_task_id, saved_task_s, Type::Int(IntWidth::I64), span, origin)),
            ]
        };
        let mut ok_stmts = mk_restore();
        ok_stmts.push(Self::var(res_id, res_s, ret_ty.clone(), span, origin));
        let inner_body = Self::begin_expr(ok_stmts, span, origin);
        let mut err_stmts = mk_restore();
        err_stmts.push(Self::mk(
            TypedExprKind::Raise(Box::new(Self::var(err_id, err_s, Type::Any, span, origin))),
            ret_ty.clone(),
            EffectSet::RAISE,
            span,
            origin,
        ));
        let protected_spawn = Self::mk(
            TypedExprKind::Try {
                body: Box::new(spawn_expr),
                err_id,
                err_name: err_s,
                err_ty: Type::Any,
                handler: Box::new(Self::begin_expr(err_stmts, span, origin)),
            },
            ret_ty,
            eff,
            span,
            origin,
        );
        let do_spawn = Self::begin_expr(
            vec![
                Self::cell_set(cur_ext_var(), root_ext_var),
                Self::cell_set(cur_del_var(), root_del_var),
                Self::cell_set(depth_var(), Self::lit_i64(0, span, origin)),
                Self::cell_set(susp_var(), Self::to_any(Self::lit_unit(span, origin))),
                Self::cell_set(task_var(), Self::lit_i64(0, span, origin)),
                Self::let_expr(res_id, res_s, protected_spawn, inner_body),
            ],
            span,
            origin,
        );
        let bind_task = Self::let_expr(saved_task_id, saved_task_s, Self::cell_get(task_var()), do_spawn);
        let bind_susp = Self::let_expr(saved_susp_id, saved_susp_s, Self::cell_get(susp_var()), bind_task);
        let bind_dep = Self::let_expr(saved_dep_id, saved_dep_s, Self::cell_get(depth_var()), bind_susp);
        let bind_del = Self::let_expr(saved_del_id, saved_del_s, Self::cell_get(cur_del_var()), bind_dep);
        let mut out = Self::let_expr(saved_ext_id, saved_ext_s, Self::cell_get(cur_ext_var()), bind_del);
        out.effects = out.effects.union(eff);
        out
    }

    /// Wrap a CPS thunk `(Fn ((Fn (Any) Any)) Any)` into a pure direct-style
    /// `(Fn () Any)` closure for `NativeThreadSpawn`, invoking it with the
    /// identity continuation so worker OS threads never mutate global delimiter cells.
    /// Evaluates `cps_thunk` eagerly on the caller thread before constructing the
    /// wrapper closure so arbitrary argument expressions run in the caller's dynamic
    /// extent and never capture caller-local non-sendable bindings in the worker.
    fn wrap_cps_thread_thunk(&mut self, cps_thunk: TypedExpr) -> TypedExpr {
        let span = cps_thunk.span;
        let origin = cps_thunk.origin;
        let eff_nc = non_capture_all().upper_bound();
        let (th_id, th_s) = self.fresh_var("__cps_th");
        let th_ty = cps_thunk.ty.clone();
        let (v_id, v_s) = self.fresh_var("__thr_v");
        let id_k = Self::mk(
            TypedExprKind::Fn {
                params: vec![TypedParam { id: v_id, name: v_s, ty: Type::Any, span }],
                ret_ty: Type::Any,
                effect_row: non_capture_all(),
                body: Box::new(Self::var(v_id, v_s, Type::Any, span, origin)),
            },
            cont_fn_type(Type::Any),
            EffectSet::ALLOC,
            span,
            origin,
        );
        let call_body = Self::app(Self::var(th_id, th_s, th_ty, span, origin), vec![id_k], Type::Any, eff_nc);
        let direct_fn_ty = Type::Fn {
            params: Vec::new(),
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Any),
            effects: non_capture_all(),
        };
        let wrapper = Self::mk(
            TypedExprKind::Fn {
                params: Vec::new(),
                ret_ty: Type::Any,
                effect_row: non_capture_all(),
                body: Box::new(call_body),
            },
            direct_fn_ty,
            EffectSet::ALLOC,
            span,
            origin,
        );
        Self::let_expr(th_id, th_s, cps_thunk, wrapper)
    }

    /// Wrap a spawned task thunk so it executes with a unique `__cps_cur_task_id`
    /// (enforcing cross-task continuation transfer rejection) and restores the previous ID on exit/raise.
    fn wrap_task_thunk_with_id(&mut self, thunk: TypedExpr) -> TypedExpr {
        let Some(rt) = self.rt.clone() else {
            return thunk;
        };
        let Type::Fn { params: fn_params, ret, .. } = thunk.ty.clone() else {
            return thunk;
        };
        let span = thunk.span;
        let origin = thunk.origin;
        let ret_ty = *ret;
        let eff_nc = non_capture_all().upper_bound();
        let i64_ty = Type::Int(IntWidth::I64);
        let cell_i64_ty = Type::Cell(Box::new(i64_ty.clone()));
        let (fn_id, fn_s) = self.fresh_var("__task_fn");
        let (tid_id, tid_s) = self.fresh_var("__task_tid");
        let (prev_id, prev_s) = self.fresh_var("__task_prev_tid");
        let (res_id, res_s) = self.fresh_var("__task_res");
        let (exn_id, exn_s) = self.fresh_var("__task_exn");
        let mut wrapper_params = Vec::with_capacity(fn_params.len());
        let mut call_args = Vec::with_capacity(fn_params.len());
        for pty in &fn_params {
            let (pid, ps) = self.fresh_var("__task_arg");
            wrapper_params.push(TypedParam { id: pid, name: ps, ty: pty.clone(), span });
            call_args.push(Self::var(pid, ps, pty.clone(), span, origin));
        }
        let next_id_var = || Self::var(rt.next_id_bid, rt.next_id_sym, cell_i64_ty.clone(), span, origin);
        let cur_task_var = || Self::var(rt.cur_task_bid, rt.cur_task_sym, cell_i64_ty.clone(), span, origin);
        let next_tid_expr = Self::begin_expr(
            vec![
                Self::cell_set(
                    next_id_var(),
                    Self::mk(
                        TypedExprKind::Intrinsic {
                            op: Intrinsic::IntAdd,
                            type_args: Vec::new(),
                            args: vec![Self::cell_get(next_id_var()), Self::lit_i64(1, span, origin)],
                        },
                        i64_ty.clone(),
                        EffectSet::READ,
                        span,
                        origin,
                    ),
                ),
                Self::cell_get(next_id_var()),
            ],
            span,
            origin,
        );
        let invoke = Self::app(
            Self::var(fn_id, fn_s, thunk.ty.clone(), span, origin),
            call_args,
            ret_ty.clone(),
            eff_nc,
        );
        let restore_prev = || {
            Self::cell_set(
                cur_task_var(),
                Self::var(prev_id, prev_s, i64_ty.clone(), span, origin),
            )
        };
        let try_body = Self::let_expr(
            res_id,
            res_s,
            invoke,
            Self::begin_expr(
                vec![restore_prev(), Self::var(res_id, res_s, ret_ty.clone(), span, origin)],
                span,
                origin,
            ),
        );
        let catch_handler = Self::begin_expr(
            vec![
                restore_prev(),
                Self::mk(
                    TypedExprKind::Raise(Box::new(Self::var(exn_id, exn_s, Type::Any, span, origin))),
                    ret_ty.clone(),
                    EffectSet::RAISE,
                    span,
                    origin,
                ),
            ],
            span,
            origin,
        );
        let guarded = Self::mk(
            TypedExprKind::Try {
                body: Box::new(try_body),
                err_id: exn_id,
                err_name: exn_s,
                err_ty: Type::Any,
                handler: Box::new(catch_handler),
            },
            ret_ty.clone(),
            eff_nc,
            span,
            origin,
        );
        let wrapper_body = Self::let_expr(
            prev_id,
            prev_s,
            Self::cell_get(cur_task_var()),
            Self::begin_expr(
                vec![
                    Self::cell_set(
                        cur_task_var(),
                        Self::var(tid_id, tid_s, i64_ty.clone(), span, origin),
                    ),
                    guarded,
                ],
                span,
                origin,
            ),
        );
        let wrapper_fn = Self::mk(
            TypedExprKind::Fn {
                params: wrapper_params,
                ret_ty: ret_ty.clone(),
                effect_row: non_capture_all(),
                body: Box::new(wrapper_body),
            },
            Type::Fn {
                params: fn_params,
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(ret_ty),
                effects: non_capture_all(),
            },
            EffectSet::ALLOC,
            span,
            origin,
        );
        Self::let_expr(fn_id, fn_s, thunk, Self::let_expr(tid_id, tid_s, next_tid_expr, wrapper_fn))
    }

    // -----------------------------------------------------------------------
    // One-Pass Danvy-Filinski CPS Lowering
    // -----------------------------------------------------------------------

    fn apply_cont(&mut self, cont: Cont<'a>, val: TypedExpr, module: &mut TypedModule) -> TypedExpr {
        if val.ty == Type::Never {
            let sp = val.span;
            let orig = val.origin;
            return Self::begin_expr(
                vec![val, Self::to_any(Self::lit_unit(sp, orig))],
                sp,
                orig,
            );
        }
        match cont {
            Cont::Meta(f) => f(self, module, val),
            Cont::Obj(k) => Self::app(k, vec![val], Type::Any, non_capture_all().upper_bound()),
        }
    }

    fn reify_cont(
        &mut self,
        cont: Cont<'a>,
        val_ty: Type,
        span: Span,
        origin: OriginId,
        module: &mut TypedModule,
    ) -> TypedExpr {
        if val_ty == Type::Never {
            let (v_id, v_s) = self.fresh_var("__never_v");
            let body = Self::raise_str(
                "internal error: unreachable continuation of Never expression invoked",
                Type::Any,
                span,
                origin,
            );
            return Self::mk(
                TypedExprKind::Fn {
                    params: vec![TypedParam { id: v_id, name: v_s, ty: Type::Unit, span }],
                    ret_ty: Type::Any,
                    effect_row: non_capture_all(),
                    body: Box::new(body),
                },
                cont_fn_type(Type::Unit),
                EffectSet::ALLOC,
                span,
                origin,
            );
        }
        match cont {
            Cont::Obj(k) => k,
            Cont::Meta(f) => {
                let (v_id, v_s) = self.fresh_var("__v");
                let var_v = Self::var(v_id, v_s, val_ty.clone(), span, origin);
                let body = f(self, module, var_v);
                Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: v_id, name: v_s, ty: val_ty.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(body),
                    },
                    cont_fn_type(val_ty),
                    EffectSet::ALLOC,
                    span,
                    origin,
                )
            }
        }
    }

    /// Evaluate a list of expressions strictly left-to-right in CPS, then invoke `done` with
    /// the resulting pure/direct values.
    fn lower_cps_list(
        &mut self,
        mut exprs: Vec<(TypedExpr, Option<Type>)>,
        done: Box<dyn FnOnce(&mut CpsCtx<'a>, &mut TypedModule, Vec<TypedExpr>) -> TypedExpr + 'a>,
        module: &mut TypedModule,
    ) -> TypedExpr {
        if exprs.is_empty() {
            return done(self, module, Vec::new());
        }
        let (mut first, exp) = exprs.remove(0);
        let rest = exprs;
        if matches!(first.kind, TypedExprKind::Lit(TypedLiteral::Absent)) {
            first.ty = self.rewrite_type(&first.ty, module);
            return self.lower_cps_list(
                rest,
                Box::new(move |ctx2, m2, mut vals| {
                    let mut all = Vec::with_capacity(vals.len() + 1);
                    all.push(first);
                    all.append(&mut vals);
                    done(ctx2, m2, all)
                }),
                module,
            );
        }
        let cont = Cont::Meta(Box::new(move |ctx, m, val| {
            let span = val.span;
            let origin = val.origin;
            let (tmp_id, tmp_s) = ctx.fresh_var("__arg");
            let val_ty = val.ty.clone();
            let rest_expr = ctx.lower_cps_list(
                rest,
                Box::new(move |ctx2, m2, mut vals| {
                    let mut all = Vec::with_capacity(vals.len() + 1);
                    all.push(Self::var(tmp_id, tmp_s, val_ty, span, origin));
                    all.append(&mut vals);
                    done(ctx2, m2, all)
                }),
                m,
            );
            Self::let_expr(tmp_id, tmp_s, val, rest_expr)
        }));
        if let Some(exp_ty) = exp {
            self.lower_cps_with_expected(first, &exp_ty, cont, module)
        } else {
            self.lower_cps(first, cont, module)
        }
    }

    fn lower_cps_with_expected(
        &mut self,
        expr: TypedExpr,
        orig_expected_ty: &Type,
        cont: Cont<'a>,
        module: &mut TypedModule,
    ) -> TypedExpr {
        let orig_src_ty = expr.ty.clone();
        if Self::types_need_cps_coercion(&orig_src_ty, orig_expected_ty) {
            let expected = orig_expected_ty.clone();
            let wrapped_cont = Cont::Meta(Box::new(move |ctx, m, val| {
                let coerced = ctx.coerce_to_expected(val, &orig_src_ty, &expected, m);
                ctx.apply_cont(cont, coerced, m)
            }));
            self.lower_cps(expr, wrapped_cont, module)
        } else {
            self.lower_cps(expr, cont, module)
        }
    }

    fn lower_cps(&mut self, expr: TypedExpr, cont: Cont<'a>, module: &mut TypedModule) -> TypedExpr {
        // Fast path: non-capturing expression runs 100% direct-style with zero continuation closures!
        if !expr_needs_cps(&expr) {
            let direct = self.lower_direct(expr, module);
            return self.apply_cont(cont, direct, module);
        }

        let span = expr.span;
        let origin = expr.origin;
        let orig_ty = expr.ty.clone();
        let orig_eff = expr.effects;
        let r_ty = self.rewrite_type(&orig_ty, module);
        let eff_nc = non_capture_all().upper_bound();

        match expr.kind {
            TypedExprKind::WithDelimiter { body } => {
                // Multi-prompt delimited control: allocate a unique delimiter ID, run body in a
                // tail-recursive prompt driver that catches `__CpsCtrlJump(kind=1)` targeting this
                // prompt directly while transparently splicing scheduler suspend continuations
                // across enclosing user prompts (preserving prompt activation, extent trees, and
                // outer continuations on resume) and deactivating/forwarding non-suspend escapes.
                let cont_any_tid = self.cont_record_tid(&Type::Any, module);
                let cont_any_ty = Type::Named { def: cont_any_tid, args: Vec::new() };
                let cont_any_kfn_ty = cont_fn_type(Type::Any);
                let k_out_fn = self.reify_cont(cont, r_ty.clone(), span, origin, module);
                let k_out_ty = k_out_fn.ty.clone();
                let (k_out_id, k_out_s) = self.fresh_var("__delim_kout");

                let rt = self.rt.as_ref().unwrap();
                let delim_tid = rt.delim_tid;
                let extent_tid = rt.extent_tid;
                let ctrl_jump_tid = rt.ctrl_jump_tid;
                let cur_ext_bid = rt.cur_ext_bid;
                let cur_ext_sym = rt.cur_ext_sym;
                let cur_delim_bid = rt.cur_delim_bid;
                let cur_delim_sym = rt.cur_delim_sym;
                let next_id_bid = rt.next_id_bid;
                let next_id_sym = rt.next_id_sym;
                let cur_task_bid = rt.cur_task_bid;
                let cur_task_sym = rt.cur_task_sym;
                let susp_k_bid = rt.susp_k_bid;
                let susp_k_sym = rt.susp_k_sym;
                let rewind_bid = rt.rewind_bid;
                let rewind_sym = rt.rewind_sym;
                let transition_bid = rt.transition_bid;
                let transition_sym = rt.transition_sym;
                let run_handlers_bid = rt.run_handlers_bid;
                let run_handlers_sym = rt.run_handlers_sym;
                let is_cj_bid = rt.is_ctrl_jump_bid;
                let is_cj_sym = rt.is_ctrl_jump_sym;
                let delim_ty = self.delim_ty();
                let extent_ty = self.extent_ty();
                let jump_ty = Type::Named { def: ctrl_jump_tid, args: Vec::new() };
                let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
                let cur_delim_ty = Type::Cell(Box::new(delim_ty.clone()));
                let cell_i64 = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
                let cell_any = Type::Cell(Box::new(Type::Any));
                let rewind_ty = Type::Fn {
                    params: vec![Type::Int(IntWidth::I64), extent_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Unit),
                    effects: non_capture_all(),
                };
                let trans_ty = Type::Fn {
                    params: vec![extent_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: non_capture_all(),
                };
                let thunk_ty = Type::Fn {
                    params: Vec::new(),
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };
                let run_handlers_ty = Type::Fn {
                    params: vec![extent_ty.clone(), Type::Int(IntWidth::I64), thunk_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };
                let drive_ty = Type::Fn {
                    params: vec![thunk_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };
                let is_cj_ty = Type::Fn {
                    params: vec![Type::Any],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Bool),
                    effects: non_capture_all(),
                };

                let (prev_d_id, prev_d_s) = self.fresh_var("__prev_d");
                let (saved_e_id, saved_e_s) = self.fresh_var("__delim_ext");
                let (did_id, did_s) = self.fresh_var("__delim_id");
                let (new_d_id, new_d_s) = self.fresh_var("__delim");
                let (v_id, v_s) = self.fresh_var("__dv");
                let (res_id, res_s) = self.fresh_var("__dres");
                let (err_id, err_s) = self.fresh_var("__derr");
                let (j_id, j_s) = self.fresh_var("__dj");
                let (drive_id, drive_s) = self.fresh_var("__drive");
                let (th_id, th_s) = self.fresh_var("__dth");
                let (again_id, again_s) = self.fresh_var("__dagain");
                let (next_th_id, next_th_s) = self.fresh_var("__dnext");
                let (d_out_id, d_out_s) = self.fresh_var("__dout");
                let (sk_raw_id, sk_raw_s) = self.fresh_var("__dsk_raw");
                let (sk_ce_id, sk_ce_s) = self.fresh_var("__dsk_ce");
                let (sk_id, sk_s) = self.fresh_var("__dsk");
                let (sk_tgt_id, sk_tgt_s) = self.fresh_var("__dsk_tgt");
                let (sk_kfn_id, sk_kfn_s) = self.fresh_var("__dsk_kfn");
                let (rv_id, rv_s) = self.fresh_var("__dsk_rv");
                let (rres_id, rres_s) = self.fresh_var("__dsk_res");
                let cell_bool = Type::Cell(Box::new(Type::Bool));
                let cell_thunk = Type::Cell(Box::new(thunk_ty.clone()));

                let id_k_ty = cont_param_ty(r_ty.clone());
                let id_k = Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: v_id, name: v_s, ty: id_k_ty.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::to_any(Self::var(v_id, v_s, id_k_ty.clone(), span, origin))),
                    },
                    cont_fn_type(id_k_ty),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let cps_body = self.lower_cps_with_expected(*body, &orig_ty, Cont::Obj(id_k), module);
                let init_thunk = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(cps_body),
                    },
                    thunk_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );

                let mk_deactivate = || {
                    Self::field_set(
                        Self::var(new_d_id, new_d_s, delim_ty.clone(), span, origin),
                        delim_tid,
                        0,
                        Self::lit_bool(false, span, origin),
                    )
                };
                let mk_restore = || {
                    Self::cell_set(
                        Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty.clone(), span, origin),
                        Self::var(prev_d_id, prev_d_s, delim_ty.clone(), span, origin),
                    )
                };
                let mk_clear_susp = || {
                    Self::cell_set(
                        Self::var(susp_k_bid, susp_k_sym, cell_any.clone(), span, origin),
                        Self::to_any(Self::lit_unit(span, origin)),
                    )
                };
                let mk_unwind = || {
                    Self::app(
                        Self::var(transition_bid, transition_sym, trans_ty.clone(), span, origin),
                        vec![Self::var(saved_e_id, saved_e_s, extent_ty.clone(), span, origin)],
                        Type::Int(IntWidth::I64),
                        eff_nc,
                    )
                };
                let mk_call_k_out = |res_var: TypedExpr| {
                    let arg = if r_ty == Type::Never {
                        Self::lit_unit(span, origin)
                    } else {
                        Self::from_any(res_var, r_ty.clone())
                    };
                    Self::app(
                        Self::var(k_out_id, k_out_s, k_out_ty.clone(), span, origin),
                        vec![arg],
                        Type::Any,
                        eff_nc,
                    )
                };

                let j_kind = Self::field_get(
                    Self::var(j_id, j_s, jump_ty.clone(), span, origin),
                    ctrl_jump_tid,
                    0,
                    Type::Int(IntWidth::I64),
                );
                let j_td = Self::field_get(
                    Self::var(j_id, j_s, jump_ty.clone(), span, origin),
                    ctrl_jump_tid,
                    2,
                    delim_ty.clone(),
                );
                let j_td_id = Self::field_get(j_td, delim_tid, 3, Type::Int(IntWidth::I64));
                let j_thunk = Self::field_get(
                    Self::var(j_id, j_s, jump_ty.clone(), span, origin),
                    ctrl_jump_tid,
                    3,
                    thunk_ty.clone(),
                );
                let is_my_delim = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::intrinsic_cmp(Intrinsic::Eq, j_kind, Self::lit_i64(1, span, origin))),
                        then_branch: Box::new(Self::intrinsic_cmp(
                            Intrinsic::Eq,
                            j_td_id,
                            Self::var(did_id, did_s, Type::Int(IntWidth::I64), span, origin),
                        )),
                        else_branch: Box::new(Self::lit_bool(false, span, origin)),
                    },
                    Type::Bool,
                    EffectSet::READ,
                    span,
                    origin,
                );

                // When escaping to an outer prompt, check whether this is a scheduler suspend
                // continuation anchored at this prompt (`__cps_susp_k.delim.id == did`). If so,
                // splice this prompt's driver, inner extent rewind/handlers, and outer continuation
                // into the suspended continuation and keep `new_d.active == true`.
                let normal_escape = Self::begin_expr(
                    vec![
                        mk_deactivate(),
                        mk_restore(),
                        Self::mk(
                            TypedExprKind::Raise(Box::new(Self::var(err_id, err_s, Type::Any, span, origin))),
                            Type::Any,
                            EffectSet::RAISE,
                            span,
                            origin,
                        ),
                    ],
                    span,
                    origin,
                );
                let saved_e_id_f = Self::field_get(
                    Self::var(saved_e_id, saved_e_s, extent_ty.clone(), span, origin),
                    extent_tid,
                    0,
                    Type::Int(IntWidth::I64),
                );
                let saved_e_depth_f = Self::field_get(
                    Self::var(saved_e_id, saved_e_s, extent_ty.clone(), span, origin),
                    extent_tid,
                    1,
                    Type::Int(IntWidth::I64),
                );
                let call_prev_kfn_thunk = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::app(
                            Self::var(sk_kfn_id, sk_kfn_s, cont_any_kfn_ty.clone(), span, origin),
                            vec![Self::var(rv_id, rv_s, Type::Any, span, origin)],
                            Type::Any,
                            eff_nc,
                        )),
                    },
                    thunk_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let resume_inner_thunk = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::begin_expr(
                            vec![
                                Self::app(
                                    Self::var(rewind_bid, rewind_sym, rewind_ty, span, origin),
                                    vec![
                                        saved_e_id_f,
                                        Self::var(sk_tgt_id, sk_tgt_s, extent_ty.clone(), span, origin),
                                    ],
                                    Type::Unit,
                                    eff_nc,
                                ),
                                Self::app(
                                    Self::var(run_handlers_bid, run_handlers_sym, run_handlers_ty, span, origin),
                                    vec![
                                        Self::var(sk_tgt_id, sk_tgt_s, extent_ty.clone(), span, origin),
                                        saved_e_depth_f,
                                        call_prev_kfn_thunk,
                                    ],
                                    Type::Any,
                                    eff_nc,
                                ),
                            ],
                            span,
                            origin,
                        )),
                    },
                    thunk_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let wrapped_kfn = Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: rv_id, name: rv_s, ty: Type::Any, span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::begin_expr(
                            vec![
                                Self::cell_set(
                                    Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty.clone(), span, origin),
                                    Self::var(new_d_id, new_d_s, delim_ty.clone(), span, origin),
                                ),
                                Self::cell_set(
                                    Self::var(
                                        cur_task_bid,
                                        cur_task_sym,
                                        Type::Cell(Box::new(Type::Int(IntWidth::I64))),
                                        span,
                                        origin,
                                    ),
                                    Self::field_get(
                                        Self::var(new_d_id, new_d_s, delim_ty.clone(), span, origin),
                                        delim_tid,
                                        2,
                                        Type::Int(IntWidth::I64),
                                    ),
                                ),
                                Self::let_expr(
                                    rres_id,
                                    rres_s,
                                    Self::app(
                                        Self::var(drive_id, drive_s, drive_ty.clone(), span, origin),
                                        vec![resume_inner_thunk],
                                        Type::Any,
                                        eff_nc,
                                    ),
                                    Self::begin_expr(
                                        vec![
                                            mk_unwind(),
                                            mk_deactivate(),
                                            mk_restore(),
                                            mk_call_k_out(Self::var(rres_id, rres_s, Type::Any, span, origin)),
                                        ],
                                        span,
                                        origin,
                                    ),
                                ),
                            ],
                            span,
                            origin,
                        )),
                    },
                    cont_any_kfn_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let splice_susp_k = Self::let_expr(
                    sk_tgt_id,
                    sk_tgt_s,
                    Self::field_get(
                        Self::var(sk_id, sk_s, cont_any_ty.clone(), span, origin),
                        cont_any_tid,
                        1,
                        extent_ty.clone(),
                    ),
                    Self::let_expr(
                        sk_kfn_id,
                        sk_kfn_s,
                        Self::field_get(
                            Self::var(sk_id, sk_s, cont_any_ty.clone(), span, origin),
                            cont_any_tid,
                            2,
                            cont_any_kfn_ty,
                        ),
                        Self::begin_expr(
                            vec![
                                Self::field_set(
                                    Self::var(sk_id, sk_s, cont_any_ty.clone(), span, origin),
                                    cont_any_tid,
                                    0,
                                    Self::var(prev_d_id, prev_d_s, delim_ty.clone(), span, origin),
                                ),
                                Self::field_set(
                                    Self::var(sk_id, sk_s, cont_any_ty.clone(), span, origin),
                                    cont_any_tid,
                                    1,
                                    Self::var(saved_e_id, saved_e_s, extent_ty.clone(), span, origin),
                                ),
                                Self::field_set(
                                    Self::var(sk_id, sk_s, cont_any_ty.clone(), span, origin),
                                    cont_any_tid,
                                    2,
                                    wrapped_kfn,
                                ),
                                mk_restore(),
                                Self::mk(
                                    TypedExprKind::Raise(Box::new(Self::var(err_id, err_s, Type::Any, span, origin))),
                                    Type::Any,
                                    EffectSet::RAISE,
                                    span,
                                    origin,
                                ),
                            ],
                            span,
                            origin,
                        ),
                    ),
                );
                let is_sk_cont = Self::mk(
                    TypedExprKind::Try {
                        body: Box::new(Self::begin_expr(
                            vec![
                                Self::from_any(
                                    Self::var(sk_raw_id, sk_raw_s, Type::Any, span, origin),
                                    cont_any_ty.clone(),
                                ),
                                Self::lit_bool(true, span, origin),
                            ],
                            span,
                            origin,
                        )),
                        err_id: sk_ce_id,
                        err_name: sk_ce_s,
                        err_ty: Type::Any,
                        handler: Box::new(Self::lit_bool(false, span, origin)),
                    },
                    Type::Bool,
                    eff_nc,
                    span,
                    origin,
                );
                let sk_delim = Self::field_get(
                    Self::var(sk_id, sk_s, cont_any_ty.clone(), span, origin),
                    cont_any_tid,
                    0,
                    delim_ty.clone(),
                );
                let sk_delim_id = Self::field_get(sk_delim, delim_tid, 3, Type::Int(IntWidth::I64));
                let else_branch = Self::let_expr(
                    sk_raw_id,
                    sk_raw_s,
                    Self::cell_get(Self::var(susp_k_bid, susp_k_sym, cell_any.clone(), span, origin)),
                    Self::mk(
                        TypedExprKind::If {
                            cond: Box::new(is_sk_cont),
                            then_branch: Box::new(Self::let_expr(
                                sk_id,
                                sk_s,
                                Self::from_any(
                                    Self::var(sk_raw_id, sk_raw_s, Type::Any, span, origin),
                                    cont_any_ty,
                                ),
                                Self::mk(
                                    TypedExprKind::If {
                                        cond: Box::new(Self::intrinsic_cmp(
                                            Intrinsic::Eq,
                                            sk_delim_id,
                                            Self::var(did_id, did_s, Type::Int(IntWidth::I64), span, origin),
                                        )),
                                        then_branch: Box::new(splice_susp_k),
                                        else_branch: Box::new(normal_escape.clone()),
                                    },
                                    Type::Any,
                                    eff_nc,
                                    span,
                                    origin,
                                ),
                            )),
                            else_branch: Box::new(normal_escape),
                        },
                        Type::Any,
                        eff_nc,
                        span,
                        origin,
                    ),
                );

                let handle_ctrl_jump = Self::let_expr(
                    j_id,
                    j_s,
                    Self::from_any(Self::var(err_id, err_s, Type::Any, span, origin), jump_ty),
                    Self::mk(
                        TypedExprKind::If {
                            cond: Box::new(is_my_delim),
                            then_branch: Box::new(Self::begin_expr(
                                vec![
                                    mk_clear_susp(),
                                    Self::cell_set(
                                        Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty.clone(), span, origin),
                                        Self::var(new_d_id, new_d_s, delim_ty.clone(), span, origin),
                                    ),
                                    Self::cell_set(
                                        Self::var(next_th_id, next_th_s, cell_thunk.clone(), span, origin),
                                        j_thunk,
                                    ),
                                    Self::cell_set(
                                        Self::var(again_id, again_s, cell_bool.clone(), span, origin),
                                        Self::lit_bool(true, span, origin),
                                    ),
                                    Self::to_any(Self::lit_unit(span, origin)),
                                ],
                                span,
                                origin,
                            )),
                            else_branch: Box::new(else_branch),
                        },
                        Type::Any,
                        eff_nc,
                        span,
                        origin,
                    ),
                );
                let handle_user_err = Self::begin_expr(
                    vec![
                        mk_clear_susp(),
                        mk_unwind(),
                        mk_deactivate(),
                        mk_restore(),
                        Self::mk(
                            TypedExprKind::Raise(Box::new(Self::var(err_id, err_s, Type::Any, span, origin))),
                            Type::Any,
                            EffectSet::RAISE,
                            span,
                            origin,
                        ),
                    ],
                    span,
                    origin,
                );
                let drive_catch = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::app(
                            Self::var(is_cj_bid, is_cj_sym, is_cj_ty, span, origin),
                            vec![Self::var(err_id, err_s, Type::Any, span, origin)],
                            Type::Bool,
                            eff_nc,
                        )),
                        then_branch: Box::new(handle_ctrl_jump),
                        else_branch: Box::new(handle_user_err),
                    },
                    Type::Any,
                    eff_nc,
                    span,
                    origin,
                );
                let drive_body = Self::begin_expr(
                    vec![
                        Self::cell_set(
                            Self::var(again_id, again_s, cell_bool.clone(), span, origin),
                            Self::lit_bool(false, span, origin),
                        ),
                        Self::let_expr(
                            d_out_id,
                            d_out_s,
                            Self::mk(
                                TypedExprKind::Try {
                                    body: Box::new(Self::app(
                                        Self::var(th_id, th_s, thunk_ty.clone(), span, origin),
                                        Vec::new(),
                                        Type::Any,
                                        eff_nc,
                                    )),
                                    err_id,
                                    err_name: err_s,
                                    err_ty: Type::Any,
                                    handler: Box::new(drive_catch),
                                },
                                Type::Any,
                                eff_nc,
                                span,
                                origin,
                            ),
                            Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::cell_get(Self::var(again_id, again_s, cell_bool, span, origin))),
                                    then_branch: Box::new(Self::app(
                                        Self::var(drive_id, drive_s, drive_ty.clone(), span, origin),
                                        vec![Self::cell_get(Self::var(next_th_id, next_th_s, cell_thunk, span, origin))],
                                        Type::Any,
                                        eff_nc,
                                    )),
                                    else_branch: Box::new(Self::var(d_out_id, d_out_s, Type::Any, span, origin)),
                                },
                                Type::Any,
                                eff_nc,
                                span,
                                origin,
                            ),
                        ),
                    ],
                    span,
                    origin,
                );
                let drive_fn = Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: th_id, name: th_s, ty: thunk_ty.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(drive_body),
                    },
                    drive_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let dummy_thunk = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::to_any(Self::lit_unit(span, origin))),
                    },
                    thunk_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let run_drive = Self::let_expr(
                    again_id,
                    again_s,
                    Self::cell_new(Self::lit_bool(false, span, origin)),
                    Self::let_expr(
                        next_th_id,
                        next_th_s,
                        Self::cell_new(dummy_thunk),
                        Self::mk(
                            TypedExprKind::LetRec {
                                bindings: vec![(drive_id, drive_s, drive_ty.clone(), drive_fn)],
                                body: Box::new(Self::let_expr(
                                    res_id,
                                    res_s,
                                    Self::app(
                                        Self::var(drive_id, drive_s, drive_ty, span, origin),
                                        vec![init_thunk],
                                        Type::Any,
                                        eff_nc,
                                    ),
                                    Self::begin_expr(
                                        vec![
                                            mk_unwind(),
                                            mk_deactivate(),
                                            mk_restore(),
                                            mk_call_k_out(Self::var(res_id, res_s, Type::Any, span, origin)),
                                        ],
                                        span,
                                        origin,
                                    ),
                                )),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        ),
                    ),
                );

                let base_depth = Self::field_get(
                    Self::var(saved_e_id, saved_e_s, extent_ty.clone(), span, origin),
                    extent_tid,
                    1,
                    Type::Int(IntWidth::I64),
                );
                let bump_next_id = Self::cell_set(
                    Self::var(next_id_bid, next_id_sym, cell_i64.clone(), span, origin),
                    Self::intrinsic_i64(
                        Intrinsic::IntAdd,
                        Self::var(did_id, did_s, Type::Int(IntWidth::I64), span, origin),
                        Self::lit_i64(1, span, origin),
                    ),
                );
                let make_delim = Self::mk(
                    TypedExprKind::MakeRecord {
                        type_id: delim_tid,
                        type_args: Vec::new(),
                        fields: vec![
                            Self::lit_bool(true, span, origin),
                            base_depth,
                            Self::cell_get(Self::var(cur_task_bid, cur_task_sym, cell_i64.clone(), span, origin)),
                            Self::var(did_id, did_s, Type::Int(IntWidth::I64), span, origin),
                        ],
                    },
                    delim_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let install = Self::cell_set(
                    Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty.clone(), span, origin),
                    Self::var(new_d_id, new_d_s, delim_ty, span, origin),
                );

                Self::let_expr(
                    k_out_id,
                    k_out_s,
                    k_out_fn,
                    Self::let_expr(
                        prev_d_id,
                        prev_d_s,
                        Self::cell_get(Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty, span, origin)),
                        Self::let_expr(
                            saved_e_id,
                            saved_e_s,
                            Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty, span, origin)),
                            Self::let_expr(
                                did_id,
                                did_s,
                                Self::cell_get(Self::var(next_id_bid, next_id_sym, cell_i64, span, origin)),
                                Self::begin_expr(
                                    vec![
                                        bump_next_id,
                                        Self::let_expr(
                                            new_d_id,
                                            new_d_s,
                                            make_delim,
                                            Self::begin_expr(vec![install, run_drive], span, origin),
                                        ),
                                    ],
                                    span,
                                    origin,
                                ),
                            ),
                        ),
                    ),
                )
            }

            TypedExprKind::CallCC { func } => {
                let orig_func_ty = func.ty.clone();
                let func_is_cps = is_cps_fn_type(&orig_func_ty);
                let k_fn = self.reify_cont(cont, r_ty.clone(), span, origin, module);
                let cont_tid = self.cont_record_tid(&r_ty, module);
                let cont_rec_ty = Type::Named { def: cont_tid, args: Vec::new() };
                let rt = self.rt.as_ref().unwrap();
                let delim_tid = rt.delim_tid;
                let cur_delim_bid = rt.cur_delim_bid;
                let cur_delim_sym = rt.cur_delim_sym;
                let cur_ext_bid = rt.cur_ext_bid;
                let cur_ext_sym = rt.cur_ext_sym;
                let check_cap_bid = rt.check_cap_bid;
                let check_cap_sym = rt.check_cap_sym;
                let delim_ty = self.delim_ty();
                let extent_ty = self.extent_ty();
                let cur_delim_ty = Type::Cell(Box::new(delim_ty.clone()));
                let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
                let check_ty = Type::Fn {
                    params: vec![Type::Int(IntWidth::I64)],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Unit),
                    effects: non_capture_all(),
                };

                self.lower_cps(
                    *func,
                    Cont::Meta(Box::new(move |ctx, _m, f_val| {
                        let (k_id, k_s) = ctx.fresh_var("__cc_k");
                        let (d_id, d_s) = ctx.fresh_var("__cc_d");
                        let (c_id, c_s) = ctx.fresh_var("__cc_obj");
                        let k_fn_ty = k_fn.ty.clone();

                        let d_active = Self::field_get(
                            Self::var(d_id, d_s, delim_ty.clone(), span, origin),
                            delim_tid,
                            0,
                            Type::Bool,
                        );
                        let d_depth = Self::field_get(
                            Self::var(d_id, d_s, delim_ty.clone(), span, origin),
                            delim_tid,
                            1,
                            Type::Int(IntWidth::I64),
                        );
                        let check_active = Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(Self::bool_not(d_active)),
                                then_branch: Box::new(Self::raise_str(
                                    "ContinuationError: call/cc outside with-delimiter",
                                    Type::Unit,
                                    span,
                                    origin,
                                )),
                                else_branch: Box::new(Self::lit_unit(span, origin)),
                            },
                            Type::Unit,
                            eff_nc,
                            span,
                            origin,
                        );
                        let check_prot = Self::app(
                            Self::var(check_cap_bid, check_cap_sym, check_ty, span, origin),
                            vec![d_depth],
                            Type::Unit,
                            eff_nc,
                        );
                        let make_cont = Self::mk(
                            TypedExprKind::MakeRecord {
                                type_id: cont_tid,
                                type_args: Vec::new(),
                                fields: vec![
                                    Self::var(d_id, d_s, delim_ty.clone(), span, origin),
                                    Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty, span, origin)),
                                    Self::var(k_id, k_s, k_fn_ty.clone(), span, origin),
                                ],
                            },
                            cont_rec_ty.clone(),
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        let invoke = if func_is_cps {
                            Self::app(
                                f_val,
                                vec![
                                    Self::var(c_id, c_s, cont_rec_ty, span, origin),
                                    Self::var(k_id, k_s, k_fn_ty, span, origin),
                                ],
                                Type::Any,
                                eff_nc,
                            )
                        } else {
                            let call_direct = Self::app(
                                f_val,
                                vec![Self::var(c_id, c_s, cont_rec_ty, span, origin)],
                                r_ty,
                                eff_nc,
                            );
                            Self::app(
                                Self::var(k_id, k_s, k_fn_ty, span, origin),
                                vec![call_direct],
                                Type::Any,
                                eff_nc,
                            )
                        };
                        Self::let_expr(
                            k_id,
                            k_s,
                            k_fn,
                            Self::let_expr(
                                d_id,
                                d_s,
                                Self::cell_get(Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty, span, origin)),
                                Self::begin_expr(
                                    vec![
                                        check_active,
                                        check_prot,
                                        Self::let_expr(c_id, c_s, make_cont, invoke),
                                    ],
                                    span,
                                    origin,
                                ),
                            ),
                        )
                    })),
                    module,
                )
            }

            TypedExprKind::WithExtent { enter, body, exit, protected } => {
                let orig_en_ty = enter.ty.clone();
                let orig_bo_ty = body.ty.clone();
                let orig_ex_ty = exit.ty.clone();
                let body_is_cps = is_cps_fn_type(&orig_bo_ty);
                let k_outer = self.reify_cont(cont, r_ty.clone(), span, origin, module);

                let rt = self.rt.as_ref().unwrap();
                let push_bid = rt.push_ext_bid;
                let push_sym = rt.push_ext_sym;
                let pop_bid = rt.pop_ext_bid;
                let pop_sym = rt.pop_ext_sym;
                let extent_ty = self.extent_ty();
                let hook_ty = hook_fn_type();
                let push_ty = Type::Fn {
                    params: vec![hook_ty.clone(), hook_ty.clone(), Type::Bool],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(extent_ty.clone()),
                    effects: non_capture_all(),
                };

                self.lower_cps_list(
                    vec![(*enter, None), (*body, None), (*exit, None)],
                    Box::new(move |ctx, _m, mut vals| {
                        let ex_val = ctx.adapt_hook(vals.pop().unwrap(), &orig_ex_ty);
                        let bo_val = vals.pop().unwrap();
                        let en_val = ctx.adapt_hook(vals.pop().unwrap(), &orig_en_ty);

                        let (k_id, k_s) = ctx.fresh_var("__ext_k");
                        let (v_id, v_s) = ctx.fresh_var("__ext_v");
                        let k_ty = k_outer.ty.clone();

                        let push_call = Self::app(
                            Self::var(push_bid, push_sym, push_ty, span, origin),
                            vec![en_val, ex_val, Self::lit_bool(protected, span, origin)],
                            extent_ty,
                            eff_nc,
                        );
                        let pop_call = Self::app(
                            Self::var(pop_bid, pop_sym, hook_ty, span, origin),
                            Vec::new(),
                            Type::Unit,
                            eff_nc,
                        );
                        let run_body = if body_is_cps {
                            let ka_ty = cont_param_ty(r_ty.clone());
                            let k_after = Self::mk(
                                TypedExprKind::Fn {
                                    params: vec![TypedParam { id: v_id, name: v_s, ty: ka_ty.clone(), span }],
                                    ret_ty: Type::Any,
                                    effect_row: non_capture_all(),
                                    body: Box::new(Self::begin_expr(
                                        vec![
                                            pop_call,
                                            Self::app(
                                                Self::var(k_id, k_s, k_ty.clone(), span, origin),
                                                vec![Self::var(v_id, v_s, ka_ty.clone(), span, origin)],
                                                Type::Any,
                                                eff_nc,
                                            ),
                                        ],
                                        span,
                                        origin,
                                    )),
                                },
                                cont_fn_type(ka_ty),
                                EffectSet::ALLOC,
                                span,
                                origin,
                            );
                            Self::app(bo_val, vec![k_after], Type::Any, eff_nc)
                        } else {
                            let call_bo = Self::app(bo_val, Vec::new(), r_ty.clone(), eff_nc);
                            Self::let_expr(
                                v_id,
                                v_s,
                                call_bo,
                                Self::begin_expr(
                                    vec![
                                        pop_call,
                                        Self::app(
                                            Self::var(k_id, k_s, k_ty.clone(), span, origin),
                                            vec![Self::var(v_id, v_s, r_ty, span, origin)],
                                            Type::Any,
                                            eff_nc,
                                        ),
                                    ],
                                    span,
                                    origin,
                                ),
                            )
                        };
                        Self::let_expr(
                            k_id,
                            k_s,
                            k_outer,
                            Self::begin_expr(vec![push_call, run_body], span, origin),
                        )
                    }),
                    module,
                )
            }

            TypedExprKind::WithScratch { region, buf_id, buf_name, elem_ty, len, body } => {
                let r_elem = self.rewrite_type(&elem_ty, module);
                let body_cps = expr_needs_cps(&body);
                if !body_cps {
                    let new_body = self.lower_direct_with_expected(*body, &orig_ty, module);
                    return self.lower_cps(
                        *len,
                        Cont::Meta(Box::new(move |ctx, m, len_val| {
                            let ws = Self::mk(
                                TypedExprKind::WithScratch {
                                    region,
                                    buf_id,
                                    buf_name,
                                    elem_ty: r_elem,
                                    len: Box::new(len_val),
                                    body: Box::new(new_body),
                                },
                                r_ty,
                                eff_nc,
                                span,
                                origin,
                            );
                            ctx.apply_cont(cont, ws, m)
                        })),
                        module,
                    );
                }
                // Capturing body inside `with-scratch`: push a protected no-op extent so any
                // `call/cc` crossing the scratch boundary raises `ContinuationError`!
                let k_outer = self.reify_cont(cont, r_ty.clone(), span, origin, module);
                let rt = self.rt.as_ref().unwrap();
                let nop_bid = rt.nop_bid;
                let nop_sym = rt.nop_sym;
                let push_bid = rt.push_ext_bid;
                let push_sym = rt.push_ext_sym;
                let pop_bid = rt.pop_ext_bid;
                let pop_sym = rt.pop_ext_sym;
                let scratch_depth_bid = rt.scratch_depth_bid;
                let scratch_depth_sym = rt.scratch_depth_sym;
                let ctrl_jump_tid = rt.ctrl_jump_tid;
                let extent_ty = self.extent_ty();
                let hook_ty = hook_fn_type();
                let depth_cell_ty = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
                let jump_ty = Type::Named { def: ctrl_jump_tid, args: Vec::new() };
                let thunk_ty = Type::Fn {
                    params: Vec::new(),
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };
                let push_ty = Type::Fn {
                    params: vec![hook_ty.clone(), hook_ty.clone(), Type::Bool],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(extent_ty.clone()),
                    effects: non_capture_all(),
                };
                self.lower_cps(
                    *len,
                    Cont::Meta(Box::new(move |ctx, m, len_val| {
                        let (k_id, k_s) = ctx.fresh_var("__sc_k");
                        let (done_id, done_s) = ctx.fresh_var("__sc_done");
                        let (val_id, val_s) = ctx.fresh_var("__sc_val");
                        let (v_id, v_s) = ctx.fresh_var("__sc_v");
                        let (res_id, res_s) = ctx.fresh_var("__sc_res");
                        let (entry_d_id, entry_d_s) = ctx.fresh_var("__sc_ed");
                        let (esc_id, esc_s) = ctx.fresh_var("__sc_esc");
                        let k_ty = k_outer.ty.clone();
                        let cell_bool = Type::Cell(Box::new(Type::Bool));
                        let cell_any = Type::Cell(Box::new(Type::Any));
                        let inc_depth = Self::mk(
                            TypedExprKind::Fn {
                                params: Vec::new(),
                                ret_ty: Type::Unit,
                                effect_row: non_capture_all(),
                                body: Box::new(Self::cell_set(
                                    Self::var(scratch_depth_bid, scratch_depth_sym, depth_cell_ty.clone(), span, origin),
                                    Self::intrinsic_i64(
                                        Intrinsic::IntAdd,
                                        Self::cell_get(Self::var(scratch_depth_bid, scratch_depth_sym, depth_cell_ty.clone(), span, origin)),
                                        Self::lit_i64(1, span, origin),
                                    ),
                                )),
                            },
                            hook_ty.clone(),
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        let dec_depth = Self::mk(
                            TypedExprKind::Fn {
                                params: Vec::new(),
                                ret_ty: Type::Unit,
                                effect_row: non_capture_all(),
                                body: Box::new(Self::cell_set(
                                    Self::var(scratch_depth_bid, scratch_depth_sym, depth_cell_ty.clone(), span, origin),
                                    Self::intrinsic_i64(
                                        Intrinsic::IntSub,
                                        Self::cell_get(Self::var(scratch_depth_bid, scratch_depth_sym, depth_cell_ty.clone(), span, origin)),
                                        Self::lit_i64(1, span, origin),
                                    ),
                                )),
                            },
                            hook_ty.clone(),
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        let push_prot = Self::app(
                            Self::var(push_bid, push_sym, push_ty, span, origin),
                            vec![
                                inc_depth,
                                dec_depth,
                                Self::lit_bool(true, span, origin),
                            ],
                            extent_ty,
                            eff_nc,
                        );
                        let pop_prot = Self::app(
                            Self::var(pop_bid, pop_sym, hook_ty, span, origin),
                            Vec::new(),
                            Type::Unit,
                            eff_nc,
                        );
                        let bk_ty = cont_param_ty(r_ty.clone());
                        let body_k = Self::mk(
                            TypedExprKind::Fn {
                                params: vec![TypedParam { id: v_id, name: v_s, ty: bk_ty.clone(), span }],
                                ret_ty: Type::Any,
                                effect_row: non_capture_all(),
                                body: Box::new(Self::begin_expr(
                                    vec![
                                        pop_prot,
                                        Self::cell_set(
                                            Self::var(done_id, done_s, cell_bool.clone(), span, origin),
                                            Self::lit_bool(true, span, origin),
                                        ),
                                        Self::cell_set(
                                            Self::var(val_id, val_s, cell_any.clone(), span, origin),
                                            Self::to_any(Self::var(v_id, v_s, bk_ty.clone(), span, origin)),
                                        ),
                                        Self::to_any(Self::lit_unit(span, origin)),
                                    ],
                                    span,
                                    origin,
                                )),
                            },
                            cont_fn_type(bk_ty),
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        let cps_body = ctx.lower_cps_with_expected(*body, &orig_ty, Cont::Obj(body_k), m);
                        let inner = Self::begin_expr(vec![push_prot, cps_body], span, origin);
                        let scoped = Self::mk(
                            TypedExprKind::WithScratch {
                                region,
                                buf_id,
                                buf_name,
                                elem_ty: r_elem,
                                len: Box::new(len_val),
                                body: Box::new(inner),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        );
                        let try_scoped = Self::mk(
                            TypedExprKind::Try {
                                body: Box::new(scoped),
                                err_id: esc_id,
                                err_name: esc_s,
                                err_ty: jump_ty.clone(),
                                handler: Box::new(Self::mk(
                                    TypedExprKind::If {
                                        cond: Box::new(Self::mk(
                                            TypedExprKind::If {
                                                cond: Box::new(Self::intrinsic_cmp(
                                                    Intrinsic::Eq,
                                                    Self::field_get(
                                                        Self::var(esc_id, esc_s, jump_ty.clone(), span, origin),
                                                        ctrl_jump_tid,
                                                        0,
                                                        Type::Int(IntWidth::I64),
                                                    ),
                                                    Self::lit_i64(0, span, origin),
                                                )),
                                                then_branch: Box::new(Self::intrinsic_cmp(
                                                    Intrinsic::Eq,
                                                    Self::field_get(
                                                        Self::var(esc_id, esc_s, jump_ty.clone(), span, origin),
                                                        ctrl_jump_tid,
                                                        1,
                                                        Type::Int(IntWidth::I64),
                                                    ),
                                                    Self::var(entry_d_id, entry_d_s, Type::Int(IntWidth::I64), span, origin),
                                                )),
                                                else_branch: Box::new(Self::lit_bool(false, span, origin)),
                                            },
                                            Type::Bool,
                                            EffectSet::READ,
                                            span,
                                            origin,
                                        )),
                                        then_branch: Box::new(Self::app(
                                            Self::field_get(
                                                Self::var(esc_id, esc_s, jump_ty.clone(), span, origin),
                                                ctrl_jump_tid,
                                                3,
                                                thunk_ty,
                                            ),
                                            Vec::new(),
                                            Type::Any,
                                            eff_nc,
                                        )),
                                        else_branch: Box::new(Self::mk(
                                            TypedExprKind::Raise(Box::new(Self::var(
                                                esc_id,
                                                esc_s,
                                                jump_ty,
                                                span,
                                                origin,
                                            ))),
                                            Type::Any,
                                            EffectSet::RAISE,
                                            span,
                                            origin,
                                        )),
                                    },
                                    Type::Any,
                                    eff_nc,
                                    span,
                                    origin,
                                )),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        );
                        let k_param_ty = match &k_ty {
                            Type::Fn { params, .. } if !params.is_empty() => params[0].clone(),
                            _ => cont_param_ty(r_ty.clone()),
                        };
                        let after = Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(Self::cell_get(Self::var(done_id, done_s, cell_bool, span, origin))),
                                then_branch: Box::new(Self::app(
                                    Self::var(k_id, k_s, k_ty, span, origin),
                                    vec![Self::from_any(
                                        Self::cell_get(Self::var(val_id, val_s, cell_any, span, origin)),
                                        k_param_ty,
                                    )],
                                    Type::Any,
                                    eff_nc,
                                )),
                                else_branch: Box::new(Self::var(res_id, res_s, Type::Any, span, origin)),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        );
                        let _ = (nop_bid, nop_sym);
                        Self::let_expr(
                            k_id,
                            k_s,
                            k_outer,
                            Self::let_expr(
                                entry_d_id,
                                entry_d_s,
                                Self::cell_get(Self::var(scratch_depth_bid, scratch_depth_sym, depth_cell_ty, span, origin)),
                                Self::let_expr(
                                    done_id,
                                    done_s,
                                    Self::cell_new(Self::lit_bool(false, span, origin)),
                                    Self::let_expr(
                                        val_id,
                                        val_s,
                                        Self::cell_new(Self::to_any(Self::lit_unit(span, origin))),
                                        Self::let_expr(res_id, res_s, try_scoped, after),
                                    ),
                                ),
                            ),
                        )
                    })),
                    module,
                )
            }

            TypedExprKind::App { callee, args } => {
                let orig_callee_ty = callee.ty.clone();
                if let Type::Continuation(arg_ty) = &orig_callee_ty {
                    // Invoking a delimited continuation ABORTS `cont`, checks active delimiter,
                    // performs O(depth) LCA dynamic extent transition, restores `__cps_cur_delim`,
                    // and delivers via direct tail call (same delimiter) or non-catchable
                    // `__CpsCtrlJump` (escaping `with-scratch` and/or inner `with-delimiter`s).
                    let r_arg_ty = self.rewrite_type(arg_ty, module);
                    let cont_tid = self.cont_record_tid(&r_arg_ty, module);
                    let rt = self.rt.as_ref().unwrap();
                    let delim_tid = rt.delim_tid;
                    let extent_tid = rt.extent_tid;
                    let ctrl_jump_tid = rt.ctrl_jump_tid;
                    let cur_delim_bid = rt.cur_delim_bid;
                    let cur_delim_sym = rt.cur_delim_sym;
                    let cur_ext_bid = rt.cur_ext_bid;
                    let cur_ext_sym = rt.cur_ext_sym;
                    let cur_task_bid = rt.cur_task_bid;
                    let cur_task_sym = rt.cur_task_sym;
                    let scratch_depth_bid = rt.scratch_depth_bid;
                    let scratch_depth_sym = rt.scratch_depth_sym;
                    let rewind_bid = rt.rewind_bid;
                    let rewind_sym = rt.rewind_sym;
                    let transition_bid = rt.transition_bid;
                    let transition_sym = rt.transition_sym;
                    let run_handlers_bid = rt.run_handlers_bid;
                    let run_handlers_sym = rt.run_handlers_sym;
                    let delim_ty = self.delim_ty();
                    let extent_ty = self.extent_ty();
                    let cur_delim_ty = Type::Cell(Box::new(delim_ty.clone()));
                    let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
                    let cur_task_ty = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
                    let jump_ty = Type::Named { def: ctrl_jump_tid, args: Vec::new() };
                    let rewind_ty = Type::Fn {
                        params: vec![Type::Int(IntWidth::I64), extent_ty.clone()],
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Unit),
                        effects: non_capture_all(),
                    };
                    let trans_ty = Type::Fn {
                        params: vec![extent_ty.clone()],
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Int(IntWidth::I64)),
                        effects: non_capture_all(),
                    };
                    let thunk_ty = Type::Fn {
                        params: Vec::new(),
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Any),
                        effects: non_capture_all(),
                    };
                    let run_ty = Type::Fn {
                        params: vec![extent_ty.clone(), Type::Int(IntWidth::I64), thunk_ty.clone()],
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Any),
                        effects: non_capture_all(),
                    };
                    let exp_arg = (**arg_ty).clone();
                    let mut items = vec![(*callee, None)];
                    for a in args {
                        items.push((a, Some(exp_arg.clone())));
                    }
                    return self.lower_cps_list(
                        items,
                        Box::new(move |ctx, _m, mut vals| {
                            let arg_val = vals.pop().unwrap();
                            let k_obj = vals.pop().unwrap();
                            let (orig_d_id, orig_d_s) = ctx.fresh_var("__orig_d");
                            let (sd_before_id, sd_before_s) = ctx.fresh_var("__sd_before");
                            let (t_res_id, t_res_s) = ctx.fresh_var("__t_res");
                            let (lca_id_id, lca_id_s) = ctx.fresh_var("__lca_id");
                            let (uw_try_id, uw_try_s) = ctx.fresh_var("__uw_try");
                            let (lca_d_id, lca_d_s) = ctx.fresh_var("__lca_d");
                            let (sd_after_id, sd_after_s) = ctx.fresh_var("__sd_after");
                            let (same_d_id, same_d_s) = ctx.fresh_var("__same_d");
                            let (direct_ok_id, direct_ok_s) = ctx.fresh_var("__direct_ok");
                            let (stop_d_id, stop_d_s) = ctx.fresh_var("__stop_d");
                            let (rk_id, rk_s) = ctx.fresh_var("__rk_th");
                            let d_field = Self::field_get(k_obj.clone(), cont_tid, 0, delim_ty.clone());
                            let active = Self::field_get(d_field.clone(), delim_tid, 0, Type::Bool);
                            let d_base_depth = Self::field_get(d_field.clone(), delim_tid, 1, Type::Int(IntWidth::I64));
                            let d_task = Self::field_get(d_field.clone(), delim_tid, 2, Type::Int(IntWidth::I64));
                            let d_target_id = Self::field_get(d_field.clone(), delim_tid, 3, Type::Int(IntWidth::I64));
                            let cur_task = Self::cell_get(Self::var(cur_task_bid, cur_task_sym, cur_task_ty.clone(), span, origin));
                            let check_active = Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::bool_not(active)),
                                    then_branch: Box::new(Self::raise_str(
                                        "ContinuationError: expired delimiter",
                                        Type::Unit,
                                        span,
                                        origin,
                                    )),
                                    else_branch: Box::new(Self::mk(
                                        TypedExprKind::If {
                                            cond: Box::new(Self::intrinsic_cmp(Intrinsic::Ne, d_task, cur_task)),
                                            then_branch: Box::new(Self::raise_str(
                                                "ContinuationError: cross-task continuation transfer",
                                                Type::Unit,
                                                span,
                                                origin,
                                            )),
                                            else_branch: Box::new(Self::lit_unit(span, origin)),
                                        },
                                        Type::Unit,
                                        eff_nc,
                                        span,
                                        origin,
                                    )),
                                },
                                Type::Unit,
                                eff_nc,
                                span,
                                origin,
                            );
                            let tgt_ext = Self::field_get(k_obj.clone(), cont_tid, 1, extent_ty);
                            let do_trans = Self::app(
                                Self::var(transition_bid, transition_sym, trans_ty.clone(), span, origin),
                                vec![tgt_ext.clone()],
                                Type::Int(IntWidth::I64),
                                eff_nc,
                            );
                            let restore_cur_delim = Self::cell_set(
                                Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty.clone(), span, origin),
                                d_field.clone(),
                            );
                            let orig_d_id_f = Self::field_get(
                                Self::var(orig_d_id, orig_d_s, delim_ty, span, origin),
                                delim_tid,
                                3,
                                Type::Int(IntWidth::I64),
                            );
                            let same_delim_init = Self::intrinsic_cmp(Intrinsic::Eq, orig_d_id_f, d_target_id);
                            let uw_try_init = Self::intrinsic_cmp(
                                Intrinsic::Lt,
                                Self::var(t_res_id, t_res_s, Type::Int(IntWidth::I64), span, origin),
                                Self::lit_i64(0, span, origin),
                            );
                            let lca_d_init = Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::var(uw_try_id, uw_try_s, Type::Bool, span, origin)),
                                    then_branch: Box::new(Self::mk(
                                        TypedExprKind::Intrinsic {
                                            op: Intrinsic::IntSub,
                                            type_args: Vec::new(),
                                            args: vec![
                                                Self::lit_i64(-1, span, origin),
                                                Self::var(t_res_id, t_res_s, Type::Int(IntWidth::I64), span, origin),
                                            ],
                                        },
                                        Type::Int(IntWidth::I64),
                                        EffectSet::PURE,
                                        span,
                                        origin,
                                    )),
                                    else_branch: Box::new(Self::var(t_res_id, t_res_s, Type::Int(IntWidth::I64), span, origin)),
                                },
                                Type::Int(IntWidth::I64),
                                EffectSet::PURE,
                                span,
                                origin,
                            );
                            let direct_ok_init = Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::var(same_d_id, same_d_s, Type::Bool, span, origin)),
                                    then_branch: Box::new(Self::bool_not(Self::var(uw_try_id, uw_try_s, Type::Bool, span, origin))),
                                    else_branch: Box::new(Self::lit_bool(false, span, origin)),
                                },
                                Type::Bool,
                                EffectSet::PURE,
                                span,
                                origin,
                            );
                            let max_lca_base = Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::intrinsic_cmp(
                                        Intrinsic::Gt,
                                        Self::var(lca_d_id, lca_d_s, Type::Int(IntWidth::I64), span, origin),
                                        d_base_depth.clone(),
                                    )),
                                    then_branch: Box::new(Self::var(lca_d_id, lca_d_s, Type::Int(IntWidth::I64), span, origin)),
                                    else_branch: Box::new(d_base_depth.clone()),
                                },
                                Type::Int(IntWidth::I64),
                                EffectSet::READ,
                                span,
                                origin,
                            );
                            let stop_depth_init = Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::var(direct_ok_id, direct_ok_s, Type::Bool, span, origin)),
                                    then_branch: Box::new(max_lca_base),
                                    else_branch: Box::new(d_base_depth),
                                },
                                Type::Int(IntWidth::I64),
                                EffectSet::READ,
                                span,
                                origin,
                            );
                            let k_fn = Self::field_get(k_obj, cont_tid, 2, cont_fn_type(r_arg_ty));
                            let call_k_thunk = Self::mk(
                                TypedExprKind::Fn {
                                    params: Vec::new(),
                                    ret_ty: Type::Any,
                                    effect_row: non_capture_all(),
                                    body: Box::new(Self::app(k_fn, vec![arg_val], Type::Any, eff_nc)),
                                },
                                thunk_ty.clone(),
                                EffectSet::ALLOC,
                                span,
                                origin,
                            );
                            let lca_id_init = Self::field_get(
                                Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), span, origin)),
                                extent_tid,
                                0,
                                Type::Int(IntWidth::I64),
                            );
                            let (eff_lca_id, eff_lca_s) = ctx.fresh_var("__eff_lca");
                            let cur_e_id_now = Self::field_get(
                                Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), span, origin)),
                                extent_tid,
                                0,
                                Type::Int(IntWidth::I64),
                            );
                            let cur_e_id_after = Self::field_get(
                                Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty, span, origin)),
                                extent_tid,
                                0,
                                Type::Int(IntWidth::I64),
                            );
                            let sync_lca_expr = Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::intrinsic_cmp(
                                        Intrinsic::Ne,
                                        cur_e_id_now,
                                        Self::var(lca_id_id, lca_id_s, Type::Int(IntWidth::I64), span, origin),
                                    )),
                                    then_branch: Box::new(Self::begin_expr(
                                        vec![
                                            Self::app(
                                                Self::var(transition_bid, transition_sym, trans_ty, span, origin),
                                                vec![tgt_ext.clone()],
                                                Type::Int(IntWidth::I64),
                                                eff_nc,
                                            ),
                                            cur_e_id_after,
                                        ],
                                        span,
                                        origin,
                                    )),
                                    else_branch: Box::new(Self::var(
                                        lca_id_id,
                                        lca_id_s,
                                        Type::Int(IntWidth::I64),
                                        span,
                                        origin,
                                    )),
                                },
                                Type::Int(IntWidth::I64),
                                eff_nc,
                                span,
                                origin,
                            );
                            let run_k_thunk = Self::mk(
                                TypedExprKind::Fn {
                                    params: Vec::new(),
                                    ret_ty: Type::Any,
                                    effect_row: non_capture_all(),
                                    body: Box::new(Self::let_expr(
                                        eff_lca_id,
                                        eff_lca_s,
                                        sync_lca_expr,
                                        Self::begin_expr(
                                            vec![
                                                Self::app(
                                                    Self::var(rewind_bid, rewind_sym, rewind_ty, span, origin),
                                                    vec![
                                                        Self::var(eff_lca_id, eff_lca_s, Type::Int(IntWidth::I64), span, origin),
                                                        tgt_ext.clone(),
                                                    ],
                                                    Type::Unit,
                                                    eff_nc,
                                                ),
                                                Self::app(
                                                    Self::var(run_handlers_bid, run_handlers_sym, run_ty, span, origin),
                                                    vec![
                                                        tgt_ext,
                                                        Self::var(stop_d_id, stop_d_s, Type::Int(IntWidth::I64), span, origin),
                                                        call_k_thunk,
                                                    ],
                                                    Type::Any,
                                                    eff_nc,
                                                ),
                                            ],
                                            span,
                                            origin,
                                        ),
                                    )),
                                },
                                thunk_ty.clone(),
                                EffectSet::ALLOC,
                                span,
                                origin,
                            );
                            let deliver = |rk_var: TypedExpr, d_f: TypedExpr| {
                                Self::mk(
                                    TypedExprKind::If {
                                        cond: Box::new(Self::var(direct_ok_id, direct_ok_s, Type::Bool, span, origin)),
                                        then_branch: Box::new(Self::app(
                                            rk_var.clone(),
                                            Vec::new(),
                                            Type::Any,
                                            eff_nc,
                                        )),
                                        else_branch: Box::new(Self::mk(
                                            TypedExprKind::Raise(Box::new(Self::mk(
                                                TypedExprKind::MakeRecord {
                                                    type_id: ctrl_jump_tid,
                                                    type_args: Vec::new(),
                                                    fields: vec![
                                                        Self::lit_i64(1, span, origin),
                                                        Self::lit_i64(0, span, origin),
                                                        d_f,
                                                        rk_var,
                                                    ],
                                                },
                                                jump_ty.clone(),
                                                EffectSet::ALLOC,
                                                span,
                                                origin,
                                            ))),
                                            Type::Any,
                                            EffectSet::ALLOC.union(EffectSet::RAISE),
                                            span,
                                            origin,
                                        )),
                                    },
                                    Type::Any,
                                    eff_nc,
                                    span,
                                    origin,
                                )
                            };
                            let deliver_after_scratch = Self::mk(
                                TypedExprKind::Fn {
                                    params: Vec::new(),
                                    ret_ty: Type::Any,
                                    effect_row: non_capture_all(),
                                    body: Box::new(deliver(
                                        Self::var(rk_id, rk_s, thunk_ty.clone(), span, origin),
                                        d_field.clone(),
                                    )),
                                },
                                thunk_ty.clone(),
                                EffectSet::ALLOC,
                                span,
                                origin,
                            );
                            let unwind_or_run = Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(Self::intrinsic_cmp(
                                        Intrinsic::Lt,
                                        Self::var(sd_after_id, sd_after_s, Type::Int(IntWidth::I64), span, origin),
                                        Self::var(sd_before_id, sd_before_s, Type::Int(IntWidth::I64), span, origin),
                                    )),
                                    then_branch: Box::new(Self::mk(
                                        TypedExprKind::Raise(Box::new(Self::mk(
                                            TypedExprKind::MakeRecord {
                                                type_id: ctrl_jump_tid,
                                                type_args: Vec::new(),
                                                fields: vec![
                                                    Self::lit_i64(0, span, origin),
                                                    Self::var(sd_after_id, sd_after_s, Type::Int(IntWidth::I64), span, origin),
                                                    d_field.clone(),
                                                    deliver_after_scratch,
                                                ],
                                            },
                                            jump_ty.clone(),
                                            EffectSet::ALLOC,
                                            span,
                                            origin,
                                        ))),
                                        Type::Any,
                                        EffectSet::ALLOC.union(EffectSet::RAISE),
                                        span,
                                        origin,
                                    )),
                                    else_branch: Box::new(deliver(
                                        Self::var(rk_id, rk_s, thunk_ty, span, origin),
                                        d_field,
                                    )),
                                },
                                Type::Any,
                                eff_nc,
                                span,
                                origin,
                            );
                            Self::begin_expr(
                                vec![
                                    check_active,
                                    Self::let_expr(
                                        orig_d_id,
                                        orig_d_s,
                                        Self::cell_get(Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty, span, origin)),
                                        Self::let_expr(
                                            sd_before_id,
                                            sd_before_s,
                                            Self::cell_get(Self::var(scratch_depth_bid, scratch_depth_sym, cur_task_ty.clone(), span, origin)),
                                            Self::let_expr(
                                                t_res_id,
                                                t_res_s,
                                                do_trans,
                                                Self::begin_expr(
                                                    vec![
                                                        restore_cur_delim,
                                                        Self::let_expr(
                                                            lca_id_id,
                                                            lca_id_s,
                                                            lca_id_init,
                                                            Self::let_expr(
                                                                uw_try_id,
                                                                uw_try_s,
                                                                uw_try_init,
                                                                Self::let_expr(
                                                                    lca_d_id,
                                                                    lca_d_s,
                                                                    lca_d_init,
                                                                    Self::let_expr(
                                                                        sd_after_id,
                                                                        sd_after_s,
                                                                        Self::cell_get(Self::var(scratch_depth_bid, scratch_depth_sym, cur_task_ty, span, origin)),
                                                                        Self::let_expr(
                                                                            same_d_id,
                                                                            same_d_s,
                                                                            same_delim_init,
                                                                            Self::let_expr(
                                                                                direct_ok_id,
                                                                                direct_ok_s,
                                                                                direct_ok_init,
                                                                                Self::let_expr(
                                                                                    stop_d_id,
                                                                                    stop_d_s,
                                                                                    stop_depth_init,
                                                                                    Self::let_expr(rk_id, rk_s, run_k_thunk, unwind_or_run),
                                                                                ),
                                                                            ),
                                                                        ),
                                                                    ),
                                                                ),
                                                            ),
                                                        ),
                                                    ],
                                                    span,
                                                    origin,
                                                ),
                                            ),
                                        ),
                                    ),
                                ],
                                span,
                                origin,
                            )
                        }),
                        module,
                    );
                }

                let mut callee = *callee;
                if let TypedExprKind::Var { id, .. } = &callee.kind {
                    if let Some(def_ty) = self.orig_def_types.get(id).cloned() {
                        if let (
                            Type::Fn { params: dp, arity: da, rest: dr, ret: dret, .. },
                            Type::Fn { params: cp, arity: ca, rest: cr, .. },
                        ) = (&def_ty, &orig_callee_ty)
                        {
                            let same_arity = Self::abi_param_types(dp, da, dr.as_deref()).len()
                                == Self::abi_param_types(cp, ca, cr.as_deref()).len();
                            if same_arity && !Self::types_need_cps_coercion(dret, &orig_ty) {
                                callee.ty = def_ty;
                            }
                        }
                    }
                }
                let eff_callee_ty = callee.ty.clone();
                let callee_is_cps = is_cps_fn_type(&eff_callee_ty);
                let orig_param_tys: Vec<Type> = match &eff_callee_ty {
                    Type::Fn { params, arity, rest, .. } => Self::abi_param_types(params, arity, rest.as_deref()),
                    _ => Vec::new(),
                };
                let mut items = Vec::with_capacity(args.len() + 1);
                items.push((callee, None));
                for (i, a) in args.into_iter().enumerate() {
                    items.push((a, orig_param_tys.get(i).cloned()));
                }
                if callee_is_cps {
                    let k_val = self.reify_cont(cont, r_ty, span, origin, module);
                    self.lower_cps_list(
                        items,
                        Box::new(move |_ctx, _m, mut vals| {
                            let c_val = vals.remove(0);
                            vals.push(k_val);
                            Self::app(c_val, vals, Type::Any, eff_nc)
                        }),
                        module,
                    )
                } else {
                    self.lower_cps_list(
                        items,
                        Box::new(move |ctx, m, mut vals| {
                            let c_val = vals.remove(0);
                            let call = Self::app(c_val, vals, r_ty, eff_nc);
                            ctx.apply_cont(cont, call, m)
                        }),
                        module,
                    )
                }
            }

            TypedExprKind::Let { id, name, generic_params, init, body } => {
                let orig_init_ty = init.ty.clone();
                self.lower_cps(
                    *init,
                    Cont::Meta(Box::new(move |ctx, m, init_val| {
                        let prev = ctx.orig_def_types.insert(id, orig_init_ty);
                        let rest = ctx.lower_cps_with_expected(*body, &orig_ty, cont, m);
                        match prev {
                            Some(t) => { ctx.orig_def_types.insert(id, t); }
                            None => { ctx.orig_def_types.remove(&id); }
                        }
                        Self::mk(
                            TypedExprKind::Let {
                                id,
                                name,
                                generic_params,
                                init: Box::new(init_val),
                                body: Box::new(rest),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        )
                    })),
                    module,
                )
            }

            TypedExprKind::LetRec { bindings, mut body } => {
                let mut prevs = Vec::with_capacity(bindings.len());
                for (id, _, ty, _) in &bindings {
                    prevs.push((*id, self.orig_def_types.insert(*id, ty.clone())));
                }
                let has_cps_val_init = bindings
                    .iter()
                    .any(|(_, _, _, init)| !matches!(init.kind, TypedExprKind::Fn { .. }) && expr_needs_cps(init));
                let result = if !has_cps_val_init {
                    let new_bindings = bindings
                        .into_iter()
                        .map(|(id, name, ty, init)| {
                            let r_ty = self.rewrite_type(&ty, module);
                            let new_init = self.lower_direct_with_expected(init, &ty, module);
                            (id, name, r_ty, new_init)
                        })
                        .collect();
                    let new_body = self.lower_cps_with_expected(*body, &orig_ty, cont, module);
                    Self::mk(
                        TypedExprKind::LetRec { bindings: new_bindings, body: Box::new(new_body) },
                        Type::Any,
                        eff_nc,
                        span,
                        origin,
                    )
                } else {
                    // Waddell-Sarkar-Dybvig CPS `letrec`:
                    // Box any non-`Fn` binding referenced by any `Fn` sibling or by an earlier/same
                    // non-`Fn` initializer in a `(Cell Any, Cell Bool)` pair allocated BEFORE the
                    // `fn_bindings` `LetRec`. That keeps every binding in lexical scope (never
                    // emitting out-of-scope `LoadGlobal`) AND catches premature reads cleanly.
                    let mut fn_bindings = Vec::new();
                    let mut val_bindings = Vec::new();
                    for b in bindings {
                        if matches!(b.3.kind, TypedExprKind::Fn { .. }) {
                            fn_bindings.push(b);
                        } else {
                            val_bindings.push(b);
                        }
                    }
                    let mut boxed_vals: HashSet<BindingId> = HashSet::new();
                    let val_ids: Vec<BindingId> = val_bindings.iter().map(|(id, _, _, _)| *id).collect();
                    let val_id_set: HashSet<BindingId> = val_ids.iter().copied().collect();
                    for (_, _, _, finit) in &fn_bindings {
                        for &vid in &val_ids {
                            let one: HashSet<BindingId> = std::iter::once(vid).collect();
                            if expr_refs_any_binding(finit, &one) {
                                boxed_vals.insert(vid);
                            }
                        }
                    }
                    if !val_id_set.is_empty() {
                        for (i, (_, _, _, vinit)) in val_bindings.iter().enumerate() {
                            for &vid in &val_ids[i..] {
                                let one: HashSet<BindingId> = std::iter::once(vid).collect();
                                if expr_refs_any_binding(vinit, &one) {
                                    boxed_vals.insert(vid);
                                }
                            }
                        }
                    }
                    let mut cell_map: HashMap<BindingId, (BindingId, SymbolId, BindingId, SymbolId, Type)> =
                        HashMap::new();
                    let mut cell_inits: Vec<(BindingId, SymbolId, BindingId, SymbolId)> = Vec::new();
                    for (id, _, ty, _) in &val_bindings {
                        if boxed_vals.contains(id) {
                            let (cid, cs) = self.fresh_var("__lr_cell");
                            let (fid, fs) = self.fresh_var("__lr_init");
                            cell_map.insert(*id, (cid, cs, fid, fs, ty.clone()));
                            cell_inits.push((cid, cs, fid, fs));
                        }
                    }
                    if !cell_map.is_empty() {
                        for (_, _, _, finit) in &mut fn_bindings {
                            rewrite_letrec_cell_refs(finit, &cell_map, &mut || self.fresh_bid());
                        }
                        for (_, _, _, vinit) in &mut val_bindings {
                            rewrite_letrec_cell_refs(vinit, &cell_map, &mut || self.fresh_bid());
                        }
                        rewrite_letrec_cell_refs(&mut body, &cell_map, &mut || self.fresh_bid());
                    }
                    let new_fn_bindings: Vec<_> = fn_bindings
                        .into_iter()
                        .map(|(id, name, ty, init)| {
                            let r_ty = self.rewrite_type(&ty, module);
                            let new_init = self.lower_direct_with_expected(init, &ty, module);
                            (id, name, r_ty, new_init)
                        })
                        .collect();
                    let cell_writers: HashMap<BindingId, (BindingId, SymbolId, BindingId, SymbolId, Type)> = cell_map;
                    let inner_chain = self.lower_cps_letrec_val_chain(
                        val_bindings,
                        cell_writers,
                        Box::new(move |ctx, m| ctx.lower_cps_with_expected(*body, &orig_ty, cont, m)),
                        module,
                    );
                    let mut out = if new_fn_bindings.is_empty() {
                        inner_chain
                    } else {
                        Self::mk(
                            TypedExprKind::LetRec {
                                bindings: new_fn_bindings,
                                body: Box::new(inner_chain),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        )
                    };
                    for (cid, cs, fid, fs) in cell_inits.into_iter().rev() {
                        let flag_init = Self::mk(
                            TypedExprKind::Intrinsic {
                                op: Intrinsic::CellNew,
                                type_args: vec![Type::Bool],
                                args: vec![Self::lit_bool(false, span, origin)],
                            },
                            Type::Cell(Box::new(Type::Bool)),
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        out = Self::let_expr(fid, fs, flag_init, out);
                        let empty_any = Self::mk(
                            TypedExprKind::Intrinsic {
                                op: Intrinsic::Box,
                                type_args: vec![],
                                args: vec![Self::lit_unit(span, origin)],
                            },
                            Type::Any,
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        let cell_init = Self::mk(
                            TypedExprKind::Intrinsic {
                                op: Intrinsic::CellNew,
                                type_args: vec![Type::Any],
                                args: vec![empty_any],
                            },
                            Type::Cell(Box::new(Type::Any)),
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        out = Self::let_expr(cid, cs, cell_init, out);
                    }
                    out
                };
                for (id, prev) in prevs.into_iter().rev() {
                    match prev {
                        Some(t) => { self.orig_def_types.insert(id, t); }
                        None => { self.orig_def_types.remove(&id); }
                    }
                }
                result
            }

            TypedExprKind::Begin(mut exprs) => {
                if exprs.is_empty() {
                    return self.apply_cont(cont, Self::lit_unit(span, origin), module);
                }
                let last = exprs.pop().unwrap();
                exprs.reverse();
                self.lower_cps_begin(exprs, last, orig_ty, cont, module)
            }

            TypedExprKind::If { cond, then_branch, else_branch } => {
                // Reify `cont` ONCE so it is never duplicated across branches!
                let k_val = self.reify_cont(cont, r_ty, span, origin, module);
                let (k_id, k_s) = self.fresh_var("__if_k");
                let k_ty = k_val.ty.clone();
                let k_ref1 = Self::var(k_id, k_s, k_ty.clone(), span, origin);
                let k_ref2 = Self::var(k_id, k_s, k_ty, span, origin);
                let inner = self.lower_cps(
                    *cond,
                    Cont::Meta(Box::new(move |ctx, m, c_val| {
                        let t_expr = ctx.lower_cps_with_expected(*then_branch, &orig_ty, Cont::Obj(k_ref1), m);
                        let e_expr = ctx.lower_cps_with_expected(*else_branch, &orig_ty, Cont::Obj(k_ref2), m);
                        Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(c_val),
                                then_branch: Box::new(t_expr),
                                else_branch: Box::new(e_expr),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        )
                    })),
                    module,
                );
                Self::let_expr(k_id, k_s, k_val, inner)
            }

            TypedExprKind::Match { scrutinee, arms } => {
                let k_val = self.reify_cont(cont, r_ty, span, origin, module);
                let (k_id, k_s) = self.fresh_var("__m_k");
                let k_ty = k_val.ty.clone();
                let has_cps_guard = arms
                    .iter()
                    .any(|arm| arm.guard.as_ref().is_some_and(expr_needs_cps));
                let inner = self.lower_cps(
                    *scrutinee,
                    Cont::Meta(Box::new(move |ctx, m, s_val| {
                        if !has_cps_guard {
                            let new_arms = arms
                                .into_iter()
                                .map(|arm| {
                                    let k_ref = Self::var(k_id, k_s, k_ty.clone(), span, origin);
                                    TypedMatchArm {
                                        pattern: arm.pattern,
                                        guard: arm.guard.map(|g| ctx.lower_direct(g, m)),
                                        body: ctx.lower_cps_with_expected(arm.body, &orig_ty, Cont::Obj(k_ref), m),
                                    }
                                })
                                .collect();
                            return Self::mk(
                                TypedExprKind::Match { scrutinee: Box::new(s_val), arms: new_arms },
                                Type::Any,
                                eff_nc,
                                span,
                                origin,
                            );
                        }
                        let (s_id, s_sym) = ctx.fresh_var("__m_scrut");
                        let s_ty = s_val.ty.clone();
                        let (snap_lets, snap_map) = ctx.snapshot_cps_match_mutable_fields(
                            s_id, s_sym, &s_ty, &arms, eff_nc, span, origin, m,
                        );
                        let chain = ctx.lower_cps_match_arms(
                            s_id, s_sym, &s_ty, arms, &snap_map, &orig_ty, k_id, k_s, &k_ty, eff_nc, span, origin, m,
                        );
                        let wrapped = snap_lets.into_iter().rev().fold(chain, |acc, step| match step {
                            MatchSnapInit::Let(id, sym, init) => Self::let_expr(id, sym, init, acc),
                            MatchSnapInit::Stmt(stmt) => Self::begin_expr(vec![stmt, acc], span, origin),
                        });
                        Self::let_expr(s_id, s_sym, s_val, wrapped)
                    })),
                    module,
                );
                Self::let_expr(k_id, k_s, k_val, inner)
            }

            TypedExprKind::Try { body, err_id, err_name, err_ty, handler } => {
                if !expr_needs_cps(&body) && !expr_needs_cps(&handler) {
                    // Delegate to `lower_direct_with_expected` so dynamic extents pushed by direct
                    // callees inside `body` are unwound via `__cps_transition(saved_ext)` on catch.
                    let rebuilt = Self::mk(
                        TypedExprKind::Try { body, err_id, err_name, err_ty, handler },
                        orig_ty.clone(),
                        orig_eff,
                        span,
                        origin,
                    );
                    let lowered = self.lower_direct_with_expected(rebuilt, &orig_ty, module);
                    return self.apply_cont(cont, lowered, module);
                }
                let k_val = self.reify_cont(cont, r_ty.clone(), span, origin, module);
                let r_err_ty = self.rewrite_type(&err_ty, module);
                let rt = self.rt.as_ref().unwrap();
                let delim_tid = rt.delim_tid;
                let ctrl_jump_tid = rt.ctrl_jump_tid;
                let cur_delim_bid = rt.cur_delim_bid;
                let cur_delim_sym = rt.cur_delim_sym;
                let cur_task_bid = rt.cur_task_bid;
                let cur_task_sym = rt.cur_task_sym;
                let cur_ext_bid = rt.cur_ext_bid;
                let cur_ext_sym = rt.cur_ext_sym;
                let push_try_bid = rt.push_try_ext_bid;
                let push_try_sym = rt.push_try_ext_sym;
                let pop_bid = rt.pop_ext_bid;
                let pop_sym = rt.pop_ext_sym;
                let transition_bid = rt.transition_bid;
                let transition_sym = rt.transition_sym;
                let is_cj_bid = rt.is_ctrl_jump_bid;
                let is_cj_sym = rt.is_ctrl_jump_sym;
                let delim_ty = self.delim_ty();
                let jump_ty = Type::Named { def: ctrl_jump_tid, args: Vec::new() };
                let extent_ty = self.extent_ty();
                let cur_delim_ty = Type::Cell(Box::new(delim_ty.clone()));
                let cur_task_ty = Type::Cell(Box::new(Type::Int(IntWidth::I64)));
                let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
                let trans_ty = Type::Fn {
                    params: vec![extent_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: non_capture_all(),
                };
                let push_try_ty = Type::Fn {
                    params: vec![Type::Any],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(extent_ty.clone()),
                    effects: non_capture_all(),
                };
                let hook_ty = hook_fn_type();
                let thunk_ty = Type::Fn {
                    params: Vec::new(),
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };
                let wrap_ty = Type::Fn {
                    params: vec![thunk_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };

                let (k_id, k_s) = self.fresh_var("__try_k");
                let (ext_id, ext_s) = self.fresh_var("__try_ext");
                let (pushed_id, pushed_s) = self.fresh_var("__try_pushed");
                let (act_done_id, act_done_s) = self.fresh_var("__act_done");
                let (act_val_id, act_val_s) = self.fresh_var("__act_val");
                let (my_done_id, my_done_s) = self.fresh_var("__my_done");
                let (my_val_id, my_val_s) = self.fresh_var("__my_val");
                let (prev_done_id, prev_done_s) = self.fresh_var("__prev_done");
                let (prev_val_id, prev_val_s) = self.fresh_var("__prev_val");
                let (v_id, v_s) = self.fresh_var("__tv");
                let (res_id, res_s) = self.fresh_var("__tres");
                let (th_id, th_s) = self.fresh_var("__tth");
                let (wrap_id, wrap_s) = self.fresh_var("__twrap");
                let k_ty = k_val.ty.clone();
                let cell_bool = Type::Cell(Box::new(Type::Bool));
                let cell_any = Type::Cell(Box::new(Type::Any));
                let cell_cell_bool = Type::Cell(Box::new(cell_bool.clone()));
                let cell_cell_any = Type::Cell(Box::new(cell_any.clone()));

                let pop_try = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::var(pushed_id, pushed_s, Type::Bool, span, origin)),
                        then_branch: Box::new(Self::app(
                            Self::var(pop_bid, pop_sym, hook_ty, span, origin),
                            Vec::new(),
                            Type::Unit,
                            eff_nc,
                        )),
                        else_branch: Box::new(Self::lit_unit(span, origin)),
                    },
                    Type::Unit,
                    eff_nc,
                    span,
                    origin,
                );
                let try_k_ty = cont_param_ty(r_ty);
                let k_param_ty = match &k_ty {
                    Type::Fn { params, .. } if !params.is_empty() => params[0].clone(),
                    _ => try_k_ty.clone(),
                };
                // `body_k` always stores the normal result into the active `try_wrap_fn`
                // frame's `(my_done, my_val)` cells and returns so the native `Try` handler
                // exits cleanly BEFORE `k_id` runs (both on first entry and on multi-shot re-entry!).
                let body_k = Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: v_id, name: v_s, ty: try_k_ty.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::begin_expr(
                            vec![
                                pop_try,
                                Self::cell_set(
                                    Self::cell_get(Self::var(act_done_id, act_done_s, cell_cell_bool.clone(), span, origin)),
                                    Self::lit_bool(true, span, origin),
                                ),
                                Self::cell_set(
                                    Self::cell_get(Self::var(act_val_id, act_val_s, cell_cell_any.clone(), span, origin)),
                                    Self::to_any(Self::var(v_id, v_s, try_k_ty.clone(), span, origin)),
                                ),
                                Self::to_any(Self::lit_unit(span, origin)),
                            ],
                            span,
                            origin,
                        )),
                    },
                    cont_fn_type(try_k_ty),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let cps_body = self.lower_cps_with_expected(*body, &orig_ty, Cont::Obj(body_k), module);
                let cps_handler = self.lower_cps_with_expected(
                    *handler,
                    &orig_ty,
                    Cont::Obj(Self::var(k_id, k_s, k_ty.clone(), span, origin)),
                    module,
                );
                let unwind_on_err = Self::app(
                    Self::var(transition_bid, transition_sym, trans_ty, span, origin),
                    vec![Self::var(ext_id, ext_s, extent_ty.clone(), span, origin)],
                    Type::Int(IntWidth::I64),
                    eff_nc,
                );
                let mk_restore_act = || {
                    Self::begin_expr(
                        vec![
                            Self::cell_set(
                                Self::var(act_done_id, act_done_s, cell_cell_bool.clone(), span, origin),
                                Self::var(prev_done_id, prev_done_s, cell_bool.clone(), span, origin),
                            ),
                            Self::cell_set(
                                Self::var(act_val_id, act_val_s, cell_cell_any.clone(), span, origin),
                                Self::var(prev_val_id, prev_val_s, cell_any.clone(), span, origin),
                            ),
                        ],
                        span,
                        origin,
                    )
                };
                let user_catch_body = Self::begin_expr(
                    vec![mk_restore_act(), unwind_on_err, cps_handler],
                    span,
                    origin,
                );
                let (sched_d_id, sched_d_s) = self.fresh_var("__sched_d");
                let wrapped_handler = if r_err_ty == Type::Any {
                    let is_cj_ty = Type::Fn {
                        params: vec![Type::Any],
                        arity: FnArity::default(),
                        rest: None,
                        ret: Box::new(Type::Bool),
                        effects: non_capture_all(),
                    };
                    let rethrow_cj = Self::begin_expr(
                        vec![
                            mk_restore_act(),
                            Self::mk(
                                TypedExprKind::Raise(Box::new(Self::var(err_id, err_name, Type::Any, span, origin))),
                                Type::Any,
                                EffectSet::RAISE,
                                span,
                                origin,
                            ),
                        ],
                        span,
                        origin,
                    );
                    if self.in_conc_run_main {
                        let (j_id, j_s) = self.fresh_var("__st_j");
                        let j_kind = Self::field_get(
                            Self::var(j_id, j_s, jump_ty.clone(), span, origin),
                            ctrl_jump_tid,
                            0,
                            Type::Int(IntWidth::I64),
                        );
                        let j_td = Self::field_get(
                            Self::var(j_id, j_s, jump_ty.clone(), span, origin),
                            ctrl_jump_tid,
                            2,
                            delim_ty.clone(),
                        );
                        let j_td_id = Self::field_get(j_td, delim_tid, 3, Type::Int(IntWidth::I64));
                        let sd_id_f = Self::field_get(
                            Self::var(sched_d_id, sched_d_s, delim_ty.clone(), span, origin),
                            delim_tid,
                            3,
                            Type::Int(IntWidth::I64),
                        );
                        let targets_sched_delim = Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(Self::intrinsic_cmp(Intrinsic::Eq, j_kind, Self::lit_i64(1, span, origin))),
                                then_branch: Box::new(Self::intrinsic_cmp(Intrinsic::Eq, j_td_id, sd_id_f)),
                                else_branch: Box::new(Self::lit_bool(false, span, origin)),
                            },
                            Type::Bool,
                            EffectSet::READ,
                            span,
                            origin,
                        );
                        let mk_sched_catch = || {
                            Self::begin_expr(
                                vec![
                                    Self::cell_set(
                                        Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty.clone(), span, origin),
                                        Self::var(sched_d_id, sched_d_s, delim_ty.clone(), span, origin),
                                    ),
                                    Self::cell_set(
                                        Self::var(cur_task_bid, cur_task_sym, cur_task_ty.clone(), span, origin),
                                        Self::lit_i64(0, span, origin),
                                    ),
                                    user_catch_body.clone(),
                                ],
                                span,
                                origin,
                            )
                        };
                        let on_cj = Self::let_expr(
                            j_id,
                            j_s,
                            Self::from_any(Self::var(err_id, err_name, Type::Any, span, origin), jump_ty),
                            Self::mk(
                                TypedExprKind::If {
                                    cond: Box::new(targets_sched_delim),
                                    then_branch: Box::new(rethrow_cj),
                                    else_branch: Box::new(mk_sched_catch()),
                                },
                                Type::Any,
                                eff_nc,
                                span,
                                origin,
                            ),
                        );
                        Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(Self::app(
                                    Self::var(is_cj_bid, is_cj_sym, is_cj_ty, span, origin),
                                    vec![Self::var(err_id, err_name, Type::Any, span, origin)],
                                    Type::Bool,
                                    eff_nc,
                                )),
                                then_branch: Box::new(on_cj),
                                else_branch: Box::new(mk_sched_catch()),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        )
                    } else {
                        Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(Self::app(
                                    Self::var(is_cj_bid, is_cj_sym, is_cj_ty, span, origin),
                                    vec![Self::var(err_id, err_name, Type::Any, span, origin)],
                                    Type::Bool,
                                    eff_nc,
                                )),
                                then_branch: Box::new(rethrow_cj),
                                else_branch: Box::new(user_catch_body),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        )
                    }
                } else {
                    user_catch_body
                };
                let try_wrap_inner = Self::let_expr(
                    my_done_id,
                    my_done_s,
                    Self::cell_new(Self::lit_bool(false, span, origin)),
                    Self::let_expr(
                        my_val_id,
                        my_val_s,
                        Self::cell_new(Self::to_any(Self::lit_unit(span, origin))),
                        Self::let_expr(
                            prev_done_id,
                            prev_done_s,
                            Self::cell_get(Self::var(act_done_id, act_done_s, cell_cell_bool.clone(), span, origin)),
                            Self::let_expr(
                                prev_val_id,
                                prev_val_s,
                                Self::cell_get(Self::var(act_val_id, act_val_s, cell_cell_any.clone(), span, origin)),
                                Self::begin_expr(
                                    vec![
                                        Self::cell_set(
                                            Self::var(act_done_id, act_done_s, cell_cell_bool.clone(), span, origin),
                                            Self::var(my_done_id, my_done_s, cell_bool.clone(), span, origin),
                                        ),
                                        Self::cell_set(
                                            Self::var(act_val_id, act_val_s, cell_cell_any.clone(), span, origin),
                                            Self::var(my_val_id, my_val_s, cell_any.clone(), span, origin),
                                        ),
                                        Self::let_expr(
                                            res_id,
                                            res_s,
                                            Self::mk(
                                                TypedExprKind::Try {
                                                    body: Box::new(Self::app(
                                                        Self::var(th_id, th_s, thunk_ty.clone(), span, origin),
                                                        Vec::new(),
                                                        Type::Any,
                                                        eff_nc,
                                                    )),
                                                    err_id,
                                                    err_name,
                                                    err_ty: r_err_ty,
                                                    handler: Box::new(wrapped_handler),
                                                },
                                                Type::Any,
                                                eff_nc,
                                                span,
                                                origin,
                                            ),
                                            Self::begin_expr(
                                                vec![
                                                    mk_restore_act(),
                                                    Self::mk(
                                                        TypedExprKind::If {
                                                            cond: Box::new(Self::cell_get(Self::var(
                                                                my_done_id,
                                                                my_done_s,
                                                                cell_bool,
                                                                span,
                                                                origin,
                                                            ))),
                                                            then_branch: Box::new(Self::app(
                                                                Self::var(k_id, k_s, k_ty, span, origin),
                                                                vec![Self::from_any(
                                                                    Self::cell_get(Self::var(
                                                                        my_val_id,
                                                                        my_val_s,
                                                                        cell_any,
                                                                        span,
                                                                        origin,
                                                                    )),
                                                                    k_param_ty,
                                                                )],
                                                                Type::Any,
                                                                eff_nc,
                                                            )),
                                                            else_branch: Box::new(Self::var(
                                                                res_id,
                                                                res_s,
                                                                Type::Any,
                                                                span,
                                                                origin,
                                                            )),
                                                        },
                                                        Type::Any,
                                                        eff_nc,
                                                        span,
                                                        origin,
                                                    ),
                                                ],
                                                span,
                                                origin,
                                            ),
                                        ),
                                    ],
                                    span,
                                    origin,
                                ),
                            ),
                        ),
                    ),
                );
                let try_wrap_inner = if self.in_conc_run_main {
                    Self::let_expr(
                        sched_d_id,
                        sched_d_s,
                        Self::cell_get(Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty.clone(), span, origin)),
                        try_wrap_inner,
                    )
                } else {
                    try_wrap_inner
                };
                // Re-entry wrapper closure stored on the extent so resumed continuations keep this `try`
                // while exiting the `Try` handler cleanly before invoking `k_id`!
                let try_wrap_fn = Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: th_id, name: th_s, ty: thunk_ty.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(try_wrap_inner),
                    },
                    wrap_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let push_try = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::var(pushed_id, pushed_s, Type::Bool, span, origin)),
                        then_branch: Box::new(Self::begin_expr(
                            vec![
                                Self::app(
                                    Self::var(push_try_bid, push_try_sym, push_try_ty, span, origin),
                                    vec![Self::to_any(Self::var(wrap_id, wrap_s, wrap_ty.clone(), span, origin))],
                                    extent_ty,
                                    eff_nc,
                                ),
                                Self::lit_unit(span, origin),
                            ],
                            span,
                            origin,
                        )),
                        else_branch: Box::new(Self::lit_unit(span, origin)),
                    },
                    Type::Unit,
                    eff_nc,
                    span,
                    origin,
                );
                let body_thunk = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::begin_expr(vec![push_try, cps_body], span, origin)),
                    },
                    thunk_ty,
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let try_expr = Self::app(
                    Self::var(wrap_id, wrap_s, wrap_ty, span, origin),
                    vec![body_thunk],
                    Type::Any,
                    eff_nc,
                );
                let is_delim_active = Self::field_get(
                    Self::cell_get(Self::var(cur_delim_bid, cur_delim_sym, cur_delim_ty, span, origin)),
                    delim_tid,
                    0,
                    Type::Bool,
                );
                let ext_init = Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty, span, origin));
                Self::let_expr(
                    k_id,
                    k_s,
                    k_val,
                    Self::let_expr(
                        pushed_id,
                        pushed_s,
                        is_delim_active,
                        Self::let_expr(
                            ext_id,
                            ext_s,
                            ext_init,
                            Self::let_expr(
                                act_done_id,
                                act_done_s,
                                Self::cell_new(Self::cell_new(Self::lit_bool(false, span, origin))),
                                Self::let_expr(
                                    act_val_id,
                                    act_val_s,
                                    Self::cell_new(Self::cell_new(Self::to_any(Self::lit_unit(span, origin)))),
                                    Self::let_expr(wrap_id, wrap_s, try_wrap_fn, try_expr),
                                ),
                            ),
                        ),
                    ),
                )
            }

            TypedExprKind::Raise(v) => self.lower_cps(
                *v,
                Cont::Meta(Box::new(move |_ctx, _m, val| {
                    Self::mk(TypedExprKind::Raise(Box::new(val)), Type::Any, EffectSet::RAISE, span, origin)
                })),
                module,
            ),

            TypedExprKind::Intrinsic { op, type_args, args } => {
                let new_type_args: Vec<Type> = type_args.iter().map(|t| self.rewrite_type(t, module)).collect();
                let expected_elem = Self::intrinsic_expected_elem(op, &orig_ty, &args);
                let is_thread_spawn_cps = op == Intrinsic::NativeThreadSpawn
                    && args.first().is_some_and(|a| is_cps_fn_type(&a.ty));
                let items: Vec<(TypedExpr, Option<Type>)> = args
                    .into_iter()
                    .enumerate()
                    .map(|(i, a)| {
                        let exp = expected_elem
                            .as_ref()
                            .and_then(|(idx, ty)| (*idx == i).then(|| ty.clone()));
                        (a, exp)
                    })
                    .collect();
                self.lower_cps_list(
                    items,
                    Box::new(move |ctx, m, mut vals| {
                        if is_thread_spawn_cps && let Some(first) = vals.first_mut() {
                            let tmp = Self::lit_unit(first.span, first.origin);
                            let cps_thunk = std::mem::replace(first, tmp);
                            *first = ctx.wrap_cps_thread_thunk(cps_thunk);
                        }
                        if ctx.rt.is_some() {
                            let thunk_idx = match op {
                                Intrinsic::SpawnTask => Some(0),
                                Intrinsic::ScopeSpawn => Some(1),
                                _ => None,
                            };
                            if let Some(idx) = thunk_idx && let Some(slot) = vals.get_mut(idx) {
                                let tmp = Self::lit_unit(slot.span, slot.origin);
                                let orig_thunk = std::mem::replace(slot, tmp);
                                *slot = ctx.wrap_task_thunk_with_id(orig_thunk);
                            }
                        }
                        let mut node = Self::mk(
                            TypedExprKind::Intrinsic { op, type_args: new_type_args, args: vals },
                            r_ty,
                            eff_nc,
                            span,
                            origin,
                        );
                        if op == Intrinsic::NativeThreadSpawn && ctx.rt.is_some() {
                            node = ctx.wrap_native_thread_spawn_clean_cps(node);
                        }
                        ctx.apply_cont(cont, node, m)
                    }),
                    module,
                )
            }

            TypedExprKind::MakeRecord { type_id, type_args, fields } => {
                let expected = self.orig_record_fields.get(&type_id).cloned().unwrap_or_default();
                let new_type_args: Vec<Type> = type_args.iter().map(|t| self.rewrite_type(t, module)).collect();
                let items: Vec<(TypedExpr, Option<Type>)> = fields
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| (f, expected.get(i).cloned()))
                    .collect();
                self.lower_cps_list(
                    items,
                    Box::new(move |ctx, m, vals| {
                        let node = Self::mk(
                            TypedExprKind::MakeRecord { type_id, type_args: new_type_args, fields: vals },
                            r_ty,
                            eff_nc,
                            span,
                            origin,
                        );
                        ctx.apply_cont(cont, node, m)
                    }),
                    module,
                )
            }

            TypedExprKind::FieldGet { target, type_id, field_idx } => self.lower_cps(
                *target,
                Cont::Meta(Box::new(move |ctx, m, t_val| {
                    let node = Self::field_get(t_val, type_id, field_idx, r_ty);
                    ctx.apply_cont(cont, node, m)
                })),
                module,
            ),

            TypedExprKind::FieldSet { target, type_id, field_idx, value } => {
                let exp = self
                    .orig_record_fields
                    .get(&type_id)
                    .and_then(|fs| fs.get(field_idx))
                    .cloned();
                self.lower_cps_list(
                    vec![(*target, None), (*value, exp)],
                    Box::new(move |ctx, m, mut vals| {
                        let v_val = vals.pop().unwrap();
                        let t_val = vals.pop().unwrap();
                        let node = Self::field_set(t_val, type_id, field_idx, v_val);
                        ctx.apply_cont(cont, node, m)
                    }),
                    module,
                )
            }

            TypedExprKind::MakeVariant { type_id, type_args, tag, fields } => {
                let expected = self.orig_variant_fields.get(&(type_id, tag)).cloned().unwrap_or_default();
                let new_type_args: Vec<Type> = type_args.iter().map(|t| self.rewrite_type(t, module)).collect();
                let items: Vec<(TypedExpr, Option<Type>)> = fields
                    .into_iter()
                    .enumerate()
                    .map(|(i, f)| (f, expected.get(i).cloned()))
                    .collect();
                self.lower_cps_list(
                    items,
                    Box::new(move |ctx, m, vals| {
                        let node = Self::mk(
                            TypedExprKind::MakeVariant { type_id, type_args: new_type_args, tag, fields: vals },
                            r_ty,
                            eff_nc,
                            span,
                            origin,
                        );
                        ctx.apply_cont(cont, node, m)
                    }),
                    module,
                )
            }

            TypedExprKind::TryCast { target_ty, value } => {
                let r_target = self.rewrite_type(&target_ty, module);
                self.lower_cps(
                    *value,
                    Cont::Meta(Box::new(move |ctx, m, v_val| {
                        let node = Self::mk(
                            TypedExprKind::TryCast { target_ty: r_target, value: Box::new(v_val) },
                            r_ty,
                            EffectSet::ALLOC,
                            span,
                            origin,
                        );
                        ctx.apply_cont(cont, node, m)
                    })),
                    module,
                )
            }

            TypedExprKind::Expect { target_ty, value } => {
                let r_target = self.rewrite_type(&target_ty, module);
                self.lower_cps(
                    *value,
                    Cont::Meta(Box::new(move |ctx, m, v_val| {
                        let node = Self::mk(
                            TypedExprKind::Expect { target_ty: r_target, value: Box::new(v_val) },
                            r_ty,
                            EffectSet::RAISE,
                            span,
                            origin,
                        );
                        ctx.apply_cont(cont, node, m)
                    })),
                    module,
                )
            }

            TypedExprKind::WithTaskScope { scope_id, scope_name, body } => {
                if !expr_needs_cps(&body) {
                    let new_body = self.lower_direct_with_expected(*body, &orig_ty, module);
                    let wts = Self::mk(
                        TypedExprKind::WithTaskScope { scope_id, scope_name, body: Box::new(new_body) },
                        r_ty,
                        eff_nc,
                        span,
                        origin,
                    );
                    return self.apply_cont(cont, wts, module);
                }
                // Capturing body inside `with-task-scope`:
                // 1. Push a protected extent so continuations cannot illegally jump across the scope boundary.
                // 2. Exit the task scope (joining/cleaning up child tasks) BEFORE invoking the outer continuation!
                let k_outer = self.reify_cont(cont, r_ty.clone(), span, origin, module);
                let rt = self.rt.as_ref().unwrap();
                let nop_bid = rt.nop_bid;
                let nop_sym = rt.nop_sym;
                let push_bid = rt.push_ext_bid;
                let push_sym = rt.push_ext_sym;
                let cur_ext_bid = rt.cur_ext_bid;
                let cur_ext_sym = rt.cur_ext_sym;
                let transition_bid = rt.transition_bid;
                let transition_sym = rt.transition_sym;
                let is_cj_bid = rt.is_ctrl_jump_bid;
                let is_cj_sym = rt.is_ctrl_jump_sym;
                let extent_ty = self.extent_ty();
                let cur_ext_ty = Type::Cell(Box::new(extent_ty.clone()));
                let hook_ty = hook_fn_type();
                let push_ty = Type::Fn {
                    params: vec![hook_ty.clone(), hook_ty.clone(), Type::Bool],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(extent_ty.clone()),
                    effects: non_capture_all(),
                };
                let trans_ty = Type::Fn {
                    params: vec![extent_ty.clone()],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: non_capture_all(),
                };
                let (k_id, k_s) = self.fresh_var("__ts_k");
                let (done_id, done_s) = self.fresh_var("__ts_done");
                let (cancelled_id, cancelled_s) = self.fresh_var("__ts_cancelled");
                let (saved_ext_id, saved_ext_s) = self.fresh_var("__ts_ext");
                let (val_id, val_s) = self.fresh_var("__ts_val");
                let (v_id, v_s) = self.fresh_var("__ts_v");
                let (inner_res_id, inner_res_s) = self.fresh_var("__ts_inner");
                let (res_id, res_s) = self.fresh_var("__ts_res");
                let (exn_id, exn_s) = self.fresh_var("__ts_exn");
                let k_ty = k_outer.ty.clone();
                let cell_bool = Type::Cell(Box::new(Type::Bool));
                let cell_any = Type::Cell(Box::new(Type::Any));
                let do_cancel = || {
                    Self::mk(
                        TypedExprKind::If {
                            cond: Box::new(Self::bool_not(Self::cell_get(Self::var(
                                cancelled_id,
                                cancelled_s,
                                cell_bool.clone(),
                                span,
                                origin,
                            )))),
                            then_branch: Box::new(Self::begin_expr(
                                vec![
                                    Self::cell_set(
                                        Self::var(cancelled_id, cancelled_s, cell_bool.clone(), span, origin),
                                        Self::lit_bool(true, span, origin),
                                    ),
                                    Self::mk(
                                        TypedExprKind::Intrinsic {
                                            op: Intrinsic::ScopeExitCancel,
                                            type_args: Vec::new(),
                                            args: vec![Self::var(scope_id, scope_name, Type::TaskScope, span, origin)],
                                        },
                                        Type::Unit,
                                        Intrinsic::ScopeExitCancel.effect(),
                                        span,
                                        origin,
                                    ),
                                ],
                                span,
                                origin,
                            )),
                            else_branch: Box::new(Self::lit_unit(span, origin)),
                        },
                        Type::Unit,
                        eff_nc,
                        span,
                        origin,
                    )
                };
                let cancel_hook = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Unit,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(Self::bool_not(Self::cell_get(Self::var(
                                    done_id,
                                    done_s,
                                    cell_bool.clone(),
                                    span,
                                    origin,
                                )))),
                                then_branch: Box::new(do_cancel()),
                                else_branch: Box::new(Self::lit_unit(span, origin)),
                            },
                            Type::Unit,
                            eff_nc,
                            span,
                            origin,
                        )),
                    },
                    hook_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let push_prot = Self::app(
                    Self::var(push_bid, push_sym, push_ty, span, origin),
                    vec![
                        Self::var(nop_bid, nop_sym, hook_ty, span, origin),
                        cancel_hook,
                        Self::lit_bool(true, span, origin),
                    ],
                    extent_ty.clone(),
                    eff_nc,
                );
                // Normal completion restores `__cps_cur_ext` directly to `saved_ext` without running
                // `cancel_hook`, so `ScopeExitNormal` joins child tasks instead of cancelling them.
                let restore_ext_normal = Self::cell_set(
                    Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty.clone(), span, origin),
                    Self::var(saved_ext_id, saved_ext_s, extent_ty.clone(), span, origin),
                );
                // Abnormal unwind transitions back to `saved_ext`, running any inner `with-extent`
                // exits in strict LIFO order before our protected `cancel_hook`.
                let unwind_ext_to_saved = Self::app(
                    Self::var(transition_bid, transition_sym, trans_ty, span, origin),
                    vec![Self::var(saved_ext_id, saved_ext_s, extent_ty, span, origin)],
                    Type::Int(IntWidth::I64),
                    eff_nc,
                );
                let k_val_ty = if r_ty == Type::Never { Type::Unit } else { r_ty.clone() };
                let body_k = Self::mk(
                    TypedExprKind::Fn {
                        params: vec![TypedParam { id: v_id, name: v_s, ty: k_val_ty.clone(), span }],
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(Self::begin_expr(
                            vec![
                                Self::cell_set(
                                    Self::var(done_id, done_s, cell_bool.clone(), span, origin),
                                    Self::lit_bool(true, span, origin),
                                ),
                                restore_ext_normal,
                                Self::cell_set(
                                    Self::var(val_id, val_s, cell_any.clone(), span, origin),
                                    Self::to_any(Self::var(v_id, v_s, k_val_ty.clone(), span, origin)),
                                ),
                                Self::to_any(Self::lit_unit(span, origin)),
                            ],
                            span,
                            origin,
                        )),
                    },
                    cont_fn_type(k_val_ty.clone()),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let cps_body = self.lower_cps_with_expected(*body, &orig_ty, Cont::Obj(body_k), module);
                let enter_scope = Self::mk(
                    TypedExprKind::Intrinsic {
                        op: Intrinsic::ScopeEnter,
                        type_args: Vec::new(),
                        args: Vec::new(),
                    },
                    Type::TaskScope,
                    Intrinsic::ScopeEnter.effect(),
                    span,
                    origin,
                );
                let exit_normal_if_uncancelled = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::bool_not(Self::cell_get(Self::var(
                            cancelled_id,
                            cancelled_s,
                            cell_bool.clone(),
                            span,
                            origin,
                        )))),
                        then_branch: Box::new(Self::mk(
                            TypedExprKind::Intrinsic {
                                op: Intrinsic::ScopeExitNormal,
                                type_args: Vec::new(),
                                args: vec![Self::var(scope_id, scope_name, Type::TaskScope, span, origin)],
                            },
                            Type::Unit,
                            Intrinsic::ScopeExitNormal.effect(),
                            span,
                            origin,
                        )),
                        else_branch: Box::new(Self::lit_unit(span, origin)),
                    },
                    Type::Unit,
                    eff_nc,
                    span,
                    origin,
                );
                let still_active = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::cell_get(Self::var(
                            cancelled_id,
                            cancelled_s,
                            cell_bool.clone(),
                            span,
                            origin,
                        ))),
                        then_branch: Box::new(Self::lit_bool(false, span, origin)),
                        else_branch: Box::new(Self::bool_not(Self::cell_get(Self::var(
                            done_id,
                            done_s,
                            cell_bool.clone(),
                            span,
                            origin,
                        )))),
                    },
                    Type::Bool,
                    EffectSet::READ,
                    span,
                    origin,
                );
                let pop_and_cancel_if_active = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(still_active),
                        then_branch: Box::new(Self::begin_expr(vec![unwind_ext_to_saved, do_cancel()], span, origin)),
                        else_branch: Box::new(Self::lit_unit(span, origin)),
                    },
                    Type::Unit,
                    eff_nc,
                    span,
                    origin,
                );
                let is_cj_ty = Type::Fn {
                    params: vec![Type::Any],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Bool),
                    effects: non_capture_all(),
                };
                let saved_ext_init = Self::cell_get(Self::var(cur_ext_bid, cur_ext_sym, cur_ext_ty, span, origin));
                let try_scoped_body = Self::let_expr(
                    saved_ext_id,
                    saved_ext_s,
                    saved_ext_init,
                    Self::mk(
                        TypedExprKind::Try {
                            body: Box::new(Self::begin_expr(vec![push_prot, cps_body], span, origin)),
                            err_id: exn_id,
                            err_name: exn_s,
                            err_ty: Type::Any,
                            handler: Box::new(Self::begin_expr(
                                vec![
                                    Self::mk(
                                        TypedExprKind::If {
                                            cond: Box::new(Self::app(
                                                Self::var(is_cj_bid, is_cj_sym, is_cj_ty, span, origin),
                                                vec![Self::var(exn_id, exn_s, Type::Any, span, origin)],
                                                Type::Bool,
                                                eff_nc,
                                            )),
                                            then_branch: Box::new(Self::lit_unit(span, origin)),
                                            else_branch: Box::new(pop_and_cancel_if_active),
                                        },
                                        Type::Unit,
                                        eff_nc,
                                        span,
                                        origin,
                                    ),
                                    Self::mk(
                                        TypedExprKind::Raise(Box::new(Self::var(exn_id, exn_s, Type::Any, span, origin))),
                                        Type::Any,
                                        EffectSet::RAISE,
                                        span,
                                        origin,
                                    ),
                                ],
                                span,
                                origin,
                            )),
                        },
                        Type::Any,
                        eff_nc,
                        span,
                        origin,
                    ),
                );
                let scoped = Self::let_expr(
                    scope_id,
                    scope_name,
                    enter_scope,
                    Self::let_expr(
                        inner_res_id,
                        inner_res_s,
                        try_scoped_body,
                        Self::begin_expr(
                            vec![
                                exit_normal_if_uncancelled,
                                Self::var(inner_res_id, inner_res_s, Type::Any, span, origin),
                            ],
                            span,
                            origin,
                        ),
                    ),
                );
                let k_param_ty = match &k_ty {
                    Type::Fn { params, .. } if !params.is_empty() => params[0].clone(),
                    _ => k_val_ty.clone(),
                };
                let after = Self::mk(
                    TypedExprKind::If {
                        cond: Box::new(Self::cell_get(Self::var(done_id, done_s, cell_bool.clone(), span, origin))),
                        then_branch: Box::new(Self::app(
                            Self::var(k_id, k_s, k_ty, span, origin),
                            vec![Self::from_any(
                                Self::cell_get(Self::var(val_id, val_s, cell_any, span, origin)),
                                k_param_ty,
                            )],
                            Type::Any,
                            eff_nc,
                        )),
                        else_branch: Box::new(Self::var(res_id, res_s, Type::Any, span, origin)),
                    },
                    Type::Any,
                    eff_nc,
                    span,
                    origin,
                );
                Self::let_expr(
                    k_id,
                    k_s,
                    k_outer,
                    Self::let_expr(
                        done_id,
                        done_s,
                        Self::cell_new(Self::lit_bool(false, span, origin)),
                        Self::let_expr(
                            cancelled_id,
                            cancelled_s,
                            Self::cell_new(Self::lit_bool(false, span, origin)),
                            Self::let_expr(
                                val_id,
                                val_s,
                                Self::cell_new(Self::to_any(Self::lit_unit(span, origin))),
                                Self::let_expr(res_id, res_s, scoped, after),
                            ),
                        ),
                    ),
                )
            }

            TypedExprKind::Operate { operative, env, operands } => self.lower_cps_list(
                vec![(*operative, None), (*env, None)],
                Box::new(move |ctx, m, mut vals| {
                    let e_val = vals.pop().unwrap();
                    let o_val = vals.pop().unwrap();
                    let node = Self::mk(
                        TypedExprKind::Operate { operative: Box::new(o_val), env: Box::new(e_val), operands },
                        r_ty,
                        eff_nc,
                        span,
                        origin,
                    );
                    ctx.apply_cont(cont, node, m)
                }),
                module,
            ),

            TypedExprKind::Lit(_)
            | TypedExprKind::Var { .. }
            | TypedExprKind::Fn { .. }
            | TypedExprKind::Vau { .. }
            | TypedExprKind::CaptureEnv { .. } => unreachable!("handled by !expr_needs_cps"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn snapshot_cps_match_mutable_fields(
        &mut self,
        s_id: BindingId,
        s_sym: SymbolId,
        s_ty: &Type,
        arms: &[TypedMatchArm],
        eff_nc: EffectSet,
        span: Span,
        origin: OriginId,
        module: &TypedModule,
    ) -> (Vec<MatchSnapInit>, HashMap<Vec<SnapStep>, SnapSource>) {
        let mut paths: Vec<(Vec<SnapStep>, Type)> = Vec::new();
        let mut seen: HashSet<Vec<SnapStep>> = HashSet::new();
        for arm in arms {
            Self::collect_mut_field_paths(
                &arm.pattern,
                s_ty,
                &mut Vec::new(),
                &mut seen,
                &mut paths,
                &module.type_defs,
            );
        }
        let mut inits = Vec::new();
        let mut map = HashMap::new();
        if paths.is_empty() {
            return (inits, map);
        }
        for (path, fty) in paths {
            let has_variant = path.iter().any(|st| matches!(st, SnapStep::Variant { .. }));
            if !has_variant {
                let mut cur = Self::var(s_id, s_sym, s_ty.clone(), span, origin);
                for st in &path {
                    if let SnapStep::Field { type_id, field_idx, field_ty } = st {
                        cur = Self::mk(
                            TypedExprKind::FieldGet {
                                target: Box::new(cur),
                                type_id: *type_id,
                                field_idx: *field_idx,
                            },
                            field_ty.clone(),
                            EffectSet::READ,
                            span,
                            origin,
                        );
                    }
                }
                let (bid, bsym) = self.fresh_var("__msnap");
                inits.push(MatchSnapInit::Let(bid, bsym, cur));
                map.insert(path, SnapSource::Direct(bid, bsym, fty));
            } else {
                let (cid, csym) = self.fresh_var("__msnap_cell");
                let cell_any = Type::Cell(Box::new(Type::Any));
                inits.push(MatchSnapInit::Let(
                    cid,
                    csym,
                    Self::cell_new(Self::to_any(Self::lit_unit(span, origin))),
                ));
                let (leaf_id, leaf_sym) = self.fresh_var("__msnap_v");
                let pat = Self::build_extractor_pattern(&path, leaf_id, &module.type_defs);
                let set_expr = Self::cell_set(
                    Self::var(cid, csym, cell_any.clone(), span, origin),
                    Self::to_any(Self::var(leaf_id, leaf_sym, fty.clone(), span, origin)),
                );
                let match_extract = Self::mk(
                    TypedExprKind::Match {
                        scrutinee: Box::new(Self::var(s_id, s_sym, s_ty.clone(), span, origin)),
                        arms: vec![
                            TypedMatchArm { pattern: pat, guard: None, body: set_expr },
                            TypedMatchArm {
                                pattern: TypedPattern::Wildcard,
                                guard: None,
                                body: Self::lit_unit(span, origin),
                            },
                        ],
                    },
                    Type::Unit,
                    eff_nc,
                    span,
                    origin,
                );
                inits.push(MatchSnapInit::Stmt(match_extract));
                map.insert(path, SnapSource::Cell(cid, csym, fty));
            }
        }
        (inits, map)
    }

    fn collect_mut_field_paths(
        pat: &TypedPattern,
        ty: &Type,
        prefix: &mut Vec<SnapStep>,
        seen: &mut HashSet<Vec<SnapStep>>,
        out: &mut Vec<(Vec<SnapStep>, Type)>,
        type_defs: &[TypeDef],
    ) {
        match pat {
            TypedPattern::Record(fields) => {
                if let Type::Named { def, .. } = ty
                    && let TypeDefKind::Record(rec) = type_defs[def.0 as usize].kind.effective()
                {
                    for (fidx, subpat) in fields {
                        if let Some(fd) = rec.fields.get(*fidx) {
                            let step = SnapStep::Field {
                                type_id: *def,
                                field_idx: *fidx,
                                field_ty: fd.ty.clone(),
                            };
                            prefix.push(step);
                            if fd.mutable && seen.insert(prefix.clone()) {
                                out.push((prefix.clone(), fd.ty.clone()));
                            }
                            Self::collect_mut_field_paths(subpat, &fd.ty, prefix, seen, out, type_defs);
                            prefix.pop();
                        }
                    }
                }
            }
            TypedPattern::Variant { tag, fields } => {
                if let Type::Named { def, .. } = ty
                    && let TypeDefKind::Sum(sum) = type_defs[def.0 as usize].kind.effective()
                    && let Some(variant) = sum.variants.iter().find(|v| v.tag == *tag)
                {
                    for (fidx, subpat) in fields.iter().enumerate() {
                        if let Some(fty) = variant.fields.get(fidx) {
                            prefix.push(SnapStep::Variant {
                                type_id: *def,
                                tag: *tag,
                                field_idx: fidx,
                            });
                            Self::collect_mut_field_paths(subpat, fty, prefix, seen, out, type_defs);
                            prefix.pop();
                        }
                    }
                }
            }
            TypedPattern::Wildcard | TypedPattern::Bind(_) | TypedPattern::Literal(_) => {}
        }
    }

    fn build_extractor_pattern(path: &[SnapStep], leaf: BindingId, type_defs: &[TypeDef]) -> TypedPattern {
        let mut pat = TypedPattern::Bind(leaf);
        for st in path.iter().rev() {
            match st {
                SnapStep::Field { field_idx, .. } => {
                    pat = TypedPattern::Record(vec![(*field_idx, pat)]);
                }
                SnapStep::Variant { type_id, tag, field_idx } => {
                    let arity = match type_defs[type_id.0 as usize].kind.effective() {
                        TypeDefKind::Sum(sum) => sum
                            .variants
                            .iter()
                            .find(|v| v.tag == *tag)
                            .map_or(*field_idx + 1, |v| v.fields.len()),
                        _ => *field_idx + 1,
                    };
                    let mut fields = vec![TypedPattern::Wildcard; arity];
                    fields[*field_idx] = pat;
                    pat = TypedPattern::Variant { tag: *tag, fields };
                }
            }
        }
        pat
    }

    fn snap_source_expr(src: &SnapSource, span: Span, origin: OriginId) -> TypedExpr {
        match src {
            SnapSource::Direct(id, sym, ty) => Self::var(*id, *sym, ty.clone(), span, origin),
            SnapSource::Cell(cid, csym, ty) => Self::from_any(
                Self::cell_get(Self::var(*cid, *csym, Type::Cell(Box::new(Type::Any)), span, origin)),
                ty.clone(),
            ),
        }
    }

    /// Lower a single pattern match test against `val_expr`, reading snapshotted values for any
    /// mutable record fields in `snap_map` so mutations inside earlier guards never affect later arms.
    #[allow(clippy::too_many_arguments)]
    fn lower_pattern_with_snapshots(
        &mut self,
        val_expr: TypedExpr,
        ty: &Type,
        pat: TypedPattern,
        prefix: &mut Vec<SnapStep>,
        snap_map: &HashMap<Vec<SnapStep>, SnapSource>,
        on_match: TypedExpr,
        fail_id: BindingId,
        fail_sym: SymbolId,
        fail_ty: &Type,
        eff_nc: EffectSet,
        span: Span,
        origin: OriginId,
        type_defs: &[TypeDef],
    ) -> TypedExpr {
        if snap_map.is_empty() {
            let call_fail = Self::app(
                Self::var(fail_id, fail_sym, fail_ty.clone(), span, origin),
                Vec::new(),
                Type::Any,
                eff_nc,
            );
            return Self::mk(
                TypedExprKind::Match {
                    scrutinee: Box::new(val_expr),
                    arms: vec![
                        TypedMatchArm { pattern: pat, guard: None, body: on_match },
                        TypedMatchArm { pattern: TypedPattern::Wildcard, guard: None, body: call_fail },
                    ],
                },
                Type::Any,
                eff_nc,
                span,
                origin,
            );
        }
        match pat {
            TypedPattern::Wildcard => on_match,
            TypedPattern::Bind(id) => Self::let_expr(id, SymbolId(0), val_expr, on_match),
            TypedPattern::Literal(lit) => {
                let call_fail = Self::app(
                    Self::var(fail_id, fail_sym, fail_ty.clone(), span, origin),
                    Vec::new(),
                    Type::Any,
                    eff_nc,
                );
                Self::mk(
                    TypedExprKind::Match {
                        scrutinee: Box::new(val_expr),
                        arms: vec![
                            TypedMatchArm { pattern: TypedPattern::Literal(lit), guard: None, body: on_match },
                            TypedMatchArm { pattern: TypedPattern::Wildcard, guard: None, body: call_fail },
                        ],
                    },
                    Type::Any,
                    eff_nc,
                    span,
                    origin,
                )
            }
            TypedPattern::Record(fields) => {
                let Type::Named { def, .. } = ty else {
                    return on_match;
                };
                let TypeDefKind::Record(rec) = type_defs[def.0 as usize].kind.effective() else {
                    return on_match;
                };
                let (rec_id, rec_sym) = self.fresh_var("__mrec");
                let mut body = on_match;
                for (fidx, subpat) in fields.into_iter().rev() {
                    let fd = &rec.fields[fidx];
                    let step = SnapStep::Field {
                        type_id: *def,
                        field_idx: fidx,
                        field_ty: fd.ty.clone(),
                    };
                    prefix.push(step);
                    let fval = if let Some(src) = snap_map.get(prefix) {
                        Self::snap_source_expr(src, span, origin)
                    } else {
                        Self::mk(
                            TypedExprKind::FieldGet {
                                target: Box::new(Self::var(rec_id, rec_sym, ty.clone(), span, origin)),
                                type_id: *def,
                                field_idx: fidx,
                            },
                            fd.ty.clone(),
                            if fd.mutable { EffectSet::READ } else { EffectSet::PURE },
                            span,
                            origin,
                        )
                    };
                    body = self.lower_pattern_with_snapshots(
                        fval, &fd.ty, subpat, prefix, snap_map, body, fail_id, fail_sym, fail_ty, eff_nc, span, origin, type_defs,
                    );
                    prefix.pop();
                }
                Self::let_expr(rec_id, rec_sym, val_expr, body)
            }
            TypedPattern::Variant { tag, fields } => {
                let Type::Named { def, .. } = ty else {
                    return on_match;
                };
                let TypeDefKind::Sum(sum) = type_defs[def.0 as usize].kind.effective() else {
                    return on_match;
                };
                let Some(variant) = sum.variants.iter().find(|v| v.tag == tag) else {
                    return on_match;
                };
                let mut bind_pats = Vec::with_capacity(fields.len());
                let mut temp_binds = Vec::with_capacity(fields.len());
                for (fidx, subpat) in fields.into_iter().enumerate() {
                    if matches!(subpat, TypedPattern::Wildcard) {
                        bind_pats.push(TypedPattern::Wildcard);
                    } else {
                        let (fid, fsym) = self.fresh_var("__mvf");
                        bind_pats.push(TypedPattern::Bind(fid));
                        temp_binds.push((fidx, fid, fsym, variant.fields[fidx].clone(), subpat));
                    }
                }
                let mut inner = on_match;
                for (fidx, fid, fsym, fty, subpat) in temp_binds.into_iter().rev() {
                    prefix.push(SnapStep::Variant { type_id: *def, tag, field_idx: fidx });
                    let fval = Self::var(fid, fsym, fty.clone(), span, origin);
                    inner = self.lower_pattern_with_snapshots(
                        fval, &fty, subpat, prefix, snap_map, inner, fail_id, fail_sym, fail_ty, eff_nc, span, origin, type_defs,
                    );
                    prefix.pop();
                }
                let call_fail = Self::app(
                    Self::var(fail_id, fail_sym, fail_ty.clone(), span, origin),
                    Vec::new(),
                    Type::Any,
                    eff_nc,
                );
                Self::mk(
                    TypedExprKind::Match {
                        scrutinee: Box::new(val_expr),
                        arms: vec![
                            TypedMatchArm {
                                pattern: TypedPattern::Variant { tag, fields: bind_pats },
                                guard: None,
                                body: inner,
                            },
                            TypedMatchArm { pattern: TypedPattern::Wildcard, guard: None, body: call_fail },
                        ],
                    },
                    Type::Any,
                    eff_nc,
                    span,
                    origin,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_cps_match_arms(
        &mut self,
        s_id: BindingId,
        s_sym: SymbolId,
        s_ty: &Type,
        mut arms: Vec<TypedMatchArm>,
        snap_map: &HashMap<Vec<SnapStep>, SnapSource>,
        orig_ty: &Type,
        k_id: BindingId,
        k_s: SymbolId,
        k_ty: &Type,
        eff_nc: EffectSet,
        span: Span,
        origin: OriginId,
        module: &mut TypedModule,
    ) -> TypedExpr {
        if arms.is_empty() {
            return Self::raise_str("MatchError: non-exhaustive match", Type::Any, span, origin);
        }
        let arm = arms.remove(0);
        let k_ref = Self::var(k_id, k_s, k_ty.clone(), span, origin);
        let body_cps = self.lower_cps_with_expected(arm.body, orig_ty, Cont::Obj(k_ref), module);
        let s_ref = Self::var(s_id, s_sym, s_ty.clone(), span, origin);

        match arm.guard {
            None => {
                if arms.is_empty() && snap_map.is_empty() {
                    return Self::mk(
                        TypedExprKind::Match {
                            scrutinee: Box::new(s_ref),
                            arms: vec![TypedMatchArm { pattern: arm.pattern, guard: None, body: body_cps }],
                        },
                        Type::Any,
                        eff_nc,
                        span,
                        origin,
                    );
                }
                let rest = self.lower_cps_match_arms(
                    s_id, s_sym, s_ty, arms, snap_map, orig_ty, k_id, k_s, k_ty, eff_nc, span, origin, module,
                );
                let (fail_id, fail_sym) = self.fresh_var("__m_fail");
                let fail_ty = Type::Fn {
                    params: Vec::new(),
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };
                let fail_fn = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(rest),
                    },
                    fail_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let type_defs = module.type_defs.clone();
                let match_expr = self.lower_pattern_with_snapshots(
                    s_ref, s_ty, arm.pattern, &mut Vec::new(), snap_map, body_cps, fail_id, fail_sym, &fail_ty, eff_nc, span, origin, &type_defs,
                );
                Self::let_expr(fail_id, fail_sym, fail_fn, match_expr)
            }
            Some(guard) => {
                let fail_body = self.lower_cps_match_arms(
                    s_id, s_sym, s_ty, arms, snap_map, orig_ty, k_id, k_s, k_ty, eff_nc, span, origin, module,
                );
                let (fail_id, fail_sym) = self.fresh_var("__m_fail");
                let fail_ty = Type::Fn {
                    params: Vec::new(),
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Any),
                    effects: non_capture_all(),
                };
                let fail_fn = Self::mk(
                    TypedExprKind::Fn {
                        params: Vec::new(),
                        ret_ty: Type::Any,
                        effect_row: non_capture_all(),
                        body: Box::new(fail_body),
                    },
                    fail_ty.clone(),
                    EffectSet::ALLOC,
                    span,
                    origin,
                );
                let call_fail_1 = Self::app(
                    Self::var(fail_id, fail_sym, fail_ty.clone(), span, origin),
                    Vec::new(),
                    Type::Any,
                    eff_nc,
                );
                let guarded_body = self.lower_cps(
                    guard,
                    Cont::Meta(Box::new(move |_ctx, _m, g_val| {
                        Self::mk(
                            TypedExprKind::If {
                                cond: Box::new(g_val),
                                then_branch: Box::new(body_cps),
                                else_branch: Box::new(call_fail_1),
                            },
                            Type::Any,
                            eff_nc,
                            span,
                            origin,
                        )
                    })),
                    module,
                );
                let type_defs = module.type_defs.clone();
                let match_expr = self.lower_pattern_with_snapshots(
                    s_ref, s_ty, arm.pattern, &mut Vec::new(), snap_map, guarded_body, fail_id, fail_sym, &fail_ty, eff_nc, span, origin, &type_defs,
                );
                Self::let_expr(fail_id, fail_sym, fail_fn, match_expr)
            }
        }
    }

    fn lower_cps_letrec_val_chain(
        &mut self,
        bindings: Vec<(BindingId, SymbolId, Type, TypedExpr)>,
        cell_writers: HashMap<BindingId, (BindingId, SymbolId, BindingId, SymbolId, Type)>,
        after: Box<dyn FnOnce(&mut CpsCtx<'a>, &mut TypedModule) -> TypedExpr + 'a>,
        module: &mut TypedModule,
    ) -> TypedExpr {
        let mut iter = bindings.into_iter();
        let Some((id, name, ty, init)) = iter.next() else {
            return after(self, module);
        };
        let rest: Vec<_> = iter.collect();
        let span = init.span;
        let origin = init.origin;
        self.lower_cps_with_expected(
            init,
            &ty,
            Cont::Meta(Box::new(move |ctx, m, val| {
                let cell_info = cell_writers.get(&id).cloned();
                let body = ctx.lower_cps_letrec_val_chain(rest, cell_writers, after, m);
                if let Some((cid, cs, fid, fs, _)) = cell_info {
                    let boxed = if val.ty == Type::Any {
                        val
                    } else {
                        Self::mk(
                            TypedExprKind::Intrinsic {
                                op: Intrinsic::Box,
                                type_args: vec![],
                                args: vec![val],
                            },
                            Type::Any,
                            EffectSet::ALLOC,
                            span,
                            origin,
                        )
                    };
                    let set_val = Self::mk(
                        TypedExprKind::Intrinsic {
                            op: Intrinsic::CellSet,
                            type_args: vec![],
                            args: vec![
                                Self::var(cid, cs, Type::Cell(Box::new(Type::Any)), span, origin),
                                boxed,
                            ],
                        },
                        Type::Unit,
                        EffectSet::WRITE,
                        span,
                        origin,
                    );
                    let set_flag = Self::mk(
                        TypedExprKind::Intrinsic {
                            op: Intrinsic::CellSet,
                            type_args: vec![],
                            args: vec![
                                Self::var(fid, fs, Type::Cell(Box::new(Type::Bool)), span, origin),
                                Self::lit_bool(true, span, origin),
                            ],
                        },
                        Type::Unit,
                        EffectSet::WRITE,
                        span,
                        origin,
                    );
                    let res_ty = body.ty.clone();
                    let res_eff = body.effects.union(EffectSet::WRITE).union(EffectSet::ALLOC);
                    Self::mk(
                        TypedExprKind::Begin(vec![set_val, set_flag, body]),
                        res_ty,
                        res_eff,
                        span,
                        origin,
                    )
                } else {
                    Self::let_expr(id, name, val, body)
                }
            })),
            module,
        )
    }

    fn lower_cps_begin(
        &mut self,
        mut prefix_rev: Vec<TypedExpr>,
        last: TypedExpr,
        orig_ty: Type,
        cont: Cont<'a>,
        module: &mut TypedModule,
    ) -> TypedExpr {
        let Some(first) = prefix_rev.pop() else {
            return self.lower_cps_with_expected(last, &orig_ty, cont, module);
        };
        let span = first.span;
        let origin = first.origin;
        self.lower_cps(
            first,
            Cont::Meta(Box::new(move |ctx, m, v| {
                let rest = ctx.lower_cps_begin(prefix_rev, last, orig_ty, cont, m);
                Self::begin_expr(vec![v, rest], span, origin)
            })),
            module,
        )
    }
}

fn expr_refs_any_binding(expr: &TypedExpr, targets: &HashSet<BindingId>) -> bool {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => targets.contains(id),
        TypedExprKind::Lit(_) => false,
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => expr_refs_any_binding(body, targets),
        TypedExprKind::App { callee, args } => {
            expr_refs_any_binding(callee, targets) || args.iter().any(|a| expr_refs_any_binding(a, targets))
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            expr_refs_any_binding(cond, targets)
                || expr_refs_any_binding(then_branch, targets)
                || expr_refs_any_binding(else_branch, targets)
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            expr_refs_any_binding(init, targets) || expr_refs_any_binding(body, targets)
        }
        TypedExprKind::LetRec { bindings, body } => {
            bindings.iter().any(|(_, _, _, e)| expr_refs_any_binding(e, targets))
                || expr_refs_any_binding(body, targets)
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => es.iter().any(|e| expr_refs_any_binding(e, targets)),
        TypedExprKind::Match { scrutinee, arms } => {
            expr_refs_any_binding(scrutinee, targets)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_refs_any_binding(g, targets))
                        || expr_refs_any_binding(&a.body, targets)
                })
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            expr_refs_any_binding(enter, targets)
                || expr_refs_any_binding(body, targets)
                || expr_refs_any_binding(exit, targets)
        }
        TypedExprKind::CaptureEnv { bindings } => bindings.iter().any(|b| targets.contains(&b.lookup_id)),
    }
}

fn make_checked_letrec_cell_read(
    cid: BindingId,
    cs: SymbolId,
    fid: BindingId,
    fs: SymbolId,
    ty: &Type,
    is_tail: bool,
    span: Span,
    origin: OriginId,
) -> TypedExpr {
    let get_flag = TypedExpr {
        kind: TypedExprKind::Intrinsic {
            op: Intrinsic::CellGet,
            type_args: vec![],
            args: vec![TypedExpr {
                kind: TypedExprKind::Var { id: fid, name: fs, type_args: vec![] },
                ty: Type::Cell(Box::new(Type::Bool)),
                effects: EffectSet::PURE,
                is_tail: false,
                span,
                origin,
            }],
        },
        ty: Type::Bool,
        effects: EffectSet::READ,
        is_tail: false,
        span,
        origin,
    };
    let raw_val = TypedExpr {
        kind: TypedExprKind::Intrinsic {
            op: Intrinsic::CellGet,
            type_args: vec![],
            args: vec![TypedExpr {
                kind: TypedExprKind::Var { id: cid, name: cs, type_args: vec![] },
                ty: Type::Cell(Box::new(Type::Any)),
                effects: EffectSet::PURE,
                is_tail: false,
                span,
                origin,
            }],
        },
        ty: Type::Any,
        effects: EffectSet::READ,
        is_tail: false,
        span,
        origin,
    };
    let then_branch = if *ty == Type::Any {
        raw_val
    } else {
        TypedExpr {
            kind: TypedExprKind::Expect {
                target_ty: ty.clone(),
                value: Box::new(raw_val),
            },
            ty: ty.clone(),
            effects: EffectSet::READ.union(EffectSet::RAISE),
            is_tail,
            span,
            origin,
        }
    };
    let err_msg = TypedExpr {
        kind: TypedExprKind::Lit(TypedLiteral::String(
            "UninitializedBindingError: letrec binding referenced before initialization".into(),
        )),
        ty: Type::String,
        effects: EffectSet::PURE,
        is_tail: false,
        span,
        origin,
    };
    let else_branch = TypedExpr {
        kind: TypedExprKind::Raise(Box::new(err_msg)),
        ty: Type::Never,
        effects: EffectSet::RAISE,
        is_tail: false,
        span,
        origin,
    };
    TypedExpr {
        kind: TypedExprKind::If {
            cond: Box::new(get_flag),
            then_branch: Box::new(then_branch),
            else_branch: Box::new(else_branch),
        },
        ty: ty.clone(),
        effects: EffectSet::READ.union(EffectSet::RAISE),
        is_tail,
        span,
        origin,
    }
}

fn rewrite_letrec_cell_refs<F: FnMut() -> BindingId>(
    expr: &mut TypedExpr,
    cell_map: &HashMap<BindingId, (BindingId, SymbolId, BindingId, SymbolId, Type)>,
    fresh_bid: &mut F,
) {
    let span = expr.span;
    let origin = expr.origin;
    if let TypedExprKind::Var { id, .. } = &expr.kind {
        if let Some((cid, cs, fid, fs, ty)) = cell_map.get(id) {
            let checked = make_checked_letrec_cell_read(*cid, *cs, *fid, *fs, ty, expr.is_tail, span, origin);
            expr.kind = checked.kind;
            expr.effects = expr.effects.union(EffectSet::READ).union(EffectSet::RAISE);
            return;
        }
    }
    if let TypedExprKind::CaptureEnv { bindings } = &mut expr.kind {
        let mut wrappers: Vec<(BindingId, SymbolId, TypedExpr)> = Vec::new();
        for b in bindings.iter_mut() {
            if let Some((cid, cs, fid, fs, ty)) = cell_map.get(&b.lookup_id) {
                let tmp_id = fresh_bid();
                let read = make_checked_letrec_cell_read(*cid, *cs, *fid, *fs, ty, false, span, origin);
                b.lookup_id = tmp_id;
                wrappers.push((tmp_id, b.name, read));
            }
        }
        if !wrappers.is_empty() {
            let inner = std::mem::replace(
                expr,
                TypedExpr {
                    kind: TypedExprKind::Lit(TypedLiteral::Unit),
                    ty: Type::Unit,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                },
            );
            let mut wrapped = inner;
            for (tmp_id, name, init) in wrappers.into_iter().rev() {
                let eff = init.effects.union(wrapped.effects);
                let ty = wrapped.ty.clone();
                let is_tail = wrapped.is_tail;
                wrapped = TypedExpr {
                    kind: TypedExprKind::Let {
                        id: tmp_id,
                        name,
                        generic_params: 0..0,
                        init: Box::new(init),
                        body: Box::new(wrapped),
                    },
                    ty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                };
            }
            *expr = wrapped;
        }
        return;
    }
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
        | TypedExprKind::Expect { value: body, .. } => rewrite_letrec_cell_refs(body, cell_map, fresh_bid),
        TypedExprKind::App { callee, args } => {
            rewrite_letrec_cell_refs(callee, cell_map, fresh_bid);
            for a in args {
                rewrite_letrec_cell_refs(a, cell_map, fresh_bid);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            rewrite_letrec_cell_refs(cond, cell_map, fresh_bid);
            rewrite_letrec_cell_refs(then_branch, cell_map, fresh_bid);
            rewrite_letrec_cell_refs(else_branch, cell_map, fresh_bid);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            rewrite_letrec_cell_refs(init, cell_map, fresh_bid);
            rewrite_letrec_cell_refs(body, cell_map, fresh_bid);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, e) in bindings {
                rewrite_letrec_cell_refs(e, cell_map, fresh_bid);
            }
            rewrite_letrec_cell_refs(body, cell_map, fresh_bid);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                rewrite_letrec_cell_refs(e, cell_map, fresh_bid);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            rewrite_letrec_cell_refs(scrutinee, cell_map, fresh_bid);
            for a in arms {
                if let Some(g) = &mut a.guard {
                    rewrite_letrec_cell_refs(g, cell_map, fresh_bid);
                }
                rewrite_letrec_cell_refs(&mut a.body, cell_map, fresh_bid);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            rewrite_letrec_cell_refs(enter, cell_map, fresh_bid);
            rewrite_letrec_cell_refs(body, cell_map, fresh_bid);
            rewrite_letrec_cell_refs(exit, cell_map, fresh_bid);
        }
    }
}
