use crate::unify::{EffectInstantiation, Unifier};
use flisp_common::{
    BigInt, Diagnostic, DiagnosticBag, Effect, EffectRow, EffectSet, EffectVarId, OriginId, Span, SymbolId, SymbolInterner,
};
use flisp_ir::protocols::{ProtocolImplIndex, ProtocolSelection};
use flisp_ir::{
    BindingId, CoreExpr, CoreExprKind, CoreModule, DefaultParam, FloatWidth, FnArity, HandleKind, IntWidth, Intrinsic, Literal,
    MatchLiteral, Pattern, ProtocolId, RegionId, Type, TypeDef, TypeDefKind, TypeExpr, TypeFunctionDef, TypeId, TypeResolutionCache, TypeVarId,
    TypedDef, TypedEnvBinding, TypedExpr, TypedExprKind, TypedLiteral, TypedMatchArm, TypedModule,
    TypedParam, TypedPattern, TypedProtocolDef, TypedProtocolImpl,
};
use flisp_syntax::{FloatSuffix, IntSuffix};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
struct EnvScheme {
    params: std::ops::Range<u32>,
    effects: EffectInstantiation,
    ty: Type,
}

impl EnvScheme {
    fn mono(ty: Type) -> Self {
        Self {
            params: 0..0,
            effects: EffectInstantiation::None,
            ty,
        }
    }
}

#[derive(Default)]
struct PatternCheck<'a> {
    bindings: Vec<BindingId>,
    integers: Vec<(&'a BigInt, Type, Span)>,
    floats: Vec<Type>,
    effects: EffectSet,
}

struct PendingMatch {
    ty: Type,
    arms: Vec<(TypedPattern, bool, Span)>,
    integers: Vec<(BigInt, Type, Span)>,
    span: Span,
    origin: OriginId,
}

struct ProtocolObligation {
    definition: usize,
    protocol: ProtocolId,
    target: Type,
    callee: SymbolId,
    span: Span,
    origin: OriginId,
}

#[derive(Clone, Debug)]
pub struct TypeCheckOutput {
    pub module: TypedModule,
}

/// Bidirectional Type & Effect Checker with:
/// - Rank-1 Hindley-Milner polymorphism + value restriction
/// - Contextual numeric literal width checking
/// - Tail-position tracking (disabling PTC inside handlers/extents/scratch/delimiters!)
/// - Region escape checking for `with-scratch`
/// - Dynamic extent hook effect checking
/// - Cross-isolate sendability checking
/// - Exhaustiveness checking for `match`
pub struct TypeChecker {
    pub unifier: Unifier,
    env: HashMap<BindingId, EnvScheme>,
    // Only explicitly qualified schemes (including protocol methods) have predicates.
    scheme_bounds: HashMap<BindingId, Vec<(u32, ProtocolId)>>,
    protocol_obligations: Vec<ProtocolObligation>,
    pending_matches: Vec<PendingMatch>,
    pending_extent_hooks: Vec<(Type, Span, OriginId, &'static str)>,
    declared_fn_effects: HashMap<usize, EffectSet>,
    declared_local_fn_effects: HashMap<Span, EffectSet>,
    letrec_eff_vars: HashSet<EffectVarId>,
    /// Local `Fn` bindings whose bodies were checked inside the recorded active scratch regions.
    checked_fn_regions: HashMap<BindingId, HashSet<RegionId>>,
    int_lit_values: HashMap<TypeVarId, BigInt>,
    active_definition: usize,
    type_defs: Vec<TypeDef>,
    type_functions: Vec<TypeFunctionDef>,
    type_resolution: TypeResolutionCache,
    active_type_params: Vec<(SymbolId, Type)>,
    enclosing_effect_vars: Vec<EffectVarId>,
    next_rigid_effect_var: u32,
    active_scratch_regions: Vec<RegionId>,
    scratch_tainted_bindings: HashMap<BindingId, HashSet<RegionId>>,
    reported_escaped_regions: HashSet<RegionId>,
    top_level_bindings: HashSet<BindingId>,
    non_sendable_top_level_fns: HashSet<BindingId>,
    seeded_external_bindings: Vec<(BindingId, Type, bool, bool)>,
    next_local_generic: u32,
    next_synth_bid: u32,
}

impl TypeChecker {
    pub fn new() -> Self {
        Self {
            unifier: Unifier::new(),
            env: HashMap::new(),
            scheme_bounds: HashMap::new(),
            protocol_obligations: Vec::new(),
            pending_matches: Vec::new(),
            pending_extent_hooks: Vec::new(),
            declared_fn_effects: HashMap::new(),
            declared_local_fn_effects: HashMap::new(),
            letrec_eff_vars: HashSet::new(),
            checked_fn_regions: HashMap::new(),
            int_lit_values: HashMap::new(),
            active_definition: 0,
            type_defs: Vec::new(),
            type_functions: Vec::new(),
            type_resolution: TypeResolutionCache::default(),
            active_type_params: Vec::new(),
            enclosing_effect_vars: Vec::new(),
            next_rigid_effect_var: 0x4000_0000,
            active_scratch_regions: Vec::new(),
            scratch_tainted_bindings: HashMap::new(),
            reported_escaped_regions: HashSet::new(),
            top_level_bindings: HashSet::new(),
            non_sendable_top_level_fns: HashSet::new(),
            seeded_external_bindings: Vec::new(),
            next_local_generic: 0x8000_0000,
            next_synth_bid: 0x4000_0000,
        }
    }

    fn fresh_synth_bid(&mut self) -> BindingId {
        let id = BindingId(self.next_synth_bid);
        self.next_synth_bid += 1;
        id
    }

    /// Pre-seed a monomorphic captured lexical binding with its exact static `Type`
    /// (used by reflective `eval` so captured locals keep their rigid effect variables).
    pub fn seed_binding(&mut self, bid: BindingId, ty: Type) {
        self.env.insert(bid, EnvScheme::mono(ty));
    }

    /// Pre-seed an imported `.fli` top-level binding with its checked type (instantiating
    /// quantified effect variables at each use), top-level function status, and transitive
    /// `spawn-isolate` sendability flag.
    pub fn seed_external_binding(
        &mut self,
        bid: BindingId,
        ty: Type,
        is_top_level_fn: bool,
        isolate_safe: bool,
    ) {
        self.env.insert(
            bid,
            EnvScheme {
                params: 0..0,
                effects: EffectInstantiation::All,
                ty: ty.clone(),
            },
        );
        self.seeded_external_bindings
            .push((bid, ty, is_top_level_fn, isolate_safe));
    }

    /// Elaborate a reflective expression against already-concrete environment
    /// entries, using the same expression and effect rules as normal code.
    pub fn check_reflective_expression(
        &mut self,
        expr: &CoreExpr,
        bindings: &[flisp_ir::TypedEnvBinding],
        type_defs: &[TypeDef],
        cursor: &mut u32,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypedExpr {
        self.type_defs.extend_from_slice(type_defs);
        self.pending_extent_hooks.clear();
        self.declared_fn_effects.clear();
        self.declared_local_fn_effects.clear();
        self.letrec_eff_vars.clear();
        self.checked_fn_regions.clear();
        self.next_synth_bid = *cursor;
        for binding in bindings {
            self.seed_binding(binding.lookup_id, binding.ty.clone());
        }
        let mut typed = self.check_expr(expr, None, false, syms, diags);
        self.unifier.solve_remaining_effect_constraints();
        self.finalize_expr(&mut typed);
        let mut val_env: HashMap<BindingId, Type> = bindings
            .iter()
            .map(|b| (b.lookup_id, self.unifier.finalize(&b.ty)))
            .collect();
        self.validate_finalized_expr(&typed, &HashSet::new(), &mut val_env, syms, diags);
        self.check_pending_extent_hooks(diags);
        for error in self.unifier.drain_literal_errors() {
            diags.push(error);
        }
        self.finish_match_checks(syms, diags);
        *cursor = self.next_synth_bid;
        typed
    }

    pub fn check_module(
        &mut self,
        module: &CoreModule,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypeCheckOutput {
        self.type_defs = module.type_defs.clone();
        self.type_functions.clone_from(&module.type_functions);
        self.type_resolution = TypeResolutionCache::default();
        self.scheme_bounds.clear();
        self.declared_fn_effects.clear();
        self.declared_local_fn_effects.clear();
        self.letrec_eff_vars.clear();
        self.checked_fn_regions.clear();
        self.scratch_tainted_bindings.clear();
        self.active_scratch_regions.clear();
        self.top_level_bindings.clear();
        for &(bid, _, is_top_fn, _) in &self.seeded_external_bindings {
            if is_top_fn {
                self.top_level_bindings.insert(bid);
            }
        }
        for def in &module.defs {
            if matches!(def.init.kind, CoreExprKind::Fn { .. }) {
                self.top_level_bindings.insert(def.id);
            }
        }
        for pdef in &module.protocol_defs {
            for m in &pdef.methods {
                self.top_level_bindings.insert(m.binding_id);
            }
        }
        self.scheme_bounds.extend(module.defs.iter().filter_map(|def| {
            (!def.protocol_bounds.is_empty()).then(|| (def.id, def.protocol_bounds.clone()))
        }));

        // Register protocol definitions and bind every protocol method with its rank-1 scheme!
        let mut typed_protocol_defs: Vec<TypedProtocolDef> = Vec::with_capacity(module.protocol_defs.len());
        for pdef in &module.protocol_defs {
            self.active_type_params.clear();
            self.active_type_params.push((pdef.type_param, Type::GenericParam(0)));
            let mut methods = Vec::with_capacity(pdef.methods.len());
            for m in &pdef.methods {
                let p_tys: Vec<Type> = m
                    .params
                    .iter()
                    .map(|p| self.resolve_type_expr(p, syms, diags))
                    .collect();
                let r_ty = self.resolve_type_expr(&m.ret, syms, diags);
                let eff = m.effects.as_ref().map_or_else(|| EffectRow::concrete(EffectSet::TOP), |r| r.to_effect_row());
                let m_ty = Type::Fn {
                    params: p_tys,
                    arity: m.arity.clone(),
                    rest: m.rest.as_ref().map(|ty| Box::new(self.resolve_type_expr(ty, syms, diags))),
                    ret: Box::new(r_ty),
                    effects: eff,
                };
                if !m_ty.has_generic_or_var() {
                    diags.error("protocol method signature must mention its dispatch type parameter", m.span);
                }
                self.env.insert(
                    m.binding_id,
                    EnvScheme {
                        params: 0..1,
                        effects: EffectInstantiation::All,
                        ty: m_ty.clone(),
                    },
                );
                self.scheme_bounds.insert(m.binding_id, vec![(0, pdef.id)]);
                methods.push((m.name, m.binding_id, m_ty));
            }
            typed_protocol_defs.push(TypedProtocolDef {
                id: pdef.id,
                identity: pdef.identity,
                name: pdef.name,
                methods,
            });
        }

        // Resolve protocol implementations & derive expected method signatures for `defimpl` defs!
        let mut typed_protocol_impls = Vec::<TypedProtocolImpl>::with_capacity(module.protocol_impls.len());
        let mut impl_method_expected: HashMap<BindingId, Type> = HashMap::new();
        for pimpl in &module.protocol_impls {
            self.set_type_params(&pimpl.type_params);
            let target_type = self.resolve_type_expr(&pimpl.target_type, syms, diags);
            if let Some(pdef) = typed_protocol_defs.iter().find(|p| p.id == pimpl.proto_id) {
                for (index, name) in pimpl.type_params.iter().enumerate() {
                    if !any_type_parameter(&target_type, &|ty| *ty == Type::GenericParam(index as u32)) {
                        diags.error(format!("implementation type parameter `{}` is not determined by its target type", syms.resolve(*name)), pimpl.span);
                    }
                }
                for (mname, _, _) in &pdef.methods {
                    if !pimpl.method_bindings.iter().any(|(name, _)| name == mname) {
                        diags.push(Diagnostic::error(format!("implementation of protocol `{}` is missing method `{}`", syms.resolve(pdef.name), syms.resolve(*mname)))
                            .with_code("E0231").with_span(pimpl.span, "incomplete implementation"));
                    }
                }
                for &(mname, mbid) in &pimpl.method_bindings {
                    if let Some((_, _, proto_mty)) = pdef.methods.iter().find(|(n, _, _)| *n == mname) {
                        let expected_mty = Unifier::subst_generic(proto_mty, std::slice::from_ref(&target_type));
                        if !module.defs.iter().any(|d| d.id == mbid) {
                            if let Some(imported) = self.env.get(&mbid).cloned() {
                                let imp_ty = self.unifier.finalize(&imported.ty);
                                let aligned = align_protocol_effect_vars(
                                    &expected_mty,
                                    &imp_ty,
                                    &mut self.next_rigid_effect_var,
                                );
                                self.unify(&aligned, &imp_ty, pimpl.span, OriginId::DUMMY, syms, diags);
                                let exp_fin = self.unifier.finalize(&aligned);
                                let imp_fin = self.unifier.finalize(&imp_ty);
                                Self::check_fn_effect_subtyping(&exp_fin, &imp_fin, pimpl.span, OriginId::DUMMY, diags);
                            }
                        }
                        impl_method_expected.insert(mbid, expected_mty);
                    } else {
                        diags.push(
                            Diagnostic::error(format!(
                                "protocol `{}` has no method `{}`",
                                syms.resolve(pdef.name),
                                syms.resolve(mname)
                            ))
                            .with_code("E0231")
                            .with_span(pimpl.span, ""),
                        );
                    }
                }
            }
            typed_protocol_impls.push(TypedProtocolImpl {
                proto_id: pimpl.proto_id,
                num_type_params: pimpl.type_params.len(),
                protocol_bounds: pimpl.protocol_bounds.clone(),
                target_type,
                method_bindings: pimpl.method_bindings.clone(),
                span: pimpl.span,
            });
        }

        let implementations = ProtocolImplIndex::new(&typed_protocol_impls);
        let mut pattern_unifier = Unifier::new();
        for (index, implementation) in typed_protocol_impls.iter().enumerate() {
            for previous in implementations.earlier_overlap_candidates(index) {
                if pattern_unifier.patterns_overlap(
                    &previous.target_type, previous.num_type_params,
                    &implementation.target_type, implementation.num_type_params,
                    implementation.span, syms, &self.type_defs,
                ) {
                    let name = syms.resolve(typed_protocol_defs[implementation.proto_id.0 as usize].name);
                    diags.push(Diagnostic::error(format!("overlapping implementations of protocol `{name}`"))
                        .with_code("E0232")
                        .with_span(implementation.span, "overlapping implementation")
                        .with_span(previous.span, "previous implementation"));
                }
            }
        }

        // Infer each recursive component before generalizing any member. Forward uses of
        // acyclic definitions then instantiate the same scheme as backward uses.
        let groups = definition_groups(&module.defs);
        let mut typed_defs = vec![None; module.defs.len()];
        for group in &groups {
            let obligation_start = self.protocol_obligations.len();
            let can_generalize = group.iter().all(|&i| is_syntactic_value(&module.defs[i].init));
            if can_generalize {
                self.unifier.enter_level();
            }
            let mut signatures = Vec::with_capacity(group.len());
            for &index in group {
                let def = &module.defs[index];
                self.set_type_params(&def.type_params);
                let ty = match impl_method_expected.get(&def.id) {
                    Some(ty) if type_has_rigid_effect_vars(ty) => {
                        let mut scratch_diags = DiagnosticBag::new();
                        let declared = self.definition_signature(def, syms, &mut scratch_diags);
                        align_protocol_effect_vars(ty, &declared, &mut self.next_rigid_effect_var)
                    }
                    Some(ty) => ty.clone(),
                    None => self.definition_signature(def, syms, diags),
                };
                self.env.insert(def.id, EnvScheme {
                    params: 0..def.type_params.len() as u32,
                    effects: EffectInstantiation::All,
                    ty: ty.clone(),
                });
                signatures.push(ty);
            }
            for (&index, signature) in group.iter().zip(&signatures) {
                let def = &module.defs[index];
                self.active_definition = index;
                self.set_type_params(&def.type_params);
                let init = self.check_expr(&def.init, Some(signature), false, syms, diags);
                typed_defs[index] = Some(TypedDef {
                    id: def.id,
                    name: def.name,
                    exported: def.exported,
                    type_params: def.type_params.clone(),
                    num_type_params: def.type_params.len(),
                    ty: init.ty.clone(),
                    effects: init.effects,
                    init,
                    span: def.span,
                });
            }
            if can_generalize {
                self.unifier.exit_level();
                self.keep_obligations_monomorphic(obligation_start);
            }
            self.unifier.solve_remaining_effect_constraints();
            for &index in group {
                let def = typed_defs[index].as_mut().unwrap();
                self.finalize_expr(&mut def.init);
                def.ty = def.init.ty.clone();
                if can_generalize && def.type_params.is_empty() && !impl_method_expected.contains_key(&def.id) {
                    let (vars, ty) = self.unifier.generalize(&def.ty, 0);
                    remap_vars_to_generic_expr(&mut def.init, &vars, 0);
                    def.num_type_params = vars.len();
                    def.ty = ty;
                }
                self.env.insert(def.id, EnvScheme {
                    params: 0..def.num_type_params as u32,
                    effects: EffectInstantiation::All,
                    ty: def.ty.clone(),
                });
            }
        }
        let mut typed_defs: Vec<_> = typed_defs.into_iter().map(Option::unwrap).collect();
        let mut module_declared_fn_effects = HashMap::new();
        let mut top_val_env: HashMap<BindingId, Type> = HashMap::new();
        let mut external_non_sendable: HashSet<BindingId> = HashSet::new();
        for (bid, ty, _, isolate_safe) in &self.seeded_external_bindings {
            top_val_env.insert(*bid, ty.clone());
            if !isolate_safe {
                external_non_sendable.insert(*bid);
            }
        }
        self.unifier.solve_remaining_effect_constraints();
        for (i, def) in typed_defs.iter_mut().enumerate() {
            self.finalize_expr(&mut def.init);
            def.ty = def.init.ty.clone();
            def.effects = def.init.effects;
            top_val_env.insert(def.id, def.ty.clone());
            if let TypedExprKind::Fn { body, .. } = &def.init.kind {
                let key = body.as_ref() as *const TypedExpr as usize;
                if let Some(&decl) = self.declared_fn_effects.get(&key) {
                    module_declared_fn_effects.insert(def.id, decl);
                }
            } else if module.defs[i].ty.is_some() {
                if let Type::Fn { effects, .. } = &def.ty {
                    module_declared_fn_effects.insert(def.id, effects.concrete);
                }
            }
        }
        self.non_sendable_top_level_fns = compute_non_sendable_top_level_fns(
            &typed_defs,
            &self.type_defs,
            &typed_protocol_defs,
            &typed_protocol_impls,
            &external_non_sendable,
        );
        for def in &typed_defs {
            self.validate_finalized_expr(&def.init, &HashSet::new(), &mut top_val_env, syms, diags);
        }
        self.check_pending_extent_hooks(diags);
        for error in self.unifier.drain_literal_errors() {
            diags.push(error);
        }
        self.check_protocol_obligations(module, &implementations, syms, diags);
        self.finish_match_checks(syms, diags);

        TypeCheckOutput {
            module: TypedModule {
                id: module.id,
                name: module.name,
                type_defs: self.type_defs.clone(),
                protocol_defs: typed_protocol_defs,
                protocol_impls: typed_protocol_impls,
                defs: typed_defs,
                declared_fn_effects: module_declared_fn_effects,
                declared_local_fn_effects: self.declared_local_fn_effects.clone(),
            },
        }
    }

    fn definition_signature(
        &mut self,
        def: &flisp_ir::CoreDef,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Type {
        self.binding_signature(&def.init, def.ty.as_ref(), syms, diags)
    }

    fn binding_signature(
        &mut self, init: &CoreExpr, annotation: Option<&TypeExpr>, syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Type {
        if let Some(annotation) = annotation {
            self.resolve_type_expr(annotation, syms, diags)
        } else if let CoreExprKind::Fn {
            params,
            optional,
            rest_param,
            keywords,
            ret_ty,
            effects,
            ..
        } = &init.kind
        {
            let p_tys: Vec<Type> = params
                .iter()
                .chain(optional.iter().map(|p| &p.param))
                .chain(keywords.iter().map(|(_, p)| &p.param))
                .map(|p| {
                    p.ty.as_ref()
                        .map(|t| self.resolve_type_expr(t, syms, diags))
                        .unwrap_or_else(|| self.unifier.fresh_var())
                })
                .collect();
            let rest_ty = rest_param.as_ref().map(|rp| {
                Box::new(
                    rp.ty
                        .as_ref()
                        .map(|t| self.resolve_type_expr(t, syms, diags))
                        .unwrap_or_else(|| self.unifier.fresh_var()),
                )
            });
            let r_ty = ret_ty
                .as_ref()
                .map(|t| self.resolve_type_expr(t, syms, diags))
                .unwrap_or_else(|| self.unifier.fresh_var());
            Type::Fn {
                params: p_tys,
                arity: FnArity {
                    optional: optional.len(),
                    keys: keywords.iter().map(|(name, _)| *name).collect(),
                    nullable_payloads: Vec::new(),
                },
                rest: rest_ty,
                ret: Box::new(r_ty),
                effects: effects.as_ref().map_or_else(|| EffectRow::concrete(EffectSet::TOP), |r| r.to_effect_row()),
            }
        } else {
            self.unifier.fresh_var()
        }
    }

    fn set_type_params(&mut self, params: &[SymbolId]) {
        self.active_type_params.clear();
        self.active_type_params.extend(params.iter().enumerate().map(|(i, &name)| (name, Type::GenericParam(i as u32))));
    }

    fn resolve_type_expr(
        &mut self,
        expr: &TypeExpr,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Type {
        self.type_resolution.resolve(
            expr,
            &self.active_type_params,
            &self.type_defs,
            &self.type_functions,
            syms,
            diags,
        )
    }

    fn unify(
        &mut self,
        a: &Type,
        b: &Type,
        span: Span,
        origin: flisp_common::OriginId,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        if let Err(d) = self.unifier.unify(a, b, span, syms, &self.type_defs) {
            diags.push(d.with_origin(origin));
        }
    }

    fn is_type_sendable(&mut self, ty: &Type) -> bool {
        let mut visiting = std::collections::HashSet::new();
        self.is_type_sendable_inner(ty, &mut visiting, 0)
    }

    fn is_type_sendable_inner(
        &mut self,
        ty: &Type,
        visiting: &mut std::collections::HashSet<(flisp_ir::TypeId, Vec<Type>)>,
        depth: usize,
    ) -> bool {
        const MAX_SENDABLE_DEPTH: usize = 64;
        if depth >= MAX_SENDABLE_DEPTH {
            return false;
        }
        let t = self.unifier.resolve(ty);
        match t {
            Type::Unit
            | Type::Bool
            | Type::Never
            | Type::Char
            | Type::Int(_)
            | Type::Float(_)
            | Type::BigInt
            | Type::String
            | Type::Symbol
            | Type::Datum => true,
            Type::FrozenBuffer(elem) => self.is_type_sendable_inner(&elem, visiting, depth + 1),
            Type::Named { def, args } => {
                let resolved_args: Vec<Type> = args.iter().map(|a| self.unifier.resolve(a)).collect();
                let key = (def, resolved_args.clone());
                if !visiting.insert(key.clone()) {
                    return true;
                }
                let td = self.type_defs[def.0 as usize].clone();
                if !td.is_sendable {
                    visiting.remove(&key);
                    return false;
                }
                if !resolved_args
                    .iter()
                    .all(|a| self.is_type_sendable_inner(a, visiting, depth + 1))
                {
                    visiting.remove(&key);
                    return false;
                }
                let fields_ok = match &td.kind {
                    TypeDefKind::Record(rec) => rec.fields.iter().all(|f| {
                        !f.mutable && {
                            let fty = Unifier::subst_generic(&f.ty, &resolved_args);
                            self.is_type_sendable_inner(&fty, visiting, depth + 1)
                        }
                    }),
                    TypeDefKind::Sum(sum) => sum.variants.iter().all(|v| {
                        v.fields.iter().all(|fty| {
                            let fty = Unifier::subst_generic(fty, &resolved_args);
                            self.is_type_sendable_inner(&fty, visiting, depth + 1)
                        })
                    }),
                    TypeDefKind::Opaque { underlying: Some(inner) } => match inner.as_ref() {
                        TypeDefKind::Record(rec) => rec.fields.iter().all(|f| {
                            !f.mutable && {
                                let fty = Unifier::subst_generic(&f.ty, &resolved_args);
                                self.is_type_sendable_inner(&fty, visiting, depth + 1)
                            }
                        }),
                        TypeDefKind::Sum(sum) => sum.variants.iter().all(|v| {
                            v.fields.iter().all(|fty| {
                                let fty = Unifier::subst_generic(fty, &resolved_args);
                                self.is_type_sendable_inner(&fty, visiting, depth + 1)
                            })
                        }),
                        _ => true,
                    },
                    TypeDefKind::Opaque { underlying: None } => false,
                };
                visiting.remove(&key);
                fields_ok
            }
            // Mutable cells, buffers, slices, scratch views, closures, continuations, environments CANNOT be sent!
            Type::Cell(_)
            | Type::Buffer(_)
            | Type::Array { .. }
            | Type::Slice(_)
            | Type::ReadSlice(_)
            | Type::ScratchSlice { .. }
            | Type::Fn { .. }
            | Type::Continuation(_)
            | Type::Environment
            | Type::Operative
            | Type::Handle(HandleKind::File | HandleKind::Process)
            | Type::Task(_)
            | Type::TaskScope => false,
            // Channel handles are sendable only when their payload type is sendable; socket handles are sendable.
            Type::Channel(elem) => self.is_type_sendable_inner(&elem, visiting, depth + 1),
            Type::Handle(HandleKind::TcpListener | HandleKind::TcpStream) => true,
            // Dynamic `Any` checked at runtime
            Type::Any | Type::Syntax | Type::Var(_) | Type::GenericParam(_) => true,
        }
    }

    fn check_callee(
        &mut self,
        callee: &CoreExpr,
        call_span: Span,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypedExpr {
        let start = self.protocol_obligations.len();
        let typed = self.check_expr(callee, None, false, syms, diags);
        if matches!(typed.kind, TypedExprKind::Var { .. }) {
            for obligation in &mut self.protocol_obligations[start..] {
                obligation.span = call_span;
            }
        }
        typed
    }

    fn keep_obligations_monomorphic(&mut self, start: usize) {
        for obligation in &self.protocol_obligations[start..] {
            self.unifier.keep_monomorphic(&obligation.target);
        }
    }

    fn check_pending_extent_hooks(&mut self, diags: &mut DiagnosticBag) {
        let hooks = std::mem::take(&mut self.pending_extent_hooks);
        for (hook_ty, span, origin, label) in hooks {
            if let Type::Fn { effects, .. } = self.unifier.finalize(&hook_ty) {
                let resolved = self.unifier.finalize_effect_row(&effects);
                if !resolved.concrete.allows_extent_hook() || !resolved.vars.is_empty() {
                    diags.push(
                        Diagnostic::error(format!(
                            "dynamic extent `{label}` hook has disallowed effects `{}` (hooks may not capture, suspend, or raise)",
                            resolved.concrete
                        ))
                        .with_code("E0221")
                        .with_span(span, "")
                        .with_origin(origin),
                    );
                }
            }
        }
    }

    fn check_protocol_obligations(
        &mut self,
        module: &CoreModule,
        implementations: &ProtocolImplIndex<'_>,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        let obligations = std::mem::take(&mut self.protocol_obligations);
        let mut proven: HashSet<(usize, ProtocolId, Type)> = HashSet::new();
        let mut visiting: HashSet<(usize, ProtocolId, Type)> = HashSet::new();
        for obligation in obligations {
            self.discharge_protocol_obligation(
                &obligation,
                0,
                module,
                implementations,
                &mut proven,
                &mut visiting,
                syms,
                diags,
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn discharge_protocol_obligation(
        &mut self,
        obligation: &ProtocolObligation,
        depth: usize,
        module: &CoreModule,
        implementations: &ProtocolImplIndex<'_>,
        proven: &mut HashSet<(usize, ProtocolId, Type)>,
        visiting: &mut HashSet<(usize, ProtocolId, Type)>,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> bool {
        const MAX_OBLIGATION_DEPTH: usize = 64;
        let def = &module.defs[obligation.definition];
        let target = self.unifier.finalize(&obligation.target);
        let key = (obligation.definition, obligation.protocol, target.clone());
        if proven.contains(&key) {
            return true;
        }
        let protocol = syms.resolve(module.protocol_defs[obligation.protocol.0 as usize].name);
        let callee = syms.resolve(obligation.callee);
        if depth >= MAX_OBLIGATION_DEPTH || !visiting.insert(key.clone()) {
            let ty = target.format(syms, &self.type_defs);
            diags.push(
                Diagnostic::error(format!(
                    "cyclic or diverging protocol obligation `{protocol}` for type `{ty}` (needed for `{callee}`)"
                ))
                .with_code("E0237")
                .with_span(obligation.span, "cyclic protocol obligation")
                .with_origin(obligation.origin),
            );
            return false;
        }
        let result = (|| {
            let generic = match target {
                Type::GenericParam(index) => {
                    if def.protocol_bounds.contains(&(index, obligation.protocol)) {
                        return true;
                    }
                    def.type_params.get(index as usize).map(|name| syms.resolve(*name))
                }
                _ => None,
            };
            let unresolved = any_type_parameter(&target, &|ty| match ty {
                Type::Var(_) => true,
                Type::GenericParam(index) => *index as usize >= def.type_params.len(),
                _ => false,
            });
            let diagnostic = if unresolved {
                Diagnostic::error(format!(
                    "cannot infer type argument for protocol bound `{protocol}` (needed for `{callee}`)"
                )).with_code("E0236").with_span(obligation.span, "ambiguous protocol bound")
            } else {
                match implementations.select(obligation.protocol, &target, &|_| None) {
                    ProtocolSelection::Unique(implementation, matched_args) => {
                        let sub_obligations: Vec<ProtocolObligation> = implementation
                            .protocol_bounds
                            .iter()
                            .filter_map(|&(param_idx, bound_proto)| {
                                matched_args.get(param_idx as usize).map(|&arg_ty| ProtocolObligation {
                                    definition: obligation.definition,
                                    protocol: bound_proto,
                                    target: arg_ty.clone(),
                                    callee: obligation.callee,
                                    span: obligation.span,
                                    origin: obligation.origin,
                                })
                            })
                            .collect();
                        let mut all_ok = true;
                        for sub in &sub_obligations {
                            if !self.discharge_protocol_obligation(
                                sub,
                                depth + 1,
                                module,
                                implementations,
                                proven,
                                visiting,
                                syms,
                                diags,
                            ) {
                                all_ok = false;
                            }
                        }
                        return all_ok;
                    }
                    ProtocolSelection::Ambiguous => {
                        let ty = target.format(syms, &self.type_defs);
                        Diagnostic::error(format!(
                            "ambiguous implementations of protocol `{protocol}` for type `{ty}` (needed for `{callee}`)"
                        )).with_code("E0232").with_span(obligation.span, "ambiguous protocol implementation")
                    }
                    ProtocolSelection::Missing => match generic {
                        Some(name) => Diagnostic::error(format!(
                            "missing protocol bound `{protocol}` for type parameter `{name}` (needed for `{callee}`)"
                        )).with_code("E0235").with_span(obligation.span, "required by this use"),
                        None => {
                            let ty = target.format(syms, &self.type_defs);
                            Diagnostic::error(format!(
                                "no implementation of protocol `{protocol}` for type `{ty}` (needed for `{callee}`)"
                            )).with_code("E0230").with_span(obligation.span, "unsatisfied protocol bound")
                        }
                    },
                }
            };
            diags.push(diagnostic.with_origin(obligation.origin));
            false
        })();
        visiting.remove(&key);
        if result {
            proven.insert(key);
        }
        result
    }

    fn check_expr(
        &mut self,
        expr: &CoreExpr,
        expected: Option<&Type>,
        is_tail: bool,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypedExpr {
        let span = expr.span;
        let origin = expr.origin;

        let typed = match &expr.kind {
            CoreExprKind::Lit(lit) => self.check_lit(lit, expected, span, origin, syms, diags),
            CoreExprKind::Var { id, name } => {
                let (ty, type_args) = if let Some(scheme) = self.env.get(id).cloned() {
                    self.unifier.instantiate_with_args(&scheme.ty, scheme.params, &scheme.effects)
                } else {
                    (self.unifier.fresh_var(), Vec::new())
                };
                if !type_args.is_empty() {
                    if let Some(bounds) = self.scheme_bounds.get(id) {
                        self.protocol_obligations.extend(bounds.iter().map(|&(param, protocol)| ProtocolObligation {
                            definition: self.active_definition,
                            protocol,
                            target: type_args[param as usize].clone(),
                            callee: *name,
                            span,
                            origin,
                        }));
                    }
                }
                TypedExpr {
                    kind: TypedExprKind::Var {
                        id: *id,
                        name: *name,
                        type_args,
                    },
                    ty,
                    effects: EffectSet::PURE,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::Ann { expr: inner, ty } => {
                let target_ty = self.resolve_type_expr(ty, syms, diags);
                let mut te = self.check_expr(inner, Some(&target_ty), is_tail, syms, diags);
                self.unify(&target_ty, &te.ty, span, origin, syms, diags);
                if matches!(self.unifier.resolve(&target_ty), Type::Fn { .. }) {
                    te.ty = self.unifier.resolve(&target_ty);
                }
                te
            }
            CoreExprKind::Begin(exprs) => {
                if exprs.is_empty() {
                    TypedExpr {
                        kind: TypedExprKind::Lit(TypedLiteral::Unit),
                        ty: Type::Unit,
                        effects: EffectSet::PURE,
                        is_tail,
                        span,
                        origin,
                    }
                } else {
                    let mut out = Vec::with_capacity(exprs.len());
                    let mut eff = EffectSet::PURE;
                    for (i, e) in exprs.iter().enumerate() {
                        let last = i + 1 == exprs.len();
                        let te = self.check_expr(
                            e,
                            if last { expected } else { None },
                            last && is_tail,
                            syms,
                            diags,
                        );
                        eff = eff.union(te.effects);
                        out.push(te);
                    }
                    let ty = out.last().unwrap().ty.clone();
                    TypedExpr {
                        kind: TypedExprKind::Begin(out),
                        ty,
                        effects: eff,
                        is_tail,
                        span,
                        origin,
                    }
                }
            }
            CoreExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let tc = self.check_expr(cond, Some(&Type::Bool), false, syms, diags);
                self.unify(&Type::Bool, &tc.ty, cond.span, cond.origin, syms, diags);
                let context = expected.map(|ty| self.unifier.resolve(ty))
                    .filter(|ty| !matches!(ty, Type::Var(_)));
                let tt = self.check_expr(then_branch, context.as_ref(), is_tail, syms, diags);
                let provisional = self.branch_context(&tt.ty);
                let te = self.check_expr(else_branch, context.as_ref().or(provisional.as_ref()), is_tail, syms, diags);
                if let Some(ref shape) = provisional {
                    self.unify(shape, &te.ty, span, origin, syms, diags);
                }
                let res_ty = self.join_branch_types(&tt.ty, &te.ty);
                let eff = tc.effects.union(tt.effects).union(te.effects);
                TypedExpr {
                    kind: TypedExprKind::If {
                        cond: Box::new(tc),
                        then_branch: Box::new(tt),
                        else_branch: Box::new(te),
                    },
                    ty: res_ty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::Let {
                id,
                name,
                ty,
                init,
                body,
            } => {
                let ann = ty.as_ref().map(|t| self.resolve_type_expr(t, syms, diags));
                // Value restriction: only enter generalization level for syntactic values!
                let can_gen = is_syntactic_value(init);
                let obligation_start = self.protocol_obligations.len();
                if can_gen {
                    self.unifier.enter_level();
                }
                let mut tinit = self.check_expr(init, ann.as_ref(), false, syms, diags);
                if let Some(ref a) = ann {
                    self.unify(a, &tinit.ty, init.span, init.origin, syms, diags);
                }
                let (ty, generic_params) = if can_gen {
                    self.unifier.exit_level();
                    self.keep_obligations_monomorphic(obligation_start);
                    let start = self.next_local_generic;
                    let (gvars, gty) = self.unifier.generalize(&tinit.ty, start);
                    if !gvars.is_empty() {
                        self.resolve_links_expr(&mut tinit);
                        remap_vars_to_generic_expr(&mut tinit, &gvars, start);
                        self.next_local_generic += gvars.len() as u32;
                    }
                    (gty, start..self.next_local_generic)
                } else {
                    (tinit.ty.clone(), 0..0)
                };
                let let_effects = if can_gen {
                    if matches!(init.kind, CoreExprKind::Fn { .. }) {
                        let mut all_vars: HashSet<EffectVarId> = HashSet::new();
                        collect_effect_vars_in_type(&ty, &mut all_vars);
                        let mut own_vars: Vec<EffectVarId> = all_vars
                            .into_iter()
                            .filter(|v| v.0 & 0x8000_0000 == 0 && !self.enclosing_effect_vars.contains(v))
                            .collect();
                        own_vars.sort_unstable();
                        if own_vars.is_empty() {
                            EffectInstantiation::None
                        } else {
                            EffectInstantiation::Only(own_vars)
                        }
                    } else {
                        EffectInstantiation::None
                    }
                } else {
                    EffectInstantiation::None
                };
                self.env.insert(*id, EnvScheme { params: generic_params.clone(), effects: let_effects, ty });
                if matches!(tinit.kind, TypedExprKind::Fn { .. }) && !self.active_scratch_regions.is_empty() {
                    self.checked_fn_regions.insert(*id, self.active_scratch_regions.iter().copied().collect());
                }
                let tainted = self.expr_captured_scratch_regions(&tinit);
                if !tainted.is_empty() {
                    self.scratch_tainted_bindings.insert(*id, tainted);
                }
                let tbody = self.check_expr(body, expected, is_tail, syms, diags);
                let eff = tinit.effects.union(tbody.effects);
                let rty = tbody.ty.clone();
                TypedExpr {
                    kind: TypedExprKind::Let {
                        id: *id,
                        name: *name,
                        generic_params,
                        init: Box::new(tinit),
                        body: Box::new(tbody),
                    },
                    ty: rty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::LetRec { bindings, body } => {
                let mut pre = Vec::with_capacity(bindings.len());
                let mut unannotated_fn = vec![false; bindings.len()];
                let group_eff_var = self.unifier.fresh_effect_var();
                for (i, (bid, _, tann, init)) in bindings.iter().enumerate() {
                    let mut t = self.binding_signature(init, tann.as_ref(), syms, diags);
                    if tann.is_none()
                        && matches!(&init.kind, CoreExprKind::Fn { effects: None, .. })
                        && let Type::Fn { ref mut effects, .. } = t
                    {
                        *effects = EffectRow { concrete: EffectSet::PURE, vars: vec![group_eff_var] };
                        unannotated_fn[i] = true;
                    }
                    self.env.insert(*bid, EnvScheme::mono(t.clone()));
                    pre.push(t);
                }
                let mut uninit_vals: HashSet<BindingId> = bindings
                    .iter()
                    .filter(|(_, _, _, init)| !matches!(init.kind, CoreExprKind::Fn { .. }))
                    .map(|(bid, _, _, _)| *bid)
                    .collect();
                let mut tbindings = Vec::with_capacity(bindings.len());
                let mut eff = EffectSet::PURE;
                let mut group_fn_eff = EffectSet::PURE;
                let mut group_fn_vars: Vec<EffectVarId> = Vec::new();
                self.letrec_eff_vars.insert(group_eff_var);
                for (i, (bid, bname, bty, init)) in bindings.iter().enumerate() {
                    if !matches!(init.kind, CoreExprKind::Fn { .. }) {
                        if let Some((bad_name, bad_span, bad_origin)) = Self::find_eager_uninit_ref(init, &uninit_vals) {
                            diags.push(
                                Diagnostic::error(format!(
                                    "cannot reference uninitialized `letrec` value binding `{}` during initialization",
                                    syms.resolve(bad_name)
                                ))
                                .with_code("E0235")
                                .with_span(bad_span, "uninitialized letrec value binding")
                                .with_origin(bad_origin),
                            );
                        }
                    }
                    let tinit = self.check_expr(init, Some(&pre[i]), false, syms, diags);
                    uninit_vals.remove(bid);
                    self.unify(&pre[i], &tinit.ty, init.span, init.origin, syms, diags);
                    eff = eff.union(tinit.effects);
                    if unannotated_fn[i]
                        && let Type::Fn { ref effects, .. } = self.unifier.resolve(&tinit.ty)
                    {
                        let resolved_row = self.unifier.resolve_effect_row(effects);
                        group_fn_eff = group_fn_eff.union(resolved_row.concrete);
                        for v in resolved_row.vars {
                            if v != group_eff_var && !group_fn_vars.contains(&v) {
                                group_fn_vars.push(v);
                            }
                        }
                    }
                    if matches!(tinit.kind, TypedExprKind::Fn { .. }) && !self.active_scratch_regions.is_empty() {
                        self.checked_fn_regions.insert(*bid, self.active_scratch_regions.iter().copied().collect());
                    }
                    let tainted = self.expr_captured_scratch_regions(&tinit);
                    if !tainted.is_empty() {
                        self.scratch_tainted_bindings.insert(*bid, tainted);
                    }
                    let binding_ty = if bty.is_some() {
                        pre[i].clone()
                    } else {
                        tinit.ty.clone()
                    };
                    tbindings.push((*bid, *bname, binding_ty, tinit));
                }
                self.letrec_eff_vars.remove(&group_eff_var);
                // Any non-`Fn` initializer in this `letrec` that eagerly invoked an unannotated `Fn`
                // sibling (whose effect row carried `group_eff_var` with lower bound PURE at call time)
                // actually performed `group_fn_eff` during `letrec` initialization!
                if group_fn_eff != EffectSet::PURE {
                    for (_, _, _, tinit) in &mut tbindings {
                        if !matches!(tinit.kind, TypedExprKind::Fn { .. })
                            && Self::expr_invokes_effect_var(tinit, group_eff_var, &mut self.unifier)
                        {
                            tinit.effects = tinit.effects.union(group_fn_eff);
                            eff = eff.union(group_fn_eff);
                        }
                    }
                }
                if let Some(err) = self.unifier.add_effect_var_lower(
                    group_eff_var,
                    group_fn_eff,
                    span,
                    syms,
                    &self.type_defs,
                ) {
                    diags.push(err.with_origin(origin));
                }
                // Fixed-point propagate scratch-region taint across mutually recursive LetRec siblings
                // so forward calls like `(letrec ((f (fn () (g))) (g (fn () (scratch-ref s 0)))) f)`
                // cannot escape `with-scratch` undetected.
                loop {
                    let mut changed = false;
                    for (bid, _, _, tinit) in &tbindings {
                        let tainted = self.expr_captured_scratch_regions(tinit);
                        if !tainted.is_empty() {
                            let entry = self.scratch_tainted_bindings.entry(*bid).or_default();
                            let before = entry.len();
                            entry.extend(tainted);
                            if entry.len() > before {
                                changed = true;
                            }
                        }
                    }
                    if !changed {
                        break;
                    }
                }
                // Propagate the exact fixed-point union of sibling body effects (and any enclosing
                // unresolved effect vars) to all unannotated recursive bindings before checking `body`.
                for (i, (bid, _, ty, tinit)) in tbindings.iter_mut().enumerate() {
                    if unannotated_fn[i] {
                        let resolved = self.unifier.resolve(ty);
                        if let Type::Fn { params, arity, rest, ret, .. } = resolved {
                            let exact_row = EffectRow {
                                concrete: group_fn_eff,
                                vars: group_fn_vars.clone(),
                            };
                            let exact_ty = Type::Fn { params, arity, rest, ret, effects: exact_row.clone() };
                            *ty = exact_ty.clone();
                            tinit.ty = exact_ty.clone();
                            if let TypedExprKind::Fn { ref mut effect_row, .. } = tinit.kind {
                                *effect_row = exact_row;
                            }
                            self.env.insert(*bid, EnvScheme::mono(exact_ty));
                        }
                    }
                }
                let tbody = self.check_expr(body, expected, is_tail, syms, diags);
                eff = eff.union(tbody.effects);
                let rty = tbody.ty.clone();
                TypedExpr {
                    kind: TypedExprKind::LetRec {
                        bindings: tbindings,
                        body: Box::new(tbody),
                    },
                    ty: rty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::Fn {
                params,
                destructures,
                optional,
                rest_param,
                keywords,
                ret_ty,
                effects: decl_eff,
                body,
            } => {
                let arity = FnArity {
                    optional: optional.len(),
                    keys: keywords.iter().map(|(name, _)| *name).collect(),
                    nullable_payloads: Vec::new(),
                };
                let fixed_count = params.len() + optional.len() + keywords.len();
                let exp_fn = expected.map(|e| self.unifier.resolve(e));
                let (exp_params, exp_rest, exp_ret) = match exp_fn {
                    Some(Type::Fn {
                        params: ep,
                        arity: ea,
                        rest: erest,
                        ret: er,
                        ..
                    }) if ea == arity && ep.len() == fixed_count && erest.is_some() == rest_param.is_some() =>
                        (Some(ep), erest.map(|b| *b), Some(*er)),
                    _ => (None, None, None),
                };
                let mut tparams = Vec::with_capacity(
                    fixed_count + optional.len() + keywords.len() + usize::from(rest_param.is_some()),
                );
                let mut fixed_tys = Vec::with_capacity(fixed_count);
                let mut prologue = Vec::with_capacity(optional.len() + keywords.len());
                for (i, p) in params.iter().enumerate() {
                    let pty = if let Some(ref ta) = p.ty {
                        let annotation = self.resolve_type_expr(ta, syms, diags);
                        if let Some(ref ep) = exp_params {
                            // A contextual result can depend on a parameter, as in call/cc.
                            self.unify(&ep[i], &annotation, p.span, origin, syms, diags);
                        }
                        annotation
                    } else if let Some(ref ep) = exp_params {
                        ep[i].clone()
                    } else {
                        self.unifier.fresh_var()
                    };
                    self.env.insert(p.id, EnvScheme::mono(pty.clone()));
                    fixed_tys.push(pty.clone());
                    tparams.push(TypedParam {
                        id: p.id,
                        name: p.name,
                        ty: pty,
                        span: p.span,
                    });
                }
                let mut typed_destructures: Vec<(BindingId, SymbolId, Type, TypedPattern, Span)> =
                    Vec::with_capacity(destructures.len());
                let mut destruct_patterns = PatternCheck::default();
                let mut destruct_effects = EffectSet::PURE;
                for (bid, synth_sym, pat, pspan) in destructures {
                    let scrut_ty = self
                        .env
                        .get(bid)
                        .map(|s| s.ty.clone())
                        .unwrap_or_else(|| self.unifier.fresh_var());
                    let before = diags.items().len();
                    let mut param_patterns = PatternCheck::default();
                    let tpat = self.bind_pattern(pat, &scrut_ty, &mut param_patterns, origin, syms, diags);
                    destruct_effects = destruct_effects.union(param_patterns.effects);
                    destruct_patterns.bindings.extend(param_patterns.bindings);
                    if before == diags.items().len() {
                        let resolved = self.unifier.resolve(&scrut_ty);
                        let pending = matches!(resolved, Type::Var(_))
                            || param_patterns
                                .integers
                                .iter()
                                .any(|(_, ty, _)| matches!(self.unifier.resolve(ty), Type::Var(_)))
                            || param_patterns
                                .floats
                                .iter()
                                .any(|ty| matches!(self.unifier.resolve(ty), Type::Var(_)));
                        let arms_ref = [(&tpat, false, *pspan)];
                        if pending {
                            self.pending_matches.push(PendingMatch {
                                ty: resolved,
                                arms: vec![(tpat.clone(), false, *pspan)],
                                integers: param_patterns
                                    .integers
                                    .into_iter()
                                    .map(|(n, ty, span)| (n.clone(), ty, span))
                                    .collect(),
                                span: *pspan,
                                origin,
                            });
                        } else if self.check_pattern_integers(
                            param_patterns.integers.iter().map(|(n, ty, span)| (*n, ty, *span)),
                            origin,
                            diags,
                        ) {
                            crate::matching::check_coverage(
                                &resolved,
                                arms_ref.into_iter(),
                                &mut self.unifier,
                                &self.type_defs,
                                *pspan,
                                origin,
                                syms,
                                diags,
                            );
                        }
                    }
                    typed_destructures.push((*bid, *synth_sym, scrut_ty, tpat, *pspan));
                }
                let mut opt_tys: Vec<Type> = optional
                    .iter()
                    .map(|p| {
                        self.resolve_type_expr(
                            p.param.ty.as_ref().expect("default parameter type"),
                            syms,
                            diags,
                        )
                    })
                    .collect();
                let mut rest_elem_resolved: Option<Type> = rest_param.as_ref().map(|rp| {
                    if let Some(ref ta) = rp.ty {
                        self.resolve_type_expr(ta, syms, diags)
                    } else if let Some(ref er) = exp_rest {
                        er.clone()
                    } else {
                        self.unifier.fresh_var()
                    }
                });
                let mut kw_tys: Vec<Type> = keywords
                    .iter()
                    .map(|(_, p)| {
                        self.resolve_type_expr(
                            p.param.ty.as_ref().expect("default parameter type"),
                            syms,
                            diags,
                        )
                    })
                    .collect();
                let mut target_ret = ret_ty
                    .as_ref()
                    .map(|rt| self.resolve_type_expr(rt, syms, diags))
                    .or(exp_ret);

                let mut decl_row = decl_eff.as_ref().map(|r| r.to_effect_row());
                // Scope `enclosing_effect_vars` strictly to this function's own declared row:
                // outer effect variables MUST NOT leak silently into a `Pure` or unannotated nested closure.
                let saved_eff_vars = std::mem::take(&mut self.enclosing_effect_vars);
                if let Some(ref mut dr) = decl_row {
                    let mut param_eff_vars: HashSet<EffectVarId> = HashSet::new();
                    for ft in &fixed_tys {
                        collect_effect_vars_in_type(ft, &mut param_eff_vars);
                    }
                    for ot in &opt_tys {
                        collect_effect_vars_in_type(ot, &mut param_eff_vars);
                    }
                    if let Some(ref rt) = rest_elem_resolved {
                        collect_effect_vars_in_type(rt, &mut param_eff_vars);
                    }
                    for kt in &kw_tys {
                        collect_effect_vars_in_type(kt, &mut param_eff_vars);
                    }
                    let mut remap: HashMap<EffectVarId, EffectVarId> = HashMap::new();
                    for v in &mut dr.vars {
                        if saved_eff_vars.contains(v) && param_eff_vars.contains(v) {
                            let fresh = EffectVarId(self.next_rigid_effect_var);
                            self.next_rigid_effect_var += 1;
                            remap.insert(*v, fresh);
                            *v = fresh;
                        }
                    }
                    if !remap.is_empty() {
                        for p in &mut tparams {
                            remap_effect_vars_in_type(&mut p.ty, &remap);
                            if let Some(scheme) = self.env.get_mut(&p.id) {
                                remap_effect_vars_in_type(&mut scheme.ty, &remap);
                            }
                        }
                        for &bid in &destruct_patterns.bindings {
                            if let Some(scheme) = self.env.get_mut(&bid) {
                                remap_effect_vars_in_type(&mut scheme.ty, &remap);
                            }
                        }
                        for (_, _, scrut_ty, _, _) in &mut typed_destructures {
                            remap_effect_vars_in_type(scrut_ty, &remap);
                        }
                        for ft in &mut fixed_tys {
                            remap_effect_vars_in_type(ft, &remap);
                        }
                        for ot in &mut opt_tys {
                            remap_effect_vars_in_type(ot, &remap);
                        }
                        if let Some(ref mut rt) = rest_elem_resolved {
                            remap_effect_vars_in_type(rt, &remap);
                        }
                        for kt in &mut kw_tys {
                            remap_effect_vars_in_type(kt, &remap);
                        }
                        if let Some(ref mut tr) = target_ret {
                            remap_effect_vars_in_type(tr, &remap);
                        }
                    }
                    for &v in &dr.vars {
                        if !self.enclosing_effect_vars.contains(&v) {
                            self.enclosing_effect_vars.push(v);
                        }
                    }
                }
                for (param, ty) in optional.iter().zip(opt_tys) {
                    let (ty, binding) = self.check_default_param_with_ty(param, ty, &mut tparams, syms, diags);
                    fixed_tys.push(ty);
                    prologue.push(binding);
                }
                let mut rest_elem_ty: Option<Box<Type>> = None;
                if let (Some(rp), Some(elem_ty)) = (rest_param.as_ref(), rest_elem_resolved) {
                    let buf_ty = Type::Buffer(Box::new(elem_ty.clone()));
                    self.env.insert(rp.id, EnvScheme::mono(buf_ty.clone()));
                    tparams.push(TypedParam {
                        id: rp.id,
                        name: rp.name,
                        ty: buf_ty,
                        span: rp.span,
                    });
                    rest_elem_ty = Some(Box::new(elem_ty));
                }
                for ((_, param), ty) in keywords.iter().zip(kw_tys) {
                    let (ty, binding) = self.check_default_param_with_ty(param, ty, &mut tparams, syms, diags);
                    fixed_tys.push(ty);
                    prologue.push(binding);
                }
                // Function body is in tail position!
                let mut tbody = self.check_expr(body, target_ret.as_ref(), true, syms, diags);
                self.enclosing_effect_vars = saved_eff_vars;
                for binding in destruct_patterns.bindings {
                    self.env.remove(&binding);
                }
                if let Some(ref tr) = target_ret {
                    self.unify(tr, &tbody.ty, body.span, body.origin, syms, diags);
                }
                for (id, name, init) in prologue.into_iter().rev() {
                    tbody = typed_local_let(id, name, init, tbody);
                }
                for (bid, synth_sym, scrut_ty, tpat, pspan) in typed_destructures.into_iter().rev() {
                    let eff = tbody.effects.union(destruct_effects);
                    let rty = tbody.ty.clone();
                    tbody = TypedExpr {
                        kind: TypedExprKind::Match {
                            scrutinee: Box::new(typed_local_ref(bid, synth_sym, scrut_ty, pspan, origin)),
                            arms: vec![TypedMatchArm {
                                pattern: tpat,
                                guard: None,
                                body: tbody,
                            }],
                        },
                        ty: rty,
                        effects: eff,
                        is_tail: true,
                        span: pspan,
                        origin,
                    };
                }
                let mut declared_bound_to_record: Option<EffectSet> = None;
                if let Some(ref dr) = decl_row {
                    if !tbody.effects.is_subeffect_of(dr.concrete) {
                        diags.push(
                            Diagnostic::error(format!(
                                "function body has effects `{}`, exceeding declared `{}`",
                                tbody.effects, dr.concrete
                            ))
                            .with_code("E0220")
                            .with_span(span, "")
                            .with_origin(origin),
                        );
                    } else {
                        declared_bound_to_record = Some(dr.concrete);
                    }
                }
                let fn_row = decl_row.unwrap_or_else(|| {
                    let mut vars = Vec::new();
                    Self::collect_expr_unify_eff_vars(&tbody, &mut self.unifier, &mut vars);
                    EffectRow { concrete: tbody.effects, vars }
                });
                // A checked return annotation is the public type, even when the
                // body supplies a callable with a narrower effect bound.
                let final_ret_ty = target_ret
                    .filter(|ty| !matches!(self.unifier.resolve(ty), Type::Var(_)))
                    .unwrap_or_else(|| tbody.ty.clone());
                let fn_ty = Type::Fn {
                    params: fixed_tys,
                    arity,
                    rest: rest_elem_ty,
                    ret: Box::new(final_ret_ty.clone()),
                    effects: fn_row.clone(),
                };
                let boxed_body = Box::new(tbody);
                if let Some(decl_concrete) = declared_bound_to_record {
                    let body_ptr = boxed_body.as_ref() as *const TypedExpr as usize;
                    self.declared_fn_effects.insert(body_ptr, decl_concrete);
                    if span != Span::DUMMY {
                        self.declared_local_fn_effects.insert(span, decl_concrete);
                    }
                }
                TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: tparams,
                        ret_ty: final_ret_ty,
                        effect_row: fn_row,
                        body: boxed_body,
                    },
                    ty: fn_ty,
                    effects: EffectSet::ALLOC, // closure creation
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::App { callee, args, keywords } => {
                let tcallee = self.check_callee(callee, span, syms, diags);
                let callee_ty = self.unifier.resolve(&tcallee.ty);
                let mut eval_order = Vec::new();
                let (tcallee, targs, ret_ty, call_eff, callee_may_escape_arg) = match callee_ty {
                    Type::Fn { params, arity, rest, ret, effects } => {
                        let positional = params.len() - arity.keys.len();
                        let required = positional - arity.optional;
                        if args.len() < required || (rest.is_none() && args.len() > positional) {
                            let count = if rest.is_some() {
                                format!("at least {required}")
                            } else if required == positional {
                                required.to_string()
                            } else {
                                format!("{required} to {positional}")
                            };
                            diags.push(Diagnostic::error(format!(
                                "wrong number of arguments: expected {count}, found {}", args.len(),
                            )).with_code("E0202").with_span(span, "").with_origin(origin));
                        }
                        // Keyword slots may be permuted. Bind operands before reordering so
                        // the callee and every supplied argument are evaluated in source order.
                        let ordered = !keywords.is_empty();
                        let tcallee = if ordered && !matches!(tcallee.kind, TypedExprKind::Var { .. }) {
                            self.bind_call_operand(tcallee, &mut eval_order)
                        } else {
                            tcallee
                        };
                        let capacity = required + 2 * (arity.optional + arity.keys.len()) + usize::from(rest.is_some());
                        let mut targs = Vec::with_capacity(capacity);
                        let mut rest_args = Vec::new();
                        for (i, arg) in args.iter().enumerate() {
                            let expected = params.get(i).filter(|_| i < positional).or(rest.as_deref());
                            let mut arg = self.check_expr(arg, expected, false, syms, diags);
                            if ordered {
                                arg = self.bind_call_operand(arg, &mut eval_order);
                            }
                            if i < required {
                                targs.push(arg);
                            } else if i < positional {
                                push_default_arg(&mut targs, Some(arg), &params[i], span, origin);
                            } else if rest.is_some() {
                                rest_args.push(arg);
                            }
                        }
                        for ty in &params[args.len().clamp(required, positional)..positional] {
                            push_default_arg(&mut targs, None, ty, span, origin);
                        }
                        let label_slots: HashMap<_, _> = if ordered {
                            arity.keys.iter().enumerate().map(|(i, &key)| (key, i)).collect()
                        } else {
                            HashMap::new()
                        };
                        let mut keys = if ordered { vec![None; arity.keys.len()] } else { Vec::new() };
                        for (key, value) in keywords {
                            let slot = label_slots.get(key).copied();
                            let value = self.check_expr(value, slot.map(|i| &params[positional + i]), false, syms, diags);
                            match slot {
                                Some(i) if keys[i].is_none() => {
                                    keys[i] = Some(self.bind_call_operand(value, &mut eval_order));
                                }
                                _ => {
                                    let reason = if slot.is_some() { "duplicate" } else { "unknown" };
                                    diags.push(Diagnostic::error(format!(
                                        "{reason} keyword argument `{}`", syms.resolve(*key),
                                    )).with_code("E0202").with_span(value.span, "").with_origin(value.origin));
                                }
                            }
                        }
                        // Check callee's own concrete/rigid effects (and unresolved LetRec sibling vars)
                        // before unifying callback effects, and also incorporate resolved post-unification
                        // effects so effect-polymorphic HOFs cannot smuggle a `Write`/`Capture`/`Io`/`Suspend`
                        // or sibling `Raise` callback that escapes a scratch-capturing argument.
                        let own_escaping = effects.concrete.contains(Effect::Write)
                            || effects.concrete.contains(Effect::Raise)
                            || effects.concrete.contains(Effect::Capture)
                            || effects.concrete.contains(Effect::Io)
                            || effects.concrete.contains(Effect::Suspend)
                            || effects.vars.iter().any(|v| (v.0 & (1 << 31)) == 0 || self.letrec_eff_vars.contains(v));
                        // Resolve effect row AFTER checking args so callback effect vars are bound!
                        let resolved_eff = self.unifier.resolve_effect_row(&effects);
                        let has_foreign_rigid = resolved_eff.vars.iter().any(|v| {
                            (v.0 & (1 << 31)) == 0 && !self.enclosing_effect_vars.contains(v)
                        });
                        let mut call_eff = if has_foreign_rigid {
                            EffectSet::TOP
                        } else {
                            resolved_eff.concrete
                        };
                        let resolved_escaping = own_escaping
                            || call_eff.contains(Effect::Write)
                            || call_eff.contains(Effect::Capture)
                            || call_eff.contains(Effect::Io)
                            || call_eff.contains(Effect::Suspend)
                            || resolved_eff.vars.iter().any(|v| (v.0 & (1 << 31)) == 0 || self.letrec_eff_vars.contains(v));
                        if let Some(elem) = rest {
                            targs.push(self.pack_rest_args(rest_args.into_iter(), elem, span, origin));
                            call_eff = call_eff.union(EffectSet::ALLOC);
                        }
                        let mut keys = keys.into_iter();
                        for ty in &params[positional..] {
                            push_default_arg(&mut targs, keys.next().flatten(), ty, span, origin);
                        }
                        (tcallee, targs, *ret, call_eff, resolved_escaping)
                    }
                    other => {
                        for (_, arg) in keywords {
                            diags.error("keyword arguments require a known callable keyword signature", arg.span);
                            self.check_expr(arg, None, false, syms, diags);
                        }
                        if other == Type::Never {
                            let targs = args.iter().map(|a| self.check_expr(a, None, false, syms, diags)).collect();
                            (tcallee, targs, Type::Never, EffectSet::PURE, true)
                        } else if let Type::Continuation(val_ty) = other {
                            if args.len() != 1 {
                                diags.error("continuation invocation expects 1 argument", span);
                            }
                            let targs = args.iter().map(|a| self.check_expr(a, Some(&val_ty), false, syms, diags)).collect();
                            (tcallee, targs, Type::Never, EffectSet::CAPTURE, true)
                        } else {
                            let targs: Vec<_> = args.iter().map(|a| self.check_expr(a, None, false, syms, diags)).collect();
                            let r = self.unifier.fresh_var();
                            let fn_t = Type::Fn {
                                params: targs.iter().map(|a| a.ty.clone()).collect(),
                                arity: FnArity::default(),
                                rest: None,
                                ret: Box::new(r.clone()),
                                effects: EffectRow::concrete(EffectSet::TOP),
                            };
                            self.unify(&other, &fn_t, callee.span, callee.origin, syms, diags);
                            (tcallee, targs, r, EffectSet::TOP, true)
                        }
                    }
                };
                if !self.active_scratch_regions.is_empty() {
                    if callee_may_escape_arg {
                        self.check_scratch_closure_invocation(&tcallee, diags);
                    }
                    let arg_raises: Vec<bool> = targs
                        .iter()
                        .map(|a| match self.unifier.resolve(&a.ty) {
                            Type::Fn { effects, .. } => {
                                self.unifier.resolve_effect_row(&effects).concrete.contains(Effect::Raise)
                            }
                            _ => false,
                        })
                        .collect();
                    for (idx, arg) in targs.iter().enumerate() {
                        let other_arg_raises = arg_raises.iter().enumerate().any(|(j, &r)| j != idx && r);
                        if !(callee_may_escape_arg || other_arg_raises) {
                            continue;
                        }
                        if self.type_can_hide_scratch_closure(&arg.ty, &mut HashSet::new()) {
                            let captured = self.expr_captured_scratch_regions(arg);
                            if captured.iter().any(|r| self.active_scratch_regions.contains(r)) {
                                diags.push(
                                    Diagnostic::error(
                                        "cannot pass a closure or value capturing a `with-scratch` slice to an effectful function that may escape it",
                                    )
                                    .with_code("E0210")
                                    .with_span(arg.span, "scratch-capturing value passed to escaping callee")
                                    .with_origin(arg.origin),
                                );
                            }
                        }
                    }
                }
                let effects = targs.iter().fold(tcallee.effects.union(call_eff), |eff, arg| eff.union(arg.effects));
                let mut call = TypedExpr {
                    kind: TypedExprKind::App { callee: Box::new(tcallee), args: targs },
                    ty: ret_ty,
                    effects,
                    is_tail,
                    span,
                    origin,
                };
                for (id, init) in eval_order.into_iter().rev() {
                    call = typed_local_let(id, SymbolId(0), init, call);
                }
                call
            }
            CoreExprKind::Intrinsic {
                op,
                type_args,
                args,
            } => self.check_intrinsic(*op, type_args, args, expected, is_tail, span, origin, syms, diags),
            CoreExprKind::MakeRecord { type_id, fields } => {
                let td = self.type_defs[type_id.0 as usize].clone();
                let TypeDefKind::Record(rec) = td.kind.effective() else {
                    diags.error("type is not a record", span);
                    return self.unit_expr(span, origin, is_tail);
                };
                let targs: Vec<Type> = (0..td.type_params.len())
                    .map(|_| self.unifier.fresh_var())
                    .collect();
                if fields.len() != rec.fields.len() {
                    diags.error(
                        format!(
                            "record `{}` expects {} fields, got {}",
                            syms.resolve(td.name),
                            rec.fields.len(),
                            fields.len()
                        ),
                        span,
                    );
                }
                let mut tfields = Vec::with_capacity(fields.len());
                let mut eff = EffectSet::ALLOC;
                for (i, f) in fields.iter().enumerate() {
                    let fty = rec
                        .fields
                        .get(i)
                        .map(|fd| Unifier::subst_generic(&fd.ty, &targs));
                    let tf = self.check_expr(f, fty.as_ref(), false, syms, diags);
                    if let Some(ref ft) = fty {
                        self.unify(ft, &tf.ty, f.span, f.origin, syms, diags);
                    }
                    eff = eff.union(tf.effects);
                    tfields.push(tf);
                }
                TypedExpr {
                    kind: TypedExprKind::MakeRecord {
                        type_id: *type_id,
                        type_args: targs.clone(),
                        fields: tfields,
                    },
                    ty: Type::Named {
                        def: *type_id,
                        args: targs,
                    },
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::FieldGet {
                target,
                type_id,
                field_idx,
            } => {
                let td = self.type_defs[type_id.0 as usize].clone();
                let targs: Vec<Type> = (0..td.type_params.len())
                    .map(|_| self.unifier.fresh_var())
                    .collect();
                let exp_rec = Type::Named {
                    def: *type_id,
                    args: targs.clone(),
                };
                let tt = self.check_expr(target, Some(&exp_rec), false, syms, diags);
                self.unify(&exp_rec, &tt.ty, target.span, target.origin, syms, diags);
                let (fty, is_mut) = match td.kind.effective() {
                    TypeDefKind::Record(rec) => {
                        let fd = &rec.fields[*field_idx];
                        (Unifier::subst_generic(&fd.ty, &targs), fd.mutable)
                    }
                    _ => (Type::Any, false),
                };
                let eff = if is_mut {
                    tt.effects.union(EffectSet::READ)
                } else {
                    tt.effects
                };
                TypedExpr {
                    kind: TypedExprKind::FieldGet {
                        target: Box::new(tt),
                        type_id: *type_id,
                        field_idx: *field_idx,
                    },
                    ty: fty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::FieldSet {
                target,
                type_id,
                field_idx,
                value,
            } => {
                let td = self.type_defs[type_id.0 as usize].clone();
                let targs: Vec<Type> = (0..td.type_params.len())
                    .map(|_| self.unifier.fresh_var())
                    .collect();
                let exp_rec = Type::Named {
                    def: *type_id,
                    args: targs.clone(),
                };
                let tt = self.check_expr(target, Some(&exp_rec), false, syms, diags);
                self.unify(&exp_rec, &tt.ty, target.span, target.origin, syms, diags);
                let fty = match td.kind.effective() {
                    TypeDefKind::Record(rec) => {
                        let fd = &rec.fields[*field_idx];
                        if !fd.mutable {
                            diags.error("cannot mutate immutable record field", span);
                        }
                        Unifier::subst_generic(&fd.ty, &targs)
                    }
                    _ => Type::Any,
                };
                let tv = self.check_expr(value, Some(&fty), false, syms, diags);
                self.unify(&fty, &tv.ty, value.span, value.origin, syms, diags);
                if !self.expr_captured_scratch_regions(&tv).is_empty() {
                    diags.push(
                        Diagnostic::error("cannot store a scratch slice inside a mutable record field")
                            .with_code("E0210")
                            .with_span(value.span, "")
                            .with_origin(value.origin),
                    );
                }
                let eff = tt.effects.union(tv.effects).union(EffectSet::WRITE);
                TypedExpr {
                    kind: TypedExprKind::FieldSet {
                        target: Box::new(tt),
                        type_id: *type_id,
                        field_idx: *field_idx,
                        value: Box::new(tv),
                    },
                    ty: Type::Unit,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::MakeVariant {
                type_id,
                tag,
                fields,
            } => {
                let td = self.type_defs[type_id.0 as usize].clone();
                let targs: Vec<Type> = (0..td.type_params.len())
                    .map(|_| self.unifier.fresh_var())
                    .collect();
                let vfields = match td.kind.effective() {
                    TypeDefKind::Sum(s) => s
                        .variants
                        .iter()
                        .find(|v| v.tag == *tag)
                        .map(|v| v.fields.clone())
                        .unwrap_or_default(),
                    _ => vec![],
                };
                if fields.len() != vfields.len() {
                    diags.error(
                        format!(
                            "variant constructor expects {} arguments, got {}",
                            vfields.len(),
                            fields.len()
                        ),
                        span,
                    );
                }
                let mut tfields = Vec::with_capacity(fields.len());
                let mut eff = EffectSet::ALLOC;
                for (i, f) in fields.iter().enumerate() {
                    let fty = vfields.get(i).map(|ft| Unifier::subst_generic(ft, &targs));
                    let tf = self.check_expr(f, fty.as_ref(), false, syms, diags);
                    if let Some(ref ft) = fty {
                        self.unify(ft, &tf.ty, f.span, f.origin, syms, diags);
                    }
                    eff = eff.union(tf.effects);
                    tfields.push(tf);
                }
                TypedExpr {
                    kind: TypedExprKind::MakeVariant {
                        type_id: *type_id,
                        type_args: targs.clone(),
                        tag: *tag,
                        fields: tfields,
                    },
                    ty: Type::Named {
                        def: *type_id,
                        args: targs,
                    },
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::Match { scrutinee, arms } => {
                let tscrut = self.check_expr(scrutinee, None, false, syms, diags);
                let scrut_ty = &tscrut.ty;
                let context = expected.map(|ty| self.unifier.resolve(ty))
                    .filter(|ty| !matches!(ty, Type::Var(_)));
                let mut res_ty = Type::Never;
                let mut tarms = Vec::with_capacity(arms.len());
                let mut eff = tscrut.effects;
                let mut patterns = PatternCheck::default();
                let mut valid = true;

                let scrut_taint = self.expr_captured_scratch_regions(&tscrut);
                for arm in arms {
                    let before = diags.items().len();
                    let pattern = self.bind_pattern(&arm.pattern, scrut_ty, &mut patterns, origin, syms, diags);
                    valid &= before == diags.items().len();
                    if !scrut_taint.is_empty() {
                        for &binding in &patterns.bindings {
                            self.scratch_tainted_bindings
                                .entry(binding)
                                .or_default()
                                .extend(scrut_taint.iter().copied());
                        }
                    }
                    let guard = arm.guard.as_ref().map(|guard| {
                        let checked = self.check_expr(guard, Some(&Type::Bool), false, syms, diags);
                        eff = eff.union(checked.effects);
                        checked
                    });
                    let provisional = self.branch_context(&res_ty);
                    let tbody = self.check_expr(&arm.body, context.as_ref().or(provisional.as_ref()), is_tail, syms, diags);
                    if let Some(ref shape) = provisional {
                        self.unify(shape, &tbody.ty, arm.span, origin, syms, diags);
                    }
                    res_ty = self.join_branch_types(&res_ty, &tbody.ty);
                    eff = eff.union(tbody.effects);
                    tarms.push(TypedMatchArm { pattern, guard, body: tbody });
                    for binding in patterns.bindings.drain(..) {
                        self.env.remove(&binding);
                    }
                }

                if valid {
                    let ty = self.unifier.resolve(scrut_ty);
                    let mut pending = matches!(ty, Type::Var(_));
                    for (_, ty, _) in &patterns.integers {
                        match self.unifier.resolve(ty) {
                            Type::Var(_) => {
                                pending = true;
                                // The surrounding context may still choose allocating BigInt.
                                patterns.effects = patterns.effects.union(EffectSet::ALLOC);
                            }
                            Type::BigInt => patterns.effects = patterns.effects.union(EffectSet::ALLOC),
                            _ => {}
                        }
                    }
                    pending |= patterns.floats.iter().any(|ty| matches!(self.unifier.resolve(ty), Type::Var(_)));
                    let rows = arms.iter().zip(&tarms)
                        .map(|(source, arm)| (&arm.pattern, arm.guard.is_some(), source.span));
                    if pending {
                        self.pending_matches.push(PendingMatch {
                            ty,
                            arms: rows.map(|(p, guard, span)| (p.clone(), guard, span)).collect(),
                            integers: patterns.integers.into_iter().map(|(n, ty, span)| (n.clone(), ty, span)).collect(),
                            span,
                            origin,
                        });
                    } else if self.check_pattern_integers(
                        patterns.integers.iter().map(|(n, ty, span)| (*n, ty, *span)), origin, diags,
                    ) {
                        crate::matching::check_coverage(
                            &ty, rows, &mut self.unifier, &self.type_defs, span, origin, syms, diags,
                        );
                    }
                }

                TypedExpr {
                    kind: TypedExprKind::Match {
                        scrutinee: Box::new(tscrut),
                        arms: tarms,
                    },
                    ty: res_ty,
                    effects: eff.union(patterns.effects),
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::Raise(val) => {
                let tv = self.check_expr(val, None, false, syms, diags);
                if !self.expr_captured_scratch_regions(&tv).is_empty() {
                    diags.push(
                        Diagnostic::error("cannot raise a scratch slice across exception boundaries")
                            .with_code("E0210")
                            .with_span(val.span, "")
                            .with_origin(val.origin),
                    );
                }
                let eff = tv.effects.union(EffectSet::RAISE);
                TypedExpr {
                    kind: TypedExprKind::Raise(Box::new(tv)),
                    ty: Type::Never,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            CoreExprKind::Try {
                body,
                err_id,
                err_name,
                err_ty,
                handler,
            } => {
                // Outstanding exception handler prevents tail call inside `body`! (Section 2)
                let context = expected.map(|ty| self.unifier.resolve(ty))
                    .filter(|ty| !matches!(ty, Type::Var(_)));
                let tbody = self.check_expr(body, context.as_ref(), false, syms, diags);
                let ety = err_ty
                    .as_ref()
                    .map(|t| self.resolve_type_expr(t, syms, diags))
                    .unwrap_or(Type::Any);
                self.env.insert(*err_id, EnvScheme::mono(ety.clone()));
                let provisional = self.branch_context(&tbody.ty);
                let thandler = self.check_expr(handler, context.as_ref().or(provisional.as_ref()), is_tail, syms, diags);
                if let Some(ref shape) = provisional {
                    self.unify(shape, &thandler.ty, span, origin, syms, diags);
                }
                let body_effects = if ety == Type::Any {
                    tbody.effects.without(EffectSet::RAISE)
                } else {
                    tbody.effects
                };
                let eff = body_effects.union(thandler.effects);
                let rty = self.join_branch_types(&tbody.ty, &thandler.ty);
                TypedExpr {
                    kind: TypedExprKind::Try {
                        body: Box::new(tbody),
                        err_id: *err_id,
                        err_name: *err_name,
                        err_ty: ety,
                        handler: Box::new(thandler),
                    },
                    ty: rty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::WithDelimiter { body } => {
                // Active delimiter frame -> body is NOT in tail position relative to caller
                let tbody = self.check_expr(body, expected, false, syms, diags);
                let rty = tbody.ty.clone();
                let eff = tbody.effects.without(EffectSet::CAPTURE);
                TypedExpr {
                    kind: TypedExprKind::WithDelimiter {
                        body: Box::new(tbody),
                    },
                    ty: rty,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            CoreExprKind::CallCC { func } => {
                let res_ty = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                let recv_eff_var = self.unifier.fresh_effect_var();
                let exp_fn = Type::Fn {
                    params: vec![Type::Continuation(Box::new(res_ty.clone()))],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(res_ty.clone()),
                    effects: EffectRow { concrete: EffectSet::PURE, vars: vec![recv_eff_var] },
                };
                let tfn = self.check_expr(func, Some(&exp_fn), false, syms, diags);
                self.unify(&exp_fn, &tfn.ty, func.span, func.origin, syms, diags);
                if !self.active_scratch_regions.is_empty() {
                    self.check_scratch_closure_invocation(&tfn, diags);
                }
                let recv_body_eff = match self.unifier.resolve(&tfn.ty) {
                    Type::Fn { effects, .. } => {
                        let resolved = self.unifier.resolve_effect_row(&effects);
                        let has_foreign_rigid = resolved.vars.iter().any(|v| {
                            (v.0 & (1 << 31)) == 0 && !self.enclosing_effect_vars.contains(v)
                        });
                        if has_foreign_rigid { EffectSet::TOP } else { resolved.concrete }
                    }
                    _ => EffectSet::TOP,
                };
                let eff = tfn.effects.union(recv_body_eff).union(EffectSet::CAPTURE).union(EffectSet::ALLOC);
                TypedExpr {
                    kind: TypedExprKind::CallCC {
                        func: Box::new(tfn),
                    },
                    ty: res_ty,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            CoreExprKind::WithExtent {
                enter,
                body,
                exit,
                protected,
            } => {
                let unit_thunk = |u: &mut Unifier| Type::Fn {
                    params: vec![],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Unit),
                    effects: EffectRow { concrete: EffectSet::PURE, vars: vec![u.fresh_effect_var()] },
                };
                let exp_enter = unit_thunk(&mut self.unifier);
                let res_ty = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                let exp_body = Type::Fn {
                    params: vec![],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(res_ty.clone()),
                    effects: EffectRow { concrete: EffectSet::PURE, vars: vec![self.unifier.fresh_effect_var()] },
                };
                let exp_exit = unit_thunk(&mut self.unifier);

                let tenter = self.check_expr(enter, Some(&exp_enter), false, syms, diags);
                let tbody = self.check_expr(body, Some(&exp_body), false, syms, diags);
                let texit = self.check_expr(exit, Some(&exp_exit), false, syms, diags);

                self.unify(&exp_enter, &tenter.ty, enter.span, enter.origin, syms, diags);
                self.unify(&exp_body, &tbody.ty, body.span, body.origin, syms, diags);
                self.unify(&exp_exit, &texit.ty, exit.span, exit.origin, syms, diags);
                if !self.active_scratch_regions.is_empty() {
                    self.check_scratch_closure_invocation(&tenter, diags);
                    self.check_scratch_closure_invocation(&tbody, diags);
                    self.check_scratch_closure_invocation(&texit, diags);
                }

                // Defer dynamic extent hook effect validation until after full constraint solving,
                // while propagating currently-known hook effects immediately.
                let hook_eff = |unifier: &mut Unifier, hook: &TypedExpr| -> EffectSet {
                    if let Type::Fn { effects, .. } = unifier.resolve(&hook.ty) {
                        unifier.resolve_effect_row(&effects).concrete
                    } else {
                        EffectSet::PURE
                    }
                };
                self.pending_extent_hooks.push((tenter.ty.clone(), enter.span, origin, "enter"));
                self.pending_extent_hooks.push((texit.ty.clone(), exit.span, origin, "exit"));
                let enter_body_eff = hook_eff(&mut self.unifier, &tenter);
                let exit_body_eff = hook_eff(&mut self.unifier, &texit);
                let body_fn_eff = match self.unifier.resolve(&tbody.ty) {
                    Type::Fn { effects, .. } => {
                        let resolved = self.unifier.resolve_effect_row(&effects);
                        let has_foreign_rigid = resolved.vars.iter().any(|v| {
                            (v.0 & (1 << 31)) == 0 && !self.enclosing_effect_vars.contains(v)
                        });
                        if has_foreign_rigid { EffectSet::TOP } else { resolved.concrete }
                    }
                    _ => EffectSet::TOP,
                };

                let final_res_ty = match self.unifier.resolve(&tbody.ty) {
                    Type::Fn { ret, .. } => *ret,
                    _ => res_ty,
                };
                let eff = tenter
                    .effects
                    .union(tbody.effects)
                    .union(texit.effects)
                    .union(enter_body_eff)
                    .union(body_fn_eff)
                    .union(exit_body_eff)
                    .union(EffectSet::WRITE);
                TypedExpr {
                    kind: TypedExprKind::WithExtent {
                        enter: Box::new(tenter),
                        body: Box::new(tbody),
                        exit: Box::new(texit),
                        protected: *protected,
                    },
                    ty: final_res_ty,
                    effects: eff,
                    is_tail: false, // Exit hook must run!
                    span,
                    origin,
                }
            }
            CoreExprKind::WithScratch {
                region,
                buf_id,
                buf_name,
                elem_ty,
                len,
                body,
            } => {
                let ety = self.resolve_type_expr(elem_ty, syms, diags);
                if !ety.is_scalar() {
                    diags.push(
                        Diagnostic::error(format!(
                            "`with-scratch` requires a pointer-free scalar element type, found `{}`",
                            ety.format(syms, &self.type_defs)
                        ))
                        .with_code("E0211")
                        .with_span(span, "")
                        .with_origin(origin),
                    );
                }
                let tlen = self.check_expr(len, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                self.unify(
                    &Type::Int(IntWidth::USize),
                    &tlen.ty,
                    len.span,
                    len.origin,
                    syms,
                    diags,
                );
                let slice_ty = Type::ScratchSlice {
                    region: *region,
                    elem: Box::new(ety.clone()),
                };
                self.env.insert(*buf_id, EnvScheme::mono(slice_ty));
                // Protected extent -> body NOT in tail position
                self.active_scratch_regions.push(*region);
                let tbody = self.check_expr(body, expected, false, syms, diags);
                self.active_scratch_regions.pop();
                if tbody.effects.contains(Effect::Suspend) {
                    diags.push(
                        Diagnostic::error("`with-scratch` body cannot suspend (`Suspend` effect is forbidden inside stack-scoped scratch regions)")
                            .with_code("E0222")
                            .with_span(body.span, "suspend effect inside `with-scratch`")
                            .with_origin(origin),
                    );
                }
                let final_ret = tbody.ty.clone();
                // Escape check (Section 8): scratch region MUST NOT escape in return type
                // or via a returned closure/struct/let-bound closure capturing the scratch buffer!
                let mut ret_regions = self.expr_captured_scratch_regions(&tbody);
                self.type_collect_scratch_regions(&final_ret, &mut ret_regions, &mut HashSet::new());
                if ret_regions.contains(region) {
                    self.reported_escaped_regions.insert(*region);
                    diags.push(
                        Diagnostic::error(format!(
                            "scratch slice from region `{region}` cannot escape `with-scratch` scope"
                        ))
                        .with_code("E0210")
                        .with_span(body.span, "escaped scratch view returned here")
                        .with_origin(origin),
                    );
                }
                let eff = tlen
                    .effects
                    .union(tbody.effects)
                    .union(EffectSet::ALLOC)
                    .union(EffectSet::RAISE);
                TypedExpr {
                    kind: TypedExprKind::WithScratch {
                        region: *region,
                        buf_id: *buf_id,
                        buf_name: *buf_name,
                        elem_ty: ety,
                        len: Box::new(tlen),
                        body: Box::new(tbody),
                    },
                    ty: final_ret,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            CoreExprKind::WithTaskScope {
                scope_id,
                scope_name,
                body,
            } => {
                self.env.insert(*scope_id, EnvScheme::mono(Type::TaskScope));
                let tbody = self.check_expr(body, expected, false, syms, diags);
                let rty = tbody.ty.clone();
                self.env.remove(scope_id);
                let eff = tbody.effects
                    .union(Intrinsic::ScopeEnter.effect())
                    .union(Intrinsic::ScopeExitNormal.effect());
                TypedExpr {
                    kind: TypedExprKind::WithTaskScope {
                        scope_id: *scope_id,
                        scope_name: *scope_name,
                        body: Box::new(tbody),
                    },
                    ty: rty,
                    effects: eff,
                    is_tail: false,
                    span,
                    origin,
                }
            }
            CoreExprKind::Vau {
                syntax_params,
                env_param,
                ret_ty,
                body,
            } => {
                for &(pid, _) in syntax_params {
                    self.env.insert(pid, EnvScheme::mono(Type::Syntax));
                }
                self.env.insert(env_param.0, EnvScheme::mono(Type::Environment));
                let rty = ret_ty
                    .as_ref()
                    .map(|t| self.resolve_type_expr(t, syms, diags))
                    .unwrap_or(Type::Any);
                let saved_eff_vars = std::mem::take(&mut self.enclosing_effect_vars);
                let tbody = self.check_expr(body, Some(&rty), true, syms, diags);
                self.enclosing_effect_vars = saved_eff_vars;
                self.unify(&rty, &tbody.ty, body.span, body.origin, syms, diags);
                if tbody.effects.contains(Effect::Capture) || tbody.effects.contains(Effect::Suspend) {
                    diags.push(
                        Diagnostic::error("operative body cannot have Capture or Suspend effects")
                            .with_code("E0220")
                            .with_span(body.span, "Capture/Suspend not allowed inside `vau`")
                            .with_origin(body.origin),
                    );
                }
                TypedExpr {
                    kind: TypedExprKind::Vau {
                        syntax_params: syntax_params.clone(),
                        env_param: *env_param,
                        ret_ty: rty,
                        body: Box::new(tbody),
                    },
                    ty: Type::Operative,
                    effects: EffectSet::ALLOC,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::Operate {
                operative,
                env,
                operands,
            } => {
                let top = self.check_expr(operative, Some(&Type::Operative), false, syms, diags);
                self.unify(&Type::Operative, &top.ty, operative.span, operative.origin, syms, diags);
                let tenv = self.check_expr(env, Some(&Type::Environment), false, syms, diags);
                self.unify(&Type::Environment, &tenv.ty, env.span, env.origin, syms, diags);
                let eff = EffectSet::TOP
                    .without(EffectSet::CAPTURE)
                    .without(EffectSet::SUSPEND)
                    .union(top.effects)
                    .union(tenv.effects);
                TypedExpr {
                    kind: TypedExprKind::Operate {
                        operative: Box::new(top),
                        env: Box::new(tenv),
                        operands: operands.clone(),
                    },
                    ty: Type::Any,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::CaptureEnv { bindings } => {
                let mut typed_b = Vec::with_capacity(bindings.len());
                for &(bid, source_id, sym) in bindings {
                    let scheme = self.env.get(&bid).cloned();
                    let is_poly = scheme.as_ref().is_some_and(|s| !s.params.is_empty())
                        || self.scheme_bounds.contains_key(&bid);
                    if is_poly {
                        diags.push(
                            Diagnostic::error(format!(
                                "cannot capture generic/polymorphic binding `{}` in `capture-environment`",
                                syms.resolve(sym)
                            ))
                            .with_code("E0230")
                            .with_span(span, "bind a monomorphic wrapper instead")
                            .with_origin(origin),
                        );
                        continue;
                    }
                    let bty = scheme.map(|s| s.ty).unwrap_or(Type::Any);
                    let mut bregs = HashSet::new();
                    self.type_collect_scratch_regions(&bty, &mut bregs, &mut HashSet::new());
                    if !bregs.is_empty() || self.scratch_tainted_bindings.contains_key(&bid) {
                        diags.push(
                            Diagnostic::error("cannot capture scratch slice or scratch-tainted closure in first-class environment")
                                .with_code("E0210")
                                .with_span(span, "")
                                .with_origin(origin),
                        );
                    }
                    typed_b.push(TypedEnvBinding { lookup_id: bid, source_id, name: sym, ty: bty });
                }
                TypedExpr {
                    kind: TypedExprKind::CaptureEnv { bindings: typed_b },
                    ty: Type::Environment,
                    effects: EffectSet::ALLOC,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::TryCast { target_ty, value } => {
                let tty = self.resolve_type_expr(target_ty, syms, diags);
                let tv = self.check_expr(value, Some(&Type::Any), false, syms, diags);
                self.unify(&Type::Any, &tv.ty, value.span, value.origin, syms, diags);
                let option = TypeDef::declaration_identity("std::core", "Option", 0);
                let Some(def) = self.type_defs.iter().find(|def| def.identity == option) else {
                    diags.push(Diagnostic::error("`try-cast` requires the `std::core` Option type; import it with `(import std::core (Option))`")
                        .with_code("E0201").with_span(span, "").with_origin(origin));
                    return self.unit_expr(span, origin, is_tail);
                };
                let ty = Type::Named { def: def.id, args: vec![tty.clone()] };
                let eff = tv.effects.union(EffectSet::ALLOC);
                TypedExpr {
                    kind: TypedExprKind::TryCast {
                        target_ty: tty,
                        value: Box::new(tv),
                    },
                    ty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
            CoreExprKind::Expect { target_ty, value } => {
                let tty = self.resolve_type_expr(target_ty, syms, diags);
                let tv = self.check_expr(value, Some(&Type::Any), false, syms, diags);
                self.unify(&Type::Any, &tv.ty, value.span, value.origin, syms, diags);
                let eff = tv.effects.union(EffectSet::RAISE);
                TypedExpr {
                    kind: TypedExprKind::Expect {
                        target_ty: tty.clone(),
                        value: Box::new(tv),
                    },
                    ty: tty,
                    effects: eff,
                    is_tail,
                    span,
                    origin,
                }
            }
        };

        if let Some(exp) = expected {
            if let (Type::Fn { effects: expected_row, .. }, Type::Fn { effects: actual_row, .. }) =
                (self.unifier.resolve(exp), self.unifier.resolve(&typed.ty))
            {
                let exp_res = self.unifier.resolve_effect_row(&expected_row);
                let act_res = self.unifier.resolve_effect_row(&actual_row);
                let exp_has_unify = exp_res.vars.iter().any(|v| (v.0 & (1 << 31)) != 0);
                if !exp_has_unify {
                    let act_has_unallowed_rigid = act_res.vars.iter().any(|v| {
                        (v.0 & (1 << 31)) == 0 && !exp_res.vars.contains(v)
                    });
                    if !act_res.concrete.is_subeffect_of(exp_res.concrete) || act_has_unallowed_rigid {
                        diags.push(
                            Diagnostic::error(format!(
                                "function has effects `{}`, exceeding expected `{}`",
                                act_res.concrete, exp_res.concrete
                            ))
                            .with_code("E0220")
                            .with_span(span, "")
                            .with_origin(origin),
                        );
                    }
                }
            }
            self.unify(exp, &typed.ty, span, origin, syms, diags);
        }
        typed
    }

    fn branch_context(&mut self, ty: &Type) -> Option<Type> {
        match self.unifier.resolve(ty) {
            Type::Never => None,
            Type::Fn { params, arity, rest, ret, .. } => Some(Type::Fn {
                params, arity, rest, ret, effects: EffectRow::concrete(EffectSet::TOP),
            }),
            ty => Some(ty),
        }
    }

    fn join_branch_types(&mut self, a: &Type, b: &Type) -> Type {
        let a = self.unifier.resolve(a);
        if a == Type::Never { return self.unifier.resolve(b); }
        match a {
            Type::Fn { params, arity, rest, ret, effects } => {
                let e1 = self.unifier.resolve_effect_row(&effects);
                let joined = match self.unifier.resolve(b) {
                    Type::Fn { effects: other, .. } => {
                        let e2 = self.unifier.resolve_effect_row(&other);
                        let mut vars = e1.vars;
                        for v in e2.vars {
                            if !vars.contains(&v) {
                                vars.push(v);
                            }
                        }
                        EffectRow { concrete: e1.concrete.union(e2.concrete), vars }
                    }
                    _ => e1,
                };
                Type::Fn { params, arity, rest, ret, effects: joined }
            }
            a => a,
        }
    }

    fn check_default_param_with_ty(
        &mut self, p: &DefaultParam, ty: Type, abi: &mut Vec<TypedParam>, syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> (Type, (BindingId, SymbolId, TypedExpr)) {
        let param = &p.param;
        let fallback = self.check_expr(&p.default, Some(&ty), false, syms, diags);
        let (span, origin) = (param.span, fallback.origin);
        let presence = p.supplied.as_ref().map(|p| (p.id, p.name)).unwrap_or_else(|| (self.fresh_synth_bid(), SymbolId(0)));
        let payload = self.fresh_synth_bid();
        abi.push(TypedParam { id: presence.0, name: presence.1, ty: Type::Bool, span });
        abi.push(TypedParam { id: payload, name: SymbolId(0), ty: ty.clone(), span });
        if p.supplied.is_some() {
            self.env.insert(presence.0, EnvScheme::mono(Type::Bool));
        }
        self.env.insert(param.id, EnvScheme::mono(ty.clone()));
        let init = TypedExpr {
            effects: fallback.effects,
            kind: TypedExprKind::If {
                cond: Box::new(typed_local_ref(presence.0, presence.1, Type::Bool, span, origin)),
                then_branch: Box::new(typed_local_ref(payload, SymbolId(0), ty.clone(), span, origin)),
                else_branch: Box::new(fallback),
            },
            ty: ty.clone(),
            is_tail: false,
            span,
            origin,
        };
        (ty, (param.id, param.name, init))
    }

    fn bind_call_operand(
        &mut self, value: TypedExpr, bindings: &mut Vec<(BindingId, TypedExpr)>,
    ) -> TypedExpr {
        let id = self.fresh_synth_bid();
        let tainted = self.expr_captured_scratch_regions(&value);
        if !tainted.is_empty() {
            self.scratch_tainted_bindings.insert(id, tainted);
        }
        let reference = typed_local_ref(id, SymbolId(0), value.ty.clone(), value.span, value.origin);
        bindings.push((id, value));
        reference
    }

    fn pack_rest_args(
        &mut self, values: impl ExactSizeIterator<Item = TypedExpr>, elem: Box<Type>,
        span: Span, origin: OriginId,
    ) -> TypedExpr {
        let count = values.len();
        let length = |n| abi_literal(TypedLiteral::UInt(n as u64, IntWidth::USize), Type::Int(IntWidth::USize), span, origin);
        let ty = Type::Buffer(elem.clone());
        let alloc = TypedExpr {
            kind: TypedExprKind::Intrinsic { op: Intrinsic::BufNewZeroed, type_args: vec![*elem], args: vec![length(count)] },
            ty: ty.clone(),
            effects: EffectSet::ALLOC,
            is_tail: false,
            span,
            origin,
        };
        if count == 0 {
            return alloc;
        }
        let mut bindings = Vec::with_capacity(count);
        let buf = self.fresh_synth_bid();
        let buf_ref = || typed_local_ref(buf, SymbolId(0), ty.clone(), span, origin);
        let mut stmts = Vec::with_capacity(count + 1);
        let mut rest_tainted = HashSet::new();
        for (i, value) in values.enumerate() {
            rest_tainted.extend(self.expr_captured_scratch_regions(&value));
            let value = self.bind_call_operand(value, &mut bindings);
            stmts.push(TypedExpr {
                kind: TypedExprKind::Intrinsic { op: Intrinsic::BufSet, type_args: vec![], args: vec![buf_ref(), length(i), value] },
                ty: Type::Unit,
                // Initialization of the freshly allocated, unescaped rest buffer is allocation-only.
                effects: EffectSet::ALLOC,
                is_tail: false,
                span,
                origin,
            });
        }
        if !rest_tainted.is_empty() {
            self.scratch_tainted_bindings.insert(buf, rest_tainted);
        }
        stmts.push(buf_ref());
        let body = TypedExpr { kind: TypedExprKind::Begin(stmts), ty, effects: EffectSet::ALLOC, is_tail: false, span, origin };
        let mut packed = typed_local_let(buf, SymbolId(0), alloc, body);
        // These writes target only the newly allocated buffer.
        packed.effects = EffectSet::ALLOC;
        // Evaluate elements before allocating: a captured operand continuation must not
        // overwrite the buffer returned by an earlier resumption.
        for (id, value) in bindings.into_iter().rev() {
            packed = typed_local_let(id, SymbolId(0), value, packed);
        }
        packed
    }

    fn check_lit(
        &mut self,
        lit: &Literal,
        expected: Option<&Type>,
        span: Span,
        origin: flisp_common::OriginId,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypedExpr {
        let (tlit, ty) = match lit {
            Literal::Unit => (TypedLiteral::Unit, Type::Unit),
            Literal::Bool(b) => (TypedLiteral::Bool(*b), Type::Bool),
            Literal::Char(c) => (TypedLiteral::Char(*c), Type::Char),
            Literal::String(s) => (TypedLiteral::String(s.clone()), Type::String),
            Literal::Symbol(s) => (TypedLiteral::Symbol(*s), Type::Symbol),
            Literal::Datum(d) => (TypedLiteral::Datum(d.clone()), Type::Datum),
            Literal::Syntax(s) => (TypedLiteral::Syntax(s.clone()), Type::Syntax),
            Literal::Int(val, suf) => {
                let explicit_width = match suf {
                    IntSuffix::None => None,
                    IntSuffix::I8 => Some(IntWidth::I8),
                    IntSuffix::I16 => Some(IntWidth::I16),
                    IntSuffix::I32 => Some(IntWidth::I32),
                    IntSuffix::I64 => Some(IntWidth::I64),
                    IntSuffix::U8 => Some(IntWidth::U8),
                    IntSuffix::U16 => Some(IntWidth::U16),
                    IntSuffix::U32 => Some(IntWidth::U32),
                    IntSuffix::U64 => Some(IntWidth::U64),
                    IntSuffix::ISize => Some(IntWidth::ISize),
                    IntSuffix::USize => Some(IntWidth::USize),
                    IntSuffix::BigInt => {
                        return TypedExpr {
                            kind: TypedExprKind::Lit(TypedLiteral::BigInt(val.clone())),
                            ty: Type::BigInt,
                            effects: EffectSet::ALLOC,
                            is_tail: false,
                            span,
                            origin,
                        };
                    }
                };
                if let Some(w) = explicit_width {
                    if !w.fits(val) {
                        diags.push(
                            Diagnostic::error(format!(
                                "integer literal `{val}` does not fit in `{}`",
                                w.name()
                            ))
                            .with_code("E0204")
                            .with_span(span, "")
                            .with_origin(origin),
                        );
                    }
                    let tl = if w.is_signed() {
                        TypedLiteral::Int(val.to_i128().unwrap_or(0), w)
                    } else {
                        TypedLiteral::UInt(val.to_u64().unwrap_or(0), w)
                    };
                    (tl, Type::Int(w))
                } else {
                    // Contextual integer type! Preserve the exact BigInt value in case it
                    // unifies with `BigInt` (either immediately or during deferred inference).
                    if let Some(exp) = expected {
                        let resolved_exp = self.unifier.resolve(exp);
                        if resolved_exp == Type::BigInt {
                            return TypedExpr {
                                kind: TypedExprKind::Lit(TypedLiteral::BigInt(val.clone())),
                                ty: Type::BigInt,
                                effects: EffectSet::ALLOC,
                                is_tail: false,
                                span,
                                origin,
                            };
                        }
                    }
                    let v = self.unifier.fresh_int_lit(val.clone(), span);
                    if let Type::Var(tv) = v {
                        self.int_lit_values.insert(tv, val.clone());
                    }
                    if let Some(exp) = expected {
                        let resolved_exp = self.unifier.resolve(exp);
                        if matches!(resolved_exp, Type::Int(_) | Type::BigInt) {
                            self.unify(&v, &resolved_exp, span, origin, syms, diags);
                        }
                    }
                    let tl = TypedLiteral::Int(val.to_i128().unwrap_or(0), IntWidth::I64);
                    (tl, v)
                }
            }
            Literal::Float(val, suf) => match suf {
                FloatSuffix::F32 => (
                    TypedLiteral::Float(*val, FloatWidth::F32),
                    Type::Float(FloatWidth::F32),
                ),
                FloatSuffix::F64 => (
                    TypedLiteral::Float(*val, FloatWidth::F64),
                    Type::Float(FloatWidth::F64),
                ),
                FloatSuffix::None => {
                    let v = self.unifier.fresh_float_lit();
                    if let Some(exp) = expected {
                        let resolved_exp = self.unifier.resolve(exp);
                        if matches!(resolved_exp, Type::Float(_)) {
                            self.unify(&v, &resolved_exp, span, origin, syms, diags);
                        }
                    }
                    (TypedLiteral::Float(*val, FloatWidth::F64), v)
                }
            },
        };
        TypedExpr {
            kind: TypedExprKind::Lit(tlit),
            ty,
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn check_intrinsic(
        &mut self,
        op: Intrinsic,
        type_args: &[TypeExpr],
        args: &[CoreExpr],
        expected: Option<&Type>,
        is_tail: bool,
        span: Span,
        origin: flisp_common::OriginId,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypedExpr {
        use std::boxed::Box as StdBox;
        use Intrinsic::*;
        let resolved_targs: Vec<Type> = type_args
            .iter()
            .map(|t| self.resolve_type_expr(t, syms, diags))
            .collect();

        let mut targs = Vec::with_capacity(args.len());
        let mut eff = EffectSet::PURE;
        let fixed_arity = match op {
            BufClear | ScopeSpawn | ChanSend | ArrayRef | Eval | EnvLookup | DatumToSyntax
            | DatumCons | DatumAppend | SyntaxCons | SyntaxAppend
            | FreeIdentEq | BoundIdentEq | IntAdd | IntSub | IntMul | IntDiv | IntRem
            | SaturatingAdd | SaturatingSub | SaturatingMul | BitAnd | BitOr | BitXor
            | Shl | Shr | Rotl | Rotr | FAdd | FSub | FMul | FDiv | FMin | FMax
            | Eq | Ne | Lt | Le | Gt | Ge
            | CellSet | BufNew | SliceCopy | SliceFill
            | BufRef | FrozenRef | SliceRef | ScratchRef | TcpRead | TcpWrite
            | StrByteAt | StrEq | StrLt | StrContains | StrStartsWith | StrEndsWith | StrIndexOf
            | StrConcat | FileWrite | FileWriteBytes | FileAppend | EnvSet
            | Identical | StructuralEq
            | ResolveRegularFile | WasmIsoSpawn | WasmChanSend => Some(2),
            ScopeCancel | ScopeCancelled | SpawnTask | SpawnIsolate | TaskAwait | TaskCancel
            | ChanRecv | ChanTryRecv | ChanClose | SleepMs | CharToU32 | U32ToChar | BoolNot
            | CellNew | CellGet | BufNewZeroed | BufAsSlice | BufAsReadSlice | BufFreeze
            | FrozenAsReadSlice | Box
            | FNeg | FSqrt | FAbs | FFloor | FCeil | FSin | FCos | FExp | FLog
            | BitcastF64ToU64 | BitcastU64ToF64 | BitcastF32ToU32 | BitcastU32ToF32
            | MakeArray | ArrayLength | SymIntern | SyntaxToDatum | SyntaxIsIdent | IntNeg | BitNot
            | Clz | Ctz | Popcnt | IntCast | IntToFloat | FloatToInt
            | BigToI64 | BigToString | BigHash | StrFromI64 | StrFromU64 | StrFromF64 | StrFromBool
            | StrFromChar | StrFromBytes | StrTrim | StrParseI64 | StrParseF64 | SymName | AnyTypeName
            | BufLen | FrozenLen | SliceLen | ScratchLen
            | TcpListen | TcpAccept | TcpConnect | HandleClose
            | StrByteLen | StrCharCount | StrToBytes | FileRead | FileReadBytes
            | ArgsGet | EnvGet | EnvHas | FileExists | IsDir | IsFile | FileSize
            | FileDelete | DirCreate | DirList | ProcRun | ProcessExit | IdentityHash
            | Print | Println | Eprint | Eprintln
            | NativeThreadSpawn | NativeThreadJoin | NativeThreadCancel | NativeIsolateExport | NativeIsolateImport
            | NativeRawAlloc
            | NativeJitCompile | WasmIsoJoin | WasmIsoResult | WasmChanNew | WasmChanRecv
            | WasmChanClose | WasmHostRet => Some(1),
            NativeRawLoad | WasmHostCall => Some(2),
            CheckCancelled | TaskYield | MakeEnv | ExecutablePath
            | ReadLine | StdinReadAll | Cwd | ArgsCount | FlushStdout
            | ClockMonotonicNs | ClockWallNs | EntropyU64 | GcLiveBytes | GcCollect
            | NativeIsWorkerThread | NativeThreadIsCancelled | NativeLockAcquire | NativeLockRelease
            | NativeChanUnlockWait | NativeChanNotify
            | WasmIsoPayload | WasmHostArg => Some(0),
            ArraySet | BufSet | SliceSet | ScratchSet | SliceSub | Fma
            | EnvDefine | StrSlice | PublishArtifact | NativeJitCall | NativeRawStore => Some(3),
            _ => None,
        };
        if let Some(arity) = fixed_arity {
            if args.len() != arity {
                diags.push(
                    Diagnostic::error(format!("expected {arity} arguments, found {}", args.len()))
                        .with_code("E0202")
                        .with_span(span, "")
                        .with_origin(origin),
                );
            }
        }

        let ret_ty = match op {
            // Polymorphic fixed-width arithmetic: both operands & result share same numeric type!
            IntAdd | IntSub | IntMul | IntDiv | IntRem | SaturatingAdd | SaturatingSub
            | SaturatingMul | BitAnd | BitOr | BitXor => {
                let num_ty = expected
                    .map(|e| self.unifier.resolve(e))
                    .filter(|t| matches!(t, Type::Int(_) | Type::Float(_) | Type::BigInt | Type::Var(_)))
                    .unwrap_or_else(|| self.unifier.fresh_var());
                for a in args {
                    let ta = self.check_expr(a, Some(&num_ty), false, syms, diags);
                    self.unify(&num_ty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                num_ty
            }
            IntNeg | BitNot => {
                let num_ty = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                for a in args {
                    let ta = self.check_expr(a, Some(&num_ty), false, syms, diags);
                    self.unify(&num_ty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                num_ty
            }
            Shl | Shr | Rotl | Rotr => {
                let lhs_ty = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&lhs_ty), false, syms, diags);
                    self.unify(&lhs_ty, &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&Type::Int(IntWidth::U32)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::U32), &t1.ty, a1.span, a1.origin, syms, diags);
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                lhs_ty
            }
            Clz | Ctz | Popcnt => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    let r = self.unifier.resolve(&ta.ty);
                    if !matches!(r, Type::Int(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never) {
                        diags.push(
                            Diagnostic::error(format!(
                                "bit-count intrinsic requires a fixed-width integer, found `{}`",
                                r.format(syms, &self.type_defs)
                            ))
                            .with_code("E0201")
                            .with_span(a.span, "")
                            .with_origin(a.origin),
                        );
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::U32)
            }
            Eq | Ne | Lt | Le | Gt | Ge => {
                let elem_ty = self.unifier.fresh_var();
                for a in args {
                    let ta = self.check_expr(a, Some(&elem_ty), false, syms, diags);
                    self.unify(&elem_ty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Bool
            }
            FAdd | FSub | FMul | FDiv | FNeg | FSqrt | Fma | FAbs | FFloor | FCeil | FMin
            | FMax | FSin | FCos | FExp | FLog => {
                let fty = expected
                    .map(|e| self.unifier.resolve(e))
                    .filter(|t| matches!(t, Type::Float(_)))
                    .unwrap_or_else(|| self.unifier.fresh_float_lit());
                for a in args {
                    let ta = self.check_expr(a, Some(&fty), false, syms, diags);
                    self.unify(&fty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                fty
            }
            FloatCast => {
                if args.len() != 1 {
                    diags.push(
                        Diagnostic::error(format!("expected 1 arguments, found {}", args.len()))
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                let src_ty = self.unifier.fresh_float_lit();
                for a in args {
                    let ta = self.check_expr(a, Some(&src_ty), false, syms, diags);
                    self.unify(&src_ty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                resolved_targs
                    .first()
                    .cloned()
                    .or_else(|| expected.map(|e| self.unifier.resolve(e)).filter(|t| matches!(t, Type::Float(_))))
                    .unwrap_or(Type::Float(FloatWidth::F64))
            }
            BigAdd | BigSub | BigMul | BigDiv | BigRem | BigNeg | BigPow | BigFromI64 => {
                let exp_arity = match op {
                    BigNeg | BigFromI64 => 1,
                    _ => 2,
                };
                if args.len() != exp_arity {
                    diags.push(
                        Diagnostic::error(format!("expected {exp_arity} arguments, found {}", args.len()))
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                for (i, a) in args.iter().enumerate() {
                    let exp_a = match (op, i) {
                        (BigFromI64, 0) => Type::Int(IntWidth::I64),
                        (BigPow, 1) => Type::Int(IntWidth::U32),
                        _ => Type::BigInt,
                    };
                    let ta = self.check_expr(a, Some(&exp_a), false, syms, diags);
                    self.unify(&exp_a, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::BigInt
            }
            BigToI64 => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::BigInt), false, syms, diags);
                    self.unify(&Type::BigInt, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            BigHash => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::BigInt), false, syms, diags);
                    self.unify(&Type::BigInt, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::U64)
            }
            BigToString | StrFromI64 | StrFromU64 | StrFromF64 | SymName
            | AnyTypeName => {
                let exp_a = match op {
                    BigToString => Type::BigInt,
                    StrFromI64 => Type::Int(IntWidth::I64),
                    StrFromU64 => Type::Int(IntWidth::U64),
                    StrFromF64 => Type::Float(FloatWidth::F64),
                    SymName => Type::Symbol,
                    AnyTypeName => Type::Any,
                    _ => unreachable!(),
                };
                for a in args {
                    let ta = self.check_expr(a, Some(&exp_a), false, syms, diags);
                    self.unify(&exp_a, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::String
            }
            StrByteLen | StrCharCount | StrByteAt | StrSlice | StrEq | StrConcat | StrToBytes => {
                for (i, a) in args.iter().enumerate() {
                    let input = if i != 0 && matches!(op, StrByteAt | StrSlice) {
                        Type::Int(IntWidth::USize)
                    } else {
                        Type::String
                    };
                    let ta = self.check_expr(a, Some(&input), false, syms, diags);
                    self.unify(&input, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                match op {
                    StrByteLen | StrCharCount => Type::Int(IntWidth::USize),
                    StrByteAt => Type::Int(IntWidth::U8),
                    StrEq => Type::Bool,
                    StrToBytes => Type::Buffer(StdBox::new(Type::Int(IntWidth::U8))),
                    _ => Type::String,
                }
            }
            IntCast => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    let r = self.unifier.resolve(&ta.ty);
                    if !matches!(r, Type::Int(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never) {
                        diags.push(
                            Diagnostic::error(format!(
                                "integer cast requires a fixed-width integer, found `{}`",
                                r.format(syms, &self.type_defs)
                            ))
                            .with_code("E0201")
                            .with_span(a.span, "")
                            .with_origin(a.origin),
                        );
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                resolved_targs
                    .first()
                    .cloned()
                    .unwrap_or(Type::Int(IntWidth::I64))
            }
            IntToFloat => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    let r = self.unifier.resolve(&ta.ty);
                    if !matches!(r, Type::Int(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never) {
                        diags.push(
                            Diagnostic::error(format!(
                                "int->float requires a fixed-width integer, found `{}`",
                                r.format(syms, &self.type_defs)
                            ))
                            .with_code("E0201")
                            .with_span(a.span, "")
                            .with_origin(a.origin),
                        );
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Float(FloatWidth::F64)
            }
            FloatToInt => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    let r = self.unifier.resolve(&ta.ty);
                    if !matches!(r, Type::Float(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never) {
                        diags.push(
                            Diagnostic::error(format!(
                                "float->int requires a floating-point value, found `{}`",
                                r.format(syms, &self.type_defs)
                            ))
                            .with_code("E0201")
                            .with_span(a.span, "")
                            .with_origin(a.origin),
                        );
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            BitcastF64ToU64 => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Float(FloatWidth::F64)), false, syms, diags);
                    self.unify(&Type::Float(FloatWidth::F64), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::U64)
            }
            BitcastU64ToF64 => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::U64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::U64), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Float(FloatWidth::F64)
            }
            BitcastF32ToU32 => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Float(FloatWidth::F32)), false, syms, diags);
                    self.unify(&Type::Float(FloatWidth::F32), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::U32)
            }
            BitcastU32ToF32 => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::U32)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::U32), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Float(FloatWidth::F32)
            }
            CharToU32 | U32ToChar => {
                let unsigned = Type::Int(IntWidth::U32);
                let (input, output) = if op == CharToU32 {
                    (Type::Char, unsigned)
                } else {
                    (unsigned, Type::Char)
                };
                if let Some(a) = args.first() {
                    let ta = self.check_expr(a, Some(&input), false, syms, diags);
                    self.unify(&input, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                output
            }
            BoolNot => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Bool), false, syms, diags);
                    self.unify(&Type::Bool, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Bool
            }
            CellNew => {
                let ta = if let Some(a) = args.first() {
                    let t = self.check_expr(a, None, false, syms, diags);
                    eff = eff.union(t.effects);
                    let elem = t.ty.clone();
                    if !self.expr_captured_scratch_regions(&t).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store scratch slice inside mutable `Cell`")
                                .with_code("E0210")
                                .with_span(a.span, ""),
                        );
                    }
                    targs.push(t);
                    elem
                } else {
                    self.unifier.fresh_var()
                };
                Type::Cell(StdBox::new(ta))
            }
            CellGet => {
                let elem = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a) = args.first() {
                    let t = self.check_expr(a, Some(&Type::Cell(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(
                        &Type::Cell(StdBox::new(elem.clone())),
                        &t.ty,
                        a.span,
                        a.origin,
                        syms,
                        diags,
                    );
                    eff = eff.union(t.effects);
                    targs.push(t);
                }
                elem
            }
            CellSet => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Cell(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(
                        &Type::Cell(StdBox::new(elem.clone())),
                        &t0.ty,
                        a0.span,
                        a0.origin,
                        syms,
                        diags,
                    );
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&elem), false, syms, diags);
                    self.unify(&elem, &t1.ty, a1.span, a1.origin, syms, diags);
                    if !self.expr_captured_scratch_regions(&t1).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store scratch slice inside mutable `Cell`")
                                .with_code("E0210")
                                .with_span(a1.span, ""),
                        );
                    }
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                Type::Unit
            }
            MakeArray => {
                let array = resolved_targs.first().cloned().unwrap_or(Type::Any);
                let elem = if let Type::Array { elem, .. } = &array {
                    Some(elem.as_ref())
                } else {
                    diags.push(
                        Diagnostic::error("make-array requires an (Array T N) type")
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                    None
                };
                if let Some(init) = args.first() {
                    let value = self.check_expr(init, elem, false, syms, diags);
                    if !self.expr_captured_scratch_regions(&value).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store a scratch slice in an Array")
                                .with_code("E0210")
                                .with_span(init.span, "")
                                .with_origin(init.origin),
                        );
                    }
                    eff = eff.union(value.effects);
                    targs.push(value);
                }
                array
            }
            ArrayLength | ArrayRef | ArraySet => {
                let elem = if let Some(a) = args.first() {
                    let arg = self.check_expr(a, None, false, syms, diags);
                    let elem = match self.unifier.resolve(&arg.ty) {
                        Type::Array { elem, .. } => *elem,
                        Type::Never => Type::Never,
                        other => {
                            diags.push(
                                Diagnostic::error(format!(
                                    "expected an Array, found `{}`",
                                    other.format(syms, &self.type_defs),
                                ))
                                .with_code("E0202")
                                .with_span(a.span, "")
                                .with_origin(a.origin),
                            );
                            self.unifier.fresh_var()
                        }
                    };
                    eff = eff.union(arg.effects);
                    targs.push(arg);
                    elem
                } else {
                    self.unifier.fresh_var()
                };
                let index_ty = Type::Int(IntWidth::USize);
                for (a, ty) in args.iter().skip(1).zip([&index_ty, &elem]) {
                    let arg = self.check_expr(a, Some(ty), false, syms, diags);
                    self.unify(ty, &arg.ty, a.span, a.origin, syms, diags);
                    if op == ArraySet && !self.expr_captured_scratch_regions(&arg).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store a scratch slice in an Array")
                                .with_code("E0210")
                                .with_span(a.span, "")
                                .with_origin(a.origin),
                        );
                    }
                    eff = eff.union(arg.effects);
                    targs.push(arg);
                }
                match op {
                    ArrayLength => index_ty,
                    ArrayRef => elem,
                    ArraySet => Type::Unit,
                    _ => unreachable!(),
                }
            }
            BufNew => {
                // (make-buffer len init-val)
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&elem), false, syms, diags);
                    self.unify(&elem, &t1.ty, a1.span, a1.origin, syms, diags);
                    if !self.expr_captured_scratch_regions(&t1).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store a scratch slice inside a Buffer")
                                .with_code("E0210")
                                .with_span(a1.span, "")
                                .with_origin(a1.origin),
                        );
                    }
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                Type::Buffer(StdBox::new(elem))
            }
            BufNewZeroed => {
                // (make-zeroed-buffer len) -> (Buffer T) zero-filled (GC-safe null refs / zero scalars)
                let elem = expected
                    .and_then(|e| match self.unifier.resolve(e) {
                        Type::Buffer(el) => Some(*el),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::Buffer(StdBox::new(elem))
            }
            BufAsSlice => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Buffer(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(&Type::Buffer(StdBox::new(elem.clone())), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::Slice(StdBox::new(elem))
            }
            BufAsReadSlice => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, None, false, syms, diags);
                    match self.unifier.resolve(&t0.ty) {
                        Type::Buffer(e) | Type::Slice(e) | Type::FrozenBuffer(e) => {
                            self.unify(&elem, &e, a0.span, a0.origin, syms, diags);
                        }
                        other => {
                            self.unify(&Type::Buffer(StdBox::new(elem.clone())), &other, a0.span, a0.origin, syms, diags);
                        }
                    }
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::ReadSlice(StdBox::new(elem))
            }
            BufFreeze => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Buffer(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(&Type::Buffer(StdBox::new(elem.clone())), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::FrozenBuffer(StdBox::new(elem))
            }
            BufLen | FrozenLen | SliceLen | ScratchLen => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, None, false, syms, diags);
                    let r = self.unifier.resolve(&ta.ty);
                    let valid = match op {
                        BufLen => matches!(r, Type::Buffer(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never),
                        FrozenLen => matches!(r, Type::FrozenBuffer(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never),
                        SliceLen => matches!(
                            r,
                            Type::Slice(_)
                                | Type::ReadSlice(_)
                                | Type::Buffer(_)
                                | Type::FrozenBuffer(_)
                                | Type::ScratchSlice { .. }
                                | Type::Var(_)
                                | Type::GenericParam(_)
                                | Type::Never
                        ),
                        ScratchLen => matches!(r, Type::ScratchSlice { .. } | Type::Var(_) | Type::GenericParam(_) | Type::Never),
                        _ => unreachable!(),
                    };
                    if !valid {
                        diags.push(
                            Diagnostic::error(format!(
                                "length intrinsic received incompatible type `{}`",
                                r.format(syms, &self.type_defs)
                            ))
                            .with_code("E0201")
                            .with_span(a0.span, "")
                            .with_origin(a0.origin),
                        );
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::USize)
            }
            BufRef | FrozenRef | SliceRef | ScratchRef => {
                let elem = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, None, false, syms, diags);
                    let r = self.unifier.resolve(&t0.ty);
                    let matched_elem = match (op, r) {
                        (BufRef, Type::Buffer(e))
                        | (FrozenRef, Type::FrozenBuffer(e))
                        | (ScratchRef, Type::ScratchSlice { elem: e, .. })
                        | (
                            SliceRef,
                            Type::Buffer(e)
                            | Type::Slice(e)
                            | Type::ReadSlice(e)
                            | Type::FrozenBuffer(e)
                            | Type::ScratchSlice { elem: e, .. },
                        ) => Some(e),
                        (BufRef, Type::Var(_)) => {
                            let expected_buf = Type::Buffer(StdBox::new(elem.clone()));
                            self.unify(&expected_buf, &t0.ty, a0.span, a0.origin, syms, diags);
                            None
                        }
                        (FrozenRef, Type::Var(_)) => {
                            let expected_fb = Type::FrozenBuffer(StdBox::new(elem.clone()));
                            self.unify(&expected_fb, &t0.ty, a0.span, a0.origin, syms, diags);
                            None
                        }
                        (_, Type::Var(_) | Type::GenericParam(_) | Type::Never) => None,
                        (_, other) => {
                            let expected_kind = match op {
                                BufRef => "a Buffer",
                                FrozenRef => "a FrozenBuffer",
                                ScratchRef => "a ScratchSlice",
                                SliceRef => "a Buffer/Slice/ScratchSlice",
                                _ => unreachable!(),
                            };
                            diags.push(
                                Diagnostic::error(format!(
                                    "indexed access requires {expected_kind}, found `{}`",
                                    other.format(syms, &self.type_defs)
                                ))
                                .with_code("E0201")
                                .with_span(a0.span, "")
                                .with_origin(a0.origin),
                            );
                            None
                        }
                    };
                    if let Some(e) = matched_elem {
                        self.unify(&elem, &e, a0.span, a0.origin, syms, diags);
                    }
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &t1.ty, a1.span, a1.origin, syms, diags);
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                elem
            }
            BufSet | SliceSet | ScratchSet => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, None, false, syms, diags);
                    let r = self.unifier.resolve(&t0.ty);
                    match (op, r) {
                        (BufSet, Type::Buffer(e))
                        | (ScratchSet, Type::ScratchSlice { elem: e, .. })
                        | (SliceSet, Type::Buffer(e) | Type::Slice(e) | Type::ScratchSlice { elem: e, .. }) => {
                            self.unify(&elem, &e, a0.span, a0.origin, syms, diags);
                        }
                        (_, Type::ReadSlice(_) | Type::FrozenBuffer(_)) => {
                            diags.push(
                                Diagnostic::error("cannot mutate read-only slice or frozen buffer")
                                    .with_code("E0215")
                                    .with_span(a0.span, "")
                                    .with_origin(origin),
                            );
                        }
                        (BufSet, Type::Var(_)) => {
                            let expected_buf = Type::Buffer(StdBox::new(elem.clone()));
                            self.unify(&expected_buf, &t0.ty, a0.span, a0.origin, syms, diags);
                        }
                        (_, Type::Var(_) | Type::GenericParam(_) | Type::Never) => {}
                        (_, other) => {
                            let expected_kind = match op {
                                BufSet => "a mutable Buffer",
                                ScratchSet => "a ScratchSlice",
                                SliceSet => "a mutable Buffer/Slice/ScratchSlice",
                                _ => unreachable!(),
                            };
                            diags.push(
                                Diagnostic::error(format!(
                                    "indexed mutation requires {expected_kind}, found `{}`",
                                    other.format(syms, &self.type_defs)
                                ))
                                .with_code("E0201")
                                .with_span(a0.span, "")
                                .with_origin(a0.origin),
                            );
                        }
                    }
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &t1.ty, a1.span, a1.origin, syms, diags);
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                if let Some(a2) = args.get(2) {
                    let t2 = self.check_expr(a2, Some(&elem), false, syms, diags);
                    self.unify(&elem, &t2.ty, a2.span, a2.origin, syms, diags);
                    if !self.expr_captured_scratch_regions(&t2).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store a scratch slice inside a Buffer or Slice")
                                .with_code("E0210")
                                .with_span(a2.span, "")
                                .with_origin(a2.origin),
                        );
                    }
                    eff = eff.union(t2.effects);
                    targs.push(t2);
                }
                Type::Unit
            }
            BufClear => {
                let elem = self.unifier.fresh_var();
                for (a, ty) in args.iter().zip([Type::Buffer(StdBox::new(elem)), Type::Int(IntWidth::USize)]) {
                    let ta = self.check_expr(a, Some(&ty), false, syms, diags);
                    self.unify(&ty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            FrozenAsReadSlice => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(
                        a0,
                        Some(&Type::FrozenBuffer(StdBox::new(elem.clone()))),
                        false,
                        syms,
                        diags,
                    );
                    self.unify(
                        &Type::FrozenBuffer(StdBox::new(elem.clone())),
                        &t0.ty,
                        a0.span,
                        a0.origin,
                        syms,
                        diags,
                    );
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::ReadSlice(StdBox::new(elem))
            }
            SliceSub => {
                let mut res = Type::Any;
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, None, false, syms, diags);
                    let ty = self.unifier.resolve(&t0.ty);
                    let is_slice = |ty: &Type| matches!(ty, Type::Slice(_) | Type::ReadSlice(_));
                    res = if is_slice(&ty) || ty == Type::Never {
                        ty
                    } else if matches!(ty, Type::Var(_)) {
                        let slice = expected.map(|ty| self.unifier.resolve(ty)).filter(is_slice)
                            .unwrap_or_else(|| Type::ReadSlice(StdBox::new(self.unifier.fresh_var())));
                        self.unify(&slice, &ty, a0.span, a0.origin, syms, diags);
                        slice
                    } else {
                        diags.push(Diagnostic::error("`subslice` requires a Slice or ReadSlice as its first argument")
                            .with_span(a0.span, format!("found {}", ty.format(syms, &self.type_defs)))
                            .with_origin(a0.origin));
                        ty
                    };
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                for a in args.iter().skip(1) {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                res
            }
            Box => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    // Section 8: compiler MUST reject boxing a scratch slice (or closure capturing one) as `Any`!
                    if !self.expr_captured_scratch_regions(&ta).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot box a `ScratchSlice` as `Any`")
                                .with_code("E0210")
                                .with_span(a.span, "scratch slice cannot be boxed")
                                .with_origin(origin),
                        );
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Any
            }
            ChanNew => {
                if args.len() > 1 {
                    diags.push(
                        Diagnostic::error(format!("expected 0 or 1 arguments, found {}", args.len()))
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                let elem = expected
                    .and_then(|e| match self.unifier.resolve(e) {
                        Type::Channel(el) => Some(*el),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.unifier.fresh_var());
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Channel(StdBox::new(elem))
            }
            ChanSend => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Channel(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(&Type::Channel(StdBox::new(elem.clone())), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&elem), false, syms, diags);
                    self.unify(&elem, &t1.ty, a1.span, a1.origin, syms, diags);
                    // Sendability check (Section 9)!
                    if !self.is_type_sendable(&t1.ty) {
                        let resolved = self.unifier.finalize(&t1.ty);
                        diags.push(
                            Diagnostic::error(format!(
                                "type `{}` is not sendable across isolates (cannot send mutable cells, closures, continuations, environments, or scratch slices)",
                                resolved.format(syms, &self.type_defs)
                            ))
                            .with_code("E0230")
                            .with_span(a1.span, "non-sendable message")
                            .with_origin(origin),
                        );
                    }
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                Type::Unit
            }
            ChanRecv => {
                let elem = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Channel(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(&Type::Channel(StdBox::new(elem.clone())), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                elem
            }
            ChanTryRecv => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Channel(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(&Type::Channel(StdBox::new(elem)), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::Any
            }
            SpawnTask | SpawnIsolate => {
                let ret_elem = expected
                    .and_then(|e| match self.unifier.resolve(e) {
                        Type::Task(r) => Some(*r),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.unifier.fresh_var());
                let exp_fn = Type::Fn {
                    params: vec![],
                    arity: FnArity::default(),
                    rest: None,
                    ret: StdBox::new(ret_elem.clone()),
                    effects: EffectRow::concrete(EffectSet::TOP),
                };
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&exp_fn), false, syms, diags);
                    self.unify(&exp_fn, &t0.ty, a0.span, a0.origin, syms, diags);
                    if !self.expr_captured_scratch_regions(&t0).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot capture a `ScratchSlice` inside a spawned task or isolate")
                                .with_code("E0210")
                                .with_span(a0.span, "scratch slice escapes into spawned task")
                                .with_origin(a0.origin),
                        );
                    }
                    if op == SpawnIsolate {
                        self.check_isolate_captures_sendable(&t0, syms, diags);
                        if !self.is_type_sendable(&ret_elem) {
                            let resolved = self.unifier.finalize(&ret_elem);
                            diags.push(
                                Diagnostic::error(format!(
                                    "isolate return type `{}` is not sendable across isolate boundaries",
                                    resolved.format(syms, &self.type_defs)
                                ))
                                .with_code("E0230")
                                .with_span(a0.span, "non-sendable isolate return type")
                                .with_origin(origin),
                            );
                        }
                    }
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::Task(StdBox::new(ret_elem))
            }
            ScopeSpawn => {
                let ret_elem = expected
                    .and_then(|e| match self.unifier.resolve(e) {
                        Type::Task(r) => Some(*r),
                        _ => None,
                    })
                    .unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::TaskScope), false, syms, diags);
                    self.unify(&Type::TaskScope, &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                let exp_fn = Type::Fn {
                    params: vec![],
                    arity: FnArity::default(),
                    rest: None,
                    ret: StdBox::new(ret_elem.clone()),
                    effects: EffectRow::concrete(EffectSet::TOP),
                };
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&exp_fn), false, syms, diags);
                    self.unify(&exp_fn, &t1.ty, a1.span, a1.origin, syms, diags);
                    if !self.expr_captured_scratch_regions(&t1).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot capture a `ScratchSlice` inside `scope-spawn`")
                                .with_code("E0210")
                                .with_span(a1.span, "scratch slice escapes into spawned task")
                                .with_origin(a1.origin),
                        );
                    }
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                Type::Task(StdBox::new(ret_elem))
            }
            ScopeCancel => {
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::TaskScope), false, syms, diags);
                    self.unify(&Type::TaskScope, &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::Unit
            }
            ScopeCancelled => {
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::TaskScope), false, syms, diags);
                    self.unify(&Type::TaskScope, &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                Type::Bool
            }
            ScopeEnter => Type::TaskScope,
            ScopeExitNormal | ScopeExitCancel => Type::Unit,
            TaskCancel => {
                if let Some(a) = args.first() {
                    let ty = Type::Task(StdBox::new(self.unifier.fresh_var()));
                    let ta = self.check_expr(a, Some(&ty), false, syms, diags);
                    self.unify(&ty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            TaskAwait => {
                let ret_elem = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Task(StdBox::new(ret_elem.clone()))), false, syms, diags);
                    self.unify(&Type::Task(StdBox::new(ret_elem.clone())), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                ret_elem
            }
            Identical | StructuralEq => {
                let t = self.unifier.fresh_var();
                for a in args {
                    let ta = self.check_expr(a, Some(&t), false, syms, diags);
                    self.unify(&t, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Bool
            }
            StrLt | StrContains | StrStartsWith | StrEndsWith | EnvHas | FileExists | IsDir | IsFile => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Bool
            }
            IdentityHash => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::U64)
            }
            FileSize => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::U64)
            }
            ClockMonotonicNs | ClockWallNs | EntropyU64 | GcLiveBytes => Type::Int(IntWidth::U64),
            ArgsCount => Type::Int(IntWidth::USize),
            TcpListen => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Handle(HandleKind::TcpListener)
            }
            TcpAccept => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, Some(&Type::Handle(HandleKind::TcpListener)), false, syms, diags);
                    self.unify(&Type::Handle(HandleKind::TcpListener), &ta.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Handle(HandleKind::TcpStream)
            }
            TcpConnect => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Handle(HandleKind::TcpStream)
            }
            TcpRead => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, Some(&Type::Handle(HandleKind::TcpStream)), false, syms, diags);
                    self.unify(&Type::Handle(HandleKind::TcpStream), &ta.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                if let Some(a1) = args.get(1) {
                    let ta = self.check_expr(a1, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &ta.ty, a1.span, a1.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::String
            }
            TcpWrite => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, Some(&Type::Handle(HandleKind::TcpStream)), false, syms, diags);
                    self.unify(&Type::Handle(HandleKind::TcpStream), &ta.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                if let Some(a1) = args.get(1) {
                    let ta = self.check_expr(a1, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a1.span, a1.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::USize)
            }
            HandleClose => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, None, false, syms, diags);
                    let r = self.unifier.resolve(&ta.ty);
                    if !matches!(r, Type::Handle(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never) {
                        diags.push(
                            Diagnostic::error(format!(
                                "`handle-close!` requires a Handle, found `{}`",
                                r.format(syms, &self.type_defs)
                            ))
                            .with_code("E0201")
                            .with_span(a0.span, "")
                            .with_origin(a0.origin),
                        );
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            StrIndexOf | StrParseI64 => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            StrParseF64 => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Float(FloatWidth::F64)
            }
            StrTrim | EnvGet | ProcRun => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::String
            }
            StrFromBool => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Bool), false, syms, diags);
                    self.unify(&Type::Bool, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::String
            }
            StrFromChar => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Char), false, syms, diags);
                    self.unify(&Type::Char, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::String
            }
            StrFromBytes => {
                let byte = Type::Int(IntWidth::U8);
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    match self.unifier.resolve(&ta.ty) {
                        Type::Buffer(e) | Type::Slice(e) | Type::ReadSlice(e) | Type::FrozenBuffer(e) => {
                            self.unify(&byte, &e, a.span, a.origin, syms, diags);
                        }
                        Type::Var(_) | Type::GenericParam(_) | Type::Never => {}
                        other => {
                            diags.push(
                                Diagnostic::error(format!(
                                    "`bytes->string` requires a packed U8 Buffer/Slice/FrozenBuffer, found `{}`",
                                    other.format(syms, &self.type_defs)
                                ))
                                .with_code("E0201")
                                .with_span(a.span, "")
                                .with_origin(a.origin),
                            );
                        }
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::String
            }
            ArgsGet => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::String
            }
            ReadLine | StdinReadAll | Cwd | ExecutablePath => Type::String,
            FileRead | FileReadBytes | FileWrite | FileWriteBytes | FileAppend
            | ResolveRegularFile | PublishArtifact => {
                let byte = Type::Int(IntWidth::U8);
                for (i, a) in args.iter().enumerate() {
                    let raw_bytes = i == 1 && matches!(op, FileWriteBytes | PublishArtifact);
                    let expected = if raw_bytes {
                        None
                    } else if i == 2 && op == PublishArtifact {
                        Some(&Type::Bool)
                    } else {
                        Some(&Type::String)
                    };
                    let ta = self.check_expr(a, expected, false, syms, diags);
                    if raw_bytes {
                        match self.unifier.resolve(&ta.ty) {
                            Type::Buffer(elem) | Type::Slice(elem) | Type::ReadSlice(elem)
                            | Type::FrozenBuffer(elem) | Type::Array { elem, .. } => {
                                self.unify(&byte, &elem, a.span, a.origin, syms, diags);
                            }
                            Type::Never => {}
                            _ => diags.push(
                                Diagnostic::error(if op == PublishArtifact {
                                    "`publish-artifact!` requires packed U8 data"
                                } else {
                                    "`file-write-bytes` requires packed U8 data"
                                }).with_code("E0202").with_span(a.span, "").with_origin(a.origin)
                            ),
                        }
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                match op {
                    FileRead | ResolveRegularFile => Type::String,
                    FileReadBytes => Type::Buffer(StdBox::new(byte)),
                    _ => Type::Unit,
                }
            }
            DirList => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Buffer(StdBox::new(Type::String))
            }
            ProcessExit => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::I64), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Never
            }
            MakeEnv => Type::Environment,
            NativeThreadSpawn => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            NativeThreadJoin => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Any
            }
            NativeThreadCancel => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::I64), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            NativeIsWorkerThread | NativeThreadIsCancelled => Type::Bool,
            NativeLockAcquire | NativeLockRelease | NativeChanUnlockWait | NativeChanNotify => Type::Unit,
            NativeIsolateExport => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Any), false, syms, diags);
                    self.unify(&Type::Any, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            NativeIsolateImport => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::I64), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Any
            }
            NativeRawAlloc => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            NativeRawLoad => {
                for (i, a) in args.iter().enumerate() {
                    let exp = if i == 0 { Type::Int(IntWidth::I64) } else { Type::Int(IntWidth::USize) };
                    let ta = self.check_expr(a, Some(&exp), false, syms, diags);
                    self.unify(&exp, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            NativeRawStore => {
                for (i, a) in args.iter().enumerate() {
                    let exp = if i == 1 { Type::Int(IntWidth::USize) } else { Type::Int(IntWidth::I64) };
                    let ta = self.check_expr(a, Some(&exp), false, syms, diags);
                    self.unify(&exp, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            NativeJitCompile => {
                let buf_u8 = Type::Buffer(StdBox::new(Type::Int(IntWidth::U8)));
                for a in args {
                    let ta = self.check_expr(a, Some(&buf_u8), false, syms, diags);
                    self.unify(&buf_u8, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            NativeJitCall => {
                for (i, a) in args.iter().enumerate() {
                    let ta = if i == 0 {
                        let ta = self.check_expr(a, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                        self.unify(&Type::Int(IntWidth::I64), &ta.ty, a.span, a.origin, syms, diags);
                        ta
                    } else {
                        self.check_expr(a, None, false, syms, diags)
                    };
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Any
            }
            WasmIsoSpawn | WasmChanSend => {
                let buf_u8 = Type::Buffer(StdBox::new(Type::Int(IntWidth::U8)));
                for (i, a) in args.iter().enumerate() {
                    let exp = if i == 0 { Type::Int(IntWidth::I64) } else { buf_u8.clone() };
                    let ta = self.check_expr(a, Some(&exp), false, syms, diags);
                    self.unify(&exp, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            WasmIsoJoin | WasmChanRecv => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::I64), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Buffer(StdBox::new(Type::Int(IntWidth::U8)))
            }
            WasmIsoPayload => Type::Buffer(StdBox::new(Type::Int(IntWidth::U8))),
            WasmIsoResult => {
                let buf_u8 = Type::Buffer(StdBox::new(Type::Int(IntWidth::U8)));
                for a in args {
                    let ta = self.check_expr(a, Some(&buf_u8), false, syms, diags);
                    self.unify(&buf_u8, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            WasmChanNew => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Int(IntWidth::I64)
            }
            WasmChanClose => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::I64), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            WasmHostCall => {
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Int(IntWidth::I64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::I64), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &t1.ty, a1.span, a1.origin, syms, diags);
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                Type::String
            }
            WasmHostArg => Type::String,
            WasmHostRet => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            Eval => {
                for (index, arg) in args.iter().enumerate() {
                    let expected = (index == 1).then_some(&Type::Environment);
                    let typed = self.check_expr(arg, expected, false, syms, diags);
                    if index == 0 && !matches!(self.unifier.resolve(&typed.ty), Type::Syntax | Type::Datum | Type::Never) {
                        diags.error("`eval` code must be Syntax or Datum", arg.span);
                    }
                    if let Some(ty) = expected {
                        self.unify(ty, &typed.ty, arg.span, arg.origin, syms, diags);
                    }
                    eff = eff.union(typed.effects);
                    targs.push(typed);
                }
                Type::Any
            }
            SymIntern | EnvLookup | EnvDefine | SyntaxToDatum | DatumToSyntax
            | DatumCons | DatumAppend | SyntaxCons | SyntaxAppend
            | SyntaxIsIdent | FreeIdentEq | BoundIdentEq => {
                let (params, result): (&[Type], Type) = match op {
                    SymIntern => (&[Type::String], Type::Symbol),
                    EnvLookup => (&[Type::Environment, Type::Symbol], Type::Any),
                    EnvDefine => (&[Type::Environment, Type::Symbol, Type::Any], Type::Unit),
                    SyntaxToDatum => (&[Type::Syntax], Type::Datum),
                    DatumToSyntax => (&[Type::Syntax, Type::Datum], Type::Syntax),
                    DatumCons | DatumAppend => (&[Type::Datum, Type::Datum], Type::Datum),
                    SyntaxCons | SyntaxAppend => (&[Type::Syntax, Type::Syntax], Type::Syntax),
                    SyntaxIsIdent => (&[Type::Syntax], Type::Bool),
                    FreeIdentEq | BoundIdentEq => (&[Type::Syntax, Type::Syntax], Type::Bool),
                    _ => unreachable!(),
                };
                for (i, a) in args.iter().enumerate() {
                    let expected = params.get(i);
                    let ta = self.check_expr(a, expected, false, syms, diags);
                    if let Some(expected) = expected {
                        self.unify(expected, &ta.ty, a.span, a.origin, syms, diags);
                    }
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                result
            }
            SliceCopy => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Slice(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(&Type::Slice(StdBox::new(elem.clone())), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, None, false, syms, diags);
                    match self.unifier.resolve(&t1.ty) {
                        Type::ReadSlice(e) | Type::Slice(e) | Type::Buffer(e) | Type::FrozenBuffer(e) => {
                            self.unify(&elem, &e, a1.span, a1.origin, syms, diags);
                        }
                        other => {
                            self.unify(&Type::ReadSlice(StdBox::new(elem.clone())), &other, a1.span, a1.origin, syms, diags);
                        }
                    }
                    if !self.expr_captured_scratch_regions(&t1).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store a scratch slice inside a Slice")
                                .with_code("E0210")
                                .with_span(a1.span, "")
                                .with_origin(a1.origin),
                        );
                    }
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                Type::Unit
            }
            SliceFill => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, Some(&Type::Slice(StdBox::new(elem.clone()))), false, syms, diags);
                    self.unify(&Type::Slice(StdBox::new(elem.clone())), &t0.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                if let Some(a1) = args.get(1) {
                    let t1 = self.check_expr(a1, Some(&elem), false, syms, diags);
                    self.unify(&elem, &t1.ty, a1.span, a1.origin, syms, diags);
                    if !self.expr_captured_scratch_regions(&t1).is_empty() {
                        diags.push(
                            Diagnostic::error("cannot store a scratch slice inside a Slice")
                                .with_code("E0210")
                                .with_span(a1.span, "")
                                .with_origin(a1.origin),
                        );
                    }
                    eff = eff.union(t1.effects);
                    targs.push(t1);
                }
                Type::Unit
            }
            ReduceOrdered | ReduceFast => {
                if args.is_empty() || args.len() > 2 {
                    diags.push(
                        Diagnostic::error(format!("expected 1 or 2 arguments, found {}", args.len()))
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                let elem = expected.cloned().unwrap_or_else(|| self.unifier.fresh_var());
                if let Some(a0) = args.first() {
                    let t0 = self.check_expr(a0, None, false, syms, diags);
                    match self.unifier.resolve(&t0.ty) {
                        Type::ReadSlice(e) | Type::Slice(e) | Type::Buffer(e) | Type::FrozenBuffer(e) => {
                            self.unify(&elem, &e, a0.span, a0.origin, syms, diags);
                        }
                        Type::Never => {}
                        other => {
                            diags.push(
                                Diagnostic::error(format!(
                                    "expected a slice or buffer for reduction, found `{}`",
                                    other.format(syms, &self.type_defs)
                                ))
                                .with_code("E0201")
                                .with_span(a0.span, "")
                                .with_origin(a0.origin),
                            );
                        }
                    }
                    eff = eff.union(t0.effects);
                    targs.push(t0);
                }
                for a in args.iter().skip(1) {
                    let resolved_elem = self.unifier.resolve(&elem);
                    let exp = (!matches!(resolved_elem, Type::Var(_))).then_some(&resolved_elem);
                    let ta = self.check_expr(a, exp, false, syms, diags);
                    self.unify(&elem, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                self.unifier.resolve(&elem)
            }
            CheckedAdd | CheckedSub | CheckedMul => {
                if args.len() != 2 {
                    diags.push(
                        Diagnostic::error(format!("expected 2 arguments, found {}", args.len()))
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                let ity = self.unifier.fresh_var();
                for a in args {
                    let ta = self.check_expr(a, Some(&ity), false, syms, diags);
                    self.unify(&ity, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                let resolved_i = self.unifier.resolve(&ity);
                if !matches!(resolved_i, Type::Int(_) | Type::Var(_) | Type::GenericParam(_) | Type::Never) {
                    diags.push(
                        Diagnostic::error("checked arithmetic requires fixed-width integer operands")
                            .with_code("E0201")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                let opt_id = TypeDef::declaration_identity("std::core", "Option", 0);
                if let Some(def) = self.type_defs.iter().find(|d| d.identity == opt_id) {
                    Type::Named { def: def.id, args: vec![ity] }
                } else {
                    diags.push(
                        Diagnostic::error("checked arithmetic requires `(import std::core)` for `Option`")
                            .with_code("E0201")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                    self.unifier.fresh_var()
                }
            }
            V4U64Add | V4F64Add | V4F64Mul | V4F64Fma => {
                let exp_arity = if op == V4F64Fma { 3 } else { 2 };
                if args.len() != exp_arity {
                    diags.push(
                        Diagnostic::error(format!("expected {exp_arity} arguments, found {}", args.len()))
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                let elem = if op == V4U64Add {
                    Type::Int(IntWidth::U64)
                } else {
                    Type::Float(FloatWidth::F64)
                };
                let vec_ty = Type::Array { elem: StdBox::new(elem.clone()), len: 4 };
                for a in args {
                    let ta = self.check_expr(a, Some(&vec_ty), false, syms, diags);
                    self.unify(&vec_ty, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                vec_ty
            }
            ScratchAlloc => {
                if args.len() != 1 {
                    diags.push(
                        Diagnostic::error(format!("expected 1 arguments, found {}", args.len()))
                            .with_code("E0202")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::Int(IntWidth::USize)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::USize), &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                let elem = resolved_targs.first().cloned().unwrap_or(Type::Int(IntWidth::U8));
                if !elem.is_scalar() {
                    diags.push(
                        Diagnostic::error("`scratch-alloc` requires a scalar element type")
                            .with_code("E0211")
                            .with_span(span, "")
                            .with_origin(origin),
                    );
                }
                let region = match self.active_scratch_regions.last().copied() {
                    Some(r) => r,
                    None => {
                        diags.push(
                            Diagnostic::error("`scratch-alloc` may only be called inside a `with-scratch` scope")
                                .with_code("E0210")
                                .with_span(span, "")
                                .with_origin(origin),
                        );
                        RegionId(0)
                    }
                };
                Type::ScratchSlice { elem: StdBox::new(elem), region }
            }
            Print | Println | Eprint | Eprintln => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            EnvSet | FileDelete | DirCreate => {
                for a in args {
                    let ta = self.check_expr(a, Some(&Type::String), false, syms, diags);
                    self.unify(&Type::String, &ta.ty, a.span, a.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            ChanClose => {
                let elem = self.unifier.fresh_var();
                if let Some(a0) = args.first() {
                    let ch_ty = Type::Channel(StdBox::new(elem));
                    let ta = self.check_expr(a0, Some(&ch_ty), false, syms, diags);
                    self.unify(&ch_ty, &ta.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            SleepMs => {
                if let Some(a0) = args.first() {
                    let ta = self.check_expr(a0, Some(&Type::Int(IntWidth::U64)), false, syms, diags);
                    self.unify(&Type::Int(IntWidth::U64), &ta.ty, a0.span, a0.origin, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                Type::Unit
            }
            FlushStdout | TaskYield | CheckCancelled | GcCollect => Type::Unit,
            _ => {
                for a in args {
                    let ta = self.check_expr(a, None, false, syms, diags);
                    eff = eff.union(ta.effects);
                    targs.push(ta);
                }
                self.unifier.fresh_var()
            }
        };
        if let Some(arg) = op.non_array_storage_arg().and_then(|index| targs.get(index)) {
            if matches!(self.unifier.resolve(&arg.ty), Type::Array { .. }) {
                diags.push(
                    Diagnostic::error("an Array requires the array-specific access operations")
                        .with_code("E0202")
                        .with_span(arg.span, "")
                        .with_origin(arg.origin),
                );
            }
        }
        let op = op.for_numeric_result(&self.unifier.resolve(&ret_ty)).unwrap_or_else(|| {
            diags.push(Diagnostic::error("operator is not defined for the inferred numeric type")
                .with_span(span, "").with_origin(origin));
            op
        });
        eff = eff.union(op.effect());

        TypedExpr {
            kind: TypedExprKind::Intrinsic {
                op,
                type_args: resolved_targs,
                args: targs,
            },
            ty: ret_ty,
            effects: eff,
            is_tail,
            span,
            origin,
        }
    }

    fn finish_match_checks(&mut self, syms: &SymbolInterner, diags: &mut DiagnosticBag) {
        for pending in std::mem::take(&mut self.pending_matches) {
            let ty = self.unifier.finalize(&pending.ty);
            if self.check_pattern_integers(
                pending.integers.iter().map(|(n, ty, span)| (n, ty, *span)), pending.origin, diags,
            ) {
                crate::matching::check_coverage(
                    &ty, pending.arms.iter().map(|(pattern, guarded, span)| (pattern, *guarded, *span)),
                    &mut self.unifier, &self.type_defs, pending.span, pending.origin, syms, diags,
                );
            }
        }
    }

    fn check_pattern_integers<'a>(
        &mut self,
        integers: impl Iterator<Item = (&'a BigInt, &'a Type, Span)>,
        origin: OriginId,
        diags: &mut DiagnosticBag,
    ) -> bool {
        let mut valid = true;
        for (value, ty, span) in integers {
            if let Type::Int(width) = self.unifier.finalize(ty) {
                if !width.fits(value) {
                    valid = false;
                    diags.push(Diagnostic::error(format!(
                        "integer literal `{value}` does not fit in `{}`", width.name()
                    )).with_code("E0204").with_span(span, "").with_origin(origin));
                }
            }
        }
        valid
    }

    fn bind_pattern<'a>(
        &mut self,
        pat: &'a Pattern,
        scrut_ty: &Type,
        checked: &mut PatternCheck<'a>,
        origin: OriginId,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypedPattern {
        match pat {
            Pattern::Wildcard(_) => TypedPattern::Wildcard,
            Pattern::Bind(id) => {
                self.env.insert(*id, EnvScheme::mono(scrut_ty.clone()));
                checked.bindings.push(*id);
                TypedPattern::Bind(*id)
            }
            Pattern::Literal(lit, span) => {
                let typed = self.check_lit(lit, None, *span, origin, syms, diags);
                self.unify(scrut_ty, &typed.ty, *span, origin, syms, diags);
                let literal = match lit {
                    Literal::Unit => MatchLiteral::Unit,
                    Literal::Bool(value) => MatchLiteral::Bool(*value),
                    Literal::Char(value) => MatchLiteral::Char(*value),
                    Literal::Int(value, suffix) => {
                        if matches!(suffix, IntSuffix::None) {
                            checked.integers.push((value, typed.ty, *span));
                        } else if matches!(suffix, IntSuffix::BigInt) {
                            checked.effects = checked.effects.union(EffectSet::ALLOC);
                        }
                        MatchLiteral::Int(value.clone())
                    }
                    Literal::Float(value, suffix) => {
                        if matches!(suffix, FloatSuffix::None) {
                            checked.floats.push(typed.ty);
                        }
                        MatchLiteral::Float(value.to_bits())
                    }
                    Literal::String(value) => {
                        checked.effects = checked.effects.union(EffectSet::ALLOC);
                        MatchLiteral::String(value.clone())
                    }
                    _ => unreachable!("literal pattern accepted by expansion"),
                };
                TypedPattern::Literal(literal)
            }
            Pattern::Variant { type_id, variant_tag, subpatterns, span } => {
                let args = self.pattern_type_args(*type_id, scrut_ty, *span, syms, diags);
                let TypeDefKind::Sum(sum) = self.type_defs[type_id.0 as usize].kind.effective() else {
                    unreachable!("constructor binding refers to a sum");
                };
                let variant = sum.variants.iter().find(|v| v.tag == *variant_tag)
                    .expect("registered variant tag");
                if subpatterns.len() != variant.fields.len() {
                    diags.error(format!(
                        "variant pattern `{}` expects {} field(s), got {}",
                        syms.resolve(variant.name), variant.fields.len(), subpatterns.len(),
                    ), *span);
                }
                let fields = variant.fields.iter().map(|field| Unifier::subst_generic(field, &args))
                    .collect::<Vec<_>>();
                let fields = subpatterns.iter().zip(fields).map(|(sub, ty)| {
                    self.bind_pattern(sub, &ty, checked, origin, syms, diags)
                }).collect();
                TypedPattern::Variant { tag: *variant_tag, fields }
            }
            Pattern::Record { type_id, fields, span } => {
                let args = self.pattern_type_args(*type_id, scrut_ty, *span, syms, diags);
                let mut typed = Vec::with_capacity(fields.len());
                for (name, sub) in fields {
                    let TypeDefKind::Record(record) = self.type_defs[type_id.0 as usize].kind.effective() else {
                        diags.error("record pattern must name a record type", *span);
                        return TypedPattern::Wildcard;
                    };
                    let Some((index, field)) = record.fields.iter().enumerate().find(|(_, f)| f.name == *name) else {
                        diags.error(format!("unknown record pattern field `{}`", syms.resolve(*name)), *span);
                        continue;
                    };
                    if field.mutable && !matches!(sub, Pattern::Wildcard(_)) {
                        checked.effects = checked.effects.union(EffectSet::READ);
                    }
                    let ty = Unifier::subst_generic(&field.ty, &args);
                    typed.push((index, self.bind_pattern(sub, &ty, checked, origin, syms, diags)));
                }
                if fields.is_empty() && !matches!(self.type_defs[type_id.0 as usize].kind.effective(), TypeDefKind::Record(_)) {
                    diags.error("record pattern must name a record type", *span);
                }
                TypedPattern::Record(typed)
            }
        }
    }

    fn pattern_type_args(
        &mut self,
        id: flisp_ir::TypeId,
        scrut_ty: &Type,
        span: Span,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Vec<Type> {
        if let Type::Named { def, args } = self.unifier.resolve(scrut_ty) {
            if def == id {
                return args;
            }
        }
        let args: Vec<_> = (0..self.type_defs[id.0 as usize].type_params.len())
            .map(|_| self.unifier.fresh_var()).collect();
        let expected = Type::Named { def: id, args: args.clone() };
        if let Err(error) = self.unifier.unify(scrut_ty, &expected, span, syms, &self.type_defs) {
            diags.push(error);
        }
        args
    }


    fn resolve_links_expr(&mut self, expr: &mut TypedExpr) {
        expr.ty = self.unifier.resolve_links_only(&expr.ty);
        match &mut expr.kind {
            TypedExprKind::Lit(_) => {}
            TypedExprKind::Var { type_args, .. } => {
                for t in type_args {
                    *t = self.unifier.resolve_links_only(t);
                }
            }
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => {
                for p in params {
                    p.ty = self.unifier.resolve_links_only(&p.ty);
                }
                *ret_ty = self.unifier.resolve_links_only(ret_ty);
                *effect_row = self.unifier.resolve_effect_row(effect_row);
                self.resolve_links_expr(body);
            }
            TypedExprKind::App { callee, args } => {
                self.resolve_links_expr(callee);
                for a in args {
                    self.resolve_links_expr(a);
                }
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                self.resolve_links_expr(cond);
                self.resolve_links_expr(then_branch);
                self.resolve_links_expr(else_branch);
            }
            TypedExprKind::Let { init, body, .. } => {
                self.resolve_links_expr(init);
                self.resolve_links_expr(body);
            }
            TypedExprKind::LetRec { bindings, body } => {
                for (_, _, t, init) in bindings {
                    *t = self.unifier.resolve_links_only(t);
                    self.resolve_links_expr(init);
                }
                self.resolve_links_expr(body);
            }
            TypedExprKind::Begin(xs) => {
                for x in xs {
                    self.resolve_links_expr(x);
                }
            }
            TypedExprKind::Intrinsic { type_args, args, .. } => {
                for t in type_args {
                    *t = self.unifier.resolve_links_only(t);
                }
                for a in args {
                    self.resolve_links_expr(a);
                }
            }
            TypedExprKind::MakeRecord { type_args, fields, .. }
            | TypedExprKind::MakeVariant { type_args, fields, .. } => {
                for t in type_args {
                    *t = self.unifier.resolve_links_only(t);
                }
                for f in fields {
                    self.resolve_links_expr(f);
                }
            }
            TypedExprKind::FieldGet { target, .. } => self.resolve_links_expr(target),
            TypedExprKind::FieldSet { target, value, .. } => {
                self.resolve_links_expr(target);
                self.resolve_links_expr(value);
            }
            TypedExprKind::Match { scrutinee, arms } => {
                self.resolve_links_expr(scrutinee);
                for a in arms {
                    if let Some(ref mut g) = a.guard {
                        self.resolve_links_expr(g);
                    }
                    self.resolve_links_expr(&mut a.body);
                }
            }
            TypedExprKind::Raise(v) => self.resolve_links_expr(v),
            TypedExprKind::Try { body, err_ty, handler, .. } => {
                *err_ty = self.unifier.resolve_links_only(err_ty);
                self.resolve_links_expr(body);
                self.resolve_links_expr(handler);
            }
            TypedExprKind::WithDelimiter { body }
            | TypedExprKind::WithTaskScope { body, .. } => self.resolve_links_expr(body),
            TypedExprKind::CallCC { func } => self.resolve_links_expr(func),
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                self.resolve_links_expr(enter);
                self.resolve_links_expr(body);
                self.resolve_links_expr(exit);
            }
            TypedExprKind::WithScratch { elem_ty, len, body, .. } => {
                *elem_ty = self.unifier.resolve_links_only(elem_ty);
                self.resolve_links_expr(len);
                self.resolve_links_expr(body);
            }
            TypedExprKind::Vau { ret_ty, body, .. } => {
                *ret_ty = self.unifier.resolve_links_only(ret_ty);
                self.resolve_links_expr(body);
            }
            TypedExprKind::Operate { operative, env, .. } => {
                self.resolve_links_expr(operative);
                self.resolve_links_expr(env);
            }
            TypedExprKind::TryCast { target_ty, value }
            | TypedExprKind::Expect { target_ty, value } => {
                *target_ty = self.unifier.resolve_links_only(target_ty);
                self.resolve_links_expr(value);
            }
            TypedExprKind::CaptureEnv { bindings } => {
                for binding in bindings {
                    binding.ty = self.unifier.resolve_links_only(&binding.ty);
                }
            }
        }
    }

    fn finalize_expr(&mut self, expr: &mut TypedExpr) -> EffectSet {
        let mut fn_eff_env = HashMap::new();
        self.finalize_expr_with_env(expr, &mut fn_eff_env)
    }

    fn finalize_expr_with_env(
        &mut self,
        expr: &mut TypedExpr,
        fn_eff_env: &mut HashMap<BindingId, EffectSet>,
    ) -> EffectSet {
        let orig_tv = match expr.ty {
            Type::Var(tv) => Some(tv),
            _ => None,
        };
        expr.ty = self.unifier.finalize(&expr.ty);
        let mut propagated = EffectSet::PURE;
        match &mut expr.kind {
            TypedExprKind::Lit(lit) => {
                if let TypedLiteral::Int(v, w) = lit {
                    if expr.ty == Type::BigInt {
                        let big = orig_tv
                            .and_then(|tv| self.int_lit_values.get(&tv).cloned())
                            .unwrap_or_else(|| BigInt::from_i128(*v));
                        *lit = TypedLiteral::BigInt(big);
                        expr.effects = expr.effects.union(EffectSet::ALLOC);
                    } else if let Type::Int(actual_w) = expr.ty {
                        *w = actual_w;
                        if !actual_w.is_signed() {
                            let exact = orig_tv
                                .and_then(|tv| self.int_lit_values.get(&tv))
                                .and_then(BigInt::to_u64)
                                .unwrap_or(*v as u64);
                            *lit = TypedLiteral::UInt(exact, actual_w);
                        }
                    }
                } else if let TypedLiteral::Float(v, w) = lit {
                    if let Type::Float(actual_w) = expr.ty {
                        *w = actual_w;
                        let _ = v;
                    }
                }
            }
            TypedExprKind::Fn {
                params,
                ret_ty,
                effect_row,
                body,
            } => {
                for p in params {
                    p.ty = self.unifier.finalize(&p.ty);
                }
                *ret_ty = self.unifier.finalize(ret_ty);
                *effect_row = self.unifier.finalize_effect_row(effect_row);
                let body_eff = self.finalize_expr_with_env(body, fn_eff_env);
                let body_key = body.as_ref() as *const TypedExpr as usize;
                if !self.declared_fn_effects.contains_key(&body_key) {
                    effect_row.concrete = effect_row.concrete.union(body_eff);
                    if let Type::Fn { effects, .. } = &mut expr.ty {
                        effects.concrete = effects.concrete.union(body_eff);
                    }
                }
                return expr.effects;
            }
            TypedExprKind::App { callee, args } => {
                propagated = propagated.union(self.finalize_expr_with_env(callee, fn_eff_env));
                for a in args {
                    propagated = propagated.union(self.finalize_expr_with_env(a, fn_eff_env));
                }
                if let Type::Fn { effects, .. } = &callee.ty {
                    propagated = propagated.union(effects.concrete);
                }
            }
            TypedExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                propagated = propagated
                    .union(self.finalize_expr_with_env(cond, fn_eff_env))
                    .union(self.finalize_expr_with_env(then_branch, fn_eff_env))
                    .union(self.finalize_expr_with_env(else_branch, fn_eff_env));
                if let Type::Fn { effects: out_eff, .. } = &mut expr.ty {
                    for br in [then_branch, else_branch] {
                        if let Type::Fn { effects: br_eff, .. } = &br.ty {
                            out_eff.concrete = out_eff.concrete.union(br_eff.concrete);
                        }
                    }
                }
            }
            TypedExprKind::Let { id, init, body, .. } => {
                propagated = propagated.union(self.finalize_expr_with_env(init, fn_eff_env));
                let prev = if let Type::Fn { effects, .. } = &init.ty {
                    Some(fn_eff_env.insert(*id, effects.concrete))
                } else {
                    None
                };
                propagated = propagated.union(self.finalize_expr_with_env(body, fn_eff_env));
                if let Some(old) = prev {
                    if let Some(e) = old {
                        fn_eff_env.insert(*id, e);
                    } else {
                        fn_eff_env.remove(id);
                    }
                }
                if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: body_eff, .. }) =
                    (&mut expr.ty, &body.ty)
                {
                    out_eff.concrete = out_eff.concrete.union(body_eff.concrete);
                }
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut saved = Vec::new();
                for (bid, _, t, init) in bindings.iter_mut() {
                    *t = self.unifier.finalize(t);
                    propagated = propagated.union(self.finalize_expr_with_env(init, fn_eff_env));
                    if let (Type::Fn { effects: t_eff, .. }, Type::Fn { effects: i_eff, .. }) =
                        (t, &init.ty)
                    {
                        t_eff.concrete = t_eff.concrete.union(i_eff.concrete);
                        saved.push((*bid, fn_eff_env.insert(*bid, t_eff.concrete)));
                    }
                }
                propagated = propagated.union(self.finalize_expr_with_env(body, fn_eff_env));
                for (bid, old) in saved {
                    if let Some(e) = old {
                        fn_eff_env.insert(bid, e);
                    } else {
                        fn_eff_env.remove(&bid);
                    }
                }
                if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: body_eff, .. }) =
                    (&mut expr.ty, &body.ty)
                {
                    out_eff.concrete = out_eff.concrete.union(body_eff.concrete);
                }
            }
            TypedExprKind::Begin(xs) => {
                for x in xs.iter_mut() {
                    propagated = propagated.union(self.finalize_expr_with_env(x, fn_eff_env));
                }
                if let Some(last) = xs.last() {
                    if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: last_eff, .. }) =
                        (&mut expr.ty, &last.ty)
                    {
                        out_eff.concrete = out_eff.concrete.union(last_eff.concrete);
                    }
                }
            }
            TypedExprKind::Intrinsic { op, type_args, args } => {
                for t in type_args {
                    *t = self.unifier.finalize(t);
                }
                for a in args {
                    propagated = propagated.union(self.finalize_expr_with_env(a, fn_eff_env));
                }
                if let Some(refined) = op.for_numeric_result(&expr.ty) {
                    *op = refined;
                    propagated = propagated.union(op.effect());
                }
            }
            TypedExprKind::MakeRecord {
                type_args, fields, ..
            }
            | TypedExprKind::MakeVariant {
                type_args, fields, ..
            } => {
                for t in type_args {
                    *t = self.unifier.finalize(t);
                }
                for f in fields {
                    propagated = propagated.union(self.finalize_expr_with_env(f, fn_eff_env));
                }
            }
            TypedExprKind::FieldGet { target, .. } => {
                propagated = propagated.union(self.finalize_expr_with_env(target, fn_eff_env));
            }
            TypedExprKind::FieldSet { target, value, .. } => {
                propagated = propagated
                    .union(self.finalize_expr_with_env(target, fn_eff_env))
                    .union(self.finalize_expr_with_env(value, fn_eff_env));
            }
            TypedExprKind::Match { scrutinee, arms } => {
                propagated = propagated.union(self.finalize_expr_with_env(scrutinee, fn_eff_env));
                for a in arms {
                    if let Some(ref mut g) = a.guard {
                        propagated = propagated.union(self.finalize_expr_with_env(g, fn_eff_env));
                    }
                    propagated = propagated.union(self.finalize_expr_with_env(&mut a.body, fn_eff_env));
                    if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: arm_eff, .. }) =
                        (&mut expr.ty, &a.body.ty)
                    {
                        out_eff.concrete = out_eff.concrete.union(arm_eff.concrete);
                    }
                }
            }
            TypedExprKind::Raise(v) => {
                propagated = propagated.union(self.finalize_expr_with_env(v, fn_eff_env));
            }
            TypedExprKind::Try {
                body,
                err_ty,
                handler,
                ..
            } => {
                *err_ty = self.unifier.finalize(err_ty);
                let mut body_eff = self.finalize_expr_with_env(body, fn_eff_env);
                if *err_ty == Type::Any {
                    body_eff = body_eff.without(EffectSet::RAISE);
                }
                let handler_eff = self.finalize_expr_with_env(handler, fn_eff_env);
                propagated = propagated.union(body_eff).union(handler_eff);
                if let Type::Fn { effects: out_eff, .. } = &mut expr.ty {
                    if let Type::Fn { effects: b_eff, .. } = &body.ty {
                        out_eff.concrete = out_eff.concrete.union(b_eff.concrete);
                    }
                    if let Type::Fn { effects: h_eff, .. } = &handler.ty {
                        out_eff.concrete = out_eff.concrete.union(h_eff.concrete);
                    }
                }
            }
            TypedExprKind::WithDelimiter { body } => {
                let body_eff = self.finalize_expr_with_env(body, fn_eff_env);
                propagated = propagated.union(body_eff.without(EffectSet::CAPTURE));
                if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: b_eff, .. }) =
                    (&mut expr.ty, &body.ty)
                {
                    out_eff.concrete = out_eff.concrete.union(b_eff.concrete);
                }
            }
            TypedExprKind::WithTaskScope { body, .. } => {
                propagated = propagated.union(self.finalize_expr_with_env(body, fn_eff_env));
                if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: b_eff, .. }) =
                    (&mut expr.ty, &body.ty)
                {
                    out_eff.concrete = out_eff.concrete.union(b_eff.concrete);
                }
            }
            TypedExprKind::CallCC { func } => {
                propagated = propagated.union(self.finalize_expr_with_env(func, fn_eff_env));
                if let Type::Fn { effects, .. } = &func.ty {
                    propagated = propagated.union(effects.concrete);
                }
            }
            TypedExprKind::WithExtent {
                enter, body, exit, ..
            } => {
                propagated = propagated
                    .union(self.finalize_expr_with_env(enter, fn_eff_env))
                    .union(self.finalize_expr_with_env(body, fn_eff_env))
                    .union(self.finalize_expr_with_env(exit, fn_eff_env));
                for hook in [enter.as_ref(), body.as_ref(), exit.as_ref()] {
                    if let Type::Fn { effects, .. } = &hook.ty {
                        propagated = propagated.union(effects.concrete);
                    }
                }
            }
            TypedExprKind::WithScratch {
                elem_ty,
                len,
                body,
                ..
            } => {
                *elem_ty = self.unifier.finalize(elem_ty);
                propagated = propagated
                    .union(self.finalize_expr_with_env(len, fn_eff_env))
                    .union(self.finalize_expr_with_env(body, fn_eff_env));
                if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: b_eff, .. }) =
                    (&mut expr.ty, &body.ty)
                {
                    out_eff.concrete = out_eff.concrete.union(b_eff.concrete);
                }
            }
            TypedExprKind::Vau { ret_ty, body, .. } => {
                *ret_ty = self.unifier.finalize(ret_ty);
                self.finalize_expr_with_env(body, fn_eff_env);
                return expr.effects;
            }
            TypedExprKind::Operate { operative, env, .. } => {
                propagated = propagated
                    .union(self.finalize_expr_with_env(operative, fn_eff_env))
                    .union(self.finalize_expr_with_env(env, fn_eff_env));
            }
            TypedExprKind::TryCast { target_ty, value }
            | TypedExprKind::Expect { target_ty, value } => {
                *target_ty = self.unifier.finalize(target_ty);
                propagated = propagated.union(self.finalize_expr_with_env(value, fn_eff_env));
            }
            TypedExprKind::Var { id, type_args, .. } => {
                for t in type_args {
                    *t = self.unifier.finalize(t);
                }
                if let Some(&updated_eff) = fn_eff_env.get(id) {
                    if let Type::Fn { effects, .. } = &mut expr.ty {
                        effects.concrete = effects.concrete.union(updated_eff);
                    }
                }
            }
            TypedExprKind::CaptureEnv { bindings } => {
                for binding in bindings {
                    binding.ty = self.unifier.finalize(&binding.ty);
                }
            }
        }
        expr.effects = expr.effects.union(propagated);
        expr.effects
    }

    fn unit_expr(&self, span: Span, origin: flisp_common::OriginId, is_tail: bool) -> TypedExpr {
        TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::Unit),
            ty: Type::Unit,
            effects: EffectSet::PURE,
            is_tail,
            span,
            origin,
        }
    }

    fn type_collect_scratch_regions(
        &mut self,
        ty: &Type,
        out: &mut HashSet<RegionId>,
        visiting: &mut HashSet<flisp_ir::TypeId>,
    ) {
        let resolved = self.unifier.resolve(ty);
        match resolved {
            Type::ScratchSlice { region, elem } => {
                out.insert(region);
                self.type_collect_scratch_regions(&elem, out, visiting);
            }
            Type::Cell(t)
            | Type::Buffer(t)
            | Type::Array { elem: t, .. }
            | Type::Slice(t)
            | Type::ReadSlice(t)
            | Type::FrozenBuffer(t)
            | Type::Continuation(t)
            | Type::Channel(t)
            | Type::Task(t) => self.type_collect_scratch_regions(&t, out, visiting),
            Type::Fn { params, rest, ret, .. } => {
                for p in &params {
                    self.type_collect_scratch_regions(p, out, visiting);
                }
                if let Some(r) = &rest {
                    self.type_collect_scratch_regions(r, out, visiting);
                }
                self.type_collect_scratch_regions(&ret, out, visiting);
            }
            Type::Named { def, args } => {
                for a in &args {
                    self.type_collect_scratch_regions(a, out, visiting);
                }
                if visiting.insert(def) {
                    if let Some(td) = self.type_defs.get(def.0 as usize).cloned() {
                        match td.kind.effective() {
                            TypeDefKind::Record(rec) => {
                                for f in &rec.fields {
                                    let fty = Unifier::subst_generic(&f.ty, &args);
                                    self.type_collect_scratch_regions(&fty, out, visiting);
                                }
                            }
                            TypeDefKind::Sum(sum) => {
                                for v in &sum.variants {
                                    for ft in &v.fields {
                                        let fty = Unifier::subst_generic(ft, &args);
                                        self.type_collect_scratch_regions(&fty, out, visiting);
                                    }
                                }
                            }
                            TypeDefKind::Opaque { .. } => {}
                        }
                    }
                    visiting.remove(&def);
                }
            }
            _ => {}
        }
    }

    /// Collect every scratch region referenced anywhere inside `expr` (for closure captures).
    fn collect_all_referenced_scratch_regions(&mut self, expr: &TypedExpr, out: &mut HashSet<RegionId>) {
        let mut vis = HashSet::new();
        self.type_collect_scratch_regions(&expr.ty, out, &mut vis);
        match &expr.kind {
            TypedExprKind::Lit(_) => {}
            TypedExprKind::Var { id, .. } => {
                if let Some(regs) = self.scratch_tainted_bindings.get(id) {
                    out.extend(regs.iter().copied());
                }
            }
            TypedExprKind::Fn { body, .. }
            | TypedExprKind::FieldGet { target: body, .. }
            | TypedExprKind::Raise(body)
            | TypedExprKind::WithDelimiter { body }
            | TypedExprKind::CallCC { func: body }
            | TypedExprKind::WithTaskScope { body, .. }
            | TypedExprKind::Vau { body, .. }
            | TypedExprKind::TryCast { value: body, .. }
            | TypedExprKind::Expect { value: body, .. } => {
                self.collect_all_referenced_scratch_regions(body, out);
            }
            TypedExprKind::App { callee, args } => {
                self.collect_all_referenced_scratch_regions(callee, out);
                for a in args {
                    self.collect_all_referenced_scratch_regions(a, out);
                }
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                self.collect_all_referenced_scratch_regions(cond, out);
                self.collect_all_referenced_scratch_regions(then_branch, out);
                self.collect_all_referenced_scratch_regions(else_branch, out);
            }
            TypedExprKind::Let { init, body, .. }
            | TypedExprKind::Try { body, handler: init, .. }
            | TypedExprKind::FieldSet { target: init, value: body, .. }
            | TypedExprKind::Operate { operative: init, env: body, .. } => {
                self.collect_all_referenced_scratch_regions(init, out);
                self.collect_all_referenced_scratch_regions(body, out);
            }
            TypedExprKind::WithScratch { region, len, body, .. } => {
                self.collect_all_referenced_scratch_regions(len, out);
                let mut inner = HashSet::new();
                self.collect_all_referenced_scratch_regions(body, &mut inner);
                inner.remove(region);
                out.extend(inner);
            }
            TypedExprKind::LetRec { bindings, body } => {
                for (_, _, _, e) in bindings {
                    self.collect_all_referenced_scratch_regions(e, out);
                }
                self.collect_all_referenced_scratch_regions(body, out);
            }
            TypedExprKind::Begin(es)
            | TypedExprKind::Intrinsic { args: es, .. }
            | TypedExprKind::MakeRecord { fields: es, .. }
            | TypedExprKind::MakeVariant { fields: es, .. } => {
                for e in es {
                    self.collect_all_referenced_scratch_regions(e, out);
                }
            }
            TypedExprKind::Match { scrutinee, arms } => {
                self.collect_all_referenced_scratch_regions(scrutinee, out);
                for a in arms {
                    if let Some(g) = &a.guard {
                        self.collect_all_referenced_scratch_regions(g, out);
                    }
                    self.collect_all_referenced_scratch_regions(&a.body, out);
                }
            }
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                self.collect_all_referenced_scratch_regions(enter, out);
                self.collect_all_referenced_scratch_regions(body, out);
                self.collect_all_referenced_scratch_regions(exit, out);
            }
            TypedExprKind::CaptureEnv { bindings } => {
                for b in bindings {
                    let mut v = HashSet::new();
                    self.type_collect_scratch_regions(&b.ty, out, &mut v);
                    if let Some(tainted) = self.scratch_tainted_bindings.get(&b.lookup_id) {
                        out.extend(tainted.iter().copied());
                    }
                }
            }
        }
    }

    fn type_can_hide_scratch_closure(&mut self, ty: &Type, vis: &mut HashSet<TypeId>) -> bool {
        match self.unifier.resolve(ty) {
            Type::Fn { .. }
            | Type::Any
            | Type::Operative
            | Type::Environment
            | Type::Continuation(_)
            | Type::Var(_)
            | Type::GenericParam(_) => true,
            Type::ScratchSlice { .. } => false,
            Type::Cell(e)
            | Type::Buffer(e)
            | Type::Array { elem: e, .. }
            | Type::Slice(e)
            | Type::ReadSlice(e)
            | Type::FrozenBuffer(e)
            | Type::Channel(e)
            | Type::Task(e) => self.type_can_hide_scratch_closure(&e, vis),
            Type::Named { def, args } => {
                if !vis.insert(def) {
                    return false;
                }
                if args.iter().any(|a| self.type_can_hide_scratch_closure(a, vis)) {
                    vis.remove(&def);
                    return true;
                }
                let kind = self.type_defs[def.0 as usize].kind.effective().clone();
                let res = match kind {
                    TypeDefKind::Record(rec) => rec.fields.iter().any(|f| {
                        let fty = Unifier::subst_generic(&f.ty, &args);
                        self.type_can_hide_scratch_closure(&fty, vis)
                    }),
                    TypeDefKind::Sum(sum) => sum.variants.iter().any(|v| {
                        v.fields.iter().any(|f| {
                            let fty = Unifier::subst_generic(f, &args);
                            self.type_can_hide_scratch_closure(&fty, vis)
                        })
                    }),
                    // Sealed imported `Opaque { underlying: None }` has hidden fields that may hold a closure.
                    TypeDefKind::Opaque { .. } => true,
                };
                vis.remove(&def);
                res
            }
            _ => false,
        }
    }

    /// Returns all scratch regions embedded in the *value* produced by `expr`
    /// (directly in its type, via a tainted local binding, or captured by a returned closure/container).
    fn expr_captured_scratch_regions(&mut self, expr: &TypedExpr) -> HashSet<RegionId> {
        let mut out = HashSet::new();
        let mut vis = HashSet::new();
        self.type_collect_scratch_regions(&expr.ty, &mut out, &mut vis);
        match &expr.kind {
            TypedExprKind::Var { id, .. } => {
                if let Some(regs) = self.scratch_tainted_bindings.get(id) {
                    out.extend(regs.iter().copied());
                }
            }
            TypedExprKind::Fn { body, .. } | TypedExprKind::Vau { body, .. } => {
                self.collect_all_referenced_scratch_regions(body, &mut out);
            }
            TypedExprKind::App { callee, args } => {
                if self.type_can_hide_scratch_closure(&expr.ty, &mut HashSet::new()) {
                    out.extend(self.expr_captured_scratch_regions(callee));
                    for a in args {
                        out.extend(self.expr_captured_scratch_regions(a));
                    }
                }
            }
            TypedExprKind::Operate { operative, env, .. } => {
                out.extend(self.expr_captured_scratch_regions(operative));
                out.extend(self.expr_captured_scratch_regions(env));
            }
            TypedExprKind::CaptureEnv { bindings } => {
                for b in bindings {
                    let mut v = HashSet::new();
                    self.type_collect_scratch_regions(&b.ty, &mut out, &mut v);
                    if let Some(regs) = self.scratch_tainted_bindings.get(&b.lookup_id) {
                        out.extend(regs.iter().copied());
                    }
                }
            }
            TypedExprKind::Let { body, .. } | TypedExprKind::LetRec { body, .. } => {
                out.extend(self.expr_captured_scratch_regions(body));
            }
            TypedExprKind::Begin(es) => {
                if let Some(last) = es.last() {
                    out.extend(self.expr_captured_scratch_regions(last));
                }
            }
            TypedExprKind::If { then_branch, else_branch, .. } => {
                out.extend(self.expr_captured_scratch_regions(then_branch));
                out.extend(self.expr_captured_scratch_regions(else_branch));
            }
            TypedExprKind::Match { arms, .. } => {
                for a in arms {
                    out.extend(self.expr_captured_scratch_regions(&a.body));
                }
            }
            TypedExprKind::FieldGet { target, .. } => {
                if self.type_can_hide_scratch_closure(&expr.ty, &mut HashSet::new()) {
                    out.extend(self.expr_captured_scratch_regions(target));
                }
            }
            TypedExprKind::MakeRecord { fields, .. } | TypedExprKind::MakeVariant { fields, .. } => {
                for f in fields {
                    out.extend(self.expr_captured_scratch_regions(f));
                }
            }
            TypedExprKind::Intrinsic { op: Intrinsic::MakeArray, args, .. } => {
                for a in args {
                    out.extend(self.expr_captured_scratch_regions(a));
                }
            }
            TypedExprKind::Intrinsic {
                op:
                    Intrinsic::BufRef
                    | Intrinsic::SliceRef
                    | Intrinsic::FrozenRef
                    | Intrinsic::BufAsSlice
                    | Intrinsic::BufAsReadSlice
                    | Intrinsic::BufFreeze
                    | Intrinsic::SliceSub
                    | Intrinsic::ArrayRef
                    | Intrinsic::CellGet
                    | Intrinsic::Box,
                args,
                ..
            } => {
                if self.type_can_hide_scratch_closure(&expr.ty, &mut HashSet::new()) {
                    for a in args {
                        out.extend(self.expr_captured_scratch_regions(a));
                    }
                }
            }
            TypedExprKind::Try { body, handler, .. } => {
                out.extend(self.expr_captured_scratch_regions(body));
                out.extend(self.expr_captured_scratch_regions(handler));
            }
            TypedExprKind::WithDelimiter { body }
            | TypedExprKind::WithTaskScope { body, .. }
            | TypedExprKind::WithExtent { body, .. } => {
                out.extend(self.expr_captured_scratch_regions(body));
            }
            TypedExprKind::WithScratch { region, body, .. } => {
                let mut inner = self.expr_captured_scratch_regions(body);
                inner.remove(region);
                out.extend(inner);
            }
            TypedExprKind::CallCC { func } => {
                out.extend(self.expr_captured_scratch_regions(func));
            }
            TypedExprKind::TryCast { value, .. } | TypedExprKind::Expect { value, .. } => {
                out.extend(self.expr_captured_scratch_regions(value));
            }
            _ => {}
        }
        out
    }

    /// Post-unification pass verifying:
    /// 1. No `ScratchSlice { region }` escaped its `WithScratch` scope via outer `Type::Var` unification.
    /// 2. All concrete intrinsic operand/result types and isolate sendability are valid after unification.
    /// 3. Mutually recursive `LetRec` and deferred `BigInt` allocations never violate declared effect bounds
    ///    or higher-order callback effect bounds.
    /// Returns the recomputed concrete `EffectSet` of `expr` using finalized binding types.
    fn validate_finalized_expr(
        &mut self,
        expr: &TypedExpr,
        active_regions: &HashSet<RegionId>,
        val_env: &mut HashMap<BindingId, Type>,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> EffectSet {
        let mut regs = HashSet::new();
        self.type_collect_scratch_regions(&expr.ty, &mut regs, &mut HashSet::new());
        for region in regs {
            if !active_regions.contains(&region) && self.reported_escaped_regions.insert(region) {
                diags.push(
                    Diagnostic::error(format!(
                        "scratch slice from region `{region}` cannot escape `with-scratch` scope"
                    ))
                    .with_code("E0210")
                    .with_span(expr.span, "scratch slice escaped via type unification")
                    .with_origin(expr.origin),
                );
            }
        }
        let mut eff = expr.effects;
        match &expr.kind {
            TypedExprKind::Lit(_) | TypedExprKind::Var { .. } => {}
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => {
                let mut saved = Vec::with_capacity(params.len());
                for p in params {
                    let mut pregs = HashSet::new();
                    self.type_collect_scratch_regions(&p.ty, &mut pregs, &mut HashSet::new());
                    for region in pregs {
                        if !active_regions.contains(&region) && self.reported_escaped_regions.insert(region) {
                            diags.push(
                                Diagnostic::error(format!(
                                    "scratch slice from region `{region}` cannot escape `with-scratch` scope"
                                ))
                                .with_code("E0210")
                                .with_span(p.span, "scratch slice escaped via parameter type")
                                .with_origin(expr.origin),
                            );
                        }
                    }
                    saved.push((p.id, val_env.insert(p.id, p.ty.clone())));
                }
                let body_eff = self.validate_finalized_expr(body, active_regions, val_env, syms, diags);
                let body_ty = Self::resolved_expr_ty(body, val_env);
                Self::check_fn_effect_subtyping(ret_ty, &body_ty, body.span, body.origin, diags);
                for (id, prev) in saved {
                    if let Some(t) = prev {
                        val_env.insert(id, t);
                    } else {
                        val_env.remove(&id);
                    }
                }
                let body_key = body.as_ref() as *const TypedExpr as usize;
                let bound_concrete = self
                    .declared_fn_effects
                    .get(&body_key)
                    .copied()
                    .unwrap_or(effect_row.concrete);
                if !body_eff.is_subeffect_of(bound_concrete) {
                    diags.push(
                        Diagnostic::error(format!(
                            "function body has effects `{}`, exceeding declared `{}`",
                            body_eff, bound_concrete
                        ))
                        .with_code("E0220")
                        .with_span(expr.span, "effect exceeds declared bound after finalization")
                        .with_origin(expr.origin),
                    );
                }
                // Closure creation itself only allocates; body effects happen when invoked.
                return expr.effects;
            }
            TypedExprKind::App { callee, args } => {
                eff = eff.union(self.validate_finalized_expr(callee, active_regions, val_env, syms, diags));
                for a in args {
                    eff = eff.union(self.validate_finalized_expr(a, active_regions, val_env, syms, diags));
                }
                let callee_ty = Self::resolved_expr_ty(callee, val_env);
                if let Type::Fn { params, arity, rest, effects: fn_eff, .. } = &callee_ty {
                    eff = eff.union(fn_eff.concrete);
                    let positional = params.len().saturating_sub(arity.keys.len());
                    let required = positional.saturating_sub(arity.optional);
                    let mut idx = 0usize;
                    for param_ty in &params[..required] {
                        if let Some(arg) = args.get(idx) {
                            let arg_ty = Self::resolved_expr_ty(arg, val_env);
                            Self::check_fn_effect_subtyping(param_ty, &arg_ty, arg.span, arg.origin, diags);
                        }
                        idx += 1;
                    }
                    for param_ty in &params[required..positional] {
                        if let (Some(present), Some(arg)) = (args.get(idx), args.get(idx + 1)) {
                            if !matches!(present.kind, TypedExprKind::Lit(TypedLiteral::Bool(false))) {
                                let arg_ty = Self::resolved_expr_ty(arg, val_env);
                                Self::check_fn_effect_subtyping(param_ty, &arg_ty, arg.span, arg.origin, diags);
                            }
                        }
                        idx += 2;
                    }
                    if let Some(rest_ty) = rest {
                        if let Some(rest_arg) = args.get(idx) {
                            let rest_arg_ty = Self::resolved_expr_ty(rest_arg, val_env);
                            match rest_arg_ty {
                                Type::Buffer(act_elem) | Type::ReadSlice(act_elem) => {
                                    Self::check_fn_effect_subtyping(
                                        rest_ty,
                                        &act_elem,
                                        rest_arg.span,
                                        rest_arg.origin,
                                        diags,
                                    );
                                }
                                _ => {}
                            }
                        }
                        idx += 1;
                    }
                    for param_ty in &params[positional..] {
                        if let (Some(present), Some(arg)) = (args.get(idx), args.get(idx + 1)) {
                            if !matches!(present.kind, TypedExprKind::Lit(TypedLiteral::Bool(false))) {
                                let arg_ty = Self::resolved_expr_ty(arg, val_env);
                                Self::check_fn_effect_subtyping(param_ty, &arg_ty, arg.span, arg.origin, diags);
                            }
                        }
                        idx += 2;
                    }
                } else if let Type::Continuation(val_ty) = &callee_ty {
                    if let Some(arg) = args.first() {
                        let arg_ty = Self::resolved_expr_ty(arg, val_env);
                        Self::check_fn_effect_subtyping(val_ty, &arg_ty, arg.span, arg.origin, diags);
                    }
                }
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                eff = eff.union(self.validate_finalized_expr(cond, active_regions, val_env, syms, diags));
                eff = eff.union(self.validate_finalized_expr(then_branch, active_regions, val_env, syms, diags));
                eff = eff.union(self.validate_finalized_expr(else_branch, active_regions, val_env, syms, diags));
                let t_ty = Self::resolved_expr_ty(then_branch, val_env);
                let e_ty = Self::resolved_expr_ty(else_branch, val_env);
                Self::check_fn_effect_subtyping(&expr.ty, &t_ty, then_branch.span, then_branch.origin, diags);
                Self::check_fn_effect_subtyping(&expr.ty, &e_ty, else_branch.span, else_branch.origin, diags);
            }
            TypedExprKind::Let { id, init, body, .. } => {
                eff = eff.union(self.validate_finalized_expr(init, active_regions, val_env, syms, diags));
                let init_ty = Self::resolved_expr_ty(init, val_env);
                let prev = val_env.insert(*id, init_ty);
                eff = eff.union(self.validate_finalized_expr(body, active_regions, val_env, syms, diags));
                if let Some(t) = prev {
                    val_env.insert(*id, t);
                } else {
                    val_env.remove(id);
                }
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut saved = Vec::with_capacity(bindings.len());
                for (bid, _, ty, init) in bindings {
                    let bty = if matches!(init.kind, TypedExprKind::Fn { .. }) {
                        init.ty.clone()
                    } else {
                        ty.clone()
                    };
                    saved.push((*bid, val_env.insert(*bid, bty)));
                }
                for (_, _, ty, init) in bindings {
                    eff = eff.union(self.validate_finalized_expr(init, active_regions, val_env, syms, diags));
                    let init_ty = Self::resolved_expr_ty(init, val_env);
                    Self::check_fn_effect_subtyping(ty, &init_ty, init.span, init.origin, diags);
                }
                eff = eff.union(self.validate_finalized_expr(body, active_regions, val_env, syms, diags));
                for (bid, prev) in saved {
                    if let Some(t) = prev {
                        val_env.insert(bid, t);
                    } else {
                        val_env.remove(&bid);
                    }
                }
            }
            TypedExprKind::Begin(es) => {
                for e in es {
                    eff = eff.union(self.validate_finalized_expr(e, active_regions, val_env, syms, diags));
                }
            }
            TypedExprKind::Intrinsic { op, args, .. } => {
                for a in args {
                    eff = eff.union(self.validate_finalized_expr(a, active_regions, val_env, syms, diags));
                }
                let arg_tys: Vec<&Type> = args.iter().map(|a| &a.ty).collect();
                if let Some((code, msg)) = op.validate_concrete_types(&arg_tys, &expr.ty, &self.type_defs, syms) {
                    let dup_send = code == "E0230"
                        && diags.items().iter().any(|d| {
                            d.code == Some("E0230")
                                && d.labels.iter().any(|l| {
                                    l.span == expr.span || args.iter().any(|a| l.span == a.span)
                                })
                        });
                    if !dup_send {
                        diags.push(
                            Diagnostic::error(msg)
                                .with_code(code)
                                .with_span(expr.span, "")
                                .with_origin(expr.origin),
                        );
                    }
                }
                match op {
                    Intrinsic::CellNew => {
                        if let (Type::Cell(elem), Some(arg)) = (&expr.ty, args.first()) {
                            let arg_ty = Self::resolved_expr_ty(arg, val_env);
                            Self::check_fn_effect_subtyping(elem, &arg_ty, arg.span, arg.origin, diags);
                        }
                    }
                    Intrinsic::CellSet => {
                        if let (Some(cell_arg), Some(val_arg)) = (args.first(), args.get(1)) {
                            if let Type::Cell(elem) = Self::resolved_expr_ty(cell_arg, val_env) {
                                let val_ty = Self::resolved_expr_ty(val_arg, val_env);
                                Self::check_fn_effect_subtyping(&elem, &val_ty, val_arg.span, val_arg.origin, diags);
                            }
                        }
                    }
                    Intrinsic::BufNew => {
                        if let (Type::Buffer(elem), Some(val_arg)) = (&expr.ty, args.get(1)) {
                            let val_ty = Self::resolved_expr_ty(val_arg, val_env);
                            Self::check_fn_effect_subtyping(elem, &val_ty, val_arg.span, val_arg.origin, diags);
                        }
                    }
                    Intrinsic::BufSet | Intrinsic::SliceSet => {
                        if let (Some(cont_arg), Some(val_arg)) = (args.first(), args.get(2)) {
                            match Self::resolved_expr_ty(cont_arg, val_env) {
                                Type::Buffer(elem) | Type::Slice(elem) => {
                                    let val_ty = Self::resolved_expr_ty(val_arg, val_env);
                                    Self::check_fn_effect_subtyping(&elem, &val_ty, val_arg.span, val_arg.origin, diags);
                                }
                                _ => {}
                            }
                        }
                    }
                    Intrinsic::SliceCopy => {
                        if let (Some(dst_arg), Some(src_arg)) = (args.first(), args.get(1)) {
                            if let Type::Slice(dst_elem) = Self::resolved_expr_ty(dst_arg, val_env) {
                                let src_elem = match Self::resolved_expr_ty(src_arg, val_env) {
                                    Type::Slice(e)
                                    | Type::ReadSlice(e)
                                    | Type::Buffer(e)
                                    | Type::FrozenBuffer(e) => Some(e),
                                    _ => None,
                                };
                                if let Some(src_elem) = src_elem {
                                    Self::check_fn_effect_subtyping(&dst_elem, &src_elem, src_arg.span, src_arg.origin, diags);
                                }
                            }
                        }
                    }
                    Intrinsic::SliceFill => {
                        if let (Some(cont_arg), Some(val_arg)) = (args.first(), args.get(1)) {
                            if let Type::Slice(elem) = Self::resolved_expr_ty(cont_arg, val_env) {
                                let val_ty = Self::resolved_expr_ty(val_arg, val_env);
                                Self::check_fn_effect_subtyping(&elem, &val_ty, val_arg.span, val_arg.origin, diags);
                            }
                        }
                    }
                    Intrinsic::MakeArray => {
                        if let (Type::Array { elem, .. }, Some(val_arg)) = (&expr.ty, args.first()) {
                            let val_ty = Self::resolved_expr_ty(val_arg, val_env);
                            Self::check_fn_effect_subtyping(elem, &val_ty, val_arg.span, val_arg.origin, diags);
                        }
                    }
                    Intrinsic::ArraySet => {
                        if let (Some(arr_arg), Some(val_arg)) = (args.first(), args.last()) {
                            if args.len() >= 2 {
                                if let Type::Array { elem, .. } = Self::resolved_expr_ty(arr_arg, val_env) {
                                    let val_ty = Self::resolved_expr_ty(val_arg, val_env);
                                    Self::check_fn_effect_subtyping(&elem, &val_ty, val_arg.span, val_arg.origin, diags);
                                }
                            }
                        }
                    }
                    Intrinsic::ChanSend => {
                        if let (Some(ch_arg), Some(val_arg)) = (args.first(), args.get(1)) {
                            if let Type::Channel(elem) = Self::resolved_expr_ty(ch_arg, val_env) {
                                let val_ty = Self::resolved_expr_ty(val_arg, val_env);
                                Self::check_fn_effect_subtyping(&elem, &val_ty, val_arg.span, val_arg.origin, diags);
                            }
                        }
                    }
                    _ => {}
                }
                if *op == Intrinsic::SpawnIsolate {
                    if let Some(thunk) = args.first() {
                        self.validate_isolate_thunk_finalized(thunk, val_env, syms, diags);
                    }
                }
            }
            TypedExprKind::MakeRecord { type_id, type_args, fields } => {
                for f in fields {
                    eff = eff.union(self.validate_finalized_expr(f, active_regions, val_env, syms, diags));
                }
                if let Some(td) = self.type_defs.get(type_id.0 as usize) {
                    if let TypeDefKind::Record(rec) = td.kind.effective() {
                        for (fdef, fexpr) in rec.fields.iter().zip(fields.iter()) {
                            let exp_ty = Unifier::subst_generic(&fdef.ty, type_args);
                            let act_ty = Self::resolved_expr_ty(fexpr, val_env);
                            Self::check_fn_effect_subtyping(&exp_ty, &act_ty, fexpr.span, fexpr.origin, diags);
                        }
                    }
                }
            }
            TypedExprKind::MakeVariant { type_id, type_args, tag, fields } => {
                for f in fields {
                    eff = eff.union(self.validate_finalized_expr(f, active_regions, val_env, syms, diags));
                }
                if let Some(td) = self.type_defs.get(type_id.0 as usize) {
                    if let TypeDefKind::Sum(sum) = td.kind.effective() {
                        if let Some(vdef) = sum.variants.iter().find(|v| v.tag == *tag) {
                            for (fty, fexpr) in vdef.fields.iter().zip(fields.iter()) {
                                let exp_ty = Unifier::subst_generic(fty, type_args);
                                let act_ty = Self::resolved_expr_ty(fexpr, val_env);
                                Self::check_fn_effect_subtyping(&exp_ty, &act_ty, fexpr.span, fexpr.origin, diags);
                            }
                        }
                    }
                }
            }
            TypedExprKind::FieldGet { target, .. } => {
                eff = eff.union(self.validate_finalized_expr(target, active_regions, val_env, syms, diags));
            }
            TypedExprKind::FieldSet { target, type_id, field_idx, value } => {
                eff = eff.union(self.validate_finalized_expr(target, active_regions, val_env, syms, diags));
                eff = eff.union(self.validate_finalized_expr(value, active_regions, val_env, syms, diags));
                if let Some(td) = self.type_defs.get(type_id.0 as usize) {
                    if let TypeDefKind::Record(rec) = td.kind.effective() {
                        if let Some(fdef) = rec.fields.get(*field_idx) {
                            let targs: &[Type] = match &target.ty {
                                Type::Named { args, .. } => args,
                                _ => &[],
                            };
                            let exp_ty = Unifier::subst_generic(&fdef.ty, targs);
                            let act_ty = Self::resolved_expr_ty(value, val_env);
                            Self::check_fn_effect_subtyping(&exp_ty, &act_ty, value.span, value.origin, diags);
                        }
                    }
                }
            }
            TypedExprKind::Match { scrutinee, arms } => {
                eff = eff.union(self.validate_finalized_expr(scrutinee, active_regions, val_env, syms, diags));
                for a in arms {
                    let mut pat_bindings = Vec::new();
                    Self::collect_pattern_var_types(&a.pattern, &scrutinee.ty, &self.type_defs, &mut pat_bindings);
                    let mut saved = Vec::with_capacity(pat_bindings.len());
                    for (bid, bty) in pat_bindings {
                        saved.push((bid, val_env.insert(bid, bty)));
                    }
                    if let Some(ref g) = a.guard {
                        eff = eff.union(self.validate_finalized_expr(g, active_regions, val_env, syms, diags));
                    }
                    eff = eff.union(self.validate_finalized_expr(&a.body, active_regions, val_env, syms, diags));
                    let arm_ty = Self::resolved_expr_ty(&a.body, val_env);
                    Self::check_fn_effect_subtyping(&expr.ty, &arm_ty, a.body.span, a.body.origin, diags);
                    for (bid, prev) in saved {
                        if let Some(t) = prev {
                            val_env.insert(bid, t);
                        } else {
                            val_env.remove(&bid);
                        }
                    }
                }
            }
            TypedExprKind::Raise(v)
            | TypedExprKind::TryCast { value: v, .. }
            | TypedExprKind::Expect { value: v, .. } => {
                eff = eff.union(self.validate_finalized_expr(v, active_regions, val_env, syms, diags));
            }
            TypedExprKind::CallCC { func } => {
                eff = eff.union(self.validate_finalized_expr(func, active_regions, val_env, syms, diags));
                let fn_ty = Self::resolved_expr_ty(func, val_env);
                if let Type::Fn { effects: fn_eff, .. } = &fn_ty {
                    eff = eff.union(fn_eff.concrete);
                }
            }
            TypedExprKind::WithDelimiter { body } => {
                let body_eff = self.validate_finalized_expr(body, active_regions, val_env, syms, diags);
                let body_ty = Self::resolved_expr_ty(body, val_env);
                Self::check_fn_effect_subtyping(&expr.ty, &body_ty, body.span, body.origin, diags);
                eff = eff.union(body_eff.without(EffectSet::CAPTURE));
            }
            TypedExprKind::WithTaskScope { scope_id, body, .. } => {
                let prev = val_env.insert(*scope_id, Type::TaskScope);
                eff = eff.union(self.validate_finalized_expr(body, active_regions, val_env, syms, diags));
                let body_ty = Self::resolved_expr_ty(body, val_env);
                Self::check_fn_effect_subtyping(&expr.ty, &body_ty, body.span, body.origin, diags);
                if let Some(t) = prev {
                    val_env.insert(*scope_id, t);
                } else {
                    val_env.remove(scope_id);
                }
            }
            TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
                let mut saved = Vec::with_capacity(syntax_params.len() + 1);
                for (sid, _) in syntax_params {
                    saved.push((*sid, val_env.insert(*sid, Type::Syntax)));
                }
                saved.push((env_param.0, val_env.insert(env_param.0, Type::Environment)));
                let body_eff = self.validate_finalized_expr(body, active_regions, val_env, syms, diags);
                if body_eff.contains(Effect::Capture) || body_eff.contains(Effect::Suspend) {
                    let dup = diags.items().iter().any(|d| {
                        d.code == Some("E0220") && d.labels.iter().any(|l| l.span == body.span)
                    });
                    if !dup {
                        diags.push(
                            Diagnostic::error("operative body cannot have Capture or Suspend effects")
                                .with_code("E0220")
                                .with_span(body.span, "Capture/Suspend not allowed inside `vau`")
                                .with_origin(body.origin),
                        );
                    }
                }
                for (bid, prev) in saved {
                    if let Some(t) = prev {
                        val_env.insert(bid, t);
                    } else {
                        val_env.remove(&bid);
                    }
                }
                return expr.effects;
            }
            TypedExprKind::Try { body, err_id, err_ty, handler, .. } => {
                let mut body_eff = self.validate_finalized_expr(body, active_regions, val_env, syms, diags);
                let body_ty = Self::resolved_expr_ty(body, val_env);
                Self::check_fn_effect_subtyping(&expr.ty, &body_ty, body.span, body.origin, diags);
                if *err_ty == Type::Any {
                    body_eff = body_eff.without(EffectSet::RAISE);
                }
                let prev = val_env.insert(*err_id, err_ty.clone());
                let handler_eff = self.validate_finalized_expr(handler, active_regions, val_env, syms, diags);
                let handler_ty = Self::resolved_expr_ty(handler, val_env);
                Self::check_fn_effect_subtyping(&expr.ty, &handler_ty, handler.span, handler.origin, diags);
                if let Some(t) = prev {
                    val_env.insert(*err_id, t);
                } else {
                    val_env.remove(err_id);
                }
                eff = eff.union(body_eff).union(handler_eff);
            }
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                eff = eff.union(self.validate_finalized_expr(enter, active_regions, val_env, syms, diags));
                eff = eff.union(self.validate_finalized_expr(body, active_regions, val_env, syms, diags));
                eff = eff.union(self.validate_finalized_expr(exit, active_regions, val_env, syms, diags));
                for hook in [enter.as_ref(), body.as_ref(), exit.as_ref()] {
                    let hty = Self::resolved_expr_ty(hook, val_env);
                    if let Type::Fn { effects: fn_eff, .. } = &hty {
                        eff = eff.union(fn_eff.concrete);
                    }
                }
            }
            TypedExprKind::WithScratch { region, buf_id, elem_ty, len, body, .. } => {
                eff = eff.union(self.validate_finalized_expr(len, active_regions, val_env, syms, diags));
                let mut inner = active_regions.clone();
                inner.insert(*region);
                let prev = val_env.insert(
                    *buf_id,
                    Type::ScratchSlice { region: *region, elem: Box::new(elem_ty.clone()) },
                );
                let body_eff = self.validate_finalized_expr(body, &inner, val_env, syms, diags);
                if body_eff.contains(Effect::Suspend) {
                    let dup = diags.items().iter().any(|d| {
                        d.code == Some("E0222") && d.labels.iter().any(|l| l.span == expr.span)
                    });
                    if !dup {
                        diags.push(
                            Diagnostic::error(
                                "cannot suspend (yield/await/channel wait) inside a `with-scratch` region",
                            )
                            .with_code("E0222")
                            .with_span(expr.span, "suspension inside with-scratch after effect resolution")
                            .with_origin(expr.origin),
                        );
                    }
                }
                eff = eff.union(body_eff);
                let body_ty = Self::resolved_expr_ty(body, val_env);
                Self::check_fn_effect_subtyping(&expr.ty, &body_ty, body.span, body.origin, diags);
                if let Some(t) = prev {
                    val_env.insert(*buf_id, t);
                } else {
                    val_env.remove(buf_id);
                }
            }
            TypedExprKind::Operate { operative, env, .. } => {
                eff = eff.union(self.validate_finalized_expr(operative, active_regions, val_env, syms, diags));
                eff = eff.union(self.validate_finalized_expr(env, active_regions, val_env, syms, diags));
            }
            TypedExprKind::CaptureEnv { bindings } => {
                for b in bindings {
                    let mut bregs = HashSet::new();
                    self.type_collect_scratch_regions(&b.ty, &mut bregs, &mut HashSet::new());
                    if let Some(tainted) = self.scratch_tainted_bindings.get(&b.lookup_id) {
                        bregs.extend(tainted.iter().copied());
                    }
                    for region in bregs {
                        if self.reported_escaped_regions.insert(region) {
                            diags.push(
                                Diagnostic::error(format!(
                                    "scratch slice from region `{region}` cannot be captured in a first-class environment"
                                ))
                                .with_code("E0210")
                                .with_span(expr.span, "scratch slice captured in environment")
                                .with_origin(expr.origin),
                            );
                        }
                    }
                }
            }
        }
        eff
    }

    fn find_eager_uninit_ref(
        expr: &CoreExpr,
        uninit: &HashSet<BindingId>,
    ) -> Option<(SymbolId, Span, OriginId)> {
        if uninit.is_empty() {
            return None;
        }
        match &expr.kind {
            CoreExprKind::Var { id, name } if uninit.contains(id) => Some((*name, expr.span, expr.origin)),
            CoreExprKind::Var { .. } | CoreExprKind::Lit(_) | CoreExprKind::Fn { .. } | CoreExprKind::Vau { .. } => None,
            CoreExprKind::Ann { expr: e, .. }
            | CoreExprKind::FieldGet { target: e, .. }
            | CoreExprKind::Raise(e)
            | CoreExprKind::WithDelimiter { body: e }
            | CoreExprKind::CallCC { func: e }
            | CoreExprKind::WithTaskScope { body: e, .. }
            | CoreExprKind::TryCast { value: e, .. }
            | CoreExprKind::Expect { value: e, .. } => Self::find_eager_uninit_ref(e, uninit),
            CoreExprKind::App { callee, args, keywords } => Self::find_eager_uninit_ref(callee, uninit)
                .or_else(|| args.iter().find_map(|a| Self::find_eager_uninit_ref(a, uninit)))
                .or_else(|| keywords.iter().find_map(|(_, a)| Self::find_eager_uninit_ref(a, uninit))),
            CoreExprKind::If { cond, then_branch, else_branch } => Self::find_eager_uninit_ref(cond, uninit)
                .or_else(|| Self::find_eager_uninit_ref(then_branch, uninit))
                .or_else(|| Self::find_eager_uninit_ref(else_branch, uninit)),
            CoreExprKind::Let { init, body, .. }
            | CoreExprKind::FieldSet { target: init, value: body, .. }
            | CoreExprKind::Try { body: init, handler: body, .. }
            | CoreExprKind::WithScratch { len: init, body, .. }
            | CoreExprKind::Operate { operative: init, env: body, .. } => {
                Self::find_eager_uninit_ref(init, uninit).or_else(|| Self::find_eager_uninit_ref(body, uninit))
            }
            CoreExprKind::LetRec { bindings, body } => bindings
                .iter()
                .find_map(|(_, _, _, e)| Self::find_eager_uninit_ref(e, uninit))
                .or_else(|| Self::find_eager_uninit_ref(body, uninit)),
            CoreExprKind::Begin(es)
            | CoreExprKind::Intrinsic { args: es, .. }
            | CoreExprKind::MakeRecord { fields: es, .. }
            | CoreExprKind::MakeVariant { fields: es, .. } => {
                es.iter().find_map(|e| Self::find_eager_uninit_ref(e, uninit))
            }
            CoreExprKind::Match { scrutinee, arms } => Self::find_eager_uninit_ref(scrutinee, uninit).or_else(|| {
                arms.iter().find_map(|a| {
                    a.guard
                        .as_ref()
                        .and_then(|g| Self::find_eager_uninit_ref(g, uninit))
                        .or_else(|| Self::find_eager_uninit_ref(&a.body, uninit))
                })
            }),
            CoreExprKind::WithExtent { enter, body, exit, .. } => Self::find_eager_uninit_ref(enter, uninit)
                .or_else(|| Self::find_eager_uninit_ref(body, uninit))
                .or_else(|| Self::find_eager_uninit_ref(exit, uninit)),
            CoreExprKind::CaptureEnv { bindings } => bindings
                .iter()
                .find(|(lookup_id, _, _)| uninit.contains(lookup_id))
                .map(|(_, _, name)| (*name, expr.span, expr.origin)),
        }
    }

    fn collect_type_unify_eff_vars(
        ty: &Type,
        unifier: &mut Unifier,
        out: &mut Vec<EffectVarId>,
    ) {
        if let Type::Fn { effects, .. } = unifier.resolve(ty) {
            let resolved = unifier.resolve_effect_row(&effects);
            for v in resolved.vars {
                if (v.0 & (1 << 31)) != 0 && !out.contains(&v) {
                    out.push(v);
                }
            }
        }
    }

    fn collect_expr_unify_eff_vars(
        expr: &TypedExpr,
        unifier: &mut Unifier,
        out: &mut Vec<EffectVarId>,
    ) {
        match &expr.kind {
            TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
            // Creating a closure/operative does not execute its body yet.
            TypedExprKind::Fn { .. } | TypedExprKind::Vau { .. } => {}
            // `WithDelimiter` masks `Capture`; remaining effects are propagated accurately during `finalize_expr`.
            TypedExprKind::WithDelimiter { .. } => {}
            TypedExprKind::App { callee, args } => {
                Self::collect_type_unify_eff_vars(&callee.ty, unifier, out);
                Self::collect_expr_unify_eff_vars(callee, unifier, out);
                for a in args {
                    Self::collect_expr_unify_eff_vars(a, unifier, out);
                }
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                Self::collect_expr_unify_eff_vars(cond, unifier, out);
                Self::collect_expr_unify_eff_vars(then_branch, unifier, out);
                Self::collect_expr_unify_eff_vars(else_branch, unifier, out);
            }
            TypedExprKind::Try { body, err_ty, handler, .. } => {
                if *err_ty != Type::Any {
                    Self::collect_expr_unify_eff_vars(body, unifier, out);
                }
                Self::collect_expr_unify_eff_vars(handler, unifier, out);
            }
            TypedExprKind::Let { init, body, .. }
            | TypedExprKind::FieldSet { target: init, value: body, .. }
            | TypedExprKind::WithScratch { len: init, body, .. }
            | TypedExprKind::Operate { operative: init, env: body, .. } => {
                Self::collect_expr_unify_eff_vars(init, unifier, out);
                Self::collect_expr_unify_eff_vars(body, unifier, out);
            }
            TypedExprKind::LetRec { bindings, body } => {
                for (_, _, _, init) in bindings {
                    Self::collect_expr_unify_eff_vars(init, unifier, out);
                }
                Self::collect_expr_unify_eff_vars(body, unifier, out);
            }
            TypedExprKind::Begin(es)
            | TypedExprKind::Intrinsic { args: es, .. }
            | TypedExprKind::MakeRecord { fields: es, .. }
            | TypedExprKind::MakeVariant { fields: es, .. } => {
                for e in es {
                    Self::collect_expr_unify_eff_vars(e, unifier, out);
                }
            }
            TypedExprKind::FieldGet { target, .. }
            | TypedExprKind::Raise(target)
            | TypedExprKind::WithTaskScope { body: target, .. }
            | TypedExprKind::TryCast { value: target, .. }
            | TypedExprKind::Expect { value: target, .. } => {
                Self::collect_expr_unify_eff_vars(target, unifier, out);
            }
            TypedExprKind::CallCC { func } => {
                Self::collect_type_unify_eff_vars(&func.ty, unifier, out);
                Self::collect_expr_unify_eff_vars(func, unifier, out);
            }
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                for hook in [enter.as_ref(), body.as_ref(), exit.as_ref()] {
                    Self::collect_type_unify_eff_vars(&hook.ty, unifier, out);
                    Self::collect_expr_unify_eff_vars(hook, unifier, out);
                }
            }
            TypedExprKind::Match { scrutinee, arms } => {
                Self::collect_expr_unify_eff_vars(scrutinee, unifier, out);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        Self::collect_expr_unify_eff_vars(g, unifier, out);
                    }
                    Self::collect_expr_unify_eff_vars(&arm.body, unifier, out);
                }
            }
        }
    }

    /// Check that every free variable captured by a `spawn-isolate` thunk is sendable.
    fn check_scratch_closure_invocation(&mut self, callee: &TypedExpr, diags: &mut DiagnosticBag) {
        let callee_is_locally_checked_fn = match &callee.kind {
            TypedExprKind::Fn { .. } => true,
            TypedExprKind::Var { id, .. } => {
                let captured = self.expr_captured_scratch_regions(callee);
                self.checked_fn_regions.get(id).is_some_and(|checked_regs| {
                    captured
                        .iter()
                        .filter(|r| self.active_scratch_regions.contains(r))
                        .all(|r| checked_regs.contains(r))
                })
            }
            _ => false,
        };
        if !callee_is_locally_checked_fn {
            let captured = self.expr_captured_scratch_regions(callee);
            if captured.iter().any(|r| self.active_scratch_regions.contains(r)) {
                diags.push(
                    Diagnostic::error(
                        "cannot invoke an effectful closure capturing a `with-scratch` slice through an external factory that may escape it",
                    )
                    .with_code("E0210")
                    .with_span(callee.span, "scratch-capturing callee may escape scratch slice")
                    .with_origin(callee.origin),
                );
            }
        }
    }

    fn type_has_effect_vars(ty: &Type) -> bool {
        match ty {
            Type::Fn { params, rest, ret, effects, .. } => {
                !effects.vars.is_empty()
                    || params.iter().any(Self::type_has_effect_vars)
                    || rest.as_deref().is_some_and(Self::type_has_effect_vars)
                    || Self::type_has_effect_vars(ret)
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
            | Type::Task(t) => Self::type_has_effect_vars(t),
            Type::Named { args, .. } => args.iter().any(Self::type_has_effect_vars),
            _ => false,
        }
    }

    fn resolved_expr_ty(expr: &TypedExpr, val_env: &HashMap<BindingId, Type>) -> Type {
        match &expr.kind {
            TypedExprKind::Var { id, .. } => val_env
                .get(id)
                .filter(|t| !t.has_generic_or_var() && !Self::type_has_effect_vars(t))
                .cloned()
                .unwrap_or_else(|| expr.ty.clone()),
            TypedExprKind::Begin(es) => es
                .last()
                .map(|last| Self::resolved_expr_ty(last, val_env))
                .unwrap_or_else(|| expr.ty.clone()),
            TypedExprKind::Let { id, init, body, .. } => {
                let mut inner = val_env.clone();
                let init_ty = Self::resolved_expr_ty(init, val_env);
                inner.insert(*id, init_ty);
                Self::resolved_expr_ty(body, &inner)
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut inner = val_env.clone();
                for (bid, _, ty, init) in bindings {
                    let bty = if matches!(init.kind, TypedExprKind::Fn { .. }) {
                        init.ty.clone()
                    } else {
                        ty.clone()
                    };
                    inner.insert(*bid, bty);
                }
                Self::resolved_expr_ty(body, &inner)
            }
            TypedExprKind::WithDelimiter { body } => Self::resolved_expr_ty(body, val_env),
            TypedExprKind::WithTaskScope { scope_id, body, .. } => {
                let mut inner = val_env.clone();
                inner.insert(*scope_id, Type::TaskScope);
                Self::resolved_expr_ty(body, &inner)
            }
            TypedExprKind::WithScratch { region, buf_id, elem_ty, body, .. } => {
                let mut inner = val_env.clone();
                inner.insert(
                    *buf_id,
                    Type::ScratchSlice { region: *region, elem: Box::new(elem_ty.clone()) },
                );
                Self::resolved_expr_ty(body, &inner)
            }
            _ => expr.ty.clone(),
        }
    }

    fn check_row_subeffect(
        allowed: &EffectRow,
        actual: &EffectRow,
        span: Span,
        origin: OriginId,
        diags: &mut DiagnosticBag,
    ) {
        let concrete_ok = actual.concrete.is_subeffect_of(allowed.concrete);
        let vars_ok = actual.vars.iter().all(|v| allowed.vars.contains(v));
        if !concrete_ok || !vars_ok {
            let already = diags.items().iter().any(|d| {
                d.code == Some("E0220") && d.labels.iter().any(|l| l.span == span)
            });
            if !already {
                diags.push(
                    Diagnostic::error(format!(
                        "function has effects `{}`, exceeding expected `{}`",
                        actual.concrete, allowed.concrete
                    ))
                    .with_code("E0220")
                    .with_span(span, "effect exceeds expected bound after finalization")
                    .with_origin(origin),
                );
            }
        }
    }

    fn check_fn_effect_subtyping_inner(
        exp: &Type,
        act: &Type,
        variance: i8,
        span: Span,
        origin: OriginId,
        diags: &mut DiagnosticBag,
    ) {
        match (exp, act) {
            (
                Type::Fn {
                    params: ep,
                    rest: er,
                    ret: eret,
                    effects: eeff,
                    ..
                },
                Type::Fn {
                    params: ap,
                    rest: ar,
                    ret: aret,
                    effects: aeff,
                    ..
                },
            ) => {
                if variance >= 0 {
                    Self::check_row_subeffect(eeff, aeff, span, origin, diags);
                }
                if variance <= 0 {
                    Self::check_row_subeffect(aeff, eeff, span, origin, diags);
                }
                Self::check_fn_effect_subtyping_inner(eret, aret, variance, span, origin, diags);
                for (p1, p2) in ep.iter().zip(ap.iter()) {
                    Self::check_fn_effect_subtyping_inner(p1, p2, -variance, span, origin, diags);
                }
                if let (Some(r1), Some(r2)) = (er, ar) {
                    Self::check_fn_effect_subtyping_inner(r1, r2, -variance, span, origin, diags);
                }
            }
            (Type::Cell(a), Type::Cell(b))
            | (Type::Buffer(a), Type::Buffer(b))
            | (Type::Slice(a), Type::Slice(b))
            | (Type::Channel(a), Type::Channel(b)) => {
                Self::check_fn_effect_subtyping_inner(a, b, 0, span, origin, diags);
            }
            (Type::Array { elem: a, .. }, Type::Array { elem: b, .. }) => {
                Self::check_fn_effect_subtyping_inner(a, b, 0, span, origin, diags);
            }
            (Type::ReadSlice(a), Type::ReadSlice(b))
            | (Type::FrozenBuffer(a), Type::FrozenBuffer(b))
            | (Type::Task(a), Type::Task(b)) => {
                Self::check_fn_effect_subtyping_inner(a, b, variance, span, origin, diags);
            }
            (Type::Continuation(a), Type::Continuation(b)) => {
                Self::check_fn_effect_subtyping_inner(a, b, -variance, span, origin, diags);
            }
            (Type::Named { def: d1, args: a1 }, Type::Named { def: d2, args: a2 }) if d1 == d2 => {
                for (t1, t2) in a1.iter().zip(a2.iter()) {
                    Self::check_fn_effect_subtyping_inner(t1, t2, 0, span, origin, diags);
                }
            }
            _ => {}
        }
    }

    fn check_fn_effect_subtyping(
        exp: &Type,
        act: &Type,
        span: Span,
        origin: OriginId,
        diags: &mut DiagnosticBag,
    ) {
        Self::check_fn_effect_subtyping_inner(exp, act, 1, span, origin, diags);
    }

    fn collect_pattern_var_types(
        pat: &TypedPattern,
        ty: &Type,
        defs: &[TypeDef],
        out: &mut Vec<(BindingId, Type)>,
    ) {
        match pat {
            TypedPattern::Bind(id) => out.push((*id, ty.clone())),
            TypedPattern::Record(fields) => {
                if let Type::Named { def, args } = ty {
                    if let Some(td) = defs.get(def.0 as usize) {
                        if let TypeDefKind::Record(rec) = td.kind.effective() {
                            for (idx, sub) in fields {
                                if let Some(fdef) = rec.fields.get(*idx) {
                                    let fty = Unifier::subst_generic(&fdef.ty, args);
                                    Self::collect_pattern_var_types(sub, &fty, defs, out);
                                }
                            }
                        }
                    }
                }
            }
            TypedPattern::Variant { tag, fields } => {
                if let Type::Named { def, args } = ty {
                    if let Some(td) = defs.get(def.0 as usize) {
                        if let TypeDefKind::Sum(sum) = td.kind.effective() {
                            if let Some(vdef) = sum.variants.iter().find(|v| v.tag == *tag) {
                                for (fty, sub) in vdef.fields.iter().zip(fields.iter()) {
                                    let sfty = Unifier::subst_generic(fty, args);
                                    Self::collect_pattern_var_types(sub, &sfty, defs, out);
                                }
                            }
                        }
                    }
                }
            }
            TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
        }
    }

    fn check_isolate_captures_sendable(
        &mut self,
        thunk: &TypedExpr,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        let mut bound = HashSet::new();
        let mut free_vars: Vec<(BindingId, SymbolId, Span, OriginId)> = Vec::new();
        collect_free_typed_vars(thunk, &mut bound, &mut free_vars);
        let mut seen = HashSet::new();
        for (bid, name, vspan, vorig) in free_vars {
            if !seen.insert(bid) {
                continue;
            }
            let Some(scheme) = self.env.get(&bid).cloned() else {
                continue;
            };
            let resolved = self.unifier.resolve(&scheme.ty);
            // Closed top-level function definitions are direct code symbols, not captured heap state.
            if self.top_level_bindings.contains(&bid) && matches!(resolved, Type::Fn { .. }) {
                continue;
            }
            if !self.is_type_sendable(&resolved) {
                let display = self.unifier.finalize(&resolved);
                diags.push(
                    Diagnostic::error(format!(
                        "isolate thunk cannot capture non-sendable binding `{}` of type `{}`",
                        syms.resolve(name),
                        display.format(syms, &self.type_defs)
                    ))
                    .with_code("E0230")
                    .with_span(vspan, "non-sendable isolate capture")
                    .with_origin(vorig),
                );
            }
        }
    }

    fn expr_invokes_effect_var(
        expr: &TypedExpr,
        target: EffectVarId,
        unifier: &mut Unifier,
    ) -> bool {
        let fn_has_var = |ty: &Type, u: &mut Unifier| -> bool {
            if let Type::Fn { effects, .. } = u.resolve(ty) {
                u.resolve_effect_row(&effects).vars.contains(&target)
            } else {
                false
            }
        };
        match &expr.kind {
            TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::Fn { .. }
            | TypedExprKind::Vau { .. } | TypedExprKind::CaptureEnv { .. } => false,
            TypedExprKind::App { callee, args } => {
                fn_has_var(&callee.ty, unifier)
                    || Self::expr_invokes_effect_var(callee, target, unifier)
                    || args.iter().any(|a| Self::expr_invokes_effect_var(a, target, unifier))
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                Self::expr_invokes_effect_var(cond, target, unifier)
                    || Self::expr_invokes_effect_var(then_branch, target, unifier)
                    || Self::expr_invokes_effect_var(else_branch, target, unifier)
            }
            TypedExprKind::Let { init, body, .. } => {
                Self::expr_invokes_effect_var(init, target, unifier)
                    || Self::expr_invokes_effect_var(body, target, unifier)
            }
            TypedExprKind::LetRec { bindings, body } => {
                bindings.iter().any(|(_, _, _, init)| Self::expr_invokes_effect_var(init, target, unifier))
                    || Self::expr_invokes_effect_var(body, target, unifier)
            }
            TypedExprKind::Begin(es)
            | TypedExprKind::Intrinsic { args: es, .. }
            | TypedExprKind::MakeRecord { fields: es, .. }
            | TypedExprKind::MakeVariant { fields: es, .. } => {
                es.iter().any(|e| Self::expr_invokes_effect_var(e, target, unifier))
            }
            TypedExprKind::FieldGet { target: t, .. }
            | TypedExprKind::Raise(t)
            | TypedExprKind::WithDelimiter { body: t }
            | TypedExprKind::WithTaskScope { body: t, .. }
            | TypedExprKind::TryCast { value: t, .. }
            | TypedExprKind::Expect { value: t, .. } => Self::expr_invokes_effect_var(t, target, unifier),
            TypedExprKind::CallCC { func } => {
                fn_has_var(&func.ty, unifier) || Self::expr_invokes_effect_var(func, target, unifier)
            }
            TypedExprKind::FieldSet { target: t, value, .. } => {
                Self::expr_invokes_effect_var(t, target, unifier)
                    || Self::expr_invokes_effect_var(value, target, unifier)
            }
            TypedExprKind::Match { scrutinee, arms } => {
                Self::expr_invokes_effect_var(scrutinee, target, unifier)
                    || arms.iter().any(|arm| {
                        arm.guard.as_ref().is_some_and(|g| Self::expr_invokes_effect_var(g, target, unifier))
                            || Self::expr_invokes_effect_var(&arm.body, target, unifier)
                    })
            }
            TypedExprKind::Try { body, handler, .. } => {
                Self::expr_invokes_effect_var(body, target, unifier)
                    || Self::expr_invokes_effect_var(handler, target, unifier)
            }
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                fn_has_var(&enter.ty, unifier)
                    || fn_has_var(&body.ty, unifier)
                    || fn_has_var(&exit.ty, unifier)
                    || Self::expr_invokes_effect_var(enter, target, unifier)
                    || Self::expr_invokes_effect_var(body, target, unifier)
                    || Self::expr_invokes_effect_var(exit, target, unifier)
            }
            TypedExprKind::WithScratch { len, body, .. } => {
                Self::expr_invokes_effect_var(len, target, unifier)
                    || Self::expr_invokes_effect_var(body, target, unifier)
            }
            TypedExprKind::Operate { operative, env, .. } => {
                Self::expr_invokes_effect_var(operative, target, unifier)
                    || Self::expr_invokes_effect_var(env, target, unifier)
            }
        }
    }

    fn validate_isolate_thunk_finalized(
        &self,
        thunk: &TypedExpr,
        val_env: &mut HashMap<BindingId, Type>,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        let push_e0230 = |diags: &mut DiagnosticBag, msg: String, span: Span, origin: OriginId| {
            let dup = diags.items().iter().any(|d| {
                d.code == Some("E0230") && d.labels.iter().any(|l| l.span == span)
            });
            if !dup {
                diags.push(
                    Diagnostic::error(msg)
                        .with_code("E0230")
                        .with_span(span, "non-sendable isolate capture")
                        .with_origin(origin),
                );
            }
        };
        match &thunk.kind {
            TypedExprKind::Fn { .. } => {
                let mut bound = HashSet::new();
                let mut free_vars: Vec<(BindingId, SymbolId, Span, OriginId)> = Vec::new();
                collect_free_typed_vars(thunk, &mut bound, &mut free_vars);
                let mut seen = HashSet::new();
                for (bid, name, vspan, vorig) in free_vars {
                    if !seen.insert(bid) {
                        continue;
                    }
                    let Some(ty) = val_env.get(&bid) else {
                        continue;
                    };
                    if self.top_level_bindings.contains(&bid) && matches!(ty, Type::Fn { .. }) {
                        if self.non_sendable_top_level_fns.contains(&bid) {
                            push_e0230(
                                diags,
                                format!(
                                    "isolate thunk cannot call top-level function `{}` that accesses non-sendable global state",
                                    syms.resolve(name)
                                ),
                                vspan,
                                vorig,
                            );
                        }
                        continue;
                    }
                    if !ty.is_sendable(&self.type_defs) {
                        push_e0230(
                            diags,
                            format!(
                                "isolate thunk cannot capture non-sendable binding `{}` of type `{}`",
                                syms.resolve(name),
                                ty.format(syms, &self.type_defs)
                            ),
                            vspan,
                            vorig,
                        );
                    }
                }
            }
            TypedExprKind::Var { id, name, .. } => {
                if self.top_level_bindings.contains(id) && matches!(val_env.get(id), Some(Type::Fn { .. })) {
                    if self.non_sendable_top_level_fns.contains(id) {
                        push_e0230(
                            diags,
                            format!(
                                "isolate thunk `{}` accesses non-sendable global state",
                                syms.resolve(*name)
                            ),
                            thunk.span,
                            thunk.origin,
                        );
                    }
                } else {
                    push_e0230(
                        diags,
                        format!(
                            "isolate thunk `{}` is not a statically sendable function literal or closed top-level function",
                            syms.resolve(*name)
                        ),
                        thunk.span,
                        thunk.origin,
                    );
                }
            }
            TypedExprKind::Let { id, init, body, .. } => {
                let prev = val_env.insert(*id, init.ty.clone());
                self.validate_isolate_thunk_finalized(body, val_env, syms, diags);
                if let Some(t) = prev {
                    val_env.insert(*id, t);
                } else {
                    val_env.remove(id);
                }
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut saved = Vec::with_capacity(bindings.len());
                for (bid, _, ty, init) in bindings {
                    let bty = if matches!(init.kind, TypedExprKind::Fn { .. }) {
                        init.ty.clone()
                    } else {
                        ty.clone()
                    };
                    saved.push((*bid, val_env.insert(*bid, bty)));
                }
                self.validate_isolate_thunk_finalized(body, val_env, syms, diags);
                for (bid, prev) in saved {
                    if let Some(t) = prev {
                        val_env.insert(bid, t);
                    } else {
                        val_env.remove(&bid);
                    }
                }
            }
            TypedExprKind::Begin(es) => {
                if let Some(last) = es.last() {
                    self.validate_isolate_thunk_finalized(last, val_env, syms, diags);
                }
            }
            TypedExprKind::If { then_branch, else_branch, .. } => {
                self.validate_isolate_thunk_finalized(then_branch, val_env, syms, diags);
                self.validate_isolate_thunk_finalized(else_branch, val_env, syms, diags);
            }
            TypedExprKind::Match { scrutinee, arms } => {
                for arm in arms {
                    let mut pat_bindings = Vec::new();
                    Self::collect_pattern_var_types(&arm.pattern, &scrutinee.ty, &self.type_defs, &mut pat_bindings);
                    let mut saved = Vec::with_capacity(pat_bindings.len());
                    for (bid, bty) in pat_bindings {
                        saved.push((bid, val_env.insert(bid, bty)));
                    }
                    self.validate_isolate_thunk_finalized(&arm.body, val_env, syms, diags);
                    for (bid, prev) in saved {
                        if let Some(t) = prev {
                            val_env.insert(bid, t);
                        } else {
                            val_env.remove(&bid);
                        }
                    }
                }
            }
            _ => {
                push_e0230(
                    diags,
                    "isolate thunk must be a sendable function literal or closed top-level function".into(),
                    thunk.span,
                    thunk.origin,
                );
            }
        }
    }
}

fn any_type_parameter(ty: &Type, predicate: &impl Fn(&Type) -> bool) -> bool {
    match ty {
        Type::GenericParam(_) | Type::Var(_) => predicate(ty),
        Type::Cell(elem) | Type::Buffer(elem) | Type::Slice(elem) | Type::ReadSlice(elem)
        | Type::FrozenBuffer(elem) | Type::ScratchSlice { elem, .. } | Type::Continuation(elem)
        | Type::Array { elem, .. }
        | Type::Channel(elem) | Type::Task(elem) => any_type_parameter(elem, predicate),
        Type::Fn { params, rest, ret, .. } => {
            params.iter().any(|ty| any_type_parameter(ty, predicate))
                || rest.as_ref().is_some_and(|ty| any_type_parameter(ty, predicate))
                || any_type_parameter(ret, predicate)
        }
        Type::Named { args, .. } => args.iter().any(|ty| any_type_parameter(ty, predicate)),
        _ => false,
    }
}

fn abi_literal(lit: TypedLiteral, ty: Type, span: Span, origin: OriginId) -> TypedExpr {
    TypedExpr { kind: TypedExprKind::Lit(lit), ty, effects: EffectSet::PURE, is_tail: false, span, origin }
}

fn push_default_arg(
    abi: &mut Vec<TypedExpr>, value: Option<TypedExpr>, ty: &Type, span: Span, origin: OriginId,
) {
    abi.push(abi_literal(TypedLiteral::Bool(value.is_some()), Type::Bool, span, origin));
    abi.push(value.unwrap_or_else(|| abi_literal(TypedLiteral::Absent, ty.clone(), span, origin)));
}

fn typed_local_ref(id: BindingId, name: SymbolId, ty: Type, span: Span, origin: OriginId) -> TypedExpr {
    TypedExpr {
        kind: TypedExprKind::Var { id, name, type_args: vec![] },
        ty, effects: EffectSet::PURE, is_tail: false, span, origin,
    }
}

fn typed_local_let(id: BindingId, name: SymbolId, init: TypedExpr, body: TypedExpr) -> TypedExpr {
    TypedExpr {
        ty: body.ty.clone(),
        effects: init.effects.union(body.effects),
        is_tail: body.is_tail,
        span: body.span,
        origin: body.origin,
        kind: TypedExprKind::Let {
            id, name, generic_params: 0..0, init: Box::new(init), body: Box::new(body),
        },
    }
}

/// Tarjan SCCs in dependency-first order, without changing runtime initialization order.
fn definition_groups(defs: &[flisp_ir::CoreDef]) -> Vec<Vec<usize>> {
    let names: HashMap<_, _> = defs.iter().enumerate().map(|(i, def)| (def.id, i)).collect();
    let graph: Vec<_> = defs.iter().map(|def| {
        let mut deps = Vec::new();
        referenced_bindings(&def.init, &mut |id| {
            if let Some(&i) = names.get(&id) { deps.push(i); }
        });
        deps.sort_unstable();
        deps.dedup();
        deps
    }).collect();
    let mut out = Vec::with_capacity(defs.len());
    flisp_common::graph::for_each_component(&graph, |members| {
        let mut group = members.to_vec();
        group.sort_unstable();
        out.push(group);
    });
    out
}

fn referenced_bindings(expr: &CoreExpr, visit: &mut impl FnMut(BindingId)) {
    match &expr.kind {
        CoreExprKind::Var { id, .. } => visit(*id),
        CoreExprKind::CaptureEnv { bindings } => {
            for &(id, _, _) in bindings { visit(id); }
        }
        CoreExprKind::Fn { optional, keywords, body, .. } => {
            for p in optional.iter().chain(keywords.iter().map(|(_, p)| p)) {
                referenced_bindings(&p.default, visit);
            }
            referenced_bindings(body, visit);
        }
        CoreExprKind::Ann { expr: body, .. }
        | CoreExprKind::FieldGet { target: body, .. } | CoreExprKind::Raise(body)
        | CoreExprKind::WithDelimiter { body } | CoreExprKind::CallCC { func: body }
        | CoreExprKind::WithTaskScope { body, .. } | CoreExprKind::Vau { body, .. }
        | CoreExprKind::TryCast { value: body, .. } | CoreExprKind::Expect { value: body, .. } => {
            referenced_bindings(body, visit);
        }
        CoreExprKind::App { callee, args, keywords } => {
            referenced_bindings(callee, visit);
            for arg in args.iter().chain(keywords.iter().map(|(_, a)| a)) {
                referenced_bindings(arg, visit);
            }
        }
        CoreExprKind::If { cond, then_branch, else_branch } => {
            referenced_bindings(cond, visit);
            referenced_bindings(then_branch, visit);
            referenced_bindings(else_branch, visit);
        }
        CoreExprKind::Let { init, body, .. } | CoreExprKind::Try { body, handler: init, .. }
        | CoreExprKind::WithScratch { len: init, body, .. }
        | CoreExprKind::FieldSet { target: init, value: body, .. }
        | CoreExprKind::Operate { operative: init, env: body, .. } => {
            referenced_bindings(init, visit);
            referenced_bindings(body, visit);
        }
        CoreExprKind::LetRec { bindings, body } => {
            for (_, _, _, init) in bindings { referenced_bindings(init, visit); }
            referenced_bindings(body, visit);
        }
        CoreExprKind::Begin(args) | CoreExprKind::Intrinsic { args, .. }
        | CoreExprKind::MakeRecord { fields: args, .. }
        | CoreExprKind::MakeVariant { fields: args, .. } => {
            for arg in args { referenced_bindings(arg, visit); }
        }
        CoreExprKind::Match { scrutinee, arms } => {
            referenced_bindings(scrutinee, visit);
            for arm in arms {
                if let Some(guard) = &arm.guard { referenced_bindings(guard, visit); }
                referenced_bindings(&arm.body, visit);
            }
        }
        CoreExprKind::WithExtent { enter, body, exit, .. } => {
            referenced_bindings(enter, visit);
            referenced_bindings(body, visit);
            referenced_bindings(exit, visit);
        }
        CoreExprKind::Lit(_) => {}
    }
}

/// Value restriction predicate (Section 3.1): only syntactic values generalize.
fn is_syntactic_value(expr: &CoreExpr) -> bool {
    matches!(
        expr.kind,
        CoreExprKind::Lit(_) | CoreExprKind::Var { .. } | CoreExprKind::Fn { .. } | CoreExprKind::Vau { .. }
    )
}

fn collect_pattern_bindings(pat: &TypedPattern, bound: &mut HashSet<BindingId>) {
    match pat {
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
        TypedPattern::Bind(id) => {
            bound.insert(*id);
        }
        TypedPattern::Variant { fields, .. } => {
            for f in fields {
                collect_pattern_bindings(f, bound);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, f) in fields {
                collect_pattern_bindings(f, bound);
            }
        }
    }
}

fn collect_free_typed_vars(
    expr: &TypedExpr,
    bound: &mut HashSet<BindingId>,
    free: &mut Vec<(BindingId, SymbolId, Span, OriginId)>,
) {
    match &expr.kind {
        TypedExprKind::Lit(_) => {}
        TypedExprKind::Var { id, name, .. } => {
            if !bound.contains(id) {
                free.push((*id, *name, expr.span, expr.origin));
            }
        }
        TypedExprKind::Fn { params, body, .. } => {
            let mut inner = bound.clone();
            for p in params {
                inner.insert(p.id);
            }
            collect_free_typed_vars(body, &mut inner, free);
        }
        TypedExprKind::App { callee, args } => {
            collect_free_typed_vars(callee, bound, free);
            for a in args {
                collect_free_typed_vars(a, bound, free);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            collect_free_typed_vars(cond, bound, free);
            collect_free_typed_vars(then_branch, bound, free);
            collect_free_typed_vars(else_branch, bound, free);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            collect_free_typed_vars(init, bound, free);
            let mut inner = bound.clone();
            inner.insert(*id);
            collect_free_typed_vars(body, &mut inner, free);
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut inner = bound.clone();
            for (bid, _, _, _) in bindings {
                inner.insert(*bid);
            }
            for (_, _, _, init) in bindings {
                collect_free_typed_vars(init, &mut inner, free);
            }
            collect_free_typed_vars(body, &mut inner, free);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                collect_free_typed_vars(e, bound, free);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            collect_free_typed_vars(target, bound, free);
        }
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            collect_free_typed_vars(target, bound, free);
            collect_free_typed_vars(value, bound, free);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            collect_free_typed_vars(scrutinee, bound, free);
            for arm in arms {
                let mut inner = bound.clone();
                collect_pattern_bindings(&arm.pattern, &mut inner);
                if let Some(g) = &arm.guard {
                    collect_free_typed_vars(g, &mut inner, free);
                }
                collect_free_typed_vars(&arm.body, &mut inner, free);
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            collect_free_typed_vars(body, bound, free);
            let mut inner = bound.clone();
            inner.insert(*err_id);
            collect_free_typed_vars(handler, &mut inner, free);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            collect_free_typed_vars(enter, bound, free);
            collect_free_typed_vars(body, bound, free);
            collect_free_typed_vars(exit, bound, free);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            collect_free_typed_vars(len, bound, free);
            let mut inner = bound.clone();
            inner.insert(*buf_id);
            collect_free_typed_vars(body, &mut inner, free);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let mut inner = bound.clone();
            inner.insert(*scope_id);
            collect_free_typed_vars(body, &mut inner, free);
        }
        TypedExprKind::Vau { env_param, body, .. } => {
            let mut inner = bound.clone();
            inner.insert(env_param.0);
            collect_free_typed_vars(body, &mut inner, free);
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                if !bound.contains(&b.lookup_id) {
                    free.push((b.lookup_id, b.name, expr.span, expr.origin));
                }
            }
        }
    }
}

/// Remap generalized `Type::Var`s inside a `TypedExpr` tree into `Type::GenericParam(0..k)`
/// so implicitly polymorphic definitions monomorphize identically to explicit `(defn (f T) ...)`.
fn remap_vars_to_generic_expr(expr: &mut TypedExpr, vars: &[TypeVarId], start: u32) {
    expr.ty = Unifier::remap_vars_to_generic(&expr.ty, vars, start);
    match &mut expr.kind {
        TypedExprKind::Lit(_) => {}
        TypedExprKind::Var { type_args, .. } => {
            for t in type_args {
                *t = Unifier::remap_vars_to_generic(t, vars, start);
            }
        }
        TypedExprKind::Fn {
            params,
            ret_ty,
            body,
            ..
        } => {
            for p in params {
                p.ty = Unifier::remap_vars_to_generic(&p.ty, vars, start);
            }
            *ret_ty = Unifier::remap_vars_to_generic(ret_ty, vars, start);
            remap_vars_to_generic_expr(body, vars, start);
        }
        TypedExprKind::App { callee, args } => {
            remap_vars_to_generic_expr(callee, vars, start);
            for a in args {
                remap_vars_to_generic_expr(a, vars, start);
            }
        }
        TypedExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            remap_vars_to_generic_expr(cond, vars, start);
            remap_vars_to_generic_expr(then_branch, vars, start);
            remap_vars_to_generic_expr(else_branch, vars, start);
        }
        TypedExprKind::Let { init, body, .. } => {
            remap_vars_to_generic_expr(init, vars, start);
            remap_vars_to_generic_expr(body, vars, start);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, t, init) in bindings {
                *t = Unifier::remap_vars_to_generic(t, vars, start);
                remap_vars_to_generic_expr(init, vars, start);
            }
            remap_vars_to_generic_expr(body, vars, start);
        }
        TypedExprKind::Begin(xs) => {
            for x in xs {
                remap_vars_to_generic_expr(x, vars, start);
            }
        }
        TypedExprKind::Intrinsic { type_args, args, .. } => {
            for t in type_args {
                *t = Unifier::remap_vars_to_generic(t, vars, start);
            }
            for a in args {
                remap_vars_to_generic_expr(a, vars, start);
            }
        }
        TypedExprKind::MakeRecord {
            type_args, fields, ..
        }
        | TypedExprKind::MakeVariant {
            type_args, fields, ..
        } => {
            for t in type_args {
                *t = Unifier::remap_vars_to_generic(t, vars, start);
            }
            for f in fields {
                remap_vars_to_generic_expr(f, vars, start);
            }
        }
        TypedExprKind::FieldGet { target, .. } => remap_vars_to_generic_expr(target, vars, start),
        TypedExprKind::FieldSet { target, value, .. } => {
            remap_vars_to_generic_expr(target, vars, start);
            remap_vars_to_generic_expr(value, vars, start);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            remap_vars_to_generic_expr(scrutinee, vars, start);
            for a in arms {
                if let Some(ref mut g) = a.guard {
                    remap_vars_to_generic_expr(g, vars, start);
                }
                remap_vars_to_generic_expr(&mut a.body, vars, start);
            }
        }
        TypedExprKind::Raise(v) => remap_vars_to_generic_expr(v, vars, start),
        TypedExprKind::Try {
            body,
            err_ty,
            handler,
            ..
        } => {
            *err_ty = Unifier::remap_vars_to_generic(err_ty, vars, start);
            remap_vars_to_generic_expr(body, vars, start);
            remap_vars_to_generic_expr(handler, vars, start);
        }
        TypedExprKind::WithDelimiter { body } | TypedExprKind::WithTaskScope { body, .. } => {
            remap_vars_to_generic_expr(body, vars, start);
        }
        TypedExprKind::CallCC { func } => remap_vars_to_generic_expr(func, vars, start),
        TypedExprKind::WithExtent {
            enter, body, exit, ..
        } => {
            remap_vars_to_generic_expr(enter, vars, start);
            remap_vars_to_generic_expr(body, vars, start);
            remap_vars_to_generic_expr(exit, vars, start);
        }
        TypedExprKind::WithScratch {
            elem_ty,
            len,
            body,
            ..
        } => {
            *elem_ty = Unifier::remap_vars_to_generic(elem_ty, vars, start);
            remap_vars_to_generic_expr(len, vars, start);
            remap_vars_to_generic_expr(body, vars, start);
        }
        TypedExprKind::Vau { ret_ty, body, .. } => {
            *ret_ty = Unifier::remap_vars_to_generic(ret_ty, vars, start);
            remap_vars_to_generic_expr(body, vars, start);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            remap_vars_to_generic_expr(operative, vars, start);
            remap_vars_to_generic_expr(env, vars, start);
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for binding in bindings {
                binding.ty = Unifier::remap_vars_to_generic(&binding.ty, vars, start);
            }
        }
        TypedExprKind::TryCast { target_ty, value } | TypedExprKind::Expect { target_ty, value } => {
            *target_ty = Unifier::remap_vars_to_generic(target_ty, vars, start);
            remap_vars_to_generic_expr(value, vars, start);
        }
    }
}

fn collect_effect_vars_in_type(ty: &Type, out: &mut HashSet<EffectVarId>) {
    match ty {
        Type::Cell(t)
        | Type::Buffer(t)
        | Type::Array { elem: t, .. }
        | Type::Slice(t)
        | Type::ReadSlice(t)
        | Type::FrozenBuffer(t)
        | Type::ScratchSlice { elem: t, .. }
        | Type::Continuation(t)
        | Type::Channel(t)
        | Type::Task(t) => collect_effect_vars_in_type(t, out),
        Type::Named { args, .. } => {
            for a in args {
                collect_effect_vars_in_type(a, out);
            }
        }
        Type::Fn { params, rest, ret, effects, .. } => {
            for p in params {
                collect_effect_vars_in_type(p, out);
            }
            if let Some(r) = rest {
                collect_effect_vars_in_type(r, out);
            }
            collect_effect_vars_in_type(ret, out);
            for &v in &effects.vars {
                out.insert(v);
            }
        }
        _ => {}
    }
}

fn remap_effect_vars_in_type(ty: &mut Type, remap: &HashMap<EffectVarId, EffectVarId>) {
    match ty {
        Type::Cell(t)
        | Type::Buffer(t)
        | Type::Array { elem: t, .. }
        | Type::Slice(t)
        | Type::ReadSlice(t)
        | Type::FrozenBuffer(t)
        | Type::ScratchSlice { elem: t, .. }
        | Type::Continuation(t)
        | Type::Channel(t)
        | Type::Task(t) => remap_effect_vars_in_type(t, remap),
        Type::Named { args, .. } => {
            for a in args {
                remap_effect_vars_in_type(a, remap);
            }
        }
        Type::Fn { params, rest, ret, effects, .. } => {
            for p in params {
                remap_effect_vars_in_type(p, remap);
            }
            if let Some(r) = rest {
                remap_effect_vars_in_type(r, remap);
            }
            remap_effect_vars_in_type(ret, remap);
            for v in &mut effects.vars {
                if let Some(&fresh) = remap.get(v) {
                    *v = fresh;
                }
            }
            effects.vars.sort_unstable();
            effects.vars.dedup();
        }
        _ => {}
    }
}

fn is_rigid_effect_var(v: EffectVarId) -> bool {
    (v.0 & (1 << 31)) == 0
}

fn type_has_rigid_effect_vars(ty: &Type) -> bool {
    let mut vars = HashSet::new();
    collect_effect_vars_in_type(ty, &mut vars);
    vars.into_iter().any(is_rigid_effect_var)
}

struct EffectRowConstraint {
    expected: Vec<EffectVarId>,
    actual: Vec<EffectVarId>,
    exact: bool,
}

fn collect_protocol_effect_constraints(
    expected: &Type,
    actual: &Type,
    variance: i8,
    out: &mut Vec<EffectRowConstraint>,
) {
    match (expected, actual) {
        (Type::Cell(a), Type::Cell(b))
        | (Type::Buffer(a), Type::Buffer(b))
        | (Type::Array { elem: a, .. }, Type::Array { elem: b, .. })
        | (Type::Slice(a), Type::Slice(b))
        | (Type::Channel(a), Type::Channel(b)) => {
            collect_protocol_effect_constraints(a, b, 0, out);
        }
        (Type::ReadSlice(a), Type::ReadSlice(b))
        | (Type::FrozenBuffer(a), Type::FrozenBuffer(b))
        | (Type::ScratchSlice { elem: a, .. }, Type::ScratchSlice { elem: b, .. })
        | (Type::Task(a), Type::Task(b)) => {
            collect_protocol_effect_constraints(a, b, variance, out);
        }
        (Type::Continuation(a), Type::Continuation(b)) => {
            collect_protocol_effect_constraints(a, b, -variance, out);
        }
        (Type::Named { def: da, args: aa }, Type::Named { def: db, args: ab }) if da == db => {
            for (x, y) in aa.iter().zip(ab.iter()) {
                collect_protocol_effect_constraints(x, y, 0, out);
            }
        }
        (
            Type::Fn { params: pa, rest: ra, ret: reta, effects: ea, .. },
            Type::Fn { params: pb, rest: rb, ret: retb, effects: eb, .. },
        ) => {
            for (x, y) in pa.iter().zip(pb.iter()) {
                collect_protocol_effect_constraints(x, y, -variance, out);
            }
            if let (Some(x), Some(y)) = (ra, rb) {
                collect_protocol_effect_constraints(x, y, -variance, out);
            }
            collect_protocol_effect_constraints(reta, retb, variance, out);
            let evars: Vec<EffectVarId> = ea.vars.iter().copied().filter(|v| is_rigid_effect_var(*v)).collect();
            let avars: Vec<EffectVarId> = eb.vars.iter().copied().filter(|v| is_rigid_effect_var(*v)).collect();
            if !evars.is_empty() {
                out.push(EffectRowConstraint {
                    expected: evars,
                    actual: avars,
                    exact: variance <= 0,
                });
            }
        }
        _ => {}
    }
}

fn solve_effect_bijection_assign(
    idx: usize,
    constraints: &[EffectRowConstraint],
    unmapped_e: &[EffectVarId],
    uncovered_a: &[EffectVarId],
    exact: bool,
    map: &mut HashMap<EffectVarId, EffectVarId>,
    used_actual: &mut HashSet<EffectVarId>,
) -> bool {
    if uncovered_a.is_empty() {
        if exact && !unmapped_e.is_empty() {
            return false;
        }
        return solve_effect_bijection(idx + 1, constraints, map, used_actual);
    }
    if unmapped_e.len() < uncovered_a.len() {
        return false;
    }
    let a = uncovered_a[0];
    let rest_a = &uncovered_a[1..];
    for i in 0..unmapped_e.len() {
        let e = unmapped_e[i];
        let mut rest_e = Vec::with_capacity(unmapped_e.len() - 1);
        rest_e.extend_from_slice(&unmapped_e[..i]);
        rest_e.extend_from_slice(&unmapped_e[i + 1..]);
        map.insert(e, a);
        used_actual.insert(a);
        if solve_effect_bijection_assign(idx, constraints, &rest_e, rest_a, exact, map, used_actual) {
            return true;
        }
        map.remove(&e);
        used_actual.remove(&a);
    }
    false
}

fn solve_effect_bijection(
    idx: usize,
    constraints: &[EffectRowConstraint],
    map: &mut HashMap<EffectVarId, EffectVarId>,
    used_actual: &mut HashSet<EffectVarId>,
) -> bool {
    if idx == constraints.len() {
        return true;
    }
    let c = &constraints[idx];
    let mut covered_a: Vec<EffectVarId> = Vec::new();
    let mut unmapped_e: Vec<EffectVarId> = Vec::new();
    for &e in &c.expected {
        if let Some(&mapped_a) = map.get(&e) {
            if c.actual.contains(&mapped_a) {
                covered_a.push(mapped_a);
            } else if c.exact {
                return false;
            }
        } else {
            unmapped_e.push(e);
        }
    }
    let mut uncovered_a: Vec<EffectVarId> = Vec::new();
    for &a in &c.actual {
        if !covered_a.contains(&a) {
            if used_actual.contains(&a) {
                return false;
            }
            uncovered_a.push(a);
        }
    }
    solve_effect_bijection_assign(idx, constraints, &unmapped_e, &uncovered_a, c.exact, map, used_actual)
}

/// Alpha-rename a protocol method's universally-quantified rigid effect variables to the
/// corresponding rigid effect variables declared on a `defimpl` method via a complete
/// backtracking bijection solver with capture-avoiding renaming of unmapped rigid vars.
fn align_protocol_effect_vars(expected: &Type, actual: &Type, next_rigid: &mut u32) -> Type {
    let mut constraints = Vec::new();
    collect_protocol_effect_constraints(expected, actual, 1, &mut constraints);
    if constraints.is_empty() {
        return expected.clone();
    }
    // Resolve exact and smallest-arity constraints first (unit propagation).
    constraints.sort_by_key(|c| (!c.exact, c.expected.len(), c.actual.len()));
    let mut map = HashMap::new();
    let mut used_actual = HashSet::new();
    if !solve_effect_bijection(0, &constraints, &mut map, &mut used_actual) || map.is_empty() {
        return expected.clone();
    }
    // Capture-avoiding alpha-renaming: any unmapped rigid effect variable in `expected` whose
    // raw ID was claimed as a target in `used_actual` must be renamed to a fresh rigid ID so
    // two distinct protocol effect variables can never collapse into one.
    let mut all_expected = HashSet::new();
    collect_effect_vars_in_type(expected, &mut all_expected);
    let mut all_actual = HashSet::new();
    collect_effect_vars_in_type(actual, &mut all_actual);
    let mut unmapped_collisions: Vec<EffectVarId> = all_expected
        .iter()
        .copied()
        .filter(|e| !map.contains_key(e) && used_actual.contains(e))
        .collect();
    unmapped_collisions.sort_unstable();
    for e in unmapped_collisions {
        let mut fresh = EffectVarId(*next_rigid);
        *next_rigid += 1;
        while all_expected.contains(&fresh)
            || all_actual.contains(&fresh)
            || used_actual.contains(&fresh)
        {
            fresh = EffectVarId(*next_rigid);
            *next_rigid += 1;
        }
        map.insert(e, fresh);
        used_actual.insert(fresh);
    }
    let mut aligned = expected.clone();
    remap_effect_vars_in_type(&mut aligned, &map);
    aligned
}

pub fn compute_non_sendable_top_level_fns(
    defs: &[TypedDef],
    type_defs: &[TypeDef],
    protocol_defs: &[TypedProtocolDef],
    protocol_impls: &[TypedProtocolImpl],
    external_non_sendable: &HashSet<BindingId>,
) -> HashSet<BindingId> {
    let mut proto_methods: HashMap<BindingId, (ProtocolId, SymbolId)> = HashMap::new();
    for pd in protocol_defs {
        for &(mname, mbid, _) in &pd.methods {
            proto_methods.insert(mbid, (pd.id, mname));
        }
    }
    let proto_index = ProtocolImplIndex::new(protocol_impls);
    let mut tainted: HashSet<BindingId> = external_non_sendable.clone();
    for def in defs {
        if !matches!(def.ty, Type::Fn { .. }) {
            if def.num_type_params == 0 && !def.ty.is_sendable(type_defs) {
                tainted.insert(def.id);
            }
        } else if !matches!(def.init.kind, TypedExprKind::Fn { .. }) {
            // Non-literal top-level function binding (e.g. `(def f (let ((c (cell 0))) (fn ...)))`)
            // may close over non-sendable state stored in a global slot.
            tainted.insert(def.id);
        }
    }
    fn expr_refs_tainted(
        expr: &TypedExpr,
        tainted: &HashSet<BindingId>,
        proto_methods: &HashMap<BindingId, (ProtocolId, SymbolId)>,
        proto_index: &ProtocolImplIndex<'_>,
        protocol_impls: &[TypedProtocolImpl],
        bound: &mut HashSet<BindingId>,
    ) -> bool {
        fn collect_pat_binds(pat: &TypedPattern, out: &mut Vec<BindingId>) {
            match pat {
                TypedPattern::Bind(id) => out.push(*id),
                TypedPattern::Variant { fields, .. } => {
                    for f in fields {
                        collect_pat_binds(f, out);
                    }
                }
                TypedPattern::Record(fields) => {
                    for (_, f) in fields {
                        collect_pat_binds(f, out);
                    }
                }
                TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
            }
        }
        match &expr.kind {
            TypedExprKind::Var { id, type_args, .. } => {
                if bound.contains(id) {
                    return false;
                }
                if tainted.contains(id) {
                    return true;
                }
                if let Some(&(proto_id, mname)) = proto_methods.get(id) {
                    if let Some(conc_ty) = type_args.first().filter(|t| !t.has_generic_or_var()) {
                        if let ProtocolSelection::Unique(imp, _) =
                            proto_index.select(proto_id, conc_ty, &|_| None)
                        {
                            if let Some(&(_, mbid)) =
                                imp.method_bindings.iter().find(|(n, _)| *n == mname)
                            {
                                return tainted.contains(&mbid);
                            }
                        }
                    } else {
                        for imp in protocol_impls {
                            if imp.proto_id == proto_id {
                                if let Some(&(_, mbid)) =
                                    imp.method_bindings.iter().find(|(n, _)| *n == mname)
                                {
                                    if tainted.contains(&mbid) {
                                        return true;
                                    }
                                }
                            }
                        }
                    }
                }
                false
            }
            TypedExprKind::CaptureEnv { bindings } => {
                bindings.iter().any(|b| !bound.contains(&b.lookup_id) && tainted.contains(&b.lookup_id))
            }
            TypedExprKind::Lit(_) => false,
            TypedExprKind::Fn { params, body, .. } => {
                let mut added = Vec::new();
                for p in params {
                    if bound.insert(p.id) {
                        added.push(p.id);
                    }
                }
                let hit = expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound);
                for id in added {
                    bound.remove(&id);
                }
                hit
            }
            TypedExprKind::Vau { syntax_params, env_param: (ep, _), body, .. } => {
                let mut added = Vec::new();
                for &(sp_id, _) in syntax_params {
                    if bound.insert(sp_id) {
                        added.push(sp_id);
                    }
                }
                if bound.insert(*ep) {
                    added.push(*ep);
                }
                let hit = expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound);
                for id in added {
                    bound.remove(&id);
                }
                hit
            }
            TypedExprKind::App { callee, args } => {
                expr_refs_tainted(callee, tainted, proto_methods, proto_index, protocol_impls, bound)
                    || args.iter().any(|a| expr_refs_tainted(a, tainted, proto_methods, proto_index, protocol_impls, bound))
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                expr_refs_tainted(cond, tainted, proto_methods, proto_index, protocol_impls, bound)
                    || expr_refs_tainted(then_branch, tainted, proto_methods, proto_index, protocol_impls, bound)
                    || expr_refs_tainted(else_branch, tainted, proto_methods, proto_index, protocol_impls, bound)
            }
            TypedExprKind::Let { id, init, body, .. } => {
                if expr_refs_tainted(init, tainted, proto_methods, proto_index, protocol_impls, bound) {
                    return true;
                }
                let added = bound.insert(*id);
                let hit = expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound);
                if added {
                    bound.remove(id);
                }
                hit
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut added = Vec::new();
                for (id, _, _, _) in bindings {
                    if bound.insert(*id) {
                        added.push(*id);
                    }
                }
                let hit = bindings.iter().any(|(_, _, _, i)| {
                    expr_refs_tainted(i, tainted, proto_methods, proto_index, protocol_impls, bound)
                }) || expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound);
                for id in added {
                    bound.remove(&id);
                }
                hit
            }
            TypedExprKind::Begin(es) => {
                es.iter().any(|e| expr_refs_tainted(e, tainted, proto_methods, proto_index, protocol_impls, bound))
            }
            TypedExprKind::Intrinsic { args, .. }
            | TypedExprKind::MakeRecord { fields: args, .. }
            | TypedExprKind::MakeVariant { fields: args, .. } => {
                args.iter().any(|a| expr_refs_tainted(a, tainted, proto_methods, proto_index, protocol_impls, bound))
            }
            TypedExprKind::FieldGet { target, .. }
            | TypedExprKind::Raise(target)
            | TypedExprKind::WithDelimiter { body: target }
            | TypedExprKind::CallCC { func: target }
            | TypedExprKind::TryCast { value: target, .. }
            | TypedExprKind::Expect { value: target, .. } => {
                expr_refs_tainted(target, tainted, proto_methods, proto_index, protocol_impls, bound)
            }
            TypedExprKind::FieldSet { target, value, .. }
            | TypedExprKind::Operate { operative: target, env: value, .. } => {
                expr_refs_tainted(target, tainted, proto_methods, proto_index, protocol_impls, bound)
                    || expr_refs_tainted(value, tainted, proto_methods, proto_index, protocol_impls, bound)
            }
            TypedExprKind::Match { scrutinee, arms } => {
                if expr_refs_tainted(scrutinee, tainted, proto_methods, proto_index, protocol_impls, bound) {
                    return true;
                }
                for arm in arms {
                    let mut pat_binds = Vec::new();
                    collect_pat_binds(&arm.pattern, &mut pat_binds);
                    let mut added = Vec::new();
                    for id in pat_binds {
                        if bound.insert(id) {
                            added.push(id);
                        }
                    }
                    let hit = arm.guard.as_ref().is_some_and(|g| {
                        expr_refs_tainted(g, tainted, proto_methods, proto_index, protocol_impls, bound)
                    }) || expr_refs_tainted(&arm.body, tainted, proto_methods, proto_index, protocol_impls, bound);
                    for id in added {
                        bound.remove(&id);
                    }
                    if hit {
                        return true;
                    }
                }
                false
            }
            TypedExprKind::Try { body, err_id, handler, .. } => {
                if expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound) {
                    return true;
                }
                let added = bound.insert(*err_id);
                let hit = expr_refs_tainted(handler, tainted, proto_methods, proto_index, protocol_impls, bound);
                if added {
                    bound.remove(err_id);
                }
                hit
            }
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                expr_refs_tainted(enter, tainted, proto_methods, proto_index, protocol_impls, bound)
                    || expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound)
                    || expr_refs_tainted(exit, tainted, proto_methods, proto_index, protocol_impls, bound)
            }
            TypedExprKind::WithScratch { buf_id, len, body, .. } => {
                if expr_refs_tainted(len, tainted, proto_methods, proto_index, protocol_impls, bound) {
                    return true;
                }
                let added = bound.insert(*buf_id);
                let hit = expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound);
                if added {
                    bound.remove(buf_id);
                }
                hit
            }
            TypedExprKind::WithTaskScope { scope_id, body, .. } => {
                let added = bound.insert(*scope_id);
                let hit = expr_refs_tainted(body, tainted, proto_methods, proto_index, protocol_impls, bound);
                if added {
                    bound.remove(scope_id);
                }
                hit
            }
        }
    }
    loop {
        let mut changed = false;
        for def in defs {
            if tainted.contains(&def.id) {
                continue;
            }
            let mut bound = HashSet::new();
            if expr_refs_tainted(&def.init, &tainted, &proto_methods, &proto_index, protocol_impls, &mut bound) {
                tainted.insert(def.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    tainted
}

#[cfg(test)]
mod tests {
    use super::*;
    use flisp_common::{OriginTable, SourceMap};
    use flisp_expand::{ExpandConfig, Expander};
    use flisp_syntax::read_all;

    fn check_src(src: &str) -> (TypedModule, DiagnosticBag, SourceMap, SymbolInterner) {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("test.fl", src);
        let mut syms = SymbolInterner::new();
        let mut origins = OriginTable::new();
        let mut diags = DiagnosticBag::new();
        let forms = read_all(fid, src, &mut syms, &mut origins, &mut diags);
        let mut exp = Expander::new(ExpandConfig::default(), &mut syms);
        let expanded = exp.expand_module("test", &forms, &mut syms, &mut origins, &mut diags);
        let mut tc = TypeChecker::new();
        let out = tc.check_module(&expanded.module, &syms, &mut diags);
        (out.module, diags, sm, syms)
    }

    #[test]
    fn reference_kernel_sum_u64_infers_exact_types() {
        let src = r#"
            (defn sum-u64 ((xs (ReadSlice U64))) U64
              (let ((n (length xs)))
                (loop ((i 0) (acc 0))
                  (if (< i n)
                      (recur (+ i 1) (+ acc (ref xs i)))
                      acc))))
        "#;
        let (m, diags, sm, syms) = check_src(src);
        assert!(!diags.has_errors(), "{}", diags.render_all(&sm, None, Some(&syms)));
        assert_eq!(m.defs.len(), 1);
    }

    #[test]
    fn scratch_escape_and_boxing_rejected_statically() {
        let src_escape = r#"
            (defn bad () Any
              (with-scratch (s U64 16)
                (box s)))
        "#;
        let (_, diags, _, _) = check_src(src_escape);
        assert!(diags.has_errors(), "expected error boxing ScratchSlice as Any");

        let src_return = r#"
            (defn bad2 ()
              (with-scratch (s U64 16)
                s))
        "#;
        let (_, diags2, _, _) = check_src(src_return);
        assert!(diags2.has_errors(), "expected error returning ScratchSlice from scope");
    }

    #[test]
    fn out_of_range_literal_and_non_exhaustive_match_rejected() {
        let (_, diags1, _, _) = check_src("(def x (the U8 300))");
        assert!(diags1.has_errors(), "300 must be rejected for U8");

        let (_, diags2, _, _) = check_src(r#"
            (data Color Red Green Blue)
            (defn f ((c Color)) I64
              (match c
                (Red 1)
                (Green 2)))
        "#);
        assert!(diags2.has_errors(), "missing Blue must be rejected");
    }

    #[test]
    fn sendability_rejects_cell_on_channel() {
        let (_, diags, _, _) = check_src(r#"
            (defn bad-send ((ch (Channel (Cell I64)))) Unit
              (channel-send! ch (cell 42)))
        "#);
        assert!(diags.has_errors(), "Cell[I64] must not be sendable across isolates");
    }
}
