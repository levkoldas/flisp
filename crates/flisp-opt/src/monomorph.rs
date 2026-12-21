use flisp_common::{
    Diagnostic, DiagnosticBag, Effect, EffectRow, EffectSet, EffectVarId, OriginId, Span, SymbolId,
    SymbolInterner,
};
use flisp_ir::protocols::{match_recursive_type_arguments, ProtocolImplIndex, ProtocolSelection};
use flisp_ir::{
    BindingId, FieldDef, ImportDeclaration, ImportEntry, InterfaceValue, Intrinsic, ProtocolId,
    RecordDef, SumDef, Type, TypeDef, TypeDefKind, TypeId, TypedDef, TypedEnvBinding, TypedExpr,
    TypedExprKind, TypedMatchArm, TypedModule, TypedParam, TypedPattern, TypedProtocolDef,
    TypedProtocolImpl, VariantDef,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::ops::Range;

pub const MAX_SPECIALIZATION_DEPTH: usize = 128;
pub const MAX_EXPANSION_WORK: usize = 32_768;
const DIVERGING_SPECIALIZATION: &str = "specialization does not converge; recursive instantiation keeps changing type arguments";

pub type NominalInstances = HashMap<TypeId, (TypeId, Vec<Type>)>;

type InstanceIndex<'a> = HashMap<std::borrow::Cow<'a, (TypeId, Vec<Type>)>, TypeId>;

#[derive(Clone, Copy)]
struct Expansion {
    depth: usize,
    work: usize,
}

impl Expansion {
    const LEAF: Self = Self { depth: 1, work: 1 };

    fn include(&mut self, child: Self) -> Result<(), &'static str> {
        self.depth = self.depth.max(1 + child.depth);
        self.work = self.work.saturating_add(child.work);
        if self.depth > MAX_SPECIALIZATION_DEPTH || self.work > MAX_EXPANSION_WORK {
            return Err("nominal type expansion exceeds the depth or work limit");
        }
        Ok(())
    }
}

pub struct NominalSeed<'a> {
    existing: Option<&'a NominalInstances>,
    added: NominalInstances,
    index: InstanceIndex<'a>,
    declarations: usize,
    expansions: Vec<Expansion>,
}

impl<'a> NominalSeed<'a> {
    fn empty(declarations: usize) -> Self {
        Self {
            existing: None,
            added: HashMap::new(),
            index: HashMap::new(),
            declarations,
            expansions: Vec::new(),
        }
    }

    fn from_instances(defs: &[TypeDef], instances: &'a NominalInstances) -> Result<Self, &'static str> {
        let declarations = defs.len().checked_sub(instances.len()).ok_or("invalid nominal instance count")?;
        let mut seed = Self::empty(declarations);
        seed.existing = Some(instances);
        seed.index.reserve(instances.len());
        seed.expansions.reserve(instances.len());
        for (i, def) in defs.iter().enumerate() {
            if def.id.0 as usize != i { return Err("invalid nominal definition index"); }
            if i < declarations { continue; }
            let application = instances.get(&def.id).ok_or("missing nominal instance")?;
            let (source, args) = application;
            let original = defs[..declarations].get(source.0 as usize).ok_or("invalid nominal instance declaration")?;
            if !def.type_params.is_empty() || args.is_empty() || original.type_params.len() != args.len() {
                return Err("invalid nominal instance arity");
            }
            seed.push_expansion(args, &defs[..i])?;
            if seed.index.insert(std::borrow::Cow::Borrowed(application), def.id).is_some() {
                return Err("duplicate nominal instance");
            }
        }
        Ok(seed)
    }

    pub fn new(defs: &[TypeDef], instances: &'a NominalInstances) -> Result<Self, &'static str> {
        let seed = Self::from_instances(defs, instances)?;
        for def in defs {
            let params = def.type_params.len();
            let visible = if params == 0 { defs } else { &defs[..seed.declarations] };
            let check = |ty: &Type| seed.expansion(ty, visible, params, 0).map(|_| ());
            match def.kind.effective() {
                TypeDefKind::Record(rec) => rec.fields.iter().try_for_each(|field| check(&field.ty))?,
                TypeDefKind::Sum(sum) => sum.variants.iter().flat_map(|v| &v.fields).try_for_each(check)?,
                TypeDefKind::Opaque { .. } => {}
            }
        }
        Ok(seed)
    }

    fn push_expansion(&mut self, args: &[Type], defs: &[TypeDef]) -> Result<(), &'static str> {
        let mut shape = Expansion::LEAF;
        for arg in args {
            shape.include(self.expansion(arg, defs, 0, 1)?)?;
        }
        self.expansions.push(shape);
        Ok(())
    }

    fn expansion(&self, ty: &Type, defs: &[TypeDef], params: usize, depth: usize) -> Result<Expansion, &'static str> {
        if depth >= MAX_SPECIALIZATION_DEPTH { return Err("nominal type exceeds the depth limit"); }
        let mut shape = Expansion::LEAF;
        match ty {
            Type::Var(_) => return Err("unresolved nominal type variable"),
            Type::GenericParam(i) if *i as usize >= params => return Err("invalid nominal type parameter"),
            Type::Named { def, args } => {
                let index = def.0 as usize;
                let layout = defs.get(index).ok_or("invalid nominal type reference")?;
                if args.len() != layout.type_params.len() || (params == 0 && !args.is_empty()) {
                    return Err("invalid nominal type application");
                }
                if index >= self.declarations {
                    return self.expansions.get(index - self.declarations).copied().ok_or("cyclic nominal type instance");
                }
            }
            Type::Fn { arity, effects, .. } => {
                shape.work += arity.keys.len() + arity.nullable_payloads.len() + effects.vars.len();
            }
            _ => {}
        }
        for child in ty.children() {
            shape.include(self.expansion(child, defs, params, depth + 1)?)?;
        }
        Ok(shape)
    }

    pub fn check_concrete(&self, ty: &Type, defs: &[TypeDef]) -> Result<(), &'static str> {
        self.expansion(ty, defs, 0, 0).map(|_| ())
    }

    pub fn declaration_count(&self) -> usize { self.declarations }

    pub fn specialize_eval(
        self, module: &mut TypedModule, syms: &mut SymbolInterner, diags: &mut DiagnosticBag, layouts: Vec<TypeDef>,
    ) -> MonomorphReport {
        specialize(module, syms, diags, &[], |_| false, false, Some(self), Some(layouts)).0
    }

    fn get(&self, id: &TypeId) -> Option<&(TypeId, Vec<Type>)> {
        self.added.get(id).or_else(|| self.existing?.get(id))
    }
}

#[derive(Clone, Debug, Default)]
pub struct MonomorphReport {
    pub instances: NominalInstances,
    pub specialized_functions: usize,
    pub specialized_types: usize,
    pub resolved_protocol_calls: usize,
}

/// Full compile-time monomorphization & zero-cost static protocol resolution pass.
///
/// Transforms a `TypedModule` into a 100% monomorphic, concrete `TypedModule`:
/// - Every generic `defn` (explicit `(defn (f T) ...)` or implicitly generalized) is
///   specialized per concrete instantiation `(BindingId, Vec<Type>)`.
/// - Every generic `record` / `data` ADT instantiation `(TypeId, Vec<Type>)` receives its own
///   concrete `TypeDef` + `TypeId`, giving exact unboxed scalar layouts and exact GC pointer maps.
/// - Every `defprotocol` method call (`eq?`, `hash`, `cmp`, `to-string`, or user protocols) is
///   statically resolved to its concrete `defimpl` function (including recursive blanket impls
///   like `(defimpl (Eq (Option T)) ...)`).
/// - Polymorphic local `let` bindings are specialized per concrete use site.
pub fn monomorphize_module(
    module: &mut TypedModule,
    syms: &mut SymbolInterner,
    diags: &mut DiagnosticBag,
) -> MonomorphReport {
    specialize_with_instances(module, syms, diags, HashMap::new())
}

pub fn specialize_with_instances(
    module: &mut TypedModule, syms: &mut SymbolInterner, diags: &mut DiagnosticBag, instances: NominalInstances,
) -> MonomorphReport {
    let seed = if instances.is_empty() {
        None
    } else {
        match NominalSeed::from_instances(&module.type_defs, &instances) {
            Ok(seed) => Some(seed),
            Err(message) => {
                diags.error(message, Span::DUMMY);
                return MonomorphReport { instances, ..Default::default() };
            }
        }
    };
    let mut report = specialize(module, syms, diags, &[], |_| false, false, seed, None).0;
    if !instances.is_empty() {
        let mut merged = instances;
        merged.extend(report.instances);
        report.instances = merged;
    }
    report
}

pub fn specialize_object(
    module: &mut TypedModule,
    syms: &mut SymbolInterner,
    diags: &mut DiagnosticBag,
    external_declarations: &[ImportDeclaration],
    imported: impl Fn(BindingId) -> bool,
) -> Vec<ImportDeclaration> {
    specialize(module, syms, diags, external_declarations, imported, true, None, None).1
}

fn specialize(
    module: &mut TypedModule,
    syms: &mut SymbolInterner,
    diags: &mut DiagnosticBag,
    external_declarations: &[ImportDeclaration],
    imported: impl Fn(BindingId) -> bool,
    is_object: bool,
    seed: Option<NominalSeed<'_>>,
    layouts: Option<Vec<TypeDef>>,
) -> (MonomorphReport, Vec<ImportDeclaration>) {
    let existing = layouts.as_ref().map_or(0, Vec::len);
    let mut mono = Monomorphizer::new(module, layouts);
    if let Some(seed) = seed { mono.spec_to_orig = seed; }
    if existing == 0 {
        for (i, def) in module.type_defs.iter().enumerate() {
            if def.type_params.is_empty() {
                mono.type_defs[i].kind = mono.specialize_typedef_kind(&def.kind, &[], syms);
            }
        }
        mono.report_type_error(Span::DUMMY, syms, diags);
    }
    let (defs, declarations, spec_origins) =
        mono.run(&module.defs, syms, diags, external_declarations, imported, is_object);
    let Monomorphizer { mut type_defs, mut report, spec_to_orig, .. } = mono;
    report.instances = spec_to_orig.added;
    let sendable_flags: Vec<bool> = type_defs[existing..]
        .iter()
        .map(|td| {
            if td.type_params.is_empty() {
                Type::Named { def: td.id, args: Vec::new() }.is_sendable(&type_defs)
            } else {
                td.is_sendable
            }
        })
        .collect();
    for (td, is_s) in type_defs[existing..].iter_mut().zip(sendable_flags) {
        td.is_sendable = is_s;
    }
    module.defs = defs;
    module.type_defs = type_defs;
    module.protocol_defs.clear();
    module.protocol_impls.clear();
    propagate_and_check_declared_alloc_effects(module, &spec_origins, diags);
    verify_post_mono_soundness(module, &declarations, syms, diags);
    (report, declarations)
}

fn expr_is_alloc_fn_value(
    expr: &TypedExpr,
    alloc_fns: &HashSet<BindingId>,
    local_alloc_vars: &HashSet<BindingId>,
) -> bool {
    if let Type::Fn { effects, .. } = &expr.ty {
        if effects.concrete.contains(flisp_common::Effect::Alloc) {
            return true;
        }
    }
    match &expr.kind {
        TypedExprKind::Var { id, .. } => alloc_fns.contains(id) || local_alloc_vars.contains(id),
        TypedExprKind::Fn { body, effect_row, .. } => {
            effect_row.concrete.contains(flisp_common::Effect::Alloc)
                || expr_uses_alloc_fn(body, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::If { then_branch, else_branch, .. } => {
            expr_is_alloc_fn_value(then_branch, alloc_fns, local_alloc_vars)
                || expr_is_alloc_fn_value(else_branch, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::Let { id, init, body, .. } => {
            if expr_is_alloc_fn_value(init, alloc_fns, local_alloc_vars) {
                let mut inner = local_alloc_vars.clone();
                inner.insert(*id);
                expr_is_alloc_fn_value(body, alloc_fns, &inner)
            } else {
                expr_is_alloc_fn_value(body, alloc_fns, local_alloc_vars)
            }
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut inner = local_alloc_vars.clone();
            loop {
                let mut changed = false;
                for (bid, _, _, init) in bindings {
                    if !inner.contains(bid) && expr_is_alloc_fn_value(init, alloc_fns, &inner) {
                        inner.insert(*bid);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            expr_is_alloc_fn_value(body, alloc_fns, &inner)
        }
        TypedExprKind::Begin(es) => {
            es.last().is_some_and(|e| expr_is_alloc_fn_value(e, alloc_fns, local_alloc_vars))
        }
        TypedExprKind::Match { arms, .. } => {
            arms.iter().any(|a| expr_is_alloc_fn_value(&a.body, alloc_fns, local_alloc_vars))
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            if expr_is_alloc_fn_value(body, alloc_fns, local_alloc_vars) {
                return true;
            }
            let mut inner = local_alloc_vars.clone();
            inner.remove(err_id);
            expr_is_alloc_fn_value(handler, alloc_fns, &inner)
        }
        TypedExprKind::WithDelimiter { body } => {
            expr_is_alloc_fn_value(body, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let mut inner = local_alloc_vars.clone();
            inner.remove(scope_id);
            expr_is_alloc_fn_value(body, alloc_fns, &inner)
        }
        TypedExprKind::WithScratch { buf_id, body, .. } => {
            let mut inner = local_alloc_vars.clone();
            inner.remove(buf_id);
            expr_is_alloc_fn_value(body, alloc_fns, &inner)
        }
        _ => false,
    }
}

fn expr_uses_alloc_fn(
    expr: &TypedExpr,
    alloc_fns: &HashSet<BindingId>,
    local_alloc_vars: &HashSet<BindingId>,
) -> bool {
    if expr.effects.contains(flisp_common::Effect::Alloc) {
        return true;
    }
    match &expr.kind {
        TypedExprKind::App { callee, args } => {
            if expr_is_alloc_fn_value(callee, alloc_fns, local_alloc_vars) {
                return true;
            }
            expr_uses_alloc_fn(callee, alloc_fns, local_alloc_vars)
                || args.iter().any(|a| expr_uses_alloc_fn(a, alloc_fns, local_alloc_vars))
        }
        TypedExprKind::Fn { .. } | TypedExprKind::Vau { .. } => false,
        TypedExprKind::If { cond, then_branch, else_branch } => {
            expr_uses_alloc_fn(cond, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(then_branch, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(else_branch, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::Let { id, init, body, .. } => {
            if expr_uses_alloc_fn(init, alloc_fns, local_alloc_vars) {
                return true;
            }
            if expr_is_alloc_fn_value(init, alloc_fns, local_alloc_vars) {
                let mut inner = local_alloc_vars.clone();
                inner.insert(*id);
                expr_uses_alloc_fn(body, alloc_fns, &inner)
            } else {
                expr_uses_alloc_fn(body, alloc_fns, local_alloc_vars)
            }
        }
        TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            expr_uses_alloc_fn(init, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(body, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut inner = local_alloc_vars.clone();
            loop {
                let mut changed = false;
                for (bid, _, _, init) in bindings {
                    if !inner.contains(bid) && expr_is_alloc_fn_value(init, alloc_fns, &inner) {
                        inner.insert(*bid);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            bindings.iter().any(|(_, _, _, e)| expr_uses_alloc_fn(e, alloc_fns, &inner))
                || expr_uses_alloc_fn(body, alloc_fns, &inner)
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            es.iter().any(|e| expr_uses_alloc_fn(e, alloc_fns, local_alloc_vars))
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::WithTaskScope { body: target, .. }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            expr_uses_alloc_fn(target, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::CallCC { func } => {
            expr_is_alloc_fn_value(func, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(func, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::FieldSet { target, value, .. } => {
            expr_uses_alloc_fn(target, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(value, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::Match { scrutinee, arms } => {
            expr_uses_alloc_fn(scrutinee, alloc_fns, local_alloc_vars)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_uses_alloc_fn(g, alloc_fns, local_alloc_vars))
                        || expr_uses_alloc_fn(&a.body, alloc_fns, local_alloc_vars)
                })
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            expr_is_alloc_fn_value(enter, alloc_fns, local_alloc_vars)
                || expr_is_alloc_fn_value(body, alloc_fns, local_alloc_vars)
                || expr_is_alloc_fn_value(exit, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(enter, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(body, alloc_fns, local_alloc_vars)
                || expr_uses_alloc_fn(exit, alloc_fns, local_alloc_vars)
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => false,
    }
}

fn check_nested_declared_fn_allocs(
    expr: &TypedExpr,
    alloc_fns: &HashSet<BindingId>,
    local_alloc_vars: &HashSet<BindingId>,
    declared_local: &HashMap<Span, EffectSet>,
    diags: &mut DiagnosticBag,
) {
    match &expr.kind {
        TypedExprKind::Fn { body, .. } => {
            if let Some(&declared) = declared_local.get(&expr.span) {
                if !declared.contains(flisp_common::Effect::Alloc)
                    && expr_uses_alloc_fn(body, alloc_fns, local_alloc_vars)
                {
                    let dup = diags.items().iter().any(|d| {
                        d.code == Some("E0220") && d.labels.iter().any(|l| l.span == expr.span)
                    });
                    if !dup {
                        diags.push(
                            Diagnostic::error(format!(
                                "specialized function allocates (e.g. via BigInt arithmetic), exceeding declared `{declared}`"
                            ))
                            .with_code("E0220")
                            .with_span(expr.span, "allocation introduced by specialization")
                            .with_origin(expr.origin),
                        );
                    }
                }
            }
            check_nested_declared_fn_allocs(body, alloc_fns, local_alloc_vars, declared_local, diags);
        }
        TypedExprKind::App { callee, args } => {
            check_nested_declared_fn_allocs(callee, alloc_fns, local_alloc_vars, declared_local, diags);
            for a in args {
                check_nested_declared_fn_allocs(a, alloc_fns, local_alloc_vars, declared_local, diags);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            check_nested_declared_fn_allocs(cond, alloc_fns, local_alloc_vars, declared_local, diags);
            check_nested_declared_fn_allocs(then_branch, alloc_fns, local_alloc_vars, declared_local, diags);
            check_nested_declared_fn_allocs(else_branch, alloc_fns, local_alloc_vars, declared_local, diags);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            check_nested_declared_fn_allocs(init, alloc_fns, local_alloc_vars, declared_local, diags);
            if expr_is_alloc_fn_value(init, alloc_fns, local_alloc_vars) {
                let mut inner = local_alloc_vars.clone();
                inner.insert(*id);
                check_nested_declared_fn_allocs(body, alloc_fns, &inner, declared_local, diags);
            } else {
                check_nested_declared_fn_allocs(body, alloc_fns, local_alloc_vars, declared_local, diags);
            }
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut inner = local_alloc_vars.clone();
            loop {
                let mut changed = false;
                for (bid, _, _, init) in bindings {
                    if !inner.contains(bid) && expr_is_alloc_fn_value(init, alloc_fns, &inner) {
                        inner.insert(*bid);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for (_, _, _, init) in bindings {
                check_nested_declared_fn_allocs(init, alloc_fns, &inner, declared_local, diags);
            }
            check_nested_declared_fn_allocs(body, alloc_fns, &inner, declared_local, diags);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                check_nested_declared_fn_allocs(e, alloc_fns, local_alloc_vars, declared_local, diags);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::WithTaskScope { body: target, .. }
        | TypedExprKind::Vau { body: target, .. }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            check_nested_declared_fn_allocs(target, alloc_fns, local_alloc_vars, declared_local, diags);
        }
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Try { body: target, handler: value, .. }
        | TypedExprKind::WithScratch { len: target, body: value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            check_nested_declared_fn_allocs(target, alloc_fns, local_alloc_vars, declared_local, diags);
            check_nested_declared_fn_allocs(value, alloc_fns, local_alloc_vars, declared_local, diags);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            check_nested_declared_fn_allocs(scrutinee, alloc_fns, local_alloc_vars, declared_local, diags);
            for a in arms {
                if let Some(ref g) = a.guard {
                    check_nested_declared_fn_allocs(g, alloc_fns, local_alloc_vars, declared_local, diags);
                }
                check_nested_declared_fn_allocs(&a.body, alloc_fns, local_alloc_vars, declared_local, diags);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            check_nested_declared_fn_allocs(enter, alloc_fns, local_alloc_vars, declared_local, diags);
            check_nested_declared_fn_allocs(body, alloc_fns, local_alloc_vars, declared_local, diags);
            check_nested_declared_fn_allocs(exit, alloc_fns, local_alloc_vars, declared_local, diags);
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn propagate_and_check_declared_alloc_effects(
    module: &mut TypedModule,
    spec_origins: &HashMap<BindingId, BindingId>,
    diags: &mut DiagnosticBag,
) {
    let mut alloc_fns: HashSet<BindingId> = HashSet::new();
    let empty_locals: HashSet<BindingId> = HashSet::new();
    for def in &module.defs {
        if let TypedExprKind::Fn { body, effect_row, .. } = &def.init.kind {
            if body.effects.contains(flisp_common::Effect::Alloc)
                || effect_row.concrete.contains(flisp_common::Effect::Alloc)
            {
                alloc_fns.insert(def.id);
            }
        } else if matches!(def.ty, Type::Fn { .. })
            && expr_is_alloc_fn_value(&def.init, &alloc_fns, &empty_locals)
        {
            alloc_fns.insert(def.id);
        }
    }
    loop {
        let mut changed = false;
        for def in &mut module.defs {
            if alloc_fns.contains(&def.id) {
                continue;
            }
            if let TypedExprKind::Fn { body, effect_row, .. } = &mut def.init.kind {
                if expr_uses_alloc_fn(body, &alloc_fns, &empty_locals) {
                    alloc_fns.insert(def.id);
                    effect_row.concrete = effect_row.concrete.union(EffectSet::ALLOC);
                    if let Type::Fn { effects, .. } = &mut def.init.ty {
                        effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                    }
                    if let Type::Fn { effects, .. } = &mut def.ty {
                        effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                    }
                    changed = true;
                }
            } else if matches!(def.ty, Type::Fn { .. })
                && expr_is_alloc_fn_value(&def.init, &alloc_fns, &empty_locals)
            {
                alloc_fns.insert(def.id);
                if let Type::Fn { effects, .. } = &mut def.init.ty {
                    effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                }
                if let Type::Fn { effects, .. } = &mut def.ty {
                    effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for def in &mut module.defs {
        refresh_alloc_effects_in_expr(&mut def.init, &alloc_fns, &empty_locals);
        def.effects = def.init.effects;
        if alloc_fns.contains(&def.id) {
            if let Type::Fn { effects, .. } = &mut def.ty {
                effects.concrete = effects.concrete.union(EffectSet::ALLOC);
            }
            if let Type::Fn { effects, .. } = &mut def.init.ty {
                effects.concrete = effects.concrete.union(EffectSet::ALLOC);
            }
        }
    }
    // Track functions (including local/top-level aliases and let-wrapped closures) that directly
    // or transitively perform an allocation themselves, as opposed to calling a callback parameter.
    let mut direct_alloc_fns: HashSet<BindingId> = HashSet::new();
    loop {
        let mut changed = false;
        for def in &module.defs {
            if direct_alloc_fns.contains(&def.id) {
                continue;
            }
            if expr_returns_alloc_fn(&def.init, &direct_alloc_fns, &empty_locals) {
                direct_alloc_fns.insert(def.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for def in &module.defs {
        if direct_alloc_fns.contains(&def.id) {
            let orig_bid = spec_origins.get(&def.id).copied().unwrap_or(def.id);
            if let Some(&declared) = module.declared_fn_effects.get(&orig_bid) {
                if !declared.contains(flisp_common::Effect::Alloc) {
                    diags.push(
                        Diagnostic::error(format!(
                            "specialized function allocates (e.g. via BigInt arithmetic), exceeding declared `{declared}`"
                        ))
                        .with_code("E0220")
                        .with_span(def.span, "allocation introduced by specialization")
                        .with_origin(def.init.origin),
                    );
                }
            }
        }
        if !module.declared_local_fn_effects.is_empty() {
            match &def.init.kind {
                TypedExprKind::Fn { body, .. } => {
                    check_nested_declared_fn_allocs(
                        body,
                        &alloc_fns,
                        &empty_locals,
                        &module.declared_local_fn_effects,
                        diags,
                    );
                }
                _ => {
                    check_nested_declared_fn_allocs(
                        &def.init,
                        &alloc_fns,
                        &empty_locals,
                        &module.declared_local_fn_effects,
                        diags,
                    );
                }
            }
        }
    }
    let mut top_val_env: HashMap<BindingId, Type> = module
        .defs
        .iter()
        .map(|d| (d.id, d.ty.clone()))
        .collect();
    for def in &module.defs {
        check_post_mono_fn_alloc_subtyping(&def.init, &module.type_defs, &mut top_val_env, diags);
    }
}

fn post_mono_type_has_effect_vars(ty: &Type) -> bool {
    match ty {
        Type::Fn { params, rest, ret, effects, .. } => {
            !effects.vars.is_empty()
                || params.iter().any(post_mono_type_has_effect_vars)
                || rest.as_deref().is_some_and(post_mono_type_has_effect_vars)
                || post_mono_type_has_effect_vars(ret)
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
        | Type::Task(t) => post_mono_type_has_effect_vars(t),
        Type::Named { args, .. } => args.iter().any(post_mono_type_has_effect_vars),
        _ => false,
    }
}

fn post_mono_resolved_expr_ty(expr: &TypedExpr, val_env: &HashMap<BindingId, Type>) -> Type {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => val_env
            .get(id)
            .filter(|t| !post_mono_type_has_effect_vars(t))
            .cloned()
            .unwrap_or_else(|| expr.ty.clone()),
        TypedExprKind::Begin(es) => es
            .last()
            .map(|last| post_mono_resolved_expr_ty(last, val_env))
            .unwrap_or_else(|| expr.ty.clone()),
        TypedExprKind::Let { id, init, body, .. } => {
            let mut inner = val_env.clone();
            let init_ty = post_mono_resolved_expr_ty(init, val_env);
            inner.insert(*id, init_ty);
            post_mono_resolved_expr_ty(body, &inner)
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
            post_mono_resolved_expr_ty(body, &inner)
        }
        TypedExprKind::WithDelimiter { body } => post_mono_resolved_expr_ty(body, val_env),
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let mut inner = val_env.clone();
            inner.insert(*scope_id, Type::TaskScope);
            post_mono_resolved_expr_ty(body, &inner)
        }
        TypedExprKind::WithScratch { region, buf_id, elem_ty, body, .. } => {
            let mut inner = val_env.clone();
            inner.insert(
                *buf_id,
                Type::ScratchSlice { region: *region, elem: Box::new(elem_ty.clone()) },
            );
            post_mono_resolved_expr_ty(body, &inner)
        }
        _ => expr.ty.clone(),
    }
}

fn check_post_mono_row_alloc_subeffect(
    allowed: &flisp_common::EffectRow,
    actual: &flisp_common::EffectRow,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
    diags: &mut DiagnosticBag,
) {
    if allowed.vars.is_empty()
        && actual.concrete.contains(flisp_common::Effect::Alloc)
        && !allowed.concrete.contains(flisp_common::Effect::Alloc)
    {
        let already = diags.items().iter().any(|d| {
            d.code == Some("E0220") && d.labels.iter().any(|l| l.span == span)
        });
        if !already {
            diags.push(
                Diagnostic::error(format!(
                    "specialized function allocates (has effects `{}`), exceeding expected `{}`",
                    actual.concrete, allowed.concrete
                ))
                .with_code("E0220")
                .with_span(span, "allocation introduced by specialization exceeds expected effect bound")
                .with_origin(origin),
            );
        }
    }
}

fn check_post_mono_type_alloc_subtyping(
    exp: &Type,
    act: &Type,
    variance: i8,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
    diags: &mut DiagnosticBag,
) {
    match (exp, act) {
        (
            Type::Fn { params: ep, rest: er, ret: eret, effects: eeff, .. },
            Type::Fn { params: ap, rest: ar, ret: aret, effects: aeff, .. },
        ) => {
            if variance >= 0 {
                check_post_mono_row_alloc_subeffect(eeff, aeff, span, origin, diags);
            }
            if variance <= 0 {
                check_post_mono_row_alloc_subeffect(aeff, eeff, span, origin, diags);
            }
            check_post_mono_type_alloc_subtyping(eret, aret, variance, span, origin, diags);
            for (p1, p2) in ep.iter().zip(ap.iter()) {
                check_post_mono_type_alloc_subtyping(p1, p2, -variance, span, origin, diags);
            }
            if let (Some(r1), Some(r2)) = (er, ar) {
                check_post_mono_type_alloc_subtyping(r1, r2, -variance, span, origin, diags);
            }
        }
        (Type::Cell(a), Type::Cell(b))
        | (Type::Buffer(a), Type::Buffer(b))
        | (Type::Slice(a), Type::Slice(b))
        | (Type::Channel(a), Type::Channel(b)) => {
            check_post_mono_type_alloc_subtyping(a, b, 0, span, origin, diags);
        }
        (Type::Array { elem: a, .. }, Type::Array { elem: b, .. }) => {
            check_post_mono_type_alloc_subtyping(a, b, 0, span, origin, diags);
        }
        (Type::ReadSlice(a), Type::ReadSlice(b))
        | (Type::FrozenBuffer(a), Type::FrozenBuffer(b))
        | (Type::Task(a), Type::Task(b)) => {
            check_post_mono_type_alloc_subtyping(a, b, variance, span, origin, diags);
        }
        (Type::Continuation(a), Type::Continuation(b)) => {
            check_post_mono_type_alloc_subtyping(a, b, -variance, span, origin, diags);
        }
        (Type::Named { def: d1, args: a1 }, Type::Named { def: d2, args: a2 }) if d1 == d2 => {
            for (x, y) in a1.iter().zip(a2.iter()) {
                check_post_mono_type_alloc_subtyping(x, y, 0, span, origin, diags);
            }
        }
        _ => {}
    }
}

fn collect_post_mono_pattern_var_types(
    pat: &TypedPattern,
    ty: &Type,
    type_defs: &[TypeDef],
    out: &mut Vec<(BindingId, Type)>,
) {
    match pat {
        TypedPattern::Bind(id) => out.push((*id, ty.clone())),
        TypedPattern::Record(fields) => {
            if let Type::Named { def, .. } = ty {
                if let Some(td) = type_defs.get(def.0 as usize) {
                    if let TypeDefKind::Record(rec) = td.kind.effective() {
                        for (idx, fpat) in fields {
                            if let Some(fdef) = rec.fields.get(*idx) {
                                collect_post_mono_pattern_var_types(fpat, &fdef.ty, type_defs, out);
                            }
                        }
                    }
                }
            }
        }
        TypedPattern::Variant { tag, fields } => {
            if let Type::Named { def, .. } = ty {
                if let Some(td) = type_defs.get(def.0 as usize) {
                    if let TypeDefKind::Sum(sum) = td.kind.effective() {
                        if let Some(vdef) = sum.variants.iter().find(|v| v.tag == *tag) {
                            for (fty, fpat) in vdef.fields.iter().zip(fields.iter()) {
                                collect_post_mono_pattern_var_types(fpat, fty, type_defs, out);
                            }
                        }
                    }
                }
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

fn check_post_mono_fn_alloc_subtyping(
    expr: &TypedExpr,
    type_defs: &[TypeDef],
    val_env: &mut HashMap<BindingId, Type>,
    diags: &mut DiagnosticBag,
) {
    match &expr.kind {
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
        TypedExprKind::Fn { params, body, .. } => {
            let mut saved = Vec::with_capacity(params.len());
            for p in params {
                saved.push((p.id, val_env.insert(p.id, p.ty.clone())));
            }
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            if let Type::Fn { ret, .. } = &expr.ty {
                let body_ty = post_mono_resolved_expr_ty(body, val_env);
                check_post_mono_type_alloc_subtyping(ret, &body_ty, 1, body.span, body.origin, diags);
            }
            for (bid, prev) in saved {
                if let Some(t) = prev {
                    val_env.insert(bid, t);
                } else {
                    val_env.remove(&bid);
                }
            }
        }
        TypedExprKind::App { callee, args } => {
            check_post_mono_fn_alloc_subtyping(callee, type_defs, val_env, diags);
            for a in args {
                check_post_mono_fn_alloc_subtyping(a, type_defs, val_env, diags);
            }
            let callee_ty = post_mono_resolved_expr_ty(callee, val_env);
            if let Type::Fn { params, rest, .. } = &callee_ty {
                for (i, a) in args.iter().enumerate() {
                    let arg_ty = post_mono_resolved_expr_ty(a, val_env);
                    if let Some(p) = params.get(i) {
                        check_post_mono_type_alloc_subtyping(p, &arg_ty, 1, a.span, a.origin, diags);
                    } else if let Some(r) = rest {
                        check_post_mono_type_alloc_subtyping(r, &arg_ty, 1, a.span, a.origin, diags);
                    }
                }
            }
        }
        TypedExprKind::Let { id, init, body, .. } => {
            check_post_mono_fn_alloc_subtyping(init, type_defs, val_env, diags);
            let init_ty = post_mono_resolved_expr_ty(init, val_env);
            let prev = val_env.insert(*id, init_ty);
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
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
            for (_, _, _, init) in bindings {
                check_post_mono_fn_alloc_subtyping(init, type_defs, val_env, diags);
            }
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            for (bid, prev) in saved {
                if let Some(t) = prev {
                    val_env.insert(bid, t);
                } else {
                    val_env.remove(&bid);
                }
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            check_post_mono_fn_alloc_subtyping(cond, type_defs, val_env, diags);
            check_post_mono_fn_alloc_subtyping(then_branch, type_defs, val_env, diags);
            check_post_mono_fn_alloc_subtyping(else_branch, type_defs, val_env, diags);
            let then_ty = post_mono_resolved_expr_ty(then_branch, val_env);
            let else_ty = post_mono_resolved_expr_ty(else_branch, val_env);
            check_post_mono_type_alloc_subtyping(&expr.ty, &then_ty, 1, then_branch.span, then_branch.origin, diags);
            check_post_mono_type_alloc_subtyping(&expr.ty, &else_ty, 1, else_branch.span, else_branch.origin, diags);
        }
        TypedExprKind::Begin(es) => {
            for e in es {
                check_post_mono_fn_alloc_subtyping(e, type_defs, val_env, diags);
            }
        }
        TypedExprKind::Intrinsic { op, args, .. } => {
            for a in args {
                check_post_mono_fn_alloc_subtyping(a, type_defs, val_env, diags);
            }
            match op {
                Intrinsic::CellNew => {
                    if let (Type::Cell(elem), Some(val_arg)) = (&expr.ty, args.first()) {
                        let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                        check_post_mono_type_alloc_subtyping(elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                    }
                }
                Intrinsic::CellSet => {
                    if let (Some(cell_arg), Some(val_arg)) = (args.first(), args.get(1)) {
                        if let Type::Cell(elem) = post_mono_resolved_expr_ty(cell_arg, val_env) {
                            let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                            check_post_mono_type_alloc_subtyping(&elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                        }
                    }
                }
                Intrinsic::BufNew => {
                    if let (Type::Buffer(elem), Some(val_arg)) = (&expr.ty, args.get(1)) {
                        let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                        check_post_mono_type_alloc_subtyping(elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                    }
                }
                Intrinsic::BufSet | Intrinsic::SliceSet => {
                    if let (Some(cont_arg), Some(val_arg)) = (args.first(), args.get(2)) {
                        match post_mono_resolved_expr_ty(cont_arg, val_env) {
                            Type::Buffer(elem) | Type::Slice(elem) | Type::ScratchSlice { elem, .. } => {
                                let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                                check_post_mono_type_alloc_subtyping(&elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                            }
                            _ => {}
                        }
                    }
                }
                Intrinsic::SliceCopy => {
                    if let (Some(dst_arg), Some(src_arg)) = (args.first(), args.get(1)) {
                        if let Type::Slice(dst_elem) = post_mono_resolved_expr_ty(dst_arg, val_env) {
                            let src_elem = match post_mono_resolved_expr_ty(src_arg, val_env) {
                                Type::Slice(e)
                                | Type::ReadSlice(e)
                                | Type::Buffer(e)
                                | Type::FrozenBuffer(e) => Some(e),
                                _ => None,
                            };
                            if let Some(src_elem) = src_elem {
                                check_post_mono_type_alloc_subtyping(&dst_elem, &src_elem, 1, src_arg.span, src_arg.origin, diags);
                            }
                        }
                    }
                }
                Intrinsic::SliceFill => {
                    if let (Some(cont_arg), Some(val_arg)) = (args.first(), args.get(1)) {
                        match post_mono_resolved_expr_ty(cont_arg, val_env) {
                            Type::Slice(elem) | Type::ScratchSlice { elem, .. } => {
                                let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                                check_post_mono_type_alloc_subtyping(&elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                            }
                            _ => {}
                        }
                    }
                }
                Intrinsic::MakeArray => {
                    if let (Type::Array { elem, .. }, Some(val_arg)) = (&expr.ty, args.first()) {
                        let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                        check_post_mono_type_alloc_subtyping(elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                    }
                }
                Intrinsic::ArraySet => {
                    if let (Some(arr_arg), Some(val_arg)) = (args.first(), args.last()) {
                        if args.len() >= 2 {
                            if let Type::Array { elem, .. } = post_mono_resolved_expr_ty(arr_arg, val_env) {
                                let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                                check_post_mono_type_alloc_subtyping(&elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                            }
                        }
                    }
                }
                Intrinsic::ChanSend => {
                    if let (Some(ch_arg), Some(val_arg)) = (args.first(), args.get(1)) {
                        if let Type::Channel(elem) = post_mono_resolved_expr_ty(ch_arg, val_env) {
                            let val_ty = post_mono_resolved_expr_ty(val_arg, val_env);
                            check_post_mono_type_alloc_subtyping(&elem, &val_ty, 1, val_arg.span, val_arg.origin, diags);
                        }
                    }
                }
                _ => {}
            }
        }
        TypedExprKind::MakeRecord { type_id, fields, .. } => {
            for f in fields {
                check_post_mono_fn_alloc_subtyping(f, type_defs, val_env, diags);
            }
            if let Some(td) = type_defs.get(type_id.0 as usize) {
                if let TypeDefKind::Record(rec) = td.kind.effective() {
                    for (fdef, fexpr) in rec.fields.iter().zip(fields.iter()) {
                        let act_ty = post_mono_resolved_expr_ty(fexpr, val_env);
                        check_post_mono_type_alloc_subtyping(&fdef.ty, &act_ty, 1, fexpr.span, fexpr.origin, diags);
                    }
                }
            }
        }
        TypedExprKind::MakeVariant { type_id, tag, fields, .. } => {
            for f in fields {
                check_post_mono_fn_alloc_subtyping(f, type_defs, val_env, diags);
            }
            if let Some(td) = type_defs.get(type_id.0 as usize) {
                if let TypeDefKind::Sum(sum) = td.kind.effective() {
                    if let Some(vdef) = sum.variants.iter().find(|v| v.tag == *tag) {
                        for (fty, fexpr) in vdef.fields.iter().zip(fields.iter()) {
                            let act_ty = post_mono_resolved_expr_ty(fexpr, val_env);
                            check_post_mono_type_alloc_subtyping(fty, &act_ty, 1, fexpr.span, fexpr.origin, diags);
                        }
                    }
                }
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            check_post_mono_fn_alloc_subtyping(target, type_defs, val_env, diags);
        }
        TypedExprKind::FieldSet { target, type_id, field_idx, value } => {
            check_post_mono_fn_alloc_subtyping(target, type_defs, val_env, diags);
            check_post_mono_fn_alloc_subtyping(value, type_defs, val_env, diags);
            if let Some(td) = type_defs.get(type_id.0 as usize) {
                if let TypeDefKind::Record(rec) = td.kind.effective() {
                    if let Some(fdef) = rec.fields.get(*field_idx) {
                        let act_ty = post_mono_resolved_expr_ty(value, val_env);
                        check_post_mono_type_alloc_subtyping(&fdef.ty, &act_ty, 1, value.span, value.origin, diags);
                    }
                }
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            check_post_mono_fn_alloc_subtyping(scrutinee, type_defs, val_env, diags);
            for a in arms {
                let mut pat_bindings = Vec::new();
                collect_post_mono_pattern_var_types(&a.pattern, &scrutinee.ty, type_defs, &mut pat_bindings);
                let mut saved = Vec::with_capacity(pat_bindings.len());
                for (bid, bty) in pat_bindings {
                    saved.push((bid, val_env.insert(bid, bty)));
                }
                if let Some(g) = &a.guard {
                    check_post_mono_fn_alloc_subtyping(g, type_defs, val_env, diags);
                }
                check_post_mono_fn_alloc_subtyping(&a.body, type_defs, val_env, diags);
                let arm_ty = post_mono_resolved_expr_ty(&a.body, val_env);
                check_post_mono_type_alloc_subtyping(&expr.ty, &arm_ty, 1, a.body.span, a.body.origin, diags);
                for (bid, prev) in saved {
                    if let Some(t) = prev {
                        val_env.insert(bid, t);
                    } else {
                        val_env.remove(&bid);
                    }
                }
            }
        }
        TypedExprKind::Try { body, err_id, err_ty, handler, .. } => {
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            let body_ty = post_mono_resolved_expr_ty(body, val_env);
            check_post_mono_type_alloc_subtyping(&expr.ty, &body_ty, 1, body.span, body.origin, diags);
            let prev = val_env.insert(*err_id, err_ty.clone());
            check_post_mono_fn_alloc_subtyping(handler, type_defs, val_env, diags);
            let handler_ty = post_mono_resolved_expr_ty(handler, val_env);
            check_post_mono_type_alloc_subtyping(&expr.ty, &handler_ty, 1, handler.span, handler.origin, diags);
            if let Some(t) = prev {
                val_env.insert(*err_id, t);
            } else {
                val_env.remove(err_id);
            }
        }
        TypedExprKind::WithDelimiter { body } => {
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            let body_ty = post_mono_resolved_expr_ty(body, val_env);
            check_post_mono_type_alloc_subtyping(&expr.ty, &body_ty, 1, body.span, body.origin, diags);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let prev = val_env.insert(*scope_id, Type::TaskScope);
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            let body_ty = post_mono_resolved_expr_ty(body, val_env);
            check_post_mono_type_alloc_subtyping(&expr.ty, &body_ty, 1, body.span, body.origin, diags);
            if let Some(t) = prev {
                val_env.insert(*scope_id, t);
            } else {
                val_env.remove(scope_id);
            }
        }
        TypedExprKind::WithScratch { region, buf_id, elem_ty, len, body, .. } => {
            check_post_mono_fn_alloc_subtyping(len, type_defs, val_env, diags);
            let prev = val_env.insert(
                *buf_id,
                Type::ScratchSlice { region: *region, elem: Box::new(elem_ty.clone()) },
            );
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            let body_ty = post_mono_resolved_expr_ty(body, val_env);
            check_post_mono_type_alloc_subtyping(&expr.ty, &body_ty, 1, body.span, body.origin, diags);
            if let Some(t) = prev {
                val_env.insert(*buf_id, t);
            } else {
                val_env.remove(buf_id);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            check_post_mono_fn_alloc_subtyping(enter, type_defs, val_env, diags);
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            check_post_mono_fn_alloc_subtyping(exit, type_defs, val_env, diags);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            let mut saved = Vec::with_capacity(syntax_params.len() + 1);
            for (sid, _) in syntax_params {
                saved.push((*sid, val_env.insert(*sid, Type::Syntax)));
            }
            saved.push((env_param.0, val_env.insert(env_param.0, Type::Environment)));
            check_post_mono_fn_alloc_subtyping(body, type_defs, val_env, diags);
            for (bid, prev) in saved {
                if let Some(t) = prev {
                    val_env.insert(bid, t);
                } else {
                    val_env.remove(&bid);
                }
            }
        }
        TypedExprKind::Operate { operative, env, .. } => {
            check_post_mono_fn_alloc_subtyping(operative, type_defs, val_env, diags);
            check_post_mono_fn_alloc_subtyping(env, type_defs, val_env, diags);
        }
    }
}

fn refresh_alloc_effects_in_expr(
    expr: &mut TypedExpr,
    alloc_fns: &HashSet<BindingId>,
    local_alloc_vars: &HashSet<BindingId>,
) {
    match &mut expr.kind {
        TypedExprKind::Var { id, .. } => {
            if alloc_fns.contains(id) || local_alloc_vars.contains(id) {
                if let Type::Fn { effects, .. } = &mut expr.ty {
                    effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::Fn { params, effect_row, body, .. } => {
            let mut inner = local_alloc_vars.clone();
            for p in params {
                inner.remove(&p.id);
            }
            refresh_alloc_effects_in_expr(body, alloc_fns, &inner);
            if body.effects.contains(flisp_common::Effect::Alloc) {
                effect_row.concrete = effect_row.concrete.union(EffectSet::ALLOC);
                if let Type::Fn { effects, .. } = &mut expr.ty {
                    effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::App { callee, args } => {
            refresh_alloc_effects_in_expr(callee, alloc_fns, local_alloc_vars);
            expr.effects = expr.effects.union(callee.effects);
            if let Type::Fn { effects, .. } = &callee.ty {
                if effects.concrete.contains(flisp_common::Effect::Alloc) {
                    expr.effects = expr.effects.union(EffectSet::ALLOC);
                }
            }
            for a in args {
                refresh_alloc_effects_in_expr(a, alloc_fns, local_alloc_vars);
                expr.effects = expr.effects.union(a.effects);
            }
        }
        TypedExprKind::Let { id, init, body, .. } => {
            refresh_alloc_effects_in_expr(init, alloc_fns, local_alloc_vars);
            let mut inner = local_alloc_vars.clone();
            if matches!(&init.ty, Type::Fn { effects, .. } if effects.concrete.contains(flisp_common::Effect::Alloc)) {
                inner.insert(*id);
            } else {
                inner.remove(id);
            }
            refresh_alloc_effects_in_expr(body, alloc_fns, &inner);
            expr.effects = expr.effects.union(init.effects).union(body.effects);
            if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: body_eff, .. }) = (&mut expr.ty, &body.ty) {
                if body_eff.concrete.contains(flisp_common::Effect::Alloc) {
                    out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut inner = local_alloc_vars.clone();
            for (bid, _, _, _) in bindings.iter() {
                inner.remove(bid);
            }
            loop {
                let mut changed = false;
                for (bid, _, _, init) in bindings.iter() {
                    if !inner.contains(bid) && expr_is_alloc_fn_value(init, alloc_fns, &inner) {
                        inner.insert(*bid);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            for (bid, _, ty, init) in bindings.iter_mut() {
                refresh_alloc_effects_in_expr(init, alloc_fns, &inner);
                expr.effects = expr.effects.union(init.effects);
                if inner.contains(bid) {
                    if let Type::Fn { effects, .. } = ty {
                        effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                    }
                    if let Type::Fn { effects, .. } = &mut init.ty {
                        effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                    }
                }
            }
            refresh_alloc_effects_in_expr(body, alloc_fns, &inner);
            expr.effects = expr.effects.union(body.effects);
            if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: body_eff, .. }) = (&mut expr.ty, &body.ty) {
                if body_eff.concrete.contains(flisp_common::Effect::Alloc) {
                    out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            refresh_alloc_effects_in_expr(cond, alloc_fns, local_alloc_vars);
            refresh_alloc_effects_in_expr(then_branch, alloc_fns, local_alloc_vars);
            refresh_alloc_effects_in_expr(else_branch, alloc_fns, local_alloc_vars);
            expr.effects = expr
                .effects
                .union(cond.effects)
                .union(then_branch.effects)
                .union(else_branch.effects);
            if let Type::Fn { effects: out_eff, .. } = &mut expr.ty {
                if matches!(&then_branch.ty, Type::Fn { effects, .. } if effects.concrete.contains(flisp_common::Effect::Alloc))
                    || matches!(&else_branch.ty, Type::Fn { effects, .. } if effects.concrete.contains(flisp_common::Effect::Alloc))
                {
                    out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::Begin(es) => {
            for e in es.iter_mut() {
                refresh_alloc_effects_in_expr(e, alloc_fns, local_alloc_vars);
                expr.effects = expr.effects.union(e.effects);
            }
            if let Some(last) = es.last() {
                if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: last_eff, .. }) =
                    (&mut expr.ty, &last.ty)
                {
                    if last_eff.concrete.contains(flisp_common::Effect::Alloc) {
                        out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                    }
                }
            }
        }
        TypedExprKind::Intrinsic { args, .. }
        | TypedExprKind::MakeRecord { fields: args, .. }
        | TypedExprKind::MakeVariant { fields: args, .. } => {
            for a in args {
                refresh_alloc_effects_in_expr(a, alloc_fns, local_alloc_vars);
                expr.effects = expr.effects.union(a.effects);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            refresh_alloc_effects_in_expr(target, alloc_fns, local_alloc_vars);
            expr.effects = expr.effects.union(target.effects);
        }
        TypedExprKind::WithDelimiter { body } => {
            refresh_alloc_effects_in_expr(body, alloc_fns, local_alloc_vars);
            expr.effects = expr.effects.union(body.effects);
            if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: body_eff, .. }) =
                (&mut expr.ty, &body.ty)
            {
                if body_eff.concrete.contains(flisp_common::Effect::Alloc) {
                    out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::CallCC { func } => {
            refresh_alloc_effects_in_expr(func, alloc_fns, local_alloc_vars);
            expr.effects = expr.effects.union(func.effects);
            if let Type::Fn { effects, .. } = &func.ty {
                if effects.concrete.contains(flisp_common::Effect::Alloc) {
                    expr.effects = expr.effects.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::FieldSet { target, value, .. } => {
            refresh_alloc_effects_in_expr(target, alloc_fns, local_alloc_vars);
            refresh_alloc_effects_in_expr(value, alloc_fns, local_alloc_vars);
            expr.effects = expr.effects.union(target.effects).union(value.effects);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            refresh_alloc_effects_in_expr(scrutinee, alloc_fns, local_alloc_vars);
            expr.effects = expr.effects.union(scrutinee.effects);
            for arm in arms {
                let mut inner = local_alloc_vars.clone();
                let mut bound = HashSet::new();
                collect_pattern_bindings(&arm.pattern, &mut bound);
                for b in bound {
                    inner.remove(&b);
                }
                if let Some(g) = &mut arm.guard {
                    refresh_alloc_effects_in_expr(g, alloc_fns, &inner);
                    expr.effects = expr.effects.union(g.effects);
                }
                refresh_alloc_effects_in_expr(&mut arm.body, alloc_fns, &inner);
                expr.effects = expr.effects.union(arm.body.effects);
                if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: arm_eff, .. }) =
                    (&mut expr.ty, &arm.body.ty)
                {
                    if arm_eff.concrete.contains(flisp_common::Effect::Alloc) {
                        out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                    }
                }
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            refresh_alloc_effects_in_expr(body, alloc_fns, local_alloc_vars);
            let mut inner = local_alloc_vars.clone();
            inner.remove(err_id);
            refresh_alloc_effects_in_expr(handler, alloc_fns, &inner);
            expr.effects = expr.effects.union(body.effects).union(handler.effects);
            if let Type::Fn { effects: out_eff, .. } = &mut expr.ty {
                if matches!(&body.ty, Type::Fn { effects, .. } if effects.concrete.contains(flisp_common::Effect::Alloc))
                    || matches!(&handler.ty, Type::Fn { effects, .. } if effects.concrete.contains(flisp_common::Effect::Alloc))
                {
                    out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            for sub in [enter.as_mut(), body.as_mut(), exit.as_mut()] {
                refresh_alloc_effects_in_expr(sub, alloc_fns, local_alloc_vars);
                expr.effects = expr.effects.union(sub.effects);
                if let Type::Fn { effects, .. } = &sub.ty {
                    if effects.concrete.contains(flisp_common::Effect::Alloc) {
                        expr.effects = expr.effects.union(EffectSet::ALLOC);
                    }
                }
            }
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            refresh_alloc_effects_in_expr(len, alloc_fns, local_alloc_vars);
            let mut inner = local_alloc_vars.clone();
            inner.remove(buf_id);
            refresh_alloc_effects_in_expr(body, alloc_fns, &inner);
            expr.effects = expr.effects.union(len.effects).union(body.effects);
            if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: body_eff, .. }) =
                (&mut expr.ty, &body.ty)
            {
                if body_eff.concrete.contains(flisp_common::Effect::Alloc) {
                    out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let mut inner = local_alloc_vars.clone();
            inner.remove(scope_id);
            refresh_alloc_effects_in_expr(body, alloc_fns, &inner);
            expr.effects = expr.effects.union(body.effects);
            if let (Type::Fn { effects: out_eff, .. }, Type::Fn { effects: body_eff, .. }) =
                (&mut expr.ty, &body.ty)
            {
                if body_eff.concrete.contains(flisp_common::Effect::Alloc) {
                    out_eff.concrete = out_eff.concrete.union(EffectSet::ALLOC);
                }
            }
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            let mut inner = local_alloc_vars.clone();
            for (id, _) in syntax_params {
                inner.remove(id);
            }
            inner.remove(&env_param.0);
            refresh_alloc_effects_in_expr(body, alloc_fns, &inner);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            refresh_alloc_effects_in_expr(operative, alloc_fns, local_alloc_vars);
            refresh_alloc_effects_in_expr(env, alloc_fns, local_alloc_vars);
            expr.effects = expr.effects.union(operative.effects).union(env.effects);
        }
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn collect_pattern_bindings(pat: &TypedPattern, bound: &mut HashSet<BindingId>) {
    match pat {
        TypedPattern::Bind(id) => {
            bound.insert(*id);
        }
        TypedPattern::Record(fields) => {
            for (_, f) in fields {
                collect_pattern_bindings(f, bound);
            }
        }
        TypedPattern::Variant { fields, .. } => {
            for f in fields {
                collect_pattern_bindings(f, bound);
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

fn collect_free_vars_with_types(
    expr: &TypedExpr,
    bound: &mut HashSet<BindingId>,
    out: &mut Vec<(BindingId, SymbolId, Type, Span, OriginId)>,
) {
    match &expr.kind {
        TypedExprKind::Var { id, name, .. } => {
            if !bound.contains(id) {
                out.push((*id, *name, expr.ty.clone(), expr.span, expr.origin));
            }
        }
        TypedExprKind::Fn { params, body, .. } => {
            let added: Vec<BindingId> = params.iter().filter(|p| bound.insert(p.id)).map(|p| p.id).collect();
            collect_free_vars_with_types(body, bound, out);
            for id in added {
                bound.remove(&id);
            }
        }
        TypedExprKind::Let { id, init, body, .. } => {
            collect_free_vars_with_types(init, bound, out);
            let added = bound.insert(*id);
            collect_free_vars_with_types(body, bound, out);
            if added {
                bound.remove(id);
            }
        }
        TypedExprKind::LetRec { bindings, body } => {
            let added: Vec<BindingId> = bindings.iter().filter(|(bid, _, _, _)| bound.insert(*bid)).map(|(bid, _, _, _)| *bid).collect();
            for (_, _, _, init) in bindings {
                collect_free_vars_with_types(init, bound, out);
            }
            collect_free_vars_with_types(body, bound, out);
            for id in added {
                bound.remove(&id);
            }
        }
        TypedExprKind::App { callee, args } => {
            collect_free_vars_with_types(callee, bound, out);
            for a in args {
                collect_free_vars_with_types(a, bound, out);
            }
        }
        TypedExprKind::Intrinsic { args, .. }
        | TypedExprKind::Begin(args)
        | TypedExprKind::MakeRecord { fields: args, .. }
        | TypedExprKind::MakeVariant { fields: args, .. } => {
            for a in args {
                collect_free_vars_with_types(a, bound, out);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            collect_free_vars_with_types(cond, bound, out);
            collect_free_vars_with_types(then_branch, bound, out);
            collect_free_vars_with_types(else_branch, bound, out);
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            collect_free_vars_with_types(target, bound, out);
        }
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            collect_free_vars_with_types(target, bound, out);
            collect_free_vars_with_types(value, bound, out);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            collect_free_vars_with_types(scrutinee, bound, out);
            for arm in arms {
                let mut pat_ids = HashSet::new();
                collect_pattern_bindings(&arm.pattern, &mut pat_ids);
                let added: Vec<BindingId> = pat_ids.into_iter().filter(|&id| bound.insert(id)).collect();
                if let Some(g) = &arm.guard {
                    collect_free_vars_with_types(g, bound, out);
                }
                collect_free_vars_with_types(&arm.body, bound, out);
                for id in added {
                    bound.remove(&id);
                }
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            collect_free_vars_with_types(body, bound, out);
            let added = bound.insert(*err_id);
            collect_free_vars_with_types(handler, bound, out);
            if added {
                bound.remove(err_id);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            collect_free_vars_with_types(enter, bound, out);
            collect_free_vars_with_types(body, bound, out);
            collect_free_vars_with_types(exit, bound, out);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            collect_free_vars_with_types(len, bound, out);
            let added = bound.insert(*buf_id);
            collect_free_vars_with_types(body, bound, out);
            if added {
                bound.remove(buf_id);
            }
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let added = bound.insert(*scope_id);
            collect_free_vars_with_types(body, bound, out);
            if added {
                bound.remove(scope_id);
            }
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            let mut added: Vec<BindingId> = syntax_params
                .iter()
                .filter(|&&(pid, _)| bound.insert(pid))
                .map(|&(pid, _)| pid)
                .collect();
            if bound.insert(env_param.0) {
                added.push(env_param.0);
            }
            collect_free_vars_with_types(body, bound, out);
            for id in added {
                bound.remove(&id);
            }
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                if !bound.contains(&b.lookup_id) {
                    out.push((b.lookup_id, b.name, b.ty.clone(), expr.span, expr.origin));
                }
            }
        }
        TypedExprKind::Lit(_) => {}
    }
}

fn verify_post_mono_expr(
    expr: &TypedExpr,
    defs: &[TypeDef],
    top_level_fns: &HashSet<BindingId>,
    syms: &SymbolInterner,
    diags: &mut DiagnosticBag,
) {
    use flisp_ir::Intrinsic::*;
    match &expr.kind {
        TypedExprKind::Intrinsic { op, args, .. } => {
            for a in args {
                verify_post_mono_expr(a, defs, top_level_fns, syms, diags);
            }
            match op {
                ChanSend => {
                    if let Some(val) = args.get(1) {
                        if !val.ty.is_sendable(defs) {
                            diags.push(
                                Diagnostic::error(format!(
                                    "type `{}` is not sendable across isolates (mutable cells, buffers, closures, and slices cannot be sent on channels)",
                                    val.ty.format(syms, defs)
                                ))
                                .with_code("E0240")
                                .with_span(val.span, "non-sendable value after specialization")
                                .with_origin(val.origin),
                            );
                        }
                    }
                }
                SpawnIsolate => {
                    if let Type::Task(ret_ty) = &expr.ty {
                        if !ret_ty.is_sendable(defs) {
                            diags.push(
                                Diagnostic::error(format!(
                                    "isolate return type `{}` is not sendable across isolate boundaries",
                                    ret_ty.format(syms, defs)
                                ))
                                .with_code("E0240")
                                .with_span(expr.span, "non-sendable isolate result after specialization")
                                .with_origin(expr.origin),
                            );
                        }
                    }
                    if let Some(thunk) = args.first() {
                        verify_post_mono_isolate_thunk(thunk, defs, top_level_fns, syms, diags);
                    }
                }
                SpawnTask | ScopeSpawn => {
                    let thunk_idx = if matches!(op, ScopeSpawn) { 1 } else { 0 };
                    if let Some(thunk) = args.get(thunk_idx) {
                        let mut bound = HashSet::new();
                        let mut free = Vec::new();
                        collect_free_vars_with_types(thunk, &mut bound, &mut free);
                        let mut seen = HashSet::new();
                        for (bid, name, ty, vspan, vorig) in free {
                            if !seen.insert(bid) {
                                continue;
                            }
                            if ty.contains_any_scratch_with_defs(defs) {
                                diags.push(
                                    Diagnostic::error(format!(
                                        "spawned task cannot capture scratch-tainted binding `{}` of type `{}` after specialization",
                                        syms.resolve(name),
                                        ty.format(syms, defs)
                                    ))
                                    .with_code("E0210")
                                    .with_span(vspan, "scratch slice escapes into spawned task after specialization")
                                    .with_origin(vorig),
                                );
                            }
                        }
                    }
                }
                EnvDefine => {
                    if let Some(val) = args.get(2) && val.ty.contains_any_scratch_with_defs(defs) {
                        diags.push(
                            Diagnostic::error("cannot store a `ScratchSlice` in a first-class environment")
                                .with_code("E0210")
                                .with_span(val.span, "scratch slice escapes into environment after specialization")
                                .with_origin(val.origin),
                        );
                    }
                }
                Box => {
                    if args.iter().any(|a| a.ty.contains_any_scratch_with_defs(defs)) {
                        diags.push(
                            Diagnostic::error("cannot box a `ScratchSlice` as `Any`")
                                .with_code("E0210")
                                .with_span(expr.span, "scratch slice cannot be boxed after specialization")
                                .with_origin(expr.origin),
                        );
                    }
                }
                BufNewZeroed => {
                    if let Type::Buffer(elem) = &expr.ty {
                        if elem.contains_any_scratch_with_defs(defs) {
                            let dup = diags.items().iter().any(|d| {
                                d.code == Some("E0210") && d.labels.iter().any(|l| l.span == expr.span)
                            });
                            if !dup {
                                diags.push(
                                    Diagnostic::error("cannot store a `ScratchSlice` inside a heap container")
                                        .with_code("E0210")
                                        .with_span(expr.span, "scratch slice escapes after specialization")
                                        .with_origin(expr.origin),
                                );
                            }
                        }
                    }
                }
                CellNew | CellSet | BufNew | BufSet | SliceSet | ScratchSet | SliceFill | MakeArray | ArraySet => {
                    let val_idx = match op {
                        CellNew | MakeArray => 0,
                        CellSet | BufNew | SliceFill => 1,
                        BufSet | SliceSet | ScratchSet | ArraySet => 2,
                        _ => unreachable!(),
                    };
                    if let Some(v) = args.get(val_idx) && v.ty.contains_any_scratch_with_defs(defs) {
                        diags.push(
                            Diagnostic::error("cannot store a `ScratchSlice` inside a heap container")
                                .with_code("E0210")
                                .with_span(v.span, "scratch slice escapes after specialization")
                                .with_origin(v.origin),
                        );
                    }
                }
                _ => {}
            }
        }
        TypedExprKind::FieldSet { target, value, .. } => {
            verify_post_mono_expr(target, defs, top_level_fns, syms, diags);
            verify_post_mono_expr(value, defs, top_level_fns, syms, diags);
            if value.ty.contains_any_scratch_with_defs(defs) {
                diags.push(
                    Diagnostic::error("cannot store a scratch slice inside a mutable record field")
                        .with_code("E0210")
                        .with_span(value.span, "scratch slice escapes after specialization")
                        .with_origin(value.origin),
                );
            }
        }
        TypedExprKind::Raise(v) => {
            verify_post_mono_expr(v, defs, top_level_fns, syms, diags);
            if v.ty.contains_any_scratch_with_defs(defs) {
                diags.push(
                    Diagnostic::error("cannot raise a `ScratchSlice` out of its scope")
                        .with_code("E0210")
                        .with_span(v.span, "")
                        .with_origin(v.origin),
                );
            }
        }
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => verify_post_mono_expr(body, defs, top_level_fns, syms, diags),
        TypedExprKind::App { callee, args } => {
            verify_post_mono_expr(callee, defs, top_level_fns, syms, diags);
            for a in args {
                verify_post_mono_expr(a, defs, top_level_fns, syms, diags);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            verify_post_mono_expr(cond, defs, top_level_fns, syms, diags);
            verify_post_mono_expr(then_branch, defs, top_level_fns, syms, diags);
            verify_post_mono_expr(else_branch, defs, top_level_fns, syms, diags);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            verify_post_mono_expr(init, defs, top_level_fns, syms, diags);
            verify_post_mono_expr(body, defs, top_level_fns, syms, diags);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, e) in bindings {
                verify_post_mono_expr(e, defs, top_level_fns, syms, diags);
            }
            verify_post_mono_expr(body, defs, top_level_fns, syms, diags);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                verify_post_mono_expr(e, defs, top_level_fns, syms, diags);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            verify_post_mono_expr(scrutinee, defs, top_level_fns, syms, diags);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    verify_post_mono_expr(g, defs, top_level_fns, syms, diags);
                }
                verify_post_mono_expr(&arm.body, defs, top_level_fns, syms, diags);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            verify_post_mono_expr(enter, defs, top_level_fns, syms, diags);
            verify_post_mono_expr(body, defs, top_level_fns, syms, diags);
            verify_post_mono_expr(exit, defs, top_level_fns, syms, diags);
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for b in bindings {
                if b.ty.has_generic_or_var() {
                    diags.push(
                        Diagnostic::error(format!(
                            "cannot capture unspecialized polymorphic binding `{}` in `capture-environment`",
                            syms.resolve(b.name)
                        ))
                        .with_code("E0233")
                        .with_span(expr.span, "unspecialized polymorphic binding captured in environment")
                        .with_origin(expr.origin),
                    );
                }
                if b.ty.contains_any_scratch_with_defs(defs) {
                    diags.push(
                        Diagnostic::error("cannot capture a `ScratchSlice` in a first-class environment after specialization")
                            .with_code("E0210")
                            .with_span(expr.span, "scratch slice escapes into environment")
                            .with_origin(expr.origin),
                    );
                }
            }
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } => {}
    }
}

fn verify_post_mono_soundness(
    module: &TypedModule,
    declarations: &[ImportDeclaration],
    syms: &SymbolInterner,
    diags: &mut DiagnosticBag,
) {
    if diags.has_errors() {
        return;
    }
    let mut top_level_fns: HashSet<BindingId> = module
        .defs
        .iter()
        .filter(|d| matches!(d.ty, Type::Fn { .. }) && matches!(d.init.kind, TypedExprKind::Fn { .. }))
        .map(|d| d.id)
        .collect();
    for decl in declarations {
        if decl.signature.entry.is_some() && decl.signature.isolate_safe {
            top_level_fns.insert(decl.id);
        }
    }
    // Remove any top-level `defn` that directly or transitively references a non-sendable global.
    let mut non_sendable_globals: HashSet<BindingId> = module
        .defs
        .iter()
        .filter(|d| !matches!(d.ty, Type::Fn { .. }) && !d.ty.is_sendable(&module.type_defs))
        .map(|d| d.id)
        .collect();
    for decl in declarations {
        if !decl.signature.isolate_safe {
            non_sendable_globals.insert(decl.id);
        }
    }
    for d in &module.defs {
        if matches!(d.ty, Type::Fn { .. }) && !matches!(d.init.kind, TypedExprKind::Fn { .. }) {
            non_sendable_globals.insert(d.id);
        }
    }
    loop {
        let mut changed = false;
        for d in &module.defs {
            if !top_level_fns.contains(&d.id) {
                continue;
            }
            let mut bound = HashSet::new();
            let mut free = Vec::new();
            collect_free_vars_with_types(&d.init, &mut bound, &mut free);
            if free.iter().any(|(bid, _, _, _, _)| non_sendable_globals.contains(bid)) {
                top_level_fns.remove(&d.id);
                non_sendable_globals.insert(d.id);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for def in &module.defs {
        verify_post_mono_expr(&def.init, &module.type_defs, &top_level_fns, syms, diags);
    }
}

fn expr_returns_alloc_fn(
    expr: &TypedExpr,
    direct_alloc_fns: &HashSet<BindingId>,
    local_alloc_fns: &HashSet<BindingId>,
) -> bool {
    match &expr.kind {
        TypedExprKind::Fn { body, .. } => expr_has_direct_alloc(body, direct_alloc_fns, local_alloc_fns),
        TypedExprKind::Var { id, .. } => direct_alloc_fns.contains(id) || local_alloc_fns.contains(id),
        TypedExprKind::Let { id, init, body, .. } => {
            let mut next_locals = local_alloc_fns.clone();
            if expr_returns_alloc_fn(init, direct_alloc_fns, local_alloc_fns) {
                next_locals.insert(*id);
            }
            expr_returns_alloc_fn(body, direct_alloc_fns, &next_locals)
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut next_locals = local_alloc_fns.clone();
            loop {
                let mut changed = false;
                for (bid, _, _, init) in bindings {
                    if !next_locals.contains(bid)
                        && expr_returns_alloc_fn(init, direct_alloc_fns, &next_locals)
                    {
                        next_locals.insert(*bid);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            expr_returns_alloc_fn(body, direct_alloc_fns, &next_locals)
        }
        TypedExprKind::Begin(es) => es
            .last()
            .is_some_and(|last| expr_returns_alloc_fn(last, direct_alloc_fns, local_alloc_fns)),
        TypedExprKind::If { then_branch, else_branch, .. } => {
            expr_returns_alloc_fn(then_branch, direct_alloc_fns, local_alloc_fns)
                || expr_returns_alloc_fn(else_branch, direct_alloc_fns, local_alloc_fns)
        }
        TypedExprKind::Match { arms, .. } => arms
            .iter()
            .any(|a| expr_returns_alloc_fn(&a.body, direct_alloc_fns, local_alloc_fns)),
        _ => false,
    }
}

fn expr_has_direct_alloc(
    expr: &TypedExpr,
    direct_alloc_fns: &HashSet<BindingId>,
    local_alloc_fns: &HashSet<BindingId>,
) -> bool {
    match &expr.kind {
        TypedExprKind::Intrinsic { args, .. } => {
            expr.effects.contains(flisp_common::Effect::Alloc)
                || args.iter().any(|a| expr_has_direct_alloc(a, direct_alloc_fns, local_alloc_fns))
        }
        TypedExprKind::MakeRecord { fields, .. } | TypedExprKind::MakeVariant { fields, .. } => {
            expr.effects.contains(flisp_common::Effect::Alloc)
                || fields.iter().any(|f| expr_has_direct_alloc(f, direct_alloc_fns, local_alloc_fns))
        }
        TypedExprKind::Fn { .. } | TypedExprKind::Vau { .. } | TypedExprKind::CaptureEnv { .. } => {
            expr.effects.contains(flisp_common::Effect::Alloc)
        }
        TypedExprKind::Lit(_) => expr.effects.contains(flisp_common::Effect::Alloc),
        TypedExprKind::App { callee, args } => {
            expr_returns_alloc_fn(callee, direct_alloc_fns, local_alloc_fns)
                || expr_has_direct_alloc(callee, direct_alloc_fns, local_alloc_fns)
                || args.iter().any(|a| expr_has_direct_alloc(a, direct_alloc_fns, local_alloc_fns))
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            expr_has_direct_alloc(cond, direct_alloc_fns, local_alloc_fns)
                || expr_has_direct_alloc(then_branch, direct_alloc_fns, local_alloc_fns)
                || expr_has_direct_alloc(else_branch, direct_alloc_fns, local_alloc_fns)
        }
        TypedExprKind::Let { id, init, body, .. } => {
            if expr_has_direct_alloc(init, direct_alloc_fns, local_alloc_fns) {
                return true;
            }
            let mut next_locals = local_alloc_fns.clone();
            if expr_returns_alloc_fn(init, direct_alloc_fns, local_alloc_fns) {
                next_locals.insert(*id);
            }
            expr_has_direct_alloc(body, direct_alloc_fns, &next_locals)
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut next_locals = local_alloc_fns.clone();
            loop {
                let mut changed = false;
                for (bid, _, _, init) in bindings {
                    if !next_locals.contains(bid)
                        && expr_returns_alloc_fn(init, direct_alloc_fns, &next_locals)
                    {
                        next_locals.insert(*bid);
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
            bindings.iter().any(|(_, _, _, init)| {
                !matches!(init.kind, TypedExprKind::Fn { .. })
                    && expr_has_direct_alloc(init, direct_alloc_fns, &next_locals)
            }) || expr_has_direct_alloc(body, direct_alloc_fns, &next_locals)
        }
        TypedExprKind::Begin(es) => es.iter().any(|e| expr_has_direct_alloc(e, direct_alloc_fns, local_alloc_fns)),
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::WithTaskScope { body: target, .. }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => {
            expr_has_direct_alloc(target, direct_alloc_fns, local_alloc_fns)
        }
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Try { body: target, handler: value, .. }
        | TypedExprKind::WithScratch { len: target, body: value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            expr_has_direct_alloc(target, direct_alloc_fns, local_alloc_fns)
                || expr_has_direct_alloc(value, direct_alloc_fns, local_alloc_fns)
        }
        TypedExprKind::Match { scrutinee, arms } => {
            expr_has_direct_alloc(scrutinee, direct_alloc_fns, local_alloc_fns)
                || arms.iter().any(|a| {
                    a.guard.as_ref().is_some_and(|g| expr_has_direct_alloc(g, direct_alloc_fns, local_alloc_fns))
                        || expr_has_direct_alloc(&a.body, direct_alloc_fns, local_alloc_fns)
                })
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            expr_has_direct_alloc(enter, direct_alloc_fns, local_alloc_fns)
                || expr_has_direct_alloc(body, direct_alloc_fns, local_alloc_fns)
                || expr_has_direct_alloc(exit, direct_alloc_fns, local_alloc_fns)
        }
        TypedExprKind::Var { .. } => false,
    }
}

fn verify_post_mono_isolate_thunk(
    thunk: &TypedExpr,
    defs: &[TypeDef],
    top_level_fns: &HashSet<BindingId>,
    syms: &SymbolInterner,
    diags: &mut DiagnosticBag,
) {
    match &thunk.kind {
        TypedExprKind::Fn { .. } => {
            let mut bound = HashSet::new();
            let mut free = Vec::new();
            collect_free_vars_with_types(thunk, &mut bound, &mut free);
            let mut seen = HashSet::new();
            for (bid, name, ty, vspan, vorig) in free {
                if !seen.insert(bid) || (top_level_fns.contains(&bid) && matches!(ty, Type::Fn { .. })) {
                    continue;
                }
                if !ty.is_sendable(defs) {
                    diags.push(
                        Diagnostic::error(format!(
                            "isolate thunk cannot capture non-sendable binding `{}` of type `{}` after specialization",
                            syms.resolve(name),
                            ty.format(syms, defs)
                        ))
                        .with_code("E0240")
                        .with_span(vspan, "non-sendable isolate capture after specialization")
                        .with_origin(vorig),
                    );
                }
            }
        }
        TypedExprKind::Var { id, name, .. } => {
            if !(top_level_fns.contains(id) && matches!(thunk.ty, Type::Fn { .. })) {
                diags.push(
                    Diagnostic::error(format!(
                        "isolate thunk `{}` is not a statically sendable function literal or closed top-level function",
                        syms.resolve(*name)
                    ))
                    .with_code("E0240")
                    .with_span(thunk.span, "non-sendable isolate thunk after specialization")
                    .with_origin(thunk.origin),
                );
            }
        }
        TypedExprKind::Let { body, .. } | TypedExprKind::LetRec { body, .. } => {
            verify_post_mono_isolate_thunk(body, defs, top_level_fns, syms, diags);
        }
        TypedExprKind::Begin(es) => {
            if let Some(last) = es.last() {
                verify_post_mono_isolate_thunk(last, defs, top_level_fns, syms, diags);
            }
        }
        TypedExprKind::If { then_branch, else_branch, .. } => {
            verify_post_mono_isolate_thunk(then_branch, defs, top_level_fns, syms, diags);
            verify_post_mono_isolate_thunk(else_branch, defs, top_level_fns, syms, diags);
        }
        TypedExprKind::Match { arms, .. } => {
            for arm in arms {
                verify_post_mono_isolate_thunk(&arm.body, defs, top_level_fns, syms, diags);
            }
        }
        _ => {
            diags.push(
                Diagnostic::error(
                    "isolate thunk must be a sendable function literal or closed top-level function",
                )
                .with_code("E0240")
                .with_span(thunk.span, "non-sendable isolate thunk after specialization")
                .with_origin(thunk.origin),
            );
        }
    }
}

fn ctrl_effect_of_row(row: &EffectRow, module_has_capture: bool, module_has_suspend: bool) -> EffectSet {
    if row.concrete == EffectSet::TOP {
        let mut ctrl = EffectSet::PURE;
        if module_has_capture {
            ctrl = ctrl.union(EffectSet::CAPTURE);
        }
        if module_has_suspend {
            ctrl = ctrl.union(EffectSet::SUSPEND);
        }
        ctrl
    } else {
        row.concrete.intersection(EffectSet::CAPTURE.union(EffectSet::SUSPEND))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EffectInstPass {
    SingleVar,
    MultiVarPure,
    MultiVarNonPure,
}

fn type_has_effect_vars(ty: &Type) -> bool {
    match ty {
        Type::Fn { params, rest, ret, effects, .. } => {
            !effects.vars.is_empty()
                || params.iter().any(type_has_effect_vars)
                || rest.as_deref().is_some_and(type_has_effect_vars)
                || type_has_effect_vars(ret)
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
        | Type::Task(t) => type_has_effect_vars(t),
        Type::Named { args, .. } => args.iter().any(type_has_effect_vars),
        _ => false,
    }
}

fn expr_is_pure_closure_builder(expr: &TypedExpr, type_defs: &[TypeDef]) -> bool {
    match &expr.kind {
        TypedExprKind::Fn { .. } | TypedExprKind::Var { .. } | TypedExprKind::Lit(_) => true,
        TypedExprKind::Let { init, body, .. } => {
            expr_is_pure_closure_builder(init, type_defs)
                && expr_is_pure_closure_builder(body, type_defs)
        }
        TypedExprKind::LetRec { bindings, body } => {
            bindings
                .iter()
                .all(|(_, _, _, init)| expr_is_pure_closure_builder(init, type_defs))
                && expr_is_pure_closure_builder(body, type_defs)
        }
        TypedExprKind::Begin(es) => es.iter().all(|e| expr_is_pure_closure_builder(e, type_defs)),
        TypedExprKind::If { cond, then_branch, else_branch } => {
            expr_is_pure_closure_builder(cond, type_defs)
                && expr_is_pure_closure_builder(then_branch, type_defs)
                && expr_is_pure_closure_builder(else_branch, type_defs)
        }
        TypedExprKind::MakeRecord { type_id, fields, .. } => {
            let has_mutable_field = type_defs
                .get(type_id.0 as usize)
                .is_some_and(|td| match td.kind.effective() {
                    TypeDefKind::Record(rec) => rec.fields.iter().any(|f| f.mutable),
                    _ => false,
                });
            !has_mutable_field && fields.iter().all(|f| expr_is_pure_closure_builder(f, type_defs))
        }
        TypedExprKind::MakeVariant { fields, .. } => {
            fields.iter().all(|f| expr_is_pure_closure_builder(f, type_defs))
        }
        TypedExprKind::FieldGet { target, .. } => {
            expr.effects.is_pure() && expr_is_pure_closure_builder(target, type_defs)
        }
        TypedExprKind::Intrinsic { op, args, .. } => {
            !matches!(
                op,
                Intrinsic::CellNew
                    | Intrinsic::BufNew
                    | Intrinsic::BufNewZeroed
                    | Intrinsic::MakeArray
                    | Intrinsic::MakeEnv
                    | Intrinsic::ChanNew
                    | Intrinsic::WasmChanNew
            ) && expr.effects.without(EffectSet::ALLOC).is_pure()
                && args.iter().all(|a| expr_is_pure_closure_builder(a, type_defs))
        }
        TypedExprKind::App { callee, args } => {
            // Only strictly pure calls can be safely duplicated across specializations:
            // any `Alloc` call may allocate mutable state (`Cell`/`Buffer`/mutable record),
            // and `Read`/`Write`/`Raise`/`Io`/`Capture`/`Suspend` have observable effects.
            expr.effects.is_pure()
                && expr_is_pure_closure_builder(callee, type_defs)
                && args.iter().all(|a| expr_is_pure_closure_builder(a, type_defs))
        }
        _ => false,
    }
}

fn def_can_effect_specialize(def: &TypedDef, type_defs: &[TypeDef]) -> bool {
    if matches!(def.init.kind, TypedExprKind::Fn { .. } | TypedExprKind::Var { .. }) {
        return true;
    }
    matches!(def.ty, Type::Fn { .. })
        && type_has_effect_vars(&def.ty)
        && expr_is_pure_closure_builder(&def.init, type_defs)
}

fn collect_control_effect_inst_pass(
    template: &Type,
    actual: &Type,
    pass: EffectInstPass,
    module_has_capture: bool,
    module_has_suspend: bool,
    spec_to_orig: &NominalSeed<'_>,
    out: &mut HashMap<EffectVarId, EffectSet>,
) {
    match (template, actual) {
        (
            Type::Fn { params: tp, rest: tr, ret: tret, effects: te, .. },
            Type::Fn { params: ap, rest: ar, ret: aret, effects: ae, .. },
        ) => {
            for (p1, p2) in tp.iter().zip(ap.iter()) {
                collect_control_effect_inst_pass(
                    p1,
                    p2,
                    pass,
                    module_has_capture,
                    module_has_suspend,
                    spec_to_orig,
                    out,
                );
            }
            if let (Some(r1), Some(r2)) = (tr.as_deref(), ar.as_deref()) {
                collect_control_effect_inst_pass(
                    r1,
                    r2,
                    pass,
                    module_has_capture,
                    module_has_suspend,
                    spec_to_orig,
                    out,
                );
            }
            collect_control_effect_inst_pass(
                tret,
                aret,
                pass,
                module_has_capture,
                module_has_suspend,
                spec_to_orig,
                out,
            );
            if !te.vars.is_empty() {
                let base_ctrl = ctrl_effect_of_row(te, module_has_capture, module_has_suspend);
                let actual_ctrl = ctrl_effect_of_row(ae, module_has_capture, module_has_suspend);
                let ctrl = actual_ctrl.without(base_ctrl);
                match pass {
                    EffectInstPass::SingleVar if te.vars.len() == 1 => {
                        let entry = out.entry(te.vars[0]).or_insert(EffectSet::PURE);
                        *entry = entry.union(ctrl);
                    }
                    EffectInstPass::MultiVarPure if te.vars.len() > 1 && ctrl.is_pure() => {
                        for &v in &te.vars {
                            out.entry(v).or_insert(EffectSet::PURE);
                        }
                    }
                    EffectInstPass::MultiVarNonPure if te.vars.len() > 1 && !ctrl.is_pure() => {
                        for &v in &te.vars {
                            out.entry(v).or_insert(ctrl);
                        }
                    }
                    _ => {}
                }
            }
        }
        (Type::Cell(a), Type::Cell(b))
        | (Type::Buffer(a), Type::Buffer(b))
        | (Type::Array { elem: a, .. }, Type::Array { elem: b, .. })
        | (Type::Slice(a), Type::Slice(b))
        | (Type::ReadSlice(a), Type::ReadSlice(b))
        | (Type::FrozenBuffer(a), Type::FrozenBuffer(b))
        | (Type::ScratchSlice { elem: a, .. }, Type::ScratchSlice { elem: b, .. })
        | (Type::Continuation(a), Type::Continuation(b))
        | (Type::Channel(a), Type::Channel(b))
        | (Type::Task(a), Type::Task(b)) => {
            collect_control_effect_inst_pass(
                a,
                b,
                pass,
                module_has_capture,
                module_has_suspend,
                spec_to_orig,
                out,
            );
        }
        (Type::Named { def: d1, args: a1 }, Type::Named { def: d2, args: a2 }) => {
            let (orig_d1, eff_a1): (TypeId, &[Type]) = if a1.is_empty() {
                if let Some((orig, args)) = spec_to_orig.get(d1) {
                    (*orig, args.as_slice())
                } else {
                    (*d1, a1.as_slice())
                }
            } else {
                (*d1, a1.as_slice())
            };
            let (orig_d2, eff_a2): (TypeId, &[Type]) = if a2.is_empty() {
                if let Some((orig, args)) = spec_to_orig.get(d2) {
                    (*orig, args.as_slice())
                } else {
                    (*d2, a2.as_slice())
                }
            } else {
                (*d2, a2.as_slice())
            };
            if orig_d1 == orig_d2 {
                for (x, y) in eff_a1.iter().zip(eff_a2.iter()) {
                    collect_control_effect_inst_pass(
                        x,
                        y,
                        pass,
                        module_has_capture,
                        module_has_suspend,
                        spec_to_orig,
                        out,
                    );
                }
            }
        }
        _ => {}
    }
}

fn extract_control_effect_inst(
    template: &Type,
    actual: &Type,
    module_has_capture: bool,
    module_has_suspend: bool,
    spec_to_orig: &NominalSeed<'_>,
) -> Vec<(EffectVarId, EffectSet)> {
    let mut map = HashMap::new();
    collect_control_effect_inst_pass(
        template,
        actual,
        EffectInstPass::SingleVar,
        module_has_capture,
        module_has_suspend,
        spec_to_orig,
        &mut map,
    );
    collect_control_effect_inst_pass(
        template,
        actual,
        EffectInstPass::MultiVarPure,
        module_has_capture,
        module_has_suspend,
        spec_to_orig,
        &mut map,
    );
    collect_control_effect_inst_pass(
        template,
        actual,
        EffectInstPass::MultiVarNonPure,
        module_has_capture,
        module_has_suspend,
        spec_to_orig,
        &mut map,
    );
    let mut out: Vec<(EffectVarId, EffectSet)> = map
        .into_iter()
        .filter(|&(_, eff)| !eff.is_pure())
        .collect();
    out.sort_unstable_by_key(|&(v, _)| v);
    out
}

fn scan_module_control_effects(
    defs: &[TypedDef],
    external_declarations: &[ImportDeclaration],
    is_object: bool,
) -> (bool, bool) {
    fn scan_ty(ty: &Type, top_is_cap: bool, cap: &mut bool, susp: &mut bool) {
        match ty {
            Type::Continuation(_) => *cap = true,
            Type::Task(_) | Type::TaskScope | Type::Channel(_) => *susp = true,
            Type::Fn { params, rest, ret, effects, .. } => {
                if effects.concrete == EffectSet::TOP {
                    if top_is_cap {
                        *cap = true;
                    }
                } else {
                    if effects.concrete.contains(Effect::Capture) {
                        *cap = true;
                    }
                    if effects.concrete.contains(Effect::Suspend) {
                        *susp = true;
                    }
                }
                for p in params {
                    scan_ty(p, top_is_cap, cap, susp);
                }
                if let Some(r) = rest {
                    scan_ty(r, top_is_cap, cap, susp);
                }
                scan_ty(ret, top_is_cap, cap, susp);
            }
            Type::Cell(t)
            | Type::Buffer(t)
            | Type::Array { elem: t, .. }
            | Type::Slice(t)
            | Type::ReadSlice(t)
            | Type::FrozenBuffer(t)
            | Type::ScratchSlice { elem: t, .. } => scan_ty(t, top_is_cap, cap, susp),
            Type::Named { args, .. } => {
                for a in args {
                    scan_ty(a, top_is_cap, cap, susp);
                }
            }
            _ => {}
        }
    }
    fn scan_expr(expr: &TypedExpr, cap: &mut bool, susp: &mut bool) {
        scan_ty(&expr.ty, false, cap, susp);
        match &expr.kind {
            TypedExprKind::WithDelimiter { body } | TypedExprKind::CallCC { func: body } => {
                *cap = true;
                scan_expr(body, cap, susp);
            }
            TypedExprKind::WithTaskScope { body, .. } => {
                *susp = true;
                scan_expr(body, cap, susp);
            }
            TypedExprKind::Intrinsic { op, args, .. } => {
                if matches!(
                    op,
                    Intrinsic::SpawnTask
                        | Intrinsic::SpawnIsolate
                        | Intrinsic::ScopeEnter
                        | Intrinsic::ScopeExitNormal
                        | Intrinsic::ScopeExitCancel
                        | Intrinsic::ScopeSpawn
                        | Intrinsic::TaskAwait
                        | Intrinsic::TaskCancel
                        | Intrinsic::TaskYield
                        | Intrinsic::ChanNew
                        | Intrinsic::ChanSend
                        | Intrinsic::ChanRecv
                        | Intrinsic::ChanTryRecv
                        | Intrinsic::ChanClose
                        | Intrinsic::ScopeCancel
                        | Intrinsic::ScopeCancelled
                        | Intrinsic::SleepMs
                ) {
                    *susp = true;
                }
                for a in args {
                    scan_expr(a, cap, susp);
                }
            }
            TypedExprKind::Fn { params, ret_ty, effect_row, body } => {
                if effect_row.concrete != EffectSet::TOP {
                    if effect_row.concrete.contains(Effect::Capture) {
                        *cap = true;
                    }
                    if effect_row.concrete.contains(Effect::Suspend) {
                        *susp = true;
                    }
                }
                for p in params {
                    scan_ty(&p.ty, false, cap, susp);
                }
                scan_ty(ret_ty, false, cap, susp);
                scan_expr(body, cap, susp);
            }
            TypedExprKind::App { callee, args } => {
                scan_expr(callee, cap, susp);
                for a in args {
                    scan_expr(a, cap, susp);
                }
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                scan_expr(cond, cap, susp);
                scan_expr(then_branch, cap, susp);
                scan_expr(else_branch, cap, susp);
            }
            TypedExprKind::Let { init, body, .. } => {
                scan_expr(init, cap, susp);
                scan_expr(body, cap, susp);
            }
            TypedExprKind::LetRec { bindings, body } => {
                for (_, _, ty, init) in bindings {
                    scan_ty(ty, false, cap, susp);
                    scan_expr(init, cap, susp);
                }
                scan_expr(body, cap, susp);
            }
            TypedExprKind::Begin(es) => {
                for e in es {
                    scan_expr(e, cap, susp);
                }
            }
            TypedExprKind::MakeRecord { fields, .. } | TypedExprKind::MakeVariant { fields, .. } => {
                for f in fields {
                    scan_expr(f, cap, susp);
                }
            }
            TypedExprKind::FieldGet { target, .. }
            | TypedExprKind::Raise(target)
            | TypedExprKind::TryCast { value: target, .. }
            | TypedExprKind::Expect { value: target, .. } => scan_expr(target, cap, susp),
            TypedExprKind::FieldSet { target, value, .. } => {
                scan_expr(target, cap, susp);
                scan_expr(value, cap, susp);
            }
            TypedExprKind::Match { scrutinee, arms } => {
                scan_expr(scrutinee, cap, susp);
                for arm in arms {
                    if let Some(g) = &arm.guard {
                        scan_expr(g, cap, susp);
                    }
                    scan_expr(&arm.body, cap, susp);
                }
            }
            TypedExprKind::Try { body, err_ty, handler, .. } => {
                scan_ty(err_ty, false, cap, susp);
                scan_expr(body, cap, susp);
                scan_expr(handler, cap, susp);
            }
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                scan_expr(enter, cap, susp);
                scan_expr(body, cap, susp);
                scan_expr(exit, cap, susp);
            }
            TypedExprKind::WithScratch { len, body, .. } => {
                scan_expr(len, cap, susp);
                scan_expr(body, cap, susp);
            }
            TypedExprKind::Vau { body, .. } => scan_expr(body, cap, susp),
            TypedExprKind::Operate { operative, env, .. } => {
                scan_expr(operative, cap, susp);
                scan_expr(env, cap, susp);
            }
            TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
        }
    }
    let mut cap = false;
    let mut susp = false;
    for decl in external_declarations {
        scan_ty(&decl.signature.ty, is_object, &mut cap, &mut susp);
    }
    for def in defs {
        scan_ty(&def.ty, is_object && def.exported, &mut cap, &mut susp);
        scan_expr(&def.init, &mut cap, &mut susp);
    }
    (cap, susp)
}

struct WorkItem {
    orig_bid: BindingId,
    conc_args: Vec<Type>,
    eff_inst: Vec<(EffectVarId, EffectSet)>,
    spec_bid: BindingId,
    spec_name: SymbolId,
    depth: usize,
}

struct LocalTemplate<'a> {
    params: Range<u32>,
    init: &'a TypedExpr,
    instances: Vec<(Vec<Type>, Vec<(EffectVarId, EffectSet)>, BindingId)>,
}

struct Monomorphizer<'module> {
    orig_defs: HashMap<BindingId, &'module TypedDef>,
    ext_decls: HashMap<BindingId, Type>,
    orig_type_defs: &'module [TypeDef],
    type_defs: Vec<TypeDef>,
    spec_to_orig: NominalSeed<'module>,
    /// `(orig_binding_id, concrete_type_args, control_effect_inst) -> specialized_binding_id`
    spec_funcs: HashMap<(BindingId, Vec<Type>, Vec<(EffectVarId, EffectSet)>), BindingId>,
    /// `protocol_method_binding_id -> (ProtocolId, method_name)`
    proto_methods: HashMap<BindingId, (ProtocolId, SymbolId)>,
    proto_defs: HashMap<ProtocolId, &'module TypedProtocolDef>,
    orig_protocol_impls: &'module [TypedProtocolImpl],
    proto_impls: ProtocolImplIndex<'module>,
    worklist: VecDeque<WorkItem>,
    local_subst: HashMap<u32, Type>,
    eff_subst: HashMap<EffectVarId, EffectSet>,
    module_has_capture: bool,
    module_has_suspend: bool,
    active_aliases: HashSet<(BindingId, Vec<Type>, Vec<(EffectVarId, EffectSet)>)>,
    depth: usize,
    invalid_type: Option<Type>,
    specialization_error: Option<&'static str>,
    next_bid: u32,
    report: MonomorphReport,
}

impl<'module> Monomorphizer<'module> {
    fn new(module: &'module TypedModule, layouts: Option<Vec<TypeDef>>) -> Self {
        let mut orig_defs = HashMap::with_capacity(module.defs.len());
        let mut max_bid = 0x5000_0000u32;
        for d in &module.defs {
            orig_defs.insert(d.id, d);
            if d.id.0 >= max_bid {
                max_bid = d.id.0 + 1;
            }
        }
        let mut proto_methods = HashMap::new();
        let mut proto_defs = HashMap::new();
        for pd in &module.protocol_defs {
            for &(mname, mbid, _) in &pd.methods {
                proto_methods.insert(mbid, (pd.id, mname));
                if mbid.0 >= max_bid {
                    max_bid = mbid.0 + 1;
                }
            }
            proto_defs.insert(pd.id, pd);
        }
        Self {
            orig_defs,
            ext_decls: HashMap::new(),
            orig_type_defs: &module.type_defs,
            type_defs: layouts.unwrap_or_else(|| module.type_defs.clone()),
            spec_to_orig: NominalSeed::empty(module.type_defs.len()),
            spec_funcs: HashMap::new(),
            proto_methods,
            proto_defs,
            orig_protocol_impls: &module.protocol_impls,
            proto_impls: ProtocolImplIndex::new(&module.protocol_impls),
            worklist: VecDeque::new(),
            local_subst: HashMap::new(),
            eff_subst: HashMap::new(),
            module_has_capture: false,
            module_has_suspend: false,
            active_aliases: HashSet::new(),
            depth: 0,
            invalid_type: None,
            specialization_error: None,
            next_bid: max_bid,
            report: MonomorphReport::default(),
        }
    }

    fn fresh_bid(&mut self) -> BindingId {
        let b = BindingId(self.next_bid);
        self.next_bid += 1;
        b
    }

    fn run(
        &mut self,
        defs: &[TypedDef],
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
        external_declarations: &[ImportDeclaration],
        imported: impl Fn(BindingId) -> bool,
        is_object: bool,
    ) -> (Vec<TypedDef>, Vec<ImportDeclaration>, HashMap<BindingId, BindingId>) {
        let (has_cap, has_susp) = scan_module_control_effects(defs, external_declarations, is_object);
        self.module_has_capture = has_cap;
        self.module_has_suspend = has_susp;
        self.ext_decls.clear();
        for decl in external_declarations {
            self.ext_decls.insert(decl.id, decl.signature.ty.clone());
        }

        // Imported concrete definitions are ABI declarations, not codegen
        // roots. Generic templates are instantiated on demand below.
        // https://rustc-dev-guide.rust-lang.org/backend/monomorph.html
        let mut out_defs = Vec::new();
        let mut declarations = Vec::with_capacity(external_declarations.len());
        let mut spec_origins = HashMap::new();
        for decl in external_declarations {
            let ty = self.specialize_type(&decl.signature.ty, &[], syms);
            let entry = decl.signature.entry.as_ref().map(|abi| ImportEntry {
                params: abi.params.iter().map(|p| self.specialize_type(p, &[], syms)).collect(),
                ret: self.specialize_type(&abi.ret, &[], syms),
                effects: abi.effects,
            });
            self.report_type_error(Span::DUMMY, syms, diags);
            declarations.push(ImportDeclaration {
                id: decl.id, name: decl.name,
                signature: InterfaceValue {
                    ty,
                    entry,
                    effects: decl.signature.effects,
                    isolate_safe: decl.signature.isolate_safe,
                },
            });
        }
        // Compute transitive non-sendability over all source defs (including generic helpers and
        // protocol impls) + external declarations BEFORE dropping imported bodies into ABI
        // `declarations`, so source-imported functions preserve accurate `isolate_safe` flags.
        let mut non_sendable_ids: HashSet<BindingId> = external_declarations
            .iter()
            .filter(|d| !d.signature.isolate_safe)
            .map(|d| d.id)
            .collect();
        for def in defs {
            if matches!(def.ty, Type::Fn { .. }) {
                if !matches!(def.init.kind, TypedExprKind::Fn { .. }) {
                    non_sendable_ids.insert(def.id);
                }
            } else if def.num_type_params == 0 && !def.ty.is_sendable(&self.type_defs) {
                non_sendable_ids.insert(def.id);
            }
        }
        loop {
            let mut changed = false;
            for def in defs {
                if non_sendable_ids.contains(&def.id) {
                    continue;
                }
                let mut bound = HashSet::new();
                if self.expr_references_non_sendable(&def.init, &non_sendable_ids, &mut bound) {
                    non_sendable_ids.insert(def.id);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        for def in defs {
            if def.num_type_params > 0 {
                if !imported(def.id) && syms.resolve(def.name) == "main" {
                    diags.error("entry function `main` must have a concrete type", def.span);
                }
                continue;
            }
            let new_ty = self.specialize_type(&def.ty, &[], syms);
            if imported(def.id) {
                let entry = match &def.init.kind {
                    TypedExprKind::Fn { params, ret_ty, effect_row, .. } => Some(ImportEntry {
                        params: params.iter().map(|p| self.specialize_type(&p.ty, &[], syms)).collect(),
                        ret: self.specialize_type(ret_ty, &[], syms),
                        effects: effect_row.upper_bound(),
                    }),
                    _ => None,
                };
                self.report_type_error(def.span, syms, diags);
                let isolate_safe = if matches!(new_ty, Type::Fn { .. }) {
                    entry.is_some() && !non_sendable_ids.contains(&def.id)
                } else {
                    new_ty.is_sendable(&self.type_defs)
                };
                declarations.push(ImportDeclaration {
                    id: def.id,
                    name: def.name,
                    signature: InterfaceValue { ty: new_ty, effects: def.init.effects, entry, isolate_safe },
                });
                continue;
            }
            let mut local_remap = HashMap::new();
            let mut poly_lets = HashMap::new();
            let new_init = self.rewrite_expr(
                &def.init,
                &[],
                &mut local_remap,
                &mut poly_lets,
                syms,
                diags,
            );
            self.report_type_error(def.span, syms, diags);
            out_defs.push(TypedDef {
                id: def.id,
                name: def.name,
                exported: def.exported,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: new_ty,
                effects: new_init.effects,
                init: new_init,
                span: def.span,
            });
        }

        // Drain demand for generic functions, effect-polymorphic specializations, and parameterized protocol implementations.
        while let Some(item) = self.worklist.pop_front() {
            let orig = self.orig_defs[&item.orig_bid];
            self.depth = item.depth;
            self.eff_subst = item.eff_inst.iter().copied().collect();
            let mut local_remap = HashMap::new();
            let mut poly_lets = HashMap::new();
            let new_init = self.rewrite_expr(
                &orig.init,
                &item.conc_args,
                &mut local_remap,
                &mut poly_lets,
                syms,
                diags,
            );
            let new_ty = if matches!(new_init.kind, TypedExprKind::Fn { .. }) || !item.eff_inst.is_empty() {
                new_init.ty.clone()
            } else {
                self.specialize_type(&orig.ty, &item.conc_args, syms)
            };
            self.eff_subst.clear();
            self.report_type_error(orig.span, syms, diags);
            spec_origins.insert(item.spec_bid, item.orig_bid);
            out_defs.push(TypedDef {
                id: item.spec_bid,
                name: item.spec_name,
                exported: false,
                type_params: Vec::new(),
                num_type_params: 0,
                ty: new_ty,
                effects: new_init.effects,
                init: new_init,
                span: orig.span,
            });
        }

        (out_defs, declarations, spec_origins)
    }

    fn expr_references_non_sendable(
        &self,
        expr: &TypedExpr,
        non_sendable_ids: &HashSet<BindingId>,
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
                if non_sendable_ids.contains(id) {
                    return true;
                }
                if let Some(&(proto_id, mname)) = self.proto_methods.get(id) {
                    if let Some(conc_ty) = type_args.first().filter(|t| !t.has_generic_or_var()) {
                        if let ProtocolSelection::Unique(imp, _) =
                            self.proto_impls.select(proto_id, conc_ty, &|tid| self.spec_to_orig.get(&tid))
                        {
                            if let Some(&(_, mbid)) =
                                imp.method_bindings.iter().find(|(n, _)| *n == mname)
                            {
                                return non_sendable_ids.contains(&mbid);
                            }
                        }
                    } else {
                        for imp in self.orig_protocol_impls {
                            if imp.proto_id == proto_id {
                                if let Some(&(_, mbid)) =
                                    imp.method_bindings.iter().find(|(n, _)| *n == mname)
                                {
                                    if non_sendable_ids.contains(&mbid) {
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
                bindings.iter().any(|b| !bound.contains(&b.lookup_id) && non_sendable_ids.contains(&b.lookup_id))
            }
            TypedExprKind::Lit(_) => false,
            TypedExprKind::Fn { params, body, .. } => {
                let mut added = Vec::new();
                for p in params {
                    if bound.insert(p.id) {
                        added.push(p.id);
                    }
                }
                let hit = self.expr_references_non_sendable(body, non_sendable_ids, bound);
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
                let hit = self.expr_references_non_sendable(body, non_sendable_ids, bound);
                for id in added {
                    bound.remove(&id);
                }
                hit
            }
            TypedExprKind::App { callee, args } => {
                self.expr_references_non_sendable(callee, non_sendable_ids, bound)
                    || args.iter().any(|a| self.expr_references_non_sendable(a, non_sendable_ids, bound))
            }
            TypedExprKind::If { cond, then_branch, else_branch } => {
                self.expr_references_non_sendable(cond, non_sendable_ids, bound)
                    || self.expr_references_non_sendable(then_branch, non_sendable_ids, bound)
                    || self.expr_references_non_sendable(else_branch, non_sendable_ids, bound)
            }
            TypedExprKind::Let { id, init, body, .. } => {
                if self.expr_references_non_sendable(init, non_sendable_ids, bound) {
                    return true;
                }
                let added = bound.insert(*id);
                let hit = self.expr_references_non_sendable(body, non_sendable_ids, bound);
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
                let hit = bindings
                    .iter()
                    .any(|(_, _, _, i)| self.expr_references_non_sendable(i, non_sendable_ids, bound))
                    || self.expr_references_non_sendable(body, non_sendable_ids, bound);
                for id in added {
                    bound.remove(&id);
                }
                hit
            }
            TypedExprKind::Begin(es) => {
                es.iter().any(|e| self.expr_references_non_sendable(e, non_sendable_ids, bound))
            }
            TypedExprKind::Intrinsic { args, .. }
            | TypedExprKind::MakeRecord { fields: args, .. }
            | TypedExprKind::MakeVariant { fields: args, .. } => {
                args.iter().any(|a| self.expr_references_non_sendable(a, non_sendable_ids, bound))
            }
            TypedExprKind::FieldGet { target, .. }
            | TypedExprKind::Raise(target)
            | TypedExprKind::WithDelimiter { body: target }
            | TypedExprKind::CallCC { func: target }
            | TypedExprKind::TryCast { value: target, .. }
            | TypedExprKind::Expect { value: target, .. } => {
                self.expr_references_non_sendable(target, non_sendable_ids, bound)
            }
            TypedExprKind::FieldSet { target, value, .. }
            | TypedExprKind::Operate { operative: target, env: value, .. } => {
                self.expr_references_non_sendable(target, non_sendable_ids, bound)
                    || self.expr_references_non_sendable(value, non_sendable_ids, bound)
            }
            TypedExprKind::Match { scrutinee, arms } => {
                if self.expr_references_non_sendable(scrutinee, non_sendable_ids, bound) {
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
                    let hit = arm
                        .guard
                        .as_ref()
                        .is_some_and(|g| self.expr_references_non_sendable(g, non_sendable_ids, bound))
                        || self.expr_references_non_sendable(&arm.body, non_sendable_ids, bound);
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
                if self.expr_references_non_sendable(body, non_sendable_ids, bound) {
                    return true;
                }
                let added = bound.insert(*err_id);
                let hit = self.expr_references_non_sendable(handler, non_sendable_ids, bound);
                if added {
                    bound.remove(err_id);
                }
                hit
            }
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                self.expr_references_non_sendable(enter, non_sendable_ids, bound)
                    || self.expr_references_non_sendable(body, non_sendable_ids, bound)
                    || self.expr_references_non_sendable(exit, non_sendable_ids, bound)
            }
            TypedExprKind::WithScratch { buf_id, len, body, .. } => {
                if self.expr_references_non_sendable(len, non_sendable_ids, bound) {
                    return true;
                }
                let added = bound.insert(*buf_id);
                let hit = self.expr_references_non_sendable(body, non_sendable_ids, bound);
                if added {
                    bound.remove(buf_id);
                }
                hit
            }
            TypedExprKind::WithTaskScope { scope_id, body, .. } => {
                let added = bound.insert(*scope_id);
                let hit = self.expr_references_non_sendable(body, non_sendable_ids, bound);
                if added {
                    bound.remove(scope_id);
                }
                hit
            }
        }
    }

    fn report_type_error(&mut self, span: Span, syms: &SymbolInterner, diags: &mut DiagnosticBag) {
        if let Some(ty) = self.invalid_type.take() {
            diags.push(Diagnostic::error(format!("cannot specialize unresolved type `{}`", ty.format(syms, &self.type_defs)))
                .with_code("E0233").with_span(span, "a concrete type is required here"));
        }
        if let Some(message) = self.specialization_error.take() {
            diags.push(Diagnostic::error(message)
                .with_code("E0234").with_span(span, "expanding specialization"));
        }
    }

    fn mangle_type_short(&self, ty: &Type, syms: &SymbolInterner) -> String {
        match ty {
            Type::Unit => "Unit".into(),
            Type::Bool => "Bool".into(),
            Type::Never => "Never".into(),
            Type::Char => "Char".into(),
            Type::Int(w) => w.name().into(),
            Type::Float(w) => w.name().into(),
            Type::BigInt => "BigInt".into(),
            Type::String => "String".into(),
            Type::Symbol => "Symbol".into(),
            Type::Datum => "Datum".into(),
            Type::Syntax => "Syntax".into(),
            Type::Any => "Any".into(),
            Type::Environment => "Env".into(),
            Type::Operative => "Op".into(),
            Type::TaskScope => "TaskScope".into(),
            Type::Handle(k) => format!("Handle{k:?}"),
            Type::Cell(a) => format!("Cell_{}", self.mangle_type_short(a, syms)),
            Type::Buffer(a) => format!("Buf_{}", self.mangle_type_short(a, syms)),
            Type::Array { elem, len } => format!("Arr{len}_{}", self.mangle_type_short(elem, syms)),
            Type::Slice(a) => format!("Slice_{}", self.mangle_type_short(a, syms)),
            Type::ReadSlice(a) => format!("RSlice_{}", self.mangle_type_short(a, syms)),
            Type::FrozenBuffer(a) => format!("FBuf_{}", self.mangle_type_short(a, syms)),
            Type::ScratchSlice { elem, .. } => format!("Scratch_{}", self.mangle_type_short(elem, syms)),
            Type::Continuation(a) => format!("Cont_{}", self.mangle_type_short(a, syms)),
            Type::Channel(a) => format!("Chan_{}", self.mangle_type_short(a, syms)),
            Type::Task(a) => format!("Task_{}", self.mangle_type_short(a, syms)),
            Type::Fn { params, arity, rest, ret, effects } => {
                use std::fmt::Write as _;
                let mut shape = format!("FnE{}Q{}", effects.concrete.0, arity.optional);
                for var in &effects.vars {
                    let _ = write!(shape, "V{}", var.0);
                }
                for key in &arity.keys {
                    let _ = write!(shape, "K{}", key.0);
                }
                if let Some(elem) = rest {
                    let _ = write!(shape, "R{}", self.mangle_type_short(elem, syms));
                }
                for param in params {
                    let _ = write!(shape, "_{}", self.mangle_type_short(param, syms));
                }
                format!("{shape}_to_{}", self.mangle_type_short(ret, syms))
            }
            Type::Named { def, args } => {
                let base = self
                    .type_defs
                    .get(def.0 as usize)
                    .map(|d| syms.resolve(d.name))
                    .unwrap_or("T");
                if args.is_empty() {
                    base.to_owned()
                } else {
                    let as_str: Vec<String> = args.iter().map(|a| self.mangle_type_short(a, syms)).collect();
                    format!("{base}${}", as_str.join("$"))
                }
            }
            Type::Var(_) | Type::GenericParam(_) => unreachable!("specialization key is concrete"),
        }
    }

    fn specialize_effect_row(&self, row: &EffectRow) -> EffectRow {
        if self.eff_subst.is_empty() || row.vars.is_empty() {
            return row.clone();
        }
        let mut concrete = row.concrete;
        for &v in &row.vars {
            if let Some(&ctrl) = self.eff_subst.get(&v) {
                concrete = concrete.union(ctrl);
            }
        }
        EffectRow { concrete, vars: row.vars.clone() }
    }

    fn specialize_type(&mut self, ty: &Type, subst: &[Type], syms: &mut SymbolInterner) -> Type {
        match ty {
            Type::GenericParam(i) => {
                if let Some(concrete) = subst.get(*i as usize).or_else(|| self.local_subst.get(i)) {
                    concrete.clone()
                } else {
                    self.invalid_type.get_or_insert_with(|| ty.clone());
                    ty.clone()
                }
            }
            Type::Var(_) => {
                self.invalid_type.get_or_insert_with(|| ty.clone());
                ty.clone()
            }
            Type::Cell(a) => Type::Cell(Box::new(self.specialize_type(a, subst, syms))),
            Type::Buffer(a) => Type::Buffer(Box::new(self.specialize_type(a, subst, syms))),
            Type::Array { elem, len } => Type::Array {
                elem: Box::new(self.specialize_type(elem, subst, syms)),
                len: *len,
            },
            Type::Slice(a) => Type::Slice(Box::new(self.specialize_type(a, subst, syms))),
            Type::ReadSlice(a) => Type::ReadSlice(Box::new(self.specialize_type(a, subst, syms))),
            Type::FrozenBuffer(a) => {
                Type::FrozenBuffer(Box::new(self.specialize_type(a, subst, syms)))
            }
            Type::ScratchSlice { region, elem } => Type::ScratchSlice {
                region: *region,
                elem: Box::new(self.specialize_type(elem, subst, syms)),
            },
            Type::Continuation(a) => {
                Type::Continuation(Box::new(self.specialize_type(a, subst, syms)))
            }
            Type::Channel(a) => Type::Channel(Box::new(self.specialize_type(a, subst, syms))),
            Type::Task(a) => Type::Task(Box::new(self.specialize_type(a, subst, syms))),
            Type::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
            } => Type::Fn {
                params: params
                    .iter()
                    .map(|p| self.specialize_type(p, subst, syms))
                    .collect(),
                arity: arity.clone(),
                rest: rest
                    .as_ref()
                    .map(|r| Box::new(self.specialize_type(r, subst, syms))),
                ret: Box::new(self.specialize_type(ret, subst, syms)),
                effects: self.specialize_effect_row(effects),
            },
            Type::Named { def, args } => {
                if args.is_empty() {
                    Type::Named {
                        def: *def,
                        args: Vec::new(),
                    }
                } else {
                    let conc_args: Vec<Type> = args
                        .iter()
                        .map(|a| self.specialize_type(a, subst, syms))
                        .collect();
                    if conc_args.iter().any(Type::has_generic_or_var) {
                        Type::Named { def: *def, args: conc_args }
                    } else {
                        let spec_tid = self.specialize_type_def(*def, conc_args, syms);
                        Type::Named { def: spec_tid, args: Vec::new() }
                    }
                }
            }
            other => other.clone(),
        }
    }

    fn specialize_typedef_kind(
        &mut self,
        kind: &TypeDefKind,
        conc_args: &[Type],
        syms: &mut SymbolInterner,
    ) -> TypeDefKind {
        match kind {
            TypeDefKind::Record(rec) => {
                let fields = rec
                    .fields
                    .iter()
                    .map(|f| FieldDef {
                        name: f.name,
                        ty: self.specialize_type(&f.ty, conc_args, syms),
                        mutable: f.mutable,
                    })
                    .collect();
                TypeDefKind::Record(RecordDef { fields })
            }
            TypeDefKind::Sum(sum) => {
                let variants = sum
                    .variants
                    .iter()
                    .map(|v| VariantDef {
                        name: v.name,
                        tag: v.tag,
                        fields: v
                            .fields
                            .iter()
                            .map(|ft| self.specialize_type(ft, conc_args, syms))
                            .collect(),
                    })
                    .collect();
                TypeDefKind::Sum(SumDef { variants })
            }
            TypeDefKind::Opaque { underlying } => TypeDefKind::Opaque {
                underlying: underlying
                    .as_ref()
                    .map(|u| Box::new(self.specialize_typedef_kind(u, conc_args, syms))),
            },
        }
    }

    fn specialize_type_def(
        &mut self,
        orig_tid: TypeId,
        conc_args: Vec<Type>,
        syms: &mut SymbolInterner,
    ) -> TypeId {
        if conc_args.is_empty() || conc_args.iter().any(Type::has_generic_or_var) {
            return orig_tid;
        }
        let key = (orig_tid, conc_args);
        if let Some(&existing) = self.spec_to_orig.index.get(&key) {
            return existing;
        }
        let conc_args = &key.1;
        if self.depth >= MAX_SPECIALIZATION_DEPTH {
            self.specialization_error.get_or_insert(DIVERGING_SPECIALIZATION);
            return orig_tid;
        }
        if let Err(message) = self.spec_to_orig.push_expansion(conc_args, &self.type_defs) {
            self.specialization_error.get_or_insert(message);
            return orig_tid;
        }
        let orig = &self.orig_type_defs[orig_tid.0 as usize];
        let new_tid = TypeId(self.type_defs.len() as u32);
        let identity = orig.specialized_identity(conc_args, &self.type_defs, syms);
        let abi_identity = orig.specialized_abi_identity(conc_args, &self.type_defs, syms);
        let base_name = syms.resolve(orig.name).to_owned();
        let arg_names: Vec<String> = conc_args
            .iter()
            .map(|a| self.mangle_type_short(a, syms))
            .collect();
        let spec_name = syms.intern(&format!("{base_name}${}", arg_names.join("$")));

        // Insert BEFORE recursing on fields so recursive generic ADTs like `(List T)` terminate!
        self.spec_to_orig.index.insert(std::borrow::Cow::Owned(key.clone()), new_tid);
        self.type_defs.push(TypeDef {
            id: new_tid,
            name: spec_name,
            identity,
            abi_identity,
            type_params: Vec::new(),
            kind: TypeDefKind::Opaque { underlying: None },
            derived_eq: orig.derived_eq,
            is_sendable: orig.is_sendable,
        });
        self.report.specialized_types += 1;

        self.depth += 1;
        let new_kind = self.specialize_typedef_kind(&orig.kind, conc_args, syms);
        self.spec_to_orig.added.insert(new_tid, key);
        self.depth -= 1;
        self.type_defs[new_tid.0 as usize].kind = new_kind;
        new_tid
    }

    fn request_func_spec(
        &mut self,
        orig_bid: BindingId,
        conc_args: Vec<Type>,
        eff_inst: Vec<(EffectVarId, EffectSet)>,
        syms: &mut SymbolInterner,
    ) -> BindingId {
        if conc_args.iter().any(Type::has_generic_or_var) {
            return orig_bid;
        }
        let key = (orig_bid, conc_args.clone(), eff_inst.clone());
        if let Some(&existing) = self.spec_funcs.get(&key) {
            return existing;
        }
        if self.depth >= MAX_SPECIALIZATION_DEPTH || self.specialization_error.is_some() {
            self.specialization_error.get_or_insert(DIVERGING_SPECIALIZATION);
            return orig_bid;
        }
        let spec_bid = self.fresh_bid();
        let base_name = self
            .orig_defs
            .get(&orig_bid)
            .map(|d| syms.resolve(d.name).to_owned())
            .unwrap_or_else(|| format!("fn_{}", orig_bid.0));
        let arg_names: Vec<String> = conc_args
            .iter()
            .map(|a| self.mangle_type_short(a, syms))
            .collect();
        let eff_suffix = if eff_inst.is_empty() {
            String::new()
        } else {
            let parts: Vec<String> = eff_inst
                .iter()
                .map(|(v, e)| format!("e{}_{}", v.0, e.bits()))
                .collect();
            format!("$eff_{}", parts.join("_"))
        };
        let spec_name = syms.intern(&format!("{base_name}${}{eff_suffix}${}", arg_names.join("$"), spec_bid.0));

        // Register BEFORE enqueuing so recursive generic/effect-polymorphic calls terminate!
        self.spec_funcs.insert(key, spec_bid);
        self.worklist.push_back(WorkItem {
            orig_bid,
            conc_args,
            eff_inst,
            spec_bid,
            spec_name,
            depth: self.depth + 1,
        });
        self.report.specialized_functions += 1;
        spec_bid
    }

    fn resolve_protocol_method(
        &mut self,
        proto_id: ProtocolId,
        method_name: SymbolId,
        conc_ty: &Type,
        use_ty: &Type,
        span: Span,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> BindingId {
        if conc_ty.has_generic_or_var() {
            return BindingId(0);
        }
        let message = match self.proto_impls.select(proto_id, conc_ty, &|id| self.spec_to_orig.get(&id)) {
            ProtocolSelection::Unique(implementation, args) => {
                let &(_, binding) = implementation.method_bindings.iter()
                    .find(|(name, _)| *name == method_name)
                    .expect("checked protocol implementation provides every method");
                self.report.resolved_protocol_calls += 1;
                if let Some(d) = self.orig_defs.get(&binding).copied() {
                    let eff_inst = if def_can_effect_specialize(d, &self.type_defs) {
                        extract_control_effect_inst(
                            &d.ty,
                            use_ty,
                            self.module_has_capture,
                            self.module_has_suspend,
                            &self.spec_to_orig,
                        )
                    } else {
                        Vec::new()
                    };
                    return if args.is_empty() && eff_inst.is_empty() {
                        binding
                    } else {
                        self.request_func_spec(
                            binding,
                            args.into_iter().cloned().collect(),
                            eff_inst,
                            syms,
                        )
                    };
                }
                if let Some(ext_ty) = self.ext_decls.get(&binding) {
                    let eff_inst = extract_control_effect_inst(
                        ext_ty,
                        use_ty,
                        self.module_has_capture,
                        self.module_has_suspend,
                        &self.spec_to_orig,
                    );
                    if !eff_inst.is_empty() {
                        diags.push(
                            Diagnostic::error(format!(
                                "cannot instantiate effect-polymorphic binary import `{}` with `Capture` or `Suspend` effects",
                                syms.resolve(method_name)
                            ))
                            .with_code("E0231")
                            .with_span(
                                span,
                                "separately compiled `.flpkg` effect-polymorphic imports use direct-style ABI; use an unannotated `(Fn ...)` or explicit `Capture`/`Suspend` signature, or import from source",
                            ),
                        );
                    }
                }
                return binding;
            }
            ProtocolSelection::Missing => "no implementation",
            ProtocolSelection::Ambiguous => "ambiguous implementations",
        };

        let proto_name = self
            .proto_defs
            .get(&proto_id)
            .map(|p| syms.resolve(p.name).to_owned())
            .unwrap_or_else(|| format!("{proto_id}"));
        let ty_str = conc_ty.format(syms, &self.type_defs);
        diags.push(
            Diagnostic::error(format!(
                "{message} of protocol `{proto_name}` for type `{ty_str}` (needed for `{}`)",
                syms.resolve(method_name)
            ))
            .with_code("E0230")
            .with_span(span, "cannot resolve protocol implementation"),
        );
        BindingId(0)
    }

    fn rewrite_pattern(
        &mut self,
        pat: &TypedPattern,
        local_remap: &mut HashMap<BindingId, BindingId>,
    ) -> TypedPattern {
        match pat {
            TypedPattern::Bind(id) => {
                let binding = self.fresh_bid();
                local_remap.insert(*id, binding);
                TypedPattern::Bind(binding)
            }
            TypedPattern::Variant { tag, fields } => TypedPattern::Variant {
                tag: *tag,
                fields: fields.iter().map(|sub| self.rewrite_pattern(sub, local_remap)).collect(),
            },
            TypedPattern::Record(fields) => TypedPattern::Record(
                fields.iter().map(|(index, sub)| (*index, self.rewrite_pattern(sub, local_remap))).collect(),
            ),
            TypedPattern::Wildcard | TypedPattern::Literal(_) => pat.clone(),
        }
    }

    fn rewrite_expr<'expr>(
        &mut self,
        expr: &'expr TypedExpr,
        subst: &[Type],
        local_remap: &mut HashMap<BindingId, BindingId>,
        poly_lets: &mut HashMap<BindingId, LocalTemplate<'expr>>,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> TypedExpr {
        let mut new_ty = self.specialize_type(&expr.ty, subst, syms);
        let span = expr.span;
        let origin = expr.origin;
        let is_tail = expr.is_tail;

        let mut new_effects = expr.effects;
        let new_kind = match &expr.kind {
            TypedExprKind::Lit(l) => TypedExprKind::Lit(l.clone()),
            TypedExprKind::Var {
                id,
                name,
                type_args,
            } => {
                let conc_args: Vec<Type> = type_args
                    .iter()
                    .map(|t| self.specialize_type(t, subst, syms))
                    .collect();

                let target = if let Some(local) = poly_lets.get_mut(id) {
                    let eff_inst = extract_control_effect_inst(
                        &local.init.ty,
                        &new_ty,
                        self.module_has_capture,
                        self.module_has_suspend,
                        &self.spec_to_orig,
                    );
                    if let Some((_, _, binding)) = local
                        .instances
                        .iter()
                        .find(|(args, effs, _)| *args == conc_args && *effs == eff_inst)
                    {
                        *binding
                    } else {
                        let binding = self.fresh_bid();
                        local.instances.push((conc_args, eff_inst, binding));
                        binding
                    }
                } else if let Some(&(proto_id, name)) = self.proto_methods.get(id) {
                    self.resolve_protocol_method(proto_id, name, &conc_args[0], &new_ty, span, syms, diags)
                } else if let Some(&mapped) = local_remap.get(id) {
                    mapped
                } else if let Some(orig) = self.orig_defs.get(id).copied().filter(|d| d.num_type_params > 0) {
                    let conc_args = if conc_args.is_empty() {
                        // Recursive references were checked against the component's monotype.
                        // Recover their substitutions from the finalized concrete use type.
                        let mut args = vec![None; orig.num_type_params];
                        let matched = match_recursive_type_arguments(
                            &orig.ty, &new_ty, &mut args, &|id| self.spec_to_orig.get(&id),
                        );
                        match args.into_iter().map(|ty| ty.cloned()).collect::<Option<Vec<_>>>() {
                            Some(args) if matched => args,
                            _ => {
                                self.invalid_type.get_or_insert_with(|| orig.ty.clone());
                                Vec::new()
                            }
                        }
                    } else {
                        conc_args
                    };
                    if conc_args.is_empty() || conc_args.iter().any(Type::has_generic_or_var) {
                        *id
                    } else if matches!(orig.init.kind, TypedExprKind::Var { .. }) {
                        // A generalized alias names a value; it is not a separately initialized global.
                        let eff_inst = extract_control_effect_inst(
                            &orig.ty,
                            &new_ty,
                            self.module_has_capture,
                            self.module_has_suspend,
                            &self.spec_to_orig,
                        );
                        let alias_key = (*id, conc_args.clone(), eff_inst.clone());
                        if !self.active_aliases.insert(alias_key.clone()) {
                            diags.push(
                                Diagnostic::error(format!(
                                    "cyclic generalized value alias `{}`",
                                    syms.resolve(*name)
                                ))
                                .with_code("E0235")
                                .with_span(span, "cyclic alias cannot be specialized")
                                .with_origin(origin),
                            );
                            return TypedExpr {
                                kind: TypedExprKind::Var { id: *id, name: *name, type_args: Vec::new() },
                                ty: new_ty,
                                effects: expr.effects,
                                is_tail,
                                span,
                                origin,
                            };
                        }
                        let prev_eff_subst: Vec<(EffectVarId, Option<EffectSet>)> = eff_inst
                            .iter()
                            .map(|&(v, eff)| (v, self.eff_subst.insert(v, eff)))
                            .collect();
                        let mut alias = self.rewrite_expr(&orig.init, &conc_args, &mut HashMap::new(), &mut HashMap::new(), syms, diags);
                        for (v, old) in prev_eff_subst.into_iter().rev() {
                            if let Some(old_eff) = old {
                                self.eff_subst.insert(v, old_eff);
                            } else {
                                self.eff_subst.remove(&v);
                            }
                        }
                        self.active_aliases.remove(&alias_key);
                        alias.is_tail = is_tail;
                        return alias;
                    } else {
                        let eff_inst = extract_control_effect_inst(
                            &orig.ty,
                            &new_ty,
                            self.module_has_capture,
                            self.module_has_suspend,
                            &self.spec_to_orig,
                        );
                        self.request_func_spec(*id, conc_args, eff_inst, syms)
                    }
                } else if let Some(orig) = self
                    .orig_defs
                    .get(id)
                    .copied()
                    .filter(|d| def_can_effect_specialize(d, &self.type_defs))
                {
                    let eff_inst = extract_control_effect_inst(
                        &orig.ty,
                        &new_ty,
                        self.module_has_capture,
                        self.module_has_suspend,
                        &self.spec_to_orig,
                    );
                    if eff_inst.is_empty() {
                        *id
                    } else if matches!(orig.init.kind, TypedExprKind::Var { .. }) {
                        let alias_key = (*id, Vec::new(), eff_inst.clone());
                        if !self.active_aliases.insert(alias_key.clone()) {
                            diags.push(
                                Diagnostic::error(format!(
                                    "cyclic generalized value alias `{}`",
                                    syms.resolve(*name)
                                ))
                                .with_code("E0235")
                                .with_span(span, "cyclic alias cannot be specialized")
                                .with_origin(origin),
                            );
                            return TypedExpr {
                                kind: TypedExprKind::Var { id: *id, name: *name, type_args: Vec::new() },
                                ty: new_ty,
                                effects: expr.effects,
                                is_tail,
                                span,
                                origin,
                            };
                        }
                        let prev_eff_subst: Vec<(EffectVarId, Option<EffectSet>)> = eff_inst
                            .iter()
                            .map(|&(v, eff)| (v, self.eff_subst.insert(v, eff)))
                            .collect();
                        let mut alias = self.rewrite_expr(&orig.init, &[], &mut HashMap::new(), &mut HashMap::new(), syms, diags);
                        for (v, old) in prev_eff_subst.into_iter().rev() {
                            if let Some(old_eff) = old {
                                self.eff_subst.insert(v, old_eff);
                            } else {
                                self.eff_subst.remove(&v);
                            }
                        }
                        self.active_aliases.remove(&alias_key);
                        alias.is_tail = is_tail;
                        return alias;
                    } else {
                        self.request_func_spec(*id, Vec::new(), eff_inst, syms)
                    }
                } else {
                    if let Some(ext_ty) = self.ext_decls.get(id) {
                        let eff_inst = extract_control_effect_inst(
                            ext_ty,
                            &new_ty,
                            self.module_has_capture,
                            self.module_has_suspend,
                            &self.spec_to_orig,
                        );
                        if !eff_inst.is_empty() {
                            diags.push(
                                Diagnostic::error(format!(
                                    "cannot instantiate effect-polymorphic binary import `{}` with `Capture` or `Suspend` effects",
                                    syms.resolve(*name)
                                ))
                                .with_code("E0231")
                                .with_span(
                                    span,
                                    "separately compiled `.flpkg` effect-polymorphic imports use direct-style ABI; use an unannotated `(Fn ...)` or explicit `Capture`/`Suspend` signature, or import from source",
                                )
                                .with_origin(origin),
                            );
                        }
                    }
                    *id
                };
                TypedExprKind::Var { id: target, name: *name, type_args: Vec::new() }
            }
            TypedExprKind::Fn {
                params,
                ret_ty,
                effect_row,
                body,
            } => {
                let mut inner_remap = local_remap.clone();
                let mut new_params = Vec::with_capacity(params.len());
                for p in params {
                    let nb = self.fresh_bid();
                    inner_remap.insert(p.id, nb);
                    new_params.push(TypedParam {
                        id: nb,
                        name: p.name,
                        ty: self.specialize_type(&p.ty, subst, syms),
                        span: p.span,
                    });
                }
                let new_ret = self.specialize_type(ret_ty, subst, syms);
                let new_body =
                    self.rewrite_expr(body, subst, &mut inner_remap, poly_lets, syms, diags);
                let mut new_effect_row = self.specialize_effect_row(effect_row);
                if new_body.effects.contains(flisp_common::Effect::Alloc) {
                    new_effect_row.concrete = new_effect_row.concrete.union(EffectSet::ALLOC);
                    if let Type::Fn { effects, .. } = &mut new_ty {
                        effects.concrete = effects.concrete.union(EffectSet::ALLOC);
                    }
                }
                if !self.eff_subst.is_empty() {
                    let body_ctrl = new_body
                        .effects
                        .intersection(EffectSet::CAPTURE.union(EffectSet::SUSPEND));
                    if !body_ctrl.is_pure() {
                        new_effect_row.concrete = new_effect_row.concrete.union(body_ctrl);
                        if let Type::Fn { effects, .. } = &mut new_ty {
                            effects.concrete = effects.concrete.union(body_ctrl);
                        }
                    }
                }
                TypedExprKind::Fn {
                    params: new_params,
                    ret_ty: new_ret,
                    effect_row: new_effect_row,
                    body: Box::new(new_body),
                }
            }
            TypedExprKind::App { callee, args } => {
                let nc = self.rewrite_expr(callee, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(nc.effects.intersection(EffectSet::ALLOC));
                if !self.eff_subst.is_empty() {
                    if let Type::Fn { effects, .. } = &nc.ty {
                        let ctrl = ctrl_effect_of_row(
                            effects,
                            self.module_has_capture,
                            self.module_has_suspend,
                        );
                        new_effects = new_effects.union(ctrl);
                    }
                }
                let na: Vec<_> = args
                    .iter()
                    .map(|a| self.rewrite_expr(a, subst, local_remap, poly_lets, syms, diags))
                    .collect();
                for a in &na {
                    new_effects = new_effects.union(a.effects.intersection(EffectSet::ALLOC));
                }
                TypedExprKind::App {
                    callee: Box::new(nc),
                    args: na,
                }
            }
            TypedExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let nc = self.rewrite_expr(cond, subst, local_remap, poly_lets, syms, diags);
                let nt = self.rewrite_expr(then_branch, subst, local_remap, poly_lets, syms, diags);
                let ne = self.rewrite_expr(else_branch, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects
                    .union(nc.effects.intersection(EffectSet::ALLOC))
                    .union(nt.effects.intersection(EffectSet::ALLOC))
                    .union(ne.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::If {
                    cond: Box::new(nc),
                    then_branch: Box::new(nt),
                    else_branch: Box::new(ne),
                }
            }
            TypedExprKind::Let {
                id,
                name,
                generic_params,
                init,
                body,
            } => {
                if !generic_params.is_empty()
                    || (type_has_effect_vars(&init.ty)
                        && expr_is_pure_closure_builder(init, &self.type_defs))
                {
                    poly_lets.insert(*id, LocalTemplate {
                        params: generic_params.clone(), init, instances: Vec::new(),
                    });
                    let mut body = self.rewrite_expr(body, subst, local_remap, poly_lets, syms, diags);
                    let template = poly_lets.remove(id).expect("registered local template");
                    for (args, eff_inst, binding) in template.instances.into_iter().rev() {
                        self.local_subst.extend(template.params.clone().zip(args));
                        let prev_eff_subst: Vec<(EffectVarId, Option<EffectSet>)> = eff_inst
                            .iter()
                            .map(|&(v, eff)| (v, self.eff_subst.insert(v, eff)))
                            .collect();
                        let init = self.rewrite_expr(template.init, subst, local_remap, poly_lets, syms, diags);
                        for (v, old) in prev_eff_subst.into_iter().rev() {
                            if let Some(old_eff) = old {
                                self.eff_subst.insert(v, old_eff);
                            } else {
                                self.eff_subst.remove(&v);
                            }
                        }
                        for param in template.params.clone() { self.local_subst.remove(&param); }
                        body = TypedExpr {
                            effects: init.effects.union(body.effects),
                            ty: body.ty.clone(),
                            kind: TypedExprKind::Let {
                                id: binding, name: *name, generic_params: 0..0,
                                init: Box::new(init), body: Box::new(body),
                            },
                            is_tail, span, origin,
                        };
                    }
                    return body;
                }
                let ni = self.rewrite_expr(init, subst, local_remap, poly_lets, syms, diags);
                let nb_id = self.fresh_bid();
                let prev = local_remap.insert(*id, nb_id);
                let nb = self.rewrite_expr(body, subst, local_remap, poly_lets, syms, diags);
                if let Some(p) = prev {
                    local_remap.insert(*id, p);
                } else {
                    local_remap.remove(id);
                }
                new_effects = new_effects
                    .union(ni.effects.intersection(EffectSet::ALLOC))
                    .union(nb.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::Let {
                    id: nb_id,
                    name: *name,
                    generic_params: 0..0,
                    init: Box::new(ni),
                    body: Box::new(nb),
                }
            }
            TypedExprKind::LetRec { bindings, body } => {
                let mut inner_remap = local_remap.clone();
                let mut new_ids = Vec::with_capacity(bindings.len());
                for (bid, _, _, _) in bindings {
                    let nb = self.fresh_bid();
                    inner_remap.insert(*bid, nb);
                    new_ids.push(nb);
                }
                let mut new_bindings = Vec::with_capacity(bindings.len());
                for (i, (_, bname, bty, binit)) in bindings.iter().enumerate() {
                    let ni =
                        self.rewrite_expr(binit, subst, &mut inner_remap, poly_lets, syms, diags);
                    let nty = if matches!(ni.kind, TypedExprKind::Fn { .. }) {
                        ni.ty.clone()
                    } else {
                        self.specialize_type(bty, subst, syms)
                    };
                    new_effects = new_effects.union(ni.effects.intersection(EffectSet::ALLOC));
                    new_bindings.push((new_ids[i], *bname, nty, ni));
                }
                let nb = self.rewrite_expr(body, subst, &mut inner_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(nb.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::LetRec {
                    bindings: new_bindings,
                    body: Box::new(nb),
                }
            }
            TypedExprKind::Begin(xs) => {
                let nxs: Vec<_> = xs
                    .iter()
                    .map(|x| self.rewrite_expr(x, subst, local_remap, poly_lets, syms, diags))
                    .collect();
                for x in &nxs {
                    new_effects = new_effects.union(x.effects.intersection(EffectSet::ALLOC));
                }
                TypedExprKind::Begin(nxs)
            }
            TypedExprKind::Intrinsic {
                op,
                type_args,
                args,
            } => {
                let ntargs = type_args
                    .iter()
                    .map(|t| self.specialize_type(t, subst, syms))
                    .collect();
                let nargs: Vec<_> = args
                    .iter()
                    .map(|a| self.rewrite_expr(a, subst, local_remap, poly_lets, syms, diags))
                    .collect();
                if let Some(index) = op.non_array_storage_arg() {
                    if let Some(arg) = nargs.get(index) {
                        if matches!(arg.ty, Type::Array { .. }) {
                            diags.push(
                                Diagnostic::error("an Array requires the array-specific access operations")
                                    .with_code("E0202")
                                    .with_span(arg.span, "")
                                    .with_origin(arg.origin),
                            );
                        }
                    }
                }
                let op = op.for_numeric_result(&new_ty).unwrap_or_else(|| {
                    diags.push(Diagnostic::error("operator is not defined for the specialized numeric type")
                        .with_span(expr.span, "").with_origin(expr.origin));
                    *op
                });
                let arg_tys: Vec<&Type> = nargs.iter().map(|a| &a.ty).collect();
                if let Some((code, msg)) = op.validate_concrete_types(&arg_tys, &new_ty, &self.type_defs, syms) {
                    diags.push(
                        Diagnostic::error(msg)
                            .with_code(code)
                            .with_span(expr.span, "")
                            .with_origin(expr.origin),
                    );
                }
                for a in &nargs {
                    new_effects = new_effects.union(a.effects.intersection(EffectSet::ALLOC));
                }
                new_effects = new_effects.union(op.effect());
                TypedExprKind::Intrinsic {
                    op,
                    type_args: ntargs,
                    args: nargs,
                }
            }
            TypedExprKind::MakeRecord {
                type_id,
                fields,
                ..
            } => {
                let spec_tid = match new_ty { Type::Named { def, .. } => def, _ => *type_id };
                let nfields = fields
                    .iter()
                    .map(|f| self.rewrite_expr(f, subst, local_remap, poly_lets, syms, diags))
                    .collect();
                TypedExprKind::MakeRecord {
                    type_id: spec_tid,
                    type_args: Vec::new(),
                    fields: nfields,
                }
            }
            TypedExprKind::FieldGet {
                target,
                type_id,
                field_idx,
            } => {
                let nt = self.rewrite_expr(target, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(nt.effects.intersection(EffectSet::ALLOC));
                let spec_tid = match nt.ty {
                    Type::Named { def, .. } => def,
                    _ => *type_id,
                };
                TypedExprKind::FieldGet {
                    target: Box::new(nt),
                    type_id: spec_tid,
                    field_idx: *field_idx,
                }
            }
            TypedExprKind::FieldSet {
                target,
                type_id,
                field_idx,
                value,
            } => {
                let nt = self.rewrite_expr(target, subst, local_remap, poly_lets, syms, diags);
                let nv = self.rewrite_expr(value, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects
                    .union(nt.effects.intersection(EffectSet::ALLOC))
                    .union(nv.effects.intersection(EffectSet::ALLOC));
                let spec_tid = match nt.ty {
                    Type::Named { def, .. } => def,
                    _ => *type_id,
                };
                TypedExprKind::FieldSet {
                    target: Box::new(nt),
                    type_id: spec_tid,
                    field_idx: *field_idx,
                    value: Box::new(nv),
                }
            }
            TypedExprKind::MakeVariant {
                type_id,
                tag,
                fields,
                ..
            } => {
                let spec_tid = match new_ty { Type::Named { def, .. } => def, _ => *type_id };
                let nfields = fields
                    .iter()
                    .map(|f| self.rewrite_expr(f, subst, local_remap, poly_lets, syms, diags))
                    .collect();
                TypedExprKind::MakeVariant {
                    type_id: spec_tid,
                    type_args: Vec::new(),
                    tag: *tag,
                    fields: nfields,
                }
            }
            TypedExprKind::Match { scrutinee, arms } => {
                let ns = self.rewrite_expr(scrutinee, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(ns.effects.intersection(EffectSet::ALLOC));
                let mut narms = Vec::with_capacity(arms.len());
                for arm in arms {
                    let mut arm_remap = local_remap.clone();
                    let npat = self.rewrite_pattern(&arm.pattern, &mut arm_remap);
                    let nguard = arm.guard.as_ref().map(|g| {
                        let ng = self.rewrite_expr(g, subst, &mut arm_remap, poly_lets, syms, diags);
                        new_effects = new_effects.union(ng.effects.intersection(EffectSet::ALLOC));
                        ng
                    });
                    let nbody =
                        self.rewrite_expr(&arm.body, subst, &mut arm_remap, poly_lets, syms, diags);
                    new_effects = new_effects.union(nbody.effects.intersection(EffectSet::ALLOC));
                    narms.push(TypedMatchArm {
                        pattern: npat,
                        guard: nguard,
                        body: nbody,
                    });
                }
                TypedExprKind::Match {
                    scrutinee: Box::new(ns),
                    arms: narms,
                }
            }
            TypedExprKind::Raise(v) => {
                let nv = self.rewrite_expr(v, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(nv.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::Raise(Box::new(nv))
            }
            TypedExprKind::Try {
                body,
                err_id,
                err_name,
                err_ty,
                handler,
            } => {
                let nb = self.rewrite_expr(body, subst, local_remap, poly_lets, syms, diags);
                let net = self.specialize_type(err_ty, subst, syms);
                let mut h_remap = local_remap.clone();
                let nerr_id = self.fresh_bid();
                h_remap.insert(*err_id, nerr_id);
                let nh = self.rewrite_expr(handler, subst, &mut h_remap, poly_lets, syms, diags);
                new_effects = new_effects
                    .union(nb.effects.intersection(EffectSet::ALLOC))
                    .union(nh.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::Try {
                    body: Box::new(nb),
                    err_id: nerr_id,
                    err_name: *err_name,
                    err_ty: net,
                    handler: Box::new(nh),
                }
            }
            TypedExprKind::WithDelimiter { body } => {
                let nb = self.rewrite_expr(body, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(nb.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::WithDelimiter { body: Box::new(nb) }
            }
            TypedExprKind::CallCC { func } => {
                let nf = self.rewrite_expr(func, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(nf.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::CallCC { func: Box::new(nf) }
            }
            TypedExprKind::WithExtent {
                enter,
                body,
                exit,
                protected,
            } => {
                let nen = self.rewrite_expr(enter, subst, local_remap, poly_lets, syms, diags);
                let nbo = self.rewrite_expr(body, subst, local_remap, poly_lets, syms, diags);
                let nex = self.rewrite_expr(exit, subst, local_remap, poly_lets, syms, diags);
                new_effects = new_effects
                    .union(nen.effects.intersection(EffectSet::ALLOC))
                    .union(nbo.effects.intersection(EffectSet::ALLOC))
                    .union(nex.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::WithExtent {
                    enter: Box::new(nen),
                    body: Box::new(nbo),
                    exit: Box::new(nex),
                    protected: *protected,
                }
            }
            TypedExprKind::WithScratch {
                region,
                buf_id,
                buf_name,
                elem_ty,
                len,
                body,
            } => {
                let nlen = self.rewrite_expr(len, subst, local_remap, poly_lets, syms, diags);
                let nelem = self.specialize_type(elem_ty, subst, syms);
                let mut b_remap = local_remap.clone();
                let nbuf_id = self.fresh_bid();
                b_remap.insert(*buf_id, nbuf_id);
                let nb = self.rewrite_expr(body, subst, &mut b_remap, poly_lets, syms, diags);
                new_effects = new_effects
                    .union(nlen.effects.intersection(EffectSet::ALLOC))
                    .union(nb.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::WithScratch {
                    region: *region,
                    buf_id: nbuf_id,
                    buf_name: *buf_name,
                    elem_ty: nelem,
                    len: Box::new(nlen),
                    body: Box::new(nb),
                }
            }
            TypedExprKind::WithTaskScope {
                scope_id,
                scope_name,
                body,
            } => {
                let mut b_remap = local_remap.clone();
                let nscope_id = self.fresh_bid();
                b_remap.insert(*scope_id, nscope_id);
                let nb = self.rewrite_expr(body, subst, &mut b_remap, poly_lets, syms, diags);
                new_effects = new_effects.union(nb.effects.intersection(EffectSet::ALLOC));
                TypedExprKind::WithTaskScope {
                    scope_id: nscope_id,
                    scope_name: *scope_name,
                    body: Box::new(nb),
                }
            }
            TypedExprKind::Vau {
                syntax_params,
                env_param,
                ret_ty,
                body,
            } => {
                let mut v_remap = local_remap.clone();
                let nsp: Vec<(BindingId, SymbolId)> = syntax_params
                    .iter()
                    .map(|(bid, sym)| {
                        let nb = self.fresh_bid();
                        v_remap.insert(*bid, nb);
                        (nb, *sym)
                    })
                    .collect();
                let nenv_bid = self.fresh_bid();
                v_remap.insert(env_param.0, nenv_bid);
                let nret = self.specialize_type(ret_ty, subst, syms);
                let nb = self.rewrite_expr(body, subst, &mut v_remap, poly_lets, syms, diags);
                TypedExprKind::Vau {
                    syntax_params: nsp,
                    env_param: (nenv_bid, env_param.1),
                    ret_ty: nret,
                    body: Box::new(nb),
                }
            }
            TypedExprKind::Operate {
                operative,
                env,
                operands,
            } => {
                let nop = self.rewrite_expr(operative, subst, local_remap, poly_lets, syms, diags);
                let nenv = self.rewrite_expr(env, subst, local_remap, poly_lets, syms, diags);
                TypedExprKind::Operate {
                    operative: Box::new(nop),
                    env: Box::new(nenv),
                    operands: operands.clone(),
                }
            }
            TypedExprKind::CaptureEnv { bindings } => {
                let mut nb = Vec::with_capacity(bindings.len());
                for binding in bindings {
                    let spec_ty = self.specialize_type(&binding.ty, subst, syms);
                    let lookup_id = if let Some(local) = poly_lets.get_mut(&binding.lookup_id) {
                        if local.params.is_empty() {
                            if let Some((_, _, existing)) = local
                                .instances
                                .iter()
                                .find(|(args, effs, _)| args.is_empty() && effs.is_empty())
                            {
                                *existing
                            } else {
                                let fresh = self.fresh_bid();
                                local.instances.push((Vec::new(), Vec::new(), fresh));
                                fresh
                            }
                        } else {
                            diags.push(
                                Diagnostic::error(format!(
                                    "cannot capture generic/polymorphic binding `{}` in `capture-environment`",
                                    syms.resolve(binding.name)
                                ))
                                .with_code("E0230")
                                .with_span(span, "polymorphic binding has no monomorphic runtime representation")
                                .with_origin(origin),
                            );
                            continue;
                        }
                    } else if self.proto_methods.contains_key(&binding.lookup_id)
                        || self
                            .orig_defs
                            .get(&binding.lookup_id)
                            .is_some_and(|d| d.num_type_params > 0)
                        || spec_ty.has_generic_or_var()
                    {
                        diags.push(
                            Diagnostic::error(format!(
                                "cannot capture generic/polymorphic binding `{}` in `capture-environment`",
                                syms.resolve(binding.name)
                            ))
                            .with_code("E0230")
                            .with_span(span, "polymorphic binding has no monomorphic runtime representation")
                            .with_origin(origin),
                        );
                        continue;
                    } else {
                        local_remap
                            .get(&binding.lookup_id)
                            .copied()
                            .unwrap_or(binding.lookup_id)
                    };
                    nb.push(TypedEnvBinding {
                        lookup_id,
                        source_id: binding.source_id,
                        name: binding.name,
                        ty: spec_ty,
                    });
                }
                TypedExprKind::CaptureEnv { bindings: nb }
            }
            TypedExprKind::TryCast { target_ty, value } => {
                let nt = self.specialize_type(target_ty, subst, syms);
                let nv = self.rewrite_expr(value, subst, local_remap, poly_lets, syms, diags);
                TypedExprKind::TryCast {
                    target_ty: nt,
                    value: Box::new(nv),
                }
            }
            TypedExprKind::Expect { target_ty, value } => {
                let nt = self.specialize_type(target_ty, subst, syms);
                let nv = self.rewrite_expr(value, subst, local_remap, poly_lets, syms, diags);
                TypedExprKind::Expect {
                    target_ty: nt,
                    value: Box::new(nv),
                }
            }
        };

        TypedExpr {
            kind: new_kind,
            ty: new_ty,
            effects: new_effects,
            is_tail,
            span,
            origin,
        }
    }
}
