use flisp_codegen::{
    Aarch64Codegen, CallingConv, LinkConfig, LinkedImage, PrivateLinker, StandaloneElfOutput,
    X86_64Codegen, build_standalone_linux_elf,
    DebugSources, emit_wasm_object,
};
use flisp_codegen::linux_rt::{compile_aarch64_object, compile_x86_64_object, validate_object_function, x86_object_value_type};
use flisp_common::{
    DiagnosticBag, Effect, EffectRow, EffectSet, Fingerprint, OriginTable, SourceMap, SymbolId, SymbolInterner,
    TargetTriple,
};
use flisp_expand::{BindingEntry, ExpandConfig, ExpandOutput, load_and_expand_graph};
use flisp_ir::{
    BindingId, CompilationInterface, DataReference, DataRelocation, ExportedSymbol, FuncId, GlobalSymbol,
    ImportDeclaration, ImportEntry, ImportedSymbol, IntWidth, InterfaceBinding, InterfaceProtocolDef,
    InterfaceProtocolImpl, InterfaceProtocolMethodImpl, InterfaceValue, Intrinsic, Package, PackageData,
    ProtocolId, RelocKind, Relocation, RuntimeDependency, SsaFunction, SsaModule, Type, TypeId,
    TypedDef, TypedExpr, TypedExprKind, TypedLiteral, TypedModule,
};
use flisp_opt::{OptConfig, OptReport, Optimization, PevalReport, monomorphize_module};
use flisp_opt::passes::optimize_ssa_with_origins;
use flisp_opt::monomorph::specialize_object;
use flisp_types::TypeChecker;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

pub struct CompileArtifacts {
    pub sources: SourceMap,
    pub syms: SymbolInterner,
    pub origins: OriginTable,
    pub typed: TypedModule,
    pub eval_instances: flisp_opt::monomorph::NominalInstances,
    pub eval_type_functions: Vec<flisp_ir::TypeFunctionDef>,
    pub eval_protocol_defs: Vec<flisp_ir::ProtocolDef>,
    pub eval_protocol_impls: Vec<flisp_ir::ProtocolImpl>,
    pub ssa: SsaModule,
    pub peval_report: PevalReport,
    pub opt_report: OptReport,
    pub cache_fingerprint: Fingerprint,
    public_definitions: HashSet<BindingId>,
    imported_definitions: HashMap<BindingId, SymbolId>,
    declarations: Vec<ImportDeclaration>,
    runtime_dependencies: Vec<RuntimeDependency>,
}

#[derive(Clone, Copy)]
pub struct CompileOptions<'a> {
    pub target: TargetTriple,
    pub search_paths: &'a [PathBuf],
    pub optimization: Optimization,
}

impl CompileOptions<'_> {
    pub fn for_target(target: TargetTriple) -> Self {
        Self { target, search_paths: &[], optimization: Optimization::Full }
    }
}

pub fn compile_source(
    module_name: &str,
    file_name: &str,
    src: &str,
    options: CompileOptions<'_>,
) -> Result<CompileArtifacts, String> {
    compile_source_inner(module_name, file_name, src, options, Lowering::Program { debug: false, cps: false })
}

enum Lowering<'a> {
    Program { debug: bool, cps: bool },
    Object { interface: Option<&'a mut Vec<u8>>, debug: bool },
}

fn compile_source_inner(
    module_name: &str, file_name: &str, src: &str, options: CompileOptions<'_>, mut lowering: Lowering<'_>,
) -> Result<CompileArtifacts, String> {
    let mut sources = SourceMap::new();
    let mut syms = SymbolInterner::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();

    let mut expanded = load_and_expand_graph(
        module_name,
        Some(Path::new(file_name)),
        src,
        options.search_paths,
        ExpandConfig {
            target: options.target,
            compiler_interfaces: matches!(lowering, Lowering::Object { .. }),
            ..ExpandConfig::default()
        },
        &mut sources,
        &mut syms,
        &mut origins,
        &mut diags,
    );
    if diags.has_errors() {
        return Err(diags.render_all(&sources, Some(&origins), Some(&syms)));
    }
    let mut typed = {
        let mut checker = TypeChecker::new();
        for decl in &expanded.external_declarations {
            checker.seed_external_binding(
                decl.id,
                decl.signature.ty.clone(),
                decl.signature.entry.is_some(),
                decl.signature.isolate_safe,
            );
        }
        checker.check_module(&expanded.module, &syms, &mut diags).module
    };
    if diags.has_errors() {
        return Err(diags.render_all(&sources, Some(&origins), Some(&syms)));
    }
    let (runtime_dependencies, mut interface) = if let Lowering::Object { interface, .. } = &mut lowering {
        let dependencies = object_runtime_dependencies(&typed, &expanded, &syms);
        // Preserve source-level types before specialization replaces nominal applications with layout IDs.
        let interface = interface.take().map(|output| {
            let needs_dependency = dependencies.iter().any(|d| d.initialization_required);
            (output, object_interface(&typed, &expanded, &syms, options.target, needs_dependency))
        });
        (dependencies, interface)
    } else {
        (Vec::new(), None)
    };
    let eval_type_functions = expanded.module.type_functions.clone();
    let eval_protocol_defs = expanded.module.protocol_defs.clone();
    let eval_protocol_impls = expanded.module.protocol_impls.clone();
    let mut public_definitions = expanded.public_definitions;
    if matches!(lowering, Lowering::Object { .. }) {
        for imp in &typed.protocol_impls {
            if imp.num_type_params == 0 {
                for &(_, bid) in &imp.method_bindings {
                    if !expanded.imported_definitions.contains_key(&bid) {
                        public_definitions.insert(bid);
                    }
                }
            }
        }
        for def in &mut typed.defs {
            def.exported |= public_definitions.contains(&def.id);
        }
    }
    let eval_instances;
    let mut declarations = if matches!(lowering, Lowering::Object { .. }) {
        eval_instances = HashMap::new();
        let decls = specialize_object(&mut typed, &mut syms, &mut diags, &expanded.external_declarations, |id| {
            expanded.imported_definitions.contains_key(&id)
        });
        // Prune dropped generic/unused BindingIds from object-level ownership maps so
        // subsequent standalone runtime passes (`reflect_rt`, `concurrency_rt`, `cps`)
        // that allocate compact BindingIds cannot collide with stale pre-specialization IDs.
        let live_imported: HashSet<BindingId> = decls.iter().map(|d| d.id).collect();
        expanded.imported_definitions.retain(|id, _| live_imported.contains(id));
        let live_local: HashSet<BindingId> = typed.defs.iter().map(|d| d.id).collect();
        public_definitions.retain(|id| live_local.contains(id));
        decls
    } else {
        eval_instances = monomorphize_module(&mut typed, &mut syms, &mut diags).instances;
        Vec::new()
    };
    if diags.has_errors() {
        return Err(diags.render_all(&sources, Some(&origins), Some(&syms)));
    }
    if !diags.items().is_empty() {
        eprint!("{}", diags.render_all(&sources, Some(&origins), Some(&syms)));
    }
    let is_standalone_or_object = matches!(
        lowering,
        Lowering::Program { cps: true, .. } | Lowering::Object { .. }
    );
    // Run Kraken partial evaluation BEFORE standalone reflection lowering so known
    // operatives (`vau`/`operate`/`eval`) and `expect` casts are statically eliminated
    // on standalone and object builds too (eliminating reflection overhead completely
    // when all reflection is statically resolved).
    let pre_peval = if is_standalone_or_object && options.optimization == Optimization::Full {
        flisp_opt::partial_eval_module(&mut typed, &mut syms, 128)
    } else {
        PevalReport::default()
    };
    if is_standalone_or_object {
        let refl_lowered = crate::reflect_rt::lower_standalone_reflection(
            &mut typed,
            &mut syms,
            options.target,
            options.optimization,
            options.search_paths,
            &declarations,
        )?;
        if refl_lowered {
            rewrite_reflection_declarations(&mut declarations, &typed.type_defs, &syms);
        }
        crate::standalone_rt::lower_standalone_native_intrinsics(
            &mut typed,
            &mut syms,
            options.target,
            &declarations,
        )?;
        let conc_lowered = crate::concurrency_rt::lower_standalone_concurrency(
            &mut typed,
            &mut syms,
            options.target,
            &declarations,
            expanded.concurrency_required,
        )?;
        if conc_lowered {
            promote_suspend_in_declarations(&mut declarations, &typed.type_defs, &syms);
            if let Some((_, ref mut iface)) = interface {
                iface.concurrency_required = true;
            }
        }
        // On Wasm32, each spawned isolate worker instantiates the module fresh; guard
        // top-level IO-effectful Unit initializers so they only run on the main thread,
        // while keeping pure/runtime globals initialized in every worker instance.
        if options.target == TargetTriple::Wasm32 {
            guard_wasm_io_initializers(&mut typed);
        }
        let is_object = matches!(lowering, Lowering::Object { .. });
        let _cps_lowered =
            flisp_opt::lower_continuations(&mut typed, &mut syms, &mut declarations, is_object);
    }
    let (ssa, mut peval_report, opt_report) = match lowering {
        Lowering::Program { debug: true, .. } => options.optimization.lower_debug(&mut typed, &mut syms, &mut origins),
        Lowering::Program { debug: false, .. } => options.optimization.lower(&mut typed, &mut syms),
        Lowering::Object { debug, .. } => {
            let mut ssa = flisp_opt::lower::lower_to_ssa_with_imports(&typed, &syms, &declarations);
            let opt = if options.optimization == Optimization::Full {
                optimize_ssa_with_origins(
                    &mut ssa,
                    &OptConfig::default(),
                    debug.then_some(&mut origins),
                )
            } else {
                OptReport::default()
            };
            (ssa, PevalReport::default(), opt)
        }
    };
    peval_report.merge(&pre_peval);
    if let Some((output, mut interface)) = interface {
        interface.initialization_required |= ssa.init_func.is_some();
        *output = interface.encode(&syms)
            .map_err(|e| format!("cannot encode interface `{}`: {e}", syms.resolve(interface.module)))?;
    }

    Ok(CompileArtifacts {
        sources,
        syms,
        origins,
        typed,
        eval_instances,
        eval_type_functions,
        eval_protocol_defs,
        eval_protocol_impls,
        ssa,
        peval_report,
        opt_report,
        cache_fingerprint: expanded.cache_fingerprint,
        public_definitions,
        imported_definitions: expanded.imported_definitions,
        declarations,
        runtime_dependencies,
    })
}

fn rewrite_reflection_declarations(
    declarations: &mut [ImportDeclaration],
    type_defs: &[flisp_ir::TypeDef],
    syms: &SymbolInterner,
) {
    let find_tid = |name: &str| {
        type_defs
            .iter()
            .find(|td| syms.resolve(td.name) == name)
            .map(|td| td.id)
    };
    let sym_tid = find_tid("__ReflSym");
    let datum_tid = find_tid("__ReflDatum");
    let syntax_tid = find_tid("__ReflSyntax");
    let env_tid = find_tid("__ReflEnv");
    let vau_tid = find_tid("__ReflVau");
    if sym_tid.is_none()
        && datum_tid.is_none()
        && syntax_tid.is_none()
        && env_tid.is_none()
        && vau_tid.is_none()
    {
        return;
    }
    fn rewrite_ty(
        ty: &Type,
        sym_tid: Option<TypeId>,
        datum_tid: Option<TypeId>,
        syntax_tid: Option<TypeId>,
        env_tid: Option<TypeId>,
        vau_tid: Option<TypeId>,
    ) -> Type {
        let rec = |t: &Type| rewrite_ty(t, sym_tid, datum_tid, syntax_tid, env_tid, vau_tid);
        match ty {
            Type::Symbol => sym_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or(Type::Symbol),
            Type::Datum => datum_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or(Type::Datum),
            Type::Syntax => syntax_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or(Type::Syntax),
            Type::Environment => env_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or(Type::Environment),
            Type::Operative => vau_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or(Type::Operative),
            Type::Fn { params, arity, rest, ret, effects } => Type::Fn {
                params: params.iter().map(rec).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(rec(r))),
                ret: Box::new(rec(ret)),
                effects: effects.clone(),
            },
            Type::Buffer(e) => Type::Buffer(Box::new(rec(e))),
            Type::FrozenBuffer(e) => Type::FrozenBuffer(Box::new(rec(e))),
            Type::Slice(e) => Type::Slice(Box::new(rec(e))),
            Type::ReadSlice(e) => Type::ReadSlice(Box::new(rec(e))),
            Type::ScratchSlice { elem, region } => Type::ScratchSlice { elem: Box::new(rec(elem)), region: *region },
            Type::Cell(e) => Type::Cell(Box::new(rec(e))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(rec(elem)), len: *len },
            Type::Channel(e) => Type::Channel(Box::new(rec(e))),
            Type::Task(e) => Type::Task(Box::new(rec(e))),
            Type::Continuation(e) => Type::Continuation(Box::new(rec(e))),
            Type::Named { def, args } => Type::Named { def: *def, args: args.iter().map(rec).collect() },
            _ => ty.clone(),
        }
    }
    for decl in declarations {
        decl.signature.ty = rewrite_ty(&decl.signature.ty, sym_tid, datum_tid, syntax_tid, env_tid, vau_tid);
        if let Some(entry) = &mut decl.signature.entry {
            entry.params = entry.params.iter().map(|t| rewrite_ty(t, sym_tid, datum_tid, syntax_tid, env_tid, vau_tid)).collect();
            entry.ret = rewrite_ty(&entry.ret, sym_tid, datum_tid, syntax_tid, env_tid, vau_tid);
        }
    }
}

fn promote_suspend_in_declarations(
    declarations: &mut [ImportDeclaration],
    type_defs: &[flisp_ir::TypeDef],
    syms: &SymbolInterner,
) {
    let find_tid = |name: &str| {
        type_defs
            .iter()
            .find(|td| syms.resolve(td.name) == name)
            .map(|td| td.id)
    };
    let chan_tid = find_tid("__ConcChan");
    let fiber_tid = find_tid("__ConcFiber");
    let scope_tid = find_tid("__ConcScope");
    fn promote_eff(eff: EffectSet) -> EffectSet {
        if eff.contains(Effect::Suspend) {
            eff.without(EffectSet::SUSPEND).union(EffectSet::CAPTURE)
        } else {
            eff
        }
    }
    fn promote_ty(
        ty: &Type,
        chan_tid: Option<TypeId>,
        fiber_tid: Option<TypeId>,
        scope_tid: Option<TypeId>,
    ) -> Type {
        let rec = |t: &Type| promote_ty(t, chan_tid, fiber_tid, scope_tid);
        match ty {
            Type::Fn { params, arity, rest, ret, effects } => Type::Fn {
                params: params.iter().map(rec).collect(),
                arity: arity.clone(),
                rest: rest.as_ref().map(|r| Box::new(rec(r))),
                ret: Box::new(rec(ret)),
                effects: if effects.concrete.contains(Effect::Suspend) {
                    EffectRow {
                        concrete: promote_eff(effects.concrete),
                        vars: effects.vars.clone(),
                    }
                } else {
                    effects.clone()
                },
            },
            Type::Buffer(e) => Type::Buffer(Box::new(rec(e))),
            Type::FrozenBuffer(e) => Type::FrozenBuffer(Box::new(rec(e))),
            Type::Slice(e) => Type::Slice(Box::new(rec(e))),
            Type::ReadSlice(e) => Type::ReadSlice(Box::new(rec(e))),
            Type::ScratchSlice { elem, region } => {
                Type::ScratchSlice { elem: Box::new(rec(elem)), region: *region }
            }
            Type::Cell(e) => Type::Cell(Box::new(rec(e))),
            Type::Array { elem, len } => Type::Array { elem: Box::new(rec(elem)), len: *len },
            Type::Channel(e) => chan_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or_else(|| Type::Channel(Box::new(rec(e)))),
            Type::Task(e) => fiber_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or_else(|| Type::Task(Box::new(rec(e)))),
            Type::TaskScope => scope_tid
                .map(|def| Type::Named { def, args: Vec::new() })
                .unwrap_or(Type::TaskScope),
            Type::Continuation(e) => Type::Continuation(Box::new(rec(e))),
            Type::Named { def, args } => {
                Type::Named { def: *def, args: args.iter().map(rec).collect() }
            }
            _ => ty.clone(),
        }
    }
    for decl in declarations {
        let had_concrete_suspend = matches!(
            &decl.signature.ty,
            Type::Fn { effects, .. } if effects.concrete.contains(Effect::Suspend)
        );
        decl.signature.ty = promote_ty(&decl.signature.ty, chan_tid, fiber_tid, scope_tid);
        if let Some(entry) = &mut decl.signature.entry {
            if had_concrete_suspend {
                entry.effects = promote_eff(entry.effects);
            }
            entry.params = entry.params.iter().map(|t| promote_ty(t, chan_tid, fiber_tid, scope_tid)).collect();
            entry.ret = promote_ty(&entry.ret, chan_tid, fiber_tid, scope_tid);
        }
    }
}

fn guard_wasm_io_initializers(typed: &mut TypedModule) {
    for def in &mut typed.defs {
        if def.num_type_params != 0
            || matches!(def.init.kind, TypedExprKind::Fn { .. })
            || def.ty != Type::Unit
            || !def.init.effects.contains(Effect::Io)
        {
            continue;
        }
        let span = def.init.span;
        let origin = def.init.origin;
        let eff = def.init.effects;
        let dummy = TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::Unit),
            ty: Type::Unit,
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        let orig_init = std::mem::replace(&mut def.init, dummy.clone());
        let is_worker = TypedExpr {
            kind: TypedExprKind::Intrinsic {
                op: Intrinsic::NativeIsWorkerThread,
                type_args: Vec::new(),
                args: Vec::new(),
            },
            ty: Type::Int(IntWidth::I64),
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        let zero = TypedExpr {
            kind: TypedExprKind::Lit(TypedLiteral::Int(0, IntWidth::I64)),
            ty: Type::Int(IntWidth::I64),
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        let cond = TypedExpr {
            kind: TypedExprKind::Intrinsic {
                op: Intrinsic::Eq,
                type_args: Vec::new(),
                args: vec![is_worker, zero],
            },
            ty: Type::Bool,
            effects: EffectSet::PURE,
            is_tail: false,
            span,
            origin,
        };
        def.init = TypedExpr {
            kind: TypedExprKind::If {
                cond: Box::new(cond),
                then_branch: Box::new(orig_init),
                else_branch: Box::new(dummy),
            },
            ty: Type::Unit,
            effects: eff,
            is_tail: false,
            span,
            origin,
        };
    }
}

fn object_runtime_dependencies(
    typed: &TypedModule, expanded: &ExpandOutput, syms: &SymbolInterner,
) -> Vec<RuntimeDependency> {
    let mut must_initialize = expanded.initialized_interfaces.clone();
    must_initialize.extend(typed.defs.iter()
        .filter(|d| d.num_type_params == 0 && !matches!(d.init.kind, TypedExprKind::Fn { .. }))
        .filter_map(|d| expanded.imported_definitions.get(&d.id).copied()));
    for (module, deps) in &expanded.runtime_imports {
        if *module == typed.name {
            let mut seen = HashSet::new();
            return deps.iter().filter(|&&id| seen.insert(id)).map(|&id| RuntimeDependency {
                module: syms.resolve(id).to_owned(),
                initialization_required: must_initialize.contains(&id),
            }).collect();
        }
        if deps.iter().any(|id| must_initialize.contains(id)) {
            must_initialize.insert(*module);
        }
    }
    Vec::new()
}

fn object_interface(
    typed: &TypedModule, expanded: &ExpandOutput, syms: &SymbolInterner, target: TargetTriple,
    initialization_required: bool,
) -> CompilationInterface {
    enum CheckedValue<'a> {
        Source(&'a TypedDef),
        Imported(&'a ImportDeclaration),
    }
    // Index only exported values; private and dependency definitions can dwarf the interface.
    let mut values: HashMap<_, _> = expanded.interface_bindings.iter().filter_map(|(_, binding)| {
        match binding {
            BindingEntry::Global(id) => Some((*id, None)),
            _ => None,
        }
    }).collect();
    if !values.is_empty() {
        for def in &typed.defs {
            if def.num_type_params == 0 && let Some(value) = values.get_mut(&def.id) {
                *value = Some(CheckedValue::Source(def));
            }
        }
        for decl in &expanded.external_declarations {
            if let Some(value) = values.get_mut(&decl.id) {
                *value = Some(CheckedValue::Imported(decl));
            }
        }
    }
    let external_non_sendable: HashSet<BindingId> = expanded
        .external_declarations
        .iter()
        .filter(|d| !d.signature.isolate_safe)
        .map(|d| d.id)
        .collect();
    let non_sendable_top_fns = flisp_types::compute_non_sendable_top_level_fns(
        &typed.defs,
        &typed.type_defs,
        &typed.protocol_defs,
        &typed.protocol_impls,
        &external_non_sendable,
    );
    let mut exports: Vec<_> = expanded.interface_bindings.iter().filter_map(|(name, binding)| {
        let export = match *binding {
            BindingEntry::Global(id) => {
                let (symbol, signature) = match values[&id].as_ref()? {
                    CheckedValue::Source(def) => {
                        let entry = match &def.init.kind {
                            TypedExprKind::Fn { params, ret_ty, effect_row, .. } => Some(ImportEntry {
                                params: params.iter().map(|param| param.ty.clone()).collect(),
                                ret: ret_ty.clone(),
                                effects: effect_row.upper_bound(),
                            }),
                            _ => None,
                        };
                        let isolate_safe = if matches!(def.ty, Type::Fn { .. }) {
                            entry.is_some() && !non_sendable_top_fns.contains(&def.id)
                        } else {
                            def.ty.is_sendable(&typed.type_defs)
                        };
                        (def.name, InterfaceValue { ty: def.ty.clone(), effects: def.effects, entry, isolate_safe })
                    }
                    CheckedValue::Imported(decl) => (decl.name, decl.signature.clone()),
                };
                let owner = expanded.imported_definitions.get(&id).copied().unwrap_or(typed.name);
                InterfaceBinding::Value { owner, symbol, signature }
            }
            BindingEntry::Type(id) => InterfaceBinding::Type(id),
            BindingEntry::TypeFunction(id) => InterfaceBinding::TypeFunction(id),
            BindingEntry::RecordCtor(id) => InterfaceBinding::RecordCtor(id),
            BindingEntry::FieldGet(id, field) => InterfaceBinding::FieldGet(id, field),
            BindingEntry::FieldSet(id, field) => InterfaceBinding::FieldSet(id, field),
            BindingEntry::VariantCtor { type_id, tag, arity } => {
                InterfaceBinding::VariantCtor { type_id, tag, arity }
            }
            BindingEntry::Protocol(proto_id) => InterfaceBinding::Protocol(proto_id),
            BindingEntry::ProtocolMethod { proto_id, method_idx, .. } => {
                InterfaceBinding::ProtocolMethod { proto_id, method_idx }
            }
            _ => return None,
        };
        Some((*name, export))
    }).collect();
    exports.sort_unstable_by(|(a, _), (b, _)| syms.resolve(*a).cmp(syms.resolve(*b)));

    // Assign dense IDs in first-use order without revisiting recursive declarations
    // or depending on source load order.
    let mut nominal_ids = HashMap::new();
    let mut reachable_nominals = Vec::new();
    let mut assign_nominal = |reachable: &mut Vec<TypeId>, id: TypeId| {
        *nominal_ids.entry(id).or_insert_with(|| {
            let local = TypeId(reachable.len() as u32);
            reachable.push(id);
            local
        })
    };
    let mut function_ids = HashMap::new();
    let mut reachable_functions = Vec::new();
    let mut assign_function = |reachable: &mut Vec<usize>, id: usize| {
        *function_ids.entry(id).or_insert_with(|| {
            let local = reachable.len();
            reachable.push(id);
            local
        })
    };
    let mut protocol_ids = HashMap::new();
    let mut reachable_protocols = Vec::new();
    let mut assign_protocol = |reachable: &mut Vec<ProtocolId>, id: ProtocolId| {
        *protocol_ids.entry(id).or_insert_with(|| {
            let local = ProtocolId(reachable.len() as u32);
            reachable.push(id);
            local
        })
    };
    for (_, binding) in &mut exports {
        match binding {
            InterfaceBinding::TypeFunction(id) => {
                *id = assign_function(&mut reachable_functions, *id);
            }
            InterfaceBinding::Protocol(pid) => {
                *pid = assign_protocol(&mut reachable_protocols, *pid);
            }
            InterfaceBinding::ProtocolMethod { proto_id, .. } => {
                *proto_id = assign_protocol(&mut reachable_protocols, *proto_id);
            }
            _ => binding.map_nominals(&mut |id| assign_nominal(&mut reachable_nominals, id)),
        }
    }
    let mut def_by_id: HashMap<BindingId, &TypedDef> = HashMap::new();
    for def in &typed.defs {
        if def.num_type_params == 0 {
            def_by_id.insert(def.id, def);
        }
    }
    let mut ext_by_id: HashMap<BindingId, &ImportDeclaration> = HashMap::new();
    for decl in &expanded.external_declarations {
        ext_by_id.insert(decl.id, decl);
    }
    let mut protocol_impls = Vec::new();
    for imp in &typed.protocol_impls {
        if imp.num_type_params != 0 {
            continue;
        }
        let mut methods = Vec::with_capacity(imp.method_bindings.len());
        let mut all_concrete = true;
        for &(m_name, bid) in &imp.method_bindings {
            let sig = if let Some(def) = def_by_id.get(&bid) {
                let entry = match &def.init.kind {
                    TypedExprKind::Fn { params, ret_ty, effect_row, .. } => Some(ImportEntry {
                        params: params.iter().map(|p| p.ty.clone()).collect(),
                        ret: ret_ty.clone(),
                        effects: effect_row.upper_bound(),
                    }),
                    _ => None,
                };
                let owner = expanded.imported_definitions.get(&bid).copied().unwrap_or(typed.name);
                let isolate_safe = if matches!(def.ty, Type::Fn { .. }) {
                    entry.is_some() && !non_sendable_top_fns.contains(&def.id)
                } else {
                    def.ty.is_sendable(&typed.type_defs)
                };
                Some((owner, def.name, InterfaceValue { ty: def.ty.clone(), effects: def.effects, entry, isolate_safe }))
            } else if let Some(decl) = ext_by_id.get(&bid) {
                let owner = expanded.imported_definitions.get(&bid).copied().unwrap_or(typed.name);
                Some((owner, decl.name, decl.signature.clone()))
            } else {
                None
            };
            if let Some((owner, symbol, signature)) = sig {
                methods.push(InterfaceProtocolMethodImpl { method_name: m_name, owner, symbol, signature });
            } else {
                all_concrete = false;
                break;
            }
        }
        if !all_concrete {
            continue;
        }
        let local_proto = assign_protocol(&mut reachable_protocols, imp.proto_id);
        let mut iface_imp = InterfaceProtocolImpl {
            proto_id: local_proto,
            target_type: imp.target_type.clone(),
            methods,
        };
        iface_imp.map_nominals(&mut |id| assign_nominal(&mut reachable_nominals, id));
        protocol_impls.push(iface_imp);
    }
    let mut protocols = Vec::new();
    while let Some(&pid) = reachable_protocols.get(protocols.len()) {
        let tpd = &typed.protocol_defs[pid.0 as usize];
        let epd = &expanded.module.protocol_defs[pid.0 as usize];
        let mut def = InterfaceProtocolDef {
            identity: tpd.identity,
            name: tpd.name,
            type_param: epd.type_param,
            methods: tpd.methods.iter().map(|(m, _, ty)| (*m, ty.clone())).collect(),
        };
        def.map_nominals(&mut |id| assign_nominal(&mut reachable_nominals, id));
        protocols.push(def);
    }
    let mut type_functions = Vec::new();
    while let Some(&id) = reachable_functions.get(type_functions.len()) {
        let mut definition = expanded.module.type_functions[id].clone();
        definition.body.map_references(
            &mut |id| assign_nominal(&mut reachable_nominals, id),
            &mut |id| assign_function(&mut reachable_functions, id),
            None,
        );
        type_functions.push(definition);
    }

    // Checked nominal declarations have concrete Type edges, so they cannot
    // introduce additional type-function dependencies.
    let mut types = Vec::new();
    while let Some(&id) = reachable_nominals.get(types.len()) {
        let mut declaration = typed.type_defs[id.0 as usize].clone();
        declaration.map_nominals(&mut |id| assign_nominal(&mut reachable_nominals, id));
        types.push(declaration);
    }
    CompilationInterface {
        module: typed.name,
        target,
        initialization_required,
        concurrency_required: false,
        types,
        type_functions,
        protocols,
        protocol_impls,
        exports,
    }
}

pub(crate) fn build_object_from_source(
    module_name: &str,
    file_name: &str,
    src: &str,
    options: CompileOptions<'_>,
    interface: Option<&mut Vec<u8>>,
    debug: bool,
) -> Result<Package, String> {
    let mut art = compile_source_inner(
        module_name,
        file_name,
        src,
        options,
        Lowering::Object { interface, debug },
    )?;
    let data = PackageData { runtime_dependencies: std::mem::take(&mut art.runtime_dependencies), ..PackageData::default() };
    let debug_sources = debug.then_some(DebugSources { sources: &art.sources, origins: &art.origins });
    match options.target {
        TargetTriple::Wasm32 => wasm_object_package(&art, data, debug_sources),
        target => object_package(target, &art, data, debug_sources),
    }
}

/// Compile a runtime `eval` unit via the full optimizing Rust compiler into a
/// relocatable `FLJX` image (native targets) or a WasmGC `.wasm` module (`wasm32`).
pub(crate) fn compile_eval_image(
    src: &str,
    options: CompileOptions<'_>,
) -> Result<Vec<u8>, String> {
    let art = compile_source_inner(
        "__flisp_eval_unit",
        "<eval>",
        src,
        options,
        Lowering::Program { debug: false, cps: true },
    )?;
    match options.target {
        TargetTriple::Wasm32 => {
            flisp_codegen::emit_wasm(&art.ssa, &art.typed.type_defs, &art.syms, None)
                .map_err(|e| format!("wasm eval codegen error: {e}"))
        }
        target => flisp_codegen::eval_image::build_fljx_eval_image(
            &art.ssa,
            &art.typed.type_defs,
            &art.syms,
            target,
            "__eval_entry",
        ),
    }
}

/// Machine listing and root maps for a closed source graph, not a linkable object.
pub(crate) fn inspect_native(target: TargetTriple, ssa: &SsaModule, assembly: bool) -> Result<(Vec<flisp_ir::StackMapEntry>, String), String> {
    match target {
        TargetTriple::LinuxX86_64 | TargetTriple::WindowsX86_64 => {
            let cc = if target == TargetTriple::LinuxX86_64 { CallingConv::SysV } else { CallingConv::Win64 };
            let mut cg = X86_64Codegen::new_hosted(cc, flisp_codegen::ConstPoolBase::default(), false);
            if assembly {
                cg.collect_assembly_listing();
            }
            let out = cg.compile_functions(ssa.functions.iter(), &mut flisp_ir::NativeTypeTags::default())?;
            Ok((out.stack_maps, out.asm_listing))
        }
        TargetTriple::LinuxAarch64 => {
            let mut cg = Aarch64Codegen::new_hosted_relocatable(flisp_codegen::ConstPoolBase::default(), false);
            if assembly {
                cg.collect_assembly_listing();
            }
            let out = cg.compile_functions_managed(ssa.functions.iter(), &mut flisp_ir::NativeTypeTags::default())?;
            Ok((out.stack_maps, out.asm_listing))
        }
        TargetTriple::Wasm32 => Err("native machine listings and stack maps are not supported for WebAssembly".into()),
    }
}

impl CompileArtifacts {
    fn symbol_contracts(&self) -> HashMap<BindingId, (SymbolId, &Type, EffectSet)> {
        self.typed.defs.iter().map(|d| (d.id, (d.name, &d.ty, d.effects)))
            .chain(self.declarations.iter().map(|d| (d.id, (d.name, &d.signature.ty, d.signature.effects))))
            .collect()
    }
}

fn function_contract(art: &CompileArtifacts, f: &SsaFunction, ty: &Type, effects: EffectSet) -> ExportedSymbol {
    ExportedSymbol {
        name: f.name.clone(),
        type_sig: ty.format_canonical(&art.syms, &art.typed.type_defs),
        type_contract: ty.linkage_contract(&art.typed.type_defs, &art.syms),
        effects,
        process_entry: f.params.is_empty() && matches!(f.ret_ty, Type::Unit | Type::Int(_)),
        code_offset: 0,
    }
}

fn is_public_function(art: &CompileArtifacts, f: &SsaFunction) -> bool {
    !art.imported_definitions.contains_key(&f.binding_id)
        && (art.public_definitions.contains(&f.binding_id)
            || Some(f.id) == art.ssa.entry_func
            || f.name == "__flisp_worker_entry"
            || f.name == "__flisp_eval_host_cb")
}

fn object_package(target: TargetTriple, art: &CompileArtifacts, mut data: PackageData, debug: Option<DebugSources<'_>>) -> Result<Package, String> {
    let ssa = &art.ssa;
    let module_name = art.syms.resolve(art.typed.name);
    let invalid = |detail: &str| format!("cannot compile native object `{module_name}`: {detail}");
    let defs = art.symbol_contracts();
    let signature = |f: &SsaFunction| defs.get(&f.binding_id).map(|&(_, ty, effects)| function_contract(art, f, ty, effects))
        .ok_or_else(|| invalid("missing typed function contract"));
    let function = |id: FuncId| ssa.functions.get(id.0 as usize).filter(|f| f.id == id)
        .ok_or_else(|| invalid("reference to an unknown function"));
    let public = |f: &&SsaFunction| is_public_function(art, f);
    let mut queue: Vec<_> = ssa.functions.iter().filter(public).map(|f| f.id).collect();
    queue.extend(ssa.init_func);
    let mut selected: HashSet<_> = queue.iter().copied().collect();
    let mut next = 0;
    let mut managed = false;
    while let Some(&id) = queue.get(next) {
        next += 1;
        let mut invalid_callee = false;
        managed |= validate_object_function(function(id)?, target, |callee| {
            let Ok(f) = function(callee) else {
                invalid_callee = true;
                return;
            };
            if !art.imported_definitions.contains_key(&f.binding_id) && selected.insert(callee) {
                queue.push(callee);
            }
        }).map_err(|e| invalid(&e))?;
        if invalid_callee {
            return Err(invalid("reference to an unknown function"));
        }
    }
    let (native_code, offsets, mut stack_maps, direct_relocations, global_relocations, kind) = match target {
        TargetTriple::LinuxX86_64 => {
            let (out, native, pkg_debug) = compile_x86_64_object(CallingConv::SysV, ssa, &selected, managed, &art.typed.type_defs, &art.syms, debug)?;
            data.native = native;
            data.debug = pkg_debug;
            (out.code, out.func_id_offsets, out.stack_maps, out.direct_relocations, out.global_relocations, RelocKind::X86Rel32)
        }
        TargetTriple::WindowsX86_64 => {
            let (out, native, pkg_debug) = compile_x86_64_object(CallingConv::Win64, ssa, &selected, managed, &art.typed.type_defs, &art.syms, debug)?;
            data.native = native;
            data.debug = pkg_debug;
            (out.code, out.func_id_offsets, out.stack_maps, out.direct_relocations, out.global_relocations, RelocKind::X86Rel32)
        }
        TargetTriple::LinuxAarch64 => {
            let (out, native, pkg_debug) = compile_aarch64_object(ssa, &selected, managed, &art.typed.type_defs, &art.syms, debug)?;
            data.native = native;
            data.debug = pkg_debug;
            (out.code, out.func_id_offsets, out.stack_maps, out.direct_relocations, out.global_relocations, RelocKind::Aarch64Branch26)
        }
        TargetTriple::Wasm32 => unreachable!("checked object target"),
    };
    stack_maps.retain(|map| !map.live_ref_regs.is_empty() || !map.live_ref_slots.is_empty());
    let mut exports = Vec::new();
    for f in ssa.functions.iter().filter(public) {
        let mut export = signature(f)?;
        let offset = *offsets.get(&f.id).ok_or_else(|| invalid("missing code for exported function"))?;
        export.code_offset = u32::try_from(offset).map_err(|_| invalid("code offset exceeds object format"))?;
        exports.push(export);
    }
    exports.sort_unstable_by(|a, b| a.name.cmp(&b.name));

    let mut imports = Vec::new();
    let mut indices = HashMap::<FuncId, _>::new();
    let mut relocations = Vec::with_capacity(direct_relocations.len());
    for (offset, id, _) in direct_relocations {
        let import = match indices.entry(id) {
            std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let f = function(id)?;
                let contract = signature(f)?;
                let owner = art.imported_definitions.get(&f.binding_id).ok_or_else(|| invalid("missing code for local function"))?;
                let index = u32::try_from(imports.len()).map_err(|_| invalid("too many imports"))?;
                imports.push(ImportedSymbol {
                    module: art.syms.resolve(*owner).to_owned(),
                    signature: contract.linkage_signature(),
                    name: contract.name,
                });
                *entry.insert(index)
            }
        };
        let offset = u32::try_from(offset).map_err(|_| invalid("relocation offset exceeds object format"))?;
        relocations.push(Relocation { offset, import, kind });
    }

    data.initializer = ssa.init_func.map(|id| {
        let &offset = offsets.get(&id).ok_or_else(|| invalid("missing code for initializer"))?;
        u32::try_from(offset).map_err(|_| invalid("initializer offset exceeds object format"))
    }).transpose()?;
    let mut globals = HashMap::new();
    for def in &art.typed.defs {
        if matches!(def.init.kind, TypedExprKind::Fn { .. }) {
            continue;
        }
        if def.ty != Type::Unit {
            if !x86_object_value_type(&def.ty) {
                return Err(invalid(&format!("unsupported native object global `{}`", art.syms.resolve(def.name))));
            }
            let index = u32::try_from(data.globals.len()).map_err(|_| invalid("too many globals"))?;
            globals.insert(def.id, index);
            data.globals.push(GlobalSymbol {
                name: art.syms.resolve(def.name).to_owned(),
                type_sig: def.ty.format_canonical(&art.syms, &art.typed.type_defs),
                type_contract: def.ty.linkage_contract(&art.typed.type_defs, &art.syms),
                exported: art.public_definitions.contains(&def.id),
            });
        }
    }
    let mut imported_globals = HashMap::new();
    for (offset, binding) in global_relocations {
        let target = if let Some(&slot) = globals.get(&binding) {
            DataReference::Local(slot)
        } else {
            let owner = art.imported_definitions.get(&binding).ok_or_else(|| invalid("reference to an unknown global"))?;
            let index = match imported_globals.entry(binding) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let &(name, ty, _) = defs.get(&binding).ok_or_else(|| invalid("missing typed global contract"))?;
                    let contract = ty.linkage_contract(&art.typed.type_defs, &art.syms);
                    let ty = ty.format_canonical(&art.syms, &art.typed.type_defs);
                    let index = u32::try_from(imports.len()).map_err(|_| invalid("too many imports"))?;
                    imports.push(ImportedSymbol {
                        module: art.syms.resolve(*owner).to_owned(),
                        name: art.syms.resolve(name).to_owned(),
                        signature: GlobalSymbol::linkage_signature(&ty, contract),
                    });
                    *entry.insert(index)
                }
            };
            DataReference::Import(index)
        };
        let offset = u32::try_from(offset).map_err(|_| invalid("data relocation exceeds object format"))?;
        data.relocations.push(DataRelocation { offset, target });
    }

    let mut pkg = Package {
        name: module_name.to_owned(),
        target,
        source_fingerprint: Fingerprint::ZERO,
        interface_fingerprint: Fingerprint::ZERO,
        repr_fingerprint: Fingerprint::ZERO,
        exports,
        imports,
        descriptors: Vec::new(), // The embedded runtime uses word layouts and no local descriptor indices.
        native_code,
        relocations,
        stack_maps,
        data,
    };
    pkg.compute_fingerprints(art.cache_fingerprint);
    Ok(pkg)
}

fn wasm_object_package(art: &CompileArtifacts, mut data: PackageData, debug: Option<DebugSources<'_>>) -> Result<Package, String> {
    let name = art.syms.resolve(art.typed.name);
    let owns = |id| !art.imported_definitions.contains_key(&id);
    let public_functions: Vec<_> = art.ssa.functions.iter()
        .filter(|f| is_public_function(art, f))
        .map(|f| f.id)
        .collect();
    let mut public_globals = Vec::new();
    let defs = art.symbol_contracts();
    for def in &art.typed.defs {
        if matches!(def.init.kind, TypedExprKind::Fn { .. }) {
            continue;
        }
        let gname = art.syms.resolve(def.name);
        if art.public_definitions.contains(&def.id) || flisp_codegen::is_shared_runtime_global(gname) {
            public_globals.push((def.id, &def.ty));
        }
    }

    let object = emit_wasm_object(&art.ssa, &art.typed.type_defs, &art.syms, owns, &public_functions, &public_globals, debug)
        .map_err(|e| format!("cannot compile WebAssembly object `{name}`: {e}"))?;
    data.initializer = object.initializer();
    data.debug = object.debug_info().clone();
    let mut public_global_indices = HashMap::new();
    for (binding, ty) in public_globals {
        if object.global_index(binding).is_some() {
            public_global_indices.insert(binding, data.globals.len() as u32);
            let gname = art.syms.resolve(defs[&binding].0).to_owned();
            data.globals.push(GlobalSymbol {
                name: gname,
                type_sig: ty.format_canonical(&art.syms, &art.typed.type_defs),
                type_contract: ty.linkage_contract(&art.typed.type_defs, &art.syms),
                exported: art.public_definitions.contains(&binding),
            });
        }
    }

    let mut exports = Vec::with_capacity(public_functions.len());
    for id in public_functions {
        let f = &art.ssa.functions[id.0 as usize];
        let (_, ty, effects) = defs[&f.binding_id];
        let mut export = function_contract(art, f, ty, effects);
        export.code_offset = object.function_index(id)
            .ok_or_else(|| format!("missing WebAssembly export `{name}::{}`", export.name))?;
        exports.push(export);
    }
    exports.sort_unstable_by(|a, b| a.name.cmp(&b.name));

    let mut imports = Vec::new();
    let mut function_imports = HashMap::new();
    let functions: HashMap<_, _> = art.ssa.functions.iter()
        .filter(|f| !owns(f.binding_id))
        .map(|f| (f.binding_id, f))
        .collect();
    for binding in object.imported_functions() {
        let (_, ty, effects) = defs[&binding];
        let contract = function_contract(art, functions[&binding], ty, effects);
        let signature = contract.linkage_signature();
        function_imports.insert(binding, imports.len() as u32);
        imports.push(ImportedSymbol {
            module: art.syms.resolve(art.imported_definitions[&binding]).to_owned(),
            name: contract.name,
            signature,
        });
    }
    let mut global_imports = HashMap::new();
    for binding in object.imported_globals() {
        let (global, ty, _) = defs[&binding];
        let contract = ty.linkage_contract(&art.typed.type_defs, &art.syms);
        let ty = ty.format_canonical(&art.syms, &art.typed.type_defs);
        global_imports.insert(binding, imports.len() as u32);
        imports.push(ImportedSymbol {
            module: art.syms.resolve(art.imported_definitions[&binding]).to_owned(),
            name: art.syms.resolve(global).to_owned(),
            signature: GlobalSymbol::linkage_signature(&ty, contract),
        });
    }
    let native_code = object.encode(&function_imports, &global_imports, &public_global_indices)?;
    let mut pkg = Package {
        name: name.to_owned(),
        target: TargetTriple::Wasm32,
        source_fingerprint: Fingerprint::ZERO,
        interface_fingerprint: Fingerprint::ZERO,
        repr_fingerprint: Fingerprint::ZERO,
        exports,
        imports,
        descriptors: Vec::new(),
        native_code,
        relocations: Vec::new(),
        stack_maps: Vec::new(),
        data,
    };
    pkg.compute_fingerprints(art.cache_fingerprint);
    Ok(pkg)
}

/// Compile a full multi-module Flisp program into a **100% self-contained static Linux ELF64 executable**
/// (with embedded zero-libc Linux syscall runtime, `.rodata` string pool, and `.bss` state!).
pub fn build_standalone_elf_from_source(
    module_name: &str,
    file_name: &str,
    src: &str,
    options: CompileOptions<'_>,
    debug: bool,
) -> Result<(StandaloneElfOutput, CompileArtifacts), String> {
    let target = options.target;
    let art = compile_source_inner(module_name, file_name, src, options, Lowering::Program { debug, cps: true })?;
    let elf_out = build_standalone_linux_elf(
        &art.ssa,
        &art.typed.type_defs,
        &art.syms,
        target,
        &art.ssa.descriptors,
        &art.cache_fingerprint.0,
        debug.then_some(DebugSources { sources: &art.sources, origins: &art.origins }),
    )?;
    Ok((elf_out, art))
}

pub fn build_wasm_from_source(
    module_name: &str,
    file_name: &str,
    src: &str,
    options: CompileOptions<'_>,
    debug: bool,
) -> Result<Vec<u8>, String> {
    let art = compile_source_inner(module_name, file_name, src, options, Lowering::Program { debug, cps: true })?;
    let sources = debug.then_some(DebugSources { sources: &art.sources, origins: &art.origins });
    flisp_codegen::emit_wasm(&art.ssa, &art.typed.type_defs, &art.syms, sources)
}

pub fn build_windows_pe_from_source(
    module_name: &str,
    file_name: &str,
    src: &str,
    options: CompileOptions<'_>,
    debug: bool,
) -> Result<Vec<u8>, String> {
    let art = compile_source_inner(module_name, file_name, src, options, Lowering::Program { debug, cps: true })?;
    let sources = debug.then_some(DebugSources { sources: &art.sources, origins: &art.origins });
    flisp_codegen::linux_rt::build_standalone_windows_pe(&art.ssa, &art.typed.type_defs, &art.syms, sources)
}

pub fn link_packages(packages: &[Package], target: TargetTriple, entry: &str) -> Result<LinkedImage, String> {
    PrivateLinker::link(
        packages,
        &LinkConfig {
            target,
            entry_symbol: entry.to_owned(),
        },
    )
}

pub fn module_name_from_path(path: &Path) -> String {
    path.file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("main")
        .to_owned()
}

/// Discover regular Flisp source files relative to the given root, in stable order.
pub(crate) fn source_files(root: &Path, kind: &str) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut dirs = vec![PathBuf::new()];
    while let Some(relative) = dirs.pop() {
        let dir = root.join(&relative);
        let read_error = |e| format!("read {kind} directory `{}`: {e}", dir.display());
        for entry in std::fs::read_dir(&dir).map_err(read_error)? {
            let entry = entry.map_err(read_error)?;
            let path = relative.join(entry.file_name());
            let ty = entry.file_type().map_err(read_error)?;
            if ty.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|ext| ext == "fl") {
                if !ty.is_file() && !entry.path().is_file() {
                    return Err(format!("{kind} source `{}` is not a regular file", entry.path().display()));
                }
                files.push(path);
            }
        }
    }
    if files.is_empty() {
        return Err(format!("{kind} directory `{}` contains no .fl files", root.display()));
    }
    files.sort_unstable();
    Ok(files)
}
