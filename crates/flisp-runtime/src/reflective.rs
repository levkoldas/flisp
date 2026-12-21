use super::{NativeRuntime, active_rt};
use crate::value::RuntimeError;
use flisp_common::{DiagnosticBag, EffectRow, EffectSet, OriginId, OriginTable, SourceMap, Span};
use flisp_expand::Expander;
use flisp_ir::{BindingId, IntWidth, Intrinsic, Type, TypedEnvBinding, TypedExpr, TypedExprKind, TypedLiteral, TypedParam};
use flisp_opt::monomorph::NominalSeed;
use flisp_syntax::{ScopeSet, Syntax, SyntaxKind};
use flisp_types::TypeChecker;

impl NativeRuntime {
    /// Prepare executable reflective code without leaving a Rust activation
    /// below it. The caller enters through the native ABI, so exceptions and
    /// continuations transfer across ordinary Flisp frames.
    fn prepare_eval(&mut self, input: u64, env_handle: u64, from_datum: bool) -> Result<EvalEntry, RuntimeError> {
        let syntax = if from_datum {
            let datum = self.get_datum(input)
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid datum handle".into()))?;
            Syntax::from_datum_parts(datum, Span::DUMMY, OriginId::DUMMY, &ScopeSet::empty())
        } else {
            self.get_syntax(input).cloned()
                .ok_or_else(|| RuntimeError::InvalidSyntax("invalid syntax handle".into()))?
        };
        let env = self.get_env(env_handle)
            .ok_or_else(|| RuntimeError::TypeMismatch { expected: "Environment".into(), found: "invalid handle".into() })?;

        if let SyntaxKind::Symbol(sym) = syntax.kind() {
            // The common leaf case needs no compilation. Keep the same lookup
            // rule as expansion: a stamped name never falls back to spelling.
            let entry = match syntax.resolved() {
                Some(source) => env.entries.iter().rev().find(|entry| entry.binding_id.0 == source)
                    .ok_or(RuntimeError::BindingNotExposed(BindingId(source)))?,
                None => env.entries.iter().rev().find(|entry| entry.symbol_id == *sym)
                    .ok_or_else(|| RuntimeError::UnboundName(self.syms.resolve(*sym).to_owned()))?,
            };
            let value = entry.value;
            if entry.ty == Type::Any {
                return Ok(EvalEntry::Value(value));
            }
            let tag = self.shared.type_tags.lock().unwrap().tag(&entry.ty);
            let site = match (&mut self.source_provenance, self.profile_allocations) {
                (Some(provenance), true) => provenance.reflective_site(syntax.origin()),
                _ => OriginId::DUMMY,
            };
            return Ok(EvalEntry::Value(self.box_value(tag, value, site)));
        }

        let base = self.next_eval_binding;
        let env_param = BindingId(base);
        let bindings: Vec<_> = env.entries.iter().enumerate().map(|(i, entry)| TypedEnvBinding {
            lookup_id: BindingId(base + 1 + i as u32),
            source_id: entry.binding_id,
            name: entry.symbol_id,
            ty: entry.ty.clone(),
        }).collect();
        let mut cursor = base + 1 + bindings.len() as u32;
        let seed = NominalSeed::new(&self.eval_type_defs, &self.eval_instances)
            .map_err(|message| RuntimeError::InvalidSyntax(message.into()))?;
        let mut declarations = self.eval_type_defs[..seed.declaration_count()].to_vec();
        let mut restore = |id: &mut flisp_ir::TypeId, args: &mut Vec<Type>| {
            if let Some((original, params)) = self.eval_instances.get(id) {
                *id = *original;
                args.clone_from(params);
            }
        };
        for def in &mut declarations { def.map_field_applications(&mut restore); }
        let sources = SourceMap::new();
        let mut local_origins = OriginTable::new();
        let (sources, origins) = match &mut self.source_provenance {
            Some(profile) => (&profile.sources, &mut profile.origins),
            None => (&sources, &mut local_origins),
        };
        let mut diags = DiagnosticBag::new();
        let core = Expander::expand_reflective(
            &syntax,
            &bindings,
            &declarations,
            &self.eval_type_functions,
            &self.eval_protocol_defs,
            &mut cursor,
            &mut self.syms,
            origins,
            &mut diags,
        ).map_err(RuntimeError::BindingNotExposed)?;
        let def_id = BindingId(cursor);
        let name = self.syms.intern("__native_eval");
        let module = flisp_ir::CoreModule {
            id: flisp_ir::ModuleId(999), name, imports: vec![], exports: vec![],
            type_defs: declarations,
            type_functions: self.eval_type_functions.clone(),
            protocol_defs: self.eval_protocol_defs.clone(),
            protocol_impls: self.eval_protocol_impls.clone(),
            defs: vec![flisp_ir::CoreDef {
                id: def_id, name, exported: true, type_params: vec![], protocol_bounds: vec![],
                ty: None, init: core, span: syntax.span(),
            }],
        };
        let mut checker = TypeChecker::new();
        for binding in &bindings {
            seed.check_concrete(&binding.ty, &self.eval_type_defs)
                .map_err(|message| RuntimeError::InvalidSyntax(message.into()))?;
            let mut ty = binding.ty.clone();
            ty.map_applications(&mut restore);
            checker.seed_binding(binding.lookup_id, ty);
        }
        let mut typed = checker.check_module(&module, &self.syms, &mut diags).module;
        if diags.has_errors() {
            return Err(RuntimeError::InvalidSyntax(diags.render_all(sources, Some(origins), Some(&self.syms))));
        }
        let installed = self.eval_type_defs.len();
        let report = seed.specialize_eval(
            &mut typed, &mut self.syms, &mut diags, std::mem::take(&mut self.eval_type_defs),
        );
        let lowered = if diags.has_errors() {
            Err(RuntimeError::InvalidSyntax(diags.render_all(sources, Some(origins), Some(&self.syms))))
        } else if let Some(def) = typed.defs.iter_mut().find(|d| d.id == def_id) {
            Self::wrap_eval_entry(def, name, env_param, bindings);
            let (ssa, _, _) = if self.continuation_traces.is_some() {
                self.optimization.lower_debug(&mut typed, &mut self.syms, origins)
            } else {
                self.optimization.lower(&mut typed, &mut self.syms)
            };
            Ok(ssa)
        } else {
            Err(RuntimeError::InvalidSyntax("runtime eval result must have a concrete type".into()))
        };
        let loaded = lowered.and_then(|mut ssa| {
            let profiling = self.register_allocation_sites(&mut ssa, &typed.type_defs);
            let module = self.load_native_ssa(&ssa, profiling)?;
            let entry = self.modules[module].fn_ptr("__native_eval")
                .ok_or_else(|| RuntimeError::Internal("missing native eval entry".into()))?;
            Ok((module, entry))
        });
        self.eval_type_defs = typed.type_defs;
        let result = loaded.and_then(|(module, entry)| {
            if let Some(init_ptr) = self.modules[module].fn_ptr("__module_init") {
                self.invoke_top_level(module, init_ptr, 0, 0)?;
            }
            Ok(EvalEntry::Code(entry))
        });
        if result.is_ok() {
            if !report.instances.is_empty() {
                std::sync::Arc::make_mut(&mut self.eval_instances).extend(report.instances);
            }
            self.next_eval_binding = cursor + 1;
        } else {
            self.eval_type_defs.truncate(installed);
        }
        result
    }

    fn wrap_eval_entry(
        def: &mut flisp_ir::TypedDef, name: flisp_common::SymbolId, env_param: BindingId, bindings: Vec<TypedEnvBinding>,
    ) {
        let span = def.init.span;
        let origin = def.init.origin;
        let make = |kind, ty, effects| TypedExpr { kind, ty, effects, is_tail: false, span, origin };
        let mut body = std::mem::replace(&mut def.init, make(
            TypedExprKind::Lit(TypedLiteral::Unit), Type::Unit, EffectSet::PURE,
        ));
        if !matches!(body.ty, Type::Any | Type::Never) {
            let effects = body.effects.union(EffectSet::ALLOC);
            body = make(TypedExprKind::Intrinsic {
                op: Intrinsic::Box, type_args: vec![], args: vec![body],
            }, Type::Any, effects);
        }
        // Read exposed values before entering user code. Closures capture these
        // lexical locals, not temporary global slots that disappear on return.
        for (i, binding) in bindings.into_iter().enumerate().rev() {
            let env = make(TypedExprKind::Var { id: env_param, name, type_args: vec![] }, Type::Environment, EffectSet::PURE);
            let index = make(TypedExprKind::Lit(TypedLiteral::UInt(i as u64, IntWidth::USize)), Type::Int(IntWidth::USize), EffectSet::PURE);
            let init = make(TypedExprKind::Intrinsic {
                op: Intrinsic::EvalCapture, type_args: vec![], args: vec![env, index],
            }, binding.ty, EffectSet::READ);
            let ty = body.ty.clone();
            let effects = body.effects.union(EffectSet::READ);
            body = make(TypedExprKind::Let {
                id: binding.lookup_id, name: binding.name, generic_params: 0..0,
                init: Box::new(init), body: Box::new(body),
            }, ty, effects);
        }
        let effects = EffectRow::concrete(body.effects);
        def.ty = Type::Fn {
            params: vec![Type::Environment], arity: Default::default(), rest: None,
            ret: Box::new(Type::Any), effects: effects.clone(),
        };
        def.init = make(TypedExprKind::Fn {
            params: vec![TypedParam { id: env_param, name, ty: Type::Environment, span }],
            ret_ty: Type::Any, effect_row: effects, body: Box::new(body),
        }, def.ty.clone(), EffectSet::ALLOC);
    }
}

enum EvalEntry {
    Value(u64),
    Code(*const u8),
}

extern "C" fn eval_value(value: u64) -> u64 {
    value
}

pub(super) unsafe extern "C" fn rt_prepare_eval(input: u64, env: u64, argument: *mut u64, from_datum: u64) -> u64 {
    let rt = unsafe { active_rt() };
    let plan = match rt.prepare_eval(input, env, from_datum != 0) {
        Ok(EvalEntry::Code(code)) => {
            unsafe { argument.write(env) };
            return code as u64;
        }
        Ok(EvalEntry::Value(value)) => {
            unsafe { argument.write(value) };
            return eval_value as *const () as u64;
        }
        Err(err) => rt.prepare_error_plan(err),
    };
    rt.exec_restore_plan(plan)
}
