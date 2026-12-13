use flisp_common::{EffectRow, EffectSet, OriginId, SymbolInterner};
use flisp_ir::{
    BasicBlock, BindingId, BlockId, DescId, EntryConvention, FnArity, FuncId, ImportDeclaration,
    InstOp, IntWidth, Intrinsic, SsaConst, SsaFunction, SsaInst, SsaModule, Terminator, Type,
    TypedDef, TypedExpr, TypedExprKind, TypedLiteral, TypedModule, TypedParam, TypedPattern,
    ValueId, layout_typedef, native_element_stride, type_is_gc_heap_ref,
};
use std::collections::{HashMap, HashSet};

#[path = "matching.rs"]
mod matching;

/// Lower a `TypedModule` into a 100%-native CFG-based `SsaModule`:
/// - Every `TypedExprKind` lowers to SSA for native instruction selection.
/// - Tail-recursive single-binding `letrec` / `loop` lowers directly to SSA CFG loops!
/// - Nested `fn` / `vau` / `try` / `with-delimiter` bodies are lambda-lifted into native closure functions!
/// - Recursive `letrec` closures use `MakeClosure` + `PatchClosureCapture` with native `TailCallIndirect`!
/// - Non-function top-level `def`s are initialized in a synthesized `__module_init` SSA function!
pub fn lower_to_ssa(module: &TypedModule, syms: &SymbolInterner) -> SsaModule {
    lower_to_ssa_with_imports(module, syms, &[])
}

/// Lower only owned bodies and initializers; imported direct entries reserve
/// function IDs using their specialized ABI without creating a body.
pub fn lower_to_ssa_with_imports(
    module: &TypedModule, syms: &SymbolInterner, imports: &[ImportDeclaration],
) -> SsaModule {
    let mut descriptors = Vec::new();
    let mut type_to_desc: HashMap<flisp_ir::TypeId, DescId> = HashMap::new();
    for (i, td) in module.type_defs.iter().enumerate() {
        if !td.type_params.is_empty() {
            continue;
        }
        let did = DescId(32 + i as u32);
        if let Some(desc) = layout_typedef(did, td, syms) {
            type_to_desc.insert(td.id, did);
            descriptors.push(desc);
        }
    }

    let mut binding_to_func: HashMap<BindingId, FuncId> = HashMap::new();
    let mut entry_func = None;

    // 1. Assign FuncIds to top-level `defn` functions first so direct calls resolve across the module
    let mut fn_defs: Vec<(FuncId, &TypedDef)> = Vec::new();
    let mut global_defs: Vec<&TypedDef> = Vec::new();
    let mut functions = Vec::new();
    for import in imports {
        if let Some(abi) = &import.signature.entry {
            let fid = FuncId(functions.len() as u32);
            binding_to_func.insert(import.id, fid);
            let mut decl = function_slot(fid, import.id, syms.resolve(import.name).to_owned());
            decl.params = abi.params.iter().cloned().enumerate().map(|(i, ty)| (ValueId(i as u32), ty)).collect();
            decl.optional_payload_params = optional_payload_indices_from_fn_ty(&import.signature.ty, 0);
            decl.next_value = decl.params.len() as u32;
            decl.ret_ty = abi.ret.clone();
            decl.effects = abi.effects;
            decl.entry_conv = choose_entry_conv(decl.effects);
            functions.push(decl);
        }
    }
    for def in &module.defs {
        if matches!(def.init.kind, TypedExprKind::Fn { .. }) {
            let fid = FuncId(functions.len() as u32);
            binding_to_func.insert(def.id, fid);
            let name = syms.resolve(def.name).to_owned();
            // Reserve IDs before closure lifting adds functions.
            let decl = function_slot(fid, def.id, name);
            if decl.name == "main" {
                entry_func = Some(fid);
            }
            fn_defs.push((fid, def));
            functions.push(decl);
        } else {
            global_defs.push(def);
        }
    }

    let mut ctx = LowerCtx {
        functions: &mut functions,
        binding_to_func: &binding_to_func,
        type_to_desc: &type_to_desc,
        type_defs: &module.type_defs,
        syms,
        lifted_counter: 0,
    };

    let has_eval = module.defs.iter().any(|d| expr_uses_eval(&d.init));
    let mut impl_globals: Vec<(BindingId, FuncId, Type, OriginId)> = Vec::new();
    if has_eval {
        for &(fid, def) in &fn_defs {
            if def.num_type_params == 0 && def.id != BindingId(0) && syms.resolve(def.name) != "main" {
                impl_globals.push((def.id, fid, def.ty.clone(), def.init.origin));
            }
        }
    }

    for (fid, def) in fn_defs {
        let TypedExprKind::Fn {
            params,
            ret_ty,
            effect_row,
            body,
            ..
        } = &def.init.kind
        else {
            continue;
        };
        let eff = effect_row.upper_bound();
        let entry_conv = choose_entry_conv(eff);
        let mut builder = FnBuilder::new(
            fid,
            def.id,
            std::mem::take(&mut ctx.functions[fid.0 as usize].name),
            ret_ty.clone(),
            eff,
            entry_conv,
            def.exported,
            false,
        );
        builder.func.optional_payload_params = optional_payload_indices_from_fn_ty(&def.init.ty, 0);
        for p in params {
            let v = builder.fresh_value();
            builder.func.params.push((v, p.ty.clone()));
            builder.func.param_names.push(syms.resolve(p.name).to_owned());
            builder.env.insert(p.id, v);
            builder.val_types.insert(v, p.ty.clone());
        }
        let res = builder.lower_expr(body, true, &mut ctx);
        if !builder.is_terminated() {
            builder.terminate(Terminator::Return(res));
        }
        ctx.functions[fid.0 as usize] = builder.func;
    }

    // 2. Synthesize `__module_init` for non-function top-level `def`s (e.g., `(def runtime-if (vau ...))`, REPL exprs)
    //    and concrete `defimpl` method closures when the module uses `eval`.
    let init_func = if !global_defs.is_empty() || !impl_globals.is_empty() {
        let shared_rt_group = |name: &str| -> Option<&'static str> {
            match name {
                "__SCHED_READY"
                | "__SCHED_CURRENT"
                | "__SCHED_TRAMP"
                | "__SCHED_YIELDING"
                | "__SCHED_RESUMING"
                | "__SCHED_PROGRESS"
                | "__OS_THREADS"
                | "__OS_LIVE_PTR"
                | "__PENDING_EXIT_SCOPES"
                | "__USER_DELIM_DEPTH"
                | "__CANCEL_SENTINEL"
                | "__RECHECK_SENTINEL"
                | "__SEND_ERR_SENTINEL"
                | "__LOCAL_CHANS"
                | "__NEXT_LOCAL_CHAN_ID"
                | "__NEXT_TASK_ID"
                | "__WORKER_SCOPE" => Some("__FLISP_CONC_RT_INIT"),
                "__cps_root_ext"
                | "__cps_root_delim"
                | "__cps_cur_ext"
                | "__cps_next_id"
                | "__cps_cur_delim"
                | "__cps_cur_task_id"
                | "__cps_scratch_depth"
                | "__cps_susp_k" => Some("__FLISP_CPS_RT_INIT"),
                "__EVAL_SEQ"
                | "__NEXT_DYN_BID"
                | "__WASM_HOST_FNS"
                | "__WASM_ACTIVE_CELLS" => Some("__FLISP_REFL_RT_INIT"),
                _ => None,
            }
        };
        let is_shared_guard = |name: &str| -> bool {
            matches!(
                name,
                "__FLISP_CONC_RT_INIT" | "__FLISP_CPS_RT_INIT" | "__FLISP_REFL_RT_INIT"
            )
        };
        let init_fid = FuncId(ctx.functions.len() as u32);
        let ret_ty = global_defs
            .iter()
            .rev()
            .find(|d| {
                let n = syms.resolve(d.name);
                shared_rt_group(n).is_none() && !is_shared_guard(n)
            })
            .map(|d| d.ty.clone())
            .unwrap_or(Type::Unit);
        ctx.functions.push(function_slot(
            init_fid,
            BindingId(0),
            "__module_init".into(),
        ));
        let mut builder = FnBuilder::new(
            init_fid,
            BindingId(0),
            "__module_init".into(),
            ret_ty,
            EffectSet::TOP,
            EntryConvention::Resumable,
            false,
            false,
        );
        for (bid, fid, ty, origin) in impl_globals {
            let fref = builder.emit(
                ty,
                InstOp::Const(SsaConst::FuncRef(fid)),
                EffectSet::ALLOC,
                origin,
            );
            builder.emit(
                Type::Unit,
                InstOp::StoreGlobal(bid, fref),
                EffectSet::WRITE,
                origin,
            );
        }
        let mut last_val = builder.emit(
            Type::Unit,
            InstOp::Const(SsaConst::Unit),
            EffectSet::PURE,
            OriginId::DUMMY,
        );
        let mut emitted_shared_groups: HashSet<&'static str> = HashSet::new();
        for def in &global_defs {
            let dname = syms.resolve(def.name);
            if let Some(guard_name) = shared_rt_group(dname) {
                if emitted_shared_groups.contains(guard_name) {
                    continue;
                }
            }
            if matches!(dname, "__FLISP_CONC_RT_INIT" | "__FLISP_CPS_RT_INIT" | "__FLISP_REFL_RT_INIT") {
                let guard_name: &'static str = match dname {
                    "__FLISP_CONC_RT_INIT" => "__FLISP_CONC_RT_INIT",
                    "__FLISP_CPS_RT_INIT" => "__FLISP_CPS_RT_INIT",
                    _ => "__FLISP_REFL_RT_INIT",
                };
                emitted_shared_groups.insert(guard_name);
                let already = builder.emit(
                    Type::Bool,
                    InstOp::LoadGlobal(def.id),
                    EffectSet::READ,
                    OriginId::DUMMY,
                );
                let do_bb = builder.new_block();
                let done_bb = builder.new_block();
                builder.terminate(Terminator::Branch {
                    cond: already,
                    then_bb: done_bb,
                    then_args: Vec::new(),
                    else_bb: do_bb,
                    else_args: Vec::new(),
                });
                builder.cur_bb = do_bb;
                let true_v = builder.emit(
                    Type::Bool,
                    InstOp::Const(SsaConst::Bool(true)),
                    EffectSet::PURE,
                    OriginId::DUMMY,
                );
                builder.emit(
                    Type::Unit,
                    InstOp::StoreGlobal(def.id, true_v),
                    EffectSet::WRITE,
                    OriginId::DUMMY,
                );
                for sd in &global_defs {
                    if shared_rt_group(syms.resolve(sd.name)) == Some(guard_name) {
                        let v = builder.lower_expr(&sd.init, false, &mut ctx);
                        builder.emit(
                            Type::Unit,
                            InstOp::StoreGlobal(sd.id, v),
                            EffectSet::WRITE,
                            sd.init.origin,
                        );
                    }
                }
                if !builder.is_terminated() {
                    builder.terminate(Terminator::Jump { target: done_bb, args: Vec::new() });
                }
                builder.cur_bb = done_bb;
                continue;
            }
            let v = builder.lower_expr(&def.init, false, &mut ctx);
            builder.emit(
                Type::Unit,
                InstOp::StoreGlobal(def.id, v),
                EffectSet::WRITE,
                def.init.origin,
            );
            last_val = v;
        }
        if !builder.is_terminated() {
            builder.terminate(Terminator::Return(last_val));
        }
        ctx.functions[init_fid.0 as usize] = builder.func;
        Some(init_fid)
    } else {
        None
    };

    SsaModule {
        name: syms.resolve(module.name).to_owned(),
        descriptors,
        functions,
        entry_func,
        init_func,
    }
}

fn choose_entry_conv(eff: EffectSet) -> EntryConvention {
    if eff.allows_native_entry() {
        EntryConvention::TypedNative
    } else {
        EntryConvention::Resumable
    }
}

fn optional_payload_indices_from_fn_ty(fn_ty: &Type, param_offset: usize) -> Vec<u32> {
    let Type::Fn { params, arity, rest, .. } = fn_ty else {
        return Vec::new();
    };
    if !arity.nullable_payloads.is_empty() {
        return arity.nullable_payloads.iter().map(|&slot| slot + param_offset as u32).collect();
    }
    if arity.optional == 0 && arity.keys.is_empty() {
        return Vec::new();
    }
    let positional = params.len().saturating_sub(arity.keys.len());
    let required = positional.saturating_sub(arity.optional);
    let mut out = Vec::with_capacity(arity.optional + arity.keys.len());
    let mut slot = param_offset + required;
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

fn function_slot(id: FuncId, binding_id: BindingId, name: String) -> SsaFunction {
    SsaFunction {
        id,
        binding_id,
        name,
        params: Vec::new(),
        param_names: Vec::new(),
        ret_ty: Type::Unit,
        effects: EffectSet::PURE,
        entry_conv: EntryConvention::TypedNative,
        blocks: Vec::new(),
        next_value: 0,
        is_exported: false,
        is_closure_fn: false,
        optional_payload_params: Vec::new(),
        vectorizable_loops: Vec::new(),
        vector_idioms: Vec::new(),
    }
}

struct LowerCtx<'a> {
    functions: &'a mut Vec<SsaFunction>,
    binding_to_func: &'a HashMap<BindingId, FuncId>,
    type_to_desc: &'a HashMap<flisp_ir::TypeId, DescId>,
    type_defs: &'a [flisp_ir::TypeDef],
    syms: &'a SymbolInterner,
    lifted_counter: u32,
}

impl<'a> LowerCtx<'a> {
    fn alloc_lifted_func(&mut self, prefix: &str) -> (FuncId, String) {
        let fid = FuncId(self.functions.len() as u32);
        let id = self.lifted_counter;
        self.lifted_counter += 1;
        let name = format!("__{prefix}_{id}");
        self.functions.push(function_slot(fid, BindingId(0), name.clone()));
        (fid, name)
    }
}

struct LoopTarget {
    header: BlockId,
    param_count: usize,
}

struct FnBuilder {
    func: SsaFunction,
    cur_bb: BlockId,
    env: HashMap<BindingId, ValueId>,
    val_types: HashMap<ValueId, Type>,
    loops: HashMap<BindingId, LoopTarget>,
    /// Forward/sibling-referenced non-`Fn` `letrec` bindings boxed in `(val_cell, init_flag_cell)`.
    letrec_cells: HashMap<BindingId, (Type, ValueId)>,
}

impl FnBuilder {
    #[allow(clippy::too_many_arguments)]
    fn new(
        id: FuncId,
        binding_id: BindingId,
        name: String,
        ret_ty: Type,
        effects: EffectSet,
        entry_conv: EntryConvention,
        is_exported: bool,
        is_closure_fn: bool,
    ) -> Self {
        let entry_bb = BasicBlock {
            id: BlockId(0),
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Unreachable,
        };
        Self {
            func: SsaFunction {
                id,
                binding_id,
                name,
                params: Vec::new(),
                param_names: Vec::new(),
                ret_ty,
                effects,
                entry_conv,
                blocks: vec![entry_bb],
                next_value: 0,
                is_exported,
                is_closure_fn,
                optional_payload_params: Vec::new(),
                vectorizable_loops: Vec::new(),
                vector_idioms: Vec::new(),
            },
            cur_bb: BlockId(0),
            env: HashMap::new(),
            val_types: HashMap::new(),
            loops: HashMap::new(),
            letrec_cells: HashMap::new(),
        }
    }

    fn fresh_value(&mut self) -> ValueId {
        self.func.fresh_value()
    }

    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.func.blocks.len() as u32);
        self.func.blocks.push(BasicBlock {
            id,
            params: Vec::new(),
            insts: Vec::new(),
            term: Terminator::Unreachable,
        });
        id
    }

    fn is_terminated(&self) -> bool {
        let block = self.func.block(self.cur_bb);
        !matches!(block.term, Terminator::Unreachable)
            || block.insts.last().is_some_and(|inst| inst.ty == Type::Never)
    }

    fn terminate(&mut self, term: Terminator) {
        self.func.block_mut(self.cur_bb).term = term;
    }

    fn emit(&mut self, ty: Type, op: InstOp, effect: EffectSet, origin: OriginId) -> ValueId {
        let v = self.fresh_value();
        self.val_types.insert(v, ty.clone());
        self.func.block_mut(self.cur_bb).insts.push(SsaInst {
            result: v,
            ty,
            op,
            effect,
            origin,
        });
        v
    }

    fn emit_checked_letrec_cell_get(
        &mut self,
        val_cell: ValueId,
        init_cell: ValueId,
        elem_ty: &Type,
        origin: OriginId,
    ) -> ValueId {
        let is_init = self.emit(
            Type::Bool,
            InstOp::Intrinsic { op: Intrinsic::CellGet, args: vec![init_cell] },
            EffectSet::READ,
            origin,
        );
        let ok_bb = self.new_block();
        let fail_bb = self.new_block();
        self.terminate(Terminator::Branch {
            cond: is_init,
            then_bb: ok_bb,
            then_args: Vec::new(),
            else_bb: fail_bb,
            else_args: Vec::new(),
        });
        self.cur_bb = fail_bb;
        let msg = self.emit(
            Type::String,
            InstOp::Const(SsaConst::String(
                "UninitializedBindingError: letrec binding referenced before initialization".into(),
            )),
            EffectSet::PURE,
            origin,
        );
        let boxed = self.emit(
            Type::Any,
            InstOp::Box { value: msg, desc_id: DescId(0) },
            EffectSet::ALLOC,
            origin,
        );
        self.terminate(Terminator::Raise(boxed));
        self.cur_bb = ok_bb;
        self.emit(
            elem_ty.clone(),
            InstOp::Intrinsic { op: Intrinsic::CellGet, args: vec![val_cell] },
            EffectSet::READ,
            origin,
        )
    }

    /// Lambda-lift a body expression + parameter list into a standalone native closure function
    /// (`is_closure_fn = true`, param #0 = `env_ptr`).
    #[allow(clippy::too_many_arguments)]
    fn lift_closure(
        &mut self,
        prefix: &str,
        fn_ty: Option<&Type>,
        params: &[TypedParam],
        ret_ty: &Type,
        effects: EffectSet,
        body: &TypedExpr,
        origin: OriginId,
        ctx: &mut LowerCtx<'_>,
    ) -> (FuncId, Vec<(BindingId, ValueId)>) {
        // Collect free variables in `body` that exist in the enclosing lexical `self.env`
        let mut bound: HashSet<BindingId> = HashSet::new();
        for p in params {
            bound.insert(p.id);
        }
        let mut free_ordered: Vec<BindingId> = Vec::new();
        let mut free_seen: HashSet<BindingId> = HashSet::new();
        collect_free_bindings(body, &mut bound, &self.env, &mut free_ordered, &mut free_seen);

        // Pair each captured `letrec_cell` binding with its companion `init_flag` cell.
        let mut captures: Vec<(Option<BindingId>, ValueId, Type)> = Vec::new();
        let mut captured_cell_flags: Vec<(BindingId, Type, usize)> = Vec::new();
        for &bid in &free_ordered {
            let Some(&v) = self.env.get(&bid) else { continue };
            let ty = self.val_types.get(&v).cloned().unwrap_or(Type::Any);
            captures.push((Some(bid), v, ty));
            if let Some((elem_ty, init_cell)) = self.letrec_cells.get(&bid) {
                let flag_idx = captures.len();
                captures.push((None, *init_cell, Type::Cell(Box::new(Type::Bool))));
                captured_cell_flags.push((bid, elem_ty.clone(), flag_idx));
            }
        }
        let child_effects = if captured_cell_flags.is_empty() {
            effects
        } else {
            effects.union(EffectSet::RAISE).union(EffectSet::ALLOC)
        };

        let (lifted_fid, lifted_name) = ctx.alloc_lifted_func(prefix);
        let mut child = FnBuilder::new(
            lifted_fid,
            BindingId(0),
            lifted_name,
            ret_ty.clone(),
            child_effects,
            choose_entry_conv(child_effects),
            false,
            true,
        );

        // Param #0 is the closure `env_ptr`
        let env_ptr = child.fresh_value();
        child.func.params.push((env_ptr, Type::Any));
        child.func.param_names.push("__env".into());
        child.val_types.insert(env_ptr, Type::Any);

        if let Some(fn_ty) = fn_ty {
            child.func.optional_payload_params = optional_payload_indices_from_fn_ty(fn_ty, 1);
        }
        for p in params {
            let pv = child.fresh_value();
            child.func.params.push((pv, p.ty.clone()));
            child.func.param_names.push(ctx.syms.resolve(p.name).to_owned());
            child.env.insert(p.id, pv);
            child.val_types.insert(pv, p.ty.clone());
        }

        // Load each captured variable from `env_ptr` at entry
        let mut loaded_caps: Vec<ValueId> = Vec::with_capacity(captures.len());
        for (idx, (opt_bid, _, ty)) in captures.iter().enumerate() {
            let cv = child.emit(
                ty.clone(),
                InstOp::LoadCapture {
                    env_ptr,
                    index: idx as u32,
                },
                EffectSet::READ,
                origin,
            );
            if let Some(bid) = opt_bid {
                child.env.insert(*bid, cv);
            }
            loaded_caps.push(cv);
        }
        for (bid, elem_ty, flag_idx) in captured_cell_flags {
            child.letrec_cells.insert(bid, (elem_ty, loaded_caps[flag_idx]));
        }

        let res = child.lower_expr(body, true, ctx);
        if !child.is_terminated() {
            child.terminate(Terminator::Return(res));
        }
        ctx.functions[lifted_fid.0 as usize] = child.func;

        let cap_pairs = captures
            .into_iter()
            .map(|(opt_b, v, _)| (opt_b.unwrap_or(BindingId(0)), v))
            .collect();
        (lifted_fid, cap_pairs)
    }

    fn lift_control_closure(
        &mut self, prefix: &str, params: &[TypedParam], result: &Type, body: &TypedExpr,
        ctx: &mut LowerCtx<'_>,
    ) -> ValueId {
        let (func, captures) = self.lift_closure(prefix, None, params, result, body.effects, body, body.origin, ctx);
        // This is a native function reference, not a dynamically boxed Any.
        // Preserve the entry contract on the SSA value just like a source `fn`.
        self.emit(
            Type::Fn {
                params: params.iter().map(|param| param.ty.clone()).collect(),
                arity: FnArity::default(),
                rest: None,
                ret: Box::new(result.clone()),
                effects: EffectRow::concrete(body.effects),
            },
            InstOp::MakeClosure { func, captures: captures.into_iter().map(|(_, value)| value).collect() },
            EffectSet::ALLOC,
            body.origin,
        )
    }

    fn lower_expr(&mut self, expr: &TypedExpr, in_tail: bool, ctx: &mut LowerCtx<'_>) -> ValueId {
        let origin = expr.origin;
        match &expr.kind {
            TypedExprKind::Lit(lit) => {
                let c = match lit {
                    TypedLiteral::Unit => SsaConst::Unit,
                    TypedLiteral::Absent => match &expr.ty {
                        Type::Unit => SsaConst::Unit,
                        Type::Bool => SsaConst::Bool(false),
                        Type::Int(w) if w.is_signed() => SsaConst::Int(0, *w),
                        Type::Int(w) => SsaConst::UInt(0, *w),
                        Type::Float(w) => SsaConst::Float(0.0, *w),
                        _ => SsaConst::NullRef,
                    },
                    TypedLiteral::Bool(b) => SsaConst::Bool(*b),
                    TypedLiteral::Char(c) => SsaConst::Char(*c),
                    TypedLiteral::Int(v, w) => SsaConst::Int(*v as i64, *w),
                    TypedLiteral::UInt(v, w) => SsaConst::UInt(*v, *w),
                    TypedLiteral::Float(v, w) => SsaConst::Float(*v, *w),
                    TypedLiteral::BigInt(b) => SsaConst::BigInt(b.clone()),
                    TypedLiteral::String(s) => SsaConst::String(s.to_string()),
                    TypedLiteral::Symbol(s) => SsaConst::Symbol(*s),
                    TypedLiteral::Datum(d) => SsaConst::Datum(d.clone()),
                    TypedLiteral::Syntax(s) => SsaConst::Syntax(s.clone()),
                };
                let eff = match c {
                    SsaConst::String(_) | SsaConst::BigInt(_) | SsaConst::Datum(_) | SsaConst::Syntax(_) => {
                        EffectSet::ALLOC
                    }
                    _ => EffectSet::PURE,
                };
                self.emit(expr.ty.clone(), InstOp::Const(c), eff, origin)
            }
            TypedExprKind::Var { id, .. } => {
                if let Some(&v) = self.env.get(id) {
                    if let Some((elem_ty, init_cell)) = self.letrec_cells.get(id).cloned() {
                        self.emit_checked_letrec_cell_get(v, init_cell, &elem_ty, origin)
                    } else {
                        v
                    }
                } else if let Some(&fid) = ctx.binding_to_func.get(id) {
                    self.emit(
                        expr.ty.clone(),
                        InstOp::Const(SsaConst::FuncRef(fid)),
                        EffectSet::PURE,
                        origin,
                    )
                } else {
                    self.emit(
                        expr.ty.clone(),
                        InstOp::LoadGlobal(*id),
                        EffectSet::READ,
                        origin,
                    )
                }
            }
            TypedExprKind::Fn {
                params,
                ret_ty,
                effect_row,
                body,
                ..
            } => {
                let (lifted_fid, cap_pairs) = self.lift_closure(
                    "closure",
                    Some(&expr.ty),
                    params,
                    ret_ty,
                    effect_row.upper_bound(),
                    body,
                    origin,
                    ctx,
                );
                let cap_vals: Vec<ValueId> = cap_pairs.into_iter().map(|(_, v)| v).collect();
                self.emit(
                    expr.ty.clone(),
                    InstOp::MakeClosure {
                        func: lifted_fid,
                        captures: cap_vals,
                    },
                    EffectSet::ALLOC,
                    origin,
                )
            }
            TypedExprKind::Begin(xs) => {
                let mut last = self.emit(
                    Type::Unit,
                    InstOp::Const(SsaConst::Unit),
                    EffectSet::PURE,
                    origin,
                );
                for (i, x) in xs.iter().enumerate() {
                    let is_last = i + 1 == xs.len();
                    last = self.lower_expr(x, in_tail && is_last, ctx);
                    if self.is_terminated() {
                        break;
                    }
                }
                last
            }
            TypedExprKind::Let { id, init, body, .. } => {
                let v = self.lower_expr(init, false, ctx);
                if self.is_terminated() {
                    return v;
                }
                self.env.insert(*id, v);
                self.lower_expr(body, in_tail, ctx)
            }
            // Lower tail-recursive single-binding `letrec` (including `loop`/`recur`!) into an SSA CFG loop!
            TypedExprKind::LetRec { bindings, body } => {
                if bindings.len() == 1 {
                    let (fn_bid, _, _, ref fn_init) = bindings[0];
                    if let (
                        TypedExprKind::Fn {
                            params,
                            body: fn_body,
                            ..
                        },
                        TypedExprKind::App { callee, args },
                    ) = (&fn_init.kind, &body.kind)
                    {
                        if matches!(callee.kind, TypedExprKind::Var { id, .. } if id == fn_bid)
                            && args.len() == params.len()
                            && is_self_tail_only(fn_bid, fn_body)
                        {
                            let mut init_vals = Vec::with_capacity(args.len());
                            for a in args {
                                let v = self.lower_expr(a, false, ctx);
                                if self.is_terminated() {
                                    return v;
                                }
                                init_vals.push(v);
                            }
                            let header = self.new_block();
                            let mut param_vals = Vec::with_capacity(params.len());
                            for p in params {
                                let pv = self.fresh_value();
                                self.func.block_mut(header).params.push((pv, p.ty.clone()));
                                self.val_types.insert(pv, p.ty.clone());
                                param_vals.push((p.id, pv));
                            }
                            self.terminate(Terminator::Jump {
                                target: header,
                                args: init_vals,
                            });
                            self.cur_bb = header;
                            for (pid, pv) in param_vals {
                                self.env.insert(pid, pv);
                            }
                            self.loops.insert(
                                fn_bid,
                                LoopTarget {
                                    header,
                                    param_count: params.len(),
                                },
                            );
                            let res = self.lower_expr(fn_body, in_tail, ctx);
                            self.loops.remove(&fn_bid);
                            return res;
                        }
                    }
                }

                // General recursive / mutually-recursive `letrec` closures!
                // Any non-`Fn` binding referenced by ANY `Fn` sibling or by an earlier/same
                // non-`Fn` initializer is boxed in a `(val_cell, init_flag_cell)` pair
                // (Waddell-Sarkar-Dybvig). That guarantees:
                // 1. Closures (including closures created dynamically by sibling `Fn` calls)
                //    always observe the real value once initialized — never a stale `NullRef`.
                // 2. Any premature read via a closure call raises a catchable
                //    `UninitializedBindingError` across Hosted, Native, AArch64, and WasmGC.
                let mut boxed_non_fn: HashSet<BindingId> = HashSet::new();
                let non_fn_bids: Vec<(usize, BindingId)> = bindings
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, _, _, init))| !matches!(init.kind, TypedExprKind::Fn { .. }))
                    .map(|(i, (bid, _, _, _))| (i, *bid))
                    .collect();
                if !non_fn_bids.is_empty() {
                    let probe_env: HashMap<BindingId, ValueId> = non_fn_bids
                        .iter()
                        .map(|&(_, b)| (b, ValueId(0)))
                        .collect();
                    for (i, (_, _, _, init)) in bindings.iter().enumerate() {
                        let is_fn = matches!(init.kind, TypedExprKind::Fn { .. });
                        let mut bound = HashSet::new();
                        let mut refs = Vec::new();
                        let mut seen = HashSet::new();
                        collect_free_bindings(init, &mut bound, &probe_env, &mut refs, &mut seen);
                        for rb in refs {
                            if is_fn || non_fn_bids.iter().any(|&(j, b)| b == rb && j >= i) {
                                boxed_non_fn.insert(rb);
                            }
                        }
                    }
                }
                let rec_bids: HashSet<BindingId> = bindings.iter().map(|(b, _, _, _)| *b).collect();
                let mut cell_slots: HashMap<BindingId, (ValueId, ValueId)> = HashMap::new();
                for (bid, _, ty, _) in bindings {
                    if boxed_non_fn.contains(bid) {
                        let init_c = match ty {
                            Type::Unit => SsaConst::Unit,
                            Type::Bool => SsaConst::Bool(false),
                            Type::Char => SsaConst::Char('\0'),
                            Type::Int(w) if w.is_signed() => SsaConst::Int(0, *w),
                            Type::Int(w) => SsaConst::UInt(0, *w),
                            Type::Float(w) => SsaConst::Float(0.0, *w),
                            _ => SsaConst::NullRef,
                        };
                        let ph = self.emit(ty.clone(), InstOp::Const(init_c), EffectSet::PURE, origin);
                        let cell_v = self.emit(
                            Type::Cell(Box::new(ty.clone())),
                            InstOp::Intrinsic { op: Intrinsic::CellNew, args: vec![ph] },
                            EffectSet::ALLOC,
                            origin,
                        );
                        let false_v = self.emit(
                            Type::Bool,
                            InstOp::Const(SsaConst::Bool(false)),
                            EffectSet::PURE,
                            origin,
                        );
                        let init_cell = self.emit(
                            Type::Cell(Box::new(Type::Bool)),
                            InstOp::Intrinsic { op: Intrinsic::CellNew, args: vec![false_v] },
                            EffectSet::ALLOC,
                            origin,
                        );
                        self.env.insert(*bid, cell_v);
                        self.letrec_cells.insert(*bid, (ty.clone(), init_cell));
                        cell_slots.insert(*bid, (cell_v, init_cell));
                    } else {
                        let placeholder = self.emit(
                            ty.clone(),
                            InstOp::Const(SsaConst::NullRef),
                            EffectSet::PURE,
                            origin,
                        );
                        self.env.insert(*bid, placeholder);
                    }
                }

                // 2a. Lift and allocate all `Fn` closures first so sibling non-`Fn` initializers can reference them.
                let mut patches: Vec<(ValueId, u32, BindingId)> = Vec::new();
                let mut created: Vec<(BindingId, ValueId)> = Vec::new();
                for (bid, _, ty, init) in bindings {
                    if let TypedExprKind::Fn {
                        params,
                        ret_ty,
                        effect_row,
                        body: fn_body,
                        ..
                    } = &init.kind
                    {
                        let (lifted_fid, cap_pairs) = self.lift_closure(
                            "letrec",
                            Some(&init.ty),
                            params,
                            ret_ty,
                            effect_row.upper_bound(),
                            fn_body,
                            init.origin,
                            ctx,
                        );
                        let cap_vals = cap_pairs.iter().map(|(_, value)| *value).collect();
                        let cl_val = self.emit(
                            ty.clone(),
                            InstOp::MakeClosure {
                                func: lifted_fid,
                                captures: cap_vals,
                            },
                            EffectSet::ALLOC,
                            init.origin,
                        );
                        for (idx, (cb, _)) in cap_pairs.iter().enumerate() {
                            if rec_bids.contains(cb) && !boxed_non_fn.contains(cb) {
                                patches.push((cl_val, idx as u32, *cb));
                            }
                        }
                        created.push((*bid, cl_val));
                    }
                }
                let fn_bids: HashSet<BindingId> = created.iter().map(|(b, _)| *b).collect();
                for (bid, val) in &created {
                    self.env.insert(*bid, *val);
                }
                // Patch Fn->Fn captures before evaluating non-Fn initializers so calling a sibling Fn works!
                let mut deferred_by_target: HashMap<BindingId, Vec<(ValueId, u32)>> = HashMap::new();
                for (cl_val, idx, target_bid) in patches {
                    if fn_bids.contains(&target_bid) {
                        if let Some(&real_val) = self.env.get(&target_bid) {
                            self.emit(
                                Type::Unit,
                                InstOp::PatchClosureCapture {
                                    closure: cl_val,
                                    index: idx,
                                    value: real_val,
                                },
                                EffectSet::WRITE,
                                origin,
                            );
                        }
                    } else {
                        deferred_by_target.entry(target_bid).or_default().push((cl_val, idx));
                    }
                }
                // 2b. Evaluate non-`Fn` bindings and write their cells + init flags immediately.
                for (bid, _, _, init) in bindings {
                    if !matches!(init.kind, TypedExprKind::Fn { .. }) {
                        let v = self.lower_expr(init, false, ctx);
                        if self.is_terminated() {
                            for b in &boxed_non_fn {
                                self.letrec_cells.remove(b);
                            }
                            return v;
                        }
                        if let Some(&(cell_v, init_cell)) = cell_slots.get(bid) {
                            self.emit(
                                Type::Unit,
                                InstOp::Intrinsic { op: Intrinsic::CellSet, args: vec![cell_v, v] },
                                EffectSet::WRITE,
                                origin,
                            );
                            let true_v = self.emit(
                                Type::Bool,
                                InstOp::Const(SsaConst::Bool(true)),
                                EffectSet::PURE,
                                origin,
                            );
                            self.emit(
                                Type::Unit,
                                InstOp::Intrinsic { op: Intrinsic::CellSet, args: vec![init_cell, true_v] },
                                EffectSet::WRITE,
                                origin,
                            );
                        } else {
                            self.env.insert(*bid, v);
                            if let Some(target_patches) = deferred_by_target.remove(bid) {
                                for (cl_val, idx) in target_patches {
                                    self.emit(
                                        Type::Unit,
                                        InstOp::PatchClosureCapture {
                                            closure: cl_val,
                                            index: idx,
                                            value: v,
                                        },
                                        EffectSet::WRITE,
                                        origin,
                                    );
                                }
                            }
                        }
                    }
                }
                let res = self.lower_expr(body, in_tail, ctx);
                for b in &boxed_non_fn {
                    self.letrec_cells.remove(b);
                }
                res
            }
            TypedExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cv = self.lower_expr(cond, false, ctx);
                if self.is_terminated() {
                    return cv;
                }
                let then_bb = self.new_block();
                let else_bb = self.new_block();
                let merge_bb = self.new_block();
                let merge_val = self.fresh_value();
                self.func
                    .block_mut(merge_bb)
                    .params
                    .push((merge_val, expr.ty.clone()));
                self.val_types.insert(merge_val, expr.ty.clone());

                self.terminate(Terminator::Branch {
                    cond: cv,
                    then_bb,
                    then_args: vec![],
                    else_bb,
                    else_args: vec![],
                });

                self.cur_bb = then_bb;
                let tv = self.lower_expr(then_branch, in_tail, ctx);
                if !self.is_terminated() {
                    if in_tail && expr.is_tail {
                        self.terminate(Terminator::Return(tv));
                    } else {
                        self.terminate(Terminator::Jump {
                            target: merge_bb,
                            args: vec![tv],
                        });
                    }
                }

                self.cur_bb = else_bb;
                let ev = self.lower_expr(else_branch, in_tail, ctx);
                if !self.is_terminated() {
                    if in_tail && expr.is_tail {
                        self.terminate(Terminator::Return(ev));
                    } else {
                        self.terminate(Terminator::Jump {
                            target: merge_bb,
                            args: vec![ev],
                        });
                    }
                }

                self.cur_bb = merge_bb;
                merge_val
            }
            TypedExprKind::App { callee, args } => {
                // Loop back-edge (`recur`) -> direct CFG Jump to loop header!
                if let TypedExprKind::Var { id, .. } = callee.kind {
                    if let Some(lt) = self.loops.get(&id) {
                        if lt.param_count == args.len() {
                            let target = lt.header;
                            let mut arg_vals = Vec::with_capacity(args.len());
                            for a in args {
                                let v = self.lower_expr(a, false, ctx);
                                if self.is_terminated() {
                                    return v;
                                }
                                arg_vals.push(v);
                            }
                            if !self.is_terminated() {
                                self.terminate(Terminator::Jump {
                                    target,
                                    args: arg_vals,
                                });
                            }
                            return self.fresh_value();
                        }
                    }
                }

                let direct = match callee.kind {
                    TypedExprKind::Var { id, .. } => ctx.binding_to_func.get(&id).copied(),
                    _ => None,
                };
                let indirect = if direct.is_none() {
                    let value = self.lower_expr(callee, false, ctx);
                    if self.is_terminated() { return value; }
                    Some(value)
                } else {
                    None
                };
                let mut arg_vals = Vec::with_capacity(args.len());
                for arg in args {
                    let value = self.lower_expr(arg, false, ctx);
                    if self.is_terminated() { return value; }
                    arg_vals.push(value);
                }
                let tail = in_tail && expr.is_tail;
                let call = if let Some(func) = direct {
                    if tail {
                        self.terminate(Terminator::TailCallDirect { func, args: arg_vals, origin });
                        return self.fresh_value();
                    }
                    InstOp::CallDirect { func, args: arg_vals }
                } else {
                    let callee = indirect.expect("evaluated indirect callee");
                    if tail {
                        self.terminate(Terminator::TailCallIndirect { callee, args: arg_vals, origin });
                        return self.fresh_value();
                    }
                    InstOp::CallIndirect { callee, args: arg_vals }
                };
                self.emit(expr.ty.clone(), call, expr.effects, origin)
            }
            TypedExprKind::Intrinsic { op, args, .. } => {
                if *op == Intrinsic::Box && args.len() == 1 {
                    let vv = self.lower_expr(&args[0], false, ctx);
                    if self.is_terminated() || matches!(args[0].ty, Type::Any | Type::Never) {
                        return vv;
                    }
                    return self.emit(
                        Type::Any,
                        InstOp::Box {
                            value: vv,
                            desc_id: DescId(0),
                        },
                        EffectSet::ALLOC,
                        origin,
                    );
                }
                let mut arg_vals = Vec::with_capacity(args.len());
                for arg in args {
                    let value = self.lower_expr(arg, false, ctx);
                    if self.is_terminated() || arg.ty == Type::Never {
                        return value;
                    }
                    arg_vals.push(value);
                }
                match op {
                    Intrinsic::MakeArray => {
                        let Type::Array { len, .. } = expr.ty else {
                            unreachable!("make-array requires a checked Array type");
                        };
                        let len = self.emit(
                            Type::Int(IntWidth::USize),
                            InstOp::Const(SsaConst::UInt(len, IntWidth::USize)),
                            EffectSet::PURE,
                            origin,
                        );
                        self.emit(
                            expr.ty.clone(),
                            InstOp::Intrinsic {
                                op: Intrinsic::BufNew,
                                args: vec![len, arg_vals[0]],
                            },
                            op.effect(),
                            origin,
                        )
                    }
                    Intrinsic::ArrayLength => {
                        let Type::Array { len, .. } = args[0].ty else {
                            unreachable!("array-length requires a checked Array type");
                        };
                        self.emit(
                            Type::Int(IntWidth::USize),
                            InstOp::Const(SsaConst::UInt(len, IntWidth::USize)),
                            EffectSet::PURE,
                            origin,
                        )
                    }
                    Intrinsic::SliceLen
                    | Intrinsic::BufLen
                    | Intrinsic::FrozenLen
                    | Intrinsic::ScratchLen
                        if arg_vals.len() == 1 =>
                    {
                        self.emit(
                            Type::Int(IntWidth::USize),
                            InstOp::SliceLen(arg_vals[0]),
                            EffectSet::PURE,
                            origin,
                        )
                    }
                    Intrinsic::SliceRef
                    | Intrinsic::BufRef
                    | Intrinsic::FrozenRef
                    | Intrinsic::ScratchRef
                    | Intrinsic::ArrayRef
                        if arg_vals.len() == 2 =>
                    {
                        self.emit(
                            expr.ty.clone(),
                            InstOp::CheckedLoad {
                                slice: arg_vals[0],
                                index: arg_vals[1],
                                elem_ty: expr.ty.clone(),
                            },
                            EffectSet::READ.union(EffectSet::RAISE),
                            origin,
                        )
                    }
                    Intrinsic::SliceSet | Intrinsic::BufSet | Intrinsic::ScratchSet | Intrinsic::ArraySet
                        if arg_vals.len() == 3 =>
                    {
                        let elem_ty = if let Type::Array { elem, .. } = &args[0].ty {
                            (**elem).clone()
                        } else {
                            args[2].ty.clone()
                        };
                        self.emit(
                            Type::Unit,
                            InstOp::CheckedStore {
                                slice: arg_vals[0],
                                index: arg_vals[1],
                                value: arg_vals[2],
                                elem_ty,
                            },
                            EffectSet::WRITE.union(EffectSet::RAISE),
                            origin,
                        )
                    }
                    Intrinsic::BufClear => {
                        let Type::Buffer(elem) = &args[0].ty else {
                            unreachable!("buffer-clear! requires a checked Buffer argument");
                        };
                        let value = self.emit(
                            Type::Unit,
                            InstOp::Const(SsaConst::Unit),
                            EffectSet::PURE,
                            origin,
                        );
                        self.emit(
                            Type::Unit,
                            InstOp::CheckedStore {
                                slice: arg_vals[0],
                                index: arg_vals[1],
                                value,
                                elem_ty: (**elem).clone(),
                            },
                            op.effect(),
                            origin,
                        )
                    }
                    Intrinsic::BufAsReadSlice if matches!(args[0].ty, Type::FrozenBuffer(_)) => self.emit(
                        expr.ty.clone(),
                        InstOp::Intrinsic { op: Intrinsic::FrozenAsReadSlice, args: arg_vals },
                        Intrinsic::FrozenAsReadSlice.effect(),
                        origin,
                    ),
                    _ => self.emit(
                        expr.ty.clone(),
                        InstOp::Intrinsic {
                            op: *op,
                            args: arg_vals,
                        },
                        op.effect(),
                        origin,
                    ),
                }
            }
            TypedExprKind::MakeRecord {
                type_id, fields, ..
            } => {
                let mut fvals = Vec::with_capacity(fields.len());
                for f in fields {
                    let v = self.lower_expr(f, false, ctx);
                    if self.is_terminated() {
                        return v;
                    }
                    fvals.push(v);
                }
                let desc_id = ctx.type_to_desc[type_id];
                self.emit(
                    expr.ty.clone(),
                    InstOp::AllocRecord {
                        type_id: *type_id,
                        desc_id,
                        fields: fvals,
                    },
                    EffectSet::ALLOC,
                    origin,
                )
            }
            TypedExprKind::FieldGet {
                target, field_idx, ..
            } => {
                let tv = self.lower_expr(target, false, ctx);
                if self.is_terminated() {
                    return tv;
                }
                self.emit(
                    expr.ty.clone(),
                    InstOp::LoadField {
                        obj: tv,
                        offset: (*field_idx as u32) * 8,
                        ty: expr.ty.clone(),
                    },
                    EffectSet::READ,
                    origin,
                )
            }
            TypedExprKind::FieldSet {
                target,
                field_idx,
                value,
                ..
            } => {
                let tv = self.lower_expr(target, false, ctx);
                if self.is_terminated() {
                    return tv;
                }
                let vv = self.lower_expr(value, false, ctx);
                if self.is_terminated() {
                    return vv;
                }
                let needs_wb = type_is_gc_heap_ref(&value.ty)
                    || matches!(value.ty, Type::Slice(_) | Type::ReadSlice(_) | Type::FrozenBuffer(_) | Type::BigInt);
                self.emit(
                    Type::Unit,
                    InstOp::StoreField {
                        obj: tv,
                        offset: (*field_idx as u32) * 8,
                        value: vv,
                        needs_write_barrier: needs_wb,
                    },
                    EffectSet::WRITE,
                    origin,
                )
            }
            TypedExprKind::MakeVariant {
                type_id,
                tag,
                fields,
                ..
            } => {
                let mut fvals = Vec::with_capacity(fields.len());
                for f in fields {
                    let v = self.lower_expr(f, false, ctx);
                    if self.is_terminated() {
                        return v;
                    }
                    fvals.push(v);
                }
                let desc_id = ctx.type_to_desc[type_id];
                self.emit(
                    expr.ty.clone(),
                    InstOp::AllocSum {
                        type_id: *type_id,
                        desc_id,
                        tag: *tag,
                        fields: fvals,
                    },
                    EffectSet::ALLOC,
                    origin,
                )
            }
            TypedExprKind::Match { scrutinee, arms } => {
                matching::lower(self, expr, scrutinee, arms, in_tail, ctx)
            }
            TypedExprKind::Raise(v) => {
                let vv = self.lower_expr(v, false, ctx);
                if self.is_terminated() {
                    return vv;
                }
                let boxed = if matches!(v.ty, Type::Any) {
                    vv
                } else {
                    self.emit(
                        Type::Any,
                        InstOp::Box {
                            value: vv,
                            desc_id: DescId(0),
                        },
                        EffectSet::ALLOC,
                        origin,
                    )
                };
                self.terminate(Terminator::Raise(boxed));
                self.fresh_value()
            }
            TypedExprKind::Try {
                body,
                err_id,
                err_name,
                err_ty,
                handler,
            } => {
                let body_cl = self.lift_control_closure("try_body", &[], &expr.ty, body, ctx);
                let err_param = TypedParam {
                    id: *err_id,
                    name: *err_name,
                    ty: err_ty.clone(),
                    span: handler.span,
                };
                let h_cl = self.lift_control_closure("try_handler", &[err_param], &expr.ty, handler, ctx);
                self.emit(
                    expr.ty.clone(),
                    InstOp::TryCatch {
                        body_closure: body_cl,
                        handler_closure: h_cl,
                        error_type: err_ty.clone(),
                    },
                    expr.effects.union(EffectSet::ALLOC),
                    origin,
                )
            }
            TypedExprKind::WithDelimiter { body } => {
                let body_cl = self.lift_control_closure("delim_body", &[], &expr.ty, body, ctx);
                self.emit(
                    expr.ty.clone(),
                    InstOp::WithDelimiter {
                        body_closure: body_cl,
                    },
                    expr.effects.union(EffectSet::CAPTURE),
                    origin,
                )
            }
            TypedExprKind::CallCC { func } => {
                let recv = self.lower_expr(func, false, ctx);
                if self.is_terminated() {
                    return recv;
                }
                self.emit(
                    expr.ty.clone(),
                    InstOp::CallCC {
                        receiver_closure: recv,
                    },
                    expr.effects.union(EffectSet::CAPTURE),
                    origin,
                )
            }
            TypedExprKind::WithExtent {
                enter,
                body,
                exit,
                protected,
            } => {
                let en = self.lower_expr(enter, false, ctx);
                if self.is_terminated() {
                    return en;
                }
                let bo = self.lower_expr(body, false, ctx);
                if self.is_terminated() {
                    return bo;
                }
                let ex = self.lower_expr(exit, false, ctx);
                if self.is_terminated() {
                    return ex;
                }
                self.emit(
                    Type::Unit,
                    InstOp::PushExtent {
                        enter: en,
                        exit: ex,
                        protected: *protected,
                    },
                    EffectSet::TOP,
                    origin,
                );
                // Body runs DIRECTLY on the native stack so `call/cc` captures the return address right before `PopExtent`!
                let res = self.emit(
                    expr.ty.clone(),
                    InstOp::CallIndirect {
                        callee: bo,
                        args: vec![],
                    },
                    body.effects.union(EffectSet::TOP),
                    origin,
                );
                self.emit(Type::Unit, InstOp::PopExtent, EffectSet::TOP, origin);
                res
            }
            TypedExprKind::WithScratch {
                buf_id,
                elem_ty,
                len,
                body,
                ..
            } => {
                let lv = self.lower_expr(len, false, ctx);
                if self.is_terminated() {
                    return lv;
                }
                let stride = native_element_stride(elem_ty);
                let buf = self.emit(
                    Type::ScratchSlice {
                        region: flisp_ir::RegionId(0),
                        elem: Box::new(elem_ty.clone()),
                    },
                    InstOp::EnterScratch {
                        elem_stride: stride,
                        len: lv,
                    },
                    EffectSet::ALLOC.union(EffectSet::RAISE),
                    origin,
                );
                self.env.insert(*buf_id, buf);
                let res = self.lower_expr(body, false, ctx);
                if !self.is_terminated() {
                    self.emit(Type::Unit, InstOp::ExitScratch, EffectSet::WRITE, origin);
                }
                res
            }
            TypedExprKind::WithTaskScope { scope_id, scope_name, body } => {
                let scope = self.emit(
                    Type::TaskScope,
                    InstOp::Intrinsic { op: Intrinsic::ScopeEnter, args: vec![] },
                    Intrinsic::ScopeEnter.effect(),
                    origin,
                );
                self.env.insert(*scope_id, scope);
                let result = if body.effects.contains(flisp_common::Effect::Raise) {
                    let body_cl = self.lift_control_closure("scope_body", &[], &expr.ty, body, ctx);
                    let exn_id = BindingId(0x7F00_0000 | (ctx.functions.len() as u32));
                    let exn_name = *scope_name;
                    let handler_expr = TypedExpr {
                        kind: TypedExprKind::Begin(vec![
                            TypedExpr {
                                kind: TypedExprKind::Intrinsic {
                                    op: Intrinsic::ScopeExitCancel,
                                    type_args: Vec::new(),
                                    args: vec![TypedExpr {
                                        kind: TypedExprKind::Var {
                                            id: *scope_id,
                                            name: *scope_name,
                                            type_args: Vec::new(),
                                        },
                                        ty: Type::TaskScope,
                                        effects: EffectSet::PURE,
                                        is_tail: false,
                                        span: body.span,
                                        origin,
                                    }],
                                },
                                ty: Type::Unit,
                                effects: Intrinsic::ScopeExitCancel.effect(),
                                is_tail: false,
                                span: body.span,
                                origin,
                            },
                            TypedExpr {
                                kind: TypedExprKind::Raise(Box::new(TypedExpr {
                                    kind: TypedExprKind::Var {
                                        id: exn_id,
                                        name: exn_name,
                                        type_args: Vec::new(),
                                    },
                                    ty: Type::Any,
                                    effects: EffectSet::PURE,
                                    is_tail: false,
                                    span: body.span,
                                    origin,
                                })),
                                ty: Type::Never,
                                effects: EffectSet::RAISE,
                                is_tail: false,
                                span: body.span,
                                origin,
                            },
                        ]),
                        ty: expr.ty.clone(),
                        effects: Intrinsic::ScopeExitCancel.effect().union(EffectSet::RAISE),
                        is_tail: false,
                        span: body.span,
                        origin,
                    };
                    let err_param = TypedParam {
                        id: exn_id,
                        name: exn_name,
                        ty: Type::Any,
                        span: body.span,
                    };
                    let h_cl = self.lift_control_closure(
                        "scope_cancel",
                        &[err_param],
                        &expr.ty,
                        &handler_expr,
                        ctx,
                    );
                    self.emit(
                        expr.ty.clone(),
                        InstOp::TryCatch {
                            body_closure: body_cl,
                            handler_closure: h_cl,
                            error_type: Type::Any,
                        },
                        expr.effects.union(EffectSet::ALLOC),
                        origin,
                    )
                } else {
                    self.lower_expr(body, false, ctx)
                };
                self.env.remove(scope_id);
                if !self.is_terminated() {
                    self.emit(
                        Type::Unit,
                        InstOp::Intrinsic { op: Intrinsic::ScopeExitNormal, args: vec![scope] },
                        Intrinsic::ScopeExitNormal.effect(),
                        origin,
                    );
                }
                result
            }
            TypedExprKind::Vau {
                syntax_params,
                env_param,
                ret_ty,
                body,
            } => {
                let mut params: Vec<TypedParam> = syntax_params
                    .iter()
                    .map(|(bid, sym)| TypedParam {
                        id: *bid,
                        name: *sym,
                        ty: Type::Syntax,
                        span: body.span,
                    })
                    .collect();
                params.push(TypedParam {
                    id: env_param.0,
                    name: env_param.1,
                    ty: Type::Environment,
                    span: body.span,
                });
                let (vau_fid, cap_pairs) = self.lift_closure(
                    "vau",
                    None,
                    &params,
                    ret_ty,
                    EffectSet::TOP,
                    body,
                    origin,
                    ctx,
                );
                self.emit(
                    Type::Operative,
                    InstOp::MakeVau {
                        func: vau_fid,
                        captures: cap_pairs.into_iter().map(|(_, v)| v).collect(),
                        syntax_param_count: syntax_params.len() as u32,
                    },
                    EffectSet::ALLOC,
                    origin,
                )
            }
            TypedExprKind::CaptureEnv { bindings } => {
                let mut entries = Vec::with_capacity(bindings.len());
                for binding in bindings {
                    let bid = &binding.lookup_id;
                    let ty = &binding.ty;
                    let v = if let Some(&lv) = self.env.get(bid) {
                        if let Some((elem_ty, init_cell)) = self.letrec_cells.get(bid).cloned() {
                            self.emit_checked_letrec_cell_get(lv, init_cell, &elem_ty, origin)
                        } else {
                            lv
                        }
                    } else if let Some(&fid) = ctx.binding_to_func.get(bid) {
                        self.emit(
                            ty.clone(),
                            InstOp::Const(SsaConst::FuncRef(fid)),
                            EffectSet::PURE,
                            origin,
                        )
                    } else {
                        self.emit(
                            ty.clone(),
                            InstOp::LoadGlobal(*bid),
                            EffectSet::READ,
                            origin,
                        )
                    };
                    entries.push((binding.source_id, binding.name, ty.clone(), v));
                }
                self.emit(
                    Type::Environment,
                    InstOp::CaptureEnv { entries },
                    EffectSet::ALLOC,
                    origin,
                )
            }
            TypedExprKind::Operate {
                operative,
                env,
                operands,
            } => {
                let opv = self.lower_expr(operative, false, ctx);
                if self.is_terminated() {
                    return opv;
                }
                let envv = self.lower_expr(env, false, ctx);
                if self.is_terminated() {
                    return envv;
                }
                self.emit(
                    expr.ty.clone(),
                    InstOp::Operate {
                        operative: opv,
                        env: envv,
                        operands: operands.clone(),
                    },
                    EffectSet::TOP,
                    origin,
                )
            }
            TypedExprKind::Expect { value, .. } => {
                let vv = self.lower_expr(value, false, ctx);
                if self.is_terminated() {
                    return vv;
                }
                self.emit(
                    expr.ty.clone(),
                    InstOp::Expect {
                        value: vv,
                        desc_id: DescId(0),
                    },
                    EffectSet::RAISE,
                    origin,
                )
            }
            TypedExprKind::TryCast { target_ty, value } => {
                let vv = self.lower_expr(value, false, ctx);
                if self.is_terminated() {
                    return vv;
                }
                self.emit(
                    expr.ty.clone(),
                    InstOp::TryCast {
                        value: vv,
                        target_ty: target_ty.clone(),
                    },
                    EffectSet::ALLOC,
                    origin,
                )
            }
        }
    }
}

fn collect_pattern_bindings(pat: &TypedPattern, bound: &mut HashSet<BindingId>) {
    match pat {
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
        TypedPattern::Bind(id) => {
            bound.insert(*id);
        }
        TypedPattern::Variant { fields, .. } => {
            for sub in fields {
                collect_pattern_bindings(sub, bound);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, sub) in fields {
                collect_pattern_bindings(sub, bound);
            }
        }
    }
}

fn collect_free_bindings(
    expr: &TypedExpr,
    bound: &mut HashSet<BindingId>,
    outer_env: &HashMap<BindingId, ValueId>,
    out: &mut Vec<BindingId>,
    seen: &mut HashSet<BindingId>,
) {
    match &expr.kind {
        TypedExprKind::Lit(_) => {}
        TypedExprKind::Var { id, .. } => {
            if !bound.contains(id) && outer_env.contains_key(id) && seen.insert(*id) {
                out.push(*id);
            }
        }
        TypedExprKind::Fn { params, body, .. } => {
            let mut inner = bound.clone();
            for p in params {
                inner.insert(p.id);
            }
            collect_free_bindings(body, &mut inner, outer_env, out, seen);
        }
        TypedExprKind::App { callee, args } => {
            collect_free_bindings(callee, bound, outer_env, out, seen);
            for a in args {
                collect_free_bindings(a, bound, outer_env, out, seen);
            }
        }
        TypedExprKind::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_free_bindings(cond, bound, outer_env, out, seen);
            collect_free_bindings(then_branch, bound, outer_env, out, seen);
            collect_free_bindings(else_branch, bound, outer_env, out, seen);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            collect_free_bindings(init, bound, outer_env, out, seen);
            let mut inner = bound.clone();
            inner.insert(*id);
            collect_free_bindings(body, &mut inner, outer_env, out, seen);
        }
        TypedExprKind::LetRec { bindings, body } => {
            let mut inner = bound.clone();
            for (bid, _, _, _) in bindings {
                inner.insert(*bid);
            }
            for (_, _, _, init) in bindings {
                collect_free_bindings(init, &mut inner, outer_env, out, seen);
            }
            collect_free_bindings(body, &mut inner, outer_env, out, seen);
        }
        TypedExprKind::Begin(xs) => {
            for x in xs {
                collect_free_bindings(x, bound, outer_env, out, seen);
            }
        }
        TypedExprKind::Intrinsic { args, .. } => {
            for a in args {
                collect_free_bindings(a, bound, outer_env, out, seen);
            }
        }
        TypedExprKind::MakeRecord { fields, .. } | TypedExprKind::MakeVariant { fields, .. } => {
            for f in fields {
                collect_free_bindings(f, bound, outer_env, out, seen);
            }
        }
        TypedExprKind::FieldGet { target, .. } => {
            collect_free_bindings(target, bound, outer_env, out, seen);
        }
        TypedExprKind::FieldSet { target, value, .. } => {
            collect_free_bindings(target, bound, outer_env, out, seen);
            collect_free_bindings(value, bound, outer_env, out, seen);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            collect_free_bindings(scrutinee, bound, outer_env, out, seen);
            for arm in arms {
                let mut inner = bound.clone();
                collect_pattern_bindings(&arm.pattern, &mut inner);
                if let Some(ref g) = arm.guard {
                    collect_free_bindings(g, &mut inner, outer_env, out, seen);
                }
                collect_free_bindings(&arm.body, &mut inner, outer_env, out, seen);
            }
        }
        TypedExprKind::Raise(v)
        | TypedExprKind::WithDelimiter { body: v }
        | TypedExprKind::CallCC { func: v }
        | TypedExprKind::Expect { value: v, .. }
        | TypedExprKind::TryCast { value: v, .. } => {
            collect_free_bindings(v, bound, outer_env, out, seen);
        }
        TypedExprKind::Try {
            body,
            err_id,
            handler,
            ..
        } => {
            collect_free_bindings(body, bound, outer_env, out, seen);
            let mut inner = bound.clone();
            inner.insert(*err_id);
            collect_free_bindings(handler, &mut inner, outer_env, out, seen);
        }
        TypedExprKind::WithExtent {
            enter, body, exit, ..
        } => {
            collect_free_bindings(enter, bound, outer_env, out, seen);
            collect_free_bindings(body, bound, outer_env, out, seen);
            collect_free_bindings(exit, bound, outer_env, out, seen);
        }
        TypedExprKind::WithScratch {
            buf_id, len, body, ..
        } => {
            collect_free_bindings(len, bound, outer_env, out, seen);
            let mut inner = bound.clone();
            inner.insert(*buf_id);
            collect_free_bindings(body, &mut inner, outer_env, out, seen);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            let mut inner = bound.clone();
            inner.insert(*scope_id);
            collect_free_bindings(body, &mut inner, outer_env, out, seen);
        }
        TypedExprKind::Vau {
            syntax_params,
            env_param,
            body,
            ..
        } => {
            let mut inner = bound.clone();
            for (bid, _) in syntax_params {
                inner.insert(*bid);
            }
            inner.insert(env_param.0);
            collect_free_bindings(body, &mut inner, outer_env, out, seen);
        }
        TypedExprKind::Operate { operative, env, .. } => {
            collect_free_bindings(operative, bound, outer_env, out, seen);
            collect_free_bindings(env, bound, outer_env, out, seen);
        }
        TypedExprKind::CaptureEnv { bindings } => {
            for binding in bindings {
                let bid = binding.lookup_id;
                if !bound.contains(&bid) && outer_env.contains_key(&bid) && seen.insert(bid) {
                    out.push(bid);
                }
            }
        }
    }
}

/// Returns true if all references to `fn_bid` inside `expr` are in tail-call operator position
/// (allowing nested `letrec`/`loop`, `fn`, `raise`, `try`, `with-scratch`, `with-task-scope`,
/// and other inner scopes that do not reference `fn_bid` in non-tail or closure-lifted position).
fn is_self_tail_only(fn_bid: BindingId, expr: &TypedExpr) -> bool {
    fn check(fn_bid: BindingId, e: &TypedExpr, tail: bool) -> bool {
        match &e.kind {
            TypedExprKind::Var { id, .. } => *id != fn_bid,
            TypedExprKind::Lit(_) => true,
            TypedExprKind::If {
                cond,
                then_branch,
                else_branch,
            } => {
                check(fn_bid, cond, false)
                    && check(fn_bid, then_branch, tail)
                    && check(fn_bid, else_branch, tail)
            }
            TypedExprKind::Let { id, init, body, .. } => {
                check(fn_bid, init, false) && (*id == fn_bid || check(fn_bid, body, tail))
            }
            TypedExprKind::LetRec { bindings, body } => {
                if bindings.iter().any(|(b, _, _, _)| *b == fn_bid) {
                    return true;
                }
                bindings.iter().all(|(_, _, _, init)| check(fn_bid, init, false))
                    && check(fn_bid, body, tail)
            }
            TypedExprKind::Begin(xs) => xs
                .iter()
                .enumerate()
                .all(|(i, x)| check(fn_bid, x, tail && i + 1 == xs.len())),
            TypedExprKind::App { callee, args } => {
                let args_ok = args.iter().all(|a| check(fn_bid, a, false));
                if matches!(callee.kind, TypedExprKind::Var { id, .. } if id == fn_bid) {
                    tail && args_ok
                } else {
                    check(fn_bid, callee, false) && args_ok
                }
            }
            TypedExprKind::Intrinsic { args, .. }
            | TypedExprKind::MakeRecord { fields: args, .. }
            | TypedExprKind::MakeVariant { fields: args, .. } => {
                args.iter().all(|a| check(fn_bid, a, false))
            }
            TypedExprKind::FieldGet { target, .. }
            | TypedExprKind::Expect { value: target, .. }
            | TypedExprKind::TryCast { value: target, .. }
            | TypedExprKind::Raise(target)
            | TypedExprKind::CallCC { func: target } => check(fn_bid, target, false),
            TypedExprKind::FieldSet { target, value, .. } => {
                check(fn_bid, target, false) && check(fn_bid, value, false)
            }
            TypedExprKind::Match { scrutinee, arms } => {
                check(fn_bid, scrutinee, false)
                    && arms.iter().all(|arm| {
                        let mut pat_bound = HashSet::new();
                        collect_pattern_bindings(&arm.pattern, &mut pat_bound);
                        pat_bound.contains(&fn_bid)
                            || (arm.guard.as_ref().is_none_or(|guard| check(fn_bid, guard, false))
                                && check(fn_bid, &arm.body, tail))
                    })
            }
            // Inner closure-lifted / dynamic-scope forms cannot jump to an enclosing loop header,
            // so `fn_bid` must simply not appear free inside them (`tail = false`).
            TypedExprKind::Fn { params, body, .. } => {
                params.iter().any(|p| p.id == fn_bid) || check(fn_bid, body, false)
            }
            TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
                syntax_params.iter().any(|(id, _)| *id == fn_bid)
                    || env_param.0 == fn_bid
                    || check(fn_bid, body, false)
            }
            TypedExprKind::Try { body, err_id, handler, .. } => {
                check(fn_bid, body, false)
                    && (*err_id == fn_bid || check(fn_bid, handler, false))
            }
            TypedExprKind::WithDelimiter { body } => check(fn_bid, body, false),
            TypedExprKind::WithExtent { enter, body, exit, .. } => {
                check(fn_bid, enter, false)
                    && check(fn_bid, body, false)
                    && check(fn_bid, exit, false)
            }
            TypedExprKind::WithScratch { buf_id, len, body, .. } => {
                check(fn_bid, len, false) && (*buf_id == fn_bid || check(fn_bid, body, false))
            }
            TypedExprKind::WithTaskScope { scope_id, body, .. } => {
                *scope_id == fn_bid || check(fn_bid, body, false)
            }
            TypedExprKind::Operate { operative, env, .. } => {
                check(fn_bid, operative, false) && check(fn_bid, env, false)
            }
            TypedExprKind::CaptureEnv { bindings } => {
                bindings.iter().all(|b| b.lookup_id != fn_bid)
            }
        }
    }
    check(fn_bid, expr, true)
}

fn expr_uses_eval(expr: &TypedExpr) -> bool {
    match &expr.kind {
        TypedExprKind::Intrinsic { op: Intrinsic::Eval, .. } => true,
        TypedExprKind::Intrinsic { args, .. } => args.iter().any(expr_uses_eval),
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. }
        | TypedExprKind::Vau { body, .. } => expr_uses_eval(body),
        TypedExprKind::App { callee, args } => {
            expr_uses_eval(callee) || args.iter().any(expr_uses_eval)
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            expr_uses_eval(cond) || expr_uses_eval(then_branch) || expr_uses_eval(else_branch)
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. } => {
            expr_uses_eval(init) || expr_uses_eval(body)
        }
        TypedExprKind::LetRec { bindings, body } => {
            bindings.iter().any(|(_, _, _, e)| expr_uses_eval(e)) || expr_uses_eval(body)
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => es.iter().any(expr_uses_eval),
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            expr_uses_eval(target) || expr_uses_eval(value)
        }
        TypedExprKind::Match { scrutinee, arms } => {
            expr_uses_eval(scrutinee)
                || arms
                    .iter()
                    .any(|a| a.guard.as_ref().is_some_and(expr_uses_eval) || expr_uses_eval(&a.body))
        }
        TypedExprKind::Try { body, handler, .. } => expr_uses_eval(body) || expr_uses_eval(handler),
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            expr_uses_eval(enter) || expr_uses_eval(body) || expr_uses_eval(exit)
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {
            false
        }
    }
}
