use crate::env::{BindingEntry, BindingStore, CoreForm, MacroId};
use crate::macro_eval::{MacroDef, MacroEvalCtx};
use flisp_common::{
    Diagnostic, DiagnosticBag, Effect, EffectSet, Fingerprint, OriginTable, Sha256, Span,
    SymbolId, SymbolInterner, TargetTriple,
};
use flisp_ir::{
    BindingId, CoreDef, CoreExpr, CoreExprKind, CoreModule, DefaultParam, FieldDef, FnArity,
    ImportSpec, Intrinsic, Literal, MatchArm, ModuleId, Param, Pattern, ProtocolDef, ProtocolId, ProtocolImpl,
    ProtocolMethodDef, RecordDef, RegionId, SumDef, Type, TypeConstExpr, TypeConstExprKind,
    TypeConstOp, TypeDef, TypeDefKind, TypeExpr, TypeFunctionDef, TypeFunctionParam, TypeId,
    TypeParamKind, TypeResolutionCache, TypedEnvBinding, VariantDef,
    ImportDeclaration,
};
use flisp_syntax::{IntSuffix, ScopeGen, ScopeId, ScopeSet, Syntax, SyntaxKind};
use std::{cell::Cell, collections::{HashMap, HashSet}};

#[path = "compiled_import.rs"]
mod compiled_import;

#[derive(Clone, Debug)]
pub struct ExpandConfig {
    pub target: TargetTriple,
    pub max_macro_steps: usize,
    pub compiler_interfaces: bool,
}

impl Default for ExpandConfig {
    fn default() -> Self {
        Self {
            target: TargetTriple::host(),
            max_macro_steps: 50_000,
            compiler_interfaces: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ExpandOutput {
    pub module: CoreModule,
    pub cache_fingerprint: Fingerprint,
    pub compile_time_files: Vec<String>,
    /// Public bindings defined by the entry module; imports keep their owner.
    pub public_definitions: HashSet<BindingId>,
    /// Source module of imported concrete definitions before merging.
    pub imported_definitions: HashMap<BindingId, SymbolId>,
    /// The declared module identities of ordinary imports, in source order.
    /// Modules are recorded after their dependencies.
    pub runtime_imports: Vec<(SymbolId, Vec<SymbolId>)>,
    pub interface_bindings: Vec<(SymbolId, BindingEntry)>,
    pub external_declarations: Vec<ImportDeclaration>,
    pub initialized_interfaces: HashSet<SymbolId>,
    pub concurrency_required: bool,
}

struct PendingDef {
    id: BindingId,
    name: SymbolId,
    type_params: Vec<SymbolId>,
    protocol_bounds: Vec<(u32, Syntax)>,
    ty: Option<Syntax>,
    init: Syntax,
    span: Span,
}

struct PendingTypeFunction {
    name: SymbolId,
    params: Vec<(TypeFunctionParam, ScopeSet)>,
    body: Syntax,
    span: Span,
}

#[derive(Clone, Copy, Default)]
struct TypeParseContext<'a> {
    pending: &'a [PendingTypeFunction],
    check_names: bool,
}

#[derive(Default)]
struct ParamSections<'a> {
    required: &'a [Syntax],
    optional: &'a [Syntax],
    rest: Option<&'a Syntax>,
    keys: &'a [Syntax],
}

fn is_builtin_type_constructor(name: &str) -> bool {
    matches!(name, "Cell" | "Buffer" | "Array" | "Slice" | "ReadSlice" | "FrozenBuffer"
        | "Continuation" | "Channel" | "Task" | "Fn" | "->")
}

fn is_builtin_type_name(name: &str) -> bool {
    is_builtin_type_constructor(name) || matches!(name,
        "Unit" | "Bool" | "Never" | "Char"
        | "I8" | "I16" | "I32" | "I64" | "U8" | "U16" | "U32" | "U64"
        | "ISize" | "USize" | "F32" | "F64" | "BigInt" | "String" | "Symbol"
        | "Datum" | "Syntax" | "Any" | "Environment" | "Operative" | "TaskScope"
        | "FileHandle" | "TcpListener" | "TcpStream" | "ProcessHandle")
}

// Parsed references retain lexical identity after their syntax scopes are erased.
fn type_binding_key(scope: ScopeId, name: SymbolId, syms: &mut SymbolInterner) -> SymbolId {
    let mut key = format!("{} (type scope {})", syms.resolve(name), scope.0);
    while syms.lookup(&key).is_some() {
        key.push(' ');
    }
    syms.intern(&key)
}

/// Hygienic Sets-of-Scopes Expander & Name Resolver (Section 1 & Section 2).
pub struct Expander {
    pub config: ExpandConfig,
    pub scope_gen: ScopeGen,
    pub store: BindingStore,
    pub macros: Vec<MacroDef>,
    pub core_scope: ScopeId,
    pub type_defs: Vec<TypeDef>,
    pub type_functions: Vec<TypeFunctionDef>,
    pub protocol_defs: Vec<ProtocolDef>,
    pub protocol_impls: Vec<ProtocolImpl>,
    pub next_region: u32,
    pub gensym_counter: u32,
    pub read_files: Vec<(String, Vec<u8>)>,
    /// Active loop target stack for `(loop ... (recur ...))` expansion.
    loop_stack: Vec<(BindingId, SymbolId)>,
    active_type_params: Vec<SymbolId>,
    /// Cumulative macro-expansion nesting depth across guarded recursive expansions.
    macro_nest_depth: usize,
    /// Module-wide total macro invocation budget to stop exponential macro blowups.
    total_macro_expansions: usize,
    /// Expression recursion depth guard for pathological ASTs.
    expr_expand_depth: usize,
    /// Opaque types defined in the module currently being expanded (transparent inside their defining module only).
    current_module_opaque_types: HashSet<TypeId>,
    /// Exported top-level bindings keyed by the loader's physical file ID.
    module_exports: HashMap<usize, Vec<(SymbolId, BindingEntry)>>,
    /// Exported compile-time `defn` helper syntax keyed by module ID (for phase-1 macro evaluation).
    module_macro_helpers: HashMap<usize, Vec<(SymbolId, Syntax)>>,
    /// Helper `defn`s visible to macro expansion in the current module.
    active_macro_helpers: Vec<(SymbolId, Syntax)>,
    /// Modules registered via direct `expand_module` calls (outside the file loader).
    standalone_modules: HashMap<SymbolId, usize>,
    next_standalone_module: usize,
    /// Filled only after loading a compiled interface. Source-only expansion
    /// need not index every nominal declaration's linkage identity.
    interface_nominals: Option<HashMap<Fingerprint, TypeId>>,
    /// Maps concrete protocol impl method `BindingId` -> `(owner_module, def_symbol)` so diamond
    /// `.fli` re-exports deduplicate while conflicting `.fli` impls are preserved for `E0232`.
    pub(crate) protocol_impl_origins: HashMap<BindingId, (SymbolId, SymbolId)>,
    /// Per-module `defimpl` counters so impl method mangled names depend only on the defining module,
    /// keeping diamond source + `.fli` deduplication independent of module load order.
    module_impl_counts: HashMap<SymbolId, usize>,
    pub(crate) current_base_dir: Option<std::path::PathBuf>,
    reflective: Option<ReflectiveBindings>,
}

struct ReflectiveBindings {
    by_source: HashMap<BindingId, BindingId>,
    source_by_lookup: HashMap<BindingId, BindingId>,
    missing: Cell<Option<BindingId>>,
}

fn max_scope(syntax: &Syntax) -> u32 {
    let here = syntax.scopes().as_slice().last().map_or(0, |scope| scope.0);
    match syntax.kind() {
        SyntaxKind::List(items) => items.iter().map(max_scope).fold(here, u32::max),
        SyntaxKind::DottedList(items, tail) => {
            items.iter().map(max_scope).fold(here.max(max_scope(tail)), u32::max)
        }
        _ => here,
    }
}

fn generic_type_bindings(params: &[SymbolId]) -> Vec<(SymbolId, Type)> {
    params.iter().enumerate().map(|(i, &name)| (name, Type::GenericParam(i as u32))).collect()
}

impl Expander {
    pub fn new(config: ExpandConfig, syms: &mut SymbolInterner) -> Self {
        let mut scope_gen = ScopeGen::new();
        let core_scope = scope_gen.fresh();
        let mut store = BindingStore::new();
        let core_set = ScopeSet::from_iter([core_scope]);

        // Register compiler-recognized core forms by identity in `core_scope`!
        let core_forms: &[(&str, CoreForm)] = &[
            ("if", CoreForm::If),
            ("fn", CoreForm::Fn),
            ("let-val", CoreForm::LetVal),
            ("letrec", CoreForm::LetRec),
            ("begin", CoreForm::Begin),
            ("def", CoreForm::Def),
            ("defn", CoreForm::Defn),
            ("let", CoreForm::Let),
            ("let*", CoreForm::LetStar),
            ("loop", CoreForm::Loop),
            ("recur", CoreForm::Recur),
            ("when", CoreForm::When),
            ("unless", CoreForm::Unless),
            ("cond", CoreForm::Cond),
            ("and", CoreForm::And),
            ("or", CoreForm::Or),
            ("while", CoreForm::While),
            ("for", CoreForm::For),
            ("defmacro", CoreForm::DefMacro),
            ("quote", CoreForm::Quote),
            ("quasiquote", CoreForm::Quasiquote),
            ("syntax", CoreForm::Syntax),
            ("quasisyntax", CoreForm::Quasisyntax),
            ("the", CoreForm::The),
            ("data", CoreForm::Data),
            ("record", CoreForm::Record),
            ("opaque", CoreForm::Opaque),
            ("deftype", CoreForm::DefType),
            ("defprotocol", CoreForm::DefProtocol),
            ("defimpl", CoreForm::DefImpl),
            ("match", CoreForm::Match),
            ("raise", CoreForm::Raise),
            ("try", CoreForm::Try),
            ("with-delimiter", CoreForm::WithDelimiter),
            ("call/cc", CoreForm::CallCC),
            ("with-extent", CoreForm::WithExtent),
            ("with-resource", CoreForm::WithResource),
            ("with-scratch", CoreForm::WithScratch),
            ("with-task-scope", CoreForm::WithTaskScope),
            ("vau", CoreForm::Vau),
            ("operate", CoreForm::Operate),
            ("capture-environment", CoreForm::CaptureEnv),
            ("try-cast", CoreForm::TryCast),
            ("expect", CoreForm::Expect),
            ("export", CoreForm::Export),
            ("import", CoreForm::Import),
            ("import-syntax", CoreForm::ImportSyntax),
            ("module", CoreForm::Module),
        ];
        for &(name, form) in core_forms {
            let sym = syms.intern(name);
            store.add(sym, core_set.clone(), BindingEntry::Core(form));
        }

        // Register all built-in intrinsics in `core_scope`
        let intrinsics = [
            "+", "-", "*", "/", "%", "rem", "neg",
            "checked-add", "checked-sub", "checked-mul",
            "saturating-add", "saturating-sub", "saturating-mul",
            "=", "==", "!=", "/=", "<", "<=", ">", ">=",
            "bit-and", "bit-or", "bit-xor", "bit-not", "shl", "shr",
            "clz", "ctz", "popcnt", "rotl", "rotr",
            "f+", "f-", "f*", "f/", "fneg", "sqrt", "fma", "fabs",
            "floor", "ceil", "fmin", "fmax", "sin", "cos", "exp", "log",
            "reduce-ordered", "reduce-fast",
            "big+", "big-", "big*", "big/", "big%", "big-neg", "big-pow",
            "i64->bigint", "bigint->i64", "bigint->string", "bigint-hash",
            "as-i8", "as-i16", "as-i32", "as-i64",
            "as-u8", "as-u16", "as-u32", "as-u64", "as-isize", "as-usize",
            "int->float", "float->int", "float-cast",
            "bitcast-f64-u64", "bitcast-u64-f64", "bitcast-f32-u32", "bitcast-u32-f32",
            "char->u32", "u32->char", "not",
            "cell", "cell-get", "cell-set!",
            "make-buffer", "make-zeroed-buffer", "buffer-length", "buffer-ref", "buffer-set!",
            "buffer-clear!",
            "make-array", "array-length", "array-ref", "array-set!",
            "buffer->slice", "buffer->read-slice", "freeze-buffer",
            "frozen-length", "frozen-ref", "frozen->read-slice",
            "length", "ref", "set!", "subslice", "slice-copy!", "slice-fill!",
            "scratch-alloc", "scratch-length", "scratch-ref", "scratch-set!",
            "string-byte-len", "string-char-count", "string-byte-at",
            "string-concat", "string-slice", "string=?", "string<?",
            "string-contains?", "string-starts-with?", "string-ends-with?", "string-index-of",
            "string-trim", "string->i64", "string->f64",
            "i64->string", "u64->string", "f64->string", "bool->string", "char->string",
            "bytes->string", "string->bytes",
            "symbol->string", "string->symbol",
            "identical?", "equal?", "identity-hash",
            "box", "any-type-name",
            "make-environment", "env-define!", "env-lookup", "eval",
            "syntax->datum", "datum->syntax", "datum-cons", "datum-append",
            "syntax-cons", "syntax-append", "identifier?", "free-identifier=?", "bound-identifier=?",
            "spawn-isolate", "spawn-task", "await", "yield", "cancel-task!", "check-cancelled!",
            "scope-spawn", "scope-cancel!", "scope-cancelled?",
            "make-channel", "channel-send!", "channel-recv!", "channel-try-recv!", "channel-close!",
            "sleep-ms",
            "print", "println", "eprint", "eprintln", "flush-stdout!",
            "read-line", "stdin-read-all",
            "args-count", "args-get", "env-get", "env-has?", "env-set!", "process-exit!",
            "file-read", "file-write", "file-append", "file-exists?", "file-delete!",
            "file-size", "file-read-bytes", "file-write-bytes",
            "publish-artifact!", "resolve-regular-file", "executable-path",
            "dir-list", "dir-create!", "is-dir?", "is-file?", "cwd",
            "clock-monotonic-ns", "clock-wall-ns", "entropy-u64",
            "tcp-listen", "tcp-accept", "tcp-connect", "tcp-read", "tcp-write",
            "handle-close!", "process-run", "gc-collect!", "gc-live-bytes",
            "v4-u64-add", "v4-f64-add", "v4-f64-mul", "v4-f64-fma",
            "__rt-thread-spawn", "__rt-thread-join", "__rt-thread-cancel", "__rt-thread-is-cancelled",
            "__rt-is-worker-thread",
            "__rt-lock-acquire!", "__rt-lock-release!",
            "__rt-chan-unlock-wait!", "__rt-chan-notify!",
            "__rt-isolate-export", "__rt-isolate-import",
            "__rt-raw-alloc", "__rt-raw-load", "__rt-raw-store!",
            "__rt-jit-compile", "__rt-jit-call",
            "__rt-wasm-iso-spawn", "__rt-wasm-iso-join", "__rt-wasm-iso-payload", "__rt-wasm-iso-result",
            "__rt-wasm-chan-new", "__rt-wasm-chan-send", "__rt-wasm-chan-recv", "__rt-wasm-chan-close",
            "__rt-wasm-host-call", "__rt-wasm-host-arg", "__rt-wasm-host-ret",
        ];
        for name in intrinsics {
            if let Some(op) = Intrinsic::from_name(name) {
                let sym = syms.intern(name);
                store.add(sym, core_set.clone(), BindingEntry::Intrinsic(op));
            }
        }

        Self {
            config,
            scope_gen,
            store,
            macros: Vec::new(),
            core_scope,
            type_defs: Vec::new(),
            type_functions: Vec::new(),
            protocol_defs: Vec::new(),
            protocol_impls: Vec::new(),
            next_region: 1,
            gensym_counter: 0,
            read_files: Vec::new(),
            loop_stack: Vec::new(),
            active_type_params: Vec::new(),
            macro_nest_depth: 0,
            total_macro_expansions: 0,
            expr_expand_depth: 0,
            current_module_opaque_types: HashSet::new(),
            module_exports: HashMap::new(),
            module_macro_helpers: HashMap::new(),
            active_macro_helpers: Vec::new(),
            standalone_modules: HashMap::new(),
            next_standalone_module: 0,
            interface_nominals: None,
            protocol_impl_origins: HashMap::new(),
            module_impl_counts: HashMap::new(),
            current_base_dir: None,
            reflective: None,
        }
    }

    /// Expand code in a detached, explicitly supplied environment with the
    /// ordinary compiler. The cursor belongs to the caller's binding namespace.
    pub fn expand_reflective(
        syn: &Syntax,
        bindings: &[TypedEnvBinding],
        type_defs: &[TypeDef],
        type_functions: &[TypeFunctionDef],
        protocol_defs: &[ProtocolDef],
        cursor: &mut u32,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> Result<CoreExpr, BindingId> {
        let mut expander = Self::new(ExpandConfig::default(), syms);
        expander.store.seed_binding_ids(*cursor);
        expander.scope_gen.reserve_through(ScopeId((*cursor).max(max_scope(syn))));
        let eval_scope = expander.scope_gen.fresh();
        let names = ScopeSet::from_iter([expander.core_scope, eval_scope]);
        // Seed nominal types, type functions, and protocols from the host module so
        // runtime `eval` (including inside `flisp bundle`) can use records, data types,
        // `deftype` aliases, and `defprotocol` methods while keeping `opaque` types sealed.
        expander.type_defs = type_defs.to_vec();
        for td in type_defs {
            expander.store.add(td.name, names.clone(), BindingEntry::Type(td.id));
            match &td.kind {
                TypeDefKind::Record(rec) => {
                    let tname = syms.resolve(td.name).to_owned();
                    let ctor = syms.intern(&format!("make-{tname}"));
                    expander.store.add(ctor, names.clone(), BindingEntry::RecordCtor(td.id));
                    for (idx, field) in rec.fields.iter().enumerate() {
                        let fname = syms.resolve(field.name).to_owned();
                        let get_sym = syms.intern(&format!("{tname}-{fname}"));
                        expander.store.add(get_sym, names.clone(), BindingEntry::FieldGet(td.id, idx));
                        if field.mutable {
                            let set_sym = syms.intern(&format!("set-{tname}-{fname}!"));
                            expander.store.add(set_sym, names.clone(), BindingEntry::FieldSet(td.id, idx));
                        }
                    }
                }
                TypeDefKind::Sum(sum) => {
                    for var in &sum.variants {
                        expander.store.add(
                            var.name,
                            names.clone(),
                            BindingEntry::VariantCtor {
                                type_id: td.id,
                                tag: var.tag,
                                arity: var.fields.len(),
                            },
                        );
                    }
                }
                TypeDefKind::Opaque { .. } => {}
            }
        }
        expander.type_functions = type_functions.to_vec();
        for (idx, tf) in type_functions.iter().enumerate() {
            expander.store.add(tf.name, names.clone(), BindingEntry::TypeFunction(idx));
        }
        expander.protocol_defs = protocol_defs.to_vec();
        for pd in protocol_defs {
            expander.store.add(pd.name, names.clone(), BindingEntry::Protocol(pd.id));
            for (midx, m) in pd.methods.iter().enumerate() {
                expander.store.add(
                    m.name,
                    names.clone(),
                    BindingEntry::ProtocolMethod {
                        proto_id: pd.id,
                        method_idx: midx,
                        binding_id: m.binding_id,
                    },
                );
            }
        }
        let mut by_source = HashMap::with_capacity(bindings.len());
        let mut source_by_lookup = HashMap::with_capacity(bindings.len());
        for entry in bindings {
            if entry.source_id != BindingId(0) {
                by_source.insert(entry.source_id, entry.lookup_id);
                source_by_lookup.insert(entry.lookup_id, entry.source_id);
            }
            expander.store.add(entry.name, names.clone(), BindingEntry::Global(entry.lookup_id));
        }
        expander.reflective = Some(ReflectiveBindings { by_source, source_by_lookup, missing: Cell::new(None) });
        let scoped = syn.add_scope(expander.core_scope).add_scope(eval_scope);
        let core = expander.expand_expr(&scoped, syms, origins, diags);
        *cursor = expander.store.binding_cursor().max(expander.scope_gen.cursor());
        match expander.reflective.unwrap().missing.into_inner() {
            Some(missing) => Err(missing),
            None => Ok(core),
        }
    }

    fn resolve_value(
        &self,
        name: SymbolId,
        syntax: &Syntax,
        syms: &SymbolInterner,
    ) -> Result<Option<BindingEntry>, Diagnostic> {
        let ordinary = self.store.resolve(name, syntax.scopes(), syntax.span(), syms)?;
        // Binders introduced by this expression shadow the environment.
        // Protocol methods resolved to the exact same host protocol method are allowed.
        // Otherwise a stamped lexical name never falls back to spelling.
        if !matches!(ordinary, Some(BindingEntry::Local(_))) {
            if let (Some(reflective), Some(source)) = (&self.reflective, syntax.resolved()) {
                let source = BindingId(source);
                if matches!(ordinary, Some(BindingEntry::ProtocolMethod { binding_id, .. }) if binding_id == source) {
                    return Ok(ordinary);
                }
                if let Some(id) = reflective.by_source.get(&source) {
                    return Ok(Some(BindingEntry::Global(*id)));
                }
                if reflective.missing.get().is_none() {
                    reflective.missing.set(Some(source));
                }
                return Ok(None);
            }
        }
        Ok(ordinary)
    }

    fn exposed_identity(&self, lookup: BindingId) -> BindingId {
        self.reflective.as_ref().and_then(|r| r.source_by_lookup.get(&lookup)).copied()
            .unwrap_or(lookup)
    }

    pub fn type_defs(&self) -> &[TypeDef] {
        &self.type_defs
    }

    pub fn type_functions(&self) -> &[TypeFunctionDef] {
        &self.type_functions
    }

    pub fn protocol_defs(&self) -> &[ProtocolDef] {
        &self.protocol_defs
    }

    pub fn protocol_impls(&self) -> &[ProtocolImpl] {
        &self.protocol_impls
    }

    #[allow(clippy::too_many_arguments)]
    fn bind_imported_entries(
        &mut self,
        exports_from: Option<usize>,
        mod_name: &str,
        alias: Option<SymbolId>,
        selective: Option<&[(SymbolId, Span)]>,
        phase1_only: bool,
        import_scope: ScopeId,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        let sel_set: Option<HashSet<SymbolId>> =
            selective.map(|list| list.iter().map(|(s, _)| *s).collect());
        let mut found_selective: HashSet<SymbolId> = HashSet::new();
        if let Some(id) = exports_from {
            if let Some(helpers) = self.module_macro_helpers.get(&id).cloned() {
                let prefix = alias.map_or_else(|| mod_name.to_owned(), |al| syms.resolve(al).to_owned());
                for (hsym, hsyn) in helpers {
                    if let Some(sel) = sel_set.as_ref() {
                        if !sel.contains(&hsym) {
                            continue;
                        }
                        found_selective.insert(hsym);
                    }
                    let qname = format!("{prefix}::{}", syms.resolve(hsym));
                    let qsym = syms.intern(&qname);
                    self.active_macro_helpers.push((qsym, hsyn.clone()));
                    if alias.is_none() {
                        self.active_macro_helpers.push((hsym, hsyn));
                    }
                }
            }
        }
        let Some(entries) = exports_from.and_then(|id| self.module_exports.get(&id)) else {
            return;
        };
        let target_scopes = ScopeSet::from_iter([self.core_scope, import_scope]);
        let mut allowed_types: HashSet<flisp_ir::TypeId> = HashSet::new();
        let mut allowed_protos: HashSet<ProtocolId> = HashSet::new();
        if let Some(sel) = sel_set.as_ref() {
            for (sym, entry) in entries {
                if phase1_only && !matches!(entry, BindingEntry::Macro(_)) {
                    continue;
                }
                if sel.contains(sym) {
                    found_selective.insert(*sym);
                    match entry {
                        BindingEntry::Type(tid) => {
                            if !matches!(self.type_defs.get(tid.0 as usize).map(|d| &d.kind), Some(TypeDefKind::Opaque { .. })) {
                                allowed_types.insert(*tid);
                            }
                        }
                        BindingEntry::Protocol(pid) => {
                            allowed_protos.insert(*pid);
                        }
                        _ => {}
                    }
                }
            }
        }
        for (sym, entry) in entries {
            if phase1_only && !matches!(entry, BindingEntry::Macro(_)) {
                continue;
            }
            let sym = *sym;
            if let Some(sel) = sel_set.as_ref() {
                let keep = sel.contains(&sym)
                    || match entry {
                        BindingEntry::RecordCtor(tid)
                        | BindingEntry::FieldGet(tid, _)
                        | BindingEntry::FieldSet(tid, _)
                        | BindingEntry::VariantCtor { type_id: tid, .. } => {
                            allowed_types.contains(tid)
                        }
                        BindingEntry::ProtocolMethod { proto_id, .. } => {
                            allowed_protos.contains(proto_id)
                        }
                        _ => false,
                    };
                if !keep {
                    continue;
                }
            }
            let prefix = alias.map_or(mod_name, |al| syms.resolve(al));
            let base = syms.resolve(sym);
            let qualified = format!("{prefix}::{base}");
            let slash = alias.map(|_| format!("{prefix}/{base}"));
            self.store.add(syms.intern(&qualified), target_scopes.clone(), entry.clone());
            if let Some(slash) = slash {
                self.store.add(syms.intern(&slash), target_scopes.clone(), entry.clone());
            } else {
                self.store.add(sym, target_scopes.clone(), entry.clone());
            }
        }
        if let Some(sel_list) = selective {
            let mut reported = HashSet::new();
            for &(sym, span) in sel_list {
                if !found_selective.contains(&sym) && reported.insert(sym) {
                    let kind = if phase1_only { "macro" } else { "symbol" };
                    diags.error(
                        format!("module `{mod_name}` does not export {kind} `{}`", syms.resolve(sym)),
                        span,
                    );
                }
            }
        }
    }

    pub fn expand_module(
        &mut self,
        module_name: &str,
        forms: &[Syntax],
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> ExpandOutput {
        let module_index = self.next_standalone_module;
        self.next_standalone_module += 1;
        let deps = self.standalone_modules.clone();
        let out = self.expand_resolved_module(module_index, module_name, &deps, forms, syms, origins, diags);
        let req_sym = syms.intern(module_name);
        self.standalone_modules.insert(req_sym, module_index);
        self.standalone_modules.insert(out.module.name, module_index);
        out
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn expand_resolved_module(
        &mut self,
        module_index: usize,
        module_name: &str,
        dependencies: &HashMap<SymbolId, usize>,
        forms: &[Syntax],
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> ExpandOutput {
        let import_scope = self.scope_gen.fresh();
        let mod_scope = self.scope_gen.fresh();
        let module_scopes = ScopeSet::from_iter([self.core_scope, import_scope, mod_scope]);
        let mut worklist: Vec<(Syntax, usize)> = forms
            .iter()
            .rev()
            .map(|f| (f.add_scopes(&module_scopes), 0))
            .collect();

        self.active_macro_helpers.clear();
        self.current_module_opaque_types.clear();
        let mut local_macro_helpers: Vec<(SymbolId, Syntax)> = Vec::new();
        let mut imports = Vec::new();
        let mut has_export_decl = false;
        let mut exports: HashSet<SymbolId> = HashSet::new();
        let mut export_specs: Vec<(SymbolId, Span)> = Vec::new();
        let mut declared_mod_name: Option<String> = None;
        let first_nominal_type = self.type_defs.len();
        let mut defs: Vec<CoreDef> = Vec::new();
        let mut pending_defs = Vec::new();
        let mut pending_fields = Vec::new();
        let mut pending_type_functions = Vec::new();
        let mut pending_protocols = Vec::new();
        let mut pending_impls = Vec::new();

        // Pass 1: Process macros, type declarations, imports, exports, and pre-declare top-level defs
        // so mutually recursive top-level functions resolve cleanly!
        // A resolved `begin` in module context splices its children in place.
        // https://docs.racket-lang.org/reference/begin.html
        // A LIFO pending list visits N forms in O(N) work, without moving the
        // unexpanded suffix each time a macro yields another `begin`.
        let mut idx = 0;
        while let Some((form, macro_depth)) = worklist.pop() {
            idx += 1;

            // Expand top-level macro calls first!
            let (form, next_depth) = match self.maybe_expand_macro(&form, macro_depth, syms, origins, diags) {
                Some(expanded) => expanded,
                None => continue,
            };

            let Some(items) = form.as_list() else {
                // Bare expression at top-level -> bind to synthetic `_expr$N`
                let bname = syms.intern(&format!("__top${idx}"));
                let bid = self.store.fresh_binding_id();
                pending_defs.push(PendingDef {
                    id: bid, name: bname, type_params: Vec::new(), protocol_bounds: Vec::new(),
                    ty: None, init: form.clone(), span: form.span(),
                });
                continue;
            };
            if items.is_empty() {
                continue;
            }

            let head_entry = items[0]
                .as_symbol()
                .and_then(|s| self.store.resolve(s, items[0].scopes(), items[0].span(), syms).ok().flatten());

            match head_entry {
                Some(BindingEntry::Core(CoreForm::Begin)) => {
                    // Splice top-level `begin` forms, preserving cumulative macro depth
                    worklist.extend(items[1..].iter().rev().cloned().map(|f| (f, next_depth)));
                }
                Some(BindingEntry::Core(CoreForm::Module)) => {
                    // (module name body...)
                    if let Some(m_str) = items
                        .get(1)
                        .and_then(|x| crate::loader::syntax_module_name(x, syms))
                    {
                        declared_mod_name = Some(m_str);
                    }
                    if let Some(body) = items.get(2..) {
                        worklist.extend(body.iter().rev().cloned().map(|f| (f, next_depth)));
                    }
                }
                Some(BindingEntry::Core(CoreForm::Export)) => {
                    has_export_decl = true;
                    for e in &items[1..] {
                        if let Some(s) = e.as_symbol() {
                            exports.insert(s);
                            export_specs.push((s, e.span()));
                        } else {
                            diags.error("`export` expects identifiers", e.span());
                        }
                    }
                }
                Some(BindingEntry::Core(CoreForm::Import)) => {
                    if let Some(m_str) = items
                        .get(1)
                        .and_then(|s| crate::loader::syntax_module_name(s, syms))
                    {
                        let m = syms.intern(&m_str);
                        let (alias, selective) = match items.get(2) {
                            Some(arg) if arg.as_list().is_some() || matches!(arg.kind(), SyntaxKind::Nil) => {
                                let mut sel = Vec::new();
                                for x in arg.as_list().unwrap_or(&[]) {
                                    if let Some(s) = x.as_symbol() {
                                        sel.push((s, x.span()));
                                    } else {
                                        diags.error("selective import expects identifiers", x.span());
                                    }
                                }
                                (None, Some(sel))
                            }
                            Some(arg) => (arg.as_symbol(), None),
                            None => (None, None),
                        };
                        self.bind_imported_entries(
                            dependencies.get(&m).copied(),
                            &m_str,
                            alias,
                            selective.as_deref(),
                            false,
                            import_scope,
                            syms,
                            diags,
                        );
                        imports.push(ImportSpec {
                            module_name: m,
                            alias,
                            is_compile_time: false,
                            span: form.span(),
                        });
                    }
                }
                Some(BindingEntry::Core(CoreForm::ImportSyntax)) => {
                    if let Some(m_str) = items
                        .get(1)
                        .and_then(|s| crate::loader::syntax_module_name(s, syms))
                    {
                        let m = syms.intern(&m_str);
                        let (alias, selective) = match items.get(2) {
                            Some(arg) if arg.as_list().is_some() || matches!(arg.kind(), SyntaxKind::Nil) => {
                                let mut sel = Vec::new();
                                for x in arg.as_list().unwrap_or(&[]) {
                                    if let Some(s) = x.as_symbol() {
                                        sel.push((s, x.span()));
                                    } else {
                                        diags.error("selective import expects identifiers", x.span());
                                    }
                                }
                                (None, Some(sel))
                            }
                            Some(arg) => (arg.as_symbol(), None),
                            None => (None, None),
                        };
                        self.bind_imported_entries(
                            dependencies.get(&m).copied(),
                            &m_str,
                            alias,
                            selective.as_deref(),
                            true,
                            import_scope,
                            syms,
                            diags,
                        );
                        imports.push(ImportSpec {
                            module_name: m,
                            alias,
                            is_compile_time: true,
                            span: form.span(),
                        });
                    }
                }
                Some(BindingEntry::Core(CoreForm::DefMacro)) => {
                    self.register_defmacro(items, form.span(), syms, diags);
                }
                Some(BindingEntry::Core(CoreForm::Record)) => {
                    self.register_record(items, form.span(), &mut pending_fields, syms, diags);
                }
                Some(BindingEntry::Core(CoreForm::Data)) => {
                    self.register_data(items, form.span(), &mut pending_fields, diags);
                }
                Some(BindingEntry::Core(CoreForm::Opaque)) => {
                    self.register_opaque(items, form.span(), &mut pending_fields, syms, diags);
                }
                Some(BindingEntry::Core(CoreForm::DefType)) => {
                    self.register_deftype(items, form.span(), &mut pending_type_functions, syms, diags);
                }
                Some(BindingEntry::Core(CoreForm::DefProtocol)) => {
                    pending_protocols.push(form);
                }
                Some(BindingEntry::Core(CoreForm::DefImpl)) => {
                    pending_impls.push(form);
                }
                Some(BindingEntry::Core(CoreForm::Def)) => {
                    // (def name expr) or (def name Type expr)
                    if items.len() < 3 || items.len() > 4 {
                        diags.push(
                            Diagnostic::error("`def` expects `(def name [Type] expr)`")
                                .with_code("E0120")
                                .with_span(form.span(), ""),
                        );
                        continue;
                    }
                    let Some(name_sym) = items[1].as_symbol() else {
                        diags.error("`def` name must be an identifier", items[1].span());
                        continue;
                    };
                    let (ty_ann, init_syn) = if items.len() == 4 {
                        (Some(items[2].clone()), items[3].clone())
                    } else {
                        (None, items[2].clone())
                    };
                    let bid = self.store.fresh_binding_id();
                    self.store.add(name_sym, items[1].scopes().clone(), BindingEntry::Global(bid));
                    pending_defs.push(PendingDef {
                        id: bid, name: name_sym, type_params: Vec::new(), protocol_bounds: Vec::new(),
                        ty: ty_ann, init: init_syn, span: form.span(),
                    });
                }
                Some(BindingEntry::Core(CoreForm::Defn)) => {
                    // A generic header can mix bare parameters and `(T Protocol...)`.
                    if items.len() < 4 {
                        diags.push(
                            Diagnostic::error("`defn` expects `(defn name (params...) [RetType] body...)`")
                                .with_code("E0121")
                                .with_span(form.span(), ""),
                        );
                        continue;
                    }
                    let (name, params) = match items[1].as_list() {
                        Some([name, params @ ..]) => (name, params),
                        _ => (&items[1], &[][..]),
                    };
                    let Some(name_sym) = name.as_symbol() else {
                        diags.error("invalid `defn` name", name.span());
                        continue;
                    };
                    let mut type_params = Vec::with_capacity(params.len());
                    let mut protocol_bounds = Vec::new();
                    for param in params {
                        let (name, bounds) = match param.as_list() {
                            Some([name, bounds @ ..]) if !bounds.is_empty() => (name, bounds),
                            None => (param, &[][..]),
                            _ => {
                                diags.error("expected a type parameter or `(T Protocol...)`", param.span());
                                continue;
                            }
                        };
                        let Some(symbol) = name.as_symbol() else {
                            diags.error("type parameter must be an identifier", name.span());
                            continue;
                        };
                        if type_params.contains(&symbol) {
                            diags.error(format!("duplicate type parameter `{}`", syms.resolve(symbol)), name.span());
                            continue;
                        }
                        let index = type_params.len() as u32;
                        type_params.push(symbol);
                        protocol_bounds.extend(bounds.iter().cloned().map(|bound| (index, bound)));
                    }

                    // Desugar `defn` cleanly to `(fn params [ret-ty [! eff]] body...)`
                    let fn_sym = syms.intern("fn");
                    let fn_head = Syntax::symbol(
                        fn_sym,
                        form.span(),
                        form.origin(),
                        ScopeSet::from_iter([self.core_scope]),
                    );
                    let mut fn_items = vec![fn_head, items[2].clone()];
                    fn_items.extend_from_slice(&items[3..]);
                    let fn_syn = Syntax::list(fn_items, form.span(), form.origin(), form.scopes().clone());
                    local_macro_helpers.push((name_sym, fn_syn.clone()));
                    self.active_macro_helpers.push((name_sym, fn_syn.clone()));
                    let bid = self.store.fresh_binding_id();
                    self.store.add(name_sym, name.scopes().clone(), BindingEntry::Global(bid));
                    pending_defs.push(PendingDef {
                        id: bid, name: name_sym, type_params, protocol_bounds,
                        ty: None, init: fn_syn, span: form.span(),
                    });
                }
                _ => {
                    // Top-level expression
                    let bname = syms.intern(&format!("__top${idx}"));
                    let bid = self.store.fresh_binding_id();
                    pending_defs.push(PendingDef {
                        id: bid, name: bname, type_params: Vec::new(), protocol_bounds: Vec::new(),
                        ty: None, init: form.clone(), span: form.span(),
                    });
                }
            }
        }

        // Use the declared module, not the path or order in which the graph
        // loader encountered it. Same-spelled binders can exist in distinct
        // hygienic contexts, so disambiguate them in module expansion order.
        let owner = declared_mod_name.as_deref().unwrap_or(module_name);
        let mut occurrences = HashMap::<SymbolId, u32>::new();
        for def in &mut self.type_defs[first_nominal_type..] {
            let occurrence = occurrences.entry(def.name).or_default();
            def.identity = TypeDef::declaration_identity(owner, syms.resolve(def.name), *occurrence);
            def.abi_identity = def.identity;
            *occurrence += 1;
        }
        let expected_nominals = self.merge_source_nominals(first_nominal_type, mod_scope, &mut pending_fields);

        // Resolve types after every declaration and import is in scope.
        let first_type_function = self.type_functions.len();
        // The pending headers provide argument kinds for forward references in these bodies.
        let mut type_functions = Vec::with_capacity(pending_type_functions.len());
        for decl in &pending_type_functions {
            let mut params = Vec::with_capacity(decl.params.len());
            let scoped_body = if decl.params.is_empty() {
                None
            } else {
                let scope = self.scope_gen.fresh();
                for &(param, ref scopes) in &decl.params {
                    let name = type_binding_key(scope, param.name, syms);
                    let entry = match param.kind {
                        TypeParamKind::Type => BindingEntry::TypeParameter(name),
                        kind => BindingEntry::ConstParameter { name, kind },
                    };
                    self.store.add(param.name, scopes.add(scope), entry);
                    params.push(TypeFunctionParam { name, kind: param.kind });
                }
                Some(decl.body.add_scope(scope))
            };
            let syntax = scoped_body.as_ref().unwrap_or(&decl.body);
            let context = TypeParseContext { pending: &pending_type_functions, check_names: true };
            let body = self.parse_type_expr_in(syntax, context, syms, diags)
                .unwrap_or_else(|| TypeExpr::Named(syms.intern("Any"), syntax.span()));
            type_functions.push(TypeFunctionDef {
                name: decl.name,
                params,
                body,
                span: decl.span,
            });
        }
        self.type_functions.extend(type_functions);
        let mut type_cache = TypeResolutionCache::default();
        for (id, decl) in self.type_functions.iter().enumerate().skip(first_type_function) {
            if decl.params.is_empty() {
                type_cache.resolve(
                    &TypeExpr::TypeFn(id, decl.span), &[], &self.type_defs, &self.type_functions,
                    syms, diags,
                );
            }
        }
        for (id, field_syntax) in pending_fields {
            let params = generic_type_bindings(&self.type_defs[id.0 as usize].type_params);
            self.active_type_params = params.iter().map(|(name, _)| *name).collect();
            let mut fields = field_syntax.iter().map(|syntax| {
                self.parse_type_expr(syntax, syms, diags).map_or(Type::Any, |ty| {
                    type_cache.resolve(&ty, &params, &self.type_defs, &self.type_functions, syms, diags)
                })
            }).collect::<Vec<_>>().into_iter();
            match self.type_defs[id.0 as usize].kind.effective_mut() {
                TypeDefKind::Record(rec) => {
                    for field in &mut rec.fields {
                        field.ty = fields.next().expect("record field type");
                    }
                }
                TypeDefKind::Sum(sum) => {
                    for field in sum.variants.iter_mut().flat_map(|v| &mut v.fields) {
                        *field = fields.next().expect("variant field type");
                    }
                }
                TypeDefKind::Opaque { .. } => unreachable!(),
            }
        }
        for expected in expected_nominals {
            if expected != self.type_defs[expected.id.0 as usize] {
                let span = forms.first().map_or(Span::DUMMY, Syntax::span);
                diags.push(Diagnostic::error(format!(
                    "compiled interface disagrees with the source definition of `{}`", syms.resolve(expected.name),
                )).with_code("E0142").with_span(span, "conflicting nominal layout"));
            }
        }
        self.active_type_params.clear();
        let proto_mod = declared_mod_name.as_deref().unwrap_or(module_name);
        let mut proto_occurrences: HashMap<SymbolId, u32> = HashMap::new();
        for form in pending_protocols {
            self.register_defprotocol(form.as_list().unwrap(), form.span(), proto_mod, &mut proto_occurrences, syms, diags);
        }
        let owner_mod_sym = syms.intern(proto_mod);
        for form in pending_impls {
            self.register_defimpl(form.as_list().unwrap(), form.span(), owner_mod_sym, &mut pending_defs, syms, diags);
        }

        // Pass 2: Expand all top-level definition bodies with all global names in scope!
        for PendingDef { id, name, type_params, protocol_bounds, ty, init, span } in pending_defs {
            let mut bounds = Vec::with_capacity(protocol_bounds.len());
            for (param, reference) in protocol_bounds {
                if let Some(protocol) = self.resolve_protocol_reference(&reference, syms, diags) {
                    if bounds.contains(&(param, protocol)) {
                        diags.error("duplicate protocol bound", reference.span());
                    } else {
                        bounds.push((param, protocol));
                    }
                }
            }
            self.active_type_params.clone_from(&type_params);
            let ty = ty.as_ref().and_then(|syntax| self.parse_type_expr(syntax, syms, diags));
            let init = self.expand_expr(&init, syms, origins, diags);
            defs.push(CoreDef {
                id,
                name,
                exported: exports.contains(&name),
                type_params,
                protocol_bounds: bounds,
                ty,
                init,
                span,
            });
        }

        self.active_type_params.clear();
        self.current_module_opaque_types.clear();

        // Record exported bindings of this module so downstream modules can `(import ...)` them!
        // `mod_scope` contains only definitions introduced by this module (never imported bindings,
        // which live in `import_scope`). Explicit `(export ...)` may also re-export imported symbols.
        let mut all_mod_entries = self.store.entries_in_module_scope(mod_scope, &module_scopes);
        let mut imported_entries = Vec::new();
        let mut seen_syms: HashSet<SymbolId> = all_mod_entries.iter().map(|(s, _)| *s).collect();
        if has_export_decl {
            let import_allowed = ScopeSet::from_iter([self.core_scope, import_scope]);
            imported_entries = self.store.entries_in_module_scope(import_scope, &import_allowed);
            for (sym, entry) in &imported_entries {
                if exports.contains(sym) && seen_syms.insert(*sym) {
                    all_mod_entries.push((*sym, entry.clone()));
                }
            }
            let available: HashSet<SymbolId> = all_mod_entries
                .iter()
                .map(|(s, _)| *s)
                .chain(local_macro_helpers.iter().map(|(s, _)| *s))
                .collect();
            let mut reported = HashSet::new();
            for &(sym, span) in &export_specs {
                if !available.contains(&sym) && reported.insert(sym) {
                    diags.error(format!("cannot export undefined symbol `{}`", syms.resolve(sym)), span);
                }
            }
        }
        let main_sym = syms.intern("main");
        let mut exported_type_ids: HashSet<flisp_ir::TypeId> = HashSet::new();
        let mut exported_proto_ids: HashSet<ProtocolId> = HashSet::new();
        if has_export_decl {
            for (sym, entry) in &all_mod_entries {
                if exports.contains(sym) {
                    match entry {
                        BindingEntry::Type(tid) => {
                            // Opaque types MUST NOT auto-export their constructors/getters/setters!
                            if !matches!(self.type_defs.get(tid.0 as usize).map(|d| &d.kind), Some(TypeDefKind::Opaque { .. })) {
                                exported_type_ids.insert(*tid);
                            }
                        }
                        BindingEntry::Protocol(pid) => {
                            exported_proto_ids.insert(*pid);
                        }
                        _ => {}
                    }
                }
            }
            // When re-exporting an imported nominal type or protocol, also re-export its
            // bare associated constructors, field accessors/mutators, and protocol methods.
            if !exported_type_ids.is_empty() || !exported_proto_ids.is_empty() {
                for (sym, entry) in &imported_entries {
                    let is_bare_associated = match entry {
                        BindingEntry::RecordCtor(tid) if exported_type_ids.contains(tid) => {
                            self.type_defs.get(tid.0 as usize).is_some_and(|td| {
                                syms.resolve(*sym) == format!("make-{}", syms.resolve(td.name))
                            })
                        }
                        BindingEntry::FieldGet(tid, idx) if exported_type_ids.contains(tid) => {
                            self.type_defs.get(tid.0 as usize).is_some_and(|td| {
                                matches!(&td.kind, TypeDefKind::Record(rec)
                                    if rec.fields.get(*idx).is_some_and(|f| {
                                        syms.resolve(*sym) == format!("{}-{}", syms.resolve(td.name), syms.resolve(f.name))
                                    }))
                            })
                        }
                        BindingEntry::FieldSet(tid, idx) if exported_type_ids.contains(tid) => {
                            self.type_defs.get(tid.0 as usize).is_some_and(|td| {
                                matches!(&td.kind, TypeDefKind::Record(rec)
                                    if rec.fields.get(*idx).is_some_and(|f| {
                                        syms.resolve(*sym) == format!("set-{}-{}!", syms.resolve(td.name), syms.resolve(f.name))
                                    }))
                            })
                        }
                        BindingEntry::VariantCtor { type_id, tag, .. } if exported_type_ids.contains(type_id) => {
                            self.type_defs.get(type_id.0 as usize).is_some_and(|td| {
                                matches!(&td.kind, TypeDefKind::Sum(sum)
                                    if sum.variants.iter().find(|v| v.tag == *tag).is_some_and(|v| v.name == *sym))
                            })
                        }
                        BindingEntry::ProtocolMethod { proto_id, method_idx, .. }
                            if exported_proto_ids.contains(proto_id) =>
                        {
                            self.protocol_defs.get(proto_id.0 as usize).is_some_and(|pd| {
                                pd.methods.get(*method_idx).is_some_and(|m| m.name == *sym)
                            })
                        }
                        _ => false,
                    };
                    if is_bare_associated && seen_syms.insert(*sym) {
                        all_mod_entries.push((*sym, entry.clone()));
                    }
                }
            }
        }
        all_mod_entries.sort_by_key(|(symbol, _)| *symbol);
        let mut public_defs = HashSet::new();
        let exported_entries: Vec<(SymbolId, BindingEntry)> = all_mod_entries
            .into_iter()
            .filter(|(sym, entry)| {
                if !has_export_decl {
                    if *sym == main_sym {
                        return false;
                    }
                    // Implicit default exports must never leak opaque type internals.
                    let is_opaque_internal = match entry {
                        BindingEntry::RecordCtor(tid)
                        | BindingEntry::FieldGet(tid, _)
                        | BindingEntry::FieldSet(tid, _)
                        | BindingEntry::VariantCtor { type_id: tid, .. } => matches!(
                            self.type_defs.get(tid.0 as usize).map(|d| &d.kind),
                            Some(TypeDefKind::Opaque { .. })
                        ),
                        _ => false,
                    };
                    !is_opaque_internal
                } else {
                    exports.contains(sym)
                        || match entry {
                            BindingEntry::RecordCtor(tid)
                            | BindingEntry::FieldGet(tid, _)
                            | BindingEntry::FieldSet(tid, _)
                            | BindingEntry::VariantCtor { type_id: tid, .. } => {
                                exported_type_ids.contains(tid)
                            }
                            BindingEntry::ProtocolMethod { proto_id, .. } => {
                                exported_proto_ids.contains(proto_id)
                            }
                            _ => false,
                        }
                }
            })
            .inspect(|(_, entry)| if let BindingEntry::Global(id) = entry { public_defs.insert(*id); })
            .collect();
        let exported_helpers: Vec<(SymbolId, Syntax)> = local_macro_helpers
            .into_iter()
            .filter(|(sym, _)| {
                if !has_export_decl {
                    *sym != main_sym
                } else {
                    exports.contains(sym)
                }
            })
            .collect();
        self.module_macro_helpers.insert(module_index, exported_helpers);
        let mod_sym = syms.intern(declared_mod_name.as_deref().unwrap_or(module_name));
        self.module_exports.insert(module_index, exported_entries);

        // Compute deterministic build cache fingerprint (includes target + compile-time file inputs!)
        let mut h = Sha256::new();
        h.update_str(module_name);
        h.update_str(self.config.target.triple_str());
        for (path, bytes) in &self.read_files {
            h.update_str(path);
            h.update(bytes);
        }
        let cache_fingerprint = h.finalize();
        let compile_time_files = self.read_files.iter().map(|(p, _)| p.clone()).collect();

        let mut exports: Vec<_> = exports.into_iter().collect();
        exports.sort_unstable();
        ExpandOutput {
            module: CoreModule {
                id: ModuleId(0),
                name: mod_sym,
                imports,
                exports,
                type_defs: self.type_defs.clone(),
                type_functions: self.type_functions.clone(),
                protocol_defs: self.protocol_defs.clone(),
                protocol_impls: self.protocol_impls.clone(),
                defs,
            },
            cache_fingerprint,
            compile_time_files,
            public_definitions: public_defs,
            imported_definitions: HashMap::new(),
            runtime_imports: Vec::new(),
            interface_bindings: Vec::new(),
            external_declarations: Vec::new(),
            initialized_interfaces: HashSet::new(),
            concurrency_required: false,
        }
    }

    fn register_defmacro(
        &mut self,
        items: &[Syntax],
        span: Span,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        // (defmacro name (p1 p2 ...) body) or (defmacro name (p1 . rest) body)
        if items.len() != 4 {
            diags.push(
                Diagnostic::error("`defmacro` expects `(defmacro name (params...) body)`")
                    .with_code("E0122")
                    .with_span(span, ""),
            );
            return;
        }
        let Some(name_sym) = items[1].as_symbol() else {
            diags.error("macro name must be an identifier", items[1].span());
            return;
        };
        let mut params = Vec::new();
        let mut rest_param = None;
        match items[2].kind() {
            SyntaxKind::Nil => {}
            SyntaxKind::List(ps) => {
                for p in ps.iter() {
                    if let Some(s) = p.as_symbol() {
                        params.push(s);
                    } else {
                        diags.error("macro parameter must be an identifier", p.span());
                    }
                }
            }
            SyntaxKind::DottedList(ps, tail) => {
                for p in ps.iter() {
                    if let Some(s) = p.as_symbol() {
                        params.push(s);
                    }
                }
                rest_param = tail.as_symbol();
            }
            SyntaxKind::Symbol(s) => {
                rest_param = Some(*s);
            }
            _ => {
                diags.error("invalid macro parameter list", items[2].span());
                return;
            }
        }
        let mid = MacroId(self.macros.len() as u32);
        self.macros.push(MacroDef {
            name: name_sym,
            params,
            rest_param,
            body: items[3].clone(),
            def_site: span,
            def_scopes: items[1].scopes().clone(),
        });
        self.store
            .add(name_sym, items[1].scopes().clone(), BindingEntry::Macro(mid));
        let _ = syms;
    }

    fn register_record(
        &mut self,
        items: &[Syntax],
        span: Span,
        pending_fields: &mut Vec<(TypeId, Vec<Syntax>)>,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        // (record Name (field Type) (mut field2 Type2) ...)
        // or (record (Name T1 T2) (field Type) ...)
        if items.len() < 2 {
            diags.error("`record` expects name and fields", span);
            return;
        }
        let (name_sym, name_scopes, type_params) = if let Some(s) = items[1].as_symbol() {
            (s, items[1].scopes().clone(), vec![])
        } else if let Some(hdr) = items[1].as_list() {
            if let Some(s) = hdr.first().and_then(|x| x.as_symbol()) {
                (s, hdr[0].scopes().clone(), hdr[1..].iter().filter_map(|x| x.as_symbol()).collect())
            } else {
                diags.error("invalid `record` header", items[1].span());
                return;
            }
        } else {
            diags.error("invalid `record` name", items[1].span());
            return;
        };

        let type_id = flisp_ir::TypeId(self.type_defs.len() as u32);
        self.store
            .add(name_sym, name_scopes.clone(), BindingEntry::Type(type_id));
        // Constructor binding: `make-<Name>`
        let ctor_name = syms.intern(&format!("make-{}", syms.resolve(name_sym)));
        self.store
            .add(ctor_name, name_scopes.clone(), BindingEntry::RecordCtor(type_id));

        let mut fields = Vec::new();
        let mut field_syntax = Vec::new();
        let mut has_mut = false;
        for f_syn in &items[2..] {
            let Some(fl) = f_syn.as_list() else {
                diags.error("record field must be `(name Type)` or `(mut name Type)`", f_syn.span());
                continue;
            };
            let (mutable, fname_syn, fty_syn) = if fl.len() == 3
                && fl[0].as_symbol().map(|s| syms.resolve(s) == "mut").unwrap_or(false)
            {
                has_mut = true;
                (true, &fl[1], &fl[2])
            } else if fl.len() == 2 {
                (false, &fl[0], &fl[1])
            } else {
                diags.error("record field must be `(name Type)` or `(mut name Type)`", f_syn.span());
                continue;
            };
            let Some(fname) = fname_syn.as_symbol() else {
                diags.error("field name must be an identifier", fname_syn.span());
                continue;
            };
            field_syntax.push(fty_syn.clone());
            let fidx = fields.len();
            // Register accessor `<Record>-<field>` and mutator `set-<Record>-<field>!`
            let acc_sym = syms.intern(&format!(
                "{}-{}",
                syms.resolve(name_sym),
                syms.resolve(fname)
            ));
            self.store
                .add(acc_sym, name_scopes.clone(), BindingEntry::FieldGet(type_id, fidx));
            if mutable {
                let set_sym = syms.intern(&format!(
                    "set-{}-{}!",
                    syms.resolve(name_sym),
                    syms.resolve(fname)
                ));
                self.store
                    .add(set_sym, name_scopes.clone(), BindingEntry::FieldSet(type_id, fidx));
            }
            fields.push(FieldDef {
                name: fname,
                ty: Type::Any,
                mutable,
            });
        }

        self.type_defs.push(TypeDef {
            id: type_id,
            name: name_sym,
            identity: Fingerprint::ZERO, // Assigned after the module name is known.
            abi_identity: Fingerprint::ZERO,
            type_params,
            kind: TypeDefKind::Record(RecordDef { fields }),
            derived_eq: true,
            is_sendable: !has_mut,
        });
        pending_fields.push((type_id, field_syntax));
    }

    fn register_data(
        &mut self,
        items: &[Syntax],
        span: Span,
        pending_fields: &mut Vec<(TypeId, Vec<Syntax>)>,
        diags: &mut DiagnosticBag,
    ) {
        // (data Name (Variant1 T1 ...) (Variant2)) or (data (Name T) ...)
        if items.len() < 2 {
            diags.error("`data` expects type name and variants", span);
            return;
        }
        let (name_sym, name_scopes, type_params) = if let Some(s) = items[1].as_symbol() {
            (s, items[1].scopes().clone(), vec![])
        } else if let Some(hdr) = items[1].as_list() {
            if let Some(s) = hdr.first().and_then(|x| x.as_symbol()) {
                (s, hdr[0].scopes().clone(), hdr[1..].iter().filter_map(|x| x.as_symbol()).collect())
            } else {
                diags.error("invalid `data` header", items[1].span());
                return;
            }
        } else {
            diags.error("invalid `data` name", items[1].span());
            return;
        };

        let type_id = flisp_ir::TypeId(self.type_defs.len() as u32);
        self.store
            .add(name_sym, name_scopes.clone(), BindingEntry::Type(type_id));

        let mut variants = Vec::new();
        let mut field_syntax = Vec::new();
        for v_syn in &items[2..] {
            let (vname, vfields) = if let Some(s) = v_syn.as_symbol() {
                (s, vec![])
            } else if let Some(vl) = v_syn.as_list() {
                let Some(s) = vl.first().and_then(|x| x.as_symbol()) else {
                    diags.error("variant must start with name", v_syn.span());
                    continue;
                };
                field_syntax.extend_from_slice(&vl[1..]);
                (s, vec![Type::Any; vl.len() - 1])
            } else {
                diags.error("invalid `data` variant", v_syn.span());
                continue;
            };
            let tag = variants.len() as u32;
            self.store.add(
                vname,
                name_scopes.clone(),
                BindingEntry::VariantCtor {
                    type_id,
                    tag,
                    arity: vfields.len(),
                },
            );
            variants.push(VariantDef {
                name: vname,
                tag,
                fields: vfields,
            });
        }

        self.type_defs.push(TypeDef {
            id: type_id,
            name: name_sym,
            identity: Fingerprint::ZERO, // Assigned after the module name is known.
            abi_identity: Fingerprint::ZERO,
            type_params,
            kind: TypeDefKind::Sum(SumDef { variants }),
            derived_eq: true,
            is_sendable: true,
        });
        pending_fields.push((type_id, field_syntax));
    }

    fn register_opaque(
        &mut self,
        items: &[Syntax],
        span: Span,
        pending_fields: &mut Vec<(TypeId, Vec<Syntax>)>,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        if items.len() < 2 || items.len() > 3 {
            diags.error("`opaque` expects `(opaque Name [Underlying])` or `(opaque (Name T ...) [Underlying])`", span);
            return;
        }
        let (name_sym, name_scopes, type_params) = if let Some(s) = items[1].as_symbol() {
            (s, items[1].scopes().clone(), Vec::new())
        } else if let Some(hdr) = items[1].as_list() {
            if hdr.is_empty() {
                diags.error("`opaque` header cannot be empty", items[1].span());
                return;
            }
            let Some(s) = hdr[0].as_symbol() else {
                diags.error("`opaque` name must be identifier", hdr[0].span());
                return;
            };
            let mut tparams = Vec::new();
            for p in &hdr[1..] {
                if let Some(ps) = p.as_symbol() {
                    tparams.push(ps);
                } else {
                    diags.error("`opaque` type parameter must be identifier", p.span());
                }
            }
            (s, hdr[0].scopes().clone(), tparams)
        } else {
            diags.error("`opaque` name must be identifier or `(Name T ...)`", items[1].span());
            return;
        };
        let type_id = flisp_ir::TypeId(self.type_defs.len() as u32);
        self.current_module_opaque_types.insert(type_id);
        self.store
            .add(name_sym, name_scopes.clone(), BindingEntry::Type(type_id));
        if items.len() == 2 {
            self.type_defs.push(TypeDef {
                id: type_id,
                name: name_sym,
                identity: Fingerprint::ZERO,
                abi_identity: Fingerprint::ZERO,
                type_params,
                kind: TypeDefKind::Opaque { underlying: None },
                derived_eq: false,
                is_sendable: false,
            });
            return;
        }
        let under = &items[2];
        let name_str = syms.resolve(name_sym).to_owned();
        let mut field_syntax = Vec::new();
        let under_core = under.as_list().and_then(|ul| ul.first()).and_then(|h_syn| {
            let h = h_syn.as_symbol()?;
            match self.store.resolve(h, h_syn.scopes(), h_syn.span(), syms) {
                Ok(Some(BindingEntry::Core(c))) => Some(c),
                _ => None,
            }
        });
        let underlying_kind = if let Some(ul) = under.as_list()
            && matches!(under_core, Some(CoreForm::Record))
        {
            let mut fields = Vec::new();
            for f in &ul[1..] {
                let Some(fl) = f.as_list() else {
                    diags.error("opaque record field must be `(name Type)` or `(mut name Type)`", f.span());
                    continue;
                };
                let (mutable, fname_syn, fty_syn) = if fl.len() == 3
                    && fl[0].as_symbol().map(|s| syms.resolve(s) == "mut").unwrap_or(false)
                {
                    (true, &fl[1], &fl[2])
                } else if fl.len() == 2 {
                    (false, &fl[0], &fl[1])
                } else {
                    diags.error("opaque record field must be `(name Type)` or `(mut name Type)`", f.span());
                    continue;
                };
                let Some(fname) = fname_syn.as_symbol() else {
                    diags.error("field name must be identifier", fname_syn.span());
                    continue;
                };
                let idx = fields.len();
                let fname_str = syms.resolve(fname).to_owned();
                fields.push(FieldDef { name: fname, ty: Type::Any, mutable });
                field_syntax.push(fty_syn.clone());
                let getter = syms.intern(&format!("{name_str}-{fname_str}"));
                self.store.add(getter, name_scopes.clone(), BindingEntry::FieldGet(type_id, idx));
                if mutable {
                    let setter = syms.intern(&format!("set-{name_str}-{fname_str}!"));
                    self.store.add(setter, name_scopes.clone(), BindingEntry::FieldSet(type_id, idx));
                }
            }
            let ctor = syms.intern(&format!("make-{name_str}"));
            self.store.add(ctor, name_scopes, BindingEntry::RecordCtor(type_id));
            TypeDefKind::Record(RecordDef { fields })
        } else if let Some(ul) = under.as_list()
            && matches!(under_core, Some(CoreForm::Data))
        {
            let mut variants = Vec::new();
            for v in &ul[1..] {
                if let Some(vsym) = v.as_symbol() {
                    let tag = variants.len() as u32;
                    variants.push(VariantDef { name: vsym, tag, fields: Vec::new() });
                    self.store.add(
                        vsym,
                        v.scopes().clone(),
                        BindingEntry::VariantCtor { type_id, tag, arity: 0 },
                    );
                } else if let Some(vl) = v.as_list() {
                    if vl.is_empty() {
                        continue;
                    }
                    let Some(vsym) = vl[0].as_symbol() else {
                        diags.error("variant name must be identifier", vl[0].span());
                        continue;
                    };
                    let tag = variants.len() as u32;
                    let arity = vl.len() - 1;
                    for fs in &vl[1..] {
                        field_syntax.push(fs.clone());
                    }
                    variants.push(VariantDef {
                        name: vsym,
                        tag,
                        fields: vec![Type::Any; arity],
                    });
                    self.store.add(
                        vsym,
                        vl[0].scopes().clone(),
                        BindingEntry::VariantCtor { type_id, tag, arity },
                    );
                } else {
                    diags.error("invalid variant in opaque `data`", v.span());
                }
            }
            TypeDefKind::Sum(SumDef { variants })
        } else {
            // Newtype wrapper: `(opaque Name UnderlyingType)` -> single-field immutable record
            let val_sym = syms.intern("value");
            field_syntax.push(under.clone());
            let ctor = syms.intern(&format!("make-{name_str}"));
            self.store.add(ctor, name_scopes.clone(), BindingEntry::RecordCtor(type_id));
            let getter = syms.intern(&format!("{name_str}-value"));
            self.store.add(getter, name_scopes, BindingEntry::FieldGet(type_id, 0));
            TypeDefKind::Record(RecordDef {
                fields: vec![FieldDef { name: val_sym, ty: Type::Any, mutable: false }],
            })
        };
        let is_sendable = match &underlying_kind {
            TypeDefKind::Record(rec) => rec.fields.iter().all(|f| !f.mutable),
            _ => true,
        };
        self.type_defs.push(TypeDef {
            id: type_id,
            name: name_sym,
            identity: Fingerprint::ZERO,
            abi_identity: Fingerprint::ZERO,
            type_params,
            kind: TypeDefKind::Opaque { underlying: Some(Box::new(underlying_kind)) },
            derived_eq: false,
            is_sendable,
        });
        pending_fields.push((type_id, field_syntax));
    }

    fn register_deftype(
        &mut self,
        items: &[Syntax],
        span: Span,
        pending: &mut Vec<PendingTypeFunction>,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        if items.len() != 4 {
            diags.push(
                Diagnostic::error("`deftype` expects `(deftype Name (params...) Body)`")
                    .with_code("E0125")
                    .with_span(span, ""),
            );
            return;
        }
        let Some(name) = items[1].as_symbol() else {
            diags.error("`deftype` name must be an identifier", items[1].span());
            return;
        };
        let Some(param_syntax) = items[2].as_list() else {
            diags.error("`deftype` parameters must be a list", items[2].span());
            return;
        };
        let mut params = Vec::with_capacity(param_syntax.len());
        let mut names = HashSet::new();
        for param in param_syntax {
            let (ident, kind) = if param.as_symbol().is_some() {
                (param, TypeParamKind::Type)
            } else if let Some([ident, ty]) = param.as_list() {
                let kind = match ty.as_symbol().map(|sym| syms.resolve(sym)) {
                    Some("I64") => TypeParamKind::I64,
                    Some("Bool") => TypeParamKind::Bool,
                    _ => {
                        diags.error("`deftype` value parameter kind must be `I64` or `Bool`", ty.span());
                        return;
                    }
                };
                (ident, kind)
            } else {
                diags.error("`deftype` parameter must be a type name or `(name I64)` / `(name Bool)`", param.span());
                return;
            };
            let Some(param_name) = ident.as_symbol() else {
                diags.error("`deftype` parameter name must be an identifier", ident.span());
                return;
            };
            if !names.insert(param_name) {
                diags.error("duplicate `deftype` parameter", ident.span());
                return;
            }
            params.push((TypeFunctionParam { name: param_name, kind }, ident.scopes().clone()));
        }
        let idx = self.type_functions.len() + pending.len();
        pending.push(PendingTypeFunction { name, params, body: items[3].clone(), span });
        self.store.add(name, items[1].scopes().clone(), BindingEntry::TypeFunction(idx));
    }

    fn register_defprotocol(
        &mut self,
        items: &[Syntax],
        span: Span,
        module_name: &str,
        occurrences: &mut HashMap<SymbolId, u32>,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        // (defprotocol (ProtoName T) (method1 (-> (T ...) Ret [! Eff])) ...)
        if items.len() < 3 {
            diags.push(
                Diagnostic::error("`defprotocol` expects `(defprotocol (Name T) (method (-> (T ...) Ret)) ...)`")
                    .with_code("E0126")
                    .with_span(span, ""),
            );
            return;
        }
        let Some(hdr) = items[1].as_list() else {
            diags.error("`defprotocol` header must be `(ProtoName TypeParam)`", items[1].span());
            return;
        };
        if hdr.len() != 2 {
            diags.error("`defprotocol` header expects `(ProtoName TypeParam)`", items[1].span());
            return;
        }
        let (Some(proto_name), Some(type_param)) = (hdr[0].as_symbol(), hdr[1].as_symbol()) else {
            diags.error("`defprotocol` name and type parameter must be identifiers", items[1].span());
            return;
        };
        let occ = occurrences.entry(proto_name).or_insert(0);
        let identity = ProtocolDef::declaration_identity(module_name, syms.resolve(proto_name), *occ);
        *occ += 1;
        // If an earlier `.fli` import already registered this protocol by declaration identity,
        // reuse its `ProtocolId` and method `BindingId`s so source and `.fli` impls share identity!
        let existing_idx = self.protocol_defs.iter().position(|p| p.identity == identity);
        let proto_id = match existing_idx {
            Some(idx) => ProtocolId(idx as u32),
            None => ProtocolId(self.protocol_defs.len() as u32),
        };
        self.store.add(
            proto_name,
            hdr[0].scopes().clone(),
            BindingEntry::Protocol(proto_id),
        );

        self.active_type_params.push(type_param);
        let mut methods = Vec::new();
        let mut names = HashSet::new();
        for m_syn in &items[2..] {
            let Some(m_items) = m_syn.as_list() else {
                diags.error("protocol method must be `(method-name (-> (Params...) Ret))`", m_syn.span());
                continue;
            };
            if m_items.len() != 2 {
                diags.error("protocol method expects `(method-name FnType)`", m_syn.span());
                continue;
            }
            let Some(m_name) = m_items[0].as_symbol() else {
                diags.error("protocol method name must be an identifier", m_items[0].span());
                continue;
            };
            if !names.insert(m_name) {
                diags.error("duplicate protocol method", m_items[0].span());
                continue;
            }
            let Some(m_ty) = self.parse_type_expr(&m_items[1], syms, diags) else {
                continue;
            };
            let TypeExpr::Fn {
                params,
                arity,
                rest,
                ret,
                effects,
                ..
            } = m_ty
            else {
                diags.error(
                    "protocol method signature must be a function type `(-> (Params...) Ret)` or `(Fn (Params...) Ret)`",
                    m_items[1].span(),
                );
                continue;
            };
            let src_idx = methods.len();
            let (method_idx, bid) = if let Some(idx) = existing_idx {
                let existing = &self.protocol_defs[idx];
                if let Some(pos) = existing.methods.iter().position(|m| m.name == m_name) {
                    if pos != src_idx {
                        diags.error(
                            format!(
                                "protocol `{}` method `{}` order does not match compiled `.fli` interface",
                                syms.resolve(proto_name),
                                syms.resolve(m_name)
                            ),
                            m_syn.span(),
                        );
                    }
                    let rest_opt = rest.as_deref().cloned();
                    if !compiled_import::protocol_method_sig_eq(
                        &existing.methods[pos],
                        existing.type_param,
                        &params,
                        &arity,
                        &rest_opt,
                        &ret,
                        &effects,
                        type_param,
                        &self.type_functions,
                    ) {
                        diags.error(
                            format!(
                                "protocol `{}` method `{}` signature does not match compiled `.fli` interface",
                                syms.resolve(proto_name),
                                syms.resolve(m_name)
                            ),
                            m_syn.span(),
                        );
                    }
                    (pos, existing.methods[pos].binding_id)
                } else {
                    diags.error(
                        format!(
                            "protocol `{}` method `{}` is not present in compiled `.fli` interface",
                            syms.resolve(proto_name),
                            syms.resolve(m_name)
                        ),
                        m_syn.span(),
                    );
                    continue;
                }
            } else {
                (src_idx, self.store.fresh_binding_id())
            };
            self.store.add(
                m_name,
                m_items[0].scopes().clone(),
                BindingEntry::ProtocolMethod {
                    proto_id,
                    method_idx,
                    binding_id: bid,
                },
            );
            methods.push(ProtocolMethodDef {
                name: m_name,
                binding_id: bid,
                params,
                arity,
                rest: rest.map(|ty| *ty),
                ret: *ret,
                effects,
                span: m_syn.span(),
            });
        }

        self.active_type_params.pop();
        if let Some(idx) = existing_idx {
            if self.protocol_defs[idx].methods.len() != methods.len() {
                diags.error(
                    format!(
                        "protocol `{}` method count ({}) does not match compiled `.fli` interface ({})",
                        syms.resolve(proto_name),
                        methods.len(),
                        self.protocol_defs[idx].methods.len()
                    ),
                    span,
                );
            }
        } else {
            self.protocol_defs.push(ProtocolDef {
                id: proto_id,
                identity,
                name: proto_name,
                type_param,
                methods,
                span,
            });
        }
    }

    fn collect_free_type_params_in_expr(
        te: &TypeExpr,
        syms: &SymbolInterner,
        out: &mut Vec<SymbolId>,
        diags: &mut DiagnosticBag,
    ) {
        match te {
            TypeExpr::Named(sym, sp) => {
                let name = syms.resolve(*sym);
                if is_builtin_type_name(name) {
                    return;
                }
                // Only single-letter uppercase names (T, A, B, K, V, ...) are implicit free type params;
                // multi-character unknown names (e.g. typos like `Strng`) are diagnosed!
                if name.len() == 1 && name.as_bytes()[0].is_ascii_uppercase() {
                    if !out.contains(sym) {
                        out.push(*sym);
                    }
                } else {
                    diags.error(format!("unknown type `{name}` in `defimpl` header"), *sp);
                }
            }
            TypeExpr::Qualified { module, name, span } => {
                diags.error(
                    format!("unknown type `{}::{}` in `defimpl` header", syms.resolve(*module), syms.resolve(*name)),
                    *span,
                );
            }
            TypeExpr::Nominal(..) | TypeExpr::TypeFn(..) | TypeExpr::Value(_) => {}
            TypeExpr::App(_, args, _) => {
                for a in args {
                    Self::collect_free_type_params_in_expr(a, syms, out, diags);
                }
            }
            TypeExpr::Fn { params, rest, ret, .. } => {
                for p in params {
                    Self::collect_free_type_params_in_expr(p, syms, out, diags);
                }
                if let Some(r) = rest {
                    Self::collect_free_type_params_in_expr(r, syms, out, diags);
                }
                Self::collect_free_type_params_in_expr(ret, syms, out, diags);
            }
            TypeExpr::If { then_ty, else_ty, .. } => {
                Self::collect_free_type_params_in_expr(then_ty, syms, out, diags);
                Self::collect_free_type_params_in_expr(else_ty, syms, out, diags);
            }
            TypeExpr::Let { body, .. } => Self::collect_free_type_params_in_expr(body, syms, out, diags),
        }
    }

    fn resolve_protocol_reference(
        &self,
        syntax: &Syntax,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<ProtocolId> {
        if let Some(symbol) = self.reference_symbol(syntax, syms) {
            match self.store.resolve(symbol, syntax.scopes(), syntax.span(), syms) {
                Ok(Some(BindingEntry::Protocol(id))) => return Some(id),
                Ok(_) => {}
                Err(diag) => {
                    diags.push(diag.with_origin(syntax.origin()));
                    return None;
                }
            }
        }
        let name = match syntax.kind() {
            SyntaxKind::Symbol(symbol) => syms.resolve(*symbol).to_owned(),
            SyntaxKind::QualifiedSymbol { module, name } => {
                format!("{}::{}", syms.resolve(*module), syms.resolve(*name))
            }
            _ => {
                diags.error("expected a protocol identifier", syntax.span());
                return None;
            }
        };
        diags.push(Diagnostic::error(format!("unknown protocol `{name}`"))
            .with_code("E0128")
            .with_span(syntax.span(), "")
            .with_origin(syntax.origin()));
        None
    }

    fn register_defimpl(
        &mut self,
        items: &[Syntax],
        span: Span,
        owner_mod: SymbolId,
        pending_defs: &mut Vec<PendingDef>,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) {
        // Supports both:
        //   (defimpl (ProtoName TargetType) (defn ...) ...)
        //   (defimpl ((T Eq) (U Hash)) (ProtoName TargetType) (defn ...) ...)
        if items.len() < 2 {
            diags.push(
                Diagnostic::error("`defimpl` expects `(defimpl [(TypeParams...)] (Protocol TargetType) (defn method ...) ...)`")
                    .with_code("E0127")
                    .with_span(span, ""),
            );
            return;
        }
        let mut type_params = Vec::new();
        let mut protocol_bounds: Vec<(u32, Syntax)> = Vec::new();
        let mut resolved_protocol_bounds: Vec<(u32, ProtocolId)> = Vec::new();
        let is_defn_head = |store: &BindingStore, syn: &Syntax, syms: &SymbolInterner| -> bool {
            syn.as_symbol().is_some_and(|s| {
                matches!(
                    store.resolve(s, syn.scopes(), syn.span(), syms),
                    Ok(Some(BindingEntry::Core(CoreForm::Defn)))
                )
            })
        };
        let (hdr_idx, explicit_params) = if items.len() >= 3
            && items[1].as_list().is_some_and(|l| {
                // Distinguish generic param list `((T Eq) ...)` / `(T U)` from `(Protocol Target)`:
                // if items[2] is a 2-element list whose head is NOT `defn`, then items[1] is the generic header!
                items[2].as_list().is_some_and(|m| m.len() == 2 && !is_defn_head(&self.store, &m[0], syms)) && !l.is_empty()
            })
        {
            let gp_list = items[1].as_list().unwrap();
            for gp in gp_list {
                if let Some(psym) = gp.as_symbol() {
                    type_params.push(psym);
                } else if let Some(bl) = gp.as_list() {
                    if bl.len() < 2 {
                        diags.error("`defimpl` generic bound expects `(T Protocol ...)`", gp.span());
                        continue;
                    }
                    let Some(psym) = bl[0].as_symbol() else {
                        diags.error("generic parameter name must be identifier", bl[0].span());
                        continue;
                    };
                    let param_idx = type_params.len() as u32;
                    type_params.push(psym);
                    for bound_syn in &bl[1..] {
                        if let Some(bound_proto) = self.resolve_protocol_reference(bound_syn, syms, diags) {
                            if resolved_protocol_bounds.contains(&(param_idx, bound_proto)) {
                                diags.error("duplicate protocol bound", bound_syn.span());
                            } else {
                                resolved_protocol_bounds.push((param_idx, bound_proto));
                                protocol_bounds.push((param_idx, bound_syn.clone()));
                            }
                        }
                    }
                } else {
                    diags.error("invalid `defimpl` generic parameter", gp.span());
                }
            }
            (2usize, true)
        } else {
            (1usize, false)
        };
        let Some(hdr) = items[hdr_idx].as_list() else {
            diags.error("`defimpl` header must be `(Protocol TargetType)`", items[hdr_idx].span());
            return;
        };
        if hdr.len() != 2 {
            diags.error("`defimpl` header expects `(Protocol TargetType)`", items[hdr_idx].span());
            return;
        }
        let Some(proto_id) = self.resolve_protocol_reference(&hdr[0], syms, diags) else {
            return;
        };
        let saved_active = std::mem::replace(&mut self.active_type_params, type_params.clone());
        let target_type = if explicit_params {
            self.parse_type_expr_in(&hdr[1], TypeParseContext { pending: &[], check_names: true }, syms, diags)
        } else {
            self.parse_type_expr(&hdr[1], syms, diags)
        };
        self.active_type_params = saved_active;
        let Some(target_type) = target_type else {
            return;
        };
        if !explicit_params {
            Self::collect_free_type_params_in_expr(&target_type, syms, &mut type_params, diags);
        }

        let proto_name_str = syms.resolve(self.protocol_defs[proto_id.0 as usize].name).to_owned();
        let count_entry = self.module_impl_counts.entry(owner_mod).or_insert(0);
        let impl_idx = *count_entry;
        *count_entry += 1;
        let mut method_bindings = Vec::new();
        let mut method_names = HashSet::new();

        for mform in &items[hdr_idx + 1..] {
            let Some(mitems) = mform.as_list() else {
                diags.error("`defimpl` body must contain `(defn method-name ...)` definitions", mform.span());
                continue;
            };
            if mitems.len() < 4 || !is_defn_head(&self.store, &mitems[0], syms) {
                diags.error("`defimpl` method expects `(defn name (params...) [Ret] body...)`", mform.span());
                continue;
            }
            let Some(m_name) = mitems[1].as_symbol() else {
                diags.error("`defimpl` method name must be an identifier", mitems[1].span());
                continue;
            };
            if !method_names.insert(m_name) {
                diags.error("duplicate implementation method", mitems[1].span());
                continue;
            }
            let fn_sym = syms.intern("fn");
            let fn_head = Syntax::symbol(
                fn_sym,
                mform.span(),
                mform.origin(),
                ScopeSet::from_iter([self.core_scope]),
            );
            let mut fn_items = vec![fn_head, mitems[2].clone()];
            fn_items.extend_from_slice(&mitems[3..]);
            let fn_syn = Syntax::list(fn_items, mform.span(), mform.origin(), mform.scopes().clone());

            let bid = self.store.fresh_binding_id();
            let mangled = syms.intern(&format!(
                "__impl${proto_name_str}${impl_idx}${}",
                syms.resolve(m_name)
            ));
            self.protocol_impl_origins.insert(bid, (owner_mod, mangled));
            pending_defs.push(PendingDef {
                id: bid, name: mangled, type_params: type_params.clone(), protocol_bounds: protocol_bounds.clone(),
                ty: None, init: fn_syn, span: mform.span(),
            });
            method_bindings.push((m_name, bid));
        }

        self.protocol_impls.push(ProtocolImpl {
            proto_id,
            type_params,
            protocol_bounds: resolved_protocol_bounds,
            target_type,
            method_bindings,
            span,
        });
    }

    /// Repeatedly expand macro applications at the head of `form` using Flatt's scope-flip hygiene!
    /// Tracks cumulative macro depth starting from `base_depth` so guarded recursive macros
    /// (e.g. `(defmacro m () #'(begin (m)))`) terminate deterministically with `E0106`.
    fn maybe_expand_macro(
        &mut self,
        form: &Syntax,
        base_depth: usize,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> Option<(Syntax, usize)> {
        const MAX_MACRO_EXPANSION_DEPTH: usize = 256;
        const MAX_TOTAL_MACRO_EXPANSIONS: usize = 32_768;
        let mut cur = form.clone();
        let mut depth = base_depth;
        loop {
            let Some(items) = cur.as_list() else {
                return Some((cur, depth));
            };
            if items.is_empty() {
                return Some((cur, depth));
            }
            let Some(head_sym) = self.reference_symbol(&items[0], syms) else {
                return Some((cur, depth));
            };
            let entry = match self
                .store
                .resolve(head_sym, items[0].scopes(), items[0].span(), syms)
            {
                Ok(e) => e,
                Err(d) => {
                    diags.push(d);
                    return None;
                }
            };
            let Some(BindingEntry::Macro(mid)) = entry else {
                return Some((cur, depth));
            };
            if depth >= MAX_MACRO_EXPANSION_DEPTH {
                diags.push(
                    Diagnostic::error(format!(
                        "macro expansion depth limit exceeded ({MAX_MACRO_EXPANSION_DEPTH})"
                    ))
                    .with_code("E0106")
                    .with_span(form.span(), ""),
                );
                return None;
            }
            if self.total_macro_expansions >= MAX_TOTAL_MACRO_EXPANSIONS {
                diags.push(
                    Diagnostic::error(format!(
                        "macro expansion budget exceeded ({MAX_TOTAL_MACRO_EXPANSIONS} total invocations)"
                    ))
                    .with_code("E0106")
                    .with_span(form.span(), ""),
                );
                return None;
            }
            depth += 1;
            self.total_macro_expansions += 1;
            let mdef = self.macros[mid.0 as usize].clone();
            // Flatt's scope-flip algorithm:
            // 1. Allocate fresh introduction scope `intro_scope`
            // 2. Flip `intro_scope` on every argument (marks use-site syntax)
            // 3. Evaluate macro transformer -> returns syntax containing def-site + use-site pieces
            // 4. Flip `intro_scope` on result -> use-site pieces cancel out, template-introduced pieces keep `intro_scope`!
            let intro_scope = self.scope_gen.fresh();
            let flipped_args: Vec<Syntax> =
                items[1..].iter().map(|a| a.flip_scope(intro_scope)).collect();

            let mut mctx = MacroEvalCtx {
                syms,
                origins,
                store: &self.store,
                helpers: &self.active_macro_helpers,
                type_defs: &self.type_defs,
                base_dir: self.current_base_dir.as_deref(),
                target: self.config.target,
                gensym_counter: &mut self.gensym_counter,
                read_files: &mut self.read_files,
                step_budget: self.config.max_macro_steps,
                eval_depth: 0,
            };
            match mctx.eval_macro(&mdef, &flipped_args, cur.span()) {
                Ok(expanded) => {
                    let new_origin = origins.push_expanded(
                        cur.span(),
                        mdef.def_site,
                        mdef.name,
                        cur.origin(),
                    );
                    cur = expanded.flip_scope(intro_scope).with_origin(new_origin);
                }
                Err(d) => {
                    diags.push(d.with_origin(cur.origin()));
                    return None;
                }
            }
        }
    }

    pub fn expand_expr(
        &mut self,
        form: &Syntax,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> CoreExpr {
        const MAX_EXPR_EXPAND_DEPTH: usize = 512;
        if self.expr_expand_depth >= MAX_EXPR_EXPAND_DEPTH {
            diags.push(
                Diagnostic::error(format!(
                    "expression expansion depth limit exceeded ({MAX_EXPR_EXPAND_DEPTH})"
                ))
                .with_code("E0106")
                .with_span(form.span(), ""),
            );
            return CoreExpr {
                kind: CoreExprKind::Lit(Literal::Unit),
                span: form.span(),
                origin: form.origin(),
            };
        }
        let Some((form, next_macro_depth)) =
            self.maybe_expand_macro(form, self.macro_nest_depth, syms, origins, diags)
        else {
            return CoreExpr {
                kind: CoreExprKind::Lit(Literal::Unit),
                span: form.span(),
                origin: form.origin(),
            };
        };
        let saved_macro_depth = self.macro_nest_depth;
        self.macro_nest_depth = next_macro_depth;
        self.expr_expand_depth += 1;
        let result = self.expand_expr_inner(&form, syms, origins, diags);
        self.expr_expand_depth -= 1;
        self.macro_nest_depth = saved_macro_depth;
        result
    }

    fn expand_expr_inner(
        &mut self,
        form: &Syntax,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> CoreExpr {

        let span = form.span();
        let origin = form.origin();

        match form.kind() {
            SyntaxKind::Nil => CoreExpr {
                kind: CoreExprKind::Lit(Literal::Unit),
                span,
                origin,
            },
            SyntaxKind::Bool(b) => CoreExpr {
                kind: CoreExprKind::Lit(Literal::Bool(*b)),
                span,
                origin,
            },
            SyntaxKind::Char(c) => CoreExpr {
                kind: CoreExprKind::Lit(Literal::Char(*c)),
                span,
                origin,
            },
            SyntaxKind::Int(v, s) => CoreExpr {
                kind: CoreExprKind::Lit(Literal::Int(v.clone(), *s)),
                span,
                origin,
            },
            SyntaxKind::Float(v, s) => CoreExpr {
                kind: CoreExprKind::Lit(Literal::Float(*v, *s)),
                span,
                origin,
            },
            SyntaxKind::String(s) => CoreExpr {
                kind: CoreExprKind::Lit(Literal::String(s.clone())),
                span,
                origin,
            },
            SyntaxKind::Symbol(sym) => {
                match self.resolve_value(*sym, &form, syms) {
                    Ok(Some(
                        BindingEntry::Local(bid)
                        | BindingEntry::Global(bid)
                        | BindingEntry::ProtocolMethod { binding_id: bid, .. },
                    )) => CoreExpr {
                        kind: CoreExprKind::Var { id: bid, name: *sym },
                        span,
                        origin,
                    },
                    Ok(Some(BindingEntry::VariantCtor {
                        type_id,
                        tag,
                        arity: 0,
                    })) => CoreExpr {
                        kind: CoreExprKind::MakeVariant {
                            type_id,
                            tag,
                            fields: vec![],
                        },
                        span,
                        origin,
                    },
                    Ok(Some(BindingEntry::Intrinsic(op))) => {
                        // First-class reference to an intrinsic as a value -> eta-wrap? Or error if bare?
                        // Wrap 1-arg or 2-arg common intrinsics or emit Var with synthetic ID
                        let _ = op;
                        diags.push(
                            Diagnostic::error(format!(
                                "intrinsic `{}` must be called in operator position",
                                syms.resolve(*sym)
                            ))
                            .with_code("E0130")
                            .with_span(span, "")
                            .with_origin(origin),
                        );
                        CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Unit),
                            span,
                            origin,
                        }
                    }
                    Ok(None) => {
                        diags.push(
                            Diagnostic::error(format!("unbound identifier `{}`", syms.resolve(*sym)))
                                .with_code("E0131")
                                .with_span(span, "not found in lexical scope")
                                .with_origin(origin),
                        );
                        CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Unit),
                            span,
                            origin,
                        }
                    }
                    Ok(Some(_)) => {
                        diags.push(
                            Diagnostic::error(format!(
                                "`{}` cannot be used as a value",
                                syms.resolve(*sym)
                            ))
                            .with_code("E0132")
                            .with_span(span, "")
                            .with_origin(origin),
                        );
                        CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Unit),
                            span,
                            origin,
                        }
                    }
                    Err(d) => {
                        diags.push(d.with_origin(origin));
                        CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Unit),
                            span,
                            origin,
                        }
                    }
                }
            }
            SyntaxKind::QualifiedSymbol { module, name } => {
                let kind = self.reference_symbol(&form, syms).and_then(|qualified| {
                    match self.resolve_value(qualified, &form, syms) {
                        Ok(Some(BindingEntry::Global(id) | BindingEntry::ProtocolMethod { binding_id: id, .. })) => {
                            Some(CoreExprKind::Var { id, name: qualified })
                        }
                        Ok(Some(BindingEntry::VariantCtor { type_id, tag, arity: 0 })) => {
                            Some(CoreExprKind::MakeVariant { type_id, tag, fields: Vec::new() })
                        }
                        _ => None,
                    }
                }).unwrap_or_else(|| {
                    diags.push(Diagnostic::error(format!("unbound qualified identifier `{}::{}`", syms.resolve(*module), syms.resolve(*name)))
                        .with_code("E0131").with_span(span, "").with_origin(origin));
                    CoreExprKind::Lit(Literal::Unit)
                });
                CoreExpr { kind, span, origin }
            }
            SyntaxKind::DottedList(_, _) => {
                diags.error("dotted list is not a valid expression (use `quote` for pairs)", span);
                CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Unit),
                    span,
                    origin,
                }
            }
            SyntaxKind::List(items) => {
                if items.is_empty() {
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let head_entry = self.reference_symbol(&items[0], syms).and_then(|s| {
                    self.resolve_value(s, &items[0], syms).ok().flatten()
                });

                match head_entry {
                    Some(BindingEntry::Core(cf)) => {
                        self.expand_core_form(cf, items, span, origin, syms, origins, diags)
                    }
                    Some(BindingEntry::Intrinsic(Intrinsic::MakeArray)) => {
                        let kind = if let [_, ty, init] = items.as_ref() {
                            match self.parse_type_expr(ty, syms, diags) {
                                Some(ty) => CoreExprKind::Intrinsic {
                                    op: Intrinsic::MakeArray,
                                    type_args: vec![ty],
                                    args: vec![self.expand_expr(init, syms, origins, diags)],
                                },
                                None => CoreExprKind::Lit(Literal::Unit),
                            }
                        } else {
                            diags.error("`make-array` expects `(make-array ArrayType init)`", span);
                            CoreExprKind::Lit(Literal::Unit)
                        };
                        CoreExpr { kind, span, origin }
                    }
                    Some(BindingEntry::Intrinsic(op)) => {
                        let args: Vec<CoreExpr> = items[1..]
                            .iter()
                            .map(|a| self.expand_expr(a, syms, origins, diags))
                            .collect();
                        // Special handling for `as-i64`, `as-u64`, etc. carrying target type!
                        let mut type_args = Vec::new();
                        if op == Intrinsic::IntCast {
                            if let Some(h) = items[0].as_symbol() {
                                let tname = match syms.resolve(h) {
                                    "as-i8" => Some("I8"),
                                    "as-i16" => Some("I16"),
                                    "as-i32" => Some("I32"),
                                    "as-i64" => Some("I64"),
                                    "as-u8" => Some("U8"),
                                    "as-u16" => Some("U16"),
                                    "as-u32" => Some("U32"),
                                    "as-u64" => Some("U64"),
                                    "as-isize" => Some("ISize"),
                                    "as-usize" => Some("USize"),
                                    _ => None,
                                };
                                if let Some(tn) = tname {
                                    let tsym = syms.intern(tn);
                                    type_args.push(TypeExpr::Named(tsym, items[0].span()));
                                }
                            }
                        }
                        CoreExpr {
                            kind: CoreExprKind::Intrinsic {
                                op,
                                type_args,
                                args,
                            },
                            span,
                            origin,
                        }
                    }
                    Some(BindingEntry::RecordCtor(type_id)) => {
                        let fields = items[1..]
                            .iter()
                            .map(|a| self.expand_expr(a, syms, origins, diags))
                            .collect();
                        CoreExpr {
                            kind: CoreExprKind::MakeRecord { type_id, fields },
                            span,
                            origin,
                        }
                    }
                    Some(BindingEntry::FieldGet(type_id, field_idx)) => {
                        if items.len() != 2 {
                            diags.error("record field accessor expects 1 argument", span);
                            return CoreExpr {
                                kind: CoreExprKind::Lit(Literal::Unit),
                                span,
                                origin,
                            };
                        }
                        let target = self.expand_expr(&items[1], syms, origins, diags);
                        CoreExpr {
                            kind: CoreExprKind::FieldGet {
                                target: Box::new(target),
                                type_id,
                                field_idx,
                            },
                            span,
                            origin,
                        }
                    }
                    Some(BindingEntry::FieldSet(type_id, field_idx)) => {
                        if items.len() != 3 {
                            diags.error("record field mutator expects 2 arguments", span);
                            return CoreExpr {
                                kind: CoreExprKind::Lit(Literal::Unit),
                                span,
                                origin,
                            };
                        }
                        let target = self.expand_expr(&items[1], syms, origins, diags);
                        let value = self.expand_expr(&items[2], syms, origins, diags);
                        CoreExpr {
                            kind: CoreExprKind::FieldSet {
                                target: Box::new(target),
                                type_id,
                                field_idx,
                                value: Box::new(value),
                            },
                            span,
                            origin,
                        }
                    }
                    Some(BindingEntry::VariantCtor { type_id, tag, .. }) => {
                        let fields = items[1..]
                            .iter()
                            .map(|a| self.expand_expr(a, syms, origins, diags))
                            .collect();
                        CoreExpr {
                            kind: CoreExprKind::MakeVariant {
                                type_id,
                                tag,
                                fields,
                            },
                            span,
                            origin,
                        }
                    }
                    _ => {
                        let callee = self.expand_expr(&items[0], syms, origins, diags);
                        let (args, keywords) = self.expand_call_args(&items[1..], syms, origins, diags);
                        CoreExpr {
                            kind: CoreExprKind::App {
                                callee: Box::new(callee),
                                args,
                                keywords,
                            },
                            span,
                            origin,
                        }
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_core_form(
        &mut self,
        cf: CoreForm,
        items: &[Syntax],
        span: Span,
        origin: flisp_common::OriginId,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> CoreExpr {
        match cf {
            CoreForm::Quote => {
                if items.len() != 2 {
                    diags.error("`quote` expects 1 operand", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Datum(items[1].to_datum())),
                    span,
                    origin,
                }
            }
            CoreForm::Quasiquote => {
                if items.len() != 2 {
                    diags.error("`quasiquote` expects 1 operand", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                self.expand_quasiquote(&items[1], 0, origin, syms, origins, diags)
            }
            CoreForm::Quasisyntax => {
                if items.len() != 2 {
                    diags.error("`quasisyntax` expects 1 operand", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                self.expand_quasisyntax(&items[1], 0, origin, syms, origins, diags)
            }
            CoreForm::Syntax => {
                if items.len() != 2 {
                    diags.error("`syntax` expects 1 operand", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                // Stamp resolved binding ID onto identifier syntax if resolvable
                let syn = self.stamp_resolved(&items[1], syms);
                CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Syntax(syn)),
                    span,
                    origin,
                }
            }
            CoreForm::If => {
                if items.len() != 4 {
                    diags.error("`if` expects `(if cond then else)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let cond = self.expand_expr(&items[1], syms, origins, diags);
                let then_b = self.expand_expr(&items[2], syms, origins, diags);
                let else_b = self.expand_expr(&items[3], syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::If {
                        cond: Box::new(cond),
                        then_branch: Box::new(then_b),
                        else_branch: Box::new(else_b),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Begin => {
                let exprs: Vec<CoreExpr> = items[1..]
                    .iter()
                    .map(|e| self.expand_expr(e, syms, origins, diags))
                    .collect();
                if exprs.is_empty() {
                    CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    }
                } else if exprs.len() == 1 {
                    exprs.into_iter().next().unwrap()
                } else {
                    CoreExpr {
                        kind: CoreExprKind::Begin(exprs),
                        span,
                        origin,
                    }
                }
            }
            CoreForm::When => {
                if items.len() < 3 {
                    diags.error("`when` expects `(when cond body...)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let saved_loops = std::mem::take(&mut self.loop_stack);
                let cond = self.expand_expr(&items[1], syms, origins, diags);
                let mut body_exprs: Vec<CoreExpr> = items[2..]
                    .iter()
                    .map(|e| self.expand_expr(e, syms, origins, diags))
                    .collect();
                self.loop_stack = saved_loops;
                body_exprs.push(CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Unit),
                    span,
                    origin,
                });
                CoreExpr {
                    kind: CoreExprKind::If {
                        cond: Box::new(cond),
                        then_branch: Box::new(CoreExpr {
                            kind: CoreExprKind::Begin(body_exprs),
                            span,
                            origin,
                        }),
                        else_branch: Box::new(CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Unit),
                            span,
                            origin,
                        }),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Unless => {
                if items.len() < 3 {
                    diags.error("`unless` expects `(unless cond body...)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let saved_loops = std::mem::take(&mut self.loop_stack);
                let cond = self.expand_expr(&items[1], syms, origins, diags);
                let mut body_exprs: Vec<CoreExpr> = items[2..]
                    .iter()
                    .map(|e| self.expand_expr(e, syms, origins, diags))
                    .collect();
                self.loop_stack = saved_loops;
                body_exprs.push(CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Unit),
                    span,
                    origin,
                });
                CoreExpr {
                    kind: CoreExprKind::If {
                        cond: Box::new(cond),
                        then_branch: Box::new(CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Unit),
                            span,
                            origin,
                        }),
                        else_branch: Box::new(CoreExpr {
                            kind: CoreExprKind::Begin(body_exprs),
                            span,
                            origin,
                        }),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::And => {
                if items.len() == 1 {
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Bool(true)),
                        span,
                        origin,
                    };
                }
                let mut acc = self.expand_expr(items.last().unwrap(), syms, origins, diags);
                for sub in items[1..items.len() - 1].iter().rev() {
                    let c = self.expand_expr(sub, syms, origins, diags);
                    acc = CoreExpr {
                        kind: CoreExprKind::If {
                            cond: Box::new(c),
                            then_branch: Box::new(acc),
                            else_branch: Box::new(CoreExpr {
                                kind: CoreExprKind::Lit(Literal::Bool(false)),
                                span,
                                origin,
                            }),
                        },
                        span,
                        origin,
                    };
                }
                acc
            }
            CoreForm::Or => {
                if items.len() == 1 {
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Bool(false)),
                        span,
                        origin,
                    };
                }
                let mut acc = self.expand_expr(items.last().unwrap(), syms, origins, diags);
                for sub in items[1..items.len() - 1].iter().rev() {
                    let c = self.expand_expr(sub, syms, origins, diags);
                    acc = CoreExpr {
                        kind: CoreExprKind::If {
                            cond: Box::new(c),
                            then_branch: Box::new(CoreExpr {
                                kind: CoreExprKind::Lit(Literal::Bool(true)),
                                span,
                                origin,
                            }),
                            else_branch: Box::new(acc),
                        },
                        span,
                        origin,
                    };
                }
                acc
            }
            CoreForm::Cond => {
                let mut acc = CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Unit),
                    span,
                    origin,
                };
                for clause in items[1..].iter().rev() {
                    let Some(cl) = clause.as_list() else {
                        diags.error("`cond` clause must be a list", clause.span());
                        continue;
                    };
                    if cl.len() < 2 {
                        diags.error("`cond` clause needs test and body", clause.span());
                        continue;
                    }
                    let body = self.expand_body(&cl[1..], clause.span(), origin, syms, origins, diags);
                    let is_else = cl[0]
                        .as_symbol()
                        .map(|s| {
                            syms.resolve(s) == "else"
                                && matches!(self.store.resolve(s, cl[0].scopes(), cl[0].span(), syms), Ok(None))
                        })
                        .unwrap_or(false);
                    if is_else {
                        acc = body;
                    } else {
                        let test = self.expand_expr(&cl[0], syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::If {
                                cond: Box::new(test),
                                then_branch: Box::new(body),
                                else_branch: Box::new(acc),
                            },
                            span: clause.span(),
                            origin,
                        };
                    }
                }
                acc
            }
            CoreForm::Fn => {
                // (fn ((x T) ...) [RetTy] body...) or (fn (x ...) body...)
                if items.len() < 3 {
                    diags.error("`fn` expects parameter list and body", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let local_scope = self.scope_gen.fresh();
                let sections = Self::split_params(&items[1], syms, diags).unwrap_or_default();
                let mut names: HashSet<(SymbolId, ScopeSet)> = HashSet::new();
                let mut destructures: Vec<(BindingId, SymbolId, Pattern, Span)> = Vec::new();
                let params = sections.required.iter().filter_map(|p| {
                    if self.is_param_pattern(p, syms) {
                        self.gensym_counter += 1;
                        let synth_sym = syms.intern(&format!("__arg${}", self.gensym_counter));
                        let bid = self.store.fresh_binding_id();
                        let mut local_pats = HashSet::new();
                        let pat = self.expand_pattern(p, local_scope, &mut local_pats, syms, diags);
                        for (psym, pscopes) in local_pats {
                            if !names.insert((psym, pscopes)) {
                                diags.error(
                                    format!("duplicate parameter `{}`", syms.resolve(psym)),
                                    p.span(),
                                );
                            }
                        }
                        destructures.push((bid, synth_sym, pat, p.span()));
                        Some(Param { id: bid, name: synth_sym, ty: None, span: p.span() })
                    } else {
                        self.expand_plain_param(p, local_scope, &mut names, syms, diags)
                    }
                }).collect();
                let optional = sections.optional.iter().filter_map(|p| {
                    self.expand_default_param(p, false, local_scope, &mut names, syms, origins, diags)
                        .map(|(_, param)| param)
                }).collect();
                let rest_param = sections.rest.and_then(|p| {
                    self.expand_plain_param(p, local_scope, &mut names, syms, diags)
                });
                let mut labels = HashSet::new();
                let keywords = sections.keys.iter().filter_map(|p| {
                    let (key, param) = self.expand_default_param(p, true, local_scope, &mut names, syms, origins, diags)?;
                    let key = key.expect("keyword parameter has a label");
                    if !labels.insert(key) {
                        diags.error(format!("duplicate keyword parameter `{}`", syms.resolve(key)), p.span());
                        return None;
                    }
                    Some((key, param))
                }).collect();
                // Check if items[2] is a return type annotation (when items.len() >= 4),
                // ensuring local parameter names are never misparsed as types!
                let is_local_param = items
                    .get(2)
                    .and_then(|s| s.as_symbol().map(|sym| (sym, s.scopes().add(local_scope))))
                    .is_some_and(|key| names.contains(&key));
                let (ret_ty, effects, body_slice) =
                    if items.len() >= 4 && !is_local_param && self.looks_like_type(&items[2], syms) {
                    let rt = self.parse_type_expr(&items[2], syms, diags);
                    // Optional `! Effect` clause
                    if items.len() >= 6
                        && items[3].as_symbol().map(|s| syms.resolve(s) == "!").unwrap_or(false)
                    {
                        let eff = self.parse_effect_set(&items[4], syms, diags);
                        (rt, Some(eff), &items[5..])
                    } else {
                        (rt, None, &items[3..])
                    }
                } else {
                    (None, None, &items[2..])
                };
                let scoped_body: Vec<Syntax> =
                    body_slice.iter().map(|b| b.add_scope(local_scope)).collect();
                let saved_loops = std::mem::take(&mut self.loop_stack);
                let body = self.expand_body(&scoped_body, span, origin, syms, origins, diags);
                self.loop_stack = saved_loops;
                CoreExpr {
                    kind: CoreExprKind::Fn {
                        params,
                        destructures,
                        optional,
                        rest_param,
                        keywords,
                        ret_ty,
                        effects,
                        body: Box::new(body),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Let => {
                // Parallel `let`: evaluate all initializers left-to-right in OUTER scope, then install all bindings!
                if items.len() < 3 {
                    diags.error("`let` expects bindings and body", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let Some(bindings_syn) = items[1].as_list() else {
                    diags.error("`let` bindings must be a list", items[1].span());
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                };
                // 1. Expand all initializers in outer scope (supports both identifiers and patterns!)
                enum LetLhs {
                    Ident(SymbolId, ScopeSet),
                    Pat(Syntax),
                }
                let mut evaled = Vec::with_capacity(bindings_syn.len());
                for b in bindings_syn {
                    let Some(bl) = b.as_list() else {
                        diags.error("`let` binding must be `(pattern [Type] init)`", b.span());
                        continue;
                    };
                    if bl.len() == 2 || bl.len() == 3 {
                        let (ty, init_syn) = if bl.len() == 3 {
                            (self.parse_type_expr(&bl[1], syms, diags), &bl[2])
                        } else {
                            (None, &bl[1])
                        };
                        let init = self.expand_expr(init_syn, syms, origins, diags);
                        let lhs = if let Some(nsym) = bl[0].as_symbol()
                            && syms.resolve(nsym) != "_"
                            && !matches!(
                                self.store.resolve(nsym, bl[0].scopes(), bl[0].span(), syms),
                                Ok(Some(BindingEntry::VariantCtor { .. }))
                            )
                        {
                            LetLhs::Ident(nsym, bl[0].scopes().clone())
                        } else {
                            LetLhs::Pat(bl[0].clone())
                        };
                        evaled.push((lhs, ty, init, b.span()));
                    } else {
                        diags.error("`let` binding must have 2 or 3 elements", b.span());
                    }
                }
                // 2. Install all bindings in fresh inner scope
                let inner_scope = self.scope_gen.fresh();
                let mut seen_names: HashSet<(SymbolId, ScopeSet)> = HashSet::new();
                enum BoundLet {
                    Simple(BindingId, SymbolId, Option<TypeExpr>, CoreExpr, Span),
                    Destructure(BindingId, SymbolId, Option<TypeExpr>, CoreExpr, Pattern, Span),
                }
                let mut bound = Vec::with_capacity(evaled.len());
                for (lhs, ty, init, bspan) in evaled {
                    match lhs {
                        LetLhs::Ident(nsym, nscopes) => {
                            let scoped = nscopes.add(inner_scope);
                            if syms.resolve(nsym) != "_" && !seen_names.insert((nsym, scoped.clone())) {
                                diags.error(
                                    format!("duplicate binding `{}` in `let`", syms.resolve(nsym)),
                                    bspan,
                                );
                            }
                            let bid = self.store.fresh_binding_id();
                            self.store.add(nsym, scoped, BindingEntry::Local(bid));
                            bound.push(BoundLet::Simple(bid, nsym, ty, init, bspan));
                        }
                        LetLhs::Pat(psyn) => {
                            self.gensym_counter += 1;
                            let tmp_sym = syms.intern(&format!("__pat${}", self.gensym_counter));
                            let tmp_id = self.store.fresh_binding_id();
                            let mut local_pats = HashSet::new();
                            let pat = self.expand_pattern(&psyn, inner_scope, &mut local_pats, syms, diags);
                            for (psym, pscopes) in local_pats {
                                if syms.resolve(psym) != "_" && !seen_names.insert((psym, pscopes)) {
                                    diags.error(
                                        format!("duplicate binding `{}` in `let`", syms.resolve(psym)),
                                        bspan,
                                    );
                                }
                            }
                            bound.push(BoundLet::Destructure(tmp_id, tmp_sym, ty, init, pat, bspan));
                        }
                    }
                }
                let scoped_body: Vec<Syntax> =
                    items[2..].iter().map(|b| b.add_scope(inner_scope)).collect();
                let mut body = self.expand_body(&scoped_body, span, origin, syms, origins, diags);
                for entry in bound.iter().rev() {
                    if let BoundLet::Destructure(tmp_id, tmp_sym, _, _, pat, bspan) = entry {
                        body = CoreExpr {
                            kind: CoreExprKind::Match {
                                scrutinee: Box::new(CoreExpr {
                                    kind: CoreExprKind::Var { id: *tmp_id, name: *tmp_sym },
                                    span: *bspan,
                                    origin,
                                }),
                                arms: vec![MatchArm { pattern: pat.clone(), guard: None, body, span: *bspan }],
                            },
                            span: *bspan,
                            origin,
                        };
                    }
                }
                for entry in bound.into_iter().rev() {
                    let (bid, nsym, ty, init, bspan) = match entry {
                        BoundLet::Simple(bid, nsym, ty, init, bspan) => (bid, nsym, ty, init, bspan),
                        BoundLet::Destructure(bid, nsym, ty, init, _, bspan) => (bid, nsym, ty, init, bspan),
                    };
                    body = CoreExpr {
                        kind: CoreExprKind::Let {
                            id: bid,
                            name: nsym,
                            ty,
                            init: Box::new(init),
                            body: Box::new(body),
                        },
                        span: bspan,
                        origin,
                    };
                }
                body
            }
            CoreForm::LetStar | CoreForm::LetVal => {
                // Sequential `let*`: each binding installed before next initializer!
                if items.len() < 3 {
                    diags.error("`let*` expects bindings and body", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let Some(bindings_syn) = items[1].as_list() else {
                    diags.error("`let*` bindings must be a list", items[1].span());
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                };
                self.expand_let_star(bindings_syn, &items[2..], span, origin, syms, origins, diags)
            }
            CoreForm::LetRec => {
                if items.len() < 3 {
                    diags.error("`letrec` expects bindings and body", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let Some(bindings_syn) = items[1].as_list() else {
                    diags.error("`letrec` bindings must be a list", items[1].span());
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                };
                let rec_scope = self.scope_gen.fresh();
                let mut seen_rec: HashSet<(SymbolId, ScopeSet)> = HashSet::new();
                let mut decls = Vec::new();
                // Pre-install all names before expanding initializers
                for b in bindings_syn {
                    let Some(bl) = b.as_list() else {
                        diags.error("`letrec` binding must be `(name [Type] init)`", b.span());
                        continue;
                    };
                    if bl.len() == 2 || bl.len() == 3 {
                        let Some(nsym) = bl[0].as_symbol() else {
                            diags.error("`letrec` binding name must be an identifier", bl[0].span());
                            continue;
                        };
                        let scoped = bl[0].scopes().add(rec_scope);
                        if syms.resolve(nsym) != "_" && !seen_rec.insert((nsym, scoped.clone())) {
                            diags.error(
                                format!("duplicate binding `{}` in `letrec`", syms.resolve(nsym)),
                                bl[0].span(),
                            );
                        }
                        let bid = self.store.fresh_binding_id();
                        self.store.add(nsym, scoped, BindingEntry::Local(bid));
                        let (ty, init_syn) = if bl.len() == 3 {
                            (self.parse_type_expr(&bl[1], syms, diags), bl[2].add_scope(rec_scope))
                        } else {
                            (None, bl[1].add_scope(rec_scope))
                        };
                        decls.push((bid, nsym, ty, init_syn));
                    } else {
                        diags.error("`letrec` binding must have 2 or 3 elements", b.span());
                    }
                }
                let mut resolved_bindings = Vec::with_capacity(decls.len());
                for (bid, nsym, ty, init_syn) in decls {
                    let init = self.expand_expr(&init_syn, syms, origins, diags);
                    resolved_bindings.push((bid, nsym, ty, init));
                }
                let scoped_body: Vec<Syntax> =
                    items[2..].iter().map(|b| b.add_scope(rec_scope)).collect();
                let body = self.expand_body(&scoped_body, span, origin, syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::LetRec {
                        bindings: resolved_bindings,
                        body: Box::new(body),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Loop => {
                // (loop ((i 0) (acc 0)) body...) -> (letrec ((__loop (fn (i acc) body...))) (__loop 0 0))
                if items.len() < 3 {
                    diags.error("`loop` expects bindings and body", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let Some(bindings_syn) = items[1].as_list() else {
                    diags.error("`loop` bindings must be a list", items[1].span());
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                };
                let loop_scope = self.scope_gen.fresh();
                let loop_fn_id = self.store.fresh_binding_id();
                self.gensym_counter += 1;
                let loop_fn_sym = syms.intern(&format!("__loop${}", self.gensym_counter));
                let mut params = Vec::new();
                let mut init_args = Vec::new();
                let mut seen_loop: HashSet<(SymbolId, ScopeSet)> = HashSet::new();
                for b in bindings_syn {
                    let Some(bl) = b.as_list() else {
                        diags.error("`loop` binding must be `(name init)`", b.span());
                        continue;
                    };
                    if bl.len() == 2 || bl.len() == 3 {
                        let Some(nsym) = bl[0].as_symbol() else {
                            diags.error("`loop` binding name must be an identifier", bl[0].span());
                            continue;
                        };
                        let (ty, init_syn) = if bl.len() == 3 {
                            (self.parse_type_expr(&bl[1], syms, diags), &bl[2])
                        } else {
                            (None, &bl[1])
                        };
                        let init = self.expand_expr(init_syn, syms, origins, diags);
                        let scoped = bl[0].scopes().add(loop_scope);
                        if syms.resolve(nsym) != "_" && !seen_loop.insert((nsym, scoped.clone())) {
                            diags.error(
                                format!("duplicate binding `{}` in `loop`", syms.resolve(nsym)),
                                bl[0].span(),
                            );
                        }
                        let pbid = self.store.fresh_binding_id();
                        self.store.add(nsym, scoped, BindingEntry::Local(pbid));
                        params.push(Param {
                            id: pbid,
                            name: nsym,
                            ty,
                            span: bl[0].span(),
                        });
                        init_args.push(init);
                    } else {
                        diags.error("`loop` binding must be `(name [Type] init)`", b.span());
                    }
                }
                self.loop_stack.push((loop_fn_id, loop_fn_sym));
                let scoped_body: Vec<Syntax> =
                    items[2..].iter().map(|b| b.add_scope(loop_scope)).collect();
                let body = self.expand_body(&scoped_body, span, origin, syms, origins, diags);
                self.loop_stack.pop();

                let loop_fn = CoreExpr {
                    kind: CoreExprKind::Fn {
                        params,
                        destructures: vec![],
                        optional: vec![],
                        rest_param: None,
                        keywords: vec![],
                        ret_ty: None,
                        effects: None,
                        body: Box::new(body),
                    },
                    span,
                    origin,
                };
                let init_call = CoreExpr {
                    kind: CoreExprKind::App {
                        callee: Box::new(CoreExpr {
                            kind: CoreExprKind::Var {
                                id: loop_fn_id,
                                name: loop_fn_sym,
                            },
                            span,
                            origin,
                        }),
                        args: init_args,
                        keywords: vec![],
                    },
                    span,
                    origin,
                };
                CoreExpr {
                    kind: CoreExprKind::LetRec {
                        bindings: vec![(loop_fn_id, loop_fn_sym, None, loop_fn)],
                        body: Box::new(init_call),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Recur => {
                let Some(&(loop_fn_id, loop_fn_sym)) = self.loop_stack.last() else {
                    diags.error("`recur` used outside enclosing `loop`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                };
                let args = items[1..]
                    .iter()
                    .map(|a| self.expand_expr(a, syms, origins, diags))
                    .collect();
                CoreExpr {
                    kind: CoreExprKind::App {
                        callee: Box::new(CoreExpr {
                            kind: CoreExprKind::Var {
                                id: loop_fn_id,
                                name: loop_fn_sym,
                            },
                            span,
                            origin,
                        }),
                        args,
                        keywords: vec![],
                    },
                    span,
                    origin,
                }
            }
            CoreForm::While => {
                // (while cond body...) -> (loop () (if cond (begin body... (recur)) ()))
                if items.len() < 3 {
                    diags.error("`while` expects `(while cond body...)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let loop_fn_id = self.store.fresh_binding_id();
                self.gensym_counter += 1;
                let loop_fn_sym = syms.intern(&format!("__while${}", self.gensym_counter));
                let saved_loops = std::mem::take(&mut self.loop_stack);
                let cond = self.expand_expr(&items[1], syms, origins, diags);
                let mut body_exprs: Vec<CoreExpr> = items[2..]
                    .iter()
                    .map(|e| self.expand_expr(e, syms, origins, diags))
                    .collect();
                self.loop_stack = saved_loops;
                body_exprs.push(CoreExpr {
                    kind: CoreExprKind::App {
                        callee: Box::new(CoreExpr {
                            kind: CoreExprKind::Var {
                                id: loop_fn_id,
                                name: loop_fn_sym,
                            },
                            span,
                            origin,
                        }),
                        args: vec![],
                        keywords: vec![],
                    },
                    span,
                    origin,
                });
                let loop_fn = CoreExpr {
                    kind: CoreExprKind::Fn {
                        params: vec![],
                        destructures: vec![],
                        optional: vec![],
                        rest_param: None,
                        keywords: vec![],
                        ret_ty: None,
                        effects: None,
                        body: Box::new(CoreExpr {
                            kind: CoreExprKind::If {
                                cond: Box::new(cond),
                                then_branch: Box::new(CoreExpr {
                                    kind: CoreExprKind::Begin(body_exprs),
                                    span,
                                    origin,
                                }),
                                else_branch: Box::new(CoreExpr {
                                    kind: CoreExprKind::Lit(Literal::Unit),
                                    span,
                                    origin,
                                }),
                            },
                            span,
                            origin,
                        }),
                    },
                    span,
                    origin,
                };
                let init_call = CoreExpr {
                    kind: CoreExprKind::App {
                        callee: Box::new(CoreExpr {
                            kind: CoreExprKind::Var {
                                id: loop_fn_id,
                                name: loop_fn_sym,
                            },
                            span,
                            origin,
                        }),
                        args: vec![],
                        keywords: vec![],
                    },
                    span,
                    origin,
                };
                CoreExpr {
                    kind: CoreExprKind::LetRec {
                        bindings: vec![(loop_fn_id, loop_fn_sym, None, loop_fn)],
                        body: Box::new(init_call),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::For => {
                // (for (var start end) body...) -> counted loop [start, end)
                if items.len() < 3 {
                    diags.error("`for` expects `(for (var start end) body...)`", span);
                    return CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin };
                }
                let Some(spec) = items[1].as_list() else {
                    diags.error("`for` binding spec must be `(var start end)`", items[1].span());
                    return CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin };
                };
                if spec.len() != 3 {
                    diags.error("`for` binding spec expects `(var start end)`", items[1].span());
                    return CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin };
                }
                let Some(var_sym) = spec[0].as_symbol() else {
                    diags.error("`for` loop variable must be an identifier", spec[0].span());
                    return CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin };
                };
                let start_expr = self.expand_expr(&spec[1], syms, origins, diags);
                let end_expr = self.expand_expr(&spec[2], syms, origins, diags);
                let end_id = self.store.fresh_binding_id();
                self.gensym_counter += 1;
                let end_sym = syms.intern(&format!("__for_end${}", self.gensym_counter));
                let loop_fn_id = self.store.fresh_binding_id();
                self.gensym_counter += 1;
                let loop_fn_sym = syms.intern(&format!("__for${}", self.gensym_counter));
                let var_id = self.store.fresh_binding_id();
                let loop_scope = self.scope_gen.fresh();
                let var_scopes = spec[0].scopes().add(loop_scope);
                self.store.add(var_sym, var_scopes, BindingEntry::Local(var_id));
                let saved_loops = std::mem::take(&mut self.loop_stack);
                let mut body_exprs: Vec<CoreExpr> = items[2..]
                    .iter()
                    .map(|e| self.expand_expr(&e.add_scope(loop_scope), syms, origins, diags))
                    .collect();
                self.loop_stack = saved_loops;
                let step = CoreExpr {
                    kind: CoreExprKind::Intrinsic {
                        op: Intrinsic::IntAdd,
                        type_args: vec![],
                        args: vec![
                            CoreExpr { kind: CoreExprKind::Var { id: var_id, name: var_sym }, span, origin },
                            CoreExpr {
                                kind: CoreExprKind::Lit(Literal::Int(flisp_common::BigInt::from_i64(1), IntSuffix::None)),
                                span,
                                origin,
                            },
                        ],
                    },
                    span,
                    origin,
                };
                body_exprs.push(CoreExpr {
                    kind: CoreExprKind::App {
                        callee: Box::new(CoreExpr { kind: CoreExprKind::Var { id: loop_fn_id, name: loop_fn_sym }, span, origin }),
                        args: vec![step],
                        keywords: vec![],
                    },
                    span,
                    origin,
                });
                let cond = CoreExpr {
                    kind: CoreExprKind::Intrinsic {
                        op: Intrinsic::Lt,
                        type_args: vec![],
                        args: vec![
                            CoreExpr { kind: CoreExprKind::Var { id: var_id, name: var_sym }, span, origin },
                            CoreExpr { kind: CoreExprKind::Var { id: end_id, name: end_sym }, span, origin },
                        ],
                    },
                    span,
                    origin,
                };
                let loop_fn = CoreExpr {
                    kind: CoreExprKind::Fn {
                        params: vec![Param { id: var_id, name: var_sym, ty: None, span: spec[0].span() }],
                        destructures: vec![],
                        optional: vec![],
                        rest_param: None,
                        keywords: vec![],
                        ret_ty: None,
                        effects: None,
                        body: Box::new(CoreExpr {
                            kind: CoreExprKind::If {
                                cond: Box::new(cond),
                                then_branch: Box::new(CoreExpr { kind: CoreExprKind::Begin(body_exprs), span, origin }),
                                else_branch: Box::new(CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin }),
                            },
                            span,
                            origin,
                        }),
                    },
                    span,
                    origin,
                };
                let start_id = self.store.fresh_binding_id();
                self.gensym_counter += 1;
                let start_sym = syms.intern(&format!("__for_start${}", self.gensym_counter));
                let init_call = CoreExpr {
                    kind: CoreExprKind::App {
                        callee: Box::new(CoreExpr { kind: CoreExprKind::Var { id: loop_fn_id, name: loop_fn_sym }, span, origin }),
                        args: vec![CoreExpr { kind: CoreExprKind::Var { id: start_id, name: start_sym }, span, origin }],
                        keywords: vec![],
                    },
                    span,
                    origin,
                };
                // Evaluate `start` strictly before `end` (left-to-right evaluation order)!
                CoreExpr {
                    kind: CoreExprKind::Let {
                        id: start_id,
                        name: start_sym,
                        ty: None,
                        init: Box::new(start_expr),
                        body: Box::new(CoreExpr {
                            kind: CoreExprKind::Let {
                                id: end_id,
                                name: end_sym,
                                ty: None,
                                init: Box::new(end_expr),
                                body: Box::new(CoreExpr {
                                    kind: CoreExprKind::LetRec {
                                        bindings: vec![(loop_fn_id, loop_fn_sym, None, loop_fn)],
                                        body: Box::new(init_call),
                                    },
                                    span,
                                    origin,
                                }),
                            },
                            span,
                            origin,
                        }),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::The => {
                if items.len() != 3 {
                    diags.error("`the` expects `(the Type expr)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let ty = self
                    .parse_type_expr(&items[1], syms, diags)
                    .unwrap_or_else(|| TypeExpr::Named(syms.intern("Any"), items[1].span()));
                let expr = self.expand_expr(&items[2], syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::Ann {
                        expr: Box::new(expr),
                        ty,
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Match => {
                if items.len() < 3 {
                    diags.error("`match` expects scrutinee and at least one arm", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let scrutinee = self.expand_expr(&items[1], syms, origins, diags);
                let mut arms = Vec::new();
                for arm_syn in &items[2..] {
                    let Some(al) = arm_syn.as_list() else {
                        diags.error("`match` arm must be `(pattern [:when guard] body...)`", arm_syn.span());
                        continue;
                    };
                    if al.len() < 2 {
                        diags.error("`match` arm needs pattern and body", arm_syn.span());
                        continue;
                    }
                    let guarded = al[1].as_symbol().is_some_and(|s| syms.resolve(s) == ":when");
                    let body_start = if guarded { 3 } else { 1 };
                    if al.len() <= body_start {
                        diags.error("`:when` requires a guard expression and a match arm body", arm_syn.span());
                        continue;
                    }
                    let arm_scope = self.scope_gen.fresh();
                    let pat = self.expand_pattern(&al[0], arm_scope, &mut HashSet::new(), syms, diags);
                    let guard = guarded.then(|| {
                        self.expand_expr(&al[2].add_scope(arm_scope), syms, origins, diags)
                    });
                    let scoped_body: Vec<Syntax> = al[body_start..]
                        .iter()
                        .map(|b| b.add_scope(arm_scope))
                        .collect();
                    let body = self.expand_body(&scoped_body, arm_syn.span(), arm_syn.origin(), syms, origins, diags);
                    arms.push(MatchArm {
                        pattern: pat,
                        guard,
                        body,
                        span: arm_syn.span(),
                    });
                }
                CoreExpr {
                    kind: CoreExprKind::Match {
                        scrutinee: Box::new(scrutinee),
                        arms,
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Raise => {
                if items.len() != 2 {
                    diags.error("`raise` expects 1 argument", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let val = self.expand_expr(&items[1], syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::Raise(Box::new(val)),
                    span,
                    origin,
                }
            }
            CoreForm::Try => {
                // (try body (catch (e [Type]) handler...))
                if items.len() != 3 {
                    diags.error("`try` expects `(try body (catch (e) handler...))`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let body = self.expand_expr(&items[1], syms, origins, diags);
                let Some(catch_list) = items[2].as_list() else {
                    diags.error("`try` second form must be `(catch (e) handler...)`", items[2].span());
                    return body;
                };
                if catch_list.len() < 3
                    || !catch_list[0].as_symbol().is_some_and(|s| syms.resolve(s) == "catch")
                {
                    diags.error("`try` second form must be `(catch (e) handler...)`", items[2].span());
                    return body;
                }
                let catch_scope = self.scope_gen.fresh();
                let (err_sym, err_scopes, err_ty) = if let Some(s) = catch_list[1].as_symbol() {
                    (s, catch_list[1].scopes().clone(), None)
                } else if let Some(el) = catch_list[1].as_list() {
                    if el.len() == 2 {
                        let s = if let Some(sym) = el[0].as_symbol() {
                            sym
                        } else {
                            diags.error("`catch` error binding must be an identifier", el[0].span());
                            syms.intern("_err")
                        };
                        let t = self.parse_type_expr(&el[1], syms, diags);
                        (s, el[0].scopes().clone(), t)
                    } else if el.len() == 1 {
                        let s = if let Some(sym) = el[0].as_symbol() {
                            sym
                        } else {
                            diags.error("`catch` error binding must be an identifier", el[0].span());
                            syms.intern("_err")
                        };
                        (s, el[0].scopes().clone(), None)
                    } else {
                        diags.error("`catch` binding expects `e`, `(e)`, or `(e Type)`", catch_list[1].span());
                        (syms.intern("_err"), ScopeSet::empty(), None)
                    }
                } else {
                    diags.error("`catch` binding expects `e`, `(e)`, or `(e Type)`", catch_list[1].span());
                    (syms.intern("_err"), ScopeSet::empty(), None)
                };
                let err_id = self.store.fresh_binding_id();
                self.store
                    .add(err_sym, err_scopes.add(catch_scope), BindingEntry::Local(err_id));
                let scoped_handler: Vec<Syntax> =
                    catch_list[2..].iter().map(|h| h.add_scope(catch_scope)).collect();
                let handler =
                    self.expand_body(&scoped_handler, items[2].span(), origin, syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::Try {
                        body: Box::new(body),
                        err_id,
                        err_name: err_sym,
                        err_ty,
                        handler: Box::new(handler),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::WithDelimiter => {
                let body = self.expand_body(&items[1..], span, origin, syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::WithDelimiter {
                        body: Box::new(body),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::CallCC => {
                if items.len() != 2 {
                    diags.error("`call/cc` expects 1 function argument", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let func = self.expand_expr(&items[1], syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::CallCC {
                        func: Box::new(func),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::WithExtent | CoreForm::WithResource => {
                // (with-extent enter-thunk body-thunk exit-thunk)
                // (with-resource enter-thunk body-thunk exit-thunk) -> protected=true!
                if items.len() != 4 {
                    diags.error("`with-extent`/`with-resource` expects `(form enter body exit)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let enter = self.expand_expr(&items[1], syms, origins, diags);
                let body = self.expand_expr(&items[2], syms, origins, diags);
                let exit = self.expand_expr(&items[3], syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::WithExtent {
                        enter: Box::new(enter),
                        body: Box::new(body),
                        exit: Box::new(exit),
                        protected: cf == CoreForm::WithResource,
                    },
                    span,
                    origin,
                }
            }
            CoreForm::WithScratch => {
                // (with-scratch (buf ElemType len-expr) body...)
                if items.len() < 3 {
                    diags.error("`with-scratch` expects `(with-scratch (buf ElemType len) body...)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let Some(hdr) = items[1].as_list() else {
                    diags.error("`with-scratch` header must be `(buf ElemType len)`", items[1].span());
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                };
                if hdr.len() != 3 {
                    diags.error("`with-scratch` header must have 3 elements", items[1].span());
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let Some(buf_name) = hdr[0].as_symbol() else {
                    diags.error("`with-scratch` buffer binder must be an identifier", hdr[0].span());
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                };
                let elem_ty = self
                    .parse_type_expr(&hdr[1], syms, diags)
                    .unwrap_or_else(|| TypeExpr::Named(syms.intern("U8"), hdr[1].span()));
                let len = self.expand_expr(&hdr[2], syms, origins, diags);
                let scratch_scope = self.scope_gen.fresh();
                let buf_id = self.store.fresh_binding_id();
                self.store.add(
                    buf_name,
                    hdr[0].scopes().add(scratch_scope),
                    BindingEntry::Local(buf_id),
                );
                let region = RegionId(self.next_region);
                self.next_region += 1;
                let scoped_body: Vec<Syntax> =
                    items[2..].iter().map(|b| b.add_scope(scratch_scope)).collect();
                let body = self.expand_body(&scoped_body, span, origin, syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::WithScratch {
                        region,
                        buf_id,
                        buf_name,
                        elem_ty,
                        len: Box::new(len),
                        body: Box::new(body),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::WithTaskScope => {
                if items.len() < 3 {
                    diags.error("`with-task-scope` expects `(with-task-scope (scope) body...)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let Some([binder]) = items[1].as_list() else {
                    diags.error("`with-task-scope` expects exactly one scope binder", items[1].span());
                    return CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin };
                };
                let Some(scope_name) = binder.as_symbol() else {
                    diags.error("task scope binder must be an identifier", binder.span());
                    return CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin };
                };
                let tscope = self.scope_gen.fresh();
                let scope_id = self.store.fresh_binding_id();
                self.store
                    .add(scope_name, binder.scopes().add(tscope), BindingEntry::Local(scope_id));
                let scoped_body: Vec<Syntax> =
                    items[2..].iter().map(|b| b.add_scope(tscope)).collect();
                let body = self.expand_body(&scoped_body, span, origin, syms, origins, diags);
                CoreExpr {
                    kind: CoreExprKind::WithTaskScope {
                        scope_id,
                        scope_name,
                        body: Box::new(body),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Vau => {
                let invalid = || CoreExpr { kind: CoreExprKind::Lit(Literal::Unit), span, origin };
                if items.len() < 4 {
                    diags.error("`vau` expects `(vau (params...) env-param [RetTy] body...)`", span);
                    return invalid();
                }
                let Some(formals) = items[1].as_list() else {
                    diags.error("`vau` expects a proper list of operand parameters", items[1].span());
                    return invalid();
                };
                let vau_scope = self.scope_gen.fresh();
                // As in Kernel §4.10.3, the environment name shares the
                // operand binders' namespace and may not duplicate one.
                let mut names: HashSet<(SymbolId, ScopeSet)> = HashSet::with_capacity(formals.len() + 1);
                let syntax_params = formals.iter().map(|formal| {
                    self.bind_param(formal, None, vau_scope, &mut names, syms, diags)
                        .map(|param| (param.id, param.name))
                }).collect::<Option<Vec<_>>>();
                let Some(syntax_params) = syntax_params else {
                    return invalid();
                };
                let Some(env_param) = self.bind_param(&items[2], None, vau_scope, &mut names, syms, diags) else {
                    return invalid();
                };

                let is_local_param = items
                    .get(3)
                    .and_then(|s| s.as_symbol().map(|sym| (sym, s.scopes().add(vau_scope))))
                    .is_some_and(|key| names.contains(&key));
                let (ret_ty, body_slice) =
                    if items.len() >= 5 && !is_local_param && self.looks_like_type(&items[3], syms) {
                        (self.parse_type_expr(&items[3], syms, diags), &items[4..])
                    } else {
                        (None, &items[3..])
                    };
                let scoped_body: Vec<Syntax> =
                    body_slice.iter().map(|b| b.add_scope(vau_scope)).collect();
                let saved_loops = std::mem::take(&mut self.loop_stack);
                let body = self.expand_body(&scoped_body, span, origin, syms, origins, diags);
                self.loop_stack = saved_loops;
                CoreExpr {
                    kind: CoreExprKind::Vau {
                        syntax_params,
                        env_param: (env_param.id, env_param.name),
                        ret_ty,
                        body: Box::new(body),
                    },
                    span,
                    origin,
                }
            }
            CoreForm::Operate => {
                // (operate op-expr env-expr arg-syntax ...)
                if items.len() < 3 {
                    diags.error("`operate` expects `(operate op env arg-syntax...)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let operative = self.expand_expr(&items[1], syms, origins, diags);
                let env = self.expand_expr(&items[2], syms, origins, diags);
                let operands: Vec<Syntax> = items[3..]
                    .iter()
                    .map(|a| self.stamp_resolved(a, syms))
                    .collect();
                CoreExpr {
                    kind: CoreExprKind::Operate {
                        operative: Box::new(operative),
                        env: Box::new(env),
                        operands,
                    },
                    span,
                    origin,
                }
            }
            CoreForm::CaptureEnv => {
                let mut bindings = Vec::with_capacity(items.len() - 1);
                for item in &items[1..] {
                    let Some(s) = self.reference_symbol(item, syms) else {
                        if let SyntaxKind::QualifiedSymbol { module, name } = item.kind() {
                            diags.error(format!("cannot capture unbound identifier `{}::{}`",
                                syms.resolve(*module), syms.resolve(*name)), item.span());
                        } else {
                            diags.error("`capture-environment` expects identifiers", item.span());
                        }
                        continue;
                    };
                    match self.resolve_value(s, item, syms) {
                        Ok(Some(BindingEntry::Local(bid) | BindingEntry::Global(bid))) => {
                            bindings.push((bid, self.exposed_identity(bid), s));
                        }
                        Ok(Some(BindingEntry::ProtocolMethod { .. })) => diags.error(
                            format!(
                                "cannot capture unspecialized protocol method `{}` in `capture-environment`",
                                syms.resolve(s)
                            ),
                            item.span(),
                        ),
                        Ok(_) => diags.error(
                            format!("cannot capture unbound identifier `{}`", syms.resolve(s)),
                            item.span(),
                        ),
                        Err(error) => diags.push(error.with_origin(item.origin())),
                    }
                }
                CoreExpr {
                    kind: CoreExprKind::CaptureEnv { bindings },
                    span,
                    origin,
                }
            }
            CoreForm::TryCast | CoreForm::Expect => {
                if items.len() != 3 {
                    diags.error("`try-cast`/`expect` expects `(op Type expr)`", span);
                    return CoreExpr {
                        kind: CoreExprKind::Lit(Literal::Unit),
                        span,
                        origin,
                    };
                }
                let target_ty = self
                    .parse_type_expr(&items[1], syms, diags)
                    .unwrap_or_else(|| TypeExpr::Named(syms.intern("Any"), items[1].span()));
                let value = self.expand_expr(&items[2], syms, origins, diags);
                let kind = if cf == CoreForm::TryCast {
                    CoreExprKind::TryCast {
                        target_ty,
                        value: Box::new(value),
                    }
                } else {
                    CoreExprKind::Expect {
                        target_ty,
                        value: Box::new(value),
                    }
                };
                CoreExpr { kind, span, origin }
            }
            _ => {
                diags.error("unexpected declaration form in expression position", span);
                CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Unit),
                    span,
                    origin,
                }
            }
        }
    }

    fn is_param_pattern(&self, p: &Syntax, syms: &SymbolInterner) -> bool {
        if let Some(s) = p.as_symbol() {
            return syms.resolve(s) == "_";
        }
        if let Some(items) = p.as_list()
            && let Some(first) = items.first()
            && let Some(hsym) = self.reference_symbol(first, syms)
        {
            return matches!(
                self.store.resolve(hsym, first.scopes(), first.span(), syms),
                Ok(Some(BindingEntry::Type(_) | BindingEntry::VariantCtor { .. }))
            );
        }
        false
    }

    fn unshadowed_template_kw(&self, stx: &Syntax, expected: &str, syms: &SymbolInterner) -> Option<SymbolId> {
        let h = stx.as_symbol()?;
        if syms.resolve(h) != expected {
            return None;
        }
        let resolved = self.store.resolve(h, stx.scopes(), stx.span(), syms).ok().flatten();
        let unshadowed = match expected {
            "quasiquote" => matches!(resolved, None | Some(BindingEntry::Core(CoreForm::Quasiquote))),
            "quasisyntax" => matches!(resolved, None | Some(BindingEntry::Core(CoreForm::Quasisyntax))),
            _ => resolved.is_none(),
        };
        if unshadowed { Some(h) } else { None }
    }

    fn expand_quasiquote(
        &mut self,
        tmpl: &Syntax,
        depth: usize,
        origin: flisp_common::OriginId,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> CoreExpr {
        let span = tmpl.span();
        match tmpl.kind() {
            SyntaxKind::List(xs) => {
                if !xs.is_empty() {
                    if let Some(h) = self.unshadowed_template_kw(&xs[0], "unquote", syms) {
                        if xs.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unquote` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)), span, origin };
                        }
                        if depth == 0 {
                            return self.expand_expr(&xs[1], syms, origins, diags);
                        }
                        let inner = self.expand_quasiquote(&xs[1], depth - 1, origin, syms, origins, diags);
                        let tag = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Symbol(h))),
                            span: xs[0].span(),
                            origin,
                        };
                        let nil = CoreExpr { kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)), span, origin };
                        let tail = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![inner, nil] },
                            span,
                            origin,
                        };
                        return CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![tag, tail] },
                            span,
                            origin,
                        };
                    }
                    if let Some(h) = self.unshadowed_template_kw(&xs[0], "unquote-splicing", syms) {
                        if xs.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unquote-splicing` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)), span, origin };
                        }
                        if depth == 0 {
                            diags.push(
                                Diagnostic::error("`unquote-splicing` is only valid inside a list template")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)), span, origin };
                        }
                        let inner = self.expand_quasiquote(&xs[1], depth - 1, origin, syms, origins, diags);
                        let tag = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Symbol(h))),
                            span: xs[0].span(),
                            origin,
                        };
                        let nil = CoreExpr { kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)), span, origin };
                        let tail = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![inner, nil] },
                            span,
                            origin,
                        };
                        return CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![tag, tail] },
                            span,
                            origin,
                        };
                    }
                    if let Some(h) = self.unshadowed_template_kw(&xs[0], "quasiquote", syms) {
                        if xs.len() != 2 {
                            diags.push(
                                Diagnostic::error("`quasiquote` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)), span, origin };
                        }
                        let inner = self.expand_quasiquote(&xs[1], depth + 1, origin, syms, origins, diags);
                        let tag = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Symbol(h))),
                            span: xs[0].span(),
                            origin,
                        };
                        let nil = CoreExpr { kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)), span, origin };
                        let tail = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![inner, nil] },
                            span,
                            origin,
                        };
                        return CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![tag, tail] },
                            span,
                            origin,
                        };
                    }
                }
                let mut acc = CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Datum(flisp_syntax::Datum::Nil)),
                    span,
                    origin,
                };
                for item in xs.iter().rev() {
                    if depth == 0
                        && let Some(sub) = item.as_list()
                        && !sub.is_empty()
                        && self.unshadowed_template_kw(&sub[0], "unquote-splicing", syms).is_some()
                    {
                        if sub.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unquote-splicing` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(item.span(), "")
                                    .with_origin(origin),
                            );
                            continue;
                        }
                        let spliced = self.expand_expr(&sub[1], syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumAppend, type_args: vec![], args: vec![spliced, acc] },
                            span: item.span(),
                            origin,
                        };
                    } else {
                        let elem = self.expand_quasiquote(item, depth, origin, syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![elem, acc] },
                            span: item.span(),
                            origin,
                        };
                    }
                }
                acc
            }
            SyntaxKind::DottedList(xs, tail) => {
                let mut acc = self.expand_quasiquote(tail, depth, origin, syms, origins, diags);
                for item in xs.iter().rev() {
                    if depth == 0
                        && let Some(sub) = item.as_list()
                        && !sub.is_empty()
                        && sub[0].as_symbol().is_some_and(|h| {
                            syms.resolve(h) == "unquote-splicing"
                                && self.store.resolve(h, sub[0].scopes(), sub[0].span(), syms).ok().flatten().is_none()
                        })
                    {
                        if sub.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unquote-splicing` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(item.span(), "")
                                    .with_origin(origin),
                            );
                            continue;
                        }
                        let spliced = self.expand_expr(&sub[1], syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumAppend, type_args: vec![], args: vec![spliced, acc] },
                            span: item.span(),
                            origin,
                        };
                    } else {
                        let elem = self.expand_quasiquote(item, depth, origin, syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::DatumCons, type_args: vec![], args: vec![elem, acc] },
                            span: item.span(),
                            origin,
                        };
                    }
                }
                acc
            }
            _ => CoreExpr {
                kind: CoreExprKind::Lit(Literal::Datum(tmpl.to_datum())),
                span,
                origin,
            },
        }
    }

    fn expand_quasisyntax(
        &mut self,
        tmpl: &Syntax,
        depth: usize,
        origin: flisp_common::OriginId,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> CoreExpr {
        let span = tmpl.span();
        match tmpl.kind() {
            SyntaxKind::List(xs) => {
                if !xs.is_empty() {
                    if self.unshadowed_template_kw(&xs[0], "unsyntax", syms).is_some() {
                        if xs.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unsyntax` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))), span, origin };
                        }
                        if depth == 0 {
                            return self.expand_expr(&xs[1], syms, origins, diags);
                        }
                        let inner = self.expand_quasisyntax(&xs[1], depth - 1, origin, syms, origins, diags);
                        let tag = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Syntax(self.stamp_resolved(&xs[0], syms))),
                            span: xs[0].span(),
                            origin,
                        };
                        let empty = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))),
                            span,
                            origin,
                        };
                        let tail = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![inner, empty] },
                            span,
                            origin,
                        };
                        return CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![tag, tail] },
                            span,
                            origin,
                        };
                    }
                    if self.unshadowed_template_kw(&xs[0], "unsyntax-splicing", syms).is_some() {
                        if xs.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unsyntax-splicing` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))), span, origin };
                        }
                        if depth == 0 {
                            diags.push(
                                Diagnostic::error("`unsyntax-splicing` is only valid inside a list template")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))), span, origin };
                        }
                        let inner = self.expand_quasisyntax(&xs[1], depth - 1, origin, syms, origins, diags);
                        let tag = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Syntax(self.stamp_resolved(&xs[0], syms))),
                            span: xs[0].span(),
                            origin,
                        };
                        let empty = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))),
                            span,
                            origin,
                        };
                        let tail = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![inner, empty] },
                            span,
                            origin,
                        };
                        return CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![tag, tail] },
                            span,
                            origin,
                        };
                    }
                    if self.unshadowed_template_kw(&xs[0], "quasisyntax", syms).is_some() {
                        if xs.len() != 2 {
                            diags.push(
                                Diagnostic::error("`quasisyntax` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(span, "")
                                    .with_origin(origin),
                            );
                            return CoreExpr { kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))), span, origin };
                        }
                        let inner = self.expand_quasisyntax(&xs[1], depth + 1, origin, syms, origins, diags);
                        let tag = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Syntax(self.stamp_resolved(&xs[0], syms))),
                            span: xs[0].span(),
                            origin,
                        };
                        let empty = CoreExpr {
                            kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))),
                            span,
                            origin,
                        };
                        let tail = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![inner, empty] },
                            span,
                            origin,
                        };
                        return CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![tag, tail] },
                            span,
                            origin,
                        };
                    }
                }
                let mut acc = CoreExpr {
                    kind: CoreExprKind::Lit(Literal::Syntax(Syntax::list(vec![], span, origin, tmpl.scopes().clone()))),
                    span,
                    origin,
                };
                for item in xs.iter().rev() {
                    if depth == 0
                        && let Some(sub) = item.as_list()
                        && !sub.is_empty()
                        && self.unshadowed_template_kw(&sub[0], "unsyntax-splicing", syms).is_some()
                    {
                        if sub.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unsyntax-splicing` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(item.span(), "")
                                    .with_origin(origin),
                            );
                            continue;
                        }
                        let spliced = self.expand_expr(&sub[1], syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxAppend, type_args: vec![], args: vec![spliced, acc] },
                            span: item.span(),
                            origin,
                        };
                    } else {
                        let elem = self.expand_quasisyntax(item, depth, origin, syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![elem, acc] },
                            span: item.span(),
                            origin,
                        };
                    }
                }
                acc
            }
            SyntaxKind::DottedList(xs, tail) => {
                let mut acc = self.expand_quasisyntax(tail, depth, origin, syms, origins, diags);
                for item in xs.iter().rev() {
                    if depth == 0
                        && let Some(sub) = item.as_list()
                        && !sub.is_empty()
                        && sub[0].as_symbol().is_some_and(|h| {
                            syms.resolve(h) == "unsyntax-splicing"
                                && self.store.resolve(h, sub[0].scopes(), sub[0].span(), syms).ok().flatten().is_none()
                        })
                    {
                        if sub.len() != 2 {
                            diags.push(
                                Diagnostic::error("`unsyntax-splicing` expects exactly 1 argument")
                                    .with_code("E0120")
                                    .with_span(item.span(), "")
                                    .with_origin(origin),
                            );
                            continue;
                        }
                        let spliced = self.expand_expr(&sub[1], syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxAppend, type_args: vec![], args: vec![spliced, acc] },
                            span: item.span(),
                            origin,
                        };
                    } else {
                        let elem = self.expand_quasisyntax(item, depth, origin, syms, origins, diags);
                        acc = CoreExpr {
                            kind: CoreExprKind::Intrinsic { op: Intrinsic::SyntaxCons, type_args: vec![], args: vec![elem, acc] },
                            span: item.span(),
                            origin,
                        };
                    }
                }
                acc
            }
            _ => CoreExpr {
                kind: CoreExprKind::Lit(Literal::Syntax(self.stamp_resolved(tmpl, syms))),
                span,
                origin,
            },
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn expand_let_star(
        &mut self,
        bindings: &[Syntax],
        body_forms: &[Syntax],
        span: Span,
        origin: flisp_common::OriginId,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> CoreExpr {
        if bindings.is_empty() {
            return self.expand_body(body_forms, span, origin, syms, origins, diags);
        }
        let b = &bindings[0];
        let Some(bl) = b.as_list() else {
            diags.error("`let*` binding must be `(pattern [Type] init)`", b.span());
            return self.expand_let_star(&bindings[1..], body_forms, span, origin, syms, origins, diags);
        };
        if bl.len() != 2 && bl.len() != 3 {
            diags.error("`let*` binding must have 2 or 3 elements", b.span());
            return CoreExpr {
                kind: CoreExprKind::Lit(Literal::Unit),
                span,
                origin,
            };
        }
        let (ty, init_syn) = if bl.len() == 3 {
            (self.parse_type_expr(&bl[1], syms, diags), &bl[2])
        } else {
            (None, &bl[1])
        };
        let init = self.expand_expr(init_syn, syms, origins, diags);
        let step_scope = self.scope_gen.fresh();
        let is_plain_ident = bl[0].as_symbol().is_some_and(|s| {
            syms.resolve(s) != "_"
                && !matches!(
                    self.store.resolve(s, bl[0].scopes(), bl[0].span(), syms),
                    Ok(Some(BindingEntry::VariantCtor { .. }))
                )
        });
        if is_plain_ident {
            let nsym = bl[0].as_symbol().unwrap();
            let bid = self.store.fresh_binding_id();
            self.store
                .add(nsym, bl[0].scopes().add(step_scope), BindingEntry::Local(bid));
            let next_bindings: Vec<Syntax> = bindings[1..].iter().map(|x| x.add_scope(step_scope)).collect();
            let next_body: Vec<Syntax> = body_forms.iter().map(|x| x.add_scope(step_scope)).collect();
            let rest = self.expand_let_star(&next_bindings, &next_body, span, origin, syms, origins, diags);
            CoreExpr {
                kind: CoreExprKind::Let {
                    id: bid,
                    name: nsym,
                    ty,
                    init: Box::new(init),
                    body: Box::new(rest),
                },
                span: b.span(),
                origin,
            }
        } else {
            let mut pat_bindings = HashSet::new();
            let pat = self.expand_pattern(&bl[0], step_scope, &mut pat_bindings, syms, diags);
            let next_bindings: Vec<Syntax> = bindings[1..].iter().map(|x| x.add_scope(step_scope)).collect();
            let next_body: Vec<Syntax> = body_forms.iter().map(|x| x.add_scope(step_scope)).collect();
            let rest = self.expand_let_star(&next_bindings, &next_body, span, origin, syms, origins, diags);
            let scrut = if let Some(t) = ty {
                CoreExpr { kind: CoreExprKind::Ann { expr: Box::new(init), ty: t }, span: b.span(), origin }
            } else {
                init
            };
            CoreExpr {
                kind: CoreExprKind::Match {
                    scrutinee: Box::new(scrut),
                    arms: vec![MatchArm { pattern: pat, guard: None, body: rest, span: b.span() }],
                },
                span: b.span(),
                origin,
            }
        }
    }

    fn expand_body(
        &mut self,
        forms: &[Syntax],
        span: Span,
        origin: flisp_common::OriginId,
        syms: &mut SymbolInterner,
        origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> CoreExpr {
        if forms.is_empty() {
            CoreExpr {
                kind: CoreExprKind::Lit(Literal::Unit),
                span,
                origin,
            }
        } else if forms.len() == 1 {
            self.expand_expr(&forms[0], syms, origins, diags)
        } else {
            let exprs = forms
                .iter()
                .map(|f| self.expand_expr(f, syms, origins, diags))
                .collect();
            CoreExpr {
                kind: CoreExprKind::Begin(exprs),
                span,
                origin,
            }
        }
    }

    fn expand_pattern(
        &mut self,
        syn: &Syntax,
        arm_scope: ScopeId,
        bindings: &mut HashSet<(SymbolId, ScopeSet)>,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Pattern {
        let span = syn.span();
        let mut resolve_head = |syn: &Syntax, syms: &SymbolInterner| {
            let head = self.reference_symbol(syn, syms)?;
            match self.store.resolve(head, syn.scopes(), syn.span(), syms) {
                Ok(entry) => entry,
                Err(diag) => {
                    diags.push(diag);
                    None
                }
            }
        };
        match syn.kind() {
            SyntaxKind::Symbol(s) if syms.resolve(*s) == "_" => Pattern::Wildcard(span),
            SyntaxKind::Symbol(_) | SyntaxKind::QualifiedSymbol { .. } => {
                if let Some(BindingEntry::VariantCtor { type_id, tag, .. }) = resolve_head(syn, syms) {
                    return Pattern::Variant {
                        type_id,
                        variant_tag: tag,
                        subpatterns: Vec::new(),
                        span,
                    };
                }
                let Some(name) = syn.as_symbol() else {
                    diags.error("invalid qualified variant pattern", span);
                    return Pattern::Wildcard(span);
                };
                let scopes = syn.scopes().add(arm_scope);
                if !bindings.insert((name, scopes.clone())) {
                    diags.error(format!("duplicate binding `{}` in match pattern", syms.resolve(name)), span);
                    return Pattern::Wildcard(span);
                }
                let id = self.store.fresh_binding_id();
                self.store.add(name, scopes, BindingEntry::Local(id));
                Pattern::Bind(id)
            }
            SyntaxKind::Bool(b) => Pattern::Literal(Literal::Bool(*b), span),
            SyntaxKind::Char(c) => Pattern::Literal(Literal::Char(*c), span),
            SyntaxKind::Int(v, s) => Pattern::Literal(Literal::Int(v.clone(), *s), span),
            SyntaxKind::Float(v, s) => Pattern::Literal(Literal::Float(*v, *s), span),
            SyntaxKind::String(s) => Pattern::Literal(Literal::String(s.clone()), span),
            SyntaxKind::Nil => Pattern::Literal(Literal::Unit, span),
            SyntaxKind::List(items) if !items.is_empty() => match resolve_head(&items[0], syms) {
                Some(BindingEntry::VariantCtor { type_id, tag, .. }) => Pattern::Variant {
                    type_id,
                    variant_tag: tag,
                    subpatterns: items[1..].iter()
                        .map(|p| self.expand_pattern(p, arm_scope, bindings, syms, diags))
                        .collect(),
                    span,
                },
                Some(BindingEntry::Type(type_id)) => {
                    if let Some(td) = self.type_defs.get(type_id.0 as usize)
                        && matches!(td.kind, TypeDefKind::Opaque { .. })
                        && !self.current_module_opaque_types.contains(&type_id)
                    {
                        diags.error(
                            format!("cannot destructure opaque type `{}` outside its defining module", syms.resolve(td.name)),
                            span,
                        );
                        return Pattern::Wildcard(span);
                    }
                    let mut fields = Vec::with_capacity(items.len() - 1);
                    let mut names = HashSet::new();
                    for field in &items[1..] {
                        let Some([name, sub]) = field.as_list() else {
                            diags.error("record pattern field must be `(name pattern)`", field.span());
                            continue;
                        };
                        let Some(name) = name.as_symbol() else {
                            diags.error("record pattern field name must be an identifier", name.span());
                            continue;
                        };
                        if !names.insert(name) {
                            diags.error(format!("duplicate record pattern field `{}`", syms.resolve(name)), field.span());
                            continue;
                        }
                        fields.push((name, self.expand_pattern(sub, arm_scope, bindings, syms, diags)));
                    }
                    Pattern::Record { type_id, fields, span }
                }
                _ => {
                    diags.error("invalid constructor or record pattern in `match` arm", span);
                    Pattern::Wildcard(span)
                }
            },
            _ => {
                diags.error("invalid pattern in `match` arm", span);
                Pattern::Wildcard(span)
            }
        }
    }

    /// Recursively stamps resolved `BindingId`s onto identifiers inside syntax objects
    /// passed to `operate` or `syntax` so `eval` enforces binding-identity exposure rules (Section 4.1).
    fn stamp_resolved(&self, syn: &Syntax, syms: &SymbolInterner) -> Syntax {
        match syn.kind() {
            SyntaxKind::Symbol(_) | SyntaxKind::QualifiedSymbol { .. } => {
                if syn.resolved().is_none() {
                    if let Some(name) = self.reference_symbol(syn, syms) {
                        if let Ok(Some(BindingEntry::Local(id) | BindingEntry::Global(id)
                            | BindingEntry::ProtocolMethod { binding_id: id, .. })) =
                            self.store.resolve(name, syn.scopes(), syn.span(), syms)
                        {
                            return syn.with_resolved(self.exposed_identity(id).0);
                        }
                    }
                }
                syn.clone()
            }
            SyntaxKind::List(xs) => {
                let mapped = xs.iter().map(|x| self.stamp_resolved(x, syms)).collect();
                Syntax::list(mapped, syn.span(), syn.origin(), syn.scopes().clone())
            }
            SyntaxKind::DottedList(xs, tail) => Syntax::new(
                SyntaxKind::DottedList(
                    xs.iter().map(|x| self.stamp_resolved(x, syms)).collect(),
                    self.stamp_resolved(tail, syms),
                ),
                syn.span(),
                syn.origin(),
                syn.scopes().clone(),
            ),
            _ => syn.clone(),
        }
    }

    fn reference_symbol(&self, syntax: &Syntax, syms: &SymbolInterner) -> Option<SymbolId> {
        match syntax.kind() {
            SyntaxKind::Symbol(name) => Some(*name),
            SyntaxKind::QualifiedSymbol { module, name } => {
                syms.lookup(&format!("{}::{}", syms.resolve(*module), syms.resolve(*name)))
            }
            _ => None,
        }
    }

    fn looks_like_type(&self, syn: &Syntax, syms: &SymbolInterner) -> bool {
        if let Some(s) = self.reference_symbol(syn, syms) {
            let name = syms.resolve(s);
            if self.active_type_params.contains(&s) || is_builtin_type_name(name) {
                return true;
            }
            if let Ok(Some(
                BindingEntry::Type(_)
                | BindingEntry::TypeFunction(_)
                | BindingEntry::TypeParameter(_),
            )) = self.store.resolve(s, syn.scopes(), syn.span(), syms)
            {
                return true;
            }
            return false;
        }
        if let Some(items) = syn.as_list() {
            if let Some(h) = items.first().and_then(|x| self.reference_symbol(x, syms)) {
                let name = syms.resolve(h);
                if is_builtin_type_constructor(name) {
                    return true;
                }
                match self.store.resolve(h, items[0].scopes(), items[0].span(), syms) {
                    Ok(Some(
                        BindingEntry::Type(_)
                        | BindingEntry::TypeFunction(_)
                        | BindingEntry::TypeParameter(_),
                    )) => return true,
                    Ok(Some(BindingEntry::Core(CoreForm::If))) if items.len() == 4 => {
                        return self.looks_like_type(&items[2], syms)
                            && self.looks_like_type(&items[3], syms);
                    }
                    Ok(Some(BindingEntry::Core(CoreForm::Let))) if items.len() == 3 => {
                        return self.looks_like_type(&items[2], syms);
                    }
                    _ => {}
                }
            }
        }
        false
    }

    fn parse_type_expr(
        &mut self,
        syn: &Syntax,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<TypeExpr> {
        self.parse_type_expr_in(syn, TypeParseContext::default(), syms, diags)
    }

    fn resolve_type_binding(
        &self,
        syn: &Syntax,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<Option<BindingEntry>> {
        match self.reference_symbol(syn, syms) {
            Some(sym) => self.store.resolve(sym, syn.scopes(), syn.span(), syms).map_err(|diag| diags.push(diag)).ok(),
            None => Some(None),
        }
    }

    fn parse_type_name(
        &self,
        syn: &Syntax,
        binding: Option<&BindingEntry>,
        check_names: bool,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<TypeExpr> {
        let span = syn.span();
        if let Some(name) = syn.as_symbol() {
            if self.active_type_params.contains(&name) {
                return Some(TypeExpr::Named(name, span));
            }
        }
        match binding {
            Some(BindingEntry::Type(id)) => return Some(TypeExpr::Nominal(*id, span)),
            Some(BindingEntry::TypeFunction(id)) => return Some(TypeExpr::TypeFn(*id, span)),
            Some(BindingEntry::TypeParameter(key)) => return Some(TypeExpr::Named(*key, span)),
            Some(BindingEntry::ConstParameter { .. }) => {
                let name = syn.as_symbol().expect("unqualified compile-time binding");
                diags.error(format!("compile-time value `{}` cannot be used as a type", syms.resolve(name)), span);
                return None;
            }
            _ => {}
        }
        match syn.kind() {
            SyntaxKind::Symbol(name) => {
                let spelling = syms.resolve(*name);
                if check_names && !is_builtin_type_name(spelling) {
                    diags.error(format!("unknown type `{spelling}`"), span);
                    return None;
                }
                Some(TypeExpr::Named(*name, span))
            }
            SyntaxKind::QualifiedSymbol { module, name } => {
                if check_names {
                    diags.error(format!("unknown type `{}::{}`", syms.resolve(*module), syms.resolve(*name)), span);
                    return None;
                }
                Some(TypeExpr::Qualified { module: *module, name: *name, span })
            }
            _ => {
                diags.error("expected a type expression", span);
                None
            }
        }
    }

    fn parse_type_expr_in(
        &mut self,
        syn: &Syntax,
        context: TypeParseContext<'_>,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<TypeExpr> {
        let span = syn.span();
        let Some((operator, args)) = syn.as_list().and_then(<[Syntax]>::split_first) else {
            let binding = self.resolve_type_binding(syn, syms, diags)?;
            return self.parse_type_name(syn, binding.as_ref(), context.check_names, syms, diags);
        };
        let binding = self.resolve_type_binding(operator, syms, diags)?;
        match binding {
            Some(BindingEntry::Core(CoreForm::If)) => {
                let [condition, then_ty, else_ty] = args else {
                    diags.error("type `if` expects a condition and two type branches", span);
                    return None;
                };
                let condition = self.parse_type_const_as(condition, TypeParamKind::Bool, syms, diags)?;
                // Branches still undergo syntax and kind checks, but resolve names only when selected.
                let branch_context = TypeParseContext { check_names: false, ..context };
                let then_ty = Box::new(self.parse_type_expr_in(then_ty, branch_context, syms, diags)?);
                let else_ty = Box::new(self.parse_type_expr_in(else_ty, branch_context, syms, diags)?);
                return Some(TypeExpr::If { condition, then_ty, else_ty, span });
            }
            Some(BindingEntry::Core(CoreForm::Let)) => {
                let [bindings, body] = args else {
                    diags.error("type `let` expects bindings and a type body", span);
                    return None;
                };
                let (bindings, body) = self.parse_type_let(bindings, body, syms, diags)?;
                let body = Box::new(self.parse_type_expr_in(&body, context, syms, diags)?);
                return Some(TypeExpr::Let { bindings, body, span });
            }
            _ => {}
        }
        let head = if matches!(operator.kind(), SyntaxKind::Symbol(_) | SyntaxKind::QualifiedSymbol { .. }) {
            self.parse_type_name(operator, binding.as_ref(), context.check_names, syms, diags)?
        } else {
            self.parse_type_expr_in(operator, context, syms, diags)?
        };
        let builtin = match &head {
            TypeExpr::Named(name, _) if !self.active_type_params.contains(name) => Some(syms.resolve(*name)),
            _ => None,
        };
        if matches!(builtin, Some("Fn" | "->")) && args.len() >= 2 {
            let sections = Self::split_params(&args[0], syms, diags)?;
            let mut params = Vec::with_capacity(sections.required.len() + sections.optional.len() + sections.keys.len());
            for ty in sections.required.iter().chain(sections.optional) {
                params.push(self.parse_type_expr_in(ty, context, syms, diags)?);
            }
            let mut arity = FnArity {
                optional: sections.optional.len(),
                keys: Vec::with_capacity(sections.keys.len()),
                nullable_payloads: Vec::new(),
            };
            let mut labels = HashSet::new();
            for entry in sections.keys {
                let Some([label, ty]) = entry.as_list() else {
                    diags.error("expected keyword type `(:name Type)`", entry.span());
                    return None;
                };
                let Some(key) = Self::keyword_label(label, syms) else {
                    diags.error("keyword label must be `:name`", label.span());
                    return None;
                };
                if !labels.insert(key) {
                    diags.error(format!("duplicate keyword parameter `{}`", syms.resolve(key)), label.span());
                    return None;
                }
                arity.keys.push(key);
                params.push(self.parse_type_expr_in(ty, context, syms, diags)?);
            }
            let rest = match sections.rest {
                Some(ty) => Some(Box::new(self.parse_type_expr_in(ty, context, syms, diags)?)),
                None => None,
            };
            let ret = Box::new(self.parse_type_expr_in(&args[1], context, syms, diags)?);
            let effects = match &args[2..] {
                [] => None,
                [marker, effect] if marker.as_symbol().map(|s| syms.resolve(s)) == Some("!") => {
                    Some(self.parse_effect_set(effect, syms, diags))
                }
                _ => {
                    diags.error("function type expects optional `! Effects` after its result", span);
                    return None;
                }
            };
            return Some(TypeExpr::Fn { params, arity, rest, ret, effects, span });
        }
        if builtin == Some("Array") {
            let [elem, len] = args else {
                diags.error("type `Array` expects 2 arguments: an element type and a compile-time I64 length", span);
                return None;
            };
            let elem = self.parse_type_expr_in(elem, context, syms, diags)?;
            let len = self.parse_type_const_as(len, TypeParamKind::I64, syms, diags)?;
            return Some(TypeExpr::App(Box::new(head), vec![elem, TypeExpr::Value(len)], span));
        }
        let function_id = match &head {
            TypeExpr::TypeFn(id, _) => Some(*id),
            _ => None,
        };
        if let Some(id) = function_id {
            let (name, arity) = if let Some(decl) = self.type_functions.get(id) {
                (decl.name, decl.params.len())
            } else {
                let decl = &context.pending[id - self.type_functions.len()];
                (decl.name, decl.params.len())
            };
            if arity != args.len() {
                diags.error(format!(
                    "type function `{}` expects {arity} argument(s), got {}", syms.resolve(name), args.len()
                ), span);
                return None;
            }
        }
        let mut parsed = Vec::with_capacity(args.len());
        for (i, arg) in args.iter().enumerate() {
            let kind = match function_id {
                Some(id) => match self.type_functions.get(id) {
                    Some(decl) => decl.params[i].kind,
                    None => context.pending[id - self.type_functions.len()].params[i].0.kind,
                },
                None => TypeParamKind::Type,
            };
            parsed.push(match kind {
                TypeParamKind::Type => self.parse_type_expr_in(arg, context, syms, diags)?,
                _ => TypeExpr::Value(self.parse_type_const_as(arg, kind, syms, diags)?),
            });
        }
        Some(TypeExpr::App(Box::new(head), parsed, span))
    }

    fn parse_type_let(
        &mut self,
        bindings: &Syntax,
        body: &Syntax,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<(Vec<(SymbolId, TypeConstExpr)>, Syntax)> {
        let Some(bindings) = bindings.as_list() else {
            diags.error("compile-time `let` expects a binding list", bindings.span());
            return None;
        };
        if bindings.is_empty() {
            return Some((Vec::new(), body.clone()));
        }
        let scope = self.scope_gen.fresh();
        let mut names = HashSet::new();
        let mut parsed = Vec::with_capacity(bindings.len());
        for binding in bindings {
            let Some([ident, value]) = binding.as_list() else {
                diags.error("compile-time `let` binding must be `(name value)`", binding.span());
                return None;
            };
            let Some(name) = ident.as_symbol() else {
                diags.error("compile-time `let` binding name must be an identifier", ident.span());
                return None;
            };
            if !names.insert(name) {
                diags.error("duplicate compile-time `let` binding", ident.span());
                return None;
            }
            let (value, kind) = self.parse_type_const(value, syms, diags)?;
            let name_key = type_binding_key(scope, name, syms);
            self.store.add(name, ident.scopes().add(scope), BindingEntry::ConstParameter { name: name_key, kind });
            parsed.push((name_key, value));
        }
        // Only the body receives the scope; all right-hand sides see the outer environment.
        Some((parsed, body.add_scope(scope)))
    }

    fn parse_type_const_as(
        &mut self,
        syn: &Syntax,
        expected: TypeParamKind,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<TypeConstExpr> {
        let (expr, actual) = self.parse_type_const(syn, syms, diags)?;
        if actual != expected {
            let kind_name = |kind| match kind {
                TypeParamKind::Type => "type",
                TypeParamKind::I64 => "I64",
                TypeParamKind::Bool => "Bool",
            };
            diags.error(format!(
                "expected a compile-time {} value, got {}", kind_name(expected), kind_name(actual)
            ), expr.span);
            return None;
        }
        Some(expr)
    }

    fn parse_type_const(
        &mut self,
        syn: &Syntax,
        syms: &mut SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<(TypeConstExpr, TypeParamKind)> {
        use TypeConstExprKind as Expr;
        use TypeConstOp as Op;
        use TypeParamKind::{Bool, I64};

        let span = syn.span();
        let (kind, value_kind) = match syn.kind() {
            SyntaxKind::Bool(value) => (Expr::Bool(*value), Bool),
            SyntaxKind::Int(value, IntSuffix::None | IntSuffix::I64) => {
                let Some(value) = value.to_i64() else {
                    diags.error("compile-time integer literal is out of range for I64", span);
                    return None;
                };
                (Expr::Int(value), I64)
            }
            SyntaxKind::Symbol(sym) => {
                if let Some(BindingEntry::ConstParameter { name, kind }) =
                    self.resolve_type_binding(syn, syms, diags)?
                {
                    (Expr::Var(name), kind)
                } else {
                    diags.error(format!("`{}` is not a compile-time value binding", syms.resolve(*sym)), span);
                    return None;
                }
            }
            SyntaxKind::List(items) if !items.is_empty() => {
                let (head, args) = items.split_first().expect("nonempty list");
                let (op, arg_kind, result) = match self.resolve_type_binding(head, syms, diags)? {
                    Some(BindingEntry::Core(CoreForm::If)) => {
                        let [condition, then_value, else_value] = args else {
                            diags.error("compile-time `if` expects a condition and two values", span);
                            return None;
                        };
                        let condition = self.parse_type_const_as(condition, Bool, syms, diags)?;
                        let (then_value, kind) = self.parse_type_const(then_value, syms, diags)?;
                        let else_value = self.parse_type_const_as(else_value, kind, syms, diags)?;
                        let kind_expr = Expr::If(Box::new(condition), Box::new(then_value), Box::new(else_value));
                        return Some((TypeConstExpr { kind: kind_expr, span }, kind));
                    }
                    Some(BindingEntry::Core(CoreForm::Let)) => {
                        let [bindings, body] = args else {
                            diags.error("compile-time `let` expects bindings and a value body", span);
                            return None;
                        };
                        let (bindings, body) = self.parse_type_let(bindings, body, syms, diags)?;
                        let (body, kind) = self.parse_type_const(&body, syms, diags)?;
                        return Some((TypeConstExpr { kind: Expr::Let(bindings, Box::new(body)), span }, kind));
                    }
                    Some(BindingEntry::Core(CoreForm::And)) => (Op::And, Some(Bool), Bool),
                    Some(BindingEntry::Core(CoreForm::Or)) => (Op::Or, Some(Bool), Bool),
                    Some(BindingEntry::Intrinsic(Intrinsic::IntAdd)) => (Op::Add, Some(I64), I64),
                    Some(BindingEntry::Intrinsic(Intrinsic::IntSub)) => (Op::Sub, Some(I64), I64),
                    Some(BindingEntry::Intrinsic(Intrinsic::IntMul)) => (Op::Mul, Some(I64), I64),
                    Some(BindingEntry::Intrinsic(Intrinsic::IntDiv)) => (Op::Div, Some(I64), I64),
                    Some(BindingEntry::Intrinsic(Intrinsic::IntRem)) => (Op::Rem, Some(I64), I64),
                    Some(BindingEntry::Intrinsic(Intrinsic::Eq)) => (Op::Eq, None, Bool),
                    Some(BindingEntry::Intrinsic(Intrinsic::Ne)) => (Op::Ne, None, Bool),
                    Some(BindingEntry::Intrinsic(Intrinsic::Lt)) => (Op::Lt, Some(I64), Bool),
                    Some(BindingEntry::Intrinsic(Intrinsic::Le)) => (Op::Le, Some(I64), Bool),
                    Some(BindingEntry::Intrinsic(Intrinsic::Gt)) => (Op::Gt, Some(I64), Bool),
                    Some(BindingEntry::Intrinsic(Intrinsic::Ge)) => (Op::Ge, Some(I64), Bool),
                    Some(BindingEntry::Intrinsic(Intrinsic::BoolNot)) => (Op::Not, Some(Bool), Bool),
                    _ => {
                        diags.error("operator is not permitted in a compile-time expression", head.span());
                        return None;
                    }
                };
                let arity = if matches!(op, Op::Not) { 1 } else { 2 };
                if args.len() != arity {
                    diags.error(format!("compile-time operator expects {arity} argument(s), got {}", args.len()), span);
                    return None;
                }
                let (first, arg_kind) = match arg_kind {
                    Some(kind) => (self.parse_type_const_as(&args[0], kind, syms, diags)?, kind),
                    None => self.parse_type_const(&args[0], syms, diags)?,
                };
                let operands = if arity == 1 {
                    vec![first]
                } else {
                    vec![first, self.parse_type_const_as(&args[1], arg_kind, syms, diags)?]
                };
                (Expr::Op(op, operands), result)
            }
            _ => {
                diags.error("expected a compile-time I64 or Bool expression", span);
                return None;
            }
        };
        Some((TypeConstExpr { kind, span }, value_kind))
    }

    fn split_params<'a>(
        syntax: &'a Syntax,
        syms: &SymbolInterner,
        diags: &mut DiagnosticBag,
    ) -> Option<ParamSections<'a>> {
        let Some(items) = syntax.as_list() else {
            diags.error("expected a proper parameter list (use `&rest` for a rest parameter)", syntax.span());
            return None;
        };
        let marker = |syn: &Syntax| syn.as_symbol().map(|s| syms.resolve(s)).filter(|s| s.starts_with('&'));
        let split = |items: &'a [Syntax]| {
            items.split_at(items.iter().position(|s| marker(s).is_some()).unwrap_or(items.len()))
        };
        let (required, mut rem) = split(items);
        let mut out = ParamSections { required, ..ParamSections::default() };
        if let Some((head, tail)) = rem.split_first() {
            if marker(head) == Some("&optional") {
                (out.optional, rem) = split(tail);
                if out.optional.is_empty() {
                    diags.error("`&optional` must introduce at least one parameter", head.span());
                    return None;
                }
            }
        }
        if let Some((head, tail)) = rem.split_first() {
            if marker(head) == Some("&rest") {
                let Some((param, tail)) = tail.split_first().filter(|(param, _)| marker(param).is_none()) else {
                    diags.error("`&rest` must be followed by one parameter", head.span());
                    return None;
                };
                out.rest = Some(param);
                rem = tail;
            }
        }
        if let Some((head, tail)) = rem.split_first() {
            if marker(head) == Some("&key") {
                (out.keys, rem) = split(tail);
                if out.keys.is_empty() {
                    diags.error("`&key` must introduce at least one parameter", head.span());
                    return None;
                }
            }
        }
        if let Some(extra) = rem.first() {
            diags.error("invalid lambda-list order; expected required parameters, `&optional`, `&rest`, then `&key`", extra.span());
            return None;
        }
        Some(out)
    }

    fn keyword_label(syntax: &Syntax, syms: &SymbolInterner) -> Option<SymbolId> {
        syntax.as_symbol().filter(|s| syms.resolve(*s).strip_prefix(':').is_some_and(|s| !s.is_empty()))
    }

    fn expand_call_args(
        &mut self, items: &[Syntax], syms: &mut SymbolInterner, origins: &mut OriginTable,
        diags: &mut DiagnosticBag,
    ) -> (Vec<CoreExpr>, Vec<(SymbolId, CoreExpr)>) {
        let mut args = Vec::new();
        let mut keywords = Vec::new();
        let mut in_keywords = false;
        let mut items = items.iter().peekable();
        while let Some(item) = items.next() {
            if let Some(key) = Self::keyword_label(item, syms) {
                in_keywords = true;
                if items.peek().is_some_and(|v| Self::keyword_label(v, syms).is_none()) {
                    let value = self.expand_expr(items.next().unwrap(), syms, origins, diags);
                    keywords.push((key, value));
                } else {
                    diags.error(format!("keyword `{}` requires a value", syms.resolve(key)), item.span());
                }
            } else if in_keywords {
                diags.error("positional argument cannot follow keyword arguments", item.span());
            } else {
                args.push(self.expand_expr(item, syms, origins, diags));
            }
        }
        (args, keywords)
    }

    fn bind_param(
        &mut self, name: &Syntax, ty: Option<TypeExpr>, scope: ScopeId, names: &mut HashSet<(SymbolId, ScopeSet)>,
        syms: &SymbolInterner, diags: &mut DiagnosticBag,
    ) -> Option<Param> {
        let Some(sym) = name.as_symbol().filter(|s| !syms.resolve(*s).starts_with([':', '&'])) else {
            diags.error("parameter name must be an identifier", name.span());
            return None;
        };
        let scoped = name.scopes().add(scope);
        if !names.insert((sym, scoped.clone())) {
            diags.error("duplicate parameter name", name.span());
            return None;
        }
        let id = self.store.fresh_binding_id();
        self.store.add(sym, scoped, BindingEntry::Local(id));
        Some(Param { id, name: sym, ty, span: name.span() })
    }

    fn expand_plain_param(
        &mut self, p: &Syntax, scope: ScopeId, names: &mut HashSet<(SymbolId, ScopeSet)>,
        syms: &mut SymbolInterner, diags: &mut DiagnosticBag,
    ) -> Option<Param> {
        let (name, ty) = if p.as_symbol().is_some() {
            (p, None)
        } else if let Some([name, ty]) = p.as_list() {
            (name, Some(self.parse_type_expr(ty, syms, diags)?))
        } else {
            diags.error("expected a parameter name or `(name Type)`", p.span());
            return None;
        };
        self.bind_param(name, ty, scope, names, syms, diags)
    }

    fn expand_default_param(
        &mut self, p: &Syntax, keyword: bool, scope: ScopeId, names: &mut HashSet<(SymbolId, ScopeSet)>,
        syms: &mut SymbolInterner, origins: &mut OriginTable, diags: &mut DiagnosticBag,
    ) -> Option<(Option<SymbolId>, DefaultParam)> {
        let Some([name, ty, init, supplied @ ..]) = p.as_list().filter(|p| (3..=4).contains(&p.len())) else {
            diags.error("expected `(name Type default [supplied?])`", p.span());
            return None;
        };
        let (label, name) = if keyword {
            if let Some([label, name]) = name.as_list() {
                let Some(label) = Self::keyword_label(label, syms) else {
                    diags.error("keyword label must be `:name`", label.span());
                    return None;
                };
                (Some(label), name)
            } else if let Some(sym) = name.as_symbol() {
                (Some(syms.intern(&format!(":{}", syms.resolve(sym)))), name)
            } else {
                diags.error("keyword parameter name must be an identifier or `(:label name)`", name.span());
                return None;
            }
        } else {
            (None, name)
        };
        let ty = self.parse_type_expr(ty, syms, diags)?;
        let default = self.expand_expr(&init.add_scope(scope), syms, origins, diags);
        let param = self.bind_param(name, Some(ty), scope, names, syms, diags)?;
        let supplied = if let [name] = supplied {
            Some(self.bind_param(name, None, scope, names, syms, diags)?)
        } else {
            None
        };
        Some((label, DefaultParam { param, default, supplied }))
    }

    fn parse_effect_set(&self, syntax: &Syntax, syms: &SymbolInterner, diags: &mut DiagnosticBag) -> flisp_ir::EffectRowExpr {
        let mut concrete = EffectSet::PURE;
        let mut vars = Vec::new();
        if matches!(syntax.kind(), SyntaxKind::Nil) {
            return flisp_ir::EffectRowExpr { concrete, vars };
        }
        for item in syntax.as_list().unwrap_or_else(|| std::slice::from_ref(syntax)) {
            let Some(sym) = item.as_symbol() else {
                diags.error("unknown effect in annotation", item.span());
                continue;
            };
            let name = syms.resolve(sym);
            let effect = match name {
                "Pure" | "|" => continue,
                "Read" => Effect::Read,
                "Write" => Effect::Write,
                "Alloc" => Effect::Alloc,
                "Io" => Effect::Io,
                "Raise" => Effect::Raise,
                "Capture" => Effect::Capture,
                "Suspend" => Effect::Suspend,
                _ if name.chars().next().is_some_and(|c| c.is_ascii_lowercase()) => {
                    if !vars.contains(&sym) {
                        vars.push(sym);
                    }
                    continue;
                }
                _ => {
                    diags.error(format!("unknown effect `{name}` in annotation"), item.span());
                    continue;
                }
            };
            concrete = concrete.union(EffectSet(effect as u16));
        }
        flisp_ir::EffectRowExpr { concrete, vars }
    }

}

#[cfg(test)]
mod tests {
    use super::*;
    use flisp_common::SourceMap;
    use flisp_syntax::read_all;

    #[test]
    fn hygienic_macro_resists_local_if_shadowing_and_temp_capture() {
        // Section 1.2 exact example: macro refers hygienically to core `if` even when local `if` is shadowed,
        // and macro-introduced `tmp` never captures caller's `tmp`!
        let src = r#"
            (defmacro my-when (test body)
              (quasisyntax
                (let ((tmp (unsyntax test)))
                  (if tmp
                      (begin (unsyntax body) ())
                      ()))))

            (defn test-hygiene ((tmp I64)) Unit
              (let ((if 999))
                (my-when (> tmp 0) (+ tmp if))))
        "#;
        let mut sm = SourceMap::new();
        let fid = sm.add_file("hygiene.fl", src);
        let mut syms = SymbolInterner::new();
        let mut origins = OriginTable::new();
        let mut diags = DiagnosticBag::new();
        let forms = read_all(fid, src, &mut syms, &mut origins, &mut diags);
        let mut exp = Expander::new(ExpandConfig::default(), &mut syms);
        let out = exp.expand_module("hygiene", &forms, &mut syms, &mut origins, &mut diags);
        assert!(
            !diags.has_errors(),
            "diagnostics:\n{}",
            diags.render_all(&sm, Some(&origins), Some(&syms))
        );
        assert_eq!(out.module.defs.len(), 1);
        // Verify the expanded body contains a CoreExprKind::If (NOT an App of local `if`!),
        // AND the macro's `tmp` and caller's `tmp` got DIFFERENT BindingIds!
        let CoreExprKind::Fn { params, body, .. } = &out.module.defs[0].init.kind else {
            panic!("expected fn");
        };
        let caller_tmp_id = params[0].id;
        let CoreExprKind::Let {
            id: local_if_id,
            body: let_body,
            ..
        } = &body.kind
        else {
            panic!("expected outer let binding `if`");
        };
        let CoreExprKind::Let {
            id: macro_tmp_id,
            body: if_expr,
            ..
        } = &let_body.kind
        else {
            panic!("expected macro-introduced let binding `tmp`");
        };
        assert_ne!(caller_tmp_id, *macro_tmp_id, "hygiene violated: tmp captured!");
        let CoreExprKind::If { then_branch, .. } = &if_expr.kind else {
            panic!("hygiene violated: core `if` was shadowed!");
        };
        // Inside `then_branch`, `(+ tmp if)` must refer to `caller_tmp_id` and `local_if_id`!
        let CoreExprKind::Begin(bexprs) = &then_branch.kind else {
            panic!("expected begin");
        };
        let CoreExprKind::Intrinsic { args, .. } = &bexprs[0].kind else {
            panic!("expected + intrinsic");
        };
        assert!(matches!(args[0].kind, CoreExprKind::Var { id, .. } if id == caller_tmp_id));
        assert!(matches!(args[1].kind, CoreExprKind::Var { id, .. } if id == *local_if_id));
    }
}
