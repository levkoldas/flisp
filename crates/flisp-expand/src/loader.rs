use crate::expander::{ExpandConfig, ExpandOutput, Expander};
use flisp_common::{
    Diagnostic, DiagnosticBag, FileId, Fingerprint, OriginTable, Sha256, SourceMap, Span, SymbolId, SymbolInterner,
};
use flisp_ir::{CompilationInterface, CoreDef, CoreModule, ModuleId};
use flisp_syntax::{Syntax, read_all};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

/// Module roots, in search order. Only an explicitly supplied root or an
/// installed/discovered stdlib root may expose flat `std::` names; an
/// importer's sibling `core.fl` is not a candidate for `std::core`.
pub struct ModuleSearchPaths {
    roots: Vec<(PathBuf, bool)>,
}

impl ModuleSearchPaths {
    pub fn discover(entry_file: Option<&Path>, extra: &[PathBuf]) -> Self {
        let mut paths = Self { roots: Vec::new() };
        if let Some(parent) = entry_file.and_then(Path::parent).filter(|p| !p.as_os_str().is_empty()) {
            paths.add(parent.to_owned(), false);
        }
        for path in extra {
            paths.add(path.clone(), true);
        }
        if let Ok(value) = std::env::var("FLISP_PATH") {
            let separator = if cfg!(windows) { ';' } else { ':' };
            for path in value.split(separator).filter(|path| !path.is_empty()) {
                paths.add(path.into(), true);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(parent) = exe.parent() {
                let library = parent.join("stdlib");
                if library.is_dir() {
                    paths.add(library, true);
                }
            }
        }
        if let Ok(cwd) = std::env::current_dir() {
            for root in cwd.ancestors().take(5) {
                let library = root.join("stdlib");
                if library.is_dir() {
                    paths.add(root.to_owned(), false);
                    paths.add(library, true);
                    break;
                }
            }
        }
        paths
    }

    fn add(&mut self, path: PathBuf, flat_std: bool) {
        if let Some((_, existing)) = self.roots.iter_mut().find(|(root, _)| *root == path) {
            *existing |= flat_std;
        } else {
            self.roots.push((path, flat_std));
        }
    }

    pub fn resolve(&self, module: &str) -> Option<PathBuf> {
        self.resolve_from(module, None, false)
    }

    fn resolve_from(&self, module: &str, local_dir: Option<&Path>, interfaces: bool) -> Option<PathBuf> {
        let mut segments = Vec::new();
        for seg in module.split("::") {
            if seg.is_empty() || seg == "." || seg == ".." || seg.contains('/') || seg.contains('\\') {
                return None;
            }
            segments.push(seg);
        }
        let append_ext = |segments: &[&str], ext: &str| -> PathBuf {
            let mut p = PathBuf::new();
            for &seg in &segments[..segments.len() - 1] {
                p.push(seg);
            }
            p.push(format!("{}.{ext}", segments[segments.len() - 1]));
            p
        };
        let qualified: PathBuf = segments.iter().collect();
        let filename = append_ext(&segments, "fl");
        let dir_module = qualified.join("mod.fl");
        let standard = segments.first().copied().filter(|&s| s == "std").and_then(|_| {
            let tail = &segments[1..];
            if tail.is_empty() {
                return None;
            }
            let flat = append_ext(tail, "fl");
            Some((PathBuf::from("stdlib").join(&flat), flat))
        });
        let probe = |candidate: PathBuf| {
            if candidate.is_file() {
                return Some(candidate);
            }
            if interfaces {
                let mut fli = candidate.into_os_string();
                let s = fli.to_string_lossy();
                if let Some(stem) = s.strip_suffix(".fl") {
                    let fli_path = PathBuf::from(format!("{stem}.fli"));
                    if fli_path.is_file() {
                        return Some(fli_path);
                    }
                } else {
                    fli.push(".fli");
                    let fli_path = PathBuf::from(fli);
                    if fli_path.is_file() {
                        return Some(fli_path);
                    }
                }
            }
            None
        };
        let roots = local_dir.into_iter().map(|dir| (dir, false))
            .chain(self.roots.iter().map(|(dir, flat)| (dir.as_path(), *flat)));
        for (root, flat_std) in roots {
            if let Some((nested, flat)) = &standard {
                if let Some(path) = probe(root.join(nested)) { return Some(path); }
                if flat_std {
                    if let Some(path) = probe(root.join(flat)) { return Some(path); }
                }
            }
            for suffix in [&filename, &dir_module] {
                if let Some(path) = probe(root.join(suffix)) { return Some(path); }
            }
        }
        None
    }
}

/// Extract module name string from either a bare `Symbol` (`util`) or `QualifiedSymbol` (`std::vec`).
pub fn syntax_module_name(s: &Syntax, syms: &SymbolInterner) -> Option<String> {
    match s.kind() {
        flisp_syntax::SyntaxKind::Symbol(sym) => Some(syms.resolve(*sym).to_owned()),
        flisp_syntax::SyntaxKind::QualifiedSymbol { module, name } => {
            Some(format!("{}::{}", syms.resolve(*module), syms.resolve(*name)))
        }
        _ => None,
    }
}

/// Extract all `(import ...)` and `(import-syntax ...)` module names from top-level syntax forms.
pub fn extract_imports(forms: &[Syntax], syms: &SymbolInterner) -> Vec<(String, Span)> {
    let mut out = Vec::new();
    let mut worklist = vec![forms.iter()];
    while let Some(current) = worklist.last_mut() {
        let Some(f) = current.next() else {
            worklist.pop();
            continue;
        };
        let Some(items) = f.as_list() else {
            continue;
        };
        let Some(head_sym) = items.first().and_then(|x| x.as_symbol()) else {
            continue;
        };
        let nested = match syms.resolve(head_sym) {
            "module" => items.get(2..),
            "begin" => items.get(1..),
            "import" | "import-syntax" => {
                if let Some(m_name) = items.get(1).and_then(|x| syntax_module_name(x, syms)) {
                    out.push((m_name, f.span()));
                }
                None
            }
            _ => None,
        };
        if let Some(nested) = nested.filter(|forms| !forms.is_empty()) {
            worklist.push(nested.iter());
        }
    }
    out
}

enum ModuleUnit {
    Source { file_id: FileId, forms: Vec<Syntax> },
    Interface { path: PathBuf, span: Span, fingerprint: Fingerprint, data: CompilationInterface },
}

struct ModuleNode {
    requested: String,
    display: String,
    unit: Option<ModuleUnit>,
    imports: HashMap<SymbolId, usize>,
    edges: Vec<(usize, Span)>,
}

impl ModuleNode {
    fn new(requested: String, display: String, unit: ModuleUnit) -> Self {
        Self { requested, display, unit: Some(unit), imports: HashMap::new(), edges: Vec::new() }
    }
}

/// Load an entry Flisp source + all transitive `(import ...)` dependencies from disk,
/// validate acyclicity, expand every module hygienically in topological order with a shared `Expander`,
/// and merge into a single unified `ExpandOutput` for whole-program typechecking & native optimization!
#[allow(clippy::too_many_arguments)]
pub fn load_and_expand_graph(
    entry_name: &str,
    entry_file: Option<&Path>,
    entry_src: &str,
    extra_search_paths: &[PathBuf],
    config: ExpandConfig,
    sm: &mut SourceMap,
    syms: &mut SymbolInterner,
    origins: &mut OriginTable,
    diags: &mut DiagnosticBag,
) -> ExpandOutput {
    let search_paths = ModuleSearchPaths::discover(entry_file, extra_search_paths);
    let interfaces = config.compiler_interfaces;
    let entry_display = entry_file.map(|p| p.display().to_string()).unwrap_or_else(|| format!("{entry_name}.fl"));
    let entry_fid = sm.add_file(entry_display.clone(), entry_src);
    let entry_source = &sm.get(entry_fid).expect("just added entry source").src;
    let entry_forms = read_all(entry_fid, entry_source, syms, origins, diags);
    let entry_imports = extract_imports(&entry_forms, syms);

    // Fast path: no imports at all -> expand directly as a single module!
    if entry_imports.is_empty() {
        let mut exp = Expander::new(config, syms);
        exp.current_base_dir = entry_file
            .and_then(Path::parent)
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf);
        let mut expanded = exp.expand_module(entry_name, &entry_forms, syms, origins, diags);
        exp.current_base_dir = None;
        if interfaces {
            expanded.interface_bindings = exp.take_interface_bindings(0);
        }
        if !expanded.compile_time_files.contains(&entry_display) {
            expanded.compile_time_files.insert(0, entry_display);
        }
        let mut hasher = Sha256::new();
        hasher.update(&expanded.cache_fingerprint.0);
        hasher.update_str(entry_source);
        expanded.cache_fingerprint = hasher.finalize();
        return expanded;
    }

    let mut graph = vec![ModuleNode::new(entry_name.to_owned(), entry_display,
        ModuleUnit::Source { file_id: entry_fid, forms: entry_forms })];
    let mut identities = HashMap::new();
    let entry_path = entry_file.and_then(|path| path.canonicalize().ok());
    if let Some(path) = &entry_path {
        identities.insert(path.clone(), 0);
    }
    let entry_dir = entry_path.as_deref().or(entry_file).and_then(Path::parent).map(Path::to_owned);
    let mut queue = VecDeque::from([(0, entry_dir, entry_imports)]);

    // Keep search spelling, canonical file identity, and logical linker owner
    // separate. One importer's `helper` says nothing about another's.
    // https://ocaml.org/manual/5.3/depend.html
    while let Some((importer, directory, requests)) = queue.pop_front() {
        let mut seen = HashSet::new();
        for (requested, span) in requests {
            let symbol = syms.intern(&requested);
            if !seen.insert(symbol) {
                continue;
            }
            let Some(path) = search_paths.resolve_from(&requested, directory.as_deref(), interfaces) else {
                diags.push(Diagnostic::error(format!("cannot find imported module `{requested}` in search paths"))
                    .with_code("E0140").with_span(span, ""));
                continue;
            };
            let identity = match path.canonicalize() {
                Ok(identity) => identity,
                Err(error) => {
                    diags.push(Diagnostic::error(format!("cannot resolve imported module `{requested}` at `{}`: {error}", path.display()))
                        .with_code("E0141").with_span(span, ""));
                    continue;
                }
            };
            let provider = if let Some(&index) = identities.get(&identity) {
                index
            } else {
                let index = graph.len();
                let display = path.display().to_string();
                let unit = if path.extension().is_some_and(|ext| ext == "fli") {
                    let interface = std::fs::read(&identity).map_err(|error| error.to_string()).and_then(|bytes| {
                        let data = CompilationInterface::decode(&bytes, syms)?;
                        if data.target != config.target {
                            return Err(format!("target mismatch: expected {}, found {}", config.target, data.target));
                        }
                        Ok((Fingerprint::hash_bytes(&bytes), data))
                    });
                    match interface {
                        Ok((fingerprint, data)) => ModuleUnit::Interface { path, span, fingerprint, data },
                        Err(error) => {
                            diags.push(Diagnostic::error(format!("cannot import `{display}`: {error}"))
                                .with_code("E0142").with_span(span, "compiled interface"));
                            continue;
                        }
                    }
                } else {
                    let source = match std::fs::read_to_string(&identity) {
                        Ok(source) => source,
                        Err(error) => {
                            diags.push(Diagnostic::error(format!("failed to read imported module `{requested}` at `{display}`: {error}"))
                                .with_code("E0141").with_span(span, ""));
                            continue;
                        }
                    };
                    let file_id = sm.add_file(display.clone(), source);
                    let forms = read_all(file_id, &sm.get(file_id).expect("just added import source").src, syms, origins, diags);
                    let imports = extract_imports(&forms, syms);
                    if !imports.is_empty() {
                        queue.push_back((index, identity.parent().map(Path::to_owned), imports));
                    }
                    ModuleUnit::Source { file_id, forms }
                };
                identities.insert(identity, index);
                graph.push(ModuleNode::new(requested, display, unit));
                index
            };
            graph[importer].imports.insert(symbol, provider);
            graph[importer].edges.push((provider, span));
        }
    }

    let order = match dependency_order(&graph) {
        Ok(order) => order,
        Err(error) => {
            diags.push(error);
            let mut exp = Expander::new(config, syms);
            return exp.expand_module(entry_name, &[], syms, origins, diags);
        }
    };

    // Expand every module in topological order inside a shared Expander (each gets its own hygienic ScopeId!)
    let mut exp = Expander::new(config.clone(), syms);
    let mut merged_defs: Vec<CoreDef> = Vec::new();
    let mut imported_definitions = HashMap::new();
    let mut public_definitions = HashSet::new();
    let mut owners = HashMap::new();
    let mut module_identities = vec![None; graph.len()];
    let mut runtime_imports = Vec::new();
    let mut entry_sym = None;
    let mut entry_exports = Vec::new();
    let mut entry_imports_out = Vec::new();
    let mut external_declarations = Vec::new();
    let mut initialized_interfaces = HashSet::new();
    let mut concurrency_required = false;
    let mut compile_time_files: Vec<String> = Vec::new();
    let mut hasher = Sha256::new();
    hasher.update_str(entry_name);
    hasher.update_str(config.target.triple_str());

    let main_sym = syms.intern("main");

    for index in order {
        let node = &mut graph[index];
        let unit = node.unit.take().expect("one expansion per source file");
        let mod_name = &node.requested;
        hasher.update_str(mod_name);
        let (file_id, forms) = match unit {
            ModuleUnit::Source { file_id, forms } => (file_id, forms),
            ModuleUnit::Interface { path, span, fingerprint, data } => {
                let module = data.module;
                let required = data.initialization_required;
                let conc_req = data.concurrency_required;
                hasher.update(&fingerprint.0);
                match exp.import_interface(index, data, span, syms) {
                    Ok(declarations) => {
                        compile_time_files.push(path.display().to_string());
                        module_identities[index] = Some(module);
                        if required { initialized_interfaces.insert(module); }
                        if conc_req { concurrency_required = true; }
                        for (owner, decl) in declarations {
                            imported_definitions.insert(decl.id, owner);
                            external_declarations.push(decl);
                        }
                        register_owner(&graph, &mut owners, index, module, syms, diags);
                    }
                    Err(error) => diags.push(Diagnostic::error(format!("cannot import `{}`: {error}", path.display()))
                        .with_code("E0142").with_span(span, "compiled interface")),
                }
                continue;
            }
        };
        let is_entry = index == 0;
        let file = sm.get(file_id).expect("loaded module source");
        hasher.update_str(&file.src);
        compile_time_files.push(file.name.clone());

        exp.current_base_dir = std::path::Path::new(&file.name)
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(std::path::Path::to_path_buf);
        let out = exp.expand_resolved_module(index, mod_name, &node.imports, &forms, syms, origins, diags);
        exp.current_base_dir = None;
        let dependencies: Vec<_> = out.module.imports.iter().filter(|i| !i.is_compile_time)
            .filter_map(|i| node.imports.get(&i.module_name).and_then(|&provider| module_identities[provider])).collect();
        module_identities[index] = Some(out.module.name);
        register_owner(&graph, &mut owners, index, out.module.name, syms, diags);
        if !dependencies.is_empty() {
            runtime_imports.push((out.module.name, dependencies));
        }
        for mut def in out.module.defs {
            if !is_entry {
                imported_definitions.insert(def.id, out.module.name);
                // Dependency bindings are not public exports of the entry module.
                def.exported = false;
                if def.name == main_sym && !interfaces {
                    def.name = syms.intern(&format!("__dep_main${index}"));
                }
            }
            merged_defs.push(def);
        }
        if is_entry {
            public_definitions = out.public_definitions;
            public_definitions.retain(|id| !imported_definitions.contains_key(id));
            entry_sym = Some(out.module.name);
            entry_exports = out.module.exports;
            entry_imports_out = out.module.imports;
        }
    }
    let mut input_paths: HashSet<&str> = compile_time_files.iter().map(String::as_str).collect();
    let mut macro_files = Vec::new();
    for (path, bytes) in &exp.read_files {
        hasher.update_str(path);
        hasher.update_u64(bytes.len() as u64);
        hasher.update(bytes);
        if input_paths.insert(path) {
            macro_files.push(path.clone());
        }
    }
    compile_time_files.extend(macro_files);

    ExpandOutput {
        module: CoreModule {
            id: ModuleId(0),
            name: entry_sym.expect("expanded entry module"),
            imports: entry_imports_out,
            exports: entry_exports,
            type_defs: exp.type_defs().to_vec(),
            type_functions: exp.type_functions().to_vec(),
            protocol_defs: exp.protocol_defs().to_vec(),
            protocol_impls: exp.protocol_impls().to_vec(),
            defs: merged_defs,
        },
        cache_fingerprint: hasher.finalize(),
        compile_time_files,
        public_definitions,
        imported_definitions,
        runtime_imports,
        interface_bindings: if interfaces { exp.take_interface_bindings(0) } else { Vec::new() },
        external_declarations,
        initialized_interfaces,
        concurrency_required,
    }
}

fn register_owner(graph: &[ModuleNode], owners: &mut HashMap<SymbolId, usize>, index: usize,
                  owner: SymbolId, syms: &SymbolInterner, diags: &mut DiagnosticBag) {
    use std::collections::hash_map::Entry;
    match owners.entry(owner) {
        Entry::Vacant(entry) => { entry.insert(index); }
        Entry::Occupied(entry) => diags.push(Diagnostic::error(format!(
            "duplicate module identity `{}`: `{}` and `{}`",
            syms.resolve(owner), graph[*entry.get()].display, graph[index].display,
        )).with_code("E0143")),
    }
}

/// Iterative three-color DFS. The active state stores the position in the
/// explicit stack, so a cycle diagnostic can describe the back-edge path.
/// Each vertex and edge is visited once, in source import order.
fn dependency_order(graph: &[ModuleNode]) -> Result<Vec<usize>, Diagnostic> {
    #[derive(Clone, Copy)]
    enum State { Unvisited, Active(usize), Done }
    let mut state = vec![State::Unvisited; graph.len()];
    let mut order = Vec::with_capacity(graph.len());
    let mut stack = vec![(0, graph[0].edges.iter())];
    state[0] = State::Active(0);
    while let Some((index, edges)) = stack.last_mut() {
        if let Some(&(dependency, span)) = edges.next() {
            match state[dependency] {
                State::Done => {}
                State::Active(start) => {
                    let mut cycle = stack[start..].iter().map(|&(index, _)| graph[index].display.as_str()).collect::<Vec<_>>();
                    cycle.push(&graph[dependency].display);
                    return Err(Diagnostic::error(format!(
                        "cyclic compile-time expansion import detected: {}", cycle.join(" -> "),
                    )).with_code("E0110").with_span(span, "back edge closes this cycle"));
                }
                State::Unvisited => {
                    state[dependency] = State::Active(stack.len());
                    stack.push((dependency, graph[dependency].edges.iter()));
                }
            }
        } else {
            order.push(*index);
            state[*index] = State::Done;
            stack.pop();
        }
    }
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn module_order_handles_deep_imports_and_reports_the_back_edge() {
        const MODULES: usize = 40_000;
        let mut graph = (0..MODULES).map(|i| {
            let name = format!("m{i}");
            let mut node = ModuleNode::new(name.clone(), name,
                ModuleUnit::Source { file_id: Span::DUMMY.file, forms: Vec::new() });
            if i + 1 < MODULES { node.edges.push((i + 1, Span::DUMMY)); }
            node
        }).collect::<Vec<_>>();
        let order = dependency_order(&graph).unwrap();
        assert_eq!(order.len(), MODULES);
        assert_eq!(order[0], MODULES - 1);
        assert_eq!(order[MODULES - 1], 0);
        graph[MODULES - 1].edges.push((MODULES - 2, Span::DUMMY));
        let error = dependency_order(&graph).unwrap_err();
        assert!(error.message.contains(&format!("m{} -> m{} -> m{}", MODULES - 2, MODULES - 1, MODULES - 2)));
    }
}
