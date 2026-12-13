use crate::pipeline::{CompileOptions, compile_source};
use flisp_codegen::emit_llvm_ir;
use flisp_common::{DiagnosticBag, OriginTable, SourceMap, SymbolInterner, TargetTriple};
use flisp_expand::{ExpandConfig, load_and_expand_graph};
use flisp_gc::HeapConfig;
use flisp_ir::Type;
use flisp_opt::Optimization;
use flisp_runtime::{NativeRuntime, RuntimeConfig};
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;

pub struct ReplOptions {
    pub search_paths: Vec<PathBuf>,
    pub optimization: Optimization,
}

impl Default for ReplOptions {
    fn default() -> Self {
        Self {
            search_paths: Vec::new(),
            optimization: Optimization::Full,
        }
    }
}

/// Check whether `src` has balanced parentheses and closed string literals
/// (ignoring `;` comments and `#\` character literals).
pub fn is_balanced_input(src: &str) -> bool {
    let bytes = src.as_bytes();
    let mut i = 0usize;
    let mut depth = 0i32;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b';' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'#' && i + 1 < bytes.len() && bytes[i + 1] == b'\\' {
            // Skip `#\x` character literal (including `#\(` or `#\"`).
            i += 2;
            if i < bytes.len() {
                let rest = &src[i..];
                if let Some(ch) = rest.chars().next() {
                    i += ch.len_utf8();
                }
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            _ => {}
        }
        i += 1;
    }
    !in_str && depth <= 0
}

fn is_top_level_decl(trimmed: &str) -> bool {
    const HEADS: &[&str] = &[
        "def",
        "defn",
        "defmacro",
        "deftype",
        "record",
        "data",
        "opaque",
        "defprotocol",
        "defimpl",
        "import",
        "import-syntax",
    ];
    let trimmed = skip_leading_ws_and_comments(trimmed);
    let Some(rest) = trimmed.strip_prefix('(') else {
        return false;
    };
    let rest = rest.trim_start();
    let end = rest
        .find(|c: char| c.is_whitespace() || c == '(' || c == ')')
        .unwrap_or(rest.len());
    let head = &rest[..end];
    HEADS.contains(&head) && rest[end..].starts_with(|c: char| c.is_whitespace() || c == '(')
}

#[derive(Clone, PartialEq, Eq)]
enum DeclKey<'a> {
    Value(&'a str),
    Macro(&'a str),
    Type(&'a str),
    Protocol(&'a str),
    Impl(String, String),
}

fn scan_sexpr_slice(s: &str) -> Option<(&str, &str)> {
    let s = skip_leading_ws_and_comments(s);
    let end = scan_sexpr_end(s);
    (end > 0).then_some((&s[..end], &s[end..]))
}

fn normalize_sexpr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut pending_space = false;
    let mut in_str = false;
    let mut in_comment = false;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_comment {
            if ch == '\n' {
                in_comment = false;
                pending_space = !out.is_empty();
            }
            continue;
        }
        if in_str {
            out.push(ch);
            if ch == '\\' {
                if let Some(esc) = chars.next() {
                    out.push(esc);
                }
            } else if ch == '"' {
                in_str = false;
            }
            continue;
        }
        if ch == ';' {
            in_comment = true;
            continue;
        }
        if ch.is_whitespace() {
            pending_space = !out.is_empty();
            continue;
        }
        if ch == '"' {
            if pending_space && !out.ends_with('(') {
                out.push(' ');
            }
            pending_space = false;
            in_str = true;
            out.push(ch);
            continue;
        }
        if ch == ')' {
            pending_space = false;
            out.push(ch);
            continue;
        }
        if pending_space && !out.ends_with('(') {
            out.push(' ');
        }
        pending_space = false;
        out.push(ch);
    }
    out
}

fn scan_ident_or_head(s: &str) -> Option<(&str, &str)> {
    let s = skip_leading_ws_and_comments(s);
    if let Some(inner) = s.strip_prefix('(') {
        let end = scan_sexpr_end(s);
        let name_str = skip_leading_ws_and_comments(inner);
        let n_end = name_str
            .find(|c: char| c.is_whitespace() || c == ')' || c == '(')
            .unwrap_or(name_str.len());
        (n_end > 0).then_some((&name_str[..n_end], &s[end..]))
    } else {
        let end = s
            .find(|c: char| c.is_whitespace() || c == ')' || c == '(')
            .unwrap_or(s.len());
        (end > 0).then_some((&s[..end], &s[end..]))
    }
}

fn extract_decl_key(trimmed: &str) -> Option<DeclKey<'_>> {
    let trimmed = skip_leading_ws_and_comments(trimmed);
    let inner = trimmed.strip_prefix('(')?.trim_start();
    let end = inner
        .find(|c: char| c.is_whitespace() || c == '(' || c == ')')
        .unwrap_or(inner.len());
    let head = &inner[..end];
    let after = &inner[end..];
    if !after.starts_with(|c: char| c.is_whitespace() || c == '(') {
        return None;
    }
    match head {
        "def" | "defn" => {
            let (name, _) = scan_ident_or_head(after)?;
            Some(DeclKey::Value(name))
        }
        "defmacro" => {
            let (name, _) = scan_ident_or_head(after)?;
            Some(DeclKey::Macro(name))
        }
        "record" | "data" | "deftype" | "opaque" => {
            let (name, _) = scan_ident_or_head(after)?;
            Some(DeclKey::Type(name))
        }
        "defprotocol" => {
            let (name, _) = scan_ident_or_head(after)?;
            Some(DeclKey::Protocol(name))
        }
        "defimpl" => {
            // Supports both `(defimpl (Proto TargetType) (defn ...) ...)`
            // and generic `(defimpl ((T Bound) ...) (Proto TargetType) (defn ...) ...)`.
            let (first, rest1) = scan_sexpr_slice(after)?;
            let header = if let Some((second, _)) = scan_sexpr_slice(rest1) {
                let second_head = second
                    .strip_prefix('(')
                    .and_then(|inn| scan_ident_or_head(inn).map(|(h, _)| h));
                if second.starts_with('(') && !matches!(second_head, Some("defn" | "def")) {
                    second
                } else {
                    first
                }
            } else {
                first
            };
            let inner = header.strip_prefix('(')?.strip_suffix(')')?;
            let (proto, hrest) = scan_sexpr_slice(inner)?;
            let (target, _) = scan_sexpr_slice(hrest)?;
            Some(DeclKey::Impl(normalize_sexpr(proto), normalize_sexpr(target)))
        }
        _ => None,
    }
}

fn split_top_level_forms(src: &str) -> Vec<String> {
    let mut forms = Vec::new();
    let mut rest = skip_leading_ws_and_comments(src);
    while !rest.is_empty() {
        let end = scan_sexpr_end(rest);
        if end == 0 {
            break;
        }
        forms.push(rest[..end].trim().to_owned());
        rest = skip_leading_ws_and_comments(&rest[end..]);
    }
    forms
}

/// Skip leading whitespace and `; ...` line comments.
fn skip_leading_ws_and_comments(mut s: &str) -> &str {
    loop {
        s = s.trim_start();
        if let Some(rest) = s.strip_prefix(';') {
            if let Some(nl) = rest.find('\n') {
                s = &rest[nl + 1..];
            } else {
                return "";
            }
        } else {
            return s;
        }
    }
}

/// Scan one complete S-expression (prefixed form, list, string, char literal, or atom) starting at `s[0]`,
/// returning the byte index immediately after it.
fn scan_sexpr_end(s: &str) -> usize {
    // Attach reader prefix abbreviations (' ` , ,@ #' #` #, #,@) to their target datum.
    let prefix_len = if s.starts_with("#,@") {
        3
    } else if s.starts_with("#'") || s.starts_with("#`") || s.starts_with("#,") || s.starts_with(",@") {
        2
    } else if s.starts_with('\'') || s.starts_with('`') || s.starts_with(',') {
        1
    } else {
        0
    };
    if prefix_len > 0 {
        let rest = &s[prefix_len..];
        let trimmed = skip_leading_ws_and_comments(rest);
        let ws = rest.len() - trimmed.len();
        let inner = scan_sexpr_end(trimmed);
        return prefix_len + ws + inner;
    }

    let mut i = 0usize;
    let first = match s.chars().next() {
        Some(c) => c,
        None => return 0,
    };
    if first == '#' && s[1..].starts_with('\\') {
        i = 2;
        if let Some(lit) = s[i..].chars().next() {
            i += lit.len_utf8();
            if lit.is_ascii_alphabetic() {
                while i < s.len() {
                    let ch = s[i..].chars().next().unwrap();
                    if ch.is_whitespace() || matches!(ch, '(' | ')' | '[' | ']' | ';') {
                        break;
                    }
                    i += ch.len_utf8();
                }
            }
        }
        return i;
    }
    if first == '(' || first == '[' {
        let mut depth = 0i32;
        let mut in_str = false;
        let mut in_comment = false;
        while i < s.len() {
            let ch = s[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if in_comment {
                if ch == '\n' {
                    in_comment = false;
                }
                i += clen;
                continue;
            }
            if in_str {
                if ch == '\\' {
                    i += clen;
                    if let Some(esc) = s[i..].chars().next() {
                        i += esc.len_utf8();
                    }
                    continue;
                }
                if ch == '"' {
                    in_str = false;
                }
                i += clen;
                continue;
            }
            if ch == ';' {
                in_comment = true;
                i += clen;
                continue;
            }
            if ch == '#' && s[i + clen..].starts_with('\\') {
                i += clen + 1;
                if let Some(lit) = s[i..].chars().next() {
                    i += lit.len_utf8();
                }
                continue;
            }
            if ch == '"' {
                in_str = true;
            } else if ch == '(' || ch == '[' {
                depth += 1;
            } else if ch == ')' || ch == ']' {
                depth -= 1;
                if depth == 0 {
                    return i + clen;
                }
            }
            i += clen;
        }
        return s.len();
    }
    if first == '"' {
        i += 1;
        while i < s.len() {
            let ch = s[i..].chars().next().unwrap();
            let clen = ch.len_utf8();
            if ch == '\\' {
                i += clen;
                if let Some(esc) = s[i..].chars().next() {
                    i += esc.len_utf8();
                }
                continue;
            }
            i += clen;
            if ch == '"' {
                break;
            }
        }
        return i;
    }
    while i < s.len() {
        let ch = s[i..].chars().next().unwrap();
        if ch.is_whitespace() || matches!(ch, '(' | ')' | '[' | ']' | ';') {
            break;
        }
        i += ch.len_utf8();
    }
    i.max(first.len_utf8())
}

/// If a `.fl` file contains a top-level `(module <name> ... (export ...) body...)`,
/// unwrap the outer `(module ...)` and strip ALL top-level `(export ...)` forms
/// (regardless of whether `(import ...)` appears before them, and ignoring trailing comments)
/// so `:load` works cleanly on every stdlib and user module.
fn unwrap_module_for_repl(src: &str) -> String {
    let trimmed = skip_leading_ws_and_comments(src);
    if !trimmed.starts_with("(module")
        || !trimmed["(module".len()..].starts_with(|c: char| c.is_whitespace())
    {
        return src.to_owned();
    }
    let mod_end = scan_sexpr_end(trimmed);
    if mod_end == 0 || !trimmed[..mod_end].ends_with(')') {
        return src.to_owned();
    }
    // Only unwrap when the file is a single top-level `(module ...)` form (followed by comments/ws).
    if !skip_leading_ws_and_comments(&trimmed[mod_end..]).is_empty() {
        return src.to_owned();
    }
    let inner = skip_leading_ws_and_comments(&trimmed["(module".len()..mod_end - 1]);
    // Skip module name token
    let name_end = scan_sexpr_end(inner);
    let mut rest = &inner[name_end..];
    let mut out = String::new();
    while !rest.is_empty() {
        rest = skip_leading_ws_and_comments(rest);
        if rest.is_empty() {
            break;
        }
        let form_end = scan_sexpr_end(rest);
        let form = &rest[..form_end];
        let is_export = form.starts_with("(export")
            && form["(export".len()..].starts_with(|c: char| c.is_whitespace() || c == ')');
        if !is_export {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(form);
        }
        rest = &rest[form_end..];
    }
    out
}

/// 100%-Native stateful interactive REPL:
/// - Preserves live runtime bindings (including mutated `Cell`s & `Buffer`s) without re-running prior side effects
/// - Multi-line balanced S-expression input
/// - Full support for `def`, `defn`, `defmacro`, `deftype`, `record`, `data`, `opaque`, `defprotocol`, `defimpl`, `import`
/// - History-aware `:type`, `:expand`, `:ir`, `:import`, `:load`, `:gc`, `:reset`
pub fn run_repl(opts: ReplOptions) {
    println!("flisp 0.1.0 100%-native stateful REPL (type :help for commands, :quit to exit)");
    let mut history_defs: Vec<String> = Vec::new();
    let mut live_globals: HashMap<(String, String), (u64, bool)> = HashMap::new();
    let mut rt = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig::default(),
        task_id: 1,
        stream_stdout: true,
        argv: Vec::new(),
    });
    rt.module_search_paths = opts.search_paths.clone();
    rt.set_optimization(opts.optimization);

    let stdin = io::stdin();
    let mut stdout = io::stdout();

    loop {
        print!("flisp> ");
        let _ = stdout.flush();
        let mut input = String::new();
        loop {
            let mut line = String::new();
            match stdin.lock().read_line(&mut line) {
                Ok(0) => {
                    if input.trim().is_empty() {
                        return;
                    }
                    break;
                }
                Ok(_) => {
                    input.push_str(&line);
                    let trimmed = input.trim();
                    let command_balanced = if let Some(expr) = trimmed
                        .strip_prefix(":type ")
                        .or_else(|| trimmed.strip_prefix(":expand "))
                        .or_else(|| trimmed.strip_prefix(":ir "))
                    {
                        is_balanced_input(expr)
                    } else {
                        trimmed.starts_with(':')
                    };
                    if trimmed.is_empty() || command_balanced || is_balanced_input(&input) {
                        break;
                    }
                    print!("...    ");
                    let _ = stdout.flush();
                }
                Err(e) => {
                    eprintln!("read error: {e}");
                    return;
                }
            }
        }
        let trimmed = input.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == ":quit" || trimmed == ":q" {
            break;
        }
        if trimmed == ":help" {
            println!("Commands:");
            println!("  :type <expr>    Show inferred type and effect summary");
            println!("  :expand <expr>  Show expanded Core AST (with session macros)");
            println!("  :ir <expr>      Show optimized LLVM IR");
            println!("  :import <mod>   Import a Flisp module into REPL scope");
            println!("  :load <file>    Load and evaluate a .fl file into REPL scope");
            println!("  :gc             Show GC telemetry and allocation stats");
            println!("  :reset          Clear REPL definitions and live state");
            println!("  :quit           Exit REPL");
            continue;
        }
        if trimmed == ":reset" {
            history_defs.clear();
            live_globals.clear();
            rt.reset_session();
            println!("session reset");
            continue;
        }
        if let Some(mod_name) = trimmed.strip_prefix(":import ") {
            let imp = format!("(import {})", mod_name.trim());
            let candidate = format!("{}\n{imp}", history_defs.join("\n"));
            match rt.compile_and_run_repl_step(&candidate, &mut live_globals, &[], false) {
                Ok(_) => {
                    history_defs.push(imp);
                    println!("imported {}", mod_name.trim());
                }
                Err(e) => eprintln!("{e}"),
            }
            continue;
        }
        if let Some(file_path) = trimmed.strip_prefix(":load ") {
            match std::fs::read_to_string(file_path.trim()) {
                Ok(raw_src) => {
                    let src = unwrap_module_for_repl(&raw_src);
                    let forms = split_top_level_forms(&src);
                    let mut next_history = history_defs.clone();
                    let mut run_forms = history_defs.clone();
                    let mut redefined_names: Vec<String> = Vec::new();
                    let mut type_redefined = false;
                    for form in &forms {
                        if let Some(key) = extract_decl_key(form) {
                            let had_prior = next_history.iter().any(|h| extract_decl_key(h).as_ref() == Some(&key));
                            next_history.retain(|h| extract_decl_key(h).as_ref() != Some(&key));
                            run_forms.retain(|h| extract_decl_key(h).as_ref() != Some(&key));
                            match &key {
                                DeclKey::Value(name) => {
                                    redefined_names.push((*name).to_owned());
                                }
                                DeclKey::Type(_) if had_prior => {
                                    type_redefined = true;
                                }
                                _ => {}
                            }
                        }
                        run_forms.push(form.clone());
                        if is_top_level_decl(form) {
                            next_history.push(form.clone());
                        }
                    }
                    let redefined_refs: Vec<&str> = redefined_names.iter().map(String::as_str).collect();
                    let candidate = run_forms.join("\n");
                    match rt.compile_and_run_repl_step(
                        &candidate,
                        &mut live_globals,
                        &redefined_refs,
                        type_redefined,
                    ) {
                        Ok(_) => {
                            history_defs = next_history;
                            println!("loaded {}", file_path.trim());
                        }
                        Err(e) => eprintln!("{e}"),
                    }
                }
                Err(e) => eprintln!("load error: {e}"),
            }
            continue;
        }
        if trimmed == ":gc" {
            let s = &rt.heap.stats;
            println!(
                "GC Stats: allocs={} bytes={} minor={} major={} live={} peak={} immix_frag={:.1}%",
                s.total_allocs,
                s.total_alloc_bytes,
                s.minor_collections,
                s.major_collections,
                s.current_live_bytes,
                s.peak_live_bytes,
                rt.heap.immix_fragmentation() * 100.0
            );
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(":type ") {
            let full = format!("{}\n(defn __repl_probe () {rest})", history_defs.join("\n"));
            let c_opts = CompileOptions {
                target: TargetTriple::host(),
                search_paths: &opts.search_paths,
                optimization: opts.optimization,
            };
            match compile_source("repl", "<repl>", &full, c_opts) {
                Ok(art) => {
                    if let Some(d) = art.typed.defs.iter().find(|d| art.syms.resolve(d.name) == "__repl_probe") {
                        match &d.ty {
                            Type::Fn { ret, effects, .. } => {
                                println!(
                                    "{} ! {}",
                                    ret.format(&art.syms, &art.typed.type_defs),
                                    effects.upper_bound()
                                );
                            }
                            other => {
                                println!(
                                    "{} ! {}",
                                    other.format(&art.syms, &art.typed.type_defs),
                                    d.effects
                                );
                            }
                        }
                    }
                }
                Err(e) => eprintln!("{e}"),
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(":expand ") {
            let full = format!("{}\n(def __repl_expand {rest})", history_defs.join("\n"));
            let mut sm = SourceMap::new();
            let mut syms = SymbolInterner::new();
            let mut origins = OriginTable::new();
            let mut diags = DiagnosticBag::new();
            let out = load_and_expand_graph(
                "repl",
                None,
                &full,
                &opts.search_paths,
                ExpandConfig { target: TargetTriple::host(), ..ExpandConfig::default() },
                &mut sm,
                &mut syms,
                &mut origins,
                &mut diags,
            );
            if diags.has_errors() {
                eprintln!("{}", diags.render_all(&sm, Some(&origins), Some(&syms)));
            } else if let Some(last) = out.module.defs.last() {
                println!("{:#?}", last.init);
            }
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix(":ir ") {
            let full = format!("{}\n{rest}", history_defs.join("\n"));
            let c_opts = CompileOptions {
                target: TargetTriple::host(),
                search_paths: &opts.search_paths,
                optimization: opts.optimization,
            };
            match compile_source("repl", "<repl>", &full, c_opts) {
                Ok(art) => {
                    println!("{}", emit_llvm_ir(&art.ssa, TargetTriple::host()));
                }
                Err(e) => eprintln!("{e}"),
            }
            continue;
        }

        let forms = split_top_level_forms(trimmed);
        for form in forms {
            let is_decl = is_top_level_decl(&form);
            let decl_key = extract_decl_key(&form);
            let redefined = match &decl_key {
                Some(DeclKey::Value(name)) => Some(*name),
                _ => None,
            };
            let type_replaced = matches!(decl_key, Some(DeclKey::Type(_)))
                && history_defs.iter().any(|h| extract_decl_key(h) == decl_key);
            let candidate = if is_decl {
                if let Some(ref key) = decl_key {
                    // Remove any prior declaration with the same key so the new one cleanly shadows it.
                    let filtered: Vec<&str> = history_defs
                        .iter()
                        .map(String::as_str)
                        .filter(|h| extract_decl_key(h).as_ref() != Some(key))
                        .collect();
                    format!("{}\n{form}", filtered.join("\n"))
                } else {
                    format!("{}\n{form}", history_defs.join("\n"))
                }
            } else {
                format!("{}\n(def __repl_res {form})", history_defs.join("\n"))
            };

            let redefined_slice: &[&str] = match redefined {
                Some(r) => &[r],
                None => &[],
            };
            match rt.compile_and_run_repl_step(
                &candidate,
                &mut live_globals,
                redefined_slice,
                type_replaced,
            ) {
                Ok(val) => {
                    if is_decl {
                        if let Some(ref key) = decl_key {
                            history_defs.retain(|h| extract_decl_key(h).as_ref() != Some(key));
                        }
                        history_defs.push(form);
                        println!("ok");
                    } else {
                        println!("{}", val.display(&rt.heap, &rt.syms));
                    }
                    for s in rt.stdout.drain(..) {
                        print!("{s}");
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    break;
                }
            }
        }
    }
}
