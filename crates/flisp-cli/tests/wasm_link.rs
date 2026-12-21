use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("flisp-wasm-link-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create {}: {err}", path.display()),
            }
        }
    }

    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_flisp"))
            .current_dir(&self.0)
            .args(args)
            .output().unwrap()
    }

    fn compile(&self, source: &str) {
        success(self.cli(&["compile", source, "--target", "wasm32", "-O0"]));
    }

    fn link(&self) -> Output {
        self.cli(&["link", "app.flpkg", "lib.flpkg"])
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn success(output: Output) {
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
}

fn execute_module(tmp: &TempDir, assertions: &str) {
    let bytes = fs::read(tmp.0.join("a.wasm")).unwrap();
    assert!(bytes.starts_with(b"\0asm\x01\0\0\0"));
    let js = format!(r#"
        const assert = require('node:assert/strict');
        const module = new WebAssembly.Module(require('node:fs').readFileSync('a.wasm'));
        assert.deepEqual(WebAssembly.Module.imports(module), []);
        const {{ main }} = new WebAssembly.Instance(module).exports;
        {assertions}
    "#);
    match Command::new("node").current_dir(&tmp.0).args(["-e", &js]).output() {
        Err(err) if err.kind() == ErrorKind::NotFound => {
            eprintln!("Skipping WebAssembly execution: Node.js is not installed");
        }
        result => success(result.unwrap()),
    }
}

fn check_module(tmp: &TempDir, expected: [i64; 2]) {
    execute_module(tmp, &format!("assert.equal(main(), {}n); assert.equal(main(), {}n);", expected[0], expected[1]));
}

#[test]
fn wasm_consumes_checked_function_and_global_interfaces_without_sources_or_object_code() {
    let tmp = TempDir::new();
    let pkg = tmp.0.join("lib.flpkg");
    let saved = tmp.0.join("native.wasm-object");
    fs::write(tmp.0.join("lib.fl"), r#"
        (module lib (export Packet seed combine)
          (record (Packet T) (payload T))
          (def seed String "β")
          (defn combine ((packet (Packet String))) String
            (string-concat (Packet-payload packet) seed)))
    "#).unwrap();
    tmp.compile("lib.fl");
    fs::rename(&pkg, &saved).unwrap();
    fs::remove_file(tmp.0.join("lib.fl")).unwrap();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app (import lib (Packet seed combine))
          (defn main () I64
            (if (and (string=? (combine (make-Packet seed)) "ββ")
                     (string=? (combine (make-Packet "α")) "αβ"))
                42 0)))
    "#).unwrap();
    tmp.compile("app.fl");
    fs::rename(saved, pkg).unwrap();
    success(tmp.link());
    check_module(&tmp, [42, 42]);
}

#[test]
fn wasm_strings_use_utf8_and_start_before_source_initializers() {
    let tmp = TempDir::new();
    let app = tmp.0.join("app.fl");
    let lib = tmp.0.join("lib.fl");
    fs::write(&lib, r#"
        (module lib (export tail join unused)
          (def tail String "\0🦀")
          (defn join ((a String) (b String)) String (string-concat a b))
          (defn unused () String "unreachable literal: no final image storage"))
    "#).unwrap();
    fs::write(&app, r#"
        (module app (import lib (tail join)) (export main index window-count byte-copy)
          (def head String "λ")
          (def text String (join head tail))
          (defn index ((at USize)) U8 (string-byte-at text at))
          (defn byte-copy ((at USize)) U8 (buffer-ref (string->bytes text) at))
          (defn sum ((s String)) USize
            (loop ((i 0usize) (total 0usize))
              (if (= i (string-byte-len s)) total
                  (recur (+ i 1usize) (+ total (as-usize (string-byte-at s i)))))))
          (defn window-count ((start USize) (end USize)) USize
            (string-char-count (string-slice text start end)))
          (defn main () I64
            (let ((bytes (string->bytes text)))
              (buffer-set! bytes 2 64u8)
              (if (and (string=? text "λ\0🦀")
                       (string=? (string-slice text 3 7) "🦀")
                       (string=? (join "" "") "")
                       (not (string=? text "λ\0🦞"))
                       (not (string=? text "λ"))
                       (= (string-byte-len text) 7)
                       (= (sum head) 393usize) (= (sum "") 0usize)
                       (= (string-char-count text) 3)
                       (= (window-count 7 7) 0)
                       (= (ref bytes 2) 64u8)
                       (= (index 0) 206) (= (index 2) 0) (= (index 3) 240))
                  42 0))))
    "#).unwrap();
    for mode in [&[][..], &["-O0"][..]] {
        let mut args = vec!["build", "app.fl", "--target", "wasm32", "-o", "a.wasm"];
        args.extend(mode);
        success(tmp.cli(&args));
        execute_module(&tmp, r#"
            assert.equal(main(), 42n);
            const { index, 'window-count': count, 'byte-copy': copy } = new WebAssembly.Instance(module).exports;
            for (const at of [index, copy]) {
                assert.equal(at(1n), 187);
                for (const i of [7n, 0x100000000n, -1n]) assert.throws(() => at(i), WebAssembly.Exception);
            }
            assert.equal(count(2n, 7n), 2n);
            for (const [start, end] of [[1n, 3n], [0n, 4n], [5n, 4n], [0n, 8n], [0n, 0x100000000n]]) {
                assert.throws(() => count(start, end), WebAssembly.Exception);
            }
        "#);
    }
    tmp.compile("app.fl");
    tmp.compile("lib.fl");
    fs::remove_file(&app).unwrap();
    fs::remove_file(&lib).unwrap();
    success(tmp.link());
    check_module(&tmp, [42, 42]);
    let image = fs::read(tmp.0.join("a.wasm")).unwrap();
    let dead = b"unreachable literal: no final image storage";
    assert!(!image.windows(dead.len()).any(|window| window == dead));
}

#[test]
fn wasm_explicit_raises_preserve_typed_payloads_across_native_packages() {
    let tmp = TempDir::new();
    let app = tmp.0.join("app.fl");
    let lib = tmp.0.join("lib.fl");
    let stdlib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    let stdlib = stdlib.to_str().unwrap();
    fs::write(&lib, r#"
        (module lib
          (record Packet (message String))
          (export Packet Packet-message send)
          (defn send ((input String)) Never (raise (make-Packet input))))
    "#).unwrap();
    fs::write(&app, r#"
        (module app
          (import lib)
          (import std::core (Option Some None))
          (record Lookalike (message String))
          (defn observe ((value Any)) I64
            (try (expect I64 value) (catch (message String) (if (> (string-byte-len message) 0) 2 -100))))
          (defn checked-cast ((read (Fn () I64 ! Read))) Bool
            (let ((dynamic (box read)))
              (and (match (try-cast (Fn () I64 ! Pure) dynamic)
                     (None #t) ((Some _) #f))
                   (match (try-cast (Fn () I64 ! (Read Write)) dynamic)
                     (None #f) ((Some value) (= (value) 1)))
                   (match (try-cast Unit (box ()))
                     (None #f) ((Some _) #t)))))
          (defn main () I64
            (let ((state (cell 0i64)))
              (let ((n (try
                         (try (begin (cell-set! state 1) (send (string-concat "λ" "🦀")))
                              (catch (wrong Lookalike) -100))
                         (catch (packet Packet)
                           (if (and (= (cell-get state) 1) (string=? (Packet-message packet) "λ🦀")) 27 -100)))))
                (if (checked-cast (fn () I64 (cell-get state)))
                    (+ (+ n (observe (box 11i64)))
                       (+ (observe (box 11u64))
                          (try (raise 2i64) (catch error (expect I64 error)))))
                    -100)))))
    "#).unwrap();
    for mode in [&[][..], &["-O0"][..]] {
        let mut args = vec!["build", "app.fl", "--target", "wasm32", "-I", stdlib, "-o", "a.wasm"];
        args.extend(mode);
        success(tmp.cli(&args));
        check_module(&tmp, [42, 42]);
    }
    success(tmp.cli(&["compile", "app.fl", "--target", "wasm32", "-O0", "-I", stdlib]));
    tmp.compile("lib.fl");
    fs::remove_file(&app).unwrap();
    fs::remove_file(&lib).unwrap();
    success(tmp.link());
    check_module(&tmp, [42, 42]);
}

#[test]
fn wasm_packages_link_after_source_deletion_and_library_replacement() {
    let tmp = TempDir::new();
    let app = tmp.0.join("app.fl");
    let lib = tmp.0.join("lib.fl");
    fs::write(&app, r#"
        (module app (import lib)
          (def snapshot I64 (+ amount 5))
          (defn main () I64 (update (cell-get shared) 50000 snapshot)))
    "#).unwrap();
    let library = |amount, value, amount_type: &str, counter_type: &str| format!(r#"
        (module state::lib (export amount shared update)
          (def amount {amount_type} {amount})
          (def shared (cell (make-array (Array I16 2) {value})))
          (defn narrow ((items (Array I16 2)) (n {counter_type}) (base I64)) I64
            (update items n base))
          (defn update ((items (Array I16 2)) (n {counter_type}) (base I64)) I64
            (if (= n 0)
                (begin
                  (array-set! items 1 (+ (array-ref items 1) 1i16))
                  (+ base (as-i64 (array-ref (cell-get shared) 1))))
                (narrow items (- n 1) base))))
    "#);
    fs::write(&lib, library(20, -10, "I64", "I64")).unwrap();
    tmp.compile("app.fl");
    tmp.compile("lib.fl");
    fs::remove_file(&app).unwrap();
    fs::remove_file(&lib).unwrap();
    let report = tmp.cli(&["inspect", "app.flpkg"]);
    assert!(report.status.success(), "{report:?}");
    let report = String::from_utf8(report.stdout).unwrap();
    assert!(report.contains("index relocations") && report.contains("Initializer: function #"), "{report}");
    success(tmp.link());
    check_module(&tmp, [16, 17]);

    fs::write(&lib, library(30, 6, "I64", "I64")).unwrap();
    tmp.compile("lib.fl");
    fs::remove_file(&lib).unwrap();
    success(tmp.link());
    check_module(&tmp, [42, 43]);

    // I64 and U64 use the same Wasm value type, but are different linkage contracts.
    fs::remove_file(tmp.0.join("a.wasm")).unwrap();
    for (amount_type, counter_type, symbol) in [
        ("I64", "U64", "state::lib::update"),
        ("U64", "I64", "state::lib::amount"),
    ] {
        fs::write(&lib, library(30, 6, amount_type, counter_type)).unwrap();
        tmp.compile("lib.fl");
        fs::remove_file(&lib).unwrap();
        let incompatible = tmp.link();
        let err = String::from_utf8_lossy(&incompatible.stderr);
        assert!(!incompatible.status.success() && err.contains("incompatible signature")
            && err.contains(symbol), "{err}");
        assert!(!tmp.0.join("a.wasm").exists());
    }
}

#[test]
fn wasm_packages_share_packed_buffers_and_return_independent_frozen_snapshots() {
    let tmp = TempDir::new();
    let lib = tmp.0.join("lib.fl");
    let lib_source = r#"
        (module storage::lib (export shared snapshot! tail-view)
          (def shared (make-buffer 3 -7i16))
          (defn tail-view ((b (Buffer I16))) (ReadSlice I16)
            (subslice (buffer->read-slice b) 1 3))
          (defn snapshot! ((b (Buffer I16))) (FrozenBuffer I16)
            (let ((copy (freeze-buffer b)))
              (buffer-set! b 1 (+ (buffer-ref b 1) 1i16))
              copy)))
    "#;
    let app = tmp.0.join("app.fl");
    let app_source = r#"
        (module app (import lib)
          (defn main () I64
            (let* ((live (tail-view shared))
                   (before (frozen->read-slice (snapshot! shared))))
              (if (and (= (length before) 3) (= (length live) 2)
                       (= (+ (ref before 1) 1i16) (ref live 0)))
                  (as-i64 (ref before 1)) 0))))
    "#;
    for optimization in [None, Some("-O0")] {
        fs::write(&app, app_source).unwrap();
        fs::write(&lib, lib_source).unwrap();
        for name in ["app.fl", "lib.fl"] {
            success(tmp.cli(&["compile", name, "--target", "wasm32"]
                .into_iter().chain(optimization).collect::<Vec<_>>()));
        }
        fs::remove_file(&app).unwrap();
        fs::remove_file(&lib).unwrap();
        success(tmp.link());
        check_module(&tmp, [-7, -6]);
    }
}

#[test]
fn wasm_links_recursive_records_and_sums_with_no_source_or_layout_memory() {
    let tmp = TempDir::new();
    let lib = tmp.0.join("lib.fl");
    let app = tmp.0.join("app.fl");
    let library = r#"
        (module storage::lib (export Tree Node shared wrap first)
          (record Node (mut next Tree) (items (Buffer Tree)))
          (data Tree Leaf (Branch Node) (Value I8))
          (def shared (make-Node (Value -7i8) (make-buffer 1 Leaf)))
          (defn wrap ((node Node)) Tree (Branch node))
          (defn first ((node Node)) Tree (buffer-ref (Node-items node) 0)))
    "#;
    let application = r#"
        (module app (import lib) (export produce main)
          (defn produce ((tree Tree) (node Node)) Tree
            (match tree (Leaf (wrap node)) (_ tree)))
          (defn read ((tree Tree)) I64
            (match tree
              ((Value n) (as-i64 n))
              ((Branch (Node (next (Value n)))) (as-i64 n))
              (_ 0)))
          (defn main () I64
            (let ((before (read (produce Leaf shared))))
              (set-Node-next! shared (Value (+ (as-i8 before) 1i8)))
              (buffer-set! (Node-items shared) 0 (produce Leaf shared))
              (read (first shared)))))
    "#;
    for optimization in [None, Some("-O0")] {
        fs::write(&app, application).unwrap();
        fs::write(&lib, library).unwrap();
        for name in ["app.fl", "lib.fl"] {
            success(tmp.cli(&["compile", name, "--target", "wasm32"]
                .into_iter().chain(optimization).collect::<Vec<_>>()));
        }
        fs::remove_file(&app).unwrap();
        fs::remove_file(&lib).unwrap();
        success(tmp.link());
        execute_module(&tmp, r#"
            assert.deepEqual(WebAssembly.Module.exports(module), [{name: 'main', kind: 'function'}]);
            assert.equal(main(), -6n);
            assert.equal(main(), -5n);
        "#);
    }

    // The same nominal identities and physical i8 storage do not make a
    // replacement library's different typed variant payload compatible.
    fs::write(&lib, library.replace("Value I8", "Value U8").replace("-7i8", "249u8")).unwrap();
    tmp.compile("lib.fl");
    fs::remove_file(lib).unwrap();
    let result = tmp.link();
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success() && error.contains("incompatible signature"), "{error}");
}

#[test]
fn wasm_links_typed_closures_and_function_values_after_deleting_source() {
    let tmp = TempDir::new();
    let lib = tmp.0.join("lib.fl");
    let app = tmp.0.join("app.fl");
    let library = r#"
        (module closures::lib (export Worker get-worker apply-worker maker hop direct)
          (record Worker (dispatch (Fn (Worker I64) I64)) (base I64))
          (defn plus ((worker Worker) (n I64)) I64 (+ (Worker-base worker) n))
          (defn get-worker ((base I64)) Worker (make-Worker plus base))
          (defn apply-worker ((w Worker) (n I64)) I64 ((Worker-dispatch w) w n))
          (defn direct ((x I64)) I64 (+ 2 x))
          (defn maker ((base I64)) (Fn (I64) I64)
            (let ((state (cell base)))
              (fn ((x I64)) I64
                (cell-set! state (+ (cell-get state) x))
                (cell-get state))))
          (defn hop ((cb (Fn (I64) I64)) (x I64)) I64 (cb x)))
    "#;
    let application = r#"
        (module app (import lib)
          (defn main () I64
            (let* ((worker (get-worker 19))
                   (generated (maker (apply-worker worker 4)))
                   (first (hop generated 3)))
              (hop (fn ((v I64)) I64 (+ first (+ v (hop direct 7)))) (generated 5)))))
    "#;
    for optimization in [None, Some("-O0")] {
        fs::write(&app, application).unwrap();
        fs::write(&lib, library).unwrap();
        for name in ["app.fl", "lib.fl"] {
            success(tmp.cli(&["compile", name, "--target", "wasm32"]
                .into_iter().chain(optimization).collect::<Vec<_>>()));
        }
        fs::remove_file(&app).unwrap();
        fs::remove_file(&lib).unwrap();
        success(tmp.link());
        check_module(&tmp, [66, 66]);
    }
}

#[test]
fn wasm_links_never_callable_tail_bridges_without_growing_the_stack() {
    let tmp = TempDir::new();
    let lib = tmp.0.join("lib.fl");
    let app = tmp.0.join("app.fl");
    let library = r#"
        (module closures::lib (export make-stop run)
          (defn make-stop () (Fn (I64) Never)
            (letrec ((one (fn ((k I64)) Never
                            (if (= k 0) (two (/ 1 k)) (two (- k 1)))))
                     (two (fn ((k I64)) Never (one k))))
              one))
          (defn run ((stop (Fn (I64) Never)) (n I64)) Never (stop n)))
    "#;
    let application = r#"
        (module app (import lib)
          (defn main () I64
            (try (try (run (make-stop) 100000) (catch (number I64) -1))
                 (catch (message String)
                   (if (string=? message "ArithmeticError: division by zero") 42 -2)))))
    "#;
    for optimization in [None, Some("-O0")] {
        fs::write(&app, application).unwrap();
        fs::write(&lib, library).unwrap();
        for name in ["app.fl", "lib.fl"] {
            success(tmp.cli(&["compile", name, "--target", "wasm32"]
                .into_iter().chain(optimization).collect::<Vec<_>>()));
        }
        fs::remove_file(&app).unwrap();
        fs::remove_file(&lib).unwrap();
        success(tmp.link());
        execute_module(&tmp, r#"
            assert.equal(main(), 42n);
        "#);
    }
}

#[test]
fn wasm_link_rejects_same_spelled_nominal_types_from_different_providers() {
    let tmp = TempDir::new();
    let app = tmp.0.join("app.fl");
    let lib = tmp.0.join("lib.fl");
    let other = tmp.0.join("other.fl");
    fs::write(&app, "(module app (import lib) (defn main () I64 (read (make-Item 42))))").unwrap();
    fs::write(&lib, r#"
        (module storage::lib (export Item read)
          (record Item (value I64))
          (defn read ((item Item)) I64 (Item-value item)))
    "#).unwrap();
    tmp.compile("app.fl");
    tmp.compile("lib.fl");
    success(tmp.link());
    check_module(&tmp, [42, 42]);

    fs::write(&other, "(module different::other (export Item) (record Item (value I64)))").unwrap();
    fs::write(&lib, r#"
        (module storage::lib (import other) (export read)
          (defn read ((item Item)) I64 (Item-value item)))
    "#).unwrap();
    tmp.compile("other.fl");
    tmp.compile("lib.fl");
    for source in [app, lib, other] { fs::remove_file(source).unwrap(); }
    let result = tmp.cli(&["link", "app.flpkg", "lib.flpkg", "other.flpkg"]);
    let error = String::from_utf8_lossy(&result.stderr);
    assert!(!result.status.success() && error.contains("incompatible signature"), "{error}");
}

#[test]
fn wasm_links_never_tail_calls_to_the_same_export_with_scalar_and_reference_results() {
    let tmp = TempDir::new();
    let app = tmp.0.join("app.fl");
    let lib = tmp.0.join("lib.fl");
    let lib_source = r#"
        (module control::lib (export stop)
          (defn dive ((remaining I64)) Never
            (if (= remaining 0) (dive (/ 1 remaining))
                (dive (- remaining 1))))
          (defn stop ((count I64)) Never (dive count)))
    "#;
    let app_source = r#"
        (module app (import lib)
          (def phase (cell 0))
          (defn scalar () I64 (stop 100000))
          (defn managed ((run Bool)) (Buffer I64)
            (if run (stop 100000) (make-buffer 1 42)))
          (defn main () I64
            (let ((before (cell-get phase)))
              (cell-set! phase (+ before 1))
              (if (= before 1) (scalar)
                  (buffer-ref (managed (= before 2)) 0)))))
    "#;
    for optimization in [None, Some("-O0")] {
        fs::write(&app, app_source).unwrap();
        fs::write(&lib, lib_source).unwrap();
        for name in ["app.fl", "lib.fl"] {
            success(tmp.cli(&["compile", name, "--target", "wasm32"]
                .into_iter().chain(optimization).collect::<Vec<_>>()));
        }
        fs::remove_file(&app).unwrap();
        fs::remove_file(&lib).unwrap();
        success(tmp.link());
        execute_module(&tmp, r#"
            assert.equal(main(), 42n);
            assert.throws(main, WebAssembly.Exception);
            assert.throws(main, WebAssembly.Exception);
            assert.equal(main(), 42n);
        "#);
    }
}

#[test]
fn wasm_link_discards_unused_exports_and_entire_unrelated_modules() {
    let tmp = TempDir::new();
    let library = r#"
      (def counter (cell 41))
      (defn update () I64
        (cell-set! counter (+ (cell-get counter) 1))
        (cell-get counter))
    "#;
    let lib = tmp.0.join("lib.fl");
    let app = tmp.0.join("app.fl");
    fs::write(&app, "(module app (import lib) (defn main () I64 (update)))").unwrap();
    fs::write(&lib, format!("(module storage::lib (export update) {library})")).unwrap();
    tmp.compile("app.fl");
    tmp.compile("lib.fl");
    fs::remove_file(app).unwrap();
    success(tmp.link());
    let expected = fs::read(tmp.0.join("a.wasm")).unwrap();

    fs::write(&lib, format!(r#"
        (module storage::lib (export update spare) {library}
          (data (Discarded T) DiscardedEnd (Both T (Buffer (Discarded T))))
          (defn spare ((unused (Cell (Discarded U8)))) (Fn () (Discarded U8))
            (fn () (Discarded U8) (cell-get unused))))
    "#)).unwrap();
    fs::write(tmp.0.join("prerequisite.fl"), r#"
        (module base::prerequisite (export read-base)
          (def ready I64 (+ 30 9))
          (defn read-base () I64 ready))
    "#).unwrap();
    let stray = tmp.0.join("stray.fl");
    fs::write(&stray, r#"
        (module a::unused (export unused abandoned)
          (import prerequisite)
          (def unused (cell (read-base)))
          (defn abandoned () I64 (cell-get unused)))
    "#).unwrap();
    tmp.compile("lib.fl");
    tmp.compile("stray.fl");
    fs::remove_file(lib).unwrap();
    fs::remove_file(stray).unwrap();
    success(tmp.cli(&["link", "stray.flpkg", "lib.flpkg", "app.flpkg"]));
    assert_eq!(fs::read(tmp.0.join("a.wasm")).unwrap(), expected);
    let selected = tmp.cli(&["link", "stray.flpkg", "--entry", "a::unused::abandoned", "-o", "stray.wasm"]);
    assert!(!selected.status.success());
    assert!(String::from_utf8_lossy(&selected.stderr).contains("missing initializer package `base::prerequisite`"));
    assert!(!tmp.0.join("stray.wasm").exists());
    check_module(&tmp, [42, 43]);
}

#[test]
fn wasm_only_resolves_syntax_generated_runtime_imports_from_live_exports() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("base.fl"), r#"
        (module base (export initial)
          (def initial I64 41))
    "#).unwrap();
    fs::write(tmp.0.join("lib.fl"), r#"
        (module lib (export saved step with-step with-saved)
          (import base)
          (def saved I64 (+ initial 1))
          (def counter (cell initial))
          (defn step () I64
            (cell-set! counter (+ (cell-get counter) 1))
            (cell-get counter))
          (defmacro with-step () (syntax (step)))
          (defmacro with-saved () (syntax saved)))
    "#).unwrap();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app (export by-call by-global)
          (import-syntax lib)
          (defn by-call () I64 (with-step))
          (defn by-global () I64 (with-saved))
          (defn main () I64 42))
    "#).unwrap();
    for module in ["app", "lib", "base"] {
        tmp.compile(&format!("{module}.fl"));
    }
    for module in ["app", "lib", "base"] {
        fs::remove_file(tmp.0.join(format!("{module}.fl"))).unwrap();
    }
    success(tmp.cli(&["link", "app.flpkg"]));
    let lean = fs::read(tmp.0.join("a.wasm")).unwrap();
    for packages in [
        &["link", "lib.flpkg", "app.flpkg"][..],
        &["link", "base.flpkg", "app.flpkg", "lib.flpkg"][..],
    ] {
        success(tmp.cli(packages));
        assert_eq!(fs::read(tmp.0.join("a.wasm")).unwrap(), lean);
    }
    check_module(&tmp, [42, 42]);

    for (entry, unresolved, expected) in [
        ("app::by-call", "lib::step", [42, 43]),
        ("app::by-global", "lib::saved", [42, 42]),
    ] {
        for (packages, diagnostic) in [
            (&["app.flpkg"][..], format!("unresolved symbol `{unresolved}`")),
            (&["app.flpkg", "lib.flpkg"][..], "missing initializer package `base`".to_owned()),
        ] {
            let mut args = vec!["link", "--entry", entry, "-o", "missing.wasm"];
            args.extend(packages);
            let failure = tmp.cli(&args);
            assert!(!failure.status.success());
            let stderr = String::from_utf8_lossy(&failure.stderr);
            assert!(stderr.contains(&diagnostic), "{stderr}");
            assert!(!tmp.0.join("missing.wasm").exists());
        }
        success(tmp.cli(&["link", "lib.flpkg", "base.flpkg", "app.flpkg", "--entry", entry]));
        check_module(&tmp, expected);
    }
}

#[test]
fn wasm_decimal_and_bounds_helpers_relocate_with_linked_string_results() {
    let tmp = TempDir::new();
    let app = tmp.0.join("app.fl");
    let lib = tmp.0.join("lib.fl");
    fs::write(&lib, r#"
        (module lib (export decimal last)
          (defn decimal ((value U64)) String (u64->string value))
          (defn last ((value String) (index USize)) U8 (string-byte-at value index)))
    "#).unwrap();
    fs::write(&app, r#"
        (module app (import lib)
          (def value (cell 18446744073709551615u64))
          (defn main () I64
            (let ((digits (decimal (cell-get value))))
              (try (as-i64 (last digits (as-usize (cell-get value))))
                   (catch (message String)
                     (if (and (string=? digits "18446744073709551615")
                              (string=? (i64->string (as-i64 (cell-get value))) "-1")
                              (string=? message "BoundsError: index 18446744073709551615 out of bounds for length 20"))
                         42 -1))))))
    "#).unwrap();
    tmp.compile("app.fl");
    tmp.compile("lib.fl");
    fs::remove_file(app).unwrap();
    fs::remove_file(lib).unwrap();
    success(tmp.link());
    execute_module(&tmp, "assert.equal(main(), 42n);");
}

#[test]
fn native_string_library_handles_nonoverlapping_utf8_splits_and_repetitions() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app
          (import std::string (string-repeat string-split string-replace string-pad-left string-pad-right))
          (import std::vec (Vec vec-len vec-get))
          (defn main () I64
            (let ((overlap (string-split "aaaaa" "aaa"))
                  (fallback (string-split "aaaaabaaabaaa" "aaab"))
                  (utf8 (string-split "λ🦀λ🦀lastλ🦀" "λ🦀"))
                  (empty (string-split "" ","))
                  (separator (string-split "xλ" ""))
                  (ascii (string-split "a,b,," ",")))
              (if (and (= (vec-len overlap) 2)
                       (string=? (vec-get overlap 0) "") (string=? (vec-get overlap 1) "aa")
                       (= (vec-len fallback) 3) (string=? (vec-get fallback 0) "aa")
                       (string=? (vec-get fallback 1) "") (string=? (vec-get fallback 2) "aaa")
                       (= (vec-len utf8) 4) (string=? (vec-get utf8 0) "")
                       (string=? (vec-get utf8 1) "") (string=? (vec-get utf8 2) "last")
                       (string=? (vec-get utf8 3) "")
                       (= (vec-len empty) 1) (string=? (vec-get empty 0) "")
                       (= (vec-len separator) 1) (string=? (vec-get separator 0) "xλ")
                       (= (vec-len ascii) 4) (string=? (vec-get ascii 3) "")
                       (string=? (string-repeat "λ🦀" 5) "λ🦀λ🦀λ🦀λ🦀λ🦀")
                       (string=? (string-replace "aaaaa" "aaa" "λ") "λaa")
                       (string=? (string-replace "λ界λ界" "λ界" "") "")
                       (string=? (string-replace "aλbλc" "λ" "界界") "a界界b界界c")
                       (string=? (string-replace "λ" "" "x") "λ")
                       (string=? (string-pad-left "x" 4usize "λ界") "λ界λx")
                       (string=? (string-pad-right "x" 4usize "λ界") "xλ界λ")
                       (string=? (string-repeat "λ" 1) "λ")
                       (string=? (string-repeat "a" -1) "")
                       (string=? (string-repeat "" 9223372036854775807) ""))
                  42 1))))
    "#).unwrap();
    let stdlib = concat!(env!("CARGO_MANIFEST_DIR"), "/../../stdlib");
    for mode in [&[][..], &["-O0"][..]] {
        if cfg!(all(target_arch = "x86_64", any(target_os = "linux", windows))) {
            let mut run = vec!["run", "app.fl", "--stress-gc", "-I", stdlib];
            run.extend(mode);
            let out = tmp.cli(&run);
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            assert_eq!(out.stdout, b"42\n");
        }
        let mut build = vec!["build", "app.fl", "--target", "wasm32", "-o", "a.wasm", "-I", stdlib];
        build.extend(mode);
        success(tmp.cli(&build));
        execute_module(&tmp, "assert.equal(main(), 42n);");
    }
}

#[test]
fn wasm_consumes_protocol_and_impl_interfaces_without_sources() {
    let tmp = TempDir::new();
    let provider = tmp.0.join("proto.fl");
    fs::write(&provider, r#"
        (module proto (export Measurable measure Boxed make-Boxed)
          (defprotocol (Measurable T)
            (measure (-> (T) I64)))
          (record Boxed (value I64))
          (defimpl (Measurable Boxed)
            (defn measure ((b Boxed)) I64 (* (Boxed-value b) 2))))
    "#).unwrap();
    tmp.compile("proto.fl");
    fs::remove_file(&provider).unwrap();

    fs::write(tmp.0.join("app.fl"), r#"
        (module app
          (import proto (Measurable measure Boxed make-Boxed))
          (defn main () I64
            (measure (make-Boxed 21))))
    "#).unwrap();
    tmp.compile("app.fl");
    success(tmp.cli(&["link", "proto.flpkg", "app.flpkg", "-o", "a.wasm"]));
    execute_module(&tmp, "assert.equal(main(), 42n);");
}
