use flisp_codegen::{LinkConfig, PrivateLinker, verify_elf64};
use flisp_common::TargetTriple;
use flisp_ir::{NativeConstant, NativeReference, Package};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("flisp-native-objects-{}-{nonce}-{id}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli(root: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_flisp"));
    cmd.current_dir(root);
    cmd
}

fn success(result: Output) -> Output {
    assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
    result
}

fn compile(root: &Path, file: &str, flags: &[&str]) -> Package {
    let object = format!("{file}.flpkg");
    success(cli(root).args(["compile", &format!("{file}.fl"), "--target", "x86_64-linux", "-o", &object])
        .args(flags).output().unwrap());
    Package::decode(&fs::read(root.join(object)).unwrap()).unwrap()
}

#[test]
fn consumers_do_not_specialize_imported_concrete_bodies() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    let library = r#"
        (module provider (export choose same)
          (defn (same T) ((x T)) T x)
          (defn choose ((x I64) &optional (y I64 2) &rest (tail I64) &key (z I64 3)) I64
            (+ (+ x y) (+ z (if (= (buffer-length tail) 0) 0 (buffer-ref tail 0))))))
    "#;
    let unused_body = r#"
      (defn (grow T) ((x T)) I64 (grow (cell x)))
      (defn private () I64 (grow 0))
    "#;
    for flags in [&[][..], &["-O0"][..]] {
        fs::write(root.join("provider.fl"), library).unwrap();
        compile(root, "provider", flags);
        // These definitions typecheck, but specializing the unused concrete
        // body's recursive calls cannot converge.
        fs::write(root.join("provider.fl"), format!("{library}\n{unused_body}")).unwrap();
        fs::write(root.join("consumer.fl"), r#"
          (module consumer (import provider (choose same))
            (defn indirect ((f (-> (I64 &optional I64 &rest I64 &key (:z I64)) I64))) I64
              (f 10 1 6 :z 18))
            (defn main () I64 (+ (same (choose 2)) (indirect choose))))
        "#).unwrap();
        compile(root, "consumer", flags);
        fs::remove_file(root.join("consumer.fl")).unwrap();
        fs::remove_file(root.join("provider.fl")).unwrap();
        success(cli(root).args(["link", "consumer.flpkg", "provider.flpkg", "-o", "consumer.elf"]).output().unwrap());
        execute(&root.join("consumer.elf"), 42, b"");
    }
}

#[test]
fn compiled_interfaces_link_reexports_and_recursive_types_without_dependency_sources() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    let objects = root.join("objects");
    fs::create_dir(&objects).unwrap();
    let kind_source = r#"
        (module shapes::kind (export Chain score)
          (data (Chain T) End (Link T (Chain T)))
          (def bias I64 9)
          (defn score ((chain (Chain I64))) I64
            (match chain ((Link n _) (+ bias n)) (End 0))))
    "#;
    let facade_source = r#"
        (module shapes::facade (import kind) (export Chain score)
          (def initialized I64 (begin (print "ready") 0)))
    "#;
    for flags in [&[][..], &["-O0"][..]] {
        fs::write(root.join("kind.fl"), kind_source).unwrap();
        fs::write(root.join("facade.fl"), facade_source).unwrap();
        for name in ["kind", "facade"] {
            compile(root, name, flags);
            fs::rename(root.join(format!("{name}.flpkg")), objects.join(format!("{name}.flpkg"))).unwrap();
        }
        fs::remove_file(root.join("facade.fl")).unwrap();
        let report = success(cli(root).args(["inspect", "facade.fli"]).output().unwrap());
        let report = String::from_utf8(report.stdout).unwrap();
        assert!(report.contains("Compiler interface: shapes::facade"));
        assert!(report.contains("[function shapes::kind::score]"));
        // The interface loads first, and the source's nominal declaration
        // must reuse the same identity instead of defining a second type.
        fs::write(root.join("client.fl"), r#"
            (module checked::mixed (import facade (score)) (import kind (Chain))
              (defn main () I64 (score (Link 33 End))))
        "#).unwrap();
        compile(root, "client", flags);
        fs::remove_file(root.join("kind.fl")).unwrap();
        assert!(!root.join("kind.flpkg").exists() && !root.join("facade.flpkg").exists());
        fs::write(root.join("app.fl"), r#"
            (module checked::app (import facade (Chain score))
              (defn main () I64 (score (Link 33 End))))
        "#).unwrap();
        compile(root, "app", flags);
        let wrong_target = cli(root).args(["compile", "app.fl", "--target", "wasm32", "-o", "wrong.flpkg"])
            .output().unwrap();
        assert!(!wrong_target.status.success());
        assert!(String::from_utf8_lossy(&wrong_target.stderr).contains("target mismatch"));
        assert!(!root.join("wrong.flpkg").exists());
        let facade_interface = root.join("facade.fli");
        let mut damaged = fs::read(&facade_interface).unwrap();
        *damaged.last_mut().unwrap() ^= 1;
        fs::write(&facade_interface, &damaged).unwrap();
        let invalid = cli(root).args(["compile", "app.fl", "--target", "x86_64-linux", "-o", "invalid.flpkg"])
            .output().unwrap();
        assert!(!invalid.status.success());
        assert!(String::from_utf8_lossy(&invalid.stderr).contains("checksum mismatch"));
        assert!(!root.join("invalid.flpkg").exists());
        for name in ["client", "app"] {
            let object = format!("{name}.flpkg");
            let image = format!("{name}.elf");
            let link = |libraries: &[&str]| cli(root).args(["link", &object, "-o", &image]).args(libraries).output().unwrap();
            let missing = link(&["objects/kind.flpkg"]);
            assert!(!missing.status.success());
            assert!(String::from_utf8_lossy(&missing.stderr).contains("shapes::facade"));
            success(link(&["objects/facade.flpkg", "objects/kind.flpkg"]));
            execute(&root.join(image), 42, b"ready");
        }
    }
}

#[test]
fn compiled_alias_reexports_keep_private_type_dependencies_without_sources() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    fs::write(root.join("library.fl"), r#"
        (module library (export Shape hidden-value hidden-offset)
          (record Hidden (offset USize))
          (deftype Packed (T (n I64))
            (let ((cells (* n n))) (Array T cells)))
          (deftype Walk (T (n I64) (steps I64))
            (if (= steps 0) (Packed T n) (Walk T n (- steps 1))))
          (deftype Shape (T (n I64) (packed Bool))
            (if packed (Walk T n 3) Hidden))
          (defn hidden-value () Any (box (make-Hidden 3)))
          (defn hidden-offset ((value Any)) USize
            (Hidden-offset (expect Hidden value))))
    "#).unwrap();
    compile(root, "library", &["-O0"]);
    fs::remove_file(root.join("library.fl")).unwrap();

    fs::write(root.join("facade.fl"), r#"
        (module facade (import library) (export Shape hidden-value hidden-offset))
    "#).unwrap();
    compile(root, "facade", &["-O0"]);
    fs::remove_file(root.join("facade.fl")).unwrap();
    fs::remove_file(root.join("library.fli")).unwrap();

    fs::write(root.join("client.fl"), r#"
        (module client (import facade (Shape hidden-value hidden-offset))
          (defn main () I64
            (let* ((value (expect (Shape I16 2 false) (hidden-value)))
                   (packed (make-array (Shape I16 2 true) 39i16)))
              (if (= (array-length packed) 4usize)
                  (+ (as-i64 (array-ref packed (hidden-offset (box value)))) 3)
                  0))))
    "#).unwrap();
    compile(root, "client", &["-O0"]);
    fs::remove_file(root.join("client.fl")).unwrap();
    success(cli(root).args(["link", "client.flpkg", "facade.flpkg", "library.flpkg", "-o", "client.elf"])
        .output().unwrap());
    execute(&root.join("client.elf"), 42, b"");
}

#[test]
fn seed_resolves_imports_by_file_for_source_and_separate_linking() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    for (dir, n) in [("west", 11), ("east", 31)] {
        fs::create_dir(root.join(dir)).unwrap();
        fs::write(root.join(dir).join("helper.fl"), format!(r#"
            (module {dir}::helper
              (def stored I64 (begin (print "{dir}") {n}))
              (defn value () I64 stored))
        "#)).unwrap();
        fs::write(root.join(dir).join("app.fl"), format!(r#"
            (module {dir}::app
              (import helper)
              (defn {dir} () I64 (helper::value)))
        "#)).unwrap();
    }
    let app = r#"
        (import west::app)
        (import east::app)
        (import west::helper western)
        (defn main () I64 (if (= (western/value) (west)) (+ (west) (east)) 0))
    "#;
    fs::write(root.join("root.fl"), app).unwrap();
    success(cli(root).args(["build", "root.fl", "--target", "x86_64-linux", "-o", "source.elf"])
        .output().unwrap());
    execute(&root.join("source.elf"), 42, b"westeast");

    let compile = |file: &str| {
        success(cli(root).args(["compile", "--target", "x86_64-linux", &format!("{file}.fl"), "-o", &format!("{file}.flpkg")])
            .output().unwrap());
    };
    for helper in ["west/helper", "east/helper"] {
        compile(helper);
        fs::remove_file(root.join(format!("{helper}.fl"))).unwrap();
    }
    compile("west/app");
    compile("east/app");
    // Both source app modules still request `helper`, but only their own
    // checked interfaces are available. west::helper is also imported twice.
    compile("root");
    for file in ["root.fl", "west/app.fl", "east/app.fl"] {
        fs::remove_file(root.join(file)).unwrap();
    }
    success(cli(root).args(["link", "east/helper.flpkg", "root.flpkg", "west/app.flpkg",
        "east/app.flpkg", "west/helper.flpkg", "-o", "linked.elf"]).output().unwrap());
    execute(&root.join("linked.elf"), 42, b"westeast");

    fs::write(root.join("duplicate.fl"), "(module west::helper (defn different () I64 19))").unwrap();
    fs::write(root.join("conflict.fl"), "(import west::helper) (import duplicate) (defn main () I64 0)").unwrap();
    let conflict = cli(root).args(["compile", "conflict.fl", "--target", "x86_64-linux"]).output().unwrap();
    assert!(!conflict.status.success());
    let diagnostic = String::from_utf8_lossy(&conflict.stderr);
    assert!(diagnostic.contains("duplicate module identity `west::helper`") && diagnostic.contains("duplicate.fl"), "{conflict:?}");

    fs::write(root.join("west/cycle.fl"), "(import west::cycle) (defn main () I64 0)").unwrap();
    let cycle = cli(root).args(["build", "west/cycle.fl", "-I", ".", "--target", "x86_64-linux"]).output().unwrap();
    assert!(!cycle.status.success());
    let diagnostic = String::from_utf8_lossy(&cycle.stderr);
    assert!(diagnostic.contains("cyclic compile-time expansion import detected"), "{cycle:?}");
}

#[test]
fn native_link_discards_unreachable_packages_before_runtime_selection() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    fs::write(root.join("console.fl"), r#"(print "side effect")"#).unwrap();
    fs::write(root.join("unrelated.fl"), r#"
        (module unrelated (import console) (export message)
          (defn message () String "requires the managed runtime"))
    "#).unwrap();
    fs::write(root.join("app.fl"), "(defn main () I64 42)").unwrap();
    compile(root, "unrelated", &[]);
    compile(root, "app", &[]);
    let link = |output: &str, extra: &[&str]| {
        success(cli(root).args(["link", "--entry", "app::main", "-o", output, "app.flpkg"])
            .args(extra).output().unwrap());
        fs::read(root.join(output)).unwrap()
    };
    let image = link("app.elf", &[]);
    assert_eq!(link("same.elf", &["unrelated.flpkg"]), image);
    execute(&root.join("same.elf"), 42, b"");
    // A declared runtime edge, even without a call or load in the consumer,
    // makes both the imported module and its transitive initializer reachable.
    fs::write(root.join("app.fl"), "(import unrelated) (defn main () I64 42)").unwrap();
    compile(root, "app", &[]);
    let missing = cli(root)
        .args(["link", "app.flpkg", "unrelated.flpkg", "-o", "missing.elf"]).output().unwrap();
    assert!(!missing.status.success());
    assert!(String::from_utf8_lossy(&missing.stderr).contains("missing initializer package `console`"));
    assert!(!root.join("missing.elf").exists());
    compile(root, "console", &[]);
    link("complete.elf", &["console.flpkg", "unrelated.flpkg"]);
    execute(&root.join("complete.elf"), 42, b"side effect");
}

#[test]
fn independently_compiled_managed_objects_execute_without_source() {
    let suffix = "ὕ🌿".repeat(2049);
    let expected = format!("α\0ω{suffix}");
    for flags in [&[][..], &["-O0"][..]] {
        let tmp = TempDir::new();
        let root = &tmp.0;
        fs::write(root.join("text.fl"), format!(r#"
            (module machine::text (export decorate pass get-pass apply-text get-lambda)
              (def suffix String "{suffix}")
              (defn decorate ((value String)) String (string-concat value suffix))
              (defn pass ((value String)) String value)
              (defn get-pass () (Fn (String) String) pass)
              (defn get-lambda () (Fn (String) String) (fn ((value String)) String value))
              (defn apply-text ((operation (Fn (String) String)) (value String)) String
                (operation value)))
        "#)).unwrap();
        fs::write(root.join("numeric.fl"), r#"
            (module machine::numeric (export triple)
              (def factor I64 3)
              (defn triple ((n I64)) I64 (* factor n)))
        "#).unwrap();
        fs::write(root.join("client.fl"), format!(r#"
            (module machine::client (import text) (import numeric)
              (defn main () I64
                (let* ((value (decorate (apply-text (get-pass) "α\0ω")))
                       (received (apply-text pass (apply-text (get-lambda) value))))
                  (if (and (string=? received value) (= (string-byte-len received) {}))
                      (begin (print received) (triple 14))
                      1))))
        "#, expected.len())).unwrap();
        for name in ["client", "text", "numeric"] {
            compile(root, name, flags);
        }
        for name in ["client", "text", "numeric"] {
            fs::remove_file(root.join(format!("{name}.fl"))).unwrap();
        }

        let link = |objects: &[&str], out| cli(root).arg("link").args(objects)
            .args(["--target", "x86_64-linux", "--entry", "machine::client::main", "-o", out]).output().unwrap();
        let missing = link(&["client.flpkg", "numeric.flpkg"], "missing.elf");
        assert!(!missing.status.success());
        assert!(String::from_utf8_lossy(&missing.stderr).contains("missing initializer package `machine::text`"));
        success(link(&["text.flpkg", "numeric.flpkg", "client.flpkg"], "program.elf"));
        success(link(&["client.flpkg", "text.flpkg", "numeric.flpkg"], "permuted.elf"));
        let image = root.join("program.elf");
        let bytes = fs::read(&image).unwrap();
        assert_eq!(bytes, fs::read(root.join("permuted.elf")).unwrap());
        let info = verify_elf64(&bytes).unwrap();
        assert_eq!(info.machine, 62);
        assert!(info.sections.iter().any(|name| name == ".rodata"));
        let rodata = read_only_load(&bytes);
        assert!(rodata.windows(suffix.len()).any(|window| window == suffix.as_bytes()));
        let prefix = "α\0ω".as_bytes();
        assert!(rodata.windows(prefix.len()).any(|window| window == prefix));
        execute(&image, 42, expected.as_bytes());
    }
}

#[test]
fn runtime_objects_share_cells_packed_views_and_captured_values_without_sources() {
    for flags in [&[][..], &["-O0"][..]] {
        let tmp = TempDir::new();
        let root = &tmp.0;
        fs::write(root.join("storage.fl"), r#"
            (module storage
              (export data take frozen counter payload)
              (def data (Buffer I16) (make-buffer 4 -300i16))
              (def counter (Cell I64) (cell 32))
              (def payload (Array String 2) (make-array (Array String 2) "value"))
              (defn take ((owner (Buffer I16))) (Slice I16)
                (subslice (buffer->slice owner) 1 3))
              (defn frozen ((owner (Buffer I16))) (FrozenBuffer I16) (freeze-buffer owner)))
        "#).unwrap();
        fs::write(root.join("closures.fl"), r#"
            (module closures
              (export capture)
              (defn capture ((view (ReadSlice I16)) (state (Cell I64))) (Fn (USize) I64)
                (fn ((i USize)) I64
                  (cell-set! state (+ (cell-get state) (as-i64 (ref view i))))
                  (cell-get state))))
        "#).unwrap();
        fs::write(root.join("application.fl"), r#"
            (module application
              (import storage) (import closures)
              (defn main () I64
                (let* ((snapshot (frozen data))
                       (view (take data))
                       (next (capture (buffer->read-slice view) counter)))
                  (set! view 1 10i16)
                  (if (and (= (ref (frozen->read-slice snapshot) 2) -300i16)
                           (= (buffer-ref data 2) 10i16)
                           (string=? (array-ref payload 1) "value"))
                      (if (= (args-count) 1) (next 1) (next 4294967297usize))
                      2))))
        "#).unwrap();
        for name in ["application", "closures", "storage"] {
            compile(root, name, flags);
        }
        for name in ["application", "closures", "storage"] {
            fs::remove_file(root.join(format!("{name}.fl"))).unwrap();
        }
        success(cli(root).args(["link", "application.flpkg", "closures.flpkg", "storage.flpkg", "-o", "program.elf"])
            .output().unwrap());
        let image = root.join("program.elf");
        execute(&image, 42, b"");
        execute_with_args(&image, 1, b"", &["bounds"]);
    }
}

fn wide_aggregate_source(hosted: bool) -> String {
    use std::fmt::Write as _;

    // Exercise both sides of two bitmap boundaries, with scalar words at
    // other positions so conservative scanning is not a correct substitute.
    let fields = 130;
    let is_ref = |i| matches!(i, 0 | 63 | 64 | 65 | 127 | 128 | 129);
    let ty = |i| if is_ref(i) { "String" } else { "I64" };
    let expr = |i| if is_ref(i) {
        format!(r#"(string-concat seed "-{i}")"#)
    } else {
        format!("(+ base {})", i + 1)
    };
    let check = |i, expr: &str| if is_ref(i) {
        format!(r#"(string=? {expr} "seed-{i}")"#)
    } else {
        format!("(= {expr} {})", 42 + i + 1)
    };
    let mut src = String::from("(record WideRecord");
    for i in 0..fields {
        write!(src, " (f{i} {})", ty(i)).unwrap();
    }
    src.push_str(")\n(data WideVariant Empty (Payload");
    for i in 0..fields {
        write!(src, " {}", ty(i)).unwrap();
    }
    src.push_str("))\n(defn make-record-value ((seed String) (base I64)) WideRecord (make-WideRecord");
    for i in 0..fields {
        write!(src, " {}", expr(i)).unwrap();
    }
    src.push_str("))\n(defn make-variant-value ((seed String) (base I64)) WideVariant (Payload");
    for i in 0..fields {
        write!(src, " {}", expr(i)).unwrap();
    }
    src.push_str("))\n");
    let mut captures = String::new();
    let mut captured_checks = String::new();
    for i in 0..fields {
        write!(captures, "(f{i} {})", expr(i)).unwrap();
        write!(captured_checks, " {}", check(i, &format!("f{i}"))).unwrap();
    }
    writeln!(src, "(defn make-job ((seed String) (base I64)) (Fn () Bool)
        (let ({captures}) (fn () Bool (and {captured_checks}))))").unwrap();
    if hosted {
        // The environment of `a` receives its sibling closure only after it
        // has been allocated. Keep the recursive reference after slot 127.
        writeln!(src, "(defn make-recursive-job ((seed String) (base I64)) (Fn (I64) Bool)
          (let ({captures})
            (letrec ((a (fn ((n I64)) Bool (if (= n 0) (and {captured_checks}) (b (- n 1)))))
                     (b (fn ((n I64)) Bool (a n))))
              a)))").unwrap();
    }
    src.push_str("(defn check-values ((record WideRecord) (variant WideVariant) (job (Fn () Bool))) Bool ");
    if hosted {
        src.push_str("(gc-collect!) ");
    }
    src.push_str("(and (job)");
    for i in 0..fields {
        write!(src, " {}", check(i, &format!("(WideRecord-f{i} record)"))).unwrap();
    }
    src.push_str(" (match variant ((Payload");
    for i in 0..fields {
        write!(src, " f{i}").unwrap();
    }
    src.push_str(") (and");
    for i in 0..fields {
        write!(src, " {}", check(i, &format!("f{i}"))).unwrap();
    }
    src.push_str(")) (Empty false))))\n");
    src.push_str(r#"
        (defn main () I64
          (let* ((seed "seed") (base 42)
                 (job (make-job seed base))
                 (record (make-record-value seed base))
                 (variant (make-variant-value seed base)))
    "#);
    if hosted {
        src.push_str(r#"
            (let* ((worker (spawn-task job))
                   (sent-record (spawn-task (fn () WideRecord record)))
                   (sent-variant (spawn-task (fn () WideVariant variant)))
                   (recursive (make-recursive-job seed base)))
              (gc-collect!)
              (if (and (recursive 101) (await worker) (check-values (await sent-record) (await sent-variant) job))
                  42 1))))
        "#);
    } else {
        src.push_str("(if (check-values record variant job) 42 1)))");
    }
    src
}

#[test]
fn wide_native_records_variants_and_closures_keep_all_precise_pointer_slots() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    let source = root.join("wide.fl");
    if cfg!(all(target_arch = "x86_64", any(target_os = "linux", windows))) {
        fs::write(&source, wide_aggregate_source(true)).unwrap();
        for flags in [&[][..], &["-O0"][..]] {
            let output = success(cli(root).args(["run", "wide.fl", "--stress-gc"]).args(flags).output().unwrap());
            assert_eq!(output.stdout, b"42\n");
        }
    }
    fs::write(&source, wide_aggregate_source(false)).unwrap();
    success(cli(root).args(["build", "wide.fl", "--target", "x86_64-linux", "-O0", "-o", "closed.elf"])
        .output().unwrap());
    compile(root, "wide", &["-O0"]);
    fs::remove_file(source).unwrap();
    success(cli(root).args(["link", "wide.flpkg", "-o", "linked.elf"]).output().unwrap());
    for image in [root.join("closed.elf"), root.join("linked.elf")] {
        execute(&image, 42, b"");
    }
}

#[test]
fn linked_linux_heap_grows_and_rejects_wrapped_allocation_sizes() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    fs::write(root.join("application.fl"), r#"
        (defn main () I64
          (match (args-count)
            (1usize
             (let* ((saved (make-buffer 1 19u64))
                    (end 14680064usize)
                    (large (the (Buffer U32) (make-zeroed-buffer (+ end 1)))))
               (if (= (buffer-ref large end) 0u32)
                   (begin
                     (buffer-set! large end 23u32)
                     (as-i64 (+ (buffer-ref saved 0) (as-u64 (buffer-ref large end)))))
                   1)))
            (2usize (as-i64 (buffer-length (make-buffer 2305843009213693952usize 7u64))))
            (_ (as-i64 (buffer-length
                        (the (Buffer U64) (make-zeroed-buffer 2305843009213693951usize)))))))
    "#).unwrap();
    compile(root, "application", &["-O0"]);
    success(cli(root).args(["build", "application.fl", "--target", "x86_64-linux", "-O0", "-o", "closed.elf"])
        .output().unwrap());
    fs::remove_file(root.join("application.fl")).unwrap();
    success(cli(root).args(["link", "application.flpkg", "-o", "linked.elf"]).output().unwrap());
    for image in [root.join("linked.elf"), root.join("closed.elf")] {
        execute(&image, 42, b"");
        execute_with_args(&image, 2, b"", &["product-overflow"]);
        execute_with_args(&image, 2, b"", &["header-overflow", "unused"]);
    }
    fs::write(root.join("scratch.fl"), r#"
        (defn main () I64
          (let* ((owner (the (Buffer U8) (make-zeroed-buffer 59000000usize)))
                 (last 58999999usize)
                 (count (args-count))
                 (size (if (= count 1) 2usize
                           (if (= count 2) 1048576usize 2305843009213693952usize))))
            (buffer-set! owner last 19u8)
            (with-scratch (tmp U64 size)
              (set! tmp 1 23u64)
              (+ (as-i64 (ref tmp 1)) (as-i64 (buffer-ref owner last))))))
    "#).unwrap();
    success(cli(root).args(["build", "scratch.fl", "--target", "x86_64-linux", "-O0", "-o", "scratch.elf"])
        .output().unwrap());
    let scratch = root.join("scratch.elf");
    execute(&scratch, 42, b"");
    execute_with_args(&scratch, 2, b"", &["scratch-limit"]);
    execute_with_args(&scratch, 2, b"", &["scratch-overflow", "unused"]);
}

#[test]
fn standalone_and_linked_linux_raise_owned_numeric_diagnostics() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    fs::write(root.join("numeric.fl"), r#"
        (defn shift-message ((count U32)) String
          (try (if (= (shr -128i8 count) -1i8) "valid" "wrong")
               (catch (message String) message)))
        (defn byte-message ((s String) (index USize)) String
          (try (if (= (string-byte-at s index) 0u8) "nul" "valid")
               (catch (message String) message)))
        (defn array-message ((index USize)) String
          (let ((items (make-array (Array U8 4) 91u8)))
            (try (if (= (array-ref items index) 91u8) "valid" "wrong")
                 (catch (message String) message))))
        (defn division-message ((x I8) (y I8)) String
          (try (if (= (/ x y) 1i8) "valid" "wrong")
               (catch (message String) message)))
        (defn main () I64
          (let ((n (args-count)))
            (if (> n 1)
                (begin (/ (as-i64 n) (as-i64 (- n 2))) 42)
                (let* ((saved (shift-message (as-u32 (+ n 7))))
                       (large (shift-message 4294967295u32))
                       (bounds (byte-message "€" (as-usize (- 0u64 (as-u64 n))))))
                  (println (shift-message 7u32))
                  (println (byte-message "€" 2))
                  (println (division-message 19i8 19i8))
                  (println (division-message -128i8 (as-i8 (- 0i64 (as-i64 n)))))
                  (println (division-message 0i8 (as-i8 (- n 1))))
                  (println bounds)
                  (println large)
                  (println saved)
                  (println (array-message (+ n 2)))
                  (println (array-message (+ n 3)))
                  42))))
    "#).unwrap();
    let expected = concat!(
        "valid\nvalid\nvalid\n",
        "ArithmeticError: signed integer division overflow (MIN / -1)\n",
        "ArithmeticError: division by zero\n",
        "BoundsError: index 18446744073709551615 out of bounds for length 3\n",
        "ArithmeticError: shift count 4294967295 out of range\n",
        "ArithmeticError: shift count 8 out of range\n",
        "valid\nBoundsError: index 4 out of bounds for length 4\n",
    ).as_bytes();
    for flags in [&[][..], &["-O0"][..]] {
        success(cli(root).args(["build", "numeric.fl", "--target", "x86_64-linux", "-o", "numeric.elf"])
            .args(flags).output().unwrap());
        execute(&root.join("numeric.elf"), 42, expected);
        compile(root, "numeric", flags);
        success(cli(root).args(["link", "numeric.flpkg", "-o", "linked.elf"]).output().unwrap());
        execute(&root.join("linked.elf"), 42, expected);
        for name in ["numeric.elf", "linked.elf"] {
            if let Some(output) = observe_for_machine(&root.join(name), 62, 1, &["uncaught"]) {
                assert!(output.stdout.is_empty());
                assert_eq!(output.stderr, b"ArithmeticError: division by zero\n");
            }
        }
    }
}

#[test]
fn closed_and_source_free_linked_linux_files_read_complete_text_and_bytes() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    let mut text = "a".repeat(16);
    text.push('🦀');
    text.push_str(&"b".repeat(65_535 - text.len()));
    text.push_str("🌿\0λ");
    fs::write(root.join("text.txt"), &text).unwrap();
    let binary = (0..65_799).map(|i| (i * 73) as u8).collect::<Vec<_>>();
    fs::write(root.join("bytes.bin"), binary).unwrap();
    fs::write(root.join("empty"), []).unwrap();
    let mut remapped = vec![7; 9_001];
    remapped[8175] = 19; // argument preserved across the EOF probe and relocation
    remapped[9000] = 23;
    fs::write(root.join("remap.bin"), remapped).unwrap();
    for (name, invalid) in [
        ("overlong", &b"\xc0\xaf"[..]),
        ("surrogate", &b"\xed\xa0\x80"[..]),
        ("above-max", &b"\xf4\x90\x80\x80"[..]),
        ("truncated", &b"\xf0\x9f\xa6"[..]),
        ("stray", &b"\x80"[..]),
        ("wrong-continuation", &b"\xe2\x28\xa1"[..]),
    ] {
        fs::write(root.join(name), invalid).unwrap();
    }
    fs::write(root.join("files.fl"), r#"
        (defn reject-text ((path String)) Bool
          (try (begin (file-read path) #f) (catch (error String) #t)))
        (defn exact-bytes ((data (Buffer U8))) Bool
          (let ((n (buffer-length data)))
            (and (= n 65799usize)
                 (loop ((i 0usize))
                   (if (= i n)
                       #t
                       (if (= (as-usize (buffer-ref data i)) (% (* i 73usize) 256usize))
                           (recur (+ i 1))
                           #f))))))
        (defn mapped-file () Bool
          (let* ((size (- 58716160usize (args-count)))
                 (drain (the (Buffer U8) (make-zeroed-buffer size)))
                 (_ (buffer-set! drain 0 42u8))
                 (value (file-read-bytes "remap.bin")))
            (and (= (buffer-length value) 9001usize)
                 (= (buffer-ref value 8175) 19u8)
                 (= (buffer-ref value 9000) 23u8)
                 (= (buffer-ref drain 0) 42u8))))
        (defn main () I64
          (if (and (exact-bytes (file-read-bytes "bytes.bin"))
                   (= (buffer-length (file-read-bytes "empty")) 0usize)
                   (string=? (file-read "empty") "")
                   (reject-text "overlong")
                   (reject-text "surrogate")
                   (reject-text "above-max")
                   (reject-text "truncated")
                   (reject-text "stray")
                   (reject-text "wrong-continuation")
                   (reject-text "missing")
                   (reject-text "empty\0ignored")
                   (try (begin (file-read-bytes "missing") #f)
                        (catch (error String) #t))
                   (mapped-file))
              (begin (print (file-read "text.txt")) 42)
              3))
    "#).unwrap();
    for flags in [&[][..], &["-O0"][..]] {
        compile(root, "files", flags);
        success(cli(root).args(["build", "files.fl", "--target", "x86_64-linux", "-o", "closed.elf"])
            .args(flags).output().unwrap());
        fs::rename(root.join("files.fl"), root.join("files.fixture")).unwrap();
        success(cli(root).args(["link", "files.flpkg", "-o", "linked.elf"]).output().unwrap());
        for name in ["linked.elf", "closed.elf"] {
            execute(&root.join(name), 42, text.as_bytes());
        }
        fs::rename(root.join("files.fixture"), root.join("files.fl")).unwrap();
    }
}

#[test]
fn closed_and_source_free_linked_linux_files_write_exact_text_and_bytes() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    let binary = (0..65_799).map(|i| (i * 73) as u8).collect::<Vec<_>>();
    let old = vec![0xaa; binary.len() + 1];
    fs::write(root.join("input.bin"), &binary).unwrap();
    let source = r#"
        (defn reject-text ((path String) (expected String)) Bool
          (try (begin (file-write path "bad") #f)
               (catch (error String) (string=? error expected))))
        (defn reject-bytes ((path String) (bytes (Buffer U8)) (expected String)) Bool
          (try (begin (file-write-bytes path bytes) #f)
               (catch (error String) (string=? error expected))))
        (defn main () I64
          (let* ((bytes (file-read-bytes "input.bin"))
                 (mutable (subslice (buffer->slice bytes) 7 151))
                 (readonly (subslice (subslice (buffer->read-slice bytes) 62900 65799) 5 2800))
                 (array (make-array (Array U8 3) 255)))
            (array-set! array 1 0)
            (file-write "text.out" "🦀\0λ")
            (file-write "empty-text.out" "")
            (file-write-bytes "bytes.out" bytes)
            (file-write-bytes "mutable.out" mutable)
            (file-write-bytes "readonly.out" readonly)
            (file-write-bytes "frozen.out" (freeze-buffer bytes))
            (file-write-bytes "array.out" array)
            (file-write-bytes "empty-bytes.out" (subslice readonly 11 11))
            (if (and (reject-text "missing/text" "IoError: cannot open file for writing")
                     (reject-bytes "missing/bytes" bytes "IoError: cannot open file for writing")
                     (reject-text "must-survive\0ignored" "IoError: file path contains NUL")
                     (reject-bytes "must-survive\0ignored" bytes "IoError: file path contains NUL")
                     (or (= (args-count) 1)
                         (and (reject-bytes "write-error.out" bytes "IoError: cannot write file")
                              (reject-text "zero-progress.out" "IoError: cannot write file")
                              (reject-text "close-interrupted.out" "IoError: cannot close file after writing"))))
                42
                3)))
    "#;
    for flags in [&[][..], &["-O0"][..]] {
        fs::write(root.join("files.fl"), source).unwrap();
        compile(root, "files", flags);
        success(cli(root).args(["build", "files.fl", "--target", "x86_64-linux", "-o", "closed.elf"])
            .args(flags).output().unwrap());
        fs::remove_file(root.join("files.fl")).unwrap();
        success(cli(root).args(["link", "files.flpkg", "-o", "linked.elf"]).output().unwrap());
        if !can_execute_x86() {
            continue;
        }
        let args = if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            &[][..]
        } else {
            &["inject-failures"][..]
        };
        for name in ["linked.elf", "closed.elf"] {
            for file in ["text.out", "bytes.out", "empty-text.out", "must-survive"] {
                fs::write(root.join(file), &old).unwrap();
            }
            execute_with_args(&root.join(name), 42, b"", args);
            for (file, expected) in [
                ("text.out", "🦀\0λ".as_bytes()),
                ("bytes.out", &binary),
                ("empty-text.out", &[]),
                ("empty-bytes.out", &[]),
                ("mutable.out", &binary[7..151]),
                ("readonly.out", &binary[62905..65700]),
                ("frozen.out", &binary),
                ("array.out", &[255, 0, 255]),
                ("must-survive", &old),
            ] {
                assert_eq!(fs::read(root.join(file)).unwrap(), expected, "{name}: {file}");
                fs::remove_file(root.join(file)).unwrap();
            }
            if !args.is_empty() {
                for (file, expected) in [
                    ("write-error.out", &binary[..3]),
                    ("zero-progress.out", &[]),
                    ("close-interrupted.out", b"bad"),
                ] {
                    assert_eq!(fs::read(root.join(file)).unwrap(), expected, "{name}: {file}");
                    fs::remove_file(root.join(file)).unwrap();
                }
            }
        }
    }
}

fn read_only_load(image: &[u8]) -> &[u8] {
    let uint = |field| u64::from_le_bytes(image[field..field + 8].try_into().unwrap()) as usize;
    let start = uint(32);
    let width = u16::from_le_bytes(image[54..56].try_into().unwrap()) as usize;
    let count = u16::from_le_bytes(image[56..58].try_into().unwrap()) as usize;
    let header = (start..start + count * width).step_by(width).find(|&offset| {
        // PT_LOAD with PF_R and neither PF_W nor PF_X.
        image[offset..offset + 8] == [1, 0, 0, 0, 4, 0, 0, 0]
    }).unwrap();
    let offset = uint(header + 8);
    &image[offset..offset + uint(header + 32)]
}

#[test]
fn independently_compiled_records_and_sums_check_recursive_link_contracts() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    let library = r#"
        (module machine::shape (export Item Link head step)
          (data Item Nil (ItemValue I64) (Cons Link))
          (record Link (mut next Item) (contents (Buffer Item)))
          (def head (make-Link (ItemValue 19) (make-buffer 1 Nil)))
          (defn step ((node Link)) Item (Cons node)))
    "#;
    let application = r#"
        (module machine::consumer (import shape)
          (defn read-value ((item Item)) I64
            (match item
              ((Cons (Link (next (ItemValue n)))) n)
              (_ 0)))
          (defn main () I64
            (let ((before (read-value (step head))))
              (set-Link-next! head (ItemValue (+ before 23)))
              (buffer-set! (Link-contents head) 0 (step head))
              (read-value (buffer-ref (Link-contents head) 0)))))
    "#;
    let linked = || cli(root).args(["link", "consumer.flpkg", "shape.flpkg", "-o", "nominal.elf"]).output().unwrap();
    for flags in [&[][..], &["-O0"][..]] {
        fs::write(root.join("shape.fl"), library).unwrap();
        fs::write(root.join("consumer.fl"), application).unwrap();
        compile(root, "shape", flags);
        compile(root, "consumer", flags);
        fs::remove_file(root.join("shape.fl")).unwrap();
        fs::remove_file(root.join("consumer.fl")).unwrap();
        success(linked());
        execute(&root.join("nominal.elf"), 42, b"");
    }
    // The outer Link's name and slot types did not change, but the recursive
    // sum it points to now interprets one of its payload words differently.
    fs::write(root.join("shape.fl"), library.replace("ItemValue I64", "ItemValue U64")).unwrap();
    compile(root, "shape", &["-O0"]);
    let error = linked();
    assert!(!error.status.success(), "incompatible recursive layout was linked");
    let stderr = String::from_utf8_lossy(&error.stderr);
    assert!(stderr.contains("incompatible signature for `machine::shape::"), "{stderr}");
}

#[test]
fn linked_dynamic_casts_resolve_nominal_storage_and_callable_shapes_across_modules() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    let left = root.join("left.fl");
    let right = root.join("right.fl");
    let app = root.join("use_types.fl");
    for flags in [&[][..], &["-O0"][..]] {
        fs::write(&left, r#"
            (module left (export Entry entry boxed callable effectful)
              (record Entry (value I64))
              (def state (cell 0))
              (defn entry () Any (box (make-Entry 15)))
              (defn boxed () Any (box (make-array (Array I64 3) 7)))
              (defn add (&key (input I64 0)) I64 ! Pure (+ input 20))
              (defn write (&key (input I64 0)) I64 (cell-set! state input) input)
              (defn callable () Any (box add))
              (defn effectful () Any (box write)))
        "#).unwrap();
        fs::write(&right, r#"
            (module right (export Entry)
              (record Entry (value I64)))
        "#).unwrap();
        fs::write(&app, r#"
            (module use_types
              (import left l)
              (import right r)
              (defn main () I64
                (let ((n (args-count)))
                  (match n
                    (1usize (+ (l::Entry-value (expect l::Entry (l::entry)))
                               (+ (array-ref (expect (Array I64 3) (l::boxed)) 2)
                                  ((expect (Fn (&key (:input I64)) I64) (l::callable)) :input 0))))
                    (2usize (begin (expect r::Entry (l::entry)) 98))
                    (3usize (begin (expect (Array I64 2) (l::boxed)) 97))
                    (4usize (begin (expect (Fn (&key (:unrelated I64)) I64) (l::callable)) 96))
                    (_ (begin (expect (Fn (&key (:input I64)) I64 ! Pure) (l::effectful)) 95))))))
        "#).unwrap();
        compile(root, "left", flags);
        let mut consumer = compile(root, "use_types", flags);
        let provider = compile(root, "right", flags);
        for source in [&left, &right, &app] {
            fs::remove_file(source).unwrap();
        }
        success(cli(root).args(["link", "left.flpkg", "right.flpkg", "use_types.flpkg", "-o", "dynamic.elf"])
            .output().unwrap());
        let image = root.join("dynamic.elf");
        execute(&image, 42, b"");
        for count in 1..=4 {
            execute_with_args(&image, 1, b"", &["mismatch"; 4][..count]);
        }
        let relocation = consumer.data.native.relocations.iter_mut()
            .find(|item| matches!(item.target, NativeReference::TypeTag(_))).unwrap();
        relocation.target = NativeReference::TypeTag(u32::MAX);
        assert!(Package::decode(&consumer.encode()).unwrap_err().contains("invalid native type index"));
        let original = Package::decode(&fs::read(root.join("left.flpkg")).unwrap()).unwrap();
        let config = LinkConfig { target: TargetTriple::LinuxX86_64, entry_symbol: "use_types::main".into() };
        assert!(PrivateLinker::link(&[consumer, provider, original], &config).unwrap_err()
            .contains("invalid native type index"));
    }
}

#[test]
fn linked_exception_handlers_filter_other_packages_values_and_unbox_matches() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    for flags in [&[][..], &["-O0"][..]] {
        fs::write(root.join("fault.fl"), r#"
            (module fault (export Problem fail)
              (record Problem (value I64))
              (defn fail ((normal Bool)) I64
                (if normal 37 (raise (make-Problem 42)))))
        "#).unwrap();
        fs::write(root.join("handlers.fl"), r#"
            (module handlers (import fault)
              (defn deep ((remaining I64)) I64
                (try (if (= remaining 0) 37 (deep (- remaining 1)))
                     (catch err 5)))
              (defn main () I64
                (match (args-count)
                  (1usize
                   (try (try (fail #f) (catch (n I64) (+ n 9)))
                        (catch (problem Problem) (Problem-value problem))))
                  (2usize (try (fail #t) (catch (n I64) (+ n 9))))
                  (3usize (try (fail #f) (catch (n I64) (+ n 9))))
                  (_ (deep 64)))))
        "#).unwrap();
        compile(root, "fault", flags);
        compile(root, "handlers", flags);
        for source in ["fault.fl", "handlers.fl"] {
            fs::remove_file(root.join(source)).unwrap();
        }
        success(cli(root).args(["link", "handlers.flpkg", "fault.flpkg", "-o", "handlers.elf"]).output().unwrap());
        let image = root.join("handlers.elf");
        execute(&image, 42, b"");
        execute_with_args(&image, 37, b"", &["normal"]);
        execute_with_args(&image, 1, b"", &["uncaught", "unused"]);
        execute_with_args(&image, 2, b"", &["handler-overflow", "unused", "unused"]);
    }
}

#[test]
fn malformed_native_metadata_cannot_patch_unrelated_code() {
    let tmp = TempDir::new();
    let root = &tmp.0;
    fs::write(root.join("dep.fl"), r#"
        (module machine::dep (export add-prefix)
          (defn add-prefix ((s String)) String (string-concat "prefix" s)))
    "#).unwrap();
    fs::write(root.join("app.fl"), r#"
        (module machine::app (import dep)
          (defn main () I64 (begin (print (add-prefix "body")) 42)))
    "#).unwrap();
    let app = compile(root, "app", &["-O0"]);
    let dep = compile(root, "dep", &["-O0"]);
    let config = LinkConfig { target: TargetTriple::LinuxX86_64, entry_symbol: "machine::app::main".into() };
    let missing = PrivateLinker::link(std::slice::from_ref(&app), &config).unwrap_err();
    assert!(missing.contains("unresolved symbol `machine::dep::add-prefix`"), "{missing}");
    let assert_error = |app: &Package, diagnostic| {
        let error = PrivateLinker::link(&[app.clone(), dep.clone()], &config).unwrap_err();
        assert!(error.contains(diagnostic), "{error}");
    };

    let mut bad = app.clone();
    bad.imports[0].signature = flisp_common::Fingerprint::ZERO;
    assert_error(&bad, "incompatible signature for `machine::dep::add-prefix`");

    let constant = app.data.native.relocations.iter().position(|r| matches!(r.target, NativeReference::Constant(_))).unwrap();
    let helper = app.data.native.relocations.iter().position(|r| matches!(r.target, NativeReference::RuntimeHelper(_))).unwrap();
    let mut bad = app.clone();
    bad.data.native.relocations[constant].target = NativeReference::Constant(u32::MAX);
    assert_error(&bad, "invalid native constant index");
    assert!(Package::decode(&bad.encode()).unwrap_err().contains("invalid native constant index"));

    let mut bad = app.clone();
    bad.data.native.constants[0] = NativeConstant::ClosedFunction { entry: u32::MAX };
    assert_error(&bad, "invalid code offset");

    let mut bad = app.clone();
    let site = bad.data.native.relocations[constant].offset as usize;
    bad.native_code[site - 2] = 0x8b; // RIP-relative MOV is not a constant address.
    assert_error(&bad, "invalid x86-64 constant relocation instruction");

    let mut bad = app.clone();
    bad.data.native.relocations[helper].target = NativeReference::RuntimeHelper(u8::MAX);
    assert_error(&bad, "unknown native runtime helper");

    let mut bad = app.clone();
    let site = bad.data.native.relocations[helper].offset as usize;
    bad.native_code[site - 1] = 0x90;
    assert_error(&bad, "expected call zero rel32");
    let mut bad = app.clone();
    bad.native_code[site] = 1;
    assert_error(&bad, "expected call zero rel32");

    let mut bad = app.clone();
    bad.data.native.relocations.insert(constant, bad.data.native.relocations[constant]);
    assert_error(&bad, "overlapping or unordered relocations");
}

fn execute(image: &Path, expected_exit: i32, expected: &[u8]) {
    execute_with_args(image, expected_exit, expected, &[]);
}

fn execute_with_args(image: &Path, expected_exit: i32, expected: &[u8], args: &[&str]) {
    execute_for_machine(image, 62, expected_exit, expected, args);
}

fn can_execute_x86() -> bool {
    cfg!(all(target_os = "linux", target_arch = "x86_64"))
        || std::env::var_os("FLISP_UNICORN_PYTHON").is_some()
}

fn execute_for_machine(image: &Path, machine: u16, expected_exit: i32, expected: &[u8], args: &[&str]) {
    if let Some(result) = observe_for_machine(image, machine, expected_exit, args) {
        assert_eq!(result.stdout, expected);
    }
}

fn observe_for_machine(image: &Path, machine: u16, expected_exit: i32, args: &[&str]) -> Option<Output> {
    let native = cfg!(all(target_os = "linux", target_arch = "x86_64")) && machine == 62
        || cfg!(all(target_os = "linux", target_arch = "aarch64")) && machine == 183;
    if native {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            fs::set_permissions(image, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let result = Command::new(image).current_dir(image.parent().unwrap()).args(args).output().unwrap();
        assert_eq!(result.status.code(), Some(expected_exit), "{}", String::from_utf8_lossy(&result.stderr));
        return Some(result);
    }
    let python = std::env::var_os("FLISP_UNICORN_PYTHON")?;
    let script = r#"
import errno, os, stat, struct, sys
from pathlib import Path
from unicorn import Uc, UC_ARCH_ARM64, UC_ARCH_X86, UC_MODE_ARM, UC_MODE_64, UC_HOOK_INSN, UC_HOOK_INTR
from unicorn.arm64_const import UC_ARM64_REG_SP, UC_ARM64_REG_X0, UC_ARM64_REG_X8
from unicorn.x86_const import *

image = Path(sys.argv[1]).resolve()
elf = image.read_bytes()
entry, phoff = struct.unpack_from('<QQ', elf, 24)
size, count = struct.unpack_from('<HH', elf, 54)
machine, = struct.unpack_from('<H', elf, 18)
uc = Uc(UC_ARCH_X86, UC_MODE_64) if machine == 62 else Uc(UC_ARCH_ARM64, UC_MODE_ARM)
for index in range(count):
    kind, flags, offset, addr, _, filesz, memsz, _ = struct.unpack_from('<IIQQQQQQ', elf, phoff + index * size)
    if kind == 1 and memsz:
        perms = ((flags & 4) >> 2) | (flags & 2) | ((flags & 1) << 2)
        uc.mem_map(addr, (memsz + 4095) & ~4095, perms)
        if filesz:
            uc.mem_write(addr, elf[offset:offset + filesz])
stack, heap = 0x10000000, 0x20000000
uc.mem_map(stack, 0x10000)
sp = stack + 0xff00
uc.reg_write(UC_X86_REG_RSP if machine == 62 else UC_ARM64_REG_SP, sp)
uc.mem_write(sp, struct.pack('<Q', 1 + int(sys.argv[3])))
status = None
files = {}
next_fd = 3
opened = set()

def result(value):
    uc.reg_write(UC_X86_REG_RAX, value & ((1 << 64) - 1))

def fixture(addr):
    name = bytearray()
    while byte := uc.mem_read(addr, 1)[0]:
        name.append(byte)
        addr += 1
    path = (image.parent / os.fsdecode(bytes(name))).resolve()
    assert path.is_relative_to(image.parent), path
    return path

def syscall(uc, _):
    global status, heap, next_fd
    nr = uc.reg_read(UC_X86_REG_RAX)
    a, b, c = [uc.reg_read(reg) for reg in (UC_X86_REG_RDI, UC_X86_REG_RSI, UC_X86_REG_RDX)]
    if nr == 9:
        uc.mem_map(heap, (b + 4095) & ~4095)
        uc.reg_write(UC_X86_REG_RAX, heap)
        heap += (b + 4095) & ~4095
    elif nr == 25:
        assert uc.reg_read(UC_X86_REG_R10) == 1 and c >= b
        uc.mem_map(heap, c)
        uc.mem_write(heap, bytes(uc.mem_read(a, b)))
        uc.mem_unmap(a, b)
        result(heap)
        heap += c
    elif nr == 11:
        uc.mem_unmap(a, b)
        result(0)
    elif nr == 257:
        assert (a & 0xffffffff) == 0xffffff9c
        # These are Linux flags and mode, regardless of the emulator host.
        assert c in (0, 0x241)
        if c:
            assert uc.reg_read(UC_X86_REG_R10) == 0o644
        path = fixture(b)
        key = (path, c)
        if key not in opened:
            opened.add(key)
            result(-errno.EINTR)
            return
        try:
            stream = path.open('wb' if c else 'rb', buffering=0)
        except OSError as error:
            result(-error.errno)
            return
        files[next_fd] = (stream, None)
        result(next_fd)
        next_fd += 1
    elif nr == 5:
        stream, _ = files[a]
        if Path(stream.name).name == 'bytes.bin':
            # Exercise accumulation without a size hint as well as the regular-file path.
            result(-errno.ENOSYS)
        else:
            info = os.fstat(stream.fileno())
            data = bytearray(144)
            struct.pack_into('<I', data, 24, stat.S_IFREG)
            hint = 5000 if Path(stream.name).name == 'remap.bin' else info.st_size
            struct.pack_into('<q', data, 48, hint)
            uc.mem_write(b, bytes(data))
            result(0)
    elif nr == 0:
        stream, interrupted = files[a]
        if interrupted is None:
            files[a] = (stream, True)
            result(-errno.EINTR)
            return
        if interrupted:
            files[a] = (stream, False)
            # Deliberately split the first UTF-8 scalar across reads.
            c = min(c, 17)
        data = stream.read(c)
        if data:
            uc.mem_write(b, data)
        result(len(data))
    elif nr == 3:
        stream, _ = files.pop(a)
        stream.close()
        # Linux releases the descriptor even when close reports an error.
        close_error = {
            'write-error.out': errno.EIO,
            'close-interrupted.out': errno.EINTR,
        }.get(Path(stream.name).name, 0)
        result(-close_error)
    elif nr == 1:
        if a in (1, 2):
            (sys.stdout if a == 1 else sys.stderr).buffer.write(uc.mem_read(b, c))
            result(c)
            return
        stream, interrupted = files[a]
        if interrupted is None:
            files[a] = (stream, True)
            result(-errno.EINTR)
            return
        name = Path(stream.name).name
        if name == 'zero-progress.out':
            result(0)
            return
        if name == 'write-error.out':
            if stream.tell():
                result(-errno.ENOSPC)
                return
            c = min(c, 3)
        elif c > 1:
            # Permit progress, but not completion in one syscall.
            c = min(c // 2, 4093)
        result(stream.write(uc.mem_read(b, c)) if c else 0)
    elif nr == 231:
        status = a
        uc.emu_stop()
    else:
        raise AssertionError(f'unexpected syscall {nr}')

def arm_exit(uc, intr, _):
    global status
    assert intr == 2 and uc.reg_read(UC_ARM64_REG_X8) == 94
    status = uc.reg_read(UC_ARM64_REG_X0)
    uc.emu_stop()

if machine == 62:
    uc.hook_add(UC_HOOK_INSN, syscall, None, 1, 0, UC_X86_INS_SYSCALL)
else:
    uc.hook_add(UC_HOOK_INTR, arm_exit)
uc.emu_start(entry, 0, count=20_000_000)
assert status == int(sys.argv[2]), status
assert not files, 'file descriptor leaked'
"#;
    Some(success(Command::new(python).args(["-c", script]).arg(image)
        .args([expected_exit.to_string(), args.len().to_string()]).output().unwrap()))
}
