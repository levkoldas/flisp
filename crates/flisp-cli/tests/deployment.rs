use flisp_codegen::verify_elf64;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("flisp-deployment-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create {}: {e}", path.display()),
            }
        }
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_flisp"))
}

fn success(output: Output) -> Output {
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    output
}

fn static_build(root: &Path, file: &str, target: &str, output: &str) -> Output {
    cli().current_dir(root)
        .args(["build", file, "--target", target, "-o", output])
        .output().unwrap()
}

#[test]
fn artifact_command_options_are_validated_before_reading_or_publishing() {
    let tmp = TempDir::new();
    let run = |args: &[&str]| cli().current_dir(&tmp.0).args(args).output().unwrap();
    for (args, expected) in [
        (&["build", "missing.fl", "-o", "--target", "wasm32"][..], "`-o` requires a value"),
        (&["build", "missing.fl", "--target", "wasm32", "--target", "host"], "`--target` may only be given once"),
        (&["build", "missing.fl", "--pkg"], "unknown build option `--pkg`"),
        (&["compile", "missing.fl", "--emit", "elf"], "use build for an executable"),
        (&["compile", "missing.fl", "-I"], "`-I` requires a value"),
        (&["test", "missing.fl", "--target"][..], "`--target` requires a value"),
        (&["test", "missing.fl", "--target", "wasm32", "--target", "host"], "`--target` may only be given once"),
        (&["compile", "missing.fl", "extra.fl"], "requires exactly one input file"),
        (&["link", "missing.flpkg", "--entry"], "`--entry` requires a value"),
        (&["link", "--target", "wasm32"], "requires at least one package"),
        (&["inspect", "missing.fl", "--calss"], "unknown inspect option `--calss`"),
    ] {
        let output = run(args);
        assert!(!output.status.success(), "{args:?}");
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected), "{args:?}: {output:?}");
    }
    let src = "(module app (defn main () I64 42))";
    fs::write(tmp.0.join("-app.fl"), src).unwrap();
    success(run(&["build", "-o", "app.wasm", "--target", "wasm32", "--", "-app.fl"]));
    let image = fs::read(tmp.0.join("app.wasm")).unwrap();
    let invalid = run(&["build", "-o", "app.wasm", "--target", "wasm32", "--typo", "--", "-app.fl"]);
    assert!(!invalid.status.success());
    assert_eq!(fs::read(tmp.0.join("app.wasm")).unwrap(), image);
    let output = run(&["inspect", "app.wasm", "--roots"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("not available for executable images"));
    let report = success(run(&["inspect", "--target", "wasm32", "--", "-app.fl"]));
    assert!(String::from_utf8_lossy(&report.stdout).contains("Types, Effects"));
}

#[test]
fn package_publication_preserves_existing_object_if_the_interface_cannot_be_staged() {
    let tmp = TempDir::new();
    let run = |args: &[&str]| cli().current_dir(&tmp.0).args(args).output().unwrap();
    let input = tmp.0.join("app.fl");
    let object = tmp.0.join("app.flpkg");
    let interface = tmp.0.join("app.fli");
    let args = ["compile", "--target", "wasm32", "app.fl"];
    fs::write(&input, "(defn main () I64 42)").unwrap();
    success(run(&args));
    let original = fs::read(&object).unwrap();
    fs::remove_file(&interface).unwrap();
    fs::create_dir(&interface).unwrap();
    fs::write(&input, "(defn main () I64 73)").unwrap();
    let rejected = run(&args);
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("app.fli` is not a regular file"), "{rejected:?}");
    assert_eq!(fs::read(&object).unwrap(), original);
    assert!(fs::read_dir(&tmp.0).unwrap().all(|entry| !entry.unwrap().file_name().to_string_lossy().ends_with(".tmp")));
    fs::remove_dir(&interface).unwrap();
    success(run(&args));
    assert_ne!(fs::read(&object).unwrap(), original);
    success(run(&["link", "app.flpkg", "-o", "app.wasm"]));
    let output = run(&["inspect", "app.fli", "--target", "wasm32"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("not available for compiler interfaces"));
}

#[test]
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn bundle_runs_native_runtime_without_sources_or_search_paths() {
    let tmp = TempDir::new();
    let source = tmp.0.join("sources");
    let deploy = tmp.0.join("deployed");
    fs::create_dir(&source).unwrap();
    fs::create_dir(&deploy).unwrap();
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    fs::write(source.join("stamp.txt"), "embedded").unwrap();
    fs::write(source.join("helper.fl"), r#"
        (module helper
          (import std::string)
          (export stamp)
          (defmacro read-stamp ()
            (datum->syntax (syntax marker) (compile-time-read-file "stamp.txt")))
          (defn stamp () String (string-repeat (read-stamp) 2)))
    "#).unwrap();
    const BIG_LITERAL: &str = "100000000000000000000000n";
    fs::write(source.join("program.fl"), format!(r#"
        (module program
          (import helper)
          (record (Input T) (value T))
          (def eval-op (vau (expr) env Any (eval expr env)))
          (def other-op (vau (expr) env Any (box 999)))
          (defn select-array ((n I64)) Any
            (if (= n 3) (box (make-array (Array I64 2) 2)) (box (make-array (Array I64 2) 1))))
          (defn main () Unit
            (let* ((base (as-i64 (args-count)))
                   (seed (expect (Array I64 2) (select-array base)))
                   (op (if (= base 3) eval-op other-op))
                   (wrapped (make-Input (make-Input base)))
                   (n (expect I64 (operate op (capture-environment base seed wrapped)
                                (+ (Input-value (expect (Input I64) (box (Input-value wrapped)))) (array-ref seed 0)))))
                   (answer (with-task-scope (scope)
                             (await (scope-spawn scope (fn () (+ n 2))))))
                   (big (big* {BIG_LITERAL} (i64->bigint answer)))
                   (client (tcp-connect (args-get 1))))
              (tcp-write client "P")
              (println (tcp-read client 1))
              (handle-close! client)
              (println (stamp))
              (println (bigint->string big)))))
    "#)).unwrap();
    let executable = deploy.join(format!("program{}", std::env::consts::EXE_SUFFIX));
    let duplicate = deploy.join(format!("duplicate{}", std::env::consts::EXE_SUFFIX));
    for out in [&executable, &duplicate] {
        success(cli().current_dir(&source)
            .args(["bundle", "program.fl", "-I"]).arg(&stdlib)
            .arg("-o").arg(out)
            .output().unwrap());
    }
    let mut corrupt = fs::read(&duplicate).unwrap();
    assert!(fs::read(&executable).unwrap() == corrupt, "same graph must yield identical bundles");
    let footer = corrupt.len() - 52;
    let size = u32::from_le_bytes(corrupt[footer..footer + 4].try_into().unwrap()) as usize;
    let start = footer - size;
    assert!(!corrupt[start..footer].windows(BIG_LITERAL.len()).any(|s| s == BIG_LITERAL.as_bytes()),
        "bundle payload must not embed the original source");
    let image = &mut corrupt[start..footer];
    let version: [u8; 4] = image[4..8].try_into().unwrap();
    for stale in 2u32..=10 {
        image[4..8].copy_from_slice(&stale.to_le_bytes());
        assert!(matches!(flisp_runtime::NativeProgram::decode(image),
            Err(error) if error.contains(&format!("unsupported native image format version {stale}"))));
    }
    image[4..8].copy_from_slice(&version);
    corrupt[start + size / 2] ^= 1;
    fs::write(&duplicate, corrupt).unwrap();
    fs::remove_dir_all(&source).unwrap();

    // The listener owns an OS-assigned port throughout the test, so parallel tests cannot steal it.
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let address = listener.local_addr().unwrap().to_string();
    listener.set_nonblocking(true).unwrap();
    let server = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(3);
        let mut stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(5));
                }
                Err(e) => panic!("accept bundled program: {e}"),
            }
        };
        // Winsock can inherit the listener's nonblocking mode on accept.
        stream.set_nonblocking(false).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        let mut request = [0];
        stream.read_exact(&mut request).unwrap();
        stream.write_all(b"Q").unwrap();
        request
    });
    let result = success(Command::new(&executable).current_dir(&deploy)
        .env_remove("FLISP_PATH").env_remove("PATH")
        .args([address.as_str(), "--help"])
        .output().unwrap());
    assert_eq!(server.join().unwrap(), *b"P");
    assert_eq!(String::from_utf8(result.stdout).unwrap(), "Q\nembeddedembedded\n700000000000000000000000\n");

    let bad = Command::new(&duplicate).current_dir(&deploy).output().unwrap();
    assert!(!bad.status.success());
    let stderr = String::from_utf8_lossy(&bad.stderr);
    assert!(stderr.contains("invalid Flisp bundle: payload checksum mismatch"), "{stderr}");
}

#[test]
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn hosted_file_reads_validate_text_and_preserve_binary_and_slice_bytes() {
    let tmp = TempDir::new();
    let bytes = (0..65_547).map(|i| (i * 73) as u8).collect::<Vec<_>>();
    fs::write(tmp.0.join("input.bin"), &bytes).unwrap();
    fs::write(tmp.0.join("text.txt"), "🦀\0λ").unwrap();
    fs::write(tmp.0.join("io.fl"), r#"
        (defn main () Unit
          (let* ((bytes (file-read-bytes "input.bin"))
                 (view (subslice (buffer->read-slice bytes) 62900 65547)))
            (file-write-bytes "view.bin" view)
            (file-write-bytes "middle.bin" (subslice (buffer->read-slice bytes) 111usize 127usize))
            (file-write-bytes "nested.bin" (subslice view 1usize 12usize))
            (file-write-bytes "snapshot.bin" (freeze-buffer bytes))
            (file-write-bytes "array.bin" (make-array (Array U8 3) 255u8))
            (if (and (string=? (file-read "text.txt") "🦀\0λ")
                     (try (begin (file-read "input.bin") #f) (catch (error String) #t)))
                ()
                (raise "UTF-8 validation or preservation failed"))))
    "#).unwrap();
    for flags in [&[][..], &["-O0"][..]] {
        success(cli().current_dir(&tmp.0).args(["run", "io.fl", "--stress-gc"]).args(flags).output().unwrap());
        assert_eq!(fs::read(tmp.0.join("view.bin")).unwrap(), &bytes[62900..]);
        assert_eq!(fs::read(tmp.0.join("middle.bin")).unwrap(), &bytes[111..127]);
        assert_eq!(fs::read(tmp.0.join("nested.bin")).unwrap(), &bytes[62901..62912]);
        assert_eq!(fs::read(tmp.0.join("snapshot.bin")).unwrap(), bytes);
        assert_eq!(fs::read(tmp.0.join("array.bin")).unwrap(), [255; 3]);
    }
}

#[test]
fn packed_file_io_rejects_bad_native_signatures_before_execution() {
    let tmp = TempDir::new();
    for (arg, diagnostic) in [
        ("(file-read)", "expected 1 arguments"),
        ("(file-read-bytes 42)", "String"),
        ("(file-write \"out\" 42)", "String"),
        ("(file-write-bytes \"out\")", "expected 2 arguments"),
        ("(file-write-bytes \"out\" 42)", "requires packed U8 data"),
        ("(file-write-bytes \"out\" (make-array (Array U16 1) 65535u16))", "U8"),
    ] {
        fs::write(tmp.0.join("bad.fl"), format!("(defn main () (begin {arg} ()))")).unwrap();
        let output = cli().current_dir(&tmp.0).args(["inspect", "bad.fl"]).output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!output.status.success() && stderr.contains(diagnostic), "{arg}: {stderr}");
        assert!(!tmp.0.join("out").exists());
    }
}

#[test]
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn rooted_string_copies_keep_utf8_and_do_not_alias_mutable_bytes() {
    let tmp = TempDir::new();
    let bytes = b"\xce\xbb\0\xf0\x9f\xa6\x80\xc0\xaf\xe2\x82";
    fs::write(tmp.0.join("input.bin"), bytes).unwrap();
    fs::write(tmp.0.join("text.fl"), r#"
        (defn main () Unit
          (let* ((source (file-read-bytes "input.bin"))
                 (snapshot (freeze-buffer source))
                 (mutable (subslice (buffer->slice source) 0 7))
                 (readonly (subslice (buffer->read-slice source) 2 7))
                 (a (bytes->string mutable))
                 (b (bytes->string readonly))
                 (c (bytes->string snapshot))
                 (d (bytes->string source))
                 (e (string-concat (string-slice a 0usize 2usize) b))
                 (copy (string->bytes e)))
            (buffer-set! source 0 0u8)
            (buffer-set! copy 2 64u8)
            (println a)
            (println c)
            (println d)
            (println e)
            (println (bytes->string copy))
            (if (try (begin (string-slice e 1usize 2usize) #f) (catch (error String) #t))
                ()
                (raise "sliced inside a UTF-8 code point"))))
    "#).unwrap();
    let lossy = String::from_utf8_lossy(bytes);
    let expected = format!("λ\0🦀\n{lossy}\n{lossy}\nλ\0🦀\nλ@🦀\n");
    for flags in [&[][..], &["-O0"][..]] {
        let result = success(cli().current_dir(&tmp.0)
            .args(["run", "text.fl", "--stress-gc"]).args(flags).output().unwrap());
        assert_eq!(result.stdout, expected.as_bytes());
    }
}

#[test]
fn static_build_supports_reflection_tcp_and_concurrency_across_targets() {
    let tmp = TempDir::new();
    for (idx, code) in [
        r#"(def op (vau (expr) env Any (eval expr env)))
           (def skip (vau (expr) env Any (box 0)))
           (defn main () I64
             (expect I64 (operate (if (> (args-count) 0) op skip) (capture-environment) 42)))"#,
        "(defn main () Unit (handle-close! (tcp-listen \"127.0.0.1:0\")))",
        "(defn main () I64 (await (spawn-task (fn () 1))))",
        "(defn main () I64 (with-task-scope (scope) 0))",
    ]
    .into_iter()
    .enumerate()
    {
        let src = format!("app{idx}.fl");
        let elf = format!("app{idx}.elf");
        fs::write(tmp.0.join(&src), code).unwrap();
        success(static_build(&tmp.0, &src, "x86_64-linux", &elf));
        assert!(tmp.0.join(&elf).exists());
    }
}

#[test]
fn static_targets_cross_build_supported_program() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("app.fl"), r#"
        (defn unused-host-code () BigInt 100000000000000000000000n)
        (defn main () I64
          (loop ((i 0) (sum 0))
            (if (< i 3) (recur (+ i 1) (+ sum i)) sum)))
    "#).unwrap();
    for (arch, machine) in [("x86_64-linux", 62), ("aarch64-linux", 183)] {
        let path = format!("{arch}.elf");
        success(static_build(&tmp.0, "app.fl", arch, &path));
        let info = verify_elf64(&fs::read(tmp.0.join(&path)).unwrap()).unwrap();
        assert_eq!(info.machine, machine);
        let report = success(cli().current_dir(&tmp.0).args(["inspect", &path]).output().unwrap());
        let report = String::from_utf8(report.stdout).unwrap();
        let target = if machine == 62 { "x86_64-unknown-linux-gnu" } else { "aarch64-unknown-linux-gnu" };
        assert!(report.contains("Executable: ELF64") && report.contains(target), "{report}");
        assert!(report.contains(&format!("Entry address: 0x{:x}", info.entry_vaddr)), "{report}");
        if cfg!(target_os = "linux") && ((machine == 62 && cfg!(target_arch = "x86_64"))
            || (machine == 183 && cfg!(target_arch = "aarch64"))) {
            let status = Command::new(tmp.0.join(path)).status().unwrap();
            assert_eq!(status.code(), Some(3));
        }
    }
    let exe = tmp.0.join("windows.exe");
    success(static_build(&tmp.0, "app.fl", "x86_64-windows", "windows.exe"));
    let bytes = fs::read(&exe).unwrap();
    assert_eq!(&bytes[..2], b"MZ");
    let pe = u32::from_le_bytes(bytes[60..64].try_into().unwrap()) as usize;
    assert_eq!(&bytes[pe..pe + 6], b"PE\0\0\x64\x86");
    let report = success(cli().current_dir(&tmp.0).args(["inspect", "windows.exe"]).output().unwrap());
    let report = String::from_utf8(report.stdout).unwrap();
    assert!(report.contains("Executable: PE32+") && report.contains(".text"), "{report}");
    let mut bad_pe = bytes;
    bad_pe[pe + 40..pe + 44].copy_from_slice(&u32::MAX.to_le_bytes());
    fs::write(tmp.0.join("broken.exe"), bad_pe).unwrap();
    let bad = cli().current_dir(&tmp.0).args(["inspect", "broken.exe"]).output().unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("entry point is not mapped executable code"));
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        assert_eq!(Command::new(&exe).status().unwrap().code(), Some(3));
    }
    // Managed standalone PE32+ now supports strings, I/O, records, closures, exceptions, and env/clock/entropy.
    fs::write(tmp.0.join("managed.fl"), r#"
        (record Pair (a String) (b I64))
        (defn main () Unit
          (let ((p (make-Pair "hello-" 42)))
            (println (string-concat (Pair-a p) "win64"))
            (println (Pair-b p))))
    "#).unwrap();
    let managed_exe = tmp.0.join("managed.exe");
    success(static_build(&tmp.0, "managed.fl", "x86_64-windows", "managed.exe"));
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        let out = success(Command::new(&managed_exe).output().unwrap());
        assert_eq!(String::from_utf8(out.stdout).unwrap(), "hello-win64\n42\n");
    }
    fs::write(tmp.0.join("tcp_ok.fl"), "(defn main () Unit (handle-close! (tcp-listen \"127.0.0.1:0\")))").unwrap();
    success(static_build(&tmp.0, "tcp_ok.fl", "x86_64-windows", "tcp_ok.exe"));
    assert!(tmp.0.join("tcp_ok.exe").exists());
}

#[test]
fn standalone_windows_pe_supports_managed_runtime_io_exceptions_callcc_and_linking() {
    let tmp = TempDir::new();
    // 1. Standalone executable exercising files, env, argv, clocks, entropy, buffers, closures, try/raise, and call/cc.
    fs::write(tmp.0.join("full.fl"), r#"
        (defn main () I64
          (let ((path (args-get 1))
                (v (env-get "FLISP_WIN_RT_TEST"))
                (t0 (clock-monotonic-ns))
                (w0 (clock-wall-ns))
                (r0 (entropy-u64)))
            (file-write path (string-concat "env=" v))
            (let ((got (file-read path))
                  (exists1 (file-exists? path))
                  (isfile1 (is-file? path)))
              (file-delete! path)
              (let ((exists2 (file-exists? path))
                    (caught (try
                              (begin (raise "boom") "no")
                              (catch (e String) (string-concat "caught:" e))))
                    (cc (with-delimiter
                          (+ 10 (call/cc (fn ((k (Continuation I64))) I64 (k 32)))))))
                (if (and (string=? got "env=ok")
                         exists1 isfile1 (not exists2)
                         (string=? caught "caught:boom")
                         (= cc 42)
                         (> t0 0) (> w0 0) (or (!= r0 0) (= r0 0)))
                    0 9)))))
    "#).unwrap();
    let full_exe = tmp.0.join("full.exe");
    success(static_build(&tmp.0, "full.fl", "x86_64-windows", "full.exe"));
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        let probe = tmp.0.join("probe.txt");
        let out = Command::new(&full_exe)
            .arg(&probe)
            .env("FLISP_WIN_RT_TEST", "ok")
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    }

    // 2. Multi-package managed Windows `.flpkg` linking with strings and closed-function constants under ASLR.
    fs::write(tmp.0.join("lib.fl"), r#"
        (module lib)
        (export greeting make-adder)
        (defn greeting ((name String)) String (string-concat "hi " name))
        (defn add-one ((x I64)) I64 (+ x 1))
        (defn make-adder () (-> (I64) I64) add-one)
    "#).unwrap();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app)
        (import lib (greeting make-adder))
        (export main)
        (defn main () I64
          (let ((f (make-adder)))
            (println (greeting "pe"))
            (f 41)))
    "#).unwrap();
    success(cli().current_dir(&tmp.0).args(["compile", "lib.fl", "--emit", "pkg", "--target", "x86_64-windows", "-o", "lib.flpkg"]).output().unwrap());
    success(cli().current_dir(&tmp.0).args(["compile", "app.fl", "--emit", "pkg", "--target", "x86_64-windows", "-I", ".", "-o", "app.flpkg"]).output().unwrap());
    success(cli().current_dir(&tmp.0).args(["link", "lib.flpkg", "app.flpkg", "--target", "x86_64-windows", "--entry", "app::main", "-o", "linked.exe"]).output().unwrap());
    if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
        let out = Command::new(tmp.0.join("linked.exe")).output().unwrap();
        assert_eq!(
            out.status.code(),
            Some(42),
            "stdout: {:?}, stderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert_eq!(String::from_utf8(out.stdout).unwrap(), "hi pe\n");
    }
}

#[test]
fn immix_gc_reclaims_small_and_large_allocations_across_native_targets() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("gc_stress.fl"), r#"
        (record Node (a I64) (b I64) (c I64) (d I64) (e I64) (f I64) (g I64) (h I64))
        (defn alloc-garbage ((n I64)) I64
          (loop ((i 0) (acc 0))
            (if (< i n)
                (let ((node (make-Node i (+ i 1) (+ i 2) (+ i 3) (+ i 4) (+ i 5) (+ i 6) (+ i 7))))
                  (recur (+ i 1) (+ acc (Node-a node))))
                acc)))
        (defn alloc-large-garbage ((n I64)) I64
          (loop ((i 0) (acc 0))
            (if (< i n)
                (let ((b (make-buffer 65536usize 0u8)))
                  (buffer-set! b 0usize (as-u8 (rem i 251)))
                  (recur (+ i 1) (+ acc (as-i64 (buffer-ref b 0usize)))))
                acc)))
        (defn main () I64
          (let* ((survivor (make-Node 10 20 30 40 50 60 70 80))
                 (s-keep (string-concat "alive-" "immix"))
                 (buf-keep (make-buffer 64usize 0u8))
                 (sl-keep (buffer->read-slice buf-keep)))
            (buffer-set! buf-keep 7usize 99u8)
            ;; > 80 MiB small + > 6 MiB large inside 48 MiB Immix space
            (let ((sum1 (alloc-garbage 1000000))
                  (sum2 (alloc-large-garbage 100)))
              (gc-collect!)
              (let ((live (gc-live-bytes))
                    (env-ok (not (env-has? "FLISP_IMMIX_NONEXISTENT_VAR_999"))))
                (if (and (= (Node-a survivor) 10)
                         (= (Node-h survivor) 80)
                         (string=? s-keep "alive-immix")
                         (= (as-i64 (ref sl-keep 7usize)) 99)
                         (> sum1 0) (> sum2 0)
                         (< live 1048576)
                         env-ok)
                    0 7)))))
    "#).unwrap();
    for (target, out_name) in [
        ("x86_64-windows", "gc_stress.exe"),
        ("x86_64-linux", "gc_stress_x64.elf"),
        ("aarch64-linux", "gc_stress_arm64.elf"),
    ] {
        success(static_build(&tmp.0, "gc_stress.fl", target, out_name));
        let bytes = fs::read(tmp.0.join(out_name)).unwrap();
        if target == "x86_64-windows" {
            assert_eq!(&bytes[..2], b"MZ");
            if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
                let out = Command::new(tmp.0.join(out_name)).output().unwrap();
                assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
            }
        } else {
            let info = verify_elf64(&bytes).unwrap();
            assert_eq!(info.machine, if target == "x86_64-linux" { 62 } else { 183 });
        }
    }
}

#[test]
fn standalone_scalar_targets_agree_on_narrow_and_ieee_arithmetic() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("scalar.fl"), r#"
        (defn shuffle ((n I64) (base I64)) I64
          (loop ((i 0) (left 5) (right 9) (sum 0))
            (if (< i n)
                (recur (+ i 1) right left (+ sum (+ left base)))
                (+ sum (- left right)))))
        (defn check ((x I8) (y U16) (z F32)) I64
          (if (and (= (+ x 1) -128) (= (bit-not y) 65534) (!= z z)
                   (= (shuffle (as-i64 (- 4u16 y)) (as-i64 (+ y 9))) 53))
              42 7))
        (defn main () I64 (check 127i8 1u16 (/ 0.0f32 0.0f32)))
    "#).unwrap();
    for (target, extension) in [("x86_64-windows", "exe"), ("aarch64-linux", "elf")] {
        for flags in [&[][..], &["-O0"][..]] {
            let out = format!("scalar.{extension}");
            success(cli().current_dir(&tmp.0)
                .args(["build", "scalar.fl", "--target", target, "-o", &out]).args(flags).output().unwrap());
            let image = tmp.0.join(&out);
            let can_execute = (extension == "exe" && cfg!(all(target_os = "windows", target_arch = "x86_64")))
                || (extension == "elf" && cfg!(all(target_os = "linux", target_arch = "aarch64")));
            if can_execute {
                assert_eq!(Command::new(image).status().unwrap().code(), Some(42));
            }
        }
    }
}

#[test]
fn native_loop_edges_preserve_wide_rotations_and_fanout_through_spills() {
    let tmp = TempDir::new();
    let width = 71;
    let count = 7;
    let mut source = String::new();
    use std::fmt::Write as _;
    source.push_str("(defn rotate ((n I64)) I64 (loop ((i 0) (extra 0)");
    for i in 0..width {
        write!(source, " (v{i} {})", i + 1).unwrap();
    }
    source.push_str(") (if (< i n) (recur (+ i 1) v0");
    for i in 0..width {
        write!(source, " v{}", (i + 1) % width).unwrap();
    }
    source.push_str(") ");
    let sum = (0..width).fold("(* extra 97)".to_string(), |tail, i| {
        format!("(+ (* v{i} {}) {tail})", i + 1)
    });
    let expected = 97 * count + (0..width).map(|i| ((i + count) % width + 1) * (i + 1)).sum::<usize>();
    write!(source, "{sum}))) (defn main () I64 (if (= (rotate {count}) {expected}) 42 1))").unwrap();
    fs::write(tmp.0.join("rotate.fl"), source).unwrap();

    for (triple, image, execute) in [
        ("x86_64-windows", "rotate.exe", cfg!(all(windows, target_arch = "x86_64"))),
        ("x86_64-linux", "rotate-x64.elf", cfg!(all(target_os = "linux", target_arch = "x86_64"))),
        ("aarch64-linux", "rotate-arm.elf", cfg!(all(target_os = "linux", target_arch = "aarch64"))),
    ] {
        for flags in [&[][..], &["-O0"][..]] {
            success(cli().current_dir(&tmp.0)
                .args(["build", "rotate.fl", "--target", triple, "-o", image])
                .args(flags).output().unwrap());
            if execute {
                assert_eq!(Command::new(tmp.0.join(image)).status().unwrap().code(), Some(42), "{triple} {flags:?}");
            }
        }
    }
}

#[cfg(any(all(windows, target_arch = "x86_64"), all(target_os = "linux", any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[test]
fn build_and_link_produce_native_host_artifacts_by_default() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("app.fl"), "(defn main () I64 42)").unwrap();
    for args in [&["build", "app.fl"][..], &["compile", "app.fl"][..], &["link", "app.flpkg"][..]] {
        success(cli().current_dir(&tmp.0).args(args).output().unwrap());
    }
    let suffix = if cfg!(windows) { "exe" } else { "elf" };
    for name in ["app", "a"] {
        let executable = tmp.0.join(format!("{name}.{suffix}"));
        assert_eq!(Command::new(executable).status().unwrap().code(), Some(42));
    }
}

#[test]
fn nested_imports_initialize_in_textual_order() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("first.fl"), "(module first (def init-first Unit (println \"first\")))").unwrap();
    fs::write(tmp.0.join("second.fl"), "(module second (def init-second Unit (println \"second\")))").unwrap();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app
          (begin (begin (import first)))
          (import second)
          (defn main () Unit (println "main")))
    "#).unwrap();
    for optimization in [None, Some("-O0")] {
        let output = success(cli().current_dir(&tmp.0).args(["run", "app.fl"])
            .args(optimization).output().unwrap());
        assert_eq!(output.stdout, b"first\nsecond\nmain\n");
    }
}

#[test]
fn macro_generated_top_level_begins_splice_before_the_remaining_forms() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app
          (defmacro splice (a b) (quasisyntax (begin (unsyntax a) (unsyntax b))))
          (splice (def first Unit (println "first"))
                  (splice (defn later () Unit (println "main"))
                          (def second Unit (println "second"))))
          (def third Unit (println "third"))
          (defn main () Unit (later)))
    "#).unwrap();
    for optimization in [None, Some("-O0")] {
        let output = success(cli().current_dir(&tmp.0).args(["run", "app.fl"])
            .args(optimization).output().unwrap());
        assert_eq!(output.stdout, b"first\nsecond\nthird\nmain\n");
    }
}

#[test]
fn independent_objects_link_qualified_calls_and_require_compatible_signatures() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app (import lib) (export twice)
          (defn twice ((n I64)) I64 (+ (scale n) n))
          (defn main () I64 (if (= (twice 14) 42) (scale 21) 7)))
    "#).unwrap();
    let compile = |source: &str, target: &str, output: &str| {
        success(cli().current_dir(&tmp.0).args(["compile", source, "--target", target, "-o", output]).output().unwrap());
        flisp_ir::Package::decode(&fs::read(tmp.0.join(output)).unwrap()).unwrap()
    };
    let library = |factor| format!(
        "(module math::lib (export scale) (defn scale ((n I64)) I64 (* {factor} n)))"
    );
    fs::write(tmp.0.join("lib.fl"), library(2)).unwrap();
    let first = compile("app.fl", "x86_64-linux", "app.flpkg");
    let exported = first.exports.iter().find(|e| e.name == "twice").unwrap();
    assert!(exported.type_sig.starts_with("(Fn (I64) I64"), "{}", exported.type_sig);
    assert!(!first.exports.iter().any(|e| e.name == "scale"));
    let linked = cli().current_dir(&tmp.0)
        .args(["link", "app.flpkg", "--entry", "app::twice", "-o", "invalid.elf"]).output().unwrap();
    let err = String::from_utf8_lossy(&linked.stderr);
    assert!(!linked.status.success() && err.contains("must take no arguments"), "{err}");
    assert!(!tmp.0.join("invalid.elf").exists());
    let linked = cli().current_dir(&tmp.0).args(["inspect", "app.flpkg"]).output().unwrap();
    let objects = String::from_utf8(success(linked).stdout).unwrap();
    assert!(objects.contains("math::lib::scale"), "{objects}");
    for (target, machine, extension) in [("x86_64-windows", 0, "exe"), ("x86_64-linux", 62, "elf"), ("aarch64-linux", 183, "elf")] {
        fs::write(tmp.0.join("lib.fl"), library(2)).unwrap();
        let app = compile("app.fl", target, "app.flpkg");
        assert_eq!(app.imports.len(), 1);
        assert_eq!((&*app.imports[0].module, &*app.imports[0].name), ("math::lib", "scale"));
        assert!(app.relocations.len() >= 2, "normal and tail call expected");
        let out = format!("{target}.{extension}");
        let link = |packages: &[&str]| cli().current_dir(&tmp.0).arg("link").args(packages)
            .args(["--target", target, "-o", &out]).output().unwrap();
        let missing = link(&["app.flpkg"]);
        assert!(!missing.status.success());
        assert!(String::from_utf8_lossy(&missing.stderr).contains("unresolved symbol `math::lib::scale`"));
        let library1 = compile("lib.fl", target, "lib.flpkg");
        success(link(&["lib.flpkg", "app.flpkg"]));
        let image = tmp.0.join(&out);
        let first_image = fs::read(&image).unwrap();
        success(link(&["app.flpkg", "lib.flpkg"]));
        assert_eq!(fs::read(&image).unwrap(), first_image, "package order affected {target} output");
        if machine != 0 {
            assert_eq!(verify_elf64(&fs::read(&image).unwrap()).unwrap().machine, machine);
        }
        let can_execute = (machine == 0 && cfg!(all(target_os = "windows", target_arch = "x86_64")))
            || (machine == 62 && cfg!(all(target_os = "linux", target_arch = "x86_64")))
            || (machine == 183 && cfg!(all(target_os = "linux", target_arch = "aarch64")));
        if can_execute {
            assert_eq!(Command::new(&image).status().unwrap().code(), Some(42));
        }

        // A same-signature replacement changes the executable without recompiling app.
        fs::write(tmp.0.join("lib.fl"), library(3)).unwrap();
        let library2 = compile("lib.fl", target, "lib.flpkg");
        assert_ne!(library1.source_fingerprint, library2.source_fingerprint);
        assert_eq!(library1.interface_fingerprint, library2.interface_fingerprint);
        success(link(&["app.flpkg", "lib.flpkg"]));
        if can_execute {
            assert_eq!(Command::new(&image).status().unwrap().code(), Some(7));
        }

        fs::write(tmp.0.join("lib.fl"), "(module math::lib (export scale) (defn scale ((n U64)) U64 n))").unwrap();
        compile("lib.fl", target, "lib.flpkg");
        let incompatible = link(&["app.flpkg", "lib.flpkg"]);
        assert!(!incompatible.status.success());
        assert!(String::from_utf8_lossy(&incompatible.stderr).contains("incompatible signature for `math::lib::scale`"));
    }
}

#[test]
fn linked_native_objects_tail_transfer_into_wider_entries() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("app.fl"), r#"
        (module app (import lib)
          (defn main () I64 (dispatch 100000))
          (defn dispatch ((n I64)) I64 (wide n 1 2 3 4 5 6 7 8 9 10 11 12)))
    "#).unwrap();
    fs::write(tmp.0.join("lib.fl"), r#"
        (module lib
          (defn narrow ((n I64)) I64 (wide n 1 2 3 4 5 6 7 8 9 10 11 12))
          (defn wide ((n I64) (a I64) (b I64) (c I64) (d I64) (e I64)
                      (f I64) (g I64) (h I64) (i I64) (j I64) (k I64) (last I64)) I64
            (if (= n 0) (+ (* 3 last) f) (narrow (- n 1)))))
    "#).unwrap();

    for (target, out, can_execute) in [
        ("x86_64-windows", "wide.exe", cfg!(all(target_os = "windows", target_arch = "x86_64"))),
        ("x86_64-linux", "wide.elf", cfg!(all(target_os = "linux", target_arch = "x86_64"))),
        ("aarch64-linux", "wide-arm.elf", cfg!(all(target_os = "linux", target_arch = "aarch64"))),
    ] {
        success(cli().current_dir(&tmp.0)
            .args(["compile", "lib.fl", "--target", target, "-o", "lib.flpkg"]).output().unwrap());
        success(cli().current_dir(&tmp.0)
            .args(["compile", "app.fl", "--target", target, "-O0", "-o", "app.flpkg"]).output().unwrap());
        let app = flisp_ir::Package::decode(&fs::read(tmp.0.join("app.flpkg")).unwrap()).unwrap();
        assert!(!app.exports.iter().any(|symbol| symbol.name == "wide"));
        assert_eq!(app.imports.len(), 1);
        assert_eq!(app.imports[0].name, "wide");
        let reloc = &app.relocations[0];
        let offset = reloc.offset as usize;
        if target == "aarch64-linux" {
            let word = u32::from_le_bytes(app.native_code[offset..offset + 4].try_into().unwrap());
            assert_eq!(word >> 26, 0b000101, "wide transfer must be a B, not BL");
        } else {
            assert_eq!(app.native_code[offset - 1], 0xe9, "wide transfer must be a JMP");
        }
        success(cli().current_dir(&tmp.0)
            .args(["link", "app.flpkg", "lib.flpkg", "--target", target, "-o", out]).output().unwrap());
        if can_execute {
            assert_eq!(Command::new(tmp.0.join(out)).status().unwrap().code(), Some(42));
        }
    }
}

#[test]
fn separate_objects_initialize_qualified_globals_in_dependency_order() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("client.fl"), r#"
        (module client (import left) (import right)
          (def result I64 (+ l r))
          (defn main () I64 result))
    "#).unwrap();
    fs::write(tmp.0.join("left.fl"), r#"
        (module branches::left (import base) (export l)
          (def l I64 (twice amount)))
    "#).unwrap();
    fs::write(tmp.0.join("right.fl"), r#"
        (module branches::right (import base) (export r)
          (def r I64 (+ amount 3)))
    "#).unwrap();
    fs::write(tmp.0.join("base.fl"), r#"
        (module shared::base (export amount twice)
          (def private I64 12)
          (def amount I64 (+ private 1))
          (defn twice ((x I64)) I64 (* x 2)))
    "#).unwrap();

    for (target, out, can_execute) in [
        ("x86_64-windows", "globals.exe", cfg!(all(target_os = "windows", target_arch = "x86_64"))),
        ("x86_64-linux", "globals.elf", cfg!(all(target_os = "linux", target_arch = "x86_64"))),
        ("aarch64-linux", "globals-arm.elf", cfg!(all(target_os = "linux", target_arch = "aarch64"))),
    ] {
        for optimization in [None, Some("-O0")] {
            for name in ["client", "left", "right", "base"] {
                success(cli().current_dir(&tmp.0)
                    .args(["compile", &format!("{name}.fl"), "--target", target, "-o", &format!("{name}.flpkg")])
                    .args(optimization).output().unwrap());
            }
            let client = flisp_ir::Package::decode(&fs::read(tmp.0.join("client.flpkg")).unwrap()).unwrap();
            assert_eq!(client.data.globals.len(), 1, "client must not define imported slots");
            let base = flisp_ir::Package::decode(&fs::read(tmp.0.join("base.flpkg")).unwrap()).unwrap();
            assert_eq!(base.data.globals.iter().filter(|global| global.exported).count(), 1);
            let link = |objects: &[&str]| cli().current_dir(&tmp.0).arg("link").args(objects)
                .args(["--target", target, "-o", out]).output().unwrap();
            let missing = link(&["client.flpkg", "left.flpkg", "right.flpkg"]);
            assert!(!missing.status.success());
            assert!(String::from_utf8_lossy(&missing.stderr).contains("shared::base"));
            success(link(&["client.flpkg", "left.flpkg", "right.flpkg", "base.flpkg"]));
            let executable = tmp.0.join(out);
            let first = fs::read(&executable).unwrap();
            let standalone = if target == "x86_64-windows" { "whole.exe" } else { "whole.elf" };
            success(cli().current_dir(&tmp.0)
                .args(["build", "client.fl", "--target", target, "-g", "-o", standalone])
                .args(optimization).output().unwrap());
            success(link(&["base.flpkg", "client.flpkg", "right.flpkg", "left.flpkg"]));
            assert_eq!(fs::read(&executable).unwrap(), first);
            if target != "x86_64-windows" {
                assert!(verify_elf64(&first).unwrap().sections.contains(&".bss".to_owned()));
            }
            if can_execute {
                assert_eq!(Command::new(executable).status().unwrap().code(), Some(42));
                assert_eq!(Command::new(tmp.0.join(standalone)).status().unwrap().code(), Some(42));
            }
        }
    }
}

#[test]
fn syntax_imports_do_not_pull_unreferenced_runtime_initializers_into_objects() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("macros.fl"), r#"
        (module syntax::tools (export answer)
          (def native-unsupported (cell 9))
          (defmacro answer () (syntax 42)))
    "#).unwrap();
    for target in ["x86_64-linux", "wasm32"] {
        for form in ["import-syntax", "import"] {
            fs::write(tmp.0.join("app.fl"),
                format!("(module app ({form} macros) (defn main () I64 (answer)))")).unwrap();
            success(cli().current_dir(&tmp.0)
                .args(["compile", "app.fl", "--target", target, "-o", "app.flpkg"]).output().unwrap());
            let linked = cli().current_dir(&tmp.0)
                .args(["link", "app.flpkg", "--target", target, "-o", "app.bin"]).output().unwrap();
            if form == "import-syntax" {
                success(linked);
                fs::remove_file(tmp.0.join("app.bin")).unwrap();
            } else {
                assert!(!linked.status.success());
                let stderr = String::from_utf8_lossy(&linked.stderr);
                assert!(stderr.contains("missing initializer package `syntax::tools`"), "{stderr}");
            }
        }
    }
}

#[test]
fn static_x86_buffers_fill_zero_share_views_and_freeze_independently() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("buffers.fl"), r#"
        (defn main () I64
          (let* ((buf (make-buffer 4 7i16))
                 (zero (the (Buffer I16) (make-zeroed-buffer 4)))
                 (frozen (subslice (frozen->read-slice (freeze-buffer buf)) 1 4))
                 (live (subslice (subslice (buffer->slice buf) 1 4) 1 2)))
            (set! live 0 35i16)
            (if (= (length (subslice live 1 1)) 0)
                (+ (as-i64 (buffer-ref buf 2)) (+ (as-i64 (ref frozen 1)) (as-i64 (buffer-ref zero 1))))
                1)))
    "#).unwrap();
    for optimization in [None, Some("-O0")] {
        success(cli().current_dir(&tmp.0).args(["build", "buffers.fl", "--target", "x86_64-linux", "-o", "buffers.elf"])
            .args(optimization).output().unwrap());
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            let status = Command::new(tmp.0.join("buffers.elf")).status().unwrap();
            assert_eq!(status.code(), Some(42));
        }
    }
}

#[test]
fn elf_debug_lines_do_not_change_loaded_code() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("debug.fl"), "(defn main () I64\n  (+ 20 22))\n").unwrap();
    for target in ["x86_64-linux", "aarch64-linux"] {
        success(static_build(&tmp.0, "debug.fl", target, "plain.elf"));
        success(cli().current_dir(&tmp.0)
            .args(["build", "debug.fl", "--target", target, "-g", "-o", "debug.elf"])
            .output().unwrap());
        let plain = fs::read(tmp.0.join("plain.elf")).unwrap();
        let debug = fs::read(tmp.0.join("debug.elf")).unwrap();
        assert!(!verify_elf64(&plain).unwrap().sections.iter().any(|section| section == ".debug_line"));
        assert!(verify_elf64(&debug).unwrap().sections.iter().any(|section| section == ".debug_line"));
        let text = |image: &[u8]| {
            let read = |at: usize| u64::from_le_bytes(image[at..at + 8].try_into().unwrap()) as usize;
            let half = |at: usize| u16::from_le_bytes(image[at..at + 2].try_into().unwrap()) as usize;
            let phdr = (0..half(56)).map(|i| read(32) + i * half(54))
                .find(|&at| image[at] == 1 && image[at + 4] & 1 != 0).unwrap();
            let off = read(phdr + 8);
            let len = read(phdr + 32);
            off..off + len
        };
        assert_eq!(plain[text(&plain)], debug[text(&debug)]);
        assert!(debug.windows("debug.fl".len()).any(|w| w == b"debug.fl"));
    }
}

#[test]
fn large_static_elf_constants_do_not_overlap_runtime_state() {
    let tmp = TempDir::new();
    let payload = "a".repeat(2 * 1024 * 1024);
    fs::write(tmp.0.join("large.fl"), format!(r#"
        (def payload String "{payload}")
        (defn main () I64
          (if (= (string-byte-at payload (args-count)) 97u8) 42 1))
    "#)).unwrap();
    success(static_build(&tmp.0, "large.fl", "x86_64-linux", "large.elf"));
    let file = tmp.0.join("large.elf");
    let bytes = fs::read(&file).unwrap();
    assert!(bytes.windows(payload.len()).any(|p| p == payload.as_bytes()), "fixture did not emit the literal");
    verify_elf64(&bytes).unwrap();
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        assert_eq!(Command::new(file).status().unwrap().code(), Some(42));
    }
}

#[test]
fn unoptimized_tail_transfers_keep_the_call_expression_source_line() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("calls.fl"), "(defn answer () I64 42)\n(defn main () I64\n  (answer))\n").unwrap();
    let inspect = success(cli().current_dir(&tmp.0)
        .args(["inspect", "calls.fl", "--calls", "-O0"]).output().unwrap());
    let calls = String::from_utf8(inspect.stdout).unwrap();
    assert!(calls.contains("calls.fl:3:3: main -> answer [tail"), "{calls}");
    for target in ["x86_64-linux", "aarch64-linux"] {
        success(cli().current_dir(&tmp.0)
            .args(["build", "calls.fl", "--target", target, "-g", "-O0", "-o", "calls.elf"])
            .output().unwrap());
        let lines = match Command::new("objdump").current_dir(&tmp.0)
            .args(["--dwarf=decodedline", "calls.elf"]).output()
        {
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            result => success(result.unwrap()),
        };
        let lines = String::from_utf8(lines.stdout).unwrap();
        assert!(lines.lines().any(|row| {
            let mut fields = row.split_whitespace();
            fields.next() == Some("calls.fl") && fields.next() == Some("3")
        }), "{target}: {lines}");
    }
}

#[test]
fn debugger_resolves_nested_inline_frames_in_optimized_code() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("inline.fl"), r#"(defn increment ((x I64)) I64
  (+ x 7))
(defn double ((x I64)) I64
  (* 2 (increment x)))
(defn main () I64
  (+ 1 (double (as-i64 (args-count)))))"#).unwrap();
    success(cli().current_dir(&tmp.0).args(["build", "inline.fl", "--target", "x86_64-linux", "-g", "-o", "inline.elf"]).output().unwrap());
    let lines = match Command::new("objdump").current_dir(&tmp.0)
        .args(["--dwarf=decodedline", "inline.elf"]).output() {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
        result => success(result.unwrap()),
    };
    let lines = String::from_utf8(lines.stdout).unwrap();
    let address = lines.lines().find_map(|row| {
        let mut fields = row.split_whitespace();
        (fields.next() == Some("inline.fl") && fields.next() == Some("2")).then(|| fields.next()).flatten()
    }).unwrap_or_else(|| panic!("missing instruction from increment: {lines}"));
    let lookup = match Command::new("addr2line").current_dir(&tmp.0)
        .args(["-i", "-f", "-e", "inline.elf", address]).output() {
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
        result => success(result.unwrap()),
    };
    let frames = String::from_utf8(lookup.stdout).unwrap();
    let frames: Vec<_> = frames.lines().collect();
    assert_eq!(frames.len(), 6, "{frames:?}");
    assert_eq!([frames[0], frames[2], frames[4]], ["increment", "double", "main"]);
    assert!(frames[1].ends_with("inline.fl:2") && frames[3].ends_with("inline.fl:4")
        && frames[5].ends_with("inline.fl:6"), "{frames:?}");
}

#[test]
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn captured_frames_symbolize_unchanged_across_multishot_resume() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("trace.fl"), r#"(defn grab ((slot (Cell Any))) I64
  (call/cc (fn ((k (Continuation I64))) (cell-set! slot (box k)) 10)))
(defn caller ((slot (Cell Any))) I64
  (+ 2 (grab slot)))
(defn main () I64
  (let ((saved (cell (box 0))) (visits (cell 0)))
    (with-delimiter
      (let ((result (caller saved)))
        (if (< (cell-get visits) 2)
            (begin
              (cell-set! visits (+ (cell-get visits) 1))
              ((expect (Continuation I64) (cell-get saved)) 5))
            result)))))"#).unwrap();

    for flags in [&[][..], &["-O0"][..]] {
        let output = success(cli().current_dir(&tmp.0)
            .args(["run", "trace.fl", "--stress-gc", "--trace-continuations", "--profile-alloc"])
            .args(flags).output().unwrap());
        assert!(output.stdout.starts_with(b"7\n[profile]"));
        let stderr = String::from_utf8(output.stderr).unwrap();
        let mut events: Vec<(&str, Vec<&str>)> = Vec::new();
        for line in stderr.lines() {
            if line.starts_with("[continuation") {
                events.push((line, Vec::new()));
            } else if let Some((_, frames)) = events.last_mut() {
                frames.push(line);
            }
        }
        assert_eq!(events.len(), 3, "{stderr}");
        assert!(events[0].0.ends_with("Capture]") && events[1].0.ends_with("Resume]") && events[2].0.ends_with("Resume]"), "{stderr}");
        for (_, frames) in &events[1..] {
            assert_eq!(*frames, events[0].1, "{stderr}");
        }
        assert!(events[0].1.first().is_some_and(|line| line.contains("trace.fl:2:3: grab")), "{stderr}");
        assert!(events[0].1.iter().any(|line| line.contains("trace.fl:4:") && line.contains("caller")), "{stderr}");
    }
}

#[test]
fn wasm_build_writes_a_module_and_rejects_host_runtime_dependencies() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("program.fl"), "(defn main () I64 (+ 20 22))").unwrap();
    success(cli().current_dir(&tmp.0).args(["build", "program.fl", "--target", "wasm32"]).output().unwrap());
    assert!(fs::read(tmp.0.join("program.wasm")).unwrap().starts_with(b"\0asm\x01\0\0\0"));
    fs::remove_file(tmp.0.join("program.fl")).unwrap();
    let report = success(cli().current_dir(&tmp.0).args(["inspect", "program.wasm"]).output().unwrap());
    let report = String::from_utf8(report.stdout).unwrap();
    assert!(report.contains("Executable: WebAssembly") && report.contains("- code:"), "{report}");
    fs::write(tmp.0.join("broken.wasm"), b"\0asm\x01\0\0\0\x0a\x03\x00").unwrap();
    let bad = cli().current_dir(&tmp.0).args(["inspect", "broken.wasm"]).output().unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("truncated WebAssembly section"));
    fs::write(tmp.0.join("host.fl"), r#"
        (defn main () Unit
          (println 42)
          (let ((p "wasm-io-test.txt"))
            (file-write p "hello wasm")
            (println (file-read p))
            (file-delete! p)))
    "#).unwrap();
    success(static_build(&tmp.0, "host.fl", "wasm32", "host.wasm"));
    let ran = success(cli().current_dir(&tmp.0).args(["run", "--wasm", "host.wasm"]).output().unwrap());
    assert_eq!(String::from_utf8(ran.stdout).unwrap(), "42\nhello wasm\n");
    fs::write(tmp.0.join("tcp_wasm.fl"), r#"(defn main () Unit (let ((h (tcp-listen "127.0.0.1:0"))) (handle-close! h)))"#).unwrap();
    success(static_build(&tmp.0, "tcp_wasm.fl", "wasm32", "tcp_wasm.wasm"));
    assert!(tmp.0.join("tcp_wasm.wasm").exists());
}

#[test]
fn wasm_debug_lines_use_the_engine_code_section_pc() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("source.fl"), "(defn main ((n USize)) USize\n  (buffer-length (make-buffer n 42)))\n").unwrap();
    success(static_build(&tmp.0, "source.fl", "wasm32", "plain.wasm"));
    success(cli().current_dir(&tmp.0).args(["build", "source.fl", "--target", "wasm32", "-g", "-o", "debug.wasm"]).output().unwrap());
    let report = success(cli().current_dir(&tmp.0).args(["inspect", "debug.wasm"]).output().unwrap());
    assert!(String::from_utf8_lossy(&report.stdout).contains("(\".debug_line\")"));
    let js = r#"
        const fs = require('node:fs'), assert = require('node:assert/strict');
        const plain = fs.readFileSync('plain.wasm'), debug = fs.readFileSync('debug.wasm');
        assert.deepEqual(debug.subarray(0, plain.length), plain);
        const module = new WebAssembly.Module(debug);
        const f = new WebAssembly.Instance(module).exports.main;
        assert.equal(f(1n), 1n);
        let pc;
        assert.throws(() => f(0x100000000n), e => {
            pc = parseInt(/wasm-function\[\d+\]:(0x[0-9a-f]+)/.exec(e.stack)[1], 16);
            return e instanceof WebAssembly.RuntimeError;
        });
        let input = debug, pos = 8;
        function leb(signed = false) {
            let value = 0, shift = 0, b;
            do { b = input[pos++]; value |= (b & 127) << shift; shift += 7; } while (b & 128);
            return signed && (b & 64) ? value | (-1 << shift) : value;
        }
        while (pos < plain.length) {
            const tag = input[pos++], size = leb();
            if (tag === 10) { pc -= pos; break; }
            pos += size;
        }
        const [lines] = WebAssembly.Module.customSections(module, '.debug_line');
        const [info] = WebAssembly.Module.customSections(module, '.debug_info');
        assert.equal(new Uint8Array(info)[10], 4);
        input = Buffer.from(lines);
        pos = 10 + input.readUInt32LE(6);
        assert(input.subarray(10, pos).includes(Buffer.from('source.fl\0')));
        let address = 0, line = 1, sawLine;
        while (pos < input.length) {
            switch (input[pos++]) {
                case 0:
                    const length = leb(), end = pos + length, op = input[pos++];
                    if (op === 1) { assert(pc < address); }
                    else if (op === 2) { assert.equal(length, 5); address = input.readUInt32LE(pos); }
                    else { assert.fail(`unknown extended line operation: ${op}`); }
                    pos = end;
                    break;
                case 1: if (address <= pc) sawLine = line; break;
                case 2: address += leb(); break;
                case 3: line += leb(true); break;
                case 4: case 5: leb(); break;
                default: assert.fail('unexpected line operation');
            }
        }
        assert.equal(sawLine, 2);
    "#;
    match Command::new("node").current_dir(&tmp.0).args(["-e", js]).output() {
        Ok(output) => { success(output); }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => eprintln!("Node.js unavailable"),
        Err(err) => panic!("running Node.js: {err}"),
    }
}

#[test]
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn test_command_executes_each_source_and_reports_process_failures() {
    let tmp = TempDir::new();
    fs::create_dir(tmp.0.join("nested")).unwrap();
    fs::write(tmp.0.join("nested/failing.fl"), "(defn main () Unit (process-exit! 17))").unwrap();
    fs::write(tmp.0.join("valid.fl"), "(defn main () Unit (println \"ran the test\"))").unwrap();
    let output = cli().current_dir(&tmp.0).args(["test", ".", "-O0"]).output().unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!output.status.success());
    assert!(stdout.contains("ran the test\n") && stdout.contains("1 passed, 1 failed"), "{stdout}");
    assert!(stderr.contains("failing.fl") && stderr.contains("17"), "{stderr}");
}

#[test]
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn test_command_distinguishes_compiler_diagnostics_from_runtime_witnesses() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("accepted.fl"), r#"
        (defn main () Unit
          (println "λ")
          (eprintln "note")
          (process-exit! 17))
    "#).unwrap();
    for (name, bytes) in [("exit", b"17\n".as_slice()), ("stdout", "λ\n".as_bytes()), ("stderr", b"note\n")] {
        fs::write(tmp.0.join(format!("accepted.{name}")), bytes).unwrap();
    }
    fs::write(tmp.0.join("rejected.fl"), "(defn main () I64 definitely-missing)").unwrap();
    fs::write(tmp.0.join("rejected.compile-error"), "unbound identifier `definitely-missing`\n").unwrap();
    let out = success(cli().current_dir(&tmp.0).args(["test", ".", "-O0"]).output().unwrap());
    assert!(String::from_utf8_lossy(&out.stdout).contains("2 passed, 0 failed"));

    fs::write(tmp.0.join("accepted.stdout"), b"wrong\n").unwrap();
    let out = cli().current_dir(&tmp.0).args(["test", "accepted.fl"]).output().unwrap();
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("stdout differs"));

    fs::write(tmp.0.join("rejected.fl"), r#"(defn main () I64 (raise "unbound identifier `definitely-missing`"))"#).unwrap();
    let out = cli().current_dir(&tmp.0).args(["test", "rejected.fl"]).output().unwrap();
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("expected compilation failure"));
}

#[test]
fn test_command_runs_standalone_wasm_and_keeps_engine_failures_distinct() {
    match Command::new("node").arg("--version").output() {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            eprintln!("Skipping WebAssembly execution: Node.js is not installed");
            return;
        }
        output => { success(output.unwrap()); }
    }
    let tmp = TempDir::new();
    fs::write(tmp.0.join("managed.fl"), r#"
        (def counter (cell 41))
        (defn main () U64
          (cell-set! counter (+ (cell-get counter) 1))
          (+ 18446744073709551360u64 (as-u64 (cell-get counter))))
    "#).unwrap();
    fs::write(tmp.0.join("managed.exit"), "42\n").unwrap();
    fs::write(tmp.0.join("managed.stdout"), "").unwrap();
    fs::write(tmp.0.join("managed.stderr"), "").unwrap();
    fs::write(tmp.0.join("unit.fl"), "(defn main () Unit ())").unwrap();
    fs::write(tmp.0.join("rejected.fl"), "(defn main () I64 definitely-missing)").unwrap();
    fs::write(tmp.0.join("rejected.compile-error"), "unbound identifier `definitely-missing`\n").unwrap();
    let test = |args: &[&str]| cli().current_dir(&tmp.0).args(["test", "--target", "wasm32"]).args(args).output().unwrap();
    for args in [&["."][..], &["-O0", "."][..]] {
        assert!(String::from_utf8_lossy(&success(test(args)).stdout).contains("3 passed, 0 failed"));
    }
    fs::write(tmp.0.join("trap.fl"), r#"(defn main () I64 (raise "trapped"))"#).unwrap();
    fs::write(tmp.0.join("trap.exit"), "1\n").unwrap();
    let output = test(&["trap.fl"]);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success() && stderr.contains("WebAssembly host failed"), "{stderr}");
}

#[test]
#[cfg(any(all(target_os = "linux", any(target_arch = "aarch64", target_arch = "x86_64")), all(windows, target_arch = "x86_64")))]
fn test_command_executes_the_standalone_host_image() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("status.fl"), "(defn main () I64 42)").unwrap();
    fs::write(tmp.0.join("status.exit"), "42\n").unwrap();
    let output = cli().current_dir(&tmp.0).args(["test", "status.fl", "--target", "host"]).output().unwrap();
    assert!(String::from_utf8_lossy(&success(output).stdout).contains("1 passed, 0 failed"));
}

#[test]
#[cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]
fn optimized_and_unoptimized_native_source_agree_on_reflective_calls() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("app.fl"), r#"
        (defn bump ((n I64)) I64 (+ n 1))
        (defn apply-op ((op Operative) (x I64)) Any
          (operate op (capture-environment x) (+ x 1)))
        (defn main () I64
          (bump (expect I64 (apply-op (vau (expr) env Any (eval expr env)) 40))))
    "#).unwrap();
    for flags in [&[][..], &["-O0"][..]] {
        let run = success(cli().current_dir(&tmp.0).args(["run", "app.fl", "--stress-gc"]).args(flags).output().unwrap());
        assert_eq!(run.stdout, b"42\n");
        let inspect = success(cli().current_dir(&tmp.0).args(["inspect", "app.fl", "--calls"]).args(flags).output().unwrap());
        let calls = String::from_utf8(inspect.stdout).unwrap();
        assert_eq!(calls.contains("main -> bump"), !flags.is_empty(), "{calls}");
    }
}

#[test]
fn arbitrary_precision_bigint_across_all_targets_and_packages() {
    let tmp = TempDir::new();
    let program = r#"
        (defn fact ((n I64)) BigInt
          (loop ((i 2) (acc 1n))
            (if (<= i n)
                (recur (+ i 1) (big* acc (i64->bigint i)))
                acc)))
        (defn main () I64
          (let* ((f25 (fact 25))
                 (f50 (fact 50))
                 (big-a (big+ (big-pow 10n 400) 123456789012345678901234567890n))
                 (big-b (big+ (big-pow 7n 350) 98765432109876543210987654321n))
                 (prod (big* big-a big-b))
                 (q (big/ prod big-b))
                 (r (big% prod big-b))
                 (neg-q (big/ (big-neg prod) big-b))
                 (neg-r (big% (big-neg (big+ prod 777n)) big-b))
                 (dz (try (begin (let ((_ (big/ 100n 0n))) "no"))
                          (catch (e String) e))))
            (if (and (string=? (bigint->string f25) "15511210043330985984000000")
                     (and (string=? (bigint->string f50) "30414093201713378043612608166064768844377641568960512000000000000")
                          (and (= q big-a)
                               (and (= r 0n)
                                    (and (= neg-q (big-neg big-a))
                                         (and (= neg-r -777n)
                                              (and (< (big-neg big-a) big-a)
                                                   (and (= (bigint->i64 (big- (big+ (i64->bigint 9000000000000000000) 42n) 9000000000000000000n)) 42)
                                                        (string=? dz "ArithmeticError: BigInt division by zero")))))))))
                0 1)))
    "#;
    fs::write(tmp.0.join("bigint_full.fl"), program).unwrap();

    // 1. Standalone host native executable
    let host_bin = format!("bigint_host{}", std::env::consts::EXE_SUFFIX);
    success(static_build(&tmp.0, "bigint_full.fl", "host", &host_bin));
    success(Command::new(tmp.0.join(&host_bin)).output().unwrap());

    // 2. Cross-build Linux x86-64 and Linux AArch64 ELF64
    for (arch, machine) in [("x86_64-linux", 62), ("aarch64-linux", 183)] {
        let path = format!("bigint_{arch}.elf");
        success(static_build(&tmp.0, "bigint_full.fl", arch, &path));
        let info = verify_elf64(&fs::read(tmp.0.join(&path)).unwrap()).unwrap();
        assert_eq!(info.machine, machine);
    }

    // 3. Standalone WasmGC executable + Wasm .flpkg package linking with BigInt literal
    if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        success(static_build(&tmp.0, "bigint_full.fl", "wasm32", "bigint.wasm"));
        success(cli().current_dir(&tmp.0).args(["run", "--wasm", "bigint.wasm"]).output().unwrap());

        fs::write(tmp.0.join("biglib.fl"), r#"
            (module biglib
              (export huge-add)
              (defn huge-add ((x BigInt)) BigInt
                (big+ x 1234567890123456789012345678901234567890n)))
        "#).unwrap();
        fs::write(tmp.0.join("bigapp.fl"), r#"
            (module bigapp
              (import biglib (huge-add))
              (defn main () I64
                (let ((v (huge-add 1000000000000000000000000000000000000000n)))
                  (if (string=? (bigint->string v) "2234567890123456789012345678901234567890") 0 1))))
        "#).unwrap();
        success(cli().current_dir(&tmp.0)
            .args(["compile", "biglib.fl", "--emit", "pkg", "--target", "wasm32", "-o", "biglib.flpkg"])
            .output().unwrap());
        success(cli().current_dir(&tmp.0)
            .args(["compile", "bigapp.fl", "--emit", "pkg", "--target", "wasm32", "-o", "bigapp.flpkg"])
            .output().unwrap());
        success(cli().current_dir(&tmp.0)
            .args(["link", "biglib.flpkg", "bigapp.flpkg", "-o", "biglinked.wasm"])
            .output().unwrap());
        success(cli().current_dir(&tmp.0).args(["run", "--wasm", "biglinked.wasm"]).output().unwrap());
    }
}

#[test]
fn linked_dwarf_and_wasm_package_platform_io_work_across_targets() {
    let tmp = TempDir::new();
    fs::write(tmp.0.join("dmath.fl"), r#"
        (module dmath
          (export add-scaled)
          (defn add-scaled ((a I64) (b I64)) I64
            (+ (* a 10) b)))
    "#).unwrap();
    fs::write(tmp.0.join("dapp.fl"), r#"
        (module dapp
          (import dmath (add-scaled))
          (defn main () I64
            (if (= (add-scaled 4 2) 42) 0 1)))
    "#).unwrap();

    // Test compile -g -> link -> inspect DWARF across host, Linux x86-64, Linux AArch64, and Wasm32
    for (target, ext) in [
        ("host", std::env::consts::EXE_SUFFIX),
        ("x86_64-linux", ".x64.elf"),
        ("aarch64-linux", ".arm64.elf"),
        ("wasm32", ".wasm"),
    ] {
        let lib_pkg = format!("dmath_{target}.flpkg");
        let app_pkg = format!("dapp_{target}.flpkg");
        let out_bin = format!("dlinked_{target}{ext}");
        success(cli().current_dir(&tmp.0)
            .args(["compile", "dmath.fl", "--emit", "pkg", "-g", "--target", target, "-o", &lib_pkg])
            .output().unwrap());
        let pkg_inspect = String::from_utf8(
            success(cli().current_dir(&tmp.0).args(["inspect", &lib_pkg]).output().unwrap()).stdout,
        ).unwrap();
        assert!(pkg_inspect.contains("Debug info:"), "missing package debug info for {target}:\n{pkg_inspect}");

        success(cli().current_dir(&tmp.0)
            .args(["compile", "dapp.fl", "--emit", "pkg", "-g", "--target", target, "-o", &app_pkg])
            .output().unwrap());
        success(cli().current_dir(&tmp.0)
            .args(["link", &lib_pkg, &app_pkg, "-o", &out_bin])
            .output().unwrap());
        let exe_inspect = String::from_utf8(
            success(cli().current_dir(&tmp.0).args(["inspect", &out_bin]).output().unwrap()).stdout,
        ).unwrap();
        assert!(
            exe_inspect.contains(".debug_line") && exe_inspect.contains(".debug_info"),
            "missing linked DWARF sections for {target}:\n{exe_inspect}"
        );
        if target == "host" {
            success(Command::new(tmp.0.join(&out_bin)).output().unwrap());
        } else if target == "wasm32"
            && Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success())
        {
            success(cli().current_dir(&tmp.0).args(["run", "--wasm", &out_bin]).output().unwrap());
        }
    }

    // Test platform host I/O (println + args-count) inside linked Wasm .flpkg objects
    if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        fs::write(tmp.0.join("io_lib.fl"), r#"
            (module io_lib
              (export announce)
              (defn announce ((msg String)) I64
                (println msg)
                (as-i64 (args-count))))
        "#).unwrap();
        fs::write(tmp.0.join("io_app.fl"), r#"
            (module io_app
              (import io_lib (announce))
              (defn main () I64
                (let ((n (announce "hello-from-wasm-pkg")))
                  (if (>= n 1) 0 1))))
        "#).unwrap();
        success(cli().current_dir(&tmp.0)
            .args(["compile", "io_lib.fl", "--emit", "pkg", "--target", "wasm32", "-o", "io_lib.flpkg"])
            .output().unwrap());
        success(cli().current_dir(&tmp.0)
            .args(["compile", "io_app.fl", "--emit", "pkg", "--target", "wasm32", "-o", "io_app.flpkg"])
            .output().unwrap());
        success(cli().current_dir(&tmp.0)
            .args(["link", "io_lib.flpkg", "io_app.flpkg", "-o", "io_linked.wasm"])
            .output().unwrap());
        let run = success(cli().current_dir(&tmp.0).args(["run", "--wasm", "io_linked.wasm"]).output().unwrap());
        assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "hello-from-wasm-pkg");
    }
}

#[test]
fn standalone_continuations_extents_and_dynamic_features_across_all_targets() {
    let tmp = TempDir::new();
    let stdlib = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib");
    fs::write(tmp.0.join("dyn_all.fl"), r#"
        (module dyn_all
          (import std::core (Option Some None))
          (defn helper ((slot (Cell Any))) I64
            (call/cc (fn ((k (Continuation I64))) I64
              (cell-set! slot (box k))
              10)))
          (defn main () I64
            (let* ((a (make-array (Array U16 3) 500u16))
                   (_ (array-set! a 1 1234u16))
                   (b1 (box a))
                   (ok-arr (match (try-cast (Array U16 3) b1)
                             ((Some arr) (= (array-ref arr 1) 1234u16))
                             (None false)))
                   (bad-len (match (try-cast (Array U16 2) b1)
                              ((Some _) false)
                              (None true)))
                   (ok-reraise (try (try (raise 777) (catch (e Any) (raise e)))
                                    (catch (n I64) (= n 777))))
                   (u-trace (cell 0))
                   (ulog (fn ((d I64)) Unit (cell-set! u-trace (+ (* (cell-get u-trace) 10) d))))
                   (u-res (try
                            (with-extent
                              (fn () Unit (ulog 1))
                              (fn () I64
                                (with-extent
                                  (fn () Unit (ulog 2))
                                  (fn () I64 (raise "boom"))
                                  (fn () Unit (ulog 3))))
                              (fn () Unit (ulog 4)))
                            (catch (e Any) (begin (ulog 5) (if (string=? (expect String e) "boom") 99 0)))))
                   (ok-unwind (and (= (cell-get u-trace) 12345) (= u-res 99)))
                   (t1 (with-delimiter (+ 10 (call/cc (fn ((k (Continuation I64))) I64 (k 32))))))
                   (trace (cell 0))
                   (saved (cell (box 0)))
                   (jumped (cell false))
                   (log (fn ((d I64)) Unit (cell-set! trace (+ (* (cell-get trace) 10) d))))
                   (t2-val (with-delimiter
                             (with-extent
                               (fn () Unit (log 1))
                               (fn () I64
                                 (let ((v (with-extent
                                            (fn () Unit (log 2))
                                            (fn () I64
                                              (call/cc
                                                (fn ((k (Continuation I64))) I64
                                                  (cell-set! saved (box k))
                                                  10)))
                                            (fn () Unit (log 3)))))
                                   (if (not (cell-get jumped))
                                       (begin
                                         (cell-set! jumped true)
                                         ((expect (Continuation I64) (cell-get saved)) 20))
                                       v)))
                               (fn () Unit (log 4)))))
                   (t3 (try (begin ((expect (Continuation I64) (cell-get saved)) 99) false)
                            (catch (e Any) true)))
                   (saved2 (cell (box 0)))
                   (count (cell 0))
                   (t4 (with-delimiter
                         (let ((x (+ 1 (helper saved2))))
                           (cell-set! count (+ (cell-get count) x))
                           (if (< (cell-get count) 50)
                               ((expect (Continuation I64) (cell-get saved2)) 20)
                               (cell-get count)))))
                   (t5 (try (begin
                              (with-delimiter
                                (with-resource
                                  (fn () Unit ())
                                  (fn () I64 (call/cc (fn ((k (Continuation I64))) I64 (k 42))))
                                  (fn () Unit ())))
                              false)
                            (catch (e Any) true)))
                   (t6 (with-resource
                         (fn () Unit ())
                         (fn () I64 (with-delimiter (call/cc (fn ((k (Continuation I64))) I64 (k 42)))))
                         (fn () Unit ())))
                   (t7 (try (begin
                              (with-delimiter
                                (with-scratch (buf U8 16)
                                  (call/cc (fn ((k (Continuation I64))) I64 (k 7)))))
                              false)
                            (catch (e Any) true))))
              (if (and ok-arr (and bad-len (and ok-reraise (and ok-unwind
                  (and (= t1 42) (and (= t2-val 20) (and (= (cell-get trace) 123234)
                  (and t3 (and (= t4 53) (and t5 (and (= t6 42) t7)))))))))))
                  (begin (println "DYN_ALL_OK") 0)
                  1))))
    "#).unwrap();

    // Standalone host execution
    let host_bin = format!("dyn_all{}", std::env::consts::EXE_SUFFIX);
    success(cli().current_dir(&tmp.0)
        .args(["build", "dyn_all.fl", "-I"]).arg(&stdlib)
        .args(["--target", "host", "-o", &host_bin])
        .output().unwrap());
    let host_run = success(Command::new(tmp.0.join(&host_bin)).output().unwrap());
    assert_eq!(String::from_utf8_lossy(&host_run.stdout).trim(), "DYN_ALL_OK");

    // Standalone Linux x86-64 & AArch64 cross-builds
    for (target, out) in [("x86_64-linux", "dyn_x64.elf"), ("aarch64-linux", "dyn_arm64.elf")] {
        success(cli().current_dir(&tmp.0)
            .args(["build", "dyn_all.fl", "-I"]).arg(&stdlib)
            .args(["--target", target, "-o", out])
            .output().unwrap());
    }

    // Standalone WasmGC execution via Node.js
    success(cli().current_dir(&tmp.0)
        .args(["build", "dyn_all.fl", "-I"]).arg(&stdlib)
        .args(["--target", "wasm32", "-o", "dyn_all.wasm"])
        .output().unwrap());
    if Command::new("node").arg("--version").output().is_ok_and(|o| o.status.success()) {
        let wasm_run = success(cli().current_dir(&tmp.0)
            .args(["run", "--wasm", "dyn_all.wasm"]).output().unwrap());
        assert_eq!(String::from_utf8_lossy(&wasm_run.stdout).trim(), "DYN_ALL_OK");
    }
}
