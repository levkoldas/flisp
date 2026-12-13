use flisp_codegen::verify_elf64;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        loop {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("flisp-complete-{}-{id}", std::process::id()));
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

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn stdlib_dir() -> PathBuf {
    repo_root().join("stdlib")
}

fn host_target_and_ext() -> (&'static str, &'static str) {
    if cfg!(windows) {
        ("x86_64-windows", ".exe")
    } else if cfg!(target_arch = "aarch64") {
        ("aarch64-linux", "")
    } else {
        ("x86_64-linux", "")
    }
}

fn assert_ok(out: Output, context: &str) -> Output {
    assert!(
        out.status.success(),
        "{context} failed (status={:?})\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn build_target(dir: &Path, src: &Path, target: &str, out: &Path) {
    let stdlib = stdlib_dir();
    let res = cli()
        .current_dir(dir)
        .args(["build", src.to_str().unwrap(), "-I", stdlib.to_str().unwrap(), "--target", target, "-o", out.to_str().unwrap()])
        .output()
        .unwrap();
    assert_ok(res, &format!("build {target}"));
}

fn verify_cross_elfs(dir: &Path, src: &Path) {
    for target in ["x86_64-linux", "aarch64-linux"] {
        let out = dir.join(format!("cross_{target}.elf"));
        build_target(dir, src, target, &out);
        let bytes = fs::read(&out).unwrap();
        verify_elf64(&bytes).unwrap_or_else(|e| panic!("invalid ELF64 for {target}: {e}"));
    }
}

#[test]
fn standalone_full_stdlib_and_math_intrinsics() {
    let tmp = TempDir::new();
    let src = tmp.0.join("stdlib_test.fl");
    fs::write(
        &src,
        r#"(module stdlib_test
  (import std::core (Option Some None))
  (import std::vec (Vec vec-new vec-push! vec-len vec-get vec-sort!))
  (import std::map (HashMap hash-map-new hash-map-set! hash-map-get))
  (import std::json (json-parse json-stringify JsonVal))
  (import std::math (abs-f64 gcd-i64))
  (import std::string (string-split))
  (export main)
  (def pi F64 3.141592653589793)
  (defn assert-near ((a F64) (b F64) (tol F64)) Unit
    (if (> (abs-f64 (- a b)) tol) (raise "math mismatch") ()))
  (defn main () Unit
    (if (!= (gcd-i64 48 18) 6) (raise "gcd") ())
    (let ((v (the (Vec I64) (vec-new))))
      (vec-push! v 30) (vec-push! v 10) (vec-push! v 20)
      (vec-sort! v)
      (if (!= (vec-get v 0usize) 10) (raise "sort0") ())
      (if (!= (vec-get v 2usize) 30) (raise "sort2") ()))
    (let ((m (the (HashMap String I64) (hash-map-new))))
      (hash-map-set! m "alpha" 42)
      (if (!= (hash-map-get m "alpha") 42) (raise "map") ()))
    (let ((js (json-stringify (json-parse "{\"k\":[1,true,null]}"))))
      (if (not (string-contains? js "true")) (raise "json") ()))
    (assert-near (sin (/ pi 2.0)) 1.0 1e-11)
    (assert-near (cos pi) -1.0 1e-11)
    (assert-near (exp 1.0) 2.718281828459045 1e-11)
    (assert-near (log (exp 3.5)) 3.5 1e-11)
    (assert-near (string->f64 "-1.25e2") -125.0 1e-12)
    (if (not (string=? (f64->string -0.0) "-0.0")) (raise "negzero") ())
    (if (!= (string->i64 "-987654") -987654) (raise "s2i") ())
    (if (not (string=? (string-trim "  hi  ") "hi")) (raise "trim") ())
    (let ((parts (string-split "a,b,c" ",")))
      (if (!= (vec-len parts) 3usize) (raise "split") ()))
    (if (!= (string-char-count "hello") 5usize) (raise "chars") ())
    (if (not (= (char->u32 (u32->char 65u32)) 65u32)) (raise "char") ())
    (println "STDLIB_MATH_OK")))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("stdlib_test{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run stdlib_test host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "STDLIB_MATH_OK");

    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_concurrency_scopes_channels_and_trampoline() {
    let tmp = TempDir::new();
    let src = tmp.0.join("conc_test.fl");
    fs::write(
        &src,
        r#"(module conc_test
  (import std::core (Option Some None))
  (export main)
  (defn main () Unit
    ; 1. Unbuffered rendezvous channel + structured task scope
    (let ((ch (the (Channel I64) (make-channel 0usize)))
          (sum (cell 0i64)))
      (with-task-scope (s)
        (let ((producer (scope-spawn s (fn () I64
                          (channel-send! ch 10)
                          (yield)
                          (channel-send! ch 32)
                          (channel-close! ch)
                          2)))
              (consumer (scope-spawn s (fn () I64
                          (let* ((a (channel-recv! ch))
                                 (b (channel-recv! ch))
                                 (closed-err (try (begin (channel-recv! ch) false) (catch (_ String) true))))
                            (if (not closed-err) (raise "expected-closed") ())
                            (cell-set! sum (+ a b))
                            (+ a b))))))
          (let ((p (await producer)) (c (await consumer)))
            (if (or (!= p 2) (!= c 42)) (raise "scope-chan") ()))))
      (if (!= (cell-get sum) 42) (raise "sum") ()))
    ; 2. Bounded channel + try-recv
    (let ((bch (the (Channel I64) (make-channel 2usize))))
      (channel-send! bch 7)
      (channel-send! bch 8)
      (if (!= (expect I64 (channel-try-recv! bch)) 7) (raise "tryrecv1") ())
      (if (!= (channel-recv! bch) 8) (raise "recv2") ()))
    ; 3. Sibling cancellation & first-error propagation + suspending try/catch
    (let ((caught (try
                    (with-task-scope (s)
                      (let ((t1 (scope-spawn s (fn () Unit (yield) (raise "boom"))))
                            (t2 (scope-spawn s (fn () Unit
                                  (loop ((i 0))
                                    (if (< i 50) (begin (yield) (check-cancelled!) (recur (+ i 1))) ()))))))
                        (await t1) (await t2) "ok"))
                    (catch (e String) e))))
      (if (not (string=? caught "boom")) (raise "cancel-err") ()))
    ; 4. 500-yield O(1)-stack trampoline stress
    (let ((cnt (cell 0i64)))
      (with-task-scope (s)
        (let ((a (scope-spawn s (fn () Unit
                   (loop ((i 0)) (if (< i 250) (begin (cell-set! cnt (+ (cell-get cnt) 1)) (yield) (recur (+ i 1))) ())))))
              (b (scope-spawn s (fn () Unit
                   (loop ((i 0)) (if (< i 250) (begin (cell-set! cnt (+ (cell-get cnt) 1)) (yield) (recur (+ i 1))) ()))))))
          (await a) (await b)))
      (if (!= (cell-get cnt) 500) (raise "yield500") ()))
    (println "CONC_OK")))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("conc_test{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run conc_test host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "CONC_OK");

    let wasm_bin = tmp.0.join("conc_test.wasm");
    build_target(&tmp.0, &src, "wasm32", &wasm_bin);
    let run_wasm = assert_ok(
        cli().args(["run", "--wasm", wasm_bin.to_str().unwrap()]).output().unwrap(),
        "run conc_test wasm32",
    );
    assert_eq!(String::from_utf8_lossy(&run_wasm.stdout).trim(), "CONC_OK");

    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_tcp_networking_and_os_ops() {
    let tmp = TempDir::new();
    let src = tmp.0.join("net_os_test.fl");
    fs::write(
        &src,
        r#"(module net_os_test
  (export main)
  (defn main () Unit
    ; 1. Loopback TCP listen/connect/accept/write/read/close
    (let* ((srv (tcp-listen "127.0.0.1:18947"))
           (cli (tcp-connect "127.0.0.1:18947"))
           (acc (tcp-accept srv)))
      (tcp-write cli "ping-flisp")
      (let ((got (tcp-read acc 64usize)))
        (if (not (string=? got "ping-flisp")) (raise "tcp-req") ()))
      (tcp-write acc "pong-flisp")
      (let ((rep (tcp-read cli 64usize)))
        (if (not (string=? rep "pong-flisp")) (raise "tcp-rep") ()))
      (handle-close! acc)
      (handle-close! cli)
      (handle-close! srv))
    ; 2. OS ops: cwd, dir-list, process-run, file-append, file-size, env-set!
    (let ((d (cwd)))
      (if (= (string-byte-len d) 0usize) (raise "cwd") ())
      (let ((entries (dir-list d)))
        (if (= (buffer-length entries) 0usize) (raise "dir-list") ())))
    (let ((out (process-run "echo PROC_OK")))
      (if (not (string-contains? out "PROC_OK")) (raise "proc") ()))
    (env-set! "FLISP_STANDALONE_TEST_VAR" "yes-42")
    (if (not (string=? (env-get "FLISP_STANDALONE_TEST_VAR") "yes-42")) (raise "env-set") ())
    (file-write "append_test.txt" "ab")
    (file-append "append_test.txt" "cde")
    (if (!= (file-size "append_test.txt") 5u64) (raise "fsize") ())
    (if (not (string=? (file-read "append_test.txt") "abcde")) (raise "fappend") ())
    (file-delete! "append_test.txt")
    (println "NET_OS_OK")))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("net_os_test{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).current_dir(&tmp.0).output().unwrap(), "run net_os_test host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "NET_OS_OK");

    let wasm_bin = tmp.0.join("net_os_test.wasm");
    build_target(&tmp.0, &src, "wasm32", &wasm_bin);
    let run_wasm = assert_ok(
        cli().current_dir(&tmp.0).args(["run", "--wasm", wasm_bin.to_str().unwrap()]).output().unwrap(),
        "run net_os_test wasm32",
    );
    assert_eq!(String::from_utf8_lossy(&run_wasm.stdout).trim(), "NET_OS_OK");

    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_runtime_reflection_vau_and_eval() {
    let tmp = TempDir::new();
    let src = tmp.0.join("reflect_test.fl");
    fs::write(
        &src,
        r#"(module reflect_test
  (export main)
  (defn double-it ((n I64)) I64 (* n 2))
  (defn main () Unit
    ; 1. vau + operate + capture-environment + calling compiled fn from eval
    (let ((my-if (vau (c t f) env Any
                   (if (expect Bool (eval c env)) (eval t env) (eval f env))))
          (x 21i64))
      (let ((res (expect I64 (operate my-if (capture-environment x double-it) (> x 10) (double-it x) 0))))
        (if (!= res 42i64) (raise "vau-operate") ())))
    ; 2. make-environment + env-define! + env-lookup + eval Datum
    (let ((env (make-environment)))
      (env-define! env (string->symbol "a") (box 19i64))
      (env-define! env (string->symbol "b") (box 23i64))
      (if (!= (expect I64 (env-lookup env (string->symbol "a"))) 19i64) (raise "lookup") ())
      (if (!= (expect I64 (eval '(+ a b) env)) 42i64) (raise "eval-datum") ()))
    ; 3. syntax->datum + datum->syntax + identifier? + free/bound-identifier=?
    (let* ((s1 (syntax foo))
           (s2 (datum->syntax s1 (syntax->datum s1))))
      (if (not (identifier? s1)) (raise "ident") ())
      (if (not (free-identifier=? s1 s2)) (raise "free-eq") ())
      (if (not (bound-identifier=? s1 s2)) (raise "bound-eq") ())
      (if (not (string=? (symbol->string (string->symbol "bar")) "bar")) (raise "sym") ()))
    (println "REFLECT_OK")))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("reflect_test{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run reflect_test host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "REFLECT_OK");

    let wasm_bin = tmp.0.join("reflect_test.wasm");
    build_target(&tmp.0, &src, "wasm32", &wasm_bin);
    let run_wasm = assert_ok(
        cli().args(["run", "--wasm", wasm_bin.to_str().unwrap()]).output().unwrap(),
        "run reflect_test wasm32",
    );
    assert_eq!(String::from_utf8_lossy(&run_wasm.stdout).trim(), "REFLECT_OK");

    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_sticky_immix_generational_gc() {
    let tmp = TempDir::new();
    let src = tmp.0.join("gc_test.fl");
    fs::write(
        &src,
        r#"(module gc_test
  (export main)
  (record Holder (mut msg String) (mut count I64))
  (defn main () Unit
    ; Promote Holder to mature space via major GC
    (let ((h (make-Holder "initial" 0i64)))
      (gc-collect!)
      ; Mutate mature Holder to point to freshly allocated young string (write barrier!)
      (set-Holder-msg! h (string-concat "young-" "survivor-42"))
      (set-Holder-count! h 123456789i64)
      ; Churn > 96 MiB across the 48 MiB Immix heap to force multiple minor + major collections
      (loop ((i 0usize) (acc 0u64))
        (if (< i 24576usize)
            (let ((tmp (the (Buffer U8) (make-zeroed-buffer 4096usize))))
              (buffer-set! tmp 0usize (as-u8 i))
              (recur (+ i 1usize) (+ acc (as-u64 (buffer-ref tmp 0usize)))))
            (if (= acc 0u64) (raise "acc") ())))
      (gc-collect!)
      (if (not (string=? (Holder-msg h) "young-survivor-42")) (raise "wb-lost") ())
      (if (!= (Holder-count h) 123456789i64) (raise "scalar-lost") ())
      (if (> (gc-live-bytes) 1048576u64) (raise "gc-leak") ())
      (println "STICKY_GC_OK"))))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("gc_test{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run gc_test host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "STICKY_GC_OK");

    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_immix_opportunistic_evacuation() {
    let tmp = TempDir::new();
    let src = tmp.0.join("evac_test.fl");
    fs::write(
        &src,
        r#"(module evac_test
  (export main)
  (defn make-tag ((i USize)) String
    (string-concat "evac-payload-item-number-" (u64->string (as-u64 i))))
  (defn fill-and-fragment ((buf (Buffer String)) (hashes (Buffer U64)) (n USize)) Unit
    (let ((i (cell 0usize)))
      (while (< (cell-get i) n)
        (let* ((idx (cell-get i))
               (s (make-tag idx)))
          (buffer-set! buf idx s)
          (buffer-set! hashes idx (identity-hash s))
          (cell-set! i (+ idx 1usize)))))
    (buffer-set! buf 39999usize (buffer-ref buf 20000usize))
    (let ((j (cell 1usize)))
      (while (< (cell-get j) 39999usize)
        (let ((idx (cell-get j)))
          (buffer-set! buf idx "")
          (cell-set! j (+ idx 2usize))))))
  (defn count-hash-mismatches ((buf (Buffer String)) (hashes (Buffer U64))) U64
    (let ((i (cell 0usize)) (bad (cell 0u64)))
      (while (< (cell-get i) 39999usize)
        (let ((idx (cell-get i)))
          (if (!= (identity-hash (buffer-ref buf idx)) (buffer-ref hashes idx))
            (cell-set! bad (+ (cell-get bad) 1u64)) ())
          (cell-set! i (+ idx 2usize))))
      (cell-get bad)))
  (defn verify-buf ((buf (Buffer String))) U64
    (if (not (identical? (buffer-ref buf 20000usize) (buffer-ref buf 39999usize)))
      10u64
      (let ((i (cell 0usize)) (bad (cell 0u64)))
        (while (< (cell-get i) 39999usize)
          (let ((idx (cell-get i)))
            (if (not (string=? (buffer-ref buf idx) (make-tag idx)))
              (cell-set! bad (+ (cell-get bad) 1u64)) ())
            (cell-set! i (+ idx 2usize))))
        (cell-get bad))))
  (defn main () Unit
    (let* ((n 40000usize)
           (buf (make-buffer n ""))
           (hashes (make-buffer n 0u64)))
      (fill-and-fragment buf hashes n)
      (let ((before1 (gc-live-bytes)))
        (gc-collect!)
        (let ((after1 (gc-live-bytes))
              (hm1 (count-hash-mismatches buf hashes))
              (bad1 (verify-buf buf)))
          (if (or (>= after1 before1) (> hm1 0u64) (> bad1 0u64))
            (raise "evac1 failed") ())
          (fill-and-fragment buf hashes n)
          (let ((before2 (gc-live-bytes)))
            (gc-collect!)
            (let ((after2 (gc-live-bytes))
                  (hm2 (count-hash-mismatches buf hashes))
                  (bad2 (verify-buf buf)))
              (if (or (>= after2 before2) (> hm2 0u64) (> bad2 0u64))
                (raise "evac2 failed") ())
              (println "EVAC_COMPACT_OK"))))))))
"#,
    )
    .unwrap();
    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("evac_test{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run evac_test");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "EVAC_COMPACT_OK");
    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_parallel_os_thread_isolates_and_wx_jit_eval() {
    let tmp = TempDir::new();
    let src = tmp.0.join("mt_jit_test.fl");
    fs::write(
        &src,
        r#"(module mt_jit_test
  (export main)
  (defn fib ((n I64)) I64
    (if (< n 2) n (+ (fib (- n 1)) (fib (- n 2)))))
  (defn main () Unit
    ;; 1. Parallel OS-thread isolates + thread-safe channel handoff
    (let* ((ch (the (Channel I64) (make-channel 4usize)))
           (t1 (spawn-isolate (fn ()
                 (let ((r (fib 28)))
                   (channel-send! ch r)
                   (+ r 1000)))))
           (t2 (spawn-isolate (fn ()
                 (let ((s (string-concat "iso-" (i64->string (fib 27)))))
                   (channel-send! ch (as-i64 (string-byte-len s)))
                   (fib 26)))))
           (c1 (channel-recv! ch))
           (c2 (channel-recv! ch))
           (r1 (await t1))
           (r2 (await t2)))
      (if (!= r1 (+ 317811 1000)) (raise "isolate1 mismatch") ())
      (if (!= r2 121393) (raise "isolate2 mismatch") ())
      (if (!= (+ c1 c2) (+ 317811 10)) (raise "channel sum mismatch") ()))

    ;; 2. Strict W^X native machine-code / WasmGC binary JIT compilation in `eval`
    (let ((env (make-environment)))
      (env-define! env (string->symbol "limit") (box 100000))
      (env-define! env (string->symbol "offset") (box -7))
      (let* ((sum (expect I64 (eval '(loop ((i 0) (acc 0))
                                       (if (< i limit)
                                           (recur (+ i 1) (+ acc i))
                                           (+ acc offset)))
                                    env)))
             (neg (expect I64 (eval '(- 10 52) env)))
             (cmp (expect Bool (eval '(< (* 6 7) 100) env))))
        (if (!= sum 4999949993) (raise "jit loop mismatch") ())
        (if (!= neg -42) (raise "jit neg mismatch") ())
        (if (not cmp) (raise "jit cmp mismatch") ())
        (println "MT_WX_JIT_OK")))))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("mt_jit_test{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run mt_jit_test host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "MT_WX_JIT_OK");

    // Also test WasmGC dynamic WebAssembly binary module JIT execution (`case 40`)!
    let wasm_bin = tmp.0.join("mt_jit_test.wasm");
    build_target(&tmp.0, &src, "wasm32", &wasm_bin);
    let run_wasm = assert_ok(
        cli().args(["run", "--wasm", wasm_bin.to_str().unwrap()]).output().unwrap(),
        "run mt_jit_test wasm32",
    );
    assert_eq!(String::from_utf8_lossy(&run_wasm.stdout).trim(), "MT_WX_JIT_OK");

    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_multi_isolate_parallel_gc_stress_and_transfer_slabs() {
    let tmp = TempDir::new();
    let src = tmp.0.join("iso_stress.fl");
    fs::write(
        &src,
        r#"(module iso_stress
  (export main)
  (record Payload (tag String) (sum I64) (big BigInt) (buf (FrozenBuffer I64)))

  (defn churn-and-build ((id I64)) Payload
    ;; Allocate enough strings/records inside each worker's private hardware-TLS Immix arena
    ;; to trigger concurrent Sticky-Immix minor + Major Evacuating GC across 4 OS threads!
    (let ((acc (loop ((i 0) (s 0))
                 (if (< i 12000)
                     (let ((tmp (string-concat "w-" (i64->string (+ (* id 100000) i)))))
                       (recur (+ i 1) (+ s (as-i64 (string-byte-len tmp)))))
                     s)))
          (b (make-buffer 4usize 0)))
      (buffer-set! b 0usize id)
      (buffer-set! b 1usize (* id 10))
      (buffer-set! b 2usize (* id 100))
      (buffer-set! b 3usize acc)
      (make-Payload (string-concat "worker-" (i64->string id))
                    acc
                    (+ (i64->bigint 1000000000000000000) (i64->bigint id))
                    (freeze-buffer b))))

  (defn main () Unit
    (let* ((ch (the (Channel Payload) (make-channel 8usize)))
           (t1 (spawn-isolate (fn ()
                 (let ((p (churn-and-build 1)))
                   (channel-send! ch p)
                   (churn-and-build 11)))))
           (t2 (spawn-isolate (fn ()
                 (let ((p (churn-and-build 2)))
                   (channel-send! ch p)
                   (churn-and-build 12)))))
           (t3 (spawn-isolate (fn ()
                 (let ((p (churn-and-build 3)))
                   (channel-send! ch p)
                   (churn-and-build 13)))))
           (t4 (spawn-isolate (fn ()
                 (let ((p (churn-and-build 4)))
                   (channel-send! ch p)
                   (churn-and-build 14)))))
           ;; Await all 4 isolates first so their private OS arenas are fully reclaimed,
           ;; then verify both awaited Payloads and queued channel Payloads survived via transfer slabs!
           (r1 (await t1))
           (r2 (await t2))
           (r3 (await t3))
           (r4 (await t4))
           (c1 (channel-recv! ch))
           (c2 (channel-recv! ch))
           (c3 (channel-recv! ch))
           (c4 (channel-recv! ch)))
      (if (not (string=? (Payload-tag r1) "worker-11")) (raise "r1 tag") ())
      (if (not (string=? (Payload-tag r2) "worker-12")) (raise "r2 tag") ())
      (if (not (string=? (Payload-tag r3) "worker-13")) (raise "r3 tag") ())
      (if (not (string=? (Payload-tag r4) "worker-14")) (raise "r4 tag") ())
      (if (!= (frozen-ref (Payload-buf r3) 2usize) 1300) (raise "r3 buf") ())
      (if (not (= (Payload-big r4) (i64->bigint 1000000000000000014))) (raise "r4 big") ())
      (let ((chan-id-sum (+ (+ (frozen-ref (Payload-buf c1) 0usize)
                               (frozen-ref (Payload-buf c2) 0usize))
                            (+ (frozen-ref (Payload-buf c3) 0usize)
                               (frozen-ref (Payload-buf c4) 0usize)))))
        (if (!= chan-id-sum 10) (raise "chan id sum mismatch") ())
        (println "ISO_GC_STRESS_OK")))))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("iso_stress{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run iso_stress host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "ISO_GC_STRESS_OK");

    let wasm_bin = tmp.0.join("iso_stress.wasm");
    build_target(&tmp.0, &src, "wasm32", &wasm_bin);
    let run_wasm = assert_ok(
        cli().args(["run", "--wasm", wasm_bin.to_str().unwrap()]).output().unwrap(),
        "run iso_stress wasm32",
    );
    assert_eq!(String::from_utf8_lossy(&run_wasm.stdout).trim(), "ISO_GC_STRESS_OK");

    verify_cross_elfs(&tmp.0, &src);
}

#[test]
fn standalone_full_language_wx_jit_eval() {
    let tmp = TempDir::new();
    let src = tmp.0.join("full_jit_eval.fl");
    fs::write(
        &src,
        r#"(module full_jit_eval
  (export main)
  (defn main () Unit
    (let ((env (make-environment)))
      ;; 1. Closures capturing outer lexical variables + higher-order call
      (let ((r1 (expect I64 (eval '(let ((base 100))
                                     (let ((f (fn ((x I64) (y I64)) I64 (+ base (* x y)))))
                                       (f 6 7)))
                                  env))))
        (if (!= r1 142) (raise "eval closure mismatch") ()))

      ;; 2. Recursive `def` + `fn`
      (eval '(def fact (fn ((n I64)) I64 (if (<= n 1) 1 (* n (fact (- n 1)))))) env)
      (let ((r2 (expect I64 (eval '(fact 7) env))))
        (if (!= r2 5040) (raise "eval recursion mismatch") ()))

      ;; 3. Exception handling (`try`/`catch`/`raise`)
      (let ((r3 (expect I64 (eval '(try (begin (raise 99) 0)
                                     (catch (e I64) (+ e 1)))
                                  env))))
        (if (!= r3 100) (raise "eval try/catch mismatch") ()))

      ;; 4. Strings (`string-concat`, `string=?`, `string-byte-len`)
      (let ((r4 (expect I64 (eval '(let ((s (string-concat "flisp-" "jit")))
                                     (if (string=? s "flisp-jit")
                                         (as-i64 (string-byte-len s))
                                         -1))
                                  env))))
        (if (!= r4 9) (raise "eval string mismatch") ()))

      ;; 5. Mutable `cell` (`cell`, `cell-get`, `cell-set!`)
      (let ((r5 (expect I64 (eval '(let ((c (cell 10)))
                                     (cell-set! c (+ (cell-get c) 32))
                                     (cell-get c))
                                  env))))
        (if (!= r5 42) (raise "eval cell mismatch") ()))

      ;; 6. Dynamic buffers (`make-buffer`, `buffer-length`, `buffer-ref`, `buffer-set!`)
      (let ((r6 (expect I64 (eval '(let ((b (make-buffer 4usize 5)))
                                     (buffer-set! b 2usize 77)
                                     (+ (as-i64 (buffer-length b)) (+ (buffer-ref b 0usize) (buffer-ref b 2usize))))
                                  env))))
        (if (!= r6 86) (raise "eval buffer mismatch") ()))

      ;; 7. Real typed records (`record`, `make-Point`, `set-Point-y!`, field getters)
      (eval '(record Point (x I64) (mut y I64)) env)
      (let ((r7 (expect I64 (eval '(let ((rec (make-Point 10 20)))
                                     (set-Point-y! rec 30)
                                     (+ (Point-x rec) (Point-y rec)))
                                  env))))
        (if (!= r7 40) (raise "eval record mismatch") ()))

      ;; 8. Operatives (`vau` / `operate` invoking full-compiler `eval`)
      (let ((my-if (vau (c t e) dyn Any
                     (if (expect Bool (eval c dyn)) (eval t dyn) (eval e dyn)))))
        (env-define! env (string->symbol "my-if") (box my-if))
        (let ((r8 (expect I64 (eval '(my-if (< 1 2) (+ 20 22) (raise "dead")) env))))
          (if (!= r8 42) (raise "eval vau mismatch") ())))

      (println "FULL_JIT_EVAL_OK"))))
"#,
    )
    .unwrap();

    let (host, ext) = host_target_and_ext();
    let host_bin = tmp.0.join(format!("full_jit_eval{ext}"));
    build_target(&tmp.0, &src, host, &host_bin);
    let run = assert_ok(Command::new(&host_bin).output().unwrap(), "run full_jit_eval host");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), "FULL_JIT_EVAL_OK");

    let wasm_bin = tmp.0.join("full_jit_eval.wasm");
    build_target(&tmp.0, &src, "wasm32", &wasm_bin);
    let run_wasm = assert_ok(
        cli().args(["run", "--wasm", wasm_bin.to_str().unwrap()]).output().unwrap(),
        "run full_jit_eval wasm32",
    );
    assert_eq!(String::from_utf8_lossy(&run_wasm.stdout).trim(), "FULL_JIT_EVAL_OK");

    verify_cross_elfs(&tmp.0, &src);
}

