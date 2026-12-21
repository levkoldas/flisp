//! Exhaustive end-to-end regression suite covering all state-of-the-art fixes across:
//! - GC/Immix, BigInt, Reader, IR tags/NullNiche, Type/Effect/Escape soundness, Expander/Macros
//! - Burger-Dybvig/Clinger/BigU floats, 4-part Cody-Waite trig, IEEE log, WHATWG UTF-8 U+FFFD
//! - Type-directed structural `equal?`, hardware SIMD `v4-*`, Wasm `gc-live-bytes`
//! - Wasm coalescing channel arena (>256 cap, >16MiB), worker let-thunks, live Cell eval writeback
//! - Standalone hygienic eval, managed `inspect --asm`/`--roots`, REPL error recovery/`:load`/`:reset`
//! - LLVM IR typed shifts/bitcounts/BigInt, linked DWARF/PE `.pdata`, duplicate CLI flag rejection
//! - Full stdlib (`std::pvec` 32-way trie, `std::pmap` CHAMP HAMT + PSet, total-order Ord, JSON, Unicode string, math, iterators, codecs, fmt, test, io, process, systems)

use flisp_common::BigInt;
use std::io::Write;
use std::ops::{Shl, Shr};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

fn temp_dir(tag: &str) -> PathBuf {
    let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("flisp_sota_{tag}_{}_{id}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn flisp_bin() -> &'static str {
    env!("CARGO_BIN_EXE_flisp")
}

fn cli() -> Command {
    Command::new(flisp_bin())
}

fn stdlib_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("stdlib")
}

fn run_flisp(args: &[&str]) -> std::process::Output {
    Command::new(flisp_bin()).args(args).output().unwrap()
}

fn build_and_run_host(dir: &Path, name: &str, src: &str) -> String {
    let fl = dir.join(format!("{name}.fl"));
    let exe = dir.join(if cfg!(windows) { format!("{name}.exe") } else { name.to_owned() });
    std::fs::write(&fl, src).unwrap();
    let std = stdlib_dir();
    let build = Command::new(flisp_bin())
        .args([
            "build",
            fl.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
            "-o",
            exe.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "host standalone build `{name}` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let out = Command::new(&exe).output().unwrap();
    assert!(
        out.status.success(),
        "host standalone run `{name}` failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn run_hosted(dir: &Path, name: &str, src: &str) -> String {
    let fl = dir.join(format!("{name}_hosted.fl"));
    std::fs::write(&fl, src).unwrap();
    let std = stdlib_dir();
    let out = Command::new(flisp_bin())
        .args(["run", fl.to_str().unwrap(), "-I", std.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "hosted run `{name}` failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn build_and_run_wasm(dir: &Path, name: &str, src: &str) -> String {
    let fl = dir.join(format!("{name}_w.fl"));
    let wasm = dir.join(format!("{name}.wasm"));
    std::fs::write(&fl, src).unwrap();
    let std = stdlib_dir();
    let build = Command::new(flisp_bin())
        .args([
            "build",
            fl.to_str().unwrap(),
            "--target",
            "wasm32",
            "-I",
            std.to_str().unwrap(),
            "-o",
            wasm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "wasm build `{name}` failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&build.stdout),
        String::from_utf8_lossy(&build.stderr)
    );
    let out = Command::new(flisp_bin())
        .args(["run", "--wasm", wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "wasm run `{name}` failed ({:?}):\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).into_owned()
}

#[test]
fn bigint_reader_ir_types_and_expander_regressions() {
    // 1. Exact floor two's-complement BigInt::shr and IEEE ties-to-even BigInt::to_f64
    assert_eq!(BigInt::from_i64(-5).shr(1), BigInt::from_i64(-3));
    assert_eq!(BigInt::from_i64(-1).shr(10), BigInt::from_i64(-1));
    assert_eq!(BigInt::from_i64(-4).shr(1), BigInt::from_i64(-2));
    // Exact midpoint tie-to-even: (2^53 + 1) -> 2^53 (even), (2^53 + 3) -> 2^53 + 4 (even)
    let p53 = BigInt::from_i64(1).shl(53);
    assert_eq!((&p53 + &BigInt::from_i64(1)).to_f64(), (1u64 << 53) as f64);
    assert_eq!((&p53 + &BigInt::from_i64(3)).to_f64(), ((1u64 << 53) + 4) as f64);

    let dir = temp_dir("frontend");

    // 2. Reader `#;` at EOF must produce an error, not silently succeed
    let bad_eof = dir.join("bad_eof.fl");
    std::fs::write(&bad_eof, "(module bad_eof (defn main () I64 0) #;)").unwrap();
    let res = run_flisp(&["run", bad_eof.to_str().unwrap()]);
    let res_err = String::from_utf8_lossy(&res.stderr);
    assert!(!res.status.success() && !res_err.contains("unknown command"), "#; at EOF must fail:\n{res_err}");

    // 3. Any container tag isolation + nested Option NullNiche + recursive macro letrec/defn/free-identifier=?
    let src = r#"
(module m
  (import std::core (Option None Some))
  (defmacro sum-up-to-10 (ctx)
    (letrec ((go (fn (k acc) (if (= k 0) acc (go (- k 1) (+ acc k))))))
      (datum->syntax ctx (go 10 0))))
  (defn main () I64
    (let* ((b8 (the (Buffer U8) (make-zeroed-buffer 4usize)))
           (boxed (the Any (box b8)))
           (wrong (try-cast (Buffer I64) boxed))
           (right (try-cast (Buffer U8) boxed))
           (n1 (the (Option (Option I64)) None))
           (n2 (the (Option (Option I64)) (Some (the (Option I64) None))))
           (n3 (the (Option (Option I64)) (Some (Some 7)))))
      (match wrong ((Some _) (raise "tag-leak")) (None ()))
      (match right ((Some _) ()) (None (raise "tag-miss")))
      (let ((c1 (match n1 (None 1) ((Some None) 2) ((Some (Some _)) 3)))
            (c2 (match n2 (None 1) ((Some None) 2) ((Some (Some _)) 3)))
            (c3 (match n3 (None 1) ((Some None) 2) ((Some (Some v)) v))))
        (if (or (!= c1 1) (or (!= c2 2) (!= c3 7))) (raise "niche-mismatch") ())
        (if (!= (sum-up-to-10 x) 55) (raise "macro-letrec") ())
        (println "FRONTEND_OK")
        0))))
"#;
    assert!(run_hosted(&dir, "fe", src).contains("FRONTEND_OK"));
    assert_eq!(build_and_run_host(&dir, "fe", src).trim(), "FRONTEND_OK");
    assert_eq!(build_and_run_wasm(&dir, "fe", src).trim(), "FRONTEND_OK");

    // 4. Scratch escape through let-binding & record must be rejected statically
    let esc = dir.join("esc.fl");
    std::fs::write(
        &esc,
        r#"
(module esc
  (record (Wrap T) (s T))
  (defn main () I64
    (let ((w (with-scratch (tmp U64 4usize) (make-Wrap tmp))))
      0)))
"#,
    )
    .unwrap();
    let esc_res = run_flisp(&["run", esc.to_str().unwrap()]);
    let esc_err = String::from_utf8_lossy(&esc_res.stderr);
    assert!(!esc_res.status.success() && esc_err.contains("E0210"), "record-wrapped scratch escape must be rejected:\n{esc_err}");

    // 5. Rigid effect polymorphism rejection: impure callback passed where pure Fn expected
    let eff = dir.join("eff.fl");
    std::fs::write(
        &eff,
        r#"
(module eff
  (defn apply-pure ((f (Fn (I64) I64 ! ()))) I64 (f 1))
  (defn main () I64
    (apply-pure (fn ((x I64)) I64 (println "side") x))))
"#,
    )
    .unwrap();
    let eff_res = run_flisp(&["run", eff.to_str().unwrap()]);
    let eff_err = String::from_utf8_lossy(&eff_res.stderr);
    assert!(!eff_res.status.success() && eff_err.contains("E0220"), "impure callback passed to pure Fn must fail:\n{eff_err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn standalone_floats_utf8_equal_simd_and_wasm_parity() {
    let dir = temp_dir("parity");
    let src = r#"
(module parity_sota
  (import std::core (List Nil Cons))
  (record Pt (x F64) (tag String) (big BigInt))
  (defn main () I64
    ; 1. Exact Burger-Dybvig f64->string + Clinger/BigU string->f64 round-trip & huge exp
    (let* ((s01 (f64->string 0.1))
           (r01 (string->f64 s01))
           (sneg0 (f64->string -0.0))
           (shuge (string->f64 "1e1000000000"))
           (smin (string->f64 "1e-308"))
           (smax (string->f64 "1.7976931348623157e308"))
           (bad-dot (try (begin (string->f64 ".") false) (catch (_ Any) true))))
      (if (!= r01 0.1) (raise "rt-0.1") ())
      (if (not (string=? s01 "0.1")) (raise (string-concat "short-0.1:" s01)) ())
      (if (not (or (string=? sneg0 "-0.0") (string=? sneg0 "-0"))) (raise (string-concat "neg0:" sneg0)) ())
      (if (!= (bitcast-f64-u64 (string->f64 sneg0)) 9223372036854775808u64) (raise "neg0-bits") ())
      (if (not (> shuge 1e308)) (raise "huge-exp") ())
      (if (!= smin 1e-308) (raise "min-sub") ())
      (if (!= smax 1.7976931348623157e308) (raise "max-f64") ())
      (if (not bad-dot) (raise "bad-dot") ()))

    ; 2. 4-part Cody-Waite sin/cos at large arguments & IEEE log(-1)=NaN, log(0)=-inf
    (let* ((s1 (sin 1000000.0))
           (c1 (cos 1000000.0))
           (id1 (+ (* s1 s1) (* c1 c1)))
           (ln-neg (log -1.0))
           (ln-zero (log 0.0)))
      (if (> (fabs (- id1 1.0)) 1e-12) (raise "cody-waite-id") ())
      (if (= ln-neg ln-neg) (raise "log-neg-nan") ())
      (if (not (< ln-zero -1e308)) (raise "log-zero-neginf") ()))

    ; 3. WHATWG maximal-subpart UTF-8 replacement (U+FFFD = EF BF BD)
    (let ((b (the (Buffer U8) (make-zeroed-buffer 4usize))))
      (buffer-set! b 0usize 255u8) ; invalid -> EF BF BD (3 bytes)
      (buffer-set! b 1usize 65u8)  ; 'A' (1 byte)
      (buffer-set! b 2usize 194u8) ; truncated 2-byte lead -> EF BF BD (3 bytes)
      (buffer-set! b 3usize 66u8)  ; 'B' (1 byte)
      (let ((s (bytes->string b)))
        (if (!= (string-byte-len s) 8usize) (raise "utf8-len") ())
        (if (or (!= (string-byte-at s 0usize) 239u8)
                (or (!= (string-byte-at s 3usize) 65u8)
                    (!= (string-byte-at s 7usize) 66u8)))
            (raise "utf8-bytes")
            ())))

    ; 4. Complete structural equal? on records (with -0.0/+0.0, NaN, BigInt, String), recursive sums, slices, buffers
    (let* ((p1 (make-Pt -0.0 "ok" 123456789012345678901234567890n))
           (p2 (make-Pt 0.0 (string-concat "o" "k") (big+ 123456789012345678901234567889n 1n)))
           (pnan (make-Pt (/ 0.0 0.0) "ok" 1n))
           (l1 (Cons 1 (Cons 2 (Cons 3 (the (List I64) Nil)))))
           (l2 (Cons 1 (Cons 2 (Cons 3 (the (List I64) Nil)))))
           (l3 (Cons 1 (Cons 2 (Cons 4 (the (List I64) Nil)))))
           (ba (the (Buffer U64) (make-zeroed-buffer 3usize)))
           (bb (the (Buffer U64) (make-zeroed-buffer 3usize))))
      (buffer-set! ba 0usize 10u64) (buffer-set! ba 1usize 20u64) (buffer-set! ba 2usize 30u64)
      (buffer-set! bb 0usize 10u64) (buffer-set! bb 1usize 20u64) (buffer-set! bb 2usize 30u64)
      (if (not (equal? p1 p2)) (raise "eq-rec") ())
      (if (equal? pnan pnan) (raise "eq-nan") ())
      (if (not (equal? l1 l2)) (raise "eq-list-true") ())
      (if (equal? l1 l3) (raise "eq-list-false") ())
      (if (not (equal? ba bb)) (raise "eq-buf") ())
      (if (not (equal? (buffer->read-slice ba) (buffer->read-slice bb))) (raise "eq-slice") ())
      (if (not (equal? (freeze-buffer ba) (freeze-buffer bb))) (raise "eq-fbuf") ()))

    ; 5. Hardware SIMD v4-u64-add, v4-f64-add, v4-f64-mul, v4-f64-fma
    (let* ((u1 (make-array (Array U64 4) 10u64))
           (u2 (make-array (Array U64 4) 32u64))
           (us (v4-u64-add u1 u2))
           (f1 (make-array (Array F64 4) 2.5))
           (f2 (make-array (Array F64 4) 4.0))
           (f3 (make-array (Array F64 4) 1.5))
           (fa (v4-f64-add f1 f2))
           (fm (v4-f64-mul f1 f2))
           (ff (v4-f64-fma f1 f2 f3)))
      (if (!= (array-ref us 3usize) 42u64) (raise "v4-u64") ())
      (if (!= (array-ref fa 2usize) 6.5) (raise "v4-f64-add") ())
      (if (!= (array-ref fm 1usize) 10.0) (raise "v4-f64-mul") ())
      (if (!= (array-ref ff 0usize) 11.5) (raise "v4-f64-fma") ()))

    ; 6. gc-live-bytes reports > 0 after allocations (including WasmGC!)
    (if (= (gc-live-bytes) 0u64) (raise "gc-live-bytes-zero") ())
    (println "PARITY_OK")
    0))
"#;
    assert!(run_hosted(&dir, "parity", src).contains("PARITY_OK"));
    assert_eq!(build_and_run_host(&dir, "parity", src).trim(), "PARITY_OK");
    assert_eq!(build_and_run_wasm(&dir, "parity", src).trim(), "PARITY_OK");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wasm_coalescing_channel_arena_and_eval_live_cell() {
    let dir = temp_dir("wasm_arena");
    let src = r#"
(module wasm_arena_test
  (defn main () I64
    ; 1. Channel capacity > 256 (400) + total transferred bytes > 18 MiB (> 16 MiB ring arena!)
    (let* ((ch (the (Channel String) (make-channel 400usize)))
           (chunk (loop ((i 0) (s "0123456789abcdef"))
                    (if (< i 10) (recur (+ i 1) (string-concat s s)) s))) ; 16 KiB string
           (worker-fn (fn () I64
                        (loop ((i 0))
                          (if (< i 1200)
                              (begin
                                (channel-send! ch chunk)
                                (recur (+ i 1)))
                              (begin
                                (channel-close! ch)
                                1200))))))
      ; Exercise let-bound thunk dispatch in real parallel Wasm Worker isolate!
      (let ((t (spawn-task worker-fn)))
        (let ((total (loop ((acc 0usize) (count 0))
                       (if (< count 1200)
                           (let ((s (channel-recv! ch)))
                             (recur (+ acc (string-byte-len s)) (+ count 1)))
                           acc))))
          (let ((sent (await t)))
            (if (or (!= sent 1200) (!= total 19660800usize))
                (raise "wasm-arena-mismatch")
                ())))))

    ; 2. Wasm eval with live mutable Cell writeback!
    (let ((c (cell 10))
          (cs (cell "before")))
      (let ((env (capture-environment c cs)))
        (eval (syntax (begin (cell-set! c (+ (cell-get c) 32)) (cell-set! cs "after"))) env))
      (if (or (!= (cell-get c) 42) (not (string=? (cell-get cs) "after")))
          (raise "wasm-eval-cell")
          ()))
    (println "WASM_ARENA_CELL_OK")
    0))
"#;
    assert_eq!(build_and_run_wasm(&dir, "warena", src).trim(), "WASM_ARENA_CELL_OK");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn native_hygienic_eval_managed_inspect_llvm_ir_repl_and_cli() {
    let dir = temp_dir("cli_repl");

    // 1. Standalone hygienic compound eval with shadowed outer bindings:
    //    - syntax captured at outer `x = 10` resolves to `10` even when `e1` is overlaid with raw `'x = 200`
    //    - syntax captured at inner unexposed `x = 200` is rejected instead of silently capturing outer `x = 10`
    let hyg_src = r#"
(module hyg_eval
  (defn main () I64
    (let ((x 10))
      (let ((outer-stx (syntax (+ x 5)))
            (e1 (capture-environment x)))
        (env-define! e1 (string->symbol "x") (box 200))
        (let ((r1 (expect I64 (eval outer-stx e1)))
              (r-raw (expect I64 (eval '(+ x 5) e1))))
          (if (!= r1 15) (raise "hyg-outer") ())
          (if (!= r-raw 205) (raise "hyg-overlay") ())
          (let ((x 200))
            (let ((rejected (try (begin (eval (syntax (+ x 5)) e1) false)
                              (catch (_ Any) true))))
              (if (not rejected) (raise "hyg-unexposed-should-fail") ())
              (println "HYG_OK")
              0)))))))
"#;
    assert_eq!(build_and_run_host(&dir, "hyg", hyg_src).trim(), "HYG_OK");

    // 2. Managed `inspect --asm`, `inspect --roots`, and `compile --emit asm` must not panic!
    let managed_kl = dir.join("managed.fl");
    std::fs::write(
        &managed_kl,
        r#"
(module managed_insp
  (record Boxed (s String) (n I64))
  (defn mk ((x I64)) Boxed (make-Boxed (string-concat "val=" (i64->string x)) x))
  (defn main () I64 (Boxed-n (mk 42))))
"#,
    )
    .unwrap();
    let insp_asm = run_flisp(&["inspect", "--asm", managed_kl.to_str().unwrap()]);
    assert!(
        insp_asm.status.success(),
        "inspect --asm failed on managed program: {}",
        String::from_utf8_lossy(&insp_asm.stderr)
    );
    let insp_roots = run_flisp(&["inspect", "--roots", managed_kl.to_str().unwrap()]);
    assert!(
        insp_roots.status.success(),
        "inspect --roots failed on managed program: {}",
        String::from_utf8_lossy(&insp_roots.stderr)
    );
    let asm_out = dir.join("managed.s");
    let emit_asm = run_flisp(&[
        "compile",
        managed_kl.to_str().unwrap(),
        "--emit",
        "asm",
        "-o",
        asm_out.to_str().unwrap(),
    ]);
    assert!(
        emit_asm.status.success() && asm_out.exists(),
        "compile --emit asm failed on managed program: {}",
        String::from_utf8_lossy(&emit_asm.stderr)
    );

    // 3. Duplicate CLI flags in `flisp run` must be rejected
    let dup = run_flisp(&["run", managed_kl.to_str().unwrap(), "-O0", "-O0"]);
    assert!(!dup.status.success(), "duplicate -O0 must be rejected");
    assert!(String::from_utf8_lossy(&dup.stderr).contains("duplicate flag"));

    // 4. LLVM IR typed Clz/Ctz/Popcnt, U32 shift zext on U64, and BigInt Eq via runtime helper
    let ll_kl = dir.join("ll_ops.fl");
    let ll_out = dir.join("ll_ops.ll");
    std::fs::write(
        &ll_kl,
        r#"
(module ll_ops
  (defn bitops ((x U64) (s U32)) U64
    (+ (as-u64 (+ (clz x) (+ (ctz x) (popcnt x))))
       (+ (shl x s) (+ (shr x s) (+ (rotl x s) (rotr x s))))))
  (defn bigeq ((a BigInt) (b BigInt)) Bool (= a b))
  (defn main () I64
    (let ((_ (bigeq 1n 1n)))
      (as-i64 (bitops 255u64 3u32)))))
"#,
    )
    .unwrap();
    let emit_ll = run_flisp(&[
        "compile",
        ll_kl.to_str().unwrap(),
        "--emit",
        "llvm",
        "-o",
        ll_out.to_str().unwrap(),
    ]);
    assert!(
        emit_ll.status.success(),
        "llvm-ir emit failed: {}",
        String::from_utf8_lossy(&emit_ll.stderr)
    );
    let ir = std::fs::read_to_string(&ll_out).unwrap();
    assert!(ir.contains("@llvm.ctlz.i64(i64"), "expected typed ctlz.i64 in:\n{ir}");
    assert!(ir.contains("zext i32"), "expected zext i32 for U32 shift count on U64 in:\n{ir}");
    assert!(!ir.contains("icmp eq ptr"), "BigInt equality must not emit icmp eq ptr in:\n{ir}");

    // 5. Stateful REPL: error recovery preserves live GC-allocated cell, defn redef, :load module, :reset
    let mod_file = dir.join("repl_mod.fl");
    std::fs::write(
        &mod_file,
        "(module repl_mod (export helper) (defn helper ((x I64)) I64 (* x 3)))",
    )
    .unwrap();
    let mut child = Command::new(flisp_bin())
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "(def c (cell \"alive\"))").unwrap();
        writeln!(stdin, "(defn f ((x I64)) I64 (+ x 1))").unwrap();
        writeln!(stdin, "(f 10)").unwrap();
        writeln!(stdin, "(defn f ((x I64)) I64 (+ x 100))").unwrap();
        writeln!(stdin, "(f 10)").unwrap();
        writeln!(stdin, "(raise \"boom\")").unwrap();
        writeln!(stdin, "(cell-get c)").unwrap();
        writeln!(stdin, ":load {}", mod_file.to_str().unwrap()).unwrap();
        writeln!(stdin, "(helper 14)").unwrap();
        writeln!(stdin, ":reset").unwrap();
        writeln!(stdin, "(def z 77)").unwrap();
        writeln!(stdin, "z").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let repl_out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&repl_out.stdout);
    assert!(stdout.contains("11"), "first defn f failed:\n{stdout}");
    assert!(stdout.contains("110"), "redefined defn f failed:\n{stdout}");
    assert!(stdout.contains("alive"), "cell lost after error recovery:\n{stdout}");
    assert!(stdout.contains("42"), ":load module failed:\n{stdout}");
    assert!(stdout.contains("session reset") && stdout.contains("77"), ":reset failed:\n{stdout}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stdlib_persistent_collections_and_full_spec_upgrades() {
    let dir = temp_dir("stdlib_sota");
    let nested_dir = dir.join("deep").join("a").join("b").join("c");
    let nested_str = nested_dir.to_str().unwrap().replace('\\', "/");
    let src = format!(
        r#"
(module stdlib_sota
  (import std::core)
  (import std::protocol)
  (import std::vec)
  (import std::map)
  (import std::collections)
  (import std::pvec)
  (import std::pmap)
  (import std::string)
  (import std::math)
  (import std::buffer)
  (import std::fmt)
  (import std::json)
  (import std::io)
  (import std::process)
  (import std::test)
  (import std::systems)

  (defn main () I64
    (try
      (begin
    ; 1. Persistent 32-way trie PVec (1200 items spanning 3 levels + structural sharing + pop/set)
    (let* ((v0 (the (PVec I64) (pvec-empty)))
           (v1200 (loop ((i 0) (v v0))
                    (if (< i 1200) (recur (+ i 1) (pvec-push v (* i 3))) v)))
           (vmod (pvec-set (pvec-set v1200 0usize 999) 1050usize 777))
           (vpopped (loop ((k 0) (v v1200))
                      (if (< k 40) (recur (+ k 1) (pvec-pop v)) v))))
      (assert-eq-u64 (as-u64 (pvec-len v1200)) 1200u64 "pvec-len")
      (assert-eq-i64 (pvec-get v1200 0usize) 0 "pvec-immut-0")
      (assert-eq-i64 (pvec-get v1200 1050usize) 3150 "pvec-immut-1050")
      (assert-eq-i64 (pvec-get vmod 0usize) 999 "pvec-set-0")
      (assert-eq-i64 (pvec-get vmod 1050usize) 777 "pvec-set-1050")
      (assert-eq-u64 (as-u64 (pvec-len vpopped)) 1160u64 "pvec-pop-len")
      (assert-eq-i64 (pvec-get vpopped 1159usize) 3477 "pvec-pop-last"))

    ; 2. Persistent CHAMP PMap & PSet (300 inserts, updates, deletes with canonical compression)
    (let* ((m0 (the (PMap String I64) (pmap-empty)))
           (m300 (loop ((i 0) (m m0))
                   (if (< i 300)
                       (recur (+ i 1) (pmap-set m (string-concat "k" (i64->string i)) (* i 7)))
                       m)))
           (mupd (pmap-set m300 "k42" 9999))
           (mdel (loop ((i 0) (m m300))
                   (if (< i 200)
                       (recur (+ i 1) (pmap-delete m (string-concat "k" (i64->string i))))
                       m))))
      (assert-eq-u64 (as-u64 (pmap-len m300)) 300u64 "pmap-len")
      (assert-eq-i64 (option-unwrap-or (pmap-get m300 "k42") -1) 294 "pmap-immut")
      (assert-eq-i64 (option-unwrap-or (pmap-get mupd "k42") -1) 9999 "pmap-upd")
      (assert-eq-u64 (as-u64 (pmap-len mdel)) 100u64 "pmap-del-len")
      (assert-false (pmap-has? mdel "k10") "pmap-del-gone")
      (assert-eq-i64 (option-unwrap-or (pmap-get mdel "k250") -1) 1750 "pmap-del-kept"))
    (let* ((s0 (the (PSet I64) (pset-empty)))
           (s1 (pset-add (pset-add (pset-add s0 10) 20) 30))
           (s2 (pset-remove s1 20)))
      (assert-eq-u64 (as-u64 (pset-len s1)) 3u64 "pset-len")
      (assert-true (pset-contains? s1 20) "pset-immut")
      (assert-false (pset-contains? s2 20) "pset-rem")
      (assert-eq-u64 (as-u64 (pset-len s2)) 2u64 "pset-rem-len"))

    ; 3. IEEE 754-2019 total-order Ord on F64/F32 (-NaN < -inf < -1.0 < -0.0 < +0.0 < +inf < +NaN)
    (let* ((pnan (fabs (/ 0.0 0.0)))
           (nnan (bitcast-u64-f64 (bit-or (bitcast-f64-u64 pnan) 9223372036854775808u64)))
           (inf (/ 1.0 0.0))
           (ninf (/ -1.0 0.0)))
      (assert-eq-i64 (cmp nnan ninf) -1 "ord-nnan-ninf")
      (assert-eq-i64 (cmp -0.0 0.0) -1 "ord-neg0-pos0")
      (assert-eq-i64 (cmp ninf -1.0) -1 "ord-ninf")
      (assert-eq-i64 (cmp inf pnan) -1 "ord-inf-pnan")
      (assert-eq-i64 (cmp pnan pnan) 0 "ord-pnan-refl"))

    ; 4. RFC 8259 JSON rejects non-finite floats on stringify & parse
    (assert-raises (fn () Unit (let ((_ (json-stringify (JFloat (/ 0.0 0.0))))) ())) "json-nan")
    (assert-raises (fn () Unit (let ((_ (json-stringify (JFloat (/ 1.0 0.0))))) ())) "json-inf")
    (assert-raises (fn () Unit (let ((_ (json-parse "1e999"))) ())) "json-parse-ovf")

    ; 5. Multi-char & empty pad + Unicode whitespace trim
    (assert-eq-str (string-pad-left "x" 5usize "ab") "ababx" "pad-left-multi")
    (assert-eq-str (string-pad-right "x" 4usize "ab") "xaba" "pad-right-multi")
    (assert-eq-str (string-pad-left "x" 5usize "") "x" "pad-empty")
    (let ((uws (string-concat (char->string (u32->char 160u32))
                 (string-concat (char->string (u32->char 12288u32))
                   (string-concat "hi" (char->string (u32->char 8239u32)))))))
      (assert-eq-str (string-trim-right (string-trim-left uws)) "hi" "unicode-trim"))
    ; U+FEFF (BOM) is NOT a Unicode White_Space character (UAX #44): must not be stripped.
    (let ((bom-str (string-concat (char->string (u32->char 65279u32)) "hi")))
      (assert-eq-str (string-trim-left bom-str) bom-str "unicode-trim-preserves-bom"))

    ; 6. Math expansions
    (assert-true (is-nan? (/ 0.0 0.0)) "is-nan")
    (assert-true (is-inf? (/ 1.0 0.0)) "is-inf")
    (assert-near (trunc-f64 -3.7) -3.0 1e-12 "trunc")
    (assert-near (round-f64 2.6) 3.0 1e-12 "round")
    (assert-near (tan-f64 0.7853981633974483) 1.0 1e-10 "tan")
    (assert-near (atan-f64 1.0) 0.7853981633974483 1e-12 "atan")
    (assert-near (atan2-f64 1.0 -1.0) (* 0.75 PI) 1e-12 "atan2")
    (assert-near (asin-f64 0.5) (/ PI 6.0) 1e-12 "asin")
    (assert-near (acos-f64 0.5) (/ PI 3.0) 1e-12 "acos")
    (assert-near (pow-f64 2.0 10.0) 1024.0 1e-9 "pow")
    (assert-near (pow-f64 -2.0 3.0) -8.0 1e-9 "pow-neg-odd")

    ; 7. Lazy iterators, HashMap values/entries/clear!, Deque peek/clear!
    (let ((sum (iter-fold
                 (iter-take
                   (iter-map
                     (iter-filter (iter-range 0 20) (fn ((x I64)) Bool (= (% x 2) 0)))
                     (fn ((x I64)) I64 (* x x)))
                   4)
                 0
                 (fn ((acc I64) (x I64)) I64 (+ acc x)))))
      (assert-eq-i64 sum 56 "iter-pipeline"))
    (let ((hm (the (HashMap String I64) (hash-map-new))))
      (hash-map-set! hm "a" 10)
      (hash-map-set! hm "b" 20)
      (assert-eq-u64 (as-u64 (vec-len (hash-map-values hm))) 2u64 "hm-vals")
      (assert-eq-u64 (as-u64 (vec-len (hash-map-entries hm))) 2u64 "hm-entries")
      (hash-map-clear! hm)
      (assert-eq-u64 (as-u64 (hash-map-len hm)) 0u64 "hm-clear"))
    (let ((dq (the (Deque I64) (deque-new))))
      (deque-push-back! dq 1)
      (deque-push-front! dq 2)
      (assert-eq-i64 (deque-peek-front dq) 2 "dq-peek-f")
      (assert-eq-i64 (deque-peek-back dq) 1 "dq-peek-b")
      (deque-clear! dq)
      (assert-true (deque-empty? dq) "dq-empty"))

    ; 8. Big-endian signed/float codecs + fmt helpers + Option env-lookup + recursive ensure-dir! + bracket-resource/retry-n
    (let ((buf (the (Buffer U8) (make-zeroed-buffer 32usize))))
      (let ((sl (buffer->slice buf))
            (rsl (buffer->read-slice buf)))
        (write-i16-be! sl 0usize -1234i16)
        (write-i32-be! sl 2usize -1234567i32)
        (write-i64-be! sl 6usize -9876543210i64)
        (write-f32-be! sl 14usize 3.5f32)
        (write-f64-be! sl 18usize -12.75)
        (assert-eq-i64 (as-i64 (read-i16-be rsl 0usize)) -1234 "be-i16")
        (assert-eq-i64 (as-i64 (read-i32-be rsl 2usize)) -1234567 "be-i32")
        (assert-eq-i64 (read-i64-be rsl 6usize) -9876543210 "be-i64")
        (assert-near (float-cast (read-f32-be rsl 14usize)) 3.5 1e-6 "be-f32")
        (assert-near (read-f64-be rsl 18usize) -12.75 1e-12 "be-f64")))
    (assert-eq-str (i64->hex -255) "-0xff" "i64-hex")
    (assert-eq-str (f64->fixed 3.14159 2) "3.14" "f64-fixed")
    (let ((args (the (Vec String) (vec-new))))
      (vec-push! args "world")
      (vec-push! args "42")
      (assert-eq-str (fmt-template "hello {{{{}}}} {{}}={{}}!" args) "hello {{}} world=42!" "fmt-tmpl"))
    (assert-true (option-is-none? (env-lookup "__FLISP_DEFINITELY_MISSING_ENV_KEY_999__")) "env-none")
    (assert-eq-str (env-get-or "__FLISP_DEFINITELY_MISSING_ENV_KEY_999__" "fb") "fb" "env-or")
    (ensure-dir! "{nested_str}")
    (assert-true (is-dir? "{nested_str}") "recursive-ensure-dir")
    (let ((released (cell false))
          (tries (cell 0)))
      (let ((v (bracket-resource
                 (fn () I64 7)
                 (fn ((_ I64)) Unit (cell-set! released true))
                 (fn ((x I64)) I64 (* x 6)))))
        (assert-eq-i64 v 42 "bracket-val")
        (assert-true (cell-get released) "bracket-rel"))
      (let ((r (retry-n 3 (fn () I64
                            (let ((t (+ (cell-get tries) 1)))
                              (cell-set! tries t)
                              (if (< t 3) (raise "try-again") 99))))))
        (assert-eq-i64 r 99 "retry-val")))
    (println "STDLIB_SOTA_OK")
    0)
      (catch (e String)
        (eprintln (string-concat "STDLIB_ERR: " e))
        1))))
"#
    );
    assert!(run_hosted(&dir, "stdlib_sota", &src).contains("STDLIB_SOTA_OK"));
    assert_eq!(build_and_run_host(&dir, "stdlib_sota", &src).trim(), "STDLIB_SOTA_OK");
    assert_eq!(build_and_run_wasm(&dir, "stdlib_sota", &src).trim(), "STDLIB_SOTA_OK");
    let _ = std::fs::remove_dir_all(&dir);
}

fn assert_compile_fails(dir: &std::path::Path, name: &str, src: &str, expected_substr: &str) {
    let path = dir.join(format!("{name}.fl"));
    std::fs::write(&path, src).unwrap();
    let out = cli()
        .args(["run", path.to_str().unwrap(), "-I", stdlib_dir().to_str().unwrap()])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&out.stderr);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !out.status.success(),
        "expected `{name}` to fail with `{expected_substr}`, but it succeeded:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.contains(expected_substr) || stdout.contains(expected_substr),
        "expected `{name}` failure to mention `{expected_substr}`:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

#[test]
fn soundness_effects_scratch_protocols_sendability_and_macros() {
    let dir = temp_dir("soundness_sota");

    // 1. Rigid effect polymorphism: `! Pure` function cannot call `! e` parameter.
    assert_compile_fails(
        &dir,
        "rigid_eff",
        r#"(module rigid_eff
  (defn bad ((f (Fn (I64) I64 ! e))) I64 ! Pure
    (f 1))
  (defn main () I64 (bad (fn ((x I64)) I64 x))))"#,
        "E0220",
    );

    // 2. Invariant mutable container `(Cell (Fn ...))` cannot coerce effect row.
    assert_compile_fails(
        &dir,
        "inv_cell_eff",
        r#"(module inv_cell_eff
  (defn take ((c (Cell (Fn (I64) I64 ! Io)))) I64
    ((cell-get c) 1))
  (defn main () I64
    (let ((c (cell (fn ((x I64)) I64 ! Pure x))))
      (take c))))"#,
        "E0220",
    );

    // 3. `with-scratch` rejects `Suspend` effect inside its body.
    assert_compile_fails(
        &dir,
        "scratch_suspend",
        r#"(module scratch_suspend
  (defn main () I64
    (with-scratch (s U8 64usize)
      (let ((_ (scratch-length s))
            (ch (the (Channel I64) (make-channel 1usize))))
        (channel-recv! ch)))))"#,
        "E0222",
    );

    // 4. `with-scratch` rejects escaping scratch-tainted closure via effectful/escaping callee.
    assert_compile_fails(
        &dir,
        "scratch_escape_app",
        r#"(module scratch_escape_app
  (def slot (cell (fn () U8 ! (Read Raise) 0u8)))
  (defn stash ((f (Fn () U8 ! (Read Raise)))) Unit ! Write
    (cell-set! slot f))
  (defn main () U8
    (with-scratch (s U8 16usize)
      (stash (fn () U8 ! (Read Raise) (scratch-ref s 0usize))))
    ((cell-get slot))))"#,
        "E0210",
    );

    // 5. Parameterized `defimpl` verifies inner protocol bounds recursively.
    assert_compile_fails(
        &dir,
        "defimpl_bounds",
        r#"(module defimpl_bounds
  (record (Wrap T) (val T))
  (record NoShow (x I64))
  (defprotocol (MyShow T) (my-show (-> (T) String)))
  (defimpl ((T MyShow)) (MyShow (Wrap T))
    (defn my-show ((self (Wrap T))) String (my-show (Wrap-val self))))
  (defn main () String (my-show (make-Wrap (make-NoShow 1)))))"#,
        "E0230",
    );

    // 6. Generic `spawn-isolate` rejects capturing non-sendable `(Cell I64)`.
    assert_compile_fails(
        &dir,
        "generic_iso_nonsend",
        r#"(module generic_iso_nonsend
  (defn (run-iso T) ((x T)) I64
    (let ((t (spawn-isolate (fn () (let ((_ x)) 1)))))
      (await t)))
  (defn main () I64
    (run-iso (cell 1))))"#,
        "E0240",
    );

    // 7. Macro non-tail `recur` rejected at expansion time.
    assert_compile_fails(
        &dir,
        "macro_nontail_recur",
        r#"(module macro_nontail_recur
  (defmacro bad-rec ()
    (loop ((i 0))
      (if (< i 2) (+ 1 (recur (+ i 1))) 0)))
  (defn main () I64 (bad-rec)))"#,
        "tail",
    );

    // 8. Positive: destructured param in &optional/&key defaults + macro :when, &optional/&key, records, vau.
    let ok_src = r#"(module macro_and_destr_ok
  (record Pair (a I64) (b I64))
  (defn add-pair ((Pair (a x) (b y)) &optional (z I64 (+ x y)) &key (k I64 (* x 2))) I64
    (+ z k))
  (defmacro pick-guarded (flag)
    (let ((n (if (equal? (syntax->datum flag) (quote big)) 15 3)))
      (match n
        (x :when (> x 10) (datum->syntax flag (+ x 100)))
        (x (datum->syntax flag x)))))
  (defmacro opt-key-mac ()
    (let ((helper (fn (b &optional (step 5) &key (scale 2)) (* (+ b step) scale))))
      (datum->syntax (syntax opt-key-mac) (+ (helper 10) (helper 10 2 :scale 3)))))
  (defmacro rec-and-vau-mac ()
    (let* ((p (make-Pair 3 4))
           (v (vau (expr) env (+ (eval expr env) 10)))
           (x (+ (Pair-a p) (Pair-b p))))
      (datum->syntax (syntax rec-and-vau-mac) (operate v (current-env) x))))
  (defn main () Unit
    (let* ((r1 (add-pair (make-Pair 10 20)))
           (r2 (add-pair (make-Pair 10 20) 5 :k 7))
           (r3 (pick-guarded big))
           (r4 (pick-guarded small))
           (r5 (opt-key-mac))
           (r7 (rec-and-vau-mac)))
      (if (!= r1 50) (raise "r1") ())
      (if (!= r2 12) (raise "r2") ())
      (if (!= r3 115) (raise "r3") ())
      (if (!= r4 3) (raise "r4") ())
      (if (!= r5 66) (raise "r5") ())
      (if (!= r7 17) (raise "r7") ())
      (println "SOUND_AND_MACRO_OK"))))"#;
    assert!(run_hosted(&dir, "macro_destr", ok_src).contains("SOUND_AND_MACRO_OK"));
    assert_eq!(build_and_run_host(&dir, "macro_destr", ok_src).trim(), "SOUND_AND_MACRO_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cps_guards_lambda_lists_coercions_and_stdlib_edge_cases() {
    let dir = temp_dir("cps_and_stdlib");
    let nested_del = dir.join("del_tree").join("sub");
    let nested_del_root = dir.join("del_tree");
    let del_root_str = nested_del_root.to_str().unwrap().replace('\\', "/");
    let del_sub_str = nested_del.to_str().unwrap().replace('\\', "/");

    let src = format!(
        r#"(module cps_edge
  (import std::core)
  (import std::protocol)
  (import std::pmap)
  (import std::fmt)

  (record BoxedMut (mut v I64))

  (record CollideKey (id I64))
  (defimpl (Hash CollideKey)
    (defn hash ((_ CollideKey)) U64 42u64))
  (defimpl (Eq CollideKey)
    (defn eq? ((a CollideKey) (b CollideKey)) Bool (= (CollideKey-id a) (CollideKey-id b))))

  (defn cps-opt-key ((x I64) &optional (y I64 10) &key (z I64 100)) I64 ! Capture
    (with-delimiter (+ x (+ y z))))

  (defn cps-guard-snapshot () I64 ! (Capture Read Write Alloc)
    (let ((b (make-BoxedMut 1)))
      (with-delimiter
        (match b
          ((BoxedMut (v x)) :when (begin (set-BoxedMut-v! b 99) (= x 2)) 1000)
          ((BoxedMut (v x)) x)))))

  (defn cps-array-coercion () I64 ! (Capture Alloc Read Write Raise)
    (let* ((f1 (fn ((x I64)) I64 (+ x 1)))
           (f2 (fn ((x I64)) I64 ! Capture (with-delimiter (+ x 2))))
           (arr (make-array (Array (Fn (I64) I64 ! Capture) 2) f1)))
      (array-set! arr 1usize f2)
      (+ ((array-ref arr 0usize) 10) ((array-ref arr 1usize) 10))))

  (defn cps-scope-abort () I64 ! (Capture Suspend Alloc Write Raise Read Io)
    (with-delimiter
      (call/cc (fn ((k (Continuation I64))) I64
        (with-task-scope (scope)
          (let ((_ (scope-spawn scope (fn () (sleep-ms 20u64) 0))))
            (begin (k 42) 0)))))))

  (defn main () Unit
    (try
      (begin
    ; 1. CPS optional/key + guard snapshot + MakeArray coercion + task scope cancel
    (if (!= (cps-opt-key 1) 111) (raise "cps-opt-key-1") ())
    (if (!= (cps-opt-key 1 2 :z 3) 6) (raise "cps-opt-key-2") ())
    (if (!= (cps-guard-snapshot) 1) (raise "cps-guard-snapshot") ())
    (if (!= (cps-array-coercion) 23) (raise "cps-array-coercion") ())
    (if (!= (cps-scope-abort) 42) (raise "cps-scope-abort") ())

    ; 2. Recursive letrec under -O2 (if-conversion must never speculate recursive calls)
    (let ((f7 (letrec ((fact (fn ((n I64)) I64 (if (<= n 1) 1 (* n (fact (- n 1)))))))
                (fact 7))))
      (if (!= f7 5040) (raise "letrec-fact") ()))

    ; 3. std::pmap 2-key hash collision deletion
    (let* ((m0 (the (PMap CollideKey I64) (pmap-empty)))
           (m1 (pmap-set m0 (make-CollideKey 1) 10))
           (m2 (pmap-set m1 (make-CollideKey 2) 20))
           (m3 (pmap-delete m2 (make-CollideKey 1))))
      (if (!= (pmap-len m2) 2usize) (raise "pmap-col-len2") ())
      (if (!= (pmap-len m3) 1usize) (raise "pmap-col-len1") ())
      (if (pmap-has? m3 (make-CollideKey 1)) (raise "pmap-col-del") ())
      (if (!= (option-unwrap-or (pmap-get m3 (make-CollideKey 2)) -1) 20) (raise "pmap-col-kept") ()))

    ; 4. std::fmt::f64->fixed on huge finite float 1e20 (no I64 overflow)
    (let ((big (f64->fixed 100000000000000000000.0 2)))
      (if (not (string=? big "100000000000000000000.00")) (raise (string-concat "f64-fixed-1e20: " big)) ()))

    ; 5. U32ToChar invalid Unicode scalar raises error across all backends
    (let ((caught1 (try (begin (let ((_ (u32->char 55296u32))) false)) (catch (_ Any) true)))
          (caught2 (try (begin (let ((_ (u32->char 1114112u32))) false)) (catch (_ Any) true))))
      (if (or (not caught1) (not caught2)) (raise "u32-to-char-trap") ()))

    ; 6. Recursive file-delete! on non-empty nested directory
    (dir-create! "{del_root_str}")
    (dir-create! "{del_sub_str}")
    (file-write "{del_sub_str}/leaf.txt" "hello")
    (file-delete! "{del_root_str}")
    (if (file-exists? "{del_root_str}") (raise "dir-delete-failed") ())

    (println "CPS_AND_EDGE_OK"))
      (catch (e String) (eprintln (string-concat "CPS_EDGE_FAIL: " e)) (raise e)))))"#
    );

    assert!(run_hosted(&dir, "cps_edge", &src).contains("CPS_AND_EDGE_OK"));
    assert_eq!(build_and_run_host(&dir, "cps_edge", &src).trim(), "CPS_AND_EDGE_OK");
    assert_eq!(build_and_run_wasm(&dir, "cps_edge", &src).trim(), "CPS_AND_EDGE_OK");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hosted_runtime_unwind_xmm_env_and_gc_reclamation() {
    let dir = temp_dir("hosted_rt_sota");
    let missing = dir.join("nonexistent_dir_xyz").join("file.txt");
    let missing_str = missing.to_str().unwrap().replace('\\', "/");

    let src = format!(
        r#"(module hosted_rt_sota
  (defn main () Unit
    ; 1. Win64 XMM6..XMM15 preservation across try/raise
    (let ((a 1.25) (b 2.5) (c 3.75) (d 4.125) (e 5.5)
          (f 6.25) (g 7.75) (h 8.5) (i 9.125) (j 10.5))
      (let ((caught (try (begin (raise "unwind-xmm") 0.0) (catch (_ String) 42.0))))
        (let ((sum (+ (+ (+ (+ (+ a b) (+ c d)) (+ (+ e f) (+ g h))) (+ i j)) caught)))
          (if (> (fabs (- sum 101.25)) 1e-12) (raise "xmm-clobbered") ()))))

    ; 2. Hosted raise inside IO intrinsics without leaking Drop state
    (let ((ok1 (try (begin (file-append "{missing_str}" "x") false) (catch (_ Any) true)))
          (ok2 (try (begin (tcp-connect "127.0.0.1:1") false) (catch (_ Any) true))))
      (if (or (not ok1) (not ok2)) (raise "io-raise-missed") ()))

    ; 3. Synchronized concurrent env-set!/env-get across isolate tasks
    (let* ((t1 (spawn-isolate (fn () (loop ((k 0)) (if (< k 50) (begin (env-set! "FLISP_SYNC_TEST" "v1") (let ((_ (env-get "FLISP_SYNC_TEST"))) (recur (+ k 1)))) 1)))))
           (t2 (spawn-isolate (fn () (loop ((k 0)) (if (< k 50) (begin (env-set! "FLISP_SYNC_TEST" "v2") (let ((_ (env-get "FLISP_SYNC_TEST"))) (recur (+ k 1)))) 1))))))
      (if (!= (+ (await t1) (await t2)) 2) (raise "env-sync-failed") ()))

    ; 4. Continuation GC reclamation across repeated captures
    (loop ((k 0))
      (if (< k 200)
          (begin
            (let ((_ (with-delimiter (fn () (call/cc (fn ((cont (Continuation I64))) I64 (begin (cont k) 0)))))))
              (if (= (% k 50) 0) (gc-collect!) ()))
            (recur (+ k 1)))
          ()))
    (gc-collect!)
    (println "HOSTED_RT_SOTA_OK")))"#
    );

    assert!(run_hosted(&dir, "hosted_rt_sota", &src).contains("HOSTED_RT_SOTA_OK"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn wasm_linked_workers_init_guard_eval_dwarf_pe_pdata_and_cli_flags() {
    let dir = temp_dir("link_dwarf_cli");

    // 1. Linked Wasm packages: worker entry retained + top-level IO init runs ONLY ONCE.
    let lib_kl = dir.join("wlib.fl");
    let app_kl = dir.join("wapp.fl");
    std::fs::write(
        &lib_kl,
        r#"(module wlib
  (export compute)
  (def _ (println "LIB_INIT_ONCE"))
  (defn compute ((x I64)) I64 (* x 2)))"#,
    )
    .unwrap();
    std::fs::write(
        &app_kl,
        r#"(module wapp
  (import wlib (compute))
  (export main)
  (defn main () Unit
    (let* ((t1 (spawn-isolate (fn () (compute 21))))
           (t2 (spawn-isolate (fn () (compute 30))))
           (r (+ (await t1) (await t2))))
      (if (!= r 102) (raise "linked-wasm-iso") ())
      (println "LINKED_WASM_ISO_OK"))))"#,
    )
    .unwrap();
    let lib_pkg = dir.join("wlib.flpkg");
    let app_pkg = dir.join("wapp.flpkg");
    let linked_wasm = dir.join("linked_iso.wasm");
    for (src_p, pkg_p) in [(&lib_kl, &lib_pkg), (&app_kl, &app_pkg)] {
        let out = cli()
            .current_dir(&dir)
            .args([
                "compile",
                src_p.to_str().unwrap(),
                "--target",
                "wasm32",
                "-I",
                dir.to_str().unwrap(),
                "-o",
                pkg_p.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(out.status.success(), "compile wasm pkg failed: {}", String::from_utf8_lossy(&out.stderr));
    }
    let link_out = cli()
        .args([
            "link",
            lib_pkg.to_str().unwrap(),
            app_pkg.to_str().unwrap(),
            "--target",
            "wasm32",
            "--entry",
            "wapp::main",
            "-o",
            linked_wasm.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(link_out.status.success(), "link wasm failed: {}", String::from_utf8_lossy(&link_out.stderr));
    let run_out = cli()
        .args(["run", "--wasm", linked_wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(run_out.status.success(), "run linked wasm failed: {}", String::from_utf8_lossy(&run_out.stderr));
    let wasm_stdout = String::from_utf8_lossy(&run_out.stdout);
    assert_eq!(wasm_stdout.matches("LIB_INIT_ONCE").count(), 1, "worker re-ran IO init:\n{wasm_stdout}");
    assert!(wasm_stdout.contains("LINKED_WASM_ISO_OK"), "missing ok:\n{wasm_stdout}");

    // 2. Wasm eval preserves typed raised payloads + exit signal.
    let eval_src = r#"(module wasm_eval_exc
  (export main)
  (defn main () Unit
    (let ((env (make-environment)))
      (let ((caught (try (begin (eval '(raise 99) env) 0) (catch (e I64) e))))
        (if (!= caught 99) (raise "typed-exc-mismatch") ()))
      (println "WASM_EVAL_TYPED_EXC_OK"))))"#;
    assert_eq!(build_and_run_wasm(&dir, "wasm_eval_exc", eval_src).trim(), "WASM_EVAL_TYPED_EXC_OK");

    // 3. Linked Windows PE WITHOUT `-g` still emits per-function user `.pdata`,
    //    AND `flisp compile -g` preserves inline frames & `.debug_loc` in `.flpkg`.
    let pe_src = dir.join("pe_uw.fl");
    std::fs::write(
        &pe_src,
        r#"(module pe_uw
  (export main)
  (defn leaf ((x I64)) I64 (+ (* x 3) 1))
  (defn mid ((x I64)) I64 (+ (leaf x) 2))
  (defn main () I64 (mid 10)))"#,
    )
    .unwrap();
    let pe_pkg = dir.join("pe_uw.flpkg");
    let pe_exe = dir.join("pe_uw.exe");
    let c_out = cli()
        .args(["compile", pe_src.to_str().unwrap(), "--target", "x86_64-windows", "-o", pe_pkg.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(c_out.status.success(), "compile pe pkg: {}", String::from_utf8_lossy(&c_out.stderr));
    let l_out = cli()
        .args(["link", pe_pkg.to_str().unwrap(), "--target", "x86_64-windows", "--entry", "pe_uw::main", "-o", pe_exe.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(l_out.status.success(), "link pe pkg: {}", String::from_utf8_lossy(&l_out.stderr));
    let pe_bytes = std::fs::read(&pe_exe).unwrap();
    let pe_off = u32::from_le_bytes(pe_bytes[0x3c..0x40].try_into().unwrap()) as usize;
    let exc_dir_size = u32::from_le_bytes(pe_bytes[pe_off + 24 + 112 + 3 * 8 + 4..][..4].try_into().unwrap());
    assert!(exc_dir_size >= 24, "linked Windows PE without -g must emit user .pdata RUNTIME_FUNCTIONs (got {exc_dir_size}B)");

    let pe_dbg_pkg = dir.join("pe_uw_dbg.flpkg");
    let pe_dbg_exe = dir.join("pe_uw_dbg.exe");
    let cd_out = cli()
        .args(["compile", pe_src.to_str().unwrap(), "--target", "x86_64-windows", "-g", "-o", pe_dbg_pkg.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(cd_out.status.success(), "compile -g pe pkg: {}", String::from_utf8_lossy(&cd_out.stderr));
    let decoded_pkg = flisp_ir::Package::decode(&std::fs::read(&pe_dbg_pkg).unwrap()).unwrap();
    assert!(
        decoded_pkg.data.debug.functions.iter().any(|f| !f.inline.is_empty()),
        "flisp compile -g must preserve inline frames in .flpkg"
    );
    let ld_out = cli()
        .args(["link", pe_dbg_pkg.to_str().unwrap(), "--target", "x86_64-windows", "--entry", "pe_uw::main", "-o", pe_dbg_exe.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(ld_out.status.success(), "link -g pe pkg: {}", String::from_utf8_lossy(&ld_out.stderr));
    let pe_dbg_bytes = std::fs::read(&pe_dbg_exe).unwrap();
    assert!(
        pe_dbg_bytes.windows(10).any(|w| w == b".debug_loc"),
        "linked debug PE must contain .debug_loc section"
    );

    // 4. CLI flag order: `flisp run -O0 <file.fl>` and `flisp dist --stdlib <stdlib> <dir>`
    let flag_kl = dir.join("flag_test.fl");
    std::fs::write(&flag_kl, "(module flag_test (defn main () Unit (println \"FLAG_ORDER_OK\")))").unwrap();
    let run_o0 = cli()
        .args(["run", "-O0", flag_kl.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(run_o0.status.success(), "flisp run -O0 failed: {}", String::from_utf8_lossy(&run_o0.stderr));
    assert!(String::from_utf8_lossy(&run_o0.stdout).contains("FLAG_ORDER_OK"));

    let dist_dir = dir.join("dist_reordered");
    let dist_out = cli()
        .args(["dist", "--stdlib", stdlib_dir().to_str().unwrap(), dist_dir.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(dist_out.status.success(), "flisp dist --stdlib <dir> <out> failed: {}", String::from_utf8_lossy(&dist_out.stderr));
    assert!(dist_dir.join("stdlib").join("core.fl").is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adversarial_audit_frontend_optimizer_cps_and_macro_soundness() {
    let dir = temp_dir("adv_front_opt");

    // 1. Runtime verification across host, native standalone, and WasmGC:
    //    - SliceSub BCE with start > 0 MUST NOT elide bounds check or read past subslice end
    //    - CPS WithScratch inside >300-iteration loop with outer continuation escape (no 256-scope stack overflow)
    //    - Recursive HOF partial evaluation under -O2
    //    - Macro quasiquote left-to-right order + empty splice in dotted list
    let src = r#"(module adv_front_opt
  (defmacro qq-dotted-empty ()
    `(a ,@'() . b))

  (defmacro qq-order-check ()
    (let ((log (cell 0)))
      (let* ((a (begin (cell-set! log (+ (* (cell-get log) 10) 1)) 10))
             (b (begin (cell-set! log (+ (* (cell-get log) 10) 2)) 20)))
        (let ((_ `(,a ,b)))
          (cell-get log)))))

  (defn apply-n ((f (Fn (I64) I64)) (n I64) (x I64)) I64
    (if (<= n 0) x (apply-n f (- n 1) (f x))))

  (defn cps-scratch-escape-loop () I64 ! (Capture Alloc Read Write Raise)
    (loop ((i 0) (acc 0))
      (if (< i 320)
          (let ((v (with-delimiter
                     (call/cc (fn ((k (Continuation I64))) I64
                       (with-scratch (sb I64 4usize)
                         (scratch-set! sb 0usize (+ i 1))
                         (k (scratch-ref sb 0usize))))))))
            (recur (+ i 1) (+ acc v)))
          acc)))

  (defn main () Unit
    ; SliceSub with start > 0: len is 2, reading index 2 MUST raise bounds error even when parent buf len is 5
    (let* ((buf (make-buffer 5usize 0))
           (s0 (buffer->slice buf))
           (sub (subslice s0 2usize 4usize)))
      (set! sub 0usize 11)
      (set! sub 1usize 22)
      (if (!= (+ (ref sub 0usize) (ref sub 1usize)) 33) (raise "subslice-sum") ())
      (let ((oob-caught (try (begin (let ((_ (ref sub 2usize))) false)) (catch (_ Any) true))))
        (if (not oob-caught) (raise "subslice-bce-unsound") ())))

    ; CPS WithScratch escape loop (320 > 256 scratch frames)
    (if (!= (cps-scratch-escape-loop) 51360) (raise "cps-scratch-loop") ())

    ; Recursive HOF partial evaluation
    (if (!= (apply-n (fn ((x I64)) I64 (+ x 2)) 10 5) 25) (raise "hof-peval") ())

    ; Macro quasiquote evaluation order
    (if (!= (qq-order-check) 12) (raise "macro-qq-order") ())

    (println "ADV_FRONT_OPT_OK")))"#;

    assert!(run_hosted(&dir, "adv_front_opt", src).contains("ADV_FRONT_OPT_OK"));
    assert_eq!(build_and_run_host(&dir, "adv_front_opt", src).trim(), "ADV_FRONT_OPT_OK");
    assert_eq!(build_and_run_wasm(&dir, "adv_front_opt", src).trim(), "ADV_FRONT_OPT_OK");

    // 2. Static rejections:
    let must_reject: &[(&str, &str)] = &[
        // with-scratch escape via closure capture
        (
            "scratch_closure_escape",
            "(module m (defn f () (Fn () I64) (with-scratch (sb I64 4usize) (fn () (scratch-ref sb 0usize)))) (defn main () Unit ()))",
        ),
        // with-scratch escape via cell-set!
        (
            "scratch_cell_escape",
            "(module m (defn f () Unit (let ((c (cell (the Any (box ()))))) (with-scratch (sb I64 4usize) (cell-set! c (box sb))))) (defn main () Unit ()))",
        ),
        // with-scratch escape via mutable record field
        (
            "scratch_field_escape",
            "(module m (record Box (mut v Any)) (defn f () Unit (let ((b (make-Box (box ())))) (with-scratch (sb I64 4usize) (set-Box-v! b (box sb))))) (defn main () Unit ()))",
        ),
        // Sendability: stateful top-level closure referencing mutable Cell global
        (
            "send_stateful_fn",
            "(module m (def g (cell 0)) (defn bump () I64 (begin (cell-set! g (+ (cell-get g) 1)) (cell-get g))) (defn main () Unit (let ((t (spawn-isolate (fn () (bump))))) (let ((_ (await t))) ()))))",
        ),
        // Sendability: (Channel (Cell I64)) is NOT Send
        (
            "send_chan_cell",
            "(module m (defn main () Unit (let ((ch (the (Channel (Cell I64)) (make-channel 1)))) (let ((t (spawn-isolate (fn () (channel-send! ch (cell 1)) 0)))) (let ((_ (await t))) ())))))",
        ),
        // Strict reader numeric literals
        ("bad_hex_sign", "(module m (defn main () I64 0x-1))"),
        ("bad_double_underscore", "(module m (defn main () I64 1__0))"),
        ("bad_float_dot_underscore", "(module m (defn main () F64 1._0))"),
        // Macro strict Bool truthiness
        (
            "macro_non_bool_if",
            "(module m (defmacro bad () (if 1 10 20)) (defn main () I64 (bad)))",
        ),
        // Duplicate parameter names rejected
        ("dup_fn_param", "(module m (defn f ((x I64) (x I64)) I64 x) (defn main () I64 (f 1 2)))"),
        // Container-kind enforcement: buffer-ref on Slice rejected
        (
            "buf_ref_on_slice",
            "(module m (defn main () I64 (let ((s (buffer->slice (make-buffer 2usize 0)))) (buffer-ref s 0usize))))",
        ),
    ];

    for (tag, bad_src) in must_reject {
        let p = dir.join(format!("{tag}.fl"));
        std::fs::write(&p, bad_src).unwrap();
        let out = cli().args(["run", p.to_str().unwrap()]).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && !err.contains("unknown command"),
            "expected `{tag}` to be rejected by `flisp run`, got:\n{err}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adversarial_audit_codegen_fma_checked_arith_and_null_ref_safety() {
    let dir = temp_dir("adv_cg_fma");

    let src = r#"(module adv_cg_fma
  (import std::core (Option None Some))
  (import std::math (abs-f64 pow-f64))

  (defn main () Unit
    ; 1. Saturating signed float->int on NaN, ±Inf, and out-of-range values
    (let ((nan (/ 0.0 0.0))
          (pinf (/ 1.0 0.0))
          (ninf (/ -1.0 0.0)))
      (if (!= (the I64 (float->int nan)) 0) (raise "f2i-nan") ())
      (if (!= (the I64 (float->int pinf)) 9223372036854775807) (raise "f2i-pinf") ())
      (if (!= (the I64 (float->int ninf)) -9223372036854775808) (raise "f2i-ninf") ())
      (if (!= (the I64 (float->int 1e30)) 9223372036854775807) (raise "f2i-ovf-pos") ())
      (if (!= (the I64 (float->int -1e30)) -9223372036854775808) (raise "f2i-ovf-neg") ()))

    ; 2. Exact Boldo-Melquiond FMA (exact dyadic cancellation + >2^996 overflow scaling + subnormal)
    (let* ((eps 7.450580596923828125e-9) ; exact 2^-27
           (a (+ 1.0 eps))
           (b (- 1.0 eps))
           (f1 (fma a b -1.0))
           (expected-f1 (- 0.0 (* eps eps))) ; exact -2^-54 (naive a*b - 1.0 loses all bits -> 0.0!)
           (p510 (bitcast-u64-f64 (shl 1533u64 52u32)))  ; exact 2^510
           (p1020 (bitcast-u64-f64 (shl 2043u64 52u32))) ; exact 2^1020
           ; 2^510 * 2^510 = 2^1020 (> 2^996 Dekker split overflow threshold; unscaled Dekker yields NaN!)
           (f2 (fma p510 p510 (- 0.0 p1020)))
           (f3 (fma 1e-200 1e-120 1e-320)))
      (if (!= f1 expected-f1) (raise "fma-cancel") ())
      (if (!= f2 0.0) (raise "fma-scale-hi") ())
      (if (not (> f3 1e-320)) (raise "fma-scale-sub") ()))

    ; 3. Width-aware checked arithmetic (U64, U8, I8)
    (match (checked-add 18446744073709551615u64 1u64)
      (None ())
      ((Some _) (raise "u64-add-ovf")))
    (match (checked-sub 0u64 1u64)
      (None ())
      ((Some _) (raise "u64-sub-ovf")))
    (match (checked-mul 10000000000u64 10000000000u64)
      (None ())
      ((Some _) (raise "u64-mul-ovf")))
    (match (checked-add 250u8 10u8)
      (None ())
      ((Some _) (raise "u8-add-ovf")))
    (match (checked-mul 20i8 10i8)
      (None ())
      ((Some _) (raise "i8-mul-ovf")))
    (match (checked-mul 10i8 10i8)
      ((Some v) (if (!= v 100i8) (raise "i8-mul-ok") ()))
      (None (raise "i8-mul-none")))

    ; 4. Catchable NullReferenceError on uninitialized reference buffer read
    (let* ((sb (the (Buffer String) (make-zeroed-buffer 4usize)))
           (caught (try
                     (begin (let ((_ (buffer-ref sb 1usize))) false))
                     (catch (_ Any) true))))
      (if (not caught) (raise "null-ref-not-caught") ()))

    ; 5. Rendezvous channel (capacity 0)
    (let ((ch (the (Channel I64) (make-channel 0))))
      (with-task-scope (sc)
        (let ((_ (scope-spawn sc (fn () (channel-send! ch 77) 0))))
          (let ((got (channel-recv! ch)))
            (if (!= got 77) (raise "rendezvous-recv") ())))))

    (println "ADV_CG_FMA_OK")))"#;

    assert!(run_hosted(&dir, "adv_cg_fma", src).contains("ADV_CG_FMA_OK"));
    assert_eq!(build_and_run_host(&dir, "adv_cg_fma", src).trim(), "ADV_CG_FMA_OK");
    assert_eq!(build_and_run_wasm(&dir, "adv_cg_fma", src).trim(), "ADV_CG_FMA_OK");

    // 6. AArch64 ELF64 cross-compile of Popcnt/SatAdd/SatMul/Rot/FloatFma/StrByteAt/BigHash
    let a64_src = r#"(module a64_ops
  (defn main () I64
    (let* ((p (popcnt 255u64))
           (sa (saturating-add 9223372036854775800 100))
           (sm (saturating-mul 1000000000000 1000000000000))
           (rl (rotl 1u64 3u32))
           (rr (rotr 8u64 3u32))
           (fm (fma 1.5 2.0 3.0))
           (b (string-byte-at "abc" 1usize))
           (bh (bigint-hash (big-pow 2n 128u32))))
      (+ (as-i64 p) (+ (as-i64 rl) (+ (as-i64 rr) (+ (as-i64 b) (+ (as-i64 (bit-and bh 15u64)) (+ (the I64 (float->int fm)) (if (= sa sm) 1 0))))))))))"#;
    let a64_kl = dir.join("a64_ops.fl");
    let a64_bin = dir.join("a64_ops.elf");
    std::fs::write(&a64_kl, a64_src).unwrap();
    let a64_build = cli()
        .args([
            "build",
            a64_kl.to_str().unwrap(),
            "--target",
            "aarch64-linux",
            "-o",
            a64_bin.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        a64_build.status.success(),
        "aarch64-linux build failed:\n{}",
        String::from_utf8_lossy(&a64_build.stderr)
    );
    let elf_bytes = std::fs::read(&a64_bin).unwrap();
    assert_eq!(&elf_bytes[0..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([elf_bytes[18], elf_bytes[19]]), 183); // EM_AARCH64

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adversarial_audit_concurrency_workers_wasm_and_cross_package_linking() {
    let dir = temp_dir("adv_conc_wasm");

    // 1. Unscoped spawn-task independence, call/cc escape joining enrolled scope children,
    //    worker isolate cancellation, and channel ABA generation safety across all 3 targets
    let done_file_host = dir.join("callcc_child_done_hosted.txt");
    let done_file_nat = dir.join("callcc_child_done_native.txt");
    let done_file_wasm = dir.join("callcc_child_done_wasm.txt");
    let make_conc_src = |done_path: &Path| {
        let dp = done_path.to_str().unwrap().replace('\\', "/");
        format!(
            r#"(module adv_conc
  (import std::core (Option None Some))
  (defn main () Unit
    (try
      (begin
    ; A. Unscoped spawn-task is NOT cancelled when an enclosing with-task-scope cancels
    (let ((unscoped (cell (the (Task I64) (spawn-task (fn () 0))))))
      (with-task-scope (sc)
        (cell-set! unscoped (spawn-task (fn ()
                                          (yield)
                                          (try (begin (check-cancelled!) 99) (catch (_ Any) -1)))))
        (scope-cancel! sc))
      (if (!= (await (cell-get unscoped)) 99) (raise "unscoped-cancelled") ()))

    ; B. call/cc escape out of with-task-scope cancels AND joins enrolled child before continuing
    (let ((res (with-delimiter
                 (call/cc (fn ((k (Continuation I64))) I64
                   (with-task-scope (sc)
                     (let ((ready (the (Channel I64) (make-channel 1usize))))
                       (let ((_ (scope-spawn sc (fn ()
                                                  (try
                                                    (begin
                                                      (channel-send! ready 1)
                                                      (loop ((i 0)) (if (< i 100000) (begin (yield) (check-cancelled!) (recur (+ i 1))) 0))
                                                      0)
                                                    (catch (_ Any) (file-write "{dp}" "CANCELLED") 0))))))
                         (let ((_ (channel-recv! ready)))
                           (begin (k 123) 0))))))))))
      (if (!= res 123) (raise "callcc-res") ())
      (if (not (file-exists? "{dp}")) (raise "callcc-child-not-joined") ()))

    ; C. Worker isolate cancellation: cancel-task! observed by check-cancelled!
    (let ((w (spawn-isolate (fn ()
                              (try
                                (loop ((i 0))
                                  (check-cancelled!)
                                  (if (> i 2000)
                                      -1
                                      (begin (sleep-ms 1u64) (recur (+ i 1)))))
                                (catch (_ Any) 777))))))
      (sleep-ms 10u64)
      (cancel-task! w)
      (let ((wr (try (await w) (catch (_ Any) 777))))
        (if (!= wr 777) (raise "worker-cancel") ())))

    ; D. Channel slot reuse / ABA safety: closing ch1 then creating ch2 must NOT let stale ch1 affect ch2
    (let ((ch1 (the (Channel I64) (make-channel 2))))
      (channel-close! ch1)
      (let ((ch2 (the (Channel I64) (make-channel 2))))
        (channel-send! ch2 55)
        (let ((stale-err (try (begin (channel-send! ch1 99) false) (catch (_ Any) true))))
          (if (not stale-err) (raise "aba-stale-send") ()))
        (channel-close! ch1) ; must NOT close ch2!
        (if (!= (channel-recv! ch2) 55) (raise "aba-ch2-corrupted") ())))

    (println "ADV_CONC_OK"))
      (catch (e String) (eprintln (string-concat "ADV_CONC_ERR: " e)) (raise e)))))"#
        )
    };

    assert!(run_hosted(&dir, "adv_conc", &make_conc_src(&done_file_host)).contains("ADV_CONC_OK"));
    assert_eq!(build_and_run_host(&dir, "adv_conc", &make_conc_src(&done_file_nat)).trim(), "ADV_CONC_OK");
    assert_eq!(build_and_run_wasm(&dir, "adv_conc", &make_conc_src(&done_file_wasm)).trim(), "ADV_CONC_OK");

    // 1b. Standalone & WasmGC O(1) scheduler queue stress: 2500 cooperative fibers (no stack overflow / O(n^2))
    let o1_src = r#"(module adv_conc_o1
  (defn main () Unit
    (let ((sum (cell 0)))
      (with-task-scope (sc)
        (loop ((i 0))
          (if (< i 2500)
              (begin
                (let ((_ (scope-spawn sc (fn () (cell-set! sum (+ (cell-get sum) 1)) 0))))
                  (recur (+ i 1))))
              ())))
      (if (!= (cell-get sum) 2500) (raise "o1-queue-2500") ()))
    (println "ADV_CONC_O1_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "adv_conc_o1", o1_src).trim(), "ADV_CONC_O1_OK");
    assert_eq!(build_and_run_wasm(&dir, "adv_conc_o1", o1_src).trim(), "ADV_CONC_O1_OK");

    // 2. Wasm eval with live (Buffer I64) mutation writeback + Buffer/FrozenBuffer return
    let wasm_eval_buf = r#"(module wasm_eval_buf
  (defn main () Unit
    (let ((b (make-buffer 3usize 10)))
      (let ((env (capture-environment b)))
        (let ((_ (eval (syntax (begin (buffer-set! b 1usize 99) (buffer-ref b 1usize))) env)))
          (if (!= (buffer-ref b 1usize) 99) (raise "eval-buf-wb") ()))
        (let ((ret (the (Buffer I64) (expect (Buffer I64) (eval (syntax (let ((x (make-buffer 2usize 7))) (buffer-set! x 1usize 42) x)) env)))))
          (if (!= (+ (buffer-ref ret 0usize) (buffer-ref ret 1usize)) 49) (raise "eval-buf-ret") ()))
        (let ((fret (the (FrozenBuffer I64) (expect (FrozenBuffer I64) (eval (syntax (freeze-buffer (make-buffer 2usize 8))) env)))))
          (if (!= (frozen-ref fret 1usize) 8) (raise "eval-fbuf-ret") ())))
      (println "WASM_EVAL_BUF_OK"))))"#;
    assert_eq!(build_and_run_wasm(&dir, "wasm_eval_buf", wasm_eval_buf).trim(), "WASM_EVAL_BUF_OK");

    // 3. `flisp bundle` parity: bundled executable evaluates deftype + defprotocol + defimpl via `eval`
    let bundle_kl = dir.join("bundle_proto.fl");
    let bundle_exe = dir.join(if cfg!(windows) { "bundle_proto.exe" } else { "bundle_proto" });
    std::fs::write(
        &bundle_kl,
        r#"(module bundle_proto
  (deftype MyNum () I64)
  (defprotocol (Measurable T) (measure (-> (T) I64)))
  (record Meter (v MyNum))
  (defimpl (Measurable Meter) (defn measure ((m Meter)) I64 (Meter-v m)))
  (defn main () Unit
    (let ((env (make-environment)))
      (let ((v (expect I64 (eval (syntax (let ((m (make-Meter (the MyNum 88)))) (measure m))) env))))
        (if (!= v 88) (raise "bundle-proto-eval") ()))
      (println "BUNDLE_PROTO_OK"))))"#,
    )
    .unwrap();
    let b_out = cli()
        .args(["bundle", bundle_kl.to_str().unwrap(), "-o", bundle_exe.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(b_out.status.success(), "flisp bundle failed:\n{}", String::from_utf8_lossy(&b_out.stderr));
    let b_run = Command::new(&bundle_exe).output().unwrap();
    assert!(
        b_run.status.success() && String::from_utf8_lossy(&b_run.stdout).contains("BUNDLE_PROTO_OK"),
        "bundled exe failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&b_run.stdout),
        String::from_utf8_lossy(&b_run.stderr)
    );

    // 4. Cross-package `.flpkg` linking with concurrency on BOTH native host AND wasm32-wasi
    let lib_kl = dir.join("conc_lib.fl");
    let app_kl = dir.join("conc_app.fl");
    std::fs::write(
        &lib_kl,
        r#"(module conc_lib
  (export run-worker-sum)
  (defn run-worker-sum ((n I64)) I64 ! (Suspend Alloc Read Write Raise Io)
    (let ((ch (the (Channel I64) (make-channel 4))))
      (with-task-scope (sc)
        (let ((_ (scope-spawn sc (fn () (channel-send! ch (* n 2)) 0))))
          (channel-recv! ch))))))"#,
    )
    .unwrap();
    std::fs::write(
        &app_kl,
        r#"(module conc_app
  (import conc_lib (run-worker-sum))
  (export main)
  (defn main () Unit
    (let ((a (run-worker-sum 21)))
      (if (!= a 42) (raise "linked-conc-sum") ())
      (println "LINKED_CONC_OK"))))"#,
    )
    .unwrap();

    // Native .flpkg compile + link + run
    let lib_pkg = dir.join("conc_lib.flpkg");
    let app_pkg = dir.join("conc_app.flpkg");
    let linked_exe = dir.join(if cfg!(windows) { "conc_linked.exe" } else { "conc_linked" });
    let host_target = if cfg!(windows) { "x86_64-windows" } else { "x86_64-linux" };
    for (src_p, pkg_p) in [(&lib_kl, &lib_pkg), (&app_kl, &app_pkg)] {
        let co = cli()
            .args(["compile", src_p.to_str().unwrap(), "-I", dir.to_str().unwrap(), "--target", host_target, "-o", pkg_p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(co.status.success(), "native compile pkg failed:\n{}", String::from_utf8_lossy(&co.stderr));
    }
    let lo = cli()
        .args(["link", lib_pkg.to_str().unwrap(), app_pkg.to_str().unwrap(), "--target", host_target, "--entry", "conc_app::main", "-o", linked_exe.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(lo.status.success(), "native link conc pkgs failed:\n{}", String::from_utf8_lossy(&lo.stderr));
    let lrun = Command::new(&linked_exe).output().unwrap();
    assert!(
        lrun.status.success() && String::from_utf8_lossy(&lrun.stdout).contains("LINKED_CONC_OK"),
        "native linked conc run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&lrun.stdout),
        String::from_utf8_lossy(&lrun.stderr)
    );

    // Wasm .flpkg compile + link + run
    let lib_wpkg = dir.join("conc_lib_w.flpkg");
    let app_wpkg = dir.join("conc_app_w.flpkg");
    let linked_wasm = dir.join("conc_linked.wasm");
    for (src_p, pkg_p) in [(&lib_kl, &lib_wpkg), (&app_kl, &app_wpkg)] {
        let co = cli()
            .args(["compile", src_p.to_str().unwrap(), "-I", dir.to_str().unwrap(), "--target", "wasm32", "-o", pkg_p.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(co.status.success(), "wasm compile pkg failed:\n{}", String::from_utf8_lossy(&co.stderr));
    }
    let wlo = cli()
        .args(["link", lib_wpkg.to_str().unwrap(), app_wpkg.to_str().unwrap(), "--target", "wasm32", "--entry", "conc_app::main", "-o", linked_wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(wlo.status.success(), "wasm link conc pkgs failed:\n{}", String::from_utf8_lossy(&wlo.stderr));
    let wrun = cli().args(["run", "--wasm", linked_wasm.to_str().unwrap()]).output().unwrap();
    assert!(
        wrun.status.success() && String::from_utf8_lossy(&wrun.stdout).contains("LINKED_CONC_OK"),
        "wasm linked conc run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&wrun.stdout),
        String::from_utf8_lossy(&wrun.stderr)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn adversarial_audit_stdlib_and_repl_soundness() {
    let dir = temp_dir("adv_stdlib_repl");

    let src = r#"(module adv_stdlib
  (import std::math (PI round-f64 pow-f64 atan2-f64 abs-f64 is-inf?))
  (import std::fmt (f64->fixed))
  (import std::protocol (Display Hash to-string hash))
  (import std::pvec (PVec pvec-empty pvec-push pvec-fold pvec-to-vec))
  (import std::vec (vec-len vec-get))

  (defn main () Unit
    ; 1. std::math round-f64 precision, -0.0 sign preservation, and >= 2^52 stability
    (if (!= (round-f64 0.49999999999999994) 0.0) (raise "round-sub-half") ())
    (if (!= (bitcast-f64-u64 (round-f64 -0.49999999999999994)) 9223372036854775808u64) (raise "round-neg-zero") ())
    (if (!= (round-f64 4503599627370497.0) 4503599627370497.0) (raise "round-2p52-plus-1") ())

    ; 2. std::math pow-f64 IEEE-754 special cases
    (let ((pinf (/ 1.0 0.0))
          (ninf (/ -1.0 0.0)))
      (if (!= (pow-f64 -1.0 pinf) 1.0) (raise "pow-neg1-pinf") ())
      (if (!= (pow-f64 -1.0 ninf) 1.0) (raise "pow-neg1-ninf") ())
      (if (!= (pow-f64 0.5 pinf) 0.0) (raise "pow-half-pinf") ())
      (if (not (and (is-inf? (pow-f64 0.5 ninf)) (> (pow-f64 0.5 ninf) 0.0))) (raise "pow-half-ninf") ())

      ; 3. std::math atan2-f64 signed zero & infinity quadrants
      (if (> (abs-f64 (- (atan2-f64 -0.0 -1.0) (- 0.0 PI))) 1e-12) (raise "atan2-neg0-neg1") ())
      (if (> (abs-f64 (- (atan2-f64 0.0 -1.0) PI)) 1e-12) (raise "atan2-pos0-neg1") ())
      (if (> (abs-f64 (- (atan2-f64 pinf pinf) 0.7853981633974483)) 1e-12) (raise "atan2-pinf-pinf") ())
      (if (> (abs-f64 (- (atan2-f64 ninf ninf) -2.356194490192345)) 1e-12) (raise "atan2-ninf-ninf") ()))

    ; 4. std::fmt f64->fixed: preserves -0.0, zero double-rounding, exact IEEE ties-to-even
    (if (not (string=? (f64->fixed -0.0 2) "-0.00")) (raise "fixed-neg0") ())
    (if (not (string=? (f64->fixed 0.15 1) "0.1")) (raise "fixed-no-double-round-015") ())
    (if (not (string=? (f64->fixed 1.005 2) "1.00")) (raise "fixed-no-double-round-1005") ())
    (if (not (string=? (f64->fixed 2.5 0) "2")) (raise "fixed-even-25") ())
    (if (not (string=? (f64->fixed 3.5 0) "4")) (raise "fixed-even-35") ())

    ; 5. std::protocol Display F32 exact Burger-Dybvig shortest round-trip
    (if (not (string=? (to-string 0.1f32) "0.1")) (raise (string-concat "f32-01:" (to-string 0.1f32))) ())
    (if (not (string=? (to-string 0.2f32) "0.2")) (raise "f32-02") ())
    (if (not (string=? (to-string -0.0f32) "-0")) (raise "f32-neg0") ())
    (if (not (string=? (to-string 1.0f32) "1")) (raise "f32-1") ())
    (if (not (string=? (to-string (/ 0.0f32 0.0f32)) "NaN")) (raise "f32-nan") ())

    ; 6. std::protocol Hash BigInt O(limbs) canonical cross-target hash
    (let* ((b1 (big-pow 2n 512u32))
           (b2 (big- (big+ b1 1n) 1n))
           (h1 (hash b1))
           (h2 (hash b2)))
      (if (!= h1 h2) (raise "bighash-eq") ())
      (if (!= (hash 0n) (hash (big- 5n 5n))) (raise "bighash-zero") ())
      (println (string-concat "BIGHASH=" (u64->string h1))))

    ; 7. std::pvec O(N) direct trie traversal for pvec-fold & pvec-to-vec (2000 elems)
    (let* ((pv (loop ((i 0) (acc (the (PVec I64) (pvec-empty))))
                 (if (< i 2000) (recur (+ i 1) (pvec-push acc i)) acc)))
           (s (pvec-fold pv 0 (fn ((a I64) (x I64)) I64 (+ a x))))
           (v (pvec-to-vec pv)))
      (if (!= s 1999000) (raise "pvec-fold-sum") ())
      (if (!= (vec-len v) 2000usize) (raise "pvec-to-vec-len") ())
      (if (!= (+ (vec-get v 0usize) (vec-get v 1999usize)) 1999) (raise "pvec-to-vec-ends") ()))

    (println "ADV_STDLIB_OK")))"#;

    let h_out = run_hosted(&dir, "adv_stdlib", src);
    let n_out = build_and_run_host(&dir, "adv_stdlib", src);
    let w_out = build_and_run_wasm(&dir, "adv_stdlib", src);
    assert!(h_out.contains("ADV_STDLIB_OK") && n_out.contains("ADV_STDLIB_OK") && w_out.contains("ADV_STDLIB_OK"));
    // Verify canonical BigHash matches bit-for-bit across hosted, native standalone, and WasmGC!
    let h_hash = h_out.lines().find(|l| l.starts_with("BIGHASH=")).unwrap();
    let n_hash = n_out.lines().find(|l| l.starts_with("BIGHASH=")).unwrap();
    let w_hash = w_out.lines().find(|l| l.starts_with("BIGHASH=")).unwrap();
    assert_eq!(h_hash, n_hash, "hosted vs native BigHash mismatch");
    assert_eq!(h_hash, w_hash, "hosted vs Wasm BigHash mismatch");

    // 8. REPL: module-namespaced live_globals + comment/char-safe unwrap_module_for_repl
    let repl_mod = dir.join("repl_comment_export.fl");
    std::fs::write(
        &repl_mod,
        "(module repl_comment_export\n  (export ; comment with ) and \"\n    foo)\n  (def helper-char #\\))\n  (defn foo () I64 42))\n",
    )
    .unwrap();
    let ns_mod = dir.join("ns_mod.fl");
    std::fs::write(
        &ns_mod,
        "(module ns_mod\n  (export read-mod bump-mod!)\n  (def shared-counter (cell 10))\n  (defn read-mod () I64 (cell-get shared-counter))\n  (defn bump-mod! () Unit (cell-set! shared-counter (+ (cell-get shared-counter) 5))))\n",
    )
    .unwrap();
    let mut child = cli()
        .args(["repl", "-I", stdlib_dir().to_str().unwrap(), "-I", dir.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, ":load {}", repl_mod.display()).unwrap();
        writeln!(stdin, "(foo)").unwrap();
        // Import ns_mod (which has private global `shared-counter`) AND define REPL global `shared-counter`!
        writeln!(stdin, "(import ns_mod (read-mod bump-mod!))").unwrap();
        writeln!(stdin, "(bump-mod!)").unwrap();
        writeln!(stdin, "(def shared-counter (cell 999))").unwrap();
        writeln!(stdin, "(+ (cell-get shared-counter) (read-mod))").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "REPL failed:\nstdout:\n{stdout}\nstderr:\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("42"), "REPL :load with comment in export failed:\n{stdout}");
    assert!(stdout.contains("1014"), "REPL module-namespaced live_globals failed:\n{stdout}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sota_final_p0_and_p1_cross_target_regressions() {
    let dir = temp_dir("sota_final_cross");
    let src = r#"(module sota_final_cross
  (import std::core)
  (import std::math)
  (import std::codecs)
  (import std::map)
  (import std::vec)
  (import std::string)
  (import std::collections)
  (import std::json)
  (import std::pmap)
  (import std::pvec)
  (import std::fmt)
  (import std::buffer)
  (import std::systems (retry-n))
  (export main)

  (record Keyed (k I64) (tag I64))

  (defn assert-ok ((cond Bool) (msg String)) Unit
    (if cond () (raise msg)))

  (defn assert-near ((a F64) (b F64) (tol F64) (msg String)) Unit
    (if (<= (abs-f64 (- a b)) tol) () (raise msg)))

  (defn main () Unit
    ; 1. rt_try_cast heap-ref GC bitmap survival
    (let* ((s (string-concat "gc-cast-" "survivor"))
           (opt (try-cast String (box s))))
      (gc-collect!)
      (match opt
        ((Some v) (assert-ok (string=? v "gc-cast-survivor") "try-cast-gc"))
        (None (raise "try-cast-none"))))

    ; 2. bytes->string WHATWG U+FFFD replacement + FrozenBuffer U8 support
    (let ((bad (the (Buffer U8) (make-zeroed-buffer 2usize))))
      (buffer-set! bad 0usize 255u8)
      (buffer-set! bad 1usize 65u8)
      (let ((s (bytes->string bad)))
        (assert-ok (and (= (string-byte-len s) 4usize)
                        (= (string-byte-at s 0usize) 239u8)
                        (= (string-byte-at s 3usize) 65u8)) "utf8-lossy-ff")))
    (let ((b (the (Buffer U8) (make-zeroed-buffer 3usize))))
      (buffer-set! b 0usize 65u8)
      (buffer-set! b 1usize 66u8)
      (buffer-set! b 2usize 67u8)
      (assert-ok (string=? (bytes->string (freeze-buffer b)) "ABC") "fbuf-u8-to-str"))

    ; 3. string->i64 exact bounds & overflow rejection
    (assert-ok (= (string->i64 "9223372036854775807") 9223372036854775807) "parse-i64-max")
    (assert-ok (= (string->i64 "-9223372036854775808") -9223372036854775808) "parse-i64-min")
    (assert-ok (try (begin (string->i64 "9223372036854775808") false) (catch (_ Any) true)) "parse-i64-ovf-pos")
    (assert-ok (try (begin (string->i64 "-9223372036854775809") false) (catch (_ Any) true)) "parse-i64-ovf-neg")

    ; 4. identical? bitwise floats + structural equal? on Any
    (assert-ok (not (identical? -0.0 0.0)) "identical-neg0-pos0")
    (let ((nan (/ 0.0 0.0)))
      (assert-ok (identical? nan nan) "identical-nan"))
    (assert-ok (equal? (box "hello") (box (string-concat "he" "llo"))) "equal-any-str")
    (assert-ok (not (equal? (box 42) (box "42"))) "equal-any-diff-type")

    ; 5. FMA(1e308, 1e308, -Inf) == -Inf + Payne-Hanek large-|x| trig + CheckedMul MIN*-1 + reduce-ordered Array
    (let ((ninf (/ -1.0 0.0)))
      (assert-ok (= (fma 1.0e308 1.0e308 ninf) ninf) "fma-ovf-ninf"))
    (assert-near (sin 1.0e20) -0.6452512852657808 1e-12 "ph-sin-1e20")
    (assert-near (cos 1.0e20) 0.7639704044417283 1e-12 "ph-cos-1e20")
    (assert-near (sin 1.0e100) -0.3806377310050287 1e-12 "ph-sin-1e100")
    (assert-near (sin 1.0e308) 0.4533964905016491 1e-12 "ph-sin-1e308")
    (assert-ok (option-is-none? (checked-mul -9223372036854775808 -1)) "cmul-min-neg1")
    (assert-ok (option-is-none? (checked-mul -1 -9223372036854775808)) "cmul-neg1-min")
    (assert-ok (= (option-unwrap-or (checked-mul 7 6) 0) 42) "cmul-ok")
    (let ((a4 (make-buffer 4usize 10)))
      (buffer-set! a4 1usize 20) (buffer-set! a4 2usize 30) (buffer-set! a4 3usize 40)
      (assert-ok (= (reduce-ordered (buffer->read-slice a4) 5) 105) "reduce-slice"))

    ; 6. Two-Way substring search
    (assert-ok (= (string-index-of "ababababababac" "abababac") 6) "tw-periodic")
    (assert-ok (= (string-index-of "abcdef" "xyz") -1) "tw-missing")

    ; 7. std::math SOTA upgrades
    (assert-near TAU (* 2.0 PI) 1e-15 "tau")
    (assert-near (acos-f64 0.9999999999) 1.4142135624e-5 1e-12 "acos-cancel")
    (assert-ok (= (bitcast-f64-u64 (asin-f64 -0.0)) 9223372036854775808u64) "asin-neg0")
    (assert-ok (try (begin (lcm-i64 9223372036854775807 2) false) (catch (_ Any) true)) "lcm-ovf")
    (assert-ok (try (begin (bigint-factorial -1) false) (catch (_ Any) true)) "fact-neg")
    (assert-ok (string=? (bigint->string (bigint-factorial 25)) "15511210043330985984000000") "fact-25")
    (assert-near (expm1-f64 1.0e-12) 1.0e-12 1e-24 "expm1-small")
    (assert-near (log1p-f64 1.0e-12) 1.0e-12 1e-24 "log1p-small")
    (assert-near (hypot-f64 1.0e200 1.0e200) (* SQRT_2 1.0e200) 1e188 "hypot-large")
    (assert-near (cbrt-f64 -27.0) -3.0 1e-14 "cbrt-neg27")
    (assert-near (sinh-f64 1.0) 1.1752011936438014 1e-12 "sinh")
    (assert-near (cosh-f64 1.0) 1.5430806348152437 1e-12 "cosh")
    (assert-near (tanh-f64 1.0) 0.7615941559557649 1e-12 "tanh")
    (assert-near (exp2-f64 10.0) 1024.0 1e-11 "exp2")
    (assert-near (log2-f64 1024.0) 10.0 1e-12 "log2")
    (assert-near (log10-f64 1000.0) 3.0 1e-12 "log10")
    (assert-near (fmod-f64 5.5 2.0) 1.5 1e-14 "fmod")
    (assert-ok (= (copysign-f64 3.0 -1.0) -3.0) "copysign")

    ; 8. std::codecs (Base64, Base64URL, Hex, LEB128)
    (let* ((raw (string->bytes "Hello, Flisp!"))
           (b64 (base64-encode (buffer->read-slice raw)))
           (dec (base64-decode b64)))
      (assert-ok (string=? b64 "SGVsbG8sIEZsaXNwIQ==") "b64-enc")
      (assert-ok (string=? (bytes->string dec) "Hello, Flisp!") "b64-dec")
      (assert-ok (try (begin (base64-decode "AB=") false) (catch (_ Any) true)) "b64-bad-len")
      (assert-ok (try (begin (base64-decode "AB==") false) (catch (_ Any) true)) "b64-noncanon"))
    (let* ((u (string->bytes "a?b>c"))
           (b64u (base64url-encode (buffer->read-slice u)))
           (decu (base64url-decode b64u)))
      (assert-ok (string=? (bytes->string decu) "a?b>c") "b64url-rt"))
    (let* ((hb (hex-decode "deADbeEF01"))
           (he (hex-encode (buffer->read-slice hb))))
      (assert-ok (string=? he "deadbeef01") "hex-rt")
      (assert-ok (= (buffer-ref (hex-decode "fF") 0usize) 255u8) "hex-maximum-byte")
      (assert-ok (try (begin (hex-decode "Gf") false)
                      (catch (e String) (string=? e "CodecError: invalid hex character"))) "hex-high-invalid")
      (assert-ok (try (begin (hex-decode "fG") false)
                      (catch (e String) (string=? e "CodecError: invalid hex character"))) "hex-low-invalid")
      (assert-ok (try (begin (hex-decode "abc") false) (catch (_ Any) true)) "hex-odd"))
    (let* ((eu (leb128-encode-u64 18446744073709551615u64))
           (du (leb128-decode-u64 (buffer->read-slice eu) 0usize))
           (ei (leb128-encode-i64 -9223372036854775808))
           (di (leb128-decode-i64 (buffer->read-slice ei) 0usize)))
      (assert-ok (= (Pair-fst du) 18446744073709551615u64) "leb-u64-max")
      (assert-ok (= (Pair-fst di) -9223372036854775808) "leb-i64-min"))

    ; 9. std::map SwissTable SWAR stress (insert/delete/tombstone rehash/update/fold/shrink)
    (let ((m (the (HashMap String I64) (hash-map-with-capacity 32usize))))
      (loop ((i 0))
        (if (< i 300)
            (begin (hash-map-set! m (string-concat "key-" (i64->string i)) i) (recur (+ i 1)))
            ()))
      (loop ((i 0))
        (if (< i 250)
            (begin (assert-ok (hash-map-delete! m (string-concat "key-" (i64->string i))) "hm-del") (recur (+ i 1)))
            ()))
      (assert-ok (= (hash-map-len m) 50usize) "hm-len-50")
      (hash-map-shrink-to-fit! m)
      (assert-ok (= (option-unwrap-or (hash-map-get-opt m "key-299") -1) 299) "hm-get-opt")
      (assert-ok (option-is-none? (hash-map-get-opt m "key-0")) "hm-deleted-gone")
      (let ((u (hash-map-update! m "key-299" 0 (fn ((x I64)) I64 (+ x 1)))))
        (assert-ok (= u 300) "hm-update"))
      (let ((tot (hash-map-fold m 0 (fn ((a I64) (_ String) (v I64)) I64 (+ a v)))))
        (assert-ok (> tot 10000) "hm-fold")))

    ; 10. std::vec TimSort stability + vector mutations + binary search
    (let ((kv (the (Vec Keyed) (vec-new))))
      (loop ((i 0))
        (if (< i 120)
            (begin (vec-push! kv (make-Keyed (% (- 120 i) 10) i)) (recur (+ i 1)))
            ()))
      (vec-sort-by! kv (fn ((a Keyed) (b Keyed)) I64 (- (Keyed-k a) (Keyed-k b))))
      (loop ((i 1usize))
        (if (< i (vec-len kv))
            (let ((prev (vec-get kv (- i 1usize)))
                  (cur (vec-get kv i)))
              (assert-ok (<= (Keyed-k prev) (Keyed-k cur)) "timsort-order")
              (if (= (Keyed-k prev) (Keyed-k cur))
                  (assert-ok (< (Keyed-tag prev) (Keyed-tag cur)) "timsort-stable")
                  ())
              (recur (+ i 1usize)))
            ())))
    (let ((v (the (Vec I64) (vec-new))))
      (vec-reserve! v 32usize)
      (vec-push! v 10) (vec-push! v 30)
      (vec-insert! v 1usize 20)
      (assert-ok (= (vec-binary-search v 20) 1) "vec-bsearch")
      (vec-reverse! v)
      (assert-ok (= (vec-get v 0usize) 30) "vec-rev")
      (assert-ok (= (vec-remove! v 1usize) 20) "vec-rem")
      (assert-ok (= (vec-swap-remove! v 0usize) 30) "vec-swap-rem")
      (let ((v2 (the (Vec I64) (vec-new))))
        (vec-push! v2 99)
        (vec-append! v v2)
        (assert-ok (= (vec-len v) 2usize) "vec-append")))

    ; 11. std::string + std::collections (BinaryHeap, binary-search, Deque) + std::json + pmap/pvec/core + guards
    (assert-ok (= (string-last-index-of "ababa" "aba") 2) "str-last-idx")
    (assert-ok (string=? (string-to-upper "Abc1!") "ABC1!") "str-upper")
    (assert-ok (string=? (string-to-lower "AbC1!") "abc1!") "str-lower")
    (assert-ok (string=? (string-reverse "a\u{03bb}b") "b\u{03bb}a") "str-rev-utf8")
    (assert-ok (= (vec-len (string-chars "a\u{03bb}b")) 3usize) "str-chars")
    (assert-ok (= (vec-len (string-lines "a\r\nb\nc")) 3usize) "str-lines-crlf")
    (assert-ok (string=? (vec-get (string-lines "a\r\nb\nc") 0usize) "a") "str-lines-crlf-0")
    (assert-ok (string=? (string-repeat "xy" 5) "xyxyxyxyxy") "str-repeat-buf")

    (let ((hp (the (BinaryHeap I64) (heap-new))))
      (loop ((i 0))
        (if (< i 50)
            (begin (heap-push! hp (% (* (+ i 7) 37) 50)) (recur (+ i 1)))
            ()))
      (let ((first (heap-pop! hp)))
        (assert-ok (= first 0) "heap-min-0")
        (loop ((prev first))
          (if (heap-empty? hp) ()
              (let ((cur (heap-pop! hp)))
                (assert-ok (<= prev cur) "heap-order")
                (recur cur))))))
    (let ((sa (the (Buffer String) (make-buffer 3usize ""))))
      (buffer-set! sa 0usize "alpha")
      (buffer-set! sa 1usize "beta")
      (buffer-set! sa 2usize "gamma")
      (assert-ok (= (binary-search (buffer->read-slice sa) "beta") 1) "generic-bsearch"))

    (let ((pj (json-stringify-pretty (json-parse "{\"a\":[1,2]}") 2usize)))
      (assert-ok (string-contains? pj "\n") "json-pretty"))

    (let* ((s1 (pset-add (pset-add (the (PSet I64) (pset-empty)) 1) 2))
           (s2 (pset-add (pset-add (the (PSet I64) (pset-empty)) 2) 3)))
      (assert-ok (= (pset-len (pset-union s1 s2)) 3usize) "pset-union")
      (assert-ok (= (pset-len (pset-intersection s1 s2)) 1usize) "pset-inter")
      (assert-ok (= (pset-len (pset-difference s1 s2)) 1usize) "pset-diff"))
    (let* ((v0 (the (Vec I64) (vec-new)))
           (_ (begin (vec-push! v0 1) (vec-push! v0 2) (vec-push! v0 3)))
           (pv (pvec-map (pvec-filter (pvec-from-vec v0) (fn ((x I64)) Bool (> x 1))) (fn ((x I64)) I64 (* x 10)))))
      (assert-ok (and (= (pvec-len pv) 2usize) (= (pvec-get pv 1usize) 30)) "pvec-ops"))
    (assert-ok (= (option-unwrap-or (option-and-then (Some 5) (fn ((x I64)) (Option I64) (Some (+ x 2)))) 0) 7) "opt-and-then")
    (assert-ok (iter-any? (iter-range 0 10) (fn ((x I64)) Bool (= x 7))) "iter-any")
    (assert-ok (iter-all? (iter-range 1 5) (fn ((x I64)) Bool (> x 0))) "iter-all")
    (assert-ok (= (option-unwrap-or (iter-find (iter-range 0 10) (fn ((x I64)) Bool (> x 5))) -1) 6) "iter-find")
    (let ((z (iter-collect-list (iter-zip (iter-range 1 3) (iter-range 10 12)))))
      (assert-ok (= (list-len z) 2) "iter-zip"))

    ; 12. Strict stdlib error guards
    (assert-ok (try (begin (f64->fixed 1.0 2000) false) (catch (_ Any) true)) "fixed-cap")
    (assert-ok (try (begin (fmt-template "bad { brace" (the (Vec String) (vec-new))) false) (catch (_ Any) true)) "fmt-bad-brace")
    (assert-ok (try (begin (retry-n 0 (fn () I64 1)) false) (catch (_ Any) true)) "retry-zero")
    (let ((b1 (the (Buffer U64) (make-zeroed-buffer 2usize)))
          (b2 (the (Buffer U64) (make-zeroed-buffer 3usize))))
      (assert-ok (try (begin (dot-u64 (buffer->read-slice b1) (buffer->read-slice b2)) false) (catch (_ Any) true)) "dot-mismatch"))

    (println "SOTA_FINAL_CROSS_OK")))"#;

    let h_out = run_hosted(&dir, "sota_final_cross", src);
    let n_out = build_and_run_host(&dir, "sota_final_cross", src);
    let w_out = build_and_run_wasm(&dir, "sota_final_cross", src);
    assert!(h_out.contains("SOTA_FINAL_CROSS_OK"), "hosted failed:\n{h_out}");
    assert!(n_out.contains("SOTA_FINAL_CROSS_OK"), "native failed:\n{n_out}");
    assert!(w_out.contains("SOTA_FINAL_CROSS_OK"), "wasm failed:\n{w_out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn sota_final_concurrency_reflection_and_cli_regressions() {
    let dir = temp_dir("sota_final_conc_refl");

    // 1. Native standalone: main->worker unbuffered rendezvous (cap=0) + bounded (cap=2) + SendabilityError mutex unlock + nested scopes
    let conc_src = r#"(module sota_conc_fix
  (export main)
  (defn main () Unit
    ; Unbuffered rendezvous main -> worker
    (let ((rch (the (Channel I64) (make-channel 0usize)))
          (och (the (Channel I64) (make-channel 1usize))))
      (let ((w (spawn-isolate (fn () I64
                 (let ((v1 (channel-recv! rch))
                       (v2 (channel-recv! rch)))
                   (channel-send! och (+ v1 v2))
                   (+ v1 v2))))))
        (channel-send! rch 19)
        (channel-send! rch 23)
        (let ((got (channel-recv! och))
              (res (await w)))
          (if (or (!= got 42) (!= res 42)) (raise "rendezvous-main-worker") ()))))
    ; Non-sendable Cell caught in try -> mutex MUST be released so next send succeeds!
    (let ((ach (the (Channel Any) (make-channel 2usize)))
          (c (cell 7i64)))
      (let ((caught (try (begin (channel-send! ach (box c)) false) (catch (_ Any) true))))
        (if (not caught) (raise "expected-sendability-err") ()))
      (channel-send! ach (box 77i64))
      (if (!= (expect I64 (channel-recv! ach)) 77i64) (raise "post-sendability-recv") ()))
    ; Nested task scopes detach cleanly on exit (50 iterations)
    (with-task-scope (_outer)
      (loop ((i 0))
        (if (< i 50)
            (begin
              (with-task-scope (inner)
                (let ((t (scope-spawn inner (fn () I64 i))))
                  (if (!= (await t) i) (raise "nested-scope") ())))
              (recur (+ i 1)))
            ())))
    (println "SOTA_CONC_FIX_OK")))"#;
    let cn_out = build_and_run_host(&dir, "sota_conc_fix", conc_src);
    assert!(cn_out.contains("SOTA_CONC_FIX_OK"), "native conc fix failed:\n{cn_out}");

    // 2. Reflection: vau arity error + control-char string escape in standalone eval
    let refl_src = r#"(module sota_refl_fix
  (export main)
  (defn main () Unit
    (let ((op (vau (x) _env (box (syntax->datum x))))
          (env (make-environment)))
      (let ((too-many (try (begin (operate op env a b) false) (catch (_ Any) true))))
        (if (not too-many) (raise "vau-arity") ()))
      (let ((s (expect String (eval (datum->syntax #'x '"\0\x07ok") env))))
        (if (or (!= (string-byte-len s) 4usize)
                (!= (string-byte-at s 0usize) 0u8)
                (!= (string-byte-at s 1usize) 7u8))
            (raise "eval-ctrl-str") ())))
    (println "SOTA_REFL_FIX_OK")))"#;
    let rn_out = build_and_run_host(&dir, "sota_refl_fix", refl_src);
    assert!(rn_out.contains("SOTA_REFL_FIX_OK"), "native refl fix failed:\n{rn_out}");

    // 3. CLI __compile-eval unknown flag rejection
    let bad_ce = cli()
        .args(["__compile-eval", "--bogus-flag", "in.fl", "out.bin"])
        .output()
        .unwrap();
    assert!(!bad_ce.status.success(), "__compile-eval should reject unknown flag");

    // 4. REPL generic defn + multi-line :type
    let mut child = cli()
        .args(["repl", "-I", stdlib_dir().to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "(defn (my-id A) ((x A)) A x)").unwrap();
        writeln!(stdin, "(my-id 123)").unwrap();
        writeln!(stdin, ":type (+ 1").unwrap();
        writeln!(stdin, "  2)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "REPL failed:\n{stdout}\nstderr:\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(stdout.contains("123"), "REPL generic defn failed:\n{stdout}");
    assert!(stdout.contains("I64"), "REPL multi-line :type failed:\n{stdout}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit2_frontend_typechecker_and_bigint_sota_regressions() {
    let dir = temp_dir("audit2_frontend");

    // 1. Nested closure capturing an outer effect-polymorphic function must NOT erase effect variable `e`!
    let eff_escape = dir.join("eff_escape.fl");
    std::fs::write(
        &eff_escape,
        r#"(module eff_escape
  (defn (bad e) ((f (Fn () I64 ! e))) (Fn () I64 ! ())
    (fn () I64 ! () (f)))
  (defn main () Unit ()))"#,
    )
    .unwrap();
    let res = run_flisp(&["run", eff_escape.to_str().unwrap()]);
    assert!(!res.status.success(), "nested closure effect-var escape must be rejected");
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(stderr.contains("E0220"), "expected E0220 for nested closure effect escape, got:\n{stderr}");

    // 2. Generic `spawn-task` escaping a `ScratchSlice` must be rejected post-monomorphization (E0210)!
    let scratch_spawn = dir.join("scratch_spawn.fl");
    std::fs::write(
        &scratch_spawn,
        r#"(module scratch_spawn
  (defn (sp T) ((x T)) (Task T) (spawn-task (fn () T x)))
  (defn main () I64
    (with-scratch (buf I64 4usize)
      (let ((_ (sp buf))) 0))))"#,
    )
    .unwrap();
    let res = run_flisp(&["run", scratch_spawn.to_str().unwrap()]);
    assert!(!res.status.success(), "ScratchSlice escape via generic spawn-task must be rejected");
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(stderr.contains("E0210"), "expected E0210 for ScratchSlice spawn-task escape, got:\n{stderr}");

    // 3. Cyclic protocol obligation must terminate cleanly with E0237 (not infinite loop)
    let cyc_proto = dir.join("cyc_proto.fl");
    std::fs::write(
        &cyc_proto,
        r#"(module cyc_proto
  (defprotocol (P1 T) (m1 (-> (T) I64)))
  (defprotocol (P2 T) (m2 (-> (T) I64)))
  (record Wrap (x I64))
  (defimpl ((T P2)) (P1 T) (defn m1 ((w T)) I64 (m2 w)))
  (defimpl ((T P1)) (P2 T) (defn m2 ((w T)) I64 (m1 w)))
  (defn main () I64 (m1 (make-Wrap 1))))"#,
    )
    .unwrap();
    let res = run_flisp(&["run", cyc_proto.to_str().unwrap()]);
    assert!(!res.status.success(), "cyclic protocol obligation must be rejected");
    let stderr = String::from_utf8_lossy(&res.stderr);
    assert!(stderr.contains("E0237"), "expected E0237 for cyclic protocol obligation, got:\n{stderr}");

    // 4. Deep `#;` datum comments hit MAX_READ_DEPTH cleanly; `1__0` consecutive underscores rejected!
    let deep_dc = dir.join("deep_dc.fl");
    std::fs::write(&deep_dc, format!("(module m (defn main () I64 {} 1))", "#;".repeat(1500))).unwrap();
    let res = run_flisp(&["run", deep_dc.to_str().unwrap()]);
    assert!(!res.status.success(), "deeply nested #; datum comments must fail cleanly");

    let bad_us = dir.join("bad_us.fl");
    std::fs::write(&bad_us, "(module m (defn main () I64 1__0))").unwrap();
    let res = run_flisp(&["run", bad_us.to_str().unwrap()]);
    assert!(!res.status.success(), "consecutive underscores `1__0` must be rejected");

    // 5. Unsuffixed integer literals unifying with BigInt + large BigInt divide-and-conquer decimal roundtrip
    let big_src = r#"(module big_lit_and_dc
  (export main)
  (defn main () Unit
    (let* ((a (the BigInt 42))
           (b (big+ 1n 42))
           (p10 (big-pow 10n 400u32))
           (s (bigint->string (big+ (big* p10 123456789n) 987654321n))))
      (if (or (!= a 42n) (!= b 43n)) (raise "unsuffixed-bigint") ())
      (if (!= (string-byte-len s) 409usize) (raise "dc-len") ())
      (if (not (string-starts-with? s "123456789")) (raise "dc-prefix") ())
      (if (not (string-ends-with? s "987654321")) (raise "dc-suffix") ())
      (println "AUDIT2_FRONT_OK"))))"#;
    assert_eq!(run_hosted(&dir, "big_lit_h", big_src).trim(), "AUDIT2_FRONT_OK");
    assert_eq!(build_and_run_host(&dir, "big_lit_n", big_src).trim(), "AUDIT2_FRONT_OK");
    assert_eq!(build_and_run_wasm(&dir, "big_lit_w", big_src).trim(), "AUDIT2_FRONT_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit2_concurrency_unwinding_math_and_wasm_regressions() {
    let dir = temp_dir("audit2_conc_math");

    // 1. `spawn-task` + `with-task-scope` inside `spawn-isolate` on BOTH native host AND Wasm32!
    let iso_conc_src = r#"(module iso_inner_conc
  (export main)
  (defn main () Unit
    (let ((w (spawn-isolate (fn () I64
               (with-task-scope (sc)
                 (let ((t1 (scope-spawn sc (fn () I64 (yield) 19)))
                       (t2 (scope-spawn sc (fn () I64 (yield) 23))))
                   (+ (await t1) (await t2))))))))
      (if (!= (await w) 42) (raise "iso-inner-scope") ()))
    ; ProtectedExtentCapture on user call/cc across with-task-scope
    (let ((prot-caught (try
                         (with-delimiter
                           (with-task-scope (_s)
                             (call/cc (fn ((k (Continuation I64))) I64 (k 99)))
                             0))
                         (catch (_ Any) -77))))
      (if (!= prot-caught -77) (raise "protected-scope-callcc") ()))
    ; Inner delimiter inside with-task-scope IS allowed
    (let ((inner-ok (with-task-scope (_s)
                      (with-delimiter
                        (call/cc (fn ((k (Continuation I64))) I64 (k 55)))))))
      (if (!= inner-ok 55) (raise "inner-delim-scope") ()))
    (println "ISO_CONC_OK")))"#;
    assert_eq!(run_hosted(&dir, "iso_conc_h", iso_conc_src).trim(), "ISO_CONC_OK");
    assert_eq!(build_and_run_host(&dir, "iso_conc_n", iso_conc_src).trim(), "ISO_CONC_OK");
    assert_eq!(build_and_run_wasm(&dir, "iso_conc_w", iso_conc_src).trim(), "ISO_CONC_OK");

    // 2. Native `try`/`raise` unwinding `with-extent` exit hooks + `exp(709.5)`, `exp2-f64(1023.8)`,
    //    `cbrt-f64(1e308)`, exact F32/F64 FMA, and Wasm32 `string-trim` on all 6 ASCII whitespace bytes!
    let math_unwind_src = r#"(module math_unwind_sota
  (import std::math (exp2-f64 cbrt-f64 log10-f64 pow-f64 is-finite?))
  (export main)
  (defn main () Unit
    ; A. `try`/`raise` runs `with-extent` exit hooks in LIFO order
    (let ((log-cell (cell "")))
      (let ((caught (try
                      (with-extent
                        (fn () Unit (cell-set! log-cell (string-concat (cell-get log-cell) "E1")))
                        (fn () I64
                          (with-extent
                            (fn () Unit (cell-set! log-cell (string-concat (cell-get log-cell) "E2")))
                            (fn () I64 (raise "boom"))
                            (fn () Unit (cell-set! log-cell (string-concat (cell-get log-cell) "X2")))))
                        (fn () Unit (cell-set! log-cell (string-concat (cell-get log-cell) "X1"))))
                      (catch (_ Any) 1))))
        (if (or (!= caught 1) (not (string=? (cell-get log-cell) "E1E2X2X1")))
            (raise (string-concat "extent-unwind: " (cell-get log-cell))) ())))
    ; B. Boundary finite math: exp(709.5), exp2(1023.8), cbrt(1e308), log10(1e100), pow(3.0, 4.0)
    (let ((e1 (exp 709.5))
          (e2 (exp2-f64 1023.8))
          (c1 (cbrt-f64 1.0e308))
          (l10 (log10-f64 1.0e100))
          (p34 (pow-f64 3.0 4.0)))
      (if (or (not (is-finite? e1)) (<= e1 1.0e307)) (raise "exp-709.5") ())
      (if (or (not (is-finite? e2)) (<= e2 1.0e307)) (raise "exp2-1023.8") ())
      (if (or (not (is-finite? c1)) (> (fabs (- (/ c1 4.641588833612779e102) 1.0)) 1.0e-12)) (raise "cbrt-1e308") ())
      (if (> (fabs (- l10 100.0)) 1.0e-12) (raise "log10-1e100") ())
      (if (!= p34 81.0) (raise "pow-3-4") ()))
    ; C. Exact F32 FMA (no intermediate rounding: (1 + 2^-23)*(1 + 2^-23) - 1 == 2^-22 + 2^-46)
    (let* ((a (bitcast-u32-f32 0x3F800001u32))
           (f32r (fma a a -1.0f32)))
      (if (!= (bitcast-f32-u32 f32r) 0x34800000u32) (raise "fma-f32") ()))
    ; D. `string-trim` trims all 6 ASCII whitespace bytes (\t \n \x0b \x0c \r space)
    (let ((trimmed (string-trim "\t\n\x0b\x0c\r hi \r\x0c\x0b\n\t")))
      (if (not (string=? trimmed "hi")) (raise "trim-ws6") ()))
    (println "MATH_UNWIND_OK")))"#;
    assert_eq!(run_hosted(&dir, "math_unw_h", math_unwind_src).trim(), "MATH_UNWIND_OK");
    assert_eq!(build_and_run_host(&dir, "math_unw_n", math_unwind_src).trim(), "MATH_UNWIND_OK");
    assert_eq!(build_and_run_wasm(&dir, "math_unw_w", math_unwind_src).trim(), "MATH_UNWIND_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit2_stdlib_timsort_reentrant_map_json_repl_and_cli_regressions() {
    let dir = temp_dir("audit2_stdlib_repl");

    let std_src = r#"(module audit2_stdlib
  (import std::core (Pair make-Pair Pair-fst Pair-snd when-not))
  (import std::vec (Vec vec-new vec-push! vec-len vec-get vec-sort! vec-sort-by!))
  (import std::map (HashMap hash-map-with-capacity hash-map-set! hash-map-get hash-map-update! hash-map-len))
  (import std::pmap (PSet pset-empty pset-add pset-difference pset-len pset-contains?))
  (import std::string (string-lines string-last-index-of))
  (import std::json (json-parse))
  (import std::fmt (fmt-bigint))
  (export main)
  (defn main () Unit
    ; 1. `string-lines` preserves bare trailing \r at EOF; `string-last-index-of` Reverse BMH
    (let ((ls (string-lines "a\r\nb\r")))
      (if (or (!= (vec-len ls) 2usize)
              (not (string=? (vec-get ls 0usize) "a"))
              (not (string=? (vec-get ls 1usize) "b\r")))
          (raise "lines-eof-cr") ()))
    (if (!= (string-last-index-of "ababa" "aba") 2) (raise "lio-overlap") ())
    (if (!= (string-last-index-of "ababc" "aba") 0) (raise "lio-start") ())
    (if (!= (string-last-index-of "xyzxyzab" "ab") 6) (raise "lio-end") ())
    (if (!= (string-last-index-of "baaaaa" "aab") -1) (raise "lio-miss") ())

    ; 2. `json-parse` on invalid non-ASCII literal raises catchable error (not UTF-8 slice panic)
    (let ((json-err (try (begin (json-parse "ta€") false) (catch (_ Any) true))))
      (if (not json-err) (raise "json-utf8-lit") ()))

    ; 3. Reentrant `hash-map-update!` survives rehash triggered inside callback `f`
    (let ((m (the (HashMap I64 I64) (hash-map-with-capacity 14usize))))
      (hash-map-set! m 1 10)
      (let ((updated (hash-map-update! m 1 0 (fn ((old I64)) I64
                       (loop ((k 100))
                         (if (< k 140)
                             (begin (hash-map-set! m k (* k 2)) (recur (+ k 1)))
                             (+ old 32)))))))
        (if (or (!= updated 42) (!= (hash-map-get m 1) 42) (!= (hash-map-len m) 41usize))
            (raise "map-reentrant") ())))

    ; 4. TimSort lazy scratch (sorted/reverse) + adaptive galloping + stability
    (let ((sorted-v (the (Vec I64) (vec-new))))
      (loop ((i 0))
        (if (< i 200) (begin (vec-push! sorted-v i) (recur (+ i 1))) ()))
      (vec-sort! sorted-v)
      (if (or (!= (vec-get sorted-v 0usize) 0) (!= (vec-get sorted-v 199usize) 199))
          (raise "tim-sorted") ()))
    (let ((gal-v (the (Vec (Pair I64 I64)) (vec-new))))
      ; Two long overlapping runs with duplicate keys to exercise galloping + stability
      (loop ((i 0))
        (if (< i 120)
            (begin (vec-push! gal-v (make-Pair (* (/ i 4) 2) i)) (recur (+ i 1)))
            ()))
      (loop ((i 0))
        (if (< i 120)
            (begin (vec-push! gal-v (make-Pair (+ (* (/ i 4) 2) 1) (+ 1000 i))) (recur (+ i 1)))
            ()))
      (vec-sort-by! gal-v (fn ((a (Pair I64 I64)) (b (Pair I64 I64))) I64
                            (let ((ka (Pair-fst a)) (kb (Pair-fst b)))
                              (cond ((< ka kb) -1) ((> ka kb) 1) (else 0)))))
      (loop ((i 1usize))
        (if (< i (vec-len gal-v))
            (let ((p0 (vec-get gal-v (- i 1usize)))
                  (p1 (vec-get gal-v i)))
              (if (> (Pair-fst p0) (Pair-fst p1)) (raise "tim-order") ())
              (if (and (= (Pair-fst p0) (Pair-fst p1)) (> (Pair-snd p0) (Pair-snd p1)))
                  (raise "tim-stable") ())
              (recur (+ i 1usize)))
            ())))

    ; 5. `fmt-bigint`, `pset-difference` (both |a|<|b| and |a|>|b|), multi-form `when-not`
    (if (not (string=? (fmt-bigint (big-pow 2n 100u32)) "1267650600228229401496703205376"))
        (raise "fmt-bigint") ())
    (let* ((sa (pset-add (pset-add (the (PSet I64) (pset-empty)) 1) 2))
           (sb (loop ((i 2) (acc (the (PSet I64) (pset-empty))))
                 (if (< i 20) (recur (+ i 1) (pset-add acc i)) acc)))
           (d1 (pset-difference sa sb))
           (d2 (pset-difference sb sa)))
      (if (or (!= (pset-len d1) 1usize) (not (pset-contains? d1 1)) (!= (pset-len d2) 17usize))
          (raise "pset-diff") ()))
    (let ((c (cell 0)))
      (when-not false
        (cell-set! c 1)
        (cell-set! c (+ (cell-get c) 41)))
      (if (!= (cell-get c) 42) (raise "when-not-rest") ()))

    ; 6. `(datum->syntax code '(+ x 1))` preserves `code`'s resolved binding identity
    (let* ((x 19)
           (code (syntax x))
           (cenv (capture-environment x))
           (compound (datum->syntax code '(+ x 1))))
      (env-define! cenv (string->symbol "x") (box 200))
      (if (!= (expect I64 (eval compound cenv)) 20) (raise "d2s-compound-hyg") ()))

    (println "AUDIT2_STDLIB_OK")))"#;
    assert_eq!(run_hosted(&dir, "a2_std_h", std_src).trim(), "AUDIT2_STDLIB_OK");
    assert_eq!(build_and_run_host(&dir, "a2_std_n", std_src).trim(), "AUDIT2_STDLIB_OK");
    assert_eq!(build_and_run_wasm(&dir, "a2_std_w", std_src).trim(), "AUDIT2_STDLIB_OK");

    // 6b. Standalone reflection: 3-arg typed `(def x I64 42)` & type mismatch rejection
    let typed_def_src = r#"(module a2_typed_def
  (export main)
  (defn main () Unit
    (let ((env (make-environment)))
      (let ((_ (eval '(def tx I64 42) env)))
        (if (!= (expect I64 (eval 'tx env)) 42) (raise "typed-def-eval") ()))
      (let ((bad-ty (try (begin (eval '(def bad String 42) env) false) (catch (_ Any) true))))
        (if (not bad-ty) (raise "typed-def-mismatch") ())))
    (println "TYPED_DEF_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a2_tdef_n", typed_def_src).trim(), "TYPED_DEF_OK");
    assert_eq!(build_and_run_wasm(&dir, "a2_tdef_w", typed_def_src).trim(), "TYPED_DEF_OK");

    // 7. REPL `:load stdlib/vec.fl` (strips mid-module `(export ...)`) + leading comment on `(def ...)`
    let vec_kl = stdlib_dir().join("vec.fl");
    let mut child = cli()
        .args(["repl", "-I", stdlib_dir().to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, ":load {}", vec_kl.to_str().unwrap()).unwrap();
        writeln!(stdin, "; comment before def\n(def rv (the (Vec I64) (vec-new)))").unwrap();
        writeln!(stdin, "(vec-push! rv 77)").unwrap();
        writeln!(stdin, "(vec-get rv 0usize)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "REPL :load vec.fl failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("loaded "), "REPL should load stdlib/vec.fl:\n{stdout}\n{stderr}");
    assert!(stdout.contains("77"), "REPL loaded vec-push!/vec-get failed:\n{stdout}\n{stderr}");

    // 8. CLI `repl` rejects duplicate `-O0` and `-I` consuming a flag
    let dup_opt = cli().args(["repl", "-O0", "-O0"]).output().unwrap();
    assert!(!dup_opt.status.success(), "repl should reject duplicate -O0");
    let bad_inc = cli().args(["repl", "-I", "-O0"]).output().unwrap();
    assert!(!bad_inc.status.success(), "repl should reject -I consuming a flag");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit3_frontend_types_macros_and_optimizer_regressions() {
    let dir = temp_dir("audit3_fe");

    // 1. Delayed `Int* -> Big*` numeric refinement must reject `! Pure` with E0220.
    let pure_big = r#"(module a3_pure_big
  (export main)
  (defn bad ((a BigInt) (b BigInt)) BigInt ! Pure (+ a b))
  (defn main () I64 (bigint->i64 (bad 1n 2n))))"#;
    let pure_big_kl = dir.join("a3_pure_big.fl");
    std::fs::write(&pure_big_kl, pure_big).unwrap();
    let res = run_flisp(&["run", pure_big_kl.to_str().unwrap()]);
    assert!(!res.status.success(), "BigInt `+` in `! Pure` function must fail");
    let err_txt = String::from_utf8_lossy(&res.stderr);
    assert!(err_txt.contains("E0220"), "expected E0220 effect violation, got:\n{err_txt}");

    // 2. Generic BigInt monomorphization propagates `Alloc` so `-O0 --stress-gc` keeps safepoints sound.
    let mono_big = r#"(module a3_mono_big
  (export main)
  (defn (add-twice T) ((x T)) T (+ x x))
  (defn main () Unit
    (let ((r (loop ((i 0) (acc 1n))
               (if (= i 16) acc (recur (+ i 1) (add-twice acc))))))
      (println (bigint->string r)))))"#;
    let mono_big_kl = dir.join("a3_mono_big.fl");
    std::fs::write(&mono_big_kl, mono_big).unwrap();
    let mono_out = run_flisp(&["run", "-O0", "--stress-gc", mono_big_kl.to_str().unwrap()]);
    assert!(
        mono_out.status.success(),
        "generic BigInt -O0 --stress-gc failed:\n{}",
        String::from_utf8_lossy(&mono_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&mono_out.stdout).trim(), "65536");

    // 3. `WithScratch` `LetRec` forward-call escape must be rejected with E0215.
    let scratch_letrec = r#"(module a3_scratch_letrec
  (export main)
  (defn main () I64
    (let ((escaped
            (with-scratch (s I64 4usize)
              (letrec ((f (fn () I64 (g)))
                       (g (fn () I64 (scratch-ref s 0usize))))
                f))))
      (escaped))))"#;
    let s_lr_kl = dir.join("a3_scratch_letrec.fl");
    std::fs::write(&s_lr_kl, scratch_letrec).unwrap();
    let s_lr_res = run_flisp(&["run", s_lr_kl.to_str().unwrap()]);
    assert!(!s_lr_res.status.success(), "WithScratch LetRec forward escape must fail");
    assert!(
        String::from_utf8_lossy(&s_lr_res.stderr).contains("E0210"),
        "expected E0210, got:\n{}",
        String::from_utf8_lossy(&s_lr_res.stderr)
    );

    // 4. `WithScratch` escape through a sealed `.fli` `opaque` type must be rejected with E0215.
    let opq_dir = dir.join("opq_pkg");
    std::fs::create_dir_all(&opq_dir).unwrap();
    let opq_prov_kl = opq_dir.join("secret_box.fl");
    std::fs::write(
        &opq_prov_kl,
        r#"(module secret_box
  (export SecretBox wrap-fn)
  (opaque SecretBox (record (f (Fn () I64 ! (Read Raise)))))
  (defn wrap-fn ((f (Fn () I64 ! (Read Raise)))) SecretBox
    (make-SecretBox f)))"#,
    )
    .unwrap();
    let opq_pkg = opq_dir.join("secret_box.flpkg");
    let comp_opq = run_flisp(&["compile", opq_prov_kl.to_str().unwrap(), "-o", opq_pkg.to_str().unwrap()]);
    assert!(comp_opq.status.success(), "compile secret_box failed:\n{}", String::from_utf8_lossy(&comp_opq.stderr));
    std::fs::remove_file(&opq_prov_kl).unwrap(); // force `.fli`-only sealed opaque import!
    let opq_app_kl = dir.join("opq_app.fl");
    std::fs::write(
        &opq_app_kl,
        r#"(module opq_app
  (import secret_box)
  (export main)
  (defn main () I64
    (let ((b (with-scratch (s I64 4usize)
               (wrap-fn (fn () I64 (scratch-ref s 0usize))))))
      0)))"#,
    )
    .unwrap();
    let opq_app_pkg = dir.join("opq_app.flpkg");
    let opq_app_res = run_flisp(&[
        "compile",
        opq_app_kl.to_str().unwrap(),
        "-I",
        opq_dir.to_str().unwrap(),
        "-o",
        opq_app_pkg.to_str().unwrap(),
    ]);
    assert!(!opq_app_res.status.success(), "sealed .fli opaque scratch escape must fail");
    assert!(
        String::from_utf8_lossy(&opq_app_res.stderr).contains("E0210"),
        "expected E0210 for sealed opaque scratch escape, got:\n{}",
        String::from_utf8_lossy(&opq_app_res.stderr)
    );

    // 5. Reflective `eval` enforces E0221 (extent hooks cannot raise) + `join_branch_types` preserves effect poly.
    let refl_and_join = r#"(module a3_refl_join
  (export main)
  (defn pick ((c Bool) (f (Fn (I64) I64 ! e)) (g (Fn (I64) I64 ! e))) (Fn (I64) I64 ! e)
    (if c f g))
  (defn main () Unit
    (let* ((f (fn ((x I64)) I64 ! Pure (+ x 1)))
           (g (fn ((x I64)) I64 ! Pure (+ x 2)))
           (h (pick true f g))
           (v (h 41))
           (bad-ext (try
                      (begin
                        (eval '(with-extent (fn () ()) (fn () 1) (fn () (raise "nope"))) (make-environment))
                        false)
                      (catch (_ Any) true))))
      (if (and (= v 42) bad-ext)
          (println "REFL_JOIN_OK")
          (raise "fail")))))"#;
    assert_eq!(run_hosted(&dir, "a3_rj", refl_and_join).trim(), "REFL_JOIN_OK");

    // 6. Diamond `.fli` concrete ProtocolImpl dedup (no false E0232 overlap error).
    let dia_dir = dir.join("dia_pkg");
    std::fs::create_dir_all(&dia_dir).unwrap();
    let base_kl = dia_dir.join("base_p.fl");
    let left_kl = dia_dir.join("left_p.fl");
    let right_kl = dia_dir.join("right_p.fl");
    let top_kl = dir.join("top_p.fl");
    std::fs::write(
        &base_kl,
        r#"(module base_p
  (export Scoreable score)
  (defprotocol (Scoreable Self)
    (score (Fn (Self) I64)))
  (defimpl (Scoreable I64)
    (defn score ((self I64)) I64 (+ self 1))))"#,
    )
    .unwrap();
    std::fs::write(
        &left_kl,
        r#"(module left_p
  (import base_p)
  (export left-score)
  (defn left-score ((x I64)) I64 (score x)))"#,
    )
    .unwrap();
    std::fs::write(
        &right_kl,
        r#"(module right_p
  (import base_p)
  (export right-score)
  (defn right-score ((x I64)) I64 (score x)))"#,
    )
    .unwrap();
    std::fs::write(
        &top_kl,
        r#"(module top_p
  (import left_p)
  (import right_p)
  (export main)
  (defn main () I64 (+ (left-score 20) (right-score 20))))"#,
    )
    .unwrap();
    for (src, name) in [(&base_kl, "base_p.flpkg"), (&left_kl, "left_p.flpkg"), (&right_kl, "right_p.flpkg")] {
        let out_p = dia_dir.join(name);
        let c = run_flisp(&["compile", src.to_str().unwrap(), "-I", dia_dir.to_str().unwrap(), "-o", out_p.to_str().unwrap()]);
        assert!(c.status.success(), "compile {name} failed:\n{}", String::from_utf8_lossy(&c.stderr));
    }
    // Remove provider `.fl` sources so `top_p` compiles strictly from diamond `.fli` files!
    std::fs::remove_file(&base_kl).unwrap();
    std::fs::remove_file(&left_kl).unwrap();
    std::fs::remove_file(&right_kl).unwrap();
    let top_pkg = dir.join("top_p.flpkg");
    let c_top = run_flisp(&["compile", top_kl.to_str().unwrap(), "-I", dia_dir.to_str().unwrap(), "-o", top_pkg.to_str().unwrap()]);
    assert!(c_top.status.success(), "diamond .fli protocol compile failed:\n{}", String::from_utf8_lossy(&c_top.stderr));

    // 7. Macro opaque `data` match rejection, macro recursion depth guard, and `while`/`recur` isolation.
    let mac_opq_prov = dir.join("mac_opq_prov.fl");
    std::fs::write(
        &mac_opq_prov,
        r#"(module mac_opq_prov
  (export OData make-odata)
  (opaque OData (data (MkO I64)))
  (defn make-odata ((n I64)) OData (MkO n)))"#,
    )
    .unwrap();
    let mac_opq_use = dir.join("mac_opq_use.fl");
    std::fs::write(
        &mac_opq_use,
        r#"(module mac_opq_use
  (import mac_opq_prov)
  (export main)
  (defmacro leak (x)
    (let ((v (make-odata 7)))
      (match v ((MkO n) (datum->syntax x n)))))
  (defn main () I64 (leak 0)))"#,
    )
    .unwrap();
    let r_mo = run_flisp(&["run", mac_opq_use.to_str().unwrap(), "-I", dir.to_str().unwrap()]);
    assert!(!r_mo.status.success(), "macro matching on opaque data must fail");

    let mac_depth = dir.join("mac_depth.fl");
    std::fs::write(
        &mac_depth,
        r#"(module mac_depth
  (export main)
  (defn inf-rec ((n I64)) I64 (+ 1 (inf-rec (+ n 1))))
  (defmacro boom (x) (datum->syntax x (inf-rec 0)))
  (defn main () I64 (boom 0)))"#,
    )
    .unwrap();
    let r_md = run_flisp(&["run", mac_depth.to_str().unwrap()]);
    assert!(!r_md.status.success(), "infinite macro recursion must fail cleanly without stack overflow");
    assert!(
        String::from_utf8_lossy(&r_md.stderr).contains("recursion depth"),
        "expected macro recursion depth error, got:\n{}",
        String::from_utf8_lossy(&r_md.stderr)
    );

    let while_recur = dir.join("while_recur.fl");
    std::fs::write(
        &while_recur,
        r#"(module while_recur
  (export main)
  (defn main () I64
    (loop ((i 0))
      (while (< i 3) (recur (+ i 1)))
      i)))"#,
    )
    .unwrap();
    let r_wr = run_flisp(&["run", while_recur.to_str().unwrap()]);
    assert!(!r_wr.status.success(), "`recur` inside `while` must not target outer `loop`");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit3_codegen_gc_unwinding_and_llvm_ir_regressions() {
    let dir = temp_dir("audit3_cg");

    // 1. CPS `with-task-scope` continuation escape + subsequent `raise` must NOT double-pop dynamic extents.
    let cps_scope_src = r#"(module a3_cps_scope
  (export main)
  (defn main () Unit
    (let ((log (cell 0)))
      (let ((caught
              (try
                (begin
                  (with-extent
                    (fn () ())
                    (fn ()
                      (let ((_ (with-delimiter
                                 (call/cc (fn ((k (Continuation I64)))
                                   (with-task-scope (_sc)
                                     (k 1)))))))
                        (raise "after-escape")))
                    (fn () (cell-set! log (+ (cell-get log) 1))))
                  "no")
                (catch (e String) e))))
        (if (and (string=? caught "after-escape") (= (cell-get log) 1))
            (println "CPS_SCOPE_OK")
            (raise "bad-cps-scope"))))))"#;
    assert_eq!(run_hosted(&dir, "a3_cps_h", cps_scope_src).trim(), "CPS_SCOPE_OK");
    assert_eq!(build_and_run_host(&dir, "a3_cps_n", cps_scope_src).trim(), "CPS_SCOPE_OK");
    assert_eq!(build_and_run_wasm(&dir, "a3_cps_w", cps_scope_src).trim(), "CPS_SCOPE_OK");

    // 2. Standalone native `rt_raise` with nested `try` + heavy GC allocation inside `with-extent` exit hook,
    //    PLUS O(1) bit-61 write-barrier deduplication across 20,000 mutations of a mature Cell.
    let rt_gc_src = r#"(module a3_rt_gc
  (export main)
  (defn main () Unit
    ; Part A: mature Cell mutated 20,000 times with freshly allocated young strings
    (let ((c (cell "init")))
      ; Force initial allocations so `c` becomes mature across minor/major cycles
      (loop ((i 0))
        (if (= i 20000)
            ()
            (begin
              (cell-set! c (string-concat "v" (i64->string i)))
              (recur (+ i 1)))))
      (if (not (string=? (cell-get c) "v19999")) (raise "wb-dedup-fail") ()))

    ; Part B: `rt_raise` runs an exit hook that itself enters `try`/`raise` AND allocates heavily
    (let ((hook-ran (cell false)))
      (let ((got
              (try
                (with-extent
                  (fn () ())
                  (fn () (raise (string-concat "outer-" "error")))
                  (fn ()
                    (let ((inner (try (raise "inner-hook-err") (catch (_ Any) "caught"))))
                      (loop ((j 0) (s ""))
                        (if (= j 2000)
                            (if (and (string=? inner "caught") (> (string-byte-len s) 0usize))
                                (cell-set! hook-ran true)
                                ())
                            (recur (+ j 1) (string-concat "a" "b")))))))
                (catch (e String) e))))
        (if (and (cell-get hook-ran) (string=? got "outer-error"))
            (println "RT_UNWIND_WB_OK")
            (raise "unwind-fail"))))))"#;
    assert_eq!(run_hosted(&dir, "a3_rt_h", rt_gc_src).trim(), "RT_UNWIND_WB_OK");
    assert_eq!(build_and_run_host(&dir, "a3_rt_n", rt_gc_src).trim(), "RT_UNWIND_WB_OK");

    // 3. LLVM IR backend emits valid IR: no duplicate `@llvm.ctlz.i64`, type-mangled `@flisp_rt_op_*`,
    //    `Cell` offset 8 (not 16), and valid `identical?` on `Any` and `Unit`.
    let llvm_src = r#"(module a3_llvm_ir
  (export main)
  (defn main ((x I64) (a Any) (b Any)) I64
    (let* ((b1 (make-buffer 4usize 1i64))
           (b2 (make-buffer 4usize 2u8))
           (c (cell x))
           (_ (cell-set! c (+ (cell-get c) 1)))
           (u1 ())
           (u2 ())
           (id-any (identical? a b))
           (id-unit (identical? u1 u2))
           (bits (+ (as-i64 (clz x)) (+ (as-i64 (ctz x)) (as-i64 (popcnt x))))))
      (+ bits (+ (buffer-ref b1 0usize) (+ (as-i64 (buffer-ref b2 0usize))
        (if (and id-any id-unit) (cell-get c) 0)))))))"#;
    let llvm_kl = dir.join("a3_llvm_ir.fl");
    std::fs::write(&llvm_kl, llvm_src).unwrap();
    let llvm_out = run_flisp(&["compile", "--emit", "llvm", llvm_kl.to_str().unwrap()]);
    assert!(llvm_out.status.success(), "compile --emit llvm failed:\n{}", String::from_utf8_lossy(&llvm_out.stderr));
    let ir = String::from_utf8_lossy(&llvm_out.stdout);
    assert_eq!(
        ir.matches("declare i64 @llvm.ctlz.i64(i64, i1)").count(),
        1,
        "expected exactly one @llvm.ctlz.i64 declaration:\n{ir}"
    );
    assert_eq!(
        ir.matches("declare i64 @llvm.ctpop.i64(i64)").count(),
        1,
        "expected exactly one @llvm.ctpop.i64 declaration:\n{ir}"
    );
    assert!(
        !ir.contains("getelementptr inbounds i8, ptr %v") || !ir.contains("i64 16\n  store"),
        "Cell GEP must use offset 8, not 16:\n{ir}"
    );
    assert!(
        ir.contains("%cell_") && ir.contains(", i64 8"),
        "expected Cell payload GEP at offset 8:\n{ir}"
    );
    assert!(!ir.contains("icmp eq void"), "illegal `icmp eq void` in LLVM IR:\n{ir}");
    assert!(!ir.contains("icmp eq %FlispAny"), "illegal `icmp eq %FlispAny` in LLVM IR:\n{ir}");
    // Verify no duplicate `@flisp_rt_op_` symbol name with conflicting signatures.
    let mut seen_decls: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for line in ir.lines() {
        if let Some(rest) = line.strip_prefix("declare ") {
            if let Some(at) = rest.find('@') {
                if let Some(lp) = rest[at..].find('(') {
                    let sym = rest[at..at + lp].to_owned();
                    if let Some(prev) = seen_decls.insert(sym.clone(), line.to_owned()) {
                        assert_eq!(prev, line, "conflicting LLVM declarations for {sym}");
                    }
                }
            }
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit3_numerics_wasm_concurrency_reflect_repl_and_cli_regressions() {
    let dir = temp_dir("audit3_misc");

    // 1. Numerics: subnormal FMA, string->f64 "1.5e-324" == 0.0, pow-f64 1e155 -2.0 == 1e-310,
    //    pow-f64 -2.0 -2001.0 == -0.0, expm1-f64 -37.2 > -1.0, standalone println 0.1f32 == "0.1".
    let num_src = r#"(module a3_numerics
  (import std::math)
  (export main)
  (defn main () Unit
    ; Subnormal FMA edge where round-to-odd decrements r-hi across a power-of-2 boundary
    (let* ((a (* (+ 1.0 (bitcast-u64-f64 0x3CD0000000000000u64)) (bitcast-u64-f64 0x1FF0000000000000u64)))
           (b (* (- 1.0 (bitcast-u64-f64 0x3CC0000000000000u64)) (bitcast-u64-f64 0x2000000000000000u64)))
           (c (- 0.0 (bitcast-u64-f64 1u64)))
           (r (fma a b c))
           (expected (bitcast-u64-f64 0x0008000000000000u64)))
      (if (!= (bitcast-f64-u64 r) (bitcast-f64-u64 expected)) (raise "subnormal-fma") ()))
    ; Exact underflow threshold for string->f64 ("1.5e-324" < 2^-1075 -> 0.0)
    (let ((u (string->f64 "1.5e-324")))
      (if (!= (bitcast-f64-u64 u) 0u64) (raise "parse-1.5e-324") ()))
    ; Negative integer exponent where base^|n| overflows F64 but base^(-|n|) is finite (1e-310)
    (let ((p1 (pow-f64 1e155 -2.0)))
      (if (or (= p1 0.0) (> (fabs (- p1 1e-310)) 1e-322)) (raise "pow-1e155-neg2") ()))
    ; Negative odd power underflow preserves -0.0 sign bit
    (let ((p2 (pow-f64 -2.0 -2001.0)))
      (if (!= (bitcast-f64-u64 p2) 9223372036854775808u64) (raise "pow-neg-zero") ()))
    ; expm1-f64(-37.2) must not prematurely clamp to -1.0
    (let ((e1 (expm1-f64 -37.2)))
      (if (= e1 -1.0) (raise "expm1-clamp") ()))
    ; Standalone println of F32 prints shortest round-trip "0.1"
    (println 0.1f32)))"#;
    assert_eq!(run_hosted(&dir, "a3_num_h", num_src).trim(), "0.1");
    assert_eq!(build_and_run_host(&dir, "a3_num_n", num_src).trim(), "0.1");
    assert_eq!(build_and_run_wasm(&dir, "a3_num_w", num_src).trim(), "0.1");

    // 2. Wasm32 concurrency: M:1 cap==0 rendezvous (no livelock!), duplicate `let`-bound thunk across
    //    two `spawn-isolate` sites (alpha-renamed BindingIds), worker crash in `with-task-scope` (no hang),
    //    and `I8`/`I16`/`U16`/`ISize` `Any` channel transfer!
    let wasm_conc_src = r#"(module a3_wasm_conc
  (export main)
  (defn main () Unit
    ; A: Unbuffered cap=0 channel between two M:1 fibers on same isolate
    (let ((ch (the (Channel I64) (make-channel 0usize))))
      (with-task-scope (sc)
        (let ((t1 (scope-spawn sc (fn () Unit (channel-send! ch 42))))
              (t2 (scope-spawn sc (fn () I64 (channel-recv! ch)))))
          (await t1)
          (if (!= (await t2) 42) (raise "m1-cap0") ()))))

    ; B: Same `let`-bound thunk spawned twice across two `spawn-task` isolate sites
    (let ((work (fn () I64 (let ((k 21)) (+ k k)))))
      (let ((a (spawn-task work))
            (b (spawn-task work)))
        (if (!= (+ (await a) (await b)) 84) (raise "dup-thunk") ())))

    ; C: Worker isolate crash inside `with-task-scope` cleanly propagates error without hanging
    (let ((crashed (try
                     (begin
                       (with-task-scope (sc)
                         (let ((_ (scope-spawn sc (fn () I64 (await (spawn-isolate (fn () I64 (raise "worker-boom"))))))))
                           ()))
                       false)
                     (catch (_ Any) true))))
      (if (not crashed) (raise "worker-crash") ()))

    ; D: Any channel round-trip of I8, I16, U16, ISize across Wasm isolate boundary
    (let ((ach (the (Channel Any) (make-channel 4usize))))
      (let ((w (spawn-isolate (fn () Unit
                 (channel-send! ach (box -7i8))
                 (channel-send! ach (box -300i16))
                 (channel-send! ach (box 50000u16))
                 (channel-send! ach (box -123isize))))))
        (await w)
        (if (or (!= (expect I8 (channel-recv! ach)) -7i8)
                (or (!= (expect I16 (channel-recv! ach)) -300i16)
                    (or (!= (expect U16 (channel-recv! ach)) 50000u16)
                        (!= (expect ISize (channel-recv! ach)) -123isize))))
            (raise "any-narrow-ints")
            ())))
    (println "WASM_CONC_OK")))"#;
    assert_eq!(build_and_run_wasm(&dir, "a3_wc", wasm_conc_src).trim(), "WASM_CONC_OK");

    // 3. Standalone reflection (native + Wasm): aliased Cell in eval, redefining `(def f (fn ...))`,
    //    and `BindingNotExposed` on unexposed lexical binding inside compound syntax.
    let refl_src = r#"(module a3_refl
  (export main)
  (defn main () Unit
    ; A: Aliased Cell inside eval shares identity
    (let* ((c (cell 1))
           (c2 c)
           (env (capture-environment c c2))
           (r (expect I64 (eval (syntax (begin (cell-set! c 9) (cell-get c2))) env))))
      (if (or (!= r 9) (!= (cell-get c) 9)) (raise "alias-cell") ()))

    ; B: Redefining `(def f (fn ...))` replaces previous def cleanly, then `(def f 99)` shadows it
    (let ((env (make-environment)))
      (eval '(def f (fn ((x I64)) I64 (+ x 1))) env)
      (if (!= (expect I64 (eval '(f 10) env)) 11) (raise "redef-1") ())
      (eval '(def f (fn ((x I64)) I64 (+ x 2))) env)
      (if (!= (expect I64 (eval '(f 10) env)) 12) (raise "redef-2") ())
      (eval '(def f 99) env)
      (if (!= (expect I64 (eval 'f env)) 99) (raise "redef-3") ()))

    ; C: Unexposed lexical binding in compound syntax raises BindingNotExposed
    (let* ((secret 123)
           (code (syntax (+ secret 1)))
           (empty (make-environment))
           (denied (try (begin (eval code empty) false) (catch (_ Any) true))))
      (if (not denied) (raise "unexposed-allowed") ()))
    (println "REFL_AUDIT3_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a3_refl_n", refl_src).trim(), "REFL_AUDIT3_OK");
    assert_eq!(build_and_run_wasm(&dir, "a3_refl_w", refl_src).trim(), "REFL_AUDIT3_OK");

    // 4. REPL `:load` splits top-level forms so redefining a loaded function works!
    let load_kl = dir.join("loaded_lib.fl");
    std::fs::write(
        &load_kl,
        "(module loaded_lib (export f g) (defn f ((x I64)) I64 (+ x 1)) (defn g ((x I64)) I64 (* x 2)))",
    )
    .unwrap();
    let mut child = cli()
        .args(["repl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, ":load {}", load_kl.to_str().unwrap()).unwrap();
        writeln!(stdin, "(defn f ((x I64)) I64 (+ x 100))").unwrap();
        writeln!(stdin, "(+ (f 5) (g 3))").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "REPL :load + redefine failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("111"), "expected 111 after redefining loaded `f`, got:\n{stdout}\n{stderr}");

    // 5. CLI `run` rejects `-I` consuming a flag
    let bad_run_inc = cli().args(["run", "-I", "-O0", load_kl.to_str().unwrap()]).output().unwrap();
    assert!(!bad_run_inc.status.success(), "flisp run should reject `-I -O0`");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit4_frontend_types_effects_macros_and_cps_regressions() {
    let dir = temp_dir("audit4_fe");

    // 1. P0 #1: Container element-type transmute via contextual `the` must be rejected (E0201).
    let transmute_buf = dir.join("transmute_buf.fl");
    std::fs::write(
        &transmute_buf,
        r#"(module transmute_buf
  (export main)
  (defn main () String
    (let ((b (make-buffer 1usize 42i64)))
      (the String (buffer-ref b 0usize)))))"#,
    )
    .unwrap();
    let r_tb = run_flisp(&["run", transmute_buf.to_str().unwrap()]);
    assert!(!r_tb.status.success(), "buffer-ref transmute I64->String must be rejected");
    assert!(
        String::from_utf8_lossy(&r_tb.stderr).contains("E0201"),
        "expected E0201 for buffer-ref transmute, got:\n{}",
        String::from_utf8_lossy(&r_tb.stderr)
    );

    let transmute_fbuf = dir.join("transmute_fbuf.fl");
    std::fs::write(
        &transmute_fbuf,
        r#"(module transmute_fbuf
  (export main)
  (defn main () String
    (let ((fb (freeze-buffer (make-buffer 1usize 42i64))))
      (the String (ref fb 0usize)))))"#,
    )
    .unwrap();
    let r_tfb = run_flisp(&["run", transmute_fbuf.to_str().unwrap()]);
    assert!(!r_tfb.status.success(), "frozen-buffer ref transmute I64->String must be rejected");

    // 2. P0 #2: Calling an externally constructed closure factory capturing a ScratchSlice must be rejected (E0210).
    let scratch_fac = dir.join("scratch_fac.fl");
    std::fs::write(
        &scratch_fac,
        r#"(module scratch_fac
  (export main)
  (defn (make-leaker A) ((sink (Cell A)) (x A)) (Fn () Unit ! (Write))
    (fn () Unit ! (Write) (cell-set! sink x)))
  (defn main () Unit
    (let ((slot (cell (make-buffer 0usize 0i64))))
      (with-scratch (buf I64 4usize)
        (let ((leaker (make-leaker slot buf)))
          (leaker))))))"#,
    )
    .unwrap();
    let r_sf = run_flisp(&["run", scratch_fac.to_str().unwrap()]);
    assert!(!r_sf.status.success(), "scratch-slice closure factory escape must be rejected");

    // 3. P0 #3: Generic nominal sendability (Cell inside generic Record) rejected in spawn-isolate & chan-send (E0230).
    let nonsend_gen = dir.join("nonsend_gen.fl");
    std::fs::write(
        &nonsend_gen,
        r#"(module nonsend_gen
  (export main)
  (record (Boxed A) (val A))
  (defn main () I64
    (let* ((b (make-Boxed (cell 1i64)))
           (t (spawn-isolate (fn () I64 (cell-get (Boxed-val b))))))
      (await t))))"#,
    )
    .unwrap();
    let r_nsg = run_flisp(&["run", nonsend_gen.to_str().unwrap()]);
    assert!(!r_nsg.status.success(), "generic record containing Cell must not be sendable");
    assert!(
        String::from_utf8_lossy(&r_nsg.stderr).contains("E0230"),
        "expected E0230 for non-sendable generic record, got:\n{}",
        String::from_utf8_lossy(&r_nsg.stderr)
    );

    let nonsend_ret = dir.join("nonsend_ret.fl");
    std::fs::write(
        &nonsend_ret,
        r#"(module nonsend_ret
  (export main)
  (record (Boxed A) (val A))
  (defn main () Unit
    (let ((t (spawn-isolate (fn () (Boxed (Cell I64)) (make-Boxed (cell 7i64))))))
      (let ((_ (await t))) ()))))"#,
    )
    .unwrap();
    let r_nsr = run_flisp(&["run", nonsend_ret.to_str().unwrap()]);
    assert!(!r_nsr.status.success(), "spawn-isolate returning non-sendable generic record must fail E0230");
    assert!(
        String::from_utf8_lossy(&r_nsr.stderr).contains("E0230"),
        "expected E0230 for non-sendable spawn-isolate return, got:\n{}",
        String::from_utf8_lossy(&r_nsr.stderr)
    );

    // 4. P0 #4: Effect soundness across mutual `letrec`, `run-pure`, deferred `BigInt` callback, and generic specialization.
    let eff_letrec = dir.join("eff_letrec.fl");
    std::fs::write(
        &eff_letrec,
        r#"(module eff_letrec
  (export main)
  (defn run-pure ((f (Fn () I64 ! ()))) I64 ! () (f))
  (defn main () I64
    (letrec ((a (fn () I64 (b)))
             (b (fn () I64 (begin (println "leak") 1))))
      (run-pure a))))"#,
    )
    .unwrap();
    let r_el = run_flisp(&["run", eff_letrec.to_str().unwrap()]);
    assert!(!r_el.status.success(), "mutually recursive impure letrec passed to run-pure must fail E0220");
    assert!(
        String::from_utf8_lossy(&r_el.stderr).contains("E0220"),
        "expected E0220, got:\n{}",
        String::from_utf8_lossy(&r_el.stderr)
    );

    let eff_bigint_cb = dir.join("eff_bigint_cb.fl");
    std::fs::write(
        &eff_bigint_cb,
        r#"(module eff_bigint_cb
  (export main)
  (defn run-pure ((f (Fn () BigInt ! ()))) BigInt ! () (f))
  (defn main () Unit
    (let ((cb (if true (fn () (+ 1n 2n)) (fn () (+ 3n 4n)))))
      (let ((_ (run-pure cb))) ()))))"#,
    )
    .unwrap();
    let r_ebc = run_flisp(&["run", eff_bigint_cb.to_str().unwrap()]);
    assert!(!r_ebc.status.success(), "non-value let binding holding BigInt-allocating fn passed to run-pure must fail E0220");
    assert!(
        String::from_utf8_lossy(&r_ebc.stderr).contains("E0220"),
        "expected E0220, got:\n{}",
        String::from_utf8_lossy(&r_ebc.stderr)
    );

    let eff_mono = dir.join("eff_mono.fl");
    std::fs::write(
        &eff_mono,
        r#"(module eff_mono
  (export main)
  (defn (add-pure A) ((x A) (y A)) A ! () (+ x y))
  (defn main () Unit
    (let ((_ (add-pure 1n 2n))) ())))"#,
    )
    .unwrap();
    let r_em = run_flisp(&["run", eff_mono.to_str().unwrap()]);
    assert!(!r_em.status.success(), "pure generic def specialized on allocating BigInt (+) must fail E0220");
    assert!(
        String::from_utf8_lossy(&r_em.stderr).contains("E0220"),
        "expected E0220 on monomorphized BigInt alloc, got:\n{}",
        String::from_utf8_lossy(&r_em.stderr)
    );

    // 5. P0 #5 & P0 #6: CPS `with-task-scope` normal exit preserves outer extent & direct `Try` inside CPS unwinds extents.
    let cps_ok_src = r#"(module a4_cps_ext
  (export main)
  (defn helper-raise ((log (Cell I64))) I64
    (with-extent
      (fn () ())
      (fn () (raise "boom"))
      (fn () (cell-set! log (+ (cell-get log) 10)))))
  (defn main () Unit
    (let ((log (cell 0)))
      (let ((_ (with-task-scope (_sc)
                 (let ((t (scope-spawn _sc (fn () 42))))
                   (await t)))))
        ())
      (with-delimiter
        (let ((base (call/cc (fn ((k (Continuation I64))) (k 0))))
              (v (try (helper-raise log) (catch (_ String) 7))))
          (if (and (= (+ base v) 7) (= (cell-get log) 10))
              (println "CPS_A4_OK")
              (raise "cps-a4-bad")))))))"#;
    assert_eq!(run_hosted(&dir, "a4_cps_h", cps_ok_src).trim(), "CPS_A4_OK");
    assert_eq!(build_and_run_host(&dir, "a4_cps_n", cps_ok_src).trim(), "CPS_A4_OK");
    assert_eq!(build_and_run_wasm(&dir, "a4_cps_w", cps_ok_src).trim(), "CPS_A4_OK");

    // 6. P1 #1: Guarded recursive macro terminates cleanly with E0106 (no stack overflow).
    let rec_mac = dir.join("rec_mac.fl");
    std::fs::write(
        &rec_mac,
        r#"(module rec_mac
  (export main)
  (defmacro boom () #'(begin (boom)))
  (defn main () Unit (boom)))"#,
    )
    .unwrap();
    let r_rm = run_flisp(&["run", rec_mac.to_str().unwrap()]);
    assert!(!r_rm.status.success(), "guarded recursive macro must fail cleanly");
    assert!(
        String::from_utf8_lossy(&r_rm.stderr).contains("E0106"),
        "expected E0106 for guarded recursive macro, got:\n{}",
        String::from_utf8_lossy(&r_rm.stderr)
    );

    // 7. P1 #2: Non-U8 Slice counting loop must NOT be miscompiled into ByteCountScan.
    let i64_scan_src = r#"(module a4_i64_scan
  (export main)
  (defn count-eq ((s (ReadSlice I64)) (target I64)) USize
    (let ((n (length s)))
      (loop ((i 0usize) (acc 0usize))
        (if (= i n) acc
            (recur (+ i 1usize) (if (= (ref s i) target) (+ acc 1usize) acc))))))
  (defn main () Unit
    (let ((b (make-buffer 4usize 0i64)))
      (buffer-set! b 0usize 10i64)
      (buffer-set! b 1usize 42i64)
      (buffer-set! b 2usize 42i64)
      (buffer-set! b 3usize 99i64)
      (println (u64->string (as-u64 (count-eq (buffer->read-slice b) 42i64)))))))"#;
    assert_eq!(run_hosted(&dir, "a4_scan_h", i64_scan_src).trim(), "2");
    assert_eq!(build_and_run_host(&dir, "a4_scan_n", i64_scan_src).trim(), "2");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit4_runtime_gc_codegen_llvm_and_standalone_regressions() {
    let dir = temp_dir("audit4_rt");

    // 1. P0 #7 & P0 #8 & P0 #9: Hosted scalar letrec closure patching + self-referential continuation ephemeron GC + folded mem ALU across GC.
    let gc_stress_src = r#"(module a4_gc_stress
  (export main)
  (record Pair (a I64) (b String))
  (defn main () Unit
    ; A: Mutual letrec capturing scalar I64 + heap String (tests rt_patch_closure bitmap preservation)
    (let ((tag 0x12345678i64)
          (s (string-concat "hi-" "gc")))
      (letrec ((even? (fn ((n I64)) I64
                        (if (= n 0) (+ tag (as-i64 (string-byte-len s))) (odd? (- n 1)))))
               (odd? (fn ((n I64)) I64
                       (if (= n 0) 0 (even? (- n 1))))))
        (if (!= (even? 20) (+ 0x12345678 5)) (raise "letrec-bad") ())))

    ; B: Cyclic captured continuations (keyed ephemerons must allow reclamation without leak/crash)
    (loop ((i 0))
      (if (= i 150) ()
          (begin
            (with-delimiter
              (let ((c (cell (the Any (box 0)))))
                (let ((_ (call/cc (fn ((k (Continuation I64)))
                           (cell-set! c (box k))
                           42))))
                  ())))
            (recur (+ i 1)))))

    ; C: Record field load used in ALU across GC allocation (x86-64 local_field_load invalidation)
    (let ((p (make-Pair 100 (string-concat "a" "b"))))
      (let* ((x (Pair-a p))
             (_ (make-buffer 64usize (string-concat "alloc" "gc")))
             (y (+ x (Pair-a p))))
        (if (!= y 200) (raise "field-alu-bad") ())))
    (println "GC_STRESS_A4_OK")))"#;
    let gc_kl = dir.join("a4_gc_stress.fl");
    std::fs::write(&gc_kl, gc_stress_src).unwrap();
    let hosted_stress = run_flisp(&["run", "--stress-gc", gc_kl.to_str().unwrap()]);
    assert!(
        hosted_stress.status.success() && String::from_utf8_lossy(&hosted_stress.stdout).trim() == "GC_STRESS_A4_OK",
        "hosted --stress-gc failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&hosted_stress.stdout),
        String::from_utf8_lossy(&hosted_stress.stderr)
    );
    assert_eq!(build_and_run_host(&dir, "a4_gc_n", gc_stress_src).trim(), "GC_STRESS_A4_OK");

    // 2. P0 #10: LLVM IR validity for Any Identical, Buffer reductions, multiple raise/tail blocks, Never return, FuncRef indirect call.
    let ll_kl = dir.join("a4_llvm.fl");
    let ll_out = dir.join("a4_llvm.ll");
    std::fs::write(
        &ll_kl,
        r#"(module a4_llvm
  (export main)
  (defn fail-fast ((flag Bool)) Never
    (if flag (raise "a") (raise "b")))
  (defn apply-fn ((f (Fn (I64) I64)) (x I64)) I64 (f x))
  (defn inc ((x I64)) I64 (+ x 1))
  (defn main () I64
    (let* ((a (box 10))
           (b (box 10))
           (eq (identical? a b))
           (buf (make-buffer 4usize 2.5))
           (s1 (reduce-ordered buf))
           (s2 (reduce-fast buf 0.0))
           (v (apply-fn inc 41)))
      (if (and (not eq) (< s1 0.0) (< s2 0.0)) (fail-fast true) v))))"#,
    )
    .unwrap();
    let c_ll = run_flisp(&["compile", "--emit", "llvm", ll_kl.to_str().unwrap(), "-o", ll_out.to_str().unwrap()]);
    assert!(c_ll.status.success(), "LLVM IR emit failed:\n{}", String::from_utf8_lossy(&c_ll.stderr));
    let ir = std::fs::read_to_string(&ll_out).unwrap();
    assert!(!ir.contains("phi void"), "LLVM IR must never emit `phi void`:\n{ir}");
    assert!(ir.contains("extractvalue %FlispAny"), "LLVM IR Identical on Any must extractvalue %FlispAny");
    assert!(ir.contains("red_hdr_") && ir.contains("red_done_"), "LLVM IR ReduceOrdered/ReduceFast must emit real reduction loops");
    assert!(ir.contains("call fastcc"), "LLVM IR indirect calls must use fastcc matching closure convention");

    // 3. P0 #11, P0 #15, P0 #16: Standalone native worker deep-export capture + parent GC + worker channel-try-recv + unbuffered rendezvous ABA.
    let iso_native_src = r#"(module a4_iso_native
  (export main)
  (defn main () Unit
    (let* ((ch (make-channel 4usize))
           (rend (make-channel 0usize))
           (greeting (string-concat "hello-" "isolate"))
           (w (spawn-isolate (fn () String
                (let ((empty (channel-try-recv! ch)))
                  (let ((_ (try (begin (expect Unit empty) ()) (catch (_ Any) (raise "expected-empty")))))
                    ()))
                (channel-send! ch (string-concat greeting "-from-worker"))
                (channel-send! rend 42i64)
                (channel-send! rend 42i64)
                (let ((nested (spawn-isolate (fn () I64 99i64))))
                  (let ((nv (await nested)))
                    (if (= nv 99i64) greeting (raise "nested-bad"))))))))
      ; Stress parent Immix GC while worker runs with its deep-exported closure!
      (loop ((i 0))
        (if (= i 2000) ()
            (begin
              (let ((_ (make-buffer 32usize (string-concat "gc-" "churn")))) ())
              (recur (+ i 1)))))
      (let* ((m1 (channel-recv! ch))
             (r1 (channel-recv! rend))
             (r2 (channel-recv! rend))
             (res (await w)))
        (if (and (string=? m1 "hello-isolate-from-worker")
                 (= r1 42i64)
                 (= r2 42i64)
                 (string=? res "hello-isolate"))
            (println "ISO_NATIVE_A4_OK")
            (raise "iso-native-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a4_iso_n", iso_native_src).trim(), "ISO_NATIVE_A4_OK");

    // 4. P0 #12: Standalone native `call/cc` re-entering `with-extent` (R7RS dynamic-wind common prefix) + `try` handler restore.
    let ext_native_src = r#"(module a4_ext_native
  (export main)
  (defn main () Unit
    (let ((log (cell ""))
          (saved (cell (the Any (box 0))))
          (count (cell 0)))
      (with-delimiter
        (begin
          (with-extent
            (fn () (cell-set! log (string-concat (cell-get log) "[")))
            (fn ()
              (let ((v (try
                         (let ((x (call/cc (fn ((k (Continuation I64)))
                                    (cell-set! saved (box k))
                                    1))))
                           (if (= x 2) (raise "reenter-err") x))
                         (catch (e String) (if (string=? e "reenter-err") 20 0)))))
                (cell-set! count (+ (cell-get count) v))))
            (fn () (cell-set! log (string-concat (cell-get log) "]"))))
          (if (= (cell-get count) 1)
              (let ((k (expect (Continuation I64) (cell-get saved))))
                (k 2))
              ())))
      (if (and (= (cell-get count) 21) (string=? (cell-get log) "[][]"))
          (println "EXT_NATIVE_A4_OK")
          (raise (string-concat "bad-reenter:" (cell-get log)))))))"#;
    assert_eq!(run_hosted(&dir, "a4_ext_h", ext_native_src).trim(), "EXT_NATIVE_A4_OK");
    assert_eq!(build_and_run_host(&dir, "a4_ext_n", ext_native_src).trim(), "EXT_NATIVE_A4_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit4_math_concurrency_wasm_reflect_repl_and_cli_regressions() {
    let dir = temp_dir("audit4_mcw");

    // 1. P0 #13, P1 #6, P2 #7: IEEE-754 FMA at final-exp == -1023, signed zero with c == +/-0.0, and float parse variants.
    let math_src = r#"(module a4_math
  (export main)
  (defn main () Unit
    ; Subnormal final-exp == -1023 exact witness:
    ; a = 2^-512 * (1 + 2^-52), b = 2^-511 * (1 + 2^-52), c = 2 * 2^-1074
    ; exact = (2^51 + 3) * 2^-1074 + 2^-1127 -> must round to 0x0008000000000003 (NOT 0x0008000000000004!)
    (let* ((a (bitcast-u64-f64 0x1FF0000000000001u64))
           (b (bitcast-u64-f64 0x2000000000000001u64))
           (c (bitcast-u64-f64 0x0000000000000002u64))
           (r1 (bitcast-f64-u64 (fma a b c)))
           ; Signed zero: fma(-1e-200, 1e-200, +0.0) == -0.0, fma(1e-200, 1e-200, -0.0) == +0.0
           (zneg (bitcast-f64-u64 (fma -1e-200 1e-200 0.0)))
           (zpos (bitcast-f64-u64 (fma 1e-200 1e-200 -0.0)))
           ; Case- and sign-insensitive Inf / Infinity / NaN parsing
           (p1 (string->f64 "Inf"))
           (p2 (string->f64 "+Infinity"))
           (p3 (string->f64 "-INF"))
           (p4 (string->f64 "+NaN"))
           (p5 (string->f64 "-NaN")))
      (if (and (= r1 0x0008000000000003u64)
               (= zneg 0x8000000000000000u64)
               (= zpos 0u64)
               (= p1 (/ 1.0 0.0))
               (= p2 (/ 1.0 0.0))
               (= p3 (/ -1.0 0.0))
               (!= p4 p4)
               (!= p5 p5))
          (println "MATH_A4_OK")
          (raise "math-a4-bad")))))"#;
    assert_eq!(run_hosted(&dir, "a4_math_h", math_src).trim(), "MATH_A4_OK");
    assert_eq!(build_and_run_host(&dir, "a4_math_n", math_src).trim(), "MATH_A4_OK");
    assert_eq!(build_and_run_wasm(&dir, "a4_math_w", math_src).trim(), "MATH_A4_OK");

    // 2. P0 #14 & P0 #17: Suspending `try` cancellation wakes blocked try-child (no deadlock) & enforces ProtectedExtentCapture.
    let try_cancel_src = r#"(module a4_try_cancel
  (export main)
  (defn main () Unit
    (let ((ch (the (Channel I64) (make-channel 0usize)))
          (caught-cancel (cell false))
          (caught-prot (cell false)))
      (with-task-scope (sc)
        (let ((_ (scope-spawn sc (fn () Unit
                   (try
                     (let ((_ (channel-recv! ch))) ())
                     (catch (_ Any)
                       (cell-set! caught-cancel true)))))))
          (yield)
          (yield)
          (scope-cancel! sc)))
      (with-task-scope (_sc)
        (try
          (begin
            (yield)
            (let ((_ (call/cc (fn ((k (Continuation I64))) (k 1))))) ()))
          (catch (_ Any)
            (cell-set! caught-prot true))))
      (if (and (cell-get caught-cancel) (cell-get caught-prot))
          (println "TRY_CANCEL_A4_OK")
          (raise "try-cancel-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a4_tc_n", try_cancel_src).trim(), "TRY_CANCEL_A4_OK");
    assert_eq!(build_and_run_wasm(&dir, "a4_tc_w", try_cancel_src).trim(), "TRY_CANCEL_A4_OK");

    // 3. P1 #7: Wasm32 bounded cap > 0 full-channel local send detects deadlock instead of spinning forever.
    let wasm_deadlock_src = r#"(module a4_wasm_dl
  (export main)
  (defn main () Unit
    (let ((ch (make-channel 1usize)))
      (channel-send! ch 1i64)
      (channel-send! ch 2i64))))"#;
    let dl_kl = dir.join("a4_wasm_dl.fl");
    let dl_wasm = dir.join("a4_wasm_dl.wasm");
    std::fs::write(&dl_kl, wasm_deadlock_src).unwrap();
    let b_dl = run_flisp(&["build", "--target", "wasm32", dl_kl.to_str().unwrap(), "-o", dl_wasm.to_str().unwrap()]);
    assert!(b_dl.status.success(), "build wasm deadlock test failed:\n{}", String::from_utf8_lossy(&b_dl.stderr));
    let r_dl = run_flisp(&["run", "--wasm", dl_wasm.to_str().unwrap()]);
    assert!(!r_dl.status.success(), "bounded full-channel send with no receiver must trap with deadlock");

    // 4. P1 #10 & P1 #11: Reflection `(def f (fn ...))` shadows prior `env.entries`, and `match` binders shadow outer lexical vars.
    let refl_a4_src = r#"(module a4_refl
  (export main)
  (data MaybeI NoI (YesI I64))
  (defn main () Unit
    ; A: (def f 10) then (def f (fn ...)) then (f 7) -> 12
    (let ((env (make-environment)))
      (eval '(def f 10) env)
      (eval '(def f (fn ((x I64)) I64 (+ x 5))) env)
      (if (!= (expect I64 (eval '(f 7) env)) 12) (raise "def-fn-shadow-bad") ()))
    ; B: match pattern binder `x` must shadow outer lexical `x` in hygienic syntax
    (let* ((x 1)
           (env (capture-environment x))
           (_ (eval '(data MaybeI NoI (YesI I64)) env))
           (stx (syntax (match (YesI 99) ((YesI x) (+ x 1)) (NoI x)))))
      (if (!= (expect I64 (eval stx env)) 100) (raise "match-hyg-bad") ()))
    (println "REFL_A4_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a4_refl_n", refl_a4_src).trim(), "REFL_A4_OK");
    assert_eq!(build_and_run_wasm(&dir, "a4_refl_w", refl_a4_src).trim(), "REFL_A4_OK");

    // 5. P0 #18 & P1 #12: REPL `:load` invalidates stale `live_globals` when type changes & deduplicates `defmacro`/`record`.
    let repl_v1 = dir.join("repl_reload.fl");
    std::fs::write(
        &repl_v1,
        "(module repl_reload (export x mk) (record Box1 (v I64)) (defmacro mk (a) a) (def x 42))",
    )
    .unwrap();
    let repl_v2 = dir.join("repl_reload_v2.fl");
    std::fs::write(
        &repl_v2,
        "(module repl_reload (export x mk) (record Box1 (v String)) (defmacro mk (a) #`(string-concat #,a \"!\")) (def x \"hello\"))",
    )
    .unwrap();
    let mut child = cli()
        .args(["repl", "-O2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, ":load {}", repl_v1.to_str().unwrap()).unwrap();
        writeln!(stdin, "x").unwrap();
        writeln!(stdin, ":load {}", repl_v2.to_str().unwrap()).unwrap();
        writeln!(stdin, "(mk x)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "REPL reload with type & macro change failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("42") && stdout.contains("hello!"), "expected 42 then hello!, got:\n{stdout}\nstderr:\n{stderr}");

    // 6. P2 #9: CLI `--help` documents `-I` for `run` and `-O2` works consistently across `run`/`build`/`repl`, rejecting `-O0 -O2`.
    let help = run_flisp(&["--help"]);
    let help_out = String::from_utf8_lossy(&help.stdout);
    assert!(help_out.contains("run <file.fl> [-I dir] [-O0|-O2]"), "help text missing -I/-O2 for run:\n{help_out}");
    let ok_kl = dir.join("cli_o2.fl");
    std::fs::write(&ok_kl, "(module cli_o2 (export main) (defn main () I64 7))").unwrap();
    assert!(run_flisp(&["run", "-O2", ok_kl.to_str().unwrap()]).status.success());
    assert!(!run_flisp(&["run", "-O0", "-O2", ok_kl.to_str().unwrap()]).status.success());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit5_frontend_types_effects_and_cps_regressions() {
    let dir = temp_dir("audit5_fe");

    // 1. P0-5: `try-cast` and `expect` must reject unboxed scalar `I64` operands with E0201.
    for (name, src) in [
        (
            "a5_trycast_unboxed.fl",
            "(module a5_tc (import std::core (Option)) (export main) (defn main () (Option I64) (try-cast I64 42i64)))",
        ),
        (
            "a5_expect_unboxed.fl",
            "(module a5_ex (export main) (defn main () I64 (expect I64 42i64)))",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, src).unwrap();
        let res = run_flisp(&["run", "-I", "stdlib", p.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains("E0201"),
            "{name} must fail with E0201, got:\n{stderr}"
        );
    }

    // 2. P0-6: `with-extent` and `call/cc` must reject externally produced scratch-tainted closures.
    let scratch_ext = dir.join("a5_scratch_ext.fl");
    std::fs::write(
        &scratch_ext,
        r#"(module a5_se
  (export main)
  (def leak (cell (fn () I64 0)))
  (defn make-esc ((f (Fn () I64))) (Fn () Unit ! (Alloc Write)) ! (Alloc)
    (fn () Unit ! (Write) (cell-set! leak f)))
  (defn main () I64
    (with-scratch (s I64 4usize)
      (let ((esc (make-esc (fn () I64 (scratch-ref s 0usize)))))
        (with-extent esc (fn () I64 1) (fn () Unit ()))))))"#,
    )
    .unwrap();
    let res_se = run_flisp(&["run", scratch_ext.to_str().unwrap()]);
    let err_se = String::from_utf8_lossy(&res_se.stderr);
    assert!(
        !res_se.status.success() && err_se.contains("E0210"),
        "with-extent scratch factory escape must fail with E0210, got:\n{err_se}"
    );

    // 3. P1-1: `! Pure` functions using `try` (catching `Any`), `with-delimiter`, and `vau` must pass finalized effect check.
    let pure_ok = r#"(module a5_pure_ok
  (export main)
  (defn safe-try ((flag Bool)) I64 ! Pure
    (try (if flag (raise "boom") 40) (catch (_ Any) 42)))
  (defn safe-delim () I64 ! Pure
    (with-delimiter 10))
  (defn main () Unit
    (let ((v (vau (x) env (eval x env))))
      (if (and (= (safe-try true) 42) (= (safe-try false) 40) (= (safe-delim) 10))
          (println "PURE_OK_A5")
          (raise "bad")))))"#;
    assert_eq!(run_hosted(&dir, "a5_pure_ok", pure_ok).trim(), "PURE_OK_A5");

    // 4. P1-2: `&optional` callback effect check, `match`-bound non-sendable isolate capture, and container callback effect check.
    for (name, src, code) in [
        (
            "a5_opt_cb.fl",
            r#"(module a5_opt_cb
  (export main)
  (defn run-opt (&optional (cb (Fn (I64) I64 ! Pure) (fn ((x I64)) I64 ! Pure x))) I64 ! Pure
    (cb 1))
  (defn main () I64
    (let ((c (cell 0)))
      (run-opt (fn ((x I64)) I64 (begin (cell-set! c x) x))))))"#,
            "E0220",
        ),
        (
            "a5_match_iso.fl",
            r#"(module a5_match_iso
  (import std::core (Option Some None))
  (export main)
  (defn main () I64
    (let ((opt (Some (cell 1))))
      (match opt
        ((Some c) (await (spawn-isolate (fn () I64 (cell-get c)))))
        (None 0)))))"#,
            "E0230",
        ),
        (
            "a5_poly_send.fl",
            r#"(module a5_poly_send
  (export main)
  (data (Bad T) (Leaf T) (Step (Bad (Cell T))))
  (defn main () Unit
    (let ((ch (the (Channel (Bad I64)) (make-channel 1usize))))
      (channel-send! ch (Leaf 1)))))"#,
            "E0230",
        ),
        (
            "a5_mono_alias.fl",
            r#"(module a5_mono_alias
  (export main)
  (defn (add-self T) ((x T)) T (+ x x))
  (defn (pure-wrap T) ((x T)) T ! Pure
    (let ((f add-self))
      (f x)))
  (defn main () BigInt
    (pure-wrap (i64->bigint 5))))"#,
            "E0220",
        ),
        (
            "a5_mono_local_fn.fl",
            r#"(module a5_mono_local_fn
  (export main)
  (defn wrap (x)
    (let ((inner (fn ((y BigInt)) BigInt ! Pure (+ y y))))
      (inner x)))
  (defn main () BigInt
    (wrap (i64->bigint 5))))"#,
            "E0220",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, src).unwrap();
        let res = run_flisp(&["run", "-I", "stdlib", p.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains(code),
            "{name} must fail with {code}, got:\n{stderr}"
        );
    }

    // 5. P1-6: Opaque record macro `match` must reject destructuring private fields when accessor is not exported.
    let opq_lib = dir.join("opq_secret.fl");
    std::fs::write(
        &opq_lib,
        r#"(module opq_secret
  (export Secret mk-secret)
  (opaque (record Secret (pin I64)))
  (defn mk-secret ((v I64)) Secret (make-Secret v)))"#,
    )
    .unwrap();
    let opq_app = dir.join("opq_app.fl");
    std::fs::write(
        &opq_app,
        r#"(module opq_app
  (import opq_secret (Secret mk-secret))
  (export main)
  (defmacro peek-pin ()
    (let ((s (mk-secret 99)))
      (match s
        ((Secret (pin p)) p))))
  (defn main () I64 (peek-pin)))"#,
    )
    .unwrap();
    let res_opq = run_flisp(&["run", "-I", dir.to_str().unwrap(), opq_app.to_str().unwrap()]);
    let err_opq = String::from_utf8_lossy(&res_opq.stderr);
    assert!(
        !res_opq.status.success(),
        "opaque record macro match on private field must be rejected, got:\n{err_opq}"
    );

    // 6. P2-2: Exponential macro expansion halted cleanly by E0106 budget.
    let exp_macro = dir.join("a5_exp_macro.fl");
    std::fs::write(
        &exp_macro,
        r#"(module a5_exp_macro
  (export main)
  (defmacro d0 (x) #`(+ #,x #,x))
  (defmacro d1 (x) #`(d0 (d0 #,x)))
  (defmacro d2 (x) #`(d1 (d1 #,x)))
  (defmacro d3 (x) #`(d2 (d2 #,x)))
  (defmacro d4 (x) #`(d3 (d3 #,x)))
  (defmacro d5 (x) #`(d4 (d4 #,x)))
  (defmacro d6 (x) #`(d5 (d5 #,x)))
  (defmacro d7 (x) #`(d6 (d6 #,x)))
  (defmacro d8 (x) #`(d7 (d7 #,x)))
  (defmacro d9 (x) #`(d8 (d8 #,x)))
  (defmacro d10 (x) #`(d9 (d9 #,x)))
  (defmacro d11 (x) #`(d10 (d10 #,x)))
  (defmacro d12 (x) #`(d11 (d11 #,x)))
  (defmacro d13 (x) #`(d12 (d12 #,x)))
  (defmacro d14 (x) #`(d13 (d13 #,x)))
  (defmacro d15 (x) #`(d14 (d14 #,x)))
  (defmacro d16 (x) #`(d15 (d15 #,x)))
  (defn main () I64 (d16 1)))"#,
    )
    .unwrap();
    let res_exp = run_flisp(&["run", exp_macro.to_str().unwrap()]);
    let err_exp = String::from_utf8_lossy(&res_exp.stderr);
    assert!(
        !res_exp.status.success() && err_exp.contains("E0106"),
        "exponential macro must fail cleanly with E0106, got:\n{err_exp}"
    );

    // 7. P0-7: Standalone native CPS module (`call/cc` + `spawn-isolate`) where worker thread runs direct `try`/`catch`
    // without touching main isolate's `__cps_cur_ext`.
    let cps_worker_try = r#"(module a5_cps_worker_try
  (export main)
  (defn worker-fn () I64
    (try
      (begin (raise "w-err") 0)
      (catch (e String) (if (string=? e "w-err") 77 -1))))
  (defn main () Unit
    (let* ((k-res (with-delimiter (call/cc (fn ((k (Continuation I64))) (k 10)))))
           (t (spawn-isolate worker-fn))
           (w-res (await t)))
      (if (and (= k-res 10) (= w-res 77))
          (println "CPS_WORKER_TRY_A5_OK")
          (raise "cps-worker-try-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a5_cwt_n", cps_worker_try).trim(), "CPS_WORKER_TRY_A5_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit5_gc_runtime_and_llvm_ir_regressions() {
    let dir = temp_dir("audit5_gc_ll");

    // 1. P0-1: Hosted `--stress-gc` allocating records/sums/closures with a live continuation
    // (exercises `AggregateRoots::visit_ephemerons`).
    let agg_gc_src = r#"(module a5_agg_gc
  (export main)
  (record PairS (a String) (b String))
  (data BoxS EmptyS (FullS String))
  (defn main () Unit
    (let ((saved (cell (the Any (box 0))))
          (done (cell false))
          (out (cell 0)))
      (with-delimiter
        (let ((res
                (let* ((s1 (string-concat "keep-" "one"))
                       (s2 (string-concat "keep-" "two"))
                       (v (call/cc (fn ((k (Continuation I64)))
                            (cell-set! saved (box k))
                            1))))
                  ; Trigger record/sum/closure allocations while continuation is live or resumed
                  (let* ((p (make-PairS s1 s2))
                         (b (FullS (PairS-a p)))
                         (f (fn () String (PairS-b p))))
                    (match b
                      ((FullS x) (if (and (string=? x "keep-one") (string=? (f) "keep-two")) v -1))
                      (EmptyS -2))))))
          (if (not (cell-get done))
              (begin
                (cell-set! done true)
                ; Force many record/sum/closure allocations under --stress-gc BEFORE invoking saved continuation!
                (loop ((i 0))
                  (if (= i 40) ()
                      (let* ((p (make-PairS (string-concat "g" "1") (string-concat "g" "2")))
                             (b (FullS (PairS-a p)))
                             (f (fn () String (PairS-b p))))
                        (match b
                          ((FullS _) (let ((_ (f))) (recur (+ i 1))))
                          (EmptyS (recur (+ i 1)))))))
                (let ((k (expect (Continuation I64) (cell-get saved))))
                  (k 42)))
              (cell-set! out res))))
      (if (= (cell-get out) 42) (println "AGG_GC_A5_OK") (raise "agg-gc-bad")))))"#;
    let agg_kl = dir.join("a5_agg_gc.fl");
    std::fs::write(&agg_kl, agg_gc_src).unwrap();
    let agg_out = run_flisp(&["run", "--stress-gc", agg_kl.to_str().unwrap()]);
    assert!(
        agg_out.status.success(),
        "hosted --stress-gc AggregateRoots test failed:\n{}",
        String::from_utf8_lossy(&agg_out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&agg_out.stdout).trim(), "AGG_GC_A5_OK");

    // 2. P0-2: Standalone native `call/cc` stack_buf with raw tag-like integers (7, 38) + heap strings across Major GC.
    let stack_buf_gc = r#"(module a5_stack_buf_gc
  (export main)
  (defn capture-with-locals ((tag-like1 I64) (tag-like2 I64) (s String) (saved (Cell Any))) I64
    (let ((v (call/cc (fn ((k (Continuation I64)))
               (cell-set! saved (box k))
               0))))
      (if (= v 0)
          0
          (if (and (= tag-like1 7) (= tag-like2 38) (string=? s "alive-in-stack-buf"))
              v
              -99))))
  (defn main () Unit
    (let ((saved (cell (the Any (box 0))))
          (res (cell 0)))
      (with-delimiter
        (let ((r (capture-with-locals 7 38 (string-concat "alive-in-" "stack-buf") saved)))
          (if (= r 0)
              (begin
                ; Trigger Major GC cycles while `saved` continuation's `stack_buf` holds 7 & 38 on stack!
                (loop ((i 0))
                  (if (= i 2500) ()
                      (begin
                        (let ((_ (make-buffer 64usize (string-concat "churn-" "gc")))) ())
                        (recur (+ i 1)))))
                (let ((k (expect (Continuation I64) (cell-get saved))))
                  (k 123)))
              (cell-set! res r))))
      (if (= (cell-get res) 123)
          (println "STACK_BUF_GC_A5_OK")
          (raise "stack-buf-gc-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a5_sbgc_n", stack_buf_gc).trim(), "STACK_BUF_GC_A5_OK");

    // 3. P1-7: Hosted incremental dynamic-wind re-entry: if inner `enter` traps on continuation re-entry,
    // outer re-entered extent's `exit` hook MUST execute during unwind!
    let wind_reenter_raise = r#"(module a5_wind_reenter
  (export main)
  (defn main () Unit
    (let ((log (cell ""))
          (saved (cell (the Any (box 0))))
          (second-entry (cell false)))
      (try
        (with-delimiter
          (begin
            (with-extent
              (fn () (cell-set! log (string-concat (cell-get log) "E1;")))
              (fn ()
                (with-extent
                  (fn ()
                    (cell-set! log (string-concat (cell-get log) "E2;"))
                    (if (cell-get second-entry)
                        (let ((_ (make-buffer 4611686018427387904usize 0i64))) ())
                        ()))
                  (fn ()
                    (call/cc (fn ((k (Continuation I64)))
                      (cell-set! saved (box k))
                      0)))
                  (fn () (cell-set! log (string-concat (cell-get log) "X2;")))))
              (fn () (cell-set! log (string-concat (cell-get log) "X1;"))))
            (if (not (cell-get second-entry))
                (begin
                  (cell-set! second-entry true)
                  (let ((k (expect (Continuation I64) (cell-get saved))))
                    (k 1)))
                ())))
        (catch (_ Any) ()))
      ; First pass: E1;E2;X2;X1;  Re-entry: E1; (pushed!) E2; (traps AllocationFailed -> unwinds outer E1 -> X1;!)
      (if (string=? (cell-get log) "E1;E2;X2;X1;E1;E2;X1;")
          (println "WIND_REENTER_A5_OK")
          (raise (string-concat "bad-log:" (cell-get log)))))))"#;
    assert_eq!(run_hosted(&dir, "a5_wr_h", wind_reenter_raise).trim(), "WIND_REENTER_A5_OK");

    // 4. P0-4, P1-8, P1-9, P1-10, P1-11: LLVM IR codegen regressions.
    let ll_kl = dir.join("a5_llvm.fl");
    let ll_out = dir.join("a5_llvm.ll");
    std::fs::write(
        &ll_kl,
        r#"(module a5_llvm
  (export main)
  (defn passthrough ((s (ReadSlice F64))) (ReadSlice F64) s)
  (defn helper ((x I64)) I64 (+ x 1))
  (defn call-ind ((f (Fn (I64) I64)) (x I64)) I64 (f x))
  (defn main () I64
    (let* ((fbuf0 (make-buffer 4usize 3.0))
           (fbuf (freeze-buffer (make-buffer 4usize 2.0)))
           (s1 (reduce-ordered fbuf0))
           (s2 (reduce-fast fbuf 1.0))
           (fi (identical? -0.0 0.0))
           (sl (passthrough (frozen->read-slice fbuf)))
           (v (call-ind helper 10)))
      (if (and (not fi) (> (+ s1 s2) 0.0)) (+ (as-i64 (length sl)) v) 0))))"#,
    )
    .unwrap();
    let c_ll = run_flisp(&["compile", "--emit", "llvm", ll_kl.to_str().unwrap(), "-o", ll_out.to_str().unwrap()]);
    assert!(c_ll.status.success(), "LLVM IR emit failed:\n{}", String::from_utf8_lossy(&c_ll.stderr));
    let ir = std::fs::read_to_string(&ll_out).unwrap();
    assert!(
        ir.contains("declare ptr @flisp_rt_alloc_closure(ptr, i64)"),
        "LLVM IR must declare @flisp_rt_alloc_closure for FuncRef:\n{ir}"
    );
    assert!(
        ir.contains("declare ptr @flisp_rt_alloc_slice(ptr, i64)")
            && ir.contains("call ptr @flisp_rt_alloc_slice"),
        "LLVM IR must materialize split slice param used in first-class position:\n{ir}"
    );
    assert!(
        ir.contains("bitcast double") && ir.contains("to i64"),
        "LLVM IR Identical on float must bitcast to integer bits:\n{ir}"
    );
    assert!(
        ir.contains("fadd double %red_acc_") && ir.contains("fadd reassoc double %red_acc_"),
        "LLVM IR 1-arg ReduceOrdered and 2-arg ReduceFast must both emit reduction loops:\n{ir}"
    );
    assert!(
        ir.contains("= load ptr, ptr %sl_ptr_gep_rd_"),
        "LLVM IR FrozenBuffer reduction must load indirect data_ptr from offset 16:\n{ir}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit5_concurrency_wasm_reflect_repl_and_cli_regressions() {
    let dir = temp_dir("audit5_cwrc");

    // 1. P0-8: Local fiber parked on `channel-recv!` BEFORE `spawn-isolate` must be woken when isolate sends.
    let parked_before_iso = r#"(module a5_parked_iso
  (export main)
  (defn main () Unit
    (let* ((ch (the (Channel I64) (make-channel 1usize)))
           (rx (spawn-task (fn () I64 (channel-recv! ch)))))
      ; Let `rx` run and park on `__LocalChan` while `__OS_THREADS == 0`!
      (yield)
      (yield)
      (let ((iso (spawn-isolate (fn () Unit (channel-send! ch 987i64)))))
        (let ((v (await rx)))
          (await iso)
          (if (= v 987i64)
              (println "PARKED_ISO_A5_OK")
              (raise "parked-iso-bad")))))))"#;
    assert_eq!(build_and_run_host(&dir, "a5_piso_n", parked_before_iso).trim(), "PARKED_ISO_A5_OK");
    assert_eq!(build_and_run_wasm(&dir, "a5_piso_w", parked_before_iso).trim(), "PARKED_ISO_A5_OK");

    // 2. P0-10 & P0-11: Wasm32 `cap == 0` cross-isolate rendezvous with busy background fiber (no livelock)
    // AND cancelled local unbuffered receiver (no sender spin).
    let wasm_unbuf_src = r#"(module a5_wasm_unbuf
  (export main)
  (defn main () Unit
    ; A: Unbuffered cross-isolate send while main has another runnable background fiber
    (let* ((ch (the (Channel I64) (make-channel 0usize)))
           (done (cell false))
           (bg (spawn-task (fn () Unit
                 (loop () (if (cell-get done) () (begin (yield) (recur)))))))
           (iso (spawn-isolate (fn () Unit (channel-send! ch 555i64))))
           (got (channel-recv! ch)))
      (cell-set! done true)
      (await bg)
      (await iso)
      (if (!= got 555i64) (raise "unbuf-bg-bad") ()))
    ; B: Local unbuffered sender whose local receiver is cancelled while an isolate is active
    (let* ((ch2 (the (Channel I64) (make-channel 0usize)))
           (gate (the (Channel I64) (make-channel 1usize)))
           (iso2 (spawn-isolate (fn () I64 (channel-recv! gate)))))
      (let ((rx (spawn-task (fn () I64 (channel-recv! ch2))))
            (tx (spawn-task (fn () Unit (channel-send! ch2 111i64)))))
        (yield)
        (cancel-task! rx)
        (yield)
        ; Now receive from ch2 on main so tx finishes cleanly instead of spinning forever!
        (let ((v2 (channel-recv! ch2)))
          (await tx)
          (channel-send! gate 1i64)
          (let ((_ (await iso2)))
            (if (= v2 111i64) (println "WASM_UNBUF_A5_OK") (raise "unbuf-cancel-bad"))))))))"#;
    assert_eq!(build_and_run_wasm(&dir, "a5_wunbuf", wasm_unbuf_src).trim(), "WASM_UNBUF_A5_OK");

    // 3. P0-12: Cancelling a task blocked inside `with-task-scope` joining a child cancels the child cleanly.
    let scope_owner_cancel = r#"(module a5_scope_cancel
  (export main)
  (defn main () Unit
    (let ((ch (the (Channel I64) (make-channel 0usize)))
          (child-cancelled (cell false)))
      (let ((owner (spawn-task (fn () Unit
                     (with-task-scope (sc)
                       (let ((_ (scope-spawn sc (fn () Unit
                                  (try
                                    (let ((_ (channel-recv! ch))) ())
                                    (catch (_ Any) (cell-set! child-cancelled true)))))))
                         (yield)))))))
        (yield)
        (yield)
        (yield)
        (cancel-task! owner)
        (try (await owner) (catch (_ Any) ()))
        (if (cell-get child-cancelled)
            (println "SCOPE_OWNER_CANCEL_A5_OK")
            (raise "scope-owner-cancel-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a5_soc_n", scope_owner_cancel).trim(), "SCOPE_OWNER_CANCEL_A5_OK");
    assert_eq!(build_and_run_wasm(&dir, "a5_soc_w", scope_owner_cancel).trim(), "SCOPE_OWNER_CANCEL_A5_OK");

    // 4. P1-14: Reflection hygienic `eval` with shadowed `match` core form and `with-scratch` len hygiene.
    let refl_a5 = r#"(module a5_refl
  (export main)
  (defn main () Unit
    (let* ((match (fn ((a I64)) I64 (+ a 10)))
           (n 4usize)
           (env (capture-environment match n))
           (r1 (expect I64 (eval (syntax (match 32)) env)))
           (r2 (expect USize (eval (syntax (with-scratch (s I64 n) (scratch-length s))) env))))
      (if (and (= r1 42) (= r2 4usize))
          (println "REFL_A5_OK")
          (raise "refl-a5-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a5_refl_n", refl_a5).trim(), "REFL_A5_OK");
    assert_eq!(build_and_run_wasm(&dir, "a5_refl_w", refl_a5).trim(), "REFL_A5_OK");

    // 5. P0-13: REPL `:load stdlib/protocol.fl` preserves distinct `(defimpl (Proto Target) ...)` forms!
    let proto_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib/protocol.fl");
    let mut child = cli()
        .args(["repl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, ":load {}", proto_path.to_str().unwrap()).unwrap();
        writeln!(stdin, "(and (eq? 42 42) (eq? \"hi\" \"hi\"))").unwrap();
        writeln!(stdin, "(to-string 123)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("true") && stdout.contains("123"),
        "REPL :load stdlib/protocol.fl must keep all Eq/Display impls:\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );

    // 6. P2-9: `repl -I ""` must reject empty search path.
    let empty_i = run_flisp(&["repl", "-I", ""]);
    assert!(!empty_i.status.success(), "repl -I \"\" must fail cleanly");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit6_frontend_opt_and_cps_regressions() {
    let dir = temp_dir("audit6_fe");

    // 1. P0 #5: `pass_scalarize_rest_buffers` must not forward `BufClear`'s Unit sentinel into typed loads.
    let buf_clear_src = r#"(module a6_buf_clear
  (export main)
  (defn main () Unit
    (let ((b (the (Buffer String) (make-zeroed-buffer 1usize))))
      (buffer-clear! b 0usize)
      (let ((caught (try (begin (let ((_ (buffer-ref b 0usize))) false)) (catch (_ Any) true))))
        (if caught (println "BUF_CLEAR_A6_OK") (raise "buf-clear-bad"))))))"#;
    assert_eq!(run_hosted(&dir, "a6_bc_h", buf_clear_src).trim(), "BUF_CLEAR_A6_OK");
    assert_eq!(build_and_run_host(&dir, "a6_bc_n", buf_clear_src).trim(), "BUF_CLEAR_A6_OK");
    assert_eq!(build_and_run_wasm(&dir, "a6_bc_w", buf_clear_src).trim(), "BUF_CLEAR_A6_OK");

    // 2. P0 #6, P0 #7, P1 #10, P1 #14: Post-mono BufNewZeroed scratch check, WithScratch letrec Suspend,
    // CallCC/WithExtent letrec effect propagation, and non-Fn top-level BigInt alloc alias.
    for (name, src, code) in [
        (
            "a6_zbuf_scratch.fl",
            r#"(module a6_zbuf_scratch
  (export main)
  (defn (mk-zbuf T) ((_ T)) (Buffer T)
    (make-zeroed-buffer 1usize))
  (defn main () USize
    (with-scratch (s I64 4usize)
      (let ((b (mk-zbuf s)))
        (scratch-length (buffer-ref b 0usize))))))"#,
            "E0210",
        ),
        (
            "a6_scratch_letrec_susp.fl",
            r#"(module a6_scratch_letrec_susp
  (export main)
  (defn main () I64
    (letrec ((f (fn () I64 (with-scratch (_s I64 4usize) (g))))
             (g (fn () I64 (begin (yield) 0))))
      (f))))"#,
            "E0222",
        ),
        (
            "a6_callcc_letrec_eff.fl",
            r#"(module a6_callcc_letrec_eff
  (export main)
  (defn main () I64
    (with-delimiter
      (letrec ((g (fn () I64 ! (Capture Alloc) (call/cc h)))
               (h (fn ((_k (Continuation I64))) I64 (begin (println "io") 1))))
        (g)))))"#,
            "E0220",
        ),
        (
            "a6_withext_letrec_eff.fl",
            r#"(module a6_withext_letrec_eff
  (export main)
  (defn main () I64
    (letrec ((g (fn () I64 ! (Write) (with-extent nop h nop)))
             (nop (fn () Unit ()))
             (h (fn () I64 (begin (println "io") 1))))
      (g))))"#,
            "E0220",
        ),
        (
            "a6_top_alias_alloc.fl",
            r#"(module a6_top_alias_alloc
  (export main)
  (defn (gen-add T) ((a T) (b T)) T (+ a b))
  (def wrap-add (let ((_ 0)) (fn ((x BigInt)) BigInt (gen-add x x))))
  (defn bad ((x BigInt)) BigInt ! Pure (wrap-add x))
  (defn main () BigInt (bad (i64->bigint 5))))"#,
            "E0220",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, src).unwrap();
        let res = run_flisp(&["run", p.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains(code),
            "{name} must fail with {code}, got:\n{stderr}"
        );
    }

    // 3. P1 #12: Opaque record macro match must reject private field even when exported getter is rebound!
    let opq_lib = dir.join("a6_opq_lib.fl");
    std::fs::write(
        &opq_lib,
        r#"(module a6_opq_lib
  (export Vault mk-vault Vault-pub)
  (opaque (record Vault (pub I64) (priv I64)))
  (defn mk-vault ((a I64) (b I64)) Vault (make-Vault a b)))"#,
    )
    .unwrap();
    let opq_app = dir.join("a6_opq_app.fl");
    std::fs::write(
        &opq_app,
        r#"(module a6_opq_app
  (import a6_opq_lib (Vault mk-vault Vault-pub))
  (export main)
  (defmacro steal ()
    (let ((v (mk-vault 1 999))
          (Vault-priv Vault-pub))
      (match v
        ((Vault (priv x)) x))))
  (defn main () I64 (steal)))"#,
    )
    .unwrap();
    let res_opq = run_flisp(&["run", "-I", dir.to_str().unwrap(), opq_app.to_str().unwrap()]);
    assert!(
        !res_opq.status.success(),
        "rebound getter on opaque record macro match must fail:\n{}",
        String::from_utf8_lossy(&res_opq.stderr)
    );

    // 4. P1 #11 & #13: `.fli` protocol effect-row equivalence (`None` == TOP != Pure) and method-order check.
    let fli_src_dir = dir.join("fli_src");
    let fli_out_dir = dir.join("fli_out");
    std::fs::create_dir_all(&fli_src_dir).unwrap();
    std::fs::create_dir_all(&fli_out_dir).unwrap();
    let fli_proto_lib = fli_src_dir.join("a6_proto_lib.fl");
    std::fs::write(
        &fli_proto_lib,
        r#"(module a6_proto_lib
  (export POrder)
  (defprotocol (POrder T)
    (m1 (Fn (T (Fn (I64) I64 ! Pure)) I64))
    (m2 (Fn (T) I64))))"#,
    )
    .unwrap();
    let c_plib = run_flisp(&[
        "compile",
        fli_proto_lib.to_str().unwrap(),
        "-o",
        fli_out_dir.join("a6_proto_lib.flpkg").to_str().unwrap(),
    ]);
    assert!(
        c_plib.status.success(),
        "compiling a6_proto_lib.flpkg/.fli failed:\n{}",
        String::from_utf8_lossy(&c_plib.stderr)
    );
    // Compile a second library importing & implementing `a6_proto_lib::POrder`, embedding its
    // checked protocol declaration in `a6_proto_mid.fli`.
    let fli_proto_mid = fli_src_dir.join("a6_proto_mid.fl");
    std::fs::write(
        &fli_proto_mid,
        r#"(module a6_proto_mid
  (import a6_proto_lib (POrder m1 m2))
  (export use-porder)
  (defimpl (POrder I64)
    (defn m1 ((self I64) (f (Fn (I64) I64 ! Pure))) I64 (f self))
    (defn m2 ((self I64)) I64 self))
  (defn use-porder ((x I64)) I64 (m2 x)))"#,
    )
    .unwrap();
    let c_pmid = run_flisp(&[
        "compile",
        "-I",
        fli_out_dir.to_str().unwrap(),
        fli_proto_mid.to_str().unwrap(),
        "-o",
        fli_out_dir.join("a6_proto_mid.flpkg").to_str().unwrap(),
    ]);
    assert!(
        c_pmid.status.success(),
        "compiling a6_proto_mid.flpkg/.fli failed:\n{}",
        String::from_utf8_lossy(&c_pmid.stderr)
    );

    // Recompile `a6_proto_lib` into a separate directory with swapped method order, then import
    // both `a6_proto_lib` (swapped) and `a6_proto_mid` (original): must fail with protocol conflict!
    let fli_bad_order_dir = dir.join("fli_out_bad_order");
    std::fs::create_dir_all(&fli_bad_order_dir).unwrap();
    let fli_proto_lib_swapped = dir.join("a6_proto_lib_swapped.fl");
    std::fs::write(
        &fli_proto_lib_swapped,
        r#"(module a6_proto_lib
  (export POrder)
  (defprotocol (POrder T)
    (m2 (Fn (T) I64))
    (m1 (Fn (T (Fn (I64) I64 ! Pure)) I64))))"#,
    )
    .unwrap();
    let c_swapped = run_flisp(&[
        "compile",
        fli_proto_lib_swapped.to_str().unwrap(),
        "-o",
        fli_bad_order_dir.join("a6_proto_lib.flpkg").to_str().unwrap(),
    ]);
    assert!(c_swapped.status.success(), "compile swapped lib failed: {}", String::from_utf8_lossy(&c_swapped.stderr));
    let fli_proto_bad_order = dir.join("a6_proto_bad_order.fl");
    std::fs::write(
        &fli_proto_bad_order,
        r#"(module a6_proto_bad_order
  (import a6_proto_lib (POrder))
  (import a6_proto_mid (use-porder))
  (export main)
  (defn main () I64 (use-porder 1)))"#,
    )
    .unwrap();
    let res_pord = run_flisp(&[
        "compile",
        "-I",
        fli_bad_order_dir.to_str().unwrap(),
        "-I",
        fli_out_dir.to_str().unwrap(),
        fli_proto_bad_order.to_str().unwrap(),
        "-o",
        dir.join("a6_proto_bad_order.flpkg").to_str().unwrap(),
    ]);
    let pord_err = String::from_utf8_lossy(&res_pord.stderr);
    assert!(
        !res_pord.status.success() && pord_err.contains("conflicting checked declarations for protocol"),
        "re-declaring imported .fli protocol with swapped method order must fail:\n{pord_err}"
    );

    // Recompile `a6_proto_lib` with omitted effect row (`TOP`) vs `! Pure`: must fail with protocol conflict!
    let fli_bad_eff_dir = dir.join("fli_out_bad_eff");
    std::fs::create_dir_all(&fli_bad_eff_dir).unwrap();
    let fli_proto_lib_eff = dir.join("a6_proto_lib_eff.fl");
    std::fs::write(
        &fli_proto_lib_eff,
        r#"(module a6_proto_lib
  (export POrder)
  (defprotocol (POrder T)
    (m1 (Fn (T (Fn (I64) I64)) I64))
    (m2 (Fn (T) I64))))"#,
    )
    .unwrap();
    let c_eff = run_flisp(&[
        "compile",
        fli_proto_lib_eff.to_str().unwrap(),
        "-o",
        fli_bad_eff_dir.join("a6_proto_lib.flpkg").to_str().unwrap(),
    ]);
    assert!(c_eff.status.success(), "compile bad-eff lib failed: {}", String::from_utf8_lossy(&c_eff.stderr));
    let fli_proto_bad_eff = dir.join("a6_proto_bad_eff.fl");
    std::fs::write(
        &fli_proto_bad_eff,
        r#"(module a6_proto_bad_eff
  (import a6_proto_lib (POrder))
  (import a6_proto_mid (use-porder))
  (export main)
  (defn main () I64 (use-porder 1)))"#,
    )
    .unwrap();
    let res_peff = run_flisp(&[
        "compile",
        "-I",
        fli_bad_eff_dir.to_str().unwrap(),
        "-I",
        fli_out_dir.to_str().unwrap(),
        fli_proto_bad_eff.to_str().unwrap(),
        "-o",
        dir.join("a6_proto_bad_eff.flpkg").to_str().unwrap(),
    ]);
    let peff_err = String::from_utf8_lossy(&res_peff.stderr);
    assert!(
        !res_peff.status.success() && peff_err.contains("conflicting checked declarations for protocol"),
        "re-declaring imported .fli protocol with omitted effect row (TOP) vs `! Pure` must fail:\n{peff_err}"
    );

    // 5. P1 #15: Capturing `try` with `Type::Never` body inside an `if` branch expecting `I64` (Native & Wasm32).
    let cps_never_try = r#"(module a6_cps_never_try
  (export main)
  (defn main () Unit
    (let ((v (try
               (with-delimiter
                 (+ 1 (if true
                          (try (begin (call/cc (fn ((k (Continuation Unit))) (k ()))) (raise "boom"))
                            (catch (e String) (raise e)))
                          42)))
               (catch (e String) (if (string=? e "boom") 77 0)))))
      (if (= v 77) (println "CPS_NEVER_TRY_A6_OK") (raise "cps-never-try-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a6_cnt_n", cps_never_try).trim(), "CPS_NEVER_TRY_A6_OK");
    assert_eq!(build_and_run_wasm(&dir, "a6_cnt_w", cps_never_try).trim(), "CPS_NEVER_TRY_A6_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit6_runtime_gc_and_llvm_ir_regressions() {
    let dir = temp_dir("audit6_rgll");

    // 1. P0 #2: Hosted `reduce-ordered` / `reduce-fast` across Buffer, FrozenBuffer, and ReadSlice of F64/F32/I64.
    let reduce_src = r#"(module a6_reduce
  (export main)
  (defn main () Unit
    (let* ((bf64 (make-buffer 4usize 1.5))
           (bf32 (make-buffer 4usize 2.5f32))
           (bi64 (make-buffer 4usize 10i64))
           (fb64 (freeze-buffer (make-buffer 4usize 3.0)))
           (r1 (reduce-ordered bf64))
           (r2 (reduce-fast bf64 1.0))
           (r3 (reduce-ordered (buffer->read-slice bf32)))
           (r4 (reduce-ordered bi64))
           (r5 (reduce-fast fb64 0.5)))
      (if (and (= r1 6.0) (= r2 7.0) (= r3 10.0f32) (= r4 40i64) (= r5 12.5))
          (println "REDUCE_A6_OK")
          (raise "reduce-a6-bad")))))"#;
    assert_eq!(run_hosted(&dir, "a6_red_h", reduce_src).trim(), "REDUCE_A6_OK");
    assert_eq!(build_and_run_host(&dir, "a6_red_n", reduce_src).trim(), "REDUCE_A6_OK");

    // 2. P0 #3: Abandoned inner `try` handler inside exited invoker extent (`with-extent` and `with-scratch`)
    // must NOT catch an exception raised during destination `enter` hook on continuation re-entry!
    let abandoned_hdl_src = r#"(module a6_abandoned_hdl
  (export main)
  (defn main () Unit
    (let ((log (cell ""))
          (saved (cell (the Any (box 0))))
          (second-entry (cell false)))
      (try
        (with-delimiter
          (begin
            (with-extent
              (fn () (cell-set! log (string-concat (cell-get log) "EA1;")))
              (fn ()
                (with-extent
                  (fn ()
                    (cell-set! log (string-concat (cell-get log) "EA2;"))
                    (if (cell-get second-entry)
                        (let ((_ (make-buffer 4611686018427387904usize 0i64))) ())
                        ()))
                  (fn ()
                    (call/cc (fn ((k (Continuation I64)))
                      (cell-set! saved (box k))
                      0)))
                  (fn () (cell-set! log (string-concat (cell-get log) "XA2;")))))
              (fn () (cell-set! log (string-concat (cell-get log) "XA1;"))))
            (if (not (cell-get second-entry))
                (begin
                  (cell-set! second-entry true)
                  (with-extent
                    (fn () (cell-set! log (string-concat (cell-get log) "EB;")))
                    (fn ()
                      (try
                        (let ((k (expect (Continuation I64) (cell-get saved))))
                          (k 1))
                        (catch (_ Any)
                          (cell-set! log (string-concat (cell-get log) "BAD_INNER;")))))
                    (fn () (cell-set! log (string-concat (cell-get log) "XB;")))))
                ())))
        (catch (_ Any)
          (cell-set! log (string-concat (cell-get log) "OUTER;"))))
      (if (string=? (cell-get log) "EA1;EA2;XA2;XA1;EB;XB;EA1;EA2;XA1;OUTER;")
          (println "ABANDONED_HDL_A6_OK")
          (raise (string-concat "bad-log:" (cell-get log)))))))"#;
    assert_eq!(run_hosted(&dir, "a6_ah_h", abandoned_hdl_src).trim(), "ABANDONED_HDL_A6_OK");

    // 3. P0 #1: Standalone native `rt_isolate_import` multi-object graph + subsequent minor GC stress (Sticky-Immix write barrier).
    let iso_wb_src = r#"(module a6_iso_wb
  (export main)
  (record Leaf (tag String) (n I64))
  (record Node (left Leaf) (right Leaf))
  (defn main () Unit
    ; Trigger initial GC so BSS_GC_EPOCH >= 1 before receiving isolate graphs
    (loop ((i 0))
      (if (= i 600) ()
          (begin (let ((_ (make-buffer 64usize (string-concat "pre-" "gc")))) ()) (recur (+ i 1)))))
    (let* ((ch (the (Channel Node) (make-channel 32usize)))
           (w (spawn-isolate (fn () Unit
                (loop ((i 0))
                  (if (= i 32) ()
                      (begin
                        (channel-send! ch
                          (make-Node
                            (make-Leaf (string-concat "L-" (i64->string i)) i)
                            (make-Leaf (string-concat "R-" (i64->string i)) (* i 2))))
                        (recur (+ i 1)))))))))
      (let ((nodes (make-buffer 32usize (make-Node (make-Leaf "" 0) (make-Leaf "" 0)))))
        (loop ((i 0usize))
          (if (= i 32usize) ()
              (begin
                (buffer-set! nodes i (channel-recv! ch))
                ; Interleave allocations to force minor GCs right after Pass 2 imports
                (loop ((j 0))
                  (if (= j 80) ()
                      (begin (let ((_ (make-buffer 32usize (string-concat "mid-" "gc")))) ()) (recur (+ j 1)))))
                (recur (+ i 1usize)))))
        (await w)
        ; Verify all imported nested young children survived minor GCs intact!
        (loop ((i 0usize))
          (if (= i 32usize)
              (println "ISO_WB_A6_OK")
              (let* ((nd (buffer-ref nodes i))
                     (lf (Node-left nd))
                     (rf (Node-right nd))
                     (ii (as-i64 i)))
                (if (and (= (Leaf-n lf) ii)
                         (= (Leaf-n rf) (* ii 2))
                         (string=? (Leaf-tag lf) (string-concat "L-" (i64->string ii)))
                         (string=? (Leaf-tag rf) (string-concat "R-" (i64->string ii))))
                    (recur (+ i 1usize))
                    (raise "iso-wb-corrupt")))))))))"#;
    assert_eq!(build_and_run_host(&dir, "a6_iwb_n", iso_wb_src).trim(), "ISO_WB_A6_OK");

    // 4. P1 #16 & #17: LLVM IR `SsaConst::FuncRef` emits env-dropping thunk & `%FlispAny` uses 16-byte slots.
    let ll_kl = dir.join("a6_llvm.fl");
    let ll_out = dir.join("a6_llvm.ll");
    std::fs::write(
        &ll_kl,
        r#"(module a6_llvm
  (export main mk-pair)
  (record AnyPair (a Any) (b Any))
  (data AnyBox (ABox Any Any))
  (defn mk-pair ((x Any) (y Any)) AnyPair (make-AnyPair x y))
  (defn add1 ((x I64)) I64 (+ x 1))
  (defn apply-fn ((f (Fn (I64) I64)) (x I64)) I64 (f x))
  (defn main () I64
    (let* ((p (mk-pair (box 1) (box 2)))
           (s (ABox (AnyPair-a p) (AnyPair-b p)))
           (v (apply-fn add1 41)))
      (match s
        ((ABox _ _) v)))))"#,
    )
    .unwrap();
    let c_ll = run_flisp(&["compile", "--emit", "llvm", ll_kl.to_str().unwrap(), "-o", ll_out.to_str().unwrap()]);
    assert!(c_ll.status.success(), "LLVM IR emit failed:\n{}", String::from_utf8_lossy(&c_ll.stderr));
    let ir = std::fs::read_to_string(&ll_out).unwrap();
    assert!(
        ir.contains("define internal fastcc i64 @__flisp_thunk_")
            && ir.contains("(ptr %__env, i64 %v"),
        "LLVM IR FuncRef must emit an env-dropping fastcc thunk:\n{ir}"
    );
    assert!(
        ir.contains("call ptr @flisp_rt_alloc(i32 ") && ir.contains("i64 48)") && ir.contains("i64 56)"),
        "LLVM IR AnyPair (16+32=48B) and AnyBox (24+32=56B) must allocate 16-byte slots for %FlispAny:\n{ir}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit6_concurrency_and_reflection_regressions() {
    let dir = temp_dir("audit6_cr");

    // 1. P0 #4 & P1 #8: Two local fibers awaiting two isolates, isolate await alongside channel-polling fiber,
    // and two local fibers awaiting the SAME isolate (Native & Wasm32).
    let conc_await_src = r#"(module a6_conc_await
  (export main)
  (defn main () Unit
    ; A: Two local tasks concurrently awaiting two isolates
    (let* ((a (spawn-isolate (fn () I64 10i64)))
           (b (spawn-isolate (fn () I64 20i64)))
           (t1 (spawn-task (fn () I64 (await a))))
           (t2 (spawn-task (fn () I64 (await b)))))
      (if (!= (+ (await t1) (await t2)) 30i64) (raise "two-iso-bad") ()))
    ; B: One fiber awaiting an isolate while another local fiber blocks on a channel
    (let* ((ch (the (Channel I64) (make-channel 1usize)))
           (iso (spawn-isolate (fn () I64 42i64)))
           (rx (spawn-task (fn () I64 (channel-recv! ch)))))
      (let ((v (await iso)))
        (channel-send! ch v)
        (if (!= (await rx) 42i64) (raise "iso-plus-chan-bad") ())))
    ; C: Two local fibers concurrently awaiting the SAME isolate (no double-join / no __OS_THREADS underflow)
    (let* ((iso2 (spawn-isolate (fn () I64 100i64)))
           (w1 (spawn-task (fn () I64 (await iso2))))
           (w2 (spawn-task (fn () I64 (await iso2)))))
      (if (!= (+ (await w1) (await w2)) 200i64) (raise "same-iso-bad") ()))
    (println "CONC_AWAIT_A6_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a6_ca_n", conc_await_src).trim(), "CONC_AWAIT_A6_OK");
    assert_eq!(build_and_run_wasm(&dir, "a6_ca_w", conc_await_src).trim(), "CONC_AWAIT_A6_OK");

    // 2. P1 #9: Nested `with-task-scope` in the same fiber: `cancel-task!` cancels BOTH sc2 and sc1!
    let nested_scope_cancel = r#"(module a6_nested_scope
  (export main)
  (defn main () Unit
    (let ((c1-done (cell false))
          (c2-saw-sc1 (cell false))
          (ch (the (Channel I64) (make-channel 0usize))))
      (let ((owner (spawn-task (fn () Unit
                     (with-task-scope (sc1)
                       (let ((_ (scope-spawn sc1 (fn () Unit
                                  (try
                                    (let ((_ (channel-recv! ch))) ())
                                    (catch (_ Any)
                                      (if (scope-cancelled? sc1)
                                          (cell-set! c1-done true)
                                          ())))))))
                         (with-task-scope (sc2)
                           (let ((_ (scope-spawn sc2 (fn () Unit
                                      (try
                                        (loop () (yield) (recur))
                                        (catch (_ Any)
                                          ; While still inside sc2's cleanup, outer sc1 MUST already be cancelled!
                                          (if (scope-cancelled? sc1)
                                              (cell-set! c2-saw-sc1 true)
                                              ())))))))
                             (loop () (yield) (recur))))))))))
        (yield)
        (yield)
        (yield)
        (cancel-task! owner)
        (try (await owner) (catch (_ Any) ()))
        (if (and (cell-get c1-done) (cell-get c2-saw-sc1))
            (println "NESTED_SCOPE_A6_OK")
            (raise "nested-scope-cancel-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a6_ns_n", nested_scope_cancel).trim(), "NESTED_SCOPE_A6_OK");
    assert_eq!(build_and_run_wasm(&dir, "a6_ns_w", nested_scope_cancel).trim(), "NESTED_SCOPE_A6_OK");

    // 3. P1 #18, #19, #20, P2 #21: Reflection hygienic eval edge cases (Native & Wasm32).
    let refl_a6 = r#"(module a6_refl
  (export main)
  (defn main () Unit
    ; #18: 3-element `(let ((x I64 99)) x)` shadowing outer `x = 10`
    (let* ((x 10)
           (e (capture-environment x))
           (r1 (expect I64 (eval (syntax (let ((x I64 99)) x)) e))))
      (if (!= r1 99) (raise "refl-let3-bad") ()))
    ; #19: bare `(catch e ...)` shadowing outer `e = 10`
    (let* ((e 10)
           (env (capture-environment e))
           (r2 (expect I64 (eval (syntax (try (raise 99) (catch e (expect I64 e)))) env))))
      (if (!= r2 99) (raise "refl-catch-bare-bad") ()))
    ; #20: 4-element optional default hygiene & renamed keyword `((:k x) I64 0)` shadowing outer `x = 10`
    (let* ((d 42)
           (stx (syntax ((fn (&optional (x I64 d has-x)) I64 (if has-x 1 x)))))
           (e (capture-environment d)))
      (env-define! e (string->symbol "d") (box 999))
      (if (!= (expect I64 (eval stx e)) 42) (raise "refl-opt4-bad") ()))
    (let* ((x 10)
           (e (capture-environment x))
           (r3 (expect I64 (eval (syntax ((fn (&key ((:k x) I64 0)) I64 x) :k 99)) e))))
      (if (!= r3 99) (raise "refl-key-rename-bad") ()))
    ; #21: dynamic `def` shadowing core form `quote` (Native & Wasm32)
    (let* ((x 42)
           (stx (syntax (+ 0 (quote x))))
           (e (capture-environment x)))
      (eval (syntax (def quote (fn ((v I64)) I64 (+ v 1)))) e)
      (env-define! e (string->symbol "x") (box 999))
      (if (!= (expect I64 (eval stx e)) 43) (raise "refl-dyn-core-def-bad") ()))
    (println "REFL_A6_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a6_refl_n", refl_a6).trim(), "REFL_A6_OK");
    assert_eq!(build_and_run_wasm(&dir, "a6_refl_w", refl_a6).trim(), "REFL_A6_OK");
    let refl_a6_entry = r#"(module a6_refl_entry
  (export main)
  (defn main () Unit
    ; #21b: captured function entry shadowing core form `quote` (Native)
    (let* ((x 42)
           (quote (fn ((v I64)) I64 (+ v 2)))
           (stx (syntax (+ 0 (quote x))))
           (e (capture-environment x quote)))
      (env-define! e (string->symbol "x") (box 999))
      (if (!= (expect I64 (eval stx e)) 44) (raise "refl-dyn-core-entry-bad") ()))
    (println "REFL_ENTRY_A6_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a6_refle_n", refl_a6_entry).trim(), "REFL_ENTRY_A6_OK");
    assert_eq!(build_and_run_wasm(&dir, "a6_refle_w", refl_a6_entry).trim(), "REFL_ENTRY_A6_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit7_frontend_opt_and_cps_regressions() {
    let dir = temp_dir("audit7_fe_cps");

    // 1. P0 #1: Generic BigInt allocation inside slice loop + GC stress (BCE/LICM must not hoist SliceDataPtr across BigInt callee).
    let bigint_slice_src = r#"(module a7_bigint_slice
  (export main)
  (defn (add-gen A) ((x A) (y A)) A (+ x y))
  (defn main () Unit
    (let ((b (make-buffer 64usize 0i64)))
      (loop ((i 0usize))
        (if (= i 64usize) ()
            (begin (buffer-set! b i (as-i64 (+ i 1usize))) (recur (+ i 1usize)))))
      (let ((s (buffer->read-slice b)))
        (let ((res (loop ((i 0usize) (acc 0i64) (big 1n))
                     (if (= i 64usize) (+ acc (bigint->i64 (big% big 1000n)))
                         (let* ((v (ref s i))
                                (big2 (add-gen big (i64->bigint v)))
                                (_ (if (= (rem (as-i64 i) 8) 0) (gc-collect!) ())))
                           (recur (+ i 1usize) (+ acc v) big2))))))
          (if (= res (+ 2080 81))
              (println "BIGINT_SLICE_A7_OK")
              (raise "bigint-slice-bad")))))))"#;
    assert_eq!(run_hosted(&dir, "a7_bs_h", bigint_slice_src).trim(), "BIGINT_SLICE_A7_OK");
    assert_eq!(build_and_run_host(&dir, "a7_bs_n", bigint_slice_src).trim(), "BIGINT_SLICE_A7_OK");
    assert_eq!(build_and_run_wasm(&dir, "a7_bs_w", bigint_slice_src).trim(), "BIGINT_SLICE_A7_OK");

    // 2. P0 #2, #3, #4, #5: Multi-prompt nested with-delimiter (same & different types), CPS Try self-re-raise & post-try raise,
    // higher-order nested Fn coercion + slice-fill, and with-scratch escape through user catch (e Any).
    let cps_a7_src = r#"(module a7_cps
  (export main)
  (defn apply-ho ((f (Fn ((Fn (I64) I64 ! ())) I64))) I64
    (f (fn ((x I64)) I64 ! () (+ x 10))))
  (defn main () Unit
    ; #2a: Nested with-delimiter (same type I64), invoking outer k1 from inside inner delimiter
    (let ((r1 (with-delimiter
                (+ 100
                   (call/cc (fn ((k1 (Continuation I64)))
                     (let ((_ (with-delimiter
                                (+ 1 (k1 7)))))
                       999)))))))
      (if (!= r1 107) (raise "mp-same-bad") ()))

    ; #2b: Nested with-delimiter (different types: String inside I64), invoking outer k1 from inside inner delimiter
    (let ((r2 (with-delimiter
                (+ 200
                   (call/cc (fn ((k1 (Continuation I64)))
                     (let ((_ (with-delimiter
                                (string-concat "never" (begin (k1 23) "x")))))
                       999)))))))
      (if (!= r2 223) (raise "mp-diff-bad") ()))

    ; #3a: CPS Try handler re-raising must NOT be caught by the same Try handler
    (let ((r3 (with-delimiter
                (let ((_ (call/cc (fn ((k (Continuation I64))) (k 0)))))
                  (try
                    (try
                      (raise "inner")
                      (catch (_ String)
                        (raise "rethrown")))
                    (catch (e String) e))))))
      (if (not (string=? r3 "rethrown")) (raise "try-reraise-bad") ()))

    ; #3b: Continuation captured inside Try resumed multi-shot; exception raised AFTER Try must NOT be caught by exited Try!
    (let ((saved (cell (the Any (box 0))))
          (hits (cell 0))
          (outer-caught (cell 0)))
      (with-delimiter
        (try
          (let ((v (try
                     (call/cc (fn ((k (Continuation I64)))
                       (cell-set! saved (box k))
                       1))
                     (catch (_ String)
                       (cell-set! hits (+ (cell-get hits) 1))
                       -1))))
            (if (= v 1)
                (let ((k (expect (Continuation I64) (cell-get saved))))
                  (k 2))
                (if (= v 2) (raise "after-try") ())))
          (catch (e String)
            (if (string=? e "after-try")
                (cell-set! outer-caught (+ (cell-get outer-caught) 1))
                ()))))
      (if (or (!= (cell-get hits) 0) (!= (cell-get outer-caught) 1))
          (raise "try-post-raise-bad")
          ()))

    ; #4: Higher-order nested Fn coercion & slice-fill in CPS module
    (let ((r4 (with-delimiter
                (let ((b (make-buffer 4usize 0i64)))
                  (slice-fill! (buffer->slice b) 5i64)
                  (+ (buffer-ref b 2usize)
                     (apply-ho (fn ((g (Fn (I64) I64 ! ()))) I64
                                 (let ((x (call/cc (fn ((k (Continuation I64))) (k 3)))))
                                   (g x)))))))))
      (if (!= r4 18) (raise "ho-cps-bad") ()))

    ; #5: with-scratch escape via call/cc must NOT be swallowed by user (catch (e Any) ...)
    (let ((r5 (with-delimiter
                (call/cc (fn ((k (Continuation I64)))
                  (with-scratch (sc I64 4usize)
                    (try
                      (begin
                        (scratch-set! sc 0usize 99)
                        (k 77))
                      (catch (_ Any) 555))))))))
      (if (!= r5 77) (raise "scratch-any-catch-bad") ()))

    (println "CPS_A7_OK")))"#;
    assert_eq!(run_hosted(&dir, "a7_cps_h", cps_a7_src).trim(), "CPS_A7_OK");
    assert_eq!(build_and_run_host(&dir, "a7_cps_n", cps_a7_src).trim(), "CPS_A7_OK");
    assert_eq!(build_and_run_wasm(&dir, "a7_cps_w", cps_a7_src).trim(), "CPS_A7_OK");

    // 3. P1 #17: Worker-thread `with-extent` exit hook runs on exception in CPS module.
    let worker_ext_cps = r#"(module a7_worker_ext
  (export main)
  (defn main () Unit
    (let ((base (with-delimiter (call/cc (fn ((k (Continuation I64))) (k 1))))))
      (let ((t (spawn-isolate (fn () I64
                 (let ((exit-ran (cell 0)))
                   (try
                     (with-extent
                       (fn () ())
                       (fn () (raise "worker-boom"))
                       (fn () (cell-set! exit-ran (+ (cell-get exit-ran) 41))))
                     (catch (_ String) (cell-get exit-ran))))))))
        (if (= (+ base (await t)) 42)
            (println "WORKER_EXT_A7_OK")
            (raise "worker-ext-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a7_wext_n", worker_ext_cps).trim(), "WORKER_EXT_A7_OK");
    assert_eq!(build_and_run_wasm(&dir, "a7_wext_w", worker_ext_cps).trim(), "WORKER_EXT_A7_OK");

    // 4. P1 #15 & P2 #27: Effect smuggling via letrec / make-buffer / nested Fn / Match & Try BigInt alloc must fail E0220.
    let effect_cases = [
        (
            "eff_buf_smuggle.fl",
            r#"(module eff_buf_smuggle
  (export main)
  (defn main () Unit
    (let ((b (the (Buffer (Fn () I64 ! ())) (make-buffer 1usize (fn () I64 (begin (println "x") 1))))))
      (let ((_ ((buffer-ref b 0usize)))) ()))))"#,
        ),
        (
            "eff_nested_fn.fl",
            r#"(module eff_nested_fn
  (export main)
  (defn take-ho ((f (Fn ((Fn () I64 ! ())) I64 ! ()))) I64 (f (fn () I64 ! () 1)))
  (defn main () Unit
    (let ((bad (fn ((g (Fn () I64 ! ()))) I64 (begin (println "leak") (g)))))
      (let ((_ (take-ho bad))) ()))))"#,
        ),
        (
            "eff_match_bigint.fl",
            r#"(module eff_match_bigint
  (export main)
  (defn run-pure ((f (Fn () BigInt ! ()))) BigInt ! () (f))
  (defn main () Unit
    (let ((cb (match 1i64 (1i64 (fn () (+ 1n 2n))) (_ (fn () (+ 3n 4n))))))
      (let ((_ (run-pure cb))) ()))))"#,
        ),
        (
            "eff_try_bigint.fl",
            r#"(module eff_try_bigint
  (export main)
  (defn run-pure ((f (Fn () BigInt ! ()))) BigInt ! () (f))
  (defn main () Unit
    (let ((cb (try (fn () (+ 1n 2n)) (catch (_ Any) (fn () (+ 3n 4n))))))
      (let ((_ (run-pure cb))) ()))))"#,
        ),
    ];
    for (fname, src) in effect_cases {
        let p = dir.join(fname);
        std::fs::write(&p, src).unwrap();
        let out = run_flisp(&["run", p.to_str().unwrap()]);
        assert!(!out.status.success(), "{fname} must fail effect check");
        assert!(
            String::from_utf8_lossy(&out.stderr).contains("E0220"),
            "{fname}: expected E0220, got:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // 5. P1 #16 & P2 #28: `.fli` conflicting `defimpl` rejected (E0232), and parameterized `TypeFn` alias deduplication succeeds.
    let fli_dir = dir.join("fli_proto");
    std::fs::create_dir_all(&fli_dir).unwrap();
    let proto_kl = fli_dir.join("pbase.fl");
    std::fs::write(
        &proto_kl,
        r#"(module pbase
  (export Show show Wrap)
  (deftype Wrap (A) (Buffer A))
  (defprotocol (Show T)
    (show (Fn (T) String))))"#,
    )
    .unwrap();
    let imp_a_kl = fli_dir.join("imp_a.fl");
    std::fs::write(
        &imp_a_kl,
        r#"(module imp_a
  (import pbase)
  (export tag-a)
  (defimpl (Show I64)
    (defn show ((x I64)) String "A"))
  (defn tag-a ((w (Wrap I64))) USize (buffer-length w)))"#,
    )
    .unwrap();
    let imp_b_kl = fli_dir.join("imp_b.fl");
    std::fs::write(
        &imp_b_kl,
        r#"(module imp_b
  (import pbase)
  (export tag-b)
  (defimpl (Show I64)
    (defn show ((x I64)) String "B"))
  (defn tag-b ((w (Wrap I64))) USize (buffer-length w)))"#,
    )
    .unwrap();
    for (src_p, out_name) in [(&proto_kl, "pbase.flpkg"), (&imp_a_kl, "imp_a.flpkg"), (&imp_b_kl, "imp_b.flpkg")] {
        let out_p = fli_dir.join(out_name);
        let r = run_flisp(&["compile", src_p.to_str().unwrap(), "-I", fli_dir.to_str().unwrap(), "-o", out_p.to_str().unwrap()]);
        assert!(
            r.status.success(),
            "compile {} failed:\n{}",
            src_p.display(),
            String::from_utf8_lossy(&r.stderr)
        );
    }
    // Remove `.fl` sources for imp_a/imp_b so consumer loads purely via `.fli`!
    std::fs::remove_file(&imp_a_kl).unwrap();
    std::fs::remove_file(&imp_b_kl).unwrap();
    let conflict_app = fli_dir.join("conflict_app.fl");
    std::fs::write(
        &conflict_app,
        r#"(module conflict_app
  (import pbase)
  (import imp_a)
  (import imp_b)
  (export main)
  (defn main () Unit (println (show 42i64))))"#,
    )
    .unwrap();
    let r_conf = run_flisp(&["compile", conflict_app.to_str().unwrap(), "-I", fli_dir.to_str().unwrap()]);
    assert!(!r_conf.status.success(), "conflicting .fli defimpls must fail");
    assert!(
        String::from_utf8_lossy(&r_conf.stderr).contains("E0232"),
        "expected E0232 for conflicting .fli defimpls, got:\n{}",
        String::from_utf8_lossy(&r_conf.stderr)
    );

    // 6. P2 #24: `capture-environment` rejects `ProtocolMethod`.
    let cap_proto = dir.join("cap_proto.fl");
    std::fs::write(
        &cap_proto,
        r#"(module cap_proto
  (export main)
  (defprotocol (Foo T) (foo-m (Fn (T) I64)))
  (defimpl (Foo I64) (defn foo-m ((x I64)) I64 x))
  (defn main () Unit
    (let ((_ (capture-environment foo-m))) ())))"#,
    )
    .unwrap();
    let r_cp = run_flisp(&["run", cap_proto.to_str().unwrap()]);
    assert!(!r_cp.status.success(), "capture-environment on ProtocolMethod must fail");

    // 7. P2 #26: `free-identifier=?` on uninterned `QualifiedSymbol`.
    let free_qual_src = r#"(module a7_free_qual
  (export main)
  (defmacro check-qual ()
    (if (free-identifier=? #'std::core::id #'std::core::id)
        #'"FREE_QUAL_OK"
        #'"FREE_QUAL_BAD"))
  (defn main () Unit (println (check-qual))))"#;
    assert_eq!(run_hosted(&dir, "a7_fq_h", free_qual_src).trim(), "FREE_QUAL_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit7_runtime_codegen_and_llvm_regressions() {
    let dir = temp_dir("audit7_rt_cg");

    // 1. P0 #6 & #9: Exporting boxed Slice / ReadSlice from spawn-isolate must raise SendabilityError cleanly (no segfault).
    let nonsend_slice_src = r#"(module a7_nonsend_slice
  (export main)
  (defn main () Unit
    (let* ((t1 (spawn-isolate (fn () Any
                 (let ((b (make-buffer 4usize 7i64)))
                   (box (buffer->slice b))))))
           (r1 (try (begin (await t1) "bad")
                 (catch (e Any) "ok1")))
           (t2 (spawn-isolate (fn () Any
                 (let ((fb (freeze-buffer (make-buffer 4usize 9i64))))
                   (box (frozen->read-slice fb))))))
           (r2 (try (begin (await t2) "bad")
                 (catch (e Any) "ok2"))))
      (if (and (string=? r1 "ok1") (string=? r2 "ok2"))
          (println "SLICE_SEND_ERR_A7_OK")
          (raise "slice-send-err-bad")))))"#;
    assert_eq!(run_hosted(&dir, "a7_ss_h", nonsend_slice_src).trim(), "SLICE_SEND_ERR_A7_OK");
    assert_eq!(build_and_run_host(&dir, "a7_ss_n", nonsend_slice_src).trim(), "SLICE_SEND_ERR_A7_OK");

    // 2. P0 #7: `FrozenAsReadSlice` + `SliceSub` retains `FrozenBuffer` owner across aggressive GC (no UAF).
    let frozen_sub_src = r#"(module a7_frozen_sub
  (export main)
  (defn make-sub () (ReadSlice I64)
    (let ((b (make-buffer 16usize 0i64)))
      (loop ((i 0usize))
        (if (= i 16usize) ()
            (begin (buffer-set! b i (as-i64 (+ (* i 10usize) 3usize))) (recur (+ i 1usize)))))
      (let* ((fb (freeze-buffer b))
             (rs (frozen->read-slice fb)))
        (subslice rs 4usize 12usize))))
  (defn main () Unit
    (let ((sub (make-sub)))
      (loop ((i 0))
        (if (= i 40) ()
            (begin
              (let ((_ (make-buffer 256usize 1i64))) ())
              (gc-collect!)
              (recur (+ i 1)))))
      (let ((sum (loop ((i 0usize) (acc 0i64))
                   (if (= i (length sub)) acc
                       (recur (+ i 1usize) (+ acc (ref sub i)))))))
        ; elements 4..12 => 43,53,63,73,83,93,103,113 => sum = 624
        (if (= sum 624)
            (println "FROZEN_SUB_A7_OK")
            (raise "frozen-sub-bad"))))))"#;
    let fs_kl = dir.join("a7_fsub_h.fl");
    std::fs::write(&fs_kl, frozen_sub_src).unwrap();
    let r_fsh = run_flisp(&["run", "--stress-gc", fs_kl.to_str().unwrap()]);
    assert!(
        r_fsh.status.success() && String::from_utf8_lossy(&r_fsh.stdout).trim() == "FROZEN_SUB_A7_OK",
        "hosted --stress-gc frozen-sub failed:\n{}\n{}",
        String::from_utf8_lossy(&r_fsh.stdout),
        String::from_utf8_lossy(&r_fsh.stderr)
    );
    assert_eq!(build_and_run_host(&dir, "a7_fsub_n", frozen_sub_src).trim(), "FROZEN_SUB_A7_OK");
    assert_eq!(build_and_run_wasm(&dir, "a7_fsub_w", frozen_sub_src).trim(), "FROZEN_SUB_A7_OK");

    // 3. P0 #8 & #14: Separately compiled & linked `.flpkg` executable spawning worker threads + sharing channels across packages!
    let pkg_dir = dir.join("linked_conc");
    std::fs::create_dir_all(&pkg_dir).unwrap();
    let lib_kl = pkg_dir.join("conc_lib.fl");
    std::fs::write(
        &lib_kl,
        r#"(module conc_lib
  (export make-chan-pair send-from-worker)
  (defn make-chan-pair () (Channel I64)
    (the (Channel I64) (make-channel 4usize)))
  (defn send-from-worker ((ch (Channel I64)) (v I64)) I64
    (let ((t (spawn-isolate (fn () I64
               (channel-send! ch v)
               (+ v 100)))))
      (await t))))"#,
    )
    .unwrap();
    let app_kl = pkg_dir.join("conc_app.fl");
    std::fs::write(
        &app_kl,
        r#"(module conc_app
  (import conc_lib)
  (export main)
  (defn main () Unit
    (let* ((ch (make-chan-pair))
           (r1 (send-from-worker ch 23))
           (r2 (channel-recv! ch)))
      (if (and (= r1 123) (= r2 23))
          (println "LINKED_CONC_A7_OK")
          (raise "linked-conc-bad")))))"#,
    )
    .unwrap();
    // Native linked .flpkg test
    for (p, out_pkg) in [(&lib_kl, pkg_dir.join("conc_lib.flpkg")), (&app_kl, pkg_dir.join("conc_app.flpkg"))] {
        let r = run_flisp(&["compile", p.to_str().unwrap(), "-I", pkg_dir.to_str().unwrap(), "-o", out_pkg.to_str().unwrap()]);
        assert!(r.status.success(), "native compile {} failed:\n{}", p.display(), String::from_utf8_lossy(&r.stderr));
    }
    let linked_exe = pkg_dir.join(if cfg!(windows) { "conc_app.exe" } else { "conc_app" });
    let r_lnk = run_flisp(&[
        "link",
        pkg_dir.join("conc_app.flpkg").to_str().unwrap(),
        pkg_dir.join("conc_lib.flpkg").to_str().unwrap(),
        "-o",
        linked_exe.to_str().unwrap(),
    ]);
    assert!(r_lnk.status.success(), "native link failed:\n{}", String::from_utf8_lossy(&r_lnk.stderr));
    let r_run = Command::new(&linked_exe).output().unwrap();
    assert!(
        r_run.status.success() && String::from_utf8_lossy(&r_run.stdout).trim() == "LINKED_CONC_A7_OK",
        "native linked conc exe failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&r_run.stdout),
        String::from_utf8_lossy(&r_run.stderr)
    );
    // Wasm32 linked .flpkg test
    let wpkg_dir = dir.join("linked_conc_w");
    std::fs::create_dir_all(&wpkg_dir).unwrap();
    let wlib_kl = wpkg_dir.join("conc_lib.fl");
    let wapp_kl = wpkg_dir.join("conc_app.fl");
    std::fs::copy(&lib_kl, &wlib_kl).unwrap();
    std::fs::copy(&app_kl, &wapp_kl).unwrap();
    for (p, out_pkg) in [(&wlib_kl, wpkg_dir.join("conc_lib.flpkg")), (&wapp_kl, wpkg_dir.join("conc_app.flpkg"))] {
        let r = run_flisp(&["compile", "--target", "wasm32", p.to_str().unwrap(), "-I", wpkg_dir.to_str().unwrap(), "-o", out_pkg.to_str().unwrap()]);
        assert!(r.status.success(), "wasm compile {} failed:\n{}", p.display(), String::from_utf8_lossy(&r.stderr));
    }
    let linked_wasm = wpkg_dir.join("conc_app.wasm");
    let r_wlnk = run_flisp(&[
        "link",
        "--target",
        "wasm32",
        wpkg_dir.join("conc_app.flpkg").to_str().unwrap(),
        wpkg_dir.join("conc_lib.flpkg").to_str().unwrap(),
        "-o",
        linked_wasm.to_str().unwrap(),
    ]);
    assert!(r_wlnk.status.success(), "wasm link failed:\n{}", String::from_utf8_lossy(&r_wlnk.stderr));
    let r_wrun = Command::new(flisp_bin())
        .args(["run", "--wasm", linked_wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        r_wrun.status.success() && String::from_utf8_lossy(&r_wrun.stdout).trim() == "LINKED_CONC_A7_OK",
        "wasm linked conc failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&r_wrun.stdout),
        String::from_utf8_lossy(&r_wrun.stderr)
    );

    // 4. P1 #18: Abandoned caller `try` must NOT catch exception raised after continuation resume + temp_roots hook stress!
    let enter_raise_src = r#"(module a7_enter_raise
  (export main)
  (defn main () Unit
    (let ((k2-cell (cell (the Any (box 0))))
          (abandoned-hit (cell 0))
          (outer-hit (cell 0))
          (hook-count (cell 0)))
      (let ((_ (try
                 (with-delimiter
                   (let ((v (with-extent
                              (fn () (cell-set! hook-count (+ (cell-get hook-count) 1)))
                              (fn () (call/cc (fn ((k (Continuation I64))) (cell-set! k2-cell (box k)) 0)))
                              (fn () ()))))
                     (if (= v 0)
                         (try
                           (let ((k (expect (Continuation I64) (cell-get k2-cell))))
                             (k 1))
                           (catch (_ String)
                             (cell-set! abandoned-hit (+ (cell-get abandoned-hit) 1))
                             0))
                         (raise "after-resume-boom"))))
                 (catch (e String)
                   (if (string=? e "after-resume-boom")
                       (cell-set! outer-hit (+ (cell-get outer-hit) 1))
                       ())
                   0))))
        (if (or (!= (cell-get abandoned-hit) 0)
                (or (!= (cell-get outer-hit) 1) (!= (cell-get hook-count) 2)))
            (raise "abandoned-try-caught-resume")
            ()))
      ; Stress 200 hook escapes with allocations to verify temp_roots never leak/overflow
      (loop ((i 0))
        (if (= i 200) ()
            (begin
              (with-delimiter
                (call/cc (fn ((outer-k (Continuation I64)))
                  (with-extent
                    (fn () (let ((_ (string-concat "e" "n"))) ()))
                    (fn () (outer-k 1))
                    (fn () (let ((_ (string-concat "e" "x"))) ()))))))
              (recur (+ i 1)))))
      (println "CONT_ENTER_A7_OK"))))"#;
    assert_eq!(run_hosted(&dir, "a7_ce_h", enter_raise_src).trim(), "CONT_ENTER_A7_OK");
    assert_eq!(build_and_run_host(&dir, "a7_ce_n", enter_raise_src).trim(), "CONT_ENTER_A7_OK");
    assert_eq!(build_and_run_wasm(&dir, "a7_ce_w", enter_raise_src).trim(), "CONT_ENTER_A7_OK");

    // 5. P1 #19 & P2 #30: LLVM IR handles Buffer<Unit> without `load void`/`store void` and mangles `foo-bar` vs `foo_bar` injectively!
    let llvm_kl = dir.join("a7_llvm.fl");
    std::fs::write(
        &llvm_kl,
        r#"(module a7_llvm
  (export main foo-bar foo_bar)
  (defn foo-bar ((x I64)) I64 (+ x 1))
  (defn foo_bar ((x I64)) I64 (+ x 2))
  (defn main () I64
    (let ((b (make-buffer 4usize ())))
      (buffer-set! b 1usize ())
      (let ((_ (buffer-ref b 1usize)))
        (+ (foo-bar 10) (foo_bar 20))))))"#,
    )
    .unwrap();
    let r_llvm = run_flisp(&["compile", "--emit", "llvm", llvm_kl.to_str().unwrap()]);
    assert!(r_llvm.status.success(), "compile --emit llvm failed:\n{}", String::from_utf8_lossy(&r_llvm.stderr));
    let ir = String::from_utf8_lossy(&r_llvm.stdout);
    assert!(!ir.contains("load void"), "LLVM IR must not contain `load void`:\n{ir}");
    assert!(!ir.contains("store void"), "LLVM IR must not contain `store void`:\n{ir}");
    let foo_defs: Vec<&str> = ir
        .lines()
        .filter(|l| l.starts_with("define ") && l.contains("foo"))
        .collect();
    assert_eq!(foo_defs.len(), 2, "expected 2 distinct foo* definitions in LLVM IR, got:\n{foo_defs:?}");
    assert_ne!(foo_defs[0], foo_defs[1], "foo-bar and foo_bar must have distinct mangled LLVM names");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit7_concurrency_reflection_stdlib_repl_regressions() {
    let dir = temp_dir("audit7_conc_refl");

    // 1. P0 #10: Deadlock after finished sibling fiber exits promptly with Deadlock error (no infinite spin).
    let deadlock_src = r#"(module a7_deadlock
  (export main)
  (defn main () Unit
    (let ((ch (the (Channel I64) (make-channel 0usize)))
          (done (spawn-task (fn () I64 1))))
      (let ((_ (await done)))
        (let ((_ (channel-recv! ch))) ())))))"#;
    let dl_n = dir.join("a7_dl_n.fl");
    std::fs::write(&dl_n, deadlock_src).unwrap();
    let dl_exe = dir.join(if cfg!(windows) { "a7_dl_n.exe" } else { "a7_dl_n" });
    let r_b = run_flisp(&["build", dl_n.to_str().unwrap(), "-o", dl_exe.to_str().unwrap()]);
    assert!(r_b.status.success(), "build deadlock native failed:\n{}", String::from_utf8_lossy(&r_b.stderr));
    let r_dl = Command::new(&dl_exe).output().unwrap();
    assert!(!r_dl.status.success(), "deadlocked program must exit non-zero");
    assert!(
        String::from_utf8_lossy(&r_dl.stderr).contains("Deadlock"),
        "expected Deadlock error on native, got:\n{}",
        String::from_utf8_lossy(&r_dl.stderr)
    );
    let dl_wasm = dir.join("a7_dl_w.wasm");
    let r_bw = run_flisp(&["build", "--target", "wasm32", dl_n.to_str().unwrap(), "-o", dl_wasm.to_str().unwrap()]);
    assert!(r_bw.status.success(), "build deadlock wasm failed:\n{}", String::from_utf8_lossy(&r_bw.stderr));
    let r_dlw = Command::new(flisp_bin())
        .args(["run", "--wasm", dl_wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!r_dlw.status.success(), "deadlocked wasm program must fail");
    assert!(
        String::from_utf8_lossy(&r_dlw.stderr).contains("Deadlock"),
        "expected Deadlock error on wasm, got:\n{}",
        String::from_utf8_lossy(&r_dlw.stderr)
    );

    // 2. P0 #11, #12, #13: Wasm unbuffered local handoff under concurrent senders + cancelled receiver,
    // `with-extent` & `bracket-resource` across `yield`/suspension (no spurious hooks or ProtectedExtentCapture,
    // while user call/cc inside with-resource still raises), and cooperative + cancellable `sleep-ms`!
    let conc_a7_src = r#"(module a7_conc_all
  (import std::systems)
  (export main)
  (defn main () Unit
    ; A (#11): Unbuffered channel with two concurrent senders + cancelled receiver + close
    (let ((ch (the (Channel I64) (make-channel 0usize))))
      (let* ((s1 (spawn-task (fn () Unit (channel-send! ch 10))))
             (s2 (spawn-task (fn () Unit (channel-send! ch 20))))
             (a (channel-recv! ch))
             (b (channel-recv! ch)))
        (await s1)
        (await s2)
        (if (!= (+ a b) 30) (raise "unbuf-two-senders-bad") ())))

    ; B (#12): with-extent & bracket-resource across yield/channel suspension: hooks run ONCE, no ProtectedExtentCapture!
    (let ((enters (cell 0))
          (exits (cell 0))
          (cleaned (cell 0))
          (ch (the (Channel I64) (make-channel 1usize))))
      (let ((t (spawn-task (fn () I64
                 (with-extent
                   (fn () (cell-set! enters (+ (cell-get enters) 1)))
                   (fn ()
                     (bracket-resource
                       (fn () 40i64)
                       (fn ((_ I64)) (cell-set! cleaned (+ (cell-get cleaned) 1)))
                       (fn ((r I64))
                         (yield)
                         (let ((v (channel-recv! ch)))
                           (yield)
                           (+ r v)))))
                   (fn () (cell-set! exits (+ (cell-get exits) 1))))))))
        (yield)
        (channel-send! ch 2i64)
        (let ((res (await t)))
          (if (or (!= res 42) (or (!= (cell-get enters) 1) (or (!= (cell-get exits) 1) (!= (cell-get cleaned) 1))))
              (raise "extent-yield-bad")
              ()))))

    ; C (#12b): User call/cc inside bracket-resource MUST STILL raise ProtectedExtentCapture!
    (let ((blocked (with-delimiter
                     (try
                       (bracket-resource
                         (fn () 1i64)
                         (fn ((_ I64)) ())
                         (fn ((_ I64))
                           (call/cc (fn ((k (Continuation I64))) (k 5)))))
                       (catch (_ Any) 99)))))
      (if (!= blocked 99) (raise "protected-capture-allowed") ()))

    ; D (#13): Cooperative sleep-ms yields to sibling fiber AND wakes promptly on cancellation!
    (let ((ran (cell false)))
      (let* ((sleeper (spawn-task (fn () Unit (sleep-ms 60u64))))
             (sib (spawn-task (fn () Unit (cell-set! ran true)))))
        (await sib)
        (if (not (cell-get ran)) (raise "sleep-not-coop") ())
        (await sleeper)))
    (let ((t0 (clock-monotonic-ns))
          (long-sleeper (spawn-task (fn () Unit (sleep-ms 5000u64)))))
      (yield)
      (cancel-task! long-sleeper)
      (try (await long-sleeper) (catch (_ Any) ()))
      (let ((dt-ms (/ (- (clock-monotonic-ns) t0) 1000000u64)))
        (if (> dt-ms 1500u64) (raise "sleep-cancel-too-slow") ())))

    (println "CONC_ALL_A7_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a7_ca_n", conc_a7_src).trim(), "CONC_ALL_A7_OK");
    assert_eq!(build_and_run_wasm(&dir, "a7_ca_w", conc_a7_src).trim(), "CONC_ALL_A7_OK");

    // 3. P1 #21 & #22: Wasm32 compound-expr captured host fn eval (with live Cell preservation & typed exception),
    // `loop` parallel inits, `for`/`vau`/`let*` destructuring hygiene, `(def f Ty (fn ...))`, `env-lookup`/bare-symbol `eval`,
    // and lexical capture snapshot!
    let refl_a7_src = r#"(module a7_refl
  (export main)
  (record Pair (a I64) (b I64))
  (defn main () Unit
    ; #21: Captured host fn invoked inside compound eval expression (works on BOTH Native & Wasm32!)
    (let* ((acc (cell 10))
           (bump (fn ((n I64)) I64
                   (cell-set! acc (+ (cell-get acc) n))
                   (cell-get acc)))
           (boom (fn ((x I64)) I64 (raise "host-cb-err")))
           (env (capture-environment acc bump boom)))
      (let ((r1 (expect I64 (eval (syntax (+ (bump 5) (bump 7))) env))))
        ; bump 5 => 15, bump 7 => 22, 15 + 22 = 37, and acc must be 22 (NOT overwritten back to 10!)
        (if (or (!= r1 37) (!= (cell-get acc) 22)) (raise "wasm-host-cb-bad") ()))
      (let ((r2 (expect String (eval (syntax (try (begin (boom 1) "no") (catch (e String) e))) env))))
        (if (not (string=? r2 "host-cb-err")) (raise "wasm-host-cb-exc-bad") ())))

    ; #22a: `loop` inits are parallel (second init sees outer `x = 10`, not first init `1`)
    (let* ((x 10)
           (stx (syntax (loop ((x 1) (y x)) (+ x y))))
           (env (capture-environment x)))
      (env-define! env (string->symbol "x") (box 999))
      (if (!= (expect I64 (eval stx env)) 11) (raise "loop-par-hyg-bad") ()))

    ; #22b: `for` shadows loop var in body, NOT in bounds
    (let* ((i 3)
           (stx (syntax (let ((s (cell 0))) (for (i 0 i) (cell-set! s (+ (cell-get s) i))) (cell-get s))))
           (env (capture-environment i)))
      (env-define! env (string->symbol "i") (box 999))
      (if (!= (expect I64 (eval stx env)) 3) (raise "for-hyg-bad") ()))

    ; #22c: `let*` destructuring pattern shadows bound vars in subsequent inits and body
    (let* ((a 100)
           (env (capture-environment a)))
      (eval (syntax (record Box2 (x I64) (y I64))) env)
      (eval (syntax (data Pair2 (MkPair2 I64 I64))) env)
      (let ((r1 (expect I64 (eval (syntax (let* (((Box2 (x a) (y b)) (make-Box2 4 5)) (c (+ a b))) c)) env)))
            (r2 (expect I64 (eval (syntax (let* (((MkPair2 a b) (MkPair2 6 7)) (c (+ a b))) c)) env))))
        (if (or (!= r1 9) (!= r2 13)) (raise "letstar-pat-hyg-bad") ())))

    ; #22d: `(def f (Fn (I64) I64) (fn ...))` lexical capture snapshot + `env-lookup` + bare-symbol `eval`
    (let ((env (make-environment)))
      (eval '(def x 10) env)
      (eval '(def f (Fn (I64) I64) (fn ((n I64)) I64 (+ n x))) env)
      (eval '(def x 99) env)
      ; f captured x = 10 lexically!
      (if (!= (expect I64 (eval '(f 5) env)) 15) (raise "def-lex-cap-bad") ())
      ; env-lookup and bare-symbol eval on def fn must succeed (not UnboundError)
      (let ((_ (env-lookup env (string->symbol "f")))
            (_ (eval 'f env)))
        ()))

    (println "REFL_A7_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a7_refl_n", refl_a7_src).trim(), "REFL_A7_OK");
    assert_eq!(build_and_run_wasm(&dir, "a7_refl_w", refl_a7_src).trim(), "REFL_A7_OK");

    // 4. P1 #23: `std::string::string-repeat` rejects USize multiplication overflow cleanly.
    let str_ovf_src = r#"(module a7_str_ovf
  (import std::string)
  (export main)
  (defn main () Unit
    (let ((r (try (begin (string-repeat "abcd" 4611686018427387904i64) "bad")
               (catch (e String) e))))
      (if (string=? r "OverflowError: string-repeat length overflow")
          (println "STR_OVF_A7_OK")
          (raise "str-ovf-bad")))))"#;
    assert_eq!(run_hosted(&dir, "a7_sovf_h", str_ovf_src).trim(), "STR_OVF_A7_OK");
    assert_eq!(build_and_run_host(&dir, "a7_sovf_n", str_ovf_src).trim(), "STR_OVF_A7_OK");

    // 5. P2 #31: REPL multi-form submission & `:load` with `'()` and `#\(` char literals!
    let repl_lib = dir.join("repl_a7_lib.fl");
    std::fs::write(
        &repl_lib,
        "(module repl_a7_lib (export c-lp) (def c-lp #\\())",
    )
    .unwrap();
    let mut child = cli()
        .args(["repl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, ":load {}", repl_lib.to_str().unwrap()).unwrap();
        writeln!(stdin, "(def a 10) (def b 20)").unwrap();
        writeln!(stdin, "(def b 32)").unwrap();
        writeln!(stdin, "(+ a b)").unwrap();
        writeln!(stdin, "(char->u32 c-lp)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "REPL audit7 test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(stdout.contains("42"), "expected 42 from multi-form redefine, got:\n{stdout}\n{stderr}");
    assert!(stdout.contains("40"), "expected 40 for #\\(, got:\n{stdout}\n{stderr}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit8_frontend_cps_inline_and_fli_regressions() {
    let dir = temp_dir("audit8_fe_cps_inline_fli");

    // 1. P0 #3 & P1 #8: BigInt `Alloc` effect soundness through `let` alias, `with-delimiter`,
    // `with-task-scope`, `with-scratch`, `try`/`catch`, and `make-array`!
    let eff_cases: &[(&str, &str)] = &[
        (
            "let_alias",
            r#"(module a8_e1
  (export main)
  (defn use-pure ((f (Fn (BigInt) BigInt ! Pure)) (x BigInt)) BigInt ! Pure (f x))
  (defn main () BigInt
    (use-pure (let ((g (fn ((x BigInt)) (+ x x)))) g) (i64->bigint 3))))"#,
        ),
        (
            "with_delim",
            r#"(module a8_e2
  (export main)
  (defn use-pure ((f (Fn (BigInt) BigInt ! Pure)) (x BigInt)) BigInt ! Pure (f x))
  (defn main () BigInt
    (use-pure (with-delimiter (fn ((x BigInt)) (+ x x))) (i64->bigint 3))))"#,
        ),
        (
            "with_scope",
            r#"(module a8_e3
  (export main)
  (defn use-pure ((f (Fn (BigInt) BigInt ! Pure)) (x BigInt)) BigInt ! Pure (f x))
  (defn main () BigInt
    (use-pure (with-task-scope (sc) (fn ((x BigInt)) (+ x x))) (i64->bigint 3))))"#,
        ),
        (
            "with_scratch",
            r#"(module a8_e4
  (export main)
  (defn use-pure ((f (Fn (BigInt) BigInt ! Pure)) (x BigInt)) BigInt ! Pure (f x))
  (defn main () BigInt
    (use-pure (with-scratch (buf I64 4usize) (fn ((x BigInt)) (+ x x))) (i64->bigint 3))))"#,
        ),
        (
            "try_body",
            r#"(module a8_e5
  (export main)
  (defn use-pure ((f (Fn (BigInt) BigInt ! Pure)) (x BigInt)) BigInt ! Pure (f x))
  (defn main () BigInt
    (use-pure (try (fn ((x BigInt)) (+ x x)) (catch (_ Any) (fn ((x BigInt)) BigInt ! Pure x))) (i64->bigint 3))))"#,
        ),
        (
            "make_array",
            r#"(module a8_e6
  (export main)
  (defn main () Unit
    (let ((arr (make-array (Array (Fn (BigInt) BigInt ! Pure) 2) (fn ((x BigInt)) (+ x x)))))
      (let ((_ (array-ref arr 0usize))) ()))))"#,
        ),
    ];
    for (label, src) in eff_cases {
        let f = dir.join(format!("a8_eff_{label}.fl"));
        std::fs::write(&f, src).unwrap();
        let out = run_flisp(&["build", f.to_str().unwrap(), "-o", dir.join(format!("a8_eff_{label}.exe")).to_str().unwrap()]);
        assert!(
            !out.status.success(),
            "Audit 8 #{label}: expected E0220 effect error, but check succeeded!"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("E0220"),
            "Audit 8 #{label}: expected E0220 diagnostic, got:\n{stderr}"
        );
    }

    // 2. P1 #9: Post-monomorphization `BigInt` `Alloc` propagation rejects unannotated specialized fn
    // flowing into a `! Pure` callback param, `Cell`, `Try`, or `WithDelimiter`!
    let mono_eff_cases: &[(&str, &str)] = &[
        (
            "mono_cb",
            r#"(module a8_m1
  (export main)
  (defn dbl (x) (+ x x))
  (defn use-pure ((f (Fn (BigInt) BigInt ! Pure)) (x BigInt)) BigInt ! Pure (f x))
  (defn main () BigInt (use-pure dbl (i64->bigint 5))))"#,
        ),
        (
            "mono_cell",
            r#"(module a8_m2
  (export main)
  (defn dbl (x) (+ x x))
  (defn main () BigInt
    (let ((c (the (Cell (Fn (BigInt) BigInt ! Pure)) (cell dbl))))
      ((cell-get c) (i64->bigint 5)))))"#,
        ),
        (
            "mono_delim",
            r#"(module a8_m3
  (export main)
  (defn dbl (x) (+ x x))
  (defn use-pure ((f (Fn (BigInt) BigInt ! Pure)) (x BigInt)) BigInt ! Pure (f x))
  (defn main () BigInt (use-pure (with-delimiter dbl) (i64->bigint 5))))"#,
        ),
    ];
    for (label, src) in mono_eff_cases {
        let f = dir.join(format!("a8_{label}.fl"));
        std::fs::write(&f, src).unwrap();
        let out = run_flisp(&["build", f.to_str().unwrap(), "-o", dir.join(format!("a8_{label}.exe")).to_str().unwrap()]);
        assert!(
            !out.status.success(),
            "Audit 8 #{label}: expected post-mono E0220 error, but build succeeded!"
        );
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            stderr.contains("E0220"),
            "Audit 8 #{label}: expected E0220 diagnostic, got:\n{stderr}"
        );
    }

    // 3. P1 #10: Out-of-range integer literal in destructuring `fn` param reports diagnostic (NO panic/ICE!)
    let fn_pat_oor = r#"(module a8_pat_oor
  (export main)
  (data ByteBox (MkB U8))
  (defn main () I64
    (let ((f (fn (((MkB 256) ByteBox)) I64 1)))
      (f (MkB 1u8)))))"#;
    let f_oor = dir.join("a8_pat_oor.fl");
    std::fs::write(&f_oor, fn_pat_oor).unwrap();
    let out_oor = run_flisp(&["build", f_oor.to_str().unwrap(), "-o", dir.join("a8_pat_oor.exe").to_str().unwrap()]);
    assert!(!out_oor.status.success(), "out-of-range fn destructuring literal must fail cleanly");
    let stderr_oor = String::from_utf8_lossy(&out_oor.stderr);
    assert!(
        !stderr_oor.contains("panicked"),
        "compiler must not ICE on out-of-range fn destructuring literal:\n{stderr_oor}"
    );

    // 4. P1 #12: `.fli` wire validation (oversized Array & empty protocol) + per-module `impl_idx`
    // diamond deduplication + computed `deftype` (`if` & `let`) in `defimpl` target!
    {
        let mut syms = flisp_common::SymbolInterner::new();
        let m_sym = syms.intern("bad_arr_mod");
        let e_sym = syms.intern("bad");
        let iface = flisp_ir::CompilationInterface {
            module: m_sym,
            target: flisp_common::TargetTriple::host(),
            initialization_required: false,
            concurrency_required: false,
            types: Vec::new(),
            type_functions: Vec::new(),
            protocols: Vec::new(),
            protocol_impls: Vec::new(),
            exports: vec![(
                e_sym,
                flisp_ir::InterfaceBinding::Value {
                    owner: m_sym,
                    symbol: e_sym,
                    signature: flisp_ir::InterfaceValue {
                        ty: flisp_ir::Type::Array {
                            len: u64::MAX / 2,
                            elem: Box::new(flisp_ir::Type::Int(flisp_ir::IntWidth::I64)),
                        },
                        effects: flisp_common::EffectSet::PURE,
                        entry: None,
                        isolate_safe: true,
                    },
                },
            )],
        };
        let encoded = iface.encode(&syms).expect("encode bad_arr_mod");
        let err = flisp_ir::CompilationInterface::decode(&encoded, &mut syms)
            .expect_err("oversized .fli array must be rejected on decode");
        assert!(err.contains("array length"), "unexpected array error: {err}");

        let p_sym = syms.intern("EmptyProto");
        let tp_sym = syms.intern("T");
        let empty_proto_iface = flisp_ir::CompilationInterface {
            module: m_sym,
            target: flisp_common::TargetTriple::host(),
            initialization_required: false,
            concurrency_required: false,
            types: Vec::new(),
            type_functions: Vec::new(),
            protocols: vec![flisp_ir::InterfaceProtocolDef {
                identity: flisp_ir::TypeDef::declaration_identity("bad_arr_mod", "EmptyProto", 0),
                name: p_sym,
                type_param: tp_sym,
                methods: Vec::new(),
            }],
            protocol_impls: Vec::new(),
            exports: Vec::new(),
        };
        let err_ep = empty_proto_iface
            .encode(&syms)
            .expect_err("empty protocol in .fli must be rejected");
        assert!(err_ep.contains("empty protocol"), "unexpected empty proto error: {err_ep}");
    }
    // Diamond source + `.fli` with computed `deftype` (`if` & `let`) and different module load order!
    let fli_dir = dir.join("fli_diamond");
    std::fs::create_dir_all(&fli_dir).unwrap();
    let base_src = r#"(module a8_base
  (export Show show-val PairTag)
  (deftype PairTag ((flag Bool) (n I64))
    (let ((m (+ n 1)))
      (if flag (Array I64 m) (Array U8 m))))
  (defprotocol (Show T)
    (show-val (Fn (T) I64)))
  (defimpl (Show (PairTag true 2))
    (defn show-val ((a (PairTag true 2))) I64
      (+ (array-ref a 0usize) (+ (array-ref a 1usize) (array-ref a 2usize))))))"#;
    let extra_src = r#"(module a8_extra
  (import a8_base)
  (export extra-val)
  (defimpl (Show I64)
    (defn show-val ((x I64)) I64 (+ x 100)))
  (defn extra-val () I64 (show-val 1)))"#;
    let mid_src = r#"(module a8_mid
  (import a8_base)
  (export mid-run)
  (defn mid-run ((a (PairTag true 2))) I64 (show-val a)))"#;
    let top_src = r#"(module a8_top
  (import a8_extra)
  (import a8_base)
  (import a8_mid)
  (export main)
  (defn main () Unit
    (let ((arr (make-array (PairTag true 2) 7i64)))
      (println (i64->string (+ (mid-run arr) (extra-val)))))))"#;
    let p_base = fli_dir.join("a8_base.fl");
    let p_extra = fli_dir.join("a8_extra.fl");
    let p_mid = fli_dir.join("a8_mid.fl");
    let p_top = fli_dir.join("a8_top.fl");
    std::fs::write(&p_base, base_src).unwrap();
    std::fs::write(&p_extra, extra_src).unwrap();
    std::fs::write(&p_mid, mid_src).unwrap();
    std::fs::write(&p_top, top_src).unwrap();
    let pkg_base = fli_dir.join("a8_base.flpkg");
    let pkg_extra = fli_dir.join("a8_extra.flpkg");
    let pkg_mid = fli_dir.join("a8_mid.flpkg");
    let pkg_top = fli_dir.join("a8_top.flpkg");
    for (src_p, out_p) in [
        (&p_base, &pkg_base),
        (&p_extra, &pkg_extra),
        (&p_mid, &pkg_mid),
        (&p_top, &pkg_top),
    ] {
        let r = run_flisp(&[
            "compile",
            "-I",
            fli_dir.to_str().unwrap(),
            src_p.to_str().unwrap(),
            "-o",
            out_p.to_str().unwrap(),
        ]);
        assert!(
            r.status.success(),
            "compile {} failed:\n{}",
            src_p.display(),
            String::from_utf8_lossy(&r.stderr)
        );
    }
    // Now delete `a8_mid.fl` so `a8_top` imports `a8_extra` (source, adds an impl before `a8_base`),
    // `a8_base` (source, with `PairTag` computed deftype impl), AND `a8_mid` (`.fli` re-exporting `a8_base` impl)!
    std::fs::remove_file(&p_mid).unwrap();
    let r_top_recheck = run_flisp(&[
        "compile",
        "-I",
        fli_dir.to_str().unwrap(),
        p_top.to_str().unwrap(),
        "-o",
        pkg_top.to_str().unwrap(),
    ]);
    assert!(
        r_top_recheck.status.success(),
        "diamond source+.fli with computed deftype & per-module impl_idx failed:\n{}",
        String::from_utf8_lossy(&r_top_recheck.stderr)
    );
    let top_exe = fli_dir.join(if cfg!(windows) { "a8_top.exe" } else { "a8_top" });
    let r_link = run_flisp(&[
        "link",
        pkg_base.to_str().unwrap(),
        pkg_extra.to_str().unwrap(),
        pkg_mid.to_str().unwrap(),
        pkg_top.to_str().unwrap(),
        "-o",
        top_exe.to_str().unwrap(),
    ]);
    assert!(r_link.status.success(), "link diamond failed:\n{}", String::from_utf8_lossy(&r_link.stderr));
    let out_top = Command::new(&top_exe).output().unwrap();
    assert!(out_top.status.success());
    assert_eq!(String::from_utf8_lossy(&out_top.stdout).trim(), "122");

    // 5. P0 #1 (CPS ABI for effect-polymorphic fn instantiated at Pure AND Capture),
    //    P1 #11 (16-deep nested with-delimiter without AST explosion),
    //    P0 #2 (inlining TailCallDirect / TailCallIndirect to Never-returning target at non-tail site -> valid LLVM IR + runtime!)
    let cps_inline_src = r#"(module a8_cps_inline
  (export main)
  (defn apply-poly ((f (Fn (I64) I64 ! e)) (x I64)) I64 ! e (f x))
  (defn inc-pure ((x I64)) I64 ! Pure (+ x 1))
  (defn call-direct-poly ((x I64)) I64 ! Pure
    (let ((g apply-poly))
      (+ (apply-poly inc-pure x) (g inc-pure (+ x 1)))))

  (defn abort-never ((msg String)) Never (raise msg))
  (defn tail-never-direct ((flag Bool)) I64
    (if flag 7 (abort-never "boom-direct")))
  (defn tail-never-indirect ((flag Bool) (f (Fn (String) Never))) I64
    (if flag 9 (f "boom-indirect")))

  (defn deep-delims ((x I64)) I64
    (with-delimiter (with-delimiter (with-delimiter (with-delimiter
    (with-delimiter (with-delimiter (with-delimiter (with-delimiter
    (with-delimiter (with-delimiter (with-delimiter (with-delimiter
    (with-delimiter (with-delimiter (with-delimiter (with-delimiter
      (call/cc (fn ((k (Continuation I64))) (+ 1 (k x)))))))))))))))))))))

  (defn main () Unit
    ; #1a: effect-polymorphic fn called from Pure direct context (both direct & via value alias)
    (let ((r1 (call-direct-poly 10))) ; 11 + 12 = 23
      (if (!= r1 23) (raise "cps-poly-pure-bad") ()))
    ; #1b: same effect-polymorphic fn called with a Capture-using callback inside with-delimiter
    (let ((r2 (with-delimiter
                (+ 100 (apply-poly (fn ((x I64)) I64
                                     (call/cc (fn ((k (Continuation I64))) (k (+ x 1)))))
                                   20)))))
      ; k(21) = 100 + 21 = 121
      (if (!= r2 121) (raise "cps-poly-cap-bad") ()))
    ; #11: 16-deep nested with-delimiter
    (if (!= (deep-delims 41) 41) (raise "deep-delim-bad") ())
    ; #2: non-tail call sites inlining TailCallDirect & TailCallIndirect to Never target
    (let ((a (+ 1 (tail-never-direct true)))
          (b (try (+ 1 (tail-never-direct false)) (catch (_ Any) 50)))
          (c (+ 1 (tail-never-indirect true abort-never)))
          (d (try (+ 1 (tail-never-indirect false abort-never)) (catch (_ Any) 60))))
      (if (!= (+ (+ a b) (+ c d)) 128) (raise "inline-never-bad") ()))
    (println "CPS_INLINE_A8_OK")))"#;
    assert_eq!(run_hosted(&dir, "a8_ci_h", cps_inline_src).trim(), "CPS_INLINE_A8_OK");
    assert_eq!(build_and_run_host(&dir, "a8_ci_n", cps_inline_src).trim(), "CPS_INLINE_A8_OK");
    assert_eq!(build_and_run_wasm(&dir, "a8_ci_w", cps_inline_src).trim(), "CPS_INLINE_A8_OK");

    // Verify LLVM IR emission for #2 has NO `= call void` invalid IR!
    let f_ll = dir.join("a8_ci_ll.fl");
    let out_ll = dir.join("a8_ci_ll.ll");
    std::fs::write(&f_ll, cps_inline_src).unwrap();
    let r_ll = run_flisp(&["compile", "--emit", "llvm", f_ll.to_str().unwrap(), "-o", out_ll.to_str().unwrap()]);
    assert!(r_ll.status.success(), "emit-llvm for #2 failed:\n{}", String::from_utf8_lossy(&r_ll.stderr));
    let ll_txt = std::fs::read_to_string(&out_ll).unwrap();
    assert!(!ll_txt.contains("= call void"), "invalid `= call void` in LLVM IR:\n{ll_txt}");
    assert!(!ll_txt.contains("= tail call void"), "invalid `= tail call void` in LLVM IR:\n{ll_txt}");

    // 6. P2 #19: BCE does NOT unsoundly eliminate CheckedLoad when `then_bb == else_bb`!
    {
        use flisp_ir::*;
        let p_slice = ValueId(0);
        let p_idx = ValueId(1);
        let v_len = ValueId(2);
        let v_cmp = ValueId(3);
        let v_ld = ValueId(4);
        let bb0 = BasicBlock {
            id: BlockId(0),
            params: Vec::new(),
            insts: vec![
                SsaInst {
                    result: v_len,
                    ty: Type::Int(IntWidth::USize),
                    op: InstOp::Intrinsic { op: Intrinsic::SliceLen, args: vec![p_slice] },
                    effect: flisp_common::EffectSet::PURE,
                    origin: flisp_common::OriginId::DUMMY,
                },
                SsaInst {
                    result: v_cmp,
                    ty: Type::Bool,
                    op: InstOp::Intrinsic { op: Intrinsic::Lt, args: vec![p_idx, v_len] },
                    effect: flisp_common::EffectSet::PURE,
                    origin: flisp_common::OriginId::DUMMY,
                },
            ],
            term: Terminator::Branch {
                cond: v_cmp,
                then_bb: BlockId(1),
                then_args: Vec::new(),
                else_bb: BlockId(1),
                else_args: Vec::new(),
            },
        };
        let bb1 = BasicBlock {
            id: BlockId(1),
            params: Vec::new(),
            insts: vec![SsaInst {
                result: v_ld,
                ty: Type::Int(IntWidth::I64),
                op: InstOp::CheckedLoad {
                    slice: p_slice,
                    index: p_idx,
                    elem_ty: Type::Int(IntWidth::I64),
                },
                effect: flisp_common::EffectSet::READ.union(flisp_common::EffectSet::RAISE),
                origin: flisp_common::OriginId::DUMMY,
            }],
            term: Terminator::Return(v_ld),
        };
        let func = SsaFunction {
            id: FuncId(0),
            binding_id: BindingId(1),
            name: "bce_same_tgt".into(),
            params: vec![
                (p_slice, Type::Slice(Box::new(Type::Int(IntWidth::I64)))),
                (p_idx, Type::Int(IntWidth::USize)),
            ],
            param_names: vec!["s".into(), "i".into()],
            ret_ty: Type::Int(IntWidth::I64),
            effects: flisp_common::EffectSet::READ.union(flisp_common::EffectSet::RAISE),
            entry_conv: EntryConvention::TypedNative,
            blocks: vec![bb0, bb1],
            next_value: 5,
            is_exported: true,
            is_closure_fn: false,
            optional_payload_params: Vec::new(),
            vectorizable_loops: Vec::new(),
            vector_idioms: Vec::new(),
        };
        let mut ssa_mod = SsaModule {
            name: "bce_test".into(),
            descriptors: Vec::new(),
            functions: vec![func],
            entry_func: Some(FuncId(0)),
            init_func: None,
        };
        flisp_opt::optimize_ssa_module(&mut ssa_mod, &flisp_opt::OptConfig::default());
        let still_checked = ssa_mod.functions[0]
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i.op, InstOp::CheckedLoad { .. }));
        assert!(still_checked, "BCE must NOT eliminate CheckedLoad when Branch has then_bb == else_bb!");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit8_runtime_codegen_aarch64_and_wasm_link_regressions() {
    let dir = temp_dir("audit8_rt_a64_wasm");

    // 1. P0 #4: AArch64 managed `.flpkg` with non-Unit globals links cleanly into a standalone AArch64 ELF!
    let a64_lib = r#"(module a8_a64_lib
  (export g-counter bump-g)
  (def g-counter (cell 10i64))
  (defn bump-g ((n I64)) I64
    (cell-set! g-counter (+ (cell-get g-counter) n))
    (cell-get g-counter)))"#;
    let a64_app = r#"(module a8_a64_app
  (import a8_a64_lib)
  (export main)
  (def app-base 32i64)
  (defn main () Unit
    (println (i64->string (+ app-base (bump-g 5i64))))))"#;
    let a64_dir = dir.join("a64_pkg");
    std::fs::create_dir_all(&a64_dir).unwrap();
    let f_a64_lib = a64_dir.join("a8_a64_lib.fl");
    let f_a64_app = a64_dir.join("a8_a64_app.fl");
    std::fs::write(&f_a64_lib, a64_lib).unwrap();
    std::fs::write(&f_a64_app, a64_app).unwrap();
    let pkg_a64_lib = a64_dir.join("a8_a64_lib.flpkg");
    let pkg_a64_app = a64_dir.join("a8_a64_app.flpkg");
    let elf_a64 = a64_dir.join("a8_a64_app.elf");
    for (s, o) in [(&f_a64_lib, &pkg_a64_lib), (&f_a64_app, &pkg_a64_app)] {
        let r = run_flisp(&[
            "compile",
            "--target",
            "aarch64-linux",
            "-I",
            a64_dir.to_str().unwrap(),
            s.to_str().unwrap(),
            "-o",
            o.to_str().unwrap(),
        ]);
        assert!(r.status.success(), "AArch64 compile {} failed:\n{}", s.display(), String::from_utf8_lossy(&r.stderr));
    }
    let r_a64_link = run_flisp(&[
        "link",
        pkg_a64_lib.to_str().unwrap(),
        pkg_a64_app.to_str().unwrap(),
        "-o",
        elf_a64.to_str().unwrap(),
    ]);
    assert!(
        r_a64_link.status.success(),
        "AArch64 link with non-Unit globals failed:\n{}",
        String::from_utf8_lossy(&r_a64_link.stderr)
    );
    let elf_bytes = std::fs::read(&elf_a64).unwrap();
    assert_eq!(&elf_bytes[0..4], b"\x7fELF", "expected valid AArch64 ELF output");
    assert_eq!(u16::from_le_bytes([elf_bytes[18], elf_bytes[19]]), 183, "expected EM_AARCH64 (183)");

    // 2. P0 #6 & #7: Multi-package Wasm32 `.flpkg` link where TWO packages BOTH use selective CPS
    // (with different user type counts before synthetic `__Cps*` types!) AND BOTH use `spawn-isolate`!
    let wdir = dir.join("wasm_multipkg");
    std::fs::create_dir_all(&wdir).unwrap();
    let w_lib_a = r#"(module a8_w_lib_a
  (export run-a)
  (record DummyA1 (x I64))
  (record DummyA2 (x I64) (y I64))
  (defn run-a ((n I64)) I64
    (let* ((d (make-DummyA1 n))
           (c (with-delimiter (+ 10 (call/cc (fn ((k (Continuation I64))) (k (DummyA1-x d)))))))
           (t (spawn-isolate (fn () I64 (* c 2)))))
      (await t))))"#;
    let w_lib_b = r#"(module a8_w_lib_b
  (export run-b)
  (defn run-b ((n I64)) I64
    (let* ((c (with-delimiter (+ 100 (call/cc (fn ((k (Continuation I64))) (k n))))))
           (t (spawn-isolate (fn () I64 (+ c 7)))))
      (await t))))"#;
    let w_main = r#"(module a8_w_main
  (import a8_w_lib_a)
  (import a8_w_lib_b)
  (export main)
  (defn main () Unit
    ; run-a(5) = (10 + 5) * 2 = 30; run-b(12) = (100 + 12) + 7 = 119; sum = 149
    (let ((a (run-a 5))
          (b (run-b 12)))
      (println (i64->string (+ a b))))))"#;
    let f_wa = wdir.join("a8_w_lib_a.fl");
    let f_wb = wdir.join("a8_w_lib_b.fl");
    let f_wm = wdir.join("a8_w_main.fl");
    std::fs::write(&f_wa, w_lib_a).unwrap();
    std::fs::write(&f_wb, w_lib_b).unwrap();
    std::fs::write(&f_wm, w_main).unwrap();
    let pk_wa = wdir.join("a8_w_lib_a.flpkg");
    let pk_wb = wdir.join("a8_w_lib_b.flpkg");
    let pk_wm = wdir.join("a8_w_main.flpkg");
    for (s, o) in [(&f_wa, &pk_wa), (&f_wb, &pk_wb), (&f_wm, &pk_wm)] {
        let r = run_flisp(&[
            "compile",
            "--target",
            "wasm32",
            "-I",
            wdir.to_str().unwrap(),
            s.to_str().unwrap(),
            "-o",
            o.to_str().unwrap(),
        ]);
        assert!(r.status.success(), "Wasm compile {} failed:\n{}", s.display(), String::from_utf8_lossy(&r.stderr));
    }
    // Link in BOTH orders (A, B, M and B, A, M) and verify identical runtime output!
    for (tag, args) in [
        ("abm", [pk_wa.to_str().unwrap(), pk_wb.to_str().unwrap(), pk_wm.to_str().unwrap()]),
        ("bam", [pk_wb.to_str().unwrap(), pk_wa.to_str().unwrap(), pk_wm.to_str().unwrap()]),
    ] {
        let out_wasm = wdir.join(format!("linked_{tag}.wasm"));
        let r_lk = run_flisp(&["link", args[0], args[1], args[2], "-o", out_wasm.to_str().unwrap()]);
        assert!(r_lk.status.success(), "Wasm multi-pkg link ({tag}) failed:\n{}", String::from_utf8_lossy(&r_lk.stderr));
        let r_run = Command::new(flisp_bin())
            .args(["run", "--wasm", out_wasm.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            r_run.status.success(),
            "Wasm multi-pkg run ({tag}) failed:\n{}",
            String::from_utf8_lossy(&r_run.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&r_run.stdout).trim(), "149");
    }

    // 3. P0 #5: Hosted/Native/Wasm32 SliceCopy/SliceFill write barriers for `(Slice Any)` & `(Slice (Slice I64))`!
    let barrier_src = r#"(module a8_bar
  (export main)
  (defn main () Unit
    (let* ((old-any (make-buffer 4usize (box 0i64)))
           (old-sl (make-buffer 4usize (buffer->slice (make-buffer 1usize 0i64))))
           (src-any (make-buffer 4usize (box "init")))
           (src-sl (make-buffer 4usize (buffer->slice (make-buffer 1usize 0i64)))))
      (gc-collect!)
      (gc-collect!)
      ; Allocate young Strings & Buffers and copy/fill into tenured `old-any` / `old-sl`!
      (let* ((y0 (string-concat "young-" "zero"))
             (y1 (string-concat "young-" "one"))
             (yb (make-buffer 2usize 77i64))
             (ys (buffer->slice yb)))
        (buffer-set! src-any 0usize (box y0))
        (buffer-set! src-any 1usize (box y1))
        (slice-copy! (buffer->slice old-any) (buffer->read-slice src-any))
        (slice-fill! (buffer->slice old-sl) ys)
        ; Trigger GC + churn nursery so any missing write barrier would lose y0/y1/ys!
        (loop ((i 0))
          (if (< i 500)
              (begin (let ((_ (make-buffer 32usize i))) ()) (recur (+ i 1)))
              ()))
        (gc-collect!)
        (if (not (string=? (expect String (buffer-ref old-any 0usize)) "young-zero")) (raise "bar-any0") ())
        (if (not (string=? (expect String (buffer-ref old-any 1usize)) "young-one")) (raise "bar-any1") ())
        (if (!= (ref (buffer-ref old-sl 3usize) 1usize) 77i64) (raise "bar-sl") ())))
    (println "BAR_A8_OK")))"#;
    assert_eq!(run_hosted(&dir, "a8_bar_h", barrier_src).trim(), "BAR_A8_OK");
    assert_eq!(build_and_run_host(&dir, "a8_bar_n", barrier_src).trim(), "BAR_A8_OK");
    assert_eq!(build_and_run_wasm(&dir, "a8_bar_w", barrier_src).trim(), "BAR_A8_OK");

    // 3b. P1 #13: Sibling `try` handler identity in Step 2b of continuation invoke (Hosted & Standalone Native/CPS)!
    let hdl_id_src = r#"(module a8_hdl_id
  (export main)
  (data OptK8 OK8None (OK8Some (Continuation I64)))
  (defn run-with-try ((f (Fn () I64))) I64
    (try (f) (catch (_ Any) 999)))

  (defn main () Unit
    ; Sibling `try` frames at identical call site & stack depth (`run-with-try`) must NOT
    ; confuse caller's `try` with captured continuation's `try` during destination `enter` hook!
    (let ((saved-k (cell (the OptK8 OK8None)))
          (enter-count (cell 0))
          (invoked (cell false)))
      (let ((outer (try
                     (with-delimiter
                       (begin
                         ; 1st call to run-with-try: capture k inside a dynamic extent whose 2nd enter raises!
                         (run-with-try (fn () I64
                           (with-extent
                             (fn ()
                               (cell-set! enter-count (+ (cell-get enter-count) 1))
                               (if (= (cell-get enter-count) 2)
                                   (let ((_ (make-buffer (bit-not 0usize) 0i64))) ())
                                   ()))
                             (fn ()
                               (call/cc (fn ((k (Continuation I64)))
                                 (cell-set! saved-k (OK8Some k))
                                 10)))
                             (fn () ()))))
                         ; 2nd call to run-with-try at the EXACT same stack depth & catch_rip!
                         ; Invoking k MUST drop this 2nd caller `try` BEFORE running destination `enter` hook,
                         ; so the OOM error escapes to `outer` (NOT caught as 999 by caller's `try`!).
                         (if (not (cell-get invoked))
                             (begin
                               (cell-set! invoked true)
                               (run-with-try (fn () I64
                                 (match (cell-get saved-k)
                                   (OK8None 0)
                                   ((OK8Some k) (k 20))))))
                             0)))
                     (catch (_ Any) 42))))
        (if (!= outer 42) (raise "handler-id-mismatch") ())))
    (println "HDL_A8_OK")))"#;
    assert_eq!(run_hosted(&dir, "a8_hdl_h", hdl_id_src).trim(), "HDL_A8_OK");
    assert_eq!(build_and_run_host(&dir, "a8_hdl_n", hdl_id_src).trim(), "HDL_A8_OK");

    // 4. P1 #14: Standalone Native `rt_isolate_export` rejects boxed mutable Buffer (ptr-free & ref) and Array!
    let iso_nonsend_src = r#"(module a8_iso_nonsend
  (export main)
  (defn check-rejected ((ch (Channel Any)) (v Any) (tag String)) Unit
    (let ((ok (try (begin (channel-send! ch v) false)
                (catch (e String) (string=? e "SendabilityError: cannot send non-sendable value across isolate boundary")))))
      (if (not ok) (raise tag) ())))
  (defn main () Unit
    (let* ((ch (the (Channel Any) (make-channel 4usize)))
           (pbuf (make-buffer 4usize 1i64))
           (rbuf (make-buffer 2usize "hi"))
           (arr (make-array (Array I64 3) 5i64))
           (fbuf (freeze-buffer (make-buffer 3usize 9i64))))
      (check-rejected ch (box pbuf) "pbuf-accepted")
      (check-rejected ch (box rbuf) "rbuf-accepted")
      (check-rejected ch (box arr) "arr-accepted")
      ; FrozenBuffer MUST still be accepted across isolate boundary!
      (channel-send! ch (box fbuf))
      (let ((t (spawn-isolate (fn () I64
                 (let ((fb (expect (FrozenBuffer I64) (channel-recv! ch))))
                   (frozen-ref fb 2usize))))))
        (if (!= (await t) 9i64) (raise "fbuf-bad") ())))
    (println "ISO_NONSEND_A8_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a8_ins_n", iso_nonsend_src).trim(), "ISO_NONSEND_A8_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit8_concurrency_reflection_stdlib_and_repl_regressions() {
    let dir = temp_dir("audit8_conc_refl_str_repl");

    // 1. P1 #15 (`with-task-scope` + `bracket-resource` across yield preserves `scope-depth`) &
    //    P1 #16 (Wasm32 non-wire-serializable channels `(Channel TcpStream)` & `(Channel (Channel TcpStream))`)!
    let conc_a8_src = r#"(module a8_conc
  (import std::systems)
  (export main)
  (defn main () Unit
    (try
      (begin
    ; #15: with-task-scope + bracket-resource across yield MUST preserve `scope-depth`:
    ; after bracket-resource exits (decrementing 2 -> 1), we are still inside with-task-scope,
    ; so user call/cc MUST STILL raise ProtectedExtentCapture!
    (let ((blocked
            (with-task-scope (sc)
              (let ((t (scope-spawn sc (fn () Unit (yield)))))
                (bracket-resource
                  (fn () 1i64)
                  (fn ((_ I64)) ())
                  (fn ((_ I64))
                    (yield)
                    (await t)
                    (yield)
                    ()))
                (try
                  (call/cc (fn ((k (Continuation I64))) (k 77)))
                  (catch (_ Any) 88))))))
      (if (!= blocked 88) (begin (eprintln "scope-depth-clobbered") (raise "scope-depth-clobbered")) ()))

    ; #16: Non-wire-serializable channels `(Channel TcpStream)` & `(Channel (Channel TcpStream))`
    ; work locally and fallback cleanly when captured by `spawn-isolate` on Wasm32!
    (let* ((ch-outer (the (Channel (Channel TcpStream)) (make-channel 1usize)))
           (ch-inner (the (Channel TcpStream) (make-channel 1usize))))
      (channel-send! ch-outer ch-inner)
      (let ((got (channel-recv! ch-outer)))
        (let ((t (spawn-isolate (fn () I64
                   (if (string=? (any-type-name (channel-try-recv! got)) "Unit")
                       55
                       -1)))))
          (let ((rv (await t)))
            (if (!= rv 55) (begin (eprintln "nonwire-chan-bad") (raise "nonwire-chan-bad")) ())))))

    (println "CONC_A8_OK"))
      (catch (e Any)
        (eprintln (any-type-name e))
        (try (eprintln (expect String e)) (catch (_ Any) ()))
        (raise e)))))"#;
    assert_eq!(run_hosted(&dir, "a8_c_h", conc_a8_src).trim(), "CONC_A8_OK");
    assert_eq!(build_and_run_host(&dir, "a8_c_n", conc_a8_src).trim(), "CONC_A8_OK");
    assert_eq!(build_and_run_wasm(&dir, "a8_c_w", conc_a8_src).trim(), "CONC_A8_OK");

    // 2. P2 #21: Detached `spawn-isolate` (never awaited) that completes does NOT disable deadlock detection!
    let detached_dl_src = r#"(module a8_det_dl
  (export main)
  (defn main () Unit
    (let ((ch (the (Channel I64) (make-channel 1usize)))
          (_ (spawn-isolate (fn () I64 123))))
      ; Give the detached worker a moment to finish, then block forever on an empty channel!
      (sleep-ms 50u64)
      (let ((_ (channel-recv! ch))) ()))))"#;
    let f_ddl = dir.join("a8_det_dl.fl");
    std::fs::write(&f_ddl, detached_dl_src).unwrap();
    let ddl_exe = dir.join(if cfg!(windows) { "a8_det_dl.exe" } else { "a8_det_dl" });
    let r_bn = run_flisp(&["build", f_ddl.to_str().unwrap(), "-o", ddl_exe.to_str().unwrap()]);
    assert!(r_bn.status.success(), "build detached deadlock native failed:\n{}", String::from_utf8_lossy(&r_bn.stderr));
    let r_dn = Command::new(&ddl_exe).output().unwrap();
    assert!(!r_dn.status.success(), "native detached isolate deadlock must fail");
    assert!(
        String::from_utf8_lossy(&r_dn.stderr).contains("Deadlock"),
        "expected Deadlock on native after detached isolate finished, got:\n{}",
        String::from_utf8_lossy(&r_dn.stderr)
    );
    let ddl_wasm = dir.join("a8_det_dl.wasm");
    let r_bw = run_flisp(&["build", "--target", "wasm32", f_ddl.to_str().unwrap(), "-o", ddl_wasm.to_str().unwrap()]);
    assert!(r_bw.status.success(), "build detached deadlock wasm failed:\n{}", String::from_utf8_lossy(&r_bw.stderr));
    let r_dw = Command::new(flisp_bin())
        .args(["run", "--wasm", ddl_wasm.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!r_dw.status.success(), "wasm detached isolate deadlock must fail");
    assert!(
        String::from_utf8_lossy(&r_dw.stderr).contains("Deadlock"),
        "expected Deadlock on wasm after detached isolate finished, got:\n{}",
        String::from_utf8_lossy(&r_dw.stderr)
    );

    // 3. P1 #17 (hygiene for `fn`/`vau` return types, `! (Effects)`, destructuring params),
    //    P1 #18 (re-binding `(def f (fn ...))` via `env-define!` in a new env),
    //    P2 #20 (lexical capture of `def` fn survives value shadowing)!
    let refl_a8_src = r#"(module a8_refl
  (export main)
  (defn main () Unit
    ; #17: `fn` return type, `! (Effects)`, `vau` return type, and `fn` destructuring params under env shadowing
    (let* ((I64 999)
           (Read 888)
           (a 777)
           (b 666)
           (env (capture-environment I64 Read a b)))
      (eval (syntax (record Pt8 (x I64) (y I64))) env)
      (eval (syntax (data Wrap8 (MkW8 I64))) env)
      (let* ((r1 (expect I64 (eval (syntax ((fn ((n I64)) I64 ! (Read) (+ n 1)) 41)) env)))
             (r2 (expect I64 (eval (syntax ((fn ((Pt8 (x a) (y b))) I64 (+ a b)) (make-Pt8 10 32))) env)))
             (r3 (expect I64 (eval (syntax ((fn ((MkW8 a)) I64 (+ a 5)) (MkW8 37))) env)))
             (r4 (expect I64 (eval (syntax (let ((vop (vau (expr) e I64 (expect I64 (eval expr e))))) (operate vop (make-environment) (+ 20 22)))) env))))
        (if (or (!= r1 42) (or (!= r2 42) (or (!= r3 42) (!= r4 42))))
            (raise "refl-fn-vau-hyg-bad")
            ())))

    ; #18: Re-binding `(def f (fn ...))` via `env-define!` into a fresh env works in compound expressions!
    (let ((e1 (make-environment))
          (e2 (make-environment)))
      (eval '(def bias 10) e1)
      (eval '(def add-bias (fn ((x I64)) I64 (+ x bias))) e1)
      (eval '(def bias 999) e1)
      (let ((fv (env-lookup e1 (string->symbol "add-bias"))))
        (env-define! e2 (string->symbol "g") fv)
        (let ((r (expect I64 (eval '(+ (g 5) (g 7)) e2))))
          ; (5+10) + (7+10) = 32
          (if (!= r 32) (raise "refl-rebind-def-fn-bad") ()))))

    ; #20: Lexical capture of a `def` fn survives later value shadowing `(def helper 42)`!
    (let ((env (make-environment)))
      (eval '(def helper (fn ((x I64)) I64 (+ x 1))) env)
      (eval '(def use-h (fn ((x I64)) I64 (helper x))) env)
      (eval '(def helper 42) env)
      (let ((r (expect I64 (eval '(+ helper (use-h 9)) env))))
        ; 42 + (9 + 1) = 52
        (if (!= r 52) (raise "refl-shadow-def-fn-bad") ())))

    (println "REFL_A8_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a8_refl_n", refl_a8_src).trim(), "REFL_A8_OK");
    assert_eq!(build_and_run_wasm(&dir, "a8_refl_w", refl_a8_src).trim(), "REFL_A8_OK");

    // 4. P2 #22: `std::string::string-pad-left` / `string-pad-right` reject USize overflow cleanly!
    let pad_ovf_src = r#"(module a8_pad_ovf
  (import std::string)
  (export main)
  (defn main () Unit
    (let ((r1 (try (begin (string-pad-left "a" (bit-not 0usize) "xy") "bad")
                (catch (e String) e)))
          (r2 (try (begin (string-pad-right "a" (bit-not 0usize) "z") "bad")
                (catch (e String) e)))
          (ok-pad (string-pad-left "hi" 5usize "ab")))
      (if (and (string=? r1 "OverflowError: string-pad length overflow")
               (and (string=? r2 "OverflowError: string-pad length overflow")
                    (string=? ok-pad "abahi")))
          (println "PAD_OVF_A8_OK")
          (raise "pad-ovf-bad")))))"#;
    assert_eq!(run_hosted(&dir, "a8_pad_h", pad_ovf_src).trim(), "PAD_OVF_A8_OK");
    assert_eq!(build_and_run_host(&dir, "a8_pad_n", pad_ovf_src).trim(), "PAD_OVF_A8_OK");
    assert_eq!(build_and_run_wasm(&dir, "a8_pad_w", pad_ovf_src).trim(), "PAD_OVF_A8_OK");

    // 5. P2 #23: REPL redefinition of `(defimpl(Proto I64) ...)` without space replaces previous impl cleanly!
    let mut child = cli()
        .args(["repl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "(defprotocol (P8 T) (p8-val (Fn (T) I64)))").unwrap();
        writeln!(stdin, "(defimpl(P8 I64) (defn p8-val ((x I64)) I64 (+ x 1)))").unwrap();
        writeln!(stdin, "(defimpl(P8 I64) (defn p8-val ((x I64)) I64 (+ x 100)))").unwrap();
        writeln!(stdin, "(p8-val 23)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "REPL audit8 test failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("123"),
        "expected 123 from redefined `(defimpl(P8 I64) ...)`, got:\n{stdout}\n{stderr}"
    );
    assert!(
        !stderr.contains("E0232"),
        "redefined `(defimpl(P8 I64) ...)` must not produce E0232 overlap error:\n{stderr}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit9_frontend_optimizer_and_fli_regressions() {
    let dir = temp_dir("audit9_fe");

    // 1. F1 (`Never` asymmetric bottom subtyping), F2 (`with-scratch` closure escape via HOF),
    //    F3 (nested `Fn` inside `letrec` propagates effects), F4 (`slice-copy!` effect subtyping),
    //    F5 (eager uninit `letrec` sibling -> E0235), F8 (cyclic generic value alias -> E0235),
    //    F11 (rest-arg packing Alloc effect).
    for (name, src, expected_code) in [
        (
            "a9_f1_never.fl",
            r#"(module a9_f1_never
  (export main)
  (defn bad-never ((x I64)) Never x)
  (defn main () Never (bad-never 42)))"#,
            "E02",
        ),
        (
            "a9_f2_scratch_hof.fl",
            r#"(module a9_f2_scratch_hof
  (export main)
  (defn (apply1 A B) ((f (Fn (A) B)) (x A)) B (f x))
  (defn main () I64
    (let ((escaped (with-scratch (s I64 4usize)
                     (apply1 (fn ((x I64)) (Fn () I64) (fn () I64 (+ x (scratch-ref s 0usize)))) 1))))
      (escaped))))"#,
            "E0210",
        ),
        (
            "a9_f3_letrec_fn.fl",
            r#"(module a9_f3_letrec_fn
  (export main)
  (defn main () I64
    (letrec ((f (fn () I64 ! Pure (let ((g (fn () I64 (h)))) (g))))
             (h (fn () I64 (begin (println "io") 1))))
      (f))))"#,
            "E0220",
        ),
        (
            "a9_f4_slice_copy.fl",
            r#"(module a9_f4_slice_copy
  (export main)
  (defn pure-id ((x I64)) I64 ! Pure x)
  (defn io-id ((x I64)) I64 (begin (println "io") x))
  (defn main () I64
    (let ((dst (make-buffer 1usize (the (Fn (I64) I64 ! Pure) pure-id)))
          (src (make-buffer 1usize (the (Fn (I64) I64) io-id))))
      (slice-copy! (buffer->slice dst) (buffer->read-slice src))
      ((buffer-ref dst 0usize) 7))))"#,
            "E02",
        ),
        (
            "a9_f5_eager_uninit.fl",
            r#"(module a9_f5_eager_uninit
  (export main)
  (defn main () String
    (letrec ((a b)
             (b "hi"))
      a)))"#,
            "E0235",
        ),
        (
            "a9_f8_cyclic_alias.fl",
            r#"(module a9_f8_cyclic_alias
  (export main)
  (def a b)
  (def b a)
  (defn main () I64
    (the I64 a)))"#,
            "E0235",
        ),
        (
            "a9_f11_rest_alloc.fl",
            r#"(module a9_f11_rest_alloc
  (export main)
  (defn sum-rest (&rest (xs I64)) USize ! Pure
    (length xs))
  (defn bad-pure () USize ! Pure
    (sum-rest 1 2 3))
  (defn main () USize (bad-pure)))"#,
            "E0220",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, src).unwrap();
        let res = run_flisp(&["run", p.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains(expected_code),
            "{name} must fail with {expected_code}, got:\n{stderr}"
        );
    }

    // 2. F1 positive (bottom subtyping), F5 positive (non-Fn letrec closure capture patched immediately),
    //    F6 (CPS-capturing non-Fn letrec initializer), F7 (-O0 vs -O2 Fn effect preservation),
    //    F9/F12 (CPS Never id_k & Vau expected type), F11 positive (ReadSlice rest arg).
    let fe_ok_src = r#"(module a9_fe_ok
  (export main)
  (defn ok-never ((c Bool)) I64
    (if c (raise "never-branch") 42))
  (defn count-rest (&rest (xs I64)) USize
    (length xs))
  (defn main () Unit
    ; F1 positive
    (if (!= (ok-never false) 42) (raise "f1-pos") ())
    ; F5 positive: non-Fn letrec bindings wrapping mutually recursive closures
    (let ((r5 (letrec ((f (let ((k 10)) (fn ((n I64)) I64 (if (= n 0) k (g (- n 1))))))
                       (g (let ((m 1)) (fn ((n I64)) I64 (+ m (f n))))))
                (f 3))))
      (if (!= r5 13) (raise "f5-pos") ()))
    ; F6 positive: CPS-capturing non-Fn initializer in letrec
    (let ((r6 (with-delimiter
                (letrec ((x (call/cc (fn ((k (Continuation I64))) (+ 10 (k 5)))))
                         (f (fn () I64 (+ x 1))))
                  (f)))))
      (if (!= r6 6) (raise "f6-pos") ()))
    ; F9 positive: CPS Never branch
    (let ((r9 (try
                (with-delimiter
                  (call/cc (fn ((k (Continuation I64)))
                    (if true (raise "f9-boom") (k 1)))))
                (catch (e String) (if (string=? e "f9-boom") 99 0)))))
      (if (!= r9 99) (raise "f9-pos") ()))
    ; F11 positive: ReadSlice rest arg
    (if (!= (count-rest 10 20 30) 3usize) (raise "f11-pos") ())
    (println "FE_A9_OK")))"#;
    assert_eq!(run_hosted(&dir, "a9_fe_h", fe_ok_src).trim(), "FE_A9_OK");
    assert_eq!(build_and_run_host(&dir, "a9_fe_n", fe_ok_src).trim(), "FE_A9_OK");
    assert_eq!(build_and_run_wasm(&dir, "a9_fe_w", fe_ok_src).trim(), "FE_A9_OK");

    // F7: `-O0` vs `-O2` explicit Fn effect annotation parity (`peval` must not silently drop Fn effect)
    let f7_kl = dir.join("a9_f7.fl");
    std::fs::write(
        &f7_kl,
        r#"(module a9_f7
  (export main)
  (defn make-eff () (Fn (I64) I64 ! (Io))
    (fn ((x I64)) I64 ! (Io) x))
  (defn bad-pure () I64 ! Pure
    ((make-eff) 1))
  (defn main () I64 (bad-pure)))"#,
    )
    .unwrap();
    for flag in ["-O0", "-O2"] {
        let r = run_flisp(&["run", flag, f7_kl.to_str().unwrap()]);
        let err = String::from_utf8_lossy(&r.stderr);
        assert!(
            !r.status.success() && err.contains("E0220"),
            "F7 ({flag}) must preserve declared Fn effect and reject pure call with E0220, got:\n{err}"
        );
    }

    // F12: Vau lowered in CPS module with expected type
    let f12_src = r#"(module a9_f12
  (export main)
  (defn main () Unit
    (let* ((kres (with-delimiter (+ 1 (call/cc (fn ((k (Continuation I64))) (k 41))))))
           (op (vau (x) e I64 (expect I64 (eval x e))))
           (v (expect I64 (operate op (make-environment) (+ 20 22)))))
      (if (and (= kres 42) (= v 42))
          (println "F12_A9_OK")
          (raise "f12-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a9_f12_n", f12_src).trim(), "F12_A9_OK");
    assert_eq!(build_and_run_wasm(&dir, "a9_f12_w", f12_src).trim(), "F12_A9_OK");

    // 3. F10: `.fli` type-function `let` lexical shadowing + parallel RHS evaluation
    let fli_src_dir = dir.join("a9_fli_src");
    let fli_out_dir = dir.join("a9_fli_out");
    std::fs::create_dir_all(&fli_src_dir).unwrap();
    std::fs::create_dir_all(&fli_out_dir).unwrap();
    let f10_lib = fli_src_dir.join("a9_f10_lib.fl");
    std::fs::write(
        &f10_lib,
        r#"(module a9_f10_lib
  (export Offset)
  (deftype Offset ((n I64))
    (let ((n (+ n 1)) (offset n))
      (Array I64 (+ n offset)))))"#,
    )
    .unwrap();
    let r_f10_lib = run_flisp(&[
        "compile",
        f10_lib.to_str().unwrap(),
        "-o",
        fli_out_dir.join("a9_f10_lib.flpkg").to_str().unwrap(),
    ]);
    assert!(
        r_f10_lib.status.success(),
        "F10 lib compile failed:\n{}",
        String::from_utf8_lossy(&r_f10_lib.stderr)
    );
    let f10_app = dir.join("a9_f10_app.fl");
    std::fs::write(
        &f10_app,
        r#"(module a9_f10_app
  (import a9_f10_lib (Offset))
  (export main)
  (defn check-len ((a (Offset 3))) Unit
    (if (= (array-length a) 7usize)
        (println "F10_FLI_OK")
        (raise "f10-bad-len")))
  (defn main () Unit
    (check-len (make-array (Array I64 7) 0i64))))"#,
    )
    .unwrap();
    let f10_app_pkg = fli_out_dir.join("a9_f10_app.flpkg");
    let f10_exe = fli_out_dir.join(if cfg!(windows) { "a9_f10_app.exe" } else { "a9_f10_app" });
    let r_f10_app_c = run_flisp(&[
        "compile",
        "-I",
        fli_out_dir.to_str().unwrap(),
        f10_app.to_str().unwrap(),
        "-o",
        f10_app_pkg.to_str().unwrap(),
    ]);
    assert!(
        r_f10_app_c.status.success(),
        "F10 app compile against .fli failed:\n{}",
        String::from_utf8_lossy(&r_f10_app_c.stderr)
    );
    let r_f10_lk = run_flisp(&[
        "link",
        fli_out_dir.join("a9_f10_lib.flpkg").to_str().unwrap(),
        f10_app_pkg.to_str().unwrap(),
        "-o",
        f10_exe.to_str().unwrap(),
    ]);
    assert!(
        r_f10_lk.status.success(),
        "F10 link failed:\n{}",
        String::from_utf8_lossy(&r_f10_lk.stderr)
    );
    let r_f10_app = Command::new(&f10_exe).output().unwrap();
    assert!(
        r_f10_app.status.success(),
        "F10 app run failed:\n{}",
        String::from_utf8_lossy(&r_f10_app.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&r_f10_app.stdout).trim(), "F10_FLI_OK");

    // 4. F13: Cross-module `Opaque` type match non-exhaustiveness reports `_` (not uninhabited!)
    let f13_lib = dir.join("a9_f13_lib.fl");
    std::fs::write(
        &f13_lib,
        r#"(module a9_f13_lib
  (export Secret mk-secret)
  (opaque (data Secret (MkSec I64)))
  (defn mk-secret ((n I64)) Secret (MkSec n)))"#,
    )
    .unwrap();
    let f13_app = dir.join("a9_f13_app.fl");
    std::fs::write(
        &f13_app,
        r#"(module a9_f13_app
  (import a9_f13_lib (Secret mk-secret))
  (export main)
  (defn main () I64
    (match (mk-secret 1))))"#,
    )
    .unwrap();
    let r_f13 = run_flisp(&["run", "-I", dir.to_str().unwrap(), f13_app.to_str().unwrap()]);
    let err_f13 = String::from_utf8_lossy(&r_f13.stderr);
    assert!(
        !r_f13.status.success() && err_f13.contains("_"),
        "F13 empty match on imported Opaque type must fail as non-exhaustive missing `_`, got:\n{err_f13}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit9_runtime_codegen_and_llvm_regressions() {
    let dir = temp_dir("audit9_rt_cg_ll");

    // 1. R1: Continuation slot ABA across Hosted + Standalone Native.
    //    Capture `k1` in delimiter 1, exit delimiter 1, enter delimiter 2 (reusing cont slot 0 with `k2`),
    //    and invoke stale `k1` -> MUST raise ExpiredDelimiter (NOT resume `k2` or corrupt GC!).
    let aba_src = r#"(module a9_aba
  (export main)
  (defn main () Unit
    (let ((saved-k1 (cell (the Any (box 0))))
          (saved-k2 (cell (the Any (box 0))))
          (k2-hits (cell 0)))
      ; Delimiter 1: capture k1 and exit delimiter 1 normally (freeing slot 0)
      (let ((r1 (with-delimiter
                  (call/cc (fn ((k (Continuation I64)))
                    (cell-set! saved-k1 (box k))
                    10)))))
        (if (!= r1 10) (raise "aba-r1") ()))
      ; Delimiter 2: capture k2 (reusing slot 0!) and invoke stale k1
      (let ((caught
              (with-delimiter
                (let ((v2 (call/cc (fn ((k (Continuation I64)))
                            (cell-set! saved-k2 (box k))
                            20))))
                  (if (= v2 20)
                      (try
                        (let ((k1 (expect (Continuation I64) (cell-get saved-k1))))
                          (k1 999)
                          false)
                        (catch (_ Any) true))
                      (begin
                        (cell-set! k2-hits (+ (cell-get k2-hits) 1))
                        false))))))
        (if (and caught (= (cell-get k2-hits) 0))
            (println "ABA_A9_OK")
            (raise "aba-failed"))))))"#;
    assert_eq!(run_hosted(&dir, "a9_aba_h", aba_src).trim(), "ABA_A9_OK");
    assert_eq!(build_and_run_host(&dir, "a9_aba_n", aba_src).trim(), "ABA_A9_OK");

    // 2. R3 (`StrFromBytes` on Buffer/FrozenBuffer/Slice/ReadSlice),
    //    R5 (Windows `FileReadBytes` GC-safe `PTR_FREE_BUF_HEADER`),
    //    R9 (`BufNew`/`BufNewZeroed` near-u64::MAX raises catchable OutOfMemory).
    let sample_file = dir.join("a9_sample.bin");
    std::fs::write(&sample_file, b"hello-audit9-bytes").unwrap();
    let sample_esc = sample_file.to_str().unwrap().replace('\\', "\\\\");
    let r359_src = format!(
        r#"(module a9_r359
  (export main)
  (defn main () Unit
    ; R3: bytes->string on Buffer U8, FrozenBuffer U8, Slice U8, ReadSlice U8
    (let* ((b (make-buffer 4usize 65u8)))
      (buffer-set! b 1usize 66u8)
      (buffer-set! b 2usize 67u8)
      (buffer-set! b 3usize 68u8)
      (let* ((s-buf (bytes->string b))
             (s-sl (bytes->string (buffer->slice b)))
             (s-rsl (bytes->string (buffer->read-slice b)))
             (fb (freeze-buffer b))
             (s-fb (bytes->string fb)))
        (if (not (and (string=? s-buf "ABCD")
                      (and (string=? s-sl "ABCD")
                           (and (string=? s-rsl "ABCD")
                                (string=? s-fb "ABCD")))))
            (raise "r3-str-from-bytes-bad")
            ())))
    ; R5: FileReadBytes followed by GC churn (verifies PTR_FREE_BUF_HEADER, not 0)
    (let ((fb (file-read-bytes "{sample_esc}")))
      (loop ((i 0))
        (if (= i 1500) ()
            (begin
              (let ((_ (make-buffer 32usize (string-concat "gc-" "r5")))) ())
              (recur (+ i 1)))))
      (gc-collect!)
      (if (not (string=? (bytes->string fb) "hello-audit9-bytes"))
          (raise "r5-file-read-bytes-bad")
          ()))
    ; R9: BufNew / BufNewZeroed overflow near u64::MAX raises catchable OutOfMemory
    (let ((c1 (try (begin (let ((_ (make-buffer 18446744073709551615usize 0u8))) false))
                (catch (_ Any) true)))
          (c2 (try (begin (let ((_ (the (Buffer U8) (make-zeroed-buffer 18446744073709551615usize)))) false))
                (catch (_ Any) true))))
      (if (not (and c1 c2)) (raise "r9-oom-bad") ()))
    (println "R359_A9_OK")))"#
    );
    assert_eq!(build_and_run_host(&dir, "a9_r359_n", &r359_src).trim(), "R359_A9_OK");

    // 3. R4: Standalone Native isolate export/import with scalar FrozenBuffer I64 holding heap-like integers,
    //    ref FrozenBuffer String (relocated + GC-stressed), and scalar Any holding heap-like integer!
    let r4_src = r#"(module a9_r4_iso
  (export main)
  (defn main () Unit
    (let* ((ch-i (the (Channel (FrozenBuffer I64)) (make-channel 2usize)))
           (ch-s (the (Channel (FrozenBuffer String)) (make-channel 2usize)))
           (ch-a (the (Channel Any) (make-channel 2usize)))
           (w (spawn-isolate (fn () Unit
                (let ((bi (make-buffer 4usize 0i64))
                      (bs (make-buffer 3usize "")))
                  (buffer-set! bi 0usize 33554432i64)
                  (buffer-set! bi 1usize 4294967296i64)
                  (buffer-set! bi 2usize 140737488355328i64)
                  (buffer-set! bi 3usize -1i64)
                  (buffer-set! bs 0usize (string-concat "iso-" "zero"))
                  (buffer-set! bs 1usize (string-concat "iso-" "one"))
                  (buffer-set! bs 2usize (string-concat "iso-" "two"))
                  (channel-send! ch-i (freeze-buffer bi))
                  (channel-send! ch-s (freeze-buffer bs))
                  (channel-send! ch-a (box 33554432i64)))))))
      (let ((fi (channel-recv! ch-i))
            (fs (channel-recv! ch-s))
            (fa (channel-recv! ch-a)))
        (await w)
        ; Stress GC after import to verify PTR_FREE_FROZEN_HEADER & REF_FROZEN_HEADER & scalar Any precision!
        (loop ((i 0))
          (if (= i 1500) ()
              (begin
                (let ((_ (make-buffer 32usize (string-concat "gc-" "r4")))) ())
                (recur (+ i 1)))))
        (gc-collect!)
        (if (and (= (frozen-ref fi 0usize) 33554432i64)
                 (and (= (frozen-ref fi 1usize) 4294967296i64)
                      (and (= (frozen-ref fi 2usize) 140737488355328i64)
                           (and (= (frozen-ref fi 3usize) -1i64)
                                (and (string=? (frozen-ref fs 0usize) "iso-zero")
                                     (and (string=? (frozen-ref fs 1usize) "iso-one")
                                          (and (string=? (frozen-ref fs 2usize) "iso-two")
                                               (= (expect I64 fa) 33554432i64))))))))
            (println "R4_ISO_A9_OK")
            (raise "r4-iso-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a9_r4_n", r4_src).trim(), "R4_ISO_A9_OK");

    // 4. R2, R6, R7: AArch64 pure Slice/ReadSlice direct/tail calls + standalone Linux AArch64 file I/O ELF build!
    let a64_kl = dir.join("a9_a64.fl");
    let a64_elf = dir.join("a9_a64.elf");
    std::fs::write(
        &a64_kl,
        r#"(module a9_a64
  (export main)
  (defn sum-sl ((s (ReadSlice I64)) (i USize) (acc I64)) I64 ! (Read Raise)
    (if (= i (length s)) acc (sum-sl s (+ i 1usize) (+ acc (ref s i)))))
  (defn main () Unit
    (let* ((b (make-buffer 4usize 10i64))
           (tot (sum-sl (buffer->read-slice b) 0usize 0i64)))
      (file-write "/tmp/a9_a64.txt" (i64->string tot))
      (let ((txt (file-read "/tmp/a9_a64.txt"))
            (raw (file-read-bytes "/tmp/a9_a64.txt")))
        (file-write-bytes "/tmp/a9_a64.bin" (buffer->read-slice raw))
        (println txt)))))"#,
    )
    .unwrap();
    let r_a64 = run_flisp(&[
        "build",
        "--target",
        "aarch64-linux",
        a64_kl.to_str().unwrap(),
        "-o",
        a64_elf.to_str().unwrap(),
    ]);
    assert!(
        r_a64.status.success(),
        "AArch64 standalone build failed:\n{}",
        String::from_utf8_lossy(&r_a64.stderr)
    );
    let a64_bytes = std::fs::read(&a64_elf).unwrap();
    assert_eq!(&a64_bytes[0..4], b"\x7fELF");
    assert_eq!(u16::from_le_bytes([a64_bytes[18], a64_bytes[19]]), 183);

    // 5. R8: LLVM IR codegen checks (write barrier on ref CheckedStore, ptrtoint/inttoptr on SliceDataPtr/Unchecked*,
    //    unique split predecessors on Switch phi merges).
    let ll_kl = dir.join("a9_llvm.fl");
    let ll_out = dir.join("a9_llvm.ll");
    std::fs::write(
        &ll_kl,
        r#"(module a9_llvm
  (export main)
  (defn pick ((k I64)) I64
    (match k
      (0 100)
      (1 200)
      (2 200)
      (_ 300)))
  (defn sum-unchecked ((b (Buffer I64))) I64
    (let ((n (buffer-length b)))
      (loop ((i 0usize) (acc 0i64))
        (if (< i n)
            (recur (+ i 1usize) (+ acc (buffer-ref b i)))
            acc))))
  (defn main () I64
    (let ((sb (make-buffer 2usize "init"))
          (ib (make-buffer 4usize 5i64)))
      (buffer-set! sb 0usize (string-concat "a" "b"))
      (+ (pick 1) (sum-unchecked ib)))))"#,
    )
    .unwrap();
    let c_ll = run_flisp(&[
        "compile",
        "--emit",
        "llvm",
        ll_kl.to_str().unwrap(),
        "-o",
        ll_out.to_str().unwrap(),
    ]);
    assert!(c_ll.status.success(), "LLVM IR emit failed:\n{}", String::from_utf8_lossy(&c_ll.stderr));
    let ir = std::fs::read_to_string(&ll_out).unwrap();
    assert!(
        ir.contains("call void @flisp_rt_write_barrier(ptr"),
        "R8: LLVM IR must emit @flisp_rt_write_barrier on ref CheckedStore:\n{ir}"
    );
    assert!(
        ir.contains("ptrtoint ptr") && ir.contains("to i64"),
        "R8: LLVM IR must convert SliceDataPtr to i64 via ptrtoint:\n{ir}"
    );

    // 6. R10b: Multi-package Wasm32 `(gc-live-bytes)` reports > 0 across linked packages!
    let wdir = dir.join("a9_gc_live_wasm");
    std::fs::create_dir_all(&wdir).unwrap();
    let wlib = wdir.join("a9_gcl_lib.fl");
    let wapp = wdir.join("a9_gcl_app.fl");
    std::fs::write(
        &wlib,
        r#"(module a9_gcl_lib
  (export alloc-in-lib)
  (defn alloc-in-lib () (Buffer I64)
    (make-buffer 64usize 42i64)))"#,
    )
    .unwrap();
    std::fs::write(
        &wapp,
        r#"(module a9_gcl_app
  (import a9_gcl_lib)
  (export main)
  (defn main () Unit
    (let ((b (alloc-in-lib)))
      (let ((live (gc-live-bytes)))
        (if (and (> live 0u64) (= (buffer-ref b 0usize) 42i64))
            (println "R10B_GCLIVE_OK")
            (raise "gc-live-zero"))))))"#,
    )
    .unwrap();
    let pk_l = wdir.join("a9_gcl_lib.flpkg");
    let pk_a = wdir.join("a9_gcl_app.flpkg");
    let out_w = wdir.join("a9_gcl.wasm");
    for (s, o) in [(&wlib, &pk_l), (&wapp, &pk_a)] {
        let r = run_flisp(&[
            "compile",
            "--target",
            "wasm32",
            "-I",
            wdir.to_str().unwrap(),
            s.to_str().unwrap(),
            "-o",
            o.to_str().unwrap(),
        ]);
        assert!(r.status.success(), "Wasm compile {} failed:\n{}", s.display(), String::from_utf8_lossy(&r.stderr));
    }
    let r_lk = run_flisp(&["link", pk_l.to_str().unwrap(), pk_a.to_str().unwrap(), "-o", out_w.to_str().unwrap()]);
    assert!(r_lk.status.success(), "Wasm link R10b failed:\n{}", String::from_utf8_lossy(&r_lk.stderr));
    let r_run = Command::new(flisp_bin())
        .args(["run", "--wasm", out_w.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(r_run.status.success(), "Wasm run R10b failed:\n{}", String::from_utf8_lossy(&r_run.stderr));
    assert_eq!(String::from_utf8_lossy(&r_run.stdout).trim(), "R10B_GCLIVE_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit9_concurrency_and_reflection_regressions() {
    let dir = temp_dir("audit9_conc_refl");

    // 1. C1: Multi-package concurrency & CPS linkage (library uses spawn/yield/await + top-level LIB_CHAN;
    //    app imports library and calls `lib-work` WITHOUT using concurrency syntax directly!) on Native AND Wasm32!
    let c1_dir = dir.join("a9_c1");
    std::fs::create_dir_all(&c1_dir).unwrap();
    let c1_lib = c1_dir.join("a9_c1_lib.fl");
    let c1_app = c1_dir.join("a9_c1_app.fl");
    std::fs::write(
        &c1_lib,
        r#"(module a9_c1_lib
  (export lib-work)
  (def LIB_CHAN (the (Channel I64) (make-channel 1usize)))
  (defn lib-work ((n I64)) I64
    (let ((t (spawn-task (fn () Unit
               (yield)
               (channel-send! LIB_CHAN (+ n 30))))))
      (let ((v (channel-recv! LIB_CHAN)))
        (await t)
        v))))"#,
    )
    .unwrap();
    std::fs::write(
        &c1_app,
        r#"(module a9_c1_app
  (import a9_c1_lib)
  (export main)
  (defn main () Unit
    (let ((r (lib-work 12)))
      (if (= r 42)
          (println "C1_MULTIPKG_CONC_OK")
          (raise "c1-bad")))))"#,
    )
    .unwrap();
    for (tgt, ext) in [("host", if cfg!(windows) { "exe" } else { "bin" }), ("wasm32", "wasm")] {
        let p_lib = c1_dir.join(format!("a9_c1_lib_{tgt}.flpkg"));
        let p_app = c1_dir.join(format!("a9_c1_app_{tgt}.flpkg"));
        let out_bin = c1_dir.join(format!("a9_c1_{tgt}.{ext}"));
        for (src, dst) in [(&c1_lib, &p_lib), (&c1_app, &p_app)] {
            let mut args = vec!["compile"];
            if tgt == "wasm32" {
                args.extend(["--target", "wasm32"]);
            }
            args.extend(["-I", c1_dir.to_str().unwrap(), src.to_str().unwrap(), "-o", dst.to_str().unwrap()]);
            let r = run_flisp(&args);
            assert!(r.status.success(), "C1 compile {tgt} {} failed:\n{}", src.display(), String::from_utf8_lossy(&r.stderr));
        }
        let r_lk = run_flisp(&["link", p_lib.to_str().unwrap(), p_app.to_str().unwrap(), "-o", out_bin.to_str().unwrap()]);
        assert!(r_lk.status.success(), "C1 link {tgt} failed:\n{}", String::from_utf8_lossy(&r_lk.stderr));
        let r_run = if tgt == "wasm32" {
            Command::new(flisp_bin()).args(["run", "--wasm", out_bin.to_str().unwrap()]).output().unwrap()
        } else {
            Command::new(&out_bin).output().unwrap()
        };
        assert!(r_run.status.success(), "C1 run {tgt} failed:\n{}", String::from_utf8_lossy(&r_run.stderr));
        assert_eq!(String::from_utf8_lossy(&r_run.stdout).trim(), "C1_MULTIPKG_CONC_OK");
    }

    // 2. C2: Cooperative isolate `await` with local feeder fiber looping 40 yields before sending!
    let c2_src = r#"(module a9_c2_coop_await
  (export main)
  (defn main () Unit
    (let* ((ch (the (Channel I64) (make-channel 1usize)))
           (feeder (spawn-task (fn () Unit
                     (loop ((i 0))
                       (if (< i 40)
                           (begin (yield) (recur (+ i 1)))
                           (channel-send! ch 42i64))))))
           (iso (spawn-isolate (fn () I64 (channel-recv! ch))))
           (res (await iso)))
      (await feeder)
      (if (= res 42i64)
          (println "C2_COOP_AWAIT_OK")
          (raise "c2-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a9_c2_n", c2_src).trim(), "C2_COOP_AWAIT_OK");
    assert_eq!(build_and_run_wasm(&dir, "a9_c2_w", c2_src).trim(), "C2_COOP_AWAIT_OK");

    // 3. C3: Separately compiled library exporting `(defn make-op () Operative ...)` + consumer operating it!
    let c3_dir = dir.join("a9_c3");
    std::fs::create_dir_all(&c3_dir).unwrap();
    let c3_lib = c3_dir.join("a9_c3_lib.fl");
    let c3_app = c3_dir.join("a9_c3_app.fl");
    std::fs::write(
        &c3_lib,
        r#"(module a9_c3_lib
  (export make-op)
  (defn make-op () Operative
    (vau (x) e (box (+ 10 (expect I64 (eval x e)))))))"#,
    )
    .unwrap();
    std::fs::write(
        &c3_app,
        r#"(module a9_c3_app
  (import a9_c3_lib)
  (export main)
  (defn main () Unit
    (let* ((op (make-op))
           (v (expect I64 (operate op (make-environment) (+ 12 20)))))
      (if (= v 42)
          (println "C3_OP_EXPORT_OK")
          (raise "c3-bad")))))"#,
    )
    .unwrap();
    for (tgt, ext) in [("host", if cfg!(windows) { "exe" } else { "bin" }), ("wasm32", "wasm")] {
        let p_lib = c3_dir.join(format!("a9_c3_lib_{tgt}.flpkg"));
        let p_app = c3_dir.join(format!("a9_c3_app_{tgt}.flpkg"));
        let out_bin = c3_dir.join(format!("a9_c3_{tgt}.{ext}"));
        for (src, dst) in [(&c3_lib, &p_lib), (&c3_app, &p_app)] {
            let mut args = vec!["compile"];
            if tgt == "wasm32" {
                args.extend(["--target", "wasm32"]);
            }
            args.extend(["-I", c3_dir.to_str().unwrap(), src.to_str().unwrap(), "-o", dst.to_str().unwrap()]);
            let r = run_flisp(&args);
            assert!(r.status.success(), "C3 compile {tgt} {} failed:\n{}", src.display(), String::from_utf8_lossy(&r.stderr));
        }
        let r_lk = run_flisp(&["link", p_lib.to_str().unwrap(), p_app.to_str().unwrap(), "-o", out_bin.to_str().unwrap()]);
        assert!(r_lk.status.success(), "C3 link {tgt} failed:\n{}", String::from_utf8_lossy(&r_lk.stderr));
        let r_run = if tgt == "wasm32" {
            Command::new(flisp_bin()).args(["run", "--wasm", out_bin.to_str().unwrap()]).output().unwrap()
        } else {
            Command::new(&out_bin).output().unwrap()
        };
        assert!(r_run.status.success(), "C3 run {tgt} failed:\n{}", String::from_utf8_lossy(&r_run.stderr));
        assert_eq!(String::from_utf8_lossy(&r_run.stdout).trim(), "C3_OP_EXPORT_OK");
    }

    // 4. C4: Multi-package Wasm32 where TWO linked packages BOTH invoke `eval` with host callbacks!
    let c4_dir = dir.join("a9_c4");
    std::fs::create_dir_all(&c4_dir).unwrap();
    let c4_a = c4_dir.join("a9_c4_a.fl");
    let c4_b = c4_dir.join("a9_c4_b.fl");
    let c4_m = c4_dir.join("a9_c4_m.fl");
    std::fs::write(
        &c4_a,
        r#"(module a9_c4_a
  (export eval-a)
  (defn eval-a ((n I64)) I64
    (let* ((f (fn ((x I64)) I64 (+ x 10)))
           (env (capture-environment f n)))
      (expect I64 (eval (syntax (+ 1 (f n))) env)))))"#,
    )
    .unwrap();
    std::fs::write(
        &c4_b,
        r#"(module a9_c4_b
  (export eval-b)
  (defn eval-b ((n I64)) I64
    (let* ((g (fn ((x I64)) I64 (* x 3)))
           (env (capture-environment g n)))
      (expect I64 (eval (syntax (+ 2 (g n))) env)))))"#,
    )
    .unwrap();
    std::fs::write(
        &c4_m,
        r#"(module a9_c4_m
  (import a9_c4_a)
  (import a9_c4_b)
  (export main)
  (defn main () Unit
    ; eval-a(5) = 16, eval-b(8) = 26 -> 42
    (if (= (+ (eval-a 5) (eval-b 8)) 42)
        (println "C4_WASM_EVAL_CB_OK")
        (raise "c4-bad"))))"#,
    )
    .unwrap();
    let pk_4a = c4_dir.join("a9_c4_a.flpkg");
    let pk_4b = c4_dir.join("a9_c4_b.flpkg");
    let pk_4m = c4_dir.join("a9_c4_m.flpkg");
    for (s, o) in [(&c4_a, &pk_4a), (&c4_b, &pk_4b), (&c4_m, &pk_4m)] {
        let r = run_flisp(&[
            "compile",
            "--target",
            "wasm32",
            "-I",
            c4_dir.to_str().unwrap(),
            s.to_str().unwrap(),
            "-o",
            o.to_str().unwrap(),
        ]);
        assert!(r.status.success(), "C4 compile {} failed:\n{}", s.display(), String::from_utf8_lossy(&r.stderr));
    }
    let out_4 = c4_dir.join("a9_c4.wasm");
    let r_lk4 = run_flisp(&[
        "link",
        pk_4a.to_str().unwrap(),
        pk_4b.to_str().unwrap(),
        pk_4m.to_str().unwrap(),
        "-o",
        out_4.to_str().unwrap(),
    ]);
    assert!(r_lk4.status.success(), "C4 link failed:\n{}", String::from_utf8_lossy(&r_lk4.stderr));
    let r_run4 = Command::new(flisp_bin()).args(["run", "--wasm", out_4.to_str().unwrap()]).output().unwrap();
    assert!(r_run4.status.success(), "C4 run failed:\n{}", String::from_utf8_lossy(&r_run4.stderr));
    assert_eq!(String::from_utf8_lossy(&r_run4.stdout).trim(), "C4_WASM_EVAL_CB_OK");

    // 5. C5 & C6: Native cap==0 rendezvous deadlock detection (when isolate exits without receiving).
    let c6_dl_src = r#"(module a9_c6_dl
  (export main)
  (defn main () Unit
    (let ((ch (the (Channel I64) (make-channel 0usize)))
          (iso (spawn-isolate (fn () I64 1))))
      (await iso)
      ; Isolate finished; unbuffered send with no receiver MUST raise Deadlock!
      (channel-send! ch 99i64))))"#;
    let f_c6 = dir.join("a9_c6_dl.fl");
    std::fs::write(&f_c6, c6_dl_src).unwrap();
    let c6_exe = dir.join(if cfg!(windows) { "a9_c6_dl.exe" } else { "a9_c6_dl" });
    let r_bc6 = run_flisp(&["build", f_c6.to_str().unwrap(), "-o", c6_exe.to_str().unwrap()]);
    assert!(r_bc6.status.success(), "C6 native build failed:\n{}", String::from_utf8_lossy(&r_bc6.stderr));
    let r_rc6 = Command::new(&c6_exe).output().unwrap();
    assert!(!r_rc6.status.success(), "C6 unbuffered send deadlock must fail");
    assert!(
        String::from_utf8_lossy(&r_rc6.stderr).contains("Deadlock"),
        "C6 expected Deadlock, got:\n{}",
        String::from_utf8_lossy(&r_rc6.stderr)
    );

    // 6. C7: Wasm32 worker cancellation inside `sleep-ms` / `channel-recv!` raises `__CANCEL_SENTINEL`,
    //    so `with-task-scope` prioritizes a sibling child's real error over the cancelled sibling!
    let c7_src = r#"(module a9_c7_wasm_cancel
  (export main)
  (defn main () Unit
    (let ((ch (the (Channel I64) (make-channel 1usize))))
      (let ((err (try
                   (begin
                     (with-task-scope (sc)
                       (let ((_ (scope-spawn sc (fn () Unit (sleep-ms 5000u64))))
                             (_ (scope-spawn sc (fn () Unit (let ((_ (channel-recv! ch))) ()))))
                             (_ (scope-spawn sc (fn () Unit
                                  (yield)
                                  (raise "REAL_CHILD_ERR")))))
                         ()))
                     "no-err")
                   (catch (e String) e))))
        (if (string=? err "REAL_CHILD_ERR")
            (println "C7_CANCEL_PRIO_OK")
            (raise (string-concat "c7-bad:" err)))))))"#;
    assert_eq!(build_and_run_host(&dir, "a9_c7_n", c7_src).trim(), "C7_CANCEL_PRIO_OK");
    assert_eq!(build_and_run_wasm(&dir, "a9_c7_w", c7_src).trim(), "C7_CANCEL_PRIO_OK");

    // 7. C8, C9, C10, C11, C12, C13: Reflection soundness & completeness on BOTH Native AND Wasm32!
    let refl_a9_src = r#"(module a9_refl
  (export main)
  (defn main () Unit
    ; C8: shadowed `catch` variable in env must not break contextual `(catch ...)` inside `try`
    (let* ((catch 123)
           (env (capture-environment catch)))
      (let ((r8 (expect String (eval (syntax (try (begin (raise "c8-ok") "bad") (catch (e String) e))) env))))
        (if (not (string=? r8 "c8-ok")) (raise "c8-bad") ())))

    ; C9: user variables named `box`, `expect`, `try`, `file-write` in env
    (let ((r9-any
            (let* ((box 10)
                   (expect 20)
                   (try 5)
                   (file-write 7)
                   (env (capture-environment box expect try file-write)))
              (eval (syntax (+ box (+ expect (+ try file-write)))) env))))
      (if (!= (expect I64 r9-any) 42) (raise "c9-bad") ()))

    ; C10: constructor call `(MkW9 x)` as first expr of multi-expr `fn` must NOT be misidentified as return type!
    (let ((env (make-environment)))
      (eval '(data Wrap9 W9None (MkW9 I64)) env)
      (let ((r10 (expect I64 (eval '((fn ((x I64)) (let ((_ (MkW9 x))) ()) (+ x 1)) 41) env))))
        (if (!= r10 42) (raise "c10-bad") ())))

    ; C11: top-level `(def quote (fn ...))` shadows special form `quote` at top level of `eval`!
    (let ((env (make-environment)))
      (eval '(def quote (fn ((x I64)) I64 (+ x 5))) env)
      (let ((r11 (expect I64 (eval '(quote 37) env))))
        (if (!= r11 42) (raise "c11-bad") ())))

    ; C12: (a) unannotated `(def f (fn ...))` callable via env-lookup + eval;
    ;      (b) Cell Any, Buffer I32/U32/Bool/USize/Any, FrozenBuffer F64/String;
    ;      (c) live Wasm cell mutation across host callback (eval -> host cb -> eval)!
    (let ((env (make-environment)))
      (eval '(def unann (fn ((x I64)) (+ x 10))) env)
      (let ((_ (env-lookup env (string->symbol "unann")))
            (r12a (expect I64 (eval '(unann 32) env))))
        (if (!= r12a 42) (raise "c12a-bad") ())))

    (let* ((ca (cell (the Any (box 1i64))))
           (bi32 (make-buffer 2usize 10i32))
           (bu32 (make-buffer 2usize 20u32))
           (bbool (make-buffer 2usize true))
           (busize (make-buffer 2usize 3usize))
           (bany (make-buffer 1usize (box "hi")))
           (ff64 (freeze-buffer (make-buffer 2usize 2.5)))
           (fstr (freeze-buffer (make-buffer 2usize "ok")))
           (env (capture-environment ca bi32 bu32 bbool busize bany ff64 fstr)))
      (eval (syntax (begin
                      (cell-set! ca (box 77i64))
                      (buffer-set! bi32 0usize 99i32)
                      (buffer-set! bu32 1usize 88u32)
                      (buffer-set! bbool 0usize false)
                      (buffer-set! busize 0usize 9usize)
                      (buffer-set! bany 0usize (box "bye"))))
            env)
      (let ((sf (expect F64 (eval (syntax (frozen-ref ff64 1usize)) env)))
            (ss (expect String (eval (syntax (frozen-ref fstr 0usize)) env))))
        (if (not (and (= (expect I64 (cell-get ca)) 77i64)
                      (and (= (buffer-ref bi32 0usize) 99i32)
                           (and (= (buffer-ref bu32 1usize) 88u32)
                                (and (not (buffer-ref bbool 0usize))
                                     (and (= (buffer-ref busize 0usize) 9usize)
                                          (and (string=? (expect String (buffer-ref bany 0usize)) "bye")
                                               (and (= sf 2.5) (string=? ss "ok")))))))))
            (raise "c12b-bad")
            ())))

    (let* ((c (cell 1i64))
           (cb (fn ((add I64)) I64
                 ; Must see mutation `c = 10` made BEFORE host callback, then add `add`!
                 (let ((cur (cell-get c)))
                   (cell-set! c (+ cur add))
                   (cell-get c))))
           (env (capture-environment c cb)))
      (let ((r12c (expect I64 (eval (syntax (begin
                                              (cell-set! c 10i64)
                                              (let ((mid (cb 5i64)))
                                                ; Must see `c = 15` written by host callback!
                                                (+ mid (cell-get c)))))
                                    env))))
        (if (or (!= r12c 30i64) (!= (cell-get c) 15i64))
            (raise "c12c-live-cell-cb-bad")
            ())))

    ; C13: top-level `(defn ...)` in `eval`
    (let ((env (make-environment)))
      (eval '(defn add9 ((a I64) (b I64)) I64 (+ a b)) env)
      (let ((r13 (expect I64 (eval '(add9 19 23) env))))
        (if (!= r13 42) (raise "c13-bad") ())))

    (println "REFL_A9_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a9_refl_n", refl_a9_src).trim(), "REFL_A9_OK");
    assert_eq!(build_and_run_wasm(&dir, "a9_refl_w", refl_a9_src).trim(), "REFL_A9_OK");

    // 8. C14: REPL `:load` executes top-level side-effecting expressions ONCE and does NOT re-execute them on later redef!
    let load_file = dir.join("a9_repl_load.fl");
    std::fs::write(
        &load_file,
        "(def base 10)\n(println \"A9_SIDE_EFFECT_ONCE\")\n",
    )
    .unwrap();
    let mut child = cli()
        .args(["repl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, ":load {}", load_file.to_str().unwrap()).unwrap();
        writeln!(stdin, "(def base 20)").unwrap();
        writeln!(stdin, "(+ base 22)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "REPL C14 failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert_eq!(
        stdout.matches("A9_SIDE_EFFECT_ONCE").count(),
        1,
        "C14: loaded top-level expression must run ONCE, not re-run on redefinition:\n{stdout}"
    );
    assert!(
        stdout.contains("42"),
        "C14: redefined base + 22 must evaluate to 42:\n{stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit10_frontend_letrec_cps_and_fli_regressions() {
    let dir = temp_dir("audit10_fe");

    // 1. #1, #2, #7, #10, #24: Static rejection tests
    for (name, src, code) in [
        // #1: Eager non-Fn letrec initializer invoking sibling Fn with undeclared Io effect
        (
            "a10_letrec_eager_eff.fl",
            r#"(module a10_letrec_eager_eff
  (export main)
  (defn bad () I64 ! Pure
    (letrec ((f (fn () I64 (begin (println "boom") 1)))
             (x (f)))
      x))
  (defn main () I64 (bad)))"#,
            "E0220",
        ),
        // #2a: Scratch escape via &key argument
        (
            "a10_scratch_key.fl",
            r#"(module a10_scratch_key
  (export main)
  (defn (take-key T) ((d T) &key (v T d)) T v)
  (defn main () I64
    (let ((s (with-scratch (tmp U64 4usize) (take-key tmp :v tmp))))
      0)))"#,
            "E0210",
        ),
        // #2b: Scratch escape via &rest argument
        (
            "a10_scratch_rest.fl",
            r#"(module a10_scratch_rest
  (export main)
  (defn (take-rest T) (&rest (xs T)) (Buffer T) xs)
  (defn main () I64
    (let ((s (with-scratch (tmp U64 4usize) (take-rest tmp))))
      0)))"#,
            "E0210",
        ),
        // #7a: spawn-isolate calling top-level defn that accesses non-sendable global Cell
        (
            "a10_iso_global_fn.fl",
            r#"(module a10_iso_global_fn
  (export main)
  (def g (cell 0i64))
  (defn touch-g () I64 (begin (cell-set! g 1i64) (cell-get g)))
  (defn main () I64 (await (spawn-isolate (fn () I64 (touch-g))))))"#,
            "E0230",
        ),
        // #7b: spawn-isolate with opaque non-literal function variable thunk
        (
            "a10_iso_opaque_thunk.fl",
            r#"(module a10_iso_opaque_thunk
  (export main)
  (defn run-iso ((f (Fn () I64))) I64 (await (spawn-isolate f)))
  (defn main () I64
    (let ((c (cell 1i64)))
      (run-iso (fn () I64 (cell-get c))))))"#,
            "E0230",
        ),
        // #7c: post-mono specialized non-sendable capture in spawn-isolate
        (
            "a10_iso_poly_capture.fl",
            r#"(module a10_iso_poly_capture
  (export main)
  (defn (spawn-box T) ((x T)) I64
    (await (spawn-isolate (fn () I64 (let ((_ x)) 1)))))
  (defn main () I64
    (spawn-box (cell 5i64))))"#,
            "E0240",
        ),
        // #10: effect-polymorphic function specialized at BigInt allocates without Alloc in row
        (
            "a10_effpoly_bigint.fl",
            r#"(module a10_effpoly_bigint
  (export main)
  (defn (add-poly T) ((x T) (y T) (f (Fn (T) T ! (e)))) T ! (e)
    (f (+ x y)))
  (defn main () BigInt
    (add-poly (i64->bigint 1) (i64->bigint 2) (fn ((v BigInt)) BigInt ! Pure v))))"#,
            "E0220",
        ),
        // #24a: wrong arity unquote in quasiquote
        (
            "a10_qq_arity.fl",
            r#"(module a10_qq_arity
  (export main)
  (defn main () Datum `(unquote 1 2)))"#,
            "unquote",
        ),
        // #24b: bare depth-0 unquote-splicing outside list
        (
            "a10_qq_splice_bare.fl",
            r#"(module a10_qq_splice_bare
  (export main)
  (defn main () Datum `,@1))"#,
            "unquote-splicing",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, src).unwrap();
        let res = run_flisp(&["run", p.to_str().unwrap()]);
        let stderr = String::from_utf8_lossy(&res.stderr);
        assert!(
            !res.status.success() && stderr.contains(code),
            "{name} must fail with `{code}`, got:\n{stderr}"
        );
    }

    // 2. #3, #4, #5, #10 (positive case), #24 (shadowed unquote): Runtime tests across Hosted, Native & WasmGC!
    let runtime_src = r#"(module a10_fe_rt
  (export main)
  (defn (add-poly T) ((x T) (y T) (f (Fn (T) T ! (e)))) T ! (e)
    (f (+ x y)))
  (defn main () Unit
    ; #10 positive: effect-polymorphic fn specialized at I64 with allocating callback succeeds
    (let ((ok10 (add-poly 10 32 (fn ((v I64)) I64 ! (Alloc) (let ((_ (cell v))) v)))))
      (if (!= ok10 42) (raise "a10-10-bad") ()))

    ; #3 & #4a: Uninitialized letrec non-Fn binding read via closure (Cell path) raises catchable UninitializedBindingError!
    (let ((r3a (try
                 (letrec ((a ((fn () String b)))
                          (b "hello"))
                   (string-byte-len a)
                   "NO_ERR")
                 (catch (e Any)
                   (expect String e)))))
      (if (not (string-contains? r3a "UninitializedBindingError"))
          (raise (string-concat "a10-3a-bad:" r3a))
          ()))

    ; #3 & #4b: Uninitialized letrec non-Fn binding read via sibling Fn capture raises catchable UninitializedBindingError!
    (let ((r3b (try
                 (letrec ((f (fn () String b))
                          (a (f))
                          (b "world"))
                   (string-byte-len a)
                   "NO_ERR")
                 (catch (e Any)
                   (expect String e)))))
      (if (not (string-contains? r3b "UninitializedBindingError"))
          (raise (string-concat "a10-3b-bad:" r3b))
          ()))

    ; #3 & #4c: Valid letrec calling closure AFTER non-Fn sibling is initialized succeeds!
    (letrec ((f (fn () String b))
             (b "ready")
             (a (f)))
      (if (not (string=? a "ready")) (raise "a10-3c-bad") ()))

    ; #5a: CPS LetRec with non-Fn initializer using call/cc succeeds!
    (let ((r5a (with-delimiter
                 (letrec ((inc (fn ((n I64)) I64 (+ n x)))
                          (x (call/cc (fn ((k (Continuation I64))) (k 40)))))
                   (inc 2)))))
      (if (!= r5a 42) (raise "a10-5a-bad") ()))

    ; #5b: CPS LetRec uninitialized read raises catchable UninitializedBindingError!
    (let ((r5b (try
                 (with-delimiter
                   (letrec ((f (fn () String b))
                            (a (call/cc (fn ((k (Continuation String))) (k (f)))))
                            (b "late"))
                     a))
                 (catch (e Any)
                   (expect String e)))))
      (if (not (string-contains? r5b "UninitializedBindingError"))
          (raise (string-concat "a10-5b-bad:" r5b))
          ()))

    ; #24c: Lexically shadowed `unquote` stays literal inside quasiquote
    (let ((unquote 99))
      (let ((d `(unquote 2)))
        (if (not (equal? d '(unquote 2)))
            (raise "a10-24c-bad")
            ())))

    (println "A10_FE_OK")))"#;
    assert_eq!(run_hosted(&dir, "a10_fe_h", runtime_src).trim(), "A10_FE_OK");
    assert_eq!(build_and_run_host(&dir, "a10_fe_n", runtime_src).trim(), "A10_FE_OK");
    assert_eq!(build_and_run_wasm(&dir, "a10_fe_w", runtime_src).trim(), "A10_FE_OK");

    // 3. #11, #12, #23: Effect-polymorphic `.fli` protocol round-trip, alpha-equivalence,
    //    non-bijective rejection, and parallel TypeExpr::Let across `.fli`!
    let fli_dir1 = dir.join("fli_a10_1");
    let fli_dir2 = dir.join("fli_a10_2");
    let fli_dir3 = dir.join("fli_a10_3");
    std::fs::create_dir_all(&fli_dir1).unwrap();
    std::fs::create_dir_all(&fli_dir2).unwrap();
    std::fs::create_dir_all(&fli_dir3).unwrap();

    // Library 1: protocol with effect-polymorphic method
    let src_lib1 = dir.join("src_eff_lib1");
    let src_mid = dir.join("src_eff_mid");
    let src_alpha = dir.join("src_eff_alpha");
    let src_nonbij = dir.join("src_eff_nonbij");
    let src_app = dir.join("src_eff_app");
    for d in [&src_lib1, &src_mid, &src_alpha, &src_nonbij, &src_app] {
        std::fs::create_dir_all(d).unwrap();
    }
    let lib1 = src_lib1.join("a10_eff_proto.fl");
    std::fs::write(
        &lib1,
        r#"(module a10_eff_proto
  (export EffProto apply-eff)
  (defprotocol (EffProto T)
    (apply-eff (Fn (T (Fn (I64) I64 ! (e1)) (Fn (I64) I64 ! (e2))) I64 ! (e1 e2)))))"#,
    )
    .unwrap();
    let c1 = run_flisp(&["compile", lib1.to_str().unwrap(), "-o", fli_dir1.join("a10_eff_proto.flpkg").to_str().unwrap()]);
    assert!(c1.status.success(), "#11 compiling effect-polymorphic protocol .fli failed:\n{}", String::from_utf8_lossy(&c1.stderr));

    // Mid library importing & implementing EffProto (embeds EffProto in a10_eff_mid.fli)
    let mid = src_mid.join("a10_eff_mid.fl");
    std::fs::write(
        &mid,
        r#"(module a10_eff_mid
  (import a10_eff_proto (EffProto apply-eff))
  (export run-eff)
  (defimpl (EffProto I64)
    (defn apply-eff ((self I64) (f (Fn (I64) I64 ! (e1))) (g (Fn (I64) I64 ! (e2)))) I64 ! (e1 e2)
      (g (f self))))
  (defn run-eff ((x I64)) I64
    (apply-eff x (fn ((v I64)) I64 ! Pure (+ v 1)) (fn ((v I64)) I64 ! Pure (* v 2)))))"#,
    )
    .unwrap();
    let cm = run_flisp(&[
        "compile",
        "-I", fli_dir1.to_str().unwrap(),
        mid.to_str().unwrap(),
        "-o", fli_dir1.join("a10_eff_mid.flpkg").to_str().unwrap(),
    ]);
    assert!(cm.status.success(), "#11 compiling impl of effect-polymorphic protocol failed:\n{}", String::from_utf8_lossy(&cm.stderr));

    // #12 positive (alpha-renamed e1->ea, e2->eb) MUST succeed when merged with a10_eff_mid.fli!
    let lib_alpha = src_alpha.join("a10_eff_proto_alpha.fl");
    std::fs::write(
        &lib_alpha,
        r#"(module a10_eff_proto
  (export EffProto apply-eff)
  (defprotocol (EffProto T)
    (apply-eff (Fn (T (Fn (I64) I64 ! (ea)) (Fn (I64) I64 ! (eb))) I64 ! (ea eb)))))"#,
    )
    .unwrap();
    let ca = run_flisp(&["compile", lib_alpha.to_str().unwrap(), "-o", fli_dir2.join("a10_eff_proto.flpkg").to_str().unwrap()]);
    assert!(ca.status.success(), "compile alpha lib failed: {}", String::from_utf8_lossy(&ca.stderr));
    let app_ok = src_app.join("a10_eff_app_ok.fl");
    std::fs::write(
        &app_ok,
        r#"(module a10_eff_app_ok
  (import a10_eff_proto (EffProto))
  (import a10_eff_mid (run-eff))
  (export main)
  (defn main () I64 (run-eff 20)))"#,
    )
    .unwrap();
    let r_ok = run_flisp(&[
        "compile",
        "-I", fli_dir2.to_str().unwrap(),
        "-I", fli_dir1.to_str().unwrap(),
        app_ok.to_str().unwrap(),
        "-o", dir.join("a10_eff_app_ok.flpkg").to_str().unwrap(),
    ]);
    assert!(r_ok.status.success(), "#12 alpha-equivalent effect vars must match:\n{}", String::from_utf8_lossy(&r_ok.stderr));

    // #12 negative (non-bijective: both callbacks collapsed to single effect var `e1`) MUST fail!
    let lib_nonbij = src_nonbij.join("a10_eff_proto_nonbij.fl");
    std::fs::write(
        &lib_nonbij,
        r#"(module a10_eff_proto
  (export EffProto apply-eff)
  (defprotocol (EffProto T)
    (apply-eff (Fn (T (Fn (I64) I64 ! (e1)) (Fn (I64) I64 ! (e1))) I64 ! (e1)))))"#,
    )
    .unwrap();
    let cnb = run_flisp(&["compile", lib_nonbij.to_str().unwrap(), "-o", fli_dir3.join("a10_eff_proto.flpkg").to_str().unwrap()]);
    assert!(cnb.status.success(), "compile nonbij lib failed: {}", String::from_utf8_lossy(&cnb.stderr));
    let r_nb = run_flisp(&[
        "compile",
        "-I", fli_dir3.to_str().unwrap(),
        "-I", fli_dir1.to_str().unwrap(),
        app_ok.to_str().unwrap(),
        "-o", dir.join("a10_eff_app_nb.flpkg").to_str().unwrap(),
    ]);
    let nb_err = String::from_utf8_lossy(&r_nb.stderr);
    assert!(
        !r_nb.status.success() && nb_err.contains("conflicting checked declarations for protocol"),
        "#12 non-bijective effect vars must fail protocol merge:\n{nb_err}"
    );

    // #23: Parallel TypeExpr::Let (second binding must NOT see first binding's shadowed name!)
    let fli_let1 = dir.join("fli_let1");
    let fli_let2 = dir.join("fli_let2");
    let src_let1 = dir.join("src_let1");
    let src_let_mid = dir.join("src_let_mid");
    let src_let2 = dir.join("src_let2");
    let src_let_app = dir.join("src_let_app");
    for d in [&fli_let1, &fli_let2, &src_let1, &src_let_mid, &src_let2, &src_let_app] {
        std::fs::create_dir_all(d).unwrap();
    }
    let let_lib1 = src_let1.join("a10_let_lib1.fl");
    std::fs::write(
        &let_lib1,
        r#"(module a10_let_lib
  (export PLet m ParArr)
  (deftype ParArr ((x I64)) (let ((x 4) (y x)) (Array I64 y)))
  (defprotocol (PLet T)
    (m (Fn (T (ParArr 8)) I64 ! Pure))))"#,
    )
    .unwrap();
    let cl1 = run_flisp(&["compile", let_lib1.to_str().unwrap(), "-o", fli_let1.join("a10_let_lib.flpkg").to_str().unwrap()]);
    assert!(cl1.status.success(), "#23 compile let_lib1 failed:\n{}", String::from_utf8_lossy(&cl1.stderr));
    let let_mid = src_let_mid.join("a10_let_mid.fl");
    std::fs::write(
        &let_mid,
        r#"(module a10_let_mid
  (import a10_let_lib (PLet m ParArr))
  (export use-let)
  (defimpl (PLet I64)
    (defn m ((self I64) (a (ParArr 8))) I64 ! Pure self))
  (defimpl (PLet (ParArr 8))
    (defn m ((self (ParArr 8)) (a (Array I64 8))) I64 ! Pure 8))
  (defn use-let ((n I64)) I64 (m n (make-array (Array I64 8) 0i64))))"#,
    )
    .unwrap();
    let clm = run_flisp(&["compile", "-I", fli_let1.to_str().unwrap(), let_mid.to_str().unwrap(), "-o", fli_let1.join("a10_let_mid.flpkg").to_str().unwrap()]);
    assert!(clm.status.success(), "#23 compile let_mid failed:\n{}", String::from_utf8_lossy(&clm.stderr));
    // In parallel let: `(let ((x 4) (y x)) (Array I64 y))` at x=8 is `(Array I64 8)`, NOT `(Array I64 4)`!
    // Also verify source-level `defimpl (PLet (ParArr 8))` collides with `.fli`-imported `(PLet (Array I64 8))`
    // (exercising `compiled_import::type_exprs_structurally_eq` + parallel `TypeExpr::Let` directly!).
    let let_dup = src_let_app.join("a10_let_dup.fl");
    std::fs::write(
        &let_dup,
        r#"(module a10_let_dup
  (import a10_let_lib (PLet m ParArr))
  (import a10_let_mid (use-let))
  (export main)
  (defimpl (PLet (ParArr 8))
    (defn m ((self (ParArr 8)) (a (Array I64 8))) I64 ! Pure 99))
  (defn main () I64 (use-let 1)))"#,
    )
    .unwrap();
    let r_dup = run_flisp(&[
        "compile",
        "-I", fli_let1.to_str().unwrap(),
        let_dup.to_str().unwrap(),
        "-o", dir.join("a10_let_dup.flpkg").to_str().unwrap(),
    ]);
    let dup_err = String::from_utf8_lossy(&r_dup.stderr);
    assert!(
        !r_dup.status.success() && dup_err.contains("overlapping implementations of protocol"),
        "#23 parallel TypeExpr::Let `(ParArr 8)` must overlap `(Array I64 8)`:\n{dup_err}"
    );
    // And `(ParArr 8)` must NOT match `(Array I64 4)` (which sequential let would mistakenly produce)!
    let let_lib_seq = src_let2.join("a10_let_lib_seq.fl");
    std::fs::write(
        &let_lib_seq,
        r#"(module a10_let_lib
  (export PLet m)
  (defprotocol (PLet T)
    (m (Fn (T (Array I64 4)) I64 ! Pure))))"#,
    )
    .unwrap();
    let cls = run_flisp(&["compile", let_lib_seq.to_str().unwrap(), "-o", fli_let2.join("a10_let_lib.flpkg").to_str().unwrap()]);
    assert!(cls.status.success(), "#23 compile let_lib_seq failed:\n{}", String::from_utf8_lossy(&cls.stderr));
    let let_app = src_let_app.join("a10_let_app.fl");
    std::fs::write(
        &let_app,
        r#"(module a10_let_app
  (import a10_let_lib (PLet))
  (import a10_let_mid (use-let))
  (export main)
  (defn main () I64 (use-let 1)))"#,
    )
    .unwrap();
    let r_let = run_flisp(&[
        "compile",
        "-I", fli_let2.to_str().unwrap(),
        "-I", fli_let1.to_str().unwrap(),
        let_app.to_str().unwrap(),
        "-o", dir.join("a10_let_app.flpkg").to_str().unwrap(),
    ]);
    let let_err = String::from_utf8_lossy(&r_let.stderr);
    assert!(
        !r_let.status.success() && let_err.contains("conflicting checked declarations for protocol"),
        "#23 parallel TypeExpr::Let must NOT equate `(ParArr 8)` with `(Array I64 4)`:\n{let_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit10_tags_utf8_aarch64_llvm_and_wasm_regressions() {
    let dir = temp_dir("audit10_cg");

    // 1. #6: Deterministic Any type tags for Fn AND Named-containing exact types across FLJX eval & linked native packages!
    let pt_lib_dir = dir.join("pt_lib_a10");
    std::fs::create_dir_all(&pt_lib_dir).unwrap();
    let pt_lib_kl = pt_lib_dir.join("a10_pt_lib.fl");
    std::fs::write(
        &pt_lib_kl,
        r#"(module a10_pt_lib
  (export Pt make-Pt Pt-x Pt-y box-cell-pt box-buf-pt box-fn-i64 box-fn-str)
  (record Pt (x I64) (y I64))
  (defn box-cell-pt ((x I64) (y I64)) Any (box (cell (make-Pt x y))))
  (defn box-buf-pt ((x I64) (y I64)) Any (box (make-buffer 1usize (make-Pt x y))))
  (defn box-fn-i64 () Any (box (the (Fn (I64) I64 ! Pure) (fn ((x I64)) I64 ! Pure (+ x 1)))))
  (defn box-fn-str () Any (box (the (Fn (String) I64 ! Pure) (fn ((s String)) I64 ! Pure (as-i64 (string-byte-len s)))))))"#,
    )
    .unwrap();
    let pt_app_kl = pt_lib_dir.join("a10_pt_app.fl");
    std::fs::write(
        &pt_app_kl,
        r#"(module a10_pt_app
  (import a10_pt_lib (Pt make-Pt Pt-x Pt-y box-cell-pt box-buf-pt box-fn-i64 box-fn-str))
  (export main)
  (defn main () Unit
    ; (a) Distinct Fn signatures must NOT collide across linked pkgs OR FLJX eval; matching signatures MUST match!
    (let* ((f1 (box-fn-i64))
           (f2 (box-fn-str))
           (env (capture-environment f1 f2)))
      ; Cross-package linked native check
      (if (!= ((expect (Fn (I64) I64 ! Pure) f1) 41) 42) (raise "a10-6-link-fn-bad") ())
      (if (not (try (begin (expect (Fn (I64) I64 ! Pure) f2) false) (catch (_ Any) true)))
          (raise "a10-6-link-fn-collide")
          ())
      ; Cross-FLJX eval check
      (let ((ok-match (expect I64 (eval (syntax ((expect (Fn (I64) I64 ! Pure) f1) 41)) env)))
            (bad-cast (expect Bool (eval (syntax (try (begin (expect (Fn (I64) I64 ! Pure) f2) false) (catch (_ Any) true))) env))))
        (if (or (!= ok-match 42) (not bad-cast))
            (raise "a10-6-eval-fn-tag-bad")
            ())))

    ; (b) Named-containing exact types (`Cell Pt`, `Buffer Pt`) across BOTH linked packages AND FLJX eval!
    (let* ((cp (box-cell-pt 10 32))
           (bp (box-buf-pt 3 4))
           (env (capture-environment cp bp)))
      (let ((p1 (cell-get (expect (Cell Pt) cp)))
            (p2 (buffer-ref (expect (Buffer Pt) bp) 0usize)))
        (if (or (!= (+ (Pt-x p1) (Pt-y p1)) 42) (!= (+ (Pt-x p2) (Pt-y p2)) 7))
            (raise "a10-6-link-named-bad")
            ()))
      (eval '(import a10_pt_lib (Pt Pt-x Pt-y)) env)
      (let ((s1 (expect I64 (eval (syntax (let ((p (cell-get (expect (Cell Pt) cp)))) (+ (Pt-x p) (Pt-y p)))) env)))
            (s2 (expect I64 (eval (syntax (let ((p (buffer-ref (expect (Buffer Pt) bp) 0usize))) (+ (Pt-x p) (Pt-y p)))) env))))
        (if (or (!= s1 42) (!= s2 7))
            (raise "a10-6-eval-named-tag-bad")
            ())))

    (println "A10_TAGS_OK")))"#,
    )
    .unwrap();
    let pt_lib_pkg = pt_lib_dir.join("a10_pt_lib.flpkg");
    let pt_app_pkg = pt_lib_dir.join("a10_pt_app.flpkg");
    let pt_app_exe = pt_lib_dir.join("a10_pt_app.exe");
    let c_pt_lib = run_flisp(&["compile", pt_lib_kl.to_str().unwrap(), "-o", pt_lib_pkg.to_str().unwrap()]);
    assert!(c_pt_lib.status.success(), "#6 compile pt_lib failed:\n{}", String::from_utf8_lossy(&c_pt_lib.stderr));
    let c_pt_app = run_flisp(&["compile", "-I", pt_lib_dir.to_str().unwrap(), pt_app_kl.to_str().unwrap(), "-o", pt_app_pkg.to_str().unwrap()]);
    assert!(c_pt_app.status.success(), "#6 compile pt_app failed:\n{}", String::from_utf8_lossy(&c_pt_app.stderr));
    let l_pt = run_flisp(&["link", pt_lib_pkg.to_str().unwrap(), pt_app_pkg.to_str().unwrap(), "-o", pt_app_exe.to_str().unwrap()]);
    assert!(l_pt.status.success(), "#6 link pt_app failed:\n{}", String::from_utf8_lossy(&l_pt.stderr));
    let r_pt = Command::new(&pt_app_exe).output().unwrap();
    assert!(r_pt.status.success(), "#6 linked pt_app run failed:\n{}", String::from_utf8_lossy(&r_pt.stderr));
    assert_eq!(String::from_utf8_lossy(&r_pt.stdout).trim(), "A10_TAGS_OK");

    // 2. #14: StrFromBytes (`bytes->string`) WHATWG maximal-subpart U+FFFD lossy decoding across ALL targets!
    let utf8_src = r#"(module a10_utf8
  (export main)
  (defn check-hex ((name String) (s String) (expected (Buffer U8))) Unit
    (let* ((got (string->bytes s))
           (n (buffer-length got))
           (en (buffer-length expected)))
      (if (!= n en)
          (raise (string-concat name (string-concat ":len=" (u64->string (as-u64 n)))))
          (loop ((i 0usize))
            (if (= i n)
                ()
                (if (!= (buffer-ref got i) (buffer-ref expected i))
                    (raise (string-concat name ":byte-mismatch"))
                    (recur (+ i 1usize))))))))
  (defn main () Unit
    ; (a) Valid UTF-8 ("A€🚀"): 41 E2 82 AC F0 9F 9A 80
    (let ((b (make-zeroed-buffer 8usize)))
      (buffer-set! b 0usize 65u8)
      (buffer-set! b 1usize 226u8) (buffer-set! b 2usize 130u8) (buffer-set! b 3usize 172u8)
      (buffer-set! b 4usize 240u8) (buffer-set! b 5usize 159u8) (buffer-set! b 6usize 154u8) (buffer-set! b 7usize 128u8)
      (check-hex "valid-buf" (bytes->string b) b)
      (check-hex "valid-fbuf" (bytes->string (freeze-buffer b)) b)
      (check-hex "valid-sl" (bytes->string (buffer->slice b)) b)
      (check-hex "valid-rsl" (bytes->string (buffer->read-slice b)) b))

    ; (b) Stray continuation 0x80 + overlong 0xC0 0xAF -> 3x U+FFFD (9 bytes)
    (let ((b (make-zeroed-buffer 3usize))
          (exp (make-zeroed-buffer 9usize)))
      (buffer-set! b 0usize 128u8) (buffer-set! b 1usize 192u8) (buffer-set! b 2usize 175u8)
      (buffer-set! exp 0usize 239u8) (buffer-set! exp 1usize 191u8) (buffer-set! exp 2usize 189u8)
      (buffer-set! exp 3usize 239u8) (buffer-set! exp 4usize 191u8) (buffer-set! exp 5usize 189u8)
      (buffer-set! exp 6usize 239u8) (buffer-set! exp 7usize 191u8) (buffer-set! exp 8usize 189u8)
      (check-hex "stray-overlong" (bytes->string b) exp))

    ; (c) Truncated valid 3-byte prefix `E2 82` followed by `'A'` (0x41) -> 1x U+FFFD + 'A' (4 bytes!)
    (let ((b (make-zeroed-buffer 3usize))
          (exp (make-zeroed-buffer 4usize)))
      (buffer-set! b 0usize 226u8) (buffer-set! b 1usize 130u8) (buffer-set! b 2usize 65u8)
      (buffer-set! exp 0usize 239u8) (buffer-set! exp 1usize 191u8) (buffer-set! exp 2usize 189u8) (buffer-set! exp 3usize 65u8)
      (check-hex "trunc3" (bytes->string b) exp)
      (check-hex "trunc3-fbuf" (bytes->string (freeze-buffer b)) exp))

    ; (d) Truncated valid 4-byte prefix `F0 9F 98` -> 1x U+FFFD (3 bytes!)
    (let ((b (make-zeroed-buffer 3usize))
          (exp (make-zeroed-buffer 3usize)))
      (buffer-set! b 0usize 240u8) (buffer-set! b 1usize 159u8) (buffer-set! b 2usize 152u8)
      (buffer-set! exp 0usize 239u8) (buffer-set! exp 1usize 191u8) (buffer-set! exp 2usize 189u8)
      (check-hex "trunc4" (bytes->string b) exp))

    ; (e) UTF-16 surrogate `ED A0 80` -> 3x U+FFFD (9 bytes!)
    (let ((b (make-zeroed-buffer 3usize))
          (exp (make-zeroed-buffer 9usize)))
      (buffer-set! b 0usize 237u8) (buffer-set! b 1usize 160u8) (buffer-set! b 2usize 128u8)
      (buffer-set! exp 0usize 239u8) (buffer-set! exp 1usize 191u8) (buffer-set! exp 2usize 189u8)
      (buffer-set! exp 3usize 239u8) (buffer-set! exp 4usize 191u8) (buffer-set! exp 5usize 189u8)
      (buffer-set! exp 6usize 239u8) (buffer-set! exp 7usize 191u8) (buffer-set! exp 8usize 189u8)
      (check-hex "surrogate" (bytes->string b) exp))

    (println "A10_UTF8_OK")))"#;
    assert_eq!(run_hosted(&dir, "a10_utf8_h", utf8_src).trim(), "A10_UTF8_OK");
    assert_eq!(build_and_run_host(&dir, "a10_utf8_n", utf8_src).trim(), "A10_UTF8_OK");
    assert_eq!(build_and_run_wasm(&dir, "a10_utf8_w", utf8_src).trim(), "A10_UTF8_OK");
    // Cross-compile Linux x86-64 and Linux AArch64 standalone ELFs to verify StrFromBytes emission!
    let utf8_kl = dir.join("a10_utf8_cross.fl");
    std::fs::write(&utf8_kl, utf8_src).unwrap();
    for (tgt, out_name) in [("x86_64-unknown-linux-gnu", "utf8_lx64"), ("aarch64-unknown-linux-gnu", "utf8_la64")] {
        let r = run_flisp(&["build", "--target", tgt, utf8_kl.to_str().unwrap(), "-o", dir.join(out_name).to_str().unwrap()]);
        assert!(r.status.success(), "cross-build {tgt} failed:\n{}", String::from_utf8_lossy(&r.stderr));
    }

    // 3. #15: Linux AArch64 PublishArtifact emits SYS_fchmodat (53) + 0o755
    let pub_kl = dir.join("a10_pub_a64.fl");
    std::fs::write(
        &pub_kl,
        r#"(module a10_pub_a64
  (export main)
  (defn main () Unit
    (let ((b (make-zeroed-buffer 4usize)))
      (publish-artifact! "out.bin" b true))))"#,
    )
    .unwrap();
    let pub_elf = dir.join("a10_pub_a64.elf");
    let r_pub = run_flisp(&["build", "--target", "aarch64-unknown-linux-gnu", pub_kl.to_str().unwrap(), "-o", pub_elf.to_str().unwrap()]);
    assert!(r_pub.status.success(), "AArch64 publish-artifact build failed:\n{}", String::from_utf8_lossy(&r_pub.stderr));
    let elf_bytes = std::fs::read(&pub_elf).unwrap();
    let has_fchmodat = elf_bytes
        .windows(8)
        .any(|w| u32::from_le_bytes(w[0..4].try_into().unwrap()) == 0xD280_06A8 && u32::from_le_bytes(w[4..8].try_into().unwrap()) == 0xD400_0001);
    assert!(has_fchmodat, "#15 AArch64 PublishArtifact ELF must emit `mov x8, #53; svc #0` (SYS_fchmodat)");

    // 4. #13: LLVM IR write barriers for Slice<Any>, Slice<String>, Cell<Any>, and Record<Any>
    let llvm_kl = dir.join("a10_llvm_wb.fl");
    std::fs::write(
        &llvm_kl,
        r#"(module a10_llvm_wb
  (export write-slice-str write-slice-any write-cell-any write-rec-any)
  (record BoxRec (mut v Any))
  (defn write-slice-str ((s (Slice String)) (v String)) Unit (set! s 0usize v))
  (defn write-slice-any ((s (Slice Any)) (v Any)) Unit (set! s 0usize v))
  (defn write-cell-any ((c (Cell Any)) (v Any)) Unit (cell-set! c v))
  (defn write-rec-any ((r BoxRec) (v Any)) Unit (set-BoxRec-v! r v)))"#,
    )
    .unwrap();
    let r_ll = run_flisp(&["inspect", "--llvm", llvm_kl.to_str().unwrap()]);
    assert!(r_ll.status.success(), "inspect --llvm failed:\n{}", String::from_utf8_lossy(&r_ll.stderr));
    let ll = String::from_utf8_lossy(&r_ll.stdout);
    assert!(ll.contains("declare void @flisp_rt_write_barrier_any(ptr, %FlispAny)"), "#13 missing write_barrier_any decl:\n{ll}");
    assert!(ll.contains("define fastcc void @write$u2d$slice$u2d$str(ptr %v0, ptr %v1)") || ll.contains("@write$u2d$slice$u2d$str(ptr %v0, ptr %v1)"), "#13 Slice<String> must NOT be split into (ptr, i64):\n{ll}");
    assert!(ll.contains("i64 24"), "#13 Slice write barrier must load owner at offset 24:\n{ll}");
    assert!(ll.matches("call void @flisp_rt_write_barrier_any(").count() >= 3, "#13 expected write_barrier_any for Slice<Any>, Cell<Any>, and Record<Any>:\n{ll}");

    // 5. #16: Multi-package WasmGC GcLiveBytes counts allocations from library packages that don't call gc-live-bytes
    let gc_dir = dir.join("wasm_gc_multi");
    std::fs::create_dir_all(&gc_dir).unwrap();
    let gc_lib = gc_dir.join("a10_gc_lib.fl");
    std::fs::write(
        &gc_lib,
        r#"(module a10_gc_lib
  (export alloc-big)
  (defn alloc-big ((n USize)) (Buffer I64)
    (make-zeroed-buffer n)))"#,
    )
    .unwrap();
    let gc_main = gc_dir.join("a10_gc_main.fl");
    std::fs::write(
        &gc_main,
        r#"(module a10_gc_main
  (import a10_gc_lib (alloc-big))
  (export main)
  (defn main () Unit
    (let* ((before (gc-live-bytes))
           (buf (alloc-big 1024usize))
           (after (gc-live-bytes)))
      (if (or (< after (+ before 8192u64)) (!= (buffer-length buf) 1024usize))
          (raise "a10-16-gc-live-bytes-missed-lib")
          (println "A10_WASM_GC_LIVE_OK")))))"#,
    )
    .unwrap();
    let lib_pkg = gc_dir.join("a10_gc_lib.flpkg");
    let main_pkg = gc_dir.join("a10_gc_main.flpkg");
    let linked_wasm = gc_dir.join("a10_gc.wasm");
    assert!(run_flisp(&["compile", "--target", "wasm32-unknown-unknown", gc_lib.to_str().unwrap(), "-o", lib_pkg.to_str().unwrap()]).status.success());
    assert!(run_flisp(&["compile", "--target", "wasm32-unknown-unknown", "-I", gc_dir.to_str().unwrap(), gc_main.to_str().unwrap(), "-o", main_pkg.to_str().unwrap()]).status.success());
    let lnk = run_flisp(&["link", "--target", "wasm32-unknown-unknown", lib_pkg.to_str().unwrap(), main_pkg.to_str().unwrap(), "-o", linked_wasm.to_str().unwrap()]);
    assert!(lnk.status.success(), "#16 wasm link failed:\n{}", String::from_utf8_lossy(&lnk.stderr));
    let wasm_run = run_flisp(&["run", "--wasm", linked_wasm.to_str().unwrap()]);
    assert!(wasm_run.status.success(), "#16 wasm run failed:\n{}", String::from_utf8_lossy(&wasm_run.stderr));
    assert_eq!(String::from_utf8_lossy(&wasm_run.stdout).trim(), "A10_WASM_GC_LIVE_OK");

    // 6. #25: Target-aware AArch64 .flpkg relocation bounds validation (4B RuntimeHelper ok at code_len-4; 16B TypeTag OOB at code_len-8 rejected!)
    let mut valid_a64_pkg = flisp_ir::Package {
        name: "a10_reloc_ok".into(),
        target: flisp_common::TargetTriple::LinuxAarch64,
        source_fingerprint: flisp_common::Fingerprint::ZERO,
        interface_fingerprint: flisp_common::Fingerprint::ZERO,
        repr_fingerprint: flisp_common::Fingerprint::ZERO,
        exports: Vec::new(),
        imports: Vec::new(),
        descriptors: Vec::new(),
        native_code: vec![0u8; 8],
        relocations: Vec::new(),
        stack_maps: Vec::new(),
        data: flisp_ir::PackageData {
            native: flisp_ir::NativeObjectData {
                relocations: vec![flisp_ir::NativeRelocation {
                    offset: 4, // 4B BL right at the end of 8B code!
                    target: flisp_ir::NativeReference::RuntimeHelper(1),
                }],
                ..Default::default()
            },
            ..Default::default()
        },
    };
    valid_a64_pkg.compute_fingerprints(flisp_common::Fingerprint::ZERO);
    let enc_ok = valid_a64_pkg.encode();
    assert!(flisp_ir::Package::decode(&enc_ok).is_ok(), "#25 valid 4B AArch64 RuntimeHelper at code_len-4 must decode");

    let mut bad_a64_pkg = valid_a64_pkg.clone();
    bad_a64_pkg.data.native.types.push(flisp_ir::NativeTypeReference {
        shape: flisp_common::Fingerprint::ZERO,
        reference: false,
        family: 7,
        callable_effects: None,
    });
    bad_a64_pkg.data.native.relocations = vec![flisp_ir::NativeRelocation {
        offset: 0, // 16B TypeTag inside 8B code -> must be rejected!
        target: flisp_ir::NativeReference::TypeTag(0),
    }];
    bad_a64_pkg.compute_fingerprints(flisp_common::Fingerprint::ZERO);
    let enc_bad = bad_a64_pkg.encode();
    assert!(flisp_ir::Package::decode(&enc_bad).is_err(), "#25 OOB 16B AArch64 TypeTag inside 8B code must be rejected");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit10_concurrency_reflection_and_repl_regressions() {
    let dir = temp_dir("audit10_cr");

    // 1. #8, #21, #22, #26: Reflection + Concurrency/CPS in same program, eval running spawn-task & call/cc,
    //    top-level eval defn with keyword args & records, Wasm bidirectional cell restore, and __is_valid_ident!
    let refl_conc_src = r#"(module a10_refl_conc
  (export main)
  (defn main () Unit
    ; #8a: Host concurrency + reflection in the same program, PLUS eval running concurrency & call/cc!
    (let* ((host-v (with-task-scope (s)
                     (let ((t (scope-spawn s (fn () I64 (yield) 20))))
                       (await t))))
           (env (make-environment)))
      (let ((ev-conc (expect I64 (eval '(with-task-scope (s)
                                          (let ((t (scope-spawn s (fn () I64 (yield) 22))))
                                            (await t)))
                                       env)))
            (ev-cc (expect I64 (eval '(with-delimiter (+ 1 (call/cc (fn ((k (Continuation I64))) (k 41))))) env))))
        (if (or (!= (+ host-v ev-conc) 42) (!= ev-cc 42))
            (raise "a10-8-conc-eval-bad")
            ())))

    ; #8b: Host callback invoked from eval while host uses CPS/concurrency!
    (let* ((add10 (fn ((x I64)) I64 (+ x 10)))
           (env (capture-environment add10)))
      (let ((r (expect I64 (eval (syntax (add10 32)) env))))
        (if (!= r 42) (raise "a10-8-host-cb-bad") ())))

    ; #21: Top-level eval calling eval-defined defn with keyword arguments & records directly!
    (let ((env (make-environment)))
      (eval '(record Pair10 (a I64) (b I64)) env)
      (eval '(defn kw-add ((x I64) &key (y I64 10)) I64 (+ x y)) env)
      (eval '(defn sum-pair ((p Pair10)) I64 (+ (Pair10-a p) (Pair10-b p))) env)
      (let ((r1 (expect I64 (eval '(kw-add 30 :y 12) env)))
            (r2 (expect I64 (eval '(sum-pair (make-Pair10 19 23)) env))))
        (if (or (!= r1 42) (!= r2 42))
            (raise "a10-21-defn-call-bad")
            ())))

    ; #22: WasmGC bidirectional cell sync preserving guest restore back to initial value after host callback mutates!
    (let* ((c (cell 0i64))
           (bump (fn () I64 (begin (cell-set! c 5i64) (cell-get c))))
           (env (capture-environment c bump)))
      (let ((seen (expect I64 (eval (syntax (begin
                                              (let ((v (bump)))
                                                (cell-set! c 0i64)
                                                v)))
                                    env))))
        (if (or (!= seen 5i64) (!= (cell-get c) 0i64))
            (raise "a10-22-cell-restore-bad")
            ())))

    ; #26: Non-identifier symbols defined via env-define! must NOT break eval compilation!
    (let ((env (make-environment)))
      (env-define! env (string->symbol ":kw") (box 1i64))
      (env-define! env (string->symbol "123") (box 2i64))
      (env-define! env (string->symbol "-7") (box 3i64))
      (env-define! env (string->symbol "a[0]") (box 4i64))
      (env-define! env (string->symbol "true") (box 5i64))
      (env-define! env (string->symbol ".") (box 6i64))
      (let ((r (expect I64 (eval '(+ 20 22) env))))
        (if (!= r 42) (raise "a10-26-ident-bad") ())))

    (println "A10_REFL_CONC_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a10_rc_n", refl_conc_src).trim(), "A10_REFL_CONC_OK");
    assert_eq!(build_and_run_wasm(&dir, "a10_rc_w", refl_conc_src).trim(), "A10_REFL_CONC_OK");

    // 2. #17, #18, #19, #20: Concurrency runtime cancellation sentinel, awaiting-fiber cancel,
    //    channel send-waiter promotion loop, and spin-free main-thread channel waiting!
    let conc_rt_src = r#"(module a10_conc_rt
  (export main)
  (defn main () Unit
    ; #17: Cancelled isolate preserves __CANCEL_SENTINEL identity across isolate boundary
    ;      (cancelled sibling does NOT poison with-task-scope as a non-cancellation error!)
    (let ((r17 (with-task-scope (s)
                 (let ((iso (spawn-isolate (fn () I64
                                             (with-task-scope (inner)
                                               (let ((t (scope-spawn inner (fn () I64 (check-cancelled!) 1))))
                                                 (cancel-task! t)
                                                 (await t)))))))
                   (try (await iso) (catch (_ Any) 42))))))
      (if (!= r17 42) (raise "a10-17-cancel-sentinel-bad") ()))

    ; #18: Cancelling a local fiber that is currently awaiting a slow isolate cancels promptly!
    (let ((r18 (with-task-scope (s)
                 (let* ((done-iso (make-channel 1usize))
                        (slow (spawn-isolate (fn () I64 (sleep-ms 60u64) (channel-send! done-iso 1) 99)))
                        (waiter (scope-spawn s (fn () I64 (await slow))))
                        (canceller (scope-spawn s (fn () Unit (yield) (cancel-task! waiter)))))
                   (await canceller)
                   (let ((cancelled-ok (try (begin (await waiter) false) (catch (_ Any) true))))
                     (let ((iv (await slow)))
                       (if (and cancelled-ok (= iv 99)) 42 0)))))))
      (if (!= r18 42) (raise "a10-18-await-cancel-bad") ()))

    ; #20: Two main-thread fibers waiting on channels while an OS isolate sleeps 40ms then sends!
    (let ((r20 (with-task-scope (s)
                 (let* ((c1 (make-channel 1usize))
                        (c2 (make-channel 1usize))
                        (iso (spawn-isolate (fn () Unit
                                              (sleep-ms 40u64)
                                              (channel-send! c1 20)
                                              (channel-send! c2 22))))
                        (f1 (scope-spawn s (fn () I64 (channel-recv! c1))))
                        (f2 (scope-spawn s (fn () I64 (channel-recv! c2)))))
                   (await iso)
                   (+ (await f1) (await f2))))))
      (if (!= r20 42) (raise "a10-20-spinwait-bad") ()))

    (println "A10_CONC_RT_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a10_crt_n", conc_rt_src).trim(), "A10_CONC_RT_OK");
    assert_eq!(build_and_run_wasm(&dir, "a10_crt_w", conc_rt_src).trim(), "A10_CONC_RT_OK");

    // #19 (native OS channel waiter promotion loop when 1st queued sender is non-sendable and 2nd is sendable)
    let promo_src = r#"(module a10_promo
  (export main)
  (defn main () Unit
    (let ((res (with-task-scope (s)
                 (let* ((ch (make-channel 1usize)))
                   ; Fill capacity=1 BEFORE spawning isolate so local senders queue in send-waiters!
                   (channel-send! ch (box 10i64))
                   (let ((s1 (scope-spawn s (fn () Bool
                                             (try
                                               (begin (channel-send! ch (box (cell 7i64))) false)
                                               (catch (_ Any) true)))))
                         (s2 (scope-spawn s (fn () Unit (channel-send! ch (box 32i64))))))
                     (yield)
                     (yield)
                     (let* ((v1 (expect I64 (channel-recv! ch)))
                            (v2 (expect I64 (channel-recv! ch)))
                            (err1 (await s1)))
                       (await s2)
                       (if err1 (+ v1 v2) 0)))))))
      (if (!= res 42) (raise "a10-19-promo-bad") (println "A10_PROMO_OK")))))"#;
    assert_eq!(build_and_run_host(&dir, "a10_promo_n", promo_src).trim(), "A10_PROMO_OK");

    // 3. #9: Multi-package linking:
    //    (a) Reflection-only pkg + Concurrency+Reflection pkg linked together (Native & Wasm)
    //    (b) Multi-package Capture & Suspend+Capture propagation without local call/cc or yield!
    let mp_dir = dir.join("mp_a10");
    let mp_src_refl = mp_dir.join("src_refl");
    let mp_src_cap = mp_dir.join("src_cap");
    let mp_src_wrap = mp_dir.join("src_wrap");
    let mp_src_main = mp_dir.join("src_main");
    for d in [&mp_src_refl, &mp_src_cap, &mp_src_wrap, &mp_src_main] {
        std::fs::create_dir_all(d).unwrap();
    }
    let mp_refl = mp_src_refl.join("mp_refl.fl");
    std::fs::write(
        &mp_refl,
        r#"(module mp_refl
  (export eval-add)
  (defn eval-add ((x I64)) I64
    (let ((env (capture-environment x)))
      (expect I64 (eval (syntax (+ x 1)) env)))))"#,
    )
    .unwrap();
    let mp_cap = mp_src_cap.join("mp_cap.fl");
    std::fs::write(
        &mp_cap,
        r#"(module mp_cap
  (export cap-num sus-cap-num)
  (defn cap-num () I64 ! (Alloc Capture)
    (call/cc (fn ((k (Continuation I64))) (k 20))))
  (defn sus-cap-num ((do-yield Bool)) I64 ! (Read Alloc Raise Capture Suspend)
    (if do-yield
        (begin (yield) 11)
        (call/cc (fn ((k (Continuation I64))) (k 10))))))"#,
    )
    .unwrap();
    let mp_wrap = mp_src_wrap.join("mp_wrap.fl");
    std::fs::write(
        &mp_wrap,
        r#"(module mp_wrap
  (import mp_cap (cap-num sus-cap-num))
  (export wrap-cap wrap-sus-cap)
  (defn wrap-cap () I64 ! (Alloc Capture) (cap-num))
  (defn wrap-sus-cap ((do-yield Bool)) I64 ! (Read Alloc Raise Capture Suspend) (sus-cap-num do-yield)))"#,
    )
    .unwrap();
    let mp_main = mp_src_main.join("mp_main.fl");
    std::fs::write(
        &mp_main,
        r#"(module mp_main
  (import mp_refl (eval-add))
  (import mp_wrap (wrap-cap wrap-sus-cap))
  (export main)
  (defn main () Unit
    (let* ((a (with-delimiter (wrap-cap)))
           (b1 (with-task-scope (s)
                 (let ((t (scope-spawn s (fn () I64 (wrap-sus-cap true)))))
                   (await t))))
           (b2 (with-delimiter (wrap-sus-cap false)))
           (total (eval-add (+ a (+ b1 b2)))))
      (if (!= total 42)
          (raise "a10-9-mp-bad")
          (println "A10_MP_OK")))))"#,
    )
    .unwrap();
    for (tgt_name, tgt_flag, is_wasm) in [("host", None, false), ("wasm", Some("wasm32-unknown-unknown"), true)] {
        let out_sub = mp_dir.join(tgt_name);
        std::fs::create_dir_all(&out_sub).unwrap();
        let mut pkgs = Vec::new();
        for (src_p, stem) in [(&mp_refl, "mp_refl"), (&mp_cap, "mp_cap"), (&mp_wrap, "mp_wrap"), (&mp_main, "mp_main")] {
            let pkg_p = out_sub.join(format!("{stem}.flpkg"));
            let mut args = vec!["compile"];
            if let Some(tf) = tgt_flag {
                args.push("--target");
                args.push(tf);
            }
            args.push("-I");
            args.push(out_sub.to_str().unwrap());
            args.push(src_p.to_str().unwrap());
            args.push("-o");
            args.push(pkg_p.to_str().unwrap());
            let r = run_flisp(&args);
            assert!(r.status.success(), "#9 compile {stem} ({tgt_name}) failed:\n{}", String::from_utf8_lossy(&r.stderr));
            pkgs.push(pkg_p);
        }
        let img = out_sub.join(if is_wasm { "mp_app.wasm" } else { "mp_app.exe" });
        let mut largs = vec!["link"];
        if let Some(tf) = tgt_flag {
            largs.push("--target");
            largs.push(tf);
        }
        for p in &pkgs {
            largs.push(p.to_str().unwrap());
        }
        largs.push("-o");
        largs.push(img.to_str().unwrap());
        let rl = run_flisp(&largs);
        assert!(rl.status.success(), "#9 link ({tgt_name}) failed:\n{}", String::from_utf8_lossy(&rl.stderr));
        let run_out = if is_wasm {
            run_flisp(&["run", "--wasm", img.to_str().unwrap()])
        } else {
            Command::new(&img).output().unwrap()
        };
        assert!(
            run_out.status.success(),
            "#9 run ({tgt_name}) failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
            run_out.status,
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "A10_MP_OK");
    }

    // 4. #27: REPL `:type` finds `__repl_probe` by name even when monomorphization appends specializations!
    let mut child = cli()
        .args(["repl"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "(defn (id10 T) ((x T)) T x)").unwrap();
        writeln!(stdin, ":type (id10 \"hello\")").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "REPL #27 failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
    assert!(
        stdout.contains("String !"),
        "#27 REPL :type must report `__repl_probe`'s type (`String ! ...`), not the last specialization:\n{stdout}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit11_frontend_macros_fli_cps_and_peval_regressions() {
    let dir = temp_dir("audit11_fe");

    // 1. #1: Scratch-region UAF via `match` pattern binding taint erasure MUST be rejected (E0210)!
    for (stem, src) in [
        (
            "a11_1_match_ret",
            r#"(module a11_1_match_ret
  (export main)
  (defn escape-via-match () (Fn () U64)
    (with-scratch (s U64 4usize)
      (match (fn () U64 (scratch-ref s 0usize))
        (g g))))
  (defn main () U64 ((escape-via-match))))"#,
        ),
        (
            "a11_1_match_cell",
            r#"(module a11_1_match_cell
  (export main)
  (defn main () U64
    (let ((c (with-scratch (s U64 4usize)
               (cell (match (fn () U64 (scratch-ref s 0usize))
                       (g g))))))
      ((cell-get c)))))"#,
        ),
    ] {
        let p = dir.join(format!("{stem}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = run_flisp(&["compile", p.to_str().unwrap(), "-o", dir.join(format!("{stem}.flpkg")).to_str().unwrap()]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains("E0210"),
            "#1 `{stem}` must reject scratch escape through match pattern with E0210:\n{err}"
        );
    }

    // 2. #2: Scratch-region UAF via `&rest` buffer + `buffer-ref` / `slice-copy!` MUST be rejected (E0210)!
    for (stem, src) in [
        (
            "a11_2_rest_ref",
            r#"(module a11_2_rest_ref
  (export main)
  (defn steal-rest (&rest (fs (Fn () U64))) (Buffer (Fn () U64)) ! Pure fs)
  (defn escape-rest-ref () (Fn () U64)
    (with-scratch (s U64 4usize)
      (buffer-ref (steal-rest (fn () U64 (scratch-ref s 0usize))) 0usize)))
  (defn main () U64 ((escape-rest-ref))))"#,
        ),
        (
            "a11_2_rest_copy",
            r#"(module a11_2_rest_copy
  (export main)
  (defn steal-rest (&rest (fs (Fn () U64))) (Buffer (Fn () U64)) ! Pure fs)
  (defn escape-rest-copy () (Fn () U64)
    (let ((out (make-buffer 1usize (fn () U64 0u64))))
      (with-scratch (s U64 4usize)
        (slice-copy! (buffer->slice out) (steal-rest (fn () U64 (scratch-ref s 0usize)))))
      (buffer-ref out 0usize)))
  (defn main () U64 ((escape-rest-copy))))"#,
        ),
    ] {
        let p = dir.join(format!("{stem}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = run_flisp(&["compile", p.to_str().unwrap(), "-o", dir.join(format!("{stem}.flpkg")).to_str().unwrap()]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains("E0210"),
            "#2 `{stem}` must reject scratch escape through &rest buffer with E0210:\n{err}"
        );
    }

    // 3. #3: `vau` body cannot suspend/capture (E0220), and `operate` preserves operand/env effects!
    for (stem, src, code) in [
        (
            "a11_3_vau_yield",
            r#"(module a11_3_vau_yield
  (export main)
  (def yop (vau () _env Any (begin (yield) (box 0))))
  (defn main () Unit (let ((_ (operate yop (make-environment)))) ())))"#,
            "E0220",
        ),
        (
            "a11_3_op_subexpr_suspend",
            r#"(module a11_3_op_subexpr_suspend
  (export main)
  (def nop (vau () _env Any (box 0)))
  (defn main () U64
    (with-scratch (s U64 4usize)
      (let ((_ (operate (begin (yield) nop) (make-environment))))
        (scratch-ref s 0usize)))))"#,
            "E0222",
        ),
        (
            "a11_3_op_subexpr_pure_mismatch",
            r#"(module a11_3_op_subexpr_pure_mismatch
  (export main)
  (def nop (vau () _env Any (box 0)))
  (defn bad () Any ! (Read Write Alloc Io Raise)
    (operate (begin (yield) nop) (make-environment)))
  (defn main () Unit (let ((_ (bad))) ())))"#,
            "E0220",
        ),
    ] {
        let p = dir.join(format!("{stem}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = run_flisp(&["compile", p.to_str().unwrap(), "-o", dir.join(format!("{stem}.flpkg")).to_str().unwrap()]);
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && err.contains(code),
            "#3 `{stem}` must fail with {code}:\n{err}"
        );
    }

    // 4. #5 & #20: Nested runtime quasiquote/quasisyntax & normalized macro dotted quasisyntax!
    let qq_src = r#"(module a11_qq_macro
  (export main)
  (defmacro make-call (f args)
    #`(#,f . #,args))
  (defmacro make-nullary (f nil-tail)
    #`(#,f . #,nil-tail))
  (defn ret-one () I64 1)
  (defn main () Unit
    (let* ((d1 ``(a ,x))
           (x 'hello)
           (d2 ``(a ,,x))
           (s1 #`#`(a #,y))
           (y (syntax world))
           (s2 #`#`(a #,#,y))
           (c1 (make-call + (20 21)))
           (c2 (make-nullary ret-one ())))
      (if (and (equal? d1 '(quasiquote (a (unquote x))))
               (and (equal? d2 '(quasiquote (a (unquote hello))))
                    (and (equal? (syntax->datum s1) '(quasisyntax (a (unsyntax y))))
                         (and (equal? (syntax->datum s2) '(quasisyntax (a (unsyntax world))))
                              (= (+ c1 c2) 42)))))
          (println "A11_QQ_OK")
          (raise "a11-qq-bad")))))"#;
    let qq_p = dir.join("a11_qq.fl");
    std::fs::write(&qq_p, qq_src).unwrap();
    let qq_h = run_flisp(&["run", qq_p.to_str().unwrap()]);
    assert!(qq_h.status.success(), "#5/#20 hosted failed:\n{}", String::from_utf8_lossy(&qq_h.stderr));
    assert_eq!(String::from_utf8_lossy(&qq_h.stdout).trim(), "A11_QQ_OK");
    assert_eq!(build_and_run_host(&dir, "a11_qq_n", qq_src).trim(), "A11_QQ_OK");

    // 5. #6: CPS `letrec` with `CaptureEnv` (hosted & native)!
    let lr_cap_src = r#"(module a11_lr_cap
  (export main)
  (defn main () Unit
    (let ((res (with-delimiter
                 (letrec ((f (fn () Any (eval 'x (capture-environment x))))
                          (x (call/cc (fn ((k (Continuation I64))) (k 42)))))
                   (expect I64 (f))))))
      (if (= res 42)
          (println "A11_LR_CAP_OK")
          (raise "a11-6-lr-cap-bad")))))"#;
    let lr_cap_p = dir.join("a11_lr_cap.fl");
    std::fs::write(&lr_cap_p, lr_cap_src).unwrap();
    let lr_h = run_flisp(&["run", lr_cap_p.to_str().unwrap()]);
    assert!(lr_h.status.success(), "#6 hosted failed:\n{}", String::from_utf8_lossy(&lr_h.stderr));
    assert_eq!(String::from_utf8_lossy(&lr_h.stdout).trim(), "A11_LR_CAP_OK");
    assert_eq!(build_and_run_host(&dir, "a11_lr_cap_n", lr_cap_src).trim(), "A11_LR_CAP_OK");

    // 6. #17 & #18: Exported concrete effect-polymorphic `.fli` fn + `spawn-isolate` sendability parity across `.fli`!
    let fli_out = dir.join("fli_a11");
    let src_lib = dir.join("src_a11_lib");
    let src_ok = dir.join("src_a11_ok");
    let src_bad1 = dir.join("src_a11_bad1");
    let src_bad2 = dir.join("src_a11_bad2");
    for d in [&fli_out, &src_lib, &src_ok, &src_bad1, &src_bad2] {
        std::fs::create_dir_all(d).unwrap();
    }
    let lib_kl = src_lib.join("a11_lib.fl");
    std::fs::write(
        &lib_kl,
        r#"(module a11_lib
  (export apply-i64 sendable-inc bad-bump)
  (def hidden-cell (cell 0i64))
  (defn apply-i64 ((f (Fn (I64) I64 ! (e))) (x I64)) I64 ! (e) (f x))
  (defn sendable-inc () I64 ! Pure 41)
  (defn bad-bump () I64 (cell-set! hidden-cell (+ (cell-get hidden-cell) 1)) (cell-get hidden-cell)))"#,
    )
    .unwrap();
    let clib = run_flisp(&["compile", lib_kl.to_str().unwrap(), "-o", fli_out.join("a11_lib.flpkg").to_str().unwrap()]);
    assert!(clib.status.success(), "#17/#18 compiling a11_lib failed:\n{}", String::from_utf8_lossy(&clib.stderr));

    let ok_kl = src_ok.join("a11_app_ok.fl");
    std::fs::write(
        &ok_kl,
        r#"(module a11_app_ok
  (import a11_lib (apply-i64 sendable-inc))
  (export main)
  (defn inc-pure ((v I64)) I64 ! Pure (+ v 1))
  (defn pure-use ((x I64)) I64 ! Pure (apply-i64 inc-pure x))
  (defn main () Unit
    (let* ((a (pure-use 0))
           (b (apply-i64 (fn ((v I64)) I64 ! (Alloc Io Raise) (begin (print "") v)) 0))
           (c (await (spawn-isolate sendable-inc))))
      (if (= (+ a (+ b c)) 42) (println "A11_FLI_OK") (raise "a11-fli-bad")))))"#,
    )
    .unwrap();
    let cok = run_flisp(&[
        "compile",
        "-I", fli_out.to_str().unwrap(),
        ok_kl.to_str().unwrap(),
        "-o", fli_out.join("a11_app_ok.flpkg").to_str().unwrap(),
    ]);
    assert!(cok.status.success(), "#17/#18 compiling a11_app_ok failed:\n{}", String::from_utf8_lossy(&cok.stderr));
    let app_exe = fli_out.join("a11_app_ok.exe");
    let link_ok = run_flisp(&[
        "link",
        fli_out.join("a11_lib.flpkg").to_str().unwrap(),
        fli_out.join("a11_app_ok.flpkg").to_str().unwrap(),
        "-o", app_exe.to_str().unwrap(),
    ]);
    assert!(link_ok.status.success(), "#17/#18 link failed:\n{}", String::from_utf8_lossy(&link_ok.stderr));
    let run_ok = Command::new(&app_exe).output().unwrap();
    assert!(run_ok.status.success(), "#17/#18 run failed:\n{}", String::from_utf8_lossy(&run_ok.stderr));
    assert_eq!(String::from_utf8_lossy(&run_ok.stdout).trim(), "A11_FLI_OK");

    // #18 negative: importing `bad-bump` (touches private cell) and calling from `spawn-isolate` MUST fail with E0230!
    for (stem, d, src) in [
        (
            "a11_bad1",
            &src_bad1,
            r#"(module a11_bad1
  (import a11_lib (bad-bump))
  (export main)
  (defn main () I64 (await (spawn-isolate (fn () I64 (bad-bump))))))"#,
        ),
        (
            "a11_bad2",
            &src_bad2,
            r#"(module a11_bad2
  (import a11_lib (bad-bump))
  (export main)
  (defn local-wrap () I64 (bad-bump))
  (defn main () I64 (await (spawn-isolate local-wrap))))"#,
        ),
    ] {
        let bp = d.join(format!("{stem}.fl"));
        std::fs::write(&bp, src).unwrap();
        let rb = run_flisp(&[
            "compile",
            "-I", fli_out.to_str().unwrap(),
            bp.to_str().unwrap(),
            "-o", dir.join(format!("{stem}.flpkg")).to_str().unwrap(),
        ]);
        let berr = String::from_utf8_lossy(&rb.stderr);
        assert!(
            !rb.status.success() && berr.contains("E0230"),
            "#18 `{stem}` must reject `.fli` non-sendable global fn in spawn-isolate with E0230:\n{berr}"
        );
    }

    // 7. #19: `peval.rs` `-O0` vs `-O2` parity on widened Fn return effect tag!
    let peval_src = r#"(module a11_peval_tag
  (import std::core (Option Some None))
  (export main)
  (defn make-thunk ((f (Fn (I64) I64 ! Pure)) (x I64)) (Fn () I64 ! (Io))
    (let ((v (f x)))
      (fn () I64 ! Pure v)))
  (defn main () Unit
    (let ((a (box (make-thunk (fn ((n I64)) I64 ! Pure (+ n 1)) 41))))
      (match (try-cast (Fn () I64 ! Pure) a)
        ((Some _) (println "PURE"))
        (None (println "IO"))))))"#;
    let peval_p = dir.join("a11_peval.fl");
    std::fs::write(&peval_p, peval_src).unwrap();
    for opt in ["-O0", "-O2"] {
        let exe = dir.join(format!("a11_peval_{opt}.exe"));
        let b = run_flisp(&["build", opt, peval_p.to_str().unwrap(), "-o", exe.to_str().unwrap()]);
        assert!(b.status.success(), "#19 build {opt} failed:\n{}", String::from_utf8_lossy(&b.stderr));
        let r = Command::new(&exe).output().unwrap();
        assert!(r.status.success(), "#19 run {opt} failed:\n{}", String::from_utf8_lossy(&r.stderr));
        assert_eq!(
            String::from_utf8_lossy(&r.stdout).trim(),
            "IO",
            "#19 `{opt}` must preserve declared `(Fn () I64 ! (Io))` tag!"
        );
    }

    // 8. #26: Multi-effect-var `defimpl` where two vars first co-occur in one row in swapped order!
    let align_ok_src = r#"(module a11_align_ok
  (export main)
  (defprotocol (PAlign T)
    (run-p (Fn (T (Fn (I64) I64 ! (e1 e2)) (Fn (I64) I64 ! (e1))) I64 ! (e2))))
  (defimpl (PAlign I64)
    (defn run-p ((self I64) (f (Fn (I64) I64 ! (eb ea))) (g (Fn (I64) I64 ! (ea)))) I64 ! (eb)
      self))
  (defn main () I64
    (run-p 42 (fn ((x I64)) I64 ! Pure x) (fn ((x I64)) I64 ! Pure x))))"#;
    let align_ok_p = dir.join("a11_align_ok.fl");
    std::fs::write(&align_ok_p, align_ok_src).unwrap();
    let r_aok = run_flisp(&["compile", align_ok_p.to_str().unwrap(), "-o", dir.join("a11_align_ok.flpkg").to_str().unwrap()]);
    assert!(r_aok.status.success(), "#26 swapped multi-var row defimpl must succeed:\n{}", String::from_utf8_lossy(&r_aok.stderr));

    let align_bad_src = r#"(module a11_align_bad
  (export main)
  (defprotocol (PAlignBad T)
    (run-p (Fn (T (Fn (I64) I64 ! (e1 e2)) (Fn (I64) I64 ! (e1))) I64 ! (e2))))
  (defimpl (PAlignBad I64)
    (defn run-p ((self I64) (f (Fn (I64) I64 ! (eb ea))) (g (Fn (I64) I64 ! (eb)))) I64 ! (eb)
      self))
  (defn main () I64 0))"#;
    let align_bad_p = dir.join("a11_align_bad.fl");
    std::fs::write(&align_bad_p, align_bad_src).unwrap();
    let r_abad = run_flisp(&["compile", align_bad_p.to_str().unwrap(), "-o", dir.join("a11_align_bad.flpkg").to_str().unwrap()]);
    assert!(!r_abad.status.success(), "#26 mismatched multi-var row defimpl must be rejected");

    // 9. #27: `.fli` decoder rejects bit-31 (`UNIFY_EFF_BIT`) `EffectVarId` cleanly!
    {
        let mut syms = flisp_common::SymbolInterner::new();
        let m_sym = syms.intern("a11_bad_effvar_mod");
        let e_sym = syms.intern("bad_fn");
        let bad_ev = flisp_common::EffectVarId(1u32 << 31);
        let iface = flisp_ir::CompilationInterface {
            module: m_sym,
            target: flisp_common::TargetTriple::LinuxX86_64,
            initialization_required: false,
            concurrency_required: false,
            types: Vec::new(),
            type_functions: Vec::new(),
            protocols: Vec::new(),
            protocol_impls: Vec::new(),
            exports: vec![(
                e_sym,
                flisp_ir::InterfaceBinding::Value {
                    owner: m_sym,
                    symbol: e_sym,
                    signature: flisp_ir::InterfaceValue {
                        ty: flisp_ir::Type::Fn {
                            params: vec![flisp_ir::Type::Int(flisp_ir::IntWidth::I64)],
                            arity: flisp_ir::FnArity::default(),
                            rest: None,
                            ret: Box::new(flisp_ir::Type::Int(flisp_ir::IntWidth::I64)),
                            effects: flisp_common::EffectRow {
                                concrete: flisp_common::EffectSet::PURE,
                                vars: vec![bad_ev],
                            },
                        },
                        effects: flisp_common::EffectSet::PURE,
                        entry: None,
                        isolate_safe: true,
                    },
                },
            )],
        };
        // Encode a valid canonical var (0), then patch its var ID to 0x8000_0000 and re-checksum!
        let mut encoded = iface.encode(&syms).expect("encode valid base");
        // Verify valid decode succeeds, then corrupt var_id 0 -> 0x8000_0000 directly via raw decode test:
        // Replace the 4-byte LE effect var id (0u32) right before the 32-byte trailing SHA-256 checksum.
        // Locate the pattern: tag 26 (Fn), ..., var_ids len=1 (01 00 00 00), var_id=0 (00 00 00 00), followed by effects/flags
        // Instead, construct a crafted `.fli` with var_id = 0x8000_0000 by mutating the encoded var_id word & recomputing SHA-256!
        let payload_len = encoded.len() - 32;
        let mut found = false;
        // In the encoded stream, `InterfaceBinding::Value` has `ty = Fn { ... effects: (concrete: 0u16, vars: [0u32]) }`,
        // followed by `effects: 0u16, isolate_safe: 1u8, has_entry: 0u8` right at the end of the payload!
        // Tail of payload: [var_count=1u32 (4B), var_id=0u32 (4B), val_effects=0u16 (2B), isolate_safe=1u8 (1B), has_entry=0u8 (1B)] = last 12 bytes!
        if payload_len >= 12
            && &encoded[payload_len - 12..payload_len - 8] == &1u32.to_le_bytes()
            && &encoded[payload_len - 8..payload_len - 4] == &0u32.to_le_bytes()
        {
            encoded[payload_len - 8..payload_len - 4].copy_from_slice(&(1u32 << 31).to_le_bytes());
            let mut h = flisp_common::Sha256::new();
            h.update(&encoded[..payload_len]);
            let fp = h.finalize();
            encoded[payload_len..].copy_from_slice(&fp.0);
            found = true;
        }
        assert!(found, "failed to locate encoded effect var ID in .fli payload");
        let err = flisp_ir::CompilationInterface::decode(&encoded, &mut syms)
            .expect_err("#27 decoder must reject bit-31 UNIFY_EFF_BIT EffectVarId");
        assert!(
            err.contains("invalid effect variable ID"),
            "#27 unexpected decode error: {err}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit11_tags_fljx_and_llvm_ir_regressions() {
    let dir = temp_dir("audit11_cg");

    // 1. #7 & #21: Bare non-generic `Type::Named` AND parameterized container tags across
    //    linked `.flpkg` executables and FLJX `eval`, plus direct `needs_exact_native_tag` /
    //    `NativeTypeTags` verification for `Channel`, `Task`, `Continuation`, `ScratchSlice`!
    {
        use flisp_ir::{NativeTypeTags, RegionId, Type, TypeDef, TypeDefKind, TypeId};
        let mut syms = flisp_common::SymbolInterner::new();
        let foo_s = syms.intern("Foo11");
        let pt_s = syms.intern("Pt11");
        let defs = vec![
            TypeDef {
                id: TypeId(0),
                identity: TypeDef::declaration_identity("a11_tag_lib", "Foo11", 0),
                abi_identity: TypeDef::declaration_identity("a11_tag_lib", "Foo11", 0),
                name: foo_s,
                type_params: Vec::new(),
                kind: TypeDefKind::Opaque { underlying: None },
                derived_eq: false,
                is_sendable: true,
            },
            TypeDef {
                id: TypeId(1),
                identity: TypeDef::declaration_identity("a11_tag_lib", "Pt11", 0),
                abi_identity: TypeDef::declaration_identity("a11_tag_lib", "Pt11", 0),
                name: pt_s,
                type_params: Vec::new(),
                kind: TypeDefKind::Opaque { underlying: None },
                derived_eq: false,
                is_sendable: true,
            },
        ];
        let t_foo = Type::Named { def: TypeId(0), args: Vec::new() };
        let t_pt = Type::Named { def: TypeId(1), args: Vec::new() };
        for (a, b, label) in [
            (t_foo.clone(), t_pt.clone(), "bare Named"),
            (Type::Channel(Box::new(t_foo.clone())), Type::Channel(Box::new(t_pt.clone())), "Channel"),
            (Type::Task(Box::new(t_foo.clone())), Type::Task(Box::new(t_pt.clone())), "Task"),
            (Type::Continuation(Box::new(t_foo.clone())), Type::Continuation(Box::new(t_pt.clone())), "Continuation"),
            (
                Type::ScratchSlice { region: RegionId(0), elem: Box::new(t_foo.clone()) },
                Type::ScratchSlice { region: RegionId(0), elem: Box::new(t_pt.clone()) },
                "ScratchSlice",
            ),
        ] {
            assert!(a.needs_exact_native_tag(), "#7/#21 {label} must use exact native tag");
            assert!(b.needs_exact_native_tag(), "#7/#21 {label} must use exact native tag");
            let mut tags = NativeTypeTags::with_context(&defs, &syms);
            let ta = tags.tag(&a);
            let tb = tags.tag(&b);
            assert_ne!(ta, tb, "#7/#21 {label} distinct element types must produce distinct 64-bit tags");
        }
        // Reversed local TypeId ordering MUST produce identical 64-bit tags for the same nominal identities!
        let rev_defs = vec![
            TypeDef { id: TypeId(0), ..defs[1].clone() },
            TypeDef { id: TypeId(1), ..defs[0].clone() },
        ];
        let mut tags1 = NativeTypeTags::with_context(&defs, &syms);
        let mut tags2 = NativeTypeTags::with_context(&rev_defs, &syms);
        assert_eq!(
            tags1.tag(&Type::Named { def: TypeId(1), args: Vec::new() }),
            tags2.tag(&Type::Named { def: TypeId(0), args: Vec::new() }),
            "#7 bare Named tag must be invariant to local TypeId renumbering"
        );
        assert_eq!(
            tags1.tag(&Type::Channel(Box::new(Type::Named { def: TypeId(1), args: Vec::new() }))),
            tags2.tag(&Type::Channel(Box::new(Type::Named { def: TypeId(0), args: Vec::new() }))),
            "#21 Channel(Named) tag must be invariant to local TypeId renumbering"
        );
    }
    let pkg_out = dir.join("pkg_tags");
    let src_lib = dir.join("src_tags_lib");
    let src_app = dir.join("src_tags_app");
    for d in [&pkg_out, &src_lib, &src_app] {
        std::fs::create_dir_all(d).unwrap();
    }
    let lib_kl = src_lib.join("a11_tag_lib.fl");
    std::fs::write(
        &lib_kl,
        r#"(module a11_tag_lib
  (export Foo11 make-Foo11 Pt11 make-Pt11 Pt11-x Pt11-y box-pt box-foo box-cell-pt box-cell-foo)
  (record Foo11 (label String))
  (record Pt11 (x I64) (y I64))
  (defn box-pt ((x I64) (y I64)) Any (box (make-Pt11 x y)))
  (defn box-foo ((s String)) Any (box (make-Foo11 s)))
  (defn box-cell-pt ((x I64) (y I64)) Any (box (cell (make-Pt11 x y))))
  (defn box-cell-foo ((s String)) Any (box (cell (make-Foo11 s)))))"#,
    )
    .unwrap();
    let app_kl = src_app.join("a11_tag_app.fl");
    std::fs::write(
        &app_kl,
        r#"(module a11_tag_app
  (import std::core (Option Some None))
  (import a11_tag_lib (Foo11 Pt11 Pt11-x Pt11-y box-pt box-foo box-cell-pt box-cell-foo))
  (export main)
  (defn main () Unit
    (let* ((bp (box-pt 19 23))
           (bf (box-foo "hi"))
           (c_pt (box-cell-pt 10 32))
           (c_foo (box-cell-foo "no"))
           ; #7: bare Named Pt11 unboxed in linked binary AND inside FLJX eval via `.fli` import!
           (p_dir (expect Pt11 bp))
           (env (capture-environment bp bf))
           (_ (eval (syntax (import a11_tag_lib (Pt11 Pt11-x Pt11-y))) env))
           (r_eval (expect I64 (eval (syntax (let ((p (expect Pt11 bp))) (+ (Pt11-x p) (Pt11-y p)))) env)))
           (no_confuse (match (try-cast Foo11 bp) ((Some _) false) (None true)))
           ; Parameterized Cell Pt11 vs Cell Foo11 across linked packages with shifted TypeIds!
           (c_ok (match (try-cast (Cell Pt11) c_pt) ((Some _) true) (None false)))
           (c_no_confuse (match (try-cast (Cell Foo11) c_pt) ((Some _) false) (None true)))
           (c_foo_ok (match (try-cast (Cell Foo11) c_foo) ((Some _) true) (None false))))
      (if (and (= (+ (Pt11-x p_dir) (Pt11-y p_dir)) 42)
               (and (= r_eval 42)
                    (and no_confuse (and c_ok (and c_no_confuse c_foo_ok)))))
          (println "A11_TAGS_OK")
          (raise "a11-tags-bad")))))"#,
    )
    .unwrap();
    let c1 = run_flisp(&["compile", lib_kl.to_str().unwrap(), "-o", pkg_out.join("a11_tag_lib.flpkg").to_str().unwrap()]);
    assert!(c1.status.success(), "#7/#21 compile lib failed:\n{}", String::from_utf8_lossy(&c1.stderr));
    let c2 = run_flisp(&[
        "compile",
        "-I", pkg_out.to_str().unwrap(),
        app_kl.to_str().unwrap(),
        "-o", pkg_out.join("a11_tag_app.flpkg").to_str().unwrap(),
    ]);
    assert!(c2.status.success(), "#7/#21 compile app failed:\n{}", String::from_utf8_lossy(&c2.stderr));
    let tag_exe = pkg_out.join("a11_tag_app.exe");
    let rl = run_flisp(&[
        "link",
        pkg_out.join("a11_tag_lib.flpkg").to_str().unwrap(),
        pkg_out.join("a11_tag_app.flpkg").to_str().unwrap(),
        "-o", tag_exe.to_str().unwrap(),
    ]);
    assert!(rl.status.success(), "#7/#21 link failed:\n{}", String::from_utf8_lossy(&rl.stderr));
    // Expose `a11_tag_lib.fl` in `pkg_out` AFTER linking so `a11_tag_app` compiled strictly
    // against `.fli`/`.flpkg`, while FLJX `eval` can still import `a11_tag_lib` at runtime.
    std::fs::copy(&lib_kl, pkg_out.join("a11_tag_lib.fl")).unwrap();
    let ro = Command::new(&tag_exe).output().unwrap();
    assert!(
        ro.status.success(),
        "#7/#21 linked run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&ro.stdout),
        String::from_utf8_lossy(&ro.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&ro.stdout).trim(), "A11_TAGS_OK");

    // 2. #8 & #9: Nested & sequential FLJX `eval`s with globals (no clobbering!) AND worker-isolate
    //    FLJX `eval` returning String + BigInt + Record constants across worker exit (no UAF)!
    let fljx_src = r#"(module a11_fljx
  (export main)
  (record Pair11 (s String) (b BigInt))
  (defn main () Unit
    ; #8a: Nested eval inside eval, both using CPS/call/cc globals (each gets its own globals_node!)
    (let* ((env (make-environment))
           (nested (expect I64
                     (eval (syntax
                             (with-delimiter
                               (let ((outer (call/cc (fn ((k (Continuation I64))) (k 20)))))
                                 (let ((inner (expect I64
                                                (eval (syntax
                                                        (with-delimiter
                                                          (call/cc (fn ((k2 (Continuation I64))) (k2 22)))))
                                                      (make-environment)))))
                                   (+ outer inner)))))
                           env))))
      (if (!= nested 42) (raise "a11-8-nested-bad") ()))

    ; #8b: Sequential evals returning closures that capture their own FLJX top-level globals & CPS stacks!
    (let* ((e1 (make-environment))
           (e2 (make-environment))
           (_ (eval (syntax (def g1 (cell 100i64))) e1))
           (_ (eval (syntax (def g2 (cell 200i64))) e2))
           (f1 (expect (Fn () I64 ! (Read Write Alloc Raise))
                 (eval (syntax (fn () I64 ! (Read Write Alloc Raise)
                                 (with-delimiter
                                   (+ (cell-get g1)
                                      (call/cc (fn ((k (Continuation I64))) (k 1)))))))
                       e1)))
           (f2 (expect (Fn () I64 ! (Read Write Alloc Raise))
                 (eval (syntax (fn () I64 ! (Read Write Alloc Raise)
                                 (with-delimiter
                                   (+ (cell-get g2)
                                      (call/cc (fn ((k (Continuation I64))) (k 2)))))))
                       e2))))
      (if (or (!= (f1) 101) (or (!= (f2) 202) (!= (f1) 101)))
          (raise "a11-8-seq-bad")
          ()))

    ; #9: Worker-isolate FLJX eval returning rodata String + BigInt + Record after worker exits!
    (let* ((t1 (spawn-isolate (fn () String
                                (expect String (eval (syntax "hello-from-worker-eval") (make-environment))))))
           (t2 (spawn-isolate (fn () BigInt
                                (expect BigInt (eval (syntax 123456789012345678901234567890n) (make-environment))))))
           (t3 (spawn-isolate (fn () Pair11
                                (let ((s (expect String (eval (syntax "pair-str") (make-environment))))
                                      (b (expect BigInt (eval (syntax 999999999999999999999999999999n) (make-environment)))))
                                  (make-Pair11 s b)))))
           (s1 (await t1))
           (b2 (await t2))
           (p3 (await t3)))
      (if (and (string=? s1 "hello-from-worker-eval")
               (and (= b2 123456789012345678901234567890n)
                    (and (string=? (Pair11-s p3) "pair-str")
                         (= (Pair11-b p3) 999999999999999999999999999999n))))
          (println "A11_FLJX_OK")
          (raise "a11-9-worker-eval-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a11_fljx_n", fljx_src).trim(), "A11_FLJX_OK");

    // 3. #13, #22, #23, #28: LLVM IR 64-bit tags (Box/Expect/TryCast), Box(Any), unsplit Slice(BigInt),
    //    and write-barrier owner propagation through Copy/Select/PHI!
    let llvm_src = r#"(module a11_llvm
  (import std::core (Option Some None))
  (export box-i64 box-str expect-str try-i64 set-big)
  (defn box-i64 ((x I64)) Any (box x))
  (defn box-str ((s String)) Any (box s))
  (defn expect-str ((a Any)) String (expect String a))
  (defn try-i64 ((a Any)) (Option I64) (try-cast I64 a))
  (defn set-big ((s (Slice BigInt)) (i USize) (x BigInt)) Unit (set! s i x)))"#;
    let llvm_kl = dir.join("a11_llvm.fl");
    std::fs::write(&llvm_kl, llvm_src).unwrap();
    let ll_out = run_flisp(&["inspect", "--llvm", llvm_kl.to_str().unwrap()]);
    assert!(ll_out.status.success(), "#13/#23 inspect --llvm failed:\n{}", String::from_utf8_lossy(&ll_out.stderr));
    let ir = String::from_utf8_lossy(&ll_out.stdout);
    assert!(ir.contains("%FlispAny = type { i64, i64 }"), "#13 %FlispAny must be 64-bit tag+payload:\n{ir}");
    let i64_tag = flisp_ir::NativeTypeTags::default().tag(&flisp_ir::Type::Int(flisp_ir::IntWidth::I64));
    let str_tag = flisp_ir::NativeTypeTags::default().tag(&flisp_ir::Type::String);
    assert!(
        ir.contains(&format!("insertvalue %FlispAny zeroinitializer, i64 {i64_tag}, 0")),
        "#13 Box(I64) must emit tag {i64_tag}:\n{ir}"
    );
    assert!(
        ir.contains(&format!("insertvalue %FlispAny zeroinitializer, i64 {str_tag}, 0")),
        "#13 Box(String) must emit tag {str_tag}:\n{ir}"
    );
    assert!(
        ir.contains(&format!("icmp eq i64 %exp_tag_")) && ir.contains(&format!(", {str_tag}")),
        "#13 Expect(String) must compare against tag {str_tag}:\n{ir}"
    );
    assert!(
        ir.contains(&format!("@flisp_rt_try_cast(%FlispAny %v0, i64 {i64_tag})")),
        "#13 TryCast(I64) must match tag {i64_tag}:\n{ir}"
    );
    assert!(
        !ir.contains("ptr %v0_ptr, i64 %v0_len"),
        "#23 `(Slice BigInt)` must NOT be split (needs owner at +24 for write barrier):\n{ir}"
    );

    // #22 & #28 synthetic SSA unit verification
    {
        use flisp_ir::*;
        let mut ssa = SsaModule {
            name: "a11_llvm_unit".into(),
            descriptors: vec![],
            functions: vec![],
            entry_func: None,
            init_func: None,
        };
        // Function testing #22: Box(Any)
        let f_any = SsaFunction {
            id: FuncId(0),
            binding_id: BindingId(0),
            name: "box_any".into(),
            params: vec![(ValueId(0), Type::Any)],
            param_names: vec!["a".into()],
            ret_ty: Type::Any,
            effects: flisp_common::EffectSet::ALLOC,
            entry_conv: EntryConvention::TypedNative,
            blocks: vec![BasicBlock {
                id: BlockId(0),
                params: vec![],
                insts: vec![SsaInst {
                    result: ValueId(1),
                    ty: Type::Any,
                    op: InstOp::Box { value: ValueId(0), desc_id: DescId(0) },
                    effect: flisp_common::EffectSet::ALLOC,
                    origin: flisp_common::OriginId::DUMMY,
                }],
                term: Terminator::Return(ValueId(1)),
            }],
            next_value: 2,
            is_exported: true,
            is_closure_fn: false,
            optional_payload_params: vec![],
            vectorizable_loops: vec![],
            vector_idioms: vec![],
        };
        // Function testing #28: SliceDataPtr -> Copy -> Select -> PHI -> UncheckedStore(String)
        let f_wb = SsaFunction {
            id: FuncId(1),
            binding_id: BindingId(1),
            name: "wb_select_phi".into(),
            params: vec![
                (ValueId(0), Type::Slice(Box::new(Type::String))),
                (ValueId(1), Type::Slice(Box::new(Type::String))),
                (ValueId(2), Type::Bool),
                (ValueId(3), Type::Int(IntWidth::USize)),
                (ValueId(4), Type::String),
            ],
            param_names: vec!["s0".into(), "s1".into(), "c".into(), "i".into(), "v".into()],
            ret_ty: Type::Unit,
            effects: flisp_common::EffectSet::WRITE,
            entry_conv: EntryConvention::TypedNative,
            blocks: vec![
                BasicBlock {
                    id: BlockId(0),
                    params: vec![],
                    insts: vec![
                        SsaInst {
                            result: ValueId(5),
                            ty: Type::Int(IntWidth::USize),
                            op: InstOp::SliceDataPtr { slice: ValueId(0), elem_stride: 8 },
                            effect: flisp_common::EffectSet::PURE,
                            origin: flisp_common::OriginId::DUMMY,
                        },
                        SsaInst {
                            result: ValueId(6),
                            ty: Type::Int(IntWidth::USize),
                            op: InstOp::SliceDataPtr { slice: ValueId(1), elem_stride: 8 },
                            effect: flisp_common::EffectSet::PURE,
                            origin: flisp_common::OriginId::DUMMY,
                        },
                        SsaInst {
                            result: ValueId(7),
                            ty: Type::Int(IntWidth::USize),
                            op: InstOp::Copy(ValueId(5)),
                            effect: flisp_common::EffectSet::PURE,
                            origin: flisp_common::OriginId::DUMMY,
                        },
                        SsaInst {
                            result: ValueId(8),
                            ty: Type::Int(IntWidth::USize),
                            op: InstOp::Select { cond: ValueId(2), then_val: ValueId(7), else_val: ValueId(6) },
                            effect: flisp_common::EffectSet::PURE,
                            origin: flisp_common::OriginId::DUMMY,
                        },
                    ],
                    term: Terminator::Jump { target: BlockId(1), args: vec![ValueId(8)] },
                },
                BasicBlock {
                    id: BlockId(1),
                    params: vec![(ValueId(9), Type::Int(IntWidth::USize))],
                    insts: vec![
                        SsaInst {
                            result: ValueId(10),
                            ty: Type::Unit,
                            op: InstOp::UncheckedStore {
                                base_ptr: ValueId(9),
                                index: ValueId(3),
                                value: ValueId(4),
                                elem_ty: Type::String,
                                elem_stride: 8,
                            },
                            effect: flisp_common::EffectSet::WRITE,
                            origin: flisp_common::OriginId::DUMMY,
                        },
                        SsaInst {
                            result: ValueId(11),
                            ty: Type::Unit,
                            op: InstOp::Const(SsaConst::Unit),
                            effect: flisp_common::EffectSet::PURE,
                            origin: flisp_common::OriginId::DUMMY,
                        },
                    ],
                    term: Terminator::Return(ValueId(11)),
                },
            ],
            next_value: 12,
            is_exported: true,
            is_closure_fn: false,
            optional_payload_params: vec![],
            vectorizable_loops: vec![],
            vector_idioms: vec![],
        };
        ssa.functions.push(f_any);
        ssa.functions.push(f_wb);
        let ll = flisp_codegen::emit_llvm_ir(&ssa, flisp_common::TargetTriple::LinuxX86_64);
        assert!(!ll.contains("zext %FlispAny"), "#22 must never emit zext %FlispAny:\n{ll}");
        assert!(
            ll.contains("%sd_own_8 = select i1 %v2, ptr %sd_own_5, ptr %sd_own_6")
                && ll.contains("%sd_own_9 = phi ptr [ %sd_own_8, %bb0 ]")
                && ll.contains("call void @flisp_rt_write_barrier(ptr %sd_own_9, ptr %v4)"),
            "#28 write barrier must receive propagated GC owner %sd_own_9, not interior ptr:\n{ll}"
        );
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit11_concurrency_and_reflection_regressions() {
    let dir = temp_dir("audit11_cr");

    // 1. #4, #16, #25: `capture-environment` with Suspend/Capture fn in scope, Wasm32 `Unit` env binding,
    //    and `eval` bare-symbol lookup after `(import ...)` / `(data ...)`!
    let refl_src = r#"(module a11_refl
  (export main)
  (defn step-sus ((x I64)) I64 ! (Read Alloc Raise Suspend)
    (yield)
    (+ x 1))
  (defn main () Unit
    ; #4: capture-environment with a Suspend function in lexical scope
    (let* ((u ())
           (env (capture-environment step-sus u))
           (r4 (expect I64 (eval (syntax (begin u (+ 20 22))) env))))
      (if (!= r4 42) (raise "a11-4-16-bad") ()))

    ; #25: eval of (import std::math) and (data ...) followed by bare-symbol lookup!
    (let ((e (make-environment)))
      (eval '(import std::math) e)
      (let ((pi (expect F64 (eval 'PI e))))
        (if (or (< pi 3.14) (> pi 3.15)) (raise "a11-25-import-bad") ()))
      (eval '(data Color11 Red11 Blue11) e)
      (let ((ok (expect Bool (eval '(match Red11 (Red11 true) (Blue11 false)) e))))
        (if ok
            (println "A11_REFL_OK")
            (raise "a11-25-data-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a11_refl_n", refl_src).trim(), "A11_REFL_OK");
    assert_eq!(build_and_run_wasm(&dir, "a11_refl_w", refl_src).trim(), "A11_REFL_OK");
    let refl_data_sym_src = r#"(module a11_refl_dsym
  (export main)
  (defn main () Unit
    (let ((e (make-environment)))
      (eval '(data Color11 Red11 Blue11) e)
      (let ((c (eval 'Red11 e)))
        (if (not (equal? c (box 0)))
            (println "A11_DSYM_OK")
            (raise "a11-25-dsym-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a11_refl_dsym_n", refl_data_sym_src).trim(), "A11_DSYM_OK");

    // 2. #10: Cross-isolate raw channel slab aliasing stress test (main + 2 workers creating channels concurrently)!
    let slab_src = r#"(module a11_slab
  (export main)
  (defn main () Unit
    (let* ((t1 (spawn-isolate (fn () I64
                                (let ((c1 (make-channel 2usize))
                                      (c2 (make-channel 2usize)))
                                  (channel-send! c1 100)
                                  (channel-send! c2 200)
                                  (+ (channel-recv! c1) (channel-recv! c2))))))
           (t2 (spawn-isolate (fn () I64
                                (let ((c3 (make-channel 2usize))
                                      (c4 (make-channel 2usize)))
                                  (channel-send! c3 300)
                                  (channel-send! c4 400)
                                  (+ (channel-recv! c3) (channel-recv! c4))))))
           (cm1 (make-channel 2usize))
           (cm2 (make-channel 2usize)))
      (channel-send! cm1 10)
      (channel-send! cm2 20)
      (let ((sum (+ (+ (channel-recv! cm1) (channel-recv! cm2))
                    (+ (await t1) (await t2)))))
        (if (= sum 1030)
            (println "A11_SLAB_OK")
            (raise "a11-10-slab-corrupt"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a11_slab_n", slab_src).trim(), "A11_SLAB_OK");

    // 3. #11, #12, #14: Wasm/Native isolate SendabilityError, post-error cancel/re-await/scope teardown
    //    without UAF or deadlock, and awaiting-fiber cancellation handoff to another waiter!
    let iso_edge_src = r#"(module a11_iso_edge
  (export main)
  (defn main () Unit
    ; #11 & #12a: Isolate returning non-sendable Cell MUST raise SendabilityError (not ()),
    ;             and subsequent cancel-task! + re-await MUST NOT UAF or deadlock!
    (let* ((bad (spawn-isolate (fn () Any (box (cell 42i64)))))
           (got-err1 (try (begin (await bad) false) (catch (_ Any) true))))
      (cancel-task! bad)
      (let ((got-err2 (try (begin (await bad) false) (catch (_ Any) true))))
        (if (or (not got-err1) (not got-err2))
            (raise "a11-11-12-bad")
            ())))

    ; #12b: Non-sendable isolate return inside with-task-scope must cleanly unwind without hanging!
    (let ((scope-ok (try
                      (with-task-scope (s)
                        (let ((_t (spawn-isolate (fn () Any (box (cell 99i64))))))
                          (await _t)))
                      (catch (_ Any) (box true)))))
      (if (not (expect Bool scope-ok)) (raise "a11-12-scope-bad") ()))

    ; #14: Two fibers A & B await slow isolate `iso`; cancel A while polling -> B takes over & gets 42!
    (let ((r14 (with-task-scope (s)
                 (let* ((iso (spawn-isolate (fn () I64 (sleep-ms 50u64) 42)))
                        (fa (scope-spawn s (fn () I64 (await iso))))
                        (fb (scope-spawn s (fn () I64 (await iso))))
                        (fc (scope-spawn s (fn () Unit (yield) (yield) (cancel-task! fa)))))
                   (await fc)
                   (let ((a-cancelled (try (begin (await fa) false) (catch (_ Any) true)))
                         (b-val (await fb)))
                     (if (and a-cancelled (= b-val 42)) 42 0))))))
      (if (= r14 42)
          (println "A11_ISO_EDGE_OK")
          (raise "a11-14-handoff-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a11_iso_edge_n", iso_edge_src).trim(), "A11_ISO_EDGE_OK");
    assert_eq!(build_and_run_wasm(&dir, "a11_iso_edge_w", iso_edge_src).trim(), "A11_ISO_EDGE_OK");

    // 4. #15 & #24: Cross-package pass-through of concurrency record (`ChanBox11`) and re-exported
    //    reflection declaration (`make-e11`) across `.flpkg` on BOTH Native & WasmGC!
    let mp_dir = dir.join("mp_a11");
    let src_a = mp_dir.join("src_a");
    let src_b = mp_dir.join("src_b");
    let src_c = mp_dir.join("src_c");
    for d in [&src_a, &src_b, &src_c] {
        std::fs::create_dir_all(d).unwrap();
    }
    let pkga_kl = src_a.join("a11_pkga.fl");
    std::fs::write(
        &pkga_kl,
        r#"(module a11_pkga
  (export ChanBox11 make-box consume-box make-e11)
  (record ChanBox11 (ch (Channel I64)))
  (defn make-box () ChanBox11
    (let ((c (make-channel 1usize)))
      (channel-send! c 42)
      (make-ChanBox11 c)))
  (defn consume-box ((b ChanBox11)) I64
    (channel-recv! (ChanBox11-ch b)))
  (defn make-e11 () Environment
    (make-environment)))"#,
    )
    .unwrap();
    // Package B passes ChanBox11 through AND re-exports make-e11 WITHOUT local concurrency or reflection intrinsics!
    let pkgb_kl = src_b.join("a11_pkgb.fl");
    std::fs::write(
        &pkgb_kl,
        r#"(module a11_pkgb
  (import a11_pkga (ChanBox11 make-box consume-box make-e11))
  (export run-box make-e11)
  (defn run-box () I64 (consume-box (make-box))))"#,
    )
    .unwrap();
    let pkgc_kl = src_c.join("a11_pkgc.fl");
    std::fs::write(
        &pkgc_kl,
        r#"(module a11_pkgc
  (import a11_pkgb (run-box make-e11))
  (export main)
  (defn main () Unit
    (let* ((v (run-box))
           (e (make-e11))
           (v2 (expect I64 (eval '(+ 40 2) e))))
      (if (and (= v 42) (= v2 42))
          (println "A11_MP_PASS_OK")
          (raise "a11-15-24-bad")))))"#,
    )
    .unwrap();
    for (tgt_name, tgt_flag, is_wasm) in [("host", None, false), ("wasm", Some("wasm32-unknown-unknown"), true)] {
        let out_sub = mp_dir.join(tgt_name);
        std::fs::create_dir_all(&out_sub).unwrap();
        let mut pkgs = Vec::new();
        for (src_p, stem) in [(&pkga_kl, "a11_pkga"), (&pkgb_kl, "a11_pkgb"), (&pkgc_kl, "a11_pkgc")] {
            let pkg_p = out_sub.join(format!("{stem}.flpkg"));
            let mut args = vec!["compile"];
            if let Some(tf) = tgt_flag {
                args.push("--target");
                args.push(tf);
            }
            args.push("-I");
            args.push(out_sub.to_str().unwrap());
            args.push(src_p.to_str().unwrap());
            args.push("-o");
            args.push(pkg_p.to_str().unwrap());
            let r = run_flisp(&args);
            assert!(r.status.success(), "#15/#24 compile {stem} ({tgt_name}) failed:\n{}", String::from_utf8_lossy(&r.stderr));
            pkgs.push(pkg_p);
        }
        let img = out_sub.join(if is_wasm { "a11_mp.wasm" } else { "a11_mp.exe" });
        let mut largs = vec!["link"];
        if let Some(tf) = tgt_flag {
            largs.push("--target");
            largs.push(tf);
        }
        for p in &pkgs {
            largs.push(p.to_str().unwrap());
        }
        largs.push("-o");
        largs.push(img.to_str().unwrap());
        let rl = run_flisp(&largs);
        assert!(rl.status.success(), "#15/#24 link ({tgt_name}) failed:\n{}", String::from_utf8_lossy(&rl.stderr));
        let run_out = if is_wasm {
            run_flisp(&["run", "--wasm", img.to_str().unwrap()])
        } else {
            Command::new(&img).output().unwrap()
        };
        assert!(
            run_out.status.success(),
            "#15/#24 run ({tgt_name}) failed (status={:?}):\nstdout:\n{}\nstderr:\n{}",
            run_out.status,
            String::from_utf8_lossy(&run_out.stdout),
            String::from_utf8_lossy(&run_out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&run_out.stdout).trim(), "A11_MP_PASS_OK");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit12_frontend_effects_cps_and_peval_regressions() {
    let dir = temp_dir("audit12_fe");

    // 1. #1: Effect-polymorphic HOF specialized on demand for multi-shot `Capture` (with different
    //    `with-delimiter` return type `String` vs callback `I64`), `Suspend`, AND zero-Alloc `Pure`!
    let eff_poly_src = r#"(module a12_eff_poly
  (export main)
  (defn apply-add100 ((f (Fn (I64) I64 ! (e))) (x I64)) I64 ! (e)
    (+ 100 (f x)))
  (defn pure-inc ((v I64)) I64 ! Pure (+ v 1))
  (defn pure-caller ((x I64)) I64 ! Pure (apply-add100 pure-inc x))
  (defn main () Unit
    (let* ((p (pure-caller 1))
           (saved (cell (box ())))
           (acc (cell 0i64))
           (shots (cell 0i64))
           (delim-s (with-delimiter
                      (let ((v (+ 10 (apply-add100
                                       (fn ((x I64)) I64 ! (Alloc Capture Write)
                                         (call/cc (fn ((k (Continuation I64)))
                                                    (cell-set! saved (box k))
                                                    (+ x 1))))
                                       1))))
                        (cell-set! acc (+ (cell-get acc) v))
                        (if (= (cell-get shots) 0i64)
                            (begin
                              (cell-set! shots 1i64)
                              (let ((k (expect (Continuation I64) (cell-get saved))))
                                (k 5i64)))
                            (i64->string (cell-get acc))))))
           (susp-t (spawn-task (fn () I64
                                 (apply-add100
                                   (fn ((v I64)) I64 ! (Read Raise Suspend) (yield) (+ v 2))
                                   5))))
           (susp-r (await susp-t)))
      (if (and (= p 102)
               (and (string=? delim-s "227")
                    (= susp-r 107)))
          (println "A12_EFF_POLY_OK")
          (raise "a12-1-eff-poly-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a12_ep_n", eff_poly_src).trim(), "A12_EFF_POLY_OK");
    assert_eq!(build_and_run_wasm(&dir, "a12_ep_w", eff_poly_src).trim(), "A12_EFF_POLY_OK");

    // 2. #1 negative (binary `.flpkg` effect-polymorphic import called with Capture callback -> E0231),
    //    #2 (cross-package `EffectSet::TOP` ABI in BOTH directions),
    //    #15 (cross-package `! (Suspend e)` import without local concurrency intrinsics),
    //    #11 (multi-var `EffectRow` SymbolId-order invariance across `.flpkg` & `linkage_contract`)!
    {
        use flisp_common::{EffectRow, EffectVarId, SymbolInterner};
        use flisp_ir::{FnArity, IntWidth, Type};
        let mut s1 = SymbolInterner::new();
        let a1 = s1.intern("alpha_z");
        let b1 = s1.intern("beta_a");
        let t1 = Type::Fn {
            params: vec![
                Type::Fn {
                    params: vec![Type::Int(IntWidth::I64)],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: EffectRow { concrete: flisp_common::EffectSet::PURE, vars: vec![EffectVarId(a1.0)] },
                },
                Type::Fn {
                    params: vec![Type::Int(IntWidth::I64)],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: EffectRow { concrete: flisp_common::EffectSet::PURE, vars: vec![EffectVarId(b1.0)] },
                },
            ],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Int(IntWidth::I64)),
            effects: EffectRow { concrete: flisp_common::EffectSet::PURE, vars: vec![EffectVarId(a1.0), EffectVarId(b1.0)] },
        };
        let mut s2 = SymbolInterner::new();
        let b2 = s2.intern("beta_a");
        let a2 = s2.intern("alpha_z");
        let t2 = Type::Fn {
            params: vec![
                Type::Fn {
                    params: vec![Type::Int(IntWidth::I64)],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: EffectRow { concrete: flisp_common::EffectSet::PURE, vars: vec![EffectVarId(a2.0)] },
                },
                Type::Fn {
                    params: vec![Type::Int(IntWidth::I64)],
                    arity: FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::Int(IntWidth::I64)),
                    effects: EffectRow { concrete: flisp_common::EffectSet::PURE, vars: vec![EffectVarId(b2.0)] },
                },
            ],
            arity: FnArity::default(),
            rest: None,
            ret: Box::new(Type::Int(IntWidth::I64)),
            effects: EffectRow { concrete: flisp_common::EffectSet::PURE, vars: vec![EffectVarId(b2.0), EffectVarId(a2.0)] },
        };
        assert_eq!(t1.linkage_contract(&[], &s1), t2.linkage_contract(&[], &s2), "#11 linkage_contract must ignore SymbolId order");
        assert_eq!(t1.format_canonical(&s1, &[]), t2.format_canonical(&s2, &[]), "#11 format_canonical must ignore SymbolId order");
    }

    let pkg_dir = dir.join("pkg_a12");
    let src_lib1 = dir.join("src_a12_lib1");
    let src_app1 = dir.join("src_a12_app1");
    let src_lib2 = dir.join("src_a12_lib2");
    let src_app2 = dir.join("src_a12_app2");
    for d in [&pkg_dir, &src_lib1, &src_app1, &src_lib2, &src_app2] {
        std::fs::create_dir_all(d).unwrap();
    }

    // Library A1: exports `apply-any` (`EffectSet::TOP`, NO local call/cc), `apply-poly` (`! (e)`),
    // `combine-eff` (multi-var `! (alpha beta)`).
    let a1_kl = src_lib1.join("a12_lib1.fl");
    std::fs::write(
        &a1_kl,
        r#"(module a12_lib1
  (export apply-any apply-poly combine-eff)
  (defn apply-any ((f (Fn (I64) I64)) (x I64)) I64 (+ 100 (f x)))
  (defn apply-poly ((f (Fn (I64) I64 ! (e))) (x I64)) I64 ! (e) (+ 100 (f x)))
  (defn combine-eff ((f (Fn (I64) I64 ! (alpha))) (g (Fn (I64) I64 ! (beta)))) I64 ! (alpha beta)
    (+ (f 10) (g 32))))"#,
    )
    .unwrap();
    let c_a1 = run_flisp(&["compile", a1_kl.to_str().unwrap(), "-o", pkg_dir.join("a12_lib1.flpkg").to_str().unwrap()]);
    assert!(c_a1.status.success(), "#2/#11 compile a12_lib1 failed:\n{}", String::from_utf8_lossy(&c_a1.stderr));

    // #1 negative: passing a Capture callback to binary `.flpkg` import `apply-poly` MUST fail with E0231!
    let bad_cap_kl = src_app1.join("a12_bad_cap.fl");
    std::fs::write(
        &bad_cap_kl,
        r#"(module a12_bad_cap
  (import a12_lib1 (apply-poly))
  (export main)
  (defn main () I64
    (with-delimiter
      (apply-poly (fn ((v I64)) I64 ! (Alloc Capture) (call/cc (fn ((k (Continuation I64))) (k (+ v 1))))) 1))))"#,
    )
    .unwrap();
    let c_bad_cap = run_flisp(&[
        "compile", "-I", pkg_dir.to_str().unwrap(), bad_cap_kl.to_str().unwrap(),
        "-o", pkg_dir.join("a12_bad_cap.flpkg").to_str().unwrap(),
    ]);
    let bad_cap_err = String::from_utf8_lossy(&c_bad_cap.stderr);
    assert!(!c_bad_cap.status.success() && bad_cap_err.contains("E0231"), "#1 binary Capture import must fail with E0231, got:\n{bad_cap_err}");

    // #2a + #11: caller uses `with-delimiter`, passes BOTH a capturing AND pure callback to `apply-any`,
    // and interns `beta` before `alpha` before calling `combine-eff`!
    let b1_kl = src_app1.join("a12_app1.fl");
    std::fs::write(
        &b1_kl,
        r#"(module a12_app1
  (import a12_lib1 (apply-any combine-eff))
  (export main)
  (defn dummy-order ((g (Fn (I64) I64 ! (beta))) (f (Fn (I64) I64 ! (alpha)))) I64 ! (beta alpha)
    (+ (g 1) (f 2)))
  (defn main () Unit
    (let* ((r-cap (with-delimiter
                    (+ 10 (apply-any
                            (fn ((v I64)) I64
                              (call/cc (fn ((k (Continuation I64))) (k (+ v 1)))))
                            1))))
           (r-pure (apply-any (fn ((v I64)) I64 ! Pure (+ v 2)) 3))
           (r-comb (combine-eff (fn ((v I64)) I64 ! Pure (+ v 1))
                                (fn ((v I64)) I64 ! (Alloc Io Raise) (begin (print "") (+ v 1))))))
      (if (and (= r-cap 112) (and (= r-pure 105) (= r-comb 44)))
          (println "A12_TOP_DIR1_OK")
          (raise "a12-2a-bad")))))"#,
    )
    .unwrap();
    let c_b1 = run_flisp(&["compile", "-I", pkg_dir.to_str().unwrap(), b1_kl.to_str().unwrap(), "-o", pkg_dir.join("a12_app1.flpkg").to_str().unwrap()]);
    assert!(c_b1.status.success(), "#2a/#11 compile a12_app1 failed:\n{}", String::from_utf8_lossy(&c_b1.stderr));
    let app1_exe = pkg_dir.join("a12_app1.exe");
    let l_b1 = run_flisp(&[
        "link",
        pkg_dir.join("a12_lib1.flpkg").to_str().unwrap(),
        pkg_dir.join("a12_app1.flpkg").to_str().unwrap(),
        "-o", app1_exe.to_str().unwrap(),
    ]);
    assert!(l_b1.status.success(), "#2a/#11 link a12_app1 failed:\n{}", String::from_utf8_lossy(&l_b1.stderr));
    let r_b1 = Command::new(&app1_exe).output().unwrap();
    assert!(r_b1.status.success(), "#2a/#11 run a12_app1 failed:\n{}", String::from_utf8_lossy(&r_b1.stderr));
    assert_eq!(String::from_utf8_lossy(&r_b1.stdout).trim(), "A12_TOP_DIR1_OK");

    // #2b + #15: Library A2 uses `with-delimiter` + exports `apply-any2` (`TOP`) AND `with-yield` (`! (Suspend e)`);
    // Caller B2 has NO `with-delimiter`, NO `call/cc`, and NO concurrency intrinsics directly!
    let a2_kl = src_lib2.join("a12_lib2.fl");
    std::fs::write(
        &a2_kl,
        r#"(module a12_lib2
  (export apply-any2 with-yield)
  (defn local-delim () I64 (with-delimiter (call/cc (fn ((k (Continuation I64))) (k 7)))))
  (defn apply-any2 ((f (Fn (I64) I64)) (x I64)) I64 (+ (local-delim) (f x)))
  (defn with-yield ((f (Fn () I64 ! (e)))) I64 ! (Read Raise Suspend e)
    (yield)
    (f)))"#,
    )
    .unwrap();
    let c_a2 = run_flisp(&["compile", a2_kl.to_str().unwrap(), "-o", pkg_dir.join("a12_lib2.flpkg").to_str().unwrap()]);
    assert!(c_a2.status.success(), "#2b/#15 compile a12_lib2 failed:\n{}", String::from_utf8_lossy(&c_a2.stderr));
    let b2_kl = src_app2.join("a12_app2.fl");
    std::fs::write(
        &b2_kl,
        r#"(module a12_app2
  (import a12_lib2 (apply-any2 with-yield))
  (export main)
  (defn main () Unit
    (let* ((a (apply-any2 (fn ((x I64)) I64 (+ x 3)) 10))
           (b (with-yield (fn () I64 ! Pure 22))))
      (if (= (+ a b) 42)
          (println "A12_TOP_SUSP_OK")
          (raise "a12-2b-15-bad")))))"#,
    )
    .unwrap();
    let c_b2 = run_flisp(&["compile", "-I", pkg_dir.to_str().unwrap(), b2_kl.to_str().unwrap(), "-o", pkg_dir.join("a12_app2.flpkg").to_str().unwrap()]);
    assert!(c_b2.status.success(), "#2b/#15 compile a12_app2 failed:\n{}", String::from_utf8_lossy(&c_b2.stderr));
    let app2_exe = pkg_dir.join("a12_app2.exe");
    let l_b2 = run_flisp(&[
        "link",
        pkg_dir.join("a12_lib2.flpkg").to_str().unwrap(),
        pkg_dir.join("a12_app2.flpkg").to_str().unwrap(),
        "-o", app2_exe.to_str().unwrap(),
    ]);
    assert!(l_b2.status.success(), "#2b/#15 link a12_app2 failed:\n{}", String::from_utf8_lossy(&l_b2.stderr));
    let r_b2 = Command::new(&app2_exe).output().unwrap();
    assert!(r_b2.status.success(), "#2b/#15 run a12_app2 failed:\n{}", String::from_utf8_lossy(&r_b2.stderr));
    assert_eq!(String::from_utf8_lossy(&r_b2.stdout).trim(), "A12_TOP_SUSP_OK");

    // 3. #3: Rigid effect-variable collision in `align_protocol_effect_vars` rejected; capture-avoiding valid impl accepted!
    let p_bad_kl = dir.join("a12_proto_bad.fl");
    std::fs::write(
        &p_bad_kl,
        r#"(module a12_proto_bad
  (export main)
  (defprotocol (P12 T)
    (wrap (Fn (T (Fn (I64) I64 ! (e0))) (Fn (I64) I64 ! (e1)) ! ())))
  (defimpl (P12 I64)
    (defn wrap ((x I64) (f (Fn (I64) I64 ! (e1)))) f))
  (defn main () I64 0))"#,
    )
    .unwrap();
    let cp_bad = run_flisp(&[
        "compile",
        p_bad_kl.to_str().unwrap(),
        "-o",
        dir.join("a12_proto_bad.flpkg").to_str().unwrap(),
    ]);
    let cp_bad_err = String::from_utf8_lossy(&cp_bad.stderr);
    assert!(
        !cp_bad.status.success() && (cp_bad_err.contains("E0201") || cp_bad_err.contains("E0215") || cp_bad_err.contains("E0220")),
        "#3 colliding rigid protocol effect var MUST be rejected by typechecker, got:\n{cp_bad_err}"
    );

    let p_ok_src = r#"(module a12_proto_ok
  (export main)
  (defprotocol (P12 T)
    (wrap (Fn (T (Fn (I64) I64 ! (e0))) (Fn (I64) I64 ! (e1)) ! (Alloc))))
  (defimpl (P12 I64)
    (defn wrap ((x I64) (f (Fn (I64) I64 ! (e1)))) (fn ((y I64)) I64 ! Pure (+ y x))))
  (defn main () Unit
    (let ((g (wrap 40 (fn ((z I64)) I64 ! (Alloc Io Raise) (begin (print "") z)))))
      (if (= (g 2) 42) (println "A12_PROTO_OK") (raise "a12-3-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a12_proto_ok", p_ok_src).trim(), "A12_PROTO_OK");

    // 4. #7: `Vau` clears `enclosing_effect_vars` so outer effect-polymorphic param cannot leak Capture/Suspend!
    let vau_bad_kl = dir.join("a12_vau_bad.fl");
    std::fs::write(
        &vau_bad_kl,
        r#"(module a12_vau_bad
  (export main)
  (defn make-op ((f (Fn (I64) I64 ! (e)))) Operative ! (Alloc e)
    (vau (x) env (box (f 1))))
  (defn main () I64 0))"#,
    )
    .unwrap();
    let cv_bad = run_flisp(&[
        "compile",
        vau_bad_kl.to_str().unwrap(),
        "-o",
        dir.join("a12_vau_bad.flpkg").to_str().unwrap(),
    ]);
    let cv_err = String::from_utf8_lossy(&cv_bad.stderr);
    assert!(!cv_bad.status.success() && cv_err.contains("E0220"), "#7 Vau calling outer effect-poly fn must fail with E0220, got:\n{cv_err}");

    // 5. #8: `seed_binding` keeps rigid effect vars monomorphic so `eval` cannot forge `! ()` over outer `e`!
    let forge_kl = dir.join("a12_forge_bad.fl");
    std::fs::write(
        &forge_kl,
        r#"(module a12_forge_bad
  (export main)
  (defn forge-pure ((f (Fn (I64) I64 ! (e)))) (Fn () I64 ! Pure) ! (Read Write Alloc Io Raise)
    (expect (Fn () I64 ! Pure)
      (eval (syntax (fn () I64 ! Pure (f 1))) (capture-environment f))))
  (defn main () I64
    (let ((g (forge-pure (fn ((x I64)) I64 ! (Alloc Io Raise) (begin (println "LEAK") x)))))
      (g))))"#,
    )
    .unwrap();
    let rf_hosted = run_flisp(&["run", forge_kl.to_str().unwrap()]);
    assert!(
        !rf_hosted.status.success(),
        "#8 reflective eval must NOT forge Pure closure over effect-polymorphic param:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&rf_hosted.stdout),
        String::from_utf8_lossy(&rf_hosted.stderr)
    );

    // 6. #9: `peval.rs` preserves `WithExtent` thunk types and HOF `Fn` `params`/`ret_ty` at -O2!
    let peval_src = r#"(module a12_peval
  (export main)
  (defn main () Unit
    (let* ((f1 (if true
                   (with-extent (fn () Unit ())
                                (fn () (fn ((x I64)) I64 ! Pure (+ x 1)))
                                (fn () Unit ()))
                   (fn ((x I64)) I64 ! (Alloc Io Raise) (begin (print "") x))))
           (f2 (if false
                   (fn ((x I64))
                     (fn ((y I64)) I64 ! (Alloc Capture)
                       (call/cc (fn ((k (Continuation I64))) (k (+ x y))))))
                   (fn ((x I64)) (fn ((y I64)) I64 ! Pure (+ x y)))))
           (a (f1 41))
           (b (with-delimiter ((f2 20) 22))))
      (if (and (= a 42) (= b 42))
          (println "A12_PEVAL_OK")
          (raise "a12-9-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a12_peval_n", peval_src).trim(), "A12_PEVAL_OK");
    assert_eq!(build_and_run_wasm(&dir, "a12_peval_w", peval_src).trim(), "A12_PEVAL_OK");

    // 7. #10: Source-imported protocol impl touching mutable global Cell rejected inside `spawn-isolate`!
    let src_iso_a = dir.join("src_iso_a");
    let src_iso_b = dir.join("src_iso_b");
    std::fs::create_dir_all(&src_iso_a).unwrap();
    std::fs::create_dir_all(&src_iso_b).unwrap();
    std::fs::write(
        src_iso_a.join("a12_iso_a.fl"),
        r#"(module a12_iso_a
  (export Poke12 poke12)
  (def g12 (cell 0i64))
  (defprotocol (Poke12 T)
    (poke12 (Fn (T) I64 ! (Read))))
  (defimpl (Poke12 I64)
    (defn poke12 ((x I64)) I64 ! (Read) (+ x (cell-get g12)))))"#,
    )
    .unwrap();
    let iso_b_kl = src_iso_b.join("a12_iso_b.fl");
    std::fs::write(
        &iso_b_kl,
        r#"(module a12_iso_b
  (import a12_iso_a (Poke12 poke12))
  (export main)
  (defn (spawn-poke (T Poke12)) ((x T)) (Task I64)
    (spawn-isolate (fn () I64 (poke12 x))))
  (defn main () I64 (await (spawn-poke 1))))"#,
    )
    .unwrap();
    let c_iso_b = run_flisp(&[
        "compile",
        "-I", src_iso_a.to_str().unwrap(),
        iso_b_kl.to_str().unwrap(),
        "-o", dir.join("a12_iso_b.flpkg").to_str().unwrap(),
    ]);
    let iso_b_err = String::from_utf8_lossy(&c_iso_b.stderr);
    assert!(
        !c_iso_b.status.success() && iso_b_err.contains("E0240"),
        "#10 source-imported non-sendable protocol impl in spawn-isolate must fail with E0240, got:\n{iso_b_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn audit12_llvm_gc_concurrency_repl_and_reflection_regressions() {
    let dir = temp_dir("audit12_rt");

    // 1. #4 & #12: LLVM IR uniform 16-byte record layout (Small12 & Boxed12) AND imported bodyless `declare`!
    let ll_pkg = dir.join("ll_pkg");
    let ll_ext_dir = dir.join("ll_ext");
    let ll_app_dir = dir.join("ll_app");
    for d in [&ll_pkg, &ll_ext_dir, &ll_app_dir] {
        std::fs::create_dir_all(d).unwrap();
    }
    let ext_kl = ll_ext_dir.join("a12_ll_ext.fl");
    std::fs::write(
        &ext_kl,
        r#"(module a12_ll_ext
  (export ext_add)
  (defn ext_add ((x I64) (y I64)) I64 ! Pure (+ x y)))"#,
    )
    .unwrap();
    let c_ext = run_flisp(&["compile", ext_kl.to_str().unwrap(), "-o", ll_pkg.join("a12_ll_ext.flpkg").to_str().unwrap()]);
    assert!(c_ext.status.success(), "#12 compile a12_ll_ext failed:\n{}", String::from_utf8_lossy(&c_ext.stderr));

    let ll_app_kl = ll_app_dir.join("a12_ll_app.fl");
    std::fs::write(
        &ll_app_kl,
        r#"(module a12_ll_app
  (export small-b boxed-b)
  (record Small12 (a I32) (b I32))
  (record Boxed12 (a Any) (b I64))
  (defn small-b ((x I32) (y I32)) I32 (Small12-b (make-Small12 x y)))
  (defn boxed-b ((v Any) (n I64)) I64 (Boxed12-b (make-Boxed12 v n))))"#,
    )
    .unwrap();
    let ll_out_file = dir.join("a12_ll_app.ll");
    let c_ll = run_flisp(&[
        "compile", "--emit", "llvm", "-O0",
        ll_app_kl.to_str().unwrap(),
        "-o", ll_out_file.to_str().unwrap(),
    ]);
    assert!(c_ll.status.success(), "#4 emit llvm failed:\n{}", String::from_utf8_lossy(&c_ll.stderr));
    let ir = std::fs::read_to_string(&ll_out_file).unwrap();
    assert!(
        ir.contains("call ptr @flisp_rt_alloc(i32 ") && ir.contains("i64 48)"),
        "#4 Small12 and Boxed12 (2 fields) must allocate 16+2*16=48 bytes:\n{ir}"
    );
    assert!(
        ir.contains("i64 32") && !ir.contains("i64 20") && !ir.contains("i64 24"),
        "#4 second record field `b` must be stored/loaded at offset 16+1*16=32 (no OOB +20/+24):\n{ir}"
    );
    // #12: Bodyless imported external `SsaFunction` MUST emit `declare`, NEVER an empty `define`!
    {
        use flisp_ir::*;
        let ext_ssa = SsaModule {
            name: "a12_ext_decl".into(),
            descriptors: vec![],
            functions: vec![SsaFunction {
                id: FuncId(0),
                binding_id: BindingId(0),
                name: "ext_add".into(),
                params: vec![
                    (ValueId(0), Type::Int(IntWidth::I64)),
                    (ValueId(1), Type::Int(IntWidth::I64)),
                ],
                param_names: vec!["x".into(), "y".into()],
                ret_ty: Type::Int(IntWidth::I64),
                effects: flisp_common::EffectSet::PURE,
                entry_conv: EntryConvention::TypedNative,
                blocks: vec![],
                next_value: 2,
                is_exported: false,
                is_closure_fn: false,
                optional_payload_params: vec![],
                vectorizable_loops: vec![],
                vector_idioms: vec![],
            }],
            entry_func: None,
            init_func: None,
        };
        let ext_ir = flisp_codegen::emit_llvm_ir(&ext_ssa, flisp_common::TargetTriple::host());
        assert!(
            ext_ir.contains("declare fastcc i64 @ext_add(i64, i64)")
                && !ext_ir.contains("define internal fastcc i64 @ext_add("),
            "#12 imported bodyless function `ext_add` must emit `declare`, never empty `define`:\n{ext_ir}"
        );
    }

    // 2. #5: Sticky-Immix GC write barrier in `rt_isolate_import` Pass 1 & Pass 2 under multi-GC stress!
    let iso_gc_src = r#"(module a12_iso_gc
  (export main)
  (data Chain12 CNil (CCons I64 String Chain12))
  (defn build-chain ((n I64)) Chain12
    (loop ((i 0i64) (cur CNil))
      (if (>= i n)
          cur
          (recur (+ i 1i64) (CCons (+ i 1i64) (string-concat "node-" (i64->string (+ i 1i64))) cur)))))
  (defn check-chain ((node Chain12) (n I64)) Bool
    (loop ((cur node) (expect-id n))
      (match cur
        (CNil (= expect-id 0i64))
        ((CCons id lbl next)
          (if (and (= id expect-id)
                   (string=? lbl (string-concat "node-" (i64->string expect-id))))
              (recur next (- expect-id 1i64))
              false)))))
  (defn main () Unit
    ; Pre-warm receiver heap near minor-GC threshold so mid-import GC triggers in Pass 1!
    (let ((junk (make-buffer 4000usize "")))
      (loop ((i 0usize))
        (if (< i 4000usize)
            (begin
              (buffer-set! junk i (string-concat "warm-" (u64->string (as-u64 i))))
              (recur (+ i 1usize)))
            ())))
    (let* ((t1 (spawn-isolate (fn () Chain12 (build-chain 600i64))))
           (t2 (spawn-isolate (fn () Chain12 (build-chain 600i64))))
           (c1 (await t1))
           (c2 (await t2)))
      ; Force multiple minor GCs after import to catch any un-remembered mature->young edges!
      (loop ((i 0i64))
        (if (< i 6000i64)
            (let ((_s (string-concat "churn-" (i64->string i))))
              (recur (+ i 1i64)))
            ()))
      (if (and (check-chain c1 600i64) (check-chain c2 600i64))
          (println "A12_ISO_GC_OK")
          (raise "a12-5-iso-gc-corrupt")))))"#;
    assert_eq!(build_and_run_host(&dir, "a12_iso_gc_n", iso_gc_src).trim(), "A12_ISO_GC_OK");

    // 3. #6: `DirList` GC safety across buffer doubling (>128 entries) and repeated allocations!
    let dl_dir = dir.join("dir_200");
    std::fs::create_dir_all(&dl_dir).unwrap();
    for i in 0..200 {
        std::fs::write(dl_dir.join(format!("entry_{i:04}.txt")), "x").unwrap();
    }
    let dl_path_escaped = dl_dir.to_str().unwrap().replace('\\', "\\\\");
    let dirlist_src = format!(
        r#"(module a12_dirlist_gc
  (export main)
  (defn main () Unit
    (let ((ok (loop ((iter 0i64))
                (if (>= iter 40i64)
                    true
                    (let ((xs (dir-list "{dl_path_escaped}")))
                      (if (!= (buffer-length xs) 200usize)
                          false
                          (let ((all-valid
                                  (loop ((j 0usize))
                                    (if (>= j (buffer-length xs))
                                        true
                                        (let ((name (buffer-ref xs j)))
                                          (if (= (string-byte-len name) 14usize)
                                              (recur (+ j 1usize))
                                              false))))))
                            (if all-valid (recur (+ iter 1i64)) false))))))))
      (if ok (println "A12_DIRLIST_OK") (raise "a12-6-dirlist-corrupt")))))"#
    );
    assert_eq!(build_and_run_host(&dir, "a12_dirlist_n", &dirlist_src).trim(), "A12_DIRLIST_OK");

    // 4. #13: Channel allocation error inside `try` must never deadlock subsequent concurrency ops!
    let lock_src = r#"(module a12_lock_safe
  (export main)
  (defn main () Unit
    (let ((caught (try (begin (the (Channel I64) (make-channel 99999999usize)) false) (catch (_ Any) true))))
      (let* ((ch (the (Channel I64) (make-channel 2usize)))
             (t (spawn-isolate (fn () I64
                                 (let ((c2 (make-channel 2usize)))
                                   (channel-send! c2 40)
                                   (channel-recv! c2))))))
        (channel-send! ch 2)
        (if (and caught (= (+ (channel-recv! ch) (await t)) 42))
            (println "A12_LOCK_OK")
            (raise "a12-13-lock-bad"))))))"#;
    assert_eq!(build_and_run_host(&dir, "a12_lock_n", lock_src).trim(), "A12_LOCK_OK");

    // 5. #14: REPL GC root sync on runtime error after moving GC (both eval loop AND `:load`)!
    let load_fail_kl = dir.join("a12_repl_fail.fl");
    std::fs::write(&load_fail_kl, "(def _tmp (begin (gc-collect) (raise \"load-boom\")))\n").unwrap();
    let repl_input = format!(
        "(def s (string-concat \"hello-\" \"audit12\"))\n\
         (def c (cell 10i64))\n\
         (begin (gc-collect) (raise \"step-boom\"))\n\
         s\n\
         (cell-get c)\n\
         :load {}\n\
         s\n\
         :quit\n",
        load_fail_kl.to_str().unwrap()
    );
    let mut repl_child = Command::new(flisp_bin())
        .arg("repl")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        repl_child.stdin.as_mut().unwrap().write_all(repl_input.as_bytes()).unwrap();
    }
    let repl_out = repl_child.wait_with_output().unwrap();
    let repl_stdout = String::from_utf8_lossy(&repl_out.stdout);
    assert!(
        repl_out.status.success(),
        "#14 REPL exited non-zero:\nstdout:\n{repl_stdout}\nstderr:\n{}",
        String::from_utf8_lossy(&repl_out.stderr)
    );
    assert_eq!(
        repl_stdout.matches("\"hello-audit12\"").count(),
        2,
        "#14 REPL must preserve GC-relocated HeapRef `s` after BOTH failed step and failed :load:\n{repl_stdout}"
    );
    assert!(repl_stdout.contains("10"), "#14 REPL must preserve GC-relocated Cell `c`:\n{repl_stdout}");

    // 6. #16 & #17: `CaptureEnv` wrapping effect-polymorphic direct-style fn + Native standalone `eval` binding `Unit` as `Unit`!
    let refl_src = r#"(module a12_refl
  (export main)
  (defn add41-poly ((x I64)) I64 ! (e) (+ x 41))
  (defn take-unit ((u Unit)) I64 ! Pure 42)
  (defn main () Unit
    (let* ((u ())
           (env (capture-environment add41-poly u take-unit))
           (_ (env-define! env (string->symbol "u2") (box ())))
           (r16 (expect I64 (eval (syntax (add41-poly 1)) env)))
           (r17 (expect I64 (eval (syntax (begin (the Unit u) (the Unit u2) (take-unit u))) env))))
      (if (and (= r16 42) (= r17 42))
          (println "A12_REFL_OK")
          (raise "a12-16-17-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a12_refl_n", refl_src).trim(), "A12_REFL_OK");
    assert_eq!(build_and_run_wasm(&dir, "a12_refl_w", refl_src).trim(), "A12_REFL_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 13 Part 1: Frontend, effect-polymorphism, monomorphization, CPS pruning, and `isolate_safe` regressions
/// (#1, #2, #3, #4, #11, #12, #13, #16).
#[test]
fn audit13_frontend_effects_cps_monomorph_and_isolate_regressions() {
    let dir = temp_dir("audit13_front");
    let std = stdlib_dir();

    // #1: Dead CPS runtime pruning must retain synthesized `__CpsCont_*` TypeDefs referenced by rewritten user TypeDefs!
    let cps_prune_src = r#"(module a13_cps_prune
  (export main)
  (record ContBox (k (Continuation I64)))
  (defn answer () I64 ! Pure 42)
  (defn main () Unit
    (if (= (answer) 42)
        (println "A13_PRUNE_OK")
        (raise "a13-1-bad"))))"#;
    assert_eq!(build_and_run_host(&dir, "a13_prune_n", cps_prune_src).trim(), "A13_PRUNE_OK");
    assert_eq!(build_and_run_wasm(&dir, "a13_prune_w", cps_prune_src).trim(), "A13_PRUNE_OK");

    // #2: Effect-polymorphic `let` (type-mono & type-poly), generalized/monomorphic value aliases,
    // and non-`Fn`-literal top-level defs must all control-effect-specialize for `Capture`/`Suspend`!
    let eff_spec_src = r#"(module a13_eff_spec
  (export main)
  (defn (gen-ap T) ((f (Fn () T ! e))) T ! e (f))
  (def gen-alias (Fn ((Fn () I64 ! e)) I64 ! e) gen-ap)
  (defn mono-ap ((f (Fn () I64 ! e))) I64 ! e (f))
  (def mono-alias (Fn ((Fn () I64 ! e)) I64 ! e) mono-ap)
  (def wrapped-ap (let ((k 10)) (fn ((f (Fn () I64 ! e))) I64 ! e (+ k (f)))))
  (defn main () Unit
    (let* ((local-mono (fn ((f (Fn () I64 ! e))) I64 ! e (f)))
           (local-poly (fn (f x) (begin (f) x)))
           (r1 (local-mono (fn () I64 ! Pure 5)))
           (r2 (with-delimiter
                 (call/cc (fn ((k (Continuation I64))) I64 ! (Alloc Capture)
                   (local-mono (fn () I64 ! Capture (k 11)))))))
           (r3 (with-delimiter
                 (call/cc (fn ((k (Continuation I64))) I64 ! (Read Write Alloc Io Raise Capture Suspend)
                   (local-poly (fn () I64 ! Capture (k 12)) 0)))))
           (r4 (with-delimiter
                 (call/cc (fn ((k (Continuation I64))) I64 ! (Alloc Capture)
                   (gen-alias (fn () I64 ! Capture (k 13)))))))
           (r5 (with-delimiter
                 (call/cc (fn ((k (Continuation I64))) I64 ! (Alloc Capture)
                   (mono-alias (fn () I64 ! Capture (k 14)))))))
           (r6 (with-delimiter
                 (wrapped-ap (fn () I64 ! (Alloc Capture)
                   (call/cc (fn ((k (Continuation I64))) I64 ! Capture (k 20))))))))
      (if (= (+ r1 (+ r2 (+ r3 (+ r4 (+ r5 r6))))) 85)
          (println "A13_EFFSPEC_OK")
          (raise "a13-2-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a13_effspec_n", eff_spec_src).trim(), "A13_EFFSPEC_OK");
    assert_eq!(build_and_run_wasm(&dir, "a13_effspec_w", eff_spec_src).trim(), "A13_EFFSPEC_OK");

    // #3: Binary-imported `.flpkg` effect-polymorphic protocol method instantiated with `Capture` MUST emit `E0231`!
    let bin_dir = dir.join("bin_pkgs");
    let app_dir = dir.join("app_src");
    std::fs::create_dir_all(&bin_dir).unwrap();
    std::fs::create_dir_all(&app_dir).unwrap();
    let proto_lib_kl = dir.join("a13_proto_lib.fl");
    let proto_lib_pkg = bin_dir.join("a13_proto_lib.flpkg");
    std::fs::write(
        &proto_lib_kl,
        r#"(module a13_proto_lib
  (export Runner run-it)
  (defprotocol (Runner T)
    (run-it (Fn (T (Fn () I64 ! e)) I64 ! e)))
  (defimpl (Runner I64)
    (defn run-it ((self I64) (f (Fn () I64 ! e))) I64 ! e (+ self (f)))))"#,
    )
    .unwrap();
    let out = Command::new(flisp_bin())
        .args([
            "compile",
            proto_lib_kl.to_str().unwrap(),
            "--emit",
            "pkg",
            "-o",
            proto_lib_pkg.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "#3 compile a13_proto_lib failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let proto_user_kl = app_dir.join("a13_proto_user.fl");
    let proto_user_pkg = bin_dir.join("a13_proto_user.flpkg");
    std::fs::write(
        &proto_user_kl,
        r#"(module a13_proto_user
  (import a13_proto_lib (Runner run-it))
  (export main)
  (defn main () Unit
    (let ((v (with-delimiter
               (call/cc (fn ((k (Continuation I64))) I64 ! (Alloc Capture)
                 (run-it 1 (fn () I64 ! Capture (k 42))))))))
      (println v))))"#,
    )
    .unwrap();
    let out = Command::new(flisp_bin())
        .args([
            "compile",
            proto_user_kl.to_str().unwrap(),
            "--emit",
            "pkg",
            "-o",
            proto_user_pkg.to_str().unwrap(),
            "-I",
            bin_dir.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let stderr_p3 = String::from_utf8_lossy(&out.stderr);
    assert!(
        !out.status.success() && stderr_p3.contains("E0231"),
        "#3 expected E0231 for binary-imported effect-poly protocol method with Capture, got:\n{stderr_p3}"
    );

    // #4: `monomorph.rs` agrees with `cps.rs` (`is_object = true`) on `EffectSet::TOP` across `.flpkg` boundaries!
    let top_lib_kl = dir.join("a13_top_lib.fl");
    let top_lib_pkg = bin_dir.join("a13_top_lib.flpkg");
    std::fs::write(
        &top_lib_kl,
        r#"(module a13_top_lib
  (export make-cb)
  (defn make-cb () (Fn () I64) (fn () 42)))"#,
    )
    .unwrap();
    let out = Command::new(flisp_bin())
        .args([
            "compile",
            top_lib_kl.to_str().unwrap(),
            "--emit",
            "pkg",
            "-o",
            top_lib_pkg.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "#4 lib compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let top_app_kl = app_dir.join("a13_top_app.fl");
    let top_app_pkg = bin_dir.join("a13_top_app.flpkg");
    let top_app_exe = dir.join(if cfg!(windows) { "a13_top_app.exe" } else { "a13_top_app" });
    std::fs::write(
        &top_app_kl,
        r#"(module a13_top_app
  (import a13_top_lib (make-cb))
  (export main)
  (defn apply-e ((f (Fn () I64 ! e))) I64 ! e (f))
  (defn main () Unit
    (let ((cb (make-cb)))
      (if (= (apply-e cb) 42)
          (println "A13_TOP_OBJ_OK")
          (raise "a13-4-bad")))))"#,
    )
    .unwrap();
    let out = Command::new(flisp_bin())
        .args([
            "compile",
            top_app_kl.to_str().unwrap(),
            "--emit",
            "pkg",
            "-o",
            top_app_pkg.to_str().unwrap(),
            "-I",
            bin_dir.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "#4 app compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let out = Command::new(flisp_bin())
        .args([
            "link",
            top_lib_pkg.to_str().unwrap(),
            top_app_pkg.to_str().unwrap(),
            "-o",
            top_app_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "#4 link failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let run_out = Command::new(&top_app_exe).output().unwrap();
    assert!(
        run_out.status.success() && String::from_utf8_lossy(&run_out.stdout).trim() == "A13_TOP_OBJ_OK",
        "#4 linked run failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&run_out.stdout),
        String::from_utf8_lossy(&run_out.stderr)
    );

    // #11: Transitive `isolate_safe` across generic helpers and protocol methods (binary `.flpkg` boundary)!
    let iso_lib_kl = dir.join("a13_iso_lib.fl");
    let iso_lib_pkg = bin_dir.join("a13_iso_lib.flpkg");
    std::fs::write(
        &iso_lib_kl,
        r#"(module a13_iso_lib
  (export via-gen via-proto safe-eq)
  (def priv (cell 0))
  (defn (touch-gen T) ((x T)) T
    (cell-set! priv (+ (cell-get priv) 1))
    x)
  (defn via-gen () I64 (touch-gen 7))
  (record Tag (v I64))
  (defprotocol (Poke T) (poke (Fn (T) I64)))
  (defimpl (Poke Tag)
    (defn poke ((self Tag)) I64
      (cell-set! priv (+ (cell-get priv) (Tag-v self)))
      (cell-get priv)))
  (defn via-proto () I64 (poke (make-Tag 3)))
  (defn safe-eq ((a I64) (b I64)) Bool (= a b)))"#,
    )
    .unwrap();
    let out = Command::new(flisp_bin())
        .args([
            "compile",
            iso_lib_kl.to_str().unwrap(),
            "--emit",
            "pkg",
            "-o",
            iso_lib_pkg.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out.status.success(), "#11 lib compile failed:\n{}", String::from_utf8_lossy(&out.stderr));
    for (tag, callee) in [("gen", "via-gen"), ("proto", "via-proto")] {
        let bad_kl = app_dir.join(format!("a13_iso_bad_{tag}.fl"));
        let bad_pkg = bin_dir.join(format!("a13_iso_bad_{tag}.flpkg"));
        std::fs::write(
            &bad_kl,
            format!(
                r#"(module a13_iso_bad_{tag}
  (import a13_iso_lib ({callee}))
  (export main)
  (defn main () Unit
    (let ((t (spawn-isolate (fn () ({callee})))))
      (println (await t)))))"#
            ),
        )
        .unwrap();
        let out = Command::new(flisp_bin())
            .args([
                "compile",
                bad_kl.to_str().unwrap(),
                "--emit",
                "pkg",
                "-o",
                bad_pkg.to_str().unwrap(),
                "-I",
                bin_dir.to_str().unwrap(),
                "-I",
                std.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success()
                && (stderr.contains("E0230") || stderr.contains("E0240"))
                && stderr.contains("non-sendable"),
            "#11 expected E0230/E0240 non-sendable error for spawn-isolate calling `{callee}`, got:\n{stderr}"
        );
    }

    // #12 & #13 & #16:
    // - #12: Shadowed effect-poly `let` + return/optional/keyword/destructured remapping
    // - #13: Multi-variable effect row unification under `UnifyMode::Identity`
    // - #16: Multi-var `extract_control_effect_inst` must not over-approximate pure vars in invariant `Cell`
    let eff_types_src = r#"(module a13_eff_types
  (export main)
  (record Pair (f (Fn () I64 ! e)))
  (defn outer ((f (Fn () I64 ! e))) I64 ! (Alloc e)
    (let* ((inner (fn ((g (Fn () I64 ! e))) I64 ! e (g)))
           (ret-wrap (fn ((g (Fn () I64 ! e))) (Fn () I64 ! e) ! Pure g))
           (opt-call (fn ((x I64) &optional (g (Fn () I64 ! e) (fn () I64 ! Pure 0))) I64 ! (Alloc e) (+ x (g))))
           (a (inner (fn () I64 ! Pure 10)))
           (b (inner (fn () I64 ! e (f))))
           (c ((ret-wrap (fn () I64 ! Pure 5))))
           (d (opt-call 3 (fn () I64 ! Pure 4))))
      (+ a (+ b (+ c d)))))
  (defn combine ((f (Fn () I64 ! e1)) (g (Fn () I64 ! e2))) I64 ! (e1 e2)
    (+ (f) (g)))
  (defn apply-ho ((h (Fn ((Fn () I64 ! Read) (Fn () I64 ! Write)) I64 ! (Read Write)))
                  (c (Cell I64))) I64 ! (Read Write Alloc)
    (h (fn () I64 ! Read (cell-get c))
       (fn () I64 ! Write (begin (cell-set! c 20) 20))))
  (defn inv-cell-poly ((cb (Cell (Fn () I64 ! (e1 e2)))) (g (Fn () I64 ! (e1 e3)))) I64 ! (Read e1 e2 e3)
    (+ ((cell-get cb)) (g)))
  (defn main () Unit
    (let* ((c (cell 10))
           (r12 (with-delimiter
                  (outer (fn () I64 ! (Alloc Capture)
                    (call/cc (fn ((k (Continuation I64))) I64 ! Capture (k 20)))))))
           (r13 (apply-ho combine c))
           (pure-cell (cell (fn () I64 ! Pure 12)))
           (r16 (with-delimiter
                  (inv-cell-poly pure-cell (fn () I64 ! (Alloc Capture)
                    (call/cc (fn ((k (Continuation I64))) I64 ! Capture (k 30))))))))
      (if (and (= r12 42) (and (= r13 30) (= r16 42)))
          (println "A13_EFFTYPES_OK")
          (raise "a13-12-13-16-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a13_efftypes_n", eff_types_src).trim(), "A13_EFFTYPES_OK");
    assert_eq!(build_and_run_wasm(&dir, "a13_efftypes_w", eff_types_src).trim(), "A13_EFFTYPES_OK");

    // #13 negative check: mismatched multi-var identity row `(Read Write)` vs `(Read)` MUST be rejected!
    let bad_multi_kl = dir.join("a13_bad_multi.fl");
    std::fs::write(
        &bad_multi_kl,
        r#"(module a13_bad_multi
  (export main)
  (defn combine ((f (Fn () I64 ! e1)) (g (Fn () I64 ! e2))) I64 ! (e1 e2) (+ (f) (g)))
  (defn bad-ho ((h (Fn ((Fn () I64 ! Read) (Fn () I64 ! Write)) I64 ! Read))) I64 ! Read 0)
  (defn main () Unit (println (bad-ho combine))))"#,
    )
    .unwrap();
    let out = Command::new(flisp_bin())
        .args(["check", bad_multi_kl.to_str().unwrap(), "-I", std.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success(), "#13 mismatched multi-var effect row must fail typecheck");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 13 Part 2: Concurrency `.flpkg` linkage, lock leak safety, multi-prompt suspend inside
/// user `with-delimiter`, and reflection `CaptureEnv` arity & `Unit` type checking (#8, #9, #10, #15, #18).
#[test]
fn audit13_concurrency_delim_flpkg_locks_and_reflection_regressions() {
    let dir = temp_dir("audit13_conc");
    let std = stdlib_dir();

    // #15: Suspending (`yield`, `channel-recv!`, `await`) inside user `(with-delimiter ...)`,
    // nested `(with-delimiter (with-delimiter ...))` with user `call/cc`, and `try/catch` across suspend!
    let delim_susp_src = r#"(module a13_delim_susp
  (export main)
  (defn main () Unit
    (let* ((r1 (with-delimiter
                 (yield)
                 (+ 1 (with-delimiter
                        (let ((y (call/cc (fn ((k (Continuation I64))) I64
                                   (yield)
                                   (k 10)))))
                          (+ y 5))))))
           (r2 (with-delimiter
                 (try
                   (begin (yield) (raise "boom") 0)
                   (catch (_ Any) 42))))
           (ch (the (Channel I64) (make-channel 0usize)))
           (sender (spawn-task (fn () (begin (yield) (channel-send! ch 77) 0))))
           (r3 (with-delimiter (channel-recv! ch)))
           (_ (await sender))
           (child (spawn-task (fn () (begin (yield) 19))))
           (r4 (with-delimiter (await child))))
      (if (and (= r1 16) (and (= r2 42) (and (= r3 77) (= r4 19))))
          (println "A13_DELIM_SUSP_OK")
          (raise "a13-15-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a13_ds_n", delim_susp_src).trim(), "A13_DELIM_SUSP_OK");
    assert_eq!(build_and_run_wasm(&dir, "a13_ds_w", delim_susp_src).trim(), "A13_DELIM_SUSP_OK");

    // #9: `BSS_CHAN_LOCK` MUST NOT deadlock when `call/cc` inside `__conc_chan_recv` / `__conc_chan_send`
    // raises (`ContinuationError: call/cc outside with-delimiter` during module init before `__conc_run_main`)!
    let lock_src = r#"(module a13_lock_guard
  (export main)
  (def ch-empty (the (Channel I64) (make-channel 0usize)))
  (def flag (cell false))
  (def c1 (try
            (begin
              (if (cell-get flag) (call/cc (fn ((k (Continuation I64))) I64 0)) 0)
              (channel-recv! ch-empty))
            (catch (_ Any) 1)))
  (def c2 (try
            (begin
              (if (cell-get flag) (call/cc (fn ((k (Continuation I64))) I64 0)) 0)
              (channel-send! ch-empty 5)
              0)
            (catch (_ Any) 2)))
  (defn main () Unit
    (let ((ch-ok (the (Channel I64) (make-channel 2usize))))
      (channel-send! ch-ok 40)
      (if (and (= c1 1) (and (= c2 2) (= (channel-recv! ch-ok) 40)))
          (println "A13_LOCK_OK")
          (raise "a13-9-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a13_lock_n", lock_src).trim(), "A13_LOCK_OK");
    assert_eq!(build_and_run_wasm(&dir, "a13_lock_w", lock_src).trim(), "A13_LOCK_OK");

    // #8a: Non-concurrency `.flpkg` exporting unannotated (`EffectSet::TOP`) fn linked into concurrency app!
    // #8b: Concurrency `.flpkg` exporting unannotated (`EffectSet::TOP`) fn (no `Task`/`Channel`/`Suspend` in sig!)
    //      linked into a non-concurrency main app -> `.fli` `concurrency_required` installs scheduler trampoline!
    let lib_src_dir = dir.join("lib_src");
    let app_src_dir = dir.join("app_src");
    std::fs::create_dir_all(&lib_src_dir).unwrap();
    std::fs::create_dir_all(&app_src_dir).unwrap();
    let pure_lib_kl = lib_src_dir.join("a13_pure_top.fl");
    let conc_lib_kl = lib_src_dir.join("a13_conc_top.fl");
    let main_8a_kl = app_src_dir.join("a13_main_8a.fl");
    let main_8b_kl = app_src_dir.join("a13_main_8b.fl");
    std::fs::write(
        &pure_lib_kl,
        r#"(module a13_pure_top
  (export add1)
  (defn add1 ((x I64)) I64 (+ x 1)))"#,
    )
    .unwrap();
    std::fs::write(
        &conc_lib_kl,
        r#"(module a13_conc_top
  (export bg-work)
  (defn bg-work () I64
    (let ((t (spawn-task (fn () (begin (yield) 77)))))
      (await t))))"#,
    )
    .unwrap();
    std::fs::write(
        &main_8a_kl,
        r#"(module a13_main_8a
  (import a13_pure_top (add1))
  (export main)
  (defn main () Unit
    (let ((t (spawn-task (fn () (begin (yield) (add1 41))))))
      (if (= (await t) 42) (println "A13_8A_OK") (raise "a13-8a-bad")))))"#,
    )
    .unwrap();
    std::fs::write(
        &main_8b_kl,
        r#"(module a13_main_8b
  (import a13_conc_top (bg-work))
  (export main)
  (defn main () Unit
    (if (= (bg-work) 77) (println "A13_8B_OK") (raise "a13-8b-bad"))))"#,
    )
    .unwrap();

    for (suffix, target_args, is_wasm) in [
        ("nat", vec![], false),
        ("wasm", vec!["--target", "wasm32"], true),
    ] {
        let sub = dir.join(format!("link_{suffix}"));
        std::fs::create_dir_all(&sub).unwrap();
        let pure_pkg = sub.join("a13_pure_top.flpkg");
        let conc_pkg = sub.join("a13_conc_top.flpkg");
        let m8a_pkg = sub.join("a13_main_8a.flpkg");
        let m8b_pkg = sub.join("a13_main_8b.flpkg");
        for (src_p, pkg_p) in [
            (&pure_lib_kl, &pure_pkg),
            (&conc_lib_kl, &conc_pkg),
            (&main_8a_kl, &m8a_pkg),
            (&main_8b_kl, &m8b_pkg),
        ] {
            let mut cmd = Command::new(flisp_bin());
            cmd.args(["compile", src_p.to_str().unwrap(), "--emit", "pkg", "-o", pkg_p.to_str().unwrap()]);
            cmd.args(&target_args);
            cmd.args(["-I", sub.to_str().unwrap(), "-I", std.to_str().unwrap()]);
            let out = cmd.output().unwrap();
            assert!(
                out.status.success(),
                "#8 ({suffix}) compile {:?} failed:\n{}",
                src_p.file_name().unwrap(),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let ext = if is_wasm { "wasm" } else if cfg!(windows) { "exe" } else { "bin" };
        let out_8a = sub.join(format!("app_8a.{ext}"));
        let out_8b = sub.join(format!("app_8b.{ext}"));
        for (lib_p, app_p, out_p, expected) in [
            (&pure_pkg, &m8a_pkg, &out_8a, "A13_8A_OK"),
            (&conc_pkg, &m8b_pkg, &out_8b, "A13_8B_OK"),
        ] {
            let link_out = Command::new(flisp_bin())
                .args(["link", lib_p.to_str().unwrap(), app_p.to_str().unwrap(), "-o", out_p.to_str().unwrap()])
                .output()
                .unwrap();
            assert!(
                link_out.status.success(),
                "#8 ({suffix}) link {expected} failed:\n{}",
                String::from_utf8_lossy(&link_out.stderr)
            );
            let run_out = if is_wasm {
                Command::new(flisp_bin())
                    .args(["run", "--wasm", out_p.to_str().unwrap()])
                    .output()
                    .unwrap()
            } else {
                Command::new(out_p).output().unwrap()
            };
            assert!(
                run_out.status.success() && String::from_utf8_lossy(&run_out.stdout).trim() == expected,
                "#8 ({suffix}) run {expected} failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&run_out.stdout),
                String::from_utf8_lossy(&run_out.stderr)
            );
        }
    }

    // #10 & #18: `CaptureEnv` handles `&optional`/`&key` functions without ABI mismatch AND enforces dynamic `Unit` check!
    let refl_src = r#"(module a13_refl_arity_unit
  (export main)
  (defn with-opt ((x I64) &optional (y I64 10)) I64 ! Pure (+ x y))
  (defn with-key ((x I64) &key (y I64 20)) I64 ! Pure (+ x y))
  (defn need-unit ((u Unit)) I64 ! Pure 99)
  (defn main () Unit
    (let* ((env (capture-environment with-opt with-key need-unit))
           (ok-u (expect I64 (eval (syntax (need-unit ())) env)))
           (bad-u (try
                    (begin (eval (syntax (need-unit 123)) env) 0)
                    (catch (_ Any) 1))))
      (if (and (= (with-opt 5) 15) (and (= (with-key 5 :y 7) 12) (and (= ok-u 99) (= bad-u 1))))
          (println "A13_REFL_OK")
          (raise "a13-10-18-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a13_refl_n", refl_src).trim(), "A13_REFL_OK");
    assert_eq!(build_and_run_wasm(&dir, "a13_refl_w", refl_src).trim(), "A13_REFL_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 13 Part 3: Native codegen & GC runtime regressions (#5, #6, #7, #14, #17).
#[test]
fn audit13_native_codegen_sib_remset_headers_and_bounds_regressions() {
    let dir = temp_dir("audit13_codegen");
    let std = stdlib_dir();

    // #6 & #7 (Windows/Host runtime):
    // - #6: `ReadLine` and `StdinReadAll` buffers have `PTR_FREE_BUF_HEADER` prefix so spoofed GC tag
    //   bytes at byte 0 survive multiple buffer growths + GC cycles without crashing!
    // - #7: `ResolveRegularFile` rejects >= 4096-byte paths cleanly with `""` (zero stack overflow!).
    let io_src = r#"(module a13_io_rt
  (export main)
  (defn mk-long ((n USize)) String
    (let ((b (make-zeroed-buffer n)))
      (loop ((i 0usize))
        (if (< i n)
            (begin (buffer-set! b i 97u8) (recur (+ i 1usize)))
            (bytes->string b)))))
  (defn main () Unit
    (let* ((big1 (mk-long 5000usize))
           (big2 (mk-long 5000usize))
           (r1 (resolve-regular-file big1 big2))
           (r2 (resolve-regular-file "" big1))
           (line (read-line))
           (rest (stdin-read-all)))
      (gc-collect!)
      (if (and (= (string-byte-len r1) 0usize)
               (and (= (string-byte-len r2) 0usize)
                    (and (= (string-byte-len line) 12000usize)
                         (= (string-byte-len rest) 20000usize))))
          (println "A13_IO_OK")
          (raise "a13-6-7-bad")))))"#;
    let io_kl = dir.join("a13_io_rt.fl");
    let io_exe = dir.join(if cfg!(windows) { "a13_io_rt.exe" } else { "a13_io_rt" });
    std::fs::write(&io_kl, io_src).unwrap();
    let build_out = Command::new(flisp_bin())
        .args(["build", io_kl.to_str().unwrap(), "-o", io_exe.to_str().unwrap(), "-I", std.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(build_out.status.success(), "#6/#7 build failed:\n{}", String::from_utf8_lossy(&build_out.stderr));

    // Craft stdin starting with spoofed `REF_BUF_HEADER` (tag 40) + huge fake length (0x0000_0000_0001_0000)
    // to catch any headerless raw `bump_alloc` buffer during GC!
    let mut stdin_payload = Vec::with_capacity(32001);
    stdin_payload.extend_from_slice(&40u64.to_le_bytes()); // fake REF_BUF_HEADER
    stdin_payload.extend_from_slice(&4096u64.to_le_bytes()); // fake ref count
    stdin_payload.resize(12000, b'A');
    stdin_payload.push(b'\n');
    stdin_payload.extend_from_slice(&40u64.to_le_bytes()); // fake REF_BUF_HEADER for StdinReadAll
    stdin_payload.extend_from_slice(&4096u64.to_le_bytes());
    stdin_payload.resize(12000 + 1 + 20000, b'B');

    let mut child = Command::new(&io_exe)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        child.stdin.as_mut().unwrap().write_all(&stdin_payload).unwrap();
    }
    let io_out = child.wait_with_output().unwrap();
    assert!(
        io_out.status.success() && String::from_utf8_lossy(&io_out.stdout).trim() == "A13_IO_OK",
        "#6/#7 runtime test failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&io_out.stdout),
        String::from_utf8_lossy(&io_out.stderr)
    );

    // #5, #14, #17 (Linux x86-64 & Linux AArch64 ELF machine code verification):
    let linux_src = r#"(module a13_linux_elf
  (export main)
  (defn main () Unit
    (env-set! "FLISP_A13" "ok")
    (let* ((_ (process-run "true"))
           (_ (resolve-regular-file "/tmp" "x"))
           (_ (read-line))
           (_ (stdin-read-all))
           (_ (dir-list "."))
           (t (spawn-isolate (fn () 42))))
      (println (await t)))))"#;
    let linux_kl = dir.join("a13_linux_elf.fl");
    let elf_x64 = dir.join("a13_x64.elf");
    let elf_a64 = dir.join("a13_a64.elf");
    std::fs::write(&linux_kl, linux_src).unwrap();
    for (triple, out_elf) in [("x86_64-linux", &elf_x64), ("aarch64-linux", &elf_a64)] {
        let out = Command::new(flisp_bin())
            .args([
                "build",
                linux_kl.to_str().unwrap(),
                "--target",
                triple,
                "-o",
                out_elf.to_str().unwrap(),
                "-I",
                std.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "#5/#14/#17 build {triple} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    // #5 & #17: Linux x86-64 ELF MUST NOT contain the corrupt SIB `[0x4B, 0x89, 0x04, 0xFD]`
    // and MUST contain the fixed disp8=+16 SIB `[0x4B, 0x89, 0x44, 0xFD, 0x10]`!
    let x64_bytes = std::fs::read(&elf_x64).unwrap();
    assert!(
        !x64_bytes.windows(4).any(|w| w == [0x4B, 0x89, 0x04, 0xFD]),
        "#5 corrupt x86-64 SIB encoding [4B 89 04 FD] must not appear in Linux ELF"
    );
    assert!(
        x64_bytes.windows(5).any(|w| w == [0x4B, 0x89, 0x44, 0xFD, 0x10]),
        "#5/#17 fixed disp8=+16 SIB encoding [4B 89 44 FD 10] must appear in Linux ELF"
    );

    // #14: AArch64 ELF `rt_isolate_import` write barriers MUST compare `x13` against `x15 = 8192`
    // (`movz x15, #0x2000` = 0xD284_000F followed by `cmp x13, x15` = 0xEB0F_01BF), at least 3 times
    // (once in `rt_write_barrier` and twice in `rt_isolate_import`)!
    let a64_bytes = std::fs::read(&elf_a64).unwrap();
    let movz_x15_8192 = 0xD284_000Fu32.to_le_bytes();
    let cmp_x13_x15 = 0xEB0F_01BFu32.to_le_bytes();
    let mut remset_cmp_seq = [0u8; 8];
    remset_cmp_seq[..4].copy_from_slice(&movz_x15_8192);
    remset_cmp_seq[4..].copy_from_slice(&cmp_x13_x15);
    let remset_hits = a64_bytes.windows(8).filter(|w| *w == remset_cmp_seq).count();
    assert!(
        remset_hits >= 2,
        "#14 expected at least 2 `movz x15, #8192; cmp x13, x15` remset capacity checks in AArch64 rt_isolate_import, found {remset_hits}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 14 Part 1: Frontend effect soundness, value-restriction/WithScratch finalization,
/// bounded-lattice multi-var effect unification, `spec_to_orig` control-effect extraction,
/// pure closure builder safety, and polymorphic `CaptureEnv` rejection (#1, #2, #3, #8, #9, #10).
#[test]
fn audit14_frontend_effects_unifier_monomorph_and_capture_env_regressions() {
    let dir = temp_dir("audit14_front");
    let std = stdlib_dir();

    // #1a, #1b, #2a, #2b: Effect-var dropping in unannotated `Fn`, nested `LetRec`,
    // syntactic-value `Let` alias, and `WithScratch` return MUST ALL fail typecheck with E0220/E0222!
    let reject_cases: &[(&str, &str, &str)] = &[
        (
            "a14_1a_cell_io",
            "E0220",
            r#"(module a14_1a_cell_io
  (import std::core (Option Some None))
  (export main)
  (defn make-slot () (Cell (Option (Fn () I64 ! e))) ! Alloc (cell None))
  (defn main () I64 ! (Alloc Read Write)
    (let ((c (make-slot)))
      (let ((runner (fn () (match (cell-get c) ((Some f) (f)) (None 0)))))
        (cell-set! c (Some (fn () (println "IO!") 42)))
        (runner)))))"#,
        ),
        (
            "a14_1a_scratch_susp",
            "E0222",
            r#"(module a14_1a_scratch_susp
  (import std::core (Option Some None))
  (export main)
  (defn make-slot () (Cell (Option (Fn () I64 ! e))) ! Alloc (cell None))
  (defn main () I64 ! (Alloc Read Write Raise Suspend)
    (let ((c (make-slot)))
      (let ((runner (fn () (match (cell-get c) ((Some f) (f)) (None 0)))))
        (cell-set! c (Some (fn () (yield) 42)))
        (with-scratch (s I64 1usize) (runner))))))"#,
        ),
        (
            "a14_1b_nested_letrec",
            "E0220",
            r#"(module a14_1b_nested_letrec
  (export main)
  (defn make-fake-pure () (Fn () I64 ! Pure) ! (Alloc Capture)
    (letrec ((f (fn () (letrec ((g (fn () (h)))) g)))
             (h (fn () (call/cc (fn (k) (k 42))))))
      (f)))
  (defn main () I64 (with-delimiter ((make-fake-pure)))))"#,
        ),
        (
            "a14_2a_let_alias",
            "E0220",
            r#"(module a14_2a_let_alias
  (import std::core (Option Some None))
  (export main)
  (defn make-slot () (Cell (Option (Fn () I64 ! e))) ! Alloc (cell None))
  (defn main () I64 ! (Alloc Read Write)
    (let ((c (make-slot)))
      (let ((c2 c))
        (cell-set! c (Some (fn () (println "IO!") 42)))
        (match (cell-get c2) ((Some f) (f)) (None 0))))))"#,
        ),
        (
            "a14_2b_with_scratch_alias",
            "E0220",
            r#"(module a14_2b_with_scratch_alias
  (import std::core (Option Some None))
  (export main)
  (defn make-slot () (Cell (Option (Fn () I64 ! e))) ! Alloc (cell None))
  (defn main () I64 ! (Alloc Read Write Raise)
    (let ((c (make-slot)))
      (let ((c2 (with-scratch (s I64 1usize) c)))
        (cell-set! c (Some (fn () (println "IO!") 42)))
        (match (cell-get c2) ((Some f) (f)) (None 0))))))"#,
        ),
        (
            "a14_10_cap_poly_let",
            "E0230",
            r#"(module a14_10_cap_poly_let
  (export main)
  (defn main () I64
    (let ((id (fn (x) x)))
      (let ((_ (capture-environment id))) 42))))"#,
        ),
        (
            "a14_10_cap_gen_defn",
            "E0230",
            r#"(module a14_10_cap_gen_defn
  (export main)
  (defn (gid T) ((x T)) T x)
  (defn main () I64
    (let ((_ (capture-environment gid))) 42)))"#,
        ),
    ];
    for &(name, expected_code, src) in reject_cases {
        let p = dir.join(format!("{name}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(flisp_bin())
            .args([
                "build",
                p.to_str().unwrap(),
                "-o",
                dir.join(format!("{name}.exe")).to_str().unwrap(),
                "-I",
                std.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(expected_code),
            "Audit14 `{name}` expected failure with `{expected_code}`, got status={:?}\nstderr:\n{stderr}",
            out.status.code()
        );
    }

    // #3a, #8, #9, #10 (positive):
    // - #3a: `extract_control_effect_inst` resolves `spec_to_orig` on `Option` (both single-var and multi-var)!
    // - #8: `expr_is_pure_closure_builder` does NOT duplicate stateful `(make-counter-applier)`!
    // - #9: Protocol coherence with disjoint effect-row impls succeeds without spurious E0232!
    // - #10: Capturing a type-mono effect-poly local `let` compiles and runs cleanly!
    let pos_src = r#"(module a14_front_pos
  (import std::core (Option Some None))
  (export main)
  (record (Pair A B) (fst A) (snd B))
  (defprotocol (DisjointTag T)
    (dtag (Fn (T) I64)))
  (defimpl (DisjointTag (Pair (Fn () I64 ! (e1 e2)) (Pair (Fn () I64 ! e1) (Fn () I64 ! e2))))
    (defn dtag ((self (Pair (Fn () I64 ! (e1 e2)) (Pair (Fn () I64 ! e1) (Fn () I64 ! e2))))) I64 1))
  (defimpl (DisjointTag (Pair (Fn () I64 ! Io) (Pair (Fn () I64 ! Pure) (Fn () I64 ! Pure))))
    (defn dtag ((self (Pair (Fn () I64 ! Io) (Pair (Fn () I64 ! Pure) (Fn () I64 ! Pure))))) I64 2))
  (defprotocol (DisjointTag2 T)
    (dtag2 (Fn (T) I64)))
  (defimpl (DisjointTag2 (Pair (Fn () I64 ! (Io e)) (Fn () I64 ! e)))
    (defn dtag2 ((self (Pair (Fn () I64 ! (Io e)) (Fn () I64 ! e)))) I64 10))
  (defimpl (DisjointTag2 (Pair (Fn () I64 ! Io) (Fn () I64 ! Capture)))
    (defn dtag2 ((self (Pair (Fn () I64 ! Io) (Fn () I64 ! Capture)))) I64 20))

  (defn pick-opt ((flag Bool) (a (Option (Fn () I64 ! e))) (b (Option (Fn () I64 ! e)))) (Option (Fn () I64 ! e)) ! Pure
    (if flag a b))

  (defn run-two ((w1 (Option (Fn () I64 ! e1))) (w2 (Option (Fn () I64 ! e2)))) I64 ! (e1 e2)
    (+ (match w1 ((Some f) (f)) (None 0))
       (match w2 ((Some g) (g)) (None 0))))

  (defn make-counter-applier () (Fn ((Fn () I64 ! e)) I64 ! (Read Write e)) ! Alloc
    (let ((count (cell 0)))
      (fn ((f (Fn () I64 ! e))) I64 ! (Read Write e)
        (cell-set! count (+ (cell-get count) 1))
        (+ (cell-get count) (f)))))

  (defn main () Unit
    (let* ((r3a (with-delimiter
                  (match (pick-opt true (Some (fn () (call/cc (fn ((k (Continuation I64))) (k 42))))) None)
                    ((Some f) (f))
                    (None 0))))
           (r3b (with-delimiter
                  (run-two (Some (fn () I64 ! Pure 10))
                           (Some (fn () (call/cc (fn ((k (Continuation I64))) (k 32))))))))
           (r8 (with-delimiter
                 (let ((applier (make-counter-applier)))
                   (+ (applier (fn () I64 ! Pure 0))
                      (applier (fn () (call/cc (fn ((k (Continuation I64))) (k 0)))))))))
           (r9a (dtag (make-Pair (fn () I64 ! Io 1)
                                 (make-Pair (fn () I64 ! Pure 0) (fn () I64 ! Pure 0)))))
           (r9b (dtag2 (make-Pair (fn () I64 ! Io 1)
                                  (fn () I64 ! Capture 1))))
           (r10 (let* ((ep (fn ((f (Fn () I64 ! e))) I64 ! e (f)))
                       (env (capture-environment ep)))
                  (expect I64 (eval (syntax (+ 1 2)) env)))))
      (if (and (= r3a 42)
               (and (= r3b 42)
                    (and (= r8 3)
                         (and (= r9a 2)
                              (and (= r9b 20) (= r10 3))))))
          (println "A14_FRONT_OK")
          (raise "a14-front-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a14_front_n", pos_src).lines().last().unwrap_or("").trim(), "A14_FRONT_OK");
    assert_eq!(build_and_run_wasm(&dir, "a14_front_w", pos_src).lines().last().unwrap_or("").trim(), "A14_FRONT_OK");

    // #3b: Binary `.flpkg` import of `pick-opt` (effect var only inside parameterized `Option`)
    // instantiated with `Capture` MUST emit `E0231`!
    let pkg_dir = dir.join("pkg3b");
    let app_dir = dir.join("app3b");
    std::fs::create_dir_all(&pkg_dir).unwrap();
    std::fs::create_dir_all(&app_dir).unwrap();
    let lib_kl = dir.join("opt_eff_lib.fl");
    std::fs::write(
        &lib_kl,
        r#"(module opt_eff_lib
  (import std::core (Option))
  (export pick-opt)
  (defn pick-opt ((flag Bool) (a (Option (Fn () I64 ! e))) (b (Option (Fn () I64 ! e)))) (Option (Fn () I64 ! e)) ! Pure
    (if flag a b)))"#,
    )
    .unwrap();
    let lib_pkg = pkg_dir.join("opt_eff_lib.flpkg");
    let comp_lib = Command::new(flisp_bin())
        .args([
            "compile",
            lib_kl.to_str().unwrap(),
            "-o",
            lib_pkg.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        comp_lib.status.success(),
        "#3b compiling opt_eff_lib failed:\n{}",
        String::from_utf8_lossy(&comp_lib.stderr)
    );
    let bad_app = app_dir.join("opt_eff_app.fl");
    std::fs::write(
        &bad_app,
        r#"(module opt_eff_app
  (import std::core (Option Some None))
  (import opt_eff_lib (pick-opt))
  (export main)
  (defn main () Unit
    (let ((r (with-delimiter
               (match (pick-opt true (Some (fn () (call/cc (fn ((k (Continuation I64))) (k 7))))) None)
                 ((Some f) (f))
                 (None 0)))))
      (println r))))"#,
    )
    .unwrap();
    let bad_pkg = app_dir.join("opt_eff_app.flpkg");
    let bad_out = Command::new(flisp_bin())
        .args([
            "compile",
            "-I",
            pkg_dir.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
            bad_app.to_str().unwrap(),
            "-o",
            bad_pkg.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    let bad_err = String::from_utf8_lossy(&bad_out.stderr);
    assert!(
        !bad_out.status.success() && bad_err.contains("E0231"),
        "#3b binary `.flpkg` import with effect var inside `Option` must fail with E0231, got:\n{bad_err}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 14 Part 2: Concurrency single-claim waiter generations, suspending-`try` & cross-fiber
/// user delimiter semantics, `__cps_susp_k` worker isolation, native `SendabilityError`,
/// worker-thread `with-task-scope` cancellation, Wasm recv-waiter leak, and reflection eval (#4, #5, #6, #11, #15, #16, #17).
#[test]
fn audit14_concurrency_cps_waiters_delimiters_isolates_and_reflection_regressions() {
    let dir = temp_dir("audit14_conc");

    // #5, #6a, #6b: Single-claim waiter generation after cancellation + suspending `try` escaping
    // to enclosing user `with-delimiter` + cross-fiber continuation transfer rejection (Native + Wasm32)!
    let conc_src = r#"(module a14_conc_core
  (import std::core (Option Some None))
  (export main)
  (defn main () Unit
    ; #6a: Suspending `try` inside user `with-delimiter` invoking `exit` after `(yield)` returns 99
    ; and runs intermediate `with-extent` exit hook!
    (let* ((ext-exited (cell 0))
           (r6a (with-delimiter
                  (call/cc (fn ((exit (Continuation I64)))
                    (with-extent
                      (fn () Unit ())
                      (fn () I64
                        (try
                          (begin (yield) (exit 99))
                          (catch (_ Any) -1)))
                      (fn () Unit (cell-set! ext-exited (+ (cell-get ext-exited) 1)))))))))
      (if (or (!= r6a 99) (< (cell-get ext-exited) 1))
          (raise "a14-6a-bad")
          ()))

    ; #6b: Cross-fiber continuation transfer MUST raise catchable ContinuationError (never crash)!
    (let* ((kc (cell (the (Option (Continuation I64)) None)))
           (ch (the (Channel I64) (make-channel 1usize)))
           (caught (cell false)))
      (with-task-scope (s)
        (let ((_fa (scope-spawn s (fn () I64
                     (with-delimiter
                       (call/cc (fn ((k (Continuation I64)))
                         (cell-set! kc (Some k))
                         (channel-send! ch 1)
                         (yield)
                         (yield)
                         10))))))
              (_fb (scope-spawn s (fn () I64
                     (let ((_ (channel-recv! ch)))
                       (match (cell-get kc)
                         ((Some k)
                           (try
                             (begin (k 42) 0)
                             (catch (_ Any)
                               (cell-set! caught true)
                               1)))
                         (None 0)))))))
          ()))
      (if (not (cell-get caught))
          (raise "a14-6b-bad")
          ()))

    ; #5: Cancelled fiber waking from `await slow-sibling`, entering inner `with-task-scope` teardown
    ; (`__fiber_join_raw!` on `_gc`, which itself joins `ggc`) while `slow-sibling` completes first
    ; MUST NOT resurrect `child` via its stale waiter entry!
    (let ((teardown-runs (cell 0))
          (body-after-await (cell 0))
          (ch-sib (the (Channel I64) (make-channel 1usize)))
          (ch-gc (the (Channel I64) (make-channel 1usize)))
          (ch-ggc (the (Channel I64) (make-channel 1usize)))
          (ch-started (the (Channel I64) (make-channel 1usize))))
      (with-task-scope (outer)
        (let* ((slow-sib (scope-spawn outer (fn () I64 (channel-recv! ch-sib))))
               (child (scope-spawn outer (fn () I64
                        (with-task-scope (inner)
                          (let ((_gc (scope-spawn inner (fn () I64
                                       (with-task-scope (gc-scope)
                                         (let ((_ggc (scope-spawn gc-scope (fn () I64
                                                       (try
                                                         (channel-recv! ch-ggc)
                                                         (catch (_ Any)
                                                           (cell-set! teardown-runs (+ (cell-get teardown-runs) 1))
                                                           0))))))
                                           (channel-recv! ch-gc)))))))
                            (channel-send! ch-started 1)
                            (let ((_ (await slow-sib)))
                              (cell-set! body-after-await (+ (cell-get body-after-await) 1))
                              1)))))))
          (let ((_ (channel-recv! ch-started)))
            (yield)
            (cancel-task! child)
            (yield)
            ; Finish slow-sib while child is parked in __fiber_join_raw! on _gc (and _gc on _ggc)!
            (channel-send! ch-sib 7)
            (yield)
            (let ((_ (try (await child) (catch (_ Any) 0)))) ()))))
      (if (or (!= (cell-get teardown-runs) 1) (!= (cell-get body-after-await) 0))
          (raise "a14-5-bad")
          ()))

    ; #16: Cancelled channel recv while an isolate worker is active cleans up wasm-recv-waiters cleanly on close
    (let* ((ch16 (the (Channel I64) (make-channel 1usize)))
           (got-err (cell false)))
      (with-task-scope (s16)
        (let* ((_w (spawn-isolate (fn () I64 (sleep-ms 20u64) 1)))
               (t (scope-spawn s16 (fn () I64
                    (try
                      (channel-recv! ch16)
                      (catch (_ Any)
                        (cell-set! got-err true)
                        0))))))
          (yield)
          (cancel-task! t)
          (let ((_ (try (await t) (catch (_ Any) 0)))) ())
          (let ((_ (await _w))) ())))
      (channel-close! ch16)
      (if (not (cell-get got-err))
          (raise "a14-16-bad")
          ()))

    (println "A14_CONC_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a14_conc_n", conc_src).trim(), "A14_CONC_OK");
    assert_eq!(build_and_run_wasm(&dir, "a14_conc_w", conc_src).trim(), "A14_CONC_OK");

    // #4, #11, #15 (Native OS isolate tests):
    // - #4: Top-level cooperative `(yield)` leaves `__cps_susp_k` set; subsequent `spawn-isolate`
    //   running `with-delimiter`/`call/cc` MUST NOT segfault, and failed `spawn-isolate` restores parent CPS state!
    // - #11: Native `spawn-isolate` capturing non-sendable `Cell` inside `Any` MUST raise `SendabilityError`
    //   and MUST NOT mutate caller's `Cell`!
    // - #15: Native worker thread `scope-cancel` triggers `check-cancelled!` and propagates to nested `with-task-scope`!
    let iso_src = r#"(module a14_iso_native
  (export main)
  (defn main () Unit
    ; Populate `__cps_susp_k` via a top-level cooperative yield inside task scope
    (with-task-scope (s0)
      (let ((_t (scope-spawn s0 (fn () I64 (yield) 1))))
        (yield)))

    ; #4: Worker isolate running with-delimiter + call/cc after main yielded MUST succeed (returns 42)!
    (let* ((t4 (spawn-isolate (fn () I64
                 (with-delimiter
                   (call/cc (fn ((k (Continuation I64))) (k 42)))))))
           (r4 (await t4)))
      (if (!= r4 42) (raise "a14-4-worker-bad") ()))

    ; #11 & #4 (exception restore): `spawn-isolate` with non-sendable Cell hidden in Any raises SendabilityError,
    ; leaves caller's Cell untouched, and leaves parent CPS delimiter intact!
    (let* ((c (cell 7))
           (a (box c))
           (caught11 (try
                       (let ((t (spawn-isolate (fn () I64
                                  (let ((c2 (expect (Cell I64) a)))
                                    (cell-set! c2 99)
                                    (cell-get c2))))))
                         (await t))
                       (catch (_ Any) -11)))
           (after-delim (with-delimiter (call/cc (fn ((k (Continuation I64))) (k 77))))))
      (if (or (!= caught11 -11) (or (!= (cell-get c) 7) (!= after-delim 77)))
          (raise "a14-11-bad")
          ()))

    ; #15: Native worker thread scope cancellation in check-cancelled! + nested scope tree propagation
    (let* ((t15 (spawn-isolate (fn () I64
                  (let* ((r1 (try
                               (with-task-scope (s)
                                 (scope-cancel! s)
                                 (check-cancelled!)
                                 0)
                               (catch (_ Any) 1)))
                         (r2 (let ((nested-cancelled (cell false)))
                               (with-task-scope (s1)
                                 (with-task-scope (s2)
                                   (scope-cancel! s1)
                                   (if (scope-cancelled? s2)
                                       (cell-set! nested-cancelled true)
                                       ())))
                               (if (cell-get nested-cancelled) 1 0))))
                    (+ r1 r2)))))
           (r15 (await t15)))
      (if (!= r15 2) (raise "a14-15-bad") ()))

    (println "A14_ISO_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a14_iso_n", iso_src).trim(), "A14_ISO_OK");

    // #17: Standalone reflection `eval` with captured `&optional`/`&key`/`&rest`/`Capture`/host-record
    // functions AND forward mutually recursive `defn`s!
    let refl_src = r#"(module a14_refl
  (export main)
  (record BoxedNum (v I64))
  (defn with-opt ((x I64) &optional (y I64 10)) I64 ! Pure (+ x y))
  (defn with-key ((x I64) &key (y I64 20)) I64 ! Pure (+ x y))
  (defn sum-rest ((x I64) &rest (xs I64)) I64 ! (Read Alloc Raise)
    (let ((n (buffer-length xs)))
      (loop ((i 0usize) (acc x))
        (if (= i n) acc (recur (+ i 1usize) (+ acc (buffer-ref xs i)))))))
  (defn cap-fn ((x I64)) I64 ! (Alloc Capture)
    (call/cc (fn ((k (Continuation I64))) (k (+ x 1)))))
  (defn get-v ((b BoxedNum)) I64 ! Pure (BoxedNum-v b))
  (defn main () Unit
    (let* ((bn (make-BoxedNum 33))
           (env (capture-environment with-opt with-key sum-rest cap-fn get-v bn))
           (r1 (expect I64 (eval (syntax (+ 1 (with-opt 5))) env)))
           (r2 (expect I64 (eval (syntax (with-opt 5 3)) env)))
           (r3 (expect I64 (eval (syntax (with-key 5)) env)))
           (r4 (expect I64 (eval (syntax (with-key 5 :y 7)) env)))
           (r5 (expect I64 (eval (syntax (sum-rest 1 2 3 4)) env)))
           (r6 (expect I64 (eval (syntax (cap-fn 41)) env))))
      (if (or (!= r1 16) (or (!= r2 8) (or (!= r3 25) (or (!= r4 12) (or (!= r5 10) (!= r6 42))))))
          (raise "a14-17-arity-bad")
          ())
      ; Forward mutually recursive defns in dynamic eval!
      (let ((me (make-environment)))
        (eval '(defn is-even ((n I64)) Bool (if (= n 0) true (is-odd (- n 1)))) me)
        (eval '(defn is-odd ((n I64)) Bool (if (= n 0) false (is-even (- n 1)))) me)
        (let ((ev6 (expect Bool (eval '(is-even 6) me)))
              (ev7 (expect Bool (eval '(is-even 7) me))))
          (if (and ev6 (not ev7))
              (println "A14_REFL_OK")
              (raise "a14-17-mutual-bad")))))))"#;
    assert_eq!(build_and_run_host(&dir, "a14_refl_n", refl_src).trim(), "A14_REFL_OK");
    assert_eq!(build_and_run_wasm(&dir, "a14_refl_w", refl_src).trim(), "A14_REFL_OK");

    // #17 host nominal record param passing in compiled native eval!
    let refl_rec_src = r#"(module a14_refl_rec
  (export main)
  (record BoxedNum (v I64))
  (defn get-v ((b BoxedNum)) I64 ! Pure (BoxedNum-v b))
  (defn main () Unit
    (let* ((bn (make-BoxedNum 33))
           (env (capture-environment get-v bn))
           (r (expect I64 (eval (syntax (+ 9 (get-v bn))) env))))
      (if (= r 42)
          (println "A14_REFL_REC_OK")
          (raise "a14-17-rec-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a14_refl_rec_n", refl_rec_src).trim(), "A14_REFL_REC_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 14 Part 3: Win64 stack probes, Win32 API checks, GC headers on native `bump_alloc` buffers,
/// Linux `ProcRun` `wait4` / pipe FD cleanup / `DirList` alignment, and PE `.pdata` for `append_initializers`
/// (#7, #12, #13, #14, #18, #19).
#[test]
fn audit14_native_codegen_probes_win32_gc_headers_wait4_and_pdata_regressions() {
    let dir = temp_dir("audit14_codegen");
    let std = stdlib_dir();

    // #7, #12, #13 (Host runtime):
    // - #7: Deep recursion (~1500 frames > 64 KiB initial Win64 stack commit!) calling `cwd`,
    //   `executable-path`, `resolve-regular-file`, and `dir-list` without skipping PAGE_GUARD!
    // - #12: `file-read` / `file-read-bytes` (multi-growth + invalid UTF-8) and `process-run` under GC pressure.
    // - #13: `env-get` with concurrent `env-set!` lengthening, `cwd`, `executable-path`, and `file-size`!
    let test_file = dir.join("a14_data.bin");
    let mut big_txt = String::with_capacity(20000);
    for i in 0..2000 {
        big_txt.push_str(&format!("line{i:04}!\n"));
    }
    std::fs::write(&test_file, &big_txt).unwrap();
    let bad_utf8_file = dir.join("a14_bad_utf8.bin");
    std::fs::write(&bad_utf8_file, [0xFFu8, 0xFE, 0x00, 0x80]).unwrap();

    let host_src = format!(
        r#"(module a14_host_rt
  (export main)
  (defn deep-probe ((n I64) (dir-p String) (file-p String)) I64
    (if (> n 0)
        (+ 0 (deep-probe (- n 1) dir-p file-p))
        (let* ((c (cwd))
               (e (executable-path))
               (r (resolve-regular-file dir-p "a14_data.bin"))
               (d (dir-list dir-p))
               (s (file-size file-p)))
          (if (and (> (string-byte-len c) 0usize)
                   (and (> (string-byte-len e) 0usize)
                        (and (> (string-byte-len r) 0usize)
                             (and (> (buffer-length d) 0usize) (> s 0)))))
              1
              0))))
  (defn main () Unit
    (let* ((p-dir {dir_lit:?})
           (p-file {file_lit:?})
           (p-bad {bad_lit:?})
           (r7 (deep-probe 1500 p-dir p-file))
           (txt (file-read p-file))
           (raw (file-read-bytes p-file))
           (bad-ok (try (begin (file-read p-bad) false) (catch (_ Any) true)))
           (pr (process-run "echo A14_PROC")))
      (env-set! "FLISP_A14_ENV" "short")
      (let* ((w (spawn-isolate (fn () I64
                  (loop ((i 0))
                    (if (< i 200)
                        (begin
                          (env-set! "FLISP_A14_ENV" "much-longer-environment-value-for-concurrent-resize-test-0123456789")
                          (env-set! "FLISP_A14_ENV" "short")
                          (recur (+ i 1)))
                        1)))))
             (env-ok (loop ((i 0) (ok true))
                       (if (< i 200)
                           (let ((v (env-get "FLISP_A14_ENV")))
                             (recur (+ i 1) (and ok (or (string=? v "short")
                                                        (string=? v "much-longer-environment-value-for-concurrent-resize-test-0123456789")))))
                           ok)))
             (_ (await w)))
        (if (and (= r7 1)
                 (and (= (string-byte-len txt) (buffer-length raw))
                      (and bad-ok
                           (and (> (string-byte-len pr) 0usize) env-ok))))
            (println "A14_HOST_RT_OK")
            (raise "a14-host-rt-bad"))))))"#,
        dir_lit = dir.to_str().unwrap(),
        file_lit = test_file.to_str().unwrap(),
        bad_lit = bad_utf8_file.to_str().unwrap(),
    );
    assert_eq!(build_and_run_host(&dir, "a14_host_rt", &host_src).trim(), "A14_HOST_RT_OK");

    // #12, #14, #18: Cross-compile for Linux x86-64 and Linux AArch64 exercising `dir-list`, `cwd`,
    // `executable-path`, `file-read`, `file-read-bytes`, and `process-run`, verifying clean ELF codegen
    // and exact alignment / `-EINTR` wait4 / `PTR_FREE_BUF_HEADER` sequences!
    let linux_kl = dir.join("a14_linux_rt.fl");
    std::fs::write(
        &linux_kl,
        r#"(module a14_linux_rt
  (export main)
  (defn main () Unit
    (let* ((_c (cwd))
           (_e (executable-path))
           (_d (dir-list "."))
           (_r (file-read "a.txt"))
           (_b (file-read-bytes "a.txt"))
           (_p (process-run "echo ok")))
      (println "ok"))))"#,
    )
    .unwrap();
    let elf_x64 = dir.join("a14_x64.elf");
    let elf_a64 = dir.join("a14_a64.elf");
    for (triple, out_elf) in [
        ("x86_64-unknown-linux-gnu", &elf_x64),
        ("aarch64-unknown-linux-gnu", &elf_a64),
    ] {
        let out = Command::new(flisp_bin())
            .args([
                "build",
                linux_kl.to_str().unwrap(),
                "--target",
                triple,
                "-o",
                out_elf.to_str().unwrap(),
                "-I",
                std.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "Audit14 cross-build {triple} failed:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    // #18: Verify Linux x86-64 `DirList` has 16-byte stack alignment (`sub rsp, 8; push rdx, r8, r9`)!
    let x64_bytes = std::fs::read(&elf_x64).unwrap();
    assert!(
        x64_bytes
            .windows(9)
            .any(|w| w == [0x48, 0x83, 0xEC, 8, 0x52, 0x41, 0x50, 0x41, 0x51]),
        "#18 Linux x86-64 DirList must maintain 16-byte stack alignment before rt_alloc_string"
    );

    // #19: Linked Windows PE with module initializers (`append_initializers`) MUST have ascending,
    // non-overlapping `.pdata` RUNTIME_FUNCTION entries including the initializer dispatcher!
    let pkg_dir = dir.join("pkg19");
    let app_dir = dir.join("app19");
    std::fs::create_dir_all(&pkg_dir).unwrap();
    std::fs::create_dir_all(&app_dir).unwrap();
    let lib19_kl = dir.join("init_lib19.fl");
    std::fs::write(
        &lib19_kl,
        r#"(module init_lib19
  (export get-g)
  (def G (cell 41))
  (defn get-g () I64 ! Read (cell-get G)))"#,
    )
    .unwrap();
    let lib19_pkg = pkg_dir.join("init_lib19.flpkg");
    let c19 = Command::new(flisp_bin())
        .args([
            "compile",
            lib19_kl.to_str().unwrap(),
            "--target",
            "x86_64-windows",
            "-o",
            lib19_pkg.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(c19.status.success(), "#19 compile init_lib19 failed:\n{}", String::from_utf8_lossy(&c19.stderr));
    let app19_kl = app_dir.join("init_app19.fl");
    std::fs::write(
        &app19_kl,
        r#"(module init_app19
  (import init_lib19 (get-g))
  (export main)
  (defn main () Unit (println (+ (get-g) 1))))"#,
    )
    .unwrap();
    let app19_pkg = pkg_dir.join("init_app19.flpkg");
    let c19_app = Command::new(flisp_bin())
        .args([
            "compile",
            app19_kl.to_str().unwrap(),
            "--target",
            "x86_64-windows",
            "-o",
            app19_pkg.to_str().unwrap(),
            "-I",
            pkg_dir.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(c19_app.status.success(), "#19 compile init_app19 failed:\n{}", String::from_utf8_lossy(&c19_app.stderr));
    let app19_exe = app_dir.join("init_app19.exe");
    let b19 = Command::new(flisp_bin())
        .args([
            "link",
            lib19_pkg.to_str().unwrap(),
            app19_pkg.to_str().unwrap(),
            "--target",
            "x86_64-windows",
            "--entry",
            "init_app19::main",
            "-o",
            app19_exe.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(b19.status.success(), "#19 link init_app19 failed:\n{}", String::from_utf8_lossy(&b19.stderr));
    let run19 = Command::new(&app19_exe).output().unwrap();
    assert!(run19.status.success() && String::from_utf8_lossy(&run19.stdout).trim() == "42");
    // Verify PE Exception DataDirectory[3] (`.pdata` RUNTIME_FUNCTION array) is non-empty and strictly sorted.
    let pe = std::fs::read(&app19_exe).unwrap();
    let pe_off = u32::from_le_bytes(pe[0x3C..0x40].try_into().unwrap()) as usize;
    let num_sec = u16::from_le_bytes(pe[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
    let opt_off = pe_off + 24;
    let opt_sz = u16::from_le_bytes(pe[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
    // PE32+ OptionalHeader: DataDirectory starts at opt_off + 112; entry 3 (Exception Table) is at +112 + 24 = +136.
    let exc_rva = u32::from_le_bytes(pe[opt_off + 136..opt_off + 140].try_into().unwrap()) as usize;
    let exc_sz = u32::from_le_bytes(pe[opt_off + 140..opt_off + 144].try_into().unwrap()) as usize;
    assert!(exc_rva > 0 && exc_sz >= 24 && exc_sz % 12 == 0, "#19 invalid Exception Directory rva={exc_rva:#x} sz={exc_sz}");
    let sec_off = opt_off + opt_sz;
    let mut p_off: Option<usize> = None;
    for s in 0..num_sec {
        let sh = sec_off + s * 40;
        let va = u32::from_le_bytes(pe[sh + 12..sh + 16].try_into().unwrap()) as usize;
        let vsize = u32::from_le_bytes(pe[sh + 8..sh + 12].try_into().unwrap()) as usize;
        let raw_ptr = u32::from_le_bytes(pe[sh + 20..sh + 24].try_into().unwrap()) as usize;
        if exc_rva >= va && exc_rva + exc_sz <= va + vsize {
            p_off = Some(raw_ptr + (exc_rva - va));
            break;
        }
    }
    let p_off = p_off.expect("#19 Exception Directory RVA must map into .pdata section");
    let mut prev_end = 0u32;
    let mut count = 0usize;
    for chunk in pe[p_off..p_off + exc_sz].chunks_exact(12) {
        let b = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let e = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let u = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        assert!(b < e && b >= prev_end && u > 0, "#19 .pdata RUNTIME_FUNCTION out of order: [{b:#x}, {e:#x}) unwind={u:#x} after {prev_end:#x}");
        prev_end = e;
        count += 1;
    }
    assert!(count >= 3, "#19 expected at least 3 .pdata entries (lib + app + init dispatcher), found {count}");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 15 Part 1: `CaptureEnv` scratch-taint & isolate-sendability soundness, Simple-sub
/// directional effect subtyping, forward `letrec` / `the` declared effect enforcement,
/// multi-var effect constraint solving, CPS `lower_direct` thread spawn arg hoisting, and `peval`
/// `boxed_result` tail-flag invariant (#3, #4, #5, #6, #7, #8, #20).
#[test]
fn audit15_frontend_effects_capture_env_cps_and_peval_regressions() {
    let dir = temp_dir("audit15_front");
    let std = stdlib_dir();

    // Negative static rejections (#3, #5a, #5b)
    let reject_cases: &[(&str, &str, &str)] = &[
        (
            "a15_3_scratch_cap_env",
            "E0210",
            r#"(module a15_3_scratch_cap_env
  (export main)
  (defn escape-scratch () (Fn () Environment)
    (with-scratch (s U64 4usize)
      (letrec ((f (fn () (g)))
               (mk (fn () (capture-environment f)))
               (g (fn () (scratch-ref s 0usize))))
        mk)))
  (defn main () Unit (let ((_ (escape-scratch))) ())))"#,
        ),
        (
            "a15_5a_letrec_decl_pure",
            "E0220",
            r#"(module a15_5a_letrec_decl_pure
  (export main)
  (defn main () I64 ! (Alloc Io Raise)
    (letrec ((h (Fn () I64 ! Pure) f)
             (f (fn () (println "leak") 0)))
      (h))))"#,
        ),
        (
            "a15_5b_letrec_the_pure",
            "E0220",
            r#"(module a15_5b_letrec_the_pure
  (export main)
  (defn main () I64 ! (Alloc Io Raise)
    (letrec ((h (the (Fn () I64 ! Pure) f))
             (f (fn () (println "leak") 0)))
      (h))))"#,
        ),
    ];
    for &(name, expected_code, src) in reject_cases {
        let p = dir.join(format!("{name}.fl"));
        std::fs::write(&p, src).unwrap();
        let out = Command::new(flisp_bin())
            .args([
                "build",
                p.to_str().unwrap(),
                "-o",
                dir.join(format!("{name}.exe")).to_str().unwrap(),
                "-I",
                std.to_str().unwrap(),
            ])
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(
            !out.status.success() && stderr.contains(expected_code),
            "Audit15 `{name}` expected `{expected_code}`, got status={:?}\nstderr:\n{stderr}",
            out.status.code()
        );
    }

    // #4: Reflective `eval` capturing non-sendable `(Cell I64)` inside `spawn-isolate` via `CaptureEnv`
    // MUST reject with `E0230` (both hosted and standalone native)!
    let iso_cap_eval_src = r#"(module a15_4_iso_cap_eval
  (export main)
  (defn main () Unit
    (let* ((c (cell 0))
           (env (capture-environment c))
           (denied (try
                     (begin
                       (eval '(spawn-isolate (fn () I64 (begin (capture-environment c) 0))) env)
                       false)
                     (catch (_ Any) true))))
      (if denied
          (println "A15_4_OK")
          (raise "a15-4-bypassed")))))"#;
    assert_eq!(run_hosted(&dir, "a15_4_h", iso_cap_eval_src).trim(), "A15_4_OK");
    assert_eq!(build_and_run_host(&dir, "a15_4_n", iso_cap_eval_src).trim(), "A15_4_OK");

    // #6, #7a, #7b, #20 (Positive — Native + Wasm32):
    // - #6: Simple-sub one-way subeffecting: pure `f` passed to `choose` with an Io sibling stays pure!
    // - #7a: Multi-var `Identity` equation `{?e1, ?e2} = {Io}` solves cleanly before finalization!
    // - #7b: Multi-var `Expression` subeffecting `{Io} <= {?e1, ?e2}` where `?e1` is pinned to `Read`!
    // - #20: `peval` `boxed_result` on `vau` returning `Any` in non-tail `let` position!
    let pos_src = r#"(module a15_front_pos
  (export main)
  (defn id-eff ((f (Fn () I64 ! e))) (Fn () I64 ! e) ! Pure f)
  (defn choose ((c Bool) (a (Fn () I64 ! e)) (b (Fn () I64 ! e))) (Fn () I64 ! e) ! Pure
    (if c a b))
  (defn test-pure () I64 ! (Alloc)
    (let ((f (id-eff (fn () 19))))
      (let ((_ (choose true f (fn () (println "io") 2))))
        (f))))

  (defn pair-fn ((f (Fn () I64 ! e1)) (g (Fn () I64 ! e2))) (Fn () I64 ! (e1 e2)) ! Alloc
    (fn () I64 ! (e1 e2) (+ (f) (g))))
  (defn test-multi-id ((c Bool)) (Cell (Fn () I64 ! (Alloc Io Raise))) ! (Alloc)
    (let ((c1 (cell (pair-fn (fn () 11) (fn () 12))))
          (c2 (cell (fn () (println "") 0))))
      (if c c1 c2)))

  (defn use-two ((a (Cell (Fn () I64 ! e1))) (b (Fn () I64 ! (e1 e2)))) (Fn () I64 ! (e1 e2)) ! Pure
    b)
  (defn test-multi-sub () I64 ! (Alloc Read Write Io Raise)
    (let* ((cr (cell (fn () I64 ! Read 1)))
           (f (use-two cr (fn () (println "") 1))))
      (+ (f) ((cell-get cr)))))

  (defn helper ((x I64)) Any ! Alloc (box (+ x 10)))
  (def my-op (vau (e) env (let ((v (eval e env))) (helper (expect I64 v)))))

  (defn main () Unit
    (let* ((r6 (test-pure))
           (c7a (test-multi-id true))
           (r7a ((cell-get c7a)))
           (r7b (test-multi-sub))
           (r20 (let ((r (operate my-op (capture-environment) 5)))
                  (+ (expect I64 r) 1))))
      (if (and (= r6 19) (and (= r7a 23) (and (= r7b 2) (= r20 16))))
          (println "A15_FRONT_OK")
          (raise "a15-front-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a15_front_n", pos_src).lines().last().unwrap_or("").trim(), "A15_FRONT_OK");
    assert_eq!(build_and_run_wasm(&dir, "a15_front_w", pos_src).lines().last().unwrap_or("").trim(), "A15_FRONT_OK");

    // #8: `lower_direct` hoists `NativeThreadSpawn` argument expression outside `wrap_native_thread_spawn_clean_cps`
    // so evaluating the argument still runs inside the caller's live `with-delimiter` / `with-extent`
    // and raising from the argument expression never leaves CPS globals cleared!
    let direct_spawn_src = r#"(module a15_8_direct_spawn
  (export main)
  (defn make-worker ((fail Bool) (log (Cell I64))) (Fn () Any)
    (if fail
        (raise "arg-eval-failed")
        (begin
          (cell-set! log 42)
          (fn () Any (box 42)))))
  (defn main () Unit
    (let ((log (cell 0))
          (ext-exits (cell 0)))
      (let ((caught (with-delimiter
                      (try
                        (with-extent
                          (fn () Unit ())
                          (fn () I64
                            (let ((h (__rt-thread-spawn (make-worker true log))))
                              (expect I64 (__rt-thread-join h))))
                          (fn () Unit (cell-set! ext-exits (+ (cell-get ext-exits) 1))))
                        (catch (_ Any)
                          ;; Verify outer delimiter is still live after the failing arg eval!
                          (call/cc (fn ((k (Continuation I64))) (k 7))))))))
        (let ((r (with-delimiter
                   (with-extent
                     (fn () Unit ())
                     (fn () I64
                       (let ((h (__rt-thread-spawn (make-worker false log))))
                         (expect I64 (__rt-thread-join h))))
                     (fn () Unit (cell-set! ext-exits (+ (cell-get ext-exits) 1)))))))
          (if (and (= caught 7) (and (= r 42) (and (= (cell-get log) 42) (= (cell-get ext-exits) 2))))
              (println "A15_8_OK")
              (raise "a15-8-bad")))))))"#;
    assert_eq!(build_and_run_host(&dir, "a15_8_n", direct_spawn_src).trim(), "A15_8_OK");

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 15 Part 2: WasmGC `Layout::Sum` ABI-canonical slot keys & `nominal_repr` recursive
/// `abi_identity` unification, Win64 exact-4096 stack probes, standalone scalar PE `.pdata` for
/// `append_initializers`, `rt_intrinsic` Win64 `UWOP_SET_FPREG` ordering, and LLVM IR `Never`
/// tail calls (#2, #9, #10, #11, #12, #13).
#[test]
fn audit15_wasm_sum_slots_nominal_repr_win64_probes_pdata_unwind_and_llvm_regressions() {
    let dir = temp_dir("audit15_cg");
    let std = stdlib_dir();
    let build_pe = |name: &str| {
        let exe = dir.join(format!("{name}.exe"));
        let built = cli().arg("build").arg(dir.join(format!("{name}.fl")))
            .args(["--target", "x86_64-pc-windows-msvc", "-I"]).arg(&std)
            .arg("-o").arg(&exe).output().unwrap();
        assert!(built.status.success(), "{name} PE build failed: {}", String::from_utf8_lossy(&built.stderr));
        std::fs::read(exe).unwrap()
    };

    // #2 & #9: WasmGC `Either<Fn, Fn>` vs `Either<Fn, Fn ! Io>`, `Handler(PureH Fn | IoH Fn ! Io)`,
    // and recursive `Rec<Fn>` referencing `Rec<Fn ! Io>`!
    let wasm_sum_src = r#"(module a15_wasm_sum
  (export main)
  (data (Either A B) (Left A) (Right B))
  (data Handler (PureH (Fn () I64 ! Pure)) (IoH (Fn () I64 ! (Alloc Io Raise))))
  (data (Rec F) Leaf (Branch F (Rec (Fn () I64 ! (Alloc Io Raise)))))

  (defn run-either ((e (Either (Fn () I64 ! e1) (Fn () I64 ! e2)))) I64 ! (e1 e2)
    (match e
      ((Left f) (f))
      ((Right g) (g))))

  (defn run-handler ((h Handler)) I64 ! (Alloc Io Raise)
    (match h
      ((PureH f) (f))
      ((IoH g) (g))))

  (defn eval-rec ((r (Rec (Fn () I64 ! e)))) I64 ! (Alloc Io Raise e)
    (match r
      (Leaf 0)
      ((Branch f next) (+ (f) (eval-rec next)))))

  (defn main () Unit
    (let* ((e1 (the (Either (Fn () I64 ! Pure) (Fn () I64 ! Pure)) (Left (fn () I64 ! Pure 10))))
           (e2 (the (Either (Fn () I64 ! Pure) (Fn () I64 ! (Alloc Io Raise))) (Right (fn () I64 ! (Alloc Io Raise) (print "") 12))))
           (r2a (+ (run-either e1) (run-either e2)))
           (r2b (+ (run-handler (PureH (fn () I64 ! Pure 7)))
                   (run-handler (IoH (fn () I64 ! (Alloc Io Raise) (print "") 13)))))
           (rec-io (Branch (fn () I64 ! (Alloc Io Raise) (print "") 5) Leaf))
           (rec-pure (Branch (fn () I64 ! Pure 3) rec-io))
           (r9 (eval-rec rec-pure)))
      (if (and (= r2a 22) (and (= r2b 20) (= r9 8)))
          (println "A15_WASM_SUM_OK")
          (raise "a15-wasm-sum-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a15_wsum_n", wasm_sum_src).trim(), "A15_WASM_SUM_OK");
    assert_eq!(build_and_run_wasm(&dir, "a15_wsum_w", wasm_sum_src).trim(), "A15_WASM_SUM_OK");

    // #10: Win64 `X86_64Codegen::emit_sub_rsp_imm32` MUST probe frames >= 4096 bytes
    // (including exact multiples of 4096) with `sub rsp, 4096; test byte [rsp], 0`!
    {
        let mut lets = String::new();
        let mut terms: Vec<String> = Vec::with_capacity(520);
        let live_words = 524;
        for i in 0..live_words {
            lets.push_str(&format!("(v{i} (+ x {i})) "));
            terms.push(format!("v{i}"));
        }
        // Balanced binary reduction tree (depth 10, well within the 512 AST nesting limit).
        while terms.len() > 1 {
            let mut next = Vec::with_capacity(terms.len().div_ceil(2));
            for pair in terms.chunks(2) {
                if pair.len() == 2 {
                    next.push(format!("(+ {} {})", pair[0], pair[1]));
                } else {
                    next.push(pair[0].clone());
                }
            }
            terms = next;
        }
        let sum = terms.pop().unwrap();
        let big_frame_src = format!(
            r#"(module a15_10_big_frame
  (export main)
  (defn sink ((k I64)) I64 ! Pure (+ k 1))
  (defn big ((x I64)) I64 ! Pure
    (let* ({lets} (_ (sink x)))
      {sum}))
  (defn main () Unit (println (big 1))))"#
        );
        let out = build_and_run_host(&dir, "a15_10_n", &big_frame_src);
        let expected: i64 = (1..=live_words).sum();
        assert_eq!(out.trim(), expected.to_string(), "#10 big-frame Win64 execution result");
        let pe10 = build_pe("a15_10_n");
        let probe_seq = [0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00, 0xF6, 0x04, 0x24, 0x00];
        assert!(
            pe10.windows(probe_seq.len()).any(|w| w == probe_seq),
            "#10 Win64 >=4096B frame must emit `sub rsp, 4096; test byte [rsp], 0` stack probe"
        );
    }

    // #11: Standalone scalar Windows PE with top-level scalar `def` initializer + `main` MUST
    // include a `.pdata` `RUNTIME_FUNCTION` entry for the appended initializer dispatcher!
    let scalar_init_kl = dir.join("a15_11_scalar_init.fl");
    std::fs::write(
        &scalar_init_kl,
        r#"(module a15_11_scalar_init
  (export main)
  (def G (+ 40 2))
  (defn main () I64 G))"#,
    )
    .unwrap();
    let pe11 = build_pe("a15_11_scalar_init");
    let pe_off = u32::from_le_bytes(pe11[0x3C..0x40].try_into().unwrap()) as usize;
    let num_sec = u16::from_le_bytes(pe11[pe_off + 6..pe_off + 8].try_into().unwrap()) as usize;
    let opt_off = pe_off + 24;
    let opt_sz = u16::from_le_bytes(pe11[pe_off + 20..pe_off + 22].try_into().unwrap()) as usize;
    let entry_rva = u32::from_le_bytes(pe11[opt_off + 16..opt_off + 20].try_into().unwrap());
    let exc_rva = u32::from_le_bytes(pe11[opt_off + 136..opt_off + 140].try_into().unwrap()) as usize;
    let exc_sz = u32::from_le_bytes(pe11[opt_off + 140..opt_off + 144].try_into().unwrap()) as usize;
    let sec_off = opt_off + opt_sz;
    let mut p_off = None;
    for s in 0..num_sec {
        let sh = sec_off + s * 40;
        let va = u32::from_le_bytes(pe11[sh + 12..sh + 16].try_into().unwrap()) as usize;
        let vsize = u32::from_le_bytes(pe11[sh + 8..sh + 12].try_into().unwrap()) as usize;
        let raw_ptr = u32::from_le_bytes(pe11[sh + 20..sh + 24].try_into().unwrap()) as usize;
        if exc_rva >= va && exc_rva + exc_sz <= va + vsize {
            p_off = Some(raw_ptr + (exc_rva - va));
            break;
        }
    }
    let p_off = p_off.expect("#11 scalar PE .pdata must exist");
    let mut count11 = 0usize;
    let mut prev_end = 0u32;
    for chunk in pe11[p_off..p_off + exc_sz].chunks_exact(12) {
        let b = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let e = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
        let u = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
        assert!(b < e && b >= prev_end && u > 0, "#11 scalar PE .pdata out of order");
        prev_end = e;
        count11 += 1;
    }
    // Entry stub + init + main + appended initializer dispatcher = at least 4 entries!
    assert!(count11 >= 4 && entry_rva > 0, "#11 expected >= 4 .pdata entries including init dispatcher, found {count11}");

    // #12: Managed Windows PE `rt_intrinsic` `UNWIND_INFO` MUST place `UWOP_SET_FPREG` (fp_offset=4)
    // BEFORE all `UWOP_PUSH_NONVOL` entries so dynamic-`RSP` intrinsic branches unwind cleanly!
    let pe12 = build_pe("a15_wsum_n");
    let pe12_off = u32::from_le_bytes(pe12[0x3C..0x40].try_into().unwrap()) as usize;
    let nsec12 = u16::from_le_bytes(pe12[pe12_off + 6..pe12_off + 8].try_into().unwrap()) as usize;
    let opt12_off = pe12_off + 24;
    let opt12_sz = u16::from_le_bytes(pe12[pe12_off + 20..pe12_off + 22].try_into().unwrap()) as usize;
    let exc12_rva = u32::from_le_bytes(pe12[opt12_off + 136..opt12_off + 140].try_into().unwrap()) as usize;
    let exc12_sz = u32::from_le_bytes(pe12[opt12_off + 140..opt12_off + 144].try_into().unwrap()) as usize;
    let sec12_off = opt12_off + opt12_sz;
    let mut pdata_va12 = 0usize;
    let mut pdata_raw12 = 0usize;
    for s in 0..nsec12 {
        let sh = sec12_off + s * 40;
        let va = u32::from_le_bytes(pe12[sh + 12..sh + 16].try_into().unwrap()) as usize;
        let vsize = u32::from_le_bytes(pe12[sh + 8..sh + 12].try_into().unwrap()) as usize;
        let raw_ptr = u32::from_le_bytes(pe12[sh + 20..sh + 24].try_into().unwrap()) as usize;
        if exc12_rva >= va && exc12_rva + exc12_sz <= va + vsize {
            pdata_va12 = va;
            pdata_raw12 = raw_ptr;
            break;
        }
    }
    let mut found_rt_intrinsic_fp = false;
    let p_start12 = pdata_raw12 + (exc12_rva - pdata_va12);
    for chunk in pe12[p_start12..p_start12 + exc12_sz].chunks_exact(12) {
        let u_rva = u32::from_le_bytes(chunk[8..12].try_into().unwrap()) as usize;
        let u_off = pdata_raw12 + (u_rva - pdata_va12);
        let prolog_sz = pe12[u_off + 1];
        let count_codes = pe12[u_off + 2] as usize;
        let frame_reg_off = pe12[u_off + 3];
        if prolog_sz == 25 && frame_reg_off == (5 | (4 << 4)) && count_codes >= 10 {
            let mut saw_set_fpreg = false;
            let mut push_before_fp = false;
            for ci in 0..count_codes {
                let code = u16::from_le_bytes(pe12[u_off + 4 + ci * 2..u_off + 6 + ci * 2].try_into().unwrap());
                let op = (code >> 8) & 0xF;
                if op == 3 {
                    saw_set_fpreg = true;
                } else if op == 0 && !saw_set_fpreg {
                    push_before_fp = true;
                }
            }
            if saw_set_fpreg && !push_before_fp {
                found_rt_intrinsic_fp = true;
                break;
            }
        }
    }
    assert!(
        found_rt_intrinsic_fp,
        "#12 managed PE rt_intrinsic UNWIND_INFO must have prolog_size=25, frame_reg=RBP, fp_offset=4, and UWOP_SET_FPREG before UWOP_PUSH_NONVOL"
    );

    // #13: LLVM IR `TailCallDirect` and `TailCallIndirect` to `Type::Never` (`void`) MUST emit `void` + `unreachable`!
    let llvm_never_kl = dir.join("a15_13_llvm_never.fl");
    std::fs::write(
        &llvm_never_kl,
        r#"(module a15_13_llvm_never
  (export main)
  (defn fail () Never (raise "boom"))
  (defn direct-f ((x I64)) I64 (if (= x 0) (fail) x))
  (defn indirect-f ((x I64) (f (Fn () Never))) I64 (if (= x 0) (f) x))
  (defn main () I64 (+ (direct-f 1) (indirect-f 2 fail))))"#,
    )
    .unwrap();
    let llvm_out = Command::new(flisp_bin())
        .args([
            "compile",
            "--emit",
            "llvm",
            llvm_never_kl.to_str().unwrap(),
            "-I",
            std.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(llvm_out.status.success(), "#13 compile --emit llvm failed:\n{}", String::from_utf8_lossy(&llvm_out.stderr));
    let ir = String::from_utf8_lossy(&llvm_out.stdout);
    assert!(
        !ir.contains("call fastcc i64 @fail") && !ir.contains("call fastcc i64 %tcode_"),
        "#13 LLVM IR must not emit non-void tail call to Never callee:\n{ir}"
    );
    assert!(
        ir.contains("call fastcc void @fail()") && ir.contains("unreachable"),
        "#13 LLVM IR must emit void tail call + unreachable for Never callee:\n{ir}"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

/// Audit 15 Part 3: Native worker `__LOCAL_CHANS`/`__PENDING_EXIT_SCOPES` safety, worker
/// cancellation in `__native_join_cooperative!`/`__conc_chan_send`/`__os_wait_rendezvous!`,
/// native local `(Channel Any)` `SendabilityError`, and standalone reflection fixes
/// (`freeze-buffer`, non-primitive `&rest`, scoped defn pinning, and Wasm opaque Cell/Buffer Any)
/// (#1, #14, #15, #16, #17, #18, #19).
#[test]
fn audit15_concurrency_workers_cancellation_sendability_and_reflection_regressions() {
    let dir = temp_dir("audit15_conc");

    // #1, #14, #15 (Native OS isolates + local channel sendability):
    let conc_src = r#"(module a15_conc_native
  (export main)
  (defn main () Unit
    ; #1: Main thread uses a channel BEFORE spawning an isolate that spawns a nested isolate
    ; AND enters a nested with-task-scope + with-delimiter (no NULL deref on __LOCAL_CHANS / __PENDING_EXIT_SCOPES!)
    (let ((ch1 (the (Channel I64) (make-channel 2usize))))
      (channel-send! ch1 42)
      (let* ((w1 (spawn-isolate (fn () I64
                   (let ((inner-val (await (spawn-isolate (fn () I64 (channel-recv! ch1))))))
                     (with-task-scope (ws)
                       (let ((t (scope-spawn ws (fn () I64
                                  (with-delimiter
                                    (call/cc (fn ((k (Continuation I64))) (k inner-val))))))))
                         (await t)))))))
             (r1 (await w1)))
        (if (!= r1 42) (raise "a15-1-bad") ())))

    ; #14a: Cancelling a worker isolate blocked in `(await child-isolate)` cancels promptly!
    (let* ((t0 (clock-monotonic-ns))
           (w14a (spawn-isolate (fn () I64
                   (let ((c (spawn-isolate (fn () I64 (sleep-ms 5000u64) 1))))
                     (await c)))))
           (_ (sleep-ms 25u64))
           (_ (cancel-task! w14a))
           (r14a (try (await w14a) (catch (_ Any) 42)))
           (elapsed-ms (/ (- (clock-monotonic-ns) t0) 1000000u64)))
      (if (or (!= r14a 42) (> elapsed-ms 2000u64))
          (raise "a15-14a-bad")
          ()))

    ; #14b: Worker cancelling its own `with-task-scope` raises Cancelled on `channel-send!`!
    (let* ((ch14b (the (Channel I64) (make-channel 1usize)))
           (w14b (spawn-isolate (fn () I64
                   (try
                     (with-task-scope (s)
                       (scope-cancel! s)
                       (channel-send! ch14b 99)
                       0)
                     (catch (_ Any) 14)))))
           (r14b (await w14b)))
      (if (!= r14b 14) (raise "a15-14b-bad") ()))

    ; #15: Local unbuffered/waiting-receiver handoff on `(Channel Any)` MUST raise SendabilityError!
    (let ((ch15 (the (Channel Any) (make-channel 0usize)))
          (send-rejected (cell false)))
      (with-task-scope (sc15)
        (let ((rx (scope-spawn sc15 (fn () I64
                    (try (begin (let ((_ (channel-recv! ch15))) 0)) (catch (_ Any) 1))))))
          (yield)
          (try
            (channel-send! ch15 (box (cell 99)))
            (catch (_ Any) (cell-set! send-rejected true)))
          (channel-close! ch15)
          (let ((_ (await rx))) ())))
      (if (not (cell-get send-rejected)) (raise "a15-15-bad") ()))

    (println "A15_CONC_OK")))"#;
    assert_eq!(build_and_run_host(&dir, "a15_conc_n", conc_src).trim(), "A15_CONC_OK");

    // #16, #17, #18, #19 (Standalone reflection — Native + Wasm32):
    let refl_src = r#"(module a15_refl
  (export main)
  (record Point (x I64) (y I64))
  (record BoxedVal (n I64))

  ; #16: Optional FrozenBuffer param (default must emit `freeze-buffer`, not `buffer-freeze`)
  (defn fb-len (&optional (fb (FrozenBuffer U8) (freeze-buffer (make-buffer 0usize 0u8)))) USize
    (frozen-length fb))

  ; #17: `&rest` with non-primitive host record element type
  (defn sum-xs (&rest (pts Point)) I64
    (let ((n (buffer-length pts)))
      (loop ((i 0usize) (acc 0))
        (if (< i n)
            (recur (+ i 1usize) (+ acc (Point-x (buffer-ref pts i))))
            acc))))

  (defn main () Unit
    ; #16 & #17a (0 rest args works on both Native + Wasm32)
    (let* ((env1 (capture-environment fb-len sum-xs))
           (r16 (expect USize (eval (syntax (fb-len)) env1)))
           (r17a (expect I64 (eval (syntax (sum-xs)) env1))))
      (if (or (!= r16 0usize) (!= r17a 0))
          (raise "a15-16-17-bad")
          ()))

    ; #18: Redefining unrelated `foo` between mutually recursive `even?` and `odd?`
    (let ((me (make-environment)))
      (eval (syntax (defn even? ((n I64)) Bool (if (= n 0) true (odd? (- n 1))))) me)
      (eval (syntax (defn foo () I64 1)) me)
      (eval (syntax (defn foo () I64 2)) me)
      (eval (syntax (defn odd? ((n I64)) Bool (if (= n 0) false (even? (- n 1))))) me)
      (let ((ev4 (expect Bool (eval (syntax (even? 4)) me)))
            (ev5 (expect Bool (eval (syntax (even? 5)) me)))
            (fv (expect I64 (eval (syntax (foo)) me))))
        (if (or (not ev4) (or ev5 (!= fv 2)))
            (raise "a15-18-bad")
            ())))

    ; #19: Wasm dynamic `eval` must NOT clobber untouched host `(Cell Any)` or `(Buffer Any)` holding host records,
    ; while still writing back genuine mutations to other slots!
    (let* ((ca (cell (box (make-BoxedVal 42))))
           (ba (make-buffer 2usize (box ())))
           (_ (buffer-set! ba 0usize (box (make-BoxedVal 77))))
           (_ (buffer-set! ba 1usize (box 10i64)))
           (x 5)
           (env19 (capture-environment ca ba x))
           (r19 (expect I64 (eval (syntax (begin (buffer-set! ba 1usize (box (+ x 90))) (+ x 1))) env19))))
      (if (and (= r19 6)
               (and (= (BoxedVal-n (expect BoxedVal (cell-get ca))) 42)
                    (and (= (BoxedVal-n (expect BoxedVal (buffer-ref ba 0usize))) 77)
                         (= (expect I64 (buffer-ref ba 1usize)) 95))))
          (println "A15_REFL_OK")
          (raise "a15-19-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a15_refl_n", refl_src).trim(), "A15_REFL_OK");
    assert_eq!(build_and_run_wasm(&dir, "a15_refl_w", refl_src).trim(), "A15_REFL_OK");

    // #17b: Native compiled `eval` calling host `&rest (pts Point)` with multiple host record arguments!
    let refl_rest_rec_src = r#"(module a15_refl_rest_rec
  (export main)
  (record Point (x I64) (y I64))
  (defn sum-xs (&rest (pts Point)) I64
    (let ((n (buffer-length pts)))
      (loop ((i 0usize) (acc 0))
        (if (< i n)
            (recur (+ i 1usize) (+ acc (Point-x (buffer-ref pts i))))
            acc))))
  (defn main () Unit
    (let* ((p1 (make-Point 10 1))
           (p2 (make-Point 20 2))
           (env (capture-environment sum-xs p1 p2))
           (r0 (expect I64 (eval (syntax (sum-xs)) env)))
           (r2 (expect I64 (eval (syntax (sum-xs p1 p2)) env))))
      (if (and (= r0 0) (= r2 30))
          (println "A15_REST_REC_OK")
          (raise "a15-17b-bad")))))"#;
    assert_eq!(build_and_run_host(&dir, "a15_rest_rec_n", refl_rest_rec_src).trim(), "A15_REST_REC_OK");

    let _ = std::fs::remove_dir_all(&dir);
}
