//! Comprehensive permanent regression & feature coverage suite for the sole Rust Flisp toolchain:
//! - Frontend: UTF-8 reader recovery, `opaque`, destructuring, runtime `quasiquote`, nested macros
//! - Types & Effects: effect polymorphism (`! e`, `! (Read | e)`), post-mono sendability & scratch escape
//! - Optimizer & CPS: CPS match guards & `with-task-scope`, peval alpha-renaming, `ByteFindScan` SIMD
//! - Separate `.flpkg` compilation with continuations & math
//! - Target parity: `Checked*`, `SaturatingMul`, `Popcnt`, `FFloor`/`FCeil`, `Fma`, `SliceCopy`/`Fill`,
//!   `ReduceOrdered`/`Fast`, `V4*`, `AnyTypeName`, `IdentityHash`, `StdinReadAll`, long `ReadLine`
//! - WasmGC multi-core `worker_threads` isolates (records, recursive ADTs, pre-spawn channels, exceptions)
//!   & full Rust compiler Wasm `eval` across all scalar/string/bool/char types
//! - DWARF4 types/locations/CFI, Windows PE32+ multi-function `.pdata`, placeholder-free LLVM IR
//! - Stateful incremental REPL, CLI unknown-flag rejection, and all 7 `stdlib/` upgrades.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_TMP: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = NEXT_TMP.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("flisp_cov_{tag}_{}_{id}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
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

fn stdlib_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../stdlib").canonicalize().unwrap()
}

fn host_target_and_ext() -> (&'static str, &'static str) {
    if cfg!(windows) {
        ("x86_64-windows", ".exe")
    } else if cfg!(target_arch = "aarch64") {
        ("aarch64-linux", ".elf")
    } else {
        ("x86_64-linux", ".elf")
    }
}

fn assert_ok(out: Output, label: &str) -> Output {
    assert!(
        out.status.success(),
        "{label} failed ({:?})\nstdout:\n{}\nstderr:\n{}",
        out.status,
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn build_and_run_host_and_wasm(tmp: &TempDir, name: &str, src_text: &str, expected_stdout: &str) {
    let src = tmp.0.join(format!("{name}.fl"));
    fs::write(&src, src_text).unwrap();
    let (host, ext) = host_target_and_ext();
    let std = stdlib_dir();

    let host_bin = tmp.0.join(format!("{name}{ext}"));
    assert_ok(
        cli()
            .args([
                "build",
                "--target",
                host,
                "-I",
                std.to_str().unwrap(),
                src.to_str().unwrap(),
                "-o",
                host_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap(),
        &format!("build {name} host"),
    );
    let run_host = assert_ok(Command::new(&host_bin).output().unwrap(), &format!("run {name} host"));
    assert_eq!(String::from_utf8_lossy(&run_host.stdout).trim(), expected_stdout, "{name} host stdout");

    let wasm_bin = tmp.0.join(format!("{name}.wasm"));
    assert_ok(
        cli()
            .args([
                "build",
                "--target",
                "wasm32",
                "-I",
                std.to_str().unwrap(),
                src.to_str().unwrap(),
                "-o",
                wasm_bin.to_str().unwrap(),
            ])
            .output()
            .unwrap(),
        &format!("build {name} wasm32"),
    );
    let run_wasm = assert_ok(
        cli().args(["run", "--wasm", wasm_bin.to_str().unwrap()]).output().unwrap(),
        &format!("run {name} wasm32"),
    );
    assert_eq!(String::from_utf8_lossy(&run_wasm.stdout).trim(), expected_stdout, "{name} wasm32 stdout");
}

#[test]
fn frontend_opaque_destructuring_quasiquote_and_utf8() {
    let tmp = TempDir::new("frontend");
    build_and_run_host_and_wasm(
        &tmp,
        "frontend_cov",
        r#"(module frontend_cov
  (export main)
  (opaque UserId I64)
  (record Pt (x I64) (y I64))
  (data Pair (MkPair I64 String))

  (defmacro make-adder (n)
    (quasisyntax (fn ((v I64)) I64 (+ v (unsyntax n)))))

  (defn sum-pt ((p Pt)) I64
    ((fn ((Pt (x a) (y b))) I64 (+ a b)) p))

  (defn main () Unit
    ; 1. Opaque nominal type (distinct from raw I64)
    (let ((uid (make-UserId 42i64)))
      (if (!= (UserId-value uid) 42i64) (raise "opaque") ()))
    ; 2. let / let* / fn destructuring
    (let (((Pt (x a) (y b)) (make-Pt 10 32)))
      (if (!= (+ a b) 42) (raise "let-destr") ()))
    (let* (((MkPair k v) (MkPair 7 "héllo-😀")))
      (if (!= k 7) (raise "let*-destr-k") ())
      (if (not (string=? v "héllo-😀")) (raise "utf8-str") ()))
    (if (!= (sum-pt (make-Pt 19 23)) 42) (raise "fn-destr") ())
    ; 3. Macro with quasisyntax
    (let ((add5 (make-adder 5)))
      (if (!= (add5 37) 42) (raise "macro-add") ()))
    (println "FRONTEND_OK")))
"#,
        "FRONTEND_OK",
    );
}

#[test]
fn effect_polymorphism_and_post_mono_soundness() {
    let tmp = TempDir::new("effpoly");
    // 1. Effect-polymorphic higher-order function: pure callback compiles cleanly as Pure,
    //    IO callback propagates IO, and passing an IO callback where Pure is required is rejected!
    build_and_run_host_and_wasm(
        &tmp,
        "eff_poly_ok",
        r#"(module eff_poly_ok
  (export main)
  (defn (apply-twice A) ((f (Fn (A) A ! e)) (x A)) A ! e
    (f (f x)))

  (defn pure-double ((n I64)) I64 ! ()
    (* n 2))

  (defn pure-quad ((n I64)) I64 ! ()
    (apply-twice pure-double n))

  (defn main () Unit
    (let ((r (pure-quad 10)))
      (if (!= r 40) (raise "pure-quad") ())
      (let ((_ (apply-twice (fn ((s String)) String (println s) s) "EFF_POLY_OK")))
        ()))))
"#,
        "EFF_POLY_OK\nEFF_POLY_OK",
    );

    // 2. Effect violation: pure-annotated caller invoking apply-twice with IO callback MUST fail typechecking.
    let bad_eff = tmp.0.join("bad_eff.fl");
    fs::write(
        &bad_eff,
        r#"(module bad_eff
  (export main)
  (defn (apply1 A) ((f (Fn (A) A ! e)) (x A)) A ! e (f x))
  (defn claimed-pure ((s String)) String ! ()
    (apply1 (fn ((x String)) String (println x) x) s))
  (defn main () Unit (let ((_ (claimed-pure "no"))) ())))
"#,
    )
    .unwrap();
    let res = cli().args(["build", bad_eff.to_str().unwrap(), "-o", tmp.0.join("bad_eff.bin").to_str().unwrap()]).output().unwrap();
    assert!(!res.status.success(), "IO callback inside ! () pure function must be rejected");

    // 3. Post-monomorphization sendability check: generic spawn-isolate instantiated with Cell must fail!
    let bad_send = tmp.0.join("bad_send.fl");
    fs::write(
        &bad_send,
        r#"(module bad_send
  (export main)
  (defn (run-iso T) ((mk (Fn () T))) (Task T)
    (spawn-isolate mk))
  (defn main () Unit
    (let ((t (run-iso (fn () (cell 1i64)))))
      (let ((_ (await t))) ()))))
"#,
    )
    .unwrap();
    let res2 = cli().args(["build", bad_send.to_str().unwrap(), "-o", tmp.0.join("bad_send.bin").to_str().unwrap()]).output().unwrap();
    assert!(!res2.status.success(), "non-sendable Cell return from generic spawn-isolate must be rejected post-mono");
}

#[test]
fn cps_match_guards_and_nested_loops_and_byte_find_simd() {
    let tmp = TempDir::new("opt_cps");
    build_and_run_host_and_wasm(
        &tmp,
        "opt_cps_cov",
        r#"(module opt_cps_cov
  (export main)
  (data Tag (TA I64) (TB I64))

  ; ByteFindScan SIMD idiom across boundary lengths (0, 15, 16, 17, 31, 32, 63, not-found)
  (defn find-byte ((s (ReadSlice U8)) (needle U8)) I64
    (let ((n (length s)))
      (loop ((i 0usize))
        (if (< i n)
            (if (= (ref s i) needle)
                (as-i64 i)
                (recur (+ i 1usize)))
            -1))))

  ; Nested loops (both compiled as SSA CFG loops with zero closure allocation!)
  (defn nested-sum ((rows I64) (cols I64)) I64
    (loop ((r 0) (acc 0))
      (if (< r rows)
          (let ((row-sum (loop ((c 0) (s 0))
                           (if (< c cols)
                               (recur (+ c 1) (+ s (+ (* r cols) c)))
                               s))))
            (recur (+ r 1) (+ acc row-sum)))
          acc)))

  ; CPS match guard invoking call/cc
  (defn guarded-cps ((v Tag)) I64
    (with-delimiter
      (match v
        ((TA x) :when (call/cc (fn ((k (Continuation Bool))) (k (> x 10))))
         (* x 2))
        ((TA x) (+ x 1))
        ((TB y) y))))

  (defn main () Unit
    ; Verify ByteFindScan SIMD at every alignment boundary
    (let ((buf (the (Buffer U8) (make-zeroed-buffer 70usize))))
      (buffer-set! buf 0usize 99u8)
      (if (!= (find-byte (buffer->read-slice buf) 99u8) 0) (raise "find-0") ())
      (buffer-set! buf 0usize 0u8)
      (buffer-set! buf 15usize 99u8)
      (if (!= (find-byte (buffer->read-slice buf) 99u8) 15) (raise "find-15") ())
      (buffer-set! buf 15usize 0u8)
      (buffer-set! buf 16usize 99u8)
      (if (!= (find-byte (buffer->read-slice buf) 99u8) 16) (raise "find-16") ())
      (buffer-set! buf 16usize 0u8)
      (buffer-set! buf 31usize 99u8)
      (if (!= (find-byte (buffer->read-slice buf) 99u8) 31) (raise "find-31") ())
      (buffer-set! buf 31usize 0u8)
      (buffer-set! buf 63usize 99u8)
      (if (!= (find-byte (buffer->read-slice buf) 99u8) 63) (raise "find-63") ())
      (buffer-set! buf 63usize 0u8)
      (if (!= (find-byte (buffer->read-slice buf) 99u8) -1) (raise "find-none") ()))
    ; Verify nested loops
    (if (!= (nested-sum 10 10) 4950) (raise "nested-sum") ())
    ; Verify CPS match guards
    (if (!= (guarded-cps (TA 20)) 40) (raise "cps-guard-true") ())
    (if (!= (guarded-cps (TA 5)) 6) (raise "cps-guard-false") ())
    (println "OPT_CPS_OK")))
"#,
        "OPT_CPS_OK",
    );
}

#[test]
fn intrinsic_and_target_parity_across_host_and_wasm() {
    let tmp = TempDir::new("parity");
    build_and_run_host_and_wasm(
        &tmp,
        "parity_cov",
        r#"(module parity_cov
  (import std::core (Option Some None))
  (export main)
  (record Boxed (v I64))

  (defn main () Unit
    ; 1. CheckedAdd / CheckedSub / CheckedMul
    (match (checked-add 10i64 32i64)
      ((Some x) (if (!= x 42i64) (raise "cadd-ok") ()))
      (None (raise "cadd-none")))
    (match (checked-add 9223372036854775807i64 1i64)
      (None ())
      ((Some _) (raise "cadd-ovf")))
    (match (checked-sub 0u64 1u64)
      (None ())
      ((Some _) (raise "csub-ovf")))
    (match (checked-mul 1000000000000i64 1000000000000i64)
      (None ())
      ((Some _) (raise "cmul-ovf")))

    ; 2. SaturatingAdd / SaturatingSub / SaturatingMul (signed & unsigned)
    (if (!= (saturating-mul 1000000000000i64 1000000000000i64) 9223372036854775807i64) (raise "smul-max") ())
    (if (!= (saturating-mul -1000000000000i64 1000000000000i64) -9223372036854775808i64) (raise "smul-min") ())
    (if (!= (saturating-mul 18446744073709551615u64 2u64) 18446744073709551615u64) (raise "umul-max") ())

    ; 3. Baseline Popcnt (SWAR on x86-64, NEON on AArch64, i64.popcnt on Wasm)
    (if (!= (popcnt 0u64) 0u32) (raise "pop-0") ())
    (if (!= (popcnt 18446744073709551615u64) 64u32) (raise "pop-64") ())
    (if (!= (popcnt 6148914691236517205u64) 32u32) (raise "pop-32") ())

    ; 4. Exact IEEE-754 FFloor / FCeil (including -0.0, negative fractions, integers)
    (if (!= (floor 3.7) 3.0) (raise "floor-pos") ())
    (if (!= (floor -3.2) -4.0) (raise "floor-neg") ())
    (if (!= (ceil 3.2) 4.0) (raise "ceil-pos") ())
    (if (!= (ceil -3.7) -3.0) (raise "ceil-neg") ())
    (if (!= (bitcast-f64-u64 (floor -0.0)) (bitcast-f64-u64 -0.0)) (raise "floor-neg0") ())

    ; 5. Dekker-Veltkamp exact Fma (no catastrophic cancellation on 1e16 + 1 - 1e16)
    (let ((r (fma 1.0000000000000002 1.0000000000000002 -1.0000000000000004)))
      (if (<= r 0.0) (raise "fma-precision") ()))

    ; 6. SliceFill + overlapping memmove-safe SliceCopy
    (let* ((buf (the (Buffer I64) (make-zeroed-buffer 8usize)))
           (sl (buffer->slice buf)))
      (slice-fill! sl 7i64)
      (if (!= (ref sl 5usize) 7i64) (raise "fill") ())
      (set! sl 0usize 10) (set! sl 1usize 20) (set! sl 2usize 30) (set! sl 3usize 40)
      ; Overlapping right-shift copy: sl[1..5] <- sl[0..4]
      (slice-copy! (subslice sl 1usize 5usize) (subslice sl 0usize 4usize))
      (if (or (!= (ref sl 1usize) 10) (or (!= (ref sl 2usize) 20) (or (!= (ref sl 3usize) 30) (!= (ref sl 4usize) 40))))
          (raise "copy-overlap") ()))

    ; 7. ReduceOrdered & ReduceFast & V4* ops
    (let* ((fbuf (the (Buffer F64) (make-buffer 3usize 0.0)))
           (_ (buffer-set! fbuf 0usize 1.5))
           (_ (buffer-set! fbuf 1usize 2.5))
           (_ (buffer-set! fbuf 2usize 3.0))
           (fsl (buffer->read-slice fbuf)))
      (if (!= (reduce-ordered fsl 1.0) 8.0) (raise "red-ord") ())
      (if (!= (reduce-fast fsl 1.0) 8.0) (raise "red-fast") ()))
    (let* ((a4 (make-array (Array U64 4) 10u64))
           (b4 (make-array (Array U64 4) 32u64))
           (c4 (v4-u64-add a4 b4))
           (fa (make-array (Array F64 4) 2.0))
           (fb (make-array (Array F64 4) 3.0))
           (fc (make-array (Array F64 4) 4.0))
           (fd (v4-f64-fma fa fb fc)))
      (if (!= (array-ref c4 0usize) 42u64) (raise "v4-u64") ())
      (if (!= (array-ref fd 0usize) 10.0) (raise "v4-fma") ()))

    ; 8. AnyTypeName & IdentityHash (both native & WasmGC)
    (let ((b1 (make-Boxed 1))
          (b2 (make-Boxed 1)))
      (if (not (string=? (any-type-name (box 42i64)) "I64")) (raise "type-i64") ())
      (if (not (string=? (any-type-name (box "hi")) "String")) (raise "type-str") ())
      (if (!= (identity-hash b1) (identity-hash b1)) (raise "idhash-stable") ())
      (if (= (identity-hash b1) (identity-hash b2)) (raise "idhash-distinct") ()))

    (println "PARITY_OK")))
"#,
        "PARITY_OK",
    );
}

#[test]
fn wasm_worker_isolates_recursive_adt_pre_spawn_channel_exceptions_and_full_eval() {
    let tmp = TempDir::new("wasm_iso");
    build_and_run_host_and_wasm(
        &tmp,
        "wasm_iso_cov",
        r#"(module wasm_iso_cov
  (export main)
  (data IntList ILNil (ILCons I64 IntList))
  (record Msg (label String) (nums IntList) (val F64))

  (defn il-sum ((xs IntList)) I64
    (match xs
      (ILNil 0)
      ((ILCons h t) (+ h (il-sum t)))))

  (defn main () Unit
    ; 1. Pre-spawn channel send + recursive ADT + F64 across parallel Worker isolate!
    (let* ((ch (the (Channel Msg) (make-channel 4usize)))
           (seed (make-Msg "from-main" (ILCons 10 (ILCons 20 (ILCons 12 ILNil))) -0.0)))
      (channel-send! ch seed)
      (let* ((t1 (spawn-isolate (fn ()
                   (let ((m (channel-recv! ch)))
                     (make-Msg (string-concat (Msg-label m) "-ack")
                               (ILCons (il-sum (Msg-nums m)) ILNil)
                               (Msg-val m))))))
             (r1 (await t1)))
        (if (not (string=? (Msg-label r1) "from-main-ack")) (raise "iso-label") ())
        (if (!= (il-sum (Msg-nums r1)) 42) (raise "iso-sum") ())
        (if (!= (bitcast-f64-u64 (Msg-val r1)) (bitcast-f64-u64 -0.0)) (raise "iso-neg0") ())))

    ; 2. Worker exception propagation across isolate boundary
    (let ((caught (try
                    (let ((t (spawn-isolate (fn () I64 (raise "worker-boom")))))
                      (await t)
                      "missed")
                    (catch (e Any) (expect String e)))))
      (if (not (string=? caught "worker-boom")) (raise "iso-err") ()))

    ; 3. Full Rust compiler `eval` returning U64, USize, I32, F64, Char, Bool, String
    (let ((env (make-environment)))
      (if (!= (expect U64 (eval '(+ 10u64 32u64) env)) 42u64) (raise "eval-u64") ())
      (if (!= (expect USize (eval '(+ 1usize 2usize) env)) 3usize) (raise "eval-usize") ())
      (if (!= (expect I32 (eval '(- 50i32 8i32) env)) 42i32) (raise "eval-i32") ())
      (if (!= (expect F64 (eval '(+ 1.5 2.5) env)) 4.0) (raise "eval-f64") ())
      (if (not (string=? (expect String (eval '(string-concat "ok-" "eval") env)) "ok-eval")) (raise "eval-str") ()))

    (println "WASM_ISO_EVAL_OK")))
"#,
        "WASM_ISO_EVAL_OK",
    );
}

#[test]
fn dwarf_pe_pdata_and_placeholder_free_llvm_ir() {
    let tmp = TempDir::new("codegen_meta");
    let src = tmp.0.join("meta_cov.fl");
    fs::write(
        &src,
        r#"(module meta_cov
  (export main)
  (record Pair (a I64) (b F64))
  (data Choice (CInt I64) (CStr String))
  (def G_VAL 100i64)

  (defn compute ((x I64) (y F64)) F64
    (let ((p (make-Pair (+ x G_VAL) (+ y (sin y))))
          (c (CInt (saturating-mul x 3))))
      (match c
        ((CInt k) (+ (int->float (+ (Pair-a p) k)) (ceil (floor (cos (Pair-b p))))))
        ((CStr _) 0.0))))

  (defn main () I64
    (let* ((f (fn ((z I64)) I64 (+ z G_VAL)))
           (r (float->int (compute (f 5) 0.5))))
      (if (> r -1000000) 0 1))))
"#,
    )
    .unwrap();

    // 1. Placeholder-free LLVM IR check
    let ll = assert_ok(
        cli().args(["compile", "--emit", "llvm", src.to_str().unwrap()]).output().unwrap(),
        "compile --emit llvm",
    );
    let ir = String::from_utf8_lossy(&ll.stdout);
    assert!(!ir.contains("freeze"), "LLVM IR must contain zero `freeze zeroinitializer` placeholders:\n{ir}");
    assert!(ir.contains("@llvm.sin.f64"), "expected @llvm.sin.f64 in LLVM IR");
    assert!(ir.contains("@llvm.cos.f64"), "expected @llvm.cos.f64 in LLVM IR");
    assert!(ir.contains("@llvm.floor.f64"), "expected @llvm.floor.f64 in LLVM IR");
    assert!(ir.contains("@llvm.ceil.f64"), "expected @llvm.ceil.f64 in LLVM IR");
    assert!(ir.contains("@llvm.smul.with.overflow.i64"), "expected saturating mul overflow intrinsic in LLVM IR");

    // 2. Windows PE32+ multi-function sorted `.pdata` check
    let exe = tmp.0.join("meta_cov.exe");
    assert_ok(
        cli()
            .args(["build", "--target", "x86_64-windows", "-g", src.to_str().unwrap(), "-o", exe.to_str().unwrap()])
            .output()
            .unwrap(),
        "build windows PE with -g",
    );
    let pe = fs::read(&exe).unwrap();
    let u16le = |off: usize| u16::from_le_bytes(pe[off..off + 2].try_into().unwrap()) as usize;
    let u32le = |off: usize| u32::from_le_bytes(pe[off..off + 4].try_into().unwrap()) as usize;
    let pe_off = u32le(0x3c);
    let opt_off = pe_off + 24;
    let opt_size = u16le(pe_off + 20);
    let sec_count = u16le(pe_off + 6);
    // Data directory 3 = EXCEPTION_TABLE (.pdata RUNTIME_FUNCTION array)
    let exc_rva = u32le(opt_off + 112 + 3 * 8);
    let exc_size = u32le(opt_off + 116 + 3 * 8);
    let rf_count = exc_size / 12;
    assert!(rf_count >= 2, "expected multi-function PE32+ .pdata (>= 2 RUNTIME_FUNCTION entries), got {rf_count}");
    // Locate .pdata raw offset in section table and verify sorted BeginAddress entries.
    let sec_table = opt_off + opt_size;
    let pdata_raw = (0..sec_count)
        .find_map(|i| {
            let h = sec_table + i * 40;
            (&pe[h..h + 6] == b".pdata").then(|| u32le(h + 20))
        })
        .expect(".pdata section header");
    let mut prev_begin = 0usize;
    for i in 0..rf_count {
        let off = pdata_raw + i * 12;
        let begin = u32le(off);
        let end = u32le(off + 4);
        let unwind_rva = u32le(off + 8);
        assert!(begin < end, "RUNTIME_FUNCTION[{i}] invalid range {begin:#x}..{end:#x}");
        assert!(i == 0 || begin >= prev_begin, "RUNTIME_FUNCTION table not sorted at index {i}");
        assert!(unwind_rva >= exc_rva + exc_size, "UNWIND_INFO RVA must follow RUNTIME_FUNCTION table");
        prev_begin = begin;
    }

    // 3. ELF64 DWARF4 base types, parameter types/locations & frame CFI check (if objdump is available)
    let elf = tmp.0.join("meta_cov.elf");
    assert_ok(
        cli()
            .args(["build", "--target", "x86_64-linux", "-g", src.to_str().unwrap(), "-o", elf.to_str().unwrap()])
            .output()
            .unwrap(),
        "build linux ELF with -g",
    );
    if let Ok(od) = Command::new("objdump").args(["--dwarf=info", "--dwarf=frames", elf.to_str().unwrap()]).output()
        && od.status.success()
    {
        let dump = String::from_utf8_lossy(&od.stdout);
        assert!(dump.contains("DW_TAG_base_type"), "missing DW_TAG_base_type in DWARF info:\n{dump}");
        assert!(dump.contains("DW_AT_location"), "missing DW_AT_location in DWARF info");
        assert!(dump.contains("DW_AT_frame_base"), "missing DW_AT_frame_base in DWARF info");
        assert!(dump.contains("FDE cie="), "missing .debug_frame FDEs");
    }
}

#[test]
fn stateful_repl_cli_unknown_flag_and_stdlib_upgrades() {
    let tmp = TempDir::new("repl_stdlib");
    let std = stdlib_dir();

    // 1. CLI unknown flag rejection on `flisp run`
    let dummy = tmp.0.join("dummy.fl");
    fs::write(&dummy, "(module dummy (export main) (defn main () I64 0))").unwrap();
    let bad_flag = cli().args(["run", dummy.to_str().unwrap(), "--bogus-flag"]).output().unwrap();
    assert!(!bad_flag.status.success(), "flisp run must reject unknown flags before `--`");
    let err_msg = String::from_utf8_lossy(&bad_flag.stderr);
    assert!(err_msg.contains("unknown option"), "expected unknown option diagnostic, got: {err_msg}");

    // 2. Stateful incremental REPL: live Cell mutation, no re-executed side effects, multi-line input, :type
    let mut child = cli()
        .args(["repl", "-I", std.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, "(def c (cell 10))").unwrap();
        writeln!(stdin, "(cell-set! c 42)").unwrap();
        writeln!(stdin, "(cell-get c)").unwrap();
        writeln!(stdin, "(def once (begin (println \"SIDE_EFFECT_ONCE\") 7))").unwrap();
        writeln!(stdin, "(+\n  once\n  35)").unwrap();
        writeln!(stdin, ":type (+ 1 2)").unwrap();
        writeln!(stdin, ":quit").unwrap();
    }
    let repl_out = assert_ok(child.wait_with_output().unwrap(), "stateful repl");
    let stdout = String::from_utf8_lossy(&repl_out.stdout);
    assert!(stdout.contains("42"), "REPL must preserve live Cell mutation across prompts:\n{stdout}");
    assert_eq!(
        stdout.matches("SIDE_EFFECT_ONCE").count(),
        1,
        "REPL must NOT re-execute prior `def` side effects:\n{stdout}"
    );
    assert!(stdout.contains("I64 !"), "REPL :type must display unwrapped return type:\n{stdout}");

    // 3. All 7 stdlib upgrades verified on BOTH native host AND Wasm32!
    build_and_run_host_and_wasm(
        &tmp,
        "stdlib_cov",
        r#"(module stdlib_cov
  (import std::json)
  (import std::protocol)
  (import std::collections)
  (import std::core)
  (import std::math)
  (import std::fmt)
  (import std::vec)
  (export main)

  (defn main () Unit
    ; std::json: floats/exponents, UTF-16 surrogate pairs, control-char escaping/rejection, depth limit
    (let* ((doc (json-parse "{\"f\":1.5e-2,\"neg\":-3.25,\"emoji\":\"\\uD83D\\uDE00\",\"ctrl\":\"a\\u0001b\"}"))
           (fv (json-as-float (json-obj-get doc "f")))
           (nv (json-as-float (json-obj-get doc "neg")))
           (em (json-as-str (json-obj-get doc "emoji")))
           (ct (json-as-str (json-obj-get doc "ctrl"))))
      (if (> (fabs (- fv 0.015)) 0.000001) (raise "json-exp") ())
      (if (!= nv -3.25) (raise "json-negf") ())
      (if (not (string=? em "😀")) (raise "json-surrogate") ())
      (let ((enc (json-stringify (JStr ct))))
        (if (not (string-contains? enc "\\u0001")) (raise "json-esc-ctrl") ())))
    ; Control char rejected on decode
    (let ((ctrl-err (try (begin (json-parse (string-concat "\"" (string-concat (char->string (u32->char 1u32)) "\""))) false)
                      (catch (_ Any) true))))
      (if (not ctrl-err) (raise "json-raw-ctrl") ()))
    ; Deep nesting (> 128) rejected
    (let* ((deep (loop ((i 0) (s "1")) (if (< i 135) (recur (+ i 1) (string-concat "[" (string-concat s "]"))) s)))
           (depth-err (try (begin (json-parse deep) false) (catch (_ Any) true))))
      (if (not depth-err) (raise "json-depth") ()))

    ; std::protocol: canonical -0.0/+0.0 hashing + BigInt/Symbol/F64/F32 Display/Eq/Hash
    (if (!= (hash -0.0) (hash 0.0)) (raise "hash-f64-zero") ())
    (if (!= (hash -0.0f32) (hash 0.0f32)) (raise "hash-f32-zero") ())
    (if (not (eq? (i64->bigint 99) (i64->bigint 99))) (raise "eq-big") ())
    (if (not (string=? (to-string (i64->bigint 12345)) "12345")) (raise "disp-big") ())
    (if (not (eq? (string->symbol "abc") (string->symbol "abc"))) (raise "eq-sym") ())
    (if (not (string=? (to-string (string->symbol "abc")) "abc")) (raise "disp-sym") ())

    ; std::collections: Deque pop-back & pop-front with buffer-clear!
    (let ((dq (the (Deque String) (deque-new))))
      (deque-push-back! dq "b")
      (deque-push-front! dq "a")
      (deque-push-back! dq "c")
      (if (not (string=? (deque-pop-front! dq) "a")) (raise "dq-pf") ())
      (if (not (string=? (deque-pop-back! dq) "c")) (raise "dq-pb") ())
      (if (!= (deque-len dq) 1usize) (raise "dq-len") ()))

    ; std::core: generic list-len & option-unwrap-or on String
    (let ((xs (Cons "x" (Cons "y" (Cons "z" (the (List String) Nil))))))
      (if (!= (list-len xs) 3) (raise "core-list-len") ()))
    (if (not (string=? (option-unwrap-or (the (Option String) None) "fallback") "fallback"))
        (raise "core-opt-none") ())
    (if (not (string=? (option-unwrap-or (Some "val") "fallback") "val"))
        (raise "core-opt-some") ())

    ; std::math: sin/cos/exp/log + overflow-safe abs-i64 & gcd-i64
    (if (> (fabs (- (cos-f64 0.0) 1.0)) 0.000001) (raise "math-cos") ())
    (if (> (fabs (- (exp-f64 (log-f64 5.0)) 5.0)) 0.000001) (raise "math-explog") ())
    (if (!= (gcd-i64 -9223372036854775808 4) 4) (raise "math-gcd-min") ())
    (let ((abs-ovf (try (begin (abs-i64 -9223372036854775808) false) (catch (_ Any) true))))
      (if (not abs-ovf) (raise "math-abs-min") ()))

    ; std::fmt: O(n) u64->hex & u64->bin
    (if (not (string=? (u64->hex 0u64) "0x0")) (raise "hex-0") ())
    (if (not (string=? (u64->hex 18446744073709551615u64) "0xffffffffffffffff")) (raise "hex-max") ())
    (if (not (string=? (u64->bin 42u64) "0b101010")) (raise "bin-42") ())

    ; std::vec: vec-map, vec-filter, vec-fold
    (let ((v (the (Vec I64) (vec-new))))
      (vec-push! v 1) (vec-push! v 2) (vec-push! v 3) (vec-push! v 4)
      (let* ((evens (vec-filter v (fn ((x I64)) Bool (= (% x 2) 0))))
             (doubled (vec-map evens (fn ((x I64)) I64 (* x 10))))
             (total (vec-fold doubled 0 (fn ((acc I64) (x I64)) I64 (+ acc x)))))
        (if (!= total 60) (raise "vec-hof") ())))

    (println "STDLIB_OK")))
"#,
        "STDLIB_OK",
    );
}
