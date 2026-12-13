use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn run_at(path: &Path, src: &str) -> Result<Value, RuntimeError> {
    NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
        ..RuntimeConfig::default()
    }).compile_and_run_source("specialization", &path.display().to_string(), src)
}

fn run(src: &str) -> Result<Value, RuntimeError> {
    run_at(Path::new("specialization.fl"), src)
}

fn assert_error(src: &str, message: &str) {
    let err = run(src).expect_err("program should be rejected");
    assert!(err.to_string().contains(message), "expected {message:?}, got {err}");
}

#[test]
fn forward_recursive_inference_and_function_values_specialize_at_each_type() {
    let result = run(r#"
        (defn main () I64
          (let ((f forward))
            (if (through f true)
                (through f 42)
                0)))
        (defn through (f x) (f x))
        (def forward relay)
        (defn relay (x) (alternate x))
        (defn alternate (x) (if true x (relay x)))
    "#);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
}

#[test]
fn recursive_adts_and_captured_outer_generics_keep_concrete_payloads() {
    let result = run(r#"
        (record (Item T) (mut value T))
        (data (Chain T) End (Link (Item T) (Chain T)))
        (defn (first-or T) ((xs (Chain T)) (fallback T)) T
          (let ((capture (fn (unused) (begin unused fallback))))
            (match xs
              (End (begin (capture false) (capture 9u8)))
              ((Link item End) (Item-value item))
              ((Link _ rest) (first-or rest fallback)))))
        (defn main () I64
          (let ((item (make-Item 41u8)) (big (make-Item 0n)))
            (set-Item-value! item 42u8)
            (set-Item-value! big 1n)
            (if (string=? (first-or (Link (make-Item "ok") End) "bad") "ok")
                (+ (as-i64 (first-or (Link item (Link item End)) 0u8))
                   (first-or End (match big ((Item (value v)) (bigint->i64 v)))))
                0)))
    "#);
    assert!(matches!(result, Ok(Value::I64(43))), "{result:?}");
}

struct ModuleDir(PathBuf);
impl ModuleDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("flisp-specialization-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for ModuleDir {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

#[test]
fn computed_types_and_protocols_resolve_in_their_declaring_module() {
    let dir = ModuleDir::new();
    std::fs::write(dir.0.join("family.fl"), r#"
        (export Measure Wrapped make-wrapped)
        (deftype Wrapped (T (select Bool)) (if select (Private T) (Buffer T)))
        (defprotocol (Measure T) (measure (-> (T) I64)))
        (record (Private T) (item T))
        (defn (make-wrapped T) ((x T)) (Wrapped T true) (make-Private x))
        (defimpl (Measure (Wrapped T true))
          (defn measure ((x (Wrapped T true))) I64 7))
    "#).unwrap();
    std::fs::write(dir.0.join("numeric.fl"), r#"
        (import family f)
        (defimpl (f::Measure I64) (defn measure (x) ( + x 1)))
    "#).unwrap();
    let main = dir.0.join("specialization.fl");
    let result = run_at(&main, r#"
        (import family f)
        (import numeric)
        (deftype Private (T) (Buffer T))
        (deftype Payload () (f::Wrapped String true))
        (defn length-code ((p Payload)) I64 (f::measure p))
        (defn use-measure ((f (Fn (I64) I64))) I64 (f 34))
        (defn main () I64 (+ (length-code (f::make-wrapped "ignored")) (use-measure f::measure)))
    "#);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let hidden = run_at(&main, "(import family f) (defn main ((x (f::Private I64))) Unit ())");
    assert!(hidden.unwrap_err().to_string().contains("unknown type `f::Private`"));
}

#[test]
fn protocol_dispatch_reports_incoherence_and_missing_implementations() {
    assert_error(r#"
        (defprotocol (Probe T) (probe (-> (T) I64)))
        (defn main () I64 (probe true))
    "#, "no implementation of protocol `Probe` for type `Bool`");
    assert_error(r#"
        (defprotocol (Probe T) (probe (-> (T) I64)) (inspect (-> (T) Bool)))
        (defimpl (Probe I64) (defn probe (x) x))
    "#, "missing method `inspect`");
    assert_error(r#"
        (data (Wrapper T) (Wrap T))
        (defprotocol (Probe T) (probe (-> (T) I64)))
        (defimpl (Probe (Wrapper T)) (defn probe (x) 0))
        (defimpl (Probe (Wrapper I64)) (defn probe (x) 1))
    "#, "overlapping implementations of protocol `Probe`");
    assert_error(r#"
        (defprotocol (Probe T) (probe (-> (T) I64 ! Pure)))
        (defimpl (Probe I64) (defn probe ((x String)) I64 0))
    "#, "type mismatch: expected `I64`, found `String`");
    assert_error(r#"
        (defprotocol (Probe T) (probe (-> (T) I64 ! Pure)))
        (defimpl (Probe I64) (defn probe (x) I64 (begin (cell true) x)))
    "#, "exceeding expected `Pure`");
}

#[test]
fn typed_rest_values_pack_arguments_in_order_and_require_concrete_element_types() {
    let result = run(r#"
        (deftype Collect () (Fn (I64 &rest I64) I64))
        (defn collect ((start I64) &rest (xs I64)) I64
          (loop ((i 0usize) (acc start))
            (if (< i (buffer-length xs))
                (recur (+ i 1) (+ (* acc 10) (buffer-ref xs i)))
                acc)))
        (defn main () I64
          (let ((trace (cell 0)) (f collect))
            (let ((next (fn ((x I64)) I64 (cell-set! trace (+ (* (cell-get trace) 10) x)) x)))
              (let ((choose (if (= (cell-get trace) 0) f (fn ((x I64) &rest (xs I64)) I64 x))))
                (+ (+ (choose 4) ((begin (next 1) (the Collect choose)) (next 2) (next 3))) (cell-get trace))))))
    "#);
    assert!(matches!(result, Ok(Value::I64(150))), "{result:?}");
    assert_error("(defn f ((x I64) &rest (xs I64)) I64 x) (defn main () I64 (f))", "expected at least 1");
    assert_error("(defn f (&rest (xs I64)) USize (buffer-length xs)) (defn main () USize (f true))", "type mismatch");
    assert_error("(defn f (&rest (xs I64)) I64 0) (defn main () I64 ! Pure (f))", "exceeding declared `Pure`");
    assert_error("(defn f (&rest xs) USize (buffer-length xs)) (defn main () USize (f))", "cannot specialize unresolved type");
    assert_error(r#"
        (deftype PureRest () (Fn (&rest I64) I64 ! Pure))
        (defn change ((can-write Bool)) PureRest
          (if can-write (fn (&rest (args I64)) I64 0)
                        (fn (&rest (args I64)) I64 (begin (cell 0) 0))))
    "#, "exceeding expected `Pure`");
}

#[test]
fn computed_types_reject_cycles_and_wrong_argument_counts() {
    assert_error("(deftype A () (B I64)) (deftype B (T) (Buffer A))", "cyclic type computation");
    assert_error("(deftype B (T) (Buffer T)) (defn main ((x B)) Unit ())", "expects 1");
    assert_error("(deftype A () (Buffer I64 U8))", "expects 1");
}

#[test]
fn computed_type_arguments_are_normalized_and_recursive_types_can_terminate() {
    let result = run(r#"
        (deftype SquareMatrix (T (n I64))
          (let ((cells (* n n))) (Array T cells)))
        (deftype CountDown (T (n I64))
          (if (= n 0) T (CountDown T (- n 1))))
        (deftype Pick (T (b Bool))
          (if (or b (= (/ 1 0) 0))
              (Array T (if (and false (= (/ 1 0) 0)) 99 16))
              (Pick T b)))
        (defn read-matrix ((matrix (SquareMatrix I64 (let ((side 4)) side)))) I64
          (array-ref matrix 15))
        (defn main () (CountDown I64 10)
          (let ((matrix (make-array (Pick I64 true) 0)))
            (array-set! matrix 15 42)
            (read-matrix matrix)))
    "#);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
}

#[test]
fn compile_time_let_is_parallel_and_lexical() {
    let result = run(r#"
        (deftype Offset ((n I64))
          (let ((n (+ n 1)) (offset n))
            (Array I64 (+ n offset))))
        (defn main () USize
          (array-length (make-array (Offset 3) 1)))
    "#);
    assert!(matches!(result, Ok(Value::USize(7))), "{result:?}");
}

#[test]
fn computed_types_reject_legacy_syntax_and_runtime_inputs() {
    assert_error("(deftype Number I64)", "deftype");
    assert_error("(deftype (ListOf T) (Buffer T))", "deftype");
    assert_error("(deftype Broken ((n I64)) (Array I64 (+ n true)))", "I64");
    assert_error("(deftype Broken (T) (Array T (print 2)))", "compile-time");
    assert_error("(def n 3) (defn f ((x (Array I64 n))) Unit ())", "compile-time");
    assert_error("(deftype A ((n I64)) (Array I64 n)) (defn f ((x (A true))) Unit ())", "I64");
}

#[test]
fn computed_type_evaluation_bounds_invalid_or_excessive_work() {
    assert_error("(deftype Bad () (Array I64 -1))", "array length must not be negative");
    assert_error("(deftype Bad () (Array I64 9223372036854775807))", "native object size limit");
    assert_error("(deftype Bad () (Array I64 (* 9223372036854775807 2)))", "I64 overflow");
    assert_error("(deftype Bad () (Array I64 (% 1 0)))", "division by zero");
    assert_error("(deftype Loop ((n I64)) (Loop (+ n 1))) (deftype Start () (Loop 0))", "expansion depth limit");
    assert_error(r#"
        (record (Pair A B) (left A) (right B))
        (deftype Grow ((n I64))
          (if (= n 0) I64 (Pair (Grow (- n 1)) (Grow (- n 1)))))
        (deftype Huge () (Grow 18))
    "#, "expansion work limit");
}

#[test]
fn specialized_reflective_captures_preserve_lexical_identity() {
    let src = r#"
        (defn (round-trip T) ((x T)) T
          (expect T (eval (syntax x) (capture-environment x))))
        (defn main () I64
          (if (round-trip true) (round-trip 42) 0))
    "#;
    let result = run(src);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
}

#[test]
fn ever_growing_recursive_specialization_is_rejected() {
    assert_error(r#"
        (defn (grow T) ((x T)) I64 (grow (cell x)))
        (defn main () I64 (grow 0))
    "#, "specialization does not converge");
}
