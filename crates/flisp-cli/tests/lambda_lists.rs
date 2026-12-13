use flisp_common::{DiagnosticBag, OriginTable, SourceMap, SymbolInterner};
use flisp_expand::{ExpandConfig, Expander};
use flisp_gc::HeapConfig;
use flisp_ir::{InstOp, Intrinsic, SsaModule};
use flisp_opt::{OptConfig, lower_to_ssa, monomorphize_module, optimize_ssa_module, partial_eval_module};
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};
use flisp_syntax::read_all;
use flisp_types::TypeChecker;

fn run(src: &str) -> Result<Value, RuntimeError> {
    NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
        ..RuntimeConfig::default()
    }).compile_and_run_source("lambda-lists", "lambda-lists.fl", src)
}

fn assert_i64(src: &str, expected: i64) {
    let result = run(src);
    assert!(matches!(result, Ok(Value::I64(n)) if n == expected), "{result:?}");
}

fn assert_rejected(src: &str, message: &str) {
    let err = run(src).expect_err("expected a diagnostic");
    assert!(err.to_string().contains(message), "expected {message:?}, got {err}");
}

#[test]
fn defaults_see_earlier_bindings_and_supplied_flags() {
    assert_i64(r#"
        (defn score ((x I64)
                     &optional (y I64 (+ x 10) y?)
                               (z I64 (if y? (+ y 1) (+ y 2)) z?)
                     &rest (extras I64)
                     &key (bias I64 (+ z (as-i64 (buffer-length extras))) bias?)
                          ((:mult m) I64 (if bias? 10 2))) I64
          (+ (* bias m) (if z? 1 0)))
        (defn main () I64
          (+ (score 1) (+ (score 2 3 4 5 6 :bias 7) (score 2 3 4 5 6))))
    "#, 110);
    assert_i64(r#"
        (defn read-default (&optional (a I64 later) (later I64 99)) I64 a)
        (def later 12)
        (defn main () I64 (read-default))
    "#, 12);
}

#[test]
fn keyword_calls_are_ordered_and_use_the_named_function_value_abi() {
    assert_i64(r#"
        (deftype Callable () (-> (I64 &optional I64 &rest I64 &key (:first I64) (:second I64)) I64))
        (defn target ((x I64) &optional (y I64 0) &rest (tail I64)
                       &key (first I64 0) (second I64 0)) I64
          (+ (* x 10000) (+ (* y 1000) (+ (* (buffer-ref tail 0) 100) (+ (* first 10) second)))))
        (defn invoke ((f Callable) (trace (Cell I64))) I64
          (let ((mark (fn ((x I64)) I64
                        (cell-set! trace (+ (* 10 (cell-get trace)) x)) x)))
            ((begin (mark 1) f) (mark 2) (mark 3) (mark 4) :second (mark 5) :first (mark 6))))
        (defn main () I64
          (let ((trace (cell 0)))
            (let ((answer (invoke target trace)))
              (if (= (cell-get trace) 123456) answer 0))))
    "#, 23465);
}

#[test]
fn supplied_heap_values_skip_defaults_and_omitted_slots_survive_gc() {
    assert_i64(r#"
        (defn read ((log (Cell I64)) &optional
                    (s String (begin (cell-set! log 9) "missing") supplied?)) I64
          (if supplied?
              (if (string=? s "given") (+ (cell-get log) 10) 0)
              (if (string=? s "missing") (+ (cell-get log) 20) 0)))
        (defn main () I64
          (let ((log (cell 0))) (+ (read log "given") (read log))))
    "#, 39);
    assert_i64(r#"
        (defn (pick T) ((fallback T) &key (value T fallback seen?)) T
          (if seen? value fallback))
        (defn main () I64 (+ (pick 25 :value 40) (if (pick true) 2 0)))
    "#, 42);
    assert_i64(r#"
        (defn read ((base (ReadSlice I64)) &optional (v (ReadSlice I64) base)) I64 (ref v 0))
        (defn main () I64
          (let ((s (buffer->read-slice (make-buffer 1 42i64)))) (read s)))
    "#, 42);
}

#[test]
fn invalid_lambda_lists_and_keyword_calls_are_rejected_statically() {
    let definition = "(defn f ((x I64) &optional (y I64 0) &key (a I64 0)) I64 (+ x (+ y a)))";
    for (call, diagnostic) in [
        ("(f 1 :a 2 :a 3)", "duplicate keyword argument `:a`"),
        ("(f 1 :absent 2)", "unknown keyword argument `:absent`"),
        ("(f :a 2)", "wrong number of arguments"),
        ("(f 1 2 3)", "wrong number of arguments"),
        ("(f 1 :a true)", "type mismatch"),
        ("(f 1 :a 2 3)", "positional argument cannot follow keyword arguments"),
        ("(f 1 :a)", "requires a value"),
    ] {
        assert_rejected(&format!("{definition} (defn main () I64 {call})"), diagnostic);
    }
    assert_rejected(r#"
        (defn indirect ((f (-> (I64 &key (:allowed I64)) I64))) I64 (f 0 :wrong 1))
        (defn main () I64 0)
    "#, "unknown keyword argument `:wrong`");
    assert_rejected("(defn main (&optional (x I64 true)) I64 x)", "type mismatch");
    assert_rejected("(defn main (&optional (x I64 (begin (cell 0) 1))) I64 ! Pure x)", "exceeding declared `Pure`");
    assert_rejected("(defn main (&key (x I64 y) (y I64 0)) I64 x)", "unbound identifier `y`");
    assert_rejected("(defn main (&rest (xs I64) &optional (x I64 0)) I64 x)", "invalid lambda-list order");
    assert_rejected("(defn main ((x I64) . (xs I64)) I64 x)", "use `&rest`");
}

#[test]
fn dynamic_casts_check_callable_slot_shape_and_effects() {
    let definition = "(defn f (&optional (x I64 0) &key (value I64 1)) I64 (+ x value))";
    for wrong in [
        "(-> (I64 I64) I64)",
        "(-> (I64 &key (:value I64)) I64)",
        "(-> (&optional I64 &key (:renamed I64)) I64)",
    ] {
        let src = format!("{definition} (defn main () Bool (begin (expect {wrong} (box f)) true))");
        let result = run(&src);
        assert!(matches!(result, Err(RuntimeError::TypeMismatch { .. })), "{src}: {result:?}");
    }
    assert_i64(r#"
        (defn f (&key (value I64 1)) I64 ! Pure value)
        (defn unerase ((erased Any)) I64
          ((expect (-> (&key (:value I64)) I64) erased) :value 42))
        (defn main () I64 (unerase (box f)))
    "#, 42);
    let effectful = run(r#"
        (def state (cell 0))
        (defn write (&key (value I64 1)) I64
          (cell-set! state value) value)
        (defn unerase ((erased Any)) I64
          ((expect (-> (&key (:value I64)) I64 ! Pure) erased) :value 42))
        (defn main () I64 (unerase (box write)))
    "#);
    assert!(matches!(effectful, Err(RuntimeError::TypeMismatch { .. })), "{effectful:?}");
}

fn optimized_ssa(src: &str) -> SsaModule {
    let mut sources = SourceMap::new();
    let file = sources.add_file("lambda-lists.fl", src);
    let mut syms = SymbolInterner::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();
    let forms = read_all(file, src, &mut syms, &mut origins, &mut diags);
    let mut expander = Expander::new(ExpandConfig::default(), &mut syms);
    let expanded = expander.expand_module("lambda-lists", &forms, &mut syms, &mut origins, &mut diags);
    let mut typed = TypeChecker::new().check_module(&expanded.module, &syms, &mut diags).module;
    assert!(!diags.has_errors(), "{}", diags.render_all(&sources, Some(&origins), Some(&syms)));
    monomorphize_module(&mut typed, &mut syms, &mut diags);
    assert!(!diags.has_errors(), "{}", diags.render_all(&sources, Some(&origins), Some(&syms)));
    partial_eval_module(&mut typed, &mut syms, 64);
    let mut ssa = lower_to_ssa(&typed, &syms);
    optimize_ssa_module(&mut ssa, &OptConfig::default());
    ssa
}

#[test]
fn rest_buffer_elision_preserves_argument_effects_and_constant_reads() {
    let src = r#"
        (defn len (&rest (xs I64)) I64 (as-i64 (buffer-length xs)))
        (defn at-two (&rest (xs I64)) I64 (buffer-ref xs 2))
        (defn unused (&rest (xs I64)) I64 10)
        (defn tail-read ((v I64)) I64 (at-two 0 0 v))
        (defn main () I64
          (let ((trace (cell 0)))
            (let ((result (+ (len 0 0)
                             (+ (unused (begin (cell-set! trace 7) 0))
                                (at-two 0 0 23)))))
              (+ result (+ (cell-get trace) (tail-read 8))))))
    "#;
    let ssa = optimized_ssa(src);
    for name in ["main", "tail-read"] {
        let function = ssa.functions.iter().find(|f| f.name == name).unwrap();
        assert!(!function.blocks.iter().flat_map(|bb| &bb.insts).any(|inst|
            matches!(inst.op, InstOp::Intrinsic { op: Intrinsic::BufNewZeroed, .. })
        ), "{name}: non-escaping rest buffers must be eliminated");
    }
    assert_i64(src, 50);
}

#[test]
fn local_rest_buffer_updates_promote_in_program_order() {
    let src = r#"
        (defn update (&rest (xs I64)) I64
          (let ((before (buffer-ref xs 0)))
            (buffer-set! xs 0 (+ before 1))
            (buffer-set! xs 0 (+ (buffer-ref xs 0) 3))
            (+ before (buffer-ref xs 0))))
        (defn main () I64 (update 19))
    "#;
    let ssa = optimized_ssa(src);
    let main = ssa.functions.iter().find(|f| f.name == "main").unwrap();
    assert!(!main.blocks.iter().flat_map(|bb| &bb.insts).any(|inst| matches!(inst.op,
        InstOp::Intrinsic { op: Intrinsic::BufNewZeroed, .. }
        | InstOp::CheckedStore { .. } | InstOp::CheckedLoad { .. }
    )), "a private rest pack with fixed-index reads and writes should be promoted");
    assert_i64(src, 42);
}

#[test]
fn local_rest_buffer_writes_survive_continuation_reentry() {
    assert_i64(r#"
        (defn pack (&rest (xs I64)) (Buffer I64) xs)
        (defn main () I64
          (let ((saved (cell (box 0))) (resumed? (cell false)))
            (with-delimiter
              (let ((xs (pack 10)))
                (call/cc (fn ((k (Continuation I64))) I64 (cell-set! saved (box k)) 0))
                (let ((before (buffer-ref xs 0)))
                  (buffer-set! xs 0 42)
                  (if (cell-get resumed?)
                      before
                      (begin (cell-set! resumed? true)
                             ((expect (Continuation I64) (cell-get saved)) 0))))))))
    "#, 42);
}

#[test]
fn escaping_rest_buffers_keep_identity_and_bad_indices_raise() {
    assert_i64(r#"
        (defn escape (&rest (xs I64)) (Buffer I64) xs)
        (defn main () I64
          (let ((a (escape 1)) (b (escape 2)))
            (buffer-set! a 0 40)
            (if (identical? a b) 0 (+ (buffer-ref a 0) (buffer-ref b 0)))))
    "#, 42);
    let result = run(r#"
        (defn bad-index (&rest (xs I64)) I64 (buffer-ref xs 2))
        (defn main () I64 (bad-index 10))
    "#);
    assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index: 2, len: 1 })), "{result:?}");
    let result = run(r#"
        (defn bad-store (&rest (xs I64)) I64 (buffer-set! xs 2 42) 42)
        (defn main () I64 (bad-store 10))
    "#);
    assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index: 2, len: 1 })), "{result:?}");
}

#[test]
fn rest_packing_is_fresh_after_resuming_an_argument_continuation() {
    assert_i64(r#"
        (defn pack (&rest (xs I64)) (Buffer I64) xs)
        (defn main () I64
          (let ((saved (cell (box 0)))
                (old (cell (make-buffer 1 0i64)))
                (resumed? (cell false)))
            (with-delimiter
              (let ((current (pack (call/cc (fn ((k (Continuation I64))) I64
                                              (cell-set! saved (box k))
                                              19)))))
                (if (cell-get resumed?)
                    (let ((first (cell-get old)))
                      (if (identical? first current) 0
                          (+ (buffer-ref first 0) (buffer-ref current 0))))
                    (begin
                      (cell-set! old current)
                      (cell-set! resumed? true)
                      ((expect (Continuation I64) (cell-get saved)) 23)))))))
    "#, 42);
}
