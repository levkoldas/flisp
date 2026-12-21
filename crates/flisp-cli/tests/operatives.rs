use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};

fn run(source: &str) -> Result<Value, RuntimeError> {
    NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
        ..RuntimeConfig::default()
    }).compile_and_run_source("operatives", "operatives.fl", source)
}

fn expect_42(source: &str) {
    let result = run(source);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
}

#[test]
fn known_operative_respects_effect_order_handlers_and_unselected_operands() {
    expect_42(r#"
        (def run (vau (x skip) env Any
          (let ((code x)) (eval code env))))
        (defn main () I64
          (let ((state (cell 0)))
            (try
              (expect I64 (operate run (capture-environment state)
                (begin (cell-set! state 42) (raise "expected"))
                (begin (cell-set! state -1) (/ 1 0))))
              (catch e (cell-get state)))))
    "#);
}

#[test]
fn dynamic_operative_retains_actual_syntax_and_environment_with_many_operands() {
    expect_42(r#"
        (record Saved (code Syntax) (env Environment))
        (defn choose ((op Operative) (state (Cell I64))) Any
          (operate op (capture-environment state) (/ 1 0) a b c d (cell-get state)))
        (defn main () I64
          (let* ((state (cell 1))
                 (retain (vau (a b c d e last) env Any (box (make-Saved last env))))
                 (saved (expect Saved (choose retain state))))
            (cell-set! state 42)
            (expect I64 (eval (Saved-code saved) (Saved-env saved)))))
    "#);
}

#[test]
fn reflective_lookup_distinguishes_stamped_bindings_from_overlay_names() {
    expect_42(r#"
        (defn read-syntax ((s Syntax) (e Environment)) Any (eval s e))
        (defn read-datum ((d Datum) (e Environment)) Any (eval d e))
        (defn main () I64
          (let* ((x 19) (e (capture-environment x)))
            (env-define! e (string->symbol "x") (box 22))
            (+ (expect I64 (read-syntax (syntax (+ x 1)) e))
               (expect I64 (read-datum 'x e)))))
    "#);
    let denied = run(r#"
        (defn read-syntax ((s Syntax) (e Environment)) Any (eval s e))
        (defn main () I64
          (let ((e (make-environment)) (x 5))
            (env-define! e (string->symbol "x") (box 100))
            (expect I64 (read-syntax (syntax (+ x 1)) e))))
    "#);
    assert!(matches!(denied, Err(RuntimeError::BindingNotExposed(_))), "{denied:?}");
}

#[test]
fn reflected_generic_instances_reuse_host_tags_and_capture_nested_types() {
    expect_42(r#"
        (record (Pair T) (left T) (right T))
        (data (Choice T) Absent (Present T))
        (defn inspect ((s Syntax) (e Environment)) Any (eval s e))
        (defn main () I64
          (let* ((x (make-Pair 19 23)) (y (Present x))
                 (z (make-Pair "a" "b")) (env (capture-environment x y z))
                 (got (expect (Pair I64) (inspect (syntax (match y (Absent x) ((Present v) v))) env))))
            (gc-collect!)
            (if (and (identical? x got) (string=? (expect String (inspect (syntax (Pair-right z)) env)) "b"))
                (+ (Pair-left got) (Pair-right got)) 0)))
    "#);
}

#[test]
fn eval_recovers_concrete_fields_and_reuses_instances_created_by_prior_eval() {
    expect_42(r#"
        (record (Wrap T) (item T))
        (record Source (field (Wrap (Wrap I64))))
        (defn inspect ((s Syntax) (e Environment)) Any (eval s e))
        (defn main () I64
          (let* ((nested (make-Wrap (make-Wrap 42)))
                 (source (make-Source nested))
                 (first (inspect (syntax (make-Wrap (cell (Source-field source))))
                                 (capture-environment source)))
                 (env (capture-environment first)))
            (gc-collect!)
            (let ((result (expect (Wrap (Wrap I64))
                            (inspect (syntax (cell-get (Wrap-item (expect (Wrap (Cell (Wrap (Wrap I64)))) first)))) env))))
              (if (identical? result nested) (Wrap-item (Wrap-item result)) 0))))
    "#);
}

#[test]
fn recursive_generic_capture_rejects_exponential_type_arguments() {
    let result = run(r#"
        (record (Pair A B) (left A) (right B))
        (defn (grow T) ((x T) (n I64)) I64
          (if (= n 0) (expect I64 (eval (syntax x) (capture-environment x)))
                      (grow (make-Pair x x) (- n 1))))
        (defn main () I64 (grow 42 0))
    "#);
    assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(message))
        if message.contains("nominal type expansion exceeds")), "{result:?}");
}

#[test]
fn reflective_closure_keeps_cells_after_eval_returns_and_raises_in_its_caller() {
    expect_42(r#"
        (defn read-syntax ((s Syntax) (e Environment)) Any (eval s e))
        (defn main () I64
          (let* ((state (cell 0))
                 (read (expect (Fn () I64) (read-syntax (syntax (fn () I64 (cell-get state)))
                                                          (capture-environment state)))))
            (cell-set! state 42)
            (try (expect I64 (read-syntax (syntax (raise "expected")) (capture-environment)))
                 (catch e (read)))))
    "#);
}

#[test]
fn dynamically_evaluated_continuation_can_resume_after_eval_returns() {
    expect_42(r#"
        (defn read-syntax ((s Syntax) (e Environment)) Any (eval s e))
        (defn main () I64
          (let ((saved (cell (box 0))) (resumed (cell false)))
            (with-delimiter
              (let ((value (expect I64 (read-syntax
                  (syntax (call/cc (fn ((k (Continuation I64))) I64
                    (cell-set! saved (box k)) 10)))
                  (capture-environment saved)))))
                (if (cell-get resumed) value
                    (begin
                      (cell-set! resumed true)
                      ((expect (Continuation I64) (cell-get saved)) 42)))))))
    "#);
}

#[test]
fn malformed_operative_binders_and_captures_are_rejected_before_execution() {
    for (form, diagnostic) in [
        ("(vau args env Any (box 0))", "proper list of operand parameters"),
        ("(vau (x . tail) env Any (box 0))", "proper list of operand parameters"),
        ("(vau (1) env Any (box 0))", "parameter name must be an identifier"),
        ("(vau (x x) env Any (box 0))", "duplicate parameter name"),
        ("(vau (x) 1 Any (box 0))", "parameter name must be an identifier"),
        ("(vau (env) env Any (box 0))", "duplicate parameter name"),
        ("(capture-environment 1)", "`capture-environment` expects identifiers"),
        ("(capture-environment absent::name)", "cannot capture unbound identifier `absent::name`"),
    ] {
        let result = run(&format!("(def value {form}) (defn main () I64 42)"));
        assert!(
            matches!(&result, Err(RuntimeError::InvalidSyntax(message)) if message.contains(diagnostic)),
            "{form}: {result:?}"
        );
    }
}

#[test]
fn zero_operand_operative_receives_its_environment() {
    expect_42(r#"
        (defn run ((op Operative) (state I64)) I64
          (expect I64 (operate op (capture-environment state))))
        (defn main () I64
          (run (vau () env Any (eval 'state env)) 42))
    "#);
}

#[test]
fn dynamic_syntax_conversion_preserves_context_in_compound_code() {
    expect_42(r#"
        (defn prepare ((op Operative) (x I64)) Any
          (operate op (capture-environment x) x))
        (defn main () I64
          (let ((inspect (vau (code) env Any
                   (let ((roundtrip (datum->syntax code (syntax->datum code)))
                         (compound (datum->syntax code '(+ x 1))))
                     (env-define! env (string->symbol "x") (box 22))
                     (if (and (free-identifier=? code roundtrip)
                              (bound-identifier=? code roundtrip))
                         (box (+ (expect I64 (eval compound env))
                                 (expect I64 (eval 'x env))))
                         (box 0))))))
            (expect I64 (prepare inspect 19))))
    "#);
}

#[test]
fn identifier_comparisons_distinguish_bindings_from_scope_sets() {
    expect_42(r#"
        (defn main () I64
          (let* ((x 10) (outer (syntax x)))
            (let ((same-binding (syntax x)))
              (let ((x 20))
                (if (and (free-identifier=? outer same-binding)
                         (not (bound-identifier=? outer same-binding))
                         (not (free-identifier=? outer (syntax x)))
                         (not (bound-identifier=? outer (syntax x)))
                         (identifier? (syntax module::name))
                         (free-identifier=? (syntax module::name) (syntax module::name))
                         (not (bound-identifier=? (syntax 1) (syntax 1))))
                    42 0)))))
    "#);
}

#[test]
fn staging_preserves_effectful_syntax_operands_and_observable_conversions() {
    expect_42(r#"
        (defn main () I64
          (let* ((x 0) (context (syntax x)) (state (cell 0))
                 (datum-a (syntax->datum context))
                 (datum-b (syntax->datum context))
                 (a (datum->syntax context datum-a))
                 (b (datum->syntax context datum-b)))
            (if (and (free-identifier=? a b)
                     (not (identical? datum-a datum-b))
                     (not (identical? a b))
                     (identifier? (begin (cell-set! state 42) a)))
                (cell-get state)
                0)))
    "#);
}

#[test]
fn syntax_operations_reject_wrong_arguments_and_removed_expand() {
    for (form, diagnostic) in [
        ("(datum->syntax 'x (syntax x))", "type mismatch"),
        ("(syntax->datum)", "expected 1 arguments"),
        ("(identifier? 1)", "expected integer type for literal `1`, found `Syntax`"),
        ("(free-identifier=? (syntax x))", "expected 2 arguments"),
        ("(bound-identifier=? (syntax x) 'y)", "type mismatch"),
        ("(make-environment 1)", "expected 0 arguments"),
        ("(expand (syntax x))", "unbound identifier `expand`"),
    ] {
        let result = run(&format!("(defn main () I64 (begin {form} 42))"));
        assert!(
            matches!(&result, Err(RuntimeError::InvalidSyntax(message)) if message.contains(diagnostic)),
            "{form}: {result:?}"
        );
    }
}

#[test]
fn macro_conversions_reject_inputs_they_cannot_convert() {
    for (body, diagnostic) in [
        ("(syntax->datum 'x)", "`syntax->datum` expects one syntax object"),
        ("(datum->syntax (syntax x) (fn () ()))", "`datum->syntax` expects a datum"),
    ] {
        let result = run(&format!("(defmacro invalid () {body}) (defn main () I64 (invalid))"));
        assert!(
            matches!(&result, Err(RuntimeError::InvalidSyntax(message)) if message.contains(diagnostic)),
            "{body}: {result:?}"
        );
    }
}
