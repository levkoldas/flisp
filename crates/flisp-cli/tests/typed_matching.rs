use flisp_common::{DiagnosticBag, OriginTable, Severity, SourceMap, SymbolInterner};
use flisp_expand::{ExpandConfig, Expander};
use flisp_gc::HeapConfig;
use flisp_ir::{InstOp, SsaModule};
use flisp_opt::{OptConfig, lower_to_ssa, monomorphize_module, optimize_ssa_module};
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};
use flisp_syntax::read_all;
use flisp_types::TypeChecker;

fn run(src: &str) -> Result<Value, RuntimeError> {
    NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
        ..RuntimeConfig::default()
    }).compile_and_run_source("typed_matching", "typed_matching.fl", src)
}

fn rejects(src: &str, message: &str) {
    let error = run(src).expect_err("expected a match diagnostic");
    assert!(error.to_string().contains(message), "expected {message:?}, got {error}");
}

#[test]
fn guards_run_in_source_order_on_pre_guard_structural_snapshots() {
    let result = run(r#"
        (record Item (mut key Bool) (mut value I64))
        (data MaybeItem Empty (Pack Item))
        (defn mutate-and-fail ((item Item) (trace (Cell I64))) Bool
          (begin
            (cell-set! trace (+ (* (cell-get trace) 10) 1))
            (set-Item-key! item true)
            (set-Item-value! item 99)
            false))
        (defn check-snapshot ((item Item) (trace (Cell I64)) (before I64)) Bool
          (begin
            (cell-set! trace (+ (* (cell-get trace) 10) 2))
            (if (Item-key item) (= before 41) false)))
        (defn never-run () Bool (raise "skipped guard ran"))
        (defn main () I64
          (let ((item (make-Item false 41)) (trace (cell 0)))
            (match (Pack item)
              (Empty :when (never-run) -5)
              ((Pack (Item (key true))) -1)
              ((Pack (Item (key false))) :when (mutate-and-fail item trace) -2)
              ((Pack (Item (value before) (key false))) :when (check-snapshot item trace before)
                (+ (+ before (Item-value item)) (* 100 (cell-get trace))))
              ((Pack (Item (key false))) :when (never-run) -3)
              ((Pack (Item (key false))) -4)
              (Empty -6))))
    "#);
    assert!(matches!(result, Ok(Value::I64(1340))), "{result:?}");
}

#[test]
fn shared_guard_false_dispatch_keeps_each_paths_live_snapshot_slots() {
    let result = run(r#"
        (data Choice (Left String) (Right String))
        (record Boxed (mut choice Choice))
        (defn change ((b Boxed)) Bool
          (begin (set-Boxed-choice! b (Left (string-concat "new" " value"))) false))
        (defn old ((b Boxed)) String
          (match b
            (_ :when (change b) "wrong guard")
            ((Boxed (choice (Left s))) s)
            ((Boxed (choice (Right s))) s)))
        (defn main () Bool
          (let ((left (make-Boxed (Left (string-concat "left" " old"))))
                (right (make-Boxed (Right (string-concat "right" " old")))))
            (if (string=? (old left) "left old")
                (string=? (old right) "right old")
                false)))
    "#);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn named_guard_can_raise_without_evaluating_body_or_fallback() {
    let result = run(r#"
        (defn fail-guard () Bool (raise "named guard raised"))
        (defn main () I64
          (match true
            (true :when (fail-guard) 1)
            (_ (raise "unexpected fallback"))))
    "#);
    assert!(matches!(&result, Err(RuntimeError::UserRaised(reason)) if reason.contains("named guard raised")), "{result:?}");
}

#[test]
fn scalar_literals_use_contextual_width_and_value_equality() {
    let result = run(r#"
        (record Scalars (wide U64) (label String) (float F32) (exact BigInt))
        (defn classify ((x Scalars)) I64
          (match x
            ((Scalars (label "payload") (wide 18446744073709551615) (float 0.0) (exact 18446744073709551616)) 7)
            (_ 9)))
        (defn main () I64
          (classify (make-Scalars 18446744073709551615u64 (string-concat "pay" "load") -0.0f32
                                  (big+ 18446744073709551615n 1n))))
    "#);
    assert!(matches!(result, Ok(Value::I64(7))), "{result:?}");
}

#[test]
fn unsuffixed_patterns_can_infer_width_from_the_enclosing_call() {
    let result = run(r#"
        (defn main () I64
          ((fn (value) (match value (255 7) (_ 9))) 255u8))
    "#);
    assert!(matches!(result, Ok(Value::I64(7))), "{result:?}");
}

#[test]
fn destructuring_rejects_bad_bindings_fields_arities_and_literal_types() {
    for (pattern, message) in [
        ("(Envelope (Item (left a) (right a)))", "duplicate binding `a`"),
        ("(Envelope (Item (left _) (left _)))", "duplicate record pattern field `left`"),
        ("(Envelope (Item (missing _)))", "unknown record pattern field `missing`"),
        ("(Envelope (Item left))", "record pattern field must be"),
        ("(Envelope (Item (true _)))", "record pattern field name must be"),
        ("(Envelope _ _)", "variant pattern `Envelope` expects 1 field(s), got 2"),
        ("Envelope", "variant pattern `Envelope` expects 1 field(s), got 0"),
        ("(Envelope (Item (right 256)))", "out of range"),
        ("(Envelope (Item (left \"string\")))", "Bool"),
    ] {
        rejects(&format!(r#"
            (record Item (left Bool) (right U8))
            (data Subject (Envelope Item))
            (defn main () I64 (match (Envelope (make-Item true 0u8)) ({pattern} 1) (_ 2)))
        "#), message);
    }
    rejects("(defn main () I64 (match true (_ :when 1 2) (_ 3)))", "Bool");
    rejects("(defn main () I64 (match true (_ :when true)))", ":when` requires a guard expression");
}

#[test]
fn missing_witnesses_show_nested_cases_and_ignore_guards() {
    rejects(r#"
        (data Chain End (Link Bool Chain))
        (defn main () I64
          (match (Link false (Link true End))
            (End 0)
            ((Link _ End) 1)
            ((Link true (Link _ _)) 2)))
    "#, "missing case `(Link false (Link _ _))`");
    rejects(r#"
        (record Bits (left Bool) (right Bool))
        (defn main () I64
          (match (make-Bits false false)
            ((Bits (left true)) 1)
            ((Bits (right true)) 2)
            ((Bits) :when true 3)))
    "#, "missing case `(Bits (left false) (right false))`");
    rejects("(defn main () I64 (match true (true :when true 1) (false 0)))", "missing case `true`");
    rejects("(defn main () I64 (match 5 (5 1)))", "missing case `0`");
}

#[test]
fn finite_scalar_coverage_counts_only_unguarded_values() {
    let clauses: String = (0..=255).filter(|&n| n != 213)
        .map(|n| format!("({n} {n})\n")).collect();
    let guarded = format!("(defn f ((x U8)) I64 (match x {clauses} (213 :when true 213)))");
    rejects(&guarded, "missing case `213`");
    let exhaustive = format!("(defn f ((x U8)) I64 (match x {clauses} (213 213))) (defn main () I64 (f 213))");
    let result = run(&exhaustive);
    assert!(matches!(result, Ok(Value::I64(213))), "{result:?}");
}

#[test]
fn f32_constructor_rounding_agrees_in_guards_and_redundancy_diagnostics() {
    let source = r#"
        (defn classify ((x F32) (permit Bool)) I64
          (match x
            (16777217.0f32 :when permit 1)
            (16777216.0f32 42)
            (16777217.0f32 2)
            (_ 0)))
        (defn main () I64 (classify 16777216.0f32 false))
    "#;
    let result = run(source);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let (_, diagnostics) = compile(source);
    assert_eq!(diagnostics.items().iter().filter(|d| d.code == Some("W0241")).count(), 1);
}

fn compile(src: &str) -> (SsaModule, DiagnosticBag) {
    let mut sources = SourceMap::new();
    let file = sources.add_file("typed_matching.fl", src);
    let mut syms = SymbolInterner::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();
    let forms = read_all(file, src, &mut syms, &mut origins, &mut diags);
    let mut expander = Expander::new(ExpandConfig::default(), &mut syms);
    let expanded = expander.expand_module("typed_matching", &forms, &mut syms, &mut origins, &mut diags);
    let mut typed = TypeChecker::new().check_module(&expanded.module, &syms, &mut diags).module;
    monomorphize_module(&mut typed, &mut syms, &mut diags);
    assert!(!diags.has_errors(), "{}", diags.render_all(&sources, Some(&origins), Some(&syms)));
    let mut ssa = lower_to_ssa(&typed, &syms);
    optimize_ssa_module(&mut ssa, &OptConfig::default());
    (ssa, diags)
}

#[test]
fn nested_redundancy_is_reported_and_tag_and_payload_loads_are_shared() {
    let (ssa, diags) = compile(r#"
        (record Pair (left Bool) (right Bool))
        (data Choice Empty (Wrap Pair))
        (defn classify ((x Choice)) I64
          (match x
            ((Wrap (Pair (left true))) 1)
            ((Wrap (Pair (left true) (right true))) :when true 2)
            ((Wrap (Pair (left false))) 3)
            (Empty 4)))
    "#);
    assert_eq!(diags.items().iter().filter(|d| d.severity == Severity::Warning && d.code == Some("W0241")).count(), 1);
    let function = ssa.functions.iter().find(|f| f.name == "classify").expect("classify function");
    let instructions = || function.blocks.iter().flat_map(|b| &b.insts).map(|inst| &inst.op);
    assert_eq!(instructions().filter(|op| matches!(op, InstOp::LoadTag(_))).count(), 1);
    assert_eq!(instructions().filter(|op| matches!(op, InstOp::LoadVariantField { .. })).count(), 1);
    assert_eq!(instructions().filter(|op| matches!(op, InstOp::LoadField { .. })).count(), 1);
}
