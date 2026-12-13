use flisp_common::{DiagnosticBag, OriginTable, SourceMap, SymbolInterner};
use flisp_expand::{ExpandConfig, Expander};
use flisp_ir::{InstOp, IntWidth, Type, TypedModule};
use flisp_opt::{lower_to_ssa, monomorphize_module};
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};
use flisp_types::TypeChecker;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

fn check(src: &str) -> (TypedModule, SymbolInterner, DiagnosticBag) {
    let mut sources = SourceMap::new();
    let file = sources.add_file("bounds.fl", src);
    let mut syms = SymbolInterner::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();
    let forms = flisp_syntax::read_all(file, src, &mut syms, &mut origins, &mut diags);
    let mut expander = Expander::new(ExpandConfig::default(), &mut syms);
    let expanded = expander.expand_module("bounds", &forms, &mut syms, &mut origins, &mut diags);
    assert!(!diags.has_errors(), "{}", diags.render_all(&sources, Some(&origins), Some(&syms)));
    let typed = TypeChecker::new().check_module(&expanded.module, &syms, &mut diags).module;
    (typed, syms, diags)
}

fn assert_type_error(src: &str, call: &str, message: &str) {
    let (_, _, diags) = check(src);
    let diagnostic = diags.items().iter().find(|item| item.message.contains(message))
        .unwrap_or_else(|| panic!("expected {message:?}, got {:?}", diags.items()));
    assert!(diagnostic.labels.iter().any(|label| {
        let span = label.span;
        label.is_primary && src.get(span.start as usize..span.end as usize) == Some(call)
    }), "expected the diagnostic on {call:?}, got {diagnostic:?}");
}

fn run_at(path: &Path, src: &str) -> Result<Value, RuntimeError> {
    NativeRuntime::new(RuntimeConfig::default()).compile_and_run_source("bounds", &path.display().to_string(), src)
}

#[test]
fn unsatisfied_inferred_bound_is_checked_even_when_the_callee_does_not_use_it() {
    assert_type_error(r#"
        (defprotocol (Scored T) (score (-> (T) I64)))
        (defn (require-score (T Scored)) ((x T)) Bool true)
        (defn never-called () Bool (require-score true))
    "#, "(require-score true)", "no implementation of protocol `Scored` for type `Bool`");
}

#[test]
fn generic_bodies_must_declare_transitively_required_bounds() {
    assert_type_error(r#"
        (defprotocol (Scored T) (score (-> (T) I64)))
        (defn (unchecked T) ((x T)) I64 (score x))
    "#, "(score x)", "missing protocol bound `Scored` for type parameter `T`");
    assert_type_error(r#"
        (defprotocol (Scored T) (score (-> (T) I64)))
        (defn (checked (T Scored)) ((x T)) I64 (score x))
        (defn (unchecked X) ((x X)) I64 (checked x))
    "#, "(checked x)", "missing protocol bound `Scored` for type parameter `X`");
}

#[test]
fn result_context_infers_a_bound_without_picking_an_implementation_as_a_default() {
    let defs = r#"
        (defprotocol (Default T) (default-value (-> () T)))
        (defimpl (Default I64) (defn default-value () I64 42))
        (defn (pick (T Default)) () T (default-value))
    "#;
    let src = format!("{defs}\n(defn main () I64 (pick))");
    let result = run_at(Path::new("bounds.fl"), &src);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let src = format!("{defs}\n(defn main () Unit (begin (pick) ()))");
    assert_type_error(&src, "(pick)", "cannot infer type argument for protocol bound `Default`");
}

#[test]
fn overlapping_evidence_is_reported_at_the_constrained_call() {
    assert_type_error(r#"
        (defprotocol (Scored T) (score (-> (T) I64)))
        (defimpl (Scored I64) (defn score (x) x))
        (defimpl (Scored I64) (defn score (x) (+ x 1)))
        (defn (checked (T Scored)) ((x T)) I64 (score x))
        (defn main () I64 (checked 7i64))
    "#, "(checked 7i64)", "ambiguous implementations of protocol `Scored` for type `I64`");
}

#[test]
fn bare_blanket_head_checks_overlap_in_both_declaration_orders() {
    let concrete = "(defimpl (Scored I64) (defn score (x) x))";
    let blanket = "(defimpl (Scored T) (defn score (x) 1))";
    for (first, second) in [(concrete, blanket), (blanket, concrete)] {
        let src = format!("(defprotocol (Scored T) (score (-> (T) I64))) {first} {second}");
        assert_type_error(&src, second, "overlapping implementations of protocol `Scored`");
    }
}

#[test]
fn indexed_heads_dispatch_for_array_lengths_and_specialized_nominal_types() {
    let src = r#"
        (record (Item T) (value T) (code I64))
        (defprotocol (Scored T) (score (-> (T) I64)))
        (defimpl (Scored (Array T 2)) (defn score (x) 10))
        (defimpl (Scored (Array T 3)) (defn score (x) 20))
        (defimpl (Scored (Item T)) (defn score (x) (Item-code x)))
        (defprotocol (Base T) (base-score (-> (T) I64)))
        (defimpl (Base T) (defn base-score (x) 2))
        (defn (add-base T) ((x T) (n I64)) I64 (+ n (base-score x)))
        (defn (checked (T Scored)) ((x T)) I64 (score x))
        (defn main () I64
          (let ((item (make-Item "text" 10)))
            (add-base item
              (+ (checked item)
                 (+ (checked (make-array (Array U8 2) 0))
                    (checked (make-array (Array Bool 3) false)))))))
    "#;
    let result = run_at(Path::new("bounds.fl"), src);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let missing = format!("{src}\n(defn bad () I64 (checked (make-array (Array U8 4) 0)))");
    assert_type_error(&missing, "(checked (make-array (Array U8 4) 0))", "no implementation of protocol `Scored`");
}

#[test]
fn effectful_callable_cannot_satisfy_a_pure_callable_bound() {
    assert_type_error(r#"
        (defprotocol (Invoke T) (invoke (-> (T) I64 ! Pure)))
        (defimpl (Invoke (-> () I64 ! Pure)) (defn invoke (f) (f)))
        (defn (use (T Invoke)) ((f T)) I64 ! Pure (invoke f))
        (defn bad ((f (-> () I64 ! Write))) I64 (use f))
    "#, "(use f)", "no implementation of protocol `Invoke`");
}

#[test]
fn forwarding_through_nominal_types_cannot_erase_callback_effects() {
    assert_type_error(r#"
        (record (Holder F) (callback F))
        (defprotocol (Invoke T) (invoke (-> (T) I64 ! Pure)))
        (defimpl (Invoke (Holder (-> () I64 ! Pure)))
          (defn invoke (holder) ((Holder-callback holder))))
        (defn (use (T Invoke)) ((holder T)) I64 ! Pure (invoke holder))
        (defn forward ((holder (Holder (-> () I64 ! Pure)))) I64 ! Pure (use holder))
        (defn bad ((f (Holder (-> () I64 ! Write)))) I64 (forward f))
    "#, "f", "type mismatch");
}

#[test]
fn callable_effects_distinguish_nested_heads_during_specialization() {
    let src = r#"
        (record (Holder F) (callback F))
        (defprotocol (Invoke T) (invoke (-> (T) I64 ! Write)))
        (defimpl (Invoke (Holder (-> () I64 ! Pure)))
          (defn invoke (holder) ((Holder-callback holder))))
        (defimpl (Invoke (Holder (-> () I64 ! Write)))
          (defn invoke (holder) (+ 1 ((Holder-callback holder)))))
        (defn (use (T Invoke)) ((f T)) I64 (invoke f))
        (defn main () I64
          (let* ((state (cell 0i64))
                 (pure (make-Holder (fn () I64 ! Pure 10)))
                 (effectful (make-Holder (fn () I64 ! Write (begin (cell-set! state 11) 20))))
                 (sum (+ (use pure) (use effectful))))
            (+ sum (cell-get state))))
    "#;
    let result = run_at(Path::new("bounds.fl"), src);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
}

#[test]
fn callback_return_annotation_defines_the_type_used_for_dispatch() {
    let src = r#"
        (defprotocol (Probe T) (probe (-> (T) I64)))
        (defimpl (Probe (-> () I64 ! Write)) (defn probe (f) (f)))
        (defn make () (-> () I64 ! Write) (fn () I64 ! Pure 42))
        (defn main () I64 (probe (make)))
    "#;
    let result = run_at(Path::new("bounds.fl"), src);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
}

#[test]
fn dispatch_uses_a_catch_result_when_the_try_body_cannot_return() {
    let defs = r#"
        (defprotocol (Probe T) (probe (-> (T) I64)))
        (defimpl (Probe (-> () I64 ! Write)) (defn probe (f) (f)))
    "#;
    let src = format!(r#"{defs}
        (defn main () I64
          (probe (try (raise "caught") (catch err (fn () I64 ! Write 42)))))
    "#);
    let result = run_at(Path::new("bounds.fl"), &src);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let src = format!(r#"{defs}
        (defn bad () (-> () I64 ! Pure)
          (try (raise "caught") (catch err (fn () I64 ! Write 42))))
    "#);
    assert_type_error(&src, "(fn () I64 ! Write 42)", "exceeding expected `Pure`");
}

#[test]
fn blanket_evidence_matches_rigid_generic_targets_and_repeated_parameters() {
    let defs = r#"
        (record (Duo L R) (left L) (right R) (code I64))
        (defprotocol (Scored T) (score (-> (T) I64)))
        (defimpl (Scored (Duo T T)) (defn score (x) (Duo-code x)))
        (defn (checked (T Scored)) ((x T)) I64 (score x))
        (defn (via-blanket U) ((x (Duo U U))) I64 (checked x))
    "#;
    let src = format!("{defs}\n(defn main () I64 (via-blanket (make-Duo 20u8 22u8 42)))");
    let result = run_at(Path::new("bounds.fl"), &src);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let src = format!("{defs}\n(defn bad () I64 (checked (make-Duo 20u8 true 42)))");
    assert_type_error(&src, "(checked (make-Duo 20u8 true 42))", "no implementation of protocol `Scored`");
}

struct ModuleDir(PathBuf);
impl ModuleDir {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let path = std::env::temp_dir().join(format!("flisp-bounds-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for ModuleDir {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}

#[test]
fn imported_bounds_use_protocol_identity_not_the_short_name() {
    let dir = ModuleDir::new();
    std::fs::write(dir.0.join("first.fl"), r#"
        (export Score score checked)
        (defn (checked (T Score)) ((x T)) I64 (score x))
        (defprotocol (Score T) (score (-> (T) I64)))
    "#).unwrap();
    std::fs::write(dir.0.join("second.fl"), r#"
        (export Score score)
        (defprotocol (Score T) (score (-> (T) I64)))
    "#).unwrap();
    let root = dir.0.join("bounds.fl");
    let defs = r#"
        (import first a)
        (import second b)
        (defimpl (a::Score I64) (defn score (x) (+ x 1)))
        (defimpl (b::Score I64) (defn score (x) 1))
    "#;
    let good = format!(r#"{defs}
        (defn (through (U a::Score b::Score)) ((x U)) I64
          (let ((score-second b::score))
            (+ (a::checked x) (score-second x))))
        (defn main () I64 (through 40))
    "#);
    let result = run_at(&root, &good);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let bad = format!(r#"{defs}
        (defn (through (U b::Score)) ((x U)) I64 (a::checked x))
    "#);
    let err = run_at(&root, &bad).expect_err("the same short name cannot satisfy a distinct protocol");
    assert!(err.to_string().contains("missing protocol bound `Score` for type parameter `U`"), "{err}");
}

#[test]
fn specialization_lowers_to_a_direct_call_with_a_native_scalar_argument() {
    let (mut typed, mut syms, mut diags) = check(r#"
        (defprotocol (Step T) (step (-> (T) I64)))
        (defimpl (Step I64) (defn step (x) (+ x 1)))
        (defn (advance (T Step)) ((x T)) I64 (+ 1 (step x)))
        (defn main () I64 (advance 40))
    "#);
    assert!(!diags.has_errors(), "{:?}", diags.items());
    let implementation = typed.protocol_impls[0].method_bindings[0].1;
    monomorphize_module(&mut typed, &mut syms, &mut diags);
    assert!(!diags.has_errors(), "{:?}", diags.items());
    let ssa = lower_to_ssa(&typed, &syms);
    let implementation = ssa.functions.iter().find(|f| f.binding_id == implementation).unwrap();
    let scalar = Type::Int(IntWidth::I64);
    assert!(matches!(implementation.params.as_slice(), [(_, ty)] if ty == &scalar));
    assert!(ssa.functions.iter().any(|f| {
        matches!(f.params.as_slice(), [(param, ty)] if ty == &scalar && f.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| inst.ty == scalar && matches!(&inst.op,
                InstOp::CallDirect { func, args } if *func == implementation.id && args.as_slice() == [*param]))
        }))
    }), "expected a direct call forwarding the specialized scalar parameter to the implementation");
}
