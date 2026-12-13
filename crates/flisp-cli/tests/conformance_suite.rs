use flisp_codegen::verify_elf64;
use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};
use std::process::Command;

fn run_native(src: &str, stress_gc: bool) -> (Result<Value, RuntimeError>, NativeRuntime) {
    let mut rt = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc,
            poison_freed: true,
            ..HeapConfig::default()
        },
        task_id: 1,
        ..RuntimeConfig::default()
    });
    let res = rt.compile_and_run_source("suite", "suite.fl", src);
    (res, rt)
}

#[test]
fn readonly_projections_retain_native_slice_offsets_and_frozen_contents_under_gc() {
    let (res, _) = run_native(r#"
        (defn main () I64
          (let* ((b (make-buffer 4 -1i16))
                 (view (subslice (buffer->slice b) 1 3))
                 (live (buffer->read-slice view))
                 (frozen (buffer->read-slice (freeze-buffer b)))
                 (force-gc (cell 41)))
            (set! view 0 (as-i16 (cell-get force-gc)))
            (buffer-set! b 2 1i16)
            (if (and (= (length live) 2) (= (ref live 0) 41) (= (ref live 1) 1)
                     (= (length frozen) 4) (= (ref frozen 1) -1) (= (ref frozen 2) -1))
                42 1)))
    "#, true);
    assert!(matches!(res, Ok(Value::I64(42))), "got {res:?}");
}

#[test]
fn subslice_checks_the_outer_window_and_rejects_non_slice_operands() {
    for (start, end) in [(2, 1), (1, 3), (0, 4294967297)] {
        let (result, _) = run_native(&format!(r#"
            (defn main () USize
              (let ((view (subslice (buffer->read-slice (make-buffer 8 1i16)) 2 4)))
                (length (subslice view {start} {end}))))
        "#), true);
        assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index, len: 2 }) if index == end), "{result:?}");
    }
    for (expression, diagnostic) in [
        ("(subslice 5 0 1)", "expected integer type for literal"),
        ("(subslice 5i64 0 1)", "requires a Slice or ReadSlice"),
        ("(subslice (make-buffer 5 1i16) 0 1)", "requires a Slice or ReadSlice"),
        ("(subslice (freeze-buffer (make-buffer 5 1i16)) 0 1)", "requires a Slice or ReadSlice"),
    ] {
        let (result, _) = run_native(&format!("(defn main () Unit (begin {expression} ()))"), true);
        assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(message)) if message.contains(diagnostic)),
            "{expression}: {result:?}");
    }
}

#[test]
fn all_contextual_integer_literals_must_fit_their_inferred_width() {
    for (branch, width, out_of_range) in [
        ("256 1", "U8", "256"),
        ("1 256", "U8", "256"),
        ("-1 255", "U8", "-1"),
        ("-129 127", "I8", "-129"),
    ] {
        let (result, _) = run_native(&format!(
            "(defn main () {width} (let ((x (if #t {branch}))) (the {width} x)))"
        ), false);
        let expected = format!("integer literal `{out_of_range}` is out of range for fixed-width type `{width}`");
        assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(message)) if message.contains(&expected)),
            "{branch}: {result:?}");
    }
    for n in ["9223372036854775808", "-9223372036854775809"] {
        let (result, _) = run_native(&format!("(defn main () Bool (= (if #t {n} 1) 1))"), false);
        let expected = format!("integer literal `{n}` is out of range for fixed-width type `I64`");
        assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(message)) if message.contains(&expected)),
            "{n}: {result:?}");
    }
    let (result, _) = run_native("(defn main () I64 (let ((x (if #t 255 0))) (as-i64 (the U8 x))))", false);
    assert!(matches!(result, Ok(Value::I64(255))), "{result:?}");
}

#[test]
fn string_intrinsics_reject_invalid_arity_and_payload_types() {
    for (expr, message) in [
        ("(string-concat \"x\")", "expected 2 arguments, found 1"),
        ("(string-byte-at 0 0)", "expected integer type for literal"),
        ("(string-byte-at \"x\" 0i64)", "USize"),
        ("(string-slice \"x\" 0 1 2)", "expected 3 arguments, found 4"),
        ("(string=? \"x\" #t)", "String"),
        ("(string->bytes #f)", "String"),
    ] {
        let (result, _) = run_native(&format!("(defn main () Unit (begin {expr} ()))"), false);
        assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(text)) if text.contains(message)),
            "{expr}: {result:?}");
    }
}

#[test]
fn try_cast_produces_standard_typed_options_that_survive_collection() {
    let (result, _) = run_native(r#"
        (module suite
          (import std::core (Option Some None))
          (defn inspect ((value Any)) I64
            (let ((text (the (Option String) (try-cast String value))))
              (match text
                (None 1)
                ((Some s)
                 (let ((force-move (cell (string-concat s s))))
                   (if (string=? (cell-get force-move) "🦀🦀") 41 -100))))))
          (defn main () I64 (+ (inspect (box "🦀")) (inspect (box 2)))))
    "#, true);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    let (result, _) = run_native("(defn main () Unit (begin (try-cast I64 (box 1)) ()))", false);
    assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(text)) if text.contains("`std::core` Option type")),
        "{result:?}");
}

#[test]
fn native_numeric_edges_div0_min_overflow_and_shift_trap() {
    let src = r#"
        (defn main () I64
          (let* ((a (+ 10 20))
                 (b (* a 3))
                 (c (let ((x 100)) (+ x b)))
                 (wrapped (+ 9223372036854775807 1)))
            (+ c (if (< wrapped 0) 1 0))))
    "#;
    let (res, _) = run_native(src, false);
    assert!(matches!(res, Ok(Value::I64(191))), "got {:?}", res);

    // Division by zero raises ArithmeticError natively!
    let (r_div0, _) = run_native("(defn main () I64 (/ 10 0))", false);
    assert!(
        matches!(r_div0, Err(RuntimeError::Arithmetic(_))),
        "expected ArithmeticError on div0, got {:?}",
        r_div0
    );

    // Signed I64::MIN / -1 raises ArithmeticError natively!
    let (r_ovf, _) = run_native(
        "(defn main () I64 (/ (+ 9223372036854775807 1) -1))",
        false,
    );
    assert!(
        matches!(r_ovf, Err(RuntimeError::Arithmetic(_))),
        "expected ArithmeticError on MIN/-1, got {:?}",
        r_ovf
    );

    // Out-of-range shift raises ArithmeticError natively!
    let (r_shl, _) = run_native("(defn main () I64 (shl 1 64))", false);
    assert!(
        matches!(r_shl, Err(RuntimeError::Arithmetic(_))),
        "expected ArithmeticError on shl 64, got {:?}",
        r_shl
    );
}

#[test]
fn narrow_integer_wrapping_is_identical_for_folded_and_runtime_values() {
    let (result, _) = run_native(r#"
        (defn main () Bool
          (let* ((offset (as-i64 (args-count)))
                 (i (as-i8 (+ offset 127)))
                 (u (as-u8 (+ offset 255))))
            (and (= (+ 127i8 1i8) -128i8)
                 (= (+ i 1i8) -128i8)
                 (= (+ 255u8 1u8) 0u8)
                 (= (+ u 1u8) 0u8))))
    "#, false);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    for source in ["(defn main () I8 (/ -128i8 -1i8))", "(defn main () U8 (shl 1u8 8u32))"] {
        let (result, _) = run_native(source, false);
        assert!(matches!(result, Err(RuntimeError::Arithmetic(_))), "{source}: {result:?}");
    }
}

#[test]
fn float_self_comparisons_preserve_nan_and_f32_precision() {
    let (result, _) = run_native(r#"
        (defn unordered () F64 ! Pure (/ 0.0f64 0.0f64))
        (defn main () Bool
          (let* ((a (unordered))
                 (b (/ 0.0f32 0.0f32)))
            (and (!= a a)
                 (not (= a a))
                 (not (>= a a))
                 (!= b b)
                 (not (<= b b))
                 (= (+ 1.25f32 1.25f32) 2.5f32)
                 (= (bitcast-f32-u32 (the F32 (fneg 0.0f32))) 2147483648u32)
                 (= (the F32 (sqrt 4.0f32)) 2.0f32))))
    "#, false);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    let (invalid, _) = run_native("(defn main () F32 (% 3.5f32 2.0f32))", false);
    assert!(matches!(invalid, Err(RuntimeError::InvalidSyntax(message)) if message.contains("not defined")));
}

#[test]
fn native_exact_bigint_ieee_signed_zero_and_fma_under_stress_gc() {
    let src = r#"
        (defn bigint-fact ((n I64)) BigInt
          (loop ((i 2) (acc 1n))
            (if (<= i n)
                (recur (+ i 1) (big* acc (i64->bigint i)))
                acc)))

        (defn main () String
          (let* ((f25 (bigint->string (+ (bigint-fact 25) 0n)))
                 (neg0 (fneg 0.0))
                 (neg0-bits (bitcast-f64-u64 neg0))
                 (fma-val (fma 2.0 3.0 4.0)))
            (if (and (= neg0-bits 9223372036854775808u64) (= fma-val 10.0))
                f25
                "FAIL")))
    "#;
    let (res, rt) = run_native(src, true);
    let val = res.expect("native bigint+ieee+fma failed");
    assert_eq!(val.display(&rt.heap, &rt.syms), "\"15511210043330985984000000\"");
}

#[test]
fn native_proper_tail_calls_100k_direct_and_50k_indirect_mutual_recursion() {
    // 1. 100,000 mutual direct tail calls — O(1) native stack via `jmp`!
    let src_direct = r#"
        (defn even-down ((n I64) (acc I64)) I64
          (if (= n 0)
              acc
              (odd-down (- n 1) (+ acc 1))))
        (defn odd-down ((n I64) (acc I64)) I64
          (if (= n 0)
              acc
              (even-down (- n 1) (+ acc 1))))
        (defn main () I64
          (even-down 100000 0))
    "#;
    let (r1, _) = run_native(src_direct, false);
    assert!(matches!(r1, Ok(Value::I64(100000))), "got {:?}", r1);

    // 2. 50,000 mutual indirect closure tail calls — O(1) native stack via `jmp [callee+16]`!
    let src_indirect = r#"
        (defn step ((n I64) (f (Fn (I64) I64))) I64
          (if (= n 0)
              0
              (f (- n 1))))
        (defn main () I64
          (letrec ((go (fn ((k I64)) I64
                         (if (= k 0) 42 (step k go)))))
            (go 50000)))
    "#;
    let (r2, _) = run_native(src_indirect, false);
    assert!(matches!(r2, Ok(Value::I64(42))), "got {:?}", r2);
}

#[test]
fn moving_gc_preserves_mutual_closures_with_different_capture_types() {
    let source = r#"
        (defn main () I64
          (let ((delta 7i64) (threshold 1.5f64))
            (letrec ((left (fn ((n I64)) I64
                             (if (= n 0) delta
                                 (if (right (- n 1) threshold) (+ 35 delta) 0))))
                     (right (fn ((n I64) (a F64)) Bool
                              (>= (left n) (if (= a threshold) delta 100)))))
              (left 2))))
    "#;
    for optimization in [flisp_opt::Optimization::Full, flisp_opt::Optimization::None] {
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..Default::default() },
            ..Default::default()
        });
        runtime.set_optimization(optimization);
        let result = runtime.compile_and_run_source("suite", "typed-captures.fl", source);
        assert!(matches!(result, Ok(Value::I64(42))), "{optimization:?}: {result:?}");
    }
}

#[test]
fn hosted_tail_calls_resize_stack_arguments_without_retaining_frames() {
    let source = r#"
        (defn narrow ((n I64) (result (Cell I64))) I64
          (wide n 1 2 3 4 5 6 7 result))
        (defn weighted ((a I64) (b I64) (c I64) (d I64) (e I64) (f I64) (g I64)) I64
          (+ a (+ (* 2 b) (+ (* 3 c) (+ (* 4 d) (+ (* 5 e) (+ (* 6 f) (* 7 g))))))))
        (defn wide ((n I64) (a I64) (b I64) (c I64) (d I64) (e I64)
                    (f I64) (g I64) (result (Cell I64))) I64
          (if (= n 0)
              (+ (cell-get result) (weighted a b c d e f g))
              (narrow (- n 1) result)))
        (defn apply-wide ((op (Fn (I64 I64 I64 I64 I64 I64 I64 I64 (Cell I64)) I64))
                          (n I64) (result (Cell I64))) I64
          (op n 1 2 3 4 5 6 7 result))
        (defn apply-seven ((op (Fn (I64 I64 I64 I64 I64 I64 I64) I64))) I64
          (+ 1 (op 1 2 3 4 5 6 7)))
        (defn main () I64
          (let ((saved (cell 42)))
            (+ (wide 100000 1 2 3 4 5 6 7 saved)
               (+ (apply-wide wide 50000 saved)
                  (apply-seven weighted)))))
    "#;
    for optimization in [flisp_opt::Optimization::Full, flisp_opt::Optimization::None] {
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        runtime.set_optimization(optimization);
        let result = runtime.compile_and_run_source("suite", "wide.fl", source);
        assert!(matches!(result, Ok(Value::I64(505))), "{optimization:?}: {result:?}");
    }
}

#[test]
fn named_closure_adapters_permute_registers_and_resize_stack_payloads() {
    for n in [5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 17] {
        let params = (1..=n).map(|i| format!("(p{i} I64)")).collect::<Vec<_>>().join(" ");
        let args = (1..=n).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
        let reversed = (1..=n).rev().map(|i| format!("p{i}")).collect::<Vec<_>>().join(" ");
        let signature = "I64 ".repeat(n);
        let sum = (1..=n).fold("0".to_string(), |s, i| format!("(+ (* p{i} {i}) {s})"));
        let source = format!(r#"
            (defn weighted ({params}) I64 {sum})
            (defn reverse ((op (Fn ({signature}) I64)) {params}) I64 (op {reversed}))
            (defn main () I64
              (let ((root (cell 19)))
                (+ (reverse weighted {args})
                   (+ (cell-get root) (reverse (fn ({params}) I64 (+ {sum} (cell-get root))) {args})))))
        "#);
        let expected = 38 + 2 * (1..=n as i64).map(|i| i * (n as i64 + 1 - i)).sum::<i64>();
        for opt in [flisp_opt::Optimization::Full, flisp_opt::Optimization::None] {
            let mut rt = NativeRuntime::new(RuntimeConfig {
                heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
                ..RuntimeConfig::default()
            });
            rt.set_optimization(opt);
            let result = rt.compile_and_run_source("suite", "entries.fl", &source);
            assert!(matches!(result, Ok(Value::I64(x)) if x == expected), "{n} {opt:?}: {result:?}");
        }
    }
}

#[test]
fn native_calls_preserve_arguments_when_growing_past_a_stack_page() {
    let params = (0..700).map(|i| format!("(a{i} I64)")).collect::<Vec<_>>().join(" ");
    let args = (0..700).map(|i| i.to_string()).collect::<Vec<_>>().join(" ");
    let source = format!(
        "(defn wide ({params}) I64 (+ a13 a699)) \
         (defn tail () I64 (wide {args})) \
         (defn main () I64 (+ (wide {args}) (tail)))"
    );
    let mut runtime = NativeRuntime::new(RuntimeConfig::default());
    runtime.set_optimization(flisp_opt::Optimization::None);
    let result = runtime.compile_and_run_source("suite", "stack-pages.fl", &source);
    assert!(matches!(result, Ok(Value::I64(1424))), "{result:?}");
}

#[test]
fn native_multi_shot_delimited_continuation_with_shared_cell_under_stress_gc() {
    // Native stack-copying multi-shot `call/cc` inside `with-delimiter` running with STRESS GC ON!
    let src = r#"
        (defn main () I64
          (let ((saved (cell (box 0)))
                (count (cell 0))
                (log (cell 0)))
            (with-delimiter
              (let ((v (call/cc
                         (fn ((k (Continuation I64)))
                           (cell-set! saved (box k))
                           10))))
                (cell-set! count (+ (cell-get count) v))
                (if (< (cell-get log) 2)
                    (begin
                      (cell-set! log (+ (cell-get log) 1))
                      (let ((k (expect (Continuation I64) (cell-get saved))))
                        (k 5)))
                    (cell-get count))))))
    "#;
    let (res, _) = run_native(src, true);
    assert!(matches!(res, Ok(Value::I64(20))), "got {:?}", res);
}

#[test]
fn packed_reduction_preserves_effects_outside_the_loop() {
    let source = r#"
        (defn total ((xs (ReadSlice U64))) U64
          (println "enter")
          (loop ((i 0) (acc 7u64))
            (if (< i (length xs))
                (recur (+ i 1) (+ acc (+ (* 3 (ref xs i)) 1)))
                (begin (println "exit") acc))))
        (defn main () U64
          (total (buffer->read-slice (make-buffer 9 2u64))))
    "#;
    let (result, runtime) = run_native(source, true);
    assert!(matches!(result, Ok(Value::U64(70))), "{result:?}");
    assert_eq!(runtime.stdout.concat(), "enter\nexit\n");
}

#[test]
fn packed_signed_zero_floor_preserves_wrapping_and_odd_tails() {
    let samples = [0, 499, 500, 501, 0x8000_0000_0000_0000, 0x7fff_ffff_ffff_ffff, u64::MAX];
    let mut source = r#"
        (def runtime-if (vau (test yes no) env Any
          (if (expect Bool (eval test env)) (eval yes env) (eval no env))))
        (defn positive ((x I64)) I64
          (expect I64 (operate runtime-if (capture-environment x) (< x 0) 0 x)))
        (defn shifted ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 11u64))
              (if (< i n)
                  (recur (+ i 1) (+ acc (as-u64 (positive (- (as-i64 (ref xs i)) 500)))))
                  acc))))
        (defn multiplied ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0usize) (acc 11u64))
              (if (< i n)
                  (let ((v (+ (* 8589934597 (as-i64 (ref xs i))) 17)))
                    (recur (+ i 1) (+ acc (as-u64 (if (<= 0 v) v 0)))))
                  acc))))
        (defn main () Bool
          (let ((data (make-buffer 8 0u64)))
    "#.to_owned();
    use std::fmt::Write;
    for (i, value) in samples.into_iter().enumerate() {
        writeln!(source, "(buffer-set! data {} {value}u64)", i + 1).unwrap();
    }
    source.push_str("(let ((view (buffer->read-slice data))) (and ");
    for n in 0..=samples.len() {
        for (name, scale, bias) in [
            ("shifted", 1u64, 0u64.wrapping_sub(500)),
            ("multiplied", 8589934597, 17),
        ] {
            let expected = samples[..n].iter().fold(11u64, |acc, &x| {
                let v = x.wrapping_mul(scale).wrapping_add(bias) as i64;
                acc.wrapping_add(v.max(0) as u64)
            });
            writeln!(source, "(= ({name} (subslice view 1 {})) {expected}u64)", n + 1).unwrap();
        }
    }
    source.push_str("))))");
    let (res, _) = run_native(&source, true);
    assert!(matches!(res, Ok(Value::Bool(true))), "got {res:?}");
}

#[test]
fn packed_transform_keeps_partial_stores_before_a_bounds_failure() {
    let source = r#"
        (defn forward ((dst (Slice U64)) (src (ReadSlice U64))) Unit
          (let ((n (length src)))
            (loop ((i 0))
              (if (< i n)
                  (begin (set! dst i (+ (* 3 (ref src i)) 1)) (recur (+ i 1)))
                  ()))))
        (defn reverse ((dst (Slice U64)) (src (ReadSlice U64))) Unit
          (loop ((i (length src)))
            (if (> i 0)
                (let ((j (- i 1)))
                  (set! dst j (+ (* 3 (ref src j)) 1))
                  (recur j))
                ())))
        (defn main () Bool
          (let* ((src (buffer->read-slice (make-buffer 17 4u64)))
                 (one (make-buffer 9 5u64))
                 (two (make-buffer 9 5u64))
                 (valid (make-buffer 17 0u64))
                 (forward-trapped (try (begin (forward (buffer->slice one) src) false) (catch e true)))
                 (reverse-trapped (try (begin (reverse (buffer->slice two) src) false) (catch e true))))
            (forward (buffer->slice valid) src)
            (and forward-trapped reverse-trapped
                 (= (buffer-ref valid 16) 13)
                 (loop ((i 0usize))
                   (if (< i 9)
                       (and (= (buffer-ref one i) 13) (= (buffer-ref two i) 5) (recur (+ i 1)))
                       true)))))
    "#;
    let (result, _) = run_native(source, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn native_dynamic_extent_lca_hook_ordering_123234() {
    // Exact LCA trace: 1=enter-outer, 2=enter-inner, 3=exit-inner, 4=exit-outer -> 123234!
    let src = r#"
        (defn main () I64
          (let ((trace (cell 0))
                (saved (cell (box 0)))
                (jumped (cell false)))
            (let ((log (fn ((d I64))
                         (cell-set! trace (+ (* (cell-get trace) 10) d)))))
              (with-delimiter
                (with-extent
                  (fn () (log 1))
                  (fn ()
                    (let ((v (with-extent
                               (fn () (log 2))
                               (fn ()
                                 (call/cc
                                   (fn ((k (Continuation I64)))
                                     (cell-set! saved (box k))
                                     10)))
                               (fn () (log 3)))))
                      (if (not (cell-get jumped))
                          (begin
                            (cell-set! jumped true)
                            (let ((k (expect (Continuation I64) (cell-get saved))))
                              (k 20)))
                          v)))
                  (fn () (log 4))))
              (cell-get trace))))
    "#;
    let (res, _) = run_native(src, true); // Even under STRESS GC!
    assert!(
        matches!(res, Ok(Value::I64(123234))),
        "expected exact native LCA trace 123234, got {:?}",
        res
    );
}

#[test]
fn native_expired_delimiter_and_protected_resource_and_try_unwind() {
    // 1. Expired delimiter raises RuntimeError::ExpiredDelimiter!
    let src_expired = r#"
        (defn main () I64
          (let ((saved (cell (box 0))))
            (with-delimiter
              (call/cc (fn ((k (Continuation I64)))
                (cell-set! saved (box k))
                0)))
            (let ((k (expect (Continuation I64) (cell-get saved))))
              (k 99))))
    "#;
    let (r_exp, _) = run_native(src_expired, false);
    assert!(
        matches!(r_exp, Err(RuntimeError::ExpiredDelimiter)),
        "expected ExpiredDelimiter, got {:?}",
        r_exp
    );

    // 2. Protected resource rejects continuation capture across boundary!
    let src_prot = r#"
        (defn main () I64
          (with-delimiter
            (with-resource
              (fn () ())
              (fn ()
                (call/cc (fn ((k (Continuation I64))) (k 42))))
              (fn () ()))))
    "#;
    let (r_prot, _) = run_native(src_prot, false);
    assert!(
        matches!(r_prot, Err(RuntimeError::ProtectedExtentCapture)),
        "expected ProtectedExtentCapture, got {:?}",
        r_prot
    );

    // 3. Inner delimiter wholly inside protected resource IS allowed!
    let src_inner_ok = r#"
        (defn main () I64
          (with-resource
            (fn () ())
            (fn ()
              (with-delimiter
                (call/cc (fn ((k (Continuation I64))) (k 42)))))
            (fn () ())))
    "#;
    let (r_ok, _) = run_native(src_inner_ok, false);
    assert!(matches!(r_ok, Ok(Value::I64(42))), "got {:?}", r_ok);

    // 4. Native `try`/`raise` unwinds dynamic extents in LIFO order before running handler!
    let src_try = r#"
        (defn main () I64
          (let ((trace (cell 0)))
            (let ((log (fn ((d I64))
                         (cell-set! trace (+ (* (cell-get trace) 10) d)))))
              (let ((res (try
                           (with-extent
                             (fn () (log 1))
                             (fn ()
                               (with-extent
                                 (fn () (log 2))
                                 (fn () (raise "boom"))
                                 (fn () (log 3))))
                             (fn () (log 4)))
                           (catch e (begin (log 5) 99)))))
                (+ (* (cell-get trace) 100) res)))))
    "#;
    let (r_try, _) = run_native(src_try, true);
    // Trace: 1 (enter outer), 2 (enter inner), 3 (exit inner on unwind), 4 (exit outer on unwind), 5 (catch) -> 12345 * 100 + 99 = 1234599!
    assert!(matches!(r_try, Ok(Value::I64(1234599))), "got {:?}", r_try);
}

#[test]
fn native_dynamic_unknown_operative_vau_and_native_eval_and_binding_exposure() {
    // Unknown operative passed dynamically: skips `(/ 1 0)`, evaluates `run-twice` TWICE via
    // 100%-native optimized `eval`, observing shared Cell mutation!
    let src = r#"
        (defn call-op ((op Operative) (c (Cell I64))) I64
          (expect I64
            (operate op (capture-environment c)
              (/ 1 0)
              (begin (cell-set! c (+ (cell-get c) 10)) (cell-get c)))))

        (defn main () I64
          (let ((dup-second
                  (vau (skip-me run-twice) env Any
                    (let ((a (expect I64 (eval run-twice env)))
                          (b (expect I64 (eval run-twice env))))
                      (box (+ a b)))))
                (c (cell 5)))
            (call-op dup-second c)))
    "#;
    let (res, _) = run_native(src, false);
    assert!(matches!(res, Ok(Value::I64(40))), "got {:?}", res);

    // Unexposed binding inside compound syntax MUST fail with BindingNotExposed!
    let bad_src = r#"
        (def eval-op
          (vau (expr) env Any
            (eval expr env)))

        (defn main () I64
          (let ((x 10) (secret 99))
            (expect I64
              (operate eval-op (capture-environment x) (+ x secret)))))
    "#;
    let (r_bad, _) = run_native(bad_src, false);
    assert!(
        matches!(r_bad, Err(RuntimeError::BindingNotExposed(_))),
        "expected BindingNotExposed, got {:?}",
        r_bad
    );

    // Local shadow inside eval MUST succeed!
    let ok_shadow_src = r#"
        (def eval-op
          (vau (expr) env Any
            (eval expr env)))

        (defn main () I64
          (let ((x 10) (secret 99))
            (expect I64
              (operate eval-op (capture-environment x)
                (let ((secret 5)) (+ x secret))))))
    "#;
    let (r_ok, _) = run_native(ok_shadow_src, false);
    assert!(matches!(r_ok, Ok(Value::I64(15))), "got {:?}", r_ok);
}

#[test]
fn native_records_sum_match_buffers_and_sse2_slice_call() {
    let src = r#"
        (data Opt
          (None)
          (Some I64))

        (defn sum-u64 ((xs (ReadSlice U64))) U64
          (let ((n (length xs)))
            (loop ((i 0) (acc 0))
              (if (< i n)
                  (recur (+ i 1) (+ acc (ref xs i)))
                  acc))))

        (defn unwrap-or ((o Opt) (def I64)) I64
          (match o
            ((Some x) x)
            ((None) def)))

        (defn main () I64
          (let ((b (make-buffer 100 0u64)))
            (loop ((i 0))
              (if (< i 100)
                  (begin (buffer-set! b i (+ (as-u64 i) 1u64)) (recur (+ i 1)))
                  ()))
            (let ((s (sum-u64 (buffer->read-slice b)))
                  (a (unwrap-or (Some 10) 0))
                  (z (unwrap-or (None) 7)))
              (+ (as-i64 s) (+ a z)))))
    "#;
    let (res, _) = run_native(src, true);
    // sum(1..=100) = 5050 + 10 + 7 = 5067!
    assert!(matches!(res, Ok(Value::I64(5067))), "got {:?}", res);
}

#[test]
fn native_sse2_byte_scan_accepts_slice_views_and_first_class_calls() {
    let src = r#"
        (import std::buffer)
        (defn invoke ((f (-> ((ReadSlice U8) U8) U64)) (xs (ReadSlice U8)) (needle U8)) U64
          (f xs needle))
        (defn main () Bool
          (let* ((bytes (make-buffer 66 42u8))
                 (view (subslice (buffer->read-slice bytes) 1 66))
                 (empty (subslice view 65 65)))
            (buffer-set! bytes 0 10u8)
            (buffer-set! bytes 64 10u8)
            (and (= (byte-count view 42u8) 64u64)
                 (= (invoke byte-count view 10u8) 1u64)
                 (= (invoke byte-count empty 42u8) 0u64))))
    "#;
    let (result, _) = run_native(src, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn byte_sum_agrees_with_scalar_sum_across_unaligned_chunks_and_tails() {
    let source = r#"
        (import std::buffer)
        (defn run-sum ((f (Fn ((ReadSlice U8)) U64)) (bytes (ReadSlice U8))) U64 (f bytes))
        (defn main () Bool
          (let* ((owner (make-buffer 134 255u8)) (bytes (buffer->read-slice owner)))
            (buffer-set! owner 2 17u8)
            (loop ((n 0usize))
              (if (= n 132) true
                  (let* ((view (subslice bytes 1 (+ n 1)))
                         (expected (- (* (as-u64 n) 255u64) (if (> n 1) 238u64 0u64))))
                    (if (and (= (byte-sum view) expected) (= (run-sum byte-sum view) expected))
                        (recur (+ n 1))
                        false))))))
    "#;
    for optimization in [flisp_opt::Optimization::Full, flisp_opt::Optimization::None] {
        let mut runtime = NativeRuntime::new(RuntimeConfig::default());
        runtime.set_optimization(optimization);
        let result = runtime.compile_and_run_source("suite", "byte-sum.fl", source);
        assert!(matches!(result, Ok(Value::Bool(true))), "{optimization:?}: {result:?}");
    }
}

#[test]
fn cli_end_to_end_build_compile_link_inspect_and_test() {
    let bin = env!("CARGO_BIN_EXE_flisp");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tmp = std::env::temp_dir();
    let elf_x64 = tmp.join("flisp_e2e_x64.elf");
    let elf_arm = tmp.join("flisp_e2e_arm64.elf");
    let pkg_path = tmp.join("flisp_e2e_buf.flpkg");
    let linked_path = tmp.join("flisp_e2e_linked.elf");
    let app_path = tmp.join("flisp_e2e_app.fl");
    std::fs::write(&app_path, "(defn main () I64 0)").unwrap();

    // 1. Build standalone ELF and compile an independent object.
    let st1 = Command::new(bin)
        .current_dir(root)
        .arg("build")
        .arg(&app_path)
        .args(["--target", "x86_64-linux"])
        .arg("-o")
        .arg(&elf_x64)
        .output()
        .unwrap();
    assert!(st1.status.success(), "{}", String::from_utf8_lossy(&st1.stderr));
    let info_x64 = verify_elf64(&std::fs::read(&elf_x64).unwrap()).unwrap();
    assert_eq!(info_x64.machine, 62);
    let object = Command::new(bin).arg("compile").arg(&app_path)
        .args(["--target", "x86_64-linux", "-o"]).arg(&pkg_path).output().unwrap();
    assert!(object.status.success(), "{}", String::from_utf8_lossy(&object.stderr));

    // 2. flisp build for aarch64-linux
    let st2 = Command::new(bin)
        .current_dir(root)
        .arg("build")
        .arg(&app_path)
        .args(["--target", "aarch64-linux", "-o"])
        .arg(&elf_arm)
        .output()
        .unwrap();
    assert!(st2.status.success(), "{}", String::from_utf8_lossy(&st2.stderr));
    let info_arm = verify_elf64(&std::fs::read(&elf_arm).unwrap()).unwrap();
    assert_eq!(info_arm.machine, 183);

    // 3. flisp inspect
    let st3 = Command::new(bin)
        .current_dir(root)
        .args(["inspect", "stdlib/buffer.fl", "--effects", "--layouts"])
        .output()
        .unwrap();
    assert!(st3.status.success(), "{}", String::from_utf8_lossy(&st3.stderr));

    // 4. flisp test stdlib
    let st4 = Command::new(bin)
        .current_dir(root)
        .args(["test", "stdlib"])
        .output()
        .unwrap();
    assert!(st4.status.success(), "{}", String::from_utf8_lossy(&st4.stderr));
    let link = Command::new(bin)
        .arg("link")
        .arg(&pkg_path)
        .args(["--target", "x86_64-linux", "--entry", "flisp_e2e_app::main", "-o"])
        .arg(&linked_path)
        .output()
        .unwrap();
    assert!(link.status.success(), "{}", String::from_utf8_lossy(&link.stderr));
    let info = verify_elf64(&std::fs::read(&linked_path).unwrap()).unwrap();
    assert!(info.has_flisp_roots && info.has_flisp_desc);
    if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
        assert!(Command::new(&linked_path).status().unwrap().success());
    }

}

#[test]
fn native_with_scratch_and_protected_capture_and_tiny_full_opt_eval() {
    // 1. Native `with-scratch` scoped pointer-free arena computes sum cleanly under stress GC!
    let src_scratch = r#"
        (defn main () U64
          (with-scratch (tmp U64 8)
            (loop ((i 0))
              (if (< i 8)
                  (begin
                    (scratch-set! tmp i (* (+ (as-u64 i) 1u64) 10u64))
                    (recur (+ i 1)))
                  ()))
            (loop ((i 0) (acc 0u64))
              (if (< i 8)
                  (recur (+ i 1) (+ acc (scratch-ref tmp i)))
                  acc))))
    "#;
    let (r_scr, _) = run_native(src_scratch, true);
    // 10+20+30+40+50+60+70+80 = 360
    assert!(matches!(r_scr, Ok(Value::U64(360))), "got {:?}", r_scr);

    // 2. Capturing `call/cc` across `with-scratch` raises `ProtectedExtentCapture`!
    let src_prot_scratch = r#"
        (defn main () I64
          (with-delimiter
            (with-scratch (tmp U64 4)
              (call/cc (fn ((k (Continuation I64))) (k 7))))))
    "#;
    let (r_prot, _) = run_native(src_prot_scratch, false);
    assert!(
        matches!(r_prot, Err(RuntimeError::ProtectedExtentCapture)),
        "expected ProtectedExtentCapture across with-scratch, got {:?}",
        r_prot
    );

    // 3. Tiny runtime `eval` expressions run through the FULL native optimizer pipeline!
    let src_tiny = r#"
        (def runtime-eval-op
          (vau (form) env
            (eval form env)))
        (defn run-tiny ((op Operative) (x I64)) I64
          (expect I64 (operate op (capture-environment x) (+ (* x 3) 4))))
        (defn main () I64
          (run-tiny runtime-eval-op 12))
    "#;
    let (r_tiny, _) = run_native(src_tiny, true);
    assert!(matches!(r_tiny, Ok(Value::I64(40))), "got {:?}", r_tiny);
}

#[test]
fn native_deep_structural_equality_across_strings_records_sums_buffers_bigints_and_any() {
    let src = r#"
        (record Person (name String) (age I64))
        (data Opt (ONone) (OSome Person))
        (defn main () I64
          (let* ((s1 (string-concat "fl" "isp"))
                 (s2 (string-concat "fli" "sp"))
                 (p1 (make-Person s1 7))
                 (p2 (make-Person s2 7))
                 (p3 (make-Person s2 8))
                 (o1 (OSome p1))
                 (o2 (OSome p2))
                 (o3 (OSome p3))
                 (b1 (make-buffer 3 10))
                 (b2 (make-buffer 3 10))
                 (bi1 (big+ (i64->bigint 1000) (i64->bigint 234)))
                 (bi2 (i64->bigint 1234))
                 (a1 (box p1))
                 (a2 (box p2)))
            (if (and (equal? s1 s2)
                (and (not (identical? s1 s2))
                (and (equal? p1 p2)
                (and (not (equal? p1 p3))
                (and (equal? o1 o2)
                (and (not (equal? o1 o3))
                (and (equal? b1 b2)
                (and (equal? bi1 bi2)
                     (equal? a1 a2)))))))))
                1
                0)))
    "#;
    let (res, _) = run_native(src, true);
    assert!(matches!(res, Ok(Value::I64(1))), "got {:?}", res);
}

#[test]
fn native_multifile_imports_macros_types_aliased_selective_and_cycle_detection() {
    let dir = std::env::temp_dir().join("flisp_mod_test_e2e");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Library module exporting a record, a macro, and functions (plus a private helper!)
    std::fs::write(
        dir.join("geo.fl"),
        r#"
        (module geo
          (export Vec2 vec2-dot double-it)
          (record Vec2 (x I64) (y I64))
          (defmacro double-it (expr)
            (quasisyntax (+ (unsyntax expr) (unsyntax expr))))
          (defn private-mul ((a I64) (b I64)) I64 (* a b))
          (defn vec2-dot ((a Vec2) (b Vec2)) I64
            (+ (private-mul (Vec2-x a) (Vec2-x b))
               (private-mul (Vec2-y a) (Vec2-y b)))))
        "#,
    )
    .unwrap();

    // Consumer module importing `geo` (bare + aliased) and `std::fmt` (selective)!
    let app_path = dir.join("app.fl");
    let app_src = r#"
        (module app
          (import geo)
          (import std::fmt (u64->hex))
          (defn main () String
            (let* ((a (make-Vec2 3 4))
                   (b (make-Vec2 5 6))
                   (d (double-it (vec2-dot a b))))
              (string-concat (i64->string d) (string-concat ":" (u64->hex 255u64))))))
    "#;
    std::fs::write(&app_path, app_src).unwrap();

    let mut rt = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc: true,
            poison_freed: true,
            ..HeapConfig::default()
        },
        ..RuntimeConfig::default()
    });
    let res = rt.compile_and_run_source("app", &app_path.display().to_string(), app_src);
    let val = res.expect("multi-file import failed");
    assert_eq!(val.display(&rt.heap, &rt.syms), "\"78:0xff\"");

    // Verify cyclic import detection reports E0110!
    std::fs::write(dir.join("cyc_a.fl"), "(module cyc_a (import cyc_b) (def a 1))").unwrap();
    std::fs::write(dir.join("cyc_b.fl"), "(module cyc_b (import cyc_a) (def b 2))").unwrap();
    let cyc_src = std::fs::read_to_string(dir.join("cyc_a.fl")).unwrap();
    let mut rt2 = NativeRuntime::new(RuntimeConfig::default());
    let cyc_res = rt2.compile_and_run_source(
        "cyc_a",
        &dir.join("cyc_a.fl").display().to_string(),
        &cyc_src,
    );
    match cyc_res {
        Err(RuntimeError::InvalidSyntax(msg)) => {
            assert!(msg.contains("cyclic"), "expected cycle diagnostic, got: {msg}");
        }
        other => panic!("expected cyclic import error, got {:?}", other),
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn utf8_templates_and_numeric_edges_under_collection() {
    let (result, _) = run_native(r#"
        (module format_edges
          (import std::vec)
          (import std::fmt)
          (defn main () Bool
            (let ((args (the (Vec String) (vec-new))))
              (vec-push! args "λ")
              (and (string=? (fmt-template "{{{}}}" args) "{λ}")
                   (string=? (fmt-template "{}" args) "λ")
                   (string=? (fmt-template "plain" args) "plain")
                   (string=? (fmt-template "{{}}" args) "{}")
                   (string=? (i64->hex -9223372036854775808i64) "-0x8000000000000000")
                   (string=? (u64->hex 18446744073709551615u64) "0xffffffffffffffff")
                   (string=? (f64->fixed -0.0 2) "-0.00")
                   (string=? (f64->fixed 2.5 0) "2")
                   (try (begin (fmt-template "{}{}" args) false) (catch (_ Any) true))
                   (try (begin (fmt-template "}" args) false) (catch (_ Any) true))))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn native_stdlib_vec_map_string_fmt_and_json_roundtrip_under_stress_gc() {
    let src = r#"
        (module stdlib_e2e
          (import std::vec)
          (import std::map)
          (import std::string)
          (import std::fmt)
          (import std::json)
          (defn main () String
            ; 1. Grow a packed vector past the first two capacities, sort, sum.
            (let ((v (the (Vec I64) (vec-new))))
              (loop ((i 20))
                (if (> i 0)
                    (begin (vec-push! v i) (recur (- i 1)))
                    ()))
              (vec-sort! v)
              (let ((vsum (vec-i64-sum v))
                    (v0 (vec-get v 0)))
                ; 2. Resize maps with both reference and scalar key layouts.
                (let ((sm (the (HashMap String I64) (hash-map-new)))
                      (im (the (HashMap I64 I64) (hash-map-new))))
                  (loop ((i 0))
                    (if (< i 20)
                        (begin
                          (hash-map-set! sm (string-concat "k" (i64->string i)) (* i 10))
                          (hash-map-set! im i (* i i))
                          (recur (+ i 1)))
                        ()))
                  (hash-map-delete! sm "k5")
                  (let* ((k19 (hash-map-get sm "k19"))
                         (has5 (hash-map-has? sm "k5"))
                         (sq12 (hash-map-get-or im 12 -1))
                         ; 3. String split / replace / fmt
                         (parts (string-split "a,b,c" ","))
                         (joined (vec-str-join parts "|"))
                         (hex (u64->hex 48879u64)) ; 0xbeef
                         ; 4. JSON parse + query + stringify + re-parse!
                         (doc (json-parse "{\"name\":\"flisp\",\"ver\":2,\"ok\":true,\"arr\":[10,20]}"))
                         (jname (json-as-str (json-obj-get doc "name")))
                         (jver (json-as-num (json-obj-get doc "ver")))
                         (jok (json-as-bool (json-obj-get doc "ok")))
                         (serialized (json-stringify doc))
                         (reparsed (json-parse serialized))
                         (jname2 (json-as-str (json-obj-get reparsed "name")))
                         (jarr-ok (match (json-obj-get reparsed "arr")
                                    ((JArr arr) (= (json-as-num (vec-get arr 1)) 20))
                                    (_ false))))
                    (cond
                      ((!= vsum 210) "bad vector sum")
                      ((!= v0 1) "bad vector sort")
                      ((!= k19 190) "lost string key")
                      (has5 "deleted key found")
                      ((!= sq12 144) "lost integer key")
                      ((not (string=? joined "a|b|c")) "bad string join")
                      ((not (string=? (fmt-vec parts) "[a, b, c]")) "bad vector format")
                      ((not (string=? hex "0xbeef")) "bad hex")
                      ((not (string=? jname "flisp")) "bad JSON name")
                      ((not (string=? jname2 "flisp")) "bad JSON round trip")
                      ((not (and (= jver 2) (and jok jarr-ok))) "bad JSON fields")
                      (else "STDLIB_ALL_OK"))))))))
    "#;
    let (res, rt) = run_native(src, true);
    let val = res.expect("stdlib e2e failed");
    assert_eq!(val.display(&rt.heap, &rt.syms), "\"STDLIB_ALL_OK\"");
}

#[test]
fn native_multicore_spawn_task_channels_and_zero_copy_frozen_buffer() {
    let src = r#"
        (defn main () I64
          (let* ((ch (make-channel 8))
                 (buf (make-buffer 4 10u64))
                 (fb (freeze-buffer buf))
                 (t1 (spawn-task (fn ()
                       (let* ((rs (frozen->read-slice fb))
                              (sum (+ (ref rs 0) (+ (ref rs 1) (+ (ref rs 2) (ref rs 3))))))
                         (channel-send! ch (as-i64 sum))
                         (channel-send! ch 100)
                         (as-i64 sum)))))
                 (t2 (spawn-task (fn ()
                       (let ((a (channel-recv! ch))
                             (b (channel-recv! ch)))
                         (+ a b)))))
                 (r1 (await t1))
                 (r2 (await t2)))
            (channel-close! ch)
            (+ r1 r2)))
    "#;
    let (res, _) = run_native(src, false);
    // r1 = 40, r2 = 40 + 100 = 140 -> 180
    assert!(matches!(res, Ok(Value::I64(180))), "got {:?}", res);
}

#[test]
fn reference_bearing_frozen_buffers_keep_snapshots_and_sharing_across_gc_and_isolates() {
    let source = r#"
        (def global (FrozenBuffer String) (freeze-buffer (make-buffer 1 (string-concat "G" "C"))))
        (defn main () I64
          (let* ((owner (make-buffer 2048 (string-concat "snap" "shot")))
                 (frozen (freeze-buffer owner))
                 (view (subslice (frozen->read-slice frozen) 1 3))
                 (big (freeze-buffer (make-buffer 2 (+ 100000000000000000000n 13n))))
                 (out (the (Channel (FrozenBuffer String)) (make-channel 1))))
            (buffer-set! owner 1 "changed")
            (gc-collect!)
            (let ((worker (spawn-task (fn ()
                            (let ((from-worker (frozen->read-slice frozen)))
                              (gc-collect!)
                              (channel-send! out frozen)
                              (if (and (string=? (ref from-worker 1) "snapshot")
                                       (string=? (ref (frozen->read-slice global) 0) "GC")
                                       (equal? (ref (frozen->read-slice big) 1) 100000000000000000013n))
                                  40 0))))))
              (let* ((answer (await worker)) (returned (channel-recv! out)))
                (gc-collect!)
                (let ((returned-view (frozen->read-slice returned)))
                  (+ answer
                     (if (and (string=? (ref view 0) "snapshot")
                              (string=? (ref returned-view 127) "snapshot")
                              (identical? (ref returned-view 127) (ref returned-view 2047))
                              (equal? returned frozen))
                         2 0)))))))
    "#;
    for optimization in [flisp_opt::Optimization::Full, flisp_opt::Optimization::None] {
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        runtime.set_optimization(optimization);
        let result = runtime.compile_and_run_source("suite", "frozen-transfer.fl", source);
        assert!(matches!(result, Ok(Value::I64(42))), "{optimization:?}: {result:?}");
    }
}

#[test]
fn typed_catches_preserve_the_original_payload_and_only_run_the_matching_handler() {
    let source = r#"
      (record Fault (message String))
      (defn fail () I64 (raise (make-Fault "original")))
      (defn main () I64
        (let ((phase (cell 0)))
          (try
            (try
              (with-extent (fn () (cell-set! phase 1)) fail
                           (fn () (cell "collection point") (cell-set! phase 2)))
              (catch (mismatch I64) (cell-set! phase 99) mismatch))
            (catch (fault Fault)
              (if (and (= (cell-get phase) 2) (string=? (Fault-message fault) "original")) 42 0)))))
    "#;
    for optimization in [flisp_opt::Optimization::Full, flisp_opt::Optimization::None] {
        let mut runtime = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        runtime.set_optimization(optimization);
        let result = runtime.compile_and_run_source("suite", "typed-catch.fl", source);
        assert!(matches!(result, Ok(Value::I64(42))), "{optimization:?}: {result:?}");
        let result = runtime.compile_and_run_source("uncaught", "typed-miss.fl",
            "(defn main () I64 (try (raise \"original\") (catch (n I64) n)))");
        assert!(matches!(result, Err(RuntimeError::UserRaised(ref msg)) if msg.contains("original")), "{result:?}");
    }
}

#[test]
fn fixed_width_arithmetic_rejects_missing_and_extra_operands() {
    for (expression, message) in [
        ("(+ 20 21 1)", "expected 2 arguments, found 3"),
        ("(* 42)", "expected 2 arguments, found 1"),
        ("(bit-not 1 2)", "expected 1 arguments, found 2"),
    ] {
        let source = format!("(defn main () I64 {expression})");
        let (result, _) = run_native(&source, false);
        assert!(result.as_ref().is_err_and(|error| error.to_string().contains(message)), "{result:?}");
    }
}

#[test]
fn hosted_buffers_reject_unaddressable_sizes_without_wrapping() {
    for expression in [
        "(make-buffer 2305843009213693952usize 7u64)",
        "(the (Buffer U64) (make-zeroed-buffer 2305843009213693951usize))",
        "(the (Buffer U8) (make-zeroed-buffer 18446744073709551615usize))",
    ] {
        let source = format!("(defn main () USize (buffer-length {expression}))");
        let (result, _) = run_native(&source, true);
        assert!(matches!(result, Err(RuntimeError::Arithmetic(ref text))
            if text.contains("packed allocation size exceeds addressable memory")), "{result:?}");
    }
}

#[test]
fn native_os_io_filesystem_env_process_args_and_loopback_tcp() {
    let dir = std::env::temp_dir().join("flisp_os_io_e2e");
    let _ = std::fs::remove_dir_all(&dir);
    let dir_str = dir.display().to_string().replace('\\', "/");

    let src = format!(
        r#"
        (defn main () String
          (let* ((base "{dir_str}")
                 (fpath (string-concat base "/hello.txt"))
                 (bpath (string-concat base "/raw.bin")))
            ; 1. Env vars + CLI argv
            (env-set! "FLISP_E2E_TEST_VAR" "hello-env")
            (let ((ev (if (env-has? "FLISP_E2E_TEST_VAR") (env-get "FLISP_E2E_TEST_VAR") "missing"))
                  (ac (args-count))
                  (a1 (args-get 1)))
              ; 2. Filesystem operations
              (dir-create! base)
              (file-write fpath "line1\n")
              (file-append fpath "line2")
              (let* ((txt (file-read fpath))
                     (sz (file-size fpath))
                     (bytes (string->bytes "ABC"))
                     (_ (file-write-bytes bpath bytes))
                     (rbytes (file-read-bytes bpath))
                     (rstr (bytes->string rbytes))
                     (entries (dir-list base))
                     (dlen (buffer-length entries))
                     ; 3. Real loopback TCP server (spawned native task) <-> client (main thread)!
                     (listener (tcp-listen "127.0.0.1:19876"))
                     (srv (spawn-task (fn ()
                            (let* ((conn (tcp-accept listener))
                                   (req (tcp-read conn 64))
                                   (_ (tcp-write conn (string-concat "ECHO:" req))))
                              (handle-close! conn)
                              req))))
                     (cli (tcp-connect "127.0.0.1:19876"))
                     (_ (tcp-write cli "ping-flisp"))
                     (resp (tcp-read cli 64))
                     (_ (handle-close! cli))
                     (srv-got (await srv)))
                (handle-close! listener)
                (file-delete! base)
                (if (and (string=? ev "hello-env")
                    (and (= ac 2)
                    (and (string=? a1 "arg-one")
                    (and (string=? txt "line1\nline2")
                    (and (= sz 11u64)
                    (and (string=? rstr "ABC")
                    (and (= dlen 2)
                    (and (string=? srv-got "ping-flisp")
                         (string=? resp "ECHO:ping-flisp")))))))))
                    "OS_TCP_OK"
                    resp)))))
        "#
    );

    let mut rt = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig::default(),
        task_id: 1,
        stream_stdout: false,
        argv: vec!["prog.fl".into(), "arg-one".into()],
    });
    let val = rt
        .compile_and_run_source("os_io_e2e", "os_io_e2e.fl", &src)
        .expect("OS/TCP e2e failed");
    assert_eq!(val.display(&rt.heap, &rt.syms), "\"OS_TCP_OK\"");
}

#[test]
fn standalone_static_linux_elf64_with_embedded_runtime_and_rodata_and_bss() {
    let bin = env!("CARGO_BIN_EXE_flisp");
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap();
    let tmp = std::env::temp_dir();
    let src_path = tmp.join("flisp_static_elf_app.fl");
    let elf_x64 = tmp.join("flisp_static_elf_app_x64.elf");
    let elf_arm = tmp.join("flisp_static_elf_app_unsupported_arm64.elf");

    std::fs::write(
        &src_path,
        r#"
        (module static_app
          (import std::string)
          (record Msg (text String) (code I64))
          (defn main () I64
            (let* ((m (make-Msg (string-concat "HELLO_STATIC_FLISP_" "ELF64") 0))
                   (_ (println (Msg-text m))))
              (try
                (Msg-code m)
                (catch e 1)))))
        "#,
    )
    .unwrap();

    // 1. x86_64-linux static ELF64 with embedded Linux syscall runtime + .rodata + .bss
    let st_x64 = Command::new(bin)
        .current_dir(root)
        .args(["build"])
        .arg(&src_path)
        .args(["--target", "x86_64-linux", "-o"])
        .arg(&elf_x64)
        .output()
        .unwrap();
    assert!(
        st_x64.status.success(),
        "x64 build failed:\n{}",
        String::from_utf8_lossy(&st_x64.stderr)
    );
    let bytes_x64 = std::fs::read(&elf_x64).unwrap();
    let info_x64 = verify_elf64(&bytes_x64).unwrap();
    assert_eq!(info_x64.machine, 62);
    assert_eq!(info_x64.phnum, 4, "expected 3 PT_LOAD segments (.bss RW, .text RX, .rodata R) + PT_GNU_STACK (NX)");
    assert!(info_x64.sections.contains(&".rodata".to_string()));
    assert!(info_x64.sections.contains(&".bss".to_string()));
    // Confirm string literals are embedded directly inside `.rodata`!
    assert!(
        bytes_x64
            .windows(b"HELLO_STATIC_FLISP_".len())
            .any(|w| w == b"HELLO_STATIC_FLISP_"),
        "expected string literal in static ELF64 .rodata"
    );

    // The ARM64 static backend now builds full managed ELF64 executables with strings, records, and syscalls.
    let st_arm = Command::new(bin)
        .current_dir(root)
        .args(["build"])
        .arg(&src_path)
        .args(["--target", "aarch64-linux", "-o"])
        .arg(&elf_arm)
        .output()
        .unwrap();
    assert!(
        st_arm.status.success(),
        "AArch64 managed build failed: {}",
        String::from_utf8_lossy(&st_arm.stderr)
    );
    let bytes_arm = std::fs::read(&elf_arm).unwrap();
    let info_arm = flisp_codegen::verify_elf64(&bytes_arm).unwrap();
    assert_eq!(info_arm.machine, 183); // EM_AARCH64
    assert!(info_arm.has_flisp_meta);
    assert!(info_arm.has_flisp_desc);
    assert!(info_arm.has_flisp_roots);
    assert!(info_arm.sections.contains(&".rodata".to_string()));
    assert!(info_arm.sections.contains(&".bss".to_string()));
    assert!(
        bytes_arm
            .windows(b"HELLO_STATIC_FLISP_".len())
            .any(|w| w == b"HELLO_STATIC_FLISP_"),
        "expected string literal in AArch64 static ELF64 .rodata"
    );
}

#[test]
fn expanded_stdlib_core_collections_codecs_json_time_process_test() {
    let src = r#"
        (module stdlib_expanded_e2e
          (import std::core)
          (import std::protocol)
          (import std::buffer)
          (import std::math)
          (import std::string)
          (import std::json)
          (import std::collections)
          (import std::time)
          (import std::process)
          (import std::test)
          (defn main () I64
            (let* ((xs (Cons 1 (Cons 2 (Cons 3 Nil))))
                   (ys (list-map xs (fn ((x I64)) I64 (* x 10))))
                   (zs (list-filter ys (fn ((x I64)) Bool (> x 15))))
                   (sum (list-fold zs 0 (fn ((a I64) (b I64)) I64 (+ a b)))))
              (assert-eq-i64 sum 50 "list-map/filter/fold"))
            (let ((o (option-map (Some 21) (fn ((x I64)) I64 (* x 2)))))
              (assert-true (option-is-some? o) "option-is-some")
              (assert-eq-i64 (option-unwrap-or o 0) 42 "option-map"))
            (assert-eq-str (to-string 12i32) "12" "Display I32")
            (assert-eq-str (to-string ()) "()" "Display Unit")
            (let* ((buf (the (Buffer U8) (make-zeroed-buffer 16)))
                   (sl (buffer->slice buf))
                   (rsl (buffer->read-slice buf)))
              (write-u16-be! sl 0 4660u16)
              (write-u32-le! sl 2 305419896u32)
              (write-u64-be! sl 6 1234567890123456789u64)
              (assert-eq-u64 (as-u64 (read-u16-be rsl 0)) 4660u64 "u16-be")
              (assert-eq-u64 (as-u64 (read-u32-le rsl 2)) 305419896u64 "u32-le")
              (assert-eq-u64 (read-u64-be rsl 6) 1234567890123456789u64 "u64-be"))
            (assert-eq-i64 (lcm-i64 12 18) 36 "lcm-i64")
            (assert-eq-str (string-pad-right (string-trim-left "  hi") 4 "_") "hi__" "pad-right")
            (let ((j (json-parse "{\"msg\":\"a\\nb\\u0041\",\"ok\":true,\"n\":-42,\"arr\":[null,false]}")))
              (assert-eq-str (json-as-str (json-obj-get j "msg")) "a\nbA" "json unicode")
              (assert-eq-i64 (json-as-num (json-obj-get j "n")) -42 "json neg")
              (let ((rt (json-parse (json-stringify j))))
                (assert-eq-str (json-as-str (json-obj-get rt "msg")) "a\nbA" "json roundtrip")))
            (let ((hs (the (HashSet String) (hash-set-new))))
              (hash-set-add! hs "alpha")
              (hash-set-add! hs "beta")
              (hash-set-add! hs "alpha")
              (assert-eq-u64 (as-u64 (hash-set-len hs)) 2u64 "hash-set-len")
              (assert-true (hash-set-remove! hs "alpha") "hash-set-remove"))
            (let ((dq (the (Deque I64) (deque-new))))
              (deque-push-back! dq 2)
              (deque-push-front! dq 1)
              (deque-push-back! dq 3)
              (assert-eq-i64 (deque-pop-front! dq) 1 "deque-front")
              (assert-eq-i64 (deque-pop-back! dq) 3 "deque-back")
              (assert-eq-i64 (deque-pop-front! dq) 2 "deque-last"))
            (let ((sb (sb-new)))
              (sb-push! sb "hello")
              (sb-push! sb " flisp")
              (assert-eq-str (sb-build sb) "hello flisp" "StringBuilder"))
            (let ((t0 (monotonic-now-ns)))
              (assert-true (> t0 0u64) "monotonic-now-ns")
              (assert-true (>= (elapsed-ns t0) 0u64) "elapsed-ns"))
            (assert-true (>= (cli-argc) 0) "cli-argc")
            0))
    "#;
    let (res, rt) = run_native(src, true);
    let val = res.expect("expanded stdlib e2e failed");
    assert_eq!(val.display(&rt.heap, &rt.syms), "0");
}
