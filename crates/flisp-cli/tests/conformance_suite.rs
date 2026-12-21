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
                 (value 41))
            (gc-collect!)
            (set! view 0 (as-i16 value))
            (buffer-set! b 2 1i16)
            (if (and (= (length live) 2) (= (ref live 0) 41) (= (ref live 1) 1)
                     (= (length frozen) 4) (= (ref frozen 1) -1) (= (ref frozen 2) -1))
                42 1)))
    "#, true);
    assert!(matches!(res, Ok(Value::I64(42))), "got {res:?}");
}

#[test]
fn reductions_preserve_window_bounds_seed_effect_order_and_live_owners() {
    for (expr, index, len) in [
        ("(reduce-ordered (subslice (buffer->slice b) 5 2))", 2, 6),
        ("(reduce-fast (subslice (buffer->read-slice b) 0 4294967297) 3i16)", 4294967297, 6),
        ("(reduce-ordered (subslice (subslice (buffer->read-slice b) 1 3) 1 3))", 3, 2),
    ] {
        let (result, _) = run_native(&format!("(defn main () I16 (let ((b (make-buffer 6 2i16))) {expr}))"), true);
        assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index: i, len: n }) if (i, n) == (index, len)),
                "{expr}: {result:?}");
    }
    let (result, _) = run_native(r#"
        (defn sum ((s (ReadSlice I64)) (low USize) (end USize) (seed I64)) I64
          (reduce-ordered (subslice s low end) seed))
        (defn main () Bool
          (let* ((b (make-buffer 47 3i64)) (s (subslice (buffer->read-slice b) 1 45))
                 (f (freeze-buffer b)) (live (make-buffer 1 "alive")))
            (try (reduce-fast (subslice (buffer->slice b) 1 48) (begin (buffer-set! b 2 99) 0))
                 (catch (_ String) 0))
            (gc-collect!)
            (and (= (sum s 1 44 71) 200)
                 (= (reduce-ordered (subslice s 44 44) 123) 123)
                 (= (reduce-fast (subslice (buffer->read-slice f) 2 47)) 135)
                 (= (reduce-ordered (subslice (buffer->slice b) 1 5)
                                    (begin (buffer-set! b 2 19) (gc-collect!) 1)) 29)
                 (= (try (sum s 0 45 0) (catch (_ String) 42)) 42)
                 (string=? (buffer-ref live 0) "alive"))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    for expr in ["(reduce-ordered (make-buffer 17 true))", "(reduce-fast (make-buffer 5 \"bad\"))"] {
        let (result, _) = run_native(&format!("(defn main () Unit (begin {expr} ()))"), true);
        assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(msg)) if msg.contains("reduction requires")), "{result:?}");
    }
}

#[test]
fn packed_windows_preserve_error_order_before_side_effects() {
    for (body, index, len) in [
        ("(slice-copy! (subslice (buffer->slice a) 5 2) (subslice (buffer->read-slice b) 0 8))", 2, 6),
        ("(slice-copy! (subslice (buffer->slice a) 0 1) (subslice (buffer->read-slice b) 0 8))", 8, 7),
        ("(slice-copy! (subslice (buffer->slice a) 1 3) (subslice (buffer->read-slice b) 2 6))", 4, 2),
        ("(slice-fill! (subslice (buffer->slice a) 3 4294967297) 1u8)", 4294967297, 6),
        ("(bytes->string (subslice (subslice (buffer->read-slice b) 2 5) 0 4))", 4, 3),
        ("(bytes->string (subslice (buffer->read-slice b) 7 6))", 6, 7),
        ("(equal? (subslice (buffer->slice a) 4 3) (subslice (buffer->slice b) 1 8))", 3, 6),
    ] {
        let source = format!(r#"
            (defn main () Unit
              (let ((a (make-buffer 6 65u8)) (b (make-buffer 7 66u8)))
                {body} ()))
        "#);
        let (result, _) = run_native(&source, true);
        assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index: i, len: n }) if (i, n) == (index, len)),
                "{body}: {result:?}");
    }
    let (result, _) = run_native(r#"
        (defn main () Bool
          (let ((b (make-buffer 6 97u8)))
            (try (slice-fill! (subslice (buffer->slice b) 1 7)
                              (begin (buffer-set! b 0 90u8) 88u8))
              (catch (_ String) ()))
            (try (slice-copy! (subslice (buffer->slice b) 0 1) (subslice (buffer->read-slice b) 2 4))
              (catch (_ String) ()))
            (string=? (bytes->string b) "aaaaaa")))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn transient_windows_preserve_aliases_and_root_owners_through_relocation() {
    for stress in [false, true] {
        let (result, _) = run_native(r#"
            (defn main () Bool
              (let* ((b (make-buffer 10 255u8)) (s (buffer->slice b))
                     (alias (buffer->read-slice s)) (fresh (buffer->slice b)))
                (slice-fill! (subslice s 1 7) 65u8)
                (set! fresh 1 66u8)
                (slice-copy! (subslice s 2 8) (subslice alias 1 7))
                (let* ((snap (freeze-buffer b))
                       (raw (bytes->string (subslice (buffer->read-slice b) 0 9)))
                       (valid (bytes->string (subslice (frozen->read-slice snap) 1 8)))
                       (sub (subslice fresh 1 8)))
                  (slice-copy! (subslice fresh 1 7) (subslice s 2 8))
                  (gc-collect!)
                  (and (not (identical? s fresh)) (= (ref alias 1) 66u8) (= (ref sub 1) 65u8)
                       (string=? raw "�BBAAAAA�") (string=? valid "BBAAAAA")
                       (string=? (bytes->string (subslice sub 0 7)) "BAAAAAA")
                       (string=? (bytes->string (subslice (buffer->slice b) 10 10)) "")))))
        "#, stress);
        assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
        let (result, _) = run_native(r#"
            (defn main () Bool
              (let ((dst (make-buffer 4096 "old")))
                (gc-collect!)
                (let* ((young (string-concat "yo" "ung")) (src (make-buffer 35 young))
                       (snapshot (freeze-buffer src)))
                  (slice-copy! (subslice (buffer->slice dst) 1021 1056)
                               (subslice (frozen->read-slice snapshot) 1 35))
                  (slice-fill! (subslice (buffer->slice dst) 4093 4096) young)
                  (gc-collect!)
                  (and (string=? (buffer-ref dst 1020) "old") (string=? (buffer-ref dst 1055) "old")
                       (identical? (buffer-ref dst 1021) (buffer-ref dst 4095))
                       (string=? (buffer-ref dst 1054) "young")))))
        "#, stress);
        assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    }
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
fn borrowed_string_consumers_validate_before_shortcuts_and_preserve_diagnostics() {
    for (body, ty, index, len) in [
        (r#"(string-starts-with? (string-slice s 1 3) "")"#, "Bool", 3, 7),
        (r#"(string-contains? (string-slice s 1 2) "λ")"#, "Bool", 2, 7),
        (r#"(string-index-of (string-slice s 3 8) "x")"#, "I64", 8, 7),
        (r#"(string-index-of (string-slice s 2 6) "")"#, "I64", 6, 7),
        ("(string=? (string-slice s 4 2) (string-slice s 1 9))", "Bool", 2, 7),
        ("(equal? s (string-slice s 1 1))", "Bool", 1, 7),
        ("(let* ((a (string-slice s 1 3)) (b (string-slice s 2 9))) (string=? b a))", "Bool", 3, 7),
        ("(string->i64 (string-trim (string-slice s 0 4294967297)))", "I64", 4294967297, 7),
        ("(string-byte-len (string-slice s 4 5))", "USize", 5, 7),
        ("(string-byte-at (string-slice s 2 4) 2)", "U8", 2, 2),
        ("(string-byte-at (string-slice s 1 4) 2)", "U8", 4, 7),
        ("(buffer-ref (string->bytes (string-slice s 2 4)) 2)", "U8", 2, 2),
        ("(buffer-ref (string->bytes (string-slice s 1 4)) 2)", "U8", 4, 7),
        ("(buffer-length (string->bytes (string-slice s 1 2)))", "USize", 2, 7),
        ("(buffer-ref (string->bytes s) 4294967297)", "U8", 4294967297, 7),
        ("(string-concat (string-slice s 0 1) (string-slice s 1 5))", "String", 1, 7),
        ("(string-char-count (string-slice (string-slice s 2 4) 0 3))", "USize", 3, 2),
    ] {
        let source = format!(r#"(defn main () {ty} (let ((s "λa\x00界")) {body}))"#);
        let (result, _) = run_native(&source, true);
        assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index: i, len: n }) if (i, n) == (index, len)),
            "{body}: {result:?}");
    }
    let (result, _) = run_native(r#"(defn main () F64 (string->f64 (string-slice "! bad ?" 1 6)))"#, true);
    assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(msg)) if msg == "cannot parse `bad` as F64"), "{result:?}");
    let (result, _) = run_native(r#"
        (defn main () Bool
          (let ((s "λ+5") (held (make-buffer 1 "alive")))
            (try (string=? (string-slice s 1 2) (begin (buffer-set! held 0 "changed") s))
                 (catch (_ String) false))
            (let ((caught (try (string=? (string-slice s 1 2) s) (catch (_ String) true))))
              (gc-collect!)
              (and caught (string=? (buffer-ref held 0) "alive") (string=? s "λ+5")))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn borrowed_text_tracks_each_origin_through_compaction_and_keeps_escaping_results_fresh() {
    let (result, _) = run_native(r##"
        (defn main () Bool
          (let* ((s (string-concat "! λ" "\x00界 ?"))
                 (t (string-concat "#" "  -17  !"))
                 (a (string-slice s 2 8)) (b (string-slice s 2 8))
                 (out (string-concat
                        (string-concat (string-concat (string-slice s 2 5) (string-slice t 3 6))
                                       (string-concat ":" (u64->string 77u64)))
                        (string-concat (string-concat (string-trim (string-slice s 5 9)) (string-slice s 2 4))
                                       (string-concat (string-slice t 4 6) "!"))))
                 (copy (string->bytes (string-trim (string-slice s 1 9))))
                 (sym (string->symbol (string-slice s 5 8))))
            (gc-collect!)
            (and (not (identical? a b)) (identical? a a) (string=? a b)
                 (string=? out "λ\x00-17:77界λ17!") (string=? (bytes->string copy) a)
                 (string=? (symbol->string sym) "界") (not (string=? s (string-slice s 2 8)))
                 (string=? (string-slice s 2 4) (string-slice s 2 4))
                 (not (equal? (string-slice s 2 4) (string-slice s 5 8)))
                 (string=? (string-slice s 8 8) "") (string-contains? "!λ?" (string-slice s 2 4))
                 (string<? (string-slice s 2 4) (string-slice s 5 8))
                 (string-starts-with? (string-trim (string-slice s 1 9)) "λ")
                 (string-ends-with? (string-slice s 2 8) (string-slice s 5 8))
                 (= (string-index-of (string-slice s 2 8) (string-slice s 5 8)) 3)
                 (= (string-char-count (string-slice s 2 8)) 3usize)
                 (= (string-byte-len (string-trim (string-slice s 1 9))) 6usize)
                 (= (string-byte-at (string-slice s 2 8) 2) 0u8)
                 (= (string->i64 (string-trim (string-slice t 1 8))) -17)
                 (= (string->f64 (string-slice "x　-1.5e2　y" 1 13)) -150.0))))
    "##, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn dynamic_decimal_windows_preserve_signed_zero_overflow_and_utf8_errors() {
    let (result, _) = run_native(r#"
        (defn read-int ((s String) (i USize) (j USize)) I64 (string->i64 (string-slice s i j)))
        (defn read-float ((s String) (i USize) (j USize)) F64 (string->f64 (string-slice s i j)))
        (defn check ((s String) (n I64)) Bool
          (let* ((line (string-concat "λ!99999999" s)) (end (string-byte-len line)))
            (and (= (string->i64 s) n) (= (string->f64 s) (int->float n))
                 (= (read-int line 11usize end) n) (= (read-float line 11usize end) (int->float n)))))
        (defn main () Bool
          (and (check "0" 0) (check "09" 9) (check "123" 123) (check "9999" 9999)
               (check "12345" 12345) (check "987654" 987654) (check "1234567" 1234567)
               (check "99999999" 99999999) (check "123456789" 123456789) (check "　-42 " -42)
               (check "+12345678" 12345678) (check "-99999999" -99999999) (check "-0" 0)
               (check "-987654321" -987654321) (check "+1234567890123456" 1234567890123456)
               (check "-9999999999999999" -9999999999999999) (check "9007199254740993" 9007199254740993)
               (= (read-float "λ-1234567.89012345e+02" 2usize 23usize) -123456789.012345)
               (= (read-float "λ12345678.9012345" 2usize 18usize) 12345678.9012345)
               (= (read-float "λ.000000000000001" 2usize 18usize) 1e-15)
               (= (read-float "λ9007199254740993e-2" 2usize 21usize) 90071992547409.93)
               (= (bitcast-f64-u64 (read-float "λ-00000000.0000000e-07" 2usize 23usize)) 9223372036854775808u64)
               (try (begin (read-float "1.2345678.123456" 0usize 16usize) false) (catch (_ String) true))
               (try (begin (read-int "-12345678:0123456" 0usize 17usize) false) (catch (_ String) true))
               (check "9223372036854775807" 9223372036854775807)
               (check "-1234567890123456789" -1234567890123456789)
               (check "  1234567890123456789  " 1234567890123456789)
               (check "\t\x0b+42\x0c\r\n" 42)
               (= (read-float "λ  -1.234567890123456e-67  !" 2usize 28usize) -1.234567890123456e-67)
               (= (bitcast-f64-u64 (read-float "! -0.0 " 1usize 7usize)) 9223372036854775808u64)
               (try (begin (read-float "  \t " 0usize 4usize) false) (catch (_ String) true))
               (try (begin (read-int " 12 34 " 0usize 7usize) false) (catch (_ String) true))
               (try (begin (read-int "\x0012 " 0usize 4usize) false) (catch (_ String) true))
               (check "+123456789012345678" 123456789012345678)
               (= (read-float "λ1000000000000000.5" 2usize 20usize) 1000000000000000.5)
               (= (read-float "λ-9999999999999999999" 2usize 22usize) -1e19)
               (= (read-float "λ-900719925474099E+23" 2usize 22usize) -9.00719925474099e37)
               (= (read-float "λ900719925474100E+23" 2usize 21usize) 9.007199254741e37)
               (= (bitcast-f64-u64 (read-float "! 1e-23 ?" 1usize 8usize)) 4262707295203537489u64)
               (= (bitcast-f64-u64 (read-float "!-1.234567890123456e-067?" 1usize 24usize)) 12829243003609688330u64)
               (= (bitcast-f64-u64 (read-float "!9999999999999999999e-241?" 1usize 25usize)) 1285534027017830097u64)
               (= (bitcast-f64-u64 (read-float "!-0e+999?" 1usize 8usize)) 9223372036854775808u64)
               (= (bitcast-f64-u64 (read-float "!2.2250738585072014e-308?" 1usize 24usize)) 4503599627370496u64)
               (= (bitcast-f64-u64 (read-float "!9007199254740993e-001?" 1usize 22usize)) 4830560960317594010u64)
               (= (bitcast-f64-u64 (read-float "!1e23?" 1usize 5usize)) 4950912855330343670u64)
               (= (bitcast-f64-u64 (read-float "!3e23?" 1usize 5usize)) 4958396687196483698u64)
               (= (bitcast-f64-u64 (read-float "!5e23?" 1usize 5usize)) 4961410170704469428u64)
               (= (bitcast-f64-u64 (read-float "!1E+308?" 1usize 7usize)) 9214871658872686752u64)
               (= (bitcast-f64-u64 (read-float "!5e-324?" 1usize 7usize)) 1u64)
               (= (bitcast-f64-u64 (read-float "!-2.4703282292062327e-324?" 1usize 25usize)) 9223372036854775808u64)
               (= (bitcast-f64-u64 (read-float "!2.4703282292062328e-324?" 1usize 24usize)) 1u64)
               (= (bitcast-f64-u64 (read-float "!-1.7976931348623159e308?" 1usize 24usize)) 18442240474082181120u64)
               (= (bitcast-f64-u64 (read-float "!-9.99e-342?" 1usize 11usize)) 9223372036854775808u64)
               (= (bitcast-f64-u64 (read-float "!123.4567890123456789?" 1usize 21usize)) 4638387916139875481u64)
               (= (bitcast-f64-u64 (read-float "!12.34567890123456789?" 1usize 21usize)) 4623139617417162874u64)
               (= (bitcast-f64-u64 (read-float "!1.234567890123456789?" 1usize 21usize)) 4608238818662570491u64)
               (= (bitcast-f64-u64 (read-float "!.1234567890123456789?" 1usize 21usize)) 4593560419847042655u64)
               (= (bitcast-f64-u64 (read-float "!1.2345678901234567e-310?" 1usize 24usize)) 24987932282184u64)
               (= (bitcast-f64-u64 (read-float "!900719925474101e23?" 1usize 19usize)) 5174900743803360668u64)
               (try (begin (read-float "!1..1234567890123456?" 1usize 20usize) false) (catch (_ String) true))
               (try (begin (read-float "!1.23456789.12345678?" 1usize 20usize) false) (catch (_ String) true))
               (try (begin (read-float "!..1234567890123456?" 1usize 19usize) false) (catch (_ String) true))
               (try (begin (read-float "!1.234567890123456x?" 1usize 19usize) false) (catch (_ String) true))
               (= (bitcast-f64-u64 (read-float "!1e-999?" 1usize 7usize)) 0u64)
               (= (bitcast-f64-u64 (read-float "!1.7976931348623157e308?" 1usize 23usize)) 9218868437227405311u64)
               (try (begin (read-float "1e-00/" 0usize 6usize) false) (catch (_ String) true))
               (try (begin (read-float "e+123" 0usize 5usize) false) (catch (_ String) true))
               (= (read-float "1e-6" 0usize 4usize) 0.000001)
               (= (read-float "λ-12345678E+02!" 2usize 15usize) -1234567800.0)
               (= (read-float "λ123.45e-20" 2usize 12usize) 1.2345e-18)
               (= (read-float "λ123.45e-21" 2usize 12usize) 1.2345e-19)
               (= (read-float "1.2e+23" 0usize 7usize) 1.2e23)
               (= (bitcast-f64-u64 (read-float "-0E-17" 0usize 6usize)) 9223372036854775808u64)
               (try (begin (read-float "λe-12" 2usize 6usize) false) (catch (_ String) true))
               (try (begin (read-float "1e2e3" 0usize 5usize) false) (catch (_ String) true))
               (try (begin (read-float "1e--3" 0usize 5usize) false) (catch (_ String) true))
               (= (bitcast-f64-u64 (read-float "!-0" 1usize 3usize)) 9223372036854775808u64)
               (= (read-float "λ.125e3!" 2usize 8usize) 125.0)
               (= (read-float "λ.1234567" 2usize 10usize) 0.1234567)
               (= (read-float "λ+42." 2usize 6usize) 42.0)
               (= (read-float "λ-123.456" 2usize 10usize) -123.456)
               (= (bitcast-f64-u64 (read-float "9-.0" 1usize 4usize)) 9223372036854775808u64)
               (try (begin (read-float "λ+." 2usize 4usize) false) (catch (_ String) true))
               (try (begin (read-float "λ+" 2usize 3usize) false) (catch (_ String) true))
               (try (begin (read-float "λ1.2.3" 2usize 7usize) false) (catch (_ String) true))
               (try (begin (read-float "--1" 0usize 3usize) false) (catch (_ String) true))
               (try (begin (read-int "!9223372036854775808" 1usize 20usize) false) (catch (_ String) true))
               (try (begin (read-int "x" 1usize 1usize) false) (catch (_ String) true))
               (try (begin (read-float "123" 18446744073709551615usize 1usize) false) (catch (_ String) true))
               (try (begin (read-float "1λ" 0usize 2usize) false) (catch (_ String) true))
               (try (begin (read-int "λ1" 1usize 3usize) false) (catch (_ String) true))
               (try (begin (read-int "19:0" 0usize 4usize) false) (catch (_ String) true))
               (try (begin (read-float "12/4" 0usize 4usize) false) (catch (_ String) true))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn hosted_decimal_strings_preserve_extremes_and_trimmed_parse_errors() {
    let (result, _) = run_native(r#"
        (defn main () Bool
          (let* ((lo (i64->string (string->i64 "  -9223372036854775808  ")))
                 (hi (i64->string (string->i64 "  +9223372036854775807  ")))
                 (unsigned (u64->string 18446744073709551615u64))
                 (trimmed (string-trim "　λ  ")))
            (gc-collect!)
            (and (string=? lo "-9223372036854775808")
                 (string=? hi "9223372036854775807")
                 (string=? unsigned "18446744073709551615")
                 (string=? (i64->string 0) "0")
                 (string=? (u64->string 10000000000000000000u64) "10000000000000000000")
                 (string=? trimmed "λ")
                 (string=? (string-trim "  ") "")
                 (= (string->f64 "  -1.25e2 ") -125.0))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    for input in ["bad", "9223372036854775808", "-9223372036854775809", ""] {
        let source = format!(r#"(defn main () I64 (string->i64 "  {input}  "))"#);
        let (result, _) = run_native(&source, true);
        assert!(matches!(&result, Err(RuntimeError::InvalidSyntax(message))
            if message == &format!("cannot parse `{input}` as I64")), "{result:?}");
    }
}

#[test]
fn native_search_keeps_the_earliest_relative_match_and_excludes_adjacent_bytes() {
    let (result, _) = run_native(r#"
        (defn check ((s String) (n USize)) Bool
          (let* ((end (+ n 4usize)) (limit (+ end 2usize)))
            (and (= (string-index-of s "λ") (as-i64 end))
                 (= (string-index-of s "xy") 0)
                 (string-contains? s "\x00")
                 (not (string-contains? (string-slice s 2usize end) "xy"))
                 (not (string-contains? (string-slice s 2usize end) "λ"))
                 (string-contains? (string-slice s 2usize limit) "λ")
                 (= (string-index-of (string-slice s 2usize limit) "λ") (as-i64 (+ n 2usize)))
                 (= (string-index-of (string-slice s 2usize limit) "xx") (as-i64 n))
                 (= (string-index-of (string-slice s 2usize end) "x") (as-i64 n))
                 (= (string-index-of (string-slice s 2usize end) "y") -1)
                 (= (string-index-of (string-slice s limit limit) "") 0)
                 (= (string-index-of (string-slice s limit limit) "\x00") -1))))
        (defn main () Bool
          (loop ((i 0usize) (s "xy"))
            (if (> i 72usize) true
                (if (check (string-concat s "xxλ\x00xyλ") i)
                    (recur (+ i 1usize) (string-concat s "a")) false))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn literal_predicates_check_both_ends_without_materializing_keys() {
    let text = "abcdef0123456789";
    let mut source = String::from("(defn check ((s String)) Bool (and ");
    for n in 0..=text.len() {
        let (head, tail) = text.split_at(n);
        source.push_str(&format!(r#"
            (string-starts-with? s "{head}") (string-ends-with? s "{tail}")
            (not (string-starts-with? s "!{head}")) (not (string-ends-with? s "{tail}!"))
            (string=? "{head}" (string-slice s 0usize {n}usize))"#));
    }
    source.push_str(r#" (not (string=? s "abcdef012345678!")) (not (string=? s "!bcdef0123456789"))
        (not (string=? s "")) (equal? s "abcdef0123456789")))
        (defn main () Bool (check (string-concat "abcdef01" "23456789")))"#);
    let (result, rt) = run_native(&source, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    assert_eq!(rt.heap.stats.type_stats(flisp_gc::BuiltInDescs::STRING).0, 1);
}

#[test]
fn pool_operands_keep_order_offsets_and_moving_roots_distinct() {
    let (result, _) = run_native(r#"
        (defn main () Bool
          (let* ((dynamic (i64->string -42)) (keep "λ")
                 (mixed (string-concat (string-concat (string-concat "head:" dynamic) "|☃|")
                                       (string-concat (u64->string 18446744073709551615u64) ":end")))
                 (suffix (string-concat dynamic "λ")))
            (gc-collect!)
            (and (string=? mixed "head:-42|☃|18446744073709551615:end")
                 (string=? "head:-42|☃|18446744073709551615:end" mixed)
                 (not (identical? keep "λ")) (identical? keep keep)
                 (string-starts-with? mixed "head:-42|☃|18446744")
                 (string-ends-with? mixed "18446744073709551615:end")
                 (string-contains? mixed "☃") (string-contains? "x-42λy" suffix)
                 (string<? "!" mixed) (string<? mixed "z")
                 (= (string-index-of mixed "|") 8) (= (string-index-of mixed ":end") 33)
                 (= (string-index-of mixed "") 0) (= (string-index-of mixed "missing") -1)
                 (= (string-index-of "☃-42λ" suffix) 3)
                 (= (string-char-count "λ☃") 2usize) (= (string-byte-len "λ☃") 5usize)
                 (string=? (string-concat "x" (i64->string -1)) "x-1")
                 (string=? (string-concat (u64->string 42u64) "y") "42y"))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn hosted_concat_elides_only_single_use_temporaries_across_moving_gc() {
    let (result, rt) = run_native(r#"
        (defn main () String
          (let* ((prefix "λ") (lo -9223372036854775808i64) (hi 18446744073709551615u64))
            (string-concat (string-concat prefix (i64->string lo))
                           (string-concat (u64->string hi) prefix))))
    "#, true);
    let Ok(Value::String(text)) = result else { panic!("{result:?}") };
    assert_eq!(rt.heap.read_string(text), "λ-922337203685477580818446744073709551615λ");
    assert_eq!(rt.heap.stats.type_stats(flisp_gc::BuiltInDescs::STRING).0, 2);

    let (result, _) = run_native(r#"
        (defn main () Bool
          (let* ((left "λ") (right "界") (shared (string-concat left right))
                 (n (i64->string -17)) (first (string-concat n shared))
                 (second (string-concat shared n)) (sym (string->symbol first))
                 (name (symbol->string sym)))
            (gc-collect!)
            (and (string=? first "-17λ界") (string=? second "λ界-17")
                 (string=? name first) (not (identical? name first))
                 (string=? (string-concat shared shared) "λ界λ界")
                 (string=? (string-concat (u64->string 0u64) (i64->string -1)) "0-1"))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn hosted_concat_preserves_order_across_the_native_operand_limit() {
    for count in [7, 8, 9, 17] {
        let expression = (1..count).fold("x".to_owned(), |s, _| format!("(string-concat {s} x)"));
        let source = format!(r#"(defn main () String (let ((x "界")) {expression}))"#);
        let (result, rt) = run_native(&source, true);
        let Ok(Value::String(text)) = result else { panic!("{result:?}") };
        assert_eq!(rt.heap.read_string(text), "界".repeat(count));
        assert_eq!(rt.heap.stats.type_stats(flisp_gc::BuiltInDescs::STRING).0, 1 + (count as u64 - 1).div_ceil(7));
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
fn signed_shift_facts_keep_sign_bits_across_casts_and_masks() {
    for value in [i64::MIN, -129, -1, 0, 1, i64::MAX] {
        let source = format!(r#"
            (defn main () Bool
              (let ((x (string->i64 "{value}")))
                (and (= (as-u64 (shr x 63u32)) {sign}u64)
                     (= (bit-and (shr x 7u32) -256) {high})
                     (= (clz (shr (as-i8 x) 3u32)) {leading}u32))))
        "#, sign = (value >> 63) as u64, high = (value >> 7) & -256, leading = ((value as i8) >> 3).leading_zeros());
        let (result, _) = run_native(&source, false);
        assert!(matches!(result, Ok(Value::Bool(true))), "{source}: {result:?}");
    }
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
fn local_state_merges_keep_parallel_updates_and_moving_references() {
    let (res, _) = run_native(r#"
        (record State (mut value I64) (mut label String))
        (defn run ((n I64)) Bool
          (let ((state (make-State 1 "start")) (prev (cell 0)))
            (loop ((i 0))
              (if (< i n)
                  (let ((v (State-value state)))
                    (set-State-value! state (+ v (cell-get prev)))
                    (cell-set! prev v)
                    (if (= i 3) (set-State-label! state (string-concat "moved" "!")) ())
                    (gc-collect!)
                    (recur (+ i 1)))
                  (and (= (State-value state) 55) (= (cell-get prev) 34)
                       (string=? (State-label state) "moved!"))))))
        (defn main () Bool
          (let* ((saved (make-State 1 "saved")) (other (make-State 2 "other"))
                 (alias (if (run 9) saved other)))
            (set-State-value! alias 17)
            (and (= (State-value saved) 17) (= (State-value other) 2)
                 (string=? (State-label alias) "saved"))))
    "#, true);
    assert!(matches!(res, Ok(Value::Bool(true))), "{res:?}");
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
fn packed_two_stream_guards_preserve_user_errors_and_partial_stores() {
    let source = r#"
        (defn equal-dot ((xs (ReadSlice U64)) (ys (ReadSlice U64))) U64
          (let ((n (length xs)))
            (if (!= n (length ys)) (raise "bad length")
                (loop ((i 0usize) (acc 3u64))
                  (if (< i n) (recur (+ i 1) (+ acc (* (ref xs i) (ref ys i)))) acc)))))
        (defn map-to ((dst (Slice U64)) (src (ReadSlice U64)) (k U64) (b U64)) Unit
          (loop ((i 0usize))
            (if (< i (length src))
                (begin (set! dst i (+ (* (ref src i) k) b)) (recur (+ i 1))) ())))
        (defn main () Bool
          (let* ((xs (buffer->read-slice (make-buffer 35 7u64)))
                 (ys (buffer->read-slice (make-buffer 35 9u64)))
                 (short (subslice xs 2 33))
                 (dst (make-buffer 31 0u64))
                 (start (try (begin (equal-dot short ys) false) (catch e true)))
                 (end (try (begin (equal-dot ys short) false) (catch e true)))
                 (failed (try (begin (map-to (buffer->slice dst) ys 4 3) false) (catch e true))))
            (and start end failed (= (equal-dot xs ys) 2208) (= (buffer-ref dst 30) 39)
                 (begin (map-to (buffer->slice dst) short 11 9) (= (buffer-ref dst 30) 86)))))
    "#;
    let (result, _) = run_native(source, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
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
fn bounded_byte_find_preserves_early_exit_and_first_failing_index() {
    let src = r#"
        (defn find ((s String) (lo USize) (hi USize)) USize
          (loop ((i lo)) (if (< i hi) (if (!= (string-byte-at s i) 0u8) (recur (+ i 1usize)) i) hi)))
    "#;
    for (lo, hi, expected) in [(1, 100, Ok(3)), (4, 100, Err(5)), (8, 10, Err(8)), (9, 7, Ok(7)), (4, 4, Ok(4))] {
        let (result, _) = run_native(&format!(r#"{src}
            (defn main () U64 (as-u64 (find "\x00λ\x00a" {lo}usize {hi}usize)))"#), true);
        match expected {
            Ok(index) => assert!(matches!(result, Ok(Value::U64(i)) if i == index), "{result:?}"),
            Err(at) => assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index, len: 5 }) if index == at), "{result:?}"),
        }
    }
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
fn packed_equality_preserves_float_semantics_and_slice_boundaries() {
    let src = r#"
        (defn main () Bool
          (let* ((a (make-buffer 19 0.0f32)) (b (make-buffer 19 (the F32 (fneg 0.0f32))))
                 (x (make-buffer 9 0.0f64)) (y (make-buffer 9 (fneg 0.0f64)))
                 (p (make-buffer 18 32769u16)) (q (make-buffer 19 32769u16))
                 (left (subslice (buffer->read-slice p) 1 18))
                 (right (subslice (buffer->read-slice q) 2 19)))
            (buffer-set! q 1 0u16)
            (gc-collect!)
            (and (equal? a b) (equal? x y)
                 (equal? (freeze-buffer a) (freeze-buffer b))
                 (equal? (buffer->slice x) (buffer->slice y))
                 (equal? (subslice (buffer->slice a) 0 15) (subslice (buffer->slice b) 4 19))
                 (not (equal? (subslice (buffer->read-slice q) 0 2) (subslice (buffer->read-slice q) 2 4)))
                 (not (equal? (subslice (buffer->read-slice q) 0 0) (subslice (buffer->read-slice q) 2 4)))
                 (equal? (subslice (buffer->read-slice q) 0 0) (subslice (buffer->read-slice q) 19 19))
                 (equal? (subslice left 1 17) (subslice (buffer->read-slice q) 3 19))
                 (not (equal? p q)) (equal? left right)
                 (begin (buffer-set! q 18 0u16) (not (equal? left right)))
                 (begin (buffer-set! a 7 (/ 0.0f32 0.0f32)) (not (equal? a a)))
                 (not (equal? (subslice (buffer->slice a) 1 18) (subslice (buffer->slice a) 1 18)))
                 (begin (buffer-set! x 8 (/ 0.0f64 0.0f64)) (not (equal? x x)))
                 (let ((f (freeze-buffer x))) (not (equal? f f)))
                 (let ((s (buffer->read-slice a))) (not (equal? s s))))))
    "#;
    for stress in [false, true] {
        let (result, _) = run_native(src, stress);
        assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    }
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
fn hosted_aggregate_paths_match_under_pressure_profiling_and_stress() {
    let src = r#"
        (record Leaf (id I64))
        (data Packet Empty (Wrapped Leaf Leaf))
        (defn main () Bool
          (let ((out (the (Buffer Packet) (make-zeroed-buffer 257usize))))
            (loop ((i 0usize))
              (if (= i 257usize) ()
                  (let* ((leaf (make-Leaf (as-i64 i)))
                         (packet (Wrapped leaf leaf)))
                    (buffer-set! out i packet)
                    (recur (+ i 1usize)))))
            (gc-collect!)
            (loop ((i 0usize))
              (if (= i 257usize) true
                  (match (buffer-ref out i)
                    (Empty false)
                    ((Wrapped a b)
                     (if (and (identical? a b) (= (Leaf-id a) (as-i64 i)))
                         (recur (+ i 1usize)) false)))))))
    "#;
    for (size, cutoff, stress, profile) in [
        (4096, 8192, false, false), (4096, 32, false, false),
        (4096, 8192, true, false), (4096, 8192, false, true),
    ] {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { nursery_bytes: size, los_threshold: cutoff, stress_gc: stress,
                poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        if profile { rt.enable_allocation_profile(); }
        let result = rt.compile_and_run_source("aggregate", "aggregate.fl", src);
        assert!(matches!(result, Ok(Value::Bool(true))), "{cutoff} {stress} {profile}: {result:?}");
        let s = &rt.heap.stats;
        assert_eq!(s.type_stats(flisp_gc::BuiltInDescs::NATIVE_RECORD), (257, 257 * 16));
        assert_eq!(s.type_stats(flisp_gc::BuiltInDescs::NATIVE_SUM), (257, 257 * 32));
        assert_eq!(s.by_type.iter().map(|pair| pair.0).sum::<u64>(), s.total_allocs);
        assert_eq!(s.by_type.iter().map(|pair| pair.1).sum::<u64>(), s.total_alloc_bytes);
        assert!(s.peak_live_bytes >= s.current_live_bytes);
        if profile {
            let rows = rt.allocation_profile();
            for (name, size) in [("Leaf", 16), ("Packet", 32)] {
                let row = rows.iter().find(|row| row.type_name == name).unwrap();
                assert!(row.site.is_some());
                assert_eq!((row.allocations, row.bytes), (257, 257 * size));
            }
        }
    }
}

#[test]
fn wide_aggregate_mutation_and_shared_isolate_graphs_survive_relocation() {
    let fields = (1..64).map(|i| format!(" (f{i} I64)")).collect::<String>();
    let values = (1..64).map(|i| format!(" {i}")).collect::<String>();
    let types = " I64".repeat(63);
    let wildcards = " _".repeat(63);
    let source = format!(r#"
        (record (Wide T) (first T) {fields} (last T))
        (record Inbox (mut id I64) {fields} (mut current (Wide String)))
        (data (Packet T) Empty (Full T {types} T))
        (defn entry ((name String)) (Wide String) (make-Wide name {values} name))
        (defn main () Bool
          (let* ((inbox (make-Inbox 0 {values} (entry "old")))
                 (alias (expect Inbox (box inbox))))
            (gc-collect!)
            (set-Inbox-id! alias 41)
            (set-Inbox-current! inbox (entry (string-concat "ne" "w")))
            (gc-collect!)
            (let* ((fresh (Inbox-current alias))
                   (packet (Full fresh {values} fresh))
                   (copy (await (spawn-isolate (fn () (Packet (Wide String))
                                   (gc-collect!) packet))))
                   (boxed (box copy)))
              (gc-collect!)
              (and (= (+ (Inbox-id inbox) (Inbox-f1 inbox)) 42)
                   (equal? packet copy)
                   (equal? (box packet) boxed)
                   (not (equal? copy (Full fresh {values} (make-Wide "new" {values} "old"))))
                   (not (equal? copy (the (Packet (Wide String)) Empty)))
                   (match (expect (Packet (Wide String)) boxed)
                     (Empty false)
                     ((Full a {wildcards} b)
                      (and (identical? a b) (not (identical? a fresh))
                           (identical? (Wide-first a) (Wide-last b))
                           (= (Wide-f63 b) 63)
                           (string=? (expect String (eval (syntax (Wide-last b)) (capture-environment b))) "new"))))))))
    "#);
    let (result, _) = run_native(&source, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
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
fn private_byte_builders_transfer_only_valid_utf8_and_keep_owned_snapshots() {
    use flisp_gc::{BuiltInDescs, header_desc_id};
    for stress in [false, true] {
        for n in [0, 1, 17, 8192] {
            let source = format!(r#"
                (defn main () String
                  (let ((data (make-buffer {n}usize 97u8)))
                    (gc-collect!)
                    (bytes->string data)))
            "#);
            let (result, rt) = run_native(&source, stress);
            let Ok(Value::String(text)) = result else { panic!("{result:?}") };
            assert_eq!(rt.heap.read_string(text), "a".repeat(n));
            assert_eq!(header_desc_id(unsafe { text.read_header() }), BuiltInDescs::STRING);
            assert_eq!(rt.heap.stats.type_stats(BuiltInDescs::BUF_U8).0, 1);
            assert_eq!(rt.heap.stats.type_stats(BuiltInDescs::STRING).0, 0);
        }
        let (result, rt) = run_native(r#"
            (defn main () String
              (let ((b (make-buffer 3 65u8)))
                (buffer-set! b 1 226u8)
                (buffer-set! b 2 130u8)
                (bytes->string b)))
        "#, stress);
        let Ok(Value::String(text)) = result else { panic!("{result:?}") };
        assert_eq!(rt.heap.read_string(text), "A�");
        assert_eq!(rt.heap.stats.type_stats(BuiltInDescs::STRING).0, 1);
        let (result, _) = run_native(r#"
            (defn publish ((held (Cell (Buffer U8)))) String
              (let ((b (make-buffer 4 97u8)))
                (cell-set! held b)
                (bytes->string b)))
            (defn main () Bool
              (let* ((held (cell (make-buffer 0 0u8))) (text (publish held))
                     (again (bytes->string (cell-get held))))
                (buffer-set! (cell-get held) 0 98u8)
                (gc-collect!)
                (and (not (identical? text again)) (string=? text "aaaa")
                     (string=? again "aaaa") (string=? (bytes->string (cell-get held)) "baaa"))))
        "#, stress);
        assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    }
}

#[test]
fn buffer_fills_preserve_ranges_bits_and_first_failing_store() {
    let (result, _) = run_native(r#"
        (defn paint ((b (Buffer U8)) (base USize) (n USize) (seed U8)) Unit
          (loop ((i 0usize))
            (if (< i n) (begin (buffer-set! b (+ i base) seed) (recur (+ i 1usize))) ())))
        (defn reverse-fill ((b (Buffer F64)) (lo USize) (hi USize) (seed F64)) Unit
          (loop ((i hi))
            (if (> i lo) (let ((j (- i 1usize))) (buffer-set! b j seed) (recur j)) ())))
        (defn clear ((b (Buffer String)) (lo USize) (hi USize)) Unit
          (loop ((i lo))
            (if (< i hi) (begin (buffer-clear! b i) (recur (+ i 1usize))) ())))
        (defn main () Bool
          (let* ((f (make-buffer 97 1.0)) (s (make-buffer 97 "x")) (b (make-buffer 137 13u8))
                 (bits 9221120237041090626u64))
            (reverse-fill f 3usize 96usize (bitcast-u64-f64 bits))
            (reverse-fill f 97usize 0usize 2.0)
            (clear s 1usize 96usize)
            (gc-collect!)
            (and (string=? (buffer-ref s 0) "x") (string=? (buffer-ref s 96) "x")
                 (try (begin (buffer-ref s 93) false) (catch e true))
                 (= (buffer-ref f 2) 1.0) (= (buffer-ref f 96) 1.0)
                 (loop ((i 3usize))
                   (if (= i 96usize) true
                       (if (= (bitcast-f64-u64 (buffer-ref f i)) bits) (recur (+ i 1usize)) false)))
                 (loop ((n 0usize))
                   (if (> n 132usize) true
                       (begin
                         (paint b 3usize n (as-u8 n))
                         (if (and (= (buffer-ref b 2) 13u8) (= (buffer-ref b (+ 3usize n)) 13u8)
                                  (loop ((i 0usize))
                                    (if (= i n) true
                                        (if (= (buffer-ref b (+ 3usize i)) (as-u8 n)) (recur (+ i 1usize)) false))))
                             (recur (+ n 1usize)) false))))
                 (try (begin (paint b 18446744073709551614usize 69usize 2u8) false) (catch e true))
                 (= (buffer-ref b 0) 13u8)
                 (try (begin (paint b 118usize 25usize 71u8) false) (catch e true))
                 (= (buffer-ref b 117) 132u8) (= (buffer-ref b 136) 71u8))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn packed_copies_preserve_traversal_overflow_and_partial_writes() {
    let (result, _) = run_native(r#"
        (defn move-up ((b (Buffer U16)) (src USize) (dst USize) (n USize)) Unit
          (loop ((i 0usize))
            (if (< i n)
                (begin (buffer-set! b (+ dst i) (buffer-ref b (+ src i))) (recur (+ i 1usize))) ())))
        (defn move-down ((b (Buffer U16)) (src USize) (dst USize) (n USize)) Unit
          (loop ((i n))
            (if (> i 0usize)
                (let ((j (- i 1usize)))
                  (buffer-set! b (+ dst j) (buffer-ref b (+ src j))) (recur j)) ())))
        (defn copy-words ((src (Buffer U64)) (dst (Buffer U64))) Unit
          (loop ((i 0usize))
            (if (< i (buffer-length src))
                (begin (buffer-set! dst i (buffer-ref src i)) (recur (+ i 1usize))) ())))
        (defn main () Bool
          (let* ((b (make-buffer 43 0u16)) (src (make-buffer 33 7u64)) (dst (make-buffer 32 0u64))
                 (too-short (try (begin (copy-words src dst) false) (catch e true)))
                 (wrap (try (begin (move-up b 18446744073709551615usize 0usize 33usize) false) (catch e true))))
            (loop ((i 0usize))
              (if (< i 43usize) (begin (buffer-set! b i (as-u16 i)) (recur (+ i 1usize))) ()))
            (move-up b 1usize 0usize 41usize)
            (move-down b 0usize 2usize 41usize)
            (gc-collect!)
            (and too-short wrap (= (buffer-ref dst 31usize) 7u64)
                 (loop ((i 0usize))
                   (if (= i 41usize) true
                       (if (= (buffer-ref b (+ i 2usize)) (as-u16 (+ i 1usize))) (recur (+ i 1usize)) false)))
                 (begin (move-up b 0usize 1usize 37usize) (= (buffer-ref b 37usize) 1u16))
                 (begin (move-down b 1usize 0usize 42usize) (= (buffer-ref b 0usize) 41u16)))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn byte_maps_handle_unaligned_ranges_utf8_and_overlapping_packet_tails() {
    let (result, _) = run_native(r#"
        (import std::string (string-range-to-lower string-to-upper))
        (defn main () Bool
          (let ((s "!@ABCDEFGHIJKLMNOPQRSTUVWXYZ[0123456789@ABCDEFGHIJKLMNOPQRSTUVWXYZ[xy")
                (t "!@abcdefghijklmnopqrstuvwxyz[0123456789@abcdefghijklmnopqrstuvwxyz[xy"))
            (and (string=? (string-to-upper "@αabcz{ÉabcdEFgλß") "@αABCZ{ÉABCDEFGλß")
                 (string=? (string-range-to-lower "!ΣAλBC界xyzZ?" 1usize 15usize) "Σaλbc界xyzz")
                 (loop ((end 1usize))
                   (if (> end (string-byte-len s)) true
                       (let ((text (string-range-to-lower s 1usize end)))
                         (gc-collect!)
                         (if (string=? text (string-slice t 1usize end))
                             (recur (+ end 1usize)) false)))))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn byte_conversion_preserves_snapshots_mutation_and_raw_utf8_indices() {
    let (result, _) = run_native(r#"
        (defn patch ((s String) (i USize) (x U8)) String
          (let ((b (string->bytes s)))
            (buffer-set! b i x)
            (gc-collect!)
            (bytes->string b)))
        (defn main () Bool
          (let* ((s (string-concat "λ" "\x00a"))
                 (read (buffer->read-slice (string->bytes s)))
                 (b (string->bytes s)) (alias (buffer->slice b))
                 (snapshot (bytes->string b)))
            (set! alias 0 65u8)
            (gc-collect!)
            (and (= (length read) 4usize) (= (ref read 0) 206u8) (= (ref read 1) 187u8)
                 (= (buffer-ref b 0) 65u8) (string=? s "λ\x00a") (string=? snapshot s)
                 (not (identical? s snapshot)) (string=? (bytes->string b) "A�\x00a")
                 (string=? (patch s 1usize 33u8) "�!\x00a")
                 (string=? (patch s 3usize 98u8) "λ\x00b"))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn private_byte_sealing_checks_both_windows_and_keeps_lossy_decoding() {
    let (result, _) = run_native(r#"
        (defn pack ((n USize) (i USize)) String
          (let ((out (make-buffer n 33u8)))
            (if (< i n) (buffer-set! out i 255u8) ())
            (bytes->string out)))
        (defn main () Bool
          (loop ((n 0usize) (i 0usize))
            (if (> n 34usize) true
                (let ((text (pack n i)))
                  (gc-collect!)
                  (if (< i n)
                      (if (and (= (string-byte-len text) (+ n 2usize))
                               (string=? (string-slice text i (+ i 3usize)) "�"))
                          (recur n (+ i 1usize)) false)
                      (if (and (= (string-byte-len text) n)
                               (or (= n 0usize) (= (string-byte-at text (- n 1usize)) 33u8)))
                          (recur (+ n 1usize) 0usize) false))))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn string_byte_sums_preserve_wide_seeds_and_utf8_tail_bytes() {
    let (result, _) = run_native(r#"
        (import std::string (string-repeat))
        (defn sum-text ((s String)) USize
          (let ((bytes (string->bytes s)))
            (loop ((i 0usize) (acc 18446744073709551610usize))
              (if (< i (buffer-length bytes))
                  (recur (+ i 1usize) (+ acc (as-usize (buffer-ref bytes i)))) acc))))
        (defn main () Bool
          (loop ((n 0usize))
            (if (> n 129usize) true
                (let ((s (string-repeat "λ!" (as-i64 n))))
                  (if (= (sum-text s) (- (* n 426usize) 6usize)) (recur (+ n 1usize)) false)))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn guarded_string_scans_reload_after_gc_and_trap_on_another_owners_limit() {
    let src = r#"
        (defn scan ((s String)) U64
          (loop ((i 0usize) (acc 0u64))
            (if (= i (string-byte-len s)) acc
                (begin (gc-collect!) (recur (+ i 1usize) (+ acc (as-u64 (string-byte-at s i))))))))
        (defn main () U64 (scan (string-concat "λ" "abcd")))
    "#;
    let (result, _) = run_native(src, true);
    assert!(matches!(result, Ok(Value::U64(787))), "{result:?}");
    let (result, _) = run_native(r#"
        (defn read ((s String) (other String) (i USize)) U8
          (if (< i (string-byte-len other)) (string-byte-at s i) 0u8))
        (defn main () U8 (read "λ" "abc" 2usize))
    "#, true);
    assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index: 2, len: 2 })), "{result:?}");
}

#[test]
fn hosted_buffer_initialization_and_lossy_text_survive_moving_collection() {
    let (result, _) = run_native(r#"
        (defn main () Bool
          (let* ((raw (make-buffer 8 255u8))
                 (view (subslice (buffer->read-slice raw) 1 7))
                 (zero (the (Buffer U16) (make-zeroed-buffer 17)))
                 (large (the (Buffer U64) (make-zeroed-buffer 2048)))
                 (names (make-buffer 2048 (string-concat "ali" "as")))
                 (frozen (freeze-buffer names)))
            (buffer-set! raw 1 65u8)
            (buffer-set! raw 3 66u8)
            (buffer-set! raw 4 226u8)
            (buffer-set! raw 5 130u8)
            (buffer-set! raw 6 67u8)
            (let* ((text (bytes->string view))
                   (snapshot (freeze-buffer raw))
                   (copy (string->bytes (string-slice text 1 8))))
              (buffer-set! raw 3 0u8)
              (gc-collect!)
              (and (string=? text "A�B�C")
                   (string=? (bytes->string snapshot) "�A�B�C�")
                   (string=? (bytes->string copy) "�B�")
                   (= (buffer-ref zero 16) 0u16)
                   (= (buffer-ref large 2047) 0u64)
                   (identical? (buffer-ref names 0) (ref (frozen->read-slice frozen) 2047))
                   (string=? (buffer-ref names 2047) "alias")))))
    "#, true);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn short_byte_buffers_preserve_zeroes_live_owners_and_allocation_totals() {
    let source = r#"
        (defn main () Bool
          (let ((owner (the (Buffer U8) (make-zeroed-buffer (+ 1usize (args-count))))))
            (buffer-set! owner 0 73u8)
            (loop ((i 0usize))
              (if (= i 360usize) (= (buffer-ref owner 0) 73u8)
                  (let* ((n (% i 18usize)) (b (the (Buffer U8) (make-zeroed-buffer n))))
                    (if (and (= n (buffer-length b))
                             (loop ((j 0usize))
                               (if (= j n) true
                                   (if (= (buffer-ref b j) 0u8)
                                       (begin (buffer-set! b j 255u8) (recur (+ j 1usize))) false))))
                        (recur (+ i 1usize)) false))))))
    "#;
    for (stress_gc, los_threshold) in [(false, 8192), (true, 8192), (false, 32)] {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { nursery_bytes: 4096, stress_gc, los_threshold, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        let result = rt.compile_and_run_source("suite", "short-buffers.fl", source);
        assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
        let bytes = 24 + (0..360u64).map(|i| 16 + (i % 18).next_multiple_of(8)).sum::<u64>();
        assert_eq!(rt.heap.stats.type_stats(flisp_gc::BuiltInDescs::BUF_U8), (361, bytes));
        assert!(rt.heap.stats.minor_collections > 0);
    }
}

#[test]
fn dead_fill_seed_cannot_overwrite_the_new_buffer_after_a_slow_allocation() {
    let source = r#"
        (record Leaf (value U64))
        (defn filled ((n USize) (value U64)) (Buffer Leaf)
          (let ((b (if (> n 0usize) (make-buffer n (make-Leaf value))
                       (the (Buffer Leaf) (make-zeroed-buffer n)))))
            (if (> n 1usize) (buffer-set! b 1usize (make-Leaf 42u64)) ())
            b))
        (defn main () Bool
          (let ((small (filled 32usize 17u64)) (big (filled 33usize 15u64)) (large (filled 65539usize 19u64)))
            (gc-collect!)
            (and (= (length small) 32usize) (= (length big) 33usize) (= (length large) 65539usize)
                 (= (Leaf-value (ref large 1usize)) 42u64) (= (Leaf-value (ref small 31usize)) 17u64)
                 (= (Leaf-value (ref big 32usize)) 15u64) (= (Leaf-value (ref large 0usize)) 19u64)
                 (identical? (ref large 0usize) (ref large 65538usize)))))
    "#;
    for stress in [false, true] {
        let (result, _) = run_native(source, stress);
        assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
    }
}

#[test]
fn packed_fill_reloads_reference_seeds_on_slow_paths_and_accounts_for_every_stride() {
    use flisp_gc::BuiltInDescs;
    let source = r#"
        (defn main () Bool
          (loop ((i 0usize))
            (if (= i 120usize) true
                (let* ((n (+ 1usize (% i 40usize))) (last (- n 1usize))
                       (key (u64->string (as-u64 i)))
                       (a (make-buffer n key))
                       (b (make-buffer n (as-i16 (- 0i64 (as-i64 n)))))
                       (c (make-buffer n 12345678u32))
                       (d (the (Buffer F64) (make-zeroed-buffer n)))
                       (e (make-buffer 8usize key)))
                  (if (and (identical? (buffer-ref a last) key)
                           (identical? (buffer-ref a 0) (buffer-ref e 7))
                           (= (buffer-ref b last) (as-i16 (- 0i64 (as-i64 n))))
                           (= (buffer-ref c last) 12345678u32)
                           (= (buffer-ref d last) 0.0f64))
                      (recur (+ i 1usize)) false)))))
    "#;
    for (stress_gc, los_threshold) in [(false, 8192), (true, 8192), (false, 96)] {
        let mut rt = NativeRuntime::new(RuntimeConfig {
            heap: HeapConfig { nursery_bytes: 4096, stress_gc, los_threshold, poison_freed: true, ..HeapConfig::default() },
            ..RuntimeConfig::default()
        });
        let result = rt.compile_and_run_source("suite", "packed-fill.fl", source);
        assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
        for (desc, stride) in [(BuiltInDescs::BUF_REF, 8u64), (BuiltInDescs::BUF_F64, 8),
                               (BuiltInDescs::BUF_PACKED16, 2), (BuiltInDescs::BUF_PACKED32, 4)] {
            let bytes = 3 * (1..=40).map(|i| 16 + (i * stride).next_multiple_of(8)).sum::<u64>();
            let extra = if desc == BuiltInDescs::BUF_REF { 120 } else { 0 };
            assert_eq!(rt.heap.stats.type_stats(desc), (120 + extra, bytes + extra * 80));
        }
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
