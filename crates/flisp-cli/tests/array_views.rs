use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};

const COORDINATES: &str = r#"
  (defn dims0 () (Buffer USize) (make-buffer 0 0usize))
  (defn dims1 ((x USize)) (Buffer USize) (make-buffer 1 x))
  (defn dims2 ((x USize) (y USize)) (Buffer USize)
    (let ((out (make-buffer 2 x)))
      (buffer-set! out 1 y)
      out))
  (defn dims3 ((x USize) (y USize) (z USize)) (Buffer USize)
    (let ((out (make-buffer 3 x)))
      (buffer-set! out 1 y)
      (buffer-set! out 2 z)
      out))
"#;

fn run(body: &str) -> Result<Value, RuntimeError> {
    let source = format!("(module array_views (import std::array) {COORDINATES} {body})");
    NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc: true,
            poison_freed: true,
            ..HeapConfig::default()
        },
        ..RuntimeConfig::default()
    })
    .compile_and_run_source("array_views", "array_views.fl", &source)
}

fn assert_true(body: &str) {
    let result = run(body);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn row_major_indices_and_composed_views_alias_in_both_directions() {
    assert_true(r#"
      (defn main () Bool
        (let* ((shape (dims3 2 3 4))
               (owner (md-make shape 0u8))
               (transposed (md-permute owner (dims3 2 0 1)))
               (view (md-slice transposed (dims3 1 0 0) (dims3 2 2 2) (dims3 2 1 2))))
          (buffer-set! shape 1 99)
          (loop ((i 0usize))
            (if (< i (md-length owner))
                (begin (md-linear-set! owner i (as-u8 i)) (recur (+ i 1)))
                ()))
          (let ((layout-ok (and (= (md-rank owner) 3)
                                (= (md-extent owner 1) 3)
                                (= (md-extent transposed 0) 4)
                                (= (md-extent transposed 1) 2)
                                (= (md-extent transposed 2) 3)
                                (= (md-length view) 8)
                                (= (md-ref owner (dims3 1 2 1)) 21)
                                (= (md-ref view (dims3 0 1 1)) 21)
                                (= (md-linear-ref view 5) 11))))
            (md-linear-set! view 5 250)
            (md-set! owner (dims3 1 2 1) 251)
            (and layout-ok
                 (= (md-ref owner (dims3 0 2 3)) 250)
                 (= (md-ref transposed (dims3 3 0 2)) 250)
                 (= (md-ref view (dims3 0 1 1)) 251)
                 (= (md-linear-ref owner 12) 12)))))
    "#);
}

#[test]
fn reshaping_a_packed_offset_view_preserves_owner_and_shape() {
    assert_true(r#"
      (defn main () Bool
        (let* ((owner (md-make (dims2 4 6) 0i64))
               (view (md-slice owner (dims2 1 0) (dims2 2 6) (dims2 1 1)))
               (shape (dims3 3 1 4))
               (reshaped (md-reshape view shape)))
          (buffer-set! shape 0 99)
          (md-set! reshaped (dims3 1 0 2) 21)
          (md-linear-set! owner 17 42)
          (and (= (md-rank reshaped) 3)
               (= (md-extent reshaped 0) 3)
               (= (md-length reshaped) 12)
               (= (md-ref owner (dims2 2 0)) 21)
               (= (md-ref reshaped (dims3 2 0 3)) 42)
               (= (md-linear-ref reshaped 11) 42))))
    "#);
}

#[test]
fn reshape_regroups_strided_axes_without_reordering_or_copying_elements() {
    assert_true(r#"
      (defn main () Bool
        (let* ((owner (md-make (dims3 3 3 10) "original"))
               (view (md-slice owner (dims3 1 1 0) (dims3 2 2 5) (dims3 1 1 2)))
               (rows (md-reshape view (dims3 2 1 10)))
               (reshaped (md-reshape rows (dims3 2 5 2))))
          (md-set! reshaped (dims3 1 2 1) (string-concat "written " "through view"))
          (md-set! owner (dims3 1 2 8) (string-concat "written " "through owner"))
          (and (= (md-length reshaped) 20)
               (string=? (md-linear-ref owner 80) "written through view")
               (string=? (md-ref reshaped (dims3 0 4 1)) "written through owner")
               (string=? (md-linear-ref rows 9) "written through owner")
               (string=? (md-linear-ref reshaped 10) "original"))))
    "#);
}

#[test]
fn rank_zero_is_scalar_and_empty_extents_survive_transforms() {
    assert_true(r#"
      (defn main () Bool
        (let* ((scalar (md-make (dims0) 7))
               (scalar-view (md-slice (md-permute scalar (dims0)) (dims0) (dims0) (dims0)))
               (huge 18446744073709551615usize)
               (empty (md-make (dims3 0 huge huge) 9))
               (swapped (md-permute empty (dims3 2 0 1)))
               (empty-view (md-slice swapped (dims3 0 0 0) (dims3 huge 0 huge) (dims3 1 1 1)))
               (owner (md-make (dims2 2 3) 13))
               (edge (md-slice owner (dims2 2 0) (dims2 0 3) (dims2 huge 1)))
               (singleton (md-slice owner (dims2 1 2) (dims2 1 1) (dims2 huge huge)))
               (as-scalar (md-reshape singleton (dims0)))
               (as-empty (md-reshape empty-view (dims2 huge 0))))
          (md-set! scalar-view (dims0) 42)
          (and (= (md-rank scalar) 0)
               (= (md-length scalar) 1)
               (= (md-linear-ref scalar 0) 42)
               (= (md-length empty-view) 0)
               (= (md-extent empty-view 0) huge)
               (= (md-extent empty-view 1) 0)
               (= (md-extent empty-view 2) huge)
               (= (md-length edge) 0)
               (= (md-ref as-scalar (dims0)) 13)
               (= (md-length as-empty) 0)
               (= (md-extent as-empty 0) huge))))
    "#);
}

#[test]
fn rejects_bad_ranks_bounds_permutations_and_storage_overflow() {
    for (expr, expected) in [
        ("(md-ref a (dims1 0))", "array index rank mismatch"),
        ("(md-set! a (dims2 0 3) 1)", "array index out of bounds"),
        ("(md-extent a 18446744073709551615usize)", "array axis out of bounds"),
        ("(md-linear-ref a 6)", "array linear index out of bounds"),
        ("(md-ref (md-make (dims2 2 0) 0) (dims2 0 0))", "array index out of bounds"),
        ("(md-slice a (dims1 0) (dims2 1 1) (dims2 1 1))", "array slice rank mismatch"),
        ("(md-slice a (dims2 0 0) (dims2 0 1) (dims2 1 0))", "array slice step must be positive"),
        ("(md-slice a (dims2 0 1) (dims2 1 2) (dims2 1 18446744073709551615usize))", "array slice out of bounds"),
        ("(md-slice a (dims2 3 0) (dims2 0 1) (dims2 1 1))", "array slice out of bounds"),
        ("(md-permute a (dims1 0))", "array permutation rank mismatch"),
        ("(md-permute a (dims2 1 1))", "array permutation repeats an axis"),
        ("(md-permute a (dims2 0 2))", "array permutation axis out of bounds"),
        ("(md-reshape a (dims1 5))", "array reshape changes the element count"),
        ("(md-reshape a (dims2 18446744073709551615usize 2))", "array shape exceeds storage size limit"),
        ("(md-reshape (md-permute a (dims2 1 0)) (dims1 6))", "array reshape would require copying"),
        ("(md-reshape (md-slice a (dims2 0 0) (dims2 2 2) (dims2 1 1)) (dims1 4))", "array reshape would require copying"),
        ("(md-make (dims2 18446744073709551615usize 2) 0)", "array shape exceeds storage size limit"),
        ("(md-make (dims1 1152921504606846973usize) 0i64)", "array shape exceeds storage size limit"),
    ] {
        let result = run(&format!(
            "(defn main () Unit (let ((a (md-make (dims2 2 3) 0))) {expr} ()))"
        ));
        // A raised String is rendered as a Lisp value, including its quotes.
        let expected = format!("\"{expected}\"");
        assert!(matches!(&result, Err(RuntimeError::UserRaised(msg)) if msg == &expected),
            "{expr}: {result:?}");
    }
}

#[test]
fn composed_view_retains_reference_elements_after_owner_leaves_scope() {
    assert_true(r#"
      (defn surviving-view () (MDArray String)
        (let* ((a (md-make (dims2 3 4) (string-concat "in" "itial")))
               (b (md-permute a (dims2 1 0))))
          (md-slice b (dims2 1 0) (dims2 2 2) (dims2 2 1))))
      (defn main () Bool
        (let ((view (surviving-view)))
          (gc-collect!)
          (md-set! view (dims2 1 1) (string-concat "re" "placed"))
          (gc-collect!)
          (and (string=? (md-linear-ref view 3) "replaced")
               (string=? (md-linear-ref view 0) "initial"))))
    "#);
}

#[test]
fn generated_fixed_accessors_use_the_packed_array_for_each_element_type() {
    assert_true(r#"
      (define-fixed-array Grid grid-ref grid-set! ((+ 1 1) 3))
      (define-fixed-array Scalar scalar-ref scalar-set! ())
      (define-fixed-array Empty empty-ref empty-set! (9223372036854775807 2 0))
      (defn main () Bool
        (let* ((grid (make-array (Grid U16) 7))
               (text-grid (make-array (Grid String) "empty"))
               (scalar (make-array (Scalar I64) 11))
               (empty (make-array (Empty U8) 0)))
          (grid-set! grid 1 2 3456)
          (grid-set! text-grid 0 1 (string-concat "pa" "cked"))
          (scalar-set! scalar 42)
          (gc-collect!)
          (and (= (array-ref grid 5) 3456)
               (= (grid-ref grid 1 2) 3456)
               (= (grid-ref grid 0 2) 7)
               (string=? (grid-ref text-grid 0 1) "packed")
               (= (scalar-ref scalar) 42)
               (= (array-length empty) 0))))
    "#);
}

#[test]
fn fixed_dimensions_and_individual_axes_are_checked() {
    let result = run(r#"
      (define-fixed-array Grid grid-ref grid-set! (2 3))
      (defn main () I64
        (grid-ref (make-array (Grid I64) 0) 0 (+ 3 (args-count))))
    "#);
    assert!(matches!(&result, Err(RuntimeError::UserRaised(msg)) if msg == "\"fixed array index out of bounds\""),
        "{result:?}");

    for (shape, expected) in [
        ("(0 -1 -1)", "array length must not be negative"),
        ("(9223372036854775807 2)", "I64 overflow in type computation"),
    ] {
        let result = run(&format!(
            "(define-fixed-array Bad bad-ref bad-set! {shape})\n(defn main () Unit (make-array (Bad I64) 0) ())"
        ));
        let error = result.expect_err("invalid fixed shape");
        assert!(error.to_string().contains(expected), "{shape}: {error}");
    }
}

#[test]
fn casts_in_constant_indices_truncate_and_extend_at_the_destination_width() {
    assert_true(r#"
      (defn main () Bool
        (let ((a (make-array (Array I64 3) 9)))
          (array-set! a (as-usize (as-u8 258i64)) 42)
          (and (= (array-ref a 2) 42)
               (= (as-i64 (as-i8 255u64)) -1)
               (= (as-i64 (as-u8 -1i64)) 255)
               (= (as-u64 (as-i8 255u64)) 18446744073709551615u64)
               (= (as-usize -1i64) 18446744073709551615usize))))
    "#);
}
