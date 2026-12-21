use std::fmt::Write as _;
use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, Value};

fn run_bool_under_stress(src: &str) {
    let mut rt = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc: true,
            poison_freed: true,
            ..HeapConfig::default()
        },
        ..RuntimeConfig::default()
    });
    let result = rt.compile_and_run_source("collections", "collections.fl", src);
    assert!(matches!(result, Ok(Value::Bool(true))), "got {result:?}");
}

#[test]
fn hash_map_keeps_wrapped_clusters_searchable_after_delete_and_resize() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::map)
          (import std::vec)
          (import std::protocol)

          (record Key (id I64) (home U64) (label String))
          (defimpl (Eq Key)
            (defn eq? ((a Key) (b Key)) Bool
              (and (= (Key-id a) (Key-id b)) (= (Key-home a) (Key-home b)))))
          (defimpl (Hash Key)
            (defn hash ((k Key)) U64 (Key-home k)))

          (defn main () Bool
            (let ((m (the (HashMap Key String) (hash-map-new))))
              (hash-map-set! m (make-Key -1 15u64 "removed") "old")
              (hash-map-set! m (make-Key -2 0u64 "at home") "zero")
              (hash-map-set! m (make-Key -3 15u64 "spilled") "wrapped")
              (let ((removed (hash-map-delete! m (make-Key -1 15u64 "lookup"))))
                ; The key already at slot 0 cannot shift to slot 15; the wrapped key can.
                (if (and removed
                         (and (string=? (hash-map-get m (make-Key -2 0u64 "query")) "zero")
                              (string=? (hash-map-get m (make-Key -3 15u64 "query")) "wrapped")))
                    ()
                    (raise "wraparound deletion broke a cluster")))
              (hash-map-set! m (make-Key -3 15u64 "equivalent") "updated")
              (loop ((i 0))
                (if (< i 36)
                    (begin
                      (hash-map-set! m (make-Key i 15u64 "insert") (i64->string i))
                      (recur (+ i 1)))
                    ()))
              (loop ((i 0))
                (if (< i 36)
                    (if (hash-map-delete! m (make-Key i 15u64 "delete"))
                        (recur (+ i 2))
                        (raise "lost key during deletion"))
                    ()))
              (loop ((i 0))
                (if (< i 12)
                    (begin
                      (hash-map-set! m (make-Key i 15u64 "reinsert") "new")
                      (recur (+ i 2)))
                    ()))
              (if (and (= (hash-map-len m) 26) (= (vec-len (hash-map-keys m)) 26))
                  ()
                  (raise "incorrect number of distinct keys"))
              (let ((keys (hash-map-keys m)))
                (loop ((i 0))
                  (if (= i (vec-len keys))
                      (raise "replacement key not found")
                      (let ((key (vec-get keys i)))
                        (if (= (Key-id key) -3)
                            (if (string=? (Key-label key) "equivalent")
                                ()
                                (raise "set retained the previous key"))
                            (recur (+ i 1)))))))
              (if (and (string=? (hash-map-get m (make-Key -2 0u64 "query")) "zero")
                       (string=? (hash-map-get m (make-Key -3 15u64 "query")) "updated"))
                  ()
                  (raise "resize or deletion lost a surviving key"))
              (loop ((i 0))
                (if (= i 36)
                    true
                    (let* ((k (make-Key i 15u64 "query"))
                           (expected (cond ((!= (bit-and i 1) 0) (i64->string i))
                                           ((< i 12) "new")
                                           (else "missing"))))
                      (if (string=? (hash-map-get-or m k "missing") expected)
                          (recur (+ i 1))
                          (raise "lookup after reinsert returned the wrong value"))))))))
        "#,
    );
}

#[test]
fn vector_sum_wraps_and_ignores_unused_capacity() {
    run_bool_under_stress(r#"
        (module collections
          (import std::vec)
          (defn main () Bool
            (let ((v (the (Vec I64) (vec-with-capacity 128))))
              (and (= (vec-i64-sum v) 0)
                   (begin
                     (vec-push! v 9223372036854775807i64)
                     (vec-push! v 2)
                     (vec-push! v 123)
                     (vec-pop! v)
                     (= (vec-i64-sum v) -9223372036854775807i64))))))
    "#);
}

#[test]
fn packed_vector_grows_updates_and_reuses_slots() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::vec)
          (import std::string (string-split))
          (defn main () Bool
            (let ((v (the (Vec U8) (vec-with-capacity 0))))
              (loop ((i 0))
                (if (< i 24)
                    (begin (vec-push! v (as-u8 (+ i 200))) (recur (+ i 1)))
                    ()))
              (vec-set! v 1 17u8)
              (let ((last (vec-pop! v)))
                (vec-push! v 40u8)
                (and (= last 223u8)
                     (and (= (vec-len v) 24)
                          (and (= (vec-get v 0) 200u8)
                               (and (= (vec-get v 1) 17u8)
                                    (and (= (vec-get v 23) 40u8)
                                         (string=? (vec-str-join (string-split "λ,世界,,a" ",") "—")
                                                   "λ—世界——a"))))))))))
        "#,
    );
}

#[test]
fn packed_shifts_and_self_append_preserve_the_initialized_prefix_on_overflow() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::vec)
          (defn main () Bool
            (let ((v (the (Vec U8) (vec-with-capacity 64))))
              (loop ((i 0usize))
                (if (< i 31)
                    (begin (vec-push! v (as-u8 i)) (recur (+ i 1)))
                    ()))
              (vec-append! v v)
              (vec-insert! v 2 255u8)
              (if (= (vec-remove! v 20) 19u8) () (raise "wrong removed value"))
              (let ((overflow (try (begin (vec-reserve! v 18446744073709551615usize) false)
                                   (catch (e String) (string=? e "OverflowError: vector capacity overflow")))))
                (if (and overflow (= (vec-len v) 62))
                    (loop ((i 0usize))
                      (if (= i 62)
                          true
                          (let ((expected (cond ((= i 2) 255u8)
                                                ((and (> i 2) (< i 20)) (as-u8 (- i 1)))
                                                (else (as-u8 (% i 31))))))
                            (if (= (vec-get v i) expected) (recur (+ i 1)) false))))
                    false)))))
        "#,
    );
}

#[test]
fn insertion_preserves_reference_identity_across_growth_and_self_append() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::vec)
          (record Item (id I64))
          (defn main () Bool
            (let ((v (the (Vec Item) (vec-with-capacity 0))))
              (loop ((i 0))
                (if (< i 8)
                    (begin (vec-insert! v (vec-len v) (make-Item i)) (recur (+ i 1)))
                    ()))
              (vec-insert! v 3 (vec-get v 7))
              (vec-insert! v 0 (vec-get v 3))
              (vec-append! v v)
              (gc-collect!)
              (if (and (= (vec-len v) 20) (identical? (vec-get v 0) (vec-get v 4)))
                  (loop ((i 0usize))
                    (if (= i 10)
                        true
                        (let ((expected (cond ((or (= i 0) (= i 4)) 7)
                                              ((< i 4) (- (as-i64 i) 1))
                                              (else (- (as-i64 i) 2)))))
                          (if (and (= (Item-id (vec-get v i)) expected)
                                   (identical? (vec-get v i) (vec-get v (+ i 10))))
                              (recur (+ i 1))
                              false))))
                  false))))
        "#,
    );
}

#[test]
fn galloping_merges_move_overlapping_reference_runs_in_both_directions() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::vec)
          (record Entry (key I64) (index USize))
          (defn check ((left USize) (right USize)) Bool
            (let* ((mid (* 3usize left))
                   (n (+ mid (* 3usize right)))
                   (v (the (Vec Entry) (vec-with-capacity n))))
              (loop ((i 0usize))
                (if (< i n)
                    (let ((key (if (< i mid)
                                   (+ 1 (* 2 (as-i64 (/ i left))))
                                   (* 2 (as-i64 (/ (- i mid) right))))))
                      (vec-push! v (make-Entry key i))
                      (recur (+ i 1)))
                    ()))
              (vec-sort-by! v (fn ((a Entry) (b Entry)) I64 (- (Entry-key a) (Entry-key b))))
              (gc-collect!)
              (loop ((i 0usize))
                (if (= i n)
                    true
                    (let* ((group (/ i (+ left right)))
                           (offset (% i (+ left right)))
                           (original (if (< offset right)
                                         (+ mid (+ (* group right) offset))
                                         (+ (* group left) (- offset right)))))
                      (if (= (Entry-index (vec-get v i)) original) (recur (+ i 1)) false))))))
          (defn main () Bool (and (check 12 20) (check 20 12))))
        "#,
    );
}

#[test]
fn descending_run_reversal_stops_before_equal_neighbors() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::vec)
          (record Item (key I64))
          (defn main () Bool
            (let ((v (the (Vec Item) (vec-new))) (duplicate (make-Item 1)))
              (loop ((i 64))
                (if (> i 0)
                    (begin (vec-push! v (make-Item i)) (recur (- i 1)))
                    ()))
              (let ((first (vec-get v 63)))
                (vec-push! v duplicate)
                (vec-sort-by! v (fn ((a Item) (b Item)) I64 (- (Item-key a) (Item-key b))))
                (and (identical? (vec-get v 0) first)
                     (and (identical? (vec-get v 1) duplicate)
                          (= (Item-key (vec-get v 64)) 64)))))))
        "#,
    );
}

#[test]
fn deque_growth_preserves_both_segments_and_clear_releases_wrapped_roots() {
    run_bool_under_stress(r#"
        (module collections
          (import std::collections)
          (defn load! ((d (Deque (Buffer U8)))) Unit
            (loop ((i 0usize))
              (if (< i 36usize)
                  (begin (deque-push-back! d (make-buffer 8192 (as-u8 i))) (recur (+ i 1usize)))
                  ()))
            (loop ((i 0usize))
              (if (< i 35usize)
                  (if (= (buffer-ref (deque-pop-front! d) 8191) (as-u8 i))
                      (recur (+ i 1usize)) (raise "front")) ()))
            (loop ((i 36usize))
              (if (< i 99usize)
                  (begin (deque-push-back! d (make-buffer 8192 (as-u8 i))) (recur (+ i 1usize)))
                  ())))
          (defn main () Bool
            (let ((d (the (Deque (Buffer U8)) (deque-new))) (q (the (Deque U16) (deque-new))))
              (load! d)
              (gc-collect!)
              (let ((before (gc-live-bytes)))
                (deque-clear! d)
                (gc-collect!)
                (if (< before (+ (gc-live-bytes) 524288u64)) (raise "retained elements") ())
                (deque-clear! d)
                (deque-push-front! d (make-buffer 1 45u8))
                (loop ((i 0usize))
                  (if (< i 135usize)
                      (begin
                        (if (< i 3usize) (deque-push-front! q (as-u16 (- 2usize i))) (deque-push-back! q (as-u16 i)))
                        (recur (+ i 1usize))) ()))
                (let ((front (the (Deque String) (deque-new))))
                  (loop ((i 0))
                    (if (< i 66)
                        (begin (deque-push-front! front (i64->string i)) (recur (+ i 1))) ()))
                  (gc-collect!)
                  (loop ((i 0))
                    (if (< i 66)
                        (if (string=? (deque-pop-back! front) (i64->string i)) (recur (+ i 1)) (raise "back")) ())))
                (and (= (buffer-ref (deque-pop-back! d) 0) 45u8) (deque-empty? d)
                     (loop ((i 135usize))
                       (if (= i 0usize) (deque-empty? q)
                           (let ((j (- i 1usize)))
                             (if (= (deque-pop-back! q) (as-u16 j)) (recur j) false)))))))))
    "#);
}

#[test]
fn popped_cleared_and_deleted_references_are_collectible() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::map)
          (import std::vec)
          (import std::protocol)
          (record Key (id I64) (payload (Buffer U8)))
          (defimpl (Eq Key)
            (defn eq? ((a Key) (b Key)) Bool (= (Key-id a) (Key-id b))))
          (defimpl (Hash Key)
            (defn hash ((k Key)) U64 (as-u64 (Key-id k))))

          ; Large buffers make the loss of each individual reference measurable;
          ; helpers keep temporary roots off the stack at the collection points.
          (defn fill! ((v (Vec (Buffer U8))) (m (HashMap Key (Buffer U8)))) Unit
            (vec-push! v (make-buffer 32768 34u8))
            (vec-push! v (make-buffer 32768 45u8))
            (vec-push! v (make-buffer 32768 56u8))
            (if (= (buffer-ref (vec-remove! v 1) 32767) 45u8) () (raise "wrong removed buffer"))
            (hash-map-set! m (make-Key 42 (make-buffer 32768 1u8)) (make-buffer 32768 2u8)))
          (defn pop-ok? ((v (Vec (Buffer U8)))) Bool
            (= (buffer-ref (vec-pop! v) 32767) 56u8))

          (defn main () Bool
            (let ((v (the (Vec (Buffer U8)) (vec-new)))
                  (m (the (HashMap Key (Buffer U8)) (hash-map-new))))
              (fill! v m)
              (gc-collect!)
              (let ((before (gc-live-bytes)))
                (if (pop-ok? v) () (raise "pop returned the wrong element"))
                (gc-collect!)
                (let ((after-pop (gc-live-bytes)))
                  (vec-clear! v)
                  (gc-collect!)
                  (let ((after-clear (gc-live-bytes)))
                    (if (hash-map-delete! m (make-Key 42 (make-buffer 0 0u8)))
                        ()
                        (raise "could not delete the stored key"))
                    (gc-collect!)
                    (let ((after-delete (gc-live-bytes)))
                      (cond
                        ((< before (+ after-pop 32768u64)) (raise "pop retained its element"))
                        ((< after-pop (+ after-clear 32768u64)) (raise "clear retained its element"))
                        ((< after-clear (+ after-delete 65536u64)) (raise "delete retained its key or value"))
                        (else (and (= (vec-len v) 0) (= (hash-map-len m) 0)))))))))))
        "#,
    );
}

#[test]
fn sorted_vectors_preserve_reference_order_for_equal_keys_across_merges() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::vec)
          (import std::protocol (Ord cmp))
          (record Entry (key I64) (position I64) (label String))
          (defimpl (Ord Entry)
            (defn cmp ((a Entry) (b Entry)) I64 (- (Entry-key a) (Entry-key b))))
          (defn main () Bool
            (let ((v (the (Vec Entry) (vec-new))))
              (loop ((i 0))
                (if (< i 37)
                    (begin
                      (vec-push! v (make-Entry (- 2 (% i 3)) i (i64->string i)))
                      (recur (+ i 1)))
                    ()))
              (vec-sort! v)
              (loop ((i 0) (last-key -1) (last-position -1))
                (if (= i 37)
                    true
                    (let* ((entry (vec-get v i))
                           (key (Entry-key entry))
                           (position (Entry-position entry)))
                      (if (and (or (> key last-key) (and (= key last-key) (> position last-position)))
                               (string=? (Entry-label entry) (i64->string position)))
                          (recur (+ i 1) key position)
                          false)))))))
        "#,
    );
}

#[test]
fn narrow_vector_elements_stay_packed_without_adjacent_slot_corruption() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::vec)
          (defn main () Bool
            (let ((a (the (Vec I16) (vec-with-capacity 2)))
                  (b (the (Vec U32) (vec-with-capacity 2))))
              (vec-push! a -121i16)
              (vec-push! a -20000i16)
              (vec-push! a -32768i16)
              (vec-push! b 4000000000u32)
              (vec-push! b 2147483648u32)
              (vec-push! b 4294967295u32)
              (and (= (as-i64 (vec-pop! a)) -32768)
                   (and (= (as-i64 (vec-get a 0)) -121)
                        (and (= (as-i64 (vec-get a 1)) -20000)
                             (and (= (vec-pop! b) 4294967295u32)
                                  (and (= (vec-get b 0) 4000000000u32)
                                       (= (vec-get b 1) 2147483648u32)))))))))
        "#,
    );
}

#[test]
fn character_protocols_use_unicode_scalar_values() {
    run_bool_under_stress(
        r#"
        (module collections
          (import std::map)
          (import std::protocol)
          (defn main () Bool
            (let* ((table (the (HashMap Char I64) (hash-map-new)))
                   (lambda (u32->char 955u32)))
              (hash-map-set! table #\λ 7)
              (and (= (hash-map-get table lambda) 7)
                   (and (< (cmp #\α lambda) 0)
                        (string=? (to-string lambda) "λ"))))))
        "#,
    );
}

#[test]
fn moving_collection_preserves_live_references_across_multiple_mask_words() {
    let mut source = String::from("(defn main () Bool (let* (");
    for i in 0..70 {
        write!(source, "(x{i} (string-concat \"root\" (i64->string {i})))").unwrap();
    }
    source.push_str(") (gc-collect!)");
    for i in 0..70 {
        write!(
            source,
            "(if (string=? x{i} \"root{i}\") () (raise \"lost live root {i}\"))"
        )
        .unwrap();
    }
    source.push_str("true))");
    run_bool_under_stress(&source);
}
