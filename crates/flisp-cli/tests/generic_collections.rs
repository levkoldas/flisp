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
            (vec-push! v (make-buffer 32768 56u8))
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
