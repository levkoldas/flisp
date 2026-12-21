use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, Value};

fn run(src: &str) {
    let result = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc: true,
            poison_freed: true,
            ..HeapConfig::default()
        },
        ..RuntimeConfig::default()
    })
    .compile_and_run_source("map_entry", "map_entry.fl", src);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn projected_map_lookups_do_not_allocate_options() {
    let mut runtime = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
        ..RuntimeConfig::default()
    });
    let result = runtime.compile_and_run_source("map_entry", "lookup.fl", r#"
        (import std::core (Some None))
        (import std::map)
        (defn fetch ((m (HashMap U64 String)) (key U64)) I64
          (match (hash-map-get-opt m key)
            (None 2)
            ((Some value) (if (string=? value "answer") 40 0))))
        (defn main () I64
          (let ((m (the (HashMap U64 String) (hash-map-new))))
            (hash-map-set! m 7u64 "answer")
            (+ (fetch m 7u64) (fetch m 8u64))))
    "#);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
    assert_eq!(runtime.heap.stats.type_stats(flisp_gc::BuiltInDescs::NATIVE_SUM), (0, 0));
}

#[test]
fn evaluates_arguments_once_and_preserves_the_stored_key_and_value_on_hits() {
    run(r#"
        (module map_entry
          (import std::map)
          (import std::protocol)
          (import std::vec (vec-get))
          (record Key (id U64))
          (defimpl (Eq Key)
            (defn eq? ((a Key) (b Key)) Bool (= (Key-id a) (Key-id b))))
          (defimpl (Hash Key)
            (defn hash ((k Key)) U64 (Key-id k)))
          (defn main () Bool
            (let* ((m (the (HashMap Key (Buffer U8)) (hash-map-new)))
                   (key (make-Key 8u64))
                   (visits (cell 0))
                   (create (fn () (Buffer U8)
                             (cell-set! visits (+ (cell-get visits) 100))
                             (make-buffer 1usize 9u8)))
                   (first (hash-map-get-or-insert-with!
                            (begin (cell-set! visits (+ (cell-get visits) 1)) m)
                            (begin (cell-set! visits (+ (cell-get visits) 10)) key)
                            create))
                   (second (hash-map-get-or-insert-with! m (make-Key 8u64) create)))
              (and (= (cell-get visits) 111)
                   (= (hash-map-len m) 1usize)
                   (identical? key (vec-get (hash-map-keys m) 0usize))
                   (identical? first second)
                   (identical? first (hash-map-get m key))
                   (= (buffer-ref second 0usize) 9u8)))))
    "#);
}

#[test]
fn probes_past_tombstones_and_keeps_reentrant_insertions_even_at_unchanged_length() {
    run(r#"
        (module map_entry
          (import std::map)
          (import std::protocol)
          (record Key (id I64))
          (defimpl (Eq Key)
            (defn eq? ((a Key) (b Key)) Bool (= (Key-id a) (Key-id b))))
          (defimpl (Hash Key)
            (defn hash ((k Key)) U64 1u64))
          (defn main () Bool
            (let ((m (the (HashMap Key I64) (hash-map-with-capacity 14usize))))
              (loop ((i 0))
                (if (< i 14)
                    (begin (hash-map-set! m (make-Key i) i) (recur (+ i 1)))
                    ()))
              (hash-map-delete! m (make-Key 0))
              (let* ((hit (hash-map-get-or-insert-with! m (make-Key 13)
                            (fn () I64 (raise "factory called for displaced key"))))
                     (reused (hash-map-get-or-insert-with! m (make-Key 14) (fn () I64 140)))
                     (winner (hash-map-get-or-insert-with! m (make-Key 15)
                               (fn () I64
                                 (hash-map-delete! m (make-Key 1))
                                 (hash-map-set! m (make-Key 15) 150)
                                 -1)))
                     (grown (hash-map-get-or-insert-with! m (make-Key 16) (fn () I64 160))))
                (and (= hit 13) (= reused 140) (= winner 150) (= grown 160)
                     (= (hash-map-len m) 15usize)
                     (not (hash-map-has? m (make-Key 0)))
                     (not (hash-map-delete! m (make-Key 1)))
                     (= (hash-map-get-or m (make-Key 99) -1) -1)
                     (loop ((i 2))
                       (if (= i 17) true
                           (if (= (hash-map-get m (make-Key i)) (if (< i 14) i (* i 10)))
                               (recur (+ i 1))
                               false))))))))
    "#);
}

#[test]
fn uses_the_current_table_after_factory_growth_clear_and_shrink() {
    run(r#"
        (module map_entry
          (import std::map)
          (defn main () Bool
            (let* ((m (the (HashMap I64 String) (hash-map-new)))
                   (first (hash-map-get-or-insert-with! m -1
                            (fn () String
                              (loop ((i 0))
                                (if (< i 40)
                                    (begin (hash-map-set! m i (i64->string i)) (recur (+ i 1)))
                                    "grown"))))))
              (if (and (= (hash-map-len m) 41usize)
                       (identical? first (hash-map-get m -1))
                       (string=? (hash-map-get m 39) "39"))
                  () (raise "lost a key across rehash"))
              (let ((second (hash-map-get-or-insert-with! m -2
                              (fn () String
                                (hash-map-clear! m)
                                (hash-map-shrink-to-fit! m)
                                (hash-map-set! m 8 "other")
                                "shrunk"))))
                (and (= (hash-map-len m) 2usize)
                     (not (hash-map-has? m -1))
                     (string=? (hash-map-get m 8) "other")
                     (string=? second "shrunk")
                     (identical? second (hash-map-get m -2)))))))
    "#);
}

#[test]
fn factory_raises_without_reserving_a_slot_or_undoing_its_own_effects() {
    run(r#"
        (module map_entry
          (import std::map)
          (defn main () Bool
            (let* ((m (the (HashMap I64 I64) (hash-map-new)))
                   (caught (try
                             (begin
                               (hash-map-get-or-insert-with! m 42
                                 (fn () I64
                                   (hash-map-set! m 5 6)
                                   (raise "factory failed")))
                               false)
                             (catch (message String) (string=? message "factory failed")))))
              (and caught (= (hash-map-len m) 1usize)
                   (not (hash-map-has? m 42))
                   (= (hash-map-get m 5) 6)
                   (= (hash-map-get-or-insert-with! m 42 (fn () I64 7)) 7)
                   (= (hash-map-get m 42) 7)
                   (= (hash-map-len m) 2usize)))))
    "#);
}

#[test]
fn exact_tags_skip_adjacent_false_matches_and_keep_wrapped_iteration_order() {
    run(r#"
        (module map_entry
          (import std::map)
          (import std::protocol)
          (import std::vec (vec-get vec-len))
          (import std::core (Pair-fst Pair-snd))
          (record Key (id U64) (tag U64) (calls (Cell U64)))
          (defimpl (Eq Key)
            (defn eq? ((a Key) (b Key)) Bool
              (if (!= (Key-tag a) (Key-tag b)) (raise "spurious equality") ())
              (cell-set! (Key-calls a) (+ (cell-get (Key-calls a)) 1u64))
              (= (Key-id a) (Key-id b))))
          (defimpl (Hash Key)
            (defn hash ((k Key)) U64 (bit-or 1u64 (shl (Key-tag k) 57u32))))
          (defn main () Bool
            (let ((m (the (HashMap Key U64) (hash-map-new))) (calls (cell 0u64)))
              (loop ((i 0u64))
                (if (= i 10u64) ()
                    (let ((tag (cond ((= i 7u64) 127u64) ((= i 8u64) 0u64) (else i))))
                      (hash-map-set! m (make-Key i tag calls) (+ i 100u64))
                      (recur (+ i 1u64)))))
              (cell-set! calls 0u64)
              (if (or (hash-map-has? m (make-Key 99u64 0u64 calls)) (!= (cell-get calls) 2u64))
                  (raise "wrong equality count") ())
              (hash-map-delete! m (make-Key 0u64 0u64 calls))
              (hash-map-set! m (make-Key 10u64 64u64 calls) 110u64)
              (let ((ks (hash-map-keys m)) (vs (hash-map-values m)) (ps (hash-map-entries m)))
                (and (= (vec-len ks) 10usize) (= (vec-len vs) 10usize) (= (vec-len ps) 10usize)
                     (= (hash-map-get m (make-Key 8u64 0u64 calls)) 108u64)
                     (= (hash-map-get m (make-Key 7u64 127u64 calls)) 107u64)
                     (loop ((i 0usize))
                       (if (= i 10usize) true
                           (let ((k (vec-get ks i)) (v (vec-get vs i)) (p (vec-get ps i))
                                 (expected (if (< i 3usize) (+ i 8usize) (- i 2usize))))
                             (if (and (= (Key-id k) (as-u64 expected)) (= v (+ 100u64 (Key-id k)))
                                      (identical? k (Pair-fst p)) (= v (Pair-snd p)))
                                 (recur (+ i 1usize)) false)))))))))
    "#);
}

#[test]
fn failed_rehash_keeps_old_entries_and_retries_hash_in_slot_order() {
    run(r#"
        (module map_entry
          (import std::map)
          (import std::protocol)
          (record Key (id I64) (log (Cell I64)) (fail (Cell Bool)))
          (defimpl (Eq Key)
            (defn eq? ((a Key) (b Key)) Bool (= (Key-id a) (Key-id b))))
          (defimpl (Hash Key)
            (defn hash ((k Key)) U64
              (let ((id (Key-id k)) (log (Key-log k)))
                (cell-set! log (+ (* 10 (cell-get log)) id))
                (if (and (= id 3) (cell-get (Key-fail k))) (raise "rehash failed") 0u64))))
          (defn main () Bool
            (let ((m (the (HashMap Key String) (hash-map-new))) (log (cell 0)) (fail (cell false)))
              (loop ((i 0))
                (if (= i 14) ()
                    (begin (hash-map-set! m (make-Key i log fail) (i64->string i)) (recur (+ i 1)))))
              (cell-set! log 0)
              (cell-set! fail true)
              (let ((caught (try (begin (hash-map-set! m (make-Key 14 log fail) "new") false)
                                 (catch (message String) (string=? message "rehash failed")))))
                (cell-set! fail false)
                (and caught (= (cell-get log) 140123) (= (hash-map-len m) 14usize)
                     (not (hash-map-has? m (make-Key 14 log fail)))
                     (begin (hash-map-set! m (make-Key 14 log fail) "new") true)
                     (= (hash-map-len m) 15usize)
                     (string=? (hash-map-get m (make-Key 14 log fail)) "new")
                     (loop ((i 0))
                       (if (= i 14) true
                           (if (string=? (hash-map-get m (make-Key i log fail)) (i64->string i))
                               (recur (+ i 1)) false))))))))
    "#);
}

#[test]
fn lookup_observes_resize_during_hash_and_update_checks_a_reused_lane() {
    run(r#"
        (module map_entry
          (import std::map)
          (import std::protocol)
          (record Key (id I64) (before (Fn () Unit)))
          (defimpl (Eq Key)
            (defn eq? ((a Key) (b Key)) Bool (= (Key-id a) (Key-id b))))
          (defimpl (Hash Key)
            (defn hash ((k Key)) U64
              (let ((f (Key-before k))) (f) 3u64)))
          (defn plain ((id I64)) Key (make-Key id (fn () Unit ())))
          (defn main () Bool
            (let* ((m (the (HashMap Key I64) (hash-map-new)))
                   (query (make-Key 0 (fn () Unit
                            (loop ((i 0))
                              (if (= i 15) ()
                                  (begin (hash-map-set! m (plain i) (+ 10 i)) (recur (+ i 1)))))))))
              (and (= (hash-map-get m query) 10)
                   (= (hash-map-update! m (plain 0) 0 (fn ((old I64)) I64
                        (hash-map-delete! m (plain 0))
                        (hash-map-set! m (plain 99) 999)
                        (+ old 32))) 42)
                   (= (hash-map-get m (plain 99)) 999)
                   (= (hash-map-get m (plain 0)) 42)
                   (= (hash-map-len m) 16usize)))))
    "#);
}
