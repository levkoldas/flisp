use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};

fn run(src: &str) -> Result<Value, RuntimeError> {
    NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc: true,
            poison_freed: true,
            ..HeapConfig::default()
        },
        ..RuntimeConfig::default()
    })
    .compile_and_run_source("scopes", "scopes.fl", src)
}

#[test]
fn normal_exit_joins_children_and_preserves_the_body_result() {
    let result = run(r#"
        (defn main () I64
          (let* ((messages (make-channel 1))
                 (answer (with-task-scope (s)
                           (scope-spawn s (fn () Unit (channel-send! messages 42)))
                           (string-concat "body" " result"))))
            (if (string=? answer "body result")
                (expect I64 (channel-try-recv! messages))
                -1)))
    "#);
    assert!(matches!(result, Ok(Value::I64(42))), "{result:?}");
}

#[test]
fn child_failure_cancels_a_blocked_earlier_sibling_and_propagates() {
    let result = run(r#"
        (defn main () I64
          (let ((ready (make-channel 1))
                (unreleased (make-channel 1)))
            (with-task-scope (s)
              (scope-spawn s (fn () I64
                (channel-send! ready 1)
                (channel-recv! unreleased)))
              (scope-spawn s (fn () I64
                (let ((message (channel-recv! ready)))
                  (if (= message 1) (raise "child failed") 0))))
              0)))
    "#);
    assert!(matches!(&result, Err(RuntimeError::UserRaised(s)) if s.contains("child failed")), "{result:?}");
}

#[test]
fn explicit_cancellation_reaches_a_nested_scope_and_preserves_awaitability() {
    let result = run(r#"
        (defn main () Bool
          (let* ((ready (make-channel 1))
                 (child (with-task-scope (outer)
                          (let ((t (scope-spawn outer (fn () Unit
                                     (with-task-scope (inner)
                                       (scope-spawn inner (fn () Unit
                                         (channel-send! ready 1)
                                         (sleep-ms 600000)))
                                       ())))))
                            (+ 0 (channel-recv! ready))
                            (scope-cancel! outer)
                            (if (scope-cancelled? outer) t (raise "scope is not cancelled"))))))
            (try (begin (await child) false) (catch err true))))
    "#);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn body_failure_cancels_children_without_replacing_the_body_error() {
    let result = run(r#"
        (defn main () I64
          (let ((ready (make-channel 1)))
            (with-task-scope (s)
              (scope-spawn s (fn () Unit
                (channel-send! ready 1)
                (sleep-ms 600000)))
              (+ 0 (channel-recv! ready))
              (raise "body failed"))))
    "#);
    assert!(matches!(&result, Err(RuntimeError::UserRaised(s)) if s.contains("body failed")), "{result:?}");
}

#[test]
fn continuation_escape_closes_scope_but_capture_across_it_is_protected() {
    let escaped = run(r#"
        (defn main () I64
          (let ((ready (make-channel 1)))
            (with-delimiter
              (call/cc (fn ((exit (Continuation I64))) I64
                (with-task-scope (s)
                  (scope-spawn s (fn () Unit
                    (channel-send! ready 1)
                    (sleep-ms 600000)))
                  (+ 0 (channel-recv! ready))
                  (exit 73)))))))
    "#);
    assert!(matches!(escaped, Ok(Value::I64(73))), "{escaped:?}");
    let protected = run(r#"
        (defn main () I64
          (with-delimiter
            (with-task-scope (s)
              (call/cc (fn ((k (Continuation I64))) I64 (k 42))))))
    "#);
    assert!(matches!(protected, Err(RuntimeError::ProtectedExtentCapture)), "{protected:?}");
    let local = run(r#"
        (defn main () I64
          (with-task-scope (s)
            (with-delimiter (call/cc (fn ((k (Continuation I64))) I64 (k 42))))))
    "#);
    assert!(matches!(local, Ok(Value::I64(42))), "{local:?}");
}

#[test]
fn escaped_scope_handles_cannot_spawn_more_children() {
    let result = run(r#"
        (defn main () I64
          (let ((escaped (with-task-scope (s) s)))
            (scope-spawn escaped (fn () I64 1))
            0))
    "#);
    assert!(matches!(result, Err(RuntimeError::InactiveTaskScope)), "{result:?}");
}

#[test]
fn malformed_scope_binders_and_intrinsic_arity_are_rejected() {
    for (src, expected) in [
        ("(defn main () I64 (with-task-scope (s extra) 1))", "exactly one scope binder"),
        ("(defn main () Bool (scope-cancelled?))", "expected 1 arguments"),
    ] {
        let err = run(src).expect_err("malformed task scope accepted");
        assert!(err.to_string().contains(expected), "{err}");
    }
}

#[test]
fn explicit_task_cancellation_is_observed_by_the_poll_intrinsic() {
    let result = run(r#"
        (defn main () Bool
          (let ((ready (make-channel 1))
                (gate (make-channel 1)))
            (let ((child (spawn-task (fn () I64
                           (channel-send! ready 1)
                           (loop ()
                             (if (string=? (any-type-name (channel-try-recv! gate)) "Unit")
                                 (recur)
                                 ()))
                           (check-cancelled!)
                           99))))
              (the I64 (channel-recv! ready))
              (cancel-task! child)
              (channel-send! gate 1)
              (try (begin (await child) false)
                   (catch err (string=? (expect String err) "TaskCancelled"))))))
    "#);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}
