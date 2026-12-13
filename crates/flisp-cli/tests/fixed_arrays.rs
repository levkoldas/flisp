use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, RuntimeError, Value};

fn run(src: &str) -> Result<Value, RuntimeError> {
    NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig { stress_gc: true, poison_freed: true, ..HeapConfig::default() },
        ..RuntimeConfig::default()
    }).compile_and_run_source("fixed_arrays", "fixed_arrays.fl", src)
}

#[test]
fn packed_values_preserve_their_width_and_neighboring_elements() {
    let result = run(r#"
        (defn main () Bool
          (let ((bytes (make-array (Array U8 3) 255))
                (shorts (make-array (Array I16 3) -12345))
                (words (make-array (Array U32 3) 4294967295)))
            (array-set! bytes 1 42)
            (array-set! shorts 1 -32768)
            (array-set! words 1 70000)
            (and (= (array-ref bytes 1) 42)
                 (= (array-ref bytes 2) 255)
                 (= (as-i64 (array-ref shorts 0)) -12345)
                 (= (as-i64 (array-ref shorts 1)) -32768)
                 (= (array-ref words 1) 70000)
                 (= (array-ref words 2) 4294967295))))
    "#);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn packed_f32_reads_and_writes_preserve_bits() {
    let result = run(r#"
        (defn main () F32
          (let ((a (make-array (Array F32 3) -3.5f32)))
            (array-set! a 1 2.5f32)
            (if (= (bitcast-f32-u32 (array-ref a 0)) 3227516928u32)
                (array-ref a (+ 1 (args-count)))
                0.0f32)))
    "#);
    assert!(matches!(result, Ok(Value::F32(n)) if n.to_bits() == 2.5f32.to_bits()), "{result:?}");
}

#[test]
fn length_preserves_initializer_and_operand_effects_even_when_zero() {
    let result = run(r#"
        (defn main () I64
          (let* ((state (cell 0))
                 (empty (make-array (Array I64 0)
                           (begin (cell-set! state (+ (cell-get state) 1)) 8)))
                 (size (array-length
                         (begin (cell-set! state (+ (cell-get state) 10)) empty))))
            (+ (as-i64 size) (cell-get state))))
    "#);
    assert!(matches!(result, Ok(Value::I64(11))), "{result:?}");
}

#[test]
fn boxed_and_nested_reference_arrays_survive_moving_collection() {
    let result = run(r#"
        (defn main () Bool
          (let* ((inner (make-array (Array String 1024) (string-concat "in" "itial")))
                 (outer (box (make-array (Array (Array String 1024) 2) inner))))
            (gc-collect!)
            (array-set! (array-ref (expect (Array (Array String 1024) 2) outer) 1)
                        1023 (string-concat "re" "placed"))
            (cell 1)
            (cell 2)
            (gc-collect!)
            (let ((alias (array-ref (expect (Array (Array String 1024) 2) outer) 0)))
              (and (string=? (array-ref alias 1023) "replaced")
                   (string=? (array-ref alias 0) "initial")))))
    "#);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn array_type_specializes_element_and_length() {
    let result = run(r#"
        (defn (last-of-two T) ((array (Array T 2))) T (array-ref array 1))
        (defn (pass T) ((x T)) T x)
        (defn main () Bool
          (let ((short (pass (make-array (Array U16 2) 500)))
                (long (pass (make-array (Array U16 3) 1000)))
                (texts (make-array (Array String 2) "ok")))
            (and (= (last-of-two short) 500)
                 (= (array-ref long 2) 1000)
                 (= (array-length long) 3)
                 (string=? (last-of-two texts) "ok"))))
    "#);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn array_operations_reject_other_lengths_element_types_and_buffers() {
    for src in [
        "(defn main () (Array U8 2) (make-array (Array U8 3) 0))",
        "(defn main () (Array U8 2) (make-array (Array I8 2) 0))",
        "(defn main () Unit (array-set! (make-array (Array U8 1) 0) 0 7i8))",
        "(defn main () U8 (array-ref (make-buffer 2 1u8) 0))",
        "(defn main () USize (array-length (make-buffer 2 1u8)))",
        "(defn main () I64 (buffer-ref (make-array (Array U8 2) 0) 0))",
        "(defn legacy-ref (x) I64 (buffer-ref x 0)) (defn main () I64 (legacy-ref (make-array (Array U8 2) 0)))",
        "(defn main () (Buffer U8) (make-array (Buffer U8) 0))",
    ] {
        let result = run(src);
        assert!(matches!(result, Err(RuntimeError::InvalidSyntax(_))), "{src}: {result:?}");
    }
}

#[test]
fn reads_and_writes_check_dynamic_indices_against_the_fixed_bound() {
    for (len, src) in [
        (2, "(defn main () U8 (array-ref (make-array (Array U8 2) 0) (+ 2 (args-count))))"),
        (2, "(defn main () Unit (array-set! (make-array (Array U8 2) 0) (+ 2 (args-count)) 1))"),
        (0, "(defn main () U8 (array-ref (make-array (Array U8 0) 0) (args-count)))"),
    ] {
        let result = run(src);
        assert!(matches!(result, Err(RuntimeError::BoundsOutOfRange { index, len: actual })
            if index == len && actual == len), "{src}: {result:?}");
    }
}

#[test]
fn any_casts_use_exact_array_identity_across_native_eval() {
    let result = run(r#"
        (defn main () U16
          (let* ((a (make-array (Array U16 2) 501))
                 (packed (eval (syntax (box a)) (capture-environment a))))
            (array-ref (expect (Array U16 2) packed) 1)))
    "#);
    assert!(matches!(result, Ok(Value::U16(501))), "{result:?}");

    for src in [
        "(defn main () (Array U8 3) (expect (Array U8 3) (box (make-array (Array U8 2) 0))))",
        "(defn main () (Array I8 2) (expect (Array I8 2) (box (make-array (Array U8 2) 0))))",
        "(defn main () (Array U8 2) (expect (Array U8 2) (box (make-buffer 2 0u8))))",
        "(defn main () (Buffer U8) (expect (Buffer U8) (box (make-array (Array U8 2) 0))))",
        "(defn main () (Cell (Array U8 3)) (expect (Cell (Array U8 3)) (box (cell (make-array (Array U8 2) 0)))))",
    ] {
        let result = run(src);
        assert!(matches!(result, Err(RuntimeError::TypeMismatch { .. })), "{src}: {result:?}");
    }
}

#[test]
fn standalone_x86_64_executes_packed_arrays_and_enforces_heap_capacity() {
    struct TempDir(std::path::PathBuf);
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let root = std::env::temp_dir();
    let tmp = (0..).find_map(|n| {
        let path = root.join(format!("flisp-arrays-{}-{n}", std::process::id()));
        match std::fs::create_dir(&path) {
            Ok(()) => Some(TempDir(path)),
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => None,
            Err(err) => panic!("{err}"),
        }
    }).unwrap();

    let program = r#"
        (defn main () I64
          (let* ((a (make-array (Array I16 3) -1))
                 (b (expect (Array I16 3) (box a))))
            (array-set! b 1 42)
            (+ (as-i64 (array-ref a 1)) (as-i64 (array-length b)))))
    "#;
    let exhausted = "(defn main () I64 (array-ref (make-array (Array I64 7340032) 7) 0))";
    for (src, status) in [(program, 45), (exhausted, 2)] {
        std::fs::write(tmp.0.join("array.fl"), src).unwrap();
        let output = std::process::Command::new(env!("CARGO_BIN_EXE_flisp"))
            .current_dir(&tmp.0)
            .args(["build", "array.fl", "--target", "x86_64-linux", "-o", "array.elf"])
            .output().unwrap();
        assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
        let elf = tmp.0.join("array.elf");
        flisp_codegen::verify_elf64(&std::fs::read(&elf).unwrap()).unwrap();
        if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            assert_eq!(std::process::Command::new(&elf).status().unwrap().code(), Some(status));
        }
    }
}
