#![cfg(all(target_arch = "x86_64", any(target_os = "linux", windows)))]

use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::PathBuf;
use std::process::Command;

struct SourceFile(PathBuf);

impl SourceFile {
    fn create(source: &str) -> Self {
        for id in 0.. {
            let path = std::env::temp_dir().join(format!("flisp-allocation-{}-{id}.fl", std::process::id()));
            match File::create_new(&path) {
                Ok(mut file) => {
                    let source_file = Self(path);
                    file.write_all(source.as_bytes()).unwrap();
                    return source_file;
                }
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => panic!("create {}: {err}", path.display()),
            }
        }
        unreachable!()
    }
}

impl Drop for SourceFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn profile(source: &SourceFile) -> String {
    let output = Command::new(env!("CARGO_BIN_EXE_flisp"))
        .arg("run")
        .arg(&source.0)
        .args(["--stress-gc", "--profile-alloc"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    String::from_utf8(output.stdout).unwrap()
}

#[test]
fn checked_ranges_do_not_materialize_intermediate_strings_or_slices() {
    let source = SourceFile::create(r#"
        (defn main () Bool
          (let* ((s (string-concat "**" " 123 **")) (p (make-buffer 18 7u16))
                 (q (freeze-buffer (make-buffer 19 7u16))))
            (and (= (string->i64 (string-slice s 2 7)) 123)
                 (= (string->f64 (string-trim (string-slice s 2 7))) 123.0)
                 (equal? "123" (string-slice s 3 6))
                 (= (string-byte-at (string-slice s 3 6) 1) 50u8)
                 (= (string-byte-len (string-trim (string-slice s 2 7))) 3usize)
                 (string-starts-with? (string-slice s 3 6) "12")
                 (string=? (string-slice s 0 2) (string-slice s 7 9))
                 (equal? (subslice (buffer->read-slice p) 1 18) (subslice (frozen->read-slice q) 2 19)))))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("true"), "{stdout}");
    let strings: Vec<_> = stdout.lines().filter(|row| row.contains(" type=String ")).collect();
    assert_eq!(strings.len(), 1, "{stdout}");
    assert!(strings[0].contains("allocs=1 "), "{stdout}");
    assert!(!stdout.contains(" type=NativeSlice "), "{stdout}");
}

#[test]
fn readonly_byte_conversions_need_no_copy_and_unique_edits_need_one() {
    let source = SourceFile::create(r#"
        (defn main () Bool
          (let* ((s (string-concat "!λ" "a?")) (v (buffer->read-slice (string->bytes s))))
            (gc-collect!)
            (and (= (length v) 5usize) (= (ref v 2usize) 187u8)
                 (= (buffer-ref (string->bytes (string-slice s 1 4)) 0) 206u8)
                 (= (buffer-length (string->bytes (string-slice s 1 3))) 2usize))))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("true"), "{stdout}");
    assert!(stdout.contains("[profile] allocs=1 "), "{stdout}");
    assert!(stdout.contains(" type=String allocs=1 "), "{stdout}");
    let source = SourceFile::create(r#"
        (defn main () String
          (let ((b (string->bytes "abcdefghijk")))
            (buffer-set! b 1 90u8)
            (bytes->string b)))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("\"aZcdefghijk\""), "{stdout}");
    assert!(stdout.contains("[profile] allocs=1 "), "{stdout}");
    assert!(stdout.contains(" type=Buffer<U8> allocs=1 "), "{stdout}");
}

#[test]
fn seeded_reductions_do_not_allocate_single_use_windows() {
    let source = SourceFile::create(r#"
        (defn main () Bool
          (let ((a (make-buffer 130 7i16)) (b (freeze-buffer (make-buffer 67 0.5f32))))
            (and (= (reduce-ordered (subslice (buffer->slice a) 1 128) -1i16) 888i16)
                 (= (reduce-fast (subslice (buffer->read-slice b) 2 65) 0.25f32) 31.75f32))))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("true"), "{stdout}");
    assert!(!stdout.contains(" type=NativeSlice "), "{stdout}");
}

#[test]
fn arithmetic_between_overlapping_windows_needs_no_slice_objects() {
    let source = SourceFile::create(r#"
        (defn slide ((b (Buffer U8)) (lo USize) (hi USize) (delta USize) (value U8)) Unit
          (slice-fill! (subslice (buffer->slice b) lo hi) (+ value 1u8))
          (slice-copy! (subslice (buffer->slice b) (+ lo delta) (+ hi delta))
                       (subslice (buffer->read-slice b) lo (- (buffer-length b) delta))))
        (defn main () String
          (let ((b (make-buffer 18 65u8)))
            (slide b 1usize 15usize 3usize 65u8)
            (bytes->string b)))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("\"ABBBBBBBBBBBBBBBBB\""), "{stdout}");
    assert!(!stdout.contains(" type=NativeSlice "), "{stdout}");
}

#[test]
fn transient_views_leave_only_their_owners_and_result_in_the_allocation_profile() {
    let source = SourceFile::create(r#"
        (defn main () String
          (let* ((a (make-buffer 6 65u8)) (b (make-buffer 6 66u8))
                 (whole (buffer->slice a)) (readonly (buffer->read-slice whole)))
            (set! whole 0 67u8)
            (let ((value (ref readonly 0)) (n (length readonly)))
              (slice-fill! (subslice (buffer->slice b) 1 4) value)
              (slice-copy! (subslice (buffer->slice a) 1 4) (subslice (buffer->read-slice b) 1 4))
              (bytes->string (subslice (buffer->read-slice a) 0 n)))))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("\"CCCCAA\""), "{stdout}");
    assert!(!stdout.contains(" type=NativeSlice "), "{stdout}");
}

#[test]
fn profiled_decimal_concat_charges_only_the_final_string_to_the_consumer() {
    let source = SourceFile::create(concat!(
        "(defn main () USize\n",
        "  (let ((suffix \"λ\"))\n",
        "    (string-byte-len\n",
        "      (string-concat\n",
        "        (i64->string -17) suffix))))\n",
    ));
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("5"));
    let sites: Vec<_> = stdout.lines().filter(|row| row.contains(" type=String ")).collect();
    assert_eq!(sites.len(), 1, "{stdout}");
    let prefix = format!("[profile] site={}:4:", source.0.display());
    assert!(sites[0].starts_with(&prefix) && sites[0].contains("allocs=1 "), "{stdout}");
}

#[test]
fn mixed_scalar_formatting_allocates_only_the_combined_string() {
    let source = SourceFile::create(r#"
        (defn render ((number F64) (flag Bool) (letter Char)) String
          (string-concat (string-concat (f64->string number) (char->string letter))
                         (string-concat (bool->string flag) (f64->string -0.0))))
        (defn main () String (render -0.000125 true (u32->char 955u32)))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("\"-0.000125λtrue-0\""), "{stdout}");
    assert!(stdout.contains("[profile] allocs=1 "), "{stdout}");
    assert!(stdout.contains(" type=String allocs=1 "), "{stdout}");
}

#[test]
fn mixed_literal_concatenation_crosses_scalar_casts_but_not_observable_calls() {
    let source = SourceFile::create(r#"
        (defn row ((i USize) (s String)) String
          (string-concat (string-concat "head:" s) (string-concat ":" (u64->string (as-u64 (+ i 7usize))))))
        (defn main () String
          (let ((s (i64->string -7)))
            (string-concat (row (string-byte-len s) s) (begin (gc-collect!) "!"))))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("\"head:-7:9!\""), "{stdout}");
    let objects: Vec<_> = stdout.lines().filter(|row| row.contains(" type=String ")).collect();
    assert_eq!(objects.len(), 3, "{stdout}");
}

#[test]
fn profiled_private_utf8_builders_charge_the_buffer_site_once() {
    let source = SourceFile::create(concat!(
        "(defn main () String\n",
        "  (let ((bytes (make-buffer 2usize 65u8)))\n",
        "    (buffer-set! bytes 1usize 66u8)\n",
        "    (bytes->string bytes)))\n",
    ));
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("\"AB\""), "{stdout}");
    let sites: Vec<_> = stdout.lines().filter(|row| row.starts_with("[profile] site=")).collect();
    assert_eq!(sites.len(), 1, "{stdout}");
    assert!(sites[0].starts_with(&format!("[profile] site={}:2:", source.0.display())), "{stdout}");
    assert!(sites[0].ends_with("type=(Buffer U8) allocs=1 bytes=24"), "{stdout}");
}

#[test]
fn checked_writer_keeps_private_buffer_ownership() {
    let source = SourceFile::create(r#"
        (defn write! ((dst (Buffer U8)) (s String) (n USize)) Unit
          (loop ((i 0usize))
            (if (< i n)
                (begin (buffer-set! dst i (string-byte-at s i)) (recur (+ i 1usize)))
                ())))
        (defn build ((s String) (n USize)) String
          (let ((out (the (Buffer U8) (make-zeroed-buffer n))))
            (write! out s n)
            (bytes->string out)))
        (defn main () String (build "Aλ" 3usize))
    "#);
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("\"Aλ\""));
    assert_eq!(stdout.lines().filter(|row| row.contains(" type=String ")).count(), 1, "{stdout}");
    assert!(stdout.contains(" type=(Buffer U8) allocs=1 "), "{stdout}");
}

#[test]
fn profiled_native_allocations_distinguish_two_sites_of_the_same_type() {
    let source = SourceFile::create(concat!(
        "(defn main () I64\n",
        "  (let* ((a (cell 19))\n",
        "         (b (cell 23)))\n",
        "    (if (identical? a b) 0 (+ (cell-get a) (cell-get b)))))\n",
    ));
    let stdout = profile(&source);
    assert_eq!(stdout.lines().next(), Some("42"));
    let bytes = |line| {
        let prefix = format!("[profile] site={}:{line}:13 type=(Cell I64) allocs=1 bytes=", source.0.display());
        stdout.lines().find_map(|row| row.strip_prefix(&prefix))
            .unwrap_or_else(|| panic!("missing allocation at line {line}:\n{stdout}"))
            .parse::<u64>()
            .unwrap()
    };
    let first = bytes(2);
    assert!(first > 0);
    assert_eq!(bytes(3), first);
}
