use flisp_gc::HeapConfig;
use flisp_runtime::{NativeRuntime, RuntimeConfig, Value};

fn run_under_stress(body: &str) {
    let source = format!("(module text_ranges (import std::test) {body})");
    let result = NativeRuntime::new(RuntimeConfig {
        heap: HeapConfig {
            stress_gc: true,
            poison_freed: true,
            ..HeapConfig::default()
        },
        ..RuntimeConfig::default()
    })
    .compile_and_run_source("text_ranges", "text_ranges.fl", &source);
    assert!(matches!(result, Ok(Value::Bool(true))), "{result:?}");
}

#[test]
fn telemetry_decodes_owned_rows_and_rejects_malformed_fields() {
    run_under_stress(concat!(
        include_str!("../src/bench/applications/telemetry.fl"),
        r#"
        (defn mix ((state U64) (value U64)) U64 (+ (* state 1664525u64) value))
        (defn checkpoint () Unit (gc-collect!))
        (defn reject ((line String) (expected String)) Unit
          (assert-eq-str (try (begin (decode line) "") (catch (e String) e)) expected line))
        (defn main () Bool
          (let ((row (decode (string-concat "0|Boiler-A" "|010020FDFEff"))))
            (gc-collect!)
            (assert-eq-u64 (Reading-id row) 0u64 "id")
            (assert-eq-str (Reading-sensor row) "boiler-a" "sensor")
            (let ((p (Reading-payload row)))
              (assert-true (and (= (buffer-length p) 6usize)
                                (= (buffer-ref p 0usize) 1u8) (= (buffer-ref p 1usize) 0u8)
                                (= (buffer-ref p 2usize) 32u8) (= (buffer-ref p 3usize) 253u8)
                                (= (buffer-ref p 4usize) 254u8) (= (buffer-ref p 5usize) 255u8))
                           "decoded payload")))
          (reject "0" "TelemetryError: missing separator")
          (reject "0|sensor" "TelemetryError: missing separator")
          (reject "0|sensor|00|" "TelemetryError: extra separator")
          (reject "bad|λ|gg|" "TelemetryError: extra separator")
          (reject "bad|λ" "TelemetryError: missing separator")
          (reject "0|λ|/0" "CodecError: invalid hex character")
          (reject "0|λ|0:" "CodecError: invalid hex character")
          (reject "0|λ|@0" "CodecError: invalid hex character")
          (reject "0|λ|0`" "CodecError: invalid hex character")
          (reject "0|λ|λ" "CodecError: invalid hex character")
          (reject "/|sensor|00" "ParseError: expected decimal digits")
          (reject ":|sensor|00" "ParseError: expected decimal digits")
          (let* ((row (decode "3|λAZ界|09AaFf")) (data (Reading-payload row)))
            (assert-eq-str (Reading-sensor row) "λaz界" "sensor byte offsets")
            (assert-true (and (= (buffer-ref data 0usize) 9u8)
                              (= (buffer-ref data 1usize) 170u8)
                              (= (buffer-ref data 2usize) 255u8)) "mixed case hex boundaries"))
          (reject "|sensor|00" "ParseError: expected decimal digits")
          (reject "1x|sensor|00" "ParseError: expected decimal digits")
          (reject "-1|sensor|00" "ParseError: expected decimal digits")
          (reject " 1|sensor|00" "ParseError: expected decimal digits")
          (reject "9223372036854775808|sensor|00" "OverflowError: decimal exceeds I64")
          (reject "922337203685477581x|A|" "ParseError: expected decimal digits")
          (reject "9223372036854775808x|A|" "OverflowError: decimal exceeds I64")
          (reject "18446744073709551616|sensor|00" "OverflowError: decimal exceeds I64")
          (reject "9223372036854775808|bad|GG|" "TelemetryError: extra separator")
          (reject "000000000000000000x|λ|00" "ParseError: expected decimal digits")
          (reject "999999999999999999999" "TelemetryError: missing separator")
          (reject "λ|sensor|00" "ParseError: expected decimal digits")
          (assert-eq-u64 (Reading-id (decode "999999999999999999|A|00")) 999999999999999999u64 "18 digits")
          (assert-eq-u64 (Reading-id (decode "9223372036854775807||")) 9223372036854775807u64 "19 digits")
          (assert-eq-u64 (Reading-id (decode "00000000000000000000000042||")) 42u64 "leading zeroes")
          (assert-eq-str (Reading-sensor (decode "0|@AZ[azλ|")) "@az[azλ" "ASCII case bounds")
          (reject "0|sensor|abc" "CodecError: hex string must have even length")
          (reject "0|sensor|GG" "CodecError: invalid hex character")
          (reject "0|sensor|0g" "CodecError: invalid hex character")
          (let ((row (decode "009223372036854775807||")))
            (and (= (Reading-id row) 9223372036854775807u64)
                 (string=? (Reading-sensor row) "")
                 (= (buffer-length (Reading-payload row)) 0usize))))
        "#
    ));
}

#[test]
fn ranges_use_absolute_byte_offsets_and_validate_utf8_before_reading() {
    run_under_stress(r#"
        (import std::string)
        (import std::codecs (hex-decode-range))
        (defn main () Bool
          (let* ((s (string-concat "|λABC界" "|042|0aFF!"))
                 (sep (string-range-find-ascii s 1usize (string-byte-len s) 124u8)))
            (assert-true (= sep 9usize) "absolute delimiter index")
            (assert-true (= (string-range-find-ascii s 1usize 6usize 124u8) 6usize) "end sentinel")
            (assert-eq-str (string-range-to-lower s 1usize sep) "λabc界" "UTF-8 sensor")
            (assert-eq-i64 (string-range-digits->i64 s 10usize 13usize) 42 "bounded ID")
            (let ((p (hex-decode-range s 14usize 18usize)))
              (assert-true (and (= (buffer-length p) 2usize) (= (buffer-ref p 0usize) 10u8)
                                (= (buffer-ref p 1usize) 255u8)) "bounded hex")))
          (let ((bounds "RangeError: string range out of bounds")
                (boundary "RangeError: string range splits a UTF-8 character"))
            (assert-eq-str (try (string-range-to-lower "abc" 2usize 1usize) (catch (e String) e))
                           bounds "reversed range")
            (assert-eq-str (try (begin (hex-decode-range "ff" 0usize 4usize) "") (catch (e String) e))
                           bounds "end past owner")
            (assert-eq-str (try (string-range-to-lower "λA" 1usize 3usize) (catch (e String) e))
                           boundary "start in continuation byte")
            (assert-eq-str (try (begin (string-range-digits->i64 "1λ" 0usize 2usize) "") (catch (e String) e))
                           boundary "end in continuation byte")
            (assert-eq-str (try (begin (hex-decode-range "界" 2usize 2usize) "") (catch (e String) e))
                           boundary "empty range inside character")
            (assert-eq-str (try (begin (string-range-find-ascii "λ" 0usize 2usize 187u8) "") (catch (e String) e))
                           "RangeError: expected an ASCII byte" "continuation byte delimiter"))
          (assert-eq-str (string-to-upper "λ@AZ[`az{界") "λ@AZ[`AZ{界" "uppercase bounds")
          (assert-eq-str (string-reverse "ABλ界𐐀!") "!𐐀界λBA" "reverse UTF-8 scalars")
          (let ((s (string-concat "lower" "λ")))
            (assert-false (identical? s (string-range-to-lower s 0usize (string-byte-len s)))
                          "unchanged lowercase is still owned"))
          (assert-eq-i64 (string-range-digits->i64 "λ987654321012345678!" 2usize 20usize)
                         987654321012345678 "eighteen unaligned digits")
          (assert-eq-i64 (string-range-digits->i64 "90123456789012345" 0usize 17usize)
                         90123456789012345 "odd digit count")
          (assert-eq-str (try (begin (string-range-digits->i64 "12/3" 0usize 4usize) "") (catch (e String) e))
                         "ParseError: expected decimal digits" "invalid interior digit")
          (assert-eq-str (try (begin (string-range-digits->i64 "123:" 0usize 4usize) "") (catch (e String) e))
                         "ParseError: expected decimal digits" "invalid final digit")
          (assert-eq-i64 (string->i64 " 42 ") 42 "trimmed whole ID")
          (string=? (try (begin (string->i64 " bad ") "") (catch (e String) e))
                    "InvalidSyntaxError: cannot parse `bad` as I64"))
    "#);
}

#[test]
fn unicode_scalars_keep_their_bytes_and_whitespace_boundaries() {
    run_under_stress(r#"
        (import std::string)
        (import std::vec (vec-get vec-len vec-push!))
        (defn check-edge ((cp U32) (space Bool)) Unit
          (let* ((edge (char->string (u32->char cp)))
                 (left (string-concat edge "!")) (right (string-concat "!" edge)))
            (if space
                (begin
                  (assert-eq-str (string-trim-start left) "!" "leading whitespace")
                  (assert-eq-str (string-trim-end right) "!" "trailing whitespace"))
                (begin
                  (assert-true (identical? left (string-trim-left left)) "keep first scalar")
                  (assert-true (identical? right (string-trim-right right)) "keep last scalar")))))
        (defn main () Bool
          (let* ((s (string-concat "\x00\x7f\x80߿" "ࠀ￿𐀀􏿿")) (cs (string-chars s)))
            (assert-eq-str (string-reverse s) "􏿿𐀀￿ࠀ߿\x80\x7f\x00" "UTF-8 width transitions")
            (assert-true (= (vec-len cs) 8usize) "scalar count")
            (vec-push! cs (u32->char 65u32))
            (gc-collect!)
            (assert-true (and (= (char->u32 (vec-get cs 0usize)) 0u32)
                              (= (char->u32 (vec-get cs 1usize)) 127u32)
                              (= (char->u32 (vec-get cs 2usize)) 128u32)
                              (= (char->u32 (vec-get cs 3usize)) 2047u32)
                              (= (char->u32 (vec-get cs 4usize)) 2048u32)
                              (= (char->u32 (vec-get cs 5usize)) 65535u32)
                              (= (char->u32 (vec-get cs 6usize)) 65536u32)
                              (= (char->u32 (vec-get cs 7usize)) 1114111u32)
                              (= (char->u32 (vec-get cs 8usize)) 65u32)) "scalar payloads"))
          (check-edge 8u32 false) (check-edge 9u32 true) (check-edge 13u32 true) (check-edge 14u32 false)
          (check-edge 133u32 true) (check-edge 160u32 true) (check-edge 161u32 false)
          (check-edge 5760u32 true) (check-edge 8191u32 false) (check-edge 8192u32 true)
          (check-edge 8202u32 true) (check-edge 8203u32 false) (check-edge 8232u32 true)
          (check-edge 8233u32 true) (check-edge 8234u32 false) (check-edge 8239u32 true)
          (check-edge 8287u32 true) (check-edge 12288u32 true) (check-edge 65279u32 false)
          (check-edge 65536u32 false)
          (assert-eq-str (string-trim-right " \t\r\n") "" "all whitespace")
          (assert-eq-str (string-trim-right "λ") "λ" "two-byte input")
          (let ((wide (string-repeat "𐐀" 4)))
            (assert-true (identical? wide (string-pad-left wide 4usize "x")) "four bytes per scalar")
            (assert-eq-str (string-pad-right wide 5usize "xy") (string-concat wide "x") "just above lower bound")
            (assert-eq-str (string-pad-left "!" 4usize wide) "𐐀𐐀𐐀!" "short prefix")
            (assert-eq-str (string-pad-right "!" 5usize wide) "!𐐀𐐀𐐀𐐀" "exact prefix"))
          (assert-eq-str (try (string-pad-right "!" (bit-not 0usize) "𐐀x") (catch (e String) e))
                         "OverflowError: string-pad length overflow" "wide padding overflow")
          (= (vec-len (string-chars "")) 0usize))
    "#);
}

#[test]
fn text_copy_respects_byte_offsets_and_leaves_empty_ranges_untouched() {
    run_under_stress(r#"
        (import std::text_internal (copy-string-range!))
        (defn main () Bool
          (let ((out (make-buffer 7usize 46u8)) (s (string-concat "abλ" "界z")))
            (assert-true (= (copy-string-range! out 1usize s 2usize 7usize) 6usize) "end offset")
            (assert-true (= (copy-string-range! out 6usize s 3usize 3usize) 6usize) "empty range")
            (assert-true (= (copy-string-range! out 6usize s 6usize 1usize) 6usize) "reversed range")
            (string=? (bytes->string out) ".λ界.")))
    "#);
}

#[test]
fn split_and_replace_preserve_owned_fields_and_identity_shortcuts() {
    run_under_stress(r#"
        (import std::string)
        (import std::vec (vec-len vec-get vec-push! vec-str-join))
        (defn main () Bool
          (let* ((s (string-concat "λ|x" "|λ||"))
                 (parts (string-split s "|"))
                 (unchanged (string-split s "::")))
            (vec-push! parts "end")
            (vec-push! unchanged "next")
            (gc-collect!)
            (assert-eq-str (vec-str-join parts ",") "λ,x,λ,,,end" "split with empty tail")
            (assert-false (identical? (vec-get parts 0usize) (vec-get parts 2usize)) "separate fields")
            (assert-true (identical? s (vec-get unchanged 0usize)) "no separator")
            (assert-true (identical? s (string-replace s "x" "x")) "same replacement")
            (assert-true (identical? s (string-replace s "absent" "|")) "multi-byte miss")
            (assert-true (identical? s (string-replace s "!" "")) "byte miss")
            (assert-true (identical? s (string-replace "a" "a" s)) "whole input")
            (assert-eq-str (string-replace s "|" "-") "λ-x-λ--" "one-byte substitution")
            (assert-eq-str (string-replace s "|" "") "λxλ" "one-byte deletion")
            (assert-eq-str (string-replace "|||" "|" "") "" "delete all")
            (assert-eq-str (string-replace s "|" "界") "λ界x界λ界界" "one-byte expansion")
            (assert-eq-str (string-replace "λλλ" "λ" "界") "界界界" "two-byte separator")
            (assert-eq-str (string-replace "xyx" "x" s) (string-join-2 s "y" s) "shared replacement")
            (assert-eq-str s "λ|x|λ||" "input is immutable"))
          (let* ((gap (string-repeat "λabc" 31))
                 (input (string-join-2 "||" gap "|tail")))
            (assert-eq-str (string-replace input "|" "界") (string-join-2 "界界" gap "界tail") "sparse expansion")
            (assert-eq-str (string-replace input "|" "\x00") (string-join-2 "\x00\x00" gap "\x00tail") "sparse byte map")
            (assert-eq-str (string-replace (string-repeat "|λ\x00" 17) "\x00" "!")
                           (string-repeat "|λ!" 17) "dense byte map")
            (assert-eq-str (string-replace input "|" "") (string-concat gap "tail") "sparse deletion"))
          (let* ((prefix (string-repeat "界" 105)) (s (string-concat prefix "||λ|")))
            (assert-eq-str (string-replace s "|" "-") (string-concat prefix "--λ-") "late matches at cutoff")
            (assert-eq-str s (string-concat prefix "||λ|") "late edits leave input untouched"))
          (let* ((rows (string-repeat "λ\n" 17)) (parts (string-split rows "\n")))
            (assert-true (equal? parts (string-lines rows)) "dense split preserves vector equality")
            (vec-push! parts "tail")
            (assert-eq-str (vec-str-join parts "\n") (string-concat rows "\ntail") "grow dense split"))
          (let ((ls (string-lines "\r\nλ\n\nfoo\r\r\n\r")))
            (assert-true (= (vec-len ls) 5usize) "empty lines")
            (assert-eq-str (vec-str-join ls ";") ";λ;;foo\r;\r" "only strip CR before LF"))
          (let ((text (string-concat "λ" "界")))
            (assert-true (identical? (string-repeat text 1) text) "repeat once")
            (assert-true (identical? (string-pad-right text 2usize "a") text) "no padding")
            (assert-eq-str (string-pad-left text 6usize " ") "    λ界" "ASCII left pad")
            (assert-eq-str (string-pad-right text 7usize text) "λ界λ界λ界λ" "aliased partial pad")
            (assert-eq-str (string-pad-left "a" 2usize text) "λa" "prefix of a unit")
            (assert-eq-str (string-repeat "-" 9) "---------" "single byte fill")
            (assert-eq-str (string-repeat text 2) "λ界λ界" "double a shared source")
            (assert-eq-str (string-repeat text 5) "λ界λ界λ界λ界λ界" "partial final doubling")
            (assert-eq-str (string-pad-left "!" 3usize text) "λ界!" "one left unit")
            (assert-eq-str (string-pad-right "!" 3usize text) "!λ界" "one right unit")
            (assert-false (identical? (string-pad-right "" 2usize text) text) "fresh padded text")
            (assert-eq-str (string-join-2 text "-" text) "λ界-λ界" "shared join input")
            (string=? (string-repeat text 4) "λ界λ界λ界λ界")))
    "#);
}

#[test]
fn byte_scans_respect_both_ends_of_unaligned_ranges_and_lines() {
    run_under_stress(r#"
        (import std::string)
        (import std::vec (vec-get vec-len vec-str-join))
        (defn main () Bool
          (loop ((i 0usize))
            (if (< i 137usize)
                (let* ((pad (string-repeat "x" (as-i64 i)))
                       (s (string-join-2 "|λ" pad "||界"))
                       (hit (+ i 3usize))
                       (n (string-byte-len s)))
                  (assert-true (= (string-range-find-ascii s 3usize hit 124u8) hit) "excluded right edge")
                  (assert-true (= (string-range-find-ascii s 3usize n 124u8) hit) "earliest of two")
                  (assert-true (= (string-range-find-ascii s (+ hit 2usize) n 124u8) n) "excluded left edge")
                  (assert-true (= (string-count-byte s 120u8) i) "all padding bytes")
                  (assert-true (= (string-count-byte s 187u8) 1usize) "raw continuation byte")
                  (assert-eq-i64 (string-last-index-of (string-concat s pad) "|") (as-i64 (+ hit 1usize))
                                 "rightmost of two")
                  (assert-eq-i64 (string-last-index-of pad "|") -1 "short tail miss")
                  (recur (+ i 1usize))) ()))
          (assert-eq-str (try (begin (string-range-find-ascii "λ" 1usize 2usize 200u8) "") (catch (e String) e))
                         "RangeError: string range splits a UTF-8 character" "range error before target error")
          (let* ((s (string-concat "λ\x00" "\x00界\r")) (lines (string-lines s)))
            (assert-true (identical? (vec-get lines 0usize) s) "no LF preserves owner")
            (assert-true (= (string-count-byte s 0u8) 2usize) "two embedded NULs")
            (assert-eq-str (vec-str-join (string-split s "\x00") ":") "λ::界\r" "NUL split")
            (assert-eq-str (string-replace s "\x00" "abc") "λabcabc界\r" "grow middle")
            (assert-eq-str (string-replace s "\x00" "") "λ界\r" "shrink middle"))
          (let* ((s (string-repeat "\r\n\nλ\r\r\n" 9)) (lines (string-lines s)))
            (gc-collect!)
            (assert-true (= (vec-len lines) 28usize) "LF plus trailing field")
            (assert-false (identical? (vec-get lines 0usize) (vec-get lines 1usize)) "distinct empty fields")
            (assert-eq-str (vec-str-join lines ":") (string-repeat "::λ\r:" 9) "strip only adjacent CR")
            (string=? (vec-str-join (string-split s "\n") "\n") s)))
    "#);
}

#[test]
fn two_way_search_skips_only_impossible_windows_and_resets_overlap() {
    run_under_stress(r#"
        (import std::string)
        (import std::vec (vec-str-join))
        (defn check ((s String) (sep String) (expected String)) Unit
          (assert-eq-str (string-replace s sep "-") expected "replacement")
          (assert-eq-str (vec-str-join (string-split s sep) "-") expected "split"))
        (defn main () Bool
          (check "aaabaaaaa" "aa" "-ab--a")
          (check "???abc???abc" "abc" "???-???-")
          (check "!!!a!!!" "aaa" "!!!a!!!")
          (check "abc???!???" "???" "abc-!-")
          (check "xaababab!ababababab" "ababab" "xa-!-abab")
          (check "界λ界界λ界λ界" "界λ界" "--λ界")
          (check "bbbbbaaaabaaabaaa" "aaab" "bbbbba--aaa")
          (let ((gap (string-repeat "a" 129)))
            (check (string-concat gap "ab") "ab" (string-concat gap "-"))
            (check (string-concat gap "ba") "ba" (string-concat gap "-"))
            (check (string-concat gap "界λ界") "界λ界" (string-concat gap "-"))
            (check (string-join-2 "λx" gap "y界λ界") "λ界" (string-join-2 "λx" gap "y界-"))
            (check (string-concat gap "a") "aaab" (string-concat gap "a"))
            (check (string-concat gap "\x00") "\x00a" (string-concat gap "\x00"))
            (check (string-join-2 "\x00a" gap "\x00a") "\x00a" (string-join-2 "-" gap "-"))
            (let ((s (string-join-2 gap "::" (string-join-2 gap "::::" "λtail"))))
              (assert-eq-str (string-replace s "::" "λ") (string-join-2 gap "λ" (string-concat gap "λλλtail"))
                             "equal width keeps searching")
              (assert-eq-str (string-replace s "::" "") (string-join-2 gap gap "λtail") "deletion before UTF-8 tail")
              (assert-eq-str (string-replace s "::" "界") (string-join-2 gap "界" (string-concat gap "界界λtail"))
                             "expansion before UTF-8 tail")
              (assert-true (identical? s (string-replace s "λend" "x")) "prefilter miss preserves input")))
          (check (string-repeat "ababab" 23) "ababac" (string-repeat "ababab" 23))
          (assert-eq-i64 (string-last-index-of "λaλaλ" "λaλ") 3 "short overlap")
          (assert-eq-i64 (string-last-index-of (string-concat "λaλaλ" (string-repeat "z" 80)) "λaλ")
                         3 "reverse skip table")
          (= (string-last-index-of "abc" "ac") -1))
    "#);
}

#[test]
fn json_tokens_preserve_signed_limits_float_fallback_and_escape_errors() {
    run_under_stress(r#"
        (import std::json)
        (defn reject ((s String) (message String)) Unit
          (assert-eq-str (try (begin (json-parse s) "") (catch (e String) e)) message s))
        (defn floating ((s String)) F64
          (match (json-parse s) ((JFloat n) n) (_ (raise "expected floating-point number"))))
        (defn main () Bool
          (let ((obj (json-parse "{\"\":-0,\"lo\":-9223372036854775808,\"hi\":9223372036854775807,\"λ\":\"界\"}")))
            (gc-collect!)
            (assert-eq-i64 (json-as-num (json-obj-get obj "")) 0 "negative zero")
            (assert-eq-i64 (json-as-num (json-obj-get obj "lo")) -9223372036854775808 "signed minimum")
            (assert-eq-i64 (json-as-num (json-obj-get obj "hi")) 9223372036854775807 "signed maximum")
            (assert-eq-str (json-as-str (json-obj-get obj "λ")) "界" "plain UTF-8"))
          (assert-true (= (floating "9223372036854775808") (string->f64 "9223372036854775808")) "large positive")
          (assert-true (= (floating "-9223372036854775809") (string->f64 "-9223372036854775809")) "large negative")
          (assert-true (= (floating "18446744073709551616") (string->f64 "18446744073709551616")) "wrapping magnitude")
          (assert-true (= (floating "100000000000000000000.0E-20") 1.0) "long significand")
          (assert-true (= (floating "-3.125e+2") -312.5) "fraction and exponent")
          (assert-eq-str (json-as-str (json-parse "\"λ\\u00Af\\uD834\\udd1E\\b\\fZ\"")) "λ¯𝄞\x08\x0cZ" "escaped suffix")
          (assert-eq-str (json-as-str (json-parse "\"\\u0000\\u007f\\u0080\\u07ff\\u0800\\uFFFF\\ud800\\udc00\\udbff\\udfff\""))
                         "\x00\x7f߿ࠀ￿𐀀􏿿" "UTF-8 width boundaries")
          (assert-eq-str (json-as-str (json-parse "\"\\\"a\\\\b\\/\\r\\t\\n界\"")) "\"a\\b/\r\t\n界" "quoted delimiters")
          (reject "\"a\\" "JSON: unterminated escape")
          (reject "\"a\\n" "JSON: unterminated string")
          (reject "\"a\\b\t\"" "JSON: unescaped control character in string")
          (reject "\"\\ud800\"" "JSON: lone high surrogate in \\u escape")
          (reject "-" "JSON: invalid number")
          (reject "-01" "JSON: leading zero in number")
          (reject "1.e1" "JSON: missing digits after decimal point")
          (reject "1.0E-" "JSON: missing exponent digits")
          (reject "1e999" "JSON: non-finite float overflow in number")
          (reject "\"x\\u00@A\"" "JSON: invalid hex digit in \\u escape")
          (reject "\"\\u1" "JSON: truncated \\u escape")
          (reject "\"x\\ud800\\u0041\"" "JSON: invalid low surrogate in \\u escape")
          (reject "\"x\\udc00\"" "JSON: lone low surrogate in \\u escape")
          (reject "\"λ\\z\"" "JSON: invalid escape sequence")
          (reject "\"abc" "JSON: unterminated string")
          (string=? (json-stringify (json-parse "\"plain\"")) "\"plain\""))
    "#);
}

#[test]
fn json_writer_preserves_bytes_order_ownership_and_depth_limits() {
    run_under_stress(r#"
        (import std::json)
        (import std::core (Pair Pair-fst))
        (import std::map (HashMap hash-map-new hash-map-set! hash-map-entries))
        (import std::vec (Vec vec-get vec-new vec-push!))
        (import std::string (string-repeat string-join-2))
        (defn check-string ((s String) (expected String)) Unit
          (let* ((v (JStr s)) (a (json-stringify v)) (b (json-stringify-pretty v 2usize)))
            (gc-collect!)
            (assert-eq-str a expected "quoted")
            (assert-eq-str b expected "pretty quoted")
            (assert-false (identical? a b) "distinct output strings")
            (assert-true (identical? (json-as-str v) s) "unchanged string owner")))
        (defn reject ((v JsonVal) (msg String)) Unit
          (assert-eq-str (try (json-stringify v) (catch (e String) e)) msg "compact error")
          (assert-eq-str (try (json-stringify-pretty v 0usize) (catch (e String) e)) msg "pretty error"))
        (defn main () Bool
          (check-string "" "\"\"")
          (check-string "λ/界\x7f" "\"λ/界\x7f\"")
          (check-string "\x00λ\x08\t\n\x0b\x0c\r\x0e\x1f \"\\/界\x01"
                        "\"\\u0000λ\\b\\t\\n\\u000b\\f\\r\\u000e\\u001f \\\"\\\\/界\\u0001\"")
          (let* ((src "{\"λ\\n\":[{},[],true,null,false,-9223372036854775808,9223372036854775807,0,12.5]}")
                 (v (json-parse src)) (s (json-stringify v)))
            (assert-eq-str s src "integer limits, literals and empty containers")
            (assert-false (identical? s (json-stringify v)) "fresh compact result")
            (assert-eq-str (json-stringify-pretty v 0usize)
                           "{\n\"λ\\n\": [\n{},\n[],\ntrue,\nnull,\nfalse,\n-9223372036854775808,\n9223372036854775807,\n0,\n12.5\n]\n}"
                           "zero indent retains newlines"))
          (assert-eq-str (json-stringify-pretty (json-parse "[{\"a\":1},[2,3]]") 2usize)
                         "[\n  {\n    \"a\": 1\n  },\n  [\n    2,\n    3\n  ]\n]" "nested indentation")
          (let* ((m (the (HashMap String JsonVal) (hash-map-new)))
                 (text (string-repeat "λ\x00界\"" 32)) (shared (JStr text)))
            (hash-map-set! m "z" shared)
            (hash-map-set! m "a" shared)
            (let* ((v (JObj m)) (entries (hash-map-entries m))
                   (first (Pair-fst (vec-get entries 0usize))) (last (Pair-fst (vec-get entries 1usize)))
                   (quoted (string-join-2 "\"" (string-repeat "λ\\u0000界\\\"" 32) "\""))
                   (prefix (string-join-2 "{\"" first "\":")) (middle (string-join-2 ",\"" last "\":"))
                   (expected (string-join-2 (string-join-2 prefix quoted middle) quoted "}")))
              (assert-eq-str (json-stringify v) expected "entry order across repeated growth")
              (assert-true (identical? shared (json-obj-get v "z")) "unchanged shared value")))
          (assert-false (identical? (json-stringify JNull) (json-stringify JNull)) "fresh null text")
          (assert-eq-str (json-stringify-pretty (JBool false) 2usize) "false" "root boolean")
          (reject (JFloat (/ 1.0 0.0)) "JSON: cannot serialize non-finite float (NaN or Infinity)")
          (let* ((src (string-join-2 (string-repeat "[" 128) "0" (string-repeat "]" 128)))
                 (limit (json-parse src)) (outer (the (Vec JsonVal) (vec-new))))
            (assert-eq-str (json-stringify limit) src "depth 128 is legal")
            (vec-push! outer limit)
            (reject (JArr outer) "JSON: maximum serialization nesting depth (128) exceeded")
            (identical? (vec-get outer 0usize) limit)))
    "#);
}

#[test]
fn hex_encodes_both_nibbles_and_validates_ranges_before_digits() {
    run_under_stress(r#"
        (import std::codecs)
        (defn reject ((s String) (start USize) (end USize) (expected String)) Unit
          (assert-eq-str (try (begin (hex-decode-range s start end) "") (catch (e String) e)) expected s))
        (defn main () Bool
          (let ((raw (the (Buffer U8) (make-zeroed-buffer 256usize)))
                (digits "0123456789abcdef"))
            (loop ((i 0usize))
              (if (< i 256usize)
                  (begin (buffer-set! raw i (as-u8 i)) (recur (+ i 1usize))) ()))
            (let ((text (hex-encode (buffer->read-slice raw))))
              (loop ((i 0usize))
                (if (< i 256usize)
                    (let ((dst (* i 2usize)))
                      (assert-true (= (string-byte-at text dst) (string-byte-at digits (/ i 16usize))) "high nibble")
                      (assert-true (= (string-byte-at text (+ dst 1usize)) (string-byte-at digits (% i 16usize))) "low nibble")
                      (recur (+ i 1usize))) ()))
              (assert-true (equal? (hex-decode text) raw) "all byte values")))
          (let* ((data (hex-decode-range "λ#ABCDEF0123!" 3usize 13usize))
                 (bytes (buffer->read-slice data)))
            (assert-eq-str (hex-encode bytes) "abcdef0123" "uppercase hex in an unaligned range")
            (assert-eq-str (hex-encode (subslice bytes 1usize 4usize)) "cdef01" "hex subslice"))
          (let ((invalid "CodecError: invalid hex character")
                (boundary "RangeError: string range splits a UTF-8 character"))
            (reject "0Ffg" 0usize 4usize invalid)
            (reject "λG" 1usize 4usize "RangeError: string range out of bounds")
            (reject "λGG" 1usize 4usize boundary)
            (reject "GGλ" 0usize 3usize boundary)
            (reject "Gλ" 0usize 3usize "CodecError: hex string must have even length")
            (reject "\x000" 0usize 2usize invalid)
            (reject "0\x10" 0usize 2usize invalid)
            (reject "00@0" 0usize 4usize invalid)
            (reject "ff0G" 0usize 4usize invalid)
            (reject "W0" 0usize 2usize invalid)
            (reject "0\x60" 0usize 2usize invalid)
            (reject "g0" 0usize 2usize invalid)
            (reject "0λ0" 0usize 4usize invalid))
          (not (identical? (hex-decode "") (hex-decode ""))))
    "#);
}

#[test]
fn leb128_encodes_minimal_sign_groups_at_word_boundaries() {
    run_under_stress(r#"
        (import std::codecs)
        (defn encoded ((bytes (Buffer U8)) (expected String)) Unit
          (assert-eq-str (hex-encode (buffer->read-slice bytes)) expected expected))
        (defn main () Bool
          (encoded (leb128-encode-u64 0u64) "00")
          (encoded (leb128-encode-u64 127u64) "7f")
          (encoded (leb128-encode-u64 128u64) "8001")
          (encoded (leb128-encode-u64 624485u64) "e58e26")
          (encoded (leb128-encode-u64 9223372036854775807u64) "ffffffffffffffff7f")
          (encoded (leb128-encode-u64 18446744073709551615u64) "ffffffffffffffffff01")
          (encoded (leb128-encode-i64 -1) "7f")
          (encoded (leb128-encode-i64 0) "00")
          (encoded (leb128-encode-i64 -64) "40")
          (encoded (leb128-encode-i64 -65) "bf7f")
          (encoded (leb128-encode-i64 63) "3f")
          (encoded (leb128-encode-i64 64) "c000")
          (encoded (leb128-encode-i64 -624485) "9bf159")
          (encoded (leb128-encode-i64 -9223372036854775808) "8080808080808080807f")
          (encoded (leb128-encode-i64 9223372036854775807) "ffffffffffffffffff00")
          (not (identical? (leb128-encode-i64 -1) (leb128-encode-i64 -1))))
    "#);
}

#[test]
fn leb128_checks_terminal_bits_and_counts_from_the_requested_offset() {
    run_under_stress(r#"
        (import std::core (Pair-fst Pair-snd))
        (import std::codecs (leb128-decode-i64 leb128-decode-u64))
        (defn unsigned-error ((bytes (ReadSlice U8)) (expected String)) Unit
          (assert-eq-str (try (begin (leb128-decode-u64 bytes 1usize) "") (catch (e String) e))
                         expected "unsigned LEB128 error"))
        (defn signed-error ((bytes (ReadSlice U8)) (expected String)) Unit
          (assert-eq-str (try (begin (leb128-decode-i64 bytes 1usize) "") (catch (e String) e))
                         expected "signed LEB128 error"))
        (defn main () Bool
          (let* ((data (make-buffer 12usize 128u8)) (bytes (buffer->read-slice data))
                 (short (subslice bytes 0usize 10usize))
                 (unsigned "CodecError: unsigned LEB128 overflow")
                 (signed "CodecError: signed LEB128 overflow"))
            (unsigned-error short "CodecError: truncated unsigned LEB128")
            (signed-error short "CodecError: truncated signed LEB128")
            (buffer-set! data 11usize 0u8)
            (unsigned-error bytes unsigned)
            (signed-error bytes signed)
            (buffer-set! data 10usize 2u8)
            (unsigned-error bytes unsigned)
            (buffer-set! data 10usize 1u8)
            (signed-error bytes signed)
            (let ((p (leb128-decode-u64 bytes 1usize)))
              (assert-eq-u64 (Pair-fst p) 9223372036854775808u64 "unsigned high bit")
              (assert-true (= (Pair-snd p) 10usize) "unsigned count"))
            (buffer-set! data 10usize 127u8)
            (assert-eq-i64 (Pair-fst (leb128-decode-i64 bytes 1usize)) -9223372036854775808 "signed high bit")
            (buffer-set! data 10usize 0u8)
            (assert-eq-u64 (Pair-fst (leb128-decode-u64 bytes 1usize)) 0u64 "padded zero")
            (buffer-set! data 1usize 191u8)
            (buffer-set! data 2usize 127u8)
            (let ((p (leb128-decode-i64 bytes 1usize)))
              (assert-eq-i64 (Pair-fst p) -65 "negative terminal group")
              (assert-true (= (Pair-snd p) 2usize) "signed count"))
            (buffer-set! data 2usize 0u8)
            (= (Pair-fst (leb128-decode-i64 bytes 1usize)) 63)))
    "#);
}

#[test]
fn base64_checks_each_sextet_before_testing_tail_bits() {
    run_under_stress(r#"
        (import std::codecs)
        (defn reject ((input String) (url Bool) (expected String)) Unit
          (assert-eq-str (try (begin (if url (base64url-decode input) (base64-decode input)) "")
                              (catch (e String) e)) expected input))
        (defn check ((raw (ReadSlice U8)) (n USize) (standard String) (url String)) Unit
          (let ((bytes (subslice raw 1usize (+ n 1usize))))
            (assert-eq-str (base64-encode bytes) standard "standard subslice")
            (assert-eq-str (base64url-encode bytes) url "URL subslice")
            (assert-true (equal? (buffer->read-slice (base64-decode standard)) bytes) "standard bytes")
            (assert-true (equal? (buffer->read-slice (base64url-decode url)) bytes) "URL bytes")))
        (defn main () Bool
          (let ((raw (buffer->read-slice (hex-decode "aa00ff80fefbfdfbffbb"))))
            (check raw 0usize "" "")
            (check raw 1usize "AA==" "AA")
            (check raw 2usize "AP8=" "AP8")
            (check raw 3usize "AP+A" "AP-A")
            (check raw 4usize "AP+A/g==" "AP-A_g")
            (check raw 5usize "AP+A/vs=" "AP-A_vs")
            (check raw 6usize "AP+A/vv9" "AP-A_vv9")
            (check raw 7usize "AP+A/vv9+w==" "AP-A_vv9-w")
            (check raw 8usize "AP+A/vv9+/8=" "AP-A_vv9-_8"))
          (check (buffer->read-slice (hex-decode "aafff000000fff000000ffffffbfffbb"))
                 14usize "//AAAA//AAAA////v/8=" "__AAAA__AAAA____v_8")
          (let ((invalid "CodecError: invalid base64 character")
                (tail "CodecError: non-canonical base64 trailing bits"))
            (reject "@AAA" false invalid)
            (reject "A\x00AA" true invalid)
            (reject "A\x60AA" true invalid)
            (reject "AA/=" true invalid)
            (reject "A[AA" false invalid)
            (reject "AA:A" false invalid)
            (reject "AAA{" false invalid)
            (reject "A=AA" false invalid)
            (reject "λAA" false invalid)
            (reject "-w==" false invalid)
            (reject "_w==" false invalid)
            (reject "+w" true invalid)
            (reject "/w" true invalid)
            (reject "?B==" false invalid)
            (reject "A?B" true invalid)
            (reject "?AAAAAAAAB==" false invalid)
            (reject "AAAA?AAAAB==" false invalid)
            (reject "AAAAAAA?AB" true invalid)
            (reject "AAAAAAAAAAA?" false invalid)
            (reject "AAAAAAAAAB==" false tail)
            (reject "AAAAAAAAAAAAAAB" true tail)
            (reject "AAAAAB==" false tail)
            (reject "AAB=" false tail)
            (reject "AB" true tail)
            (reject "AAAAAAB" true tail)
            (reject "AA=" false "CodecError: invalid base64 length")
            (reject "AA=" true "CodecError: invalid base64 padding")
            (reject "A" true "CodecError: invalid base64 length")
            (reject "?AAA=" false "CodecError: invalid base64 length")
            (reject "?AAA=" true "CodecError: invalid base64 padding")
            (reject "?AAAA" true "CodecError: invalid base64 length")
            (reject "=" true "CodecError: invalid base64 padding")
            (reject "A===" false invalid)
            (reject "====" true invalid)
            (reject "AA==AB==" false invalid)
            (reject "-___+w==" true invalid)
            (reject "+///_w==" false invalid)
            (reject "𐐀" true invalid))
          (let ((one (base64-decode "+///+w==")) (two (base64url-decode "-___-_8")))
            (assert-eq-str (hex-encode (buffer->read-slice one)) "fbfffffb" "one-byte tail")
            (assert-eq-str (hex-encode (buffer->read-slice two)) "fbfffffbff" "two-byte tail")
            (assert-eq-str (base64-encode (buffer->read-slice one)) "+///+w==" "double padding")
            (assert-eq-str (base64url-encode (buffer->read-slice one)) "-___-w" "omit double padding")
            (assert-true (equal? (base64url-decode "-___-w==") one) "padded URL one-byte tail")
            (assert-true (equal? (base64url-decode "-___-w") one) "unpadded URL one-byte tail")
            (assert-true (equal? (base64-decode "+///+/8=") two) "standard two-byte tail"))
          (let ((raw (base64-decode "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/")))
            (assert-eq-str (hex-encode (buffer->read-slice raw))
                           "00108310518720928b30d38f41149351559761969b71d79f8218a39259a7a29aabb2dbafc31cb3d35db7e39ebbf3dfbf"
                           "all sextets")
            (assert-eq-str (base64-encode (buffer->read-slice raw))
                           "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/" "standard alphabet")
            (assert-eq-str (base64url-encode (buffer->read-slice raw))
                           "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_" "URL alphabet"))
          (let ((a (base64url-decode "-_8")) (b (base64url-decode "-_8=")))
            (assert-true (and (= (buffer-length a) 2usize) (= (buffer-ref a 0usize) 251u8)
                              (= (buffer-ref a 1usize) 255u8)) "URL tail")
            (assert-eq-str (base64-encode (buffer->read-slice a)) "+/8=" "standard padding")
            (assert-eq-str (base64url-encode (buffer->read-slice b)) "-_8" "unpadded URL")
            (assert-eq-str (hex-encode (buffer->read-slice b)) "fbff" "padded URL tail"))
          (= (buffer-length (base64-decode "")) 0usize))
    "#);
}
