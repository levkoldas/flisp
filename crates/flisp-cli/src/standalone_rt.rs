//! Target-independent pure-Flisp lowering for standalone native stdlib intrinsics.
//!
//! Instead of duplicating 20+ string/formatting/parsing/math algorithms in hand-assembled
//! x86-64 Win64, x86-64 SysV, and AArch64 machine code, standalone native builds lazily splice
//! checked pure-Flisp implementations into the monomorphized `TypedModule` before SSA lowering.
//! All helpers compile through the full SSA optimizer, register allocator, and precise GC maps.

use flisp_common::{DiagnosticBag, EffectSet, OriginTable, SourceMap, SymbolId, SymbolInterner, TargetTriple};
use flisp_expand::{ExpandConfig, load_and_expand_graph};
use flisp_ir::{
    BindingId, FloatWidth, IntWidth, Intrinsic, Type, TypeDef, TypeDefKind, TypeId, TypedDef,
    TypedExpr, TypedExprKind, TypedLiteral, TypedMatchArm, TypedModule, TypedParam, TypedPattern,
};
use flisp_opt::monomorphize_module;
use flisp_types::TypeChecker;
use std::collections::{HashMap, HashSet};

const STD_RT_SOURCE: &str = r#"
(module __flisp_std_rt
  (export __rt_bool_to_str __rt_u64_to_str __rt_i64_to_str __rt_char_to_str
          __rt_str_to_bytes __rt_buf_to_str_utf8 __rt_slice_to_str __rt_rslice_to_str __rt_fbuf_to_str
          __rt_str_slice __rt_str_lt __rt_str_starts_with __rt_str_ends_with
          __rt_str_index_of __rt_str_contains __rt_str_trim __rt_str_char_count
          __rt_str_parse_i64 __rt_f64_to_str __rt_f32_to_str __rt_f64_parse
          __rt_f64_sin __rt_f64_cos __rt_f64_exp __rt_f64_log __rt_f64_fma __rt_f32_fma
          __rt_any_eq)

  (defn __rt_bool_to_str ((b Bool)) String
    (if b "true" "false"))

  (defn __rt_u64_to_str ((n U64)) String
    (if (= n 0u64)
        "0"
        (let ((tmp (the (Buffer U8) (make-zeroed-buffer 24usize))))
          (let ((len (loop ((v n) (k 0usize))
                       (if (= v 0u64) k
                           (begin
                             (buffer-set! tmp k (as-u8 (+ 48u64 (% v 10u64))))
                             (recur (/ v 10u64) (+ k 1usize)))))))
            (let ((out (the (Buffer U8) (make-zeroed-buffer len))))
              (loop ((i 0usize))
                (if (= i len)
                    (bytes->string out)
                    (begin
                      (buffer-set! out i (buffer-ref tmp (- (- len 1usize) i)))
                      (recur (+ i 1usize))))))))))

  (defn __rt_i64_to_str ((n I64)) String
    (if (< n 0)
        (let ((mag (if (= n -9223372036854775808)
                       9223372036854775808u64
                       (as-u64 (- 0 n)))))
          (string-concat "-" (__rt_u64_to_str mag)))
        (__rt_u64_to_str (as-u64 n))))

  (defn __rt_char_to_str ((c Char)) String
    (let ((cp (char->u32 c)))
      (if (< cp 128u32)
          (let ((b (the (Buffer U8) (make-zeroed-buffer 1usize))))
            (buffer-set! b 0usize (as-u8 cp))
            (bytes->string b))
          (if (< cp 2048u32)
              (let ((b (the (Buffer U8) (make-zeroed-buffer 2usize))))
                (buffer-set! b 0usize (as-u8 (bit-or 192u32 (shr cp 6u32))))
                (buffer-set! b 1usize (as-u8 (bit-or 128u32 (bit-and cp 63u32))))
                (bytes->string b))
              (if (< cp 65536u32)
                  (let ((b (the (Buffer U8) (make-zeroed-buffer 3usize))))
                    (buffer-set! b 0usize (as-u8 (bit-or 224u32 (shr cp 12u32))))
                    (buffer-set! b 1usize (as-u8 (bit-or 128u32 (bit-and (shr cp 6u32) 63u32))))
                    (buffer-set! b 2usize (as-u8 (bit-or 128u32 (bit-and cp 63u32))))
                    (bytes->string b))
                  (let ((b (the (Buffer U8) (make-zeroed-buffer 4usize))))
                    (buffer-set! b 0usize (as-u8 (bit-or 240u32 (shr cp 18u32))))
                    (buffer-set! b 1usize (as-u8 (bit-or 128u32 (bit-and (shr cp 12u32) 63u32))))
                    (buffer-set! b 2usize (as-u8 (bit-or 128u32 (bit-and (shr cp 6u32) 63u32))))
                    (buffer-set! b 3usize (as-u8 (bit-or 128u32 (bit-and cp 63u32))))
                    (bytes->string b)))))))

  (defn __rt_str_to_bytes ((s String)) (Buffer U8)
    (let* ((n (string-byte-len s))
           (out (the (Buffer U8) (make-zeroed-buffer n))))
      (loop ((i 0usize))
        (if (= i n) out
            (begin
              (buffer-set! out i (string-byte-at s i))
              (recur (+ i 1usize)))))))

  ;; Exact Unicode / WHATWG maximal-subpart UTF-8 validation with U+FFFD (EF BF BD) replacement.
  ;; Fast path: valid UTF-8 returns `(bytes->string b)` with zero extra copy.
  (defn __rt_utf8_step ((b (Buffer U8)) (i USize) (n USize)) I64
    ;; Returns positive byte-len (1..=4) if valid sequence starting at i,
    ;; or negative (-subpart_len, -1..=-3) if invalid maximal subpart starting at i.
    (let ((b0 (buffer-ref b i)))
      (if (< b0 128u8)
          1
          (if (and (>= b0 194u8) (<= b0 223u8))
              (if (and (< (+ i 1usize) n) (= (bit-and (buffer-ref b (+ i 1usize)) 192u8) 128u8))
                  2
                  -1)
              (if (and (>= b0 224u8) (<= b0 239u8))
                  (let* ((lo1 (if (= b0 224u8) 160u8 128u8))
                         (hi1 (if (= b0 237u8) 159u8 191u8)))
                    (if (and (< (+ i 1usize) n)
                             (let ((b1 (buffer-ref b (+ i 1usize))))
                               (and (>= b1 lo1) (<= b1 hi1))))
                        (if (and (< (+ i 2usize) n) (= (bit-and (buffer-ref b (+ i 2usize)) 192u8) 128u8))
                            3
                            -2)
                        -1))
                  (if (and (>= b0 240u8) (<= b0 244u8))
                      (let* ((lo1 (if (= b0 240u8) 144u8 128u8))
                             (hi1 (if (= b0 244u8) 143u8 191u8)))
                        (if (and (< (+ i 1usize) n)
                                 (let ((b1 (buffer-ref b (+ i 1usize))))
                                   (and (>= b1 lo1) (<= b1 hi1))))
                            (if (and (< (+ i 2usize) n) (= (bit-and (buffer-ref b (+ i 2usize)) 192u8) 128u8))
                                (if (and (< (+ i 3usize) n) (= (bit-and (buffer-ref b (+ i 3usize)) 192u8) 128u8))
                                    4
                                    -3)
                                -2)
                            -1))
                      -1))))))

  (defn __rt_buf_to_str_utf8 ((b (Buffer U8))) String
    (let* ((n (buffer-length b))
           (out-len (loop ((i 0usize) (acc 0usize) (all-ok true))
                      (if (= i n)
                          (if all-ok -1 (as-i64 acc))
                          (let ((st (__rt_utf8_step b i n)))
                            (if (> st 0)
                                (let ((u (as-usize st)))
                                  (recur (+ i u) (+ acc u) all-ok))
                                (let ((u (as-usize (- 0 st))))
                                  (recur (+ i u) (+ acc 3usize) false))))))))
      (if (< out-len 0)
          (bytes->string b)
          (let ((out (the (Buffer U8) (make-zeroed-buffer (as-usize out-len)))))
            (loop ((i 0usize) (o 0usize))
              (if (= i n)
                  (bytes->string out)
                  (let ((st (__rt_utf8_step b i n)))
                    (if (> st 0)
                        (let ((u (as-usize st)))
                          (loop ((k 0usize))
                            (if (= k u) ()
                                (begin
                                  (buffer-set! out (+ o k) (buffer-ref b (+ i k)))
                                  (recur (+ k 1usize)))))
                          (recur (+ i u) (+ o u)))
                        (let ((u (as-usize (- 0 st))))
                          (buffer-set! out o 239u8)
                          (buffer-set! out (+ o 1usize) 191u8)
                          (buffer-set! out (+ o 2usize) 189u8)
                          (recur (+ i u) (+ o 3usize)))))))))))

  (defn __rt_slice_to_str ((s (Slice U8))) String
    (let* ((n (length s))
           (out (the (Buffer U8) (make-zeroed-buffer n))))
      (loop ((i 0usize))
        (if (= i n) (__rt_buf_to_str_utf8 out)
            (begin
              (buffer-set! out i (ref s i))
              (recur (+ i 1usize)))))))

  (defn __rt_rslice_to_str ((s (ReadSlice U8))) String
    (let* ((n (length s))
           (out (the (Buffer U8) (make-zeroed-buffer n))))
      (loop ((i 0usize))
        (if (= i n) (__rt_buf_to_str_utf8 out)
            (begin
              (buffer-set! out i (ref s i))
              (recur (+ i 1usize)))))))

  (defn __rt_fbuf_to_str ((s (FrozenBuffer U8))) String
    (let* ((n (length s))
           (out (the (Buffer U8) (make-zeroed-buffer n))))
      (loop ((i 0usize))
        (if (= i n) (__rt_buf_to_str_utf8 out)
            (begin
              (buffer-set! out i (ref s i))
              (recur (+ i 1usize)))))))

  (defn __rt_str_slice ((s String) (start USize) (end USize)) String
    (let ((n (string-byte-len s)))
      (if (or (> start end) (> end n))
          (raise "BoundsError: string-slice out of bounds")
          (begin
            (if (and (< start n) (= (bit-and (string-byte-at s start) 192u8) 128u8))
                (raise "BoundsError: string-slice start not on UTF-8 boundary") ())
            (if (and (< end n) (= (bit-and (string-byte-at s end) 192u8) 128u8))
                (raise "BoundsError: string-slice end not on UTF-8 boundary") ())
            (let* ((len (- end start))
                   (out (the (Buffer U8) (make-zeroed-buffer len))))
              (loop ((i 0usize))
                (if (= i len) (bytes->string out)
                    (begin
                      (buffer-set! out i (string-byte-at s (+ start i)))
                      (recur (+ i 1usize))))))))))

  (defn __rt_str_lt ((a String) (b String)) Bool
    (let* ((na (string-byte-len a)) (nb (string-byte-len b))
           (m (if (< na nb) na nb)))
      (loop ((i 0usize))
        (if (= i m)
            (< na nb)
            (let ((ba (string-byte-at a i)) (bb (string-byte-at b i)))
              (if (= ba bb) (recur (+ i 1usize)) (< ba bb)))))))

  (defn __rt_str_starts_with ((s String) (pref String)) Bool
    (let ((ns (string-byte-len s)) (np (string-byte-len pref)))
      (if (> np ns) false
          (loop ((i 0usize))
            (if (= i np) true
                (if (= (string-byte-at s i) (string-byte-at pref i))
                    (recur (+ i 1usize))
                    false))))))

  (defn __rt_str_ends_with ((s String) (suf String)) Bool
    (let ((ns (string-byte-len s)) (np (string-byte-len suf)))
      (if (> np ns) false
          (let ((off (- ns np)))
            (loop ((i 0usize))
              (if (= i np) true
                  (if (= (string-byte-at s (+ off i)) (string-byte-at suf i))
                      (recur (+ i 1usize))
                      false)))))))

  ;; Crochemore-Perrin Two-Way O(n+m) time, O(1) space substring search.
  (defn __rt_tw_max_suffix ((needle String) (nn USize) (rev Bool) (out (Buffer USize))) Unit
    (let ((res
            (loop ((ms -1) (j 0) (k 1) (p 1))
              (if (>= (+ j k) (as-i64 nn))
                  (begin
                    (buffer-set! out 0usize (as-usize (+ ms 1)))
                    (buffer-set! out 1usize (as-usize p)))
                  (let ((a (string-byte-at needle (as-usize (+ j k))))
                        (b (string-byte-at needle (as-usize (+ ms k)))))
                    (if (if rev (> a b) (< a b))
                        (let ((j2 (+ j k)))
                          (recur ms j2 1 (- j2 ms)))
                        (if (= a b)
                            (if (!= k p)
                                (recur ms j (+ k 1) p)
                                (recur ms (+ j p) 1 p))
                            (recur j (+ j 1) 1 1))))))))
      res))

  (defn __rt_str_index_of ((hay String) (needle String)) I64
    (let ((nh (string-byte-len hay)) (nn (string-byte-len needle)))
      (if (= nn 0usize) 0
          (if (> nn nh) -1
              (if (= nn 1usize)
                  (let ((b0 (string-byte-at needle 0usize)))
                    (loop ((i 0usize))
                      (if (= i nh) -1
                          (if (= (string-byte-at hay i) b0) (as-i64 i) (recur (+ i 1usize))))))
                  (let ((o1 (the (Buffer USize) (make-zeroed-buffer 2usize)))
                        (o2 (the (Buffer USize) (make-zeroed-buffer 2usize))))
                    (__rt_tw_max_suffix needle nn false o1)
                    (__rt_tw_max_suffix needle nn true o2)
                    (let* ((l1 (buffer-ref o1 0usize))
                           (p1 (buffer-ref o1 1usize))
                           (l2 (buffer-ref o2 0usize))
                           (p2 (buffer-ref o2 1usize))
                           (ell (if (>= l1 l2) l1 l2))
                           (per (if (>= l1 l2) p1 p2))
                           (lim (- nh nn))
                           (is-per (loop ((i 0usize))
                                     (if (= i ell) true
                                         (if (= (string-byte-at needle i) (string-byte-at needle (+ i per)))
                                             (recur (+ i 1usize))
                                             false)))))
                      (if is-per
                          (loop ((pos 0usize) (mem 0usize))
                            (if (> pos lim) -1
                                (let ((i0 (if (> ell mem) ell mem)))
                                  (let ((i (loop ((k i0))
                                             (if (and (< k nn) (= (string-byte-at needle k) (string-byte-at hay (+ pos k))))
                                                 (recur (+ k 1usize))
                                                 k))))
                                    (if (< i nn)
                                        (recur (+ pos (+ (- i ell) 1usize)) 0usize)
                                        (let ((ok (loop ((k ell))
                                                    (if (<= k mem) true
                                                        (let ((km (- k 1usize)))
                                                          (if (= (string-byte-at needle km) (string-byte-at hay (+ pos km)))
                                                              (recur km)
                                                              false))))))
                                          (if ok
                                              (as-i64 pos)
                                              (recur (+ pos per) (- nn per)))))))))
                          (let ((q (+ (if (> ell (- nn ell)) ell (- nn ell)) 1usize)))
                            (loop ((pos 0usize))
                              (if (> pos lim) -1
                                  (let ((i (loop ((k ell))
                                             (if (and (< k nn) (= (string-byte-at needle k) (string-byte-at hay (+ pos k))))
                                                 (recur (+ k 1usize))
                                                 k))))
                                    (if (< i nn)
                                        (recur (+ pos (+ (- i ell) 1usize)))
                                        (let ((ok (loop ((k ell))
                                                    (if (= k 0usize) true
                                                        (let ((km (- k 1usize)))
                                                          (if (= (string-byte-at needle km) (string-byte-at hay (+ pos km)))
                                                              (recur km)
                                                              false))))))
                                          (if ok
                                              (as-i64 pos)
                                              (recur (+ pos q)))))))))))))))))

  (defn __rt_str_contains ((hay String) (needle String)) Bool
    (>= (__rt_str_index_of hay needle) 0))

  (defn __rt_is_ws ((b U8)) Bool
    (or (= b 32u8) (and (>= b 9u8) (<= b 13u8))))

  (defn __rt_str_trim ((s String)) String
    (let* ((n (string-byte-len s))
           (start (loop ((i 0usize))
                    (if (and (< i n) (__rt_is_ws (string-byte-at s i)))
                        (recur (+ i 1usize)) i)))
           (end (loop ((j n))
                  (if (and (> j start) (__rt_is_ws (string-byte-at s (- j 1usize))))
                      (recur (- j 1usize)) j))))
      (__rt_str_slice s start end)))

  (defn __rt_str_char_count ((s String)) USize
    (let ((n (string-byte-len s)))
      (loop ((i 0usize) (c 0usize))
        (if (= i n) c
            (let ((b (string-byte-at s i)))
              (recur (+ i 1usize) (if (= (bit-and b 192u8) 128u8) c (+ c 1usize))))))))

  (defn __rt_str_parse_i64 ((s String)) I64
    (let ((n (string-byte-len s)))
      (if (= n 0usize)
          (raise "ArithmeticError: invalid integer")
          (let* ((neg (= (string-byte-at s 0usize) 45u8))
                 (start (if (or neg (= (string-byte-at s 0usize) 43u8)) 1usize 0usize))
                 (max-div 922337203685477580u64)
                 (max-rem (if neg 8u64 7u64)))
            (if (= start n)
                (raise "ArithmeticError: invalid integer")
                (let ((acc (loop ((i start) (v 0u64))
                             (if (= i n) v
                                 (let ((b (string-byte-at s i)))
                                   (if (or (< b 48u8) (> b 57u8))
                                       (raise "ArithmeticError: invalid integer")
                                       (let ((d (as-u64 (- b 48u8))))
                                         (if (or (> v max-div) (and (= v max-div) (> d max-rem)))
                                             (raise "ArithmeticError: integer overflow")
                                             (recur (+ i 1usize) (+ (* v 10u64) d))))))))))
                  (if neg
                      (if (= acc 9223372036854775808u64) -9223372036854775808 (- 0 (as-i64 acc)))
                      (as-i64 acc))))))))

  ;; Base-2^32 arbitrary-precision unsigned integer in (Buffer U64):
  ;; slot 0 = active limb count (0..=135), slots 1..=len = 32-bit limbs (little-endian).
  ;; Capacity 135 limbs = 4320 bits > 10^1300, sufficient for all exact IEEE-754 f64
  ;; Burger-Dybvig shortest formatting and exact midpoint decimal parsing (up to 768 digits + subnormals).
  (defn __bu_new () (Buffer U64)
    (the (Buffer U64) (make-zeroed-buffer 136usize)))

  (defn __bu_set_u64! ((a (Buffer U64)) (v U64)) Unit
    (if (= v 0u64)
        (buffer-set! a 0usize 0u64)
        (let ((lo (bit-and v 4294967295u64))
              (hi (shr v 32u32)))
          (buffer-set! a 1usize lo)
          (if (= hi 0u64)
              (buffer-set! a 0usize 1u64)
              (begin
                (buffer-set! a 2usize hi)
                (buffer-set! a 0usize 2u64))))))

  (defn __bu_copy! ((dst (Buffer U64)) (src (Buffer U64))) Unit
    (let ((len (as-usize (buffer-ref src 0usize))))
      (buffer-set! dst 0usize (as-u64 len))
      (loop ((i 1usize))
        (if (> i len) ()
            (begin
              (buffer-set! dst i (buffer-ref src i))
              (recur (+ i 1usize)))))))

  (defn __bu_trim! ((a (Buffer U64))) Unit
    (let ((len (as-usize (buffer-ref a 0usize))))
      (let ((nlen (loop ((k len))
                    (if (and (> k 0usize) (= (buffer-ref a k) 0u64))
                        (recur (- k 1usize)) k))))
        (buffer-set! a 0usize (as-u64 nlen)))))

  (defn __bu_mul_u32! ((a (Buffer U64)) (m U64)) Unit
    (let ((len (as-usize (buffer-ref a 0usize))))
      (if (or (= len 0usize) (= m 0u64))
          (buffer-set! a 0usize 0u64)
          (if (= m 1u64) ()
              (let ((carry (loop ((i 1usize) (c 0u64))
                             (if (> i len) c
                                 (let ((prod (+ (* (buffer-ref a i) m) c)))
                                   (buffer-set! a i (bit-and prod 4294967295u64))
                                   (recur (+ i 1usize) (shr prod 32u32)))))))
                (if (!= carry 0u64)
                    (begin
                      (buffer-set! a (+ len 1usize) carry)
                      (buffer-set! a 0usize (as-u64 (+ len 1usize))))
                    ()))))))

  (defn __bu_add_u32! ((a (Buffer U64)) (v U64)) Unit
    (if (= v 0u64) ()
        (let ((len (as-usize (buffer-ref a 0usize))))
          (if (= len 0usize)
              (__bu_set_u64! a v)
              (let ((carry (loop ((i 1usize) (c v))
                             (if (or (> i len) (= c 0u64)) c
                                 (let ((sum (+ (buffer-ref a i) c)))
                                   (buffer-set! a i (bit-and sum 4294967295u64))
                                   (recur (+ i 1usize) (shr sum 32u32)))))))
                (if (!= carry 0u64)
                    (begin
                      (buffer-set! a (+ len 1usize) carry)
                      (buffer-set! a 0usize (as-u64 (+ len 1usize))))
                    ()))))))

  (defn __bu_mul_pow10! ((a (Buffer U64)) (p I64)) Unit
    (loop ((rem p))
      (if (>= rem 9)
          (begin (__bu_mul_u32! a 1000000000u64) (recur (- rem 9)))
          (if (> rem 0)
              (begin (__bu_mul_u32! a 10u64) (recur (- rem 1)))
              ()))))

  (defn __bu_shl! ((a (Buffer U64)) (bits I64)) Unit
    (let ((len (as-usize (buffer-ref a 0usize))))
      (if (or (= len 0usize) (<= bits 0)) ()
          (let* ((wshift (as-usize (/ bits 32)))
                 (bshift (as-u32 (% bits 32))))
            (if (> wshift 0usize)
                (begin
                  (loop ((i len))
                    (if (= i 0usize) ()
                        (begin
                          (buffer-set! a (+ i wshift) (buffer-ref a i))
                          (recur (- i 1usize)))))
                  (loop ((i 1usize))
                    (if (> i wshift) ()
                        (begin
                          (buffer-set! a i 0u64)
                          (recur (+ i 1usize)))))
                  (buffer-set! a 0usize (as-u64 (+ len wshift))))
                ())
            (if (> bshift 0u32)
                (let* ((len2 (as-usize (buffer-ref a 0usize)))
                       (rshift (- 32u32 bshift))
                       (carry (loop ((i (+ wshift 1usize)) (c 0u64))
                                (if (> i len2) c
                                    (let* ((v (buffer-ref a i))
                                           (nv (bit-or (bit-and (shl v bshift) 4294967295u64) c)))
                                      (buffer-set! a i nv)
                                      (recur (+ i 1usize) (shr v rshift)))))))
                  (if (!= carry 0u64)
                      (begin
                        (buffer-set! a (+ len2 1usize) carry)
                        (buffer-set! a 0usize (as-u64 (+ len2 1usize))))
                      ()))
                ())))))

  (defn __bu_add! ((a (Buffer U64)) (b (Buffer U64))) Unit
    (let* ((la (as-usize (buffer-ref a 0usize)))
           (lb (as-usize (buffer-ref b 0usize)))
           (mlen (if (> la lb) la lb))
           (carry (loop ((i 1usize) (c 0u64))
                    (if (> i mlen) c
                        (let* ((va (if (<= i la) (buffer-ref a i) 0u64))
                               (vb (if (<= i lb) (buffer-ref b i) 0u64))
                               (sum (+ (+ va vb) c)))
                          (buffer-set! a i (bit-and sum 4294967295u64))
                          (recur (+ i 1usize) (shr sum 32u32)))))))
      (if (!= carry 0u64)
          (begin
            (buffer-set! a (+ mlen 1usize) carry)
            (buffer-set! a 0usize (as-u64 (+ mlen 1usize))))
          (buffer-set! a 0usize (as-u64 mlen)))))

  (defn __bu_sub! ((a (Buffer U64)) (b (Buffer U64))) Unit
    (let* ((la (as-usize (buffer-ref a 0usize)))
           (lb (as-usize (buffer-ref b 0usize))))
      (loop ((i 1usize) (borrow 0u64))
        (if (> i la) ()
            (let* ((va (buffer-ref a i))
                   (vb (+ (if (<= i lb) (buffer-ref b i) 0u64) borrow)))
              (if (>= va vb)
                  (begin
                    (buffer-set! a i (- va vb))
                    (recur (+ i 1usize) 0u64))
                  (begin
                    (buffer-set! a i (- (+ va 4294967296u64) vb))
                    (recur (+ i 1usize) 1u64))))))
      (__bu_trim! a)))

  (defn __bu_cmp ((a (Buffer U64)) (b (Buffer U64))) I64
    (let ((la (as-usize (buffer-ref a 0usize)))
          (lb (as-usize (buffer-ref b 0usize))))
      (if (< la lb) -1
          (if (> la lb) 1
              (loop ((i la))
                (if (= i 0usize) 0
                    (let ((va (buffer-ref a i)) (vb (buffer-ref b i)))
                      (if (< va vb) -1 (if (> va vb) 1 (recur (- i 1usize)))))))))))

  (defn __bu_bit_len ((a (Buffer U64))) I64
    (let ((la (as-usize (buffer-ref a 0usize))))
      (if (= la 0usize) 0
          (let ((top (buffer-ref a la)))
            (+ (* (as-i64 (- la 1usize)) 32)
               (- 64 (as-i64 (clz top))))))))

  ;; Burger-Dybvig (PLDI 1996) exact shortest round-trip IEEE-754 f64->string formatter.
  (defn __rt_f64_to_str_pos ((x F64)) String
    (let* ((bits (bitcast-f64-u64 x))
           (be (as-i64 (bit-and (shr bits 52u32) 2047u64)))
           (frac (bit-and bits 4503599627370495u64))
           (is-sub (= be 0))
           (f (if is-sub frac (bit-or frac 4503599627370496u64)))
           (e (if is-sub -1074 (- be 1075)))
           (even (= (bit-and f 1u64) 0u64))
           (low-edge (and (> be 1) (= frac 0u64)))
           (r (__bu_new))
           (s (__bu_new))
           (mp (__bu_new))
           (mm (__bu_new))
           (tmp (__bu_new)))
      (if (>= e 0)
          (if low-edge
              (begin
                (__bu_set_u64! r f) (__bu_shl! r (+ e 2))
                (__bu_set_u64! s 4u64)
                (__bu_set_u64! mp 1u64) (__bu_shl! mp (+ e 1))
                (__bu_set_u64! mm 1u64) (__bu_shl! mm e))
              (begin
                (__bu_set_u64! r f) (__bu_shl! r (+ e 1))
                (__bu_set_u64! s 2u64)
                (__bu_set_u64! mp 1u64) (__bu_shl! mp e)
                (__bu_set_u64! mm 1u64) (__bu_shl! mm e)))
          (if low-edge
              (begin
                (__bu_set_u64! r f) (__bu_shl! r 2)
                (__bu_set_u64! s 1u64) (__bu_shl! s (+ (- 0 e) 2))
                (__bu_set_u64! mp 2u64)
                (__bu_set_u64! mm 1u64))
              (begin
                (__bu_set_u64! r f) (__bu_shl! r 1)
                (__bu_set_u64! s 1u64) (__bu_shl! s (+ (- 0 e) 1))
                (__bu_set_u64! mp 1u64)
                (__bu_set_u64! mm 1u64))))
      (let* ((f-bits (- 64 (as-i64 (clz f))))
             (est (float->int (floor (* (int->float (+ e (- f-bits 1))) 0.3010299956639812))))
             (k0 (+ est 1)))
        (if (>= k0 0)
            (__bu_mul_pow10! s k0)
            (let ((nk (- 0 k0)))
              (__bu_mul_pow10! r nk)
              (__bu_mul_pow10! mp nk)
              (__bu_mul_pow10! mm nk)))
        ;; Scale down while (r + mp) > s (or >= s if even)
        (let* ((k1 (loop ((k k0))
                     (__bu_copy! tmp r)
                     (__bu_add! tmp mp)
                     (let ((c (__bu_cmp tmp s)))
                       (if (or (> c 0) (and even (= c 0)))
                           (begin (__bu_mul_u32! s 10u64) (recur (+ k 1)))
                           k))))
               ;; Scale up while 10 * (r + mp) <= s (or < s if even)
               (k2 (loop ((k k1))
                     (__bu_copy! tmp r)
                     (__bu_add! tmp mp)
                     (__bu_mul_u32! tmp 10u64)
                     (let ((c (__bu_cmp tmp s)))
                       (if (or (< c 0) (and (not even) (= c 0)))
                           (begin
                             (__bu_mul_u32! r 10u64)
                             (__bu_mul_u32! mp 10u64)
                             (__bu_mul_u32! mm 10u64)
                             (recur (- k 1)))
                           k))))
               (digits (the (Buffer U8) (make-zeroed-buffer 32usize)))
               (dlen (loop ((idx 0usize))
                       (__bu_mul_u32! r 10u64)
                       (__bu_mul_u32! mp 10u64)
                       (__bu_mul_u32! mm 10u64)
                       (let ((d (loop ((q 0u8))
                                  (if (>= (__bu_cmp r s) 0)
                                      (begin (__bu_sub! r s) (recur (+ q 1u8)))
                                      q))))
                         (let* ((c1 (__bu_cmp r mm))
                                (tc1 (if even (<= c1 0) (< c1 0)))
                                (_ (begin (__bu_copy! tmp r) (__bu_add! tmp mp)))
                                (c2 (__bu_cmp tmp s))
                                (tc2 (if even (>= c2 0) (> c2 0))))
                           (if (and (not tc1) (not tc2))
                               (begin
                                 (buffer-set! digits idx (+ 48u8 d))
                                 (recur (+ idx 1usize)))
                               (let ((final-d
                                       (if (and tc1 (not tc2)) d
                                           (if (and (not tc1) tc2) (+ d 1u8)
                                               (begin
                                                 (__bu_copy! tmp r)
                                                 (__bu_shl! tmp 1)
                                                 (let ((ct (__bu_cmp tmp s)))
                                                   (if (< ct 0) d
                                                       (if (> ct 0) (+ d 1u8)
                                                           (if (= (bit-and d 1u8) 0u8) d (+ d 1u8))))))))))
                                 (buffer-set! digits idx (+ 48u8 final-d))
                                 (+ idx 1usize)))))))
               (dstr (__rt_str_slice (bytes->string digits) 0usize dlen))
               (exp (- k2 1)))
          (if (and (>= exp -4) (< exp 15))
              (if (>= exp 0)
                  (let ((int-len (as-usize (+ exp 1))))
                    (if (<= dlen int-len)
                        (let* ((zcount (- int-len dlen))
                               (zbuf (the (Buffer U8) (make-zeroed-buffer zcount))))
                          (loop ((i 0usize))
                            (if (= i zcount) ()
                                (begin (buffer-set! zbuf i 48u8) (recur (+ i 1usize)))))
                          (string-concat dstr (string-concat (bytes->string zbuf) ".0")))
                        (string-concat (__rt_str_slice dstr 0usize int-len)
                          (string-concat "." (__rt_str_slice dstr int-len dlen)))))
                  (let* ((zcount (as-usize (- (- 0 exp) 1)))
                         (zbuf (the (Buffer U8) (make-zeroed-buffer zcount))))
                    (loop ((i 0usize))
                      (if (= i zcount) ()
                          (begin (buffer-set! zbuf i 48u8) (recur (+ i 1usize)))))
                    (string-concat "0." (string-concat (bytes->string zbuf) dstr))))
              (let ((head (__rt_str_slice dstr 0usize 1usize))
                    (tail (if (> dlen 1usize) (__rt_str_slice dstr 1usize dlen) "0")))
                (string-concat head (string-concat "." (string-concat tail (string-concat "e" (__rt_i64_to_str exp)))))))))))

  (defn __rt_f64_to_str ((x F64)) String
    (let* ((bits (bitcast-f64-u64 x))
           (exp-bits (bit-and (shr bits 52u32) 2047u64))
           (frac-bits (bit-and bits 4503599627370495u64))
           (neg (!= (shr bits 63u32) 0u64)))
      (if (= exp-bits 2047u64)
          (if (!= frac-bits 0u64) "NaN" (if neg "-inf" "inf"))
          (if (= (bit-and bits 9223372036854775807u64) 0u64)
              (if neg "-0.0" "0.0")
              (if neg
                  (string-concat "-" (__rt_f64_to_str_pos (bitcast-u64-f64 (bit-and bits 9223372036854775807u64))))
                  (if (and (>= exp-bits 1023u64) (<= exp-bits 1072u64) (= x (floor x)) (< x 1.0e15))
                      (string-concat (__rt_u64_to_str (as-u64 (float->int x))) ".0")
                      (__rt_f64_to_str_pos x)))))))

  ;; Burger-Dybvig (PLDI 1996) exact shortest round-trip IEEE-754 binary32 (F32) formatter.
  (defn __rt_f32_to_str_pos ((bits U32)) String
    (let* ((be (as-i64 (bit-and (shr bits 23u32) 255u32)))
           (frac (bit-and bits 8388607u32))
           (is-sub (= be 0))
           (f (as-u64 (if is-sub frac (bit-or frac 8388608u32))))
           (e (if is-sub -149 (- be 150)))
           (even (= (bit-and f 1u64) 0u64))
           (low-edge (and (> be 1) (= frac 0u32)))
           (r (__bu_new))
           (s (__bu_new))
           (mp (__bu_new))
           (mm (__bu_new))
           (tmp (__bu_new)))
      (if (>= e 0)
          (if low-edge
              (begin
                (__bu_set_u64! r f) (__bu_shl! r (+ e 2))
                (__bu_set_u64! s 4u64)
                (__bu_set_u64! mp 1u64) (__bu_shl! mp (+ e 1))
                (__bu_set_u64! mm 1u64) (__bu_shl! mm e))
              (begin
                (__bu_set_u64! r f) (__bu_shl! r (+ e 1))
                (__bu_set_u64! s 2u64)
                (__bu_set_u64! mp 1u64) (__bu_shl! mp e)
                (__bu_set_u64! mm 1u64) (__bu_shl! mm e)))
          (if low-edge
              (begin
                (__bu_set_u64! r f) (__bu_shl! r 2)
                (__bu_set_u64! s 1u64) (__bu_shl! s (+ (- 0 e) 2))
                (__bu_set_u64! mp 2u64)
                (__bu_set_u64! mm 1u64))
              (begin
                (__bu_set_u64! r f) (__bu_shl! r 1)
                (__bu_set_u64! s 1u64) (__bu_shl! s (+ (- 0 e) 1))
                (__bu_set_u64! mp 1u64)
                (__bu_set_u64! mm 1u64))))
      (let* ((f-bits (- 64 (as-i64 (clz f))))
             (est (float->int (floor (* (int->float (+ e (- f-bits 1))) 0.3010299956639812))))
             (k0 (+ est 1)))
        (if (>= k0 0)
            (__bu_mul_pow10! s k0)
            (let ((nk (- 0 k0)))
              (__bu_mul_pow10! r nk)
              (__bu_mul_pow10! mp nk)
              (__bu_mul_pow10! mm nk)))
        (let* ((k1 (loop ((k k0))
                     (__bu_copy! tmp r)
                     (__bu_add! tmp mp)
                     (let ((c (__bu_cmp tmp s)))
                       (if (or (> c 0) (and even (= c 0)))
                           (begin (__bu_mul_u32! s 10u64) (recur (+ k 1)))
                           k))))
               (k2 (loop ((k k1))
                     (__bu_copy! tmp r)
                     (__bu_add! tmp mp)
                     (__bu_mul_u32! tmp 10u64)
                     (let ((c (__bu_cmp tmp s)))
                       (if (or (< c 0) (and (not even) (= c 0)))
                           (begin
                             (__bu_mul_u32! r 10u64)
                             (__bu_mul_u32! mp 10u64)
                             (__bu_mul_u32! mm 10u64)
                             (recur (- k 1)))
                           k))))
               (digits (the (Buffer U8) (make-zeroed-buffer 16usize)))
               (dlen (loop ((idx 0usize))
                       (__bu_mul_u32! r 10u64)
                       (__bu_mul_u32! mp 10u64)
                       (__bu_mul_u32! mm 10u64)
                       (let ((d (loop ((q 0u8))
                                  (if (>= (__bu_cmp r s) 0)
                                      (begin (__bu_sub! r s) (recur (+ q 1u8)))
                                      q))))
                         (let* ((c1 (__bu_cmp r mm))
                                (tc1 (if even (<= c1 0) (< c1 0)))
                                (_ (begin (__bu_copy! tmp r) (__bu_add! tmp mp)))
                                (c2 (__bu_cmp tmp s))
                                (tc2 (if even (>= c2 0) (> c2 0))))
                           (if (and (not tc1) (not tc2))
                               (begin
                                 (buffer-set! digits idx (+ 48u8 d))
                                 (recur (+ idx 1usize)))
                               (let ((final-d
                                       (if (and tc1 (not tc2)) d
                                           (if (and (not tc1) tc2) (+ d 1u8)
                                               (begin
                                                 (__bu_copy! tmp r)
                                                 (__bu_shl! tmp 1)
                                                 (let ((ct (__bu_cmp tmp s)))
                                                   (if (< ct 0) d
                                                       (if (> ct 0) (+ d 1u8)
                                                           (if (= (bit-and d 1u8) 0u8) d (+ d 1u8))))))))))
                                 (buffer-set! digits idx (+ 48u8 final-d))
                                 (+ idx 1usize)))))))
               (dstr (__rt_str_slice (bytes->string digits) 0usize dlen))
               (exp (- k2 1)))
          (if (and (>= exp -4) (< exp 10))
              (if (>= exp 0)
                  (let ((int-len (as-usize (+ exp 1))))
                    (if (<= dlen int-len)
                        (let* ((zcount (- int-len dlen))
                               (zbuf (the (Buffer U8) (make-zeroed-buffer zcount))))
                          (loop ((i 0usize))
                            (if (= i zcount) ()
                                (begin (buffer-set! zbuf i 48u8) (recur (+ i 1usize)))))
                          (string-concat dstr (bytes->string zbuf)))
                        (string-concat (__rt_str_slice dstr 0usize int-len)
                          (string-concat "." (__rt_str_slice dstr int-len dlen)))))
                  (let* ((zcount (as-usize (- (- 0 exp) 1)))
                         (zbuf (the (Buffer U8) (make-zeroed-buffer zcount))))
                    (loop ((i 0usize))
                      (if (= i zcount) ()
                          (begin (buffer-set! zbuf i 48u8) (recur (+ i 1usize)))))
                    (string-concat "0." (string-concat (bytes->string zbuf) dstr))))
              (let ((head (__rt_str_slice dstr 0usize 1usize))
                    (tail (if (> dlen 1usize) (string-concat "." (__rt_str_slice dstr 1usize dlen)) "")))
                (string-concat head (string-concat tail (string-concat "e" (__rt_i64_to_str exp))))))))))

  (defn __rt_f32_to_str ((x F32)) String
    (let* ((bits (bitcast-f32-u32 x))
           (exp-bits (bit-and (shr bits 23u32) 255u32))
           (frac-bits (bit-and bits 8388607u32))
           (neg (!= (shr bits 31u32) 0u32))
           (abs-bits (bit-and bits 2147483647u32)))
      (if (= exp-bits 255u32)
          (if (!= frac-bits 0u32) "NaN" (if neg "-inf" "inf"))
          (if (= abs-bits 0u32)
              (if neg "-0" "0")
              (if neg
                  (string-concat "-" (__rt_f32_to_str_pos abs-bits))
                  (__rt_f32_to_str_pos abs-bits))))))

  (defn __rt_pow10_exact_f64 ((p I64)) F64
    (loop ((k 0) (v 1.0)) (if (= k p) v (recur (+ k 1) (* v 10.0)))))

  ;; Exact IEEE-754 decimal-to-f64 parser: O(1) exponent bounds, Clinger fast path,
  ;; and mathematically exact round-to-nearest ties-to-even BigU fallback.
  (defn __rt_f64_parse ((raw String)) F64
    (let* ((s (__rt_str_trim raw))
           (n (string-byte-len s)))
      (if (= n 0usize) (raise "ArithmeticError: invalid float")
          (let* ((b0 (string-byte-at s 0usize))
                 (neg (= b0 45u8))
                 (start (if (or neg (= b0 43u8)) 1usize 0usize))
                 (rem (- n start)))
            (if (and (= rem 3usize)
                     (= (bit-or (string-byte-at s start) 32u8) 110u8)
                     (= (bit-or (string-byte-at s (+ start 1usize)) 32u8) 97u8)
                     (= (bit-or (string-byte-at s (+ start 2usize)) 32u8) 110u8))
                (if neg (bitcast-u64-f64 0xFFF8000000000000u64) (/ 0.0 0.0))
                (if (or (and (= rem 3usize)
                             (= (bit-or (string-byte-at s start) 32u8) 105u8)
                             (= (bit-or (string-byte-at s (+ start 1usize)) 32u8) 110u8)
                             (= (bit-or (string-byte-at s (+ start 2usize)) 32u8) 102u8))
                        (and (= rem 8usize)
                             (= (bit-or (string-byte-at s start) 32u8) 105u8)
                             (= (bit-or (string-byte-at s (+ start 1usize)) 32u8) 110u8)
                             (= (bit-or (string-byte-at s (+ start 2usize)) 32u8) 102u8)
                             (= (bit-or (string-byte-at s (+ start 3usize)) 32u8) 105u8)
                             (= (bit-or (string-byte-at s (+ start 4usize)) 32u8) 110u8)
                             (= (bit-or (string-byte-at s (+ start 5usize)) 32u8) 105u8)
                             (= (bit-or (string-byte-at s (+ start 6usize)) 32u8) 116u8)
                             (= (bit-or (string-byte-at s (+ start 7usize)) 32u8) 121u8)))
                    (if neg (/ -1.0 0.0) (/ 1.0 0.0))
                    (let* ((digits (the (Buffer U8) (make-zeroed-buffer 770usize)))
                             ;; Scan mantissa digits: store up to 768 significant digits + sticky digit.
                             (scan-res
                               (loop ((i start) (in-frac false) (has-digit false) (nd 0usize) (sig 0u64) (sig-cnt 0usize) (dec-exp 0) (sticky false))
                                 (if (= i n)
                                     (let ((out (the (Buffer I64) (make-zeroed-buffer 6usize))))
                                       (buffer-set! out 0usize (as-i64 i))
                                       (buffer-set! out 1usize (if has-digit 1 0))
                                       (buffer-set! out 2usize (as-i64 nd))
                                       (buffer-set! out 3usize (as-i64 sig))
                                       (buffer-set! out 4usize dec-exp)
                                       (buffer-set! out 5usize (if sticky 1 0))
                                       out)
                                     (let ((b (string-byte-at s i)))
                                       (if (or (= b 101u8) (= b 69u8))
                                           (let ((out (the (Buffer I64) (make-zeroed-buffer 6usize))))
                                             (buffer-set! out 0usize (as-i64 i))
                                             (buffer-set! out 1usize (if has-digit 1 0))
                                             (buffer-set! out 2usize (as-i64 nd))
                                             (buffer-set! out 3usize (as-i64 sig))
                                             (buffer-set! out 4usize dec-exp)
                                             (buffer-set! out 5usize (if sticky 1 0))
                                             out)
                                           (if (and (= b 46u8) (not in-frac))
                                               (recur (+ i 1usize) true has-digit nd sig sig-cnt dec-exp sticky)
                                               (if (and (>= b 48u8) (<= b 57u8))
                                                   (let ((d (- b 48u8)))
                                                     (if (and (= nd 0usize) (= d 0u8))
                                                         ;; Leading zero (does not add significant digit)
                                                         (recur (+ i 1usize) in-frac true 0usize 0u64 0usize
                                                                (if in-frac (- dec-exp 1) dec-exp) sticky)
                                                         (if (< nd 768usize)
                                                             (begin
                                                               (buffer-set! digits nd d)
                                                               (let ((sig2 (if (< sig-cnt 19usize) (+ (* sig 10u64) (as-u64 d)) sig))
                                                                     (sc2 (if (< sig-cnt 19usize) (+ sig-cnt 1usize) sig-cnt)))
                                                                 (recur (+ i 1usize) in-frac true (+ nd 1usize) sig2 sc2
                                                                        (if in-frac (- dec-exp 1) dec-exp) sticky)))
                                                             (recur (+ i 1usize) in-frac true nd sig sig-cnt
                                                                    (if in-frac dec-exp (+ dec-exp 1))
                                                                    (or sticky (!= d 0u8))))))
                                                   (raise "ArithmeticError: invalid float"))))))))
                             (pos (as-usize (buffer-ref scan-res 0usize)))
                             (has-digit (!= (buffer-ref scan-res 1usize) 0))
                             (nd0 (as-usize (buffer-ref scan-res 2usize)))
                             (sig (as-u64 (buffer-ref scan-res 3usize)))
                             (dec-exp (buffer-ref scan-res 4usize))
                             (sticky (!= (buffer-ref scan-res 5usize) 0)))
                        (if (not has-digit)
                            (raise "ArithmeticError: invalid float")
                            (let* ((exp-val
                                     (if (= pos n) 0
                                         (let ((ei (+ pos 1usize)))
                                           (if (= ei n) (raise "ArithmeticError: invalid float")
                                               (let* ((eb (string-byte-at s ei))
                                                      (eneg (= eb 45u8))
                                                      (es (if (or eneg (= eb 43u8)) (+ ei 1usize) ei)))
                                                 (if (= es n) (raise "ArithmeticError: invalid float")
                                                     (let ((emag (loop ((j es) (acc 0))
                                                                   (if (= j n) acc
                                                                       (let ((c (string-byte-at s j)))
                                                                         (if (or (< c 48u8) (> c 57u8))
                                                                             (raise "ArithmeticError: invalid float")
                                                                             (let ((acc2 (if (< acc 1000000)
                                                                                             (+ (* acc 10) (as-i64 (- c 48u8)))
                                                                                             1000000)))
                                                                               (recur (+ j 1usize) acc2))))))))
                                                       (if eneg (- 0 emag) emag))))))))
                                   (sign-bit (if neg 9223372036854775808u64 0u64)))
                              (if (= nd0 0usize)
                                  (bitcast-u64-f64 sign-bit)
                                  (let* ((nd (if sticky
                                                 (begin (buffer-set! digits nd0 1u8) (+ nd0 1usize))
                                                 nd0))
                                         (eff-exp (+ (+ dec-exp exp-val) (if sticky -1 0)))
                                         ;; Exponent of most-significant digit: eff-exp + nd - 1
                                         (msd-exp (+ eff-exp (as-i64 (- nd 1usize)))))
                                    (if (> msd-exp 310)
                                        (bitcast-u64-f64 (bit-or sign-bit 9218868437227405312u64))
                                        (if (< msd-exp -330)
                                            (bitcast-u64-f64 sign-bit)
                                            ;; Clinger O(1) exact IEEE fast path
                                            (if (and (<= nd 15usize) (not sticky) (<= sig 9007199254740991u64)
                                                     (>= eff-exp -22) (<= eff-exp 22))
                                                (let* ((base (int->float (as-i64 sig)))
                                                       (mag (if (>= eff-exp 0)
                                                                (* base (__rt_pow10_exact_f64 eff-exp))
                                                                (/ base (__rt_pow10_exact_f64 (- 0 eff-exp))))))
                                                  (if neg (- 0.0 mag) mag))
                                                ;; Exact BigU round-to-nearest ties-to-even fallback
                                                (let ((num (__bu_new))
                                                      (den (__bu_new)))
                                                  (loop ((i 0usize))
                                                    (if (= i nd) ()
                                                        (begin
                                                          (__bu_mul_u32! num 10u64)
                                                          (__bu_add_u32! num (as-u64 (buffer-ref digits i)))
                                                          (recur (+ i 1usize)))))
                                                  (__bu_set_u64! den 1u64)
                                                  (if (>= eff-exp 0)
                                                      (__bu_mul_pow10! num eff-exp)
                                                      (__bu_mul_pow10! den (- 0 eff-exp)))
                                                  (let* ((bl-num (__bu_bit_len num))
                                                         (bl-den (__bu_bit_len den))
                                                         (be0 (- bl-num bl-den)))
                                                    (if (> be0 0) (__bu_shl! den be0)
                                                        (if (< be0 0) (__bu_shl! num (- 0 be0)) ()))
                                                    ;; Ensure den <= num < 2 * den
                                                    (let* ((be (if (< (__bu_cmp num den) 0)
                                                                   (begin (__bu_shl! num 1) (- be0 1))
                                                                   be0))
                                                           (ieee-exp (+ be 1023)))
                                                      (if (>= ieee-exp 2047)
                                                          (bitcast-u64-f64 (bit-or sign-bit 9218868437227405312u64))
                                                          (if (<= ieee-exp -53)
                                                              (bitcast-u64-f64 sign-bit)
                                                              (let ((shift (if (> ieee-exp 0) 52 (+ 52 (- ieee-exp 1)))))
                                                                (if (< shift 0)
                                                                    ;; Exact tie at 2^-1075 rounds to even (0.0); strictly greater rounds to 5e-324
                                                                    (if (> (__bu_cmp num den) 0)
                                                                        (bitcast-u64-f64 (bit-or sign-bit 1u64))
                                                                        (bitcast-u64-f64 sign-bit))
                                                                    (let* ((q0 (loop ((k 0) (q 0u64))
                                                                                 (let ((q2 (if (>= (__bu_cmp num den) 0)
                                                                                               (begin (__bu_sub! num den) (bit-or (shl q 1u32) 1u64))
                                                                                               (shl q 1u32))))
                                                                                   (if (= k shift) q2
                                                                                       (begin (__bu_shl! num 1) (recur (+ k 1) q2))))))
                                                                           (_ (__bu_shl! num 1))
                                                                           (cmp (__bu_cmp num den))
                                                                           (round-up (or (> cmp 0) (and (= cmp 0) (= (bit-and q0 1u64) 1u64))))
                                                                           (q1 (if round-up (+ q0 1u64) q0)))
                                                                      (if (> ieee-exp 0)
                                                                          (let* ((carry (= q1 9007199254740992u64))
                                                                                 (qf (if carry (shr q1 1u32) q1))
                                                                                 (ef (if carry (+ ieee-exp 1) ieee-exp)))
                                                                            (if (>= ef 2047)
                                                                                (bitcast-u64-f64 (bit-or sign-bit 9218868437227405312u64))
                                                                                (bitcast-u64-f64 (bit-or sign-bit (bit-or (shl (as-u64 ef) 52u32) (bit-and qf 4503599627370495u64))))))
                                                                          (if (= q1 4503599627370496u64)
                                                                              (bitcast-u64-f64 (bit-or sign-bit 4503599627370496u64))
                                                                              (bitcast-u64-f64 (bit-or sign-bit q1))))))))))))))))))))))))))

  ;; 4-part exact Cody-Waite range reduction mod pi/2 (125-bit pi/2 split into 24-bit exact chunks)
  ;; + dedicated minimax Horner kernels on [-pi/4, pi/4] for < 0.55 ULP sin/cos accuracy.
  (defn __rt_sin_kernel ((r F64)) F64
    (let ((x2 (* r r)))
      (* r (+ 1.0 (* x2 (+ -0.16666666666666666
               (* x2 (+ 0.008333333333333333
               (* x2 (+ -0.0001984126984126984
               (* x2 (+ 2.7557319223985893e-6
               (* x2 (+ -2.505210838544172e-8
               (* x2 (+ 1.6059043836821613e-10
               (* x2 -7.647163731819816e-13)))))))))))))))))

  (defn __rt_cos_kernel ((r F64)) F64
    (let ((x2 (* r r)))
      (+ 1.0 (* x2 (+ -0.5
               (* x2 (+ 0.041666666666666664
               (* x2 (+ -0.001388888888888889
               (* x2 (+ 2.48015873015873e-5
               (* x2 (+ -2.755731922398589e-7
               (* x2 (+ 2.08767569878681e-9
               (* x2 -1.1470745597729725e-11))))))))))))))))

  ;; 40 32-bit words (1280 bits) of 2/pi for exact Payne-Hanek range reduction across all finite F64.
  (defn __rt_two_over_pi_word ((idx I64)) U64
    (match idx
      (0 0xa2f9836eu64) (1 0x4e441529u64) (2 0xfc2757d1u64) (3 0xf534ddc0u64)
      (4 0xdb629599u64) (5 0x3c439041u64) (6 0xfe5163abu64) (7 0xdebbc561u64)
      (8 0xb7246e3au64) (9 0x424dd2e0u64) (10 0x06492eeau64) (11 0x09d1921cu64)
      (12 0xfe1deb1cu64) (13 0xb129a73eu64) (14 0xe88235f5u64) (15 0x2ebb4484u64)
      (16 0xe99c7026u64) (17 0xb45f7e41u64) (18 0x3991d639u64) (19 0x835339f4u64)
      (20 0x9c845f8bu64) (21 0xbdf9283bu64) (22 0x1ff897ffu64) (23 0xde05980fu64)
      (24 0xef2f118bu64) (25 0x5a0a6d1fu64) (26 0x6d367ecfu64) (27 0x27cb09b7u64)
      (28 0x4f463f66u64) (29 0x9e5fea2du64) (30 0x7527bac7u64) (31 0xebe5f17bu64)
      (32 0x3d0739f7u64) (33 0x8a5292eau64) (34 0x6bfb5fb1u64) (35 0x1f8d5d08u64)
      (36 0x56033046u64) (37 0xfc7b6babu64) (38 0xf0cfbc20u64) (39 0x9af4361du64)
      (_ 0u64)))

  (defn __rt_ph_add_limb! ((p (Buffer U64)) (pos USize) (val U64)) Unit
    (loop ((i pos) (c val))
      (if (or (= c 0u64) (>= i 10usize)) ()
          (let ((sum (+ (buffer-ref p i) c)))
            (buffer-set! p i (bit-and sum 4294967295u64))
            (recur (+ i 1usize) (shr sum 32u32))))))

  (defn __rt_ph_u32_at ((p (Buffer U64)) (bit-pos I64)) U64
    (let* ((wi (as-usize (/ bit-pos 32)))
           (bi (as-u32 (% bit-pos 32)))
           (w0 (buffer-ref p wi))
           (w1 (buffer-ref p (+ wi 1usize))))
      (bit-and (shr (bit-or w0 (shl w1 32u32)) bi) 4294967295u64)))

  ;; Exact Payne-Hanek range reduction mod pi/2 for |x| >= 2^20.
  (defn __rt_trig_payne_hanek ((x F64) (q-off I64)) F64
    (let* ((neg (< x 0.0))
           (ax (if neg (- 0.0 x) x))
           (bits (bitcast-f64-u64 ax))
           (be (- (as-i64 (bit-and (shr bits 52u32) 2047u64)) 1023))
           (m (bit-or (bit-and bits 4503599627370495u64) 4503599627370496u64))
           (m-lo (bit-and m 4294967295u64))
           (m-hi (shr m 32u32))
           (e (- be 52))
           (k0 (if (>= e 2) (/ (- e 2) 32) 0))
           (s (- (* (+ k0 7) 32) e))
           (p (the (Buffer U64) (make-zeroed-buffer 10usize))))
      (loop ((j 0))
        (if (= j 7) ()
            (let* ((w (__rt_two_over_pi_word (+ k0 (- 6 j))))
                   (p0 (* w m-lo))
                   (p1 (* w m-hi)))
              (__rt_ph_add_limb! p (as-usize j) (bit-and p0 4294967295u64))
              (__rt_ph_add_limb! p (as-usize (+ j 1)) (shr p0 32u32))
              (__rt_ph_add_limb! p (as-usize (+ j 1)) (bit-and p1 4294967295u64))
              (__rt_ph_add_limb! p (as-usize (+ j 2)) (shr p1 32u32))
              (recur (+ j 1)))))
      (let* ((q-raw (as-i64 (bit-and (__rt_ph_u32_at p s) 3u64)))
             (f3 (__rt_ph_u32_at p (- s 32)))
             (f2 (__rt_ph_u32_at p (- s 64)))
             (f1 (__rt_ph_u32_at p (- s 96)))
             (f0 (__rt_ph_u32_at p (- s 128)))
             (f-neg (>= f3 2147483648u64))
             (q1 (if f-neg (bit-and (+ q-raw 1) 3) q-raw))
             (hi64-raw (bit-or (shl f3 32u32) f2))
             (lo64-raw (bit-or (shl f1 32u32) f0))
             ;; If f >= 0.5, compute 2^128 - (hi64_raw, lo64_raw)
             (lo64 (if f-neg (- 0u64 lo64-raw) lo64-raw))
             (hi64 (if f-neg
                       (if (= lo64-raw 0u64) (- 0u64 hi64-raw) (bit-not hi64-raw))
                       hi64-raw))
             (r-mag
               (if (and (= hi64 0u64) (= lo64 0u64))
                   0.0
                   (let* ((lz (if (= hi64 0u64) (+ 64 (as-i64 (clz lo64))) (as-i64 (clz hi64))))
                          (n-hi (if (= hi64 0u64)
                                    (shl lo64 (clz lo64))
                                    (let ((sh (clz hi64)))
                                      (if (= sh 0u32) hi64
                                          (bit-or (shl hi64 sh) (shr lo64 (- 64u32 sh)))))))
                          (n-lo (if (= hi64 0u64)
                                    0u64
                                    (let ((sh (clz hi64)))
                                      (if (= sh 0u32) lo64 (shl lo64 sh)))))
                          (top53 (shr n-hi 11u32))
                          (rem53 (bit-or (shl (bit-and n-hi 2047u64) 42u32) (shr n-lo 22u32)))
                          (f-hi (__rt_f64_ldexp (int->float (as-i64 top53)) (- -53 lz)))
                          (f-lo (__rt_f64_ldexp (int->float (as-i64 rem53)) (- -106 lz)))
                          (pio2-hi (bitcast-u64-f64 0x3FF921FB54442D18u64))
                          (pio2-lo (bitcast-u64-f64 0x3C91A62633145C07u64)))
                     (+ (* f-hi pio2-hi) (+ (* f-hi pio2-lo) (* f-lo pio2-hi))))))
             (r-signed (if f-neg (- 0.0 r-mag) r-mag))
             (q-final (bit-and (+ (if neg (- 0 q1) q1) q-off) 3))
             (r-final (if neg (- 0.0 r-signed) r-signed)))
        (if (= q-final 0) (__rt_sin_kernel r-final)
            (if (= q-final 1) (__rt_cos_kernel r-final)
                (if (= q-final 2) (- 0.0 (__rt_sin_kernel r-final))
                    (- 0.0 (__rt_cos_kernel r-final))))))))

  (defn __rt_trig_reduce_dispatch ((x F64) (q-off I64)) F64
    (if (= (bit-and (shr (bitcast-f64-u64 x) 52u32) 2047u64) 2047u64)
        (/ 0.0 0.0)
        (let ((ax (if (< x 0.0) (- 0.0 x) x)))
          (if (>= ax 1048576.0)
              (__rt_trig_payne_hanek x q-off)
              (let* ((inv-pio2 0.63661977236758138243)
                     (pio2-a (bitcast-u64-f64 4609753056584663040u64))
                     (pio2-b (bitcast-u64-f64 4500296887714185216u64))
                     (pio2-c (bitcast-u64-f64 4393339057296375808u64))
                     (pio2-d (bitcast-u64-f64 4285399695588295578u64))
                     (kf (floor (+ (* x inv-pio2) 0.5)))
                     (ki (float->int kf))
                     (r (- (- (- (- x (* kf pio2-a)) (* kf pio2-b)) (* kf pio2-c)) (* kf pio2-d)))
                     (q (bit-and (+ ki q-off) 3)))
                (if (= q 0) (__rt_sin_kernel r)
                    (if (= q 1) (__rt_cos_kernel r)
                        (if (= q 2) (- 0.0 (__rt_sin_kernel r))
                            (- 0.0 (__rt_cos_kernel r))))))))))

  (defn __rt_f64_sin ((x F64)) F64
    (__rt_trig_reduce_dispatch x 0))

  (defn __rt_f64_cos ((x F64)) F64
    (__rt_trig_reduce_dispatch x 1))

  (defn __rt_f64_exp ((x F64)) F64
    (if (!= x x) x
        (if (> x 709.782712893384) (/ 1.0 0.0)
            (if (< x -745.1332191019412) 0.0
                (let* ((inv-ln2 1.44269504088896340736)
                       (ln2-hi (bitcast-u64-f64 0x3FE62E42FEE00000u64))
                       (ln2-lo (bitcast-u64-f64 0x3DEA39EF35793C76u64))
                       (k (float->int (floor (+ (* x inv-ln2) 0.5))))
                       (kf (int->float k))
                       (r (- (- x (* kf ln2-hi)) (* kf ln2-lo)))
                       (p (+ 1.0 (* r (+ 1.0 (* r (+ 0.5 (* r (+ 0.16666666666666666
                             (* r (+ 0.041666666666666664 (* r (+ 0.008333333333333333
                             (* r (+ 0.001388888888888889 (* r (+ 0.0001984126984126984
                             (* r (+ 2.48015873015873e-5 (* r (+ 2.7557319223985893e-6
                             (* r (+ 2.755731922398589e-7 (* r (+ 2.505210838544172e-8
                             (* r 2.08767569878681e-9))))))))))))))))))))))))))
                  (if (> k 1023)
                      (let ((k1 (/ k 2)))
                        (* (* p (bitcast-u64-f64 (shl (as-u64 (+ k1 1023)) 52u32)))
                           (bitcast-u64-f64 (shl (as-u64 (+ (- k k1) 1023)) 52u32))))
                      (if (>= k -1022)
                          (* p (bitcast-u64-f64 (shl (as-u64 (+ k 1023)) 52u32)))
                          (* (* p (bitcast-u64-f64 (shl (as-u64 (+ (+ k 512) 1023)) 52u32)))
                             (bitcast-u64-f64 (shl (as-u64 511) 52u32))))))))))

  (defn __rt_f64_log ((x F64)) F64
    (if (!= x x) x
        (if (< x 0.0) (/ 0.0 0.0)
            (if (= x 0.0) (/ -1.0 0.0)
                (let ((bits0 (bitcast-f64-u64 x)))
                  (if (= bits0 9218868437227405312u64) x
                      (let* ((is-sub (< bits0 4503599627370496u64))
                             (x1 (if is-sub (* x 18014398509481984.0) x))
                             (sub-adj (if is-sub -54 0))
                             (bits (bitcast-f64-u64 x1))
                             (e0 (+ (- (as-i64 (bit-and (shr bits 52u32) 2047u64)) 1023) sub-adj))
                             (m0 (bitcast-u64-f64 (bit-or (bit-and bits 4503599627370495u64) 4607182418800017408u64)))
                             (hi (>= m0 1.4142135623730951))
                             (v (if hi (* m0 0.5) m0))
                             (k (if hi (+ e0 1) e0))
                             (kf (int->float k))
                             (ln2-hi (bitcast-u64-f64 0x3FE62E42FEE00000u64))
                             (ln2-lo (bitcast-u64-f64 0x3DEA39EF35793C76u64))
                             (y (/ (- v 1.0) (+ v 1.0)))
                             (y2 (* y y))
                             (poly (* 2.0 (* y (+ 1.0 (* y2 (+ 0.3333333333333333
                                       (* y2 (+ 0.2
                                       (* y2 (+ 0.14285714285714285
                                       (* y2 (+ 0.1111111111111111
                                       (* y2 (+ 0.09090909090909091
                                       (* y2 (+ 0.07692307692307693
                                       (* y2 (+ 0.06666666666666667
                                       (* y2 0.058823529411764705))))))))))))))))))))
                        (+ (* kf ln2-hi) (+ (* kf ln2-lo) poly)))))))))

  ;; Exact IEEE-754 FMA(a, b, c) for F64 via Scaled Dekker-Veltkamp + Boldo-Melquiond Round-to-Odd.
  (defn __rt_f64_ldexp ((x F64) (exp I64)) F64
    (loop ((v x) (e exp))
      (if (= e 0)
          v
          (if (> e 1023)
              (recur (* v (bitcast-u64-f64 0x7FE0000000000000u64)) (- e 1023))
              (if (< e -1022)
                  (recur (* v (bitcast-u64-f64 0x0010000000000000u64)) (+ e 1022))
                  (* v (bitcast-u64-f64 (shl (as-u64 (+ e 1023)) 52u32))))))))

  (defn __rt_f64_unbiased_exp ((x F64)) I64
    (let* ((bits (bitcast-f64-u64 x))
           (be (as-i64 (bit-and (shr bits 52u32) 0x7FFu64))))
      (if (= be 0)
          ;; Subnormal: normalize by 2^54 then extract exponent
          (let* ((norm (* x (bitcast-u64-f64 0x4350000000000000u64)))
                 (nbe (as-i64 (bit-and (shr (bitcast-f64-u64 norm) 52u32) 0x7FFu64))))
            (- nbe 1077))
          (- be 1023))))

  (defn __rt_f64_norm_mant ((x F64)) F64
    (let* ((bits (bitcast-f64-u64 x))
           (be (bit-and (shr bits 52u32) 0x7FFu64))
           (nbits (if (= be 0u64)
                      (bitcast-f64-u64 (* x (bitcast-u64-f64 0x4350000000000000u64)))
                      bits)))
      ;; Keep sign bit + mantissa, set exponent to 1023 (so magnitude is in [1.0, 2.0)).
      (bitcast-u64-f64 (bit-or (bit-and nbits 0x800FFFFFFFFFFFFFu64) 0x3FF0000000000000u64))))

  (defn __rt_f64_fma ((a F64) (b F64) (c F64)) F64
    (let* ((abits (bitcast-f64-u64 a))
           (bbits (bitcast-f64-u64 b))
           (cbits (bitcast-f64-u64 c))
           (ae (bit-and (shr abits 52u32) 0x7FFu64))
           (be (bit-and (shr bbits 52u32) 0x7FFu64))
           (ce (bit-and (shr cbits 52u32) 0x7FFu64)))
      (if (and (= ce 0x7FFu64) (!= ae 0x7FFu64) (!= be 0x7FFu64))
          c
          (if (or (= ae 0x7FFu64) (= be 0x7FFu64) (= ce 0x7FFu64)
                  (= a 0.0) (= b 0.0))
              (+ (* a b) c)
              (if (= c 0.0)
                  (* a b)
                  (let* ((ea (__rt_f64_unbiased_exp a))
                 (eb (__rt_f64_unbiased_exp b))
                 (ec (__rt_f64_unbiased_exp c))
                 (p-exp (+ ea eb))
                 (am (__rt_f64_norm_mant a))
                 (bm (__rt_f64_norm_mant b)))
            (if (> ec (+ p-exp 60))
                ;; |a*b| < 2^-58 * |c|: cannot affect c in RNE unless exact tie (impossible here)
                c
                (let* (;; Exact Dekker-Veltkamp TwoProd on am, bm in [1.0, 2.0) — guaranteed overflow/underflow-free
                       (split 134217729.0)
                       (ca (* split am))
                       (a-hi (- ca (- ca am)))
                       (a-lo (- am a-hi))
                       (cb (* split bm))
                       (b-hi (- cb (- cb bm)))
                       (b-lo (- bm b-hi))
                       (p-hi (* am bm))
                       (p-lo (+ (+ (+ (- (* a-hi b-hi) p-hi) (* a-hi b-lo)) (* a-lo b-hi)) (* a-lo b-lo)))
                       ;; Scale c into p-exp's frame (clamping tiny c to sticky +/- 2^-110)
                       (c-s (if (< ec (- p-exp 110))
                                (if (< c 0.0)
                                    (- 0.0 (bitcast-u64-f64 0x3910000000000000u64))
                                    (bitcast-u64-f64 0x3910000000000000u64))
                                (__rt_f64_ldexp c (- 0 p-exp))))
                       ;; TwoSum(p-hi, c-s) -> (s, t)
                       (s (+ p-hi c-s))
                       (v (- s p-hi))
                       (t (+ (- p-hi (- s v)) (- c-s v)))
                       ;; TwoSum(t, p-lo) -> (u, w)
                       (u (+ t p-lo))
                       (v2 (- u t))
                       (w (+ (- t (- u v2)) (- p-lo v2)))
                       ;; Boldo-Melquiond Round-to-Odd on u using sticky w
                       (u-odd (if (and (!= u 0.0) (!= w 0.0) (= (bit-and (bitcast-f64-u64 u) 1u64) 0u64))
                                  (let ((ub (bitcast-f64-u64 u)))
                                    (if (or (and (> u 0.0) (> w 0.0)) (and (< u 0.0) (< w 0.0)))
                                        (bitcast-u64-f64 (+ ub 1u64))
                                        (bitcast-u64-f64 (- ub 1u64))))
                                  u))
                       ;; Round-to-Odd sum for normal results; subnormal path below renormalizes s + u + w directly
                       (r-hi (+ s u-odd)))
                  (if (= r-hi 0.0)
                      (if (= w 0.0) 0.0 (__rt_f64_ldexp w p-exp))
                      (let* ((re (__rt_f64_unbiased_exp r-hi))
                             (final-exp (+ re p-exp)))
                        (if (and (< final-exp -1022) (>= final-exp -1075))
                            ;; Subnormal result: renormalize exact 3-term expansion s + u + w -> r1 + d1 + e-lo
                            ;; (free of u-odd perturbation) and handle final-exp == -1023 directly in integer
                            ;; significand bits (p - q == 1), using Boldo-Melquiond round-to-odd for <= -1024 (p - q >= 2).
                            (let* ((r0 (+ s u))
                                   (v0 (- r0 s))
                                   (e0 (+ (- s (- r0 v0)) (- u v0)))
                                   (ehi (+ e0 w))
                                   (ve (- ehi e0))
                                   (elo (+ (- e0 (- ehi ve)) (- w ve)))
                                   (r1 (+ r0 ehi))
                                   (v1 (- r1 r0))
                                   (d1 (+ (- r0 (- r1 v1)) (- ehi v1)))
                                   (sticky (if (!= d1 0.0) d1 elo))
                                   (fe1 (+ (__rt_f64_unbiased_exp r1) p-exp)))
                              (if (>= fe1 -1022)
                                  (__rt_f64_ldexp r1 p-exp)
                                  (if (= fe1 -1023)
                                      (let* ((rb (bitcast-f64-u64 r1))
                                             (sign (bit-and rb 0x8000000000000000u64))
                                             (sig53 (bit-or (bit-and rb 0x000FFFFFFFFFFFFFu64) 0x0010000000000000u64))
                                             (q0 (shr sig53 1u32))
                                             (round-bit (bit-and sig53 1u64))
                                             (same-sign (or (and (> r1 0.0) (> sticky 0.0)) (and (< r1 0.0) (< sticky 0.0))))
                                             (inc (if (= round-bit 0u64)
                                                      0u64
                                                      (if (!= sticky 0.0)
                                                          (if same-sign 1u64 0u64)
                                                          (bit-and q0 1u64)))))
                                        (bitcast-u64-f64 (bit-or sign (+ q0 inc))))
                                      (let* ((r-odd (if (and (!= sticky 0.0) (= (bit-and (bitcast-f64-u64 r1) 1u64) 0u64))
                                                        (let ((rb (bitcast-f64-u64 r1)))
                                                          (if (or (and (> r1 0.0) (> sticky 0.0)) (and (< r1 0.0) (< sticky 0.0)))
                                                              (bitcast-u64-f64 (+ rb 1u64))
                                                              (bitcast-u64-f64 (- rb 1u64))))
                                                        r1))
                                             (re-odd (__rt_f64_unbiased_exp r-odd))
                                             (final-exp-odd (+ re-odd p-exp))
                                             (r-norm (__rt_f64_norm_mant r-odd))
                                             (mid-scale (bitcast-u64-f64 (shl (as-u64 (+ (+ final-exp-odd 54) 1023)) 52u32)))
                                             (sub-scale (bitcast-u64-f64 0x3C90000000000000u64)))
                                        (* (* r-norm mid-scale) sub-scale)))))
                            (__rt_f64_ldexp r-hi p-exp))))))))))))

  ;; Exact IEEE-754 FMA(a, b, c) for F32 via exact F64 product + TwoSum + Boldo-Melquiond Round-to-Odd.
  (defn __rt_f32_fma ((a F32) (b F32) (c F32)) F32
    (let* ((ad (the F64 (float-cast a)))
           (bd (the F64 (float-cast b)))
           (cd (the F64 (float-cast c)))
           (abits (bitcast-f32-u32 a))
           (bbits (bitcast-f32-u32 b))
           (cbits (bitcast-f32-u32 c))
           (ae (bit-and (shr abits 23u32) 0xFFu32))
           (be (bit-and (shr bbits 23u32) 0xFFu32))
           (ce (bit-and (shr cbits 23u32) 0xFFu32)))
      (if (and (= ce 0xFFu32) (!= ae 0xFFu32) (!= be 0xFFu32))
          c
          (if (or (= ae 0xFFu32) (= be 0xFFu32) (= ce 0xFFu32)
                  (= ad 0.0) (= bd 0.0) (= cd 0.0))
              (the F32 (float-cast (+ (* ad bd) cd)))
              ;; Since F32 has 24-bit significand, ad*bd is 48 bits -> 100% exact in F64!
              (let* ((p (* ad bd))
                     (s (+ p cd))
                     (v (- s p))
                     (t (+ (- p (- s v)) (- cd v)))
                     (s-odd (if (and (!= s 0.0) (!= t 0.0) (= (bit-and (bitcast-f64-u64 s) 1u64) 0u64))
                                (let ((sb (bitcast-f64-u64 s)))
                                  (if (or (and (> s 0.0) (> t 0.0)) (and (< s 0.0) (< t 0.0)))
                                      (bitcast-u64-f64 (+ sb 1u64))
                                      (bitcast-u64-f64 (- sb 1u64))))
                                s)))
                (the F32 (float-cast s-odd)))))))

  ;; Structural equality for dynamically boxed Any values (value types + identity fallback).
  (defn __rt_any_eq ((a Any) (b Any)) Bool
    (try (let ((va (expect String a))) (try (string=? va (expect String b)) (catch (_ Any) false)))
      (catch (_ Any)
        (try (let ((va (expect I64 a))) (try (= va (expect I64 b)) (catch (_ Any) false)))
          (catch (_ Any)
            (try (let ((va (expect Bool a))) (try (= va (expect Bool b)) (catch (_ Any) false)))
              (catch (_ Any)
                (try (let ((va (expect F64 a))) (try (= va (expect F64 b)) (catch (_ Any) false)))
                  (catch (_ Any)
                    (try (let ((va (expect U64 a))) (try (= va (expect U64 b)) (catch (_ Any) false)))
                      (catch (_ Any)
                        (try (let ((va (expect Char a))) (try (= va (expect Char b)) (catch (_ Any) false)))
                          (catch (_ Any)
                            (try (let ((va (expect BigInt a))) (try (equal? va (expect BigInt b)) (catch (_ Any) false)))
                              (catch (_ Any)
                                (try (let ((va (expect I32 a))) (try (= va (expect I32 b)) (catch (_ Any) false)))
                                  (catch (_ Any)
                                    (try (let ((va (expect U32 a))) (try (= va (expect U32 b)) (catch (_ Any) false)))
                                      (catch (_ Any)
                                        (try (let ((va (expect U8 a))) (try (= va (expect U8 b)) (catch (_ Any) false)))
                                          (catch (_ Any)
                                            (try (let ((va (expect USize a))) (try (= va (expect USize b)) (catch (_ Any) false)))
                                              (catch (_ Any)
                                                (try (let ((va (expect ISize a))) (try (= va (expect ISize b)) (catch (_ Any) false)))
                                                  (catch (_ Any)
                                                    (try (let ((va (expect F32 a))) (try (= va (expect F32 b)) (catch (_ Any) false)))
                                                      (catch (_ Any)
                                                        (try (let ((va (expect I8 a))) (try (= va (expect I8 b)) (catch (_ Any) false)))
                                                          (catch (_ Any)
                                                            (try (let ((va (expect I16 a))) (try (= va (expect I16 b)) (catch (_ Any) false)))
                                                              (catch (_ Any)
                                                                (try (let ((va (expect U16 a))) (try (= va (expect U16 b)) (catch (_ Any) false)))
                                                                  (catch (_ Any)
                                                                    (try (let ((_ (expect Unit a))) (try (begin (expect Unit b) true) (catch (_ Any) false)))
                                                                      (catch (_ Any)
                                                                        (identical? a b))))))))))))))))))))))))))))))))))))
)
"#;

fn helper_for_intrinsic(op: Intrinsic, args: &[TypedExpr], res_ty: &Type, target: TargetTriple) -> Option<&'static str> {
    use Intrinsic::*;
    if target == TargetTriple::Wasm32 {
        return match op {
            StrFromBytes => match args.first().map(|a| &a.ty) {
                Some(Type::Buffer(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_buf_to_str_utf8"),
                Some(Type::Slice(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_slice_to_str"),
                Some(Type::ReadSlice(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_rslice_to_str"),
                Some(Type::FrozenBuffer(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_fbuf_to_str"),
                _ => None,
            },
            StrFromF64 => Some("__rt_f64_to_str"),
            StrParseF64 => Some("__rt_f64_parse"),
            FSin if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_sin"),
            FCos if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_cos"),
            FExp if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_exp"),
            FLog if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_log"),
            Fma if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_fma"),
            _ => None,
        };
    }
    match op {
        StrFromBool => Some("__rt_bool_to_str"),
        StrFromU64 => Some("__rt_u64_to_str"),
        StrFromI64 => Some("__rt_i64_to_str"),
        StrFromChar => Some("__rt_char_to_str"),
        StrToBytes => Some("__rt_str_to_bytes"),
        StrFromBytes => match args.first().map(|a| &a.ty) {
            Some(Type::Buffer(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_buf_to_str_utf8"),
            Some(Type::Slice(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_slice_to_str"),
            Some(Type::ReadSlice(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_rslice_to_str"),
            Some(Type::FrozenBuffer(e)) if **e == Type::Int(IntWidth::U8) => Some("__rt_fbuf_to_str"),
            _ => None,
        },
        StrSlice => Some("__rt_str_slice"),
        StrLt => Some("__rt_str_lt"),
        StrStartsWith => Some("__rt_str_starts_with"),
        StrEndsWith => Some("__rt_str_ends_with"),
        StrIndexOf => Some("__rt_str_index_of"),
        StrContains => Some("__rt_str_contains"),
        StrTrim => Some("__rt_str_trim"),
        StrCharCount => Some("__rt_str_char_count"),
        StrParseI64 => Some("__rt_str_parse_i64"),
        StrFromF64 => Some("__rt_f64_to_str"),
        StrParseF64 => Some("__rt_f64_parse"),
        FSin if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_sin"),
        FCos if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_cos"),
        FExp if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_exp"),
        FLog if *res_ty == Type::Float(FloatWidth::F64) => Some("__rt_f64_log"),
        Fma if target != TargetTriple::LinuxAarch64 && *res_ty == Type::Float(FloatWidth::F64) => {
            Some("__rt_f64_fma")
        }
        _ => None,
    }
}

fn is_f32_transcendental(op: Intrinsic, res_ty: &Type) -> bool {
    matches!(op, Intrinsic::FSin | Intrinsic::FCos | Intrinsic::FExp | Intrinsic::FLog)
        && *res_ty == Type::Float(FloatWidth::F32)
}

fn is_f32_software_fma(op: Intrinsic, res_ty: &Type, target: TargetTriple) -> bool {
    op == Intrinsic::Fma
        && target != TargetTriple::LinuxAarch64
        && *res_ty == Type::Float(FloatWidth::F32)
}

fn is_inline_lowered_intrinsic(op: Intrinsic, target: TargetTriple) -> bool {
    matches!(
        op,
        Intrinsic::CheckedAdd
            | Intrinsic::CheckedSub
            | Intrinsic::CheckedMul
    ) || (target == TargetTriple::Wasm32 && matches!(op, Intrinsic::ReduceOrdered | Intrinsic::ReduceFast))
        || (op == Intrinsic::V4F64Fma && target != TargetTriple::LinuxAarch64)
        || (target != TargetTriple::Wasm32 && matches!(op, Intrinsic::SliceCopy | Intrinsic::SliceFill))
}

fn is_array_u8_to_str(op: Intrinsic, args: &[TypedExpr]) -> bool {
    op == Intrinsic::StrFromBytes
        && matches!(args.first().map(|a| &a.ty), Some(Type::Array { elem, .. }) if **elem == Type::Int(IntWidth::U8))
}

fn scan_needed(expr: &TypedExpr, target: TargetTriple, out: &mut bool) {
    if *out {
        return;
    }
    match &expr.kind {
        TypedExprKind::Intrinsic { op, args, .. } => {
            if helper_for_intrinsic(*op, args, &expr.ty, target).is_some()
                || is_f32_transcendental(*op, &expr.ty)
                || is_f32_software_fma(*op, &expr.ty, target)
                || is_inline_lowered_intrinsic(*op, target)
                || is_array_u8_to_str(*op, args)
            {
                *out = true;
                return;
            }
            if matches!(op, Intrinsic::Print | Intrinsic::Println | Intrinsic::Eprint | Intrinsic::Eprintln)
                && args.first().is_some_and(|a| {
                    if target == TargetTriple::Wasm32 {
                        matches!(a.ty, Type::Float(FloatWidth::F64 | FloatWidth::F32))
                    } else {
                        matches!(a.ty, Type::Bool | Type::Float(FloatWidth::F64 | FloatWidth::F32) | Type::Char)
                    }
                })
            {
                *out = true;
                return;
            }
            if *op == Intrinsic::StructuralEq {
                *out = true;
                return;
            }
            if target != TargetTriple::Wasm32
                && matches!(op, Intrinsic::Eq | Intrinsic::Ne)
                && args.first().is_some_and(|a| a.ty == Type::String)
            {
                *out = true;
                return;
            }
            for a in args {
                scan_needed(a, target, out);
            }
        }
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => scan_needed(body, target, out),
        TypedExprKind::App { callee, args } => {
            scan_needed(callee, target, out);
            for a in args {
                scan_needed(a, target, out);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            scan_needed(cond, target, out);
            scan_needed(then_branch, target, out);
            scan_needed(else_branch, target, out);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            scan_needed(init, target, out);
            scan_needed(body, target, out);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, init) in bindings {
                scan_needed(init, target, out);
            }
            scan_needed(body, target, out);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                scan_needed(e, target, out);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            scan_needed(scrutinee, target, out);
            for arm in arms {
                if let Some(g) = &arm.guard {
                    scan_needed(g, target, out);
                }
                scan_needed(&arm.body, target, out);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            scan_needed(enter, target, out);
            scan_needed(body, target, out);
            scan_needed(exit, target, out);
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn find_max_bid(module: &TypedModule) -> u32 {
    let mut m = 0u32;
    for d in &module.defs {
        m = m.max(d.id.0);
        visit_expr_bids(&d.init, &mut |id| m = m.max(id.0));
    }
    m
}

fn visit_expr_bids(expr: &TypedExpr, f: &mut impl FnMut(BindingId)) {
    match &expr.kind {
        TypedExprKind::Var { id, .. } => f(*id),
        TypedExprKind::Fn { params, body, .. } => {
            for p in params {
                f(p.id);
            }
            visit_expr_bids(body, f);
        }
        TypedExprKind::App { callee, args } => {
            visit_expr_bids(callee, f);
            for a in args {
                visit_expr_bids(a, f);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            visit_expr_bids(cond, f);
            visit_expr_bids(then_branch, f);
            visit_expr_bids(else_branch, f);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            f(*id);
            visit_expr_bids(init, f);
            visit_expr_bids(body, f);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (id, _, _, init) in bindings {
                f(*id);
                visit_expr_bids(init, f);
            }
            visit_expr_bids(body, f);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                visit_expr_bids(e, f);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => visit_expr_bids(target, f),
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            visit_expr_bids(target, f);
            visit_expr_bids(value, f);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            visit_expr_bids(scrutinee, f);
            for arm in arms {
                visit_pat_bids(&arm.pattern, f);
                if let Some(g) = &arm.guard {
                    visit_expr_bids(g, f);
                }
                visit_expr_bids(&arm.body, f);
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            f(*err_id);
            visit_expr_bids(body, f);
            visit_expr_bids(handler, f);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            visit_expr_bids(enter, f);
            visit_expr_bids(body, f);
            visit_expr_bids(exit, f);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            f(*buf_id);
            visit_expr_bids(len, f);
            visit_expr_bids(body, f);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            f(*scope_id);
            visit_expr_bids(body, f);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            for (id, _) in syntax_params {
                f(*id);
            }
            f(env_param.0);
            visit_expr_bids(body, f);
        }
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn visit_pat_bids(pat: &TypedPattern, f: &mut impl FnMut(BindingId)) {
    match pat {
        TypedPattern::Bind(id) => f(*id),
        TypedPattern::Variant { fields, .. } => {
            for p in fields {
                visit_pat_bids(p, f);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, p) in fields {
                visit_pat_bids(p, f);
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

fn shift_expr_bids(expr: &mut TypedExpr, delta: u32) {
    match &mut expr.kind {
        TypedExprKind::Var { id, .. } => id.0 += delta,
        TypedExprKind::Fn { params, body, .. } => {
            for p in params {
                p.id.0 += delta;
            }
            shift_expr_bids(body, delta);
        }
        TypedExprKind::App { callee, args } => {
            shift_expr_bids(callee, delta);
            for a in args {
                shift_expr_bids(a, delta);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            shift_expr_bids(cond, delta);
            shift_expr_bids(then_branch, delta);
            shift_expr_bids(else_branch, delta);
        }
        TypedExprKind::Let { id, init, body, .. } => {
            id.0 += delta;
            shift_expr_bids(init, delta);
            shift_expr_bids(body, delta);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (id, _, _, init) in bindings {
                id.0 += delta;
                shift_expr_bids(init, delta);
            }
            shift_expr_bids(body, delta);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::Intrinsic { args: es, .. }
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                shift_expr_bids(e, delta);
            }
        }
        TypedExprKind::FieldGet { target, .. }
        | TypedExprKind::Raise(target)
        | TypedExprKind::WithDelimiter { body: target }
        | TypedExprKind::CallCC { func: target }
        | TypedExprKind::TryCast { value: target, .. }
        | TypedExprKind::Expect { value: target, .. } => shift_expr_bids(target, delta),
        TypedExprKind::FieldSet { target, value, .. }
        | TypedExprKind::Operate { operative: target, env: value, .. } => {
            shift_expr_bids(target, delta);
            shift_expr_bids(value, delta);
        }
        TypedExprKind::Match { scrutinee, arms } => {
            shift_expr_bids(scrutinee, delta);
            for arm in arms {
                shift_pat_bids(&mut arm.pattern, delta);
                if let Some(g) = &mut arm.guard {
                    shift_expr_bids(g, delta);
                }
                shift_expr_bids(&mut arm.body, delta);
            }
        }
        TypedExprKind::Try { body, err_id, handler, .. } => {
            err_id.0 += delta;
            shift_expr_bids(body, delta);
            shift_expr_bids(handler, delta);
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            shift_expr_bids(enter, delta);
            shift_expr_bids(body, delta);
            shift_expr_bids(exit, delta);
        }
        TypedExprKind::WithScratch { buf_id, len, body, .. } => {
            buf_id.0 += delta;
            shift_expr_bids(len, delta);
            shift_expr_bids(body, delta);
        }
        TypedExprKind::WithTaskScope { scope_id, body, .. } => {
            scope_id.0 += delta;
            shift_expr_bids(body, delta);
        }
        TypedExprKind::Vau { syntax_params, env_param, body, .. } => {
            for (id, _) in syntax_params {
                id.0 += delta;
            }
            env_param.0.0 += delta;
            shift_expr_bids(body, delta);
        }
        TypedExprKind::Lit(_) | TypedExprKind::CaptureEnv { .. } => {}
    }
}

fn shift_pat_bids(pat: &mut TypedPattern, delta: u32) {
    match pat {
        TypedPattern::Bind(id) => id.0 += delta,
        TypedPattern::Variant { fields, .. } => {
            for p in fields {
                shift_pat_bids(p, delta);
            }
        }
        TypedPattern::Record(fields) => {
            for (_, p) in fields {
                shift_pat_bids(p, delta);
            }
        }
        TypedPattern::Wildcard | TypedPattern::Literal(_) => {}
    }
}

struct HelperInfo {
    id: BindingId,
    sym: SymbolId,
    ty: Type,
}

#[derive(Default)]
struct EqGenCtx {
    memo: HashMap<Type, (BindingId, SymbolId)>,
    defs: Vec<TypedDef>,
}

fn rewrite_expr(
    expr: &mut TypedExpr,
    helpers: &HashMap<&'static str, HelperInfo>,
    used: &mut HashSet<BindingId>,
    type_defs: &[TypeDef],
    target: TargetTriple,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
    eq_ctx: &mut EqGenCtx,
) {
    let span = expr.span;
    let origin = expr.origin;
    match &mut expr.kind {
        TypedExprKind::Intrinsic { op, args, .. } => {
            for a in args.iter_mut() {
                rewrite_expr(a, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            }
            if *op == Intrinsic::StructuralEq && args.len() == 2 {
                let ty = args[0].ty.clone();
                if ty == Type::BigInt {
                    return;
                }
                if ty == Type::String {
                    *op = Intrinsic::StrEq;
                    return;
                }
                let mut taken = std::mem::take(args);
                let b = taken.pop().unwrap();
                let a = taken.pop().unwrap();
                *expr = lower_structural_eq(a, b, &ty, type_defs, helpers, used, eq_ctx, syms, next_bid, span, origin);
                return;
            }
            if target != TargetTriple::Wasm32
                && *op == Intrinsic::Eq
                && args.len() == 2
                && args[0].ty == Type::String
            {
                *op = Intrinsic::StrEq;
                return;
            }
            if target != TargetTriple::Wasm32
                && *op == Intrinsic::Ne
                && args.len() == 2
                && args[0].ty == Type::String
            {
                let taken = std::mem::take(args);
                let eq_expr = TypedExpr {
                    kind: TypedExprKind::Intrinsic { op: Intrinsic::StrEq, args: taken, type_args: Vec::new() },
                    ty: Type::Bool,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                expr.kind = TypedExprKind::Intrinsic {
                    op: Intrinsic::BoolNot,
                    args: vec![eq_expr],
                    type_args: Vec::new(),
                };
                return;
            }
            if is_array_u8_to_str(*op, args) && args.len() == 1 {
                let Type::Array { len, .. } = args[0].ty else { return; };
                let arr_expr = std::mem::replace(
                    &mut args[0],
                    TypedExpr {
                        kind: TypedExprKind::Lit(flisp_ir::TypedLiteral::Unit),
                        ty: Type::Unit,
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    },
                );
                let arr_id = BindingId(*next_bid);
                *next_bid += 1;
                let buf_id = BindingId(*next_bid);
                *next_bid += 1;
                let loop_id = BindingId(*next_bid);
                *next_bid += 1;
                let idx_id = BindingId(*next_bid);
                *next_bid += 1;
                let arr_sym = syms.intern("__arr_bytes");
                let buf_sym = syms.intern("__arr_buf");
                let loop_sym = syms.intern("__arr_copy");
                let idx_sym = syms.intern("__arr_i");
                let arr_ty = arr_expr.ty.clone();
                let buf_ty = Type::Buffer(Box::new(Type::Int(IntWidth::U8)));
                let usize_ty = Type::Int(IntWidth::USize);
                let loop_ty = Type::Fn {
                    params: vec![usize_ty.clone()],
                    arity: flisp_ir::FnArity::default(),
                    rest: None,
                    ret: Box::new(Type::String),
                    effects: flisp_common::EffectRow::concrete(EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE)),
                };
                let lit_usize = |v: u64| TypedExpr {
                    kind: TypedExprKind::Lit(flisp_ir::TypedLiteral::UInt(v, IntWidth::USize)),
                    ty: usize_ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let var = |id: BindingId, name: SymbolId, ty: Type| TypedExpr {
                    kind: TypedExprKind::Var { id, name, type_args: Vec::new() },
                    ty,
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let make_buf = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::BufNewZeroed,
                        args: vec![lit_usize(len as u64)],
                        type_args: vec![Type::Int(IntWidth::U8)],
                    },
                    ty: buf_ty.clone(),
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let done_str = if let Some(h) = helpers.get("__rt_buf_to_str_utf8") {
                    used.insert(h.id);
                    TypedExpr {
                        kind: TypedExprKind::App {
                            callee: Box::new(var(h.id, h.sym, h.ty.clone())),
                            args: vec![var(buf_id, buf_sym, buf_ty.clone())],
                        },
                        ty: Type::String,
                        effects: EffectSet::ALLOC.union(EffectSet::READ).union(EffectSet::RAISE),
                        is_tail: true,
                        span,
                        origin,
                    }
                } else {
                    TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::StrFromBytes,
                            args: vec![var(buf_id, buf_sym, buf_ty.clone())],
                            type_args: Vec::new(),
                        },
                        ty: Type::String,
                        effects: EffectSet::ALLOC.union(EffectSet::RAISE),
                        is_tail: true,
                        span,
                        origin,
                    }
                };
                let elem_get = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::ArrayRef,
                        args: vec![var(arr_id, arr_sym, arr_ty.clone()), var(idx_id, idx_sym, usize_ty.clone())],
                        type_args: Vec::new(),
                    },
                    ty: Type::Int(IntWidth::U8),
                    effects: EffectSet::READ.union(EffectSet::RAISE),
                    is_tail: false,
                    span,
                    origin,
                };
                let buf_set = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::BufSet,
                        args: vec![var(buf_id, buf_sym, buf_ty.clone()), var(idx_id, idx_sym, usize_ty.clone()), elem_get],
                        type_args: Vec::new(),
                    },
                    ty: Type::Unit,
                    effects: EffectSet::WRITE.union(EffectSet::RAISE),
                    is_tail: false,
                    span,
                    origin,
                };
                let next_i = TypedExpr {
                    kind: TypedExprKind::Intrinsic {
                        op: Intrinsic::IntAdd,
                        args: vec![var(idx_id, idx_sym, usize_ty.clone()), lit_usize(1)],
                        type_args: Vec::new(),
                    },
                    ty: usize_ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                let rec_call = TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(var(loop_id, loop_sym, loop_ty.clone())),
                        args: vec![next_i],
                    },
                    ty: Type::String,
                    effects: EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE),
                    is_tail: true,
                    span,
                    origin,
                };
                let loop_fn = TypedExpr {
                    kind: TypedExprKind::Fn {
                        params: vec![flisp_ir::TypedParam { id: idx_id, name: idx_sym, ty: usize_ty.clone(), span }],
                        ret_ty: Type::String,
                        effect_row: flisp_common::EffectRow::concrete(EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE)),
                        body: Box::new(TypedExpr {
                            kind: TypedExprKind::If {
                                cond: Box::new(TypedExpr {
                                    kind: TypedExprKind::Intrinsic {
                                        op: Intrinsic::Eq,
                                        args: vec![var(idx_id, idx_sym, usize_ty.clone()), lit_usize(len as u64)],
                                        type_args: Vec::new(),
                                    },
                                    ty: Type::Bool,
                                    effects: EffectSet::PURE,
                                    is_tail: false,
                                    span,
                                    origin,
                                }),
                                then_branch: Box::new(done_str),
                                else_branch: Box::new(TypedExpr {
                                    kind: TypedExprKind::Begin(vec![buf_set, rec_call]),
                                    ty: Type::String,
                                    effects: EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE),
                                    is_tail: true,
                                    span,
                                    origin,
                                }),
                            },
                            ty: Type::String,
                            effects: EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE),
                            is_tail: true,
                            span,
                            origin,
                        }),
                    },
                    ty: loop_ty.clone(),
                    effects: EffectSet::ALLOC,
                    is_tail: false,
                    span,
                    origin,
                };
                let start_call = TypedExpr {
                    kind: TypedExprKind::App {
                        callee: Box::new(var(loop_id, loop_sym, loop_ty.clone())),
                        args: vec![lit_usize(0)],
                    },
                    ty: Type::String,
                    effects: EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE),
                    is_tail: expr.is_tail,
                    span,
                    origin,
                };
                let letrec_e = TypedExpr {
                    kind: TypedExprKind::LetRec {
                        bindings: vec![(loop_id, loop_sym, loop_ty, loop_fn)],
                        body: Box::new(start_call),
                    },
                    ty: Type::String,
                    effects: EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE),
                    is_tail: expr.is_tail,
                    span,
                    origin,
                };
                let let_buf = TypedExpr {
                    kind: TypedExprKind::Let {
                        id: buf_id,
                        name: buf_sym,
                        generic_params: 0..0,
                        init: Box::new(make_buf),
                        body: Box::new(letrec_e),
                    },
                    ty: Type::String,
                    effects: EffectSet::ALLOC.union(EffectSet::WRITE).union(EffectSet::READ).union(EffectSet::RAISE),
                    is_tail: expr.is_tail,
                    span,
                    origin,
                };
                expr.kind = TypedExprKind::Let {
                    id: arr_id,
                    name: arr_sym,
                    generic_params: 0..0,
                    init: Box::new(arr_expr),
                    body: Box::new(let_buf),
                };
                return;
            }
            if matches!(op, Intrinsic::Print | Intrinsic::Println | Intrinsic::Eprint | Intrinsic::Eprintln)
                && args.len() == 1
            {
                let conv = match &args[0].ty {
                    Type::Bool if target != TargetTriple::Wasm32 => Some(("__rt_bool_to_str", false)),
                    Type::Float(FloatWidth::F64) => Some(("__rt_f64_to_str", false)),
                    Type::Float(FloatWidth::F32) => Some(("__rt_f32_to_str", false)),
                    Type::Char if target != TargetTriple::Wasm32 => Some(("__rt_char_to_str", false)),
                    _ => None,
                };
                if let Some((hname, cast_f64)) = conv && let Some(h) = helpers.get(hname) {
                    used.insert(h.id);
                    let mut arg0 = std::mem::replace(
                        &mut args[0],
                        TypedExpr {
                            kind: TypedExprKind::Lit(flisp_ir::TypedLiteral::Unit),
                            ty: Type::Unit,
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span,
                            origin,
                        },
                    );
                    if cast_f64 {
                        arg0 = TypedExpr {
                            kind: TypedExprKind::Intrinsic {
                                op: Intrinsic::FloatCast,
                                args: vec![arg0],
                                type_args: vec![Type::Float(FloatWidth::F64)],
                            },
                            ty: Type::Float(FloatWidth::F64),
                            effects: EffectSet::PURE,
                            is_tail: false,
                            span,
                            origin,
                        };
                    }
                    let callee = TypedExpr {
                        kind: TypedExprKind::Var { id: h.id, name: h.sym, type_args: Vec::new() },
                        ty: h.ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    args[0] = TypedExpr {
                        kind: TypedExprKind::App { callee: Box::new(callee), args: vec![arg0] },
                        ty: Type::String,
                        effects: EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::ALLOC).union(EffectSet::RAISE),
                        is_tail: false,
                        span,
                        origin,
                    };
                    return;
                }
            }
            if is_f32_transcendental(*op, &expr.ty) && args.len() == 1 {
                let hname = match *op {
                    Intrinsic::FSin => "__rt_f64_sin",
                    Intrinsic::FCos => "__rt_f64_cos",
                    Intrinsic::FExp => "__rt_f64_exp",
                    Intrinsic::FLog => "__rt_f64_log",
                    _ => unreachable!(),
                };
                if let Some(h) = helpers.get(hname) {
                    used.insert(h.id);
                    let arg0 = std::mem::take(args).into_iter().next().unwrap();
                    let widened = TypedExpr {
                        kind: TypedExprKind::Intrinsic {
                            op: Intrinsic::FloatCast,
                            args: vec![arg0],
                            type_args: vec![Type::Float(FloatWidth::F64)],
                        },
                        ty: Type::Float(FloatWidth::F64),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let callee = TypedExpr {
                        kind: TypedExprKind::Var { id: h.id, name: h.sym, type_args: Vec::new() },
                        ty: h.ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    let call_f64 = TypedExpr {
                        kind: TypedExprKind::App { callee: Box::new(callee), args: vec![widened] },
                        ty: Type::Float(FloatWidth::F64),
                        effects: expr.effects,
                        is_tail: false,
                        span,
                        origin,
                    };
                    expr.kind = TypedExprKind::Intrinsic {
                        op: Intrinsic::FloatCast,
                        args: vec![call_f64],
                        type_args: vec![Type::Float(FloatWidth::F32)],
                    };
                    return;
                }
            }
            if is_f32_software_fma(*op, &expr.ty, target) && args.len() == 3 {
                if let Some(h) = helpers.get("__rt_f32_fma") {
                    used.insert(h.id);
                    let taken = std::mem::take(args);
                    let callee = TypedExpr {
                        kind: TypedExprKind::Var { id: h.id, name: h.sym, type_args: Vec::new() },
                        ty: h.ty.clone(),
                        effects: EffectSet::PURE,
                        is_tail: false,
                        span,
                        origin,
                    };
                    expr.kind = TypedExprKind::App { callee: Box::new(callee), args: taken };
                    return;
                }
            }
            if matches!(*op, Intrinsic::CheckedAdd | Intrinsic::CheckedSub | Intrinsic::CheckedMul)
                && args.len() == 2
                && let Type::Int(w) = args[0].ty
                && let Type::Named { def: opt_tid, .. } = &expr.ty
                && let TypeDefKind::Sum(sum) = type_defs[opt_tid.0 as usize].kind.effective()
            {
                let none_tag = sum.variants.iter().find(|v| v.fields.is_empty()).map(|v| v.tag).unwrap_or(0);
                let some_tag = sum.variants.iter().find(|v| v.fields.len() == 1).map(|v| v.tag).unwrap_or(1);
                let op_val = *op;
                let opt_tid = *opt_tid;
                let opt_ty = expr.ty.clone();
                let mut taken = std::mem::take(args);
                let b_expr = taken.pop().unwrap();
                let a_expr = taken.pop().unwrap();
                *expr = lower_checked_arith(
                    op_val, w, a_expr, b_expr, opt_tid, none_tag, some_tag, opt_ty, expr.is_tail,
                    span, origin, syms, next_bid,
                );
                return;
            }
            if target != TargetTriple::Wasm32 && *op == Intrinsic::SliceFill && args.len() == 2 {
                let mut taken = std::mem::take(args);
                let val_expr = taken.pop().unwrap();
                let dst_expr = taken.pop().unwrap();
                *expr = lower_slice_fill(dst_expr, val_expr, expr.is_tail, span, origin, syms, next_bid);
                return;
            }
            if target != TargetTriple::Wasm32 && *op == Intrinsic::SliceCopy && args.len() == 2 {
                let mut taken = std::mem::take(args);
                let src_expr = taken.pop().unwrap();
                let dst_expr = taken.pop().unwrap();
                *expr = lower_slice_copy(dst_expr, src_expr, expr.is_tail, span, origin, syms, next_bid);
                return;
            }
            if target == TargetTriple::Wasm32 && matches!(*op, Intrinsic::ReduceOrdered | Intrinsic::ReduceFast) {
                let taken = std::mem::take(args);
                let res_ty = expr.ty.clone();
                *expr = lower_reduce(taken, res_ty, expr.is_tail, span, origin, syms, next_bid);
                return;
            }
            if *op == Intrinsic::V4F64Fma && target != TargetTriple::LinuxAarch64 {
                let taken = std::mem::take(args);
                let res_ty = expr.ty.clone();
                *expr = lower_v4_f64_fma(
                    taken, res_ty, expr.is_tail, span, origin, helpers, used, syms, next_bid,
                );
                return;
            }
            if let Some(hname) = helper_for_intrinsic(*op, args, &expr.ty, target)
                && let Some(h) = helpers.get(hname)
            {
                used.insert(h.id);
                let taken_args = std::mem::take(args);
                let callee = TypedExpr {
                    kind: TypedExprKind::Var { id: h.id, name: h.sym, type_args: Vec::new() },
                    ty: h.ty.clone(),
                    effects: EffectSet::PURE,
                    is_tail: false,
                    span,
                    origin,
                };
                expr.kind = TypedExprKind::App { callee: Box::new(callee), args: taken_args };
            }
        }
        TypedExprKind::Fn { body, .. }
        | TypedExprKind::FieldGet { target: body, .. }
        | TypedExprKind::Raise(body)
        | TypedExprKind::WithDelimiter { body }
        | TypedExprKind::CallCC { func: body }
        | TypedExprKind::WithTaskScope { body, .. }
        | TypedExprKind::Vau { body, .. }
        | TypedExprKind::TryCast { value: body, .. }
        | TypedExprKind::Expect { value: body, .. } => rewrite_expr(body, helpers, used, type_defs, target, syms, next_bid, eq_ctx),
        TypedExprKind::App { callee, args } => {
            rewrite_expr(callee, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            for a in args {
                rewrite_expr(a, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            }
        }
        TypedExprKind::If { cond, then_branch, else_branch } => {
            rewrite_expr(cond, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            rewrite_expr(then_branch, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            rewrite_expr(else_branch, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
        }
        TypedExprKind::Let { init, body, .. }
        | TypedExprKind::FieldSet { target: init, value: body, .. }
        | TypedExprKind::Try { body: init, handler: body, .. }
        | TypedExprKind::WithScratch { len: init, body, .. }
        | TypedExprKind::Operate { operative: init, env: body, .. } => {
            rewrite_expr(init, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            rewrite_expr(body, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
        }
        TypedExprKind::LetRec { bindings, body } => {
            for (_, _, _, init) in bindings {
                rewrite_expr(init, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            }
            rewrite_expr(body, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
        }
        TypedExprKind::Begin(es)
        | TypedExprKind::MakeRecord { fields: es, .. }
        | TypedExprKind::MakeVariant { fields: es, .. } => {
            for e in es {
                rewrite_expr(e, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            }
        }
        TypedExprKind::Match { scrutinee, arms } => {
            rewrite_expr(scrutinee, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            for arm in arms {
                if let Some(g) = &mut arm.guard {
                    rewrite_expr(g, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
                }
                rewrite_expr(&mut arm.body, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            }
        }
        TypedExprKind::WithExtent { enter, body, exit, .. } => {
            rewrite_expr(enter, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            rewrite_expr(body, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
            rewrite_expr(exit, helpers, used, type_defs, target, syms, next_bid, eq_ctx);
        }
        TypedExprKind::Lit(_) | TypedExprKind::Var { .. } | TypedExprKind::CaptureEnv { .. } => {}
    }
}

/// Splice pure-Flisp standalone runtime helpers into `typed` when needed (across all 4 targets).
pub fn lower_standalone_native_intrinsics(
    typed: &mut TypedModule,
    syms: &mut SymbolInterner,
    target: TargetTriple,
    external_declarations: &[flisp_ir::ImportDeclaration],
) -> Result<(), String> {
    let mut needed = false;
    for def in &typed.defs {
        scan_needed(&def.init, target, &mut needed);
        if needed {
            break;
        }
    }
    if !needed {
        return Ok(());
    }

    let mut sources = SourceMap::new();
    let mut origins = OriginTable::new();
    let mut diags = DiagnosticBag::new();
    let expanded = load_and_expand_graph(
        "__flisp_std_rt",
        None,
        STD_RT_SOURCE,
        &[],
        ExpandConfig { target, ..ExpandConfig::default() },
        &mut sources,
        syms,
        &mut origins,
        &mut diags,
    );
    if diags.has_errors() {
        return Err(format!(
            "internal error expanding standalone stdlib runtime:\n{}",
            diags.render_all(&sources, Some(&origins), Some(syms))
        ));
    }
    let mut rt_typed = TypeChecker::new().check_module(&expanded.module, syms, &mut diags).module;
    if !diags.has_errors() {
        monomorphize_module(&mut rt_typed, syms, &mut diags);
    }
    if diags.has_errors() {
        return Err(format!(
            "internal error typechecking standalone stdlib runtime:\n{}",
            diags.render_all(&sources, Some(&origins), Some(syms))
        ));
    }

    let mut max_bid = find_max_bid(typed);
    for decl in external_declarations {
        max_bid = max_bid.max(decl.id.0);
    }
    let delta = max_bid + 1;
    let mut helpers = HashMap::new();
    let mut rt_defs: Vec<TypedDef> = Vec::with_capacity(rt_typed.defs.len());
    let static_names: &[&'static str] = &[
        "__rt_bool_to_str", "__rt_u64_to_str", "__rt_i64_to_str", "__rt_char_to_str",
        "__rt_str_to_bytes", "__rt_buf_to_str_utf8", "__rt_slice_to_str", "__rt_rslice_to_str", "__rt_fbuf_to_str",
        "__rt_str_slice", "__rt_str_lt", "__rt_str_starts_with", "__rt_str_ends_with",
        "__rt_str_index_of", "__rt_str_contains", "__rt_str_trim", "__rt_str_char_count",
        "__rt_str_parse_i64", "__rt_f64_to_str", "__rt_f32_to_str", "__rt_f64_parse",
        "__rt_f64_sin", "__rt_f64_cos", "__rt_f64_exp", "__rt_f64_log", "__rt_f64_fma", "__rt_f32_fma",
        "__rt_any_eq",
    ];
    let mut max_after_rt = delta;
    for mut def in rt_typed.defs {
        def.id.0 += delta;
        shift_expr_bids(&mut def.init, delta);
        max_after_rt = max_after_rt.max(def.id.0);
        visit_expr_bids(&def.init, &mut |id| max_after_rt = max_after_rt.max(id.0));
        let name_str = syms.resolve(def.name);
        if let Some(&sname) = static_names.iter().find(|&&s| s == name_str) {
            helpers.insert(sname, HelperInfo { id: def.id, sym: def.name, ty: def.ty.clone() });
        }
        rt_defs.push(def);
    }
    let mut next_bid = max_after_rt + 1;

    let mut used = HashSet::new();
    let mut eq_ctx = EqGenCtx::default();
    let type_defs_ref = &typed.type_defs;
    for def in &mut typed.defs {
        rewrite_expr(&mut def.init, &helpers, &mut used, type_defs_ref, target, syms, &mut next_bid, &mut eq_ctx);
    }
    // Keep only helpers transitively referenced by `used` so dead code never inflates binaries!
    let def_by_id: HashMap<BindingId, usize> = rt_defs.iter().enumerate().map(|(i, d)| (d.id, i)).collect();
    let mut worklist: Vec<BindingId> = used.iter().copied().collect();
    while let Some(bid) = worklist.pop() {
        if let Some(&idx) = def_by_id.get(&bid) {
            visit_expr_bids(&rt_defs[idx].init, &mut |dep| {
                if def_by_id.contains_key(&dep) && used.insert(dep) {
                    worklist.push(dep);
                }
            });
        }
    }
    let kept: Vec<TypedDef> = rt_defs.into_iter().filter(|d| used.contains(&d.id)).collect();
    let orig = std::mem::take(&mut typed.defs);
    typed.defs = kept;
    typed.defs.extend(eq_ctx.defs);
    typed.defs.extend(orig);
    Ok(())
}

fn subst_ty_params(ty: &Type, args: &[Type]) -> Type {
    if args.is_empty() {
        return ty.clone();
    }
    match ty {
        Type::GenericParam(i) => args.get(*i as usize).cloned().unwrap_or_else(|| ty.clone()),
        Type::Buffer(e) => Type::Buffer(Box::new(subst_ty_params(e, args))),
        Type::FrozenBuffer(e) => Type::FrozenBuffer(Box::new(subst_ty_params(e, args))),
        Type::Slice(e) => Type::Slice(Box::new(subst_ty_params(e, args))),
        Type::ReadSlice(e) => Type::ReadSlice(Box::new(subst_ty_params(e, args))),
        Type::ScratchSlice { elem, region } => Type::ScratchSlice {
            elem: Box::new(subst_ty_params(elem, args)),
            region: *region,
        },
        Type::Array { elem, len } => Type::Array { elem: Box::new(subst_ty_params(elem, args)), len: *len },
        Type::Cell(e) => Type::Cell(Box::new(subst_ty_params(e, args))),
        Type::Channel(e) => Type::Channel(Box::new(subst_ty_params(e, args))),
        Type::Task(e) => Type::Task(Box::new(subst_ty_params(e, args))),
        Type::Continuation(e) => Type::Continuation(Box::new(subst_ty_params(e, args))),
        Type::Fn { params, arity, rest, ret, effects } => Type::Fn {
            params: params.iter().map(|p| subst_ty_params(p, args)).collect(),
            arity: arity.clone(),
            rest: rest.as_ref().map(|r| Box::new(subst_ty_params(r, args))),
            ret: Box::new(subst_ty_params(ret, args)),
            effects: effects.clone(),
        },
        Type::Named { def, args: nargs } => Type::Named {
            def: *def,
            args: nargs.iter().map(|a| subst_ty_params(a, args)).collect(),
        },
        _ => ty.clone(),
    }
}

fn type_may_contain_any_or_float(ty: &Type, type_defs: &[TypeDef], seen: &mut HashSet<TypeId>, want_float: bool) -> bool {
    match ty {
        Type::Any => true,
        Type::Float(_) => want_float,
        Type::Buffer(e)
        | Type::FrozenBuffer(e)
        | Type::Slice(e)
        | Type::ReadSlice(e)
        | Type::Array { elem: e, .. }
        | Type::ScratchSlice { elem: e, .. } => type_may_contain_any_or_float(e, type_defs, seen, want_float),
        Type::Named { def, args } => {
            if args.iter().any(|a| type_may_contain_any_or_float(a, type_defs, seen, want_float)) {
                return true;
            }
            if !seen.insert(*def) {
                return false;
            }
            let Some(td) = type_defs.iter().find(|d| d.id == *def) else {
                return false;
            };
            match td.kind.effective() {
                TypeDefKind::Record(rec) => rec
                    .fields
                    .iter()
                    .any(|f| type_may_contain_any_or_float(&subst_ty_params(&f.ty, args), type_defs, seen, want_float)),
                TypeDefKind::Sum(sum) => sum.variants.iter().any(|v| {
                    v.fields
                        .iter()
                        .any(|f| type_may_contain_any_or_float(&subst_ty_params(f, args), type_defs, seen, want_float))
                }),
                TypeDefKind::Opaque { .. } => false,
            }
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_structural_eq(
    a: TypedExpr,
    b: TypedExpr,
    ty: &Type,
    type_defs: &[TypeDef],
    helpers: &HashMap<&'static str, HelperInfo>,
    used: &mut HashSet<BindingId>,
    eq_ctx: &mut EqGenCtx,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
) -> TypedExpr {
    let bool_lit = |v: bool| mk_expr(TypedExprKind::Lit(TypedLiteral::Bool(v)), Type::Bool, EffectSet::PURE, false, span, origin);
    match ty {
        Type::Unit => mk_expr(TypedExprKind::Begin(vec![a, b, bool_lit(true)]), Type::Bool, EffectSet::PURE, false, span, origin),
        Type::Bool | Type::Char | Type::Int(_) | Type::Float(_) | Type::Symbol => mk_expr(
            TypedExprKind::Intrinsic { op: Intrinsic::Eq, args: vec![a, b], type_args: Vec::new() },
            Type::Bool,
            EffectSet::PURE,
            false,
            span,
            origin,
        ),
        Type::String => mk_expr(
            TypedExprKind::Intrinsic { op: Intrinsic::StrEq, args: vec![a, b], type_args: Vec::new() },
            Type::Bool,
            EffectSet::PURE,
            false,
            span,
            origin,
        ),
        Type::BigInt => mk_expr(
            TypedExprKind::Intrinsic { op: Intrinsic::StructuralEq, args: vec![a, b], type_args: Vec::new() },
            Type::Bool,
            EffectSet::PURE,
            false,
            span,
            origin,
        ),
        Type::Any => {
            if let Some(h) = helpers.get("__rt_any_eq") {
                used.insert(h.id);
                let callee = mk_expr(
                    TypedExprKind::Var { id: h.id, name: h.sym, type_args: Vec::new() },
                    h.ty.clone(),
                    EffectSet::PURE,
                    false,
                    span,
                    origin,
                );
                mk_expr(
                    TypedExprKind::App { callee: Box::new(callee), args: vec![a, b] },
                    Type::Bool,
                    EffectSet::READ.union(EffectSet::ALLOC),
                    false,
                    span,
                    origin,
                )
            } else {
                mk_expr(
                    TypedExprKind::Intrinsic { op: Intrinsic::Identical, args: vec![a, b], type_args: Vec::new() },
                    Type::Bool,
                    EffectSet::PURE,
                    false,
                    span,
                    origin,
                )
            }
        }
        Type::Buffer(_)
        | Type::Slice(_)
        | Type::ReadSlice(_)
        | Type::FrozenBuffer(_)
        | Type::Array { .. }
        | Type::Named { .. } => {
            let (fn_id, fn_sym) = ensure_eq_helper(ty, type_defs, helpers, used, eq_ctx, syms, next_bid, span, origin);
            let eq_eff = if type_may_contain_any_or_float(ty, type_defs, &mut HashSet::new(), false) {
                EffectSet::READ.union(EffectSet::ALLOC)
            } else {
                EffectSet::READ
            };
            let fn_ty = Type::Fn {
                params: vec![ty.clone(), ty.clone()],
                arity: flisp_ir::FnArity::default(),
                rest: None,
                ret: Box::new(Type::Bool),
                effects: flisp_common::EffectRow::concrete(eq_eff),
            };
            let callee = mk_expr(
                TypedExprKind::Var { id: fn_id, name: fn_sym, type_args: Vec::new() },
                fn_ty,
                EffectSet::PURE,
                false,
                span,
                origin,
            );
            mk_expr(
                TypedExprKind::App { callee: Box::new(callee), args: vec![a, b] },
                Type::Bool,
                eq_eff,
                false,
                span,
                origin,
            )
        }
        _ => mk_expr(
            TypedExprKind::Intrinsic { op: Intrinsic::Identical, args: vec![a, b], type_args: Vec::new() },
            Type::Bool,
            EffectSet::PURE,
            false,
            span,
            origin,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn ensure_eq_helper(
    ty: &Type,
    type_defs: &[TypeDef],
    helpers: &HashMap<&'static str, HelperInfo>,
    used: &mut HashSet<BindingId>,
    eq_ctx: &mut EqGenCtx,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
) -> (BindingId, SymbolId) {
    if let Some(&existing) = eq_ctx.memo.get(ty) {
        return existing;
    }
    let fn_id = fresh_id(next_bid);
    let fn_sym = syms.intern(&format!("__rt_eq_{}", eq_ctx.memo.len()));
    eq_ctx.memo.insert(ty.clone(), (fn_id, fn_sym));

    let eq_eff = if type_may_contain_any_or_float(ty, type_defs, &mut HashSet::new(), false) {
        EffectSet::READ.union(EffectSet::ALLOC)
    } else {
        EffectSet::READ
    };
    let pa_id = fresh_id(next_bid);
    let pb_id = fresh_id(next_bid);
    let pa_sym = syms.intern("a");
    let pb_sym = syms.intern("b");
    let va = || mk_expr(TypedExprKind::Var { id: pa_id, name: pa_sym, type_args: Vec::new() }, ty.clone(), EffectSet::PURE, false, span, origin);
    let vb = || mk_expr(TypedExprKind::Var { id: pb_id, name: pb_sym, type_args: Vec::new() }, ty.clone(), EffectSet::PURE, false, span, origin);
    let bool_lit = |v: bool| mk_expr(TypedExprKind::Lit(TypedLiteral::Bool(v)), Type::Bool, EffectSet::PURE, false, span, origin);
    let and_chain = |mut checks: Vec<TypedExpr>| -> TypedExpr {
        let mut acc = bool_lit(true);
        while let Some(c) = checks.pop() {
            acc = mk_expr(
                TypedExprKind::If {
                    cond: Box::new(c),
                    then_branch: Box::new(acc),
                    else_branch: Box::new(bool_lit(false)),
                },
                Type::Bool,
                eq_eff,
                false,
                span,
                origin,
            );
        }
        acc
    };

    let body = match ty {
        Type::Buffer(elem)
        | Type::Slice(elem)
        | Type::ReadSlice(elem)
        | Type::FrozenBuffer(elem)
        | Type::Array { elem, .. } => {
            let (len_op, get_op, fixed_len) = match ty {
                Type::Buffer(_) => (Intrinsic::BufLen, Intrinsic::BufRef, None),
                Type::Slice(_) | Type::ReadSlice(_) => (Intrinsic::SliceLen, Intrinsic::SliceRef, None),
                Type::FrozenBuffer(_) => (Intrinsic::FrozenLen, Intrinsic::FrozenRef, None),
                Type::Array { len, .. } => (Intrinsic::BufLen, Intrinsic::ArrayRef, Some(*len as u64)),
                _ => unreachable!(),
            };
            let usize_ty = Type::Int(IntWidth::USize);
            let len_a = match fixed_len {
                Some(n) => usize_lit(n, span, origin),
                None => mk_expr(TypedExprKind::Intrinsic { op: len_op, args: vec![va()], type_args: Vec::new() }, usize_ty.clone(), EffectSet::READ, false, span, origin),
            };
            let len_b = match fixed_len {
                Some(n) => usize_lit(n, span, origin),
                None => mk_expr(TypedExprKind::Intrinsic { op: len_op, args: vec![vb()], type_args: Vec::new() }, usize_ty.clone(), EffectSet::READ, false, span, origin),
            };
            let n_id = fresh_id(next_bid);
            let n_sym = syms.intern("n");
            let loop_id = fresh_id(next_bid);
            let loop_sym = syms.intern("lp");
            let i_id = fresh_id(next_bid);
            let i_sym = syms.intern("i");
            let loop_ty = Type::Fn {
                params: vec![usize_ty.clone()],
                arity: flisp_ir::FnArity::default(),
                rest: None,
                ret: Box::new(Type::Bool),
                effects: flisp_common::EffectRow::concrete(eq_eff),
            };
            let vn = || mk_expr(TypedExprKind::Var { id: n_id, name: n_sym, type_args: Vec::new() }, usize_ty.clone(), EffectSet::PURE, false, span, origin);
            let vi = || mk_expr(TypedExprKind::Var { id: i_id, name: i_sym, type_args: Vec::new() }, usize_ty.clone(), EffectSet::PURE, false, span, origin);
            let ga = mk_expr(TypedExprKind::Intrinsic { op: get_op, args: vec![va(), vi()], type_args: Vec::new() }, (**elem).clone(), EffectSet::READ, false, span, origin);
            let gb = mk_expr(TypedExprKind::Intrinsic { op: get_op, args: vec![vb(), vi()], type_args: Vec::new() }, (**elem).clone(), EffectSet::READ, false, span, origin);
            let elem_eq = lower_structural_eq(ga, gb, elem, type_defs, helpers, used, eq_ctx, syms, next_bid, span, origin);
            let next_i = mk_expr(TypedExprKind::Intrinsic { op: Intrinsic::IntAdd, args: vec![vi(), usize_lit(1, span, origin)], type_args: Vec::new() }, usize_ty.clone(), EffectSet::PURE, false, span, origin);
            let rec_call = mk_expr(
                TypedExprKind::App {
                    callee: Box::new(mk_expr(TypedExprKind::Var { id: loop_id, name: loop_sym, type_args: Vec::new() }, loop_ty.clone(), EffectSet::PURE, false, span, origin)),
                    args: vec![next_i],
                },
                Type::Bool,
                eq_eff,
                true,
                span,
                origin,
            );
            let step = mk_expr(
                TypedExprKind::If {
                    cond: Box::new(elem_eq),
                    then_branch: Box::new(rec_call),
                    else_branch: Box::new(bool_lit(false)),
                },
                Type::Bool,
                eq_eff,
                true,
                span,
                origin,
            );
            let done_cond = mk_expr(TypedExprKind::Intrinsic { op: Intrinsic::Eq, args: vec![vi(), vn()], type_args: Vec::new() }, Type::Bool, EffectSet::PURE, false, span, origin);
            let loop_body = mk_expr(
                TypedExprKind::If {
                    cond: Box::new(done_cond),
                    then_branch: Box::new(bool_lit(true)),
                    else_branch: Box::new(step),
                },
                Type::Bool,
                eq_eff,
                true,
                span,
                origin,
            );
            let loop_fn = mk_expr(
                TypedExprKind::Fn {
                    params: vec![TypedParam { id: i_id, name: i_sym, ty: usize_ty.clone(), span }],
                    ret_ty: Type::Bool,
                    effect_row: flisp_common::EffectRow::concrete(eq_eff),
                    body: Box::new(loop_body),
                },
                loop_ty.clone(),
                EffectSet::PURE,
                false,
                span,
                origin,
            );
            let start_loop = mk_expr(
                TypedExprKind::LetRec {
                    bindings: vec![(loop_id, loop_sym, loop_ty.clone(), loop_fn)],
                    body: Box::new(mk_expr(
                        TypedExprKind::App {
                            callee: Box::new(mk_expr(TypedExprKind::Var { id: loop_id, name: loop_sym, type_args: Vec::new() }, loop_ty, EffectSet::PURE, false, span, origin)),
                            args: vec![usize_lit(0, span, origin)],
                        },
                        Type::Bool,
                        eq_eff,
                        true,
                        span,
                        origin,
                    )),
                },
                Type::Bool,
                eq_eff,
                true,
                span,
                origin,
            );
            let len_eq = mk_expr(TypedExprKind::Intrinsic { op: Intrinsic::Eq, args: vec![vn(), len_b], type_args: Vec::new() }, Type::Bool, EffectSet::PURE, false, span, origin);
            let body_inner = if fixed_len.is_some() {
                start_loop
            } else {
                mk_expr(
                    TypedExprKind::If {
                        cond: Box::new(len_eq),
                        then_branch: Box::new(start_loop),
                        else_branch: Box::new(bool_lit(false)),
                    },
                    Type::Bool,
                    eq_eff,
                    true,
                    span,
                    origin,
                )
            };
            mk_expr(
                TypedExprKind::Let {
                    id: n_id,
                    name: n_sym,
                    generic_params: 0..0,
                    init: Box::new(len_a),
                    body: Box::new(body_inner),
                },
                Type::Bool,
                eq_eff,
                true,
                span,
                origin,
            )
        }
        Type::Named { def: def_id, args } => {
            if let Some(def) = type_defs.iter().find(|d| d.id == *def_id) {
                let mut kind = &def.kind;
                while let TypeDefKind::Opaque { underlying: Some(inner) } = kind {
                    kind = inner;
                }
                match kind {
                    TypeDefKind::Opaque { .. } => {
                        mk_expr(TypedExprKind::Intrinsic { op: Intrinsic::Identical, args: vec![va(), vb()], type_args: Vec::new() }, Type::Bool, EffectSet::PURE, true, span, origin)
                    }
                    TypeDefKind::Record(rec) => {
                        let mut checks = Vec::with_capacity(rec.fields.len());
                        for (idx, f) in rec.fields.iter().enumerate() {
                            let fty = subst_ty_params(&f.ty, args);
                            let fa = mk_expr(TypedExprKind::FieldGet { target: Box::new(va()), type_id: *def_id, field_idx: idx }, fty.clone(), EffectSet::READ, false, span, origin);
                            let fb = mk_expr(TypedExprKind::FieldGet { target: Box::new(vb()), type_id: *def_id, field_idx: idx }, fty.clone(), EffectSet::READ, false, span, origin);
                            checks.push(lower_structural_eq(fa, fb, &fty, type_defs, helpers, used, eq_ctx, syms, next_bid, span, origin));
                        }
                        and_chain(checks)
                    }
                    TypeDefKind::Sum(sum) => {
                        let mut outer_arms = Vec::with_capacity(sum.variants.len());
                        for variant in &sum.variants {
                            let mut a_ids = Vec::with_capacity(variant.fields.len());
                            let mut a_pats = Vec::with_capacity(variant.fields.len());
                            let mut b_ids = Vec::with_capacity(variant.fields.len());
                            let mut b_pats = Vec::with_capacity(variant.fields.len());
                            let mut ftypes = Vec::with_capacity(variant.fields.len());
                            for fty in &variant.fields {
                                let inst = subst_ty_params(fty, args);
                                let aid = fresh_id(next_bid);
                                let bid = fresh_id(next_bid);
                                a_ids.push(aid);
                                b_ids.push(bid);
                                a_pats.push(TypedPattern::Bind(aid));
                                b_pats.push(TypedPattern::Bind(bid));
                                ftypes.push(inst);
                            }
                            let mut checks = Vec::with_capacity(ftypes.len());
                            for i in 0..ftypes.len() {
                                let asym = syms.intern(&format!("fa{i}"));
                                let bsym = syms.intern(&format!("fb{i}"));
                                let ea = mk_expr(TypedExprKind::Var { id: a_ids[i], name: asym, type_args: Vec::new() }, ftypes[i].clone(), EffectSet::PURE, false, span, origin);
                                let eb = mk_expr(TypedExprKind::Var { id: b_ids[i], name: bsym, type_args: Vec::new() }, ftypes[i].clone(), EffectSet::PURE, false, span, origin);
                                checks.push(lower_structural_eq(ea, eb, &ftypes[i], type_defs, helpers, used, eq_ctx, syms, next_bid, span, origin));
                            }
                            let inner_match = mk_expr(
                                TypedExprKind::Match {
                                    scrutinee: Box::new(vb()),
                                    arms: vec![
                                        TypedMatchArm {
                                            pattern: TypedPattern::Variant { tag: variant.tag, fields: b_pats },
                                            guard: None,
                                            body: and_chain(checks),
                                        },
                                        TypedMatchArm {
                                            pattern: TypedPattern::Wildcard,
                                            guard: None,
                                            body: bool_lit(false),
                                        },
                                    ],
                                },
                                Type::Bool,
                                eq_eff,
                                true,
                                span,
                                origin,
                            );
                            outer_arms.push(TypedMatchArm {
                                pattern: TypedPattern::Variant { tag: variant.tag, fields: a_pats },
                                guard: None,
                                body: inner_match,
                            });
                        }
                        mk_expr(
                            TypedExprKind::Match { scrutinee: Box::new(va()), arms: outer_arms },
                            Type::Bool,
                            eq_eff,
                            true,
                            span,
                            origin,
                        )
                    }
                }
            } else {
                mk_expr(TypedExprKind::Intrinsic { op: Intrinsic::Identical, args: vec![va(), vb()], type_args: Vec::new() }, Type::Bool, EffectSet::PURE, true, span, origin)
            }
        }
        _ => mk_expr(TypedExprKind::Intrinsic { op: Intrinsic::Identical, args: vec![va(), vb()], type_args: Vec::new() }, Type::Bool, EffectSet::PURE, true, span, origin),
    };

    // O(1) reference-identity fast path whenever NaN cannot occur inside `ty`.
    let body = if !type_may_contain_any_or_float(ty, type_defs, &mut HashSet::new(), true) {
        mk_expr(
            TypedExprKind::If {
                cond: Box::new(mk_expr(
                    TypedExprKind::Intrinsic { op: Intrinsic::Identical, args: vec![va(), vb()], type_args: Vec::new() },
                    Type::Bool,
                    EffectSet::PURE,
                    false,
                    span,
                    origin,
                )),
                then_branch: Box::new(bool_lit(true)),
                else_branch: Box::new(body),
            },
            Type::Bool,
            eq_eff,
            true,
            span,
            origin,
        )
    } else {
        body
    };

    let fn_ty = Type::Fn {
        params: vec![ty.clone(), ty.clone()],
        arity: flisp_ir::FnArity::default(),
        rest: None,
        ret: Box::new(Type::Bool),
        effects: flisp_common::EffectRow::concrete(eq_eff),
    };
    let init = mk_expr(
        TypedExprKind::Fn {
            params: vec![
                TypedParam { id: pa_id, name: pa_sym, ty: ty.clone(), span },
                TypedParam { id: pb_id, name: pb_sym, ty: ty.clone(), span },
            ],
            ret_ty: Type::Bool,
            effect_row: flisp_common::EffectRow::concrete(eq_eff),
            body: Box::new(body),
        },
        fn_ty.clone(),
        EffectSet::PURE,
        false,
        span,
        origin,
    );
    eq_ctx.defs.push(TypedDef {
        id: fn_id,
        name: fn_sym,
        exported: false,
        type_params: Vec::new(),
        num_type_params: 0,
        ty: fn_ty,
        effects: EffectSet::PURE,
        init,
        span,
    });
    (fn_id, fn_sym)
}

fn mk_expr(
    kind: TypedExprKind,
    ty: Type,
    effects: EffectSet,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
) -> TypedExpr {
    TypedExpr { kind, ty, effects, is_tail, span, origin }
}

fn fresh_id(next_bid: &mut u32) -> BindingId {
    let id = BindingId(*next_bid);
    *next_bid += 1;
    id
}

fn int_lit(w: IntWidth, signed_val: i128, span: flisp_common::Span, origin: flisp_common::OriginId) -> TypedExpr {
    let lit = if w.is_signed() {
        TypedLiteral::Int(signed_val, w)
    } else {
        TypedLiteral::UInt(signed_val as u64, w)
    };
    mk_expr(TypedExprKind::Lit(lit), Type::Int(w), EffectSet::PURE, false, span, origin)
}

fn usize_lit(v: u64, span: flisp_common::Span, origin: flisp_common::OriginId) -> TypedExpr {
    mk_expr(
        TypedExprKind::Lit(TypedLiteral::UInt(v, IntWidth::USize)),
        Type::Int(IntWidth::USize),
        EffectSet::PURE,
        false,
        span,
        origin,
    )
}

fn mk_var(
    id: BindingId,
    name: SymbolId,
    ty: Type,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
) -> TypedExpr {
    mk_expr(TypedExprKind::Var { id, name, type_args: Vec::new() }, ty, EffectSet::PURE, false, span, origin)
}

fn mk_intr(
    op: Intrinsic,
    args: Vec<TypedExpr>,
    ty: Type,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
) -> TypedExpr {
    let eff = args.iter().fold(op.effect(), |acc, a| acc.union(a.effects));
    mk_expr(TypedExprKind::Intrinsic { op, type_args: Vec::new(), args }, ty, eff, false, span, origin)
}

fn mk_let(
    id: BindingId,
    name: SymbolId,
    init: TypedExpr,
    body: TypedExpr,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
) -> TypedExpr {
    let ty = body.ty.clone();
    let eff = init.effects.union(body.effects);
    mk_expr(
        TypedExprKind::Let { id, name, generic_params: 0..0, init: Box::new(init), body: Box::new(body) },
        ty,
        eff,
        is_tail,
        span,
        origin,
    )
}

fn mk_if(
    cond: TypedExpr,
    then_b: TypedExpr,
    else_b: TypedExpr,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
) -> TypedExpr {
    let ty = then_b.ty.clone();
    let eff = cond.effects.union(then_b.effects).union(else_b.effects);
    mk_expr(
        TypedExprKind::If { cond: Box::new(cond), then_branch: Box::new(then_b), else_branch: Box::new(else_b) },
        ty,
        eff,
        is_tail,
        span,
        origin,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_checked_arith(
    op: Intrinsic,
    w: IntWidth,
    a_expr: TypedExpr,
    b_expr: TypedExpr,
    opt_tid: flisp_ir::TypeId,
    none_tag: u32,
    some_tag: u32,
    opt_ty: Type,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
) -> TypedExpr {
    let ity = Type::Int(w);
    let a_id = fresh_id(next_bid);
    let b_id = fresh_id(next_bid);
    let r_id = fresh_id(next_bid);
    let a_sym = syms.intern("__chk_a");
    let b_sym = syms.intern("__chk_b");
    let r_sym = syms.intern("__chk_r");
    let va = || mk_var(a_id, a_sym, ity.clone(), span, origin);
    let vb = || mk_var(b_id, b_sym, ity.clone(), span, origin);
    let vr = || mk_var(r_id, r_sym, ity.clone(), span, origin);
    let mk_none = || {
        mk_expr(
            TypedExprKind::MakeVariant {
                type_id: opt_tid,
                type_args: vec![ity.clone()],
                tag: none_tag,
                fields: Vec::new(),
            },
            opt_ty.clone(),
            EffectSet::ALLOC,
            is_tail,
            span,
            origin,
        )
    };
    let mk_some = |val: TypedExpr| {
        let eff = val.effects.union(EffectSet::ALLOC);
        mk_expr(
            TypedExprKind::MakeVariant {
                type_id: opt_tid,
                type_args: vec![ity.clone()],
                tag: some_tag,
                fields: vec![val],
            },
            opt_ty.clone(),
            eff,
            is_tail,
            span,
            origin,
        )
    };
    let zero = || int_lit(w, 0, span, origin);

    let body = if !w.is_signed() {
        match op {
            Intrinsic::CheckedAdd => {
                let sum = mk_intr(Intrinsic::IntAdd, vec![va(), vb()], ity.clone(), span, origin);
                let cmp = mk_intr(Intrinsic::Lt, vec![vr(), va()], Type::Bool, span, origin);
                let check = mk_if(cmp, mk_none(), mk_some(vr()), is_tail, span, origin);
                mk_let(r_id, r_sym, sum, check, is_tail, span, origin)
            }
            Intrinsic::CheckedSub => {
                let cmp = mk_intr(Intrinsic::Lt, vec![va(), vb()], Type::Bool, span, origin);
                let diff = mk_intr(Intrinsic::IntSub, vec![va(), vb()], ity.clone(), span, origin);
                mk_if(cmp, mk_none(), mk_some(diff), is_tail, span, origin)
            }
            Intrinsic::CheckedMul => {
                let prod = mk_intr(Intrinsic::IntMul, vec![va(), vb()], ity.clone(), span, origin);
                let div = mk_intr(Intrinsic::IntDiv, vec![vr(), va()], ity.clone(), span, origin);
                let ok = mk_intr(Intrinsic::Eq, vec![div, vb()], Type::Bool, span, origin);
                let mul_check = mk_let(
                    r_id,
                    r_sym,
                    prod,
                    mk_if(ok, mk_some(vr()), mk_none(), is_tail, span, origin),
                    is_tail,
                    span,
                    origin,
                );
                let a_is_zero = mk_intr(Intrinsic::Eq, vec![va(), zero()], Type::Bool, span, origin);
                mk_if(a_is_zero, mk_some(zero()), mul_check, is_tail, span, origin)
            }
            _ => unreachable!(),
        }
    } else {
        match op {
            Intrinsic::CheckedAdd => {
                let sum = mk_intr(Intrinsic::IntAdd, vec![va(), vb()], ity.clone(), span, origin);
                let b_pos = mk_intr(Intrinsic::Gt, vec![vb(), zero()], Type::Bool, span, origin);
                let b_neg = mk_intr(Intrinsic::Lt, vec![vb(), zero()], Type::Bool, span, origin);
                let pos_ovf = mk_intr(Intrinsic::Lt, vec![vr(), va()], Type::Bool, span, origin);
                let neg_ovf = mk_intr(Intrinsic::Gt, vec![vr(), va()], Type::Bool, span, origin);
                let neg_branch = mk_if(
                    b_neg,
                    mk_if(neg_ovf, mk_none(), mk_some(vr()), is_tail, span, origin),
                    mk_some(vr()),
                    is_tail,
                    span,
                    origin,
                );
                let check = mk_if(
                    b_pos,
                    mk_if(pos_ovf, mk_none(), mk_some(vr()), is_tail, span, origin),
                    neg_branch,
                    is_tail,
                    span,
                    origin,
                );
                mk_let(r_id, r_sym, sum, check, is_tail, span, origin)
            }
            Intrinsic::CheckedSub => {
                let diff = mk_intr(Intrinsic::IntSub, vec![va(), vb()], ity.clone(), span, origin);
                let b_pos = mk_intr(Intrinsic::Gt, vec![vb(), zero()], Type::Bool, span, origin);
                let b_neg = mk_intr(Intrinsic::Lt, vec![vb(), zero()], Type::Bool, span, origin);
                let pos_ovf = mk_intr(Intrinsic::Gt, vec![vr(), va()], Type::Bool, span, origin);
                let neg_ovf = mk_intr(Intrinsic::Lt, vec![vr(), va()], Type::Bool, span, origin);
                let neg_branch = mk_if(
                    b_neg,
                    mk_if(neg_ovf, mk_none(), mk_some(vr()), is_tail, span, origin),
                    mk_some(vr()),
                    is_tail,
                    span,
                    origin,
                );
                let check = mk_if(
                    b_pos,
                    mk_if(pos_ovf, mk_none(), mk_some(vr()), is_tail, span, origin),
                    neg_branch,
                    is_tail,
                    span,
                    origin,
                );
                mk_let(r_id, r_sym, diff, check, is_tail, span, origin)
            }
            Intrinsic::CheckedMul => {
                let min_v = -(1i128 << (w.bits() - 1));
                let prod = mk_intr(Intrinsic::IntMul, vec![va(), vb()], ity.clone(), span, origin);
                let div = mk_intr(Intrinsic::IntDiv, vec![vr(), va()], ity.clone(), span, origin);
                let ok = mk_intr(Intrinsic::Eq, vec![div, vb()], Type::Bool, span, origin);
                let general = mk_let(
                    r_id,
                    r_sym,
                    prod,
                    mk_if(ok, mk_some(vr()), mk_none(), is_tail, span, origin),
                    is_tail,
                    span,
                    origin,
                );
                let bool_lit = |v: bool| {
                    mk_expr(TypedExprKind::Lit(TypedLiteral::Bool(v)), Type::Bool, EffectSet::PURE, false, span, origin)
                };
                // Guard MIN * -1 and -1 * MIN before dividing so IntDiv never traps, without cloning r_id!
                let a_min_b_neg1 = mk_if(
                    mk_intr(Intrinsic::Eq, vec![va(), int_lit(w, min_v, span, origin)], Type::Bool, span, origin),
                    mk_intr(Intrinsic::Eq, vec![vb(), int_lit(w, -1, span, origin)], Type::Bool, span, origin),
                    bool_lit(false),
                    false,
                    span,
                    origin,
                );
                let b_min_a_neg1 = mk_if(
                    mk_intr(Intrinsic::Eq, vec![vb(), int_lit(w, min_v, span, origin)], Type::Bool, span, origin),
                    mk_intr(Intrinsic::Eq, vec![va(), int_lit(w, -1, span, origin)], Type::Bool, span, origin),
                    bool_lit(false),
                    false,
                    span,
                    origin,
                );
                let is_min_neg1 = mk_if(a_min_b_neg1, bool_lit(true), b_min_a_neg1, false, span, origin);
                let checked = mk_if(is_min_neg1, mk_none(), general, is_tail, span, origin);
                let b_zero = mk_if(
                    mk_intr(Intrinsic::Eq, vec![vb(), zero()], Type::Bool, span, origin),
                    mk_some(zero()),
                    checked,
                    is_tail,
                    span,
                    origin,
                );
                mk_if(
                    mk_intr(Intrinsic::Eq, vec![va(), zero()], Type::Bool, span, origin),
                    mk_some(zero()),
                    b_zero,
                    is_tail,
                    span,
                    origin,
                )
            }
            _ => unreachable!(),
        }
    };

    mk_let(
        a_id,
        a_sym,
        a_expr,
        mk_let(b_id, b_sym, b_expr, body, is_tail, span, origin),
        is_tail,
        span,
        origin,
    )
}

fn lower_slice_fill(
    dst_expr: TypedExpr,
    val_expr: TypedExpr,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
) -> TypedExpr {
    let dst_ty = dst_expr.ty.clone();
    let val_ty = val_expr.ty.clone();
    let d_id = fresh_id(next_bid);
    let v_id = fresh_id(next_bid);
    let n_id = fresh_id(next_bid);
    let lp_id = fresh_id(next_bid);
    let i_id = fresh_id(next_bid);
    let d_sym = syms.intern("__fill_d");
    let v_sym = syms.intern("__fill_v");
    let n_sym = syms.intern("__fill_n");
    let lp_sym = syms.intern("__fill_lp");
    let i_sym = syms.intern("__fill_i");
    let usize_ty = Type::Int(IntWidth::USize);
    let loop_eff = EffectSet::WRITE.union(EffectSet::RAISE);
    let loop_fn_ty = Type::Fn {
        params: vec![usize_ty.clone()],
        arity: flisp_ir::FnArity::default(),
        rest: None,
        ret: Box::new(Type::Unit),
        effects: flisp_common::EffectRow::concrete(loop_eff),
    };
    let set_elem = mk_intr(
        Intrinsic::SliceSet,
        vec![
            mk_var(d_id, d_sym, dst_ty.clone(), span, origin),
            mk_var(i_id, i_sym, usize_ty.clone(), span, origin),
            mk_var(v_id, v_sym, val_ty.clone(), span, origin),
        ],
        Type::Unit,
        span,
        origin,
    );
    let next_i = mk_intr(
        Intrinsic::IntAdd,
        vec![mk_var(i_id, i_sym, usize_ty.clone(), span, origin), usize_lit(1, span, origin)],
        usize_ty.clone(),
        span,
        origin,
    );
    let recur = mk_expr(
        TypedExprKind::App {
            callee: Box::new(mk_var(lp_id, lp_sym, loop_fn_ty.clone(), span, origin)),
            args: vec![next_i],
        },
        Type::Unit,
        loop_eff,
        true,
        span,
        origin,
    );
    let step = mk_expr(TypedExprKind::Begin(vec![set_elem, recur]), Type::Unit, loop_eff, true, span, origin);
    let done = mk_expr(TypedExprKind::Lit(TypedLiteral::Unit), Type::Unit, EffectSet::PURE, true, span, origin);
    let cond = mk_intr(
        Intrinsic::Lt,
        vec![
            mk_var(i_id, i_sym, usize_ty.clone(), span, origin),
            mk_var(n_id, n_sym, usize_ty.clone(), span, origin),
        ],
        Type::Bool,
        span,
        origin,
    );
    let lp_fn = mk_expr(
        TypedExprKind::Fn {
            params: vec![TypedParam { id: i_id, name: i_sym, ty: usize_ty.clone(), span }],
            ret_ty: Type::Unit,
            effect_row: flisp_common::EffectRow::concrete(loop_eff),
            body: Box::new(mk_if(cond, step, done, true, span, origin)),
        },
        loop_fn_ty.clone(),
        EffectSet::PURE,
        false,
        span,
        origin,
    );
    let call_lp = mk_expr(
        TypedExprKind::App {
            callee: Box::new(mk_var(lp_id, lp_sym, loop_fn_ty.clone(), span, origin)),
            args: vec![usize_lit(0, span, origin)],
        },
        Type::Unit,
        loop_eff,
        is_tail,
        span,
        origin,
    );
    let letrec = mk_expr(
        TypedExprKind::LetRec { bindings: vec![(lp_id, lp_sym, loop_fn_ty, lp_fn)], body: Box::new(call_lp) },
        Type::Unit,
        loop_eff,
        is_tail,
        span,
        origin,
    );
    let len_expr = mk_intr(
        Intrinsic::SliceLen,
        vec![mk_var(d_id, d_sym, dst_ty, span, origin)],
        usize_ty,
        span,
        origin,
    );
    mk_let(
        d_id,
        d_sym,
        dst_expr,
        mk_let(
            v_id,
            v_sym,
            val_expr,
            mk_let(n_id, n_sym, len_expr, letrec, is_tail, span, origin),
            is_tail,
            span,
            origin,
        ),
        is_tail,
        span,
        origin,
    )
}

fn lower_slice_copy(
    dst_expr: TypedExpr,
    src_expr: TypedExpr,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
) -> TypedExpr {
    let dst_ty = dst_expr.ty.clone();
    let src_ty = src_expr.ty.clone();
    let elem_ty = match &dst_ty {
        Type::Slice(e) => (**e).clone(),
        _ => Type::Int(IntWidth::U8),
    };
    let (src_len_op, src_ref_op) = match &src_ty {
        Type::Buffer(_) => (Intrinsic::BufLen, Intrinsic::BufRef),
        Type::FrozenBuffer(_) => (Intrinsic::FrozenLen, Intrinsic::FrozenRef),
        _ => (Intrinsic::SliceLen, Intrinsic::SliceRef),
    };
    let usize_ty = Type::Int(IntWidth::USize);
    let buf_ty = Type::Buffer(Box::new(elem_ty.clone()));
    let d_id = fresh_id(next_bid);
    let s_id = fresh_id(next_bid);
    let dn_id = fresh_id(next_bid);
    let sn_id = fresh_id(next_bid);
    let tmp_id = fresh_id(next_bid);
    let lp1_id = fresh_id(next_bid);
    let i1_id = fresh_id(next_bid);
    let lp2_id = fresh_id(next_bid);
    let i2_id = fresh_id(next_bid);
    let d_sym = syms.intern("__cpy_d");
    let s_sym = syms.intern("__cpy_s");
    let dn_sym = syms.intern("__cpy_dn");
    let sn_sym = syms.intern("__cpy_sn");
    let tmp_sym = syms.intern("__cpy_tmp");
    let lp1_sym = syms.intern("__cpy_lp1");
    let i1_sym = syms.intern("__cpy_i1");
    let lp2_sym = syms.intern("__cpy_lp2");
    let i2_sym = syms.intern("__cpy_i2");

    let rw_eff = EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::RAISE);
    let lp_ty = Type::Fn {
        params: vec![usize_ty.clone()],
        arity: flisp_ir::FnArity::default(),
        rest: None,
        ret: Box::new(Type::Unit),
        effects: flisp_common::EffectRow::concrete(rw_eff),
    };
    let unit_lit = || mk_expr(TypedExprKind::Lit(TypedLiteral::Unit), Type::Unit, EffectSet::PURE, true, span, origin);

    // Loop 1: copy src[1..sn] into tmp
    let read_s1 = mk_intr(
        src_ref_op,
        vec![
            mk_var(s_id, s_sym, src_ty.clone(), span, origin),
            mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin),
        ],
        elem_ty.clone(),
        span,
        origin,
    );
    let set_tmp = mk_intr(
        Intrinsic::BufSet,
        vec![
            mk_var(tmp_id, tmp_sym, buf_ty.clone(), span, origin),
            mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin),
            read_s1,
        ],
        Type::Unit,
        span,
        origin,
    );
    let rec1 = mk_expr(
        TypedExprKind::App {
            callee: Box::new(mk_var(lp1_id, lp1_sym, lp_ty.clone(), span, origin)),
            args: vec![mk_intr(
                Intrinsic::IntAdd,
                vec![mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin), usize_lit(1, span, origin)],
                usize_ty.clone(),
                span,
                origin,
            )],
        },
        Type::Unit,
        rw_eff,
        true,
        span,
        origin,
    );
    let lp1_fn = mk_expr(
        TypedExprKind::Fn {
            params: vec![TypedParam { id: i1_id, name: i1_sym, ty: usize_ty.clone(), span }],
            ret_ty: Type::Unit,
            effect_row: flisp_common::EffectRow::concrete(rw_eff),
            body: Box::new(mk_if(
                mk_intr(
                    Intrinsic::Lt,
                    vec![
                        mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin),
                        mk_var(sn_id, sn_sym, usize_ty.clone(), span, origin),
                    ],
                    Type::Bool,
                    span,
                    origin,
                ),
                mk_expr(TypedExprKind::Begin(vec![set_tmp, rec1]), Type::Unit, rw_eff, true, span, origin),
                unit_lit(),
                true,
                span,
                origin,
            )),
        },
        lp_ty.clone(),
        EffectSet::PURE,
        false,
        span,
        origin,
    );
    let run_lp1 = mk_expr(
        TypedExprKind::LetRec {
            bindings: vec![(lp1_id, lp1_sym, lp_ty.clone(), lp1_fn)],
            body: Box::new(mk_expr(
                TypedExprKind::App {
                    callee: Box::new(mk_var(lp1_id, lp1_sym, lp_ty.clone(), span, origin)),
                    args: vec![usize_lit(1, span, origin)],
                },
                Type::Unit,
                rw_eff,
                false,
                span,
                origin,
            )),
        },
        Type::Unit,
        rw_eff,
        false,
        span,
        origin,
    );

    // Loop 2: copy tmp[0..sn] into dst
    let read_tmp = mk_intr(
        Intrinsic::BufRef,
        vec![
            mk_var(tmp_id, tmp_sym, buf_ty.clone(), span, origin),
            mk_var(i2_id, i2_sym, usize_ty.clone(), span, origin),
        ],
        elem_ty.clone(),
        span,
        origin,
    );
    let set_dst = mk_intr(
        Intrinsic::SliceSet,
        vec![
            mk_var(d_id, d_sym, dst_ty.clone(), span, origin),
            mk_var(i2_id, i2_sym, usize_ty.clone(), span, origin),
            read_tmp,
        ],
        Type::Unit,
        span,
        origin,
    );
    let rec2 = mk_expr(
        TypedExprKind::App {
            callee: Box::new(mk_var(lp2_id, lp2_sym, lp_ty.clone(), span, origin)),
            args: vec![mk_intr(
                Intrinsic::IntAdd,
                vec![mk_var(i2_id, i2_sym, usize_ty.clone(), span, origin), usize_lit(1, span, origin)],
                usize_ty.clone(),
                span,
                origin,
            )],
        },
        Type::Unit,
        rw_eff,
        true,
        span,
        origin,
    );
    let lp2_fn = mk_expr(
        TypedExprKind::Fn {
            params: vec![TypedParam { id: i2_id, name: i2_sym, ty: usize_ty.clone(), span }],
            ret_ty: Type::Unit,
            effect_row: flisp_common::EffectRow::concrete(rw_eff),
            body: Box::new(mk_if(
                mk_intr(
                    Intrinsic::Lt,
                    vec![
                        mk_var(i2_id, i2_sym, usize_ty.clone(), span, origin),
                        mk_var(sn_id, sn_sym, usize_ty.clone(), span, origin),
                    ],
                    Type::Bool,
                    span,
                    origin,
                ),
                mk_expr(TypedExprKind::Begin(vec![set_dst, rec2]), Type::Unit, rw_eff, true, span, origin),
                unit_lit(),
                true,
                span,
                origin,
            )),
        },
        lp_ty.clone(),
        EffectSet::PURE,
        false,
        span,
        origin,
    );
    let run_lp2 = mk_expr(
        TypedExprKind::LetRec {
            bindings: vec![(lp2_id, lp2_sym, lp_ty.clone(), lp2_fn)],
            body: Box::new(mk_expr(
                TypedExprKind::App {
                    callee: Box::new(mk_var(lp2_id, lp2_sym, lp_ty.clone(), span, origin)),
                    args: vec![usize_lit(0, span, origin)],
                },
                Type::Unit,
                rw_eff,
                is_tail,
                span,
                origin,
            )),
        },
        Type::Unit,
        rw_eff,
        is_tail,
        span,
        origin,
    );

    let is_disjoint_src = matches!(&src_ty, Type::FrozenBuffer(_));
    let copy_nonempty = if is_disjoint_src {
        // FrozenBuffer or two distinct mutable Buffers (identical? already handled above)
        // cannot partially overlap: O(1)-space direct forward copy.
        let read_s = mk_intr(
            src_ref_op,
            vec![
                mk_var(s_id, s_sym, src_ty.clone(), span, origin),
                mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin),
            ],
            elem_ty,
            span,
            origin,
        );
        let set_d = mk_intr(
            Intrinsic::SliceSet,
            vec![
                mk_var(d_id, d_sym, dst_ty.clone(), span, origin),
                mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin),
                read_s,
            ],
            Type::Unit,
            span,
            origin,
        );
        let rec_d = mk_expr(
            TypedExprKind::App {
                callee: Box::new(mk_var(lp1_id, lp1_sym, lp_ty.clone(), span, origin)),
                args: vec![mk_intr(
                    Intrinsic::IntAdd,
                    vec![mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin), usize_lit(1, span, origin)],
                    usize_ty.clone(),
                    span,
                    origin,
                )],
            },
            Type::Unit,
            rw_eff,
            true,
            span,
            origin,
        );
        let lp_direct = mk_expr(
            TypedExprKind::Fn {
                params: vec![TypedParam { id: i1_id, name: i1_sym, ty: usize_ty.clone(), span }],
                ret_ty: Type::Unit,
                effect_row: flisp_common::EffectRow::concrete(rw_eff),
                body: Box::new(mk_if(
                    mk_intr(
                        Intrinsic::Lt,
                        vec![
                            mk_var(i1_id, i1_sym, usize_ty.clone(), span, origin),
                            mk_var(sn_id, sn_sym, usize_ty.clone(), span, origin),
                        ],
                        Type::Bool,
                        span,
                        origin,
                    ),
                    mk_expr(TypedExprKind::Begin(vec![set_d, rec_d]), Type::Unit, rw_eff, true, span, origin),
                    unit_lit(),
                    true,
                    span,
                    origin,
                )),
            },
            lp_ty.clone(),
            EffectSet::PURE,
            false,
            span,
            origin,
        );
        mk_expr(
            TypedExprKind::LetRec {
                bindings: vec![(lp1_id, lp1_sym, lp_ty.clone(), lp_direct)],
                body: Box::new(mk_expr(
                    TypedExprKind::App {
                        callee: Box::new(mk_var(lp1_id, lp1_sym, lp_ty, span, origin)),
                        args: vec![usize_lit(0, span, origin)],
                    },
                    Type::Unit,
                    rw_eff,
                    is_tail,
                    span,
                    origin,
                )),
            },
            Type::Unit,
            rw_eff,
            is_tail,
            span,
            origin,
        )
    } else {
        // Potentially overlapping slices: zero-alloc single-element fast path, overlap-safe copy for sn > 1.
        let single_elem = mk_intr(
            Intrinsic::SliceSet,
            vec![
                mk_var(d_id, d_sym, dst_ty.clone(), span, origin),
                usize_lit(0, span, origin),
                mk_intr(
                    src_ref_op,
                    vec![mk_var(s_id, s_sym, src_ty.clone(), span, origin), usize_lit(0, span, origin)],
                    elem_ty.clone(),
                    span,
                    origin,
                ),
            ],
            Type::Unit,
            span,
            origin,
        );
        let first_elem = mk_intr(
            src_ref_op,
            vec![mk_var(s_id, s_sym, src_ty.clone(), span, origin), usize_lit(0, span, origin)],
            elem_ty,
            span,
            origin,
        );
        let alloc_tmp = mk_intr(
            Intrinsic::BufNew,
            vec![mk_var(sn_id, sn_sym, usize_ty.clone(), span, origin), first_elem],
            buf_ty,
            span,
            origin,
        );
        let buffered_copy = mk_let(
            tmp_id,
            tmp_sym,
            alloc_tmp,
            mk_expr(TypedExprKind::Begin(vec![run_lp1, run_lp2]), Type::Unit, rw_eff, is_tail, span, origin),
            is_tail,
            span,
            origin,
        );
        mk_if(
            mk_intr(
                Intrinsic::Eq,
                vec![mk_var(sn_id, sn_sym, usize_ty.clone(), span, origin), usize_lit(1, span, origin)],
                Type::Bool,
                span,
                origin,
            ),
            single_elem,
            buffered_copy,
            is_tail,
            span,
            origin,
        )
    };
    let check_empty = mk_if(
        mk_intr(
            Intrinsic::Eq,
            vec![mk_var(sn_id, sn_sym, usize_ty.clone(), span, origin), usize_lit(0, span, origin)],
            Type::Bool,
            span,
            origin,
        ),
        unit_lit(),
        mk_if(
            mk_intr(
                Intrinsic::Identical,
                vec![
                    mk_var(d_id, d_sym, dst_ty.clone(), span, origin),
                    mk_var(s_id, s_sym, src_ty.clone(), span, origin),
                ],
                Type::Bool,
                span,
                origin,
            ),
            unit_lit(),
            copy_nonempty,
            is_tail,
            span,
            origin,
        ),
        is_tail,
        span,
        origin,
    );
    let raise_oob = mk_expr(
        TypedExprKind::Raise(Box::new(mk_expr(
            TypedExprKind::Lit(TypedLiteral::String(
                "BoundsError: slice-copy! destination shorter than source".into(),
            )),
            Type::String,
            EffectSet::ALLOC,
            false,
            span,
            origin,
        ))),
        Type::Unit,
        EffectSet::RAISE.union(EffectSet::ALLOC),
        is_tail,
        span,
        origin,
    );
    let check_len = mk_if(
        mk_intr(
            Intrinsic::Lt,
            vec![
                mk_var(dn_id, dn_sym, usize_ty.clone(), span, origin),
                mk_var(sn_id, sn_sym, usize_ty.clone(), span, origin),
            ],
            Type::Bool,
            span,
            origin,
        ),
        raise_oob,
        check_empty,
        is_tail,
        span,
        origin,
    );
    let dn_init = mk_intr(
        Intrinsic::SliceLen,
        vec![mk_var(d_id, d_sym, dst_ty, span, origin)],
        usize_ty.clone(),
        span,
        origin,
    );
    let sn_init = mk_intr(
        src_len_op,
        vec![mk_var(s_id, s_sym, src_ty, span, origin)],
        usize_ty,
        span,
        origin,
    );
    mk_let(
        d_id,
        d_sym,
        dst_expr,
        mk_let(
            s_id,
            s_sym,
            src_expr,
            mk_let(
                dn_id,
                dn_sym,
                dn_init,
                mk_let(sn_id, sn_sym, sn_init, check_len, is_tail, span, origin),
                is_tail,
                span,
                origin,
            ),
            is_tail,
            span,
            origin,
        ),
        is_tail,
        span,
        origin,
    )
}

fn lower_reduce(
    mut args: Vec<TypedExpr>,
    elem_ty: Type,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
) -> TypedExpr {
    let init_expr = if args.len() > 1 {
        args.remove(1)
    } else {
        match elem_ty {
            Type::Float(w) => mk_expr(
                TypedExprKind::Lit(TypedLiteral::Float(0.0, w)),
                elem_ty.clone(),
                EffectSet::PURE,
                false,
                span,
                origin,
            ),
            Type::Int(w) => int_lit(w, 0, span, origin),
            _ => mk_expr(
                TypedExprKind::Lit(TypedLiteral::Float(0.0, FloatWidth::F64)),
                elem_ty.clone(),
                EffectSet::PURE,
                false,
                span,
                origin,
            ),
        }
    };
    let xs_expr = args.remove(0);
    let xs_ty = xs_expr.ty.clone();
    let (len_op, ref_op, fixed_len) = match &xs_ty {
        Type::Buffer(_) => (Intrinsic::BufLen, Intrinsic::BufRef, None),
        Type::FrozenBuffer(_) => (Intrinsic::FrozenLen, Intrinsic::FrozenRef, None),
        Type::Array { len, .. } => (Intrinsic::BufLen, Intrinsic::ArrayRef, Some(*len as u64)),
        _ => (Intrinsic::SliceLen, Intrinsic::SliceRef, None),
    };
    let add_op = if matches!(elem_ty, Type::Float(_)) {
        Intrinsic::FAdd
    } else {
        Intrinsic::IntAdd
    };
    let usize_ty = Type::Int(IntWidth::USize);
    let xs_id = fresh_id(next_bid);
    let n_id = fresh_id(next_bid);
    let lp_id = fresh_id(next_bid);
    let i_id = fresh_id(next_bid);
    let acc_id = fresh_id(next_bid);
    let xs_sym = syms.intern("__red_xs");
    let n_sym = syms.intern("__red_n");
    let lp_sym = syms.intern("__red_lp");
    let i_sym = syms.intern("__red_i");
    let acc_sym = syms.intern("__red_acc");
    let lp_eff = EffectSet::READ.union(EffectSet::RAISE);
    let lp_ty = Type::Fn {
        params: vec![usize_ty.clone(), elem_ty.clone()],
        arity: flisp_ir::FnArity::default(),
        rest: None,
        ret: Box::new(elem_ty.clone()),
        effects: flisp_common::EffectRow::concrete(lp_eff),
    };
    let elem = mk_intr(
        ref_op,
        vec![
            mk_var(xs_id, xs_sym, xs_ty.clone(), span, origin),
            mk_var(i_id, i_sym, usize_ty.clone(), span, origin),
        ],
        elem_ty.clone(),
        span,
        origin,
    );
    let next_acc = mk_intr(
        add_op,
        vec![mk_var(acc_id, acc_sym, elem_ty.clone(), span, origin), elem],
        elem_ty.clone(),
        span,
        origin,
    );
    let next_i = mk_intr(
        Intrinsic::IntAdd,
        vec![mk_var(i_id, i_sym, usize_ty.clone(), span, origin), usize_lit(1, span, origin)],
        usize_ty.clone(),
        span,
        origin,
    );
    let recur = mk_expr(
        TypedExprKind::App {
            callee: Box::new(mk_var(lp_id, lp_sym, lp_ty.clone(), span, origin)),
            args: vec![next_i, next_acc],
        },
        elem_ty.clone(),
        lp_eff,
        true,
        span,
        origin,
    );
    let lp_fn = mk_expr(
        TypedExprKind::Fn {
            params: vec![
                TypedParam { id: i_id, name: i_sym, ty: usize_ty.clone(), span },
                TypedParam { id: acc_id, name: acc_sym, ty: elem_ty.clone(), span },
            ],
            ret_ty: elem_ty.clone(),
            effect_row: flisp_common::EffectRow::concrete(lp_eff),
            body: Box::new(mk_if(
                mk_intr(
                    Intrinsic::Lt,
                    vec![
                        mk_var(i_id, i_sym, usize_ty.clone(), span, origin),
                        mk_var(n_id, n_sym, usize_ty.clone(), span, origin),
                    ],
                    Type::Bool,
                    span,
                    origin,
                ),
                recur,
                mk_var(acc_id, acc_sym, elem_ty.clone(), span, origin),
                true,
                span,
                origin,
            )),
        },
        lp_ty.clone(),
        EffectSet::PURE,
        false,
        span,
        origin,
    );
    let call_lp = mk_expr(
        TypedExprKind::App {
            callee: Box::new(mk_var(lp_id, lp_sym, lp_ty.clone(), span, origin)),
            args: vec![usize_lit(0, span, origin), init_expr],
        },
        elem_ty.clone(),
        lp_eff,
        is_tail,
        span,
        origin,
    );
    let letrec = mk_expr(
        TypedExprKind::LetRec { bindings: vec![(lp_id, lp_sym, lp_ty, lp_fn)], body: Box::new(call_lp) },
        elem_ty,
        lp_eff,
        is_tail,
        span,
        origin,
    );
    let len_e = match fixed_len {
        Some(n) => usize_lit(n, span, origin),
        None => mk_intr(len_op, vec![mk_var(xs_id, xs_sym, xs_ty, span, origin)], usize_ty, span, origin),
    };
    mk_let(
        xs_id,
        xs_sym,
        xs_expr,
        mk_let(n_id, n_sym, len_e, letrec, is_tail, span, origin),
        is_tail,
        span,
        origin,
    )
}

#[allow(clippy::too_many_arguments)]
fn lower_v4_f64_fma(
    mut args: Vec<TypedExpr>,
    vec_ty: Type,
    is_tail: bool,
    span: flisp_common::Span,
    origin: flisp_common::OriginId,
    helpers: &HashMap<&'static str, HelperInfo>,
    used: &mut HashSet<BindingId>,
    syms: &mut SymbolInterner,
    next_bid: &mut u32,
) -> TypedExpr {
    let elem_ty = Type::Float(FloatWidth::F64);
    let zero = mk_expr(
        TypedExprKind::Lit(TypedLiteral::Float(0.0, FloatWidth::F64)),
        elem_ty.clone(),
        EffectSet::PURE,
        false,
        span,
        origin,
    );
    let a_expr = args.remove(0);
    let b_expr = args.remove(0);
    let c_expr = args.remove(0);
    let a_id = fresh_id(next_bid);
    let b_id = fresh_id(next_bid);
    let c_id = fresh_id(next_bid);
    let o_id = fresh_id(next_bid);
    let a_sym = syms.intern("__v4_a");
    let b_sym = syms.intern("__v4_b");
    let c_sym = syms.intern("__v4_c");
    let o_sym = syms.intern("__v4_o");

    let mut stmts = Vec::with_capacity(5);
    for lane in 0..4u64 {
        let la = mk_intr(
            Intrinsic::ArrayRef,
            vec![mk_var(a_id, a_sym, vec_ty.clone(), span, origin), usize_lit(lane, span, origin)],
            elem_ty.clone(),
            span,
            origin,
        );
        let lb = mk_intr(
            Intrinsic::ArrayRef,
            vec![mk_var(b_id, b_sym, vec_ty.clone(), span, origin), usize_lit(lane, span, origin)],
            elem_ty.clone(),
            span,
            origin,
        );
        let lc = mk_intr(
            Intrinsic::ArrayRef,
            vec![mk_var(c_id, c_sym, vec_ty.clone(), span, origin), usize_lit(lane, span, origin)],
            elem_ty.clone(),
            span,
            origin,
        );
        let val = if let Some(h) = helpers.get("__rt_f64_fma") {
            used.insert(h.id);
            mk_expr(
                TypedExprKind::App {
                    callee: Box::new(mk_var(h.id, h.sym, h.ty.clone(), span, origin)),
                    args: vec![la, lb, lc],
                },
                elem_ty.clone(),
                EffectSet::PURE,
                false,
                span,
                origin,
            )
        } else {
            mk_intr(Intrinsic::Fma, vec![la, lb, lc], elem_ty.clone(), span, origin)
        };
        stmts.push(mk_intr(
            Intrinsic::ArraySet,
            vec![mk_var(o_id, o_sym, vec_ty.clone(), span, origin), usize_lit(lane, span, origin), val],
            Type::Unit,
            span,
            origin,
        ));
    }
    stmts.push(mk_var(o_id, o_sym, vec_ty.clone(), span, origin));
    let body = mk_expr(
        TypedExprKind::Begin(stmts),
        vec_ty.clone(),
        EffectSet::READ.union(EffectSet::WRITE).union(EffectSet::RAISE),
        is_tail,
        span,
        origin,
    );
    let make_out = mk_intr(Intrinsic::MakeArray, vec![zero], vec_ty, span, origin);
    let wrapped = mk_let(o_id, o_sym, make_out, body, is_tail, span, origin);
    let wrapped = mk_let(c_id, c_sym, c_expr, wrapped, is_tail, span, origin);
    let wrapped = mk_let(b_id, b_sym, b_expr, wrapped, is_tail, span, origin);
    mk_let(a_id, a_sym, a_expr, wrapped, is_tail, span, origin)
}
