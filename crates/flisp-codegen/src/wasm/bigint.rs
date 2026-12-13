//! State-of-the-art arbitrary-precision `BigInt` helpers for WasmGC.
//!
//! Representation:
//!   - `$ArrU32 = (array (mut i32))` storing little-endian base-2^32 unsigned limbs,
//!     normalized with NO trailing zero limbs (zero has length 0).
//!   - `$BigInt = (struct (field i32) (field (ref $ArrU32)))` where field 0 is sign
//!     (`0` = non-negative, `1` = negative; always `0` when length is 0) and field 1 is limbs.
//!
//! Algorithms:
//!   - Addition / Subtraction: ripple-carry/borrow in native 64-bit Wasm arithmetic.
//!   - Multiplication: adaptive Schoolbook (< 32 limbs) / Karatsuba (>= 32 limbs, O(n^1.585)).
//!   - Division / Remainder: 1-limb fast path + Knuth Algorithm D (TAOCP Vol. 2 §4.3.1).
//!   - Exponentiation: binary exponentiation by squaring.
//!   - Decimal string conversion: base-10^9 chunked extraction (9 digits per division).

use super::{
    ARRAY_COPY, ARRAY_GET, ARRAY_LEN, ARRAY_NEW_DEFAULT, ARRAY_SET, CALL, EMPTY, END, GC, GET,
    I32, I64, REF_AS_NON_NULL, Reloc, RelocKind, SET, STRUCT_GET, STRUCT_NEW, index, int_const,
    write_reloc_index,
};

/// Identifiers of lazily emitted BigInt helper functions in a Wasm module/object.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub(super) enum BigIntHelper {
    Norm,
    FromI64,
    ToI64,
    Neg,
    CmpAbs,
    Cmp,
    AddAbs,
    SubAbs,
    Add,
    Sub,
    SliceLimbs,
    ShiftAdd,
    MulAbs,
    Mul,
    DivRem,
    Pow,
    ToString,
    Hash,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct BigIntRuntime {
    pub bigint_heap: usize,
    pub limbs_heap: usize,
    pub str_heap: usize,
    pub norm: usize,
    pub from_i64: usize,
    pub to_i64: usize,
    pub neg: usize,
    pub cmp_abs: usize,
    pub cmp: usize,
    pub add_abs: usize,
    pub sub_abs: usize,
    pub add: usize,
    pub sub: usize,
    pub slice_limbs: usize,
    pub shift_add: usize,
    pub mul_abs: usize,
    pub mul: usize,
    pub div_rem: usize,
    pub pow: usize,
    pub to_string: usize,
    pub hash: usize,
    pub any_box_heap: usize,
    pub exc_sig: usize,
    pub str_type_global: usize,
    pub str_name_global: usize,
    pub div_zero_msg: usize,
    pub rem_zero_msg: usize,
    pub range_msg: usize,
}

/// Tiny Wasm bytecode emitter that transparently writes either canonical LEBs
/// (standalone `.wasm`) or 5-byte relocatable indices (`.flpkg` objects).
struct W<'a> {
    out: &'a mut Vec<u8>,
    relocs: Option<&'a mut Vec<Reloc>>,
}

impl<'a> W<'a> {
    fn new(out: &'a mut Vec<u8>, relocs: Option<&'a mut Vec<Reloc>>) -> Self {
        Self { out, relocs }
    }
    fn op(&mut self, b: u8) { self.out.push(b); }
    fn ops(&mut self, bs: &[u8]) { self.out.extend_from_slice(bs); }
    fn i32(&mut self, v: i32) { int_const(self.out, I32, i64::from(v)); }
    fn i64(&mut self, v: i64) { int_const(self.out, I64, v); }
    fn get(&mut self, l: usize) { index(self.out, GET, l); }
    fn set(&mut self, l: usize) { index(self.out, SET, l); }
    fn tee(&mut self, l: usize) { index(self.out, 0x22, l); }
    fn call(&mut self, f: usize) {
        self.op(CALL);
        write_reloc_index(self.out, self.relocs.as_deref_mut(), RelocKind::Function, f);
    }
    fn global_get(&mut self, g: usize) {
        self.op(0x23);
        write_reloc_index(self.out, self.relocs.as_deref_mut(), RelocKind::Global, g);
    }
    fn type_u(&mut self, t: usize) {
        write_reloc_index(self.out, self.relocs.as_deref_mut(), RelocKind::TypeUnsigned, t);
    }
    fn type_s(&mut self, t: usize) {
        write_reloc_index(self.out, self.relocs.as_deref_mut(), RelocKind::TypeSigned, t);
    }
    fn arr_new_default(&mut self, t: usize) {
        self.ops(&[GC, ARRAY_NEW_DEFAULT]);
        self.type_u(t);
    }
    fn arr_get(&mut self, t: usize) {
        self.ops(&[GC, ARRAY_GET]);
        self.type_u(t);
    }
    fn arr_set(&mut self, t: usize) {
        self.ops(&[GC, ARRAY_SET]);
        self.type_u(t);
    }
    fn arr_len(&mut self) { self.ops(&[GC, ARRAY_LEN]); }
    fn arr_copy(&mut self, t: usize) {
        self.ops(&[GC, ARRAY_COPY]);
        self.type_u(t);
        self.type_u(t);
    }
    fn struct_new(&mut self, t: usize) {
        self.ops(&[GC, STRUCT_NEW]);
        self.type_u(t);
    }
    fn struct_get(&mut self, t: usize, field: usize) {
        self.ops(&[GC, STRUCT_GET]);
        self.type_u(t);
        super::uleb(self.out, field);
    }
    fn raise_msg(&mut self, rt: &BigIntRuntime, msg_global: usize) {
        self.global_get(rt.str_type_global);
        self.i64(0);
        self.global_get(msg_global);
        self.op(REF_AS_NON_NULL);
        self.global_get(rt.str_name_global);
        self.op(REF_AS_NON_NULL);
        self.struct_new(rt.any_box_heap);
        self.op(0x08); // throw
        if let Some(relocs) = self.relocs.as_deref_mut() {
            relocs.push(Reloc { offset: self.out.len(), kind: RelocKind::ExceptionTag, index: rt.exc_sig });
            super::padded_index(self.out, rt.exc_sig);
        } else {
            self.op(0);
        }
    }
    fn ref_local(&mut self, count: u8, heap: usize) {
        self.ops(&[count, 0x63]); // (ref null $heap)
        self.type_s(heap);
    }
}

pub(super) fn emit_bigint_helper(
    helper: BigIntHelper,
    out: &mut Vec<u8>,
    relocs: Option<&mut Vec<Reloc>>,
    rt: &BigIntRuntime,
) {
    let mut w = W::new(out, relocs);
    match helper {
        BigIntHelper::Norm => emit_norm(&mut w, rt),
        BigIntHelper::FromI64 => emit_from_i64(&mut w, rt),
        BigIntHelper::ToI64 => emit_to_i64(&mut w, rt),
        BigIntHelper::Neg => emit_neg(&mut w, rt),
        BigIntHelper::CmpAbs => emit_cmp_abs(&mut w, rt),
        BigIntHelper::Cmp => emit_cmp(&mut w, rt),
        BigIntHelper::AddAbs => emit_add_abs(&mut w, rt),
        BigIntHelper::SubAbs => emit_sub_abs(&mut w, rt),
        BigIntHelper::Add => emit_add(&mut w, rt),
        BigIntHelper::Sub => emit_sub(&mut w, rt),
        BigIntHelper::SliceLimbs => emit_slice_limbs(&mut w, rt),
        BigIntHelper::ShiftAdd => emit_shift_add(&mut w, rt),
        BigIntHelper::MulAbs => emit_mul_abs(&mut w, rt),
        BigIntHelper::Mul => emit_mul(&mut w, rt),
        BigIntHelper::DivRem => emit_div_rem(&mut w, rt),
        BigIntHelper::Pow => emit_pow(&mut w, rt),
        BigIntHelper::ToString => emit_to_string(&mut w, rt),
        BigIntHelper::Hash => emit_hash(&mut w, rt),
    }
}

// 1. norm(limbs: (ref $ArrU32), sign: i32) -> (ref $BigInt)
fn emit_norm(w: &mut W, rt: &BigIntRuntime) {
    // locals: 2=len(i32), 3=n(i32), 4=trimmed(ref null $ArrU32)
    w.op(2);
    w.ops(&[2, I32]);
    w.ref_local(1, rt.limbs_heap);

    w.get(0);
    w.arr_len();
    w.tee(2);
    w.set(3);

    // Strip trailing zeros
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(3);
    w.ops(&[0x45, 0x0d, 1]); // if n == 0 break
    w.get(0);
    w.get(3);
    w.i32(1);
    w.op(0x6b);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0x0d, 1]); // if limbs[n-1] != 0 break
    w.get(3);
    w.i32(1);
    w.op(0x6b);
    w.set(3);
    w.ops(&[0x0c, 0, END, END]);

    // if n == 0: sign = 0
    w.get(3);
    w.ops(&[0x45, 0x04, EMPTY]);
    w.i32(0);
    w.set(1);
    w.op(END);

    // if n == len: return struct.new(sign, limbs)
    w.get(3);
    w.get(2);
    w.ops(&[0x46, 0x04, EMPTY]);
    w.get(1);
    w.get(0);
    w.struct_new(rt.bigint_heap);
    w.ops(&[0x0f, END]);

    // trimmed = array.new_default(n); array.copy(trimmed, 0, limbs, 0, n)
    w.get(3);
    w.arr_new_default(rt.limbs_heap);
    w.tee(4);
    w.i32(0);
    w.get(0);
    w.i32(0);
    w.get(3);
    w.arr_copy(rt.limbs_heap);

    w.get(1);
    w.get(4);
    w.op(REF_AS_NON_NULL);
    w.struct_new(rt.bigint_heap);
    w.op(END);
}

// 2. from_i64(val: i64) -> (ref $BigInt)
fn emit_from_i64(w: &mut W, rt: &BigIntRuntime) {
    // locals: 1=mag(i64), 2=sign(i32), 3=lo(i32), 4=hi(i32), 5=arr(ref null $ArrU32)
    w.op(3);
    w.ops(&[1, I64, 3, I32]);
    w.ref_local(1, rt.limbs_heap);

    w.get(0);
    w.ops(&[0x50, 0x04, EMPTY]); // if val == 0
    w.i32(0);
    w.i32(0);
    w.arr_new_default(rt.limbs_heap);
    w.struct_new(rt.bigint_heap);
    w.ops(&[0x0f, END]);

    w.get(0);
    w.i64(0);
    w.op(0x53); // i64.lt_s
    w.tee(2);
    w.ops(&[0x04, I64]);
    w.i64(0);
    w.get(0);
    w.ops(&[0x7d, 0x05]); // 0 - val; else
    w.get(0);
    w.op(END);
    w.tee(1);
    w.op(0xa7); // i32.wrap_i64
    w.set(3);
    w.get(1);
    w.i64(32);
    w.ops(&[0x88, 0xa7]); // shr_u 32, wrap
    w.tee(4);
    w.ops(&[0x45, 0x04, EMPTY]); // if hi == 0
    w.i32(1);
    w.arr_new_default(rt.limbs_heap);
    w.tee(5);
    w.i32(0);
    w.get(3);
    w.arr_set(rt.limbs_heap);
    w.op(0x05);
    w.i32(2);
    w.arr_new_default(rt.limbs_heap);
    w.tee(5);
    w.i32(0);
    w.get(3);
    w.arr_set(rt.limbs_heap);
    w.get(5);
    w.i32(1);
    w.get(4);
    w.arr_set(rt.limbs_heap);
    w.op(END);

    w.get(2);
    w.get(5);
    w.op(REF_AS_NON_NULL);
    w.struct_new(rt.bigint_heap);
    w.op(END);
}

// 3. to_i64(b: (ref $BigInt)) -> i64
fn emit_to_i64(w: &mut W, rt: &BigIntRuntime) {
    // locals: 1=limbs(ref null $ArrU32), 2=len(i32), 3=sign(i32), 4=mag(i64)
    w.op(3);
    w.ref_local(1, rt.limbs_heap);
    w.ops(&[2, I32, 1, I64]);

    w.get(0);
    w.struct_get(rt.bigint_heap, 0);
    w.set(3);
    w.get(0);
    w.struct_get(rt.bigint_heap, 1);
    w.tee(1);
    w.arr_len();
    w.tee(2);
    w.ops(&[0x45, 0x04, EMPTY]);
    w.i64(0);
    w.ops(&[0x0f, END]);

    w.get(2);
    w.i32(2);
    w.ops(&[0x4b, 0x04, EMPTY]); // len > 2 -> range error
    w.raise_msg(rt, rt.range_msg);
    w.op(END);

    w.get(1);
    w.i32(0);
    w.arr_get(rt.limbs_heap);
    w.op(0xad); // i64.extend_i32_u
    w.set(4);
    w.get(2);
    w.i32(2);
    w.ops(&[0x46, 0x04, EMPTY]);
    w.get(4);
    w.get(1);
    w.i32(1);
    w.arr_get(rt.limbs_heap);
    w.op(0xad);
    w.i64(32);
    w.ops(&[0x86, 0x84]); // shl 32, or
    w.set(4);
    w.op(END);

    w.get(3);
    w.ops(&[0x04, I64]);
    // negative: mag <= 0x8000_0000_0000_0000
    w.get(4);
    w.i64(i64::MIN);
    w.ops(&[0x56, 0x04, EMPTY]); // gt_u
    w.raise_msg(rt, rt.range_msg);
    w.op(END);
    w.i64(0);
    w.get(4);
    w.ops(&[0x7d, 0x05]);
    // positive: mag <= 0x7FFF_FFFF_FFFF_FFFF
    w.get(4);
    w.i64(i64::MAX);
    w.ops(&[0x56, 0x04, EMPTY]); // gt_u
    w.raise_msg(rt, rt.range_msg);
    w.op(END);
    w.get(4);
    w.ops(&[END, END]);
}

// 4. neg(a: (ref $BigInt)) -> (ref $BigInt)
fn emit_neg(w: &mut W, rt: &BigIntRuntime) {
    w.op(0);
    w.get(0);
    w.struct_get(rt.bigint_heap, 1);
    w.arr_len();
    w.ops(&[0x45, 0x04, EMPTY]);
    w.get(0);
    w.ops(&[0x0f, END]);
    w.get(0);
    w.struct_get(rt.bigint_heap, 0);
    w.i32(1);
    w.op(0x73); // xor 1
    w.get(0);
    w.struct_get(rt.bigint_heap, 1);
    w.struct_new(rt.bigint_heap);
    w.op(END);
}

// 5. cmp_abs(a: (ref $ArrU32), b: (ref $ArrU32)) -> i32 (-1, 0, +1)
fn emit_cmp_abs(w: &mut W, rt: &BigIntRuntime) {
    // locals: 2=la(i32), 3=lb(i32), 4=i(i32), 5=va(i32), 6=vb(i32)
    w.ops(&[1, 5, I32]);
    w.get(0);
    w.arr_len();
    w.set(2);
    w.get(1);
    w.arr_len();
    w.set(3);
    w.get(2);
    w.get(3);
    w.ops(&[0x49, 0x04, EMPTY]); // la < lb
    w.i32(-1);
    w.ops(&[0x0f, END]);
    w.get(2);
    w.get(3);
    w.ops(&[0x4b, 0x04, EMPTY]); // la > lb
    w.i32(1);
    w.ops(&[0x0f, END]);

    w.get(2);
    w.set(4);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(4);
    w.ops(&[0x45, 0x0d, 1]);
    w.get(4);
    w.i32(1);
    w.op(0x6b);
    w.set(4);
    w.get(0);
    w.get(4);
    w.arr_get(rt.limbs_heap);
    w.set(5);
    w.get(1);
    w.get(4);
    w.arr_get(rt.limbs_heap);
    w.set(6);
    w.get(5);
    w.get(6);
    w.ops(&[0x49, 0x04, EMPTY]); // lt_u
    w.i32(-1);
    w.ops(&[0x0f, END]);
    w.get(5);
    w.get(6);
    w.ops(&[0x4b, 0x04, EMPTY]); // gt_u
    w.i32(1);
    w.ops(&[0x0f, END]);
    w.ops(&[0x0c, 0, END, END]);
    w.i32(0);
    w.op(END);
}

// 6. cmp(a: (ref $BigInt), b: (ref $BigInt)) -> i32 (-1, 0, +1)
fn emit_cmp(w: &mut W, rt: &BigIntRuntime) {
    // locals: 2=sa(i32), 3=sb(i32), 4=c(i32)
    w.ops(&[1, 3, I32]);
    w.get(0);
    w.struct_get(rt.bigint_heap, 0);
    w.set(2);
    w.get(1);
    w.struct_get(rt.bigint_heap, 0);
    w.set(3);
    w.get(2);
    w.get(3);
    w.ops(&[0x47, 0x04, EMPTY]); // sa != sb
    w.get(2);
    w.ops(&[0x04, I32]);
    w.i32(-1);
    w.op(0x05);
    w.i32(1);
    w.ops(&[END, 0x0f, END]);

    w.get(0);
    w.struct_get(rt.bigint_heap, 1);
    w.get(1);
    w.struct_get(rt.bigint_heap, 1);
    w.call(rt.cmp_abs);
    w.set(4);
    w.get(2);
    w.ops(&[0x04, I32]);
    w.i32(0);
    w.get(4);
    w.ops(&[0x6b, 0x05]);
    w.get(4);
    w.ops(&[END, END]);
}

// 7. add_abs(a: (ref $ArrU32), b: (ref $ArrU32)) -> (ref $ArrU32)
fn emit_add_abs(w: &mut W, rt: &BigIntRuntime) {
    // locals: 2=la, 3=lb, 4=maxl, 5=i, 6=carry(i64), 7=sum(i64), 8=out(ref null), 9=trim(ref null)
    w.op(3);
    w.ops(&[4, I32, 2, I64]);
    w.ref_local(2, rt.limbs_heap);

    w.get(0);
    w.arr_len();
    w.set(2);
    w.get(1);
    w.arr_len();
    w.set(3);
    w.get(2);
    w.get(3);
    w.get(2);
    w.get(3);
    w.ops(&[0x4b, 0x1b]); // maxl = la > lb ? la : lb
    w.tee(4);
    w.i32(1);
    w.op(0x6a);
    w.arr_new_default(rt.limbs_heap);
    w.set(8);

    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(5);
    w.get(4);
    w.ops(&[0x4f, 0x0d, 1]); // i >= maxl
    w.get(6); // carry
    w.get(5);
    w.get(2);
    w.ops(&[0x49, 0x04, I64]);
    w.get(0);
    w.get(5);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0xad, 0x05]);
    w.i64(0);
    w.ops(&[END, 0x7c]); // + a[i]
    w.get(5);
    w.get(3);
    w.ops(&[0x49, 0x04, I64]);
    w.get(1);
    w.get(5);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0xad, 0x05]);
    w.i64(0);
    w.ops(&[END, 0x7c]); // + b[i]
    w.tee(7);
    w.i64(32);
    w.op(0x88); // carry = sum >>> 32
    w.set(6);
    w.get(8);
    w.get(5);
    w.get(7);
    w.op(0xa7);
    w.arr_set(rt.limbs_heap);
    w.get(5);
    w.i32(1);
    w.op(0x6a);
    w.set(5);
    w.ops(&[0x0c, 0, END, END]);

    w.get(6);
    w.i64(0);
    w.ops(&[0x52, 0x04, EMPTY]); // carry != 0
    w.get(8);
    w.get(4);
    w.get(6);
    w.op(0xa7);
    w.arr_set(rt.limbs_heap);
    w.get(8);
    w.ops(&[REF_AS_NON_NULL, 0x0f, END]);

    // Trim to maxl
    w.get(4);
    w.arr_new_default(rt.limbs_heap);
    w.tee(9);
    w.i32(0);
    w.get(8);
    w.i32(0);
    w.get(4);
    w.arr_copy(rt.limbs_heap);
    w.get(9);
    w.ops(&[REF_AS_NON_NULL, END]);
}

// 8. sub_abs(a: (ref $ArrU32), b: (ref $ArrU32)) -> (ref $ArrU32) (assumes |a| >= |b|)
fn emit_sub_abs(w: &mut W, rt: &BigIntRuntime) {
    // locals: 2=la, 3=lb, 4=i, 5=n, 6=borrow(i64), 7=diff(i64), 8=out(ref null), 9=trim(ref null)
    w.op(3);
    w.ops(&[4, I32, 2, I64]);
    w.ref_local(2, rt.limbs_heap);

    w.get(0);
    w.arr_len();
    w.tee(2);
    w.arr_new_default(rt.limbs_heap);
    w.set(8);
    w.get(1);
    w.arr_len();
    w.set(3);

    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(4);
    w.get(2);
    w.ops(&[0x4f, 0x0d, 1]);
    w.get(0);
    w.get(4);
    w.arr_get(rt.limbs_heap);
    w.op(0xad);
    w.get(4);
    w.get(3);
    w.ops(&[0x49, 0x04, I64]);
    w.get(1);
    w.get(4);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0xad, 0x05]);
    w.i64(0);
    w.ops(&[END, 0x7d]); // a[i] - b[i]
    w.get(6);
    w.op(0x7d); // - borrow
    w.tee(7);
    w.i64(63);
    w.op(0x88); // new borrow = diff >>> 63
    w.set(6);
    w.get(8);
    w.get(4);
    w.get(7);
    w.op(0xa7);
    w.arr_set(rt.limbs_heap);
    w.get(4);
    w.i32(1);
    w.op(0x6a);
    w.set(4);
    w.ops(&[0x0c, 0, END, END]);

    // Strip trailing zeros
    w.get(2);
    w.set(5);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(5);
    w.ops(&[0x45, 0x0d, 1]);
    w.get(8);
    w.get(5);
    w.i32(1);
    w.op(0x6b);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0x0d, 1]);
    w.get(5);
    w.i32(1);
    w.op(0x6b);
    w.set(5);
    w.ops(&[0x0c, 0, END, END]);

    w.get(5);
    w.get(2);
    w.ops(&[0x46, 0x04, EMPTY]);
    w.get(8);
    w.ops(&[REF_AS_NON_NULL, 0x0f, END]);

    w.get(5);
    w.arr_new_default(rt.limbs_heap);
    w.tee(9);
    w.i32(0);
    w.get(8);
    w.i32(0);
    w.get(5);
    w.arr_copy(rt.limbs_heap);
    w.get(9);
    w.ops(&[REF_AS_NON_NULL, END]);
}

// 9. add(a: (ref $BigInt), b: (ref $BigInt)) -> (ref $BigInt)
fn emit_add(w: &mut W, rt: &BigIntRuntime) {
    // locals: 2=sa, 3=sb, 4=c, 5=la(ref null), 6=lb(ref null)
    w.op(2);
    w.ops(&[3, I32]);
    w.ref_local(2, rt.limbs_heap);

    w.get(0);
    w.struct_get(rt.bigint_heap, 0);
    w.set(2);
    w.get(1);
    w.struct_get(rt.bigint_heap, 0);
    w.set(3);
    w.get(0);
    w.struct_get(rt.bigint_heap, 1);
    w.set(5);
    w.get(1);
    w.struct_get(rt.bigint_heap, 1);
    w.set(6);

    w.get(2);
    w.get(3);
    w.ops(&[0x46, 0x04, EMPTY]);
    w.get(5);
    w.op(REF_AS_NON_NULL);
    w.get(6);
    w.op(REF_AS_NON_NULL);
    w.call(rt.add_abs);
    w.get(2);
    w.call(rt.norm);
    w.ops(&[0x0f, END]);

    w.get(5);
    w.op(REF_AS_NON_NULL);
    w.get(6);
    w.op(REF_AS_NON_NULL);
    w.call(rt.cmp_abs);
    w.tee(4);
    w.ops(&[0x45, 0x04, EMPTY]);
    w.i32(0);
    w.i32(0);
    w.arr_new_default(rt.limbs_heap);
    w.struct_new(rt.bigint_heap);
    w.ops(&[0x0f, END]);

    w.get(4);
    w.i32(0);
    w.ops(&[0x4a, 0x04, EMPTY]); // c > 0
    w.get(5);
    w.op(REF_AS_NON_NULL);
    w.get(6);
    w.op(REF_AS_NON_NULL);
    w.call(rt.sub_abs);
    w.get(2);
    w.call(rt.norm);
    w.ops(&[0x0f, END]);

    w.get(6);
    w.op(REF_AS_NON_NULL);
    w.get(5);
    w.op(REF_AS_NON_NULL);
    w.call(rt.sub_abs);
    w.get(3);
    w.call(rt.norm);
    w.op(END);
}

// 10. sub(a: (ref $BigInt), b: (ref $BigInt)) -> (ref $BigInt)
fn emit_sub(w: &mut W, rt: &BigIntRuntime) {
    w.op(0);
    w.get(0);
    w.get(1);
    w.call(rt.neg);
    w.call(rt.add);
    w.op(END);
}

// 11. slice_limbs(src: (ref $ArrU32), start: i32, end: i32) -> (ref $ArrU32) (trimmed)
fn emit_slice_limbs(w: &mut W, rt: &BigIntRuntime) {
    // locals: 3=len(i32), 4=out(ref null)
    w.op(2);
    w.ops(&[1, I32]);
    w.ref_local(1, rt.limbs_heap);

    w.get(0);
    w.arr_len();
    w.set(3);
    // Clamp end to len
    w.get(2);
    w.get(3);
    w.ops(&[0x4b, 0x04, EMPTY]);
    w.get(3);
    w.set(2);
    w.op(END);
    // If start >= end: return empty
    w.get(1);
    w.get(2);
    w.ops(&[0x4f, 0x04, EMPTY]);
    w.i32(0);
    w.arr_new_default(rt.limbs_heap);
    w.ops(&[0x0f, END]);
    // Strip trailing zeros in [start..end)
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(2);
    w.get(1);
    w.ops(&[0x4d, 0x0d, 1]); // end <= start
    w.get(0);
    w.get(2);
    w.i32(1);
    w.op(0x6b);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0x0d, 1]);
    w.get(2);
    w.i32(1);
    w.op(0x6b);
    w.set(2);
    w.ops(&[0x0c, 0, END, END]);

    w.get(2);
    w.get(1);
    w.op(0x6b);
    w.tee(3);
    w.arr_new_default(rt.limbs_heap);
    w.tee(4);
    w.i32(0);
    w.get(0);
    w.get(1);
    w.get(3);
    w.arr_copy(rt.limbs_heap);
    w.get(4);
    w.ops(&[REF_AS_NON_NULL, END]);
}

// 12. shift_add(dst: (ref $ArrU32), src: (ref $ArrU32), shift: i32) -> unit
// Adds src * (2^32)^shift into dst in place (dst must have enough room).
fn emit_shift_add(w: &mut W, rt: &BigIntRuntime) {
    // locals: 3=len, 4=i, 5=idx, 6=carry(i64), 7=sum(i64)
    w.ops(&[2, 3, I32, 2, I64]);
    w.get(1);
    w.arr_len();
    w.set(3);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(4);
    w.get(3);
    w.ops(&[0x4f, 0x0d, 1]);
    w.get(2);
    w.get(4);
    w.op(0x6a);
    w.set(5);
    w.get(0);
    w.get(5);
    w.arr_get(rt.limbs_heap);
    w.op(0xad);
    w.get(1);
    w.get(4);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0xad, 0x7c]);
    w.get(6);
    w.op(0x7c);
    w.tee(7);
    w.i64(32);
    w.op(0x88);
    w.set(6);
    w.get(0);
    w.get(5);
    w.get(7);
    w.op(0xa7);
    w.arr_set(rt.limbs_heap);
    w.get(4);
    w.i32(1);
    w.op(0x6a);
    w.set(4);
    w.ops(&[0x0c, 0, END, END]);

    // Propagate remaining carry
    w.get(2);
    w.get(3);
    w.op(0x6a);
    w.set(5);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(6);
    w.ops(&[0x50, 0x0d, 1]);
    w.get(0);
    w.get(5);
    w.arr_get(rt.limbs_heap);
    w.op(0xad);
    w.get(6);
    w.op(0x7c);
    w.tee(7);
    w.i64(32);
    w.op(0x88);
    w.set(6);
    w.get(0);
    w.get(5);
    w.get(7);
    w.op(0xa7);
    w.arr_set(rt.limbs_heap);
    w.get(5);
    w.i32(1);
    w.op(0x6a);
    w.set(5);
    w.ops(&[0x0c, 0, END, END, END]);
}

// 13. mul_abs(a: (ref $ArrU32), b: (ref $ArrU32)) -> (ref $ArrU32)
// Adaptive Schoolbook (< 32 limbs) + Karatsuba (>= 32 limbs)!
fn emit_mul_abs(w: &mut W, rt: &BigIntRuntime) {
    // locals:
    // i32: 2=la, 3=lb, 4=i, 5=j, 6=m/n
    // i64: 7=ai, 8=carry, 9=prod
    // refs: 10=out, 11=a0, 12=a1, 13=b0, 14=b1, 15=z0, 16=z2, 17=z1
    w.op(3);
    w.ops(&[5, I32, 3, I64]);
    w.ref_local(8, rt.limbs_heap);

    w.get(0);
    w.arr_len();
    w.set(2);
    w.get(1);
    w.arr_len();
    w.set(3);
    w.get(2);
    w.op(0x45);
    w.get(3);
    w.ops(&[0x45, 0x72, 0x04, EMPTY]);
    w.i32(0);
    w.arr_new_default(rt.limbs_heap);
    w.ops(&[0x0f, END]);

    // If la >= 32 && lb >= 32: Karatsuba!
    w.get(2);
    w.i32(32);
    w.op(0x4f); // ge_u
    w.get(3);
    w.i32(32);
    w.ops(&[0x4f, 0x71, 0x04, EMPTY]);
    // m = (max(la, lb) + 1) >> 1
    w.get(2);
    w.get(3);
    w.get(2);
    w.get(3);
    w.ops(&[0x4b, 0x1b]);
    w.i32(1);
    w.op(0x6a);
    w.i32(1);
    w.op(0x76); // shr_u 1
    w.set(6);

    w.get(0); w.i32(0); w.get(6); w.call(rt.slice_limbs); w.set(11); // a0
    w.get(0); w.get(6); w.get(2); w.call(rt.slice_limbs); w.set(12); // a1
    w.get(1); w.i32(0); w.get(6); w.call(rt.slice_limbs); w.set(13); // b0
    w.get(1); w.get(6); w.get(3); w.call(rt.slice_limbs); w.set(14); // b1

    // z0 = a0 * b0
    w.get(11); w.op(REF_AS_NON_NULL);
    w.get(13); w.op(REF_AS_NON_NULL);
    w.call(rt.mul_abs);
    w.set(15);
    // z2 = a1 * b1
    w.get(12); w.op(REF_AS_NON_NULL);
    w.get(14); w.op(REF_AS_NON_NULL);
    w.call(rt.mul_abs);
    w.set(16);
    // z1 = (a0 + a1) * (b0 + b1) - z0 - z2
    w.get(11); w.op(REF_AS_NON_NULL);
    w.get(12); w.op(REF_AS_NON_NULL);
    w.call(rt.add_abs);
    w.get(13); w.op(REF_AS_NON_NULL);
    w.get(14); w.op(REF_AS_NON_NULL);
    w.call(rt.add_abs);
    w.call(rt.mul_abs);
    w.get(15); w.op(REF_AS_NON_NULL);
    w.call(rt.sub_abs);
    w.get(16); w.op(REF_AS_NON_NULL);
    w.call(rt.sub_abs);
    w.set(17);

    // out = zeroed(la + lb)
    w.get(2); w.get(3); w.op(0x6a);
    w.arr_new_default(rt.limbs_heap);
    w.set(10);
    // out += z0 << 0; out += z1 << m; out += z2 << 2m
    w.get(10); w.op(REF_AS_NON_NULL); w.get(15); w.op(REF_AS_NON_NULL); w.i32(0); w.call(rt.shift_add);
    w.get(10); w.op(REF_AS_NON_NULL); w.get(17); w.op(REF_AS_NON_NULL); w.get(6); w.call(rt.shift_add);
    w.get(10); w.op(REF_AS_NON_NULL); w.get(16); w.op(REF_AS_NON_NULL);
    w.get(6); w.get(6); w.op(0x6a);
    w.call(rt.shift_add);
    w.get(10); w.op(REF_AS_NON_NULL); w.i32(0); w.get(2); w.get(3); w.op(0x6a);
    w.call(rt.slice_limbs);
    w.ops(&[0x0f, END]);

    // Schoolbook O(la * lb)
    w.get(2);
    w.get(3);
    w.op(0x6a);
    w.arr_new_default(rt.limbs_heap);
    w.set(10);

    w.ops(&[0x02, EMPTY, 0x03, EMPTY]); // outer i loop
    w.get(4);
    w.get(2);
    w.ops(&[0x4f, 0x0d, 1]);
    w.get(0);
    w.get(4);
    w.arr_get(rt.limbs_heap);
    w.op(0xad);
    w.set(7); // ai
    w.i64(0);
    w.set(8); // carry
    w.i32(0);
    w.set(5); // j
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]); // inner j loop
    w.get(5);
    w.get(3);
    w.ops(&[0x4f, 0x0d, 1]);
    w.get(7);
    w.get(1);
    w.get(5);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0xad, 0x7e]); // ai * b[j]
    w.get(10);
    w.get(4);
    w.get(5);
    w.op(0x6a);
    w.arr_get(rt.limbs_heap);
    w.ops(&[0xad, 0x7c]); // + out[i+j]
    w.get(8);
    w.op(0x7c); // + carry
    w.tee(9);
    w.i64(32);
    w.op(0x88);
    w.set(8);
    w.get(10);
    w.get(4);
    w.get(5);
    w.op(0x6a);
    w.get(9);
    w.op(0xa7);
    w.arr_set(rt.limbs_heap);
    w.get(5);
    w.i32(1);
    w.op(0x6a);
    w.set(5);
    w.ops(&[0x0c, 0, END, END]);

    w.get(10);
    w.get(4);
    w.get(3);
    w.op(0x6a);
    w.get(8);
    w.op(0xa7);
    w.arr_set(rt.limbs_heap);
    w.get(4);
    w.i32(1);
    w.op(0x6a);
    w.set(4);
    w.ops(&[0x0c, 0, END, END]);

    w.get(10);
    w.op(REF_AS_NON_NULL);
    w.i32(0);
    w.get(2);
    w.get(3);
    w.op(0x6a);
    w.call(rt.slice_limbs);
    w.op(END);
}

// 14. mul(a: (ref $BigInt), b: (ref $BigInt)) -> (ref $BigInt)
fn emit_mul(w: &mut W, rt: &BigIntRuntime) {
    w.op(0);
    w.get(0);
    w.struct_get(rt.bigint_heap, 1);
    w.get(1);
    w.struct_get(rt.bigint_heap, 1);
    w.call(rt.mul_abs);
    w.get(0);
    w.struct_get(rt.bigint_heap, 0);
    w.get(1);
    w.struct_get(rt.bigint_heap, 0);
    w.op(0x73); // sign_a ^ sign_b
    w.call(rt.norm);
    w.op(END);
}

// 15. div_rem(a: (ref $BigInt), b: (ref $BigInt), want_rem: i32) -> (ref $BigInt)
// 1-limb fast path + full Knuth Algorithm D (TAOCP Vol. 2 §4.3.1)!
fn emit_div_rem(w: &mut W, rt: &BigIntRuntime) {
    // locals:
    // i32: 3=sa, 4=sb, 5=m, 6=n, 7=i, 8=j, 9=s(shift), 10=rs(32-s)
    // i64: 11=d/v1, 12=rem/v2, 13=qhat, 14=rhat, 15=t/num, 16=k(signed borrow/carry)
    // refs: 17=la, 18=lb, 19=un, 20=vn, 21=q
    w.op(3);
    w.ops(&[8, I32, 6, I64]);
    w.ref_local(5, rt.limbs_heap);

    w.get(0); w.struct_get(rt.bigint_heap, 0); w.set(3);
    w.get(1); w.struct_get(rt.bigint_heap, 0); w.set(4);
    w.get(0); w.struct_get(rt.bigint_heap, 1); w.tee(17); w.arr_len(); w.set(5);
    w.get(1); w.struct_get(rt.bigint_heap, 1); w.tee(18); w.arr_len(); w.set(6);

    // Check division by zero
    w.get(6);
    w.ops(&[0x45, 0x04, EMPTY]);
    w.get(2);
    w.ops(&[0x04, EMPTY]);
    w.raise_msg(rt, rt.rem_zero_msg);
    w.op(0x05);
    w.raise_msg(rt, rt.div_zero_msg);
    w.ops(&[END, END]);

    // If |a| < |b|: q = 0, rem = a
    w.get(17); w.op(REF_AS_NON_NULL);
    w.get(18); w.op(REF_AS_NON_NULL);
    w.call(rt.cmp_abs);
    w.i32(0);
    w.ops(&[0x48, 0x04, EMPTY]); // lt_s 0
    w.get(2);
    w.ops(&[0x04, EMPTY]);
    w.get(0);
    w.ops(&[0x0f, END]);
    w.i32(0);
    w.i32(0);
    w.arr_new_default(rt.limbs_heap);
    w.struct_new(rt.bigint_heap);
    w.ops(&[0x0f, END]);

    // Fast path: 1-limb divisor (n == 1)
    w.get(6);
    w.i32(1);
    w.ops(&[0x46, 0x04, EMPTY]);
    w.get(18); w.i32(0); w.arr_get(rt.limbs_heap); w.op(0xad); w.set(11); // d
    w.get(5); w.arr_new_default(rt.limbs_heap); w.set(21); // q
    w.i64(0); w.set(12); // rem = 0
    w.get(5); w.set(7); // i = m
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(7); w.ops(&[0x45, 0x0d, 1]);
    w.get(7); w.i32(1); w.op(0x6b); w.set(7);
    w.get(12); w.i64(32); w.op(0x86);
    w.get(17); w.get(7); w.arr_get(rt.limbs_heap); w.ops(&[0xad, 0x84]); // cur
    w.tee(15);
    w.get(11); w.op(0x80); // cur / d
    w.set(13);
    w.get(21); w.get(7); w.get(13); w.op(0xa7); w.arr_set(rt.limbs_heap);
    w.get(15); w.get(13); w.get(11); w.ops(&[0x7e, 0x7d]); // rem = cur - q*d
    w.set(12);
    w.ops(&[0x0c, 0, END, END]);

    w.get(2);
    w.ops(&[0x04, EMPTY]);
    // return rem with sign_a
    w.i32(1); w.arr_new_default(rt.limbs_heap); w.tee(19);
    w.i32(0); w.get(12); w.op(0xa7); w.arr_set(rt.limbs_heap);
    w.get(19); w.op(REF_AS_NON_NULL); w.get(3); w.call(rt.norm);
    w.ops(&[0x0f, END]);
    w.get(21); w.op(REF_AS_NON_NULL); w.get(3); w.get(4); w.op(0x73); w.call(rt.norm);
    w.ops(&[0x0f, END]);

    // Knuth Algorithm D (n >= 2, m >= n)
    // D1: Normalize by s = clz(lb[n-1])
    w.get(18); w.get(6); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap);
    w.op(0x67); // i32.clz
    w.set(9); // s
    w.i32(32); w.get(9); w.op(0x6b); w.set(10); // rs = 32 - s

    // Allocate vn[n], un[m+1], q[m-n+1]
    w.get(6); w.arr_new_default(rt.limbs_heap); w.set(20);
    w.get(5); w.i32(1); w.op(0x6a); w.arr_new_default(rt.limbs_heap); w.set(19);
    w.get(5); w.get(6); w.op(0x6b); w.i32(1); w.op(0x6a); w.arr_new_default(rt.limbs_heap); w.set(21);

    w.get(9);
    w.ops(&[0x45, 0x04, EMPTY]); // if s == 0: direct copy
    w.get(20); w.i32(0); w.get(18); w.i32(0); w.get(6); w.arr_copy(rt.limbs_heap);
    w.get(19); w.i32(0); w.get(17); w.i32(0); w.get(5); w.arr_copy(rt.limbs_heap);
    w.op(0x05); // else: shift left by s
    // vn[i] = (lb[i] << s) | (lb[i-1] >>> rs)
    w.get(6); w.i32(1); w.op(0x6b); w.set(7);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(7); w.ops(&[0x45, 0x0d, 1]);
    w.get(20); w.get(7);
    w.get(18); w.get(7); w.arr_get(rt.limbs_heap); w.get(9); w.op(0x74);
    w.get(18); w.get(7); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap); w.get(10); w.ops(&[0x76, 0x72]);
    w.arr_set(rt.limbs_heap);
    w.get(7); w.i32(1); w.op(0x6b); w.set(7);
    w.ops(&[0x0c, 0, END, END]);
    w.get(20); w.i32(0); w.get(18); w.i32(0); w.arr_get(rt.limbs_heap); w.get(9); w.op(0x74); w.arr_set(rt.limbs_heap);
    // un[m] = la[m-1] >>> rs
    w.get(19); w.get(5); w.get(17); w.get(5); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap); w.get(10); w.op(0x76); w.arr_set(rt.limbs_heap);
    w.get(5); w.i32(1); w.op(0x6b); w.set(7);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(7); w.ops(&[0x45, 0x0d, 1]);
    w.get(19); w.get(7);
    w.get(17); w.get(7); w.arr_get(rt.limbs_heap); w.get(9); w.op(0x74);
    w.get(17); w.get(7); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap); w.get(10); w.ops(&[0x76, 0x72]);
    w.arr_set(rt.limbs_heap);
    w.get(7); w.i32(1); w.op(0x6b); w.set(7);
    w.ops(&[0x0c, 0, END, END]);
    w.get(19); w.i32(0); w.get(17); w.i32(0); w.arr_get(rt.limbs_heap); w.get(9); w.op(0x74); w.arr_set(rt.limbs_heap);
    w.op(END);

    // Cache v1 = vn[n-1], v2 = vn[n-2]
    w.get(20); w.get(6); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap); w.op(0xad); w.set(11);
    w.get(20); w.get(6); w.i32(2); w.op(0x6b); w.arr_get(rt.limbs_heap); w.op(0xad); w.set(12);

    // D2: Main loop j = m - n down to 0
    w.get(5); w.get(6); w.op(0x6b); w.set(8);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(8); w.i32(0); w.ops(&[0x48, 0x0d, 1]); // j < 0 -> done

    // D3: Estimate qhat = ((un[j+n] << 32) | un[j+n-1]) / v1
    w.get(19); w.get(8); w.get(6); w.op(0x6a); w.arr_get(rt.limbs_heap); w.op(0xad);
    w.i64(32); w.op(0x86);
    w.get(19); w.get(8); w.get(6); w.op(0x6a); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap); w.ops(&[0xad, 0x84]);
    w.tee(15);
    w.get(11); w.op(0x80); // qhat = num / v1
    w.set(13);
    w.get(15); w.get(13); w.get(11); w.ops(&[0x7e, 0x7d]); // rhat = num - qhat * v1
    w.set(14);

    // Refine qhat while qhat >= 2^32 || qhat * v2 > (rhat << 32) | un[j+n-2]
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(13); w.i64(0x1_0000_0000); w.op(0x5a); // qhat >= 2^32 (i64.ge_u)
    w.get(13); w.get(12); w.op(0x7e); // qhat * v2
    w.get(14); w.i64(32); w.op(0x86);
    w.get(19); w.get(8); w.get(6); w.op(0x6a); w.i32(2); w.op(0x6b); w.arr_get(rt.limbs_heap); w.ops(&[0xad, 0x84]);
    w.ops(&[0x56, 0x72, 0x45, 0x0d, 1]); // !(cond) -> break
    w.get(13); w.i64(1); w.op(0x7d); w.set(13);
    w.get(14); w.get(11); w.op(0x7c); w.tee(14);
    w.i64(0x1_0000_0000); w.ops(&[0x5a, 0x0d, 1]); // if rhat >= 2^32 (i64.ge_u) break
    w.ops(&[0x0c, 0, END, END]);

    // D4: Multiply and subtract un[j..j+n] -= qhat * vn[0..n]
    w.i64(0); w.set(16); // k (signed carry/borrow)
    w.i32(0); w.set(7); // i = 0
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(7); w.get(6); w.ops(&[0x4f, 0x0d, 1]);
    // p = qhat * vn[i]
    w.get(13); w.get(20); w.get(7); w.arr_get(rt.limbs_heap); w.ops(&[0xad, 0x7e]);
    w.set(15); // p
    // t = un[j+i] - k - (p & 0xFFFF_FFFF)
    w.get(19); w.get(8); w.get(7); w.op(0x6a); w.arr_get(rt.limbs_heap); w.op(0xad);
    w.get(16); w.op(0x7d);
    w.get(15); w.i64(0xFFFF_FFFF); w.ops(&[0x83, 0x7d]);
    w.set(14); // reuse rhat as t
    w.get(19); w.get(8); w.get(7); w.op(0x6a); w.get(14); w.op(0xa7); w.arr_set(rt.limbs_heap);
    // k = (p >>> 32) - (t >> 32)  (arithmetic shift!)
    w.get(15); w.i64(32); w.op(0x88);
    w.get(14); w.i64(32); w.ops(&[0x87, 0x7d]);
    w.set(16);
    w.get(7); w.i32(1); w.op(0x6a); w.set(7);
    w.ops(&[0x0c, 0, END, END]);

    // Final limb un[j+n] -= k
    w.get(19); w.get(8); w.get(6); w.op(0x6a); w.arr_get(rt.limbs_heap); w.op(0xad);
    w.get(16); w.op(0x7d);
    w.set(14); // t
    w.get(19); w.get(8); w.get(6); w.op(0x6a); w.get(14); w.op(0xa7); w.arr_set(rt.limbs_heap);

    // D5/D6: Store q[j] = qhat; if t < 0, decrement q[j] and add vn back
    w.get(21); w.get(8); w.get(13); w.op(0xa7); w.arr_set(rt.limbs_heap);
    w.get(14); w.i64(0); w.ops(&[0x53, 0x04, EMPTY]); // t < 0 (signed)
    w.get(21); w.get(8); w.get(13); w.i64(1); w.ops(&[0x7d, 0xa7]); w.arr_set(rt.limbs_heap);
    w.i64(0); w.set(16);
    w.i32(0); w.set(7);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(7); w.get(6); w.ops(&[0x4f, 0x0d, 1]);
    w.get(19); w.get(8); w.get(7); w.op(0x6a); w.arr_get(rt.limbs_heap); w.op(0xad);
    w.get(20); w.get(7); w.arr_get(rt.limbs_heap); w.ops(&[0xad, 0x7c]);
    w.get(16); w.op(0x7c);
    w.tee(14);
    w.i64(32); w.op(0x88); w.set(16);
    w.get(19); w.get(8); w.get(7); w.op(0x6a); w.get(14); w.op(0xa7); w.arr_set(rt.limbs_heap);
    w.get(7); w.i32(1); w.op(0x6a); w.set(7);
    w.ops(&[0x0c, 0, END, END]);
    w.get(19); w.get(8); w.get(6); w.op(0x6a);
    w.get(19); w.get(8); w.get(6); w.op(0x6a); w.arr_get(rt.limbs_heap); w.get(16); w.ops(&[0xa7, 0x6a]);
    w.arr_set(rt.limbs_heap);
    w.op(END);

    // j -= 1
    w.get(8); w.i32(1); w.op(0x6b); w.set(8);
    w.ops(&[0x0c, 0, END, END]);

    // If want_rem == 0: return norm(q, sa ^ sb)
    w.get(2);
    w.ops(&[0x45, 0x04, EMPTY]);
    w.get(21); w.op(REF_AS_NON_NULL); w.get(3); w.get(4); w.op(0x73); w.call(rt.norm);
    w.ops(&[0x0f, END]);

    // D8: Unnormalize remainder rem[0..n] = un[0..n] >> s
    w.get(6); w.arr_new_default(rt.limbs_heap); w.set(20); // reuse vn local as rem
    w.get(9);
    w.ops(&[0x45, 0x04, EMPTY]);
    w.get(20); w.i32(0); w.get(19); w.i32(0); w.get(6); w.arr_copy(rt.limbs_heap);
    w.op(0x05);
    w.i32(0); w.set(7);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(7); w.get(6); w.i32(1); w.op(0x6b); w.ops(&[0x4f, 0x0d, 1]);
    w.get(20); w.get(7);
    w.get(19); w.get(7); w.arr_get(rt.limbs_heap); w.get(9); w.op(0x76);
    w.get(19); w.get(7); w.i32(1); w.op(0x6a); w.arr_get(rt.limbs_heap); w.get(10); w.ops(&[0x74, 0x72]);
    w.arr_set(rt.limbs_heap);
    w.get(7); w.i32(1); w.op(0x6a); w.set(7);
    w.ops(&[0x0c, 0, END, END]);
    w.get(20); w.get(6); w.i32(1); w.op(0x6b);
    w.get(19); w.get(6); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap); w.get(9); w.op(0x76);
    w.arr_set(rt.limbs_heap);
    w.op(END);

    w.get(20); w.op(REF_AS_NON_NULL); w.get(3); w.call(rt.norm);
    w.op(END);
}

// 16. pow(base: (ref $BigInt), exp: i64) -> (ref $BigInt)
fn emit_pow(w: &mut W, rt: &BigIntRuntime) {
    // locals: 2=res(ref null $BigInt), 3=cur(ref null $BigInt)
    w.op(1);
    w.ref_local(2, rt.bigint_heap);

    // Reject negative exponents and exponents > u32::MAX cleanly.
    w.get(1);
    w.i64(32);
    w.op(0x88); // i64.shr_u
    w.i64(0);
    w.ops(&[0x52, 0x04, EMPTY]); // if (exp >>> 32) != 0
    w.raise_msg(rt, rt.range_msg);
    w.op(END);

    w.i64(1);
    w.call(rt.from_i64);
    w.set(2);
    w.get(0);
    w.set(3);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(1);
    w.ops(&[0x50, 0x0d, 1]); // exp == 0 -> done
    w.get(1);
    w.i64(1);
    w.ops(&[0x83, 0x50, 0x45, 0x04, EMPTY]); // if (exp & 1) != 0
    w.get(2); w.op(REF_AS_NON_NULL);
    w.get(3); w.op(REF_AS_NON_NULL);
    w.call(rt.mul);
    w.set(2);
    w.op(END);
    w.get(1); w.i64(1); w.op(0x88); w.tee(1);
    w.ops(&[0x50, 0x0d, 1]); // skip final square
    w.get(3); w.op(REF_AS_NON_NULL);
    w.get(3); w.op(REF_AS_NON_NULL);
    w.call(rt.mul);
    w.set(3);
    w.ops(&[0x0c, 0, END, END]);
    w.get(2);
    w.ops(&[REF_AS_NON_NULL, END]);
}

// 17. to_string(b: (ref $BigInt)) -> (ref $Str)
// Chunked base-10^9 extraction: 9 decimal digits per inner division pass!
fn emit_to_string(w: &mut W, rt: &BigIntRuntime) {
    // locals:
    // i32: 1=sign, 2=wlen, 3=i, 4=nchunks, 5=top, 6=top_digits, 7=total_len, 8=pos, 9=chunk, 10=k
    // i64: 11=rem, 12=cur, 13=q
    // refs: 14=work($ArrU32), 15=chunks($ArrU32), 16=out($Str)
    w.op(4);
    w.ops(&[10, I32, 3, I64]);
    w.ref_local(2, rt.limbs_heap);
    w.ref_local(1, rt.str_heap);

    w.get(0); w.struct_get(rt.bigint_heap, 0); w.set(1);
    w.get(0); w.struct_get(rt.bigint_heap, 1); w.arr_len(); w.tee(2);
    w.ops(&[0x45, 0x04, EMPTY]); // zero -> "0"
    w.i32(1); w.arr_new_default(rt.str_heap); w.tee(16);
    w.i32(0); w.i32(i32::from(b'0')); w.arr_set(rt.str_heap);
    w.get(16); w.ops(&[REF_AS_NON_NULL, 0x0f, END]);

    // Copy limbs into working array
    w.get(2); w.arr_new_default(rt.limbs_heap); w.tee(14);
    w.i32(0); w.get(0); w.struct_get(rt.bigint_heap, 1); w.i32(0); w.get(2); w.arr_copy(rt.limbs_heap);

    // chunks capacity = wlen + (wlen >> 3) + 2
    w.get(2); w.get(2); w.i32(3); w.ops(&[0x76, 0x6a]); w.i32(2); w.op(0x6a);
    w.arr_new_default(rt.limbs_heap);
    w.set(15);

    // Extract base-10^9 chunks while wlen > 0
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(2); w.ops(&[0x45, 0x0d, 1]);
    w.i64(0); w.set(11); // rem = 0
    w.get(2); w.set(3); // i = wlen
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(3); w.ops(&[0x45, 0x0d, 1]);
    w.get(3); w.i32(1); w.op(0x6b); w.set(3);
    w.get(11); w.i64(32); w.op(0x86);
    w.get(14); w.get(3); w.arr_get(rt.limbs_heap); w.ops(&[0xad, 0x84]); // cur
    w.tee(12);
    w.i64(1_000_000_000); w.op(0x80); // q = cur / 1e9
    w.set(13);
    w.get(14); w.get(3); w.get(13); w.op(0xa7); w.arr_set(rt.limbs_heap);
    w.get(12); w.get(13); w.i64(1_000_000_000); w.ops(&[0x7e, 0x7d]); // rem = cur - q*1e9
    w.set(11);
    w.ops(&[0x0c, 0, END, END]);

    // Store chunk[nchunks++] = rem as u32
    w.get(15); w.get(4); w.get(11); w.op(0xa7); w.arr_set(rt.limbs_heap);
    w.get(4); w.i32(1); w.op(0x6a); w.set(4);
    // Shrink trailing zeros in work[0..wlen)
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(2); w.ops(&[0x45, 0x0d, 1]);
    w.get(14); w.get(2); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap);
    w.ops(&[0x0d, 1]);
    w.get(2); w.i32(1); w.op(0x6b); w.set(2);
    w.ops(&[0x0c, 0, END, END]);
    w.ops(&[0x0c, 0, END, END]);

    // Count decimal digits in top chunk chunks[nchunks-1]
    w.get(15); w.get(4); w.i32(1); w.op(0x6b); w.arr_get(rt.limbs_heap);
    w.set(5); // top
    w.i32(1); w.set(6); // top_digits = 1
    w.get(5); w.set(9); // tmp = top
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(9); w.i32(10); w.ops(&[0x49, 0x0d, 1]); // tmp < 10 -> break
    w.get(9); w.i32(10); w.op(0x6e); w.set(9); // tmp /= 10 (div_u)
    w.get(6); w.i32(1); w.op(0x6a); w.set(6);
    w.ops(&[0x0c, 0, END, END]);

    // total_len = sign + top_digits + (nchunks - 1) * 9
    w.get(1); w.get(6); w.op(0x6a);
    w.get(4); w.i32(1); w.op(0x6b); w.i32(9); w.ops(&[0x6c, 0x6a]);
    w.tee(7);
    w.arr_new_default(rt.str_heap);
    w.set(16);

    // Write '-' if negative
    w.get(1);
    w.ops(&[0x04, EMPTY]);
    w.get(16); w.i32(0); w.i32(i32::from(b'-')); w.arr_set(rt.str_heap);
    w.op(END);

    // Fill digits from right to left (pos = total_len)
    w.get(7); w.set(8);
    // Lower chunks i = 0 .. nchunks-2 (exactly 9 digits each!)
    w.i32(0); w.set(3);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(3); w.get(4); w.i32(1); w.op(0x6b); w.ops(&[0x4f, 0x0d, 1]);
    w.get(15); w.get(3); w.arr_get(rt.limbs_heap); w.set(9);
    w.i32(9); w.set(10);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(10); w.ops(&[0x45, 0x0d, 1]);
    w.get(8); w.i32(1); w.op(0x6b); w.set(8);
    w.get(16); w.get(8);
    w.get(9); w.i32(10); w.op(0x70); // i32.rem_u
    w.i32(i32::from(b'0')); w.op(0x6a);
    w.arr_set(rt.str_heap);
    w.get(9); w.i32(10); w.op(0x6e); w.set(9); // i32.div_u
    w.get(10); w.i32(1); w.op(0x6b); w.set(10);
    w.ops(&[0x0c, 0, END, END]);
    w.get(3); w.i32(1); w.op(0x6a); w.set(3);
    w.ops(&[0x0c, 0, END, END]);

    // Top chunk (top_digits digits)
    w.get(5); w.set(9);
    w.get(6); w.set(10);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(10); w.ops(&[0x45, 0x0d, 1]);
    w.get(8); w.i32(1); w.op(0x6b); w.set(8);
    w.get(16); w.get(8);
    w.get(9); w.i32(10); w.op(0x70);
    w.i32(i32::from(b'0')); w.op(0x6a);
    w.arr_set(rt.str_heap);
    w.get(9); w.i32(10); w.op(0x6e); w.set(9);
    w.get(10); w.i32(1); w.op(0x6b); w.set(10);
    w.ops(&[0x0c, 0, END, END]);

    w.get(16);
    w.ops(&[REF_AS_NON_NULL, END]);
}

// ----------------------------------------------------------------------------
// 18. hash(b: (ref $BigInt)) -> i64 (O(limbs) zero-alloc FNV-1a + SplitMix64)
// ----------------------------------------------------------------------------
fn emit_hash(w: &mut W, rt: &BigIntRuntime) {
    // param 0: b
    // locals: 1: limbs (ref null $ArrU32), 2: len i32, 3: i i32, 4: h i64
    w.op(3);
    w.ref_local(1, rt.limbs_heap);
    w.ops(&[2, I32, 1, I64]);

    w.get(0); w.struct_get(rt.bigint_heap, 1); w.set(1);
    w.get(1); w.arr_len(); w.set(2);
    // h = (0xcbf29ce484222325 ^ sign) * 0x100000001b3
    w.i64(0xcbf29ce484222325_u64 as i64);
    w.get(0); w.struct_get(rt.bigint_heap, 0); w.op(0xad); // i64.extend_i32_u
    w.op(0x85); // i64.xor
    w.i64(0x100000001b3_u64 as i64);
    w.op(0x7e); // i64.mul
    w.set(4);

    // for i in 0..len: h = (h ^ u64(limbs[i])) * 0x100000001b3
    w.i32(0); w.set(3);
    w.ops(&[0x02, EMPTY, 0x03, EMPTY]);
    w.get(3); w.get(2); w.ops(&[0x4f, 0x0d, 1]); // i >=u len -> break
    w.get(4);
    w.get(1); w.get(3); w.arr_get(rt.limbs_heap); w.op(0xad); // i64.extend_i32_u
    w.op(0x85); // i64.xor
    w.i64(0x100000001b3_u64 as i64);
    w.op(0x7e); // i64.mul
    w.set(4);
    w.get(3); w.i32(1); w.op(0x6a); w.set(3);
    w.ops(&[0x0c, 0, END, END]);

    // SplitMix64 finalizer
    w.get(4); w.get(4); w.i64(30); w.ops(&[0x88, 0x85]); // h ^= h >>u 30
    w.i64(0xbf58476d1ce4e5b9_u64 as i64); w.op(0x7e);
    w.tee(4); w.get(4); w.i64(27); w.ops(&[0x88, 0x85]); // h ^= h >>u 27
    w.i64(0x94d049bb133111eb_u64 as i64); w.op(0x7e);
    w.tee(4); w.get(4); w.i64(31); w.ops(&[0x88, 0x85]); // h ^= h >>u 31
    w.op(END);
}
