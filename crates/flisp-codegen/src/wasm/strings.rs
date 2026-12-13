use super::{
    ARRAY_COPY, ARRAY_NEW_DEFAULT, ARRAY_SET, EMPTY, END, GC, GET, I32, I64, REF_AS_NON_NULL,
    Reloc, RelocKind, SET, index, int_const, write_reloc_index,
};

#[derive(Clone, Copy)]
pub(super) enum NumericError { Bounds, Shift }

impl NumericError {
    pub(super) fn components(self) -> (&'static str, &'static str, u8) {
        match self {
            Self::Bounds => ("BoundsError: index ", " out of bounds for length ", 2),
            Self::Shift => ("ArithmeticError: shift count ", " out of range", 1),
        }
    }
}

// Select the decimal width by exact unsigned comparisons. A balanced tree
// uses at most five comparisons for a u64, with no divides to count digits.
// See Lemire's discussion of width estimation and exact power-of-ten checks:
// https://lemire.me/blog/2021/05/28/computing-the-number-of-digits-of-an-integer-quickly/
fn decimal_length(out: &mut Vec<u8>, magnitude: usize, low: u32, high: u32) {
    if low == high {
        int_const(out, I32, i64::from(low));
    } else {
        let mid = (low + high) / 2;
        index(out, GET, magnitude);
        int_const(out, I64, 10u64.pow(mid) as i64);
        out.extend([0x54, 0x04, I32]); // i64.lt_u; if (result i32)
        decimal_length(out, magnitude, low, mid);
        out.push(0x05); // else
        decimal_length(out, magnitude, mid + 1, high);
        out.push(END);
    }
}

pub(super) fn emit_decimal(out: &mut Vec<u8>, mut relocs: Option<&mut Vec<Reloc>>, heap: usize) {
    // (number: i64, signed: i32) -> ref String. Treat the magnitude as
    // unsigned so that signed minimum negates correctly with wrapping sub.
    const NUMBER: usize = 0;
    const SIGNED: usize = 1;
    const MAGNITUDE: usize = 2;
    const QUOTIENT: usize = 3;
    const NEGATIVE: usize = 4;
    const CURSOR: usize = 5;
    const TEXT: usize = 6;
    out.extend([3, 2, I64, 2, I32, 1, 0x63]); // locals; nullable GC array
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeSigned, heap);
    index(out, GET, SIGNED);
    index(out, GET, NUMBER);
    int_const(out, I64, 0);
    out.extend([0x53, 0x71]); // i64.lt_s; i32.and
    index(out, 0x22, NEGATIVE); // local.tee
    out.extend([0x04, I64]);
    int_const(out, I64, 0);
    index(out, GET, NUMBER);
    out.extend([0x7d, 0x05]); // i64.sub; else
    index(out, GET, NUMBER);
    out.push(END);
    index(out, SET, MAGNITUDE);

    decimal_length(out, MAGNITUDE, 1, 20);
    index(out, GET, NEGATIVE);
    out.push(0x6a); // i32.add
    index(out, 0x22, CURSOR);
    out.extend([GC, ARRAY_NEW_DEFAULT]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, SET, TEXT);

    emit_digits(out, relocs.as_deref_mut(), heap, TEXT, CURSOR, MAGNITUDE, QUOTIENT);

    index(out, GET, NEGATIVE);
    out.extend([0x04, EMPTY]);
    index(out, GET, TEXT);
    int_const(out, I32, 0);
    int_const(out, I32, i64::from(b'-'));
    out.extend([GC, ARRAY_SET]);
    write_reloc_index(out, relocs, RelocKind::TypeUnsigned, heap);
    out.push(END);
    index(out, GET, TEXT);
    out.extend([REF_AS_NON_NULL, END]);
}

pub(super) fn emit_numeric_error(out: &mut Vec<u8>, mut relocs: Option<&mut Vec<Reloc>>,
                                heap: usize, error: NumericError, prefix: usize, trailing: usize) {
    let (left, right, args) = error.components();
    let quotient = usize::from(args);
    let cursor = quotient + 1;
    let first_end = cursor + 1;
    let text = first_end + 1;
    out.extend([3, 1, I64, 2, I32, 1, 0x63]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeSigned, heap);
    decimal_length(out, 0, 1, if args == 2 { 20 } else { 10 });
    int_const(out, I32, left.len() as i64);
    out.push(0x6a); // i32.add
    index(out, 0x22, first_end);
    if args == 2 {
        // The Wasm array length has no more than ten decimal digits.
        decimal_length(out, 1, 1, 10);
        out.push(0x6a);
    }
    int_const(out, I32, right.len() as i64);
    out.push(0x6a);
    index(out, 0x22, cursor);
    out.extend([GC, ARRAY_NEW_DEFAULT]);
    write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    index(out, SET, text);
    for (offset, literal, len) in [
        (None, prefix, left.len()),
        (Some(first_end), trailing, right.len()),
    ] {
        index(out, GET, text);
        if let Some(local) = offset { index(out, GET, local); } else { int_const(out, I32, 0); }
        out.push(0x23); // global.get
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::Global, literal);
        int_const(out, I32, 0);
        int_const(out, I32, len as i64);
        out.extend([GC, ARRAY_COPY]);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
        write_reloc_index(out, relocs.as_deref_mut(), RelocKind::TypeUnsigned, heap);
    }
    if args == 2 {
        emit_digits(out, relocs.as_deref_mut(), heap, text, cursor, 1, quotient);
    }
    index(out, GET, first_end);
    index(out, SET, cursor);
    emit_digits(out, relocs, heap, text, cursor, 0, quotient);
    index(out, GET, text);
    out.extend([REF_AS_NON_NULL, END]);
}

fn emit_digits(out: &mut Vec<u8>, relocs: Option<&mut Vec<Reloc>>, heap: usize,
               text: usize, cursor: usize, magnitude: usize, quotient: usize) {
    // Fill from right to left. Use the quotient to compute the remainder
    // rather than asking Wasm to divide a second time.
    out.extend([0x03, EMPTY]); // loop
    index(out, GET, text);
    index(out, GET, cursor);
    int_const(out, I32, 1);
    out.push(0x6b); // i32.sub
    index(out, 0x22, cursor);
    index(out, GET, magnitude);
    index(out, GET, magnitude);
    int_const(out, I64, 10);
    out.push(0x80); // i64.div_u
    index(out, 0x22, quotient);
    int_const(out, I64, 10);
    out.extend([0x7e, 0x7d, 0xa7]); // i64.mul; i64.sub; i32.wrap_i64
    int_const(out, I32, i64::from(b'0'));
    out.extend([0x6a, GC, ARRAY_SET]); // i32.add
    write_reloc_index(out, relocs, RelocKind::TypeUnsigned, heap);
    index(out, GET, quotient);
    index(out, 0x22, magnitude);
    out.extend([0x50, 0x45, 0x0d, 0, END]); // i64.eqz; i32.eqz; br_if loop; end
}
