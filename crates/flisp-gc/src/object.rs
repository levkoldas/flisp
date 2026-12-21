use flisp_ir::{DescId, ObjectKind, TypeDescriptor};
use flisp_common::Fingerprint;
use std::fmt;

/// Every heap object begins with an 8-byte header word.
pub const HEADER_SIZE: usize = 8;

/// Non-null (or null for None niche) managed heap reference.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd, Default)]
#[repr(transparent)]
pub struct HeapRef(pub usize);

impl HeapRef {
    pub const NULL: HeapRef = HeapRef(0);

    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn as_ptr(self) -> *mut u8 {
        self.0 as *mut u8
    }

    #[inline]
    pub const fn payload_ptr(self) -> *mut u8 {
        (self.0 + HEADER_SIZE) as *mut u8
    }

    #[inline]
    pub unsafe fn read_header(self) -> u64 {
        unsafe { *(self.0 as *const u64) }
    }

    #[inline]
    pub unsafe fn write_header(self, h: u64) {
        unsafe { *(self.0 as *mut u64) = h }
    }

    #[inline]
    pub unsafe fn seal_utf8_buffer(self) {
        let header = unsafe { self.read_header() };
        assert_eq!(header_desc_id(header), BuiltInDescs::BUF_U8);
        let descriptor = u64::from(BuiltInDescs::STRING.0) << 32;
        unsafe { self.write_header((header & u64::from(u32::MAX)) | descriptor) };
    }

    /// Read the variable-length element count stored at payload offset 0 for variable-size objects.
    #[inline]
    pub unsafe fn read_var_len(self) -> usize {
        unsafe { *(self.payload_ptr() as *const usize) }
    }

    #[inline]
    pub unsafe fn write_var_len(self, len: usize) {
        unsafe { *(self.payload_ptr() as *mut usize) = len }
    }

    /// Pointer to element data for variable-size objects (after 8-byte header + 8-byte len).
    #[inline]
    pub const fn var_data_ptr(self) -> *mut u8 {
        (self.0 + HEADER_SIZE + 8) as *mut u8
    }
}

impl fmt::Debug for HeapRef {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HeapRef(0x{:x})", self.0)
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum SpaceKind {
    Nursery = 0,
    Immix = 1,
    LargeObject = 2,
}

/// Header flag bits (bits 6..8 are free in the 64-bit object header):
/// - bit 6: Major GC mark bit (O(1) in-place mark, cleared after major GC)
/// - bit 7: Remembered-set bit (O(1) write-barrier deduplication)
pub const HEADER_MARKED_BIT: u64 = 1 << 6;
pub const HEADER_REMEMBERED_BIT: u64 = 1 << 7;

/// Encode object header:
/// - bit 0: 0 (live header), 1 (forwarded pointer!)
/// - bits 1..4: tenuring age (0..7)
/// - bits 4..6: SpaceKind
/// - bit 6: major GC mark bit
/// - bit 7: remembered-set bit
/// - bits 32..64: DescId
#[inline]
pub const fn make_header(desc_id: DescId, space: SpaceKind, age: u8) -> u64 {
    ((desc_id.0 as u64) << 32) | (((space as u64) & 0x3) << 4) | (((age as u64) & 0x7) << 1)
}

#[inline]
pub const fn header_is_marked(h: u64) -> bool {
    (h & HEADER_MARKED_BIT) != 0
}

#[inline]
pub const fn header_is_remembered(h: u64) -> bool {
    (h & HEADER_REMEMBERED_BIT) != 0
}

#[inline]
pub const fn make_forwarding_header(new_addr: HeapRef) -> u64 {
    (new_addr.0 as u64) | 1u64
}

#[inline]
pub const fn header_is_forwarded(h: u64) -> bool {
    (h & 1) != 0
}

#[inline]
pub const fn header_forwarded_addr(h: u64) -> HeapRef {
    HeapRef((h & !1u64) as usize)
}

#[inline]
pub const fn header_desc_id(h: u64) -> DescId {
    DescId((h >> 32) as u32)
}

#[inline]
pub const fn header_age(h: u64) -> u8 {
    ((h >> 1) & 0x7) as u8
}

#[inline]
pub const fn header_space(h: u64) -> SpaceKind {
    match (h >> 4) & 0x3 {
        0 => SpaceKind::Nursery,
        1 => SpaceKind::Immix,
        _ => SpaceKind::LargeObject,
    }
}

/// Reserved built-in `TypeDescriptor` IDs always registered in every isolate heap.
pub struct BuiltInDescs;

impl BuiltInDescs {
    pub const UNIT: DescId = DescId(0);
    pub const BOOL: DescId = DescId(1);
    pub const CHAR: DescId = DescId(2);
    pub const I64: DescId = DescId(3);
    pub const U64: DescId = DescId(4);
    pub const F64: DescId = DescId(5);
    pub const SYMBOL: DescId = DescId(6);
    pub const STRING: DescId = DescId(7);
    pub const CELL_REF: DescId = DescId(8);
    pub const CELL_SCALAR: DescId = DescId(9);
    pub const CELL_ANY: DescId = DescId(10);
    pub const BUF_U8: DescId = DescId(11);
    pub const BUF_I64: DescId = DescId(12);
    pub const BUF_U64: DescId = DescId(13);
    pub const BUF_F64: DescId = DescId(14);
    pub const BUF_REF: DescId = DescId(15);
    pub const BUF_ANY: DescId = DescId(16);
    pub const CLOSURE_ANY: DescId = DescId(17);
    pub const PAIR_ANY: DescId = DescId(18);
    pub const SLICE: DescId = DescId(19);
    pub const BIGINT: DescId = DescId(20);
    pub const I8: DescId = DescId(21);
    pub const I16: DescId = DescId(22);
    pub const I32: DescId = DescId(23);
    pub const U8: DescId = DescId(24);
    pub const U16: DescId = DescId(25);
    pub const U32: DescId = DescId(26);
    pub const F32: DescId = DescId(27);
    pub const ENV: DescId = DescId(28);
    pub const CONT: DescId = DescId(29);
    pub const OPAQUE_BOX: DescId = DescId(30);
    /// Native closure: `[header | word_count | code_ptr | captures... | bitmap...]`.
    pub const NATIVE_CLOSURE: DescId = DescId(31);
    /// Native 24-byte `Any` box: `[header | type_tag: u64 | payload: u64]`.
    pub const NATIVE_ANY_BOX: DescId = DescId(32);
    pub const NATIVE_RECORD: DescId = DescId(33);
    pub const NATIVE_SUM: DescId = DescId(34);
    pub const BUF_PACKED16: DescId = DescId(35);
    pub const BUF_PACKED32: DescId = DescId(36);
    /// Native GC-managed slice: `[header | len | data_ptr | owner | byte_offset | stride]`.
    pub const NATIVE_SLICE: DescId = DescId(37);
    pub const FIRST_USER: u32 = 40;

    pub const fn packed_stride(desc: DescId) -> Option<usize> {
        match desc {
            Self::STRING | Self::BUF_U8 => Some(1),
            Self::BUF_PACKED16 => Some(2),
            Self::BUF_PACKED32 => Some(4),
            Self::BUF_REF | Self::BUF_I64 | Self::BUF_U64 | Self::BUF_F64 => Some(8),
            _ => None,
        }
    }

    pub fn builtin_table() -> Vec<TypeDescriptor> {
        let mut table = Vec::with_capacity(Self::FIRST_USER as usize);
        let mk_scalar = |id: DescId, name: &str, sz: u32| {
            let mut d = TypeDescriptor {
                id,
                name: name.into(),
                kind: ObjectKind::Scalar,
                payload_size: sz,
                align: sz.max(1),
                is_pointer_free: true,
                is_variable_size: false,
                elem_stride: 0,
                elem_is_ref: false,
                elem_is_any: false,
                ref_offsets: vec![],
                any_offsets: vec![],
                fields: vec![],
                sum_encoding: None,
                is_sendable: true,
                fingerprint: Fingerprint::ZERO,
            };
            d.compute_fingerprint();
            d
        };
        let mk_var = |id: DescId,
                      name: &str,
                      kind: ObjectKind,
                      stride: u32,
                      elem_is_ref: bool,
                      elem_is_any: bool,
                      sendable: bool| {
            let mut d = TypeDescriptor {
                id,
                name: name.into(),
                kind,
                payload_size: 8,
                align: 8,
                is_pointer_free: !elem_is_ref && !elem_is_any,
                is_variable_size: true,
                elem_stride: stride,
                elem_is_ref,
                elem_is_any,
                ref_offsets: vec![],
                any_offsets: vec![],
                fields: vec![],
                sum_encoding: None,
                is_sendable: sendable,
                fingerprint: Fingerprint::ZERO,
            };
            d.compute_fingerprint();
            d
        };

        table.push(mk_scalar(Self::UNIT, "Unit", 0));
        table.push(mk_scalar(Self::BOOL, "Bool", 1));
        table.push(mk_scalar(Self::CHAR, "Char", 4));
        table.push(mk_scalar(Self::I64, "I64", 8));
        table.push(mk_scalar(Self::U64, "U64", 8));
        table.push(mk_scalar(Self::F64, "F64", 8));
        table.push(mk_scalar(Self::SYMBOL, "Symbol", 4));
        table.push(mk_var(Self::STRING, "String", ObjectKind::String, 1, false, false, true));

        // Cells
        let mut cell_ref = TypeDescriptor {
            id: Self::CELL_REF,
            name: "Cell<Ref>".into(),
            kind: ObjectKind::Cell,
            payload_size: 8,
            align: 8,
            is_pointer_free: false,
            is_variable_size: false,
            elem_stride: 0,
            elem_is_ref: false,
            elem_is_any: false,
            ref_offsets: vec![0],
            any_offsets: vec![],
            fields: vec![],
            sum_encoding: None,
            is_sendable: false,
            fingerprint: Fingerprint::ZERO,
        };
        cell_ref.compute_fingerprint();
        table.push(cell_ref);

        let mut cell_scalar = TypeDescriptor {
            id: Self::CELL_SCALAR,
            name: "Cell<Scalar>".into(),
            kind: ObjectKind::Cell,
            payload_size: 8,
            align: 8,
            is_pointer_free: true,
            is_variable_size: false,
            elem_stride: 0,
            elem_is_ref: false,
            elem_is_any: false,
            ref_offsets: vec![],
            any_offsets: vec![],
            fields: vec![],
            sum_encoding: None,
            is_sendable: false,
            fingerprint: Fingerprint::ZERO,
        };
        cell_scalar.compute_fingerprint();
        table.push(cell_scalar);

        let mut cell_any = TypeDescriptor {
            id: Self::CELL_ANY,
            name: "Cell<Any>".into(),
            kind: ObjectKind::Cell,
            payload_size: 16,
            align: 8,
            is_pointer_free: false,
            is_variable_size: false,
            elem_stride: 0,
            elem_is_ref: false,
            elem_is_any: false,
            ref_offsets: vec![],
            any_offsets: vec![0],
            fields: vec![],
            sum_encoding: None,
            is_sendable: false,
            fingerprint: Fingerprint::ZERO,
        };
        cell_any.compute_fingerprint();
        table.push(cell_any);

        // Buffers
        table.push(mk_var(Self::BUF_U8, "Buffer<U8>", ObjectKind::Buffer, 1, false, false, false));
        table.push(mk_var(Self::BUF_I64, "Buffer<I64>", ObjectKind::Buffer, 8, false, false, false));
        table.push(mk_var(Self::BUF_U64, "Buffer<U64>", ObjectKind::Buffer, 8, false, false, false));
        table.push(mk_var(Self::BUF_F64, "Buffer<F64>", ObjectKind::Buffer, 8, false, false, false));
        table.push(mk_var(Self::BUF_REF, "Buffer<Ref>", ObjectKind::Buffer, 8, true, false, false));
        table.push(mk_var(Self::BUF_ANY, "Buffer<Any>", ObjectKind::Buffer, 16, false, true, false));

        // Variable-capture Closure<Any>: [len = num_captures, fn_id_as_any, cap0, cap1, ...]
        table.push(mk_var(Self::CLOSURE_ANY, "Closure", ObjectKind::Closure, 16, false, true, false));

        // Pair<Any, Any>: 32-byte payload (car: Any at 0, cdr: Any at 16)
        let mut pair_any = TypeDescriptor {
            id: Self::PAIR_ANY,
            name: "Pair<Any>".into(),
            kind: ObjectKind::Record,
            payload_size: 32,
            align: 8,
            is_pointer_free: false,
            is_variable_size: false,
            elem_stride: 0,
            elem_is_ref: false,
            elem_is_any: false,
            ref_offsets: vec![],
            any_offsets: vec![0, 16],
            fields: vec![],
            sum_encoding: None,
            is_sendable: true,
            fingerprint: Fingerprint::ZERO,
        };
        pair_any.compute_fingerprint();
        table.push(pair_any);

        // Slice: owner HeapRef (0), offset usize (8), len usize (16)
        let mut slice_d = TypeDescriptor {
            id: Self::SLICE,
            name: "Slice".into(),
            kind: ObjectKind::Slice,
            payload_size: 24,
            align: 8,
            is_pointer_free: false,
            is_variable_size: false,
            elem_stride: 0,
            elem_is_ref: false,
            elem_is_any: false,
            ref_offsets: vec![0],
            any_offsets: vec![],
            fields: vec![],
            sum_encoding: None,
            is_sendable: false,
            fingerprint: Fingerprint::ZERO,
        };
        slice_d.compute_fingerprint();
        table.push(slice_d);

        // BigInt limbs (var-len u64; limb 0 is sign word, remaining are magnitude limbs)
        table.push(mk_var(Self::BIGINT, "BigInt", ObjectKind::BigInt, 8, false, false, true));

        table.push(mk_scalar(Self::I8, "I8", 1));
        table.push(mk_scalar(Self::I16, "I16", 2));
        table.push(mk_scalar(Self::I32, "I32", 4));
        table.push(mk_scalar(Self::U8, "U8", 1));
        table.push(mk_scalar(Self::U16, "U16", 2));
        table.push(mk_scalar(Self::U32, "U32", 4));
        table.push(mk_scalar(Self::F32, "F32", 4));

        // Env / Cont / Opaque box (var-len Any slots)
        table.push(mk_var(Self::ENV, "Environment", ObjectKind::Environment, 16, false, true, false));
        table.push(mk_var(Self::CONT, "Continuation", ObjectKind::Continuation, 8, false, false, false));
        table.push(mk_var(Self::OPAQUE_BOX, "OpaqueBox", ObjectKind::AnyBox, 8, false, false, false));

        // Closure pointers are identified by its trailing bitmap.
        let mut nat_cl = mk_var(Self::NATIVE_CLOSURE, "NativeClosure", ObjectKind::Closure, 8, false, false, false);
        nat_cl.is_pointer_free = false;
        nat_cl.compute_fingerprint();
        table.push(nat_cl);

        // 32: Native Any Box `[header | type_tag: u64 | payload: u64]` (16-byte payload)
        let mut nat_box = TypeDescriptor {
            id: Self::NATIVE_ANY_BOX,
            name: "NativeAnyBox".into(),
            kind: ObjectKind::AnyBox,
            payload_size: 16,
            align: 8,
            is_pointer_free: false,
            is_variable_size: false,
            elem_stride: 0,
            elem_is_ref: false,
            elem_is_any: false,
            ref_offsets: vec![],
            any_offsets: vec![],
            fields: vec![],
            sum_encoding: None,
            is_sendable: false,
            fingerprint: Fingerprint::ZERO,
        };
        nat_box.compute_fingerprint();
        table.push(nat_box);

        let mut nat_rec = mk_var(Self::NATIVE_RECORD, "NativeRecord", ObjectKind::Record, 8, false, false, false);
        nat_rec.is_pointer_free = false;
        nat_rec.compute_fingerprint();
        table.push(nat_rec);

        let mut nat_sum = mk_var(Self::NATIVE_SUM, "NativeSum", ObjectKind::Sum, 8, false, false, false);
        nat_sum.is_pointer_free = false;
        nat_sum.compute_fingerprint();
        table.push(nat_sum);
        table.push(mk_var(Self::BUF_PACKED16, "Buffer<16-bit>", ObjectKind::Buffer, 2, false, false, false));
        table.push(mk_var(Self::BUF_PACKED32, "Buffer<32-bit>", ObjectKind::Buffer, 4, false, false, false));

        // 37: Native GC-managed Slice `[header | len | data_ptr | owner | byte_offset | stride]` (40-byte payload)
        let mut nat_slice = TypeDescriptor {
            id: Self::NATIVE_SLICE,
            name: "NativeSlice".into(),
            kind: ObjectKind::Slice,
            payload_size: 40,
            align: 8,
            is_pointer_free: false,
            is_variable_size: false,
            elem_stride: 0,
            elem_is_ref: false,
            elem_is_any: false,
            ref_offsets: vec![16],
            any_offsets: vec![],
            fields: vec![],
            sum_encoding: None,
            is_sendable: false,
            fingerprint: Fingerprint::ZERO,
        };
        nat_slice.compute_fingerprint();
        table.push(nat_slice);

        // Pad to FIRST_USER
        while table.len() < Self::FIRST_USER as usize {
            let id = DescId(table.len() as u32);
            table.push(mk_scalar(id, "Reserved", 0));
        }
        table
    }
}
