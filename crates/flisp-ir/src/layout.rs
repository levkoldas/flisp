use crate::ids::DescId;
use crate::types::{RecordDef, SumDef, Type, TypeDef, TypeDefKind};
use flisp_common::{Fingerprint, Sha256, SymbolInterner};

/// Object category in the private ABI / GC heap.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u8)]
pub enum ObjectKind {
    Scalar = 0,
    Record = 1,
    Sum = 2,
    Buffer = 3,
    String = 4,
    Cell = 5,
    Closure = 6,
    Environment = 7,
    Continuation = 8,
    BigInt = 9,
    Datum = 10,
    Syntax = 11,
    Slice = 12,
    FrozenBuffer = 13,
    Handle = 14,
    Channel = 15,
    Task = 16,
    AnyBox = 17,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FieldLayout {
    pub name: String,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    pub is_ref: bool,
    pub is_any: bool,
    pub mutable: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct VariantLayout {
    pub name: String,
    pub tag: u32,
    pub fields: Vec<FieldLayout>,
    pub ref_offsets: Vec<u32>,
    pub any_offsets: Vec<u32>,
    pub payload_size: u32,
}

/// Sum type representation chosen by layout calculator (Section 7.1).
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SumEncoding {
    /// Spare-encoding / null niche optimization (e.g. Option[Ref] -> null for None, non-null ptr for Some!).
    NullNiche {
        null_tag: u32,
        ref_tag: u32,
    },
    /// Tagged union with active-tag-directed GC tracing.
    Tagged {
        tag_offset: u32,
        tag_size: u32,
        payload_offset: u32,
        variants: Vec<VariantLayout>,
    },
}

/// Immutable type & layout descriptor shared by compiler, GC, VM, and linker.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TypeDescriptor {
    pub id: DescId,
    pub name: String,
    pub kind: ObjectKind,
    /// Fixed payload size in bytes (excluding the 8-byte GC object header).
    pub payload_size: u32,
    pub align: u32,
    /// True if payload contains ZERO GC references (GC skips scanning payload in O(1)!).
    pub is_pointer_free: bool,
    /// True for variable-length heap objects (buffers, strings, arrays).
    pub is_variable_size: bool,
    /// Element stride in bytes for variable-length buffers.
    pub elem_stride: u32,
    /// True if variable-length buffer elements are GC references.
    pub elem_is_ref: bool,
    /// True if variable-length buffer elements are 128-bit `Any` values.
    pub elem_is_any: bool,
    /// Offsets (from start of payload) of GC reference words for fixed-size objects.
    pub ref_offsets: Vec<u32>,
    /// Offsets (from start of payload) of 128-bit `Any` slots (desc_id + payload).
    pub any_offsets: Vec<u32>,
    /// Field metadata for records.
    pub fields: Vec<FieldLayout>,
    /// Encoding metadata for sums.
    pub sum_encoding: Option<SumEncoding>,
    /// Whether instances can be sent across isolates.
    pub is_sendable: bool,
    /// Deterministic representation fingerprint.
    pub fingerprint: Fingerprint,
}

impl TypeDescriptor {
    pub fn checked_total_heap_bytes(&self, var_len: usize) -> Option<usize> {
        let total = if self.is_variable_size {
            // 8-byte GC header + 8-byte length field + elements
            let payload = var_len.checked_mul(self.elem_stride as usize)?;
            16usize.checked_add(payload)?
        } else {
            8usize.checked_add(self.payload_size as usize)?
        };
        checked_align_up(total, self.align.max(8) as usize)
    }

    pub fn total_heap_bytes(&self, var_len: usize) -> usize {
        self.checked_total_heap_bytes(var_len)
            .expect("heap object size overflow")
    }

    pub fn compute_fingerprint(&mut self) {
        let mut h = Sha256::new();
        crate::pkg::emit_layout(self, |bytes| h.update(bytes));
        self.fingerprint = h.finalize();
    }

    /// Encode the link-local descriptor ID, complete layout, and layout identity.
    pub fn write_native_metadata(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.id.0.to_le_bytes());
        crate::pkg::emit_layout(self, |bytes| out.extend_from_slice(bytes));
        out.extend_from_slice(&self.fingerprint.0);
    }
}

#[inline]
pub const fn checked_align_up(offset: usize, align: usize) -> Option<usize> {
    if align <= 1 {
        Some(offset)
    } else {
        match offset.checked_add(align - 1) {
            Some(v) => Some(v & !(align - 1)),
            None => None,
        }
    }
}

#[inline]
pub const fn align_up(offset: usize, align: usize) -> usize {
    if align <= 1 {
        offset
    } else {
        offset.saturating_add(align - 1) & !(align - 1)
    }
}

/// Computes exact 64-bit ABI size, alignment, and GC tracing shape of a type.
pub fn type_size_align(ty: &Type) -> (u32, u32, bool, bool) {
    // Returns (size, align, is_ref, is_any)
    match ty {
        Type::Unit | Type::Never => (0, 1, false, false),
        Type::Bool => (1, 1, false, false),
        Type::Char => (4, 4, false, false),
        Type::Int(w) => {
            let b = w.bytes() as u32;
            (b, b, false, false)
        }
        Type::Float(w) => {
            let b = w.bytes() as u32;
            (b, b, false, false)
        }
        Type::Symbol => (4, 4, false, false),
        Type::Any => (16, 8, false, true), // 64-bit descriptor + 64-bit payload
        Type::Slice(_) | Type::ReadSlice(_) | Type::ScratchSlice { .. } => {
            // (owner_ref: 8, offset: 8, len: 8)
            (24, 8, true, false)
        }
        Type::Var(_) | Type::GenericParam(_) => panic!("layout requires a specialized type"),
        // Heap references occupy one 64-bit machine word
        _ => (8, 8, true, false),
    }
}

/// Native buffers and arrays pack primitive values; every other element occupies one word.
pub fn native_element_stride(ty: &Type) -> u32 {
    match ty {
        Type::Bool => 1,
        Type::Char => 4,
        Type::Int(w) => w.bytes() as u32,
        Type::Float(w) => w.bytes() as u32,
        _ => 8,
    }
}

/// The native word-based objects store `[prefix | fields | bitmap]`. The
/// prefix is empty for a record and one word (tag/code) for a sum/closure.
/// A field at index `i` is a GC pointer exactly when bitmap bit `i` is set.
pub const fn native_bitmap_words(fields: usize) -> usize {
    fields.div_ceil(u64::BITS as usize)
}

/// Invert `fields + native_bitmap_words(fields)` (not including the prefix).
/// For each complete bitmap word there are 64 field words and one mask word.
pub const fn native_field_words(payload_words: usize) -> usize {
    payload_words - payload_words.div_ceil(u64::BITS as usize + 1)
}

/// Enumerate only set bits, in increasing field order. GC uses one word per
/// 64 fields and one iteration per actual pointer, not one test per scalar.
/// https://go.dev/src/runtime/mbitmap.go
pub fn native_pointer_indices(bitmap: &[u64]) -> impl Iterator<Item = usize> + '_ {
    bitmap.iter().enumerate().flat_map(|(word, &bits)| {
        let mut bits = bits;
        std::iter::from_fn(move || {
            if bits == 0 {
                return None;
            }
            let bit = bits.trailing_zeros() as usize;
            bits &= bits - 1;
            Some(word * u64::BITS as usize + bit)
        })
    })
}

/// Compute layout for a record type with alignment-respecting field placement.
pub fn layout_record(
    id: DescId,
    name: String,
    rec: &RecordDef,
    is_sendable: bool,
    syms: &SymbolInterner,
) -> TypeDescriptor {
    let mut offset = 0u32;
    let mut max_align = 8u32;
    let mut fields = Vec::with_capacity(rec.fields.len());
    let mut ref_offsets = Vec::new();
    let mut any_offsets = Vec::new();

    for f in &rec.fields {
        let (sz, al, is_ref, is_any) = type_size_align(&f.ty);
        max_align = max_align.max(al);
        offset = align_up(offset as usize, al as usize) as u32;
        if is_ref || matches!(f.ty, Type::Slice(_) | Type::ReadSlice(_)) {
            ref_offsets.push(offset);
        } else if is_any {
            any_offsets.push(offset);
        }
        fields.push(FieldLayout {
            name: syms.resolve(f.name).to_owned(),
            offset,
            size: sz,
            align: al,
            is_ref,
            is_any,
            mutable: f.mutable,
        });
        offset += sz;
    }

    let payload_size = align_up(offset as usize, max_align as usize) as u32;
    let is_pointer_free = ref_offsets.is_empty() && any_offsets.is_empty();
    let mut desc = TypeDescriptor {
        id,
        name,
        kind: ObjectKind::Record,
        payload_size,
        align: max_align,
        is_pointer_free,
        is_variable_size: false,
        elem_stride: 0,
        elem_is_ref: false,
        elem_is_any: false,
        ref_offsets,
        any_offsets,
        fields,
        sum_encoding: None,
        is_sendable,
        fingerprint: Fingerprint::ZERO,
    };
    desc.compute_fingerprint();
    desc
}

/// Returns true only for heap-allocated reference types whose runtime pointer is
/// guaranteed non-null. Excludes `Named` (which may itself be a NullNiche sum,
/// e.g. `(Option (Option String))`) and handle-ID types.
fn is_guaranteed_non_null_ref(ty: &Type) -> bool {
    matches!(
        ty,
        Type::String
            | Type::Cell(_)
            | Type::Buffer(_)
            | Type::Array { .. }
            | Type::Fn { .. }
            | Type::Continuation(_)
    )
}

/// Compute layout for a sum type with niche/spare-encoding optimization when eligible.
pub fn layout_sum(
    id: DescId,
    name: String,
    sum: &SumDef,
    is_sendable: bool,
    syms: &SymbolInterner,
) -> TypeDescriptor {
    // Check null-niche eligibility: exactly 2 variants, one empty and one single guaranteed non-null heap ref.
    if sum.variants.len() == 2 {
        let v0 = &sum.variants[0];
        let v1 = &sum.variants[1];
        let niche = if v0.fields.is_empty() && v1.fields.len() == 1 && is_guaranteed_non_null_ref(&v1.fields[0]) {
            Some((v0.tag, v1.tag))
        } else if v1.fields.is_empty() && v0.fields.len() == 1 && is_guaranteed_non_null_ref(&v0.fields[0]) {
            Some((v1.tag, v0.tag))
        } else {
            None
        };
        if let Some((null_tag, ref_tag)) = niche {
            let mut desc = TypeDescriptor {
                id,
                name,
                kind: ObjectKind::Sum,
                payload_size: 8,
                align: 8,
                is_pointer_free: false,
                is_variable_size: false,
                elem_stride: 0,
                elem_is_ref: false,
                elem_is_any: false,
                ref_offsets: vec![0],
                any_offsets: Vec::new(),
                fields: Vec::new(),
                sum_encoding: Some(SumEncoding::NullNiche { null_tag, ref_tag }),
                is_sendable,
                fingerprint: Fingerprint::ZERO,
            };
            desc.compute_fingerprint();
            return desc;
        }
    }

    // General tagged union: 4-byte tag (or 8-byte aligned payload offset) + max variant payload
    let tag_offset = 0u32;
    let tag_size = 4u32;
    let mut max_align = 8u32;
    let mut max_payload = 0u32;
    let mut any_refs = false;
    let mut variant_layouts = Vec::with_capacity(sum.variants.len());

    // First compute payload alignment across all variants
    for v in &sum.variants {
        for fty in &v.fields {
            let (_, al, _, _) = type_size_align(fty);
            max_align = max_align.max(al);
        }
    }
    let payload_offset = align_up(tag_size as usize, max_align as usize) as u32;

    for v in &sum.variants {
        let mut off = payload_offset;
        let mut vfields = Vec::with_capacity(v.fields.len());
        let mut vrefs = Vec::new();
        let mut vanys = Vec::new();
        for (idx, fty) in v.fields.iter().enumerate() {
            let (sz, al, is_ref, is_any) = type_size_align(fty);
            off = align_up(off as usize, al as usize) as u32;
            if is_ref || matches!(fty, Type::Slice(_) | Type::ReadSlice(_)) {
                vrefs.push(off);
                any_refs = true;
            } else if is_any {
                vanys.push(off);
                any_refs = true;
            }
            vfields.push(FieldLayout {
                name: format!("_{idx}"),
                offset: off,
                size: sz,
                align: al,
                is_ref,
                is_any,
                mutable: false,
            });
            off += sz;
        }
        let v_end = align_up(off as usize, max_align as usize) as u32;
        max_payload = max_payload.max(v_end);
        variant_layouts.push(VariantLayout {
            name: syms.resolve(v.name).to_owned(),
            tag: v.tag,
            fields: vfields,
            ref_offsets: vrefs,
            any_offsets: vanys,
            payload_size: v_end,
        });
    }

    let total_payload = max_payload.max(payload_offset);
    let mut desc = TypeDescriptor {
        id,
        name,
        kind: ObjectKind::Sum,
        payload_size: total_payload,
        align: max_align,
        is_pointer_free: !any_refs,
        is_variable_size: false,
        elem_stride: 0,
        elem_is_ref: false,
        elem_is_any: false,
        ref_offsets: Vec::new(), // Active variant's ref_offsets used via sum_encoding!
        any_offsets: Vec::new(),
        fields: Vec::new(),
        sum_encoding: Some(SumEncoding::Tagged {
            tag_offset,
            tag_size,
            payload_offset,
            variants: variant_layouts,
        }),
        is_sendable,
        fingerprint: Fingerprint::ZERO,
    };
    desc.compute_fingerprint();
    desc
}

pub fn layout_typedef(
    id: DescId,
    def: &TypeDef,
    syms: &SymbolInterner,
) -> Option<TypeDescriptor> {
    let name = syms.resolve(def.name).to_owned();
    let mut cur = &def.kind;
    loop {
        match cur {
            TypeDefKind::Record(r) => return Some(layout_record(id, name, r, def.is_sendable, syms)),
            TypeDefKind::Sum(s) => return Some(layout_sum(id, name, s, def.is_sendable, syms)),
            TypeDefKind::Opaque { underlying: Some(u) } => cur = u.as_ref(),
            TypeDefKind::Opaque { underlying: None } => return None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ids::TypeId;
    use crate::types::{FieldDef, IntWidth, VariantDef};

    #[test]
    fn option_ref_uses_null_niche() {
        let mut syms = SymbolInterner::new();
        let none = syms.intern("None");
        let some = syms.intern("Some");
        let sum = SumDef {
            variants: vec![
                VariantDef {
                    name: none,
                    tag: 0,
                    fields: vec![],
                },
                VariantDef {
                    name: some,
                    tag: 1,
                    fields: vec![Type::String],
                },
            ],
        };
        let desc = layout_sum(DescId(10), "Option<String>".into(), &sum, true, &syms);
        assert_eq!(desc.payload_size, 8);
        assert!(matches!(
            desc.sum_encoding,
            Some(SumEncoding::NullNiche {
                null_tag: 0,
                ref_tag: 1
            })
        ));
    }

    #[test]
    fn record_alignment_and_pointer_map() {
        let mut syms = SymbolInterner::new();
        let a = syms.intern("a");
        let b = syms.intern("b");
        let c = syms.intern("c");
        let rec = RecordDef {
            fields: vec![
                FieldDef {
                    name: a,
                    ty: Type::Int(IntWidth::U8),
                    mutable: false,
                },
                FieldDef {
                    name: b,
                    ty: Type::Int(IntWidth::U64),
                    mutable: false,
                },
                FieldDef {
                    name: c,
                    ty: Type::String,
                    mutable: false,
                },
            ],
        };
        let desc = layout_record(DescId(11), "Rec".into(), &rec, true, &syms);
        assert_eq!(desc.fields[0].offset, 0);
        assert_eq!(desc.fields[1].offset, 8);
        assert_eq!(desc.fields[2].offset, 16);
        assert_eq!(desc.payload_size, 24);
        assert_eq!(desc.ref_offsets, vec![16]);
        let _ = TypeId(0);
    }
}
