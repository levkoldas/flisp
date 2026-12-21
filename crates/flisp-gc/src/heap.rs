use crate::immix::{BlockState, IMMIX_BLOCK_SIZE, ImmixSpace, MarkBitmap};
use crate::feedback::{Feedback, Placement};
use crate::nursery::{AllocationWindow, Nursery};
use crate::shapes::{METADATA, NativeBitmap, Shapes, Trace, aggregate};
use crate::object::{
    BuiltInDescs, HEADER_MARKED_BIT, HEADER_REMEMBERED_BIT, HeapRef, SpaceKind, header_age,
    header_desc_id, header_forwarded_addr, header_is_forwarded, header_is_marked,
    header_is_remembered, header_space, make_forwarding_header, make_header,
};
use crate::scratch::ScratchArena;
use crate::stats::GcStats;
use flisp_common::OriginId;
use flisp_ir::{
    DescId, ObjectKind, SumEncoding, TypeDescriptor, native_field_words, native_pointer_indices,
    native_tag_is_gc_heap_ref,
};
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// 128-bit `Any` boundary representation (Section 7.1):
/// `desc_id` identifies the type; `payload` holds full-width scalar OR `HeapRef`.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(C)]
pub struct GcAny {
    pub desc_id: DescId,
    pub _pad: u32,
    pub payload: u64,
}

impl GcAny {
    pub const UNIT: GcAny = GcAny {
        desc_id: BuiltInDescs::UNIT,
        _pad: 0,
        payload: 0,
    };

    #[inline]
    pub const fn from_bool(b: bool) -> Self {
        Self {
            desc_id: BuiltInDescs::BOOL,
            _pad: 0,
            payload: b as u64,
        }
    }

    #[inline]
    pub const fn from_i64(v: i64) -> Self {
        Self {
            desc_id: BuiltInDescs::I64,
            _pad: 0,
            payload: v as u64,
        }
    }

    #[inline]
    pub const fn from_u64(v: u64) -> Self {
        Self {
            desc_id: BuiltInDescs::U64,
            _pad: 0,
            payload: v,
        }
    }

    #[inline]
    pub fn from_f64(v: f64) -> Self {
        Self {
            desc_id: BuiltInDescs::F64,
            _pad: 0,
            payload: v.to_bits(),
        }
    }

    #[inline]
    pub const fn from_char(c: char) -> Self {
        Self {
            desc_id: BuiltInDescs::CHAR,
            _pad: 0,
            payload: c as u64,
        }
    }

    #[inline]
    pub const fn from_symbol(sym_id: u32) -> Self {
        Self {
            desc_id: BuiltInDescs::SYMBOL,
            _pad: 0,
            payload: sym_id as u64,
        }
    }

    #[inline]
    pub const fn from_ref(desc_id: DescId, r: HeapRef) -> Self {
        Self {
            desc_id,
            _pad: 0,
            payload: r.0 as u64,
        }
    }

    #[inline]
    pub const fn as_ref(self) -> HeapRef {
        HeapRef(self.payload as usize)
    }
}

/// Non-GC immutable pointer-free buffer shared across isolates with atomic refcount (Section 9).
#[derive(Clone, Debug)]
pub struct SharedBuffer {
    pub elem_stride: u32,
    pub len: usize,
    pub bytes: Arc<[u8]>,
}

/// Individually managed Large-Object-Space entry (non-moving, mark-and-sweep).
struct LosEntry {
    ptr: HeapRef,
    layout: Layout,

}

#[derive(Clone, Debug)]
pub struct HeapConfig {
    pub nursery_bytes: usize,
    pub los_threshold: usize,
    pub tenure_age: u8,
    pub major_gc_threshold_bytes: usize,
    pub scratch_bytes: usize,
    /// When true, triggers GC at EVERY eligible allocation (Section 10 completion criteria!).
    pub stress_gc: bool,
    /// Poison reclaimed memory to catch stale pointers immediately.
    pub poison_freed: bool,
}

impl Default for HeapConfig {
    fn default() -> Self {
        Self {
            nursery_bytes: crate::nursery::DEFAULT_NURSERY_BYTES,
            los_threshold: 8 * 1024,
            tenure_age: 2,
            major_gc_threshold_bytes: 8 * 1024 * 1024,
            scratch_bytes: 256 * 1024,
            stress_gc: false,
            poison_freed: cfg!(debug_assertions),
        }
    }
}

/// Trait implemented by any root provider (VM stack, globals, continuations, parked tasks, native stack maps).
/// Visit each live root, propagating any replacement back to the owner before
/// returning. The collector may enumerate all roots again at a later phase.
pub trait RootSet {
    fn visit_roots(&mut self, visitor: &mut dyn FnMut(&mut HeapRef));
    fn visit_any_roots(&mut self, visitor: &mut dyn FnMut(&mut GcAny));
    /// Called after marking/evacuation (before mark bits are cleared or spaces flipped).
    /// Implementations update any relocated weak `HeapRef` and drop entries where `is_live` returns `false`.
    fn sweep_weak(&mut self, _is_live: &mut dyn FnMut(&mut HeapRef) -> bool) {}
    /// Ephemeron tracing (Hayes 1997): for each weak-keyed entry (such as a captured continuation
    /// keyed on its `weak_obj`), if `is_key_live(key)` is true, invoke `visit_val` on each of its
    /// retained value roots. Called to a fixed point during marking/minor collection and once
    /// during relocation after dead weak entries have been swept.
    fn visit_ephemerons(
        &mut self,
        _is_key_live: &mut dyn FnMut(HeapRef) -> bool,
        _visit_val: &mut dyn FnMut(&mut HeapRef),
    ) {
    }
}

/// Simple root container for tests and ad-hoc callers.
#[derive(Default)]
pub struct SimpleRoots<'a> {
    pub refs: Vec<&'a mut HeapRef>,
    pub anys: Vec<&'a mut GcAny>,
}

impl<'a> RootSet for SimpleRoots<'a> {
    fn visit_roots(&mut self, visitor: &mut dyn FnMut(&mut HeapRef)) {
        for r in &mut self.refs {
            visitor(*r);
        }
    }
    fn visit_any_roots(&mut self, visitor: &mut dyn FnMut(&mut GcAny)) {
        for a in &mut self.anys {
            visitor(*a);
        }
    }
}

/// Per-isolate precise generational garbage-collected heap:
/// Copying Nursery + Immix Mature Space + Large-Object Space + Scoped Scratch Arena.
pub struct Heap {
    pub config: HeapConfig,
    pub descriptors: Vec<TypeDescriptor>,
    nursery: Nursery,
    feedback: Feedback,
    shapes: Shapes,
    immix: ImmixSpace,
    los: HashMap<usize, LosEntry>,
    los_bytes: usize,
    /// Old objects (Immix or LOS) that may contain pointers into the nursery.
    /// Deduplicated in O(1) via `HEADER_REMEMBERED_BIT` in each object's 64-bit header!
    remembered_set: Vec<HeapRef>,
    buffer_cards: Vec<u64>,
    card_scratch: Vec<u64>,
    worklist: Vec<HeapRef>,
    inline_runs: Vec<InlineRun>,
    survivor_threshold: u8,
    marks: Vec<MarkBitmap>,
    block_cache: Vec<(usize, usize)>,
    /// Dynamic major-GC trigger threshold that scales with the live set.
    next_major_gc_threshold: usize,
    /// Opaque stable identity hashes preserved across GC relocation!
    identity_hashes: HashMap<usize, u64>,
    young_hashes: YoungHashes,
    next_identity_seed: u64,
    /// Scoped temporary storage for `with-scratch`.
    pub scratch: ScratchArena,
    pub stats: GcStats,
    /// Counter used in stress_gc mode to alternate minor and major collections.
    stress_counter: u64,
}

struct AggregateRoots<'a> {
    ordinary: &'a mut dyn RootSet,
    fields: &'a mut [u64],
    bitmap: &'a [u64],
}

impl RootSet for AggregateRoots<'_> {
    fn visit_roots(&mut self, visit: &mut dyn FnMut(&mut HeapRef)) {
        self.ordinary.visit_roots(visit);
        for i in native_pointer_indices(self.bitmap) {
            let word = &mut self.fields[i];
            let mut root = HeapRef(*word as usize);
            if !root.is_null() {
                visit(&mut root);
                *word = root.0 as u64;
            }
        }
    }

    fn visit_any_roots(&mut self, visit: &mut dyn FnMut(&mut GcAny)) {
        self.ordinary.visit_any_roots(visit);
    }

    fn sweep_weak(&mut self, is_live: &mut dyn FnMut(&mut HeapRef) -> bool) {
        self.ordinary.sweep_weak(is_live);
    }

    fn visit_ephemerons(
        &mut self,
        is_key_live: &mut dyn FnMut(HeapRef) -> bool,
        visit_val: &mut dyn FnMut(&mut HeapRef),
    ) {
        self.ordinary.visit_ephemerons(is_key_live, visit_val);
    }
}

const CARD_SLOTS: usize = 16;
const INLINE_SLOTS: usize = METADATA.count_ones() as usize * CARD_SLOTS;
const WORD_SLOTS: usize = u64::BITS as usize * CARD_SLOTS;
pub const CARD_BYTES: usize = CARD_SLOTS * size_of::<HeapRef>();
const FULL_BUFFER: u64 = 1 << 31;
const CARD_INDEX: u64 = METADATA & !FULL_BUFFER;

fn card_words(len: usize) -> usize {
    len.div_ceil(WORD_SLOTS)
}

fn card_base(header: u64) -> usize {
    ((header & CARD_INDEX) >> 8) as usize - 1
}

fn buffer_range_start(owner: HeapRef, slot: usize, count: usize, len: usize) -> Option<usize> {
    let offset = slot.wrapping_sub(owner.var_data_ptr() as usize);
    let start = offset / size_of::<HeapRef>();
    (offset.is_multiple_of(size_of::<HeapRef>()) && start <= len && count <= len - start).then_some(start)
}

#[derive(Default)]
struct SparsePrefix {
    common: HeapRef,
    indices: [usize; CARD_SLOTS],
    values: [HeapRef; CARD_SLOTS],
    count: usize,
}

impl SparsePrefix {
    fn gather(&mut self, slots: &[HeapRef]) -> usize {
        self.common = if slots[0] == slots[1] {
            slots[0]
        } else if slots[0] == slots[2] || slots[1] == slots[2] {
            slots[2]
        } else {
            return 0;
        };
        self.count = 0;
        #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { self.gather_avx2(slots) };
        }
        uniform_prefix(slots, self.common)
    }

    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64"))]
    #[target_feature(enable = "avx2")]
    unsafe fn gather_avx2(&mut self, slots: &[HeapRef]) -> usize {
        use std::arch::x86_64::{
            _mm256_and_si256, _mm256_castsi256_pd, _mm256_cmpeq_epi64, _mm256_loadu_si256,
            _mm256_movemask_pd, _mm256_set1_epi64x,
        };
        const GROUP: usize = 2 * CARD_SLOTS;
        let expected = _mm256_set1_epi64x(self.common.0 as i64);
        let bits = |v| _mm256_movemask_pd(_mm256_castsi256_pd(v)) as u32;
        let and = |a, b| _mm256_and_si256(a, b);
        let mut offset = 0;
        for group in slots.as_chunks::<GROUP>().0 {
            let equal = |i: usize| {
                let ptr = group.as_chunks::<4>().0[i].as_ptr();
                _mm256_cmpeq_epi64(unsafe { _mm256_loadu_si256(ptr.cast()) }, expected)
            };
            let (a, b, c, d) = (equal(0), equal(1), equal(2), equal(3));
            let (e, f, g, h) = (equal(4), equal(5), equal(6), equal(7));
            let lo = and(and(a, b), and(c, d));
            let hi = and(and(e, f), and(g, h));
            if bits(and(lo, hi)) != 15 {
                let mask = |a, b, c, d| bits(a) | bits(b) << 4 | bits(c) << 8 | bits(d) << 12;
                let mut outliers = !(mask(a, b, c, d) | mask(e, f, g, h) << 16);
                if outliers as u16 == u16::MAX || outliers >> CARD_SLOTS == u16::MAX as u32 {
                    break;
                }
                let mut n = self.count;
                while outliers != 0 {
                    if n == CARD_SLOTS {
                        return offset;
                    }
                    let index = outliers.trailing_zeros() as usize;
                    outliers &= outliers - 1;
                    self.indices[n] = offset + index;
                    self.values[n] = group[index];
                    n += 1;
                }
                self.count = n;
            }
            offset += GROUP;
        }
        offset
    }

    fn rewrite(&mut self, slots: &mut [HeapRef], mut visit: impl FnMut(&mut [HeapRef])) {
        let old = self.common;
        if !old.is_null() {
            visit(std::slice::from_mut(&mut self.common));
            if self.common != old {
                slots.fill(self.common);
            }
        }
        if self.count != 0 {
            visit(&mut self.values[..self.count]);
            for i in 0..self.count {
                slots[self.indices[i]] = self.values[i];
            }
        }
    }
}

#[inline]
fn uniform_prefix(slots: &[HeapRef], common: HeapRef) -> usize {
    let mut rest = slots;
    while let Some((group, tail)) = rest.split_first_chunk::<{ 4 * CARD_SLOTS }>() {
        if group[0] != common || reference_diff(group, common) != 0 {
            break;
        }
        rest = tail;
    }
    slots.len() - rest.len()
}

#[inline]
fn reference_diff(slots: &[HeapRef], first: HeapRef) -> usize {
    if first.is_null() {
        slots.iter().fold(0, |bits, slot| bits | slot.0)
    } else {
        slots.iter().fold(0, |diff, slot| diff | (slot.0 ^ first.0))
    }
}

#[inline]
fn differing_indices(card: &[HeapRef; CARD_SLOTS], first: HeapRef) -> impl Iterator<Item = usize> + use<> {
    const _: () = assert!(CARD_SLOTS == u16::BITS as usize);
    #[cfg(all(target_arch = "x86_64", target_pointer_width = "64", target_feature = "sse2"))]
    let mut mask = {
        use std::arch::x86_64::{
            _mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_packs_epi16, _mm_packs_epi32,
            _mm_set1_epi64x, _mm_setzero_si128, _mm_xor_si128,
        };
        let expected = unsafe { _mm_set1_epi64x(first.0 as i64) };
        let pair = |i: usize| unsafe {
            _mm_xor_si128(_mm_loadu_si128(card.as_chunks::<2>().0[i].as_ptr().cast()), expected)
        };
        let four = |i| unsafe { _mm_packs_epi32(pair(i), pair(i + 1)) };
        let eight = |i| unsafe { _mm_packs_epi16(four(i), four(i + 2)) };
        unsafe {
            let bytes = _mm_packs_epi16(eight(0), eight(4));
            !_mm_movemask_epi8(_mm_cmpeq_epi8(bytes, _mm_setzero_si128())) as u16
        }
    };
    #[cfg(not(all(target_arch = "x86_64", target_pointer_width = "64", target_feature = "sse2")))]
    let mut mask = card.iter().enumerate().fold(0u16, |mask, (i, v)| mask | (u16::from(*v != first) << i));
    std::iter::from_fn(move || {
        if mask == 0 { return None; }
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        Some(i)
    })
}

#[inline]
fn aggregate_run(shapes: &Shapes, slots: &[HeapRef], header: u64) -> Option<(usize, usize, Trace)> {
    if !aggregate(header_desc_id(header)) {
        return None;
    }
    let (bytes, trace) = shapes.layout(header);
    let mut previous = slots[0];
    let mut count = 1;
    for &obj in &slots[1..] {
        if obj.0 != previous.0 + bytes || unsafe { obj.read_header() } != header {
            break;
        }
        previous = obj;
        count += 1;
    }
    (count > 1).then_some((count, bytes, trace))
}

#[inline]
fn trace_buffer(mut slots: &mut [HeapRef], mut visit: impl FnMut(&mut [HeapRef])) {
    if slots.len() >= 4 * CARD_SLOTS {
        let mut batch = SparsePrefix::default();
        while slots.len() >= 4 * CARD_SLOTS {
            let len = batch.gather(slots);
            if len == 0 { break; }
            let (prefix, rest) = slots.split_at_mut(len);
            batch.rewrite(prefix, &mut visit);
            slots = rest;
        }
    }
    let (cards, tail) = slots.as_chunks_mut::<CARD_SLOTS>();
    for card in cards {
        let first = card[0];
        if first.is_null() {
            for i in differing_indices(card, HeapRef::NULL) { visit(std::slice::from_mut(&mut card[i])); }
        } else if first != card[1] || reference_diff(card, first) != 0 {
            visit(card);
        } else {
            let mut updated = first;
            visit(std::slice::from_mut(&mut updated));
            if updated != first {
                card.fill(updated);
            }
        }
    }
    if !tail.is_empty() {
        visit(tail);
    }
}

struct CopyCards {
    start: usize,
    len: usize,
    bits: u64,
}

impl CopyCards {
    fn candidates(&self, cards: &[u64], dst_start: usize, dst_base: usize) -> u64 {
        let inline = self.bits >> 8;
        let words = if self.len <= INLINE_SLOTS {
            std::slice::from_ref(&inline)
        } else {
            let base = card_base(self.bits);
            &cards[base..base + card_words(self.len)]
        };
        let src_end = self.start + (dst_base + WORD_SLOTS - dst_start);
        let upper = src_end / WORD_SLOTS;
        let lo = words.get(upper.wrapping_sub(1)).copied().unwrap_or(0);
        let hi = words.get(upper).copied().unwrap_or(0);
        let shift = src_end % WORD_SLOTS / CARD_SLOTS;
        let aligned = (u128::from(hi) << 64 | u128::from(lo)) >> shift;
        if src_end.is_multiple_of(CARD_SLOTS) {
            aligned as u64
        } else {
            (aligned | (aligned >> 1)) as u64
        }
    }
}

#[inline]
fn mark_buffer_card(words: &mut [u64], cached: &mut usize, owner: HeapRef, h: u64, slot: usize) -> u64 {
    let len = unsafe { owner.read_var_len() };
    let offset = slot.wrapping_sub(owner.var_data_ptr() as usize);
    let index = offset / size_of::<HeapRef>();
    let valid = index < len && offset.is_multiple_of(size_of::<HeapRef>());
    let card = index & !(CARD_SLOTS - 1);
    if valid && card + CARD_SLOTS <= len {
        *cached = owner.var_data_ptr() as usize + card * size_of::<HeapRef>();
    }
    if header_is_remembered(h) && h & METADATA == 0 {
        return 0;
    }
    if len <= INLINE_SLOTS {
        if len < 64 || !valid {
            return 0;
        }
        return (h & METADATA) | (1 << (8 + index / CARD_SLOTS));
    }
    let bits = h & METADATA;
    if bits == 0 || bits & FULL_BUFFER != 0 {
        return bits;
    }
    if !valid {
        return bits | FULL_BUFFER;
    }
    let word = &mut words[card_base(bits) + index / WORD_SLOTS];
    let bit = 1 << (index / CARD_SLOTS % u64::BITS as usize);
    if *word & bit == 0 {
        *word |= bit;
    }
    bits
}

#[inline]
fn object_layout(descriptors: &[TypeDescriptor], shapes: &Shapes, obj: HeapRef, header: u64) -> (usize, usize, Trace) {
    let id = header_desc_id(header);
    if aggregate(id) {
        let (bytes, trace) = shapes.layout(header);
        return (bytes, 8, trace);
    }
    let desc = &descriptors[id.0 as usize];
    let len = if desc.is_variable_size { unsafe { obj.read_var_len() } } else { 0 };
    let leaf = desc.is_pointer_free || (desc.is_variable_size && len == 0) || match id {
        BuiltInDescs::NATIVE_CLOSURE => {
            len <= 1 || (len <= 66 && unsafe { *obj.var_data_ptr().cast::<u64>().add(len - 1) == 0 })
        }
        BuiltInDescs::NATIVE_ANY_BOX => !native_tag_is_gc_heap_ref(unsafe { obj.payload_ptr().cast::<u64>().read() }),
        _ => false,
    };
    (desc.total_heap_bytes(len), desc.align.max(8) as usize, if leaf { Trace::Leaf } else { Trace::Deferred })
}

#[derive(Clone, Copy)]
struct InlineRun {
    first: HeapRef,
    count: u16,
    bytes: u16,
    mask: u32,
}

impl InlineRun {
    fn objects(&self) -> impl Iterator<Item = HeapRef> + '_ {
        (0..usize::from(self.count)).map(|i| HeapRef(self.first.0 + i * usize::from(self.bytes)))
    }
}

#[derive(Default)]
struct PendingMarks {
    slots: [HeapRef; CARD_SLOTS],
    used: usize,
}

impl PendingMarks {
    #[inline]
    fn push(&mut self, marker: &mut MajorMarker<'_>, obj: HeapRef) {
        self.slots[self.used] = obj;
        self.used += 1;
        if self.used == CARD_SLOTS {
            self.flush(marker);
        }
    }

    #[inline]
    fn flush(&mut self, marker: &mut MajorMarker<'_>) {
        if self.used != 0 {
            marker.mark_batch(&self.slots[..self.used]);
            self.used = 0;
        }
    }
}

struct MajorMarker<'a> {
    descriptors: &'a [TypeDescriptor],
    shapes: &'a Shapes,
    immix: &'a mut ImmixSpace,
    los: &'a HashMap<usize, LosEntry>,
    marks: &'a mut [MarkBitmap],
    young_marks: &'a mut [MarkBitmap],
    nursery_base: usize,
    queue: &'a mut Vec<HeapRef>,
    inline_runs: &'a mut Vec<InlineRun>,
    block_cache: &'a [(usize, usize)],
}

impl MajorMarker<'_> {
    #[inline]
    fn cached_block(&self, obj: HeapRef) -> Option<(usize, usize)> {
        let bucket = obj.0 / IMMIX_BLOCK_SIZE;
        let mask = self.block_cache.len() - 1;
        let mut entry = self.block_cache[bucket & mask];
        if obj.0 < entry.0 {
            entry = self.block_cache[bucket.wrapping_sub(1) & mask];
        }
        let (base, idx) = entry;
        let off = obj.0.wrapping_sub(base);
        (base != usize::MAX && off < IMMIX_BLOCK_SIZE).then_some((idx, off))
    }

    fn immix_location(&self, obj: HeapRef) -> (usize, usize) {
        let idx = self.immix.find_block(obj).expect("marked object outside Immix");
        (idx, obj.0 - self.immix.blocks[idx].base_addr())
    }

    fn mark_buffer(&mut self, mut slots: &[HeapRef]) {
        let first_run = self.inline_runs.len();
        let mut repeated = HeapRef::NULL;
        if slots.len() >= 4 * CARD_SLOTS && slots[0].is_null() {
            slots = &slots[uniform_prefix(slots, HeapRef::NULL)..];
        } else if slots.len() >= 4 * CARD_SLOTS {
            let mut batch = SparsePrefix::default();
            while slots.len() >= 4 * CARD_SLOTS {
                let len = batch.gather(slots);
                if len == 0 { break; }
                if batch.common != repeated && !batch.common.is_null() {
                    self.mark(batch.common);
                    repeated = batch.common;
                }
                if batch.count != 0 {
                    self.mark_batch(&batch.values[..batch.count]);
                }
                slots = &slots[len..];
            }
        }
        let mut pending = PendingMarks::default();
        while let Some((card, rest)) = slots.split_first_chunk::<CARD_SLOTS>() {
            let common = if card[0] == card[1] {
                card[0]
            } else if card[0] == card[2] || card[1] == card[2] {
                card[2]
            } else {
                slots = &slots[self.mark_batch(slots)..];
                continue;
            };
            slots = rest;
            let outliers = if common.is_null() {
                if reference_diff(card, HeapRef::NULL) == 0 { continue; }
                differing_indices(card, HeapRef::NULL)
            } else {
                if common != repeated {
                    self.mark(common);
                    repeated = common;
                }
                differing_indices(card, common)
            };
            for i in outliers {
                pending.push(self, card[i]);
            }
        }
        pending.flush(self);
        self.mark_batch(slots);
        let mut next = first_run;
        while let Some(&run) = self.inline_runs.get(next) {
            next += 1;
            self.mark_inline_run(run, &mut pending);
            pending.flush(self);
        }
    }

    fn mark_inline_run(&mut self, run: InlineRun, pending: &mut PendingMarks) {
        let mut mask = run.mask;
        while mask != 0 {
            let first = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            let mut recent = [HeapRef::NULL; 2];
            let mut visit = |child: HeapRef| {
                if child != recent[0] && child != recent[1] && !child.is_null() {
                    pending.push(self, child);
                    recent = [child, recent[0]];
                }
            };
            if mask == 0 {
                for obj in run.objects() {
                    visit(unsafe { obj.payload_ptr().cast::<u64>().add(first).cast::<HeapRef>().read() });
                }
                break;
            }
            let second = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            for obj in run.objects() {
                let data = obj.payload_ptr().cast::<u64>();
                let a = unsafe { data.add(first).cast::<HeapRef>().read() };
                let b = unsafe { data.add(second).cast::<HeapRef>().read() };
                visit(a);
                visit(b);
            }
        }
    }

    fn mark_batch(&mut self, slots: &[HeapRef]) -> usize {
        let marked = self.mark_run(slots);
        let consumed = marked.max(slots.len().min(CARD_SLOTS));
        for &obj in &slots[marked..consumed] {
            self.mark(obj);
        }
        consumed
    }

    #[inline]
    fn mark_run(&mut self, slots: &[HeapRef]) -> usize {
        let &[first, second, ..] = slots else { return 0 };
        if first.is_null() || second.0.wrapping_sub(first.0) >= IMMIX_BLOCK_SIZE {
            return 0;
        }
        let h = unsafe { first.read_header() };
        let card = &slots[..slots.len().min(CARD_SLOTS)];
        let Some((mut run, bytes, trace)) = aggregate_run(self.shapes, card, h) else { return 0 };
        let (map, idx, off) = match header_space(h) {
            SpaceKind::Immix => {
                let (idx, off) = self.cached_block(first).unwrap_or_else(|| self.immix_location(first));
                (&mut self.marks[idx], Some(idx), off)
            }
            SpaceKind::Nursery => {
                let off = first.0 - self.nursery_base;
                (&mut self.young_marks[off / IMMIX_BLOCK_SIZE], None, off % IMMIX_BLOCK_SIZE)
            }
            SpaceKind::LargeObject => return 0,
        };
        if off + (run - 1) * bytes >= IMMIX_BLOCK_SIZE {
            run = (IMMIX_BLOCK_SIZE - off).div_ceil(bytes);
        } else if run == CARD_SLOTS && slots.len() >= 2 * CARD_SLOTS {
            let available = (IMMIX_BLOCK_SIZE - off).min(usize::MAX - first.0);
            let limit = slots.len().min(available / bytes);
            for group in slots[run..limit.max(run)].as_chunks::<CARD_SLOTS>().0 {
                let base = first.0 + run * bytes;
                let address = |i| base + i * bytes;
                let diff = group.iter().enumerate().fold(0, |bits, (i, obj)| bits | (obj.0 ^ address(i)));
                if diff != 0 {
                    break;
                }
                let headers = (0..CARD_SLOTS).fold(0, |bits, i| bits | (unsafe { HeapRef(address(i)).read_header() } ^ h));
                if headers != 0 {
                    break;
                }
                run += CARD_SLOTS;
            }
        }
        let mut start = 0;
        while start < run {
            let (count, consumed) = map.insert_run(off + start * bytes, bytes, run - start);
            if count != 0 {
                if let Some(idx) = idx {
                    self.immix.mark_object(idx, slots[start], count * bytes);
                }
                match trace {
                    Trace::Leaf => {}
                    Trace::Inline(mask) if count > 2 => {
                        const _: () = assert!(IMMIX_BLOCK_SIZE <= u16::MAX as usize);
                        self.inline_runs.push(InlineRun {
                            first: slots[start], count: count as u16, bytes: bytes as u16, mask,
                        });
                    }
                    _ => self.queue.extend_from_slice(&slots[start..start + count]),
                }
            }
            start += consumed;
        }
        run
    }

    #[inline]
    fn mark(&mut self, obj: HeapRef) -> bool {
        if obj.is_null() {
            return false;
        }
        let (idx, off) = match self.cached_block(obj) {
            Some(location) => location,
            None => return self.mark_uncached(obj),
        };
        if !self.marks[idx].insert(off) {
            return false;
        }
        self.mark_immix(obj, idx, unsafe { obj.read_header() });
        true
    }

    #[inline]
    fn mark_immix(&mut self, obj: HeapRef, idx: usize, h: u64) {
        let (bytes, _, trace) = object_layout(self.descriptors, self.shapes, obj, h);
        self.immix.mark_object(idx, obj, bytes);
        if !matches!(trace, Trace::Leaf) {
            self.queue.push(obj);
        }
    }

    fn mark_uncached(&mut self, obj: HeapRef) -> bool {
        let h = unsafe { obj.read_header() };
        match header_space(h) {
            SpaceKind::Immix => {
                let (idx, off) = self.immix_location(obj);
                if !self.marks[idx].insert(off) {
                    return false;
                }
                self.mark_immix(obj, idx, h);
                return true;
            }
            SpaceKind::Nursery => {
                let off = obj.0 - self.nursery_base;
                if !self.young_marks[off / IMMIX_BLOCK_SIZE].insert(off % IMMIX_BLOCK_SIZE) {
                    return false;
                }
            }
            SpaceKind::LargeObject => {
                if header_is_marked(h) {
                    return false;
                }
                unsafe { obj.write_header(h | HEADER_MARKED_BIT) };
            }
        }
        if !matches!(object_layout(self.descriptors, self.shapes, obj, h).2, Trace::Leaf) {
            self.queue.push(obj);
        }
        true
    }

    fn is_live(&self, obj: HeapRef) -> bool {
        let off = obj.0.wrapping_sub(self.nursery_base);
        if let Some(marks) = self.young_marks.get(off / IMMIX_BLOCK_SIZE) {
            if marks.contains(off % IMMIX_BLOCK_SIZE) {
                return true;
            }
        }
        if let Some((idx, off)) = self.cached_block(obj) {
            return self.marks[idx].contains(off);
        }
        if let Some(idx) = self.immix.find_block(obj) {
            return self.marks[idx].contains(obj.0 - self.immix.blocks[idx].base_addr());
        }
        self.los.get(&obj.0).is_some_and(|entry| header_is_marked(unsafe { entry.ptr.read_header() }))
    }
}

#[derive(Default)]
struct YoungHashes {
    count: usize,
    buckets: u64,
}

impl YoungHashes {
    #[inline]
    fn bucket(obj: HeapRef) -> u64 {
        1 << (obj.0 / CARD_BYTES % u64::BITS as usize)
    }

    fn insert(&mut self, obj: HeapRef) {
        self.count += 1;
        self.buckets |= Self::bucket(obj);
    }
}

struct Evacuation<'a> {
    descriptors: &'a [TypeDescriptor],
    nursery: &'a mut Nursery,
    shapes: &'a Shapes,
    immix: &'a mut ImmixSpace,
    identity_hashes: &'a mut HashMap<usize, u64>,
    pending_hashes: YoungHashes,
    copied_hashes: YoungHashes,
    promoted: usize,
    stats: &'a mut GcStats,
    queue: &'a mut Vec<HeapRef>,
    cursor: usize,
    tenure_age: u8,
    survivors: [usize; 8],
}

impl Evacuation<'_> {
    #[inline]
    fn evacuate(&mut self, old_ref: HeapRef) -> HeapRef {
        if self.nursery.contains(old_ref) {
            self.evacuate_from(old_ref)
        } else {
            old_ref
        }
    }

    #[inline]
    fn evacuate_from(&mut self, old_ref: HeapRef) -> HeapRef {
        let header = unsafe { old_ref.read_header() };
        if header_is_forwarded(header) {
            header_forwarded_addr(header)
        } else {
            self.copy_from(old_ref, header)
        }
    }

    fn copy_from(&mut self, old_ref: HeapRef, header: u64) -> HeapRef {
        let (root, slots) = self.copy_one(old_ref, header);
        self.scan_inline(root, slots);
        root
    }

    #[inline]
    fn scan_inline(&mut self, mut obj: HeapRef, mut slots: u32) {
        let (base, limit) = self.nursery.from_range();
        while slots != 0 {
            let data = obj.payload_ptr().cast::<HeapRef>();
            let mut next = (HeapRef::NULL, 0);
            while slots != 0 {
                let slot = unsafe { data.add(slots.trailing_zeros() as usize) };
                slots &= slots - 1;
                let target = unsafe { slot.read() };
                if target.0.wrapping_sub(base) >= limit - base {
                    continue;
                }
                let h = unsafe { target.read_header() };
                let updated = if header_is_forwarded(h) {
                    header_forwarded_addr(h)
                } else {
                    let child = self.copy_one(target, h);
                    if child.1 != 0 {
                        if next.1 != 0 {
                            self.queue.push(next.0);
                        }
                        next = child;
                    }
                    child.0
                };
                unsafe { slot.write(updated) };
            }
            (obj, slots) = next;
        }
    }

    fn copy_one(&mut self, old_ref: HeapRef, header: u64) -> (HeapRef, u32) {
        let desc_id = header_desc_id(header);
        let age = header_age(header);
        let (total_bytes, align, trace) = object_layout(self.descriptors, self.shapes, old_ref, header);
        let (new_ref, space, next_age) = if age < self.tenure_age
            && let Some(dst) = self.nursery.alloc_to(&mut self.cursor, total_bytes, align)
        {
            let next = age + 1;
            self.survivors[next as usize] += total_bytes;
            (dst, SpaceKind::Nursery, next)
        } else {
            self.promoted += total_bytes;
            (self.immix.alloc(total_bytes, align), SpaceKind::Immix, age)
        };
        unsafe {
            let src = old_ref.payload_ptr();
            let dst = new_ref.payload_ptr();
            match total_bytes - crate::HEADER_SIZE {
                0 => {}
                8 => std::ptr::copy_nonoverlapping(src, dst, 8),
                16 => std::ptr::copy_nonoverlapping(src, dst, 16),
                24 => std::ptr::copy_nonoverlapping(src, dst, 24),
                32 => std::ptr::copy_nonoverlapping(src, dst, 32),
                40 => std::ptr::copy_nonoverlapping(src, dst, 40),
                bytes => std::ptr::copy_nonoverlapping(src, dst, bytes),
            }
        }
        self.finish_copy(old_ref, new_ref, space, make_header(desc_id, space, next_age) | (header & METADATA));
        match trace {
            Trace::Leaf => {}
            Trace::Inline(mask) if space == SpaceKind::Nursery => return (new_ref, mask),
            _ => self.queue.push(new_ref),
        }
        (new_ref, 0)
    }

    #[inline]
    fn finish_copy(&mut self, old_ref: HeapRef, new_ref: HeapRef, space: SpaceKind, header: u64) {
        unsafe {
            new_ref.write_header(header);
            old_ref.write_header(make_forwarding_header(new_ref));
        }
        if self.pending_hashes.buckets & YoungHashes::bucket(old_ref) != 0 {
            self.relocate_hash(old_ref, new_ref, space);
        }
    }

    fn copy_run(&mut self, slots: &mut [HeapRef]) -> Option<(usize, SpaceKind)> {
        let first = slots[0];
        let h = unsafe { first.read_header() };
        if header_is_forwarded(h) {
            return None;
        }
        let (count, bytes, trace) = aggregate_run(self.shapes, slots, h)?;
        let slots = &mut slots[..count];
        let total = bytes * count;
        if total > self.nursery.from_range().1 - first.0 {
            return None;
        }
        let age = header_age(h);
        let (mut dst, space, next_age) = if age >= self.tenure_age {
            let dst = self.immix.try_alloc_active(total, 8)?;
            self.promoted += total;
            (dst, SpaceKind::Immix, age)
        } else {
            let dst = self.nursery.alloc_to(&mut self.cursor, total, 8)?;
            self.survivors[age as usize + 1] += total;
            (dst, SpaceKind::Nursery, age + 1)
        };
        let header = make_header(header_desc_id(h), space, next_age) | (h & METADATA);
        unsafe { std::ptr::copy_nonoverlapping(first.as_ptr(), dst.as_ptr(), total) };
        let mut src = first;
        for slot in slots.iter_mut() {
            self.finish_copy(src, dst, space, header);
            *slot = dst;
            src.0 += bytes;
            dst.0 += bytes;
        }
        match trace {
            Trace::Leaf => {}
            Trace::Inline(mask) if space == SpaceKind::Nursery => {
                for &obj in slots.iter() {
                    self.scan_inline(obj, mask);
                }
            }
            _ => self.queue.extend_from_slice(slots),
        }
        Some((count, space))
    }

    fn relocate_hash(&mut self, old_ref: HeapRef, new_ref: HeapRef, space: SpaceKind) {
        if let Some(hash) = self.identity_hashes.remove(&old_ref.0) {
            self.pending_hashes.count -= 1;
            if self.pending_hashes.count == 0 {
                self.pending_hashes.buckets = 0;
            }
            if space == SpaceKind::Nursery {
                self.copied_hashes.insert(new_ref);
            }
            self.identity_hashes.insert(new_ref.0, hash);
        }
    }

    #[inline]
    fn scan_slot(&mut self, slot: *mut HeapRef, (base, limit): (usize, usize), old: bool) -> bool {
        let target = unsafe { slot.read() };
        if target.0.wrapping_sub(base) >= limit - base {
            return false;
        }
        let updated = self.evacuate_from(target);
        unsafe { slot.write(updated) };
        old && self.nursery.contains_in_to_space(updated)
    }

    #[inline]
    fn scan_part<const OLD: bool>(&mut self, mut part: &mut [HeapRef], from: (usize, usize)) -> bool {
        let mut young = false;
        if part.len() >= 2 && part[0].0.wrapping_sub(from.0) < from.1 - from.0 {
            let first = part[0];
            if first == part[1] {
                let moved = self.evacuate_from(first);
                young = OLD && self.nursery.contains_in_to_space(moved);
                part[..2].fill(moved);
                for slot in &mut part[2..] {
                    if *slot == first {
                        *slot = moved;
                    } else {
                        young |= self.scan_slot(slot, from, OLD);
                    }
                }
                return young;
            }
            if let Some((count, space)) = self.copy_run(part) {
                young = OLD && space == SpaceKind::Nursery;
                part = &mut part[count..];
            }
        }
        for slot in part {
            young |= self.scan_slot(slot, from, OLD);
        }
        young
    }

    #[inline]
    fn scan_range<const OLD: bool>(&mut self, data: *mut HeapRef, start: usize, end: usize) -> bool {
        let slots = unsafe { std::slice::from_raw_parts_mut(data.add(start), end - start) };
        let from = self.nursery.from_range();
        let mut young = false;
        trace_buffer(slots, |part| young |= self.scan_part::<OLD>(part, from));
        young
    }

    fn scan_buffer(&mut self, obj: HeapRef, h: u64, cards: &mut Vec<u64>) -> bool {
        let len = unsafe { obj.read_var_len() };
        let data = obj.var_data_ptr().cast::<HeapRef>();
        let mut bits = h & METADATA;
        let count = card_words(len);
        if len < 64 || (len > INLINE_SLOTS && bits == 0 && cards.len() + count > (CARD_INDEX >> 8) as usize) {
            self.stats.remembered_buffer_slots += len as u64;
            let keep = self.scan_range::<true>(data, 0, len);
            if keep != header_is_remembered(h) {
                unsafe { obj.write_header(h ^ HEADER_REMEMBERED_BIT) };
            }
            return keep;
        }
        let mut inline = bits >> 8;
        let full = bits == 0 || (len > INLINE_SLOTS && bits & FULL_BUFFER != 0);
        let words = if len <= INLINE_SLOTS {
            std::slice::from_mut(&mut inline)
        } else {
            if bits == 0 {
                bits = ((cards.len() + 1) as u64) << 8;
                cards.resize(cards.len() + count, 0);
            }
            let base = card_base(bits);
            &mut cards[base..base + count]
        };
        let mut keep = false;
        let mut scanned = 0;
        for (i, word) in words.iter_mut().enumerate() {
            let base = i * WORD_SLOTS;
            let mut dirty = if full {
                let count = (len - base).min(WORD_SLOTS).div_ceil(CARD_SLOTS);
                u64::MAX >> (u64::BITS as usize - count)
            } else if *word != 0 {
                *word
            } else {
                continue;
            };
            let mut survivors = 0;
            if dirty == u64::MAX {
                let slots = unsafe { std::slice::from_raw_parts_mut(data.add(base), (len - base).min(WORD_SLOTS)) };
                let mut batch = SparsePrefix::default();
                let covered = batch.gather(slots);
                if covered != 0 {
                    let from = self.nursery.from_range();
                    batch.rewrite(&mut slots[..covered], |part| { self.scan_part::<false>(part, from); });
                    scanned += covered;
                    let mask = u64::MAX >> (u64::BITS as usize - covered / CARD_SLOTS);
                    dirty &= !mask;
                    if self.nursery.contains_in_to_space(batch.common) {
                        survivors = mask;
                    } else {
                        for j in 0..batch.count {
                            if self.nursery.contains_in_to_space(batch.values[j]) {
                                survivors |= 1 << (batch.indices[j] / CARD_SLOTS);
                            }
                        }
                    }
                }
            }
            while dirty != 0 {
                let card = dirty.trailing_zeros();
                dirty &= dirty - 1;
                let start = base + card as usize * CARD_SLOTS;
                let end = (start + CARD_SLOTS).min(len);
                scanned += end - start;
                if self.scan_range::<true>(data, start, end) {
                    survivors |= 1 << card;
                }
            }
            keep |= survivors != 0;
            *word = survivors;
        }
        bits = if len <= INLINE_SLOTS { inline << 8 } else { bits & CARD_INDEX };
        self.stats.remembered_buffer_slots += scanned as u64;
        let header = (h & !(METADATA | HEADER_REMEMBERED_BIT)) | bits
            | if keep { HEADER_REMEMBERED_BIT } else { 0 };
        if header != h {
            unsafe { obj.write_header(header) };
        }
        keep
    }

    fn scan(&mut self, obj: HeapRef, h: u64, cards: &mut Vec<u64>) -> bool {
        let old = header_space(h) != SpaceKind::Nursery;
        let desc = header_desc_id(h);
        if desc == BuiltInDescs::BUF_REF {
            if old {
                return self.scan_buffer(obj, h, cards);
            }
            return self.scan_range::<false>(obj.var_data_ptr().cast(), 0, unsafe { obj.read_var_len() });
        }
        let from = self.nursery.from_range();
        let mut remembered = false;
        Heap::for_each_child_slot(self.descriptors, self.shapes, obj, h, |slot| {
            remembered |= self.scan_slot(slot, from, old);
        });
        Heap::refresh_slice_ptr(obj, desc);
        remembered
    }

    fn next_threshold(&self) -> u8 {
        let mut total = 0;
        for (age, bytes) in self.survivors.iter().enumerate().skip(1) {
            total += bytes;
            if total > self.nursery.to_capacity() / 2 {
                return age as u8;
            }
        }
        7
    }
}

impl Heap {
    pub fn new(mut config: HeapConfig) -> Self {
        config.los_threshold = config.los_threshold.min(crate::immix::IMMIX_BLOCK_SIZE);
        let nursery = Nursery::new(config.nursery_bytes);
        let scratch = ScratchArena::new(config.scratch_bytes);
        let next_major_gc_threshold = config.major_gc_threshold_bytes;
        Self {
            config,
            descriptors: BuiltInDescs::builtin_table(),
            nursery,
            feedback: Feedback::default(),
            shapes: Shapes::default(),
            immix: ImmixSpace::new(),
            los: HashMap::new(),
            los_bytes: 0,
            remembered_set: Vec::with_capacity(256),
            buffer_cards: Vec::new(),
            card_scratch: Vec::new(),
            worklist: Vec::with_capacity(1024),
            inline_runs: Vec::new(),
            survivor_threshold: 7,
            marks: Vec::new(),
            block_cache: Vec::new(),
            next_major_gc_threshold,
            identity_hashes: HashMap::new(),
            young_hashes: YoungHashes::default(),
            next_identity_seed: 0x9E37_79B9_7F4A_7C15,
            scratch,
            stats: GcStats::default(),
            stress_counter: 0,
        }
    }

    pub fn contains_ptr(&self, ptr: HeapRef) -> bool {
        !ptr.is_null()
            && (self.nursery.contains(ptr) || self.immix.contains(ptr) || self.los.contains_key(&ptr.0))
    }

    pub fn register_descriptor(&mut self, mut desc: TypeDescriptor) -> DescId {
        let id = DescId(self.descriptors.len() as u32);
        desc.id = id;
        desc.compute_fingerprint();
        self.descriptors.push(desc);
        id
    }

    #[inline]
    pub fn descriptor(&self, id: DescId) -> &TypeDescriptor {
        &self.descriptors[id.0 as usize]
    }

    #[inline]
    pub fn is_desc_scalar(&self, id: DescId) -> bool {
        self.descriptors[id.0 as usize].kind == ObjectKind::Scalar
    }

    /// Stable opaque identity hash preserved across arbitrary GC relocations (Section 3.2).
    pub fn identity_hash(&mut self, r: HeapRef) -> u64 {
        if r.is_null() {
            return 0;
        }
        *self.identity_hashes.entry(r.0).or_insert_with(|| {
            if self.nursery.contains(r) {
                self.young_hashes.insert(r);
            }
            self.next_identity_seed = self.next_identity_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.next_identity_seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
    }

    /// Generational write barrier: call whenever storing a `HeapRef` into a field of `owner`.
    /// O(1) header-bit deduplication — zero hashing, zero allocations!
    #[inline]
    pub fn write_barrier(&mut self, owner: HeapRef, value: HeapRef) {
        self.write_barrier_at(owner, value, 0);
    }

    #[inline]
    pub fn write_barrier_at(&mut self, owner: HeapRef, value: HeapRef, slot: usize) {
        if owner.is_null() || !self.nursery.contains(value) {
            return;
        }
        let h = unsafe { owner.read_header() };
        if header_space(h) == SpaceKind::Nursery {
            return;
        }
        let remembered = header_is_remembered(h);
        let buffer = header_desc_id(h) == BuiltInDescs::BUF_REF;
        if remembered && !buffer {
            return;
        }
        let mut updated = h | HEADER_REMEMBERED_BIT;
        if buffer {
            let cards = mark_buffer_card(
                &mut self.buffer_cards, &mut self.nursery.window.dirty_card, owner, h, slot,
            );
            updated = (updated & !METADATA) | cards;
            if updated == h {
                return;
            }
        }
        self.remember_owner(owner, h, updated);
    }

    #[inline]
    fn remember_owner(&mut self, owner: HeapRef, h: u64, updated: u64) {
        unsafe { owner.write_header(updated) };
        if !header_is_remembered(h) {
            self.remembered_set.push(owner);
            self.stats.write_barrier_hits += 1;
        }
    }

    pub fn write_barrier_copy(&mut self, owner: HeapRef, source: HeapRef, src_slot: usize, slots: &[HeapRef]) {
        let mut cards = None;
        if !source.is_null() {
            let h = unsafe { source.read_header() };
            if header_space(h) != SpaceKind::Nursery {
                if !header_is_remembered(h) {
                    return;
                }
                let bits = h & METADATA;
                if bits != 0 && header_desc_id(h) == BuiltInDescs::BUF_REF {
                    let len = unsafe { source.read_var_len() };
                    if len <= INLINE_SLOTS || bits & FULL_BUFFER == 0 {
                        cards = buffer_range_start(source, src_slot, slots.len(), len)
                            .map(|start| CopyCards { start, len, bits });
                    }
                }
            }
        }
        self.remember_buffer_range(owner, slots.as_ptr() as usize, slots.len(), Some(slots), cards);
    }

    pub fn write_barrier_fill(&mut self, owner: HeapRef, value: HeapRef, slot: usize, count: usize) {
        if self.nursery.contains(value) {
            self.remember_buffer_range(owner, slot, count, None, None);
        }
    }

    fn remember_buffer_range(
        &mut self,
        owner: HeapRef,
        slot: usize,
        count: usize,
        copied: Option<&[HeapRef]>,
        source: Option<CopyCards>,
    ) {
        if owner.is_null() || count == 0 {
            return;
        }
        let h = unsafe { owner.read_header() };
        let bits = h & METADATA;
        if header_space(h) == SpaceKind::Nursery || (header_is_remembered(h) && bits == 0) {
            return;
        }
        debug_assert_eq!(header_desc_id(h), BuiltInDescs::BUF_REF);
        let len = unsafe { owner.read_var_len() };
        if len > INLINE_SLOTS && bits & FULL_BUFFER != 0 {
            return;
        }
        let has_young = |slots: &[HeapRef]| slots.iter().any(|&value| self.nursery.contains(value));
        let Some(start) = buffer_range_start(owner, slot, count, len)
            .filter(|_| len >= 64 && (len <= INLINE_SLOTS || bits != 0))
        else {
            if copied.is_none_or(has_young) {
                let full = if len > INLINE_SLOTS && bits != 0 { bits | FULL_BUFFER } else { 0 };
                self.remember_owner(owner, h, (h & !METADATA) | full | HEADER_REMEMBERED_BIT);
            }
            return;
        };
        let mut inline = bits >> 8;
        let end = start + count;
        let mut changed = false;
        for i in start / WORD_SLOTS..card_words(end) {
            let base = i * WORD_SLOTS;
            let candidates = source.as_ref().map_or(u64::MAX, |src| src.candidates(&self.buffer_cards, start, base));
            if candidates == 0 {
                continue;
            }
            let word = if len <= INLINE_SLOTS {
                &mut inline
            } else {
                &mut self.buffer_cards[card_base(bits) + i]
            };
            let left = start.saturating_sub(base) / CARD_SLOTS;
            let right = (end - base).min(WORD_SLOTS).div_ceil(CARD_SLOTS);
            let mut add = candidates & !*word & (u64::MAX << left) & (u64::MAX >> (u64::BITS as usize - right));
            if let Some(slots) = copied {
                let mut pending = add;
                while pending != 0 {
                    let card = pending.trailing_zeros();
                    pending &= pending - 1;
                    let lo = base + card as usize * CARD_SLOTS;
                    let from = lo.saturating_sub(start);
                    let to = (lo + CARD_SLOTS).min(end) - start;
                    if !has_young(&slots[from..to]) {
                        add &= !(1 << card);
                    }
                }
            }
            if add != 0 {
                *word |= add;
                changed = true;
            }
        }
        if changed {
            let cards = if len <= INLINE_SLOTS { inline << 8 } else { bits };
            let updated = (h & !METADATA) | cards | HEADER_REMEMBERED_BIT;
            if updated != h {
                self.remember_owner(owner, h, updated);
            }
        }
    }

    /// Write barrier helper for storing a `GcAny` into `owner`.
    #[inline]
    pub fn write_barrier_any(&mut self, owner: HeapRef, val: GcAny) {
        if !self.is_desc_scalar(val.desc_id) {
            self.write_barrier(owner, val.as_ref());
        }
    }

    /// Allocate a fixed-size heap object, triggering collection if needed (or always in stress_gc mode).
    pub fn alloc_fixed(
        &mut self,
        desc_id: DescId,
        origin: OriginId,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        if self.config.stress_gc {
            self.stress_collect(roots);
        }
        let (total_bytes, align) = {
            let d = self.descriptor(desc_id);
            assert!(!d.is_variable_size);
            (d.total_heap_bytes(0), d.align.max(8) as usize)
        };
        let ptr = self.alloc_raw::<true>(total_bytes, align, desc_id, roots);
        self.stats.record_alloc(desc_id, total_bytes, origin);
        ptr
    }

    /// Allocate a variable-size heap object (Buffer, String, Closure, BigInt, etc.).
    pub fn alloc_var(
        &mut self,
        desc_id: DescId,
        var_len: usize,
        origin: OriginId,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        if desc_id == BuiltInDescs::NATIVE_CLOSURE {
            let payload = var_len.checked_sub(1).expect("closure requires a code word");
            let fields = native_field_words(payload);
            assert_eq!(payload - fields, flisp_ir::native_bitmap_words(fields));
        }
        self.alloc_variable::<true>(desc_id, var_len, origin, roots)
    }

    #[inline]
    pub unsafe fn alloc_uninit_var(
        &mut self,
        desc_id: DescId,
        var_len: usize,
        origin: OriginId,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        self.alloc_variable::<false>(desc_id, var_len, origin, roots)
    }

    #[inline]
    pub unsafe fn try_alloc_packed<const ZERO: bool>(
        &mut self, desc: DescId, len: usize, origin: OriginId,
    ) -> Option<HeapRef> {
        let payload = len.checked_mul(BuiltInDescs::packed_stride(desc)?)?;
        let bytes = flisp_ir::checked_align_up(payload.checked_add(crate::HEADER_SIZE + size_of::<usize>())?, 8)?;
        if self.config.stress_gc || bytes >= self.los_threshold() { return None; }
        let obj = self.nursery.reserve(bytes, 8)?;
        unsafe {
            obj.write_header(make_header(desc, SpaceKind::Nursery, 0));
            obj.write_var_len(len);
            if ZERO { obj.var_data_ptr().write_bytes(0, payload); }
        }
        self.stats.record_alloc(desc, bytes, origin);
        Some(obj)
    }

    #[inline]
    fn alloc_variable<const ZERO: bool>(
        &mut self,
        desc_id: DescId,
        var_len: usize,
        origin: OriginId,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        assert!(!aggregate(desc_id));
        if self.config.stress_gc {
            self.stress_collect(roots);
        }
        let desc = self.descriptor(desc_id);
        assert!(desc.is_variable_size);
        let bytes = desc.total_heap_bytes(var_len);
        let ptr = self.alloc_raw::<ZERO>(bytes, desc.align.max(8) as usize, desc_id, roots);
        unsafe { ptr.write_var_len(var_len) };
        self.stats.record_alloc(desc_id, bytes, origin);
        ptr
    }

    #[inline]
    fn los_threshold(&self) -> usize {
        self.config.los_threshold.min(crate::immix::IMMIX_BLOCK_SIZE)
    }

    pub fn allocation_window(&mut self) -> *mut AllocationWindow {
        self.nursery.window.cutoff = if self.config.stress_gc { 0 } else { self.los_threshold() };
        self.nursery.window.as_ptr()
    }

    #[inline]
    pub fn flush_allocations(&mut self) {
        let window = &mut self.nursery.window;
        if window.records != 0 {
            self.stats.record_batch(BuiltInDescs::NATIVE_RECORD, window.records, window.record_bytes as usize);
            window.records = 0;
            window.record_bytes = 0;
        }
        if window.sums != 0 {
            self.stats.record_batch(BuiltInDescs::NATIVE_SUM, window.sums, window.sum_bytes as usize);
            window.sums = 0;
            window.sum_bytes = 0;
        }
        for (counters, desc) in window.buffers.iter_mut().zip(AllocationWindow::BUFFERS) {
            if counters[0] != 0 {
                let [count, bytes] = std::mem::take(counters);
                self.stats.record_batch(desc, count, bytes as usize);
            }
        }
    }

    pub unsafe fn native_fields(&self, obj: HeapRef) -> (&[u64], NativeBitmap<'_>) {
        let header = unsafe { obj.read_header() };
        let desc = header_desc_id(header);
        assert!(aggregate(desc));
        let (count, mask) = self.shapes.decode(header);
        (unsafe { std::slice::from_raw_parts(Shapes::data(obj, desc), count) }, mask)
    }

    #[inline]
    pub fn alloc_native_words(
        &mut self,
        desc: DescId,
        prefix: &[u64],
        fields: &mut [u64],
        bitmap: &[u64],
        origin: OriginId,
        site: u32,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        assert_eq!(prefix.len(), usize::from(desc != BuiltInDescs::NATIVE_RECORD));
        let mut rooted = AggregateRoots { ordinary: roots, fields, bitmap };
        if desc == BuiltInDescs::NATIVE_CLOSURE {
            Shapes::validate(rooted.fields.len(), bitmap);
            let len = prefix.len() + rooted.fields.len() + bitmap.len();
            let obj = unsafe { self.alloc_uninit_var(desc, len, origin, &mut rooted) };
            unsafe {
                let data = obj.var_data_ptr().cast::<u64>();
                data.write(prefix[0]);
                let dest = data.add(1);
                std::ptr::copy_nonoverlapping(rooted.fields.as_ptr(), dest, rooted.fields.len());
                std::ptr::copy_nonoverlapping(bitmap.as_ptr(), dest.add(rooted.fields.len()), bitmap.len());
            }
            return obj;
        }
        assert!(aggregate(desc));
        let shape = self.shapes.encode(rooted.fields.len(), bitmap);
        let bytes = 8 * (1 + prefix.len() + rooted.fields.len());
        let mut placement = if self.config.stress_gc {
            self.stress_collect(&mut rooted);
            Placement::Young
        } else if site == 0 || bytes >= self.los_threshold() {
            Placement::Young
        } else {
            self.feedback.decide(site, &mut self.nursery.window)
        };
        if placement == Placement::Mature
            && self.immix.live_bytes() + self.los_bytes >= self.next_major_gc_threshold
        {
            self.collect_major(&mut rooted);
            if !self.feedback.is_mature(site) {
                placement = Placement::Young;
            }
        }
        let obj = if placement == Placement::Mature {
            self.stats.pretenured_bytes += bytes as u64;
            self.alloc_mature(bytes, 8, desc, bitmap.iter().any(|&b| b != 0))
        } else {
            self.alloc_raw::<false>(bytes, 8, desc, &mut rooted)
        };
        unsafe {
            obj.write_header(obj.read_header() | shape);
            let data = obj.payload_ptr().cast::<u64>();
            std::ptr::copy_nonoverlapping(prefix.as_ptr(), data, prefix.len());
            std::ptr::copy_nonoverlapping(rooted.fields.as_ptr(), data.add(prefix.len()), rooted.fields.len());
        }
        if matches!(placement, Placement::Sample) && self.nursery.contains(obj) {
            self.feedback.sample(site, obj);
        }
        self.stats.record_alloc(desc, bytes, origin);
        obj
    }

    pub fn alloc_string(&mut self, s: &str, origin: OriginId, roots: &mut dyn RootSet) -> HeapRef {
        let r = unsafe { self.alloc_uninit_var(BuiltInDescs::STRING, s.len(), origin, roots) };
        unsafe {
            std::ptr::copy_nonoverlapping(s.as_ptr(), r.var_data_ptr(), s.len());
        }
        r
    }

    pub fn read_string(&self, r: HeapRef) -> &str {
        unsafe {
            let len = r.read_var_len();
            let slice = std::slice::from_raw_parts(r.var_data_ptr(), len);
            std::str::from_utf8_unchecked(slice)
        }
    }

    /// Convenience: allocate a `Cell<Any>` on the managed heap.
    pub fn alloc_cell_any(
        &mut self,
        init: GcAny,
        origin: OriginId,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        // Ensure `init` survives if alloc triggers stress GC!
        let mut init_val = init;
        struct CombinedRoots<'a> {
            inner: &'a mut dyn RootSet,
            extra: &'a mut GcAny,
        }
        impl<'a> RootSet for CombinedRoots<'a> {
            fn visit_roots(&mut self, v: &mut dyn FnMut(&mut HeapRef)) {
                self.inner.visit_roots(v);
            }
            fn visit_any_roots(&mut self, v: &mut dyn FnMut(&mut GcAny)) {
                self.inner.visit_any_roots(v);
                v(self.extra);
            }
            fn sweep_weak(&mut self, is_live: &mut dyn FnMut(&mut HeapRef) -> bool) {
                self.inner.sweep_weak(is_live);
            }
            fn visit_ephemerons(
                &mut self,
                is_key_live: &mut dyn FnMut(HeapRef) -> bool,
                visit_val: &mut dyn FnMut(&mut HeapRef),
            ) {
                self.inner.visit_ephemerons(is_key_live, visit_val);
            }
        }
        let mut combined = CombinedRoots {
            inner: roots,
            extra: &mut init_val,
        };
        let r = self.alloc_fixed(BuiltInDescs::CELL_ANY, origin, &mut combined);
        unsafe {
            *(r.payload_ptr() as *mut GcAny) = init_val;
        }
        self.write_barrier_any(r, init_val);
        r
    }

    #[inline]
    pub fn cell_any_get(&self, cell: HeapRef) -> GcAny {
        unsafe { *(cell.payload_ptr() as *const GcAny) }
    }

    #[inline]
    pub fn cell_any_set(&mut self, cell: HeapRef, val: GcAny) {
        unsafe {
            *(cell.payload_ptr() as *mut GcAny) = val;
        }
        self.write_barrier_any(cell, val);
    }

    #[inline]
    fn alloc_raw<const ZERO: bool>(
        &mut self,
        total_bytes: usize,
        align: usize,
        desc_id: DescId,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        assert!(align.is_power_of_two());
        if total_bytes >= self.los_threshold() {
            // Large-Object Space: non-moving allocation
            if self.los_bytes + self.immix.live_bytes() >= self.next_major_gc_threshold {
                self.collect_major(roots);
            }
            return self.alloc_los::<ZERO>(total_bytes, align, desc_id);
        }

        // Objects larger than the entire nursery bypass nursery directly to Immix
        // (avoiding a fruitless minor GC on every allocation when nursery_size < los_threshold).
        if total_bytes <= self.nursery.capacity() {
            let mut cursor = self.nursery.window.cursor;
            let obj = self.nursery.reserve(total_bytes, align).or_else(|| {
                self.collect_minor(roots);
                cursor = self.nursery.window.cursor;
                self.nursery.reserve(total_bytes, align)
            });
            if let Some(ptr) = obj {
                if align > 8 {
                    self.stats.current_live_bytes += ptr.0 - cursor;
                }
                unsafe {
                    ptr.write_header(make_header(desc_id, SpaceKind::Nursery, 0));
                    if ZERO {
                        std::ptr::write_bytes(ptr.payload_ptr(), 0, total_bytes - crate::HEADER_SIZE);
                    }
                }
                return ptr;
            }
        } else if self.immix.live_bytes() + self.los_bytes >= self.next_major_gc_threshold {
            self.collect_major(roots);
        }

        // Still didn't fit in nursery -> allocate directly in Immix mature space.
        // Pre-remember pointerful objects so initializing writes whose barrier was elided
        // under the fresh-allocation assumption are still traced on the next minor GC.
        let has_ptrs = !self.descriptors[desc_id.0 as usize].is_pointer_free;
        let obj = self.alloc_mature(total_bytes, align, desc_id, has_ptrs);
        if ZERO {
            unsafe { std::ptr::write_bytes(obj.payload_ptr(), 0, total_bytes - crate::HEADER_SIZE) };
        }
        obj
    }

    fn alloc_mature(&mut self, total_bytes: usize, align: usize, desc_id: DescId, has_ptrs: bool) -> HeapRef {
        let ptr = self.immix.alloc(total_bytes, align);
        let hdr = make_header(desc_id, SpaceKind::Immix, self.config.tenure_age)
            | if has_ptrs { HEADER_REMEMBERED_BIT } else { 0 };
        unsafe {
            ptr.write_header(hdr);
        }
        if has_ptrs {
            self.remembered_set.push(ptr);
        }
        ptr
    }

    fn alloc_los<const ZERO: bool>(&mut self, total_bytes: usize, align: usize, desc_id: DescId) -> HeapRef {
        let layout = Layout::from_size_align(total_bytes, align.max(16)).expect("LOS layout");
        let raw = unsafe { if ZERO { alloc_zeroed(layout) } else { std::alloc::alloc(layout) } };
        assert!(!raw.is_null(), "OOM in Large-Object Space");
        let ptr = HeapRef(raw as usize);
        let has_ptrs = !self.descriptors[desc_id.0 as usize].is_pointer_free;
        let hdr = make_header(desc_id, SpaceKind::LargeObject, 7)
            | if has_ptrs { HEADER_REMEMBERED_BIT } else { 0 };
        unsafe {
            ptr.write_header(hdr);
        }
        if has_ptrs {
            self.remembered_set.push(ptr);
        }
        self.los.insert(
            ptr.0,
            LosEntry {
                ptr,
                layout,

            },
        );
        self.los_bytes += total_bytes;
        ptr
    }

    fn stress_collect(&mut self, roots: &mut dyn RootSet) {
        self.stress_counter += 1;
        if self.stress_counter % 4 == 0 {
            self.collect_major(roots);
        } else {
            self.collect_minor(roots);
        }
    }

    #[inline]
    fn refresh_slice_ptr(obj: HeapRef, desc_id: DescId) {
        if desc_id == BuiltInDescs::NATIVE_SLICE {
            let payload = obj.payload_ptr();
            let owner = unsafe { *(payload.add(16) as *const HeapRef) };
            if !owner.is_null() {
                let byte_off = unsafe { *(payload.add(24) as *const usize) };
                unsafe {
                    *(payload.add(8) as *mut *mut u8) = owner.var_data_ptr().add(byte_off);
                }
            }
        }
    }

    /// Visit all GC reference pointers inside an object `obj` (handling records, sums, buffers, Any slots!).
    #[inline]
    fn for_each_child_slot<F>(descriptors: &[TypeDescriptor], shapes: &Shapes, obj: HeapRef, header: u64, mut f: F)
    where
        F: FnMut(*mut HeapRef),
    {
        let desc_id = header_desc_id(header);
        if aggregate(desc_id) {
            let values = Shapes::data(obj, desc_id);
            shapes.visit_pointers(header, |index| f(unsafe { values.add(index).cast() }));
        } else {
            Self::for_each_descriptor_slot(descriptors, obj, desc_id, f);
        }
    }

    fn for_each_descriptor_slot<F>(descriptors: &[TypeDescriptor], obj: HeapRef, desc_id: DescId, mut f: F)
    where
        F: FnMut(*mut HeapRef),
    {
        let desc = &descriptors[desc_id.0 as usize];
        if desc.is_pointer_free {
            return;
        }
        let payload = obj.payload_ptr();

        // Native 24-byte `Any` box `[header | type_tag: u64 | payload: u64]`!
        if desc_id == BuiltInDescs::NATIVE_ANY_BOX {
            let type_tag = unsafe { *(payload as *const u64) };
            if native_tag_is_gc_heap_ref(type_tag) {
                let slot = unsafe { payload.add(8) as *mut HeapRef };
                f(slot);
            }
            return;
        }

        if desc_id == BuiltInDescs::NATIVE_CLOSURE {
            let payload_words = unsafe { obj.read_var_len() } - 1;
            let fields = native_field_words(payload_words);
            let values = unsafe { obj.var_data_ptr().cast::<u64>().add(1) };
            let bitmap = unsafe { std::slice::from_raw_parts(values.add(fields), payload_words - fields) };
            for index in native_pointer_indices(bitmap) {
                f(unsafe { values.add(index).cast() });
            }
            return;
        }

        // Variable-size objects
        if desc.is_variable_size {
            let len = unsafe { obj.read_var_len() };
            let data = obj.var_data_ptr();
            if desc.elem_is_ref && desc.elem_stride as usize == size_of::<HeapRef>() {
                let slots = unsafe { std::slice::from_raw_parts_mut(data.cast(), len) };
                trace_buffer(slots, |part| {
                    for slot in part {
                        f(slot);
                    }
                });
            } else if desc.elem_is_ref {
                for i in 0..len {
                    let slot = unsafe { (data.add(i * desc.elem_stride as usize)) as *mut HeapRef };
                    f(slot);
                }
            } else if desc.elem_is_any {
                for i in 0..len {
                    let any_ptr = unsafe { (data.add(i * desc.elem_stride as usize)) as *mut GcAny };
                    let any_val = unsafe { *any_ptr };
                    if descriptors[any_val.desc_id.0 as usize].kind != ObjectKind::Scalar {
                        let ref_slot = unsafe { &mut (*any_ptr).payload as *mut u64 as *mut HeapRef };
                        f(ref_slot);
                    }
                }
            }
            return;
        }

        // Sum types: active-tag-directed tracing!
        if let Some(ref enc) = desc.sum_encoding {
            match enc {
                SumEncoding::NullNiche { .. } => {
                    let slot = payload as *mut HeapRef;
                    f(slot);
                }
                SumEncoding::Tagged {
                    tag_offset,
                    variants,
                    ..
                } => {
                    let active_tag = unsafe { *(payload.add(*tag_offset as usize) as *const u32) };
                    if let Some(v) = variants.iter().find(|v| v.tag == active_tag) {
                        for &off in &v.ref_offsets {
                            let slot = unsafe { payload.add(off as usize) as *mut HeapRef };
                            f(slot);
                        }
                        for &off in &v.any_offsets {
                            let any_ptr = unsafe { payload.add(off as usize) as *mut GcAny };
                            let any_val = unsafe { *any_ptr };
                            if descriptors[any_val.desc_id.0 as usize].kind != ObjectKind::Scalar {
                                let ref_slot =
                                    unsafe { &mut (*any_ptr).payload as *mut u64 as *mut HeapRef };
                                f(ref_slot);
                            }
                        }
                    }
                }
            }
            return;
        }

        // Fixed-size records, cells, slices, pairs
        for &off in &desc.ref_offsets {
            let slot = unsafe { payload.add(off as usize) as *mut HeapRef };
            f(slot);
        }
        for &off in &desc.any_offsets {
            let any_ptr = unsafe { payload.add(off as usize) as *mut GcAny };
            let any_val = unsafe { *any_ptr };
            if descriptors[any_val.desc_id.0 as usize].kind != ObjectKind::Scalar {
                let ref_slot = unsafe { &mut (*any_ptr).payload as *mut u64 as *mut HeapRef };
                f(ref_slot);
            }
        }
    }

    /// Minor generational collection: evacuates live nursery objects from roots + remembered set.
    /// Zero heap allocations and zero `HashSet` hashing on the hot path!
    pub fn collect_minor(&mut self, roots: &mut dyn RootSet) {
        let t0 = Instant::now();
        self.flush_allocations();
        self.nursery.window.dirty_card = 0;
        self.nursery.prepare_collection(!self.config.stress_gc);
        let tenure_limit = self.nursery.tenure_limit();
        let mut evac = Evacuation {
            shapes: &self.shapes,
            nursery: &mut self.nursery,
            immix: &mut self.immix,
            descriptors: &self.descriptors,
            stats: &mut self.stats,
            identity_hashes: &mut self.identity_hashes,
            pending_hashes: std::mem::take(&mut self.young_hashes),
            copied_hashes: YoungHashes::default(),
            promoted: 0,
            queue: &mut self.worklist,
            cursor: 0,
            tenure_age: self.config.tenure_age.min(self.survivor_threshold).min(tenure_limit),
            survivors: [0; 8],
        };
        evac.queue.clear();
        roots.visit_roots(&mut |root| *root = evac.evacuate(*root));
        roots.visit_any_roots(&mut |root| {
            if self.descriptors[root.desc_id.0 as usize].kind != ObjectKind::Scalar {
                root.payload = evac.evacuate(root.as_ref()).0 as u64;
            }
        });
        self.remembered_set.retain(|&owner| {
            let h = unsafe { owner.read_header() };
            let keep = evac.scan(owner, h, &mut self.buffer_cards);
            if !keep && header_desc_id(h) != BuiltInDescs::BUF_REF {
                unsafe { owner.write_header(h & !HEADER_REMEMBERED_BIT) };
            }
            keep
        });
        loop {
            while let Some(obj) = evac.queue.pop() {
                let h = unsafe { obj.read_header() };
                if evac.scan(obj, h, &mut self.buffer_cards) {
                    if header_desc_id(h) != BuiltInDescs::BUF_REF {
                        unsafe { obj.write_header(h | HEADER_REMEMBERED_BIT) };
                    }
                    self.remembered_set.push(obj);
                }
            }
            let before = (evac.cursor, evac.promoted);
            let (nursery_lo, nursery_hi) = evac.nursery.from_range();
            roots.visit_ephemerons(
                &mut |key| {
                    !key.is_null()
                        && (!(nursery_lo..nursery_hi).contains(&key.0)
                            || header_is_forwarded(unsafe { key.read_header() }))
                },
                &mut |val| *val = evac.evacuate(*val),
            );
            if (evac.cursor, evac.promoted) == before {
                break;
            }
        }
        let to_cursor = evac.cursor;
        let pending_hashes = evac.pending_hashes.count;
        self.survivor_threshold = evac.next_threshold();
        evac.stats.promoted_bytes += evac.promoted as u64;
        evac.stats.minor_survived_bytes += (evac.promoted + evac.survivors.iter().sum::<usize>()) as u64;
        self.young_hashes = evac.copied_hashes;

        // Sweep weak handles referencing unmarked young objects and update moved nursery weak refs.
        roots.sweep_weak(&mut |weak_ref| {
            if weak_ref.is_null() {
                return false;
            }
            if self.nursery.contains(*weak_ref) {
                let h = unsafe { weak_ref.read_header() };
                if header_is_forwarded(h) {
                    *weak_ref = header_forwarded_addr(h);
                    return true;
                }
                return false;
            }
            true
        });

        // Prune dead nursery identity hashes before flipping semi-spaces so
        // reused nursery addresses never inherit a dead object's hash.
        if pending_hashes != 0 {
            self.identity_hashes.retain(|&addr, _| !self.nursery.contains(HeapRef(addr)));
        }

        let from = self.nursery.from_range().0;
        let to = self.nursery.copied_range(to_cursor);
        self.feedback.observe(&mut self.nursery.window, from, to);
        self.nursery.flip(to_cursor, self.config.poison_freed);

        // Recompute live bytes & telemetry
        self.stats.minor_collections += 1;
        self.stats.set_occupancy(self.nursery.used() + self.immix.live_bytes() + self.los_bytes);
        self.stats.record_minor_pause(t0.elapsed().as_nanos() as u64);

        // Trigger major GC if mature + LOS exceeded dynamic threshold.
        // Skip the redundant second minor collection since we just evacuated the nursery above.
        if self.immix.live_bytes() + self.los_bytes >= self.next_major_gc_threshold {
            self.collect_major_body(roots);
        }
    }

    pub fn collect_major(&mut self, roots: &mut dyn RootSet) {
        // First empty the nursery via minor evacuation (promoting/compacting young objects)
        self.collect_minor_inner(roots);
        self.collect_major_body(roots);
    }

    fn collect_major_body(&mut self, roots: &mut dyn RootSet) {
        let t0 = Instant::now();

        self.nursery.window.dirty_card = 0;
        let mature_before = self.immix.live_bytes() + self.los_bytes;

        self.immix.clear_marks();
        self.worklist.clear();
        self.inline_runs.clear();
        let nursery_base = self.nursery.from_range().0;
        let blocks = self.immix.blocks.len();
        let slots = (blocks * 2).next_power_of_two();
        self.block_cache.clear();
        self.block_cache.resize(slots, (usize::MAX, 0));
        for (idx, block) in self.immix.blocks.iter().enumerate() {
            let base = block.base_addr();
            self.block_cache[(base / IMMIX_BLOCK_SIZE) & (slots - 1)] = (base, idx);
        }
        self.marks.clear();
        self.marks.resize(blocks + self.nursery.used().div_ceil(IMMIX_BLOCK_SIZE), MarkBitmap::EMPTY);
        let (marks, young_marks) = self.marks.split_at_mut(blocks);
        let mut marker = MajorMarker {
            descriptors: &self.descriptors,
            shapes: &self.shapes,
            immix: &mut self.immix,
            los: &self.los,
            marks,
            young_marks,
            nursery_base,
            queue: &mut self.worklist,
            inline_runs: &mut self.inline_runs,
            block_cache: &self.block_cache,
        };
        roots.visit_roots(&mut |root| {
            marker.mark(*root);
        });
        roots.visit_any_roots(&mut |root| {
            if self.descriptors[root.desc_id.0 as usize].kind != ObjectKind::Scalar {
                marker.mark(root.as_ref());
            }
        });

        let mut head = 0;
        loop {
            while head < marker.queue.len() {
                let obj = marker.queue[head];
                head += 1;
                let h = unsafe { obj.read_header() };
                let desc_id = header_desc_id(h);
                if desc_id == BuiltInDescs::BUF_REF {
                    let len = unsafe { obj.read_var_len() };
                    if len > INLINE_SLOTS && h & CARD_INDEX != 0 {
                        let base = card_base(h);
                        let index = ((self.card_scratch.len() + 1) as u64) << 8;
                        self.card_scratch.extend_from_slice(&self.buffer_cards[base..base + card_words(len)]);
                        unsafe { obj.write_header((h & !CARD_INDEX) | index) };
                    }
                    marker.mark_buffer(unsafe { std::slice::from_raw_parts(obj.var_data_ptr().cast(), len) });
                } else {
                    Self::for_each_child_slot(&self.descriptors, &self.shapes, obj, h, |slot| {
                        marker.mark(unsafe { *slot });
                    });
                }
            }
            let mut changed = false;
            let shared = std::cell::RefCell::new(&mut marker);
            roots.visit_ephemerons(
                &mut |key| shared.borrow().is_live(key),
                &mut |val| changed |= shared.borrow_mut().mark(*val),
            );
            if !changed {
                break;
            }
        }

        roots.sweep_weak(&mut |weak_ref| marker.is_live(*weak_ref));
        self.remembered_set.retain(|owner| marker.is_live(*owner));
        self.young_hashes = YoungHashes::default();
        self.identity_hashes.retain(|&addr, _| {
            let obj = HeapRef(addr);
            let live = marker.is_live(obj);
            if live && self.nursery.contains(obj) {
                self.young_hashes.insert(obj);
            }
            live
        });
        self.feedback.sweep_unmarked(&mut self.nursery.window, nursery_base, |probe| marker.is_live(probe));
        std::mem::swap(&mut self.buffer_cards, &mut self.card_scratch);
        self.card_scratch.clear();
        let evacuated = self.immix.select_evacuation_candidates();
        if evacuated != 0 {
            for (idx, map) in marks.iter().enumerate() {
                let block = &self.immix.blocks[idx];
                if block.state != BlockState::Evacuate {
                    continue;
                }
                for obj in map.objects(block.base_addr()) {
                    let h = unsafe { obj.read_header() };
                    let (bytes, align, _) = object_layout(&self.descriptors, &self.shapes, obj, h);
                    let dst = self.immix.alloc_evac_target(bytes, align);
                    unsafe {
                        std::ptr::copy_nonoverlapping(obj.as_ptr(), dst.as_ptr(), bytes);
                        obj.write_header(make_forwarding_header(dst));
                    }
                    if !self.identity_hashes.is_empty()
                        && let Some(hash) = self.identity_hashes.remove(&obj.0)
                    {
                        self.identity_hashes.insert(dst.0, hash);
                    }
                }
            }

            #[inline]
            fn forward(root: &mut HeapRef) {
                if !root.is_null() {
                    let header = unsafe { root.read_header() };
                    if header_is_forwarded(header) {
                        *root = header_forwarded_addr(header);
                    }
                }
            }

            roots.visit_roots(&mut forward);
            roots.visit_any_roots(&mut |root| {
                if !self.is_desc_scalar(root.desc_id) {
                    let mut value = root.as_ref();
                    forward(&mut value);
                    root.payload = value.0 as u64;
                }
            });

            // Rewrite surviving ephemeron value roots and weak keys to post-evacuation addresses.
            roots.visit_ephemerons(&mut |_| true, &mut forward);
            roots.sweep_weak(&mut |weak_ref| {
                forward(weak_ref);
                true
            });
            for owner in &mut self.remembered_set {
                forward(owner);
            }

            let runs = self.inline_runs.iter().flat_map(InlineRun::objects);
            for mut obj in self.worklist.iter().copied().chain(runs) {
                forward(&mut obj);
                let h = unsafe { obj.read_header() };
                Self::for_each_child_slot(&self.descriptors, &self.shapes, obj, h, |slot| {
                    forward(unsafe { &mut *slot });
                });
                Self::refresh_slice_ptr(obj, header_desc_id(h));
            }
        }
        self.immix.finish_major(evacuated, self.config.poison_freed, 4);
        self.los.retain(|_, entry| {
            let h = unsafe { entry.ptr.read_header() };
            if header_is_marked(h) {
                unsafe { entry.ptr.write_header(h & !HEADER_MARKED_BIT) };
                true
            } else {
                self.los_bytes -= entry.layout.size();
                unsafe { dealloc(entry.ptr.as_ptr(), entry.layout) };
                false
            }
        });
        self.stats.major_collections += 1;
        let mature_live = self.immix.live_bytes() + self.los_bytes;
        self.feedback.major(&mut self.nursery.window, mature_before.saturating_sub(mature_live), mature_before);
        self.next_major_gc_threshold = self
            .config
            .major_gc_threshold_bytes
            .max(mature_live.saturating_mul(2));
        self.stats.set_occupancy(self.nursery.used() + mature_live);
        self.stats.record_major_pause(t0.elapsed().as_nanos() as u64);
    }

    fn collect_minor_inner(&mut self, roots: &mut dyn RootSet) {
        if self.nursery.used() == 0 {
            return;
        }
        let saved_thresh = self.next_major_gc_threshold;
        self.next_major_gc_threshold = usize::MAX;
        self.collect_minor(roots);
        self.next_major_gc_threshold = saved_thresh;
    }

    pub fn immix_fragmentation(&self) -> f64 {
        self.immix.fragmentation_ratio()
    }

    pub fn los_count(&self) -> usize {
        self.los.len()
    }

    pub fn nursery_capacity(&self) -> usize {
        self.nursery.capacity()
    }

    pub fn nursery_reserved_bytes(&self) -> usize {
        self.nursery.reserved_bytes()
    }

    pub fn nursery_used(&self) -> usize {
        self.nursery.used()
    }
}

impl Drop for Heap {
    fn drop(&mut self) {
        for (_, entry) in self.los.drain() {
            unsafe {
                dealloc(entry.ptr.as_ptr(), entry.layout);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_ephemerons_reach_a_fixed_point_even_without_scan_work() {
        struct Edges {
            first: HeapRef,
            scalar: GcAny,
            edges: [(HeapRef, HeapRef); 2],
        }
        impl RootSet for Edges {
            fn visit_roots(&mut self, visit: &mut dyn FnMut(&mut HeapRef)) {
                visit(&mut self.first);
            }
            fn visit_any_roots(&mut self, visit: &mut dyn FnMut(&mut GcAny)) {
                visit(&mut self.scalar);
            }
            fn visit_ephemerons(
                &mut self,
                live: &mut dyn FnMut(HeapRef) -> bool,
                visit: &mut dyn FnMut(&mut HeapRef),
            ) {
                for (key, value) in &mut self.edges {
                    if live(*key) {
                        visit(value);
                    }
                }
            }
            fn sweep_weak(&mut self, live: &mut dyn FnMut(&mut HeapRef) -> bool) {
                for (key, _) in &mut self.edges {
                    assert!(live(key));
                }
            }
        }
        let mut heap = Heap::new(HeapConfig {
            poison_freed: true,
            ..HeapConfig::default()
        });
        let [a, b, c] = ["a", "b", "c"]
            .map(|s| heap.alloc_string(s, OriginId::DUMMY, &mut SimpleRoots::default()));
        let mut roots = Edges {
            first: a,
            scalar: GcAny::from_u64(c.0 as u64),
            edges: [(b, c), (a, b)],
        };
        heap.collect_major(&mut roots);
        assert_eq!(roots.edges[0].0, roots.edges[1].1);
        assert_eq!(heap.read_string(roots.edges[0].1), "c");
        for _ in 0..4 {
            heap.collect_minor(&mut roots);
            assert_eq!(roots.edges[0].0, roots.edges[1].1);
            assert_eq!(heap.read_string(roots.edges[0].1), "c");
        }
        heap.collect_major(&mut roots);
        assert_eq!(roots.edges[0].0, roots.edges[1].1);
        assert_eq!(heap.read_string(roots.edges[0].1), "c");
    }

    #[test]
    fn dense_block_reuses_its_only_free_line_without_counting_aliases_twice() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: IMMIX_BLOCK_SIZE,
            tenure_age: 0,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let line = crate::immix::IMMIX_LINE_SIZE;
        let allocate = |heap: &mut Heap| {
            heap.alloc_var(BuiltInDescs::BUF_U8, line - 16, OriginId::DUMMY, &mut SimpleRoots::default())
        };
        let mut objects: Vec<_> = (0..IMMIX_BLOCK_SIZE / line).map(|_| allocate(&mut heap)).collect();
        heap.collect_minor(&mut SimpleRoots { refs: objects.iter_mut().collect(), anys: vec![] });
        let middle = objects.len() / 2;
        let dead = heap.identity_hash(objects[middle]);
        let shared = heap.identity_hash(objects[0]);
        objects[middle] = objects[0];
        heap.collect_major(&mut SimpleRoots { refs: objects.iter_mut().collect(), anys: vec![] });
        assert_eq!(heap.stats.current_live_bytes, IMMIX_BLOCK_SIZE - line);
        let mut fresh = allocate(&mut heap);
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut fresh], anys: vec![] });
        assert_eq!(heap.immix.total_bytes(), IMMIX_BLOCK_SIZE);
        assert_ne!(heap.identity_hash(fresh), dead);
        objects.push(fresh);
        heap.collect_major(&mut SimpleRoots { refs: objects.iter_mut().collect(), anys: vec![] });
        assert_eq!(heap.stats.current_live_bytes, IMMIX_BLOCK_SIZE);
        assert_eq!(heap.identity_hash(objects[middle]), shared);
        assert_eq!(objects[0], objects[middle]);
    }

    #[test]
    fn sparse_evacuation_updates_dense_aliases_and_young_slice_while_reusing_dead_space() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            tenure_age: 0,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        let mut blocks = Vec::new();
        for i in 0..24 {
            let mut buf = heap.alloc_var(BuiltInDescs::BUF_U8, 4080, OriginId::DUMMY, &mut empty);
            unsafe { buf.var_data_ptr().add(17).write(i) };
            heap.collect_minor(&mut SimpleRoots { refs: vec![&mut buf], anys: vec![] });
            blocks.push(buf);
        }
        let live_hash = heap.identity_hash(blocks[2]);
        let dead_hash = heap.identity_hash(blocks[8]);
        let dead = heap.alloc_var(BuiltInDescs::BUF_U8, 8192, OriginId::DUMMY, &mut empty);
        heap.identity_hash(dead);
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, 1024, OriginId::DUMMY, &mut empty);
        let owner_hash = heap.identity_hash(owner);
        let slots = owner.var_data_ptr().cast::<HeapRef>();
        let retained = [0, 2, 4, 6, 0, 16, 17, 18, 19, 20, 21, 22, 23];
        for (slot, i) in retained.into_iter().enumerate() {
            unsafe { slots.add(slot).write(blocks[i]) };
        }
        unsafe { std::slice::from_raw_parts_mut(slots.add(CARD_SLOTS), CARD_SLOTS).fill(blocks[2]) };
        heap.config.tenure_age = 2;
        let mut slice = heap.alloc_fixed(BuiltInDescs::NATIVE_SLICE, OriginId::DUMMY, &mut empty);
        unsafe {
            slice.payload_ptr().add(16).cast::<HeapRef>().write(blocks[2]);
            slice.payload_ptr().add(24).cast::<usize>().write(17);
        }
        let slice_hash = heap.identity_hash(slice);
        for _ in 0..2 {
            heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner, &mut slice], anys: vec![] });
            assert_eq!(heap.los_count(), 1);
            assert_eq!(heap.stats.current_live_bytes, 12 * 4096 + 8208 + 48);
            assert_eq!(heap.identity_hash(owner), owner_hash);
            assert_eq!(heap.identity_hash(slice), slice_hash);
            let moved = unsafe { slots.add(1).read() };
            assert_ne!(moved, blocks[2]);
            for i in CARD_SLOTS..2 * CARD_SLOTS {
                assert_eq!(unsafe { slots.add(i).read() }, moved);
            }
            assert_eq!(heap.identity_hash(moved), live_hash);
            assert_ne!(heap.identity_hash(unsafe { slots.read() }), dead_hash);
            assert_eq!(unsafe { slots.read() }, unsafe { slots.add(4).read() });
            let data = unsafe { slice.payload_ptr().add(8).cast::<*mut u8>().read() };
            assert_eq!(data, unsafe { moved.var_data_ptr().add(17) });
            for (slot, expected) in retained.into_iter().enumerate() {
                let buf = unsafe { slots.add(slot).read() };
                assert_eq!(unsafe { buf.var_data_ptr().add(17).read() }, expected as u8);
            }
        }
        heap.collect_major(&mut empty);
        assert_eq!(heap.stats.current_live_bytes, 0);
        assert!(heap.identity_hashes.is_empty());
    }

    #[test]
    fn sparse_reference_masks_keep_high_and_low_pointer_bits_in_slot_order() {
        for bit in 0..usize::BITS {
            for start in 0..CARD_SLOTS {
                for first in [HeapRef::NULL, HeapRef(usize::MAX)] {
                    let mut card = [first; CARD_SLOTS];
                    for slot in card[start..].iter_mut().step_by(3) { slot.0 ^= 1usize << bit; }
                    assert!(differing_indices(&card, first).eq((start..CARD_SLOTS).step_by(3)));
                }
            }
        }
    }

    #[test]
    fn sparse_prefix_keeps_lone_young_targets_at_card_and_batch_edges() {
        let mut heap = Heap::new(HeapConfig { poison_freed: true, ..HeapConfig::default() });
        let mut roots = SimpleRoots::default();
        let len = 9 * CARD_SLOTS + 1;
        for i in 0..len {
            let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut roots);
            let value = heap.alloc_string("sole target", OriginId::DUMMY, &mut roots);
            let hash = heap.identity_hash(value);
            unsafe { owner.var_data_ptr().cast::<HeapRef>().add(i).write(value) };
            heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
            let moved = unsafe { owner.var_data_ptr().cast::<HeapRef>().add(i).read() };
            assert_ne!(moved, value);
            assert_eq!(heap.identity_hash(moved), hash);
            assert_eq!(heap.read_string(moved), "sole target");
        }
    }

    #[test]
    fn sparse_runs_trace_children_past_a_marked_alias_and_keep_the_last_outlier() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 0, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let count = 2 * CARD_SLOTS + 1;
        let len = count * CARD_SLOTS + 1;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let mut children = ["first", "second", "last"].map(|s| heap.alloc_string(s, OriginId::DUMMY, &mut empty));
        let hashes = children.map(|obj| heap.identity_hash(obj));
        let index = |i: usize| i * CARD_SLOTS + i % CARD_SLOTS;
        let data = owner.var_data_ptr().cast::<HeapRef>();
        for i in 0..count {
            let mut fields = [i as u64, children[i / CARD_SLOTS].0 as u64];
            let obj = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut fields, &[2],
                OriginId::DUMMY, 0, &mut empty);
            if i % 2 == 1 {
                unsafe { std::slice::from_raw_parts_mut(data.add(i * CARD_SLOTS), CARD_SLOTS).fill(owner) };
            }
            unsafe { data.add(index(i)).write(obj) };
        }
        heap.collect_minor(&mut SimpleRoots {
            refs: children.iter_mut().chain(std::iter::once(&mut owner)).collect(), anys: vec![],
        });
        let alias = index(CARD_SLOTS + 3);
        let data = owner.var_data_ptr().cast::<HeapRef>();
        unsafe { data.add(len - 1).write(data.add(alias).read()) };
        let mut marked = unsafe { data.add(alias).read() };
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner, &mut marked], anys: vec![] });
        let slots = unsafe { std::slice::from_raw_parts(owner.var_data_ptr().cast::<HeapRef>(), len) };
        assert_eq!(slots[alias], marked);
        assert_eq!(slots[len - 1], marked);
        for i in 0..count {
            let fields = unsafe { heap.native_fields(slots[index(i)]).0 };
            assert_eq!(fields[0], i as u64);
            assert_eq!(heap.identity_hash(HeapRef(fields[1] as usize)), hashes[i / CARD_SLOTS]);
        }
    }

    #[test]
    fn young_buffer_preserves_uniform_cards_and_every_outlier_position() {
        let mut heap = Heap::new(HeapConfig { poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let len = (CARD_SLOTS + 3) * CARD_SLOTS + 5;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let values = ["same", "same", "same"].map(|text| heap.alloc_string(text, OriginId::DUMMY, &mut empty));
        let hashes = values.map(|value| heap.identity_hash(value));
        let expected = |i: usize| match i / CARD_SLOTS {
            0 => Some(0),
            1 => None,
            2 => Some(1),
            card if i % CARD_SLOTS == card - 3 => Some(2),
            card if card % 2 == 0 => Some(1),
            _ => None,
        };
        for i in 0..len {
            if let Some(index) = expected(i) {
                unsafe { owner.var_data_ptr().cast::<HeapRef>().add(i).write(values[index]) };
            }
        }
        for _ in 0..4 {
            heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
            let slots = unsafe { std::slice::from_raw_parts(owner.var_data_ptr().cast::<HeapRef>(), len) };
            for (i, &slot) in slots.iter().enumerate() {
                match expected(i) {
                    Some(index) => assert_eq!(heap.identity_hash(slot), hashes[index]),
                    None => assert!(slot.is_null()),
                }
            }
        }
    }

    #[test]
    fn sparse_fills_remember_only_younger_outliers_across_full_words() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 1, poison_freed: true, ..HeapConfig::default() });
        let mut roots = SimpleRoots::default();
        let len = 2 * WORD_SLOTS + 1;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut roots);
        roots.refs.push(&mut owner);
        let buffer = *roots.refs[0];
        let data = buffer.var_data_ptr().cast::<HeapRef>();
        let shared = heap.alloc_string("shared", OriginId::DUMMY, &mut roots);
        let hash = heap.identity_hash(shared);
        unsafe { std::slice::from_raw_parts_mut(data, len).fill(shared) };
        heap.write_barrier_fill(buffer, shared, data as usize, len);
        heap.collect_minor(&mut roots);
        let mut hashes = Vec::new();
        for i in 0..2 * CARD_SLOTS {
            let index = i * (4 * CARD_SLOTS) + i;
            let obj = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [i as u64], &[0],
                OriginId::DUMMY, 0, &mut roots);
            hashes.push(heap.identity_hash(obj));
            let slot = unsafe { data.add(index) };
            unsafe { slot.write(obj) };
            heap.write_barrier_at(buffer, obj, slot as usize);
        }
        heap.collect_major(&mut roots);
        let before = heap.stats.remembered_buffer_slots;
        heap.collect_major(&mut roots);
        assert_eq!(heap.stats.remembered_buffer_slots - before, (hashes.len() * CARD_SLOTS) as u64);
        let slots = unsafe { std::slice::from_raw_parts(data, len) };
        for (index, &obj) in slots.iter().enumerate() {
            let i = index / (4 * CARD_SLOTS);
            let expected = if index % (4 * CARD_SLOTS) == i { hashes[i] } else { hash };
            assert_eq!(heap.identity_hash(obj), expected);
        }
        assert!(!header_is_remembered(unsafe { buffer.read_header() }));
    }

    #[test]
    fn mixed_card_keeps_both_younger_outliers_when_the_shared_target_promotes() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 1, poison_freed: true, ..HeapConfig::default() });
        let mut roots = SimpleRoots::default();
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, 1024, OriginId::DUMMY, &mut roots);
        roots.refs.push(&mut owner);
        let buffer = *roots.refs[0];
        let data = buffer.var_data_ptr().cast::<HeapRef>();
        let shared = heap.alloc_string("shared", OriginId::DUMMY, &mut roots);
        let shared_hash = heap.identity_hash(shared);
        unsafe { std::slice::from_raw_parts_mut(data, CARD_SLOTS).fill(shared) };
        heap.write_barrier_fill(buffer, shared, data as usize, CARD_SLOTS);
        heap.collect_minor(&mut roots);
        for (i, text) in [(2, "left"), (CARD_SLOTS - 1, "right")] {
            let value = heap.alloc_string(text, OriginId::DUMMY, &mut roots);
            let slot = unsafe { data.add(i) };
            unsafe { slot.write(value) };
            heap.write_barrier_at(buffer, value, slot as usize);
        }
        for _ in 0..2 {
            let before = heap.stats.remembered_buffer_slots;
            heap.collect_major(&mut roots);
            assert_eq!(heap.stats.remembered_buffer_slots - before, CARD_SLOTS as u64);
            let slots = unsafe { std::slice::from_raw_parts(data, CARD_SLOTS) };
            assert_eq!(heap.identity_hash(slots[0]), shared_hash);
            for (i, &obj) in slots.iter().enumerate() {
                match i {
                    2 => assert_eq!(heap.read_string(obj), "left"),
                    i if i == CARD_SLOTS - 1 => assert_eq!(heap.read_string(obj), "right"),
                    _ => assert_eq!(obj, slots[0]),
                }
            }
        }
        assert!(!header_is_remembered(unsafe { buffer.read_header() }));
    }

    #[test]
    fn dense_runs_keep_object_starts_aliases_and_mixed_pointer_shapes_through_compaction() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 1, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let len = 10 * CARD_SLOTS + 3;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let children = ["shared", "mixed"].map(|s| heap.alloc_string(s, OriginId::DUMMY, &mut empty));
        let child_hashes = children.map(|obj| heap.identity_hash(obj));
        let child = |i: usize| match i / CARD_SLOTS {
            2 => Some(0),
            4 if i % CARD_SLOTS == 7 => Some(1),
            _ => None,
        };
        let alias = 6 * CARD_SLOTS + 5;
        let mut hashes = Vec::new();
        let data = owner.var_data_ptr().cast::<HeapRef>();
        for i in 0..len {
            let obj = if i == alias {
                unsafe { data.read() }
            } else {
                let value = child(i).map_or(i as u64, |n| children[n].0 as u64);
                heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [value],
                    &[u64::from(child(i).is_some())], OriginId::DUMMY, 0, &mut empty)
            };
            hashes.push(heap.identity_hash(obj));
            unsafe { data.add(i).write(obj) };
        }
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        let mut extra = unsafe { owner.var_data_ptr().cast::<HeapRef>().add(6).read() };
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut extra, &mut owner], anys: vec![] });
        let old = (owner, extra);
        let data = owner.var_data_ptr().cast::<HeapRef>();
        for i in 0..len {
            if i / CARD_SLOTS % 2 == 1 {
                unsafe { data.add(i).write(HeapRef::NULL) };
            }
        }
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner, &mut extra], anys: vec![] });
        assert_ne!(owner, old.0);
        assert_ne!(extra, old.1);
        let slots = unsafe { std::slice::from_raw_parts(owner.var_data_ptr().cast::<HeapRef>(), len) };
        assert_eq!(slots[6], extra);
        assert_eq!(slots[0], slots[alias]);
        for (i, &obj) in slots.iter().enumerate() {
            if i / CARD_SLOTS % 2 == 1 {
                assert!(obj.is_null());
                continue;
            }
            assert_eq!(heap.identity_hash(obj), hashes[i]);
            let value = unsafe { heap.native_fields(obj).0[0] };
            if let Some(n) = child(i) {
                assert_eq!(heap.identity_hash(HeapRef(value as usize)), child_hashes[n]);
            } else {
                assert_eq!(value, if i == alias { 0 } else { i as u64 });
            }
        }
        assert_eq!(heap.stats.current_live_bytes, 16 + 8 * len + (len - 5 * CARD_SLOTS - 1) * 16 + 2 * 24);
    }

    #[test]
    fn compacted_sum_runs_trace_alternating_children_cycles_and_a_final_nested_buffer() {
        let mut heap = Heap::new(HeapConfig {
            los_threshold: 512, tenure_age: 0, poison_freed: true, ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        let len = 9 * CARD_SLOTS;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let data = owner.var_data_ptr().cast::<HeapRef>();
        let labels = ["left", "right", "last"];
        let mut nodes = labels.map(|label| {
            let value = heap.alloc_string(label, OriginId::DUMMY, &mut empty);
            let node = heap.alloc_var(BuiltInDescs::BUF_REF, 1, OriginId::DUMMY, &mut empty);
            unsafe { node.var_data_ptr().cast::<HeapRef>().write(value) };
            node
        });
        let hashes = nodes.map(|node| heap.identity_hash(node));
        let scalar = nodes[0].0 as u64;
        for i in 0..len {
            let edge = if i == len - 1 { nodes[2] } else if i % CARD_SLOTS == 0 { HeapRef::NULL } else { owner };
            let mut fields = [nodes[i % 2].0 as u64, scalar, edge.0 as u64];
            let obj = heap.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[i as u64], &mut fields, &[5],
                OriginId::DUMMY, 0, &mut empty);
            unsafe { data.add(i).write(obj) };
        }
        heap.collect_minor(&mut SimpleRoots {
            refs: nodes.iter_mut().chain(std::iter::once(&mut owner)).collect(), anys: vec![],
        });
        for i in (1..9).step_by(2) {
            unsafe { std::slice::from_raw_parts_mut(data.add(i * CARD_SLOTS), CARD_SLOTS).fill(HeapRef::NULL) };
        }
        let mut alias = unsafe { data.add(7).read() };
        let old = alias;
        for _ in 0..2 {
            heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner, &mut alias], anys: vec![] });
            assert_ne!(alias, old);
            assert_eq!(unsafe { data.add(7).read() }, alias);
            assert_eq!(heap.stats.current_live_bytes, 16 + len * 8 + 5 * CARD_SLOTS * 40 + 3 * (24 + 24));
            for i in 0..len {
                let obj = unsafe { data.add(i).read() };
                if i / CARD_SLOTS % 2 == 1 {
                    assert!(obj.is_null());
                    continue;
                }
                assert_eq!(unsafe { obj.payload_ptr().cast::<u64>().read() }, i as u64);
                let [child, value, edge]: [u64; 3] = unsafe { heap.native_fields(obj).0 }.try_into().unwrap();
                assert_eq!(value, scalar);
                let mut check = |word: u64, index: usize| {
                    let node = HeapRef(word as usize);
                    assert_eq!(heap.identity_hash(node), hashes[index]);
                    let text = unsafe { node.var_data_ptr().cast::<HeapRef>().read() };
                    assert_eq!(heap.read_string(text), labels[index]);
                };
                check(child, i % 2);
                if i == len - 1 {
                    check(edge, 2);
                } else {
                    assert_eq!(edge, if i % CARD_SLOTS == 0 { 0 } else { owner.0 as u64 });
                }
            }
        }
    }

    #[test]
    fn nested_dense_runs_keep_shared_children_and_unpaired_tail_edges() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 0, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let len = 3 * CARD_SLOTS + 5;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let mut texts: Vec<_> = (0..=len).map(|i| heap.alloc_string(&i.to_string(), OriginId::DUMMY, &mut empty)).collect();
        let mut nodes: Vec<_> = texts.iter().map(|text| {
            heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [text.0 as u64], &[1],
                OriginId::DUMMY, 0, &mut empty)
        }).collect();
        let tail = heap.alloc_string("tail", OriginId::DUMMY, &mut empty);
        let data = owner.var_data_ptr().cast::<HeapRef>();
        for i in 0..len {
            let last = if i + 1 == len { tail } else { HeapRef::NULL };
            let mut fields = [nodes[i].0 as u64, u64::MAX, nodes[i + 1].0 as u64, last.0 as u64];
            let obj = heap.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[i as u64], &mut fields, &[13],
                OriginId::DUMMY, 0, &mut empty);
            unsafe { data.add(i).write(obj) };
        }
        heap.collect_minor(&mut SimpleRoots {
            refs: texts.iter_mut().chain(nodes.iter_mut()).chain(std::iter::once(&mut owner)).collect(), anys: vec![],
        });
        let aliases = &mut nodes[4..2 * CARD_SLOTS];
        heap.collect_major(&mut SimpleRoots {
            refs: aliases.iter_mut().chain(std::iter::once(&mut owner)).collect(), anys: vec![],
        });
        assert_eq!(heap.stats.current_live_bytes, heap.stats.total_alloc_bytes as usize);
        let slots = unsafe { std::slice::from_raw_parts(owner.var_data_ptr().cast::<HeapRef>(), len) };
        let mut previous = HeapRef::NULL;
        for (i, &obj) in slots.iter().enumerate() {
            let fields = unsafe { heap.native_fields(obj).0 };
            assert_eq!(fields[1], u64::MAX);
            if i + 1 == len {
                assert_eq!(heap.read_string(HeapRef(fields[3] as usize)), "tail");
            } else {
                assert_eq!(fields[3], 0);
            }
            if i != 0 {
                assert_eq!(fields[0], previous.0 as u64);
            }
            previous = HeapRef(fields[2] as usize);
            let text = HeapRef(unsafe { heap.native_fields(previous).0[0] } as usize);
            assert_eq!(heap.read_string(text), (i + 1).to_string());
        }
    }

    #[test]
    fn inline_sum_runs_keep_cycles_forwarded_aliases_and_tail_children() {
        let mut heap = Heap::new(HeapConfig {
            los_threshold: 512, tenure_age: 1, poison_freed: true, ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        let tail = 4 * CARD_SLOTS;
        let len = tail + 7;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let children = ["shared", "tail"].map(|s| heap.alloc_string(s, OriginId::DUMMY, &mut empty));
        let child_hashes = children.map(|obj| heap.identity_hash(obj));
        let scalar = children[0].0 as u64;
        let data = owner.var_data_ptr().cast::<HeapRef>();
        let alias = 3 * CARD_SLOTS - 1;
        let mut hashes = Vec::new();
        for i in 0..len {
            let obj = if i == alias {
                unsafe { data.read() }
            } else {
                let mut fields = [children[usize::from(i >= tail)].0 as u64, scalar, 0];
                heap.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[i as u64], &mut fields, &[5],
                    OriginId::DUMMY, 0, &mut empty)
            };
            hashes.push(heap.identity_hash(obj));
            unsafe { data.add(i).write(obj) };
        }
        for range in [0..CARD_SLOTS, tail..len] {
            for i in range.clone() {
                let next = if i + 1 == range.end { range.start } else { i + 1 };
                unsafe { data.add(i).read().payload_ptr().cast::<HeapRef>().add(3).write(data.add(next).read()) };
            }
        }
        let index = CARD_SLOTS + 5;
        let mut extra = unsafe { data.add(index).read() };
        let bytes = (40 * (len - 1) + 2 * 24) as u64;
        for round in 1..=2 {
            heap.collect_minor(&mut SimpleRoots { refs: vec![&mut extra, &mut owner], anys: vec![] });
            assert_eq!(heap.stats.minor_survived_bytes, round * bytes);
            assert_eq!(heap.stats.promoted_bytes, (round - 1) * bytes);
            assert_eq!(heap.stats.remembered_buffer_slots, round * len as u64);
            assert_eq!(header_is_remembered(unsafe { owner.read_header() }), round == 1);
            let slots = unsafe { std::slice::from_raw_parts(data, len) };
            assert_eq!(slots[index], extra);
            assert_eq!(slots[alias], slots[0]);
            for (i, &obj) in slots.iter().enumerate() {
                assert_eq!(heap.identity_hash(obj), hashes[i]);
                let i = if i == alias { 0 } else { i };
                assert_eq!(unsafe { obj.payload_ptr().cast::<u64>().read() }, i as u64);
                let fields = unsafe { heap.native_fields(obj).0 };
                assert_eq!(fields[1], scalar);
                let next = if i < CARD_SLOTS {
                    slots[(i + 1) % CARD_SLOTS]
                } else if i >= tail {
                    slots[if i + 1 == len { tail } else { i + 1 }]
                } else {
                    HeapRef::NULL
                };
                assert_eq!(fields[2], next.0 as u64);
                let child = HeapRef(fields[0] as usize);
                assert_eq!(heap.identity_hash(child), child_hashes[usize::from(i >= tail)]);
            }
        }
    }

    #[test]
    fn wide_tail_run_larger_than_an_immix_block_keeps_every_high_mask_edge() {
        const WIDTH: usize = 384;
        let mut heap = Heap::new(HeapConfig { tenure_age: 1, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let len = 12;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let child = heap.alloc_string("last", OriginId::DUMMY, &mut empty);
        let hash = heap.identity_hash(child);
        let mut bitmap = [0; WIDTH / 64];
        bitmap[WIDTH / 64 - 1] = 1 << 63;
        let mut fields = [0; WIDTH];
        fields[WIDTH - 1] = child.0 as u64;
        for i in 0..len {
            fields[0] = i as u64;
            let obj = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut fields, &bitmap,
                OriginId::DUMMY, 0, &mut empty);
            unsafe { owner.var_data_ptr().cast::<HeapRef>().add(i).write(obj) };
        }
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        assert_eq!(heap.stats.promoted_bytes, heap.stats.total_alloc_bytes);
        for i in 0..len {
            let obj = unsafe { owner.var_data_ptr().cast::<HeapRef>().add(i).read() };
            let fields = unsafe { heap.native_fields(obj).0 };
            assert_eq!(fields[0], i as u64);
            assert_eq!(heap.identity_hash(HeapRef(fields[WIDTH - 1] as usize)), hash);
        }
    }

    #[test]
    fn long_mature_runs_keep_a_single_pointer_shape_between_aliases_and_a_hole() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 0, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let len = 13 * CARD_SLOTS + 1;
        let pointer = 6 * CARD_SLOTS + 7;
        let hole = 11 * CARD_SLOTS + 3;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut empty);
        let child = heap.alloc_string("child", OriginId::DUMMY, &mut empty);
        let hash = heap.identity_hash(child);
        for i in 0..len {
            let value = if i == pointer { child.0 as u64 } else { u64::MAX };
            let mut fields = [i as u64, value];
            let mask = if i == pointer { 2 } else { 0 };
            let obj = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut fields, &[mask],
                OriginId::DUMMY, 0, &mut empty);
            unsafe { owner.var_data_ptr().cast::<HeapRef>().add(i).write(obj) };
        }
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        let data = owner.var_data_ptr().cast::<HeapRef>();
        unsafe { data.add(hole).write(HeapRef::NULL) };
        let indices = [0, CARD_SLOTS + 5, 4 * CARD_SLOTS - 1, 9 * CARD_SLOTS];
        let mut aliases = indices.map(|i| unsafe { data.add(i).read() });
        heap.collect_major(&mut SimpleRoots {
            refs: aliases.iter_mut().chain(std::iter::once(&mut owner)).collect(), anys: vec![],
        });
        assert_eq!(heap.stats.current_live_bytes, 16 + len * 8 + (len - 1) * 24 + 24);
        let slots = unsafe { std::slice::from_raw_parts(owner.var_data_ptr().cast::<HeapRef>(), len) };
        assert_eq!(indices.map(|i| slots[i]), aliases);
        assert!(slots[hole].is_null());
        let fields = unsafe { heap.native_fields(slots[pointer]).0 };
        assert_eq!(heap.identity_hash(HeapRef(fields[1] as usize)), hash);
    }

    #[test]
    fn promoted_runs_keep_younger_edges_and_aliases_across_an_immix_block_boundary() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 1, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let count = (IMMIX_BLOCK_SIZE / 24).next_multiple_of(CARD_SLOTS);
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, count + 1, OriginId::DUMMY, &mut empty);
        let data = owner.var_data_ptr().cast::<HeapRef>();
        for i in 0..count {
            let obj = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [i as u64, 0], &[2],
                OriginId::DUMMY, 0, &mut empty);
            unsafe { data.add(i).write(obj) };
        }
        let index = CARD_SLOTS + 3;
        let shared = unsafe { data.add(index).read() };
        let shared_hash = heap.identity_hash(shared);
        unsafe { data.add(count).write(shared) };
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        let child = heap.alloc_string("younger", OriginId::DUMMY, &mut empty);
        let child_hash = heap.identity_hash(child);
        for i in [index, count - 1] {
            let obj = unsafe { data.add(i).read() };
            unsafe { obj.payload_ptr().cast::<HeapRef>().add(1).write(child) };
        }
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        assert_eq!(heap.stats.promoted_bytes, (24 * count) as u64);
        assert!(!header_is_remembered(unsafe { owner.read_header() }));
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        assert_eq!(heap.stats.promoted_bytes, (24 * count + 24) as u64);
        assert_eq!(heap.stats.current_live_bytes, 16 + (count + 1) * 8 + 24 * count + 24);
        let slots = unsafe { std::slice::from_raw_parts(owner.var_data_ptr().cast::<HeapRef>(), count + 1) };
        assert_eq!(slots[count], slots[index]);
        assert_eq!(heap.identity_hash(slots[index]), shared_hash);
        for (i, &obj) in slots[..count].iter().enumerate() {
            let fields = unsafe { heap.native_fields(obj).0 };
            assert_eq!(fields[0], i as u64);
            if i == index || i == count - 1 {
                let moved = HeapRef(fields[1] as usize);
                assert_eq!(heap.identity_hash(moved), child_hash);
                assert_eq!(heap.read_string(moved), "younger");
            } else {
                assert_eq!(fields[1], 0);
            }
        }
    }

    #[test]
    fn promoted_cycle_keeps_a_shared_younger_target_across_partial_cards() {
        let mut heap = Heap::new(HeapConfig {
            tenure_age: 1,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        let mut buffer = heap.alloc_var(BuiltInDescs::BUF_REF, 65, OriginId::DUMMY, &mut empty);
        let mut fields = [buffer.0 as u64, buffer.0 as u64];
        let node = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut fields, &[1],
            OriginId::DUMMY, 0, &mut empty);
        let scalar = buffer.0 as u64;
        unsafe { buffer.var_data_ptr().cast::<HeapRef>().write(node) };
        let hash = heap.identity_hash(node);
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut buffer], anys: vec![] });
        let child = heap.alloc_string("young", OriginId::DUMMY, &mut empty);
        let child_hash = heap.identity_hash(child);
        for i in [1, 64] {
            unsafe { buffer.var_data_ptr().cast::<HeapRef>().add(i).write(child) };
        }
        for _ in 0..2 {
            heap.collect_minor(&mut SimpleRoots { refs: vec![&mut buffer], anys: vec![] });
            let data = buffer.var_data_ptr().cast::<HeapRef>();
            let node = unsafe { data.read() };
            assert_eq!(heap.identity_hash(node), hash);
            assert_eq!(unsafe { heap.native_fields(node).0 }, &[buffer.0 as u64, scalar]);
            let moved = unsafe { data.add(1).read() };
            assert_eq!(moved, unsafe { data.add(64).read() });
            assert_eq!(heap.identity_hash(moved), child_hash);
            assert_eq!(heap.read_string(moved), "young");
        }
        assert_eq!(heap.stats.remembered_buffer_slots, 65 + 17);
        assert_eq!(heap.stats.promoted_bytes, 16 + 65 * 8 + 24 + 24);
        assert!(!header_is_remembered(unsafe { buffer.read_header() }));
    }

    #[test]
    fn inline_graph_preserves_promoted_edges_and_aliases() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 1, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let mut prior = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [0, 0], &[3],
            OriginId::DUMMY, 0, &mut empty);
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut prior], anys: vec![] });
        let text = heap.alloc_string("shared", OriginId::DUMMY, &mut empty);
        let scalar = text.0 as u64;
        let left = heap.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[17], &mut [scalar, scalar], &[2],
            OriginId::DUMMY, 0, &mut empty);
        let right = heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [scalar, prior.0 as u64], &[3],
            OriginId::DUMMY, 0, &mut empty);
        let mut root = heap.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[23],
            &mut [left.0 as u64, scalar, right.0 as u64, left.0 as u64], &[13], OriginId::DUMMY, 0, &mut empty);
        unsafe { prior.payload_ptr().cast::<HeapRef>().write(root) };
        let hashes = [root, left, right, prior, text].map(|obj| heap.identity_hash(obj));
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut root], anys: vec![] });
        let right = HeapRef(unsafe { heap.native_fields(root).0[2] } as usize);
        let mut prior = HeapRef(unsafe { heap.native_fields(right).0[1] } as usize);
        assert!(header_is_remembered(unsafe { prior.read_header() }));
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut prior], anys: vec![] });
        assert!(!header_is_remembered(unsafe { prior.read_header() }));
        let root = unsafe { prior.payload_ptr().cast::<HeapRef>().read() };
        let fields = unsafe { heap.native_fields(root).0 };
        assert_eq!(fields[0], fields[3]);
        assert_eq!(fields[1], scalar);
        let left = HeapRef(fields[0] as usize);
        let right = HeapRef(fields[2] as usize);
        let text = HeapRef(unsafe { heap.native_fields(left).0[1] } as usize);
        assert_eq!(unsafe { heap.native_fields(left).0[0] }, scalar);
        assert_eq!(unsafe { heap.native_fields(right).0 }, &[text.0 as u64, prior.0 as u64]);
        assert_eq!(heap.read_string(text), "shared");
        assert_eq!([root, left, right, prior, text].map(|obj| heap.identity_hash(obj)), hashes);
    }

    #[test]
    fn boxed_aliases_keep_distinct_identities_and_trace_only_reference_tags() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 1, poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let target = heap.alloc_string("shared", OriginId::DUMMY, &mut empty);
        let target_hash = heap.identity_hash(target);
        let mut boxes = [false, true].map(|reference| {
            let obj = heap.alloc_fixed(BuiltInDescs::NATIVE_ANY_BOX, OriginId::DUMMY, &mut empty);
            let tag = flisp_ir::exact_native_type_tag(1, reference, 0, None).unwrap();
            unsafe {
                obj.payload_ptr().cast::<u64>().write(tag);
                obj.payload_ptr().add(8).cast::<HeapRef>().write(target);
            }
            obj
        });
        let hashes = boxes.map(|obj| heap.identity_hash(obj));
        let dead = heap.alloc_string("dead", OriginId::DUMMY, &mut empty);
        heap.identity_hash(dead);
        for pass in 0..3 {
            let mut roots = SimpleRoots { refs: boxes.iter_mut().collect(), anys: vec![] };
            if pass == 0 {
                heap.collect_major(&mut roots);
            } else {
                heap.collect_minor(&mut roots);
            }
            assert_eq!(boxes.map(|obj| heap.identity_hash(obj)), hashes);
            let [scalar, moved] = boxes.map(|obj| unsafe { obj.payload_ptr().add(8).cast::<HeapRef>().read() });
            assert_eq!(scalar, target);
            assert_ne!(moved, target);
            assert_eq!(heap.identity_hash(moved), target_hash);
            assert_eq!(heap.read_string(moved), "shared");
            assert_eq!(heap.stats.current_live_bytes, 72);
        }
        assert_eq!(heap.stats.minor_survived_bytes, 144);
        assert_eq!(heap.stats.promoted_bytes, 72);
    }

    #[test]
    fn nursery_address_reuse_does_not_inherit_a_dead_identity() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            tenure_age: 0,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        let mut live = heap.alloc_string("live", OriginId::DUMMY, &mut empty);
        let hash = heap.identity_hash(live);
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut live], anys: vec![] });
        let dead = heap.alloc_string("dead", OriginId::DUMMY, &mut empty);
        let dead_hash = heap.identity_hash(dead);
        heap.collect_minor(&mut empty);
        heap.collect_minor(&mut empty);
        let fresh = heap.alloc_string("new", OriginId::DUMMY, &mut empty);
        assert_eq!(fresh, dead);
        assert_ne!(heap.identity_hash(fresh), dead_hash);
        assert_eq!(heap.identity_hash(live), hash);
    }

    #[test]
    fn high_survival_promotes_older_cohorts_without_pretenuring_new_objects() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            tenure_age: 3,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let text = "x".repeat(2300);
        let mut old = heap.alloc_string(&text, OriginId::DUMMY, &mut SimpleRoots::default());
        let hash = heap.identity_hash(old);
        heap.collect_minor(&mut SimpleRoots {
            refs: vec![&mut old],
            anys: vec![],
        });
        let mut young = heap.alloc_string("new", OriginId::DUMMY, &mut SimpleRoots::default());
        for _ in 0..2 {
            heap.collect_minor(&mut SimpleRoots {
                refs: vec![&mut old, &mut young],
                anys: vec![],
            });
            assert_eq!(heap.read_string(old), text);
            assert_eq!(heap.identity_hash(old), hash);
            assert_eq!(header_space(unsafe { old.read_header() }), SpaceKind::Immix);
            assert_eq!(
                header_space(unsafe { young.read_header() }),
                SpaceKind::Nursery
            );
            assert_eq!(heap.read_string(young), "new");
        }
    }

    #[test]
    fn zeroed_buffers_do_not_expose_recycled_payloads_in_any_space() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096, los_threshold: 8192, poison_freed: true, ..HeapConfig::default()
        });
        for (len, space) in [(1024, SpaceKind::Nursery), (4096, SpaceKind::Immix), (8192, SpaceKind::LargeObject)] {
            for _ in 0..3 {
                let buf = heap.alloc_var(BuiltInDescs::BUF_U8, len, OriginId::DUMMY, &mut SimpleRoots::default());
                assert_eq!(header_space(unsafe { buf.read_header() }), space);
                assert_eq!(unsafe { buf.read_var_len() }, len);
                let data = unsafe { std::slice::from_raw_parts_mut(buf.var_data_ptr(), len) };
                assert!(data.iter().all(|&b| b == 0));
                data.fill(0xa5);
                heap.collect_major(&mut SimpleRoots::default());
            }
        }
    }

    #[test]
    fn remembered_cards_retain_survivors_and_widen_for_unindexed_writes() {
        let mut heap = Heap::new(HeapConfig { poison_freed: true, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let mut buffer = heap.alloc_var(BuiltInDescs::BUF_REF, 4096, OriginId::DUMMY, &mut empty);
        let data = buffer.var_data_ptr().cast::<HeapRef>();
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut buffer], anys: vec![] });
        let before = heap.stats.remembered_buffer_slots;
        let store = |heap: &mut Heap, owner: HeapRef, index: usize, text: &str, indexed: bool| {
            let value = heap.alloc_string(text, OriginId::DUMMY, &mut SimpleRoots::default());
            let slot = unsafe { data.add(index) };
            unsafe { slot.write(value) };
            if indexed {
                heap.write_barrier_at(owner, value, slot as usize);
            } else {
                heap.write_barrier(owner, value);
            }
        };
        store(&mut heap, buffer, 91, "first", true);
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut buffer], anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, 16);
        store(&mut heap, buffer, 64, "left", true);
        store(&mut heap, buffer, 112, "right", true);
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut buffer], anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, 16 + 3 * 16);
        store(&mut heap, buffer, 4095, "last", false);
        let before = heap.stats.remembered_buffer_slots;
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut buffer], anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, 4096);
        assert_eq!(heap.stats.write_barrier_hits, 1);
        for _ in 0..3 {
            heap.collect_minor(&mut SimpleRoots { refs: vec![&mut buffer], anys: vec![] });
            for (index, text) in [(91, "first"), (64, "left"), (112, "right"), (4095, "last")] {
                assert_eq!(heap.read_string(unsafe { data.add(index).read() }), text);
            }
        }
        assert!(!header_is_remembered(unsafe { buffer.read_header() }));
    }

    #[test]
    fn bulk_cards_preserve_cached_stores_and_cover_partial_and_full_words() {
        for len in [384, 389, 2053] {
            let mut heap = Heap::new(HeapConfig { los_threshold: 256, poison_freed: true, ..HeapConfig::default() });
            let mut roots = SimpleRoots::default();
            let mut buffer = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut roots);
            roots.refs.push(&mut buffer);
            heap.collect_minor(&mut roots);
            let owner = *roots.refs[0];
            let data = owner.var_data_ptr().cast::<HeapRef>();
            let young = heap.alloc_string("shared", OriginId::DUMMY, &mut roots);
            let hash = heap.identity_hash(young);
            let before = heap.stats.remembered_buffer_slots;
            unsafe { data.write(young) };
            heap.write_barrier_at(owner, young, data as usize);
            let fill = |heap: &mut Heap, start: usize, end: usize| {
                let dst = unsafe { std::slice::from_raw_parts_mut(data.add(start), end - start) };
                dst.fill(young);
                heap.write_barrier_fill(owner, young, dst.as_ptr() as usize, dst.len());
            };
            fill(&mut heap, len - 1, len);
            fill(&mut heap, 47, len - 1);
            fill(&mut heap, 48, 64);
            assert_eq!(heap.nursery.window.dirty_card, data as usize);
            assert_eq!(heap.stats.write_barrier_hits, 1);
            heap.collect_minor(&mut roots);
            assert_eq!(heap.nursery.window.dirty_card, 0);
            assert_eq!(heap.stats.remembered_buffer_slots - before, (len - 16) as u64);
            let moved = unsafe { data.read() };
            assert_ne!(moved, young);
            assert_eq!(heap.identity_hash(moved), hash);
            for i in 47..len {
                assert_eq!(unsafe { data.add(i).read() }, moved);
            }
            let other = heap.alloc_string("unindexed", OriginId::DUMMY, &mut roots);
            unsafe { data.add(24).write(other) };
            heap.write_barrier_fill(owner, other, unsafe { data.add(len - 1) } as usize, 2);
            let before = heap.stats.remembered_buffer_slots;
            heap.collect_major(&mut roots);
            assert_eq!(heap.stats.remembered_buffer_slots - before, len as u64);
            assert_eq!(heap.read_string(unsafe { data.add(24).read() }), "unindexed");
            assert_eq!(heap.stats.write_barrier_hits, 1);
        }
    }

    #[test]
    fn overlapping_copies_preserve_sparse_aliases_across_card_words() {
        for (len, from, to) in [
            (384, 0, 17), (384, 17, 0), (4117, 0, 1041), (4117, 1041, 0),
            (4117, 15, 1023), (4117, 1023, 15), (4117, 1, 16), (4117, 16, 1),
        ] {
            let mut heap = Heap::new(HeapConfig { los_threshold: 256, poison_freed: true, ..HeapConfig::default() });
            let mut roots = SimpleRoots::default();
            let mut buffer = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut roots);
            roots.refs.push(&mut buffer);
            heap.collect_minor(&mut roots);
            let owner = *roots.refs[0];
            let data = owner.var_data_ptr().cast::<HeapRef>();
            let young = heap.alloc_string("copied", OriginId::DUMMY, &mut roots);
            let hash = heap.identity_hash(young);
            let count = len - from.max(to);
            let mut expected = vec![HeapRef::NULL; len];
            let mut dirty = vec![false; len.div_ceil(CARD_SLOTS)];
            for index in [from, from + 15, from + count - 1, 1023, 1024, 2047, 3069] {
                if index < len {
                    let slot = unsafe { data.add(index) };
                    unsafe { slot.write(young) };
                    heap.write_barrier_at(owner, young, slot as usize);
                    expected[index] = young;
                    dirty[index / CARD_SLOTS] = true;
                }
            }
            expected[from + 1] = owner;
            expected.copy_within(from..from + count, to);
            unsafe {
                data.add(from + 1).write(owner);
                std::ptr::copy(data.add(from), data.add(to), count);
                let copied = std::slice::from_raw_parts(data.add(to), count);
                heap.write_barrier_copy(owner, owner, data.add(from) as usize, copied);
            }
            let before = heap.stats.remembered_buffer_slots;
            heap.collect_minor(&mut roots);
            let moved = unsafe { data.add(to).read() };
            assert_ne!(moved, young);
            assert_eq!(heap.identity_hash(moved), hash);
            for (i, value) in expected.into_iter().enumerate() {
                dirty[i / CARD_SLOTS] |= value == young;
                assert_eq!(unsafe { data.add(i).read() }, if value == young { moved } else { value });
            }
            let scanned = (0..len).filter(|i| dirty[i / CARD_SLOTS]).count();
            assert_eq!(heap.stats.remembered_buffer_slots - before, scanned as u64);
        }
    }

    #[test]
    fn copies_without_source_cards_distinguish_a_different_last_slot_from_a_fill() {
        let mut heap = Heap::new(HeapConfig { poison_freed: true, ..HeapConfig::default() });
        let mut roots = SimpleRoots::default();
        let mut buffer = heap.alloc_var(BuiltInDescs::BUF_REF, 4096, OriginId::DUMMY, &mut roots);
        roots.refs.push(&mut buffer);
        heap.collect_minor(&mut roots);
        let owner = *roots.refs[0];
        let data = owner.var_data_ptr().cast::<HeapRef>();
        let source = heap.alloc_var(BuiltInDescs::BUF_REF, 16, OriginId::DUMMY, &mut roots);
        let repeated = heap.alloc_string("repeat", OriginId::DUMMY, &mut roots);
        let last = heap.alloc_string("last", OriginId::DUMMY, &mut roots);
        let src = source.var_data_ptr().cast::<HeapRef>();
        unsafe {
            std::slice::from_raw_parts_mut(src, 15).fill(repeated);
            src.add(15).write(last);
            for (start, backing) in [(0, source), (1024, HeapRef::NULL)] {
                std::ptr::copy_nonoverlapping(src, data.add(start), 16);
                let copied = std::slice::from_raw_parts(data.add(start), 16);
                heap.write_barrier_copy(owner, backing, src as usize, copied);
            }
        }
        for _ in 0..3 {
            let before = heap.stats.remembered_buffer_slots;
            heap.collect_minor(&mut roots);
            assert_eq!(heap.stats.remembered_buffer_slots - before, 32);
            for i in 0..16 {
                let value = unsafe { data.add(i).read() };
                assert_eq!(value, unsafe { data.add(1024 + i).read() });
                assert_eq!(heap.read_string(value), if i == 15 { "last" } else { "repeat" });
            }
        }
        assert!(!header_is_remembered(unsafe { owner.read_header() }));
    }

    #[test]
    fn sparse_cards_skip_gaps_and_drop_promoted_or_overwritten_edges() {
        for len in [373, 389, 1029, 65509, 131077] {
            let mut heap = Heap::new(HeapConfig { los_threshold: 2048, poison_freed: true, ..HeapConfig::default() });
            let mut roots = SimpleRoots::default();
            let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut roots);
            roots.refs.push(&mut owner);
            heap.collect_minor(&mut roots);
            let buffer = *roots.refs[0];
            let data = buffer.var_data_ptr().cast::<HeapRef>();
            let write = |heap: &mut Heap, index: usize, value: HeapRef| {
                let slot = unsafe { data.add(index) };
                unsafe { slot.write(value) };
                heap.write_barrier_at(buffer, value, slot as usize);
            };
            let shared = heap.alloc_string("shared", OriginId::DUMMY, &mut roots);
            let hash = heap.identity_hash(shared);
            let before = heap.stats.remembered_buffer_slots;
            for index in [len - 1, 0, len / 2, 15, 0] {
                write(&mut heap, index, shared);
            }
            heap.collect_minor(&mut roots);
            assert_eq!(heap.stats.remembered_buffer_slots - before, 2 * 16 + 5);
            let relocated = unsafe { data.read() };
            assert_ne!(relocated, shared);
            assert_eq!(heap.identity_hash(relocated), hash);
            assert_eq!(unsafe { data.add(len - 1).read() }, relocated);
            let newer = heap.alloc_string("new", OriginId::DUMMY, &mut roots);
            write(&mut heap, len / 2, HeapRef::NULL);
            write(&mut heap, 16, newer);
            heap.collect_major(&mut roots);
            let before = heap.stats.remembered_buffer_slots;
            heap.collect_minor(&mut roots);
            assert_eq!(heap.stats.remembered_buffer_slots - before, 2 * 16 + 5);
            let promoted = unsafe { data.read() };
            assert_eq!(header_space(unsafe { promoted.read_header() }), SpaceKind::Immix);
            assert_eq!(heap.identity_hash(promoted), hash);
            assert_eq!(unsafe { data.add(len - 1).read() }, promoted);
            let before = heap.stats.remembered_buffer_slots;
            heap.collect_minor(&mut roots);
            assert_eq!(heap.stats.remembered_buffer_slots - before, 16);
            assert_eq!(heap.read_string(unsafe { data.add(16).read() }), "new");
            assert_eq!(heap.stats.write_barrier_hits, 1);
            assert!(!header_is_remembered(unsafe { buffer.read_header() }));
        }
    }

    #[test]
    fn packed_reservations_stop_before_gc_or_large_object_placement() {
        let mut heap = Heap::new(HeapConfig { nursery_bytes: 4096, los_threshold: 1024, ..HeapConfig::default() });
        let reserve = |heap: &mut Heap, len| unsafe {
            heap.try_alloc_packed::<false>(BuiltInDescs::BUF_U8, len, OriginId(42))
        };
        for len in [0, 1, 1000, 1000, 1000, 984] {
            let b = reserve(&mut heap, len).unwrap();
            unsafe { std::ptr::write_bytes(b.var_data_ptr(), b'x', len) };
            assert_eq!(unsafe { b.read_var_len() }, len);
        }
        assert_eq!(heap.nursery_used(), 4088);
        assert!(reserve(&mut heap, 32).is_none());
        assert!(reserve(&mut heap, usize::MAX).is_none());
        assert_eq!(heap.stats.minor_collections, 0);
        assert_eq!(heap.stats.by_origin_and_type[&(OriginId(42), BuiltInDescs::BUF_U8)], (6, 4088));
        heap.collect_minor(&mut SimpleRoots::default());
        assert!(reserve(&mut heap, 1001).is_none());
        heap.config.stress_gc = true;
        assert!(reserve(&mut heap, 1).is_none());
        assert_eq!(heap.nursery_used(), 0);
    }

    #[test]
    fn window_and_host_occupancy_follow_alignment_through_copying() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut desc = heap.descriptor(BuiltInDescs::CELL_SCALAR).clone();
        desc.align = 64;
        let id = heap.register_descriptor(desc);
        let window = heap.allocation_window();
        let mut aligned = heap.alloc_fixed(id, OriginId::DUMMY, &mut SimpleRoots::default());
        let mut record = unsafe {
            let ptr = HeapRef((*window).cursor);
            ptr.write_header(make_header(BuiltInDescs::NATIVE_RECORD, SpaceKind::Nursery, 0)
                | crate::inline_shape(0, 0).unwrap());
            (*window).cursor += 8;
            (*window).records += 1;
            (*window).record_bytes += 8;
            ptr
        };
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut record, &mut aligned], anys: vec![] });
        assert_eq!(heap.allocation_window(), window);
        assert_eq!(heap.stats.type_stats(BuiltInDescs::NATIVE_RECORD), (1, 8));
        assert_eq!(heap.stats.total_alloc_bytes, 72);
        assert_eq!(heap.stats.minor_survived_bytes, 72);
        assert_eq!(heap.stats.current_live_bytes, 128);
        assert_eq!(heap.stats.peak_live_bytes, 128);
        assert_eq!(heap.nursery_used(), 128);
        assert_eq!(aligned.0 % 64, 0);
        assert_eq!(unsafe { heap.native_fields(record).0 }, &[] as &[u64]);
        heap.alloc_fixed(BuiltInDescs::CELL_SCALAR, OriginId::DUMMY, &mut SimpleRoots::default());
        let next = heap.alloc_fixed(id, OriginId::DUMMY, &mut SimpleRoots::default());
        assert_eq!(next.0 % 64, 0);
        heap.flush_allocations();
        assert_eq!(heap.stats.current_live_bytes, heap.nursery_used());
        assert_eq!(heap.stats.total_alloc_bytes, 152);
        assert_eq!(heap.stats.total_allocs, 4);
    }

    #[test]
    fn over_aligned_objects_survive_immix_hole_reuse() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            tenure_age: 0,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut desc = heap.descriptor(BuiltInDescs::CELL_SCALAR).clone();
        desc.align = 512;
        let id = heap.register_descriptor(desc);
        let mut roots = Vec::new();
        for i in 0..12u64 {
            let mut ptr = heap.alloc_fixed(id, OriginId::DUMMY, &mut SimpleRoots::default());
            unsafe { ptr.payload_ptr().cast::<u64>().write(i) };
            heap.collect_minor(&mut SimpleRoots { refs: vec![&mut ptr], anys: vec![] });
            assert_eq!(ptr.0 % 512, 0);
            if i % 2 == 0 {
                roots.push(ptr);
            }
        }
        let old = roots[0];
        heap.collect_major(&mut SimpleRoots { refs: roots.iter_mut().collect(), anys: vec![] });
        assert_ne!(old, roots[0]);
        assert_eq!(heap.stats.current_live_bytes, 6 * 512);
        for (i, ptr) in roots.into_iter().enumerate() {
            assert_eq!(ptr.0 % 512, 0);
            assert_eq!(unsafe { ptr.payload_ptr().cast::<u64>().read() }, i as u64 * 2);
        }
    }

    #[test]
    fn direct_immix_allocations_trigger_reclamation_with_an_empty_nursery() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            major_gc_threshold_bytes: 8192,
            ..HeapConfig::default()
        });
        for _ in 0..3 {
            let ptr = heap.alloc_var(BuiltInDescs::BUF_U8, 4096, OriginId::DUMMY, &mut SimpleRoots::default());
            assert_eq!(header_space(unsafe { ptr.read_header() }), SpaceKind::Immix);
        }
        assert_eq!(heap.stats.major_collections, 1);
        assert_eq!(heap.stats.minor_collections, 0);
        assert_eq!(heap.stats.current_live_bytes, 4112);
        heap.config.los_threshold = usize::MAX;
        let ptr = heap.alloc_var(BuiltInDescs::BUF_U8, crate::immix::IMMIX_BLOCK_SIZE,
            OriginId::DUMMY, &mut SimpleRoots::default());
        assert_eq!(header_space(unsafe { ptr.read_header() }), SpaceKind::LargeObject);
    }

    #[test]
    fn compaction_forwards_remembered_owners_without_losing_card_precision() {
        check_card_compaction(64);
        check_card_compaction(389);
    }

    fn check_card_compaction(len: usize) {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            tenure_age: 0,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut buffers = Vec::new();
        for i in 0..16 {
            let mut obj = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut SimpleRoots::default());
            heap.collect_minor(&mut SimpleRoots { refs: vec![&mut obj], anys: vec![] });
            if i % 2 == 0 {
                buffers.push(obj);
            }
        }
        heap.config.tenure_age = 2;
        let owner = buffers[0];
        let hash = heap.identity_hash(owner);
        let data = owner.var_data_ptr().cast::<HeapRef>();
        unsafe { data.add(1).write(buffers[1]) };
        let value = heap.alloc_string("moved", OriginId::DUMMY, &mut SimpleRoots::default());
        for i in 16..32 {
            let slot = unsafe { data.add(i) };
            unsafe { slot.write(value) };
            heap.write_barrier_at(owner, value, slot as usize);
        }
        heap.collect_major(&mut SimpleRoots { refs: buffers.iter_mut().collect(), anys: vec![] });
        assert_ne!(owner, buffers[0]);
        assert_eq!(heap.identity_hash(buffers[0]), hash);
        let before = heap.stats.remembered_buffer_slots;
        heap.collect_minor(&mut SimpleRoots { refs: buffers.iter_mut().collect(), anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, 16);
        let moved = buffers[0].var_data_ptr().cast::<HeapRef>();
        assert_eq!(unsafe { moved.add(1).read() }, buffers[1]);
        let first = unsafe { moved.add(16).read() };
        assert_eq!(heap.read_string(first), "moved");
        for index in 17..32 {
            assert_eq!(unsafe { moved.add(index).read() }, first);
        }
        assert_eq!(heap.stats.write_barrier_hits, 1);
        let clean = buffers[1];
        let slot = unsafe { clean.var_data_ptr().cast::<HeapRef>().add(len - 1) };
        let next = heap.alloc_string("second", OriginId::DUMMY, &mut SimpleRoots::default());
        unsafe { slot.write(next) };
        heap.write_barrier_at(clean, next, slot as usize);
        let before = heap.stats.remembered_buffer_slots;
        heap.collect_minor(&mut SimpleRoots { refs: buffers.iter_mut().collect(), anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, 16 + ((len - 1) % 16 + 1) as u64);
        assert_eq!(heap.read_string(unsafe { slot.read() }), "second");
        assert_eq!(heap.stats.write_barrier_hits, 2);
    }

    #[test]
    fn large_buffer_tail_cards_stay_precise_until_an_invalid_slot_requires_a_full_scan() {
        let mut heap = Heap::new(HeapConfig { poison_freed: true, ..HeapConfig::default() });
        let len = 0xfff * 16 + 1;
        let mut owner = heap.alloc_var(BuiltInDescs::BUF_REF, len, OriginId::DUMMY, &mut SimpleRoots::default());
        let data = owner.var_data_ptr().cast::<HeapRef>();
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        let value = heap.alloc_string("tail", OriginId::DUMMY, &mut SimpleRoots::default());
        for index in [len - 2, len - 1, 2] {
            let slot = unsafe { data.add(index) };
            unsafe { slot.write(value) };
            heap.write_barrier_at(owner, value, slot as usize);
        }
        let before = heap.stats.remembered_buffer_slots;
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, 16 + 16 + 1);
        let tail = unsafe { data.add(len - 1).read() };
        assert_eq!(heap.nursery.window.dirty_card, 0);
        assert_eq!(tail, unsafe { data.add(2).read() });
        assert_eq!(heap.read_string(tail), "tail");
        unsafe {
            data.add(len - 2).write(HeapRef::NULL);
            data.add(len - 1).write(HeapRef::NULL);
        }
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        let before = heap.stats.remembered_buffer_slots;
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, 16);
        assert_eq!(heap.read_string(unsafe { data.add(2).read() }), "tail");
        let other = heap.alloc_string("other", OriginId::DUMMY, &mut SimpleRoots::default());
        unsafe { data.add(1000).write(other) };
        heap.write_barrier_at(owner, other, unsafe { data.add(len) } as usize);
        let before = heap.stats.remembered_buffer_slots;
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        assert_eq!(heap.stats.remembered_buffer_slots - before, len as u64);
        assert_eq!(heap.read_string(unsafe { data.add(1000).read() }), "other");
    }

    #[test]
    fn compaction_preserves_distinct_header_only_leaves_at_bitmap_boundaries() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: IMMIX_BLOCK_SIZE,
            tenure_age: 0,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut objects: Vec<_> = (0..IMMIX_BLOCK_SIZE / crate::HEADER_SIZE)
            .map(|_| heap.alloc_native_words(BuiltInDescs::NATIVE_RECORD, &[], &mut [], &[],
                OriginId::DUMMY, 0, &mut SimpleRoots::default()))
            .collect();
        heap.collect_minor(&mut SimpleRoots { refs: objects.iter_mut().collect(), anys: vec![] });
        let mut kept = [0, 63, 64, 128, 256, objects.len() - 1].map(|i| objects[i]);
        let hashes = kept.map(|obj| heap.identity_hash(obj));
        heap.collect_major(&mut SimpleRoots { refs: kept.iter_mut().collect(), anys: vec![] });
        assert_ne!(kept[0], objects[0]);
        assert_eq!(heap.stats.current_live_bytes, kept.len() * crate::HEADER_SIZE);
        assert_eq!(kept.map(|obj| heap.identity_hash(obj)), hashes);
        for obj in kept {
            assert_eq!(unsafe { heap.native_fields(obj).0 }, &[] as &[u64]);
        }
    }

    #[test]
    fn compact_shapes_trace_only_references_at_every_mask_boundary() {
        let mut heap = Heap::new(HeapConfig { poison_freed: true, stress_gc: true, ..HeapConfig::default() });
        for n in [0usize, 1, 22, 23, 63, 64, 65, 128, 129] {
            let mut fields = vec![u64::MAX; n];
            let mut mask = vec![0; flisp_ir::native_bitmap_words(n)];
            if n > 0 {
                let s = heap.alloc_string("shape", OriginId::DUMMY, &mut SimpleRoots::default());
                for i in [0, n - 1] {
                    fields[i] = s.0 as u64;
                    mask[i / 64] |= 1 << (i % 64);
                }
            }
            let before = heap.stats.total_alloc_bytes;
            let mut obj = heap.alloc_native_words(BuiltInDescs::NATIVE_SUM, &[42], &mut fields, &mask,
                OriginId(3), 0, &mut SimpleRoots::default());
            assert_eq!(heap.stats.total_alloc_bytes - before, 16 + 8 * n as u64);
            let id = heap.identity_hash(obj);
            for _ in 0..4 {
                heap.collect_major(&mut SimpleRoots { refs: vec![&mut obj], anys: vec![] });
                assert_eq!(heap.identity_hash(obj), id);
                assert_eq!(unsafe { obj.payload_ptr().cast::<u64>().read() }, 42);
                let (words, actual) = unsafe { heap.native_fields(obj) };
                assert_eq!(&*actual, mask);
                assert_eq!(words.len(), n);
                if n > 0 {
                    assert_eq!(words[0], words[n - 1]);
                    assert_eq!(heap.read_string(HeapRef(words[0] as usize)), "shape");
                    assert!(words[1..n.max(2) - 1].iter().all(|&w| w == u64::MAX));
                }
            }
        }
    }

    #[test]
    fn moving_collection_relocates_decoded_root_words() {
        struct EncodedRoots([usize; 2]);

        impl RootSet for EncodedRoots {
            fn visit_roots(&mut self, visit: &mut dyn FnMut(&mut HeapRef)) {
                let mut root = HeapRef(!self.0[0]);
                visit(&mut root);
                self.0[0] = !root.0;
            }

            fn visit_any_roots(&mut self, visit: &mut dyn FnMut(&mut GcAny)) {
                let mut root = GcAny::from_ref(BuiltInDescs::STRING, HeapRef(!self.0[1]));
                visit(&mut root);
                self.0[1] = !root.as_ref().0;
            }
        }

        let mut heap = Heap::new(HeapConfig { poison_freed: true, ..HeapConfig::default() });
        let ordinary = heap.alloc_string("ordinary", OriginId::DUMMY, &mut SimpleRoots::default());
        let any = heap.alloc_string("any", OriginId::DUMMY, &mut SimpleRoots::default());
        let mut roots = EncodedRoots([!ordinary.0, !any.0]);
        heap.collect_minor(&mut roots);
        assert_ne!(!roots.0[0], ordinary.0);
        assert_ne!(!roots.0[1], any.0);
        heap.collect_major(&mut roots);
        assert_eq!(heap.read_string(HeapRef(!roots.0[0])), "ordinary");
        assert_eq!(heap.read_string(HeapRef(!roots.0[1])), "any");
    }

    #[test]
    fn nursery_relocation_preserves_identity_hash_and_graph() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 8192,
            tenure_age: 2,
            stress_gc: false,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        let s = heap.alloc_string("hello flisp gc", OriginId::DUMMY, &mut empty);
        let h_before = heap.identity_hash(s);

        let mut c = heap.alloc_cell_any(
            GcAny::from_ref(BuiltInDescs::STRING, s),
            OriginId::DUMMY,
            &mut SimpleRoots {
                refs: vec![&mut s.clone()],
                anys: vec![],
            },
        );
        // Trigger 4 minor GCs to evacuate and promote `c` and its string to Immix mature space!
        for _ in 0..4 {
            heap.collect_minor(&mut SimpleRoots {
                refs: vec![&mut c],
                anys: vec![],
            });
        }
        let s_after = heap.cell_any_get(c).as_ref();
        assert_eq!(heap.read_string(s_after), "hello flisp gc");
        assert_eq!(heap.identity_hash(s_after), h_before);
        assert_eq!(header_space(unsafe { c.read_header() }), SpaceKind::Immix);

        // Old-to-young write barrier test: store a brand new nursery string into mature cell `c`!
        let mut empty2 = SimpleRoots::default();
        let young_s = heap.alloc_string("young-edge-value", OriginId::DUMMY, &mut empty2);
        assert_eq!(header_space(unsafe { young_s.read_header() }), SpaceKind::Nursery);
        heap.cell_any_set(c, GcAny::from_ref(BuiltInDescs::STRING, young_s));
        assert!(heap.stats.write_barrier_hits >= 1);

        // Minor collection with ONLY `c` as root must keep `young_s` alive via remembered set!
        heap.collect_minor(&mut SimpleRoots {
            refs: vec![&mut c],
            anys: vec![],
        });
        let young_after = heap.cell_any_get(c).as_ref();
        assert_eq!(heap.read_string(young_after), "young-edge-value");

        // Major GC must keep everything alive and sweep garbage!
        heap.collect_major(&mut SimpleRoots {
            refs: vec![&mut c],
            anys: vec![],
        });
        let final_s = heap.cell_any_get(c).as_ref();
        assert_eq!(heap.read_string(final_s), "young-edge-value");
    }

    #[test]
    fn non_evacuating_major_collection_drops_unreachable_remembered_owners() {
        let mut heap = Heap::new(HeapConfig { tenure_age: 2, ..HeapConfig::default() });
        let mut empty = SimpleRoots::default();
        let mut owner = heap.alloc_cell_any(GcAny::UNIT, OriginId::DUMMY, &mut empty);
        for _ in 0..3 {
            heap.collect_minor(&mut SimpleRoots { refs: vec![&mut owner], anys: vec![] });
        }
        let child = heap.alloc_string("only reachable through the dead owner", OriginId::DUMMY, &mut empty);
        heap.cell_any_set(owner, GcAny::from_ref(BuiltInDescs::STRING, child));

        // The initial minor may keep the child for this collection; after
        // marking finds no live owner the next minor must reclaim it.
        heap.collect_major(&mut empty);
        heap.collect_minor(&mut empty);
        assert_eq!(heap.stats.current_live_bytes, 0);
    }

    #[test]
    fn stress_gc_at_every_allocation() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 16384,
            tenure_age: 1,
            stress_gc: true,
            poison_freed: true,
            ..HeapConfig::default()
        });
        let mut root_cell = HeapRef::NULL;
        for i in 0..50 {
            let text = format!("item-{i}");
            let s = heap.alloc_string(
                &text,
                OriginId::DUMMY,
                &mut SimpleRoots {
                    refs: vec![&mut root_cell],
                    anys: vec![],
                },
            );
            let mut s_mut = s;
            let new_cell = heap.alloc_fixed(
                BuiltInDescs::PAIR_ANY,
                OriginId::DUMMY,
                &mut SimpleRoots {
                    refs: vec![&mut root_cell, &mut s_mut],
                    anys: vec![],
                },
            );
            unsafe {
                let p = new_cell.payload_ptr() as *mut GcAny;
                *p = GcAny::from_ref(BuiltInDescs::STRING, s_mut);
                *p.add(1) = if root_cell.is_null() {
                    GcAny::UNIT
                } else {
                    GcAny::from_ref(BuiltInDescs::PAIR_ANY, root_cell)
                };
            }
            heap.write_barrier(new_cell, s_mut);
            if !root_cell.is_null() {
                heap.write_barrier(new_cell, root_cell);
            }
            root_cell = new_cell;
        }
        assert!(heap.stats.minor_collections >= 50);
        assert!(heap.stats.major_collections >= 10);

        // Walk all 50 linked pairs and verify every string survived intact!
        let mut cur = root_cell;
        for i in (0..50).rev() {
            let p = cur.payload_ptr() as *const GcAny;
            let car = unsafe { *p };
            let cdr = unsafe { *p.add(1) };
            assert_eq!(heap.read_string(car.as_ref()), format!("item-{i}"));
            cur = if cdr.desc_id == BuiltInDescs::UNIT {
                HeapRef::NULL
            } else {
                cdr.as_ref()
            };
        }
        assert!(cur.is_null());
    }

    #[test]
    fn large_object_space_and_scratch_arena() {
        let mut heap = Heap::new(HeapConfig {
            los_threshold: 1024,
            ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        let mut big = heap.alloc_var(BuiltInDescs::BUF_U64, 512, OriginId::DUMMY, &mut empty);
        assert_eq!(header_space(unsafe { big.read_header() }), SpaceKind::LargeObject);
        assert_eq!(heap.los_count(), 1);

        // Keep alive through major GC
        heap.collect_major(&mut SimpleRoots {
            refs: vec![&mut big],
            anys: vec![],
        });
        assert_eq!(heap.los_count(), 1);

        // Drop root -> major GC sweeps LOS object!
        heap.collect_major(&mut SimpleRoots::default());
        assert_eq!(heap.los_count(), 0);

        // Scoped scratch arena
        let m = heap.scratch.enter_scope();
        let p = heap.scratch.alloc(256, 8).unwrap();
        assert!(!p.is_null());
        assert!(heap.scratch.used() >= 256);
        heap.scratch.exit_scope(m);
        assert_eq!(heap.scratch.used(), 0);
    }

    #[test]
    fn alloc_cell_any_preserves_and_relocates_payload_across_minor_gc() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 4096,
            ..HeapConfig::default()
        });
        let mut empty = SimpleRoots::default();
        // Fill nursery nearly full so alloc_cell_any triggers a minor GC while holding the initial GcAny!
        for _ in 0..80 {
            let _ = heap.alloc_string("garbage-fill-string-0123456789", OriginId::DUMMY, &mut empty);
        }
        let s = heap.alloc_string("survivor-in-cell", OriginId::DUMMY, &mut empty);
        let init = GcAny::from_ref(BuiltInDescs::STRING, s);
        let mut cell = heap.alloc_cell_any(init, OriginId::DUMMY, &mut empty);
        let stored = unsafe { *(cell.payload_ptr() as *const GcAny) };
        assert_eq!(heap.read_string(stored.as_ref()), "survivor-in-cell");
        // Survives major GC as well when rooted
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut cell], anys: vec![] });
        let stored2 = unsafe { *(cell.payload_ptr() as *const GcAny) };
        assert_eq!(heap.read_string(stored2.as_ref()), "survivor-in-cell");
    }
}
