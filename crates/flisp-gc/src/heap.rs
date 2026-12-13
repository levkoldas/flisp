use crate::immix::{BlockState, ImmixSpace};
use crate::nursery::Nursery;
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
use std::collections::{HashMap, HashSet};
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
    total_bytes: usize,
    marked: bool,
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
            nursery_bytes: 2 * 1024 * 1024,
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
    immix: ImmixSpace,
    los: HashMap<usize, LosEntry>,
    los_bytes: usize,
    /// Old objects (Immix or LOS) that may contain pointers into the nursery.
    /// Deduplicated in O(1) via `HEADER_REMEMBERED_BIT` in each object's 64-bit header!
    remembered_set: Vec<HeapRef>,
    /// Reserved off-heap worklists & scratch buffers so GC performs ZERO heap allocations!
    worklist: Vec<HeapRef>,
    slot_buf: Vec<*mut HeapRef>,
    rem_scratch: Vec<HeapRef>,
    marked_buf: Vec<HeapRef>,
    relocated_buf: HashMap<HeapRef, HeapRef>,
    live_addrs_buf: HashSet<usize>,
    freed_los_buf: Vec<usize>,
    /// Dynamic major-GC trigger threshold that scales with the live set.
    next_major_gc_threshold: usize,
    /// Opaque stable identity hashes preserved across GC relocation!
    identity_hashes: HashMap<usize, u64>,
    next_identity_seed: u64,
    /// Scoped temporary storage for `with-scratch`.
    pub scratch: ScratchArena,
    pub stats: GcStats,
    /// Counter used in stress_gc mode to alternate minor and major collections.
    stress_counter: u64,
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
            immix: ImmixSpace::new(),
            los: HashMap::new(),
            los_bytes: 0,
            remembered_set: Vec::with_capacity(256),
            worklist: Vec::with_capacity(1024),
            slot_buf: Vec::with_capacity(64),
            rem_scratch: Vec::with_capacity(256),
            marked_buf: Vec::with_capacity(1024),
            relocated_buf: HashMap::with_capacity(256),
            live_addrs_buf: HashSet::with_capacity(256),
            freed_los_buf: Vec::with_capacity(64),
            next_major_gc_threshold,
            identity_hashes: HashMap::new(),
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
        if let Some(&h) = self.identity_hashes.get(&r.0) {
            return h;
        }
        // SplitMix64 hash generator independent of memory address
        self.next_identity_seed = self.next_identity_seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.next_identity_seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let h = z ^ (z >> 31);
        self.identity_hashes.insert(r.0, h);
        h
    }

    /// Generational write barrier: call whenever storing a `HeapRef` into a field of `owner`.
    /// O(1) header-bit deduplication — zero hashing, zero allocations!
    #[inline]
    pub fn write_barrier(&mut self, owner: HeapRef, value: HeapRef) {
        if owner.is_null() || value.is_null() {
            return;
        }
        let owner_h = unsafe { owner.read_header() };
        if header_space(owner_h) != SpaceKind::Nursery
            && self.nursery.contains(value)
            && !header_is_remembered(owner_h)
        {
            unsafe {
                owner.write_header(owner_h | HEADER_REMEMBERED_BIT);
            }
            self.remembered_set.push(owner);
            self.stats.write_barrier_hits += 1;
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
            (d.total_heap_bytes(0), d.align.max(8) as usize)
        };
        let ptr = self.alloc_raw(total_bytes, align, desc_id, roots);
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
        if self.config.stress_gc {
            self.stress_collect(roots);
        }
        let (total_bytes, align) = {
            let d = self.descriptor(desc_id);
            (d.total_heap_bytes(var_len), d.align.max(8) as usize)
        };
        let ptr = self.alloc_raw(total_bytes, align, desc_id, roots);
        unsafe {
            ptr.write_var_len(var_len);
        }
        self.stats.record_alloc(desc_id, total_bytes, origin);
        ptr
    }

    /// Convenience: allocate a UTF-8 `String` on the managed heap.
    pub fn alloc_string(&mut self, s: &str, origin: OriginId, roots: &mut dyn RootSet) -> HeapRef {
        let r = self.alloc_var(BuiltInDescs::STRING, s.len(), origin, roots);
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

    fn alloc_raw(
        &mut self,
        total_bytes: usize,
        align: usize,
        desc_id: DescId,
        roots: &mut dyn RootSet,
    ) -> HeapRef {
        if total_bytes >= self.config.los_threshold {
            // Large-Object Space: non-moving allocation
            if self.los_bytes + self.immix.live_bytes() >= self.next_major_gc_threshold {
                self.collect_major(roots);
            }
            return self.alloc_los(total_bytes, align, desc_id);
        }

        // Objects larger than the entire nursery bypass nursery directly to Immix
        // (avoiding a fruitless minor GC on every allocation when nursery_size < los_threshold).
        if total_bytes <= self.nursery.capacity() {
            // Fast-path bump allocation in Nursery
            if let Some(ptr) = self.nursery.alloc(total_bytes, align) {
                unsafe {
                    ptr.write_header(make_header(desc_id, SpaceKind::Nursery, 0));
                }
                return ptr;
            }

            // Nursery full -> Minor collection!
            self.collect_minor(roots);
            if let Some(ptr) = self.nursery.alloc(total_bytes, align) {
                unsafe {
                    ptr.write_header(make_header(desc_id, SpaceKind::Nursery, 0));
                }
                return ptr;
            }
        }

        // Still didn't fit in nursery -> allocate directly in Immix mature space.
        // Pre-remember pointerful objects so initializing writes whose barrier was elided
        // under the fresh-allocation assumption are still traced on the next minor GC.
        let ptr = self.immix.alloc(total_bytes, align);
        let has_ptrs = !self.descriptors[desc_id.0 as usize].is_pointer_free;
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

    fn alloc_los(&mut self, total_bytes: usize, align: usize, desc_id: DescId) -> HeapRef {
        let layout = Layout::from_size_align(total_bytes, align.max(16)).expect("LOS layout");
        let raw = unsafe { alloc_zeroed(layout) };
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
                total_bytes,
                marked: false,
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
    fn object_total_bytes(&self, obj: HeapRef, desc_id: DescId) -> usize {
        let d = self.descriptor(desc_id);
        if d.is_variable_size {
            let len = unsafe { obj.read_var_len() };
            d.total_heap_bytes(len)
        } else {
            d.total_heap_bytes(0)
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
    fn for_each_child_slot<F>(&self, obj: HeapRef, desc_id: DescId, mut f: F)
    where
        F: FnMut(*mut HeapRef),
    {
        let desc = self.descriptor(desc_id);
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

        // Precise layouts for native word aggregates. Sums and closures
        // have a non-pointer tag/code prefix; the bitmap follows the fields.
        let prefix = match desc_id {
            BuiltInDescs::NATIVE_RECORD => Some(0),
            BuiltInDescs::NATIVE_SUM | BuiltInDescs::NATIVE_CLOSURE => Some(1),
            _ => None,
        };
        if let Some(prefix) = prefix {
            let payload_words = unsafe { obj.read_var_len() }.saturating_sub(prefix);
            let fields = native_field_words(payload_words);
            let values = unsafe { obj.var_data_ptr().cast::<u64>().add(prefix) };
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
            if desc.elem_is_ref {
                for i in 0..len {
                    let slot = unsafe { (data.add(i * desc.elem_stride as usize)) as *mut HeapRef };
                    f(slot);
                }
            } else if desc.elem_is_any {
                for i in 0..len {
                    let any_ptr = unsafe { (data.add(i * desc.elem_stride as usize)) as *mut GcAny };
                    let any_val = unsafe { *any_ptr };
                    if !self.is_desc_scalar(any_val.desc_id) {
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
                            if !self.is_desc_scalar(any_val.desc_id) {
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
            if !self.is_desc_scalar(any_val.desc_id) {
                let ref_slot = unsafe { &mut (*any_ptr).payload as *mut u64 as *mut HeapRef };
                f(ref_slot);
            }
        }
    }

    /// Evacuate a single nursery object to `to`-space or promote to Immix mature space.
    fn evacuate_young(
        &mut self,
        old_ref: HeapRef,
        to_cursor: &mut usize,
        cheney_queue: &mut Vec<HeapRef>,
    ) -> HeapRef {
        if old_ref.is_null() || !self.nursery.contains(old_ref) {
            return old_ref;
        }
        let header = unsafe { old_ref.read_header() };
        if header_is_forwarded(header) {
            return header_forwarded_addr(header);
        }
        let desc_id = header_desc_id(header);
        let age = header_age(header);
        let total_bytes = self.object_total_bytes(old_ref, desc_id);
        let align = self.descriptor(desc_id).align.max(8) as usize;

        let (new_ref, promoted) = if age >= self.config.tenure_age {
            let dst = self.immix.alloc(total_bytes, align);
            (dst, true)
        } else if let Some(dst) = self.nursery.alloc_to(to_cursor, total_bytes, align) {
            (dst, false)
        } else {
            let dst = self.immix.alloc(total_bytes, align);
            (dst, true)
        };

        unsafe {
            std::ptr::copy_nonoverlapping(old_ref.as_ptr(), new_ref.as_ptr(), total_bytes);
            let new_h = if promoted {
                make_header(desc_id, SpaceKind::Immix, self.config.tenure_age)
            } else {
                make_header(desc_id, SpaceKind::Nursery, (age + 1).min(7))
            };
            new_ref.write_header(new_h);
            old_ref.write_header(make_forwarding_header(new_ref));
        }

        // Preserve opaque identity hash across relocation (fast-path skip when unused!)
        if !self.identity_hashes.is_empty() {
            if let Some(h) = self.identity_hashes.remove(&old_ref.0) {
                self.identity_hashes.insert(new_ref.0, h);
            }
        }

        self.stats.minor_survived_bytes += total_bytes as u64;
        if promoted {
            self.stats.promoted_bytes += total_bytes as u64;
        }
        cheney_queue.push(new_ref);
        new_ref
    }

    /// Minor generational collection: evacuates live nursery objects from roots + remembered set.
    /// Zero heap allocations and zero `HashSet` hashing on the hot path!
    pub fn collect_minor(&mut self, roots: &mut dyn RootSet) {
        let t0 = Instant::now();
        self.nursery.prepare_to_space();
        let mut to_cursor = 0usize;
        let mut queue = std::mem::take(&mut self.worklist);
        queue.clear();
        let mut slot_buf = std::mem::take(&mut self.slot_buf);
        let mut old_rem = std::mem::take(&mut self.remembered_set);
        let mut new_rem = std::mem::take(&mut self.rem_scratch);
        new_rem.clear();

        // 1. Evacuate roots directly. No root slot address escapes its
        // provider's callback (some providers decode and write back a word).
        roots.visit_roots(&mut |root| {
            *root = self.evacuate_young(*root, &mut to_cursor, &mut queue);
        });
        roots.visit_any_roots(&mut |root| {
            if !self.is_desc_scalar(root.desc_id) {
                root.payload = self.evacuate_young(root.as_ref(), &mut to_cursor, &mut queue).0 as u64;
            }
        });

        // 2. Scan remembered set (old-to-young edges!)
        for old_obj in old_rem.drain(..) {
            let h = unsafe { old_obj.read_header() };
            let desc_id = header_desc_id(h);
            slot_buf.clear();
            self.for_each_child_slot(old_obj, desc_id, |s| slot_buf.push(s));
            let mut still_points_young = false;
            for &slot in &slot_buf {
                let target = unsafe { *slot };
                if self.nursery.contains(target) {
                    let updated = self.evacuate_young(target, &mut to_cursor, &mut queue);
                    unsafe { *slot = updated };
                    if self.nursery.contains_in_to_space(updated) {
                        still_points_young = true;
                    }
                }
            }
            Self::refresh_slice_ptr(old_obj, desc_id);
            if still_points_young {
                // Keep HEADER_REMEMBERED_BIT set
                new_rem.push(old_obj);
            } else {
                unsafe {
                    old_obj.write_header(h & !HEADER_REMEMBERED_BIT);
                }
            }
        }

        // 3. Cheney BFS scan of evacuated objects + ephemeron fixed-point (Hayes 1997)
        let mut head = 0usize;
        loop {
            while head < queue.len() {
                let obj = queue[head];
                head += 1;
                let h = unsafe { obj.read_header() };
                let desc_id = header_desc_id(h);
                let obj_is_old = header_space(h) != SpaceKind::Nursery;
                slot_buf.clear();
                self.for_each_child_slot(obj, desc_id, |s| slot_buf.push(s));
                let mut points_young = false;
                for &slot in &slot_buf {
                    let target = unsafe { *slot };
                    if self.nursery.contains(target) {
                        let updated = self.evacuate_young(target, &mut to_cursor, &mut queue);
                        unsafe { *slot = updated };
                        if obj_is_old && self.nursery.contains_in_to_space(updated) {
                            points_young = true;
                        }
                    }
                }
                Self::refresh_slice_ptr(obj, desc_id);
                if points_young && !header_is_remembered(h) {
                    unsafe {
                        obj.write_header(h | HEADER_REMEMBERED_BIT);
                    }
                    new_rem.push(obj);
                }
            }
            let before = queue.len();
            let (nursery_lo, nursery_hi) = self.nursery.from_range();
            roots.visit_ephemerons(
                &mut |key| {
                    let addr = key.0;
                    let in_nursery = addr >= nursery_lo && addr < nursery_hi;
                    !key.is_null()
                        && (!in_nursery || header_is_forwarded(unsafe { key.read_header() }))
                },
                &mut |val| {
                    *val = self.evacuate_young(*val, &mut to_cursor, &mut queue);
                },
            );
            if queue.len() == before {
                break;
            }
        }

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
        if !self.identity_hashes.is_empty() {
            self.identity_hashes.retain(|&addr, _| !self.nursery.contains(HeapRef(addr)));
        }

        self.remembered_set = new_rem;
        self.rem_scratch = old_rem;
        self.slot_buf = slot_buf;
        self.nursery.flip(to_cursor, self.config.poison_freed);
        self.worklist = queue;

        // Recompute live bytes & telemetry
        self.stats.minor_collections += 1;
        self.stats.current_live_bytes = self.nursery.used() + self.immix.live_bytes() + self.los_bytes;
        self.stats.record_minor_pause(t0.elapsed().as_nanos() as u64);

        // Trigger major GC if mature + LOS exceeded dynamic threshold.
        // Skip the redundant second minor collection since we just evacuated the nursery above.
        if self.immix.live_bytes() + self.los_bytes >= self.next_major_gc_threshold {
            self.collect_major_body(roots);
        }
    }

    /// Full Major GC: evacuates nursery, marks Immix + LOS precisely using O(1) header mark bits,
    /// performs opportunistic Immix evacuation of fragmented blocks, sweeps dead LOS objects,
    /// and updates the remembered set with zero per-object Vec allocations!
    pub fn collect_major(&mut self, roots: &mut dyn RootSet) {
        // First empty the nursery via minor evacuation (promoting/compacting young objects)
        self.collect_minor_inner(roots);
        self.collect_major_body(roots);
    }

    fn collect_major_body(&mut self, roots: &mut dyn RootSet) {
        let t0 = Instant::now();

        // 1. Clear all marks in Immix and LOS
        self.immix.clear_marks();
        for entry in self.los.values_mut() {
            entry.marked = false;
        }

        // 2. Precise Mark Phase using O(1) HEADER_MARKED_BIT + reserved off-heap worklist
        let mut mark_stack = std::mem::take(&mut self.worklist);
        let mut marked_objs = std::mem::take(&mut self.marked_buf);
        let mut slot_buf = std::mem::take(&mut self.slot_buf);
        mark_stack.clear();
        marked_objs.clear();

        #[inline]
        fn try_mark(r: HeapRef, marked_objs: &mut Vec<HeapRef>, mark_stack: &mut Vec<HeapRef>) {
            if r.is_null() {
                return;
            }
            let h = unsafe { r.read_header() };
            if !header_is_marked(h) {
                unsafe {
                    r.write_header(h | HEADER_MARKED_BIT);
                }
                marked_objs.push(r);
                mark_stack.push(r);
            }
        }

        roots.visit_roots(&mut |root| try_mark(*root, &mut marked_objs, &mut mark_stack));
        roots.visit_any_roots(&mut |root| {
            if !self.is_desc_scalar(root.desc_id) {
                try_mark(root.as_ref(), &mut marked_objs, &mut mark_stack);
            }
        });

        // Drain mark stack + ephemeron fixed-point (Hayes 1997) so self-referential
        // weak-keyed continuations cannot keep themselves alive when unreachable from strong roots.
        loop {
            while let Some(obj) = mark_stack.pop() {
                let h = unsafe { obj.read_header() };
                let desc_id = header_desc_id(h);
                let total_bytes = self.object_total_bytes(obj, desc_id);
                match header_space(h) {
                    SpaceKind::Immix => {
                        if let Some(bidx) = self.immix.find_block(obj) {
                            self.immix.mark_object(bidx, obj, total_bytes);
                        }
                    }
                    SpaceKind::LargeObject => {
                        if let Some(entry) = self.los.get_mut(&obj.0) {
                            entry.marked = true;
                        }
                    }
                    SpaceKind::Nursery => {}
                }
                slot_buf.clear();
                self.for_each_child_slot(obj, desc_id, |s| slot_buf.push(s));
                for &slot in &slot_buf {
                    let child = unsafe { *slot };
                    try_mark(child, &mut marked_objs, &mut mark_stack);
                }
            }
            let before = marked_objs.len();
            roots.visit_ephemerons(
                &mut |key| !key.is_null() && header_is_marked(unsafe { key.read_header() }),
                &mut |val| try_mark(*val, &mut marked_objs, &mut mark_stack),
            );
            if marked_objs.len() == before {
                break;
            }
        }

        // 2b. Prune dead (unmarked) weak references BEFORE Immix evacuation can overwrite dead holes!
        roots.sweep_weak(&mut |weak_ref| {
            !weak_ref.is_null() && header_is_marked(unsafe { weak_ref.read_header() })
        });

        // 3. Opportunistic Immix Evacuation of fragmented blocks!
        let evac_blocks = self.immix.select_evacuation_candidates();
        let mut relocated = std::mem::take(&mut self.relocated_buf);
        relocated.clear();
        let mut live_addrs = std::mem::take(&mut self.live_addrs_buf);
        live_addrs.clear();
        if evac_blocks > 0 {
            // Evacuate every marked object residing in a BlockState::Evacuate block
            for &obj in &marked_objs {
                let h = unsafe { obj.read_header() };
                if header_space(h) != SpaceKind::Immix {
                    continue;
                }
                let Some(bidx) = self.immix.find_block(obj) else {
                    continue;
                };
                if self.immix.blocks[bidx].state != BlockState::Evacuate {
                    continue;
                }
                let desc_id = header_desc_id(h);
                let total_bytes = self.object_total_bytes(obj, desc_id);
                let align = self.descriptor(desc_id).align.max(8) as usize;
                let dst = self.immix.alloc_evac_target(total_bytes, align);
                unsafe {
                    std::ptr::copy_nonoverlapping(obj.as_ptr(), dst.as_ptr(), total_bytes);
                    // Clean header (neither marked nor remembered yet)
                    dst.write_header(make_header(desc_id, SpaceKind::Immix, self.config.tenure_age));
                    obj.write_header(make_forwarding_header(dst));
                }
                if !self.identity_hashes.is_empty() {
                    if let Some(ih) = self.identity_hashes.remove(&obj.0) {
                        self.identity_hashes.insert(dst.0, ih);
                    } else {
                        self.identity_hashes.remove(&dst.0);
                    }
                }
                relocated.insert(obj, dst);
            }

            // Rewrite all root pointers and all live object fields pointing to relocated objects!
            roots.visit_roots(&mut |root| {
                if let Some(&new_root) = relocated.get(root) {
                    *root = new_root;
                }
            });
            roots.visit_any_roots(&mut |root| {
                if !self.is_desc_scalar(root.desc_id) {
                    if let Some(&new_root) = relocated.get(&root.as_ref()) {
                        root.payload = new_root.0 as u64;
                    }
                }
            });

            // Rewrite surviving ephemeron value roots and weak keys to post-evacuation addresses.
            roots.visit_ephemerons(
                &mut |_| true,
                &mut |val| {
                    if let Some(&new_val) = relocated.get(val) {
                        *val = new_val;
                    }
                },
            );
            roots.sweep_weak(&mut |weak_ref| {
                if let Some(&new_ref) = relocated.get(weak_ref) {
                    *weak_ref = new_ref;
                }
                true
            });

            // Update marked_objs in-place to post-relocation addresses & clear HEADER_MARKED_BIT + HEADER_REMEMBERED_BIT
            for obj in &mut marked_objs {
                if let Some(&new_o) = relocated.get(obj) {
                    *obj = new_o;
                } else {
                    let h = unsafe { obj.read_header() };
                    unsafe {
                        obj.write_header(h & !(HEADER_MARKED_BIT | HEADER_REMEMBERED_BIT));
                    }
                }
            }

            // Rewrite internal child slots & rebuild remembered set cleanly in a single pass!
            let mut rebuilt_rem = std::mem::take(&mut self.rem_scratch);
            rebuilt_rem.clear();
            for &obj in &marked_objs {
                let h = unsafe { obj.read_header() };
                let desc_id = header_desc_id(h);
                let is_old = header_space(h) != SpaceKind::Nursery;
                slot_buf.clear();
                self.for_each_child_slot(obj, desc_id, |s| slot_buf.push(s));
                let mut points_young = false;
                for &slot in &slot_buf {
                    let mut target = unsafe { *slot };
                    if let Some(&new_t) = relocated.get(&target) {
                        unsafe { *slot = new_t };
                        target = new_t;
                    }
                    if is_old && self.nursery.contains(target) {
                        points_young = true;
                    }
                }
                Self::refresh_slice_ptr(obj, desc_id);
                if points_young {
                    unsafe {
                        obj.write_header(h | HEADER_REMEMBERED_BIT);
                    }
                    rebuilt_rem.push(obj);
                }
            }
            self.immix.finish_evacuation(self.config.poison_freed);
            self.rem_scratch = std::mem::replace(&mut self.remembered_set, rebuilt_rem);

            // Prune dead identity hashes only if any exist
            if !self.identity_hashes.is_empty() {
                live_addrs.extend(marked_objs.iter().map(|r| r.0));
                self.identity_hashes.retain(|addr, _| live_addrs.contains(addr));
            }
        } else {
            // Even without evacuation, sweep can release an owner (including
            // a LOS object) while its young child survives the preceding minor
            // collection. A later minor must not walk that reclaimed address.
            // Live owners keep their remembered bits and already-updated slots.
            self.remembered_set.retain(|owner| header_is_marked(unsafe { owner.read_header() }));

            // Clear HEADER_MARKED_BIT on all marked live objects!
            for &obj in &marked_objs {
                let h = unsafe { obj.read_header() };
                unsafe {
                    obj.write_header(h & !HEADER_MARKED_BIT);
                }
            }
            // Prune dead identity hashes only if any exist
            if !self.identity_hashes.is_empty() {
                live_addrs.extend(marked_objs.iter().map(|r| r.0));
                self.identity_hashes.retain(|addr, _| live_addrs.contains(addr));
            }
        }
        self.relocated_buf = relocated;
        self.live_addrs_buf = live_addrs;
        self.immix.reclaim_excess_free_blocks(4);

        // 4. Sweep unmarked Large Objects using reserved off-heap buffer
        let mut freed_los = std::mem::take(&mut self.freed_los_buf);
        freed_los.clear();
        for (&addr, entry) in &self.los {
            if !entry.marked {
                freed_los.push(addr);
            }
        }
        for addr in freed_los.drain(..) {
            if let Some(entry) = self.los.remove(&addr) {
                self.los_bytes = self.los_bytes.saturating_sub(entry.total_bytes);
                unsafe {
                    dealloc(entry.ptr.as_ptr(), entry.layout);
                }
            }
        }
        self.freed_los_buf = freed_los;

        self.worklist = mark_stack;
        self.marked_buf = marked_objs;
        self.slot_buf = slot_buf;
        self.stats.major_collections += 1;
        let mature_live = self.immix.live_bytes() + self.los_bytes;
        self.next_major_gc_threshold = self
            .config
            .major_gc_threshold_bytes
            .max(mature_live.saturating_mul(2));
        self.stats.current_live_bytes = self.nursery.used() + mature_live;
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
