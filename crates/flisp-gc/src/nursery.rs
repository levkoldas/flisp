use crate::object::{BuiltInDescs, HeapRef};
use flisp_ir::{DescId, align_up, checked_align_up};
use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::alloc::{Layout, alloc, dealloc};

pub(crate) const DEFAULT_NURSERY_BYTES: usize = 2 * 1024 * 1024;
const MAX_NURSERY_BYTES: usize = 8 * 1024 * 1024;
const RESIZE_STEP: usize = DEFAULT_NURSERY_BYTES / 4;
const SURVIVOR_HEADROOM: usize = 8;
const QUIET_COLLECTIONS: u8 = 3;
const RESIZE_BACKOFF: u8 = 8;

#[repr(C)]
pub struct AllocationWindow {
    pub cursor: usize,
    pub limit: usize,
    pub cutoff: usize,
    pub dirty_card: usize,
    pub records: u64,
    pub record_bytes: u64,
    pub sums: u64,
    pub sum_bytes: u64,
    pub(crate) buffers: [[u64; 2]; Self::BUFFERS.len()],
    pub countdown: [u8; 256],
}

impl AllocationWindow {
    pub(crate) const BUFFERS: [DescId; 7] = [
        BuiltInDescs::BUF_U8, BuiltInDescs::BUF_REF, BuiltInDescs::BUF_U64, BuiltInDescs::BUF_I64,
        BuiltInDescs::BUF_PACKED16, BuiltInDescs::BUF_PACKED32, BuiltInDescs::BUF_F64,
    ];

    pub fn buffer_counter(desc: DescId) -> usize {
        let slot = Self::BUFFERS.iter().position(|&d| d == desc).expect("not a packed buffer");
        std::mem::offset_of!(Self, buffers) + slot * size_of::<[u64; 2]>()
    }
}

const _: () = {
    use std::mem::offset_of;
    assert!(offset_of!(AllocationWindow, cursor) + 8 == offset_of!(AllocationWindow, limit));
    assert!(offset_of!(AllocationWindow, records) + 8 == offset_of!(AllocationWindow, record_bytes));
    assert!(offset_of!(AllocationWindow, sums) + 8 == offset_of!(AllocationWindow, sum_bytes));
};

pub(crate) struct Window(Box<UnsafeCell<AllocationWindow>>);

impl Window {
    pub(crate) fn as_ptr(&self) -> *mut AllocationWindow {
        self.0.get()
    }
}

impl Deref for Window {
    type Target = AllocationWindow;

    fn deref(&self) -> &AllocationWindow {
        unsafe { &*self.as_ptr() }
    }
}

impl DerefMut for Window {
    fn deref_mut(&mut self) -> &mut AllocationWindow {
        unsafe { &mut *self.as_ptr() }
    }
}

struct Semispace {
    base: *mut u8,
    layout: Layout,
}

impl Semispace {
    fn try_new(bytes: usize) -> Option<Self> {
        let layout = Layout::from_size_align(bytes, 64).ok()?;
        let base = unsafe { alloc(layout) };
        if base.is_null() {
            return None;
        }
        Some(Self { base, layout })
    }
}

impl Drop for Semispace {
    fn drop(&mut self) {
        unsafe { dealloc(self.base, self.layout) };
    }
}

pub struct Nursery {
    from: Semispace,
    to: Semispace,
    pub(crate) window: Window,
    to_capacity: usize,
    retained: usize,
    sustained: usize,
    quiet_peak: usize,
    adaptive: bool,
    quiet: u8,
    resize_backoff: u8,
}

unsafe impl Send for Nursery {}

impl Nursery {
    pub fn new(capacity: usize) -> Self {
        let cap = align_up(capacity.max(4096), 4096);
        let from = Semispace::try_new(cap).expect("OOM allocating nursery");
        let to = Semispace::try_new(cap).expect("OOM allocating nursery");
        let base = from.base as usize;
        Self {
            from,
            to,
            window: Window(Box::new(UnsafeCell::new(AllocationWindow {
                cursor: base,
                limit: base + cap,
                cutoff: 0,
                dirty_card: 0,
                records: 0,
                record_bytes: 0,
                sums: 0,
                sum_bytes: 0,
                buffers: [[0; 2]; AllocationWindow::BUFFERS.len()],
                countdown: [crate::feedback::PERIOD; 256],
            }))),
            to_capacity: cap,
            retained: 0,
            sustained: 0,
            quiet_peak: 0,
            adaptive: capacity == DEFAULT_NURSERY_BYTES,
            quiet: 0,
            resize_backoff: 0,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.window.limit - self.from.base as usize
    }

    pub(crate) fn reserved_bytes(&self) -> usize {
        self.from.layout.size() + self.to.layout.size()
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.window.cursor - self.from.base as usize
    }

    #[inline]
    pub fn contains(&self, ptr: HeapRef) -> bool {
        let (base, limit) = self.from_range();
        ptr.0.wrapping_sub(base) < limit - base
    }

    #[inline]
    pub fn from_range(&self) -> (usize, usize) {
        (self.from.base as usize, self.window.limit)
    }

    #[inline]
    pub fn contains_in_to_space(&self, ptr: HeapRef) -> bool {
        ptr.0.wrapping_sub(self.to.base as usize) < self.to_capacity
    }

    #[inline]
    pub fn alloc(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        let ptr = self.reserve(bytes, align)?;
        unsafe { std::ptr::write_bytes(ptr.as_ptr(), 0, bytes) };
        Some(ptr)
    }

    #[inline]
    fn bump(cursor: usize, limit: usize, bytes: usize, align: usize) -> Option<(HeapRef, usize)> {
        let align = align.max(8);
        if !align.is_power_of_two() {
            return None;
        }
        let start = checked_align_up(cursor, align)?;
        let end = start.checked_add(bytes)?;
        (end <= limit).then_some((HeapRef(start), end))
    }

    #[inline]
    pub(crate) fn reserve(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        let (ptr, end) = Self::bump(self.window.cursor, self.window.limit, bytes, align)?;
        self.window.cursor = end;
        Some(ptr)
    }

    #[inline]
    pub fn alloc_to(&mut self, to_cursor: &mut usize, bytes: usize, align: usize) -> Option<HeapRef> {
        let base = self.to.base as usize;
        if align <= 8 && to_cursor.is_multiple_of(8) {
            let end = to_cursor.checked_add(bytes)?;
            if end > self.to_capacity {
                return None;
            }
            let ptr = HeapRef(base + *to_cursor);
            *to_cursor = end;
            return Some(ptr);
        }
        let (ptr, end) = Self::bump(base.checked_add(*to_cursor)?, base + self.to_capacity, bytes, align)?;
        *to_cursor = end - base;
        Some(ptr)
    }

    pub(crate) fn copied_range(&self, copied: usize) -> std::ops::Range<usize> {
        let start = self.to.base as usize;
        start..start + copied
    }

    pub(crate) fn to_capacity(&self) -> usize {
        self.to_capacity
    }

    fn under_pressure(&self) -> bool {
        let capacity = self.capacity();
        self.used() >= capacity - capacity / 8
    }

    pub(crate) fn tenure_limit(&self) -> u8 {
        if self.to_capacity <= self.capacity()
            && self.retained >= self.capacity() / 3
            && self.under_pressure()
        {
            1
        } else {
            7
        }
    }

    pub(crate) fn prepare_collection(&mut self, enabled: bool) {
        if !self.adaptive {
            return;
        }
        let capacity = self.capacity();
        let target = if !enabled {
            DEFAULT_NURSERY_BYTES
        } else if self.quiet >= QUIET_COLLECTIONS {
            align_up(self.quiet_peak * SURVIVOR_HEADROOM, RESIZE_STEP).max(DEFAULT_NURSERY_BYTES)
        } else if self.sustained > capacity / SURVIVOR_HEADROOM && self.under_pressure() {
            align_up(self.sustained * SURVIVOR_HEADROOM, RESIZE_STEP)
                .min(capacity * 2)
                .min(MAX_NURSERY_BYTES)
        } else {
            capacity
        };
        self.prepare_to_space(target);
    }

    fn prepare_to_space(&mut self, mut target: usize) {
        if self.resize_backoff != 0 {
            self.resize_backoff -= 1;
            target = target.min(self.capacity());
        } else if target != self.to.layout.size() {
            if let Some(space) = Semispace::try_new(target) {
                self.to = space;
            } else {
                self.resize_backoff = RESIZE_BACKOFF;
            }
        }
        self.to_capacity = target.min(self.to.layout.size());
    }

    pub fn flip(&mut self, new_cursor: usize, poison: bool) {
        assert!(new_cursor <= self.to_capacity);
        let retained = if self.under_pressure() { new_cursor } else { 0 };
        if self.adaptive {
            if self.capacity() != self.to_capacity {
                self.retained = 0;
                self.quiet = 0;
                self.quiet_peak = 0;
            }
            self.sustained = retained.min(self.retained);
            if self.to_capacity > DEFAULT_NURSERY_BYTES
                && new_cursor < self.to_capacity / (2 * SURVIVOR_HEADROOM)
            {
                self.quiet = self.quiet.saturating_add(1);
                self.quiet_peak = self.quiet_peak.max(new_cursor);
            } else {
                self.quiet = 0;
                self.quiet_peak = 0;
            }
        }
        self.retained = retained;
        if poison {
            unsafe { std::ptr::write_bytes(self.from.base, 0xDE, self.used()) };
        }
        let old_capacity = self.capacity();
        std::mem::swap(&mut self.from, &mut self.to);
        self.window.cursor = self.from.base as usize + new_cursor;
        self.window.limit = self.from.base as usize + self.to_capacity;
        self.to_capacity = old_capacity;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn collect_full(nursery: &mut Nursery, survivors: usize, enabled: bool) {
        nursery.window.cursor = nursery.window.limit;
        let from = nursery.from_range();
        nursery.prepare_collection(enabled);
        assert_eq!(nursery.from_range(), from);
        assert!(nursery.contains(HeapRef(from.1 - 8)));
        assert!(!nursery.contains(HeapRef(from.1)));
        let mut copied = 0;
        let start = nursery.alloc_to(&mut copied, survivors, 8).unwrap();
        assert!(!nursery.contains(start));
        assert!(nursery.contains_in_to_space(start));
        nursery.flip(copied, false);
        assert!(nursery.contains(start));
        assert_eq!(nursery.used(), survivors);
    }

    #[test]
    fn native_and_host_reservations_share_the_window_across_resizes() {
        let mut nursery = Nursery::new(DEFAULT_NURSERY_BYTES);
        let address = std::ptr::from_ref(&*nursery.window);
        let base = nursery.window.cursor;
        nursery.window.cursor += 24;
        nursery.window.cutoff = 8192;
        nursery.window.countdown[255] -= 1;
        nursery.window.records += 1;
        nursery.window.record_bytes += 24;
        assert_eq!(nursery.reserve(16, 16), Some(HeapRef(base + 32)));
        assert_eq!(nursery.used(), 48);
        assert_eq!(nursery.reserve(usize::MAX, 8), None);
        assert_eq!(nursery.window.cursor, base + 48);
        for _ in 0..5 {
            collect_full(&mut nursery, DEFAULT_NURSERY_BYTES / 2, true);
        }
        assert_eq!(nursery.capacity(), MAX_NURSERY_BYTES);
        for _ in 0..5 {
            collect_full(&mut nursery, 0, true);
        }
        assert_eq!(nursery.capacity(), DEFAULT_NURSERY_BYTES);
        assert_eq!(nursery.to.layout.size(), DEFAULT_NURSERY_BYTES);
        assert_eq!(std::ptr::from_ref(&*nursery.window), address);
        assert_eq!(nursery.window.cutoff, 8192);
        assert_eq!(nursery.window.countdown[255], 63);
        assert_eq!((nursery.window.records, nursery.window.record_bytes), (1, 24));
    }

    #[test]
    fn resize_ignores_single_bursts_and_tracks_persistent_survival() {
        let mut nursery = Nursery::new(DEFAULT_NURSERY_BYTES);
        for retained in [110, 130, 1024, 0, 1024, 160, 160, 160] {
            collect_full(&mut nursery, retained * 1024, true);
            assert_eq!(nursery.capacity(), DEFAULT_NURSERY_BYTES);
        }
        for _ in 0..8 {
            collect_full(&mut nursery, 300 * 1024, true);
        }
        assert!((DEFAULT_NURSERY_BYTES + 1..DEFAULT_NURSERY_BYTES * 2).contains(&nursery.capacity()));
        for _ in 0..8 {
            collect_full(&mut nursery, 600 * 1024, true);
        }
        assert!((DEFAULT_NURSERY_BYTES * 2..MAX_NURSERY_BYTES).contains(&nursery.capacity()));
        for _ in 0..5 {
            collect_full(&mut nursery, 110 * 1024, true);
        }
        assert_eq!(nursery.capacity(), DEFAULT_NURSERY_BYTES);
    }

    #[test]
    fn partial_collections_do_not_support_a_growth_decision() {
        let mut nursery = Nursery::new(DEFAULT_NURSERY_BYTES);
        for _ in 0..4 {
            collect_full(&mut nursery, DEFAULT_NURSERY_BYTES / 2, true);
            nursery.prepare_collection(true);
            nursery.flip(DEFAULT_NURSERY_BYTES / 2, false);
            assert_eq!(nursery.capacity(), DEFAULT_NURSERY_BYTES);
        }
        let used = nursery.used();
        assert_eq!(nursery.alloc(8, 24), None);
        assert_eq!(nursery.alloc(8, usize::MAX), None);
        assert_eq!(nursery.used(), used);
    }

    #[test]
    fn shrink_bounds_evacuation_without_truncating_from_space() {
        let mut nursery = Nursery::new(DEFAULT_NURSERY_BYTES);
        for _ in 0..3 {
            collect_full(&mut nursery, DEFAULT_NURSERY_BYTES / 2, true);
        }
        let old = nursery.from_range();
        nursery.window.cursor = old.1;
        let last = HeapRef(old.1 - 8);
        unsafe { last.write_header(42) };
        nursery.prepare_collection(false);
        assert_eq!(old, nursery.from_range());
        assert!(nursery.contains(last));
        let mut copied = 0;
        let first = nursery.alloc_to(&mut copied, DEFAULT_NURSERY_BYTES, 8).unwrap();
        assert_eq!(nursery.alloc_to(&mut copied, 8, 8), None);
        assert!(!nursery.contains_in_to_space(HeapRef(first.0 + copied)));
        unsafe { first.write_header(last.read_header()) };
        nursery.flip(copied, true);
        assert_eq!(nursery.reserved_bytes(), DEFAULT_NURSERY_BYTES + old.1 - old.0);
        assert_eq!(nursery.used(), nursery.capacity());
        assert_eq!(nursery.alloc(8, 8), None);
        assert_eq!(unsafe { first.read_header() }, 42);
        assert_eq!(unsafe { last.read_header() }, 0xDEDE_DEDE_DEDE_DEDE);
    }

    #[test]
    fn mixed_copy_sizes_respect_alignment_and_leave_failed_reservations_unused() {
        let mut nursery = Nursery::new(4096);
        let mut copied = 0;
        let base = nursery.alloc_to(&mut copied, 3, 1).unwrap();
        assert_eq!(nursery.alloc_to(&mut copied, 8, 8), Some(HeapRef(base.0 + 8)));
        assert_eq!(nursery.alloc_to(&mut copied, 32, 64), Some(HeapRef(base.0 + 64)));
        assert_eq!(nursery.alloc_to(&mut copied, usize::MAX, 8), None);
        assert_eq!(nursery.alloc_to(&mut copied, 4001, 8), None);
        assert_eq!(nursery.alloc_to(&mut copied, 4000, 8), Some(HeapRef(base.0 + 96)));
        assert_eq!(copied, 4096);
    }

    #[test]
    fn fixed_budget_tenures_earlier_only_under_copy_pressure() {
        for capacity in [4096, DEFAULT_NURSERY_BYTES - 1, DEFAULT_NURSERY_BYTES * 2] {
            let mut nursery = Nursery::new(capacity);
            let initial = nursery.capacity();
            collect_full(&mut nursery, initial / 2, true);
            nursery.prepare_collection(true);
            assert_eq!(nursery.tenure_limit(), 7);
            nursery.window.cursor = nursery.window.limit;
            nursery.prepare_collection(true);
            assert_eq!(nursery.tenure_limit(), 1);
            nursery.flip(0, false);
            assert_eq!(nursery.capacity(), initial);
            nursery.window.cursor = nursery.window.limit;
            nursery.prepare_collection(true);
            assert_eq!(nursery.tenure_limit(), 7);
        }
    }

    #[test]
    fn failed_resize_preserves_evacuation_space_and_delays_retry() {
        let mut nursery = Nursery::new(DEFAULT_NURSERY_BYTES);
        nursery.prepare_to_space(usize::MAX);
        let mut copied = 0;
        let first = nursery.alloc_to(&mut copied, DEFAULT_NURSERY_BYTES, 8).unwrap();
        nursery.window.cursor = nursery.window.limit;
        nursery.flip(copied, false);
        assert!(nursery.contains(first));
        for _ in 0..RESIZE_BACKOFF {
            collect_full(&mut nursery, DEFAULT_NURSERY_BYTES / 2, true);
            assert_eq!(nursery.capacity(), DEFAULT_NURSERY_BYTES);
        }
        collect_full(&mut nursery, DEFAULT_NURSERY_BYTES / 2, true);
        assert!(nursery.capacity() > DEFAULT_NURSERY_BYTES);
    }
}
