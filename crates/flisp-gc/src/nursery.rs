use crate::object::HeapRef;
use flisp_ir::align_up;
use std::alloc::{Layout, alloc_zeroed, dealloc};

/// Copying semi-space bump-pointer nursery (Section 8).
pub struct Nursery {
    from_base: *mut u8,
    to_base: *mut u8,
    capacity: usize,
    cursor: usize,
    layout: Layout,
}

unsafe impl Send for Nursery {}

impl Nursery {
    pub fn new(capacity: usize) -> Self {
        let cap = align_up(capacity.max(4096), 4096);
        let layout = Layout::from_size_align(cap, 64).expect("valid nursery layout");
        let from_base = unsafe { alloc_zeroed(layout) };
        let to_base = unsafe { alloc_zeroed(layout) };
        assert!(!from_base.is_null() && !to_base.is_null(), "OOM allocating nursery");
        Self {
            from_base,
            to_base,
            capacity: cap,
            cursor: 0,
            layout,
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn used(&self) -> usize {
        self.cursor
    }

    #[inline]
    pub fn contains(&self, ptr: HeapRef) -> bool {
        let addr = ptr.0;
        let base = self.from_base as usize;
        addr >= base && addr < base + self.capacity
    }

    #[inline]
    pub fn from_range(&self) -> (usize, usize) {
        let base = self.from_base as usize;
        (base, base + self.capacity)
    }

    #[inline]
    pub fn contains_in_to_space(&self, ptr: HeapRef) -> bool {
        let addr = ptr.0;
        let base = self.to_base as usize;
        addr >= base && addr < base + self.capacity
    }

    /// O(1) bump-pointer allocation in `from` space (zeroes only the freshly allocated bytes in L1!).
    #[inline]
    pub fn alloc(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        let align = align.max(8);
        let base_addr = self.from_base as usize;
        let abs_aligned = align_up(base_addr.checked_add(self.cursor)?, align);
        let aligned = abs_aligned - base_addr;
        let end = aligned.checked_add(bytes)?;
        if end > self.capacity {
            return None;
        }
        let ptr = unsafe { self.from_base.add(aligned) };
        unsafe {
            std::ptr::write_bytes(ptr, 0, bytes);
        }
        self.cursor = end;
        Some(HeapRef(ptr as usize))
    }

    /// Allocate in `to` space during minor collection evacuation.
    /// Caller immediately overwrites all `bytes` via `copy_nonoverlapping`, so zeroing is unnecessary!
    #[inline]
    pub fn alloc_to(&mut self, to_cursor: &mut usize, bytes: usize, align: usize) -> Option<HeapRef> {
        let align = align.max(8);
        let base_addr = self.to_base as usize;
        let abs_aligned = align_up(base_addr.checked_add(*to_cursor)?, align);
        let aligned = abs_aligned - base_addr;
        let end = aligned.checked_add(bytes)?;
        if end > self.capacity {
            return None;
        }
        let ptr = unsafe { self.to_base.add(aligned) };
        *to_cursor = end;
        Some(HeapRef(ptr as usize))
    }

    /// Swap `from` and `to` semi-spaces after minor collection, optionally poisoning old `from` space.
    /// Avoids wiping multi-MB semi-spaces in release mode because `alloc()` zeroes exact newly allocated bytes!
    pub fn flip(&mut self, new_cursor: usize, poison: bool) {
        if poison {
            unsafe {
                std::ptr::write_bytes(self.from_base, 0xDE, self.cursor);
            }
        }
        std::mem::swap(&mut self.from_base, &mut self.to_base);
        self.cursor = new_cursor;
    }

    /// Prepare `to` space before evacuation (O(1) no-op: `alloc_to` copies full objects and `alloc` zeroes payloads).
    #[inline]
    pub fn prepare_to_space(&mut self) {}
}

impl Drop for Nursery {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.from_base, self.layout);
            dealloc(self.to_base, self.layout);
        }
    }
}
