use flisp_ir::align_up;
use std::alloc::{Layout, alloc_zeroed, dealloc};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct ScratchMark {
    offset: usize,
    depth: usize,
}

/// Scoped stack-disciplined arena for `with-scratch` pointer-free storage (Section 8).
/// Releases storage in O(1) on normal scope exit and exception unwinding.
pub struct ScratchArena {
    base: *mut u8,
    capacity: usize,
    cursor: usize,
    depth: usize,
    layout: Layout,
}

unsafe impl Send for ScratchArena {}

impl ScratchArena {
    pub fn new(capacity: usize) -> Self {
        let cap = align_up(capacity.max(64 * 1024), 4096);
        let layout = Layout::from_size_align(cap, 64).expect("scratch layout");
        let base = unsafe { alloc_zeroed(layout) };
        assert!(!base.is_null(), "OOM allocating scratch arena");
        Self {
            base,
            capacity: cap,
            cursor: 0,
            depth: 0,
            layout,
        }
    }

    pub fn enter_scope(&mut self) -> ScratchMark {
        let mark = ScratchMark {
            offset: self.cursor,
            depth: self.depth,
        };
        self.depth += 1;
        mark
    }

    pub fn exit_scope(&mut self, mark: ScratchMark) {
        debug_assert!(self.depth > mark.depth, "unbalanced scratch scope exit");
        self.cursor = mark.offset;
        self.depth = mark.depth;
    }

    pub fn active_depth(&self) -> usize {
        self.depth
    }

    pub fn used(&self) -> usize {
        self.cursor
    }

    pub fn alloc(&mut self, bytes: usize, align: usize) -> Result<*mut u8, &'static str> {
        if self.depth == 0 {
            return Err("scratch allocation outside active `with-scratch` scope");
        }
        let align = align.max(8);
        let base_addr = self.base as usize;
        let abs_aligned = align_up(
            base_addr
                .checked_add(self.cursor)
                .ok_or("scratch allocation address overflow")?,
            align,
        );
        let aligned = abs_aligned - base_addr;
        let end = aligned
            .checked_add(bytes)
            .ok_or("scratch allocation size overflow")?;
        if end > self.capacity {
            return Err("scratch arena exhausted");
        }
        let ptr = unsafe { self.base.add(aligned) };
        unsafe {
            std::ptr::write_bytes(ptr, 0, bytes);
        }
        self.cursor = end;
        Ok(ptr)
    }
}

impl Drop for ScratchArena {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.base, self.layout);
        }
    }
}
