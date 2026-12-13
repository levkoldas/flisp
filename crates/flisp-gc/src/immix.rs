use crate::object::HeapRef;
use flisp_ir::align_up;
use std::alloc::{Layout, alloc_zeroed, dealloc};

/// Blackburn & McKinley (PLDI 2008) Immix block & line geometry:
/// 32 KB blocks subdivided into 256 lines of 128 bytes each.
pub const IMMIX_BLOCK_SIZE: usize = 32 * 1024;
pub const IMMIX_LINE_SIZE: usize = 128;
pub const IMMIX_LINES_PER_BLOCK: usize = IMMIX_BLOCK_SIZE / IMMIX_LINE_SIZE;

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum BlockState {
    Free,
    Recyclable,
    Full,
    Evacuate,
}

/// One 32 KB Immix block with line-mark metadata stored OUTSIDE object fields.
pub struct ImmixBlock {
    base: *mut u8,
    layout: Layout,
    pub line_marks: [u8; IMMIX_LINES_PER_BLOCK],
    pub state: BlockState,
    pub alloc_cursor: usize,
    pub alloc_limit: usize,
    pub live_bytes: usize,
}

unsafe impl Send for ImmixBlock {}

impl ImmixBlock {
    pub fn new() -> Self {
        let layout = Layout::from_size_align(IMMIX_BLOCK_SIZE, IMMIX_LINE_SIZE).expect("immix layout");
        let base = unsafe { alloc_zeroed(layout) };
        assert!(!base.is_null(), "OOM allocating Immix block");
        Self {
            base,
            layout,
            line_marks: [0u8; IMMIX_LINES_PER_BLOCK],
            state: BlockState::Free,
            alloc_cursor: 0,
            alloc_limit: IMMIX_BLOCK_SIZE,
            live_bytes: 0,
        }
    }

    #[inline]
    pub fn base_addr(&self) -> usize {
        self.base as usize
    }

    #[inline]
    pub fn contains(&self, ptr: HeapRef) -> bool {
        let addr = ptr.0;
        let base = self.base as usize;
        addr >= base && addr < base + IMMIX_BLOCK_SIZE
    }

    /// Find the next contiguous unmarked line hole starting from `start_line`.
    /// Because `mark_object` marks every line spanned by each live object's exact byte extent,
    /// any unmarked line is guaranteed completely free without needing an extra conservative guard line.
    fn find_next_hole(&mut self, start_line: usize) -> bool {
        let mut line = start_line;
        while line < IMMIX_LINES_PER_BLOCK && self.line_marks[line] != 0 {
            line += 1;
        }
        if line >= IMMIX_LINES_PER_BLOCK {
            self.alloc_cursor = IMMIX_BLOCK_SIZE;
            self.alloc_limit = IMMIX_BLOCK_SIZE;
            self.state = BlockState::Full;
            return false;
        }
        let hole_start = line;
        while line < IMMIX_LINES_PER_BLOCK && self.line_marks[line] == 0 {
            line += 1;
        }
        self.alloc_cursor = hole_start * IMMIX_LINE_SIZE;
        self.alloc_limit = line * IMMIX_LINE_SIZE;
        true
    }

    /// Try to bump-allocate inside the current hole without advancing/discarding subsequent holes.
    #[inline]
    pub fn alloc_in_current_hole(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        let base = self.base as usize;
        let align = align.max(8);
        let aligned = align_up(base + self.alloc_cursor, align) - base;
        if aligned + bytes <= self.alloc_limit {
            let ptr = unsafe { self.base.add(aligned) };
            unsafe {
                std::ptr::write_bytes(ptr, 0, bytes);
            }
            self.alloc_cursor = aligned + bytes;
            self.live_bytes += bytes;
            if self.state == BlockState::Free {
                self.state = BlockState::Recyclable;
            }
            Some(HeapRef(ptr as usize))
        } else {
            None
        }
    }

    /// Hole-bump allocation inside this block.
    pub fn alloc(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        loop {
            if let Some(ptr) = self.alloc_in_current_hole(bytes, align) {
                return Some(ptr);
            }
            let next_line = self.alloc_limit / IMMIX_LINE_SIZE;
            if !self.find_next_hole(next_line) {
                return None;
            }
        }
    }

    /// Mark all lines spanned by an object `[ptr, ptr + bytes)` during major GC.
    #[inline]
    pub fn mark_object(&mut self, ptr: HeapRef, bytes: usize) {
        let off = ptr.0 - (self.base as usize);
        let first_line = off / IMMIX_LINE_SIZE;
        let last_line = ((off + bytes.saturating_sub(1)) / IMMIX_LINE_SIZE).min(IMMIX_LINES_PER_BLOCK - 1);
        for l in first_line..=last_line {
            self.line_marks[l] = 1;
        }
        self.live_bytes += bytes;
    }

    pub fn clear_marks(&mut self) {
        self.line_marks.fill(0);
        self.live_bytes = 0;
    }

    /// Count number of marked lines and distinct holes after mark phase.
    pub fn analyze_fragmentation(&self) -> (usize, usize) {
        let mut marked_lines = 0usize;
        let mut holes = 0usize;
        let mut in_hole = false;
        for &m in &self.line_marks {
            if m != 0 {
                marked_lines += 1;
                in_hole = false;
            } else if !in_hole {
                holes += 1;
                in_hole = true;
            }
        }
        (marked_lines, holes)
    }

    pub fn reset_for_recycle(&mut self) {
        self.alloc_cursor = 0;
        self.alloc_limit = 0;
        if !self.find_next_hole(0) {
            self.state = BlockState::Full;
        } else if self.live_bytes == 0 {
            self.state = BlockState::Free;
        } else {
            self.state = BlockState::Recyclable;
        }
    }
}

impl Drop for ImmixBlock {
    fn drop(&mut self) {
        unsafe {
            dealloc(self.base, self.layout);
        }
    }
}

/// Mature space managed via Immix blocks, line marking, hole recycling, and opportunistic evacuation.
pub struct ImmixSpace {
    pub blocks: Vec<ImmixBlock>,
    /// Sorted `(base_addr, block_idx)` table for O(log B) `find_block` lookups during Major GC!
    block_index: Vec<(usize, usize)>,
    /// Active hole-bump allocation block.
    active_block: Option<usize>,
    /// Blackburn & McKinley (PLDI 2008) demand-driven overflow allocator: allocates medium
    /// objects (> 1 line) into pristine empty blocks instead of discarding recyclable holes.
    overflow_block: Option<usize>,
    /// Cached target block cursor for O(1) amortized evacuation during opportunistic compaction.
    evac_target_block: Option<usize>,
    /// O(1) queues of recyclable and free block indices (eliminating O(B) scans on block exhaustion).
    recyclable_queue: Vec<usize>,
    free_queue: Vec<usize>,
    /// Incremental live byte count across all Immix blocks for O(1) `live_bytes()`.
    total_live_bytes: usize,
}

impl Default for ImmixSpace {
    fn default() -> Self {
        Self::new()
    }
}

impl ImmixSpace {
    pub fn new() -> Self {
        Self {
            blocks: Vec::new(),
            block_index: Vec::new(),
            active_block: None,
            overflow_block: None,
            evac_target_block: None,
            recyclable_queue: Vec::new(),
            free_queue: Vec::new(),
            total_live_bytes: 0,
        }
    }

    fn rebuild_block_queues(&mut self) {
        self.overflow_block = None;
        self.recyclable_queue.clear();
        self.free_queue.clear();
        for (idx, b) in self.blocks.iter().enumerate() {
            if Some(idx) == self.active_block {
                continue;
            }
            match b.state {
                BlockState::Recyclable => self.recyclable_queue.push(idx),
                BlockState::Free => self.free_queue.push(idx),
                BlockState::Full | BlockState::Evacuate => {}
            }
        }
    }

    fn register_block(&mut self, blk: ImmixBlock) -> usize {
        let base = blk.base_addr();
        let idx = self.blocks.len();
        self.blocks.push(blk);
        let pos = self.block_index.partition_point(|&(b, _)| b < base);
        self.block_index.insert(pos, (base, idx));
        idx
    }

    fn alloc_overflow(&mut self, bytes: usize, align: usize) -> HeapRef {
        if let Some(idx) = self.overflow_block {
            if self.blocks[idx].state != BlockState::Evacuate {
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        while let Some(idx) = self.free_queue.pop() {
            if self.blocks[idx].state == BlockState::Free {
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.overflow_block = Some(idx);
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        let mut blk = ImmixBlock::new();
        let ptr = blk.alloc(bytes, align).expect("object fits in fresh overflow Immix block");
        let idx = self.register_block(blk);
        self.overflow_block = Some(idx);
        self.total_live_bytes += bytes;
        ptr
    }

    pub fn alloc(&mut self, bytes: usize, align: usize) -> HeapRef {
        let is_medium = bytes > IMMIX_LINE_SIZE;
        if let Some(idx) = self.active_block {
            if self.blocks[idx].state != BlockState::Evacuate {
                if is_medium && self.blocks[idx].state == BlockState::Recyclable {
                    // Demand-driven overflow allocation: try the current hole first, then route to
                    // the overflow block without destroying remaining smaller holes in `active_block`.
                    if let Some(ptr) = self.blocks[idx].alloc_in_current_hole(bytes, align) {
                        self.total_live_bytes += bytes;
                        return ptr;
                    }
                    return self.alloc_overflow(bytes, align);
                }
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        if is_medium {
            return self.alloc_overflow(bytes, align);
        }
        // O(1) amortized acquisition: prefer recyclable blocks before fresh free blocks.
        while let Some(idx) = self.recyclable_queue.pop() {
            if self.blocks[idx].state == BlockState::Recyclable {
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.active_block = Some(idx);
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        while let Some(idx) = self.free_queue.pop() {
            if self.blocks[idx].state == BlockState::Free {
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.active_block = Some(idx);
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        // Allocate a fresh 32 KB block
        let mut blk = ImmixBlock::new();
        let ptr = blk.alloc(bytes, align).expect("object fits in fresh Immix block");
        let idx = self.register_block(blk);
        self.active_block = Some(idx);
        self.total_live_bytes += bytes;
        ptr
    }

    /// Allocate specifically into a non-evacuating target block during opportunistic compaction (O(1) amortized).
    pub fn alloc_evac_target(&mut self, bytes: usize, align: usize) -> HeapRef {
        if let Some(idx) = self.evac_target_block {
            if idx < self.blocks.len()
                && matches!(self.blocks[idx].state, BlockState::Free | BlockState::Recyclable)
            {
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        // Prefer free blocks for dense evacuation packing, then recyclable blocks.
        while let Some(idx) = self.free_queue.pop() {
            if self.blocks[idx].state == BlockState::Free {
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.evac_target_block = Some(idx);
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        while let Some(idx) = self.recyclable_queue.pop() {
            if self.blocks[idx].state == BlockState::Recyclable {
                if let Some(ptr) = self.blocks[idx].alloc(bytes, align) {
                    self.evac_target_block = Some(idx);
                    self.total_live_bytes += bytes;
                    return ptr;
                }
            }
        }
        let mut blk = ImmixBlock::new();
        let ptr = blk.alloc(bytes, align).expect("evac object fits in fresh block");
        let idx = self.register_block(blk);
        self.evac_target_block = Some(idx);
        self.total_live_bytes += bytes;
        ptr
    }

    #[inline]
    pub fn mark_object(&mut self, bidx: usize, obj: HeapRef, bytes: usize) {
        self.blocks[bidx].mark_object(obj, bytes);
        self.total_live_bytes += bytes;
    }

    /// O(log B) binary search for the Immix block containing `ptr`.
    #[inline]
    pub fn find_block(&self, ptr: HeapRef) -> Option<usize> {
        let pos = self.block_index.partition_point(|&(base, _)| base <= ptr.0);
        if pos == 0 {
            return None;
        }
        let (base, idx) = self.block_index[pos - 1];
        if ptr.0 < base + IMMIX_BLOCK_SIZE {
            Some(idx)
        } else {
            None
        }
    }

    pub fn contains(&self, ptr: HeapRef) -> bool {
        self.find_block(ptr).is_some()
    }

    pub fn clear_marks(&mut self) {
        for b in &mut self.blocks {
            b.clear_marks();
        }
        self.total_live_bytes = 0;
    }

    /// Select fragmented blocks as opportunistic evacuation candidates (Immix heuristic).
    pub fn select_evacuation_candidates(&mut self) -> usize {
        let mut evac_count = 0usize;
        self.evac_target_block = None;
        for b in &mut self.blocks {
            let (marked_lines, holes) = b.analyze_fragmentation();
            if marked_lines == 0 {
                self.total_live_bytes = self.total_live_bytes.saturating_sub(b.live_bytes);
                b.state = BlockState::Free;
                b.alloc_cursor = 0;
                b.alloc_limit = IMMIX_BLOCK_SIZE;
                b.live_bytes = 0;
            } else if holes >= 4 && marked_lines < (IMMIX_LINES_PER_BLOCK * 3) / 4 {
                // Fragmented block with sparse live data -> evacuate!
                b.state = BlockState::Evacuate;
                evac_count += 1;
            } else {
                b.reset_for_recycle();
            }
        }
        // Ensure active_block isn't pointing at an evacuating or full block
        if let Some(idx) = self.active_block {
            if idx >= self.blocks.len()
                || matches!(self.blocks[idx].state, BlockState::Evacuate | BlockState::Full)
            {
                self.active_block = None;
            }
        }
        self.rebuild_block_queues();
        evac_count
    }

    /// Reclaim evacuated & completely empty blocks after opportunistic evacuation completes.
    pub fn finish_evacuation(&mut self, poison: bool) {
        self.evac_target_block = None;
        for b in &mut self.blocks {
            if b.state == BlockState::Evacuate {
                self.total_live_bytes = self.total_live_bytes.saturating_sub(b.live_bytes);
                if poison {
                    unsafe {
                        std::ptr::write_bytes(b.base, 0xDF, IMMIX_BLOCK_SIZE);
                    }
                }
                b.clear_marks();
                b.state = BlockState::Free;
                b.alloc_cursor = 0;
                b.alloc_limit = IMMIX_BLOCK_SIZE;
            }
        }
        self.rebuild_block_queues();
    }

    /// Return excess empty Immix blocks to the OS, keeping up to `keep_free`
    /// blocks ready for immediate reuse.
    pub fn reclaim_excess_free_blocks(&mut self, keep_free: usize) {
        let mut free_seen = 0usize;
        let old_len = self.blocks.len();
        self.blocks.retain(|b| {
            if b.state == BlockState::Free && b.live_bytes == 0 {
                free_seen += 1;
                free_seen <= keep_free
            } else {
                true
            }
        });
        if self.blocks.len() != old_len {
            self.active_block = None;
            self.evac_target_block = None;
            self.block_index.clear();
            for (idx, b) in self.blocks.iter().enumerate() {
                self.block_index.push((b.base_addr(), idx));
            }
            self.block_index.sort_unstable_by_key(|&(base, _)| base);
            self.rebuild_block_queues();
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.blocks.len() * IMMIX_BLOCK_SIZE
    }

    #[inline]
    pub fn live_bytes(&self) -> usize {
        self.total_live_bytes
    }

    pub fn fragmentation_ratio(&self) -> f64 {
        let total = self.total_bytes();
        if total == 0 {
            return 0.0;
        }
        1.0 - (self.live_bytes() as f64 / total as f64)
    }
}
