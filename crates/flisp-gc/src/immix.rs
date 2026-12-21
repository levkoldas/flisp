use crate::object::HeapRef;
use flisp_ir::checked_align_up;
use std::alloc::{Layout, alloc, dealloc};

/// Blackburn & McKinley (PLDI 2008) Immix block & line geometry:
/// 32 KB blocks subdivided into 256 lines of 128 bytes each.
pub const IMMIX_BLOCK_SIZE: usize = 32 * 1024;
pub const IMMIX_LINE_SIZE: usize = 128;
pub const IMMIX_LINES_PER_BLOCK: usize = IMMIX_BLOCK_SIZE / IMMIX_LINE_SIZE;

const MARK_GRANULE: usize = 8;
const MARK_WORD_BYTES: usize = MARK_GRANULE * u64::BITS as usize;
const LINE_WORD: usize = u64::BITS as usize;
const LINE_WORDS: usize = IMMIX_LINES_PER_BLOCK / LINE_WORD;
const _: () = assert!(IMMIX_LINES_PER_BLOCK.is_multiple_of(LINE_WORD));

#[inline]
fn free_mask(lines: &[u8; LINE_WORD]) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        use std::arch::x86_64::{_mm_cmpeq_epi8, _mm_loadu_si128, _mm_movemask_epi8, _mm_setzero_si128};
        lines.as_chunks::<16>().0.iter().enumerate().fold(0, |mask, (i, chunk)| {
            let free = unsafe {
                let bytes = _mm_loadu_si128(chunk.as_ptr().cast());
                _mm_movemask_epi8(_mm_cmpeq_epi8(bytes, _mm_setzero_si128()))
            };
            mask | ((free as u64) << (16 * i))
        })
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
    {
        lines.iter().enumerate().fold(0, |mask, (i, &mark)| mask | (u64::from(mark == 0) << i))
    }
}

fn fragmentation(words: &[u64; LINE_WORDS]) -> (usize, usize) {
    let mut marked = 0;
    let mut holes = 0;
    let mut previous_free = 0;
    for &free in words {
        marked += free.count_zeros();
        holes += (free & !((free << 1) | previous_free)).count_ones();
        previous_free = free >> (LINE_WORD - 1);
    }
    (marked as usize, holes as usize)
}

#[derive(Clone)]
pub(crate) struct MarkBitmap([u64; IMMIX_BLOCK_SIZE / MARK_WORD_BYTES]);

impl MarkBitmap {
    pub(crate) const EMPTY: Self = Self([0; IMMIX_BLOCK_SIZE / MARK_WORD_BYTES]);

    #[inline]
    pub(crate) fn insert(&mut self, offset: usize) -> bool {
        debug_assert!(offset.is_multiple_of(MARK_GRANULE));
        let bit = 1 << (offset / MARK_GRANULE % u64::BITS as usize);
        let word = &mut self.0[offset / MARK_WORD_BYTES];
        if *word & bit != 0 {
            return false;
        }
        *word |= bit;
        true
    }

    #[inline]
    pub(crate) fn insert_run(&mut self, mut offset: usize, bytes: usize, count: usize) -> (usize, usize) {
        const BITS: usize = u64::BITS as usize;
        const MASKS: [u64; BITS] = {
            let mut masks = [0; BITS];
            let mut step = 1;
            while step <= BITS {
                let mut bit = 0;
                while bit < BITS {
                    masks[step - 1] |= 1 << bit;
                    bit += step;
                }
                step += 1;
            }
            masks
        };
        debug_assert!(count > 0 && bytes > 0 && bytes.is_multiple_of(MARK_GRANULE));
        debug_assert!(offset.is_multiple_of(MARK_GRANULE));
        let last = offset + (count - 1) * bytes;
        if bytes <= MASKS.len() * MARK_GRANULE && last < IMMIX_BLOCK_SIZE {
            let step = bytes / MARK_GRANULE;
            let pattern = MASKS[step - 1];
            let start = offset / MARK_GRANULE;
            let end = last / MARK_GRANULE;
            let mut shift = start % BITS;
            for i in start / BITS..=end / BITS {
                let mut mask = pattern << shift;
                shift = step - 1 - mask.leading_zeros() as usize;
                if i == end / BITS {
                    mask &= u64::MAX >> (BITS - 1 - end % BITS);
                }
                let word = &mut self.0[i];
                let overlap = *word & mask;
                if overlap != 0 {
                    let alias = overlap.trailing_zeros() as usize;
                    let prefix = mask & ((1 << alias) - 1);
                    if prefix != 0 {
                        *word |= prefix;
                    }
                    let fresh = mask & !(prefix | overlap);
                    let next = if fresh == 0 { BITS + shift } else { fresh.trailing_zeros() as usize };
                    let marked = (i * BITS + alias - start) / step;
                    let consumed = ((i * BITS + next - start) / step).min(count);
                    return (marked, consumed);
                }
                *word |= mask;
            }
            return (count, count);
        }
        let mut marked = 0;
        while marked < count && offset < IMMIX_BLOCK_SIZE && self.insert(offset) {
            marked += 1;
            offset += bytes;
        }
        let alias = marked < count && offset < IMMIX_BLOCK_SIZE;
        (marked, marked + usize::from(alias))
    }

    pub(crate) fn contains(&self, offset: usize) -> bool {
        offset.is_multiple_of(MARK_GRANULE)
            && self.0[offset / MARK_WORD_BYTES] & (1 << (offset / MARK_GRANULE % u64::BITS as usize)) != 0
    }

    pub(crate) fn objects(&self, base: usize) -> impl Iterator<Item = HeapRef> + '_ {
        self.0.iter().enumerate().flat_map(move |(i, &word)| {
            let start = base + i * MARK_WORD_BYTES;
            let mut bits = word;
            std::iter::from_fn(move || {
                if bits == 0 {
                    return None;
                }
                let bit = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                Some(HeapRef(start + bit * MARK_GRANULE))
            })
        })
    }
}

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
        let base = unsafe { alloc(layout) };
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
    fn find_next_hole(start_line: usize, mut words: impl Iterator<Item = u64>) -> Option<(usize, usize)> {
        let mut base = start_line / LINE_WORD * LINE_WORD;
        let mut free = words.nth(start_line / LINE_WORD)? & (u64::MAX << (start_line % LINE_WORD));
        while free == 0 {
            free = words.next()?;
            base += LINE_WORD;
        }
        let first = free.trailing_zeros() as usize;
        let mut end = base + first + (free >> first).trailing_ones() as usize;
        if end == base + LINE_WORD {
            for word in words {
                end += word.trailing_ones() as usize;
                if word != u64::MAX {
                    break;
                }
            }
        }
        Some((base + first, end))
    }

    fn set_hole(&mut self, hole: Option<(usize, usize)>) -> bool {
        if let Some((first, end)) = hole {
            self.alloc_cursor = first * IMMIX_LINE_SIZE;
            self.alloc_limit = end * IMMIX_LINE_SIZE;
            true
        } else {
            self.alloc_cursor = IMMIX_BLOCK_SIZE;
            self.alloc_limit = IMMIX_BLOCK_SIZE;
            self.state = BlockState::Full;
            false
        }
    }

    fn next_hole(&self, start: usize) -> Option<(usize, usize)> {
        Self::find_next_hole(start, self.line_marks.as_chunks::<LINE_WORD>().0.iter().map(free_mask))
    }

    /// Try to bump-allocate inside the current hole without advancing/discarding subsequent holes.
    #[inline]
    fn alloc_in_current_hole(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        let base = self.base as usize;
        let align = align.max(8);
        let aligned = checked_align_up(base + self.alloc_cursor, align)?.checked_sub(base)?;
        if bytes <= self.alloc_limit.checked_sub(aligned)? {
            let ptr = unsafe { self.base.add(aligned) };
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
    fn alloc(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        self.alloc_in_current_hole(bytes, align).or_else(|| self.alloc_next_hole(bytes, align))
    }

    fn alloc_next_hole(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        while self.set_hole(self.next_hole(self.alloc_limit / IMMIX_LINE_SIZE)) {
            if let Some(ptr) = self.alloc_in_current_hole(bytes, align) {
                return Some(ptr);
            }
        }
        None
    }

    /// Mark all lines spanned by an object `[ptr, ptr + bytes)` during major GC.
    #[inline]
    pub fn mark_object(&mut self, ptr: HeapRef, bytes: usize) {
        let off = ptr.0.checked_sub(self.base_addr()).expect("object precedes Immix block");
        assert!(bytes != 0 && off < IMMIX_BLOCK_SIZE && bytes <= IMMIX_BLOCK_SIZE - off);
        let first_line = off / IMMIX_LINE_SIZE;
        let last_line = (off + bytes - 1) / IMMIX_LINE_SIZE;
        if bytes <= IMMIX_LINE_SIZE {
            self.line_marks[first_line] = 1;
            self.line_marks[last_line] = 1;
        } else {
            self.line_marks[first_line..=last_line].fill(1);
        }
        self.live_bytes += bytes;
    }

    pub fn clear_marks(&mut self) {
        self.line_marks.fill(0);
        self.live_bytes = 0;
    }

    fn free_words(&self) -> [u64; LINE_WORDS] {
        let chunks = self.line_marks.as_chunks::<LINE_WORD>().0;
        std::array::from_fn(|i| free_mask(&chunks[i]))
    }

    /// Count number of marked lines and distinct holes after mark phase.
    pub fn analyze_fragmentation(&self) -> (usize, usize) {
        fragmentation(&self.free_words())
    }

    pub fn reset_for_recycle(&mut self) {
        if self.set_hole(self.next_hole(0)) {
            self.state = if self.live_bytes == 0 { BlockState::Free } else { BlockState::Recyclable };
        }
    }

    fn release_evacuated(&mut self, poison: bool, live: &mut usize) {
        if self.state == BlockState::Evacuate {
            *live = live.saturating_sub(self.live_bytes);
            if poison {
                unsafe { std::ptr::write_bytes(self.base, 0xDF, IMMIX_BLOCK_SIZE) };
            }
            self.clear_marks();
            self.classify();
        }
    }

    fn classify(&mut self) {
        if self.live_bytes == 0 {
            self.state = BlockState::Free;
            self.alloc_cursor = 0;
            self.alloc_limit = IMMIX_BLOCK_SIZE;
        } else if self.live_bytes > IMMIX_BLOCK_SIZE - IMMIX_LINE_SIZE {
            self.set_hole(None);
        } else if self.live_bytes >= IMMIX_BLOCK_SIZE * 3 / 4 {
            self.reset_for_recycle();
        } else {
            let words = self.free_words();
            let (marked, holes) = fragmentation(&words);
            if holes >= 4 && marked < IMMIX_LINES_PER_BLOCK * 3 / 4 {
                self.state = BlockState::Evacuate;
            } else if self.set_hole(Self::find_next_hole(0, words.into_iter())) {
                self.state = BlockState::Recyclable;
            }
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

    fn rebuild_block_queues(&mut self, mut update: impl FnMut(&mut ImmixBlock)) {
        self.overflow_block = None;
        self.evac_target_block = None;
        self.recyclable_queue.clear();
        self.free_queue.clear();
        let active = self.active_block.take();
        for (idx, b) in self.blocks.iter_mut().enumerate() {
            update(b);
            match b.state {
                BlockState::Full | BlockState::Evacuate => {}
                _ if Some(idx) == active => self.active_block = active,
                BlockState::Recyclable => self.recyclable_queue.push(idx),
                BlockState::Free => self.free_queue.push(idx),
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

    #[inline]
    pub(crate) fn try_alloc_active(&mut self, bytes: usize, align: usize) -> Option<HeapRef> {
        let ptr = self.blocks[self.active_block?].alloc_in_current_hole(bytes, align)?;
        self.total_live_bytes += bytes;
        Some(ptr)
    }

    #[inline]
    pub(crate) fn alloc(&mut self, bytes: usize, align: usize) -> HeapRef {
        self.try_alloc_active(bytes, align).unwrap_or_else(|| self.alloc_slow(bytes, align))
    }

    fn alloc_slow(&mut self, bytes: usize, align: usize) -> HeapRef {
        if bytes > IMMIX_LINE_SIZE {
            return self.alloc_overflow(bytes, align);
        }
        if let Some(idx) = self.active_block
            && let Some(ptr) = self.blocks[idx].alloc_next_hole(bytes, align)
        {
            self.total_live_bytes += bytes;
            return ptr;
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
        assert!((1..=IMMIX_BLOCK_SIZE).contains(&bytes) && align.max(8).is_power_of_two());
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
        self.rebuild_block_queues(|b| {
            b.classify();
            evac_count += usize::from(b.state == BlockState::Evacuate);
        });
        evac_count
    }

    /// Reclaim evacuated & completely empty blocks after opportunistic evacuation completes.
    pub fn finish_evacuation(&mut self, poison: bool) {
        let mut live = self.total_live_bytes;
        self.rebuild_block_queues(|b| b.release_evacuated(poison, &mut live));
        self.total_live_bytes = live;
    }

    pub(crate) fn finish_major(&mut self, evacuated: usize, poison: bool, keep_free: usize) {
        let active_free = self.active_block.is_some_and(|idx| self.blocks[idx].state == BlockState::Free);
        if evacuated + self.free_queue.len() + usize::from(active_free) > keep_free {
            self.trim_blocks(keep_free, (evacuated != 0).then_some(poison));
        } else if evacuated != 0 {
            self.finish_evacuation(poison);
        }
    }

    /// Return excess empty Immix blocks to the OS, keeping up to `keep_free`
    /// blocks ready for immediate reuse.
    pub fn reclaim_excess_free_blocks(&mut self, keep_free: usize) {
        self.trim_blocks(keep_free, None);
    }

    fn trim_blocks(&mut self, keep_free: usize, evacuation: Option<bool>) {
        let mut free_seen = 0usize;
        let old_len = self.blocks.len();
        self.blocks.retain_mut(|b| {
            if let Some(poison) = evacuation {
                b.release_evacuated(poison, &mut self.total_live_bytes);
            }
            if b.state == BlockState::Free && b.live_bytes == 0 {
                free_seen += 1;
                free_seen <= keep_free
            } else {
                true
            }
        });
        if self.blocks.len() != old_len {
            self.active_block = None;
            let mut index = std::mem::take(&mut self.block_index);
            index.clear();
            self.rebuild_block_queues(|b| index.push((b.base_addr(), index.len())));
            index.sort_unstable_by_key(|&(base, _)| base);
            self.block_index = index;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_marks_stop_at_aliases_and_block_edges_without_marking_interior_words() {
        for stride in (1..=9).chain([23, 24, 63, 64, 65]) {
            let bytes = stride * MARK_GRANULE;
            let offsets = (0..MARK_WORD_BYTES).chain(IMMIX_BLOCK_SIZE - 2 * MARK_WORD_BYTES..IMMIX_BLOCK_SIZE);
            for start in offsets.step_by(MARK_GRANULE) {
                for count in [1, 2, 7, 15, 16, 257] {
                    for alias in [0, count / 2, count - 1, count] {
                        let mut actual = MarkBitmap::EMPTY;
                        if alias < count && start + alias * bytes < IMMIX_BLOCK_SIZE {
                            actual.insert(start + alias * bytes);
                        }
                        if stride > 1 && start + MARK_GRANULE < IMMIX_BLOCK_SIZE {
                            actual.insert(start + MARK_GRANULE);
                        }
                        let mut expected = actual.clone();
                        let n = (0..count).take_while(|i| {
                            let off = start + i * bytes;
                            off < IMMIX_BLOCK_SIZE && expected.insert(off)
                        }).count();
                        let (marked, consumed) = actual.insert_run(start, bytes, count);
                        assert_eq!(marked, n);
                        assert_eq!(consumed, n + usize::from(n < count && start + n * bytes < IMMIX_BLOCK_SIZE));
                        assert!(actual.objects(0).eq(expected.objects(0)));
                    }
                }
            }
        }
    }

    #[test]
    fn every_contiguous_hole_reserves_exactly_its_unmarked_lines() {
        let mut block = ImmixBlock::new();
        let base = block.base_addr();
        for first in 0..IMMIX_LINES_PER_BLOCK {
            for end in first + 1..=IMMIX_LINES_PER_BLOCK {
                block.line_marks.fill(0x80);
                block.line_marks[first..end].fill(0);
                let lines = end - first;
                block.live_bytes = IMMIX_BLOCK_SIZE - lines * IMMIX_LINE_SIZE;
                assert_eq!(block.analyze_fragmentation(), (IMMIX_LINES_PER_BLOCK - lines, 1));
                block.reset_for_recycle();
                let expected = HeapRef(base + first * IMMIX_LINE_SIZE);
                assert_eq!(block.alloc(lines * IMMIX_LINE_SIZE, 8), Some(expected));
                assert_eq!(block.alloc(8, 8), None);
            }
        }
    }

    #[test]
    fn straddling_objects_leave_disjoint_holes_across_line_words() {
        let mut block = ImmixBlock::new();
        let base = block.base_addr();
        let line = IMMIX_LINE_SIZE;
        block.mark_object(HeapRef(base + 16 * line - 8), 16);
        block.mark_object(HeapRef(base + 64 * line - 8), 16);
        block.mark_object(HeapRef(base + 127 * line + 8), 65 * line);
        block.mark_object(HeapRef(base + IMMIX_BLOCK_SIZE - 8), 8);
        assert_eq!(block.analyze_fragmentation(), (71, 4));
        block.reset_for_recycle();
        for (first, end) in [(0, 15), (17, 63), (65, 127), (193, 255)] {
            assert_eq!(block.alloc((end - first) * line, 8), Some(HeapRef(base + first * line)));
        }
        assert_eq!(block.alloc(8, 8), None);
    }

    #[test]
    fn evacuation_respects_exact_line_density_even_for_partial_objects() {
        let mut space = ImmixSpace::new();
        let base = space.alloc(IMMIX_BLOCK_SIZE, 8).0;
        let line = IMMIX_LINE_SIZE;
        for last in [47, 48] {
            space.clear_marks();
            for (word, lines) in [48, 48, 48, last].into_iter().enumerate() {
                space.mark_object(0, HeapRef(base + word * 64 * line), lines * line - 8);
            }
            assert_eq!(space.select_evacuation_candidates(), usize::from(last == 47));
        }
        for word in 0..4 {
            for offset in 48..64 {
                assert_eq!(space.alloc(line, 8), HeapRef(base + (word * 64 + offset) * line));
            }
        }
    }

    #[test]
    fn evacuation_counts_the_free_active_block_and_reindexes_surviving_targets() {
        let mut space = ImmixSpace::new();
        let active = space.alloc(8, 8);
        let source = space.alloc(IMMIX_BLOCK_SIZE, 8);
        let target = space.alloc(IMMIX_BLOCK_SIZE, 8);
        space.clear_marks();
        for i in 0..4 {
            space.mark_object(1, HeapRef(source.0 + 2 * i * IMMIX_LINE_SIZE), IMMIX_LINE_SIZE);
        }
        let evacuated = space.select_evacuation_candidates();
        assert_eq!(evacuated, 1);
        for i in 0..4 {
            assert_eq!(space.alloc_evac_target(IMMIX_LINE_SIZE, 8), HeapRef(target.0 + i * IMMIX_LINE_SIZE));
        }
        space.finish_major(evacuated, true, 1);
        assert_eq!(space.find_block(source), None);
        assert_eq!(space.find_block(target), Some(1));
        assert_eq!(space.live_bytes(), 4 * IMMIX_LINE_SIZE);
        assert_eq!(space.alloc(IMMIX_LINE_SIZE, 8), HeapRef(target.0 + 4 * IMMIX_LINE_SIZE));
        assert_eq!(space.alloc(IMMIX_BLOCK_SIZE, 8), active);
        assert_eq!(space.live_bytes(), IMMIX_BLOCK_SIZE + 5 * IMMIX_LINE_SIZE);
    }
}
