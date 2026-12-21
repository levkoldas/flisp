use flisp_common::OriginId;
use flisp_ir::DescId;
use std::collections::HashMap;

#[derive(Clone, Debug, Default)]
pub struct PauseSummary {
    pub count: usize,
    pub p50_ns: u64,
    pub p95_ns: u64,
    pub p99_ns: u64,
    pub max_ns: u64,
    pub total_ns: u64,
}

impl PauseSummary {
    pub fn from_samples(samples: &[u64]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let mut s = samples.to_vec();
        s.sort_unstable();
        let total_ns: u64 = s.iter().copied().sum();
        let pct = |p: f64| -> u64 {
            let idx = ((s.len() as f64 - 1.0) * p).round() as usize;
            s[idx.min(s.len() - 1)]
        };
        Self {
            count: s.len(),
            p50_ns: pct(0.50),
            p95_ns: pct(0.95),
            p99_ns: pct(0.99),
            max_ns: *s.last().unwrap(),
            total_ns,
        }
    }
}

/// Maximum number of recent GC pause samples retained per ring buffer.
pub const MAX_PAUSE_SAMPLES: usize = 4096;

/// Detailed GC & allocation profiling telemetry (Section 8 & Section 10).
#[derive(Clone, Debug, Default)]
pub struct GcStats {
    pub total_allocs: u64,
    pub total_alloc_bytes: u64,
    pub minor_collections: u64,
    pub major_collections: u64,
    pub minor_survived_bytes: u64,
    pub promoted_bytes: u64,
    pub current_live_bytes: usize,
    pub peak_live_bytes: usize,
    pub write_barrier_hits: u64,
    pub remembered_buffer_slots: u64,
    pub pretenured_bytes: u64,
    pub minor_pauses_ns: Vec<u64>,
    pub major_pauses_ns: Vec<u64>,
    minor_pause_cursor: usize,
    major_pause_cursor: usize,
    /// O(1) flat table indexed by `DescId.0`: `(alloc_count, alloc_bytes)`.
    pub by_type: Vec<(u64, u64)>,
    /// Managed allocation counts and bytes, grouped by both source token and descriptor.
    pub by_origin_and_type: HashMap<(OriginId, DescId), (u64, u64)>,
}

impl GcStats {
    pub fn start_window(&mut self) {
        self.minor_pauses_ns.clear();
        self.major_pauses_ns.clear();
        self.by_type.fill((0, 0));
        self.by_origin_and_type.clear();
        *self = Self {
            current_live_bytes: self.current_live_bytes,
            peak_live_bytes: self.current_live_bytes,
            minor_pauses_ns: std::mem::take(&mut self.minor_pauses_ns),
            major_pauses_ns: std::mem::take(&mut self.major_pauses_ns),
            by_type: std::mem::take(&mut self.by_type),
            by_origin_and_type: std::mem::take(&mut self.by_origin_and_type),
            ..Self::default()
        };
    }

    #[inline]
    pub fn record_minor_pause(&mut self, ns: u64) {
        if self.minor_pauses_ns.len() < MAX_PAUSE_SAMPLES {
            self.minor_pauses_ns.push(ns);
        } else {
            self.minor_pauses_ns[self.minor_pause_cursor] = ns;
            self.minor_pause_cursor = (self.minor_pause_cursor + 1) % MAX_PAUSE_SAMPLES;
        }
    }

    #[inline]
    pub fn record_major_pause(&mut self, ns: u64) {
        if self.major_pauses_ns.len() < MAX_PAUSE_SAMPLES {
            self.major_pauses_ns.push(ns);
        } else {
            self.major_pauses_ns[self.major_pause_cursor] = ns;
            self.major_pause_cursor = (self.major_pause_cursor + 1) % MAX_PAUSE_SAMPLES;
        }
    }

    #[inline]
    pub fn record_alloc(&mut self, desc_id: DescId, bytes: usize, origin: OriginId) {
        self.record_batch(desc_id, 1, bytes);
        if origin != OriginId::DUMMY {
            let o = self.by_origin_and_type.entry((origin, desc_id)).or_default();
            o.0 += 1;
            o.1 += bytes as u64;
        }
    }

    #[inline]
    pub(crate) fn set_occupancy(&mut self, bytes: usize) {
        self.current_live_bytes = bytes;
        self.peak_live_bytes = self.peak_live_bytes.max(bytes);
    }

    #[inline]
    pub(crate) fn record_batch(&mut self, desc_id: DescId, count: u64, bytes: usize) {
        self.total_allocs += count;
        self.total_alloc_bytes += bytes as u64;
        self.set_occupancy(self.current_live_bytes + bytes);
        let idx = desc_id.0 as usize;
        if idx >= self.by_type.len() {
            self.by_type.resize(idx + 1, (0, 0));
        }
        let e = &mut self.by_type[idx];
        e.0 += count;
        e.1 += bytes as u64;
    }

    pub fn type_stats(&self, desc_id: DescId) -> (u64, u64) {
        self.by_type.get(desc_id.0 as usize).copied().unwrap_or((0, 0))
    }

    pub fn minor_pause_summary(&self) -> PauseSummary {
        PauseSummary::from_samples(&self.minor_pauses_ns)
    }

    pub fn major_pause_summary(&self) -> PauseSummary {
        PauseSummary::from_samples(&self.major_pauses_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_window_preserves_occupancy_and_restarts_eviction_at_oldest_sample() {
        let mut stats = GcStats::default();
        stats.record_alloc(DescId(1), 64, OriginId(1));
        stats.set_occupancy(24);
        for _ in 0..MAX_PAUSE_SAMPLES + 3 {
            stats.record_minor_pause(99);
            stats.record_major_pause(100);
        }
        stats.start_window();
        stats.record_alloc(DescId(1), 16, OriginId::DUMMY);
        assert_eq!((stats.current_live_bytes, stats.peak_live_bytes), (40, 40));
        assert_eq!(stats.type_stats(DescId(1)), (1, 16));
        assert!(stats.by_origin_and_type.is_empty());
        for n in 0..=MAX_PAUSE_SAMPLES as u64 {
            stats.record_minor_pause(n);
            stats.record_major_pause(2 * n);
        }
        let expected = (1..=MAX_PAUSE_SAMPLES as u64).sum::<u64>();
        assert_eq!(stats.minor_pause_summary().total_ns, expected);
        assert_eq!(stats.major_pause_summary().total_ns, 2 * expected);
    }
}
