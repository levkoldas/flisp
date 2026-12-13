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
        self.total_allocs += 1;
        self.total_alloc_bytes += bytes as u64;
        self.current_live_bytes += bytes;
        if self.current_live_bytes > self.peak_live_bytes {
            self.peak_live_bytes = self.current_live_bytes;
        }
        let idx = desc_id.0 as usize;
        if idx >= self.by_type.len() {
            self.by_type.resize(idx + 1, (0, 0));
        }
        let e = &mut self.by_type[idx];
        e.0 += 1;
        e.1 += bytes as u64;
        if origin != OriginId::DUMMY {
            let o = self.by_origin_and_type.entry((origin, desc_id)).or_default();
            o.0 += 1;
            o.1 += bytes as u64;
        }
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
