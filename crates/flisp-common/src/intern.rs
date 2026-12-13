use std::fmt;

/// Compact interned symbol identifier.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct SymbolId(pub u32);

impl fmt::Debug for SymbolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sym({})", self.0)
    }
}

impl fmt::Display for SymbolId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#sym{}", self.0)
    }
}

const EMPTY_BUCKET: u32 = u32::MAX;

#[inline]
fn hash_str(s: &str) -> u64 {
    // FNV-1a 64-bit hash mixed with Murmur3 finalizer for uniform bucket distribution.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in s.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Arena-backed string interner with O(1) interning and resolution and ZERO duplicate
/// per-symbol heap `String` allocations. All bytes live contiguously in `arena`;
/// `buckets` is an open-addressed linear-probing index table pointing into `spans`.
#[derive(Clone, Debug)]
pub struct SymbolInterner {
    arena: String,
    spans: Vec<(u32, u32)>,
    buckets: Vec<u32>,
}

impl Default for SymbolInterner {
    fn default() -> Self {
        Self::new()
    }
}

impl SymbolInterner {
    pub fn new() -> Self {
        Self {
            arena: String::with_capacity(4096),
            spans: Vec::with_capacity(256),
            buckets: vec![EMPTY_BUCKET; 512],
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let mask = new_cap - 1;
        let mut new_buckets = vec![EMPTY_BUCKET; new_cap];
        for (idx, &(start, end)) in self.spans.iter().enumerate() {
            let s = &self.arena[start as usize..end as usize];
            let mut slot = (hash_str(s) as usize) & mask;
            while new_buckets[slot] != EMPTY_BUCKET {
                slot = (slot + 1) & mask;
            }
            new_buckets[slot] = idx as u32;
        }
        self.buckets = new_buckets;
    }

    pub fn intern(&mut self, s: &str) -> SymbolId {
        if (self.spans.len() + 1) * 10 >= self.buckets.len() * 7 {
            let new_cap = (self.buckets.len() * 2).max(512);
            self.rehash(new_cap);
        }
        let mask = self.buckets.len() - 1;
        let mut slot = (hash_str(s) as usize) & mask;
        loop {
            let entry = self.buckets[slot];
            if entry == EMPTY_BUCKET {
                let id = SymbolId(self.spans.len() as u32);
                let start = self.arena.len() as u32;
                self.arena.push_str(s);
                let end = self.arena.len() as u32;
                self.spans.push((start, end));
                self.buckets[slot] = id.0;
                return id;
            }
            let (start, end) = self.spans[entry as usize];
            if &self.arena[start as usize..end as usize] == s {
                return SymbolId(entry);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn lookup(&self, s: &str) -> Option<SymbolId> {
        if self.spans.is_empty() {
            return None;
        }
        let mask = self.buckets.len() - 1;
        let mut slot = (hash_str(s) as usize) & mask;
        loop {
            let entry = self.buckets[slot];
            if entry == EMPTY_BUCKET {
                return None;
            }
            let (start, end) = self.spans[entry as usize];
            if &self.arena[start as usize..end as usize] == s {
                return Some(SymbolId(entry));
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn resolve(&self, id: SymbolId) -> &str {
        let (start, end) = self.spans[id.0 as usize];
        &self.arena[start as usize..end as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.spans.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.spans.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intern_roundtrip_and_case_sensitivity() {
        let mut syms = SymbolInterner::new();
        let a = syms.intern("foo$bar");
        let b = syms.intern("foo$bar");
        let c = syms.intern("Foo$bar");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_eq!(syms.resolve(a), "foo$bar");
        assert_eq!(syms.resolve(c), "Foo$bar");
        assert_eq!(syms.lookup("foo$bar"), Some(a));
        assert_eq!(syms.lookup("missing"), None);
        for i in 0..1000 {
            let name = format!("sym_{i}");
            let id = syms.intern(&name);
            assert_eq!(syms.lookup(&name), Some(id));
            assert_eq!(syms.resolve(id), name);
        }
    }
}
