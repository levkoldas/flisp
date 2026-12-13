use std::fmt;
use std::sync::Arc;

/// Unique lexical scope identifier for Flatt's Sets-of-Scopes hygiene.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct ScopeId(pub u32);

impl fmt::Debug for ScopeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "S{}", self.0)
    }
}

/// Monotonic generator of fresh scopes.
#[derive(Clone, Debug, Default)]
pub struct ScopeGen {
    next: u32,
}

impl ScopeGen {
    pub fn new() -> Self {
        Self { next: 1 }
    }

    pub fn reserve_through(&mut self, scope: ScopeId) {
        self.next = self.next.max(scope.0 + 1);
    }

    pub fn cursor(&self) -> u32 {
        self.next
    }

    pub fn fresh(&mut self) -> ScopeId {
        let id = ScopeId(self.next);
        self.next += 1;
        id
    }
}

/// Immutable sorted set of lexical scopes with O(1) cloning via `Arc<[ScopeId]>`.
#[derive(Clone, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct ScopeSet {
    scopes: Option<Arc<[ScopeId]>>,
}

impl Default for ScopeSet {
    fn default() -> Self {
        Self::empty()
    }
}

impl ScopeSet {
    pub fn empty() -> Self {
        Self { scopes: None }
    }

    pub fn from_iter(iter: impl IntoIterator<Item = ScopeId>) -> Self {
        let mut v: Vec<ScopeId> = iter.into_iter().collect();
        v.sort_unstable();
        v.dedup();
        Self::from_sorted(v)
    }

    fn from_sorted(scopes: Vec<ScopeId>) -> Self {
        Self { scopes: (!scopes.is_empty()).then(|| Arc::from(scopes)) }
    }

    #[inline]
    pub fn as_slice(&self) -> &[ScopeId] {
        self.scopes.as_deref().unwrap_or(&[])
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.scopes.is_none()
    }

    #[inline]
    pub fn contains(&self, s: ScopeId) -> bool {
        self.as_slice().binary_search(&s).is_ok()
    }

    pub fn add(&self, s: ScopeId) -> Self {
        match self.as_slice().binary_search(&s) {
            Ok(_) => self.clone(),
            Err(pos) => self.insert_at(pos, s),
        }
    }

    pub fn remove(&self, s: ScopeId) -> Self {
        match self.as_slice().binary_search(&s) {
            Err(_) => self.clone(),
            Ok(pos) => self.remove_at(pos),
    }
    }

    /// Symmetric difference with `{s}` (Flatt's `flip-scope` for macro expansion).
    pub fn flip(&self, s: ScopeId) -> Self {
        match self.as_slice().binary_search(&s) {
            Ok(pos) => self.remove_at(pos),
            Err(pos) => self.insert_at(pos, s),
        }
    }

    fn insert_at(&self, pos: usize, scope: ScopeId) -> Self {
        let old = self.as_slice();
        let mut scopes = Vec::with_capacity(old.len() + 1);
        scopes.extend_from_slice(&old[..pos]);
        scopes.push(scope);
        scopes.extend_from_slice(&old[pos..]);
        Self::from_sorted(scopes)
    }

    fn remove_at(&self, pos: usize) -> Self {
        let old = self.as_slice();
        let mut scopes = Vec::with_capacity(old.len() - 1);
        scopes.extend_from_slice(&old[..pos]);
        scopes.extend_from_slice(&old[pos + 1..]);
        Self::from_sorted(scopes)
    }

    pub fn union(&self, other: &ScopeSet) -> Self {
        if self.is_empty() {
            return other.clone();
        }
        if other.is_empty() {
            return self.clone();
        }
        let mut out = Vec::with_capacity(self.len() + other.len());
        let (a, b) = (self.as_slice(), other.as_slice());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] < b[j] {
                out.push(a[i]);
                i += 1;
            } else if b[j] < a[i] {
                out.push(b[j]);
                j += 1;
            } else {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
        out.extend_from_slice(&a[i..]);
        out.extend_from_slice(&b[j..]);
        Self::from_sorted(out)
    }

    /// Returns true if every scope in `self` is also present in `other`.
    pub fn is_subset_of(&self, other: &ScopeSet) -> bool {
        if self.len() > other.len() {
            return false;
        }
        let (a, b) = (self.as_slice(), other.as_slice());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] == b[j] {
                i += 1;
                j += 1;
            } else if a[i] > b[j] {
                j += 1;
            } else {
                return false;
            }
        }
        i == a.len()
    }
}

impl fmt::Debug for ScopeSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{")?;
        for (i, s) in self.as_slice().iter().enumerate() {
            if i > 0 {
                write!(f, ",")?;
            }
            write!(f, "{s:?}")?;
        }
        write!(f, "}}")
    }
}
