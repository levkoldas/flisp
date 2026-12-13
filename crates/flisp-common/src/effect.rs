use std::fmt;

/// Individual observable effect atoms tracked by the compiler (Section 3.2).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[repr(u16)]
pub enum Effect {
    Read = 1 << 0,
    Write = 1 << 1,
    Alloc = 1 << 2,
    Io = 1 << 3,
    Raise = 1 << 4,
    Capture = 1 << 5,
    Suspend = 1 << 6,
}

/// Bitset of concrete effects.
#[derive(Copy, Clone, Eq, PartialEq, Hash, Default, Ord, PartialOrd)]
pub struct EffectSet(pub u16);

impl EffectSet {
    pub const PURE: EffectSet = EffectSet(0);
    pub const READ: EffectSet = EffectSet(Effect::Read as u16);
    pub const WRITE: EffectSet = EffectSet(Effect::Write as u16);
    pub const ALLOC: EffectSet = EffectSet(Effect::Alloc as u16);
    pub const IO: EffectSet = EffectSet(Effect::Io as u16);
    pub const RAISE: EffectSet = EffectSet(Effect::Raise as u16);
    pub const CAPTURE: EffectSet = EffectSet(Effect::Capture as u16);
    pub const SUSPEND: EffectSet = EffectSet(Effect::Suspend as u16);

    /// Conservative upper bound for unresolved dynamic calls.
    pub const TOP: EffectSet = EffectSet(
        (Effect::Read as u16)
            | (Effect::Write as u16)
            | (Effect::Alloc as u16)
            | (Effect::Io as u16)
            | (Effect::Raise as u16)
            | (Effect::Capture as u16)
            | (Effect::Suspend as u16),
    );

    /// Effects permitted inside dynamic extent enter/exit hooks (Section 4.2):
    /// May read, write, allocate, and perform I/O, but CANNOT capture, suspend, or raise across boundary.
    pub const EXTENT_HOOK_ALLOWED: EffectSet = EffectSet(
        (Effect::Read as u16)
            | (Effect::Write as u16)
            | (Effect::Alloc as u16)
            | (Effect::Io as u16),
    );

    #[inline]
    pub const fn union(self, other: EffectSet) -> EffectSet {
        EffectSet(self.0 | other.0)
    }

    #[inline]
    pub const fn intersection(self, other: EffectSet) -> EffectSet {
        EffectSet(self.0 & other.0)
    }

    #[inline]
    pub const fn without(self, other: EffectSet) -> EffectSet {
        EffectSet(self.0 & !other.0)
    }

    #[inline]
    pub const fn contains(self, e: Effect) -> bool {
        (self.0 & (e as u16)) != 0
    }

    #[inline]
    pub const fn is_subeffect_of(self, other: EffectSet) -> bool {
        (self.0 & !other.0) == 0
    }

    #[inline]
    pub const fn is_pure(self) -> bool {
        self.0 == 0
    }

    /// Eligible for Typed Native Entry when outward control transfer cannot capture or suspend.
    #[inline]
    pub const fn allows_native_entry(self) -> bool {
        !self.contains(Effect::Capture) && !self.contains(Effect::Suspend)
    }

    /// Eligible for allocation-free, safepoint-free inner loop execution.
    #[inline]
    pub const fn is_safepoint_free(self) -> bool {
        !self.contains(Effect::Alloc)
            && !self.contains(Effect::Capture)
            && !self.contains(Effect::Suspend)
            && !self.contains(Effect::Io)
    }

    /// Valid for a dynamic extent enter/exit hook.
    #[inline]
    pub const fn allows_extent_hook(self) -> bool {
        self.is_subeffect_of(Self::EXTENT_HOOK_ALLOWED)
    }

    pub const fn bits(self) -> u16 {
        self.0
    }
}

impl fmt::Debug for EffectSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

impl fmt::Display for EffectSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_pure() {
            return write!(f, "Pure");
        }
        let mut first = true;
        let names = [
            (Effect::Read, "Read"),
            (Effect::Write, "Write"),
            (Effect::Alloc, "Alloc"),
            (Effect::Io, "Io"),
            (Effect::Raise, "Raise"),
            (Effect::Capture, "Capture"),
            (Effect::Suspend, "Suspend"),
        ];
        write!(f, "{{")?;
        for (eff, name) in names {
            if self.contains(eff) {
                if !first {
                    write!(f, ", ")?;
                }
                write!(f, "{name}")?;
                first = false;
            }
        }
        write!(f, "}}")
    }
}

/// Polymorphic effect variable identifier for higher-order functions.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash, Ord, PartialOrd)]
pub struct EffectVarId(pub u32);

/// Polymorphic effect row: concrete effect set + optional effect variables.
#[derive(Clone, Debug, Eq, PartialEq, Hash, Default)]
pub struct EffectRow {
    pub concrete: EffectSet,
    pub vars: Vec<EffectVarId>,
}

impl EffectRow {
    pub fn pure() -> Self {
        Self {
            concrete: EffectSet::PURE,
            vars: Vec::new(),
        }
    }

    pub fn concrete(set: EffectSet) -> Self {
        Self {
            concrete: set,
            vars: Vec::new(),
        }
    }

    pub fn var(v: EffectVarId) -> Self {
        Self {
            concrete: EffectSet::PURE,
            vars: vec![v],
        }
    }

    pub fn union(&self, other: &EffectRow) -> EffectRow {
        let mut vars = self.vars.clone();
        for &v in &other.vars {
            if !vars.contains(&v) {
                vars.push(v);
            }
        }
        vars.sort_unstable();
        EffectRow {
            concrete: self.concrete.union(other.concrete),
            vars,
        }
    }

    /// Conservative concrete upper bound when effect variables remain unresolved.
    pub fn upper_bound(&self) -> EffectSet {
        if self.vars.is_empty() {
            self.concrete
        } else {
            EffectSet::TOP
        }
    }
}
