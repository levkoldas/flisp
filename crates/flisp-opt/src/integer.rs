use super::*;
use loop_bounds::limits;

fn mask(width: IntWidth) -> u64 {
    u64::MAX >> (64 - width.bits())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Facts {
    pub(super) width: IntWidth,
    one: u64,
    may: u64,
    lo: i128,
    hi: i128,
}

impl Facts {
    pub(super) fn full(width: IntWidth) -> Self {
        Self::bits(width, 0, mask(width))
    }

    pub(super) fn constant(c: &SsaConst) -> Option<Self> {
        let (SsaConst::Int(_, w) | SsaConst::UInt(_, w)) = c else { return None };
        let bits = const_as_i64(c)? as u64;
        Some(Self::bits(*w, bits, bits))
    }

    pub(super) fn exact(self) -> Option<u64> {
        (self.one == self.may).then_some(self.one)
    }

    fn bits(width: IntWidth, one: u64, may: u64) -> Self {
        let one = one & mask(width);
        let may = may & mask(width);
        let sign = if width.is_signed() { 1u64 << (width.bits() - 1) } else { 0 };
        let lo = i128::from(one & !sign) - i128::from(may & sign);
        let hi = i128::from(may & !sign) - i128::from(one & sign);
        Self { width, one, may, lo, hi }
    }

    fn range(width: IntWidth, lo: i128, hi: i128) -> Self {
        if lo == hi {
            return Self::bits(width, lo as u64, lo as u64);
        }
        let (min, max) = limits(width);
        if lo < min || hi > max {
            return Self::full(width);
        }
        let diff = (lo ^ hi) as u64;
        let varying = mask(width) & (u64::MAX >> diff.leading_zeros());
        let one = lo as u64 & mask(width) & !varying;
        Self { width, one, may: one | varying, lo, hi }
    }

    fn with_bits(self, one: u64, may: u64) -> Self {
        let mut f = Self::bits(self.width, self.one | one, self.may & may);
        f.lo = f.lo.max(self.lo);
        f.hi = f.hi.min(self.hi);
        f
    }

    pub(super) fn join(self, other: Self) -> Self {
        Self {
            width: self.width,
            one: self.one & other.one,
            may: self.may | other.may,
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    fn extend(self, bits: u64) -> u64 {
        if !self.width.is_signed() { return bits; }
        let shift = 64 - self.width.bits();
        (((bits << shift) as i64) >> shift) as u64
    }

    pub(super) fn unary(self, op: Intrinsic, width: IntWidth) -> Option<Self> {
        use Intrinsic::*;
        let bits = self.width.bits();
        let counts = |lo: u32, hi: u32| Self::range(width, lo.into(), hi.into());
        let clz = |v: u64| v.leading_zeros() - (64 - bits);
        let ctz = |v: u64| v.trailing_zeros().min(bits);
        Some(match op {
            IntCast => Self::range(width, self.lo, self.hi)
                .with_bits(self.extend(self.one), self.extend(self.may)),
            BitNot => Self::bits(width, !self.may, !self.one),
            IntNeg => Self::range(width, -self.hi, -self.lo),
            Clz => counts(clz(self.may), clz(self.one)),
            Ctz => counts(ctz(self.may), ctz(self.one)),
            Popcnt => counts(self.one.count_ones(), self.may.count_ones()),
            _ => return None,
        })
    }

    fn valid_shift(self, width: IntWidth) -> bool {
        self.width == IntWidth::U32 && self.hi < i128::from(width.bits())
    }

    pub(super) fn binary(self, op: Intrinsic, b: Self) -> Option<Self> {
        use Intrinsic::*;
        let w = self.width;
        if matches!(op, Shl | Shr) {
            if !b.valid_shift(w) { return None; }
            if self.may == 0 { return Some(self); }
            let n = b.exact()?;
            return Some(if op == Shl {
                Self::range(w, self.lo << n, self.hi << n).with_bits(self.one << n, self.may << n)
            } else {
                let shift = |bits| if w.is_signed() {
                    ((self.extend(bits) as i64) >> n) as u64
                } else {
                    bits >> n
                };
                Self::range(w, self.lo >> n, self.hi >> n).with_bits(shift(self.one), shift(self.may))
            });
        }
        if w != b.width { return None; }
        let (lo, hi, low_bits) = match op {
            BitAnd => return Some(Self::bits(w, self.one & b.one, self.may & b.may)),
            BitOr => return Some(Self::bits(w, self.one | b.one, self.may | b.may)),
            BitXor => return Some(Self::bits(w,
                (self.one & !b.may) | (b.one & !self.may),
                (self.may & !b.one) | (b.may & !self.one))),
            IntAdd => (self.lo + b.lo, self.hi + b.hi, self.one.wrapping_add(b.one)),
            IntSub => (self.lo - b.hi, self.hi - b.lo, self.one.wrapping_sub(b.one)),
            IntMul => {
                let a = self.lo.checked_mul(b.lo)?;
                let c = self.lo.checked_mul(b.hi)?;
                let d = self.hi.checked_mul(b.lo)?;
                let e = self.hi.checked_mul(b.hi)?;
                (a.min(c).min(d).min(e), a.max(c).max(d).max(e), self.one.wrapping_mul(b.one))
            }
            _ => return None,
        };
        let unknown = (self.one ^ self.may) | (b.one ^ b.may);
        let fixed = (unknown & unknown.wrapping_neg()).wrapping_sub(1);
        let zeros = if op == IntMul {
            let n = self.may.trailing_zeros() + b.may.trailing_zeros();
            1u64.checked_shl(n).unwrap_or(0).wrapping_sub(1)
        } else { 0 };
        Some(Self::range(w, lo, hi).with_bits(low_bits & fixed, (low_bits | !fixed) & !zeros))
    }

    pub(super) fn compare(self, op: Intrinsic, b: Self) -> Option<bool> {
        use Intrinsic::*;
        if self.width != b.width { return None; }
        let disjoint = self.hi < b.lo || self.lo > b.hi
            || self.one & !b.may != 0 || b.one & !self.may != 0;
        match op {
            Eq | Ne if disjoint => Some(op == Ne),
            Lt | Ge if self.hi < b.lo || self.lo >= b.hi => Some((op == Lt) == (self.hi < b.lo)),
            Gt | Le if self.lo > b.hi || self.hi <= b.lo => Some((op == Gt) == (self.lo > b.hi)),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
pub(super) enum Source {
    Other,
    Float,
    Cast(ValueId),
    Binary(Intrinsic, ValueId, ValueId),
}

impl Source {
    pub(super) fn parameter(ty: &Type) -> Self {
        if matches!(ty, Type::Float(_)) { Self::Float } else { Self::Other }
    }

    pub(super) fn instruction(inst: &SsaInst) -> Self {
        if let InstOp::Intrinsic { op, args } = &inst.op && matches!(inst.ty, Type::Int(_)) {
            match args.as_slice() {
                &[a] if *op == Intrinsic::IntCast => return Self::Cast(a),
                &[a, b] => return Self::Binary(*op, a, b),
                _ => {}
            }
        }
        Self::parameter(&inst.ty)
    }
}

pub(super) enum Reduction {
    Copy(ValueId),
    Constant(SsaConst),
    Input(usize, ValueId),
    Binary(Intrinsic, ValueId, u64, IntWidth),
}

pub(super) fn reduce(
    inst: &mut SsaInst, defs: &[Source], facts: impl Fn(ValueId) -> Option<Facts>,
) -> Option<Reduction> {
    use Intrinsic::*;
    use Reduction::*;
    let Type::Int(w) = inst.ty else { return None };
    let InstOp::Intrinsic { op, args } = &inst.op else { return None };
    if !inst.effect.is_subeffect_of(op.effect()) { return None; }
    let source = |v: ValueId| defs[v.0 as usize];
    let masked = |v, needed| {
        let Source::Binary(inner, x, y) = source(v) else { return None };
        let (a, b) = (facts(x)?, facts(y)?);
        match inner {
            BitAnd if needed & a.may & !b.one == 0 => Some(x),
            BitAnd if needed & b.may & !a.one == 0 => Some(y),
            BitOr | BitXor if needed & b.may == 0 => Some(x),
            BitOr | BitXor if needed & a.may == 0 => Some(y),
            IntAdd if a.may & b.may == 0 && needed & b.may == 0 => Some(x),
            IntAdd if a.may & b.may == 0 && needed & a.may == 0 => Some(y),
            _ => None,
        }
    };
    let &x = args.first()?;
    let a = facts(x)?;
    if *op == IntCast {
        if a.width == w { return Some(Copy(x)); }
        if let Source::Cast(src) = source(x) {
            let f = facts(src)?;
            let (min, max) = limits(a.width);
            if w.bits() <= a.width.bits() || (f.lo >= min && f.hi <= max) {
                return Some(if f.width == w { Copy(src) } else { Input(0, src) });
            }
        }
        return masked(x, mask(w)).map(|src| Input(0, src));
    }
    let &[_, y] = args.as_slice() else { return None };
    if a.width != w { return None; }
    let b = facts(y)?;
    match op {
        IntDiv | IntRem if !w.is_signed() && b.width == w => {
            let divide = *op == IntDiv;
            if a.hi < b.lo {
                return Some(if divide { Constant(zero_const_for(&inst.ty)) } else { Copy(x) });
            }
            let n = b.exact()?;
            if !n.is_power_of_two() { return None; }
            Some(if let Some(value) = a.exact() {
                Constant(wrapped_int(if divide { value / n } else { value % n }, w))
            } else if n == 1 {
                if divide { Copy(x) } else { Constant(zero_const_for(&inst.ty)) }
            } else if divide {
                Binary(Shr, x, n.trailing_zeros().into(), IntWidth::U32)
            } else {
                Binary(BitAnd, x, n - 1, w)
            })
        }
        Shl | Shr if b.valid_shift(w) => {
            inst.effect = EffectSet::PURE;
            let n = b.exact()? as u32;
            if n == 0 { return Some(Copy(x)); }
            let kept = if *op == Shl { mask(w) >> n } else { mask(w) << n & mask(w) };
            if let Source::Binary(inner @ (Shl | Shr), src, count) = source(x)
                && let Some(m) = facts(count)?.exact() && m < u64::from(w.bits())
            {
                let m = m as u32;
                if inner == *op && m + n < w.bits() {
                    return Some(Binary(*op, src, (m + n).into(), IntWidth::U32));
                }
                if inner != *op && m == n {
                    let f = facts(src)?;
                    if *op == Shr && w.is_signed() {
                        let sign = 1i128 << (w.bits() - n - 1);
                        return (f.lo >= -sign && f.hi < sign).then_some(Copy(src));
                    }
                    let bits = if *op == Shr { mask(w) >> n } else { mask(w) << n & mask(w) };
                    return Some(if f.may & !bits == 0 { Copy(src) } else { Binary(BitAnd, src, bits, w) });
                }
            }
            masked(x, kept).map(|src| Input(0, src))
        }
        BitAnd if a.may & !b.one == 0 => Some(Copy(x)),
        BitAnd if b.may & !a.one == 0 => Some(Copy(y)),
        BitAnd => masked(x, b.may).map(|src| Input(0, src))
            .or_else(|| masked(y, a.may).map(|src| Input(1, src))),
        BitOr if b.may & !a.one == 0 => Some(Copy(x)),
        BitOr if a.may & !b.one == 0 => Some(Copy(y)),
        _ => None,
    }
}
