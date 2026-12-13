use std::cmp::Ordering;
use std::fmt;
use std::ops::{Add, Div, Mul, Neg, Rem, Shl, Shr, Sub};

/// Exact arbitrary-precision signed integer using base-2^64 little-endian limbs.
#[derive(Clone, Eq, PartialEq, Hash)]
pub struct BigInt {
    /// true if negative (never true when limbs is empty).
    neg: bool,
    /// Little-endian magnitude limbs; normalized with no trailing zero limbs.
    limbs: Vec<u64>,
}

impl Default for BigInt {
    fn default() -> Self {
        Self::zero()
    }
}

impl BigInt {
    #[inline]
    pub fn zero() -> Self {
        Self {
            neg: false,
            limbs: Vec::new(),
        }
    }

    #[inline]
    pub fn one() -> Self {
        Self {
            neg: false,
            limbs: vec![1],
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }

    #[inline]
    pub fn is_negative(&self) -> bool {
        self.neg && !self.limbs.is_empty()
    }

    #[inline]
    pub fn is_positive(&self) -> bool {
        !self.neg && !self.limbs.is_empty()
    }

    #[inline]
    pub fn limbs(&self) -> &[u64] {
        &self.limbs
    }

    /// Construct from least-significant-first magnitude limbs, reusing the allocation.
    pub fn from_sign_and_limbs(negative: bool, limbs: Vec<u64>) -> Self {
        let mut value = Self { neg: negative, limbs };
        value.normalize();
        value
    }

    fn normalize(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
        if self.limbs.is_empty() {
            self.neg = false;
        }
    }

    pub fn from_i64(v: i64) -> Self {
        if v == 0 {
            Self::zero()
        } else if v < 0 {
            Self {
                neg: true,
                limbs: vec![v.unsigned_abs()],
            }
        } else {
            Self {
                neg: false,
                limbs: vec![v as u64],
            }
        }
    }

    pub fn from_u64(v: u64) -> Self {
        if v == 0 {
            Self::zero()
        } else {
            Self {
                neg: false,
                limbs: vec![v],
            }
        }
    }

    pub fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let neg = v < 0;
        let mag = v.unsigned_abs();
        let lo = mag as u64;
        let hi = (mag >> 64) as u64;
        let limbs = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self { neg, limbs }
    }

    pub fn from_u128(v: u128) -> Self {
        if v == 0 {
            return Self::zero();
        }
        let lo = v as u64;
        let hi = (v >> 64) as u64;
        let limbs = if hi == 0 { vec![lo] } else { vec![lo, hi] };
        Self { neg: false, limbs }
    }

    pub fn to_i64(&self) -> Option<i64> {
        match self.limbs.as_slice() {
            [] => Some(0),
            [lo] => {
                if self.neg {
                    if *lo <= (i64::MAX as u64) {
                        Some(-(*lo as i64))
                    } else if *lo == (i64::MIN as u64) {
                        Some(i64::MIN)
                    } else {
                        None
                    }
                } else if *lo <= (i64::MAX as u64) {
                    Some(*lo as i64)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn to_u64(&self) -> Option<u64> {
        if self.neg {
            return None;
        }
        match self.limbs.as_slice() {
            [] => Some(0),
            [lo] => Some(*lo),
            _ => None,
        }
    }

    pub fn to_i128(&self) -> Option<i128> {
        let mag: u128 = match self.limbs.as_slice() {
            [] => 0,
            [lo] => *lo as u128,
            [lo, hi] => (*lo as u128) | ((*hi as u128) << 64),
            _ => return None,
        };
        if self.neg {
            if mag <= i128::MAX as u128 {
                Some(-(mag as i128))
            } else if mag == (i128::MIN as u128) {
                Some(i128::MIN)
            } else {
                None
            }
        } else if mag <= i128::MAX as u128 {
            Some(mag as i128)
        } else {
            None
        }
    }

    /// Exact IEEE-754 round-to-nearest ties-to-even conversion to `f64`.
    pub fn to_f64(&self) -> f64 {
        if self.limbs.is_empty() {
            return 0.0;
        }
        let top_idx = self.limbs.len() - 1;
        let top_limb = self.limbs[top_idx];
        let top_bits = 64 - top_limb.leading_zeros() as usize;
        let bit_len = top_idx * 64 + top_bits;
        if bit_len <= 53 {
            let v = self.limbs[0] as f64;
            return if self.neg { -v } else { v };
        }
        // Any magnitude >= 2^1024 overflows IEEE-754 binary64 to infinity.
        if bit_len > 1024 {
            return if self.neg { f64::NEG_INFINITY } else { f64::INFINITY };
        }
        let shift = bit_len - 53;
        let word_shift = shift / 64;
        let bit_shift = shift % 64;
        let mut sig = if bit_shift == 0 {
            self.limbs[word_shift]
        } else {
            let lo = self.limbs[word_shift] >> bit_shift;
            let hi = self
                .limbs
                .get(word_shift + 1)
                .map(|&v| v << (64 - bit_shift))
                .unwrap_or(0);
            lo | hi
        };
        // Round bit is at bit index (shift - 1); sticky bit is OR of all bits < (shift - 1).
        let round_pos = shift - 1;
        let round_word = round_pos / 64;
        let round_bit_idx = round_pos % 64;
        let round_bit = ((self.limbs[round_word] >> round_bit_idx) & 1) != 0;
        let mut sticky = if round_bit_idx > 0 {
            (self.limbs[round_word] & ((1u64 << round_bit_idx) - 1)) != 0
        } else {
            false
        };
        if !sticky {
            for &l in &self.limbs[..round_word] {
                if l != 0 {
                    sticky = true;
                    break;
                }
            }
        }
        if round_bit && (sticky || (sig & 1) != 0) {
            sig += 1;
        }
        let mut exp = (bit_len - 1) as i32;
        if sig == (1u64 << 53) {
            sig >>= 1;
            exp += 1;
        }
        if exp > 1023 {
            return if self.neg { f64::NEG_INFINITY } else { f64::INFINITY };
        }
        let sign_bit = if self.neg { 1u64 << 63 } else { 0 };
        let biased_exp = ((exp + 1023) as u64) << 52;
        let mantissa = sig & ((1u64 << 52) - 1);
        f64::from_bits(sign_bit | biased_exp | mantissa)
    }

    pub fn abs(&self) -> Self {
        Self {
            neg: false,
            limbs: self.limbs.clone(),
        }
    }

    pub fn parse_radix(s: &str, radix: u32) -> Result<Self, String> {
        if !(2..=36).contains(&radix) {
            return Err(format!("invalid radix {radix}"));
        }
        let s = s.trim();
        if s.is_empty() {
            return Err("empty integer literal".into());
        }
        let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
            (true, r)
        } else if let Some(r) = s.strip_prefix('+') {
            (false, r)
        } else {
            (false, s)
        };
        if radix.is_power_of_two() {
            return Self::parse_packed(rest, radix, neg);
        }
        // Pack digits into maximal u64 chunks (`radix^k <= u64::MAX`).
        let r = radix as u64;
        let mut chunk_base = r;
        let mut chunk_digits = 1usize;
        while let Some(next) = chunk_base.checked_mul(r) {
            chunk_base = next;
            chunk_digits += 1;
        }
        let mut chunks: Vec<(u64, usize)> = Vec::new();
        let mut cur_val: u64 = 0;
        let mut cur_len: usize = 0;
        for ch in rest.chars() {
            if ch == '_' {
                continue;
            }
            let d = ch
                .to_digit(radix)
                .ok_or_else(|| format!("invalid digit '{ch}' for base {radix}"))? as u64;
            cur_val = cur_val * r + d;
            cur_len += 1;
            if cur_len == chunk_digits {
                chunks.push((cur_val, cur_len));
                cur_val = 0;
                cur_len = 0;
            }
        }
        if cur_len > 0 {
            chunks.push((cur_val, cur_len));
        }
        if chunks.is_empty() {
            return Err("no digits in integer literal".into());
        }
        let mut acc = if chunks.len() <= 32 {
            let mut acc = Self::zero();
            for &(val, len) in &chunks {
                let mul = if len == chunk_digits { chunk_base } else { r.pow(len as u32) };
                acc.mul_add_u64(mul, val);
            }
            acc
        } else {
            // Divide-and-conquer reduction leveraging Karatsuba multiplication: O(M(n) log n).
            let mut level: Vec<(Self, usize)> = chunks
                .into_iter()
                .map(|(v, len)| (Self::from_u64(v), len))
                .collect();
            let mut pow_cache: Vec<(usize, Self)> = Vec::new();
            let base_big = Self::from_u64(r);
            while level.len() > 1 {
                let mut next = Vec::with_capacity(level.len().div_ceil(2));
                let mut i = 0;
                while i + 1 < level.len() {
                    let (hi, hi_len) = &level[i];
                    let (lo, lo_len) = &level[i + 1];
                    let scale = if let Some((_, cached)) = pow_cache.iter().find(|(k, _)| *k == *lo_len) {
                        cached.clone()
                    } else {
                        let p = base_big.pow(*lo_len as u32);
                        pow_cache.push((*lo_len, p.clone()));
                        p
                    };
                    let mut combined = hi * &scale;
                    combined = &combined + lo;
                    next.push((combined, hi_len + lo_len));
                    i += 2;
                }
                if i < level.len() {
                    next.push(level[i].clone());
                }
                level = next;
            }
            level.pop().unwrap().0
        };
        if neg && !acc.is_zero() {
            acc.neg = true;
        }
        Ok(acc)
    }

    /// Power-of-two digits already describe disjoint bit fields. Packing them
    /// directly into little-endian limbs is linear and needs no radix factor
    /// that can overflow at a full limb.
    fn parse_packed(s: &str, radix: u32, neg: bool) -> Result<Self, String> {
        let bits = radix.trailing_zeros();
        let mut acc = Self::zero();
        let mut limb = 0u64;
        let mut offset = 0;
        for ch in s.chars().rev().filter(|&ch| ch != '_') {
            let digit = u64::from(ch.to_digit(radix)
                .ok_or_else(|| format!("invalid digit '{ch}' for base {radix}"))?);
            limb |= digit << offset;
            let end = offset + bits;
            if end >= 64 {
                acc.limbs.push(limb);
                limb = digit >> (64 - offset);
                offset = end - 64;
            } else {
                offset = end;
            }
        }
        if offset != 0 {
            acc.limbs.push(limb);
        } else if acc.limbs.is_empty() {
            return Err("no digits in integer literal".into());
        }
        acc.neg = neg;
        acc.normalize();
        Ok(acc)
    }

    fn mul_add_u64(&mut self, mul: u64, add: u64) {
        let mut carry = add as u128;
        let m = mul as u128;
        for limb in &mut self.limbs {
            let prod = (*limb as u128) * m + carry;
            *limb = prod as u64;
            carry = prod >> 64;
        }
        if carry > 0 {
            self.limbs.push(carry as u64);
        }
        self.normalize();
    }

    fn cmp_mag(a: &[u64], b: &[u64]) -> Ordering {
        match a.len().cmp(&b.len()) {
            Ordering::Equal => {
                for (&x, &y) in a.iter().rev().zip(b.iter().rev()) {
                    match x.cmp(&y) {
                        Ordering::Equal => continue,
                        ord => return ord,
                    }
                }
                Ordering::Equal
            }
            ord => ord,
        }
    }

    fn add_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        let n = a.len().max(b.len());
        let mut out = Vec::with_capacity(n + 1);
        let mut carry = 0u128;
        for i in 0..n {
            let av = *a.get(i).unwrap_or(&0) as u128;
            let bv = *b.get(i).unwrap_or(&0) as u128;
            let s = av + bv + carry;
            out.push(s as u64);
            carry = s >> 64;
        }
        if carry > 0 {
            out.push(carry as u64);
        }
        out
    }

    /// Requires a >= b.
    fn sub_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(a.len());
        let mut borrow = 0i128;
        for i in 0..a.len() {
            let av = a[i] as i128;
            let bv = *b.get(i).unwrap_or(&0) as i128;
            let mut diff = av - bv - borrow;
            if diff < 0 {
                diff += 1i128 << 64;
                borrow = 1;
            } else {
                borrow = 0;
            }
            out.push(diff as u64);
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn mul_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        if a.is_empty() || b.is_empty() {
            return Vec::new();
        }
        // Karatsuba threshold for large operands
        if a.len().min(b.len()) >= 32 {
            return Self::karatsuba_mag(a, b);
        }
        let mut out = vec![0u64; a.len() + b.len()];
        for (i, &av) in a.iter().enumerate() {
            let mut carry = 0u128;
            for (j, &bv) in b.iter().enumerate() {
                let prod = (av as u128) * (bv as u128) + (out[i + j] as u128) + carry;
                out[i + j] = prod as u64;
                carry = prod >> 64;
            }
            out[i + b.len()] = carry as u64;
        }
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn karatsuba_mag(a: &[u64], b: &[u64]) -> Vec<u64> {
        // Unbalanced operand optimization: chunk the larger operand by the smaller's length
        // so O(N * M^0.585) beats naive symmetric splitting O(N^1.585).
        if a.len() >= b.len().saturating_mul(2) && !b.is_empty() {
            let chunk = b.len();
            let mut out = vec![0u64; a.len() + b.len() + 1];
            let mut off = 0;
            while off < a.len() {
                let end = (off + chunk).min(a.len());
                let prod = Self::mul_mag(&a[off..end], b);
                Self::add_shifted_into(&mut out, &prod, off);
                off = end;
            }
            while out.last() == Some(&0) {
                out.pop();
            }
            return out;
        }
        if b.len() >= a.len().saturating_mul(2) && !a.is_empty() {
            return Self::karatsuba_mag(b, a);
        }
        let m = a.len().max(b.len()) / 2;
        let (a_lo, a_hi) = if a.len() > m { (&a[..m], &a[m..]) } else { (a, &[][..]) };
        let (b_lo, b_hi) = if b.len() > m { (&b[..m], &b[m..]) } else { (b, &[][..]) };

        let z0 = Self::mul_mag(a_lo, b_lo);
        let z2 = Self::mul_mag(a_hi, b_hi);
        let a_sum = Self::add_mag(a_lo, a_hi);
        let b_sum = Self::add_mag(b_lo, b_hi);
        let mut z1 = Self::mul_mag(&a_sum, &b_sum);
        z1 = Self::sub_mag(&z1, &z0);
        z1 = Self::sub_mag(&z1, &z2);

        let mut out = vec![0u64; a.len() + b.len() + 1];
        Self::add_shifted_into(&mut out, &z0, 0);
        Self::add_shifted_into(&mut out, &z1, m);
        Self::add_shifted_into(&mut out, &z2, 2 * m);
        while out.last() == Some(&0) {
            out.pop();
        }
        out
    }

    fn add_shifted_into(dst: &mut [u64], src: &[u64], shift: usize) {
        let mut carry = 0u128;
        for (i, &v) in src.iter().enumerate() {
            let idx = shift + i;
            let s = (dst[idx] as u128) + (v as u128) + carry;
            dst[idx] = s as u64;
            carry = s >> 64;
        }
        let mut idx = shift + src.len();
        while carry > 0 {
            let s = (dst[idx] as u128) + carry;
            dst[idx] = s as u64;
            carry = s >> 64;
            idx += 1;
        }
    }

    fn div_rem_u64_mag(a: &[u64], d: u64) -> (Vec<u64>, u64) {
        let mut q = vec![0u64; a.len()];
        let mut rem = 0u128;
        let dv = d as u128;
        for i in (0..a.len()).rev() {
            let cur = (rem << 64) | (a[i] as u128);
            q[i] = (cur / dv) as u64;
            rem = cur % dv;
        }
        while q.last() == Some(&0) {
            q.pop();
        }
        (q, rem as u64)
    }

    /// Knuth Algorithm D division of unsigned magnitudes: returns (quotient, remainder).
    fn div_rem_mag(u: &[u64], v: &[u64]) -> (Vec<u64>, Vec<u64>) {
        assert!(!v.is_empty(), "division by zero");
        match Self::cmp_mag(u, v) {
            Ordering::Less => return (Vec::new(), u.to_vec()),
            Ordering::Equal => return (vec![1], Vec::new()),
            Ordering::Greater => {}
        }
        if v.len() == 1 {
            let (q, r) = Self::div_rem_u64_mag(u, v[0]);
            let rv = if r == 0 { Vec::new() } else { vec![r] };
            return (q, rv);
        }

        let n = v.len();
        let m = u.len() - n;
        let shift = v[n - 1].leading_zeros();

        // Normalize divisor and dividend
        let mut vn = vec![0u64; n];
        if shift > 0 {
            for i in (1..n).rev() {
                vn[i] = (v[i] << shift) | (v[i - 1] >> (64 - shift));
            }
            vn[0] = v[0] << shift;
        } else {
            vn.copy_from_slice(v);
        }

        let mut un = vec![0u64; u.len() + 1];
        if shift > 0 {
            un[u.len()] = u[u.len() - 1] >> (64 - shift);
            for i in (1..u.len()).rev() {
                un[i] = (u[i] << shift) | (u[i - 1] >> (64 - shift));
            }
            un[0] = u[0] << shift;
        } else {
            un[..u.len()].copy_from_slice(u);
        }

        let mut q = vec![0u64; m + 1];
        let b: u128 = 1u128 << 64;
        let vn1 = vn[n - 1] as u128;
        let vn2 = vn[n - 2] as u128;

        for j in (0..=m).rev() {
            let ujn = un[j + n] as u128;
            let ujn1 = un[j + n - 1] as u128;
            let ujn2 = un[j + n - 2] as u128;
            let num = (ujn << 64) | ujn1;
            let mut qhat = num / vn1;
            let mut rhat = num % vn1;
            while qhat >= b || qhat * vn2 > (rhat << 64) + ujn2 {
                qhat -= 1;
                rhat += vn1;
                if rhat >= b {
                    break;
                }
            }

            // Multiply and subtract: un[j..=j+n] -= qhat * vn[0..n]
            let mut borrow = 0i128;
            let mut k = 0u128;
            for i in 0..n {
                let p = qhat * (vn[i] as u128) + k;
                k = p >> 64;
                let p_lo = p as u64;
                let t = (un[j + i] as i128) - (p_lo as i128) - borrow;
                if t < 0 {
                    un[j + i] = (t + (1i128 << 64)) as u64;
                    borrow = 1;
                } else {
                    un[j + i] = t as u64;
                    borrow = 0;
                }
            }
            let t = (un[j + n] as i128) - (k as i128) - borrow;
            if t < 0 {
                // Add back
                un[j + n] = (t + (1i128 << 64)) as u64;
                qhat -= 1;
                let mut carry = 0u128;
                for i in 0..n {
                    let s = (un[j + i] as u128) + (vn[i] as u128) + carry;
                    un[j + i] = s as u64;
                    carry = s >> 64;
                }
                un[j + n] = un[j + n].wrapping_add(carry as u64);
            } else {
                un[j + n] = t as u64;
            }
            q[j] = qhat as u64;
        }

        // Unnormalize remainder
        let mut r = vec![0u64; n];
        if shift > 0 {
            for i in 0..n - 1 {
                r[i] = (un[i] >> shift) | (un[i + 1] << (64 - shift));
            }
            r[n - 1] = un[n - 1] >> shift;
        } else {
            r.copy_from_slice(&un[..n]);
        }

        while q.last() == Some(&0) {
            q.pop();
        }
        while r.last() == Some(&0) {
            r.pop();
        }
        (q, r)
    }

    /// Checked truncating division & remainder (returns Err on zero divisor).
    pub fn div_rem(&self, other: &Self) -> Result<(Self, Self), &'static str> {
        if other.is_zero() {
            return Err("division by zero");
        }
        let (q_limbs, r_limbs) = Self::div_rem_mag(&self.limbs, &other.limbs);
        let q_neg = (self.neg ^ other.neg) && !q_limbs.is_empty();
        let r_neg = self.neg && !r_limbs.is_empty();
        Ok((
            Self {
                neg: q_neg,
                limbs: q_limbs,
            },
            Self {
                neg: r_neg,
                limbs: r_limbs,
            },
        ))
    }

    pub fn pow(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut acc = Self::one();
        while exp > 0 {
            if exp & 1 == 1 {
                acc = &acc * &base;
            }
            exp >>= 1;
            if exp > 0 {
                base = &base * &base;
            }
        }
        acc
    }

    pub fn to_str_radix(&self, radix: u32) -> String {
        assert!((2..=36).contains(&radix), "invalid radix {radix} (expected 2..=36)");
        if self.is_zero() {
            return "0".to_owned();
        }
        if radix.is_power_of_two() {
            return self.to_str_packed(radix);
        }
        const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let r = radix as u64;
        let mut chunk_base = r;
        let mut chunk_width = 1usize;
        while let Some(next) = chunk_base.checked_mul(r) {
            chunk_base = next;
            chunk_width += 1;
        }
        let mut out = String::new();
        if self.neg {
            out.push('-');
        }
        if self.limbs.len() >= 32 {
            // Divide-and-conquer radix conversion: O(M(n) log n).
            let mut pows: Vec<(usize, BigInt)> = vec![(chunk_width, BigInt::from_u64(chunk_base))];
            loop {
                let (w, last) = pows.last().unwrap();
                if last.limbs.len() * 2 > self.limbs.len() {
                    break;
                }
                let next_w = w * 2;
                let next_p = last * last;
                pows.push((next_w, next_p));
            }
            let abs_val = self.abs();
            Self::write_dc_radix(&abs_val, &pows, pows.len() - 1, radix, chunk_base, chunk_width, false, &mut out);
            return out;
        }
        Self::write_small_radix(&self.limbs, radix, chunk_base, chunk_width, None, &mut out, DIGITS);
        out
    }

    fn to_str_packed(&self, radix: u32) -> String {
        const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
        let bits = radix.trailing_zeros() as usize;
        let mask = (1u64 << bits) - 1;
        let total_bits = (self.limbs.len() - 1) * 64 + (64 - self.limbs.last().unwrap().leading_zeros() as usize);
        let num_digits = total_bits.div_ceil(bits);
        let mut buf = Vec::with_capacity(num_digits + usize::from(self.neg));
        if self.neg {
            buf.push(b'-');
        }
        for i in (0..num_digits).rev() {
            let bit_pos = i * bits;
            let limb_idx = bit_pos / 64;
            let bit_off = bit_pos % 64;
            let mut val = self.limbs[limb_idx] >> bit_off;
            if bit_off + bits > 64 && limb_idx + 1 < self.limbs.len() {
                val |= self.limbs[limb_idx + 1] << (64 - bit_off);
            }
            buf.push(DIGITS[(val & mask) as usize]);
        }
        String::from_utf8(buf).expect("ASCII radix digits")
    }

    #[allow(clippy::too_many_arguments)]
    fn write_dc_radix(
        n: &BigInt,
        pows: &[(usize, BigInt)],
        level: usize,
        radix: u32,
        chunk_base: u64,
        chunk_width: usize,
        pad_to_width: bool,
        out: &mut String,
    ) {
        const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
        if n.limbs.len() < 32 || level == 0 {
            let expected = if pad_to_width { Some(pows[level].0 * 2) } else { None };
            Self::write_small_radix(&n.limbs, radix, chunk_base, chunk_width, expected, out, DIGITS);
            return;
        }
        let (half_digits, ref split_pow) = pows[level];
        if Self::cmp_mag(&n.limbs, &split_pow.limbs) == Ordering::Less {
            if pad_to_width {
                for _ in 0..half_digits {
                    out.push('0');
                }
            }
            Self::write_dc_radix(n, pows, level - 1, radix, chunk_base, chunk_width, pad_to_width, out);
            return;
        }
        let (q, r) = n.div_rem(split_pow).expect("non-zero radix power");
        let prev_len = out.len();
        Self::write_dc_radix(&q, pows, level - 1, radix, chunk_base, chunk_width, pad_to_width, out);
        // Ensure the low half has exactly `half_digits` digits.
        let r_start = out.len();
        Self::write_dc_radix(&r, pows, level - 1, radix, chunk_base, chunk_width, true, out);
        let written = out.len() - r_start;
        if written < half_digits {
            let pad = "0".repeat(half_digits - written);
            out.insert_str(r_start, &pad);
        } else if written > half_digits && !pad_to_width && prev_len == r_start {
            // Unreachable since r < radix^half_digits, kept defensive.
        }
    }

    fn write_small_radix(
        limbs: &[u64],
        radix: u32,
        chunk_base: u64,
        chunk_width: usize,
        pad_width: Option<usize>,
        out: &mut String,
        digits: &[u8; 36],
    ) {
        let mut cur = limbs.to_vec();
        let mut chunks = Vec::new();
        while !cur.is_empty() {
            let (q, r) = Self::div_rem_u64_mag(&cur, chunk_base);
            chunks.push(r);
            cur = q;
        }
        let mut local = Vec::new();
        if chunks.is_empty() {
            local.push(b'0');
        } else {
            let r = radix as u64;
            for (idx, &c) in chunks.iter().rev().enumerate() {
                let mut v = c;
                let mut tmp = [b'0'; 64];
                let mut len = 0usize;
                if v == 0 {
                    tmp[0] = b'0';
                    len = 1;
                } else {
                    while v > 0 {
                        tmp[len] = digits[(v % r) as usize];
                        v /= r;
                        len += 1;
                    }
                }
                if idx > 0 {
                    for _ in len..chunk_width {
                        local.push(b'0');
                    }
                }
                for i in (0..len).rev() {
                    local.push(tmp[i]);
                }
            }
        }
        if let Some(target) = pad_width {
            if local.len() < target {
                for _ in 0..(target - local.len()) {
                    out.push('0');
                }
            }
        }
        out.push_str(std::str::from_utf8(&local).expect("ASCII radix digits"));
    }
}

impl Ord for BigInt {
    fn cmp(&self, other: &Self) -> Ordering {
        match (self.neg, other.neg) {
            (true, false) => Ordering::Less,
            (false, true) => Ordering::Greater,
            (false, false) => Self::cmp_mag(&self.limbs, &other.limbs),
            (true, true) => Self::cmp_mag(&other.limbs, &self.limbs),
        }
    }
}

impl PartialOrd for BigInt {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Neg for &BigInt {
    type Output = BigInt;
    fn neg(self) -> BigInt {
        if self.is_zero() {
            BigInt::zero()
        } else {
            BigInt {
                neg: !self.neg,
                limbs: self.limbs.clone(),
            }
        }
    }
}

impl Neg for BigInt {
    type Output = BigInt;
    fn neg(mut self) -> BigInt {
        if !self.is_zero() {
            self.neg = !self.neg;
        }
        self
    }
}

impl Add for &BigInt {
    type Output = BigInt;
    fn add(self, rhs: &BigInt) -> BigInt {
        if self.neg == rhs.neg {
            let limbs = BigInt::add_mag(&self.limbs, &rhs.limbs);
            let neg = self.neg && !limbs.is_empty();
            BigInt { neg, limbs }
        } else {
            match BigInt::cmp_mag(&self.limbs, &rhs.limbs) {
                Ordering::Equal => BigInt::zero(),
                Ordering::Greater => BigInt {
                    neg: self.neg,
                    limbs: BigInt::sub_mag(&self.limbs, &rhs.limbs),
                },
                Ordering::Less => BigInt {
                    neg: rhs.neg,
                    limbs: BigInt::sub_mag(&rhs.limbs, &self.limbs),
                },
            }
        }
    }
}

impl Sub for &BigInt {
    type Output = BigInt;
    fn sub(self, rhs: &BigInt) -> BigInt {
        self + &(-rhs)
    }
}

impl Mul for &BigInt {
    type Output = BigInt;
    fn mul(self, rhs: &BigInt) -> BigInt {
        let limbs = BigInt::mul_mag(&self.limbs, &rhs.limbs);
        let neg = (self.neg ^ rhs.neg) && !limbs.is_empty();
        BigInt { neg, limbs }
    }
}

impl Div for &BigInt {
    type Output = BigInt;
    fn div(self, rhs: &BigInt) -> BigInt {
        self.div_rem(rhs).expect("BigInt division by zero").0
    }
}

impl Rem for &BigInt {
    type Output = BigInt;
    fn rem(self, rhs: &BigInt) -> BigInt {
        self.div_rem(rhs).expect("BigInt remainder by zero").1
    }
}

impl Shl<usize> for &BigInt {
    type Output = BigInt;
    fn shl(self, bits: usize) -> BigInt {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        let mut out = vec![0u64; word_shift + self.limbs.len() + 1];
        if bit_shift == 0 {
            out[word_shift..word_shift + self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for (i, &l) in self.limbs.iter().enumerate() {
                out[word_shift + i] = (l << bit_shift) | carry;
                carry = l >> (64 - bit_shift);
            }
            out[word_shift + self.limbs.len()] = carry;
        }
        let mut res = BigInt {
            neg: self.neg,
            limbs: out,
        };
        res.normalize();
        res
    }
}

impl Shr<usize> for &BigInt {
    type Output = BigInt;
    fn shr(self, bits: usize) -> BigInt {
        if self.is_zero() || bits == 0 {
            return self.clone();
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        if word_shift >= self.limbs.len() {
            return if self.neg { BigInt::from_i64(-1) } else { BigInt::zero() };
        }
        // Two's-complement arithmetic right shift: floor(self / 2^bits).
        // For negative numbers, floor(-M / 2^bits) = -(floor(M / 2^bits) + [any shifted-out bit != 0]).
        let mut shifted_out_nonzero = false;
        if self.neg {
            for &l in &self.limbs[..word_shift] {
                if l != 0 {
                    shifted_out_nonzero = true;
                    break;
                }
            }
            if !shifted_out_nonzero && bit_shift > 0 {
                let mask = (1u64 << bit_shift) - 1;
                if (self.limbs[word_shift] & mask) != 0 {
                    shifted_out_nonzero = true;
                }
            }
        }
        let mut out = vec![0u64; self.limbs.len() - word_shift];
        if bit_shift == 0 {
            out.copy_from_slice(&self.limbs[word_shift..]);
        } else {
            for i in 0..out.len() {
                let lo = self.limbs[word_shift + i] >> bit_shift;
                let hi = self
                    .limbs
                    .get(word_shift + i + 1)
                    .map(|&v| v << (64 - bit_shift))
                    .unwrap_or(0);
                out[i] = lo | hi;
            }
        }
        if self.neg && shifted_out_nonzero {
            let mut carry = 1u64;
            for limb in &mut out {
                let (sum, ovf) = limb.overflowing_add(carry);
                *limb = sum;
                carry = if ovf { 1 } else { 0 };
                if carry == 0 {
                    break;
                }
            }
            if carry != 0 {
                out.push(carry);
            }
        }
        let mut res = BigInt {
            neg: self.neg,
            limbs: out,
        };
        res.normalize();
        res
    }
}

impl fmt::Display for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_str_radix(10))
    }
}

impl fmt::Debug for BigInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}n", self.to_str_radix(10))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bigint_arithmetic_and_knuth_div() {
        let a = BigInt::parse_radix("1234567890123456789012345678901234567890", 10).unwrap();
        let b = BigInt::parse_radix("98765432109876543210987654321", 10).unwrap();
        let prod = &a * &b;
        let (q, r) = prod.div_rem(&b).unwrap();
        assert_eq!(q, a);
        assert!(r.is_zero());

        let (q2, r2) = (&(&a * &b) + &BigInt::from_i64(42)).div_rem(&b).unwrap();
        assert_eq!(q2, a);
        assert_eq!(r2, BigInt::from_i64(42));

        // Signed truncation toward zero
        let neg7 = BigInt::from_i64(-7);
        let pos3 = BigInt::from_i64(3);
        let (qs, rs) = neg7.div_rem(&pos3).unwrap();
        assert_eq!(qs, BigInt::from_i64(-2));
        assert_eq!(rs, BigInt::from_i64(-1));
    }

    #[test]
    fn bigint_karatsuba_large() {
        let x = BigInt::from_u64(3).pow(500);
        let y = BigInt::from_u64(7).pow(400);
        let z = &x * &y;
        let (q, r) = z.div_rem(&y).unwrap();
        assert_eq!(q, x);
        assert!(r.is_zero());
    }

    #[test]
    fn packed_radices_cross_limb_boundaries_without_losing_digits() {
        for (radix, digits) in [
            (2, "100011_0000000000000000000000000000000000000000000000000000000000000001"),
            (4, "30013221203012000000000000000000001"),
            (8, "123456701234567012345671"),
            (16, "fedc_ba98_7654_3211"),
            (16, "10000000000000001"),
            (32, "u123456789av3o"),
            (36, "v7pw9m9cxz0123w5"),
        ] {
            let expected = u128::from_str_radix(&digits.replace('_', ""), radix).unwrap();
            assert_eq!(BigInt::parse_radix(digits, radix).unwrap().to_string(), expected.to_string());
            assert_eq!(BigInt::parse_radix(&format!("-{digits}"), radix).unwrap().to_string(), format!("-{expected}"));
        }
        assert_eq!(BigInt::parse_radix("-000_000", 16).unwrap(), BigInt::zero());
        assert!(BigInt::parse_radix("+___", 32).is_err());
    }
}
