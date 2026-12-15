//! Small double-double arithmetic helpers used to keep pure-Rust elementary
//! functions within a few ULP without relying on `std` or platform libm.
//!
//! All operations are built from ordinary IEEE-754 arithmetic and `f64::mul_add`
//! (available in `core`); no external crates or `unsafe` are used.

#[derive(Clone, Copy, Debug)]
pub(crate) struct Dd(pub(crate) f64, pub(crate) f64);

impl Dd {
    pub(crate) const ONE: Dd = Dd(1.0, 0.0);

    #[inline]
    pub(crate) fn to_f64(self) -> f64 {
        self.0 + self.1
    }
}

#[inline]
pub(crate) fn two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    Dd(s, e)
}

#[inline]
pub(crate) fn quick_two_sum(a: f64, b: f64) -> Dd {
    let s = a + b;
    let e = b - (s - a);
    Dd(s, e)
}

/// Split an `f64` into two parts with at most 26 significant bits each.
/// Bit masking avoids Dekker's scaling multiplication overflowing on large
/// operands.
#[inline]
fn split(a: f64) -> (f64, f64) {
    let bits = a.to_bits();
    let hi = f64::from_bits(bits & 0xffff_ffff_f800_0000u64);
    let lo = a - hi;
    (hi, lo)
}

#[inline]
pub(crate) fn two_prod(a: f64, b: f64) -> Dd {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    let e = ((ah * bh - p) + ah * bl + al * bh) + al * bl;
    Dd(p, e)
}

#[inline]
pub(crate) fn dd_add(a: Dd, b: Dd) -> Dd {
    let s = two_sum(a.0, b.0);
    let e = s.1 + a.1 + b.1;
    quick_two_sum(s.0, e)
}

#[inline]
pub(crate) fn dd_sub(a: Dd, b: Dd) -> Dd {
    dd_add(a, Dd(-b.0, -b.1))
}

#[inline]
pub(crate) fn dd_neg(a: Dd) -> Dd {
    Dd(-a.0, -a.1)
}

pub(crate) fn dd_mul(a: Dd, b: Dd) -> Dd {
    let p = two_prod(a.0, b.0);
    let e = p.1 + a.0 * b.1 + a.1 * b.0;
    quick_two_sum(p.0, e)
}

pub(crate) fn dd_div(a: Dd, b: Dd) -> Dd {
    let q1 = a.0 / b.0;
    let r = dd_sub(a, dd_mul(b, Dd(q1, 0.0)));
    let q2 = r.0 / b.0;
    let r2 = dd_sub(r, dd_mul(b, Dd(q2, 0.0)));
    let q3 = r2.0 / b.0;
    let s = two_sum(q1, q2);
    dd_add(s, Dd(q3, 0.0))
}

/// Multiply a double-double by a small/medium `f64` accurately.
#[inline]
pub(crate) fn dd_mul_f64(a: Dd, b: f64) -> Dd {
    dd_mul(a, Dd(b, 0.0))
}

/// Exact power of two in the normal range, or subnormal down to `2^-1074`.
pub(crate) fn pow2(e: i32) -> f64 {
    if (-1022..=1023).contains(&e) {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else if e >= -1074 {
        if e >= 0 {
            f64::INFINITY
        } else {
            f64::from_bits(1u64 << (e + 1074))
        }
    } else if e > 1023 {
        f64::INFINITY
    } else {
        0.0
    }
}

/// Scale a double-double by `2^n`, keeping the two components as long as the
/// result remains representable in normal range (used for internal helpers).
pub(crate) fn dd_scale_pow2(d: Dd, mut n: i32) -> Dd {
    if n == 0 || (d.0 == 0.0 && d.1 == 0.0) {
        return d;
    }
    let mut hi = d.0;
    let mut lo = d.1;
    while n > 1023 {
        let p = pow2(1023);
        hi *= p;
        lo *= p;
        n -= 1023;
    }
    while n < -1022 {
        let p = pow2(-1000);
        hi *= p;
        lo *= p;
        n += 1000;
    }
    let p = pow2(n);
    hi *= p;
    lo *= p;
    quick_two_sum(hi, lo)
}

/// Round `d * 2^n` to `f64`, handling subnormal scaling and overflow.
pub(crate) fn ldexp_dd(d: Dd, n: i32) -> f64 {
    if d.0.is_nan() || d.1.is_nan() {
        return f64::NAN;
    }
    if d.0 == 0.0 && d.1 == 0.0 {
        return 0.0;
    }
    if (-1022..=1023).contains(&n) {
        let sum = d.0 + d.1;
        return sum * pow2(n);
    }
    if n > 1023 {
        let mut hi = d.0;
        let mut lo = d.1;
        let mut rem = n;
        if rem > 1023 {
            let p = pow2(1023);
            hi *= p;
            lo *= p;
            rem -= 1023;
            if !hi.is_finite() {
                return if hi < 0.0 {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
        }
        if rem > 1023 {
            let p = pow2(1023);
            hi *= p;
            lo *= p;
            rem -= 1023;
        }
        let sum = hi + lo;
        return sum * pow2(rem);
    }
    // Subnormal result: bring the value into normal range first, then scale down.
    let p = pow2(n + 1000);
    let hi = d.0 * p;
    let lo = d.1 * p;
    if !hi.is_finite() {
        return if hi < 0.0 {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    (hi + lo) * pow2(-1000)
}
