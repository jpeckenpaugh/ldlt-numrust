//! Minimal `no_std`, dependency-free IEEE-754 float kernels.
//!
//! `core` does not expose `floor`, `sqrt`, `powf`, or `fmod`, so the ufunc
//! kernels implement the small subset needed here with bit-level operations
//! and ordinary arithmetic. Exact special cases (`NaN`, `±inf`, `±0`) follow
//! NumPy 2.5.5's `loops_utils.h.src` / `loops.c.src` conventions; general
//! `pow`/`sqrt` may differ from platform libm by at most a few ULPs (the oracle
//! marks those operations as tolerance/same-platform checks).

#[inline]
pub(crate) fn f64_signbit(x: f64) -> bool {
    (x.to_bits() & 0x8000_0000_0000_0000) != 0
}

#[inline]
pub(crate) fn f64_is_nan(x: f64) -> bool {
    let bits = x.to_bits();
    (bits & 0x7ff0_0000_0000_0000) == 0x7ff0_0000_0000_0000 && (bits & 0x000f_ffff_ffff_ffff) != 0
}

#[inline]
pub(crate) fn f64_is_inf(x: f64) -> bool {
    (x.to_bits() & 0x7fff_ffff_ffff_ffff) == 0x7ff0_0000_0000_0000
}

#[inline]
pub(crate) fn f64_is_finite(x: f64) -> bool {
    (x.to_bits() & 0x7ff0_0000_0000_0000) != 0x7ff0_0000_0000_0000
}

#[inline]
pub(crate) fn f32_signbit(x: f32) -> bool {
    (x.to_bits() & 0x8000_0000) != 0
}

#[inline]
pub(crate) fn f32_is_nan(x: f32) -> bool {
    let bits = x.to_bits();
    (bits & 0x7f80_0000) == 0x7f80_0000 && (bits & 0x007f_ffff) != 0
}

#[inline]
pub(crate) fn f32_is_inf(x: f32) -> bool {
    (x.to_bits() & 0x7fff_ffff) == 0x7f80_0000
}

#[inline]
pub(crate) fn f32_is_finite(x: f32) -> bool {
    (x.to_bits() & 0x7f80_0000) != 0x7f80_0000
}

#[inline]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline]
pub(crate) fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

pub(crate) fn trunc_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exp >= 52 {
        return x;
    }
    if exp < 0 {
        return f64::from_bits(bits & 0x8000_0000_0000_0000);
    }
    let frac_bits = (52 - exp) as u32;
    let mask = (1u64 << frac_bits) - 1;
    f64::from_bits(bits & !mask)
}

pub(crate) fn floor_f64(x: f64) -> f64 {
    let t = trunc_f64(x);
    if t == x {
        t
    } else if x < 0.0 {
        t - 1.0
    } else {
        t
    }
}

pub(crate) fn trunc_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    if exp >= 23 {
        return x;
    }
    if exp < 0 {
        return f32::from_bits(bits & 0x8000_0000);
    }
    let frac_bits = (23 - exp) as u32;
    let mask = (1u32 << frac_bits) - 1;
    f32::from_bits(bits & !mask)
}

pub(crate) fn floor_f32(x: f32) -> f32 {
    let t = trunc_f32(x);
    if t == x {
        t
    } else if x < 0.0 {
        t - 1.0
    } else {
        t
    }
}

pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if f64_is_nan(x) || x == 0.0 {
        return x;
    }
    if f64_signbit(x) {
        return f64::NAN;
    }
    if f64_is_inf(x) {
        return x;
    }
    let bits = x.to_bits();
    let mut y = f64::from_bits((bits >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..6 {
        y = 0.5 * (y + x / y);
    }
    // One correction pass against the rounded square.
    let sq = y * y;
    if sq > x {
        let prev = f64::from_bits(y.to_bits() - 1);
        if prev > 0.0 && prev * prev >= x {
            return prev;
        }
    } else if sq < x {
        let next = f64::from_bits(y.to_bits() + 1);
        if next * next <= x {
            return next;
        }
    }
    y
}

pub(crate) fn sqrt_f32(x: f32) -> f32 {
    if f32_is_nan(x) || x == 0.0 {
        return x;
    }
    if f32_signbit(x) {
        return f32::NAN;
    }
    if f32_is_inf(x) {
        return x;
    }
    let mut y = sqrt_f64(x as f64) as f32;
    let sq = y * y;
    if sq > x {
        let prev = f32::from_bits(y.to_bits() - 1);
        if prev > 0.0 && prev * prev >= x {
            y = prev;
        }
    } else if sq < x {
        let next = f32::from_bits(y.to_bits() + 1);
        if next * next <= x {
            y = next;
        }
    }
    y
}

/// Exact `fmod` (truncating remainder) via binary scaling and exact subtraction.
pub(crate) fn fmod_f64(a: f64, b: f64) -> f64 {
    if b == 0.0 || f64_is_nan(a) || f64_is_nan(b) || f64_is_inf(a) {
        return f64::NAN;
    }
    if f64_is_inf(b) || a == 0.0 {
        return a;
    }
    let neg = f64_signbit(a) ^ f64_signbit(b);
    let y = abs_f64(b);
    let mut x = abs_f64(a);
    if x < y {
        return if neg { -x } else { x };
    }
    while x >= y {
        let mut s = y;
        let half_x = x * 0.5;
        while s <= half_x {
            s += s;
        }
        x -= s;
    }
    if x == 0.0 {
        0.0
    } else if neg {
        -x
    } else {
        x
    }
}

pub(crate) fn remainder_f64(a: f64, b: f64) -> f64 {
    if b == 0.0 || f64_is_nan(a) || f64_is_nan(b) || f64_is_inf(a) {
        return f64::NAN;
    }
    if f64_is_inf(b) {
        return a;
    }
    let r = fmod_f64(a, b);
    if r == 0.0 {
        return if f64_signbit(b) { -0.0 } else { 0.0 };
    }
    if (r < 0.0) != (b < 0.0) {
        r + b
    } else {
        r
    }
}

pub(crate) fn floor_divide_f64(a: f64, b: f64) -> f64 {
    if b == 0.0 {
        return a / b;
    }
    let r = remainder_f64(a, b);
    floor_f64((a - r) / b)
}

pub(crate) fn remainder_f32(a: f32, b: f32) -> f32 {
    if f32_is_inf(b) && f32_is_finite(a) {
        return a;
    }
    remainder_f64(a as f64, b as f64) as f32
}

pub(crate) fn floor_divide_f32(a: f32, b: f32) -> f32 {
    if b == 0.0 {
        return a / b;
    }
    let r = remainder_f32(a, b);
    floor_f32((a - r) / b)
}

fn ln2_f64() -> f64 {
    f64::from_bits(0x3fe6_2e42_fee4_6abe)
}

fn log_f64(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > f64::from_bits(0x3ff6_a09e_667f_3bcd) {
        m *= 0.5;
        exp += 1;
    }
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let mut term = z;
    let mut sum = z;
    for k in 1..=14 {
        term *= z2;
        sum += term / ((2 * k + 1) as f64);
    }
    2.0 * sum + (exp as f64) * ln2_f64()
}

fn exp_f64(x: f64) -> f64 {
    if f64_is_nan(x) {
        return x;
    }
    if x > 709.782_712_893_384 {
        return f64::INFINITY;
    }
    if x < -745.133_219_101_942 {
        return 0.0;
    }
    let k = if x >= 0.0 {
        (x / ln2_f64() + 0.5) as i32
    } else {
        (x / ln2_f64() - 0.5) as i32
    };
    let r = x - (k as f64) * ln2_f64();
    let mut term = 1.0;
    let mut sum = 1.0;
    for i in 1..=18 {
        term *= r / (i as f64);
        sum += term;
    }
    // Scale by 2^k using bit construction; split k to stay in normal range.
    if (-1022..=1023).contains(&k) {
        sum * f64::from_bits(((k + 1023) as u64) << 52)
    } else if k > 1023 {
        sum * f64::from_bits((2046u64) << 52) * f64::from_bits(((k - 1023) as u64) << 52)
    } else {
        sum * f64::from_bits(1u64 << 52) * f64::from_bits(((k + 1074) as u64) << 52)
    }
}

fn is_odd_integer(y: f64) -> bool {
    if !f64_is_finite(y) || trunc_f64(y) != y {
        return false;
    }
    if abs_f64(y) < 9_007_199_254_740_992.0 {
        let n = y as i64;
        (n & 1) != 0
    } else {
        false
    }
}

fn pow_positive_f64(x: f64, y: f64) -> f64 {
    if y == trunc_f64(y) && abs_f64(y) < 1.0e9 {
        let neg = y < 0.0;
        let mut n = abs_f64(y) as u64;
        let mut result = 1.0f64;
        let mut base = x;
        while n > 0 {
            if (n & 1) == 1 {
                result *= base;
            }
            n >>= 1;
            if n > 0 {
                base *= base;
            }
        }
        if neg {
            1.0 / result
        } else {
            result
        }
    } else {
        exp_f64(y * log_f64(x))
    }
}

pub(crate) fn pow_f64(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if f64_is_nan(x) || f64_is_nan(y) {
        return f64::NAN;
    }
    if x == 0.0 {
        let odd = is_odd_integer(y);
        let neg_sign = f64_signbit(x) && odd;
        if y > 0.0 {
            return if neg_sign { -0.0 } else { 0.0 };
        }
        return if neg_sign {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if x < 0.0 {
        if trunc_f64(y) != y || !f64_is_finite(y) {
            return f64::NAN;
        }
        let mag = pow_positive_f64(-x, y);
        if is_odd_integer(y) {
            -mag
        } else {
            mag
        }
    } else {
        pow_positive_f64(x, y)
    }
}

pub(crate) fn pow_f32(x: f32, y: f32) -> f32 {
    // Integer exponents are evaluated in f32 to preserve single-precision
    // rounding for the common case; other exponents use the f64 kernel.
    if y == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if f32_is_nan(x) || f32_is_nan(y) {
        return f32::NAN;
    }
    if y == trunc_f32(y) && abs_f64(y as f64) < 1.0e6 {
        let neg = y < 0.0;
        let mut n = abs_f64(y as f64) as u64;
        let mut result = 1.0f32;
        let mut base = x;
        while n > 0 {
            if (n & 1) == 1 {
                result *= base;
            }
            n >>= 1;
            if n > 0 {
                base *= base;
            }
        }
        return if neg { 1.0 / result } else { result };
    }
    pow_f64(x as f64, y as f64) as f32
}
