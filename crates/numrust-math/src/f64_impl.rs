//! Pure-Rust `f64` elementary functions.
//!
//! Reference: NumPy 2.5.5 math ufuncs (`numpy/_core/src/umath/loops.c.src`,
//! `loops_math.dispatch.c.src`, `npy_math.c.src`) and `tools/numpy_oracle/
//! vectors/MATH_FUNCTIONS.md`. Exact IEEE operations are bit-exact; the
//! transcendental functions are computed with double-double range reduction and
//! polynomials and land within the oracle's 4 ULP bound.

use crate::dd::{
    dd_add, dd_div, dd_mul, dd_mul_f64, dd_neg, dd_scale_pow2, dd_sub, ldexp_dd, pow2, two_prod, Dd,
};

// ---------------------------------------------------------------------------
// Constants (split into multiple doubles from high-precision values)
// ---------------------------------------------------------------------------

const PI_HI: f64 = f64::from_bits(0x400921fb54442d18);
const PI_LO: f64 = f64::from_bits(0x3ca1a62633145c07);
const PI_LO2: f64 = f64::from_bits(0xb92f1976b7ed8fbc);
const PI2_HI: f64 = f64::from_bits(0x3ff921fb54442d18);
const PI2_LO: f64 = f64::from_bits(0x3c91a62633145c07);
const PI4_DD: Dd = Dd(
    f64::from_bits(0x3fe921fb54442d18),
    f64::from_bits(0x3c81a62633145c07),
);
const PI2_DD: Dd = Dd(PI2_HI, PI2_LO);
const LN2_HI: f64 = f64::from_bits(0x3fe62e42fefa39ef);
const LN2_LO: f64 = f64::from_bits(0x3c7abc9e3b39803f);
const LN2_DD: Dd = Dd(LN2_HI, LN2_LO);
const LN10_HI: f64 = f64::from_bits(0x40026bb1bbb55516);
const LN10_LO: f64 = f64::from_bits(0xbcaf48ad494ea3e9);
const LN10_DD: Dd = Dd(LN10_HI, LN10_LO);
const SQRT2_HI: f64 = f64::from_bits(0x3ff6a09e667f3bcd);
const INV_LN2: f64 = f64::from_bits(0x3ff71547652b82fe);
const DEG2RAD: f64 = f64::from_bits(0x3f91df46a2529d39);
const RAD2DEG: f64 = f64::from_bits(0x404ca5dc1a63c1f8);
const PI2_PARTS: [f64; 8] = [
    f64::from_bits(0x3ff921fb54442d18),
    f64::from_bits(0x3c91a62633145c07),
    f64::from_bits(0xb91f1976b7ed8fbc),
    f64::from_bits(0x35b4cf98e804177d),
    f64::from_bits(0x32531d89cd9128a5),
    f64::from_bits(0x2eb0f31c6809bbdf),
    f64::from_bits(0x2b4519b3cd3a431b),
    f64::from_bits(0x27d8158536f92f8a),
];

const MANT_MASK: u64 = 0x000f_ffff_ffff_ffff;
const SIGN_MASK: u64 = 0x8000_0000_0000_0000;

#[inline]
pub(crate) fn signbit(x: f64) -> bool {
    (x.to_bits() & SIGN_MASK) != 0
}

#[inline]
pub(crate) fn is_nan(x: f64) -> bool {
    x.is_nan()
}

#[inline]
fn is_inf(x: f64) -> bool {
    (x.to_bits() & 0x7fff_ffff_ffff_ffff) == 0x7ff0_0000_0000_0000
}

#[inline]
fn is_finite(x: f64) -> bool {
    (x.to_bits() & 0x7ff0_0000_0000_0000) != 0x7ff0_0000_0000_0000
}

#[inline]
fn copy_sign(mag: f64, sign: f64) -> f64 {
    f64::from_bits((mag.to_bits() & !SIGN_MASK) | (sign.to_bits() & SIGN_MASK))
}

#[inline]
fn is_odd_integer(y: f64) -> bool {
    if !is_finite(y) || trunc(y) != y || y == 0.0 {
        return false;
    }
    if y.abs() >= 9_007_199_254_740_992.0 {
        return false;
    }
    let n = y as i64;
    (n & 1) != 0
}

// ---------------------------------------------------------------------------
// Exact functions
// ---------------------------------------------------------------------------

pub fn abs(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & !SIGN_MASK)
}

pub fn sign(x: f64) -> f64 {
    if is_nan(x) {
        f64::NAN
    } else if x == 0.0 {
        0.0
    } else if x > 0.0 {
        1.0
    } else {
        -1.0
    }
}

pub fn reciprocal(x: f64) -> f64 {
    1.0 / x
}

pub fn square(x: f64) -> f64 {
    x * x
}

pub fn copysign(x: f64, y: f64) -> f64 {
    copy_sign(x, y)
}

pub fn trunc(x: f64) -> f64 {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exp >= 52 {
        return x;
    }
    if exp < 0 {
        return f64::from_bits(bits & SIGN_MASK);
    }
    let frac_bits = (52 - exp) as u32;
    let mask = (1u64 << frac_bits) - 1;
    f64::from_bits(bits & !mask)
}

pub fn floor(x: f64) -> f64 {
    let t = trunc(x);
    if t == x {
        t
    } else if x < 0.0 {
        t - 1.0
    } else {
        t
    }
}

pub fn ceil(x: f64) -> f64 {
    let t = trunc(x);
    if t == x {
        t
    } else if x > 0.0 {
        t + 1.0
    } else {
        t
    }
}

/// Round to nearest, ties to even, preserving signed zero.
pub fn rint(x: f64) -> f64 {
    let bits = x.to_bits();
    let sign = bits & SIGN_MASK;
    let abs_bits = bits & !SIGN_MASK;
    let exp_field = (abs_bits >> 52) & 0x7ff;
    if exp_field >= 1023 + 52 {
        // Already integral, infinite, or NaN.
        return x;
    }
    if exp_field >= 1023 - 1 {
        let exp = exp_field as i32 - 1023;
        if exp == -1 {
            // 0.5 <= |x| < 1: ties go to even (0), > 0.5 rounds to 1.
            if abs_bits > 0x3fe0_0000_0000_0000 {
                return f64::from_bits(sign | 0x3ff0_0000_0000_0000);
            }
            return f64::from_bits(sign);
        }
        let frac_bits = (52 - exp) as u32;
        let mant = 0x0010_0000_0000_0000u64 | (abs_bits & MANT_MASK);
        let mask = (1u64 << frac_bits) - 1;
        let rem = mant & mask;
        let half = 1u64 << (frac_bits - 1);
        let mut q = mant >> frac_bits;
        if rem > half || (rem == half && (q & 1) != 0) {
            q += 1;
        }
        let val = q as f64;
        return copy_sign(val, f64::from_bits(sign));
    }
    // |x| < 0.5 (including subnormals): round to signed zero.
    f64::from_bits(sign)
}

pub fn deg2rad(x: f64) -> f64 {
    x * DEG2RAD
}

pub fn rad2deg(x: f64) -> f64 {
    x * RAD2DEG
}

/// Correctly rounded square root via 128-bit integer arithmetic.
pub fn sqrt(x: f64) -> f64 {
    if is_nan(x) || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || is_inf(x) {
        return x;
    }
    let bits = x.to_bits();
    let frac = bits & MANT_MASK;
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let (mut mant, e): (u128, i32) = if exp_field == 0 {
        // Subnormal: normalize mantissa to bit 52.
        let mut m = frac;
        let mut e = -1074i32;
        let shift = 52 - (63 - m.leading_zeros() as i32);
        m <<= shift;
        e -= shift;
        (m as u128, e)
    } else {
        ((frac | (1u64 << 52)) as u128, exp_field - 1075)
    };
    let parity = e & 1;
    if parity != 0 {
        mant *= 2;
    }
    let t = (e - parity) / 2;
    // Compute floor(sqrt(mant * 2^52)) == sqrt(mant) * 2^26.
    let a = mant << 52;
    let q = isqrt_u128(a);
    let r = a - q * q;
    let qr = q + u128::from(r > q);
    let k = (127 - mant.leading_zeros() as i32) / 2; // floor(log2(mant))
    let exp_res = k + t + 1023;
    let frac_res = ((qr as u64) - (1u64 << 52)) & ((1u64 << 52) - 1);
    f64::from_bits(((exp_res as u64) << 52) | frac_res)
}

pub(crate) fn isqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let bits = 128 - n.leading_zeros();
    let mut x = 1u128 << bits.div_ceil(2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

pub fn maximum(a: f64, b: f64) -> f64 {
    if is_nan(a) || is_nan(b) {
        return f64::NAN;
    }
    if a > b {
        a
    } else if b > a {
        b
    } else if a == 0.0 && b == 0.0 {
        if signbit(a) && signbit(b) {
            -0.0
        } else {
            0.0
        }
    } else {
        b
    }
}

pub fn minimum(a: f64, b: f64) -> f64 {
    if is_nan(a) || is_nan(b) {
        return f64::NAN;
    }
    if a < b {
        a
    } else if b < a {
        b
    } else if a == 0.0 && b == 0.0 {
        if signbit(a) || signbit(b) {
            -0.0
        } else {
            0.0
        }
    } else {
        b
    }
}

pub fn fmax(a: f64, b: f64) -> f64 {
    if is_nan(a) {
        return b;
    }
    if is_nan(b) {
        return a;
    }
    maximum(a, b)
}

pub fn fmin(a: f64, b: f64) -> f64 {
    if is_nan(a) {
        return b;
    }
    if is_nan(b) {
        return a;
    }
    minimum(a, b)
}

// ---------------------------------------------------------------------------
// Exponential / logarithmic
// ---------------------------------------------------------------------------

const FACT_INV: [f64; 18] = [
    1.0,
    1.0,
    0.5,
    0.16666666666666666,
    0.041666666666666664,
    0.008333333333333333,
    0.001388888888888889,
    0.0001984126984126984,
    0.0000248015873015873,
    0.0000027557319223985893,
    0.0000002755731922398589,
    0.00000002505210838544172,
    0.00000000208767569878681,
    0.00000000016059043836821615,
    0.000000000011470745597729724,
    0.0000000000007647163731819816,
    0.00000000000004779477332387385,
    0.0000000000000028114572543455206,
];

/// Reduce `x` by `n * ln2` and evaluate `exp(r)` in double-double.
fn exp_reduce_poly(x: Dd) -> (Dd, i32) {
    let n = rint(x.0 * INV_LN2) as i32;
    let nf = n as f64;
    let r = dd_sub(x, dd_mul_f64(LN2_DD, nf));
    let mut sum = Dd(FACT_INV[17], 0.0);
    let mut k = 17;
    while k > 0 {
        k -= 1;
        sum = dd_add(Dd(FACT_INV[k], 0.0), dd_mul(sum, r));
    }
    (sum, n)
}

/// exp of a double-double argument, rounded to `f64`.
pub(crate) fn exp_dd(x: Dd) -> f64 {
    if x.0.is_nan() || x.1.is_nan() {
        return f64::NAN;
    }
    if x.0 > 709.782712893384 {
        return f64::INFINITY;
    }
    if x.0 < -745.133219101942 {
        return 0.0;
    }
    let (sum, n) = exp_reduce_poly(x);
    let v = ldexp_dd(sum, n);
    if v == 0.0 && sum.0 > 0.0 {
        0.0
    } else {
        v
    }
}

pub fn exp(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    exp_dd(Dd(x, 0.0))
}

/// exp2 computed via exact integer exponent split and DD exp of `r * ln2`.
pub fn exp2(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return 0.0;
    }
    if x >= 1024.0 {
        return f64::INFINITY;
    }
    if x < -1075.0 {
        return 0.0;
    }
    let k = rint(x);
    let r = x - k;
    let kr = k as i32;
    if r == 0.0 {
        return ldexp_dd(Dd(1.0, 0.0), kr);
    }
    let arg = dd_mul_f64(LN2_DD, r);
    let (sum, n) = exp_reduce_poly(arg);
    ldexp_dd(sum, n + kr)
}

pub fn expm1(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    if x == 0.0 {
        return x;
    }
    if x > 709.782712893384 {
        return f64::INFINITY;
    }
    if x < -40.0 {
        return -1.0;
    }
    if x.abs() < 0.5 {
        let xd = Dd(x, 0.0);
        let mut term = xd;
        let mut sum = xd;
        let mut k = 2;
        while k <= 20 {
            term = dd_div(dd_mul(term, xd), Dd(k as f64, 0.0));
            sum = dd_add(sum, term);
            if term.0 == 0.0 && term.1 == 0.0 {
                break;
            }
            k += 1;
        }
        return sum.to_f64();
    }
    let (sum, n) = exp_reduce_poly(Dd(x, 0.0));
    let scaled = dd_scale_pow2(sum, n);
    dd_sub(scaled, Dd::ONE).to_f64()
}

/// High-precision natural logarithm of a positive finite `f64`.
pub(crate) fn log_dd(x: f64) -> Dd {
    if x <= 0.0 || !is_finite(x) {
        return Dd(f64::NAN, f64::NAN);
    }
    let bits = x.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    if exp_field == 0 {
        // Subnormal: scale by 2^54 exactly and compensate.
        let scaled = x * pow2(54);
        let v = log_dd(scaled);
        return dd_sub(v, dd_mul_f64(LN2_DD, 54.0));
    }
    let mut e = exp_field - 1023;
    let mut m = f64::from_bits((bits & MANT_MASK) | 0x3ff0_0000_0000_0000);
    if m > SQRT2_HI {
        m *= 0.5;
        e += 1;
    }
    let md = Dd(m, 0.0);
    let z = dd_div(dd_sub(md, Dd::ONE), dd_add(md, Dd::ONE));
    let z2 = dd_mul(z, z);
    const TERMS: i32 = 27;
    let last = dd_div(Dd::ONE, Dd((2 * TERMS + 1) as f64, 0.0));
    let mut sum = last;
    let mut k = TERMS - 1;
    while k >= 0 {
        let c = dd_div(Dd::ONE, Dd((2 * k + 1) as f64, 0.0));
        sum = dd_add(c, dd_mul(z2, sum));
        k -= 1;
    }
    let log_m = dd_mul(dd_mul_f64(z, 2.0), sum);
    let e_ln2 = dd_mul_f64(LN2_DD, e as f64);
    dd_add(e_ln2, log_m)
}

pub fn log(x: f64) -> f64 {
    if is_nan(x) || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    log_dd(x).to_f64()
}

pub fn log2(x: f64) -> f64 {
    if is_nan(x) || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    dd_div(log_dd(x), LN2_DD).to_f64()
}

pub fn log10(x: f64) -> f64 {
    if is_nan(x) || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    dd_div(log_dd(x), LN10_DD).to_f64()
}

pub fn log1p(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x < -1.0 || x == f64::NEG_INFINITY {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() < 2.220446049250313e-16 {
        return x;
    }
    if x.abs() <= 0.5 {
        let xd = Dd(x, 0.0);
        let den = dd_add(Dd(2.0, 0.0), xd);
        let z = dd_div(xd, den);
        let z2 = dd_mul(z, z);
        const TERMS: i32 = 20;
        let mut sum = dd_div(Dd::ONE, Dd((2 * TERMS + 1) as f64, 0.0));
        let mut k = TERMS - 1;
        while k >= 0 {
            let c = dd_div(Dd::ONE, Dd((2 * k + 1) as f64, 0.0));
            sum = dd_add(c, dd_mul(z2, sum));
            k -= 1;
        }
        return dd_mul(dd_mul_f64(z, 2.0), sum).to_f64();
    }
    log_dd(1.0 + x).to_f64()
}

pub fn cbrt(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == 0.0 || is_inf(x) {
        return x;
    }
    let neg = x < 0.0;
    let ax = x.abs();
    let l = dd_div(log_dd(ax), Dd(3.0, 0.0));
    let r = exp_dd(l);
    if neg {
        -r
    } else {
        r
    }
}

// ---------------------------------------------------------------------------
// Trigonometry
// ---------------------------------------------------------------------------

/// 1280 fractional bits of 2/pi, big-endian words (bit 63 of word 0 is 2^-1).
const TWO_OVER_PI_BITS: [u64; 20] = [
    0xa2f9836e4e441529,
    0xfc2757d1f534ddc0,
    0xdb6295993c439041,
    0xfe5163abdebbc561,
    0xb7246e3a424dd2e0,
    0x06492eea09d1921c,
    0xfe1deb1cb129a73e,
    0xe88235f52ebb4484,
    0xe99c7026b45f7e41,
    0x3991d639835339f4,
    0x9c845f8bbdf9283b,
    0x1ff897ffde05980f,
    0xef2f118b5a0a6d1f,
    0x6d367ecf27cb09b7,
    0x4f463f669e5fea2d,
    0x7527bac7ebe5f17b,
    0x3d0739f78a5292ea,
    0x6bfb5fb11f8d5d08,
    0x56033046fc7b6bab,
    0xf0cfbc209af4361d,
];

#[inline]
fn two_over_pi_bit(idx: usize) -> u64 {
    (TWO_OVER_PI_BITS[idx / 64] >> (63 - (idx % 64))) & 1
}

/// Reduce `x` modulo pi/2 using an extended-precision Cody-Waite reduction.
/// Returns `(quadrant mod 4, residual in [-pi/4, pi/4])`.
fn reduce_trig(x: f64) -> (i64, Dd) {
    let n_approx = rint(x * f64::from_bits(0x3fe45f306dc9c883)); // x * (2/pi)
    let mut n = n_approx;
    let mut r = Dd(x, 0.0);
    for &c in &PI2_PARTS {
        r = dd_sub(r, two_prod(n, c));
    }
    if r.0 > PI4_DD.0 {
        n += 1.0;
        r = dd_sub(r, PI2_DD);
    } else if r.0 < -PI4_DD.0 {
        n -= 1.0;
        r = dd_add(r, PI2_DD);
    }
    let ni = n as i64;
    (ni.rem_euclid(4), r)
}

/// Payne-Hanek-style reduction for large positive finite `x`.
///
/// Computes the low bits of `y = x * (2/pi)` plus 120 fractional bits using a
/// fixed-point window of the binary expansion of `2/pi`, then forms the
/// residual `r = (pi/2) * (y - round(y))`.
fn reduce_trig_large(x: f64) -> (i64, Dd) {
    const K: u32 = 120;
    let bits = x.to_bits();
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let m = (1u64 << 52) | (bits & MANT_MASK);
    let e = exp_field - 1023 - 52;
    let j0 = if e > 4 { (e - 4) as usize } else { 0usize };

    // Window of 256 bits of 2/pi starting at fractional bit index j0.
    let mut w = [0u64; 4];
    let mut i = 0usize;
    while i < 256 {
        if two_over_pi_bit(j0 + i) != 0 {
            w[i / 64] |= 1u64 << (63 - (i % 64));
        }
        i += 1;
    }

    // P = m * W as a 5-word big-endian integer.
    let mut p = [0u64; 5];
    let mut carry = 0u128;
    let mut idx = 4usize;
    while idx > 0 {
        idx -= 1;
        let t = (w[idx] as u128) * (m as u128) + carry;
        p[idx + 1] = t as u64;
        carry = t >> 64;
    }
    p[0] = carry as u64;

    let start = (j0 as i32 + 256 - e - K as i32) as u32;
    let width = K + 2;
    let mut v = 0u128;
    let mut b = 0u32;
    while b < width {
        let g = start + b;
        let word = p[4 - (g / 64) as usize];
        let bit = (word >> (g % 64)) & 1;
        v |= (bit as u128) << b;
        b += 1;
    }

    let frac_mask = (1u128 << K) - 1;
    let frac = v & frac_mask;
    let int_low = (v >> K) & 3;
    let round_up = (frac >> (K - 1)) & 1;
    let q = ((int_low + round_up) & 3) as i64;
    let delta = frac as i128 - ((round_up as i128) << K);
    let f = (delta as f64) * pow2(-(K as i32));
    let r = dd_mul_f64(PI2_DD, f);
    (q, r)
}

fn sin_cos_core(x: f64) -> (f64, f64) {
    if x.abs() < 4_503_599_627_370_496.0 {
        let (q, r) = reduce_trig(x);
        let (s, c) = sin_cos_poly(r);
        match q {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        }
    } else {
        let neg = x < 0.0;
        let (q, r) = reduce_trig_large(x.abs());
        let (s, c) = sin_cos_poly(r);
        let (mut sv, cv) = match q {
            0 => (s, c),
            1 => (c, -s),
            2 => (-s, -c),
            _ => (-c, s),
        };
        if neg {
            sv = -sv;
        }
        (sv, cv)
    }
}

const SIN_COEFFS: [f64; 9] = [
    1.0,
    -0.16666666666666666,
    0.008333333333333333,
    -0.0001984126984126984,
    2.7557319223985893e-6,
    -2.505210838544172e-8,
    1.6059043836821613e-10,
    -7.647163731819816e-13,
    2.8114572543455206e-15,
];
const COS_COEFFS: [f64; 10] = [
    1.0,
    -0.5,
    0.041666666666666664,
    -0.001388888888888889,
    2.48015873015873e-5,
    -2.7557319223985893e-7,
    2.08767569878681e-9,
    -1.1470745597729725e-11,
    4.779477332387385e-14,
    -1.5619206968586225e-16,
];

fn sin_cos_poly(r: Dd) -> (f64, f64) {
    let r2 = dd_mul(r, r);
    let mut s = Dd(SIN_COEFFS[8], 0.0);
    let mut k = 8;
    while k > 0 {
        k -= 1;
        s = dd_add(Dd(SIN_COEFFS[k], 0.0), dd_mul(s, r2));
    }
    let sv = dd_mul(r, s).to_f64();
    let mut c = Dd(COS_COEFFS[9], 0.0);
    let mut j = 9;
    while j > 0 {
        j -= 1;
        c = dd_add(Dd(COS_COEFFS[j], 0.0), dd_mul(c, r2));
    }
    (sv, c.to_f64())
}

pub fn sin(x: f64) -> f64 {
    if is_nan(x) || is_inf(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if x.abs() < core::f64::consts::FRAC_PI_4 {
        let (s, _) = sin_cos_poly(Dd(x, 0.0));
        return s;
    }
    sin_cos_core(x).0
}

pub fn cos(x: f64) -> f64 {
    if is_nan(x) || is_inf(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return 1.0;
    }
    if x.abs() < core::f64::consts::FRAC_PI_4 {
        let (_, c) = sin_cos_poly(Dd(x, 0.0));
        return c;
    }
    sin_cos_core(x).1
}

pub fn tan(x: f64) -> f64 {
    if is_nan(x) || is_inf(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    sin(x) / cos(x)
}

// ---------------------------------------------------------------------------
// Inverse trigonometric
// ---------------------------------------------------------------------------

fn dd_sqrt(a: Dd) -> Dd {
    let s = sqrt(a.0);
    let s2 = dd_mul(Dd(s, 0.0), Dd(s, 0.0));
    let diff = dd_sub(a, s2);
    let corr = dd_div(diff, Dd(2.0 * s, 0.0));
    dd_add(Dd(s, 0.0), corr)
}

fn atan_series_small(t: Dd) -> Dd {
    let t2 = dd_mul(t, t);
    const TERMS: i32 = 14;
    // sum = 1/(2k+1) for k=TERMS..0, alternating signs.
    let mut sum = dd_div(Dd::ONE, Dd((2 * TERMS + 1) as f64, 0.0));
    if (TERMS & 1) != 0 {
        sum = dd_neg(sum);
    }
    let mut k = TERMS - 1;
    while k >= 0 {
        let c = dd_div(Dd::ONE, Dd((2 * k + 1) as f64, 0.0));
        let c = if (k & 1) != 0 { dd_neg(c) } else { c };
        sum = dd_add(c, dd_mul(t2, sum));
        k -= 1;
    }
    dd_mul(t, sum)
}

fn atan_positive_dd(mut t: Dd) -> Dd {
    if t.0 > 1.0 {
        let inv = dd_div(Dd::ONE, t);
        return dd_sub(PI2_DD, atan_positive_dd(inv));
    }
    let mut k = 0i32;
    while t.0 > 0.125 {
        let t2 = dd_mul(t, t);
        let s = dd_sqrt(dd_add(Dd::ONE, t2));
        let den = dd_add(Dd::ONE, s);
        t = dd_div(t, den);
        k += 1;
    }
    let val = atan_series_small(t);
    if k > 0 {
        dd_mul_f64(val, pow2(k))
    } else {
        val
    }
}

pub fn arctan(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if is_inf(x) {
        return copy_sign(PI2_DD.to_f64(), x);
    }
    let neg = x < 0.0;
    let ax = x.abs();
    let val = atan_positive_dd(Dd(ax, 0.0)).to_f64();
    if neg {
        -val
    } else {
        val
    }
}

/// asin(|x|) in double-double for 0 <= x <= 1.
fn asin_abs_dd(t: f64) -> Dd {
    if t <= 0.5 {
        let td = Dd(t, 0.0);
        let one_minus = dd_sub(Dd::ONE, dd_mul(td, td));
        let s = dd_sqrt(one_minus);
        let ratio = dd_div(td, s);
        atan_positive_dd(ratio)
    } else {
        // asin(t) = pi/2 - 2 * asin(sqrt((1 - t) / 2))
        let u = (1.0 - t) * 0.5;
        let y = sqrt(u);
        let inner = asin_abs_dd(y);
        dd_sub(PI2_DD, dd_mul_f64(inner, 2.0))
    }
}

pub fn arcsin(x: f64) -> f64 {
    if is_nan(x) || x.abs() > 1.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let neg = x < 0.0;
    let val = asin_abs_dd(x.abs()).to_f64();
    if neg {
        -val
    } else {
        val
    }
}

pub fn arccos(x: f64) -> f64 {
    if is_nan(x) || x.abs() > 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == -1.0 {
        return PI_HI + (PI_LO + PI_LO2);
    }
    let v = if x >= 0.5 {
        let y = sqrt((1.0 - x) * 0.5);
        dd_mul_f64(asin_abs_dd(y), 2.0)
    } else if x <= -0.5 {
        let y = sqrt((1.0 + x) * 0.5);
        dd_sub(Dd(PI_HI, PI_LO + PI_LO2), dd_mul_f64(asin_abs_dd(y), 2.0))
    } else if x >= 0.0 {
        dd_sub(PI2_DD, asin_abs_dd(x))
    } else {
        dd_add(PI2_DD, asin_abs_dd(-x))
    };
    v.to_f64()
}

pub fn arctan2(y: f64, x: f64) -> f64 {
    if is_nan(y) || is_nan(x) {
        return f64::NAN;
    }
    if y == 0.0 {
        if signbit(x) {
            return copy_sign(Dd(PI_HI, PI_LO + PI_LO2).to_f64(), y);
        }
        return y;
    }
    if x == 0.0 {
        return copy_sign(PI2_DD.to_f64(), y);
    }
    if is_inf(y) {
        if is_inf(x) {
            let p = if signbit(x) {
                Dd(
                    f64::from_bits(0x4002d97c7f3321d2),
                    f64::from_bits(0x3c91a62633145c07),
                )
            } else {
                PI4_DD
            };
            return copy_sign(p.to_f64(), y);
        }
        return copy_sign(PI2_DD.to_f64(), y);
    }
    if is_inf(x) {
        if x > 0.0 {
            return copy_sign(0.0, y);
        }
        return copy_sign(Dd(PI_HI, PI_LO + PI_LO2).to_f64(), y);
    }
    let ay = y.abs();
    let ax = x.abs();
    let neg_result = x < 0.0;
    let base = if ay <= ax {
        let q = dd_div(Dd(ay, 0.0), Dd(ax, 0.0)).to_f64();
        atan_positive_dd(Dd(q, 0.0))
    } else {
        let q = dd_div(Dd(ax, 0.0), Dd(ay, 0.0)).to_f64();
        dd_sub(PI2_DD, atan_positive_dd(Dd(q, 0.0)))
    };
    let mag = if neg_result {
        dd_sub(Dd(PI_HI, PI_LO + PI_LO2), base)
    } else {
        base
    };
    copy_sign(mag.to_f64(), y)
}

// ---------------------------------------------------------------------------
// Hyperbolic
// ---------------------------------------------------------------------------

fn sinh_small_dd(x: Dd) -> Dd {
    let x2 = dd_mul(x, x);
    const C: [f64; 9] = [
        1.0,
        0.16666666666666666,
        0.008333333333333333,
        0.0001984126984126984,
        2.7557319223985893e-6,
        2.5052108385441718e-8,
        1.6059043836821613e-10,
        7.647163731819816e-13,
        2.8114572543455206e-15,
    ];
    let mut s = Dd(C[8], 0.0);
    let mut k = 8;
    while k > 0 {
        k -= 1;
        s = dd_add(Dd(C[k], 0.0), dd_mul(s, x2));
    }
    dd_mul(x, s)
}

fn cosh_small_dd(x: Dd) -> Dd {
    let x2 = dd_mul(x, x);
    const C: [f64; 9] = [
        1.0,
        0.5,
        0.041666666666666664,
        0.001388888888888889,
        2.48015873015873e-5,
        2.7557319223985893e-7,
        2.08767569878681e-9,
        1.1470745597729725e-11,
        4.779477332387385e-14,
    ];
    let mut s = Dd(C[8], 0.0);
    let mut k = 8;
    while k > 0 {
        k -= 1;
        s = dd_add(Dd(C[k], 0.0), dd_mul(s, x2));
    }
    s
}

fn exp_neg_half_pair(t: f64) -> (Dd, Dd) {
    // Returns (exp(t)/2, exp(-t)) without overflowing for t near 710.5.
    let arg = dd_sub(Dd(t, 0.0), LN2_DD);
    let e_half = exp_dd(arg);
    let e_neg = exp_dd(Dd(-t, 0.0));
    (Dd(e_half, 0.0), Dd(e_neg, 0.0))
}

pub fn sinh(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if is_inf(x) {
        return x;
    }
    let neg = x < 0.0;
    let t = x.abs();
    if t > 710.4758600739439 {
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    let val = if t < 0.5 {
        sinh_small_dd(Dd(t, 0.0)).to_f64()
    } else {
        let (e_half, e_neg) = exp_neg_half_pair(t);
        // sinh(t) = exp(t)/2 * (1 - exp(-2t))
        let factor = dd_sub(Dd::ONE, dd_mul(e_neg, e_neg));
        dd_mul(e_half, factor).to_f64()
    };
    if neg {
        -val
    } else {
        val
    }
}

pub fn cosh(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if is_inf(x) {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return 1.0;
    }
    let t = x.abs();
    if t > 710.4758600739439 {
        return f64::INFINITY;
    }
    if t < 0.5 {
        cosh_small_dd(Dd(t, 0.0)).to_f64()
    } else {
        let (e_half, e_neg) = exp_neg_half_pair(t);
        let factor = dd_add(Dd::ONE, dd_mul(e_neg, e_neg));
        dd_mul(e_half, factor).to_f64()
    }
}

pub fn tanh(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if is_inf(x) {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    let neg = x < 0.0;
    let t = x.abs();
    let val = if t < 0.5 {
        let td = Dd(t, 0.0);
        let s = sinh_small_dd(td);
        let c = cosh_small_dd(td);
        dd_div(s, c).to_f64()
    } else {
        let e = exp_dd(Dd(-2.0 * t, 0.0));
        let num = dd_sub(Dd::ONE, Dd(e, 0.0));
        let den = dd_add(Dd::ONE, Dd(e, 0.0));
        dd_div(num, den).to_f64()
    };
    if neg {
        -val
    } else {
        val
    }
}

pub fn arcsinh(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if is_inf(x) {
        return x;
    }
    let neg = x < 0.0;
    let t = x.abs();
    let val = if t < 0.5 {
        let r = t / sqrt(1.0 + t * t);
        // asinh(t) = atanh(t / sqrt(1 + t^2))
        let y = 2.0 * r / (1.0 - r);
        log1p(y) * 0.5
    } else if t > 1.0e150 {
        log_dd(t).to_f64() + LN2_HI
    } else {
        log_dd(t + sqrt(t * t + 1.0)).to_f64()
    };
    if neg {
        -val
    } else {
        val
    }
}

pub fn arccosh(x: f64) -> f64 {
    if is_nan(x) || x < 1.0 {
        return f64::NAN;
    }
    if x == 1.0 {
        return 0.0;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x < 2.0 {
        let y = sqrt((x - 1.0) * 0.5);
        let a = arcsinh(y);
        2.0 * a
    } else if x > 1.0e150 {
        log_dd(x).to_f64() + LN2_HI
    } else {
        log_dd(x + sqrt(x - 1.0) * sqrt(x + 1.0)).to_f64()
    }
}

pub fn arctanh(x: f64) -> f64 {
    if is_nan(x) {
        return f64::NAN;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x.abs() > 1.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return x;
    }
    let neg = x < 0.0;
    let t = x.abs();
    let y = 2.0 * t / (1.0 - t);
    let val = log1p(y) * 0.5;
    if neg {
        -val
    } else {
        val
    }
}

// ---------------------------------------------------------------------------
// Power / binary
// ---------------------------------------------------------------------------

/// Accurate `|x|^y` for finite x>0 and finite y, returning signed zero/inf on
/// overflow/underflow and a negative sign when requested.
fn pow_finite_positive(ax: f64, y: f64, negative_result: bool) -> f64 {
    let l = log_dd(ax);
    let prod_hi = y * l.0;
    if !prod_hi.is_finite() {
        // Exponent product overflowed; decide saturation from the sign.
        let neg = (y < 0.0) != (ax < 1.0);
        let r = if neg { 0.0 } else { f64::INFINITY };
        return if negative_result { -r } else { r };
    }
    let prod = dd_mul(Dd(y, 0.0), l);
    let mag = exp_dd(prod);
    if negative_result && mag == 0.0 {
        -0.0
    } else if negative_result {
        -mag
    } else {
        mag
    }
}

pub fn power(x: f64, y: f64) -> f64 {
    // NumPy/C99 pow special cases.
    if y == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if is_nan(x) || is_nan(y) {
        return f64::NAN;
    }
    if x == -1.0 && is_inf(y) {
        return 1.0;
    }
    let odd = is_odd_integer(y);
    if x == 0.0 {
        let neg = signbit(x) && odd;
        if y > 0.0 {
            return if neg { -0.0 } else { 0.0 };
        }
        return if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if is_inf(y) {
        let ax = x.abs();
        let pos = if y > 0.0 { ax > 1.0 } else { ax < 1.0 };
        if pos {
            return f64::INFINITY;
        }
        return 0.0;
    }
    if is_inf(x) {
        let neg = signbit(x) && odd;
        if y > 0.0 {
            return if neg {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            };
        }
        return if neg { -0.0 } else { 0.0 };
    }
    if x < 0.0 {
        if !is_finite(y) || trunc(y) != y {
            return f64::NAN;
        }
        return pow_finite_positive(-x, y, odd);
    }
    pow_finite_positive(x, y, false)
}

pub fn float_power(x: f64, y: f64) -> f64 {
    power(x, y)
}

pub fn hypot(a: f64, b: f64) -> f64 {
    let aa = a.abs();
    let bb = b.abs();
    if is_inf(aa) || is_inf(bb) {
        return f64::INFINITY;
    }
    if is_nan(aa) || is_nan(bb) {
        return f64::NAN;
    }
    if aa == 0.0 && bb == 0.0 {
        return 0.0;
    }
    let hi = if aa > bb { aa } else { bb };
    let lo = if aa > bb { bb } else { aa };
    if hi == 0.0 {
        return 0.0;
    }
    let r = lo / hi;
    hi * sqrt(1.0 + r * r)
}

fn fmod_exact(a: f64, b: f64) -> f64 {
    if b == 0.0 || is_nan(a) || is_nan(b) || is_inf(a) {
        return f64::NAN;
    }
    if is_inf(b) || a == 0.0 {
        return a;
    }
    let neg = signbit(a);
    let y = b.abs();
    let mut x = a.abs();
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

pub fn remainder(a: f64, b: f64) -> f64 {
    if is_nan(a) || is_nan(b) || is_inf(a) || b == 0.0 {
        return f64::NAN;
    }
    let r = fmod_exact(a, b);
    if r == 0.0 {
        return copy_sign(0.0, b);
    }
    if (r < 0.0) != (b < 0.0) {
        r + b
    } else {
        r
    }
}

pub fn r#mod(a: f64, b: f64) -> f64 {
    remainder(a, b)
}

/// Floor division used by `divmod` (NumPy's floor_divide semantics).
pub fn floor_divide(a: f64, b: f64) -> f64 {
    if is_nan(a) || is_nan(b) || is_inf(a) || b == 0.0 {
        return f64::NAN;
    }
    if is_inf(b) {
        // Follow NumPy's floor_divide formula: floor((a - fmod(a,b)) / b),
        // adjusted when the remainder requires borrowing.
        let r = fmod_exact(a, b);
        let q = floor((a - r) / b);
        if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
            return q - 1.0;
        }
        return q;
    }
    let r = fmod_exact(a, b);
    let q = floor((a - r) / b);
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
        q - 1.0
    } else {
        q
    }
}

pub fn divmod(a: f64, b: f64) -> (f64, f64) {
    if is_nan(a) || is_nan(b) || is_inf(a) {
        return (f64::NAN, f64::NAN);
    }
    if b == 0.0 {
        return (a / b, f64::NAN);
    }
    let r = fmod_exact(a, b);
    let mut rem = r;
    let mut q = floor((a - r) / b);
    if r != 0.0 && ((r < 0.0) != (b < 0.0)) {
        rem = r + b;
        q -= 1.0;
    }
    if rem == 0.0 {
        rem = copy_sign(0.0, b);
    }
    if q == 0.0 {
        q = if signbit(a) ^ signbit(b) { -0.0 } else { 0.0 };
    }
    (q, rem)
}

pub fn logaddexp(a: f64, b: f64) -> f64 {
    if is_nan(a) || is_nan(b) {
        return f64::NAN;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if lo == hi {
        return hi + LN2_HI;
    }
    let diff = lo - hi;
    hi + log1p(exp(diff))
}

pub fn logaddexp2(a: f64, b: f64) -> f64 {
    if is_nan(a) || is_nan(b) {
        return f64::NAN;
    }
    if a == f64::INFINITY || b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    if lo == hi {
        return hi + 1.0;
    }
    let diff = lo - hi;
    hi + log1p(exp2(diff)) * f64::from_bits(0x3ff71547652b82fe)
}
