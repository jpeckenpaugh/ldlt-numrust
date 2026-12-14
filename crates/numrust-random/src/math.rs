//! Software deterministic math helpers used by the `Generator` distributions.
//!
//! NumPy 2.5.5 calls the platform libm (`exp`, `log1p`, `expf`, `log1pf`) in
//! the rare rejection and tail branches of `random_standard_normal` and
//! `random_standard_exponential`. This crate is `no_std` and has no
//! dependencies, so it supplies deterministic pure-Rust implementations:
//!
//! * `exp`: Cody-Waite range reduction by `ln 2` and a degree-14 Taylor
//!   polynomial on `|r| <= ln(2)/2`, with exact power-of-two scaling.
//! * `log1p`: the `2*atanh(x/(2+x))` series for `|x| <= 0.5`, and
//!   `log(1+x) + (x - fl(1+x))/(1+x)` using TwoSum for the remaining domain,
//!   where `log` uses mantissa range reduction to `[sqrt(1/2), sqrt(2))` and
//!   the atanh series.
//! * Float32 variants compute in `f64` and round once to `f32`, giving
//!   correctly-rounded-or-nearly-so results relative to `expf`/`log1pf`.
//!
//! Additional helpers used by discrete distributions: `sqrt` (correctly
//! rounded via exact integer square root), `floor`, `ceil`, `fabs`, `log`,
//! `expm1` (degree-25 series on `|x| <= 1`), and `pow` (`exp(y*log(x))` with
//! exact special cases).
//!
//! Accuracy policy (documented in `continuous.rs` as well): libm-dependent
//! Ziggurat tail/rejection values are compared to the macOS arm64 NumPy
//! oracle with a small ULP tolerance (<= 4 ULP for f64, <= 4 ULP for f32).
//! Arithmetic-only fast paths (`random`, `bytes`, uniform/normal formulas,
//! Ziggurat multiplies, exponential scale multiply) are exact.
//!
//! The implementations target <= 2 ULP for `exp`/`log1p` in double precision
//! across the Ziggurat input range and are covered by unit tests against
//! host libm plus hard-coded reference values.

/// High part of `ln(2)` with 11 trailing mantissa bits cleared, so that
/// `k * LN2_HI` is exact for every integer `k` used by `exp` (`|k| <= 1024`).
const LN2_HI: f64 = f64::from_bits(0x3FE6_2E42_FEFA_3800);
/// `ln(2) - LN2_HI`, rounded to f64 (about 5.5e-14).
const LN2_LO: f64 = 5.497923018708371e-14;
/// `1 / ln(2)`.
const INV_LN2: f64 = core::f64::consts::LOG2_E;
/// `sqrt(2)` threshold used for log mantissa reduction.
const SQRT2: f64 = core::f64::consts::SQRT_2;

/// Pure-Rust `exp` for f64.
///
/// Handles NaN/infinity, overflow to `+inf`, and underflow to `+0.0`.
pub(crate) fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    // exp(709.782712893384...) overflows; exp(-745.1332191019411...) is the
    // last argument that can round to a nonzero subnormal.
    if x > 709.7827128933839 {
        return f64::INFINITY;
    }
    if x < -745.1332191019411 {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }

    let kf = x * INV_LN2;
    let k = if kf >= 0.0 {
        (kf + 0.5) as i32
    } else {
        (kf - 0.5) as i32
    };
    let kd = k as f64;
    // Two-part subtraction keeps the reduced argument accurate to ~1e-19.
    let r = (x - kd * LN2_HI) - kd * LN2_LO;

    // Horner evaluation of sum_{n=0}^{14} r^n / n!.
    let mut p = 1.1470745597729725e-11; // 1 / 14!
    p = p * r + 1.6059043836821613e-10; // 1 / 13!
    p = p * r + 2.08767569878681e-09; // 1 / 12!
    p = p * r + 2.505210838544172e-08; // 1 / 11!
    p = p * r + 2.755731922398589e-07; // 1 / 10!
    p = p * r + 2.7557319223985893e-06; // 1 / 9!
    p = p * r + 2.48015873015873e-05; // 1 / 8!
    p = p * r + 0.0001984126984126984; // 1 / 7!
    p = p * r + 0.001388888888888889; // 1 / 6!
    p = p * r + 0.008333333333333333; // 1 / 5!
    p = p * r + 0.041666666666666664; // 1 / 4!
    p = p * r + 0.16666666666666666; // 1 / 3!
    p = p * r + 0.5; // 1 / 2!
    p = p * r + 1.0; // 1 / 1!
    p = p * r + 1.0; // 1 / 0!

    ldexp_f64(p, k)
}

/// Multiply a normal double `y` by `2^k`, rounding once into subnormals where
/// possible.
#[inline]
fn ldexp_f64(mut y: f64, mut k: i32) -> f64 {
    if k > 1023 {
        // Only k == 1024 can occur for exp inputs that pass the overflow
        // check; split it so the intermediate stays finite.
        while k > 1023 {
            // 2^1023
            y *= f64::from_bits(2046u64 << 52);
            k -= 1023;
        }
    }
    if k >= -1022 {
        // k is now in [-1022, 1023].
        let scale = f64::from_bits(((k + 1023) as u64) << 52);
        y * scale
    } else if k >= -1074 {
        // Scale into the normal range first, then by 2^-1022 so the final
        // multiply performs the single rounding into subnormals.
        let b = f64::from_bits(((k + 1022 + 1023) as u64) << 52);
        let a = f64::from_bits(1u64 << 52); // 2^-1022
        (y * b) * a
    } else if k == -1075 {
        let b = f64::from_bits(((-53 + 1023) as u64) << 52); // 2^-53
        let a = f64::from_bits(1u64 << 52); // 2^-1022
        (y * b) * a
    } else {
        0.0
    }
}

/// Pure-Rust `exp` for f32 (computed in f64, rounded once to f32).
#[inline]
pub(crate) fn exp_f32(x: f32) -> f32 {
    exp_f64(x as f64) as f32
}

/// `log(u)` for positive finite `u`, using mantissa reduction and the atanh
/// series. Internal helper for [`log_f64`] and [`log1p_f64`].
fn log_f64_positive(u: f64) -> f64 {
    debug_assert!(u > 0.0 && u.is_finite());
    let bits = u.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    let (mut m, mut exp) = if raw_exp == -1023 {
        // Subnormal: scale by 2^54 to normalize.
        let scaled = u * 1.8014398509481984e+16; // 2^54
        let b = scaled.to_bits();
        let e = ((b >> 52) & 0x7ff) as i32 - 1023 - 54;
        (
            f64::from_bits((b & 0x000f_ffff_ffff_ffff) | (1023u64 << 52)),
            e,
        )
    } else {
        (
            f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52)),
            raw_exp,
        )
    };

    // Reduce m to [sqrt(1/2), sqrt(2)).
    if m > SQRT2 {
        m *= 0.5;
        exp += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;

    // sum_{n=0}^{24} t^(2n) / (2n+1), |t| <= 0.1716 (or <= 1/3 for log1p).
    let mut p = 0.02040816326530612; // 1 / 49
    p = p * t2 + 0.02127659574468085; // 1 / 47
    p = p * t2 + 0.022222222222222223; // 1 / 45
    p = p * t2 + 0.023255813953488372; // 1 / 43
    p = p * t2 + 0.024390243902439025; // 1 / 41
    p = p * t2 + 0.02564102564102564; // 1 / 39
    p = p * t2 + 0.02702702702702703; // 1 / 37
    p = p * t2 + 0.02857142857142857; // 1 / 35
    p = p * t2 + 0.030303030303030304; // 1 / 33
    p = p * t2 + 0.03225806451612903; // 1 / 31
    p = p * t2 + 0.034482758620689655; // 1 / 29
    p = p * t2 + 0.037037037037037035; // 1 / 27
    p = p * t2 + 0.04; // 1 / 25
    p = p * t2 + 0.043478260869565216; // 1 / 23
    p = p * t2 + 0.047619047619047616; // 1 / 21
    p = p * t2 + 0.05263157894736842; // 1 / 19
    p = p * t2 + 0.058823529411764705; // 1 / 17
    p = p * t2 + 0.06666666666666667; // 1 / 15
    p = p * t2 + 0.07692307692307693; // 1 / 13
    p = p * t2 + 0.09090909090909091; // 1 / 11
    p = p * t2 + 0.1111111111111111; // 1 / 9
    p = p * t2 + 0.14285714285714285; // 1 / 7
    p = p * t2 + 0.2; // 1 / 5
    p = p * t2 + 0.3333333333333333; // 1 / 3
    p = p * t2 + 1.0; // 1 / 1

    let ln_m = 2.0 * (t * p);
    let kd = exp as f64;
    kd * LN2_HI + (ln_m + kd * LN2_LO)
}

/// Pure-Rust `log1p` for f64 on `[-1, +inf]`.
pub(crate) fn log1p_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    if x < -1.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    if x == 0.0 {
        return x;
    }
    let ax = f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff);
    if ax <= 0.5 {
        // log1p(x) = 2 * atanh(x / (2 + x)); converges rapidly for |x| <= 0.5.
        let t = x / (2.0 + x);
        let t2 = t * t;
        let mut p = 0.02040816326530612; // 1 / 49
        p = p * t2 + 0.02127659574468085; // 1 / 47
        p = p * t2 + 0.022222222222222223; // 1 / 45
        p = p * t2 + 0.023255813953488372; // 1 / 43
        p = p * t2 + 0.024390243902439025; // 1 / 41
        p = p * t2 + 0.02564102564102564; // 1 / 39
        p = p * t2 + 0.02702702702702703; // 1 / 37
        p = p * t2 + 0.02857142857142857; // 1 / 35
        p = p * t2 + 0.030303030303030304; // 1 / 33
        p = p * t2 + 0.03225806451612903; // 1 / 31
        p = p * t2 + 0.034482758620689655; // 1 / 29
        p = p * t2 + 0.037037037037037035; // 1 / 27
        p = p * t2 + 0.04; // 1 / 25
        p = p * t2 + 0.043478260869565216; // 1 / 23
        p = p * t2 + 0.047619047619047616; // 1 / 21
        p = p * t2 + 0.05263157894736842; // 1 / 19
        p = p * t2 + 0.058823529411764705; // 1 / 17
        p = p * t2 + 0.06666666666666667; // 1 / 15
        p = p * t2 + 0.07692307692307693; // 1 / 13
        p = p * t2 + 0.09090909090909091; // 1 / 11
        p = p * t2 + 0.1111111111111111; // 1 / 9
        p = p * t2 + 0.14285714285714285; // 1 / 7
        p = p * t2 + 0.2; // 1 / 5
        p = p * t2 + 0.3333333333333333; // 1 / 3
        p = p * t2 + 1.0; // 1 / 1
        return 2.0 * (t * p);
    }

    // Exact TwoSum of 1.0 + x: s + err == 1 + x exactly.
    let s = 1.0 + x;
    let bb = s - 1.0;
    let err = (1.0 - (s - bb)) + (x - bb);
    log_f64_positive(s) + err / s
}

/// Pure-Rust `log1p` for f32 (computed in f64, rounded once to f32).
#[inline]
pub(crate) fn log1p_f32(x: f32) -> f32 {
    log1p_f64(x as f64) as f32
}

/// Pure-Rust `log` for f64.
///
/// Follows IEEE-754 special cases (`log(0) = -inf`, `log(negative) = NaN`,
/// `log(+inf) = +inf`, NaN propagates) and uses [`log_f64_positive`] for
/// finite positive inputs.
pub(crate) fn log_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return f64::INFINITY;
    }
    log_f64_positive(x)
}

/// Pure-Rust `fabs`.
#[inline]
pub(crate) fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

/// Integer square root `floor(sqrt(n))` for a 128-bit input. Used by
/// [`sqrt_f64`] to obtain a correctly rounded IEEE-754 square root without
/// relying on a platform libm.
fn isqrt_u128(n: u128) -> u64 {
    if n == 0 {
        return 0;
    }
    let bits = 128 - n.leading_zeros();
    let mut x: u128 = 1u128 << bits.div_ceil(2);
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x as u64;
        }
        x = y;
    }
}

/// Pure-Rust correctly rounded IEEE-754 `sqrt` for f64.
///
/// The significand is extracted exactly and an integer square root is taken
/// with guard/round/sticky bits, so every finite nonnegative input returns the
/// same bit pattern as hardware `sqrt`.
pub(crate) fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == 0.0 {
        return x;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == f64::INFINITY {
        return x;
    }

    let bits = x.to_bits();
    let raw_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    let (mut m, mut e) = if raw_exp == 0 {
        (frac, -1074)
    } else {
        (frac | (1u64 << 52), raw_exp - 1075)
    };
    while m < (1u64 << 52) {
        m <<= 1;
        e -= 1;
    }
    if (e & 1) != 0 {
        m <<= 1;
        e -= 1;
    }
    let mut k = e / 2;

    // m has 53 or 54 bits; floor(sqrt(m) * 2^27) has 54 bits.
    let n = (m as u128) << 54;
    let q = isqrt_u128(n);
    let rem = n - (q as u128) * (q as u128);
    let lsb = q & 1;
    let mut sig = q >> 1;
    let round_up = lsb == 1 && (rem != 0 || (sig & 1) == 1);
    if round_up {
        sig += 1;
        if sig == (1u64 << 53) {
            sig >>= 1;
            k += 1;
        }
    }

    // Finite f64 sqrt results always lie in the normal range.
    let exp_bits = (k + 1049) as u64;
    f64::from_bits((exp_bits << 52) | (sig & 0x000f_ffff_ffff_ffff))
}

/// Pure-Rust `floor`.
pub(crate) fn floor_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return x;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exp >= 52 {
        return x;
    }
    if exp < 0 {
        return if x < 0.0 { -1.0 } else { 0.0 };
    }
    let frac_mask = (1u64 << (52 - exp)) - 1;
    if bits & frac_mask == 0 {
        return x;
    }
    let truncated = f64::from_bits(bits & !frac_mask);
    if x < 0.0 {
        truncated - 1.0
    } else {
        truncated
    }
}

/// Pure-Rust `ceil`.
pub(crate) fn ceil_f64(x: f64) -> f64 {
    if x.is_nan() || x.is_infinite() || x == 0.0 {
        return x;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32 - 1023;
    if exp >= 52 {
        return x;
    }
    if exp < 0 {
        return if x > 0.0 { 1.0 } else { -0.0 };
    }
    let frac_mask = (1u64 << (52 - exp)) - 1;
    if bits & frac_mask == 0 {
        return x;
    }
    let truncated = f64::from_bits(bits & !frac_mask);
    if x > 0.0 {
        truncated + 1.0
    } else {
        truncated
    }
}

/// Pure-Rust `expm1` for f64.
///
/// Uses a degree-25 Horner series for `|x| <= 1` to avoid cancellation near
/// zero, and `exp(x) - 1` elsewhere.
pub(crate) fn expm1_f64(x: f64) -> f64 {
    if x.is_nan() {
        return x;
    }
    if x == f64::INFINITY {
        return x;
    }
    if x == f64::NEG_INFINITY {
        return -1.0;
    }
    if x == 0.0 {
        return x;
    }
    if abs_f64(x) <= 1.0 {
        const COEFFS: [f64; 25] = [
            1.0,
            0.5,
            0.16666666666666666,
            0.041666666666666664,
            0.008333333333333333,
            0.001388888888888889,
            0.0001984126984126984,
            2.48015873015873e-05,
            2.7557319223985893e-06,
            2.755731922398589e-07,
            2.505210838544172e-08,
            2.08767569878681e-09,
            1.6059043836821613e-10,
            1.1470745597729725e-11,
            7.647163731819816e-13,
            4.779477332387385e-14,
            2.8114572543455206e-15,
            1.5619206968586225e-16,
            8.22063524662433e-18,
            4.110317623312165e-19,
            1.9572941063391263e-20,
            8.896791392450574e-22,
            3.8681701706306835e-23,
            1.6117375710961184e-24,
            6.446950284384474e-26,
        ];
        let mut p = COEFFS[24];
        let mut i = 23;
        loop {
            p = p * x + COEFFS[i];
            if i == 0 {
                break;
            }
            i -= 1;
        }
        x * p
    } else {
        exp_f64(x) - 1.0
    }
}

fn is_odd_f64_integer(y: f64) -> bool {
    if !y.is_finite() || floor_f64(y) != y || abs_f64(y) >= 9007199254740992.0 {
        return false;
    }
    (y as i64) & 1 != 0
}

/// Pure-Rust `pow` for f64, computed as `exp(y * log(x))` for positive bases
/// (with exact special cases for `y = 0, 1, 2, 0.5` and IEEE signed-zero,
/// infinity, and negative-base integer-exponent rules).
pub(crate) fn pow_f64(x: f64, y: f64) -> f64 {
    if y == 0.0 {
        return 1.0;
    }
    if x == 1.0 {
        return 1.0;
    }
    if y == 1.0 {
        return x;
    }
    if y == 2.0 {
        return x * x;
    }
    if y == 0.5 {
        return sqrt_f64(x);
    }
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 {
        let neg = x.is_sign_negative() && is_odd_f64_integer(y);
        return if y > 0.0 {
            if neg {
                -0.0
            } else {
                0.0
            }
        } else if neg {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
    }
    if x < 0.0 {
        if floor_f64(y) != y {
            return f64::NAN;
        }
        let r = pow_positive(abs_f64(x), y);
        return if is_odd_f64_integer(y) { -r } else { r };
    }
    pow_positive(x, y)
}

fn pow_positive(x: f64, y: f64) -> f64 {
    if x == f64::INFINITY {
        return if y > 0.0 { f64::INFINITY } else { 0.0 };
    }
    exp_f64(y * log_f64_positive(x))
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    fn ulp_diff_f64(a: f64, b: f64) -> u64 {
        if a == b {
            return 0;
        }
        if a.is_nan() && b.is_nan() {
            return 0;
        }
        let ord = |v: f64| -> i64 {
            let bits = v.to_bits() as i64;
            if bits < 0 {
                i64::MIN - bits
            } else {
                bits
            }
        };
        ord(a).abs_diff(ord(b))
    }

    #[test]
    fn exp_known_values_and_range() {
        let cases = [
            (0.0, 1.0),
            (1.0, core::f64::consts::E),
            (-1.0, 1.0 / core::f64::consts::E),
            (core::f64::consts::LN_2, 2.0),
            (-7.0, 0.0009118819655545162),
        ];
        for (x, expected) in cases {
            let got = exp_f64(x);
            assert!(
                ulp_diff_f64(got, expected) <= 2,
                "exp({x}) = {got:e}, expected {expected:e}"
            );
        }
        assert_eq!(exp_f64(f64::INFINITY), f64::INFINITY);
        assert_eq!(exp_f64(f64::NEG_INFINITY), 0.0);
        assert!(exp_f64(f64::NAN).is_nan());
        assert_eq!(exp_f64(1000.0), f64::INFINITY);
        assert_eq!(exp_f64(-1000.0), 0.0);
    }

    #[test]
    fn log1p_known_values_and_range() {
        let cases = [
            (0.0, 0.0),
            (core::f64::consts::E - 1.0, 1.0),
            (-0.5, -core::f64::consts::LN_2),
            (1e-300, 1e-300),
            (1.0, core::f64::consts::LN_2),
        ];
        for (x, expected) in cases {
            let got = log1p_f64(x);
            assert!(
                ulp_diff_f64(got, expected) <= 4,
                "log1p({x}) = {got:e}, expected {expected:e}"
            );
        }
        assert!(log1p_f64(-0.0).is_sign_negative());
        assert_eq!(log1p_f64(-1.0), f64::NEG_INFINITY);
        assert!(log1p_f64(-2.0).is_nan());
        assert_eq!(log1p_f64(f64::INFINITY), f64::INFINITY);
        assert!(log1p_f64(f64::NAN).is_nan());
        // Signed zero preservation.
        assert!(log1p_f64(-0.0).is_sign_negative());
    }

    #[test]
    fn sqrt_floor_ceil_are_bit_exact_against_std() {
        let specials = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            2.0,
            0.5,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -0.5,
            -1.5,
            1.5,
            2.5,
            -2.5,
            4503599627370495.5,
        ];
        for x in specials {
            let exp_sqrt = std::primitive::f64::sqrt(x);
            let got_sqrt = sqrt_f64(x);
            if exp_sqrt.is_nan() {
                assert!(got_sqrt.is_nan(), "sqrt({x})");
            } else {
                assert_eq!(got_sqrt.to_bits(), exp_sqrt.to_bits(), "sqrt({x})");
            }
            assert_eq!(
                floor_f64(x).to_bits(),
                std::primitive::f64::floor(x).to_bits(),
                "floor({x})"
            );
            assert_eq!(
                ceil_f64(x).to_bits(),
                std::primitive::f64::ceil(x).to_bits(),
                "ceil({x})"
            );
        }

        let mut state = 0x243f_6a88_85a3_08d3u64;
        for _ in 0..20_000 {
            let r = next_u64(&mut state);
            // Random finite positive values across the full exponent range.
            let exp = r % 2046;
            let mant = next_u64(&mut state) & 0x000f_ffff_ffff_ffff;
            let x = f64::from_bits((exp << 52) | mant);
            let expected = std::primitive::f64::sqrt(x);
            assert_eq!(sqrt_f64(x).to_bits(), expected.to_bits(), "sqrt({x:e})");
            let t = r as f64 / u64::MAX as f64;
            let signed = (t * 2.0 - 1.0) * (1.0e9);
            assert_eq!(floor_f64(signed), std::primitive::f64::floor(signed));
            assert_eq!(ceil_f64(signed), std::primitive::f64::ceil(signed));
        }
    }

    #[test]
    fn log_expm1_pow_match_std_libm_within_documented_ulp() {
        let mut state = 0x1319_8a2e_0370_7344u64;
        for _ in 0..20_000 {
            let r = next_u64(&mut state);
            let exp = r % 2046;
            let mant = next_u64(&mut state) & 0x000f_ffff_ffff_ffff;
            let x = f64::from_bits((exp << 52) | mant);
            let expected = std::primitive::f64::ln(x);
            let got = log_f64(x);
            let ulp = ulp_diff_f64(got, expected);
            assert!(ulp <= 4, "log({x:e}): {got:e} vs {expected:e} diff {ulp}");

            let r2 = next_u64(&mut state);
            let t = r2 as f64 / u64::MAX as f64;
            let signed = (t * 2.0 - 1.0) * 2.0;
            let expected_m1 = std::primitive::f64::exp_m1(signed);
            let got_m1 = expm1_f64(signed);
            let ulp = ulp_diff_f64(got_m1, expected_m1);
            assert!(
                ulp <= 4,
                "expm1({signed}): {got_m1:e} vs {expected_m1:e} diff {ulp}"
            );
        }

        let pow_cases = [
            (0.5, 2.0),
            (0.25, 2.0),
            (0.3, 10.0),
            (0.7, 1.0 / 5.25),
            (0.1, 3.0),
            (2.0, 0.5),
            (10.0, -2.0),
            (1.5, 3.5),
            (-2.0, 3.0),
            (-2.0, 2.5),
            (0.0, 0.0),
            (0.0, 2.0),
            (-0.0, 3.0),
            (f64::INFINITY, 2.0),
        ];
        for (x, y) in pow_cases {
            let expected = std::primitive::f64::powf(x, y);
            let got = pow_f64(x, y);
            if expected.is_nan() {
                assert!(got.is_nan(), "pow({x}, {y})");
            } else if expected.is_infinite() {
                assert_eq!(got, expected, "pow({x}, {y})");
            } else {
                let ulp = ulp_diff_f64(got, expected);
                assert!(
                    ulp <= 16,
                    "pow({x}, {y}): {got:e} vs {expected:e} diff {ulp}"
                );
            }
        }
    }

    fn next_u64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn matches_std_libm_within_documented_ulp_across_ranges() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..20_000 {
            let r = next_u64(&mut state);
            // exp input spanning the full finite range including subnormals.
            let x = -745.0 + (r as f64 / u64::MAX as f64) * (745.0 + 709.7);
            let got = exp_f64(x);
            let expected = std::primitive::f64::exp(x);
            if expected == 0.0 {
                assert_eq!(got, 0.0, "exp({x})");
            } else if expected.is_infinite() {
                assert_eq!(got, expected, "exp({x})");
            } else {
                let ulp = ulp_diff_f64(got, expected);
                assert!(ulp <= 4, "exp({x}): {got:e} vs {expected:e} diff {ulp}");
            }

            // log1p across (-1, 0] heavily (Ziggurat tail domain) and positive.
            let r2 = next_u64(&mut state);
            let t = r2 as f64 / u64::MAX as f64;
            let x2 = if r2 & 1 == 0 {
                -1.0 + t * 0.999999999999
            } else {
                t * 1.0e6
            };
            let got = log1p_f64(x2);
            let expected = std::primitive::f64::ln_1p(x2);
            let ulp = ulp_diff_f64(got, expected);
            assert!(ulp <= 4, "log1p({x2}): {got:e} vs {expected:e} diff {ulp}");

            // f32 wrappers against std expf/log1pf.
            let x32 = x as f32;
            let got32 = exp_f32(x32);
            let expected32 = std::primitive::f32::exp(x32);
            if expected32.is_finite() && expected32 != 0.0 {
                let ord = |bits: i64| if bits < 0 { i64::MIN - bits } else { bits };
                let diff = ord(got32.to_bits() as i64).abs_diff(ord(expected32.to_bits() as i64));
                assert!(
                    diff <= 4,
                    "expf({x32}): {got32:e} vs {expected32:e} diff {diff}"
                );
            }
            let x32b = x2 as f32;
            if x32b > -1.0 {
                let got32 = log1p_f32(x32b);
                let expected32 = std::primitive::f32::ln_1p(x32b);
                let ord = |bits: i64| if bits < 0 { i64::MIN - bits } else { bits };
                let diff = ord(got32.to_bits() as i64).abs_diff(ord(expected32.to_bits() as i64));
                assert!(
                    diff <= 4,
                    "log1pf({x32b}): {got32:e} vs {expected32:e} diff {diff}"
                );
            }
        }
    }
}
