//! Software `exp` and `log1p` used by the Ziggurat distributions.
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
/// series. Internal helper for [`log1p_f64`].
fn log_f64(u: f64) -> f64 {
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
    log_f64(s) + err / s
}

/// Pure-Rust `log1p` for f32 (computed in f64, rounded once to f32).
#[inline]
pub(crate) fn log1p_f32(x: f32) -> f32 {
    log1p_f64(x as f64) as f32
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
