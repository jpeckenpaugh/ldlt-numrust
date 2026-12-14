//! Deterministic pure-Rust fused multiply-add for `f64` and `f32`.
//!
//! `core` does not provide `f64::mul_add` (that method lives in `std`), and
//! this crate is `no_std`. NumPy 2.5.5's arm64 build contracts
//! `low + (high - low) * u` (uniform) and `loc + scale * x` (normal) into a
//! single-rounding FMA, and the checked-in oracle vectors reflect that. To
//! reproduce those values exactly without `std` or `unsafe`, this module
//! computes `round_once(a * b + c)` with exact integer arithmetic:
//!
//! 1. Decompose the finite `f64` inputs `a`, `b`, `c` into sign, integer
//!    mantissa, and power-of-two exponent (f32 inputs are passed widened to
//!    f64; every f32 value is exactly representable in f64, so the exact
//!    product of two f32 values is exact in the f64 mantissa decomposition).
//! 2. Form the exact 106-bit product mantissa, align it with `c` in a
//!    fixed-point bit vector covering the full f64 exponent range
//!    (`BASE = -2200`, 70 `u64` words / 4480 bits), add or subtract the signed
//!    magnitudes, and round once to the target format (f64 or f32) using
//!    round-to-nearest, ties-to-even, including subnormals and overflow.
//!
//! The bit vector covers every possible finite product/c term, so there are
//! no sticky-bit approximations. Special values (NaN, infinities, signed
//! zero, `0 * inf`) follow IEEE-754 / Rust `mul_add` rules.

const BASE_EXP: i32 = -2200;
const WORDS: usize = 70;
const TOTAL_BITS: usize = WORDS * 64;

#[derive(Clone, Copy)]
struct Format {
    mant_bits: u32,
    exp_bits: u32,
    bias: i32,
}

const F64_FORMAT: Format = Format {
    mant_bits: 52,
    exp_bits: 11,
    bias: 1023,
};

const F32_FORMAT: Format = Format {
    mant_bits: 23,
    exp_bits: 8,
    bias: 127,
};

/// Decompose a finite nonzero f64 into `(sign, mantissa, exponent)` such that
/// `|x| == mantissa * 2^exponent` and `mantissa` is an integer <= 53 bits.
fn decompose_f64(x: f64) -> (u64, u64, i32) {
    let bits = x.to_bits();
    let sign = bits >> 63;
    let exp_field = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & 0x000f_ffff_ffff_ffff;
    if exp_field == 0 {
        (sign, frac, -1074)
    } else {
        (sign, (1u64 << 52) | frac, exp_field - 1023 - 52)
    }
}

fn pack_bits(sign: u64, exp_field: u64, frac: u64, fmt: Format) -> u64 {
    (sign << (fmt.mant_bits + fmt.exp_bits)) | (exp_field << fmt.mant_bits) | frac
}

fn nan_bits(fmt: Format) -> u64 {
    // Canonical quiet NaN.
    let exp_all_ones = (1u64 << fmt.exp_bits) - 1;
    pack_bits(0, exp_all_ones, 1u64 << (fmt.mant_bits - 1), fmt)
}

fn inf_bits(sign: u64, fmt: Format) -> u64 {
    let exp_all_ones = (1u64 << fmt.exp_bits) - 1;
    pack_bits(sign, exp_all_ones, 0, fmt)
}

/// Add `value` shifted left by `word_idx * 64 + sh` bits into the array.
fn add_chunk(arr: &mut [u64; WORDS], mut idx: usize, value: u64) {
    let mut carry = value as u128;
    while carry != 0 {
        debug_assert!(idx < WORDS);
        if idx >= WORDS {
            break;
        }
        let sum = arr[idx] as u128 + carry;
        arr[idx] = sum as u64;
        carry = sum >> 64;
        idx += 1;
    }
}

/// Add a 128-bit unsigned mantissa at absolute bit position `bit_pos` (i.e.
/// value is `mantissa * 2^bit_pos`).
fn add_shifted(arr: &mut [u64; WORDS], bit_pos: i32, mantissa: u128) {
    debug_assert!(bit_pos >= BASE_EXP);
    let offset = (bit_pos - BASE_EXP) as usize;
    let word = offset / 64;
    let sh = offset % 64;
    let lo = mantissa as u64;
    let hi = (mantissa >> 64) as u64;
    if sh == 0 {
        add_chunk(arr, word, lo);
        add_chunk(arr, word + 1, hi);
    } else {
        add_chunk(arr, word, lo << sh);
        add_chunk(arr, word + 1, (hi << sh) | (lo >> (64 - sh)));
        add_chunk(arr, word + 2, hi >> (64 - sh));
    }
}

fn cmp_big(a: &[u64; WORDS], b: &[u64; WORDS]) -> core::cmp::Ordering {
    for i in (0..WORDS).rev() {
        match a[i].cmp(&b[i]) {
            core::cmp::Ordering::Equal => {}
            other => return other,
        }
    }
    core::cmp::Ordering::Equal
}

fn add_big(a: &[u64; WORDS], b: &[u64; WORDS]) -> [u64; WORDS] {
    let mut out = [0u64; WORDS];
    let mut carry = 0u128;
    for i in 0..WORDS {
        let sum = a[i] as u128 + b[i] as u128 + carry;
        out[i] = sum as u64;
        carry = sum >> 64;
    }
    debug_assert!(carry == 0);
    out
}

/// Subtract `smaller` from `larger`; caller guarantees `larger >= smaller`.
fn sub_big(larger: &[u64; WORDS], smaller: &[u64; WORDS]) -> [u64; WORDS] {
    let mut out = [0u64; WORDS];
    let mut borrow = 0i128;
    for i in 0..WORDS {
        let diff = larger[i] as i128 - smaller[i] as i128 - borrow;
        if diff < 0 {
            out[i] = (diff + (1i128 << 64)) as u64;
            borrow = 1;
        } else {
            out[i] = diff as u64;
            borrow = 0;
        }
    }
    debug_assert!(borrow == 0);
    out
}

fn get_bit(arr: &[u64; WORDS], bit_pos: i32) -> bool {
    if bit_pos < BASE_EXP {
        return false;
    }
    let idx = (bit_pos - BASE_EXP) as usize;
    if idx >= TOTAL_BITS {
        return false;
    }
    (arr[idx / 64] >> (idx % 64)) & 1 != 0
}

/// Whether any bit strictly below `bit_pos` is set.
fn any_below(arr: &[u64; WORDS], bit_pos: i32) -> bool {
    if bit_pos <= BASE_EXP {
        return false;
    }
    let end = (bit_pos - BASE_EXP) as usize;
    if end >= TOTAL_BITS {
        return arr.iter().any(|&w| w != 0);
    }
    let full_words = end / 64;
    if arr[..full_words].iter().any(|&w| w != 0) {
        return true;
    }
    let rem = end % 64;
    if rem != 0 {
        let mask = (1u64 << rem) - 1;
        return arr[full_words] & mask != 0;
    }
    false
}

fn highest_bit(arr: &[u64; WORDS]) -> Option<i32> {
    for i in (0..WORDS).rev() {
        if arr[i] != 0 {
            let leading = arr[i].leading_zeros() as i32;
            let bit_in_word = 63 - leading;
            return Some(BASE_EXP + (i as i32) * 64 + bit_in_word);
        }
    }
    None
}

/// Round an exact nonzero magnitude (stored at fixed point) to `fmt` with
/// round-to-nearest, ties-to-even.
fn round_big(arr: &[u64; WORDS], sign: u64, fmt: Format) -> u64 {
    let h = match highest_bit(arr) {
        Some(h) => h,
        None => return pack_bits(0, 0, 0, fmt),
    };
    let mant_bits = fmt.mant_bits;
    let p = mant_bits + 1;
    let min_normal_exp = 1 - fmt.bias;
    let sub_min_exp = min_normal_exp - mant_bits as i32;
    let max_finite_exp = ((1u32 << fmt.exp_bits) - 2) as i32 - fmt.bias;

    if h >= min_normal_exp {
        // Normal result (possibly overflowing to infinity).
        let mut sig = 0u64;
        for k in 0..p {
            sig = (sig << 1) | u64::from(get_bit(arr, h - k as i32));
        }
        let round_bit = get_bit(arr, h - p as i32);
        let sticky = any_below(arr, h - p as i32);
        let mut top = h;
        if round_bit && (sticky || (sig & 1) != 0) {
            sig += 1;
            if sig == (1u64 << p) {
                sig >>= 1;
                top += 1;
            }
        }
        if top > max_finite_exp {
            return inf_bits(sign, fmt);
        }
        let exp_field = (top + fmt.bias) as u64;
        let frac = sig & ((1u64 << mant_bits) - 1);
        pack_bits(sign, exp_field, frac, fmt)
    } else {
        // Subnormal (or zero) result. Quantum is 2^sub_min_exp.
        let mut q = 0u64;
        for i in 0..mant_bits {
            if get_bit(arr, sub_min_exp + i as i32) {
                q |= 1u64 << i;
            }
        }
        let round_pos = sub_min_exp - 1;
        let round_bit = get_bit(arr, round_pos);
        let sticky = any_below(arr, round_pos);
        if round_bit && (sticky || (q & 1) != 0) {
            q += 1;
        }
        if q == (1u64 << mant_bits) {
            // Rounding carried into the smallest normal.
            pack_bits(sign, 1, 0, fmt)
        } else {
            pack_bits(sign, 0, q, fmt)
        }
    }
}

fn fma_bits(a: f64, b: f64, c: f64, fmt: Format) -> u64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return nan_bits(fmt);
    }
    let sign_a = a.to_bits() >> 63;
    let sign_b = b.to_bits() >> 63;
    let sign_c = c.to_bits() >> 63;
    let a_inf = a.is_infinite();
    let b_inf = b.is_infinite();
    let c_inf = c.is_infinite();

    // 0 * inf is invalid (NaN), even when c is finite.
    if (a_inf && b == 0.0) || (b_inf && a == 0.0) {
        return nan_bits(fmt);
    }
    if a_inf || b_inf {
        let product_sign = sign_a ^ sign_b;
        if c_inf && sign_c != product_sign {
            return nan_bits(fmt);
        }
        return inf_bits(product_sign, fmt);
    }
    if c_inf {
        return inf_bits(sign_c, fmt);
    }

    let a_zero = a == 0.0;
    let b_zero = b == 0.0;
    let c_zero = c == 0.0;

    if a_zero || b_zero {
        if c_zero {
            let product_sign = sign_a ^ sign_b;
            let zero_sign = if product_sign == sign_c {
                product_sign
            } else {
                0
            };
            return pack_bits(zero_sign, 0, 0, fmt);
        }
        // Product is exactly zero; result is c (already round-to-target when
        // callers widen f32 values to f64).
        let mut arr = [0u64; WORDS];
        let (_, mc, ec) = decompose_f64(c);
        add_shifted(&mut arr, ec, mc as u128);
        return round_big(&arr, sign_c, fmt);
    }

    let (_, ma, ea) = decompose_f64(a);
    let (_, mb, eb) = decompose_f64(b);
    let prod = (ma as u128) * (mb as u128);
    let prod_exp = ea + eb;
    let prod_sign = sign_a ^ sign_b;

    if c_zero {
        let mut arr = [0u64; WORDS];
        add_shifted(&mut arr, prod_exp, prod);
        return round_big(&arr, prod_sign, fmt);
    }

    let (_, mc, ec) = decompose_f64(c);
    let mut prod_big = [0u64; WORDS];
    let mut c_big = [0u64; WORDS];
    add_shifted(&mut prod_big, prod_exp, prod);
    add_shifted(&mut c_big, ec, mc as u128);

    if prod_sign == sign_c {
        let sum = add_big(&prod_big, &c_big);
        round_big(&sum, prod_sign, fmt)
    } else {
        match cmp_big(&prod_big, &c_big) {
            core::cmp::Ordering::Greater => round_big(&sub_big(&prod_big, &c_big), prod_sign, fmt),
            core::cmp::Ordering::Less => round_big(&sub_big(&c_big, &prod_big), sign_c, fmt),
            core::cmp::Ordering::Equal => pack_bits(0, 0, 0, fmt),
        }
    }
}

/// Pure-Rust correctly-rounded `a * b + c` for f64 (single rounding).
#[inline]
pub(crate) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    f64::from_bits(fma_bits(a, b, c, F64_FORMAT))
}

/// Pure-Rust correctly-rounded `a * b + c` for f32 (single rounding).
#[inline]
pub(crate) fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    f32::from_bits(fma_bits(a as f64, b as f64, c as f64, F32_FORMAT) as u32)
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;

    #[test]
    fn special_values() {
        assert!(fma_f64(f64::NAN, 1.0, 0.0).is_nan());
        assert!(fma_f64(0.0, f64::INFINITY, 0.0).is_nan());
        assert_eq!(fma_f64(f64::INFINITY, 2.0, 1.0), f64::INFINITY);
        assert_eq!(fma_f64(f64::INFINITY, -2.0, 1.0), f64::NEG_INFINITY);
        assert!(fma_f64(f64::INFINITY, -2.0, f64::INFINITY).is_nan());
        assert_eq!(fma_f64(0.0, -1.0, -0.0).to_bits(), (-0.0f64).to_bits());
        assert_eq!(fma_f64(-0.0, 1.0, 0.0).to_bits(), 0.0f64.to_bits());
        assert_eq!(
            fma_f32(0.0, -1.0f32, -0.0f32).to_bits(),
            (-0.0f32).to_bits()
        );
    }

    #[test]
    fn known_values() {
        // 1 + 2^-53 * 2^-53 => 1 + 2^-106 rounds to 1.
        assert_eq!(fma_f64(2.0f64.powi(-53), 2.0f64.powi(-53), 1.0), 1.0);
        // Exact example from IEEE 754: (1 + 2^-52) * (1 + 2^-52) - (1 + 2^-51)
        // = 2^-104, which separate multiply+add loses through cancellation.
        let x = 1.0 + 2.0f64.powi(-52);
        let c = -(1.0 + 2.0f64.powi(-51));
        let expected = 2.0f64.powi(-104);
        assert_eq!(fma_f64(x, x, c), expected);
        // Subnormal output.
        let tiny = f64::from_bits(1);
        assert_eq!(fma_f64(1.0, 0.5, tiny), 0.5 + tiny);
        let v = fma_f64(1.0, tiny, tiny);
        assert_eq!(v.to_bits(), 2);
        // f32 cancellation.
        let x32 = 1.0f32 + 2.0f32.powi(-23);
        let c32 = -(1.0f32 + 2.0f32.powi(-22));
        assert_eq!(fma_f32(x32, x32, c32), 2.0f32.powi(-46));
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    #[test]
    fn matches_std_mul_add_for_random_and_edge_bit_patterns() {
        use std::primitive::f32 as std_f32;
        use std::primitive::f64 as std_f64;
        let _ = std_f32::MAX;
        let _ = std_f64::MAX;
        let mut state = 0x1234_5678_9abc_def0u64;
        for _ in 0..20_000 {
            let bits_a = xorshift64(&mut state);
            let bits_b = xorshift64(&mut state);
            let bits_c = xorshift64(&mut state);
            // Bias toward finite values but keep special bit patterns too.
            let (rb, rc) = (xorshift64(&mut state), xorshift64(&mut state));
            let a = if rb & 7 == 0 {
                f64::from_bits(bits_a)
            } else {
                let exp = ((bits_a >> 52) & 0x7ff).clamp(1, 2046);
                f64::from_bits((bits_a & 0x800f_ffff_ffff_ffff) | (exp << 52))
            };
            let b = if rb & 8 == 0 {
                f64::from_bits(bits_b)
            } else {
                let exp = ((bits_b >> 52) & 0x7ff).clamp(1, 2046);
                f64::from_bits((bits_b & 0x800f_ffff_ffff_ffff) | (exp << 52))
            };
            let c = if rc & 7 == 0 {
                f64::from_bits(bits_c)
            } else {
                let exp = ((bits_c >> 52) & 0x7ff).clamp(1, 2046);
                f64::from_bits((bits_c & 0x800f_ffff_ffff_ffff) | (exp << 52))
            };
            let got = fma_f64(a, b, c);
            let expected = std_f64::mul_add(a, b, c);
            if expected.is_nan() {
                assert!(got.is_nan(), "a={a:e} b={b:e} c={c:e}");
            } else {
                assert_eq!(
                    got.to_bits(),
                    expected.to_bits(),
                    "a={a:e} ({:016X}) b={b:e} c={c:e}",
                    a.to_bits()
                );
            }

            let a32 = f32::from_bits((xorshift64(&mut state) & 0xffff_ffff) as u32);
            let b32 = f32::from_bits((xorshift64(&mut state) & 0xffff_ffff) as u32);
            let c32 = f32::from_bits((xorshift64(&mut state) & 0xffff_ffff) as u32);
            let got32 = fma_f32(a32, b32, c32);
            let expected32 = std_f32::mul_add(a32, b32, c32);
            if expected32.is_nan() {
                assert!(got32.is_nan());
            } else {
                assert_eq!(
                    got32.to_bits(),
                    expected32.to_bits(),
                    "f32 a={a32:e} b={b32:e} c={c32:e}"
                );
            }
        }
    }
}
