//! Pure-Rust `f32` math functions.
//!
//! Exact IEEE operations (`sqrt`, rounding, sign/abs, selections, bit-level
//! `copysign`) are implemented directly on `f32` bits. Transcendental
//! functions evaluate the double-precision kernel and round once to `f32`,
//! which stays well within the NumPy oracle's 4 ULP bound (and is usually
//! correctly rounded).

use crate::f64_impl as d;

const F32_SIGN_MASK: u32 = 0x8000_0000;
const F32_MANT_MASK: u32 = 0x007f_ffff;

#[inline]
fn signbit(x: f32) -> bool {
    (x.to_bits() & F32_SIGN_MASK) != 0
}

#[inline]
fn is_nan(x: f32) -> bool {
    x.is_nan()
}

#[inline]
fn is_inf(x: f32) -> bool {
    (x.to_bits() & 0x7fff_ffff) == 0x7f80_0000
}

#[inline]
fn copy_sign(mag: f32, sign: f32) -> f32 {
    f32::from_bits((mag.to_bits() & !F32_SIGN_MASK) | (sign.to_bits() & F32_SIGN_MASK))
}

pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & !F32_SIGN_MASK)
}

pub fn sign_f32(x: f32) -> f32 {
    if is_nan(x) {
        f32::NAN
    } else if x == 0.0 {
        0.0
    } else if x > 0.0 {
        1.0
    } else {
        -1.0
    }
}

pub fn reciprocal_f32(x: f32) -> f32 {
    1.0 / x
}

pub fn square_f32(x: f32) -> f32 {
    x * x
}

pub fn copysign_f32(x: f32, y: f32) -> f32 {
    copy_sign(x, y)
}

pub fn trunc_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    if exp >= 23 {
        return x;
    }
    if exp < 0 {
        return f32::from_bits(bits & F32_SIGN_MASK);
    }
    let frac_bits = (23 - exp) as u32;
    let mask = (1u32 << frac_bits) - 1;
    f32::from_bits(bits & !mask)
}

pub fn floor_f32(x: f32) -> f32 {
    let t = trunc_f32(x);
    if t == x {
        t
    } else if x < 0.0 {
        t - 1.0
    } else {
        t
    }
}

pub fn ceil_f32(x: f32) -> f32 {
    let t = trunc_f32(x);
    if t == x {
        t
    } else if x > 0.0 {
        t + 1.0
    } else {
        t
    }
}

pub fn rint_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits & F32_SIGN_MASK;
    let abs_bits = bits & !F32_SIGN_MASK;
    let exp_field = (abs_bits >> 23) & 0xff;
    if exp_field >= 127 + 23 {
        return x;
    }
    if (0x3f00_0000..0x3f80_0000).contains(&abs_bits) {
        // 0.5 <= |x| < 1: ties to even (0), larger magnitude rounds to 1.
        if abs_bits > 0x3f00_0000 {
            return f32::from_bits(sign | 0x3f80_0000);
        }
        return f32::from_bits(sign);
    }
    if abs_bits < 0x3f00_0000 {
        return f32::from_bits(sign);
    }
    let exp = exp_field as i32 - 127;
    let frac_bits = (23 - exp) as u32;
    let mant = 0x0080_0000u32 | (abs_bits & F32_MANT_MASK);
    let mask = (1u32 << frac_bits) - 1;
    let rem = mant & mask;
    let half = 1u32 << (frac_bits - 1);
    let mut q = mant >> frac_bits;
    if rem > half || (rem == half && (q & 1) != 0) {
        q += 1;
    }
    copy_sign(q as f32, f32::from_bits(sign))
}

pub fn deg2rad_f32(x: f32) -> f32 {
    x * f32::from_bits(0x3c8e_fa35)
}

pub fn rad2deg_f32(x: f32) -> f32 {
    x * f32::from_bits(0x4265_2ee0)
}

pub fn sqrt_f32(x: f32) -> f32 {
    if is_nan(x) || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 || is_inf(x) {
        return x;
    }
    let bits = x.to_bits();
    let frac = bits & F32_MANT_MASK;
    let exp_field = ((bits >> 23) & 0xff) as i32;
    let (mant, e): (u64, i32) = if exp_field == 0 {
        let mut m = frac;
        let mut e = -149i32;
        while (m & (1 << 23)) == 0 {
            m <<= 1;
            e -= 1;
        }
        (m as u64, e)
    } else {
        ((frac | (1 << 23)) as u64, exp_field - 150)
    };
    let parity = e & 1;
    let mut mant = mant as u128;
    if parity != 0 {
        mant *= 2;
    }
    let t = (e - parity) / 2;
    let b = 40u32;
    let a = mant << (2 * b);
    let q = d::isqrt_u128(a);
    // Normalize the integer sqrt to a 24-bit significand.
    let k = (127 - mant.leading_zeros() as i32) / 2;
    let shift = b as i32 - (23 - k);
    if shift <= 0 {
        return f32::NAN;
    }
    let sh = shift as u32;
    let mut sig = (q >> sh) as u64;
    let rem = q & ((1u128 << sh) - 1);
    let half = 1u128 << (sh - 1);
    if rem > half || (rem == half && (sig & 1) != 0) {
        sig += 1;
    }
    let mut exp_res = k + t + 127;
    if sig >= (1u64 << 24) {
        sig >>= 1;
        exp_res += 1;
    }
    let frac_res = (sig as u32) & F32_MANT_MASK;
    f32::from_bits(((exp_res as u32) << 23) | frac_res)
}

pub fn maximum_f32(a: f32, b: f32) -> f32 {
    if is_nan(a) || is_nan(b) {
        return f32::NAN;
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

pub fn minimum_f32(a: f32, b: f32) -> f32 {
    if is_nan(a) || is_nan(b) {
        return f32::NAN;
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

pub fn fmax_f32(a: f32, b: f32) -> f32 {
    if is_nan(a) {
        return b;
    }
    if is_nan(b) {
        return a;
    }
    maximum_f32(a, b)
}

pub fn fmin_f32(a: f32, b: f32) -> f32 {
    if is_nan(a) {
        return b;
    }
    if is_nan(b) {
        return a;
    }
    minimum_f32(a, b)
}

pub fn exp_f32(x: f32) -> f32 {
    d::exp(x as f64) as f32
}

pub fn exp2_f32(x: f32) -> f32 {
    d::exp2(x as f64) as f32
}

pub fn expm1_f32(x: f32) -> f32 {
    d::expm1(x as f64) as f32
}

pub fn log_f32(x: f32) -> f32 {
    d::log(x as f64) as f32
}

pub fn log2_f32(x: f32) -> f32 {
    d::log2(x as f64) as f32
}

pub fn log10_f32(x: f32) -> f32 {
    d::log10(x as f64) as f32
}

pub fn log1p_f32(x: f32) -> f32 {
    d::log1p(x as f64) as f32
}

pub fn cbrt_f32(x: f32) -> f32 {
    d::cbrt(x as f64) as f32
}

pub fn sin_f32(x: f32) -> f32 {
    d::sin(x as f64) as f32
}

pub fn cos_f32(x: f32) -> f32 {
    d::cos(x as f64) as f32
}

pub fn tan_f32(x: f32) -> f32 {
    d::tan(x as f64) as f32
}

pub fn arcsin_f32(x: f32) -> f32 {
    d::arcsin(x as f64) as f32
}

pub fn arccos_f32(x: f32) -> f32 {
    d::arccos(x as f64) as f32
}

pub fn arctan_f32(x: f32) -> f32 {
    d::arctan(x as f64) as f32
}

pub fn sinh_f32(x: f32) -> f32 {
    d::sinh(x as f64) as f32
}

pub fn cosh_f32(x: f32) -> f32 {
    d::cosh(x as f64) as f32
}

pub fn tanh_f32(x: f32) -> f32 {
    d::tanh(x as f64) as f32
}

pub fn arcsinh_f32(x: f32) -> f32 {
    d::arcsinh(x as f64) as f32
}

pub fn arccosh_f32(x: f32) -> f32 {
    d::arccosh(x as f64) as f32
}

pub fn arctanh_f32(x: f32) -> f32 {
    d::arctanh(x as f64) as f32
}

pub fn power_f32(x: f32, y: f32) -> f32 {
    d::power(x as f64, y as f64) as f32
}

/// NumPy `float_power` upcasts float32 inputs to float64 and returns float64.
pub fn float_power_f32(x: f32, y: f32) -> f64 {
    d::float_power(x as f64, y as f64)
}

pub fn hypot_f32(a: f32, b: f32) -> f32 {
    d::hypot(a as f64, b as f64) as f32
}

pub fn arctan2_f32(y: f32, x: f32) -> f32 {
    d::arctan2(y as f64, x as f64) as f32
}

pub fn remainder_f32(a: f32, b: f32) -> f32 {
    d::remainder(a as f64, b as f64) as f32
}

pub fn mod_f32(a: f32, b: f32) -> f32 {
    remainder_f32(a, b)
}

pub fn divmod_f32(a: f32, b: f32) -> (f32, f32) {
    let (q, r) = d::divmod(a as f64, b as f64);
    (q as f32, r as f32)
}

pub fn logaddexp_f32(a: f32, b: f32) -> f32 {
    d::logaddexp(a as f64, b as f64) as f32
}

pub fn logaddexp2_f32(a: f32, b: f32) -> f32 {
    d::logaddexp2(a as f64, b as f64) as f32
}
