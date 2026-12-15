//! Pure-Rust IEEE 754 binary16 (`float16`) representation.
//!
//! NumPy 2.5.5 reference: `numpy/_core/src/multiarray/half.hpp` and the
//! `npy_half_to_float` / `npy_float_to_half` conversion loops in
//! `numpy/_core/src/multiarray/arraytypes.c.src`. Conversions round to
//! nearest, ties to even and preserve signed zero, NaN, and infinity.

use core::cmp::Ordering;
use core::fmt;

/// IEEE 754 binary16 value stored as its raw 16 bits.
#[derive(Copy, Clone, Default)]
pub struct Float16(u16);

impl Float16 {
    /// Zero (`+0.0`).
    pub const ZERO: Self = Self(0x0000);
    /// One (`1.0`).
    pub const ONE: Self = Self(0x3c00);
    /// Quiet NaN.
    pub const NAN: Self = Self(0x7e00);
    /// Positive infinity.
    pub const INFINITY: Self = Self(0x7c00);
    /// Negative infinity.
    pub const NEG_INFINITY: Self = Self(0xfc00);
    /// Largest finite value (`65504.0`).
    pub const MAX: Self = Self(0x7bff);
    /// Smallest positive normal value (`2^-14`).
    pub const MIN_POSITIVE: Self = Self(0x0400);

    /// Builds a `Float16` from raw binary16 bits.
    #[inline]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    /// Returns the raw binary16 bits.
    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Converts a `f32` to binary16, rounding to nearest with ties to even.
    pub fn from_f32(value: f32) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;

        if exp == 0xff {
            if mant == 0 {
                return Self(sign | 0x7c00);
            }
            let mut m = (mant >> 13) as u16;
            if m == 0 {
                m = 1;
            }
            return Self(sign | 0x7c00 | m);
        }
        if exp == 0 {
            // f32 zero/subnormal is far below binary16's smallest subnormal.
            return Self(sign);
        }

        let unbiased = exp - 127;
        if unbiased > 15 {
            return Self(sign | 0x7c00);
        }

        let sig = (1u32 << 23) | mant;
        if unbiased >= -14 {
            let shift = 13u32;
            let q = sig >> shift;
            let rem = sig & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            let mut rounded = q + u32::from(rem > half || (rem == half && (q & 1) == 1));
            let mut half_exp = unbiased + 15;
            if rounded == 0x800 {
                rounded >>= 1;
                half_exp += 1;
            }
            if half_exp >= 31 {
                return Self(sign | 0x7c00);
            }
            Self(sign | ((half_exp as u16) << 10) | ((rounded as u16) & 0x03ff))
        } else {
            let shift = (-unbiased - 1) as u32;
            if shift > 24 {
                return Self(sign);
            }
            let q = sig >> shift;
            let rem = sig & ((1u32 << shift) - 1);
            let half = 1u32 << (shift - 1);
            let rounded = q + u32::from(rem > half || (rem == half && (q & 1) == 1));
            if rounded >= 0x400 {
                return Self(sign | 0x0400);
            }
            Self(sign | (rounded as u16))
        }
    }

    /// Converts an `f64` directly to binary16, rounding to nearest with ties
    /// to even (avoids double rounding through `f32`).
    pub fn from_f64(value: f64) -> Self {
        let bits = value.to_bits();
        let sign = ((bits >> 48) & 0x8000) as u16;
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let mant = bits & 0x000f_ffff_ffff_ffff;

        if exp == 0x7ff {
            if mant == 0 {
                return Self(sign | 0x7c00);
            }
            let mut m = (mant >> 42) as u16;
            if m == 0 {
                m = 1;
            }
            return Self(sign | 0x7c00 | m);
        }
        if exp == 0 {
            // f64 zero/subnormal is far below binary16's smallest subnormal.
            return Self(sign);
        }

        let unbiased = exp - 1023;
        if unbiased > 15 {
            return Self(sign | 0x7c00);
        }

        let sig = (1u64 << 52) | mant;
        if unbiased >= -14 {
            let shift = 42u32;
            let q = sig >> shift;
            let rem = sig & ((1u64 << shift) - 1);
            let half = 1u64 << (shift - 1);
            let mut rounded = q + u64::from(rem > half || (rem == half && (q & 1) == 1));
            let mut half_exp = unbiased + 15;
            if rounded == 0x800 {
                rounded >>= 1;
                half_exp += 1;
            }
            if half_exp >= 31 {
                return Self(sign | 0x7c00);
            }
            Self(sign | ((half_exp as u16) << 10) | ((rounded as u16) & 0x03ff))
        } else {
            let shift = (28 - unbiased) as u32;
            if shift > 53 {
                return Self(sign);
            }
            let q = sig >> shift;
            let rem = sig & ((1u64 << shift) - 1);
            let half = 1u64 << (shift - 1);
            let rounded = q + u64::from(rem > half || (rem == half && (q & 1) == 1));
            if rounded >= 0x400 {
                return Self(sign | 0x0400);
            }
            Self(sign | (rounded as u16))
        }
    }

    /// Widens this binary16 value to `f32` exactly.
    pub fn to_f32(self) -> f32 {
        let bits = self.0;
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = (bits >> 10) & 0x1f;
        let mant = (bits & 0x03ff) as u32;
        match exp {
            0 => {
                if mant == 0 {
                    f32::from_bits(sign)
                } else {
                    let mut e = -14i32;
                    let mut m = mant;
                    while (m & 0x0400) == 0 {
                        m <<= 1;
                        e -= 1;
                    }
                    m &= 0x03ff;
                    let f_exp = (e + 127) as u32;
                    f32::from_bits(sign | (f_exp << 23) | (m << 13))
                }
            }
            0x1f => {
                if mant == 0 {
                    f32::from_bits(sign | 0x7f80_0000)
                } else {
                    f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
                }
            }
            _ => {
                let f_exp = (exp as i32 - 15 + 127) as u32;
                f32::from_bits(sign | (f_exp << 23) | (mant << 13))
            }
        }
    }

    /// Widens this binary16 value to `f64` exactly.
    #[inline]
    pub fn to_f64(self) -> f64 {
        self.to_f32() as f64
    }

    /// Returns `true` for NaN values.
    #[inline]
    pub fn is_nan(self) -> bool {
        (self.0 & 0x7c00) == 0x7c00 && (self.0 & 0x03ff) != 0
    }

    /// Returns `true` for positive or negative infinity.
    #[inline]
    pub fn is_infinite(self) -> bool {
        (self.0 & 0x7fff) == 0x7c00
    }

    /// Returns `true` for finite values (including zero and subnormals).
    #[inline]
    pub fn is_finite(self) -> bool {
        (self.0 & 0x7c00) != 0x7c00
    }

    /// Returns `true` for `+0.0` or `-0.0`.
    #[inline]
    pub fn is_zero(self) -> bool {
        (self.0 & 0x7fff) == 0
    }

    /// Returns `true` if the sign bit is set.
    #[inline]
    pub fn is_sign_negative(self) -> bool {
        (self.0 & 0x8000) != 0
    }
}

impl From<f32> for Float16 {
    #[inline]
    fn from(value: f32) -> Self {
        Self::from_f32(value)
    }
}

impl From<f64> for Float16 {
    #[inline]
    fn from(value: f64) -> Self {
        Self::from_f64(value)
    }
}

impl From<Float16> for f32 {
    #[inline]
    fn from(value: Float16) -> Self {
        value.to_f32()
    }
}

impl From<Float16> for f64 {
    #[inline]
    fn from(value: Float16) -> Self {
        value.to_f64()
    }
}

impl PartialEq for Float16 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.to_f32() == other.to_f32()
    }
}

impl PartialOrd for Float16 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.to_f32().partial_cmp(&other.to_f32())
    }
}

impl fmt::Debug for Float16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_f32(), f)
    }
}

impl fmt::Display for Float16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.to_f32(), f)
    }
}
