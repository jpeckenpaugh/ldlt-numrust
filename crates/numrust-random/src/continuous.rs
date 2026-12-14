//! NumPy 2.5.5-compatible continuous distributions on [`crate::Generator`].
//!
//! Reference: NumPy 2.5.5 `numpy/random/src/distributions/distributions.c`
//! and `numpy/random/src/distributions/ziggurat_constants.h`, plus the
//! relevant methods in `numpy/random/_generator.pyx`.
//!
//! # Float exactness and tolerance policy
//!
//! * `random`, `bytes`, `next_double`, and `next_float` reproduce NumPy's
//!   bit-to-float arithmetic exactly on every IEEE-754 platform.
//! * `uniform` (`low + (high - low) * u`) and `normal`
//!   (`loc + scale * x`) use the crate's pure-Rust single-rounding FMA
//!   (`crate::fma`) to match the FMA contraction present in the macOS arm64
//!   NumPy 2.5.5 oracle build, bit-exactly. Ziggurat rejection comparisons
//!   also use the same FMA. The `*_f32` extension methods use explicit `f32`
//!   arithmetic matching the derived reference formulas (separate multiply
//!   and add).
//! * `standard_normal` and `standard_exponential` Ziggurat fast paths and
//!   `exponential`'s final `scale * x` multiply are exact. The rare rejection
//!   and tail branches call `exp`/`log1p` (or `expf`/`log1pf`). NumPy uses
//!   the platform libm there, so those values may drift by a few ULP from the
//!   macOS arm64 oracle; the checked-in integration tests allow <= 4 ULP for
//!   those methods and assert exactness where this crate's deterministic
//!   math matches. Stream advancement is unaffected because branch/retry
//!   decisions operate on the same raw bit patterns.
//! * `bytes` reproduces NumPy's `Generator.bytes(length)` quirk: length 0
//!   computes `n_uint32 = 1` and consumes one `next_u32` before returning an
//!   empty slice, leaving PCG64's 32-bit cache populated.
//!
//! # Float32 extensions
//!
//! `random_f32`, `standard_normal_f32`, and `standard_exponential_f32` match
//! NumPy's public `dtype=float32` methods. `uniform_f32`, `normal_f32`, and
//! `exponential_f32` are Rust extensions derived with public NumPy float32
//! primitives and explicit float32 arithmetic (`low + (high-low)*u`,
//! `loc + scale*x`, `scale*x`); NumPy 2.5.5's public `uniform`/`normal`/
//! `exponential` methods are float64-only and reject a `dtype=` keyword. This
//! Rust API separates float64 and float32 by method name instead of runtime
//! dtype dispatch, so NumPy's unsupported-dtype and unexpected-keyword
//! `TypeError` contracts are compile-time errors here. Continuous distribution
//! parameters are scalars and outputs are caller-provided slices (no array
//! crate yet), so NumPy's broadcast-array parameter forms and their
//! `OverflowError: Range exceeds valid bounds` array message are not
//! represented; scalar range validation raises
//! [`UniformError::RangeOverflow`].

use core::fmt;

use crate::bit_generator::BitGenerator;
use crate::fma::{fma_f32, fma_f64};
use crate::generator::Generator;
use crate::math::{exp_f32, exp_f64, log1p_f32, log1p_f64};
use crate::ziggurat_constants::{
    FE_DOUBLE, FE_FLOAT_BITS, FI_DOUBLE, FI_FLOAT_BITS, KE_DOUBLE, KE_FLOAT, KI_DOUBLE, KI_FLOAT,
    WE_DOUBLE, WE_FLOAT_BITS, WI_DOUBLE, WI_FLOAT_BITS, ZIGGURAT_EXP_R, ZIGGURAT_EXP_R_F,
    ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_INV_R_F, ZIGGURAT_NOR_R, ZIGGURAT_NOR_R_F,
};

/// Error returned by [`Generator::uniform`] and its float32 extension for an
/// invalid `[low, high)` range.
///
/// Mirrors the two exception classes raised by NumPy 2.5.5's
/// `Generator.uniform` scalar path:
/// * `ValueError: high - low < 0` (including a `-0.0` range from
///   `low = 0.0, high = -0.0`), represented by [`UniformError::ReversedRange`].
/// * `OverflowError: high - low range exceeds valid bounds` (NaN, infinite, or
///   overflowing finite subtraction), represented by [`UniformError::RangeOverflow`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniformError {
    /// `high - low` is negative or `-0.0`.
    ReversedRange,
    /// `high - low` is NaN, infinite, or overflowed to infinity.
    RangeOverflow,
}

impl fmt::Display for UniformError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UniformError::ReversedRange => f.write_str("high - low < 0"),
            UniformError::RangeOverflow => f.write_str("high - low range exceeds valid bounds"),
        }
    }
}

/// Error returned by [`Generator::normal`] and [`Generator::exponential`]
/// (and their float32 extensions) for a negative scale.
///
/// NumPy's `CONS_NON_NEGATIVE` check rejects negative finite values, `-inf`,
/// and `-0.0` (via the sign bit), while accepting NaN and positive infinity.
/// Mirrors `ValueError: scale < 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleError {
    /// `scale` is negative, `-inf`, or `-0.0`. NaN is accepted.
    NegativeScale,
}

impl fmt::Display for ScaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("scale < 0")
    }
}

#[inline]
fn validate_uniform_f64(low: f64, high: f64) -> Result<f64, UniformError> {
    let range = high - low;
    if !range.is_finite() {
        return Err(UniformError::RangeOverflow);
    }
    if range.is_sign_negative() {
        return Err(UniformError::ReversedRange);
    }
    Ok(range)
}

#[inline]
fn validate_uniform_f32(low: f32, high: f32) -> Result<f32, UniformError> {
    let range = high - low;
    if !range.is_finite() {
        return Err(UniformError::RangeOverflow);
    }
    if range.is_sign_negative() {
        return Err(UniformError::ReversedRange);
    }
    Ok(range)
}

#[inline]
fn validate_scale_f64(scale: f64) -> Result<(), ScaleError> {
    if scale.is_nan() || !scale.is_sign_negative() {
        Ok(())
    } else {
        Err(ScaleError::NegativeScale)
    }
}

#[inline]
fn validate_scale_f32(scale: f32) -> Result<(), ScaleError> {
    if scale.is_nan() || !scale.is_sign_negative() {
        Ok(())
    } else {
        Err(ScaleError::NegativeScale)
    }
}

/// NumPy's `next_double`: delegates to the bit generator (64-bit generators
/// use `(next_uint64 >> 11) * 2^-53`; MT19937 uses its legacy 53-bit split).
#[inline]
pub(crate) fn next_double<B: BitGenerator>(bitgen: &mut B) -> f64 {
    bitgen.next_double()
}

/// NumPy's `next_float`: `(next_uint32 >> 8) * 2^-24`.
#[inline]
fn next_float<B: BitGenerator>(bitgen: &mut B) -> f32 {
    ((bitgen.next_u32() >> 8) as f32) * (1.0f32 / 16777216.0f32)
}

/// NumPy's `random_standard_normal` (stateless Marsaglia-Tsang Ziggurat).
pub(crate) fn standard_normal_f64<B: BitGenerator>(bitgen: &mut B) -> f64 {
    loop {
        let r = bitgen.next_u64();
        let idx = (r & 0xff) as usize;
        let r = r >> 8;
        let sign = r & 1;
        let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
        let mut x = (rabs as f64) * f64::from_bits(WI_DOUBLE[idx]);
        if sign & 1 != 0 {
            x = -x;
        }
        if rabs < KI_DOUBLE[idx] {
            return x;
        }
        if idx == 0 {
            loop {
                let xx = -ZIGGURAT_NOR_INV_R * log1p_f64(-next_double(bitgen));
                let yy = -log1p_f64(-next_double(bitgen));
                if yy + yy > xx * xx {
                    return if (rabs >> 8) & 1 != 0 {
                        -(ZIGGURAT_NOR_R + xx)
                    } else {
                        ZIGGURAT_NOR_R + xx
                    };
                }
            }
        } else {
            let fi_prev = f64::from_bits(FI_DOUBLE[idx - 1]);
            let fi_cur = f64::from_bits(FI_DOUBLE[idx]);
            let lhs = fma_f64(fi_prev - fi_cur, next_double(bitgen), fi_cur);
            if lhs < exp_f64(-0.5 * x * x) {
                return x;
            }
        }
    }
}

/// NumPy's `random_standard_normal_f`.
fn standard_normal_f32<B: BitGenerator>(bitgen: &mut B) -> f32 {
    loop {
        let r = bitgen.next_u32();
        let idx = (r & 0xff) as usize;
        let sign = (r >> 8) & 1;
        let rabs = (r >> 9) & 0x007f_ffff;
        let mut x = (rabs as f32) * f32::from_bits(WI_FLOAT_BITS[idx]);
        if sign & 1 != 0 {
            x = -x;
        }
        if rabs < KI_FLOAT[idx] {
            return x;
        }
        if idx == 0 {
            loop {
                let xx = -ZIGGURAT_NOR_INV_R_F * log1p_f32(-next_float(bitgen));
                let yy = -log1p_f32(-next_float(bitgen));
                if yy + yy > xx * xx {
                    return if (rabs >> 8) & 1 != 0 {
                        -(ZIGGURAT_NOR_R_F + xx)
                    } else {
                        ZIGGURAT_NOR_R_F + xx
                    };
                }
            }
        } else {
            let fi_prev = f32::from_bits(FI_FLOAT_BITS[idx - 1]);
            let fi_cur = f32::from_bits(FI_FLOAT_BITS[idx]);
            let lhs = fma_f32(fi_prev - fi_cur, next_float(bitgen), fi_cur);
            if lhs < exp_f32(-0.5 * x * x) {
                return x;
            }
        }
    }
}

/// NumPy's `random_standard_exponential` (`zig` Ziggurat).
pub(crate) fn standard_exponential_f64<B: BitGenerator>(bitgen: &mut B) -> f64 {
    loop {
        let mut ri = bitgen.next_u64();
        ri >>= 3;
        let idx = (ri & 0xff) as usize;
        ri >>= 8;
        let x = (ri as f64) * f64::from_bits(WE_DOUBLE[idx]);
        if ri < KE_DOUBLE[idx] {
            return x;
        }
        if idx == 0 {
            return ZIGGURAT_EXP_R - log1p_f64(-next_double(bitgen));
        }
        let fe_prev = f64::from_bits(FE_DOUBLE[idx - 1]);
        let fe_cur = f64::from_bits(FE_DOUBLE[idx]);
        let lhs = fma_f64(fe_prev - fe_cur, next_double(bitgen), fe_cur);
        if lhs < exp_f64(-x) {
            return x;
        }
    }
}

/// NumPy's `random_standard_exponential_f` (`zig` Ziggurat).
fn standard_exponential_f32<B: BitGenerator>(bitgen: &mut B) -> f32 {
    loop {
        let mut ri = bitgen.next_u32();
        ri >>= 1;
        let idx = (ri & 0xff) as usize;
        ri >>= 8;
        let x = (ri as f32) * f32::from_bits(WE_FLOAT_BITS[idx]);
        if ri < KE_FLOAT[idx] {
            return x;
        }
        if idx == 0 {
            return ZIGGURAT_EXP_R_F - log1p_f32(-next_float(bitgen));
        }
        let fe_prev = f32::from_bits(FE_FLOAT_BITS[idx - 1]);
        let fe_cur = f32::from_bits(FE_FLOAT_BITS[idx]);
        let lhs = fma_f32(fe_prev - fe_cur, next_float(bitgen), fe_cur);
        if lhs < exp_f32(-x) {
            return x;
        }
    }
}

impl<B: BitGenerator> Generator<B> {
    /// Fill `out` like `Generator.random(size=len(out), dtype=float64)`.
    ///
    /// Each draw is `(next_uint64 >> 11) * 2^-53`, bit-exact with NumPy.
    pub fn random(&mut self, out: &mut [f64]) {
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = next_double(bitgen);
        }
    }

    /// Fill `out` like `Generator.random(size=len(out), dtype=float32)`.
    ///
    /// Each draw is `(next_uint32 >> 8) * 2^-24`, consuming PCG64's 32-bit
    /// cache (odd draw counts leave `has_uint32 = true`).
    pub fn random_f32(&mut self, out: &mut [f32]) {
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = next_float(bitgen);
        }
    }

    /// Scalar form of [`Generator::random`].
    pub fn random_one(&mut self) -> f64 {
        next_double(self.bit_generator_mut())
    }

    /// Scalar form of [`Generator::random_f32`].
    pub fn random_f32_one(&mut self) -> f32 {
        next_float(self.bit_generator_mut())
    }

    /// Fill `out` like `Generator.uniform(low, high, size=len(out))`.
    ///
    /// The range `high - low` is validated before any draw, matching NumPy:
    /// non-finite ranges (including NaN and finite subtraction overflow)
    /// return [`UniformError::RangeOverflow`]; negative or `-0.0` ranges
    /// return [`UniformError::ReversedRange`]. `low == high` is valid and
    /// still consumes one draw per element.
    pub fn uniform(&mut self, low: f64, high: f64, out: &mut [f64]) -> Result<(), UniformError> {
        let range = validate_uniform_f64(low, high)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = fma_f64(range, next_double(bitgen), low);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::uniform`].
    pub fn uniform_one(&mut self, low: f64, high: f64) -> Result<f64, UniformError> {
        let range = validate_uniform_f64(low, high)?;
        Ok(fma_f64(range, next_double(self.bit_generator_mut()), low))
    }

    /// Float32 extension filling `out` with `low + (high - low) * random_f32`.
    ///
    /// NumPy 2.5.5's public `uniform` is float64-only; this matches the
    /// derived float32 reference formula using explicit float32 arithmetic
    /// (separate multiply and add) while applying the same range validation.
    pub fn uniform_f32(
        &mut self,
        low: f32,
        high: f32,
        out: &mut [f32],
    ) -> Result<(), UniformError> {
        let range = validate_uniform_f32(low, high)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let u = next_float(bitgen);
            *slot = low + range * u;
        }
        Ok(())
    }

    /// Scalar form of [`Generator::uniform_f32`].
    pub fn uniform_f32_one(&mut self, low: f32, high: f32) -> Result<f32, UniformError> {
        let range = validate_uniform_f32(low, high)?;
        let u = next_float(self.bit_generator_mut());
        Ok(low + range * u)
    }

    /// Fill `out` like `Generator.standard_normal(size=len(out), dtype=float64)`.
    ///
    /// Uses NumPy 2.5.5's stateless Ziggurat algorithm; there is no cached
    /// Gaussian state between draws.
    pub fn standard_normal(&mut self, out: &mut [f64]) {
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = standard_normal_f64(bitgen);
        }
    }

    /// Fill `out` like `Generator.standard_normal(size=len(out), dtype=float32)`.
    pub fn standard_normal_f32(&mut self, out: &mut [f32]) {
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = standard_normal_f32(bitgen);
        }
    }

    /// Scalar form of [`Generator::standard_normal`].
    pub fn standard_normal_one(&mut self) -> f64 {
        standard_normal_f64(self.bit_generator_mut())
    }

    /// Scalar form of [`Generator::standard_normal_f32`].
    pub fn standard_normal_f32_one(&mut self) -> f32 {
        standard_normal_f32(self.bit_generator_mut())
    }

    /// Fill `out` like `Generator.standard_exponential(size=len(out), dtype=float64, method="zig")`.
    pub fn standard_exponential(&mut self, out: &mut [f64]) {
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = standard_exponential_f64(bitgen);
        }
    }

    /// Fill `out` like `Generator.standard_exponential(size=len(out), dtype=float32, method="zig")`.
    pub fn standard_exponential_f32(&mut self, out: &mut [f32]) {
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            *slot = standard_exponential_f32(bitgen);
        }
    }

    /// Scalar form of [`Generator::standard_exponential`].
    pub fn standard_exponential_one(&mut self) -> f64 {
        standard_exponential_f64(self.bit_generator_mut())
    }

    /// Scalar form of [`Generator::standard_exponential_f32`].
    pub fn standard_exponential_f32_one(&mut self) -> f32 {
        standard_exponential_f32(self.bit_generator_mut())
    }

    /// Fill `out` like `Generator.normal(loc, scale, size=len(out))`.
    ///
    /// Computes `loc + scale * standard_normal` with a fused multiply-add.
    /// `scale` is validated before drawing: negative, `-inf`, and `-0.0`
    /// return [`ScaleError::NegativeScale`]; NaN and `+inf` are accepted.
    /// `scale == 0` still consumes one standard-normal draw per element.
    pub fn normal(&mut self, loc: f64, scale: f64, out: &mut [f64]) -> Result<(), ScaleError> {
        validate_scale_f64(scale)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let x = standard_normal_f64(bitgen);
            *slot = fma_f64(scale, x, loc);
        }
        Ok(())
    }

    /// Scalar form of [`Generator::normal`].
    pub fn normal_one(&mut self, loc: f64, scale: f64) -> Result<f64, ScaleError> {
        validate_scale_f64(scale)?;
        let x = standard_normal_f64(self.bit_generator_mut());
        Ok(fma_f64(scale, x, loc))
    }

    /// Float32 extension filling `out` with `loc + scale * standard_normal_f32`.
    ///
    /// Matches the derived float32 reference using explicit float32
    /// arithmetic (separate multiply and add), with the same scale validation.
    pub fn normal_f32(&mut self, loc: f32, scale: f32, out: &mut [f32]) -> Result<(), ScaleError> {
        validate_scale_f32(scale)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let x = standard_normal_f32(bitgen);
            *slot = loc + scale * x;
        }
        Ok(())
    }

    /// Scalar form of [`Generator::normal_f32`].
    pub fn normal_f32_one(&mut self, loc: f32, scale: f32) -> Result<f32, ScaleError> {
        validate_scale_f32(scale)?;
        let x = standard_normal_f32(self.bit_generator_mut());
        Ok(loc + scale * x)
    }

    /// Fill `out` like `Generator.exponential(scale, size=len(out))`.
    ///
    /// Computes `scale * standard_exponential` (NumPy's Ziggurat `zig`
    /// algorithm, not the inverse-CDF variant). `scale` follows the same
    /// non-negative validation as [`Generator::normal`]; `scale == 0` still
    /// consumes one standard-exponential draw per element.
    pub fn exponential(&mut self, scale: f64, out: &mut [f64]) -> Result<(), ScaleError> {
        validate_scale_f64(scale)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let x = standard_exponential_f64(bitgen);
            *slot = scale * x;
        }
        Ok(())
    }

    /// Scalar form of [`Generator::exponential`].
    pub fn exponential_one(&mut self, scale: f64) -> Result<f64, ScaleError> {
        validate_scale_f64(scale)?;
        let x = standard_exponential_f64(self.bit_generator_mut());
        Ok(scale * x)
    }

    /// Float32 extension filling `out` with `scale * standard_exponential_f32`.
    ///
    /// Matches the derived float32 reference using explicit float32
    /// arithmetic, with the same scale validation.
    pub fn exponential_f32(&mut self, scale: f32, out: &mut [f32]) -> Result<(), ScaleError> {
        validate_scale_f32(scale)?;
        let bitgen = self.bit_generator_mut();
        for slot in out.iter_mut() {
            let x = standard_exponential_f32(bitgen);
            *slot = scale * x;
        }
        Ok(())
    }

    /// Scalar form of [`Generator::exponential_f32`].
    pub fn exponential_f32_one(&mut self, scale: f32) -> Result<f32, ScaleError> {
        validate_scale_f32(scale)?;
        let x = standard_exponential_f32(self.bit_generator_mut());
        Ok(scale * x)
    }

    /// Fill `out` like `Generator.bytes(length = out.len())`.
    ///
    /// Draws `n_uint32 = max(1, ceil(length / 4))` full-range `uint32` values
    /// and packs them little-endian, truncated to `out.len()` bytes.
    ///
    /// As in NumPy 2.5.5, an empty slice (`length == 0`) still consumes one
    /// `next_u32` because Cython evaluates `((-1) // 4 + 1) == 1` before
    /// slicing to empty; PCG64's 32-bit cache is left populated. This is
    /// intentionally reproduced for stream compatibility.
    pub fn bytes(&mut self, out: &mut [u8]) {
        let n_uint32 = if out.is_empty() {
            1
        } else {
            (out.len() - 1) / 4 + 1
        };
        let bitgen = self.bit_generator_mut();
        let mut pos = 0usize;
        for _ in 0..n_uint32 {
            let word = bitgen.next_u32().to_le_bytes();
            if pos < out.len() {
                let take = core::cmp::min(4, out.len() - pos);
                out[pos..pos + take].copy_from_slice(&word[..take]);
                pos += take;
            }
        }
    }
}
