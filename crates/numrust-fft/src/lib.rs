//! `no_std`, zero-dependency FFT operations matching NumPy 2.5.5 semantics.
//!
//! Reference implementation: NumPy 2.5.5 `numpy/fft/_pocketfft.py`
//! (public `np.fft` wrappers, validation, axes/n/s handling, normalization)
//! and `numpy/fft/pocketfft/pocketfft_hdronly.h` (pocketfft backend).
//!
//! # Implementation
//!
//! The crate is `#![no_std]`, `#![forbid(unsafe_code)]`, and has no external
//! dependencies. By default it performs **no allocation**: every transform
//! takes caller-provided output and scratch slices (shifts take only an
//! output slice; frequency generators take an `f64` output slice). Enabled by
//! the optional `alloc` feature, `*_vec` convenience functions return
//! `alloc::vec::Vec` results and allocate their own scratch.
//!
//! The 1D kernel is a mixed-radix Cooley-Tukey transform (smallest prime
//! factor recursion) with a direct DFT for prime factors and lengths up to 4.
//! Twiddles come from `numrust-math`'s deterministic `sin`/`cos`; quarter-turn
//! twiddles are exact. NumPy uses pocketfft, so general results are **not**
//! claimed to be bit-identical across backends/platforms; the vector evals
//! use the documented approximate tolerance (relative/absolute `1e-12` for
//! `f64`). Shifts and frequency generators are exact index/IEEE arithmetic
//! operations and are tested bit-for-bit.
//!
//! Supported operations:
//! [`fft`], [`ifft`], [`rfft`], [`irfft`], [`fft2`], [`ifft2`], [`fftn`],
//! [`ifftn`], [`fftshift`], [`ifftshift`], [`fftfreq`], [`rfftfreq`].
//!
//! Complex transforms accept both real (`f64`/`f32`) and complex
//! (`Complex128`/`Complex64`) input slices through [`ComplexInput`], matching
//! NumPy's promotion of real input to a complex spectrum.
//!
//! # Scratch buffer sizing
//!
//! All transform functions require `scratch.len() >= 4 * L`, where `L` is the
//! largest transform length along any transformed axis: `n` for `fft`/`ifft`/
//! `rfft`/`irfft`, or the maximum target size in `s`/the input shape for
//! `fft2`/`ifft2`/`fftn`/`ifftn`. Output buffers must match the exact output
//! element count; otherwise a `ValueError` is returned.
//!
//! `axis` parameters accept `Option<isize>` so that `None` reproduces NumPy's
//! `axis=None` error contract, while negative axes follow NumPy's
//! normalization. `n` is `Option<isize>` so non-positive values reproduce
//! NumPy's `ValueError` messages.
//!
//! # Example
//!
//! ```
//! use numrust_core::Complex128;
//! use numrust_fft::{fft, ifft, Norm};
//!
//! let input = [1.0_f64, 2.0, 3.0, 4.0];
//! let mut out = [Complex128::new(0.0, 0.0); 4];
//! let mut scratch = [Complex128::new(0.0, 0.0); 16];
//! fft(&input, &[4], None, Some(-1), Norm::Backward, &mut out, &mut scratch).unwrap();
//! assert!((out[0].re - 10.0).abs() < 1e-12);
//!
//! let mut roundtrip = [Complex128::new(0.0, 0.0); 4];
//! ifft(&out, &[4], None, Some(-1), Norm::Backward, &mut roundtrip, &mut scratch).unwrap();
//! for (got, want) in roundtrip.iter().zip(input.iter()) {
//!     assert!((got.re - want).abs() < 1e-12);
//!     assert!(got.im.abs() < 1e-12);
//! }
//! ```
//!
//! # Caveats
//!
//! * General FFT outputs differ from NumPy's pocketfft by a few ULP times
//!   `O(log n)` stages plus twiddle rounding; compare with tolerance.
//! * `f32`/`Complex64` is supported by the generic API and tested for
//!   roundtrip/tolerance behavior, though the pinned `fft.json` oracle vectors
//!   contain only `f64`/`Complex128` cases (frequencies are `f64` only, as in
//!   NumPy).
//! * Prime-length transforms currently use a direct `O(n^2)` DFT base; for
//!   very large prime lengths this is slower than Bluestein.

#![no_std]
#![forbid(unsafe_code)]

mod error;
mod float;
mod freq;
mod kernel;
mod norm;
mod shift;
mod transform;

#[cfg(feature = "alloc")]
extern crate alloc;

pub use error::{ErrorKind, FftError};
pub use float::{ComplexInput, FftFloat};
pub use norm::{Norm, NormParam};

use numrust_core::Complex;

/// One-dimensional complex FFT along `axis`.
///
/// `input` is a C-order flat slice with logical dimensions `shape`. Real or
/// complex input is accepted; output is always complex with the same element
/// type's precision. `n` truncates or zero-pads along `axis`; `None` uses the
/// input length. Padding/truncation changes the output length along `axis`.
///
/// Returns `Err` with NumPy 2.5.5-compatible messages for invalid `n`, `axis`,
/// `norm`, empty transforms, or output/scratch length mismatches.
#[allow(clippy::too_many_arguments)]
pub fn fft<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    transform::fft_impl(input, shape, n, axis, norm, out, scratch)
}

/// One-dimensional inverse complex FFT along `axis`.
///
/// Inverse of [`fft`] under the same `n`, `axis`, and `norm`; normalization
/// follows NumPy's `norm=` rules.
#[allow(clippy::too_many_arguments)]
pub fn ifft<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    transform::ifft_impl(input, shape, n, axis, norm, out, scratch)
}

/// One-dimensional FFT of real input, returning the non-negative frequency
/// half-spectrum (length `n / 2 + 1` along `axis`).
///
/// Complex input is rejected with NumPy's `TypeError` contract (`rfft_n_odd`
/// / `rfft_n_even`).
#[allow(clippy::too_many_arguments)]
pub fn rfft<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    transform::rfft_impl(input, shape, n, axis, norm, out, scratch)
}

/// One-dimensional inverse FFT of a real spectrum, returning a real array.
///
/// The target length defaults to `2 * (m - 1)` where `m` is the input length
/// along `axis`; an explicit `n` truncates/zero-pads the implied full
/// Hermitian spectrum before the inverse transform, matching NumPy.
#[allow(clippy::too_many_arguments)]
pub fn irfft<T: FftFloat, N: NormParam>(
    input: &[Complex<T>],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [T],
    scratch: &mut [Complex<T>],
) -> Result<(), FftError> {
    transform::irfft_impl(input, shape, n, axis, norm, out, scratch)
}

/// Two-dimensional complex FFT over `axes` (default `(-2, -1)` when `axes` is
/// `None`).
///
/// `s` optionally truncates/zero-pads each transformed axis.
#[allow(clippy::too_many_arguments)]
pub fn fft2<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    transform::fft2_impl(input, shape, s, axes, norm, out, scratch, false)
}

/// Two-dimensional inverse complex FFT over `axes` (default `(-2, -1)`).
#[allow(clippy::too_many_arguments)]
pub fn ifft2<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    transform::fft2_impl(input, shape, s, axes, norm, out, scratch, true)
}

/// N-dimensional complex FFT over `axes` (all axes when `axes` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn fftn<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    transform::fftn_impl(input, shape, s, axes, norm, out, scratch, false)
}

/// N-dimensional inverse complex FFT over `axes` (all axes when `axes` is
/// `None`).
#[allow(clippy::too_many_arguments)]
pub fn ifftn<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    transform::fftn_impl(input, shape, s, axes, norm, out, scratch, true)
}

/// Rolls each axis by `dim / 2` (placing the zero-frequency bin at the
/// center). `axes = None` shifts all axes.
pub fn fftshift<T: Copy>(
    input: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
    out: &mut [T],
) -> Result<(), FftError> {
    shift::fftshift_impl(input, shape, axes, out)
}

/// Inverse of [`fftshift`], rolling each axis by `-(dim / 2)`.
pub fn ifftshift<T: Copy>(
    input: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
    out: &mut [T],
) -> Result<(), FftError> {
    shift::ifftshift_impl(input, shape, axes, out)
}

/// Sample frequencies for an `n`-point FFT: `k / (n * d)` with the
/// non-negative half first, then the negative half. Returns `f64`.
pub fn fftfreq(n: isize, d: f64, out: &mut [f64]) -> Result<(), FftError> {
    freq::fftfreq_impl(n, d, out)
}

/// Sample frequencies for an `n`-point real FFT, length `n / 2 + 1`.
/// Returns `f64`.
pub fn rfftfreq(n: isize, d: f64, out: &mut [f64]) -> Result<(), FftError> {
    freq::rfftfreq_impl(n, d, out)
}

#[cfg(feature = "alloc")]
mod alloc_api {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    fn max_input_axis(shape: &[usize]) -> usize {
        shape.iter().copied().max().unwrap_or(1).max(1)
    }

    fn target_len(n: Option<isize>, shape: &[usize], axis: Option<isize>) -> usize {
        if let Some(value) = n {
            if value > 0 {
                return value as usize;
            }
            return 1;
        }
        let Some(raw) = axis else {
            return max_input_axis(shape);
        };
        let ndim = shape.len();
        let mut resolved = raw;
        if resolved < 0 {
            resolved += ndim as isize;
        }
        if resolved >= 0 && (resolved as usize) < ndim {
            shape[resolved as usize].max(1)
        } else {
            max_input_axis(shape)
        }
    }

    /// Allocating [`fft`] convenience returning a `Vec`.
    pub fn fft_vec<I: ComplexInput, N: NormParam>(
        input: &[I],
        shape: &[usize],
        n: Option<isize>,
        axis: Option<isize>,
        norm: N,
    ) -> Result<Vec<Complex<I::Real>>, FftError> {
        let target = target_len(n, shape, axis);
        let axis_index = match axis {
            Some(raw) => {
                let ndim = shape.len();
                let mut r = raw;
                if r < 0 {
                    r += ndim as isize;
                }
                if r < 0 || r >= ndim as isize {
                    return Err(FftError::axis_tuple_index());
                }
                r as usize
            }
            None => return Err(FftError::axis_none()),
        };
        let mut out_len = 1usize;
        for (d, &dim) in shape.iter().enumerate() {
            let value = if d == axis_index { target } else { dim };
            out_len = out_len.saturating_mul(value);
        }
        let mut out = vec![Complex::new(I::Real::zero(), I::Real::zero()); out_len];
        let mut scratch = vec![Complex::new(I::Real::zero(), I::Real::zero()); 4 * target];
        fft(input, shape, n, axis, norm, &mut out, &mut scratch)?;
        Ok(out)
    }

    /// Allocating [`ifft`] convenience returning a `Vec`.
    pub fn ifft_vec<I: ComplexInput, N: NormParam>(
        input: &[I],
        shape: &[usize],
        n: Option<isize>,
        axis: Option<isize>,
        norm: N,
    ) -> Result<Vec<Complex<I::Real>>, FftError> {
        let target = target_len(n, shape, axis);
        let axis_index = match axis {
            Some(raw) => {
                let ndim = shape.len();
                let mut r = raw;
                if r < 0 {
                    r += ndim as isize;
                }
                if r < 0 || r >= ndim as isize {
                    return Err(FftError::axis_tuple_index());
                }
                r as usize
            }
            None => return Err(FftError::axis_none()),
        };
        let mut out_len = 1usize;
        for (d, &dim) in shape.iter().enumerate() {
            let value = if d == axis_index { target } else { dim };
            out_len = out_len.saturating_mul(value);
        }
        let mut out = vec![Complex::new(I::Real::zero(), I::Real::zero()); out_len];
        let mut scratch = vec![Complex::new(I::Real::zero(), I::Real::zero()); 4 * target];
        ifft(input, shape, n, axis, norm, &mut out, &mut scratch)?;
        Ok(out)
    }

    /// Allocating [`rfft`] convenience returning a `Vec` half-spectrum.
    pub fn rfft_vec<I: ComplexInput, N: NormParam>(
        input: &[I],
        shape: &[usize],
        n: Option<isize>,
        axis: Option<isize>,
        norm: N,
    ) -> Result<Vec<Complex<I::Real>>, FftError> {
        let target = target_len(n, shape, axis);
        let axis_index = match axis {
            Some(raw) => {
                let ndim = shape.len();
                let mut r = raw;
                if r < 0 {
                    r += ndim as isize;
                }
                if r < 0 || r >= ndim as isize {
                    return Err(FftError::axis_tuple_index());
                }
                r as usize
            }
            None => return Err(FftError::axis_none()),
        };
        let half = target / 2 + 1;
        let mut out_len = 1usize;
        for (d, &dim) in shape.iter().enumerate() {
            let value = if d == axis_index { half } else { dim };
            out_len = out_len.saturating_mul(value);
        }
        let mut out = vec![Complex::new(I::Real::zero(), I::Real::zero()); out_len];
        let mut scratch = vec![Complex::new(I::Real::zero(), I::Real::zero()); 4 * target];
        rfft(input, shape, n, axis, norm, &mut out, &mut scratch)?;
        Ok(out)
    }

    /// Allocating [`irfft`] convenience returning a `Vec`.
    pub fn irfft_vec<T: FftFloat, N: NormParam>(
        input: &[Complex<T>],
        shape: &[usize],
        n: Option<isize>,
        axis: Option<isize>,
        norm: N,
    ) -> Result<Vec<T>, FftError> {
        let axis_index = match axis {
            Some(raw) => {
                let ndim = shape.len();
                let mut r = raw;
                if r < 0 {
                    r += ndim as isize;
                }
                if r < 0 || r >= ndim as isize {
                    return Err(FftError::axis_tuple_index());
                }
                r as usize
            }
            None => return Err(FftError::axis_none()),
        };
        let target = match n {
            Some(value) => {
                if value < 1 {
                    return Err(FftError::invalid_data_points(value));
                }
                value as usize
            }
            None => {
                let default_n = (shape[axis_index] as isize - 1).saturating_mul(2);
                if default_n < 1 {
                    return Err(FftError::invalid_data_points(default_n));
                }
                default_n as usize
            }
        };
        let mut out_len = 1usize;
        for (d, &dim) in shape.iter().enumerate() {
            let value = if d == axis_index { target } else { dim };
            out_len = out_len.saturating_mul(value);
        }
        let mut out = vec![T::zero(); out_len];
        let mut scratch = vec![Complex::new(T::zero(), T::zero()); 4 * target];
        irfft(input, shape, n, axis, norm, &mut out, &mut scratch)?;
        Ok(out)
    }

    /// Allocating [`fftshift`] convenience returning a `Vec`.
    pub fn fftshift_vec<T: Copy>(
        input: &[T],
        shape: &[usize],
        axes: Option<&[isize]>,
    ) -> Result<Vec<T>, FftError> {
        let mut out = if input.is_empty() {
            Vec::new()
        } else {
            vec![input[0]; input.len()]
        };
        fftshift(input, shape, axes, &mut out)?;
        Ok(out)
    }

    /// Allocating [`ifftshift`] convenience returning a `Vec`.
    pub fn ifftshift_vec<T: Copy>(
        input: &[T],
        shape: &[usize],
        axes: Option<&[isize]>,
    ) -> Result<Vec<T>, FftError> {
        let mut out = if input.is_empty() {
            Vec::new()
        } else {
            vec![input[0]; input.len()]
        };
        ifftshift(input, shape, axes, &mut out)?;
        Ok(out)
    }

    /// Allocating [`fftfreq`] convenience returning a `Vec`.
    pub fn fftfreq_vec(n: isize, d: f64) -> Result<Vec<f64>, FftError> {
        if n < 0 {
            return Err(FftError::negative_dimensions());
        }
        if n == 0 || d == 0.0 {
            return Err(FftError::zero_division());
        }
        let mut out = vec![0.0; n as usize];
        fftfreq(n, d, &mut out)?;
        Ok(out)
    }

    /// Allocating [`rfftfreq`] convenience returning a `Vec`.
    pub fn rfftfreq_vec(n: isize, d: f64) -> Result<Vec<f64>, FftError> {
        let count = n.div_euclid(2) + 1;
        if count < 0 {
            return Err(FftError::negative_dimensions());
        }
        if n == 0 || d == 0.0 {
            return Err(FftError::zero_division());
        }
        let mut out = vec![0.0; count as usize];
        rfftfreq(n, d, &mut out)?;
        Ok(out)
    }
}

#[cfg(feature = "alloc")]
pub use alloc_api::*;
