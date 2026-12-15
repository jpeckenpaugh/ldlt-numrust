//! Mixed-radix Cooley-Tukey 1D FFT kernel.
//!
//! Composite lengths are factored recursively with the smallest prime factor;
//! prime factors (and lengths up to 4) use a direct DFT. Twiddles are evaluated
//! with `numrust-math`'s deterministic `sin`/`cos`, and quarter-turn twiddles
//! (`1`, `-1`, `i`, `-i`) are emitted exactly.
//!
//! The kernel is out-of-place (`src` and `dst` must not overlap) and requires
//! a work buffer of at least `2 * n` complex elements.

use crate::float::{c_add, c_mul, c_zero, FftFloat};
use numrust_core::Complex;

const TWO_PI: f64 = core::f64::consts::PI * 2.0;

#[inline]
fn twiddle<T: FftFloat>(n: usize, exponent: u128, inverse: bool) -> Complex<T> {
    let n128 = n as u128;
    let e = exponent % n128;
    // Exact quarter-turn twiddles: exp(sign * 2*pi*i * e / n).
    if (4 * e).is_multiple_of(n128) {
        let q = ((4 * e) / n128) as u8;
        let (re, im) = match q {
            0 => (1.0, 0.0),
            1 => (0.0, if inverse { 1.0 } else { -1.0 }),
            2 => (-1.0, 0.0),
            3 => (0.0, if inverse { -1.0 } else { 1.0 }),
            _ => (1.0, 0.0),
        };
        return Complex::new(T::from_f64(re), T::from_f64(im));
    }
    let frac = e as f64 / n as f64;
    let angle = if inverse {
        TWO_PI * frac
    } else {
        -TWO_PI * frac
    };
    let c = numrust_math::cos(angle);
    let s = numrust_math::sin(angle);
    Complex::new(T::from_f64(c), T::from_f64(s))
}

fn smallest_factor(n: usize) -> usize {
    if n.is_multiple_of(2) {
        return 2;
    }
    let mut factor = 3;
    while factor <= n / factor {
        if n.is_multiple_of(factor) {
            return factor;
        }
        factor += 2;
    }
    n
}

fn direct_dft<T: FftFloat>(
    src: &[Complex<T>],
    src_stride: usize,
    dst: &mut [Complex<T>],
    dst_stride: usize,
    n: usize,
    inverse: bool,
) {
    for k in 0..n {
        let mut sum = c_zero::<T>();
        for j in 0..n {
            let value = src[j * src_stride];
            let w = twiddle::<T>(n, (j as u128) * (k as u128), inverse);
            sum = c_add(sum, c_mul(value, w));
        }
        dst[k * dst_stride] = sum;
    }
}

/// Computes an `n`-point 1D DFT, writing `dst[k * dst_stride]` from
/// `src[j * src_stride]`.
///
/// `dst` and `src` must be non-overlapping, and `work.len() >= 2 * n`.
pub(crate) fn fft_rec<T: FftFloat>(
    src: &[Complex<T>],
    src_stride: usize,
    dst: &mut [Complex<T>],
    dst_stride: usize,
    n: usize,
    work: &mut [Complex<T>],
    inverse: bool,
) {
    debug_assert!(n >= 1);
    debug_assert!(work.len() >= 2 * n);
    if n == 1 {
        dst[0] = src[0];
        return;
    }
    let factor = if n <= 4 { n } else { smallest_factor(n) };
    if factor == n {
        direct_dft(src, src_stride, dst, dst_stride, n, inverse);
        return;
    }

    let m = n / factor;
    let (data, rest) = work.split_at_mut(n);

    // Sub-transforms: Y_j = DFT_m(x[j + factor * s]), stored contiguously in
    // data[j * m .. (j + 1) * m].
    for j in 0..factor {
        let sub_dst = &mut data[j * m..(j + 1) * m];
        let sub_work = &mut rest[..2 * m];
        fft_rec(
            &src[j * src_stride..],
            src_stride * factor,
            sub_dst,
            1,
            m,
            sub_work,
            inverse,
        );
    }

    // Combine: X[p + m*q] = sum_j W_n^(j*(p + m*q)) * Y_j[p].
    for p in 0..m {
        for q in 0..factor {
            let k = p + m * q;
            let mut sum = c_zero::<T>();
            for j in 0..factor {
                let y = data[j * m + p];
                let w = twiddle::<T>(n, (j as u128) * (k as u128), inverse);
                sum = c_add(sum, c_mul(y, w));
            }
            dst[k * dst_stride] = sum;
        }
    }
}

/// Forward/inverse norm scale factor for one transform axis.
pub(crate) fn axis_scale_f64(n: usize, norm: crate::Norm, inverse: bool) -> f64 {
    use crate::Norm;
    match norm {
        Norm::Backward => {
            if inverse {
                1.0 / n as f64
            } else {
                1.0
            }
        }
        Norm::Forward => {
            if inverse {
                1.0
            } else {
                1.0 / n as f64
            }
        }
        Norm::Ortho => 1.0 / numrust_math::sqrt(n as f64),
    }
}
