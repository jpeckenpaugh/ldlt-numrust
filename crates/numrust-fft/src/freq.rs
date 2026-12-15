//! `fftfreq` and `rfftfreq` frequency-bin generators (float64, as in NumPy).

use crate::error::FftError;

/// Fills `out` with NumPy's `fftfreq(n, d)` sample frequencies.
pub(crate) fn fftfreq_impl(n: isize, d: f64, out: &mut [f64]) -> Result<(), FftError> {
    if n < 0 {
        return Err(FftError::negative_dimensions());
    }
    if n == 0 || d == 0.0 {
        return Err(FftError::zero_division());
    }
    let count = n as usize;
    if out.len() != count {
        return Err(FftError::output_length(out.len(), count));
    }
    // NumPy computes `arange(...) * (1.0 / (n * d))`.
    let scale = 1.0 / (n as f64 * d);
    let positive = count.div_ceil(2);
    for (index, slot) in out.iter_mut().enumerate() {
        let k = if index < positive {
            index as isize
        } else {
            index as isize - n
        };
        *slot = k as f64 * scale;
    }
    Ok(())
}

/// Fills `out` with NumPy's `rfftfreq(n, d)` sample frequencies.
pub(crate) fn rfftfreq_impl(n: isize, d: f64, out: &mut [f64]) -> Result<(), FftError> {
    // NumPy uses floor division for the length expression; negative n can
    // therefore yield an empty (n = -1, -2) or a negative-size error.
    let count = n.div_euclid(2) + 1;
    if count < 0 {
        return Err(FftError::negative_dimensions());
    }
    if n == 0 || d == 0.0 {
        return Err(FftError::zero_division());
    }
    let count = count as usize;
    if out.len() != count {
        return Err(FftError::output_length(out.len(), count));
    }
    let scale = 1.0 / (n as f64 * d);
    for (index, slot) in out.iter_mut().enumerate() {
        *slot = index as f64 * scale;
    }
    Ok(())
}
