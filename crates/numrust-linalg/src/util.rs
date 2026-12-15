//! Shared shape validation and buffer-length helpers.

use crate::error::LinAlgError;

/// Requires a 2-D shape and returns `(rows, cols)`.
pub(crate) fn require_2d(shape: &[usize]) -> Result<(usize, usize), LinAlgError> {
    if shape.len() < 2 {
        return Err(LinAlgError::InvalidDimensionality { rank: shape.len() });
    }
    if shape.len() != 2 {
        return Err(LinAlgError::UnsupportedRank { rank: shape.len() });
    }
    Ok((shape[0], shape[1]))
}

/// Requires a 2-D square shape and returns `n`.
pub(crate) fn require_square(shape: &[usize]) -> Result<usize, LinAlgError> {
    let (m, n) = require_2d(shape)?;
    if m != n {
        return Err(LinAlgError::MustBeSquare);
    }
    Ok(n)
}

/// Checks that an input slice has exactly the element count implied by shape.
pub(crate) fn check_input_len(len: usize, expected: usize) -> Result<(), LinAlgError> {
    if len != expected {
        return Err(LinAlgError::BufferLengthMismatch {
            expected,
            actual: len,
        });
    }
    Ok(())
}

/// Checks that an output slice is at least `expected` elements long.
pub(crate) fn check_output_len(len: usize, expected: usize) -> Result<(), LinAlgError> {
    if len < expected {
        return Err(LinAlgError::BufferLengthMismatch {
            expected,
            actual: len,
        });
    }
    Ok(())
}

/// Product of dimensions with saturation on overflow.
pub(crate) fn shape_len(shape: &[usize]) -> usize {
    let mut total = 1usize;
    for &d in shape {
        total = total.saturating_mul(d);
    }
    total
}
