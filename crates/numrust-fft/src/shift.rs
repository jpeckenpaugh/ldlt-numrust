//! `fftshift` / `ifftshift` index-shift operations.

use crate::error::FftError;

fn checked_numel(shape: &[usize]) -> Result<usize, FftError> {
    let mut total = 1usize;
    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or_else(FftError::array_too_large)?;
    }
    Ok(total)
}

fn normalize_shift_axis(raw: isize, ndim: usize) -> Result<usize, FftError> {
    let mut resolved = raw;
    if resolved < 0 {
        resolved += ndim as isize;
    }
    if resolved < 0 || resolved >= ndim as isize {
        return Err(FftError::axis_tuple_index());
    }
    Ok(resolved as usize)
}

fn shift_impl<T: Copy>(
    input: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
    out: &mut [T],
    forward: bool,
) -> Result<(), FftError> {
    let total = checked_numel(shape)?;
    if input.len() != total {
        return Err(FftError::input_length(input.len(), total));
    }
    let ndim = shape.len();
    if let Some(axis_slice) = axes {
        for &raw in axis_slice {
            normalize_shift_axis(raw, ndim)?;
        }
    }
    if out.len() != total {
        return Err(FftError::output_length(out.len(), total));
    }

    for (out_index, slot) in out.iter_mut().enumerate() {
        let mut rem = out_index;
        let mut in_index = 0usize;
        let mut in_weight = 1usize;
        for dim_index in (0..ndim).rev() {
            let dim = shape[dim_index];
            let coord = rem % dim;
            rem /= dim;
            let is_shifted = match axes {
                None => true,
                Some(axis_slice) => {
                    let mut found = false;
                    for &raw in axis_slice {
                        if normalize_shift_axis(raw, ndim)? == dim_index {
                            found = true;
                            break;
                        }
                    }
                    found
                }
            };
            let source_coord = if is_shifted {
                let shift: isize = if forward {
                    (dim / 2) as isize
                } else {
                    -((dim / 2) as isize)
                };
                (coord as isize - shift).rem_euclid(dim as isize) as usize
            } else {
                coord
            };
            in_index += source_coord * in_weight;
            in_weight *= dim;
        }
        *slot = input[in_index];
    }
    Ok(())
}

pub(crate) fn fftshift_impl<T: Copy>(
    input: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
    out: &mut [T],
) -> Result<(), FftError> {
    shift_impl(input, shape, axes, out, true)
}

pub(crate) fn ifftshift_impl<T: Copy>(
    input: &[T],
    shape: &[usize],
    axes: Option<&[isize]>,
    out: &mut [T],
) -> Result<(), FftError> {
    shift_impl(input, shape, axes, out, false)
}
