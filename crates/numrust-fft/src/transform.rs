//! Transform implementations: single-axis and N-D, complex and real.

use crate::error::FftError;
use crate::float::{c_conj, c_zero, ComplexInput, FftFloat};
use crate::kernel::{axis_scale_f64, fft_rec};
use crate::norm::NormParam;
use crate::Norm;
use numrust_core::Complex;

fn checked_numel(shape: &[usize]) -> Result<usize, FftError> {
    let mut total = 1usize;
    for &dim in shape {
        total = total
            .checked_mul(dim)
            .ok_or_else(FftError::array_too_large)?;
    }
    Ok(total)
}

fn numel_with_axis(shape: &[usize], axis: usize, new_dim: usize) -> Result<usize, FftError> {
    let mut total = 1usize;
    for (d, &dim) in shape.iter().enumerate() {
        let value = if d == axis { new_dim } else { dim };
        total = total
            .checked_mul(value)
            .ok_or_else(FftError::array_too_large)?;
    }
    Ok(total)
}

fn check_input_len(input_len: usize, shape: &[usize]) -> Result<(), FftError> {
    let expected = checked_numel(shape)?;
    if input_len != expected {
        return Err(FftError::input_length(input_len, expected));
    }
    Ok(())
}

fn check_out_len(out_len: usize, expected: usize) -> Result<(), FftError> {
    if out_len != expected {
        return Err(FftError::output_length(out_len, expected));
    }
    Ok(())
}

fn check_scratch_len(scratch_len: usize, required: usize) -> Result<(), FftError> {
    if scratch_len < required {
        return Err(FftError::scratch_length(scratch_len, required));
    }
    Ok(())
}

fn normalize_single_axis(axis: Option<isize>, ndim: usize) -> Result<usize, FftError> {
    let Some(raw) = axis else {
        return Err(FftError::axis_none());
    };
    let mut resolved = raw;
    if resolved < 0 {
        resolved += ndim as isize;
    }
    if resolved < 0 || resolved >= ndim as isize {
        return Err(FftError::axis_tuple_index());
    }
    Ok(resolved as usize)
}

fn normalize_nd_axis(raw: isize, ndim: usize) -> Result<usize, FftError> {
    let mut resolved = raw;
    if resolved < 0 {
        resolved += ndim as isize;
    }
    if resolved < 0 || resolved >= ndim as isize {
        return Err(FftError::axis_out_of_bounds(raw, ndim));
    }
    Ok(resolved as usize)
}

#[derive(Copy, Clone)]
enum AxesSpec<'a> {
    All,
    Slice(&'a [isize]),
}

impl AxesSpec<'_> {
    fn count(self, ndim: usize) -> usize {
        match self {
            AxesSpec::All => ndim,
            AxesSpec::Slice(axes) => axes.len(),
        }
    }

    fn raw_at(self, index: usize, _ndim: usize) -> isize {
        match self {
            AxesSpec::All => index as isize,
            AxesSpec::Slice(axes) => axes[index],
        }
    }
}

fn target_dim(
    shape: &[usize],
    axes: AxesSpec<'_>,
    s: Option<&[isize]>,
    dim: usize,
    ndim: usize,
) -> usize {
    match axes {
        AxesSpec::All => match s {
            Some(sizes) => sizes[dim] as usize,
            None => shape[dim],
        },
        AxesSpec::Slice(axis_slice) => {
            for (index, &raw) in axis_slice.iter().enumerate() {
                let mut resolved = raw;
                if resolved < 0 {
                    resolved += ndim as isize;
                }
                if resolved as usize == dim {
                    return match s {
                        Some(sizes) => sizes[index] as usize,
                        None => shape[dim],
                    };
                }
            }
            shape[dim]
        }
    }
}

fn validate_nd_axes(
    shape: &[usize],
    axes: AxesSpec<'_>,
    s: Option<&[isize]>,
    ndim: usize,
) -> Result<usize, FftError> {
    let count = axes.count(ndim);
    if let Some(sizes) = s {
        if sizes.len() != count {
            return Err(FftError::shape_axes_mismatch());
        }
    }
    let mut max_len = 0usize;
    for index in 0..count {
        let raw = axes.raw_at(index, ndim);
        let resolved = normalize_nd_axis(raw, ndim)?;
        let len = match s {
            Some(sizes) => {
                let value = sizes[index];
                if value < 1 {
                    return Err(FftError::invalid_data_points(value));
                }
                value as usize
            }
            None => shape[resolved],
        };
        max_len = max_len.max(len);
    }
    Ok(max_len)
}

fn output_numel_nd(
    shape: &[usize],
    axes: AxesSpec<'_>,
    s: Option<&[isize]>,
    ndim: usize,
) -> Result<usize, FftError> {
    let mut total = 1usize;
    for dim in 0..ndim {
        let value = target_dim(shape, axes, s, dim, ndim);
        total = total
            .checked_mul(value)
            .ok_or_else(FftError::array_too_large)?;
    }
    Ok(total)
}

fn fill_padded_input<I, T>(
    input: &[I],
    shape: &[usize],
    axes: AxesSpec<'_>,
    s: Option<&[isize]>,
    out: &mut [Complex<T>],
) where
    I: ComplexInput<Real = T>,
    T: FftFloat,
{
    let ndim = shape.len();
    for (out_index, slot) in out.iter_mut().enumerate() {
        let mut rem = out_index;
        let mut in_index = 0usize;
        let mut in_weight = 1usize;
        let mut valid = true;
        for dim in (0..ndim).rev() {
            let out_dim = target_dim(shape, axes, s, dim, ndim);
            let coord = rem % out_dim;
            rem /= out_dim;
            let in_dim = shape[dim];
            if coord >= in_dim {
                valid = false;
                break;
            }
            in_index += coord * in_weight;
            in_weight *= in_dim;
        }
        *slot = if valid {
            input[in_index].to_complex()
        } else {
            c_zero::<T>()
        };
    }
}

fn transform_nd_inplace<T: FftFloat>(
    out: &mut [Complex<T>],
    shape: &[usize],
    axes: AxesSpec<'_>,
    s: Option<&[isize]>,
    inverse: bool,
    norm: Norm,
    scratch: &mut [Complex<T>],
) {
    let ndim = shape.len();
    let count = axes.count(ndim);
    for index in 0..count {
        let raw = axes.raw_at(index, ndim);
        let mut axis = raw;
        if axis < 0 {
            axis += ndim as isize;
        }
        let axis = axis as usize;
        let len = target_dim(shape, axes, s, axis, ndim);
        let mut outer = 1usize;
        for d in 0..axis {
            outer *= target_dim(shape, axes, s, d, ndim);
        }
        let mut inner = 1usize;
        for d in axis + 1..ndim {
            inner *= target_dim(shape, axes, s, d, ndim);
        }
        let scale_f64 = axis_scale_f64(len, norm, inverse);
        let scale = T::from_f64(scale_f64);

        let (line, rest) = scratch.split_at_mut(len);
        let work = &mut rest[..2 * len];
        for o in 0..outer {
            for i in 0..inner {
                let start = o * len * inner + i;
                for (j, slot) in line.iter_mut().enumerate() {
                    *slot = out[start + j * inner];
                }
                fft_rec(&line[..], 1, &mut out[start..], inner, len, work, inverse);
                if scale_f64 != 1.0 {
                    for j in 0..len {
                        let position = start + j * inner;
                        let value = out[position];
                        out[position] = Complex::new(value.re * scale, value.im * scale);
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn fft_single_axis_impl<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
    inverse: bool,
) -> Result<(), FftError>
where
    I::Real: FftFloat,
{
    check_input_len(input.len(), shape)?;
    let ndim = shape.len();
    let axis_index = normalize_single_axis(axis, ndim)?;
    let target = match n {
        Some(value) => {
            if value < 1 {
                return Err(FftError::invalid_data_points(value));
            }
            value as usize
        }
        None => {
            let len = shape[axis_index];
            if len == 0 {
                return Err(FftError::invalid_data_points(0));
            }
            len
        }
    };
    let norm = norm.resolve_norm()?;

    let out_expected = numel_with_axis(shape, axis_index, target)?;
    check_out_len(out.len(), out_expected)?;
    check_scratch_len(scratch.len(), 4 * target)?;

    let in_len = shape[axis_index];
    let inner: usize = shape[axis_index + 1..].iter().product();
    let outer: usize = shape[..axis_index].iter().product();
    let scale_f64 = axis_scale_f64(target, norm, inverse);
    let scale = I::Real::from_f64(scale_f64);

    let (line, rest) = scratch.split_at_mut(target);
    let work = &mut rest[..2 * target];
    for o in 0..outer {
        for i in 0..inner {
            let in_start = o * in_len * inner + i;
            let out_start = o * target * inner + i;
            for (j, slot) in line.iter_mut().enumerate() {
                *slot = if j < in_len {
                    input[in_start + j * inner].to_complex()
                } else {
                    c_zero::<I::Real>()
                };
            }
            fft_rec(
                &line[..],
                1,
                &mut out[out_start..],
                inner,
                target,
                work,
                inverse,
            );
            if scale_f64 != 1.0 {
                for j in 0..target {
                    let position = out_start + j * inner;
                    let value = out[position];
                    out[position] = Complex::new(value.re * scale, value.im * scale);
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn fft_impl<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    fft_single_axis_impl(input, shape, n, axis, norm, out, scratch, false)
}

pub(crate) fn ifft_impl<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    fft_single_axis_impl(input, shape, n, axis, norm, out, scratch, true)
}

pub(crate) fn rfft_impl<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
) -> Result<(), FftError> {
    check_input_len(input.len(), shape)?;
    let ndim = shape.len();
    let axis_index = normalize_single_axis(axis, ndim)?;
    let target = match n {
        Some(value) => {
            if value < 1 {
                return Err(FftError::invalid_data_points(value));
            }
            value as usize
        }
        None => {
            let len = shape[axis_index];
            if len == 0 {
                return Err(FftError::invalid_data_points(0));
            }
            len
        }
    };
    let norm = norm.resolve_norm()?;
    if I::IS_COMPLEX {
        return Err(FftError::rfft_complex_input(target));
    }

    let half = target / 2 + 1;
    let out_expected = numel_with_axis(shape, axis_index, half)?;
    check_out_len(out.len(), out_expected)?;
    check_scratch_len(scratch.len(), 4 * target)?;

    let in_len = shape[axis_index];
    let inner: usize = shape[axis_index + 1..].iter().product();
    let outer: usize = shape[..axis_index].iter().product();
    // Forward rfft scaling uses the forward direction of the norm mode.
    let scale_f64 = match norm {
        Norm::Backward => 1.0,
        Norm::Forward => 1.0 / target as f64,
        Norm::Ortho => 1.0 / numrust_math::sqrt(target as f64),
    };
    let scale = I::Real::from_f64(scale_f64);

    let (line, rest) = scratch.split_at_mut(target);
    let (full, work_rest) = rest.split_at_mut(target);
    let work = &mut work_rest[..2 * target];
    for o in 0..outer {
        for i in 0..inner {
            let in_start = o * in_len * inner + i;
            let out_start = o * half * inner + i;
            for (j, slot) in line.iter_mut().enumerate() {
                *slot = if j < in_len {
                    input[in_start + j * inner].to_complex()
                } else {
                    c_zero::<I::Real>()
                };
            }
            fft_rec(&line[..], 1, full, 1, target, work, false);
            for (k, &raw_value) in full.iter().take(half).enumerate() {
                let mut value = raw_value;
                if scale_f64 != 1.0 {
                    value = Complex::new(value.re * scale, value.im * scale);
                }
                if k == 0 || (target % 2 == 0 && k == target / 2) {
                    value.im = I::Real::zero();
                }
                out[out_start + k * inner] = value;
            }
        }
    }
    Ok(())
}

pub(crate) fn irfft_impl<T: FftFloat, N: NormParam>(
    input: &[Complex<T>],
    shape: &[usize],
    n: Option<isize>,
    axis: Option<isize>,
    norm: N,
    out: &mut [T],
    scratch: &mut [Complex<T>],
) -> Result<(), FftError> {
    check_input_len(input.len(), shape)?;
    let ndim = shape.len();
    let axis_index = normalize_single_axis(axis, ndim)?;
    let in_len = shape[axis_index];
    let target = match n {
        Some(value) => {
            if value < 1 {
                return Err(FftError::invalid_data_points(value));
            }
            value as usize
        }
        None => {
            let default_n = (in_len as isize - 1).saturating_mul(2);
            if default_n < 1 {
                return Err(FftError::invalid_data_points(default_n));
            }
            default_n as usize
        }
    };
    let norm = norm.resolve_norm()?;

    let out_expected = numel_with_axis(shape, axis_index, target)?;
    check_out_len(out.len(), out_expected)?;
    check_scratch_len(scratch.len(), 4 * target)?;

    let inner: usize = shape[axis_index + 1..].iter().product();
    let outer: usize = shape[..axis_index].iter().product();
    let half = target / 2 + 1;
    let scale_f64 = axis_scale_f64(target, norm, true);
    let scale = T::from_f64(scale_f64);

    let (spec, rest) = scratch.split_at_mut(target);
    let (full, work_rest) = rest.split_at_mut(target);
    let work = &mut work_rest[..2 * target];
    for o in 0..outer {
        for i in 0..inner {
            let in_start = o * in_len * inner + i;
            let out_start = o * target * inner + i;
            for slot in spec.iter_mut() {
                *slot = c_zero::<T>();
            }
            for k in 0..half {
                let value = if k < in_len {
                    input[in_start + k * inner]
                } else {
                    c_zero::<T>()
                };
                if k == 0 {
                    spec[0] = Complex::new(value.re, T::zero());
                } else if target % 2 == 0 && k == target / 2 {
                    spec[k] = Complex::new(value.re, T::zero());
                } else {
                    spec[k] = value;
                    spec[target - k] = c_conj(value);
                }
            }
            fft_rec(&spec[..], 1, full, 1, target, work, true);
            for j in 0..target {
                let value = full[j].re;
                out[out_start + j * inner] = if scale_f64 != 1.0 {
                    value * scale
                } else {
                    value
                };
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn nd_impl<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
    inverse: bool,
    default_all_axes: bool,
) -> Result<(), FftError> {
    check_input_len(input.len(), shape)?;
    let ndim = shape.len();
    let axes_spec = match axes {
        Some(slice) => AxesSpec::Slice(slice),
        None if default_all_axes => AxesSpec::All,
        None => AxesSpec::Slice(&[-2, -1]),
    };
    let max_len = validate_nd_axes(shape, axes_spec, s, ndim)?;
    let norm = norm.resolve_norm()?;
    let out_expected = output_numel_nd(shape, axes_spec, s, ndim)?;
    check_out_len(out.len(), out_expected)?;
    check_scratch_len(scratch.len(), 4 * max_len)?;

    fill_padded_input(input, shape, axes_spec, s, out);
    transform_nd_inplace(out, shape, axes_spec, s, inverse, norm, scratch);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fftn_impl<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
    inverse: bool,
) -> Result<(), FftError> {
    nd_impl(input, shape, s, axes, norm, out, scratch, inverse, true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn fft2_impl<I: ComplexInput, N: NormParam>(
    input: &[I],
    shape: &[usize],
    s: Option<&[isize]>,
    axes: Option<&[isize]>,
    norm: N,
    out: &mut [Complex<I::Real>],
    scratch: &mut [Complex<I::Real>],
    inverse: bool,
) -> Result<(), FftError> {
    nd_impl(input, shape, s, axes, norm, out, scratch, inverse, false)
}
