//! NumPy 2.5.5 reductions over borrowed array views, writing into
//! caller-provided output views with no allocation.

use numrust_array::{ArrayView, ArrayViewMut, Shape, MAX_RANK};
use numrust_core::{DType, Float16, Kind, NumPyScalar, Scalar};

use crate::error::UfuncError;
use crate::math::{sqrt_f32, sqrt_f64};
use crate::scalar_ops::{
    cast_to, scalar_arith, scalar_greater, scalar_is_nan, scalar_less, scalar_one, scalar_truthy,
    scalar_zero, ArithOp,
};

/// Axis selector for reductions.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum Axis<'a> {
    /// Reduce over all axes (`axis=None`).
    #[default]
    All,
    /// Reduce over one axis (may be negative).
    Single(isize),
    /// Reduce over multiple axes (`axis=(...)`). Rejected by
    /// `argmin`/`argmax` with NumPy's tuple `TypeError`.
    Multiple(&'a [isize]),
}

struct ReductionPlan {
    out_shape: Shape,
    reduced_mask: [bool; MAX_RANK],
    in_to_out: [usize; MAX_RANK],
}

fn build_plan(
    ndim: usize,
    dims: &[usize],
    axis: Axis<'_>,
    keepdims: bool,
    allow_tuple: bool,
) -> Result<ReductionPlan, UfuncError> {
    let mut reduced_mask = [false; MAX_RANK];
    match axis {
        Axis::All => {
            for slot in reduced_mask.iter_mut().take(ndim) {
                *slot = true;
            }
        }
        Axis::Single(raw_axis) => {
            let normalized = if raw_axis < 0 {
                raw_axis + ndim as isize
            } else {
                raw_axis
            };
            if normalized < 0 || normalized >= ndim as isize {
                return Err(UfuncError::AxisOutOfBounds {
                    axis: raw_axis,
                    ndim,
                });
            }
            reduced_mask[normalized as usize] = true;
        }
        Axis::Multiple(axes) => {
            if !allow_tuple {
                return Err(UfuncError::TupleAxisNotSupported);
            }
            for &raw_axis in axes {
                let normalized = if raw_axis < 0 {
                    raw_axis + ndim as isize
                } else {
                    raw_axis
                };
                if normalized < 0 || normalized >= ndim as isize {
                    return Err(UfuncError::AxisOutOfBounds {
                        axis: raw_axis,
                        ndim,
                    });
                }
                let idx = normalized as usize;
                if reduced_mask[idx] {
                    return Err(UfuncError::DuplicateAxis);
                }
                reduced_mask[idx] = true;
            }
        }
    }

    let mut out_dims = [0usize; MAX_RANK];
    let mut out_ndim = 0usize;
    let mut in_to_out = [usize::MAX; MAX_RANK];
    for input_axis in 0..ndim {
        if reduced_mask[input_axis] {
            if keepdims {
                in_to_out[input_axis] = out_ndim;
                out_dims[out_ndim] = 1;
                out_ndim += 1;
            }
        } else {
            in_to_out[input_axis] = out_ndim;
            out_dims[out_ndim] = dims[input_axis];
            out_ndim += 1;
        }
    }
    let out_shape = Shape::from_slice(&out_dims[..out_ndim])?;
    Ok(ReductionPlan {
        out_shape,
        reduced_mask,
        in_to_out,
    })
}

fn ensure_output<O: NumPyScalar>(
    out: &ArrayViewMut<'_, O>,
    expected_dtype: DType,
    expected_shape: &Shape,
) -> Result<(), UfuncError> {
    if O::DTYPE != expected_dtype {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: expected_dtype,
            got: O::DTYPE,
        });
    }
    if out.shape() != expected_shape {
        return Err(UfuncError::OutputShapeMismatch {
            expected: *expected_shape,
            got: *out.shape(),
        });
    }
    Ok(())
}

struct LaneIter<'v, 'd, T> {
    view: &'v ArrayView<'d, T>,
    coords: [usize; MAX_RANK],
    c_strides: [usize; MAX_RANK],
    reduced_axes: [usize; MAX_RANK],
    reduced_dims: [usize; MAX_RANK],
    reduced_count: usize,
    ndim: usize,
    total: usize,
    k: usize,
}

impl<'v, 'd, T: NumPyScalar> LaneIter<'v, 'd, T> {
    fn new(
        view: &'v ArrayView<'d, T>,
        out_shape: &Shape,
        plan: &ReductionPlan,
        out_flat: usize,
    ) -> Self {
        let ndim = view.ndim();
        let dims = view.shape().as_slice();
        let mut coords = [0usize; MAX_RANK];
        // Decode output coordinates.
        let mut out_coords = [0usize; MAX_RANK];
        let mut rem = out_flat;
        let out_dims = out_shape.as_slice();
        for (axis, &dim) in out_dims.iter().enumerate().rev() {
            out_coords[axis] = if dim == 0 { 0 } else { rem % dim };
            rem /= dim.max(1);
        }
        for (axis, slot) in coords.iter_mut().enumerate().take(ndim) {
            if !plan.reduced_mask[axis] {
                let oa = plan.in_to_out[axis];
                if oa != usize::MAX {
                    *slot = out_coords[oa];
                }
            }
        }
        // C-order strides for the input shape.
        let mut c_strides = [0usize; MAX_RANK];
        let mut stride = 1usize;
        for (axis, &dim) in dims.iter().enumerate().take(ndim).rev() {
            c_strides[axis] = stride;
            stride = stride.saturating_mul(dim);
        }
        let mut reduced_axes = [0usize; MAX_RANK];
        let mut reduced_dims = [0usize; MAX_RANK];
        let mut reduced_count = 0usize;
        let mut total = 1usize;
        for (axis, &dim) in dims.iter().enumerate().take(ndim) {
            if plan.reduced_mask[axis] {
                reduced_axes[reduced_count] = axis;
                reduced_dims[reduced_count] = dim;
                total = total.saturating_mul(dim);
                reduced_count += 1;
            }
        }
        LaneIter {
            view,
            coords,
            c_strides,
            reduced_axes,
            reduced_dims,
            reduced_count,
            ndim,
            total,
            k: 0,
        }
    }
}

impl<'v, 'd, T: NumPyScalar> Iterator for LaneIter<'v, 'd, T> {
    type Item = Scalar;

    fn next(&mut self) -> Option<Scalar> {
        if self.k >= self.total {
            return None;
        }
        let mut rem = self.k;
        for i in (0..self.reduced_count).rev() {
            let dim = self.reduced_dims[i];
            let idx = rem % dim;
            rem /= dim;
            self.coords[self.reduced_axes[i]] = idx;
        }
        self.k += 1;
        let mut flat = 0usize;
        for axis in 0..self.ndim {
            flat += self.coords[axis] * self.c_strides[axis];
        }
        let value = self
            .view
            .get_flat(flat)
            .copied()
            .unwrap_or(self.view.data()[0]);
        Some(value.to_scalar())
    }
}

fn plan_for<T: NumPyScalar>(
    a: &ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    allow_tuple: bool,
) -> Result<ReductionPlan, UfuncError> {
    build_plan(a.ndim(), a.shape().as_slice(), axis, keepdims, allow_tuple)
}

fn require_float(func: &'static str, dtype: DType) -> Result<(), UfuncError> {
    if dtype.kind() == Kind::Float {
        Ok(())
    } else {
        Err(UfuncError::UnsupportedReduction { func, dtype })
    }
}

fn scalar_sqrt(value: Scalar) -> Scalar {
    match value {
        Scalar::Float16(v) => Scalar::Float16(Float16::from_f32(sqrt_f32(v.to_f32()))),
        Scalar::Float32(v) => Scalar::Float32(sqrt_f32(v)),
        Scalar::Float64(v) => Scalar::Float64(sqrt_f64(v)),
        other => other,
    }
}

/// Computes the sum over `axis`, writing into `out`.
///
/// Default integer/bool result dtypes match NumPy (`int64` for bool/signed
/// integers, `uint64` for unsigned integers); the output scalar type may be
/// any supported dtype to select a `dtype=` override (for example
/// `sum::<i8, i8>` for wrapping `int8` accumulation).
pub fn sum<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, O::DTYPE, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let lane = LaneIter::new(&a, &plan.out_shape, &plan, out_flat);
        let mut acc = scalar_zero(O::DTYPE);
        for value in lane {
            let v = cast_to(value, O::DTYPE);
            acc = scalar_arith(ArithOp::Add, acc, v, O::DTYPE)?;
        }
        let converted = O::from_scalar(acc).map_err(|_| UfuncError::OutputDtypeMismatch {
            expected: O::DTYPE,
            got: O::DTYPE,
        })?;
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = converted;
        }
    }
    Ok(plan.out_shape)
}

/// Computes the product over `axis` (empty product is `1`).
pub fn prod<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, O::DTYPE, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let lane = LaneIter::new(&a, &plan.out_shape, &plan, out_flat);
        let mut acc = scalar_one(O::DTYPE);
        for value in lane {
            let v = cast_to(value, O::DTYPE);
            acc = scalar_arith(ArithOp::Mul, acc, v, O::DTYPE)?;
        }
        let converted = O::from_scalar(acc).map_err(|_| UfuncError::OutputDtypeMismatch {
            expected: O::DTYPE,
            got: O::DTYPE,
        })?;
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = converted;
        }
    }
    Ok(plan.out_shape)
}

fn accumulate_mean<T: NumPyScalar>(
    a: &ArrayView<'_, T>,
    plan: &ReductionPlan,
    out_flat: usize,
    count: usize,
    dtype: DType,
) -> Result<Scalar, UfuncError> {
    let lane = LaneIter::new(a, &plan.out_shape, plan, out_flat);
    let mut acc = scalar_zero(dtype);
    for value in lane {
        let v = cast_to(value, dtype);
        acc = scalar_arith(ArithOp::Add, acc, v, dtype)?;
    }
    let count_scalar = cast_to(Scalar::Float64(count as f64), dtype);
    scalar_arith(ArithOp::Div, acc, count_scalar, dtype)
}

/// Computes the arithmetic mean. Output dtype must be floating (`float16`,
/// `float32`, or `float64`).
pub fn mean<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    require_float("mean", O::DTYPE)?;
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, O::DTYPE, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let count = reduced_len(&a, &plan);
        let mean_value = accumulate_mean(&a, &plan, out_flat, count, O::DTYPE)?;
        let converted =
            O::from_scalar(mean_value).map_err(|_| UfuncError::OutputDtypeMismatch {
                expected: O::DTYPE,
                got: O::DTYPE,
            })?;
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = converted;
        }
    }
    Ok(plan.out_shape)
}

fn reduced_len<T: NumPyScalar>(a: &ArrayView<'_, T>, plan: &ReductionPlan) -> usize {
    let dims = a.shape().as_slice();
    let mut total = 1usize;
    for (axis, &dim) in dims.iter().enumerate() {
        if plan.reduced_mask[axis] {
            total = total.saturating_mul(dim);
        }
    }
    total
}

fn var_scalar<T: NumPyScalar>(
    a: &ArrayView<'_, T>,
    plan: &ReductionPlan,
    out_flat: usize,
    count: usize,
    dtype: DType,
) -> Result<Scalar, UfuncError> {
    let mean_value = accumulate_mean(a, plan, out_flat, count, dtype)?;
    if count == 0 {
        return Ok(mean_value);
    }
    let lane = LaneIter::new(a, &plan.out_shape, plan, out_flat);
    let mut acc = scalar_zero(dtype);
    for value in lane {
        let v = cast_to(value, dtype);
        let diff = scalar_arith(ArithOp::Sub, v, mean_value, dtype)?;
        let sq = scalar_arith(ArithOp::Mul, diff, diff, dtype)?;
        acc = scalar_arith(ArithOp::Add, acc, sq, dtype)?;
    }
    let count_scalar = cast_to(Scalar::Float64(count as f64), dtype);
    scalar_arith(ArithOp::Div, acc, count_scalar, dtype)
}

/// Computes variance (`ddof=0`).
pub fn var<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    require_float("var", O::DTYPE)?;
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, O::DTYPE, &plan.out_shape)?;
    let count = reduced_len(&a, &plan);
    for out_flat in 0..plan.out_shape.size() {
        let value = var_scalar(&a, &plan, out_flat, count, O::DTYPE)?;
        let converted = O::from_scalar(value).map_err(|_| UfuncError::OutputDtypeMismatch {
            expected: O::DTYPE,
            got: O::DTYPE,
        })?;
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = converted;
        }
    }
    Ok(plan.out_shape)
}

/// Computes standard deviation (`ddof=0`).
pub fn std<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    require_float("std", O::DTYPE)?;
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, O::DTYPE, &plan.out_shape)?;
    let count = reduced_len(&a, &plan);
    for out_flat in 0..plan.out_shape.size() {
        let variance = var_scalar(&a, &plan, out_flat, count, O::DTYPE)?;
        let value = scalar_sqrt(variance);
        let converted = O::from_scalar(value).map_err(|_| UfuncError::OutputDtypeMismatch {
            expected: O::DTYPE,
            got: O::DTYPE,
        })?;
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = converted;
        }
    }
    Ok(plan.out_shape)
}

fn extreme<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
    is_min: bool,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    let func = if is_min { "min" } else { "max" };
    if O::DTYPE != T::DTYPE {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: T::DTYPE,
            got: O::DTYPE,
        });
    }
    if T::DTYPE.is_complex() {
        return Err(UfuncError::UnsupportedReduction {
            func,
            dtype: T::DTYPE,
        });
    }
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, O::DTYPE, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let lane = LaneIter::new(&a, &plan.out_shape, &plan, out_flat);
        let mut first = true;
        let mut acc = scalar_zero(T::DTYPE);
        let mut acc_nan = false;
        for value in lane {
            if first {
                acc = value;
                acc_nan = scalar_is_nan(value);
                first = false;
                continue;
            }
            if scalar_is_nan(value) {
                acc = value;
                acc_nan = true;
            } else if !acc_nan {
                let replace = if is_min {
                    scalar_less(value, acc)
                } else {
                    scalar_greater(value, acc)
                };
                if replace {
                    acc = value;
                }
            }
        }
        if first {
            return Err(if is_min {
                UfuncError::EmptyMinimum
            } else {
                UfuncError::EmptyMaximum
            });
        }
        let converted = O::from_scalar(acc).map_err(|_| UfuncError::OutputDtypeMismatch {
            expected: O::DTYPE,
            got: O::DTYPE,
        })?;
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = converted;
        }
    }
    Ok(plan.out_shape)
}

/// Computes the minimum over `axis`; NaN propagates and empty reductions error.
pub fn min<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    extreme(a, axis, keepdims, out, true)
}

/// Computes the maximum over `axis`; NaN propagates and empty reductions error.
pub fn max<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    extreme(a, axis, keepdims, out, false)
}

fn arg_extreme<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
    is_min: bool,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    let func = if is_min { "argmin" } else { "argmax" };
    if T::DTYPE.is_complex() {
        return Err(UfuncError::UnsupportedReduction {
            func,
            dtype: T::DTYPE,
        });
    }
    if O::DTYPE != DType::Int64 {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: DType::Int64,
            got: O::DTYPE,
        });
    }
    let plan = plan_for(&a, axis, keepdims, false)?;
    ensure_output(&out, O::DTYPE, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let lane = LaneIter::new(&a, &plan.out_shape, &plan, out_flat);
        let mut first = true;
        let mut best = scalar_zero(T::DTYPE);
        let mut best_idx = 0usize;
        let mut best_nan = false;
        for (idx, value) in lane.enumerate() {
            if first {
                best = value;
                best_idx = idx;
                best_nan = scalar_is_nan(value);
                first = false;
                continue;
            }
            if best_nan {
                continue;
            }
            if scalar_is_nan(value) {
                best = value;
                best_idx = idx;
                best_nan = true;
                continue;
            }
            let replace = if is_min {
                scalar_less(value, best)
            } else {
                scalar_greater(value, best)
            };
            if replace {
                best = value;
                best_idx = idx;
            }
        }
        if first {
            return Err(if is_min {
                UfuncError::EmptyArgMin
            } else {
                UfuncError::EmptyArgMax
            });
        }
        let converted = O::from_scalar(Scalar::Int64(best_idx as i64)).map_err(|_| {
            UfuncError::OutputDtypeMismatch {
                expected: DType::Int64,
                got: O::DTYPE,
            }
        })?;
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = converted;
        }
    }
    Ok(plan.out_shape)
}

/// Index of the minimum along `axis` (first occurrence; first NaN wins).
pub fn argmin<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    arg_extreme(a, axis, keepdims, out, true)
}

/// Index of the maximum along `axis` (first occurrence; first NaN wins).
pub fn argmax<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    arg_extreme(a, axis, keepdims, out, false)
}

/// Logical OR reduction (`any`), returning `bool`.
pub fn any<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    if O::DTYPE != DType::Bool {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: DType::Bool,
            got: O::DTYPE,
        });
    }
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, DType::Bool, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let lane = LaneIter::new(&a, &plan.out_shape, &plan, out_flat);
        let mut acc = false;
        for value in lane {
            acc = acc || scalar_truthy(value);
        }
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot =
                O::from_scalar(Scalar::Bool(acc)).map_err(|_| UfuncError::OutputDtypeMismatch {
                    expected: DType::Bool,
                    got: O::DTYPE,
                })?;
        }
    }
    Ok(plan.out_shape)
}

/// Logical AND reduction (`all`), returning `bool`.
pub fn all<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    if O::DTYPE != DType::Bool {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: DType::Bool,
            got: O::DTYPE,
        });
    }
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, DType::Bool, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let lane = LaneIter::new(&a, &plan.out_shape, &plan, out_flat);
        let mut acc = true;
        for value in lane {
            acc = acc && scalar_truthy(value);
        }
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot =
                O::from_scalar(Scalar::Bool(acc)).map_err(|_| UfuncError::OutputDtypeMismatch {
                    expected: DType::Bool,
                    got: O::DTYPE,
                })?;
        }
    }
    Ok(plan.out_shape)
}

/// Counts nonzero elements along `axis`, returning `int64`.
pub fn count_nonzero<T, O>(
    a: ArrayView<'_, T>,
    axis: Axis<'_>,
    keepdims: bool,
    mut out: ArrayViewMut<'_, O>,
) -> Result<Shape, UfuncError>
where
    T: NumPyScalar,
    O: NumPyScalar,
{
    if O::DTYPE != DType::Int64 {
        return Err(UfuncError::OutputDtypeMismatch {
            expected: DType::Int64,
            got: O::DTYPE,
        });
    }
    let plan = plan_for(&a, axis, keepdims, true)?;
    ensure_output(&out, DType::Int64, &plan.out_shape)?;
    for out_flat in 0..plan.out_shape.size() {
        let lane = LaneIter::new(&a, &plan.out_shape, &plan, out_flat);
        let mut count = 0i64;
        for value in lane {
            if scalar_truthy(value) {
                count += 1;
            }
        }
        if let Some(slot) = out.get_flat_mut(out_flat) {
            *slot = O::from_scalar(Scalar::Int64(count)).map_err(|_| {
                UfuncError::OutputDtypeMismatch {
                    expected: DType::Int64,
                    got: O::DTYPE,
                }
            })?;
        }
    }
    Ok(plan.out_shape)
}
