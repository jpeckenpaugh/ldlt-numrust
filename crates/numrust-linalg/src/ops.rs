//! Matrix products, dot, and transpose with NumPy 2.5.5 shape semantics.
//!
//! NumPy references:
//! - `numpy/_core/src/umath/matmul.c.src` (`matmul`/`@` gufunc with stacked
//!   matrix broadcasting)
//! - `numpy/_core/numeric.py::dot` (tensor contraction with concatenated
//!   non-contracted axes, no batch broadcasting)
//! - `numpy/_core/numeric.py::transpose` (axis permutation and error contracts)

use crate::error::{InlineShape, LinAlgError};
use crate::scalar::RingScalar;
use crate::util::{check_input_len, check_output_len, shape_len};

fn coord_in(linear: usize, shape: &[usize], axis: usize) -> usize {
    let dim = shape[axis];
    if dim == 0 {
        return 0;
    }
    let mut stride = 1usize;
    for d in (axis + 1)..shape.len() {
        stride = stride.saturating_mul(shape[d]);
    }
    if stride == 0 {
        0
    } else {
        linear.checked_div(stride).map_or(0, |v| v % dim)
    }
}

fn broadcast_dim(
    a_batch: &[usize],
    b_batch: &[usize],
    batch_rank: usize,
    axis: usize,
) -> Result<usize, LinAlgError> {
    let a_dim = if axis + a_batch.len() >= batch_rank {
        let ax = axis - (batch_rank - a_batch.len());
        a_batch[ax]
    } else {
        1
    };
    let b_dim = if axis + b_batch.len() >= batch_rank {
        let ax = axis - (batch_rank - b_batch.len());
        b_batch[ax]
    } else {
        1
    };
    if a_dim == b_dim {
        Ok(a_dim)
    } else if a_dim == 1 {
        Ok(b_dim)
    } else if b_dim == 1 {
        Ok(a_dim)
    } else {
        Err(LinAlgError::BroadcastMismatch)
    }
}

/// Matrix product equivalent to NumPy `matmul` / `@`.
///
/// Inputs follow NumPy's gufunc semantics: 1-D operands are promoted (left to
/// a row vector, right to a column vector), operands with rank >= 2 have batch
/// dimensions broadcast together, and `out_shape` must match the result shape
/// computed from the operands. Output values are written in C (row-major)
/// order. This generic function works for `f64`, `f32`, and `i64`.
pub fn matmul<T: RingScalar>(
    a: &[T],
    a_shape: &[usize],
    b: &[T],
    b_shape: &[usize],
    out: &mut [T],
    out_shape: &[usize],
) -> Result<(), LinAlgError> {
    if a_shape.is_empty() {
        return Err(LinAlgError::MatMulNotEnoughDims { operand: 0, has: 0 });
    }
    if b_shape.is_empty() {
        return Err(LinAlgError::MatMulNotEnoughDims { operand: 1, has: 0 });
    }
    let a_rank = a_shape.len();
    let b_rank = b_shape.len();
    let a_vec = a_rank == 1;
    let b_vec = b_rank == 1;
    let (a_rows, a_cols) = if a_vec {
        (1usize, a_shape[0])
    } else {
        (a_shape[a_rank - 2], a_shape[a_rank - 1])
    };
    let (b_rows, b_cols) = if b_vec {
        (b_shape[0], 1usize)
    } else {
        (b_shape[b_rank - 2], b_shape[b_rank - 1])
    };
    check_input_len(a.len(), shape_len(a_shape))?;
    check_input_len(b.len(), shape_len(b_shape))?;
    if a_cols != b_rows {
        return Err(LinAlgError::GufuncCoreDimMismatch {
            name: "matmul",
            operand: 1,
            core_dim: 0,
            signature: "(n?,k),(k,m?)->(n?,m?)",
            size: b_rows,
            expected: a_cols,
        });
    }
    let a_batch: &[usize] = if a_vec { &[] } else { &a_shape[..a_rank - 2] };
    let b_batch: &[usize] = if b_vec { &[] } else { &b_shape[..b_rank - 2] };
    let batch_rank = a_batch.len().max(b_batch.len());
    let trailing = if a_vec && b_vec {
        0
    } else if a_vec || b_vec {
        1
    } else {
        2
    };
    let expected_rank = batch_rank + trailing;
    if out_shape.len() != expected_rank {
        return Err(LinAlgError::OutputShapeMismatch);
    }
    for axis in 0..batch_rank {
        let dim = broadcast_dim(a_batch, b_batch, batch_rank, axis)?;
        if out_shape[axis] != dim {
            return Err(LinAlgError::OutputShapeMismatch);
        }
    }
    if !(a_vec && b_vec) {
        if a_vec {
            if out_shape[batch_rank] != b_cols {
                return Err(LinAlgError::OutputShapeMismatch);
            }
        } else if b_vec {
            if out_shape[batch_rank] != a_rows {
                return Err(LinAlgError::OutputShapeMismatch);
            }
        } else if out_shape[batch_rank] != a_rows || out_shape[batch_rank + 1] != b_cols {
            return Err(LinAlgError::OutputShapeMismatch);
        }
    }
    let expected_len = shape_len(out_shape);
    check_output_len(out.len(), expected_len)?;

    if a_vec && b_vec {
        let mut sum = T::zero();
        for k in 0..a_cols {
            sum = sum + a[k] * b[k];
        }
        out[0] = sum;
        return Ok(());
    }
    if a_vec {
        let batch_shape = &out_shape[..batch_rank];
        let batch_len = shape_len(batch_shape);
        for bi in 0..batch_len {
            let b_base = bi * b_rows * b_cols;
            let out_base = bi * b_cols;
            for j in 0..b_cols {
                let mut sum = T::zero();
                for k in 0..a_cols {
                    sum = sum + a[k] * b[b_base + k * b_cols + j];
                }
                out[out_base + j] = sum;
            }
        }
        return Ok(());
    }
    if b_vec {
        let batch_shape = &out_shape[..batch_rank];
        let batch_len = shape_len(batch_shape);
        for bi in 0..batch_len {
            let a_base = bi * a_rows * a_cols;
            let out_base = bi * a_rows;
            for i in 0..a_rows {
                let mut sum = T::zero();
                for k in 0..a_cols {
                    sum = sum + a[a_base + i * a_cols + k] * b[k];
                }
                out[out_base + i] = sum;
            }
        }
        return Ok(());
    }

    let batch_shape = &out_shape[..batch_rank];
    let batch_len = shape_len(batch_shape);
    for bi in 0..batch_len {
        let mut a_off = 0usize;
        let mut b_off = 0usize;
        for axis in 0..batch_rank {
            let coord = coord_in(bi, batch_shape, axis);
            if axis + a_batch.len() >= batch_rank {
                let ax = axis - (batch_rank - a_batch.len());
                let ad = a_batch[ax];
                a_off = a_off * ad + if ad == 1 { 0 } else { coord };
            }
            if axis + b_batch.len() >= batch_rank {
                let ax = axis - (batch_rank - b_batch.len());
                let bd = b_batch[ax];
                b_off = b_off * bd + if bd == 1 { 0 } else { coord };
            }
        }
        let a_base = a_off * a_rows * a_cols;
        let b_base = b_off * b_rows * b_cols;
        let out_base = bi * a_rows * b_cols;
        for i in 0..a_rows {
            for j in 0..b_cols {
                let mut sum = T::zero();
                for k in 0..a_cols {
                    sum = sum + a[a_base + i * a_cols + k] * b[b_base + k * b_cols + j];
                }
                out[out_base + i * b_cols + j] = sum;
            }
        }
    }
    Ok(())
}

fn dot_expected_shape_matches(a_shape: &[usize], b_shape: &[usize], out_shape: &[usize]) -> bool {
    let ar = a_shape.len();
    let br = b_shape.len();
    if ar == 1 && br == 1 {
        return out_shape.is_empty();
    }
    if ar == 1 {
        let expected_len = br - 1;
        if out_shape.len() != expected_len {
            return false;
        }
        for i in 0..(br - 2) {
            if out_shape[i] != b_shape[i] {
                return false;
            }
        }
        return out_shape[br - 2] == b_shape[br - 1];
    }
    if br == 1 {
        if out_shape.len() != ar - 1 {
            return false;
        }
        for i in 0..(ar - 1) {
            if out_shape[i] != a_shape[i] {
                return false;
            }
        }
        return true;
    }
    let expected_len = (ar - 1) + (br - 2) + 1;
    if out_shape.len() != expected_len {
        return false;
    }
    for i in 0..(ar - 1) {
        if out_shape[i] != a_shape[i] {
            return false;
        }
    }
    for i in 0..(br - 2) {
        if out_shape[(ar - 1) + i] != b_shape[i] {
            return false;
        }
    }
    out_shape[expected_len - 1] == b_shape[br - 1]
}

/// NumPy `dot` tensor contraction for scalar, 1-D, 2-D, and higher-rank
/// arrays. Output shape follows NumPy's concatenation rule (no batch
/// broadcasting) and must be supplied in `out_shape`.
pub fn dot<T: RingScalar>(
    a: &[T],
    a_shape: &[usize],
    b: &[T],
    b_shape: &[usize],
    out: &mut [T],
    out_shape: &[usize],
) -> Result<(), LinAlgError> {
    check_input_len(a.len(), shape_len(a_shape))?;
    check_input_len(b.len(), shape_len(b_shape))?;
    let ar = a_shape.len();
    let br = b_shape.len();
    if ar == 0 || br == 0 {
        let expected_shape: &[usize] = if ar == 0 && br == 0 {
            &[]
        } else if ar == 0 {
            b_shape
        } else {
            a_shape
        };
        if out_shape != expected_shape {
            return Err(LinAlgError::OutputShapeMismatch);
        }
        let expected_len = shape_len(expected_shape);
        check_output_len(out.len(), expected_len)?;
        if expected_len == 0 {
            return Ok(());
        }
        if ar == 0 {
            let s = a[0];
            for i in 0..expected_len {
                out[i] = s * b[i];
            }
        } else {
            let s = b[0];
            for i in 0..expected_len {
                out[i] = a[i] * s;
            }
        }
        return Ok(());
    }
    if ar == 1 && br == 1 {
        if a_shape[0] != b_shape[0] {
            return Err(LinAlgError::DotShapeMismatch {
                a_shape: InlineShape::new(a_shape),
                b_shape: InlineShape::new(b_shape),
                a_dim: 0,
                b_dim: 0,
                a_size: a_shape[0],
                b_size: b_shape[0],
            });
        }
        if !out_shape.is_empty() {
            return Err(LinAlgError::OutputShapeMismatch);
        }
        check_output_len(out.len(), 1)?;
        let mut sum = T::zero();
        for k in 0..a_shape[0] {
            sum = sum + a[k] * b[k];
        }
        out[0] = sum;
        return Ok(());
    }
    if ar == 1 {
        let a_dim = 0usize;
        let b_dim = br - 2;
        let k = a_shape[0];
        let bk = b_shape[b_dim];
        if k != bk {
            return Err(LinAlgError::DotShapeMismatch {
                a_shape: InlineShape::new(a_shape),
                b_shape: InlineShape::new(b_shape),
                a_dim,
                b_dim,
                a_size: k,
                b_size: bk,
            });
        }
        if !dot_expected_shape_matches(a_shape, b_shape, out_shape) {
            return Err(LinAlgError::OutputShapeMismatch);
        }
        let expected_len = shape_len(out_shape);
        check_output_len(out.len(), expected_len)?;
        let m = b_shape[br - 1];
        let prefix_count = shape_len(&b_shape[..br - 2]);
        for prefix in 0..prefix_count {
            let b_base = prefix * bk * m;
            let out_base = prefix * m;
            for j in 0..m {
                let mut sum = T::zero();
                for t in 0..k {
                    sum = sum + a[t] * b[b_base + t * m + j];
                }
                out[out_base + j] = sum;
            }
        }
        return Ok(());
    }
    if br == 1 {
        let a_dim = ar - 1;
        let b_dim = 0usize;
        let k = a_shape[a_dim];
        let bk = b_shape[0];
        if k != bk {
            return Err(LinAlgError::DotShapeMismatch {
                a_shape: InlineShape::new(a_shape),
                b_shape: InlineShape::new(b_shape),
                a_dim,
                b_dim,
                a_size: k,
                b_size: bk,
            });
        }
        if !dot_expected_shape_matches(a_shape, b_shape, out_shape) {
            return Err(LinAlgError::OutputShapeMismatch);
        }
        let expected_len = shape_len(out_shape);
        check_output_len(out.len(), expected_len)?;
        let prefix_count = shape_len(&a_shape[..ar - 1]);
        for prefix in 0..prefix_count {
            let base = prefix * k;
            let mut sum = T::zero();
            for t in 0..k {
                sum = sum + a[base + t] * b[t];
            }
            out[prefix] = sum;
        }
        return Ok(());
    }
    let a_dim = ar - 1;
    let b_dim = br - 2;
    let k = a_shape[a_dim];
    let bk = b_shape[b_dim];
    if k != bk {
        return Err(LinAlgError::DotShapeMismatch {
            a_shape: InlineShape::new(a_shape),
            b_shape: InlineShape::new(b_shape),
            a_dim,
            b_dim,
            a_size: k,
            b_size: bk,
        });
    }
    if !dot_expected_shape_matches(a_shape, b_shape, out_shape) {
        return Err(LinAlgError::OutputShapeMismatch);
    }
    let expected_len = shape_len(out_shape);
    check_output_len(out.len(), expected_len)?;
    let a_prefix = shape_len(&a_shape[..ar - 1]);
    let b_prefix = shape_len(&b_shape[..br - 2]);
    let m = b_shape[br - 1];
    for ai in 0..a_prefix {
        let a_base = ai * k;
        for bi in 0..b_prefix {
            let b_base = bi * bk * m;
            let out_base = (ai * b_prefix + bi) * m;
            for j in 0..m {
                let mut sum = T::zero();
                for t in 0..k {
                    sum = sum + a[a_base + t] * b[b_base + t * m + j];
                }
                out[out_base + j] = sum;
            }
        }
    }
    Ok(())
}

/// NumPy `transpose` with optional axis permutation.
///
/// `axes == None` reverses all axes; `axes == Some(perm)` must be a
/// permutation of `0..shape.len()`. Elements are copied into `out` in C order.
/// Validation order and messages follow the pinned oracle contracts
/// (`axes don't match array`, `repeated axis in transpose`,
/// `axis N is out of bounds for array of dimension D`).
pub fn transpose<T: Copy>(
    x: &[T],
    shape: &[usize],
    axes: Option<&[usize]>,
    out: &mut [T],
) -> Result<(), LinAlgError> {
    let ndim = shape.len();
    let total = shape_len(shape);
    check_input_len(x.len(), total)?;
    check_output_len(out.len(), total)?;
    if let Some(perm) = axes {
        if perm.len() != ndim {
            return Err(LinAlgError::TransposeAxesMismatch);
        }
        for &axis in perm {
            if axis >= ndim {
                return Err(LinAlgError::AxisOutOfBounds { axis, ndim });
            }
        }
        for i in 0..ndim {
            for j in (i + 1)..ndim {
                if perm[i] == perm[j] {
                    return Err(LinAlgError::TransposeRepeatedAxis);
                }
            }
        }
        for out_idx in 0..total {
            let mut in_idx = 0usize;
            for i in 0..ndim {
                let in_axis = perm[i];
                let out_dim = shape[in_axis];
                let mut out_stride = 1usize;
                for j in (i + 1)..ndim {
                    out_stride = out_stride.saturating_mul(shape[perm[j]]);
                }
                let coord = if out_dim == 0 || out_stride == 0 {
                    0
                } else {
                    (out_idx / out_stride) % out_dim
                };
                let mut in_stride = 1usize;
                for d in (in_axis + 1)..ndim {
                    in_stride = in_stride.saturating_mul(shape[d]);
                }
                in_idx += coord * in_stride;
            }
            out[out_idx] = x[in_idx];
        }
    } else {
        for out_idx in 0..total {
            let mut in_idx = 0usize;
            for i in 0..ndim {
                let in_axis = ndim - 1 - i;
                let out_dim = shape[in_axis];
                let mut out_stride = 1usize;
                for j in (i + 1)..ndim {
                    out_stride = out_stride.saturating_mul(shape[ndim - 1 - j]);
                }
                let coord = if out_dim == 0 || out_stride == 0 {
                    0
                } else {
                    (out_idx / out_stride) % out_dim
                };
                let mut in_stride = 1usize;
                for d in (in_axis + 1)..ndim {
                    in_stride = in_stride.saturating_mul(shape[d]);
                }
                in_idx += coord * in_stride;
            }
            out[out_idx] = x[in_idx];
        }
    }
    Ok(())
}
