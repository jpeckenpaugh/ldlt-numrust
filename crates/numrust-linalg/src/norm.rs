//! Vector and matrix norms matching `numpy.linalg.norm` order semantics.
//!
//! NumPy 2.5.5 reference: `numpy/linalg/_linalg.py::norm` (vector orders
//! `None`, 1, 2, inf, -1, -inf; matrix orders `None`/`fro`, `nuc`, 1, -1, 2,
//! -2, inf, -inf; 3-D+ arrays support only `ord=None`, which returns the
//! Frobenius norm over all elements).

use crate::error::{InlineStr, LinAlgError};
use crate::scalar::RealFloat;
use crate::svd::singular_stats;
use crate::util::{check_input_len, check_output_len, shape_len};

/// NumPy norm order selector.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum NormOrder {
    /// `ord=None` (2-norm for vectors, Frobenius for matrices).
    Default,
    /// `ord=1` (sum of absolute values for vectors, max column sum for matrices).
    One,
    /// `ord=2` (Euclidean for vectors, largest singular value for matrices).
    Two,
    /// `ord=inf` (max absolute value for vectors, max row sum for matrices).
    Inf,
    /// `ord=-1` (reciprocal sum of reciprocals for vectors, min column sum for
    /// matrices).
    NegOne,
    /// `ord=-inf` (min absolute value for vectors, min row sum for matrices).
    NegInf,
    /// `ord=-2` (reciprocal L2 for vectors, smallest singular value for matrices).
    NegTwo,
    /// `ord='fro'` (Frobenius; matrices only, invalid for vectors).
    Fro,
    /// `ord='nuc'` (nuclear norm; matrices only, invalid for vectors).
    Nuc,
    /// Any unrecognized token, preserved for exact error messages.
    Named(InlineStr),
}

impl NormOrder {
    /// Parses a NumPy string order token (`"inf"`, `"-inf"`, `"fro"`, `"nuc"`,
    /// or an arbitrary invalid token). Numeric orders are represented by the
    /// corresponding variants directly.
    pub fn parse(token: &str) -> Self {
        match token {
            "inf" => NormOrder::Inf,
            "-inf" => NormOrder::NegInf,
            "fro" => NormOrder::Fro,
            "nuc" => NormOrder::Nuc,
            other => NormOrder::Named(InlineStr::new(other)),
        }
    }
}

/// Scratch length required by [`norm`] for a matrix of `m x n` elements when
/// using orders `2`, `-2`, or `nuc`: `max(m, n) * min(m, n)`.
pub const fn norm_scratch_len(m: usize, n: usize) -> usize {
    let r = if m >= n { m } else { n };
    let c = if m >= n { n } else { m };
    r.saturating_mul(c)
}

fn euclidean<F: RealFloat>(x: &[F]) -> F {
    if x.is_empty() {
        return F::zero();
    }
    let mut max = F::zero();
    for &v in x {
        let a = v.abs_val();
        if a > max {
            max = a;
        }
    }
    if max == F::zero() {
        return F::zero();
    }
    let mut sum = F::zero();
    for &v in x {
        let q = v / max;
        sum = sum + q * q;
    }
    max * sum.sqrt_val()
}

fn norm_vector<F: RealFloat>(x: &[F], ord: NormOrder) -> Result<F, LinAlgError> {
    match ord {
        NormOrder::Default | NormOrder::Two => Ok(euclidean(x)),
        NormOrder::One => {
            let mut sum = F::zero();
            for &v in x {
                sum = sum + v.abs_val();
            }
            Ok(sum)
        }
        NormOrder::Inf => {
            if x.is_empty() {
                return Ok(F::zero());
            }
            let mut max = F::zero();
            for &v in x {
                let a = v.abs_val();
                if a > max {
                    max = a;
                }
            }
            Ok(max)
        }
        NormOrder::NegOne => {
            if x.is_empty() {
                return Ok(F::zero());
            }
            let mut sum = F::zero();
            for &v in x {
                let a = v.abs_val();
                if a == F::zero() {
                    return Ok(F::zero());
                }
                sum = sum + F::one() / a;
            }
            Ok(F::one() / sum)
        }
        NormOrder::NegInf => {
            if x.is_empty() {
                return Err(LinAlgError::ZeroSizeMinimum);
            }
            let mut min = F::infinity();
            for &v in x {
                let a = v.abs_val();
                if a < min {
                    min = a;
                }
            }
            Ok(min)
        }
        NormOrder::NegTwo => {
            if x.is_empty() {
                return Ok(F::zero());
            }
            let mut sum = F::zero();
            for &v in x {
                let a = v.abs_val();
                if a == F::zero() {
                    return Ok(F::zero());
                }
                let inv = F::one() / a;
                sum = sum + inv * inv;
            }
            Ok((F::one() / sum).sqrt_val())
        }
        NormOrder::Fro => Err(LinAlgError::InvalidNormOrderVector(InlineStr::new("fro"))),
        NormOrder::Nuc => Err(LinAlgError::InvalidNormOrderVector(InlineStr::new("nuc"))),
        NormOrder::Named(token) => Err(LinAlgError::InvalidNormOrderVector(token)),
    }
}

fn norm_matrix<F: RealFloat>(
    x: &[F],
    m: usize,
    n: usize,
    ord: NormOrder,
    work: &mut [F],
) -> Result<F, LinAlgError> {
    match ord {
        NormOrder::Default | NormOrder::Fro => Ok(euclidean(&x[..m * n])),
        NormOrder::One => {
            if n == 0 {
                return Ok(F::zero());
            }
            let mut max = F::zero();
            for j in 0..n {
                let mut sum = F::zero();
                for i in 0..m {
                    sum = sum + x[i * n + j].abs_val();
                }
                if sum > max {
                    max = sum;
                }
            }
            Ok(max)
        }
        NormOrder::NegOne => {
            if n == 0 {
                return Err(LinAlgError::ZeroSizeMinimum);
            }
            let mut min = F::infinity();
            for j in 0..n {
                let mut sum = F::zero();
                for i in 0..m {
                    sum = sum + x[i * n + j].abs_val();
                }
                if sum < min {
                    min = sum;
                }
            }
            Ok(min)
        }
        NormOrder::Inf => {
            if m == 0 {
                return Ok(F::zero());
            }
            let mut max = F::zero();
            for i in 0..m {
                let mut sum = F::zero();
                for j in 0..n {
                    sum = sum + x[i * n + j].abs_val();
                }
                if sum > max {
                    max = sum;
                }
            }
            Ok(max)
        }
        NormOrder::NegInf => {
            if m == 0 {
                return Err(LinAlgError::ZeroSizeMinimum);
            }
            let mut min = F::infinity();
            for i in 0..m {
                let mut sum = F::zero();
                for j in 0..n {
                    sum = sum + x[i * n + j].abs_val();
                }
                if sum < min {
                    min = sum;
                }
            }
            Ok(min)
        }
        NormOrder::Two | NormOrder::Nuc | NormOrder::NegTwo => {
            let k = m.min(n);
            if k == 0 {
                return if matches!(ord, NormOrder::NegTwo) {
                    Err(LinAlgError::ZeroSizeMinimum)
                } else {
                    Ok(F::zero())
                };
            }
            check_output_len(work.len(), norm_scratch_len(m, n))?;
            let (max, min, sum) = singular_stats(&x[..m * n], m, n, work)?;
            match ord {
                NormOrder::Two => Ok(max),
                NormOrder::NegTwo => Ok(min),
                NormOrder::Nuc => Ok(sum),
                _ => Ok(F::zero()),
            }
        }
        NormOrder::Named(_) => Err(LinAlgError::InvalidNormOrderMatrix),
    }
}

/// Computes the NumPy-compatible norm of an array with the given shape.
///
/// Arrays of rank 1 are treated as vectors, rank 2 as matrices, and rank > 2
/// accept only [`NormOrder::Default`] (Frobenius norm over all elements, like
/// NumPy). `work` must hold [`norm_scratch_len`] elements for matrix orders
/// `2`, `-2`, and `nuc`; it is unused for other orders.
pub fn norm<F: RealFloat>(
    x: &[F],
    shape: &[usize],
    ord: NormOrder,
    work: &mut [F],
) -> Result<F, LinAlgError> {
    let expected = shape_len(shape);
    check_input_len(x.len(), expected)?;
    match shape.len() {
        1 => norm_vector(x, ord),
        2 => norm_matrix(x, shape[0], shape[1], ord, work),
        0 => match ord {
            NormOrder::Default => Ok(if x.is_empty() {
                F::zero()
            } else {
                x[0].abs_val()
            }),
            NormOrder::Named(_) => Err(LinAlgError::InvalidNormOrderMatrix),
            _ => Err(LinAlgError::ImproperDimensions),
        },
        _ => match ord {
            NormOrder::Default => Ok(euclidean(x)),
            NormOrder::Named(_) => Err(LinAlgError::ImproperDimensions),
            _ => Err(LinAlgError::ImproperDimensions),
        },
    }
}
