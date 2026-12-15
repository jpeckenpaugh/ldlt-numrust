//! Error contracts with NumPy 2.5.5-compatible messages.
//!
//! NumPy references:
//! - `numpy/linalg/_linalg.py` (`LinAlgError`, `ValueError` messages for shape,
//!   UPLO, mode, and norm validation)
//! - `numpy/_core/src/umath/matmul.c.src` and `numpy/_core/numeric.py`
//!   (gufunc core-dimension mismatch messages and `dot` alignment messages)
//! - `numpy/_core/src/multiarray/mapping.c` (transpose axis errors)

use core::fmt;

/// Fixed-capacity inline string used by error payloads so the error type stays
/// `Copy` and allocation-free.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InlineStr {
    len: u8,
    bytes: [u8; 32],
}

impl InlineStr {
    /// Stores the leading bytes of `s`, truncating at a UTF-8 boundary if it
    /// exceeds 32 bytes. Oracle error tokens are short (`fro`, `nuc`, `bad`).
    pub fn new(s: &str) -> Self {
        let mut end = s.len().min(32);
        while !s.is_char_boundary(end) {
            end -= 1;
        }
        let mut bytes = [0u8; 32];
        bytes[..end].copy_from_slice(&s.as_bytes()[..end]);
        Self {
            len: end as u8,
            bytes,
        }
    }

    /// Returns the stored string.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

impl fmt::Display for InlineStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Fixed-capacity shape used by `dot` alignment error payloads.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InlineShape {
    len: u8,
    dims: [usize; 8],
}

impl InlineShape {
    /// Captures up to the first 8 dimensions of `shape`.
    pub fn new(shape: &[usize]) -> Self {
        let mut dims = [0usize; 8];
        let n = shape.len().min(8);
        dims[..n].copy_from_slice(&shape[..n]);
        Self {
            len: shape.len().min(255) as u8,
            dims,
        }
    }
}

impl fmt::Display for InlineShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let len = self.len as usize;
        let shown = len.min(8);
        f.write_str("(")?;
        for i in 0..shown {
            if i > 0 {
                f.write_str(",")?;
            }
            write!(f, "{}", self.dims[i])?;
        }
        if len > shown {
            if shown > 0 {
                f.write_str(",")?;
            }
            f.write_str("...")?;
        }
        if len == 1 {
            f.write_str(",")?;
        }
        f.write_str(")")
    }
}

/// Errors produced by `numrust-linalg`.
///
/// Display output matches the pinned NumPy 2.5.5 oracle messages where the
/// oracle records an exact string contract. NumPy distinguishes `LinAlgError`,
/// `ValueError`, and `AxisError`; this crate uses a single `LinAlgError` enum
/// because Rust callers match on variants and Display strings.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LinAlgError {
    /// LU factorization encountered an exactly zero pivot.
    SingularMatrix,
    /// Cholesky encountered a non-positive or NaN pivot.
    NotPositiveDefinite,
    /// Last two dimensions of an array are not square.
    MustBeSquare,
    /// Fewer than two dimensions were supplied to a routine requiring 2-D.
    InvalidDimensionality {
        /// Rank of the supplied array.
        rank: usize,
    },
    /// Arrays with more than two dimensions are not supported by this
    /// operation in this crate.
    UnsupportedRank {
        /// Rank of the supplied array.
        rank: usize,
    },
    /// `qr` received an unrecognized mode string.
    UnrecognizedMode(InlineStr),
    /// `eigh` received a UPLO argument other than `L` or `U`.
    InvalidUplo,
    /// `norm` received an invalid order for a vector.
    InvalidNormOrderVector(InlineStr),
    /// `norm` received an invalid order for a matrix.
    InvalidNormOrderMatrix,
    /// `norm` received an order for an array with too many dimensions.
    ImproperDimensions,
    /// A minimum reduction was requested over a zero-size axis set.
    ZeroSizeMinimum,
    /// `transpose` axes contain a repeated axis.
    TransposeRepeatedAxis,
    /// `transpose` axes length differs from the array rank.
    TransposeAxesMismatch,
    /// A transpose axis is outside `0..ndim`.
    AxisOutOfBounds {
        /// Requested axis.
        axis: usize,
        /// Array rank.
        ndim: usize,
    },
    /// `matmul` operand has fewer than one dimension.
    MatMulNotEnoughDims {
        /// Operand index (0 or 1).
        operand: usize,
        /// Number of dimensions the operand had.
        has: usize,
    },
    /// Gufunc-style core dimension mismatch (matmul or solve RHS).
    GufuncCoreDimMismatch {
        /// Gufunc name (for example `matmul`, `solve1`, `solve`).
        name: &'static str,
        /// Operand index.
        operand: usize,
        /// Core dimension index.
        core_dim: usize,
        /// Gufunc signature.
        signature: &'static str,
        /// Actual size of the mismatching dimension.
        size: usize,
        /// Expected size from the other operand.
        expected: usize,
    },
    /// `dot` operands are not aligned.
    DotShapeMismatch {
        /// Shape of operand a.
        a_shape: InlineShape,
        /// Shape of operand b.
        b_shape: InlineShape,
        /// Misaligned axis of operand a.
        a_dim: usize,
        /// Misaligned axis of operand b.
        b_dim: usize,
        /// Size of the misaligned axis of a.
        a_size: usize,
        /// Size of the misaligned axis of b.
        b_size: usize,
    },
    /// A supplied data/scratch slice is too short or has the wrong length.
    BufferLengthMismatch {
        /// Required element count.
        expected: usize,
        /// Actual slice length.
        actual: usize,
    },
    /// A caller-provided output shape does not match the operation result.
    OutputShapeMismatch,
    /// Batch dimensions of `matmul` operands cannot broadcast together.
    BroadcastMismatch,
    /// Integer `matrix_power` does not support negative exponents.
    NegativeIntegerPower,
}

impl fmt::Display for LinAlgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            LinAlgError::SingularMatrix => f.write_str("Singular matrix"),
            LinAlgError::NotPositiveDefinite => f.write_str("Matrix is not positive definite"),
            LinAlgError::MustBeSquare => {
                f.write_str("Last 2 dimensions of the array must be square")
            }
            LinAlgError::InvalidDimensionality { rank } => write!(
                f,
                "{rank}-dimensional array given. Array must be at least two-dimensional"
            ),
            LinAlgError::UnsupportedRank { rank } => write!(
                f,
                "arrays with {rank} dimensions are not supported by this operation (expected 2)"
            ),
            LinAlgError::UnrecognizedMode(mode) => write!(f, "Unrecognized mode '{mode}'"),
            LinAlgError::InvalidUplo => f.write_str("UPLO argument must be 'L' or 'U'"),
            LinAlgError::InvalidNormOrderVector(order) => {
                write!(f, "Invalid norm order '{order}' for vectors")
            }
            LinAlgError::InvalidNormOrderMatrix => f.write_str("Invalid norm order for matrices."),
            LinAlgError::ImproperDimensions => {
                f.write_str("Improper number of dimensions to norm.")
            }
            LinAlgError::ZeroSizeMinimum => {
                f.write_str("zero-size array to reduction operation minimum which has no identity")
            }
            LinAlgError::TransposeRepeatedAxis => f.write_str("repeated axis in transpose"),
            LinAlgError::TransposeAxesMismatch => f.write_str("axes don't match array"),
            LinAlgError::AxisOutOfBounds { axis, ndim } => write!(
                f,
                "axis {axis} is out of bounds for array of dimension {ndim}"
            ),
            LinAlgError::MatMulNotEnoughDims { operand, has } => write!(
                f,
                "matmul: Input operand {operand} does not have enough dimensions (has {has}, \
                 gufunc core with signature (n?,k),(k,m?)->(n?,m?) requires 1)"
            ),
            LinAlgError::GufuncCoreDimMismatch {
                name,
                operand,
                core_dim,
                signature,
                size,
                expected,
            } => write!(
                f,
                "{name}: Input operand {operand} has a mismatch in its core dimension {core_dim}, \
                 with gufunc signature {signature} (size {size} is different from {expected})"
            ),
            LinAlgError::DotShapeMismatch {
                a_shape,
                b_shape,
                a_dim,
                b_dim,
                a_size,
                b_size,
            } => write!(
                f,
                "shapes {a_shape} and {b_shape} not aligned: {a_size} (dim {a_dim}) \
                 != {b_size} (dim {b_dim})"
            ),
            LinAlgError::BufferLengthMismatch { expected, actual } => write!(
                f,
                "buffer length {actual} does not match expected length {expected}"
            ),
            LinAlgError::OutputShapeMismatch => {
                f.write_str("output shape does not match the operation result shape")
            }
            LinAlgError::BroadcastMismatch => {
                f.write_str("operands could not be broadcast together")
            }
            LinAlgError::NegativeIntegerPower => {
                f.write_str("negative matrix power requires a floating-point dtype")
            }
        }
    }
}

impl core::error::Error for LinAlgError {}
