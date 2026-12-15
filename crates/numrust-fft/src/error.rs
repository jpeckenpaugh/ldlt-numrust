//! Stack-allocated error type matching NumPy 2.5.5 FFT exception contracts.
//!
//! NumPy raises `ValueError`, `TypeError`, `IndexError`, or
//! `ZeroDivisionError` with specific messages. The crate is `no_std` and
//! allocation-free by default, so [`FftError`] stores structured data plus a
//! small inline buffer for the invalid `norm` string.

use core::fmt;

/// Maximum number of bytes retained from an invalid `norm` string.
const NORM_CAPACITY: usize = 80;

/// Exception category, mirroring the Python exception class NumPy raises.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ErrorKind {
    /// Python `ValueError`.
    ValueError,
    /// Python `TypeError`.
    TypeError,
    /// Python `IndexError`.
    IndexError,
    /// Python `ZeroDivisionError`.
    ZeroDivisionError,
}

impl ErrorKind {
    /// Returns the Python exception class name (for example `"ValueError"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            ErrorKind::ValueError => "ValueError",
            ErrorKind::TypeError => "TypeError",
            ErrorKind::IndexError => "IndexError",
            ErrorKind::ZeroDivisionError => "ZeroDivisionError",
        }
    }
}

#[derive(Clone)]
enum Repr {
    InvalidDataPoints(isize),
    BadNorm { len: u8, buf: [u8; NORM_CAPACITY] },
    AxisNone,
    AxisTupleIndex,
    AxisOutOfBounds { axis: isize, ndim: usize },
    RfftComplexInput { odd: bool },
    NegativeDimensions,
    ZeroDivision,
    InputLength { actual: usize, expected: usize },
    OutputLength { actual: usize, expected: usize },
    ScratchLength { actual: usize, required: usize },
    ArrayTooLarge,
    ShapeAxesMismatch,
}

/// Error returned by FFT validation and execution.
///
/// The message matches the pinned NumPy 2.5.5 message for the error contracts
/// covered by the oracle vectors. Invalid `norm` strings longer than 79 bytes
/// are truncated in the diagnostic.
#[derive(Clone)]
pub struct FftError {
    kind: ErrorKind,
    repr: Repr,
}

impl FftError {
    pub(crate) fn invalid_data_points(n: isize) -> Self {
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::InvalidDataPoints(n),
        }
    }

    pub(crate) fn bad_norm(value: &str) -> Self {
        let bytes = value.as_bytes();
        let mut buf = [0u8; NORM_CAPACITY];
        let len = bytes.len().min(NORM_CAPACITY);
        buf[..len].copy_from_slice(&bytes[..len]);
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::BadNorm {
                len: len as u8,
                buf,
            },
        }
    }

    pub(crate) fn axis_none() -> Self {
        Self {
            kind: ErrorKind::TypeError,
            repr: Repr::AxisNone,
        }
    }

    pub(crate) fn axis_tuple_index() -> Self {
        Self {
            kind: ErrorKind::IndexError,
            repr: Repr::AxisTupleIndex,
        }
    }

    pub(crate) fn axis_out_of_bounds(axis: isize, ndim: usize) -> Self {
        Self {
            kind: ErrorKind::IndexError,
            repr: Repr::AxisOutOfBounds { axis, ndim },
        }
    }

    pub(crate) fn rfft_complex_input(n: usize) -> Self {
        Self {
            kind: ErrorKind::TypeError,
            repr: Repr::RfftComplexInput {
                odd: !n.is_multiple_of(2),
            },
        }
    }

    pub(crate) fn negative_dimensions() -> Self {
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::NegativeDimensions,
        }
    }

    pub(crate) fn zero_division() -> Self {
        Self {
            kind: ErrorKind::ZeroDivisionError,
            repr: Repr::ZeroDivision,
        }
    }

    pub(crate) fn input_length(actual: usize, expected: usize) -> Self {
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::InputLength { actual, expected },
        }
    }

    pub(crate) fn output_length(actual: usize, expected: usize) -> Self {
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::OutputLength { actual, expected },
        }
    }

    pub(crate) fn scratch_length(actual: usize, required: usize) -> Self {
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::ScratchLength { actual, required },
        }
    }

    pub(crate) fn array_too_large() -> Self {
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::ArrayTooLarge,
        }
    }

    pub(crate) fn shape_axes_mismatch() -> Self {
        Self {
            kind: ErrorKind::ValueError,
            repr: Repr::ShapeAxesMismatch,
        }
    }

    /// Returns the Python exception category.
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }
}

impl fmt::Display for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.repr {
            Repr::InvalidDataPoints(n) => {
                write!(f, "Invalid number of FFT data points ({n}) specified.")
            }
            Repr::BadNorm { len, buf } => {
                let value = core::str::from_utf8(&buf[..*len as usize]).unwrap_or("");
                write!(
                    f,
                    "Invalid norm value {value}; should be \"backward\", \"ortho\" or \"forward\"."
                )
            }
            Repr::AxisNone => f.write_str("tuple indices must be integers or slices, not NoneType"),
            Repr::AxisTupleIndex => f.write_str("tuple index out of range"),
            Repr::AxisOutOfBounds { axis, ndim } => {
                write!(
                    f,
                    "index {axis} is out of bounds for axis 0 with size {ndim}"
                )
            }
            Repr::RfftComplexInput { odd } => {
                let ufunc = if *odd { "rfft_n_odd" } else { "rfft_n_even" };
                write!(
                    f,
                    "ufunc '{ufunc}' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''"
                )
            }
            Repr::NegativeDimensions => f.write_str("negative dimensions are not allowed"),
            Repr::ZeroDivision => f.write_str("float division by zero"),
            Repr::InputLength { actual, expected } => {
                write!(
                    f,
                    "input array length {actual} does not match expected length {expected}"
                )
            }
            Repr::OutputLength { actual, expected } => {
                write!(
                    f,
                    "output buffer length {actual} does not match expected length {expected}"
                )
            }
            Repr::ScratchLength { actual, required } => {
                write!(
                    f,
                    "scratch buffer length {actual} is smaller than required length {required}"
                )
            }
            Repr::ArrayTooLarge => f.write_str("array is too large"),
            Repr::ShapeAxesMismatch => f.write_str("Shape and axes have different lengths."),
        }
    }
}

impl fmt::Debug for FftError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FftError")
            .field("kind", &self.kind)
            .field("message", &format_args!("{}", self))
            .finish()
    }
}

impl core::error::Error for FftError {}
