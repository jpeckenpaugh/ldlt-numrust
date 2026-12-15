//! Normalization modes and parameter conversion helpers.

use crate::error::FftError;

/// Normalization mode for FFT operations, matching NumPy's `norm=` values.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Norm {
    /// No scaling on forward transforms, `1/n` scaling on inverse transforms
    /// (NumPy default, `"backward"`).
    Backward,
    /// `1/n` scaling on forward transforms, no scaling on inverse transforms
    /// (`"forward"`).
    Forward,
    /// `1/sqrt(n)` scaling on both forward and inverse transforms (`"ortho"`).
    Ortho,
}

impl Norm {
    /// Parses a NumPy norm string.
    ///
    /// Returns a `ValueError` matching NumPy's message for unknown values.
    pub fn parse(value: &str) -> Result<Self, FftError> {
        match value {
            "backward" => Ok(Norm::Backward),
            "forward" => Ok(Norm::Forward),
            "ortho" => Ok(Norm::Ortho),
            other => Err(FftError::bad_norm(other)),
        }
    }

    /// Returns the NumPy string spelling of this mode.
    pub const fn as_str(self) -> &'static str {
        match self {
            Norm::Backward => "backward",
            Norm::Forward => "forward",
            Norm::Ortho => "ortho",
        }
    }
}

/// Argument accepted for the `norm` parameter.
///
/// Accepts [`Norm`], a NumPy-style Norm string (`&str`), or an optional
/// string (`Option<&str>`, where `None` means `"backward"`). Passing an
/// invalid string produces the NumPy `ValueError` contract.
pub trait NormParam {
    /// Resolves this argument into a [`Norm`].
    fn resolve_norm(self) -> Result<Norm, FftError>;
}

impl NormParam for Norm {
    #[inline]
    fn resolve_norm(self) -> Result<Norm, FftError> {
        Ok(self)
    }
}

impl NormParam for &str {
    #[inline]
    fn resolve_norm(self) -> Result<Norm, FftError> {
        Norm::parse(self)
    }
}

impl NormParam for Option<&str> {
    #[inline]
    fn resolve_norm(self) -> Result<Norm, FftError> {
        match self {
            Some(value) => Norm::parse(value),
            None => Ok(Norm::Backward),
        }
    }
}
