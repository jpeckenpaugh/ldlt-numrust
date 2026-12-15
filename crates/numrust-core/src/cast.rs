//! NumPy 2.5.5 casting lattice and scalar value conversions.
//!
//! NumPy 2.5.5 references:
//! - `numpy/_core/src/multiarray/convert_datatype.c`
//!   (`PyArray_CanCastTypeTo` promotion/casting lattice tables)
//! - `numpy/_core/src/multiarray/arraytypes.c.src` (scalar cast loops)
//! - `tools/numpy_oracle/vectors/PROMOTION.md` (casting semantics and
//!   platform caveats)

use crate::complex::Complex;
use crate::dtype::DType;
use crate::float16::Float16;
use crate::scalar::Scalar;

/// NumPy casting modes (`casting=` argument of `np.can_cast` / `astype`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum CastMode {
    /// Only identical dtypes (`casting='no'`).
    No,
    /// Byte-order-equivalent casts; with native-only dtypes this is identical
    /// to [`CastMode::No`] (`casting='equiv'`).
    Equiv,
    /// Value-preserving casts only (`casting='safe'`).
    Safe,
    /// Safe casts plus casts within the same dtype kind (`casting='same_kind'`).
    SameKind,
    /// Any cast is allowed (`casting='unsafe'`).
    Unsafe,
}

impl CastMode {
    /// All casting modes in increasing permissiveness order.
    pub const ALL: [CastMode; 5] = [
        CastMode::No,
        CastMode::Equiv,
        CastMode::Safe,
        CastMode::SameKind,
        CastMode::Unsafe,
    ];

    /// Returns the NumPy keyword string for this mode.
    pub const fn name(self) -> &'static str {
        match self {
            CastMode::No => "no",
            CastMode::Equiv => "equiv",
            CastMode::Safe => "safe",
            CastMode::SameKind => "same_kind",
            CastMode::Unsafe => "unsafe",
        }
    }

    /// Parses a NumPy casting-mode keyword.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "no" => Some(CastMode::No),
            "equiv" => Some(CastMode::Equiv),
            "safe" => Some(CastMode::Safe),
            "same_kind" => Some(CastMode::SameKind),
            "unsafe" => Some(CastMode::Unsafe),
            _ => None,
        }
    }
}

/// `finfo.precision` of the float target used for integer-to-float safe-cast
/// checks (float16 -> 11 significand bits, float32 -> 24, float64 handled as
/// the NumPy safe-table terminal target).
fn float_significand_bits(dtype: DType) -> u32 {
    match dtype {
        DType::Float16 => 11,
        DType::Float32 => 24,
        DType::Float64 => 53,
        _ => 0,
    }
}

fn safe_cast(from: DType, to: DType) -> bool {
    use crate::dtype::Kind;

    if from == to {
        return true;
    }
    // bool safely casts to every supported dtype.
    if from == DType::Bool {
        return true;
    }
    if to == DType::Bool {
        return false;
    }

    match (from.kind(), to.kind()) {
        (Kind::SignedInteger, Kind::SignedInteger)
        | (Kind::UnsignedInteger, Kind::UnsignedInteger) => from.bits() <= to.bits(),
        (Kind::SignedInteger, Kind::UnsignedInteger)
        | (Kind::UnsignedInteger, Kind::SignedInteger) => {
            // Unsigned -> signed requires room for the sign bit.
            from.kind() == Kind::UnsignedInteger && from.bits() < to.bits()
        }
        (Kind::SignedInteger, Kind::Float) | (Kind::UnsignedInteger, Kind::Float) => {
            // NumPy's safe table accepts every 64-bit integer cast to float64
            // (matching `PyArray_CanCastSafely`), and uses significand bits for
            // float16/float32.
            to == DType::Float64 || from.bits() <= float_significand_bits(to)
        }
        (Kind::SignedInteger, Kind::Complex) | (Kind::UnsignedInteger, Kind::Complex) => {
            match to.component_dtype() {
                Some(component) => safe_cast(from, component),
                None => false,
            }
        }
        (Kind::Float, Kind::Float) => from.bits() <= to.bits(),
        (Kind::Float, Kind::Complex) => match to.component_dtype() {
            Some(component) => from.bits() <= component.bits(),
            None => false,
        },
        (Kind::Complex, Kind::Complex) => from.bits() <= to.bits(),
        _ => false,
    }
}

fn same_kind_cast(from: DType, to: DType) -> bool {
    use crate::dtype::Kind;

    if from == DType::Bool || to == DType::Bool {
        return false;
    }
    match from.kind() {
        Kind::Bool => false,
        Kind::SignedInteger => {
            matches!(to.kind(), Kind::SignedInteger | Kind::Float | Kind::Complex)
        }
        Kind::UnsignedInteger => matches!(
            to.kind(),
            Kind::SignedInteger | Kind::UnsignedInteger | Kind::Float | Kind::Complex
        ),
        Kind::Float => matches!(to.kind(), Kind::Float | Kind::Complex),
        Kind::Complex => matches!(to.kind(), Kind::Complex),
    }
}

/// Returns whether NumPy 2.5.5 allows casting `from` to `to` under `mode`.
///
/// Matches all 784 `can_cast` checks (196 ordered pairs × 4 oracle modes:
/// `safe`, `same_kind`, `unsafe`, `no`). `Equiv` equals `No` because these
/// dtypes are native-endian with no byte-order variants.
pub fn can_cast(from: DType, to: DType, mode: CastMode) -> bool {
    match mode {
        CastMode::No | CastMode::Equiv => from == to,
        CastMode::Unsafe => true,
        CastMode::Safe => safe_cast(from, to),
        CastMode::SameKind => safe_cast(from, to) || same_kind_cast(from, to),
    }
}

/// Warning message for invalid float-to-integer casts.
pub const INVALID_VALUE_MESSAGE: &str = "invalid value encountered in cast";
/// Warning message for floating-point overflow during a cast.
pub const OVERFLOW_MESSAGE: &str = "overflow encountered in cast";
/// Warning message for complex-to-real casts.
pub const COMPLEX_TO_REAL_MESSAGE: &str =
    "Casting complex values to real discards the imaginary part";

/// Bit flags of NumPy warning categories emitted by a cast.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct CastWarnings(u8);

impl CastWarnings {
    /// No warnings.
    pub const NONE: Self = Self(0);
    /// `RuntimeWarning: invalid value encountered in cast`.
    pub const INVALID_VALUE: Self = Self(1 << 0);
    /// `RuntimeWarning: overflow encountered in cast`.
    pub const OVERFLOW: Self = Self(1 << 1);
    /// `ComplexWarning: Casting complex values to real discards the imaginary part`.
    pub const COMPLEX_TO_REAL: Self = Self(1 << 2);

    /// Unions two warning sets.
    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    /// Returns `true` if all flags in `other` are present.
    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if no warnings are set.
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// Raw bitset value.
    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Builds a warning set from raw bits (unknown bits are preserved).
    #[inline]
    pub const fn from_bits(bits: u8) -> Self {
        Self(bits)
    }
}

/// Result of casting a scalar: converted value plus NumPy-compatible warning
/// flags.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct CastResult {
    /// Converted scalar in the target dtype.
    pub value: Scalar,
    /// Warning categories the cast would emit in NumPy.
    pub warnings: CastWarnings,
}

impl CastResult {
    #[inline]
    const fn new(value: Scalar, warnings: CastWarnings) -> Self {
        Self { value, warnings }
    }
}

fn cast_bool(value: bool, to: DType) -> Scalar {
    let bit_i = i128::from(value);
    match to {
        DType::Float16 => Scalar::Float16(if value { Float16::ONE } else { Float16::ZERO }),
        DType::Float32 => Scalar::Float32(if value { 1.0 } else { 0.0 }),
        DType::Float64 => Scalar::Float64(if value { 1.0 } else { 0.0 }),
        DType::Complex64 => {
            let r = if value { 1.0f32 } else { 0.0f32 };
            Scalar::Complex64(Complex::new(r, 0.0))
        }
        DType::Complex128 => {
            let r = if value { 1.0f64 } else { 0.0f64 };
            Scalar::Complex128(Complex::new(r, 0.0))
        }
        _ => wrapping_int_cast(bit_i, to),
    }
}

/// Converts an integer canonical value to any integer/uint/bool target using
/// two's-complement wraparound (`NumPy` `astype` integer cast semantics).
fn wrapping_int_cast(value: i128, to: DType) -> Scalar {
    match to {
        DType::Bool => Scalar::Bool(value != 0),
        DType::Int8 => Scalar::Int8(value as i8),
        DType::Int16 => Scalar::Int16(value as i16),
        DType::Int32 => Scalar::Int32(value as i32),
        DType::Int64 => Scalar::Int64(value as i64),
        DType::UInt8 => Scalar::UInt8(value as u8),
        DType::UInt16 => Scalar::UInt16(value as u16),
        DType::UInt32 => Scalar::UInt32(value as u32),
        DType::UInt64 => Scalar::UInt64(value as u64),
        DType::Float16 | DType::Float32 | DType::Float64 => int_to_float_scalar(value, to).0,
        DType::Complex64 | DType::Complex128 => int_to_complex_scalar(value, to).0,
    }
}

fn int_to_float_scalar(value: i128, to: DType) -> (Scalar, CastWarnings) {
    match to {
        DType::Float16 => {
            let f = Float16::from_f64(value as f64);
            let warnings = if f.is_infinite() && (value as f64).is_finite() {
                CastWarnings::OVERFLOW
            } else {
                CastWarnings::NONE
            };
            (Scalar::Float16(f), warnings)
        }
        DType::Float32 => {
            let f = value as f32;
            let warnings = if f.is_infinite() {
                CastWarnings::OVERFLOW
            } else {
                CastWarnings::NONE
            };
            (Scalar::Float32(f), warnings)
        }
        DType::Float64 => (Scalar::Float64(value as f64), CastWarnings::NONE),
        _ => (wrapping_int_cast(value, to), CastWarnings::NONE),
    }
}

fn int_to_complex_scalar(value: i128, to: DType) -> (Scalar, CastWarnings) {
    match to {
        DType::Complex64 => {
            let (real, warnings) = int_to_float_scalar(value, DType::Float32);
            let re = match real {
                Scalar::Float32(v) => v,
                _ => 0.0,
            };
            (Scalar::Complex64(Complex::new(re, 0.0)), warnings)
        }
        DType::Complex128 => {
            let (real, warnings) = int_to_float_scalar(value, DType::Float64);
            let re = match real {
                Scalar::Float64(v) => v,
                _ => 0.0,
            };
            (Scalar::Complex128(Complex::new(re, 0.0)), warnings)
        }
        _ => (Scalar::Float64(value as f64), CastWarnings::NONE),
    }
}

fn float_to_float_scalar(value: f64, to: DType) -> (Scalar, CastWarnings) {
    match to {
        DType::Float16 => {
            let h = Float16::from_f64(value);
            let warnings = if value.is_finite() && h.is_infinite() {
                CastWarnings::OVERFLOW
            } else {
                CastWarnings::NONE
            };
            (Scalar::Float16(h), warnings)
        }
        DType::Float32 => {
            let f = value as f32;
            let warnings = if value.is_finite() && f.is_infinite() {
                CastWarnings::OVERFLOW
            } else {
                CastWarnings::NONE
            };
            (Scalar::Float32(f), warnings)
        }
        DType::Float64 => (Scalar::Float64(value), CastWarnings::NONE),
        _ => (Scalar::Float64(value), CastWarnings::NONE),
    }
}

/// Documented float-to-integer `astype` contract:
/// - truncation toward zero;
/// - saturation at the target bounds for out-of-range finite values;
/// - NaN -> 0, +inf -> max, -inf -> min (or 0 for unsigned);
/// - `INVALID_VALUE` warning whenever the value is non-finite or outside the
///   target's representable range.
///
/// NumPy 2.5.5's out-of-range results are platform-specific (the arm64 oracle
/// records wrap/sentinel values); this deterministic contract follows the
/// guidance in `PROMOTION.md` ("Rust `as` saturates and maps NaN to zero").
fn float_to_int_scalar(value: f64, to: DType) -> (Scalar, CastWarnings) {
    let info = match to.int_info() {
        Some(info) => info,
        None => return (Scalar::Float64(value), CastWarnings::NONE),
    };

    if value.is_nan() {
        return (wrapping_int_cast(0, to), CastWarnings::INVALID_VALUE);
    }
    if value.is_infinite() {
        let saturated = if value.is_sign_negative() {
            if info.signed {
                info.min
            } else {
                0
            }
        } else {
            info.max
        };
        return (
            wrapping_int_cast(saturated, to),
            CastWarnings::INVALID_VALUE,
        );
    }

    let bits = info.bits;
    let (lower, upper) = if info.signed {
        let half = 1i128 << (bits - 1);
        (-half, half)
    } else {
        (0i128, 1i128 << bits)
    };
    let lower_f = lower as f64;
    let upper_f = upper as f64;
    if value >= lower_f && value < upper_f {
        let trunc = value as i128;
        (wrapping_int_cast(trunc, to), CastWarnings::NONE)
    } else {
        let saturated = if value < lower_f { lower } else { upper - 1 };
        (
            wrapping_int_cast(saturated, to),
            CastWarnings::INVALID_VALUE,
        )
    }
}

fn float_to_complex_scalar(value: f64, to: DType) -> (Scalar, CastWarnings) {
    match to {
        DType::Complex64 => {
            let re = value as f32;
            let warnings = if value.is_finite() && re.is_infinite() {
                CastWarnings::OVERFLOW
            } else {
                CastWarnings::NONE
            };
            (Scalar::Complex64(Complex::new(re, 0.0)), warnings)
        }
        DType::Complex128 => (
            Scalar::Complex128(Complex::new(value, 0.0)),
            CastWarnings::NONE,
        ),
        _ => (Scalar::Float64(value), CastWarnings::NONE),
    }
}

fn complex_to_complex_scalar(re: f64, im: f64, to: DType) -> (Scalar, CastWarnings) {
    match to {
        DType::Complex64 => {
            let r = re as f32;
            let i = im as f32;
            let r_over = re.is_finite() && r.is_infinite();
            let i_over = im.is_finite() && i.is_infinite();
            let warnings = if r_over || i_over {
                CastWarnings::OVERFLOW
            } else {
                CastWarnings::NONE
            };
            (Scalar::Complex64(Complex::new(r, i)), warnings)
        }
        DType::Complex128 => (Scalar::Complex128(Complex::new(re, im)), CastWarnings::NONE),
        _ => (Scalar::Float64(re), CastWarnings::NONE),
    }
}

fn cast_from_int(value: i128, to: DType) -> CastResult {
    use crate::dtype::Kind;
    match to.kind() {
        Kind::Bool | Kind::SignedInteger | Kind::UnsignedInteger => {
            CastResult::new(wrapping_int_cast(value, to), CastWarnings::NONE)
        }
        Kind::Float => {
            let (value, warnings) = int_to_float_scalar(value, to);
            CastResult::new(value, warnings)
        }
        Kind::Complex => {
            let (value, warnings) = int_to_complex_scalar(value, to);
            CastResult::new(value, warnings)
        }
    }
}

fn cast_from_float(value: f64, to: DType) -> CastResult {
    use crate::dtype::Kind;
    match to.kind() {
        Kind::Bool => CastResult::new(Scalar::Bool(value != 0.0), CastWarnings::NONE),
        Kind::SignedInteger | Kind::UnsignedInteger => {
            let (value, warnings) = float_to_int_scalar(value, to);
            CastResult::new(value, warnings)
        }
        Kind::Float => {
            let (value, warnings) = float_to_float_scalar(value, to);
            CastResult::new(value, warnings)
        }
        Kind::Complex => {
            let (value, warnings) = float_to_complex_scalar(value, to);
            CastResult::new(value, warnings)
        }
    }
}

fn cast_from_complex(re: f64, im: f64, to: DType) -> CastResult {
    use crate::dtype::Kind;
    match to.kind() {
        Kind::Bool => CastResult::new(Scalar::Bool(re != 0.0 || im != 0.0), CastWarnings::NONE),
        Kind::SignedInteger | Kind::UnsignedInteger => {
            let (value, warnings) = float_to_int_scalar(re, to);
            CastResult::new(value, warnings.union(CastWarnings::COMPLEX_TO_REAL))
        }
        Kind::Float => {
            let (value, warnings) = float_to_float_scalar(re, to);
            CastResult::new(value, warnings.union(CastWarnings::COMPLEX_TO_REAL))
        }
        Kind::Complex => {
            let (value, warnings) = complex_to_complex_scalar(re, im, to);
            CastResult::new(value, warnings)
        }
    }
}

/// Casts a dynamic scalar value to `to` with NumPy `astype` semantics.
///
/// Covers all 196 dtype conversion paths (1,204 oracle input conversions).
/// Integer width casts wrap modulo `2**bits`; float rounding uses IEEE
/// round-to-nearest-even; float-to-integer conversion follows the documented
/// saturating contract in [`float_to_int_scalar`]; complex-to-real discards the
/// imaginary part and sets [`CastWarnings::COMPLEX_TO_REAL`].
pub fn cast_scalar(value: Scalar, to: DType) -> CastResult {
    if value.dtype() == to {
        return CastResult::new(value, CastWarnings::NONE);
    }
    match value {
        Scalar::Bool(v) => CastResult::new(cast_bool(v, to), CastWarnings::NONE),
        Scalar::Int8(v) => cast_from_int(v as i128, to),
        Scalar::Int16(v) => cast_from_int(v as i128, to),
        Scalar::Int32(v) => cast_from_int(v as i128, to),
        Scalar::Int64(v) => cast_from_int(v as i128, to),
        Scalar::UInt8(v) => cast_from_int(v as i128, to),
        Scalar::UInt16(v) => cast_from_int(v as i128, to),
        Scalar::UInt32(v) => cast_from_int(v as i128, to),
        Scalar::UInt64(v) => cast_from_int(v as i128, to),
        Scalar::Float16(v) => cast_from_float(v.to_f64(), to),
        Scalar::Float32(v) => cast_from_float(v as f64, to),
        Scalar::Float64(v) => cast_from_float(v, to),
        Scalar::Complex64(c) => cast_from_complex(c.re as f64, c.im as f64, to),
        Scalar::Complex128(c) => cast_from_complex(c.re, c.im, to),
    }
}
