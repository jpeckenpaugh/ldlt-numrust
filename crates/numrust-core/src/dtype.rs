//! NumPy 2.5.5 dtype metadata and `iinfo`/`finfo` bounds tables.
//!
//! References:
//! - `numpy/_core/getlimits.py` (`finfo`, `iinfo`)
//! - `numpy/_core/include/numpy/ndarraytypes.h`
//! - `tools/numpy_oracle/vectors/promotion.json` (`bounds` section)

use core::fmt;

/// The 14 NumPy scalar dtypes covered by this crate.
///
/// The variant names are Rust-style; [`DType::name`] returns the canonical
/// NumPy dtype string name (`"bool"`, `"int8"`, ..., `"complex128"`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum DType {
    Bool,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Float16,
    Float32,
    Float64,
    Complex64,
    Complex128,
}

/// The broad category (NumPy `dtype.kind`) of a dtype.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Bool,
    SignedInteger,
    UnsignedInteger,
    Float,
    Complex,
}

impl Kind {
    /// Returns `true` for signed and unsigned integers (not `bool`).
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(self, Kind::SignedInteger | Kind::UnsignedInteger)
    }

    /// Returns `true` for floating-point dtypes (not complex).
    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Kind::Float)
    }

    /// Returns `true` for complex dtypes.
    #[inline]
    pub const fn is_complex(self) -> bool {
        matches!(self, Kind::Complex)
    }

    /// Returns `true` for every real numeric dtype (integers and floats).
    #[inline]
    pub const fn is_real(self) -> bool {
        matches!(
            self,
            Kind::SignedInteger | Kind::UnsignedInteger | Kind::Float
        )
    }

    /// Returns the NumPy single-character kind code.
    #[inline]
    pub const fn code(self) -> char {
        match self {
            Kind::Bool => 'b',
            Kind::SignedInteger => 'i',
            Kind::UnsignedInteger => 'u',
            Kind::Float => 'f',
            Kind::Complex => 'c',
        }
    }
}

/// NumPy `iinfo` metadata for `bool` and integer dtypes.
///
/// `min` and `max` are exact for every integer dtype, including `uint64`
/// (`max == 18446744073709551615`, which fits in `i128`) and `bool`
/// (`min == 0`, `max == 1`, mirroring the oracle's `false`/`true` bounds).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IntInfo {
    /// Bit width: 1 for `bool`, otherwise 8/16/32/64.
    pub bits: u32,
    /// `true` for signed integers; `false` for unsigned and `bool`.
    pub signed: bool,
    /// Minimum representable value.
    pub min: i128,
    /// Maximum representable value.
    pub max: i128,
}

/// NumPy `finfo` metadata for floating-point dtypes.
///
/// For complex dtypes the fields mirror the component `finfo` exactly, as in
/// the NumPy 2.5.5 oracle. Values are exact: comparisons should use
/// `to_bits()` when checking bit patterns.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct FloatInfo {
    /// Number of bits in the exponent field (`iexp`).
    pub bits: u32,
    /// `finfo.iexp`.
    pub iexp: i32,
    /// `finfo.machep` (negative number of mantissa bits).
    pub machep: i32,
    /// `finfo.maxexp`.
    pub maxexp: i32,
    /// `finfo.minexp`.
    pub minexp: i32,
    /// `finfo.negep`.
    pub negep: i32,
    /// `finfo.nmant` (explicit mantissa bits).
    pub nmant: i32,
    /// `finfo.precision` (decimal digits).
    pub precision: i32,
    /// `finfo.min` (most negative finite value).
    pub min: f64,
    /// `finfo.max` (largest finite value).
    pub max: f64,
    /// `finfo.eps` (spacing at 1.0).
    pub eps: f64,
    /// `finfo.epsneg` (spacing below 1.0).
    pub epsneg: f64,
    /// `finfo.tiny` (smallest positive normal).
    pub tiny: f64,
    /// `finfo.smallest_normal` (same as `tiny`).
    pub smallest_normal: f64,
    /// `finfo.smallest_subnormal`.
    pub smallest_subnormal: f64,
    /// `finfo.resolution` (`10 ** -precision` rounded to the dtype).
    pub resolution: f64,
}

impl DType {
    /// All 14 supported dtypes in oracle order.
    pub const ALL: [DType; 14] = [
        DType::Bool,
        DType::Int8,
        DType::Int16,
        DType::Int32,
        DType::Int64,
        DType::UInt8,
        DType::UInt16,
        DType::UInt32,
        DType::UInt64,
        DType::Float16,
        DType::Float32,
        DType::Float64,
        DType::Complex64,
        DType::Complex128,
    ];

    /// Canonical NumPy dtype name, e.g. `"bool"`, `"int8"`, `"float64"`.
    pub const fn name(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::Int8 => "int8",
            DType::Int16 => "int16",
            DType::Int32 => "int32",
            DType::Int64 => "int64",
            DType::UInt8 => "uint8",
            DType::UInt16 => "uint16",
            DType::UInt32 => "uint32",
            DType::UInt64 => "uint64",
            DType::Float16 => "float16",
            DType::Float32 => "float32",
            DType::Float64 => "float64",
            DType::Complex64 => "complex64",
            DType::Complex128 => "complex128",
        }
    }

    /// Parses a canonical NumPy dtype name.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bool" => Some(DType::Bool),
            "int8" => Some(DType::Int8),
            "int16" => Some(DType::Int16),
            "int32" => Some(DType::Int32),
            "int64" => Some(DType::Int64),
            "uint8" => Some(DType::UInt8),
            "uint16" => Some(DType::UInt16),
            "uint32" => Some(DType::UInt32),
            "uint64" => Some(DType::UInt64),
            "float16" => Some(DType::Float16),
            "float32" => Some(DType::Float32),
            "float64" => Some(DType::Float64),
            "complex64" => Some(DType::Complex64),
            "complex128" => Some(DType::Complex128),
            _ => None,
        }
    }

    /// Broad dtype category.
    pub const fn kind(self) -> Kind {
        match self {
            DType::Bool => Kind::Bool,
            DType::Int8 | DType::Int16 | DType::Int32 | DType::Int64 => Kind::SignedInteger,
            DType::UInt8 | DType::UInt16 | DType::UInt32 | DType::UInt64 => Kind::UnsignedInteger,
            DType::Float16 | DType::Float32 | DType::Float64 => Kind::Float,
            DType::Complex64 | DType::Complex128 => Kind::Complex,
        }
    }

    /// NumPy `dtype.itemsize` in bytes.
    pub const fn size(self) -> usize {
        match self {
            DType::Bool | DType::Int8 | DType::UInt8 => 1,
            DType::Int16 | DType::UInt16 | DType::Float16 => 2,
            DType::Int32 | DType::UInt32 | DType::Float32 => 4,
            DType::Int64 | DType::UInt64 | DType::Float64 | DType::Complex64 => 8,
            DType::Complex128 => 16,
        }
    }

    /// NumPy `dtype.alignment` in bytes (natural alignment of the scalar
    /// storage: equals `size` for real dtypes, and the component float
    /// alignment for complex dtypes).
    pub const fn alignment(self) -> usize {
        match self {
            DType::Bool | DType::Int8 | DType::UInt8 => 1,
            DType::Int16 | DType::UInt16 | DType::Float16 => 2,
            DType::Int32 | DType::UInt32 | DType::Float32 | DType::Complex64 => 4,
            DType::Int64 | DType::UInt64 | DType::Float64 | DType::Complex128 => 8,
        }
    }

    /// Bit width of the scalar precision: NumPy `iinfo.bits` for bool/int,
    /// `finfo.bits` for floats, and the component precision bits for complex
    /// dtypes (32 for `complex64`, 64 for `complex128`), matching the oracle.
    pub const fn bits(self) -> u32 {
        match self {
            DType::Bool => 1,
            DType::Int8 | DType::UInt8 => 8,
            DType::Int16 | DType::UInt16 | DType::Float16 => 16,
            DType::Int32 | DType::UInt32 | DType::Float32 | DType::Complex64 => 32,
            DType::Int64 | DType::UInt64 | DType::Float64 | DType::Complex128 => 64,
        }
    }

    /// Returns `true` for `bool`.
    #[inline]
    pub const fn is_bool(self) -> bool {
        matches!(self, DType::Bool)
    }

    /// Returns `true` for signed or unsigned integers (not `bool`).
    #[inline]
    pub const fn is_integer(self) -> bool {
        self.kind().is_integer()
    }

    /// Returns `true` for `int8`/`int16`/`int32`/`int64`.
    #[inline]
    pub const fn is_signed_int(self) -> bool {
        matches!(self.kind(), Kind::SignedInteger)
    }

    /// Returns `true` for `uint8`/`uint16`/`uint32`/`uint64`.
    #[inline]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self.kind(), Kind::UnsignedInteger)
    }

    /// Returns `true` for `float16`/`float32`/`float64`.
    #[inline]
    pub const fn is_float(self) -> bool {
        self.kind().is_float()
    }

    /// Returns `true` for `complex64`/`complex128`.
    #[inline]
    pub const fn is_complex(self) -> bool {
        self.kind().is_complex()
    }

    /// Returns `true` for any real numeric dtype (int, uint, float).
    #[inline]
    pub const fn is_real(self) -> bool {
        self.kind().is_real()
    }

    /// Component dtype for complex dtypes (`float32`/`float64`), otherwise
    /// `None`.
    pub const fn component_dtype(self) -> Option<DType> {
        match self {
            DType::Complex64 => Some(DType::Float32),
            DType::Complex128 => Some(DType::Float64),
            _ => None,
        }
    }

    /// `iinfo` bounds for `bool` and integer dtypes.
    pub const fn int_info(self) -> Option<IntInfo> {
        let info = match self {
            DType::Bool => IntInfo {
                bits: 1,
                signed: false,
                min: 0,
                max: 1,
            },
            DType::Int8 => IntInfo {
                bits: 8,
                signed: true,
                min: i8::MIN as i128,
                max: i8::MAX as i128,
            },
            DType::Int16 => IntInfo {
                bits: 16,
                signed: true,
                min: i16::MIN as i128,
                max: i16::MAX as i128,
            },
            DType::Int32 => IntInfo {
                bits: 32,
                signed: true,
                min: i32::MIN as i128,
                max: i32::MAX as i128,
            },
            DType::Int64 => IntInfo {
                bits: 64,
                signed: true,
                min: i64::MIN as i128,
                max: i64::MAX as i128,
            },
            DType::UInt8 => IntInfo {
                bits: 8,
                signed: false,
                min: 0,
                max: u8::MAX as i128,
            },
            DType::UInt16 => IntInfo {
                bits: 16,
                signed: false,
                min: 0,
                max: u16::MAX as i128,
            },
            DType::UInt32 => IntInfo {
                bits: 32,
                signed: false,
                min: 0,
                max: u32::MAX as i128,
            },
            DType::UInt64 => IntInfo {
                bits: 64,
                signed: false,
                min: 0,
                max: u64::MAX as i128,
            },
            _ => return None,
        };
        Some(info)
    }

    /// `finfo` bounds for `float16`/`float32`/`float64` and the component
    /// `finfo` of `complex64`/`complex128`.
    pub const fn float_info(self) -> Option<FloatInfo> {
        let info = match self {
            DType::Float16 => FLOAT16_INFO,
            DType::Float32 | DType::Complex64 => FLOAT32_INFO,
            DType::Float64 | DType::Complex128 => FLOAT64_INFO,
            _ => return None,
        };
        Some(info)
    }
}

const FLOAT16_INFO: FloatInfo = FloatInfo {
    bits: 16,
    iexp: 5,
    machep: -10,
    maxexp: 16,
    minexp: -14,
    negep: -11,
    nmant: 10,
    precision: 3,
    min: f64::from_bits(0xc0ef_fc00_0000_0000),
    max: f64::from_bits(0x40ef_fc00_0000_0000),
    eps: f64::from_bits(0x3f50_0000_0000_0000),
    epsneg: f64::from_bits(0x3f40_0000_0000_0000),
    tiny: f64::from_bits(0x3f10_0000_0000_0000),
    smallest_normal: f64::from_bits(0x3f10_0000_0000_0000),
    smallest_subnormal: f64::from_bits(0x3e70_0000_0000_0000),
    resolution: f64::from_bits(0x3f50_6400_0000_0000),
};

const FLOAT32_INFO: FloatInfo = FloatInfo {
    bits: 32,
    iexp: 8,
    machep: -23,
    maxexp: 128,
    minexp: -126,
    negep: -24,
    nmant: 23,
    precision: 6,
    min: f64::from_bits(0xc7ef_ffff_e000_0000),
    max: f64::from_bits(0x47ef_ffff_e000_0000),
    eps: f64::from_bits(0x3e80_0000_0000_0000),
    epsneg: f64::from_bits(0x3e70_0000_0000_0000),
    tiny: f64::from_bits(0x3810_0000_0000_0000),
    smallest_normal: f64::from_bits(0x3810_0000_0000_0000),
    smallest_subnormal: f64::from_bits(0x36a0_0000_0000_0000),
    resolution: f64::from_bits(0x3eb0_c6f7_a000_0000),
};

const FLOAT64_INFO: FloatInfo = FloatInfo {
    bits: 64,
    iexp: 11,
    machep: -52,
    maxexp: 1024,
    minexp: -1022,
    negep: -53,
    nmant: 52,
    precision: 15,
    min: f64::from_bits(0xffef_ffff_ffff_ffff),
    max: f64::from_bits(0x7fef_ffff_ffff_ffff),
    eps: f64::from_bits(0x3cb0_0000_0000_0000),
    epsneg: f64::from_bits(0x3ca0_0000_0000_0000),
    tiny: f64::from_bits(0x0010_0000_0000_0000),
    smallest_normal: f64::from_bits(0x0010_0000_0000_0000),
    smallest_subnormal: f64::from_bits(0x0000_0000_0000_0001),
    resolution: f64::from_bits(0x3cd2_03af_9ee7_5616),
};

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
