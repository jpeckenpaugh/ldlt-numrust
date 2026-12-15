// Generated from tools/numpy_oracle/vectors/promotion.json (NumPy 2.5.5).
use numrust_core::{Complex, DType, ErrorKind, Scalar, WeakScalar};

pub const CONSTRUCTOR_ERRORS: &[(WeakScalar, DType, ErrorKind, &str)] = &[
    (
        WeakScalar::Int(128),
        DType::Int8,
        ErrorKind::Overflow,
        "Python integer 128 out of bounds for int8",
    ),
    (
        WeakScalar::Int(-129),
        DType::Int8,
        ErrorKind::Overflow,
        "Python integer -129 out of bounds for int8",
    ),
    (
        WeakScalar::Int(200),
        DType::Int8,
        ErrorKind::Overflow,
        "Python integer 200 out of bounds for int8",
    ),
    (
        WeakScalar::Int(-1),
        DType::UInt8,
        ErrorKind::Overflow,
        "Python integer -1 out of bounds for uint8",
    ),
    (
        WeakScalar::Int(256),
        DType::UInt8,
        ErrorKind::Overflow,
        "Python integer 256 out of bounds for uint8",
    ),
    (
        WeakScalar::Int(9223372036854775808),
        DType::Int64,
        ErrorKind::Overflow,
        "Python int too large to convert to C long",
    ),
    (
        WeakScalar::Int(-1),
        DType::UInt64,
        ErrorKind::Overflow,
        "Python integer -1 out of bounds for uint64",
    ),
    (
        WeakScalar::Int(18446744073709551616),
        DType::UInt64,
        ErrorKind::Overflow,
        "Python int too large to convert to C long",
    ),
    (
        WeakScalar::Float(f64::from_bits(0x7ff8000000000000)),
        DType::Int8,
        ErrorKind::Value,
        "cannot convert float NaN to integer",
    ),
    (
        WeakScalar::Float(f64::from_bits(0x7ff8000000000000)),
        DType::Int64,
        ErrorKind::Value,
        "cannot convert float NaN to integer",
    ),
    (
        WeakScalar::Float(f64::from_bits(0x7ff8000000000000)),
        DType::UInt64,
        ErrorKind::Value,
        "cannot convert float NaN to integer",
    ),
    (
        WeakScalar::Float(f64::from_bits(0x7ff0000000000000)),
        DType::Int8,
        ErrorKind::Overflow,
        "cannot convert float infinity to integer",
    ),
    (
        WeakScalar::Float(f64::from_bits(0x7ff0000000000000)),
        DType::Int64,
        ErrorKind::Overflow,
        "cannot convert float infinity to integer",
    ),
    (
        WeakScalar::Float(f64::from_bits(0xfff0000000000000)),
        DType::Int64,
        ErrorKind::Overflow,
        "cannot convert float infinity to integer",
    ),
    (
        WeakScalar::Complex(Complex::new(
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
        )),
        DType::Float64,
        ErrorKind::Type,
        "float() argument must be a string or a real number, not 'complex'",
    ),
    (
        WeakScalar::Complex(Complex::new(
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
        )),
        DType::Int64,
        ErrorKind::Type,
        "int() argument must be a string, a bytes-like object or a real number, not 'complex'",
    ),
];

pub const CONSTRUCTOR_VALUES: &[(WeakScalar, DType, Scalar)] = &[
    (WeakScalar::Int(2), DType::Bool, Scalar::Bool(true)),
    (WeakScalar::Int(0), DType::Bool, Scalar::Bool(false)),
    (
        WeakScalar::Float(f64::from_bits(0x8000000000000000)),
        DType::Bool,
        Scalar::Bool(false),
    ),
    (
        WeakScalar::Float(f64::from_bits(0x7ff8000000000000)),
        DType::Bool,
        Scalar::Bool(true),
    ),
    (
        WeakScalar::Float(f64::from_bits(0x3ffe666666666666)),
        DType::Int8,
        Scalar::Int8(1),
    ),
    (
        WeakScalar::Float(f64::from_bits(0xbffe666666666666)),
        DType::Int8,
        Scalar::Int8(-1),
    ),
];
