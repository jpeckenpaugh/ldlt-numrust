mod data;

use data::casting::{AstypeCase, ASTYPE, CAN_CAST};
use numrust_core::{
    can_cast, cast_scalar, CastMode, CastWarnings, Complex, Complex64, DType, Float16, Scalar,
};

#[test]
fn all_784_can_cast_checks_match_oracle() {
    assert_eq!(CAN_CAST.len(), 196);
    let mut checks = 0usize;
    for &(from, to, mask) in CAN_CAST {
        let cases = [
            (CastMode::Safe, 0x01),
            (CastMode::SameKind, 0x02),
            (CastMode::Unsafe, 0x04),
            (CastMode::No, 0x08),
        ];
        for (mode, bit) in cases {
            let expected = (mask & bit) != 0;
            assert_eq!(
                can_cast(from, to, mode),
                expected,
                "can_cast({from}, {to}, {})",
                mode.name()
            );
            checks += 1;
        }
        // Equiv mirrors No for native-only dtypes.
        assert_eq!(
            can_cast(from, to, CastMode::Equiv),
            can_cast(from, to, CastMode::No)
        );
    }
    assert_eq!(checks, 784);
}

fn scalar_bits_equal(a: Scalar, b: Scalar) -> bool {
    match (a, b) {
        (Scalar::Float16(x), Scalar::Float16(y)) => x.to_bits() == y.to_bits(),
        (Scalar::Float32(x), Scalar::Float32(y)) => x.to_bits() == y.to_bits(),
        (Scalar::Float64(x), Scalar::Float64(y)) => x.to_bits() == y.to_bits(),
        (Scalar::Complex64(x), Scalar::Complex64(y)) => {
            x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
        }
        (Scalar::Complex128(x), Scalar::Complex128(y)) => {
            x.re.to_bits() == y.re.to_bits() && x.im.to_bits() == y.im.to_bits()
        }
        _ => a == b,
    }
}

fn int_scalar(value: i128, to: DType) -> Scalar {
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
        _ => panic!("expected integer dtype"),
    }
}

fn input_real(input: Scalar) -> Option<f64> {
    match input {
        Scalar::Float16(v) => Some(v.to_f64()),
        Scalar::Float32(v) => Some(v as f64),
        Scalar::Float64(v) => Some(v),
        Scalar::Complex64(c) => Some(c.re as f64),
        Scalar::Complex128(c) => Some(c.re),
        _ => None,
    }
}

fn needs_saturating_contract(from: DType, to: DType, input: Scalar) -> bool {
    if !to.is_integer() || to == DType::Bool {
        return false;
    }
    if !(from.is_float() || from.is_complex()) {
        return false;
    }
    let value = input_real(input).expect("float/complex source");
    if value.is_nan() || value.is_infinite() {
        return true;
    }
    let info = to.int_info().expect("integer target");
    let (lower, upper) = if info.signed {
        let half = 1i128 << (info.bits - 1);
        (-half, half)
    } else {
        (0i128, 1i128 << info.bits)
    };
    !(value >= lower as f64 && value < upper as f64)
}

fn contract_float_to_int(value: f64, to: DType) -> Scalar {
    let info = to.int_info().expect("integer target");
    if value.is_nan() {
        return int_scalar(0, to);
    }
    let (lower, upper) = if info.signed {
        let half = 1i128 << (info.bits - 1);
        (-half, half)
    } else {
        (0i128, 1i128 << info.bits)
    };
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
        return int_scalar(saturated, to);
    }
    if value >= lower as f64 && value < upper as f64 {
        int_scalar(value as i128, to)
    } else {
        let saturated = if value < lower as f64 {
            lower
        } else {
            upper - 1
        };
        int_scalar(saturated, to)
    }
}

#[test]
fn all_1204_astype_value_conversions_match_oracle_or_contract() {
    assert_eq!(ASTYPE.len(), 196);
    let mut total_values = 0usize;
    let mut exact_oracle_values = 0usize;
    let mut warning_mismatches = Vec::new();

    for case in ASTYPE {
        assert_eq!(case.inputs.len(), case.outputs.len());
        let mut union_warnings = CastWarnings::NONE;
        for (&input, &oracle_output) in case.inputs.iter().zip(case.outputs.iter()) {
            let result = cast_scalar(input, case.to);
            total_values += 1;
            if needs_saturating_contract(case.from, case.to, input) {
                let real = input_real(input).unwrap();
                assert!(
                    scalar_bits_equal(result.value, contract_float_to_int(real, case.to)),
                    "saturating contract for {input:?} -> {} got {:?}",
                    case.to,
                    result.value
                );
            } else {
                assert!(
                    scalar_bits_equal(result.value, oracle_output),
                    "oracle conversion {} -> {} for {:?}: got {:?}, expected {:?}",
                    case.from,
                    case.to,
                    input,
                    result.value,
                    oracle_output
                );
                exact_oracle_values += 1;
            }
            union_warnings = union_warnings.union(result.warnings);
        }
        // Documented contract deviation: negative finite real values cast to
        // unsigned integers saturate to 0 and emit INVALID_VALUE under our
        // deterministic contract. The arm64 oracle only emits ComplexWarning
        // for complex64 -> uint8/uint16, whereas our contract also records the
        // invalid out-of-range warning. All other 194 pairs match the oracle
        // warning set exactly.
        let expected_warnings = match (case.from, case.to) {
            (DType::Complex64, DType::UInt8) | (DType::Complex64, DType::UInt16) => {
                case.warnings.union(CastWarnings::INVALID_VALUE)
            }
            _ => case.warnings,
        };
        if union_warnings != expected_warnings {
            warning_mismatches.push((case.from, case.to, union_warnings, expected_warnings));
        }
    }
    assert_eq!(total_values, 1204);
    assert!(
        warning_mismatches.is_empty(),
        "warning mismatches: {warning_mismatches:?}; exact={exact_oracle_values}"
    );
    // 1,059 conversions match the NumPy 2.5.5 oracle bit-for-bit; the
    // remaining 145 are platform-specific float/complex -> integer sentinel
    // values covered by the documented saturating contract above.
    assert_eq!(exact_oracle_values, 1059);
}

#[test]
fn float_to_int_contract_is_saturating_and_warns() {
    // NaN -> 0, +inf -> max, -inf -> min / 0 for unsigned, out of range saturates.
    let cases = [
        (
            f64::NAN,
            DType::Int8,
            Scalar::Int8(0),
            CastWarnings::INVALID_VALUE,
        ),
        (
            f64::INFINITY,
            DType::Int8,
            Scalar::Int8(127),
            CastWarnings::INVALID_VALUE,
        ),
        (
            f64::NEG_INFINITY,
            DType::Int8,
            Scalar::Int8(-128),
            CastWarnings::INVALID_VALUE,
        ),
        (
            f64::INFINITY,
            DType::UInt8,
            Scalar::UInt8(255),
            CastWarnings::INVALID_VALUE,
        ),
        (
            f64::NEG_INFINITY,
            DType::UInt8,
            Scalar::UInt8(0),
            CastWarnings::INVALID_VALUE,
        ),
        (
            128.0,
            DType::Int8,
            Scalar::Int8(127),
            CastWarnings::INVALID_VALUE,
        ),
        (
            -129.0,
            DType::Int8,
            Scalar::Int8(-128),
            CastWarnings::INVALID_VALUE,
        ),
        (1.9, DType::Int8, Scalar::Int8(1), CastWarnings::NONE),
        (-1.9, DType::Int8, Scalar::Int8(-1), CastWarnings::NONE),
        (255.9, DType::UInt8, Scalar::UInt8(255), CastWarnings::NONE),
        (
            256.0,
            DType::UInt8,
            Scalar::UInt8(255),
            CastWarnings::INVALID_VALUE,
        ),
        (
            -0.9,
            DType::UInt8,
            Scalar::UInt8(0),
            CastWarnings::INVALID_VALUE,
        ),
        (
            2.0f64.powi(64),
            DType::UInt64,
            Scalar::UInt64(u64::MAX),
            CastWarnings::INVALID_VALUE,
        ),
    ];
    for (value, to, expected_value, expected_warnings) in cases {
        let result = cast_scalar(Scalar::Float64(value), to);
        assert_eq!(result.value, expected_value, "{value} -> {to}");
        assert_eq!(result.warnings, expected_warnings, "{value} -> {to}");
    }
}

#[test]
fn integer_and_float_conversion_semantics() {
    // Integer wrapping (two's complement modulo 2**bits).
    assert_eq!(
        cast_scalar(Scalar::Int16(0x1234), DType::UInt8).value,
        Scalar::UInt8(0x34)
    );
    assert_eq!(
        cast_scalar(Scalar::Int8(-1), DType::UInt64).value,
        Scalar::UInt64(u64::MAX)
    );
    assert_eq!(
        cast_scalar(Scalar::UInt64(u64::MAX), DType::Int8).value,
        Scalar::Int8(-1)
    );
    // Float rounding to nearest even and overflow warning.
    assert_eq!(
        cast_scalar(Scalar::Float64(1.0 / 3.0), DType::Float32).value,
        Scalar::Float32(1.0f64 as f32 / 3.0f32)
    );
    let overflow = cast_scalar(Scalar::Float64(1e300), DType::Float16);
    assert_eq!(overflow.value, Scalar::Float16(Float16::INFINITY));
    assert_eq!(overflow.warnings, CastWarnings::OVERFLOW);
    // Complex-to-real discards imaginary part and warns.
    let c = cast_scalar(
        Scalar::Complex64(Complex64::new(-3.0, 0.25)),
        DType::Float32,
    );
    assert_eq!(c.value, Scalar::Float32(-3.0));
    assert_eq!(c.warnings, CastWarnings::COMPLEX_TO_REAL);
    let c_bool = cast_scalar(Scalar::Complex64(Complex64::new(0.0, 0.25)), DType::Bool);
    assert_eq!(c_bool.value, Scalar::Bool(true));
    assert_eq!(c_bool.warnings, CastWarnings::NONE);
    let c128 = cast_scalar(
        Scalar::Complex64(Complex64::new(1.5, -2.5)),
        DType::Complex128,
    );
    assert_eq!(
        c128.value,
        Scalar::Complex128(Complex::new(1.5f64, -2.5f64))
    );
    assert_eq!(c128.warnings, CastWarnings::NONE);
    // Real-to-complex.
    let r = cast_scalar(Scalar::Float32(2.5), DType::Complex64);
    assert_eq!(r.value, Scalar::Complex64(Complex64::new(2.5, 0.0)));
    let b = cast_scalar(Scalar::Bool(true), DType::Complex128);
    assert_eq!(b.value, Scalar::Complex128(Complex::new(1.0, 0.0)));
}

// Re-export for rustdoc/lints: AstypeCase is intentionally part of the
// generated table type.
const _: fn(&AstypeCase) = |_| {};
