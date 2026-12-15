mod data;

use data::scalars::{CONSTRUCTOR_ERRORS, CONSTRUCTOR_VALUES};
use numrust_core::{
    cast_scalar, convert_weak_scalar, CastMode, CastWarnings, Complex, Complex64, DType, Float16,
    Scalar, WeakScalar,
};

#[test]
fn all_16_scalar_constructor_errors_match_kind_and_message() {
    assert_eq!(CONSTRUCTOR_ERRORS.len(), 16);
    for &(scalar, dtype, expected_kind, expected_message) in CONSTRUCTOR_ERRORS {
        let err =
            convert_weak_scalar(scalar, dtype).expect_err("constructor conversion should fail");
        assert_eq!(
            err.kind(),
            expected_kind,
            "error kind for {scalar:?} -> {dtype}"
        );
        assert_eq!(err.to_string(), expected_message);
        // The convenience method forwards to the same contract.
        assert_eq!(scalar.convert(dtype), Err(err));
    }
}

#[test]
fn all_6_scalar_constructor_values_match_oracle() {
    assert_eq!(CONSTRUCTOR_VALUES.len(), 6);
    for &(scalar, dtype, expected) in CONSTRUCTOR_VALUES {
        let actual = convert_weak_scalar(scalar, dtype).expect("valid scalar constructor");
        assert_eq!(actual, expected, "{scalar:?} -> {dtype}");
    }
    // Boolean truthiness edge cases.
    assert_eq!(
        convert_weak_scalar(WeakScalar::Float(f64::NAN), DType::Bool),
        Ok(Scalar::Bool(true))
    );
    assert_eq!(
        convert_weak_scalar(WeakScalar::Float(-0.0), DType::Bool),
        Ok(Scalar::Bool(false))
    );
    assert_eq!(
        convert_weak_scalar(WeakScalar::Float(f64::INFINITY), DType::Bool),
        Ok(Scalar::Bool(true))
    );
    assert_eq!(
        convert_weak_scalar(WeakScalar::Int(0), DType::Bool),
        Ok(Scalar::Bool(false))
    );
    assert_eq!(
        convert_weak_scalar(WeakScalar::Int(2), DType::Bool),
        Ok(Scalar::Bool(true))
    );
    assert_eq!(
        convert_weak_scalar(WeakScalar::Float(1.9), DType::Int8),
        Ok(Scalar::Int8(1))
    );
    assert_eq!(
        convert_weak_scalar(WeakScalar::Float(-1.9), DType::Int8),
        Ok(Scalar::Int8(-1))
    );
    // Complex constructor conversions.
    let c = WeakScalar::Complex(Complex::new(1.0, 2.0));
    assert_eq!(
        convert_weak_scalar(c, DType::Complex64),
        Ok(Scalar::Complex64(Complex64::new(1.0, 2.0)))
    );
    assert_eq!(convert_weak_scalar(c, DType::Bool), Ok(Scalar::Bool(true)));
}

#[test]
fn scalar_arithmetic_overflow_wrapping_examples() {
    // Integer wraparound on conversion (e.g. int8 127 + 1 -> -128):
    assert_eq!(
        cast_scalar(Scalar::Int16(127 + 1), DType::Int8),
        numrust_core::CastResult {
            value: Scalar::Int8(-128),
            warnings: CastWarnings::NONE
        }
    );
    assert_eq!(
        cast_scalar(Scalar::Int64(2147483648), DType::Int32).value,
        Scalar::Int32(-2147483648)
    );
    assert_eq!(
        cast_scalar(Scalar::Int16(-1), DType::UInt8).value,
        Scalar::UInt8(255)
    );
    assert_eq!(
        cast_scalar(Scalar::UInt16(256), DType::UInt8).value,
        Scalar::UInt8(0)
    );
    // Float16 65504 + 100 overflows to infinity with an overflow warning when
    // converted through the cast helper (same type addition overflow is a
    // ufunc concern handled in numrust-ufunc).
    let overflow = cast_scalar(Scalar::Float64(65504.0 + 100.0), DType::Float16);
    assert_eq!(overflow.value, Scalar::Float16(Float16::INFINITY));
    assert_eq!(overflow.warnings, CastWarnings::OVERFLOW);
    let f32_overflow = cast_scalar(Scalar::Float64(3.4e38 * 2.0), DType::Float32);
    assert_eq!(f32_overflow.value, Scalar::Float32(f32::INFINITY));
    assert_eq!(f32_overflow.warnings, CastWarnings::OVERFLOW);
    // -0.0 is falsey; NaN is truthy.
    assert_eq!(
        cast_scalar(Scalar::Float64(f64::NAN), DType::Bool).value,
        Scalar::Bool(true)
    );
    assert_eq!(
        cast_scalar(Scalar::Float64(-0.0), DType::Bool).value,
        Scalar::Bool(false)
    );
    // Casting warnings are composable.
    let w = CastWarnings::INVALID_VALUE.union(CastWarnings::OVERFLOW);
    assert!(w.contains(CastWarnings::INVALID_VALUE));
    assert!(w.contains(CastWarnings::OVERFLOW));
    assert!(!w.contains(CastWarnings::COMPLEX_TO_REAL));
    assert!(CastWarnings::from_bits(0).is_empty());
    assert_eq!(w.bits(), 3);
}

#[test]
fn cast_modes_and_names() {
    assert_eq!(CastMode::ALL.len(), 5);
    for mode in CastMode::ALL {
        assert_eq!(CastMode::from_name(mode.name()), Some(mode));
    }
    assert_eq!(CastMode::from_name("bogus"), None);
    assert_eq!(CastMode::No.name(), "no");
    assert_eq!(CastMode::Equiv.name(), "equiv");
    assert_eq!(CastMode::Safe.name(), "safe");
    assert_eq!(CastMode::SameKind.name(), "same_kind");
    assert_eq!(CastMode::Unsafe.name(), "unsafe");
}
