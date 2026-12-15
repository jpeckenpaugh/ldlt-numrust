mod data;

use data::bounds::BOUNDS;
use numrust_core::{
    can_cast, cast_scalar, promote, promote3, result_type, result_type_scalar, CastMode,
    CastWarnings, Complex, Complex128, Complex64, DType, Element, Float16, Kind, NumPyScalar,
    Scalar, WeakScalar,
};

#[test]
fn dtype_names_round_trip_and_metadata() {
    let expected = [
        ("bool", 1, 1, 1, Kind::Bool, false, false, false, false),
        (
            "int8",
            1,
            1,
            8,
            Kind::SignedInteger,
            true,
            true,
            false,
            false,
        ),
        (
            "int16",
            2,
            2,
            16,
            Kind::SignedInteger,
            true,
            true,
            false,
            false,
        ),
        (
            "int32",
            4,
            4,
            32,
            Kind::SignedInteger,
            true,
            true,
            false,
            false,
        ),
        (
            "int64",
            8,
            8,
            64,
            Kind::SignedInteger,
            true,
            true,
            false,
            false,
        ),
        (
            "uint8",
            1,
            1,
            8,
            Kind::UnsignedInteger,
            true,
            false,
            false,
            false,
        ),
        (
            "uint16",
            2,
            2,
            16,
            Kind::UnsignedInteger,
            true,
            false,
            false,
            false,
        ),
        (
            "uint32",
            4,
            4,
            32,
            Kind::UnsignedInteger,
            true,
            false,
            false,
            false,
        ),
        (
            "uint64",
            8,
            8,
            64,
            Kind::UnsignedInteger,
            true,
            false,
            false,
            false,
        ),
        ("float16", 2, 2, 16, Kind::Float, false, false, true, false),
        ("float32", 4, 4, 32, Kind::Float, false, false, true, false),
        ("float64", 8, 8, 64, Kind::Float, false, false, true, false),
        (
            "complex64",
            8,
            4,
            32,
            Kind::Complex,
            false,
            false,
            false,
            true,
        ),
        (
            "complex128",
            16,
            8,
            64,
            Kind::Complex,
            false,
            false,
            false,
            true,
        ),
    ];
    assert_eq!(DType::ALL.len(), expected.len());
    for (dtype, (name, size, align, bits, kind, is_int, signed, is_float, is_complex)) in
        DType::ALL.into_iter().zip(expected)
    {
        assert_eq!(dtype.name(), name);
        assert_eq!(DType::from_name(name), Some(dtype));
        assert_eq!(dtype.size(), size);
        assert_eq!(dtype.alignment(), align);
        assert_eq!(dtype.bits(), bits);
        assert_eq!(dtype.kind(), kind);
        assert_eq!(dtype.is_integer(), is_int);
        assert_eq!(dtype.is_signed_int(), signed);
        assert_eq!(dtype.is_float(), is_float);
        assert_eq!(dtype.is_complex(), is_complex);
        assert_eq!(dtype.to_string(), name);
        assert_eq!(dtype.kind().code(), name.chars().next().unwrap_or('?'));
        if kind == Kind::Complex {
            assert!(dtype.component_dtype().unwrap().is_float());
        } else {
            assert_eq!(dtype.component_dtype(), None);
        }
    }
    assert_eq!(DType::from_name("float128"), None);
}

#[test]
fn bounds_match_oracle_iinfo_and_finfo_exactly() {
    assert_eq!(BOUNDS.len(), 14);
    for (dtype, expected_int, expected_float) in BOUNDS {
        assert_eq!(dtype.int_info(), *expected_int, "int bounds for {}", dtype);
        let actual_float = dtype.float_info();
        match (actual_float, *expected_float) {
            (Some(actual), Some(expected)) => {
                assert_eq!(actual, expected, "float bounds for {}", dtype);
                for (a, e) in [
                    (actual.min, expected.min),
                    (actual.max, expected.max),
                    (actual.eps, expected.eps),
                    (actual.epsneg, expected.epsneg),
                    (actual.tiny, expected.tiny),
                    (actual.smallest_normal, expected.smallest_normal),
                    (actual.smallest_subnormal, expected.smallest_subnormal),
                    (actual.resolution, expected.resolution),
                ] {
                    assert_eq!(a.to_bits(), e.to_bits(), "float bits for {}", dtype);
                }
            }
            (None, None) => {}
            _ => panic!("float bounds presence mismatch for {}", dtype),
        }
    }
}

#[test]
fn integer_bounds_specifics() {
    assert_eq!(DType::Int64.int_info().unwrap().min, i64::MIN as i128);
    assert_eq!(DType::Int64.int_info().unwrap().max, i64::MAX as i128);
    assert_eq!(DType::UInt64.int_info().unwrap().min, 0);
    assert_eq!(DType::UInt64.int_info().unwrap().max, u64::MAX as i128);
    assert_eq!(DType::Bool.int_info().unwrap().bits, 1);
    assert!(DType::Int8.is_signed_int());
    assert!(DType::UInt8.is_unsigned_int());
    assert!(!DType::Bool.is_integer());
    assert_eq!(DType::Float64.float_info().unwrap().precision, 15);
    assert_eq!(DType::Complex128.float_info(), DType::Float64.float_info());
    assert_eq!(DType::Complex64.float_info(), DType::Float32.float_info());
}

#[test]
fn float16_round_trips_all_bits_through_f32() {
    for bits in 0..=u16::MAX {
        let half = Float16::from_bits(bits);
        let via_f32 = Float16::from_f32(half.to_f32());
        assert_eq!(via_f32.to_bits(), bits, "roundtrip failed for 0x{bits:04x}");
    }
}

#[test]
fn float16_special_values_and_rounding() {
    assert_eq!(Float16::ZERO.to_bits(), 0x0000);
    assert_eq!(Float16::ONE.to_bits(), 0x3c00);
    assert_eq!(Float16::MAX.to_f32(), 65504.0);
    assert_eq!(Float16::MIN_POSITIVE.to_f32(), 2.0f32.powi(-14));
    assert!(Float16::NAN.is_nan());
    assert!(Float16::INFINITY.is_infinite());
    assert!(Float16::NEG_INFINITY.is_infinite());
    assert!(!Float16::INFINITY.is_sign_negative());
    assert!(Float16::NEG_INFINITY.is_sign_negative());
    assert!(Float16::ZERO.is_finite());
    assert!(Float16::ZERO.is_zero());
    let neg_zero = Float16::from_f32(-0.0);
    assert!(neg_zero.is_sign_negative());
    assert!(neg_zero.is_zero());
    assert_eq!(neg_zero, Float16::ZERO);

    // Overflow boundary: 65519 rounds down to max finite, 65520 ties to even
    // (infinity), values above become infinity.
    assert_eq!(Float16::from_f32(65519.0).to_f32(), 65504.0);
    assert_eq!(Float16::from_f32(65520.0).to_bits(), 0x7c00);
    assert_eq!(Float16::from_f64(65520.0).to_bits(), 0x7c00);
    assert_eq!(Float16::from_f64(1e300).to_bits(), 0x7c00);
    assert_eq!(Float16::from_f64(-1e300).to_bits(), 0xfc00);

    // Smallest subnormal 2^-24 and half-way tie 2^-25 -> zero (ties to even).
    let min_sub = Float16::from_f64(2.0f64.powi(-24));
    assert_eq!(min_sub.to_bits(), 0x0001);
    assert_eq!(min_sub.to_f64(), 2.0f64.powi(-24));
    assert_eq!(Float16::from_f64(2.0f64.powi(-25)).to_bits(), 0x0000);
    let above_tie = 2.0f64.powi(-25) * 1.5;
    assert_eq!(Float16::from_f64(above_tie).to_bits(), 0x0001);
    // Largest subnormal rounds up to smallest normal.
    let near_normal = Float16::from_f64(2.0f64.powi(-14) * (1.0 - 2.0f64.powi(-11)));
    assert_eq!(near_normal.to_bits(), 0x0400);

    // 1.5, 2, -2.5, 0.1-like values.
    assert_eq!(Float16::from_f32(1.5).to_bits(), 0x3e00);
    assert_eq!(Float16::from_f64(1.5).to_f64(), 1.5);
    assert_eq!(
        Float16::from_f64(0.1).to_bits(),
        Float16::from_f32(0.1f32).to_bits()
    );
}

#[test]
fn float16_nan_infinity_preserve_category_and_sign() {
    let nan = Float16::from_f32(f32::NAN);
    assert!(nan.is_nan());
    assert!(!nan.is_finite());
    let p_inf = Float16::from_f64(f64::INFINITY);
    assert_eq!(p_inf.to_bits(), 0x7c00);
    assert_eq!(p_inf.to_f32(), f32::INFINITY);
    let n_inf = Float16::from_f64(f64::NEG_INFINITY);
    assert_eq!(n_inf.to_bits(), 0xfc00);
    assert_eq!(n_inf.to_f32(), f32::NEG_INFINITY);
    assert!(!Float16::INFINITY.is_nan());
    assert!(!Float16::NAN.is_infinite());
    // PartialOrd/PartialEq follow IEEE semantics: NaN != NaN.
    assert_ne!(nan, nan);
    assert!(Float16::ONE < Float16::MAX);
    assert!(Float16::MAX > Float16::ZERO);
    assert_eq!(
        Float16::ONE.partial_cmp(&Float16::ONE),
        Some(core::cmp::Ordering::Equal)
    );
}

#[test]
fn complex_arithmetic_and_truthiness() {
    let a = Complex128::new(1.0, 2.0);
    let b = Complex128::new(3.0, -4.0);
    assert_eq!(a + b, Complex128::new(4.0, -2.0));
    assert_eq!(a - b, Complex128::new(-2.0, 6.0));
    assert_eq!(a * b, Complex128::new(11.0, 2.0));
    assert_eq!(-a, Complex128::new(-1.0, -2.0));
    assert_eq!(a.conj(), Complex128::new(1.0, -2.0));
    assert_eq!(Complex64::new(3.0, 4.0).norm_sq(), 25.0);
    assert!(!Complex128::new(0.0, 0.0).is_truthy());
    assert!(Complex128::new(0.0, f64::NAN).is_truthy());
    assert!(Complex128::new(f64::NAN, 0.0).is_nan());
    assert!(Complex128::new(f64::INFINITY, 0.0).is_infinite());
    assert_eq!(Complex::from_real(2.0f32), Complex64::new(2.0, 0.0));
    assert_eq!(a.map(|v| v * 2.0), Complex128::new(2.0, 4.0));
}

#[test]
fn element_and_numpy_scalar_traits() {
    assert_eq!(<bool as Element>::DTYPE, DType::Bool);
    assert_eq!(<i8 as Element>::DTYPE, DType::Int8);
    assert_eq!(<i16 as Element>::DTYPE, DType::Int16);
    assert_eq!(<i32 as Element>::DTYPE, DType::Int32);
    assert_eq!(<i64 as Element>::DTYPE, DType::Int64);
    assert_eq!(<u8 as Element>::DTYPE, DType::UInt8);
    assert_eq!(<u16 as Element>::DTYPE, DType::UInt16);
    assert_eq!(<u32 as Element>::DTYPE, DType::UInt32);
    assert_eq!(<u64 as Element>::DTYPE, DType::UInt64);
    assert_eq!(<Float16 as Element>::DTYPE, DType::Float16);
    assert_eq!(<f32 as Element>::DTYPE, DType::Float32);
    assert_eq!(<f64 as Element>::DTYPE, DType::Float64);
    assert_eq!(<Complex64 as Element>::DTYPE, DType::Complex64);
    assert_eq!(<Complex128 as Element>::DTYPE, DType::Complex128);

    assert_eq!(true.to_scalar(), Scalar::Bool(true));
    assert_eq!((-7i8).to_scalar(), Scalar::Int8(-7));
    assert_eq!(
        300i64,
        i64::from_scalar(Scalar::Int16(300)).unwrap_or_else(|_| panic!())
    );
    assert_eq!(
        Scalar::cast(Scalar::UInt8(255), DType::Int8).value,
        Scalar::Int8(-1)
    );
    assert_eq!(
        Scalar::cast(Scalar::Int8(-1), DType::UInt64).value,
        Scalar::UInt64(u64::MAX)
    );
    assert_eq!(
        Scalar::cast(Scalar::Bool(true), DType::Complex64).value,
        Scalar::Complex64(Complex64::new(1.0, 0.0))
    );
    assert_eq!(
        <f32 as NumPyScalar>::from_scalar(Scalar::Float64(1.5)).unwrap(),
        1.5f32
    );
}

#[test]
fn facade_like_reexports_work() {
    // Sanity-check the core API surface used by the facade crate.
    assert_eq!(promote(DType::Int8, DType::UInt8), DType::Int16);
    assert_eq!(
        promote3(DType::Int8, DType::UInt8, DType::Float16),
        DType::Float16
    );
    assert_eq!(
        result_type(&[DType::Int8, DType::UInt8, DType::Float16]),
        Some(DType::Float16)
    );
    assert!(can_cast(DType::Int16, DType::Int8, CastMode::SameKind));
    assert_eq!(
        cast_scalar(Scalar::Float64(f64::NAN), DType::Int8),
        numrust_core::CastResult {
            value: Scalar::Int8(0),
            warnings: CastWarnings::INVALID_VALUE
        }
    );
    assert_eq!(
        result_type_scalar(DType::Bool, WeakScalar::Int(1)),
        DType::Int64
    );
    assert_eq!(promote(DType::Float32, DType::Bool), DType::Float32);
    assert_eq!(core::mem::size_of::<Float16>(), 2);
}
