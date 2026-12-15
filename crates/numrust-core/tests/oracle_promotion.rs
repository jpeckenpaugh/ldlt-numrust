mod data;

use data::promotion::{
    ARRAY_PY_SCALAR_ERR, ARRAY_PY_SCALAR_OK, MIN_SCALAR_TYPE, PAIRS, TRIPLES, WEAK_BINARY_ERRORS,
    WEAK_SCALAR_RESULT,
};
use numrust_core::{
    check_weak_scalar_fits, min_scalar_type, min_scalar_type_float, min_scalar_type_int,
    min_scalar_type_uint, promote, promote3, resolve_binary_weak_dtype, result_type,
    result_type_scalar, result_type_scalar_kind, DType, ErrorKind, WeakScalar,
};

const D: [DType; 14] = DType::ALL;

#[test]
fn all_196_binary_pairs_match_oracle() {
    assert_eq!(PAIRS.len(), 196);
    for &(a, b, expected) in PAIRS {
        assert_eq!(promote(a, b), expected, "promote({a}, {b})");
        assert_eq!(
            result_type(&[a, b]),
            Some(expected),
            "result_type({a}, {b})"
        );
        assert_eq!(promote(b, a), expected, "symmetry ({a}, {b})");
    }
    let mut count = 0usize;
    for a in D {
        for b in D {
            let expected = PAIRS
                .iter()
                .find(|&&(x, y, _)| x == a && y == b)
                .map(|&(_, _, r)| r)
                .unwrap();
            assert_eq!(promote(a, b), expected);
            count += 1;
        }
    }
    assert_eq!(count, 196);
}

#[test]
fn all_2744_triples_match_oracle_when_resolved_together() {
    assert_eq!(TRIPLES.len(), 2744);
    for &(a, b, c, expected) in TRIPLES {
        assert_eq!(promote3(a, b, c), expected, "promote3({a}, {b}, {c})");
        assert_eq!(
            result_type(&[a, b, c]),
            Some(expected),
            "result_type([{a}, {b}, {c}])"
        );
        // NumPy resolves all three strong dtypes together, independent of
        // argument order.
        assert_eq!(result_type(&[c, b, a]), Some(expected));
        assert_eq!(result_type(&[b, a, c]), Some(expected));
        assert_eq!(result_type(&[a, c, b]), Some(expected));
        assert_eq!(result_type(&[b, c, a]), Some(expected));
        assert_eq!(result_type(&[c, a, b]), Some(expected));
    }
}

#[test]
fn numpy_triple_promotion_is_not_associative() {
    // Ground truth from NumPy 2.5.5: int8+uint8 -> int16 and
    // int16+float16 -> float32, but result_type(int8, uint8, float16) is
    // float16 because each integer input is checked individually against the
    // float target.
    assert_eq!(promote(DType::Int8, DType::UInt8), DType::Int16);
    assert_eq!(promote(DType::Int16, DType::Float16), DType::Float32);
    assert_eq!(
        result_type(&[DType::Int8, DType::UInt8, DType::Float16]),
        Some(DType::Float16)
    );

    let mut left_mismatches = 0usize;
    let mut right_mismatches = 0usize;
    for &(a, b, c, expected) in TRIPLES {
        let left = promote(promote(a, b), c);
        let right = promote(a, promote(b, c));
        if left != expected {
            left_mismatches += 1;
        }
        if right != expected {
            right_mismatches += 1;
        }
    }
    // 14 left-fold and 14 right-fold mismatches in the NumPy 2.5.5 oracle.
    assert_eq!(left_mismatches, 14);
    assert_eq!(right_mismatches, 14);
}

#[test]
fn result_type_handles_arities_and_empty() {
    assert_eq!(result_type(&[]), None);
    assert_eq!(result_type(&[DType::Bool]), Some(DType::Bool));
    assert_eq!(result_type(&[DType::Int8]), Some(DType::Int8));
    assert_eq!(
        result_type(&[DType::Int8, DType::UInt8, DType::Float16, DType::Complex64]),
        Some(DType::Complex64)
    );
    assert_eq!(
        result_type(&[DType::Int32, DType::Float32, DType::Complex64]),
        Some(DType::Complex128)
    );
    assert_eq!(
        result_type(&[DType::Bool, DType::Bool, DType::Bool]),
        Some(DType::Bool)
    );
    assert_eq!(
        result_type(&[DType::Int8, DType::UInt8, DType::Int16]),
        Some(DType::Int16)
    );
}

#[test]
fn all_252_weak_scalar_result_type_records_match_oracle() {
    assert_eq!(WEAK_SCALAR_RESULT.len(), 252);
    for &(dtype, scalar, expected) in WEAK_SCALAR_RESULT {
        assert_eq!(
            result_type_scalar(dtype, scalar),
            expected,
            "result_type_scalar({dtype}, {scalar:?})"
        );
        assert_eq!(
            result_type_scalar_kind(dtype, scalar.kind()),
            expected,
            "result_type_scalar_kind({dtype}, {:?})",
            scalar.kind()
        );
    }
}

#[test]
fn all_96_array_python_scalar_add_dtypes_and_errors() {
    assert_eq!(ARRAY_PY_SCALAR_OK.len() + ARRAY_PY_SCALAR_ERR.len(), 96);
    for &(dtype, scalar, expected) in ARRAY_PY_SCALAR_OK {
        assert_eq!(
            resolve_binary_weak_dtype(dtype, scalar),
            Ok(expected),
            "resolve_binary_weak_dtype({dtype}, {scalar:?})"
        );
        assert_eq!(result_type_scalar(dtype, scalar), expected);
    }
    for &(dtype, scalar, message) in ARRAY_PY_SCALAR_ERR {
        let err = resolve_binary_weak_dtype(dtype, scalar)
            .expect_err("out-of-range weak scalar must fail resolution");
        assert_eq!(err.kind(), ErrorKind::Overflow);
        assert_eq!(err.to_string(), message);
    }
}

#[test]
fn scalar_expression_weak_scalar_overflow_errors() {
    assert!(WEAK_BINARY_ERRORS.len() >= 5);
    for &(dtype, scalar, message) in WEAK_BINARY_ERRORS {
        let err = resolve_binary_weak_dtype(dtype, scalar)
            .expect_err("out-of-range Python scalar should raise overflow");
        assert_eq!(err.kind(), ErrorKind::Overflow);
        assert_eq!(err.to_string(), message);
    }
    // In-range checks pass, including Python int with float16/float32/float64.
    assert_eq!(
        resolve_binary_weak_dtype(DType::Int8, WeakScalar::Int(127)),
        Ok(DType::Int8)
    );
    assert_eq!(
        resolve_binary_weak_dtype(DType::Int8, WeakScalar::Int(128)),
        Err(numrust_core::ConvertError::IntOutOfRange {
            value: 128,
            dtype: DType::Int8
        })
    );
    assert_eq!(
        resolve_binary_weak_dtype(DType::UInt8, WeakScalar::Int(-1)),
        Err(numrust_core::ConvertError::IntOutOfRange {
            value: -1,
            dtype: DType::UInt8
        })
    );
    assert_eq!(
        resolve_binary_weak_dtype(DType::Float16, WeakScalar::Float(1.5)),
        Ok(DType::Float16)
    );
    assert_eq!(
        resolve_binary_weak_dtype(DType::Float32, WeakScalar::Int(1_000)),
        Ok(DType::Float32)
    );
    assert_eq!(
        check_weak_scalar_fits(DType::Int8, WeakScalar::Int(127)),
        Ok(())
    );
    assert!(check_weak_scalar_fits(DType::Int8, WeakScalar::Int(128)).is_err());
    assert_eq!(
        check_weak_scalar_fits(DType::Float16, WeakScalar::Int(1_000_000)),
        Ok(())
    );
}

#[test]
fn all_23_min_scalar_type_records_match_oracle() {
    assert_eq!(MIN_SCALAR_TYPE.len(), 23);
    for &(scalar, expected) in MIN_SCALAR_TYPE {
        assert_eq!(
            min_scalar_type(scalar),
            expected,
            "min_scalar_type({scalar:?})"
        );
        match scalar {
            WeakScalar::Bool(_) => assert_eq!(expected, DType::Bool),
            WeakScalar::Int(value) => {
                assert_eq!(min_scalar_type_int(value), expected);
                if value >= 0 && value <= u64::MAX as i128 {
                    assert_eq!(min_scalar_type_uint(value as u128), expected);
                }
            }
            WeakScalar::Float(value) => {
                assert_eq!(min_scalar_type_float(value), expected);
            }
            WeakScalar::Complex(_) => {}
        }
    }
    // Boundary / out-of-supported-dtype fallbacks are deterministic.
    assert_eq!(min_scalar_type_int(u8::MAX as i128), DType::UInt8);
    assert_eq!(min_scalar_type_int(u8::MAX as i128 + 1), DType::UInt16);
    assert_eq!(min_scalar_type_int(i64::MIN as i128), DType::Int64);
    assert_eq!(min_scalar_type_int(i64::MIN as i128 - 1), DType::Float64);
    assert_eq!(min_scalar_type_int(u64::MAX as i128), DType::UInt64);
    assert_eq!(min_scalar_type_int(u64::MAX as i128 + 1), DType::Float64);
    assert_eq!(min_scalar_type_uint(u64::MAX as u128), DType::UInt64);
    assert_eq!(min_scalar_type_uint(u64::MAX as u128 + 1), DType::Float64);
    assert_eq!(min_scalar_type_float(f64::NAN), DType::Float16);
    assert_eq!(min_scalar_type_float(f64::INFINITY), DType::Float16);
    assert_eq!(min_scalar_type_float(1.5), DType::Float16);
    assert_eq!(min_scalar_type_float(0.1), DType::Float64);
    assert_eq!(min_scalar_type_float(1e300), DType::Float64);
    assert_eq!(
        min_scalar_type(WeakScalar::Complex(numrust_core::Complex::new(1.0, 2.0))),
        DType::Complex64
    );
}
