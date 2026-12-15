//! Hardcoded NumPy 2.5.5 oracle vectors from
//! `tools/numpy_oracle/vectors/array_semantics.json` (generated offline; no
//! Python is needed at test time).
//!
//! Covers all 357 ufunc value/error records, all 547 reduction records, all
//! 41 sort records, all 10 unique records, and all 12 concatenate/stack
//! records.

#![allow(clippy::too_many_arguments)]

use numrust_array::{ArrayView, ArrayViewMut, Shape};
use numrust_core::{NumPyScalar, Scalar};
use numrust_ufunc::*;

fn scalar_matches(actual: Scalar, expected: Scalar) -> bool {
    if actual.dtype() != expected.dtype() {
        return false;
    }
    match (actual, expected) {
        (Scalar::Float16(a), Scalar::Float16(b)) => {
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
        }
        (Scalar::Float32(a), Scalar::Float32(b)) => {
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
        }
        (Scalar::Float64(a), Scalar::Float64(b)) => {
            a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
        }
        (Scalar::Complex64(a), Scalar::Complex64(b)) => {
            (a.re.to_bits() == b.re.to_bits() || (a.re.is_nan() && b.re.is_nan()))
                && (a.im.to_bits() == b.im.to_bits() || (a.im.is_nan() && b.im.is_nan()))
        }
        (Scalar::Complex128(a), Scalar::Complex128(b)) => {
            (a.re.to_bits() == b.re.to_bits() || (a.re.is_nan() && b.re.is_nan()))
                && (a.im.to_bits() == b.im.to_bits() || (a.im.is_nan() && b.im.is_nan()))
        }
        (a, b) => a == b,
    }
}

fn check_output<O: NumPyScalar>(
    res: Result<Shape, UfuncError>,
    expected_shape: &[usize],
    out: &[O],
    expected: &[Scalar],
) {
    let shape = res.expect("unexpected error");
    assert_eq!(shape.as_slice(), expected_shape);
    assert_eq!(out.len(), expected.len());
    for (i, (actual, want)) in out.iter().zip(expected.iter()).enumerate() {
        let actual = actual.to_scalar();
        assert!(
            scalar_matches(actual, *want),
            "index {i}: actual {:?} expected {:?}",
            actual,
            want
        );
    }
}

fn check_error<T: core::fmt::Debug>(
    res: Result<T, UfuncError>,
    expected_type: &str,
    expected_message: &str,
) {
    let err = res.expect_err("expected an error");
    assert_eq!(err.exception_type(), expected_type, "error was: {err}");
    assert_eq!(err.to_string(), expected_message);
}

#[test]
fn oracle_ufunc_cases() {
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = add::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = subtract::<bool, bool, bool>(in0, in1, out_view);
        check_error::<Shape>(res, "TypeError", "numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, the `^` operator, or the logical_xor function instead.");
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = multiply::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = true_divide::<bool, bool, f64>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = floor_divide::<bool, bool, i8>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Int8(0i8),
                Scalar::Int8(0i8),
                Scalar::Int8(0i8),
                Scalar::Int8(1i8),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = remainder::<bool, bool, i8>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Int8(0i8),
                Scalar::Int8(0i8),
                Scalar::Int8(0i8),
                Scalar::Int8(0i8),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = power::<bool, bool, i8>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Int8(1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(1i8),
                Scalar::Int8(1i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(-3i8),
                Scalar::Int8(1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(2i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(5i8),
                Scalar::Int8(4i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(-7i8),
                Scalar::Int8(-5i8),
                Scalar::Int8(-2i8),
                Scalar::Int8(-2i8),
                Scalar::Int8(3i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(2i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(-10i8),
                Scalar::Int8(-6i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(-2i8),
                Scalar::Int8(6i8),
                Scalar::Int8(3i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<i8, i8, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc004000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe5555555555555)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(-3i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(3i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(1i8),
                Scalar::Int8(1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(0i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(2i8),
                Scalar::Int8(0i8),
            ],
        );
    }
    {
        let in0_data = vec![-2i8, -1i8, 0i8, 1i8, 2i8, 3i8, -1i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i8, 1i8, 2i8, 3i8, 2i8, 2i8, 3i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(1i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(1i8),
                Scalar::Int8(4i8),
                Scalar::Int8(9i8),
                Scalar::Int8(-1i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(-3i16),
                Scalar::Int16(1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(2i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(5i16),
                Scalar::Int16(4i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(-7i16),
                Scalar::Int16(-5i16),
                Scalar::Int16(-2i16),
                Scalar::Int16(-2i16),
                Scalar::Int16(3i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(2i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(-10i16),
                Scalar::Int16(-6i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(-2i16),
                Scalar::Int16(6i16),
                Scalar::Int16(3i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<i16, i16, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc004000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe5555555555555)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(-3i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(3i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(1i16),
                Scalar::Int16(1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(0i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(2i16),
                Scalar::Int16(0i16),
            ],
        );
    }
    {
        let in0_data = vec![-2i16, -1i16, 0i16, 1i16, 2i16, 3i16, -1i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i16, 1i16, 2i16, 3i16, 2i16, 2i16, 3i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(1i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(1i16),
                Scalar::Int16(4i16),
                Scalar::Int16(9i16),
                Scalar::Int16(-1i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(-3i32),
                Scalar::Int32(1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(2i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(5i32),
                Scalar::Int32(4i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(-7i32),
                Scalar::Int32(-5i32),
                Scalar::Int32(-2i32),
                Scalar::Int32(-2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(2i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(-10i32),
                Scalar::Int32(-6i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(-2i32),
                Scalar::Int32(6i32),
                Scalar::Int32(3i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<i32, i32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc004000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe5555555555555)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(-3i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(3i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(1i32),
                Scalar::Int32(1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(0i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(0i32),
            ],
        );
    }
    {
        let in0_data = vec![-2i32, -1i32, 0i32, 1i32, 2i32, 3i32, -1i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i32, 1i32, 2i32, 3i32, 2i32, 2i32, 3i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(1i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(4i32),
                Scalar::Int32(9i32),
                Scalar::Int32(-1i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(-3i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(5i64),
                Scalar::Int64(4i64),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(-7i64),
                Scalar::Int64(-5i64),
                Scalar::Int64(-2i64),
                Scalar::Int64(-2i64),
                Scalar::Int64(3i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(2i64),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(-10i64),
                Scalar::Int64(-6i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(-2i64),
                Scalar::Int64(6i64),
                Scalar::Int64(3i64),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<i64, i64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc004000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe5555555555555)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(-3i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(3i64),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
            ],
        );
    }
    {
        let in0_data = vec![-2i64, -1i64, 0i64, 1i64, 2i64, 3i64, -1i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i64, 1i64, 2i64, 3i64, 2i64, 2i64, 3i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(1i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(4i64),
                Scalar::Int64(9i64),
                Scalar::Int64(-1i64),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(1u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(5u8),
                Scalar::UInt8(4u8),
                Scalar::UInt8(7u8),
                Scalar::UInt8(11u8),
                Scalar::UInt8(2u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(255u8),
                Scalar::UInt8(255u8),
                Scalar::UInt8(255u8),
                Scalar::UInt8(2u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(0u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(0u8),
                Scalar::UInt8(2u8),
                Scalar::UInt8(6u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(10u8),
                Scalar::UInt8(28u8),
                Scalar::UInt8(1u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<u8, u8, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x3ffc000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(0u8),
                Scalar::UInt8(0u8),
                Scalar::UInt8(0u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(2u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(1u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(0u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(2u8),
                Scalar::UInt8(0u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(0u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 1u8, 2u8, 3u8, 1u8, 2u8, 0u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(1u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(4u8),
                Scalar::UInt8(27u8),
                Scalar::UInt8(5u8),
                Scalar::UInt8(49u8),
                Scalar::UInt8(1u8),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(1u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(5u16),
                Scalar::UInt16(4u16),
                Scalar::UInt16(7u16),
                Scalar::UInt16(11u16),
                Scalar::UInt16(2u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(65535u16),
                Scalar::UInt16(65535u16),
                Scalar::UInt16(65535u16),
                Scalar::UInt16(2u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(0u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(0u16),
                Scalar::UInt16(2u16),
                Scalar::UInt16(6u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(10u16),
                Scalar::UInt16(28u16),
                Scalar::UInt16(1u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<u16, u16, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x3ffc000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(0u16),
                Scalar::UInt16(0u16),
                Scalar::UInt16(0u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(2u16),
                Scalar::UInt16(1u16),
                Scalar::UInt16(1u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(0u16),
                Scalar::UInt16(1u16),
                Scalar::UInt16(2u16),
                Scalar::UInt16(0u16),
                Scalar::UInt16(1u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(0u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 1u16, 2u16, 3u16, 1u16, 2u16, 0u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(1u16),
                Scalar::UInt16(1u16),
                Scalar::UInt16(4u16),
                Scalar::UInt16(27u16),
                Scalar::UInt16(5u16),
                Scalar::UInt16(49u16),
                Scalar::UInt16(1u16),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(1u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(5u32),
                Scalar::UInt32(4u32),
                Scalar::UInt32(7u32),
                Scalar::UInt32(11u32),
                Scalar::UInt32(2u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(4294967295u32),
                Scalar::UInt32(4294967295u32),
                Scalar::UInt32(4294967295u32),
                Scalar::UInt32(2u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(0u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(0u32),
                Scalar::UInt32(2u32),
                Scalar::UInt32(6u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(10u32),
                Scalar::UInt32(28u32),
                Scalar::UInt32(1u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<u32, u32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x3ffc000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(0u32),
                Scalar::UInt32(0u32),
                Scalar::UInt32(0u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(2u32),
                Scalar::UInt32(1u32),
                Scalar::UInt32(1u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(0u32),
                Scalar::UInt32(1u32),
                Scalar::UInt32(2u32),
                Scalar::UInt32(0u32),
                Scalar::UInt32(1u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(0u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 1u32, 2u32, 3u32, 1u32, 2u32, 0u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(1u32),
                Scalar::UInt32(1u32),
                Scalar::UInt32(4u32),
                Scalar::UInt32(27u32),
                Scalar::UInt32(5u32),
                Scalar::UInt32(49u32),
                Scalar::UInt32(1u32),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(1u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(5u64),
                Scalar::UInt64(4u64),
                Scalar::UInt64(7u64),
                Scalar::UInt64(11u64),
                Scalar::UInt64(2u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(18446744073709551615u64),
                Scalar::UInt64(18446744073709551615u64),
                Scalar::UInt64(18446744073709551615u64),
                Scalar::UInt64(2u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(0u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(0u64),
                Scalar::UInt64(2u64),
                Scalar::UInt64(6u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(10u64),
                Scalar::UInt64(28u64),
                Scalar::UInt64(1u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<u64, u64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x3ffc000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(0u64),
                Scalar::UInt64(0u64),
                Scalar::UInt64(0u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(2u64),
                Scalar::UInt64(1u64),
                Scalar::UInt64(1u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(0u64),
                Scalar::UInt64(1u64),
                Scalar::UInt64(2u64),
                Scalar::UInt64(0u64),
                Scalar::UInt64(1u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(0u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 1u64, 2u64, 3u64, 1u64, 2u64, 0u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(1u64),
                Scalar::UInt64(1u64),
                Scalar::UInt64(4u64),
                Scalar::UInt64(27u64),
                Scalar::UInt64(5u64),
                Scalar::UInt64(49u64),
                Scalar::UInt64(1u64),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x3f800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0xbf000000)),
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
                Scalar::Float32(f32::from_bits(0x40b00000)),
                Scalar::Float32(f32::from_bits(0x40a00000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x3f800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0xc0900000)),
                Scalar::Float32(f32::from_bits(0xc0800000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
                Scalar::Float32(f32::from_bits(0xc0000000)),
                Scalar::Float32(f32::from_bits(0x40400000)),
                Scalar::Float32(f32::from_bits(0xbf000000)),
                Scalar::Float32(f32::from_bits(0xc0400000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x3f800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0xc0a00000)),
                Scalar::Float32(f32::from_bits(0xc0400000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0xc0000000)),
                Scalar::Float32(f32::from_bits(0x40f00000)),
                Scalar::Float32(f32::from_bits(0x40800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x3f800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0xbfa00000)),
                Scalar::Float32(f32::from_bits(0xbeaaaaab)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0xbf000000)),
                Scalar::Float32(f32::from_bits(0x3f555555)),
                Scalar::Float32(f32::from_bits(0x3e800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x3f800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0xc0000000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x3f800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x3fc00000)),
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
                Scalar::Float32(f32::from_bits(0x40200000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0000000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x40800000)),
                Scalar::Float32(f32::from_bits(0x41100000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xbfe0000000000000)),
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x4016000000000000)),
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc012000000000000)),
                Scalar::Float64(f64::from_bits(0xc010000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe0000000000000)),
                Scalar::Float64(f64::from_bits(0xc008000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc014000000000000)),
                Scalar::Float64(f64::from_bits(0xc008000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0x401e000000000000)),
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xbff4000000000000)),
                Scalar::Float64(f64::from_bits(0xbfd5555555555555)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xbfe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3feaaaaaaaaaaaab)),
                Scalar::Float64(f64::from_bits(0x3fd0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4022000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = equal::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = not_equal::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = less::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = less_equal::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = greater::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = greater_equal::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i8, 0i8, 0i8, 1i8, 3i8, 2i8, 2i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i8, 0i8, 0i8, 1i8, 3i8, 2i8, 2i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i8, 0i8, 0i8, 1i8, 3i8, 2i8, 2i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i8, 0i8, 0i8, 1i8, 3i8, 2i8, 2i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i8, 0i8, 0i8, 1i8, 3i8, 2i8, 2i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i8, 0i8, 0i8, 1i8, 3i8, 2i8, 2i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i16, 0i16, 0i16, 1i16, 3i16, 2i16, 2i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i16, 0i16, 0i16, 1i16, 3i16, 2i16, 2i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i16, 0i16, 0i16, 1i16, 3i16, 2i16, 2i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i16, 0i16, 0i16, 1i16, 3i16, 2i16, 2i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i16, 0i16, 0i16, 1i16, 3i16, 2i16, 2i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i16, 0i16, 0i16, 1i16, 3i16, 2i16, 2i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i32, 0i32, 0i32, 1i32, 3i32, 2i32, 2i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i32, 0i32, 0i32, 1i32, 3i32, 2i32, 2i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i32, 0i32, 0i32, 1i32, 3i32, 2i32, 2i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i32, 0i32, 0i32, 1i32, 3i32, 2i32, 2i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i32, 0i32, 0i32, 1i32, 3i32, 2i32, 2i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i32, 0i32, 0i32, 1i32, 3i32, 2i32, 2i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i64, 0i64, 0i64, 1i64, 3i64, 2i64, 2i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i64, 0i64, 0i64, 1i64, 3i64, 2i64, 2i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i64, 0i64, 0i64, 1i64, 3i64, 2i64, 2i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i64, 0i64, 0i64, 1i64, 3i64, 2i64, 2i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i64, 0i64, 0i64, 1i64, 3i64, 2i64, 2i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![-5i64, 0i64, 0i64, 1i64, 3i64, 2i64, 2i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 2u8, 1u8, 3u8, 2u8, 5u8, 6u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 2u8, 1u8, 3u8, 2u8, 5u8, 6u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 2u8, 1u8, 3u8, 2u8, 5u8, 6u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 2u8, 1u8, 3u8, 2u8, 5u8, 6u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 2u8, 1u8, 3u8, 2u8, 5u8, 6u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 2u8, 1u8, 3u8, 2u8, 5u8, 6u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 2u16, 1u16, 3u16, 2u16, 5u16, 6u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 2u16, 1u16, 3u16, 2u16, 5u16, 6u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 2u16, 1u16, 3u16, 2u16, 5u16, 6u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 2u16, 1u16, 3u16, 2u16, 5u16, 6u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 2u16, 1u16, 3u16, 2u16, 5u16, 6u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 2u16, 1u16, 3u16, 2u16, 5u16, 6u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 2u32, 1u32, 3u32, 2u32, 5u32, 6u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 2u32, 1u32, 3u32, 2u32, 5u32, 6u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 2u32, 1u32, 3u32, 2u32, 5u32, 6u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 2u32, 1u32, 3u32, 2u32, 5u32, 6u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 2u32, 1u32, 3u32, 2u32, 5u32, 6u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 2u32, 1u32, 3u32, 2u32, 5u32, 6u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 2u64, 1u64, 3u64, 2u64, 5u64, 6u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 2u64, 1u64, 3u64, 2u64, 5u64, 6u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 2u64, 1u64, 3u64, 2u64, 5u64, 6u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 2u64, 1u64, 3u64, 2u64, 5u64, 6u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 2u64, 1u64, 3u64, 2u64, 5u64, 6u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 2u64, 1u64, 3u64, 2u64, 5u64, 6u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x3f800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = equal::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = not_equal::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = less_equal::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = greater_equal::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = bitwise_and::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = bitwise_or::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = bitwise_xor::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(2i8),
                Scalar::Int8(2i8),
                Scalar::Int8(1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(0i8),
                Scalar::Int8(2i8),
                Scalar::Int8(1i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(-5i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(2i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(3i8),
                Scalar::Int8(3i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -2i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i8, 3i8, 1i8, 2i8, -2i8, 3i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int8(-7i8),
                Scalar::Int8(-3i8),
                Scalar::Int8(-2i8),
                Scalar::Int8(2i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(1i8),
                Scalar::Int8(2i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(2i16),
                Scalar::Int16(2i16),
                Scalar::Int16(1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(0i16),
                Scalar::Int16(2i16),
                Scalar::Int16(1i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(-5i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(2i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(3i16),
                Scalar::Int16(3i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -2i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i16, 3i16, 1i16, 2i16, -2i16, 3i16, 1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int16(-7i16),
                Scalar::Int16(-3i16),
                Scalar::Int16(-2i16),
                Scalar::Int16(2i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(1i16),
                Scalar::Int16(2i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(2i32),
                Scalar::Int32(2i32),
                Scalar::Int32(1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(0i32),
                Scalar::Int32(2i32),
                Scalar::Int32(1i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(-5i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(3i32),
                Scalar::Int32(3i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -2i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i32, 3i32, 1i32, 2i32, -2i32, 3i32, 1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int32(-7i32),
                Scalar::Int32(-3i32),
                Scalar::Int32(-2i32),
                Scalar::Int32(2i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
                Scalar::Int64(1i64),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(-5i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(3i64),
                Scalar::Int64(3i64),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -2i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![2i64, 3i64, 1i64, 2i64, -2i64, 3i64, 1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Int64(-7i64),
                Scalar::Int64(-3i64),
                Scalar::Int64(-2i64),
                Scalar::Int64(2i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(2i64),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(0u8),
                Scalar::UInt8(0u8),
                Scalar::UInt8(2u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(0u8),
                Scalar::UInt8(4u8),
                Scalar::UInt8(1u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(1u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(7u8),
                Scalar::UInt8(7u8),
                Scalar::UInt8(1u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u8, 2u8, 3u8, 1u8, 2u8, 4u8, 1u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt8(1u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(2u8),
                Scalar::UInt8(7u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(0u8),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(0u16),
                Scalar::UInt16(0u16),
                Scalar::UInt16(2u16),
                Scalar::UInt16(1u16),
                Scalar::UInt16(0u16),
                Scalar::UInt16(4u16),
                Scalar::UInt16(1u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(1u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(7u16),
                Scalar::UInt16(7u16),
                Scalar::UInt16(1u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u16, 2u16, 3u16, 1u16, 2u16, 4u16, 1u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt16(1u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(1u16),
                Scalar::UInt16(2u16),
                Scalar::UInt16(7u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(0u16),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(0u32),
                Scalar::UInt32(0u32),
                Scalar::UInt32(2u32),
                Scalar::UInt32(1u32),
                Scalar::UInt32(0u32),
                Scalar::UInt32(4u32),
                Scalar::UInt32(1u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(1u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(7u32),
                Scalar::UInt32(7u32),
                Scalar::UInt32(1u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32, 1u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u32, 2u32, 3u32, 1u32, 2u32, 4u32, 1u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt32(1u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(1u32),
                Scalar::UInt32(2u32),
                Scalar::UInt32(7u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(0u32),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_and::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(0u64),
                Scalar::UInt64(0u64),
                Scalar::UInt64(2u64),
                Scalar::UInt64(1u64),
                Scalar::UInt64(0u64),
                Scalar::UInt64(4u64),
                Scalar::UInt64(1u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_or::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(1u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(7u64),
                Scalar::UInt64(7u64),
                Scalar::UInt64(1u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64, 1u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![1u64, 2u64, 3u64, 1u64, 2u64, 4u64, 1u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = bitwise_xor::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::UInt64(1u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(1u64),
                Scalar::UInt64(2u64),
                Scalar::UInt64(7u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(0u64),
            ],
        );
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = bitwise_and::<f32, f32, f32>(in0, in1, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'bitwise_and' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = bitwise_or::<f32, f32, f32>(in0, in1, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'bitwise_or' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = bitwise_xor::<f32, f32, f32>(in0, in1, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'bitwise_xor' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = invert::<f32, f32>(in0, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'invert' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = bitwise_and::<f64, f64, f64>(in0, in1, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'bitwise_and' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = bitwise_or::<f64, f64, f64>(in0, in1, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'bitwise_or' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = bitwise_xor::<f64, f64, f64>(in0, in1, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'bitwise_xor' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = invert::<f64, f64>(in0, out_view);
        check_error::<Shape>(res, "TypeError", "ufunc 'invert' not supported for the input types, and the inputs could not be safely coerced to any supported types according to the casting rule ''safe''");
    }
    {
        let in0_data = vec![false, true];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = invert::<bool, bool>(in0, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Bool(true), Scalar::Bool(false)],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = invert::<i8, i8>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int8(4i8),
                Scalar::Int8(0i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(-2i8),
                Scalar::Int8(-3i8),
                Scalar::Int8(-4i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = invert::<i16, i16>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int16(4i16),
                Scalar::Int16(0i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(-2i16),
                Scalar::Int16(-3i16),
                Scalar::Int16(-4i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = invert::<i32, i32>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int32(4i32),
                Scalar::Int32(0i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(-2i32),
                Scalar::Int32(-3i32),
                Scalar::Int32(-4i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = invert::<i64, i64>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int64(4i64),
                Scalar::Int64(0i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(-2i64),
                Scalar::Int64(-3i64),
                Scalar::Int64(-4i64),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        let in0 = ArrayView::from_slice(&in0_data, &[5usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 5];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[5usize]).unwrap();
        let res = invert::<u8, u8>(in0, out_view);
        check_output(
            res,
            &[5usize],
            &out_data,
            &[
                Scalar::UInt8(255u8),
                Scalar::UInt8(254u8),
                Scalar::UInt8(253u8),
                Scalar::UInt8(252u8),
                Scalar::UInt8(0u8),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 255u16];
        let in0 = ArrayView::from_slice(&in0_data, &[5usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 5];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[5usize]).unwrap();
        let res = invert::<u16, u16>(in0, out_view);
        check_output(
            res,
            &[5usize],
            &out_data,
            &[
                Scalar::UInt16(65535u16),
                Scalar::UInt16(65534u16),
                Scalar::UInt16(65533u16),
                Scalar::UInt16(65532u16),
                Scalar::UInt16(65280u16),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 255u32];
        let in0 = ArrayView::from_slice(&in0_data, &[5usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 5];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[5usize]).unwrap();
        let res = invert::<u32, u32>(in0, out_view);
        check_output(
            res,
            &[5usize],
            &out_data,
            &[
                Scalar::UInt32(4294967295u32),
                Scalar::UInt32(4294967294u32),
                Scalar::UInt32(4294967293u32),
                Scalar::UInt32(4294967292u32),
                Scalar::UInt32(4294967040u32),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 255u64];
        let in0 = ArrayView::from_slice(&in0_data, &[5usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 5];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[5usize]).unwrap();
        let res = invert::<u64, u64>(in0, out_view);
        check_output(
            res,
            &[5usize],
            &out_data,
            &[
                Scalar::UInt64(18446744073709551615u64),
                Scalar::UInt64(18446744073709551614u64),
                Scalar::UInt64(18446744073709551613u64),
                Scalar::UInt64(18446744073709551612u64),
                Scalar::UInt64(18446744073709551360u64),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_and::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, false, true, true];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let in1_data = vec![false, true, false, true];
        let in1 = ArrayView::from_slice(&in1_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_or::<bool, bool, bool>(in0, in1, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-1i8, 0i8, 1i8, 2i8, 0i8, 3i8, 0i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i8, 0i8, 1i8, 0i8, 2i8, 3i8, 4i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-1i8, 0i8, 1i8, 2i8, 0i8, 3i8, 0i8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i8, 0i8, 1i8, 0i8, 2i8, 3i8, 4i8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<i8, i8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-1i16, 0i16, 1i16, 2i16, 0i16, 3i16, 0i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i16, 0i16, 1i16, 0i16, 2i16, 3i16, 4i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-1i16, 0i16, 1i16, 2i16, 0i16, 3i16, 0i16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i16, 0i16, 1i16, 0i16, 2i16, 3i16, 4i16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<i16, i16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-1i32, 0i32, 1i32, 2i32, 0i32, 3i32, 0i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i32, 0i32, 1i32, 0i32, 2i32, 3i32, 4i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-1i32, 0i32, 1i32, 2i32, 0i32, 3i32, 0i32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i32, 0i32, 1i32, 0i32, 2i32, 3i32, 4i32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<i32, i32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![-1i64, 0i64, 1i64, 2i64, 0i64, 3i64, 0i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i64, 0i64, 1i64, 0i64, 2i64, 3i64, 4i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-1i64, 0i64, 1i64, 2i64, 0i64, 3i64, 0i64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0i64, 0i64, 1i64, 0i64, 2i64, 3i64, 4i64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<i64, i64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 0u8, 2u8, 0u8, 3u8, 0u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 0u8, 1u8, 0u8, 2u8, 3u8, 4u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 0u8, 2u8, 0u8, 3u8, 0u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u8, 0u8, 1u8, 0u8, 2u8, 3u8, 4u8];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<u8, u8, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u16, 0u16, 2u16, 0u16, 3u16, 0u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 0u16, 1u16, 0u16, 2u16, 3u16, 4u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u16, 0u16, 2u16, 0u16, 3u16, 0u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u16, 0u16, 1u16, 0u16, 2u16, 3u16, 4u16];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<u16, u16, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u32, 0u32, 2u32, 0u32, 3u32, 0u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 0u32, 1u32, 0u32, 2u32, 3u32, 4u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u32, 0u32, 2u32, 0u32, 3u32, 0u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u32, 0u32, 1u32, 0u32, 2u32, 3u32, 4u32];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<u32, u32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u64, 0u64, 2u64, 0u64, 3u64, 0u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 0u64, 1u64, 0u64, 2u64, 3u64, 4u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![1u64, 0u64, 2u64, 0u64, 3u64, 0u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![0u64, 0u64, 1u64, 0u64, 2u64, 3u64, 4u64];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<u64, u64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0x00000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x7fc00000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0x00000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x7fc00000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<f32, f32, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_and::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = logical_or::<f64, f64, bool>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ],
        );
    }
    {
        let in0_data = vec![false, true];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = logical_not::<bool, bool>(in0, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Bool(true), Scalar::Bool(false)],
        );
    }
    {
        let in0_data = vec![-1i8, 0i8, 1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<i8, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-1i16, 0i16, 1i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<i16, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-1i32, 0i32, 1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<i32, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![-1i64, 0i64, 1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<i64, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<u8, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<u16, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<u32, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = logical_not::<u64, bool>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[5usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 5];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[5usize]).unwrap();
        let res = logical_not::<f32, bool>(in0, out_view);
        check_output(
            res,
            &[5usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[5usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 5];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[5usize]).unwrap();
        let res = logical_not::<f64, bool>(in0, out_view);
        check_output(
            res,
            &[5usize],
            &out_data,
            &[
                Scalar::Bool(true),
                Scalar::Bool(true),
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ],
        );
    }
    {
        let in0_data = vec![false, true];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = negative::<bool, bool>(in0, out_view);
        check_error::<Shape>(res, "TypeError", "The numpy boolean negative, the `-` operator, is not supported, use the `~` operator or the logical_not function instead.");
    }
    {
        let in0_data = vec![false, true];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<bool> = vec![false; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = absolute::<bool, bool>(in0, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Bool(false), Scalar::Bool(true)],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<i8, i8>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int8(5i8),
                Scalar::Int8(1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(-1i8),
                Scalar::Int8(-2i8),
                Scalar::Int8(-3i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i8, -1i8, 0i8, 1i8, 2i8, 3i8];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<i8, i8>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int8(5i8),
                Scalar::Int8(1i8),
                Scalar::Int8(0i8),
                Scalar::Int8(1i8),
                Scalar::Int8(2i8),
                Scalar::Int8(3i8),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<i16, i16>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int16(5i16),
                Scalar::Int16(1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(-1i16),
                Scalar::Int16(-2i16),
                Scalar::Int16(-3i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i16, -1i16, 0i16, 1i16, 2i16, 3i16];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<i16, i16>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int16(5i16),
                Scalar::Int16(1i16),
                Scalar::Int16(0i16),
                Scalar::Int16(1i16),
                Scalar::Int16(2i16),
                Scalar::Int16(3i16),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<i32, i32>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int32(5i32),
                Scalar::Int32(1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(-2i32),
                Scalar::Int32(-3i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i32, -1i32, 0i32, 1i32, 2i32, 3i32];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<i32, i32>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int32(5i32),
                Scalar::Int32(1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<i64, i64>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int64(5i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(-1i64),
                Scalar::Int64(-2i64),
                Scalar::Int64(-3i64),
            ],
        );
    }
    {
        let in0_data = vec![-5i64, -1i64, 0i64, 1i64, 2i64, 3i64];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<i64, i64>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::Int64(5i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(3i64),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<u8, u8>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt8(0u8),
                Scalar::UInt8(255u8),
                Scalar::UInt8(254u8),
                Scalar::UInt8(253u8),
                Scalar::UInt8(251u8),
                Scalar::UInt8(249u8),
            ],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 2u8, 3u8, 5u8, 7u8];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<u8, u8>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt8(0u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(2u8),
                Scalar::UInt8(3u8),
                Scalar::UInt8(5u8),
                Scalar::UInt8(7u8),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<u16, u16>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt16(0u16),
                Scalar::UInt16(65535u16),
                Scalar::UInt16(65534u16),
                Scalar::UInt16(65533u16),
                Scalar::UInt16(65531u16),
                Scalar::UInt16(65529u16),
            ],
        );
    }
    {
        let in0_data = vec![0u16, 1u16, 2u16, 3u16, 5u16, 7u16];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<u16, u16>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt16(0u16),
                Scalar::UInt16(1u16),
                Scalar::UInt16(2u16),
                Scalar::UInt16(3u16),
                Scalar::UInt16(5u16),
                Scalar::UInt16(7u16),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<u32, u32>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt32(0u32),
                Scalar::UInt32(4294967295u32),
                Scalar::UInt32(4294967294u32),
                Scalar::UInt32(4294967293u32),
                Scalar::UInt32(4294967291u32),
                Scalar::UInt32(4294967289u32),
            ],
        );
    }
    {
        let in0_data = vec![0u32, 1u32, 2u32, 3u32, 5u32, 7u32];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<u32, u32>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt32(0u32),
                Scalar::UInt32(1u32),
                Scalar::UInt32(2u32),
                Scalar::UInt32(3u32),
                Scalar::UInt32(5u32),
                Scalar::UInt32(7u32),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = negative::<u64, u64>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt64(0u64),
                Scalar::UInt64(18446744073709551615u64),
                Scalar::UInt64(18446744073709551614u64),
                Scalar::UInt64(18446744073709551613u64),
                Scalar::UInt64(18446744073709551611u64),
                Scalar::UInt64(18446744073709551609u64),
            ],
        );
    }
    {
        let in0_data = vec![0u64, 1u64, 2u64, 3u64, 5u64, 7u64];
        let in0 = ArrayView::from_slice(&in0_data, &[6usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[6usize]).unwrap();
        let res = absolute::<u64, u64>(in0, out_view);
        check_output(
            res,
            &[6usize],
            &out_data,
            &[
                Scalar::UInt64(0u64),
                Scalar::UInt64(1u64),
                Scalar::UInt64(2u64),
                Scalar::UInt64(3u64),
                Scalar::UInt64(5u64),
                Scalar::UInt64(7u64),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[9usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 9];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[9usize]).unwrap();
        let res = negative::<f32, f32>(in0, out_view);
        check_output(
            res,
            &[9usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x40200000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
                Scalar::Float32(f32::from_bits(0xc0200000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0xc0200000),
            f32::from_bits(0xbf800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40200000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x7fc00000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[9usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 9];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[9usize]).unwrap();
        let res = absolute::<f32, f32>(in0, out_view);
        check_output(
            res,
            &[9usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x40200000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x40200000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[9usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 9];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[9usize]).unwrap();
        let res = negative::<f64, f64>(in0, out_view);
        check_output(
            res,
            &[9usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
                Scalar::Float64(f64::from_bits(0xc004000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0xc004000000000000),
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4004000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x7ff8000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[9usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 9];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[9usize]).unwrap();
        let res = absolute::<f64, f64>(in0, out_view);
        check_output(
            res,
            &[9usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![127i8, -128i8, 100i8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![1i8, -1i8, 100i8];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = add::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Int8(-128i8),
                Scalar::Int8(127i8),
                Scalar::Int8(-56i8),
            ],
        );
    }
    {
        let in0_data = vec![127i8, -128i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![-1i8, 1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int8(-128i8), Scalar::Int8(127i8)],
        );
    }
    {
        let in0_data = vec![64i8, -128i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![2i8, -1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int8(-128i8), Scalar::Int8(-128i8)],
        );
    }
    {
        let in0_data = vec![-128i8, -1i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = negative::<i8, i8>(in0, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int8(-128i8), Scalar::Int8(1i8)],
        );
    }
    {
        let in0_data = vec![-128i8, -1i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = absolute::<i8, i8>(in0, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int8(-128i8), Scalar::Int8(1i8)],
        );
    }
    {
        let in0_data = vec![2i8, 2i8, -2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![7i8, 8i8, 7i8];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = power::<i8, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Int8(-128i8),
                Scalar::Int8(0i8),
                Scalar::Int8(-128i8),
            ],
        );
    }
    {
        let in0_data = vec![255u8, 0u8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1u8, 255u8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::UInt8(0u8), Scalar::UInt8(255u8)],
        );
    }
    {
        let in0_data = vec![0u8, 1u8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1u8, 2u8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::UInt8(255u8), Scalar::UInt8(255u8)],
        );
    }
    {
        let in0_data = vec![128u8, 200u8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![2u8, 2u8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::UInt8(0u8), Scalar::UInt8(144u8)],
        );
    }
    {
        let in0_data = vec![2u8, 2u8, 16u8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![7u8, 8u8, 2u8];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = power::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[Scalar::UInt8(128u8), Scalar::UInt8(0u8), Scalar::UInt8(0u8)],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 255u8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = negative::<u8, u8>(in0, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[Scalar::UInt8(0u8), Scalar::UInt8(255u8), Scalar::UInt8(1u8)],
        );
    }
    {
        let in0_data = vec![0u8, 1u8, 255u8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = absolute::<u8, u8>(in0, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[Scalar::UInt8(0u8), Scalar::UInt8(1u8), Scalar::UInt8(255u8)],
        );
    }
    {
        let in0_data = vec![32767i16, -32768i16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1i16, -1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int16(-32768i16), Scalar::Int16(32767i16)],
        );
    }
    {
        let in0_data = vec![30000i16];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![2i16];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = multiply::<i16, i16, i16>(in0, in1, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::Int16(-5536i16)]);
    }
    {
        let in0_data = vec![65535u16, 0u16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1u16, 65535u16];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::UInt16(0u16), Scalar::UInt16(65535u16)],
        );
    }
    {
        let in0_data = vec![0u16, 1u16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1u16, 2u16];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<u16> = vec![0u16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<u16, u16, u16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::UInt16(65535u16), Scalar::UInt16(65535u16)],
        );
    }
    {
        let in0_data = vec![2147483647i32, -2147483648i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1i32, -1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int32(-2147483648i32), Scalar::Int32(2147483647i32)],
        );
    }
    {
        let in0_data = vec![100000i32];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![100000i32];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = multiply::<i32, i32, i32>(in0, in1, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::Int32(1410065408i32)]);
    }
    {
        let in0_data = vec![-2147483648i32];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = negative::<i32, i32>(in0, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::Int32(-2147483648i32)]);
    }
    {
        let in0_data = vec![-2147483648i32];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = absolute::<i32, i32>(in0, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::Int32(-2147483648i32)]);
    }
    {
        let in0_data = vec![4294967295u32, 0u32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1u32, 4294967295u32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<u32, u32, u32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::UInt32(0u32), Scalar::UInt32(4294967295u32)],
        );
    }
    {
        let in0_data = vec![65536u32];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![65536u32];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<u32> = vec![0u32; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = multiply::<u32, u32, u32>(in0, in1, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::UInt32(0u32)]);
    }
    {
        let in0_data = vec![9223372036854775807i64, -9223372036854775808i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1i64, -1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Int64(-9223372036854775808i64),
                Scalar::Int64(9223372036854775807i64),
            ],
        );
    }
    {
        let in0_data = vec![-9223372036854775808i64];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = subtract::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[1usize],
            &out_data,
            &[Scalar::Int64(9223372036854775807i64)],
        );
    }
    {
        let in0_data = vec![2147483648i64];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![4294967296i64];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = multiply::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[1usize],
            &out_data,
            &[Scalar::Int64(-9223372036854775808i64)],
        );
    }
    {
        let in0_data = vec![-9223372036854775808i64];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = negative::<i64, i64>(in0, out_view);
        check_output(
            res,
            &[1usize],
            &out_data,
            &[Scalar::Int64(-9223372036854775808i64)],
        );
    }
    {
        let in0_data = vec![-9223372036854775808i64];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = absolute::<i64, i64>(in0, out_view);
        check_output(
            res,
            &[1usize],
            &out_data,
            &[Scalar::Int64(-9223372036854775808i64)],
        );
    }
    {
        let in0_data = vec![18446744073709551615u64, 9223372036854775808u64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![1u64, 9223372036854775808u64];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<u64, u64, u64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::UInt64(0u64), Scalar::UInt64(0u64)],
        );
    }
    {
        let in0_data = vec![4294967296u64];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![4294967296u64];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = multiply::<u64, u64, u64>(in0, in1, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::UInt64(0u64)]);
    }
    {
        let in0_data = vec![0u64, 1u64, 9223372036854775808u64, 18446744073709551615u64];
        let in0 = ArrayView::from_slice(&in0_data, &[4usize]).unwrap();
        let mut out_data: Vec<u64> = vec![0u64; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = negative::<u64, u64>(in0, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::UInt64(0u64),
                Scalar::UInt64(18446744073709551615u64),
                Scalar::UInt64(9223372036854775808u64),
                Scalar::UInt64(1u64),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 0i32, -1i32];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![0i32, 0i32, 0i32];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = true_divide::<i32, i32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 0u8, 2u8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![0u8, 0u8, 0u8];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = true_divide::<u8, u8, f64>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 0i64, -1i64];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![0i64, 0i64, 0i64];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = true_divide::<i64, i64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, -1i64, 0i64];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![0i64, 0i64, 0i64];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = floor_divide::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 2u8, 0u8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![0u8, 0u8, 0u8];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = floor_divide::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[Scalar::UInt8(0u8), Scalar::UInt8(0u8), Scalar::UInt8(0u8)],
        );
    }
    {
        let in0_data = vec![1i64, -1i64, 0i64];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![0i64, 0i64, 0i64];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = remainder::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 2u8, 0u8];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![0u8, 0u8, 0u8];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<u8> = vec![0u8; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = remainder::<u8, u8, u8>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[Scalar::UInt8(0u8), Scalar::UInt8(0u8), Scalar::UInt8(0u8)],
        );
    }
    {
        let in0_data = vec![-128i8];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![-1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = floor_divide::<i8, i8, i8>(in0, in1, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::Int8(-128i8)]);
    }
    {
        let in0_data = vec![-128i8];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![-1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = remainder::<i8, i8, i8>(in0, in1, out_view);
        check_output(res, &[1usize], &out_data, &[Scalar::Int8(0i8)]);
    }
    {
        let in0_data = vec![2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![-1i8];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = power::<i8, i8, i8>(in0, in1, out_view);
        check_error::<Shape>(
            res,
            "ValueError",
            "Integers to negative integer powers are not allowed.",
        );
    }
    {
        let in0_data = vec![2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![-1i16];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = power::<i16, i16, i16>(in0, in1, out_view);
        check_error::<Shape>(
            res,
            "ValueError",
            "Integers to negative integer powers are not allowed.",
        );
    }
    {
        let in0_data = vec![2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![-1i32];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = power::<i32, i32, i32>(in0, in1, out_view);
        check_error::<Shape>(
            res,
            "ValueError",
            "Integers to negative integer powers are not allowed.",
        );
    }
    {
        let in0_data = vec![2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[1usize]).unwrap();
        let in1_data = vec![-1i64];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[1usize]).unwrap();
        let res = power::<i64, i64, i64>(in0, in1, out_view);
        check_error::<Shape>(
            res,
            "ValueError",
            "Integers to negative integer powers are not allowed.",
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0xbf800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0xbf800000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x3f000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f32::from_bits(0x40000000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x00000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0xbf800000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0xbf800000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = power::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x3f000000)),
                Scalar::Float32(f32::from_bits(0x3e800000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = add::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = subtract::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = multiply::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = true_divide::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = floor_divide::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = remainder::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[7usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x3fe0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[7usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 7];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[7usize]).unwrap();
        let res = power::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[7usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x0000000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0xbff0000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0xbff0000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = power::<f64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x3fd0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[]).unwrap();
        let in1_data = vec![3i32];
        let in1 = ArrayView::from_slice(&in1_data, &[]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[]).unwrap();
        let res = add::<i32, i32, i32>(in0, in1, out_view);
        check_output(res, &[], &out_data, &[Scalar::Int32(5i32)]);
    }
    {
        let in0_data = vec![f32::from_bits(0x40200000)];
        let in0 = ArrayView::from_slice(&in0_data, &[]).unwrap();
        let in1_data = vec![f32::from_bits(0xc0800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 1];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[]).unwrap();
        let res = multiply::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[],
            &out_data,
            &[Scalar::Float32(f32::from_bits(0xc1200000))],
        );
    }
    {
        let in0_data = vec![10i64];
        let in0 = ArrayView::from_slice(&in0_data, &[]).unwrap();
        let in1_data = vec![1i64, 2i64, 3i64];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = add::<i64, i64, i64>(in0, in1, out_view);
        check_output(
            res,
            &[3usize],
            &out_data,
            &[
                Scalar::Int64(11i64),
                Scalar::Int64(12i64),
                Scalar::Int64(13i64),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize, 3usize]).unwrap();
        let in1_data = vec![10i32, 20i32, 30i32];
        let in1 = ArrayView::from_slice(&in1_data, &[3usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 3usize]).unwrap();
        let res = add::<i32, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize, 3usize],
            &out_data,
            &[
                Scalar::Int32(11i32),
                Scalar::Int32(22i32),
                Scalar::Int32(33i32),
                Scalar::Int32(14i32),
                Scalar::Int32(25i32),
                Scalar::Int32(36i32),
            ],
        );
    }
    {
        let in0_data = vec![f32::from_bits(0x3fc00000), f32::from_bits(0x40200000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize, 1usize]).unwrap();
        let in1_data = vec![
            f32::from_bits(0x41200000),
            f32::from_bits(0x41a00000),
            f32::from_bits(0x41f00000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize, 3usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 3usize]).unwrap();
        let res = multiply::<f32, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize, 3usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x41700000)),
                Scalar::Float32(f32::from_bits(0x41f00000)),
                Scalar::Float32(f32::from_bits(0x42340000)),
                Scalar::Float32(f32::from_bits(0x41c80000)),
                Scalar::Float32(f32::from_bits(0x42480000)),
                Scalar::Float32(f32::from_bits(0x42960000)),
            ],
        );
    }
    {
        let in0_data = vec![0i16, 1i16, 2i16, 3i16, 4i16, 5i16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize, 1usize, 3usize]).unwrap();
        let in1_data = vec![10i16, 20i16];
        let in1 = ArrayView::from_slice(&in1_data, &[1usize, 2usize, 1usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 12];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 2usize, 3usize]).unwrap();
        let res = subtract::<i16, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize, 2usize, 3usize],
            &out_data,
            &[
                Scalar::Int16(-10i16),
                Scalar::Int16(-9i16),
                Scalar::Int16(-8i16),
                Scalar::Int16(-20i16),
                Scalar::Int16(-19i16),
                Scalar::Int16(-18i16),
                Scalar::Int16(-7i16),
                Scalar::Int16(-6i16),
                Scalar::Int16(-5i16),
                Scalar::Int16(-17i16),
                Scalar::Int16(-16i16),
                Scalar::Int16(-15i16),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize, 3usize]).unwrap();
        let in1_data = vec![1i32, 2i32, 3i32, 4i32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize, 2usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 3usize]).unwrap();
        let res = add::<i32, i32, i32>(in0, in1, out_view);
        check_error::<Shape>(
            res,
            "ValueError",
            "operands could not be broadcast together with shapes (2,3) (2,2) ",
        );
    }
    {
        let in0_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        let in0 = ArrayView::from_slice(&in0_data, &[3usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 3];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize]).unwrap();
        let res = multiply::<f64, f64, f64>(in0, in1, out_view);
        check_error::<Shape>(
            res,
            "ValueError",
            "operands could not be broadcast together with shapes (3,) (2,) ",
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i8, 4i8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<bool, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int8(4i8), Scalar::Int8(4i8)],
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i8, 4i8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<bool, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int8(-2i8), Scalar::Int8(-4i8)],
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i8, 4i8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<bool, i8, i8>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int8(3i8), Scalar::Int8(0i8)],
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i8, 4i8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<bool, i8, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u8, 4u8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i8, u8, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int16(4i16), Scalar::Int16(6i16)],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u8, 4u8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i8, u8, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int16(-2i16), Scalar::Int16(-2i16)],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u8, 4u8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i8, u8, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int16(3i16), Scalar::Int16(8i16)],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u8, 4u8];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i8, u8, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i16, 4i16];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i8, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int16(4i16), Scalar::Int16(6i16)],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i16, 4i16];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i8, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int16(-2i16), Scalar::Int16(-2i16)],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i16, 4i16];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i16> = vec![0i16; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i8, i16, i16>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int16(3i16), Scalar::Int16(8i16)],
        );
    }
    {
        let in0_data = vec![1i8, 2i8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i16, 4i16];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i8, i16, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i32, 4i32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i16, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int32(4i32), Scalar::Int32(6i32)],
        );
    }
    {
        let in0_data = vec![1i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i32, 4i32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i16, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int32(-2i32), Scalar::Int32(-2i32)],
        );
    }
    {
        let in0_data = vec![1i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i32, 4i32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i32> = vec![0i32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i16, i32, i32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int32(3i32), Scalar::Int32(8i32)],
        );
    }
    {
        let in0_data = vec![1i16, 2i16];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3i32, 4i32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i16, i32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u32, 4u32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i32, u32, i64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int64(4i64), Scalar::Int64(6i64)],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u32, 4u32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i32, u32, i64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int64(-2i64), Scalar::Int64(-2i64)],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u32, 4u32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<i64> = vec![0i64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i32, u32, i64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[Scalar::Int64(3i64), Scalar::Int64(8i64)],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u32, 4u32];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i32, u32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u64, 4u64];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i64, u64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u64, 4u64];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i64, u64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u64, 4u64];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i64, u64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4020000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![3u64, 4u64];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i64, u64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i32, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i32, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i32, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4020000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i32, 2i32];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i32, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i64, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i64, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i64, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4020000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i64, f32, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<i64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<i64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<i64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4020000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1i64, 2i64];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<i64, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<f32, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<f32, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
                Scalar::Float64(f64::from_bits(0xc000000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<f32, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4020000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![f32::from_bits(0x3f800000), f32::from_bits(0x40000000)];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f64> = vec![0.0f64; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<f32, f64, f64>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 2u8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<u8, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x40800000)),
                Scalar::Float32(f32::from_bits(0x40c00000)),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 2u8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<u8, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0xc0000000)),
                Scalar::Float32(f32::from_bits(0xc0000000)),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 2u8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<u8, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x40400000)),
                Scalar::Float32(f32::from_bits(0x41000000)),
            ],
        );
    }
    {
        let in0_data = vec![1u8, 2u8];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<u8, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x3eaaaaab)),
                Scalar::Float32(f32::from_bits(0x3f000000)),
            ],
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = add::<bool, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x40800000)),
                Scalar::Float32(f32::from_bits(0x40800000)),
            ],
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = subtract::<bool, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0xc0000000)),
                Scalar::Float32(f32::from_bits(0xc0800000)),
            ],
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = multiply::<bool, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x40400000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
            ],
        );
    }
    {
        let in0_data = vec![true, false];
        let in0 = ArrayView::from_slice(&in0_data, &[2usize]).unwrap();
        let in1_data = vec![f32::from_bits(0x40400000), f32::from_bits(0x40800000)];
        let in1 = ArrayView::from_slice(&in1_data, &[2usize]).unwrap();
        let mut out_data: Vec<f32> = vec![0.0f32; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = true_divide::<bool, f32, f32>(in0, in1, out_view);
        check_output(
            res,
            &[2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x3eaaaaab)),
                Scalar::Float32(f32::from_bits(0x00000000)),
            ],
        );
    }
}

fn run_reduction<T: NumPyScalar, O: NumPyScalar>(
    data: &[T],
    shape: &[usize],
    func: &str,
    axis: Axis<'_>,
    keepdims: bool,
    out_init: O,
    out_shape: &[usize],
    expected: Option<&[Scalar]>,
    expected_error: Option<(&str, &str)>,
) {
    let a = ArrayView::from_slice(data, shape).unwrap();
    let out_len: usize = out_shape.iter().product();
    let mut out_data = vec![out_init; out_len];
    let out_view = ArrayViewMut::from_slice(&mut out_data, out_shape).unwrap();
    let res = match func {
        "sum" => sum(a, axis, keepdims, out_view),
        "prod" => prod(a, axis, keepdims, out_view),
        "min" => min(a, axis, keepdims, out_view),
        "max" => max(a, axis, keepdims, out_view),
        "mean" => mean(a, axis, keepdims, out_view),
        "var" => var(a, axis, keepdims, out_view),
        "std" => std(a, axis, keepdims, out_view),
        "argmin" => argmin(a, axis, keepdims, out_view),
        "argmax" => argmax(a, axis, keepdims, out_view),
        "any" => any(a, axis, keepdims, out_view),
        "all" => all(a, axis, keepdims, out_view),
        "count_nonzero" => count_nonzero(a, axis, keepdims, out_view),
        other => panic!("unknown reduction {other}"),
    };
    if let Some((ty, msg)) = expected_error {
        check_error::<Shape>(res, ty, msg);
    } else {
        check_output(res, out_shape, &out_data, expected.unwrap());
    }
}

#[test]
fn oracle_reduction_cases() {
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[6usize],
            "min",
            Axis::All,
            false,
            0i32,
            &[],
            Some(&[Scalar::Int32(-4i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[6usize],
            "max",
            Axis::All,
            false,
            0i32,
            &[],
            Some(&[Scalar::Int32(5i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[6usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3feaaaaaaaaaaaab))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[6usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4020f1c71c71c71c))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[6usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x400749216165f78b))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[6usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[6usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i64>(
            &data,
            &[5usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(-1i64)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i64>(
            &data,
            &[5usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i8>(
            &data,
            &[5usize],
            "min",
            Axis::All,
            false,
            0i8,
            &[],
            Some(&[Scalar::Int8(-128i8)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i8>(
            &data,
            &[5usize],
            "max",
            Axis::All,
            false,
            0i8,
            &[],
            Some(&[Scalar::Int8(127i8)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, f64>(
            &data,
            &[5usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0xbfc999999999999a))]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, f64>(
            &data,
            &[5usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x40b966f5c28f5c2a))]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, f64>(
            &data,
            &[5usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4054290509e46e1a))]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i64>(
            &data,
            &[5usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i64>(
            &data,
            &[5usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, bool>(
            &data,
            &[5usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, bool>(
            &data,
            &[5usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i64>(
            &data,
            &[5usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, u64>(
            &data,
            &[5usize],
            "sum",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(261u64)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, u64>(
            &data,
            &[5usize],
            "prod",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(0u64)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, u8>(
            &data,
            &[5usize],
            "min",
            Axis::All,
            false,
            0u8,
            &[],
            Some(&[Scalar::UInt8(0u8)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, u8>(
            &data,
            &[5usize],
            "max",
            Axis::All,
            false,
            0u8,
            &[],
            Some(&[Scalar::UInt8(255u8)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, f64>(
            &data,
            &[5usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x404a19999999999a))]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, f64>(
            &data,
            &[5usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x40c4157ae147ae15))]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, f64>(
            &data,
            &[5usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x405959ea6311cd6b))]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, i64>(
            &data,
            &[5usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, i64>(
            &data,
            &[5usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, bool>(
            &data,
            &[5usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, bool>(
            &data,
            &[5usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, i64>(
            &data,
            &[5usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, i64>(
            &data,
            &[3usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(60i64)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, i64>(
            &data,
            &[3usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(6000i64)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, i16>(
            &data,
            &[3usize],
            "min",
            Axis::All,
            false,
            0i16,
            &[],
            Some(&[Scalar::Int16(10i16)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, i16>(
            &data,
            &[3usize],
            "max",
            Axis::All,
            false,
            0i16,
            &[],
            Some(&[Scalar::Int16(30i16)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, f64>(
            &data,
            &[3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4034000000000000))]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, f64>(
            &data,
            &[3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4050aaaaaaaaaaab))]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, f64>(
            &data,
            &[3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4020547666079ba7))]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, i64>(
            &data,
            &[3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, i64>(
            &data,
            &[3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, bool>(
            &data,
            &[3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, bool>(
            &data,
            &[3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![10i16, 20i16, 30i16];
        run_reduction::<i16, i64>(
            &data,
            &[3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, i64>(
            &data,
            &[5usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, i64>(
            &data,
            &[5usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(120i64)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, i64>(
            &data,
            &[5usize],
            "min",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(-4i64)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, i64>(
            &data,
            &[5usize],
            "max",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, f64>(
            &data,
            &[5usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fe3333333333333))]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, f64>(
            &data,
            &[5usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x402547ae147ae148))]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, f64>(
            &data,
            &[5usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x400a185fb39343d4))]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, i64>(
            &data,
            &[5usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, i64>(
            &data,
            &[5usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, bool>(
            &data,
            &[5usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, bool>(
            &data,
            &[5usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i64, -2i64, 3i64, -4i64, 5i64];
        run_reduction::<i64, i64>(
            &data,
            &[5usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "sum",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(6u64)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "prod",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(6u64)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "min",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(1u64)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "max",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(3u64)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, f64>(
            &data,
            &[3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4000000000000000))]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, f64>(
            &data,
            &[3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fe5555555555555))]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, f64>(
            &data,
            &[3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e))]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, i64>(
            &data,
            &[3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, i64>(
            &data,
            &[3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, bool>(
            &data,
            &[3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, bool>(
            &data,
            &[3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1u64, 2u64, 3u64];
        run_reduction::<u64, i64>(
            &data,
            &[3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "sum",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(2u64)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "prod",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(0u64)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "min",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(2u64)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, u64>(
            &data,
            &[3usize],
            "max",
            Axis::All,
            false,
            0u64,
            &[],
            Some(&[Scalar::UInt64(9223372036854775808u64)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, f64>(
            &data,
            &[3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x43d5555555555555))]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, f64>(
            &data,
            &[3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x47ac71c71c71c71d))]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, f64>(
            &data,
            &[3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x43ce2b7dddfefa66))]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, i64>(
            &data,
            &[3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, i64>(
            &data,
            &[3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, bool>(
            &data,
            &[3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, bool>(
            &data,
            &[3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![9223372036854775808u64, 9223372036854775808u64, 2u64];
        run_reduction::<u64, i64>(
            &data,
            &[3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, i64>(
            &data,
            &[4usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, i64>(
            &data,
            &[4usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, bool>(
            &data,
            &[4usize],
            "min",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, bool>(
            &data,
            &[4usize],
            "max",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, f64>(
            &data,
            &[4usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fe8000000000000))]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, f64>(
            &data,
            &[4usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fc8000000000000))]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, f64>(
            &data,
            &[4usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fdbb67ae8584caa))]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, i64>(
            &data,
            &[4usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, i64>(
            &data,
            &[4usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, bool>(
            &data,
            &[4usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, bool>(
            &data,
            &[4usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, true];
        run_reduction::<bool, i64>(
            &data,
            &[4usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "sum",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x40800000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "prod",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0xc0c00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "min",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0xc0000000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "max",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x40800000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "mean",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x3f800000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "var",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x40940000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "std",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x4009a320))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[4usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[4usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[4usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[4usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x3f000000),
            f32::from_bits(0x40800000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[4usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "sum",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4010000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "prod",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0xc018000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "min",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0xc000000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "max",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4010000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3ff0000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4012800000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x40013463fa37014e))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[4usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[4usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x3fe0000000000000),
            f64::from_bits(0x4010000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "sum",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "prod",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "min",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "max",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[4usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[4usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0xc000000000000000),
            f64::from_bits(0x4008000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "sum",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x7fc00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "prod",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x7fc00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "min",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x7fc00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "max",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x7fc00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "mean",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x7fc00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "var",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x7fc00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[4usize],
            "std",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x7fc00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[4usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[4usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[4usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[4usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0xc0000000),
            f32::from_bits(0x40400000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[4usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "sum",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "prod",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0xfff0000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "min",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0xfff0000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "max",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff0000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[4usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[4usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[4usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x4000000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[4usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "sum",
            Axis::All,
            true,
            0i64,
            &[1usize],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "prod",
            Axis::All,
            true,
            0i64,
            &[1usize],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[6usize],
            "min",
            Axis::All,
            true,
            0i32,
            &[1usize],
            Some(&[Scalar::Int32(-4i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[6usize],
            "max",
            Axis::All,
            true,
            0i32,
            &[1usize],
            Some(&[Scalar::Int32(5i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[6usize],
            "mean",
            Axis::All,
            true,
            0.0f64,
            &[1usize],
            Some(&[Scalar::Float64(f64::from_bits(0x3feaaaaaaaaaaaab))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[6usize],
            "var",
            Axis::All,
            true,
            0.0f64,
            &[1usize],
            Some(&[Scalar::Float64(f64::from_bits(0x4020f1c71c71c71c))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[6usize],
            "std",
            Axis::All,
            true,
            0.0f64,
            &[1usize],
            Some(&[Scalar::Float64(f64::from_bits(0x400749216165f78b))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "argmin",
            Axis::All,
            true,
            0i64,
            &[1usize],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "argmax",
            Axis::All,
            true,
            0i64,
            &[1usize],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[6usize],
            "any",
            Axis::All,
            true,
            false,
            &[1usize],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[6usize],
            "all",
            Axis::All,
            true,
            false,
            &[1usize],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[6usize],
            "count_nonzero",
            Axis::All,
            true,
            0i64,
            &[1usize],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(21i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(7i64),
                Scalar::Int64(9i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(6i64), Scalar::Int64(15i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(720i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(4i64),
                Scalar::Int64(10i64),
                Scalar::Int64(18i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(6i64), Scalar::Int64(120i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::All,
            false,
            0i32,
            &[],
            Some(&[Scalar::Int32(1i32)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(0isize),
            false,
            0i32,
            &[3usize],
            Some(&[
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(1isize),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(1i32), Scalar::Int32(4i32)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::All,
            false,
            0i32,
            &[],
            Some(&[Scalar::Int32(6i32)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(0isize),
            false,
            0i32,
            &[3usize],
            Some(&[
                Scalar::Int32(4i32),
                Scalar::Int32(5i32),
                Scalar::Int32(6i32),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(1isize),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(3i32), Scalar::Int32(6i32)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x400c000000000000))]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x400c000000000000)),
                Scalar::Float64(f64::from_bits(0x4012000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4007555555555555))]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3ffb534070e9620c))]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(6i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(3i64), Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(7i64),
                Scalar::Int64(9i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(6i64), Scalar::Int64(15i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x400c000000000000)),
                Scalar::Float64(f64::from_bits(0x4012000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(3i64),
                Scalar::Int64(4i64),
                Scalar::Int64(-2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(4i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(-5i64),
                Scalar::Int64(-8i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(-6i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::All,
            false,
            0i32,
            &[],
            Some(&[Scalar::Int32(-4i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(0isize),
            false,
            0i32,
            &[3usize],
            Some(&[
                Scalar::Int32(0i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(-4i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(1isize),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(-1i32), Scalar::Int32(-4i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::All,
            false,
            0i32,
            &[],
            Some(&[Scalar::Int32(5i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(0isize),
            false,
            0i32,
            &[3usize],
            Some(&[
                Scalar::Int32(3i32),
                Scalar::Int32(5i32),
                Scalar::Int32(2i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(1isize),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(3i32), Scalar::Int32(5i32)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3feaaaaaaaaaaaab))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4020f1c71c71c71c))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4022000000000000)),
                Scalar::Float64(f64::from_bits(0x4022000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x40071c71c71c71c7)),
                Scalar::Float64(f64::from_bits(0x402b1c71c71c71c8)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x400749216165f78b))]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ffb31dc7ec2ea9e)),
                Scalar::Float64(f64::from_bits(0x400d744cbee38db6)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(1i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(false), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(3i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(3i64),
                Scalar::Int64(4i64),
                Scalar::Int64(-2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(4i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0xbff0000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4022000000000000)),
                Scalar::Float64(f64::from_bits(0x4022000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x40071c71c71c71c7)),
                Scalar::Float64(f64::from_bits(0x402b1c71c71c71c8)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ffb31dc7ec2ea9e)),
                Scalar::Float64(f64::from_bits(0x400d744cbee38db6)),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(1i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, -1i32, 2i32, 0i32, 5i32, -4i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(false), Scalar::Bool(false), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(false), Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(false), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fe0000000000000))]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fd0000000000000))]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fd0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fcc71c71c71c71d)),
                Scalar::Float64(f64::from_bits(0x3fcc71c71c71c71d)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3fe0000000000000))]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fde2b7dddfefa66)),
                Scalar::Float64(f64::from_bits(0x3fde2b7dddfefa66)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(1i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(false), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(false), Scalar::Bool(false), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(false), Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fd5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fd0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fcc71c71c71c71d)),
                Scalar::Float64(f64::from_bits(0x3fcc71c71c71c71d)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe0000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fde2b7dddfefa66)),
                Scalar::Float64(f64::from_bits(0x3fde2b7dddfefa66)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(1i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4035000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
                Scalar::Float64(f64::from_bits(0x401c000000000000)),
                Scalar::Float64(f64::from_bits(0x4022000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
                Scalar::Float64(f64::from_bits(0x402e000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4086800000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4024000000000000)),
                Scalar::Float64(f64::from_bits(0x4032000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
                Scalar::Float64(f64::from_bits(0x405e000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3ff0000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4018000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4010000000000000)),
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4008000000000000)),
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x400c000000000000))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x400c000000000000)),
                Scalar::Float64(f64::from_bits(0x4012000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x4007555555555555))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3ffb534070e9620c))]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(6i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(3i64), Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
                Scalar::Float64(f64::from_bits(0x401c000000000000)),
                Scalar::Float64(f64::from_bits(0x4022000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4018000000000000)),
                Scalar::Float64(f64::from_bits(0x402e000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x400c000000000000)),
                Scalar::Float64(f64::from_bits(0x4012000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4000000000000000)),
                Scalar::Float64(f64::from_bits(0x4014000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
                Scalar::Float64(f64::from_bits(0x4002000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
                Scalar::Float64(f64::from_bits(0x3fe5555555555555)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            true,
            0.0f64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, f64>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            true,
            0.0f64,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
                Scalar::Float64(f64::from_bits(0x3fea20bd700c2c3e)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x4000000000000000),
            f64::from_bits(0x4008000000000000),
            f64::from_bits(0x4010000000000000),
            f64::from_bits(0x4014000000000000),
            f64::from_bits(0x4018000000000000),
        ];
        run_reduction::<f64, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x41a80000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            false,
            0.0f32,
            &[3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40a00000)),
                Scalar::Float32(f32::from_bits(0x40e00000)),
                Scalar::Float32(f32::from_bits(0x41100000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40c00000)),
                Scalar::Float32(f32::from_bits(0x41700000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x44340000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(0isize),
            false,
            0.0f32,
            &[3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40800000)),
                Scalar::Float32(f32::from_bits(0x41200000)),
                Scalar::Float32(f32::from_bits(0x41900000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40c00000)),
                Scalar::Float32(f32::from_bits(0x42f00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x3f800000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(0isize),
            false,
            0.0f32,
            &[3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x40400000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x40800000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x40c00000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(0isize),
            false,
            0.0f32,
            &[3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40800000)),
                Scalar::Float32(f32::from_bits(0x40a00000)),
                Scalar::Float32(f32::from_bits(0x40c00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40400000)),
                Scalar::Float32(f32::from_bits(0x40c00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x40600000))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            false,
            0.0f32,
            &[3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40200000)),
                Scalar::Float32(f32::from_bits(0x40600000)),
                Scalar::Float32(f32::from_bits(0x40900000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x40a00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x403aaaab))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            false,
            0.0f32,
            &[3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40100000)),
                Scalar::Float32(f32::from_bits(0x40100000)),
                Scalar::Float32(f32::from_bits(0x40100000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f2aaaab)),
                Scalar::Float32(f32::from_bits(0x3f2aaaab)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0x3fda9a04))]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            false,
            0.0f32,
            &[3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3fc00000)),
                Scalar::Float32(f32::from_bits(0x3fc00000)),
                Scalar::Float32(f32::from_bits(0x3fc00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f5105ec)),
                Scalar::Float32(f32::from_bits(0x3f5105ec)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(5i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[2usize, 3usize],
            "any",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, bool>(
            &data,
            &[2usize, 3usize],
            "all",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(6i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "count_nonzero",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(3i64), Scalar::Int64(3i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            true,
            0.0f32,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40a00000)),
                Scalar::Float32(f32::from_bits(0x40e00000)),
                Scalar::Float32(f32::from_bits(0x41100000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            true,
            0.0f32,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40c00000)),
                Scalar::Float32(f32::from_bits(0x41700000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(0isize),
            true,
            0.0f32,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40200000)),
                Scalar::Float32(f32::from_bits(0x40600000)),
                Scalar::Float32(f32::from_bits(0x40900000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "mean",
            Axis::Single(1isize),
            true,
            0.0f32,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x40a00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(0isize),
            true,
            0.0f32,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x40100000)),
                Scalar::Float32(f32::from_bits(0x40100000)),
                Scalar::Float32(f32::from_bits(0x40100000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            true,
            0.0f32,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f2aaaab)),
                Scalar::Float32(f32::from_bits(0x3f2aaaab)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(0isize),
            true,
            0.0f32,
            &[1usize, 3usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3fc00000)),
                Scalar::Float32(f32::from_bits(0x3fc00000)),
                Scalar::Float32(f32::from_bits(0x3fc00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, f32>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            true,
            0.0f32,
            &[2usize, 1usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f5105ec)),
                Scalar::Float32(f32::from_bits(0x3f5105ec)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            true,
            0i64,
            &[1usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x3f800000),
            f32::from_bits(0x40000000),
            f32::from_bits(0x40400000),
            f32::from_bits(0x40800000),
            f32::from_bits(0x40a00000),
            f32::from_bits(0x40c00000),
        ];
        run_reduction::<f32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            true,
            0i64,
            &[2usize, 1usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(-1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(6i64), Scalar::Int64(15i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "prod",
            Axis::Single(-1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(6i64), Scalar::Int64(120i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "min",
            Axis::Single(-1isize),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(1i32), Scalar::Int32(4i32)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 3usize],
            "max",
            Axis::Single(-1isize),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(3i32), Scalar::Int32(6i32)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmin",
            Axis::Single(-1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 3usize],
            "argmax",
            Axis::Single(-1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(2i64), Scalar::Int64(2i64)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 2usize, 2usize],
            "sum",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(10i64), Scalar::Int64(18i64)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 2usize, 2usize],
            "prod",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(252i64)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 2usize, 2usize],
            "min",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(0i32), Scalar::Int32(2i32)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 2usize, 2usize],
            "max",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0i32,
            &[2usize],
            Some(&[Scalar::Int32(5i32), Scalar::Int32(7i32)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 2usize, 2usize],
            "mean",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x4012000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 2usize, 2usize],
            "var",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4011000000000000)),
                Scalar::Float64(f64::from_bits(0x4011000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 2usize, 2usize],
            "std",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x40007e0f66afed07)),
                Scalar::Float64(f64::from_bits(0x40007e0f66afed07)),
            ]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 2usize, 2usize],
            "argmin",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0i64,
            &[2usize],
            None,
            Some((
                "TypeError",
                "'tuple' object cannot be interpreted as an integer",
            )),
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 2usize, 2usize],
            "argmax",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0i64,
            &[2usize],
            None,
            Some((
                "TypeError",
                "'tuple' object cannot be interpreted as an integer",
            )),
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 2usize, 2usize],
            "any",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 2usize, 2usize],
            "all",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(false), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 2usize, 2usize],
            "count_nonzero",
            Axis::Multiple(&[0isize, 2isize]),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(3i64), Scalar::Int64(4i64)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 2usize, 2usize],
            "sum",
            Axis::Multiple(&[0isize, 2isize]),
            true,
            0i64,
            &[1usize, 2usize, 1usize],
            Some(&[Scalar::Int64(10i64), Scalar::Int64(18i64)]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 2usize, 2usize],
            "mean",
            Axis::Multiple(&[0isize, 2isize]),
            true,
            0.0f64,
            &[1usize, 2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4004000000000000)),
                Scalar::Float64(f64::from_bits(0x4012000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 2usize, 2usize],
            "var",
            Axis::Multiple(&[0isize, 2isize]),
            true,
            0.0f64,
            &[1usize, 2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x4011000000000000)),
                Scalar::Float64(f64::from_bits(0x4011000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![0i32, 1i32, 2i32, 3i32, 4i32, 5i32, 6i32, 7i32];
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 2usize, 2usize],
            "std",
            Axis::Multiple(&[0isize, 2isize]),
            true,
            0.0f64,
            &[1usize, 2usize, 1usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x40007e0f66afed07)),
                Scalar::Float64(f64::from_bits(0x40007e0f66afed07)),
            ]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, f64>(
            &data,
            &[0usize],
            "sum",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x0000000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, f64>(
            &data,
            &[0usize],
            "prod",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x3ff0000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, f64>(
            &data,
            &[0usize],
            "min",
            Axis::All,
            false,
            0.0f64,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation minimum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, f64>(
            &data,
            &[0usize],
            "max",
            Axis::All,
            false,
            0.0f64,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation maximum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, f64>(
            &data,
            &[0usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, f64>(
            &data,
            &[0usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, f64>(
            &data,
            &[0usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, i64>(
            &data,
            &[0usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmin of an empty sequence")),
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, i64>(
            &data,
            &[0usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmax of an empty sequence")),
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, bool>(
            &data,
            &[0usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, bool>(
            &data,
            &[0usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = Vec::<f64>::new();
        run_reduction::<f64, i64>(
            &data,
            &[0usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize],
            "min",
            Axis::All,
            false,
            0i32,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation minimum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize],
            "max",
            Axis::All,
            false,
            0i32,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation maximum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmin of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmax of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, i64>(
            &data,
            &[0usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, i64>(
            &data,
            &[0usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, bool>(
            &data,
            &[0usize],
            "min",
            Axis::All,
            false,
            false,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation minimum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, bool>(
            &data,
            &[0usize],
            "max",
            Axis::All,
            false,
            false,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation maximum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, f64>(
            &data,
            &[0usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, f64>(
            &data,
            &[0usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, f64>(
            &data,
            &[0usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, i64>(
            &data,
            &[0usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmin of an empty sequence")),
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, i64>(
            &data,
            &[0usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmax of an empty sequence")),
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, bool>(
            &data,
            &[0usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, bool>(
            &data,
            &[0usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = Vec::<bool>::new();
        run_reduction::<bool, i64>(
            &data,
            &[0usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "sum",
            Axis::Single(0isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "sum",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "prod",
            Axis::Single(0isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "prod",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(1i64), Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 0usize],
            "min",
            Axis::All,
            false,
            0i32,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation minimum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 0usize],
            "min",
            Axis::Single(0isize),
            false,
            0i32,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 0usize],
            "min",
            Axis::Single(1isize),
            false,
            0i32,
            &[2usize],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation minimum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 0usize],
            "max",
            Axis::All,
            false,
            0i32,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation maximum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 0usize],
            "max",
            Axis::Single(0isize),
            false,
            0i32,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[2usize, 0usize],
            "max",
            Axis::Single(1isize),
            false,
            0i32,
            &[2usize],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation maximum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "mean",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "mean",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "var",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "std",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[2usize, 0usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[2usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmin of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "argmin",
            Axis::Single(0isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "argmin",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            None,
            Some(("ValueError", "attempt to get argmin of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmax of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "argmax",
            Axis::Single(0isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "argmax",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            None,
            Some(("ValueError", "attempt to get argmax of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 0usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 0usize],
            "any",
            Axis::Single(0isize),
            false,
            false,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 0usize],
            "any",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(false), Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 0usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 0usize],
            "all",
            Axis::Single(0isize),
            false,
            false,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[2usize, 0usize],
            "all",
            Axis::Single(1isize),
            false,
            false,
            &[2usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "count_nonzero",
            Axis::Single(0isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[2usize, 0usize],
            "count_nonzero",
            Axis::Single(1isize),
            false,
            0i64,
            &[2usize],
            Some(&[Scalar::Int64(0i64), Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "sum",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "sum",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "sum",
            Axis::Single(1isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "prod",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(1i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "prod",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "prod",
            Axis::Single(1isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize, 3usize],
            "min",
            Axis::All,
            false,
            0i32,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation minimum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize, 3usize],
            "min",
            Axis::Single(0isize),
            false,
            0i32,
            &[3usize],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation minimum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize, 3usize],
            "min",
            Axis::Single(1isize),
            false,
            0i32,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize, 3usize],
            "max",
            Axis::All,
            false,
            0i32,
            &[],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation maximum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize, 3usize],
            "max",
            Axis::Single(0isize),
            false,
            0i32,
            &[3usize],
            None,
            Some((
                "ValueError",
                "zero-size array to reduction operation maximum which has no identity",
            )),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i32>(
            &data,
            &[0usize, 3usize],
            "max",
            Axis::Single(1isize),
            false,
            0i32,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "mean",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "mean",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "mean",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "var",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "var",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "std",
            Axis::All,
            false,
            0.0f64,
            &[],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "std",
            Axis::Single(0isize),
            false,
            0.0f64,
            &[3usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, f64>(
            &data,
            &[0usize, 3usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "argmin",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmin of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "argmin",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            None,
            Some(("ValueError", "attempt to get argmin of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "argmin",
            Axis::Single(1isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "argmax",
            Axis::All,
            false,
            0i64,
            &[],
            None,
            Some(("ValueError", "attempt to get argmax of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "argmax",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            None,
            Some(("ValueError", "attempt to get argmax of an empty sequence")),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "argmax",
            Axis::Single(1isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize, 3usize],
            "any",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(false)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize, 3usize],
            "any",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(false),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize, 3usize],
            "any",
            Axis::Single(1isize),
            false,
            false,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize, 3usize],
            "all",
            Axis::All,
            false,
            false,
            &[],
            Some(&[Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize, 3usize],
            "all",
            Axis::Single(0isize),
            false,
            false,
            &[3usize],
            Some(&[Scalar::Bool(true), Scalar::Bool(true), Scalar::Bool(true)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, bool>(
            &data,
            &[0usize, 3usize],
            "all",
            Axis::Single(1isize),
            false,
            false,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "count_nonzero",
            Axis::All,
            false,
            0i64,
            &[],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "count_nonzero",
            Axis::Single(0isize),
            false,
            0i64,
            &[3usize],
            Some(&[
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_reduction::<i32, i64>(
            &data,
            &[0usize, 3usize],
            "count_nonzero",
            Axis::Single(1isize),
            false,
            0i64,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i8>(
            &data,
            &[5usize],
            "sum",
            Axis::All,
            false,
            0i8,
            &[],
            Some(&[Scalar::Int8(-1i8)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, i8>(
            &data,
            &[5usize],
            "prod",
            Axis::All,
            false,
            0i8,
            &[],
            Some(&[Scalar::Int8(0i8)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, u8>(
            &data,
            &[5usize],
            "sum",
            Axis::All,
            false,
            0u8,
            &[],
            Some(&[Scalar::UInt8(5u8)]),
            None,
        );
    }
    {
        let data = vec![0u8, 1u8, 2u8, 3u8, 255u8];
        run_reduction::<u8, u8>(
            &data,
            &[5usize],
            "prod",
            Axis::All,
            false,
            0u8,
            &[],
            Some(&[Scalar::UInt8(0u8)]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, i16>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(1isize),
            false,
            0i16,
            &[2usize],
            Some(&[Scalar::Int16(6i16), Scalar::Int16(15i16)]),
            None,
        );
    }
    {
        let data = vec![-128i8, -1i8, 0i8, 1i8, 127i8];
        run_reduction::<i8, f32>(
            &data,
            &[5usize],
            "mean",
            Axis::All,
            false,
            0.0f32,
            &[],
            Some(&[Scalar::Float32(f32::from_bits(0xbe4ccccd))]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f32>(
            &data,
            &[2usize, 3usize],
            "var",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f2aaaab)),
                Scalar::Float32(f32::from_bits(0x3f2aaaab)),
            ]),
            None,
        );
    }
    {
        let data = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        run_reduction::<i32, f32>(
            &data,
            &[2usize, 3usize],
            "std",
            Axis::Single(1isize),
            false,
            0.0f32,
            &[2usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0x3f5105ec)),
                Scalar::Float32(f32::from_bits(0x3f5105ec)),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false, false, true];
        run_reduction::<bool, i8>(
            &data,
            &[2usize, 3usize],
            "sum",
            Axis::Single(0isize),
            false,
            0i8,
            &[3usize],
            Some(&[Scalar::Int8(1i8), Scalar::Int8(0i8), Scalar::Int8(2i8)]),
            None,
        );
    }
}

fn run_sort_case<T: NumPyScalar>(
    data: &[T],
    shape: &[usize],
    func: &str,
    axis: Option<isize>,
    kind: SortKind,
    out_shape: &[usize],
    expected: Option<&[Scalar]>,
    expected_error: Option<(&str, &str)>,
) {
    let a = ArrayView::from_slice(data, shape).unwrap();
    let out_len: usize = out_shape.iter().product();
    if func == "sort" {
        let zero = T::from_scalar(Scalar::Bool(false)).unwrap();
        let mut out_data = vec![zero; out_len];
        let out_view = ArrayViewMut::from_slice(&mut out_data, out_shape).unwrap();
        let res = sort(a, axis, kind, out_view);
        if let Some((ty, msg)) = expected_error {
            check_error::<Shape>(res, ty, msg);
        } else {
            check_output(res, out_shape, &out_data, expected.unwrap());
        }
    } else {
        let mut out_data = vec![0i64; out_len];
        let out_view = ArrayViewMut::from_slice(&mut out_data, out_shape).unwrap();
        let res = argsort(a, axis, kind, out_view);
        if let Some((ty, msg)) = expected_error {
            check_error::<Shape>(res, ty, msg);
        } else {
            check_output(res, out_shape, &out_data, expected.unwrap());
        }
    }
}

#[test]
fn oracle_sort_cases() {
    {
        let data = vec![3i32, 1i32, 2i32, 1i32, -5i32, 3i32, 0i32];
        run_sort_case::<i32>(
            &data,
            &[7usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[7usize],
            Some(&[
                Scalar::Int32(-5i32),
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(3i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 1i32, -5i32, 3i32, 0i32];
        run_sort_case::<i32>(
            &data,
            &[7usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[7usize],
            Some(&[
                Scalar::Int32(-5i32),
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(3i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 1i32, -5i32, 3i32, 0i32];
        run_sort_case::<i32>(
            &data,
            &[7usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[7usize],
            Some(&[
                Scalar::Int64(4i64),
                Scalar::Int64(6i64),
                Scalar::Int64(1i64),
                Scalar::Int64(3i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(5i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 1i32, -5i32, 3i32, 0i32];
        run_sort_case::<i32>(
            &data,
            &[7usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[7usize],
            Some(&[
                Scalar::Int64(4i64),
                Scalar::Int64(6i64),
                Scalar::Int64(1i64),
                Scalar::Int64(3i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(5i64),
            ]),
            None,
        );
    }
    {
        let data = vec![255u8, 0u8, 1u8, 1u8, 128u8, 0u8];
        run_sort_case::<u8>(
            &data,
            &[6usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[6usize],
            Some(&[
                Scalar::UInt8(0u8),
                Scalar::UInt8(0u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(128u8),
                Scalar::UInt8(255u8),
            ]),
            None,
        );
    }
    {
        let data = vec![255u8, 0u8, 1u8, 1u8, 128u8, 0u8];
        run_sort_case::<u8>(
            &data,
            &[6usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[6usize],
            Some(&[
                Scalar::UInt8(0u8),
                Scalar::UInt8(0u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(128u8),
                Scalar::UInt8(255u8),
            ]),
            None,
        );
    }
    {
        let data = vec![255u8, 0u8, 1u8, 1u8, 128u8, 0u8];
        run_sort_case::<u8>(
            &data,
            &[6usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[6usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(5i64),
                Scalar::Int64(2i64),
                Scalar::Int64(3i64),
                Scalar::Int64(4i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![255u8, 0u8, 1u8, 1u8, 128u8, 0u8];
        run_sort_case::<u8>(
            &data,
            &[6usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[6usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(5i64),
                Scalar::Int64(2i64),
                Scalar::Int64(3i64),
                Scalar::Int64(4i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false];
        run_sort_case::<bool>(
            &data,
            &[4usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[4usize],
            Some(&[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false];
        run_sort_case::<bool>(
            &data,
            &[4usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[4usize],
            Some(&[
                Scalar::Bool(false),
                Scalar::Bool(false),
                Scalar::Bool(true),
                Scalar::Bool(true),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false];
        run_sort_case::<bool>(
            &data,
            &[4usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[4usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(3i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![true, false, true, false];
        run_sort_case::<bool>(
            &data,
            &[4usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[4usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(3i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        run_sort_case::<f64>(
            &data,
            &[8usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[8usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        run_sort_case::<f64>(
            &data,
            &[8usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[8usize],
            Some(&[
                Scalar::Float64(f64::from_bits(0xfff0000000000000)),
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x0000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        run_sort_case::<f64>(
            &data,
            &[8usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[8usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(2i64),
                Scalar::Int64(3i64),
                Scalar::Int64(1i64),
                Scalar::Int64(7i64),
                Scalar::Int64(4i64),
                Scalar::Int64(0i64),
                Scalar::Int64(6i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff0000000000000),
            f64::from_bits(0xfff0000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        run_sort_case::<f64>(
            &data,
            &[8usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[8usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(2i64),
                Scalar::Int64(3i64),
                Scalar::Int64(1i64),
                Scalar::Int64(7i64),
                Scalar::Int64(4i64),
                Scalar::Int64(0i64),
                Scalar::Int64(6i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
        ];
        run_sort_case::<f32>(
            &data,
            &[8usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[8usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
        ];
        run_sort_case::<f32>(
            &data,
            &[8usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[8usize],
            Some(&[
                Scalar::Float32(f32::from_bits(0xff800000)),
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x00000000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x7f800000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
        ];
        run_sort_case::<f32>(
            &data,
            &[8usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[8usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(2i64),
                Scalar::Int64(3i64),
                Scalar::Int64(1i64),
                Scalar::Int64(7i64),
                Scalar::Int64(4i64),
                Scalar::Int64(0i64),
                Scalar::Int64(6i64),
            ]),
            None,
        );
    }
    {
        let data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x7f800000),
            f32::from_bits(0xff800000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x3f800000),
        ];
        run_sort_case::<f32>(
            &data,
            &[8usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[8usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(2i64),
                Scalar::Int64(3i64),
                Scalar::Int64(1i64),
                Scalar::Int64(7i64),
                Scalar::Int64(4i64),
                Scalar::Int64(0i64),
                Scalar::Int64(6i64),
            ]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_sort_case::<i32>(
            &data,
            &[0usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_sort_case::<i32>(
            &data,
            &[0usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_sort_case::<i32>(
            &data,
            &[0usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = Vec::<i32>::new();
        run_sort_case::<i32>(
            &data,
            &[0usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[0usize],
            Some(&[]),
            None,
        );
    }
    {
        let data = vec![f64::from_bits(0x7ff8000000000000)];
        run_sort_case::<f64>(
            &data,
            &[1usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[1usize],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![f64::from_bits(0x7ff8000000000000)];
        run_sort_case::<f64>(
            &data,
            &[1usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[1usize],
            Some(&[Scalar::Float64(f64::from_bits(0x7ff8000000000000))]),
            None,
        );
    }
    {
        let data = vec![f64::from_bits(0x7ff8000000000000)];
        run_sort_case::<f64>(
            &data,
            &[1usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[1usize],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![f64::from_bits(0x7ff8000000000000)];
        run_sort_case::<f64>(
            &data,
            &[1usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[1usize],
            Some(&[Scalar::Int64(0i64)]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "sort",
            Some(-1isize),
            SortKind::Stable,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(5i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "sort",
            Some(-1isize),
            SortKind::Quicksort,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(5i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "argsort",
            Some(-1isize),
            SortKind::Stable,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "argsort",
            Some(-1isize),
            SortKind::Quicksort,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "sort",
            Some(0isize),
            SortKind::Stable,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(3i32),
                Scalar::Int32(5i32),
                Scalar::Int32(2i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "sort",
            Some(0isize),
            SortKind::Quicksort,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(-1i32),
                Scalar::Int32(3i32),
                Scalar::Int32(5i32),
                Scalar::Int32(2i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "argsort",
            Some(0isize),
            SortKind::Stable,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "argsort",
            Some(0isize),
            SortKind::Quicksort,
            &[2usize, 3usize],
            Some(&[
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
                Scalar::Int64(1i64),
                Scalar::Int64(0i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "sort",
            None,
            SortKind::Stable,
            &[6usize],
            Some(&[
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(5i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "sort",
            None,
            SortKind::Quicksort,
            &[6usize],
            Some(&[
                Scalar::Int32(-1i32),
                Scalar::Int32(0i32),
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(5i32),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "argsort",
            None,
            SortKind::Stable,
            &[6usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(3i64),
                Scalar::Int64(1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(4i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 0i32, 5i32, -1i32];
        run_sort_case::<i32>(
            &data,
            &[2usize, 3usize],
            "argsort",
            None,
            SortKind::Quicksort,
            &[6usize],
            Some(&[
                Scalar::Int64(5i64),
                Scalar::Int64(3i64),
                Scalar::Int64(1i64),
                Scalar::Int64(2i64),
                Scalar::Int64(0i64),
                Scalar::Int64(4i64),
            ]),
            None,
        );
    }
    {
        let data = vec![3i32, 1i32, 2i32, 1i32, -5i32, 3i32, 0i32];
        run_sort_case::<i32>(
            &data,
            &[7usize],
            "sort",
            Some(1isize),
            SortKind::Quicksort,
            &[7usize],
            None,
            Some((
                "AxisError",
                "axis 1 is out of bounds for array of dimension 1",
            )),
        );
    }
}

fn run_unique_case<T: NumPyScalar>(
    data: &[T],
    shape: &[usize],
    axis: Option<isize>,
    equal_nan: bool,
    return_index: bool,
    return_inverse: bool,
    return_counts: bool,
    expected_shape: &[usize],
    expected_values: &[Scalar],
    expected_index: Option<&[i64]>,
    expected_inverse: Option<&[i64]>,
    expected_counts: Option<&[i64]>,
) {
    let a = ArrayView::from_slice(data, shape).unwrap();
    let zero = T::from_scalar(Scalar::Bool(false)).unwrap();
    let mut values = vec![zero; data.len().max(1)];
    let cap = data.len().max(shape.iter().product::<usize>()).max(1);
    let mut index_buf = vec![0i64; cap];
    let mut inverse_buf = vec![0i64; cap];
    let mut counts_buf = vec![0i64; cap];
    let mut scratch_buf = vec![0i64; cap];
    let outputs = UniqueOutputs {
        values: &mut values,
        index: if return_index {
            Some(&mut index_buf)
        } else {
            None
        },
        inverse: if return_inverse {
            Some(&mut inverse_buf)
        } else {
            None
        },
        counts: if return_counts {
            Some(&mut counts_buf)
        } else {
            None
        },
        scratch: &mut scratch_buf,
    };
    let result = unique(a, UniqueOptions { axis, equal_nan }, outputs).expect("unique failed");
    assert_eq!(result.values_shape.as_slice(), expected_shape);
    let value_len: usize = expected_shape.iter().product();
    assert_eq!(
        &values[..value_len]
            .iter()
            .map(|v| v.to_scalar())
            .collect::<Vec<_>>()
            .len(),
        &expected_values.len()
    );
    for (i, (actual, want)) in values[..value_len]
        .iter()
        .map(|v| v.to_scalar())
        .zip(expected_values.iter())
        .enumerate()
    {
        assert!(
            scalar_matches(actual, *want),
            "unique value index {i}: actual {:?} expected {:?}",
            actual,
            want
        );
    }
    if let Some(exp) = expected_index {
        assert_eq!(&index_buf[..exp.len()], exp);
    }
    if let Some(exp) = expected_inverse {
        assert_eq!(&inverse_buf[..exp.len()], exp);
    }
    if let Some(exp) = expected_counts {
        assert_eq!(&counts_buf[..exp.len()], exp);
    }
}

#[test]
fn oracle_unique_cases() {
    {
        let data = vec![3i32, 1i32, 2i32, 1i32, 3i32, 3i32];
        run_unique_case::<i32>(
            &data,
            &[6usize],
            None,
            true,
            true,
            true,
            true,
            &[3usize],
            &[
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
            ],
            Some(&[1i64, 2i64, 0i64]),
            Some(&[2i64, 0i64, 1i64, 0i64, 2i64, 2i64]),
            Some(&[2i64, 1i64, 3i64]),
        );
    }
    {
        let data = vec![255u8, 0u8, 1u8, 1u8, 128u8, 0u8];
        run_unique_case::<u8>(
            &data,
            &[6usize],
            None,
            true,
            true,
            true,
            true,
            &[4usize],
            &[
                Scalar::UInt8(0u8),
                Scalar::UInt8(1u8),
                Scalar::UInt8(128u8),
                Scalar::UInt8(255u8),
            ],
            Some(&[1i64, 2i64, 4i64, 0i64]),
            Some(&[3i64, 0i64, 1i64, 1i64, 2i64, 0i64]),
            Some(&[2i64, 2i64, 1i64, 1i64]),
        );
    }
    {
        let data = vec![true, false, true];
        run_unique_case::<bool>(
            &data,
            &[3usize],
            None,
            true,
            true,
            true,
            true,
            &[2usize],
            &[Scalar::Bool(false), Scalar::Bool(true)],
            Some(&[1i64, 0i64]),
            Some(&[1i64, 0i64, 1i64]),
            Some(&[1i64, 2i64]),
        );
    }
    {
        let data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        run_unique_case::<f64>(
            &data,
            &[6usize],
            None,
            true,
            true,
            true,
            true,
            &[3usize],
            &[
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ],
            Some(&[2i64, 1i64, 0i64]),
            Some(&[2i64, 1i64, 0i64, 0i64, 2i64, 1i64]),
            Some(&[2i64, 2i64, 2i64]),
        );
    }
    {
        let data = vec![
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x80000000),
            f32::from_bits(0x00000000),
            f32::from_bits(0x7fc00000),
            f32::from_bits(0x40000000),
        ];
        run_unique_case::<f32>(
            &data,
            &[5usize],
            None,
            true,
            true,
            true,
            true,
            &[3usize],
            &[
                Scalar::Float32(f32::from_bits(0x80000000)),
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x7fc00000)),
            ],
            Some(&[1i64, 4i64, 0i64]),
            Some(&[2i64, 0i64, 0i64, 2i64, 1i64]),
            Some(&[2i64, 1i64, 2i64]),
        );
    }
    {
        let data = Vec::<i32>::new();
        run_unique_case::<i32>(
            &data,
            &[0usize],
            None,
            true,
            true,
            true,
            true,
            &[0usize],
            &[],
            Some(&[]),
            Some(&[]),
            Some(&[]),
        );
    }
    {
        let data = vec![
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
            f64::from_bits(0x8000000000000000),
            f64::from_bits(0x0000000000000000),
            f64::from_bits(0x7ff8000000000000),
            f64::from_bits(0x3ff0000000000000),
        ];
        run_unique_case::<f64>(
            &data,
            &[6usize],
            None,
            false,
            true,
            true,
            true,
            &[4usize],
            &[
                Scalar::Float64(f64::from_bits(0x8000000000000000)),
                Scalar::Float64(f64::from_bits(0x3ff0000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
                Scalar::Float64(f64::from_bits(0x7ff8000000000000)),
            ],
            Some(&[2i64, 1i64, 0i64, 4i64]),
            Some(&[2i64, 1i64, 0i64, 0i64, 3i64, 1i64]),
            Some(&[2i64, 2i64, 1i64, 1i64]),
        );
    }
    {
        let data = vec![3i32, 1i32, 3i32, 2i32];
        run_unique_case::<i32>(
            &data,
            &[2usize, 2usize],
            None,
            true,
            false,
            false,
            true,
            &[3usize],
            &[
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
            ],
            None,
            None,
            Some(&[1i64, 1i64, 2i64]),
        );
    }
    {
        let data = vec![3i32, 1i32, 3i32, 2i32];
        run_unique_case::<i32>(
            &data,
            &[2usize, 2usize],
            Some(0isize),
            true,
            false,
            false,
            true,
            &[2usize, 2usize],
            &[
                Scalar::Int32(3i32),
                Scalar::Int32(1i32),
                Scalar::Int32(3i32),
                Scalar::Int32(2i32),
            ],
            None,
            None,
            Some(&[1i64, 1i64]),
        );
    }
    {
        let data = vec![3i32, 1i32, 3i32, 2i32];
        run_unique_case::<i32>(
            &data,
            &[2usize, 2usize],
            Some(1isize),
            true,
            false,
            false,
            true,
            &[2usize, 2usize],
            &[
                Scalar::Int32(1i32),
                Scalar::Int32(3i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
            ],
            None,
            None,
            Some(&[1i64, 1i64]),
        );
    }
}

#[test]
fn oracle_concat_stack_cases() {
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![3i16, 4i16];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i16> = vec![0i16; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = concatenate::<i16>(&inputs, Some(0isize), out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Int16(1i16),
                Scalar::Int16(2i16),
                Scalar::Int16(3i16),
                Scalar::Int16(4i16),
            ],
        );
    }
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![3i16, 4i16];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i16> = vec![0i16; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = concatenate::<i16>(&inputs, None, out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Int16(1i16),
                Scalar::Int16(2i16),
                Scalar::Int16(3i16),
                Scalar::Int16(4i16),
            ],
        );
    }
    {
        let d0 = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        let v0 = ArrayView::from_slice(&d0, &[2usize, 3usize]).unwrap();
        let d1 = vec![7i32, 8i32, 9i32, 10i32];
        let v1 = ArrayView::from_slice(&d1, &[2usize, 2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i32> = vec![0i32; 10];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 5usize]).unwrap();
        let res = concatenate::<i32>(&inputs, Some(1isize), out_view);
        check_output(
            res,
            &[2usize, 5usize],
            &out_data,
            &[
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(7i32),
                Scalar::Int32(8i32),
                Scalar::Int32(4i32),
                Scalar::Int32(5i32),
                Scalar::Int32(6i32),
                Scalar::Int32(9i32),
                Scalar::Int32(10i32),
            ],
        );
    }
    {
        let d0 = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        let v0 = ArrayView::from_slice(&d0, &[2usize, 3usize]).unwrap();
        let d1 = vec![11i16, 12i16, 13i16];
        let v1 = ArrayView::from_slice(&d1, &[1usize, 3usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i32> = vec![0i32; 9];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[3usize, 3usize]).unwrap();
        let res = concatenate::<i32>(&inputs, Some(0isize), out_view);
        check_output(
            res,
            &[3usize, 3usize],
            &out_data,
            &[
                Scalar::Int32(1i32),
                Scalar::Int32(2i32),
                Scalar::Int32(3i32),
                Scalar::Int32(4i32),
                Scalar::Int32(5i32),
                Scalar::Int32(6i32),
                Scalar::Int32(11i32),
                Scalar::Int32(12i32),
                Scalar::Int32(13i32),
            ],
        );
    }
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![f32::from_bits(0x40a00000), f32::from_bits(0x40c00000)];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<f32> = vec![0.0f32; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[4usize]).unwrap();
        let res = concatenate::<f32>(&inputs, Some(0isize), out_view);
        check_output(
            res,
            &[4usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x40a00000)),
                Scalar::Float32(f32::from_bits(0x40c00000)),
            ],
        );
    }
    {
        let d0 = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        let v0 = ArrayView::from_slice(&d0, &[2usize, 3usize]).unwrap();
        let d1 = vec![1i32, 2i32, 3i32, 4i32, 5i32, 6i32];
        let v1 = ArrayView::from_slice(&d1, &[3usize, 2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i32> = vec![0i32; 6];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 3usize]).unwrap();
        let res = concatenate::<i32>(&inputs, Some(1isize), out_view);
        check_error::<Shape>(res, "ValueError", "all the input array dimensions except for the concatenation axis must match exactly, but along dimension 0, the array at index 0 has size 2 and the array at index 1 has size 3");
    }
    {
        let inputs: [&dyn ConcatOperand; 0] = [];
        let mut out_data: Vec<i32> = vec![0i32; 0];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[0usize]).unwrap();
        let res = concatenate::<i32>(&inputs, Some(0isize), out_view);
        check_error::<Shape>(res, "ValueError", "need at least one array to concatenate");
    }
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![3i16, 4i16];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i16> = vec![0i16; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 2usize]).unwrap();
        let res = stack::<i16>(&inputs, 0isize, out_view);
        check_output(
            res,
            &[2usize, 2usize],
            &out_data,
            &[
                Scalar::Int16(1i16),
                Scalar::Int16(2i16),
                Scalar::Int16(3i16),
                Scalar::Int16(4i16),
            ],
        );
    }
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![3i16, 4i16];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i16> = vec![0i16; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 2usize]).unwrap();
        let res = stack::<i16>(&inputs, 1isize, out_view);
        check_output(
            res,
            &[2usize, 2usize],
            &out_data,
            &[
                Scalar::Int16(1i16),
                Scalar::Int16(3i16),
                Scalar::Int16(2i16),
                Scalar::Int16(4i16),
            ],
        );
    }
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![3i16, 4i16];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i16> = vec![0i16; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 2usize]).unwrap();
        let res = stack::<i16>(&inputs, -1isize, out_view);
        check_output(
            res,
            &[2usize, 2usize],
            &out_data,
            &[
                Scalar::Int16(1i16),
                Scalar::Int16(3i16),
                Scalar::Int16(2i16),
                Scalar::Int16(4i16),
            ],
        );
    }
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![f32::from_bits(0x40a00000), f32::from_bits(0x40c00000)];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<f32> = vec![0.0f32; 4];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize, 2usize]).unwrap();
        let res = stack::<f32>(&inputs, 0isize, out_view);
        check_output(
            res,
            &[2usize, 2usize],
            &out_data,
            &[
                Scalar::Float32(f32::from_bits(0x3f800000)),
                Scalar::Float32(f32::from_bits(0x40000000)),
                Scalar::Float32(f32::from_bits(0x40a00000)),
                Scalar::Float32(f32::from_bits(0x40c00000)),
            ],
        );
    }
    {
        let d0 = vec![1i8, 2i8];
        let v0 = ArrayView::from_slice(&d0, &[2usize]).unwrap();
        let d1 = vec![3i16, 4i16];
        let v1 = ArrayView::from_slice(&d1, &[2usize]).unwrap();
        let inputs: [&dyn ConcatOperand; 2] = [&v0, &v1];
        let mut out_data: Vec<i8> = vec![0i8; 2];
        let out_view = ArrayViewMut::from_slice(&mut out_data, &[2usize]).unwrap();
        let res = stack::<i8>(&inputs, 3isize, out_view);
        check_error::<Shape>(
            res,
            "AxisError",
            "axis 3 is out of bounds for array of dimension 2",
        );
    }
}
