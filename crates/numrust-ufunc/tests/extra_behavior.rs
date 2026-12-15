//! Additional contract tests beyond the pinned oracle vectors: strided and
//! non-contiguous views, output validation, float16/complex loops, and
//! concatenation of strided operands.

use numrust_array::{ArrayView, ArrayViewMut, Shape};
use numrust_core::{Complex64, DType, Float16};
use numrust_ufunc::*;

#[test]
fn strided_and_reversed_views_broadcast() {
    // a = [1, 3, 5] via stride 2 starting at offset 1.
    let base = [0i32, 1, 10, 3, 20, 5, 30];
    let a = ArrayView::from_slice_with_strides_and_offset(&base, &[3], &[2], 1).unwrap();
    // b = [30, 20, 10] reversed stride view over [10, 20, 30] offset 2 stride -1.
    let rev = [10i32, 20, 30];
    let b = ArrayView::from_slice_with_strides_and_offset(&rev, &[3], &[-1], 2).unwrap();
    // out is a reversed strided view into an 8-element buffer.
    let mut out_base = [0i32; 8];
    {
        let out = ArrayViewMut::from_slice_with_strides_and_offset(&mut out_base, &[3], &[-2], 5)
            .unwrap();
        let shape = add(a, b, out).unwrap();
        assert_eq!(shape.as_slice(), &[3]);
    }
    // Logical out = [31, 23, 15] written at offsets 5, 3, 1.
    assert_eq!(out_base, [0, 15, 0, 23, 0, 31, 0, 0]);
}

#[test]
fn broadcast_2d_views_with_zero_stride() {
    let a_data = [1i32, 2, 3];
    let b_data = [1i32, 2, 3, 4, 5, 6];
    let a = ArrayView::from_slice(&a_data, &[3]).unwrap();
    let b = ArrayView::from_slice(&b_data, &[2, 3]).unwrap();
    let mut out = [0i32; 6];
    let out_view = ArrayViewMut::from_slice(&mut out, &[2, 3]).unwrap();
    let shape = multiply(a, b, out_view).unwrap();
    assert_eq!(shape.as_slice(), &[2, 3]);
    assert_eq!(out, [1, 4, 9, 4, 10, 18]);
}

#[test]
fn output_validation_errors() {
    let a = [1i8, 2];
    let b = [3i8, 4];
    let av = ArrayView::from_slice(&a, &[2]).unwrap();
    let bv = ArrayView::from_slice(&b, &[2]).unwrap();
    let mut wrong_dtype = [0i16; 2];
    let err = add(
        av.clone(),
        bv.clone(),
        ArrayViewMut::from_slice(&mut wrong_dtype, &[2]).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        UfuncError::OutputDtypeMismatch {
            expected: DType::Int8,
            got: DType::Int16,
        }
    );
    let mut wrong_shape = [0i8; 2];
    let err = add(
        av,
        bv,
        ArrayViewMut::from_slice(&mut wrong_shape, &[2, 1]).unwrap(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        UfuncError::OutputShapeMismatch {
            expected: Shape::from_slice(&[2]).unwrap(),
            got: Shape::from_slice(&[2, 1]).unwrap(),
        }
    );
}

#[test]
fn float16_and_complex_loops() {
    let one = Float16::from_f32(1.0);
    let two = Float16::from_f32(2.0);
    let a = [one, two];
    let b = [two, one];
    let mut out = [Float16::ZERO; 2];
    add(
        ArrayView::from_slice(&a, &[2]).unwrap(),
        ArrayView::from_slice(&b, &[2]).unwrap(),
        ArrayViewMut::from_slice(&mut out, &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(out[0].to_f32(), 3.0);
    assert_eq!(out[1].to_f32(), 3.0);

    // complex64: (1+2i)+(3+4i) = 4+6i; |3+4i| = 5.0.
    let ca = [Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)];
    let cb = [Complex64::new(3.0, 4.0), Complex64::new(0.0, 0.0)];
    let mut cout = [Complex64::new(0.0, 0.0); 2];
    add(
        ArrayView::from_slice(&ca, &[2]).unwrap(),
        ArrayView::from_slice(&cb, &[2]).unwrap(),
        ArrayViewMut::from_slice(&mut cout, &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(cout[0], Complex64::new(4.0, 6.0));
    let mut abs = [0.0f32; 2];
    absolute(
        ArrayView::from_slice(&ca, &[2]).unwrap(),
        ArrayViewMut::from_slice(&mut abs, &[2]).unwrap(),
    )
    .unwrap();
    assert_eq!(abs[1], 5.0);
    // Complex ordering is rejected.
    let mut cmp_out = [false; 2];
    let err = less(
        ArrayView::from_slice(&ca, &[2]).unwrap(),
        ArrayView::from_slice(&cb, &[2]).unwrap(),
        ArrayViewMut::from_slice(&mut cmp_out, &[2]).unwrap(),
    )
    .unwrap_err();
    assert_eq!(err.exception_type(), "TypeError");
}

#[test]
fn strided_concatenate_and_stack() {
    let x_data = [1i8, 9, 2, 9];
    let x = ArrayView::from_slice_with_strides_and_offset(&x_data, &[2], &[2], 0).unwrap();
    let y_data = [3i16, 4];
    let y = ArrayView::from_slice(&y_data, &[2]).unwrap();
    let inputs: [&dyn ConcatOperand; 2] = [&x, &y];
    let mut out = [0i16; 4];
    let shape = concatenate(
        &inputs,
        Some(0),
        ArrayViewMut::from_slice(&mut out, &[4]).unwrap(),
    )
    .unwrap();
    assert_eq!(shape.as_slice(), &[4]);
    assert_eq!(out, [1, 2, 3, 4]);

    let mut stacked = [0i16; 4];
    let shape = stack(
        &inputs,
        0,
        ArrayViewMut::from_slice(&mut stacked, &[2, 2]).unwrap(),
    )
    .unwrap();
    assert_eq!(shape.as_slice(), &[2, 2]);
    assert_eq!(stacked, [1, 2, 3, 4]);
}

#[test]
fn unique_equal_nan_false_and_buffer_error() {
    let data = [f64::NAN, 1.0, 1.0, f64::NAN];
    let a = ArrayView::from_slice(&data, &[4]).unwrap();
    let mut values = [0.0f64; 4];
    let mut counts = [0i64; 4];
    let mut scratch: [i64; 0] = [];
    let result = unique(
        a.clone(),
        UniqueOptions::new(None, false),
        UniqueOutputs {
            values: &mut values,
            index: None,
            inverse: None,
            counts: Some(&mut counts),
            scratch: &mut scratch,
        },
    )
    .unwrap();
    assert_eq!(result.unique_count, 3);
    assert_eq!(values[0], 1.0);
    assert!(values[1].is_nan());
    assert!(values[2].is_nan());
    assert_eq!(&counts[..3], &[2, 1, 1]);

    let mut small = [0.0f64; 1];
    let err = unique(
        a,
        UniqueOptions::default(),
        UniqueOutputs {
            values: &mut small,
            index: None,
            inverse: None,
            counts: None,
            scratch: &mut scratch,
        },
    )
    .unwrap_err();
    assert_eq!(
        err,
        UfuncError::BufferTooSmall {
            needed: 4,
            actual: 1
        }
    );
}

#[test]
fn argsort_quicksort_stable_ties_and_axis_error() {
    let data = [2i32, 1, 2, 1];
    let a = ArrayView::from_slice(&data, &[4]).unwrap();
    let mut out = [0i64; 4];
    for kind in [SortKind::Stable, SortKind::Quicksort] {
        argsort(
            a.clone(),
            Some(-1),
            kind,
            ArrayViewMut::from_slice(&mut out, &[4]).unwrap(),
        )
        .unwrap();
        assert_eq!(out, [1, 3, 0, 2]);
    }
    let err = sort(
        a,
        Some(1),
        SortKind::Stable,
        ArrayViewMut::from_slice(&mut [0i32; 4], &[4]).unwrap(),
    )
    .unwrap_err();
    assert_eq!(err.exception_type(), "AxisError");
    assert_eq!(
        err.to_string(),
        "axis 1 is out of bounds for array of dimension 1"
    );
}
