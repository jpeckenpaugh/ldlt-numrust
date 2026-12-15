//! Facade re-export smoke test for the `ufunc` feature.
#![cfg(feature = "ufunc")]

use numrust::{add, mean, ArrayView, ArrayViewMut, Axis, SortKind, UfuncError};

#[test]
fn facade_reexports_ufunc_api() {
    let a = [1i8, 2, 3];
    let b = [4i8, 5, 6];
    let mut out = [0i8; 3];
    let shape = add(
        ArrayView::from_slice(&a, &[3]).unwrap(),
        ArrayView::from_slice(&b, &[3]).unwrap(),
        ArrayViewMut::from_slice(&mut out, &[3]).unwrap(),
    )
    .unwrap();
    assert_eq!(shape.as_slice(), &[3]);
    assert_eq!(out, [5, 7, 9]);

    let mut mean_out = [0.0f64; 1];
    mean(
        ArrayView::from_slice(&a, &[3]).unwrap(),
        Axis::All,
        false,
        ArrayViewMut::from_slice(&mut mean_out, &[]).unwrap(),
    )
    .unwrap();
    assert_eq!(mean_out[0], 2.0);

    let mut sorted = [0i8; 3];
    numrust::sort(
        ArrayView::from_slice(&[3i8, 1, 2], &[3]).unwrap(),
        None,
        SortKind::Stable,
        ArrayViewMut::from_slice(&mut sorted, &[3]).unwrap(),
    )
    .unwrap();
    assert_eq!(sorted, [1, 2, 3]);

    let _ = UfuncError::BoolSubtract;
}
