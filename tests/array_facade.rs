//! Facade re-export smoke test for the `array` feature.
#![cfg(feature = "array")]

use numrust::{ArrayView, Shape, SliceSpec};

#[test]
fn facade_reexports_array_api() {
    let data = [1i32, 2, 3, 4, 5, 6];
    let view = ArrayView::from_slice(&data, &[2, 3]).unwrap();
    let col = view
        .slice(&[SliceSpec::full(), SliceSpec::index(1)])
        .unwrap();
    assert_eq!(col.shape(), &Shape::from_slice(&[2]).unwrap());
    assert_eq!(col.iter().copied().collect::<Vec<_>>(), vec![2, 5]);
    // Core re-exports remain available without name clashes.
    let _ = numrust::DType::Int32;
    let _ = numrust::promote(numrust::DType::Int8, numrust::DType::UInt8);
}

#[cfg(feature = "alloc")]
#[test]
fn facade_alloc_arrayd() {
    let mut a = numrust::ArrayD::from_vec(vec![0i32, 1, 2, 3], &[2, 2]).unwrap();
    a.reshape(&[4]).unwrap();
    assert_eq!(a.as_slice(), &[0, 1, 2, 3]);
}
