//! Tests for the `alloc`-gated owned `ArrayD` type.
#![cfg(feature = "alloc")]

use numrust_array::{ArrayD, ArrayError, ArrayView, SliceSpec};

#[test]
fn arrayd_constructors_and_basics() {
    let a = ArrayD::from_vec(vec![0i32, 1, 2, 3, 4, 5], &[2, 3]).unwrap();
    assert_eq!(a.shape().as_slice(), &[2, 3]);
    assert_eq!(a.strides().as_slice(), &[3, 1]);
    assert_eq!(a.ndim(), 2);
    assert_eq!(a.len(), 6);
    assert!(!a.is_empty());
    assert_eq!(a.get(&[0, 0]), Some(&0));
    assert_eq!(a.get(&[1, 2]), Some(&5));
    assert_eq!(a.get(&[2, 0]), None);
    assert_eq!(a.as_slice(), &[0, 1, 2, 3, 4, 5]);
    assert_eq!(
        a.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
    assert_eq!(a.to_vec(), vec![0, 1, 2, 3, 4, 5]);
    assert!(a.as_view().eq_slice(&[0, 1, 2, 3, 4, 5]));

    let b = ArrayD::from_slice(&[1i32, 2, 3, 4], &[2, 2]).unwrap();
    assert_eq!(b.get(&[1, 1]), Some(&4));

    let z = ArrayD::<i32>::zeros(&[2, 3]).unwrap();
    assert!(z.as_slice().iter().all(|&x| x == 0));

    let filled = ArrayD::from_elem(7u8, &[3]).unwrap();
    assert_eq!(filled.as_slice(), &[7, 7, 7]);

    let scalar = ArrayD::from_vec(vec![9i32], &[]).unwrap();
    assert_eq!(scalar.shape().as_slice(), &[] as &[usize]);
    assert_eq!(scalar.get(&[]), Some(&9));

    let empty = ArrayD::<i32>::from_vec(vec![], &[2, 0, 3]).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.iter().count(), 0);

    assert_eq!(
        ArrayD::from_vec(vec![1i32, 2], &[2, 2]).unwrap_err(),
        ArrayError::DataLengthMismatch {
            expected: 4,
            actual: 2
        }
    );
    assert!(matches!(
        ArrayD::from_vec(vec![1i32; 17], &[1usize; 17]),
        Err(ArrayError::RankOverflow { .. })
    ));
}

#[test]
fn arrayd_mutation_indexing_and_slicing() {
    let mut a = ArrayD::from_vec((0..12).collect::<Vec<i32>>(), &[3, 4]).unwrap();
    *a.get_mut(&[1, 2]).unwrap() = 99;
    assert_eq!(a.get(&[1, 2]), Some(&99));
    a.as_mut_slice()[0] = -1;
    assert_eq!(a.get(&[0, 0]), Some(&-1));

    // Read-only slicing returns a view with correct layout.
    let rev = a
        .slice(&[
            SliceSpec::slice(None, None, Some(-1)),
            SliceSpec::slice(Some(1), None, Some(2)),
        ])
        .unwrap();
    assert_eq!(rev.shape().as_slice(), &[3, 2]);
    assert_eq!(rev.strides().as_slice(), &[-4, 2]);
    assert_eq!(
        rev.iter().copied().collect::<Vec<_>>(),
        vec![9, 11, 5, 7, 1, 3]
    );
    assert_eq!(rev.get(&[0, 0]), Some(&9));

    // Mutable slicing through a broadcast assignment.
    let src_data = [7i32, 8, 9, 10, 11, 12];
    let src = ArrayView::from_slice(&src_data, &[3, 2]).unwrap();
    {
        let mut view = a
            .slice_mut(&[
                SliceSpec::slice(None, None, Some(-1)),
                SliceSpec::slice(Some(1), None, Some(2)),
            ])
            .unwrap();
        view.copy_from(&src).unwrap();
        assert_eq!(
            view.iter().copied().collect::<Vec<_>>(),
            vec![7, 8, 9, 10, 11, 12]
        );
    }
    assert_eq!(a.as_slice(), &[-1, 11, 2, 12, 4, 9, 99, 10, 8, 7, 10, 8]);
}

#[test]
fn arrayd_reshape_clone_and_errors() {
    let mut a = ArrayD::from_vec((0..6).collect::<Vec<i32>>(), &[2, 3]).unwrap();
    a.reshape(&[3, 2]).unwrap();
    assert_eq!(a.shape().as_slice(), &[3, 2]);
    assert_eq!(a.strides().as_slice(), &[2, 1]);
    assert_eq!(a.get(&[2, 1]), Some(&5));
    assert!(a.iter().copied().eq(0..6));

    let err = a.reshape(&[4]).unwrap_err();
    assert_eq!(
        err,
        ArrayError::ReshapeMismatch {
            from_len: 6,
            to: numrust_array::Shape::from_slice(&[4]).unwrap()
        }
    );
    assert_eq!(
        err.to_string(),
        "cannot reshape array of size 6 into shape (4,)"
    );

    // Clone is independent.
    let mut cloned = a.clone();
    *cloned.get_mut(&[0, 0]).unwrap() = 42;
    assert_eq!(a.get(&[0, 0]), Some(&0));
    assert_eq!(cloned.get(&[0, 0]), Some(&42));
    assert_eq!(
        cloned,
        ArrayD::from_vec(vec![42, 1, 2, 3, 4, 5], &[3, 2]).unwrap()
    );
    assert_eq!(cloned.into_vec(), vec![42, 1, 2, 3, 4, 5]);

    // Reshape to 0-d and empty.
    let mut scalar = ArrayD::from_vec(vec![5i32], &[1]).unwrap();
    scalar.reshape(&[]).unwrap();
    assert_eq!(scalar.get(&[]), Some(&5));
    let mut empty = ArrayD::<i32>::from_vec(vec![], &[0, 2]).unwrap();
    empty.reshape(&[5, 0]).unwrap();
    assert_eq!(empty.shape().as_slice(), &[5, 0]);
}
