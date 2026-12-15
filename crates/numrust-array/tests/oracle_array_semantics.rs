//! Hardcoded NumPy 2.5.5 oracle vectors from `tools/numpy_oracle/vectors/array_semantics.json`.
//!
//! Covers all broadcast shape cases/errors, all basic indexing/slicing values and
//! errors, all assignment/broadcast/cast cases, view-assignment cases, and the
//! assignment broadcast-mismatch error contract.

use numrust_array::{broadcast_shapes, ArrayView, ArrayViewMut, SliceSpec};
#[test]
fn oracle_broadcast_shapes_compatible() {
    fn check(shapes: &[&[usize]], expected: &[usize]) {
        let result = broadcast_shapes(shapes).unwrap();
        assert_eq!(result.as_slice(), expected);
    }
    // scalar_only
    check(&[&[], &[]], &[]);
    // scalar_and_1d
    check(&[&[], &[3]], &[3]);
    // same_1d
    check(&[&[3], &[3]], &[3]);
    // one_and_1d
    check(&[&[1], &[3]], &[3]);
    // 2d_and_1d_trailing
    check(&[&[2, 3], &[3]], &[2, 3]);
    // 2d_and_2d_row
    check(&[&[2, 3], &[2, 1]], &[2, 3]);
    // 2d_and_2d_col
    check(&[&[2, 1], &[1, 3]], &[2, 3]);
    // 2d_and_2d_same
    check(&[&[2, 3], &[2, 3]], &[2, 3]);
    // 2d_and_2d_trailing
    check(&[&[2, 3], &[1, 3]], &[2, 3]);
    // zero_and_one
    check(&[&[0], &[1]], &[0]);
    // zero_and_zero
    check(&[&[0], &[0]], &[0]);
    // zero_3d_and_2d
    check(&[&[2, 0, 3], &[1, 3]], &[2, 0, 3]);
    // three_shapes
    check(&[&[2, 3], &[2, 3], &[3]], &[2, 3]);
    // three_shapes_broadcast
    check(&[&[2, 1, 3], &[1, 4, 1], &[4, 3]], &[2, 4, 3]);
    // rank_expand
    check(&[&[5, 2, 3], &[2, 3]], &[5, 2, 3]);
}

#[test]
fn oracle_broadcast_shapes_errors() {
    // 2d_and_1d_mismatch
    let err = broadcast_shapes(&[&[2, 3], &[4]]).unwrap_err();
    assert_eq!(err.to_string(), "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (2, 3) and arg 1 with shape (4,).");
    // 2d_and_2d_mismatch
    let err = broadcast_shapes(&[&[2, 3], &[2, 2]]).unwrap_err();
    assert_eq!(err.to_string(), "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (2, 3) and arg 1 with shape (2, 2).");
    // 1d_and_1d_mismatch
    let err = broadcast_shapes(&[&[3], &[2]]).unwrap_err();
    assert_eq!(err.to_string(), "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (3,) and arg 1 with shape (2,).");
    // three_shapes_mismatch
    let err = broadcast_shapes(&[&[3], &[2, 3], &[4]]).unwrap_err();
    assert_eq!(err.to_string(), "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (3,) and arg 2 with shape (4,).");
    // zero_and_one_axis_mismatch
    let err = broadcast_shapes(&[&[0, 3], &[2, 3]]).unwrap_err();
    assert_eq!(err.to_string(), "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (0, 3) and arg 1 with shape (2, 3).");
}

// 1d_full
#[test]
fn oracle_index_1d_full() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, None, None)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[6]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
}

// 1d_1_to_5
#[test]
fn oracle_index_1d_1_to_5() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(Some(1), Some(5), None)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[4]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![1, 2, 3, 4]);
}

// 1d_step2
#[test]
fn oracle_index_1d_step2() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, None, Some(2))];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![0, 2, 4]);
}

// 1d_reverse
#[test]
fn oracle_index_1d_reverse() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, None, Some(-1))];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[6]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![5, 4, 3, 2, 1, 0]
    );
}

// 1d_4_to_1_negstep
#[test]
fn oracle_index_1d_4_to_1_negstep() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(Some(4), Some(1), Some(-1))];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![4, 3, 2]);
}

// 1d_neg3_tail
#[test]
fn oracle_index_1d_neg3_tail() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(Some(-3), None, None)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![3, 4, 5]);
}

// 1d_drop_last2
#[test]
fn oracle_index_1d_drop_last2() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, Some(-2), None)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[4]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
}

// 1d_step3
#[test]
fn oracle_index_1d_step3() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, None, Some(3))];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[2]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![0, 3]);
}

// 1d_out_of_range_slice
#[test]
fn oracle_index_1d_out_of_range_slice() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(Some(10), Some(20), None)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[0]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        Vec::<i32>::new()
    );
}

// 1d_step_neg2
#[test]
fn oracle_index_1d_step_neg2() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, None, Some(-2))];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![5, 3, 1]);
}

// 1d_index0
#[test]
fn oracle_index_1d_index0() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::index(0)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![0]);
    assert_eq!(result.scalar(), Some(&0));
}

// 1d_index_neg1
#[test]
fn oracle_index_1d_index_neg1() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::index(-1)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![5]);
    assert_eq!(result.scalar(), Some(&5));
}

// 1d_index3
#[test]
fn oracle_index_1d_index3() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::index(3)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![3]);
    assert_eq!(result.scalar(), Some(&3));
}

// 1d_index6_oob
#[test]
fn oracle_index_1d_index6_oob() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::index(6)];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "index 6 is out of bounds for axis 0 with size 6"
    );
}

// 1d_index_neg7_oob
#[test]
fn oracle_index_1d_index_neg7_oob() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::index(-7)];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "index -7 is out of bounds for axis 0 with size 6"
    );
}

// 1d_newaxis_front
#[test]
fn oracle_index_1d_newaxis_front() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::NewAxis, SliceSpec::slice(None, None, None)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[1, 6]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
}

// 1d_newaxis_back
#[test]
fn oracle_index_1d_newaxis_back() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, None, None), SliceSpec::NewAxis];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[6, 1]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
}

// 1d_ellipsis_index
#[test]
fn oracle_index_1d_ellipsis_index() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::Ellipsis, SliceSpec::index(2)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![2]);
}

// 1d_newaxis_ellipsis_index
#[test]
fn oracle_index_1d_newaxis_ellipsis_index() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::NewAxis, SliceSpec::Ellipsis, SliceSpec::index(2)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[1]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![2]);
}

// 1d_step_zero_error
#[test]
fn oracle_index_1d_step_zero_error() {
    let data: Vec<i32> = (0..6).collect();
    let view = ArrayView::from_slice(&data, &[6]).unwrap();
    let specs = [SliceSpec::slice(None, None, Some(0))];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(err.to_string(), "slice step cannot be zero");
}

// 2d_full
#[test]
fn oracle_index_2d_full() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [
        SliceSpec::slice(None, None, None),
        SliceSpec::slice(None, None, None),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3, 4]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    );
}

// 2d_rows1_cols2
#[test]
fn oracle_index_2d_rows1_cols2() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [
        SliceSpec::slice(Some(1), None, None),
        SliceSpec::slice(None, Some(2), None),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[2, 2]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![4, 5, 8, 9]);
}

// 2d_neg_steps
#[test]
fn oracle_index_2d_neg_steps() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [
        SliceSpec::slice(None, None, Some(-1)),
        SliceSpec::slice(None, None, Some(-2)),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3, 2]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![11, 9, 7, 5, 3, 1]
    );
}

// 2d_col2
#[test]
fn oracle_index_2d_col2() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::slice(None, None, None), SliceSpec::index(2)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![2, 6, 10]);
}

// 2d_row1
#[test]
fn oracle_index_2d_row1() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::index(1)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[4]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![4, 5, 6, 7]);
}

// 2d_scalar_1_2
#[test]
fn oracle_index_2d_scalar_1_2() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::index(1), SliceSpec::index(2)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![6]);
    assert_eq!(result.scalar(), Some(&6));
}

// 2d_scalar_neg1_neg1
#[test]
fn oracle_index_2d_scalar_neg1_neg1() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::index(-1), SliceSpec::index(-1)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![11]);
    assert_eq!(result.scalar(), Some(&11));
}

// 2d_newaxis_front
#[test]
fn oracle_index_2d_newaxis_front() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [
        SliceSpec::NewAxis,
        SliceSpec::slice(None, None, None),
        SliceSpec::slice(None, None, None),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[1, 3, 4]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    );
}

// 2d_ellipsis_col1
#[test]
fn oracle_index_2d_ellipsis_col1() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::Ellipsis, SliceSpec::index(1)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![1, 5, 9]);
}

// 2d_newaxis_back
#[test]
fn oracle_index_2d_newaxis_back() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::Ellipsis, SliceSpec::NewAxis];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3, 4, 1]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    );
}

// 2d_row0_ellipsis
#[test]
fn oracle_index_2d_row0_ellipsis() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::index(0), SliceSpec::Ellipsis];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[4]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
}

// 2d_empty_row_slice
#[test]
fn oracle_index_2d_empty_row_slice() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [
        SliceSpec::slice(Some(1), Some(1), None),
        SliceSpec::slice(None, None, None),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[0, 4]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        Vec::<i32>::new()
    );
}

// 2d_row3_oob
#[test]
fn oracle_index_2d_row3_oob() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::index(3), SliceSpec::slice(None, None, None)];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "index 3 is out of bounds for axis 0 with size 3"
    );
}

// 2d_col4_oob
#[test]
fn oracle_index_2d_col4_oob() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [SliceSpec::index(0), SliceSpec::index(4)];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "index 4 is out of bounds for axis 1 with size 4"
    );
}

// 2d_too_many_indices
#[test]
fn oracle_index_2d_too_many_indices() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [
        SliceSpec::index(0),
        SliceSpec::index(0),
        SliceSpec::index(0),
    ];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "too many indices for array: array is 2-dimensional, but 3 were indexed"
    );
}

// 2d_newaxis_mix
#[test]
fn oracle_index_2d_newaxis_mix() {
    let data: Vec<i32> = (0..12).collect();
    let view = ArrayView::from_slice(&data, &[3, 4]).unwrap();
    let specs = [
        SliceSpec::NewAxis,
        SliceSpec::index(0),
        SliceSpec::slice(None, None, None),
        SliceSpec::NewAxis,
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[1, 4, 1]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
}

// 3d_row1_step2_cols1
#[test]
fn oracle_index_3d_row1_step2_cols1() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::index(1),
        SliceSpec::slice(None, None, Some(2)),
        SliceSpec::slice(Some(1), None, None),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[2, 3]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![13, 14, 15, 21, 22, 23]
    );
}

// 3d_ellipsis_last2
#[test]
fn oracle_index_3d_ellipsis_last2() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [SliceSpec::Ellipsis, SliceSpec::index(2)];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[2, 3]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![2, 6, 10, 14, 18, 22]
    );
}

// 3d_row0_ellipsis_last
#[test]
fn oracle_index_3d_row0_ellipsis_last() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::index(0),
        SliceSpec::Ellipsis,
        SliceSpec::index(-1),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[3]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![3, 7, 11]);
}

// 3d_neg_steps
#[test]
fn oracle_index_3d_neg_steps() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::slice(None, None, Some(-1)),
        SliceSpec::slice(None, None, None),
        SliceSpec::slice(None, None, Some(-2)),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[2, 3, 2]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![15, 13, 19, 17, 23, 21, 3, 1, 7, 5, 11, 9]
    );
}

// 3d_newaxis_both_ends
#[test]
fn oracle_index_3d_newaxis_both_ends() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [SliceSpec::NewAxis, SliceSpec::Ellipsis, SliceSpec::NewAxis];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[1, 2, 3, 4, 1]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23]
    );
}

// 3d_scalar_0_1_2
#[test]
fn oracle_index_3d_scalar_0_1_2() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::index(0),
        SliceSpec::index(1),
        SliceSpec::index(2),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![6]);
    assert_eq!(result.scalar(), Some(&6));
}

// 3d_scalar_neg1_neg1_neg1
#[test]
fn oracle_index_3d_scalar_neg1_neg1_neg1() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::index(-1),
        SliceSpec::index(-1),
        SliceSpec::index(-1),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[]);
    assert_eq!(result.iter().copied().collect::<Vec<_>>(), vec![23]);
    assert_eq!(result.scalar(), Some(&23));
}

// 3d_empty_axis0
#[test]
fn oracle_index_3d_empty_axis0() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::slice(Some(0), Some(0), None),
        SliceSpec::slice(None, None, None),
        SliceSpec::slice(None, None, None),
    ];
    let result = view.slice(&specs).unwrap();
    assert_eq!(result.shape().as_slice(), &[0, 3, 4]);
    assert_eq!(
        result.iter().copied().collect::<Vec<_>>(),
        Vec::<i32>::new()
    );
}

// 3d_row2_oob
#[test]
fn oracle_index_3d_row2_oob() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [SliceSpec::index(2)];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "index 2 is out of bounds for axis 0 with size 2"
    );
}

// 3d_col3_oob
#[test]
fn oracle_index_3d_col3_oob() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::index(0),
        SliceSpec::index(3),
        SliceSpec::index(0),
    ];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "index 3 is out of bounds for axis 1 with size 3"
    );
}

// 3d_depth4_oob
#[test]
fn oracle_index_3d_depth4_oob() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::index(0),
        SliceSpec::index(0),
        SliceSpec::index(4),
    ];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "index 4 is out of bounds for axis 2 with size 4"
    );
}

// 3d_too_many_indices
#[test]
fn oracle_index_3d_too_many_indices() {
    let data: Vec<i32> = (0..24).collect();
    let view = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    let specs = [
        SliceSpec::index(0),
        SliceSpec::index(0),
        SliceSpec::index(0),
        SliceSpec::index(0),
    ];
    let err = view.slice(&specs).unwrap_err();
    assert_eq!(
        err.to_string(),
        "too many indices for array: array is 3-dimensional, but 4 were indexed"
    );
}

// assign_2d_subblock
#[test]
fn oracle_assign_assign_2d_subblock() {
    let mut base_data: Vec<i32> = vec![0, 1, 2, 3, 4, 5];
    let src_data: Vec<i32> = vec![10, 11, 12, 13];
    let src = ArrayView::from_slice(&src_data, &[2, 2]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[2, 3]).unwrap();
    {
        let mut target = base
            .slice(&[
                SliceSpec::slice(None, None, None),
                SliceSpec::slice(Some(1), None, None),
            ])
            .unwrap();
        target.copy_from(&src).unwrap();
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![0, 10, 11, 3, 12, 13]
    );
}

// assign_broadcast_row
#[test]
fn oracle_assign_assign_broadcast_row() {
    let mut base_data: Vec<i32> = vec![0, 0, 0, 0, 0, 0];
    let src_data: Vec<i32> = vec![10, 20, 30];
    let src = ArrayView::from_slice(&src_data, &[3]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[2, 3]).unwrap();
    {
        let mut target = base
            .slice(&[
                SliceSpec::slice(None, None, None),
                SliceSpec::slice(None, None, None),
            ])
            .unwrap();
        target.copy_from(&src).unwrap();
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![10, 20, 30, 10, 20, 30]
    );
}

// assign_broadcast_col
#[test]
fn oracle_assign_assign_broadcast_col() {
    let mut base_data: Vec<i32> = vec![0, 0, 0, 0, 0, 0];
    let src_data: Vec<i32> = vec![1, 2];
    let src = ArrayView::from_slice(&src_data, &[2, 1]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[2, 3]).unwrap();
    {
        let mut target = base
            .slice(&[
                SliceSpec::slice(None, None, None),
                SliceSpec::slice(None, None, None),
            ])
            .unwrap();
        target.copy_from(&src).unwrap();
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![1, 1, 1, 2, 2, 2]
    );
}

// assign_scalar_0d
#[test]
fn oracle_assign_assign_scalar_0d() {
    let mut base_data: Vec<i32> = vec![0, 0, 0, 0, 0, 0];
    let src_data: Vec<i32> = vec![7];
    let src = ArrayView::from_slice(&src_data, &[]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[2, 3]).unwrap();
    {
        let mut target = base
            .slice(&[
                SliceSpec::slice(None, None, None),
                SliceSpec::slice(None, None, None),
            ])
            .unwrap();
        target.copy_from(&src).unwrap();
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![7, 7, 7, 7, 7, 7]
    );
}

// assign_reversed_1d
#[test]
fn oracle_assign_assign_reversed_1d() {
    let mut base_data: Vec<i32> = vec![0, 1, 2, 3, 4, 5];
    let src_data: Vec<i32> = vec![10, 11, 12, 13, 14, 15];
    let src = ArrayView::from_slice(&src_data, &[6]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[6]).unwrap();
    {
        let mut target = base
            .slice(&[SliceSpec::slice(None, None, Some(-1))])
            .unwrap();
        target.copy_from(&src).unwrap();
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![15, 14, 13, 12, 11, 10]
    );
}

// assign_empty_slice
#[test]
fn oracle_assign_assign_empty_slice() {
    let mut base_data: Vec<i32> = vec![0, 1, 2, 3, 4, 5];
    let src_data: Vec<i32> = Vec::<i32>::new();
    let src = ArrayView::from_slice(&src_data, &[0, 3]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[2, 3]).unwrap();
    {
        let mut target = base
            .slice(&[
                SliceSpec::slice(Some(1), Some(1), None),
                SliceSpec::slice(None, None, None),
            ])
            .unwrap();
        target.copy_from(&src).unwrap();
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5]
    );
}

// assign_float_to_int_truncates
#[test]
fn oracle_assign_assign_float_to_int_truncates() {
    let mut base_data: Vec<i32> = vec![0, 0];
    let src_data: Vec<f64> = vec![1.9, -2.9];
    let src = ArrayView::from_slice(&src_data, &[2]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[2]).unwrap();
    {
        let mut target = base.slice(&[SliceSpec::slice(None, None, None)]).unwrap();
        target.assign_cast(&src).unwrap();
    }
    assert_eq!(base.iter().copied().collect::<Vec<_>>(), vec![1, -2]);
}

// assign_int_to_bool_truthiness
#[test]
fn oracle_assign_assign_int_to_bool_truthiness() {
    let mut base_data: Vec<bool> = vec![false, false, false];
    let src_data: Vec<i32> = vec![0, 2, -1];
    let src = ArrayView::from_slice(&src_data, &[3]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[3]).unwrap();
    {
        let mut target = base.slice(&[SliceSpec::slice(None, None, None)]).unwrap();
        target.assign_cast(&src).unwrap();
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![false, true, true]
    );
}

// view_1d_step2_assign
#[test]
fn oracle_view_assign_view_1d_step2_assign() {
    let mut base_data: Vec<i32> = vec![0, 1, 2, 3, 4, 5];
    let src_data: Vec<i32> = vec![10, 11, 12];
    let src = ArrayView::from_slice(&src_data, &[3]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[6]).unwrap();
    {
        let mut view = base
            .slice(&[SliceSpec::slice(None, None, Some(2))])
            .unwrap();
        view.copy_from(&src).unwrap();
        assert_eq!(view.shape().as_slice(), &[3]);
        assert_eq!(view.iter().copied().collect::<Vec<_>>(), vec![10, 11, 12]);
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![10, 1, 11, 3, 12, 5]
    );
}

// view_2d_reverse_step_assign
#[test]
fn oracle_view_assign_view_2d_reverse_step_assign() {
    let mut base_data: Vec<i32> = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
    let src_data: Vec<i32> = vec![100, 101, 102, 103, 104, 105];
    let src = ArrayView::from_slice(&src_data, &[3, 2]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[3, 4]).unwrap();
    {
        let mut view = base
            .slice(&[
                SliceSpec::slice(None, None, Some(-1)),
                SliceSpec::slice(Some(1), None, Some(2)),
            ])
            .unwrap();
        view.copy_from(&src).unwrap();
        assert_eq!(view.shape().as_slice(), &[3, 2]);
        assert_eq!(
            view.iter().copied().collect::<Vec<_>>(),
            vec![100, 101, 102, 103, 104, 105]
        );
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![0, 104, 2, 105, 4, 102, 6, 103, 8, 100, 10, 101]
    );
}

// assign_broadcast_mismatch
#[test]
fn oracle_assign_error_assign_broadcast_mismatch() {
    let mut base_data: Vec<i32> = vec![0, 0, 0, 0, 0, 0];
    let src_data: Vec<i32> = vec![1, 2];
    let src = ArrayView::from_slice(&src_data, &[2]).unwrap();
    let mut base = ArrayViewMut::from_slice(&mut base_data, &[2, 3]).unwrap();
    {
        let mut target = base
            .slice(&[
                SliceSpec::slice(None, None, None),
                SliceSpec::slice(None, None, None),
            ])
            .unwrap();
        let err = target.copy_from(&src).unwrap_err();
        assert_eq!(
            err.to_string(),
            "could not broadcast input array from shape (2,) into shape (2,3)"
        );
    }
    assert_eq!(
        base.iter().copied().collect::<Vec<_>>(),
        vec![0, 0, 0, 0, 0, 0]
    );
}
