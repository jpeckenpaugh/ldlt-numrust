//! Shape, stride, view, mutation, reshape, transpose, and broadcast tests.
//!
//! Spec: NumPy 2.5.5 shape/stride/view semantics from
//! `tools/numpy_oracle/vectors/array_semantics.json` and `ARRAY_SEMANTICS.md`.

use numrust_array::{
    broadcast_shape, broadcast_shapes, ArrayError, ArrayView, ArrayViewMut, Order, Shape,
    SliceSpec, Strides, MAX_RANK,
};

#[test]
fn shape_constructors_and_queries() {
    let scalar = Shape::from_slice(&[]).unwrap();
    assert_eq!(scalar.ndim(), 0);
    assert_eq!(scalar.len(), 0);
    assert_eq!(scalar.size(), 1);
    assert!(scalar.is_scalar());
    assert_eq!(scalar.as_slice(), &[] as &[usize]);
    assert_eq!(scalar.to_string(), "()");

    let s = Shape::from_slice(&[2, 3]).unwrap();
    assert_eq!(s.ndim(), 2);
    assert_eq!(s.len(), 2);
    assert_eq!(s.size(), 6);
    assert_eq!(s.numel(), 6);
    assert_eq!(s.get(0), Some(2));
    assert_eq!(s.get(1), Some(3));
    assert_eq!(s.get(2), None);
    assert_eq!(s.to_string(), "(2, 3)");
    assert_eq!(Shape::try_from(&[2, 3][..]).unwrap(), s);

    let one = Shape::from_slice(&[5]).unwrap();
    assert_eq!(one.to_string(), "(5,)");
    assert_eq!(Shape::default(), Shape::SCALAR);

    let empty = Shape::from_slice(&[2, 0, 3]).unwrap();
    assert_eq!(empty.size(), 0);
    assert!(empty.has_zero_elements());
    assert_eq!(empty.ndim(), 3);
}

#[test]
fn shape_rank_and_overflow_errors() {
    let too_many = [1usize; MAX_RANK + 1];
    assert_eq!(
        Shape::from_slice(&too_many),
        Err(ArrayError::RankOverflow { rank: MAX_RANK + 1 })
    );
    let max = Shape::from_slice(&[1usize; MAX_RANK]).unwrap();
    assert_eq!(max.ndim(), MAX_RANK);
    assert_eq!(max.size(), 1);

    let overflow = [usize::MAX, 2];
    assert_eq!(Shape::from_slice(&overflow), Err(ArrayError::ShapeOverflow));
}

#[test]
fn strides_c_and_f_order() {
    let shape = Shape::from_slice(&[2, 3, 4]).unwrap();
    let c = Strides::c_order(&shape).unwrap();
    assert_eq!(c.as_slice(), &[12, 4, 1]);
    assert_eq!(c.byte_strides(4).unwrap().as_slice(), &[48, 16, 4]);
    assert!(c.is_c_contiguous(&shape));
    assert!(!c.is_f_contiguous(&shape));

    let f = Strides::f_order(&shape).unwrap();
    assert_eq!(f.as_slice(), &[1, 2, 6]);
    assert!(f.is_f_contiguous(&shape));
    assert!(!f.is_c_contiguous(&shape));

    assert_eq!(Order::C.strides(&shape).unwrap(), c);
    assert_eq!(Order::F.strides(&shape).unwrap(), f);

    // Zero-size and 0-d shapes.
    let scalar = Shape::SCALAR;
    assert_eq!(
        Strides::c_order(&scalar).unwrap().as_slice(),
        &[] as &[isize]
    );
    let empty = Shape::from_slice(&[2, 0, 3]).unwrap();
    assert_eq!(empty.size(), 0);
    assert!(Strides::c_order(&empty).unwrap().is_c_contiguous(&empty));

    // Size-1 axes ignore stride values for contiguity.
    let s = Shape::from_slice(&[1, 3]).unwrap();
    let st = Strides::from_slice(&[99, 1]).unwrap();
    assert!(st.is_c_contiguous(&s));
}

#[test]
fn view_creation_validation_and_offsets() {
    let data = [0i32, 1, 2, 3, 4, 5];

    // 0-d scalar slice len 1.
    let scalar = ArrayView::from_slice(&data[..1], &[]).unwrap();
    assert_eq!(scalar.shape().as_slice(), &[] as &[usize]);
    assert_eq!(scalar.len(), 1);
    assert_eq!(scalar.scalar(), Some(&0));
    assert_eq!(scalar.get(&[]), Some(&0));
    assert_eq!(scalar.get_flat(0), Some(&0));
    assert_eq!(scalar.get_flat(1), None);

    // Empty arrays (including zero-length buffers).
    let empty_data: [i32; 0] = [];
    let empty = ArrayView::from_slice(&empty_data, &[2, 0]).unwrap();
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert!(empty.is_contiguous());
    assert_eq!(empty.get(&[0, 0]), None);
    assert_eq!(empty.iter().count(), 0);

    // Length mismatch.
    assert_eq!(
        ArrayView::from_slice(&data, &[2, 2]).unwrap_err(),
        ArrayError::DataLengthMismatch {
            expected: 4,
            actual: 6
        }
    );

    // Explicit strides and offset (max offset = 1 + 2 + 2 = 5 < 6).
    let v = ArrayView::from_slice_with_strides_and_offset(&data, &[2, 2], &[2, 1], 1).unwrap();
    assert_eq!(v.offset(), 1);
    assert_eq!(v.flat_offset(&[0, 0]).unwrap(), 1);
    assert_eq!(v.flat_offset(&[1, 1]).unwrap(), 4);
    assert_eq!(v.get(&[0, 0]), Some(&1));
    assert_eq!(v.get(&[0, 1]), Some(&2));
    assert_eq!(v.get(&[1, 0]), Some(&3));
    assert_eq!(v.get(&[1, 1]), Some(&4));
    assert_eq!(v.get(&[2, 0]), None);

    // Out-of-bounds layouts are rejected: max offset = 1 + 4 + 2 = 7 >= 6.
    assert!(matches!(
        ArrayView::from_slice_with_strides_and_offset(&data, &[2, 2], &[4, 2], 1),
        Err(ArrayError::OffsetOutOfBounds { .. })
    ));
    // Negative offsets are rejected.
    assert!(matches!(
        ArrayView::from_slice_with_strides_and_offset(&data, &[2], &[1], 6),
        Err(ArrayError::OffsetOutOfBounds { .. })
    ));
    // Negative stride underflow.
    assert!(matches!(
        ArrayView::from_slice_with_strides_and_offset(&data, &[3], &[-1], 1),
        Err(ArrayError::OffsetOutOfBounds { .. })
    ));

    // Valid strided subview: rows 0..2 of a 3x2, taking first column.
    let col = ArrayView::from_slice_with_strides(&data, &[3], &[2]).unwrap();
    assert_eq!(col.iter().copied().collect::<Vec<_>>(), vec![0, 2, 4]);
    let sub = ArrayView::from_slice_with_strides_and_offset(&data, &[2], &[2], 1).unwrap();
    assert_eq!(sub.iter().copied().collect::<Vec<_>>(), vec![1, 3]);

    // Negative stride.
    let rev = ArrayView::from_slice_with_strides_and_offset(&data, &[3], &[-1], 5).unwrap();
    assert_eq!(rev.iter().copied().collect::<Vec<_>>(), vec![5, 4, 3]);
    assert!(!rev.is_contiguous());

    // Zero stride broadcast view.
    let b = ArrayView::from_slice_with_strides(&data, &[2, 3], &[0, 1]).unwrap();
    assert_eq!(
        b.iter().copied().collect::<Vec<_>>(),
        vec![0, 1, 2, 0, 1, 2]
    );

    // Stride rank mismatch.
    assert_eq!(
        ArrayView::from_slice_with_strides(&data, &[2, 3], &[1]).unwrap_err(),
        ArrayError::StrideRankMismatch {
            shape_ndim: 2,
            strides_ndim: 1
        }
    );
}

#[test]
fn view_indexing_iteration_and_copy() {
    let data: Vec<i32> = (0..24).collect();
    let v = ArrayView::from_slice(&data, &[2, 3, 4]).unwrap();
    assert!(v.is_contiguous());
    assert_eq!(v.ndim(), 3);
    assert_eq!(v.len(), 24);
    assert_eq!(v.get(&[1, 2, 3]), Some(&23));
    assert_eq!(v.get(&[2, 0, 0]), None);
    assert_eq!(v.get(&[0, 0]), None);
    assert_eq!(v.get_flat(5), Some(&5));
    assert_eq!(v.get_flat(24), None);
    assert_eq!(v.iter().len(), 24);
    assert_eq!(v.iter().copied().collect::<Vec<_>>(), data);

    let mut out = [0i32; 24];
    assert_eq!(v.copy_into(&mut out).unwrap(), 24);
    assert_eq!(out.as_slice(), data.as_slice());
    assert!(v.eq_slice(&data));
    assert!(!v.eq_slice(&data[..23]));
    let mut small = [0i32; 2];
    assert_eq!(
        v.copy_into(&mut small).unwrap_err(),
        ArrayError::BufferTooSmall {
            needed: 24,
            actual: 2
        }
    );

    // Non-contiguous view: transpose of 2x3.
    let small_data = [1i32, 2, 3, 4, 5, 6];
    let m = ArrayView::from_slice(&small_data, &[2, 3]).unwrap();
    let t = m.transpose(&[1, 0]).unwrap();
    assert_eq!(t.shape().as_slice(), &[3, 2]);
    assert_eq!(t.strides().as_slice(), &[1, 3]);
    assert_eq!(t.get(&[2, 1]), Some(&6));
    assert_eq!(
        t.iter().copied().collect::<Vec<_>>(),
        vec![1, 4, 2, 5, 3, 6]
    );
    assert!(!t.is_contiguous());
    assert_eq!(
        t.transposed().iter().copied().collect::<Vec<_>>(),
        small_data
    );

    let swapped = m.swapaxes(0, 1).unwrap();
    assert_eq!(swapped.shape().as_slice(), &[3, 2]);
    assert_eq!(m.swapaxes(-1, -2).unwrap().shape().as_slice(), &[3, 2]);
    assert_eq!(
        m.swapaxes(0, 2).unwrap_err(),
        ArrayError::AxisOutOfBounds { axis: 2, ndim: 2 }
    );
    assert_eq!(m.transpose(&[0, 0]).unwrap_err(), ArrayError::InvalidAxes);
    assert_eq!(m.transpose(&[0]).unwrap_err(), ArrayError::InvalidAxes);
}

#[test]
fn empty_slice_and_scalar_indexing_plan() {
    let data: Vec<i32> = (0..6).collect();
    let v = ArrayView::from_slice(&data, &[6]).unwrap();
    let empty = v
        .slice(&[SliceSpec::slice(Some(10), Some(20), None)])
        .unwrap();
    assert_eq!(empty.shape().as_slice(), &[0]);
    assert_eq!(empty.len(), 0);
    assert_eq!(empty.iter().count(), 0);

    let neg_step_empty = v
        .slice(&[SliceSpec::slice(Some(1), Some(4), Some(-1))])
        .unwrap();
    assert_eq!(neg_step_empty.shape().as_slice(), &[0]);

    let scalar = v.slice(&[SliceSpec::index(2)]).unwrap();
    assert_eq!(scalar.shape().as_slice(), &[] as &[usize]);
    assert_eq!(scalar.scalar(), Some(&2));

    // Missing trailing axes become full slices.
    let m = ArrayView::from_slice(&data, &[2, 3]).unwrap();
    let row = m.slice(&[SliceSpec::index(1)]).unwrap();
    assert_eq!(row.shape().as_slice(), &[3]);
    assert_eq!(row.iter().copied().collect::<Vec<_>>(), vec![3, 4, 5]);
}

#[test]
fn reshape_contiguous_c_and_f() {
    let data: Vec<i32> = (0..6).collect();
    let v = ArrayView::from_slice(&data, &[2, 3]).unwrap();
    let r = v.reshape(&[3, 2]).unwrap();
    assert_eq!(r.shape().as_slice(), &[3, 2]);
    assert_eq!(r.strides().as_slice(), &[2, 1]);
    assert_eq!(r.get(&[2, 1]), Some(&5));
    assert!(r.is_contiguous());

    // Reshape to 0-d scalar and back.
    let scalar = ArrayView::from_slice(&data[..1], &[1])
        .unwrap()
        .reshape(&[])
        .unwrap();
    assert_eq!(scalar.scalar(), Some(&0));
    assert_eq!(scalar.reshape(&[1, 1]).unwrap().len(), 1);

    // Empty reshape preserves zero elements.
    let empty_data: [i32; 0] = [];
    let ev = ArrayView::from_slice(&empty_data, &[0, 3]).unwrap();
    let er = ev.reshape(&[2, 0, 1]).unwrap();
    assert_eq!(er.shape().as_slice(), &[2, 0, 1]);

    // Mismatched size.
    let err = v.reshape(&[4]).unwrap_err();
    assert_eq!(
        err,
        ArrayError::ReshapeMismatch {
            from_len: 6,
            to: Shape::from_slice(&[4]).unwrap()
        }
    );
    assert_eq!(
        err.to_string(),
        "cannot reshape array of size 6 into shape (4,)"
    );

    // Non-contiguous reverse cannot reshape without copying.
    let rev = v
        .slice(&[SliceSpec::stepped(-1), SliceSpec::full()])
        .unwrap();
    assert_eq!(rev.reshape(&[6]).unwrap_err(), ArrayError::NotContiguous);

    // Fortran-order contiguous view.
    let f_strides = Strides::f_order(&Shape::from_slice(&[2, 3]).unwrap()).unwrap();
    let f_view = ArrayView::from_slice_with_strides(&data, &[2, 3], f_strides.as_slice()).unwrap();
    assert!(f_view.is_f_contiguous());
    assert!(!f_view.is_c_contiguous());
    assert_eq!(f_view.get(&[1, 2]), Some(&5));
    let f_reshaped = f_view.reshape_order(&[3, 2], Order::F).unwrap();
    assert_eq!(f_reshaped.shape().as_slice(), &[3, 2]);
    assert_eq!(f_reshaped.strides().as_slice(), &[1, 3]);
    assert_eq!(f_reshaped.get(&[2, 1]), Some(&5));
}

#[test]
fn broadcast_shapes_rules_and_errors() {
    assert_eq!(broadcast_shape(&[2, 3], &[3]).unwrap().as_slice(), &[2, 3]);
    assert_eq!(broadcast_shape(&[], &[3]).unwrap().as_slice(), &[3]);
    assert_eq!(
        broadcast_shapes(&[&[2, 1, 3], &[1, 4, 1], &[4, 3]])
            .unwrap()
            .as_slice(),
        &[2, 4, 3]
    );
    assert_eq!(broadcast_shapes(&[&[0], &[1]]).unwrap().as_slice(), &[0]);
    assert!(broadcast_shapes(&[]).unwrap().is_scalar());

    assert_eq!(
        broadcast_shapes(&[&[2, 3], &[4]]).unwrap_err().to_string(),
        "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (2, 3) and arg 1 with shape (4,)."
    );
    assert_eq!(
        broadcast_shapes(&[&[3], &[2, 3], &[4]]).unwrap_err().to_string(),
        "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (3,) and arg 2 with shape (4,)."
    );
    assert_eq!(
        broadcast_shapes(&[&[0, 3], &[2, 3]]).unwrap_err().to_string(),
        "shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is between arg 0 with shape (0, 3) and arg 1 with shape (2, 3)."
    );
}

#[test]
fn broadcast_to_zero_stride_views() {
    let data = [1i32, 2, 3];
    let v = ArrayView::from_slice(&data, &[3]).unwrap();
    let b = v.broadcast_to(&[2, 3]).unwrap();
    assert_eq!(b.shape().as_slice(), &[2, 3]);
    assert_eq!(b.strides().as_slice(), &[0, 1]);
    assert_eq!(
        b.iter().copied().collect::<Vec<_>>(),
        vec![1, 2, 3, 1, 2, 3]
    );
    assert_eq!(b.get(&[1, 2]), Some(&3));

    let col_data = [7i32, 8];
    let col = ArrayView::from_slice(&col_data, &[2, 1]).unwrap();
    let b2 = col.broadcast_to(&[2, 3]).unwrap();
    assert_eq!(b2.strides().as_slice(), &[1, 0]);
    assert_eq!(
        b2.iter().copied().collect::<Vec<_>>(),
        vec![7, 7, 7, 8, 8, 8]
    );

    let scalar_data = [5i32];
    let scalar = ArrayView::from_slice(&scalar_data, &[]).unwrap();
    let b3 = scalar.broadcast_to(&[2, 2]).unwrap();
    assert_eq!(b3.iter().copied().collect::<Vec<_>>(), vec![5, 5, 5, 5]);

    let err = v.broadcast_to(&[2, 4]).unwrap_err();
    assert_eq!(
        err,
        ArrayError::CannotBroadcastTo {
            from: Shape::from_slice(&[3]).unwrap(),
            to: Shape::from_slice(&[2, 4]).unwrap()
        }
    );
}

#[test]
fn mutable_view_indexing_mutation_and_iteration() {
    let mut data: Vec<i32> = (0..12).collect();
    {
        let mut v = ArrayViewMut::from_slice(&mut data, &[3, 4]).unwrap();
        assert_eq!(v.get(&[1, 2]), Some(&6));
        *v.get_mut(&[1, 2]).unwrap() = 60;
        *v.get_flat_mut(0).unwrap() = -1;
        assert_eq!(v.get(&[1, 2]), Some(&60));
        assert_eq!(v.get_flat(0), Some(&-1));

        v.for_each_mut(|x| *x += 1);
        assert_eq!(
            v.iter().copied().collect::<Vec<_>>(),
            vec![0, 2, 3, 4, 5, 6, 61, 8, 9, 10, 11, 12]
        );

        let mut buf = [0i32; 12];
        v.copy_into(&mut buf).unwrap();
        assert!(v.eq_slice(&buf));

        v.fill(9);
        assert!(v.iter().all(|&x| x == 9));

        // Mutable reshape reborrow.
        {
            let mut r = v.reshape(&[2, 6]).unwrap();
            assert_eq!(r.shape().as_slice(), &[2, 6]);
            *r.get_mut(&[1, 5]).unwrap() = 42;
        }
        assert_eq!(v.get(&[2, 3]), Some(&42));
    }
    assert_eq!(data[0], 9);
    assert_eq!(*data.last().unwrap(), 42);
}

#[test]
fn mutable_negative_stride_view_roundtrip() {
    let mut data = [10i32, 20, 30, 40];
    {
        let mut v =
            ArrayViewMut::from_slice_with_strides_and_offset(&mut data, &[4], &[-1], 3).unwrap();
        assert_eq!(v.iter().copied().collect::<Vec<_>>(), vec![40, 30, 20, 10]);
        *v.get_mut(&[0]).unwrap() = 4;
        *v.get_mut(&[3]).unwrap() = 1;
    }
    assert_eq!(data, [1, 20, 30, 4]);
}

#[test]
fn assignment_errors_and_cast_helpers() {
    let mut dst_data = [0i32; 6];
    let src_data = [1i32, 2];
    let src = ArrayView::from_slice(&src_data, &[2]).unwrap();
    let mut dst = ArrayViewMut::from_slice(&mut dst_data, &[2, 3]).unwrap();
    let err = dst.copy_from(&src).unwrap_err();
    assert_eq!(
        err.to_string(),
        "could not broadcast input array from shape (2,) into shape (2,3)"
    );
    assert!(dst.iter().all(|&x| x == 0));

    // Cast fill: float64 into int32 truncates toward zero.
    dst.fill_cast(1.9f64).unwrap();
    assert!(dst.iter().all(|&x| x == 1));
    dst.fill_cast(-2.9f64).unwrap();
    assert!(dst.iter().all(|&x| x == -2));

    // Cast from bool to int.
    let bool_src = [true, false];
    let bv = ArrayView::from_slice(&bool_src, &[2]).unwrap();
    let mut tiny_data = [0i8; 2];
    let mut tiny = ArrayViewMut::from_slice(&mut tiny_data, &[2]).unwrap();
    tiny.assign_cast(&bv).unwrap();
    assert!(tiny.eq_slice(&[1, 0]));
}

#[test]
fn error_display_messages() {
    assert_eq!(
        ArrayError::TooManyIndices {
            ndim: 3,
            indexed: 4
        }
        .to_string(),
        "too many indices for array: array is 3-dimensional, but 4 were indexed"
    );
    assert_eq!(
        ArrayError::IndexOutOfBounds {
            index: -7,
            axis: 0,
            size: 6
        }
        .to_string(),
        "index -7 is out of bounds for axis 0 with size 6"
    );
    assert_eq!(
        ArrayError::SliceStepZero.to_string(),
        "slice step cannot be zero"
    );
    assert_eq!(
        ArrayError::AxisOutOfBounds { axis: 2, ndim: 2 }.to_string(),
        "axis 2 is out of bounds for array of dimension 2"
    );
    assert_eq!(
        ArrayError::MultipleEllipsis.to_string(),
        "an index can only have a single ellipsis ('...')"
    );
    assert_eq!(
        ArrayError::InvalidAxes.to_string(),
        "axes don't match array"
    );
    assert_eq!(
        ArrayError::ShapeOverflow.to_string(),
        "array shape is too large: element count overflows usize"
    );
}

#[test]
fn multiple_ellipsis_and_newaxis_errors() {
    let data = [1i32, 2, 3];
    let v = ArrayView::from_slice(&data, &[3]).unwrap();
    assert_eq!(
        v.slice(&[SliceSpec::Ellipsis, SliceSpec::Ellipsis])
            .unwrap_err(),
        ArrayError::MultipleEllipsis
    );
    // More consuming indices than rank.
    assert_eq!(
        v.slice(&[SliceSpec::full(), SliceSpec::full(),])
            .unwrap_err(),
        ArrayError::TooManyIndices {
            ndim: 1,
            indexed: 2
        }
    );
    // Newaxis does not consume an axis.
    let n = v
        .slice(&[SliceSpec::NewAxis, SliceSpec::full(), SliceSpec::NewAxis])
        .unwrap();
    assert_eq!(n.shape().as_slice(), &[1, 3, 1]);
    assert_eq!(n.get(&[0, 1, 0]), Some(&2));
}
