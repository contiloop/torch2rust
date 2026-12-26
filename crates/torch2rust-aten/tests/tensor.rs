// SPDX-License-Identifier: BSD-3-Clause

//! The handle: creation, access to data, sharing of memory and versions, conversion, indexing and
//! operators.

mod common;

use torch2rust_aten::{
    Ellipsis, NewAxis, Slice, Tensor, ToOpts, functions, ops, sum_to, tensor_indexing::TensorIndex,
};
use torch2rust_c10::{
    DeviceType, ErrorKind, InferenceMode, MemoryFormat, Result, Scalar, ScalarType, f16,
};

/// The numbers from 0 on.
fn arange(shape: &[i64]) -> Tensor {
    common::reference::register();
    let count: i64 = shape.iter().product();
    Tensor::from_vec((0..count).map(|x| x as f32).collect(), shape)
}

fn kind<T>(result: Result<T>) -> ErrorKind {
    match result {
        Ok(_) => panic!("the call must fail"),
        Err(error) => error.kind(),
    }
}

fn version(tensor: &Tensor) -> u32 {
    tensor.try_version().unwrap()
}

// Creation and access.

#[test]
fn data_goes_in_and_comes_out() {
    let x = arange(&[2, 3]);
    assert_eq!(&x.sizes()[..], [2, 3]);
    assert_eq!((x.dim(), x.numel(), x.dtype()), (2, 6, ScalarType::Float));
    assert_eq!((x.size(-1), kind(x.try_size(2))), (3, ErrorKind::Index));
    assert_eq!(x.to_vec::<f32>(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(x.t().to_vec::<f32>(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert_eq!(kind(Tensor::try_from_slice(&[1.0f32], [2])), ErrorKind::Runtime);
    assert_eq!(Tensor::from_slice(&[true, false], [2]).to_vec::<bool>(), [true, false]);
    assert_eq!(Tensor::from_slice::<f64>(&[], [0, 4]).to_vec::<f64>(), [0.0; 0]);
    assert_eq!(Tensor::from_slice(&[7i64], []).to_vec::<i64>(), [7]);
}

/// As an integer the step is 0. The original divides by it, which ends the process on x86.
#[test]
fn an_integer_range_needs_a_step_of_at_least_one() {
    common::reference::register();
    let range = |step: f64, dtype| {
        ops::arange_start_step::call(0.into(), 1.into(), step.into(), Some(dtype), None, None, None)
    };
    assert_eq!(kind(range(0.3, ScalarType::Long)), ErrorKind::Runtime);
    assert_eq!(range(0.3, ScalarType::Float).unwrap().numel(), 4);
}

#[test]
fn data_can_be_used_in_place() {
    let x = arange(&[4]);
    assert_eq!(x.with_data(|data: &[f32]| data.iter().sum::<f32>()), 6.0);
    let before = version(&x);
    x.with_data_mut(|data: &mut [f32]| data[0] = 9.0);
    assert_eq!((x.to_vec::<f32>()[0], version(&x)), (9.0, before + 1));
    // A contiguous part of the memory works too.
    let last = x.narrow(0, 2, 2);
    last.with_data_mut(|data: &mut [f32]| data.fill(-1.0));
    assert_eq!(x.to_vec::<f32>(), [9.0, 1.0, -1.0, -1.0]);
}

#[test]
fn data_access_has_conditions() {
    let x = arange(&[2, 3]);
    assert_eq!(kind(x.try_with_data(|_: &[f64]| ())), ErrorKind::Type);
    assert_eq!(kind(x.try_with_data_mut(|_: &mut [i32]| ())), ErrorKind::Type);
    assert_eq!(kind(x.try_to_vec::<f64>()), ErrorKind::Type);
    assert_eq!(kind(x.t().try_with_data(|_: &[f32]| ())), ErrorKind::Runtime);
    assert_eq!(kind(x.t().try_with_data_mut(|_: &mut [f32]| ())), ErrorKind::Runtime);
    let meta = x.to(DeviceType::Meta);
    assert_eq!(kind(meta.try_with_data(|_: &[f32]| ())), ErrorKind::Runtime);
    assert_eq!(kind(meta.try_to_vec::<f32>()), ErrorKind::NotImplemented);
}

/// The memory is locked while a closure uses it, so an operator that needs it fails.
#[test]
fn operators_cannot_use_a_tensor_whose_data_is_in_use() {
    let x = arange(&[4]);
    let view = x.narrow(0, 1, 2);
    x.with_data_mut(|_: &mut [f32]| {
        assert_eq!(kind(x.try_add(&x)), ErrorKind::Runtime);
        assert_eq!(kind(view.try_fill__scalar(1.0)), ErrorKind::Runtime);
        assert_eq!(kind(x.try_to_vec::<f32>()), ErrorKind::Runtime);
    });
    x.with_data(|_: &[f32]| {
        assert_eq!(kind(view.try_fill__scalar(1.0)), ErrorKind::Runtime);
        // Reading could wait for a writer that waits for this closure, so it fails as well.
        assert_eq!(kind(x.try_add(&x)), ErrorKind::Runtime);
    });
    assert_eq!(x.to_vec::<f32>(), [0.0, 1.0, 2.0, 3.0]);
}

/// Memory that was never written may hold bytes that are no `bool`.
#[test]
fn uninitialized_bool_tensors_can_be_used() {
    common::reference::register();
    let bytes = Tensor::from_slice(&[0u8, 7, 255, 1], [4]);
    let x = bytes.view_dtype(ScalarType::Bool);
    assert_eq!(x.to_vec::<bool>(), [false, true, true, true]);
    x.with_data_mut(|data: &mut [bool]| data[0] = true);
    assert_eq!(x.to_vec::<bool>(), [true; 4]);
}

#[test]
fn a_tensor_is_a_handle() {
    let x = arange(&[2]);
    let (handle, same, copy) = (Clone::clone(&x), x.shallow_clone(), x.clone());
    assert!(handle.is_same(&x) && same.is_same(&x));
    assert!(!copy.is_same(&x) && !copy.is_alias_of(&x));
    x.with_data_mut(|data: &mut [f32]| data[0] = 5.0);
    assert_eq!(handle.to_vec::<f32>(), [5.0, 1.0]);
    assert_eq!(copy.to_vec::<f32>(), [0.0, 1.0]);
    assert!(format!("{x:?}").contains("[2]"));
}

// Views.

#[test]
fn views_share_memory_in_both_directions() {
    let x = arange(&[2, 3, 4]);
    let views = [
        x.view([6, 4]),
        x.permute([2, 0, 1]),
        x.transpose(0, 2),
        x.select(1, 2),
        ops::slice::call(&x, 2, Some(1), None, 2).unwrap(),
        x.narrow(0, 1, 1),
        x.unsqueeze(0),
        x.diagonal(),
        x.unfold(2, 2, 1),
        x.reshape([24]),
        x.flatten(),
        x.alias(),
        x.detach(),
        ops::as_strided::call(&x, &[2, 2], &[12, 1], Some(3)).unwrap(),
        x.expand([2, 2, 3, 4]),
        x.split(1).remove(1),
        x.unbind().remove(1),
        x.chunk(2).remove(1),
    ];
    for view in &views {
        assert!(view.is_alias_of(&x) && !view.is_same(&x));
        view.fill_or_set(-7.0);
        let data = x.to_vec::<f32>();
        assert_eq!(data[view.storage_offset() as usize], -7.0, "{view:?}");
        x.with_data_mut(|data: &mut [f32]| {
            data.iter_mut().enumerate().for_each(|(i, x)| *x = i as f32);
        });
        assert_eq!(view.reshape([-1]).to_vec::<f32>()[0], view.storage_offset() as f32);
    }
}

/// `fill_` on views whose elements overlap is an error, so those are changed through one element.
trait FillOrSet {
    fn fill_or_set(&self, value: f32);
}

impl FillOrSet for Tensor {
    fn fill_or_set(&self, value: f32) {
        if self.try_fill__scalar(value).is_err() {
            let mut first = self.shallow_clone();
            while first.dim() > 0 {
                first = first.select(0, 0);
            }
            first.fill__scalar(value);
        }
    }
}

#[test]
fn views_count_changes_together() {
    let x = arange(&[2, 3]);
    let (view, detached, data) = (x.view([3, 2]), x.detach(), x.try_data().unwrap());
    let before = version(&x);
    view.with_data_mut(|_: &mut [f32]| ());
    assert_eq!([version(&x), version(&view), version(&detached)], [before + 1; 3]);
    detached.with_data_mut(|_: &mut [f32]| ());
    assert_eq!([version(&x), version(&view)], [before + 2; 2]);
    // `x.data` is meant for changes that autograd does not see.
    let own = version(&data);
    data.with_data_mut(|data: &mut [f32]| data[0] = 4.0);
    assert_eq!((version(&data), version(&x)), (own + 1, before + 2));
    assert_eq!(x.to_vec::<f32>()[0], 4.0);
    // A copy starts anew.
    assert_eq!(version(&x.clone()), 0);
}

/// Tensors from inference mode count no changes, and can only be changed inside of it.
#[test]
fn inference_tensors_have_no_version() {
    let outside = arange(&[2]);
    let mode = InferenceMode::new(true);
    let x = arange(&[2]);
    x.view([2, 1]).add_(&x.view([2, 1]));
    x.with_data_mut(|data: &mut [f32]| data[0] = 7.0);
    outside.add_(&x);
    drop(mode);
    assert_eq!((x.to_vec::<f32>(), outside.to_vec::<f32>()), (vec![7.0, 2.0], vec![7.0, 3.0]));
    assert_eq!(kind(x.try_version()), ErrorKind::Runtime);
    assert_eq!(kind(x.try_with_data_mut(|_: &mut [f32]| ())), ErrorKind::Runtime);
    assert_eq!((&x + &outside).to_vec::<f32>(), [14.0, 5.0]);
    assert!(outside.try_version().is_ok() && (&x + 1.0).try_version().is_ok());
}

#[test]
fn views_have_conditions() {
    let x = arange(&[2, 3]);
    assert_eq!(kind(x.t().try_view([6])), ErrorKind::Runtime);
    assert_eq!(kind(x.try_view([4])), ErrorKind::Runtime);
    assert_eq!(kind(x.try_select(2, 0)), ErrorKind::Index);
    assert_eq!(kind(x.try_as_strided([7], [1])), ErrorKind::Runtime);
    assert_eq!(x.t().reshape([6]).to_vec::<f32>(), [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]);
    assert!(!x.t().reshape([6]).is_alias_of(&x));
}

#[test]
fn set_data_replaces_the_memory() {
    let (x, y) = (arange(&[2]), arange(&[3]));
    x.try_set_data(&y).unwrap();
    assert!(x.is_alias_of(&y) && !x.is_same(&y));
    assert_eq!(&x.sizes()[..], [3]);
}

#[test]
fn resizing_keeps_the_elements() {
    let x = arange(&[4]);
    x.resize_([2, 3]);
    assert_eq!(x.to_vec::<f32>()[..4], [0.0, 1.0, 2.0, 3.0]);
    let view = arange(&[4]).narrow(0, 2, 2);
    view.resize_([1]);
    assert_eq!(view.to_vec::<f32>(), [2.0]);
}

/// The gradient of a broadcast tensor gets its shape back.
#[test]
fn sum_to_undoes_broadcasting() {
    let x = arange(&[2, 3]);
    let sum = |shape: &[i64]| sum_to(&x, shape).unwrap();
    assert!(sum(&[2, 3]).is_same(&x));
    assert_eq!(sum(&[3]).to_vec::<f32>(), [3.0, 5.0, 7.0]);
    assert_eq!(
        (sum(&[2, 1]).to_vec::<f32>(), &sum(&[2, 1]).sizes()[..]),
        (vec![3.0, 12.0], &[2, 1][..])
    );
    assert_eq!(&sum(&[1, 3]).sizes()[..], [1, 3]);
    assert_eq!(sum(&[]).to_vec::<f32>(), [15.0]);
}

// Conversion.

#[test]
fn to_converts_types_and_devices() {
    let x = arange(&[2]);
    assert!(x.to(ScalarType::Float).is_same(&x) && x.to(DeviceType::CPU).is_same(&x));
    assert_eq!(x.to(ScalarType::Double).to_vec::<f64>(), [0.0, 1.0]);
    assert_eq!(x.to((DeviceType::CPU, ScalarType::Long)).to_vec::<i64>(), [0, 1]);
    assert_eq!(x.to((ScalarType::Bool, DeviceType::CPU)).to_vec::<bool>(), [false, true]);
    assert_eq!(x.to(&x.to(ScalarType::Int)).to_vec::<i32>(), [0, 1]);
    assert_eq!(x.to(ScalarType::Half).to_vec::<f16>(), [f16::ZERO, f16::ONE]);
    let copy = x.to_opts(ScalarType::Float, ToOpts { copy: true, ..ToOpts::default() });
    assert!(!copy.is_alias_of(&x));
    assert!(x.cpu().is_same(&x));

    let meta = x.to(DeviceType::Meta);
    assert!(meta.is_meta() && !meta.is_cpu());
    assert_eq!(kind(meta.try_to(DeviceType::CPU)), ErrorKind::NotImplemented);
    assert_eq!(kind(x.try_to(DeviceType::MPS)), ErrorKind::NotImplemented);
    assert_eq!(kind(x.try_add(&meta)), ErrorKind::Runtime);
}

#[test]
fn reduced_precision_integer_and_complex_storage() {
    let x = arange(&[2]).to(ScalarType::Half);
    assert_eq!(x.to(ScalarType::Float).to_vec::<f32>(), [0.0, 1.0]);
    assert!(x.view([2, 1]).is_alias_of(&x));
    for dtype in [
        ScalarType::Short,
        ScalarType::Char,
        ScalarType::UInt16,
        ScalarType::UInt32,
        ScalarType::UInt64,
        ScalarType::ComplexHalf,
        ScalarType::ComplexFloat,
        ScalarType::ComplexDouble,
    ] {
        assert_eq!(
            ops::empty::call(&[2], Some(dtype), None, None, None, None).unwrap().dtype(),
            dtype
        );
    }
}

#[test]
fn item_reads_one_number() {
    assert_eq!(arange(&[2]).select(0, 1).item(), Scalar::Double(1.0));
    assert_eq!(Tensor::from_slice(&[3i64], [1, 1]).item(), Scalar::Long(3));
    assert_eq!(Tensor::from_slice(&[true], []).item(), Scalar::Bool(true));
    assert_eq!(kind(arange(&[2]).try_item()), ErrorKind::Runtime);
    assert_eq!(kind(arange(&[1]).to(DeviceType::Meta).try_item()), ErrorKind::Runtime);
}

#[test]
fn contiguous_and_clone_keep_or_change_the_layout() {
    let x = arange(&[2, 3]);
    assert!(x.contiguous().is_same(&x));
    let y = x.t();
    assert!(!y.contiguous().is_alias_of(&x));
    assert_eq!(&y.contiguous().strides()[..], [2, 1]);
    assert_eq!(&y.clone().strides()[..], [1, 3]);
    assert_eq!(
        &ops::clone::call(&y, Some(MemoryFormat::Contiguous)).unwrap().strides()[..],
        [2, 1]
    );
}

// Indexing.

#[test]
fn indices_select_like_in_python() {
    let x = arange(&[3, 4]);
    let row = |values: [f32; 4]| values.to_vec();
    assert_eq!(x.i(1).to_vec::<f32>(), row([4.0, 5.0, 6.0, 7.0]));
    assert_eq!(x.i(-1).to_vec::<f32>(), row([8.0, 9.0, 10.0, 11.0]));
    assert_eq!(x.i((1, 2)).item(), Scalar::Double(6.0));
    assert_eq!(x.i((.., -1)).to_vec::<f32>(), [3.0, 7.0, 11.0]);
    assert_eq!(x.i((1.., ..2)).to_vec::<f32>(), [4.0, 5.0, 8.0, 9.0]);
    assert_eq!(x.i((1..=1, 1..=2)).to_vec::<f32>(), [5.0, 6.0]);
    assert_eq!(x.i((0, ..=-1)).to_vec::<f32>(), row([0.0, 1.0, 2.0, 3.0]));
    assert_eq!(x.i((0, -2..)).to_vec::<f32>(), [2.0, 3.0]);
    assert_eq!(x.i((Ellipsis, 0)).to_vec::<f32>(), [0.0, 4.0, 8.0]);
    let steps = Slice::new(None, None, Some(2));
    assert_eq!(x.i((steps, 0)).to_vec::<f32>(), [0.0, 8.0]);
    assert_eq!(&x.i((NewAxis, 0, .., NewAxis)).sizes()[..], [1, 4, 1]);
    assert_eq!(&x.i(true).sizes()[..], [1, 3, 4]);
    assert_eq!(&x.i(false).sizes()[..], [0, 3, 4]);
    let list = vec![TensorIndex::from(0), TensorIndex::from(1)];
    assert_eq!(x.i(list).item(), Scalar::Double(1.0));

    assert!(x.i((1.., ..2)).is_alias_of(&x));
    assert!(x.i(..).is_alias_of(&x) && !x.i(..).is_same(&x));
}

#[test]
fn tensors_select_copies() {
    let x = arange(&[3, 4]);
    let index = Tensor::from_slice(&[2i64, 0], [2]);
    assert_eq!(x.i((&index, 0)).to_vec::<f32>(), [8.0, 0.0]);
    assert_eq!(x.i((.., &index)).to_vec::<f32>(), [2.0, 0.0, 6.0, 4.0, 10.0, 8.0]);
    assert_eq!(x.i((&index, &index)).to_vec::<f32>(), [10.0, 0.0]);
    let mask = x.gt_scalar(8.5);
    assert_eq!(x.i(&mask).to_vec::<f32>(), [9.0, 10.0, 11.0]);
    assert!(!x.i(&mask).is_alias_of(&x));
    // A tensor without dimensions is a number.
    assert!(x.i(&Tensor::from_slice(&[1i64], [])).is_alias_of(&x));
}

#[test]
fn indices_can_be_assigned() {
    let x = arange(&[2, 3]);
    x.i_put_((0, 1..), 9.0);
    assert_eq!(x.to_vec::<f32>(), [0.0, 9.0, 9.0, 3.0, 4.0, 5.0]);
    x.i_put_(1, &Tensor::from_slice(&[1i64, 2, 3], [1, 1, 3]));
    assert_eq!(x.to_vec::<f32>(), [0.0, 9.0, 9.0, 1.0, 2.0, 3.0]);
    x.i_put_(&x.gt_scalar(8.0), 0);
    assert_eq!(x.to_vec::<f32>(), [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);
    let index = Tensor::from_slice(&[0i64, 2], [2]);
    x.i_put_((.., &index), &Tensor::from_slice(&[7.0f32, 8.0], [2]));
    assert_eq!(x.to_vec::<f32>(), [7.0, 0.0, 8.0, 7.0, 2.0, 8.0]);
}

#[test]
fn wrong_indices_fail() {
    let x = arange(&[2, 3]);
    assert_eq!(kind(x.try_i(2)), ErrorKind::Index);
    assert_eq!(kind(x.try_i((0, 0, 0))), ErrorKind::Index);
    assert_eq!(kind(x.try_i(Slice::new(None, None, Some(-1)))), ErrorKind::Value);
    assert_eq!(kind(x.i((0, 0)).try_i(0)), ErrorKind::Index);
    assert_eq!(kind(x.try_i(&Tensor::from_slice(&[5i64], [1]))), ErrorKind::Index);
    assert_eq!(kind(x.try_i(&x)), ErrorKind::Index);
    assert_eq!(kind(x.try_i_put_(0, &arange(&[2]))), ErrorKind::Runtime);
}

// Operators.

#[test]
fn operators_take_tensors_and_numbers() {
    let (x, y) = (arange(&[2]), Tensor::from_slice(&[2.0f32, 4.0], [2]));
    let values = |tensor: Tensor| tensor.to_vec::<f32>();
    assert_eq!(values(&x + &y), [2.0, 5.0]);
    assert_eq!(values(&x - &y), [-2.0, -3.0]);
    assert_eq!(values(&x * &y), [0.0, 4.0]);
    assert_eq!(values(&x / &y), [0.0, 0.25]);
    assert_eq!(values(-&y), [-2.0, -4.0]);
    assert_eq!(values((&x + 1.0) * 2 - &y), [0.0, 0.0]);
    assert_eq!(values(1.0 - &x), [1.0, 0.0]);
    assert_eq!(values(8.0 / &y), [4.0, 2.0]);
    assert_eq!(values(2 * &x + 3), [3.0, 5.0]);
    assert_eq!(values(2.0 + (x.shallow_clone() + y.shallow_clone())), [4.0, 7.0]);
    // A number does not make the type of a tensor wider, but its category can.
    let integers = Tensor::from_slice(&[1i32, 2], [2]);
    assert_eq!((&integers + 1).dtype(), ScalarType::Int);
    assert_eq!((&integers + 1.5).dtype(), ScalarType::Float);
    assert_eq!((1.5 - &integers).dtype(), ScalarType::Float);
    assert_eq!((1 / &integers).dtype(), ScalarType::Float);
}

/// As in PyTorch, where the number is first converted to the type of the tensor.
#[test]
fn numbers_wrap_around_in_small_integer_types() {
    common::reference::register();
    let x = Tensor::from_slice(&[1u8, 2], [2]);
    assert_eq!((&x + 300).to_vec::<u8>(), [45, 46]);
    assert_eq!((&x + Tensor::from_slice(&[-1i64], [])).to_vec::<u8>(), [0, 1]);
    assert_eq!((&x + Tensor::from_slice(&[300i64], [1])).to_vec::<i64>(), [301, 302]);
}

/// The number takes the type of the tensor before the loops, which must not change a result or fail
/// where a conversion of a tensor does not. The expected values are those of PyTorch.
#[test]
fn numbers_take_the_type_of_a_floating_tensor() {
    let x = arange(&[2]);
    assert_eq!((&x + 0.1).to_vec::<f32>(), [0.1f32, 1.0 + 0.1f32]);
    assert_eq!((&x + 1e300).to_vec::<f32>(), [f32::INFINITY; 2]);
    assert_eq!((&x + (1i64 << 24) + 1).to_vec::<f32>(), [16_777_216.0, 16_777_216.0]);
    assert_eq!((1.0 - &x).to_vec::<f32>(), [1.0, 0.0]);
    let wide = x.to(ScalarType::Double);
    assert_eq!((&wide + 0.1).to_vec::<f64>(), [0.1, 1.1]);
    assert_eq!(x.lt_scalar(0.1).to_vec::<bool>(), [true, false]);
    assert_eq!(kind(ops::sub_scalar::call(&x, true.into(), 1.into())), ErrorKind::Runtime);
    // Integers and half precision keep the way through the common type.
    let whole = x.to(ScalarType::Int);
    assert_eq!((&whole + 0.5).dtype(), ScalarType::Float);
    assert_eq!((&whole + 1).dtype(), ScalarType::Int);
    // Without dimensions, the tensor still decides against the number.
    let single = Tensor::from_slice(&[1f32], []);
    assert_eq!((&single * 0.1).dtype(), ScalarType::Float);
}

#[test]
fn assignment_operators_change_every_handle() {
    let mut x = arange(&[2]);
    let (handle, view) = (x.shallow_clone(), x.view([2, 1]));
    x += &handle;
    x += 1.0;
    x *= 2.0;
    x -= 2;
    x /= Tensor::from_slice(&[2.0f32], [1]);
    assert_eq!(view.to_vec::<f32>(), [0.0, 2.0]);
    assert!(handle.is_same(&x));
}

#[test]
#[should_panic(expected = "must match the size of tensor b")]
fn operators_panic_with_the_message_of_the_error() {
    let _ = arange(&[2]) + arange(&[3]);
}

/// The suite leaves out calls of `index_select` without elements to select from.
#[test]
fn nothing_can_be_selected_from_an_empty_dimension() {
    common::reference::register();
    let (x, index) = (functions::zeros([2, 0, 3]), Tensor::from_slice(&[0i64], [1]));
    let error = x.try_index_select(1, &index).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime);
    assert_eq!(*x.index_select(0, &index).sizes(), [1, 0, 3]);
}

#[test]
fn an_unsafe_view_has_a_version_of_its_own() {
    let x = arange(&[2, 3]);
    let (view, copy) = (x.view([6]), ops::_unsafe_view::call(&x, &[6]).unwrap());
    x.with_data_mut(|data: &mut [f32]| data[0] = 5.0);
    assert_eq!((version(&x), version(&view), version(&copy)), (1, 1, 0));
    assert!(copy.is_alias_of(&x));
}

#[test]
fn remainder_traits_use_the_same_overloads_as_the_named_functions() {
    common::reference::register();
    let mut a = Tensor::from_slice(&[-7i64, 7, -7, 7], [4]);
    let b = Tensor::from_slice(&[3i64, -3, -3, 3], [4]);
    let expected = a.remainder(&b);
    assert!((&a % &b).equal(&expected));
    assert!((&a % -3).equal(&a.remainder_scalar(-3)));
    assert!((-7i64 % &b).equal(&functions::remainder_scalar_tensor(-7, &b)));
    let alias = a.shallow_clone();
    let initial = version(&a);
    a %= &b;
    assert!(alias.is_same(&a));
    assert!(alias.equal(&expected));
    assert_eq!(version(&a), initial + 1);
}
