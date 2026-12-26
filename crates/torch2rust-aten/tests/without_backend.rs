// SPDX-License-Identifier: BSD-3-Clause

//! What works before any backend is registered: tensors without memory, and errors that say what is
//! missing. No test here may register a backend.

use std::collections::BTreeSet;
use torch2rust_aten::kernels::CompositeExplicitAutogradKernels;
use torch2rust_aten::{BackwardOpts, Tensor, functions, ops, synchronize};
use torch2rust_c10::{Device, DeviceType, ErrorKind, Result, ScalarType};

fn error<T>(result: Result<T>) -> torch2rust_c10::Error {
    match result {
        Ok(_) => panic!("the call must fail"),
        Err(error) => error,
    }
}

#[test]
fn a_missing_kernel_is_an_error_with_the_operator_and_the_device() {
    let x = Tensor::from_slice(&[1f32, 2.0], [2]);
    let error = error(x.try_add(&x));
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    let message = error.message();
    assert!(message.contains("aten::add") && message.contains("'cpu'"), "{message}");
}

#[test]
fn tensors_without_memory_need_no_backend() {
    let x = functions::empty_opts(
        [2, 3],
        torch2rust_aten::options::EmptyOpts {
            device: Some(DeviceType::Meta.into()),
            ..Default::default()
        },
    );
    assert_eq!(&x.matmul(&x.t()).sum().sizes()[..], []);
    assert_eq!(&(&x + &x.select(0, 0)).sizes()[..], [2, 3]);
    assert!(x.is_meta() && x.add_(&x).is_same(&x));
    let copy = x.try_to(DeviceType::CPU);
    assert_eq!(error(copy).kind(), ErrorKind::NotImplemented);
}

#[test]
fn devices_without_a_backend_are_reported() {
    let x = Tensor::from_slice(&[1f32], [1]);
    for device in [Device::new(DeviceType::MPS, 0), Device::from(DeviceType::CUDA)] {
        let error = error(x.try_to(device));
        assert_eq!(error.kind(), ErrorKind::NotImplemented);
        assert!(error.message().contains(&device.device_type().to_string()), "{error}");
        assert_eq!(self::error(synchronize(device)).kind(), ErrorKind::NotImplemented);
    }
    assert!(synchronize(DeviceType::CPU.into()).is_ok());
}

#[test]
fn autograd_is_reported_as_missing() {
    let x = Tensor::from_slice(&[1f32], [1]);
    assert!(x.is_leaf() && !x.is_view() && !x.requires_grad() && x.grad().is_none());
    assert!(x.try_grad_fn().unwrap().is_none());
    let opts = BackwardOpts { create_graph: true, ..BackwardOpts::default() };
    let results = [
        x.try_backward(),
        x.try_backward_opts(opts),
        x.try_retain_grad(),
        x.try_requires_grad_().map(drop),
    ];
    for result in results {
        let error = error(result);
        assert_eq!(error.kind(), ErrorKind::Runtime);
        assert!(error.message().contains("autograd"), "{error}");
    }
}

/// A backend can leave operators out while it is being written.
#[test]
fn incomplete_operators_say_so() {
    let x = Tensor::from_slice(&[1f32; 4], [2, 2]);
    let kernels = CompositeExplicitAutogradKernels::incomplete();
    let error = error((kernels.abs)(&x));
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    assert!(error.message().contains("aten::abs"), "{error}");
}

#[test]
fn the_table_of_operators_is_complete() {
    let names: BTreeSet<&str> = ops::OPERATORS.iter().map(|info| info.name).collect();
    assert_eq!(names.len(), ops::OPERATORS.len());
    assert!(names.contains("add.Tensor") && names.contains("_local_scalar_dense"));
}

#[test]
fn unsupported_types_are_reported_when_a_tensor_is_made() {
    let empty = |dtype| {
        ops::empty::call(&[1], Some(dtype), None, Some(DeviceType::Meta.into()), None, None)
    };
    assert!(empty(ScalarType::Half).is_ok());
    assert!(empty(ScalarType::ComplexFloat).is_ok());
    assert_eq!(error(empty(ScalarType::Float8_e5m2)).kind(), ErrorKind::NotImplemented);
}
