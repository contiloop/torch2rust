// SPDX-License-Identifier: BSD-3-Clause

//! Makes the calls of `aten_ops` and `gpu_ops` with tensors on the GPU and compares the results with
//! PyTorch. See `tests/parity/suites/gpu_aten_ops.py` for what counts as right.

#[path = "common/calls.rs"]
mod calls;
mod common;

use calls::families;
use torch2rust_parity::Suite;

torch2rust_parity::suite_cases! { aten, families, crate::common::gpu, gpu_aten_ops, variants computed }
torch2rust_parity::suite_cases! { gpu, families, crate::common::gpu, gpu_ops, }

#[test]
fn every_family_has_a_test() {
    for (suite, names) in [("gpu_aten_ops", gpu_aten_ops::NAMES), ("gpu_ops", gpu_ops::NAMES)] {
        assert!(Suite::load(suite).cases.iter().all(|case| names.contains(&case.name.as_str())));
    }
}

#[test]
fn rowwise_prune_uses_device_memory() {
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_c10::ScalarType;
    let Some(device) = common::gpu() else { return };
    let _guard = calls::turn();
    let weights = Tensor::from_slice(&[1., 2., 3., 4., 5., 6.], [3, 2]).to(ScalarType::Float);
    let mask = Tensor::from_slice(&[true, false, true], [3]);
    for dtype in [ScalarType::Int, ScalarType::Long] {
        let (rows, map) = ops::_rowwise_prune::call(&weights, &mask, dtype).unwrap();
        let (actual, indices) =
            ops::_rowwise_prune::call(&weights.to(device), &mask.to(device), dtype).unwrap();
        assert_eq!(actual.device(), device);
        assert_eq!(indices.device(), device);
        assert_eq!(indices.dtype(), dtype);
        assert_eq!(actual.to_vec::<f32>(), rows.to_vec::<f32>());
        assert_eq!(
            indices.to(ScalarType::Long).to_vec::<i64>(),
            map.to(ScalarType::Long).to_vec::<i64>()
        );
    }
}

#[test]
fn copy_from_and_resize_requires_mps() {
    use torch2rust_aten::{Tensor, functions};
    use torch2rust_c10::ErrorKind;

    let gpu = common::gpu();
    let _guard = calls::turn();
    let src = Tensor::from_slice(&[1.5f32, -2.25, 3.0, 4.0], [2, 2]).t();
    let dst = Tensor::from_slice(&[0f32], [1]);
    let unsupported = |input: &Tensor| {
        let error = functions::try__copy_from_and_resize(input, &dst).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotImplemented);
        assert!(error.message().contains("_copy_from_and_resize"));
        assert!(error.message().contains(&input.device().device_type().to_string()));
        assert!(error.message().contains("MPS"));
    };
    unsupported(&src);
    let Some(device) = gpu else { return };
    if device.is_cuda() {
        unsupported(&src.to(device));
        return;
    }
    let version = dst.version();
    let result = functions::_copy_from_and_resize(&src.to(device), &dst);
    assert!(result.is_same(&dst));
    assert_eq!(dst.version(), version);
    assert_eq!(dst.sizes(), src.sizes());
    assert_eq!(dst.to_vec::<f32>(), src.to_vec::<f32>());
}
