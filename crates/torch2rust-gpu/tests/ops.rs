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
