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
fn cuda_overlap_only_excuses_values_of_the_overlapping_result() {
    use serde_json::json;
    use torch2rust_parity::calls::Setting;
    let gpu = calls::Gpu(torch2rust_gpu::cuda::CUDA);
    let call = json!({"op":"add.out","args":{
        "self":{"size":[2],"stride":[1],"offset":0,"dtype":"int32"},
        "other":{"dtype":"int16"},"out":{"shares":"self"}
    }});
    let expected = json!({"results":[
        {"alias":"out","size":[2],"stride":[1],"offset":1,"is_same":true,"dtype":"int32","values":[1,2]},
        {"alias":null,"size":[2],"stride":[1],"offset":0,"dtype":"int32","values":[1,2]}
    ]});
    let mut actual = expected.clone();
    actual["results"][0]["values"] = json!([2, 1]);
    assert!(gpu.accepts(&call, &actual, &expected));
    for key in ["size", "stride", "offset", "alias", "is_same", "dtype"] {
        let mut wrong = actual.clone();
        wrong["results"][0][key] = json!(null);
        assert!(!gpu.accepts(&call, &wrong, &expected), "{key}");
    }
    let mut missing = actual.clone();
    missing["results"].as_array_mut().unwrap().pop();
    assert!(!gpu.accepts(&call, &missing, &expected));
    assert!(gpu.compares_strides(&call, &expected));
    let mut missing_values = actual.clone();
    missing_values["results"][1].as_object_mut().unwrap().remove("values");
    assert!(!gpu.accepts(&call, &missing_values, &expected));
    actual["results"][1]["values"] = json!([2, 1]);
    assert!(!gpu.accepts(&call, &actual, &expected));
    assert!(gpu.accepts(
        &call,
        &json!({"error":"RuntimeError","message":"single memory location"}),
        &expected
    ));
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

#[test]
fn interpolation_proof_rejects_wrong_values_and_metadata() {
    use serde_json::{Value, json};
    use torch2rust_parity::calls::{difference, run};
    let Some(device) = common::gpu() else { return };
    if device.is_cuda() {
        println!("skipped, requires MPS");
        return;
    }
    let _guard = calls::turn();
    let suite = Suite::load("gpu_ops");
    let case = suite.cases.iter().find(|case| case.name == "upsamplings").unwrap();
    let references: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
    let mut checked = 0;
    for (call, reference) in case.args["calls"].as_array().unwrap().iter().zip(references) {
        if !matches!(
            call["op"].as_str(),
            Some("upsample_bicubic2d_backward" | "upsample_trilinear3d_backward")
        ) || !matches!(
            call["args"]["grad_output"]["dtype"].as_str(),
            Some("float16" | "bfloat16")
        ) {
            continue;
        }
        let mut actual = run(call, device).unwrap();
        let compare = |result: &Value| difference(call, result, &reference, &calls::Gpu(device));
        assert_eq!(compare(&actual), None);
        let mut corrupt = actual.clone();
        corrupt["results"][0]["values"][0] = json!(4096.0);
        assert_eq!(compare(&corrupt).as_deref(), Some("values"));
        actual["results"][0]["offset"] = json!(-1);
        assert_eq!(compare(&actual).as_deref(), Some("offset"));
        assert_eq!(compare(&json!({"error":"RuntimeError"})).as_deref(), Some("unexpected error"));
        checked += 1;
    }
    assert!(checked > 0);
}

#[test]
fn nearest1d_out_preserves_every_gap_of_the_destination() {
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_c10::DeviceType;

    let Some(device) = common::gpu() else { return };
    let _guard = calls::turn();
    let data: Vec<f32> = (1..=48).map(|i| i as f32).collect();
    let source = Tensor::from_slice(&data, [2, 3, 8]).to(device);
    for exact in [false, true] {
        for backward in [false, true] {
            let before = vec![-1.0f32; 72];
            let storage = Tensor::from_slice(&before, [72]).to(device);
            let view = ops::as_strided::call(&storage, &[2, 3, 5], &[33, 11, 2], Some(1)).unwrap();
            let compute = |out: &Tensor| match (exact, backward) {
                (false, false) => ops::upsample_nearest1d_out::call(&source, &[5], None, out),
                (true, false) => ops::_upsample_nearest_exact1d_out::call(&source, &[5], None, out),
                (false, true) => ops::upsample_nearest1d_backward_grad_input::call(
                    &source,
                    &[8],
                    &[2, 3, 5],
                    None,
                    out,
                ),
                (true, true) => ops::_upsample_nearest_exact1d_backward_grad_input::call(
                    &source,
                    &[8],
                    &[2, 3, 5],
                    None,
                    out,
                ),
            };
            let packed = Tensor::from_slice(&[0f32; 30], [2, 3, 5]).to(device);
            let values = compute(&packed)
                .unwrap()
                .to(torch2rust_c10::Device::from(DeviceType::CPU))
                .to_vec::<f32>();
            let mut expected = before;
            for (i, value) in values.into_iter().enumerate() {
                expected[1 + i / 15 * 33 + i / 5 % 3 * 11 + i % 5 * 2] = value;
            }
            compute(&view).unwrap();
            assert_eq!(
                storage.to(torch2rust_c10::Device::from(DeviceType::CPU)).to_vec::<f32>(),
                expected
            );
        }
    }
}

/// The original CPU fallback dereferences host pointers, so never run it
/// with PyTorch GPU tensors. The Rust entry points use device operators.
#[test]
fn grid_fallback_uses_device_memory() {
    use torch2rust_aten::{Tensor, ops};
    let Some(device) = common::gpu() else { return };
    let _guard = calls::turn();
    let x = Tensor::from_slice(&(0..32).map(|v| v as f32).collect::<Vec<_>>(), [1, 2, 4, 4]);
    let grid = Tensor::from_slice(
        &[-0.375f32, 0.125, 0.625, -0.875, 0.25, 0.5, -0.25, -0.125],
        [1, 2, 2, 2],
    );
    let g = Tensor::from_slice(&[1f32, -2., 3., 4., -1., 2., 3., -4.], [1, 2, 2, 2]);
    let run = |x: &Tensor, grid: &Tensor, g: &Tensor| {
        let y = ops::_grid_sampler_2d_cpu_fallback::call(x, grid, 0, 0, false).unwrap();
        let (dx, dg) =
            ops::_grid_sampler_2d_cpu_fallback_backward::call(g, x, grid, 0, 0, false).unwrap();
        [y, dx, dg]
    };
    let expected = run(&x, &grid, &g);
    let actual = run(&x.to(device), &grid.to(device), &g.to(device));
    for (a, b) in actual.iter().zip(&expected) {
        assert_eq!(a.device(), device);
        assert_eq!(a.sizes(), b.sizes());
        assert_eq!(a.to_vec::<f32>(), b.to_vec::<f32>());
    }
}
