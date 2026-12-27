// SPDX-License-Identifier: BSD-3-Clause

//! Compares thousands of operator calls with the reference PyTorch: the size, stride, offset and type
//! of every result, whether it shares memory with an argument, the kind of the error, and on the CPU
//! also the elements. See `tests/parity/suites/aten_ops.py`.

use torch2rust_parity::{aten_ops_tests, calls::AtenOps, reference};

aten_ops_tests!(reference::register, AtenOps { has_all_types: true });

#[test]
fn log_scan_rejects_wrong_output_before_resizing_or_writing() {
    use torch2rust_aten::{Tensor, ops};
    reference::register();
    let x = Tensor::from_slice(&[1.0f32; 12], [3, 4]);
    let out = Tensor::from_slice(&[true, false, true], [3]);
    let before = out.to_vec::<bool>();
    assert!(ops::_logcumsumexp_out::call(&x, -1, &out).is_err());
    assert_eq!(out.sizes().as_slice(), &[3]);
    assert_eq!(out.to_vec::<bool>(), before);
}

#[test]
fn dense_matmul_backward_reports_the_missing_nested_kernel() {
    use torch2rust_aten::{Tensor, ops};
    use torch2rust_c10::{DispatchKey, ErrorKind};
    reference::register();
    let x = Tensor::from_slice(&[1.0f32; 4], [2, 2]);
    let info = &ops::matmul_backward::INFO;
    assert!(info.kernels.contains(&DispatchKey::NestedTensorCPU));
    assert!(!info.kernels.contains(&DispatchKey::CPU));
    let error = ops::matmul_backward::call(&x, &x, &x, [true, false]).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
    assert!(error.message().contains("aten::matmul_backward"));
    assert!(error.message().contains("'CPU'"));
}

#[test]
fn qkv_rejects_short_bias_and_zero_heads_before_projection() {
    use torch2rust_aten::{Tensor, ops};
    reference::register();
    let x = Tensor::from_slice(&[1.0f32; 24], [1, 2, 12]);
    let bias = Tensor::from_slice(&[0.0f32; 12], [12]);
    // The upstream CPU stub receives the bias as a raw pointer, and division
    // by the head count precedes the divisibility check. Test only our guard.
    assert!(ops::_transform_bias_rescale_qkv::call(&x, &bias.narrow(0, 0, 11), 2).is_err());
    assert!(ops::_transform_bias_rescale_qkv::call(&x, &bias, 0).is_err());
}
