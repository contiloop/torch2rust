// SPDX-License-Identifier: BSD-3-Clause

//! How the CPU brings its kernels.

use torch2rust_aten::Tensor;
use torch2rust_aten::kernels::CpuKernels;
use torch2rust_c10::ErrorKind;

#[test]
fn registering_twice_does_no_harm() {
    torch2rust_cpu::register();
    torch2rust_cpu::register();
    let x = Tensor::from_slice(&[1f32, 2.0], [2]);
    assert_eq!((&x + &x).to_vec::<f32>(), [2.0, 4.0]);
}

#[test]
fn a_missing_kernel_says_so() {
    let x = Tensor::from_slice(&[1f32; 4], [2, 2]);
    let error = (CpuKernels::incomplete().mm_out)(&x, &x, &x).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
}
