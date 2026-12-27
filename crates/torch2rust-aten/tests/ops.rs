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
