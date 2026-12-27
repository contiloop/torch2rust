// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_aten::{Tensor, ops};
use torch2rust_parity::reference;

#[test]
fn reject_invalid_weight_norm_buffers_before_arithmetic() {
    reference::register();
    // Never exercise these inputs on the upstream CPU kernel. It divides by
    // the axis length and indexes g and the saved norms using v's extent.
    let v = Tensor::from_slice(&[1f32; 6], [2, 3]);
    let g = Tensor::from_slice(&[1f32; 2], [2, 1]);
    let short = Tensor::from_slice(&[1f32], [1]);
    let empty = Tensor::from_slice(&[] as &[f32], [0, 3]);
    assert!(ops::_weight_norm_interface::call(&empty, &g, 0).is_err());
    assert!(ops::_weight_norm_interface::call(&v, &short, 0).is_err());
    assert!(ops::_weight_norm_interface_backward::call(&v, &v, &g, &short, 0).is_err());
    assert!(ops::_weight_norm_interface_backward::call(&short, &v, &g, &g, 0).is_err());
}
