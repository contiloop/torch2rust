// SPDX-License-Identifier: BSD-3-Clause
use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_nn::{Forward, Hooked, Identity};

#[test]
fn forward_and_backward_replacements() {
    torch2rust_autograd::register();
    torch2rust_cpu::register();
    let layer = Hooked::new(Identity::new());
    let first = layer.register_forward_hook(Arc::new(|x| x.try_mul_scalar(2).map(Some)));
    let last = layer.register_backward_hook(Arc::new(|g| g.try_mul_scalar(3).map(Some)));
    let x = Tensor::from_slice(&[1.0f64, 2.], [2]).requires_grad_();
    let y = layer.forward(&x);
    assert_eq!(y.to_vec::<f64>(), x.mul_scalar(2).to_vec::<f64>());
    y.sum().backward();
    assert_eq!(x.grad().unwrap().to_vec::<f64>(), x.div(&x).mul_scalar(6).to_vec::<f64>());
    first.remove();
    last.remove();
    assert_eq!(layer.forward(&x).to_vec::<f64>(), x.to_vec::<f64>());
}
