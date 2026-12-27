// SPDX-License-Identifier: BSD-3-Clause

pub fn infinitely_differentiable_native_dropout_backward(
    grad: &Tensor,
    mask: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    grad.try_mul(&mask.try_to(grad.dtype())?.try_mul_scalar(scale)?)
}

pub fn native_dropout_double_backward(
    gg_i: &Tensor,
    grad: &Tensor,
    mask: &Tensor,
    scale: f64,
) -> Result<Tensor> {
    infinitely_differentiable_native_dropout_backward(&gg_i.try_to(grad.dtype())?, mask, scale)
}

pub fn _fused_dropout_backward(grad: &Tensor, mask: &Tensor, p: f64) -> Result<Tensor> {
    let scale = if p == 0.0 { 0.0 } else { 1.0 / p };
    grad.try_mul(&mask.try_to(grad.dtype())?)?.try_mul_scalar(scale)
}
