// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/GatedLinearUnit.cpp

use crate::native::{activation::activation_out, binary_ops::binary_op_shape};
use crate::scalar_ops::number_minus;
use crate::{StructuredOutputs, Tensor, TensorIterator, ops};
use torch2rust_c10::{Result, maybe_wrap_dim, torch_check};

fn halves(x: &Tensor, dim: i64) -> Result<(Tensor, Tensor)> {
    torch_check!(x.dim() > 0, "glu does not support 0-dimensional tensors");
    let dim = maybe_wrap_dim(dim, x.dim(), true)?;
    let len = x.try_size(dim)?;
    torch_check!(len % 2 == 0, "Halving dimension must be even, but dimension {dim} is size {len}");
    Ok((ops::narrow::call(x, dim, 0, len / 2)?, ops::narrow::call(x, dim, len / 2, len / 2)?))
}

pub fn glu_shape(outputs: &mut StructuredOutputs, x: &Tensor, dim: i64) -> Result<TensorIterator> {
    let (a, b) = halves(x, dim)?;
    binary_op_shape(outputs, &a, &b)
}

pub fn glu_backward(grad: &Tensor, x: &Tensor, dim: i64) -> Result<Tensor> {
    let (a, b) = halves(x, dim)?;
    let s = ops::sigmoid::call(&b)?;
    let da = grad.try_mul(&s)?;
    let db = da.try_mul(&a)?.try_mul(&number_minus(1.into(), &s)?)?;
    ops::cat::call(&[da, db], dim)
}

pub fn glu_backward_out(grad: &Tensor, x: &Tensor, dim: i64, out: &Tensor) -> Result<Tensor> {
    activation_out(&glu_backward(grad, x, dim)?, out)
}

pub fn glu_jvp(glu: &Tensor, x: &Tensor, dx: &Tensor, dim: i64) -> Result<Tensor> {
    let n = glu.try_size(dim)?;
    let b = ops::narrow::call(x, dim, n, n)?;
    let da = ops::narrow::call(dx, dim, 0, n)?;
    let db = ops::narrow::call(dx, dim, n, n)?;
    let s = ops::sigmoid::call(&b)?;
    da.try_mul(&s)?.try_add(&glu.try_mul(&db.try_sub(&s.try_mul(&db)?)?)?)
}

pub fn glu_backward_jvp(
    grad_x: &Tensor,
    grad_glu: &Tensor,
    x: &Tensor,
    dgrad_glu: &Tensor,
    dx: &Tensor,
    dim: i64,
) -> Result<Tensor> {
    let n = grad_glu.try_size(dim)?;
    let a = ops::narrow::call(x, dim, 0, n)?;
    let b = ops::narrow::call(x, dim, n, n)?;
    let da = ops::narrow::call(dx, dim, 0, n)?;
    let db = ops::narrow::call(dx, dim, n, n)?;
    let grad_a = ops::narrow::call(grad_x, dim, 0, n)?;
    let s = ops::sigmoid::call(&b)?;
    let y = a.try_mul(&s)?;
    let delta = db.try_sub(&db.try_mul(&s)?)?;
    let dga = dgrad_glu.try_mul(&s)?.try_add(&grad_a.try_mul(&delta)?)?;
    let change = da.try_sub(&da.try_mul(&s)?)?.try_sub(&y.try_mul(&delta)?)?;
    let dgb = dga.try_mul(&a.try_sub(&y)?)?.try_add(&grad_a.try_mul(&change)?)?;
    ops::cat::call(&[dga, dgb], dim)
}
