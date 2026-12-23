// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/PointwiseOps.h
//   ported  aten/src/ATen/native/PointwiseOps.cpp

//! `addcmul` and `addcdiv`.

use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig};
use torch2rust_c10::{Result, Scalar, torch_check};

pub fn addcmul_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    tensor1: &Tensor,
    tensor2: &Tensor,
    _value: Scalar,
) -> Result<TensorIterator> {
    TensorIteratorConfig::ternary_op(outputs.maybe_get_output(0), self_, tensor1, tensor2)
        .allow_cpu_scalars(true)
        .build_structured(outputs)
}

pub fn addcdiv_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    tensor1: &Tensor,
    tensor2: &Tensor,
    _value: Scalar,
) -> Result<TensorIterator> {
    let is_integral = |tensor: &Tensor| tensor.dtype().is_integral_type(true);
    torch_check!(
        !(is_integral(tensor1) && is_integral(tensor2)),
        "Integer division with addcdiv is no longer supported, and in a future release addcdiv will \
         perform a true division of tensor1 and tensor2. The historic addcdiv behavior can be \
         implemented as (input + value * torch.trunc(tensor1 / tensor2)).to(input.dtype) for \
         integer inputs and as (input + value * tensor1 / tensor2) for float inputs."
    );
    TensorIteratorConfig::ternary_op(outputs.maybe_get_output(0), self_, tensor1, tensor2)
        .build_structured(outputs)
}
