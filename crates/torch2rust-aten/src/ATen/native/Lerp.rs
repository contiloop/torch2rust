// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Lerp.h (missing: lerp, lerp_vec, which belong to the kernels)
//   ported  aten/src/ATen/native/Lerp.cpp

//! Linear interpolation.

use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig};
use torch2rust_c10::{Result, Scalar, torch_check};

fn check_dtype(self_: &Tensor, other: &Tensor, name: &str) -> Result<()> {
    torch_check!(
        self_.dtype() == other.dtype(),
        "expected dtype {} for `{name}` but got dtype {}",
        self_.dtype(),
        other.dtype()
    );
    Ok(())
}

pub fn lerp_tensor_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    end: &Tensor,
    weight: &Tensor,
) -> Result<TensorIterator> {
    check_dtype(self_, end, "end")?;
    let promote_weight = weight.dim() == 0;
    if !promote_weight {
        check_dtype(self_, weight, "weight")?;
    }
    TensorIteratorConfig::new()
        .allow_cpu_scalars(true)
        .promote_inputs_to_common_dtype(promote_weight)
        .enforce_safe_casting_to_output(promote_weight)
        .cast_common_dtype_to_outputs(promote_weight)
        .add_output(outputs.maybe_get_output(0))
        .add_const_input(self_)
        .add_const_input(end)
        .add_const_input(weight)
        .build_structured(outputs)
}

pub fn lerp_scalar_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    end: &Tensor,
    _weight: Scalar,
) -> Result<TensorIterator> {
    check_dtype(self_, end, "end")?;
    TensorIteratorConfig::binary_op(outputs.maybe_get_output(0), self_, end)
        .build_structured(outputs)
}
