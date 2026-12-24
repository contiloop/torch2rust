// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/functions/utils.h (missing: wrap_outputs)
//   partial torch/csrc/autograd/functions/utils.cpp (missing: wrap_outputs)

//! Helpers of the nodes.

use crate::edge::Edge;
use crate::function::{Node, VariableList};
use crate::variable::set_gradient_edge;
use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_c10::{GradMode, Result, ScalarType, torch_check};

/// `isDifferentiableType`: whether tensors of this type can have a gradient.
pub fn is_differentiable_type(dtype: ScalarType) -> bool {
    dtype.is_floating_type() || dtype.is_complex_type()
}

/// Checks how many gradients a node got.
pub fn check_input_variables(name: &str, inputs: &VariableList, count: usize) -> Result<()> {
    torch_check!(
        inputs.len() == count,
        "{name}: expected {count} arguments (got {})",
        inputs.len()
    );
    Ok(())
}

/// Whether the operator has to record what it does.
pub fn compute_requires_grad<'a>(tensors: impl IntoIterator<Item = Option<&'a Tensor>>) -> bool {
    GradMode::is_enabled() && tensors.into_iter().flatten().any(Tensor::requires_grad)
}

/// Makes the node the one that computed these tensors.
pub fn set_history<'a>(
    outputs: impl IntoIterator<Item = Option<&'a Tensor>, IntoIter: Clone>,
    grad_fn: &Arc<dyn Node>,
) -> Result<()> {
    let outputs = outputs.into_iter();
    grad_fn.base().set_input_metadata(outputs.clone());
    for (output_nr, (output, metadata)) in outputs.zip(grad_fn.base().input_metadata()).enumerate()
    {
        let (Some(output), Some(metadata)) = (output, metadata) else { continue };
        torch_check!(
            is_differentiable_type(metadata.dtype()),
            "Autograd not support dtype: {}",
            metadata.dtype()
        );
        set_gradient_edge(output, Edge::new(grad_fn.clone(), output_nr as u32))?;
    }
    Ok(())
}
