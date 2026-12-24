// SPDX-License-Identifier: BSD-3-Clause

//! The helpers of the autograd kernels (`torch/csrc/autograd/VariableTypeUtils.h`).

use super::function::{Edge, Node};
use super::variable::{CreationMeta, View, ViewFunc, autograd_meta, gradient_edge};
use crate::aten::tensor::Tensor;
use std::sync::Arc;
use torch2rust_c10::{DimVector, GradMode, Result, ScalarType, torch_check, torch_error};

/// Whether the operator has to record what it does.
pub fn compute_requires_grad<'a>(tensors: impl IntoIterator<Item = Option<&'a Tensor>>) -> bool {
    GradMode::is_enabled() && tensors.into_iter().flatten().any(Tensor::requires_grad)
}

pub fn collect_next_edges<'a>(
    tensors: impl IntoIterator<Item = Option<&'a Tensor>>,
) -> Result<Vec<Option<Edge>>> {
    Ok(tensors.into_iter().map(|tensor| gradient_edge(tensor?)).collect())
}

/// Whether the tensor may change in place.
pub fn check_inplace(tensor: &Tensor, requires_grad: bool) -> Result<()> {
    if !requires_grad || !GradMode::is_enabled() || !tensor.requires_grad() {
        return Ok(());
    }
    let meta = autograd_meta(tensor);
    if let Some(View { creation_meta, .. }) = meta.view() {
        torch_check!(
            creation_meta == CreationMeta::Default,
            "Output of a function is a view and is being modified inplace, but it was created as \
             {creation_meta:?}."
        );
    }
    torch_check!(
        meta.grad_fn().is_some(),
        "a leaf Variable that requires grad is being used in an in-place operation."
    );
    Ok(())
}

pub fn check_no_requires_grad<'a>(
    tensors: impl IntoIterator<Item = Option<&'a Tensor>>,
    name: &str,
    fn_name: &str,
) -> Result<()> {
    torch_check!(
        !compute_requires_grad(tensors),
        "The function '{fn_name}' is not differentiable with respect to argument '{name}'. This \
         input cannot have requires_grad True."
    );
    Ok(())
}

pub fn throw_error_out_requires_grad(name: &str) -> Result<()> {
    Err(torch_error!(
        Runtime,
        "{name}(): functions with out=... arguments don't support automatic differentiation, but \
         one of the arguments requires grad."
    ))
}

pub fn throw_error_for_complex_autograd(tensor: &Tensor, name: &str) -> Result<()> {
    torch_check!(
        !(tensor.requires_grad() && tensor.dtype().is_complex_type()),
        "{name} does not support automatic differentiation for outputs with complex dtype."
    );
    Ok(())
}

/// The tensors that can have a gradient, with `None` in the place of the others.
pub fn only_differentiable<'a>(
    tensors: impl IntoIterator<Item = Option<&'a Tensor>>,
) -> impl Iterator<Item = Option<&'a Tensor>> {
    tensors.into_iter().map(|tensor| tensor.filter(|tensor| tensor.dtype().is_floating_type()))
}

/// Makes the node the function that computed these tensors.
pub fn set_history<'a>(
    outputs: impl IntoIterator<Item = Option<&'a Tensor>>,
    node: &Arc<dyn Node>,
) -> Result<()> {
    for output in outputs {
        let input_nr = node.base().add_input_metadata();
        if let Some(output) = output {
            autograd_meta(output).set_grad_fn(node, input_nr);
        }
    }
    Ok(())
}

/// Like `set_history`, for a tensor that changed in place. A view would have to tell its base,
/// which the fixture does not do.
pub fn rebase_history<'a>(
    outputs: impl IntoIterator<Item = Option<&'a Tensor>>,
    node: &Arc<dyn Node>,
) -> Result<()> {
    set_history(outputs, node)
}

pub fn increment_version(tensor: &Tensor) -> Result<()> {
    tensor.as_impl().bump_version()
}

/// Whether strides cannot describe the view, so that its base needs a function to repeat it. The
/// fixture always asks for the function, so that the tests can call it.
pub fn needs_view_func(_base: &Tensor, _has_metadata_change: bool) -> bool {
    true
}

/// Records of what a tensor is a view.
pub fn as_view(
    base: &Tensor,
    tensor: Tensor,
    is_bw_differentiable: bool,
    _is_fw_differentiable: bool,
    view_func: Option<ViewFunc>,
    creation_meta: CreationMeta,
) -> Result<Tensor> {
    if is_bw_differentiable {
        let root = autograd_meta(base).view().map_or_else(|| Clone::clone(base), |view| view.base);
        autograd_meta(&tensor).set_view(View { base: root, view_func, creation_meta });
    }
    Ok(tensor)
}

pub fn to_args_sizes(tensors: &[Tensor]) -> Vec<DimVector> {
    tensors.iter().map(Tensor::sizes).collect()
}

pub fn to_args_scalartypes(tensors: &[Tensor]) -> Vec<ScalarType> {
    tensors.iter().map(Tensor::dtype).collect()
}
