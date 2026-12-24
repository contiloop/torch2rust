// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/VariableTypeUtils.h (missing: forward gradients, reverse view functions, isFwGradDefined, run_jit_decomposition_with_args_for_jvp)

//! What the kernels of autograd do besides computing.

use crate::edge::{Edge, EdgeList};
use crate::function::Node;
use crate::functions::utils::is_differentiable_type;
pub(crate) use crate::functions::utils::{compute_requires_grad, set_history};
use crate::variable::{self, CreationMeta, ViewFunc, check_view_on_rebase, is_leaf, view_info};
use std::sync::Arc;
use torch2rust_aten::Tensor;
use torch2rust_c10::{DimVector, GradMode, Result, ScalarType, torch_check, torch_error};

/// The edges to the arguments of an operator.
pub(crate) fn collect_next_edges<'a>(
    tensors: impl IntoIterator<Item = Option<&'a Tensor>>,
) -> Result<EdgeList> {
    let edge = |tensor: Option<&Tensor>| tensor.map_or(Ok(None), variable::gradient_edge);
    tensors.into_iter().map(edge).collect()
}

/// Fails when an operator that records its history must not change the tensor.
///
/// `requires_grad` is that of the operator. It differs from that of the tensor when a tensor without a
/// gradient gets values from one that has a gradient.
pub(crate) fn check_inplace(tensor: &Tensor, requires_grad: bool) -> Result<()> {
    if !requires_grad || !GradMode::is_enabled() {
        return Ok(());
    }
    if let Some(view) = view_info(tensor) {
        check_view_on_rebase(tensor, view)?;
        torch_check!(
            !(tensor.requires_grad() && is_leaf(&view.base)),
            "a view of a leaf Variable that requires grad is being used in an in-place operation."
        );
    }
    torch_check!(
        !(tensor.requires_grad() && is_leaf(tensor)),
        "a leaf Variable that requires grad is being used in an in-place operation."
    );
    Ok(())
}

pub(crate) fn check_no_requires_grad<'a>(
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

pub(crate) fn throw_error_out_requires_grad(name: &str) -> Result<()> {
    Err(torch_error!(
        Runtime,
        "{name}(): functions with out=... arguments don't support automatic differentiation, but \
         one of the arguments requires grad."
    ))
}

pub(crate) fn throw_error_for_complex_autograd(tensor: &Tensor, name: &str) -> Result<()> {
    torch_check!(
        !(tensor.requires_grad() && tensor.dtype().is_complex_type()),
        "{name} does not support automatic differentiation for outputs with complex dtype."
    );
    Ok(())
}

/// The tensors that can have a gradient, with `None` in the place of the others.
pub(crate) fn only_differentiable<'a>(
    tensors: impl IntoIterator<Item = Option<&'a Tensor>, IntoIter: Clone>,
) -> impl Iterator<Item = Option<&'a Tensor>> + Clone {
    let is_differentiable = |tensor: &&Tensor| is_differentiable_type(tensor.dtype());
    tensors.into_iter().map(move |tensor| tensor.filter(is_differentiable))
}

/// Like [`set_history`], for tensors that the operator changed in place.
pub(crate) fn rebase_history<'a>(
    tensors: impl IntoIterator<Item = Option<&'a Tensor>, IntoIter: Clone>,
    grad_fn: &Arc<dyn Node>,
) -> Result<()> {
    let tensors = tensors.into_iter();
    grad_fn.base().set_input_metadata(tensors.clone());
    for (output_nr, tensor) in tensors.enumerate() {
        if let Some(tensor) = tensor {
            variable::rebase_history(tensor, Edge::new(grad_fn.clone(), output_nr as u32))?;
        }
    }
    Ok(())
}

pub(crate) fn increment_version(tensor: &Tensor) -> Result<()> {
    tensor.as_impl().bump_version()
}

/// Whether strides cannot describe the view, so that its base needs a function to repeat it.
pub(crate) fn needs_view_func(base: &Tensor, has_metadata_change: bool) -> bool {
    has_metadata_change || !base.as_impl().with_meta(|meta| meta.support_as_strided())
}

/// Records of what a tensor is a view. The kernel has given it the version of its base already.
pub(crate) fn as_view(
    base: &Tensor,
    tensor: Tensor,
    is_bw_differentiable: bool,
    _is_fw_differentiable: bool,
    view_func: Option<ViewFunc>,
    creation_meta: CreationMeta,
) -> Result<Tensor> {
    if !is_bw_differentiable || base.as_impl().is_inference() {
        return Ok(tensor);
    }
    variable::make_view(base, tensor, view_func, creation_meta)
}

pub(crate) fn to_args_sizes(tensors: &[Tensor]) -> Vec<DimVector> {
    tensors.iter().map(Tensor::sizes).collect()
}

pub(crate) fn to_args_scalartypes(tensors: &[Tensor]) -> Vec<ScalarType> {
    tensors.iter().map(Tensor::dtype).collect()
}
