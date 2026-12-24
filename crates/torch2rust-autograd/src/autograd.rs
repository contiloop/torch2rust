// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/autograd.h (missing: forward_ad)
//   partial torch/csrc/autograd/autograd.cpp (missing: forward_ad)
//   partial torch/autograd/__init__.py (missing: GradientEdge, is_grads_batched, only_inputs, grad_variables, variable, _is_checkpoint_valid, __torch_function__)

//! The functions with which a user computes gradients.
//!
//! [`backward`] adds them to the leaves, and [`grad`] returns them. The methods
//! [`Tensor::backward`] and [`Tensor::backward_opts`] do the same as [`backward`] for one tensor.

use crate::edge::Edge;
use crate::engine;
use crate::function::{Node, VariableList};
use crate::functions::basic_ops::Identity;
use crate::variable;
use std::sync::Arc;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{
    MemoryFormat, Result, torch_check, torch_check_value, torch_error, torch_internal_assert,
};

/// The arguments of [`backward`] that are usually missing.
#[derive(Clone, Copy, Default)]
pub struct BackwardOpts<'a> {
    /// The gradient of each tensor. It may be missing for a tensor with one element, which then gets
    /// 1. The default is that all are missing.
    pub grad_tensors: Option<&'a [Option<Tensor>]>,
    /// Whether the saved values stay for another pass. The default is `create_graph`.
    pub retain_graph: Option<bool>,
    /// Whether the gradients can be differentiated again. The `grad` of a leaf then leads back to the
    /// leaf, so that both stay in memory until it is set to `None`. [`grad_opts`] avoids that.
    pub create_graph: bool,
    /// The tensors that get a gradient, which need not be leaves. The default is all leaves.
    pub inputs: Option<&'a [Tensor]>,
}

/// The arguments of [`grad`] that are usually missing.
#[derive(Clone, Copy, Default)]
pub struct GradOpts<'a> {
    /// Like [`BackwardOpts::grad_tensors`].
    pub grad_outputs: Option<&'a [Option<Tensor>]>,
    /// Whether the saved values stay for another pass. The default is `create_graph`.
    pub retain_graph: Option<bool>,
    /// Whether the gradients can be differentiated again.
    pub create_graph: bool,
    /// Whether an input that the outputs do not depend on yields `None` instead of an error. The
    /// default is `materialize_grads`.
    pub allow_unused: Option<bool>,
    /// Whether the gradient of such an input is zeros instead of `None`.
    pub materialize_grads: bool,
}

/// Computes the gradients of the tensors with respect to the leaves behind them and adds them to
/// their [`Tensor::grad`].
#[track_caller]
pub fn backward(tensors: &[Tensor]) {
    backward_opts(tensors, BackwardOpts::default());
}

/// Like [`backward`], but returns the error.
pub fn try_backward(tensors: &[Tensor]) -> Result<()> {
    try_backward_opts(tensors, BackwardOpts::default())
}

#[track_caller]
pub fn backward_opts(tensors: &[Tensor], opts: BackwardOpts) {
    try_backward_opts(tensors, opts).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`backward_opts`], but returns the error.
pub fn try_backward_opts(tensors: &[Tensor], opts: BackwardOpts) -> Result<()> {
    let BackwardOpts { grad_tensors, retain_graph, create_graph, inputs } = opts;
    torch_check!(
        inputs.is_none_or(|inputs| !inputs.is_empty()),
        "`inputs` argument to `backward()` cannot be empty."
    );
    let gradients = make_grads(tensors, grad_tensors)?;
    let keep_graph = retain_graph.unwrap_or(create_graph);
    let inputs = inputs.unwrap_or_default();
    run_backward(tensors, gradients, keep_graph, create_graph, inputs, true)?;
    Ok(())
}

/// Computes the sum of the gradients of the outputs with respect to each input, and leaves the
/// [`Tensor::grad`] of all tensors alone.
///
/// ```
/// # use torch2rust_aten::Tensor;
/// # torch2rust_autograd::register();
/// # torch2rust_parity::reference::register();
/// let x = Tensor::from_slice(&[1f32, 2.0], [2]).requires_grad_();
/// let y = (&x * &x).sum();
/// let gradients = torch2rust_autograd::grad(&[y], &[x]);
/// assert_eq!(gradients[0].to_vec::<f32>(), [2.0, 4.0]);
/// ```
#[track_caller]
pub fn grad(outputs: &[Tensor], inputs: &[Tensor]) -> Vec<Tensor> {
    try_grad(outputs, inputs).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`grad`], but returns the error.
pub fn try_grad(outputs: &[Tensor], inputs: &[Tensor]) -> Result<Vec<Tensor>> {
    // An unused input is an error, so no gradient is missing.
    Ok(try_grad_opts(outputs, inputs, GradOpts::default())?.into_iter().flatten().collect())
}

#[track_caller]
pub fn grad_opts(outputs: &[Tensor], inputs: &[Tensor], opts: GradOpts) -> VariableList {
    try_grad_opts(outputs, inputs, opts).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`grad_opts`], but returns the error.
pub fn try_grad_opts(
    outputs: &[Tensor],
    inputs: &[Tensor],
    opts: GradOpts,
) -> Result<VariableList> {
    let GradOpts { grad_outputs, retain_graph, create_graph, allow_unused, materialize_grads } =
        opts;
    torch_check_value!(
        !(materialize_grads && allow_unused == Some(false)),
        "Expected allow_unused to be True or not passed when materialize_grads=True, but got: \
         allow_unused=False."
    );
    let gradients = make_grads(outputs, grad_outputs)?;
    let keep_graph = retain_graph.unwrap_or(create_graph);
    let mut results = run_backward(outputs, gradients, keep_graph, create_graph, inputs, false)?;
    torch_check!(
        allow_unused.unwrap_or(materialize_grads) || results.iter().all(Option::is_some),
        "One of the differentiated Tensors appears to not have been used in the graph. Set \
         allow_unused=True if this is the desired behavior."
    );
    if materialize_grads {
        for (result, input) in results.iter_mut().zip(inputs) {
            if result.is_none() {
                let zeros = ops::zeros_like::call(input, None, None, None, None, None)?;
                *result = Some(ops::requires_grad_::call(&zeros, create_graph)?);
            }
        }
    }
    Ok(results)
}

/// Completes the gradients with which a pass starts.
fn make_grads(outputs: &[Tensor], grads: Option<&[Option<Tensor>]>) -> Result<VariableList> {
    let Some(grads) = grads else {
        return outputs.iter().map(implicit_grad).collect();
    };
    torch_check!(
        outputs.len() == grads.len(),
        "got {} tensors and {} gradients",
        outputs.len(),
        grads.len()
    );
    outputs
        .iter()
        .zip(grads)
        .enumerate()
        .map(|(i, (output, grad))| {
            let Some(grad) = grad else { return implicit_grad(output) };
            torch_check!(
                grad.is_same_size(output),
                "Mismatch in shape: grad_output[{i}] has a shape of {:?} and output[{i}] has a \
                 shape of {:?}.",
                grad.sizes(),
                output.sizes()
            );
            torch_check!(
                grad.is_complex() == output.is_complex(),
                "For complex Tensors, both grad_output and output are required to have the same \
                 dtype. Mismatch in dtype: grad_output[{i}] has a dtype of {} and output[{i}] has a \
                 dtype of {}.",
                grad.dtype(),
                output.dtype()
            );
            Ok(Some(grad.shallow_clone()))
        })
        .collect()
}

fn implicit_grad(output: &Tensor) -> Result<Option<Tensor>> {
    if !output.requires_grad() {
        return Ok(None);
    }
    torch_check!(output.numel() == 1, "grad can be implicitly created only for scalar outputs");
    torch_check!(
        output.is_floating_point(),
        "grad can be implicitly created only for real scalar outputs but got {}",
        output.dtype()
    );
    let format = Some(MemoryFormat::Preserve);
    ops::ones_like::call(output, None, None, None, None, format).map(Some)
}

fn run_backward(
    outputs: &[Tensor],
    grad_outputs: VariableList,
    keep_graph: bool,
    create_graph: bool,
    inputs: &[Tensor],
    accumulate_grad: bool,
) -> Result<VariableList> {
    let root = |(i, output): (usize, &Tensor)| {
        variable::gradient_edge(output)?.ok_or_else(|| {
            torch_error!(
                Runtime,
                "element {i} of tensors does not require grad and does not have a grad_fn"
            )
        })
    };
    let roots: Vec<Edge> = outputs.iter().enumerate().map(root).collect::<Result<_>>()?;
    torch_internal_assert!(roots.len() == grad_outputs.len());
    let output_edges: Vec<Edge> = inputs
        .iter()
        .map(|input| {
            let output_nr = variable::output_nr(input);
            let grad_fn = variable::grad_fn(input)?;
            if accumulate_grad {
                input.try_retain_grad()?;
            }
            torch_check!(
                input.requires_grad(),
                "One of the differentiated Tensors does not require grad"
            );
            let function: Arc<dyn Node> = match (grad_fn, variable::try_get_grad_accumulator(input))
            {
                (Some(grad_fn), _) => grad_fn,
                (None, Some(accumulator)) => accumulator,
                // Without an accumulator the leaf was used nowhere. No edge leads to the new node.
                (None, None) => return Ok(Edge::new(Arc::new(Identity::new()), 0)),
            };
            Ok(Edge::new(function, output_nr))
        })
        .collect::<Result<_>>()?;
    engine::execute(&roots, grad_outputs, keep_graph, create_graph, accumulate_grad, &output_edges)
}
