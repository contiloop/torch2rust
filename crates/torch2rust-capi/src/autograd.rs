// SPDX-License-Identifier: BSD-3-Clause

//! # Gradients
//!
//! An operator remembers how to compute the gradients of its arguments if one of them requires a gradient,
//! as the parameters of modules do. t2r_requires_grad_() asks for that of another tensor.

use crate::error::{returning, t2r_status};
use crate::get;
use crate::tensor::t2r_tensor;
use crate::types::t2r_bool;
use torch2rust::autograd::{BackwardOpts, GradOpts, try_backward_opts, try_grad_opts};
use torch2rust_c10::GradMode;

/// Computes the gradients of a tensor with respect to the leaves behind it, such as the parameters of a
/// model, and adds them to their gradients, which t2r_tensor_grad() returns.
///
/// `gradient` can be NULL for a tensor with one element, such as a loss. `retain_graph` says whether another
/// pass can follow; NULL is the value of `create_graph`, which says whether the gradients can be
/// differentiated again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_backward(
    tensor: *const t2r_tensor,
    gradient: *const t2r_tensor,
    retain_graph: *const t2r_bool,
    create_graph: t2r_bool,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let opts = torch2rust::BackwardOpts {
                gradient: get::optional_tensor(gradient, "gradient")?,
                retain_graph: get::optional_flag(retain_graph, "retain_graph")?,
                create_graph: create_graph != 0,
                inputs: None,
            };
            get::tensor(tensor, "tensor")?.try_backward_opts(opts)
        })
    }
}

/// Like t2r_tensor_backward(), for the sum over several tensors (torch.autograd.backward). `grad_tensors` has
/// a gradient or NULL for each of them, or is NULL itself. Only `inputs` get a gradient, unless it is NULL.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_autograd_backward(
    tensors: *const *mut t2r_tensor,
    tensors_len: usize,
    grad_tensors: *const *mut t2r_tensor,
    retain_graph: *const t2r_bool,
    create_graph: t2r_bool,
    inputs: *const *mut t2r_tensor,
    inputs_len: usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let tensors = get::tensors(tensors, tensors_len, "tensors")?;
            let grads = get::optional_tensors(
                grad_tensors,
                if grad_tensors.is_null() { 0 } else { tensors_len },
                "grad_tensors",
            )?;
            let is_limited = !inputs.is_null() || inputs_len > 0;
            let inputs = get::tensors(inputs, inputs_len, "inputs")?;
            let opts = BackwardOpts {
                grad_tensors: (!grad_tensors.is_null()).then_some(&grads[..]),
                retain_graph: get::optional_flag(retain_graph, "retain_graph")?,
                create_graph: create_graph != 0,
                inputs: is_limited.then_some(&inputs[..]),
            };
            try_backward_opts(&tensors, opts)
        })
    }
}

/// The gradients of the sum of `outputs` with respect to each of `inputs` (torch.autograd.grad). The
/// gradients that t2r_tensor_grad() returns stay as they are.
///
/// `grad_outputs` has a gradient or NULL for each output, or is NULL itself. With `allow_unused`, the result
/// is NULL for an input on which the outputs do not depend; NULL is the value of `materialize_grads`, which
/// asks for zeros instead. Otherwise it is an error. `retain_graph` and `create_graph` are those of
/// t2r_tensor_backward().
///
/// Free `result`, which has `inputs_len` items, with t2r_tensor_list_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_autograd_grad(
    outputs: *const *mut t2r_tensor,
    outputs_len: usize,
    inputs: *const *mut t2r_tensor,
    inputs_len: usize,
    grad_outputs: *const *mut t2r_tensor,
    retain_graph: *const t2r_bool,
    create_graph: t2r_bool,
    allow_unused: *const t2r_bool,
    materialize_grads: t2r_bool,
    result: *mut *mut *mut t2r_tensor,
    result_len: *mut usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((result, result_len), || {
            let outputs = get::tensors(outputs, outputs_len, "outputs")?;
            let grads = get::optional_tensors(
                grad_outputs,
                if grad_outputs.is_null() { 0 } else { outputs_len },
                "grad_outputs",
            )?;
            let inputs = get::tensors(inputs, inputs_len, "inputs")?;
            let opts = GradOpts {
                grad_outputs: (!grad_outputs.is_null()).then_some(&grads[..]),
                retain_graph: get::optional_flag(retain_graph, "retain_graph")?,
                create_graph: create_graph != 0,
                allow_unused: get::optional_flag(allow_unused, "allow_unused")?,
                materialize_grads: materialize_grads != 0,
            };
            try_grad_opts(&outputs, &inputs, opts)
        })
    }
}

/// The gradient that t2r_tensor_backward() has added up for the tensor, or NULL if there is none, which is no
/// error.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_grad(
    tensor: *const t2r_tensor,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::tensor(tensor, "tensor")?.grad())) }
}

/// Replaces the gradient. NULL removes it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_set_grad(
    tensor: *mut t2r_tensor,
    grad: *const t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            get::tensor(tensor, "tensor")?.try_set_grad(get::optional_tensor(grad, "grad")?)
        })
    }
}

/// Whether operators remember how to compute the gradient of the tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_requires_grad(
    tensor: *const t2r_tensor,
    result: *mut t2r_bool,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::tensor(tensor, "tensor")?.requires_grad())) }
}

/// Makes t2r_tensor_backward() keep the gradient of a tensor that is the result of an operator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_retain_grad(tensor: *mut t2r_tensor) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning((), || get::tensor(tensor, "tensor")?.try_retain_grad()) }
}

/// Switches on or off whether operators on this thread remember anything for gradients. Without it, they need
/// less memory, and a parameter can be changed in place. `previous` gets the value from before and can be
/// NULL:
///
/// ```c
/// t2r_bool previous;
/// t2r_set_grad_enabled(0, &previous);
/// ...
/// t2r_set_grad_enabled(previous, NULL);
/// ```
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_set_grad_enabled(
    enabled: t2r_bool,
    previous: *mut t2r_bool,
) -> t2r_status {
    let mut unused = 0;
    let previous = if previous.is_null() { &raw mut unused } else { previous };
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(previous, || {
            let was_enabled = GradMode::is_enabled();
            GradMode::set_enabled(enabled != 0);
            Ok(was_enabled)
        })
    }
}

/// Whether operators on this thread remember what gradients need. A new thread begins with true.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_is_grad_enabled(result: *mut t2r_bool) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(torch2rust::is_grad_enabled())) }
}
