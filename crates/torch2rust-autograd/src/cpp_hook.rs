// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/cpp_hook.h (missing: compiled_args)
//   partial torch/csrc/autograd/cpp_hook.cpp (missing: compiled_args)
//   partial torch/csrc/autograd/function_hook.h (missing: FunctionPostHook, PostAccumulateGradHook, compiled_args)

//! Hooks of tensors: functions that see a gradient while `backward` runs.

use crate::function::VariableList;
use crate::variable::materialize_autograd_meta;
use parking_lot::Mutex;
use std::sync::{Arc, Weak};
use torch2rust_aten::{Tensor, TensorHook, observe, ops};
use torch2rust_c10::{MemoryFormat, Result, TensorImpl, torch_check};

/// The hooks of one tensor in the order in which they were registered. A removed one leaves its place
/// empty, so that the numbers of the others stay.
pub(crate) type HooksList = Mutex<Vec<Option<TensorHook>>>;

/// Calls the hooks of a tensor with its gradient (`CppFunctionTensorPreHook`).
#[derive(Clone)]
pub struct TensorPreHook {
    pub(crate) hooks: Arc<HooksList>,
    /// Which output of its operator the tensor is.
    pub(crate) output_nr: u32,
}

/// Leaves the gradient of a tensor in its `grad` (`retain_grad`).
#[derive(Clone)]
pub(crate) struct RetainsGradHook {
    pub tensor: Weak<TensorImpl>,
    pub output_nr: u32,
}

#[derive(Default)]
pub(crate) struct NodeHooks {
    pub tensor_pre_hooks: Vec<TensorPreHook>,
    pub retains_grad_hooks: Vec<RetainsGradHook>,
}

impl TensorPreHook {
    pub(crate) fn call(&self, grads: &mut VariableList) -> Result<()> {
        // A hook takes a tensor, so there is nothing to call it with when the gradient is undefined.
        let Some(grad) = &mut grads[self.output_nr as usize] else { return Ok(()) };
        // A hook can register or remove hooks, so none runs under the lock.
        for i in 0.. {
            let hook = match self.hooks.lock().get(i) {
                None => break,
                Some(hook) => hook.clone(),
            };
            let Some(hook) = hook else { continue };
            if let Some(result) = hook(grad)? {
                check_variable_result(grad, &result, i)?;
                *grad = result;
            }
        }
        Ok(())
    }
}

/// A hook may change the numbers of a gradient, but not what kind of tensor it is.
fn check_variable_result(original: &Tensor, result: &Tensor, hook: usize) -> Result<()> {
    torch_check!(
        original.dtype() == result.dtype(),
        "hook '{hook}' has changed the type of value (was {} got {})",
        original.dtype(),
        result.dtype()
    );
    torch_check!(
        original.device() == result.device(),
        "hook '{hook}' has changed the type of value (was on {} got one on {})",
        original.device(),
        result.device()
    );
    torch_check!(
        original.is_same_size(result),
        "hook '{hook}' has changed the size of value: {:?} became {:?}",
        original.sizes(),
        result.sizes()
    );
    Ok(())
}

impl RetainsGradHook {
    pub fn call(&self, grads: &VariableList) -> Result<()> {
        let (Some(tensor), Some(grad)) = (self.tensor.upgrade(), &grads[self.output_nr as usize])
        else {
            return Ok(());
        };
        let tensor = Tensor::from_impl(tensor);
        observe(grad.device())?;
        let sum = match tensor.grad() {
            None => ops::clone::call(grad, Some(MemoryFormat::Contiguous))?,
            Some(old) => old.try_add(grad)?,
        };
        // Not `set_grad`, which wants the shape that the tensor has now. An operator may have changed
        // it since.
        materialize_autograd_meta(&tensor).replace_grad(Some(sum.into_impl()));
        Ok(())
    }
}
