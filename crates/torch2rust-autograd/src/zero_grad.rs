// SPDX-License-Identifier: BSD-3-Clause

//! What `zero_grad` of modules and of optimizers does with one parameter. The original has it in both
//! places.

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::Result;

/// Optional arguments of `zero_grad` of modules and optimizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroGradOpts {
    /// Removes the gradients, so that the next `backward` need not add to them. Otherwise they are
    /// filled with zeros.
    pub set_to_none: bool,
}

impl Default for ZeroGradOpts {
    fn default() -> ZeroGradOpts {
        ZeroGradOpts { set_to_none: true }
    }
}

impl ZeroGradOpts {
    /// Resets the gradient of one parameter.
    pub fn zero_grad(self, parameter: &Tensor) -> Result<()> {
        let Some(grad) = parameter.grad() else { return Ok(()) };
        if self.set_to_none {
            return parameter.try_set_grad(None);
        }
        if grad.try_grad_fn()?.is_some() {
            ops::detach_::call(&grad)?;
        } else {
            ops::requires_grad_::call(&grad, false)?;
        }
        ops::zero_::call(&grad).map(|_| ())
    }
}
