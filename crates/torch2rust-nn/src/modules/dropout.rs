// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/dropout.py (missing: Dropout1d, Dropout2d, Dropout3d, AlphaDropout, FeatureAlphaDropout)
//   merged  torch/csrc/api/include/torch/nn/modules/dropout.h
//   merged  torch/csrc/api/include/torch/nn/options/dropout.h
//   merged  torch/csrc/api/src/nn/modules/dropout.cpp
//   merged  torch/csrc/api/src/nn/options/dropout.cpp

//! Leaving out random elements during training.

use super::module::{Forward, Training};
use super::python_bool;
use crate::{Module, functional};
use torch2rust_aten::Tensor;
use torch2rust_c10::{Result, torch_check_value};

/// Sets elements to zero with the probability `p` during training, and divides the others by `1 - p`.
/// In evaluation mode it returns its input.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::ones;
/// use torch2rust_nn::{Dropout, Forward, Module};
///
/// let dropout = Dropout::new(0.2);
/// dropout.eval();
/// assert_eq!(dropout.forward(&ones([3])).to_vec::<f32>(), [1.0; 3]);
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Dropout {
    pub p: f64,
    pub inplace: bool,
    pub training: Training,
}

/// All arguments of [`Dropout`]. They are optional in PyTorch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropoutOpts {
    pub p: f64,
    /// Changes the input instead of making a new tensor.
    pub inplace: bool,
}

impl Default for DropoutOpts {
    fn default() -> DropoutOpts {
        DropoutOpts { p: 0.5, inplace: false }
    }
}

impl Dropout {
    #[track_caller]
    pub fn new(p: f64) -> Dropout {
        Dropout::new_opts(DropoutOpts { p, ..Default::default() })
    }

    /// Like [`Dropout::new`], but returns the error for a number that is no probability.
    pub fn try_new(p: f64) -> Result<Dropout> {
        Dropout::try_new_opts(DropoutOpts { p, ..Default::default() })
    }

    #[track_caller]
    pub fn new_opts(opts: DropoutOpts) -> Dropout {
        Dropout::try_new_opts(opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Dropout::new_opts`], but returns the error.
    pub fn try_new_opts(opts: DropoutOpts) -> Result<Dropout> {
        let DropoutOpts { p, inplace } = opts;
        torch_check_value!(
            (0.0..=1.0).contains(&p),
            "dropout probability has to be between 0 and 1, but got {p}"
        );
        Ok(Dropout { p, inplace, training: Training::default() })
    }

    fn extra_repr(&self) -> String {
        format!("p={:?}, inplace={}", self.p, python_bool(self.inplace))
    }
}

impl Default for Dropout {
    fn default() -> Dropout {
        Dropout::new_opts(DropoutOpts::default())
    }
}

impl Forward<&Tensor> for Dropout {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::DropoutOpts {
            p: self.p,
            training: self.training.get(),
            inplace: self.inplace,
        };
        functional::try_dropout_opts(input, opts)
    }
}
