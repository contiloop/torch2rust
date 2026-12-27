// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/instancenorm.py (missing: the lazy modules)

//! Instance normalization uses separate channel statistics for each sample.

use super::batchnorm::norm_base;
use super::module::{Forward, Training};
use super::{python_bool, python_float};
use crate::{Buffer, Module, Parameter, functional};
use torch2rust_aten::{Dict, Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Device, Result, ScalarType, torch_check_value};

/// Optional arguments of [`InstanceNorm1d::new`] and [`InstanceNorm2d::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InstanceNormOpts {
    /// Is added to the variance, so that nothing is divided by zero.
    pub eps: f64,
    /// How much a new batch counts for the running statistics. `None` freezes the statistics.
    pub momentum: Option<f64>,
    /// Whether there are a weight and a bias, which are learned.
    pub affine: bool,
    /// Whether there are running statistics. Without them, evaluation uses those of its batch as well.
    pub track_running_stats: bool,
    /// Whether there is a bias next to the weight.
    pub bias: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for InstanceNormOpts {
    fn default() -> InstanceNormOpts {
        InstanceNormOpts {
            eps: 1e-5,
            momentum: Some(0.1),
            affine: false,
            track_running_stats: false,
            bias: true,
            device: None,
            dtype: None,
        }
    }
}

macro_rules! instance_norm {
    ($name:ident, $single:literal, $batch:literal) => {
        norm_base!(
            /// Normalizes each channel of each sample over its spatial dimensions.
            $name, InstanceNormOpts
        );

        impl Forward<&Tensor> for $name {
            type Output = Tensor;

            fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
                let rank = input.dim();
                torch_check_value!(matches!(rank, $single | $batch),
                    concat!("expected ", stringify!($single), "D or ", stringify!($batch), "D input (got {}D input)"), rank);
                let dim = rank - $single;
                let channels = input.try_size(dim)?;
                if channels != self.num_features {
                    torch_check_value!(!self.affine,
                        "expected input's size at dim={dim} to match num_features ({}), but got: {channels}.", self.num_features);
                    torch2rust_c10::torch_warn!(
                        "input's size at dim={dim} does not match num_features. You can silence this warning by not passing in num_features, which is not used because affine=False"
                    );
                }
                let mean = self.running_mean.as_ref().map(Buffer::get);
                let var = self.running_var.as_ref().map(Buffer::get);
                let opts = functional::InstanceNormOpts {
                    weight: self.weight.as_deref(),
                    bias: self.bias.as_deref(),
                    running_mean: mean.as_ref(),
                    running_var: var.as_ref(),
                    use_input_stats: self.training.get() || !self.track_running_stats,
                    momentum: self.momentum.unwrap_or(0.0),
                    eps: self.eps,
                };
                if dim == 0 {
                    let x = ops::unsqueeze::call(input, 0)?;
                    ops::squeeze_dim::call(&functional::try_instance_norm_opts(&x, opts)?, 0)
                } else {
                    functional::try_instance_norm_opts(input, opts)
                }
            }
        }
    };
}

instance_norm!(InstanceNorm1d, 2, 3);
instance_norm!(InstanceNorm2d, 3, 4);
instance_norm!(InstanceNorm3d, 4, 5);
