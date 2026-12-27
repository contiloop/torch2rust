// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/batchnorm.py (missing: SyncBatchNorm, the lazy modules)
//   merged  torch/csrc/api/include/torch/nn/modules/batchnorm.h
//   merged  torch/csrc/api/include/torch/nn/options/batchnorm.h
//   merged  torch/csrc/api/src/nn/modules/batchnorm.cpp
//   merged  torch/csrc/api/src/nn/options/batchnorm.cpp

//! Batch normalization.

use super::module::{Forward, Training};
use super::{python_bool, python_float};
use crate::{Buffer, Module, Parameter, functional};
use torch2rust_aten::{Dict, Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Device, Result, ScalarType, torch_check_value};

/// Optional arguments of [`BatchNorm1d::new`] and [`BatchNorm2d::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchNormOpts {
    /// Is added to the variance, so that nothing is divided by zero.
    pub eps: f64,
    /// How much a new batch counts for the running statistics. `None` gives every batch the same weight.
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

impl Default for BatchNormOpts {
    fn default() -> BatchNormOpts {
        BatchNormOpts {
            eps: 1e-5,
            momentum: Some(0.1),
            affine: true,
            track_running_stats: true,
            bias: true,
            device: None,
            dtype: None,
        }
    }
}

macro_rules! norm_base {
    ($(#[$doc:meta])* $name:ident, $opts:ident) => {
        $(#[$doc])*
        #[derive(Debug, Module)]
        #[module(version = 2, extra_repr, upgrade_state)]
        pub struct $name {
            pub num_features: i64,
            pub eps: f64,
            pub momentum: Option<f64>,
            pub affine: bool,
            pub track_running_stats: bool,
            pub weight: Option<Parameter>,
            pub bias: Option<Parameter>,
            pub running_mean: Option<Buffer>,
            pub running_var: Option<Buffer>,
            /// How many batches the running statistics have seen.
            pub num_batches_tracked: Option<Buffer>,
            pub training: Training,
        }

        impl $name {
            #[track_caller]
            pub fn new(num_features: i64) -> $name {
                $name::new_opts(num_features, $opts::default())
            }

            #[doc = concat!("Like [`", stringify!($name), "::new`], but returns the error.")]
            pub fn try_new(num_features: i64) -> Result<$name> {
                $name::try_new_opts(num_features, $opts::default())
            }

            #[track_caller]
            pub fn new_opts(num_features: i64, opts: $opts) -> $name {
                $name::try_new_opts(num_features, opts).unwrap_or_else(|error| panic!("{error}"))
            }

            #[doc = concat!("Like [`", stringify!($name), "::new_opts`], but returns the error.")]
            pub fn try_new_opts(num_features: i64, opts: $opts) -> Result<$name> {
                let $opts { affine, track_running_stats, device, dtype, .. } = opts;
                let size = [num_features];
                let zeros = || ops::zeros::call(&size, dtype, None, device, None);
                let ones = || ops::ones::call(&size, dtype, None, device, None);
                let count = || ops::zeros::call(&[], Some(ScalarType::Long), None, device, None);
                let buffer = |new: &dyn Fn() -> Result<Tensor>| {
                    track_running_stats.then(|| new().map(Buffer::new)).transpose()
                };
                Ok($name {
                    num_features,
                    eps: opts.eps,
                    momentum: opts.momentum,
                    affine,
                    track_running_stats,
                    weight: affine.then(|| Parameter::try_new(ones()?)).transpose()?,
                    bias: (affine && opts.bias)
                        .then(|| Parameter::try_new(zeros()?))
                        .transpose()?,
                    running_mean: buffer(&zeros)?,
                    running_var: buffer(&ones)?,
                    num_batches_tracked: buffer(&count)?,
                    training: Training::default(),
                })
            }

            /// Forgets the running statistics.
            #[track_caller]
            pub fn reset_running_stats(&self) {
                self.try_reset_running_stats().unwrap_or_else(|error| panic!("{error}"));
            }

            #[doc = concat!(
                "Like [`", stringify!($name), "::reset_running_stats`], but returns the error."
            )]
            pub fn try_reset_running_stats(&self) -> Result<()> {
                for buffer in [&self.running_mean, &self.num_batches_tracked].into_iter().flatten() {
                    ops::zero_::call(&buffer.get())?;
                }
                if let Some(running_var) = &self.running_var {
                    ops::fill__scalar::call(&running_var.get(), 1.into())?;
                }
                Ok(())
            }

            /// Forgets the running statistics and what `weight` and `bias` have learned.
            #[track_caller]
            pub fn reset_parameters(&self) {
                self.try_reset_parameters().unwrap_or_else(|error| panic!("{error}"));
            }

            #[doc = concat!(
                "Like [`", stringify!($name), "::reset_parameters`], but returns the error."
            )]
            pub fn try_reset_parameters(&self) -> Result<()> {
                self.try_reset_running_stats()?;
                let _guard = no_grad();
                if let Some(weight) = &self.weight {
                    ops::fill__scalar::call(weight, 1.into())?;
                }
                if let Some(bias) = &self.bias {
                    ops::zero_::call(bias)?;
                }
                Ok(())
            }

            /// Version 2 added `num_batches_tracked`, which older files lack. The module keeps its own.
            fn upgrade_state(&self, state: &mut Dict, version: Option<i64>) -> Result<()> {
                const NAME: &str = "num_batches_tracked";
                if version.is_none_or(|version| version < 2)
                    && let Some(count) = &self.num_batches_tracked
                    && !state.contains_key(NAME)
                {
                    state.insert(NAME, count.get());
                }
                Ok(())
            }

            fn extra_repr(&self) -> String {
                format!(
                    "{}, eps={}, momentum={}, affine={}, bias={}, track_running_stats={}",
                    self.num_features,
                    python_float(self.eps),
                    self.momentum.map_or("None".to_owned(), python_float),
                    python_bool(self.affine),
                    python_bool(self.bias.is_some()),
                    python_bool(self.track_running_stats)
                )
            }
        }

    };
}
pub(super) use norm_base;

macro_rules! batch_norms {
    ($($(#[$doc:meta])* $name:ident, $dims:pat, $expected:literal;)*) => { $(
        norm_base!(
            $(#[$doc])*
            ///
            /// Training uses the batch mean and variance of each channel and updates its running
            /// statistics. Evaluation uses those running statistics when available.
            $name, BatchNormOpts
        );

        impl Forward<&Tensor> for $name {
            type Output = Tensor;

            fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
                torch_check_value!(
                    matches!(input.dim(), $dims),
                    concat!("expected ", $expected, " input (got {}D input)"),
                    input.dim()
                );
                let training = self.training.get();
                let mut momentum = self.momentum.unwrap_or(0.0);
                if training && let Some(count) = &self.num_batches_tracked {
                    let count = ops::add__scalar::call(&count.get(), 1.into(), 1.into())?;
                    if self.momentum.is_none() {
                        // The mean of all batches so far.
                        momentum = 1.0 / count.try_item()?.to::<f64>()?;
                    }
                }
                let mean = self.running_mean.as_ref().map(Buffer::get);
                let var = self.running_var.as_ref().map(Buffer::get);
                let opts = functional::BatchNormOpts {
                    weight: self.weight.as_deref(),
                    bias: self.bias.as_deref(),
                    // Without running statistics, those of the batch are all there is.
                    training: training || (mean.is_none() && var.is_none()),
                    momentum,
                    eps: self.eps,
                };
                functional::try_batch_norm_opts(input, mean.as_ref(), var.as_ref(), opts)
            }
        }
    )* };
}

batch_norms! {
    /// Normalizes the channels of an input with the shape `(N, C)` or `(N, C, L)`.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_aten::functions::randn;
    /// use torch2rust_nn::{BatchNorm1d, Forward};
    ///
    /// let layer = BatchNorm1d::new(100);
    /// assert_eq!(layer.forward(&randn([20, 100])).shape()[..], [20, 100]);
    /// ```
    BatchNorm1d, 2 | 3, "2D or 3D";

    /// Normalizes the channels of images with the shape `(N, C, H, W)`.
    ///
    /// ```
    /// # torch2rust_autograd::register();
    /// # torch2rust_cpu::register();
    /// use torch2rust_aten::functions::randn;
    /// use torch2rust_nn::{BatchNorm2d, Forward, Module};
    ///
    /// let layer = BatchNorm2d::new(3);
    /// layer.forward(&randn([20, 3, 35, 45]));
    /// assert_eq!(layer.num_batches_tracked.as_ref().unwrap().get().item().to_long(), 1);
    /// layer.eval();
    /// assert_eq!(layer.forward(&randn([1, 3, 8, 8])).shape()[..], [1, 3, 8, 8]);
    /// ```
    BatchNorm2d, 4, "4D";

    /// Normalizes channels of volumes with shape `(N, C, D, H, W)`.
    BatchNorm3d, 5, "5D";
}
