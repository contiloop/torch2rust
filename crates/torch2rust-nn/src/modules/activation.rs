// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/activation.py (missing: Threshold, RReLU, Hardtanh, ReLU6, Hardsigmoid, Hardswish, ELU, CELU, SELU, GLU, Hardshrink, LogSigmoid, Softplus, Softshrink, MultiheadAttention, PReLU, Softsign, Tanhshrink, Softmin, Softmax2d, Mish)
//   merged  torch/csrc/api/include/torch/nn/modules/activation.h
//   merged  torch/csrc/api/include/torch/nn/options/activation.h
//   merged  torch/csrc/api/src/nn/modules/activation.cpp
//   merged  torch/csrc/api/src/nn/options/activation.cpp

//! Activation functions as modules.

use super::module::Forward;
use crate::{Module, functional};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::Result;

/// Implements [`Forward`] for a module that calls one function.
macro_rules! forward {
    ($name:ident, |$self:ident, $input:ident| $body:expr) => {
        impl Forward<&Tensor> for $name {
            type Output = Tensor;

            fn try_forward(&$self, $input: &Tensor) -> Result<Tensor> {
                $body
            }
        }
    };
}

/// Defines a module without settings.
macro_rules! without_settings {
    ($(#[$doc:meta] $name:ident => $function:path;)*) => { $(
        #[$doc]
        #[derive(Debug, Module)]
        pub struct $name {
            /// Gives every module an address of its own, by which [`Module::modules`] knows it.
            _address: u8,
        }

        impl $name {
            pub fn new() -> $name {
                $name { _address: 0 }
            }
        }

        impl Default for $name {
            fn default() -> $name {
                $name::new()
            }
        }

        forward!($name, |self, input| $function(input));
    )* };
}

without_settings! {
    /// `1 / (1 + exp(-x))`
    Sigmoid => ops::sigmoid::call;
    /// `(exp(x) - exp(-x)) / (exp(x) + exp(-x))`
    Tanh => ops::tanh::call;
}

/// Defines a module whose only setting is whether it works in place.
macro_rules! with_inplace {
    ($(#[$doc:meta] $name:ident, $opts:ident, $function:ident;)*) => { $(
        #[$doc]
        #[derive(Debug, Default, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub inplace: bool,
        }

        #[doc = concat!("Optional arguments of [`", stringify!($name), "::new`].")]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct $opts {
            /// Changes the input instead of making a new tensor.
            pub inplace: bool,
        }

        impl $name {
            pub fn new() -> $name {
                $name::default()
            }

            pub fn new_opts(opts: $opts) -> $name {
                $name { inplace: opts.inplace }
            }

            fn extra_repr(&self) -> String {
                if self.inplace { "inplace=True".to_owned() } else { String::new() }
            }
        }

        forward!($name, |self, input| {
            functional::$function(input, functional::InplaceOpts { inplace: self.inplace })
        });
    )* };
}

with_inplace! {
    /// `max(0, x)`
    ReLU, ReLUOpts, try_relu_opts;
    /// `x * sigmoid(x)`
    SiLU, SiLUOpts, try_silu_opts;
}

/// `x` times the probability that a normally distributed number is less than `x`.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct GELU {
    pub approximate: String,
}

/// Optional arguments of [`GELU::new`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GELUOpts<'a> {
    /// `"none"`, or `"tanh"` for an approximation that uses the hyperbolic tangent.
    pub approximate: &'a str,
}

impl Default for GELUOpts<'_> {
    fn default() -> Self {
        GELUOpts { approximate: "none" }
    }
}

impl GELU {
    pub fn new() -> GELU {
        GELU::default()
    }

    pub fn new_opts(opts: GELUOpts) -> GELU {
        GELU { approximate: opts.approximate.to_owned() }
    }

    fn extra_repr(&self) -> String {
        format!("approximate='{}'", self.approximate)
    }
}

impl Default for GELU {
    fn default() -> GELU {
        GELU::new_opts(GELUOpts::default())
    }
}

forward!(GELU, |self, input| ops::gelu::call(input, &self.approximate));

/// `x` where it is positive and `negative_slope * x` elsewhere.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct LeakyReLU {
    pub negative_slope: f64,
    pub inplace: bool,
}

/// Optional arguments of [`LeakyReLU::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeakyReLUOpts {
    pub negative_slope: f64,
    /// Changes the input instead of making a new tensor.
    pub inplace: bool,
}

impl Default for LeakyReLUOpts {
    fn default() -> LeakyReLUOpts {
        LeakyReLUOpts { negative_slope: 1e-2, inplace: false }
    }
}

impl LeakyReLU {
    pub fn new() -> LeakyReLU {
        LeakyReLU::default()
    }

    pub fn new_opts(opts: LeakyReLUOpts) -> LeakyReLU {
        LeakyReLU { negative_slope: opts.negative_slope, inplace: opts.inplace }
    }

    fn extra_repr(&self) -> String {
        let inplace = if self.inplace { ", inplace=True" } else { "" };
        format!("negative_slope={:?}{inplace}", self.negative_slope)
    }
}

impl Default for LeakyReLU {
    fn default() -> LeakyReLU {
        LeakyReLU::new_opts(LeakyReLUOpts::default())
    }
}

forward!(LeakyReLU, |self, input| {
    let LeakyReLU { negative_slope, inplace } = *self;
    functional::try_leaky_relu_opts(input, functional::LeakyReluOpts { negative_slope, inplace })
});

/// Defines a module that works along a dimension.
macro_rules! along_dimension {
    ($(#[$doc:meta] $name:ident => $function:ident;)*) => { $(
        #[$doc]
        #[derive(Debug, Default, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub dim: Option<i64>,
        }

        impl $name {
            /// `dim` is the dimension along which the results add up. A negative one counts from the
            /// last. `None` leaves the choice to an old rule, which PyTorch warns about: the first for
            /// tensors with 0, 1 or 3 dimensions, and else the second.
            pub fn new(dim: impl Into<Option<i64>>) -> $name {
                $name { dim: dim.into() }
            }

            fn extra_repr(&self) -> String {
                format!("dim={}", self.dim.map_or("None".to_owned(), |dim| dim.to_string()))
            }
        }

        forward!($name, |self, input| functional::$function(input, self.dim));
    )* };
}

along_dimension! {
    /// `exp(x) / sum(exp(x))`
    Softmax => try_softmax;
    /// `log(exp(x) / sum(exp(x)))`
    LogSoftmax => try_log_softmax;
}
