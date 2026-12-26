// SPDX-License-Identifier: BSD-3-Clause

pub use torch2rust_aten::options::GeluOpts;

pub use torch2rust_aten::functions::{
    gelu, gelu_opts, sigmoid, tanh, try_gelu, try_gelu_opts, try_sigmoid, try_tanh,
};

// Activation functions.

/// Optional arguments of [`relu`] and [`silu`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct InplaceOpts {
    /// Changes the input instead of making a new tensor.
    pub inplace: bool,
}

/// Optional arguments of [`leaky_relu`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LeakyReluOpts {
    pub negative_slope: f64,
    /// Changes the input instead of making a new tensor.
    pub inplace: bool,
}

impl Default for LeakyReluOpts {
    fn default() -> LeakyReluOpts {
        LeakyReluOpts { negative_slope: 0.01, inplace: false }
    }
}

functions! {
    /// `max(0, x)`
    fn relu, try_relu, relu_opts, try_relu_opts(input: &Tensor; opts: InplaceOpts) {
        if opts.inplace { ops::relu_::call(input) } else { ops::relu::call(input) }
    }

    /// `x * sigmoid(x)`
    fn silu, try_silu, silu_opts, try_silu_opts(input: &Tensor; opts: InplaceOpts) {
        if opts.inplace { ops::silu_::call(input) } else { ops::silu::call(input) }
    }

    /// `x` where it is positive and `negative_slope * x` elsewhere.
    fn leaky_relu, try_leaky_relu, leaky_relu_opts, try_leaky_relu_opts(
        input: &Tensor; opts: LeakyReluOpts
    ) {
        let slope = opts.negative_slope.into();
        if opts.inplace {
            ops::leaky_relu_::call(input, slope)
        } else {
            ops::leaky_relu::call(input, slope)
        }
    }
}
