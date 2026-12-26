// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/init.py (missing: trunc_normal_, eye_, dirac_, orthogonal_, sparse_, the deprecated names)
//   merged  torch/csrc/api/include/torch/nn/init.h
//   merged  torch/csrc/api/src/nn/init.cpp

//! Filling parameters with their first values.
//!
//! Each function changes its tensor without recording it for autograd, and returns it. With the same
//! seed, the numbers on the CPU are those of PyTorch on a Mac. The forms of a function are those of
//! [`crate::functional`]: `normal_`, `try_normal_`, `normal__opts` and `try_normal__opts`.
//!
//! ```
//! # torch2rust_autograd::register();
//! # torch2rust_cpu::register();
//! use torch2rust_nn::init::{self, KaimingOpts, Nonlinearity};
//! use torch2rust_nn::Linear;
//!
//! let layer = Linear::new(784, 128);
//! let opts = KaimingOpts { nonlinearity: Nonlinearity::ReLU, ..Default::default() };
//! init::kaiming_normal__opts(&layer.weight, opts);
//! init::zeros_(layer.bias.as_ref().unwrap());
//! ```

use std::fmt;
use std::str::FromStr;
use torch2rust_aten::{Generator, Tensor, ops};
use torch2rust_autograd::no_grad;
use torch2rust_c10::{Error, Result, torch_check_value, torch_error};

/// Defines an enumeration whose values are strings in Python.
macro_rules! named {
    ($(#[$doc:meta])* $name:ident { $($(#[$variant_doc:meta])* $variant:ident = $text:literal,)* } $error:expr) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        pub enum $name { $($(#[$variant_doc])* $variant,)* }

        /// The name in PyTorch.
        impl FromStr for $name {
            type Err = Error;

            fn from_str(name: &str) -> Result<$name> {
                match name {
                    $($text => Ok($name::$variant),)*
                    other => {
                        let message: fn(&str) -> String = $error;
                        Err(torch_error!(Value, "{}", message(other)))
                    }
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self { $($name::$variant => $text,)* })
            }
        }
    };
}

named! {
    /// The function after the weights, which decides how large they should be ([`calculate_gain`]).
    Nonlinearity {
        Linear = "linear",
        Conv1d = "conv1d",
        Conv2d = "conv2d",
        Conv3d = "conv3d",
        ConvTranspose1d = "conv_transpose1d",
        ConvTranspose2d = "conv_transpose2d",
        ConvTranspose3d = "conv_transpose3d",
        Sigmoid = "sigmoid",
        Tanh = "tanh",
        ReLU = "relu",
        LeakyReLU = "leaky_relu",
        SELU = "selu",
    }
    |name| format!("Unsupported nonlinearity {name}")
}

named! {
    /// Which direction keeps its variance.
    FanMode {
        /// The forward pass.
        FanIn = "fan_in",
        /// The backward pass.
        FanOut = "fan_out",
    }
    |name| format!("Mode {name} not supported, please use one of ['fan_in', 'fan_out']")
}

/// The factor by which a function makes the standard deviation smaller. `param` is the slope of
/// `LeakyReLU`, which is 0.01 if it is not given.
pub fn calculate_gain(nonlinearity: Nonlinearity, param: Option<f64>) -> f64 {
    match nonlinearity {
        Nonlinearity::Linear
        | Nonlinearity::Conv1d
        | Nonlinearity::Conv2d
        | Nonlinearity::Conv3d
        | Nonlinearity::ConvTranspose1d
        | Nonlinearity::ConvTranspose2d
        | Nonlinearity::ConvTranspose3d
        | Nonlinearity::Sigmoid => 1.0,
        Nonlinearity::Tanh => 5.0 / 3.0,
        Nonlinearity::ReLU => 2f64.sqrt(),
        Nonlinearity::LeakyReLU => (2.0 / (1.0 + param.unwrap_or(0.01).powi(2))).sqrt(),
        // Found by trying.
        Nonlinearity::SELU => 3.0 / 4.0,
    }
}

/// How many inputs and outputs a weight connects. The dimensions after the second are those of a
/// convolution.
#[doc(hidden)]
pub fn calculate_fan_in_and_fan_out(tensor: &Tensor) -> Result<(i64, i64)> {
    let sizes = tensor.sizes();
    torch_check_value!(
        sizes.len() >= 2,
        "Fan in and fan out can not be computed for tensor with fewer than 2 dimensions"
    );
    let receptive_field_size: i64 = sizes[2..].iter().product();
    Ok((sizes[1] * receptive_field_size, sizes[0] * receptive_field_size))
}

/// The first weights and bias of a linear layer or a convolution. They lie between `-1 / sqrt(fan_in)` and
/// `1 / sqrt(fan_in)`.
pub(crate) fn reset_weight_and_bias(
    weight: &Tensor,
    bias: Option<&crate::Parameter>,
) -> Result<()> {
    let opts = KaimingOpts { a: 5f64.sqrt(), ..Default::default() };
    try_kaiming_uniform__opts(weight, opts)?;
    let Some(bias) = bias else { return Ok(()) };
    let (fan_in, _) = calculate_fan_in_and_fan_out(weight)?;
    let bound = if fan_in > 0 { 1.0 / (fan_in as f64).sqrt() } else { 0.0 };
    let opts = UniformOpts { a: -bound, b: bound, generator: None };
    try_uniform__opts(bias, opts).map(|_| ())
}

/// Optional arguments of [`uniform_`].
#[derive(Clone)]
pub struct UniformOpts<'a> {
    pub a: f64,
    pub b: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for UniformOpts<'_> {
    fn default() -> Self {
        UniformOpts { a: 0.0, b: 1.0, generator: None }
    }
}

/// Optional arguments of [`normal_`].
#[derive(Clone)]
pub struct NormalOpts<'a> {
    pub mean: f64,
    pub std: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for NormalOpts<'_> {
    fn default() -> Self {
        NormalOpts { mean: 0.0, std: 1.0, generator: None }
    }
}

/// Optional arguments of [`xavier_uniform_`] and [`xavier_normal_`].
#[derive(Clone)]
pub struct XavierOpts<'a> {
    /// From [`calculate_gain`].
    pub gain: f64,
    pub generator: Option<&'a Generator>,
}

impl Default for XavierOpts<'_> {
    fn default() -> Self {
        XavierOpts { gain: 1.0, generator: None }
    }
}

/// Optional arguments of [`kaiming_uniform_`] and [`kaiming_normal_`].
#[derive(Clone)]
pub struct KaimingOpts<'a> {
    /// The slope of [`Nonlinearity::LeakyReLU`]. Other functions do not use it.
    pub a: f64,
    pub mode: FanMode,
    pub nonlinearity: Nonlinearity,
    pub generator: Option<&'a Generator>,
}

impl Default for KaimingOpts<'_> {
    fn default() -> Self {
        KaimingOpts {
            a: 0.0,
            mode: FanMode::FanIn,
            nonlinearity: Nonlinearity::LeakyReLU,
            generator: None,
        }
    }
}

/// The standard deviation of weights after He et al., or `None` for a tensor without elements, for
/// which there is nothing to do.
fn kaiming_std(tensor: &Tensor, opts: &KaimingOpts) -> Result<Option<f64>> {
    if tensor.sizes().contains(&0) {
        torch2rust_c10::torch_warn!("Initializing zero-element tensors is a no-op");
        return Ok(None);
    }
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor)?;
    let fan = match opts.mode {
        FanMode::FanIn => fan_in,
        FanMode::FanOut => fan_out,
    };
    Ok(Some(calculate_gain(opts.nonlinearity, Some(opts.a)) / (fan as f64).sqrt()))
}

/// The standard deviation of weights after Glorot and Bengio.
fn xavier_std(tensor: &Tensor, gain: f64) -> Result<f64> {
    let (fan_in, fan_out) = calculate_fan_in_and_fan_out(tensor)?;
    torch_check_value!(fan_in + fan_out > 0, "a tensor without elements has no fan in and fan out");
    Ok(gain * (2.0 / (fan_in + fan_out) as f64).sqrt())
}

/// Defines the forms of a function with optional arguments.
macro_rules! initializers {
    ($(
        $(#[$doc:meta])*
        fn $name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident(
            $tensor:ident, $opts:ident: $opts_ty:ident
        ) $body:block
    )*) => { $(
        $(#[$doc])*
        #[track_caller]
        pub fn $name($tensor: &Tensor) -> Tensor {
            $name_opts($tensor, $opts_ty::default())
        }

        #[doc = concat!("Like [`", stringify!($name), "`], but returns the error.")]
        pub fn $try_name($tensor: &Tensor) -> Result<Tensor> {
            $try_name_opts($tensor, $opts_ty::default())
        }

        #[doc = concat!("[`", stringify!($name), "`] with optional arguments.")]
        #[track_caller]
        pub fn $name_opts($tensor: &Tensor, $opts: $opts_ty) -> Tensor {
            $try_name_opts($tensor, $opts).unwrap_or_else(|error| panic!("{error}"))
        }

        #[doc = concat!("Like [`", stringify!($name_opts), "`], but returns the error.")]
        pub fn $try_name_opts($tensor: &Tensor, $opts: $opts_ty) -> Result<Tensor> {
            let _guard = no_grad();
            $body
        }
    )* };
}

initializers! {
    /// Draws the elements from a uniform distribution between `a` and `b`, by default 0 and 1.
    fn uniform_, try_uniform_, uniform__opts, try_uniform__opts(tensor, opts: UniformOpts) {
        ops::uniform_::call(tensor, opts.a, opts.b, opts.generator)
    }

    /// Draws the elements from a normal distribution, by default the standard one.
    fn normal_, try_normal_, normal__opts, try_normal__opts(tensor, opts: NormalOpts) {
        ops::normal_::call(tensor, opts.mean, opts.std, opts.generator)
    }

    /// Draws the elements from a uniform distribution whose variance suits both the forward and the
    /// backward pass (Glorot and Bengio, 2010).
    fn xavier_uniform_, try_xavier_uniform_, xavier_uniform__opts, try_xavier_uniform__opts(
        tensor, opts: XavierOpts
    ) {
        let bound = 3f64.sqrt() * xavier_std(tensor, opts.gain)?;
        ops::uniform_::call(tensor, -bound, bound, opts.generator)
    }

    /// Like [`xavier_uniform_`], but from a normal distribution.
    fn xavier_normal_, try_xavier_normal_, xavier_normal__opts, try_xavier_normal__opts(
        tensor, opts: XavierOpts
    ) {
        ops::normal_::call(tensor, 0.0, xavier_std(tensor, opts.gain)?, opts.generator)
    }

    /// Draws the elements from a uniform distribution whose variance suits a network with functions
    /// such as `ReLU` (He et al., 2015).
    fn kaiming_uniform_, try_kaiming_uniform_, kaiming_uniform__opts, try_kaiming_uniform__opts(
        tensor, opts: KaimingOpts
    ) {
        let Some(std) = kaiming_std(tensor, &opts)? else { return Ok(tensor.shallow_clone()) };
        let bound = 3f64.sqrt() * std;
        ops::uniform_::call(tensor, -bound, bound, opts.generator)
    }

    /// Like [`kaiming_uniform_`], but from a normal distribution.
    fn kaiming_normal_, try_kaiming_normal_, kaiming_normal__opts, try_kaiming_normal__opts(
        tensor, opts: KaimingOpts
    ) {
        let Some(std) = kaiming_std(tensor, &opts)? else { return Ok(tensor.shallow_clone()) };
        ops::normal_::call(tensor, 0.0, std, opts.generator)
    }
}

/// Fills the tensor with one number.
#[track_caller]
pub fn constant_(tensor: &Tensor, val: f64) -> Tensor {
    try_constant_(tensor, val).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`constant_`], but returns the error.
pub fn try_constant_(tensor: &Tensor, val: f64) -> Result<Tensor> {
    let _guard = no_grad();
    ops::fill__scalar::call(tensor, val.into())
}

/// Fills the tensor with ones.
#[track_caller]
pub fn ones_(tensor: &Tensor) -> Tensor {
    constant_(tensor, 1.0)
}

/// Like [`ones_`], but returns the error.
pub fn try_ones_(tensor: &Tensor) -> Result<Tensor> {
    try_constant_(tensor, 1.0)
}

/// Fills the tensor with zeros.
#[track_caller]
pub fn zeros_(tensor: &Tensor) -> Tensor {
    try_zeros_(tensor).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`zeros_`], but returns the error.
pub fn try_zeros_(tensor: &Tensor) -> Result<Tensor> {
    let _guard = no_grad();
    ops::zero_::call(tensor)
}
