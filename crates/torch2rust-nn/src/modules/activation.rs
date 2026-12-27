// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/modules/activation.py
//   merged  torch/csrc/api/include/torch/nn/modules/activation.h
//   merged  torch/csrc/api/include/torch/nn/options/activation.h
//   merged  torch/csrc/api/src/nn/modules/activation.cpp
//   merged  torch/csrc/api/src/nn/options/activation.cpp

//! Activation functions as modules, and attention.

use super::deep_copy;
use super::linear::{Linear, LinearOpts};
use super::module::{Forward, Training};
use crate::{Module, Parameter, functional, init};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Device, Result, ScalarType, torch_check_value, torch_check_with};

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
    /// The logarithm of the sigmoid.
    LogSigmoid => functional::try_logsigmoid;
    /// Divide by one plus the magnitude.
    Softsign => functional::try_softsign;
    /// Subtract the hyperbolic tangent.
    Tanhshrink => functional::try_tanhshrink;
    /// Softmax over channels of an image or batch of images.
    Softmax2d => softmax2d;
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
    /// Scaled exponential linear unit.
    SELU, SELUOpts, try_selu_opts;
    /// Multiply by the hyperbolic tangent of softplus.
    Mish, MishOpts, try_mish_opts;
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

/// Randomized leaky ReLU.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct RReLU {
    pub lower: f64,
    pub upper: f64,
    pub inplace: bool,
    pub training: Training,
}

/// Optional arguments of [`RReLU::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RReLUOpts {
    pub lower: f64,
    pub upper: f64,
    /// Changes the input instead of making a new tensor.
    pub inplace: bool,
}

impl Default for RReLUOpts {
    fn default() -> RReLUOpts {
        RReLUOpts { lower: 1.0 / 8.0, upper: 1.0 / 3.0, inplace: false }
    }
}

impl RReLU {
    pub fn new() -> RReLU {
        RReLU::default()
    }

    pub fn new_opts(opts: RReLUOpts) -> RReLU {
        RReLU {
            lower: opts.lower,
            upper: opts.upper,
            inplace: opts.inplace,
            training: Training::default(),
        }
    }

    fn extra_repr(&self) -> String {
        let inplace = if self.inplace { ", inplace=True" } else { "" };
        format!("lower={:?}, upper={:?}{inplace}", self.lower, self.upper)
    }
}

impl Default for RReLU {
    fn default() -> RReLU {
        RReLU::new_opts(RReLUOpts::default())
    }
}

forward!(RReLU, |self, input| {
    let opts = functional::RReLUOpts {
        lower: self.lower,
        upper: self.upper,
        training: self.training.get(),
        inplace: self.inplace,
    };
    functional::try_rrelu_opts(input, opts)
});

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
    /// Softmax of the negated input.
    Softmin => try_softmin;
    /// `log(exp(x) / sum(exp(x)))`
    LogSoftmax => try_log_softmax;
}

/// The last layer of [`MultiheadAttention`]. It is a [`Linear`] whose name says that PyTorch does not
/// convert it to small integers.
#[derive(Debug)]
pub struct NonDynamicallyQuantizableLinear(Linear);

impl Module for NonDynamicallyQuantizableLinear {
    fn module_name(&self) -> &str {
        "NonDynamicallyQuantizableLinear"
    }

    fn as_module(&self) -> &dyn Module {
        self
    }

    fn visit_members<'a>(&'a self, visit: &mut dyn FnMut(&str, crate::Member<'a>)) {
        self.0.visit_members(visit);
    }

    fn base(&self) -> Option<&dyn Module> {
        Some(&self.0)
    }

    fn extra_repr(&self) -> String {
        Module::extra_repr(&self.0)
    }
}

impl From<Linear> for NonDynamicallyQuantizableLinear {
    fn from(linear: Linear) -> NonDynamicallyQuantizableLinear {
        NonDynamicallyQuantizableLinear(linear)
    }
}

impl From<NonDynamicallyQuantizableLinear> for Linear {
    fn from(linear: NonDynamicallyQuantizableLinear) -> Linear {
        linear.0
    }
}

impl std::ops::Deref for NonDynamicallyQuantizableLinear {
    type Target = Linear;

    fn deref(&self) -> &Linear {
        &self.0
    }
}

impl Forward<&Tensor> for NonDynamicallyQuantizableLinear {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        self.0.try_forward(input)
    }
}

/// Attention with several heads (Vaswani et al., 2017).
///
/// Each place of the query gets a mean of the values. How much each value counts depends on how well its
/// key fits the query. Every head does this with projections of its own to `embed_dim / num_heads`
/// elements, and a last layer joins the results.
///
/// The inputs have the shape `(places, batch, elements)`, or `(batch, places, elements)` with
/// `batch_first`, or `(places, elements)` without a batch. [`MultiheadAttention::forward`] returns the
/// output and the weights with which each place of the query looked at those of the key, as the mean over
/// the heads. Without the weights it is much faster:
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, MultiheadAttention, MultiheadAttentionForwardOpts};
/// use torch2rust_nn::MultiheadAttentionOpts;
///
/// let opts = MultiheadAttentionOpts { batch_first: true, ..Default::default() };
/// let attention = MultiheadAttention::new_opts(16, 4, opts);
/// let x = randn([2, 5, 16]);
/// let (output, weights) = attention.forward((&x, &x, &x));
/// assert_eq!(output.shape()[..], [2, 5, 16]);
/// assert_eq!(weights.unwrap().shape()[..], [2, 5, 5]);
///
/// let opts = MultiheadAttentionForwardOpts { need_weights: false, ..Default::default() };
/// let (output, weights) = attention.forward_opts(&x, &x, &x, opts);
/// assert!(weights.is_none());
/// ```
///
/// If the masks hide all keys from a place, its output is that of zeros, and with `need_weights` it is
/// NaN, as from PyTorch while a model is trained. In evaluation mode without gradients, PyTorch may use
/// other code on the CPU, which gives NaN in both cases.
#[derive(Debug, Module)]
pub struct MultiheadAttention {
    pub embed_dim: i64,
    pub kdim: i64,
    pub vdim: i64,
    pub num_heads: i64,
    /// The probability with which a weight becomes zero during training.
    pub dropout: f64,
    pub batch_first: bool,
    /// The elements of a head.
    pub head_dim: i64,
    /// The projections of the query, the key and the value below each other, if all inputs have
    /// `embed_dim` elements. Its shape is `(3 * embed_dim, embed_dim)`.
    pub in_proj_weight: Option<Parameter>,
    /// The next three take the place of `in_proj_weight` if the inputs have different numbers of
    /// elements.
    pub q_proj_weight: Option<Parameter>,
    pub k_proj_weight: Option<Parameter>,
    pub v_proj_weight: Option<Parameter>,
    pub in_proj_bias: Option<Parameter>,
    /// One more place of the key, and its value.
    pub bias_k: Option<Parameter>,
    pub bias_v: Option<Parameter>,
    pub out_proj: NonDynamicallyQuantizableLinear,
    pub add_zero_attn: bool,
    pub training: Training,
}

/// Optional arguments of [`MultiheadAttention::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MultiheadAttentionOpts {
    /// The probability with which a weight becomes zero during training.
    pub dropout: f64,
    /// Whether the projections have a bias.
    pub bias: bool,
    /// Adds a learned place to the key and the value.
    pub add_bias_kv: bool,
    /// Adds a place of zeros to the key and the value.
    pub add_zero_attn: bool,
    /// The elements of the key, if they are not `embed_dim`.
    pub kdim: Option<i64>,
    /// The elements of the value, if they are not `embed_dim`.
    pub vdim: Option<i64>,
    /// Whether the batch is the first dimension and not the second.
    pub batch_first: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for MultiheadAttentionOpts {
    fn default() -> MultiheadAttentionOpts {
        MultiheadAttentionOpts {
            dropout: 0.0,
            bias: true,
            add_bias_kv: false,
            add_zero_attn: false,
            kdim: None,
            vdim: None,
            batch_first: false,
            device: None,
            dtype: None,
        }
    }
}

/// Optional arguments of [`MultiheadAttention::forward_opts`].
///
/// A `bool` mask is true at the places that are hidden, which is the opposite of
/// [`functional::scaled_dot_product_attention`]. Other masks are added to the scores.
#[derive(Debug, Clone, Copy)]
pub struct MultiheadAttentionForwardOpts<'a> {
    /// Hides places of the key: `(batch, places)`, or `(places)` without a batch.
    pub key_padding_mask: Option<&'a Tensor>,
    /// Whether to return the weights.
    pub need_weights: bool,
    /// Hides places of the key from places of the query: `(places of the query, places of the key)`, or
    /// `(batch * num_heads, places of the query, places of the key)`.
    pub attn_mask: Option<&'a Tensor>,
    /// Returns the mean of the weights over the heads, and not those of each head.
    pub average_attn_weights: bool,
    /// Says that `attn_mask` hides exactly the later places, so that a faster way can be used.
    pub is_causal: bool,
}

impl Default for MultiheadAttentionForwardOpts<'_> {
    fn default() -> Self {
        MultiheadAttentionForwardOpts {
            key_padding_mask: None,
            need_weights: true,
            attn_mask: None,
            average_attn_weights: true,
            is_causal: false,
        }
    }
}

impl MultiheadAttention {
    #[track_caller]
    pub fn new(embed_dim: i64, num_heads: i64) -> MultiheadAttention {
        MultiheadAttention::new_opts(embed_dim, num_heads, MultiheadAttentionOpts::default())
    }

    /// Like [`MultiheadAttention::new`], but returns the error.
    pub fn try_new(embed_dim: i64, num_heads: i64) -> Result<MultiheadAttention> {
        MultiheadAttention::try_new_opts(embed_dim, num_heads, MultiheadAttentionOpts::default())
    }

    #[track_caller]
    pub fn new_opts(
        embed_dim: i64,
        num_heads: i64,
        opts: MultiheadAttentionOpts,
    ) -> MultiheadAttention {
        MultiheadAttention::try_new_opts(embed_dim, num_heads, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`MultiheadAttention::new_opts`], but returns the error.
    pub fn try_new_opts(
        embed_dim: i64,
        num_heads: i64,
        opts: MultiheadAttentionOpts,
    ) -> Result<MultiheadAttention> {
        let attention = MultiheadAttention::try_uninit_opts(embed_dim, num_heads, opts)?;
        attention.try_reset_parameters()?;
        Ok(attention)
    }

    /// A layer whose projections of the inputs have no values yet. The one of the output has them.
    /// [`MultiheadAttention::try_reset_parameters`] draws the others.
    pub fn try_uninit_opts(
        embed_dim: i64,
        num_heads: i64,
        opts: MultiheadAttentionOpts,
    ) -> Result<MultiheadAttention> {
        torch_check_value!(
            embed_dim > 0 && num_heads > 0,
            "embed_dim and num_heads must be greater than 0, got embed_dim={embed_dim} and \
             num_heads={num_heads} instead"
        );
        torch_check_with!(
            Assertion,
            embed_dim % num_heads == 0,
            "embed_dim must be divisible by num_heads"
        );
        let MultiheadAttentionOpts { bias, device, dtype, .. } = opts;
        let (kdim, vdim) = (opts.kdim.unwrap_or(embed_dim), opts.vdim.unwrap_or(embed_dim));
        let is_packed = kdim == embed_dim && vdim == embed_dim;
        let parameter = |is_there: bool, size: &[i64]| {
            let new =
                || Parameter::try_new(ops::empty::call(size, dtype, None, device, None, None)?);
            is_there.then(new).transpose()
        };
        // The last layer draws its first weights before the projections do.
        let linear = LinearOpts { bias, device, dtype };
        let out_proj = Linear::try_new_opts(embed_dim, embed_dim, linear)?;
        Ok(MultiheadAttention {
            embed_dim,
            kdim,
            vdim,
            num_heads,
            dropout: opts.dropout,
            batch_first: opts.batch_first,
            head_dim: embed_dim / num_heads,
            in_proj_weight: parameter(is_packed, &[3 * embed_dim, embed_dim])?,
            q_proj_weight: parameter(!is_packed, &[embed_dim, embed_dim])?,
            k_proj_weight: parameter(!is_packed, &[embed_dim, kdim])?,
            v_proj_weight: parameter(!is_packed, &[embed_dim, vdim])?,
            in_proj_bias: parameter(bias, &[3 * embed_dim])?,
            bias_k: parameter(opts.add_bias_kv, &[1, 1, embed_dim])?,
            bias_v: parameter(opts.add_bias_kv, &[1, 1, embed_dim])?,
            out_proj: NonDynamicallyQuantizableLinear(out_proj),
            add_zero_attn: opts.add_zero_attn,
            training: Training::default(),
        })
    }

    /// `_reset_parameters`: draws new projections. The weight of the last layer stays, as in the
    /// original.
    pub fn try_reset_parameters(&self) -> Result<()> {
        let projections =
            [&self.in_proj_weight, &self.q_proj_weight, &self.k_proj_weight, &self.v_proj_weight];
        for weight in projections.into_iter().flatten() {
            init::try_xavier_uniform_(weight)?;
        }
        for bias in [&self.in_proj_bias, &self.out_proj.bias].into_iter().flatten() {
            init::try_zeros_(bias)?;
        }
        for bias in [&self.bias_k, &self.bias_v].into_iter().flatten() {
            init::try_xavier_normal_(bias)?;
        }
        Ok(())
    }

    /// Copies the module with its parameters.
    pub(super) fn deep_copy(&self) -> Result<MultiheadAttention> {
        let copy = |parameter: &Option<Parameter>| parameter.as_ref().map(deep_copy).transpose();
        let linear = &self.out_proj;
        Ok(MultiheadAttention {
            embed_dim: self.embed_dim,
            kdim: self.kdim,
            vdim: self.vdim,
            num_heads: self.num_heads,
            dropout: self.dropout,
            batch_first: self.batch_first,
            head_dim: self.head_dim,
            in_proj_weight: copy(&self.in_proj_weight)?,
            q_proj_weight: copy(&self.q_proj_weight)?,
            k_proj_weight: copy(&self.k_proj_weight)?,
            v_proj_weight: copy(&self.v_proj_weight)?,
            in_proj_bias: copy(&self.in_proj_bias)?,
            bias_k: copy(&self.bias_k)?,
            bias_v: copy(&self.bias_v)?,
            out_proj: NonDynamicallyQuantizableLinear(copy_linear(linear)?),
            add_zero_attn: self.add_zero_attn,
            training: Training::new(self.training.get()),
        })
    }

    /// Return a padding mask unchanged, or expand attention masks to batch and head dimensions.
    #[track_caller]
    pub fn merge_masks(
        &self,
        attn_mask: Option<&Tensor>,
        key_padding_mask: Option<&Tensor>,
        query: &Tensor,
    ) -> (Option<Tensor>, Option<i64>) {
        self.try_merge_masks(attn_mask, key_padding_mask, query)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`MultiheadAttention::merge_masks`], but returns the error.
    pub fn try_merge_masks(
        &self,
        attn_mask: Option<&Tensor>,
        key_padding_mask: Option<&Tensor>,
        query: &Tensor,
    ) -> Result<(Option<Tensor>, Option<i64>)> {
        let Some(mask) = attn_mask else {
            return Ok((key_padding_mask.map(Tensor::shallow_clone), key_padding_mask.map(|_| 1)));
        };
        let rank = query.dim();
        torch_check_value!(rank >= 3, "not enough values to unpack (expected 3, got {rank})");
        torch_check_value!(rank == 3, "too many values to unpack (expected 3)");
        let batch = query.try_size(0)?;
        let len = query.try_size(1)?;
        let mut merged = if mask.dim() == 3 {
            ops::view::call(mask, &[batch, -1, len, len])?
        } else {
            let view = ops::view::call(mask, &[1, 1, len, len])?;
            ops::expand::call(&view, &[batch, self.num_heads, -1, -1], false)?
        };
        if let Some(padding) = key_padding_mask {
            let view = ops::view::call(padding, &[batch, 1, 1, len])?;
            let expanded = ops::expand::call(&view, &[-1, self.num_heads, -1, -1], false)?;
            merged = merged.try_add(&expanded)?;
        }
        Ok((Some(merged), Some(2)))
    }

    /// [`Forward::forward`] with optional arguments.
    #[track_caller]
    pub fn forward_opts(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        opts: MultiheadAttentionForwardOpts,
    ) -> (Tensor, Option<Tensor>) {
        self.try_forward_opts(query, key, value, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`MultiheadAttention::forward_opts`], but returns the error.
    pub fn try_forward_opts(
        &self,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        opts: MultiheadAttentionForwardOpts,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let forward = functional::MultiHeadAttentionForwardOpts {
            in_proj_weight: self.in_proj_weight.as_deref(),
            in_proj_bias: self.in_proj_bias.as_deref(),
            bias_k: self.bias_k.as_deref(),
            bias_v: self.bias_v.as_deref(),
            add_zero_attn: self.add_zero_attn,
            dropout_p: self.dropout,
            out_proj_bias: self.out_proj.bias.as_deref(),
            training: self.training.get(),
            key_padding_mask: opts.key_padding_mask,
            need_weights: opts.need_weights,
            attn_mask: opts.attn_mask,
            use_separate_proj_weight: self.in_proj_weight.is_none(),
            q_proj_weight: self.q_proj_weight.as_deref(),
            k_proj_weight: self.k_proj_weight.as_deref(),
            v_proj_weight: self.v_proj_weight.as_deref(),
            static_k: None,
            static_v: None,
            average_attn_weights: opts.average_attn_weights,
            is_causal: opts.is_causal,
        };
        functional::multi_head_attention(
            [query, key, value],
            self.batch_first,
            self.embed_dim,
            self.num_heads,
            &self.out_proj.weight,
            forward,
        )
    }
}

/// Copies a layer with its parameters.
pub(super) fn copy_linear(linear: &Linear) -> Result<Linear> {
    Ok(Linear {
        in_features: linear.in_features,
        out_features: linear.out_features,
        weight: deep_copy(&linear.weight)?,
        bias: linear.bias.as_ref().map(deep_copy).transpose()?,
    })
}

/// The query, the key and the value.
impl Forward<(&Tensor, &Tensor, &Tensor)> for MultiheadAttention {
    /// The output and the weights.
    type Output = (Tensor, Option<Tensor>);

    fn try_forward(
        &self,
        (query, key, value): (&Tensor, &Tensor, &Tensor),
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.try_forward_opts(query, key, value, MultiheadAttentionForwardOpts::default())
    }
}

fn softmax2d(input: &Tensor) -> Result<Tensor> {
    torch_check_value!(
        matches!(input.dim(), 3 | 4),
        "Softmax2d: expected input to be 3D or 4D, got {}D instead",
        input.dim()
    );
    functional::try_softmax(input, -3)
}

fn inplace_suffix(inplace: bool) -> &'static str {
    if inplace { ", inplace=True" } else { "" }
}

pub type ThresholdOpts = functional::InplaceOpts;

#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Threshold {
    pub threshold: f64,
    pub value: f64,
    pub inplace: bool,
}

impl Threshold {
    pub fn new(threshold: f64, value: f64) -> Self {
        Self::new_opts(threshold, value, Default::default())
    }
    pub fn new_opts(threshold: f64, value: f64, opts: ThresholdOpts) -> Self {
        Self { threshold, value, inplace: opts.inplace }
    }
    fn extra_repr(&self) -> String {
        format!(
            "threshold={:?}, value={:?}{}",
            self.threshold,
            self.value,
            inplace_suffix(self.inplace)
        )
    }
}

forward!(Threshold, |self, input| {
    functional::try_threshold_opts(
        input,
        self.threshold,
        self.value,
        ThresholdOpts { inplace: self.inplace },
    )
});

pub type HardtanhOpts = functional::HardtanhOpts;

#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct Hardtanh {
    pub min_val: f64,
    pub max_val: f64,
    pub inplace: bool,
}

impl Hardtanh {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn new_opts(opts: HardtanhOpts) -> Self {
        Self::try_new_opts(opts).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_new_opts(opts: HardtanhOpts) -> Result<Self> {
        let HardtanhOpts { min_val, max_val, inplace } = opts;
        torch_check_with!(
            Assertion,
            max_val > min_val,
            "max_val ({max_val}) must be greater than min_val ({min_val})"
        );
        Ok(Self { min_val, max_val, inplace })
    }
    fn extra_repr(&self) -> String {
        format!(
            "min_val={:?}, max_val={:?}{}",
            self.min_val,
            self.max_val,
            inplace_suffix(self.inplace)
        )
    }
}
impl Default for Hardtanh {
    fn default() -> Self {
        Self::new_opts(Default::default())
    }
}
forward!(Hardtanh, |self, input| {
    let opts = HardtanhOpts { min_val: self.min_val, max_val: self.max_val, inplace: self.inplace };
    functional::try_hardtanh_opts(input, opts)
});

pub type ReLU6Opts = functional::InplaceOpts;
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct ReLU6 {
    pub min_val: f64,
    pub max_val: f64,
    pub inplace: bool,
}
impl ReLU6 {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn new_opts(opts: ReLU6Opts) -> Self {
        Self { min_val: 0., max_val: 6., inplace: opts.inplace }
    }
    fn extra_repr(&self) -> String {
        if self.inplace { "inplace=True".into() } else { String::new() }
    }
}
impl Default for ReLU6 {
    fn default() -> Self {
        Self::new_opts(Default::default())
    }
}
forward!(ReLU6, |self, input| {
    let opts = HardtanhOpts { min_val: self.min_val, max_val: self.max_val, inplace: self.inplace };
    functional::try_hardtanh_opts(input, opts)
});

// These modules expose exactly the settings of the corresponding functional call.
macro_rules! configured_activation {
    ($name:ident, $opts:ident, $settings:ident, $call:ident, {$($field:ident:$ty:ty),+}, |$this:ident| $repr:expr) => {
        pub type $opts = functional::$settings;
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name { $(pub $field:$ty),+ }
        impl Default for $name {
            fn default() -> Self { Self::new_opts(Default::default()) }
        }
        impl $name {
            pub fn new() -> Self { Self::default() }
            pub fn new_opts(opts:$opts) -> Self { Self { $($field:opts.$field),+ } }
            fn extra_repr(&$this) -> String { $repr }
        }
        forward!($name, |self,input| {
            functional::$call(input, functional::$settings { $($field:self.$field),+ })
        });
    }
}

configured_activation!(ELU, ELUOpts, EluOpts, try_elu_opts, {alpha:f64,inplace:bool}, |self|
    format!("alpha={:?}{}",self.alpha,inplace_suffix(self.inplace)));
configured_activation!(CELU, CELUOpts, CeluOpts, try_celu_opts, {alpha:f64,inplace:bool}, |self|
    format!("alpha={:?}{}",self.alpha,inplace_suffix(self.inplace)));
configured_activation!(Hardsigmoid, HardsigmoidOpts, InplaceOpts, try_hardsigmoid_opts, {inplace:bool}, |self| String::new());
configured_activation!(Hardswish, HardswishOpts, InplaceOpts, try_hardswish_opts, {inplace:bool}, |self| String::new());
configured_activation!(GLU, GLUOpts, GluOpts, try_glu_opts, {dim:i64}, |self| format!("dim={}",self.dim));
configured_activation!(Softplus, SoftplusOpts, SoftplusOpts, try_softplus_opts, {beta:f64,threshold:f64}, |self|
    format!("beta={:?}, threshold={:?}",self.beta,self.threshold));
configured_activation!(Hardshrink, HardshrinkOpts, ShrinkOpts, try_hardshrink_opts, {lambd:f64}, |self| format!("{:?}",self.lambd));
configured_activation!(Softshrink, SoftshrinkOpts, ShrinkOpts, try_softshrink_opts, {lambd:f64}, |self| format!("{:?}",self.lambd));

#[derive(Debug, Clone, Copy)]
pub struct PReLUOpts {
    pub num_parameters: i64,
    pub init: f64,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}
impl Default for PReLUOpts {
    fn default() -> Self {
        Self { num_parameters: 1, init: 0.25, device: None, dtype: None }
    }
}

#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct PReLU {
    pub num_parameters: i64,
    pub init: f64,
    pub weight: Parameter,
}
impl Default for PReLU {
    fn default() -> Self {
        Self::new()
    }
}
impl PReLU {
    pub fn new() -> Self {
        Self::new_opts(Default::default())
    }
    pub fn try_new() -> Result<Self> {
        Self::try_new_opts(Default::default())
    }
    pub fn new_opts(opts: PReLUOpts) -> Self {
        Self::try_new_opts(opts).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_new_opts(opts: PReLUOpts) -> Result<Self> {
        let layer = Self::try_uninit_opts(opts)?;
        layer.try_reset_parameters()?;
        Ok(layer)
    }
    #[doc(hidden)]
    pub fn try_uninit_opts(opts: PReLUOpts) -> Result<Self> {
        let PReLUOpts { num_parameters, init, device, dtype } = opts;
        let weight = Parameter::try_new(ops::empty::call(
            &[num_parameters],
            dtype,
            None,
            device,
            None,
            None,
        )?)?;
        Ok(Self { num_parameters, init, weight })
    }
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_reset_parameters(&self) -> Result<()> {
        init::try_constant_(&self.weight, self.init)?;
        Ok(())
    }
    fn extra_repr(&self) -> String {
        format!("num_parameters={}", self.num_parameters)
    }
}
forward!(PReLU, |self, input| functional::try_prelu(input, &self.weight));
