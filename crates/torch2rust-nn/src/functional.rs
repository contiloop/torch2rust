// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/functional.py (missing: the functions of modules that do not exist yet, size_average, reduce)
//   merged  torch/nn/_reduction.py
//   merged  torch/nn/functional.pyi.in
//   merged  torch/csrc/api/include/torch/nn/functional/activation.h
//   merged  torch/csrc/api/include/torch/nn/functional/batchnorm.h
//   merged  torch/csrc/api/include/torch/nn/functional/conv.h
//   merged  torch/csrc/api/include/torch/nn/functional/dropout.h
//   merged  torch/csrc/api/include/torch/nn/functional/linear.h
//   merged  torch/csrc/api/include/torch/nn/functional/loss.h
//   merged  torch/csrc/api/include/torch/nn/functional/pooling.h

//! The functions behind the modules, for models that keep no module for them.
//!
//! Like the operators, a function has up to four forms: `cross_entropy` takes the required arguments,
//! `cross_entropy_opts` also the optional ones, and `try_cross_entropy` and `try_cross_entropy_opts`
//! return the error instead of panicking.

use crate::modules::conv::Padding;
use crate::modules::utils::{OutputSize, Size};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check_value};

pub use torch2rust_aten::Reduction;
pub use torch2rust_aten::functions::{
    avg_pool2d, avg_pool2d_opts, gelu, gelu_opts, linear, linear_opts, max_pool2d, max_pool2d_opts,
    max_pool2d_with_indices, max_pool2d_with_indices_opts, one_hot, one_hot_opts, sigmoid, tanh,
    try_avg_pool2d, try_avg_pool2d_opts, try_gelu, try_gelu_opts, try_linear, try_linear_opts,
    try_max_pool2d, try_max_pool2d_opts, try_max_pool2d_with_indices,
    try_max_pool2d_with_indices_opts, try_one_hot, try_one_hot_opts, try_sigmoid, try_tanh,
};
pub use torch2rust_aten::options::{
    AvgPool2dOpts, GeluOpts, LinearOpts, MaxPool2dOpts, MaxPool2dWithIndicesOpts, OneHotOpts,
};

/// Defines the forms of a function from the one with optional arguments that returns the error.
macro_rules! functions {
    ($(
        $(#[$doc:meta])*
        fn $name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident(
            $($argument:ident: $ty:ty),*; $opts:ident: $opts_ty:ident
        ) $body:block
    )*) => { $(
        $(#[$doc])*
        #[track_caller]
        pub fn $name($($argument: $ty),*) -> Tensor {
            $name_opts($($argument,)* $opts_ty::default())
        }

        #[doc = concat!("Like [`", stringify!($name), "`], but returns the error.")]
        pub fn $try_name($($argument: $ty),*) -> Result<Tensor> {
            $try_name_opts($($argument,)* $opts_ty::default())
        }

        #[doc = concat!("[`", stringify!($name), "`] with optional arguments.")]
        #[track_caller]
        pub fn $name_opts($($argument: $ty,)* $opts: $opts_ty) -> Tensor {
            $try_name_opts($($argument,)* $opts).unwrap_or_else(|error| panic!("{error}"))
        }

        #[doc = concat!("Like [`", stringify!($name_opts), "`], but returns the error.")]
        pub fn $try_name_opts($($argument: $ty,)* $opts: $opts_ty) -> Result<Tensor> $body
    )* };
}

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

/// Optional arguments of [`softmax`] and [`log_softmax`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SoftmaxOpts {
    /// Converts the input to this type first.
    pub dtype: Option<ScalarType>,
}

/// The dimension that old programs mean when they give none.
fn get_softmax_dim(dim: impl Into<Option<i64>>, input: &Tensor) -> i64 {
    dim.into().unwrap_or(if matches!(input.dim(), 0 | 1 | 3) { 0 } else { 1 })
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

    /// `exp(x) / sum(exp(x))` along a dimension. `None` is the choice of an old rule, which PyTorch
    /// warns about: the first dimension for tensors with 0, 1 or 3 dimensions, and else the second.
    fn softmax, try_softmax, softmax_opts, try_softmax_opts(
        input: &Tensor, dim: impl Into<Option<i64>>; opts: SoftmaxOpts
    ) {
        ops::softmax::call(input, get_softmax_dim(dim, input), opts.dtype)
    }

    /// The logarithm of [`softmax`], which is more accurate than two calls.
    fn log_softmax, try_log_softmax, log_softmax_opts, try_log_softmax_opts(
        input: &Tensor, dim: impl Into<Option<i64>>; opts: SoftmaxOpts
    ) {
        ops::log_softmax::call(input, get_softmax_dim(dim, input), opts.dtype)
    }
}

// Dropout.

/// Optional arguments of [`dropout`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DropoutOpts {
    /// The probability with which an element becomes zero.
    pub p: f64,
    /// Without it, nothing changes.
    pub training: bool,
    /// Changes the input instead of making a new tensor.
    pub inplace: bool,
}

impl Default for DropoutOpts {
    fn default() -> DropoutOpts {
        DropoutOpts { p: 0.5, training: true, inplace: false }
    }
}

functions! {
    /// Sets elements to zero with the probability `p`, and divides the others by `1 - p`.
    fn dropout, try_dropout, dropout_opts, try_dropout_opts(input: &Tensor; opts: DropoutOpts) {
        let DropoutOpts { p, training, inplace } = opts;
        torch_check_value!(
            (0.0..=1.0).contains(&p),
            "dropout probability has to be between 0 and 1, but got {p}"
        );
        if inplace {
            ops::dropout_::call(input, p, training)
        } else {
            ops::dropout::call(input, p, training)
        }
    }
}

// Convolutions.

macro_rules! convolutions {
    ($(
        $(#[$doc:meta])*
        $name:ident, $try_name:ident, $name_opts:ident, $try_name_opts:ident, $opts:ident, $dims:literal,
        $same_op:ident;
    )*) => { $(
        #[doc = concat!("Optional arguments of [`", stringify!($name), "`].")]
        #[derive(Debug, Clone, Copy)]
        pub struct $opts<'a> {
            /// Has an element for each channel of the output.
            pub bias: Option<&'a Tensor>,
            pub stride: Size<$dims>,
            pub padding: Padding<$dims>,
            pub dilation: Size<$dims>,
            pub groups: i64,
        }

        impl Default for $opts<'_> {
            fn default() -> Self {
                $opts {
                    bias: None,
                    stride: Size::All(1),
                    padding: Padding::Each([0; $dims]),
                    dilation: Size::All(1),
                    groups: 1,
                }
            }
        }

        functions! {
            $(#[$doc])*
            fn $name, $try_name, $name_opts, $try_name_opts(
                input: &Tensor, weight: &Tensor; opts: $opts
            ) {
                let $opts { bias, stride, padding, dilation, groups } = opts;
                let (stride, dilation) = (stride.each(), dilation.each());
                let padding = match padding {
                    Padding::Each(padding) => {
                        return ops::$name::call(
                            input, weight, bias, &stride, &padding, &dilation, groups,
                        );
                    }
                    Padding::Same => "same",
                    Padding::Valid => "valid",
                };
                ops::$same_op::call(input, weight, bias, &stride, padding, &dilation, groups)
            }
        }
    )* };
}

convolutions! {
    /// Moves the weight over a signal. See [`crate::Conv1d`].
    conv1d, try_conv1d, conv1d_opts, try_conv1d_opts, Conv1dOpts, 1, conv1d_padding;
    /// Moves the weight over an image. See [`crate::Conv2d`].
    conv2d, try_conv2d, conv2d_opts, try_conv2d_opts, Conv2dOpts, 2, conv2d_padding;
}

// Pooling.

/// The means of as many windows as the output shall have elements. See [`crate::AdaptiveAvgPool2d`].
#[track_caller]
pub fn adaptive_avg_pool2d(input: &Tensor, output_size: impl Into<OutputSize>) -> Tensor {
    try_adaptive_avg_pool2d(input, output_size).unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`adaptive_avg_pool2d`], but returns the error.
pub fn try_adaptive_avg_pool2d(
    input: &Tensor,
    output_size: impl Into<OutputSize>,
) -> Result<Tensor> {
    let (output_size, sizes) = (output_size.into(), input.sizes());
    let is_known = matches!(output_size, OutputSize::All(_));
    torch_check_value!(is_known || sizes.len() > 2, "Input dimension should be at least 3");
    let [height, width] = output_size.each();
    let own = |dim: usize| sizes[sizes.len() - dim];
    let size = [height.unwrap_or_else(|| own(2)), width.unwrap_or_else(|| own(1))];
    ops::adaptive_avg_pool2d::call(input, &size)
}

// Normalization.

/// Optional arguments of [`batch_norm`].
#[derive(Debug, Clone, Copy)]
pub struct BatchNormOpts<'a> {
    pub weight: Option<&'a Tensor>,
    pub bias: Option<&'a Tensor>,
    /// Whether to normalize with the statistics of the batch, and to update the running ones.
    pub training: bool,
    /// How much the batch counts for the running statistics.
    pub momentum: f64,
    /// Is added to the variance.
    pub eps: f64,
}

impl Default for BatchNormOpts<'_> {
    fn default() -> Self {
        BatchNormOpts { weight: None, bias: None, training: false, momentum: 0.1, eps: 1e-5 }
    }
}

functions! {
    /// Normalizes each channel over the batch. See [`crate::BatchNorm2d`].
    fn batch_norm, try_batch_norm, batch_norm_opts, try_batch_norm_opts(
        input: &Tensor, running_mean: Option<&Tensor>, running_var: Option<&Tensor>;
        opts: BatchNormOpts
    ) {
        let BatchNormOpts { weight, bias, training, momentum, eps } = opts;
        if training {
            let sizes = input.sizes();
            let count: i64 = input.try_size(0)? * sizes.iter().skip(2).product::<i64>();
            torch_check_value!(
                count != 1,
                "Expected more than 1 value per channel when training, got input size \
                 torch.Size({sizes:?})"
            );
        }
        torch_check_value!(
            !training || eps > 0.0,
            "batch_norm eps must be positive during training, but got {eps}"
        );
        torch_check_value!(eps >= 0.0, "batch_norm eps must be non-negative, but got {eps}");
        ops::batch_norm::call(
            input, weight, bias, running_mean, running_var, training, momentum, eps, true,
        )
    }
}

// Losses.

/// Optional arguments of [`nll_loss`].
#[derive(Debug, Clone, Copy)]
pub struct NllLossOpts<'a> {
    /// How much each class counts.
    pub weight: Option<&'a Tensor>,
    /// Targets with this number do not count.
    pub ignore_index: i64,
    pub reduction: Reduction,
}

impl Default for NllLossOpts<'_> {
    fn default() -> Self {
        NllLossOpts { weight: None, ignore_index: -100, reduction: Reduction::Mean }
    }
}

/// Optional arguments of [`cross_entropy`].
#[derive(Debug, Clone, Copy)]
pub struct CrossEntropyOpts<'a> {
    /// How much each class counts.
    pub weight: Option<&'a Tensor>,
    /// Targets with this number do not count.
    pub ignore_index: i64,
    pub reduction: Reduction,
    /// The part of the probability that is spread over all classes.
    pub label_smoothing: f64,
}

impl Default for CrossEntropyOpts<'_> {
    fn default() -> Self {
        CrossEntropyOpts {
            weight: None,
            ignore_index: -100,
            reduction: Reduction::Mean,
            label_smoothing: 0.0,
        }
    }
}

/// Optional arguments of [`binary_cross_entropy_with_logits`].
#[derive(Debug, Clone, Copy, Default)]
pub struct BinaryCrossEntropyWithLogitsOpts<'a> {
    /// How much each element counts.
    pub weight: Option<&'a Tensor>,
    /// How much more a target of 1 counts than one of 0.
    pub pos_weight: Option<&'a Tensor>,
    pub reduction: Reduction,
}

/// Optional arguments of [`l1_loss`] and [`mse_loss`].
#[derive(Debug, Clone, Copy, Default)]
pub struct LossOpts<'a> {
    pub reduction: Reduction,
    /// How much each element counts. The mean is that of the weighted elements.
    pub weight: Option<&'a Tensor>,
}

/// Applies the weights and the reduction to the losses of the elements.
fn weighted(losses: &Tensor, weight: &Tensor, reduction: Reduction) -> Result<Tensor> {
    let losses = ops::mul::call(losses, weight)?;
    match reduction {
        Reduction::None => Ok(losses),
        Reduction::Sum => ops::sum::call(&losses, None),
        Reduction::Mean => {
            ops::div::call(&ops::sum::call(&losses, None)?, &ops::sum::call(weight, None)?)
        }
    }
}

/// Expands both tensors to their common shape. The original warns if the sizes differ, because that is
/// mostly a mistake.
fn broadcast(input: &Tensor, target: &Tensor) -> Result<(Tensor, Tensor)> {
    let size = torch2rust_aten::expand_utils::infer_size(&input.sizes(), &target.sizes())?;
    Ok((ops::expand::call(input, &size, false)?, ops::expand::call(target, &size, false)?))
}

fn check_weight(weight: &Tensor, input: &Tensor) -> Result<()> {
    torch_check_value!(weight.is_same_size(input), "Weights and input must have the same size.");
    Ok(())
}

functions! {
    /// The negative logarithm of the probability of the right class. `input` has the logarithms of the
    /// probabilities.
    fn nll_loss, try_nll_loss, nll_loss_opts, try_nll_loss_opts(
        input: &Tensor, target: &Tensor; opts: NllLossOpts
    ) {
        let NllLossOpts { weight, ignore_index, reduction } = opts;
        ops::nll_loss_nd::call(input, target, weight, reduction.into(), ignore_index)
    }

    /// The cross entropy between the classes that `input` predicts and the target. See
    /// [`crate::CrossEntropyLoss`].
    fn cross_entropy, try_cross_entropy, cross_entropy_opts, try_cross_entropy_opts(
        input: &Tensor, target: &Tensor; opts: CrossEntropyOpts
    ) {
        let CrossEntropyOpts { weight, ignore_index, reduction, label_smoothing } = opts;
        let reduction = reduction.into();
        ops::cross_entropy_loss::call(
            input, target, weight, reduction, ignore_index, label_smoothing,
        )
    }

    /// The cross entropy of a decision between two classes. See [`crate::BCEWithLogitsLoss`].
    fn binary_cross_entropy_with_logits, try_binary_cross_entropy_with_logits,
        binary_cross_entropy_with_logits_opts, try_binary_cross_entropy_with_logits_opts(
        input: &Tensor, target: &Tensor; opts: BinaryCrossEntropyWithLogitsOpts
    ) {
        torch_check_value!(
            target.is_same_size(input),
            "Target size (torch.Size({:?})) must be the same as input size (torch.Size({:?}))",
            target.sizes(),
            input.sizes()
        );
        let BinaryCrossEntropyWithLogitsOpts { weight, pos_weight, reduction } = opts;
        let reduction = reduction.into();
        ops::binary_cross_entropy_with_logits::call(input, target, weight, pos_weight, reduction)
    }

    /// The mean of `|input - target|`.
    fn l1_loss, try_l1_loss, l1_loss_opts, try_l1_loss_opts(
        input: &Tensor, target: &Tensor; opts: LossOpts
    ) {
        let (expanded, target) = broadcast(input, target)?;
        let Some(weight) = opts.weight else {
            return ops::l1_loss::call(&expanded, &target, opts.reduction.into());
        };
        check_weight(weight, input)?;
        let difference = ops::sub::call(&expanded, &target, 1.into())?;
        weighted(&ops::abs::call(&difference)?, weight, opts.reduction)
    }

    /// The mean of `(input - target)^2`.
    fn mse_loss, try_mse_loss, mse_loss_opts, try_mse_loss_opts(
        input: &Tensor, target: &Tensor; opts: LossOpts
    ) {
        let (expanded, target) = broadcast(input, target)?;
        let Some(weight) = opts.weight else {
            return ops::mse_loss::call(&expanded, &target, opts.reduction.into());
        };
        check_weight(weight, input)?;
        let difference = ops::sub::call(&expanded, &target, 1.into())?;
        weighted(&ops::pow::call(&difference, 2.into())?, weight, opts.reduction)
    }
}
