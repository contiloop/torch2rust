// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/normalization.py (missing: CrossMapLRN2d)
//   partial torch/csrc/api/include/torch/nn/modules/normalization.h (missing: CrossMapLRN2d)
//   partial torch/csrc/api/include/torch/nn/options/normalization.h (missing: CrossMapLRN2d)
//   partial torch/csrc/api/src/nn/modules/normalization.cpp (missing: CrossMapLRN2d)
//   merged  torch/csrc/api/src/nn/options/normalization.cpp

//! Layers that shift and scale their inputs to a mean of 0 and a variance of 1.

use super::module::Forward;
use super::{deep_copy, python_bool, python_float};
use crate::{Module, Parameter, functional, init};
use torch2rust_aten::{ExpandingArray, Tensor, ops};
use torch2rust_c10::{Device, Result, ScalarType, torch_check, torch_check_value};

/// The weight and the bias of a normalization.
fn parameters(
    size: &[i64],
    has_weight: bool,
    has_bias: bool,
    dtype: Option<ScalarType>,
    device: Option<Device>,
) -> Result<(Option<Parameter>, Option<Parameter>)> {
    let parameter = |is_there: bool| {
        let new = || Parameter::try_new(ops::empty::call(size, dtype, None, device, None, None)?);
        is_there.then(new).transpose()
    };
    Ok((parameter(has_weight)?, parameter(has_weight && has_bias)?))
}

fn reset(weight: Option<&Parameter>, bias: Option<&Parameter>) -> Result<()> {
    if let Some(weight) = weight {
        init::try_ones_(weight)?;
    }
    bias.map_or(Ok(()), |bias| init::try_zeros_(bias).map(|_| ()))
}

/// Normalizes each sample over its last dimensions: `(x - mean) / sqrt(variance + eps) * weight + bias`.
///
/// `normalized_shape` has the sizes of these dimensions. The weight begins as 1 and the bias as 0.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, LayerNorm};
///
/// // The vectors of 5 words in 20 sentences.
/// let norm = LayerNorm::new(10);
/// assert_eq!(norm.forward(&randn([20, 5, 10])).shape()[..], [20, 5, 10]);
/// // Channels, height and width of images.
/// let norm = LayerNorm::new([5, 10, 10]);
/// assert_eq!(norm.weight.unwrap().shape()[..], [5, 10, 10]);
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct LayerNorm {
    pub normalized_shape: Vec<i64>,
    pub eps: f64,
    pub elementwise_affine: bool,
    /// Has the shape `normalized_shape`.
    pub weight: Option<Parameter>,
    pub bias: Option<Parameter>,
}

/// Optional arguments of [`LayerNorm::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerNormOpts {
    /// Added to the variance, so that no division is by zero.
    pub eps: f64,
    /// Whether there are a weight and a bias.
    pub elementwise_affine: bool,
    /// Without it, there is only the weight.
    pub bias: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for LayerNormOpts {
    fn default() -> LayerNormOpts {
        LayerNormOpts { eps: 1e-5, elementwise_affine: true, bias: true, device: None, dtype: None }
    }
}

impl LayerNorm {
    #[track_caller]
    pub fn new<'a>(normalized_shape: impl Into<ExpandingArray<'a, 1>>) -> LayerNorm {
        LayerNorm::new_opts(normalized_shape, LayerNormOpts::default())
    }

    /// Like [`LayerNorm::new`], but returns the error.
    pub fn try_new<'a>(normalized_shape: impl Into<ExpandingArray<'a, 1>>) -> Result<LayerNorm> {
        LayerNorm::try_new_opts(normalized_shape, LayerNormOpts::default())
    }

    #[track_caller]
    pub fn new_opts<'a>(
        normalized_shape: impl Into<ExpandingArray<'a, 1>>,
        opts: LayerNormOpts,
    ) -> LayerNorm {
        LayerNorm::try_new_opts(normalized_shape, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`LayerNorm::new_opts`], but returns the error.
    pub fn try_new_opts<'a>(
        normalized_shape: impl Into<ExpandingArray<'a, 1>>,
        opts: LayerNormOpts,
    ) -> Result<LayerNorm> {
        let norm = LayerNorm::try_uninit_opts(normalized_shape, opts)?;
        norm.try_reset_parameters()?;
        Ok(norm)
    }

    /// A layer whose parameters have no values yet. [`LayerNorm::try_reset_parameters`] sets them.
    pub fn try_uninit_opts<'a>(
        normalized_shape: impl Into<ExpandingArray<'a, 1>>,
        opts: LayerNormOpts,
    ) -> Result<LayerNorm> {
        let normalized_shape = normalized_shape.into().to_vec();
        let LayerNormOpts { eps, elementwise_affine, bias, device, dtype } = opts;
        let (weight, bias) =
            parameters(&normalized_shape, elementwise_affine, bias, dtype, device)?;
        Ok(LayerNorm { normalized_shape, eps, elementwise_affine, weight, bias })
    }

    /// Sets the weight to 1 and the bias to 0.
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`LayerNorm::reset_parameters`], but returns the error.
    pub fn try_reset_parameters(&self) -> Result<()> {
        reset(self.weight.as_ref(), self.bias.as_ref())
    }

    /// Copies the layer with its parameters.
    pub(super) fn deep_copy(&self) -> Result<LayerNorm> {
        Ok(LayerNorm {
            normalized_shape: self.normalized_shape.clone(),
            eps: self.eps,
            elementwise_affine: self.elementwise_affine,
            weight: self.weight.as_ref().map(deep_copy).transpose()?,
            bias: self.bias.as_ref().map(deep_copy).transpose()?,
        })
    }

    fn extra_repr(&self) -> String {
        let sizes: Vec<String> = self.normalized_shape.iter().map(i64::to_string).collect();
        let comma = if sizes.len() == 1 { "," } else { "" };
        format!(
            "({}{comma}), eps={}, elementwise_affine={}, bias={}",
            sizes.join(", "),
            python_float(self.eps),
            python_bool(self.elementwise_affine),
            python_bool(self.bias.is_some())
        )
    }
}

impl Forward<&Tensor> for LayerNorm {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let (weight, bias) = (self.weight.as_deref(), self.bias.as_deref());
        let opts = functional::NormOpts { weight, bias, eps: self.eps };
        functional::try_layer_norm_opts(input, &self.normalized_shape, opts)
    }
}

/// Normalizes groups of neighbouring channels of each sample, with a weight and a bias for each channel.
///
/// The input has the shape `(batch, channels, ...)`.
///
/// ```
/// # torch2rust_autograd::register();
/// # torch2rust_cpu::register();
/// use torch2rust_aten::functions::randn;
/// use torch2rust_nn::{Forward, GroupNorm};
///
/// // Three groups of two channels.
/// let norm = GroupNorm::new(3, 6);
/// assert_eq!(norm.forward(&randn([20, 6, 10, 10])).shape()[..], [20, 6, 10, 10]);
/// ```
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct GroupNorm {
    pub num_groups: i64,
    pub num_channels: i64,
    pub eps: f64,
    pub affine: bool,
    /// Has the shape `(num_channels)`.
    pub weight: Option<Parameter>,
    pub bias: Option<Parameter>,
}

/// Optional arguments of [`GroupNorm::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GroupNormOpts {
    /// Added to the variance, so that no division is by zero.
    pub eps: f64,
    /// Whether there are a weight and a bias.
    pub affine: bool,
    /// Without it, there is only the weight.
    pub bias: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for GroupNormOpts {
    fn default() -> GroupNormOpts {
        GroupNormOpts { eps: 1e-5, affine: true, bias: true, device: None, dtype: None }
    }
}

impl GroupNorm {
    #[track_caller]
    pub fn new(num_groups: i64, num_channels: i64) -> GroupNorm {
        GroupNorm::new_opts(num_groups, num_channels, GroupNormOpts::default())
    }

    /// Like [`GroupNorm::new`], but returns the error for channels that do not form such groups.
    pub fn try_new(num_groups: i64, num_channels: i64) -> Result<GroupNorm> {
        GroupNorm::try_new_opts(num_groups, num_channels, GroupNormOpts::default())
    }

    #[track_caller]
    pub fn new_opts(num_groups: i64, num_channels: i64, opts: GroupNormOpts) -> GroupNorm {
        GroupNorm::try_new_opts(num_groups, num_channels, opts)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`GroupNorm::new_opts`], but returns the error.
    pub fn try_new_opts(
        num_groups: i64,
        num_channels: i64,
        opts: GroupNormOpts,
    ) -> Result<GroupNorm> {
        let norm = GroupNorm::try_uninit_opts(num_groups, num_channels, opts)?;
        norm.try_reset_parameters()?;
        Ok(norm)
    }

    /// A layer whose parameters have no values yet. [`GroupNorm::try_reset_parameters`] sets them.
    pub fn try_uninit_opts(
        num_groups: i64,
        num_channels: i64,
        opts: GroupNormOpts,
    ) -> Result<GroupNorm> {
        // In Python, the division below fails with a `ZeroDivisionError`.
        torch_check!(num_groups != 0, "Expected num groups to be greater than 0, got {num_groups}");
        torch_check_value!(
            num_channels % num_groups == 0,
            "num_channels ({num_channels}) must be divisible by num_groups ({num_groups})"
        );
        let GroupNormOpts { eps, affine, bias, device, dtype } = opts;
        let (weight, bias) = parameters(&[num_channels], affine, bias, dtype, device)?;
        Ok(GroupNorm { num_groups, num_channels, eps, affine, weight, bias })
    }

    /// Sets the weight to 1 and the bias to 0.
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`GroupNorm::reset_parameters`], but returns the error.
    pub fn try_reset_parameters(&self) -> Result<()> {
        reset(self.weight.as_ref(), self.bias.as_ref())
    }

    fn extra_repr(&self) -> String {
        format!(
            "{}, {}, eps={}, affine={}, bias={}",
            self.num_groups,
            self.num_channels,
            python_float(self.eps),
            python_bool(self.affine),
            python_bool(self.bias.is_some())
        )
    }
}

impl Forward<&Tensor> for GroupNorm {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let (weight, bias) = (self.weight.as_deref(), self.bias.as_deref());
        let opts = functional::NormOpts { weight, bias, eps: self.eps };
        functional::try_group_norm_opts(input, self.num_groups, opts)
    }
}

/// Root mean square normalization over the last dimensions.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct RMSNorm {
    pub normalized_shape: Vec<i64>,
    pub eps: Option<f64>,
    pub elementwise_affine: bool,
    /// Has the shape `normalized_shape`.
    pub weight: Option<Parameter>,
}

/// Optional arguments of [`RMSNorm::new`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RMSNormOpts {
    /// Defaults to machine epsilon of the computation dtype.
    pub eps: Option<f64>,
    /// Whether to learn a weight.
    pub elementwise_affine: bool,
    pub device: Option<Device>,
    pub dtype: Option<ScalarType>,
}

impl Default for RMSNormOpts {
    fn default() -> RMSNormOpts {
        RMSNormOpts { eps: None, elementwise_affine: true, device: None, dtype: None }
    }
}

impl RMSNorm {
    #[track_caller]
    pub fn new<'a>(normalized_shape: impl Into<ExpandingArray<'a, 1>>) -> RMSNorm {
        RMSNorm::new_opts(normalized_shape, RMSNormOpts::default())
    }

    /// Like [`RMSNorm::new`], but returns the error.
    pub fn try_new<'a>(normalized_shape: impl Into<ExpandingArray<'a, 1>>) -> Result<RMSNorm> {
        RMSNorm::try_new_opts(normalized_shape, RMSNormOpts::default())
    }

    #[track_caller]
    pub fn new_opts<'a>(
        normalized_shape: impl Into<ExpandingArray<'a, 1>>,
        opts: RMSNormOpts,
    ) -> RMSNorm {
        RMSNorm::try_new_opts(normalized_shape, opts).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`RMSNorm::new_opts`], but returns the error.
    pub fn try_new_opts<'a>(
        normalized_shape: impl Into<ExpandingArray<'a, 1>>,
        opts: RMSNormOpts,
    ) -> Result<RMSNorm> {
        let norm = RMSNorm::try_uninit_opts(normalized_shape, opts)?;
        norm.try_reset_parameters()?;
        Ok(norm)
    }

    /// A layer whose parameters have no values yet. [`RMSNorm::try_reset_parameters`] sets them.
    pub fn try_uninit_opts<'a>(
        normalized_shape: impl Into<ExpandingArray<'a, 1>>,
        opts: RMSNormOpts,
    ) -> Result<RMSNorm> {
        let normalized_shape = normalized_shape.into().to_vec();
        let RMSNormOpts { eps, elementwise_affine, device, dtype } = opts;
        let (weight, _) = parameters(&normalized_shape, elementwise_affine, false, dtype, device)?;
        Ok(RMSNorm { normalized_shape, eps, elementwise_affine, weight })
    }

    /// Sets the weight to 1.
    #[track_caller]
    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`RMSNorm::reset_parameters`], but returns the error.
    pub fn try_reset_parameters(&self) -> Result<()> {
        reset(self.weight.as_ref(), None)
    }

    fn extra_repr(&self) -> String {
        let sizes: Vec<String> = self.normalized_shape.iter().map(i64::to_string).collect();
        let comma = if sizes.len() == 1 { "," } else { "" };
        format!(
            "({}{comma}), eps={}, elementwise_affine={}",
            sizes.join(", "),
            self.eps.map_or_else(|| "None".to_owned(), python_float),
            python_bool(self.elementwise_affine),
        )
    }
}

impl Forward<&Tensor> for RMSNorm {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = functional::RMSNormOpts { weight: self.weight.as_deref(), eps: self.eps };
        functional::try_rms_norm_opts(input, &self.normalized_shape, opts)
    }
}

pub use functional::LocalResponseNormOpts;

/// Local response normalization across neighbouring channels.
#[derive(Debug, Module)]
#[module(extra_repr)]
pub struct LocalResponseNorm {
    pub size: i64,
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
}

impl LocalResponseNorm {
    pub fn new(size: i64) -> Self {
        Self::new_opts(size, LocalResponseNormOpts::default())
    }

    pub fn new_opts(size: i64, opts: LocalResponseNormOpts) -> Self {
        Self { size, alpha: opts.alpha, beta: opts.beta, k: opts.k }
    }

    fn extra_repr(&self) -> String {
        format!(
            "{}, alpha={}, beta={}, k={}",
            self.size,
            python_float(self.alpha),
            python_float(self.beta),
            python_float(self.k)
        )
    }
}

impl Forward<&Tensor> for LocalResponseNorm {
    type Output = Tensor;

    fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
        let opts = LocalResponseNormOpts { alpha: self.alpha, beta: self.beta, k: self.k };
        functional::try_local_response_norm_opts(input, self.size, opts)
    }
}
