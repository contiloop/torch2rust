// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Normalization.cpp (missing: instance_norm, batch_norm_update_stats, the operators for other libraries and for the new names of batch_norm, half precision)
//   replaced aten/src/ATen/native/batch_norm.h

//! Batch normalization.

use crate::native::convolution::in_memory_format;
use crate::scalar_ops::wrapped_scalar_tensor;
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{
    DimVector, MemoryFormat, Result, Scalar, ScalarType, TensorOptions, maybe_wrap_dim,
    torch_check, torch_check_value, torch_error,
};

/// The tensors of a batch norm with one element for each channel.
#[derive(Debug, Clone, Copy)]
pub struct PerChannel<'a> {
    /// 1 if it is missing.
    pub weight: Option<&'a Tensor>,
    /// 0 if it is missing.
    pub bias: Option<&'a Tensor>,
    /// There is either none of the next two or both.
    pub running_mean: Option<&'a Tensor>,
    pub running_var: Option<&'a Tensor>,
}

fn check_dims_match_num_input_features(
    name: &str,
    tensor: Option<&Tensor>,
    expected: i64,
) -> Result<()> {
    let actual = tensor.map_or(expected, Tensor::numel);
    torch_check!(actual == expected, "{name} should contain {expected} elements not {actual}");
    Ok(())
}

impl PerChannel<'_> {
    fn check_numbers(&self, channels: i64, training: bool) -> Result<()> {
        torch_check!(
            training || self.running_mean.is_some(),
            "running_mean must be defined in evaluation mode"
        );
        torch_check!(
            training || self.running_var.is_some(),
            "running_var must be defined in evaluation mode"
        );
        for (name, tensor) in [
            ("running_mean", self.running_mean),
            ("running_var", self.running_var),
            ("weight", self.weight),
            ("bias", self.bias),
        ] {
            check_dims_match_num_input_features(name, tensor, channels)?;
        }
        Ok(())
    }

    /// Checks what the original leaves to the caller of `native_batch_norm`.
    fn check(&self, input: &Tensor, training: bool) -> Result<()> {
        torch_check_value!(
            self.running_mean.is_some() == self.running_var.is_some(),
            "running_mean and running_var must either both be None or neither be None"
        );
        self.check_numbers(input.try_size(1)?, training)?;
        let all = [self.weight, self.bias, self.running_mean, self.running_var];
        all.into_iter().flatten().try_for_each(|tensor| check_per_channel(input, tensor))
    }
}

pub(crate) fn statistics_type(input: &Tensor) -> ScalarType {
    if input.device().is_cuda() && input.dtype().is_reduced_floating_type() {
        ScalarType::Float
    } else {
        input.dtype()
    }
}

fn check_per_channel(input: &Tensor, tensor: &Tensor) -> Result<()> {
    torch_check!(
        (tensor.dtype() == input.dtype() || tensor.dtype() == statistics_type(input)) && tensor.device() == input.device(),
        "expected scalar type {} on {} but found {} on {}",
        input.dtype(),
        input.device(),
        tensor.dtype(),
        tensor.device()
    );
    torch_check!(
        tensor.dim() == 1 && tensor.numel() == input.try_size(1)?,
        "expected a tensor with one element for each of the {} channels, but got the size {:?}",
        input.try_size(1)?,
        tensor.sizes()
    );
    Ok(())
}

fn new_per_channel(input: &Tensor, dtype: ScalarType, len: i64) -> Result<Tensor> {
    ops::empty::call(&[len], Some(dtype), None, Some(input.device()), None, None)
}

/// Match the backend index and layout of PyTorch's CUDA fast path. Both
/// paths use our native kernels. The index never selects an external library.
#[allow(clippy::too_many_arguments)]
pub fn _batch_norm_impl_index(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
    _cudnn_enabled: bool,
) -> Result<(Tensor, Tensor, Tensor, Tensor, i64)> {
    let num_features = input.try_size(1)?;
    let reserve = new_per_channel(input, ScalarType::Byte, 0)?;
    if input.numel() == 0 {
        // The original computes statistics on the CPU with twice the precision.
        let is_wide = input.is_cpu() && input.dtype() == ScalarType::Float;
        let dtype = if is_wide { ScalarType::Double } else { input.dtype() };
        let save_mean = new_per_channel(input, dtype, num_features)?;
        let save_invstd = new_per_channel(input, dtype, num_features)?;
        // The result depends on all arguments, so that they get a gradient.
        let mut out = ops::clone::call(input, None)?;
        if let Some(weight) = weight {
            out = ops::mul::call(&out, &ops::select::call(weight, 0, 0)?)?;
        }
        if let Some(bias) = bias {
            out = ops::add::call(&out, &ops::select::call(bias, 0, 0)?, 1.into())?;
        }
        return Ok((out, save_mean, save_invstd, reserve, 0));
    }
    PerChannel { weight, bias, running_mean, running_var }.check_numbers(num_features, training)?;
    // _select_batch_norm_backend consults the global setting, not the
    // deprecated cudnn_enabled argument of this operator.
    let fast = input.device().is_cuda()
        && input.dim() >= 3
        && input.dtype() != ScalarType::BFloat16
        && weight.is_some_and(|w| w.dtype() != ScalarType::BFloat16
            && (input.dtype() != ScalarType::Half || w.dtype() == ScalarType::Float))
        && bias.is_some()
        && running_mean.is_some() == running_var.is_some()
        && input.try_size(0)? <= if training { 880801 } else { 65535 }
        && eps >= 1e-5
        && input.numel() < i64::from(i32::MAX);
    let contiguous = |t: Option<&Tensor>| {
        t.map(|x| ops::contiguous::call(x, MemoryFormat::Contiguous)).transpose()
    };
    let (x, w, b, m, v);
    let (input, weight, bias, running_mean, running_var) = if fast {
        x = ops::contiguous::call(input, input.suggest_memory_format())?;
        w = contiguous(weight)?;
        b = contiguous(bias)?;
        m = contiguous(running_mean)?;
        v = contiguous(running_var)?;
        (&x, w.as_ref(), b.as_ref(), m.as_ref(), v.as_ref())
    } else {
        (input, weight, bias, running_mean, running_var)
    };
    let (out, save_mean, save_invstd) = ops::native_batch_norm::call(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        momentum,
        eps,
    )?;
    let out = if fast { in_memory_format(out, input.suggest_memory_format())? } else { out };
    if fast && !training {
        let empty = || new_per_channel(input, save_mean.dtype(), 0);
        return Ok((out, empty()?, empty()?, reserve, 1));
    }
    Ok((out, save_mean, save_invstd, reserve, i64::from(fast)))
}

#[allow(clippy::too_many_arguments)]
pub fn batch_norm(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
    cudnn_enabled: bool,
) -> Result<Tensor> {
    ops::_batch_norm_impl_index::call(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        momentum,
        eps,
        cudnn_enabled,
    )
    .map(|(output, ..)| output)
}

/// What the kernel of a batch norm computes.
///
/// `output = (input - mean) * invstd * weight + bias`, where `invstd = 1 / sqrt(var + eps)`. In
/// training, the mean and the variance are those of the batch, and in evaluation the running ones.
pub struct BatchNorm<'a> {
    /// Contiguous, with the sizes `[batch, channels, everything else]`, and not empty.
    pub input: &'a Tensor,
    /// Has the layout of the input.
    pub output: &'a Tensor,
    pub per_channel: PerChannel<'a>,
    pub eps: f64,
    /// `None` in evaluation mode.
    pub training: Option<BatchStatistics<'a>>,
}

/// What a batch norm finds out about the batch, with one element for each channel.
pub struct BatchStatistics<'a> {
    pub mean: &'a Tensor,
    /// `1 / sqrt(var + eps)` with the variance that divides by the number of elements `n`, or 0 if both
    /// `var` and `eps` are 0.
    pub invstd: &'a Tensor,
    /// The kernel also updates the running statistics, if there are any, to
    /// `momentum * new + (1 - momentum) * old`. The new variance is the one that divides by `n - 1`.
    pub momentum: f64,
}

/// What the kernel of the backward pass computes. The tensors have the layouts of [`BatchNorm`].
pub struct BatchNormBackward<'a> {
    pub grad_output: &'a Tensor,
    pub input: &'a Tensor,
    pub weight: Option<&'a Tensor>,
    /// The mean and `1 / sqrt(var + eps)` that the forward pass used in training. In evaluation mode the
    /// running mean and variance.
    pub statistics: [&'a Tensor; 2],
    /// Whether the statistics are those of the batch, so that they depend on the input.
    pub training: bool,
    pub eps: f64,
    pub grad_input: Option<&'a Tensor>,
    pub grad_weight: Option<&'a Tensor>,
    pub grad_bias: Option<&'a Tensor>,
}

/// The tensor with the dimensions `[batch, channels, everything else]`, contiguous.
fn as_images(tensor: &Tensor) -> Result<Tensor> {
    let tensor = ops::contiguous::call(tensor, MemoryFormat::Contiguous)?;
    let sizes = tensor.sizes();
    ops::view::call(&tensor, &[sizes[0], sizes[1], sizes[2..].iter().product()])
}

/// The memory format of results that look like the input. A tensor can be contiguous in both formats,
/// and then it counts as one with rows (`suggest_memory_format_contig`).
fn format_like(input: &Tensor) -> MemoryFormat {
    if input.is_contiguous(MemoryFormat::Contiguous) {
        MemoryFormat::Contiguous
    } else {
        input.suggest_memory_format()
    }
}

fn new_like(input: &Tensor, format: MemoryFormat) -> Result<Tensor> {
    let TensorOptions { dtype_opt, device_opt, .. } = input.options();
    ops::empty::call(&input.sizes(), dtype_opt, None, device_opt, None, Some(format))
}

/// `native_batch_norm` with the kernel of a backend.
#[allow(clippy::too_many_arguments)]
pub fn native_batch_norm(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
    kernel: impl FnOnce(&BatchNorm) -> Result<()>,
) -> Result<(Tensor, Tensor, Tensor)> {
    input.try_size(1)?;
    let output = if input.device().is_cuda() {
        ops::empty_like::call(input, None, None, None, None, None)?
    } else {
        new_like(input, format_like(input))?
    };
    let dtype = statistics_type(input);
    let save_mean = new_per_channel(input, dtype, 0)?;
    let save_invstd = new_per_channel(input, dtype, 0)?;
    native_batch_norm_out(
        input,
        weight,
        bias,
        running_mean,
        running_var,
        training,
        momentum,
        eps,
        &output,
        &save_mean,
        &save_invstd,
        kernel,
    )
}

/// `native_batch_norm.out` with the kernel of a backend.
#[allow(clippy::too_many_arguments)]
pub fn native_batch_norm_out(
    input: &Tensor,
    weight: Option<&Tensor>,
    bias: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    training: bool,
    momentum: f64,
    eps: f64,
    out: &Tensor,
    save_mean: &Tensor,
    save_invstd: &Tensor,
    kernel: impl FnOnce(&BatchNorm) -> Result<()>,
) -> Result<(Tensor, Tensor, Tensor)> {
    let per_channel = PerChannel { weight, bias, running_mean, running_var };
    per_channel.check(input, training)?;
    let channels = input.try_size(1)?;
    let cuda = input.device().is_cuda();
    let resized = out.sizes() != input.sizes();
    ops::resize_::call(out, &input.sizes(), None)?;
    check_dtype(input, out)?;
    if cuda {
        // Normalization.cu chooses the channels-last path even for a contiguous
        // tensor with channel stride one. Its row kernel views the spatial axes as one.
        let rows = input.is_contiguous(MemoryFormat::Contiguous);
        if rows && input.strides()[1] != 1 {
            ops::view::call(out, &[input.try_size(0)?, channels, -1])?;
        } else if resized && (rows || input.is_contiguous(MemoryFormat::ChannelsLast)) {
            crate::native::resize::as_strided_(out, &input.sizes(), &input.strides(), None)?;
        } else if resized {
            let strides = crate::expand_utils::infer_dense_strides(&input.sizes(), &input.strides());
            crate::native::resize::as_strided_(out, &input.sizes(), &strides, None)?;
        }
    }
    if training || cuda {
        torch_check!(
            !training || input.numel() != 0 || (cuda && input.try_size(0)? > 0 && channels > 0),
            "input tensor must have at least one element, but got input_sizes = {:?}",
            input.sizes()
        );
        for save in [save_mean, save_invstd] {
            ops::resize_::call(save, &[channels], None)?;
            check_per_channel(input, save)?;
            if cuda && training && input.is_contiguous(MemoryFormat::Contiguous) && input.strides()[1] != 1 {
                torch_check!(save.is_contiguous(MemoryFormat::Contiguous), "expected contiguous batch statistics");
            }
        }
    }
    if cuda && training {
        // An input in rows, or with its channels last, has a kernel of its own if these are dense. The
        // reduction for all others writes both in one loop.
        let is_dense = |x: &Tensor| x.is_contiguous(MemoryFormat::Contiguous);
        let has_own_kernel = (is_dense(input) && input.strides()[1] != 1)
            || (has_channels_last(input) && is_dense(save_mean) && is_dense(save_invstd));
        torch_check!(
            has_own_kernel || save_mean.strides() == save_invstd.strides(),
            "reduce_op(): expected both outputs to have same strides"
        );
    }
    if cuda && !training {
        // Evaluation returns the statistics used by the forward pass as well.
        let mean = running_mean.ok_or_else(|| torch_error!(Runtime, "missing running_mean"))?;
        let var = running_var.ok_or_else(|| torch_error!(Runtime, "missing running_var"))?;
        let invstd = ops::rsqrt::call(&ops::add_scalar::call(var, eps.into(), 1.into())?)?;
        ops::copy_::call(save_mean, mean, false)?;
        ops::copy_::call(save_invstd, &invstd, false)?;
    }
    let results = || (out.shallow_clone(), save_mean.shallow_clone(), save_invstd.shallow_clone());
    if input.numel() == 0 {
        if cuda && training {
            ops::zero_::call(save_mean)?;
            ops::fill__scalar::call(save_invstd, f64::NAN.into())?;
            // The mean of nothing is 0 here, and the variance NaN.
            if let (Some(mean), Some(var)) = (running_mean, running_var) {
                ops::mul_::call(mean, &wrapped_scalar_tensor((1.0 - momentum).into())?)?;
                ops::fill__scalar::call(var, f64::NAN.into())?;
            }
        }
        return Ok(results());
    }
    let images = as_images(input)?;
    // The kernel writes to the output directly if it can.
    let is_direct = out.is_contiguous(MemoryFormat::Contiguous);
    let target =
        if is_direct { out.shallow_clone() } else { new_like(input, MemoryFormat::Contiguous)? };
    let training =
        training.then_some(BatchStatistics { mean: save_mean, invstd: save_invstd, momentum });
    let output = &as_images(&target)?;
    kernel(&BatchNorm { input: &images, output, per_channel, eps, training })?;
    if !is_direct {
        ops::copy_::call(out, &target, false)?;
    }
    Ok(results())
}

/// `batch_norm_use_channels_last_kernels`
fn has_channels_last(tensor: &Tensor) -> bool {
    tensor.is_contiguous(MemoryFormat::ChannelsLast)
        || tensor.is_contiguous(MemoryFormat::ChannelsLast3d)
        || (tensor.is_contiguous(MemoryFormat::Contiguous) && tensor.strides()[1] == 1)
}

fn check_dtype(input: &Tensor, other: &Tensor) -> Result<()> {
    torch_check!(
        other.dtype() == input.dtype() && other.device() == input.device(),
        "expected scalar type {} on {} but found {} on {}",
        input.dtype(),
        input.device(),
        other.dtype(),
        other.device()
    );
    Ok(())
}

/// `native_batch_norm_backward` with the kernel of a backend.
#[allow(clippy::too_many_arguments)]
pub fn native_batch_norm_backward(
    grad_out: &Tensor,
    input: &Tensor,
    weight: Option<&Tensor>,
    running_mean: Option<&Tensor>,
    running_var: Option<&Tensor>,
    save_mean: Option<&Tensor>,
    save_invstd: Option<&Tensor>,
    train: bool,
    eps: f64,
    output_mask: [bool; 3],
    kernel: impl FnOnce(&BatchNormBackward) -> Result<()>,
) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
    let channels = input.try_size(1)?;
    torch_check!(
        grad_out.sizes() == input.sizes(),
        "expected the gradient of the output to have the size {:?} of the input, but got {:?}",
        input.sizes(),
        grad_out.sizes()
    );
    check_dtype(input, grad_out)?;
    let statistics = if train { [save_mean, save_invstd] } else { [running_mean, running_var] };
    let [Some(mean), Some(spread)] = statistics else {
        return Err(torch_error!(
            Runtime,
            "the backward pass of a batch norm needs the mean and the variance that it used"
        ));
    };
    for tensor in [Some(mean), Some(spread), weight].into_iter().flatten() {
        check_per_channel(input, tensor)?;
    }
    let kept = statistics_type(input);
    for (name, tensor) in [("save_mean", mean), ("save_invstd", spread)] {
        // Those of the evaluation come from the module, and are converted.
        torch_check!(
            !train || !input.device().is_cuda() || tensor.dtype() == kept,
            "Expected {name} to have type {kept} but got {}",
            tensor.dtype()
        );
    }
    let [needs_input, needs_weight, needs_bias] = output_mask;
    // CUDA has a separate channels-last reduction that always returns both
    // parameter gradients. Without affine parameters those tensors are empty.
    let cuda = input.device().is_cuda();
    let paired = cuda
        && (train || needs_weight || needs_bias)
        && has_channels_last(input)
        && has_channels_last(grad_out)
        && [Some(mean), Some(spread), weight]
            .into_iter()
            .flatten()
            .all(|x| x.is_contiguous(MemoryFormat::Contiguous));
    if cuda && !paired && (needs_weight || needs_bias) {
        torch_check!(weight.is_some(), "tensor does not have a device");
    }
    let empty_params = paired && weight.is_none();
    let needs_weight = !empty_params && (needs_weight || paired);
    let needs_bias = !empty_params && (needs_bias || paired);
    let is_dense = |tensor: &Tensor| {
        [MemoryFormat::Contiguous, MemoryFormat::ChannelsLast, MemoryFormat::ChannelsLast3d]
            .into_iter()
            .any(|format| tensor.is_contiguous(format))
    };
    let suggested = input.suggest_memory_format();
    let is_alike =
        is_dense(input) && is_dense(grad_out) && suggested == grad_out.suggest_memory_format();
    let format = if cuda && !train {
        MemoryFormat::Contiguous
    } else if is_alike {
        format_like(input)
    } else {
        suggested
    };
    let grad_input = needs_input.then(|| new_like(input, MemoryFormat::Contiguous)).transpose()?;
    let per_channel = |is_needed: bool| {
        is_needed.then(|| new_per_channel(input, input.dtype(), channels)).transpose()
    };
    let (grad_weight, grad_bias) = (per_channel(needs_weight)?, per_channel(needs_bias)?);
    if input.numel() == 0 {
        for grad in [&grad_weight, &grad_bias].into_iter().flatten() {
            ops::zero_::call(grad)?;
        }
    } else if needs_input || needs_weight || needs_bias {
        let grad_images = grad_input.as_ref().map(as_images).transpose()?;
        kernel(&BatchNormBackward {
            grad_output: &as_images(grad_out)?,
            input: &as_images(input)?,
            weight,
            statistics: [mean, spread],
            training: train,
            eps,
            grad_input: grad_images.as_ref(),
            grad_weight: grad_weight.as_ref(),
            grad_bias: grad_bias.as_ref(),
        })?;
    }
    let grad_input = grad_input.map(|grad| in_memory_format(grad, format)).transpose()?;
    if empty_params {
        let empty = || new_per_channel(input, input.dtype(), 0).map(Some);
        return Ok((grad_input, empty()?, empty()?));
    }
    Ok((grad_input, grad_weight, grad_bias))
}

pub fn renorm_shape(
    outputs: &mut StructuredOutputs,
    x: &Tensor,
    p: Scalar,
    _dim: i64,
    maxnorm: Scalar,
) -> Result<()> {
    torch_check!(!p.is_complex(), "renorm: p must be real-valued");
    torch_check!(p.to::<f64>()? > 0., "renorm: non-positive-norm not supported");
    torch_check!(!maxnorm.is_complex(), "renorm: maxnorm must be real-valued");
    torch_check!(maxnorm.to::<f64>()? >= 0., "renorm: expected maxnorm to be >= 0");
    torch_check!(x.dim() > 1, "renorm: input needs at least 2 dimensions");
    outputs.set_output_raw_strided(0, &x.sizes(), None, x.options())
}

pub fn renorm_norm(x: &Tensor, p: Scalar, dim: i64, backward: bool) -> Result<(Tensor, DimVector)> {
    let axis = maybe_wrap_dim(dim, x.dim(), true)?;
    let dims: DimVector = (0..x.dim()).filter(|&d| d != axis).collect();
    let dtype = match x.dtype() {
        ScalarType::Half | ScalarType::BFloat16 => Some(ScalarType::Float),
        ScalarType::ComplexHalf => Some(ScalarType::ComplexFloat),
        ScalarType::Float if backward && x.device().is_cpu() => Some(ScalarType::Double),
        ScalarType::ComplexFloat if backward && x.device().is_cpu() => {
            Some(ScalarType::ComplexDouble)
        }
        _ => None,
    };
    Ok((ops::linalg_vector_norm::call(x, p, Some(&dims), true, dtype)?, dims))
}

pub fn renorm_out(x: &Tensor, p: Scalar, dim: i64, maxnorm: Scalar, out: &Tensor) -> Result<()> {
    let (norm, _) = renorm_norm(x, p, dim, false)?;
    let scale = norm.try_add_scalar(1e-7)?.try_reciprocal()?.try_mul_scalar(maxnorm)?;
    let factor = ops::where_scalarother::call(&norm.try_gt_scalar(maxnorm)?, &scale, 1.into())?;
    ops::mul_out::call(x, &factor.try_to(x.dtype())?, out)?;
    Ok(())
}
