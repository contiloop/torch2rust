// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/LossNLL.cpp

//! The loss of a classification: the negative logarithm of the probability of the right class.
//! Its kernels, `nll_loss_out_frame` and `nll_loss_backward_out_frame`, are in `torch2rust-cpu`.

use crate::backend::composite;
use crate::core::reduction::Reduction;
use crate::native::loss::check_class_weight;
use crate::tensor_utils::{check_cuda_device, check_dim_size};
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{
    DimVector, MemoryFormat, Result, Scalar, ScalarType, TensorOptions, torch_check,
    torch_check_value,
};

fn check_input_and_target(self_: &Tensor, target: &Tensor) -> Result<()> {
    torch_check!(matches!(self_.dim(), 1 | 2), "input tensor should be 1D or 2D");
    torch_check!(target.dim() <= 1, "0D or 1D target tensor expected, multi-target not supported");
    Ok(())
}

fn check_sizes(fits: bool, self_: &Tensor, target: &Tensor) -> Result<()> {
    torch_check!(
        fits,
        "size mismatch (got input: {:?}, target: {:?})",
        self_.sizes(),
        target.sizes()
    );
    Ok(())
}

pub fn nll_loss_forward_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    _ignore_index: i64,
) -> Result<()> {
    check_cuda_device(
        self_,
        &[Some(target), weight, outputs.maybe_get_output(0), outputs.maybe_get_output(1)],
    )?;
    check_input_and_target(self_, target)?;
    torch_check!(
        matches!(target.dtype(), ScalarType::Long | ScalarType::Byte),
        "expected target dtype to be Long or Byte, but got {}",
        target.dtype()
    );
    if self_.dim() == 1 && target.dim() == 1 {
        torch_check_value!(
            target.numel() == 1,
            "For 1D input, 1D target must have size 1, but got target size: {}",
            target.numel()
        );
    }
    let fits = self_.dim() == 1 || (target.dim() == 1 && self_.try_size(0)? == target.numel());
    check_sizes(fits, self_, target)?;
    check_class_weight(weight, self_.try_size(-1)?)?;
    let sizes = self_.sizes();
    let is_per_row = Reduction::try_from(reduction)? == Reduction::None && sizes.len() == 2;
    let output: &[i64] = if is_per_row { &sizes[..1] } else { &[] };
    outputs.set_output_raw_strided(0, output, None, self_.options())?;
    outputs.set_output_raw_strided(1, &[], None, self_.options())
}

#[allow(clippy::too_many_arguments)]
pub fn nll_loss_backward_shape(
    outputs: &mut StructuredOutputs,
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    _ignore_index: i64,
    total_weight: &Tensor,
) -> Result<()> {
    check_cuda_device(
        self_,
        &[Some(target), weight, Some(grad_output), Some(total_weight), outputs.maybe_get_output(0)],
    )?;
    check_input_and_target(self_, target)?;
    let has_no_batch = self_.dim() == 1 && target.dim() == 0;
    let fits = has_no_batch || (target.dim() == 1 && self_.try_size(0)? == target.numel());
    check_sizes(fits, self_, target)?;
    torch_check!(
        total_weight.numel() == 1,
        "expected total_weight to be a  single element tensor, got: {:?} ({} elements)",
        total_weight.sizes(),
        total_weight.numel()
    );
    torch_check!(
        weight
            .is_none_or(|weight| self_.try_size(-1).is_ok_and(|classes| weight.numel() == classes)),
        "weight tensor should be defined either for all or no classes"
    );
    if Reduction::try_from(reduction)? == Reduction::None && self_.dim() == 2 {
        check_dim_size(grad_output, 1, 0, self_.try_size(0)?)?;
    } else {
        torch_check!(
            grad_output.dim() <= 1 && grad_output.numel() == 1,
            "Expected a single element grad_output tensor, but got: {:?}",
            grad_output.sizes()
        );
    }
    let format = Some(MemoryFormat::Contiguous);
    let options = TensorOptions { memory_format_opt: format, ..self_.options() };
    outputs.set_output_raw_strided(0, &self_.sizes(), None, options)
}

/// What the kernels of the losses get.
pub struct NllLossInputs<'a> {
    pub input: Tensor,
    /// The class of each row or place, as `int64` or `uint8`.
    pub target: &'a Tensor,
    /// One weight for each class, contiguous and of the type of the input.
    pub weight: Option<Tensor>,
    pub reduction: Reduction,
    /// The class of targets that do not count. The kernel checks that the others exist.
    pub ignore_index: i64,
}

impl<'a> NllLossInputs<'a> {
    pub(crate) fn new(
        input: Tensor,
        target: &'a Tensor,
        weight: Option<&Tensor>,
        reduction: i64,
        ignore_index: i64,
    ) -> Result<NllLossInputs<'a>> {
        let contiguous = |tensor: &Tensor| ops::contiguous::call(tensor, MemoryFormat::Contiguous);
        let weight = weight.map(contiguous).transpose()?;
        let reduction = Reduction::try_from(reduction)?;
        let inputs = NllLossInputs { input, target, weight, reduction, ignore_index };
        inputs.check_dtypes(&inputs.weight.iter().collect::<Vec<_>>())?;
        Ok(inputs)
    }

    /// MPS handles empty targets before binding their storage, including CPU targets.
    pub(crate) fn empty_mps_forward(&self, output: &Tensor, total: &Tensor) -> Result<bool> {
        if !self.input.is_mps() || !self.target.is_cpu() || self.target.numel() != 0 {
            return Ok(false);
        }
        if self.reduction == Reduction::Mean {
            ops::fill__scalar::call(output, Scalar::Double(f64::NAN))?;
        } else if self.reduction == Reduction::Sum {
            ops::zero_::call(output)?;
        }
        ops::zero_::call(total)?;
        Ok(true)
    }

    pub(crate) fn check_dtypes(&self, tensors: &[&Tensor]) -> Result<()> {
        for tensor in tensors {
            torch_check!(
                tensor.dtype() == self.input.dtype(),
                "expected scalar type {} but found {}",
                self.input.dtype(),
                tensor.dtype()
            );
        }
        Ok(())
    }
}

/// `nll_loss_forward.output` with the kernel of a backend, which also gets the output and the total
/// weight: the sum of the weights of the targets that count, or 0 if there is a loss for each row. An
/// input without a batch dimension stands for one row, whose class is the first target.
#[allow(clippy::too_many_arguments)]
pub fn nll_loss_forward_out(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    output: &Tensor,
    total_weight: &Tensor,
    kernel: impl FnOnce(&NllLossInputs, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    let input = self_.shallow_clone();
    let inputs = NllLossInputs::new(input, target, weight, reduction, ignore_index)?;
    if inputs.empty_mps_forward(output, total_weight)? {
        return Ok(());
    }
    kernel(&inputs, output, total_weight)
}

/// `nll_loss_backward.grad_input` with the kernel of a backend. It gets the gradient of the output,
/// the total weight, and the gradient of the input, which is zero.
#[allow(clippy::too_many_arguments)]
pub fn nll_loss_backward_out(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    total_weight: &Tensor,
    grad_input: &Tensor,
    kernel: impl FnOnce(&NllLossInputs, &Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    let inputs = nll_loss_backward_inputs(
        grad_output,
        self_,
        target,
        weight,
        reduction,
        ignore_index,
        total_weight,
    )?;
    ops::zero_::call(grad_input)?;
    if self_.numel() == 0 {
        return Ok(());
    }
    kernel(&inputs, grad_output, total_weight, grad_input)
}

/// The arguments of `nll_loss_backward.grad_input` for a kernel that writes the zeros itself.
pub fn nll_loss_backward_inputs<'a>(
    grad_output: &Tensor,
    self_: &Tensor,
    target: &'a Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    total_weight: &Tensor,
) -> Result<NllLossInputs<'a>> {
    let input = self_.shallow_clone();
    let inputs = NllLossInputs::new(input, target, weight, reduction, ignore_index)?;
    inputs.check_dtypes(&[grad_output, total_weight])?;
    Ok(inputs)
}

pub fn nll_loss(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
) -> Result<Tensor> {
    Ok(ops::nll_loss_forward::call(self_, target, weight, reduction, ignore_index)?.0)
}

pub fn nll_loss_out(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    out: &Tensor,
) -> Result<Tensor> {
    let (dtype, device) = (Some(self_.dtype()), Some(self_.device()));
    let total = ops::empty::call(&[0], dtype, None, device, None, None)?;
    let forward = ops::nll_loss_forward_output::call;
    Ok(forward(self_, target, weight, reduction, ignore_index, out, &total)?.0)
}

/// The loss for any number of dimensions, of which the second has the classes.
pub fn nll_loss_nd(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
) -> Result<Tensor> {
    torch_check_value!(self_.dim() >= 1, "Expected 1 or more dimensions (got {})", self_.dim());
    let (sizes, target_sizes) = (self_.sizes(), target.sizes());
    if sizes.len() != 1 {
        torch2rust_c10::torch_check_index!(
            !target_sizes.is_empty(),
            "the target of an input with a batch needs a dimension for the batch"
        );
        torch_check_value!(
            sizes[0] == target_sizes[0],
            "Expected input batch_size ({}) to match target batch_size ({}).",
            sizes[0],
            target_sizes[0]
        );
    }
    if sizes.len() <= 2 {
        return ops::nll_loss::call(self_, target, weight, reduction, ignore_index);
    }
    if sizes.len() == 4 {
        return ops::nll_loss2d::call(self_, target, weight, reduction, ignore_index);
    }
    // Joins the dimensions after the classes, for the operator with two of them.
    let mut out_size = DimVector::from_slice(&sizes[..1]);
    out_size.extend_from_slice(&sizes[2..]);
    torch_check!(
        target_sizes[1..] == sizes[2..],
        "Expected target size {out_size:?}, got {target_sizes:?}"
    );
    let flat = if self_.numel() > 0 { [1, -1] } else { [0, 0] };
    let input = ops::contiguous::call(self_, MemoryFormat::Contiguous)?;
    let input = ops::view::call(&input, &[sizes[0], sizes[1], flat[0], flat[1]])?;
    let flat = if target.numel() > 0 { [1, -1] } else { [0, 0] };
    let target = ops::contiguous::call(target, MemoryFormat::Contiguous)?;
    let target = ops::view::call(&target, &[sizes[0], flat[0], flat[1]])?;
    let loss = ops::nll_loss2d::call(&input, &target, weight, reduction, ignore_index)?;
    if Reduction::try_from(reduction)? == Reduction::None {
        ops::view::call(&loss, &out_size)
    } else {
        Ok(loss)
    }
}

pub fn cross_entropy_loss(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    label_smoothing: f64,
) -> Result<Tensor> {
    let class_dim = i64::from(self_.dim() != 1);
    if self_.is_same_size(target) {
        torch_check!(
            target.is_floating_point(),
            "Expected floating point type for target with class probabilities, got {}",
            target.dtype()
        );
        torch_check!(ignore_index < 0, "ignore_index is not supported for floating point target");
        return prob_target(self_, target, weight, reduction, label_smoothing, class_dim);
    }
    torch_check!(
        label_smoothing <= 1.0,
        "label_smoothing must be between 0.0 and 1.0. Got: {label_smoothing}"
    );
    let _composite = composite(self_.device())?;
    let input = ops::log_softmax::call(self_, class_dim, Some(self_.dtype()))?;
    let loss = ops::nll_loss_nd::call(&input, target, weight, reduction, ignore_index)?;
    if label_smoothing <= 0.0 {
        return Ok(loss);
    }
    smooth_labels(&input, target, weight, reduction, ignore_index, label_smoothing, &loss)
}

/// The weights in a shape that broadcasts along the classes.
fn broadcast_weight(weight: &Tensor, rank: i64, class_dim: i64) -> Result<Tensor> {
    let mut shape = DimVector::from_elem(1, rank as usize);
    shape[class_dim as usize] = weight.numel();
    ops::view::call(weight, &shape)
}

/// The target has the probability of each class.
fn prob_target(
    self_: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    label_smoothing: f64,
    class_dim: i64,
) -> Result<Tensor> {
    let classes = self_.try_size(class_dim)?;
    check_class_weight(weight, classes)?;
    let input = ops::log_softmax::call(self_, class_dim, Some(self_.dtype()))?;
    let mut target = target.shallow_clone();
    if label_smoothing > 0.0 {
        torch_check!(
            label_smoothing <= 1.0,
            "label_smoothing must be between 0.0 and 1.0. Got: {label_smoothing}"
        );
        let scaled = ops::mul_scalar::call(&target, Scalar::Double(1.0 - label_smoothing))?;
        let share = Scalar::Double(label_smoothing / classes as f64);
        target = ops::add_scalar::call(&scaled, share, Scalar::Long(1))?;
    }
    let mut losses = ops::mul::call(&input, &target)?;
    if let Some(weight) = weight {
        losses = ops::mul::call(&losses, &broadcast_weight(weight, input.dim(), class_dim)?)?;
    }
    let negative_sum = || ops::neg::call(&ops::sum::call(&losses, None)?);
    match Reduction::try_from(reduction)? {
        Reduction::None => {
            ops::neg::call(&ops::sum_dim_intlist::call(&losses, Some(&[class_dim]), false, None)?)
        }
        Reduction::Sum => negative_sum(),
        Reduction::Mean if input.numel() == 0 => {
            ops::fill__scalar::call(&negative_sum()?, Scalar::Double(f64::NAN))
        }
        Reduction::Mean => {
            ops::div_scalar::call(&negative_sum()?, Scalar::Long(input.numel() / classes))
        }
    }
}

/// Mixes the loss with that of a target that has the same probability for every class.
fn smooth_labels(
    input: &Tensor,
    target: &Tensor,
    weight: Option<&Tensor>,
    reduction: i64,
    ignore_index: i64,
    label_smoothing: f64,
    loss: &Tensor,
) -> Result<Tensor> {
    let class_dim = i64::from(input.dim() != 1);
    let classes = input.try_size(class_dim)?;
    let weighted = match weight {
        Some(weight) => ops::mul::call(input, &broadcast_weight(weight, input.dim(), class_dim)?)?,
        None => input.shallow_clone(),
    };
    let per_row = ops::sum_dim_intlist::call(&weighted, Some(&[class_dim]), false, None)?;
    let ignored = ops::eq_scalar::call(target, Scalar::Long(ignore_index))?;
    let smooth = ops::masked_fill__scalar::call(&ops::neg::call(&per_row)?, &ignored, 0.0.into())?;
    let smooth = match Reduction::try_from(reduction)? {
        Reduction::None => smooth,
        Reduction::Sum => ops::sum::call(&smooth, None)?,
        Reduction::Mean => {
            // The original selects the targets that count. Giving the others the weight zero is the
            // same and needs no tensor whose size depends on the elements.
            let counted = match weight {
                Some(weight) => {
                    let classes = ops::masked_fill_scalar::call(target, &ignored, Scalar::Long(0))?;
                    let classes = ops::reshape::call(&classes, &[-1])?;
                    let weights = ops::gather::call(weight, 0, &classes, false)?;
                    let ignored = ops::reshape::call(&ignored, &[-1])?;
                    ops::masked_fill__scalar::call(&weights, &ignored, 0.0.into())?
                }
                None => ops::logical_not::call(&ignored)?,
            };
            ops::div::call(&ops::sum::call(&smooth, None)?, &ops::sum::call(&counted, None)?)?
        }
    };
    let share = Scalar::Double(label_smoothing / classes as f64);
    ops::add::call(
        &ops::mul_scalar::call(loss, Scalar::Double(1.0 - label_smoothing))?,
        &ops::mul_scalar::call(&smooth, share)?,
        Scalar::Long(1),
    )
}
