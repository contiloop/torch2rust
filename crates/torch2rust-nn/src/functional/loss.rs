// SPDX-License-Identifier: BSD-3-Clause

pub use crate::modules::loss::{
    HingeEmbeddingLossOpts, KLDivLossOpts, PoissonNLLLossOpts, SmoothL1LossOpts, SoftMarginLossOpts,
};
use torch2rust_autograd::{
    VariableList,
    custom_function::{Function, FunctionCtx, try_apply},
};

fn reduce_loss(loss: Tensor, reduction: Reduction) -> Result<Tensor> {
    match reduction {
        Reduction::None => Ok(loss),
        Reduction::Mean => ops::mean::call(&loss, None),
        Reduction::Sum => ops::sum::call(&loss, None),
    }
}

// Loss.cpp uses different floors for the logarithms and the derivative. Differentiating
// the clamped logs would lose the gradient at both endpoints.
struct BinaryEntropy;

impl Function for BinaryEntropy {
    fn forward(&self, ctx: &mut FunctionCtx, inputs: &VariableList) -> Result<VariableList> {
        let x = inputs[0].as_ref().unwrap();
        let y = inputs[1].as_ref().unwrap();
        let log_x = ops::clamp_min::call(&x.try_log()?, (-100).into())?;
        let log_rest = ops::clamp_min::call(&ops::log1p::call(&x.try_neg()?)?, (-100).into())?;
        let output = y.try_sub_scalar(1)?.try_mul(&log_rest)?.try_sub(&y.try_mul(&log_x)?)?;
        ctx.save_for_backward(inputs.clone());
        Ok(vec![Some(output)])
    }

    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList> {
        let x = ctx.saved_tensors()[0].as_ref().unwrap();
        let y = ctx.saved_tensors()[1].as_ref().unwrap();
        let grad = grads[0].as_ref().unwrap();
        let dx = ctx.needs_input_grad[0]
            .then(|| {
                let denom = x.try_neg()?.try_add_scalar(1)?.try_mul(x)?;
                let denom = ops::clamp_min::call(&denom, (1e-12_f32 as f64).into())?;
                grad.try_mul(&x.try_sub(y)?)?.try_div(&denom)
            })
            .transpose()?;
        let dy = ctx.needs_input_grad[1]
            .then(|| grad.try_mul(&ops::logit::call(x, None)?.try_neg()?))
            .transpose()?;
        Ok(vec![dx, dy])
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HuberLossOpts<'a> {
    pub reduction: Reduction,
    pub delta: f64,
    pub weight: Option<&'a Tensor>,
}

impl Default for HuberLossOpts<'_> {
    fn default() -> Self {
        let opts = crate::HuberLossOpts::default();
        Self { reduction: opts.reduction, delta: opts.delta, weight: None }
    }
}

fn piecewise_loss(input: &Tensor, target: &Tensor, cutoff: f64, smooth: bool) -> Result<Tensor> {
    let (x, y) = broadcast(input, target)?;
    let d = x.try_sub(&y)?.try_abs()?;
    if cutoff == 0.0 {
        return Ok(d);
    }
    torch_check!(d.dtype().is_floating_type(), "expected a floating point tensor");
    let quadratic = d.try_mul_scalar(0.5)?.try_mul(&d)?;
    let linear = d.try_sub_scalar(0.5 * cutoff)?;
    let (low, high) = if smooth {
        (quadratic.try_div_scalar(cutoff)?, linear)
    } else {
        (quadratic, linear.try_mul_scalar(cutoff)?)
    };
    ops::where_self::call(&ops::lt_scalar::call(&d, cutoff.into())?, &low, &high)
}

functions! {
    /// Binary cross entropy of probabilities.
    fn binary_cross_entropy, try_binary_cross_entropy,
        binary_cross_entropy_opts, try_binary_cross_entropy_opts(
        input: &Tensor, target: &Tensor; opts: LossOpts
    ) {
        torch_check_value!(
            input.is_same_size(target),
            "Using a target size (torch.Size({:?})) that is different to the input size (torch.Size({:?})) is deprecated. Please ensure they have the same size.",
            target.sizes(),
            input.sizes()
        );
        torch_check!(
            input.dtype() == target.dtype() && input.dtype().is_floating_type(),
            "binary_cross_entropy expects matching floating point types"
        );
        for (name, t) in [("input", input), ("target", target)] {
            let valid = ops::logical_and::call(
                &ops::ge_scalar::call(t, 0.into())?,
                &ops::le_scalar::call(t, 1.into())?,
            )?;
            torch_check!(
                ops::all::call(&valid)?.try_item()?.to::<bool>()?,
                "all elements of {name} should be between 0 and 1"
            );
        }
        let inputs = vec![Some(input.shallow_clone()), Some(target.shallow_clone())];
        let mut loss = try_apply(std::sync::Arc::new(BinaryEntropy), inputs)?.remove(0).unwrap();
        if let Some(w) = opts.weight {
            torch_check!(
                !w.requires_grad(),
                "The function 'binary_cross_entropy' is not differentiable with respect to argument 'weight'. This input cannot have requires_grad True."
            );
            let weight = ops::expand::call(w, &input.sizes(), false)?;
            loss = loss.try_mul(&weight)?.try_to(input.dtype())?;
        }
        reduce_loss(loss, opts.reduction)
    }

    /// Quadratic near zero and linear beyond beta.
    fn smooth_l1_loss, try_smooth_l1_loss,
        smooth_l1_loss_opts, try_smooth_l1_loss_opts(
        input: &Tensor, target: &Tensor; opts: SmoothL1LossOpts
    ) {
        torch_check!(opts.beta >= 0., "smooth_l1_loss does not support negative values for beta.");
        reduce_loss(piecewise_loss(input, target, opts.beta, true)?, opts.reduction)
    }

    /// Huber loss with optional element weights.
    fn huber_loss, try_huber_loss,
        huber_loss_opts, try_huber_loss_opts(
        input: &Tensor, target: &Tensor; opts: HuberLossOpts
    ) {
        torch_check!(opts.delta > 0., "huber_loss does not support non-positive values for delta.");
        let mut loss = piecewise_loss(input, target, opts.delta, false)?;
        if let Some(w) = opts.weight {
            check_weight(w, input)?;
            loss = loss.try_mul(w)?;
        }
        reduce_loss(loss, opts.reduction)
    }

    /// Divergence from a target distribution to log probabilities.
    fn kl_div, try_kl_div,
        kl_div_opts, try_kl_div_opts(
        input: &Tensor, target: &Tensor; opts: KLDivLossOpts
    ) {
        torch_check!(
            !input.dtype().is_complex_type() && !target.dtype().is_complex_type(),
            "kl_div: Complex inputs not supported."
        );
        torch_check!(
            input.dtype().is_floating_type() && target.dtype().is_floating_type(),
            "kl_div: Integral inputs not supported."
        );
        let loss = if opts.log_target {
            target.try_exp()?.try_mul(&target.try_sub(input)?)?
        } else {
            ops::xlogy::call(target, target)?.try_sub(&target.try_mul(input)?)?
        };
        if opts.reduction == "batchmean" {
            let total = ops::sum::call(&loss, None)?;
            return if input.dim() == 0 { Ok(total) } else { total.try_div_scalar(input.try_size(0)?) };
        }
        if opts.reduction == "mean" {
            torch2rust_c10::torch_warn!(
                "reduction: 'mean' divides the total loss by both the batch size and the support size.'batchmean' divides only by the batch size, and aligns with the KL div math definition.'mean' will be changed to behave the same as 'batchmean' in the next major release."
            );
        }
        reduce_loss(loss, opts.reduction.parse()?)
    }

    /// Logistic loss for labels of either sign.
    fn soft_margin_loss, try_soft_margin_loss,
        soft_margin_loss_opts, try_soft_margin_loss_opts(
        input: &Tensor, target: &Tensor; opts: SoftMarginLossOpts
    ) {
        let target = ops::expand::call(target, &input.sizes(), false)?;
        let z = input.try_neg()?.try_mul(&target)?.try_to(input.dtype())?.try_exp()?;
        reduce_loss(ops::log1p::call(&z)?, opts.reduction)
    }

    /// Hinge loss on distances.
    fn hinge_embedding_loss, try_hinge_embedding_loss,
        hinge_embedding_loss_opts, try_hinge_embedding_loss_opts(
        input: &Tensor, target: &Tensor; opts: HingeEmbeddingLossOpts
    ) {
        let gap = ops::clamp_min::call(&input.try_neg()?.try_add_scalar(opts.margin)?, 0.into())?;
        let a = ops::where_scalarother::call(&ops::ne_scalar::call(target, 1.into())?, &gap, 0.into())?;
        let b =
            ops::where_scalarother::call(&ops::ne_scalar::call(target, (-1).into())?, input, 0.into())?;
        reduce_loss(a.try_add(&b)?, opts.reduction)
    }

    /// Average logistic loss over classes before reducing the batch.
    fn multilabel_soft_margin_loss, try_multilabel_soft_margin_loss,
        multilabel_soft_margin_loss_opts, try_multilabel_soft_margin_loss_opts(
        input: &Tensor, target: &Tensor; opts: LossOpts
    ) {
        let positive = target.try_mul(&ops::log_sigmoid::call(input)?)?;
        let negative = target
            .try_neg()?
            .try_add_scalar(1)?
            .try_mul(&ops::log_sigmoid::call(&input.try_neg()?)?)?;
        let mut loss = positive.try_add(&negative)?.try_neg()?;
        if let Some(w) = opts.weight {
            loss = loss.try_mul(w)?;
        }
        let dim = input.dim() - 1;
        let sum = ops::sum_dim_intlist::call(&loss, Some(&[dim]), false, None)?;
        reduce_loss(sum.try_div_scalar(input.try_size(dim)?)?, opts.reduction)
    }

    /// Negative log likelihood for Poisson counts.
    fn poisson_nll_loss, try_poisson_nll_loss,
        poisson_nll_loss_opts, try_poisson_nll_loss_opts(
        input: &Tensor, target: &Tensor; opts: PoissonNLLLossOpts
    ) {
        let mut loss = if opts.log_input {
            input.try_exp()?.try_sub(&target.try_mul(input)?)?
        } else {
            input.try_sub(&target.try_mul(&input.try_add_scalar(opts.eps)?.try_log()?)?)?
        };
        if opts.full {
            let log = target.try_mul_scalar(std::f64::consts::TAU)?.try_log()?.try_mul_scalar(0.5)?;
            let stirling = target.try_mul(&target.try_log()?)?.try_sub(target)?.try_add(&log)?;
            loss = loss.try_add(&ops::where_scalarself::call(
                &ops::le_scalar::call(target, 1.into())?,
                0.into(),
                &stirling,
            )?)?;
        }
        reduce_loss(loss, opts.reduction)
    }
}
