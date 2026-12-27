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

pub use crate::{
    CosineEmbeddingLossOpts, CosineSimilarityOpts, GaussianNLLLossOpts, MarginRankingLossOpts,
    PairwiseDistanceOpts, TripletMarginLossOpts,
};

// Both cosine similarity and Gaussian NLL clamp a copy outside autograd.
// The gradient must still pass through values below epsilon.
fn clamp_copy(t: &Tensor, eps: f64) -> Result<Tensor> {
    let copy = ops::clone::call(t, None)?;
    let _guard = no_grad();
    ops::clamp_min_::call(&copy, eps.into())
}

fn cosine_unit(t: &Tensor, size: &[i64], dtype: ScalarType, dim: i64, eps: f64) -> Result<Tensor> {
    let x = if t.dtype().is_floating_type() { t.shallow_clone() } else { t.try_to(dtype)? };
    let x = ops::expand::call(&x, size, false)?;
    let norm = ops::linalg_vector_norm::call(&x, 2.into(), Some(&[dim]), true, None)?;
    x.try_div(&clamp_copy(&norm, eps)?)
}

fn sum_axis(t: &Tensor, dim: i64) -> Result<Tensor> {
    ops::sum_dim_intlist::call(t, Some(&[dim]), false, None)
}

functions! {
    /// Distance along the last dimension.
    fn pairwise_distance, try_pairwise_distance,
        pairwise_distance_opts, try_pairwise_distance_opts(
        x1: &Tensor, x2: &Tensor; opts: PairwiseDistanceOpts
    ) {
        ops::pairwise_distance::call(x1, x2, opts.p, opts.eps, opts.keepdim)
    }

    /// Dot product after normalizing the vectors independently.
    fn cosine_similarity, try_cosine_similarity,
        cosine_similarity_opts, try_cosine_similarity_opts(
        x1: &Tensor, x2: &Tensor; opts: CosineSimilarityOpts
    ) {
        let dtype = torch2rust_aten::native::type_properties::result_type([x1, x2])?;
        torch_check!(
            dtype.is_floating_type(),
            "expected common dtype to be floating point, yet common dtype is {dtype}"
        );
        torch_check!(opts.eps >= 0., "eps must be non-negative, got: {}", opts.eps);
        let size = torch2rust_aten::expand_utils::infer_size(&x1.sizes(), &x2.sizes())?;
        let a = cosine_unit(x1, &size, dtype, opts.dim, opts.eps)?;
        let b = cosine_unit(x2, &size, dtype, opts.dim, opts.eps)?;
        sum_axis(&a.try_mul(&b)?, opts.dim)
    }

    /// The hinge on the signed difference between two rankings.
    fn margin_ranking_loss, try_margin_ranking_loss,
        margin_ranking_loss_opts, try_margin_ranking_loss_opts(
        input1: &Tensor, input2: &Tensor, target: &Tensor; opts: MarginRankingLossOpts
    ) {
        torch_check!(
            input1.dim() == input2.dim() && input1.dim() == target.dim(),
            "margin_ranking_loss : All input tensors should have same dimension but got sizes: input1: torch.Size({:?}), input2: torch.Size({:?}), target: torch.Size({:?}) ",
            input1.sizes(),
            input2.sizes(),
            target.sizes()
        );
        let gap = target.try_neg()?.try_mul(&input1.try_sub(input2)?)?.try_add_scalar(opts.margin)?;
        reduce_loss(ops::clamp_min::call(&gap, 0.into())?, opts.reduction)
    }

    /// Pull similar pairs together and push dissimilar pairs below the margin.
    fn cosine_embedding_loss, try_cosine_embedding_loss,
        cosine_embedding_loss_opts, try_cosine_embedding_loss_opts(
        input1: &Tensor, input2: &Tensor, target: &Tensor; opts: CosineEmbeddingLossOpts
    ) {
        let dim = target.dim();
        torch_check!(dim <= 1, "0D or 1D target tensor expected, multi-target not supported");
        torch_check!(
            input1.dim() == dim + 1 && input2.dim() == dim + 1,
            "{dim}D target tensor expects {}D input tensors, but found inputs with sizes {:?} and {:?}.",
            dim + 1,
            input1.sizes(),
            input2.sizes()
        );
        let mag = |x: &Tensor| sum_axis(&x.try_mul(x)?, dim)?.try_add_scalar(1e-12_f32 as f64);
        let denom = ops::sqrt::call(&mag(input1)?.try_mul(&mag(input2)?)?)?;
        let cos = sum_axis(&input1.try_mul(input2)?, dim)?.try_div(&denom)?;
        let pos = cos.try_neg()?.try_add_scalar(1)?;
        let neg = ops::clamp_min::call(&cos.try_sub_scalar(opts.margin)?, 0.into())?;
        let pos = ops::where_scalarother::call(&target.try_eq_scalar(1)?, &pos, 0.into())?;
        let neg = ops::where_scalarother::call(&target.try_eq_scalar(-1)?, &neg, 0.into())?;
        reduce_loss(pos.try_add(&neg)?, opts.reduction)
    }

    /// Margin between the positive and negative distances.
    fn triplet_margin_loss, try_triplet_margin_loss,
        triplet_margin_loss_opts, try_triplet_margin_loss_opts(
        anchor: &Tensor, positive: &Tensor, negative: &Tensor; opts: TripletMarginLossOpts
    ) {
        check_triplet(anchor, positive, negative, opts.margin)?;
        let distance = |x, y| ops::pairwise_distance::call(x, y, opts.p, opts.eps, false);
        let pos = distance(anchor, positive)?;
        let neg = distance(anchor, negative)?;
        let swap = opts.swap.then(|| distance(positive, negative)).transpose()?;
        try_triplet_reduction(&pos, &neg, swap.as_ref(), opts.margin, opts.reduction)
    }

    /// Negative log likelihood for a Gaussian prediction.
    fn gaussian_nll_loss, try_gaussian_nll_loss,
        gaussian_nll_loss_opts, try_gaussian_nll_loss_opts(
        input: &Tensor, target: &Tensor, var: &Tensor; opts: GaussianNLLLossOpts
    ) {
        torch_check_value!(
            !ops::any::call(&ops::lt_scalar::call(var, 0.into())?)?.try_item()?.to::<bool>()?,
            "var has negative entry/entries"
        );
        let shape = input.sizes();
        let dims = var.sizes();
        let var = if shape == dims {
            var.shallow_clone()
        } else if shape.split_last().is_some_and(|(_, s)| s == dims.as_slice()) {
            ops::unsqueeze::call(var, -1)?
        } else {
            let mismatches =
                shape.iter().zip(&dims).filter(|(a, b)| a != b).map(|(_, b)| *b).sum::<i64>();
            torch_check_value!(input.dim() == var.dim() && mismatches == 1, "var is of incorrect size");
            var.shallow_clone()
        };
        let var = clamp_copy(&var, opts.eps)?;
        let scaled = input.try_sub(target)?.try_pow(2)?.try_div(&var)?;
        let mut loss = var.try_log()?.try_add(&scaled)?.try_mul_scalar(0.5)?;
        if opts.full {
            loss = loss.try_add_scalar(0.5 * std::f64::consts::TAU.ln())?;
        }
        reduce_loss(loss, opts.reduction)
    }
}

#[doc(hidden)]
pub fn check_triplet(a: &Tensor, p: &Tensor, n: &Tensor, margin: f64) -> Result<()> {
    check_margin(margin)?;
    torch_check!(
        a.dim() == p.dim() && a.dim() == n.dim(),
        "The anchor, positive, and negative tensors are expected to have the same number of dimensions, but got: anchor {}D, positive {}D, and negative {}D inputs",
        a.dim(),
        p.dim(),
        n.dim()
    );
    Ok(())
}

#[doc(hidden)]
pub fn try_triplet_reduction(
    pos: &Tensor,
    neg: &Tensor,
    swap: Option<&Tensor>,
    margin: f64,
    reduction: Reduction,
) -> Result<Tensor> {
    let neg =
        if let Some(other) = swap { ops::minimum::call(neg, other)? } else { neg.shallow_clone() };
    let gap = pos.try_add_scalar(margin)?.try_sub(&neg)?;
    reduce_loss(ops::clamp_min::call(&gap, 0.into())?, reduction)
}

#[doc(hidden)]
pub fn check_margin(margin: f64) -> Result<()> {
    torch_check_value!(margin > 0., "margin must be greater than 0, got {margin}");
    Ok(())
}

#[doc(hidden)]
pub fn try_variance_like(input: &Tensor, value: f64) -> Result<Tensor> {
    torch_check_value!(value >= 0., "var has negative entry/entries");
    ops::ones_like::call(input, None, None, None, None, None)?.try_mul_scalar(value)
}

pub use crate::{MultiLabelMarginLossOpts, MultiMarginLossOpts, TripletMarginWithDistanceLossOpts};

#[doc(hidden)]
pub fn check_multi_margin(p: i64, weight: Option<&Tensor>) -> Result<()> {
    torch_check_value!(p == 1 || p == 2, "only p == 1 and p == 2 supported");
    torch_check_value!(weight.is_none_or(|w| w.dim() == 1), "weight must be one-dimensional");
    Ok(())
}

fn margin_shape(input: &Tensor, target: &Tensor, min: i64) -> Result<(i64, i64)> {
    let classes = input.sizes().last().copied().unwrap_or(1);
    torch_check!(
        input.dim() <= 2 && classes > 0,
        "Expected non-empty vector or matrix with optional 0-dim batch size, but got: {:?}",
        input.sizes()
    );
    torch_check!(
        target.dtype() == ScalarType::Long,
        "expected scalar type Long but found {}",
        target.dtype()
    );
    torch_check!(
        matches!(input.dtype(), ScalarType::Float | ScalarType::Double),
        "expected Float or Double scores"
    );
    if target.numel() > 0 {
        let lo = ops::min::call(target)?.try_item()?.to::<i64>()?;
        let hi = ops::max::call(target)?.try_item()?.to::<i64>()?;
        torch_check!(lo >= min && hi < classes, "target out of range");
    }
    Ok((input.numel() / classes, classes))
}

functions! {
    /// Multiclass hinge loss with a linear or squared penalty.
    fn multi_margin_loss, try_multi_margin_loss,
        multi_margin_loss_opts, try_multi_margin_loss_opts(
        input: &Tensor, target: &Tensor; opts: MultiMarginLossOpts
    ) {
        check_multi_margin(opts.p, opts.weight.as_ref())?;
        let (batch, classes) = margin_shape(input, target, 0)?;
        torch_check!(
            target.dim() <= 1 && target.numel() == batch,
            "multi_margin_loss: target tensor should be 1-D with size equal to the number of input samples (batch size). Expected target size [{batch}], but got {:?}. Input has shape {:?}.",
            target.sizes(),
            input.sizes()
        );
        let x = ops::reshape::call(input, &[batch, classes])?;
        let labels = ops::reshape::call(target, &[batch, 1])?;
        let correct = ops::gather::call(&x, 1, &labels, false)?;
        let gap = correct.try_neg()?.try_add_scalar(opts.margin)?.try_add(&x)?;
        let indices = ops::arange::call(
            classes.into(),
            Some(ScalarType::Long),
            None,
            Some(input.device()),
            None,
        )?;
        let mask = ops::logical_and::call(&ops::ne::call(&indices, &labels)?, &gap.try_gt_scalar(0)?)?;
        let mut loss = ops::where_scalarother::call(&mask, &gap, 0.into())?;
        if opts.p == 2 {
            loss = loss.try_mul(&loss)?;
        }
        if let Some(w) = opts.weight {
            torch_check!(
                w.numel() == classes,
                "inconsistent weight size, expected {classes} but got {:?}",
                w.sizes()
            );
            torch_check!(
                w.dtype() == input.dtype(),
                "expected scalar type {} but found {}",
                input.dtype(),
                w.dtype()
            );
            torch_check!(
                !w.requires_grad(),
                "The function 'multi_margin_loss' is not differentiable with respect to argument 'weight'."
            );
            let weight = ops::index_select::call(&w, 0, &ops::reshape::call(target, &[batch])?)?;
            loss = loss.try_mul(&ops::unsqueeze::call(&weight, 1)?)?;
        }
        let loss = sum_axis(&loss, 1)?.try_div_scalar(classes)?;
        reduce_loss(ops::reshape::call(&loss, &target.sizes())?, opts.reduction)
    }

    /// Compare each label before the first -1 against all non-target classes.
    fn multilabel_margin_loss, try_multilabel_margin_loss,
        multilabel_margin_loss_opts, try_multilabel_margin_loss_opts(
        input: &Tensor, target: &Tensor; opts: MultiLabelMarginLossOpts
    ) {
        let (batch, classes) = margin_shape(input, target, -1)?;
        let valid_shape = if input.dim() < 2 {
            target.dim() < 2 && target.numel() == classes
        } else {
            target.is_same_size(input)
        };
        torch_check!(
            valid_shape,
            "inconsistent target size: {:?} for input of size: {:?}",
            target.sizes(),
            input.sizes()
        );
        let x = ops::reshape::call(input, &[batch, classes])?;
        let labels = ops::reshape::call(target, &[batch, classes])?;
        let stops = ops::cumsum::call(&labels.try_eq_scalar(-1)?, 1, Some(ScalarType::Long))?;
        let active = stops.try_eq_scalar(0)?;
        let safe = ops::where_scalarother::call(&active, &labels, 0.into())?;
        let zeros = ops::zeros_like::call(&labels, None, None, None, None, None)?;
        let counts = ops::scatter_add::call(&zeros, 1, &safe, &active.try_to(ScalarType::Long)?)?;
        let excluded = counts.try_eq_scalar(0)?;
        let scores = ops::gather::call(&x, 1, &safe, false)?;
        // Iterate only over the longest target list, without allocating a batch of C by C matrices.
        let width = if batch == 0 {
            0
        } else {
            ops::max::call(&sum_axis(&active, 1)?)?.try_item()?.to::<i64>()?
        };
        let mut loss = sum_axis(&ops::narrow::call(&x, 1, 0, 0)?, 1)?;
        for i in 0..width {
            let score = ops::narrow::call(&scores, 1, i, 1)?;
            let gap = score.try_neg()?.try_add_scalar(1)?.try_add(&x)?;
            let mask = ops::logical_and::call(&excluded, &ops::narrow::call(&active, 1, i, 1)?)?;
            let mask = ops::logical_and::call(&mask, &gap.try_gt_scalar(0)?)?;
            let values = ops::where_scalarother::call(&mask, &gap, 0.into())?;
            loss = loss.try_add(&sum_axis(&values, 1)?)?;
        }
        let loss = loss.try_div_scalar(classes)?;
        let loss = if target.dim() < 2 { ops::reshape::call(&loss, &[])? } else { loss };
        reduce_loss(loss, opts.reduction)
    }

    /// Triplet loss with a caller-provided distance between two tensors.
    fn triplet_margin_with_distance_loss, try_triplet_margin_with_distance_loss,
        triplet_margin_with_distance_loss_opts, try_triplet_margin_with_distance_loss_opts(
        anchor: &Tensor, positive: &Tensor, negative: &Tensor; opts: TripletMarginWithDistanceLossOpts
    ) {
        check_triplet(anchor, positive, negative, opts.margin)?;
        let distance = opts.distance_function.unwrap_or(try_pairwise_distance);
        let pos = distance(anchor, positive)?;
        let neg = distance(anchor, negative)?;
        let swap = opts.swap.then(|| distance(positive, negative)).transpose()?;
        try_triplet_reduction(&pos, &neg, swap.as_ref(), opts.margin, opts.reduction)
    }
}
