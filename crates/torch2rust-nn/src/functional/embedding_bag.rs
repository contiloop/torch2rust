// SPDX-License-Identifier: BSD-3-Clause

/// Options for [`embedding_bag`]. Two-dimensional inputs imply fixed-length bags.
#[derive(Debug, Clone, Copy)]
pub struct EmbeddingBagOpts<'a> {
    pub offsets: Option<&'a Tensor>,
    pub max_norm: Option<f64>,
    pub norm_type: f64,
    pub scale_grad_by_freq: bool,
    pub mode: &'a str,
    pub sparse: bool,
    pub per_sample_weights: Option<&'a Tensor>,
    pub include_last_offset: bool,
    pub padding_idx: Option<i64>,
}

impl Default for EmbeddingBagOpts<'_> {
    fn default() -> Self {
        let opts = EmbeddingOpts::default();
        Self {
            offsets: None,
            max_norm: opts.max_norm,
            norm_type: opts.norm_type,
            scale_grad_by_freq: opts.scale_grad_by_freq,
            mode: "mean",
            sparse: opts.sparse,
            per_sample_weights: None,
            include_last_offset: false,
            padding_idx: opts.padding_idx,
        }
    }
}

functions! {
    /// Pool selected embedding rows within each bag.
    fn embedding_bag, try_embedding_bag, embedding_bag_opts, try_embedding_bag_opts(
        input: &Tensor, weight: &Tensor; opts: EmbeddingBagOpts
    ) {
        let (input, weight) = if input.dtype().is_floating_type() && weight.dtype().is_integral_type(false) {
            torch2rust_c10::torch_warn!("Argument order of nn.functional.embedding_bag was changed. Usage `embedding_bag(weight, input, ...)` is deprecated, and should now be `embedding_bag(input, weight, ...)`.");
            (weight, input)
        } else {
            (input, weight)
        };
        torch_check_value!(weight.dim() == 2, "weight has to be a 2D Tensor, but got Tensor of dimension {}", weight.dim());
        torch_check_value!(opts.per_sample_weights.is_none_or(|w| w.is_same_size(input)),
            "embedding_bag: per_sample_weights must have the same shape as the input");
        let (ids, offsets, last) = match input.dim() {
            1 => {
                let offsets = opts.offsets.ok_or_else(|| torch_error!(Value, "offsets has to be a 1D Tensor but got None"))?;
                torch_check_value!(offsets.dim() == 1, "offsets has to be a 1D Tensor");
                (input.shallow_clone(), offsets.shallow_clone(), opts.include_last_offset)
            }
            2 => {
                torch_check_value!(opts.offsets.is_none(), "if input is 2D, then offsets has to be None");
                let width = input.try_size(1)?;
                torch_check!(width > 0, "step must be nonzero");
                let offsets = ops::arange::call(input.try_size(0)?.into(), Some(input.dtype()), None, Some(input.device()), None)?;
                (ops::reshape::call(input, &[-1])?, offsets.try_mul_scalar(width)?, false)
            }
            d => return Err(torch_error!(Value, "input has to be 1D or 2D Tensor, but got Tensor of dimension {d}")),
        };
        let mode = match opts.mode {
            "sum" => 0,
            "mean" => 1,
            "max" => {
                torch_check_value!(!opts.scale_grad_by_freq, "max mode does not support scaling the gradient by the frequency");
                torch_check_value!(!opts.sparse, "max mode does not support sparse weights");
                2
            }
            _ => return Err(torch_error!(Value, "mode has to be one of sum, mean or max")),
        };
        check_not_sparse(opts.sparse)?;
        torch_check_not_implemented!(mode == 0 || opts.per_sample_weights.is_none(),
            "embedding_bag: per_sample_weights is only supported for mode='sum'");
        let samples = opts.per_sample_weights.map(|w| ops::reshape::call(w, &[-1])).transpose()?;
        if let Some(max_norm) = opts.max_norm {
            renorm_rows(weight, &ids, max_norm, opts.norm_type)?;
        }
        let result = ops::embedding_bag_padding_idx::call(weight, &ids, &offsets,
            opts.scale_grad_by_freq, mode, false, samples.as_ref(), last, opts.padding_idx)?;
        Ok(result.0)
    }
}
