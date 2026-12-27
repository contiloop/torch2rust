// SPDX-License-Identifier: BSD-3-Clause

pub use torch2rust_aten::functions::{
    channel_shuffle, native_channel_shuffle, try_channel_shuffle, try_native_channel_shuffle,
};
pub use torch2rust_aten::options::OneHotOpts;

pub use torch2rust_aten::functions::{one_hot, one_hot_opts, try_one_hot, try_one_hot_opts};

// Embedding.

/// Optional arguments of [`embedding`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmbeddingOpts {
    /// The row for places without content. It gets no gradient. A negative number counts from the end.
    pub padding_idx: Option<i64>,
    /// Shortens the rows that the input selects to this length, if they are longer. This changes the
    /// table itself.
    pub max_norm: Option<f64>,
    /// The `p` of the norm for `max_norm`.
    pub norm_type: f64,
    /// Divides the gradient of a row by the number of times that the input selects it.
    pub scale_grad_by_freq: bool,
    /// Not implemented, because there are no sparse tensors yet.
    pub sparse: bool,
}

impl Default for EmbeddingOpts {
    fn default() -> EmbeddingOpts {
        EmbeddingOpts {
            padding_idx: None,
            max_norm: None,
            norm_type: 2.0,
            scale_grad_by_freq: false,
            sparse: false,
        }
    }
}

/// The number of the row for padding, counted from the start.
pub(crate) fn wrap_padding_idx(padding_idx: i64, num_embeddings: i64) -> Result<i64> {
    torch_check_with!(
        Assertion,
        padding_idx == 0 || (-num_embeddings..num_embeddings).contains(&padding_idx),
        "Padding_idx must be within num_embeddings"
    );
    Ok(if padding_idx < 0 { padding_idx + num_embeddings } else { padding_idx })
}

pub(crate) fn check_not_sparse(sparse: bool) -> Result<()> {
    torch_check_not_implemented!(
        !sparse,
        "an embedding with sparse=True is not implemented, because there are no sparse tensors yet; \
         use sparse=False"
    );
    Ok(())
}

/// `embedding_renorm_`: shortens the rows of the table that the indices select. An index that comes
/// several times writes the same row again.
fn renorm_rows(weight: &Tensor, indices: &Tensor, max_norm: f64, norm_type: f64) -> Result<()> {
    let _guard = no_grad();
    let weight = ops::detach::call(weight)?;
    let indices = ops::reshape::call(indices, &[-1])?;
    let rows = ops::index_select::call(&weight, 0, &indices)?;
    let norm = ops::norm_scalaropt_dim::call(&rows, Some(norm_type.into()), &[1], true)?;
    let factor = norm.try_add_scalar(1e-7)?.try_reciprocal()?.try_mul_scalar(max_norm)?;
    let is_long = ops::gt_scalar::call(&norm, max_norm.into())?;
    let rows = ops::where_self::call(&is_long, &rows.try_mul(&factor)?, &rows)?;
    let indices = indices.try_to(ScalarType::Long)?;
    ops::index_put_::call(&weight, &[Some(indices)], &rows, false).map(|_| ())
}

functions! {
    /// The rows of `weight` that `input` selects. The result has the shape of `input` with the length of
    /// a row after it.
    fn embedding, try_embedding, embedding_opts, try_embedding_opts(
        input: &Tensor, weight: &Tensor; opts: EmbeddingOpts
    ) {
        check_not_sparse(opts.sparse)?;
        let padding_idx = match opts.padding_idx {
            Some(padding_idx) => wrap_padding_idx(padding_idx, weight.try_size(0)?)?,
            None => -1,
        };
        if let Some(max_norm) = opts.max_norm {
            renorm_rows(weight, input, max_norm, opts.norm_type)?;
        }
        ops::embedding::call(weight, input, padding_idx, opts.scale_grad_by_freq, opts.sparse)
    }
}

// Normalization.

/// Optional arguments of [`normalize`].
#[derive(Debug, Clone, Copy)]
pub struct NormalizeOpts<'a> {
    /// Order of the vector norm.
    pub p: f64,
    /// Axes of each vector. An empty slice selects all axes.
    pub dim: &'a [i64],
    /// Lower bound on the denominator.
    pub eps: f64,
    /// Destination for division. This form does not support autograd.
    pub out: Option<&'a Tensor>,
}

impl Default for NormalizeOpts<'_> {
    fn default() -> Self {
        Self { p: 2.0, dim: &[1], eps: 1e-12, out: None }
    }
}

functions! {
    /// Divides each vector by its p-norm clamped from below by `eps`.
    fn normalize, try_normalize, normalize_opts, try_normalize_opts(
        input: &Tensor; opts: NormalizeOpts
    ) {
        let NormalizeOpts { p, dim, eps, out } = opts;
        let norm = ops::linalg_vector_norm::call(input, p.into(), Some(dim), true, None)?;
        normalize_by(input, &norm, eps, out)
    }
}

/// Normalizes with the named orders accepted by `Tensor.norm`. For the nuclear norm,
/// `None` selects the matrix axes while an explicitly empty list is invalid.
pub fn try_normalize_str(
    input: &Tensor,
    p: &str,
    dim: Option<&[i64]>,
    eps: f64,
    out: Option<&Tensor>,
) -> Result<Tensor> {
    if input.is_mps() {
        torch_check!(
            matches!(p, "fro" | "nuc"),
            "only valid string values are 'fro' and 'nuc', found {p}"
        );
        if let ("fro", Some(dims)) = (p, dim) {
            torch_check!(
                dims.len() <= 2,
                "Expected at most 2 dimensions, but got {} dimensions instead.",
                dims.len()
            );
        }
    }
    if p == "fro" && dim.is_none_or(|dims| dims.len() <= 2) {
        return try_normalize_opts(
            input,
            NormalizeOpts { dim: dim.unwrap_or_default(), eps, out, ..Default::default() },
        );
    }
    // torch.norm expands an omitted dimension to all axes on CPU. On MPS
    // the legacy nuclear_norm overload chooses the last two axes.
    let all;
    let dims: &[i64] = match dim {
        Some(dims) => dims,
        None if input.is_mps() => &[-2, -1],
        None => {
            all = (0..input.dim()).collect::<Vec<_>>();
            &all
        }
    };
    let norm =
        ops::linalg_matrix_norm_str_ord::call(input, p, dims, true, None).map_err(|error| {
            // PyTorch prints this list without the brackets of Rust's debug format.
            const PREFIX: &str = "linalg.matrix_norm: dim must be a 2-tuple. Got ";
            if error.message().starts_with(PREFIX) {
                let got = dims.iter().map(i64::to_string).collect::<Vec<_>>().join(" ");
                error.with_message(format!("{PREFIX}{got}"))
            } else {
                error
            }
        })?;
    normalize_by(input, &norm, eps, out)
}

fn normalize_by(input: &Tensor, norm: &Tensor, eps: f64, out: Option<&Tensor>) -> Result<Tensor> {
    let denom = match out {
        None => ops::clamp_min::call(norm, eps.into())?,
        Some(_) => ops::clamp_min_::call(norm, eps.into())?,
    };
    let denom = ops::expand_as::call(&denom, input)?;
    match out {
        None => ops::div::call(input, &denom),
        Some(out) => ops::div_out::call(input, &denom, out),
    }
}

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

/// Optional arguments of [`layer_norm`] and [`group_norm`].
#[derive(Debug, Clone, Copy)]
pub struct NormOpts<'a> {
    /// The normalized elements are multiplied by it.
    pub weight: Option<&'a Tensor>,
    /// It is added at last.
    pub bias: Option<&'a Tensor>,
    /// Added to the variance, so that no division is by zero.
    pub eps: f64,
}

impl Default for NormOpts<'_> {
    fn default() -> Self {
        NormOpts { weight: None, bias: None, eps: 1e-5 }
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

    /// Normalizes over the last dimensions, whose sizes are `normalized_shape`. See
    /// [`crate::LayerNorm`].
    fn layer_norm, try_layer_norm, layer_norm_opts, try_layer_norm_opts(
        input: &Tensor, normalized_shape: &[i64]; opts: NormOpts
    ) {
        let NormOpts { weight, bias, eps } = opts;
        ops::layer_norm::call(input, normalized_shape, weight, bias, eps, true)
    }

    /// Normalizes over groups of channels. See [`crate::GroupNorm`].
    fn group_norm, try_group_norm, group_norm_opts, try_group_norm_opts(
        input: &Tensor, num_groups: i64; opts: NormOpts
    ) {
        let sizes = input.sizes();
        torch_check!(
            sizes.len() >= 2,
            "Expected at least 2 dimensions for input tensor but received {}",
            sizes.len()
        );
        // The operator refuses a number of groups that is not positive.
        if num_groups > 0 {
            let mut size = vec![sizes[0] * sizes[1] / num_groups, num_groups];
            size.extend(&sizes[2..]);
            torch_check_value!(
                size[0] * size[2..].iter().product::<i64>() != 1,
                "Expected more than 1 value per channel when training, got input size {size:?}"
            );
        }
        let NormOpts { weight, bias, eps } = opts;
        ops::group_norm::call(input, num_groups, weight, bias, eps, true)
    }
}

// Attention.

/// Optional arguments of [`scaled_dot_product_attention`].
#[derive(Debug, Clone, Copy, Default)]
pub struct ScaledDotProductAttentionOpts<'a> {
    /// Has a shape that broadcasts to the scores, `(..., places of the query, places of the key)`. A
    /// `bool` mask is true where the query may look. Other masks are added to the scores.
    pub attn_mask: Option<&'a Tensor>,
    /// The probability with which a weight becomes zero. The function does not know whether a model is
    /// trained, so give 0 in evaluation mode.
    pub dropout_p: f64,
    /// Lets every place look only at itself and those before it.
    pub is_causal: bool,
    /// Multiplies the scores. Without it, that is `1 / sqrt(width)`.
    pub scale: Option<f64>,
    /// Allows fewer heads in the key and the value than in the query, each of which is used by several.
    pub enable_gqa: bool,
}

functions! {
    /// `softmax(query @ key^T / sqrt(width)) @ value`, with the last two dimensions as matrices of
    /// places and their elements.
    ///
    /// Without dropout, tensors with four dimensions go to a kernel that never makes the matrix of all
    /// scores. Its gradients cannot be differentiated again on the CPU, as in PyTorch. Every other call
    /// consists of other operators.
    fn scaled_dot_product_attention, try_scaled_dot_product_attention,
        scaled_dot_product_attention_opts, try_scaled_dot_product_attention_opts(
        query: &Tensor, key: &Tensor, value: &Tensor; opts: ScaledDotProductAttentionOpts
    ) {
        let ScaledDotProductAttentionOpts { attn_mask, dropout_p, is_causal, scale, enable_gqa } =
            opts;
        ops::scaled_dot_product_attention::call(
            query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa,
        )
    }
}

/// Optional arguments of [`multi_head_attention_forward_opts`].
#[derive(Debug, Clone, Copy)]
pub struct MultiHeadAttentionForwardOpts<'a> {
    /// The projections of the query, the key and the value below each other: `(3 * embed_dim, embed_dim)`.
    pub in_proj_weight: Option<&'a Tensor>,
    pub in_proj_bias: Option<&'a Tensor>,
    /// One more place of the key, with the shape `(1, 1, embed_dim)`.
    pub bias_k: Option<&'a Tensor>,
    /// The value of that place.
    pub bias_v: Option<&'a Tensor>,
    /// Adds a place of zeros to the key and the value.
    pub add_zero_attn: bool,
    pub dropout_p: f64,
    pub out_proj_bias: Option<&'a Tensor>,
    pub training: bool,
    pub key_padding_mask: Option<&'a Tensor>,
    pub need_weights: bool,
    pub attn_mask: Option<&'a Tensor>,
    /// Takes the next three instead of `in_proj_weight`.
    pub use_separate_proj_weight: bool,
    pub q_proj_weight: Option<&'a Tensor>,
    pub k_proj_weight: Option<&'a Tensor>,
    pub v_proj_weight: Option<&'a Tensor>,
    /// Takes the place of the projected key, with the shape `(batch * heads, places, width of a head)`.
    pub static_k: Option<&'a Tensor>,
    /// The same for the value.
    pub static_v: Option<&'a Tensor>,
    pub average_attn_weights: bool,
    pub is_causal: bool,
}

impl Default for MultiHeadAttentionForwardOpts<'_> {
    fn default() -> Self {
        MultiHeadAttentionForwardOpts {
            in_proj_weight: None,
            in_proj_bias: None,
            bias_k: None,
            bias_v: None,
            add_zero_attn: false,
            dropout_p: 0.0,
            out_proj_bias: None,
            training: true,
            key_padding_mask: None,
            need_weights: true,
            attn_mask: None,
            use_separate_proj_weight: false,
            q_proj_weight: None,
            k_proj_weight: None,
            v_proj_weight: None,
            static_k: None,
            static_v: None,
            average_attn_weights: true,
            is_causal: false,
        }
    }
}

/// What [`crate::MultiheadAttention`] computes, with the parameters as arguments. The inputs have the
/// shape `(places, batch, elements)`, or `(places, elements)` without a batch.
///
/// Returns the output, and the weights if `need_weights` is set.
#[track_caller]
pub fn multi_head_attention_forward_opts(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    embed_dim_to_check: i64,
    num_heads: i64,
    out_proj_weight: &Tensor,
    opts: MultiHeadAttentionForwardOpts,
) -> (Tensor, Option<Tensor>) {
    try_multi_head_attention_forward_opts(
        query,
        key,
        value,
        embed_dim_to_check,
        num_heads,
        out_proj_weight,
        opts,
    )
    .unwrap_or_else(|error| panic!("{error}"))
}

/// Like [`multi_head_attention_forward_opts`], but returns the error.
pub fn try_multi_head_attention_forward_opts(
    query: &Tensor,
    key: &Tensor,
    value: &Tensor,
    embed_dim_to_check: i64,
    num_heads: i64,
    out_proj_weight: &Tensor,
    opts: MultiHeadAttentionForwardOpts,
) -> Result<(Tensor, Option<Tensor>)> {
    let inputs = [query, key, value];
    multi_head_attention(inputs, false, embed_dim_to_check, num_heads, out_proj_weight, opts)
}

/// How Python prints a shape.
struct Shape<'a>(&'a [i64]);

impl std::fmt::Display for Shape<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "torch.Size({:?})", self.0)
    }
}

/// The same for a tuple of numbers.
struct Tuple<'a>(&'a [i64]);

impl std::fmt::Display for Tuple<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let numbers: Vec<String> = self.0.iter().map(i64::to_string).collect();
        write!(f, "({}{})", numbers.join(", "), if numbers.len() == 1 { "," } else { "" })
    }
}

/// `_mha_shape_check`. Returns whether the inputs have a batch.
fn check_dimensions(
    [query, key, value]: [&Tensor; 3],
    key_padding_mask: Option<&Tensor>,
    attn_mask: Option<&Tensor>,
    num_heads: i64,
) -> Result<bool> {
    let dim = query.dim();
    torch_check_with!(
        Assertion,
        matches!(dim, 2 | 3),
        "query should be unbatched 2D or batched 3D tensor but received {dim}-D query tensor"
    );
    let is_batched = dim == 3;
    let name = if is_batched { "batched (3-D)" } else { "unbatched (2-D)" };
    torch_check_with!(
        Assertion,
        key.dim() == dim && value.dim() == dim,
        "For {name} `query`, expected `key` and `value` to be {dim}-D but found {}-D and {}-D tensors \
         respectively",
        key.dim(),
        value.dim()
    );
    if let Some(mask) = key_padding_mask {
        torch_check_with!(
            Assertion,
            mask.dim() == dim - 1,
            "For {name} `query`, expected `key_padding_mask` to be `None` or {}-D but found {}-D tensor \
             instead",
            dim - 1,
            mask.dim()
        );
    }
    let Some(mask) = attn_mask else { return Ok(is_batched) };
    torch_check_with!(
        Assertion,
        matches!(mask.dim(), 2 | 3),
        "For {name} `query`, expected `attn_mask` to be `None`, 2-D or 3-D but found {}-D tensor instead",
        mask.dim()
    );
    if !is_batched && mask.dim() == 3 {
        let expected = [num_heads, query.try_size(0)?, key.try_size(0)?];
        torch_check_with!(
            Assertion,
            mask.sizes()[..] == expected,
            "Expected `attn_mask` shape to be {} but got {}",
            Tuple(&expected),
            Shape(&mask.sizes())
        );
    }
    Ok(is_batched)
}

#[doc(hidden)]
pub fn check_mask_types(
    mask: Option<&Tensor>,
    name: &str,
    other: Option<&Tensor>,
    other_name: &str,
) {
    if let (Some(mask), Some(other)) = (mask, other)
        && (mask.is_floating_point() || mask.dtype() == ScalarType::Bool)
        && mask.dtype() != other.dtype()
    {
        torch2rust_c10::torch_warn!(
            "Support for mismatched {name} and {other_name} is deprecated. Use same type for both \
             instead."
        );
    }
}

/// `_canonical_mask`: a `bool` mask, which is true at the hidden places, becomes one that is added to the
/// scores. The original warns if two masks have different types.
#[doc(hidden)]
pub fn canonical_mask(
    mask: Option<&Tensor>,
    name: &str,
    target_type: ScalarType,
) -> Result<Option<Tensor>> {
    let Some(mask) = mask else { return Ok(None) };
    if mask.is_floating_point() {
        return Ok(Some(mask.shallow_clone()));
    }
    torch_check_with!(
        Assertion,
        mask.dtype() == ScalarType::Bool,
        "only bool and floating types of {name} are supported"
    );
    let zeros = ops::zeros_like::call(mask, Some(target_type), None, None, None, None)?;
    let hidden = Scalar::Double(f64::NEG_INFINITY);
    ops::masked_fill__scalar::call(&zeros, mask, hidden).map(Some)
}

fn project(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    try_linear_opts(input, weight, LinearOpts { bias })
}

/// `_in_projection_packed`. A tensor that stands for several inputs is only multiplied once.
fn project_packed(
    [query, key, value]: [&Tensor; 3],
    weight: &Tensor,
    bias: Option<&Tensor>,
) -> Result<Vec<Tensor>> {
    let width = query.try_size(-1)?;
    if key.is_same(value) && query.is_same(key) {
        return ops::chunk::call(&project(query, weight, bias)?, 3, -1);
    }
    let is_pair = key.is_same(value);
    let sizes: &[i64] = if is_pair { &[width, 2 * width] } else { &[width; 3] };
    let weights = ops::split_with_sizes::call(weight, sizes, 0)?;
    let biases = bias.map(|bias| ops::split_with_sizes::call(bias, sizes, 0)).transpose()?;
    let bias = |i: usize| biases.as_ref().map(|biases| &biases[i]);
    let mut projected = vec![project(query, &weights[0], bias(0))?];
    let second = project(key, &weights[1], bias(1))?;
    if is_pair {
        projected.extend(ops::chunk::call(&second, 2, -1)?);
    } else {
        projected.extend([second, project(value, &weights[2], bias(2))?]);
    }
    Ok(projected)
}

/// `_in_projection`, for inputs with different widths.
fn project_separately(
    inputs: [&Tensor; 3],
    weights: [Option<&Tensor>; 3],
    bias: Option<&Tensor>,
) -> Result<Vec<Tensor>> {
    const NAMES: [&str; 3] = ["query", "key", "value"];
    let missing = NAMES.iter().zip(weights).find(|(_, weight)| weight.is_none());
    if let Some((name, _)) = missing {
        let name = &name[..1];
        return Err(torch_error!(
            Assertion,
            "use_separate_proj_weight is True but {name}_proj_weight is None"
        ));
    }
    let biases = bias.map(|bias| ops::chunk::call(bias, 3, 0)).transpose()?;
    let bias = |i: usize| biases.as_ref().map(|biases| &biases[i]);
    let width = inputs[0].try_size(-1)?;
    let weights = weights.map(Option::unwrap);
    for (i, name) in NAMES.iter().enumerate() {
        let (expected, actual) = ([width, inputs[i].try_size(-1)?], weights[i].sizes());
        torch_check_with!(
            Assertion,
            actual[..] == expected,
            "expecting {name} weights shape of {}, but got {}",
            Tuple(&expected),
            Shape(&actual)
        );
    }
    for (i, name) in NAMES.iter().enumerate() {
        let Some(bias) = bias(i) else { break };
        torch_check_with!(
            Assertion,
            bias.sizes()[..] == [width],
            "expecting {name} bias shape of {}, but got {}",
            Tuple(&[width]),
            Shape(&bias.sizes())
        );
    }
    (0..3).map(|i| project(inputs[i], weights[i], bias(i))).collect()
}

/// [`multi_head_attention_forward_opts`] for inputs with the batch as the second dimension, or as the first
/// one if `batch_first` is set.
///
/// The original always has the batch second, and copies the elements to bring those of a head together.
/// Here the key, the query and the value keep the order of the inputs, so that no copy is needed.
pub(crate) fn multi_head_attention(
    inputs: [&Tensor; 3],
    batch_first: bool,
    embed_dim_to_check: i64,
    num_heads: i64,
    out_proj_weight: &Tensor,
    opts: MultiHeadAttentionForwardOpts,
) -> Result<(Tensor, Option<Tensor>)> {
    let MultiHeadAttentionForwardOpts { need_weights, mut is_causal, .. } = opts;
    let MultiHeadAttentionForwardOpts { bias_k, bias_v, static_k, static_v, .. } = opts;
    let is_batched = check_dimensions(inputs, opts.key_padding_mask, opts.attn_mask, num_heads)?;
    let batch_first = batch_first && is_batched;
    let (place_dim, batch_dim) = if batch_first { (1, 0) } else { (0, 1) };
    let dtype = inputs[0].dtype();

    // The size of a batch of one, if there is none.
    let size = |input: &Tensor| -> Result<[i64; 3]> {
        let batch = if is_batched { input.try_size(batch_dim)? } else { 1 };
        Ok([input.try_size(place_dim)?, batch, input.try_size(-1)?])
    };
    let sizes = [size(inputs[0])?, size(inputs[1])?, size(inputs[2])?];
    let [[tgt_len, bsz, embed_dim], [src_len, ..], _] = sizes;

    let key_padding_mask = opts.key_padding_mask;
    check_mask_types(key_padding_mask, "key_padding_mask", opts.attn_mask, "attn_mask");
    let mut key_padding_mask = canonical_mask(key_padding_mask, "key_padding_mask", dtype)?;
    if !is_batched && let Some(mask) = &key_padding_mask {
        key_padding_mask = Some(ops::unsqueeze::call(mask, 0)?);
    }
    torch_check!(
        !is_causal || opts.attn_mask.is_some(),
        "Need attn_mask if specifying the is_causal hint. You may use the Transformer module method \
         `generate_square_subsequent_mask` to create this mask."
    );
    // The kernel knows this mask. With another one, or if the weights are wanted, it has to be there.
    let mut attn_mask = None;
    if !is_causal || key_padding_mask.is_some() || need_weights {
        attn_mask = canonical_mask(opts.attn_mask, "attn_mask", dtype)?;
        is_causal = false;
    }

    torch_check_with!(
        Assertion,
        embed_dim == embed_dim_to_check,
        "was expecting embedding dimension of {embed_dim_to_check}, but got {embed_dim}"
    );
    torch_check_with!(
        Assertion,
        num_heads > 0 && embed_dim % num_heads == 0,
        "embed_dim {embed_dim} not divisible by num_heads {num_heads}"
    );
    let head_dim = embed_dim / num_heads;
    let ([.., key_size, value_size], in_proj_bias) = (sizes, opts.in_proj_bias);
    let projected = if opts.use_separate_proj_weight {
        torch_check_with!(
            Assertion,
            key_size[..2] == value_size[..2],
            "key's sequence and batch dims {} do not match value's {}",
            Shape(&key_size[..2]),
            Shape(&value_size[..2])
        );
        let weights = [opts.q_proj_weight, opts.k_proj_weight, opts.v_proj_weight];
        project_separately(inputs, weights, in_proj_bias)?
    } else {
        torch_check_with!(
            Assertion,
            key_size == value_size,
            "key shape {} does not match value shape {}",
            Shape(&key_size),
            Shape(&value_size)
        );
        let weight = opts.in_proj_weight.ok_or_else(|| {
            torch_error!(Assertion, "use_separate_proj_weight is False but in_proj_weight is None")
        })?;
        project_packed(inputs, weight, in_proj_bias)?
    };

    // From here on, a mask has the dimensions of the scores: batch, heads, query, key.
    if let Some(mask) = &attn_mask {
        let sizes = mask.sizes();
        let expected = [bsz * num_heads, tgt_len, src_len];
        let expected = if sizes.len() == 2 { &expected[1..] } else { &expected[..] };
        torch_check!(
            sizes[..] == *expected,
            "The shape of the {}D attn_mask is {}, but should be {}.",
            sizes.len(),
            Shape(&sizes),
            Tuple(expected)
        );
        let is_shared = sizes.len() == 2;
        let (batch, heads) = if is_shared { (1, 1) } else { (bsz, num_heads) };
        attn_mask = Some(ops::reshape::call(mask, &[batch, heads, tgt_len, src_len])?);
    }

    // The heads as `(batch, head, place, element)`.
    let heads = |x: &Tensor, len: i64| {
        let size = if batch_first { [bsz, len] } else { [len, bsz] };
        let x = ops::reshape::call(x, &[size[0], size[1], num_heads, head_dim])?;
        let order = if batch_first { [0, 2, 1, 3] } else { [1, 2, 0, 3] };
        ops::permute::call(&x, &order)
    };
    let q = heads(&projected[0], tgt_len)?;
    let (mut k, mut v) = (heads(&projected[1], src_len)?, heads(&projected[2], src_len)?);

    // More places of the key. No mask hides them.
    let add_place =
        |x: &Tensor, place: &Tensor| ops::cat::call(&[x.shallow_clone(), place.shallow_clone()], 2);
    let mut more_places = 0;
    match (bias_k, bias_v) {
        (Some(bias_k), Some(bias_v)) => {
            for (is_missing, name) in [(static_k.is_none(), "key"), (static_v.is_none(), "value")] {
                torch_check_with!(Assertion, is_missing, "bias cannot be added to static {name}.");
            }
            let place = |bias: &Tensor| {
                let bias = ops::reshape::call(bias, &[1, num_heads, 1, head_dim])?;
                ops::expand::call(&bias, &[bsz, -1, -1, -1], false)
            };
            (k, v) = (add_place(&k, &place(bias_k)?)?, add_place(&v, &place(bias_v)?)?);
            more_places += 1;
        }
        (None, None) => {}
        (bias_k, _) => {
            let (there, missing) = if bias_k.is_some() { ("k", "v") } else { ("v", "k") };
            let message = format!("bias_{there} is set but bias_{missing} is None");
            return Err(torch_error!(Assertion, "{message}"));
        }
    }
    for (given, name, to) in [(static_k, "k", &mut k), (static_v, "v", &mut v)] {
        let Some(given) = given else { continue };
        for (dim, expected) in [(0, bsz * num_heads), (2, head_dim)] {
            torch_check_with!(
                Assertion,
                given.try_size(dim)? == expected,
                "expecting static_{name}.size({dim}) of {expected}, but got {}",
                given.try_size(dim)?
            );
        }
        *to = ops::reshape::call(given, &[bsz, num_heads, given.try_size(1)?, head_dim])?;
    }
    if opts.add_zero_attn {
        let zeros = |x: &Tensor| {
            let (dtype, device) = (Some(x.dtype()), Some(x.device()));
            ops::zeros::call(&[bsz, num_heads, 1, head_dim], dtype, None, device, None)
        };
        (k, v) = (add_place(&k, &zeros(&k)?)?, add_place(&v, &zeros(&v)?)?);
        more_places += 1;
    }
    let src_len = k.try_size(2)?;

    // Zeros at the end of the last dimension.
    let pad = |mask: Tensor| -> Result<Tensor> {
        if more_places == 0 {
            return Ok(mask);
        }
        let mut size = mask.sizes();
        *size.last_mut().unwrap() = more_places;
        let (dtype, device) = (Some(mask.dtype()), Some(mask.device()));
        let zeros = ops::zeros::call(&size, dtype, None, device, None)?;
        ops::cat::call(&[mask, zeros], -1)
    };
    let mut attn_mask = attn_mask.map(pad).transpose()?;
    if let Some(mask) = key_padding_mask.map(pad).transpose()? {
        for (dim, expected) in [(0, bsz), (1, src_len)] {
            torch_check_with!(
                Assertion,
                mask.try_size(dim)? == expected,
                "Expected key_padded_mask.shape[{dim}] to be {expected}, but got {}",
                mask.try_size(dim)?
            );
        }
        let mask = ops::reshape::call(&mask, &[bsz, 1, 1, src_len])?;
        attn_mask = Some(match attn_mask {
            Some(other) => other.try_add(&mask)?,
            None => mask,
        });
    }
    let dropout_p = if opts.training { opts.dropout_p } else { 0.0 };

    let (output, weights) = if need_weights {
        let flat = [bsz * num_heads, -1, head_dim];
        let q = ops::reshape::call(&q, &flat)?.try_mul_scalar((1.0 / head_dim as f64).sqrt())?;
        let k = ops::transpose::call(&ops::reshape::call(&k, &flat)?, -2, -1)?;
        let scores = match attn_mask {
            Some(mask) => {
                let size = [bsz, num_heads, tgt_len, src_len];
                let mask = ops::expand::call(&mask, &size, false)?;
                let mask = ops::reshape::call(&mask, &[bsz * num_heads, tgt_len, src_len])?;
                ops::baddbmm::call(&mask, &q, &k, 1.into(), 1.into())?
            }
            None => ops::bmm::call(&q, &k)?,
        };
        let mut weights = ops::softmax::call(&scores, -1, None)?;
        if dropout_p > 0.0 {
            weights =
                try_dropout_opts(&weights, DropoutOpts { p: dropout_p, ..Default::default() })?;
        }
        let output = ops::bmm::call(&weights, &ops::reshape::call(&v, &flat)?)?;
        let output = ops::reshape::call(&output, &[bsz, num_heads, tgt_len, head_dim])?;
        weights = ops::reshape::call(&weights, &[bsz, num_heads, tgt_len, src_len])?;
        if opts.average_attn_weights {
            weights = ops::mean_dim::call(&weights, Some(&[1]), false, None)?;
        }
        if !is_batched {
            weights = ops::squeeze_dim::call(&weights, 0)?;
        }
        (output, Some(weights))
    } else {
        let mask = attn_mask.as_ref();
        let output = ops::scaled_dot_product_attention::call(
            &q, &k, &v, mask, dropout_p, is_causal, None, false,
        )?;
        (output, None)
    };
    let order = if batch_first { [0, 2, 1, 3] } else { [2, 0, 1, 3] };
    let output = ops::permute::call(&output, &order)?;
    let size = match (is_batched, batch_first) {
        (false, _) => vec![tgt_len, embed_dim],
        (true, true) => vec![bsz, tgt_len, embed_dim],
        (true, false) => vec![tgt_len, bsz, embed_dim],
    };
    let output = ops::reshape::call(&output, &size)?;
    Ok((project(&output, out_proj_weight, opts.out_proj_bias)?, weights))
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
    if !input.is_same_size(target) {
        torch2rust_c10::torch_warn!(
            "Using a target size (torch.Size({:?})) that is different to the input size \
             (torch.Size({:?})). This will likely lead to incorrect results due to broadcasting. \
             Please ensure they have the same size.",
            target.sizes(),
            input.sizes()
        );
    }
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

/// Optional arguments of [`instance_norm`].
#[derive(Debug, Clone, Copy)]
pub struct InstanceNormOpts<'a> {
    pub running_mean: Option<&'a Tensor>,
    pub running_var: Option<&'a Tensor>,
    pub weight: Option<&'a Tensor>,
    pub bias: Option<&'a Tensor>,
    pub use_input_stats: bool,
    pub momentum: f64,
    pub eps: f64,
}

impl Default for InstanceNormOpts<'_> {
    fn default() -> Self {
        let defaults = BatchNormOpts::default();
        Self {
            running_mean: None,
            running_var: None,
            weight: None,
            bias: None,
            use_input_stats: true,
            momentum: defaults.momentum,
            eps: defaults.eps,
        }
    }
}

functions! {
    /// Normalizes channels independently for each sample.
    fn instance_norm, try_instance_norm, instance_norm_opts, try_instance_norm_opts(
        input: &Tensor; opts: InstanceNormOpts
    ) {
        let sizes = input.sizes();
        torch_check_value!(!opts.use_input_stats || sizes.iter().skip(2).any(|&d| d != 1),
            "Expected more than 1 spatial element when training, got input size torch.Size({sizes:?})");
        torch_check!(opts.use_input_stats || (opts.running_mean.is_some() && opts.running_var.is_some()),
            "Expected running_mean and running_var to be defined when use_input_stats is false");
        let (batch, channels) = (input.try_size(0)?, input.try_size(1)?);
        // Fold the sample index into the channel index so each pair has its own statistics.
        let mut shape = sizes.to_vec();
        shape[0] = 1;
        shape[1] = batch.checked_mul(channels).ok_or_else(|| torch_error!(Runtime, "channel count overflow"))?;
        let x = ops::view::call(&input.try_contiguous()?, &shape)?;
        let repeat = |t: &Tensor| ops::repeat::call(t, &[batch]);
        let dtype = opts.weight.map_or_else(|| input.dtype(), Tensor::dtype);
        let mixed = opts.running_mean.is_some_and(|m| m.dtype() != dtype);
        let stats = |t: &Tensor| {
            if mixed { repeat(&ops::to_dtype::call(t, dtype, false, false, None)?) } else { repeat(t) }
        };
        let weight = opts.weight.map(repeat).transpose()?;
        let bias = opts.bias.map(repeat).transpose()?;
        let mean = opts.running_mean.map(stats).transpose()?;
        let var = opts.running_var.map(stats).transpose()?;
        let out = ops::batch_norm::call(&x, weight.as_ref(), bias.as_ref(), mean.as_ref(), var.as_ref(),
            opts.use_input_stats, opts.momentum, opts.eps, true)?;
        if opts.use_input_stats {
            for (target, values) in [(opts.running_mean, mean), (opts.running_var, var)] {
                if let (Some(target), Some(values)) = (target, values) {
                    let samples = ops::view::call(&values, &[batch, channels])?;
                    let average = ops::mean_dim::call(&samples, Some(&[0]), false, None)?;
                    ops::copy_::call(target, &average, false)?;
                }
            }
        }
        ops::view::call(&out, &sizes)
    }
}

/// Optional arguments of [`rms_norm`].
#[derive(Debug, Default, Clone, Copy)]
pub struct RMSNormOpts<'a> {
    pub weight: Option<&'a Tensor>,
    pub eps: Option<f64>,
}

/// Optional arguments of [`local_response_norm`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LocalResponseNormOpts {
    pub alpha: f64,
    pub beta: f64,
    pub k: f64,
}

impl Default for LocalResponseNormOpts {
    fn default() -> Self {
        Self { alpha: 1e-4, beta: 0.75, k: 1.0 }
    }
}

functions! {
    /// Scales each vector by the reciprocal root mean square of its elements.
    fn rms_norm, try_rms_norm, rms_norm_opts, try_rms_norm_opts(
        input: &Tensor, normalized_shape: &[i64]; opts: RMSNormOpts
    ) {
        torch_check!(!normalized_shape.is_empty(),
            "Expected normalized_shape to be at least 1-dimensional, i.e., containing at least one element, but got normalized_shape = {normalized_shape:?}");
        if let Some(weight) = opts.weight {
            torch_check!(*weight.sizes() == *normalized_shape,
                "Expected weight to be of same shape as normalized_shape, but got weight of shape {:?} and normalized_shape = {normalized_shape:?}", weight.sizes());
        }
        let shape = input.sizes();
        let count = normalized_shape.len();
        torch_check_value!(shape.len() >= count,
            "Input tensor must have at least {count} dimensions, but got {}", shape.len());
        if !shape.ends_with(normalized_shape) {
            let expected = normalized_shape.iter().map(i64::to_string).collect::<Vec<_>>().join(", ");
            return Err(torch_error!(Runtime, "Given normalized_shape={normalized_shape:?}, expected input with shape [*{expected}], but got input of size{shape:?}"));
        }
        let dtype = input.dtype();
        torch_check_not_implemented!(input.is_floating_point() || input.is_complex(),
            "\"rms_norm\" not implemented for '{dtype:?}'");
        if let Some(weight) = opts.weight && weight.dtype() != dtype && !input.is_complex() {
            torch2rust_c10::torch_warn_once!(
                "Mismatch dtype between input and weight: input dtype = {dtype:?}, weight dtype = {:?}, Cannot dispatch to fused implementation.", weight.dtype()
            );
        }
        let compute = match dtype {
            ScalarType::Half | ScalarType::BFloat16 => ScalarType::Float,
            _ => dtype,
        };
        let eps = opts.eps.unwrap_or(match compute {
            ScalarType::Double | ScalarType::ComplexDouble => f64::EPSILON,
            _ => f64::from(f32::EPSILON),
        });
        let x = input.try_to(compute)?;
        let dims: Vec<_> = (input.dim() - count as i64..input.dim()).rev().collect();
        let square = ops::pow::call(&x, 2.into())?;
        let mean = ops::mean_dim::call(&square, Some(&dims), true, None)?;
        let scale = ops::rsqrt::call(&mean.try_add_scalar(eps)?)?;
        let mut result = ops::mul::call(&x, &scale)?;
        if let Some(weight) = opts.weight {
            result = ops::mul::call(&result, weight)?;
        }
        ops::contiguous::call(&result.try_to(dtype)?, input.suggest_memory_format())
    }

    /// Divides each channel by a power of the local mean square across nearby channels.
    fn local_response_norm, try_local_response_norm, local_response_norm_opts, try_local_response_norm_opts(
        input: &Tensor, size: i64; opts: LocalResponseNormOpts
    ) {
        let dim = input.dim();
        torch_check_value!(dim >= 3, "Expected 3D or higher dimensionality                          input (got {dim} dimensions)");
        if input.numel() == 0 {
            return Ok(input.shallow_clone());
        }
        torch_check!(dim != 3 || size > 0, "integer out of range");
        torch_check!(size > 0, "kernel size should be greater than zero, but got kT: {size} kH: 1 kW: 1");
        let shape = input.sizes();
        let square = ops::mul::call(input, input)?;
        let (left, right) = (size / 2, (size - 1) / 2);
        let pooled = if dim == 3 {
            let x = ops::unsqueeze::call(&square, 1)?;
            let padded = ops::constant_pad_nd::call(&x, &[0, 0, left, right], 0.into())?;
            ops::avg_pool2d::call(&padded, &[size, 1], &[1], &[0], false, true, None)?
        } else {
            let x = ops::view::call(&square, &[shape[0], 1, shape[1], shape[2], -1])?;
            let padded = ops::constant_pad_nd::call(&x, &[0, 0, 0, 0, left, right], 0.into())?;
            ops::avg_pool3d::call(&padded, &[size, 1, 1], &[1], &[0], false, true, None)?
        };
        let average = ops::view::call(&pooled, &shape)?;
        let base = average.try_mul_scalar(opts.alpha)?.try_add_scalar(opts.k)?;
        ops::div::call(input, &ops::pow::call(&base, opts.beta.into())?)
    }
}
