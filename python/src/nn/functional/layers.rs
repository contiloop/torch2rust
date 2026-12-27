// SPDX-License-Identifier: BSD-3-Clause

options! {
    LocalResponseNormOpts { alpha, beta, k }
    EmbeddingOpts { padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse }
}

/// Where the arguments of a loss are that say what to do with the losses of the elements. The first two are
/// from old versions of PyTorch.
pub struct Legacy {
    pub size_average: usize,
    pub reduce: usize,
    pub reduction: usize,
}

impl Legacy {
    pub fn read(&self, r: &PythonArgs) -> PyResult<Reduction> {
        let size_average: Option<bool> = Optional::read(r, self.size_average, None)?;
        let reduce: Option<bool> = Optional::read(r, self.reduce, None)?;
        if size_average.is_none() && reduce.is_none() {
            return Optional::read(r, self.reduction, Reduction::default());
        }
        let reduction = match (size_average.unwrap_or(true), reduce.unwrap_or(true)) {
            (true, true) => Reduction::Mean,
            (false, true) => Reduction::Sum,
            (_, false) => Reduction::None,
        };
        let name = reduction.name();
        warn(
            r.py(),
            &format!(
                "size_average and reduce args will be deprecated, please use reduction='{name}' instead."
            ),
        )?;
        Ok(reduction)
    }
}

fn embedding<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, weight, opts) = (r.tensor(0)?, r.tensor(1)?, Options::read(r, 2)?);
    r.call(|| functional::try_embedding_opts(&input, &weight, opts))
}

fn batch_norm_signature() -> String {
    let opts = BatchNormOpts::default();
    format!(
        "batch_norm(Tensor input, Tensor? running_mean, Tensor? running_var, Tensor? weight=None, Tensor? \
         bias=None, PyObject* training={}, PyObject* momentum={}, PyObject* eps={})",
        default_of(opts.training),
        default_of(opts.momentum),
        default_of(opts.eps)
    )
}

fn batch_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let (running_mean, running_var) = (r.optional_tensor(1)?, r.optional_tensor(2)?);
    let (weight, bias) = (r.optional_tensor(3)?, r.optional_tensor(4)?);
    let defaults = BatchNormOpts::default();
    let opts = BatchNormOpts {
        weight: weight.as_deref(),
        bias: bias.as_deref(),
        training: Optional::read(r, 5, defaults.training)?,
        momentum: Optional::read(r, 6, defaults.momentum)?,
        eps: Optional::read(r, 7, defaults.eps)?,
    };
    r.call(|| {
        functional::try_batch_norm_opts(
            &input,
            running_mean.as_deref(),
            running_var.as_deref(),
            opts,
        )
    })
}

fn instance_norm_signature() -> String {
    let opts = InstanceNormOpts::default();
    format!(
        "instance_norm(Tensor input, Tensor? running_mean=None, Tensor? running_var=None, Tensor? weight=None, Tensor? \
         bias=None, PyObject* use_input_stats={}, PyObject* momentum={}, PyObject* eps={})",
        default_of(opts.use_input_stats),
        default_of(opts.momentum),
        default_of(opts.eps)
    )
}

fn instance_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let (running_mean, running_var) = (r.optional_tensor(1)?, r.optional_tensor(2)?);
    let (weight, bias) = (r.optional_tensor(3)?, r.optional_tensor(4)?);
    let defaults = InstanceNormOpts::default();
    let opts = InstanceNormOpts {
        running_mean: running_mean.as_deref(),
        running_var: running_var.as_deref(),
        weight: weight.as_deref(),
        bias: bias.as_deref(),
        use_input_stats: Optional::read(r, 5, defaults.use_input_stats)?,
        momentum: Optional::read(r, 6, defaults.momentum)?,
        eps: Optional::read(r, 7, defaults.eps)?,
    };
    r.call(|| functional::try_instance_norm_opts(&input, opts))
}

fn normalize_signature() -> String {
    let opts = NormalizeOpts::default();
    format!(
        "normalize(Tensor input, PyObject* p={}, PyObject* dim={}, double eps={}, Tensor? out=None)",
        default_of(opts.p),
        opts.dim[0],
        default_of(opts.eps)
    )
}

fn normalize<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    use pyo3::exceptions::PyRuntimeError;
    use pyo3::types::{PyComplex, PyString};

    let input = r.tensor(0)?;
    let defaults = NormalizeOpts::default();
    let dim = Optional::read(r, 2, Some(defaults.dim.to_vec()))?;
    let out = r.optional_tensor(4)?;
    let eps = r.get(3)?;
    let p = match r.object(1) {
        Some(order) if order.is_instance_of::<PyString>() => {
            let name: String = order.extract()?;
            return r.call(|| {
                functional::try_normalize_str(&input, &name, dim.as_deref(), eps, out.as_deref())
            });
        }
        Some(order) if order.is_instance_of::<PyComplex>() => {
            return Err(PyRuntimeError::new_err(
                "linalg.vector_norm: Expected a non-complex scalar as the order of norm.",
            ));
        }
        Some(order) if !order.is_none() => order.extract()?,
        _ => defaults.p,
    };
    let opts =
        NormalizeOpts { p, dim: dim.as_deref().unwrap_or_default(), eps, out: out.as_deref() };
    r.call(|| functional::try_normalize_opts(&input, opts))
}

fn norm_signature(start: &str) -> String {
    let eps = default_of(NormOpts::default().eps);
    format!("{start}, Tensor? weight=None, Tensor? bias=None, PyObject* eps={eps})")
}

fn rms_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let shape: DimVector = r.get(1)?;
    let weight = r.optional_tensor(2)?;
    let opts = RMSNormOpts { weight: weight.as_deref(), eps: Optional::read(r, 3, None)? };
    r.call(|| functional::try_rms_norm_opts(&input, &shape, opts))
}

fn local_response_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, size, opts) = (r.tensor(0)?, r.get(1)?, Options::read(r, 2)?);
    r.call(|| functional::try_local_response_norm_opts(&input, size, opts))
}

fn layer_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let shape: DimVector = r.get(1)?;
    let (weight, bias) = (r.optional_tensor(2)?, r.optional_tensor(3)?);
    let eps = Optional::read(r, 4, NormOpts::default().eps)?;
    let opts = NormOpts { weight: weight.as_deref(), bias: bias.as_deref(), eps };
    r.call(|| functional::try_layer_norm_opts(&input, &shape, opts))
}

fn group_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, num_groups) = (r.tensor(0)?, r.get(1)?);
    let (weight, bias) = (r.optional_tensor(2)?, r.optional_tensor(3)?);
    let eps = Optional::read(r, 4, NormOpts::default().eps)?;
    let opts = NormOpts { weight: weight.as_deref(), bias: bias.as_deref(), eps };
    r.call(|| functional::try_group_norm_opts(&input, num_groups, opts))
}

fn attention_signature() -> String {
    let opts = MultiHeadAttentionForwardOpts::default();
    format!(
        "multi_head_attention_forward(Tensor query, Tensor key, Tensor value, int64_t embed_dim_to_check, \
         int64_t num_heads, Tensor? in_proj_weight, Tensor? in_proj_bias, Tensor? bias_k, Tensor? bias_v, \
         PyObject* add_zero_attn, double dropout_p, Tensor out_proj_weight, Tensor? out_proj_bias, \
         PyObject* training={}, Tensor? key_padding_mask=None, PyObject* need_weights={}, Tensor? \
         attn_mask=None, PyObject* use_separate_proj_weight={}, Tensor? q_proj_weight=None, Tensor? \
         k_proj_weight=None, Tensor? v_proj_weight=None, Tensor? static_k=None, Tensor? static_v=None, \
         PyObject* average_attn_weights={}, PyObject* is_causal={})",
        default_of(opts.training),
        default_of(opts.need_weights),
        default_of(opts.use_separate_proj_weight),
        default_of(opts.average_attn_weights),
        default_of(opts.is_causal)
    )
}

fn multi_head_attention_forward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (query, key, value) = (r.tensor(0)?, r.tensor(1)?, r.tensor(2)?);
    let (embed_dim, num_heads) = (r.get(3)?, r.get(4)?);
    let (in_proj_weight, in_proj_bias) = (r.optional_tensor(5)?, r.optional_tensor(6)?);
    let (bias_k, bias_v) = (r.optional_tensor(7)?, r.optional_tensor(8)?);
    let (out_proj_weight, out_proj_bias) = (r.tensor(11)?, r.optional_tensor(12)?);
    let (key_padding_mask, attn_mask) = (r.optional_tensor(14)?, r.optional_tensor(16)?);
    let [q, k, v] = [r.optional_tensor(18)?, r.optional_tensor(19)?, r.optional_tensor(20)?];
    let (static_k, static_v) = (r.optional_tensor(21)?, r.optional_tensor(22)?);
    let defaults = MultiHeadAttentionForwardOpts::default();
    let opts = MultiHeadAttentionForwardOpts {
        in_proj_weight: in_proj_weight.as_deref(),
        in_proj_bias: in_proj_bias.as_deref(),
        bias_k: bias_k.as_deref(),
        bias_v: bias_v.as_deref(),
        add_zero_attn: r.truth(9)?,
        dropout_p: r.get(10)?,
        out_proj_bias: out_proj_bias.as_deref(),
        training: Optional::read(r, 13, defaults.training)?,
        key_padding_mask: key_padding_mask.as_deref(),
        need_weights: Optional::read(r, 15, defaults.need_weights)?,
        attn_mask: attn_mask.as_deref(),
        use_separate_proj_weight: Optional::read(r, 17, defaults.use_separate_proj_weight)?,
        q_proj_weight: q.as_deref(),
        k_proj_weight: k.as_deref(),
        v_proj_weight: v.as_deref(),
        static_k: static_k.as_deref(),
        static_v: static_v.as_deref(),
        average_attn_weights: Optional::read(r, 23, defaults.average_attn_weights)?,
        is_causal: Optional::read(r, 24, defaults.is_causal)?,
    };
    r.call(|| {
        functional::try_multi_head_attention_forward_opts(
            &query,
            &key,
            &value,
            embed_dim,
            num_heads,
            &out_proj_weight,
            opts,
        )
    })
}

fn nll_loss_signature() -> String {
    let opts = NllLossOpts::default();
    format!(
        "nll_loss(Tensor input, Tensor target, Tensor? weight=None, PyObject* size_average=None, int64_t \
         ignore_index={}, PyObject* reduce=None, PyObject* reduction={})",
        opts.ignore_index,
        default_of(opts.reduction)
    )
}

const CLASS_LOSS: Legacy = Legacy { size_average: 3, reduce: 5, reduction: 6 };

fn nll_loss<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, target, weight) = (r.tensor(0)?, r.tensor(1)?, r.optional_tensor(2)?);
    let (ignore_index, reduction) = (r.get(4)?, CLASS_LOSS.read(r)?);
    let opts = NllLossOpts { weight: weight.as_deref(), ignore_index, reduction };
    r.call(|| functional::try_nll_loss_opts(&input, &target, opts))
}

fn cross_entropy_signature() -> String {
    let opts = CrossEntropyOpts::default();
    let smoothing = default_of(opts.label_smoothing);
    format!(
        "cross_entropy(Tensor input, Tensor target, Tensor? weight=None, PyObject* size_average=None, \
         int64_t ignore_index={}, PyObject* reduce=None, PyObject* reduction={}, double \
         label_smoothing={smoothing})",
        opts.ignore_index,
        default_of(opts.reduction)
    )
}

fn cross_entropy<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, target, weight) = (r.tensor(0)?, r.tensor(1)?, r.optional_tensor(2)?);
    let opts = CrossEntropyOpts {
        weight: weight.as_deref(),
        ignore_index: r.get(4)?,
        reduction: CLASS_LOSS.read(r)?,
        label_smoothing: r.get(7)?,
    };
    r.call(|| functional::try_cross_entropy_opts(&input, &target, opts))
}

fn bce_signature() -> String {
    let reduction = default_of(BinaryCrossEntropyWithLogitsOpts::default().reduction);
    format!(
        "binary_cross_entropy_with_logits(Tensor input, Tensor target, Tensor? weight=None, PyObject* \
         size_average=None, PyObject* reduce=None, PyObject* reduction={reduction}, Tensor? pos_weight=None)"
    )
}

fn binary_cross_entropy_with_logits<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, target) = (r.tensor(0)?, r.tensor(1)?);
    let (weight, pos_weight) = (r.optional_tensor(2)?, r.optional_tensor(6)?);
    let reduction = Legacy { size_average: 3, reduce: 4, reduction: 5 }.read(r)?;
    let opts = BinaryCrossEntropyWithLogitsOpts {
        weight: weight.as_deref(),
        pos_weight: pos_weight.as_deref(),
        reduction,
    };
    r.call(|| functional::try_binary_cross_entropy_with_logits_opts(&input, &target, opts))
}

fn element_loss_signature(name: &str) -> String {
    let reduction = default_of(LossOpts::default().reduction);
    format!(
        "{name}(Tensor input, Tensor target, PyObject* size_average=None, PyObject* reduce=None, PyObject* \
         reduction={reduction}, Tensor? weight=None)"
    )
}

macro_rules! element_losses {
    ($($name:ident: $function:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let (input, target, weight) = (r.tensor(0)?, r.tensor(1)?, r.optional_tensor(5)?);
            let reduction = Legacy { size_average: 2, reduce: 3, reduction: 4 }.read(r)?;
            let opts = LossOpts { reduction, weight: weight.as_deref() };
            r.call(|| functional::$function(&input, &target, opts))
        }
    )* };
}

element_losses! {
    l1_loss: try_l1_loss_opts;
    mse_loss: try_mse_loss_opts;
}

fn layers_bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"embedding",
            || signature_with::<EmbeddingOpts>("embedding(Tensor input, Tensor weight"),
            embedding,
            "The rows of `weight` that `input` selects."
        ),
        binding!(
            Torch,
            c"batch_norm",
            batch_norm_signature,
            batch_norm,
            "Normalizes each channel over the batch. See `torch.nn.BatchNorm2d`."
        ),
        binding!(
            Torch,
            c"instance_norm",
            instance_norm_signature,
            instance_norm,
            "Normalizes each channel of each sample. See `torch.nn.InstanceNorm2d`."
        ),
        binding!(
            Torch,
            c"normalize",
            normalize_signature,
            normalize,
            "Divides each vector by its p-norm clamped from below by eps."
        ),
        binding!(
            Torch,
            c"rms_norm",
            [
                "rms_norm(Tensor input, IntArrayRef normalized_shape, Tensor? weight=None, PyObject* eps=None)"
            ],
            rms_norm,
            "Normalizes by the root mean square."
        ),
        binding!(
            Torch,
            c"local_response_norm",
            || signature_with::<LocalResponseNormOpts>(
                "local_response_norm(Tensor input, int64_t size"
            ),
            local_response_norm,
            "Normalizes across neighbouring channels."
        ),
        binding!(
            Torch,
            c"layer_norm",
            || norm_signature("layer_norm(Tensor input, IntArrayRef normalized_shape"),
            layer_norm,
            "Normalizes over the last dimensions, whose sizes are `normalized_shape`."
        ),
        binding!(
            Torch,
            c"group_norm",
            || norm_signature("group_norm(Tensor input, int64_t num_groups"),
            group_norm,
            "Normalizes over groups of channels."
        ),
        binding!(
            Torch,
            c"multi_head_attention_forward",
            attention_signature,
            multi_head_attention_forward,
            "What `torch.nn.MultiheadAttention` computes, with the parameters as arguments."
        ),
        binding!(
            Torch,
            c"nll_loss",
            nll_loss_signature,
            nll_loss,
            "The negative logarithm of the probability of the right class. `input` has the logarithms of \
             the probabilities."
        ),
        binding!(
            Torch,
            c"cross_entropy",
            cross_entropy_signature,
            cross_entropy,
            "The cross entropy between the classes that `input` predicts and the target. `input` has a \
             score for each class, without `softmax`. See `torch.nn.CrossEntropyLoss`."
        ),
        binding!(
            Torch,
            c"binary_cross_entropy_with_logits",
            bce_signature,
            binary_cross_entropy_with_logits,
            "The cross entropy of a decision between two classes. The sigmoid of `input` is the probability \
             of the first one."
        ),
        binding!(
            Torch,
            c"l1_loss",
            || element_loss_signature("l1_loss"),
            l1_loss,
            "The mean of `abs(input - target)`."
        ),
        binding!(
            Torch,
            c"mse_loss",
            || element_loss_signature("mse_loss"),
            mse_loss,
            "The mean of `(input - target) ** 2`."
        ),
    ]
}
