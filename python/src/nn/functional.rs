// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   merged  torch/nn/functional.py
//   merged  torch/nn/_reduction.py

//! `torch.nn.functional`: the functions of `torch2rust_nn::functional` with the arguments of Python.
//!
//! Some functions of the original are operators, such as `linear` and `conv2d`. The Python file takes them
//! from where the operators are.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::warn;
use crate::nn::settings::{Optional, Options, Setting, default_of, options, signature_with};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use torch2rust::nn::functional::{self, *};
use torch2rust::nn::{OutputSize, Reduction, Size};
use torch2rust::{ScalarType, Tensor};
use torch2rust_c10::DimVector;

options! {
    InplaceOpts { inplace }
    LeakyReluOpts { negative_slope, inplace }
    DropoutOpts { p, training, inplace }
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

/// Says that the rule for the dimension of `softmax` is an old one.
pub fn warn_about_implicit_dim(py: Python<'_>, name: &str) -> PyResult<()> {
    warn(
        py,
        &format!(
            "Implicit dimension choice for {name} has been deprecated. Change the call to include dim=X as \
             an argument."
        ),
    )
}

/// Says that a loss broadcasts, because that is mostly a mistake.
pub fn warn_about_sizes(py: Python<'_>, input: &Tensor, target: &Tensor) -> PyResult<()> {
    if input.is_same_size(target) {
        return Ok(());
    }
    warn(
        py,
        &format!(
            "Using a target size (torch.Size({:?})) that is different to the input size (torch.Size({:?})). \
             This will likely lead to incorrect results due to broadcasting. Please ensure they have the \
             same size.",
            target.sizes(),
            input.sizes()
        ),
    )
}

macro_rules! with_options {
    ($($name:ident: $function:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let (input, opts) = (r.tensor(0)?, Options::read(r, 1)?);
            r.call(|| functional::$function(&input, opts))
        }
    )* };
}

with_options! {
    relu: try_relu_opts;
    silu: try_silu_opts;
    leaky_relu: try_leaky_relu_opts;
    dropout: try_dropout_opts;
}

fn sigmoid<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    r.call(|| functional::try_sigmoid(&input))
}

fn tanh<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    r.call(|| functional::try_tanh(&input))
}

macro_rules! softmaxes {
    ($($name:ident: $function:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let input = r.tensor(0)?;
            let dim: Option<i64> = r.get(1)?;
            if dim.is_none() {
                warn_about_implicit_dim(r.py(), stringify!($name))?;
            }
            let opts = SoftmaxOpts { dtype: r.get::<Option<ScalarType>>(3)? };
            r.call(|| functional::$function(&input, dim, opts))
        }
    )* };
}

softmaxes! {
    softmax: try_softmax_opts;
    log_softmax: try_log_softmax_opts;
}

/// The output of `max_pool2d`, or a pair with the places of the largest elements.
fn max_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size = |i: usize, default: Size<2>| Optional::read(r, i, default).map(Size::each);
    let kernel_size =
        Size::<2>::from_object(&r.required(1)?).map_err(|error| r.explain(1, error))?;
    let stride = size(2, kernel_size)?;
    let (padding, dilation) = (size(3, Size::All(0))?, size(4, Size::All(1))?);
    let ceil_mode = Optional::read(r, 5, false)?;
    let kernel_size = kernel_size.each();
    if Optional::read(r, 6, false)? {
        let opts = MaxPool2dWithIndicesOpts {
            stride: stride.into(),
            padding: padding.into(),
            dilation: dilation.into(),
            ceil_mode,
        };
        return r.call(|| functional::try_max_pool2d_with_indices_opts(&input, kernel_size, opts));
    }
    let opts = MaxPool2dOpts {
        stride: stride.into(),
        padding: padding.into(),
        dilation: dilation.into(),
        ceil_mode,
    };
    r.call(|| functional::try_max_pool2d_opts(&input, kernel_size, opts))
}

fn adaptive_avg_pool2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    let size = OutputSize::from_object(&r.required(1)?).map_err(|error| r.explain(1, error))?;
    r.call(|| functional::try_adaptive_avg_pool2d(&input, size))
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

fn norm_signature(start: &str) -> String {
    let eps = default_of(NormOpts::default().eps);
    format!("{start}, Tensor? weight=None, Tensor? bias=None, PyObject* eps={eps})")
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
            warn_about_sizes(r.py(), &input, &target)?;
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

fn bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"relu",
            || signature_with::<InplaceOpts>("relu(Tensor input"),
            relu,
            "`max(0, x)`"
        ),
        binding!(
            Torch,
            c"silu",
            || signature_with::<InplaceOpts>("silu(Tensor input"),
            silu,
            "`x * sigmoid(x)`"
        ),
        binding!(
            Torch,
            c"leaky_relu",
            || signature_with::<LeakyReluOpts>("leaky_relu(Tensor input"),
            leaky_relu,
            "`x` where it is positive, and `negative_slope * x` elsewhere."
        ),
        binding!(Torch, c"sigmoid", ["sigmoid(Tensor input)"], sigmoid, "`1 / (1 + exp(-x))`"),
        binding!(Torch, c"tanh", ["tanh(Tensor input)"], tanh, "The hyperbolic tangent."),
        binding!(
            Torch,
            c"softmax",
            [
                "softmax(Tensor input, int64_t? dim=None, int64_t _stacklevel=3, ScalarType? dtype=None)"
            ],
            softmax,
            "`exp(x) / sum(exp(x))` along the dimension `dim`."
        ),
        binding!(
            Torch,
            c"log_softmax",
            [
                "log_softmax(Tensor input, int64_t? dim=None, int64_t _stacklevel=3, ScalarType? dtype=None)"
            ],
            log_softmax,
            "The logarithm of `softmax`, which is more accurate than two calls."
        ),
        binding!(
            Torch,
            c"dropout",
            || signature_with::<DropoutOpts>("dropout(Tensor input"),
            dropout,
            "Sets elements to zero with the probability `p`, and divides the others by `1 - p`. Without \
             `training`, nothing changes."
        ),
        binding!(
            Torch,
            c"max_pool2d",
            [
                "max_pool2d(Tensor input, PyObject* kernel_size, PyObject* stride=None, PyObject* padding=0, \
              PyObject* dilation=1, PyObject* ceil_mode=False, PyObject* return_indices=False)"
            ],
            max_pool2d,
            "The largest element of each window. With `return_indices`, the result is a pair with their \
             places."
        ),
        binding!(
            Torch,
            c"adaptive_avg_pool2d",
            ["adaptive_avg_pool2d(Tensor input, PyObject* output_size)"],
            adaptive_avg_pool2d,
            "The means of as many windows as the output shall have elements."
        ),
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

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let functions = crate::add_module(module, "_nn_functional")?;
    for binding in bindings() {
        let function = binding.function(module.py(), "torch2rust.nn.functional")?;
        functions.add(binding.name(), function)?;
    }
    Ok(())
}
