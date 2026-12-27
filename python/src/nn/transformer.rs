// SPDX-License-Identifier: BSD-3-Clause

//! Transformer layers, stacks and the complete model.
//!
//! Their parts are modules, which a program can replace or override. So `forward` calls them through
//! Python. Everything around that, such as the masks, is the code of `torch2rust_nn`.

use crate::binding::{Binding, Object, binding};
use crate::class::{KnownClass, NewClass};
use crate::exceptions::{OrRaise, without_gil};
use crate::nn::module::{MODULE, init_state};
use crate::nn::settings::{Optional, default_of, read_factory};
use crate::python_variable::{as_tensor, tensor_of, wrap};
use crate::utils::python_arg_parser::{PythonArgs, type_name};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};
use pyo3::{IntoPyObjectExt, intern};
use torch2rust::Tensor;
use torch2rust::nn::functional::canonical_mask;
use torch2rust::nn::modules::transformer::{
    EncoderLayerState, EncoderPass, NestedTensorConditions, decoder_is_causal,
};
use torch2rust::nn::{
    GenerateSquareSubsequentMaskOpts, Transformer, TransformerActivation,
    TransformerEncoderForwardOpts, TransformerEncoderLayerOpts, TransformerEncoderOpts,
    TransformerOpts,
};

static LAYER: KnownClass = KnownClass::new();

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

/// A class of `torch.nn`.
fn class_of<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    py.import("torch2rust._C._modules")?.getattr(name)
}

/// The function of `torch.nn.functional` with this name.
fn function<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    py.import("torch2rust.nn.functional")?.getattr(name)
}

fn options<'py>(py: Python<'py>, options: &[(&str, &Object<'py>)]) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for (name, value) in options {
        dict.set_item(name, value)?;
    }
    Ok(dict)
}

fn layer_signature() -> String {
    let opts = TransformerEncoderLayerOpts::default();
    format!(
        "__init__(int64_t d_model, int64_t nhead, int64_t dim_feedforward={}, PyObject* dropout={}, \
         PyObject* activation='relu', PyObject* layer_norm_eps={}, PyObject* batch_first={}, PyObject* \
         norm_first={}, PyObject* bias={}, Device? device=None, ScalarType? dtype=None)",
        opts.dim_feedforward,
        default_of(opts.dropout),
        default_of(opts.layer_norm_eps),
        default_of(opts.batch_first),
        default_of(opts.norm_first),
        default_of(opts.bias)
    )
}

/// The layers are made one by one, in the order in which the original draws their weights.
fn init_layer<'py>(r: &PythonArgs<'_, 'py>, decoder: bool) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let defaults = TransformerEncoderLayerOpts::default();
    let (d_model, nhead, dim_feedforward) = (r.get::<i64>(0)?, r.get::<i64>(1)?, r.get::<i64>(2)?);
    let dropout = Optional::read(r, 3, defaults.dropout)?.into_bound_py_any(py)?;
    let eps = Optional::read(r, 5, defaults.layer_norm_eps)?.into_bound_py_any(py)?;
    let batch_first = Optional::read(r, 6, defaults.batch_first)?.into_bound_py_any(py)?;
    let norm_first = Optional::read(r, 7, defaults.norm_first)?;
    let bias = Optional::read(r, 8, defaults.bias)?.into_bound_py_any(py)?;
    // The types are checked here, and the objects go on.
    read_factory(r, 9)?;
    let given = |i: usize| r.object(i).map_or_else(|| none(py), |object| Ok(object.to_owned()));
    let (device, dtype) = (given(9)?, given(10)?);
    let factory = [("bias", &bias), ("device", &device), ("dtype", &dtype)];

    init_state(slf)?;
    let attention =
        [&[("dropout", &dropout), ("batch_first", &batch_first)], &factory[..]].concat();
    let attention = || {
        class_of(py, "MultiheadAttention")?.call((d_model, nhead), Some(&options(py, &attention)?))
    };
    slf.setattr("self_attn", attention()?)?;
    if decoder {
        slf.setattr("multihead_attn", attention()?)?;
    }
    let linear = |inputs: i64, outputs: i64| {
        class_of(py, "Linear")?.call((inputs, outputs), Some(&options(py, &factory)?))
    };
    let new_dropout = || class_of(py, "Dropout")?.call1((&dropout,));
    let norm = || {
        let options = options(py, &[&[("eps", &eps)], &factory[..]].concat())?;
        class_of(py, "LayerNorm")?.call((d_model,), Some(&options))
    };
    slf.setattr("linear1", linear(d_model, dim_feedforward)?)?;
    slf.setattr("dropout", new_dropout()?)?;
    slf.setattr("linear2", linear(dim_feedforward, d_model)?)?;
    slf.setattr("norm_first", norm_first)?;
    slf.setattr("norm1", norm()?)?;
    slf.setattr("norm2", norm()?)?;
    if decoder {
        slf.setattr("norm3", norm()?)?;
    }
    slf.setattr("dropout1", new_dropout()?)?;
    slf.setattr("dropout2", new_dropout()?)?;

    if decoder {
        slf.setattr("dropout3", new_dropout()?)?;
    }
    let activation = match r.object(4) {
        Some(activation) => match activation.cast::<PyString>() {
            Ok(name) => {
                let name = name.to_string();
                // Refuses other names.
                name.parse::<TransformerActivation>().or_raise()?;
                function(py, &name)?
            }
            Err(_) => activation.to_owned(),
        },
        None => function(py, "relu")?,
    };
    if decoder {
        slf.setattr("activation", activation)?;
        return none(py);
    }
    let is = |name: &str, class: &str| -> PyResult<bool> {
        Ok(activation.is(&function(py, name)?) || activation.is_instance(&class_of(py, class)?)?)
    };
    let kind = if is("relu", "ReLU")? {
        1
    } else if is("gelu", "GELU")? {
        2
    } else {
        0
    };
    slf.setattr("activation_relu_or_gelu", kind)?;
    slf.setattr("activation", activation)?;
    none(py)
}

/// The mask of an argument in the form that is added to the scores.
fn mask<'py>(r: &PythonArgs<'_, 'py>, i: usize, name: &str, src: &Tensor) -> PyResult<Object<'py>> {
    let Some(mask) = r.optional_tensor(i)? else { return none(r.py()) };
    let mask = without_gil(r.py(), || canonical_mask(Some(&mask), name, src.dtype()))?;
    mask.map_or_else(|| none(r.py()), |mask| wrap(r.py(), mask))
}

fn forward_layer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, src) = (r.py(), r.self_object(), r.required(0)?);
    let tensor = r.tensor(0)?;
    let (padding, attention) = (r.optional_tensor(2)?, r.optional_tensor(1)?);
    without_gil(py, || {
        torch2rust::nn::functional::check_mask_types(
            padding.as_deref(),
            "src_key_padding_mask",
            attention.as_deref(),
            "src_mask",
        );
        Ok(())
    })?;
    let padding = mask(r, 2, "src_key_padding_mask", &tensor)?;
    let src_mask = mask(r, 1, "src_mask", &tensor)?;
    let is_causal = r.truth(3)?.into_bound_py_any(py)?;
    let attend = |x: &Object<'py>| {
        let options = options(py, &[("is_causal", &is_causal)])?;
        slf.call_method("_sa_block", (x, &src_mask, &padding), Some(&options))
    };
    let feed_forward = |x: &Object<'py>| slf.call_method1(intern!(py, "_ff_block"), (x,));
    let norm = |name: &str, x: &Object<'py>| slf.getattr(name)?.call1((x,));
    if slf.getattr(intern!(py, "norm_first"))?.is_truthy()? {
        let x = src.add(attend(&norm("norm1", &src)?)?)?;
        x.add(feed_forward(&norm("norm2", &x)?)?)
    } else {
        let x = norm("norm1", &src.add(attend(&src)?)?)?;
        norm("norm2", &x.add(feed_forward(&x)?)?)
    }
}

/// `_sa_block`
fn attention_block<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, x) = (r.py(), r.self_object(), r.required(0)?);
    let given = |i: usize| r.object(i).map_or_else(|| none(py), |object| Ok(object.to_owned()));
    let options = PyDict::new(py);
    options.set_item("attn_mask", given(1)?)?;
    options.set_item("key_padding_mask", given(2)?)?;
    options.set_item("need_weights", false)?;
    options.set_item("is_causal", r.truth(3)?)?;
    let output = slf.getattr("self_attn")?.call((&x, &x, &x), Some(&options))?;
    slf.getattr("dropout1")?.call1((output.get_item(0)?,))
}

/// `_ff_block`
fn feed_forward_block<'py>(r: &PythonArgs<'_, 'py>, dropout: &str) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let mut x = r.required(0)?;
    for part in ["linear1", "activation", "dropout", "linear2", dropout] {
        x = slf.getattr(part)?.call1((x,))?;
    }
    Ok(x)
}

fn encoder_signature() -> String {
    let opts = TransformerEncoderOpts::default();
    format!(
        "__init__(PyObject* encoder_layer, int64_t num_layers, PyObject* norm=None, PyObject* \
         enable_nested_tensor={}, PyObject* mask_check={})",
        default_of(opts.enable_nested_tensor),
        default_of(opts.mask_check)
    )
}

/// What decides whether the original uses nested tensors, from the attributes of a layer.
fn why_no_nested_tensor(layer: &Bound<'_, PyAny>) -> PyResult<Option<&'static str>> {
    if !LAYER.has(layer) {
        return Ok(Some("encoder_layer was not TransformerEncoderLayer"));
    }
    let attention = layer.getattr("self_attn")?;
    let is_true = |object: &Bound<'_, PyAny>, name: &str| object.getattr(name)?.is_truthy();
    let eps = |name: &str| layer.getattr(name)?.getattr("eps")?.extract::<f64>();
    let conditions = NestedTensorConditions {
        norm_first: is_true(layer, "norm_first")?,
        batch_first: is_true(&attention, "batch_first")?,
        qkv_same_embed_dim: is_true(&attention, "_qkv_same_embed_dim")?,
        has_in_proj_bias: !attention.getattr("in_proj_bias")?.is_none(),
        activation_relu_or_gelu: is_true(layer, "activation_relu_or_gelu")?,
        eps: [eps("norm1")?, eps("norm2")?],
        num_heads: attention.getattr("num_heads")?.extract()?,
    };
    Ok(conditions.why_not())
}

fn init_encoder<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, layer) = (r.py(), r.self_object(), r.required(0)?);
    let defaults = TransformerEncoderOpts::default();

    let enable_nested_tensor = Optional::read(r, 3, defaults.enable_nested_tensor)?;
    let mask_check = Optional::read(r, 4, defaults.mask_check)?;
    init_stack(r)?;
    slf.setattr("enable_nested_tensor", enable_nested_tensor)?;
    slf.setattr("mask_check", mask_check)?;
    let why_not = why_no_nested_tensor(&layer)?;
    let enabled = without_gil(py, || {
        Ok(NestedTensorConditions::use_nested_tensor(enable_nested_tensor, why_not))
    })?;
    slf.setattr("use_nested_tensor", enabled)?;
    none(py)
}

fn forward_encoder<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let layers = slf.getattr("layers")?;
    let first = layers.get_item(0)?;
    let flag = |name: &str, default: bool| -> PyResult<bool> {
        slf.getattr_opt(name)?.map_or(Ok(default), |value| value.is_truthy())
    };
    let mut requires_grad = false;
    for parameter in first.call_method0("parameters")?.try_iter()? {
        requires_grad |= as_tensor(&parameter?).is_some_and(Tensor::requires_grad);
    }
    let state = EncoderLayerState {
        batch_first: first.getattr("self_attn")?.getattr("batch_first")?.is_truthy()?,
        training: first.getattr("training")?.is_truthy()?,
        requires_grad,
    };
    let mask_check =
        if flag("use_nested_tensor", false)? { Some(flag("mask_check", true)?) } else { None };
    let (src, mask, padding) = (r.tensor(0)?, r.optional_tensor(1)?, r.optional_tensor(2)?);
    let is_causal: Option<bool> = Optional::read(r, 3, None)?;
    let pass = without_gil(py, || {
        let opts = TransformerEncoderForwardOpts {
            mask: mask.as_deref(),
            src_key_padding_mask: padding.as_deref(),
            is_causal,
        };
        EncoderPass::try_new(&src, opts, state, mask_check)
    })?;
    let opts = pass.layer_opts();
    let object = |mask: Option<&Tensor>| {
        mask.map_or_else(|| none(py), |mask| wrap(py, mask.shallow_clone()))
    };
    let arguments = PyDict::new(py);
    arguments.set_item("src_mask", object(opts.src_mask)?)?;
    arguments.set_item("is_causal", opts.is_causal)?;
    arguments.set_item("src_key_padding_mask", object(opts.src_key_padding_mask)?)?;
    let mut output = r.required(0)?;
    for layer in layers.try_iter()? {
        output = layer?.call((output,), Some(&arguments))?;
    }
    if as_tensor(&output).is_none() {
        let message = format!("expected a Tensor from the layers, but got {}", type_name(&output));
        return Err(PyTypeError::new_err(message));
    }
    let last = tensor_of(&output).shallow_clone();
    let output = wrap(py, without_gil(py, || pass.try_finish(last))?)?;
    let norm = slf.getattr("norm")?;
    if norm.is_none() { Ok(output) } else { norm.call1((output,)) }
}

fn encoder_feed_forward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    feed_forward_block(r, "dropout2")
}

fn decoder_feed_forward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    feed_forward_block(r, "dropout3")
}

fn init_stack<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, layer) = (r.py(), r.self_object(), r.required(0)?);
    let num_layers: i64 = r.get(1)?;
    init_state(slf)?;
    let deepcopy = py.import("copy")?.getattr("deepcopy")?;
    let layers = (0..num_layers).map(|_| deepcopy.call1((&layer,)));
    let layers = layers.collect::<PyResult<Vec<_>>>()?;
    slf.setattr("layers", class_of(py, "ModuleList")?.call1((layers,))?)?;
    slf.setattr("num_layers", num_layers)?;
    slf.setattr("norm", r.object(2).map(|norm| norm.to_owned()))?;
    none(py)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let file = "torch2rust.nn.modules.transformer";
    let base = Some(MODULE.get(py));
    let doc = "A layer of a transformer that attends to its input, and two linear layers after that (Vaswani \
               et al., 2017).\n\n`activation` is `'relu'`, `'gelu'` or a function. With `norm_first`, the \
               norms come before the other parts and not after them. `batch_first` is about the shape of \
               the input: `(batch, places, d_model)` instead of `(places, batch, d_model)`.\n";
    let methods: Vec<&'static Binding> = vec![
        binding!(Class, c"__init__", layer_signature, |r| init_layer(r, false), ""),
        binding!(
            Class,
            c"forward",
            [
                "forward(Tensor src, Tensor? src_mask=None, Tensor? src_key_padding_mask=None, PyObject* \
              is_causal=False)"
            ],
            forward_layer
        ),
        binding!(
            Class,
            c"_sa_block",
            ["_sa_block(PyObject* x, PyObject* attn_mask, PyObject* key_padding_mask, PyObject* \
              is_causal=False)"],
            attention_block
        ),
        binding!(Class, c"_ff_block", ["_ff_block(PyObject* x)"], encoder_feed_forward),
    ];
    let class = NewClass { name: "TransformerEncoderLayer", module: file, doc, base, methods };
    let class = class.make(py)?;
    LAYER.set(&class);
    module.add("TransformerEncoderLayer", class)?;
    let doc = "`num_layers` copies of a layer, one after the other, and then `norm`.\n\n`mask` is added to \
               the scores of attention, or true at the places to leave out. `src_key_padding_mask` marks the \
               places of a batch that have no content.\n";
    let methods: Vec<&'static Binding> = vec![
        binding!(Class, c"__init__", encoder_signature, init_encoder, ""),
        binding!(
            Class,
            c"forward",
            [
                "forward(Tensor src, Tensor? mask=None, Tensor? src_key_padding_mask=None, PyObject* \
              is_causal=None)"
            ],
            forward_encoder
        ),
    ];
    let class = NewClass { name: "TransformerEncoder", module: file, doc, base, methods };
    module.add("TransformerEncoder", class.make(py)?)?;
    init_decoder(module, file)
}

fn given<'py>(r: &PythonArgs<'_, 'py>, i: usize) -> Object<'py> {
    r.object(i).map_or_else(|| r.py().None().into_bound(r.py()), |x| x.to_owned())
}

fn cross_attention_block<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let mem = r.required(1)?;
    let opts = PyDict::new(py);
    opts.set_item("attn_mask", given(r, 2))?;
    opts.set_item("key_padding_mask", given(r, 3))?;
    opts.set_item("need_weights", false)?;
    opts.set_item("is_causal", r.truth(4)?)?;
    let output = slf.getattr("multihead_attn")?.call((r.required(0)?, &mem, &mem), Some(&opts))?;
    slf.getattr("dropout2")?.call1((output.get_item(0)?,))
}

// A module activation lives in _modules, not in the state dictionary's top level.
// PyTorch installs the fallback before Module restores that dictionary.
fn set_decoder_state<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let state = r.required(0)?;
    let dict = state.cast::<PyDict>()?;
    if !dict.contains("activation")? {
        dict.set_item("activation", function(r.py(), "relu")?)?;
    }
    MODULE.get(r.py()).call_method1("__setstate__", (r.self_object(), state))
}

fn forward_decoder_layer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let pre = slf.getattr("norm_first")?.is_truthy()?;
    let mut x = r.required(0)?;
    for name in ["norm1", "norm2", "norm3"] {
        let input = if pre { slf.getattr(name)?.call1((&x,))? } else { x.clone() };
        let update = match name {
            "norm1" => {
                slf.call_method1("_sa_block", (input, given(r, 2), given(r, 4), r.truth(6)?))?
            }
            "norm2" => slf.call_method1(
                "_mha_block",
                (input, r.required(1)?, given(r, 3), given(r, 5), r.truth(7)?),
            )?,
            _ => slf.call_method1("_ff_block", (input,))?,
        };
        x = x.add(update)?;
        if !pre {
            x = slf.getattr(name)?.call1((x,))?;
        }
    }
    Ok(x)
}

fn decoder_args<'py>(r: &PythonArgs<'_, 'py>, indices: [usize; 6]) -> PyResult<Bound<'py, PyDict>> {
    let kwargs = PyDict::new(r.py());
    let names = [
        "tgt_mask",
        "memory_mask",
        "tgt_key_padding_mask",
        "memory_key_padding_mask",
        "tgt_is_causal",
        "memory_is_causal",
    ];
    for (name, i) in names.into_iter().zip(indices) {
        if name == "memory_is_causal" {
            kwargs.set_item(name, r.truth(i)?)?;
        } else {
            kwargs.set_item(name, given(r, i))?;
        }
    }
    Ok(kwargs)
}

fn forward_decoder<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let layers = slf.getattr("layers")?;
    let batch = layers.get_item(0)?.getattr("self_attn")?.getattr("batch_first")?.is_truthy()?;
    let (tgt, mask) = (r.tensor(0)?, r.optional_tensor(2)?);
    let hint: Option<bool> = Optional::read(r, 6, None)?;
    let causal = without_gil(py, || decoder_is_causal(&tgt, batch, mask.as_deref(), hint))?;
    let kwargs = decoder_args(r, [2, 3, 4, 5, 6, 7])?;
    kwargs.set_item("tgt_is_causal", causal)?;
    let mut output = r.required(0)?;
    let memory = r.required(1)?;
    for layer in layers.try_iter()? {
        output = layer?.call((output, &memory), Some(&kwargs))?;
    }
    let norm = slf.getattr("norm")?;
    if norm.is_none() { Ok(output) } else { norm.call1((output,)) }
}

fn transformer_signature() -> String {
    let opts = TransformerOpts::default();
    format!(
        "__init__(int64_t d_model={}, int64_t nhead={}, int64_t num_encoder_layers={}, int64_t num_decoder_layers={}, int64_t dim_feedforward={}, PyObject* dropout={}, PyObject* activation='relu', PyObject* custom_encoder=None, PyObject* custom_decoder=None, PyObject* layer_norm_eps={}, PyObject* batch_first={}, PyObject* norm_first={}, PyObject* bias={}, Device? device=None, ScalarType? dtype=None)",
        opts.d_model,
        opts.nhead,
        opts.num_encoder_layers,
        opts.num_decoder_layers,
        opts.dim_feedforward,
        default_of(opts.dropout),
        default_of(opts.layer_norm_eps),
        default_of(opts.batch_first),
        default_of(opts.norm_first),
        default_of(opts.bias)
    )
}

fn init_transformer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    init_state(slf)?;
    let (d_model, nhead) = (r.get::<i64>(0)?, r.get::<i64>(1)?);
    let batch_first = r.truth(10)?;
    read_factory(r, 13)?;
    for (name, stack, layer, count, custom) in [
        ("encoder", "TransformerEncoder", "TransformerEncoderLayer", 2, 7),
        ("decoder", "TransformerDecoder", "TransformerDecoderLayer", 3, 8),
    ] {
        if let Some(module) = r.object(custom) {
            slf.setattr(name, module.to_owned())?;
            continue;
        }
        let norm_opts = PyDict::new(py);
        let opts = PyDict::new(py);
        for (key, i) in [
            ("dropout", 5),
            ("activation", 6),
            ("layer_norm_eps", 9),
            ("batch_first", 10),
            ("norm_first", 11),
            ("bias", 12),
            ("device", 13),
            ("dtype", 14),
        ] {
            if let Some(value) = r.object(i) {
                opts.set_item(key, &*value)?;
                match key {
                    "layer_norm_eps" => norm_opts.set_item("eps", &*value)?,
                    "bias" | "device" | "dtype" => norm_opts.set_item(key, &*value)?,
                    _ => {}
                }
            }
        }
        let layer = class_of(py, layer)?.call((d_model, nhead, r.get::<i64>(4)?), Some(&opts))?;
        let norm = class_of(py, "LayerNorm")?.call((d_model,), Some(&norm_opts))?;
        slf.setattr(name, class_of(py, stack)?.call1((layer, r.get::<i64>(count)?, norm))?)?;
    }
    slf.call_method0("_reset_parameters")?;
    slf.setattr("d_model", d_model)?;
    slf.setattr("nhead", nhead)?;
    slf.setattr("batch_first", batch_first)?;
    none(py)
}

fn reset_parameters<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    for parameter in r.self_object().call_method0("parameters")?.try_iter()? {
        let parameter = tensor_of(&parameter?).shallow_clone();
        without_gil(r.py(), || Transformer::reset_parameter(&parameter))?;
    }
    none(r.py())
}

fn forward_transformer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let (src, tgt) = (r.tensor(0)?, r.tensor(1)?);
    let d_model = slf.getattr("d_model")?.extract::<i64>()?;
    let batch = slf.getattr("batch_first")?.is_truthy()?;
    without_gil(r.py(), || Transformer::check_inputs(&src, &tgt, d_model, batch))?;
    let opts = PyDict::new(r.py());
    opts.set_item("mask", given(r, 2))?;
    opts.set_item("src_key_padding_mask", given(r, 5))?;
    opts.set_item("is_causal", given(r, 8))?;
    let memory = slf.getattr("encoder")?.call((r.required(0)?,), Some(&opts))?;
    let opts = decoder_args(r, [3, 4, 6, 7, 9, 10])?;
    slf.getattr("decoder")?.call((r.required(1)?, memory), Some(&opts))
}

fn generate_mask<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let sz = r.get::<i64>(0)?;
    let (device, dtype) = read_factory(r, 1)?;
    let opts = GenerateSquareSubsequentMaskOpts { device, dtype };
    wrap(
        r.py(),
        without_gil(r.py(), || Transformer::try_generate_square_subsequent_mask_opts(sz, opts))?,
    )
}

fn init_decoder(module: &Bound<'_, PyModule>, file: &str) -> PyResult<()> {
    let py = module.py();
    let base = Some(MODULE.get(py));
    let methods = vec![
        binding!(Class, c"__setstate__", ["__setstate__(PyObject* state)"], set_decoder_state),
        binding!(Class, c"__init__", layer_signature, |r| init_layer(r, true), ""),
        binding!(
            Class,
            c"forward",
            [
                "forward(Tensor tgt, Tensor memory, Tensor? tgt_mask=None, Tensor? memory_mask=None, \
            Tensor? tgt_key_padding_mask=None, Tensor? memory_key_padding_mask=None, PyObject* tgt_is_causal=False, \
            PyObject* memory_is_causal=False)"
            ],
            forward_decoder_layer
        ),
        binding!(
            Class,
            c"_sa_block",
            [
                "_sa_block(PyObject* x, PyObject* attn_mask, PyObject* key_padding_mask, PyObject* is_causal=False)"
            ],
            attention_block
        ),
        binding!(
            Class,
            c"_mha_block",
            [
                "_mha_block(PyObject* x, PyObject* mem, PyObject* attn_mask, PyObject* key_padding_mask, PyObject* is_causal=False)"
            ],
            cross_attention_block
        ),
        binding!(Class, c"_ff_block", ["_ff_block(PyObject* x)"], decoder_feed_forward),
    ];
    let name = "TransformerDecoderLayer";
    let doc =
        "Self-attention over the target, attention over encoder memory and a feed-forward block.";
    module.add(name, NewClass { name, module: file, doc, base, methods }.make(py)?)?;
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            ["__init__(PyObject* decoder_layer, int64_t num_layers, PyObject* norm=None)"],
            init_stack
        ),
        binding!(
            Class,
            c"forward",
            [
                "forward(Tensor tgt, Tensor memory, Tensor? tgt_mask=None, Tensor? memory_mask=None, \
            Tensor? tgt_key_padding_mask=None, Tensor? memory_key_padding_mask=None, PyObject* tgt_is_causal=None, \
            PyObject* memory_is_causal=False)"
            ],
            forward_decoder
        ),
    ];
    let name = "TransformerDecoder";
    let doc = "Independent copies of a decoder layer followed by an optional normalization.";
    module.add(name, NewClass { name, module: file, doc, base, methods }.make(py)?)?;
    let methods = vec![
        binding!(Class, c"__init__", transformer_signature, init_transformer, ""),
        binding!(Class, c"_reset_parameters", ["_reset_parameters()"], reset_parameters),
        binding!(
            Class,
            c"forward",
            ["forward(Tensor src, Tensor tgt, Tensor? src_mask=None, Tensor? tgt_mask=None, \
            Tensor? memory_mask=None, Tensor? src_key_padding_mask=None, Tensor? tgt_key_padding_mask=None, \
            Tensor? memory_key_padding_mask=None, PyObject* src_is_causal=None, PyObject* tgt_is_causal=None, \
            PyObject* memory_is_causal=False)"],
            forward_transformer
        ),
    ];
    let name = "Transformer";
    let doc = "Encode a source sequence and decode a target sequence using the encoder output.";
    let class = NewClass { name, module: file, doc, base, methods }.make(py)?;
    let mask = binding!(
        Nn,
        c"generate_square_subsequent_mask",
        [
            "generate_square_subsequent_mask(int64_t sz, Device? device=None, ScalarType? dtype=None)"
        ],
        generate_mask
    );
    class.setattr(
        mask.name(),
        py.import("builtins")?.getattr("staticmethod")?.call1((mask.function(py, file)?,))?,
    )?;
    module.add(name, class)
}
