// SPDX-License-Identifier: BSD-3-Clause

//! `TransformerEncoderLayer` and `TransformerEncoder`.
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
    EncoderLayerState, EncoderPass, NestedTensorConditions,
};
use torch2rust::nn::{
    TransformerActivation, TransformerEncoderForwardOpts, TransformerEncoderLayerOpts,
    TransformerEncoderOpts,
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
fn init_layer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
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
    let attention = class_of(py, "MultiheadAttention")?
        .call((d_model, nhead), Some(&options(py, &attention)?))?;
    slf.setattr("self_attn", attention)?;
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
    slf.setattr("dropout1", new_dropout()?)?;
    slf.setattr("dropout2", new_dropout()?)?;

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
fn feed_forward_block<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let mut x = r.required(0)?;
    for part in ["linear1", "activation", "dropout", "linear2", "dropout2"] {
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
    let num_layers: i64 = r.get(1)?;
    let enable_nested_tensor = Optional::read(r, 3, defaults.enable_nested_tensor)?;
    let mask_check = Optional::read(r, 4, defaults.mask_check)?;
    init_state(slf)?;
    let deepcopy = py.import("copy")?.getattr("deepcopy")?;
    let layers = (0..num_layers).map(|_| deepcopy.call1((&layer,)));
    let layers = layers.collect::<PyResult<Vec<_>>>()?;
    slf.setattr("layers", class_of(py, "ModuleList")?.call1((layers,))?)?;
    slf.setattr("num_layers", num_layers)?;
    slf.setattr("norm", r.object(2).map(|norm| norm.to_owned()))?;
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

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let file = "torch2rust.nn.modules.transformer";
    let base = Some(MODULE.get(py));
    let doc = "A layer of a transformer that attends to its input, and two linear layers after that (Vaswani \
               et al., 2017).\n\n`activation` is `'relu'`, `'gelu'` or a function. With `norm_first`, the \
               norms come before the other parts and not after them. `batch_first` is about the shape of \
               the input: `(batch, places, d_model)` instead of `(places, batch, d_model)`.\n";
    let methods: Vec<&'static Binding> = vec![
        binding!(Class, c"__init__", layer_signature, init_layer, ""),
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
        binding!(Class, c"_ff_block", ["_ff_block(PyObject* x)"], feed_forward_block),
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
    module.add("TransformerEncoder", class.make(py)?)
}
