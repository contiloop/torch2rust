// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/nn/modules/lazy.py (missing: data parallel replication)

//! Shape inference runs as a forward pre-hook, before user hooks registered later.

use super::module::{entries, forward_call, place};
use super::settings::signature_with;
use crate::binding::{Binding, Object, binding};
use crate::class::{KnownClass, NewClass};
use crate::parameter::uninitialized::is_lazy;
use crate::utils::python_arg_parser::{CallArguments, PythonArgs};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyAssertionError, PyNotImplementedError, PyRuntimeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType};
use torch2rust::nn;

static MIXIN: KnownClass = KnownClass::new();

fn pending(slf: &Bound<'_, PyAny>) -> PyResult<bool> {
    for name in ["_parameters", "_buffers"] {
        if entries(&place(slf, name)?)?.iter().any(|(_, value)| is_lazy(value)) {
            return Ok(true);
        }
    }
    Ok(false)
}

fn has_uninitialized_params<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    pending(r.self_object())?.into_bound_py_any(r.py())
}

fn hooks<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let kwargs = PyDict::new(slf.py());
    kwargs.set_item("with_kwargs", true)?;
    let hook = slf.call_method(
        "register_forward_pre_hook",
        (slf.getattr("_infer_parameters")?,),
        Some(&kwargs),
    )?;
    slf.setattr("_initialize_hook", hook)?;
    let load =
        slf.call_method1("_register_load_state_dict_pre_hook", (slf.getattr("_lazy_load_hook")?,))?;
    slf.setattr("_load_hook", load)?;
    Ok(slf.py().None().into_bound(slf.py()))
}

fn init_mixin<'py>(slf: &Bound<'py, PyAny>, call: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let parent = py.import("builtins")?.getattr("super")?.call1((MIXIN.get(py), slf))?;
    forward_call(&parent.getattr("__init__")?, call)?;
    hooks(slf)
}

fn load<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (slf, state, prefix) = (r.self_object(), r.required(0)?, r.text(1)?);
    for group in ["_parameters", "_buffers"] {
        for (name, target) in entries(&place(slf, group)?)? {
            if !is_lazy(&target) {
                continue;
            }
            let key = format!("{prefix}{name}");
            if state.contains(&key)? {
                let source = state.get_item(key)?;
                if !is_lazy(&source) && crate::python_variable::is_tensor(&source) {
                    target.call_method1("materialize", (source.getattr("shape")?,))?;
                }
            }
        }
    }
    Ok(r.py().None().into_bound(r.py()))
}

fn infer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let module = r.required(0)?;
    let args = r.required(1)?.cast_into::<PyTuple>()?;
    let kwargs = r.object(2).map(|k| k.to_owned().cast_into::<PyDict>()).transpose()?;
    module.call_method("initialize_parameters", args, kwargs.as_ref())?;
    if module.call_method0("has_uninitialized_params")?.is_truthy()? {
        return Err(PyRuntimeError::new_err(format!(
            "module {} has not been fully initialized",
            module.get_type().name()?
        )));
    }
    for name in ["_initialize_hook", "_load_hook"] {
        module.getattr(name)?.call_method0("remove")?;
        module.delattr(name)?;
    }
    let class = module.getattr("cls_to_become")?;
    if !class.is_none() {
        module.setattr("__class__", class)?;
    }
    Ok(r.py().None().into_bound(r.py()))
}

fn unimplemented<'py>(slf: &Bound<'py, PyAny>, _: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyNotImplementedError::new_err(format!(
        "initialize_parameters is not implemented for {}",
        slf.get_type().name()?
    )))
}

fn init_weight(r: &PythonArgs, device: usize, bias: bool) -> PyResult<()> {
    let class = r.py().import("torch2rust._C")?.getattr("UninitializedParameter")?;
    let factory = factory(r, device)?;
    for name in if bias { &["weight", "bias"][..] } else { &["weight"][..] } {
        r.self_object().setattr(*name, class.call((), Some(&factory))?)?;
    }
    Ok(())
}

fn factory<'py>(r: &PythonArgs<'_, 'py>, device: usize) -> PyResult<Bound<'py, PyDict>> {
    let kwargs = PyDict::new(r.py());
    for (i, name) in [(device, "device"), (device + 1, "dtype")] {
        if let Some(value) = r.object(i) {
            kwargs.set_item(name, value)?;
        }
    }
    Ok(kwargs)
}

fn linear<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    slf.getattr("cls_to_become")?.call_method1("__init__", (slf, 0, 0, false))?;
    slf.setattr("out_features", r.required(0)?)?;
    init_weight(r, 2, r.truth(1)?)?;
    hooks(slf)
}

fn reset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let field = slf.getattr("_inferred_field")?;
    if !pending(slf)? && slf.getattr(field.cast::<pyo3::types::PyString>()?)?.is_truthy()? {
        return slf.getattr("cls_to_become")?.call_method1("reset_parameters", (slf,));
    }
    Ok(r.py().None().into_bound(r.py()))
}

fn materialize(slf: &Bound<'_, PyAny>, name: &str, shape: &[i64]) -> PyResult<()> {
    let value = slf.getattr(name)?;
    if !value.is_none() {
        value.call_method1("materialize", (PyTuple::new(slf.py(), shape.iter().copied())?,))?;
    }
    Ok(())
}

fn initialize_linear<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let input: i64 = r.required(0)?.call_method1("size", (-1,))?.extract()?;
    if pending(slf)? {
        let output = slf.getattr("out_features")?.extract()?;
        slf.setattr("in_features", input)?;
        materialize(slf, "weight", &[output, input])?;
        materialize(slf, "bias", &[output])?;
        slf.call_method0("reset_parameters")?;
    }
    if !slf.getattr("in_features")?.is_truthy()? {
        let width: i64 = slf.getattr("weight")?.call_method1("size", (-1,))?.extract()?;
        if width != input {
            return Err(PyAssertionError::new_err(format!(
                "The in_features inferred from input: {input} is not equal to in_features from self.weight: {width}"
            )));
        }
        slf.setattr("in_features", input)?;
    }
    Ok(r.py().None().into_bound(r.py()))
}

fn layer(
    module: &Bound<'_, PyModule>,
    file: &str,
    base: &str,
    field: &str,
    constructor: &'static Binding,
    initialize: &'static Binding,
) -> PyResult<()> {
    let py = module.py();
    let name = format!("Lazy{base}");
    let base = module.getattr(base)?.cast_into::<PyType>()?;
    let class = NewClass {
        module: &format!("torch2rust.nn.modules.{file}"),
        name: &name,
        doc: "Infers parameter shapes on the first forward pass.",
        base: Some(&base),
        methods: vec![
            constructor,
            initialize,
            binding!(Class, c"reset_parameters", ["reset_parameters()"], reset),
        ],
    }
    .make_with_mixin(py, Some(MIXIN.get(py)))?;
    class.setattr("cls_to_become", base)?;
    class.setattr("_inferred_field", field)?;
    module.add(name.as_str(), class)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let mixin = NewClass {
        name: "LazyModuleMixin", module: "torch2rust.nn.modules.lazy", base: None,
        doc: "Infers parameter shapes before the first forward pass.",
        methods: vec![
            binding!(Class,c"__init__",["__init__(PyObject* *args, PyObject* **kwargs)"],any init_mixin),
            binding!(Class,c"has_uninitialized_params",["has_uninitialized_params()"],has_uninitialized_params),
            binding!(Class,c"initialize_parameters",["initialize_parameters(PyObject* *args, PyObject* **kwargs)"],any unimplemented),
            binding!(Class,c"_infer_parameters",["_infer_parameters(PyObject* module, PyObject* args, PyObject* kwargs=None)"],infer),
            binding!(Class,c"_lazy_load_hook",["_lazy_load_hook(PyObject* state_dict, std::string prefix, PyObject* local_metadata, PyObject* strict, PyObject* missing_keys, PyObject* unexpected_keys, PyObject* error_msgs)"],load),
        ]
    }.make(py)?;
    MIXIN.set(&mixin);
    mixin.setattr("cls_to_become", py.None())?;
    module.add("LazyModuleMixin", mixin)?;
    layer(
        module,
        "linear",
        "Linear",
        "in_features",
        binding!(
            Class,
            c"__init__",
            || signature_with::<nn::LinearOpts>("__init__(int64_t out_features"),
            linear,
            ""
        ),
        binding!(
            Class,
            c"initialize_parameters",
            ["initialize_parameters(Tensor input)"],
            initialize_linear
        ),
    )?;
    for (file, family) in [("batchnorm", "BatchNorm"), ("instancenorm", "InstanceNorm")] {
        for rank in 1..=3 {
            layer(
                module,
                file,
                &format!("{family}{rank}d"),
                "num_features",
                binding!(Class, c"__init__", norm_signature, norm, ""),
                binding!(
                    Class,
                    c"initialize_parameters",
                    ["initialize_parameters(Tensor input)"],
                    initialize_norm
                ),
            )?;
        }
    }
    macro_rules! convolution {
        ($base:ident, $opts:ident, $init:ident) => {
            layer(
                module,
                "conv",
                stringify!($base),
                "in_channels",
                binding!(
                    Class,
                    c"__init__",
                    || signature_with::<nn::$opts>(
                        "__init__(int64_t out_channels, PyObject* kernel_size"
                    ),
                    $init,
                    ""
                ),
                binding!(
                    Class,
                    c"initialize_parameters",
                    ["initialize_parameters(Tensor input, PyObject* output_size=None)"],
                    initialize_conv
                ),
            )?;
        };
    }
    convolution!(Conv1d, Conv1dOpts, conv);
    convolution!(Conv2d, Conv2dOpts, conv);
    convolution!(Conv3d, Conv3dOpts, conv);
    convolution!(ConvTranspose1d, ConvTranspose1dOpts, transpose);
    convolution!(ConvTranspose2d, ConvTranspose2dOpts, transpose);
    convolution!(ConvTranspose3d, ConvTranspose3dOpts, transpose);
    Ok(())
}

// LazyInstanceNorm shares the defaults of LazyBatchNorm, including trainable affine parameters.
fn norm_signature() -> String {
    let start = signature_with::<nn::BatchNormOpts>("__init__(");
    let bias = super::settings::default_of(nn::BatchNormOpts::default().bias);
    format!("{}, *, PyObject* bias={bias})", start.trim_end_matches(')'))
}

fn norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let factory = factory(r, 4)?;
    let opts: nn::BatchNormOpts = super::settings::Options::read(r, 0)?;
    let bias = r.truth(6)?;
    // The eager constructor registers the counter and the optional parameter and buffer slots.
    slf.getattr("cls_to_become")?.call_method(
        "__init__",
        (slf, 0, opts.eps, opts.momentum, false, opts.track_running_stats),
        Some(&factory),
    )?;
    slf.setattr("affine", opts.affine)?;
    if opts.affine {
        init_weight(r, 4, bias)?;
    }
    if opts.track_running_stats {
        let buffer = r.py().import("torch2rust._C")?.getattr("UninitializedBuffer")?;
        for name in ["running_mean", "running_var"] {
            slf.setattr(name, buffer.call((), Some(&factory))?)?;
        }
    }
    hooks(slf)
}

fn initialize_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    if pending(slf)? {
        let features: i64 = r.required(0)?.getattr("shape")?.get_item(1)?.extract()?;
        slf.setattr("num_features", features)?;
        for name in ["weight", "bias", "running_mean", "running_var"] {
            materialize(slf, name, &[features])?;
        }
        slf.call_method0("reset_parameters")?;
    }
    Ok(r.py().None().into_bound(r.py()))
}

fn conv<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    init_conv(r, false)
}

fn transpose<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    init_conv(r, true)
}

fn init_conv<'py>(r: &PythonArgs<'_, 'py>, transposed: bool) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let device = if transposed { 9 } else { 8 };
    let kwargs = factory(r, device)?;
    // Forward the supplied options to the eager constructor for validation and tuple expansion.
    let names: &[&str] = if transposed {
        &["stride", "padding", "output_padding", "groups", "bias", "dilation", "padding_mode"]
    } else {
        &["stride", "padding", "dilation", "groups", "bias", "padding_mode"]
    };
    for (index, &key) in names.iter().enumerate() {
        if let Some(value) = r.object(index + 2) {
            kwargs.set_item(key, value)?;
        }
    }
    kwargs.set_item("bias", false)?;
    slf.getattr("cls_to_become")?.call_method(
        "__init__",
        (slf, 0, 0, r.required(1)?),
        Some(&kwargs),
    )?;
    slf.setattr("out_channels", r.required(0)?)?;
    init_weight(r, device, r.truth(6)?)?;
    hooks(slf)
}

fn initialize_conv<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    if pending(slf)? {
        let shape = r.required(0)?.getattr("shape")?;
        let kernel: Vec<i64> = slf.getattr("kernel_size")?.extract()?;
        let single = kernel.len() + 1;
        let batch = single + 1;
        let rank = shape.len()?;
        if rank != single && rank != batch {
            return Err(PyRuntimeError::new_err(format!(
                "Expected {single}D (unbatched) or {batch}D (batched) input to {}, but got input of size: {shape}",
                slf.get_type().name()?
            )));
        }
        let input: i64 = shape.get_item(rank - single)?.extract()?;
        slf.setattr("in_channels", input)?;
        let groups: i64 = slf.getattr("groups")?.extract()?;
        if groups <= 0 || input % groups != 0 {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "in_channels must be divisible by groups",
            ));
        }
        let output: i64 = slf.getattr("out_channels")?.extract()?;
        let mut weight = if slf.getattr("transposed")?.is_truthy()? {
            vec![input, output / groups]
        } else {
            vec![output, input / groups]
        };
        weight.extend(kernel);
        materialize(slf, "weight", &weight)?;
        materialize(slf, "bias", &[output])?;
        slf.call_method0("reset_parameters")?;
    }
    Ok(r.py().None().into_bound(r.py()))
}
