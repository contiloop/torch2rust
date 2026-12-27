// SPDX-License-Identifier: BSD-3-Clause

//! Optimizers whose options, defaults, checks and formulas are those of
//! `torch2rust_optim`.

use crate::binding::{Binding, Object, binding};
use crate::class::NewClass;
use crate::exceptions::{OrRaise, without_gil};
use crate::files::to_object;
use crate::missing::NotInTorch2rust;
use crate::optim::optimizer::{OPTIMIZER, initialize, param_groups, params_of, set_state};
use crate::python_variable::{as_tensor, is_tensor, wrap};
use crate::utils::python_arg_parser::{CallArguments, PythonArgs, type_name};
use crate::utils::python_numbers::{
    check_double, check_long, is_bool, unpack_double, unpack_index,
};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyString, PyTuple, PyType};
use torch2rust::optim::{
    ASGDOpts, AdadeltaOpts, AdafactorOpts, AdagradOpts, AdamOpts, AdamWOpts, AdamaxOpts, MuonOpts,
    NAdamOpts, RAdamOpts, RMSpropOpts, RpropOpts, SGDOpts,
};
use torch2rust::{Dict, IValue};
use torch2rust_autograd::{enable_grad, no_grad};
use torch2rust_optim::Algorithm;
use torch2rust_optim::optimizer::{ParamState, update_params_with_defaults};

// Python's constructor order can differ from insertion order in defaults and checkpoints.
fn argument_index<A: Algorithm>(key: &str, index: usize) -> usize {
    let order: &[&str] = match A::NAME {
        "NAdam" => &[
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "momentum_decay",
            "decoupled_weight_decay",
            "foreach",
            "maximize",
            "capturable",
            "differentiable",
        ],
        "RAdam" => &[
            "lr",
            "betas",
            "eps",
            "weight_decay",
            "decoupled_weight_decay",
            "foreach",
            "maximize",
            "capturable",
            "differentiable",
        ],
        "Rprop" => {
            &["lr", "etas", "step_sizes", "capturable", "foreach", "maximize", "differentiable"]
        }
        "Adagrad" => &[
            "lr",
            "lr_decay",
            "weight_decay",
            "initial_accumulator_value",
            "eps",
            "foreach",
            "maximize",
            "differentiable",
            "fused",
        ],
        "RMSprop" => &[
            "lr",
            "alpha",
            "eps",
            "weight_decay",
            "momentum",
            "centered",
            "capturable",
            "foreach",
            "maximize",
            "differentiable",
        ],
        "Adadelta" => &[
            "lr",
            "rho",
            "eps",
            "weight_decay",
            "foreach",
            "capturable",
            "maximize",
            "differentiable",
        ],
        _ => return index,
    };
    order.iter().position(|name| *name == key).expect("known optimizer option")
}

/// The option that decides between `Adam` and `AdamW`, which only `Adam` has as an argument.
const DECOUPLED: &str = "decoupled_weight_decay";

/// An algorithm with its class.
trait PythonAlgorithm: Algorithm {
    /// The names of the options in the order of Python, made when the first optimizer needs them.
    fn names(py: Python<'_>) -> &'static Names;
}

type Names = Vec<(&'static str, Py<PyString>)>;

macro_rules! algorithms {
    ($($opts:ty)*) => { $(
        impl PythonAlgorithm for $opts {
            fn names(py: Python<'_>) -> &'static Names {
                static NAMES: PyOnceLock<Names> = PyOnceLock::new();
                NAMES.get_or_init(py, || {
                    let options = <$opts>::default().to_dict();
                    let names = options.keys().map(|name| &*name.to_str().to_owned().leak());
                    names.map(|name| (name, PyString::intern(py, name).unbind())).collect()
                })
            }
        }
    )* };
}

algorithms! { AdafactorOpts MuonOpts NAdamOpts RAdamOpts RpropOpts ASGDOpts AdamaxOpts AdagradOpts RMSpropOpts AdadeltaOpts SGDOpts AdamOpts AdamWOpts }

/// The default of an option. PyTorch writes whole numbers without a point, and programs see that when they
/// print an optimizer.
fn default_object<'py>(py: Python<'py>, value: &IValue) -> PyResult<Object<'py>> {
    match value {
        IValue::Double(number) if number.fract() == 0.0 => (*number as i64).into_bound_py_any(py),
        value => to_object(py, value),
    }
}

fn constructor_default<'py, A: Algorithm>(
    py: Python<'py>,
    key: &str,
    value: &IValue,
) -> PyResult<Object<'py>> {
    if A::NAME == "Rprop" && key == "step_sizes" {
        let min = to_object(py, value.try_at(0).or_raise()?)?;
        let max = default_object(py, value.try_at(1).or_raise()?)?;
        return Ok(PyTuple::new(py, [min, max])?.into_any());
    }
    if matches!(
        (A::NAME, key),
        ("Adadelta", "lr") | ("ASGD", "t0") | ("Adafactor", "d" | "weight_decay")
    ) {
        to_object(py, value)
    } else {
        default_object(py, value)
    }
}

/// The signature of `__init__` with the defaults of Rust.
fn signature<A: Algorithm>() -> String {
    let mut text = "__init__(PyObject* params".to_owned();
    Python::attach(|py| {
        let options = A::default().to_dict();
        let mut args: Vec<_> = options.iter().enumerate().collect();
        args.sort_by_key(|(i, (k, _))| argument_index::<A>(k.to_str(), *i));
        for (i, (_, (name, value))) in args.into_iter().enumerate() {
            let is_hidden = A::NAME == "AdamW" && name.to_str() == DECOUPLED;
            if is_hidden {
                continue;
            }
            if i == match A::NAME {
                "NAdam" => 6,
                "Rprop" => 3,
                "Muon" => 8,
                "ASGD" => 9,
                "Adagrad" => 6,
                "RMSprop" => 10,
                _ => 5,
            } {
                text += ", *";
            }
            let default =
                constructor_default::<A>(py, name.to_str(), value).and_then(|value| value.repr());
            let default = default.expect("a default has a representation").to_string();
            // The arguments are separated by a comma and a space.
            text += &format!(", PyObject* {}={}", name.to_str(), default.replace(", ", ","));
        }
    });
    text + ")"
}

/// An option of a group as a value of Rust.
pub(super) fn option_value(name: &str, object: &Bound<'_, PyAny>) -> PyResult<IValue> {
    if object.is_none() {
        return Ok(IValue::None);
    }
    if is_tensor(object) {
        return Err(NotInTorch2rust::error(&format!("an optimizer with a tensor as `{name}`")));
    }
    if name == "adjust_lr_fn" {
        return Ok(IValue::from(object.extract::<String>()?));
    }
    if is_bool(object) {
        return Ok(IValue::Bool(object.extract()?));
    }
    if check_long(object)? {
        return Ok(IValue::Double(unpack_index(object)? as f64));
    }
    if check_double(object)? {
        return Ok(IValue::Double(unpack_double(object)?));
    }
    if object.is_instance_of::<PyTuple>() || object.is_instance_of::<PyList>() {
        let items = object.try_iter()?.map(|item| option_value(name, &item?));
        return Ok(IValue::Tuple(items.collect::<PyResult<_>>()?));
    }
    let message = format!("the option `{name}` cannot be a {}", type_name(object));
    Err(PyTypeError::new_err(message))
}

/// The options of a group, or the defaults of an optimizer.
fn read_options<A: PythonAlgorithm>(options: &Bound<'_, PyDict>) -> PyResult<A> {
    let py = options.py();
    let names = A::names(py);
    let mut dict = Dict::with_capacity(names.len());
    for (name, key) in names {
        // Muon unpacks its coefficients when the first gradient arrives.
        if *name == "ns_coefficients" && !options.contains("params")? {
            continue;
        }
        if let Some(value) = options.get_item(key)? {
            // The group keeps the original tensor. Re-read it on each step so that
            // in-place changes from a scheduler or the caller take effect.
            let value = if *name == "lr" && is_tensor(&value) {
                let enabled = |key: &str| -> PyResult<bool> {
                    options.get_item(key)?.map_or(Ok(false), |v| v.is_truthy())
                };
                if matches!(A::NAME, "Adam" | "AdamW")
                    && enabled("foreach")?
                    && !enabled("capturable")?
                {
                    let message =
                        "lr as a Tensor is not supported for capturable=False and foreach=True";
                    // Adam validates defaults in __init__, but mutable groups during step.
                    return Err(if options.contains("params")? {
                        PyRuntimeError::new_err(message)
                    } else {
                        PyValueError::new_err(message)
                    });
                }
                if value.call_method0("numel")?.extract::<usize>()? != 1 {
                    return Err(PyValueError::new_err("Tensor lr must be 1-element"));
                }
                IValue::Double(value.call_method0("item")?.extract()?)
            } else {
                option_value(name, &value)?
            };
            // An option that is on or off can be any object that is true or false.
            let is_flag = matches!(*name, "nesterov" | "maximize" | "amsgrad" | "centered");
            dict.insert(*name, if is_flag { IValue::Bool(is_true(&value)) } else { value });
        }
    }
    A::from_dict(&dict).or_raise()
}

fn is_true(value: &IValue) -> bool {
    match value {
        IValue::None => false,
        IValue::Bool(value) => *value,
        IValue::Double(value) => *value != 0.0,
        _ => true,
    }
}

/// `__init__`: the options that are given, and the defaults for the others.
fn init<'py, A: PythonAlgorithm>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let defaults = PyDict::new(py);
    for (i, (name, value)) in A::default().to_dict().iter().enumerate() {
        let is_hidden = A::NAME == "AdamW" && name.to_str() == DECOUPLED;
        let given =
            if is_hidden { None } else { r.object(argument_index::<A>(name.to_str(), i) + 1) };
        let value = given.map_or_else(
            || constructor_default::<A>(py, name.to_str(), value),
            |given| Ok(given.to_owned()),
        )?;
        defaults.set_item(name.to_str(), value)?;
    }
    let opts = read_options::<A>(&defaults)?;
    opts.check().or_raise()?;
    let slf = r.self_object();
    initialize(slf, &r.required(0)?, defaults.as_any())?;
    if matches!(A::NAME, "Adagrad" | "Muon") {
        let state = slf.getattr("state")?;
        for group in param_groups(slf)? {
            let group_opts = if A::NAME == "Muon" { opts } else { read_options::<A>(&group)? };
            for object in params_of(&group)? {
                let param = as_tensor(&object)
                    .ok_or_else(|| PyTypeError::new_err("expected a tensor"))?
                    .shallow_clone();
                let initial = without_gil(py, || group_opts.initial_state(&param, &opts))?;
                if let Some(initial) = initial {
                    write_state(state.get_item(&object)?.cast::<PyDict>()?, &initial)?;
                }
            }
        }
    }
    Ok(py.None().into_bound(py))
}

/// `step(closure=None)`.
fn step<'py, A: PythonAlgorithm>(
    slf: &Bound<'py, PyAny>,
    call: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let mut positional = call.positional();
    let mut closure = positional.next().map(|arg| arg.to_owned());
    if positional.next().is_some() {
        return Err(PyTypeError::new_err("step() takes at most one argument"));
    }
    for (name, value) in call.keywords() {
        if !name.eq("closure")? {
            return Err(PyTypeError::new_err(format!(
                "step() got an unexpected keyword argument '{name}'"
            )));
        }
        if closure.is_some() {
            return Err(PyTypeError::new_err("step() got multiple values for argument 'closure'"));
        }
        closure = Some(value.to_owned());
    }
    update::<A>(slf, closure)
}

fn update<'py, A: PythonAlgorithm>(
    slf: &Bound<'py, PyAny>,
    closure: Option<Bound<'py, PyAny>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let mut loss = py.None().into_bound(py);
    if let Some(closure) = closure.filter(|closure| !closure.is_none()) {
        let _guard = enable_grad();
        loss = closure.call0()?;
    }
    let state = slf.getattr(intern!(py, "state"))?;
    for group in param_groups(slf)? {
        update_group::<A>(slf, &group, &state)?;
    }
    Ok(loss)
}

/// Updates the parameters of a group. What the optimizer remembers for each is in the dictionary `state`.
fn update_group<A: PythonAlgorithm>(
    slf: &Bound<'_, PyAny>,
    group: &Bound<'_, PyDict>,
    state: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let py = group.py();
    let objects = params_of(group)?;
    let known = state.cast::<PyDict>()?;
    let (mut params, mut states, mut dicts) = (Vec::new(), Vec::new(), Vec::new());
    for object in objects {
        let Some(param) = as_tensor(&object).filter(|param| param.grad().is_some()) else {
            continue;
        };
        params.push(param.shallow_clone());
        let own = known.get_item(&object)?.map(|own| own.cast_into::<PyDict>()).transpose()?;
        let own = own.filter(|own| !own.is_empty());
        states.push(own.as_ref().map(|own| read_state::<A::State>(own)).transpose()?);
        dicts.push((object, own));
    }
    if params.is_empty() && !A::CHECK_EMPTY_GROUP {
        return Ok(());
    }
    let opts: A = read_options(group)?;
    let defaults = if A::NAME == "Adagrad" && states.iter().any(Option::is_none) {
        read_options::<A>(slf.getattr("defaults")?.cast::<PyDict>()?)?
    } else {
        opts
    };
    // PyTorch initializes buffers before checking the step mode. They remain visible on error.
    let (states, outcome) = without_gil(py, || {
        let _guard = no_grad();
        let outcome = update_params_with_defaults(&opts, &defaults, &params, &mut states);
        Ok((states, outcome))
    })?;
    // Later steps change the same tensors, so mostly there is nothing to write.
    for ((object, own), new) in dicts.into_iter().zip(states) {
        let Some(new) = new else { continue };
        let own = match own {
            Some(own) => own,
            None => state.get_item(&object)?.cast_into::<PyDict>()?,
        };
        write_state(&own, &new)?;
    }
    finish_step::<A>(outcome)
}

pub(super) fn finish_step<A: Algorithm>(outcome: torch2rust::Result<()>) -> PyResult<()> {
    // The reference divides Python numbers for RMS and the matrix aspect ratio.
    if matches!(A::NAME, "Adafactor" | "Muon")
        && outcome.as_ref().is_err_and(|e| e.message() == "division by zero")
    {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
    }
    outcome.or_raise()
}

fn read_state<S: ParamState>(values: &Bound<'_, PyDict>) -> PyResult<S> {
    let mut dict = Dict::with_capacity(values.len());
    for (name, value) in values.iter() {
        let value = match as_tensor(&value) {
            Some(tensor) => IValue::from(tensor.shallow_clone()),
            None if value.is_none() => IValue::None,
            // A file from an old version of PyTorch has the number of steps as a number.
            None if check_double(&value)? => IValue::Double(unpack_double(&value)?),
            None => continue,
        };
        dict.insert(name.extract::<String>()?, value);
    }
    S::from_own_dict(&dict).or_raise()
}

/// Notes the tensors that the dictionary does not have yet.
fn write_state(values: &Bound<'_, PyDict>, state: &impl ParamState) -> PyResult<()> {
    let py = values.py();
    for (name, value) in state.to_dict().iter() {
        let name = name.to_str();
        let known = values.get_item(name)?;
        match value {
            IValue::Tensor(tensor) => {
                let known = known.as_ref().and_then(as_tensor);
                if !known.is_some_and(|known| known.is_same(tensor)) {
                    values.set_item(name, wrap(py, tensor.shallow_clone())?)?;
                }
            }
            other if known.is_none() => values.set_item(name, to_object(py, other)?)?,
            _ => {}
        }
    }
    Ok(())
}

/// Older optimizer checkpoints store a number rather than a tensor.
fn restore_numeric_steps<A: Algorithm>(
    slf: &Bound<'_, PyAny>,
    group: &Bound<'_, PyDict>,
) -> PyResult<()> {
    let py = slf.py();
    let state = slf.getattr("state")?;
    let device_step = A::NAME == "ASGD" || super::optimizer::device_step(group)?;
    let fused = group.get_item("fused")?.map_or(Ok(false), |v| v.is_truthy())?;
    for param in params_of(group)? {
        let Some(entry) = state.cast::<PyDict>()?.get_item(&param)? else { continue };
        let values = entry.cast::<PyDict>()?;
        if values.is_empty() {
            continue;
        }
        let scalars: &[&str] = match A::NAME {
            "ASGD" => &["step", "eta", "mu"],
            "NAdam" => &["step", "mu_product"],
            _ => &["step"],
        };
        for &key in scalars {
            let old = entry.get_item(key)?;
            if is_tensor(&old) {
                continue;
            }
            let value = old.extract::<f64>()?;
            let device = as_tensor(&param)
                .ok_or_else(|| PyTypeError::new_err("expected an optimizer parameter tensor"))?
                .device();
            let step = without_gil(py, || {
                let count = if !fused
                    && torch2rust::get_default_dtype() == torch2rust::ScalarType::Double
                {
                    torch2rust::Tensor::try_from_slice(&[value], [])?
                } else {
                    torch2rust::Tensor::try_from_slice(&[value as f32], [])?
                };
                if device_step { count.try_to(device) } else { Ok(count) }
            })?;
            values.set_item(key, wrap(py, step)?)?;
        }
    }
    Ok(())
}

/// `__setstate__`: a group from an old file gets the options that it lacks.
fn set_algorithm_state<'py, A: PythonAlgorithm>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    set_state(slf, &r.required(0)?)?;
    for group in param_groups(slf)? {
        // Each __setstate__ backfills only the options added to older checkpoints.
        let keys: &[&str] = match A::NAME {
            "SGD" => &["nesterov", "maximize", "foreach", "differentiable", "fused"],
            "Adam" | "AdamW" => &[
                "amsgrad",
                "maximize",
                "foreach",
                "capturable",
                "differentiable",
                DECOUPLED,
                "fused",
            ],
            "Adagrad" => &["foreach", "maximize", "differentiable", "fused"],
            "Adafactor" => &["foreach"],
            "RMSprop" => {
                &["momentum", "centered", "foreach", "maximize", "differentiable", "capturable"]
            }
            "NAdam" => &["maximize", "foreach", "capturable", "differentiable", DECOUPLED],
            "RAdam" => &["foreach", "maximize", "differentiable", DECOUPLED, "capturable"],
            "Adadelta" | "Adamax" | "ASGD" | "Rprop" => {
                &["foreach", "maximize", "differentiable", "capturable"]
            }
            _ => &[],
        };
        let defaults = A::default().to_dict();
        for &key in keys {
            if !group.contains(key)? {
                if A::NAME == "SGD" && key == "fused" {
                    group.set_item(key, false)?;
                } else {
                    group.set_item(key, default_object(py, defaults.try_at(key).or_raise()?)?)?;
                }
            }
        }
        if A::NAME == "AdamW" {
            group.set_item(DECOUPLED, true)?;
        }
        if matches!(
            A::NAME,
            "Adam"
                | "AdamW"
                | "Adafactor"
                | "Adagrad"
                | "RMSprop"
                | "Adadelta"
                | "Adamax"
                | "ASGD"
                | "Rprop"
                | "NAdam"
                | "RAdam"
        ) {
            restore_numeric_steps::<A>(slf, &group)?;
        }
    }
    Ok(py.None().into_bound(py))
}

macro_rules! methods {
    ($opts:ty) => {
        vec![
            binding!(Class, c"__init__", signature::<$opts>, init::<$opts>, ""),
            binding!(
                Class, c"__setstate__", ["__setstate__(PyObject* state)"],
                set_algorithm_state::<$opts>
            ),
            binding!(
                Class, c"step", ["step(PyObject* closure=None)"], any step::<$opts>,
                "Updates every parameter that has a gradient.\n\n`closure` computes the loss and its \
                 gradients again and returns the loss, which is then the result."
            ),
        ]
    };
}

fn add_class<'py>(
    module: &Bound<'py, PyModule>,
    name: &str,
    file: &str,
    doc: &str,
    base: &Bound<'py, PyType>,
    methods: Vec<&'static Binding>,
) -> PyResult<Bound<'py, PyType>> {
    let file = if file.is_empty() {
        "torch2rust.optim".to_owned()
    } else {
        format!("torch2rust.optim.{file}")
    };
    let class = NewClass { name, module: &file, doc, base: Some(base), methods };
    let class = class.make(module.py())?;
    module.add(name, &class)?;
    Ok(class)
}

pub fn init_classes(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    add_class(
        module,
        "Adafactor",
        "",
        "Adafactor optimizer.",
        OPTIMIZER.get(py),
        methods!(AdafactorOpts),
    )?;
    add_class(module, "Muon", "", "Muon optimizer.", OPTIMIZER.get(py), methods!(MuonOpts))?;
    add_class(
        module,
        "Adadelta",
        "adadelta",
        "Adadelta optimizer.",
        OPTIMIZER.get(py),
        methods!(AdadeltaOpts),
    )?;
    add_class(module, "Adagrad", "adagrad", "Adagrad optimizer.", OPTIMIZER.get(py), {
        let mut methods = methods!(AdagradOpts);
        methods.push(binding!(
            Class,
            c"share_memory",
            ["share_memory()"],
            crate::optim::functional::adaptive::share_memory
        ));
        methods
    })?;
    add_class(
        module,
        "RMSprop",
        "rmsprop",
        "RMSprop optimizer.",
        OPTIMIZER.get(py),
        methods!(RMSpropOpts),
    )?;
    add_class(
        module,
        "Adamax",
        "adamax",
        "Adamax optimizer.",
        OPTIMIZER.get(py),
        methods!(AdamaxOpts),
    )?;
    add_class(module, "ASGD", "asgd", "ASGD optimizer.", OPTIMIZER.get(py), methods!(ASGDOpts))?;
    add_class(
        module,
        "Rprop",
        "rprop",
        "Rprop optimizer.",
        OPTIMIZER.get(py),
        methods!(RpropOpts),
    )?;
    add_class(
        module,
        "NAdam",
        "nadam",
        "NAdam optimizer.",
        OPTIMIZER.get(py),
        methods!(NAdamOpts),
    )?;
    add_class(
        module,
        "RAdam",
        "radam",
        "RAdam optimizer.",
        OPTIMIZER.get(py),
        methods!(RAdamOpts),
    )?;
    let doc = "Stochastic gradient descent, if wanted with momentum.\n\nEvery step subtracts `lr` times the \
               gradient. `weight_decay` adds that part of the parameter to its gradient before. `foreach` and \
               `fused` change nothing, because the fastest way is always taken.\n";
    add_class(module, "SGD", "sgd", doc, OPTIMIZER.get(py), methods!(SGDOpts))?;
    let doc = "Adam (Kingma and Ba, 2014).\n\n`betas` says how long the means of the gradient and of its square \
               remember. `weight_decay` adds that part of the parameter to its gradient; `AdamW` does it in \
               another way, which mostly works better. `foreach` and `fused` change nothing, because the \
               fastest way is always taken.\n";
    let adam = add_class(module, "Adam", "adam", doc, OPTIMIZER.get(py), methods!(AdamOpts))?;
    let doc = "Adam whose weight decay shrinks the parameters themselves (Loshchilov and Hutter, 2017). See \
               `Adam` for the options.\n";
    add_class(module, "AdamW", "adamw", doc, &adam, methods!(AdamWOpts))?;
    Ok(())
}
