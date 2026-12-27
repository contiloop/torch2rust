// SPDX-License-Identifier: BSD-3-Clause

//! `torch.optim.Optimizer`, from which programs make their own optimizers.
//!
//! `param_groups` is a list of dictionaries and `state` a dictionary with the parameters as keys. Both
//! have the objects themselves, and programs change them between two steps. So they are the state, and
//! nothing else notes it.

use crate::binding::{Binding, Object, binding};
use crate::class::{KnownClass, NewClass};
use crate::exceptions::without_gil;
use crate::nn::hooks::new_handle;
use crate::nn::module::{dict_of, zero_gradients};
use crate::python_variable::{as_tensor, is_tensor, tensor_of};
use crate::settings::typename;
use crate::utils::python_arg_parser::{CallArguments, PythonArgs};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyList, PyMapping, PySet, PyString, PyTuple, PyType};
use pyo3::{IntoPyObjectExt, intern};
use std::collections::HashSet;

pub static OPTIMIZER: KnownClass = KnownClass::new();

const HOOKS: [&str; 6] = [
    "_optimizer_step_pre_hooks",
    "_optimizer_step_post_hooks",
    "_optimizer_state_dict_pre_hooks",
    "_optimizer_state_dict_post_hooks",
    "_optimizer_load_state_dict_pre_hooks",
    "_optimizer_load_state_dict_post_hooks",
];

type Unit = PyResult<()>;

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

/// The value of an option that a program has to give for each group (`torch.optim.optimizer.required`).
#[pyclass(name = "_RequiredParameter", module = "torch2rust.optim.optimizer", frozen)]
struct Required;

#[pymethods]
impl Required {
    fn __repr__(&self) -> &'static str {
        "<required parameter>"
    }
}

fn required(py: Python<'_>) -> PyResult<&Bound<'_, Required>> {
    static REQUIRED: PyOnceLock<Py<Required>> = PyOnceLock::new();
    Ok(REQUIRED.get_or_try_init(py, || Py::new(py, Required))?.bind(py))
}

/// `defaultdict(dict)`
fn new_state(py: Python<'_>) -> PyResult<Object<'_>> {
    py.import("collections")?.getattr("defaultdict")?.call1((py.get_type::<PyDict>(),))
}

fn new_hooks(dict: &Bound<'_, PyDict>) -> Unit {
    let ordered_dict = dict.py().import("collections")?.getattr("OrderedDict")?;
    for name in HOOKS {
        if !dict.contains(name)? {
            dict.set_item(name, ordered_dict.call0()?)?;
        }
    }
    Ok(())
}

pub fn param_groups<'py>(slf: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let groups = slf.getattr(intern!(slf.py(), "param_groups"))?;
    groups.try_iter()?.map(|group| Ok(group?.cast_into::<PyDict>()?)).collect()
}

/// The parameters of a group.
pub fn params_of<'py>(group: &Bound<'py, PyDict>) -> PyResult<Vec<Object<'py>>> {
    group.as_any().get_item(intern!(group.py(), "params"))?.try_iter()?.collect()
}

/// `Optimizer.__init__`.
fn init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    initialize(r.self_object(), &r.required(0)?, &r.required(1)?)?;
    none(r.py())
}

pub fn initialize<'py>(
    slf: &Bound<'py, PyAny>,
    params: &Bound<'py, PyAny>,
    defaults: &Bound<'py, PyAny>,
) -> Unit {
    let py = slf.py();
    slf.setattr("defaults", defaults)?;
    new_hooks(&dict_of(slf)?)?;
    patch_step(slf)?;
    if is_tensor(params) {
        return Err(PyTypeError::new_err(format!(
            "params argument given to the optimizer should be an iterable of Tensors or dicts, but got {}",
            typename(params)?
        )));
    }
    slf.setattr("state", new_state(py)?)?;
    slf.setattr("param_groups", PyList::empty(py))?;
    let mut groups = params.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    let Some(first) = groups.first() else {
        return Err(PyValueError::new_err("optimizer got an empty parameter list"));
    };
    if !first.is_instance_of::<PyDict>() {
        let group = PyDict::new(py);
        group.set_item("params", PyList::new(py, groups)?)?;
        groups = vec![group.into_any()];
    }
    for group in groups {
        slf.call_method1("add_param_group", (group,))?;
    }
    Ok(())
}

/// `Optimizer.add_param_group`.
fn add_param_group<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf, given) = (r.py(), r.self_object(), r.required(0)?);
    let Ok(group) = given.clone().cast_into::<PyDict>() else {
        let message = format!("param_group must be a dict, but got {}", given.get_type());
        return Err(PyTypeError::new_err(message));
    };
    let params = given.get_item("params")?;
    if params.is_instance_of::<PySet>() {
        return Err(PyTypeError::new_err(
            "optimizer parameters need to be organized in ordered collections, but the ordering of tensors \
             in sets will change between runs. Please use a list instead.",
        ));
    }
    let items = if is_tensor(&params) {
        vec![params]
    } else {
        params.try_iter()?.collect::<PyResult<Vec<_>>>()?
    };
    let (mut params, mut names) = (Vec::new(), Vec::new());
    for item in items {
        match item.cast::<PyTuple>() {
            Ok(pair) => {
                names.push(pair.get_item(0)?);
                params.push(pair.get_item(1)?);
            }
            Err(_) => params.push(item),
        }
    }
    if !names.is_empty() {
        if names.len() != params.len() {
            return Err(PyValueError::new_err(
                "all optimizer params should be with/without names. Some param names are missing",
            ));
        }
        group.set_item("param_names", names)?;
    }
    let defaults = slf.getattr("defaults")?;
    let is_differentiable = defaults.call_method1("get", ("differentiable",))?.is_truthy()?;
    for param in &params {
        let Some(tensor) = as_tensor(param) else {
            return Err(PyTypeError::new_err(format!(
                "optimizer can only optimize Tensors, but one of the params is {}",
                typename(param)?
            )));
        };
        let is_wrong = || Ok(!tensor.is_leaf() && !tensor.retains_grad());
        if !is_differentiable && without_gil(py, is_wrong)? {
            return Err(PyValueError::new_err("can't optimize a non-leaf Tensor"));
        }
    }
    group.set_item("params", PyList::new(py, &params)?)?;
    for item in defaults.call_method0("items")?.try_iter()? {
        let (name, default): (Object<'py>, Object<'py>) = item?.extract()?;
        if group.contains(&name)? {
            continue;
        }
        if default.is(required(py)?) {
            return Err(PyValueError::new_err(format!(
                "parameter group didn't specify a value of required optimization parameter {name}"
            )));
        }
        group.set_item(name, default)?;
    }
    let own: HashSet<usize> = params.iter().map(|param| param.as_ptr() as usize).collect();
    if own.len() != params.len() {
        without_gil(py, || {
            torch2rust_optim::optimizer::warn_duplicate();
            Ok(())
        })?;
    }
    let has_names = group.contains("param_names")?;
    for other in param_groups(slf)? {
        if has_names != other.contains("param_names")? {
            let text = if has_names { "with names" } else { "without names" };
            return Err(PyValueError::new_err(format!(
                "all optimizer param groups should be with/without names. cannot add param group {text} to \
                 the optimizer"
            )));
        }
        if params_of(&other)?.iter().any(|param| own.contains(&(param.as_ptr() as usize))) {
            return Err(PyValueError::new_err(
                "some parameters appear in more than one parameter group",
            ));
        }
    }
    slf.getattr("param_groups")?.call_method1("append", (group,))
}

// Steps.

/// Descriptor shared by native and user-defined optimizer steps.
#[pyclass(module = "torch2rust.optim.optimizer", frozen, dict)]
struct HookedStep {
    step: Py<PyAny>,
}

#[pymethods]
impl HookedStep {
    fn __get__<'py>(
        slf: &Bound<'py, Self>,
        object: Option<&Bound<'py, PyAny>>,
        _class: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Object<'py>> {
        let Some(object) = object else { return Ok(slf.clone().into_any()) };
        slf.py().import("types")?.getattr("MethodType")?.call1((slf, object))
    }

    #[pyo3(signature = (slf_, *args, **kwargs))]
    fn __call__<'py>(
        &self,
        slf_: &Bound<'py, PyAny>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Object<'py>> {
        let py = slf_.py();
        let kwargs = kwargs.cloned().unwrap_or_else(|| PyDict::new(py));
        with_hooks(slf_, args.clone(), kwargs, |args, kwargs| {
            self.step.bind(py).call(args, Some(kwargs))
        })
    }
}

#[pyfunction]
fn profile_hook_step<'py>(func: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let py = func.py();
    let wrapper = Bound::new(py, HookedStep { step: func.clone().unbind() })?;
    py.import("functools")?.call_method1("update_wrapper", (&wrapper, func))
}

fn patch_step(slf: &Bound<'_, PyAny>) -> Unit {
    let py = slf.py();
    let class = slf.get_type();
    let name = class.name()?;
    slf.setattr("_zero_grad_profile_name", format!("Optimizer.zero_grad#{name}.zero_grad"))?;
    let step = class.getattr(intern!(py, "step"))?;
    if step.getattr_opt("hooked")?.is_some_and(|mark| mark.is_truthy().unwrap_or(false)) {
        return Ok(());
    }
    let wrapper = slf.call_method1("profile_hook_step", (&step,))?;
    wrapper.setattr("hooked", true)?;
    class.setattr("step", wrapper)
}

fn optimizer_step_code<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    none(r.py())
}

/// Runs a step with the hooks before and after it. The first argument is the optimizer.
pub fn with_hooks<'py>(
    slf: &Bound<'py, PyAny>,
    args: Bound<'py, PyTuple>,
    mut kwargs: Bound<'py, PyDict>,
    step: impl FnOnce(&Bound<'py, PyTuple>, &Bound<'py, PyDict>) -> PyResult<Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let mut all = PyTuple::new(py, [slf.clone()])?.add(args)?.cast_into::<PyTuple>()?;
    let before = "_optimizer_step_pre_hooks";
    for hook in
        crate::nn::global_hooks::values(py, before)?.into_iter().chain(hooks_of(slf, before)?)
    {
        let changed = hook.call1((slf, &all, &kwargs))?;
        if changed.is_none() {
            continue;
        }
        let Ok(changed) = changed.extract::<(Bound<'py, PyTuple>, Bound<'py, PyDict>)>() else {
            return Err(PyRuntimeError::new_err(format!(
                "a hook before a step must return None or a tuple of (new_args, new_kwargs), but got \
                 {changed}."
            )));
        };
        (all, kwargs) = changed;
    }
    let result = step(&all, &kwargs)?;
    slf.call_method0("_optimizer_step_code")?;
    let after = "_optimizer_step_post_hooks";
    for hook in hooks_of(slf, after)?.into_iter().chain(crate::nn::global_hooks::values(py, after)?)
    {
        hook.call1((slf, &all, &kwargs))?;
    }
    Ok(result)
}

pub fn hooks_of<'py>(slf: &Bound<'py, PyAny>, name: &str) -> PyResult<Vec<Object<'py>>> {
    // An optimizer that a program has made without `Optimizer.__init__` has none.
    match dict_of(slf)?.get_item(name)? {
        Some(hooks) if hooks.is_truthy()? => hooks.call_method0("values")?.try_iter()?.collect(),
        _ => Ok(Vec::new()),
    }
}

fn step<'py>(_: &Bound<'py, PyAny>, _: CallArguments<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyNotImplementedError::new_err(()))
}

fn zero_grad<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    for group in param_groups(r.self_object())? {
        zero_gradients(r.py(), params_of(&group)?, r.truth(0)?)?;
    }
    none(r.py())
}

/// Registers a hook in the dictionary with this name.
fn register<'py>(r: &PythonArgs<'_, 'py>, name: &str, has_prepend: bool) -> PyResult<Object<'py>> {
    let hooks = r.self_object().getattr(name)?;
    let (handle, id) = new_handle(&hooks, &[])?;
    hooks.set_item(id, r.required(0)?)?;
    if has_prepend && r.truth(1)? {
        let options = PyDict::new(r.py());
        options.set_item("last", false)?;
        hooks.call_method("move_to_end", (id,), Some(&options))?;
    }
    Ok(handle)
}

macro_rules! registrations {
    ($($name:ident: $dict:literal, $has_prepend:literal;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            register(r, $dict, $has_prepend)
        }
    )* };
}

registrations! {
    register_step_pre_hook: "_optimizer_step_pre_hooks", false;
    register_step_post_hook: "_optimizer_step_post_hooks", false;
    register_state_dict_pre_hook: "_optimizer_state_dict_pre_hooks", true;
    register_state_dict_post_hook: "_optimizer_state_dict_post_hooks", true;
    register_load_state_dict_pre_hook: "_optimizer_load_state_dict_pre_hooks", true;
    register_load_state_dict_post_hook: "_optimizer_load_state_dict_post_hooks", true;
}

// Saving and loading.

/// `Optimizer.state_dict`: the parameters become numbers, which count those of all groups.
fn state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    for hook in hooks_of(slf, "_optimizer_state_dict_pre_hooks")? {
        hook.call1((slf,))?;
    }
    let mut numbers = std::collections::HashMap::new();
    let packed_groups = PyList::empty(py);
    let mut next = 0usize;
    for group in param_groups(slf)? {
        let packed = PyDict::new(py);
        for (name, value) in group.iter() {
            if !name.eq("params")? {
                packed.set_item(name, value)?;
            }
        }
        let params = params_of(&group)?;
        let mut own = Vec::new();
        for (i, param) in params.iter().enumerate() {
            own.push(*numbers.entry(param.as_ptr() as usize).or_insert(next + i));
        }
        next += params.len();
        packed.set_item("params", own)?;
        packed_groups.append(packed)?;
    }
    let packed_state = PyDict::new(py);
    for item in slf.getattr("state")?.call_method0("items")?.try_iter()? {
        let (key, value): (Object<'py>, Object<'py>) = item?.extract()?;
        let number = numbers.get(&(key.as_ptr() as usize)).filter(|_| is_tensor(&key));
        match number {
            Some(number) => packed_state.set_item(number, value)?,
            None if is_tensor(&key) => {
                return Err(pyo3::exceptions::PyKeyError::new_err(key.as_ptr() as usize));
            }
            None => packed_state.set_item(key, value)?,
        }
    }
    let state_dict = PyDict::new(py);
    state_dict.set_item("state", packed_state)?;
    state_dict.set_item("param_groups", packed_groups)?;
    let mut state_dict = state_dict.into_any();
    for hook in hooks_of(slf, "_optimizer_state_dict_post_hooks")? {
        let changed = hook.call1((slf, &state_dict))?;
        if !changed.is_none() {
            state_dict = changed;
        }
    }
    Ok(state_dict)
}

pub(super) fn device_step(group: &Bound<'_, PyDict>) -> PyResult<bool> {
    let enabled = |key| group.get_item(key)?.map_or(Ok(false), |v| v.is_truthy());
    Ok(enabled("fused")? || enabled("capturable")?)
}

/// Follow the saved group's step policy before load hooks see the state.
fn cast<'py>(
    param: &Bound<'py, PyAny>,
    value: &Bound<'py, PyAny>,
    key: Option<&Bound<'py, PyAny>>,
    move_step: bool,
) -> PyResult<Object<'py>> {
    let py = value.py();
    if is_tensor(value) {
        let is_step = key.is_some_and(|key| key.eq("step").unwrap_or(false));
        if is_step && !move_step {
            return Ok(value.clone());
        }
        let options = PyDict::new(py);
        options.set_item("device", param.getattr("device")?)?;
        if is_step {
            options
                .set_item("dtype", crate::dtype::wrap_dtype(py, torch2rust::ScalarType::Float)?)?;
        } else if tensor_of(param).is_floating_point() {
            options.set_item("dtype", param.getattr("dtype")?)?;
        }
        return value.call_method("to", (), Some(&options));
    }
    if let Ok(dict) = value.cast::<PyDict>() {
        let result = PyDict::new(py);
        for (key, value) in dict.iter() {
            result.set_item(&key, cast(param, &value, Some(&key), move_step)?)?;
        }
        return Ok(result.into_any());
    }
    // The original makes a text of a generator from a text here.
    if value.is_instance_of::<PyString>() {
        return Ok(value.clone());
    }
    let Ok(items) = value.try_iter() else { return Ok(value.clone()) };
    let items =
        items.map(|item| cast(param, &item?, None, move_step)).collect::<PyResult<Vec<_>>>()?;
    value.get_type().call1((PyList::new(py, items)?,))
}

/// `Optimizer.load_state_dict`.
fn load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, slf) = (r.py(), r.self_object());
    let mut state_dict = r.required(0)?.call_method0("copy")?;
    for hook in hooks_of(slf, "_optimizer_load_state_dict_pre_hooks")? {
        let changed = hook.call1((slf, &state_dict))?;
        if !changed.is_none() {
            state_dict = changed;
        }
    }
    let groups = param_groups(slf)?;
    let saved = state_dict.get_item("param_groups")?;
    let saved = py.import("copy")?.call_method1("deepcopy", (saved,))?;
    let saved = saved.try_iter()?.map(|group| Ok(group?.cast_into::<PyDict>()?));
    let saved = saved.collect::<PyResult<Vec<Bound<'py, PyDict>>>>()?;
    if groups.len() != saved.len() {
        return Err(PyValueError::new_err(
            "loaded state dict has a different number of parameter groups",
        ));
    }
    // From the keys of the file to the parameters.
    let params = PyDict::new(py);
    for (group, saved) in groups.iter().zip(&saved) {
        let (own, keys) = (params_of(group)?, params_of(saved)?);
        if own.len() != keys.len() {
            return Err(PyValueError::new_err(
                "loaded state dict contains a parameter group that doesn't match the size of optimizer's \
                 group",
            ));
        }
        let move_step = device_step(saved)?;
        for (key, param) in keys.into_iter().zip(own) {
            params.set_item(key, (param, move_step))?;
        }
    }
    let state = new_state(py)?;
    for item in state_dict.get_item("state")?.call_method0("items")?.try_iter()? {
        let (key, value): (Object<'py>, Object<'py>) = item?.extract()?;
        match params.get_item(&key)? {
            Some(entry) => {
                let (param, move_step): (Object<'py>, bool) = entry.extract()?;
                state.set_item(&param, cast(&param, &value, None, move_step)?)?;
            }
            None => state.set_item(key, value)?,
        }
    }
    for (group, saved) in groups.iter().zip(&saved) {
        saved.set_item("params", group.as_any().get_item("params")?)?;
        if let Some(names) = group.get_item("param_names")?
            && !saved.contains("param_names")?
        {
            saved.set_item("param_names", names)?;
        }
    }
    let new = PyDict::new(py);
    new.set_item("state", state)?;
    new.set_item("param_groups", PyList::new(py, saved)?)?;
    slf.call_method1("__setstate__", (new,))?;
    for hook in hooks_of(slf, "_optimizer_load_state_dict_post_hooks")? {
        hook.call1((slf,))?;
    }
    none(py)
}

fn get_state<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let state = PyDict::new(r.py());
    for name in ["defaults", "state", "param_groups"] {
        state.set_item(name, r.self_object().getattr(name)?)?;
    }
    Ok(state.into_any())
}

pub fn set_state<'py>(slf: &Bound<'py, PyAny>, state: &Bound<'py, PyAny>) -> Unit {
    let dict = dict_of(slf)?;
    dict.update(state.cast::<PyMapping>()?)?;
    new_hooks(&dict)?;
    patch_step(slf)?;
    slf.getattr("defaults")?.call_method1("setdefault", ("differentiable", false)).map(drop)
}

fn set_state_method<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    set_state(r.self_object(), &r.required(0)?)?;
    none(r.py())
}

fn repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let mut text = format!("{} (", slf.get_type().name()?);
    for (i, group) in param_groups(slf)?.iter().enumerate() {
        text += &format!("\nParameter Group {i}\n");
        let names = group.keys();
        names.sort()?;
        for name in names.iter().filter(|name| !name.eq("params").unwrap_or(false)) {
            text += &format!("    {name}: {}\n", group.as_any().get_item(&name)?);
        }
    }
    (text + ")").into_bound_py_any(r.py())
}

fn bindings() -> Vec<&'static Binding> {
    vec![
        binding!(Class, c"__init__", ["__init__(PyObject* params, PyObject* defaults)"], init),
        binding!(Class, c"_optimizer_step_code", ["_optimizer_step_code()"], optimizer_step_code),
        binding!(Class, c"__repr__", ["__repr__()"], repr),
        binding!(Class, c"__getstate__", ["__getstate__()"], get_state),
        binding!(Class, c"__setstate__", ["__setstate__(PyObject* state)"], set_state_method),
        binding!(
            Class,
            c"add_param_group",
            ["add_param_group(PyObject* param_group)"],
            add_param_group,
            "Adds a dictionary with the entry `params` and the options for them. Options that it lacks get \
             the defaults. It helps to train layers that were frozen before."
        ),
        binding!(
            Class, c"step", ["step(PyObject* closure=None)"], any step,
            "Updates the parameters. Every subclass has its own.\n\n`closure` computes the loss and its \
             gradients again and returns the loss, which is then the result."
        ),
        binding!(
            Class,
            c"zero_grad",
            ["zero_grad(PyObject* set_to_none=True)"],
            zero_grad,
            "Removes the gradients of all parameters, or sets them to zero."
        ),
        binding!(
            Class,
            c"state_dict",
            ["state_dict()"],
            state_dict,
            "The state and the options, with numbers in the place of the parameters."
        ),
        binding!(
            Class,
            c"load_state_dict",
            ["load_state_dict(PyObject* state_dict)"],
            load_state_dict,
            "Continues with the state and the options of a `state_dict`. Load the parameters of the model \
             as well."
        ),
        binding!(
            Class,
            c"register_step_pre_hook",
            ["register_step_pre_hook(PyObject* hook)"],
            register_step_pre_hook,
            "Calls `hook(optimizer, args, kwargs)` before each step."
        ),
        binding!(
            Class,
            c"register_step_post_hook",
            ["register_step_post_hook(PyObject* hook)"],
            register_step_post_hook,
            "Calls `hook(optimizer, args, kwargs)` after each step."
        ),
        binding!(
            Class,
            c"register_state_dict_pre_hook",
            ["register_state_dict_pre_hook(PyObject* hook, PyObject* prepend=False)"],
            register_state_dict_pre_hook,
            "Calls `hook(optimizer)` before `state_dict`."
        ),
        binding!(
            Class,
            c"register_state_dict_post_hook",
            ["register_state_dict_post_hook(PyObject* hook, PyObject* prepend=False)"],
            register_state_dict_post_hook,
            "Calls `hook(optimizer, state_dict)` after `state_dict`."
        ),
        binding!(
            Class,
            c"register_load_state_dict_pre_hook",
            ["register_load_state_dict_pre_hook(PyObject* hook, PyObject* prepend=False)"],
            register_load_state_dict_pre_hook,
            "Calls `hook(optimizer, state_dict)` before `load_state_dict`."
        ),
        binding!(
            Class,
            c"register_load_state_dict_post_hook",
            ["register_load_state_dict_post_hook(PyObject* hook, PyObject* prepend=False)"],
            register_load_state_dict_post_hook,
            "Calls `hook(optimizer)` after `load_state_dict`."
        ),
    ]
}

pub fn init_class(module: &Bound<'_, PyModule>) -> Unit {
    let py = module.py();
    let doc = "The base class of all optimizers.\n\n`params` has the parameters, or dictionaries with the entry \
               `params` and options of their own. `defaults` has the options for the others. A subclass \
               defines `step`, which finds the parameters in `self.param_groups` and keeps what it needs for \
               each in `self.state`.\n";
    let class = NewClass {
        name: "Optimizer",
        module: "torch2rust.optim.optimizer",
        doc,
        base: None,
        methods: bindings(),
    };
    let class: Bound<'_, PyType> = class.make(py)?;
    let profile = wrap_pyfunction!(profile_hook_step, module)?;
    class.setattr(
        "profile_hook_step",
        py.import("builtins")?.call_method1("staticmethod", (profile,))?,
    )?;
    OPTIMIZER.set(&class);
    crate::missing::add_missing_members(&class, "torch.optim.Optimizer")?;
    module.add("Optimizer", class)?;
    module.add("required", required(py)?)
}
