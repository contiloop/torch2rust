// SPDX-License-Identifier: BSD-3-Clause

//! The global hook dictionaries of torch.nn.modules.module and torch.optim.optimizer.

use super::hooks::new_handle;
use crate::binding::Object;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyDict;

static GLOBAL: PyOnceLock<Py<PyDict>> = PyOnceLock::new();

pub fn hooks<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
    let state = GLOBAL.get_or_init(py, || PyDict::new(py).unbind()).bind(py);
    if let Some(value) = state.get_item(name)? {
        return Ok(value.cast_into()?);
    }
    let hooks = py.import("collections")?.call_method0("OrderedDict")?.cast_into::<PyDict>()?;
    state.set_item(name, &hooks)?;
    Ok(hooks)
}

pub fn active(py: Python<'_>, name: &str) -> PyResult<bool> {
    let Some(global) = GLOBAL.get(py) else { return Ok(false) };
    Ok(global.bind(py).get_item(name)?.is_some_and(|dict| dict.is_truthy().unwrap_or(false)))
}

pub fn values<'py>(py: Python<'py>, name: &str) -> PyResult<Vec<Object<'py>>> {
    if !active(py, name)? {
        return Ok(Vec::new());
    }
    hooks(py, name)?.call_method0("values")?.try_iter()?.collect()
}

pub fn replace<'py>(
    kind: &str,
    module: &Bound<'py, PyAny>,
    name: &Bound<'py, PyAny>,
    mut value: Object<'py>,
) -> PyResult<Object<'py>> {
    for hook in values(module.py(), kind)? {
        let replacement = hook.call1((module, name, &value))?;
        if !replacement.is_none() {
            value = replacement;
        }
    }
    Ok(value)
}

fn add<'py>(name: &str, hook: &Bound<'py, PyAny>, marks: &[(&str, bool)]) -> PyResult<Object<'py>> {
    let dict = hooks(hook.py(), name)?;
    let extra = marks
        .iter()
        .map(|(key, _)| Ok(hooks(hook.py(), key)?.into_any()))
        .collect::<PyResult<Vec<_>>>()?;
    let (handle, id) = new_handle(&dict, &extra)?;
    dict.as_any().set_item(id, hook)?;
    for (dict, (_, mark)) in extra.iter().zip(marks) {
        if *mark {
            dict.set_item(id, true)?;
        }
    }
    Ok(handle)
}

#[pyfunction(signature=(hook,*,with_kwargs=false,always_call=false))]
fn register_module_forward_hook<'py>(
    hook: &Bound<'py, PyAny>,
    with_kwargs: bool,
    always_call: bool,
) -> PyResult<Object<'py>> {
    add(
        "_forward_hooks",
        hook,
        &[
            ("_forward_hooks_with_kwargs", with_kwargs),
            ("_forward_hooks_always_called", always_call),
        ],
    )
}

macro_rules! registrations{
    ($init:ident, $($function:ident => $key:literal),*)=>{
        $(
            #[pyfunction]
            fn $function<'py>(hook:&Bound<'py,PyAny>)->PyResult<Object<'py>>{add($key,hook,&[])}
        )*
        pub fn $init(m:&Bound<'_,PyModule>)->PyResult<()>{
            $(m.add_function(wrap_pyfunction!($function,m)?)?;)*
            Ok(())
        }
    }
}
registrations!(modules,
    register_module_forward_pre_hook=>"_forward_pre_hooks",
    register_module_full_backward_pre_hook=>"_backward_pre_hooks",
    register_module_backward_hook=>"_legacy_backward_hooks",
    register_module_full_backward_hook=>"_backward_hooks",
    register_module_buffer_registration_hook=>"_buffer_registration_hooks",
    register_module_module_registration_hook=>"_module_registration_hooks",
    register_module_parameter_registration_hook=>"_parameter_registration_hooks"
);
registrations!(optimizers,
    register_optimizer_step_pre_hook=>"_optimizer_step_pre_hooks",
    register_optimizer_step_post_hook=>"_optimizer_step_post_hooks"
);
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    modules(m)?;
    m.add_function(wrap_pyfunction!(register_module_forward_hook, m)?)
}
