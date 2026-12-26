// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/python_function.cpp (missing: compiled autograd, vmap, tracing)
//   partial torch/csrc/autograd/python_function.h (missing: compiled autograd, tracing)
//   partial torch/autograd/function.py (missing: NestedIOFunction, InplaceFunction, vmap, FunctionMeta)

use crate::binding::Object;
use crate::class::NewClass;
use crate::exceptions::{call_python, from_python, without_gil};
use crate::python_variable::{as_tensor, wrap};
use crate::utils::wrap_outputs::IntoObject;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::sync::Arc;
use torch2rust::{Result, Tensor};
use torch2rust_autograd::{
    VariableList,
    custom_function::{Function, FunctionCtx, try_apply},
};

#[pyclass(
    name = "FunctionCtx",
    module = "torch2rust.autograd.function",
    dict,
    weakref,
    subclass,
    frozen
)]
struct Context;
#[pymethods]
impl Context {
    #[new]
    fn new() -> Self {
        Self
    }
    #[pyo3(signature=(*tensors))]
    fn save_for_backward(slf: &Bound<'_, Self>, tensors: &Bound<'_, PyTuple>) -> PyResult<()> {
        slf.setattr("to_save", tensors)
    }
    #[pyo3(signature=(*tensors))]
    fn save_for_forward(slf: &Bound<'_, Self>, tensors: &Bound<'_, PyTuple>) -> PyResult<()> {
        slf.setattr("saved_for_forward", tensors)
    }
    #[pyo3(signature=(*inputs))]
    fn mark_dirty(slf: &Bound<'_, Self>, inputs: &Bound<'_, PyTuple>) -> PyResult<()> {
        slf.setattr("dirty_tensors", inputs)
    }
    #[pyo3(signature=(*outputs))]
    fn mark_non_differentiable(
        slf: &Bound<'_, Self>,
        outputs: &Bound<'_, PyTuple>,
    ) -> PyResult<()> {
        slf.setattr("non_differentiable", outputs)
    }
    fn set_materialize_grads(slf: &Bound<'_, Self>, value: bool) -> PyResult<()> {
        slf.setattr("materialize_grads", value)
    }
    #[getter]
    fn saved_tensors<'py>(slf: &Bound<'py, Self>) -> PyResult<Object<'py>> {
        slf.getattr("_local")?
            .getattr("saved")
            .map_err(|_| PyRuntimeError::new_err("Saved tensors have already been freed"))
    }
}

fn as_list<'py>(value: &Bound<'py, PyAny>) -> Vec<Bound<'py, PyAny>> {
    if let Ok(tuple) = value.cast::<PyTuple>() {
        tuple.iter().collect()
    } else {
        vec![value.clone()]
    }
}
pub(super) fn slots(values: Vec<Bound<'_, PyAny>>, strict: bool) -> PyResult<VariableList> {
    values
        .into_iter()
        .map(|v| match as_tensor(&v) {
            Some(t) => Ok(Some(t.shallow_clone())),
            None if !strict || v.is_none() => Ok(None),
            None => Err(PyTypeError::new_err("expected a Tensor or None")),
        })
        .collect()
}

pub(super) struct PythonFunction {
    pub(super) class: Py<PyAny>,
    context: Py<Context>,
    setup: bool,
    once: bool,
}

pub(super) fn callback<T>(f: impl FnOnce(Python<'_>) -> PyResult<T>) -> Result<T> {
    call_python(|py| f(py).map_err(from_python)).unwrap_or_else(|| {
        Err(torch2rust_c10::torch_error!(Runtime, "Python interpreter has shut down"))
    })
}

impl PythonFunction {
    pub(super) fn context_ptr(&self) -> *mut pyo3::ffi::PyObject {
        self.context.as_ptr()
    }
    fn derivative(
        &self,
        ctx: &FunctionCtx,
        values: VariableList,
        jvp: bool,
    ) -> Result<VariableList> {
        callback(|py| {
            let context = self.context.bind(py);
            let class = self.class.bind(py);
            let method = if jvp {
                "jvp"
            } else if class.hasattr("backward")? {
                "backward"
            } else {
                "vjp"
            };
            let function = class.getattr(method).map_err(|_| {
                PyNotImplementedError::new_err(format!(
                    "You must implement {method} for custom autograd.Function"
                ))
            })?;
            let saved = ctx
                .saved_tensors()
                .iter()
                .map(|v| v.as_ref().map(Tensor::shallow_clone).into_object(py))
                .collect::<PyResult<Vec<_>>>()?;
            let mut args = vec![context.clone().into_any()];
            for value in values {
                args.push(value.into_object(py)?);
            }
            let args = PyTuple::new(py, args)?;
            let local = context.getattr("_local")?;
            let previous = local.getattr("saved").ok();
            local.setattr("saved", PyTuple::new(py, saved)?)?;
            let result = function.call1(args);
            match previous {
                Some(old) => local.setattr("saved", old)?,
                None => local.delattr("saved")?,
            }
            slots(as_list(&result?), true)
        })
    }
}

impl Function for PythonFunction {
    fn forward(&self, ctx: &mut FunctionCtx, _: &VariableList) -> Result<VariableList> {
        callback(|py| {
            let context = self.context.bind(py);
            let class = self.class.bind(py);
            let inputs = context.getattr("_inputs")?.cast_into::<PyTuple>()?;
            context.delattr("_inputs")?;
            context.setattr("needs_input_grad", PyTuple::new(py, &ctx.needs_input_grad)?)?;
            let forward = class.getattr("forward")?;
            let result = if self.setup {
                let value = forward.call1(&inputs)?;
                class.call_method1("setup_context", (context, &inputs, &value))?;
                value
            } else {
                let args = std::iter::once(context.clone().into_any())
                    .chain(inputs.iter())
                    .collect::<Vec<_>>();
                forward.call1(PyTuple::new(py, args)?)?
            };
            let take = |name: &str| -> PyResult<VariableList> {
                if !context.hasattr(name)? {
                    return Ok(Vec::new());
                }
                let v = context.getattr(name)?;
                context.delattr(name)?;
                slots(as_list(&v), true)
            };
            ctx.save_for_backward(take("to_save")?);
            ctx.save_for_forward(take("saved_for_forward")?);
            ctx.mark_dirty(&take("dirty_tensors")?.into_iter().flatten().collect::<Vec<_>>());
            ctx.mark_non_differentiable(
                &take("non_differentiable")?.into_iter().flatten().collect::<Vec<_>>(),
            );
            if let Ok(value) = context.getattr("materialize_grads") {
                ctx.set_materialize_grads(value.extract()?);
            }
            context.setattr("_outputs", &result)?;
            slots(as_list(&result), false)
        })
    }
    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList> {
        self.derivative(ctx, grads, false)
    }
    fn jvp(&self, ctx: &FunctionCtx, tangents: VariableList) -> Result<VariableList> {
        self.derivative(ctx, tangents, true)
    }
    fn once_differentiable(&self) -> bool {
        self.once
    }
}

#[pyfunction(signature=(cls,*args,**kwargs))]
fn apply<'py>(
    cls: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Object<'py>> {
    let py = cls.py();
    let setup = cls.hasattr("setup_context")?;
    let args = if setup {
        let signature =
            py.import("inspect")?.call_method1("signature", (cls.getattr("forward")?,))?;
        let bound = signature.call_method("bind", args, kwargs)?;
        bound.call_method0("apply_defaults")?;
        bound.getattr("args")?.cast_into::<PyTuple>()?
    } else {
        if kwargs.is_some_and(|k| !k.is_empty()) {
            return Err(PyTypeError::new_err("apply() takes no keyword arguments"));
        }
        args.clone()
    };
    let inputs = slots(args.iter().collect(), false)?;
    let context = Bound::new(py, Context)?;
    context.setattr("_inputs", args)?;
    context.setattr("_local", py.import("threading")?.call_method0("local")?)?;
    let once =
        cls.getattr("backward").is_ok_and(|f| f.hasattr("_once_differentiable").unwrap_or(false));
    let function = Arc::new(PythonFunction {
        class: cls.clone().unbind(),
        context: context.clone().unbind(),
        setup,
        once,
    });
    let outputs = without_gil(py, move || try_apply(function, inputs))?;
    let raw = context.getattr("_outputs")?;
    context.delattr("_outputs")?;
    let values = outputs
        .into_iter()
        .zip(as_list(&raw))
        .map(|(v, obj)| match v {
            Some(t) => wrap(py, t),
            None => Ok(obj),
        })
        .collect::<PyResult<Vec<_>>>()?;
    if raw.is_instance_of::<PyTuple>() {
        Ok(PyTuple::new(py, values)?.into_any())
    } else {
        Ok(values.into_iter().next().unwrap_or(raw))
    }
}

#[pyfunction]
fn once_differentiable<'py>(fn_: Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    fn_.setattr("_once_differentiable", true)?;
    Ok(fn_)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let base = py.get_type::<Context>();
    let class = NewClass {
        name: "Function",
        module: "torch2rust.autograd.function",
        doc: "Define forward, backward and optionally jvp. Call the subclass through apply.",
        base: Some(&base),
        methods: vec![],
    }
    .make(py)?;
    class.setattr(
        "apply",
        py.import("builtins")?
            .getattr("classmethod")?
            .call1((wrap_pyfunction!(apply, module)?,))?,
    )?;
    class.setattr("generate_vmap_rule", false)?;
    module.add_class::<Context>()?;
    module.add("Function", class)?;
    module.add_function(wrap_pyfunction!(once_differentiable, module)?)
}
