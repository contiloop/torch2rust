// SPDX-License-Identifier: BSD-3-Clause

//! LBFGS runs a Python closure for each objective evaluation.

use super::optimizer::{OPTIMIZER, initialize, param_groups, params_of, with_hooks};
use crate::binding::{Object, binding};
use crate::class::NewClass;
use crate::exceptions::{OrRaise, without_gil};
use crate::files::to_object;
use crate::python_variable::as_tensor;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{PyAssertionError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyInt, PyList, PyString, PyTuple};
use torch2rust::optim::LBFGSOpts;
use torch2rust::{Dict, IValue};
use torch2rust_optim::lbfgs::try_step_with_state;

fn defaults() -> Dict {
    let mut opts = LBFGSOpts::default().to_dict();
    opts.insert("max_eval", IValue::None);
    let lr = opts["lr"].to_double() as i64;
    opts.insert("lr", lr);
    opts
}

fn signature() -> String {
    let mut text = "__init__(PyObject* params".to_owned();
    Python::attach(|py| {
        for (name, v) in defaults().iter() {
            let repr = to_object(py, v).and_then(|v| v.repr()).expect("default representation");
            text += &format!(", PyObject* {}={repr}", name.to_str());
        }
    });
    text + ")"
}

fn value(obj: &Bound<'_, PyAny>) -> PyResult<IValue> {
    if obj.is_none() {
        return Ok(IValue::None);
    }
    if let Some(t) = as_tensor(obj) {
        return Ok(t.into());
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(obj.extract::<i64>()?.into());
    }
    if obj.is_instance_of::<PyString>() {
        return Ok(obj.extract::<String>()?.into());
    }
    Ok(obj.extract::<f64>()?.into())
}

fn options(group: &Bound<'_, PyDict>) -> PyResult<Dict> {
    let mut opts = Dict::new();
    for key in defaults().keys() {
        let v = group.as_any().get_item(key.to_str())?;
        opts.insert(key.clone(), value(&v)?);
    }
    Ok(opts)
}

fn init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let group = PyDict::new(py);
    for (i, (key, v)) in defaults().iter().enumerate() {
        let object = match r.object(i + 1) {
            Some(o) => o.to_owned(),
            None => to_object(py, v)?,
        };
        group.set_item(key.to_str(), object)?;
    }
    let raw = options(&group)?;
    if let IValue::Tensor(t) = raw.try_at("lr").or_raise()? {
        if t.numel() != 1 {
            return Err(PyValueError::new_err("Tensor lr must be 1-element"));
        }
    }
    let opts = without_gil(py, || LBFGSOpts::try_from_dict(&raw))?;
    if opts.lr < 0.0 || opts.lr.is_nan() {
        return Err(PyValueError::new_err(format!(
            "Invalid learning rate: {}",
            group.as_any().get_item("lr")?
        )));
    }
    group.set_item("max_eval", opts.max_eval)?;
    let slf = r.self_object();
    initialize(slf, &r.required(0)?, group.as_any())?;
    let groups = param_groups(slf)?;
    if groups.len() != 1 {
        return Err(PyValueError::new_err(
            "LBFGS doesn't support per-parameter options (parameter groups)",
        ));
    }
    slf.setattr("_params", groups[0].as_any().get_item("params")?)?;
    slf.setattr("_numel_cache", py.None())?;
    Ok(py.None().into_bound(py))
}

fn update<'py>(slf: &Bound<'py, PyAny>, closure: Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let groups = param_groups(slf)?;
    if groups.len() != 1 {
        return Err(PyAssertionError::new_err(format!(
            "Expected exactly one param_group, but got {}",
            groups.len()
        )));
    }
    let group = options(&groups[0])?;
    let objects = params_of(&groups[0])?;
    let first = objects
        .first()
        .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("list index out of range"))?;
    let params = objects
        .iter()
        .map(|p| {
            as_tensor(p)
                .map(|t| t.shallow_clone())
                .ok_or_else(|| PyTypeError::new_err("expected a tensor"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let own = slf.getattr("state")?.get_item(first)?.cast_into::<PyDict>()?;
    for key in ["func_evals", "n_iter"] {
        if !own.contains(key)? {
            own.set_item(key, 0)?;
        }
    }
    let mut state = Dict::new();
    for (key, v) in own.iter() {
        let key = key.extract::<String>()?;
        let v = if let Ok(items) = v.cast::<PyList>() {
            IValue::List(items.iter().map(|item| value(&item)).collect::<PyResult<_>>()?)
        } else {
            value(&v)?
        };
        state.insert(key, v);
    }
    let closure = closure.unbind();
    let mut original = None;
    let mut error = None;
    let outcome = without_gil(py, || {
        Ok(try_step_with_state(&params, &group, &mut state, || {
            let result = Python::attach(|py| -> PyResult<f64> {
                let loss = closure.bind(py).call0()?;
                let scalar = loss.extract::<f64>()?;
                if original.is_none() {
                    original = Some(loss.unbind());
                }
                Ok(scalar)
            });
            result.map_err(|exc| {
                error = Some(exc);
                torch2rust_c10::torch_error!(Runtime, "LBFGS closure failed")
            })
        }))
    })?;
    for (key, v) in state.iter() {
        own.set_item(key.to_str(), to_object(py, v)?)?;
    }
    if let Some(error) = error {
        return Err(error);
    }
    outcome.or_raise()?;
    Ok(original.expect("LBFGS evaluated its closure").into_bound(py))
}

fn step<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let args = PyTuple::new(r.py(), [r.required(0)?])?;
    with_hooks(slf, args, PyDict::new(r.py()), |args, kwargs| {
        let closure =
            if args.len() > 1 { args.get_item(1)? } else { kwargs.as_any().get_item("closure")? };
        update(slf, closure)
    })
}

pub fn init_class(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let class = NewClass {
        name: "LBFGS",
        module: "torch2rust.optim.lbfgs",
        doc: "Limited-memory BFGS with optional strong Wolfe line search.",
        base: Some(OPTIMIZER.get(py)),
        methods: vec![
            binding!(Class, c"__init__", signature, init, ""),
            binding!(
                Class,
                c"step",
                ["step(PyObject* closure)"],
                step,
                "Reevaluate the closure and return its initial loss."
            ),
        ],
    };
    module.add("LBFGS", class.make(py)?)
}
