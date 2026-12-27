// SPDX-License-Identifier: BSD-3-Clause

//! `torch.optim.swa_utils` for Python.

use crate::binding::{Binding, Object, binding};
use crate::class::NewClass;
use crate::optim::lr_scheduler::{
    LR_SCHEDULER, base_init, format_param, param_groups_val_list, warn_get_lr_called_within_step,
};
use crate::python_variable::is_tensor;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyList};
use torch2rust_optim::lr_scheduler::AnnealStrategy;
use torch2rust_optim::swa_utils::formulas;

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

fn swa_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let opt = r.required(0)?;
    let swa_lr = r.required(1)?;
    let anneal_epochs_obj = r.object(2);
    let anneal_epochs: i64 = match anneal_epochs_obj {
        None => 10,
        Some(v) => {
            if !v.is_instance_of::<PyInt>() || v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "anneal_epochs must be equal or greater than 0, got {}",
                    v.to_owned()
                )));
            }
            let e: i64 = v.extract()?;
            if e < 0 {
                return Err(PyValueError::new_err(format!(
                    "anneal_epochs must be equal or greater than 0, got {e}"
                )));
            }
            e
        }
    };
    let anneal_strategy: String =
        r.object(3).map(|v| v.extract()).transpose()?.unwrap_or_else(|| "cos".to_owned());
    let last_epoch: i64 = r.object(4).map(|v| v.extract()).transpose()?.unwrap_or(-1);

    if !matches!(anneal_strategy.as_str(), "cos" | "linear") {
        return Err(PyValueError::new_err(format!(
            "anneal_strategy must by one of 'cos' or 'linear', instead got {anneal_strategy}"
        )));
    }
    let swa_lrs = format_param("swa_lr", &opt, &swa_lr)?;
    let groups = opt.getattr("param_groups")?;
    for (v, g) in swa_lrs.iter().zip(groups.try_iter()?) {
        g?.set_item("swa_lr", v)?;
    }
    slf.setattr("_anneal_strategy", &anneal_strategy)?;
    slf.setattr("anneal_epochs", anneal_epochs)?;
    base_init(slf, &opt, last_epoch)?;
    none(py)
}

fn swa_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let step_count: i64 = slf.getattr("_step_count")?.extract()?;
    let anneal_epochs: i64 = slf.getattr("anneal_epochs")?.extract()?;
    let strategy_str: String = slf.getattr("_anneal_strategy")?.extract()?;
    let strategy =
        if strategy_str == "linear" { AnnealStrategy::Linear } else { AnnealStrategy::Cos };
    let cur_lrs = param_groups_val_list(&opt, "lr")?;
    let swa_lrs = param_groups_val_list(&opt, "swa_lr")?;

    let mut all_float = true;
    let mut lrs_f = Vec::new();
    let mut swa_f = Vec::new();
    for (lr, slr) in cur_lrs.iter().zip(swa_lrs.iter()) {
        if is_tensor(&lr) || is_tensor(&slr) {
            all_float = false;
            break;
        }
        lrs_f.push(lr.extract::<f64>()?);
        swa_f.push(slr.extract::<f64>()?);
    }
    if all_float {
        let vals = formulas::swa_lr_get_lr(&lrs_f, &swa_f, step_count, anneal_epochs, strategy);
        return Ok(PyList::new(py, vals)?.into_any());
    }

    let mut step = step_count - 1;
    if anneal_epochs == 0 {
        step = step.max(1);
    }
    let denom = anneal_epochs.max(1) as f64;
    let prev_t = ((step - 1) as f64 / denom).clamp(0.0, 1.0);
    let t = (step as f64 / denom).clamp(0.0, 1.0);
    let (prev_alpha, alpha) = match strategy {
        AnnealStrategy::Cos => (formulas::cosine_anneal(prev_t), formulas::cosine_anneal(t)),
        AnnealStrategy::Linear => (formulas::linear_anneal(prev_t), formulas::linear_anneal(t)),
    };
    let out = PyList::empty(py);
    for (lr, slr) in cur_lrs.iter().zip(swa_lrs.iter()) {
        let prev_lr = if prev_alpha == 1.0 {
            slr.clone()
        } else {
            lr.sub(slr.mul(prev_alpha)?)?.div(1.0 - prev_alpha)?
        };
        out.append(slr.mul(alpha)?.add(prev_lr.mul(1.0 - alpha)?)?)?;
    }
    Ok(out.into_any())
}

fn swa_lr_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let dict = r.self_object().getattr("__dict__")?.cast_into::<PyDict>()?;
    let out = PyDict::new(py);
    for (k, v) in dict.iter() {
        if !k.eq("optimizer")? && !k.eq("anneal_func")? {
            out.set_item(k, v)?;
        }
    }
    Ok(out.into_any())
}

fn swa_lr_load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    slf.getattr("__dict__")?.cast_into::<PyDict>()?.update(r.required(0)?.cast()?)?;
    none(r.py())
}

mod averaging;

pub fn init_classes(module: &Bound<'_, PyModule>) -> PyResult<()> {
    averaging::init(module)?;
    let py = module.py();
    let methods: Vec<&'static Binding> = vec![
        binding!(
            Class,
            c"__init__",
            [
                "__init__(PyObject* optimizer, PyObject* swa_lr, PyObject* anneal_epochs=10, PyObject* anneal_strategy='cos', int64_t last_epoch=-1)"
            ],
            swa_lr_init
        ),
        binding!(Class, c"get_lr", ["get_lr()"], swa_lr_get_lr),
        binding!(Class, c"state_dict", ["state_dict()"], swa_lr_state_dict),
        binding!(
            Class,
            c"load_state_dict",
            ["load_state_dict(PyObject* state_dict)"],
            swa_lr_load_state_dict
        ),
    ];
    let class = NewClass {
        name: "SWALR",
        module: "torch2rust.optim.swa_utils",
        doc: "Anneals the learning rate in each parameter group to a fixed SWA value.",
        base: Some(LR_SCHEDULER.get(py)),
        methods,
    };
    let ty = class.make(py)?;
    module.add("SWALR", ty)?;
    Ok(())
}
