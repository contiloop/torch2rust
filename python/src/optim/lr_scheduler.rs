// SPDX-License-Identifier: BSD-3-Clause

//! `torch.optim.lr_scheduler` for Python.
//!
//! Thin classes built with [`NewClass`] whose state lives in Python `__dict__`, delegating
//! formulas, validations, and warnings to `torch2rust_optim::lr_scheduler`.

use crate::binding::{Binding, Object, binding};
use crate::class::{KnownClass, NewClass};
use crate::exceptions::{OrRaise, warn};
use crate::optim::optimizer::OPTIMIZER;
use crate::python_variable::is_tensor;
use crate::settings::typename;
use crate::utils::python_arg_parser::{CallArguments, PythonArgs};
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::{
    PyKeyError, PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError,
    PyZeroDivisionError,
};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyTuple, PyType};
use std::collections::BTreeMap;
use torch2rust_optim::lr_scheduler::{EPOCH_DEPRECATION_WARNING, formulas, missing_initial_lr};

pub static LR_SCHEDULER: KnownClass = KnownClass::new();
pub static REDUCE_LR_ON_PLATEAU: KnownClass = KnownClass::new();

fn none(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(py.None().into_bound(py))
}

fn check_optimizer(opt: &Bound<'_, PyAny>) -> PyResult<()> {
    if !OPTIMIZER.has(opt) {
        return Err(PyTypeError::new_err(format!("{} is not an Optimizer", typename(opt)?)));
    }
    Ok(())
}

pub(crate) fn format_param<'py>(
    name: &str,
    optimizer: &Bound<'py, PyAny>,
    param: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyList>> {
    let py = optimizer.py();
    let n = optimizer.getattr(intern!(py, "param_groups"))?.len()?;
    let copy_one = |v: Bound<'py, PyAny>| -> PyResult<Object<'py>> {
        if is_tensor(&v) { v.call_method0("clone") } else { Ok(v) }
    };
    if param.is_instance_of::<PyList>() || param.is_instance_of::<PyTuple>() {
        let len = param.len()?;
        if len != n {
            return Err(PyValueError::new_err(format!(
                "{name} must have the same length as optimizer.param_groups. \
                 {name} has {len} values, param_groups has {n}."
            )));
        }
        let items: Vec<Object<'py>> =
            param.try_iter()?.map(|x| copy_one(x?)).collect::<PyResult<_>>()?;
        PyList::new(py, items)
    } else {
        let mut items = Vec::with_capacity(n);
        for _ in 0..n {
            items.push(copy_one(param.clone())?);
        }
        PyList::new(py, items)
    }
}

pub(crate) fn param_groups_val_list<'py>(
    optimizer: &Bound<'py, PyAny>,
    key: &str,
) -> PyResult<Bound<'py, PyList>> {
    let py = optimizer.py();
    let groups = optimizer.getattr(intern!(py, "param_groups"))?;
    let mut out = Vec::new();
    for g in groups.try_iter()? {
        let v = g?.get_item(key)?;
        if is_tensor(&v) {
            out.push(v.call_method0("clone")?);
        } else {
            out.push(v);
        }
    }
    PyList::new(py, out)
}

pub(crate) fn update_param_group_val(
    group: &Bound<'_, PyAny>,
    key: &str,
    val: &Bound<'_, PyAny>,
) -> PyResult<()> {
    let cur = group.get_item(key)?;
    if is_tensor(&cur) {
        let scalar = if is_tensor(val) { val.call_method0("item")? } else { val.clone() };
        cur.call_method1("fill_", (scalar,))?;
    } else {
        group.set_item(key, val)?;
    }
    Ok(())
}

/// Extract float64 list if none of the values are Tensors; returns `None` if any is a Tensor.
fn try_floats(list: &Bound<'_, PyAny>) -> PyResult<Option<Vec<f64>>> {
    let mut out = Vec::new();
    for item in list.try_iter()? {
        let item = item?;
        if is_tensor(&item) {
            return Ok(None);
        }
        out.push(item.extract::<f64>()?);
    }
    Ok(Some(out))
}

fn floats_to_py<'py>(py: Python<'py>, vals: &[f64]) -> PyResult<Object<'py>> {
    Ok(PyList::new(py, vals)?.into_any())
}

pub(crate) fn warn_get_lr_called_within_step(slf: &Bound<'_, PyAny>) -> PyResult<()> {
    if !slf.getattr("_get_lr_called_within_step")?.is_truthy()? {
        warn(
            slf.py(),
            "To get the last learning rate computed by the scheduler, please use `get_last_lr()`.",
        )?;
    }
    Ok(())
}

/// Wrapper installed on `optimizer.step` to detect `scheduler.step()` called before `optimizer.step()`.
#[pyclass(module = "torch2rust.optim.lr_scheduler", frozen)]
struct TrackedStep {
    opt_ref: Py<PyAny>,
    func: Py<PyAny>,
}

#[pymethods]
impl TrackedStep {
    #[getter]
    fn _wrapped_by_lr_sched(&self) -> bool {
        true
    }

    #[pyo3(signature = (*args, **kwargs))]
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyTuple>,
        kwargs: Option<&Bound<'py, PyDict>>,
    ) -> PyResult<Object<'py>> {
        let opt = self.opt_ref.bind(py).call0()?;
        opt.setattr("_opt_called", true)?;
        let bound = self.func.bind(py).call_method1("__get__", (&opt, opt.get_type()))?;
        bound.call(args, kwargs)
    }
}

fn patch_track_step_called(opt: &Bound<'_, PyAny>) -> PyResult<()> {
    let py = opt.py();
    let step = opt.getattr("step")?;
    if step.hasattr("_wrapped_by_lr_sched")? {
        return Ok(());
    }
    let func = if let Ok(f) = step.getattr("__func__") {
        f.unbind()
    } else {
        opt.get_type().getattr("step")?.unbind()
    };
    let opt_ref = py.import("weakref")?.call_method1("ref", (opt,))?.unbind();
    let wrapped = Bound::new(py, TrackedStep { opt_ref, func })?;
    opt.setattr("step", wrapped)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// LRScheduler base class
// ---------------------------------------------------------------------------

pub(crate) fn base_init(
    slf: &Bound<'_, PyAny>,
    optimizer: &Bound<'_, PyAny>,
    last_epoch: i64,
) -> PyResult<()> {
    check_optimizer(optimizer)?;
    slf.setattr("optimizer", optimizer)?;
    let groups = optimizer.getattr("param_groups")?;
    if last_epoch == -1 {
        for g in groups.try_iter()? {
            let g = g?;
            let mut initial_lr = g.get_item("lr")?;
            if is_tensor(&initial_lr) {
                initial_lr = initial_lr.call_method0("clone")?;
            }
            g.call_method1("setdefault", ("initial_lr", initial_lr))?;
        }
    } else {
        for (i, g) in groups.try_iter()?.enumerate() {
            let g = g?;
            if !g.contains("initial_lr")? {
                return Err(PyKeyError::new_err(missing_initial_lr(i)));
            }
        }
    }
    let base_lrs = param_groups_val_list(optimizer, "initial_lr")?;
    slf.setattr("base_lrs", base_lrs)?;
    slf.setattr("last_epoch", last_epoch)?;
    patch_track_step_called(optimizer)?;
    slf.call_method0("_initial_step")?;
    Ok(())
}

fn lr_scheduler_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let last_epoch = r.object(1).map(|v| v.extract::<i64>()).transpose()?.unwrap_or(-1);
    base_init(r.self_object(), &r.required(0)?, last_epoch)?;
    none(r.py())
}

fn lr_scheduler_initial_step<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    slf.setattr("_step_count", 0i64)?;
    slf.setattr("_is_initial", true)?;
    let res = slf.call_method0("step");
    let _ = slf.setattr("_is_initial", false);
    res?;
    none(r.py())
}

fn lr_scheduler_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let dict = r.self_object().getattr("__dict__")?.cast_into::<PyDict>()?;
    let out = PyDict::new(py);
    for (k, v) in dict.iter() {
        if !k.eq("optimizer")? {
            out.set_item(k, v)?;
        }
    }
    Ok(out.into_any())
}

fn lr_scheduler_load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let dict = r.self_object().getattr("__dict__")?.cast_into::<PyDict>()?;
    dict.update(r.required(0)?.cast()?)?;
    none(r.py())
}

fn lr_scheduler_get_last_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_object().getattr("_last_lr")
}

fn lr_scheduler_get_lr<'py>(_: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyNotImplementedError::new_err(()))
}

fn lr_scheduler_step<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let epoch = r.object(0).filter(|v| !v.is_none());
    let step_count: i64 = slf.getattr("_step_count")?.extract()?;
    if step_count == 1 {
        let opt = slf.getattr("optimizer")?;
        if !opt.getattr("step")?.hasattr("_wrapped_by_lr_sched")? {
            warn(
                py,
                "Seems like `optimizer.step()` has been overridden after learning rate scheduler \
                 initialization. Please, make sure to call `optimizer.step()` before \
                 `lr_scheduler.step()`. See more details at \
                 https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate",
            )?;
        } else if !opt.getattr_opt("_opt_called")?.is_some_and(|v| v.is_truthy().unwrap_or(false)) {
            warn(
                py,
                "Detected call of `lr_scheduler.step()` before `optimizer.step()`. \
                 In PyTorch 1.1.0 and later, you should call them in the opposite order: \
                 `optimizer.step()` before `lr_scheduler.step()`.  Failure to do this \
                 will result in PyTorch skipping the first value of the learning rate schedule. \
                 See more details at \
                 https://pytorch.org/docs/stable/optim.html#how-to-adjust-learning-rate",
            )?;
        }
    }
    slf.setattr("_step_count", step_count + 1)?;
    if epoch.is_some() {
        warn(py, EPOCH_DEPRECATION_WARNING)?;
    }
    slf.call_method1("_update_lr", (epoch,))?;
    none(py)
}

fn lr_scheduler_update_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let epoch = r.object(0).filter(|v| !v.is_none());
    slf.setattr("_get_lr_called_within_step", true)?;
    let values = (|| -> PyResult<Object<'py>> {
        if let Some(ep) = epoch {
            slf.setattr("last_epoch", ep)?;
            if slf.hasattr("_get_closed_form_lr")? {
                slf.call_method0("_get_closed_form_lr")
            } else {
                slf.call_method0("get_lr")
            }
        } else {
            let last: i64 = slf.getattr("last_epoch")?.extract()?;
            slf.setattr("last_epoch", last + 1)?;
            slf.call_method0("get_lr")
        }
    })();
    let _ = slf.setattr("_get_lr_called_within_step", false);
    let values = values?;

    let opt = slf.getattr("optimizer")?;
    let groups: Vec<Object<'py>> =
        opt.getattr("param_groups")?.try_iter()?.collect::<PyResult<_>>()?;
    let vals: Vec<Object<'py>> = values.try_iter()?.collect::<PyResult<_>>()?;
    if groups.len() != vals.len() {
        return Err(PyValueError::new_err("param_groups and get_lr() lengths do not match"));
    }
    for (g, lr) in groups.iter().zip(&vals) {
        update_param_group_val(g, "lr", lr)?;
    }
    slf.setattr("_last_lr", param_groups_val_list(&opt, "lr")?)?;
    none(py)
}

// ---------------------------------------------------------------------------
// LambdaLR & MultiplicativeLR
// ---------------------------------------------------------------------------

fn init_lambdas<'py>(
    optimizer: &Bound<'py, PyAny>,
    lr_lambda: &Bound<'py, PyAny>,
    check_callable: bool,
) -> PyResult<Bound<'py, PyList>> {
    let py = optimizer.py();
    let n = optimizer.getattr("param_groups")?.len()?;
    let list = if !lr_lambda.is_instance_of::<PyList>() && !lr_lambda.is_instance_of::<PyTuple>() {
        PyList::new(py, vec![lr_lambda.clone(); n])?
    } else {
        if lr_lambda.len()? != n {
            return Err(PyValueError::new_err(format!(
                "Expected {n} lr_lambdas, but got {}",
                lr_lambda.len()?
            )));
        }
        PyList::new(py, lr_lambda.try_iter()?.collect::<PyResult<Vec<_>>>()?)?
    };
    if check_callable {
        for f in list.iter() {
            if !f.is_callable() {
                return Err(PyTypeError::new_err(format!(
                    "lr_lambda should be a function, but got {}",
                    typename(&f)?
                )));
            }
        }
    }
    Ok(list)
}

fn lambda_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let dict = slf.getattr("__dict__")?.cast_into::<PyDict>()?;
    let out = PyDict::new(py);
    for (k, v) in dict.iter() {
        if !k.eq("optimizer")? && !k.eq("lr_lambdas")? {
            out.set_item(k, v)?;
        }
    }
    let fn_type = py.import("types")?.getattr("FunctionType")?;
    let lambdas = slf.getattr("lr_lambdas")?;
    let saved = PyList::empty(py);
    for f in lambdas.try_iter()? {
        let f = f?;
        if f.is_instance(&fn_type)? {
            saved.append(py.None())?;
        } else {
            saved.append(f.getattr("__dict__")?.call_method0("copy")?)?;
        }
    }
    out.set_item("lr_lambdas", saved)?;
    Ok(out.into_any())
}

fn lambda_load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let sd = r.required(0)?.cast_into::<PyDict>()?;
    let lr_lambdas = sd.call_method1("pop", ("lr_lambdas",))?;
    slf.getattr("__dict__")?.cast_into::<PyDict>()?.update(sd.as_mapping())?;
    sd.set_item("lr_lambdas", &lr_lambdas)?;
    let own = slf.getattr("lr_lambdas")?;
    for (idx, f) in lr_lambdas.try_iter()?.enumerate() {
        let f = f?;
        if !f.is_none() {
            own.get_item(idx)?.getattr("__dict__")?.call_method1("update", (f,))?;
        }
    }
    none(r.py())
}

fn lambda_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let lr_lambda = r.required(1)?;
    let last_epoch = r.object(2).map(|v| v.extract::<i64>()).transpose()?.unwrap_or(-1);
    slf.setattr("optimizer", &opt)?;
    slf.setattr("lr_lambdas", init_lambdas(&opt, &lr_lambda, false)?)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn lambda_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let last_epoch = slf.getattr("last_epoch")?;
    let lambdas = slf.getattr("lr_lambdas")?;
    let base_lrs = slf.getattr("base_lrs")?;
    let out = PyList::empty(r.py());
    for (f, b) in lambdas.try_iter()?.zip(base_lrs.try_iter()?) {
        let scale = f?.call1((&last_epoch,))?;
        out.append(b?.mul(&scale)?)?;
    }
    Ok(out.into_any())
}

fn multiplicative_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let lr_lambda = r.required(1)?;
    let last_epoch = r.object(2).map(|v| v.extract::<i64>()).transpose()?.unwrap_or(-1);
    slf.setattr("optimizer", &opt)?;
    slf.setattr("lr_lambdas", init_lambdas(&opt, &lr_lambda, true)?)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn multiplicative_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    if slf.getattr("_is_initial")?.is_truthy()? {
        return Ok(param_groups_val_list(&opt, "lr")?.into_any());
    }
    let last_epoch = slf.getattr("last_epoch")?;
    let lambdas = slf.getattr("lr_lambdas")?;
    let groups = opt.getattr("param_groups")?;
    let out = PyList::empty(r.py());
    for (f, g) in lambdas.try_iter()?.zip(groups.try_iter()?) {
        let scale = f?.call1((&last_epoch,))?;
        out.append(g?.get_item("lr")?.mul(&scale)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// StepLR
// ---------------------------------------------------------------------------

fn step_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let step_size: i64 = r.required(1)?.extract()?;
    let gamma: f64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(0.1);
    let last_epoch: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    slf.setattr("step_size", step_size)?;
    slf.setattr("gamma", gamma)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn step_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let step_size: i64 = slf.getattr("step_size")?.extract()?;
    if step_size == 0 && last_epoch != 0 {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    let gamma: f64 = slf.getattr("gamma")?.extract()?;
    let cur = param_groups_val_list(&opt, "lr")?;
    if let Some(lrs) = try_floats(&cur)? {
        return floats_to_py(py, &formulas::step_lr_get_lr(&lrs, last_epoch, step_size, gamma));
    }
    if last_epoch == 0 || last_epoch.rem_euclid(step_size) != 0 {
        return Ok(cur.into_any());
    }
    let out = PyList::empty(py);
    for lr in cur.iter() {
        out.append(lr.mul(gamma)?)?;
    }
    Ok(out.into_any())
}

fn step_lr_closed_form<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let base_lrs = slf.getattr("base_lrs")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let step_size: i64 = slf.getattr("step_size")?.extract()?;
    if step_size == 0 {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    let gamma: f64 = slf.getattr("gamma")?.extract()?;
    if let Some(lrs) = try_floats(&base_lrs)? {
        return floats_to_py(
            py,
            &formulas::step_lr_closed_form(&lrs, last_epoch, step_size, gamma),
        );
    }
    let factor = gamma.powf(last_epoch.div_euclid(step_size) as f64);
    let out = PyList::empty(py);
    for lr in base_lrs.try_iter()? {
        out.append(lr?.mul(factor)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// MultiStepLR
// ---------------------------------------------------------------------------

fn multi_step_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let opt = r.required(0)?;
    let milestones = r.required(1)?;
    let gamma: f64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(0.1);
    let last_epoch: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    let counter = py.import("collections")?.getattr("Counter")?.call1((milestones,))?;
    slf.setattr("milestones", counter)?;
    slf.setattr("gamma", gamma)?;
    base_init(slf, &opt, last_epoch)?;
    none(py)
}

fn read_milestones(obj: &Bound<'_, PyAny>) -> PyResult<BTreeMap<i64, i64>> {
    let mut map = BTreeMap::new();
    for item in obj.call_method0("items")?.try_iter()? {
        let (k, v): (i64, i64) = item?.extract()?;
        map.insert(k, v);
    }
    Ok(map)
}

fn multi_step_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let milestones = read_milestones(&slf.getattr("milestones")?)?;
    let gamma: f64 = slf.getattr("gamma")?.extract()?;
    let cur = param_groups_val_list(&opt, "lr")?;
    if let Some(lrs) = try_floats(&cur)? {
        return floats_to_py(
            py,
            &formulas::multi_step_lr_get_lr(&lrs, last_epoch, &milestones, gamma),
        );
    }
    let Some(&count) = milestones.get(&last_epoch) else {
        return Ok(cur.into_any());
    };
    let factor = gamma.powf(count as f64);
    let out = PyList::empty(py);
    for lr in cur.iter() {
        out.append(lr.mul(factor)?)?;
    }
    Ok(out.into_any())
}

fn multi_step_lr_closed_form<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let base_lrs = slf.getattr("base_lrs")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let milestones = read_milestones(&slf.getattr("milestones")?)?;
    let gamma: f64 = slf.getattr("gamma")?.extract()?;
    if let Some(lrs) = try_floats(&base_lrs)? {
        return floats_to_py(
            py,
            &formulas::multi_step_lr_closed_form(&lrs, last_epoch, &milestones, gamma),
        );
    }
    let count: i64 = milestones.range(..=last_epoch).map(|(_, &c)| c).sum();
    let factor = gamma.powf(count as f64);
    let out = PyList::empty(py);
    for lr in base_lrs.try_iter()? {
        out.append(lr?.mul(factor)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// ConstantLR
// ---------------------------------------------------------------------------

fn constant_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let factor: f64 = r.object(1).map(|v| v.extract()).transpose()?.unwrap_or(1.0 / 3.0);
    let total_iters: i64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(5);
    let last_epoch: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    formulas::validate_constant_factor(factor).or_raise()?;
    slf.setattr("factor", factor)?;
    slf.setattr("total_iters", total_iters)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn constant_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let factor: f64 = slf.getattr("factor")?.extract()?;
    let total_iters: i64 = slf.getattr("total_iters")?.extract()?;
    let cur = param_groups_val_list(&opt, "lr")?;
    if last_epoch != 0 && last_epoch == total_iters && factor == 0.0 {
        return Err(PyZeroDivisionError::new_err("float division by zero"));
    }
    if let Some(lrs) = try_floats(&cur)? {
        return floats_to_py(
            py,
            &formulas::constant_lr_get_lr(&lrs, last_epoch, factor, total_iters),
        );
    }
    if last_epoch == 0 {
        let out = PyList::empty(py);
        for lr in cur.iter() {
            out.append(lr.mul(factor)?)?;
        }
        return Ok(out.into_any());
    }
    if last_epoch != total_iters {
        return Ok(cur.into_any());
    }
    let out = PyList::empty(py);
    for lr in cur.iter() {
        out.append(lr.mul(1.0 / factor)?)?;
    }
    Ok(out.into_any())
}

fn constant_lr_closed_form<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let base_lrs = slf.getattr("base_lrs")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let factor: f64 = slf.getattr("factor")?.extract()?;
    let total_iters: i64 = slf.getattr("total_iters")?.extract()?;
    if let Some(lrs) = try_floats(&base_lrs)? {
        return floats_to_py(
            py,
            &formulas::constant_lr_closed_form(&lrs, last_epoch, factor, total_iters),
        );
    }
    let scale = factor + if last_epoch >= total_iters { 1.0 - factor } else { 0.0 };
    let out = PyList::empty(py);
    for lr in base_lrs.try_iter()? {
        out.append(lr?.mul(scale)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// LinearLR
// ---------------------------------------------------------------------------

fn linear_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let start_factor: f64 = r.object(1).map(|v| v.extract()).transpose()?.unwrap_or(1.0 / 3.0);
    let end_factor: f64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(1.0);
    let total_iters: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(5);
    let last_epoch: i64 = r.object(4).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    formulas::validate_linear_factors(start_factor, end_factor).or_raise()?;
    slf.setattr("start_factor", start_factor)?;
    slf.setattr("end_factor", end_factor)?;
    slf.setattr("total_iters", total_iters)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn linear_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let is_initial = slf.getattr("_is_initial")?.is_truthy()?;
    let sf: f64 = slf.getattr("start_factor")?.extract()?;
    let ef: f64 = slf.getattr("end_factor")?.extract()?;
    let ti: i64 = slf.getattr("total_iters")?.extract()?;
    let cur = param_groups_val_list(&opt, "lr")?;
    if let Some(lrs) = try_floats(&cur)? {
        return floats_to_py(
            py,
            &formulas::linear_lr_get_lr(&lrs, last_epoch, is_initial, sf, ef, ti),
        );
    }
    let mult = if last_epoch == 0 {
        sf
    } else if is_initial || last_epoch > ti {
        return Ok(cur.into_any());
    } else {
        1.0 + (ef - sf) / (ti as f64 * sf + (last_epoch - 1) as f64 * (ef - sf))
    };
    let out = PyList::empty(py);
    for lr in cur.iter() {
        out.append(lr.mul(mult)?)?;
    }
    Ok(out.into_any())
}

fn linear_lr_closed_form<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let base_lrs = slf.getattr("base_lrs")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let sf: f64 = slf.getattr("start_factor")?.extract()?;
    let ef: f64 = slf.getattr("end_factor")?.extract()?;
    let ti: i64 = slf.getattr("total_iters")?.extract()?;
    if ti == 0 {
        return Err(PyZeroDivisionError::new_err("float division by zero"));
    }
    if let Some(lrs) = try_floats(&base_lrs)? {
        return floats_to_py(py, &formulas::linear_lr_closed_form(&lrs, last_epoch, sf, ef, ti));
    }
    let scale = sf + (ef - sf) * (last_epoch.min(ti) as f64) / ti as f64;
    let out = PyList::empty(py);
    for lr in base_lrs.try_iter()? {
        out.append(lr?.mul(scale)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// ExponentialLR
// ---------------------------------------------------------------------------

fn exponential_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let gamma: f64 = r.required(1)?.extract()?;
    let last_epoch: i64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    slf.setattr("gamma", gamma)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn exponential_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let is_initial = slf.getattr("_is_initial")?.is_truthy()?;
    let gamma: f64 = slf.getattr("gamma")?.extract()?;
    let cur = param_groups_val_list(&opt, "lr")?;
    if let Some(lrs) = try_floats(&cur)? {
        return floats_to_py(py, &formulas::exponential_lr_get_lr(&lrs, is_initial, gamma));
    }
    if is_initial {
        return Ok(cur.into_any());
    }
    let out = PyList::empty(py);
    for lr in cur.iter() {
        out.append(lr.mul(gamma)?)?;
    }
    Ok(out.into_any())
}

fn exponential_lr_closed_form<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let base_lrs = slf.getattr("base_lrs")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let gamma: f64 = slf.getattr("gamma")?.extract()?;
    if let Some(lrs) = try_floats(&base_lrs)? {
        return floats_to_py(py, &formulas::exponential_lr_closed_form(&lrs, last_epoch, gamma));
    }
    let scale = gamma.powf(last_epoch as f64);
    let out = PyList::empty(py);
    for lr in base_lrs.try_iter()? {
        out.append(lr?.mul(scale)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// PolynomialLR
// ---------------------------------------------------------------------------

fn polynomial_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let total_iters: i64 = r.object(1).map(|v| v.extract()).transpose()?.unwrap_or(5);
    let power: f64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(1.0);
    let last_epoch: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    slf.setattr("total_iters", total_iters)?;
    slf.setattr("power", power)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn polynomial_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let is_initial = slf.getattr("_is_initial")?.is_truthy()?;
    let ti: i64 = slf.getattr("total_iters")?.extract()?;
    let power: f64 = slf.getattr("power")?.extract()?;
    let cur = param_groups_val_list(&opt, "lr")?;
    if ti == 0 && !is_initial && last_epoch <= ti {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    if let Some(lrs) = try_floats(&cur)? {
        return floats_to_py(
            py,
            &formulas::polynomial_lr_get_lr(&lrs, last_epoch, is_initial, ti, power),
        );
    }
    if is_initial || last_epoch > ti {
        return Ok(cur.into_any());
    }
    let decay = ((1.0 - last_epoch as f64 / ti as f64)
        / (1.0 - (last_epoch - 1) as f64 / ti as f64))
        .powf(power);
    let out = PyList::empty(py);
    for lr in cur.iter() {
        out.append(lr.mul(decay)?)?;
    }
    Ok(out.into_any())
}

fn polynomial_lr_closed_form<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let base_lrs = slf.getattr("base_lrs")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let ti: i64 = slf.getattr("total_iters")?.extract()?;
    let power: f64 = slf.getattr("power")?.extract()?;
    if ti == 0 {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    if let Some(lrs) = try_floats(&base_lrs)? {
        return floats_to_py(py, &formulas::polynomial_lr_closed_form(&lrs, last_epoch, ti, power));
    }
    let scale = (1.0 - (last_epoch.min(ti) as f64) / ti as f64).powf(power);
    let out = PyList::empty(py);
    for lr in base_lrs.try_iter()? {
        out.append(lr?.mul(scale)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// CosineAnnealingLR
// ---------------------------------------------------------------------------

fn cosine_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let t_max: i64 = r.required(1)?.extract()?;
    let eta_min: f64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(0.0);
    let last_epoch: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    slf.setattr("T_max", t_max)?;
    slf.setattr("eta_min", eta_min)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn cosine_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let opt = slf.getattr("optimizer")?;
    let base_lrs = slf.getattr("base_lrs")?;
    let cur = param_groups_val_list(&opt, "lr")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let step_count: i64 = slf.getattr("_step_count")?.extract()?;
    let is_initial = slf.getattr("_is_initial")?.is_truthy()?;
    let t_max: i64 = slf.getattr("T_max")?.extract()?;
    if t_max == 0 && !is_initial {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    let eta_min: f64 = slf.getattr("eta_min")?.extract()?;
    if let (Some(blrs), Some(lrs)) = (try_floats(&base_lrs)?, try_floats(&cur)?) {
        return floats_to_py(
            py,
            &formulas::cosine_annealing_lr_get_lr(
                &blrs, &lrs, last_epoch, step_count, is_initial, t_max, eta_min,
            ),
        );
    }
    if is_initial {
        return Ok(cur.into_any());
    }
    let pi = std::f64::consts::PI;
    let out = PyList::empty(py);
    if step_count == 1 && last_epoch > 0 {
        let f = (1.0 + (last_epoch as f64 * pi / t_max as f64).cos()) / 2.0;
        for b in base_lrs.try_iter()? {
            out.append(b?.sub(eta_min)?.mul(f)?.add(eta_min)?)?;
        }
    } else if (last_epoch - 1 - t_max).rem_euclid(2 * t_max) == 0 {
        let f = (1.0 - (pi / t_max as f64).cos()) / 2.0;
        for (b, lr) in base_lrs.try_iter()?.zip(cur.iter()) {
            out.append(lr.add(b?.sub(eta_min)?.mul(f)?)?)?;
        }
    } else {
        let ratio = (1.0 + (pi * last_epoch as f64 / t_max as f64).cos())
            / (1.0 + (pi * (last_epoch - 1) as f64 / t_max as f64).cos());
        for lr in cur.iter() {
            out.append(lr.sub(eta_min)?.mul(ratio)?.add(eta_min)?)?;
        }
    }
    Ok(out.into_any())
}

fn cosine_lr_closed_form<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let base_lrs = slf.getattr("base_lrs")?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let t_max: i64 = slf.getattr("T_max")?.extract()?;
    if t_max == 0 {
        return Err(PyZeroDivisionError::new_err("division by zero"));
    }
    let eta_min: f64 = slf.getattr("eta_min")?.extract()?;
    if let Some(blrs) = try_floats(&base_lrs)? {
        return floats_to_py(
            py,
            &formulas::cosine_annealing_lr_closed_form(&blrs, last_epoch, t_max, eta_min),
        );
    }
    let f = (1.0 + (std::f64::consts::PI * last_epoch as f64 / t_max as f64).cos()) / 2.0;
    let out = PyList::empty(py);
    for b in base_lrs.try_iter()? {
        out.append(b?.sub(eta_min)?.mul(f)?.add(eta_min)?)?;
    }
    Ok(out.into_any())
}

// ---------------------------------------------------------------------------
// CosineAnnealingWarmRestarts
// ---------------------------------------------------------------------------

fn warm_restarts_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let opt = r.required(0)?;
    let t_0_obj = r.required(1)?;
    if !t_0_obj.is_instance_of::<PyInt>() || t_0_obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "Expected positive integer T_0, but got {t_0_obj}"
        )));
    }
    let t_0: i64 = t_0_obj.extract()?;
    let t_mult = match r.object(2) {
        None => 1i64,
        Some(v) => {
            if !v.is_instance_of::<PyInt>() || v.is_instance_of::<PyBool>() {
                return Err(PyValueError::new_err(format!(
                    "Expected integer T_mult >= 1, but got {}",
                    v.to_owned()
                )));
            }
            v.extract::<i64>()?
        }
    };
    let eta_min = match r.object(3) {
        None => 0.0f64,
        Some(v) => {
            if !v.is_instance_of::<PyFloat>() && !v.is_instance_of::<PyInt>() {
                return Err(PyValueError::new_err(format!(
                    "Expected float or int eta_min, but got {} of type {}",
                    v.to_owned(),
                    v.get_type()
                )));
            }
            v.extract::<f64>()?
        }
    };
    let last_epoch: i64 = r.object(4).map(|v| v.extract()).transpose()?.unwrap_or(-1);
    formulas::validate_warm_restarts(t_0, t_mult).or_raise()?;
    slf.setattr("T_0", t_0)?;
    slf.setattr("T_i", t_0)?;
    slf.setattr("T_mult", t_mult)?;
    slf.setattr("eta_min", eta_min)?;
    slf.setattr("T_cur", last_epoch)?;
    base_init(slf, &opt, last_epoch)?;
    none(r.py())
}

fn warm_restarts_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let base_lrs = slf.getattr("base_lrs")?;
    let t_cur: f64 = slf.getattr("T_cur")?.extract()?;
    let t_i: i64 = slf.getattr("T_i")?.extract()?;
    let eta_min: f64 = slf.getattr("eta_min")?.extract()?;
    if let Some(blrs) = try_floats(&base_lrs)? {
        return floats_to_py(
            py,
            &formulas::cosine_warm_restarts_get_lr(&blrs, t_cur, t_i, eta_min),
        );
    }
    let f = (1.0 + (std::f64::consts::PI * t_cur / t_i as f64).cos()) / 2.0;
    let out = PyList::empty(py);
    for b in base_lrs.try_iter()? {
        out.append(b?.sub(eta_min)?.mul(f)?.add(eta_min)?)?;
    }
    Ok(out.into_any())
}

fn warm_restarts_step<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let epoch = r.object(0).filter(|v| !v.is_none()).map(|v| v.extract::<f64>()).transpose()?;
    let mut last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let t_0: i64 = slf.getattr("T_0")?.extract()?;
    let t_mult: i64 = slf.getattr("T_mult")?.extract()?;
    let mut t_i: i64 = slf.getattr("T_i")?.extract()?;
    let mut t_cur: f64 = slf.getattr("T_cur")?.extract()?;
    formulas::cosine_warm_restarts_advance(
        epoch,
        &mut last_epoch,
        t_0,
        t_mult,
        &mut t_i,
        &mut t_cur,
    )
    .or_raise()?;
    slf.setattr("last_epoch", last_epoch)?;
    slf.setattr("T_i", t_i)?;
    slf.setattr("T_cur", t_cur)?;

    slf.setattr("_get_lr_called_within_step", true)?;
    let values = slf.call_method0("get_lr");
    let _ = slf.setattr("_get_lr_called_within_step", false);
    let values = values?;

    let opt = slf.getattr("optimizer")?;
    let groups: Vec<Object<'py>> =
        opt.getattr("param_groups")?.try_iter()?.collect::<PyResult<_>>()?;
    let vals: Vec<Object<'py>> = values.try_iter()?.collect::<PyResult<_>>()?;
    for (g, lr) in groups.iter().zip(&vals) {
        update_param_group_val(g, "lr", lr)?;
    }
    slf.setattr("_last_lr", param_groups_val_list(&opt, "lr")?)?;
    none(py)
}

// ---------------------------------------------------------------------------
// CyclicLR
// ---------------------------------------------------------------------------

fn cyclic_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let opt = r.required(0)?;
    check_optimizer(&opt)?;
    slf.setattr("optimizer", &opt)?;

    let base_lrs = format_param("base_lr", &opt, &r.required(1)?)?;
    let max_lrs = format_param("max_lr", &opt, &r.required(2)?)?;
    let step_size_up: f64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(2000.0);
    let step_size_down: f64 = r
        .object(4)
        .filter(|v| !v.is_none())
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or(step_size_up);
    let mode: String =
        r.object(5).map(|v| v.extract()).transpose()?.unwrap_or_else(|| "triangular".to_owned());
    let gamma: f64 = r.object(6).map(|v| v.extract()).transpose()?.unwrap_or(1.0);
    let scale_fn = r.object(7).filter(|v| !v.is_none()).map(|v| v.to_owned());
    let scale_mode: String =
        r.object(8).map(|v| v.extract()).transpose()?.unwrap_or_else(|| "cycle".to_owned());
    let cycle_momentum: bool = r.object(9).map(|v| v.is_truthy()).transpose()?.unwrap_or(true);
    let base_momentum =
        r.object(10).map(|v| Ok(v.to_owned())).unwrap_or_else(|| 0.8f64.into_bound_py_any(py))?;
    let max_momentum =
        r.object(11).map(|v| Ok(v.to_owned())).unwrap_or_else(|| 0.9f64.into_bound_py_any(py))?;
    let last_epoch: i64 = r.object(12).map(|v| v.extract()).transpose()?.unwrap_or(-1);

    if last_epoch == -1 {
        let groups = opt.getattr("param_groups")?;
        for (lr, g) in base_lrs.iter().zip(groups.try_iter()?) {
            update_param_group_val(&g?, "lr", &lr)?;
        }
    }
    slf.setattr("max_lrs", max_lrs)?;
    let total_size = step_size_up + step_size_down;
    slf.setattr("total_size", total_size)?;
    slf.setattr("step_ratio", step_size_up / total_size)?;

    if !matches!(mode.as_str(), "triangular" | "triangular2" | "exp_range") && scale_fn.is_none() {
        return Err(PyValueError::new_err("mode is invalid and scale_fn is None"));
    }
    slf.setattr("mode", &mode)?;
    slf.setattr("gamma", gamma)?;
    slf.setattr("_scale_fn_custom", scale_fn.as_ref().map(|f| f.as_any()))?;
    slf.setattr("scale_mode", &scale_mode)?;
    slf.call_method0("_init_scale_fn")?;

    slf.setattr("cycle_momentum", cycle_momentum)?;
    if cycle_momentum {
        let defaults = opt.getattr("defaults")?;
        let has_mom = defaults.contains("momentum")?;
        let has_betas = defaults.contains("betas")?;
        if !has_mom && !has_betas {
            return Err(PyValueError::new_err(
                "optimizer must support momentum or beta1 with `cycle_momentum` option enabled",
            ));
        }
        slf.setattr("use_beta1", has_betas)?;
        let base_moms = format_param("base_momentum", &opt, &base_momentum)?;
        let max_moms = format_param("max_momentum", &opt, &max_momentum)?;
        slf.setattr("base_momentums", &base_moms)?;
        slf.setattr("max_momentums", &max_moms)?;
        if last_epoch == -1 {
            let groups = opt.getattr("param_groups")?;
            for ((m, b), g) in max_moms.iter().zip(base_moms.iter()).zip(groups.try_iter()?) {
                let g = g?;
                if has_betas {
                    let old_betas = g.get_item("betas")?;
                    let mut items = vec![m.clone()];
                    for item in old_betas.try_iter()?.skip(1) {
                        items.push(item?);
                    }
                    g.set_item("betas", PyTuple::new(py, items)?)?;
                } else {
                    g.set_item("momentum", &m)?;
                }
                g.set_item("max_momentum", &m)?;
                g.set_item("base_momentum", &b)?;
            }
        }
    }

    base_init(slf, &opt, last_epoch)?;
    slf.setattr("base_lrs", base_lrs)?;
    none(py)
}

fn cyclic_init_scale_fn<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    if !slf.getattr("_scale_fn_custom")?.is_none() {
        return none(r.py());
    }
    let mode: String = slf.getattr("mode")?.extract()?;
    match mode.as_str() {
        "triangular" | "triangular2" => slf.setattr("scale_mode", "cycle")?,
        "exp_range" => slf.setattr("scale_mode", "iterations")?,
        _ => {}
    }
    none(r.py())
}

fn cyclic_scale_fn<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let x = r.required(0)?;
    let custom = slf.getattr("_scale_fn_custom")?;
    if !custom.is_none() {
        return custom.call1((x,));
    }
    let x_val: f64 = x.extract()?;
    let mode: String = slf.getattr("mode")?.extract()?;
    let res = match mode.as_str() {
        "triangular" => 1.0,
        "triangular2" => 1.0 / 2.0f64.powf(x_val - 1.0),
        "exp_range" => {
            let gamma: f64 = slf.getattr("gamma")?.extract()?;
            gamma.powf(x_val)
        }
        _ => 1.0,
    };
    res.into_bound_py_any(r.py())
}

fn cyclic_lr_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract()?;
    let total_size: f64 = slf.getattr("total_size")?.extract()?;
    let step_ratio: f64 = slf.getattr("step_ratio")?.extract()?;
    let (cycle, scale_factor) =
        formulas::cyclic_lr_scale_factor(last_epoch, total_size, step_ratio);
    let scale_mode: String = slf.getattr("scale_mode")?.extract()?;
    let arg = if scale_mode == "cycle" {
        cycle.into_bound_py_any(py)?
    } else {
        last_epoch.into_bound_py_any(py)?
    };

    let base_lrs = slf.getattr("base_lrs")?;
    let max_lrs = slf.getattr("max_lrs")?;
    let lrs = PyList::empty(py);
    for (b, m) in base_lrs.try_iter()?.zip(max_lrs.try_iter()?) {
        let (b, m) = (b?, m?);
        let base_height = m.sub(&b)?.mul(scale_factor)?;
        let scale = slf.call_method1("scale_fn", (&arg,))?;
        lrs.append(b.add(base_height.mul(scale)?)?)?;
    }

    if slf.getattr("cycle_momentum")?.is_truthy()? {
        let use_beta1 = slf.getattr("use_beta1")?.is_truthy()?;
        let base_moms = slf.getattr("base_momentums")?;
        let max_moms = slf.getattr("max_momentums")?;
        let opt = slf.getattr("optimizer")?;
        let groups = opt.getattr("param_groups")?;
        for ((b, m), g) in base_moms.try_iter()?.zip(max_moms.try_iter()?).zip(groups.try_iter()?) {
            let (b, m, g) = (b?, m?, g?);
            let base_height = m.sub(&b)?.mul(scale_factor)?;
            let scale = slf.call_method1("scale_fn", (&arg,))?;
            let mom = m.sub(base_height.mul(scale)?)?;
            if use_beta1 {
                let old_betas = g.get_item("betas")?;
                let mut items = vec![mom];
                for item in old_betas.try_iter()?.skip(1) {
                    items.push(item?);
                }
                g.set_item("betas", PyTuple::new(py, items)?)?;
            } else {
                g.set_item("momentum", mom)?;
            }
        }
    }

    Ok(lrs.into_any())
}

fn cyclic_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let state = lr_scheduler_state_dict(r)?.cast_into::<PyDict>()?;
    let _ = state.del_item("_scale_fn_ref");
    let fn_obj = state.call_method1("pop", ("_scale_fn_custom",))?;
    let fn_type = py.import("types")?.getattr("FunctionType")?;
    if !fn_obj.is_none() && !fn_obj.is_instance(&fn_type)? {
        state.set_item("_scale_fn_custom", fn_obj.getattr("__dict__")?.call_method0("copy")?)?;
    } else {
        state.set_item("_scale_fn_custom", py.None())?;
    }
    Ok(state.into_any())
}

fn cyclic_load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let sd = r.required(0)?.cast_into::<PyDict>()?;
    let fn_state = sd.call_method1("pop", ("_scale_fn_custom",))?;
    slf.getattr("__dict__")?.cast_into::<PyDict>()?.update(sd.as_mapping())?;
    sd.set_item("_scale_fn_custom", &fn_state)?;
    if !fn_state.is_none() {
        slf.getattr("_scale_fn_custom")?
            .getattr("__dict__")?
            .call_method1("update", (fn_state,))?;
    }
    slf.call_method0("_init_scale_fn")?;
    none(r.py())
}

// ---------------------------------------------------------------------------
// OneCycleLR
// ---------------------------------------------------------------------------

fn one_cycle_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let opt = r.required(0)?;
    check_optimizer(&opt)?;
    slf.setattr("optimizer", &opt)?;

    let max_lr = r.required(1)?;
    let total_steps_opt = r.object(2).filter(|v| !v.is_none());
    let epochs_opt = r.object(3).filter(|v| !v.is_none());
    let spe_opt = r.object(4).filter(|v| !v.is_none());

    let total_steps: i64 = if let Some(ts) = total_steps_opt {
        if !ts.is_instance_of::<PyInt>() || ts.is_instance_of::<PyBool>() {
            return Err(PyValueError::new_err(format!(
                "Expected positive integer total_steps, but got {}",
                ts.to_owned()
            )));
        }
        let v: i64 = ts.extract()?;
        if v <= 0 {
            return Err(PyValueError::new_err(format!(
                "Expected positive integer total_steps, but got {v}"
            )));
        }
        v
    } else if let (Some(ep), Some(spe)) = (epochs_opt, spe_opt) {
        if !ep.is_instance_of::<PyInt>()
            || ep.is_instance_of::<PyBool>()
            || ep.extract::<i64>()? <= 0
        {
            return Err(PyValueError::new_err(format!(
                "Expected positive integer epochs, but got {}",
                ep.to_owned()
            )));
        }
        if !spe.is_instance_of::<PyInt>()
            || spe.is_instance_of::<PyBool>()
            || spe.extract::<i64>()? <= 0
        {
            return Err(PyValueError::new_err(format!(
                "Expected positive integer steps_per_epoch, but got {}",
                spe.to_owned()
            )));
        }
        ep.extract::<i64>()? * spe.extract::<i64>()?
    } else {
        return Err(PyValueError::new_err(
            "You must define either total_steps OR (epochs AND steps_per_epoch)",
        ));
    };
    slf.setattr("total_steps", total_steps)?;

    let pct_start_obj = r.object(5);
    let pct_start: f64 = match pct_start_obj {
        None => 0.3,
        Some(v) => {
            if !v.is_instance_of::<PyFloat>() {
                return Err(PyValueError::new_err(format!(
                    "Expected float between 0 and 1 pct_start, but got {}",
                    v.to_owned()
                )));
            }
            let f: f64 = v.extract()?;
            if !(0.0..=1.0).contains(&f) {
                return Err(PyValueError::new_err(format!(
                    "Expected float between 0 and 1 pct_start, but got {f}"
                )));
            }
            f
        }
    };

    let anneal_strategy: String =
        r.object(6).map(|v| v.extract()).transpose()?.unwrap_or_else(|| "cos".to_owned());
    if !matches!(anneal_strategy.as_str(), "cos" | "linear") {
        return Err(PyValueError::new_err(format!(
            "anneal_strategy must be one of 'cos' or 'linear', instead got {anneal_strategy}"
        )));
    }
    slf.setattr("_anneal_func_type", &anneal_strategy)?;

    let cycle_momentum: bool = r.object(7).map(|v| v.is_truthy()).transpose()?.unwrap_or(true);
    let base_momentum =
        r.object(8).map(|v| Ok(v.to_owned())).unwrap_or_else(|| 0.85f64.into_bound_py_any(py))?;
    let max_momentum =
        r.object(9).map(|v| Ok(v.to_owned())).unwrap_or_else(|| 0.95f64.into_bound_py_any(py))?;
    let div_factor: f64 = r.object(10).map(|v| v.extract()).transpose()?.unwrap_or(25.0);
    let final_div_factor: f64 = r.object(11).map(|v| v.extract()).transpose()?.unwrap_or(1e4);
    let three_phase: bool = r.object(12).map(|v| v.is_truthy()).transpose()?.unwrap_or(false);
    let last_epoch: i64 = r.object(13).map(|v| v.extract()).transpose()?.unwrap_or(-1);

    let make_phase =
        |end_step: f64, slr: &str, elr: &str, sm: &str, em: &str| -> PyResult<Bound<'py, PyDict>> {
            let d = PyDict::new(py);
            d.set_item("end_step", end_step)?;
            d.set_item("start_lr", slr)?;
            d.set_item("end_lr", elr)?;
            d.set_item("start_momentum", sm)?;
            d.set_item("end_momentum", em)?;
            Ok(d)
        };
    let phases = if three_phase {
        PyList::new(
            py,
            [
                make_phase(
                    pct_start * total_steps as f64 - 1.0,
                    "initial_lr",
                    "max_lr",
                    "max_momentum",
                    "base_momentum",
                )?,
                make_phase(
                    2.0 * pct_start * total_steps as f64 - 2.0,
                    "max_lr",
                    "initial_lr",
                    "base_momentum",
                    "max_momentum",
                )?,
                make_phase(
                    (total_steps - 1) as f64,
                    "initial_lr",
                    "min_lr",
                    "max_momentum",
                    "max_momentum",
                )?,
            ],
        )?
    } else {
        PyList::new(
            py,
            [
                make_phase(
                    pct_start * total_steps as f64 - 1.0,
                    "initial_lr",
                    "max_lr",
                    "max_momentum",
                    "base_momentum",
                )?,
                make_phase(
                    (total_steps - 1) as f64,
                    "max_lr",
                    "min_lr",
                    "base_momentum",
                    "max_momentum",
                )?,
            ],
        )?
    };
    slf.setattr("_schedule_phases", phases)?;

    let max_lrs = format_param("max_lr", &opt, &max_lr)?;
    if last_epoch == -1 {
        let groups = opt.getattr("param_groups")?;
        for (mlr, g) in max_lrs.iter().zip(groups.try_iter()?) {
            let g = g?;
            let initial_lr = mlr.div(div_factor)?;
            let min_lr = initial_lr.div(final_div_factor)?;
            g.set_item("initial_lr", initial_lr)?;
            g.set_item("max_lr", mlr)?;
            g.set_item("min_lr", min_lr)?;
        }
    }

    slf.setattr("cycle_momentum", cycle_momentum)?;
    if cycle_momentum {
        let defaults = opt.getattr("defaults")?;
        let has_mom = defaults.contains("momentum")?;
        let has_betas = defaults.contains("betas")?;
        if !has_mom && !has_betas {
            return Err(PyValueError::new_err(
                "optimizer must support momentum or beta1 with `cycle_momentum` option enabled",
            ));
        }
        slf.setattr("use_beta1", has_betas)?;
        let max_moms = format_param("max_momentum", &opt, &max_momentum)?;
        let base_moms = format_param("base_momentum", &opt, &base_momentum)?;
        if last_epoch == -1 {
            let groups = opt.getattr("param_groups")?;
            for ((m, b), g) in max_moms.iter().zip(base_moms.iter()).zip(groups.try_iter()?) {
                let g = g?;
                if has_betas {
                    let old_betas = g.get_item("betas")?;
                    let mut items = vec![m.clone()];
                    for item in old_betas.try_iter()?.skip(1) {
                        items.push(item?);
                    }
                    g.set_item("betas", PyTuple::new(py, items)?)?;
                } else {
                    g.set_item("momentum", &m)?;
                }
                g.set_item("max_momentum", &m)?;
                g.set_item("base_momentum", &b)?;
            }
        }
    }

    base_init(slf, &opt, last_epoch)?;
    none(py)
}

fn anneal_py<'py>(
    strategy: &str,
    start: &Bound<'py, PyAny>,
    end: &Bound<'py, PyAny>,
    pct: f64,
) -> PyResult<Object<'py>> {
    let py = start.py();
    if !is_tensor(start) && !is_tensor(end) {
        let s: f64 = start.extract()?;
        let e: f64 = end.extract()?;
        let v = if strategy == "cos" {
            formulas::annealing_cos(s, e, pct)
        } else {
            formulas::annealing_linear(s, e, pct)
        };
        return v.into_bound_py_any(py);
    }
    if strategy == "cos" {
        let cos_out = (std::f64::consts::PI * pct).cos() + 1.0;
        end.add(start.sub(end)?.div(2.0)?.mul(cos_out)?)
    } else {
        end.sub(start)?.mul(pct)?.add(start)
    }
}

fn one_cycle_get_lr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    warn_get_lr_called_within_step(slf)?;
    let step_num: i64 = slf.getattr("last_epoch")?.extract()?;
    let total_steps: i64 = slf.getattr("total_steps")?.extract()?;
    if step_num > total_steps {
        return Err(PyValueError::new_err(format!(
            "Tried to step {step_num} times. The specified number of total steps is {total_steps}"
        )));
    }
    let strategy: String = slf.getattr("_anneal_func_type")?.extract()?;
    let cycle_momentum = slf.getattr("cycle_momentum")?.is_truthy()?;
    let use_beta1 = if cycle_momentum { slf.getattr("use_beta1")?.is_truthy()? } else { false };
    let phases: Vec<Bound<'py, PyDict>> = slf
        .getattr("_schedule_phases")?
        .try_iter()?
        .map(|p| Ok(p?.cast_into::<PyDict>()?))
        .collect::<PyResult<_>>()?;
    let opt = slf.getattr("optimizer")?;
    let lrs = PyList::empty(py);
    for g in opt.getattr("param_groups")?.try_iter()? {
        let g = g?;
        let mut start_step = 0.0f64;
        let mut computed_lr: Option<Object<'py>> = None;
        let mut computed_mom: Option<Object<'py>> = None;
        for (i, phase) in phases.iter().enumerate() {
            let end_step: f64 = phase.as_any().get_item("end_step")?.extract()?;
            if (step_num as f64) <= end_step || i == phases.len() - 1 {
                let pct = (step_num as f64 - start_step) / (end_step - start_step);
                let s_lr = g.get_item(phase.as_any().get_item("start_lr")?)?;
                let e_lr = g.get_item(phase.as_any().get_item("end_lr")?)?;
                computed_lr = Some(anneal_py(&strategy, &s_lr, &e_lr, pct)?);
                if cycle_momentum {
                    let s_m = g.get_item(phase.as_any().get_item("start_momentum")?)?;
                    let e_m = g.get_item(phase.as_any().get_item("end_momentum")?)?;
                    computed_mom = Some(anneal_py(&strategy, &s_m, &e_m, pct)?);
                }
                break;
            }
            start_step = end_step;
        }
        lrs.append(computed_lr.unwrap())?;
        if let Some(mom) = computed_mom {
            if use_beta1 {
                let old_betas = g.get_item("betas")?;
                let mut items = vec![mom];
                for item in old_betas.try_iter()?.skip(1) {
                    items.push(item?);
                }
                g.set_item("betas", PyTuple::new(py, items)?)?;
            } else {
                g.set_item("momentum", mom)?;
            }
        }
    }
    Ok(lrs.into_any())
}

// ---------------------------------------------------------------------------
// SequentialLR & ChainedScheduler
// ---------------------------------------------------------------------------

fn validate_sub_schedulers<'py>(
    class_name: &str,
    optimizer: &Bound<'py, PyAny>,
    schedulers: &Bound<'py, PyAny>,
) -> PyResult<Vec<Object<'py>>> {
    let list: Vec<Object<'_>> = schedulers.try_iter()?.collect::<PyResult<_>>()?;
    if list.is_empty() {
        return Err(PyValueError::new_err(format!(
            "{class_name} expects at least one scheduler, but got no scheduler."
        )));
    }
    for (idx, s) in list.iter().enumerate() {
        if !s.hasattr("optimizer")? {
            return Err(PyTypeError::new_err(format!(
                "{class_name} at index {idx} should have `optimizer` as its attribute."
            )));
        }
        if REDUCE_LR_ON_PLATEAU.has(s) {
            return Err(PyValueError::new_err(format!(
                "{class_name} does not support `ReduceLROnPlateau` scheduler as it requires \
                 additional kwargs to be specified when calling `step`, but got one at index \
                 {idx} in the given schedulers sequence."
            )));
        }
        if !s.getattr("optimizer")?.eq(optimizer)? {
            return Err(PyValueError::new_err(format!(
                "{class_name} expects all schedulers to belong to the same optimizer"
            )));
        }
    }
    Ok(list)
}

fn composite_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let dict = slf.getattr("__dict__")?.cast_into::<PyDict>()?;
    let out = PyDict::new(py);
    for (k, v) in dict.iter() {
        if !k.eq("optimizer")? && !k.eq("_schedulers")? {
            out.set_item(k, v)?;
        }
    }
    let subs = PyList::empty(py);
    for s in slf.getattr("_schedulers")?.try_iter()? {
        subs.append(s?.call_method0("state_dict")?)?;
    }
    out.set_item("_schedulers", subs)?;
    Ok(out.into_any())
}

fn composite_load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let sd = r.required(0)?.cast_into::<PyDict>()?;
    let subs = sd.call_method1("pop", ("_schedulers",))?;
    slf.getattr("__dict__")?.cast_into::<PyDict>()?.update(sd.as_mapping())?;
    sd.set_item("_schedulers", &subs)?;
    let own = slf.getattr("_schedulers")?;
    for (idx, s) in subs.try_iter()?.enumerate() {
        own.get_item(idx)?.call_method1("load_state_dict", (s?,))?;
    }
    none(r.py())
}

fn sequential_lr_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let opt = r.required(0)?;
    let schedulers_arg = r.required(1)?;
    let milestones_arg = r.required(2)?;
    let last_epoch: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(-1);

    let list = validate_sub_schedulers("SequentialLR", &opt, &schedulers_arg)?;
    let milestones: Vec<i64> =
        milestones_arg.try_iter()?.map(|x| x?.extract()).collect::<PyResult<_>>()?;
    if milestones.len() != list.len() - 1 {
        return Err(PyValueError::new_err(format!(
            "Sequential Schedulers expects number of schedulers provided to be one more than the \
             number of milestone points, but got number of schedulers {} and the number of \
             milestones to be equal to {}",
            list.len(),
            milestones.len()
        )));
    }
    slf.setattr("_schedulers", PyList::new(py, &list)?)?;
    slf.setattr("_milestones", PyList::new(py, &milestones)?)?;
    slf.setattr("last_epoch", last_epoch + 1)?;
    slf.setattr("optimizer", &opt)?;

    for g in opt.getattr("param_groups")?.try_iter()? {
        let g = g?;
        update_param_group_val(&g, "lr", &g.get_item("initial_lr")?)?;
    }
    slf.call_method0("recursive_undo")?;
    list[0].call_method0("_initial_step")?;
    slf.setattr("_last_lr", list[0].call_method0("get_last_lr")?)?;
    none(py)
}

fn sequential_recursive_undo<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let target = r.object(0).filter(|v| !v.is_none()).unwrap_or(slf.into());
    if target.hasattr("_schedulers")? {
        for s in target.getattr("_schedulers")?.try_iter()? {
            slf.call_method1("recursive_undo", (s?,))?;
        }
    } else if target.hasattr("last_epoch")? {
        let le: i64 = target.getattr("last_epoch")?.extract()?;
        target.setattr("last_epoch", le - 1)?;
    }
    none(r.py())
}

fn sequential_lr_step<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let last_epoch: i64 = slf.getattr("last_epoch")?.extract::<i64>()? + 1;
    slf.setattr("last_epoch", last_epoch)?;
    let milestones: Vec<i64> =
        slf.getattr("_milestones")?.try_iter()?.map(|x| x?.extract()).collect::<PyResult<_>>()?;
    let idx = milestones.partition_point(|&m| m <= last_epoch);
    let sched = slf.getattr("_schedulers")?.get_item(idx)?;
    if idx > 0 && milestones[idx - 1] == last_epoch {
        sched.call_method1("_update_lr", (0i64,))?;
    } else {
        sched.call_method0("step")?;
    }
    slf.setattr("_last_lr", sched.call_method0("get_last_lr")?)?;
    none(r.py())
}

fn chained_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let schedulers_arg = r.required(0)?;
    let list: Vec<Object<'py>> = schedulers_arg.try_iter()?.collect::<PyResult<_>>()?;
    if list.is_empty() {
        return Err(PyValueError::new_err(
            "ChainedScheduler expects at least one scheduler to be chained, but got no scheduler.",
        ));
    }
    let opt = match r.object(1).filter(|v| !v.is_none()) {
        Some(o) => o.to_owned(),
        None => list[0].getattr("optimizer")?,
    };
    let list = validate_sub_schedulers("ChainedScheduler", &opt, &schedulers_arg)?;
    let last_opt = list.last().unwrap().getattr("optimizer")?;
    slf.setattr("_schedulers", PyList::new(py, &list)?)?;
    slf.setattr("optimizer", &opt)?;
    slf.setattr("_last_lr", param_groups_val_list(&last_opt, "lr")?)?;
    none(py)
}

fn chained_step<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let scheds = slf.getattr("_schedulers")?;
    let mut last_opt = None;
    for s in scheds.try_iter()? {
        let s = s?;
        s.call_method0("step")?;
        last_opt = Some(s.getattr("optimizer")?);
    }
    if let Some(opt) = last_opt {
        slf.setattr("_last_lr", param_groups_val_list(&opt, "lr")?)?;
    }
    none(r.py())
}

// ---------------------------------------------------------------------------
// ReduceLROnPlateau
// ---------------------------------------------------------------------------

fn plateau_init<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let opt = r.required(0)?;
    let mode: String =
        r.object(1).map(|v| v.extract()).transpose()?.unwrap_or_else(|| "min".to_owned());
    let factor: f64 = r.object(2).map(|v| v.extract()).transpose()?.unwrap_or(0.1);
    let patience: i64 = r.object(3).map(|v| v.extract()).transpose()?.unwrap_or(10);
    let threshold: f64 = r.object(4).map(|v| v.extract()).transpose()?.unwrap_or(1e-4);
    let threshold_mode: String =
        r.object(5).map(|v| v.extract()).transpose()?.unwrap_or_else(|| "rel".to_owned());
    let cooldown: i64 = r.object(6).map(|v| v.extract()).transpose()?.unwrap_or(0);
    let min_lr = r.object(7);
    let eps: f64 = r.object(8).map(|v| v.extract()).transpose()?.unwrap_or(1e-8);

    if factor >= 1.0 {
        return Err(PyValueError::new_err("Factor should be < 1.0."));
    }
    slf.setattr("factor", factor)?;
    check_optimizer(&opt)?;
    slf.setattr("optimizer", &opt)?;

    let n = opt.getattr("param_groups")?.len()?;
    match min_lr {
        Some(v) if v.is_instance_of::<PyList>() || v.is_instance_of::<PyTuple>() => {
            if v.len()? != n {
                return Err(PyValueError::new_err(format!(
                    "expected {n} min_lrs, got {}",
                    v.len()?
                )));
            }
            slf.setattr("default_min_lr", py.None())?;
            slf.setattr("min_lrs", PyList::new(py, v.try_iter()?.collect::<PyResult<Vec<_>>>()?)?)?;
        }
        Some(v) => {
            slf.setattr("default_min_lr", v)?;
            slf.setattr("min_lrs", PyList::new(py, vec![v.clone(); n])?)?;
        }
        None => {
            slf.setattr("default_min_lr", 0i64)?;
            slf.setattr("min_lrs", PyList::new(py, vec![0i64; n])?)?;
        }
    }

    slf.setattr("patience", patience)?;
    slf.setattr("cooldown", cooldown)?;
    slf.setattr("eps", eps)?;
    slf.setattr("last_epoch", 0i64)?;
    slf.setattr("_last_lr", param_groups_val_list(&opt, "lr")?)?;
    plateau_init_is_better(slf, &mode, threshold, &threshold_mode)?;
    slf.setattr("best", slf.getattr("mode_worse")?)?;
    slf.setattr("cooldown_counter", 0i64)?;
    slf.setattr("num_bad_epochs", 0i64)?;
    none(py)
}

fn plateau_init_is_better(
    slf: &Bound<'_, PyAny>,
    mode: &str,
    threshold: f64,
    threshold_mode: &str,
) -> PyResult<()> {
    formulas::validate_plateau(0.0, mode, threshold_mode).or_raise()?;
    let worse = if mode == "min" { f64::INFINITY } else { f64::NEG_INFINITY };
    slf.setattr("mode_worse", worse)?;
    slf.setattr("mode", mode)?;
    slf.setattr("threshold", threshold)?;
    slf.setattr("threshold_mode", threshold_mode)?;
    Ok(())
}

fn plateau_step<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let slf = r.self_object();
    let metrics = r.required(0)?;
    // float(metrics) also warns when converting a tensor that requires gradients.
    let current: f64 = py.import("builtins")?.getattr("float")?.call1((metrics,))?.extract()?;
    let epoch = match r.object(1).filter(|v| !v.is_none()) {
        None => slf.getattr("last_epoch")?.extract::<i64>()? + 1,
        Some(e) => {
            warn(py, EPOCH_DEPRECATION_WARNING)?;
            e.extract::<i64>()?
        }
    };
    slf.setattr("last_epoch", epoch)?;

    let best: f64 = slf.getattr("best")?.extract()?;
    let mode: String = slf.getattr("mode")?.extract()?;
    let threshold: f64 = slf.getattr("threshold")?.extract()?;
    let threshold_mode: String = slf.getattr("threshold_mode")?.extract()?;
    let mut num_bad: i64 = slf.getattr("num_bad_epochs")?.extract()?;

    if formulas::plateau_is_better(current, best, &mode, threshold, &threshold_mode) {
        slf.setattr("best", current)?;
        num_bad = 0;
    } else {
        num_bad += 1;
    }

    let mut cooldown_counter: i64 = slf.getattr("cooldown_counter")?.extract()?;
    if cooldown_counter > 0 {
        cooldown_counter -= 1;
        num_bad = 0;
    }
    slf.setattr("cooldown_counter", cooldown_counter)?;
    slf.setattr("num_bad_epochs", num_bad)?;

    let patience: i64 = slf.getattr("patience")?.extract()?;
    if num_bad > patience {
        let opt = slf.getattr("optimizer")?;
        let groups: Vec<Object<'py>> =
            opt.getattr("param_groups")?.try_iter()?.collect::<PyResult<_>>()?;
        let mut min_lrs: Vec<f64> =
            slf.getattr("min_lrs")?.try_iter()?.map(|x| x?.extract()).collect::<PyResult<_>>()?;
        if groups.len() != min_lrs.len() {
            let def = slf.getattr("default_min_lr")?;
            if def.is_none() {
                return Err(PyRuntimeError::new_err(format!(
                    "The number of param groups in the `optimizer` ({}) differs from when \
                     `ReduceLROnPlateau` was initialized ({}), usually due to a new param group \
                     being added to the optimizer.",
                    groups.len(),
                    min_lrs.len()
                )));
            }
            let dv: f64 = def.extract()?;
            min_lrs = vec![dv; groups.len()];
            slf.setattr("min_lrs", PyList::new(py, &min_lrs)?)?;
        }
        let factor: f64 = slf.getattr("factor")?.extract()?;
        let eps: f64 = slf.getattr("eps")?.extract()?;
        for (i, g) in groups.iter().enumerate() {
            let lr_obj = g.get_item("lr")?;
            let old_lr: f64 = if is_tensor(&lr_obj) {
                lr_obj.call_method0("item")?.extract()?
            } else {
                lr_obj.extract()?
            };
            let new_lr = (old_lr * factor).max(min_lrs[i]);
            if old_lr - new_lr > eps {
                update_param_group_val(g, "lr", &new_lr.into_bound_py_any(py)?)?;
            }
        }
        let cooldown: i64 = slf.getattr("cooldown")?.extract()?;
        slf.setattr("cooldown_counter", cooldown)?;
        slf.setattr("num_bad_epochs", 0i64)?;
    }

    let opt = slf.getattr("optimizer")?;
    slf.setattr("_last_lr", param_groups_val_list(&opt, "lr")?)?;
    none(py)
}

fn plateau_in_cooldown<'py>(
    slf: &Bound<'py, PyAny>,
    _: CallArguments<'_, 'py>,
) -> PyResult<Object<'py>> {
    let c: i64 = slf.getattr("cooldown_counter")?.extract()?;
    (c > 0).into_bound_py_any(slf.py())
}

fn plateau_load_state_dict<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    slf.getattr("__dict__")?.cast_into::<PyDict>()?.update(r.required(0)?.cast()?)?;
    let mode: String = slf.getattr("mode")?.extract()?;
    let threshold: f64 = slf.getattr("threshold")?.extract()?;
    let threshold_mode: String = slf.getattr("threshold_mode")?.extract()?;
    plateau_init_is_better(slf, &mode, threshold, &threshold_mode)?;
    none(r.py())
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

fn add_sched<'py>(
    module: &Bound<'py, PyModule>,
    name: &str,
    base: Option<&Bound<'py, PyType>>,
    methods: Vec<&'static Binding>,
) -> PyResult<Bound<'py, PyType>> {
    let class = NewClass { name, module: "torch2rust.optim.lr_scheduler", doc: "", base, methods };
    let ty = class.make(module.py())?;
    module.add(name, &ty)?;
    Ok(ty)
}

pub fn init_classes(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.add("EPOCH_DEPRECATION_WARNING", EPOCH_DEPRECATION_WARNING)?;

    let base = add_sched(
        module,
        "LRScheduler",
        None,
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* optimizer, int64_t last_epoch=-1)"],
                lr_scheduler_init
            ),
            binding!(Class, c"_initial_step", ["_initial_step()"], lr_scheduler_initial_step),
            binding!(Class, c"state_dict", ["state_dict()"], lr_scheduler_state_dict),
            binding!(
                Class,
                c"load_state_dict",
                ["load_state_dict(PyObject* state_dict)"],
                lr_scheduler_load_state_dict
            ),
            binding!(Class, c"get_last_lr", ["get_last_lr()"], lr_scheduler_get_last_lr),
            binding!(Class, c"get_lr", ["get_lr()"], lr_scheduler_get_lr),
            binding!(Class, c"step", ["step(PyObject* epoch=None)"], lr_scheduler_step),
            binding!(
                Class,
                c"_update_lr",
                ["_update_lr(PyObject* epoch=None)"],
                lr_scheduler_update_lr
            ),
        ],
    )?;
    base.setattr("_get_lr_called_within_step", false)?;
    base.setattr("_is_initial", false)?;
    LR_SCHEDULER.set(&base);

    add_sched(module, "_LRScheduler", Some(&base), vec![])?;

    add_sched(
        module,
        "LambdaLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* optimizer, PyObject* lr_lambda, int64_t last_epoch=-1)"],
                lambda_lr_init
            ),
            binding!(Class, c"state_dict", ["state_dict()"], lambda_state_dict),
            binding!(
                Class,
                c"load_state_dict",
                ["load_state_dict(PyObject* state_dict)"],
                lambda_load_state_dict
            ),
            binding!(Class, c"get_lr", ["get_lr()"], lambda_lr_get_lr),
        ],
    )?;

    add_sched(
        module,
        "MultiplicativeLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* optimizer, PyObject* lr_lambda, int64_t last_epoch=-1)"],
                multiplicative_lr_init
            ),
            binding!(Class, c"state_dict", ["state_dict()"], lambda_state_dict),
            binding!(
                Class,
                c"load_state_dict",
                ["load_state_dict(PyObject* state_dict)"],
                lambda_load_state_dict
            ),
            binding!(Class, c"get_lr", ["get_lr()"], multiplicative_lr_get_lr),
        ],
    )?;

    add_sched(
        module,
        "StepLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, int64_t step_size, double gamma=0.1, int64_t last_epoch=-1)"
                ],
                step_lr_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], step_lr_get_lr),
            binding!(Class, c"_get_closed_form_lr", ["_get_closed_form_lr()"], step_lr_closed_form),
        ],
    )?;

    add_sched(
        module,
        "MultiStepLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, PyObject* milestones, double gamma=0.1, int64_t last_epoch=-1)"
                ],
                multi_step_lr_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], multi_step_lr_get_lr),
            binding!(
                Class,
                c"_get_closed_form_lr",
                ["_get_closed_form_lr()"],
                multi_step_lr_closed_form
            ),
        ],
    )?;

    add_sched(
        module,
        "ConstantLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, double factor=0.3333333333333333, int64_t total_iters=5, int64_t last_epoch=-1)"
                ],
                constant_lr_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], constant_lr_get_lr),
            binding!(
                Class,
                c"_get_closed_form_lr",
                ["_get_closed_form_lr()"],
                constant_lr_closed_form
            ),
        ],
    )?;

    add_sched(
        module,
        "LinearLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, double start_factor=0.3333333333333333, double end_factor=1.0, int64_t total_iters=5, int64_t last_epoch=-1)"
                ],
                linear_lr_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], linear_lr_get_lr),
            binding!(
                Class,
                c"_get_closed_form_lr",
                ["_get_closed_form_lr()"],
                linear_lr_closed_form
            ),
        ],
    )?;

    add_sched(
        module,
        "ExponentialLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* optimizer, double gamma, int64_t last_epoch=-1)"],
                exponential_lr_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], exponential_lr_get_lr),
            binding!(
                Class,
                c"_get_closed_form_lr",
                ["_get_closed_form_lr()"],
                exponential_lr_closed_form
            ),
        ],
    )?;

    add_sched(
        module,
        "PolynomialLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, int64_t total_iters=5, double power=1.0, int64_t last_epoch=-1)"
                ],
                polynomial_lr_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], polynomial_lr_get_lr),
            binding!(
                Class,
                c"_get_closed_form_lr",
                ["_get_closed_form_lr()"],
                polynomial_lr_closed_form
            ),
        ],
    )?;

    add_sched(
        module,
        "CosineAnnealingLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, int64_t T_max, double eta_min=0.0, int64_t last_epoch=-1)"
                ],
                cosine_lr_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], cosine_lr_get_lr),
            binding!(
                Class,
                c"_get_closed_form_lr",
                ["_get_closed_form_lr()"],
                cosine_lr_closed_form
            ),
        ],
    )?;

    add_sched(
        module,
        "CosineAnnealingWarmRestarts",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, PyObject* T_0, PyObject* T_mult=1, PyObject* eta_min=0.0, int64_t last_epoch=-1)"
                ],
                warm_restarts_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], warm_restarts_get_lr),
            binding!(Class, c"step", ["step(PyObject* epoch=None)"], warm_restarts_step),
        ],
    )?;

    add_sched(
        module,
        "CyclicLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, PyObject* base_lr, PyObject* max_lr, int64_t step_size_up=2000, PyObject* step_size_down=None, PyObject* mode='triangular', double gamma=1.0, PyObject* scale_fn=None, PyObject* scale_mode='cycle', bool cycle_momentum=True, PyObject* base_momentum=0.8, PyObject* max_momentum=0.9, int64_t last_epoch=-1)"
                ],
                cyclic_lr_init
            ),
            binding!(Class, c"_init_scale_fn", ["_init_scale_fn()"], cyclic_init_scale_fn),
            binding!(Class, c"scale_fn", ["scale_fn(PyObject* x)"], cyclic_scale_fn),
            binding!(Class, c"get_lr", ["get_lr()"], cyclic_lr_get_lr),
            binding!(Class, c"state_dict", ["state_dict()"], cyclic_state_dict),
            binding!(
                Class,
                c"load_state_dict",
                ["load_state_dict(PyObject* state_dict)"],
                cyclic_load_state_dict
            ),
        ],
    )?;

    add_sched(
        module,
        "OneCycleLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, PyObject* max_lr, PyObject* total_steps=None, PyObject* epochs=None, PyObject* steps_per_epoch=None, PyObject* pct_start=0.3, PyObject* anneal_strategy='cos', bool cycle_momentum=True, PyObject* base_momentum=0.85, PyObject* max_momentum=0.95, double div_factor=25.0, double final_div_factor=10000.0, bool three_phase=False, int64_t last_epoch=-1)"
                ],
                one_cycle_init
            ),
            binding!(Class, c"get_lr", ["get_lr()"], one_cycle_get_lr),
        ],
    )?;

    add_sched(
        module,
        "SequentialLR",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, PyObject* schedulers, PyObject* milestones, int64_t last_epoch=-1)"
                ],
                sequential_lr_init
            ),
            binding!(
                Class,
                c"recursive_undo",
                ["recursive_undo(PyObject* sched=None)"],
                sequential_recursive_undo
            ),
            binding!(Class, c"step", ["step()"], sequential_lr_step),
            binding!(Class, c"state_dict", ["state_dict()"], composite_state_dict),
            binding!(
                Class,
                c"load_state_dict",
                ["load_state_dict(PyObject* state_dict)"],
                composite_load_state_dict
            ),
        ],
    )?;

    add_sched(
        module,
        "ChainedScheduler",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                ["__init__(PyObject* schedulers, PyObject* optimizer=None)"],
                chained_init
            ),
            binding!(Class, c"step", ["step()"], chained_step),
            binding!(Class, c"state_dict", ["state_dict()"], composite_state_dict),
            binding!(
                Class,
                c"load_state_dict",
                ["load_state_dict(PyObject* state_dict)"],
                composite_load_state_dict
            ),
        ],
    )?;

    let plateau = add_sched(
        module,
        "ReduceLROnPlateau",
        Some(&base),
        vec![
            binding!(
                Class,
                c"__init__",
                [
                    "__init__(PyObject* optimizer, PyObject* mode='min', double factor=0.1, int64_t patience=10, double threshold=0.0001, PyObject* threshold_mode='rel', int64_t cooldown=0, PyObject* min_lr=0, double eps=1e-8)"
                ],
                plateau_init
            ),
            binding!(
                Class,
                c"step",
                ["step(PyObject* metrics, PyObject* epoch=None)"],
                plateau_step
            ),
            binding!(
                Class,
                c"load_state_dict",
                ["load_state_dict(PyObject* state_dict)"],
                plateau_load_state_dict
            ),
            binding!(Class, c"_in_cooldown", ["_in_cooldown()"], any plateau_in_cooldown),
        ],
    )?;
    let prop =
        py.import("builtins")?.getattr("property")?.call1((plateau.getattr("_in_cooldown")?,))?;
    plateau.setattr("in_cooldown", prop)?;
    REDUCE_LR_ON_PLATEAU.set(&plateau);

    Ok(())
}
