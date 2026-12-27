// SPDX-License-Identifier: BSD-3-Clause

use super::{apply, apply_with};
use crate::binding::{Object, binding};
use crate::exceptions::without_gil;
use crate::optim::optimizer::{param_groups, params_of};
use crate::python_variable::as_tensor;
use crate::utils::data::share_storage;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use torch2rust::optim::{AdadeltaOpts, AdagradOpts, RMSpropOpts};

pub(crate) fn share_memory<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let slf = r.self_object();
    let state = slf.getattr("state")?;
    for group in param_groups(slf)? {
        for param in params_of(&group)? {
            let sum = state.get_item(param)?.get_item("sum")?;
            let tensor =
                as_tensor(&sum).ok_or_else(|| PyTypeError::new_err("expected a Tensor for sum"))?;
            without_gil(r.py(), || share_storage(tensor))?;
        }
    }
    Ok(r.py().None().into_bound(r.py()))
}

fn adadelta<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = AdadeltaOpts {
        capturable: r.get(5)?,
        foreach: r.get(6)?,
        differentiable: r.get(7)?,
        lr: r.get(9)?,
        rho: r.get(10)?,
        eps: r.get(11)?,
        weight_decay: r.get(12)?,
        maximize: r.get(13)?,
    };
    apply(r, opts, &["square_avg", "acc_delta"])
}

fn rmsprop<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = RMSpropOpts {
        foreach: r.get(6)?,
        maximize: r.get(7)?,
        differentiable: r.get(8)?,
        capturable: r.get(9)?,
        lr: r.get(11)?,
        alpha: r.get(12)?,
        eps: r.get(13)?,
        weight_decay: r.get(14)?,
        momentum: r.get(15)?,
        centered: r.get(16)?,
    };
    let avg = if opts.centered { "grad_avg" } else { "" };
    let buf = if opts.momentum > 0.0 { "momentum_buffer" } else { "" };
    apply(r, opts, &["square_avg", avg, buf])
}

fn adagrad<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let fused = r.get::<Option<bool>>(4)?;
    let scale = r.optional_tensor(5)?;
    let overflow = r.optional_tensor(6)?;
    let differentiable = r.get(9)?;
    let foreach = r.get(8)?;
    let opts = AdagradOpts {
        fused,
        foreach: if fused == Some(true) { Some(false) } else { foreach },
        differentiable,
        lr: r.get(11)?,
        weight_decay: r.get(12)?,
        lr_decay: r.get(13)?,
        eps: r.get(14)?,
        maximize: r.get(15)?,
        ..Default::default()
    };
    let unsupported = r.get::<bool>(7)? || r.get::<bool>(10)?;
    if fused == Some(true) && unsupported && r.required(0)?.len()? != 0 {
        return Err(PyRuntimeError::new_err(
            "`fused` does not support sparse grad or complex param",
        ));
    }
    apply_with::<AdagradOpts>(r, &["sum"], |entries| {
        if entries.is_empty() && fused == Some(true) {
            return Ok(());
        }
        opts.try_update_scaled(entries, scale.as_deref(), overflow.as_deref())
    })
}

pub(super) fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    for f in [
        binding!(
            Torch,
            c"adadelta",
            [
                "adadelta(TensorList params, TensorList grads, TensorList square_avgs, TensorList acc_deltas, PyObject* state_steps, bool capturable=False, bool? foreach=None, bool differentiable=False, bool has_complex=False, *, double lr, double rho, double eps, double weight_decay, bool maximize)"
            ],
            adadelta
        ),
        binding!(
            Torch,
            c"rmsprop",
            [
                "rmsprop(TensorList params, TensorList grads, TensorList square_avgs, TensorList grad_avgs, TensorList momentum_buffer_list, PyObject* state_steps, bool? foreach=None, bool maximize=False, bool differentiable=False, bool capturable=False, bool has_complex=False, *, double lr, double alpha, double eps, double weight_decay, double momentum, bool centered)"
            ],
            rmsprop
        ),
        binding!(
            Torch,
            c"adagrad",
            [
                "adagrad(TensorList params, TensorList grads, TensorList state_sums, PyObject* state_steps, bool? fused=None, Tensor? grad_scale=None, Tensor? found_inf=None, bool has_sparse_grad=False, bool? foreach=None, bool differentiable=False, bool has_complex=False, *, double lr, double weight_decay, double lr_decay, double eps, bool maximize)"
            ],
            adagrad
        ),
    ] {
        let file = format!("torch2rust.optim.{}", f.name());
        module.add(f.name(), f.function(module.py(), &file)?)?;
    }
    Ok(())
}
