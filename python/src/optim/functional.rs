// SPDX-License-Identifier: BSD-3-Clause

//! Functional optimizer calls borrow the caller's buffers and leave parameter.grad alone.

use crate::binding::{Object, binding};
use crate::exceptions::without_gil;
use crate::python_variable::as_tensor;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;
use torch2rust::optim::{ASGDOpts, AdamaxOpts, RpropOpts};
use torch2rust::{Dict, Tensor};
use torch2rust_optim::Algorithm;
use torch2rust_optim::optimizer::{Entry, ParamState};

fn apply<'py, A: Algorithm>(
    r: &PythonArgs<'_, 'py>,
    opts: A,
    keys: &[&str],
) -> PyResult<Object<'py>> {
    let params: Vec<Tensor> = r.get(0)?;
    let grads: Vec<Tensor> = r.get(1)?;
    let mut buffers: Vec<Vec<Tensor>> =
        (2..keys.len() + 2).map(|i| r.get(i)).collect::<PyResult<_>>()?;
    let mut steps = Vec::new();
    for item in r.required(keys.len() + 2)?.try_iter()? {
        let item = item?;
        let step = as_tensor(&item).ok_or_else(|| {
            PyRuntimeError::new_err(
                "API has changed, `state_steps` argument must contain a list of singleton tensors",
            )
        })?;
        steps.push(step.shallow_clone());
    }
    buffers.push(steps);
    if grads.len() < params.len() || buffers.iter().any(|b| b.len() < params.len()) {
        return Err(PyIndexError::new_err("list index out of range"));
    }
    without_gil(r.py(), || {
        let mut states = Vec::with_capacity(params.len());
        for i in 0..params.len() {
            let mut dict = Dict::with_capacity(buffers.len());
            for (key, values) in keys.iter().copied().chain(["step"]).zip(&buffers) {
                dict.insert(key, &values[i]);
            }
            states.push(Some(A::State::from_own_dict(&dict)?));
        }
        let mut entries: Vec<_> = params
            .iter()
            .zip(grads)
            .zip(&mut states)
            .map(|((param, grad), state)| Entry { param, grad, state })
            .collect();
        opts.update(&mut entries)
    })?;
    Ok(r.py().None().into_bound(r.py()))
}

fn adamax<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = AdamaxOpts {
        foreach: r.get(5)?,
        maximize: r.get(6)?,
        differentiable: r.get(7)?,
        capturable: r.get(8)?,
        eps: r.get(10)?,
        betas: (r.get(11)?, r.get(12)?),
        lr: r.get(13)?,
        weight_decay: r.get(14)?,
    };
    apply(r, opts, &["exp_avg", "exp_inf"])
}

fn asgd<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = ASGDOpts {
        foreach: r.get(6)?,
        maximize: r.get(7)?,
        differentiable: r.get(8)?,
        capturable: r.get(9)?,
        lambd: r.get(11)?,
        lr: r.get(12)?,
        t0: r.get(13)?,
        alpha: r.get(14)?,
        weight_decay: r.get(15)?,
    };
    apply(r, opts, &["ax", "mu", "eta"])
}

fn rprop<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = RpropOpts {
        foreach: r.get(5)?,
        capturable: r.get(6)?,
        maximize: r.get(7)?,
        differentiable: r.get(8)?,
        step_sizes: (r.get(10)?, r.get(11)?),
        etas: (r.get(12)?, r.get(13)?),
        ..Default::default()
    };
    apply(r, opts, &["prev", "step_size"])
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    for binding in [
        binding!(
            Torch,
            c"adamax",
            [
                "adamax(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_infs, PyObject* state_steps, bool? foreach=None, bool maximize=False, bool differentiable=False, bool capturable=False, bool has_complex=False, *, double eps, double beta1, double beta2, double lr, double weight_decay)"
            ],
            adamax
        ),
        binding!(
            Torch,
            c"asgd",
            [
                "asgd(TensorList params, TensorList grads, TensorList axs, TensorList mus, TensorList etas, PyObject* state_steps, bool? foreach=None, bool maximize=False, bool differentiable=False, bool capturable=False, bool has_complex=False, *, double lambd, double lr, double t0, double alpha, double weight_decay)"
            ],
            asgd
        ),
        binding!(
            Torch,
            c"rprop",
            [
                "rprop(TensorList params, TensorList grads, TensorList prevs, TensorList step_sizes, PyObject* state_steps, bool? foreach=None, bool capturable=False, bool maximize=False, bool differentiable=False, bool has_complex=False, *, double step_size_min, double step_size_max, double etaminus, double etaplus)"
            ],
            rprop
        ),
    ] {
        let file = format!("torch2rust.optim.{}", binding.name());
        module.add(binding.name(), binding.function(module.py(), &file)?)?;
    }
    Ok(())
}
