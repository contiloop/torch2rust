// SPDX-License-Identifier: BSD-3-Clause

//! Functional optimizer calls borrow the caller's buffers and leave parameter.grad alone.

use crate::binding::{Object, binding};
use crate::exceptions::without_gil;
use crate::python_variable::as_tensor;
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{PyIndexError, PyRuntimeError};
use pyo3::prelude::*;
use torch2rust::optim::{ASGDOpts, AdamaxOpts, NAdamOpts, RAdamOpts, RpropOpts};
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
    let scalars = |index: usize, name: &str| -> PyResult<Vec<Tensor>> {
        let mut steps = Vec::new();
        for item in r.required(index)?.try_iter()? {
            let item = item?;
            let step = as_tensor(&item).ok_or_else(|| {
                PyRuntimeError::new_err(format!(
                    "API has changed, `{name}` argument must contain a list of singleton tensors"
                ))
            })?;
            steps.push(step.shallow_clone());
        }
        Ok(steps)
    };
    let steps = scalars(keys.len() + 2, "state_steps")?;
    let mut buffers: Vec<Vec<Tensor>> = keys
        .iter()
        .enumerate()
        .map(
            |(i, &key)| {
                if key == "mu_product" { scalars(i + 2, "mu_products") } else { r.get(i + 2) }
            },
        )
        .collect::<PyResult<_>>()?;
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

fn nadam<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = NAdamOpts {
        decoupled_weight_decay: r.get(6)?,
        foreach: r.get(7)?,
        capturable: r.get(8)?,
        differentiable: r.get(9)?,
        maximize: r.get(11)?,
        betas: (r.get(12)?, r.get(13)?),
        lr: r.get(14)?,
        weight_decay: r.get(15)?,
        momentum_decay: r.get(16)?,
        eps: r.get(17)?,
    };
    apply(r, opts, &["exp_avg", "exp_avg_sq", "mu_product"])
}

fn radam<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = RAdamOpts {
        decoupled_weight_decay: r.get(5)?,
        foreach: r.get(6)?,
        differentiable: r.get(7)?,
        capturable: r.get(8)?,
        maximize: r.get(10)?,
        betas: (r.get(11)?, r.get(12)?),
        lr: r.get(13)?,
        weight_decay: r.get(14)?,
        eps: r.get(15)?,
    };
    apply(r, opts, &["exp_avg", "exp_avg_sq"])
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    for binding in [
        binding!(
            Torch,
            c"nadam",
            [
                "nadam(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs, PyObject* mu_products, PyObject* state_steps, bool decoupled_weight_decay=False, bool? foreach=None, bool capturable=False, bool differentiable=False, bool has_complex=False, bool maximize=False, *, double beta1, double beta2, double lr, double weight_decay, double momentum_decay, double eps)"
            ],
            nadam
        ),
        binding!(
            Torch,
            c"radam",
            [
                "radam(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs, PyObject* state_steps, bool decoupled_weight_decay=False, bool? foreach=None, bool differentiable=False, bool capturable=False, bool has_complex=False, bool maximize=False, *, double beta1, double beta2, double lr, double weight_decay, double eps)"
            ],
            radam
        ),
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
