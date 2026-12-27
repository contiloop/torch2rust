// SPDX-License-Identifier: BSD-3-Clause

//! Functional optimizer calls borrow the caller's buffers and leave parameter.grad alone.

use crate::binding::{Object, binding};
use crate::exceptions::{OrRaise, without_gil};
use crate::python_variable::as_tensor;
use crate::utils::python_arg_parser::PythonArgs;
use crate::utils::python_numbers::unpack_double;
use pyo3::exceptions::{PyAssertionError, PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use torch2rust::optim::{
    ASGDOpts, AdafactorOpts, AdamaxOpts, MuonOpts, NAdamOpts, RAdamOpts, RpropOpts,
};
use torch2rust::{Dict, IValue, Tensor};
use torch2rust_optim::Algorithm;
use torch2rust_optim::adam::AdamTensors;
use torch2rust_optim::optimizer::{Entry, ParamState};

pub(super) mod adaptive;

fn apply<'py, A: Algorithm>(
    r: &PythonArgs<'_, 'py>,
    opts: A,
    keys: &[&str],
) -> PyResult<Object<'py>> {
    apply_with(r, opts, keys, A::update)
}

fn apply_with<'py, A: Algorithm>(
    r: &PythonArgs<'_, 'py>,
    opts: A,
    keys: &[&str],
    update: impl FnOnce(&A, &mut [Entry<A::State>]) -> torch2rust::Result<()> + Send,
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
        .map(|(i, &key)| {
            if key.is_empty() {
                Ok(Vec::new())
            } else if key == "mu_product" {
                scalars(i + 2, "mu_products")
            } else {
                r.get(i + 2)
            }
        })
        .collect::<PyResult<_>>()?;
    buffers.push(steps);
    if grads.len() < params.len()
        || keys
            .iter()
            .copied()
            .chain(["step"])
            .zip(&buffers)
            .any(|(k, b)| !k.is_empty() && b.len() < params.len())
    {
        return Err(PyIndexError::new_err("list index out of range"));
    }
    without_gil(r.py(), || {
        let mut states = Vec::with_capacity(params.len());
        for i in 0..params.len() {
            let mut dict = Dict::with_capacity(buffers.len());
            for (key, values) in keys.iter().copied().chain(["step"]).zip(&buffers) {
                if !key.is_empty() {
                    dict.insert(key, &values[i]);
                }
            }
            states.push(Some(A::State::from_own_dict(&dict)?));
        }
        run_with(opts, &params, grads, &mut states, update)
    })?;
    Ok(r.py().None().into_bound(r.py()))
}

fn run<A: Algorithm>(
    opts: A,
    params: &[Tensor],
    grads: Vec<Tensor>,
    states: &mut [Option<A::State>],
) -> torch2rust_c10::Result<()> {
    run_with(opts, params, grads, states, A::update)
}

fn run_with<A: Algorithm>(
    opts: A,
    params: &[Tensor],
    grads: Vec<Tensor>,
    states: &mut [Option<A::State>],
    update: impl FnOnce(&A, &mut [Entry<A::State>]) -> torch2rust::Result<()>,
) -> torch2rust::Result<()> {
    let mut entries: Vec<_> = params
        .iter()
        .zip(grads)
        .zip(states)
        .map(|((param, grad), state)| Entry { param, grad, state })
        .collect();
    update(&opts, &mut entries)
}

fn adafactor<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let params: Vec<Tensor> = r.get(0)?;
    let grads: Vec<Tensor> = r.get(1)?;
    let mut states = vec![Dict::new(); params.len()];
    if grads.len() < params.len() {
        return Err(PyIndexError::new_err("list index out of range"));
    }
    for (index, key) in [(5, "step"), (2, "row_var"), (3, "col_var"), (4, "variance")] {
        let values = r.required(index)?;
        for (i, state) in states.iter_mut().enumerate() {
            let value = values.get_item(i)?;
            if let Some(t) = as_tensor(&value) {
                state.insert(key, t);
            } else if key == "step" {
                return Err(PyRuntimeError::new_err(
                    "`state_steps` argument must contain a list of singleton tensors",
                ));
            } else if !value.is_none() {
                return Err(PyTypeError::new_err("expected a tensor or None"));
            }
        }
    }
    if !r.is_none(7) || !r.is_none(8) {
        return Err(PyAssertionError::new_err(
            "Grad scaling should occur outside of optimizer.step()",
        ));
    }
    for (state, grad) in states.iter().zip(&grads) {
        if grad.dim() > 1 && (!state.contains_key("row_var") || !state.contains_key("col_var")) {
            return Err(PyAssertionError::new_err(
                "row_var and col_var should be defined when grad is multidimensional",
            ));
        }
        if grad.dim() <= 1 && !state.contains_key("variance") {
            return Err(PyAssertionError::new_err(
                "variance should be defined when grad is a vector",
            ));
        }
    }
    let opts = AdafactorOpts {
        foreach: r.get(6)?,
        d: r.get(10)?,
        lr: r.get(11)?,
        beta2_decay: r.get(12)?,
        weight_decay: r.get(13)?,
        eps: (r.get(14)?, r.get(15)?),
        maximize: r.get(16)?,
    };
    let outcome = without_gil(r.py(), || {
        let mut buffers = Vec::with_capacity(states.len());
        for state in &states {
            buffers.push(Some(<AdafactorOpts as Algorithm>::State::from_own_dict(state)?));
        }
        Ok(run(opts, &params, grads, &mut buffers))
    })?;
    super::algorithms::finish_step::<AdafactorOpts>(outcome)?;
    Ok(r.py().None().into_bound(r.py()))
}

fn muon<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if r.truth(3)? {
        return Err(PyRuntimeError::new_err("Foreach is not supported for Muon yet"));
    }
    if r.truth(12)? {
        return Err(PyValueError::new_err("Complex parameters are not supported"));
    }
    let params: Vec<Tensor> = r.get(0)?;
    let grads: Vec<Tensor> = r.get(1)?;
    let buffers: Vec<Tensor> = r.get(2)?;
    if grads.len() < params.len() || buffers.len() < params.len() {
        return Err(PyIndexError::new_err("list index out of range"));
    }
    let mut dict = Dict::new();
    dict.insert("lr", r.get::<f64>(4)?);
    dict.insert("weight_decay", r.get::<f64>(5)?);
    dict.insert("momentum", r.get::<f64>(6)?);
    dict.insert("nesterov", r.get::<bool>(7)?);
    dict.insert(
        "ns_coefficients",
        super::algorithms::option_value("ns_coefficients", &r.required(8)?)?,
    );
    dict.insert("ns_steps", r.get::<i64>(9)?);
    dict.insert("eps", r.get::<f64>(10)?);
    dict.insert("adjust_lr_fn", r.get::<Option<String>>(11)?);
    let opts = MuonOpts::from_dict(&dict).or_raise()?;
    let outcome = without_gil(r.py(), || {
        let mut states = Vec::with_capacity(buffers.len());
        for buf in buffers {
            let values = Dict::from([("momentum_buffer", IValue::from(buf))]);
            states.push(Some(<MuonOpts as Algorithm>::State::from_own_dict(&values)?));
        }
        Ok(run(opts, &params, grads, &mut states))
    })?;
    super::algorithms::finish_step::<MuonOpts>(outcome)?;
    Ok(r.py().None().into_bound(r.py()))
}

// Keep differentiable arguments alive through the optimizer update. Scalar
// arguments still use the ordinary path and its original rounding behavior.
fn hyperparameters<'a>(
    beta1: &'a Bound<'_, PyAny>,
    beta2: &'a Bound<'_, PyAny>,
    lr: &'a Bound<'_, PyAny>,
) -> AdamTensors<'a> {
    AdamTensors {
        lr: as_tensor(lr).filter(|t| t.requires_grad()),
        beta1: as_tensor(beta1).filter(|t| t.requires_grad()),
        beta2: as_tensor(beta2).filter(|t| t.requires_grad()),
    }
}

fn adamax<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let beta1 = r.required(11)?;
    let beta2 = r.required(12)?;
    let lr = r.required(13)?;
    let tensors = hyperparameters(&beta1, &beta2, &lr);
    let opts = AdamaxOpts {
        foreach: r.get(5)?,
        maximize: r.get(6)?,
        differentiable: r.get(7)?,
        capturable: r.get(8)?,
        eps: r.get(10)?,
        betas: (unpack_double(&beta1)?, unpack_double(&beta2)?),
        lr: unpack_double(&lr)?,
        weight_decay: r.get(14)?,
    };
    apply_with(r, opts, &["exp_avg", "exp_inf"], |opts, entries| {
        opts.try_update_with_tensors(entries, tensors)
    })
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
    let beta1 = r.required(12)?;
    let beta2 = r.required(13)?;
    let lr = r.required(14)?;
    let tensors = hyperparameters(&beta1, &beta2, &lr);
    let opts = NAdamOpts {
        decoupled_weight_decay: r.get(6)?,
        foreach: r.get(7)?,
        capturable: r.get(8)?,
        differentiable: r.get(9)?,
        maximize: r.get(11)?,
        betas: (unpack_double(&beta1)?, unpack_double(&beta2)?),
        lr: unpack_double(&lr)?,
        weight_decay: r.get(15)?,
        momentum_decay: r.get(16)?,
        eps: r.get(17)?,
    };
    apply_with(r, opts, &["exp_avg", "exp_avg_sq", "mu_product"], |opts, entries| {
        opts.try_update_with_tensors(entries, tensors)
    })
}

fn radam<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let beta1 = r.required(11)?;
    let beta2 = r.required(12)?;
    let lr = r.required(13)?;
    let tensors = hyperparameters(&beta1, &beta2, &lr);
    let opts = RAdamOpts {
        decoupled_weight_decay: r.get(5)?,
        foreach: r.get(6)?,
        differentiable: r.get(7)?,
        capturable: r.get(8)?,
        maximize: r.get(10)?,
        betas: (unpack_double(&beta1)?, unpack_double(&beta2)?),
        lr: unpack_double(&lr)?,
        weight_decay: r.get(14)?,
        eps: r.get(15)?,
    };
    apply_with(r, opts, &["exp_avg", "exp_avg_sq"], |opts, entries| {
        opts.try_update_with_tensors(entries, tensors)
    })
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    adaptive::init(module)?;
    for binding in [
        binding!(
            Torch,
            c"adafactor",
            [
                "adafactor(TensorList params, TensorList grads, PyObject* row_vars, PyObject* col_vars, PyObject* variances, PyObject* state_steps, bool? foreach=None, Tensor? grad_scale=None, Tensor? found_inf=None, bool has_complex=False, *, double d, double lr, double beta2_decay, double weight_decay, double? eps1, double eps2, bool maximize)"
            ],
            adafactor
        ),
        binding!(
            Torch,
            c"muon",
            [
                "muon(TensorList params, TensorList grads, TensorList muon_momentum_bufs, *, bool? foreach=None, double lr, double weight_decay, double momentum, bool nesterov, PyObject* ns_coefficients, int64_t ns_steps, double eps, std::string? adjust_lr_fn, bool has_complex)"
            ],
            muon
        ),
        binding!(
            Torch,
            c"nadam",
            [
                "nadam(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs, PyObject* mu_products, PyObject* state_steps, bool decoupled_weight_decay=False, bool? foreach=None, bool capturable=False, bool differentiable=False, bool has_complex=False, bool maximize=False, *, PyObject* beta1, PyObject* beta2, PyObject* lr, double weight_decay, double momentum_decay, double eps)"
            ],
            nadam
        ),
        binding!(
            Torch,
            c"radam",
            [
                "radam(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs, PyObject* state_steps, bool decoupled_weight_decay=False, bool? foreach=None, bool differentiable=False, bool capturable=False, bool has_complex=False, bool maximize=False, *, PyObject* beta1, PyObject* beta2, PyObject* lr, double weight_decay, double eps)"
            ],
            radam
        ),
        binding!(
            Torch,
            c"adamax",
            [
                "adamax(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_infs, PyObject* state_steps, bool? foreach=None, bool maximize=False, bool differentiable=False, bool capturable=False, bool has_complex=False, *, double eps, PyObject* beta1, PyObject* beta2, PyObject* lr, double weight_decay)"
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
        let prefix = if matches!(binding.name(), "adafactor" | "muon") { "_" } else { "" };
        let file = format!("torch2rust.optim.{prefix}{}", binding.name());
        module.add(binding.name(), binding.function(module.py(), &file)?)?;
    }
    Ok(())
}
