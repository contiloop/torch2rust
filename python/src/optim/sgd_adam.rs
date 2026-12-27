// SPDX-License-Identifier: BSD-3-Clause

//! Bind standalone optimizer functions to their caller's tensor lists.

use crate::binding::{Object, binding};
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, is_tensor, wrap};
use crate::utils::python_arg_parser::PythonArgs;
use crate::utils::python_numbers::unpack_double;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use torch2rust::Tensor;
use torch2rust::optim::{AdamBuffers, AdamOpts, GradScale, SGDOpts};
use torch2rust_optim::adam::{AdamTensors, try_adam_with_tensors};
use torch2rust_optim::sgd::try_sgd_with_lr;

fn sgd<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let params: Vec<Tensor> = r.get(0)?;
    let grads: Vec<Tensor> = r.get(1)?;
    let list = r.required(2)?;
    let mut buffers = Vec::new();
    for item in list.try_iter()? {
        let item = item?;
        let buffer = if item.is_none() {
            None
        } else {
            Some(
                as_tensor(&item)
                    .ok_or_else(|| PyTypeError::new_err("expected a tensor or None"))?
                    .shallow_clone(),
            )
        };
        buffers.push(buffer);
    }
    let sparse = r.get(3)?;
    let lr = r.required(10)?;
    let tensor_lr = as_tensor(&lr);
    let opts = SGDOpts {
        foreach: r.get(4)?,
        fused: r.get(5)?,
        weight_decay: r.get(8)?,
        momentum: r.get(9)?,
        lr: unpack_double(&lr)?,
        dampening: r.get(11)?,
        nesterov: r.get(12)?,
        maximize: r.get(13)?,
        ..Default::default()
    };
    let scale = r.optional_tensor(6)?;
    let inf = r.optional_tensor(7)?;
    without_gil(py, || {
        try_sgd_with_lr(
            &params,
            &grads,
            &mut buffers,
            opts,
            sparse,
            GradScale { grad_scale: scale.as_deref(), found_inf: inf.as_deref() },
            tensor_lr,
        )
    })?;
    for (i, buf) in buffers.into_iter().enumerate() {
        if let Some(buf) = buf
            && list.get_item(i)?.is_none()
        {
            list.set_item(i, wrap(py, buf)?)?;
        }
    }
    Ok(py.None().into_bound(py))
}

fn adam<'py, const DECOUPLED: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let py = r.py();
    let params: Vec<Tensor> = r.get(0)?;
    let grads: Vec<Tensor> = r.get(1)?;
    let averages: Vec<Tensor> = r.get(2)?;
    let squares: Vec<Tensor> = r.get(3)?;
    let maxima: Vec<Tensor> = r.get(4)?;
    let mut steps = Vec::new();
    for item in r.required(5)?.try_iter()? {
        let item = item?;
        let step = as_tensor(&item).ok_or_else(|| {
            PyRuntimeError::new_err(
                "API has changed, `state_steps` argument must contain a list of singleton tensors",
            )
        })?;
        steps.push(step.shallow_clone());
    }
    let foreach: Option<bool> = r.get(6)?;
    let capturable: bool = r.get(7)?;
    let differentiable = r.get(8)?;
    let fused: Option<bool> = r.get(9)?;
    let scale = r.optional_tensor(10)?;
    let inf = r.optional_tensor(11)?;
    let base = if DECOUPLED { 13 } else { 14 };
    let rate = r.required(base + 3)?;
    let beta1 = r.required(base + 1)?;
    let beta2 = r.required(base + 2)?;
    if !params.is_empty() && foreach == Some(true) && fused != Some(true) && !capturable {
        if is_tensor(&rate) {
            return Err(PyRuntimeError::new_err(
                "lr as a Tensor is not supported for capturable=False and foreach=True",
            ));
        }
        for (name, beta) in [("beta1", &beta1), ("beta2", &beta2)] {
            if is_tensor(beta) {
                return Err(PyValueError::new_err(format!(
                    "{name} as a Tensor is not supported for capturable=False and foreach=True"
                )));
            }
        }
    }
    let opts = AdamOpts {
        foreach,
        capturable,
        differentiable,
        fused,
        decoupled_weight_decay: DECOUPLED || r.get::<bool>(13)?,
        amsgrad: r.get(base)?,
        betas: (unpack_double(&beta1)?, unpack_double(&beta2)?),
        lr: unpack_double(&rate)?,
        weight_decay: r.get(base + 4)?,
        eps: r.get(base + 5)?,
        maximize: r.get(base + 6)?,
    };
    let tensors =
        AdamTensors { lr: as_tensor(&rate), beta1: as_tensor(&beta1), beta2: as_tensor(&beta2) };
    let buffers = AdamBuffers {
        exp_avgs: &averages,
        exp_avg_sqs: &squares,
        max_exp_avg_sqs: &maxima,
        state_steps: &steps,
    };
    without_gil(py, || {
        try_adam_with_tensors(
            &params,
            &grads,
            buffers,
            opts,
            GradScale { grad_scale: scale.as_deref(), found_inf: inf.as_deref() },
            tensors,
        )
    })?;
    Ok(py.None().into_bound(py))
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    for binding in [
        binding!(
            Torch,
            c"sgd",
            [
                "sgd(TensorList params, TensorList d_p_list, PyObject* momentum_buffer_list, bool has_sparse_grad=False, bool? foreach=None, bool? fused=None, Tensor? grad_scale=None, Tensor? found_inf=None, *, double weight_decay, double momentum, PyObject* lr, double dampening, bool nesterov, bool maximize)"
            ],
            sgd
        ),
        binding!(
            Torch,
            c"adam",
            [
                "adam(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs, TensorList max_exp_avg_sqs, PyObject* state_steps, bool? foreach=None, bool capturable=False, bool differentiable=False, bool? fused=None, Tensor? grad_scale=None, Tensor? found_inf=None, bool has_complex=False, bool decoupled_weight_decay=False, *, bool amsgrad, PyObject* beta1, PyObject* beta2, PyObject* lr, double weight_decay, double eps, bool maximize)"
            ],
            adam::<false>
        ),
        binding!(
            Torch,
            c"adamw",
            [
                "adamw(TensorList params, TensorList grads, TensorList exp_avgs, TensorList exp_avg_sqs, TensorList max_exp_avg_sqs, PyObject* state_steps, bool? foreach=None, bool capturable=False, bool differentiable=False, bool? fused=None, Tensor? grad_scale=None, Tensor? found_inf=None, bool has_complex=False, *, bool amsgrad, PyObject* beta1, PyObject* beta2, PyObject* lr, double weight_decay, double eps, bool maximize)"
            ],
            adam::<true>
        ),
    ] {
        let file = format!("torch2rust.optim.{}", binding.name());
        module.add(binding.name(), binding.function(module.py(), &file)?)?;
    }
    Ok(())
}
