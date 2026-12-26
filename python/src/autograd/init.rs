// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/init.cpp (missing: the profiler, autocast, forward gradients, saved tensor hooks, view replay, multithreading)
//   merged  torch/csrc/autograd/python_engine.h
//   partial torch/csrc/autograd/python_engine.cpp (missing: queue_callback, gradient edges, batched gradients, checkpoints, is_checkpoint_valid)

//! `torch.no_grad` and the like, `torch.autograd.backward` and `torch.autograd.grad`, which
//! `torch2rust_autograd` implements.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::without_gil;
use crate::missing::NotInTorch2rust;
use crate::python_variable::{as_tensor, is_tensor, tensor_of};
use crate::utils::python_arg_parser::{PythonArgs, type_name};
use crate::utils::wrap_outputs::IntoObject;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use torch2rust::Tensor;
use torch2rust_autograd::{BackwardOpts, GradOpts};
use torch2rust_c10::GradMode;

/// The tensors of an argument that is a tensor or a sequence of them.
fn tensors(object: &Bound<'_, PyAny>) -> PyResult<Vec<Tensor>> {
    if is_tensor(object) {
        return Ok(vec![tensor_of(object).shallow_clone()]);
    }
    let edge_class = object.py().import("torch2rust.autograd.graph")?.getattr("GradientEdge")?;
    let unpack = |item: PyResult<Bound<'_, PyAny>>| {
        let item = item?;
        if item.is_instance(&edge_class)? {
            let node = item.getattr("node")?.cast_into::<super::python_cpp_function::PyNode>()?;
            let edge = torch2rust_autograd::Edge::new(
                node.get().node.clone(),
                item.getattr("output_nr")?.extract()?,
            );
            return without_gil(item.py(), || edge.try_as_variable());
        }
        as_tensor(&item).map(Tensor::shallow_clone).ok_or_else(|| {
            PyTypeError::new_err(format!("expected Tensor, but got {}", type_name(&item)))
        })
    };
    if object.is_instance(&edge_class)? {
        return Ok(vec![unpack(Ok(object.clone()))?]);
    }
    object.try_iter()?.map(unpack).collect()
}

/// Gradients that may be missing.
fn optional_tensors(object: &Bound<'_, PyAny>) -> PyResult<Vec<Option<Tensor>>> {
    if is_tensor(object) {
        return Ok(vec![Some(tensor_of(object).shallow_clone())]);
    }
    let unpack = |item: PyResult<Bound<'_, PyAny>>| {
        let item = item?;
        if item.is_none() {
            return Ok(None);
        }
        as_tensor(&item).map(|tensor| Some(tensor.shallow_clone())).ok_or_else(|| {
            PyTypeError::new_err(format!(
                "gradients can be either Tensors or None, but got {}",
                type_name(&item)
            ))
        })
    };
    object.try_iter()?.map(unpack).collect()
}

fn backward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if !r.is_none(4) {
        PyErr::warn(
            r.py(),
            &r.py().get_type::<pyo3::exceptions::PyFutureWarning>(),
            c"`grad_variables` is deprecated. Use `grad_tensors` instead.",
            1,
        )?;
    }
    if !r.is_none(4) && !r.is_none(1) {
        return Err(PyRuntimeError::new_err(
            "`grad_tensors` and `grad_variables` (deprecated) arguments both passed to `backward()`. \
             Please only use `grad_tensors`.",
        ));
    }
    let outputs = tensors(&r.required(0)?)?;
    let gradients = r.object(1).or(r.object(4)).map(|g| optional_tensors(&g)).transpose()?;
    let inputs = r.object(5).map(|inputs| tensors(&inputs)).transpose()?;
    let (retain_graph, create_graph) = (r.get(2)?, r.get(3)?);
    r.call(|| {
        let grad_tensors = gradients.as_deref();
        let inputs = inputs.as_deref();
        let opts = BackwardOpts { grad_tensors, retain_graph, create_graph, inputs };
        torch2rust_autograd::try_backward_opts(&outputs, opts)
    })
}

fn grad<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if r.get(7)? {
        return Err(NotInTorch2rust::error("torch.autograd.grad with is_grads_batched=True"));
    }
    let outputs = tensors(&r.required(0)?)?;
    let inputs = tensors(&r.required(1)?)?;
    if !r.get::<bool>(5)? {
        PyErr::warn(
            r.py(),
            &r.py().get_type::<pyo3::exceptions::PyFutureWarning>(),
            c"only_inputs argument is deprecated and is ignored now (defaults to True). To accumulate \
             gradient for other parts of the graph, please use torch.autograd.backward.",
            1,
        )?;
    }
    let gradients = r.object(2).map(|g| optional_tensors(&g)).transpose()?;
    let (retain_graph, create_graph) = (r.get(3)?, r.get(4)?);
    let (allow_unused, materialize_grads) = (r.get(6)?, r.get(8)?);
    let results = without_gil(r.py(), || {
        let grad_outputs = gradients.as_deref();
        let opts =
            GradOpts { grad_outputs, retain_graph, create_graph, allow_unused, materialize_grads };
        torch2rust_autograd::try_grad_opts(&outputs, &inputs, opts)
    })?;
    let objects = results.into_iter().map(|result| result.into_object(r.py()));
    Ok(PyTuple::new(r.py(), objects.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// The functions of `torch.autograd`.
pub fn autograd_bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"backward",
            [
                "backward(PyObject* tensors, PyObject* grad_tensors=None, bool? retain_graph=None, bool \
              create_graph=False, PyObject* grad_variables=None, PyObject* inputs=None)"
            ],
            backward
        ),
        binding!(
            Torch,
            c"grad",
            ["grad(PyObject* outputs, PyObject* inputs, PyObject* grad_outputs=None, bool? \
              retain_graph=None, bool create_graph=False, bool only_inputs=True, bool? \
              allow_unused=None, bool is_grads_batched=False, bool materialize_grads=False)"],
            grad
        ),
    ]
}

#[pyfunction]
fn is_grad_enabled() -> bool {
    GradMode::is_enabled()
}

#[pyfunction]
fn is_inference_mode_enabled() -> bool {
    torch2rust::is_inference_mode_enabled()
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::autograd::_contextlib::init(module)?;
    module.add_function(wrap_pyfunction!(is_grad_enabled, module)?)?;
    module.add_function(wrap_pyfunction!(is_inference_mode_enabled, module)?)
}
