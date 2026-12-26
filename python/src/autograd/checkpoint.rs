// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/checkpoint.py (missing: selective checkpointing, early stopping, debug traces, distributed tensors)

use super::python_function::{callback, slots};
use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, wrap};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyTuple};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use torch2rust::{DeviceType, Result, Tensor};
use torch2rust_aten::{Generator, default_generator};
use torch2rust_autograd::{
    self as ag, VariableList,
    custom_function::{Function, FunctionCtx},
    saved_variable_hooks as hooks,
};
use torch2rust_c10::torch_check;

struct Replay {
    function: Py<PyAny>,
    args: Py<PyTuple>,
    kwargs: Py<PyDict>,
    rng: Vec<(Generator, Tensor)>,
    versions: Vec<(Tensor, u32)>,
    tuple: AtomicBool,
}

struct Pop;
impl Drop for Pop {
    fn drop(&mut self) {
        hooks::pop();
    }
}

impl Replay {
    fn call(&self, inputs: Option<&VariableList>) -> Result<VariableList> {
        callback(|py| {
            let mut args: Vec<_> = self.args.bind(py).iter().collect();
            if let Some(inputs) = inputs {
                for (arg, slot) in args.iter_mut().zip(inputs) {
                    if let Some(t) = slot {
                        *arg = wrap(py, t.shallow_clone())?;
                    }
                }
            }
            let result =
                self.function.bind(py).call(PyTuple::new(py, args)?, Some(self.kwargs.bind(py)))?;
            if let Ok(values) = result.cast::<PyTuple>() {
                self.tuple.store(true, Ordering::Release);
                slots(values.iter().collect(), true)
            } else {
                slots(vec![result], true)
            }
        })
    }

    /// Capture and restore autocast here when the dtype guards are available.
    fn replay(&self, inputs: Option<&VariableList>) -> Result<VariableList> {
        let current =
            self.rng.iter().map(|(g, _)| g.try_get_state()).collect::<Result<Vec<_>>>()?;
        let result = (|| {
            for (g, state) in &self.rng {
                g.try_set_state(state)?;
            }
            let _enable = ag::enable_grad();
            self.call(inputs)
        })();
        for ((g, _), state) in self.rng.iter().zip(current) {
            g.try_set_state(&state)?;
        }
        result
    }

    fn collect(&self) -> Result<Vec<Tensor>> {
        for (t, v) in &self.versions {
            torch_check!(
                t.as_impl().current_version()? == *v,
                "one of the variables needed for gradient computation has been modified by an inplace operation"
            );
        }
        let saved = Arc::new(Mutex::new(Vec::new()));
        let captured = saved.clone();
        hooks::push(Arc::new(move |t| {
            let value = t.try_detach()?;
            captured
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(value.shallow_clone());
            Ok(Arc::new(move || Ok(value.shallow_clone())))
        }))?;
        let _guard = Pop;
        self.replay(None)?;
        let values =
            std::mem::take(&mut *saved.lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        Ok(values)
    }
}
impl Function for Replay {
    fn forward(&self, ctx: &mut FunctionCtx, inputs: &VariableList) -> Result<VariableList> {
        ctx.save_for_backward(inputs.clone());
        self.call(None)
    }
    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList> {
        torch_check!(
            ag::checkpoint_valid(),
            "When use_reentrant=True, torch.utils.checkpoint is incompatible with .grad() or passing an inputs parameter to .backward()."
        );
        let mut inputs = Vec::new();
        for (x, needs) in ctx.saved_tensors().iter().zip(&ctx.needs_input_grad) {
            inputs.push(
                x.as_ref()
                    .map(|x| {
                        let t = x.try_detach()?;
                        if *needs { t.try_requires_grad_() } else { Ok(t) }
                    })
                    .transpose()?,
            );
        }
        let results = self.replay(Some(&inputs))?;
        let (outputs, gs): (Vec<_>, Vec<_>) = results
            .into_iter()
            .zip(grads)
            .filter_map(|(v, g)| Some((v.filter(Tensor::requires_grad)?, g)))
            .unzip();
        torch_check!(
            !outputs.is_empty(),
            "none of output has requires_grad=True, this checkpoint() is not necessary"
        );
        ag::try_backward_opts(
            &outputs,
            ag::BackwardOpts { grad_tensors: Some(&gs), ..Default::default() },
        )?;
        Ok(inputs.iter().map(|t| t.as_ref().and_then(Tensor::grad)).collect())
    }
}

#[pyfunction(signature=(function,*args,use_reentrant=None,preserve_rng_state=true,**kwargs))]
fn checkpoint<'py>(
    function: &Bound<'py, PyAny>,
    args: &Bound<'py, PyTuple>,
    use_reentrant: Option<bool>,
    preserve_rng_state: bool,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Object<'py>> {
    let py = function.py();
    if use_reentrant.is_none() {
        crate::exceptions::warn(
            py,
            "torch.utils.checkpoint: the use_reentrant parameter should be passed explicitly. use_reentrant=False is recommended.",
        )?;
    }
    let reentrant = use_reentrant.unwrap_or(true);
    let kw = kwargs.map_or_else(|| Ok(PyDict::new(py)), |d| d.copy())?;
    if reentrant && !kw.is_empty() {
        return Err(PyValueError::new_err("Unexpected keyword arguments for reentrant checkpoint"));
    }
    let inputs: VariableList =
        args.iter().map(|x| as_tensor(&x).map(Tensor::shallow_clone)).collect();
    let rng = without_gil(py, || {
        let mut states = Vec::new();
        if preserve_rng_state {
            let mut devices = vec![DeviceType::CPU.into()];
            for t in inputs.iter().flatten() {
                if !devices.contains(&t.device()) {
                    devices.push(t.device());
                }
            }
            for device in devices {
                let g = default_generator(device)?;
                let state = g.try_get_state()?;
                states.push((g, state));
            }
        }
        Ok(states)
    })?;
    let versions = without_gil(py, || {
        inputs
            .iter()
            .flatten()
            .filter(|x| !reentrant && !x.as_impl().is_inference())
            .map(|x| Ok((x.shallow_clone(), x.as_impl().current_version()?)))
            .collect::<Result<Vec<_>>>()
    })?;
    let replay = Arc::new(Replay {
        versions,
        function: function.clone().unbind(),
        args: args.clone().unbind(),
        kwargs: kw.clone().unbind(),
        rng,
        tuple: AtomicBool::new(false),
    });
    if reentrant {
        let instance = replay.clone();
        let outputs = without_gil(py, move || ag::custom_function::try_apply(instance, inputs))?;
        let values = outputs
            .into_iter()
            .map(|t| match t {
                Some(t) => wrap(py, t),
                None => Ok(py.None().into_bound(py)),
            })
            .collect::<PyResult<Vec<_>>>()?;
        if replay.tuple.load(Ordering::Acquire) {
            return Ok(PyTuple::new(py, values)?.into_any());
        }
        return Ok(values.into_iter().next().unwrap_or_else(|| py.None().into_bound(py)));
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let key = NEXT.fetch_add(1, Ordering::Relaxed);
    let count = AtomicUsize::new(0);
    without_gil(py, move || {
        hooks::push(Arc::new(move |t| {
            let index = count.fetch_add(1, Ordering::Relaxed);
            let expected = ag::InputMetadata::new(t);
            let replay = replay.clone();
            Ok(Arc::new(move || {
                let value = ag::recomputed(key, index, || replay.collect())?;
                torch_check!(
                    expected.shape() == &value.sizes()[..]
                        && expected.dtype() == value.dtype()
                        && expected.device() == value.device(),
                    "recomputed tensor has different metadata"
                );
                Ok(value)
            }))
        }))
    })?;
    let guard = Pop;
    let result = function.call(args, Some(&kw));
    without_gil(py, move || {
        drop(guard);
        Ok(())
    })?;
    result
}

#[pyfunction(signature=(functions,segments,input,use_reentrant=None,*,preserve_rng_state=true))]
fn checkpoint_sequential<'py>(
    functions: &Bound<'py, PyAny>,
    segments: usize,
    input: Bound<'py, PyAny>,
    use_reentrant: Option<bool>,
    preserve_rng_state: bool,
) -> PyResult<Object<'py>> {
    let py = functions.py();
    let items = functions.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    if segments == 0 || segments > items.len() {
        return Err(PyValueError::new_err("invalid number of checkpoint segments"));
    }
    let width = items.len() / segments;
    let mut x = input;
    for i in 0..segments {
        let last = i + 1 == segments;
        let end = if last { items.len() } else { (i + 1) * width };
        let group = items[i * width..end].iter().map(|f| f.clone().unbind()).collect::<Vec<_>>();
        let f = PyCFunction::new_closure(
            py,
            None,
            None,
            move |args: &Bound<'_, PyTuple>,
                  _: Option<&Bound<'_, PyDict>>|
                  -> PyResult<Py<PyAny>> {
                let mut y = args.get_item(0)?;
                for function in &group {
                    y = function.bind(args.py()).call1((y,))?;
                }
                Ok(y.unbind())
            },
        )?;
        x = if last {
            f.call1((x,))?
        } else {
            checkpoint(&f, &PyTuple::new(py, [x])?, use_reentrant, preserve_rng_state, None)?
        };
    }
    Ok(x)
}

pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(checkpoint_sequential, m)?)
}
