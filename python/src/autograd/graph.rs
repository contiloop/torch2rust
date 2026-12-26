// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/autograd/graph.py (missing: logging, multi-grad hooks, graph task inspection)
//   ported  torch/csrc/autograd/python_saved_variable_hooks.h
//   partial torch/csrc/autograd/python_saved_variable_hooks.cpp (missing: tracing)

use super::python_cpp_function::wrap_node;
use super::python_function::{callback, slots};
use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::nn::hooks::new_handle;
use crate::python_variable::{as_tensor, wrap};
use crate::utils::wrap_outputs::IntoObject;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use torch2rust::{DeviceType, Result, Tensor};
use torch2rust_autograd::{
    Node, NodeHooksInterface, PostAccumulateHook, VariableList, gradient_edge,
    materialize_autograd_meta, saved_variable_hooks as hooks,
};

fn tensor<'a>(x: &'a Bound<'_, PyAny>) -> PyResult<&'a Tensor> {
    as_tensor(x).ok_or_else(|| PyTypeError::new_err("expected Tensor"))
}

#[pyclass(frozen, module = "torch2rust.autograd.graph", name = "saved_tensors_hooks")]
struct Saved {
    pack: Py<PyAny>,
    unpack: Py<PyAny>,
}
#[pymethods]
impl Saved {
    #[new]
    fn new(pack_hook: Py<PyAny>, unpack_hook: Py<PyAny>) -> Self {
        Self { pack: pack_hook, unpack: unpack_hook }
    }
    fn __enter__(&self, py: Python<'_>) -> PyResult<()> {
        let pack = self.pack.clone_ref(py);
        let unpack = self.unpack.clone_ref(py);
        without_gil(py, move || {
            hooks::push(Arc::new(move |t| {
                let (payload, unpack) = callback(|py| {
                    Ok((pack.call1(py, (wrap(py, t.shallow_clone())?,))?, unpack.clone_ref(py)))
                })?;
                Ok(Arc::new(move || {
                    callback(|py| {
                        let result = unpack.bind(py).call1((payload.bind(py),))?;
                        Ok(tensor(&result)?.shallow_clone())
                    })
                }))
            }))
        })
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        pop(py)
    }
}
fn pop(py: Python<'_>) -> PyResult<()> {
    without_gil(py, || {
        hooks::pop();
        Ok(())
    })
}

#[pyclass(frozen, module = "torch2rust.autograd.graph", name = "disable_saved_tensors_hooks")]
struct Disable(String);
#[pymethods]
impl Disable {
    #[new]
    fn new(error_message: String) -> Self {
        Self(error_message)
    }
    fn __enter__(&self, py: Python<'_>) -> PyResult<()> {
        without_gil(py, || hooks::disable(self.0.clone()))
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        pop(py)
    }
}

#[pyclass(frozen, module = "torch2rust.autograd.graph", name = "save_on_cpu")]
struct SaveCpu;
#[pymethods]
impl SaveCpu {
    #[new]
    #[pyo3(signature=(pin_memory=false,device_type="cuda"))]
    fn new(pin_memory: bool, device_type: &str) -> Self {
        let _ = (pin_memory, device_type);
        Self
    }
    fn __enter__(&self, py: Python<'_>) -> PyResult<()> {
        without_gil(py, || {
            hooks::push(Arc::new(|t| {
                let device = t.device();
                let cpu = t.try_detach()?.try_to(DeviceType::CPU)?;
                Ok(Arc::new(move || cpu.try_to(device)))
            }))
        })
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        pop(py)
    }
}

thread_local! {static MUTATION:std::cell::Cell<bool>=const{std::cell::Cell::new(false)};}
#[pyclass(frozen, module = "torch2rust.autograd.graph", name = "allow_mutation_on_saved_tensors")]
struct Mutation(Arc<AtomicBool>);
#[pymethods]
impl Mutation {
    #[new]
    fn new() -> Self {
        Self(Arc::new(AtomicBool::new(false)))
    }
    fn __enter__<'py>(slf: Bound<'py, Self>) -> PyResult<Bound<'py, Self>> {
        if MUTATION.get() {
            return Err(PyRuntimeError::new_err(
                "allow_mutation_on_saved_tensors contexts cannot be nested",
            ));
        }
        let active = slf.get().0.clone();
        without_gil(slf.py(), move || {
            hooks::push(Arc::new(move |t| {
                let saved = t.try_clone()?;
                let active = active.clone();
                Ok(Arc::new(move || {
                    torch2rust_c10::torch_check!(
                        active.load(Ordering::Acquire),
                        "Trying to backward outside of the 'allow_mutation_on_saved_tensors' context"
                    );
                    Ok(saved.shallow_clone())
                }))
            }))
        })?;
        MUTATION.set(true);
        slf.get().0.store(true, Ordering::Release);
        Ok(slf)
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        MUTATION.set(false);
        self.0.store(false, Ordering::Release);
        pop(py)
    }
}

fn ordered(py: Python<'_>) -> PyResult<Py<PyAny>> {
    Ok(py.import("collections")?.call_method0("OrderedDict")?.unbind())
}
fn register<'py>(dict: &Bound<'py, PyAny>, hook: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let (handle, id) = new_handle(dict, &[])?;
    dict.set_item(id, hook)?;
    Ok(handle)
}
fn functions<'py>(dict: &Bound<'py, PyAny>) -> PyResult<Vec<Object<'py>>> {
    dict.call_method0("values")?.try_iter()?.collect()
}
struct LeafHooks(Py<PyAny>);
impl PostAccumulateHook for LeafHooks {
    fn call(&self, leaf: &Tensor) -> Result<()> {
        callback(|py| {
            let x = wrap(py, leaf.shallow_clone())?;
            for f in functions(self.0.bind(py))? {
                if !f.call1((&x,))?.is_none() {
                    return Err(PyRuntimeError::new_err(
                        "Tensor post accumulate grad hooks should return None.",
                    ));
                }
            }
            Ok(())
        })
    }
}
pub(super) fn post_accumulate<'py>(
    py: Python<'py>,
    leaf: &Tensor,
    hook: &Bound<'py, PyAny>,
) -> PyResult<Object<'py>> {
    let new = Arc::new(LeafHooks(ordered(py)?));
    let hooks = without_gil(py, || {
        torch2rust_c10::torch_check!(
            leaf.requires_grad(),
            "cannot register a hook on a tensor that doesn't require gradient"
        );
        torch2rust_c10::torch_check!(
            leaf.is_leaf(),
            "post accumulate grad hooks cannot be registered on non-leaf tensors"
        );
        Ok(materialize_autograd_meta(leaf).post_accumulate.get_or_init(|| new).clone())
    })?;
    let state = (&*hooks as &dyn std::any::Any)
        .downcast_ref::<LeafHooks>()
        .ok_or_else(|| PyRuntimeError::new_err("incompatible hook type"))?;
    register(state.0.bind(py), hook)
}

pub(super) struct Callbacks {
    pre: Py<PyAny>,
    post: Py<PyAny>,
    metadata: Py<PyDict>,
    has_post: AtomicBool,
}
fn tuple<'py>(py: Python<'py>, values: &VariableList) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(
        py,
        values
            .iter()
            .map(|v| v.as_ref().map(Tensor::shallow_clone).into_object(py))
            .collect::<PyResult<Vec<_>>>()?,
    )
}
impl Callbacks {
    pub(super) fn of(py: Python<'_>, node: &Arc<dyn Node>) -> PyResult<Arc<Self>> {
        let cell = &node.base().callbacks;
        if cell.get().is_none() {
            let _ = cell.set(Arc::new(Self {
                pre: ordered(py)?,
                post: ordered(py)?,
                metadata: PyDict::new(py).unbind(),
                has_post: AtomicBool::new(false),
            }));
        }
        let callbacks: Arc<dyn std::any::Any + Send + Sync> = cell.get().unwrap().clone();
        callbacks
            .downcast::<Self>()
            .map_err(|_| PyRuntimeError::new_err("incompatible node hook type"))
    }
    pub(super) fn metadata<'py>(&self, py: Python<'py>) -> Bound<'py, PyDict> {
        self.metadata.bind(py).clone()
    }
    pub(super) fn register<'py>(
        &self,
        hook: &Bound<'py, PyAny>,
        pre: bool,
    ) -> PyResult<Object<'py>> {
        if !pre {
            self.has_post.store(true, Ordering::Release);
        }
        register(if pre { &self.pre } else { &self.post }.bind(hook.py()), hook)
    }
    fn run(&self, values: &mut VariableList, inputs: Option<&VariableList>) -> Result<()> {
        callback(|py| {
            let dict = if inputs.is_some() { &self.post } else { &self.pre };
            for f in functions(dict.bind(py))? {
                let args = tuple(py, values)?;
                let result = match inputs {
                    Some(xs) => f.call1((args, tuple(py, xs)?))?,
                    None => f.call1((args,))?,
                };
                if !result.is_none() {
                    let replacement = slots(result.cast::<PyTuple>()?.iter().collect(), true)?;
                    if replacement.len() != values.len() {
                        return Err(PyRuntimeError::new_err(
                            "hook returned an incorrect number of gradients",
                        ));
                    }
                    without_gil(py, || {
                        for (a, b) in values.iter().zip(&replacement) {
                            if let Some(b) = b {
                                torch2rust_c10::torch_check!(
                                    a.as_ref().is_some_and(|a| a.dtype() == b.dtype()
                                        && a.device() == b.device()
                                        && a.sizes() == b.sizes()),
                                    "hook changed the type or size of a gradient"
                                );
                            }
                        }
                        Ok(())
                    })?;
                    *values = replacement;
                }
            }
            Ok(())
        })
    }
}
impl NodeHooksInterface for Callbacks {
    fn pre(&self, v: &mut VariableList) -> Result<()> {
        self.run(v, None)
    }
    fn post(&self, v: &mut VariableList, g: &VariableList) -> Result<()> {
        self.run(v, Some(g))
    }
    fn has_post(&self) -> bool {
        self.has_post.load(Ordering::Acquire)
    }
}

#[pyfunction]
fn get_gradient_edge<'py>(tensor: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let py = tensor.py();
    let t = super::graph::tensor(tensor)?;
    let edge=without_gil(py,||gradient_edge(t))?.ok_or_else(||PyRuntimeError::new_err("It is not possible to get the gradient edge for a Tensor that does not require gradients"))?;
    py.import("torch2rust.autograd.graph")?
        .getattr("GradientEdge")?
        .call1((wrap_node(py, &edge.function)?, edge.input_nr))
}
#[pyfunction]
fn increment_version(tensor: &Bound<'_, PyAny>) -> PyResult<()> {
    let inputs = if as_tensor(tensor).is_some() {
        vec![tensor.clone()]
    } else {
        tensor.try_iter()?.collect::<PyResult<Vec<_>>>()?
    };
    for value in inputs {
        let t = super::graph::tensor(&value)?;
        without_gil(tensor.py(), || {
            if t.as_impl().is_inference() { Ok(()) } else { t.as_impl().bump_version() }
        })?;
    }
    Ok(())
}
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Saved>()?;
    m.add_class::<Disable>()?;
    m.add_class::<SaveCpu>()?;
    m.add_class::<Mutation>()?;
    let edge = m
        .py()
        .import("collections")?
        .call_method1("namedtuple", ("GradientEdge", "node output_nr ownership_token"))?;
    edge.getattr("__new__")?.setattr("__defaults__", (m.py().None(),))?;
    edge.setattr("__module__", "torch2rust.autograd.graph")?;
    m.add("GradientEdge", edge)?;
    m.add_function(wrap_pyfunction!(register_multi_grad_hook, m)?)?;
    m.add_function(wrap_pyfunction!(get_gradient_edge, m)?)?;
    m.add_function(wrap_pyfunction!(increment_version, m)?)
}

#[pyclass(frozen)]
struct MultiHandle(Vec<(std::sync::Weak<torch2rust_c10::TensorImpl>, usize)>);
#[pymethods]
impl MultiHandle {
    fn remove(&self, py: Python<'_>) -> PyResult<()> {
        without_gil(py, || {
            for (tensor, id) in &self.0 {
                if let Some(t) = tensor.upgrade() {
                    Tensor::from_impl(t).try_remove_hook(*id)?;
                }
            }
            Ok(())
        })
    }
    fn __enter__(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&self, py: Python<'_>, _args: &Bound<'_, PyTuple>) -> PyResult<()> {
        self.remove(py)
    }
}

#[pyfunction(signature=(tensors, r#fn, *, mode="all"))]
fn register_multi_grad_hook(
    tensors: &Bound<'_, PyAny>,
    r#fn: Py<PyAny>,
    mode: &str,
) -> PyResult<MultiHandle> {
    if !matches!(mode, "all" | "any") {
        return Err(pyo3::exceptions::PyValueError::new_err("mode must be 'all' or 'any'"));
    }
    let any = mode == "any";
    let args = tensors
        .try_iter()?
        .map(|v| Ok(tensor(&v?)?.shallow_clone()))
        .collect::<PyResult<Vec<_>>>()?;
    let state = Arc::new((torch2rust_autograd::MultiHook::new(&args, any), r#fn));
    without_gil(tensors.py(), move || {
        let mut handles = Vec::new();
        for (i, t) in args.iter().enumerate() {
            if any && !t.requires_grad() {
                continue;
            }
            let state = state.clone();
            let id = t.try_register_hook(Arc::new(move |grad| {
                if let Some(grads) = state.0.receive(i, grad)? {
                    callback(|py| {
                        let input = if any {
                            wrap(py, grad.shallow_clone())?
                        } else {
                            tuple(py, &grads)?.into_any()
                        };
                        state.1.call1(py, (input,))?;
                        Ok(())
                    })?;
                }
                Ok(None)
            }))?;
            handles.push((Arc::downgrade(t.as_impl()), id));
        }
        Ok(MultiHandle(handles))
    })
}
