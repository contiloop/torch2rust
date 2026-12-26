// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/python_cpp_function.h (missing: hooks of nodes, metadata of anomaly mode, saved values)
//   partial torch/csrc/autograd/python_cpp_function.cpp (missing: hooks of nodes, metadata of anomaly mode, saved values)

//! `grad_fn`: the nodes of the graph as objects of Python.
//!
//! Each kind of node has a class with its name, such as `MulBackward0`. All of them inherit from
//! `torch.autograd.graph.Node`. A node has one object, like a tensor.

use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::python_variable::wrap;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple, PyType};
use std::any::Any;
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use torch2rust_autograd::Node;
use torch2rust_autograd::functions::accumulate_grad::AccumulateGrad;

/// Takes a node to the constructor of a class, which only accepts this.
#[pyclass(frozen)]
struct NodeCarrier(Mutex<Option<Arc<dyn Node>>>);

#[pyclass(name = "Node", module = "torch2rust.autograd.graph", subclass, frozen, weakref, dict)]
pub struct PyNode {
    pub(super) node: Arc<dyn Node>,
    /// The address of this object, which the slot of the node has too.
    address: AtomicPtr<c_void>,
}

impl Drop for PyNode {
    fn drop(&mut self) {
        if let Some(address) = NonNull::new(self.address.load(Ordering::Relaxed)) {
            self.node.base().pyobj_slot().clear(address, None);
        }
    }
}

/// The object of a node (`functionToPyObject`).
pub fn wrap_node<'py>(py: Python<'py>, node: &Arc<dyn Node>) -> PyResult<Object<'py>> {
    let slot = node.base().pyobj_slot();
    if let Some(object) = slot.load_pyobj() {
        // SAFETY: the object takes its address out of the slot before it goes, and the lock of the
        // interpreter protects both. An object without references is about to go.
        unsafe {
            let object = object.as_ptr().cast();
            if pyo3::ffi::Py_REFCNT(object) > 0 {
                return Ok(Bound::from_borrowed_ptr(py, object));
            }
        }
    }
    let carrier = Bound::new(py, NodeCarrier(Mutex::new(Some(node.clone()))))?;
    let object = class_of(py, node.name())?.call1((carrier,))?;
    let address = object.as_ptr().cast::<c_void>();
    object.cast::<PyNode>()?.get().address.store(address, Ordering::Relaxed);
    if let Some(address) = NonNull::new(address) {
        slot.store_pyobj(address);
    }
    Ok(object)
}

/// The class for the nodes with a name, made when the first one is asked for.
fn class_of<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    static CLASSES: PyOnceLock<Py<PyDict>> = PyOnceLock::new();
    let classes = CLASSES.get_or_init(py, || PyDict::new(py).unbind()).bind(py);
    if let Some(class) = classes.get_item(name)? {
        return Ok(class);
    }
    let namespace = PyDict::new(py);
    // Python shows the class of an object without this module, as the original does.
    namespace.set_item("__module__", "builtins")?;
    namespace.set_item("__slots__", PyTuple::empty(py))?;
    let class = py.get_type::<PyType>().call1((name, (py.get_type::<PyNode>(),), namespace))?;
    classes.set_item(name, &class)?;
    Ok(class)
}

#[pymethods]
impl PyNode {
    #[new]
    fn new(carrier: &Bound<'_, PyAny>) -> PyResult<PyNode> {
        let carrier = carrier.cast::<NodeCarrier>().map_err(|_| {
            PyTypeError::new_err("cannot create instances of the nodes of the graph")
        })?;
        let node = carrier.get().0.lock().unwrap_or_else(PoisonError::into_inner).take();
        let node = node.ok_or_else(|| PyTypeError::new_err("the node is used already"))?;
        Ok(PyNode { node, address: AtomicPtr::default() })
    }

    fn name(&self) -> &'static str {
        self.node.name()
    }

    /// The nodes that get the gradients of this one, each with the number of its input.
    #[getter]
    fn next_functions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let mut edges = Vec::new();
        for edge in self.node.base().next_edges() {
            edges.push(match edge {
                Some(edge) => (wrap_node(py, &edge.function)?, edge.input_nr).into_pyobject(py)?,
                None => (py.None(), 0).into_pyobject(py)?,
            });
        }
        PyTuple::new(py, edges)
    }

    #[getter]
    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        Ok(super::graph::Callbacks::of(py, &self.node)?.metadata(py))
    }
    fn register_hook<'py>(&self, fn_: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        super::graph::Callbacks::of(fn_.py(), &self.node)?.register(fn_, false)
    }
    fn register_prehook<'py>(&self, fn_: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        super::graph::Callbacks::of(fn_.py(), &self.node)?.register(fn_, true)
    }
    fn _sequence_nr(&self) -> u64 {
        self.node.base().sequence_nr()
    }

    #[getter]
    fn requires_grad(&self) -> bool {
        true
    }

    /// The leaf that accumulates its gradient in this node.
    #[getter]
    fn variable<'py>(&self, py: Python<'py>) -> PyResult<Object<'py>> {
        let node: &dyn Any = &*self.node;
        match node.downcast_ref::<AccumulateGrad>() {
            Some(node) => match without_gil(py, || Ok(node.variable()))? {
                Some(variable) => wrap(py, variable),
                None => Ok(py.None().into_bound(py)),
            },
            None => Err(pyo3::exceptions::PyAttributeError::new_err(format!(
                "'{}' object has no attribute 'variable'",
                self.name()
            ))),
        }
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyNode>()
}
