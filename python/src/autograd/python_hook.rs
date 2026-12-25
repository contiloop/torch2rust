// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/python_hook.h (missing: hooks of nodes, hooks after accumulating, compiled autograd)
//   partial torch/csrc/autograd/python_hook.cpp (missing: hooks of nodes, hooks after accumulating, compiled autograd)

//! Functions of Python that see the gradient of a tensor.
//!
//! The hooks of a tensor are in an ordered dictionary, as in the original. Rust knows one hook, which
//! calls all of them.

use crate::binding::Object;
use crate::exceptions::{call_python, from_python, without_gil};
use crate::python_variable::{as_tensor, existing_hooks, set_hooks, wrap};
use crate::utils::python_arg_parser::{RawObject, type_name};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyWeakrefReference};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use torch2rust::{Tensor, TensorHook};

/// A hook without the reference that would keep it alive.
type WeakHook = Weak<dyn Fn(&Tensor) -> torch2rust::Result<Option<Tensor>> + Send + Sync>;

pub struct PythonHooks {
    /// An `OrderedDict` from numbers to functions. It has an order of its own next to the dictionary
    /// inside of it, so everything goes through its methods.
    dict: Py<PyAny>,
    /// What Rust calls. It holds these hooks too.
    registered: OnceLock<WeakHook>,
}

impl PythonHooks {
    pub fn new(py: Python<'_>) -> PyResult<PythonHooks> {
        let dict = py.import("collections")?.getattr("OrderedDict")?.call0()?;
        Ok(PythonHooks { dict: dict.unbind(), registered: OnceLock::new() })
    }

    pub fn as_ptr(&self) -> RawObject {
        self.dict.as_ptr()
    }

    pub fn is_empty(&self, py: Python<'_>) -> PyResult<bool> {
        self.dict.bind(py).is_empty()
    }

    pub fn clear(&self, py: Python<'_>) -> PyResult<()> {
        self.dict.bind(py).call_method0("clear").map(drop)
    }

    fn functions<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyAny>>> {
        self.dict.bind(py).call_method0("values")?.try_iter()?.collect()
    }

    /// Calls the hooks one after the other. Each sees what the one before has returned.
    fn call(&self, py: Python<'_>, grad: &Tensor) -> PyResult<Option<Tensor>> {
        let mut value = wrap(py, grad.shallow_clone())?;
        let mut is_modified = false;
        // A hook can remove itself, so this goes over a list of them.
        for hook in self.functions(py)? {
            let result = hook.call1((&value,))?;
            if result.is_none() {
                continue;
            }
            if as_tensor(&result).is_none() {
                return Err(PyTypeError::new_err(format!(
                    "expected Variable, but hook returned '{}'",
                    type_name(&result)
                )));
            }
            (value, is_modified) = (result, true);
        }
        Ok(as_tensor(&value).filter(|_| is_modified).map(Tensor::shallow_clone))
    }

    /// Whether Rust still calls the hooks for new gradients of the tensor. After a change in place it
    /// does not: the hooks from before belong to the old value.
    fn is_registered(&self, tensor: &Tensor) -> bool {
        let hook = self.registered.get().and_then(std::sync::Weak::upgrade);
        hook.is_some_and(|hook| torch2rust_autograd::has_hook(tensor, &hook))
    }
}

fn register(py: Python<'_>, hooks: &Arc<PythonHooks>, tensor: &Tensor) -> PyResult<()> {
    let owner = hooks.clone();
    let hook: TensorHook = Arc::new(move |grad| {
        // When the program ends, there is no Python left to call.
        let result = call_python(|py| owner.call(py, grad).map_err(from_python));
        result.unwrap_or(Ok(None))
    });
    let _ = hooks.registered.set(Arc::downgrade(&hook));
    without_gil(py, || tensor.try_register_hook(hook).map(drop))
}

/// `Tensor.register_hook`.
pub fn register_hook<'py>(
    object: &Bound<'py, PyAny>,
    tensor: &Tensor,
    hook: &Bound<'py, PyAny>,
) -> PyResult<Object<'py>> {
    let py = object.py();
    if !tensor.requires_grad() {
        return Err(PyRuntimeError::new_err(
            "cannot register a hook on a tensor that doesn't require gradient",
        ));
    }
    let known = existing_hooks(object).filter(|hooks| hooks.is_registered(tensor));
    let hooks = match known {
        Some(hooks) => hooks,
        None => {
            let hooks = Arc::new(PythonHooks::new(py)?);
            register(py, &hooks, tensor)?;
            set_hooks(object, Some(hooks.clone()));
            hooks
        }
    };
    let dict = hooks.dict.bind(py);
    let handle = Bound::new(py, RemovableHandle::new(dict, None)?)?;
    dict.set_item(handle.borrow().id, hook)?;
    Ok(handle.into_any())
}

pub fn get_backward_hooks<'py>(object: &Bound<'py, PyAny>, _: &Tensor) -> PyResult<Object<'py>> {
    let py = object.py();
    Ok(match existing_hooks(object) {
        Some(hooks) => hooks.dict.bind(py).clone(),
        None => py.None().into_bound(py),
    })
}

pub fn set_backward_hooks(
    object: &Bound<'_, PyAny>,
    tensor: &Tensor,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let py = object.py();
    if existing_hooks(object).is_some_and(|old| old.is_registered(tensor)) {
        torch2rust_autograd::clear_hooks(tensor);
    }
    let Some(value) = value.filter(|value| !value.is_none()) else {
        set_hooks(object, None);
        return Ok(());
    };
    let dict = value.clone().unbind();
    let hooks = Arc::new(PythonHooks { dict, registered: OnceLock::new() });
    register(py, &hooks, tensor)?;
    set_hooks(object, Some(hooks));
    Ok(())
}

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

/// `torch.utils.hooks.RemovableHandle`: removes a hook from its dictionary.
#[pyclass(module = "torch2rust.utils.hooks")]
pub struct RemovableHandle {
    #[pyo3(get, name = "id")]
    id: u64,
    hooks_dict_ref: Py<PyWeakrefReference>,
    /// Others that have an entry with the same number.
    extra_dict_ref: Vec<Py<PyWeakrefReference>>,
}

impl RemovableHandle {
    /// A handle for a hook in a dictionary, about which others can note something.
    pub fn for_dicts(
        hooks_dict: &Bound<'_, PyAny>,
        extra: &[Bound<'_, PyAny>],
    ) -> PyResult<RemovableHandle> {
        let weak = |object: &Bound<'_, PyAny>| PyWeakrefReference::new(object).map(Bound::unbind);
        Ok(RemovableHandle {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            hooks_dict_ref: weak(hooks_dict)?,
            extra_dict_ref: extra.iter().map(weak).collect::<PyResult<_>>()?,
        })
    }

    pub fn id(&self) -> u64 {
        self.id
    }
}

#[pymethods]
impl RemovableHandle {
    #[new]
    #[pyo3(signature = (hooks_dict, *, extra_dict=None))]
    fn new(
        hooks_dict: &Bound<'_, PyAny>,
        extra_dict: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<RemovableHandle> {
        let extra = match extra_dict {
            None => Vec::new(),
            Some(extra) if extra.is_instance_of::<PyDict>() => vec![extra.clone()],
            Some(extra) => extra.try_iter()?.collect::<PyResult<Vec<_>>>()?,
        };
        RemovableHandle::for_dicts(hooks_dict, &extra)
    }

    fn remove(&self, py: Python<'_>) -> PyResult<()> {
        for weak in std::iter::once(&self.hooks_dict_ref).chain(&self.extra_dict_ref) {
            let dict = weak.bind(py).call0()?;
            if !dict.is_none() && dict.contains(self.id)? {
                dict.del_item(self.id)?;
            }
        }
        Ok(())
    }

    fn __enter__(slf: Bound<'_, RemovableHandle>) -> Bound<'_, RemovableHandle> {
        slf
    }

    #[pyo3(signature = (*args))]
    fn __exit__(&self, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        self.remove(args.py())
    }

    #[getter]
    fn hooks_dict_ref<'py>(&self, py: Python<'py>) -> Bound<'py, PyWeakrefReference> {
        self.hooks_dict_ref.bind(py).clone()
    }

    fn __getstate__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let extra = self.extra_dict_ref.iter().map(|weak| weak.bind(py).call0());
        let extra = PyTuple::new(py, extra.collect::<PyResult<Vec<_>>>()?)?;
        (self.hooks_dict_ref.bind(py).call0()?, self.id, extra).into_pyobject(py)
    }

    fn __setstate__(&mut self, state: &Bound<'_, PyTuple>) -> PyResult<()> {
        let py = state.py();
        let ordered_dict = py.import("collections")?.getattr("OrderedDict")?;
        let hooks_dict = state.get_item(0)?;
        // Nobody else has the new one, so the handle then has nothing to remove.
        let hooks_dict =
            if hooks_dict.is_none() { ordered_dict.call0()? } else { hooks_dict };
        self.hooks_dict_ref = PyWeakrefReference::new(&hooks_dict)?.unbind();
        self.id = state.get_item(1)?.extract()?;
        NEXT_ID.fetch_max(self.id + 1, Ordering::Relaxed);
        self.extra_dict_ref = Vec::new();
        for dict in state.get_item(2)?.try_iter()? {
            let dict = dict?;
            if !dict.is_none() {
                self.extra_dict_ref.push(PyWeakrefReference::new(&dict)?.unbind());
            }
        }
        Ok(())
    }

    /// The class needs a dictionary, so `copy` and `pickle` give it one until they set the state.
    fn __reduce__<'py>(slf: &Bound<'py, RemovableHandle>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let empty = py.import("collections")?.getattr("OrderedDict")?.call0()?;
        let state = slf.borrow().__getstate__(py)?;
        (slf.get_type(), (empty,), state).into_pyobject(py)
    }
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<RemovableHandle>()
}
