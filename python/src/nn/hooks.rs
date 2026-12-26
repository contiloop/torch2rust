// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/utils/hooks.py (missing: hooks of nodes, unserializable_hook, warn_if_has_hooks)
//   partial torch/nn/modules/_functions.py (missing: SyncBatchNorm, CrossMapLRN2d)

//! Functions of a program that run before and after a module, forward and backward.

use crate::autograd::python_hook::RemovableHandle;
use crate::binding::Object;
use crate::exceptions::{call_python, from_python, without_gil};
use crate::nn::module::{entries, is_exception, place};
use crate::python_variable::{as_tensor, is_tensor, wrap};
use pyo3::exceptions::{PyRuntimeError, PyUserWarning};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple, PyType, PyWeakrefReference};
use pyo3::{IntoPyObjectExt, intern};
use std::collections::HashSet;
use std::ffi::CString;
use std::sync::{Arc, Mutex, PoisonError};
use torch2rust::Tensor;
use torch2rust_autograd::{
    Edge, InputMetadata, Node, NodeBase, VariableList, gradient_edge, set_history,
};

/// A handle for a new hook in a dictionary, and the key for the hook.
pub fn new_handle<'py>(
    hooks: &Bound<'py, PyAny>,
    extra: &[Bound<'py, PyAny>],
) -> PyResult<(Object<'py>, u64)> {
    let handle = Bound::new(hooks.py(), RemovableHandle::for_dicts(hooks, extra)?)?;
    let id = handle.borrow().id();
    Ok((handle.into_any(), id))
}

/// `_WrappedHook`: a hook that also gets its module, which it does not keep alive.
#[pyclass(name = "_WrappedHook", module = "torch2rust.nn.modules.module", frozen)]
pub struct WrappedHook {
    hook: Py<PyAny>,
    module: Option<Py<PyWeakrefReference>>,
}

impl WrappedHook {
    pub fn new<'py>(
        hook: Bound<'py, PyAny>,
        module: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<WrappedHook> {
        let module = module.map(PyWeakrefReference::new).transpose()?;
        Ok(WrappedHook { hook: hook.unbind(), module: module.map(Bound::unbind) })
    }

    fn module<'py>(&self, py: Python<'py>) -> PyResult<Option<Object<'py>>> {
        let Some(module) = &self.module else { return Ok(None) };
        let module = module.bind(py).call0()?;
        if module.is_none() {
            return Err(PyRuntimeError::new_err(
                "You are trying to call the hook of a dead Module!",
            ));
        }
        Ok(Some(module))
    }
}

#[pymethods]
impl WrappedHook {
    #[new]
    #[pyo3(signature = (hook, module=None))]
    fn py_new<'py>(
        hook: Bound<'py, PyAny>,
        module: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<WrappedHook> {
        WrappedHook::new(hook, module)
    }

    #[pyo3(signature = (*args))]
    fn __call__<'py>(&self, args: &Bound<'py, PyTuple>) -> PyResult<Object<'py>> {
        let py = args.py();
        let mut all: Vec<Object<'py>> = self.module(py)?.into_iter().collect();
        all.extend(args.iter());
        self.hook.bind(py).call1(PyTuple::new(py, all)?)
    }

    fn __reduce__<'py>(slf: &Bound<'py, WrappedHook>) -> PyResult<Object<'py>> {
        let (py, own) = (slf.py(), slf.get());
        (slf.get_type(), (own.hook.bind(py), own.module(py)?)).into_bound_py_any(py)
    }
}

/// The class of what `load_state_dict` returns.
pub fn incompatible_keys_class(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    #[pyfunction]
    fn repr<'py>(keys: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
        let py = keys.py();
        let is_empty = |i: usize| keys.get_item(i)?.is_truthy().map(|has_keys| !has_keys);
        if is_empty(0)? && is_empty(1)? {
            return "<All keys matched successfully>".into_bound_py_any(py);
        }
        let (missing, unexpected) = (keys.get_item(0)?.repr()?, keys.get_item(1)?.repr()?);
        format!("_IncompatibleKeys(missing_keys={missing}, unexpected_keys={unexpected})")
            .into_bound_py_any(py)
    }
    let fields = ["missing_keys", "unexpected_keys"];
    let base =
        py.import("collections")?.call_method1("namedtuple", ("IncompatibleKeys", fields))?;
    let namespace = PyDict::new(py);
    namespace.set_item("__module__", "torch2rust.nn.modules.module")?;
    namespace.set_item("__slots__", PyTuple::empty(py))?;
    let repr =
        crate::utils::disable_torch_function::method(py, wrap_pyfunction!(repr, py)?.into_any())?;
    namespace.set_item("__repr__", &repr)?;
    namespace.set_item("__str__", &repr)?;
    py.get_type::<PyType>().call1(("_IncompatibleKeys", (base,), namespace))
}

/// `Module._call_impl` for a module with hooks.
pub fn call_with_hooks<'py>(
    module: &Bound<'py, PyAny>,
    args: Bound<'py, PyTuple>,
    kwargs: Bound<'py, PyDict>,
) -> PyResult<Object<'py>> {
    let mut call = HookedCall { module, args, kwargs, result: None, called: HashSet::new() };
    call.run().or_else(|error| {
        if is_exception(&error, module.py()) {
            call.after_error()?;
        }
        Err(error)
    })
}

struct HookedCall<'a, 'py> {
    module: &'a Bound<'py, PyAny>,
    args: Bound<'py, PyTuple>,
    kwargs: Bound<'py, PyDict>,
    result: Option<Object<'py>>,
    /// The hooks with `always_call` that have run.
    called: HashSet<u64>,
}

impl<'py> HookedCall<'_, 'py> {
    fn hooks(&self, name: &str) -> PyResult<Vec<(u64, Bound<'py, PyAny>)>> {
        let mut hooks = entries(&super::global_hooks::hooks(self.module.py(), name)?)?;
        hooks.extend(entries(&place(self.module, name)?)?);
        hooks.into_iter().map(|(id, hook)| Ok((id.extract()?, hook))).collect()
    }

    fn is_marked(&self, name: &str, id: u64) -> PyResult<bool> {
        Ok(self.module.getattr(name)?.contains(id)?
            || super::global_hooks::hooks(self.module.py(), name)?.contains(id)?)
    }

    fn result(&self) -> Object<'py> {
        let none = || self.module.py().None().into_bound(self.module.py());
        self.result.clone().unwrap_or_else(none)
    }

    fn run(&mut self) -> PyResult<Object<'py>> {
        let py = self.module.py();
        for (id, hook) in self.hooks("_forward_pre_hooks")? {
            if self.is_marked("_forward_pre_hooks_with_kwargs", id)? {
                let changed = hook.call1((self.module, &self.args, &self.kwargs))?;
                if changed.is_none() {
                    continue;
                }
                let Ok((args, kwargs)) =
                    changed.extract::<(Bound<'py, PyAny>, Bound<'py, PyDict>)>()
                else {
                    return Err(PyRuntimeError::new_err(format!(
                        "forward pre-hook must return None or a tuple of (new_args, new_kwargs), but got \
                         {changed}."
                    )));
                };
                self.args = args
                    .try_iter()?
                    .collect::<PyResult<Vec<_>>>()
                    .and_then(|args| PyTuple::new(py, args))?;
                self.kwargs = kwargs;
            } else {
                let changed = hook.call1((self.module, &self.args))?;
                if changed.is_none() {
                    continue;
                }
                self.args = match changed.cast_into::<PyTuple>() {
                    Ok(args) => args,
                    Err(other) => PyTuple::new(py, [other.into_inner()])?,
                };
            }
        }
        let mut legacy = super::global_hooks::values(py, "_legacy_backward_hooks")?;
        let full = self.module.getattr("_is_full_backward_hook")?;
        let backward_hooks: Vec<_> = if !full.is_none() && !full.is_truthy()? {
            legacy
                .extend(entries(&place(self.module, "_backward_hooks")?)?.into_iter().map(|h| h.1));
            super::global_hooks::values(py, "_backward_hooks")?
        } else {
            self.hooks("_backward_hooks")?.into_iter().map(|h| h.1).collect()
        };
        let pre_hooks: Vec<_> =
            self.hooks("_backward_pre_hooks")?.into_iter().map(|h| h.1).collect();
        let mut backward = None;
        if !backward_hooks.is_empty() || !pre_hooks.is_empty() {
            let hook = BackwardHook::new(self.module, backward_hooks, pre_hooks);
            self.args = hook.setup_input_hook(&self.args)?;
            backward = Some(hook);
        }
        let forward = self.module.getattr(intern!(py, "forward"))?;
        self.result = Some(forward.call(&self.args, Some(&self.kwargs))?);
        for (id, hook) in self.hooks("_forward_hooks")? {
            if self.is_marked("_forward_hooks_always_called", id)? {
                self.called.insert(id);
            }
            self.call_forward_hook(id, &hook)?;
        }
        let result = self.result();
        if !legacy.is_empty() {
            let mut first = result.clone();
            while !is_tensor(&first) {
                first = if first.is_instance_of::<PyDict>() {
                    first
                        .call_method0("values")?
                        .try_iter()?
                        .find_map(|v| v.ok().filter(is_tensor))
                        .ok_or_else(|| PyRuntimeError::new_err("no Tensor in module outputs"))?
                } else {
                    first.get_item(0)?
                };
            }
            let node = first.getattr("grad_fn")?;
            if !node.is_none() {
                for hook in legacy {
                    let wrapped = Bound::new(py, WrappedHook::new(hook, Some(self.module))?)?;
                    node.call_method1("register_hook", (wrapped,))?;
                }
            }
        }
        let Some(backward) = backward else { return Ok(result) };
        if !is_tensor(&result) && !result.is_instance_of::<PyTuple>() {
            warn(
                py,
                &format!(
                    "For backward hooks to be called, module output should be a Tensor or a tuple of \
                     Tensors but received {}",
                    result.get_type()
                ),
            )?;
        }
        let result = backward.setup_output_hook(result)?;
        self.result = Some(result.clone());
        Ok(result)
    }

    fn call_forward_hook(&mut self, id: u64, hook: &Bound<'py, PyAny>) -> PyResult<()> {
        let result = self.result();
        let changed = if self.is_marked("_forward_hooks_with_kwargs", id)? {
            hook.call1((self.module, &self.args, &self.kwargs, result))?
        } else {
            hook.call1((self.module, &self.args, result))?
        };
        if !changed.is_none() {
            self.result = Some(changed);
        }
        Ok(())
    }

    /// Runs the hooks with `always_call` that have not run because of an exception.
    fn after_error(&mut self) -> PyResult<()> {
        let py = self.module.py();
        for (id, hook) in self.hooks("_forward_hooks")? {
            let is_left = !self.called.contains(&id);
            if !is_left || !self.is_marked("_forward_hooks_always_called", id)? {
                continue;
            }
            if let Err(error) = self.call_forward_hook(id, &hook) {
                if !is_exception(&error, py) {
                    return Err(error);
                }
                warn(
                    py,
                    &format!(
                        "module forward hook with ``always_call=True`` raised an exception that was \
                         silenced as another error was raised in forward: {}",
                        error.value(py)
                    ),
                )?;
            }
        }
        Ok(())
    }
}

fn warn(py: Python<'_>, message: &str) -> PyResult<()> {
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &CString::new(message)?, 1)
}

/// What a node with hooks does with the gradients that go through it.
type OnGradients =
    Box<dyn Fn(Python<'_>, Vec<Option<Tensor>>) -> PyResult<Vec<Option<Tensor>>> + Send + Sync>;

/// The node of `BackwardHookFunction`: it hands the gradients on, and lets the hooks see them.
struct BackwardHookFunctionBackward {
    base: NodeBase,
    /// What the node handed on, also the tensors without a gradient.
    outputs: Vec<InputMetadata>,
    /// Whether the hooks see zeros for a gradient that is missing. The original has them for the
    /// arguments of a module, but not for its results.
    fills_with_zeros: bool,
    on_gradients: OnGradients,
}

impl Node for BackwardHookFunctionBackward {
    fn base(&self) -> &NodeBase {
        &self.base
    }

    fn name(&self) -> &'static str {
        "BackwardHookFunctionBackward"
    }

    fn apply(self: Arc<Self>, mut grads: VariableList) -> torch2rust::Result<VariableList> {
        for (grad, output) in grads.iter_mut().zip(&self.outputs) {
            if self.fills_with_zeros && grad.is_none() {
                *grad = Some(output.zeros_like()?);
            }
        }
        let result = call_python(|py| (self.on_gradients)(py, grads).map_err(from_python));
        result.unwrap_or_else(|| Ok(vec![None; self.base.num_outputs()]))
    }
}

/// Hooks that see the gradients of the inputs and outputs of a module (`torch.utils.hooks.BackwardHook`).
///
/// The arguments of the module go through a node, and its results through another one. The backward pass
/// comes to the node of the results first, which notes the gradients there, and to the node of the
/// arguments at the end, which calls the hooks with both.
struct BackwardHook {
    module: Py<PyAny>,
    hooks: Vec<Py<PyAny>>,
    pre_hooks: Vec<Py<PyAny>>,
    /// The gradients of the results, between the two nodes.
    grad_outputs: Mutex<Option<Py<PyTuple>>>,
    inputs: Mutex<Places>,
}

/// Where the tensors are among the arguments or results.
#[derive(Clone, Default)]
struct Places {
    count: usize,
    /// `None` if no gradient is recorded for them.
    tensors: Option<Vec<usize>>,
}

/// The arguments or results with `None` for what is no tensor.
fn pack_with_none<'py>(
    py: Python<'py>,
    places: &Places,
    grads: Vec<Option<Tensor>>,
) -> PyResult<Bound<'py, PyTuple>> {
    let mut objects = vec![py.None().into_bound(py); places.count];
    for (place, grad) in places.tensors.iter().flatten().zip(grads) {
        if let Some(grad) = grad {
            objects[*place] = wrap(py, grad)?;
        }
    }
    PyTuple::new(py, objects)
}

fn unpack_none(places: &Places, objects: &Bound<'_, PyTuple>) -> PyResult<Vec<Option<Tensor>>> {
    let places = places.tensors.iter().flatten();
    places
        .map(|place| Ok(as_tensor(&objects.get_item(*place)?).map(Tensor::shallow_clone)))
        .collect()
}

/// The gradients that a hook has returned, as a tuple of the right length.
fn replacement<'py>(
    result: &Bound<'py, PyAny>,
    expected: usize,
    kind: &str,
    what: &str,
) -> PyResult<Option<Bound<'py, PyTuple>>> {
    if result.is_none() {
        return Ok(None);
    }
    let count = result.len()?;
    if count != expected {
        return Err(PyRuntimeError::new_err(format!(
            "Backward {kind} returned an invalid number of {what}, got {count}, but expected {expected}"
        )));
    }
    let items = result.try_iter()?.collect::<PyResult<Vec<_>>>()?;
    PyTuple::new(result.py(), items).map(Some)
}

impl BackwardHook {
    fn new(
        module: &Bound<'_, PyAny>,
        hooks: Vec<Bound<'_, PyAny>>,
        pre_hooks: Vec<Bound<'_, PyAny>>,
    ) -> Arc<BackwardHook> {
        let unbind = |hooks: Vec<Bound<'_, PyAny>>| hooks.into_iter().map(Bound::unbind).collect();
        Arc::new(BackwardHook {
            module: module.clone().unbind(),
            hooks: unbind(hooks),
            pre_hooks: unbind(pre_hooks),
            grad_outputs: Mutex::new(None),
            inputs: Mutex::default(),
        })
    }

    fn grad_outputs(&self) -> std::sync::MutexGuard<'_, Option<Py<PyTuple>>> {
        self.grad_outputs.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn input_places(&self) -> std::sync::MutexGuard<'_, Places> {
        self.inputs.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn setup_input_hook<'py>(
        self: &Arc<BackwardHook>,
        args: &Bound<'py, PyTuple>,
    ) -> PyResult<Bound<'py, PyTuple>> {
        let hook = self.clone();
        let (args, places) = apply_on_tensors(args, true, |places| {
            Box::new(move |py, grads| hook.on_grad_inputs(py, &places, grads))
        })?;
        *self.input_places() = places;
        Ok(args)
    }

    fn setup_output_hook<'py>(
        self: &Arc<BackwardHook>,
        result: Object<'py>,
    ) -> PyResult<Object<'py>> {
        let py = result.py();
        let hook = self.clone();
        let make = |places: Places| -> OnGradients {
            Box::new(move |py, grads| hook.on_grad_outputs(py, &places, grads))
        };
        match result.cast_into::<PyTuple>() {
            Ok(results) => Ok(apply_on_tensors(&results, false, make)?.0.into_any()),
            Err(other) => {
                let results = PyTuple::new(py, [other.into_inner()])?;
                apply_on_tensors(&results, false, make)?.0.get_item(0)
            }
        }
    }

    fn on_grad_inputs(
        &self,
        py: Python<'_>,
        places: &Places,
        grads: Vec<Option<Tensor>>,
    ) -> PyResult<Vec<Option<Tensor>>> {
        let grad_outputs = self.grad_outputs().take();
        // The gradient has come past the results of the module, as in a second backward pass.
        let Some(grad_outputs) = grad_outputs else { return Ok(grads) };
        let mut grad_inputs = pack_with_none(py, places, grads)?;
        for hook in &self.hooks {
            let result = hook.bind(py).call1((&self.module, &grad_inputs, &grad_outputs))?;
            if let Some(new) = replacement(&result, places.count, "hook", "grad_input")? {
                grad_inputs = new;
            }
        }
        unpack_none(places, &grad_inputs)
    }

    fn on_grad_outputs(
        &self,
        py: Python<'_>,
        places: &Places,
        grads: Vec<Option<Tensor>>,
    ) -> PyResult<Vec<Option<Tensor>>> {
        let mut grad_outputs = pack_with_none(py, places, grads)?;
        for hook in &self.pre_hooks {
            let result = hook.bind(py).call1((&self.module, &grad_outputs))?;
            if let Some(new) = replacement(&result, places.count, "pre hook", "grad_output")? {
                grad_outputs = new;
            }
        }
        let inputs = self.input_places().clone();
        if inputs.tensors.is_some() {
            *self.grad_outputs() = Some(grad_outputs.clone().unbind());
        } else {
            warn(
                py,
                "Full backward hook is firing when gradients are computed with respect to module outputs \
                 since no inputs require gradients. See \
                 https://docs.pytorch.org/docs/main/generated/torch.nn.Module.html#torch.nn.Module.register_full_backward_hook \
                 for more details.",
            )?;
            let grad_inputs = pack_with_none(py, &inputs, Vec::new())?;
            for hook in &self.hooks {
                let result = hook.bind(py).call1((&self.module, &grad_inputs, &grad_outputs))?;
                let is_nothing = match result.cast::<PyTuple>() {
                    Ok(result) => result.iter().all(|grad| grad.is_none()),
                    Err(_) => result.is_none(),
                };
                if !is_nothing {
                    return Err(PyRuntimeError::new_err(
                        "Backward hook for Modules where no input requires gradient should always return \
                         None or None for all gradients.",
                    ));
                }
            }
        }
        unpack_none(places, &grad_outputs)
    }
}

/// Sends the tensors among the objects through a node, if a gradient is recorded for them
/// (`_apply_on_tensors`).
fn apply_on_tensors<'py>(
    objects: &Bound<'py, PyTuple>,
    fills_with_zeros: bool,
    make: impl FnOnce(Places) -> OnGradients,
) -> PyResult<(Bound<'py, PyTuple>, Places)> {
    let py = objects.py();
    let mut places = Places { count: objects.len(), tensors: None };
    let mut items: Vec<Object<'py>> = objects.iter().collect();
    let indices: Vec<usize> = (0..items.len()).filter(|i| is_tensor(&items[*i])).collect();
    let tensors: Vec<Tensor> =
        indices.iter().filter_map(|i| as_tensor(&items[*i]).map(Tensor::shallow_clone)).collect();
    if !torch2rust_autograd::compute_requires_grad(tensors.iter().map(Some)) {
        return Ok((objects.clone(), places));
    }
    places.tensors = Some(indices.clone());
    let on_gradients = make(places.clone());
    let outputs = without_gil(py, || {
        let edges = tensors.iter().map(|tensor| {
            if tensor.requires_grad() { gradient_edge(tensor) } else { Ok(None::<Edge>) }
        });
        let base = NodeBase::new(edges.collect::<torch2rust::Result<_>>()?);
        let alias = |tensor: &Tensor| {
            let own = tensor.as_impl();
            Tensor::from_impl(Arc::new(own.shallow_copy_and_detach(own.version_counter())))
        };
        let outputs: Vec<Tensor> = tensors.iter().map(alias).collect();
        let metadata = outputs.iter().map(InputMetadata::new).collect();
        let node = BackwardHookFunctionBackward {
            base,
            outputs: metadata,
            fills_with_zeros,
            on_gradients,
        };
        let node: Arc<dyn Node> = Arc::new(node);
        let with_grad = tensors.iter().zip(&outputs);
        let with_grad = with_grad.map(|(input, output)| input.requires_grad().then_some(output));
        set_history(with_grad, &node)?;
        Ok(outputs)
    })?;
    for (place, output) in indices.into_iter().zip(outputs) {
        items[place] = wrap(py, output)?;
    }
    // A tuple whose parts have names stays one.
    let class = objects.get_type();
    let items = if class.is(py.get_type::<PyTuple>()) {
        PyTuple::new(py, items)?
    } else {
        class.call1(PyTuple::new(py, items)?)?.cast_into()?
    };
    Ok((items, places))
}
