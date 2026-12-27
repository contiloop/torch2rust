// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/attention/__init__.py
//   partial torch/nn/attention/_registry.py (missing: external FA3 and FA4 kernels)

//! Scaled dot product attention settings shared with the ATen dispatcher.

use crate::exceptions::without_gil;
use crate::python_variable::{is_tensor, tensor_of};
use crate::utils::python_arg_parser::type_name;
use pyo3::exceptions::{
    PyAssertionError, PyModuleNotFoundError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use torch2rust_aten::native::transformers::attention::{
    self, CUDNN, FLASH_ATTENTION, MATH, MEMORY_EFFICIENT, OVERRIDEABLE, SdpSettings,
};

const MEMBERS: [(&str, i32); 6] = [
    ("ERROR", -1),
    ("MATH", MATH as i32),
    ("FLASH_ATTENTION", FLASH_ATTENTION as i32),
    ("EFFICIENT_ATTENTION", MEMORY_EFFICIENT as i32),
    ("CUDNN_ATTENTION", CUDNN as i32),
    ("OVERRIDEABLE", OVERRIDEABLE as i32),
];

#[pyclass(name = "SDPBackend", module = "torch2rust.nn.attention", frozen, eq)]
#[derive(PartialEq)]
struct Backend {
    #[pyo3(get)]
    value: i32,
}

#[pymethods]
impl Backend {
    #[new]
    #[pyo3(signature=(value, /))]
    fn new(value: i32) -> Self {
        Self { value }
    }
    #[getter]
    fn name(&self) -> &'static str {
        MEMBERS.iter().find(|(_, i)| *i == self.value).map_or("???", |(name, _)| name)
    }
    fn __int__(&self) -> i32 {
        self.value
    }
    fn __index__(&self) -> i32 {
        self.value
    }
    fn __hash__(&self) -> isize {
        self.value as isize
    }
    fn __str__(&self) -> String {
        format!("SDPBackend.{}", self.name())
    }
    fn __repr__(&self) -> String {
        format!("<{}: {}>", self.__str__(), self.value)
    }
    fn __reduce__<'py>(&self, py: Python<'py>) -> (Bound<'py, pyo3::types::PyType>, (i32,)) {
        (py.get_type::<Self>(), (self.value,))
    }
}

#[pyclass(name = "SDPAParams", module = "torch2rust.backends.cuda", frozen, get_all)]
struct Params {
    query: Py<PyAny>,
    key: Py<PyAny>,
    value: Py<PyAny>,
    attn_mask: Py<PyAny>,
    dropout: f64,
    is_causal: bool,
    enable_gqa: bool,
}

#[pymethods]
impl Params {
    #[new]
    #[pyo3(signature=(query,key,value,attn_mask,dropout,is_causal,enable_gqa,/))]
    fn new(
        query: &Bound<'_, PyAny>,
        key: &Bound<'_, PyAny>,
        value: &Bound<'_, PyAny>,
        attn_mask: &Bound<'_, PyAny>,
        dropout: f64,
        is_causal: &Bound<'_, PyAny>,
        enable_gqa: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        if ![query, key, value].into_iter().all(is_tensor)
            || !(attn_mask.is_none() || is_tensor(attn_mask))
        {
            return Err(PyTypeError::new_err(
                "expected query, key and value tensors and an optional tensor mask",
            ));
        }
        let flag = |v: &Bound<'_, PyAny>| -> PyResult<bool> {
            if v.is_none() {
                return Ok(false);
            }
            v.call_method0("__index__")
                .and_then(|n| n.is_truthy())
                .map_err(|_| PyTypeError::new_err("expected a boolean flag"))
        };
        Ok(Self {
            query: query.clone().unbind(),
            key: key.clone().unbind(),
            value: value.clone().unbind(),
            attn_mask: attn_mask.clone().unbind(),
            dropout,
            is_causal: flag(is_causal)?,
            enable_gqa: flag(enable_gqa)?,
        })
    }
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        for t in [&self.query, &self.key, &self.value, &self.attn_mask] {
            visit.call(t)?;
        }
        Ok(())
    }
}

fn can_use(py: Python<'_>, p: &Params, id: u8) -> PyResult<bool> {
    let [q, k, v] = [&p.query, &p.key, &p.value].map(|t| tensor_of(t.bind(py)).shallow_clone());
    let mask = p.attn_mask.bind(py);
    let mask = (!mask.is_none()).then(|| tensor_of(mask).shallow_clone());
    without_gil(py, || {
        if !SdpSettings::current().enabled(id) || !q.device().is_cuda() {
            return Ok(false);
        }
        let (flash, efficient) =
            attention::cuda_candidates(&q, &k, &v, mask.as_ref(), p.is_causal, p.enable_gqa)?;
        Ok(if id == FLASH_ATTENTION { flash } else { efficient })
    })
}

#[pyfunction(signature=(params,debug=false))]
fn can_use_flash_attention(py: Python<'_>, params: &Params, debug: bool) -> PyResult<bool> {
    let _ = debug;
    can_use(py, params, FLASH_ATTENTION)
}

#[pyfunction(signature=(params,debug=false))]
fn can_use_efficient_attention(py: Python<'_>, params: &Params, debug: bool) -> PyResult<bool> {
    let _ = debug;
    can_use(py, params, MEMORY_EFFICIENT)
}

#[pyclass(module = "torch2rust.nn.attention")]
struct KernelContext {
    backends: Py<PyAny>,
    set_priority: bool,
    previous: Option<SdpSettings>,
}

impl Drop for KernelContext {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            previous.restore();
        }
    }
}

#[pymethods]
impl KernelContext {
    fn __enter__<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        if self.previous.is_some() {
            return Err(PyRuntimeError::new_err("context has already been entered"));
        }
        let given = self.backends.bind(py);
        let values = if given.is_instance_of::<Backend>() {
            PyList::new(py, [given])?
        } else if let Ok(list) = given.cast::<PyList>() {
            list.clone()
        } else {
            return Err(PyAssertionError::new_err(format!(
                "Backend must be an instance of SDPBackend or a list of SDPBackend instances, got {}",
                type_name(given)
            )));
        };
        let unique = py.get_type::<PyDict>().call_method1("fromkeys", (values,))?;
        let mut enabled = 0;
        let mut priority = Vec::new();
        for item in unique.try_iter()? {
            let item = item?;
            if let Ok(b) = item.cast::<Backend>() {
                let id = b.get().value;
                if (0..5).contains(&id) {
                    enabled |= 1 << id;
                }
            }
            if self.set_priority {
                let id = py.import("builtins")?.getattr("int")?.call1((item,))?.extract::<i32>()?;
                if (0..5).contains(&id) {
                    priority.push(id as u8);
                }
            }
        }
        let state = PyDict::new(py);
        self.previous = Some(SdpSettings::enter(enabled, &priority));
        Ok(state)
    }
    #[pyo3(signature=(*_args))]
    fn __exit__(&mut self, _args: &Bound<'_, PyTuple>) {
        if let Some(old) = self.previous.take() {
            old.restore();
        }
    }
    fn _recreate_cm(&self, py: Python<'_>) -> Self {
        Self {
            backends: self.backends.clone_ref(py),
            set_priority: self.set_priority,
            previous: None,
        }
    }
    fn __call__<'py>(
        slf: &Bound<'py, Self>,
        func: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        slf.py()
            .import("contextlib")?
            .getattr("ContextDecorator")?
            .call_method1("__call__", (slf, func))
    }
    fn __traverse__(&self, visit: pyo3::PyVisit<'_>) -> Result<(), pyo3::PyTraverseError> {
        visit.call(&self.backends)
    }
}

#[pyfunction(signature=(backends,set_priority=false))]
fn sdpa_kernel(backends: Py<PyAny>, set_priority: bool) -> KernelContext {
    KernelContext { backends, set_priority, previous: None }
}

#[pyfunction]
fn _get_sdp_priority_order() -> Vec<i32> {
    SdpSettings::current().priority().into_iter().map(i32::from).collect()
}

macro_rules! flag {
    ($get:ident,$set:ident,$id:ident) => {
        #[pyfunction]
        fn $get() -> bool {
            SdpSettings::current().enabled($id)
        }
        #[pyfunction]
        fn $set(enabled: &Bound<'_, PyAny>) -> PyResult<()> {
            let flag = enabled
                .extract::<bool>()
                .map_err(|_| PyRuntimeError::new_err("expected a bool"))?;
            SdpSettings::enable($id, flag);
            Ok(())
        }
    };
}
flag!(flash_sdp_enabled, enable_flash_sdp, FLASH_ATTENTION);
flag!(math_sdp_enabled, enable_math_sdp, MATH);
flag!(mem_efficient_sdp_enabled, enable_mem_efficient_sdp, MEMORY_EFFICIENT);
flag!(cudnn_sdp_enabled, enable_cudnn_sdp, CUDNN);

fn registry(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    py.import("torch2rust._C._attention")
}

#[pyfunction(signature=(r#impl,*,register_fn))]
fn register_flash_attention_impl(
    py: Python<'_>,
    r#impl: &str,
    register_fn: &Bound<'_, PyAny>,
) -> PyResult<()> {
    registry(py)?.getattr("_FLASH_ATTENTION_IMPLS")?.set_item(r#impl, register_fn)
}

#[pyfunction]
fn list_flash_attention_impls(py: Python<'_>) -> PyResult<Vec<String>> {
    let mut names = registry(py)?
        .getattr("_FLASH_ATTENTION_IMPLS")?
        .call_method0("keys")?
        .try_iter()?
        .map(|x| x?.extract::<String>())
        .collect::<PyResult<Vec<_>>>()?;
    names.sort();
    Ok(names)
}

#[pyfunction]
fn current_flash_attention_impl(py: Python<'_>) -> PyResult<Option<String>> {
    let active = registry(py)?.getattr("_FLASH_ATTENTION_ACTIVE")?;
    if active.is_none() { Ok(None) } else { active.get_item(0)?.extract().map(Some) }
}

#[pyfunction(signature=(_raise_warn=true))]
fn restore_flash_attention_impl(py: Python<'_>, _raise_warn: bool) -> PyResult<()> {
    let module = registry(py)?;
    let active = module.getattr("_FLASH_ATTENTION_ACTIVE")?;
    if !active.is_none() {
        active.get_item(1)?.call_method0("remove")?;
    } else if _raise_warn {
        py.import("logging")?
            .call_method1("getLogger", ("torch2rust.nn.attention._registry",))?
            .call_method1(
                "warning",
                ("Trying to restore default FA2 impl when no custom impl was activated",),
            )?;
    }
    module.setattr("_FLASH_ATTENTION_ACTIVE", py.None())
}

#[pyfunction]
fn activate_flash_attention_impl(py: Python<'_>, r#impl: &str) -> PyResult<()> {
    restore_flash_attention_impl(py, false)?;
    let module = registry(py)?;
    let entries = module.getattr("_FLASH_ATTENTION_IMPLS")?;
    let Some(register) = entries.cast::<PyDict>()?.get_item(r#impl)? else {
        let names = PyList::new(py, list_flash_attention_impls(py)?)?;
        return Err(PyValueError::new_err(format!(
            "Unknown flash attention impl '{impl_name}'. Available implementations: {names}",
            impl_name = r#impl
        )));
    };
    if register.is_none() {
        return Err(PyModuleNotFoundError::new_err(format!(
            "{impl_name} external flash attention kernels are unavailable in torch2rust",
            impl_name = r#impl
        )));
    }
    let handle = register.call0()?;
    if !handle.is_none() {
        module.setattr("_FLASH_ATTENTION_ACTIVE", (r#impl, handle))?;
    }
    Ok(())
}

pub fn init(parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = parent.py();
    let module = crate::add_module(parent, "_attention")?;
    module.add_class::<Backend>()?;
    module.add_class::<Params>()?;
    let class = py.get_type::<Backend>();
    let members = PyDict::new(py);
    for (name, value) in MEMBERS {
        let b = Bound::new(py, Backend { value })?;
        class.setattr(name, &b)?;
        members.set_item(name, b)?;
    }
    class.setattr("__members__", members)?;
    parent.add("_SDPBackend", &class)?;
    parent.add("_SDPAParams", py.get_type::<Params>())?;
    parent.add_function(wrap_pyfunction!(_get_sdp_priority_order, parent)?)?;
    let impls = PyDict::new(py);
    for name in ["FA3", "FA4"] {
        impls.set_item(name, py.None())?;
    }
    module.add("_FLASH_ATTENTION_IMPLS", impls)?;
    module.add("_FLASH_ATTENTION_ACTIVE", py.None())?;
    macro_rules! add {($($name:ident),*)=>{$(module.add_function(wrap_pyfunction!($name,&module)?)?;)*};}
    add!(
        sdpa_kernel,
        can_use_flash_attention,
        can_use_efficient_attention,
        flash_sdp_enabled,
        enable_flash_sdp,
        math_sdp_enabled,
        enable_math_sdp,
        mem_efficient_sdp_enabled,
        enable_mem_efficient_sdp,
        cudnn_sdp_enabled,
        enable_cudnn_sdp,
        register_flash_attention_impl,
        list_flash_attention_impls,
        activate_flash_attention_impl,
        current_flash_attention_impl,
        restore_flash_attention_impl
    );
    Ok(())
}
