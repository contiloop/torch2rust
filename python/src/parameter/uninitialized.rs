// SPDX-License-Identifier: BSD-3-Clause
//! Parameters and buffers whose shape is inferred on the first forward pass.

use super::*;
use crate::class::{KnownClass, NewClass};
use crate::python_variable::{as_tensor, parameter_class};
use crate::utils::disable_torch_function::{class_method, default_torch_function};
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::types::PyTuple;
use torch2rust_c10::DimVector;

static MIXIN: KnownClass = KnownClass::new();
const MODULE: &str = "torch2rust.nn.parameter";

#[pyfunction]
pub fn is_lazy(param: &Bound<'_, PyAny>) -> bool {
    MIXIN.has(param)
}

fn construct<'py>(r: &PythonArgs<'_, 'py>, buffer: bool) -> PyResult<Object<'py>> {
    let cls = r.required(0)?;
    let cls = crate::autograd::python_variable_methods::check_subtype(&cls)?;
    let requires_grad = r.truth(1)?;
    let (device, dtype) = crate::nn::settings::read_factory(r, 2)?;
    let tensor = without_gil(r.py(), || {
        let empty = ops::empty::call(&[0], dtype, None, device, None, None)?;
        ops::requires_grad_::call(&empty, requires_grad)
    })?;
    let value = wrap_with_class(tensor, cls)?;
    if buffer {
        value.setattr("_is_buffer", true)?;
        value.setattr("persistent", r.truth(4)?)?;
    }
    Ok(value)
}

fn parameter<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    construct(r, false)
}

fn buffer<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    construct(r, true)
}

fn materialize<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let object = r.self_object();
    let tensor = as_tensor(object).ok_or_else(|| PyTypeError::new_err("expected a Tensor"))?;
    let shape: DimVector = r.get(0)?;
    let (device, dtype) = crate::nn::settings::read_factory(r, 1)?;
    without_gil(r.py(), || {
        let data = ops::empty::call(
            &shape,
            Some(dtype.unwrap_or_else(|| tensor.dtype())),
            None,
            Some(device.unwrap_or_else(|| tensor.device())),
            None,
            None,
        )?;
        tensor.try_set_data(&data)
    })?;
    object.setattr("__class__", object.getattr("cls_to_become")?)?;
    Ok(r.py().None().into_bound(r.py()))
}

fn repr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let name = r.self_object().get_type().name()?;
    Ok(format!("<{name}>").into_pyobject(r.py())?.into_any())
}

fn deepcopy<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let obj = r.self_object();
    let copy = obj.get_type().call1((
        obj.getattr("requires_grad")?,
        obj.getattr("device")?,
        obj.getattr("dtype")?,
    ))?;
    r.required(0)?.set_item(obj.as_ptr() as usize, &copy)?;
    Ok(copy)
}

#[pyfunction]
fn shape(_object: &Bound<'_, PyAny>) -> PyResult<()> {
    Err(PyRuntimeError::new_err(
        "Can't access the shape of an uninitialized parameter or buffer. Call forward to initialize the parameters before accessing their attributes.",
    ))
}

fn share<'py>(_: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    Err(PyRuntimeError::new_err(
        "Can't share memory on an uninitialized parameter or buffer. Call forward to initialize the parameters before calling module.share_memory().",
    ))
}

#[pyfunction]
#[pyo3(signature = (cls, func, types, args=None, kwargs=None))]
fn dispatch<'py>(
    cls: &Bound<'py, PyType>,
    func: &Bound<'py, PyAny>,
    types: &Bound<'py, PyAny>,
    args: Option<Bound<'py, PyTuple>>,
    kwargs: Option<&Bound<'py, PyDict>>,
) -> PyResult<Object<'py>> {
    let name: String = func.getattr("__name__")?.extract()?;
    if matches!(
        name.as_str(),
        "__hash__"
            | "size"
            | "copy_"
            | "is_complex"
            | "is_floating_point"
            | "half"
            | "float"
            | "double"
            | "char"
            | "short"
            | "int"
            | "long"
            | "cuda"
            | "cpu"
            | "to"
            | "get_device"
            | "_has_compatible_shallow_copy_type"
            | "__get__"
            | "__set__"
    ) {
        return default_torch_function(cls, func, types, args, kwargs);
    }
    Err(PyValueError::new_err(format!(
        "Attempted to use an uninitialized parameter in {func}. Call forward to initialize the parameters before calling torch functions"
    )))
}

pub(super) fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let mixin = NewClass {
        name: "UninitializedTensorMixin",
        module: MODULE,
        doc: "A tensor awaiting shape inference.",
        base: None,
        methods: vec![
            binding!(
                Class,
                c"materialize",
                ["materialize(IntArrayRef shape, Device? device=None, ScalarType? dtype=None)"],
                materialize
            ),
            binding!(Class, c"__repr__", ["__repr__()"], repr),
            binding!(Class, c"__deepcopy__", ["__deepcopy__(PyObject* memo)"], deepcopy),
            binding!(Class, c"share_memory_", ["share_memory_()"], share),
        ],
    }
    .make(py)?;
    mixin.setattr(
        "shape",
        py.import("builtins")?.getattr("property")?.call1((wrap_pyfunction!(shape, module)?,))?,
    )?;
    mixin.setattr(
        "__torch_function__",
        class_method(py, wrap_pyfunction!(dispatch, module)?.into_any())?,
    )?;
    MIXIN.set(&mixin);
    module.add("UninitializedTensorMixin", &mixin)?;
    module.add_function(wrap_pyfunction!(is_lazy, module)?)?;
    let param = binding!(
        Torch,
        c"__new__",
        [
            "__new__(PyObject* cls, bool requires_grad=True, Device? device=None, ScalarType? dtype=None)"
        ],
        parameter
    );
    let buf = binding!(
        Torch,
        c"__new__",
        [
            "__new__(PyObject* cls, bool requires_grad=False, Device? device=None, ScalarType? dtype=None, bool persistent=True)"
        ],
        buffer
    );
    for (name, base, constructor) in [
        ("UninitializedParameter", parameter_class(py), param),
        ("UninitializedBuffer", tensor_class(py), buf),
    ] {
        let namespace = PyDict::new(py);
        namespace.set_item("__module__", MODULE)?;
        namespace.set_item("__new__", constructor.function(py, MODULE)?)?;
        namespace.set_item("cls_to_become", base)?;
        let class = py.get_type::<PyType>().call1((name, (&mixin, base), namespace))?;
        module.add(name, class)?;
    }
    Ok(())
}
