// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/templates/python_variable_methods.cpp (missing: names, new, type, set_, mtia, xpu, ipu, module_load, __div__)
//   partial torch/_tensor.py (missing: index, reinforce, share_memory_, module_load, stft, istft, names, sparse tensors, register_post_accumulate_grad_hook)

//! The methods of tensors that the original writes by hand.

use crate::autograd::python_hook;
use crate::binding::{Binding, Object, binding};
use crate::exceptions::{OrRaise, without_gil};
use crate::missing::{NotInTorch2rust, is_missing_member};
use crate::python_variable::{is_exact_tensor, tensor_class, tensor_of, wrap, wrap_with_class};
use crate::size::size_object;
use crate::storage::PyUntypedStorage;
use crate::utils::python_arg_parser::{PythonArgs, type_name};
use crate::utils::python_numbers::check_scalar;
use crate::utils::tensor_numpy::tensor_to_numpy;
use crate::utils::wrap_outputs::IntoObject;
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};
use pyo3::{IntoPyObjectExt, ffi};
use torch2rust::{
    BackwardOpts, Device, DeviceType, MemoryFormat, Scalar, ScalarType, Tensor, ToOpts,
};
use torch2rust_aten::{ops, tensor_str, to::ToOptions};
use torch2rust_c10::{Element, torch_error};

/// A number of a tensor with one element.
fn number<T: Element + Send>(object: &Bound<'_, PyAny>) -> PyResult<T> {
    let tensor = tensor_of(object);
    without_gil(object.py(), || {
        if tensor.numel() != 1 {
            return Err(torch_error!(
                Value,
                "only one element tensors can be converted to Python scalars"
            ));
        }
        tensor.try_item()?.to::<T>()
    })
}

fn maybe_warn_requires_grad(object: &Bound<'_, PyAny>) -> PyResult<()> {
    if tensor_of(object).requires_grad() && torch2rust::is_grad_enabled() {
        without_gil(object.py(), || {
            torch2rust_c10::torch_warn_once!(
                "Converting a tensor with requires_grad=True to a scalar may lead to unexpected \
             behavior.\nConsider using tensor.detach() first."
            );
            Ok(())
        })?;
    }
    Ok(())
}

pub fn float_scalar<'py>(object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    maybe_warn_requires_grad(object)?;
    number::<f64>(object)?.into_object(object.py())
}

pub fn integral_scalar<'py>(object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let py = object.py();
    if !tensor_of(object).is_floating_point() {
        return number::<i64>(object)?.into_object(py);
    }
    // Python turns the number into an integer of any size, and refuses `nan`.
    number::<f64>(object)?.into_object(py)?.call_method0("__int__")
}

pub fn index_scalar<'py>(object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let tensor = tensor_of(object);
    if !tensor.dtype().is_integral_type(true) || tensor.numel() != 1 {
        return Err(PyTypeError::new_err(
            "only integer tensors of a single element can be converted to an index",
        ));
    }
    number::<i64>(object)?.into_object(object.py())
}

/// `is_nonzero`.
pub fn bool_scalar(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    let tensor = tensor_of(object);
    match tensor.numel() {
        1 => {}
        0 => {
            return Err(PyRuntimeError::new_err(
                "Boolean value of Tensor with no values is ambiguous",
            ));
        }
        _ => {
            return Err(PyRuntimeError::new_err(
                "Boolean value of Tensor with more than one value is ambiguous",
            ));
        }
    }
    Ok(match without_gil(object.py(), || tensor.try_item())? {
        Scalar::Double(value) => value != 0.0,
        Scalar::Long(value) => value != 0,
        Scalar::UInt64(value) => value != 0,
        Scalar::Bool(value) => value,
        Scalar::ComplexDouble(value) => value.re != 0.0 || value.im != 0.0,
    })
}

pub fn length(object: &Bound<'_, PyAny>) -> PyResult<ffi::Py_ssize_t> {
    match tensor_of(object).sizes().first() {
        Some(size) => Ok(*size as ffi::Py_ssize_t),
        None => Err(PyTypeError::new_err("len() of a 0-d tensor")),
    }
}

pub fn iter<'py>(object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    let tensor = tensor_of(object);
    if tensor.dim() == 0 {
        return Err(PyTypeError::new_err("iteration over a 0-d tensor"));
    }
    let rows = without_gil(object.py(), || ops::unbind::call(tensor, 0))?;
    Ok(rows.into_object(object.py())?.try_iter()?.into_any())
}

pub fn positive<'py>(object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    if tensor_of(object).dtype() == ScalarType::Bool {
        return Err(PyRuntimeError::new_err(
            "The `+` operator, on a bool tensor is not supported.",
        ));
    }
    Ok(object.clone())
}

pub fn contains(object: &Bound<'_, PyAny>, element: &Bound<'_, PyAny>) -> PyResult<bool> {
    if !crate::python_variable::is_tensor(element) && !check_scalar(element)? {
        return Err(PyRuntimeError::new_err(format!(
            "Tensor.__contains__ only supports Tensor or scalar, but you passed in a {}.",
            element.get_type()
        )));
    }
    let equal = element.rich_compare(object, pyo3::pyclass::CompareOp::Eq)?;
    bool_scalar(&equal.call_method0("any")?)
}

/// `Tensor.__repr__`.
pub fn repr<'py>(object: &Bound<'py, PyAny>) -> PyResult<Object<'py>> {
    repr_with(object, None)
}

fn repr_with<'py>(object: &Bound<'py, PyAny>, contents: Option<&str>) -> PyResult<Object<'py>> {
    let class = if is_exact_tensor(object) {
        "tensor".to_owned()
    } else {
        object.get_type().name()?.to_string()
    };
    let tensor = tensor_of(object);
    without_gil(object.py(), || tensor_str::tensor_str(tensor, &class, contents))?
        .into_object(object.py())
}

fn size<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if r.idx() == 1 {
        return Err(NotInTorch2rust::error("Tensor.size of a named dimension"));
    }
    match r.get::<Option<i64>>(0)? {
        Some(dim) => r.self_tensor().try_size(dim).or_raise()?.into_object(r.py()),
        None => Ok(size_object(r.py(), &r.self_tensor().sizes())?.into_any()),
    }
}

fn stride<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    if r.idx() == 1 {
        return Err(NotInTorch2rust::error("Tensor.stride of a named dimension"));
    }
    match r.get::<Option<i64>>(0)? {
        Some(dim) => r.self_tensor().try_stride(dim).or_raise()?.into_object(r.py()),
        None => Ok(PyTuple::new(r.py(), r.self_tensor().strides())?.into_any()),
    }
}

fn get_device<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let device = r.self_tensor().device();
    let index = if device.is_cpu() { -1 } else { i64::from(device.index()).max(0) };
    index.into_object(r.py())
}

fn dim<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().dim().into_object(r.py())
}

fn numel<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().numel().into_object(r.py())
}

fn storage_offset<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().storage_offset().into_object(r.py())
}

fn element_size<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().itemsize().into_object(r.py())
}

fn data_ptr<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    let storage = tensor.try_storage().or_raise()?;
    let base = crate::storage::address(r.py(), &storage)?;
    let offset = tensor.storage_offset() as usize * tensor.itemsize();
    (if tensor.numel() == 0 { 0 } else { base + offset }).into_object(r.py())
}

fn is_contiguous<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().is_contiguous(r.get::<MemoryFormat>(0)?).into_object(r.py())
}

fn is_floating_point<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().is_floating_point().into_object(r.py())
}

fn is_inference<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let t = r.self_tensor();
    without_gil(r.py(), || Ok(t.as_impl().is_inference()))?.into_object(r.py())
}

fn is_complex<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().is_complex().into_object(r.py())
}

fn is_signed<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().dtype().is_signed_type().or_raise()?.into_object(r.py())
}

fn is_same_size<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().is_same_size(&*r.tensor(0)?).into_object(r.py())
}

fn is_view<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    r.self_tensor().is_view().into_object(r.py())
}

fn item<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    r.call(|| tensor.try_item())
}

fn contiguous<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (tensor, format) = (r.self_tensor(), r.get::<MemoryFormat>(0)?);
    r.call(|| match tensor.is_contiguous(format) {
        true => Ok(tensor.shallow_clone()),
        false => ops::contiguous::call(tensor, format),
    })
}

fn copy_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (tensor, other) = (r.self_tensor(), r.tensor(0)?);
    let non_blocking = r.get(1)?;
    r.call(|| ops::copy_::call(tensor, &other, non_blocking))
}

/// `x.to` with a device, a type, both, or another tensor (`parse_to_conversion`).
fn to<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (target, opts) = parse_to(r)?;
    let tensor = r.self_tensor();
    r.call(|| tensor.try_to_opts(target, opts))
}

/// The arguments of `Tensor.to` and `Module.to`, which have the same three forms.
pub fn parse_to(r: &PythonArgs) -> PyResult<(ToOptions, ToOpts)> {
    let mut target = ToOptions { device: None, dtype: None };
    let first = match r.idx() {
        0 => {
            target.device = r.get(0)?;
            target.dtype = r.get(1)?;
            2
        }
        1 => {
            target.dtype = r.get(0)?;
            1
        }
        _ => {
            let other = r.tensor(0)?;
            target = ToOptions { device: Some(other.device()), dtype: Some(other.dtype()) };
            1
        }
    };
    let opts = ToOpts {
        non_blocking: r.get(first)?,
        copy: r.get(first + 1)?,
        memory_format: r.get(first + 2)?,
    };
    Ok((target, opts))
}

fn to_device<'py>(
    r: &PythonArgs<'_, 'py>,
    device: Device,
    non_blocking: bool,
    memory_format: Option<MemoryFormat>,
) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    r.call(|| tensor.try_to_opts(device, ToOpts { non_blocking, copy: false, memory_format }))
}

fn cpu<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    to_device(r, Device::from(DeviceType::CPU), false, r.get(0)?)
}

fn cuda<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let device = r.get::<Option<Device>>(0)?.unwrap_or(DeviceType::CUDA.into());
    if !device.is_cuda() {
        return Err(PyRuntimeError::new_err("Invalid device, must be cuda device"));
    }
    to_device(r, device, r.get(1)?, r.get(2)?)
}

/// `x.float()` and the like.
macro_rules! conversions {
    ($($name:ident: $dtype:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let opts = ToOpts { memory_format: r.get(0)?, ..Default::default() };
            let tensor = r.self_tensor();
            r.call(|| tensor.try_to_opts(ScalarType::$dtype, opts))
        }
    )* };
}

conversions! {
    byte: Byte;
    char: Char;
    double: Double;
    float: Float;
    cdouble: ComplexDouble;
    cfloat: ComplexFloat;
    half: Half;
    int: Int;
    long: Long;
    short: Short;
    bool: Bool;
    bfloat16: BFloat16;
}

fn numpy<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    tensor_to_numpy(r.py(), r.self_tensor(), r.get(0)?)
}

/// `Tensor.__array__`, for `numpy.asarray(x)`.
fn array<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let array = tensor_to_numpy(r.py(), r.self_tensor(), false)?;
    let Some(dtype) = r.object(0) else { return Ok(array) };
    let kwargs = PyDict::new(r.py());
    kwargs.set_item("copy", false)?;
    array.call_method("astype", (dtype,), Some(&kwargs))
}

/// `Tensor.__array_wrap__`: NumPy gives the result of its function on a tensor back as one.
fn array_wrap<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let array = r.object(0).ok_or_else(|| PyTypeError::new_err("expected an array"))?;
    crate::utils::tensor_numpy::tensor_from_numpy(&array).and_then(|tensor| wrap(r.py(), tensor))
}

fn requires_grad_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (tensor, requires_grad) = (r.self_tensor(), r.get(0)?);
    r.call(|| ops::requires_grad_::call(tensor, requires_grad))
}

fn nonzero<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    if r.idx() == 1 && r.get(0)? {
        r.call(|| ops::nonzero_numpy::call(tensor))
    } else {
        r.call(|| ops::nonzero::call(tensor))
    }
}

/// `x.tolist()`: lists in lists of numbers of Python, or one number.
fn tolist<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, tensor) = (r.py(), r.self_tensor());
    let sizes = tensor.sizes();
    macro_rules! list {
        ($ty:ty, $to:expr) => {{
            let values = without_gil(py, || {
                let tensor = ops::detach::call(tensor)?;
                $to(&tensor)?.try_to_vec::<$ty>()
            })?;
            nested_list(py, &values, &sizes)
        }};
    }
    match tensor.dtype() {
        ScalarType::Bool => list!(bool, |t: &Tensor| t.try_cpu()),
        ScalarType::UInt64 => list!(u64, |t: &Tensor| t.try_cpu()),
        dtype if dtype.is_integral_type(true) => {
            list!(i64, |t: &Tensor| t.try_cpu()?.try_to(ScalarType::Long))
        }
        dtype if dtype.is_floating_type() => {
            list!(f64, |t: &Tensor| t.try_cpu()?.try_to(ScalarType::Double))
        }
        dtype if dtype.is_complex_type() => {
            let values = without_gil(py, || {
                ops::detach::call(tensor)?
                    .try_to(ScalarType::ComplexDouble)?
                    .try_to_vec::<torch2rust::Complex<f64>>()
            })?;
            let objects: Vec<_> = values
                .iter()
                .map(|z| pyo3::types::PyComplex::from_doubles(py, z.re, z.im))
                .collect();
            nested_list(py, &objects, &sizes)
        }
        _ => Err(NotInTorch2rust::error("Tensor.tolist of this type")),
    }
}

fn nested_list<'py, T>(py: Python<'py>, values: &[T], sizes: &[i64]) -> PyResult<Object<'py>>
where
    T: Clone + IntoPyObject<'py>,
{
    let [size, rest @ ..] = sizes else {
        return values[0].clone().into_bound_py_any(py);
    };
    if rest.is_empty() {
        return Ok(PyList::new(py, values.iter().cloned())?.into_any());
    }
    let step: i64 = rest.iter().product();
    let rows = (0..*size).map(|i| {
        let start = (i * step) as usize;
        nested_list(py, &values[start..start + step as usize], rest)
    });
    Ok(PyList::new(py, rows.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

fn untyped_storage<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let storage = r.self_tensor().try_storage().or_raise()?;
    Ok(Bound::new(r.py(), PyUntypedStorage(storage))?.into_any())
}

fn backward<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let gradient = r.optional_tensor(0)?;
    let inputs = match r.object(3) {
        None => None,
        Some(object) if crate::python_variable::is_tensor(&object) => {
            Some(vec![tensor_of(&object).shallow_clone()])
        }
        Some(object) => {
            let mut inputs = Vec::new();
            for input in object.try_iter()? {
                let input = input?;
                let tensor = crate::python_variable::as_tensor(&input).ok_or_else(|| {
                    PyTypeError::new_err(format!("expected Tensor but got {}", type_name(&input)))
                })?;
                inputs.push(tensor.shallow_clone());
            }
            if inputs.is_empty() {
                return Err(PyRuntimeError::new_err(
                    "`inputs` argument to `backward()` cannot be empty.",
                ));
            }
            Some(inputs)
        }
    };
    let (retain_graph, create_graph) = (r.get(1)?, r.get(2)?);
    let tensor = r.self_tensor();
    r.call(|| {
        tensor.try_backward_opts(BackwardOpts {
            gradient: gradient.as_deref(),
            retain_graph,
            create_graph,
            inputs: inputs.as_deref(),
        })
    })
}

fn retain_grad<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    r.call(|| tensor.try_retain_grad())
}

/// `Tensor.norm`, which has other defaults than the operator.
fn norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    crate::functional::norm(r, tensor, 0)
}

/// `Tensor.split`: one size for all parts, or a list of sizes.
fn split<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    crate::functional::split(r, tensor, 0)
}

fn register_post_accumulate_grad_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    super::graph::post_accumulate(r.py(), r.self_tensor(), &r.required(0)?)
}
fn register_hook<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    python_hook::register_hook(r.self_object(), r.self_tensor(), &r.required(0)?)
}

fn repr_method<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    repr_with(r.self_object(), r.get::<Option<String>>(0)?.as_deref())
}

/// `f"{x:.3f}"` shows the number of a tensor without dimensions.
fn format<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (py, tensor, object) = (r.py(), r.self_tensor(), r.self_object());
    let spec = r.required(0)?;
    if tensor.dim() == 0 && !tensor.is_meta() && object.get_type().is(tensor_class(py)) {
        let number = without_gil(py, || tensor.try_item())?.into_object(py)?;
        return number.call_method1("__format__", (spec,));
    }
    let base = py.import("builtins")?.getattr("object")?;
    base.call_method1("__format__", (object, spec))
}

fn complex<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let value = float_scalar(r.self_object())?;
    r.py().import("builtins")?.getattr("complex")?.call1((value,))
}

fn reversed<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.self_tensor();
    if tensor.dim() == 0 {
        return Ok(r.self_object().clone());
    }
    r.call(|| tensor.try_flip(&[0i64][..]))
}

/// Without the names that are there only to say that they are missing.
fn dir<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let object = r.self_object();
    let names = PyList::empty(r.py());
    for name in object.get_type().dir()?.iter() {
        if !is_missing_member("torch.Tensor", &name.extract::<String>()?) {
            names.append(name)?;
        }
    }
    for name in object.getattr("__dict__")?.try_iter()? {
        names.append(name?)?;
    }
    names.sort()?;
    Ok(names.into_any())
}

/// Another object, of the given class, with the memory of the tensor.
fn as_subclass<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let class = r.required(0)?;
    let class = check_subtype(&class)?;
    let tensor = r.self_tensor();
    wrap_with_class(without_gil(r.py(), || ops::alias::call(tensor))?, class)
}

/// `Tensor._make_subclass(cls, data, require_grad=False)`, with which subclasses make themselves.
fn make_subclass<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let class = r.required(0)?;
    let class = check_subtype(&class)?;
    let (source, require_grad) = (r.tensor(1)?, r.get::<bool>(2)?);
    let tensor = without_gil(r.py(), || {
        let tensor = ops::detach::call(&source)?;
        tensor.as_impl().set_requires_grad(require_grad)?;
        Ok(tensor)
    })?;
    wrap_with_class(tensor, class)
}

/// `TORCH_CHECK_TENSOR_SUBTYPE`.
pub fn check_subtype<'a, 'py>(class: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, PyType>> {
    let error = |message: String| PyTypeError::new_err(message);
    let class = class
        .cast::<PyType>()
        .map_err(|_| error(format!("cls must be a type (got {})", type_name(class))))?;
    if class.is_subclass(&crate::python_variable::tensor_base_class(class.py()))? {
        return Ok(class);
    }
    Err(error(
        "Creating a Tensor subclass from a class that does not inherit from Tensor is not possible. \
         Make sure your class inherits from Tensor."
            .to_owned(),
    ))
}

/// The functions of the class that take no tensor in front.
pub fn static_bindings() -> Vec<&'static Binding> {
    vec![binding!(
        Torch,
        c"_make_subclass",
        ["_make_subclass(PyObject* cls, Tensor data, bool require_grad=False)"],
        make_subclass
    )]
}

/// The methods that the parser of arguments serves.
pub fn bindings() -> Vec<&'static Binding> {
    vec![
        binding!(Tensor, c"apply_", ["apply_(PyObject* callable)"], apply),
        binding!(Tensor, c"map_", ["map_(Tensor other, PyObject* callable)"], map),
        binding!(Tensor, c"map2_", ["map2_(Tensor x, Tensor y, PyObject* callable)"], map2),
        binding!(Tensor, c"_is_view", ["_is_view()"], is_view),
        binding!(
            Tensor,
            c"__repr__",
            ["__repr__(*, std::string? tensor_contents=None)"],
            repr_method
        ),
        binding!(Tensor, c"__format__", ["__format__(PyObject* format_spec)"], format),
        binding!(Tensor, c"__complex__", ["__complex__()"], complex),
        binding!(Tensor, c"__reversed__", ["__reversed__()"], reversed),
        binding!(Tensor, c"__dir__", ["__dir__()"], dir),
        binding!(Tensor, c"as_subclass", ["as_subclass(PyObject* cls)"], as_subclass),
        binding!(
            Tensor,
            c"__deepcopy__",
            ["__deepcopy__(PyObject* memo)"],
            crate::serialization::deepcopy
        ),
        binding!(
            Tensor,
            c"__reduce_ex__",
            ["__reduce_ex__(PyObject* proto)"],
            crate::serialization::reduce_ex
        ),
        binding!(
            Tensor,
            c"register_post_accumulate_grad_hook",
            ["register_post_accumulate_grad_hook(PyObject* hook)"],
            register_post_accumulate_grad_hook
        ),
        binding!(Tensor, c"register_hook", ["register_hook(PyObject* hook)"], register_hook),
        binding!(
            Tensor,
            c"__dlpack__",
            [
                "__dlpack__(PyObject* stream=None, *, PyObject* max_version=None, PyObject* dl_device=None, bool? copy=None)"
            ],
            crate::utils::dlpack::dlpack
        ),
        binding!(
            Tensor,
            c"__dlpack_device__",
            ["__dlpack_device__()"],
            crate::utils::dlpack::dlpack_device
        ),
        binding!(Tensor, c"__array__", ["__array__(PyObject* dtype=None)"], array),
        binding!(
            Tensor,
            c"__array_wrap__",
            ["__array_wrap__(PyObject* array, PyObject* context=None, bool return_scalar=False)"],
            array_wrap
        ),
        binding!(
            Tensor,
            c"backward",
            ["backward(Tensor? gradient=None, bool? retain_graph=None, bool create_graph=False, \
              PyObject* inputs=None)"],
            backward
        ),
        binding!(Tensor, c"bfloat16", ["bfloat16(*, MemoryFormat? memory_format=None)"], bfloat16),
        binding!(Tensor, c"bool", ["bool(*, MemoryFormat? memory_format=None)"], bool),
        binding!(Tensor, c"byte", ["byte(*, MemoryFormat? memory_format=None)"], byte),
        binding!(Tensor, c"cdouble", ["cdouble(*, MemoryFormat? memory_format=None)"], cdouble),
        binding!(Tensor, c"cfloat", ["cfloat(*, MemoryFormat? memory_format=None)"], cfloat),
        binding!(Tensor, c"char", ["char(*, MemoryFormat? memory_format=None)"], char),
        binding!(
            Tensor,
            c"contiguous",
            ["contiguous(*, MemoryFormat memory_format=contiguous_format)"],
            contiguous
        ),
        binding!(
            Tensor,
            c"copy_",
            [
                "copy_(Tensor other, bool non_blocking=False)",
                "copy_(Tensor other, bool async=False)|deprecated"
            ],
            copy_
        ),
        binding!(Tensor, c"cpu", ["cpu(*, MemoryFormat? memory_format=None)"], cpu),
        binding!(
            Tensor,
            c"cuda",
            [
                "cuda(Device? device=None, bool non_blocking=False, *, MemoryFormat? memory_format=None)",
                "cuda(Device? device=None, bool async=False, *, MemoryFormat? memory_format=None)|deprecated"
            ],
            cuda
        ),
        binding!(Tensor, c"data_ptr", ["data_ptr()"], data_ptr),
        binding!(Tensor, c"dim", ["dim()"], dim),
        binding!(Tensor, c"dim_order", ["dim_order(*, PyObject* ambiguity_check=None)"], dim_order),
        binding!(Tensor, c"resize", ["resize(IntArrayRef sizes)"], resize),
        binding!(Tensor, c"resize_as", ["resize_as(Tensor tensor)"], resize_as),
        binding!(Tensor, c"double", ["double(*, MemoryFormat? memory_format=None)"], double),
        binding!(Tensor, c"element_size", ["element_size()"], element_size),
        binding!(Tensor, c"float", ["float(*, MemoryFormat? memory_format=None)"], float),
        binding!(Tensor, c"get_device", ["get_device()"], get_device),
        binding!(Tensor, c"half", ["half(*, MemoryFormat? memory_format=None)"], half),
        binding!(Tensor, c"int", ["int(*, MemoryFormat? memory_format=None)"], int),
        binding!(
            Tensor,
            c"is_contiguous",
            ["is_contiguous(*, MemoryFormat memory_format=contiguous_format)"],
            is_contiguous
        ),
        binding!(Tensor, c"is_inference", ["is_inference()"], is_inference),
        binding!(Tensor, c"is_complex", ["is_complex()"], is_complex),
        binding!(Tensor, c"is_floating_point", ["is_floating_point()"], is_floating_point),
        binding!(Tensor, c"is_same_size", ["is_same_size(Tensor other)"], is_same_size),
        binding!(Tensor, c"is_signed", ["is_signed()"], is_signed),
        binding!(Tensor, c"item", ["item()"], item),
        binding!(Tensor, c"long", ["long(*, MemoryFormat? memory_format=None)"], long),
        binding!(Tensor, c"ndimension", ["ndimension()"], dim),
        binding!(Tensor, c"nelement", ["nelement()"], numel),
        binding!(
            Tensor,
            c"new_tensor",
            ["new_tensor(PyObject* data, *, ScalarType? dtype=None, Device? device=None, bool \
              requires_grad=False)"],
            crate::utils::tensor_new::new_tensor
        ),
        binding!(
            Tensor,
            c"unique",
            [
                "unique(bool sorted=True, bool return_inverse=False, bool return_counts=False, int64_t? dim=None)"
            ],
            crate::functional::tensor_unique
        ),
        binding!(
            Tensor,
            c"unique_consecutive",
            [
                "unique_consecutive(bool return_inverse=False, bool return_counts=False, int64_t? dim=None)"
            ],
            crate::functional::tensor_unique_consecutive
        ),
        binding!(Tensor, c"nonzero", ["nonzero()", "nonzero(*, bool as_tuple)"], nonzero),
        binding!(
            Tensor,
            c"norm",
            [
                "norm(PyObject* p=\"fro\", IntArrayRef[1]? dim=None, bool keepdim=False, ScalarType? \
              dtype=None)"
            ],
            norm
        ),
        binding!(Tensor, c"numel", ["numel()"], numel),
        binding!(Tensor, c"numpy", ["numpy(*, bool force=False)"], numpy),
        binding!(
            Tensor,
            c"requires_grad_",
            ["requires_grad_(bool requires_grad=True)"],
            requires_grad_
        ),
        binding!(Tensor, c"retain_grad", ["retain_grad()"], retain_grad),
        binding!(Tensor, c"short", ["short(*, MemoryFormat? memory_format=None)"], short),
        binding!(Tensor, c"size", ["size(int64_t? dim=None)", "size(Dimname dim)"], size),
        binding!(
            Tensor,
            c"eig",
            ["eig(PyObject* eigenvectors=False)"],
            crate::functional::removed::eig
        ),
        binding!(
            Tensor,
            c"symeig",
            ["symeig(PyObject* eigenvectors=False)"],
            crate::functional::removed::symeig
        ),
        binding!(Tensor, c"solve", ["solve(PyObject* other)"], crate::functional::removed::solve),
        binding!(Tensor, c"lstsq", ["lstsq(PyObject* other)"], crate::functional::removed::lstsq),
        binding!(
            Tensor,
            c"lu",
            ["lu(bool pivot=True, bool get_infos=False)"],
            crate::functional::tensor_lu
        ),
        binding!(Tensor, c"split", ["split(PyObject* split_size, int64_t dim=0)"], split),
        binding!(Tensor, c"storage_offset", ["storage_offset()"], storage_offset),
        binding!(Tensor, c"stride", ["stride(int64_t? dim=None)", "stride(Dimname dim)"], stride),
        binding!(
            Tensor,
            c"to",
            [
                "to(Device device=None, ScalarType dtype=None, bool non_blocking=False, bool \
                 copy=False, *, MemoryFormat? memory_format=None)",
                "to(ScalarType dtype, bool non_blocking=False, bool copy=False, *, MemoryFormat? \
                 memory_format=None)",
                "to(Tensor tensor, bool non_blocking=False, bool copy=False, *, MemoryFormat? \
                 memory_format=None)",
            ],
            to
        ),
        binding!(Tensor, c"tolist", ["tolist()"], tolist),
        binding!(Tensor, c"untyped_storage", ["untyped_storage()"], untyped_storage),
    ]
}

fn apply<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    crate::utils::tensor_apply::apply(r, 0)
}
fn map<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    crate::utils::tensor_apply::apply(r, 1)
}
fn map2<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    crate::utils::tensor_apply::apply(r, 2)
}

fn dim_order<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.self_tensor();
    let (mut strict, mut formats) = (false, Vec::new());
    if let Some(value) = r.object(0) {
        if let Ok(list) = value.cast::<PyList>() {
            strict = true;
            for item in list.iter() {
                formats.push(item.cast::<crate::memory_format::PyMemoryFormat>()?.get().0);
            }
        } else {
            strict = value.extract::<bool>()?;
        }
    }
    let (strides, sizes) = (x.strides(), x.sizes());
    let multiple = strides.windows(2).any(|s| s[0] == s[1]) || sizes.contains(&1);
    if strict && multiple && formats.iter().filter(|&&m| x.is_contiguous(m)).count() != 1 {
        return Err(PyRuntimeError::new_err(
            "The tensor does not have unique dim order, or cannot map to exact one of the given memory formats.",
        ));
    }
    let mut dims: Vec<_> = (0..sizes.len()).collect();
    let contiguous = x.is_contiguous(MemoryFormat::Contiguous);
    let channels = x.is_contiguous(MemoryFormat::ChannelsLast);
    if channels && !contiguous {
        dims[1..].rotate_left(1);
    } else if contiguous == channels {
        dims.reverse();
        for i in 1..dims.len() {
            let mut current = i;
            for j in (0..i).rev() {
                let (a, b) = (dims[j], dims[current]);
                if strides[a] == 0 || strides[b] == 0 {
                    continue;
                }
                if strides[a] < strides[b] {
                    break;
                }
                if strides[a] > strides[b] || sizes[a] > sizes[b] {
                    dims.swap(j, current);
                    current = j;
                }
            }
        }
        if strict && dims.windows(2).any(|p| strides[p[0]] == 0 || strides[p[0]] >= strides[p[1]]) {
            return Err(PyRuntimeError::new_err("The tensor does not have unique dim order."));
        }
        dims.reverse();
    }
    Ok(PyTuple::new(r.py(), dims)?.into_any())
}

fn legacy_resize<'py>(r: &PythonArgs<'_, 'py>, sizes: &[i64], name: &str) -> PyResult<Object<'py>> {
    let input = r.self_tensor();
    r.call(||{
        torch2rust_c10::torch_warn!("non-inplace {name} is deprecated");
        let count=sizes.iter().try_fold(1i64,|n,&d|n.checked_mul(d));
        torch2rust_c10::torch_check!(count==Some(input.numel()) && sizes.iter().all(|&n|n>=0),"autograd's resize can only change the shape of a given tensor, while preserving the number of elements.");
        ops::view::call(&ops::contiguous::call(input,MemoryFormat::Contiguous)?,sizes)
    })
}

fn resize<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    legacy_resize(r, &r.get::<torch2rust_c10::DimVector>(0)?, "resize")
}

fn resize_as<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    legacy_resize(r, &r.tensor(0)?.sizes(), "resize_as")
}
