// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/utils/tensor_new.h (missing: sparse tensors, storages, asarray, frombuffer, functorch, DLPack)
//   partial torch/csrc/utils/tensor_new.cpp (missing: sparse tensors, storages, asarray, frombuffer, functorch, DLPack)

//! Tensors from numbers and lists of Python: `torch.tensor`, `torch.as_tensor` and `torch.Tensor`.

use crate::autograd::python_variable_indexing::is_sequence;
use crate::binding::{Binding, Object, binding, guarded};
use crate::exceptions::{OrRaise, warn, without_gil};
use crate::missing::NotInTorch2rust;
use crate::python_variable::{as_tensor, is_tensor, wrap, wrap_with_class};
use crate::utils::python_arg_parser::{LazyParser, PythonArgs, RawObject, type_name};
use crate::utils::python_numbers::*;
use crate::utils::tensor_numpy::{is_array, tensor_from_numpy, warn_if_not_writeable};
use crate::utils::tuple_call::parse_tuple;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple, PyType};
use std::ptr::null_mut;
use torch2rust::{Device, DeviceType, Element, Scalar, ScalarType, Tensor, ToOpts, promote_types};
use torch2rust_aten::{ops, to::ToOptions};
use torch2rust_c10::{convert, torch_error};

const MAX_DIMS: usize = 128;

fn invalid_type(object: &Bound<'_, PyAny>) -> PyErr {
    PyTypeError::new_err(format!("new(): invalid data type '{}'", type_name(object)))
}

fn is_text(object: &Bound<'_, PyAny>) -> bool {
    object.is_instance_of::<PyString>() || object.is_instance_of::<PyBytes>()
}

fn compute_sizes(data: &Bound<'_, PyAny>) -> PyResult<Vec<i64>> {
    let mut sizes = Vec::new();
    let mut current = data.clone();
    while is_sequence(&current) {
        let length = current.len()?;
        sizes.push(length as i64);
        if sizes.len() > MAX_DIMS {
            let name = type_name(&current);
            return Err(PyValueError::new_err(format!("too many dimensions '{name}'")));
        }
        if length == 0 {
            break;
        }
        current = current.get_item(0).map_err(|_| {
            let name = type_name(&current);
            PyValueError::new_err(format!("could not determine the shape of object type '{name}'"))
        })?;
    }
    Ok(sizes)
}

fn infer_scalar_type(data: &Bound<'_, PyAny>) -> PyResult<ScalarType> {
    // The usual cases first. A `bool` is an `int` of Python as well.
    if data.is_exact_instance_of::<PyFloat>() {
        return Ok(torch2rust::get_default_dtype());
    }
    if is_bool(data) {
        return Ok(ScalarType::Bool);
    }
    if data.is_exact_instance_of::<PyInt>() {
        return Ok(ScalarType::Long);
    }
    if let Some(tensor) = as_tensor(data) {
        return Ok(tensor.dtype());
    }
    if is_array(data)? {
        return Ok(tensor_from_numpy(data)?.dtype());
    }
    if is_numpy_scalar(data)? {
        let array = data.py().import("numpy")?.getattr("asarray")?.call1((data,))?;
        return Ok(tensor_from_numpy(&array)?.dtype());
    }
    if data.is_instance_of::<PyFloat>() {
        return Ok(torch2rust::get_default_dtype());
    }
    if check_long(data)? {
        return Ok(ScalarType::Long);
    }
    if is_complex(data) {
        return torch2rust::get_default_dtype().to_complex_type().or_raise();
    }
    if is_text(data) {
        return Err(invalid_type(data));
    }
    if !is_sequence(data) {
        let name = type_name(data);
        return Err(PyRuntimeError::new_err(format!("Could not infer dtype of {name}")));
    }
    let mut dtype = None;
    for i in 0..data.len()? {
        let item = data.get_item(i)?;
        if item.is(data) {
            return Err(PyTypeError::new_err("new(): self-referential lists are incompatible"));
        }
        let own = infer_scalar_type(&item)?;
        dtype = Some(match dtype {
            None => own,
            Some(dtype) if dtype == own => dtype,
            Some(dtype) => promote_types(dtype, own).or_raise()?,
        });
        if dtype == Some(ScalarType::ComplexDouble) {
            break;
        }
    }
    Ok(dtype.unwrap_or_else(torch2rust::get_default_dtype))
}

/// Appends the numbers in nested sequences to a vector, in row-major order (`recursive_store`).
fn recursive_store<T>(
    data: &Bound<'_, PyAny>,
    sizes: &[i64],
    dim: usize,
    values: &mut Vec<T>,
    unpack: &impl Fn(&Bound<'_, PyAny>) -> PyResult<T>,
) -> PyResult<()> {
    let Some(&size) = sizes.get(dim) else {
        values.push(unpack(data)?);
        return Ok(());
    };
    let check = |length: usize| match length as i64 == size {
        true => Ok(()),
        false => Err(PyValueError::new_err(format!(
            "expected sequence of length {size} at dim {dim} (got {length})"
        ))),
    };
    if let Ok(list) = data.cast::<PyList>() {
        check(list.len())?;
        return list
            .iter()
            .try_for_each(|item| recursive_store(&item, sizes, dim + 1, values, unpack));
    }
    if let Ok(tuple) = data.cast::<PyTuple>() {
        check(tuple.len())?;
        let mut items = tuple.iter();
        return items.try_for_each(|item| recursive_store(&item, sizes, dim + 1, values, unpack));
    }
    let items = data.try_iter().map_err(|_| PyTypeError::new_err("not a sequence"))?;
    check(data.len()?)?;
    for item in items {
        recursive_store(&item?, sizes, dim + 1, values, unpack)?;
    }
    Ok(())
}

/// An integer for a type of integers. A number with a fraction is cut, as Python once did itself.
fn unpack_integral<T: Element>(object: &Bound<'_, PyAny>) -> PyResult<T> {
    if object.is_instance_of::<PyFloat>()
        || as_tensor(object).is_some_and(Tensor::is_floating_point)
    {
        return Scalar::Double(unpack_double(object)?.trunc()).to::<T>().or_raise();
    }
    let object = &index(object)?;
    let number = match as_long_and_overflow(object)? {
        (value, 0) => Scalar::Long(value),
        (_, 1) if T::SCALAR_TYPE == ScalarType::UInt64 => Scalar::from(object.extract::<u64>()?),
        _ => return Err(PyValueError::new_err("Overflow when unpacking long long")),
    };
    number.to::<T>().or_raise()
}

fn unpack_bool(object: &Bound<'_, PyAny>) -> PyResult<bool> {
    if let Some(tensor) = as_tensor(object) {
        return without_gil(object.py(), || tensor.try_item()?.to::<f64>()).map(|v| v != 0.0);
    }
    let has_truth = is_complex(object)
        || object.is_instance_of::<PyInt>()
        || object.is_instance_of::<PyFloat>()
        || is_numpy_bool(object)?;
    if has_truth { object.is_truthy() } else { index(object)?.is_truthy() }
}

/// A tensor on the CPU with the numbers of nested sequences.
pub(super) fn from_sequence(
    data: &Bound<'_, PyAny>,
    sizes: &[i64],
    dtype: ScalarType,
) -> PyResult<Tensor> {
    dtype.check_storage_supported().or_raise()?;
    let py = data.py();
    let capacity = sizes.iter().product::<i64>() as usize;
    macro_rules! store {
        ($ty:ty, $unpack:expr) => {{
            let mut values = Vec::<$ty>::with_capacity(capacity);
            if capacity > 0 {
                recursive_store(data, sizes, 0, &mut values, &$unpack)?;
            }
            without_gil(py, || Tensor::try_from_slice(&values, sizes))
        }};
    }
    // As in C, a number that is too large for a type of floating point becomes infinite.
    match dtype {
        ScalarType::ComplexHalf => store!(torch2rust::Complex<torch2rust::f16>, |v: &_| Ok(
            torch2rust_c10::type_cast::Cast::from_scalar(unpack_scalar(v)?)
        )),
        ScalarType::ComplexFloat => store!(torch2rust::Complex<f32>, |v: &_| Ok(
            torch2rust_c10::type_cast::Cast::from_scalar(unpack_scalar(v)?)
        )),
        ScalarType::ComplexDouble => store!(torch2rust::Complex<f64>, |v: &_| Ok(
            torch2rust_c10::type_cast::Cast::from_scalar(unpack_scalar(v)?)
        )),
        ScalarType::Float => store!(f32, |object: &_| Ok(unpack_double(object)? as f32)),
        ScalarType::Double => store!(f64, unpack_double),
        ScalarType::Half => {
            store!(torch2rust::f16, |object: &_| Ok(convert::<_, f64>(unpack_double(object)?)))
        }
        ScalarType::BFloat16 => {
            store!(torch2rust::bf16, |object: &_| Ok(convert::<_, f64>(unpack_double(object)?)))
        }
        ScalarType::Long => store!(i64, unpack_integral::<i64>),
        ScalarType::Int => store!(i32, unpack_integral::<i32>),
        ScalarType::Short => store!(i16, unpack_integral::<i16>),
        ScalarType::Char => store!(i8, unpack_integral::<i8>),
        ScalarType::Byte => store!(u8, unpack_integral::<u8>),
        ScalarType::UInt16 => store!(u16, unpack_integral::<u16>),
        ScalarType::UInt32 => store!(u32, unpack_integral::<u32>),
        ScalarType::UInt64 => store!(u64, unpack_integral::<u64>),
        ScalarType::Bool => store!(bool, unpack_bool),
        _ => Err(NotInTorch2rust::error(&format!("tensors of the type {}", dtype.name()))),
    }
}

/// How [`from_data`] treats its input.
struct New {
    /// Without one, the numbers decide.
    dtype: Option<ScalarType>,
    device: Option<Device>,
    /// Whether the memory of a tensor or an array is copied when that is not needed.
    copy: bool,
}

/// `internal_new_from_data`.
fn from_data(data: &Bound<'_, PyAny>, new: New) -> PyResult<Tensor> {
    let py = data.py();
    let New { dtype, device, copy } = new;
    if is_text(data) {
        return Err(invalid_type(data));
    }
    let opts = ToOpts { copy, ..Default::default() };
    if let Some(tensor) = as_tensor(data) {
        return without_gil(py, || {
            let source = if copy { ops::detach::call(tensor)? } else { tensor.shallow_clone() };
            source.try_to_opts(ToOptions { device, dtype }, opts)
        });
    }
    if is_array(data)? {
        let tensor = tensor_from_numpy(data)?;
        if !copy {
            warn_if_not_writeable(data)?;
        }
        return without_gil(py, || tensor.try_to_opts(ToOptions { device, dtype }, opts));
    }
    let sizes = compute_sizes(data)?;
    let dtype = dtype.map_or_else(|| infer_scalar_type(data), Ok)?;
    if device.is_some_and(Device::is_meta) {
        return without_gil(py, || ops::empty::call(&sizes, Some(dtype), None, device, None, None));
    }
    let tensor = from_sequence(data, &sizes, dtype)?;
    match device {
        Some(device) if !device.is_cpu() => without_gil(py, || tensor.try_to(device)),
        _ => Ok(tensor),
    }
}

/// `torch.tensor` and `x.new_tensor`.
fn copied<'py>(
    r: &PythonArgs<'_, 'py>,
    new: New,
    requires_grad: bool,
    advice: &str,
) -> PyResult<Object<'py>> {
    let data = r.object(0).map_or_else(|| r.py().None().into_bound(r.py()), |d| d.to_owned());
    if is_tensor(&data) {
        warn(
            r.py(),
            &format!(
                "To copy construct from a tensor, it is recommended to use {advice} or \
                 {advice}.requires_grad_(True), rather than torch.tensor(sourceTensor)."
            ),
        )?;
    }
    let tensor = from_data(&data, new)?;
    without_gil(r.py(), || tensor.as_impl().set_requires_grad(requires_grad))?;
    wrap(r.py(), tensor)
}

fn check_pinned(pin_memory: bool) -> PyResult<()> {
    if pin_memory { Err(NotInTorch2rust::error("pinned memory")) } else { Ok(()) }
}

fn tensor<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    check_pinned(r.get(3)?)?;
    if !r.is_none(5) {
        return Err(NotInTorch2rust::error("named dimensions"));
    }
    let new = New { dtype: r.get(1)?, device: r.get(2)?, copy: true };
    copied(r, new, r.get(4)?, "sourceTensor.detach().clone()")
}

pub fn new_tensor<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let like = r.self_tensor();
    let device = r.get::<Option<Device>>(2)?.unwrap_or(like.device());
    let dtype = r.get::<Option<ScalarType>>(1)?.unwrap_or(like.dtype());
    let new = New { dtype: Some(dtype), device: Some(device), copy: true };
    copied(r, new, r.get(3)?, "sourceTensor.detach().clone()")
}

fn as_tensor_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let data = r.object(0).map_or_else(|| r.py().None().into_bound(r.py()), |d| d.to_owned());
    let new = New { dtype: r.get(1)?, device: r.get(2)?, copy: false };
    wrap(r.py(), from_data(&data, new)?)
}

/// `sequenceToVariable`: a list that selects elements. An empty one is a list of integers.
pub fn indexing_tensor_from_data(tensor: &Tensor, data: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    // Lists of `bool` are masks. Everything else must be an integer.
    let inferred = infer_scalar_type(data)?;
    let is_mask = matches!(inferred, ScalarType::Byte | ScalarType::Bool);
    let dtype = if is_mask { inferred } else { ScalarType::Long };
    from_data(data, New { dtype: Some(dtype), device: Some(tensor.device()), copy: false })
}

/// The value of `x[index] = value`: a tensor, or a number in the type of `x`.
pub fn value_to_tensor(
    py: Python<'_>,
    like: &Tensor,
    value: &Bound<'_, PyAny>,
) -> PyResult<Tensor> {
    if let Some(tensor) = as_tensor(value) {
        return Ok(tensor.shallow_clone());
    }
    let is_number = is_bool(value)
        || value.is_instance_of::<PyFloat>()
        || is_complex(value)
        || check_long(value)?;
    if !is_number {
        return Err(PyTypeError::new_err(format!(
            "can't assign a {} to a torch.{} tensor",
            type_name(value),
            like.dtype().name()
        )));
    }
    let number = unpack_scalar(value)?;
    let (dtype, device) = (Some(like.dtype()), Some(like.device()));
    without_gil(py, || ops::full::call(&[], number, dtype, None, device, None))
}

/// `torch.Tensor(...)`: a size or numbers, in the default type (`legacy_tensor_ctor`).
fn legacy_new(args: &Bound<'_, PyTuple>, kwargs: Option<&Bound<'_, PyDict>>) -> PyResult<Tensor> {
    static PARSER: LazyParser = LazyParser::new(&[
        "new(*, Device? device=None)",
        "new(Tensor other)",
        "new(Tensor other, *, Device? device=None)|hidden",
        "new(SymIntArrayRef size, *, Device? device=None)",
        "new(PyObject* data, *, Device? device=None)",
    ]);
    let py = args.py();
    let dtype = Some(torch2rust::get_default_dtype());
    parse_tuple(&PARSER, args, kwargs, |r| {
        let device = match r.idx() {
            0 => r.get::<Option<Device>>(0)?,
            1 => None,
            _ => r.get::<Option<Device>>(1)?,
        };
        if device.is_some_and(|device| device.device_type() != DeviceType::CPU) {
            let error = torch_error!(
                Runtime,
                "legacy constructor expects device type: cpu but device type: {} was passed",
                device.unwrap_or_default_device()
            );
            return Err(error).or_raise();
        }
        let empty = |sizes: &[i64]| {
            without_gil(py, || ops::empty::call(sizes, dtype, None, None, None, None))
        };
        match r.idx() {
            0 => empty(&[0]),
            1 | 2 => {
                let other = r.tensor(0)?;
                without_gil(py, || ops::alias::call(&other))
            }
            _ => {
                let data = args.get_item(0).or_else(|_| {
                    let name = if r.idx() == 3 { "size" } else { "data" };
                    let kwargs = kwargs.ok_or_else(|| PyTypeError::new_err("no arguments"))?;
                    kwargs.as_any().get_item(name)
                })?;
                // A list of integers has the numbers, and only a `Size` the size.
                let is_size = data.get_type().name()? == "Size" || check_long(&data)?;
                if r.idx() == 3 && (is_size || args.len() > 1) {
                    return empty(&r.get::<torch2rust_c10::DimVector>(0)?);
                }
                if !is_sequence(&data) && !is_array(&data)? {
                    return Err(PyTypeError::new_err(format!(
                        "new(): data must be a sequence (got {})",
                        type_name(&data)
                    )));
                }
                from_data(&data, New { dtype, device: None, copy: false })
            }
        }
    })
}

/// The constructor of the class of tensors and its subclasses.
pub unsafe extern "C" fn new(
    class: *mut ffi::PyTypeObject,
    args: RawObject,
    kwargs: RawObject,
) -> RawObject {
    // SAFETY: Python calls this as a constructor: with a class, a tuple, and a dictionary or null.
    unsafe {
        guarded(null_mut(), |py| {
            let class = Borrowed::from_ptr(py, class.cast()).cast_unchecked::<PyType>();
            let args = Borrowed::from_ptr(py, args).cast_unchecked::<PyTuple>();
            let kwargs = Bound::from_borrowed_ptr_or_opt(py, kwargs);
            let kwargs = kwargs.map(|kwargs| kwargs.cast_into_unchecked::<PyDict>());
            if class.is(crate::python_variable::tensor_base_class(py)) {
                return Err(PyRuntimeError::new_err(
                    "Cannot directly construct TensorBase; subclass it and then construct that",
                ));
            }
            wrap_with_class(legacy_new(&args, kwargs.as_ref())?, &class).map(Bound::into_ptr)
        })
    }
}

/// For the message about a device that is there.
trait UnwrapDevice {
    fn unwrap_or_default_device(self) -> Device;
}

impl UnwrapDevice for Option<Device> {
    fn unwrap_or_default_device(self) -> Device {
        self.unwrap_or(DeviceType::CPU.into())
    }
}

pub fn bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"tensor",
            ["tensor(PyObject* data, *, ScalarType? dtype=None, Device? device=None, bool \
              pin_memory=False, bool requires_grad=False, DimnameList? names=None)"],
            tensor
        ),
        binding!(
            Torch,
            c"as_tensor",
            ["as_tensor(PyObject* data, *, ScalarType? dtype=None, Device? device=None)"],
            as_tensor_
        ),
    ]
}
