// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2017 -  by Contributors
// DLPack C ABI, Apache-2.0. See NOTICE.
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/dlpack.h (missing: exchange API, sub-byte types)
//   partial aten/src/ATen/DLConvertor.h (missing: GPU exchange)
//   partial aten/src/ATen/DLConvertor.cpp (missing: GPU exchange)
//   partial torch/utils/dlpack.py (missing: GPU streams)

//! A live capsule owns the managed tensor. Renaming it hands the one release
//! obligation to the consumer. The storage, shape and strides outlive the producer.

use crate::binding::Object;
use crate::exceptions::{OrRaise, without_gil};
use crate::python_variable::{as_tensor, wrap};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::{
    PyAssertionError, PyBufferError, PyRuntimeError, PyTypeError, PyValueError,
};
use pyo3::{IntoPyObjectExt, ffi, prelude::*};
use std::ffi::{CStr, c_void};
use torch2rust::{DeviceType, ScalarType, Tensor};
use torch2rust_aten::{empty_tensor::compute_storage_nbytes, ops};
use torch2rust_c10::{Storage, TensorImpl, allocator::DataPtr, strides::contiguous_strides};

const LEGACY: &CStr = c"dltensor";
const VERSIONED: &CStr = c"dltensor_versioned";
const CPU: i32 = 1;

#[repr(C)]
#[derive(Clone, Copy)]
struct DType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Array {
    data: *mut c_void,
    device: [i32; 2],
    ndim: i32,
    dtype: DType,
    shape: *mut i64,
    strides: *mut i64,
    offset: u64,
}

#[repr(C)]
struct Legacy {
    array: Array,
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Legacy)>,
}

#[repr(C)]
struct Versioned {
    version: [u32; 2],
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Versioned)>,
    flags: u64,
    array: Array,
}

#[repr(C)]
struct Export<T> {
    managed: T,
    storage: Storage,
    shape: Vec<i64>,
    strides: Vec<i64>,
}

unsafe extern "C" fn delete<T>(managed: *mut T) {
    // SAFETY: managed is the first field of a boxed Export<T>. Only the capsule
    // or its single consumer invokes this callback, exactly once.
    unsafe { drop(Box::from_raw(managed.cast::<Export<T>>())) }
}

unsafe extern "C" fn unused(capsule: *mut ffi::PyObject) {
    // SAFETY: installed only on our own capsules. PyCapsule_IsValid also
    // checks the live name, so an already consumed pointer is never read.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, LEGACY.as_ptr()) != 0 {
            delete(ffi::PyCapsule_GetPointer(capsule, LEGACY.as_ptr()).cast::<Legacy>());
        } else if ffi::PyCapsule_IsValid(capsule, VERSIONED.as_ptr()) != 0 {
            delete(ffi::PyCapsule_GetPointer(capsule, VERSIONED.as_ptr()).cast::<Versioned>());
        }
    }
}

fn capsule<'py, T>(
    py: Python<'py>,
    owner: Export<T>,
    name: &'static CStr,
) -> PyResult<Object<'py>> {
    let ptr = Box::into_raw(Box::new(owner));
    // SAFETY: repr(C) places the managed header at ptr. Its name is static.
    // Allocation failure leaves ownership here.
    unsafe {
        let result = ffi::PyCapsule_New(ptr.cast(), name.as_ptr(), Some(unused));
        if result.is_null() {
            drop(Box::from_raw(ptr));
        }
        Bound::from_owned_ptr_or_err(py, result)
    }
}

const TYPES: &[(ScalarType, u8)] = {
    use ScalarType::*;
    &[
        (Char, 0),
        (Short, 0),
        (Int, 0),
        (Long, 0),
        (Byte, 1),
        (UInt16, 1),
        (UInt32, 1),
        (UInt64, 1),
        (Half, 2),
        (Float, 2),
        (Double, 2),
        (BFloat16, 4),
        (ComplexHalf, 5),
        (ComplexFloat, 5),
        (ComplexDouble, 5),
        (Bool, 6),
    ]
};

fn export<'py>(
    py: Python<'py>,
    x: &Tensor,
    versioned: bool,
    device: Option<(i32, i32)>,
    copy: Option<bool>,
) -> PyResult<Object<'py>> {
    if !x.is_cpu() || device.is_some_and(|d| d != (CPU, 0)) {
        return Err(PyBufferError::new_err("DLPack exchange requires shareable CPU storage"));
    }
    if x.is_conj() || x.is_neg() {
        return Err(PyBufferError::new_err(
            "Resolve conjugate and negative views before exporting to DLPack",
        ));
    }
    let x = without_gil(py, || {
        let detached = ops::detach::call(x)?;
        if copy == Some(true) { ops::clone::call(&detached, None) } else { Ok(detached) }
    })?;
    let storage = x.try_storage().or_raise()?;
    if !storage.device().is_cpu() || x.is_conj() || x.is_neg() {
        return Err(PyBufferError::new_err("DLPack requires resolved CPU storage"));
    }
    let code = TYPES
        .iter()
        .find(|(ty, _)| *ty == x.dtype())
        .ok_or_else(|| PyBufferError::new_err("Unsupported DLPack dtype"))?
        .1;
    storage.set_resizable(false);
    let base = crate::storage::address(py, &storage)?;
    let mut shape = x.sizes().to_vec();
    let mut strides = x.strides().to_vec();
    let address =
        if x.numel() == 0 { 0 } else { base + x.storage_offset() as usize * x.itemsize() };
    let array = Array {
        data: std::ptr::with_exposed_provenance_mut(address),
        device: [CPU, 0],
        ndim: shape.len() as i32,
        dtype: DType { code, bits: (8 * x.itemsize()) as u8, lanes: 1 },
        shape: shape.as_mut_ptr(),
        strides: strides.as_mut_ptr(),
        offset: 0,
    };
    let context = std::ptr::null_mut();
    if versioned {
        let managed = Versioned {
            version: [1, 0],
            context,
            deleter: Some(delete),
            flags: if copy == Some(true) { 2 } else { 0 },
            array,
        };
        capsule(py, Export { managed, storage, shape, strides }, VERSIONED)
    } else {
        let managed = Legacy { array, context, deleter: Some(delete) };
        capsule(py, Export { managed, storage, shape, strides }, LEGACY)
    }
}

pub fn dlpack<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let x = r.self_tensor();
    if x.requires_grad() {
        return Err(PyBufferError::new_err(
            "Can't export tensors that require gradient, use tensor.detach()",
        ));
    }
    if let Some(stream) = r.object(0)
        && stream.extract::<i64>()? != -1
    {
        return Err(PyAssertionError::new_err("stream should be None on cpu."));
    }
    let version = r.object(1).map(|v| v.extract::<(u32, u32)>()).transpose()?;
    let device = r.object(2).map(|v| v.extract::<(i32, i32)>()).transpose()?;
    export(r.py(), x, version.is_some_and(|(major, _)| major >= 1), device, r.get(3)?)
}

pub fn dlpack_device<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let dev = r.self_tensor().device();
    let code = if dev.is_cpu() {
        CPU
    } else if dev.is_mps() {
        8
    } else if dev.is_cuda() {
        2
    } else {
        return Err(PyValueError::new_err("Unknown device type for DLPack"));
    };
    let kind = r.py().import("torch2rust.utils.dlpack")?.getattr("DLDeviceType")?.call1((code,))?;
    (kind, dev.index().max(0)).into_bound_py_any(r.py())
}

#[pyfunction]
#[pyo3(signature=(data,*,dl_device=None,copy=None))]
fn to_dlpack<'py>(
    data: &Bound<'py, PyAny>,
    dl_device: Option<(i32, i32)>,
    copy: Option<bool>,
) -> PyResult<Object<'py>> {
    let x = as_tensor(data).ok_or_else(|| PyTypeError::new_err("expected a Tensor"))?;
    export(data.py(), x, false, dl_device, copy)
}

// A DLPack producer promises a thread-safe deleter and valid storage until that
// deleter runs. Keep the address as an exposed pointer across storage transfers.
struct Release {
    pointer: usize,
    versioned: bool,
}

impl Drop for Release {
    fn drop(&mut self) {
        // SAFETY: only created after taking ownership by renaming the capsule.
        // No other code calls the deleter after the name changes.
        unsafe {
            if self.versioned {
                let p = std::ptr::with_exposed_provenance_mut::<Versioned>(self.pointer);
                if let Some(f) = (*p).deleter {
                    f(p);
                }
            } else {
                let p = std::ptr::with_exposed_provenance_mut::<Legacy>(self.pointer);
                if let Some(f) = (*p).deleter {
                    f(p);
                }
            }
        }
    }
}

pub(super) fn consume(capsule: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    let py = capsule.py();
    let object = capsule.as_ptr();
    // SAFETY: the DLPack protocol requires a valid C header, shape and optional
    // strides until the consumer releases them. Access the capsule under the GIL.
    let (array, release) = unsafe {
        let versioned = ffi::PyCapsule_IsValid(object, VERSIONED.as_ptr()) != 0;
        let (name, used) = if versioned {
            (VERSIONED, c"used_dltensor_versioned")
        } else {
            (LEGACY, c"used_dltensor")
        };
        if ffi::PyCapsule_IsValid(object, name.as_ptr()) == 0 {
            return Err(PyRuntimeError::new_err(
                "from_dlpack received an invalid capsule. DLPack capsules can be consumed only once.",
            ));
        }
        let ptr = ffi::PyCapsule_GetPointer(object, name.as_ptr());
        if ffi::PyCapsule_SetName(object, used.as_ptr()) != 0 {
            return Err(PyErr::fetch(py));
        }
        let release = Release { pointer: ptr.expose_provenance(), versioned };
        let array = if versioned {
            let managed = ptr.cast::<Versioned>();
            if (*managed).version[0] != 1 {
                return Err(PyBufferError::new_err("Unsupported DLPack version"));
            }
            if (*managed).flags & 1 != 0 {
                return Err(PyBufferError::new_err("Cannot share read-only DLPack storage"));
            }
            (*managed).array
        } else {
            (*ptr.cast::<Legacy>()).array
        };
        (array, release)
    };
    if array.device[0] != CPU {
        return Err(PyBufferError::new_err("DLPack import requires CPU storage"));
    }
    let kind = array.dtype;
    let &(dtype, _) = TYPES
        .iter()
        .find(|(ty, code)| {
            *code == kind.code && ty.element_size() * 8 == kind.bits as usize && kind.lanes == 1
        })
        .ok_or_else(|| PyTypeError::new_err("Unsupported DLPack dtype or lanes"))?;
    if !(0..=64).contains(&array.ndim) {
        return Err(PyValueError::new_err("Invalid DLPack rank"));
    }
    let dims = |ptr: *mut i64| -> PyResult<Vec<i64>> {
        if array.ndim == 0 {
            return Ok(Vec::new());
        }
        if ptr.is_null() || !ptr.is_aligned() {
            return Err(PyValueError::new_err("Invalid DLPack dimension pointer"));
        }
        // SAFETY: the producer supplies ndim entries for both arrays. The header
        // remains owned here and the length has been bounded above.
        Ok(unsafe { std::slice::from_raw_parts(ptr, array.ndim as usize) }.to_vec())
    };
    let sizes = dims(array.shape)?;
    if sizes.iter().any(|&n| n < 0) {
        return Err(PyValueError::new_err("Negative DLPack dimension"));
    }
    let strides = if array.strides.is_null() {
        contiguous_strides(&sizes).or_raise()?.to_vec()
    } else {
        dims(array.strides)?
    };
    if strides.iter().any(|&s| s < 0) {
        return Err(PyValueError::new_err("Negative strides are not supported"));
    }
    let item = dtype.element_size();
    let offset = i64::try_from(array.offset / item as u64)
        .map_err(|_| PyValueError::new_err("DLPack offset overflow"))?;
    let bytes = compute_storage_nbytes(&sizes, &strides, item, offset).or_raise()?;
    if !array.offset.is_multiple_of(item as u64)
        || (bytes > 0
            && (array.data.is_null()
                || !array.data.addr().is_multiple_of(dtype.to_real_value_type().element_size())
                || array.data.addr().checked_add(bytes).is_none()))
    {
        return Err(PyValueError::new_err("Invalid DLPack storage or alignment"));
    }
    // SAFETY: the producer guarantees a writable allocation covering the described
    // extent. The external storage keeps the managed tensor alive until last use.
    let data = unsafe {
        DataPtr::external(array.data.cast(), bytes, DeviceType::CPU.into(), move || drop(release))
    };
    without_gil(py, || {
        let keys = torch2rust_c10::compute_dispatch_key(Some(dtype), None, None)?;
        let storage = Storage::new(bytes, data, None, false)?;
        let mut tensor = TensorImpl::new(storage, keys.into(), dtype);
        tensor.get_mut().set_sizes_and_strides(&sizes, &strides, Some(offset))?;
        Ok(Tensor::from_impl(tensor.into()))
    })
}

#[pyfunction]
#[pyo3(signature=(ext_tensor,*,device=None,copy=None))]
fn from_dlpack<'py>(
    ext_tensor: &Bound<'py, PyAny>,
    device: Option<&Bound<'py, PyAny>>,
    copy: Option<bool>,
) -> PyResult<Object<'py>> {
    let py = ext_tensor.py();
    let target = device.map(crate::device::unpack_device).transpose()?;
    if target.is_some_and(|d| !d.is_cpu()) && copy == Some(false) {
        return Err(PyValueError::new_err("cannot move DLPack tensor without copying"));
    }
    let capsule = if ext_tensor.hasattr("__dlpack__")? {
        ext_tensor.call_method0("__dlpack__")?
    } else {
        ext_tensor.clone()
    };
    let x = consume(&capsule)?;
    let result = without_gil(py, || {
        if let Some(device) = target
            && !device.is_cpu()
        {
            return x.try_to(device);
        }
        if copy == Some(true) { x.try_clone() } else { Ok(x) }
    })?;
    wrap(py, result)
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(to_dlpack, module)?)?;
    module.add_function(wrap_pyfunction!(from_dlpack, module)?)
}
