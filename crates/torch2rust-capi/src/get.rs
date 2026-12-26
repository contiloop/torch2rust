// SPDX-License-Identifier: BSD-3-Clause

//! Turns arguments from C into values of Rust.
//!
//! Every function gets the name of its argument for the message. NULL where something is required is a
//! `Type` error, as `None` is in Python. A function whose name begins with `optional` returns `None` for it.
//!
//! # Safety
//!
//! All of these functions follow pointers. The caller promises what the header asks for: a pointer is NULL,
//! or points to as many values as the length next to it says, a handle has not been freed, and nobody
//! changes or frees any of it before the function of the interface returns.

use crate::random::t2r_generator;
use crate::tensor::t2r_tensor;
use crate::types::{t2r_bool, t2r_device, t2r_dtype, t2r_layout, t2r_memory_format, t2r_scalar};
use std::ffi::{CStr, OsStr, c_char};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use torch2rust::{Device, DeviceType, Layout, MemoryFormat, Result, Scalar, ScalarType, Tensor};
use torch2rust_c10::{Error, torch_check_type, torch_check_value, torch_error};

#[cold]
fn is_null(name: &str) -> Error {
    torch_error!(Type, "`{name}` must not be NULL")
}

/// What a pointer points to.
pub unsafe fn required<'a, T>(pointer: *const T, name: &str) -> Result<&'a T> {
    // SAFETY: see the module.
    unsafe { pointer.as_ref() }.ok_or_else(|| is_null(name))
}

pub unsafe fn optional<T: Copy>(pointer: *const T, _name: &str) -> Result<Option<T>> {
    // SAFETY: see the module.
    Ok(unsafe { pointer.as_ref() }.copied())
}

/// As many values as `len` says. The pointer to none can be NULL.
pub unsafe fn list<'a, T>(items: *const T, len: usize, name: &str) -> Result<&'a [T]> {
    if len == 0 {
        return Ok(&[]);
    }
    torch_check_type!(!items.is_null(), "`{name}` is NULL, but `{name}_len` is {len}");
    // A negative number becomes a very large one on its way into the function.
    torch_check_value!(
        len <= isize::MAX as usize / size_of::<T>().max(1),
        "`{name}_len` is {}, which is no length",
        len as isize
    );
    // SAFETY: see the module; the length is one that memory can have.
    Ok(unsafe { std::slice::from_raw_parts(items, len) })
}

pub unsafe fn optional_list<'a, T>(
    items: *const T,
    len: usize,
    name: &str,
) -> Result<Option<&'a [T]>> {
    if items.is_null() && len == 0 {
        return Ok(None);
    }
    // SAFETY: the promise is the same.
    unsafe { list(items, len, name) }.map(Some)
}

pub unsafe fn tensor<'a>(handle: *const t2r_tensor, name: &str) -> Result<&'a Tensor> {
    // SAFETY: see the module.
    unsafe { required(handle, name) }.map(t2r_tensor::get)
}

pub unsafe fn optional_tensor<'a>(
    handle: *const t2r_tensor,
    _name: &str,
) -> Result<Option<&'a Tensor>> {
    // SAFETY: see the module.
    Ok(unsafe { handle.as_ref() }.map(t2r_tensor::get))
}

pub unsafe fn tensors(
    handles: *const *mut t2r_tensor,
    len: usize,
    name: &str,
) -> Result<Vec<Tensor>> {
    // SAFETY: see the module.
    let handles = unsafe { optional_tensors(handles, len, name) }?;
    let handle = |(i, handle): (usize, Option<Tensor>)| {
        handle.ok_or_else(|| is_null(&format!("{name}[{i}]")))
    };
    handles.into_iter().enumerate().map(handle).collect()
}

/// A list in which NULL stands for `None`.
pub unsafe fn optional_tensors(
    handles: *const *mut t2r_tensor,
    len: usize,
    name: &str,
) -> Result<Vec<Option<Tensor>>> {
    // SAFETY: see the module.
    let handles = unsafe { list(handles, len, name) }?;
    // SAFETY: as above.
    let handle = |handle: &*mut t2r_tensor| unsafe { handle.as_ref() };
    Ok(handles.iter().map(|h| handle(h).map(|h| h.get().shallow_clone())).collect())
}

pub unsafe fn optional_generator<'a>(
    handle: *mut t2r_generator,
    _name: &str,
) -> Result<Option<&'a torch2rust::Generator>> {
    // SAFETY: see the module.
    Ok(unsafe { handle.as_ref() }.map(t2r_generator::get))
}

pub unsafe fn text<'a>(text: *const c_char, name: &str) -> Result<&'a str> {
    // SAFETY: see the module.
    unsafe { optional_text(text, name) }?.ok_or_else(|| is_null(name))
}

pub unsafe fn optional_text<'a>(text: *const c_char, name: &str) -> Result<Option<&'a str>> {
    if text.is_null() {
        return Ok(None);
    }
    // SAFETY: see the module; the text ends with a zero.
    let text = unsafe { CStr::from_ptr(text) }.to_str();
    text.map(Some).map_err(|_| torch_error!(Value, "`{name}` is not in UTF-8"))
}

pub unsafe fn texts<'a>(
    items: *const *const c_char,
    len: usize,
    name: &str,
) -> Result<Vec<&'a str>> {
    // SAFETY: see the module.
    let items = unsafe { list(items, len, name) }?;
    // SAFETY: as above.
    items
        .iter()
        .enumerate()
        .map(|(i, item)| unsafe { text(*item, &format!("{name}[{i}]")) })
        .collect()
}

pub unsafe fn optional_texts<'a>(
    items: *const *const c_char,
    len: usize,
    name: &str,
) -> Result<Option<Vec<&'a str>>> {
    if items.is_null() && len == 0 {
        return Ok(None);
    }
    // SAFETY: the promise is the same.
    unsafe { texts(items, len, name) }.map(Some)
}

/// The name of a file, which need not be UTF-8.
pub unsafe fn path<'a>(path: *const c_char, name: &str) -> Result<&'a Path> {
    torch_check_type!(!path.is_null(), "`{name}` must not be NULL");
    // SAFETY: see the module; the text ends with a zero.
    Ok(Path::new(OsStr::from_bytes(unsafe { CStr::from_ptr(path) }.to_bytes())))
}

/// `N` truth values.
pub unsafe fn flags<const N: usize>(values: *const [t2r_bool; N], name: &str) -> Result<[bool; N]> {
    // SAFETY: see the module.
    Ok(unsafe { required(values, name) }?.map(|value| value != 0))
}

pub unsafe fn optional_flag(value: *const t2r_bool, name: &str) -> Result<Option<bool>> {
    // SAFETY: see the module.
    Ok(unsafe { optional(value, name) }?.map(|value| value != 0))
}

pub fn scalar(value: t2r_scalar, name: &str) -> Result<Scalar> {
    let dtype = dtype(value.dtype, name)?;
    if dtype == ScalarType::Bool {
        Ok(Scalar::Bool(value.as_int != 0))
    } else if dtype.is_complex_type() {
        Ok(Scalar::ComplexDouble(torch2rust::Complex::new(
            value.as_float,
            f64::from_bits(value.as_int as u64),
        )))
    } else if dtype == ScalarType::UInt64 {
        Ok(Scalar::from(value.as_int as u64))
    } else if dtype.is_integral_type(false) {
        Ok(Scalar::Long(value.as_int))
    } else {
        torch_check_type!(dtype.is_floating_type(), "`{name}` cannot have the type {dtype}");
        Ok(Scalar::Double(value.as_float))
    }
}

pub unsafe fn optional_scalar(value: *const t2r_scalar, name: &str) -> Result<Option<Scalar>> {
    // SAFETY: see the module.
    unsafe { optional(value, name) }?.map(|value| scalar(value, name)).transpose()
}

pub unsafe fn scalars(values: *const t2r_scalar, len: usize, name: &str) -> Result<Vec<Scalar>> {
    // SAFETY: see the module.
    let values = unsafe { list(values, len, name) }?;
    values.iter().map(|value| scalar(*value, name)).collect()
}

/// The value of an enumeration that has this number.
fn numbered<T: Copy>(all: &[T], number: i32, name: &str, what: &str) -> Result<T> {
    let value = usize::try_from(number).ok().and_then(|number| all.get(number)).copied();
    value.ok_or_else(|| torch_error!(Type, "`{name}` is {number}, which is no {what}"))
}

pub fn dtype(number: t2r_dtype, name: &str) -> Result<ScalarType> {
    numbered(ScalarType::ALL, number, name, "data type")
}

pub unsafe fn optional_dtype(number: *const t2r_dtype, name: &str) -> Result<Option<ScalarType>> {
    // SAFETY: see the module.
    unsafe { optional(number, name) }?.map(|number| dtype(number, name)).transpose()
}

pub fn device(device: t2r_device, name: &str) -> Result<Device> {
    let kind = numbered(&DeviceType::ALL, device.r#type, name, "kind of device")?;
    let index = i8::try_from(device.index).ok().filter(|index| *index >= -1);
    let index = index.ok_or_else(|| {
        torch_error!(Runtime, "`{name}` has the index {}, which no device has", device.index)
    })?;
    Ok(Device::new(kind, index))
}

pub unsafe fn optional_device(value: *const t2r_device, name: &str) -> Result<Option<Device>> {
    // SAFETY: see the module.
    unsafe { optional(value, name) }?.map(|value| device(value, name)).transpose()
}

pub unsafe fn optional_layout(number: *const t2r_layout, name: &str) -> Result<Option<Layout>> {
    use Layout::*;
    const ALL: &[Layout] =
        &[Strided, Sparse, SparseCsr, Mkldnn, SparseCsc, SparseBsr, SparseBsc, Jagged];
    // SAFETY: see the module.
    let number = unsafe { optional(number, name) }?;
    number.map(|number| numbered(ALL, number, name, "layout")).transpose()
}

pub fn memory_format(number: t2r_memory_format, name: &str) -> Result<MemoryFormat> {
    use MemoryFormat::*;
    const ALL: &[MemoryFormat] = &[Contiguous, Preserve, ChannelsLast, ChannelsLast3d];
    numbered(ALL, number, name, "memory format")
}

pub unsafe fn optional_memory_format(
    number: *const t2r_memory_format,
    name: &str,
) -> Result<Option<MemoryFormat>> {
    // SAFETY: see the module.
    unsafe { optional(number, name) }?.map(|number| memory_format(number, name)).transpose()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The numbers of the interface are those of the enumerations, which `numbered` relies on.
    #[test]
    fn numbers_are_places() {
        for (place, dtype) in ScalarType::ALL.iter().enumerate() {
            assert_eq!(*dtype as usize, place);
        }
        for (place, device) in DeviceType::ALL.iter().enumerate() {
            assert_eq!(*device as usize, place);
        }
        for (number, format) in [
            (0, MemoryFormat::Contiguous),
            (1, MemoryFormat::Preserve),
            (3, MemoryFormat::ChannelsLast3d),
        ] {
            assert_eq!(memory_format(number, "").unwrap(), format);
            assert_eq!(format as i32, number);
        }
        // SAFETY: the address is that of a number.
        let layout = |number: i32| unsafe { optional_layout(&number, "") }.unwrap().unwrap();
        assert!((0..8).all(|number| layout(number) as i32 == number));
    }
}
