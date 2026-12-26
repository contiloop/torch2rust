// SPDX-License-Identifier: BSD-3-Clause

//! # Tensors
//!
//! A tensor in the hands of a program is a handle. Several handles can stand for one tensor, and several
//! tensors can share memory, such as x and t2r_t(x). The memory lives until the last of them is freed, in
//! any order.

use crate::error::{freeing, returning, t2r_status};
use crate::get;
use crate::give::{Handle, free, list};
use crate::types::{t2r_bool, t2r_device, t2r_dtype, t2r_memory_format};
use std::ffi::{CString, c_char, c_void};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust::{DeviceType, Result, ScalarType, Tensor, ToOptions, ToOpts, no_grad};
use torch2rust_aten::empty_tensor::{compute_storage_nbytes_contiguous, empty_generic};
use torch2rust_aten::ops;
use torch2rust_c10::strides::contiguous_strides;
use torch2rust_c10::{DataPtr, Storage, torch_check_type, torch_check_value};

/// A tensor: numbers of one type in the memory of one device, seen with a shape.
pub struct t2r_tensor(Tensor);

impl Handle for t2r_tensor {}

impl t2r_tensor {
    pub fn new(tensor: Tensor) -> t2r_tensor {
        t2r_tensor(tensor)
    }

    pub fn get(&self) -> &Tensor {
        &self.0
    }
}

/// Frees the handle. NULL is allowed, as for all functions that free.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_free(tensor: *mut t2r_tensor) {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    freeing(|| unsafe { free(tensor) });
}

/// Frees a list of tensors from a function of torch2rust, and the tensors in it. To keep one, take it out:
/// NULL can stand in its place.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_list_free(tensors: *mut *mut t2r_tensor) {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    freeing(|| unsafe { list::free(tensors, |tensor| free(tensor)) });
}

/// Frees a list of texts from a function of torch2rust, and the texts in it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_string_list_free(strings: *mut *const c_char) {
    // SAFETY: the caller keeps the rules at the beginning of the header, and `CString::into_raw` made the
    // texts.
    freeing(|| unsafe {
        list::free(strings.cast::<*mut c_char>(), |text| drop(CString::from_raw(text)));
    });
}

/// A tensor on the CPU with a copy of the data, which has the elements row by row. `data_size` is the size
/// of the data in bytes, such as sizeof(array), and has to fit the shape.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_from_data(
    data: *const c_void,
    data_size: usize,
    sizes: *const i64,
    sizes_len: usize,
    dtype: t2r_dtype,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let sizes = get::list(sizes, sizes_len, "sizes")?;
            let dtype = get::dtype(dtype, "dtype")?;
            check_size(sizes, dtype, data_size)?;
            let tensor = empty_generic(sizes, dtype, DeviceType::CPU.into(), None)?;
            let data: &[u8] = get::list(data.cast(), data_size, "data")?;
            if !data.is_empty() {
                bytes(&tensor)?.try_with_data_mut(|target: &mut [u8]| {
                    target.copy_from_slice(data);
                    if dtype == ScalarType::Bool {
                        target.iter_mut().for_each(|byte| *byte = u8::from(*byte != 0));
                    }
                })?;
            }
            Ok(tensor)
        })
    }
}

/// Is called with the `context` that was passed next to it.
pub type t2r_release = Option<unsafe extern "C" fn(context: *mut c_void)>;

/// A tensor on the CPU that uses the memory of the program instead of a copy (torch.from_blob in C++). A
/// change through either side is visible through the other.
///
/// The memory has to be aligned for its type and to stay until torch2rust calls `release`, which can be NULL.
/// That happens once, on any thread, when the last tensor with this memory is gone. What
/// t2r_tensor_backward() needs of it counts as well. If this function fails, it does not call `release`.
/// Calls through this storage share a lock. The program must coordinate direct accesses and separate
/// calls to t2r_tensor_from_blob over the same bytes whenever any access writes.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_from_blob(
    data: *mut c_void,
    data_size: usize,
    sizes: *const i64,
    sizes_len: usize,
    dtype: t2r_dtype,
    release: t2r_release,
    context: *mut c_void,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let sizes = get::list(sizes, sizes_len, "sizes")?;
            let dtype = get::dtype(dtype, "dtype")?;
            check_size(sizes, dtype, data_size)?;
            // The same check that a pointer to the elements gets, which none is made of here.
            get::list(data.cast::<u8>(), data_size, "data")?;
            torch_check_value!(
                data.addr().is_multiple_of(dtype.to_real_value_type().element_size()),
                "`data` is not aligned for elements of the type {dtype}"
            );
            let context = Context(context);
            // If this function fails, the memory still belongs to the caller.
            let is_taken = Arc::new(AtomicBool::new(false));
            let was_taken = Arc::clone(&is_taken);
            let release = move || {
                let context = { context };
                if let Some(release) = release.filter(|_| was_taken.load(Ordering::Acquire)) {
                    // SAFETY: the caller allows this call, on any thread.
                    release(context.0);
                }
            };
            // SAFETY: the memory has `data_size` bytes, and the caller keeps it and lets nobody change it at
            // the wrong time.
            let data = DataPtr::external(data.cast(), data_size, DeviceType::CPU.into(), release);
            let storage = Storage::new(data_size, data, None, false)?;
            let tensor = empty_generic(&[0], dtype, DeviceType::CPU.into(), None)?;
            tensor.as_impl().update_meta(|meta| {
                meta.set_storage_keep_dtype(storage);
                meta.set_sizes_and_strides(sizes, &contiguous_strides(sizes)?, Some(0))
            })?;
            is_taken.store(true, Ordering::Release);
            Ok(tensor)
        })
    }
}

/// The pointer of the program for its own function.
struct Context(*mut c_void);

// SAFETY: torch2rust never looks at what it points to. It only hands it back, once, and the header says that
// this can happen on any thread.
unsafe impl Send for Context {}

/// Copies the elements into the memory of the program, row by row, whatever the device and the order in
/// memory are. `dtype` has to be the type of the tensor, and `data_size` the size of its elements in bytes,
/// which t2r_tensor_nbytes() returns.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_to_data(
    tensor: *const t2r_tensor,
    dtype: t2r_dtype,
    data: *mut c_void,
    data_size: usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let tensor = get::tensor(tensor, "tensor")?;
            let dtype = get::dtype(dtype, "dtype")?;
            torch_check_type!(
                dtype == tensor.dtype(),
                "expected scalar type {dtype} but found {}",
                tensor.dtype()
            );
            check_size(&tensor.sizes(), dtype, data_size)?;
            get::list(data.cast::<u8>(), data_size, "data")?;
            if data_size == 0 {
                return Ok(());
            }
            let _guard = no_grad();
            let tensor =
                tensor.try_cpu()?.try_resolve_conj()?.try_resolve_neg()?.try_contiguous()?;
            bytes(&tensor)?.try_with_data(|source: &[u8]| {
                // SAFETY: the memory has `data_size` bytes, as many as the elements, and is no tensor.
                std::ptr::copy(source.as_ptr(), data.cast(), source.len());
            })
        })
    }
}

/// The elements of a contiguous tensor on the CPU as a list of bytes with the same memory.
fn bytes(tensor: &Tensor) -> Result<Tensor> {
    let _guard = no_grad();
    ops::view_dtype::call(&ops::view::call(tensor, &[-1])?, ScalarType::Byte)
}

fn check_size(sizes: &[i64], dtype: ScalarType, data_size: usize) -> Result<()> {
    torch2rust_aten::empty_tensor::check_size_nonnegative(sizes)?;
    dtype.check_storage_supported()?;
    let expected = compute_storage_nbytes_contiguous(sizes, dtype.element_size(), 0)?;
    torch_check_value!(
        data_size == expected,
        "the data have {data_size} bytes, but the shape {sizes:?} with the type {dtype} has {expected}"
    );
    Ok(())
}

/// Another handle for the same tensor, which is freed on its own. t2r_clone() copies the elements instead.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_shallow_clone(
    tensor: *const t2r_tensor,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::tensor(tensor, "tensor")?.shallow_clone())) }
}

/// The number of dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_dim(tensor: *const t2r_tensor, result: *mut i64) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::tensor(tensor, "tensor")?.dim())) }
}

/// The length of a dimension. A negative one counts from the last.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_size(
    tensor: *const t2r_tensor,
    dim: i64,
    result: *mut i64,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || get::tensor(tensor, "tensor")?.try_size(dim)) }
}

/// The lengths of all dimensions. `sizes` has room for `sizes_len` numbers, and those that are left become 0.
/// It is an error if the tensor has more dimensions.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_sizes(
    tensor: *const t2r_tensor,
    sizes: *mut i64,
    sizes_len: usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            // The check of a list, whose items need no value yet.
            get::list(sizes.cast::<std::mem::MaybeUninit<i64>>(), sizes_len, "sizes")?;
            let all = get::tensor(tensor, "tensor")?.sizes();
            torch_check_value!(
                all.len() <= sizes_len,
                "the tensor has {} dimensions, but there is room for {sizes_len}",
                all.len()
            );
            for i in 0..sizes_len {
                // SAFETY: the list has `sizes_len` places.
                sizes.add(i).write(all.get(i).copied().unwrap_or(0));
            }
            Ok(())
        })
    }
}

/// The number of elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_numel(
    tensor: *const t2r_tensor,
    result: *mut i64,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::tensor(tensor, "tensor")?.numel())) }
}

/// The size of the elements in bytes, for t2r_tensor_to_data().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_nbytes(
    tensor: *const t2r_tensor,
    result: *mut usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let tensor = get::tensor(tensor, "tensor")?;
            compute_storage_nbytes_contiguous(&tensor.sizes(), tensor.itemsize(), 0)
        })
    }
}

/// The type of the elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_dtype(
    tensor: *const t2r_tensor,
    result: *mut t2r_dtype,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::tensor(tensor, "tensor")?.dtype())) }
}

/// Where the elements are.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_tensor_device(
    tensor: *const t2r_tensor,
    result: *mut t2r_device,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { returning(result, || Ok(get::tensor(tensor, "tensor")?.device())) }
}

/// The tensor on another device or with another type. NULL for `device` or `dtype` leaves it as it is, and
/// NULL for `memory_format` is T2R_PRESERVE_FORMAT. If nothing changes, `result` is the tensor itself, unless
/// `copy` is true.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_to(
    self_: *const t2r_tensor,
    device: *const t2r_device,
    dtype: *const t2r_dtype,
    non_blocking: t2r_bool,
    copy: t2r_bool,
    memory_format: *const t2r_memory_format,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let (target, opts) = target(device, dtype, non_blocking, memory_format)?;
            get::tensor(self_, "self")?.try_to_opts(target, ToOpts { copy: copy != 0, ..opts })
        })
    }
}

/// What the functions named `to` have in common.
///
/// # Safety
///
/// As in [`crate::get`].
pub unsafe fn target(
    device: *const t2r_device,
    dtype: *const t2r_dtype,
    non_blocking: t2r_bool,
    memory_format: *const t2r_memory_format,
) -> Result<(ToOptions, ToOpts)> {
    // SAFETY: the promise is the same.
    unsafe {
        let device = get::optional_device(device, "device")?;
        let dtype = get::optional_dtype(dtype, "dtype")?;
        let memory_format = get::optional_memory_format(memory_format, "memory_format")?;
        let opts = ToOpts { non_blocking: non_blocking != 0, copy: false, memory_format };
        Ok((ToOptions { device, dtype }, opts))
    }
}
