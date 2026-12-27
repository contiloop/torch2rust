// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced torch/multiprocessing/reductions.py
//   replaced torch/csrc/StorageSharing.h
//   replaced torch/csrc/StorageSharing.cpp

//! Memory that two processes see.
//!
//! A segment never has a name that another process could find: on Linux it is an anonymous file, and on
//! macOS its name is taken away as soon as it is made. What refers to it is a number of a file, which goes
//! through the socket between the processes. So the system frees a segment when the last process that has
//! it ends, however that happens, and nothing can stay behind in `/dev/shm`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::io::{Error, ErrorKind, Result};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
use std::ptr::null_mut;
use std::sync::{LazyLock, Mutex, PoisonError};
use torch2rust::{DeviceType, MemoryFormat, ScalarType, Tensor};
use torch2rust_aten::ops;
use torch2rust_c10::{DataPtr, Storage, TensorImpl, compute_dispatch_key};

/// Smaller tensors go through the socket with the rest of a batch. A segment takes some calls of the
/// system and at least a page.
pub const MIN_NBYTES: usize = 1 << 16;

/// Memory of a segment in this process.
struct Mapping {
    data: *mut c_void,
    nbytes: usize,
}

// SAFETY: the mapping is memory like any other, which belongs to no thread.
unsafe impl Send for Mapping {}

impl Mapping {
    fn new(file: &OwnedFd, nbytes: usize) -> Result<Mapping> {
        // SAFETY: this maps new memory at an address that the system chooses.
        let data = unsafe {
            libc::mmap(
                null_mut(),
                nbytes,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if data == libc::MAP_FAILED {
            Err(Error::last_os_error())
        } else {
            Ok(Mapping { data, nbytes })
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: `new` has mapped this memory, and the storage that used it is gone.
        unsafe { libc::munmap(self.data, self.nbytes) };
    }
}

/// A new segment, whose bytes are zeros.
fn new_segment(nbytes: usize) -> Result<OwnedFd> {
    let file = anonymous_file()?;
    let size = libc::off_t::try_from(nbytes).map_err(|_| Error::from(ErrorKind::InvalidInput))?;
    // SAFETY: the file is open.
    if unsafe { libc::ftruncate(file.as_raw_fd(), size) } != 0 {
        return Err(Error::last_os_error());
    }
    Ok(file)
}

#[cfg(target_os = "linux")]
fn anonymous_file() -> Result<OwnedFd> {
    // SAFETY: the name is a text of C, which only serves people who look into `/proc`.
    let file = unsafe { libc::memfd_create(c"torch2rust".as_ptr(), libc::MFD_CLOEXEC) };
    // SAFETY: the call has opened the file, and nobody else has its number.
    if file < 0 { Err(Error::last_os_error()) } else { Ok(unsafe { OwnedFd::from_raw_fd(file) }) }
}

#[cfg(not(target_os = "linux"))]
fn anonymous_file() -> Result<OwnedFd> {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    loop {
        let number = NEXT.fetch_add(1, Ordering::Relaxed);
        let name = std::ffi::CString::new(format!("/t2r-{}-{number}", std::process::id()))?;
        let flags = libc::O_CREAT | libc::O_EXCL | libc::O_RDWR;
        // SAFETY: the name is a text of C. The system closes the file when a program is started.
        let file = unsafe { libc::shm_open(name.as_ptr(), flags, 0o600 as libc::c_uint) };
        if file >= 0 {
            // SAFETY: as above, and the call has opened the file, whose number nobody else has.
            return unsafe {
                libc::shm_unlink(name.as_ptr());
                Ok(OwnedFd::from_raw_fd(file))
            };
        }
        let error = Error::last_os_error();
        if error.kind() != ErrorKind::AlreadyExists {
            return Err(error);
        }
    }
}

/// The segments behind the storages that [`shared_tensor`] has made, by their addresses.
static SEGMENTS: LazyLock<Mutex<HashMap<usize, OwnedFd>>> = LazyLock::new(Mutex::default);

fn segments() -> std::sync::MutexGuard<'static, HashMap<usize, OwnedFd>> {
    SEGMENTS.lock().unwrap_or_else(PoisonError::into_inner)
}

/// A tensor on a storage.
fn tensor_on(
    mapping: Mapping,
    size: &[i64],
    dtype: ScalarType,
    is_noted: bool,
) -> torch2rust::Result<Tensor> {
    let nbytes = mapping.nbytes;
    let data = mapped_data(mapping, is_noted);
    let storage = Storage::new(nbytes, data, None, false)?;
    let keys = compute_dispatch_key(Some(dtype), None, None)?;
    let mut tensor = TensorImpl::new(storage, keys.into(), dtype);
    let meta = tensor.get_mut();
    meta.set_sizes_contiguous(size)?;
    // The numbers come from another process.
    meta.check_storage_bounds(nbytes)?;
    Ok(Tensor::from_impl(tensor.into()))
}

/// Takes the pointer in a mapping to the thread that lets go of it.
struct ReleaseOnce<F>(F);

// SAFETY: the only thing in it that is not `Send` is the address of the mapping, which no thread owns.
unsafe impl<F> Send for ReleaseOnce<F> {}

impl<F: FnOnce()> ReleaseOnce<F> {
    fn call(self) {
        (self.0)();
    }
}

fn nbytes_of(size: &[i64], dtype: ScalarType) -> usize {
    size.iter().product::<i64>().max(0) as usize * dtype.element_size()
}

/// A tensor in a new segment, or `None` if it is too small for one.
pub fn shared_tensor(size: &[i64], dtype: ScalarType) -> torch2rust::Result<Option<Tensor>> {
    let nbytes = nbytes_of(size, dtype);
    if nbytes < MIN_NBYTES {
        return Ok(None);
    }
    let file = new_segment(nbytes)?;
    let mapping = Mapping::new(&file, nbytes)?;
    segments().insert(mapping.data.addr(), file);
    tensor_on(mapping, size, dtype, true).map(Some)
}

/// The segment with the elements of a tensor on the CPU, one after the other. If the tensor is not in one
/// yet, its elements are copied.
pub fn segment_of(tensor: &Tensor) -> torch2rust::Result<Option<OwnedFd>> {
    let find = |tensor: &Tensor| -> torch2rust::Result<Option<OwnedFd>> {
        if tensor.is_conj()
            || tensor.is_neg()
            || tensor.storage_offset() != 0
            || !tensor.is_contiguous(MemoryFormat::Contiguous)
        {
            return Ok(None);
        }
        let storage = tensor.try_storage()?;
        if !storage.is_external() {
            return Ok(None);
        }
        let guard = torch2rust_c10::lock_storages([(&storage, torch2rust_c10::Access::Read)])?;
        let address = guard.data_ptr(&storage)?.get().addr();
        Ok(segments().get(&address).map(OwnedFd::try_clone).transpose()?)
    };
    if let Some(file) = find(tensor)? {
        return Ok(Some(file));
    }
    let Some(copy) = shared_tensor(&tensor.sizes(), tensor.dtype())? else { return Ok(None) };
    ops::copy_::call(&copy, tensor, false)?;
    find(&copy)
}

/// The tensor in a segment that another process has sent.
pub fn tensor_in(file: OwnedFd, size: &[i64], dtype: ScalarType) -> torch2rust::Result<Tensor> {
    let mapping = Mapping::new(&file, nbytes_of(size, dtype))?;
    // The mapping stays without the file, so the number of open files does not grow with the batches.
    drop(file);
    tensor_on(mapping, size, dtype, false)
}

fn mapped_data(mapping: Mapping, is_noted: bool) -> DataPtr {
    let (address, nbytes) = (mapping.data, mapping.nbytes);
    let release = move || {
        if is_noted {
            segments().remove(&address.addr());
        }
        drop(mapping);
    };
    let release = ReleaseOnce(release);
    // SAFETY: the mapping remains live until release. New segments are private until
    // publication and received segments are no longer written by the sender.
    unsafe {
        DataPtr::external(address.cast(), nbytes, DeviceType::CPU.into(), move || release.call())
    }
}

/// Move an owned CPU accumulator into a shared mapping. Replacing the data under
/// the storage lock keeps all existing tensor views attached to the same bytes.
pub(crate) fn share_storage(tensor: &Tensor) -> torch2rust::Result<()> {
    use torch2rust_c10::{Access, allocator::default_copy_data, lock_storages};
    let storage = tensor.try_storage()?;
    if !storage.device().is_cpu() {
        return Ok(());
    }
    let mut guard = lock_storages([(&storage, Access::Write)])?;
    let n = storage.nbytes();
    let src = guard.data_ptr(&storage)?;
    if n == 0 || segments().contains_key(&src.get().addr()) {
        return Ok(());
    }
    // A NumPy or DLPack export can retain a pointer. Never replace pinned storage.
    torch2rust_c10::torch_check!(
        storage.resizable(),
        "Cannot share non-resizable accumulator storage"
    );
    let file = new_segment(n)?;
    let mapping = Mapping::new(&file, n)?;
    segments().insert(mapping.data.addr(), file);
    let mut data = mapped_data(mapping, true);
    default_copy_data(&mut data, src, n)?;
    let old = guard.set_data_ptr(&storage, data, n)?;
    storage.set_resizable(false);
    drop(guard);
    drop(old);
    Ok(())
}
