// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/StorageImpl.h (missing: copy-on-write, symbolic sizes, received_cuda, PyObjectSlot, StorageExtraMeta, swap_data_ptr, set_throw_on_mutable_data_ptr)
//   partial c10/core/StorageImpl.cpp (missing: SetStorageImplCreate, GetStorageImplCreate, throwNullDataPtrError, warnDeprecatedDataPtr)

//! The memory that tensors share.
//!
//! Unlike the original, a storage has a reader-writer lock around its memory. The only way to the
//! memory is [`crate::lock_storages`], which takes the locks of all storages of a kernel call.

use crate::{Allocator, DataPtr, Device, Result, torch_check, torch_internal_assert};
use parking_lot::RwLock;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// A buffer on one device. Views of a tensor share it.
///
/// The version counter that detects changes in place is not here but in
/// [`crate::TensorImpl`], as in the original: `x.data` shares the memory of `x` but not its
/// version, and `x.data = y` gives `x` other memory while it keeps its version.
pub struct StorageImpl {
    pub(super) data_ptr: RwLock<DataPtr>,
    /// Written only under the write lock.
    pub(super) nbytes: AtomicUsize,
    device: Device,
    allocator: Option<&'static dyn Allocator>,
    resizable: AtomicBool,
    is_external: bool,
}

impl StorageImpl {
    /// Takes over existing memory. `allocator` provides the memory when the storage grows; it is
    /// needed only for a resizable storage.
    pub fn new(
        nbytes: usize,
        data_ptr: DataPtr,
        allocator: Option<&'static dyn Allocator>,
        resizable: bool,
    ) -> Result<StorageImpl> {
        torch_internal_assert!(
            !resizable || allocator.is_some(),
            "For resizable storage, allocator must be provided"
        );
        check_size(nbytes, &data_ptr)?;
        Ok(StorageImpl {
            nbytes: AtomicUsize::new(nbytes),
            device: data_ptr.device(),
            allocator,
            // Growing would leave the memory that its owner still looks at.
            resizable: AtomicBool::new(resizable && !data_ptr.is_external()),
            is_external: data_ptr.is_external(),
            data_ptr: RwLock::new(data_ptr),
        })
    }

    /// Allocates new memory.
    pub fn allocate(
        nbytes: usize,
        allocator: &'static dyn Allocator,
        resizable: bool,
    ) -> Result<StorageImpl> {
        StorageImpl::new(nbytes, allocator.allocate(nbytes)?, Some(allocator), resizable)
    }

    /// The size in bytes. Another thread may change it unless the storage is locked.
    pub fn nbytes(&self) -> usize {
        self.nbytes.load(Ordering::Relaxed)
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn allocator(&self) -> Option<&'static dyn Allocator> {
        self.allocator
    }

    pub fn resizable(&self) -> bool {
        self.resizable.load(Ordering::Acquire)
    }

    /// Whoever hands the address of the memory to somebody else forbids that it moves. Memory without
    /// an allocator can never move.
    pub fn set_resizable(&self, resizable: bool) {
        self.resizable
            .store(resizable && self.allocator.is_some() && !self.is_external, Ordering::Release);
    }

    /// Whether the memory belongs to somebody else, such as NumPy. Access through this storage is locked.
    pub fn is_external(&self) -> bool {
        self.is_external
    }
}

/// A storage must not claim more bytes than its memory has, because safe code reads that many. A
/// buffer without an address is checked by its backend.
pub(super) fn check_size(nbytes: usize, data_ptr: &DataPtr) -> Result<()> {
    torch_check!(
        data_ptr.get().is_null() || nbytes <= data_ptr.nbytes(),
        "a storage of {nbytes} bytes does not fit memory of {} bytes",
        data_ptr.nbytes()
    );
    Ok(())
}

impl fmt::Debug for StorageImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StorageImpl")
            .field("nbytes", &self.nbytes())
            .field("device", &self.device)
            .field("resizable", &self.resizable())
            .field("is_external", &self.is_external)
            .finish_non_exhaustive()
    }
}
