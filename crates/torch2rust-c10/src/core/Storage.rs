// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/Storage.h (missing: create_legacy, reset_legacy, UniqueStorageShareExternalPointer, MaybeOwnedTraits, ExclusivelyOwnedTraits)
//   partial c10/core/Storage.cpp (missing: isSharedStorageAlias)

//! A shared reference to a storage.

use crate::{Allocator, DataPtr, Result, StorageImpl};
use std::ops::Deref;
use std::sync::Arc;

/// A reference to a [`StorageImpl`]. Cloning it shares the memory.
#[derive(Debug, Clone)]
pub struct Storage(Arc<StorageImpl>);

impl Storage {
    /// See [`StorageImpl::new`].
    pub fn new(
        nbytes: usize,
        data_ptr: DataPtr,
        allocator: Option<&'static dyn Allocator>,
        resizable: bool,
    ) -> Result<Storage> {
        StorageImpl::new(nbytes, data_ptr, allocator, resizable).map(Storage::from)
    }

    /// See [`StorageImpl::allocate`].
    pub fn allocate(
        nbytes: usize,
        allocator: &'static dyn Allocator,
        resizable: bool,
    ) -> Result<Storage> {
        StorageImpl::allocate(nbytes, allocator, resizable).map(Storage::from)
    }

    pub fn use_count(&self) -> usize {
        Arc::strong_count(&self.0)
    }

    pub fn unique(&self) -> bool {
        self.use_count() == 1
    }

    /// Whether both refer to the same storage.
    pub fn is_alias_of(&self, other: &Storage) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub fn as_arc(&self) -> &Arc<StorageImpl> {
        &self.0
    }
}

impl From<StorageImpl> for Storage {
    fn from(storage: StorageImpl) -> Storage {
        Storage(Arc::new(storage))
    }
}

impl Deref for Storage {
    type Target = StorageImpl;

    fn deref(&self) -> &StorageImpl {
        &self.0
    }
}
