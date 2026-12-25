// SPDX-License-Identifier: BSD-3-Clause

//! The memory of the tensors of one kernel call. This file has no original: there, a kernel takes
//! the pointers of its tensors whenever it likes.
//!
//! A kernel that does not use a [`crate::TensorIterator`] works like this:
//!
//! ```ignore
//! let operands = KernelOperands::new([(out, Access::Write), (self_, Access::Read)]);
//! let locked = operands.lock()?;
//! let (out, input) = (locked.ptr(0), locked.ptr(1)); // addresses of the first elements
//! let strides = locked.meta(1).strides();            // in elements
//! // Loop over the memory, on several threads if it pays.
//! ```
//!
//! [`KernelOperands::new`] copies the metadata of every tensor, and [`KernelOperands::lock`] locks
//! all storages at once and checks that the elements lie inside them. Another thread may have changed
//! the tensors in between; the kernel then still works on the memory that it looked at first. The
//! same tensor may appear several times, as in `a.add_(&a)`.
//!
//! Hold the result only while the kernel touches memory, and call no operator meanwhile. An operator
//! that uses one of the storages would fail, because this thread has them locked.

use crate::Tensor;
use crate::memory_overlap::assert_no_internal_overlap;
use smallvec::SmallVec;
use torch2rust_c10::{
    Access, Element, MemoryFormat, Result, Scalar, ScalarType, SharedPtr, StorageGuard, TensorMeta,
    lock_storages, torch_check, torch_check_type,
};

/// Copies of the metadata of the tensors that a kernel uses, and how it uses them.
#[derive(Debug, Clone)]
pub struct KernelOperands {
    entries: SmallVec<[(TensorMeta, Access); 4]>,
}

impl KernelOperands {
    pub fn new<'t>(tensors: impl IntoIterator<Item = (&'t Tensor, Access)>) -> KernelOperands {
        let copy = |(tensor, access): (&Tensor, Access)| (tensor.meta(), access);
        KernelOperands { entries: tensors.into_iter().map(copy).collect() }
    }

    pub fn from_metas(metas: impl IntoIterator<Item = (TensorMeta, Access)>) -> KernelOperands {
        KernelOperands { entries: metas.into_iter().collect() }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn meta(&self, index: usize) -> &TensorMeta {
        &self.entries[index].0
    }

    /// Locks the memory of all operands and checks their bounds. An operand that is written must not
    /// be one whose elements share memory, such as the result of `expand`.
    pub fn lock(&self) -> Result<LockedOperands<'_>> {
        for (meta, access) in &self.entries {
            if *access == Access::Write {
                assert_no_internal_overlap(meta)?;
            }
        }
        lock_metas(self.entries.iter().map(|(meta, access)| (meta, *access)))
    }
}

/// Locks the storages of tensors and finds the addresses of their first elements.
pub(crate) fn lock_metas<'a>(
    metas: impl Iterator<Item = (&'a TensorMeta, Access)> + Clone,
) -> Result<LockedOperands<'a>> {
    let mut storages: SmallVec<[_; 4]> = SmallVec::new();
    for (meta, access) in metas.clone() {
        storages.push((meta.storage()?, access));
    }
    let guard = lock_storages(storages)?;
    let mut entries = SmallVec::new();
    for (meta, access) in metas {
        let storage = meta.storage()?;
        meta.check_storage_bounds(storage.nbytes())?;
        let start = match access {
            Access::Read => guard.read_ptr(storage)?.cast_mut(),
            Access::Write => guard.write_ptr(storage)?,
        };
        let offset = meta.storage_offset() * meta.itemsize() as i64;
        entries.push((meta, SharedPtr::new(start).byte_offset(offset)));
    }
    Ok(LockedOperands { guard, entries })
}

/// The operands of a kernel while their memory is locked.
#[derive(Debug)]
pub struct LockedOperands<'a> {
    guard: StorageGuard<'a>,
    entries: SmallVec<[(&'a TensorMeta, SharedPtr); 4]>,
}

impl<'a> LockedOperands<'a> {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn meta(&self, index: usize) -> &'a TensorMeta {
        self.entries[index].0
    }

    /// The address of the first element. It is valid for the elements that the sizes and strides
    /// describe, for as long as this value lives, and for writing only if the operand was given as
    /// `Write`. It means nothing for a tensor without elements or without memory on the CPU.
    #[inline]
    pub fn ptr(&self, index: usize) -> SharedPtr {
        self.entries[index].1
    }

    /// The locks, from which a GPU backend takes the buffers of the storages
    /// ([`StorageGuard::data_ptr`]).
    pub fn guard(&self) -> &StorageGuard<'a> {
        &self.guard
    }

    /// The elements of a contiguous operand on the CPU. Fails for a `bool` tensor whose memory was
    /// never written and holds other bytes than 0 and 1.
    pub fn slice<T: Element>(&self, index: usize) -> Result<&[T]> {
        let meta = self.meta(index);
        let (offset, len) = contiguous_range::<T>(meta)?;
        self.guard.slice(meta.storage()?, offset, len)
    }

    /// Like [`LockedOperands::slice`], for an operand that was given as `Write`.
    pub fn slice_mut<T: Element>(&mut self, index: usize) -> Result<&mut [T]> {
        let meta = self.meta(index);
        let (offset, len) = contiguous_range::<T>(meta)?;
        if T::SCALAR_TYPE == ScalarType::Bool {
            // Memory that was never written may hold any byte, but a `bool` may not.
            let bytes: &mut [u8] = self.guard.slice_mut(meta.storage()?, offset, len)?;
            bytes.iter_mut().for_each(|byte| *byte = u8::from(*byte != 0));
        }
        self.guard.slice_mut(meta.storage()?, offset, len)
    }

    /// A copy of the elements of an operand on the CPU in row-major order, whatever its strides.
    pub fn to_vec<T: Element>(&self, index: usize) -> Result<Vec<T>> {
        check_type::<T>(self.meta(index))?;
        if T::SCALAR_TYPE == ScalarType::Bool {
            let bytes = self.gather::<u8>(index)?;
            return Ok(bytes
                .into_iter()
                .map(|byte| T::from_scalar(Scalar::Bool(byte != 0)))
                .collect());
        }
        self.gather(index)
    }

    /// `T` has the size of the elements, but need not be their type.
    fn gather<T: Element>(&self, index: usize) -> Result<Vec<T>> {
        let meta = self.meta(index);
        let (storage, offset) = (meta.storage()?, meta.storage_offset() as usize);
        if meta.is_empty() {
            return Ok(Vec::new());
        }
        if meta.is_contiguous(MemoryFormat::Contiguous) {
            return Ok(self.guard.slice(storage, offset, meta.numel() as usize)?.to_vec());
        }
        let dims = || meta.sizes().iter().zip(meta.strides());
        let extent: i64 = dims().map(|(size, stride)| (size - 1) * stride).sum();
        let data = self.guard.slice(storage, offset, extent as usize + 1)?;
        // Each dimension turns every place into as many as it is long.
        let mut places = vec![0];
        for (size, stride) in dims() {
            let row = |start: i64| (0..*size).map(move |i| start + i * stride);
            places = places.into_iter().flat_map(row).collect();
        }
        Ok(places.into_iter().map(|place| data[place as usize]).collect())
    }
}

fn check_type<T: Element>(meta: &TensorMeta) -> Result<()> {
    torch_check_type!(
        meta.dtype() == T::SCALAR_TYPE,
        "expected scalar type {} but found {}",
        T::SCALAR_TYPE,
        meta.dtype()
    );
    Ok(())
}

/// Where the elements of a contiguous tensor are in its storage.
fn contiguous_range<T: Element>(meta: &TensorMeta) -> Result<(usize, usize)> {
    check_type::<T>(meta)?;
    torch_check!(
        meta.is_contiguous(MemoryFormat::Contiguous),
        "only a contiguous tensor is one slice of memory"
    );
    Ok((meta.storage_offset() as usize, meta.numel() as usize))
}
