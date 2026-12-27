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
//! all storages at once and checks that the elements lie inside them. It fails if another thread has given an
//! argument of the operator another shape, type or device since the call began, and keeps all of them as they
//! are until the result is dropped ([`torch2rust_c10::arguments`]). So whatever the operator has checked still
//! holds. After the failure, the operator starts again by itself. The same tensor may appear several times, as in `a.add_(&a)`.
//!
//! Hold the result only while the kernel touches memory, and call no operator meanwhile. An operator
//! that uses one of the storages would fail, because this thread has them locked.

use crate::Tensor;
use crate::memory_overlap::assert_no_internal_overlap;
use smallvec::SmallVec;
use torch2rust_c10::{
    Access, Arguments, Element, HeldArguments, MemoryFormat, Result, Scalar, ScalarType, SharedPtr,
    StorageGuard, TensorMeta, hold_arguments, lock_storages, torch_check, torch_check_type,
};

/// The tensors among the arguments of a call.
pub(crate) struct CallTensors<'t, 'c, 'a>(&'a mut Arguments<'t, 'c>);

impl<'t> CallTensors<'t, '_, '_> {
    #[inline]
    pub(crate) fn add(&mut self, tensor: &'t Tensor) {
        self.0.add(tensor.as_impl());
    }

    #[inline]
    pub(crate) fn extend(&mut self, tensors: impl IntoIterator<Item = &'t Tensor>) {
        tensors.into_iter().for_each(|tensor| self.add(tensor));
    }
}

/// Surrounds each call of an operator, from the choice of the kernel on ([`torch2rust_c10::arguments`]).
#[inline]
pub(crate) fn with_arguments<'t, R>(
    note: impl Fn(&mut CallTensors<'t, '_, '_>),
    operator: impl Fn() -> Result<R>,
) -> Result<R> {
    torch2rust_c10::with_arguments(|arguments| note(&mut CallTensors(arguments)), operator)
}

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

    /// Append a read without recapturing any of the checked destinations.
    pub(crate) fn push_read(&mut self, meta: TensorMeta) {
        self.entries.push((meta, Access::Read));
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

    pub fn access(&self, index: usize) -> Access {
        self.entries[index].1
    }

    /// Locks the memory of all operands and checks their bounds. An operand that is written must not
    /// be one whose elements share memory, such as the result of `expand`.
    pub fn lock(&self) -> Result<LockedOperands<'_>> {
        for (meta, access) in &self.entries {
            if *access == Access::Write {
                assert_no_internal_overlap(meta)?;
            }
        }
        let operands = lock_metas(self.entries.iter().map(|(meta, access)| (meta, *access)))?;
        operands.hold_arguments()
    }

    /// Like [`KernelOperands::lock`], for a closure of the user. It may change the shape of tensors, and the
    /// operands are all that it gets.
    pub(crate) fn lock_for_user(&self) -> Result<LockedOperands<'_>> {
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
        // A dtype view can require stricter alignment than the original imported array.
        if storage.is_external() && !meta.is_empty() && meta.device().is_cpu() {
            torch_check!(
                start.addr().is_multiple_of(meta.dtype().to_real_value_type().element_size()),
                "the memory is not aligned for {}",
                meta.dtype()
            );
        }
        let offset = meta.storage_offset() * meta.itemsize() as i64;
        entries.push((meta, SharedPtr::new(start).byte_offset(offset)));
    }
    Ok(LockedOperands { held: None, guard, entries })
}

/// The operands of a kernel while their memory is locked.
#[derive(Debug)]
pub struct LockedOperands<'a> {
    held: Option<HeldArguments>,
    guard: StorageGuard<'a>,
    entries: SmallVec<[(&'a TensorMeta, SharedPtr); 4]>,
}

impl<'a> LockedOperands<'a> {
    /// Keeps the arguments of the operator as they are. This comes after the locks of the storages, for which
    /// it could wait otherwise while others wait for it.
    pub(crate) fn hold_arguments(mut self) -> Result<LockedOperands<'a>> {
        let storages = self.entries.iter().filter_map(|(meta, _)| meta.storage().ok());
        let held = hold_arguments(storages.filter(|storage| self.guard.is_writable(storage)))?;
        // The operator has looked whether its tensors share memory. A new storage may do so in another way.
        if held.has_other_storage() && self.shares_written_memory() {
            return Err(held.reject());
        }
        self.held = Some(held);
        Ok(self)
    }

    fn shares_written_memory(&self) -> bool {
        let storages =
            || self.entries.iter().filter_map(|(meta, _)| meta.storage().ok()).enumerate();
        storages().any(|(i, storage)| {
            self.guard.is_writable(storage)
                && storages().any(|(j, other)| i != j && storage.is_alias_of(other))
        })
    }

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
