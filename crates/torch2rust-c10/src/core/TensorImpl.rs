// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/TensorImpl.h (missing: symbolic sizes, ExtraMeta, BackendMeta, NamedTensorMetaInterface, SizesStridesPolicy, forward gradients, set_size, set_stride, raw_mutable_data, Extend, ReserveSpace, Resize, Reshape, FreeMemory, ShareData, ShareExternalPointer)
//   partial c10/core/TensorImpl.cpp (missing: symbolic sizes, PlacementDeleteContext, _change_backend_component_keys, forward gradients, Extend, ReserveSpace, Reshape, FreeMemory, ShareData, ShareExternalPointer)
//   replaced c10/core/UndefinedTensorImpl.h
//   replaced c10/core/UndefinedTensorImpl.cpp

//! The representation of a tensor: a storage and the description of how to look at it.
//!
//! `torch2rust-aten` wraps an `Arc<TensorImpl>` into the `Tensor` that users see. A tensor that the
//! original calls undefined is `None` here.

use crate::arguments::{Change, ChangeCounter, assert_not_held};
use crate::contiguity::{compute_contiguous, compute_non_overlapping_and_dense};
use crate::dispatch_key_set::{
    AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW, MKLDNN_KS, PYTHON_KS, SPARSE_CSR_KS,
    SPARSE_KS, get_autocast_related_key_set_from_backend,
    get_autograd_related_key_set_from_backend,
};
use crate::memory_format::{
    compute_channels_last_contiguous_2d, compute_channels_last_contiguous_3d,
    get_channels_last_strides_2d, get_channels_last_strides_3d, is_channels_last_strides_2d,
    is_channels_last_strides_3d,
};
use crate::sizes_and_strides::SizesAndStrides;
use crate::strides::contiguous_strides;
use crate::{
    BackendComponent, Device, DimVector, DispatchKey, DispatchKeySet, InferenceMode, Layout,
    MemoryFormat, PyObjectSlot, Result, ScalarType, Storage, ensure_registered, maybe_wrap_dim,
    torch_check, torch_error, torch_internal_assert,
};
use parking_lot::{RecursiveRwLock, RecursiveRwLockReadGuard, RwLock};
use std::any::Any;
use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, OnceLock};

/// What autograd knows about a tensor. The autograd crate implements it.
///
/// To get the implementation back, convert `&dyn AutogradMetaInterface` to `&dyn Any`, or the `Arc`
/// to `Arc<dyn Any + Send + Sync>`, and downcast. Several threads may call the methods at once.
pub trait AutogradMetaInterface: Any + Send + Sync {
    /// `self_impl` is the tensor that the metadata belongs to. Its type decides whether it can
    /// have a gradient.
    fn set_requires_grad(&self, requires_grad: bool, self_impl: &TensorImpl) -> Result<()>;

    fn requires_grad(&self) -> bool;

    /// The gradient that `backward` accumulated.
    fn grad(&self) -> Option<Arc<TensorImpl>>;

    /// Replaces the gradient (`mutable_grad`).
    fn set_grad(&self, grad: Option<Arc<TensorImpl>>);
}

/// Creates the metadata for a tensor without any, on behalf of code that does not know the
/// autograd crate.
pub trait AutogradMetaFactory: Send + Sync {
    fn make(&self) -> Arc<dyn AutogradMetaInterface>;
}

static META_FACTORY: OnceLock<&'static dyn AutogradMetaFactory> = OnceLock::new();

/// The autograd crate calls this once when the program starts. Later calls change nothing.
pub fn set_autograd_meta_factory(factory: &'static dyn AutogradMetaFactory) {
    let _ = META_FACTORY.set(factory);
}

pub fn get_autograd_meta_factory() -> Result<&'static dyn AutogradMetaFactory> {
    ensure_registered();
    META_FACTORY.get().copied().ok_or_else(|| {
        torch_error!(
            Runtime,
            "Support for autograd has not been loaded; the torch2rust crate registers it"
        )
    })
}

/// A counter of in-place changes, which autograd uses to notice that a saved value is no longer
/// what it was.
///
/// Clones share the counter. A view shares it with its base, `x.detach()` with `x`, and a saved
/// variable with its source. `x.data` gets one of its own, and `x.data = y` keeps the one of `x`.
/// An inference tensor has none.
#[derive(Debug, Clone)]
pub struct VariableVersion(Option<Arc<AtomicU32>>);

impl VariableVersion {
    pub fn new(version: u32) -> VariableVersion {
        VariableVersion(Some(Arc::new(AtomicU32::new(version))))
    }

    /// The version of an inference tensor.
    pub const fn disabled() -> VariableVersion {
        VariableVersion(None)
    }

    pub fn enabled(&self) -> bool {
        self.0.is_some()
    }

    /// Whether no other tensor shares the counter.
    pub fn unique(&self) -> bool {
        self.0.as_ref().is_none_or(|counter| Arc::strong_count(counter) == 1)
    }

    /// Counts a change. A tensor without a counter may be changed only in inference mode.
    pub fn bump(&self) -> Result<()> {
        match &self.0 {
            Some(counter) => {
                counter.fetch_add(1, Ordering::Release);
                Ok(())
            }
            None => check_inference_update(),
        }
    }

    pub fn set_version(&self, version: u32) -> Result<()> {
        let counter = self.0.as_ref().ok_or_else(|| {
            torch_error!(
                Runtime,
                "Tried to call torch.autograd._unsafe_set_version() on a tensor that does not have \
                 a version counter. Was it created in inference mode?"
            )
        })?;
        counter.store(version, Ordering::Release);
        Ok(())
    }

    pub fn current_version(&self) -> Result<u32> {
        match &self.0 {
            Some(counter) => Ok(counter.load(Ordering::Acquire)),
            None => Err(no_version()),
        }
    }
}

fn check_inference_update() -> Result<()> {
    torch_check!(
        InferenceMode::is_enabled(),
        "Inplace update to inference tensor outside InferenceMode is not allowed. You can make a \
         clone to get a normal tensor before doing inplace update. See \
         https://github.com/pytorch/rfcs/pull/17 for more details."
    );
    Ok(())
}

#[cold]
fn no_version() -> crate::Error {
    torch_error!(Runtime, "Inference tensors do not track version counter.")
}

/// The version counter of one tensor. The counter itself is allocated only when somebody shares or
/// changes it, because most results of operations see neither.
enum VersionSlot {
    Disabled,
    Enabled(OnceLock<VariableVersion>),
}

impl VersionSlot {
    fn new(version: VariableVersion) -> VersionSlot {
        if version.enabled() { VersionSlot::Enabled(version.into()) } else { VersionSlot::Disabled }
    }

    fn shared(&self) -> VariableVersion {
        match self {
            VersionSlot::Disabled => VariableVersion::disabled(),
            VersionSlot::Enabled(slot) => slot.get_or_init(|| VariableVersion::new(0)).clone(),
        }
    }
}

/// Facts about sizes and strides that operators ask for often.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ContiguityFlags {
    is_contiguous: bool,
    is_channels_last: bool,
    is_channels_last_contiguous: bool,
    is_channels_last_3d: bool,
    is_channels_last_3d_contiguous: bool,
    is_non_overlapping_and_dense: bool,
}

impl ContiguityFlags {
    /// `_refresh_contiguous`. The five-dimensional case gives each tensor at most one of the two
    /// channels-last formats.
    fn compute(sizes: &[i64], strides: &[i64], numel: i64) -> ContiguityFlags {
        let is_contiguous = compute_contiguous(sizes, strides, numel);
        let is_channels_last_contiguous = compute_channels_last_contiguous_2d(sizes, strides);
        let is_channels_last_3d_contiguous =
            !is_channels_last_contiguous && compute_channels_last_contiguous_3d(sizes, strides);
        let is_channels_last =
            !is_channels_last_3d_contiguous && is_channels_last_strides_2d(sizes, strides);
        ContiguityFlags {
            is_contiguous,
            is_channels_last,
            is_channels_last_contiguous,
            is_channels_last_3d: !is_channels_last && is_channels_last_strides_3d(sizes, strides),
            is_channels_last_3d_contiguous,
            is_non_overlapping_and_dense: is_contiguous
                || is_channels_last_contiguous
                || is_channels_last_3d_contiguous
                || compute_non_overlapping_and_dense(sizes, strides),
        }
    }

    const SPARSE: ContiguityFlags = ContiguityFlags {
        is_contiguous: false,
        is_channels_last: false,
        is_channels_last_contiguous: false,
        is_channels_last_3d: false,
        is_channels_last_3d_contiguous: false,
        is_non_overlapping_and_dense: false,
    };
}

/// The storage of a tensor and how it looks at it.
///
/// [`TensorImpl::meta`] returns a copy, which stays consistent while other threads change the
/// tensor. Reading several properties from one copy is also cheaper than asking the tensor for
/// each.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    storage: Option<Storage>,
    sizes_and_strides: SizesAndStrides,
    storage_offset: i64,
    numel: i64,
    key_set: DispatchKeySet,
    dtype: ScalarType,
    device: Device,
    flags: ContiguityFlags,
    is_wrapped_number: bool,
}

impl TensorMeta {
    /// Whether an operator that has checked the other one could go on with this one.
    fn looks_like(&self, other: &TensorMeta) -> bool {
        self.sizes() == other.sizes()
            && self.strides() == other.strides()
            && self.storage_offset == other.storage_offset
            && self.dtype == other.dtype
            && self.device == other.device
            && self.key_set == other.key_set
            && self.is_wrapped_number == other.is_wrapped_number
            && self.storage.is_some() == other.storage.is_some()
    }

    fn new(
        storage: Option<Storage>,
        key_set: DispatchKeySet,
        dtype: ScalarType,
        device: Device,
    ) -> TensorMeta {
        TensorMeta {
            storage,
            sizes_and_strides: SizesAndStrides::default(),
            storage_offset: 0,
            numel: 0,
            // Python keys mark a tensor with a Python subclass, which a new tensor never has.
            key_set: key_set - PYTHON_KS,
            dtype,
            device,
            flags: ContiguityFlags::compute(&[0], &[1], 0),
            is_wrapped_number: false,
        }
    }

    pub fn has_storage(&self) -> bool {
        self.storage.is_some()
    }

    pub fn storage(&self) -> Result<&Storage> {
        self.storage
            .as_ref()
            .ok_or_else(|| torch_error!(NotImplemented, "Cannot access storage of TensorImpl"))
    }

    pub fn sizes(&self) -> &[i64] {
        self.sizes_and_strides.sizes()
    }

    /// Distances between neighbours in each dimension, in elements.
    pub fn strides(&self) -> &[i64] {
        self.sizes_and_strides.strides()
    }

    pub fn dim(&self) -> usize {
        self.sizes().len()
    }

    /// The number of elements.
    pub fn numel(&self) -> i64 {
        self.numel
    }

    pub fn is_empty(&self) -> bool {
        self.numel == 0
    }

    /// The size of a dimension; a negative one counts from the last.
    pub fn size(&self, dim: i64) -> Result<i64> {
        Ok(self.sizes()[maybe_wrap_dim(dim, self.dim() as i64, false)? as usize])
    }

    /// The stride of a dimension; a negative one counts from the last.
    pub fn stride(&self, dim: i64) -> Result<i64> {
        Ok(self.strides()[maybe_wrap_dim(dim, self.dim() as i64, false)? as usize])
    }

    /// The place of the first element in the storage, in elements.
    pub fn storage_offset(&self) -> i64 {
        self.storage_offset
    }

    pub fn dtype(&self) -> ScalarType {
        self.dtype
    }

    /// Bytes per element.
    pub fn itemsize(&self) -> usize {
        self.dtype.element_size()
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn key_set(&self) -> DispatchKeySet {
        self.key_set
    }

    pub fn layout(&self) -> Result<Layout> {
        if !self.key_set.has_any(SPARSE_KS | SPARSE_CSR_KS | MKLDNN_KS) {
            Ok(Layout::Strided)
        } else if self.is_sparse() {
            Ok(Layout::Sparse)
        } else if self.key_set.has_all(SPARSE_CSR_KS) {
            Err(torch_error!(Runtime, "layout_impl is only implemented for TensorImpl subclasses."))
        } else {
            Ok(Layout::Mkldnn)
        }
    }

    pub fn is_sparse(&self) -> bool {
        self.key_set.has_all(SPARSE_KS)
    }

    pub fn is_conj(&self) -> bool {
        self.key_set.has(DispatchKey::Conjugate)
    }

    pub fn is_neg(&self) -> bool {
        self.key_set.has(DispatchKey::Negative)
    }

    pub fn is_zerotensor(&self) -> bool {
        self.key_set.has(DispatchKey::ZeroTensor)
    }

    /// Whether the tensor was made in inference mode and stays out of autograd.
    pub fn is_inference(&self) -> bool {
        !self.key_set.has_any(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW)
    }

    /// Whether the tensor stands for a number, as `2` in `t + 2`. It then has less say in the type
    /// of the result than other tensors.
    pub fn is_wrapped_number(&self) -> bool {
        self.is_wrapped_number
    }

    pub fn support_as_strided(&self) -> bool {
        !self.key_set.has(DispatchKey::NestedTensor)
            && !self.key_set.has(DispatchKey::Functionalize)
            && self.device.supports_as_strided()
    }

    /// Whether the elements lie in memory without gaps in the order of the format.
    pub fn is_contiguous(&self, memory_format: MemoryFormat) -> bool {
        match memory_format {
            MemoryFormat::ChannelsLast => self.flags.is_channels_last_contiguous,
            MemoryFormat::ChannelsLast3d => self.flags.is_channels_last_3d_contiguous,
            MemoryFormat::Contiguous | MemoryFormat::Preserve => self.flags.is_contiguous,
        }
    }

    /// Whether the strides look like those of a channels-last tensor, gaps allowed.
    pub fn is_strides_like(&self, memory_format: MemoryFormat) -> bool {
        match memory_format {
            MemoryFormat::ChannelsLast => self.flags.is_channels_last,
            MemoryFormat::ChannelsLast3d => self.flags.is_channels_last_3d,
            MemoryFormat::Contiguous | MemoryFormat::Preserve => false,
        }
    }

    /// Whether the elements lie in memory without gaps in some order of the dimensions, and no two
    /// share a place.
    pub fn is_non_overlapping_and_dense(&self) -> bool {
        self.flags.is_non_overlapping_and_dense
    }

    /// Fails unless every element lies within a storage of `nbytes` bytes. The setters below do not
    /// check that, like those of the original. A kernel that reads through a pointer calls this
    /// after it has locked the storage, with the size that the storage has then.
    pub fn check_storage_bounds(&self, nbytes: usize) -> Result<()> {
        if self.numel == 0 {
            return Ok(());
        }
        // Strides are never negative, so the first element is the lowest and the last the highest.
        let last = self
            .sizes()
            .iter()
            .zip(self.strides())
            .try_fold(self.storage_offset, |sum, (size, stride)| {
                sum.checked_add((size - 1).checked_mul(*stride)?)
            })
            .and_then(|last| usize::try_from(last).ok())
            .and_then(|last| last.checked_add(1)?.checked_mul(self.itemsize()));
        torch_check!(
            self.storage_offset >= 0 && last.is_some_and(|end| end <= nbytes),
            "sizes {:?}, strides {:?} and storage offset {} are out of bounds for a storage of \
             {nbytes} bytes",
            self.sizes(),
            self.strides(),
            self.storage_offset
        );
        Ok(())
    }

    /// Sets sizes and strides, and the offset if given. A negative stride becomes that of a
    /// contiguous tensor. The caller checks the bounds. On an error nothing changes.
    pub fn set_sizes_and_strides(
        &mut self,
        sizes: &[i64],
        strides: &[i64],
        storage_offset: Option<i64>,
    ) -> Result<()> {
        torch_check!(
            sizes.len() == strides.len(),
            "dimensionality of sizes ({}) must match dimensionality of strides ({})",
            sizes.len(),
            strides.len()
        );
        if strides.iter().all(|stride| *stride >= 0) {
            self.set_geometry(sizes, strides)?;
        } else {
            let mut strides = DimVector::from_slice(strides);
            for dim in (0..strides.len()).rev() {
                if strides[dim] >= 0 {
                    continue;
                }
                strides[dim] = match dim + 1 {
                    next if next == sizes.len() => 1,
                    next => strides[next]
                        .checked_mul(sizes[next].max(1))
                        .ok_or_else(|| torch_error!(Runtime, "Stride calculation overflowed"))?,
                };
            }
            self.set_geometry(sizes, &strides)?;
        }
        if let Some(storage_offset) = storage_offset {
            self.storage_offset = storage_offset;
        }
        Ok(())
    }

    /// Sets the sizes and the strides of a contiguous tensor. On an error nothing changes.
    pub fn set_sizes_contiguous(&mut self, sizes: &[i64]) -> Result<()> {
        self.set_geometry(sizes, &contiguous_strides(sizes)?)
    }

    /// Gives the tensor the strides of a memory format. The elements in memory stay where they are.
    /// On an error nothing changes.
    pub fn empty_tensor_restride(&mut self, memory_format: MemoryFormat) -> Result<()> {
        let sizes = DimVector::from_slice(self.sizes());
        let strides = match memory_format {
            MemoryFormat::Contiguous => contiguous_strides(&sizes)?,
            MemoryFormat::ChannelsLast => {
                torch_check!(
                    sizes.len() == 4,
                    "required rank 4 tensor to use channels_last format"
                );
                get_channels_last_strides_2d(&sizes)?
            }
            MemoryFormat::ChannelsLast3d => {
                torch_check!(
                    sizes.len() == 5,
                    "required rank 5 tensor to use channels_last_3d format"
                );
                get_channels_last_strides_3d(&sizes)?
            }
            MemoryFormat::Preserve => {
                return Err(torch_error!(Runtime, "unsupported memory format {memory_format}"));
            }
        };
        self.set_geometry(&sizes, &strides)
    }

    fn set_geometry(&mut self, sizes: &[i64], strides: &[i64]) -> Result<()> {
        // `safe_compute_numel`: a negative size overflows too, because it is large without a sign.
        let numel = sizes
            .iter()
            .try_fold(1u64, |product, size| product.checked_mul(*size as u64))
            .and_then(|product| i64::try_from(product).ok())
            .ok_or_else(|| torch_error!(Runtime, "numel: integer multiplication overflow"))?;
        self.sizes_and_strides = SizesAndStrides::new(sizes, strides);
        self.numel = numel;
        self.flags = if self.is_sparse() {
            ContiguityFlags::SPARSE
        } else {
            ContiguityFlags::compute(sizes, strides, numel)
        };
        Ok(())
    }

    /// The caller checks the bounds.
    pub fn set_storage_offset(&mut self, storage_offset: i64) {
        self.storage_offset = storage_offset;
    }

    /// Looks at another storage with the same type, sizes and strides.
    pub fn set_storage_keep_dtype(&mut self, storage: Storage) {
        self.device = storage.device();
        self.storage = Some(storage);
    }

    pub fn set_storage_and_dtype(&mut self, storage: Storage, dtype: ScalarType) {
        self.set_storage_keep_dtype(storage);
        self.dtype = dtype;
    }

    /// Only a tensor without dimensions can stand for a number.
    pub fn set_wrapped_number(&mut self, value: bool) -> Result<()> {
        torch_internal_assert!(self.dim() == 0);
        self.is_wrapped_number = value;
        Ok(())
    }

    /// `_set_conj`: whether the elements in memory are the conjugates of those of the tensor.
    pub fn set_conj(&mut self, value: bool) -> Result<()> {
        torch_internal_assert!(!value || self.dtype.is_complex_type());
        self.set_key(DispatchKey::Conjugate, value);
        Ok(())
    }

    /// `_set_neg`: whether the elements in memory are the negatives of those of the tensor.
    pub fn set_neg(&mut self, value: bool) {
        self.set_key(DispatchKey::Negative, value);
    }

    fn set_key(&mut self, key: DispatchKey, value: bool) {
        self.key_set = if value { self.key_set.add(key) } else { self.key_set.remove(key) };
    }
}

/// A tensor. Threads share it through an `Arc`; every method takes `&self`.
///
/// The geometry of a tensor can change after it was created, by `resize_`, `set_` and
/// `x.data = y`, so it sits behind a lock. The lock is held only inside the methods here and never
/// while waiting for anything else.
pub struct TensorImpl {
    // `RecursiveRwLock`, because the closure of `with_meta` may read the same tensor again.
    meta: RecursiveRwLock<TensorMeta>,
    version: RwLock<VersionSlot>,
    changes: ChangeCounter,
    /// Set at most once, which makes reading it as cheap as reading a pointer.
    autograd_meta: OnceLock<Arc<dyn AutogradMetaInterface>>,
    pyobj_slot: PyObjectSlot,
}

// The original keeps a tensor within 26 words; see Note [TensorImpl size constraints] there. Here, one more counts
// the changes.
const _: () = assert!(size_of::<TensorImpl>() <= 27 * size_of::<u64>());

impl TensorImpl {
    fn from_meta(meta: TensorMeta) -> TensorImpl {
        let version = if meta.is_inference() {
            VersionSlot::Disabled
        } else {
            VersionSlot::Enabled(OnceLock::new())
        };
        TensorImpl {
            meta: RecursiveRwLock::new(meta),
            version: RwLock::new(version),
            changes: ChangeCounter::default(),
            autograd_meta: OnceLock::new(),
            pyobj_slot: PyObjectSlot::default(),
        }
    }

    /// Adds the autograd and autocast keys that belong to the backend. In inference mode, the
    /// tensor gets no autograd keys.
    fn complete_key_set(key_set: DispatchKeySet) -> DispatchKeySet {
        let backend = key_set.highest_backend_key();
        let key_set = key_set | get_autocast_related_key_set_from_backend(backend);
        if InferenceMode::is_enabled() {
            key_set - AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW
        } else {
            key_set | get_autograd_related_key_set_from_backend(backend)
        }
    }

    /// A tensor with one dimension of size zero that looks at `storage`. `key_set` is the backend
    /// key, from [`crate::compute_dispatch_key`]; the other keys follow from it.
    ///
    /// Set the sizes through [`TensorImpl::get_mut`] before you put the tensor into an `Arc`.
    pub fn new(storage: Storage, key_set: DispatchKeySet, dtype: ScalarType) -> TensorImpl {
        let device = storage.device();
        let key_set = Self::complete_key_set(key_set);
        Self::from_meta(TensorMeta::new(Some(storage), key_set, dtype, device))
    }

    /// Like [`TensorImpl::new`], for a view of a tensor with the complete `key_set`, which stays as
    /// it is. The view still needs the version counter of its base
    /// ([`TensorImpl::set_version_counter`]).
    pub fn new_view(storage: Storage, key_set: DispatchKeySet, dtype: ScalarType) -> TensorImpl {
        let device = storage.device();
        Self::from_meta(TensorMeta::new(Some(storage), key_set, dtype, device))
    }

    /// Like [`TensorImpl::new`], for a tensor whose elements are not in a storage.
    pub fn without_storage(
        key_set: DispatchKeySet,
        dtype: ScalarType,
        device: Device,
    ) -> TensorImpl {
        let key_set = Self::complete_key_set(key_set);
        Self::from_meta(TensorMeta::new(None, key_set, dtype, device))
    }

    /// A copy of the metadata at this moment. Kernels take it once per tensor.
    pub fn meta(&self) -> TensorMeta {
        self.meta.read().clone()
    }

    /// Reads the metadata without a copy. The closure must not change a tensor or lock a storage,
    /// because it runs under the lock of the metadata.
    #[inline]
    pub fn with_meta<R>(&self, read: impl FnOnce(&TensorMeta) -> R) -> R {
        read(&self.meta.read())
    }

    /// Changes the metadata. Other threads see either all of the change or nothing. The closure
    /// must not use this tensor in another way or lock anything, because it runs under the lock of
    /// the metadata.
    ///
    /// It waits for the kernels that use the tensor as an argument at this moment.
    pub fn update_meta<R>(&self, change: impl FnOnce(&mut TensorMeta) -> R) -> R {
        assert_not_held(self);
        let mut meta = self.meta.write();
        // Before the change, in case that it panics halfway.
        self.changes.count(self, Change::Shape);
        change(&mut meta)
    }

    pub(crate) fn changes(&self) -> &ChangeCounter {
        &self.changes
    }

    /// Keeps the metadata as it is.
    pub(crate) fn lock_meta(&self) -> RecursiveRwLockReadGuard<'_, TensorMeta> {
        self.meta.read()
    }

    /// The metadata of a tensor that nobody else has yet.
    pub fn get_mut(&mut self) -> &mut TensorMeta {
        self.meta.get_mut()
    }

    pub fn key_set(&self) -> DispatchKeySet {
        self.with_meta(TensorMeta::key_set)
    }

    pub fn dtype(&self) -> ScalarType {
        self.with_meta(TensorMeta::dtype)
    }

    pub fn device(&self) -> Device {
        self.with_meta(TensorMeta::device)
    }

    pub fn dim(&self) -> usize {
        self.with_meta(TensorMeta::dim)
    }

    pub fn numel(&self) -> i64 {
        self.with_meta(TensorMeta::numel)
    }

    pub fn sizes(&self) -> DimVector {
        self.with_meta(|meta| DimVector::from_slice(meta.sizes()))
    }

    pub fn strides(&self) -> DimVector {
        self.with_meta(|meta| DimVector::from_slice(meta.strides()))
    }

    pub fn storage_offset(&self) -> i64 {
        self.with_meta(TensorMeta::storage_offset)
    }

    pub fn is_contiguous(&self, memory_format: MemoryFormat) -> bool {
        self.with_meta(|meta| meta.is_contiguous(memory_format))
    }

    pub fn is_inference(&self) -> bool {
        self.with_meta(TensorMeta::is_inference)
    }

    /// The counter of this tensor, to give to another tensor that shares its memory.
    pub fn version_counter(&self) -> VariableVersion {
        self.version.read().shared()
    }

    /// Counts a change in place. Every operation that writes to an existing tensor calls it.
    pub fn bump_version(&self) -> Result<()> {
        match &*self.version.read() {
            VersionSlot::Disabled => check_inference_update(),
            VersionSlot::Enabled(slot) => slot.get_or_init(|| VariableVersion::new(0)).bump(),
        }
    }

    pub fn current_version(&self) -> Result<u32> {
        match &*self.version.read() {
            VersionSlot::Disabled => Err(no_version()),
            VersionSlot::Enabled(slot) => {
                slot.get().map_or(Ok(0), VariableVersion::current_version)
            }
        }
    }

    /// Whether no other tensor shares the version of this one.
    pub fn unique_version(&self) -> bool {
        match &*self.version.read() {
            VersionSlot::Disabled => true,
            VersionSlot::Enabled(slot) => slot.get().is_none_or(VariableVersion::unique),
        }
    }

    /// Makes the tensor count its changes with the counter of another one.
    pub fn set_version_counter(&self, version: VariableVersion) -> Result<()> {
        torch_check!(
            !(version.enabled() && self.is_inference()),
            "Cannot set version_counter for inference tensor"
        );
        *self.version.write() = VersionSlot::new(version);
        Ok(())
    }

    /// Whether [`TensorImpl::shallow_copy_from`] can take over a tensor with these keys.
    pub fn has_compatible_shallow_copy_type(&self, from: DispatchKeySet) -> bool {
        use BackendComponent::*;
        let own = self.key_set();
        let has = |set: DispatchKeySet, key: DispatchKey, backends: &[BackendComponent]| {
            set.has(key) && backends.iter().any(|backend| set.has_backend(*backend))
        };
        let both = |key: DispatchKey, backends: &[BackendComponent]| {
            has(own, key, backends) && has(from, key, backends)
        };
        own == from
            || both(DispatchKey::Dense, &[CPUBit, CUDABit, MPSBit, HIPBit, XPUBit, HPUBit, MTIABit])
            || both(DispatchKey::Sparse, &[CPUBit, CUDABit, MPSBit, HIPBit, XPUBit])
            || (own.has(DispatchKey::SparseCsr) && from.has(DispatchKey::SparseCsr))
    }

    /// Another tensor that looks at the same storage in the same way, without a gradient history.
    /// `x.detach()` passes the counter of `x`, and `x.data` a new one.
    pub fn shallow_copy_and_detach(&self, version: VariableVersion) -> TensorImpl {
        let copy = Self::from_meta(self.meta());
        if !copy.is_inference() {
            *copy.version.write() = VersionSlot::new(version);
        }
        copy
    }

    /// Makes this tensor look like `source`, as in `x.data = source`. Its gradient history and its
    /// version counter stay.
    pub fn shallow_copy_from(&self, source: &TensorImpl) -> Result<()> {
        let mut meta = source.meta();
        torch_check!(
            self.has_compatible_shallow_copy_type(meta.key_set),
            "Attempted to call `variable.set_data(tensor)`, but `variable` and `tensor` have \
             incompatible tensor type."
        );
        assert_not_held(self);
        let mut own = self.meta.write();
        meta.key_set = meta.key_set | (own.key_set & PYTHON_KS);
        let is_like_before = meta.looks_like(&own);
        self.changes.count(self, if is_like_before { Change::OnlyStorage } else { Change::Shape });
        let old = std::mem::replace(&mut *own, meta);
        // Releases the old storage only after the lock is gone.
        drop(own);
        drop(old);
        Ok(())
    }

    /// What autograd attached to the tensor. `None` is the same as no gradient and no history.
    #[inline]
    pub fn autograd_meta(&self) -> Option<&Arc<dyn AutogradMetaInterface>> {
        self.autograd_meta.get()
    }

    /// Attaches the metadata. That happens at most once; a second time is an error.
    pub fn set_autograd_meta(&self, meta: Arc<dyn AutogradMetaInterface>) -> Result<()> {
        self.autograd_meta
            .set(meta)
            .map_err(|_| torch_error!(Runtime, "the tensor already has autograd metadata"))
    }

    /// The metadata, made by `init` if there is none. When several threads come at once, all get
    /// that of the first.
    pub fn autograd_meta_or_init(
        &self,
        init: impl FnOnce() -> Arc<dyn AutogradMetaInterface>,
    ) -> &Arc<dyn AutogradMetaInterface> {
        self.autograd_meta.get_or_init(init)
    }

    /// Where a binding for another language notes its object for this tensor.
    #[inline]
    pub fn pyobj_slot(&self) -> &PyObjectSlot {
        &self.pyobj_slot
    }

    pub fn requires_grad(&self) -> bool {
        self.autograd_meta().is_some_and(|meta| meta.requires_grad())
    }

    pub fn set_requires_grad(&self, requires_grad: bool) -> Result<()> {
        torch_check!(
            !(requires_grad && self.is_inference() && !InferenceMode::is_enabled()),
            "Setting requires_grad=True on inference tensor outside InferenceMode is not allowed."
        );
        if !requires_grad && self.autograd_meta().is_none() {
            return Ok(());
        }
        let meta = match self.autograd_meta() {
            Some(meta) => meta,
            None => {
                let factory = get_autograd_meta_factory()?;
                self.autograd_meta_or_init(|| factory.make())
            }
        };
        meta.set_requires_grad(requires_grad, self)
    }

    /// The gradient that `backward` accumulated.
    pub fn grad(&self) -> Option<Arc<TensorImpl>> {
        self.autograd_meta()?.grad()
    }
}

impl fmt::Debug for TensorImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TensorImpl")
            .field("meta", &self.meta())
            .field("requires_grad", &self.requires_grad())
            .finish_non_exhaustive()
    }
}
