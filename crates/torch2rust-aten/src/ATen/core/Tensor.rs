// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/core/Tensor.h
//   partial aten/src/ATen/core/Tensor.cpp (missing: TensorBase::toString, enforce_invariants, print, __dispatch_requires_grad_ of subclasses)
//   partial aten/src/ATen/core/TensorBase.h (missing: symbolic sizes, accessor, packed_accessor, sparse and quantized and nested properties, names, MaybeOwned)
//   partial aten/src/ATen/templates/TensorBody.h (missing: symbolic sizes, fw_grad, item with a type, wrap_tensor_impl)
//   replaced aten/src/ATen/templates/TensorMethods.cpp

//! The handle to a tensor that users hold.

use crate::backend::observe;
use crate::core::variable_hooks_interface::{
    BackwardOpts, NodeRef, TensorHook, get_variable_hooks, has_variable_hooks,
};
use crate::empty_tensor::empty_cpu;
use crate::{IntArrayRef, KernelOperands};
use std::fmt;
use std::sync::Arc;
use torch2rust_c10::dim_vector::DimVector;
use torch2rust_c10::{
    Access, Device, DeviceType, DispatchKeySet, Element, Layout, MemoryFormat, Result, ScalarType,
    Storage, TensorImpl, TensorMeta, TensorOptions, torch_check, torch_check_type, torch_error,
};

/// A tensor: numbers of one type in the memory of one device, seen with a shape.
///
/// A `Tensor` is a handle, as in Python. Copies of the handle are the same tensor, and views such as
/// [`Tensor::transpose`] are other tensors with the same memory. In both cases a change through one
/// is visible through the other.
///
/// # Copying
///
/// - [`Tensor::shallow_clone`] copies the handle. It costs as much as copying an `Arc`. The trait
///   method does the same, but has to be written as `Clone::clone(&x)`.
/// - `x.clone()` is the operator of PyTorch with that name and **copies the data**. A method of the
///   type itself comes before that of a trait.
///
/// ```ignore
/// let x = Tensor::from_slice(&[1.0f32, 2.0], [2]);
/// let same = x.shallow_clone();
/// let copy = x.clone();
/// x.fill__scalar(0.0);
/// assert_eq!(same.to_vec::<f32>(), [0.0, 0.0]);
/// assert_eq!(copy.to_vec::<f32>(), [1.0, 2.0]);
/// ```
///
/// # Errors
///
/// `x.matmul(&y)` panics when the arguments do not fit, and `x.try_matmul(&y)` returns the error. The
/// same holds for every other operator and for `+`, `-`, `*` and `/`, which panic.
///
/// # Threads
///
/// Tensors can be used by several threads at once. An operator locks the memory of its arguments
/// while its kernel runs: readers run at the same time and writers alone. The order of writes from
/// different threads is not determined. Memory that belongs to NumPy or C is not protected, because
/// its owner does not know about the locks.
#[derive(Clone)]
pub struct Tensor(Arc<TensorImpl>);

fn check_type<T: Element>(meta: &TensorMeta) -> Result<()> {
    torch_check_type!(
        meta.dtype() == T::SCALAR_TYPE,
        "expected scalar type {} but found {}",
        T::SCALAR_TYPE,
        meta.dtype()
    );
    Ok(())
}

impl Tensor {
    #[doc(hidden)]
    pub fn from_impl(tensor: Arc<TensorImpl>) -> Tensor {
        Tensor(tensor)
    }

    #[doc(hidden)]
    pub fn as_impl(&self) -> &Arc<TensorImpl> {
        &self.0
    }

    #[doc(hidden)]
    pub fn into_impl(self) -> Arc<TensorImpl> {
        self.0
    }

    /// The same tensor under another handle. See [Copying](Tensor#copying).
    #[must_use]
    pub fn shallow_clone(&self) -> Tensor {
        Tensor(Arc::clone(&self.0))
    }

    /// A tensor on the CPU with a copy of the data in row-major order.
    ///
    /// ```
    /// # use torch2rust_aten::Tensor;
    /// let x = Tensor::from_slice(&[1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0], [2, 3]);
    /// assert_eq!(x.to_vec::<f32>(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    /// ```
    #[track_caller]
    pub fn from_slice<'a, T: Element>(data: &[T], shape: impl Into<IntArrayRef<'a>>) -> Tensor {
        Tensor::try_from_slice(data, shape).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::from_slice`], but returns the error.
    pub fn try_from_slice<'a, T: Element>(
        data: &[T],
        shape: impl Into<IntArrayRef<'a>>,
    ) -> Result<Tensor> {
        let shape = shape.into();
        let tensor = empty_cpu(&shape, Some(T::SCALAR_TYPE), None)?;
        torch_check!(
            tensor.numel() == data.len() as i64,
            "shape '{:?}' is invalid for input of size {}",
            &*shape,
            data.len()
        );
        // Nobody else has the tensor, so this is no change that autograd has to know about.
        tensor.write_data(|target: &mut [T]| target.copy_from_slice(data))?;
        Ok(tensor)
    }

    /// Like [`Tensor::from_slice`].
    #[track_caller]
    pub fn from_vec<'a, T: Element>(data: Vec<T>, shape: impl Into<IntArrayRef<'a>>) -> Tensor {
        Tensor::from_slice(&data, shape)
    }

    /// Like [`Tensor::from_vec`], but returns the error.
    pub fn try_from_vec<'a, T: Element>(
        data: Vec<T>,
        shape: impl Into<IntArrayRef<'a>>,
    ) -> Result<Tensor> {
        Tensor::try_from_slice(&data, shape)
    }

    /// The elements in row-major order. A tensor on another device is copied to the CPU first, which
    /// waits for the commands before.
    #[track_caller]
    pub fn to_vec<T: Element>(&self) -> Vec<T> {
        self.try_to_vec().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::to_vec`], but returns the error: `Type` for another type than that of the
    /// tensor.
    pub fn try_to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let meta = self.0.meta();
        check_type::<T>(&meta)?;
        if !meta.device().is_cpu() {
            return self.try_to(DeviceType::CPU)?.try_to_vec();
        }
        if meta.is_conj() || meta.is_neg() {
            return self.try_clone()?.try_to_vec();
        }
        let operands = KernelOperands::from_metas([(meta, Access::Read)]);
        let locked = operands.lock()?;
        locked.to_vec(0)
    }

    /// Reads the elements without a copy.
    ///
    /// Works only for a contiguous tensor on the CPU whose elements have the type `T`. The memory is
    /// locked for reading while the closure runs. Other threads can read it meanwhile, but the
    /// closure itself must not use the tensor or a view of it in an operator, which would fail with a
    /// `Runtime` error.
    #[track_caller]
    pub fn with_data<T: Element, R>(&self, read: impl FnOnce(&[T]) -> R) -> R {
        self.try_with_data(read).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::with_data`], but returns the error: `Type` for another type, and `Runtime` for
    /// a tensor that is not contiguous or not on the CPU.
    pub fn try_with_data<T: Element, R>(&self, read: impl FnOnce(&[T]) -> R) -> Result<R> {
        let meta = self.0.meta();
        check_direct_access::<T>(&meta)?;
        let operands = KernelOperands::from_metas([(meta, Access::Read)]);
        let locked = operands.lock_for_user()?;
        Ok(read(locked.slice(0)?))
    }

    /// Changes the elements in place, and counts it as a change for autograd.
    ///
    /// The conditions are those of [`Tensor::with_data`]. The memory is locked for writing: the
    /// closure must not use the tensor or a view of it in any other way, and an operator that tries
    /// fails with a `Runtime` error.
    #[track_caller]
    pub fn with_data_mut<T: Element, R>(&self, write: impl FnOnce(&mut [T]) -> R) -> R {
        self.try_with_data_mut(write).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::with_data_mut`], but returns the error.
    pub fn try_with_data_mut<T: Element, R>(&self, write: impl FnOnce(&mut [T]) -> R) -> Result<R> {
        check_direct_access::<T>(&self.0.meta())?;
        self.0.bump_version()?;
        self.write_data(write)
    }

    fn write_data<T: Element, R>(&self, write: impl FnOnce(&mut [T]) -> R) -> Result<R> {
        let operands = KernelOperands::new([(self, Access::Write)]);
        let mut locked = operands.lock_for_user()?;
        check_direct_access::<T>(locked.meta(0))?;
        Ok(write(locked.slice_mut(0)?))
    }

    /// A copy of everything that describes the tensor. Asking it several questions is cheaper than
    /// asking the tensor, and the answers belong together even if another thread changes the tensor.
    #[doc(hidden)]
    pub fn meta(&self) -> TensorMeta {
        self.0.meta()
    }

    #[doc(hidden)]
    #[inline]
    pub fn key_set(&self) -> DispatchKeySet {
        self.0.key_set()
    }

    pub fn sizes(&self) -> DimVector {
        self.0.sizes()
    }

    /// The same as [`Tensor::sizes`], under the name in Python.
    pub fn shape(&self) -> DimVector {
        self.0.sizes()
    }

    /// The length of a dimension; a negative one counts from the last. An `Index` error for a
    /// dimension that the tensor does not have.
    #[track_caller]
    pub fn size(&self, dim: i64) -> i64 {
        self.try_size(dim).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::size`], but returns the error.
    pub fn try_size(&self, dim: i64) -> Result<i64> {
        self.0.with_meta(|meta| meta.size(dim))
    }

    /// How far neighbours in each dimension are apart, in elements.
    pub fn strides(&self) -> DimVector {
        self.0.strides()
    }

    #[track_caller]
    pub fn stride(&self, dim: i64) -> i64 {
        self.try_stride(dim).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::stride`], but returns the error.
    pub fn try_stride(&self, dim: i64) -> Result<i64> {
        self.0.with_meta(|meta| meta.stride(dim))
    }

    /// The number of dimensions.
    pub fn dim(&self) -> i64 {
        self.0.dim() as i64
    }

    /// The number of elements.
    pub fn numel(&self) -> i64 {
        self.0.numel()
    }

    pub fn dtype(&self) -> ScalarType {
        self.0.dtype()
    }

    pub fn device(&self) -> Device {
        self.0.device()
    }

    pub fn layout(&self) -> Layout {
        self.0.with_meta(TensorMeta::layout).unwrap_or(Layout::Strided)
    }

    /// The place of the first element in the storage, in elements.
    pub fn storage_offset(&self) -> i64 {
        self.0.storage_offset()
    }

    #[track_caller]
    #[doc(hidden)]
    pub fn storage(&self) -> Storage {
        self.try_storage().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::storage`], but returns the error.
    #[doc(hidden)]
    pub fn try_storage(&self) -> Result<Storage> {
        self.0.with_meta(|meta| meta.storage().cloned())
    }

    /// Bytes per element.
    pub fn itemsize(&self) -> usize {
        self.dtype().element_size()
    }

    /// The type, device and layout, for a new tensor like this one.
    #[doc(hidden)]
    pub fn options(&self) -> TensorOptions {
        self.0.with_meta(|meta| TensorOptions {
            dtype_opt: Some(meta.dtype()),
            device_opt: Some(meta.device()),
            layout_opt: Some(meta.layout().unwrap_or(Layout::Strided)),
            ..Default::default()
        })
    }

    /// Whether the elements lie in memory one after the other in the order of the format.
    pub fn is_contiguous(&self, memory_format: MemoryFormat) -> bool {
        self.0.is_contiguous(memory_format)
    }

    pub fn is_non_overlapping_and_dense(&self) -> bool {
        self.0.with_meta(TensorMeta::is_non_overlapping_and_dense)
    }

    /// The memory format that the strides look like.
    pub fn suggest_memory_format(&self) -> MemoryFormat {
        self.0.with_meta(suggest_memory_format)
    }

    pub fn is_cpu(&self) -> bool {
        self.device().is_cpu()
    }

    pub fn is_cuda(&self) -> bool {
        self.device().is_cuda()
    }

    pub fn is_mps(&self) -> bool {
        self.device().is_mps()
    }

    /// Whether the tensor has a shape but no memory.
    pub fn is_meta(&self) -> bool {
        self.device().is_meta()
    }

    /// The real component, sharing storage with this tensor.
    pub fn real(&self) -> Tensor {
        crate::functions::real(self)
    }

    pub fn try_real(&self) -> Result<Tensor> {
        crate::ops::real::call(self)
    }

    /// The imaginary component of a complex tensor.
    pub fn imag(&self) -> Tensor {
        crate::functions::imag(self)
    }

    pub fn try_imag(&self) -> Result<Tensor> {
        crate::ops::imag::call(self)
    }

    pub fn is_floating_point(&self) -> bool {
        self.dtype().is_floating_type()
    }

    /// Whether both are the same tensor, and not only equal or views of the same memory.
    pub fn is_same(&self, other: &Tensor) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Whether both use the same memory.
    pub fn is_alias_of(&self, other: &Tensor) -> bool {
        match (self.try_storage(), other.try_storage()) {
            (Ok(a), Ok(b)) => a.is_alias_of(&b),
            _ => false,
        }
    }

    pub fn is_same_size(&self, other: &Tensor) -> bool {
        self.sizes() == other.sizes()
    }

    // Autograd.

    pub fn requires_grad(&self) -> bool {
        self.0.requires_grad()
    }

    /// The gradient that `backward` accumulated in this leaf.
    pub fn grad(&self) -> Option<Tensor> {
        let grad = self.0.grad().map(Tensor);
        if grad.is_none() && self.requires_grad() && !self.retains_grad() && !self.is_leaf() {
            torch2rust_c10::torch_warn!(
                "The .grad attribute of a Tensor that is not a leaf Tensor is being accessed. Its .grad \
             attribute won't be populated during autograd.backward(). If you indeed want the .grad \
             field to be populated for a non-leaf Tensor, use .retain_grad() on the non-leaf Tensor. \
             If you access the non-leaf Tensor by mistake, make sure you access the leaf Tensor \
             instead. See github.com/pytorch/pytorch/pull/30531 for more information."
            );
        }
        grad
    }

    /// Replaces the gradient; `None` removes it.
    #[track_caller]
    pub fn set_grad(&self, grad: Option<&Tensor>) {
        self.try_set_grad(grad).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Tensor::set_grad`], but returns the error.
    pub fn try_set_grad(&self, grad: Option<&Tensor>) -> Result<()> {
        if let Some(grad) = grad {
            torch_check!(grad.is_same_size(self), "assigned grad has data of a different size");
            torch_check!(
                grad.device() == self.device() && grad.dtype() == self.dtype(),
                "assigned grad has data of a different type or on another device"
            );
            torch_check!(!grad.is_same(self), "can't assign Variable as its own grad");
        }
        match self.0.autograd_meta() {
            None if grad.is_none() => {}
            Some(meta) => meta.set_grad(grad.map(|grad| Arc::clone(&grad.0))),
            None => {
                let factory = torch2rust_c10::get_autograd_meta_factory()?;
                let meta = self.0.autograd_meta_or_init(|| factory.make());
                meta.set_grad(grad.map(|grad| Arc::clone(&grad.0)));
            }
        }
        Ok(())
    }

    /// Computes the gradient of this tensor with respect to the leaves of its graph and adds it to
    /// their [`Tensor::grad`].
    #[track_caller]
    pub fn backward(&self) {
        self.backward_opts(BackwardOpts::default());
    }

    /// Like [`Tensor::backward`], but returns the error.
    pub fn try_backward(&self) -> Result<()> {
        self.try_backward_opts(BackwardOpts::default())
    }

    #[track_caller]
    pub fn backward_opts(&self, opts: BackwardOpts) {
        self.try_backward_opts(opts).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Tensor::backward_opts`], but returns the error.
    pub fn try_backward_opts(&self, opts: BackwardOpts) -> Result<()> {
        get_variable_hooks()?.backward(self, opts)
    }

    /// `x.data`: the same memory without a history. Changes through it are not counted for `x`.
    #[track_caller]
    pub fn data(&self) -> Tensor {
        self.try_data().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::data`], but returns the error.
    pub fn try_data(&self) -> Result<Tensor> {
        if has_variable_hooks() {
            return get_variable_hooks()?.variable_data(self);
        }
        let version = torch2rust_c10::VariableVersion::new(0);
        Ok(Tensor(Arc::new(self.0.shallow_copy_and_detach(version))))
    }

    /// `x.data = data`: gives the variable other memory. Its history and version stay.
    #[track_caller]
    pub fn set_data(&self, data: &Tensor) {
        self.try_set_data(data).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Tensor::set_data`], but returns the error.
    pub fn try_set_data(&self, data: &Tensor) -> Result<()> {
        if has_variable_hooks() {
            return get_variable_hooks()?.set_data(self, data);
        }
        self.0.shallow_copy_from(&data.0)
    }

    /// How often the tensor was changed in place. Views share the number with their base.
    #[track_caller]
    pub fn version(&self) -> u32 {
        self.try_version().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::version`], but returns the error.
    pub fn try_version(&self) -> Result<u32> {
        self.0.current_version()
    }

    /// The node that computed the tensor, or `None` for a leaf.
    #[track_caller]
    pub fn grad_fn(&self) -> Option<NodeRef> {
        self.try_grad_fn().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::grad_fn`], but returns the error.
    pub fn try_grad_fn(&self) -> Result<Option<NodeRef>> {
        if has_variable_hooks() { get_variable_hooks()?.grad_fn(self) } else { Ok(None) }
    }

    pub fn is_leaf(&self) -> bool {
        get_variable_hooks().map_or(true, |hooks| hooks.is_leaf(self))
    }

    pub fn output_nr(&self) -> usize {
        get_variable_hooks().map_or(0, |hooks| hooks.output_nr(self))
    }

    /// Whether the tensor is a view that autograd follows.
    pub fn is_view(&self) -> bool {
        get_variable_hooks().is_ok_and(|hooks| hooks.is_view(self))
    }

    /// The tensor of which this one is a view.
    #[track_caller]
    pub fn base(&self) -> Tensor {
        self.try_base().unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::base`], but returns the error.
    pub fn try_base(&self) -> Result<Tensor> {
        get_variable_hooks()?.base(self)
    }

    /// Makes `backward` keep the gradient of this tensor although it is not a leaf.
    #[track_caller]
    pub fn retain_grad(&self) {
        self.try_retain_grad().unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Tensor::retain_grad`], but returns the error.
    pub fn try_retain_grad(&self) -> Result<()> {
        get_variable_hooks()?.retain_grad(self)?;
        observe(self.device())
    }

    pub fn retains_grad(&self) -> bool {
        get_variable_hooks().is_ok_and(|hooks| hooks.retains_grad(self))
    }

    /// Calls the hook with the gradient of this tensor whenever it is computed. Returns a number for
    /// [`Tensor::remove_hook`].
    #[track_caller]
    pub fn register_hook(&self, hook: TensorHook) -> usize {
        self.try_register_hook(hook).unwrap_or_else(|error| panic!("{error}"))
    }

    /// Like [`Tensor::register_hook`], but returns the error.
    pub fn try_register_hook(&self, hook: TensorHook) -> Result<usize> {
        let device = self.device();
        let hook: TensorHook = match device.device_type() {
            DeviceType::CPU => hook,
            _ => Arc::new(move |grad| {
                observe(grad.device())?;
                hook(grad)
            }),
        };
        let id = get_variable_hooks()?.register_hook(self, hook)?;
        observe(device)?;
        Ok(id)
    }

    #[track_caller]
    pub fn remove_hook(&self, id: usize) {
        self.try_remove_hook(id).unwrap_or_else(|error| panic!("{error}"));
    }

    /// Like [`Tensor::remove_hook`], but returns the error.
    pub fn try_remove_hook(&self, id: usize) -> Result<()> {
        get_variable_hooks()?.remove_hook(self, id)
    }
}

/// `TensorBase::suggest_memory_format` for a copy of the metadata.
pub fn suggest_memory_format(meta: &TensorMeta) -> MemoryFormat {
    [MemoryFormat::ChannelsLast, MemoryFormat::ChannelsLast3d]
        .into_iter()
        .find(|format| meta.is_strides_like(*format))
        .unwrap_or(MemoryFormat::Contiguous)
}

fn check_direct_access<T: Element>(meta: &TensorMeta) -> Result<()> {
    check_type::<T>(meta)?;
    torch_check!(!meta.is_conj(), "call resolve_conj() before accessing the data directly");
    torch_check!(!meta.is_neg(), "call resolve_neg() before accessing the data directly");
    if !meta.device().is_cpu() {
        return Err(torch_error!(
            Runtime,
            "the data of a tensor on {} cannot be accessed directly; copy it with .to(cpu) first",
            meta.device()
        ));
    }
    torch_check!(
        meta.is_contiguous(MemoryFormat::Contiguous),
        "the data of a tensor that is not contiguous cannot be accessed directly; call \
         .contiguous() first"
    );
    Ok(())
}

/// Shows what the tensor is, not its elements, so that it never waits for a device or a lock.
impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let meta = self.0.meta();
        f.debug_struct("Tensor")
            .field("sizes", &meta.sizes())
            .field("strides", &meta.strides())
            .field("dtype", &meta.dtype())
            .field("device", &format_args!("{}", meta.device()))
            .field("requires_grad", &self.requires_grad())
            .finish()
    }
}
