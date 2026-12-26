// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/detail/AcceleratorHooksInterface.h
//   replaced aten/src/ATen/detail/MPSHooksInterface.h
//   replaced aten/src/ATen/detail/MPSHooksInterface.cpp
//   replaced aten/src/ATen/detail/CUDAHooksInterface.h
//   replaced aten/src/ATen/detail/CUDAHooksInterface.cpp
//   replaced c10/core/impl/DeviceGuardImplInterface.h
//   replaced c10/core/impl/DeviceGuardImplInterface.cpp
//   replaced aten/src/ATen/native/DispatchStub.h
//   replaced aten/src/ATen/native/DispatchStub.cpp

//! What a kind of device provides, and the start of the program.
//!
//! A backend crate has one function that registers it:
//!
//! ```ignore
//! pub fn register() {
//!     static ONCE: Once = Once::new();
//!     ONCE.call_once(|| {
//!         set_allocator(DeviceType::MPS, &ALLOCATOR, 0); // from torch2rust-c10
//!         register_backend(&MpsBackend, || GpuKernels { /* … */ }.register(DispatchKey::MPS));
//!     });
//! }
//! ```
//!
//! The kernels are registered when the first operator is called, so `register` costs almost
//! nothing. It must run before that first call. The crate `torch2rust` calls the functions of all
//! backends by itself, with [`torch2rust_c10::register_on_first_use`].
//!
//! # Kernels
//!
//! The structures in [`crate::kernels`] have a field for every operator of which a backend provides
//! the computation. There are three kinds:
//!
//! - Structured operators (`ops::*::Impl`). The shape function in this crate has checked the
//!   arguments and created the outputs. Elementwise ones get a [`TensorIterator`].
//! - Operators for which this crate has a function that takes the kernel as its last argument, such
//!   as [`crate::native::unary_ops::abs_out`]. They do everything that does not depend on the
//!   device, and the field is a closure: `abs_out: |a, out| abs_out(a, out, abs_kernel)`. Reductions
//!   have these as well, because their iterator depends on the dimensions. This replaces the
//!   `DispatchStub` of the original.
//! - Operators that only handle metadata. The field is the function of this crate itself, as in
//!   `view: tensor_shape::view`.
//!
//! [`crate::native`] says for each function what its kernel gets. How the meta device fills its
//! structure ([`crate::native::registration`]) shows which function belongs to which field.
//!
//! A kernel writes to its outputs and calls no other operator. It reaches the memory through
//! [`TensorIterator::lock`] or [`crate::KernelOperands`], which hold the locks of the storages. A GPU
//! backend takes the buffers from [`torch2rust_c10::StorageGuard::data_ptr`] of that lock, and may
//! let go of it once the command is encoded, as long as commands run in that order.
//!
//! Memory that was never written can hold any byte, so read a `bool` as a `u8` that is not zero.
//!
//! # Example
//!
//! An elementwise operator, a reduction and another structured operator, each in one type and with
//! one thread:
//!
//! ```
//! use torch2rust_aten::kernels::CpuKernels;
//! use torch2rust_aten::native::{reduce_ops, tensor_factories, tensor_shape};
//! use torch2rust_aten::{
//!     Backend, Generator, KernelOperands, Tensor, TensorIterator, at_dispatch_floating_types, context,
//!     register_backend,
//! };
//! use torch2rust_c10::type_cast::Cast;
//! use torch2rust_c10::{Access, Device, DeviceType, Result, Scalar};
//!
//! // The operands are the output and the two inputs, all of the common type.
//! fn add_kernel(iter: &mut TensorIterator, alpha: Scalar) -> Result<()> {
//!     at_dispatch_floating_types!(iter.common_dtype(), "add_kernel", T => {
//!         let alpha = T::from_scalar(alpha);
//!         let locked = iter.lock()?;
//!         locked.serial_for_each(0..locked.numel(), |ptrs, strides, size0, size1| {
//!             for (i, j) in (0..size1).flat_map(|j| (0..size0).map(move |i| (i, j))) {
//!                 let offset = |arg: usize| (i * strides[arg] + j * strides[3 + arg]) as isize;
//!                 let at = |arg: usize| ptrs[arg].wrapping_byte_offset(offset(arg)).cast::<T>();
//!                 // SAFETY: the operands are locked, and the loops stay inside them.
//!                 unsafe { at(0).write(at(1).read() + alpha * at(2).read()) };
//!             }
//!         });
//!         Ok(())
//!     })
//! }
//!
//! // Each call of the closure gets the loops over the elements that belong to one output.
//! fn sum_kernel(iter: &mut TensorIterator) -> Result<()> {
//!     at_dispatch_floating_types!(iter.dtype(1), "sum_kernel", T => {
//!         let locked = iter.lock()?;
//!         locked.foreach_reduced_elt(|nest| {
//!             let mut sum = T::from_scalar(Scalar::Long(0));
//!             nest.serial_for_each(0..nest.numel(), |ptrs, strides, size0, size1| {
//!                 for (i, j) in (0..size1).flat_map(|j| (0..size0).map(move |i| (i, j))) {
//!                     let offset = (i * strides[1] + j * strides[3]) as isize;
//!                     // SAFETY: as above.
//!                     sum += unsafe { ptrs[1].wrapping_byte_offset(offset).cast::<T>().read() };
//!                 }
//!             });
//!             // SAFETY: as above.
//!             unsafe { nest.data_ptr(0).get().cast::<T>().write(sum) };
//!             Ok(())
//!         })
//!     })
//! }
//!
//! // The shape function has checked the sizes and types. Strides are in elements here.
//! fn mm_kernel(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
//!     let operands = [(out, Access::Write), (a, Access::Read), (b, Access::Read)];
//!     let operands = KernelOperands::new(operands);
//!     let locked = operands.lock()?;
//!     let (rows, inner, columns) = (a.try_size(0)?, a.try_size(1)?, b.try_size(1)?);
//!     at_dispatch_floating_types!(operands.meta(0).dtype(), "mm_kernel", T => {
//!         let at = |arg: usize, row: i64, column: i64| {
//!             let strides = locked.meta(arg).strides();
//!             let offset = row * strides[0] + column * strides[1];
//!             locked.ptr(arg).get().cast::<T>().wrapping_offset(offset as isize)
//!         };
//!         for (i, j) in (0..rows).flat_map(|i| (0..columns).map(move |j| (i, j))) {
//!             // SAFETY: as above.
//!             let term = |k: i64| unsafe { at(1, i, k).read() * at(2, k, j).read() };
//!             // SAFETY: as above.
//!             unsafe { at(0, i, j).write((0..inner).map(term).sum()) };
//!         }
//!         Ok(())
//!     })
//! }
//!
//! struct Cpu;
//!
//! impl Backend for Cpu {
//!     fn device_type(&self) -> DeviceType {
//!         DeviceType::CPU
//!     }
//!     fn device_count(&self) -> usize {
//!         1
//!     }
//!     fn current_device(&self) -> Device {
//!         DeviceType::CPU.into()
//!     }
//!     fn copy(&self, _iterator: &mut TensorIterator, _non_blocking: bool) -> Result<()> {
//!         todo!("needed by to, clone, contiguous and operands of different types")
//!     }
//!     fn synchronize(&self, _device: Device) -> Result<()> {
//!         Ok(())
//!     }
//!     fn default_generator(&self, device: Device) -> Result<Generator> {
//!         context::default_generator(device) // the generator of the CPU is in this crate
//!     }
//!     fn new_generator(&self, device: Device) -> Result<Generator> {
//!         context::make_generator(device)
//!     }
//! }
//!
//! register_backend(&Cpu, || {
//!     CpuKernels {
//!         add_out: |iter, _self, _other, alpha, _out| add_kernel(iter, alpha),
//!         as_strided: tensor_shape::as_strided,
//!         empty: tensor_factories::empty,
//!         empty_strided: tensor_factories::empty_strided,
//!         mm_out: mm_kernel,
//!         sum_intlist_out: |self_, dim, keepdim, _dtype, out| {
//!             reduce_ops::sum_out(self_, dim, keepdim, out, sum_kernel)
//!         },
//!         // The operators that are still missing return an error.
//!         ..CpuKernels::incomplete()
//!     }
//!     .register();
//! });
//!
//! let x = Tensor::from_slice(&[1f32, 2.0, 3.0, 4.0], [2, 2]);
//! assert_eq!((&x + &x.t()).to_vec::<f32>(), [2.0, 5.0, 5.0, 8.0]);
//! assert_eq!(x.sum_dim_intlist(0).to_vec::<f32>(), [4.0, 6.0]);
//! assert_eq!(x.mm(&x).to_vec::<f32>(), [7.0, 10.0, 15.0, 22.0]);
//! ```
//!
//! The tests have a complete backend with plain loops (`crates/torch2rust-parity/src/reference.rs`)
//! and one whose memory the CPU cannot reach (`tests/devices.rs`).

use crate::{Generator, TensorIterator};
use parking_lot::{Mutex, RwLock};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use torch2rust_c10::{
    Device, DeviceType, Result, ensure_registered, torch_check, torch_check_not_implemented,
    torch_error,
};

/// A kind of device: everything besides its kernels and its allocator.
pub trait Backend: Send + Sync {
    fn device_type(&self) -> DeviceType;

    /// How many devices of the kind there are. A backend that is compiled in but has no device
    /// returns 0.
    fn device_count(&self) -> usize;

    /// Fails if there is no device, and says why. [`get_backend`] asks this for every call that needs one.
    fn check_device(&self) -> Result<()> {
        torch_check_not_implemented!(
            self.device_count() > 0,
            "this machine has no device '{}'",
            self.device_type()
        );
        Ok(())
    }

    /// The device that `mps` or `cuda` without a number stands for. It has a number, except on the
    /// CPU.
    fn current_device(&self) -> Device;

    /// A storage keeps the allocator for its own device even when the current device changes.
    fn allocator(&self, device: Device) -> Result<&'static dyn torch2rust_c10::Allocator> {
        torch2rust_c10::get_allocator(device.device_type())
    }

    /// Copies the elements of the input of the iterator to its output and converts their type. One of
    /// the two is on this kind of device; the other may be on the CPU. The shapes are equal, and both
    /// have at least one element.
    ///
    /// This is where the CPU waits for a GPU: when the copy ends on the CPU and is not
    /// `non_blocking`, the values are there when the function returns. A backend that delays an error
    /// of an earlier command reports it here and in [`Backend::synchronize`].
    fn copy(&self, iterator: &mut TensorIterator, non_blocking: bool) -> Result<()>;

    /// Waits for all commands of the device.
    fn synchronize(&self, device: Device) -> Result<()>;

    /// The generator that is used when a call names none.
    fn default_generator(&self, device: Device) -> Result<Generator>;

    /// A new generator with [`torch2rust_c10::DEFAULT_RNG_SEED_VAL`] as its seed.
    fn new_generator(&self, device: Device) -> Result<Generator>;

    /// Whether elementwise kernels convert between the types of their operands themselves. If not,
    /// a [`TensorIterator`] gives them operands of the common type and converts the results.
    fn kernels_cast(&self) -> bool {
        false
    }

    /// The operators until [`Backend::end_composite`] are parts of one that has a name in the original,
    /// such as `cross_entropy_loss`. A backend may use one kernel for it, which also writes the results
    /// in between that autograd keeps.
    fn begin_composite(&self) -> Result<()> {
        Ok(())
    }

    fn end_composite(&self) {}

    /// Called when a function of the user gets to see a tensor in the middle of a computation: when a
    /// hook is registered or `retain_grad` is called, and before a hook runs. A backend that leaves out
    /// intermediate results which nobody can see must not leave out this one.
    fn observe(&self) -> Result<()> {
        Ok(())
    }
}

struct Registry {
    backends: Vec<&'static dyn Backend>,
    /// The functions that register kernels and have not run yet.
    pending: Vec<fn()>,
}

static REGISTRY: RwLock<Registry> =
    RwLock::new(Registry { backends: Vec::new(), pending: Vec::new() });

/// Adds a backend. `register_kernels` runs when the first operator is called, or at once if that
/// has happened, in which case it can only add kernels for operators that were not called yet. It
/// must do nothing but register, because an operator that it calls would wait for it.
pub fn register_backend(backend: &'static dyn Backend, register_kernels: fn()) {
    {
        let mut registry = REGISTRY.write();
        registry.backends.retain(|other| other.device_type() != backend.device_type());
        registry.backends.push(backend);
    }
    self::register_kernels(register_kernels);
}

/// Adds kernels that belong to no backend, such as those of autograd. The function runs at the same
/// time as that of [`register_backend`].
pub fn register_kernels(register_kernels: fn()) {
    REGISTRY.write().pending.push(register_kernels);
    if STARTED.load(Ordering::Acquire) {
        run_pending();
    }
}

static REGISTERED: OnceLock<()> = OnceLock::new();
/// Set before the list of pending functions is read, so that a backend that comes at the same time is
/// either in the list or sees this.
static STARTED: AtomicBool = AtomicBool::new(false);

/// Registers the kernels of this crate and of every backend. The dispatcher calls it before it
/// computes the first table.
pub(crate) fn ensure_kernels() {
    REGISTERED.get_or_init(|| {
        ensure_registered();
        crate::native::registration::register();
        STARTED.store(true, Ordering::Release);
        run_pending();
    });
}

fn run_pending() {
    // Two threads must not both leave with a part of the list while kernels are still missing.
    static RUNNING: Mutex<()> = Mutex::new(());
    let _alone = RUNNING.lock();
    let pending = std::mem::take(&mut REGISTRY.write().pending);
    for register_kernels in pending {
        register_kernels();
    }
}

/// The backends that were registered.
pub fn backends() -> Vec<&'static dyn Backend> {
    ensure_registered();
    REGISTRY.read().backends.clone()
}

/// The backend of a kind of device. Fails with `NotImplemented` when there is none, and with the error of
/// [`Backend::check_device`] when it has no device.
pub fn get_backend(device_type: DeviceType) -> Result<&'static dyn Backend> {
    ensure_registered();
    let find = |b: &&&'static dyn Backend| b.device_type() == device_type;
    let backend = REGISTRY.read().backends.iter().find(find).copied();
    let backend = backend.ok_or_else(|| {
        torch_error!(NotImplemented, "torch2rust has no backend for the device '{device_type}'")
    })?;
    backend.check_device()?;
    Ok(backend)
}

/// The device with its number, as `cuda` stands for the current one (`ensure_has_index`). Fails when
/// the device does not exist.
pub fn ensure_has_index(device: Device) -> Result<Device> {
    if device.is_cpu() || device.is_meta() {
        return Ok(Device::from(device.device_type()));
    }
    let backend = get_backend(device.device_type())?;
    if !device.has_index() {
        return Ok(backend.current_device());
    }
    torch_check!(
        usize::try_from(device.index()).is_ok_and(|index| index < backend.device_count()),
        "Device index must be between 0 and {} inclusive, but got {device}",
        backend.device_count() - 1
    );
    Ok(device)
}

/// See [`Backend::begin_composite`]. The operator ends when this is dropped.
pub struct Composite(&'static dyn Backend);

impl Drop for Composite {
    fn drop(&mut self) {
        self.0.end_composite();
    }
}

/// Says that the operators from now on are parts of one operator. The CPU does not need to know.
pub(crate) fn composite(device: Device) -> Result<Option<Composite>> {
    if device.is_cpu() || device.is_meta() {
        return Ok(None);
    }
    let backend = get_backend(device.device_type())?;
    backend.begin_composite()?;
    Ok(Some(Composite(backend)))
}

/// See [`Backend::observe`]. The CPU has nothing to do, because it computes every result at once.
pub fn observe(device: Device) -> Result<()> {
    if device.is_cpu() || device.is_meta() {
        return Ok(());
    }
    get_backend(device.device_type())?.observe()
}

/// Waits until the device has run every command that was sent to it. The CPU runs each at once.
pub fn synchronize(device: Device) -> Result<()> {
    if device.is_cpu() || device.is_meta() {
        return Ok(());
    }
    get_backend(device.device_type())?.synchronize(ensure_has_index(device)?)
}
