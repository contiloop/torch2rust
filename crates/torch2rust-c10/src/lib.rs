// SPDX-License-Identifier: BSD-3-Clause

//! Tensor storage, dtypes, devices, dispatch keys and errors.
//!
//! Everything else in torch2rust builds on this crate, which corresponds to `c10` in PyTorch. It
//! computes nothing and knows no backend.
//!
//! - [`TensorImpl`] is a tensor: a [`Storage`] and the sizes, strides and type with which to look
//!   at it.
//! - [`lock_storages`] is the only way to the memory of storages, and [`with_arguments`] keeps the shapes that
//!   an operator has checked until its kernel has finished.
//! - [`Allocator`] is what a backend implements to provide memory, and [`DataPtr`] is that memory.
//! - [`ScalarType`], [`Scalar`] and [`promote_types`] describe numbers.
//! - [`DispatchKey`] and [`DispatchKeySet`] say which kernel an operator calls.
//! - [`Error`] and the `torch_check` macros report failures. No function here panics because of what
//!   a user passed in.
//!
//! The modules follow the files of the original. The names that other crates need are also
//! available from the root.

pub mod core;
pub mod util;

pub use crate::core::impl_::{
    alloc_cpu, local_dispatch_key_set, py_object_slot, sizes_and_strides,
};
pub use crate::core::{
    alignment, allocator, arguments, autograd_state, contiguity, cpu_allocator,
    cpu_caching_allocator, default_dtype, device, device_type, dispatch_key, dispatch_key_set,
    generator_impl, grad_mode, inference_mode, layout, memory_format, scalar, scalar_type, storage,
    storage_impl, storage_lock, tensor_impl, tensor_options, wrap_dim_minimal,
};
pub use crate::util::{
    complex, dim_vector, exception, first_use, fork, sin_cos, strides, type_cast, warnings,
};

pub use alloc_cpu::{RawAllocator, SystemAllocator};
pub use allocator::{Allocator, DataPtr, Deallocator, get_allocator, set_allocator};
pub use arguments::{Arguments, HeldArguments, hold_arguments, with_arguments};
pub use autograd_state::AutogradState;
pub use complex::Complex;
pub use cpu_allocator::{get_cpu_allocator, get_default_cpu_allocator, set_cpu_allocator};
pub use default_dtype::{
    get_default_complex_dtype, get_default_dtype, set_default_dtype, try_set_default_dtype,
};
pub use device::{Device, DeviceIndex};
pub use device_type::DeviceType;
pub use dim_vector::DimVector;
pub use dispatch_key::{BackendComponent, DispatchKey};
pub use dispatch_key_set::DispatchKeySet;
pub use exception::{Error, ErrorKind, Result};
pub use first_use::{ensure_registered, register_on_first_use};
pub use generator_impl::{
    DEFAULT_RNG_SEED_VAL, GeneratorImpl, SharedGenerator, get_non_deterministic_random,
};
pub use grad_mode::{AutoFwGradMode, AutoGradMode, GradMode};
pub use half::{bf16, f16};
pub use inference_mode::InferenceMode;
pub use layout::Layout;
pub use memory_format::MemoryFormat;
pub use py_object_slot::PyObjectSlot;
pub use scalar::Scalar;
pub use scalar_type::{Element, ScalarType, can_cast, promote_types};
pub use storage::Storage;
pub use storage_impl::StorageImpl;
pub use storage_lock::{Access, SharedPtr, StorageGuard, lock_storages};
pub use tensor_impl::{
    AutogradMetaFactory, AutogradMetaInterface, TensorImpl, TensorMeta, VariableVersion,
    get_autograd_meta_factory, set_autograd_meta_factory,
};
pub use tensor_options::{TensorOptions, compute_dispatch_key};
pub use type_cast::convert;
pub use wrap_dim_minimal::maybe_wrap_dim;
