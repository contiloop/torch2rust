// SPDX-License-Identifier: BSD-3-Clause

//! `c10/core/impl`.

pub mod alloc_cpu;
#[path = "LocalDispatchKeySet.rs"]
pub mod local_dispatch_key_set;
#[path = "PyObjectSlot.rs"]
pub mod py_object_slot;
#[path = "SizesAndStrides.rs"]
pub mod sizes_and_strides;
