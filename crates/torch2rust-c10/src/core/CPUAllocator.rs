// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/CPUAllocator.h (missing: ProfiledCPUMemoryReporter, GetDefaultMobileCPUAllocator, SetCPUCachingAllocator, GetCPUCachingAllocator)
//   partial c10/core/CPUAllocator.cpp (missing: ProfiledCPUMemoryReporter, DefaultMobileCPUAllocator)

//! The allocator of CPU tensors.
//!
//! The default allocator of the original asks the system for every tensor. Here it is
//! [`CPUCachingAllocator`], because a large block from the system costs a page fault per page.

use crate::cpu_caching_allocator::{CPUCachingAllocator, DEFAULT_MAX_CACHED_BYTES};
use crate::{Allocator, DeviceType, SystemAllocator, get_allocator, set_allocator};

static DEFAULT_CPU_ALLOCATOR: CPUCachingAllocator<SystemAllocator> =
    CPUCachingAllocator::new(SystemAllocator, DEFAULT_MAX_CACHED_BYTES);

/// The allocator that the CPU has unless another one is set.
pub fn get_default_cpu_allocator() -> &'static CPUCachingAllocator<SystemAllocator> {
    &DEFAULT_CPU_ALLOCATOR
}

pub fn get_cpu_allocator() -> &'static dyn Allocator {
    // The CPU always has an allocator, so the fallback is never used.
    get_allocator(DeviceType::CPU).unwrap_or(&DEFAULT_CPU_ALLOCATOR)
}

pub fn set_cpu_allocator(allocator: &'static dyn Allocator, priority: u8) {
    set_allocator(DeviceType::CPU, allocator, priority);
}
