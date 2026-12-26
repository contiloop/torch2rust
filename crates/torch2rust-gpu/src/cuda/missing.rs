// SPDX-License-Identifier: BSD-3-Clause

//! What is left of the GPU in a build without the feature `cuda`. The module above asks
//! [`super::check_is_compiled`] first, so nothing here is ever reached.

use crate::stream::Gpu;
use torch2rust_c10::Result;

/// It has no value.
pub(super) enum CudaDevice {}

impl CudaDevice {
    pub fn set_limit(&self, _: usize) {
        match *self {}
    }
    pub fn gpu(&self) -> &Gpu {
        match *self {}
    }

    pub fn empty_cache(&self) {
        match *self {}
    }

    pub fn allocated_memory(&self) -> usize {
        match *self {}
    }

    pub fn max_allocated_memory(&self) -> usize {
        match *self {}
    }

    pub fn reset_max_allocated_memory(&self) {
        match *self {}
    }

    pub fn allocated_totals(&self) -> (usize, usize) {
        match *self {}
    }
    pub fn reset_totals(&self) {
        match *self {}
    }

    pub fn reserved_memory(&self) -> usize {
        match *self {}
    }
}

pub(super) fn check_driver() -> Result<usize> {
    super::check_is_compiled().map(|()| 0)
}

pub(super) fn start(_: usize) -> Result<CudaDevice> {
    unreachable!("there is no driver")
}

pub(super) fn name(_: usize) -> Result<String> {
    unreachable!("there is no driver")
}

pub(super) fn properties(_: usize) -> Result<super::DeviceProperties> {
    unreachable!("there is no driver")
}

pub(super) fn memory_info(_: usize) -> Result<(usize, usize)> {
    unreachable!("there is no driver")
}
