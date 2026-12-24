// SPDX-License-Identifier: BSD-3-Clause

//! The kernels, and which operator uses which.

#[path = "BinaryOps.rs"]
mod binary_ops;
#[path = "Copy.rs"]
pub(crate) mod copy;
mod elem;
#[path = "Loops.rs"]
mod loops;

use torch2rust_aten::kernels::GpuKernels;
use torch2rust_aten::native::{fill, resize, tensor_factories, tensor_shape};

pub(crate) fn kernels() -> GpuKernels {
    GpuKernels {
        _local_scalar_dense: copy::local_scalar_dense,
        _reshape_alias: tensor_shape::_reshape_alias,
        add_out: |iter, _, _, alpha, _| binary_ops::add_kernel(iter, alpha),
        as_strided: tensor_shape::as_strided,
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        fill_: fill::fill_,
        resize_: resize::resize_,
        view: tensor_shape::view,
        ..GpuKernels::incomplete()
    }
}
