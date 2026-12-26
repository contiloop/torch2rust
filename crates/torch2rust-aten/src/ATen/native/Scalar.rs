// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/Scalar.cpp

//! The value of a tensor with one element.

use crate::operands::KernelOperands;
use crate::{Tensor, at_dispatch_stored_and_complex, ops};
use torch2rust_c10::{Access, Result, Scalar, ScalarType, torch_check};

pub fn item(self_: &Tensor) -> Result<Scalar> {
    let numel = self_.numel();
    torch_check!(numel == 1, "a Tensor with {numel} elements cannot be converted to Scalar");
    ops::_local_scalar_dense::call(self_)
}

/// The kernel of `_local_scalar_dense` for the CPU: reads the first element. Another backend waits
/// for the commands that write it, which copying the tensor to the CPU does as well
/// ([`local_scalar_dense_by_copy`]).
pub fn local_scalar_dense_cpu(self_: &Tensor) -> Result<Scalar> {
    let operands = KernelOperands::new([(self_, Access::Read)]);
    let meta = operands.meta(0);
    torch_check!(!meta.is_empty(), "_local_scalar_dense: Empty tensor not supported");
    let locked = operands.lock()?;
    let (storage, offset) = (meta.storage()?, meta.storage_offset() as usize);
    if meta.dtype() == ScalarType::Bool {
        // A byte that is no `bool` counts as true.
        return Ok(Scalar::Bool(locked.guard().slice::<u8>(storage, offset, 1)?[0] != 0));
    }
    at_dispatch_stored_and_complex!(meta.dtype(), "_local_scalar_dense_cpu", T => {
        Ok(locked.guard().slice::<T>(storage, offset, 1)?[0].into())
    })
}

/// `_local_scalar_dense` for a backend without a kernel of its own.
pub fn local_scalar_dense_by_copy(self_: &Tensor) -> Result<Scalar> {
    let device = torch2rust_c10::DeviceType::CPU.into();
    local_scalar_dense_cpu(&ops::to_device::call(self_, device, self_.dtype(), false, false, None)?)
}
