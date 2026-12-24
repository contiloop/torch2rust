// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/ReduceAllOpsKernel.cpp (missing: aminmax_allreduce_kernel, half precision)

//! The largest and the smallest of all elements.

use super::loops::Stored;
use super::reduce::{Fold, reduce_all};
use super::reduce_ops_kernel::{WithExtreme, with_extreme};
use torch2rust_aten::{KernelOperands, Tensor};
use torch2rust_c10::{Access, Result, SharedPtr};

struct All {
    out: SharedPtr,
    from: SharedPtr,
    len: usize,
}

impl WithExtreme for All {
    type Output = ();

    fn run<T: Stored>(self, identity: T, fold: impl Fold<T>) {
        // SAFETY: the operands are locked. The input is contiguous and has `len` elements of this
        // type, at least one, and the output is one number.
        unsafe {
            let result = reduce_all(self.from, self.len, identity, fold);
            self.out.get().cast::<T>().write(result);
        }
    }
}

fn all_kernel(input: &Tensor, out: &Tensor, is_max: bool, name: &str) -> Result<()> {
    let operands = KernelOperands::new([(out, Access::Write), (input, Access::Read)]);
    let locked = operands.lock()?;
    let len = operands.meta(1).numel() as usize;
    let all = All { out: locked.ptr(0), from: locked.ptr(1), len };
    with_extreme(operands.meta(1).dtype(), is_max, name, all)
}

pub fn max_all_kernel_impl(input: &Tensor, out: &Tensor) -> Result<()> {
    all_kernel(input, out, true, "max_all")
}

pub fn min_all_kernel_impl(input: &Tensor, out: &Tensor) -> Result<()> {
    all_kernel(input, out, false, "min_all")
}
