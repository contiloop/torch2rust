// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/Sort.cu
//   replaced aten/src/ATen/native/cuda/TensorTopK.cu

//! Stable parallel merge sort. Each thread finds the partition of two
//! neighbouring runs immediately before its output, then takes the smaller
//! head. Equal keys, including two NaNs or signed zeros, favour the left run.

use super::elem::{Elem, is_nan, load};
use crate::command::{Command, Kernel, Target, buffer};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, MemoryFormat, Result, ScalarType, torch_check};

#[cube]
fn precedes<E: Numeric>(a: E, b: E, #[comptime] descending: bool) -> bool {
    if descending {
        a > b || (is_nan::<E>(a) && !is_nan::<E>(b))
    } else {
        a < b || (!is_nan::<E>(a) && is_nan::<E>(b))
    }
}

#[cube(launch_unchecked)]
fn merge<E: Numeric>(
    keys: &[E],
    order: &[i64],
    values: &mut [E],
    indices: &mut [i64],
    count: u32,
    length: u32,
    width: u32,
    #[comptime] descending: bool,
    #[comptime] boolean: bool,
    #[define(E)] _elem: ElemType,
) {
    let pos = ABSOLUTE_POS_X;
    if pos < count {
        let col = pos % length;
        let rank = col % (2 * width);
        let base = pos - rank;
        let remaining = length - (col - rank);
        let left = select(remaining < width, remaining, width);
        let rest = remaining - left;
        let right = select(rest < width, rest, width);
        let mut lo = select(rank > right, rank - right, 0u32);
        let mut hi = select(rank < left, rank, left);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let a = load::<E, E>(keys, base + mid, boolean);
            let b = load::<E, E>(keys, base + left + (rank - mid - 1), boolean);
            if precedes::<E>(b, a, descending) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let j = rank - lo;
        let mut source = base + lo;
        if lo == left {
            source = base + left + j;
        } else if j < right {
            let a = load::<E, E>(keys, source, boolean);
            let b = load::<E, E>(keys, base + left + j, boolean);
            if precedes::<E>(b, a, descending) {
                source = base + left + j;
            }
        }
        values[pos as usize] = keys[source as usize];
        if width == 1 {
            indices[pos as usize] = i64::cast_from(source % length);
        } else {
            indices[pos as usize] = order[source as usize];
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Merge(Elem, bool);

impl Kernel for Merge {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(merge::Merge::new(
            target.settings([256, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            buffer(),
            (),
            (),
            (),
            self.1,
            self.0 == Elem::Bool,
            self.0.ty(),
        ))
    }
}

pub(crate) fn sort(
    x: &Tensor,
    dim: i64,
    descending: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    let kernel = Merge(Elem::computed(x.dtype(), "sort")?, descending);
    torch_check!(x.numel() <= i32::MAX as i64, "sort too large for GPU indexing");
    let length = x.try_size(dim)? as u32;
    let count = x.numel() as u32;
    let k = values.try_size(dim)?;
    // Two private buffers keep the reads and writes of every pass disjoint,
    // including when the caller supplies the input itself as the output.
    let mut keys =
        ops::clone::call(&ops::transpose::call(x, dim, -1)?, Some(MemoryFormat::Contiguous))?;
    let mut order = ops::empty_like::call(&keys, Some(ScalarType::Long), None, None, None, None)?;
    let mut next = ops::empty_like::call(&keys, None, None, None, None, None)?;
    let mut permutation = ops::empty_like::call(&order, None, None, None, None, None)?;
    let mut width = 1;
    while width < length || width == 1 {
        let operands = KernelOperands::new([
            (&keys, Access::Read),
            (&order, Access::Read),
            (&next, Access::Write),
            (&permutation, Access::Write),
        ]);
        let locked = operands.lock()?;
        let memory = |i: usize| locked.guard().data_ptr(operands.meta(i).storage()?);
        let command = Command::new(&kernel, [count.div_ceil(256), 1, 1])
            .read(memory(0)?, 0, count)
            .read(memory(1)?, 0, count)
            .write(memory(2)?, 0, count)
            .write(memory(3)?, 0, count)
            .u32(count)
            .u32(length)
            .u32(width);
        queue(x.device())?.push(command)?;
        drop(locked);
        drop(operands);
        std::mem::swap(&mut keys, &mut next);
        std::mem::swap(&mut order, &mut permutation);
        width *= 2;
    }
    for (src, dst) in [(&keys, values), (&order, indices)] {
        ops::copy_::call(
            dst,
            &ops::transpose::call(&ops::narrow::call(src, -1, 0, k)?, dim, -1)?,
            false,
        )?;
    }
    Ok(())
}
