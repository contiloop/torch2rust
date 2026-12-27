// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/Sort.cu
//   partial aten/src/ATen/native/cuda/SortUtils.cuh (missing: warp merge sort)
//   replaced aten/src/ATen/native/cuda/TensorTopK.cu

//! Short unstable CUDA sorts use a bitonic network. For stable parallel
//! merge sort, each thread finds the partition of two
//! neighbouring runs immediately before its output, then takes the smaller
//! head. Equal keys, including two NaNs or signed zeros, favour the left run.

use super::elem::{Elem, is_nan, load};
use crate::command::{Command, Kernel, Target, buffer};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::{KernelOperands, Tensor, ops};
use torch2rust_c10::{Access, MemoryFormat, Result, ScalarType, torch_check};

/// The elements of a row that one group of threads sorts to keep its best `k`.
const TOPK_BLOCK: u32 = 256;
/// Above this, a sort of the whole row replaces the blocks, because each round keeps too many elements.
const TOPK_SMALL_MAX: i64 = 64;

#[cube]
fn precedes<E: Numeric>(a: E, b: E, #[comptime] descending: bool) -> bool {
    if descending {
        a > b || (is_nan::<E>(a) && !is_nan::<E>(b))
    } else {
        a < b || (!is_nan::<E>(a) && is_nan::<E>(b))
    }
}

#[cube]
fn better_opt<E: Numeric>(
    a_val: E,
    a_idx: i64,
    b_val: E,
    b_idx: i64,
    #[comptime] largest: bool,
) -> bool {
    if a_idx < 0i64 {
        false
    } else if b_idx < 0i64 {
        true
    } else {
        let a_nan = is_nan::<E>(a_val);
        let b_nan = is_nan::<E>(b_val);
        if largest {
            (a_nan && !b_nan)
                || (!a_nan && !b_nan && a_val > b_val)
                || (((a_nan && b_nan) || a_val == b_val) && a_idx < b_idx)
        } else {
            (!a_nan && b_nan)
                || (!a_nan && !b_nan && a_val < b_val)
                || (((a_nan && b_nan) || a_val == b_val) && a_idx < b_idx)
        }
    }
}

#[cube(launch_unchecked)]
fn block_topk<E: Numeric>(
    in_val: &[E],
    in_idx: &[i64],
    out_val: &mut [E],
    out_idx: &mut [i64],
    length: u32,
    blocks_per_row: u32,
    k: u32,
    #[comptime] largest: bool,
    #[comptime] has_indices: bool,
    #[define(E)] _elem: ElemType,
) {
    let mut s_val = Shared::<[E]>::new_slice(TOPK_BLOCK as usize);
    let mut s_idx = Shared::<[i64]>::new_slice(TOPK_BLOCK as usize);

    let tid = UNIT_POS_X;
    let block = CUBE_POS_X;
    let row = block / blocks_per_row;
    let block_in_row = block % blocks_per_row;
    let col = block_in_row * 256u32 + tid;

    if col < length {
        let pos = (row * length + col) as usize;
        s_val[tid as usize] = in_val[pos];
        if comptime!(has_indices) {
            s_idx[tid as usize] = in_idx[pos];
        } else {
            s_idx[tid as usize] = i64::cast_from(col);
        }
    } else {
        s_val[tid as usize] = E::from_int(0);
        s_idx[tid as usize] = -1i64;
    }
    sync_cube();

    let mut size = 2u32;
    while size <= 256u32 {
        let mut stride = size / 2u32;
        while stride > 0u32 {
            let partner = tid ^ stride;
            if partner > tid {
                let ascending = (tid & size) == 0u32;
                let a_val = s_val[tid as usize];
                let a_idx = s_idx[tid as usize];
                let b_val = s_val[partner as usize];
                let b_idx = s_idx[partner as usize];
                let a_better = better_opt::<E>(a_val, a_idx, b_val, b_idx, largest);
                let should_swap = if ascending { !a_better } else { a_better };
                if should_swap {
                    s_val[tid as usize] = b_val;
                    s_idx[tid as usize] = b_idx;
                    s_val[partner as usize] = a_val;
                    s_idx[partner as usize] = a_idx;
                }
            }
            sync_cube();
            stride /= 2u32;
        }
        size *= 2u32;
    }

    if tid < k {
        let out_pos = (block * k + tid) as usize;
        out_val[out_pos] = s_val[tid as usize];
        out_idx[out_pos] = s_idx[tid as usize];
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct BlockTopK(Elem, bool, bool);

impl Kernel for BlockTopK {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(block_topk::BlockTopk::new(
            target.settings([TOPK_BLOCK, 1, 1]),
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
            self.2,
            self.0.ty(),
        ))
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

// SortUtils.cuh compares even the equal keys in a fixed 32-slot network.
// One lane owns each pair during a compare-exchange. Every lane reaches
// every barrier, including the padding lanes of a short row.
#[cube(launch_unchecked)]
fn small_sort<E: Numeric>(
    keys: &[E],
    values: &mut [E],
    indices: &mut [i64],
    length: u32,
    #[comptime] descending: bool,
    #[comptime] boolean: bool,
    #[define(E)] _elem: ElemType,
) {
    let lane = UNIT_POS_X;
    let base = CUBE_POS_X * length;
    let mut data = Shared::<[E]>::new_slice(32usize);
    let mut places = Shared::<[u32]>::new_slice(32usize);
    places[lane as usize] = lane;
    if lane < length {
        data[lane as usize] = load::<E, E>(keys, base + lane, boolean);
    } else {
        data[lane as usize] = E::from_int(0);
    }
    sync_cube();
    let mut size = 2u32;
    while size <= 32u32 {
        let mut stride = size / 2u32;
        while stride > 0u32 {
            let partner = lane ^ stride;
            if lane < partner {
                let a = data[lane as usize];
                let b = data[partner as usize];
                let i = places[lane as usize];
                let j = places[partner as usize];
                let before = (i < length && precedes::<E>(a, b, descending)) || j >= length;
                let reverse = (lane & size) != 0u32;
                if before == reverse {
                    data[lane as usize] = b;
                    data[partner as usize] = a;
                    places[lane as usize] = j;
                    places[partner as usize] = i;
                }
            }
            sync_cube();
            stride /= 2u32;
        }
        size *= 2u32;
    }
    if lane < length {
        values[(base + lane) as usize] = data[lane as usize];
        indices[(base + lane) as usize] = i64::cast_from(places[lane as usize]);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SmallSort(Elem, bool);

impl Kernel for SmallSort {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(small_sort::SmallSort::new(
            target.settings([32, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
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
    stable: bool,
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
    if x.is_cuda() && !stable && (2..=32).contains(&length) {
        let operands = KernelOperands::new([
            (&keys, Access::Read),
            (&next, Access::Write),
            (&order, Access::Write),
        ]);
        {
            let locked = operands.lock()?;
            let memory = |i: usize| locked.guard().data_ptr(operands.meta(i).storage()?);
            let kernel = SmallSort(kernel.0, descending);
            let command = Command::new(&kernel, [count / length, 1, 1])
                .read(memory(0)?, 0, count)
                .write(memory(1)?, 0, count)
                .write(memory(2)?, 0, count)
                .u32(length);
            queue(x.device())?.push(command)?;
        }
        let result = ops::transpose::call(&next, dim, -1)?;
        let places = ops::transpose::call(&order, dim, -1)?;
        ops::copy_::call(values, &result, false)?;
        ops::copy_::call(indices, &places, false)?;
        return Ok(());
    }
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

pub(crate) fn topk(
    x: &Tensor,
    k: i64,
    dim: i64,
    largest: bool,
    values: &Tensor,
    indices: &Tensor,
) -> Result<()> {
    // A short row would occupy a whole group, and takes the sort only a few passes.
    if k > TOPK_SMALL_MAX || x.try_size(dim)? <= i64::from(TOPK_BLOCK) / 2 {
        return sort(x, dim, largest, true, values, indices);
    }
    let elem = Elem::computed(x.dtype(), "topk")?;
    torch_check!(x.numel() <= i32::MAX as i64, "topk too large for GPU indexing");
    let keys = ops::transpose::call(x, dim, -1)?;
    let keys = if keys.is_neg() {
        ops::clone::call(&keys, Some(MemoryFormat::Contiguous))?
    } else {
        keys.try_contiguous()?
    };
    let mut out_shape = keys.sizes();
    let mut length = keys.try_size(-1)? as u32;
    let rows = (keys.numel() as u32) / length;
    let k_u32 = k as u32;
    let mut cur_val = keys;
    let mut cur_idx =
        ops::empty::call(&[1], Some(ScalarType::Long), None, Some(x.device()), None, None)?;
    let mut has_indices = false;
    loop {
        let blocks_per_row = length.div_ceil(TOPK_BLOCK);
        let total_blocks = rows * blocks_per_row;
        let out_count = total_blocks * k_u32;
        let next_val = ops::empty::call(
            &[i64::from(out_count)],
            Some(x.dtype()),
            None,
            Some(x.device()),
            None,
            None,
        )?;
        let next_idx = ops::empty::call(
            &[i64::from(out_count)],
            Some(ScalarType::Long),
            None,
            Some(x.device()),
            None,
            None,
        )?;
        let kernel = BlockTopK(elem, largest, has_indices);
        let in_count = rows * length;
        let idx_count = if has_indices { in_count } else { 1 };
        let operands = KernelOperands::new([
            (&cur_val, Access::Read),
            (&cur_idx, Access::Read),
            (&next_val, Access::Write),
            (&next_idx, Access::Write),
        ]);
        let locked = operands.lock()?;
        let memory = |i: usize| locked.guard().data_ptr(operands.meta(i).storage()?);
        let in_offset = operands.meta(0).storage_offset() as usize * operands.meta(0).itemsize();
        let command = Command::new(&kernel, [total_blocks, 1, 1])
            .read(memory(0)?, in_offset, in_count)
            .read(memory(1)?, 0, idx_count)
            .write(memory(2)?, 0, out_count)
            .write(memory(3)?, 0, out_count)
            .u32(length)
            .u32(blocks_per_row)
            .u32(k_u32);
        queue(x.device())?.push(command)?;
        drop(locked);
        drop(operands);
        cur_val = next_val;
        cur_idx = next_idx;
        has_indices = true;
        if blocks_per_row == 1 {
            break;
        }
        length = blocks_per_row * k_u32;
    }
    *out_shape.last_mut().unwrap() = k;
    let cur_val = ops::reshape::call(&cur_val, &out_shape)?;
    let cur_idx = ops::reshape::call(&cur_idx, &out_shape)?;
    for (src, dst) in [(&cur_val, values), (&cur_idx, indices)] {
        ops::copy_::call(dst, &ops::transpose::call(src, dim, -1)?, false)?;
    }
    Ok(())
}
