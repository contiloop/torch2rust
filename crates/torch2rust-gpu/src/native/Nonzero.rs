// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cuda/Nonzero.cu (missing: nonzero_static)

//! The places of the elements that are not zero.
//!
//! Every group of threads looks at [`UNITS`] elements and counts what it finds. A second kernel adds
//! the counts up, so that each group knows where its results start. The CPU has to wait for the total,
//! because it is the size of the output. Then the groups look again and write.

use super::dims::{Dims, Walk, offset_of};
use super::elem::{Elem, load};
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::stream::queue;
use cubecl::prelude::*;
use std::cell::RefCell;
use torch2rust_aten::native::tensor_advanced_indexing;
use torch2rust_aten::{KernelOperands, Tensor};
use torch2rust_c10::{Access, DataPtr, Result, torch_check, torch_internal_assert};

/// A group adds its flags up in two steps of this width.
const FAN: u32 = 32;

/// Finds how many elements before that of this thread are not zero in the group, or in the whole
/// group for thread 0 at the end. Returns the flag of the element and the number before it.
#[cube]
fn count_before(is_found: bool, totals: &mut Shared<[u32]>, before: &mut Shared<[u32]>) -> u32 {
    before[UNIT_POS as usize] = select(is_found, 1u32, 0u32);
    sync_cube();
    if UNIT_POS < FAN {
        let mut sum = 0u32;
        for i in 0..FAN {
            let place = (UNIT_POS * FAN + i) as usize;
            let flag = before[place];
            before[place] = sum;
            sum += flag;
        }
        totals[UNIT_POS as usize] = sum;
    }
    sync_cube();
    if UNIT_POS == 0 {
        let mut sum = 0u32;
        for i in 0..FAN {
            let total = totals[i as usize];
            totals[i as usize] = sum;
            sum += total;
        }
        totals[FAN as usize] = sum;
    }
    sync_cube();
    totals[(UNIT_POS / FAN) as usize] + before[UNIT_POS as usize]
}

#[cube(launch_unchecked)]
fn count_nonzero<E: Numeric>(
    input: &[E],
    counts: &mut [u32],
    count: u32,
    sizes: Sequence<u32>,
    strides: Sequence<u32>,
    #[define(E)] _e: ElemType,
) {
    let mut totals = Shared::<[u32]>::new_slice((FAN + 1) as usize);
    let mut before = Shared::<[u32]>::new_slice(UNITS as usize);
    let position = ABSOLUTE_POS_X;
    let mut is_found = false;
    if position < count {
        is_found = load::<E, u32>(input, offset_of(position, &sizes, &strides), true) != 0u32;
    }
    count_before(is_found, &mut totals, &mut before);
    if UNIT_POS == 0 {
        counts[CUBE_POS_X as usize] = totals[FAN as usize];
    }
}

/// Replaces every count by the sum of those before it, and puts the total behind them.
#[cube(launch_unchecked)]
fn add_counts(counts: &mut [u32], groups: u32) {
    let mut sum = 0u32;
    for i in 0..groups {
        let count = counts[i as usize];
        counts[i as usize] = sum;
        sum += count;
    }
    counts[groups as usize] = sum;
}

#[cube(launch_unchecked)]
fn write_nonzero<E: Numeric>(
    input: &[E],
    starts: &[u32],
    out: &mut [i64],
    count: u32,
    row_stride: u32,
    column_stride: u32,
    sizes: Sequence<u32>,
    strides: Sequence<u32>,
    #[define(E)] _e: ElemType,
) {
    let mut totals = Shared::<[u32]>::new_slice((FAN + 1) as usize);
    let mut before = Shared::<[u32]>::new_slice(UNITS as usize);
    let position = ABSOLUTE_POS_X;
    let mut is_found = false;
    if position < count {
        is_found = load::<E, u32>(input, offset_of(position, &sizes, &strides), true) != 0u32;
    }
    let row = starts[CUBE_POS_X as usize] + count_before(is_found, &mut totals, &mut before);
    if is_found {
        let rank = sizes.len().comptime();
        let mut rest = position;
        #[unroll]
        for dim in 0..rank {
            // The innermost dimension comes first in the sizes and last in a row.
            let column = comptime!((rank - 1 - dim) as u32);
            let next = rest / sizes[dim];
            let coordinate = rest - next * sizes[dim];
            out[(row * row_stride + column * column_stride) as usize] = i64::cast_from(coordinate);
            rest = next;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Nonzero {
    Count { elem: Elem, rank: u8 },
    AddCounts,
    Write { elem: Elem, rank: u8 },
}

impl Kernel for Nonzero {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        match self {
            Nonzero::Count { elem, rank } => Box::new(count_nonzero::CountNonzero::new(
                target.settings([UNITS, 1, 1]),
                device,
                properties,
                buffer(),
                buffer(),
                (),
                numbers((*rank).into()),
                numbers((*rank).into()),
                elem.ty(),
            )),
            Nonzero::AddCounts => Box::new(add_counts::AddCounts::new(
                target.settings([1, 1, 1]),
                device,
                properties,
                buffer(),
                (),
            )),
            Nonzero::Write { elem, rank } => Box::new(write_nonzero::WriteNonzero::new(
                target.settings([UNITS, 1, 1]),
                device,
                properties,
                buffer(),
                buffer(),
                buffer(),
                (),
                (),
                (),
                numbers((*rank).into()),
                numbers((*rank).into()),
                elem.ty(),
            )),
        }
    }
}

/// The loops over a tensor in row-major order, without joining dimensions.
fn loops(tensor: &torch2rust_c10::TensorMeta) -> Result<(Dims, u32)> {
    let order: Vec<usize> = (0..tensor.sizes().len()).rev().collect();
    let mut dims = Dims::select(&[tensor], tensor.sizes(), &order);
    if dims.rank() == 0 {
        dims.sizes.push(1);
        dims.walks[0].strides.push(0);
    }
    torch_check!(dims.fits_32_bits(), "a tensor is too large for nonzero on the GPU");
    let count = dims.numel() as u32;
    Ok((dims, count))
}

/// Returns the total, and memory with the start of every group.
fn count(self_: &Tensor) -> Result<(i64, DataPtr)> {
    let operands = KernelOperands::new([(self_, Access::Read)]);
    let (dims, count) = loops(operands.meta(0))?;
    let groups = count.div_ceil(UNITS);
    let device = self_.device();
    let starts = crate::allocator_for(device)?.allocate((groups as usize + 1) * 4)?;
    let elem = Elem::stored(self_.dtype(), "nonzero")?;
    let kernel = Nonzero::Count { elem, rank: dims.rank() as u8 };
    let mut total = [0; 4];
    let locked = operands.lock()?;
    let memory = locked.guard().data_ptr(operands.meta(0).storage()?)?;
    let mut queue = queue(device)?;
    let Walk { start, strides } = &dims.walks[0];
    let command = Command::new(&kernel, [groups, 1, 1]).read(memory, *start, u32::MAX).write(
        &starts,
        0,
        groups + 1,
    );
    queue.push(command.u32(count).dims(&dims.sizes).dims(strides))?;
    let command = Command::new(&Nonzero::AddCounts, [1, 1, 1]).write(&starts, 0, groups + 1);
    queue.push(command.u32(groups))?;
    queue.read(&starts, groups as usize * 4, &mut total)?;
    Ok((u32::from_le_bytes(total).into(), starts))
}

fn write(self_: &Tensor, starts: &DataPtr, out: &Tensor) -> Result<()> {
    let operands = KernelOperands::new([(self_, Access::Read), (out, Access::Write)]);
    let (dims, count) = loops(operands.meta(0))?;
    let output = operands.meta(1);
    let elem = Elem::stored(self_.dtype(), "nonzero")?;
    let kernel = Nonzero::Write { elem, rank: dims.rank() as u8 };
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .read(memory(0)?, dims.walks[0].start, u32::MAX)
        .read(starts, 0, count.div_ceil(UNITS) + 1)
        .write(memory(1)?, output.storage_offset() as usize * 8, u32::MAX)
        .u32(count)
        .dims(output.strides())
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides);
    queue(self_.device())?.push(command)
}

pub(crate) fn nonzero_out(self_: &Tensor, out: &Tensor) -> Result<Tensor> {
    if self_.is_complex() {
        return nonzero_out(&torch2rust_aten::ops::ne_scalar::call(self_, 0.into())?, out);
    }
    let starts = RefCell::new(None);
    tensor_advanced_indexing::nonzero_out(
        self_,
        out,
        |self_| {
            let (total, memory) = count(self_)?;
            *starts.borrow_mut() = Some(memory);
            Ok(total)
        },
        |self_, out| {
            let starts = starts.borrow();
            torch_internal_assert!(starts.is_some());
            write(self_, starts.as_ref().expect("it was just checked"), out)
        },
    )
}
