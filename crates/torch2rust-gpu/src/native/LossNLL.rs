// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/Loss.cu
//   replaced aten/src/ATen/native/cuda/NLLLoss2d.cu

//! The loss of a classification, for rows and for images.
//!
//! The rows of an input are the places of its target. The kernels find the element that belongs to
//! the class, so a target outside the classes is an index out of range, which is reported as for the
//! other operators with indices ([`IndexCheck`]).

use super::dims::{Dims, Numbers, Walk, offset_of};
use super::elem::Elem;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::stream::{IndexCheck, queue};
use cubecl::prelude::*;
use torch2rust_aten::native::loss_nll::NllLossInputs;
use torch2rust_aten::{KernelOperands, Reduction, Tensor};
use torch2rust_c10::{
    Access, DataPtr, Result, TensorMeta, get_allocator, torch_check, torch_internal_assert,
};

const UNITS: u32 = 1024;
const FAN: u32 = 32;
/// How many rows a thread takes from a chunk.
const STEPS: u32 = 32;
const CHUNK: u32 = UNITS * STEPS;

/// The class of a row and its weight. The weight is 0 for a class that does not count, and for one
/// that does not exist, which is reported.
#[cube]
fn class_of<G: Numeric>(
    target: &[G],
    weight: &[f32],
    errors: &mut [u32],
    place: u32,
    ignore_index: i64,
    classes: u32,
    code: u32,
    #[comptime] has_weight: bool,
) -> (u32, f32) {
    let class = i64::cast_from(target[place as usize]);
    let mut result = 0u32;
    let mut factor = 0.0f32;
    if class != ignore_index {
        if class >= 0i64 && class < i64::cast_from(classes) {
            result = u32::cast_from(class);
            factor = 1.0f32;
            if has_weight {
                factor = weight[result as usize];
            }
        } else {
            errors[0] = code;
        }
    }
    (result, factor)
}

/// Adds up the losses of up to [`CHUNK`] rows and their weights. With more rows, each group writes
/// its two sums to `out` and `total`, one after the other.
#[cube(launch_unchecked)]
fn nll_sum<G: Numeric>(
    input: &[f32],
    target: &[G],
    weight: &[f32],
    out: &mut [f32],
    total: &mut [f32],
    errors: &mut [u32],
    rows: u32,
    classes: u32,
    class_stride: u32,
    code: u32,
    sizes: Sequence<u32>,
    input_strides: Sequence<u32>,
    target_strides: Sequence<u32>,
    ignore_index: i64,
    #[comptime] has_weight: bool,
    #[comptime] is_mean: bool,
    #[define(G)] _g: ElemType,
) {
    let mut losses = Shared::<[f32]>::new_slice(UNITS as usize);
    let mut weights = Shared::<[f32]>::new_slice(UNITS as usize);
    let mut loss = 0.0f32;
    let mut sum = 0.0f32;
    let mut row = CUBE_POS_X * CHUNK + UNIT_POS;
    let mut step = 0u32;
    while step < STEPS && row < rows {
        let place = offset_of(row, &sizes, &target_strides);
        let (class, factor) =
            class_of::<G>(target, weight, errors, place, ignore_index, classes, code, has_weight);
        // Elements that do not count may be infinite.
        if factor != 0.0f32 {
            let place = offset_of(row, &sizes, &input_strides) + class * class_stride;
            loss -= factor * input[place as usize];
        }
        sum += factor;
        row += UNITS;
        step += 1;
    }
    losses[UNIT_POS as usize] = loss;
    weights[UNIT_POS as usize] = sum;
    sync_cube();
    if UNIT_POS < FAN {
        let first = UNIT_POS * FAN;
        for i in 1..FAN {
            let place = (first + i) as usize;
            losses[first as usize] += losses[place];
            weights[first as usize] += weights[place];
        }
    }
    sync_cube();
    if UNIT_POS == 0 {
        for i in 1..FAN {
            losses[0] += losses[(i * FAN) as usize];
            weights[0] += weights[(i * FAN) as usize];
        }
        let sum = weights[0];
        let loss = losses[0];
        out[CUBE_POS_X as usize] = if is_mean { loss / sum } else { loss };
        total[CUBE_POS_X as usize] = sum;
    }
}

/// Adds up the sums of several groups.
#[cube(launch_unchecked)]
fn nll_combine(
    losses: &[f32],
    weights: &[f32],
    out: &mut [f32],
    total: &mut [f32],
    count: u32,
    #[comptime] is_mean: bool,
) {
    let mut loss = 0.0f32;
    let mut sum = 0.0f32;
    for i in 0..count {
        loss += losses[i as usize];
        sum += weights[i as usize];
    }
    out[0] = if is_mean { loss / sum } else { loss };
    total[0] = sum;
}

/// Writes the loss of every row, or the gradient of the input at the place of its class.
#[cube(launch_unchecked)]
fn nll_each<G: Numeric>(
    // The input, or the gradient of the output.
    input: &[f32],
    target: &[G],
    weight: &[f32],
    total: &[f32],
    out: &mut [f32],
    errors: &mut [u32],
    rows: u32,
    classes: u32,
    class_stride: u32,
    code: u32,
    sizes: Sequence<u32>,
    input_strides: Sequence<u32>,
    target_strides: Sequence<u32>,
    out_strides: Sequence<u32>,
    ignore_index: i64,
    #[comptime] has_weight: bool,
    #[comptime] is_mean: bool,
    #[comptime] is_backward: bool,
    #[define(G)] _g: ElemType,
) {
    let row = ABSOLUTE_POS_X;
    if row < rows {
        let place = offset_of(row, &sizes, &target_strides);
        let (class, factor) =
            class_of::<G>(target, weight, errors, place, ignore_index, classes, code, has_weight);
        let mut from = offset_of(row, &sizes, &input_strides);
        let mut to = offset_of(row, &sizes, &out_strides);
        if is_backward {
            to += class * class_stride;
        } else {
            from += class * class_stride;
        }
        if factor != 0.0f32 {
            let result = -factor * input[from as usize];
            out[to as usize] = if is_mean { result / total[0] } else { result };
        } else if !is_backward {
            out[to as usize] = 0.0f32;
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Nll {
    Sum { target: Elem, rank: u8, has_weight: bool, is_mean: bool },
    Combine { is_mean: bool },
    Each { target: Elem, rank: u8, has_weight: bool, is_mean: bool, is_backward: bool },
}

impl Kernel for Nll {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        match self {
            Nll::Sum { target: class, rank, has_weight, is_mean } => {
                let rank = usize::from(*rank);
                Box::new(nll_sum::NllSum::new(
                    target.settings([UNITS, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    (),
                    *has_weight,
                    *is_mean,
                    class.ty(),
                ))
            }
            Nll::Combine { is_mean } => Box::new(nll_combine::NllCombine::new(
                target.settings([1, 1, 1]),
                device,
                properties,
                buffer(),
                buffer(),
                buffer(),
                buffer(),
                (),
                *is_mean,
            )),
            Nll::Each { target: class, rank, has_weight, is_mean, is_backward } => {
                let rank = usize::from(*rank);
                Box::new(nll_each::NllEach::new(
                    target.settings([UNITS, 1, 1]),
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    (),
                    (),
                    (),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    numbers(rank),
                    (),
                    *has_weight,
                    *is_mean,
                    *is_backward,
                    class.ty(),
                ))
            }
        }
    }
}

/// How the rows lie in a tensor. `dims` are the numbers of its dimensions without the classes, the
/// innermost first, and is empty for a tensor with one element for all rows.
fn walk(meta: &TensorMeta, dims: &[usize], rank: usize) -> Walk {
    let mut strides: Numbers = dims.iter().map(|dim| meta.strides()[*dim]).collect();
    strides.resize(rank, 0);
    Walk { start: meta.storage_offset() as usize * meta.itemsize(), strides }
}

/// The dimensions of the rows in the input and in tensors without classes.
fn row_dims(input: &TensorMeta) -> (Vec<usize>, Vec<usize>, usize) {
    let rank = input.sizes().len();
    if rank == 1 {
        return (vec![], vec![], 0);
    }
    let in_input = (0..rank).rev().filter(|dim| *dim != 1).collect();
    (in_input, (0..rank - 1).rev().collect(), 1)
}

fn sizes_of(input: &TensorMeta, dims: &[usize]) -> Numbers {
    if dims.is_empty() {
        Numbers::from_elem(1, 1)
    } else {
        dims.iter().map(|dim| input.sizes()[*dim]).collect()
    }
}

/// `nll_loss_forward` and `nll_loss2d_forward`.
pub(crate) fn nll_kernel(
    inputs: &NllLossInputs,
    out: &Tensor,
    total_weight: &Tensor,
) -> Result<()> {
    let NllLossInputs { input, target, weight, reduction, ignore_index } = inputs;
    Elem::floating(input.dtype(), "nll_loss")?;
    // A single row without a batch has one loss in any case.
    let is_reduced = *reduction != Reduction::None || input.dim() == 1;
    let mut tensors = vec![
        (input, Access::Read),
        (*target, Access::Read),
        (out, Access::Write),
        (total_weight, Access::Write),
    ];
    tensors.extend(weight.as_ref().map(|weight| (weight, Access::Read)));
    let operands = KernelOperands::new(tensors);
    let device = input.device();
    let metas: Vec<&TensorMeta> = (0..4).map(|arg| operands.meta(arg)).collect();
    let (in_input, in_rows, class_dim) = row_dims(metas[0]);
    let sizes = sizes_of(metas[0], &in_input);
    let rank = sizes.len();
    let dims = Dims {
        walks: [
            walk(metas[0], &in_input, rank),
            walk(metas[1], &in_rows, rank),
            walk(metas[2], if is_reduced { &[] } else { &in_rows }, rank),
        ]
        .into_iter()
        .collect(),
        sizes,
    }
    .simplify();
    let (rows, classes) = (dims.numel(), metas[0].sizes()[class_dim]);
    torch_check!(dims.fits_32_bits(), "a tensor is too large for nll_loss on the GPU");

    let is_mean = *reduction == Reduction::Mean;
    let groups = (rows as u32).div_ceil(CHUNK).max(1);
    let is_divided = is_reduced && groups > 1;
    let between = if is_divided {
        let allocator = get_allocator(device.device_type())?;
        let nbytes = groups as usize * 4;
        Some((allocator.allocate(nbytes)?, allocator.allocate(nbytes)?))
    } else {
        None
    };
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let start = |arg: usize| {
        let meta = operands.meta(arg);
        meta.storage_offset() as usize * meta.itemsize()
    };
    let has_weight = weight.is_some();
    let weights = if has_weight { (memory(4)?, start(4)) } else { (memory(0)?, 0) };
    let out = (memory(2)?, start(2));
    let total = (memory(3)?, start(3));
    let class = Elem::stored(target.dtype())?;
    let numbers = [rows, classes, metas[0].strides()[class_dim], IndexCheck::NllLoss.code().into()];
    let walks = &dims.walks;

    let mut queue = queue(device)?;
    let errors = queue.index_errors()?;
    let rank = dims.rank() as u8;
    if !is_reduced {
        let kernel =
            Nll::Each { target: class, rank, has_weight, is_mean: false, is_backward: false };
        let command = Command::new(&kernel, [(rows as u32).div_ceil(UNITS), 1, 1])
            .read(memory(0)?, walks[0].start, u32::MAX)
            .read(memory(1)?, walks[1].start, u32::MAX)
            .read(weights.0, weights.1, u32::MAX)
            .read(memory(0)?, 0, u32::MAX)
            .write(out.0, out.1, u32::MAX)
            .read(&errors, 0, 1)
            .dims(&numbers)
            .dims(&dims.sizes);
        let command = walks.iter().fold(command, |command, walk| command.dims(&walk.strides));
        queue.push(command.i64(*ignore_index))?;
        // The total weight is 0 then, as in the original.
        return super::copy::fill_zero(&mut queue, total, 4);
    }
    let kernel = Nll::Sum { target: class, rank, has_weight, is_mean: is_mean && !is_divided };
    let (losses, sums): ((&DataPtr, usize), (&DataPtr, usize)) = match &between {
        Some((losses, sums)) => ((losses, 0), (sums, 0)),
        None => (out, total),
    };
    let command = Command::new(&kernel, [groups, 1, 1])
        .read(memory(0)?, walks[0].start, u32::MAX)
        .read(memory(1)?, walks[1].start, u32::MAX)
        .read(weights.0, weights.1, u32::MAX)
        .write(losses.0, losses.1, groups)
        .write(sums.0, sums.1, groups)
        .read(&errors, 0, 1)
        .dims(&numbers)
        .dims(&dims.sizes)
        .dims(&walks[0].strides)
        .dims(&walks[1].strides);
    queue.push(command.i64(*ignore_index))?;
    if is_divided {
        let kernel = Nll::Combine { is_mean };
        let command = Command::new(&kernel, [1, 1, 1])
            .read(losses.0, 0, groups)
            .read(sums.0, 0, groups)
            .write(out.0, out.1, 1)
            .write(total.0, total.1, 1);
        queue.push(command.u32(groups))?;
    }
    Ok(())
}

/// `nll_loss_backward` and `nll_loss2d_backward`. The gradient of the input is zero already.
pub(crate) fn nll_backward_kernel(
    inputs: &NllLossInputs,
    grad_output: &Tensor,
    total_weight: &Tensor,
    grad_input: &Tensor,
) -> Result<()> {
    let NllLossInputs { input, target, weight, reduction, ignore_index } = inputs;
    Elem::floating(input.dtype(), "nll_loss_backward")?;
    let is_reduced = *reduction != Reduction::None;
    let mut tensors = vec![
        (grad_output, Access::Read),
        (*target, Access::Read),
        (grad_input, Access::Write),
        (total_weight, Access::Read),
    ];
    tensors.extend(weight.as_ref().map(|weight| (weight, Access::Read)));
    let operands = KernelOperands::new(tensors);
    let output = operands.meta(2);
    let (in_input, in_rows, class_dim) = row_dims(output);
    let sizes = sizes_of(output, &in_input);
    let rank = sizes.len();
    let dims = Dims {
        walks: [
            walk(operands.meta(0), if is_reduced { &[] } else { &in_rows }, rank),
            walk(operands.meta(1), &in_rows, rank),
            walk(output, &in_input, rank),
        ]
        .into_iter()
        .collect(),
        sizes,
    }
    .simplify();
    torch_check!(dims.fits_32_bits(), "a tensor is too large for nll_loss on the GPU");
    torch_internal_assert!(dims.numel() > 0);
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let start = |arg: usize| {
        let meta = operands.meta(arg);
        meta.storage_offset() as usize * meta.itemsize()
    };
    let has_weight = weight.is_some();
    let weights = if has_weight { (memory(4)?, start(4)) } else { (memory(0)?, 0) };
    let kernel = Nll::Each {
        target: Elem::stored(target.dtype())?,
        rank: dims.rank() as u8,
        has_weight,
        is_mean: *reduction == Reduction::Mean,
        is_backward: true,
    };
    let rows = dims.numel();
    let mut queue = queue(input.device())?;
    let errors = queue.index_errors()?;
    let code = IndexCheck::NllLossBackward.code().into();
    let command = Command::new(&kernel, [(rows as u32).div_ceil(UNITS), 1, 1])
        .read(memory(0)?, dims.walks[0].start, u32::MAX)
        .read(memory(1)?, dims.walks[1].start, u32::MAX)
        .read(weights.0, weights.1, u32::MAX)
        .read(memory(3)?, start(3), 1)
        .write(memory(2)?, dims.walks[2].start, u32::MAX)
        .read(&errors, 0, 1)
        .dims(&[rows, output.sizes()[class_dim], output.strides()[class_dim], code])
        .dims(&dims.sizes);
    let command = dims.walks.iter().fold(command, |command, walk| command.dims(&walk.strides));
    queue.push(command.i64(*ignore_index))
}
