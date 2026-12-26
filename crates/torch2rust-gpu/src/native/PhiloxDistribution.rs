// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/PhiloxDistribution.cu
//   replaced aten/src/ATen/native/cuda/PhiloxKeySplit.cu
//   replaced aten/src/ATen/cuda/StatelessPhilox4x32.cuh

//! Random numbers without a generator. A key is a pair of a seed and an offset, and the same key always
//! gives the same numbers, which are those of PyTorch on `cuda`.

use super::dims::{Dims, offset_of};
use super::distribution_kernels::random_words_step;
use super::elem::Elem;
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, number, numbers};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::distributions::{KeyChange, PhiloxFill, PhiloxLaw};
use torch2rust_aten::{KernelOperands, Tensor};
use torch2rust_c10::{Access, Result, ScalarType, torch_check};

/// The four words for a key.
#[cube]
fn words_of_key(seed: u64, offset: u64) -> (u32, u32, u32, u32) {
    let mut words = Sequence::<u32>::new();
    words.push(u32::cast_from(seed));
    words.push(u32::cast_from(seed >> 32u64));
    words.push(u32::cast_from(offset));
    words.push(u32::cast_from(offset >> 32u64));
    random_words_step(&words, 0u32, 0u32)
}

#[cube]
fn join(low: u32, high: u32) -> u64 {
    u64::cast_from(low) | (u64::cast_from(high) << 32u64)
}

/// Each thread writes a key. The one with the number `i` comes from the key `i % count`, whose offset
/// grows by `data + i / count`. `data` is an `i64`, because a command packs no other type of 64 bits.
#[cube(launch_unchecked)]
fn change_keys(input: &[u64], output: &mut [u64], count: u32, total: u32, data: i64) {
    let i = ABSOLUTE_POS_X;
    if i < total {
        let from = 2u32 * (i % count);
        let offset = input[(from + 1u32) as usize] + u64::cast_from(data) + u64::cast_from(i / count);
        let (a, b, c, d) = words_of_key(input[from as usize], offset);
        output[(2u32 * i) as usize] = join(a, b);
        output[(2u32 * i + 1u32) as usize] = join(c, d);
    }
}

/// Each thread writes what one offset gives: four elements, or two of 64 bits.
#[cube(launch_unchecked)]
fn fill_by_keys<E: Numeric, F: Float>(
    output: &mut [E],
    keys: &[u64],
    elements_per_key: u32,
    total: u32,
    sizes: Sequence<u32>,
    strides: Sequence<u32>,
    shift: InputScalar,
    scale: InputScalar,
    #[comptime] digits: u32,
    #[comptime] is_normal: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let wide = comptime!(digits == 53);
    let width = comptime!(if digits == 53 { 2u32 } else { 4u32 });
    let threads_per_key = elements_per_key.div_ceil(width);
    let thread = ABSOLUTE_POS_X;
    let key = thread / threads_per_key;
    let part = thread % threads_per_key;
    let start = key * elements_per_key;
    if start < total {
        let offset = keys[(2u32 * key + 1u32) as usize] + u64::cast_from(part);
        let (a, b, c, d) = words_of_key(keys[(2u32 * key) as usize], offset);
        let mut values = Array::<F>::new(4usize);
        if is_normal {
            if wide {
                values[0] = unit::<F>(a) + unit::<F>(b) * F::new(TWO_POW_M32) + half_step::<F>(true);
                values[1] = unit::<F>(c) + unit::<F>(d) * F::new(TWO_POW_M32) + half_step::<F>(true);
            } else {
                values[0] = unit::<F>(a) + half_step::<F>(false);
                values[1] = unit::<F>(b) + half_step::<F>(false);
                values[2] = unit::<F>(c) + half_step::<F>(false);
                values[3] = unit::<F>(d) + half_step::<F>(false);
            }
            #[unroll]
            for pair in 0..comptime!(width / 2) {
                let i = comptime!(2 * pair as usize);
                let radius = (F::from_int(-2) * values[i].ln()).sqrt();
                let angle = F::cast_from(core::f64::consts::TAU) * values[i + 1];
                values[i] = radius * angle.cos();
                values[i + 1] = radius * angle.sin();
            }
        } else if wide {
            values[0] = low_digits::<F>(join(b, a));
            values[1] = low_digits::<F>(join(d, c));
        } else {
            let mask = comptime!((1u32 << digits) - 1);
            let step = F::cast_from(comptime!(1.0 / (1u64 << digits) as f64));
            values[0] = F::cast_from(a & mask) * step;
            values[1] = F::cast_from(b & mask) * step;
            values[2] = F::cast_from(c & mask) * step;
            values[3] = F::cast_from(d & mask) * step;
        }
        #[unroll]
        for i in 0..width {
            let place = part * width + i;
            if place < elements_per_key {
                let y = values[i as usize] * scale.get::<F>() + shift.get::<F>();
                output[offset_of(start + place, &sizes, &strides) as usize] = E::cast_from(y);
            }
        }
    }
}

const TWO_POW_M32: f32 = 1.0 / (1u64 << 32) as f32;

/// A word as a multiple of 2^-32.
#[cube]
fn unit<F: Float>(word: u32) -> F {
    F::cast_from(word) * F::new(TWO_POW_M32)
}

/// Half of the distance between two uniform numbers, which keeps them above 0.
#[cube]
fn half_step<F: Float>(#[comptime] wide: bool) -> F {
    let step = F::new(0.5_f32) * F::new(TWO_POW_M32);
    if wide { step * F::new(TWO_POW_M32) } else { step }
}

/// The last 53 bits as a number from 0 to 1.
#[cube]
fn low_digits<F: Float>(bits: u64) -> F {
    F::cast_from(bits & ((1u64 << 53u64) - 1u64)) / F::cast_from(1u64 << 53u64)
}

/// The element `i` is the word `offset + i` of the sequence that belongs to the seed.
#[cube(launch_unchecked)]
fn fill_by_sequence(out: &mut [f32], words: Sequence<u32>, lane: u32, count: u32) {
    let thread = ABSOLUTE_POS_X;
    let (a, b, c, d) = random_words_step(&words, thread, 0u32);
    let mut values = Array::<u32>::new(4usize);
    values[0] = a;
    values[1] = b;
    values[2] = c;
    values[3] = d;
    #[unroll]
    for i in 0..4u32 {
        let place = 4u32 * thread + i;
        if place >= lane && place - lane < count {
            out[(place - lane) as usize] = unit::<f32>(values[i as usize]) + half_step::<f32>(false);
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Philox {
    Keys,
    Fill { elem: Elem, rank: u8, is_normal: bool },
    Sequence,
}

impl Kernel for Philox {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        match *self {
            Philox::Keys => Box::new(change_keys::ChangeKeys::new(
                settings,
                device,
                properties,
                buffer(),
                buffer(),
                (),
                (),
                (),
            )),
            Philox::Fill { elem, rank, is_normal } => {
                let digits = match elem {
                    Elem::F64 => 53,
                    Elem::F16 => 11,
                    Elem::BF16 => 8,
                    _ => 24,
                };
                Box::new(fill_by_keys::FillByKeys::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    (),
                    (),
                    numbers(rank.into()),
                    numbers(rank.into()),
                    number(elem.opmath().ty()),
                    number(elem.opmath().ty()),
                    digits,
                    is_normal,
                    elem.ty(),
                    elem.opmath().ty(),
                ))
            }
            Philox::Sequence => Box::new(fill_by_sequence::FillBySequence::new(
                settings,
                device,
                properties,
                buffer(),
                numbers(4),
                (),
                (),
            )),
        }
    }
}

fn threads(count: i64) -> Result<u32> {
    torch_check!(
        count <= i64::from(u32::MAX - UNITS),
        "a tensor is too large for random numbers on the GPU"
    );
    Ok(count as u32)
}

/// Both tensors are contiguous.
pub(crate) fn change_keys_kernel(keys: &Tensor, change: KeyChange, out: &Tensor) -> Result<()> {
    let total = threads(out.numel())? / 2;
    let data = match change {
        KeyChange::Split => 0,
        KeyChange::FoldIn(data) => data,
    };
    let operands = KernelOperands::new([(keys, Access::Read), (out, Access::Write)]);
    let locked = operands.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let command = Command::new(&Philox::Keys, [total.div_ceil(UNITS), 1, 1])
        .read(memory(0)?, 0, u32::MAX)
        .write(memory(1)?, 0, u32::MAX)
        .u32(keys.numel() as u32 / 2)
        .u32(total)
        .i64(data);
    queue(out.device())?.push(command)
}

pub(crate) fn philox_fill_kernel(fill: &PhiloxFill, out: &Tensor) -> Result<()> {
    let elem = Elem::real(out.dtype(), "philox")?;
    let total = threads(out.numel())?;
    let elements_per_key = fill.elements_per_key as u32;
    let width = if elem == Elem::F64 { 2 } else { 4 };
    let threads = total / elements_per_key * elements_per_key.div_ceil(width);
    let operands = KernelOperands::new([(out, Access::Write), (&fill.keys, Access::Read)]);
    let locked = operands.lock()?;
    let meta = operands.meta(0);
    let dims = {
        let innermost_first: Vec<usize> = (0..meta.sizes().len()).rev().collect();
        Dims::select(&[meta], meta.sizes(), &innermost_first).simplify()
    };
    let memory = |arg: usize| locked.guard().data_ptr(operands.meta(arg).storage()?);
    let kernel = Philox::Fill {
        elem,
        rank: dims.rank() as u8,
        is_normal: fill.law == PhiloxLaw::Normal,
    };
    let command = Command::new(&kernel, [threads.div_ceil(UNITS), 1, 1])
        .write(memory(0)?, dims.walks[0].start, u32::MAX)
        .read(memory(1)?, 0, u32::MAX)
        .u32(elements_per_key)
        .u32(total)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .real(elem.opmath(), fill.shift)
        .real(elem.opmath(), fill.scale);
    queue(out.device())?.push(command)
}

pub(crate) fn mem_eff_dropout_mask_kernel(out: &Tensor, seed: u64, offset: u64) -> Result<()> {
    debug_assert_eq!(out.dtype(), ScalarType::Float);
    let count = threads(out.numel())?;
    let (first, lane) = (offset / 4, (offset % 4) as u32);
    let words = [seed, first].map(|x| [x as u32, (x >> 32) as u32]).concat();
    let operands = KernelOperands::new([(out, Access::Write)]);
    let locked = operands.lock()?;
    let meta = operands.meta(0);
    let start = meta.storage_offset() as usize * meta.itemsize();
    let threads = (count + lane).div_ceil(4);
    let command = Command::new(&Philox::Sequence, [threads.div_ceil(UNITS), 1, 1])
        .write(locked.guard().data_ptr(meta.storage()?)?, start, u32::MAX)
        .u32s(words)
        .u32(lane)
        .u32(count);
    queue(out.device())?.push(command)
}
