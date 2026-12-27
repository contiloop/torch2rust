// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/cuda/Dropout.cu
//   replaced aten/src/ATen/native/cuda/RreluWithNoise.cu

//! CUDA assigns Philox subsequences to logical threads. Scalar Bernoulli and
//! RReLU distribute lanes across a grid, while dense dropout loads vectors.

use super::dims::{Dims, offset_of};
use super::distribution_kernels::{bernoulli_kernel, random_words_step};
use super::elem::Elem;
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, number, numbers};
use crate::generator::Counters;
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::{activation, distributions, dropout};
use torch2rust_aten::{Generator, Tensor, TensorIterator};
use torch2rust_c10::{Result, torch_check};

#[cube(launch_unchecked)]
fn draw<E: Numeric, F: Float>(
    out: &mut [E],
    words: Sequence<u32>,
    count: u32,
    grid: u32,
    width: u32,
    sizes: Sequence<u32>,
    strides: Sequence<u32>,
    a: InputScalar,
    b: InputScalar,
    #[comptime] slope: bool,
    #[comptime] wide: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let vector = i / width;
        let thread = vector % grid;
        let round = vector / grid;
        let mut lane = round;
        if width > 1u32 {
            lane = round * width + i % width;
        }
        let mut step = lane / 4u32;
        if wide {
            step = lane / 2u32;
        }
        let (x, y, z, w) = random_words_step(&words, step, thread);
        let u = if wide {
            let second = lane % 2u32 == 1u32;
            let low = u64::cast_from(select(second, z, x));
            let high = u64::cast_from(select(second, w, y));
            let bits = low ^ (high << 21u64);
            (F::cast_from(bits) + F::new(0.5f32)) / F::cast_from(1u64 << 53u64)
        } else {
            let j = lane % 4u32;
            let word = select(j < 2u32, select(j == 0u32, x, y), select(j == 2u32, z, w));
            F::cast_from((f32::cast_from(word) + 0.5f32) * 2.328_306_4e-10f32)
        };
        let lo = a.get::<F>();
        let value = if slope {
            let hi = b.get::<F>();
            E::cast_from(lo + (hi - lo) * F::cast_from(E::cast_from(u)))
        } else {
            E::cast_from(u < lo)
        };
        out[offset_of(i, &sizes, &strides) as usize] = value;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Draw {
    elem: Elem,
    rank: usize,
    slope: bool,
}
impl Kernel for Draw {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, properties) = target.properties();
        let wide = self.elem == Elem::F64;
        let float = if wide { Elem::F64 } else { Elem::F32 };
        Box::new(draw::Draw::new(
            settings,
            device,
            properties,
            buffer(),
            numbers(4),
            (),
            (),
            (),
            numbers(self.rank),
            numbers(self.rank),
            number(float.ty()),
            number(float.ty()),
            self.slope,
            wide,
            self.elem.ty(),
            float.ty(),
        ))
    }
}

fn fill(
    iter: &TensorIterator,
    generator: Option<&Generator>,
    width: u32,
    a: f64,
    upper: Option<f64>,
) -> Result<()> {
    let dims = Dims::from_nest(iter);
    torch_check!(dims.fits_32_bits(), "a tensor is too large for random numbers on the GPU");
    let count = dims.numel() as u32;
    if count == 0 {
        return Ok(());
    }
    let device = iter.common_device();
    let elem = Elem::stored(iter.dtype(0), "dropout")?;
    let grid = crate::cuda::random_grid_threads(device, count)?;
    let wide = elem == Elem::F64;
    let lanes = if wide { 2 } else { 4 };
    // Reserve whole blocks even for the last partially used vector. Never
    // reuse a word in the next draw when a thread processes eight halves.
    let rounds = count.div_ceil(width).div_ceil(grid);
    let blocks = (u64::from(rounds) * u64::from(width)).div_ceil(lanes);
    let counters = Counters::take(generator, device, blocks)?;
    let kernel = Draw { elem, rank: dims.rank(), slope: upper.is_some() };
    let float = if wide { Elem::F64 } else { Elem::F32 };
    let locked = iter.lock()?;
    let data = locked.guard().data_ptr(iter.meta(0).storage()?)?;
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(data, dims.walks[0].start, u32::MAX)
        .u32s(counters.words())
        .u32(count)
        .u32(grid)
        .u32(width)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .real(float, a)
        .real(float, upper.unwrap_or_default());
    queue(device)?.push(command)
}

pub(super) fn bernoulli(
    iter: &TensorIterator,
    p: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    if !iter.common_device().is_cuda() {
        return bernoulli_kernel(iter, p, generator);
    }
    fill(iter, generator, 1, p, None)
}

fn mask(input: &Tensor, out: &Tensor, keep: f64, generator: Option<&Generator>) -> Result<()> {
    let mut width = 1i64;
    if input.is_non_overlapping_and_dense() && out.is_non_overlapping_and_dense() {
        width = 16 / input.itemsize() as i64;
        while width > 1 && (input.numel() % width != 0 || input.storage_offset() % width != 0) {
            width /= 2;
        }
    }
    distributions::bernoulli__float(out, keep, generator, |iter, p, g| {
        fill(iter, g, width as u32, p, None)
    })
    .map(drop)
}

pub(super) fn native_dropout(x: &Tensor, p: f64, train: Option<bool>) -> Result<(Tensor, Tensor)> {
    if !x.is_cuda() {
        return dropout::native_dropout(x, p, train);
    }
    dropout::native_dropout_with(x, p, train, |m, keep| mask(x, m, keep, None))
}
pub(super) fn fused_dropout(x: &Tensor, p: f64, g: Option<&Generator>) -> Result<(Tensor, Tensor)> {
    if !x.is_cuda() {
        return dropout::fused_dropout(x, p, g);
    }
    dropout::fused_dropout_with(x, p, |m, keep| mask(x, m, keep, g))
}

pub(super) fn rrelu_train(
    x: &Tensor,
    noise: &Tensor,
    bounds: (f64, f64),
    g: Option<&Generator>,
    out: &Tensor,
) -> Result<()> {
    if !x.is_cuda() {
        return activation::rrelu_train(x, noise, bounds, g, out);
    }
    activation::rrelu_train_with(x, noise, out, || {
        distributions::uniform_(noise, bounds.0, bounds.1, g, |iter, lo, hi, g| {
            fill(iter, g, 1, lo, Some(hi))
        })
        .map(drop)
    })
}
