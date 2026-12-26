// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/mps/operations/Distributions.mm
//   ported  aten/src/ATen/native/mps/kernels/Distributions.metal
//   replaced aten/src/ATen/native/cuda/DistributionBernoulli.cu
//   replaced aten/src/ATen/native/cuda/DistributionNormal.cu
//   replaced aten/src/ATen/native/cuda/DistributionRandomKernel.cu
//   replaced aten/src/ATen/native/cuda/DistributionTemplates.h
//   replaced aten/src/ATen/native/cuda/DistributionUniform.cu
//   replaced aten/src/ATen/native/cuda/Distributions.cpp
//   replaced aten/src/ATen/native/cuda/Distributions.cu
//   replaced aten/src/ATen/native/cuda/PhiloxDistribution.cu
//   replaced aten/src/ATen/native/cuda/PhiloxKeySplit.cu
//   replaced aten/src/ATen/native/cuda/MultinomialKernel.cu
//   replaced aten/src/ATen/native/cuda/Randperm.cu
//   replaced aten/src/ATen/native/cuda/Randperm.cuh

//! Random numbers in tensors.
//!
//! Every thread turns one counter of the generator into four random words ([`crate::generator`]). The
//! numbers depend only on the seed, on the counters that earlier calls have used, and on the place
//! in the tensor, not on how the work is divided. They are not those of PyTorch.
//!
//! `randperm` sorts nothing. It applies a random one-to-one function to the numbers from 0 to a power
//! of two, and repeats it for a result that is not below `n`. That function is a Feistel network with
//! random keys, as in encryption.

use super::dims::{Dims, offset_of};
use super::elem::Elem;
use super::loops::UNITS;
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::generator::{Counters, PHILOX_M, PHILOX_W, philox};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::distributions::RandomRange;
use torch2rust_aten::{Generator, KernelOperands, Tensor, TensorIterator};
use torch2rust_c10::{Access, Result, ScalarType, torch_check};

/// Four random words for a counter and per-thread step.
#[cube]
fn random_words_step(words: &Sequence<u32>, thread: u32, step: u32) -> (u32, u32, u32, u32) {
    let mut a = words[2] + thread;
    let mut b = words[3] + select(a < thread, 1u32, 0u32);
    let mut c = step;
    let mut d = 0u32;
    let mut key_a = words[0];
    let mut key_b = words[1];
    #[unroll]
    for _ in 0..10 {
        let low_a = a * PHILOX_M_0;
        let high_a = a.mul_hi(PHILOX_M_0.runtime());
        let low_c = c * PHILOX_M_1;
        let high_c = c.mul_hi(PHILOX_M_1.runtime());
        a = high_c ^ b ^ key_a;
        c = high_a ^ d ^ key_b;
        b = low_c;
        d = low_a;
        key_a += PHILOX_W_0;
        key_b += PHILOX_W_1;
    }
    (a, b, c, d)
}

/// Four random words for a counter. `words` has the seed and the first counter of the call.
#[cube]
fn random_words(words: &Sequence<u32>, thread: u32) -> (u32, u32, u32, u32) {
    random_words_step(words, thread, 0u32)
}

const PHILOX_M_0: u32 = PHILOX_M[0];
const PHILOX_M_1: u32 = PHILOX_M[1];
const PHILOX_W_0: u32 = PHILOX_W[0];
const PHILOX_W_1: u32 = PHILOX_W[1];

/// A number from 0 to below 1. All 2^24 of them are multiples of 2^-24 and equally likely.
#[cube]
fn fraction(word: u32) -> f32 {
    f32::cast_from(word >> 8u32) * 5.960_464_5e-8f32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Distribution {
    /// From `a` to below `b`.
    Uniform,
    /// With the mean `a` and the standard deviation `b`.
    Normal,
    LogNormal,
    Exponential,
    Geometric,
    Cauchy,
    /// 1 with the probability `a`, else 0.
    Bernoulli,
    /// 1 with the probability in a tensor.
    BernoulliTensor,
}

#[cube]
fn double_fraction<F: Float>(high: u32, low: u32) -> F {
    let bits = (u64::cast_from(high) << 21u64) | u64::cast_from(low >> 11u32);
    F::cast_from(bits) / F::cast_from(1u64 << 53u64)
}

#[cube]
fn write_real<E: Numeric, P: Numeric, F: Float>(
    out: &mut [E],
    probabilities: &[P],
    position: u32,
    count: u32,
    x: F,
    a: F,
    b: F,
    sizes: &Sequence<u32>,
    out_strides: &Sequence<u32>,
    p_strides: &Sequence<u32>,
    #[comptime] distribution: Distribution,
) {
    if position < count {
        let place = offset_of(position, sizes, out_strides);
        let result = if comptime![distribution == Distribution::Uniform] {
            let y = a + (b - a) * x;
            // Rounding can reach the upper bound.
            E::cast_from(select(F::cast_from(E::cast_from(y)) >= b, a, y))
        } else if comptime![distribution == Distribution::Normal] {
            E::cast_from(a + b * x)
        } else if comptime![distribution == Distribution::LogNormal] {
            E::cast_from((a + b * x).exp())
        } else if comptime![distribution == Distribution::Cauchy] {
            let angle = (x - F::new(0.5_f32)) * F::new(std::f32::consts::PI);
            E::cast_from(a + b * (angle.sin() / angle.cos()))
        } else if comptime![distribution == Distribution::Exponential] {
            let u = select(x == F::new(0_f32), F::new(5.960_464_5e-8_f32), x);
            E::cast_from(-u.ln() / a)
        } else if comptime![distribution == Distribution::Geometric] {
            E::cast_from(((-x).log1p() / (-a).log1p()).floor() + F::from_int(1))
        } else if comptime![distribution == Distribution::Bernoulli] {
            E::cast_from(x < a)
        } else {
            let p = probabilities[offset_of(position, sizes, p_strides) as usize];
            E::cast_from(x < F::cast_from(p))
        };
        out[place as usize] = result;
    }
}

/// Each thread writes four elements.
#[cube(launch_unchecked)]
fn random_real<E: Numeric, P: Numeric, F: Float>(
    out: &mut [E],
    probabilities: &[P],
    words: Sequence<u32>,
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    p_strides: Sequence<u32>,
    a: InputScalar,
    b: InputScalar,
    #[comptime] wide: bool,
    #[comptime] distribution: Distribution,
    #[define(E)] _e: ElemType,
    #[define(P)] _p: ElemType,
    #[define(F)] _f: ElemType,
) {
    let thread = ABSOLUTE_POS_X;
    let first = thread * 4;
    if first < count {
        let (a, b) = (a.get::<F>(), b.get::<F>());
        let (w, x, y, z) = random_words(&words, if wide { thread * 2 } else { thread });
        let mut values = Array::<F>::new(4usize);
        if wide {
            // Two independent counters give 53 bits per double without reusing a word.
            let extra = random_words(&words, thread * 2 + 1);
            values[0] = double_fraction::<F>(w, extra.0);
            values[1] = double_fraction::<F>(x, extra.1);
            values[2] = double_fraction::<F>(y, extra.2);
            values[3] = double_fraction::<F>(z, extra.3);
        } else {
            values[0] = F::cast_from(fraction(w));
            values[1] = F::cast_from(fraction(x));
            values[2] = F::cast_from(fraction(y));
            values[3] = F::cast_from(fraction(z));
        }
        if comptime![
            distribution == Distribution::Normal || distribution == Distribution::LogNormal
        ] {
            // Box-Muller: two uniform numbers are the angle and the distance of a random point.
            #[unroll]
            for pair in 0..2u32 {
                let i = comptime!(2 * pair as usize);
                let distance = (F::from_int(-2) * (F::from_int(1) - values[i]).ln()).sqrt();
                let angle = F::new(6.283_185_5f32) * values[i + 1];
                values[i] = distance * angle.cos();
                values[i + 1] = distance * angle.sin();
            }
        }
        #[unroll]
        for i in 0..4u32 {
            write_real::<E, P, F>(
                out,
                probabilities,
                first + i,
                count,
                values[i as usize],
                a,
                b,
                &sizes,
                &out_strides,
                &p_strides,
                distribution,
            );
        }
    }
}

/// Each thread writes two elements, with 64 random bits for each.
#[cube(launch_unchecked)]
fn random_integer<E: Numeric>(
    out: &mut [E],
    words: Sequence<u32>,
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    base: i64,
    range: i64,
    #[comptime] is_full: bool,
    #[define(E)] _e: ElemType,
) {
    let thread = ABSOLUTE_POS_X;
    let first = thread * 2;
    if first < count {
        let (w, x, y, z) = random_words(&words, thread);
        let mut values = Array::<u64>::new(2usize);
        values[0] = (u64::cast_from(w) << 32u64) | u64::cast_from(x);
        values[1] = (u64::cast_from(y) << 32u64) | u64::cast_from(z);
        #[unroll]
        for i in 0..2u32 {
            if first + i < count {
                let mut value = values[i as usize];
                if !is_full {
                    value %= u64::cast_from(range);
                }
                let place = offset_of(first + i, &sizes, &out_strides);
                out[place as usize] = E::cast_from(base + i64::cast_from(value));
            }
        }
    }
}

const ROUNDS: usize = 12;

/// `half_bits` is half the number of bits of the numbers that are exchanged.
#[cube(launch_unchecked)]
fn random_permutation<E: Numeric>(
    out: &mut [E],
    keys: Sequence<u32>,
    count: u32,
    stride: u32,
    half_bits: u32,
    #[define(E)] _e: ElemType,
) {
    let i = ABSOLUTE_POS_X;
    if i < count {
        let mask = (1u32 << half_bits) - 1u32;
        let mut value = i;
        loop {
            let mut left = value >> half_bits;
            let mut right = value & mask;
            #[unroll]
            for round in 0..ROUNDS {
                let mut mixed = (right + keys[round]) * 0x9E37_79B1u32;
                mixed = (mixed ^ (mixed >> 15u32)) * 0x85EB_CA77u32;
                mixed = mixed ^ (mixed >> 13u32);
                let next = (left ^ mixed) & mask;
                left = right;
                right = next;
            }
            value = (left << half_bits) | right;
            if value < count {
                break;
            }
        }
        out[(i * stride) as usize] = E::cast_from(value);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum Random {
    Real { elem: Elem, probability: Elem, float: Elem, rank: u8, distribution: Distribution },
    Integer { elem: Elem, rank: u8, is_full: bool },
    Permutation { elem: Elem },
}

impl Kernel for Random {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        match self {
            Random::Real { elem, probability, float, rank, distribution } => {
                Box::new(random_real::RandomReal::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    numbers(4),
                    (),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    crate::command::number(float.ty()),
                    crate::command::number(float.ty()),
                    *float == Elem::F64,
                    *distribution,
                    elem.ty(),
                    probability.ty(),
                    float.ty(),
                ))
            }
            Random::Integer { elem, rank, is_full } => {
                Box::new(random_integer::RandomInteger::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    numbers(4),
                    (),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    (),
                    (),
                    *is_full,
                    elem.ty(),
                ))
            }
            Random::Permutation { elem } => Box::new(random_permutation::RandomPermutation::new(
                settings,
                device,
                properties,
                buffer(),
                numbers(ROUNDS),
                (),
                (),
                (),
                elem.ty(),
            )),
        }
    }
}

/// The loops of an iterator, whose order decides which element gets which number.
fn loops(iter: &TensorIterator) -> Result<Dims> {
    let dims = Dims::from_nest(iter);
    torch_check!(dims.fits_32_bits(), "a tensor is too large for random numbers on the GPU");
    Ok(dims)
}

fn real(
    iter: &TensorIterator,
    distribution: Distribution,
    (a, b): (f64, f64),
    generator: Option<&Generator>,
) -> Result<()> {
    let elem = Elem::stored(iter.dtype(0), "bernoulli_")?;
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let threads = count.div_ceil(4);
    let probability =
        if iter.ntensors() > 1 { Elem::real(iter.dtype(1), "bernoulli_")? } else { elem };
    let wide = elem == Elem::F64 || probability == Elem::F64;
    let float = if wide { Elem::F64 } else { Elem::F32 };
    let counters =
        Counters::take(generator, device, u64::from(threads) * if wide { 2 } else { 1 })?;
    let kernel = Random::Real { elem, probability, float, rank: dims.rank() as u8, distribution };
    let locked = iter.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(iter.meta(arg).storage()?);
    // Without a tensor of probabilities, the argument is not used.
    let p = if iter.ntensors() > 1 { 1 } else { 0 };
    let command = Command::new(&kernel, [threads.div_ceil(UNITS), 1, 1])
        .write(memory(0)?, dims.walks[0].start, u32::MAX)
        .read(memory(p)?, dims.walks[p].start, u32::MAX)
        .u32s(counters.words())
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[p].strides)
        .real(float, a)
        .real(float, b);
    queue(device)?.push(command)
}

pub(crate) fn sample_kernel(
    iter: &mut TensorIterator,
    law: torch2rust_aten::native::distributions::Distribution,
    generator: Option<&Generator>,
) -> Result<()> {
    use torch2rust_aten::native::distributions::Distribution::*;
    let (kind, params) = match law {
        LogNormal(m, s) => (Distribution::LogNormal, (m, s)),
        Exponential(rate) => (Distribution::Exponential, (rate, 0.)),
        Geometric(p) => (Distribution::Geometric, (p, 0.)),
        Cauchy(m, s) => (Distribution::Cauchy, (m, s)),
    };
    real(iter, kind, params, generator)
}

pub(crate) fn uniform_kernel(
    iter: &TensorIterator,
    from: f64,
    to: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    Elem::real(iter.dtype(0), "uniform_")?;
    real(iter, Distribution::Uniform, (from, to), generator)
}

pub(crate) fn normal_kernel(
    self_: &Tensor,
    mean: f64,
    std: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    Elem::real(self_.dtype(), "normal_")?;
    let iter = torch2rust_aten::TensorIteratorConfig::nullary_op(self_).build()?;
    real(&iter, Distribution::Normal, (mean, std), generator)
}

pub(crate) fn bernoulli_kernel(
    iter: &TensorIterator,
    p: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    real(iter, Distribution::Bernoulli, (p, 0.0), generator)
}

pub(crate) fn bernoulli_tensor_kernel(
    iter: &TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    Elem::real(iter.dtype(1), "bernoulli_")?;
    real(iter, Distribution::BernoulliTensor, (0.0, 0.0), generator)
}

pub(crate) fn random_kernel(
    iter: &TensorIterator,
    range: RandomRange,
    generator: Option<&Generator>,
) -> Result<()> {
    let elem = match range {
        RandomRange::FromTo { .. } => Elem::stored(iter.dtype(0), "random_")?,
        _ => Elem::computed(iter.dtype(0), "random_")?,
    };
    let (range, base) = match range {
        RandomRange::FromTo { range, base } => (range, base),
        // A range of 0 stands for all 2^64 numbers.
        RandomRange::Full => (0, 0),
        RandomRange::OfType => {
            let range = match iter.dtype(0) {
                ScalarType::Bool => 2,
                ScalarType::Byte => 1 << 8,
                ScalarType::Char => 1 << 7,
                ScalarType::Short => 1 << 15,
                ScalarType::Half => (1 << 11) + 1,
                ScalarType::BFloat16 => (1 << 8) + 1,
                ScalarType::Double => (1 << 53) + 1,
                ScalarType::Int => 1 << 31,
                ScalarType::Long => 1 << 63,
                // All integers that `f32` holds without a gap.
                _ => (1 << 24) + 1,
            };
            (range, 0)
        }
    };
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let threads = count.div_ceil(2);
    let counters = Counters::take(generator, device, threads.into())?;
    let kernel = Random::Integer { elem, rank: dims.rank() as u8, is_full: range == 0 };
    let locked = iter.lock()?;
    let memory = locked.guard().data_ptr(iter.meta(0).storage()?)?;
    let command = Command::new(&kernel, [threads.div_ceil(UNITS), 1, 1])
        .write(memory, dims.walks[0].start, u32::MAX)
        .u32s(counters.words())
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .i64(base)
        .i64(range as i64);
    queue(device)?.push(command)
}

pub(crate) fn randperm_kernel(out: &Tensor, generator: Option<&Generator>) -> Result<()> {
    let count = out.numel();
    torch_check!(count <= 1 << 31, "randperm of {count} numbers is too large for the GPU");
    if count == 0 {
        return Ok(());
    }
    let device = out.device();
    let blocks = ROUNDS.div_ceil(4) as u32;
    let counters = Counters::take(generator, device, blocks.into())?;
    let [seed_low, seed_high, low, high] = counters.words();
    let keys = (0..blocks).flat_map(|i| {
        let (low, carry) = low.overflowing_add(i);
        philox([low, high.wrapping_add(carry.into()), 0, 0], [seed_low, seed_high])
    });
    // With very few bits, the network could not make every permutation.
    let bits = ((count as u32).next_power_of_two().trailing_zeros()).max(8);
    let kernel = Random::Permutation { elem: Elem::stored(out.dtype(), "randperm")? };
    let operands = KernelOperands::new([(out, Access::Write)]);
    let locked = operands.lock()?;
    let meta = operands.meta(0);
    let start = meta.storage_offset() as usize * meta.itemsize();
    let command = Command::new(&kernel, [(count as u32).div_ceil(UNITS), 1, 1])
        .write(locked.guard().data_ptr(meta.storage()?)?, start, u32::MAX)
        .u32s(keys)
        .dims(&[count, meta.strides()[0]])
        .u32(bits.div_ceil(2));
    queue(device)?.push(command)
}

/// The weights are a private contiguous copy. Without replacement each thread owns
/// one row and marks selected categories negative. With replacement each output
/// has its own thread and the weights are read-only.
#[cube(launch_unchecked)]
fn multinomial_draw<F: Float>(
    weights: &mut [F],
    out: &mut [i64],
    words: Sequence<u32>,
    threads: u32,
    categories: u32,
    samples: u32,
    #[comptime] replacement: bool,
    #[comptime] wide: bool,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < threads {
        let row = if replacement { id / samples } else { id };
        let base = row * categories;
        let count = if replacement { 1u32.runtime() } else { samples };
        for i in 0..count {
            let pos = if replacement { id } else { id * samples + i };
            let (a, b, _, _) = random_words(&words, pos);
            let u = if wide { double_fraction::<F>(a, b) } else { F::cast_from(fraction(a)) };
            let mut largest = F::from_int(0);
            for j in 0..categories {
                let w = weights[(base + j) as usize];
                largest = select(w > largest, w, largest);
            }
            // Scaling by the largest remaining weight keeps the sum finite.
            let divisor = select(largest > F::from_int(0), largest, F::from_int(1));
            let mut total = F::from_int(0);
            for j in 0..categories {
                let w = weights[(base + j) as usize];
                if w > F::from_int(0) {
                    total += w / divisor;
                }
            }
            let target = u * total;
            let mut sum = F::from_int(0);
            let mut chosen = 0u32;
            for j in 0..categories {
                let w = weights[(base + j) as usize];
                if w > F::from_int(0) || (total == F::from_int(0) && w == F::from_int(0)) {
                    chosen = j;
                    sum += w / divisor;
                    if sum > target {
                        break;
                    }
                }
            }
            out[pos as usize] = i64::cast_from(chosen);
            if !replacement {
                weights[(base + chosen) as usize] = F::from_int(-1);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Multinomial(Elem, bool);

impl Kernel for Multinomial {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let settings = target.settings([UNITS, 1, 1]);
        let (device, properties) = target.properties();
        Box::new(multinomial_draw::MultinomialDraw::new(
            settings,
            device,
            properties,
            buffer(),
            buffer(),
            numbers(4),
            (),
            (),
            (),
            self.1,
            self.0 == Elem::F64,
            self.0.ty(),
        ))
    }
}

pub(crate) fn multinomial_kernel(
    weights: &Tensor,
    samples: i64,
    replacement: bool,
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<()> {
    let elem = Elem::real(weights.dtype(), "multinomial")?;
    let categories = weights.size(-1);
    let threads = if replacement { out.numel() } else { out.numel() / samples };
    torch_check!(
        weights.numel() <= i64::from(u32::MAX) && out.numel() <= i64::from(u32::MAX),
        "multinomial tensor too large for GPU"
    );
    let operands = KernelOperands::new([(weights, Access::Write), (out, Access::Write)]);
    let locked = operands.lock()?;
    let device = weights.device();
    let counters = Counters::take(generator, device, out.numel() as u64)?;
    let ptr = |n| locked.guard().data_ptr(operands.meta(n).storage()?);
    let kernel = Multinomial(elem, replacement);
    let command = Command::new(&kernel, [(threads as u32).div_ceil(UNITS), 1, 1])
        .write(ptr(0)?, 0, u32::MAX)
        .write(ptr(1)?, 0, u32::MAX)
        .u32s(counters.words())
        .u32(threads as u32)
        .u32(categories as u32)
        .u32(samples as u32);
    queue(device)?.push(command)
}

#[cube]
fn lgamma_nat_cube<F: Float>(k: F) -> F {
    if k < F::new(10.0_f32) {
        let mut fact = F::new(1.0_f32);
        let mut i = F::new(2.0_f32);
        while i <= k {
            fact *= i;
            i += F::new(1.0_f32);
        }
        fact.ln()
    } else {
        let x = k + F::new(1.0_f32);
        let inv = F::new(1.0_f32) / x;
        let inv2 = inv * inv;
        (x - F::new(0.5_f32)) * x.ln() - x
            + F::new(0.918_938_533_204_672_7_f32)
            + inv
                * (F::new(1.0_f32 / 12.0_f32)
                    + inv2
                        * (F::new(-1.0_f32 / 360.0_f32)
                            + inv2
                                * (F::new(1.0_f32 / 1260.0_f32)
                                    + inv2 * F::new(-1.0_f32 / 1680.0_f32))))
    }
}

#[cube]
fn next_uniform<F: Float>(
    words: &Sequence<u32>,
    thread: u32,
    step: u32,
    #[comptime] wide: bool,
) -> F {
    let (a, b, _, _) = random_words_step(words, thread, step);
    if wide { double_fraction::<F>(a, b) } else { F::cast_from(fraction(a)) }
}

#[cube]
fn next_two_uniforms<F: Float>(
    words: &Sequence<u32>,
    thread: u32,
    step: u32,
    #[comptime] wide: bool,
) -> (F, F) {
    let (a, b, c, d) = random_words_step(words, thread, step);
    if wide {
        (double_fraction::<F>(a, b), double_fraction::<F>(c, d))
    } else {
        (F::cast_from(fraction(a)), F::cast_from(fraction(b)))
    }
}

#[cube(launch_unchecked)]
fn poisson_draw<E: Numeric, F: Float>(
    out: &mut [E],
    rates: &[E],
    words: Sequence<u32>,
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    rate_strides: Sequence<u32>,
    #[comptime] wide: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let lambda = F::cast_from(rates[offset_of(id, &sizes, &rate_strides) as usize]);
        let mut result = F::new(0.0_f32);
        if lambda >= F::new(10.0_f32) {
            let slam = lambda.sqrt();
            let loglam = lambda.ln();
            let b = F::new(0.931_f32) + F::new(2.53_f32) * slam;
            let a = F::new(-0.059_f32) + F::new(0.02483_f32) * b;
            let invalpha = F::new(1.1239_f32) + F::new(1.1328_f32) / (b - F::new(3.4_f32));
            let vr = F::new(0.9277_f32) - F::new(3.6224_f32) / (b - F::new(2.0_f32));
            let mut step = 0u32;
            loop {
                let (u0, v) = next_two_uniforms::<F>(&words, id, step, wide);
                step += 1u32;
                let u = u0 - F::new(0.5_f32);
                let us = F::new(0.5_f32) - u.abs();
                let k = ((F::new(2.0_f32) * a / us + b) * u + lambda + F::new(0.43_f32)).floor();
                if us >= F::new(0.07_f32) && v <= vr {
                    result = k;
                    break;
                }
                if k >= F::new(0.0_f32) && !(us < F::new(0.013_f32) && v > us) {
                    let lhs = v.ln() + invalpha.ln() - (a / (us * us) + b).ln();
                    let rhs = -lambda + k * loglam - lgamma_nat_cube::<F>(k);
                    if lhs <= rhs {
                        result = k;
                        break;
                    }
                }
            }
        } else if lambda > F::new(0.0_f32) {
            let enlam = (-lambda).exp();
            let mut x = F::new(0.0_f32);
            let mut prod = F::new(1.0_f32);
            let mut step = 0u32;
            loop {
                let u = next_uniform::<F>(&words, id, step, wide);
                step += 1u32;
                prod *= u;
                if prod > enlam {
                    x += F::new(1.0_f32);
                } else {
                    result = x;
                    break;
                }
            }
        }
        let place = offset_of(id, &sizes, &out_strides);
        out[place as usize] = E::cast_from(result);
    }
}

#[cube]
fn stirling_tail_cube<F: Float>(k: F) -> F {
    if k < F::new(1.0_f32) {
        F::new(0.081_061_466_795_327_2_f32)
    } else if k < F::new(2.0_f32) {
        F::new(0.041_340_695_955_409_2_f32)
    } else if k < F::new(3.0_f32) {
        F::new(0.027_677_925_684_998_3_f32)
    } else if k < F::new(4.0_f32) {
        F::new(0.020_790_672_103_765_09_f32)
    } else if k < F::new(5.0_f32) {
        F::new(0.016_644_691_189_821_1_f32)
    } else if k < F::new(6.0_f32) {
        F::new(0.013_876_128_823_070_7_f32)
    } else if k < F::new(7.0_f32) {
        F::new(0.011_896_709_945_891_7_f32)
    } else if k < F::new(8.0_f32) {
        F::new(0.010_411_265_261_972_0_f32)
    } else if k < F::new(9.0_f32) {
        F::new(0.009_255_462_182_712_73_f32)
    } else if k < F::new(10.0_f32) {
        F::new(0.008_330_563_433_362_87_f32)
    } else {
        let kp1 = k + F::new(1.0_f32);
        let kp1sq = kp1 * kp1;
        (F::new(1.0_f32 / 12.0_f32)
            - (F::new(1.0_f32 / 360.0_f32) - F::new(1.0_f32 / 1260.0_f32) / kp1sq) / kp1sq)
            / kp1
    }
}

#[cube]
fn binomial_sample_cube<F: Float>(
    count: F,
    prob: F,
    words: &Sequence<u32>,
    id: u32,
    #[comptime] wide: bool,
) -> F {
    if count <= F::new(0.0_f32) || prob <= F::new(0.0_f32) {
        F::new(0.0_f32)
    } else if prob >= F::new(1.0_f32) {
        count
    } else if !(prob <= F::new(1.0_f32)) {
        // NaN
        prob
    } else {
        let flip = prob > F::new(0.5_f32);
        let p = select(flip, F::new(1.0_f32) - prob, prob);
        #[allow(unused_assignments)]
        let mut draw = F::new(0.0_f32);
        let mut step = 0u32;
        if count * p >= F::new(10.0_f32) {
            let stddev = (count * p * (F::new(1.0_f32) - p)).sqrt();
            let b = F::new(1.15_f32) + F::new(2.53_f32) * stddev;
            let a = F::new(-0.0873_f32) + F::new(0.0248_f32) * b + F::new(0.01_f32) * p;
            let c = count * p + F::new(0.5_f32);
            let v_r = F::new(0.92_f32) - F::new(4.2_f32) / b;
            let r = p / (F::new(1.0_f32) - p);
            let alpha = (F::new(2.83_f32) + F::new(5.1_f32) / b) * stddev;
            let m = ((count + F::new(1.0_f32)) * p).floor();
            loop {
                let (u0, v) = next_two_uniforms::<F>(words, id, step, wide);
                step += 1u32;
                let u = u0 - F::new(0.5_f32);
                let us = F::new(0.5_f32) - u.abs();
                let k = ((F::new(2.0_f32) * a / us + b) * u + c).floor();
                if k >= F::new(0.0_f32) && k <= count {
                    if us >= F::new(0.07_f32) && v <= v_r {
                        draw = k;
                        break;
                    }
                    let v_log = (v * alpha / (a / (us * us) + b)).ln();
                    let upperbound = (m + F::new(0.5_f32))
                        * ((m + F::new(1.0_f32)) / (r * (count - m + F::new(1.0_f32)))).ln()
                        + (count + F::new(1.0_f32))
                            * ((count - m + F::new(1.0_f32)) / (count - k + F::new(1.0_f32))).ln()
                        + (k + F::new(0.5_f32))
                            * (r * (count - k + F::new(1.0_f32)) / (k + F::new(1.0_f32))).ln()
                        + stirling_tail_cube::<F>(m)
                        + stirling_tail_cube::<F>(count - m)
                        - stirling_tail_cube::<F>(k)
                        - stirling_tail_cube::<F>(count - k);
                    if v_log <= upperbound {
                        draw = k;
                        break;
                    }
                }
            }
        } else {
            let logprob = (-p).log1p();
            let mut geom_sum = F::new(0.0_f32);
            let mut num_geom = F::new(0.0_f32);
            loop {
                let u = next_uniform::<F>(words, id, step, wide);
                step += 1u32;
                let u_pos = select(u == F::new(0.0_f32), F::new(5.960_464_5e-8_f32), u);
                let geom = (u_pos.ln() / logprob).ceil();
                geom_sum += geom;
                if geom_sum > count {
                    draw = num_geom;
                    break;
                }
                num_geom += F::new(1.0_f32);
            }
        }
        select(flip, count - draw, draw)
    }
}

#[cube(launch_unchecked)]
fn binomial_draw<E: Numeric, F: Float>(
    out: &mut [E],
    counts: &[E],
    probs: &[E],
    words: Sequence<u32>,
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    count_strides: Sequence<u32>,
    prob_strides: Sequence<u32>,
    #[comptime] wide: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let n = F::cast_from(counts[offset_of(id, &sizes, &count_strides) as usize]);
        let p = F::cast_from(probs[offset_of(id, &sizes, &prob_strides) as usize]);
        let sample = binomial_sample_cube::<F>(n, p, &words, id, wide);
        let place = offset_of(id, &sizes, &out_strides);
        out[place as usize] = E::cast_from(sample);
    }
}

#[cube(launch_unchecked)]
fn standard_gamma_draw<E: Numeric, F: Float>(
    out: &mut [E],
    alphas: &[E],
    words: Sequence<u32>,
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    alpha_strides: Sequence<u32>,
    min_positive: InputScalar,
    #[comptime] wide: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let mut alpha = F::cast_from(alphas[offset_of(id, &sizes, &alpha_strides) as usize]);
        let min_val = min_positive.get::<F>();
        let mut result = min_val;
        if alpha > F::new(0.0_f32) {
            let mut scale = F::new(1.0_f32);
            let mut step = 0u32;
            if alpha < F::new(1.0_f32) {
                let u = next_uniform::<F>(&words, id, step, wide);
                step += 1u32;
                scale *= (F::new(1.0_f32) - u).powf(F::new(1.0_f32) / alpha);
                alpha += F::new(1.0_f32);
            }
            let d = alpha - F::new(1.0_f32 / 3.0_f32);
            let c = F::new(1.0_f32) / (F::new(9.0_f32) * d).sqrt();
            loop {
                let (u1, u2) = next_two_uniforms::<F>(&words, id, step, wide);
                step += 1u32;
                let r = (F::new(-2.0_f32) * (F::new(1.0_f32) - u1).ln()).sqrt();
                let theta = F::new(std::f32::consts::TAU) * u2;
                let x = r * theta.cos();
                let y = F::new(1.0_f32) + c * x;
                if y > F::new(0.0_f32) {
                    let v = y * y * y;
                    let u = F::new(1.0_f32) - next_uniform::<F>(&words, id, step, wide);
                    step += 1u32;
                    let xx = x * x;
                    if u < F::new(1.0_f32) - F::new(0.0331_f32) * xx * xx
                        || u.ln() < F::new(0.5_f32) * xx + d * (F::new(1.0_f32) - v + v.ln())
                    {
                        let s = scale * d * v;
                        result = select(s > min_val, s, min_val);
                        break;
                    }
                }
            }
        }
        let place = offset_of(id, &sizes, &out_strides);
        out[place as usize] = E::cast_from(result);
    }
}

#[cube(launch_unchecked)]
fn dirichlet_normalize<E: Numeric, F: Float>(
    out: &mut [E],
    gamma: &[E],
    gamma_sum: &[E],
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    gamma_strides: Sequence<u32>,
    sum_strides: Sequence<u32>,
    min_positive: InputScalar,
    max_val: InputScalar,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let g = F::cast_from(gamma[offset_of(id, &sizes, &gamma_strides) as usize]);
        let s = F::cast_from(gamma_sum[offset_of(id, &sizes, &sum_strides) as usize]);
        let lo = min_positive.get::<F>();
        let hi = max_val.get::<F>();
        let ratio = g / s;
        let clamped = select(ratio < lo, lo, select(ratio > hi, hi, ratio));
        let place = offset_of(id, &sizes, &out_strides);
        out[place as usize] = E::cast_from(clamped);
    }
}

#[cube]
fn digamma_one_cube<F: Float>(x_in: F) -> F {
    let mut x = x_in;
    if x == F::new(0.0_f32) {
        F::new(1.0_f32) / F::new(0.0_f32)
    } else {
        let mut add = F::new(0.0_f32);
        let mut is_neg_int = false;
        if x < F::new(0.0_f32) {
            if x == x.floor() {
                is_neg_int = true;
            } else {
                let angle = F::new(std::f32::consts::PI) * x;
                add = -F::new(std::f32::consts::PI) * angle.cos() / angle.sin();
                x = F::new(1.0_f32) - x;
            }
        }
        if is_neg_int {
            F::new(1.0_f32) / F::new(0.0_f32)
        } else {
            let mut result = F::new(0.0_f32);
            while x < F::new(10.0_f32) {
                result -= F::new(1.0_f32) / x;
                x += F::new(1.0_f32);
            }
            if x == F::new(10.0_f32) {
                result + F::new(2.251_752_589_066_721_f32) + add
            } else {
                let mut y = F::new(0.0_f32);
                if x < F::new(1.0e17_f32) {
                    let z = F::new(1.0_f32) / (x * x);
                    let p = (((((F::new(8.333_333_333_333_333e-2_f32) * z
                        - F::new(2.109_279_609_279_609e-2_f32))
                        * z
                        + F::new(7.575_757_575_757_576e-3_f32))
                        * z
                        - F::new(4.166_666_666_666_667e-3_f32))
                        * z
                        + F::new(3.968_253_968_253_968e-3_f32))
                        * z
                        - F::new(8.333_333_333_333_333e-3_f32))
                        * z
                        + F::new(8.333_333_333_333_333e-2_f32);
                    y = z * p;
                }
                result + x.ln() - F::new(0.5_f32) / x - y + add
            }
        }
    }
}

#[cube(launch_unchecked)]
fn standard_gamma_grad_cube<E: Numeric, F: Float>(
    out: &mut [E],
    alphas: &[E],
    outputs: &[E],
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    alpha_strides: Sequence<u32>,
    output_strides: Sequence<u32>,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let alpha = F::cast_from(alphas[offset_of(id, &sizes, &alpha_strides) as usize]);
        let x = F::cast_from(outputs[offset_of(id, &sizes, &output_strides) as usize]);
        let res = if x < F::new(0.8_f32) {
            let mut numer = F::new(1.0_f32);
            let mut denom = alpha;
            let mut series1 = numer / denom;
            let mut series2 = numer / (denom * denom);
            #[unroll]
            for i in 1..6 {
                numer *= -x / F::from_int(i);
                denom += F::new(1.0_f32);
                series1 += numer / denom;
                series2 += numer / (denom * denom);
            }
            let pow_x_alpha = x.powf(alpha);
            let gamma_pdf = x.powf(alpha - F::new(1.0_f32)) * (-x).exp();
            let gamma_cdf = pow_x_alpha * series1;
            let gamma_cdf_alpha =
                (x.ln() - digamma_one_cube::<F>(alpha)) * gamma_cdf - pow_x_alpha * series2;
            let r = -gamma_cdf_alpha / gamma_pdf;
            select(r != r, F::new(0.0_f32), r)
        } else if alpha > F::new(8.0_f32) {
            if F::new(0.9_f32) * alpha <= x && x <= F::new(1.1_f32) * alpha {
                let numer_1 = F::new(1.0_f32)
                    + F::new(24.0_f32) * alpha * (F::new(1.0_f32) + F::new(12.0_f32) * alpha);
                let numer_2 = F::new(1440.0_f32) * (alpha * alpha)
                    + F::new(6.0_f32) * x * (F::new(53.0_f32) - F::new(120.0_f32) * x)
                    - F::new(65.0_f32) * x * x / alpha
                    + alpha * (F::new(107.0_f32) + F::new(3600.0_f32) * x);
                let denom = F::new(1_244_160.0_f32) * (alpha * alpha) * (alpha * alpha);
                numer_1 * numer_2 / denom
            } else {
                let denom = (F::new(8.0_f32) * alpha).sqrt();
                let term2 = denom / (alpha - x);
                let term3 = (x - alpha - alpha * (x / alpha).ln()).powf(F::new(-1.5_f32));
                let term23 = select(x < alpha, term2 - term3, term2 + term3);
                let term1 = (x / alpha).ln() * term23
                    - (F::new(2.0_f32) / alpha).sqrt() * (alpha + x) / ((alpha - x) * (alpha - x));
                let stirling = F::new(1.0_f32)
                    + F::new(1.0_f32) / (F::new(12.0_f32) * alpha)
                        * (F::new(1.0_f32) + F::new(1.0_f32) / (F::new(24.0_f32) * alpha));
                -stirling * x * term1 / denom
            }
        } else {
            let u = (x / alpha).ln();
            let v = alpha.ln();
            let c0 =
                F::new(0.16009398_f32) + u * (F::new(0.53487893_f32) + u * F::new(0.040121004_f32));
            let c1 = F::new(-0.094634809_f32)
                + u * (F::new(0.1298071_f32) + u * F::new(-0.0065914022_f32));
            let c2 = F::new(0.025146376_f32)
                + u * (F::new(0.065735949_f32) + u * F::new(-0.0026286047_f32));
            let c3 = F::new(-0.0030648343_f32)
                + u * (F::new(-0.0015649758_f32) + u * F::new(-0.0013441777_f32));
            let c4 = F::new(1.0_f32) + u * (F::new(0.16639465_f32) + u * F::new(0.017050642_f32));
            let c5 = F::new(0.32668115_f32)
                + u * (F::new(0.020070113_f32) + u * F::new(-0.0021309326_f32));
            let c6 = F::new(0.10406089_f32)
                + u * (F::new(-0.0035938915_f32) + u * F::new(0.00085092367_f32));
            let c7 = F::new(0.0014179084_f32)
                + u * (F::new(-0.00058392623_f32) + u * F::new(-1.5247877e-07_f32));
            let p = c0 + v * (c1 + v * (c2 + v * c3));
            let q = c4 + v * (c5 + v * (c6 + v * c7));
            (p / q).exp()
        };
        let place = offset_of(id, &sizes, &out_strides);
        out[place as usize] = E::cast_from(res);
    }
}

#[cube]
fn poly3<F: Float>(
    b: F,
    #[comptime] c0: f32,
    #[comptime] c1: f32,
    #[comptime] c2: f32,
    #[comptime] c3: f32,
) -> F {
    F::new(c0) + b * (F::new(c1) + b * (F::new(c2) + b * F::new(c3)))
}

#[cube(launch_unchecked)]
fn dirichlet_grad_cube<F: Float>(
    out: &mut [F],
    xs: &[F],
    alphas: &[F],
    totals: &[F],
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    x_strides: Sequence<u32>,
    alpha_strides: Sequence<u32>,
    total_strides: Sequence<u32>,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let x = xs[offset_of(id, &sizes, &x_strides) as usize];
        let alpha = alphas[offset_of(id, &sizes, &alpha_strides) as usize];
        let total = totals[offset_of(id, &sizes, &total_strides) as usize];
        let beta = total - alpha;
        let boundary = total * x * (F::new(1.0_f32) - x);
        let res = if x <= F::new(0.5_f32) && boundary < F::new(2.5_f32) {
            let factor =
                digamma_one_cube::<F>(alpha) - digamma_one_cube::<F>(alpha + beta) - x.ln();
            let mut numer = F::new(1.0_f32);
            let mut series = numer / alpha * (factor + F::new(1.0_f32) / alpha);
            #[unroll]
            for i in 1..11 {
                let ci = F::from_int(i);
                numer *= (ci - beta) * x / ci;
                let denom = alpha + ci;
                series += numer / denom * (factor + F::new(1.0_f32) / denom);
            }
            let r = x * (F::new(1.0_f32) - x).powf(-beta) * series;
            select(r != r, F::new(0.0_f32), r)
        } else if x >= F::new(0.5_f32) && boundary < F::new(0.75_f32) {
            let x1 = F::new(1.0_f32) - x;
            let factor = digamma_one_cube::<F>(beta + alpha) - digamma_one_cube::<F>(alpha);
            let mut numer = F::new(1.0_f32);
            let mut betas = F::new(1.0_f32);
            let mut dbetas = F::new(0.0_f32);
            let mut series = factor / beta;
            #[unroll]
            for i in 1..9 {
                let ci = F::from_int(i);
                numer *= -x1 / ci;
                dbetas = dbetas * (alpha - ci) + betas;
                betas *= alpha - ci;
                series += numer / (beta + ci) * (dbetas + factor * betas);
            }
            let r = -(F::new(1.0_f32) - x1).powf(F::new(1.0_f32) - alpha) * series;
            -select(r != r, F::new(0.0_f32), r)
        } else if alpha > F::new(6.0_f32) && beta > F::new(6.0_f32) {
            let mean = alpha / total;
            let std = (alpha * beta / (total + F::new(1.0_f32))).sqrt() / total;
            if mean - F::new(0.1_f32) * std <= x && x <= mean + F::new(0.1_f32) * std {
                let poly = F::new(47.0_f32) * x * (beta * beta) * (beta * beta)
                    + alpha
                        * ((F::new(43.0_f32)
                            + F::new(20.0_f32) * (F::new(16.0_f32) + F::new(27.0_f32) * beta) * x)
                            * (beta * beta)
                            * beta
                            + alpha
                                * (F::new(3.0_f32)
                                    * (F::new(59.0_f32) + F::new(180.0_f32) * beta
                                        - F::new(90.0_f32) * x)
                                    * (beta * beta)
                                    + alpha
                                        * ((F::new(453.0_f32)
                                            + F::new(1620.0_f32) * beta * (F::new(1.0_f32) - x)
                                            - F::new(455.0_f32) * x)
                                            * beta
                                            + alpha
                                                * (F::new(8.0_f32)
                                                    * (F::new(1.0_f32) - x)
                                                    * (F::new(135.0_f32) * beta
                                                        - F::new(11.0_f32))))));
                let prefactor_num = (F::new(1.0_f32) + F::new(12.0_f32) * alpha)
                    * (F::new(1.0_f32) + F::new(12.0_f32) * beta)
                    / (total * total);
                let prefactor_den = F::new(12960.0_f32)
                    * alpha
                    * alpha
                    * alpha
                    * beta
                    * beta
                    * (F::new(1.0_f32) + F::new(12.0_f32) * total);
                prefactor_num / (F::new(1.0_f32) - x) * poly / prefactor_den
            } else {
                let prefactor = -x / (F::new(2.0_f32) * alpha * beta / total).sqrt();
                let stirling = (F::new(1.0_f32)
                    + F::new(1.0_f32) / (F::new(12.0_f32) * alpha)
                    + F::new(1.0_f32) / (F::new(288.0_f32) * alpha * alpha))
                    * (F::new(1.0_f32)
                        + F::new(1.0_f32) / (F::new(12.0_f32) * beta)
                        + F::new(1.0_f32) / (F::new(288.0_f32) * beta * beta))
                    / (F::new(1.0_f32)
                        + F::new(1.0_f32) / (F::new(12.0_f32) * total)
                        + F::new(1.0_f32) / (F::new(288.0_f32) * total * total));
                let term1_num = F::new(2.0_f32) * (alpha * alpha) * (x - F::new(1.0_f32))
                    + alpha * beta * (x - F::new(1.0_f32))
                    - x * (beta * beta);
                let axbx = alpha * (x - F::new(1.0_f32)) + beta * x;
                let term1_den = (F::new(2.0_f32) * alpha / beta).sqrt()
                    * total.powf(F::new(1.5_f32))
                    * axbx
                    * axbx;
                let term1 = term1_num / term1_den;
                let term2 = F::new(0.5_f32) * (alpha / (total * x)).ln();
                let term3 = (F::new(8.0_f32) * alpha * beta / total).sqrt() / axbx;
                let term4_base = beta * (beta / (total * (F::new(1.0_f32) - x))).ln()
                    + alpha * (alpha / (total * x)).ln();
                let term4 = term4_base.powf(F::new(-1.5_f32));
                let term1234 = term1 + term2 * (term3 + select(x < mean, term4, -term4));
                stirling * prefactor * term1234
            }
        } else {
            let u = x.ln();
            let a = alpha.ln() - u;
            let b = total.ln() - a;
            let u2 = u * u;
            let a2 = a * a;
            let p =
                poly3::<F>(b, 1.0036682_f32, -0.010611075_f32, -0.065788835_f32, 0.012016429_f32)
                    + a * poly3::<F>(
                        b,
                        0.6336836_f32,
                        -0.35574326_f32,
                        0.054862518_f32,
                        -0.0014652811_f32,
                    )
                    + a2 * poly3::<F>(
                        b,
                        -0.03276232_f32,
                        0.0044741076_f32,
                        0.0024293547_f32,
                        -0.0001557569_f32,
                    )
                    + u * (poly3::<F>(
                        b,
                        0.22195038_f32,
                        -0.31876764_f32,
                        0.017999157_f32,
                        0.010748238_f32,
                    ) + a * poly3::<F>(
                        b,
                        -0.29512495_f32,
                        0.062199544_f32,
                        0.015355566_f32,
                        0.0015500771_f32,
                    ) + a2
                        * poly3::<F>(
                            b,
                            0.021553103_f32,
                            0.0041708318_f32,
                            0.0012924625_f32,
                            6.976601e-05_f32,
                        ))
                    + u2 * (poly3::<F>(
                        b,
                        -0.059808414_f32,
                        0.008441917_f32,
                        0.010856182_f32,
                        0.0023193926_f32,
                    ) + a * poly3::<F>(
                        b,
                        0.029114135_f32,
                        0.014002438_f32,
                        -0.0027218284_f32,
                        0.0007510412_f32,
                    ) + a2
                        * poly3::<F>(
                            b,
                            0.005900515_f32,
                            -0.0019365587_f32,
                            -9.495447e-06_f32,
                            5.3855586e-05_f32,
                        ));
            let q = poly3::<F>(b, 1.0_f32, -0.02924022_f32, -0.044383425_f32, 0.00728581_f32)
                + a * poly3::<F>(
                    b,
                    0.63575673_f32,
                    -0.34734568_f32,
                    0.054546565_f32,
                    -0.0024074776_f32,
                )
                + a2 * poly3::<F>(
                    b,
                    -0.033013225_f32,
                    0.0048452194_f32,
                    0.0023148058_f32,
                    -0.00023072482_f32,
                )
                + u * (poly3::<F>(
                    b,
                    0.59253204_f32,
                    -0.17576781_f32,
                    0.015059286_f32,
                    0.0005645153_f32,
                ) + a * poly3::<F>(
                    b,
                    0.10148159_f32,
                    -0.06589187_f32,
                    0.012728861_f32,
                    -0.0007316647_f32,
                ) + a2
                    * poly3::<F>(
                        b,
                        -0.007258482_f32,
                        0.0010961955_f32,
                        0.00039349943_f32,
                        -4.1270194e-05_f32,
                    ))
                + u2 * (poly3::<F>(
                    b,
                    0.06469649_f32,
                    -0.023670144_f32,
                    0.0029020965_f32,
                    -5.896963e-05_f32,
                ) + a * poly3::<F>(
                    b,
                    0.0019250081_f32,
                    -0.0028698093_f32,
                    0.0008000589_f32,
                    -6.0637133e-05_f32,
                ) + a2
                    * poly3::<F>(
                        b,
                        -0.00034774074_f32,
                        6.959756e-05_f32,
                        1.0972875e-05_f32,
                        -1.6509647e-06_f32,
                    ));
            let approx = x * (digamma_one_cube::<F>(total) - digamma_one_cube::<F>(alpha)) / beta;
            p / q * approx
        };
        let place = offset_of(id, &sizes, &out_strides);
        out[place as usize] = res;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExtraDist {
    Poisson { elem: Elem, float: Elem, rank: u8 },
    Binomial { elem: Elem, float: Elem, rank: u8 },
    StandardGamma { elem: Elem, float: Elem, rank: u8 },
    DirichletNorm { elem: Elem, float: Elem, rank: u8 },
    StandardGammaGrad { elem: Elem, float: Elem, rank: u8 },
    DirichletGrad { float: Elem, rank: u8 },
}

impl Kernel for ExtraDist {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        match self {
            ExtraDist::Poisson { elem, float, rank } => Box::new(poisson_draw::PoissonDraw::new(
                settings,
                device,
                properties,
                buffer(),
                buffer(),
                numbers(4),
                (),
                numbers((*rank).into()),
                numbers((*rank).into()),
                numbers((*rank).into()),
                *float == Elem::F64,
                elem.ty(),
                float.ty(),
            )),
            ExtraDist::Binomial { elem, float, rank } => {
                Box::new(binomial_draw::BinomialDraw::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    numbers(4),
                    (),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    *float == Elem::F64,
                    elem.ty(),
                    float.ty(),
                ))
            }
            ExtraDist::StandardGamma { elem, float, rank } => {
                Box::new(standard_gamma_draw::StandardGammaDraw::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    numbers(4),
                    (),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    crate::command::number(float.ty()),
                    *float == Elem::F64,
                    elem.ty(),
                    float.ty(),
                ))
            }
            ExtraDist::DirichletNorm { elem, float, rank } => {
                Box::new(dirichlet_normalize::DirichletNormalize::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    crate::command::number(float.ty()),
                    crate::command::number(float.ty()),
                    elem.ty(),
                    float.ty(),
                ))
            }
            ExtraDist::StandardGammaGrad { elem, float, rank } => {
                Box::new(standard_gamma_grad_cube::StandardGammaGradCube::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    elem.ty(),
                    float.ty(),
                ))
            }
            ExtraDist::DirichletGrad { float, rank } => {
                Box::new(dirichlet_grad_cube::DirichletGradCube::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    buffer(),
                    (),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    numbers((*rank).into()),
                    float.ty(),
                ))
            }
        }
    }
}

fn min_positive_for(dtype: ScalarType) -> f64 {
    match dtype {
        ScalarType::Half => f64::from(torch2rust_c10::f16::MIN_POSITIVE.to_f32()),
        ScalarType::BFloat16 => f64::from(torch2rust_c10::bf16::MIN_POSITIVE.to_f32()),
        ScalarType::Double => f64::MIN_POSITIVE,
        _ => f64::from(f32::MIN_POSITIVE),
    }
}

fn max_dirichlet_for(dtype: ScalarType) -> f64 {
    match dtype {
        ScalarType::Half => 1.0 - f64::from(torch2rust_c10::f16::EPSILON.to_f32()),
        ScalarType::BFloat16 => 1.0 - f64::from(torch2rust_c10::bf16::EPSILON.to_f32()),
        ScalarType::Double => 1.0 - f64::EPSILON,
        _ => 1.0 - f64::from(f32::EPSILON),
    }
}

pub(crate) fn poisson_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    let dtype = iter.dtype(0);
    let elem = Elem::real(dtype, "poisson")?;
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let counters = Counters::take(generator, device, count.into())?;
    let locked = iter.lock()?;
    let ptr = |n| locked.guard().data_ptr(iter.meta(n).storage()?);
    let kernel = ExtraDist::Poisson { elem, float, rank: dims.rank() as u8 };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(ptr(0)?, dims.walks[0].start, u32::MAX)
        .read(ptr(1)?, dims.walks[1].start, u32::MAX)
        .u32s(counters.words())
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[1].strides);
    queue(device)?.push(command)
}

pub(crate) fn binomial_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    let dtype = iter.dtype(0);
    let elem = Elem::real(dtype, "binomial")?;
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let counters = Counters::take(generator, device, count.into())?;
    let locked = iter.lock()?;
    let ptr = |n| locked.guard().data_ptr(iter.meta(n).storage()?);
    let kernel = ExtraDist::Binomial { elem, float, rank: dims.rank() as u8 };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(ptr(0)?, dims.walks[0].start, u32::MAX)
        .read(ptr(1)?, dims.walks[1].start, u32::MAX)
        .read(ptr(2)?, dims.walks[2].start, u32::MAX)
        .u32s(counters.words())
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[1].strides)
        .dims(&dims.walks[2].strides);
    queue(device)?.push(command)
}

pub(crate) fn standard_gamma_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    let dtype = iter.dtype(0);
    let elem = Elem::real(dtype, "_standard_gamma")?;
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let counters = Counters::take(generator, device, count.into())?;
    let locked = iter.lock()?;
    let ptr = |n| locked.guard().data_ptr(iter.meta(n).storage()?);
    let kernel = ExtraDist::StandardGamma { elem, float, rank: dims.rank() as u8 };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(ptr(0)?, dims.walks[0].start, u32::MAX)
        .read(ptr(1)?, dims.walks[1].start, u32::MAX)
        .u32s(counters.words())
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[1].strides)
        .real(float, min_positive_for(dtype));
    queue(device)?.push(command)
}

pub(crate) fn sample_dirichlet_kernel(
    alpha: &Tensor,
    ret: &Tensor,
    generator: Option<&Generator>,
) -> Result<()> {
    let dtype = ret.dtype();
    let gamma = torch2rust_aten::ops::empty_like::call(alpha, None, None, None, None, None)?;
    torch2rust_aten::TensorIteratorConfig::new()
        .add_output(&gamma)
        .add_const_input(alpha)
        .build()?
        .run(|iter| standard_gamma_kernel(iter, generator))?;
    let gamma_sum = torch2rust_aten::ops::sum_dim_intlist::call(&gamma, Some(&[-1]), true, None)?;
    torch2rust_aten::TensorIteratorConfig::new()
        .add_output(ret)
        .add_const_input(&gamma)
        .add_const_input(&gamma_sum)
        .build()?
        .run(|iter| {
            let elem = Elem::real(dtype, "_sample_dirichlet")?;
            let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
            let dims = loops(iter)?;
            let count = dims.numel() as u32;
            let device = iter.common_device();
            let locked = iter.lock()?;
            let ptr = |n| locked.guard().data_ptr(iter.meta(n).storage()?);
            let kernel = ExtraDist::DirichletNorm { elem, float, rank: dims.rank() as u8 };
            let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
                .write(ptr(0)?, dims.walks[0].start, u32::MAX)
                .read(ptr(1)?, dims.walks[1].start, u32::MAX)
                .read(ptr(2)?, dims.walks[2].start, u32::MAX)
                .u32(count)
                .dims(&dims.sizes)
                .dims(&dims.walks[0].strides)
                .dims(&dims.walks[1].strides)
                .dims(&dims.walks[2].strides)
                .real(float, min_positive_for(dtype))
                .real(float, max_dirichlet_for(dtype));
            queue(device)?.push(command)
        })
}

pub(crate) fn standard_gamma_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.dtype(0);
    let elem = Elem::real(dtype, "_standard_gamma_grad")?;
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let locked = iter.lock()?;
    let ptr = |n| locked.guard().data_ptr(iter.meta(n).storage()?);
    let kernel = ExtraDist::StandardGammaGrad { elem, float, rank: dims.rank() as u8 };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(ptr(0)?, dims.walks[0].start, u32::MAX)
        .read(ptr(1)?, dims.walks[1].start, u32::MAX)
        .read(ptr(2)?, dims.walks[2].start, u32::MAX)
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[1].strides)
        .dims(&dims.walks[2].strides);
    queue(device)?.push(command)
}

pub(crate) fn dirichlet_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.dtype(0);
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let locked = iter.lock()?;
    let ptr = |n| locked.guard().data_ptr(iter.meta(n).storage()?);
    let kernel = ExtraDist::DirichletGrad { float, rank: dims.rank() as u8 };
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(ptr(0)?, dims.walks[0].start, u32::MAX)
        .read(ptr(1)?, dims.walks[1].start, u32::MAX)
        .read(ptr(2)?, dims.walks[2].start, u32::MAX)
        .read(ptr(3)?, dims.walks[3].start, u32::MAX)
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[1].strides)
        .dims(&dims.walks[2].strides)
        .dims(&dims.walks[3].strides);
    queue(device)?.push(command)
}

#[cube(launch_unchecked)]
fn rrelu_with_noise_cube<E: Numeric, F: Float>(
    input: &[E],
    out: &mut [E],
    noise: &mut [E],
    words: Sequence<u32>,
    count: u32,
    lower: InputScalar,
    upper: InputScalar,
    #[comptime] wide: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let x = F::cast_from(input[id as usize]);
        let lo = lower.get::<F>();
        let hi = upper.get::<F>();
        let u = next_uniform::<F>(&words, id, 0u32, wide);
        let r = lo + (hi - lo) * u;
        if x <= F::new(0.0_f32) {
            out[id as usize] = E::cast_from(x * r);
            noise[id as usize] = E::cast_from(r);
        } else {
            out[id as usize] = E::cast_from(x);
            noise[id as usize] = E::cast_from(F::new(1.0_f32));
        }
    }
}

#[cube(launch_unchecked)]
fn fused_dropout_cube<E: Numeric, F: Float>(
    input: &[E],
    out: &mut [E],
    mask: &mut [u8],
    words: Sequence<u32>,
    count: u32,
    p: InputScalar,
    scale: InputScalar,
    #[comptime] wide: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let x = F::cast_from(input[id as usize]);
        let u = next_uniform::<F>(&words, id, 0u32, wide);
        let keep = u < p.get::<F>();
        mask[id as usize] = select(keep, 1u8, 0u8);
        out[id as usize] = E::cast_from(select(keep, x * scale.get::<F>(), F::new(0.0_f32)));
    }
}

#[cube(launch_unchecked)]
fn mem_eff_dropout_mask_cube(out: &mut [f32], words: Sequence<u32>, count: u32) {
    let id = ABSOLUTE_POS_X;
    if id < count {
        let (a, _, _, _) = random_words(&words, id);
        // Uniform in (0, 1], matching curand_uniform.
        let u = f32::cast_from(a) * 2.328_306_4e-10_f32 + 1.164_153_2e-10_f32;
        out[id as usize] = u;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum RreluDropout {
    Rrelu { elem: Elem, float: Elem },
    FusedDropout { elem: Elem, float: Elem },
    MemEffMask,
}

impl Kernel for RreluDropout {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        match self {
            RreluDropout::Rrelu { elem, float } => {
                Box::new(rrelu_with_noise_cube::RreluWithNoiseCube::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    numbers(4),
                    (),
                    crate::command::number(float.ty()),
                    crate::command::number(float.ty()),
                    *float == Elem::F64,
                    elem.ty(),
                    float.ty(),
                ))
            }
            RreluDropout::FusedDropout { elem, float } => {
                Box::new(fused_dropout_cube::FusedDropoutCube::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    buffer(),
                    numbers(4),
                    (),
                    crate::command::number(float.ty()),
                    crate::command::number(float.ty()),
                    *float == Elem::F64,
                    elem.ty(),
                    float.ty(),
                ))
            }
            RreluDropout::MemEffMask => {
                Box::new(mem_eff_dropout_mask_cube::MemEffDropoutMaskCube::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    numbers(4),
                    (),
                ))
            }
        }
    }
}

pub(crate) fn rrelu_with_noise_kernel(
    self_: &Tensor,
    noise: &Tensor,
    lower: f64,
    upper: f64,
    generator: Option<&Generator>,
    output: &Tensor,
) -> Result<()> {
    let dtype = self_.dtype();
    let elem = Elem::real(dtype, "rrelu_with_noise")?;
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let input = if self_.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous)
        && !self_.is_same(output)
        && !self_.is_same(noise)
    {
        self_.shallow_clone()
    } else {
        torch2rust_aten::ops::clone::call(self_, Some(torch2rust_c10::MemoryFormat::Contiguous))?
    };
    let tmp_out = if output.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) {
        output.shallow_clone()
    } else {
        torch2rust_aten::ops::empty_like::call(
            output,
            None,
            None,
            None,
            None,
            Some(torch2rust_c10::MemoryFormat::Contiguous),
        )?
    };
    let tmp_noise = if noise.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous)
        && !noise.is_same(&tmp_out)
    {
        noise.shallow_clone()
    } else {
        torch2rust_aten::ops::empty_like::call(
            noise,
            None,
            None,
            None,
            None,
            Some(torch2rust_c10::MemoryFormat::Contiguous),
        )?
    };
    let count = input.numel() as u32;
    let device = input.device();
    let counters = Counters::take(generator, device, count.into())?;
    {
        let operands = KernelOperands::new([
            (&input, Access::Read),
            (&tmp_out, Access::Write),
            (&tmp_noise, Access::Write),
        ]);
        let locked = operands.lock()?;
        let ptr = |n| locked.guard().data_ptr(operands.meta(n).storage()?);
        let kernel = RreluDropout::Rrelu { elem, float };
        let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
            .read(ptr(0)?, 0, u32::MAX)
            .write(ptr(1)?, 0, u32::MAX)
            .write(ptr(2)?, 0, u32::MAX)
            .u32s(counters.words())
            .u32(count)
            .real(float, lower)
            .real(float, upper);
        queue(device)?.push(command)?;
    }
    if !output.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) {
        torch2rust_aten::ops::copy_::call(output, &tmp_out, false)?;
    }
    if !noise.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) || noise.is_same(&tmp_out) {
        torch2rust_aten::ops::copy_::call(noise, &tmp_noise, false)?;
    }
    Ok(())
}

pub(crate) fn fused_dropout_kernel(
    self_: &Tensor,
    p: f64,
    generator: Option<&Generator>,
) -> Result<(Tensor, Tensor)> {
    torch_check!(
        (0.0..=1.0).contains(&p),
        "dropout probability has to be between 0 and 1, but got {p}"
    );
    if p == 0.0 {
        let out = torch2rust_aten::ops::zeros_like::call(self_, None, None, None, None, None)?;
        let mask = torch2rust_aten::ops::zeros_like::call(
            self_,
            Some(ScalarType::Byte),
            None,
            None,
            None,
            None,
        )?;
        return Ok((out, mask));
    }
    let dtype = self_.dtype();
    let elem = Elem::real(dtype, "_fused_dropout")?;
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let input =
        torch2rust_aten::ops::clone::call(self_, Some(torch2rust_c10::MemoryFormat::Contiguous))?;
    let out = torch2rust_aten::ops::empty_like::call(
        &input,
        None,
        None,
        None,
        None,
        Some(torch2rust_c10::MemoryFormat::Contiguous),
    )?;
    let mask = torch2rust_aten::ops::empty_like::call(
        &input,
        Some(ScalarType::Byte),
        None,
        None,
        None,
        Some(torch2rust_c10::MemoryFormat::Contiguous),
    )?;
    let count = input.numel() as u32;
    if count != 0 {
        let device = input.device();
        let counters = Counters::take(generator, device, count.into())?;
        let operands = KernelOperands::new([
            (&input, Access::Read),
            (&out, Access::Write),
            (&mask, Access::Write),
        ]);
        let locked = operands.lock()?;
        let ptr = |n| locked.guard().data_ptr(operands.meta(n).storage()?);
        let kernel = RreluDropout::FusedDropout { elem, float };
        let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
            .read(ptr(0)?, 0, u32::MAX)
            .write(ptr(1)?, 0, u32::MAX)
            .write(ptr(2)?, 0, u32::MAX)
            .u32s(counters.words())
            .u32(count)
            .real(float, p)
            .real(float, 1.0 / p);
        queue(device)?.push(command)?;
    }
    Ok((out, mask))
}

pub(crate) fn fill_mem_eff_dropout_mask_kernel(
    self_: &Tensor,
    _dropout_p: f64,
    seed: i64,
    offset: i64,
) -> Result<Tensor> {
    torch_check!(
        self_.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous),
        "_fill_mem_eff_dropout_mask_: tensor must be contiguous"
    );
    torch_check!(
        self_.dtype() == ScalarType::Float,
        "_fill_mem_eff_dropout_mask_: expected Float tensor"
    );
    torch_check!(self_.dim() == 4, "_fill_mem_eff_dropout_mask_: expected 4D tensor");
    let count = self_.numel() as u32;
    if count != 0 {
        let device = self_.device();
        let seed_u = seed as u64;
        let offset_u = offset as u64;
        let words =
            [seed_u as u32, (seed_u >> 32) as u32, offset_u as u32, (offset_u >> 32) as u32];
        let operands = KernelOperands::new([(self_, Access::Write)]);
        let locked = operands.lock()?;
        let ptr = locked.guard().data_ptr(operands.meta(0).storage()?)?;
        let kernel = RreluDropout::MemEffMask;
        let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
            .write(ptr, 0, u32::MAX)
            .u32s(words)
            .u32(count);
        queue(device)?.push(command)?;
    }
    Ok(self_.shallow_clone())
}

#[cube]
fn stateless_philox_4x32(seed: u64, offset: u64) -> (u32, u32, u32, u32) {
    let mut a = u32::cast_from(offset);
    let mut b = u32::cast_from(offset >> 32u64);
    let mut c = 0u32;
    let mut d = 0u32;
    let mut key_a = u32::cast_from(seed);
    let mut key_b = u32::cast_from(seed >> 32u64);
    #[unroll]
    for _ in 0..10 {
        let low_a = a * PHILOX_M_0;
        let high_a = a.mul_hi(PHILOX_M_0.runtime());
        let low_c = c * PHILOX_M_1;
        let high_c = c.mul_hi(PHILOX_M_1.runtime());
        a = high_c ^ b ^ key_a;
        c = high_a ^ d ^ key_b;
        b = low_c;
        d = low_a;
        key_a += PHILOX_W_0;
        key_b += PHILOX_W_1;
    }
    (a, b, c, d)
}

#[cube(launch_unchecked)]
fn philox_key_split_cube(input: &[u64], output: &mut [u64], num_keys: u32, num_splits: u32) {
    let tid = ABSOLUTE_POS_X;
    let total = num_keys * num_splits;
    if tid < total {
        let split_idx = tid / num_keys;
        let key_idx = tid % num_keys;
        let seed = input[(key_idx * 2u32) as usize];
        let offset = input[(key_idx * 2u32 + 1u32) as usize];
        let (rx, ry, rz, rw) = stateless_philox_4x32(seed, offset + u64::cast_from(split_idx));
        let out = (split_idx * num_keys + key_idx) * 2u32;
        output[out as usize] = u64::cast_from(rx) | (u64::cast_from(ry) << 32u64);
        output[(out + 1u32) as usize] = u64::cast_from(rz) | (u64::cast_from(rw) << 32u64);
    }
}

#[cube(launch_unchecked)]
fn philox_key_fold_in_cube(input: &[u64], output: &mut [u64], num_keys: u32, data: u64) {
    let idx = ABSOLUTE_POS_X;
    if idx < num_keys {
        let seed = input[(idx * 2u32) as usize];
        let offset = input[(idx * 2u32 + 1u32) as usize];
        let (rx, ry, rz, rw) = stateless_philox_4x32(seed, offset + data);
        output[(idx * 2u32) as usize] = u64::cast_from(rx) | (u64::cast_from(ry) << 32u64);
        output[(idx * 2u32 + 1u32) as usize] = u64::cast_from(rz) | (u64::cast_from(rw) << 32u64);
    }
}

#[cube(launch_unchecked)]
fn philox_dist_cube<E: Numeric, F: Float>(
    output: &mut [E],
    keys: &[u64],
    num_keys: u32,
    elems_per_key: u32,
    a: InputScalar,
    b: InputScalar,
    #[comptime] wide: bool,
    #[comptime] normal: bool,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let epc = if comptime![wide] { 2u32 } else { 4u32 };
    let chunks_per_key = (elems_per_key + epc - 1u32) / epc;
    let total = num_keys * chunks_per_key;
    let tid = ABSOLUTE_POS_X;
    if tid < total {
        let key_idx = tid / chunks_per_key;
        let chunk = tid % chunks_per_key;
        let seed = keys[(key_idx * 2u32) as usize];
        let offset = keys[(key_idx * 2u32 + 1u32) as usize];
        let (rx, ry, rz, rw) = stateless_philox_4x32(seed, offset + u64::cast_from(chunk));
        let p0 = a.get::<F>();
        let p1 = b.get::<F>();
        let base = key_idx * elems_per_key + chunk * epc;
        if comptime![wide] {
            let (v0, v1) = if comptime![normal] {
                let m = F::new(2.328_306_4e-10_f32);
                let u1 = F::cast_from(rx) * m + F::cast_from(ry) * m * m + m * m * F::new(0.5_f32);
                let u2 = F::cast_from(rz) * m + F::cast_from(rw) * m * m + m * m * F::new(0.5_f32);
                let r = (F::new(-2.0_f32) * u1.ln()).sqrt();
                let theta = F::new(std::f32::consts::TAU) * u2;
                (p0 + p1 * r * theta.cos(), p0 + p1 * r * theta.sin())
            } else {
                let u0 = double_fraction::<F>(rx, ry);
                let u1 = double_fraction::<F>(rz, rw);
                (p0 + (p1 - p0) * u0, p0 + (p1 - p0) * u1)
            };
            if chunk * 2u32 < elems_per_key {
                output[base as usize] = E::cast_from(v0);
            }
            if chunk * 2u32 + 1u32 < elems_per_key {
                output[(base + 1u32) as usize] = E::cast_from(v1);
            }
        } else {
            let (v0, v1, v2, v3) = if comptime![normal] {
                let m = F::new(2.328_306_4e-10_f32);
                let u1 = F::cast_from(rx) * m + m * F::new(0.5_f32);
                let u2 = F::cast_from(ry) * m + m * F::new(0.5_f32);
                let u3 = F::cast_from(rz) * m + m * F::new(0.5_f32);
                let u4 = F::cast_from(rw) * m + m * F::new(0.5_f32);
                let r1 = (F::new(-2.0_f32) * u1.ln()).sqrt();
                let r2 = (F::new(-2.0_f32) * u3.ln()).sqrt();
                let t1 = F::new(std::f32::consts::TAU) * u2;
                let t2 = F::new(std::f32::consts::TAU) * u4;
                (
                    p0 + p1 * r1 * t1.cos(),
                    p0 + p1 * r1 * t1.sin(),
                    p0 + p1 * r2 * t2.cos(),
                    p0 + p1 * r2 * t2.sin(),
                )
            } else {
                let u0 = F::cast_from(fraction(rx));
                let u1 = F::cast_from(fraction(ry));
                let u2 = F::cast_from(fraction(rz));
                let u3 = F::cast_from(fraction(rw));
                let range = p1 - p0;
                (p0 + range * u0, p0 + range * u1, p0 + range * u2, p0 + range * u3)
            };
            if chunk * 4u32 < elems_per_key {
                output[base as usize] = E::cast_from(v0);
            }
            if chunk * 4u32 + 1u32 < elems_per_key {
                output[(base + 1u32) as usize] = E::cast_from(v1);
            }
            if chunk * 4u32 + 2u32 < elems_per_key {
                output[(base + 2u32) as usize] = E::cast_from(v2);
            }
            if chunk * 4u32 + 3u32 < elems_per_key {
                output[(base + 3u32) as usize] = E::cast_from(v3);
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PhiloxOp {
    KeySplit,
    KeyFoldIn,
    Dist { elem: Elem, float: Elem, normal: bool },
}

impl Kernel for PhiloxOp {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let settings = target.settings([UNITS, 1, 1]);
        match self {
            PhiloxOp::KeySplit => Box::new(philox_key_split_cube::PhiloxKeySplitCube::new(
                settings,
                device,
                properties,
                buffer(),
                buffer(),
                (),
                (),
            )),
            PhiloxOp::KeyFoldIn => Box::new(philox_key_fold_in_cube::PhiloxKeyFoldInCube::new(
                settings,
                device,
                properties,
                buffer(),
                buffer(),
                (),
                (),
            )),
            PhiloxOp::Dist { elem, float, normal } => {
                Box::new(philox_dist_cube::PhiloxDistCube::new(
                    settings,
                    device,
                    properties,
                    buffer(),
                    buffer(),
                    (),
                    (),
                    crate::command::number(float.ty()),
                    crate::command::number(float.ty()),
                    *float == Elem::F64,
                    *normal,
                    elem.ty(),
                    float.ty(),
                ))
            }
        }
    }
}

pub(crate) fn philox_key_split_kernel(key: &Tensor, num_splits: i64) -> Result<Tensor> {
    torch_check!(
        key.dim() >= 1 && key.size(-1) == 2,
        "_philox_key_split: key must have shape (*batch, 2), got shape {:?}",
        key.sizes()
    );
    torch_check!(
        key.dtype() == ScalarType::UInt64,
        "_philox_key_split: key must have dtype uint64, got {}",
        key.dtype()
    );
    torch_check!(num_splits > 0, "_philox_key_split: num_splits must be positive, got {num_splits}");
    let mut output_sizes = vec![num_splits];
    output_sizes.extend_from_slice(&key.sizes());
    let output = torch2rust_aten::ops::empty::call(
        &output_sizes,
        Some(key.dtype()),
        None,
        Some(key.device()),
        None,
        None,
    )?;
    let num_keys = key.numel() / 2;
    if num_keys == 0 {
        return Ok(output);
    }
    let key_contig =
        torch2rust_aten::ops::clone::call(key, Some(torch2rust_c10::MemoryFormat::Contiguous))?;
    let total = (num_keys * num_splits) as u32;
    let device = key.device();
    let operands = KernelOperands::new([(&key_contig, Access::Read), (&output, Access::Write)]);
    let locked = operands.lock()?;
    let ptr = |n| locked.guard().data_ptr(operands.meta(n).storage()?);
    let command = Command::new(&PhiloxOp::KeySplit, [total.div_ceil(UNITS), 1, 1])
        .read(ptr(0)?, 0, u32::MAX)
        .write(ptr(1)?, 0, u32::MAX)
        .u32(num_keys as u32)
        .u32(num_splits as u32);
    queue(device)?.push(command)?;
    Ok(output)
}

pub(crate) fn philox_key_fold_in_kernel(key: &Tensor, data: i64) -> Result<Tensor> {
    torch_check!(
        key.dim() >= 1 && key.size(-1) == 2,
        "_philox_key_fold_in: key must have shape (*batch, 2), got shape {:?}",
        key.sizes()
    );
    torch_check!(
        key.dtype() == ScalarType::UInt64,
        "_philox_key_fold_in: key must have dtype uint64, got {}",
        key.dtype()
    );
    let output = torch2rust_aten::ops::empty_like::call(key, None, None, None, None, None)?;
    let num_keys = key.numel() / 2;
    if num_keys == 0 {
        return Ok(output);
    }
    let key_contig =
        torch2rust_aten::ops::clone::call(key, Some(torch2rust_c10::MemoryFormat::Contiguous))?;
    let device = key.device();
    let operands = KernelOperands::new([(&key_contig, Access::Read), (&output, Access::Write)]);
    let locked = operands.lock()?;
    let ptr = |n| locked.guard().data_ptr(operands.meta(n).storage()?);
    let command = Command::new(&PhiloxOp::KeyFoldIn, [(num_keys as u32).div_ceil(UNITS), 1, 1])
        .read(ptr(0)?, 0, u32::MAX)
        .write(ptr(1)?, 0, u32::MAX)
        .u32(num_keys as u32)
        .i64(data);
    queue(device)?.push(command)?;
    Ok(output)
}

fn philox_distribution_gpu(
    op_name: &str,
    self_: &Tensor,
    key: &Tensor,
    p0: f64,
    p1: f64,
    normal: bool,
) -> Result<Tensor> {
    torch_check!(
        self_.is_floating_point(),
        "{op_name}: self must be a floating point tensor, got {}",
        self_.dtype()
    );
    torch_check!(
        key.dtype() == ScalarType::UInt64,
        "{op_name}: key must have dtype uint64, got {}",
        key.dtype()
    );
    torch_check!(
        self_.device() == key.device(),
        "{op_name}: self and key must be on the same device, got {} and {}",
        self_.device(),
        key.device()
    );
    torch_check!(
        key.dim() >= 1 && key.size(-1) == 2,
        "{op_name}: key must have shape (2,) or (*batch, 2), got shape {:?}",
        key.sizes()
    );
    let (num_keys, elems_per_key, keys_flat) = if key.dim() == 1 {
        let kc =
            torch2rust_aten::ops::clone::call(key, Some(torch2rust_c10::MemoryFormat::Contiguous))?;
        (1_i64, self_.numel(), kc)
    } else {
        torch_check!(
            key.dim() == self_.dim() + 1,
            "{op_name}: batched key must have ndim == output ndim + 1, got key shape {:?} with output shape {:?}",
            key.sizes(),
            self_.sizes()
        );
        let self_sizes = self_.sizes();
        let key_sizes = key.sizes();
        let mut elems_per_key = 1_i64;
        let mut key_dims = self_sizes.len();
        for i in (0..self_sizes.len()).rev() {
            if key_sizes[i] != 1 {
                break;
            }
            elems_per_key *= self_sizes[i];
            key_dims -= 1;
        }
        let mut target_key_shape = self_sizes[..key_dims].to_vec();
        for _ in key_dims..self_sizes.len() {
            target_key_shape.push(1);
        }
        target_key_shape.push(2);
        let expanded = torch2rust_aten::ops::expand::call(key, &target_key_shape, false)?;
        let kc = torch2rust_aten::ops::clone::call(
            &expanded,
            Some(torch2rust_c10::MemoryFormat::Contiguous),
        )?;
        let num_keys = if elems_per_key == 0 { 0 } else { self_.numel() / elems_per_key };
        (num_keys, elems_per_key, kc)
    };
    if self_.numel() == 0 {
        return Ok(self_.shallow_clone());
    }
    let dtype = self_.dtype();
    let elem = Elem::real(dtype, op_name)?;
    let float = if dtype == ScalarType::Double { Elem::F64 } else { Elem::F32 };
    let epc = if float == Elem::F64 { 2_i64 } else { 4_i64 };
    let chunks_per_key = (elems_per_key + epc - 1) / epc;
    let total = (num_keys * chunks_per_key) as u32;
    let out = if self_.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) {
        self_.shallow_clone()
    } else {
        torch2rust_aten::ops::empty_like::call(
            self_,
            None,
            None,
            None,
            None,
            Some(torch2rust_c10::MemoryFormat::Contiguous),
        )?
    };
    {
        let device = self_.device();
        let operands = KernelOperands::new([(&out, Access::Write), (&keys_flat, Access::Read)]);
        let locked = operands.lock()?;
        let ptr = |n| locked.guard().data_ptr(operands.meta(n).storage()?);
        let kernel = PhiloxOp::Dist { elem, float, normal };
        let command = Command::new(&kernel, [total.div_ceil(UNITS), 1, 1])
            .write(ptr(0)?, 0, u32::MAX)
            .read(ptr(1)?, 0, u32::MAX)
            .u32(num_keys as u32)
            .u32(elems_per_key as u32)
            .real(float, p0)
            .real(float, p1);
        queue(device)?.push(command)?;
    }
    if !self_.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) {
        torch2rust_aten::ops::copy_::call(self_, &out, false)?;
    }
    Ok(self_.shallow_clone())
}

pub(crate) fn philox_uniform_kernel(
    self_: &Tensor,
    key: &Tensor,
    low: f64,
    high: f64,
) -> Result<Tensor> {
    philox_distribution_gpu("_philox_uniform_", self_, key, low, high, false)
}

pub(crate) fn philox_normal_kernel(
    self_: &Tensor,
    key: &Tensor,
    mean: f64,
    std: f64,
) -> Result<Tensor> {
    philox_distribution_gpu("_philox_normal_", self_, key, mean, std, true)
}
