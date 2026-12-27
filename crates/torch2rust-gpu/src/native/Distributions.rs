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
use super::bessel::horner;
use super::elem::{Elem, is_nan};
use super::loops::{UNITS, elementwise, operations};
use crate::command::{Command, Kernel, Target, buffer, numbers};
use crate::generator::{Counters, PHILOX_M, PHILOX_W, philox};
use crate::stream::queue;
use cubecl::prelude::*;
use torch2rust_aten::native::distributions::{
    DIGAMMA_SERIES, DIRICHLET_GRAD, RandomRange, STANDARD_GAMMA_GRAD, STIRLING_TAIL,
};
use torch2rust_aten::{Generator, KernelOperands, Tensor, TensorIterator};
use torch2rust_c10::{Access, Result, Scalar, ScalarType, bf16, f16, torch_check};

/// Four random words for a counter and per-thread step.
#[cube]
pub(super) fn random_words_step(words: &Sequence<u32>, thread: u32, step: u32) -> (u32, u32, u32, u32) {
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

/// Distributions whose parameters come from tensors, and which take a varying count of random numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Law {
    /// The rate.
    Poisson,
    /// The count and the probability.
    Binomial,
    /// The shape.
    Gamma,
}

/// Two uniform numbers for a step of a thread.
#[cube]
fn two_fractions<F: Float>(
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

/// `stirling_approx_tail`: what an approximation of `ln(k!)` lacks.
#[allow(clippy::needless_range_loop)]
#[cube]
fn stirling_tail<F: Float>(k: F) -> F {
    let one = F::from_int(1);
    let next = k + one;
    let square = next * next;
    let mut tail = (F::cast_from(1.0_f64 / 12.0)
        - (F::cast_from(1.0_f64 / 360.0) - F::cast_from(1.0_f64 / 1260.0) / square) / square)
        / next;
    #[unroll]
    for i in 0..comptime!(STIRLING_TAIL.len()) {
        tail = select(k == F::from_int(i as i64), F::cast_from(comptime!(STIRLING_TAIL[i])), tail);
    }
    tail
}

/// `t - ln(1 + t)`, exact for small `t` as well.
#[cube]
fn above_log1p<F: Float>(t: F) -> F {
    let s = t / (F::from_int(2) + t);
    let square = s * s;
    let mut series = F::from_int(0);
    #[unroll]
    for i in 0..10 {
        series = series * square + F::from_int(1) / F::from_int(comptime!(21 - 2 * i));
    }
    let small = t * s - F::from_int(2) * s * square * series;
    select(s.abs() < F::new(0.25_f32), small, t - t.log1p())
}

/// Like `sample_poisson` for the CPU. The logarithm of the probability is arranged so that its large
/// parts cancel before `f32` rounds them.
#[cube]
fn poisson_sample<F: Float>(
    rate: F,
    words: &Sequence<u32>,
    thread: u32,
    #[comptime] wide: bool,
) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let two = F::from_int(2);
    let half = F::new(0.5_f32);
    let mut result = rate;
    let mut step = 0u32;
    if rate >= F::from_int(10) && rate < F::new(f32::INFINITY) {
        let b = F::cast_from(0.931_f64) + F::cast_from(2.53_f64) * rate.sqrt();
        let a = F::cast_from(-0.059_f64) + F::cast_from(0.02483_f64) * b;
        let log_inv_alpha =
            (F::cast_from(1.1239_f64) + F::cast_from(1.1328_f64) / (b - F::cast_from(3.4_f64))).ln();
        let vr = F::cast_from(0.9277_f64) - F::cast_from(3.6224_f64) / (b - two);
        loop {
            let (first, v) = two_fractions::<F>(words, thread, step, wide);
            step += 1u32;
            let u = first - half;
            let us = half - u.abs();
            let k = ((two * a / us + b) * u + rate + F::cast_from(0.43_f64)).floor();
            if us >= F::cast_from(0.07_f64) && v <= vr {
                result = k;
                break;
            }
            if k >= zero && (us >= F::cast_from(0.013_f64) || v <= us) {
                let next = k + one;
                let t = (rate - next) / next;
                let log_probability = -next * above_log1p::<F>(t)
                    - t.log1p()
                    - half * (F::cast_from(core::f64::consts::TAU) * next).ln()
                    - stirling_tail::<F>(k);
                if v.ln() + log_inv_alpha - (a / (us * us) + b).ln() <= log_probability {
                    result = k;
                    break;
                }
            }
        }
    } else if rate > zero && rate < F::from_int(10) {
        let limit = (-rate).exp();
        let mut product = one;
        let mut count = zero;
        loop {
            let (u, _) = two_fractions::<F>(words, thread, step, wide);
            step += 1u32;
            product *= u;
            if product <= limit {
                result = count;
                break;
            }
            count += one;
        }
    }
    result
}

/// `btrs` for `count * p >= 10`.
#[allow(unused_assignments)]
#[cube]
fn binomial_by_rejection<F: Float>(
    count: F,
    p: F,
    words: &Sequence<u32>,
    thread: u32,
    #[comptime] wide: bool,
) -> F {
    let one = F::from_int(1);
    let half = F::new(0.5_f32);
    let deviation = (count * p * (one - p)).sqrt();
    let b = F::cast_from(1.15_f64) + F::cast_from(2.53_f64) * deviation;
    let a =
        F::cast_from(-0.0873_f64) + F::cast_from(0.0248_f64) * b + F::cast_from(0.01_f64) * p;
    let c = count * p + half;
    let vr = F::cast_from(0.92_f64) - F::cast_from(4.2_f64) / b;
    let r = p / (one - p);
    let alpha = (F::cast_from(2.83_f64) + F::cast_from(5.1_f64) / b) * deviation;
    let m = ((count + one) * p).floor();
    let mut result = count;
    let mut step = 0u32;
    loop {
        let (first, v) = two_fractions::<F>(words, thread, step, wide);
        step += 1u32;
        let u = first - half;
        let us = half - u.abs();
        let k = ((F::from_int(2) * a / us + b) * u + c).floor();
        if k >= F::from_int(0) && k <= count {
            if us >= F::cast_from(0.07_f64) && v <= vr {
                result = k;
                break;
            }
            let rest = count - k + one;
            let bound = (m + half) * ((m + one) / (r * (count - m + one))).ln()
                + (count + one) * ((count - m + one) / rest).ln()
                + (k + half) * (r * rest / (k + one)).ln()
                + stirling_tail::<F>(m)
                + stirling_tail::<F>(count - m)
                - stirling_tail::<F>(k)
                - stirling_tail::<F>(count - k);
            if (v * alpha / (a / (us * us) + b)).ln() <= bound {
                result = k;
                break;
            }
        }
    }
    result
}

/// `binomial_inversion` for `count * p < 10`.
#[cube]
fn binomial_by_inversion<F: Float>(
    count: F,
    p: F,
    words: &Sequence<u32>,
    thread: u32,
    #[comptime] wide: bool,
) -> F {
    let log_failure = (-p).log1p();
    let mut sum = F::from_int(0);
    let mut successes = F::from_int(0);
    let mut step = 0u32;
    loop {
        let (u, _) = two_fractions::<F>(words, thread, step, wide);
        step += 1u32;
        // The logarithm of 0 would be infinite, and the trials are over in any case.
        if u == F::from_int(0) {
            break;
        }
        sum += (u.ln() / log_failure).ceil();
        if sum > count {
            break;
        }
        successes += F::from_int(1);
    }
    successes
}

#[cube]
fn binomial_sample<F: Float>(
    count: F,
    probability: F,
    words: &Sequence<u32>,
    thread: u32,
    #[comptime] wide: bool,
) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    if count <= zero || probability <= zero {
        zero
    } else if probability >= one || count == F::new(f32::INFINITY) {
        count
    } else if is_nan::<F>(count) || is_nan::<F>(probability) {
        F::new(f32::NAN)
    } else {
        let is_likely = probability > F::new(0.5_f32);
        let p = select(is_likely, one - probability, probability);
        let draw = if count * p >= F::from_int(10) {
            binomial_by_rejection::<F>(count, p, words, thread, wide)
        } else {
            binomial_by_inversion::<F>(count, p, words, thread, wide)
        };
        select(is_likely, count - draw, draw)
    }
}

/// `sample_gamma`.
#[cube]
fn gamma_sample<F: Float>(
    shape: F,
    words: &Sequence<u32>,
    thread: u32,
    #[comptime] wide: bool,
) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let mut scale = one;
    let mut step = 0u32;
    let mut alpha = shape;
    if shape < one {
        let (u, _) = two_fractions::<F>(words, thread, step, wide);
        step += 1u32;
        scale = (one - u).powf(one / shape);
        alpha += one;
    }
    let d = alpha - F::new(1.0_f32 / 3.0);
    let mut result = F::new(f32::NAN);
    if shape == zero {
        result = zero;
    } else if d >= zero {
        let c = one / (F::from_int(9) * d).sqrt();
        loop {
            let (first, second) = two_fractions::<F>(words, thread, step, wide);
            let (third, _) = two_fractions::<F>(words, thread, step + 1u32, wide);
            step += 2u32;
            let distance = (F::from_int(-2) * (one - first).ln()).sqrt();
            let x = distance * (F::cast_from(core::f64::consts::TAU) * second).cos();
            let y = one + c * x;
            if y > zero {
                let v = y * y * y;
                let u = one - third;
                let square = x * x;
                if u < one - F::new(0.0331_f32) * square * square
                    || u.ln() < F::new(0.5_f32) * square + d * (one - v + v.ln())
                {
                    result = scale * d * v;
                    break;
                }
            }
        }
    }
    result
}

/// Each thread writes one element.
#[cube(launch_unchecked)]
fn random_from_inputs<E: Numeric, F: Float>(
    out: &mut [E],
    first: &[E],
    second: &[E],
    words: Sequence<u32>,
    count: u32,
    sizes: Sequence<u32>,
    out_strides: Sequence<u32>,
    first_strides: Sequence<u32>,
    second_strides: Sequence<u32>,
    smallest: InputScalar,
    #[comptime] wide: bool,
    #[comptime] law: Law,
    #[define(E)] _e: ElemType,
    #[define(F)] _f: ElemType,
) {
    let thread = ABSOLUTE_POS_X;
    if thread < count {
        let a = F::cast_from(first[offset_of(thread, &sizes, &first_strides) as usize]);
        let sample = if comptime![law == Law::Poisson] {
            poisson_sample::<F>(a, &words, thread, wide)
        } else if comptime![law == Law::Binomial] {
            let b = F::cast_from(second[offset_of(thread, &sizes, &second_strides) as usize]);
            binomial_sample::<F>(a, b, &words, thread, wide)
        } else {
            let sample = gamma_sample::<F>(a, &words, thread, wide);
            let smallest = smallest.get::<F>();
            select(sample < smallest, smallest, sample)
        };
        out[offset_of(thread, &sizes, &out_strides) as usize] = E::cast_from(sample);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct FromInputs {
    elem: Elem,
    rank: u8,
    law: Law,
}

impl Kernel for FromInputs {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        let float = self.elem.opmath();
        let rank = self.rank.into();
        Box::new(random_from_inputs::RandomFromInputs::new(
            target.settings([UNITS, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            numbers(4),
            (),
            numbers(rank),
            numbers(rank),
            numbers(rank),
            numbers(rank),
            crate::command::number(float.ty()),
            float == Elem::F64,
            self.law,
            self.elem.ty(),
            float.ty(),
        ))
    }
}

fn from_inputs(iter: &TensorIterator, law: Law, generator: Option<&Generator>) -> Result<()> {
    let elem = Elem::real(iter.dtype(0), "random")?;
    let dims = loops(iter)?;
    let count = dims.numel() as u32;
    let device = iter.common_device();
    let counters = Counters::take(generator, device, count.into())?;
    let kernel = FromInputs { elem, rank: dims.rank() as u8, law };
    let locked = iter.lock()?;
    let memory = |arg: usize| locked.guard().data_ptr(iter.meta(arg).storage()?);
    let second = iter.ntensors() - 1;
    let command = Command::new(&kernel, [count.div_ceil(UNITS), 1, 1])
        .write(memory(0)?, dims.walks[0].start, u32::MAX)
        .read(memory(1)?, dims.walks[1].start, u32::MAX)
        .read(memory(second)?, dims.walks[second].start, u32::MAX)
        .u32s(counters.words())
        .u32(count)
        .dims(&dims.sizes)
        .dims(&dims.walks[0].strides)
        .dims(&dims.walks[1].strides)
        .dims(&dims.walks[second].strides)
        .real(elem.opmath(), smallest_normal(iter.dtype(0)));
    queue(device)?.push(command)
}

fn smallest_normal(dtype: ScalarType) -> f64 {
    match dtype {
        ScalarType::Half => f16::MIN_POSITIVE.into(),
        ScalarType::BFloat16 => bf16::MIN_POSITIVE.into(),
        ScalarType::Double => f64::MIN_POSITIVE,
        _ => f32::MIN_POSITIVE.into(),
    }
}

fn epsilon(dtype: ScalarType) -> f64 {
    match dtype {
        ScalarType::Half => f16::EPSILON.into(),
        ScalarType::BFloat16 => bf16::EPSILON.into(),
        ScalarType::Double => f64::EPSILON,
        _ => f32::EPSILON.into(),
    }
}

/// The caller has checked the rates.
pub(crate) fn poisson_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    from_inputs(iter, Law::Poisson, generator)
}

pub(crate) fn binomial_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    from_inputs(iter, Law::Binomial, generator)
}

pub(crate) fn standard_gamma_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    from_inputs(iter, Law::Gamma, generator)
}

operations! {
    Gradient {
        StandardGammaGrad => standard_gamma_grad(alpha, x),
        DirichletGrad => dirichlet_grad(x, alpha, total),
        DirichletRatio => ratio_between(gamma, sum, smallest, largest),
    }
}

pub(crate) fn standard_gamma_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    let elem = Elem::real(iter.dtype(0), "_standard_gamma_grad")?;
    elementwise(iter, elem, Gradient::StandardGammaGrad, &[])
}

pub(crate) fn dirichlet_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    let elem = Elem::real(iter.dtype(0), "_dirichlet_grad")?;
    elementwise(iter, elem, Gradient::DirichletGrad, &[])
}

pub(crate) fn dirichlet_ratio_kernel(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.dtype(0);
    let elem = Elem::real(dtype, "_sample_dirichlet")?;
    let bounds = [smallest_normal(dtype), 1.0 - epsilon(dtype)].map(Scalar::Double);
    elementwise(iter, elem, Gradient::DirichletRatio, &bounds)
}

#[cube]
fn ratio_between<F: Float>(gamma: F, sum: F, smallest: F, largest: F) -> F {
    let ratio = gamma / sum;
    select(ratio < smallest, smallest, select(ratio > largest, largest, ratio))
}

/// `digamma_one`, which is positive infinity where the digamma function has a pole.
#[cube]
fn digamma_one<F: Float>(input: F) -> F {
    let zero = F::from_int(0);
    let one = F::from_int(1);
    let pi = F::cast_from(core::f64::consts::PI);
    let is_negative = input < zero;
    let mut x = select(is_negative, one - input, input);
    let mut result = select(is_negative, -pi / (pi * input).tan(), zero);
    while x < F::from_int(10) {
        result -= one / x;
        x += one;
    }
    let z = one / (x * x);
    result += x.ln() - F::new(0.5_f32) / x - z * horner::<F>(z, DIGAMMA_SERIES);
    let is_pole = input <= zero && input == input.floor();
    select(is_pole, F::new(f32::INFINITY), result)
}

/// `standard_gamma_grad_one`.
#[allow(clippy::needless_range_loop)]
#[cube]
fn standard_gamma_grad<F: Float>(alpha: F, x: F) -> F {
    let one = F::from_int(1);
    let two = F::from_int(2);
    if x < F::new(0.8_f32) {
        // A Taylor series for small x.
        let mut numer = one;
        let mut denom = alpha;
        let mut series1 = numer / denom;
        let mut series2 = numer / (denom * denom);
        #[unroll]
        for i in 1..6 {
            numer *= -x / F::from_int(i);
            denom += one;
            series1 += numer / denom;
            series2 += numer / (denom * denom);
        }
        let power = x.powf(alpha);
        let pdf = x.powf(alpha - one) * (-x).exp();
        let cdf_by_alpha =
            (x.ln() - digamma_one::<F>(alpha)) * (power * series1) - power * series2;
        let result = -cdf_by_alpha / pdf;
        select(is_nan::<F>(result), F::from_int(0), result)
    } else if alpha > F::from_int(8) {
        // A Rice saddle point expansion for large alpha.
        if F::new(0.9_f32) * alpha <= x && x <= F::new(1.1_f32) * alpha {
            let numer_1 = one + F::from_int(24) * alpha * (one + F::from_int(12) * alpha);
            let numer_2 = F::from_int(1440) * (alpha * alpha)
                + F::from_int(6) * x * (F::from_int(53) - F::from_int(120) * x)
                - F::from_int(65) * x * x / alpha
                + alpha * (F::from_int(107) + F::from_int(3600) * x);
            let square = alpha * alpha;
            // Divided in steps, because the fourth power of a large alpha exceeds `f32`.
            numer_1 / square * (numer_2 / (F::from_int(1_244_160) * square))
        } else {
            let denom = (F::from_int(8) * alpha).sqrt();
            let term2 = denom / (alpha - x);
            let log = (x / alpha).ln();
            let term3 = (x - alpha - alpha * log).powf(F::new(-1.5_f32));
            let term23 = select(x < alpha, term2 - term3, term2 + term3);
            let term1 = log * term23
                - (two / alpha).sqrt() * (alpha + x) / ((alpha - x) * (alpha - x));
            let stirling = one
                + one / (F::from_int(12) * alpha) * (one + one / (F::from_int(24) * alpha));
            -stirling * (x * term1) / denom
        }
    } else {
        // A rational function of two variables.
        let u = (x / alpha).ln();
        let v = alpha.ln();
        let mut p = F::from_int(0);
        let mut q = F::from_int(0);
        #[unroll]
        for i in 0..4 {
            p = p * v + gamma_grad_coefficient::<F>(u, comptime!(3 - i as usize));
            q = q * v + gamma_grad_coefficient::<F>(u, comptime!(7 - i as usize));
        }
        (p / q).exp()
    }
}

#[cube]
fn gamma_grad_coefficient<F: Float>(u: F, #[comptime] i: usize) -> F {
    F::cast_from(comptime!(STANDARD_GAMMA_GRAD[0][i]))
        + u * (F::cast_from(comptime!(STANDARD_GAMMA_GRAD[1][i]))
            + u * F::cast_from(comptime!(STANDARD_GAMMA_GRAD[2][i])))
}

/// `dirichlet_grad_one`.
#[cube]
fn dirichlet_grad<F: Float>(x: F, alpha: F, total: F) -> F {
    let one = F::from_int(1);
    let half = F::new(0.5_f32);
    let beta = total - alpha;
    let boundary = total * x * (one - x);
    if x <= half && boundary < F::new(2.5_f32) {
        beta_grad_alpha_small::<F>(x, alpha, beta)
    } else if x >= half && boundary < F::new(0.75_f32) {
        -beta_grad_beta_small::<F>(one - x, beta, alpha)
    } else if alpha > F::from_int(6) && beta > F::from_int(6) {
        beta_grad_alpha_mid::<F>(x, alpha, beta)
    } else {
        // A rational correction to an analytic approximation.
        let u = x.ln();
        let a = alpha.ln() - u;
        let b = total.ln() - a;
        let p = dirichlet_grad_polynomial::<F>(u, a, b, 0usize);
        let q = dirichlet_grad_polynomial::<F>(u, a, b, 1usize);
        p / q * (x * (digamma_one::<F>(total) - digamma_one::<F>(alpha)) / beta)
    }
}

#[cube]
fn dirichlet_grad_polynomial<F: Float>(u: F, a: F, b: F, #[comptime] part: usize) -> F {
    let mut sum = F::from_int(0);
    #[unroll]
    for i in 0..3 {
        let mut by_a = F::from_int(0);
        #[unroll]
        for j in 0..3 {
            let mut by_b = F::from_int(0);
            #[unroll]
            for k in 0..4 {
                by_b = by_b * b
                    + F::cast_from(comptime!(DIRICHLET_GRAD[part][2 - i][2 - j][3 - k]));
            }
            by_a = by_a * a + by_b;
        }
        sum = sum * u + by_a;
    }
    sum
}

/// By alpha, for x close to 0, from a Taylor series.
#[cube]
fn beta_grad_alpha_small<F: Float>(x: F, alpha: F, beta: F) -> F {
    let one = F::from_int(1);
    let factor = digamma_one::<F>(alpha) - digamma_one::<F>(alpha + beta) - x.ln();
    let mut numer = one;
    let mut series = numer / alpha * (factor + one / alpha);
    #[unroll]
    for i in 1..11 {
        let i = F::from_int(i);
        numer *= (i - beta) * x / i;
        let denom = alpha + i;
        series += numer / denom * (factor + one / denom);
    }
    let result = x * (one - x).powf(-beta) * series;
    select(is_nan::<F>(result), F::from_int(0), result)
}

/// By beta, for x close to 0, from a Taylor series.
#[cube]
fn beta_grad_beta_small<F: Float>(x: F, alpha: F, beta: F) -> F {
    let one = F::from_int(1);
    let factor = digamma_one::<F>(alpha + beta) - digamma_one::<F>(beta);
    let mut numer = one;
    let mut betas = one;
    let mut dbetas = F::from_int(0);
    let mut series = factor / alpha;
    #[unroll]
    for i in 1..9 {
        let i = F::from_int(i);
        numer *= -x / i;
        dbetas = dbetas * (beta - i) + betas;
        betas *= beta - i;
        series += numer / (alpha + i) * (dbetas + factor * betas);
    }
    let result = -(one - x).powf(one - beta) * series;
    select(is_nan::<F>(result), F::from_int(0), result)
}

/// By alpha, for large alpha and beta, from a Rice saddle point expansion.
#[cube]
fn beta_grad_alpha_mid<F: Float>(x: F, alpha: F, beta: F) -> F {
    let one = F::from_int(1);
    let total = alpha + beta;
    let mean = alpha / total;
    let deviation = (alpha * beta / (total + one)).sqrt() / total;
    let near = F::cast_from(0.1_f64) * deviation;
    if mean - near <= x && x <= mean + near {
        // Avoid the singularity at x = mean.
        let square = beta * beta;
        let rest = one - x;
        let poly = F::from_int(47) * x * square * square
            + alpha
                * ((F::from_int(43) + F::from_int(20) * (F::from_int(16) + F::from_int(27) * beta) * x) * square * beta
                    + alpha
                        * (F::from_int(3) * (F::from_int(59) + F::from_int(180) * beta - F::from_int(90) * x) * square
                            + alpha
                                * ((F::from_int(453) + F::from_int(1620) * beta * rest - F::from_int(455) * x) * beta
                                    + alpha * (F::from_int(8) * rest * (F::from_int(135) * beta - F::from_int(11))))));
        let numer = (one + F::from_int(12) * alpha) * (one + F::from_int(12) * beta) / (total * total);
        let denom = F::from_int(12960) * alpha * alpha * alpha * square * (one + F::from_int(12) * total);
        numer / rest * poly / denom
    } else {
        let stirling = stirling_factor::<F>(alpha) * stirling_factor::<F>(beta)
            / stirling_factor::<F>(total);
        let prefactor = -x / (F::from_int(2) * alpha * beta / total).sqrt();
        let term1_num = F::from_int(2) * (alpha * alpha) * (x - one) + alpha * beta * (x - one)
            - x * (beta * beta);
        let axbx = alpha * (x - one) + beta * x;
        let term1 = term1_num
            / ((F::from_int(2) * alpha / beta).sqrt() * total.powf(F::new(1.5_f32)) * axbx * axbx);
        let term2 = F::new(0.5_f32) * (alpha / (total * x)).ln();
        let term3 = (F::from_int(8) * alpha * beta / total).sqrt() / axbx;
        let base = beta * (beta / (total * (one - x))).ln() + alpha * (alpha / (total * x)).ln();
        let term4 = base.powf(F::new(-1.5_f32));
        stirling * prefactor * (term1 + term2 * (term3 + select(x < mean, term4, -term4)))
    }
}

#[cube]
fn stirling_factor<F: Float>(x: F) -> F {
    let one = F::from_int(1);
    one + one / (F::from_int(12) * x) + one / (F::from_int(288) * x * x)
}
