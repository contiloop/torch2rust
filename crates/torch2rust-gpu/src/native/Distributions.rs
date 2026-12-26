// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/Distributions.mm (missing: gamma)
//   partial aten/src/ATen/native/mps/kernels/Distributions.metal (missing: gamma)
//   replaced aten/src/ATen/native/cuda/DistributionBernoulli.cu
//   replaced aten/src/ATen/native/cuda/DistributionNormal.cu
//   replaced aten/src/ATen/native/cuda/DistributionRandomKernel.cu
//   replaced aten/src/ATen/native/cuda/DistributionTemplates.h
//   replaced aten/src/ATen/native/cuda/DistributionUniform.cu
//   replaced aten/src/ATen/native/cuda/PhiloxDistribution.cu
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

/// Four random words for a counter. `words` has the seed and the first counter of the call.
#[cube]
fn random_words(words: &Sequence<u32>, thread: u32) -> (u32, u32, u32, u32) {
    let mut a = words[2] + thread;
    let mut b = words[3] + select(a < thread, 1u32, 0u32);
    let mut c = 0u32;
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
    weights: &mut [F], out: &mut [i64], words: Sequence<u32>,
    threads:u32, categories:u32, samples:u32,
    #[comptime] replacement:bool, #[comptime] wide:bool,
    #[define(F)] _f:ElemType,
) {
    let id=ABSOLUTE_POS_X;
    if id<threads {
        let row=if replacement {id/samples} else {id};
        let base=row*categories;
        let count=if replacement {1u32.runtime()} else {samples};
        for i in 0..count {
            let pos=if replacement {id} else {id*samples+i};
            let (a,b,_,_)=random_words(&words,pos);
            let u=if wide { double_fraction::<F>(a,b) } else { F::cast_from(fraction(a)) };
            let mut largest=F::from_int(0);
            for j in 0..categories {
                let w=weights[(base+j) as usize];
                largest=select(w>largest,w,largest);
            }
            // Scaling by the largest remaining weight keeps the sum finite.
            let divisor=select(largest>F::from_int(0),largest,F::from_int(1));
            let mut total=F::from_int(0);
            for j in 0..categories {
                let w=weights[(base+j) as usize];
                if w>F::from_int(0) { total+=w/divisor; }
            }
            let target=u*total;
            let mut sum=F::from_int(0);
            let mut chosen=0u32;
            for j in 0..categories {
                let w=weights[(base+j) as usize];
                if w>F::from_int(0) || (total==F::from_int(0) && w==F::from_int(0)) {
                    chosen=j;
                    sum+=w/divisor;
                    if sum>target { break; }
                }
            }
            out[pos as usize]=i64::cast_from(chosen);
            if !replacement { weights[(base+chosen) as usize]=F::from_int(-1); }
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Multinomial(Elem,bool);

impl Kernel for Multinomial {
    fn build(&self,target:&Target)->Box<dyn CubeKernel>{
        let settings=target.settings([UNITS,1,1]);
        let (device,properties)=target.properties();
        Box::new(multinomial_draw::MultinomialDraw::new(settings,device,properties,buffer(),buffer(),numbers(4),(),(),(),self.1,self.0==Elem::F64,self.0.ty()))
    }
}

pub(crate) fn multinomial_kernel(weights:&Tensor,samples:i64,replacement:bool,generator:Option<&Generator>,out:&Tensor)->Result<()>{
    let elem=Elem::real(weights.dtype(),"multinomial")?;
    let categories=weights.size(-1);
    let threads=if replacement {out.numel()} else {out.numel()/samples};
    torch_check!(weights.numel() <= i64::from(u32::MAX) && out.numel() <= i64::from(u32::MAX), "multinomial tensor too large for GPU");
    let operands=KernelOperands::new([(weights,Access::Write),(out,Access::Write)]);
    let locked=operands.lock()?;
    let device=weights.device();
    let counters=Counters::take(generator,device,out.numel() as u64)?;
    let ptr=|n| locked.guard().data_ptr(operands.meta(n).storage()?);
    let kernel=Multinomial(elem,replacement);
    let command=Command::new(&kernel,[(threads as u32).div_ceil(UNITS),1,1])
        .write(ptr(0)?,0,u32::MAX).write(ptr(1)?,0,u32::MAX)
        .u32s(counters.words()).u32(threads as u32).u32(categories as u32).u32(samples as u32);
    queue(device)?.push(command)
}
