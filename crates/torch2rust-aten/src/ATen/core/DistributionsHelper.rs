// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/core/DistributionsHelper.h (missing: geometric_distribution, exponential_distribution, cauchy_distribution, lognormal_distribution)
//   merged  aten/src/ATen/core/TransformationHelper.h

//! Turns the bits of the generator into numbers of a distribution. With the same generator state,
//! every function gives the values of PyTorch on this kind of machine.
//!
//! A kernel locks the generator with [`crate::with_cpu_generator`] and draws the elements one after
//! the other in row-major order, never on several threads.

use crate::cpu_generator_impl::CPUGeneratorImpl;
use torch2rust_c10::sin_cos::SinCos;
use torch2rust_c10::{Element, Result, Scalar, torch_check};

/// Integers between `base` and `base + range`, that included not. They become elements of any type.
#[derive(Debug, Clone, Copy)]
pub struct UniformIntFromToDistribution {
    range: u64,
    base: i64,
}

impl UniformIntFromToDistribution {
    pub fn new(range: u64, base: i64) -> Self {
        UniformIntFromToDistribution { range, base }
    }

    #[inline]
    pub fn sample<T: Element>(&self, generator: &mut CPUGeneratorImpl) -> T {
        // The remainder favours small numbers a little. Up to here that is at most 5 percent.
        let random = if self.range >= 1 << 28 {
            generator.random64()
        } else {
            u64::from(generator.random())
        };
        T::from_scalar(Scalar::Long(((random % self.range) as i64).wrapping_add(self.base)))
    }
}

/// Every integer of 64 bits.
#[inline]
pub fn uniform_int_full_range<T: Element>(generator: &mut CPUGeneratorImpl) -> T {
    T::from_scalar(Scalar::Long(generator.random64() as i64))
}

/// Every integer from 0 to the largest that the type holds exactly, for `random_` without bounds.
#[inline]
pub fn uniform_int<T: Element>(generator: &mut CPUGeneratorImpl) -> T {
    use torch2rust_c10::ScalarType::*;
    let limit = |digits: u32| (1u64 << digits) + 1;
    let value = match T::SCALAR_TYPE {
        Bool => u64::from(generator.random()) & 1,
        Byte => u64::from(generator.random()) % (1 << 8),
        Char => u64::from(generator.random()) % (1 << 7),
        Short => u64::from(generator.random()) % (1 << 15),
        Int => u64::from(generator.random()) % (1 << 31),
        Long => generator.random64() % (1 << 63),
        Half => u64::from(generator.random()) % limit(11),
        BFloat16 => u64::from(generator.random()) % limit(8),
        Float => u64::from(generator.random()) % limit(24),
        _ => generator.random64() % limit(53),
    };
    T::from_scalar(Scalar::Long(value as i64))
}

/// Numbers from `from` to `to`, that included not.
#[derive(Debug, Clone, Copy)]
pub struct UniformRealDistribution<T> {
    from: T,
    to: T,
}

/// The normal distribution, by the method of Box and Muller.
#[derive(Debug, Clone, Copy)]
pub struct NormalDistribution<T> {
    mean: T,
    std: T,
}

/// True with the probability `p`.
#[derive(Debug, Clone, Copy)]
pub struct BernoulliDistribution<T> {
    p: T,
}

/// A type in which the distributions compute.
pub trait Real: Element {
    /// A number from 0 to 1, that included not.
    fn unit(generator: &mut CPUGeneratorImpl) -> Self;

    /// The numbers that as many calls of [`Real::unit`] give.
    fn fill_units(generator: &mut CPUGeneratorImpl, out: &mut [Self]);

    /// `x * scale + shift` with one rounding, as the compiler of the original does it on ARM.
    fn affine(x: Self, scale: Self, shift: Self) -> Self;

    /// 16 uniform numbers become 16 normal ones (`normal_fill_16`).
    fn normal_fill_16(data: &mut [Self; 16], mean: Self, std: Self);
}

macro_rules! real {
    ($($T:ident, $digits:literal, $random:ident, [$words:literal, $join:expr], $take:ident,
       $set:ident;)*) => { $(
        impl Real for $T {
            #[inline]
            fn unit(generator: &mut CPUGeneratorImpl) -> $T {
                let bits = generator.$random() & ((1 << $digits) - 1);
                bits as $T * (1.0 / (1u64 << $digits) as $T)
            }

            fn fill_units(generator: &mut CPUGeneratorImpl, out: &mut [$T]) {
                const BLOCK: usize = 256;
                let mut words = [0u32; $words * BLOCK];
                for out in out.chunks_mut(BLOCK) {
                    let words = &mut words[..$words * out.len()];
                    generator.fill(words);
                    for (value, words) in out.iter_mut().zip(words.as_chunks::<$words>().0) {
                        let bits = $join(words) & ((1 << $digits) - 1);
                        *value = bits as $T * (1.0 / (1u64 << $digits) as $T);
                    }
                }
            }

            #[inline]
            fn affine(x: $T, scale: $T, shift: $T) -> $T {
                if cfg!(target_arch = "aarch64") {
                    x.mul_add(scale, shift)
                } else {
                    x * scale + shift
                }
            }

            fn normal_fill_16(data: &mut [$T; 16], mean: $T, std: $T) {
                for j in 0..8 {
                    // The logarithm needs numbers above 0.
                    let u1 = 1.0 - data[j];
                    let u2 = data[j + 8];
                    let radius = (-2.0 * u1.ln()).sqrt();
                    let theta = (2.0 * std::f64::consts::PI * f64::from(u2)) as $T;
                    let (sin, cos) = theta.sin_cos_together();
                    data[j] = Self::affine(radius * cos, std, mean);
                    data[j + 8] = Self::affine(radius * sin, std, mean);
                }
            }
        }

        impl NormalDistribution<$T> {
            /// Every second call uses the number that the one before left in the generator.
            #[inline]
            pub fn sample(&self, generator: &mut CPUGeneratorImpl) -> $T {
                let value = generator.$take().unwrap_or_else(|| {
                    let u1 = $T::unit(generator);
                    let u2 = $T::unit(generator);
                    let r = (-2.0 * (-u2).ln_1p()).sqrt();
                    let theta = 2.0 * std::$T::consts::PI * u1;
                    let (sin, cos) = theta.sin_cos_together();
                    generator.$set(Some(r * sin));
                    r * cos
                });
                $T::affine(value, self.std, self.mean)
            }
        }
    )* };
}

real! {
    f32, 24, random, [1, |words: &[u32; 1]| words[0]], take_next_float_normal_sample, set_next_float_normal_sample;
    f64, 53, random64, [2, |words: &[u32; 2]| u64::from(words[0]) << 32 | u64::from(words[1])],
        take_next_double_normal_sample, set_next_double_normal_sample;
}

impl<T: Real + PartialOrd + std::ops::Sub<Output = T>> UniformRealDistribution<T> {
    pub fn new(from: T, to: T) -> Result<Self> {
        torch_check!(from <= to, "uniform expects from <= to, but found {from:?} > {to:?}");
        Ok(UniformRealDistribution { from, to })
    }

    #[inline]
    pub fn sample(&self, generator: &mut CPUGeneratorImpl) -> T {
        T::affine(T::unit(generator), self.to - self.from, self.from)
    }

    /// Like [`UniformRealDistribution::sample`], but never `to`, which rounding can give
    /// (`uniform_kernel`).
    #[inline]
    pub fn sample_below(&self, generator: &mut CPUGeneratorImpl) -> T {
        self.below(T::unit(generator))
    }

    /// The number that [`UniformRealDistribution::sample_below`] makes of one from 0 to 1.
    #[inline]
    pub fn below(&self, unit: T) -> T {
        let value = T::affine(unit, self.to - self.from, self.from);
        if value == self.to { self.from } else { value }
    }
}

impl<T: Real> NormalDistribution<T> {
    /// `std` is not negative; the operators check that.
    pub fn new(mean: T, std: T) -> Self {
        NormalDistribution { mean, std }
    }
}

impl<T: Real + PartialOrd> BernoulliDistribution<T> {
    /// `p` lies between 0 and 1.
    pub fn new(p: T) -> Self {
        BernoulliDistribution { p }
    }

    #[inline]
    pub fn sample(&self, generator: &mut CPUGeneratorImpl) -> bool {
        self.holds(T::unit(generator))
    }

    /// The answer that [`BernoulliDistribution::sample`] makes of a number from 0 to 1.
    #[inline]
    pub fn holds(&self, unit: T) -> bool {
        unit < self.p
    }
}

/// Fills a contiguous tensor with at least 16 elements with normal numbers (`normal_fill`). Shorter
/// ones, and those with gaps, take each element from `NormalDistribution::<f64>`.
pub fn normal_fill<T: Real>(data: &mut [T], mean: T, std: T, generator: &mut CPUGeneratorImpl) {
    debug_assert!(data.len() >= 16);
    data.iter_mut().for_each(|value| *value = T::unit(generator));
    let (blocks, rest) = data.as_chunks_mut::<16>();
    blocks.iter_mut().for_each(|block| T::normal_fill_16(block, mean, std));
    if !rest.is_empty()
        && let Some(last) = data.last_chunk_mut::<16>()
    {
        // The last 16 numbers are made again, together with those that are left.
        last.iter_mut().for_each(|value| *value = T::unit(generator));
        T::normal_fill_16(last, mean, std);
    }
}

/// The numbers from 0 to `n - 1` in random order (`randperm_cpu`).
pub fn randperm(n: usize, generator: &mut CPUGeneratorImpl) -> Vec<i64> {
    // The original uses 64 bits, and another method, where the remainder of 32 bits would favour
    // small numbers noticeably.
    if n < (u32::MAX / 20) as usize {
        // All of them fit into 32 bits, which leaves more of them in the cache.
        let mut result: Vec<u32> = (0..n as u32).collect();
        let (mut numbers, last) = ([0; 256], n.saturating_sub(1));
        for start in (0..last).step_by(numbers.len()) {
            let numbers = &mut numbers[..(last - start).min(256)];
            generator.fill(numbers);
            for (i, number) in (start..).zip(numbers) {
                let step = *number % (n - i) as u32;
                result.swap(i, i + step as usize);
            }
        }
        return result.into_iter().map(i64::from).collect();
    }
    let mut result = Vec::with_capacity(n);
    for i in 0..n {
        let place = (generator.random64() % (i as u64 + 1)) as usize;
        result.push(i as i64);
        result.swap(i, place);
    }
    result
}

/// Reduced floats draw exactly 16 uniforms per block, including the
/// overlapping final block. The unused tail consumes no random numbers.
pub fn normal_fill_reduced<T: Element>(
    data: &mut [T],
    mean: T,
    std: T,
    generator: &mut CPUGeneratorImpl,
) {
    use torch2rust_c10::type_cast::Cast;
    let [mean, std] = [mean, std].map(|x| f32::from_scalar(x.into()));
    let n = data.len();
    let rest = (!n.is_multiple_of(16)).then_some(n - 16);
    for start in (0..n / 16).map(|i| i * 16).chain(rest) {
        let mut block = std::array::from_fn(|_| f32::unit(generator));
        f32::normal_fill_16(&mut block, mean, std);
        for (out, value) in data[start..].iter_mut().zip(block) {
            *out = T::from_scalar(value.into());
        }
    }
}

/// Rounding to half or bfloat16 may land on the excluded upper endpoint.
pub fn uniform_reduced<T: Element + PartialEq>(
    from: f64,
    to: f64,
) -> Result<impl Fn(&mut CPUGeneratorImpl) -> T> {
    let distribution = UniformRealDistribution::new(from as f32, to as f32)?;
    let [lo, hi] = [from, to].map(|x| T::from_scalar(Scalar::Double(x)));
    Ok(move |g: &mut CPUGeneratorImpl| {
        let value = T::from_scalar(distribution.sample(g).into());
        if value == hi { lo } else { value }
    })
}
