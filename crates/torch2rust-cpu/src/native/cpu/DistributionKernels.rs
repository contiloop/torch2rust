// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/DistributionKernels.cpp (missing: the paths through MKL)
//   merged  aten/src/ATen/native/cpu/DistributionTemplates.h

//! Fills tensors with random numbers.
//!
//! The numbers come from the generator one after the other, on one thread, in the order in which the
//! elements lie in memory. So a seed gives the numbers of PyTorch on a Mac, to the last bit. What is
//! computed from them afterwards may run on several threads.

use super::loops::{Stored, binary_kernel, grain, ternary_kernel};
use super::vec::{self, Isa, Kernel, Vectorized, with_isa};
use crate::engine::{CpuCapability, get_cpu_capability, parallel_for_balanced};
use std::mem::MaybeUninit;
use torch2rust_aten::distributions_helper::{
    BernoulliDistribution, NormalDistribution, Real, UniformIntFromToDistribution,
    UniformRealDistribution, uniform_int, uniform_int_full_range,
};
use torch2rust_aten::native::distributions::{Distribution, RandomRange, Sampled, sample_poisson};
use torch2rust_aten::{
    CPUGeneratorImpl, Generator, KernelOperands, LoopNest, Tensor, TensorIterator,
    TensorIteratorConfig, at_dispatch_floating_types, at_dispatch_ordinary_types,
    with_cpu_generator,
};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{
    Access, Element, MemoryFormat, Result, Scalar, ScalarType, SharedPtr, bf16, f16,
};

/// Calls `f` with the addresses of the operands for every element, on this thread.
#[inline(always)]
fn cpu_serial_kernel(nest: &LoopNest, mut f: impl FnMut(&dyn Fn(usize) -> *mut u8)) {
    let count = nest.ntensors();
    nest.serial_for_each(0..nest.numel(), |ptrs, strides, size0, size1| {
        for j in 0..size1 {
            for i in 0..size0 {
                f(&|arg| {
                    ptrs[arg]
                        .wrapping_offset((i * strides[arg] + j * strides[count + arg]) as isize)
                });
            }
        }
    });
}

/// Sets every element to the next number.
#[inline(always)]
fn fill_from<T: Element>(
    iter: &TensorIterator,
    generator: Option<&Generator>,
    mut next: impl FnMut(&mut CPUGeneratorImpl) -> T,
) -> Result<()> {
    let locked = iter.lock()?;
    with_cpu_generator(generator, |generator| {
        locked.serial_for_each(0..locked.numel(), |ptrs, strides, size0, size1| {
            for j in 0..size1 {
                for i in 0..size0 {
                    let offset = (i * strides[0] + j * strides[1]) as isize;
                    let place = ptrs[0].wrapping_offset(offset).cast::<T>();
                    // SAFETY: the operand is locked for writing, and the loops stay inside it.
                    unsafe { place.write(next(generator)) };
                }
            }
        });
    })
}

/// Sets every element to what `f` makes of the next number from 0 to 1. The numbers are drawn in
/// blocks, and exactly as many as there are elements.
#[inline(always)]
fn fill_from_units<T: Element, U: Real>(
    iter: &TensorIterator,
    generator: Option<&Generator>,
    zero: U,
    f: impl Fn(U) -> T,
) -> Result<()> {
    let mut units = [zero; 256];
    let locked = iter.lock()?;
    with_cpu_generator(generator, |generator| {
        locked.serial_for_each(0..locked.numel(), |ptrs, strides, size0, size1| {
            for j in 0..size1 {
                let row = ptrs[0].wrapping_offset((j * strides[1]) as isize);
                for start in (0..size0 as usize).step_by(units.len()) {
                    let count = units.len().min(size0 as usize - start);
                    let units = &mut units[..count];
                    U::fill_units(generator, units);
                    let place = |i: usize| {
                        row.wrapping_offset((start + i) as isize * strides[0] as isize).cast::<T>()
                    };
                    if strides[0] == size_of::<T>() as i64 {
                        // SAFETY: the operand is locked for writing, and has these elements next
                        // to each other. Their old values are not read.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(place(0).cast::<MaybeUninit<T>>(), count)
                        };
                        for (out, unit) in out.iter_mut().zip(units) {
                            out.write(f(*unit));
                        }
                    } else {
                        for (i, unit) in units.iter().enumerate() {
                            // SAFETY: as above.
                            unsafe { place(i).write(f(*unit)) };
                        }
                    }
                }
            }
        });
    })
}

pub fn random_kernel(
    iter: &mut TensorIterator,
    range: RandomRange,
    generator: Option<&Generator>,
) -> Result<()> {
    if matches!(range, RandomRange::OfType) && iter.dtype(0).is_barebones_unsigned_type() {
        return Err(torch2rust_aten::dispatch_macros::dtype_not_implemented(
            "random_kernel_cpu",
            iter.dtype(0),
        ));
    }
    torch2rust_aten::at_dispatch_stored_types!(iter.dtype(0), "random_kernel_cpu", T => match range {
        RandomRange::FromTo { range, base } => {
            let distribution = UniformIntFromToDistribution::new(range, base);
            fill_from::<T>(iter, generator, |generator| distribution.sample(generator))
        }
        RandomRange::Full => fill_from::<T>(iter, generator, uniform_int_full_range),
        RandomRange::OfType => fill_from::<T>(iter, generator, uniform_int),
    })
}

pub fn uniform_kernel(
    iter: &mut TensorIterator,
    from: f64,
    to: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    if iter.dtype(0).is_reduced_floating_type() {
        return torch2rust_aten::at_dispatch!(iter.dtype(0), "uniform_", [Half: f16, BFloat16: bf16], T => {
            let sample = torch2rust_aten::distributions_helper::uniform_reduced::<T>(from, to)?;
            fill_from(iter, generator, sample)
        });
    }
    at_dispatch_floating_types!(iter.dtype(0), "uniform_kernel_cpu", T => {
        // PyTorch's AVX2 uniform kernel contracts the scale and shift into one
        // instruction. Rounding the product first changes seeded layer parameters.
        let (lo, hi) = (from as T, to as T);
        let distribution = UniformRealDistribution::new(lo, hi)?;
        if matches!(get_cpu_capability(), CpuCapability::Avx2 | CpuCapability::Avx512) {
            fill_from_units::<T, T>(iter, generator, 0.0, |unit| {
                let value = unit.mul_add(hi - lo, lo);
                if value == hi { lo } else { value }
            })
        } else {
            fill_from_units::<T, T>(iter, generator, 0.0, |unit| distribution.below(unit))
        }
    })
}

/// [`Real::normal_fill_16`] for many blocks. The original has vectors for this on x86 as well, and its
/// numbers there differ from those on other processors in the last digits.
struct NormalBlocks<'a, T> {
    blocks: &'a mut [[T; 16]],
    mean: T,
    std: T,
}

impl<T: vec::Real> Kernel for NormalBlocks<'_, T> {
    type Output = ();

    #[inline(always)]
    fn run<I: Isa>(self) {
        let one = T::Vec::<I>::one();
        let (mean, std) = (T::Vec::<I>::splat(self.mean), T::Vec::<I>::splat(self.std));
        for block in self.blocks {
            let (radii, angles) = block.split_at_mut(8);
            for i in (0..8).step_by(T::Vec::<I>::SIZE) {
                let (radii, angles) = (radii[i..].as_mut_ptr(), angles[i..].as_mut_ptr());
                // SAFETY: the number of lanes divides 8.
                unsafe {
                    // The logarithm needs numbers above 0.
                    let u = one - T::Vec::<I>::loadu(radii);
                    let radius = (u.log() * T::Vec::<I>::constant(-2.0)).sqrt();
                    let turn = T::Vec::<I>::constant(2.0 * std::f64::consts::PI);
                    let angle = T::Vec::<I>::loadu(angles) * turn;
                    (radius * angle.cos()).mul_add(std, mean).storeu(radii);
                    (radius * angle.sin()).mul_add(std, mean).storeu(angles);
                }
            }
        }
    }
}

/// Fills a contiguous tensor with at least 16 elements with normal numbers.
fn normal_fill<T: Real + vec::Real>(
    data: &mut [T],
    mean: T,
    std: T,
    generator: &mut CPUGeneratorImpl,
) {
    T::fill_units(generator, data);
    let (blocks, rest) = data.as_chunks_mut::<16>();
    let has_rest = !rest.is_empty();
    let place = SharedPtr::new(blocks.as_mut_ptr().cast());
    parallel_for_balanced(0..blocks.len(), grain::FUNCTION / 16, |range| {
        // SAFETY: each thread has blocks of its own, which `data` lends to this call.
        let blocks = unsafe {
            let start = place.get().cast::<[T; 16]>().add(range.start);
            std::slice::from_raw_parts_mut(start, range.len())
        };
        if cfg!(target_arch = "x86_64") {
            return with_isa(NormalBlocks { blocks, mean, std });
        }
        blocks.iter_mut().for_each(|block| T::normal_fill_16(block, mean, std));
    });
    if has_rest && let Some(last) = data.last_chunk_mut::<16>() {
        // The last 16 numbers are made again, together with those that are left.
        last.iter_mut().for_each(|value| *value = T::unit(generator));
        T::normal_fill_16(last, mean, std);
    }
}

pub fn normal_kernel(
    self_: &Tensor,
    mean: f64,
    std: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    if self_.dtype().is_reduced_floating_type() {
        return torch2rust_aten::at_dispatch!(self_.dtype(), "normal_", [Half: f16, BFloat16: bf16], T => {
            if self_.numel() >= 16 && self_.is_contiguous(MemoryFormat::Contiguous) {
                let operands = KernelOperands::new([(self_, Access::Write)]);
                let mut locked = operands.lock()?;
                let data = locked.slice_mut::<T>(0)?;
                let [mean, std] = [mean, std].map(|x| T::from_scalar(Scalar::Double(x)));
                return with_cpu_generator(generator, |g| {
                    torch2rust_aten::distributions_helper::normal_fill_reduced(data, mean, std, g);
                });
            }
            let iter = TensorIteratorConfig::nullary_op(self_).build()?;
            let normal = NormalDistribution::<f64>::new(mean, std);
            fill_from::<T>(&iter, generator, |g| T::from_scalar(Scalar::Double(normal.sample(g))))
        });
    }
    at_dispatch_floating_types!(self_.dtype(), "normal_kernel_cpu", T => {
        if self_.numel() >= 16 && self_.is_contiguous(MemoryFormat::Contiguous) {
            let operands = KernelOperands::new([(self_, Access::Write)]);
            let mut locked = operands.lock()?;
            let data = locked.slice_mut::<T>(0)?;
            return with_cpu_generator(generator, |generator| {
                normal_fill(data, mean as T, std as T, generator);
            });
        }
        let iter = TensorIteratorConfig::nullary_op(self_).build()?;
        let normal = NormalDistribution::<f64>::new(mean, std);
        fill_from::<T>(&iter, generator, |generator| normal.sample(generator) as T)
    })
}

pub fn bernoulli_scalar_kernel(
    iter: &mut TensorIterator,
    p: f64,
    generator: Option<&Generator>,
) -> Result<()> {
    let distribution = BernoulliDistribution::new(p);
    at_dispatch_ordinary_types!(iter.dtype(0), "bernoulli_scalar_cpu_", T => {
        let [no, yes] = [false, true].map(|value| T::from_scalar(Scalar::Bool(value)));
        fill_from_units::<T, f64>(iter, generator, 0.0, |unit| {
            if distribution.holds(unit) { yes } else { no }
        })
    })
}

/// The second operand has the probability of each element.
pub fn bernoulli_tensor_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    fn draw<P: Stored, U: Real + PartialOrd>(
        iter: &TensorIterator,
        generator: Option<&Generator>,
    ) -> Result<()> {
        at_dispatch_ordinary_types!(iter.dtype(0), "bernoulli_tensor_cpu_self_", T => {
            let locked = iter.lock()?;
            with_cpu_generator(generator, |generator| {
                cpu_serial_kernel(&locked, |place| {
                    // SAFETY: the operands are locked, and the loops stay inside them.
                    unsafe {
                        let p = P::read(*place(1).cast::<P::Memory>());
                        let value = BernoulliDistribution::new(U::from_scalar(p.into())).sample(generator);
                        place(0).cast::<T>().write(T::from_scalar(Scalar::Bool(value)));
                    }
                });
            })
        })
    }
    if iter.dtype(1) == ScalarType::Double {
        return draw::<f64, f64>(iter, generator);
    }
    torch2rust_aten::at_dispatch_real_types!(iter.dtype(1), "bernoulli_tensor_cpu_p_", P => {
        draw::<P, f32>(iter, generator)
    })
}

/// The numbers from 0 to `n - 1` in random order.
pub fn randperm_kernel(out: &Tensor, generator: Option<&Generator>) -> Result<()> {
    let n = out.numel() as usize;
    let order = with_cpu_generator(generator, |generator| {
        torch2rust_aten::distributions_helper::randperm(n, generator)
    })?;
    let operands = KernelOperands::new([(out, Access::Write)]);
    let locked = operands.lock()?;
    let stride = operands.meta(0).strides().first().map_or(1, |stride| *stride as isize);
    at_dispatch_ordinary_types!(operands.meta(0).dtype(), "randperm", T => {
        for (i, value) in order.into_iter().enumerate() {
            let place = locked.ptr(0).get().cast::<T>().wrapping_offset(i as isize * stride);
            // SAFETY: the output is locked and has `n` elements.
            unsafe { place.write(T::from_scalar(Scalar::Long(value))) };
        }
        Ok(())
    })
}

pub fn sample_kernel(
    iter: &mut TensorIterator,
    law: Distribution,
    generator: Option<&Generator>,
) -> Result<()> {
    use Distribution::*;
    at_dispatch_ordinary_types!(iter.dtype(0), "sample", T => {
        let cast = |x| T::from_scalar(Scalar::Double(x));
        match law {
            Cauchy(median,sigma) => fill_from_units(iter,generator,0f64,|u| cast(f64::affine((std::f64::consts::PI*(u-0.5)).tan(),sigma,median))),
            Exponential(lambda) => fill_from_units(iter,generator,0f64,|u| cast((-1./lambda)*(-u).ln_1p())),
            Geometric(p) => {
                let log = (-p).ln_1p();
                fill_from_units(iter,generator,0f64,|u| {
                    let v = (u.ln()/log).ceil();
                    if T::SCALAR_TYPE.is_integral_type(false) { T::from_scalar(Scalar::Long(v as i64)) } else { cast(v) }
                })
            }
            LogNormal(mean,std) => {
                // Even contiguous tensors of 16 or more use the generator's cached double.
                let normal = NormalDistribution::<f64>::new(mean,std);
                fill_from(iter,generator,|g| cast(normal.sample(g).exp()))
            }
        }
    })
}

/// Sets every element to what `f` makes of the inputs at its place, on this thread. The original has the
/// same loop for these distributions, because each element takes another count of random numbers.
#[inline(always)]
fn fill_from_inputs<Out: Element, In: Element, const N: usize>(
    iter: &TensorIterator,
    generator: Option<&Generator>,
    mut f: impl FnMut([In; N], &mut CPUGeneratorImpl) -> Out,
) -> Result<()> {
    let locked = iter.lock()?;
    with_cpu_generator(generator, |generator| {
        cpu_serial_kernel(&locked, |place| {
            // SAFETY: the operands are locked and have these types, and the loops stay inside them.
            unsafe {
                let inputs = std::array::from_fn(|i| *place(i + 1).cast::<In>());
                place(0).cast::<Out>().write(f(inputs, generator));
            }
        });
    })
}

pub fn poisson_kernel(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    torch2rust_aten::at_dispatch_real_types!(iter.dtype(0), "poisson_cpu", T => {
        let mut error = None;
        fill_from_inputs::<T, T, 1>(iter, generator, |[rate], generator| {
            let sample = match (&error, Scalar::from(rate).to::<f64>()) {
                (None, Ok(rate)) => sample_poisson(rate, generator),
                _ => Ok(0.0),
            };
            let sample = sample.unwrap_or_else(|why| {
                error = Some(why);
                0.0
            });
            T::from_scalar(Scalar::Double(sample))
        })?;
        error.map_or(Ok(()), Err)
    })
}

pub fn binomial_kernel(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "binomial_cpu", T => {
        fill_from_inputs(iter, generator, |[count, prob], generator| {
            T::sample_binomial(count, prob, generator)
        })
    })
}

/// The output has the type of the input, or `f64` for `_sample_dirichlet`.
pub fn standard_gamma_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    if iter.dtype(0) != iter.dtype(1) {
        return fill_from_inputs(iter, generator, |[alpha]: [f32; 1], generator| {
            at_least_smallest(f64::sample_gamma(alpha.into(), generator))
        });
    }
    at_dispatch_floating_types!(iter.dtype(0), "gamma_cpu", T => {
        fill_from_inputs(iter, generator, |[alpha], generator| {
            at_least_smallest(T::sample_gamma(alpha, generator))
        })
    })
}

/// NaN stays.
fn at_least_smallest<T: Sampled>(x: T) -> T {
    if x < T::SMALLEST { T::SMALLEST } else { x }
}

/// Divides numbers from the gamma distribution by their sum.
pub fn dirichlet_ratio_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "dirichlet", T => {
        let below_1 = (1.0 as T).next_down();
        binary_kernel(iter, grain::FUNCTION, |gamma: f64, sum: f64| {
            ((gamma / sum) as T).max(T::MIN_POSITIVE).min(below_1)
        })
    })
}

pub fn standard_gamma_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "_standard_gamma_grad_cpu", T => {
        binary_kernel(iter, grain::FUNCTION, |alpha: T, x: T| T::standard_gamma_grad_one(alpha, x))
    })
}

pub fn dirichlet_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "_dirichlet_grad_cpu", T => {
        ternary_kernel(iter, grain::FUNCTION, |x: T, alpha: T, total: T| {
            T::dirichlet_grad_one(x, alpha, total)
        })
    })
}

/// The training of [`torch2rust_aten::native::activation::RreluKernel`]. Only elements that are not
/// positive take a number from the generator.
pub fn rrelu_train_kernel(
    input: &Tensor,
    noise: &Tensor,
    (lower, upper): (f64, f64),
    generator: Option<&Generator>,
    output: &Tensor,
) -> Result<()> {
    fn train<T: Element + PartialOrd, U: Real + std::ops::Mul<Output = U>>(
        iter: &TensorIterator,
        (lower, upper): (f64, f64),
        generator: Option<&Generator>,
    ) -> Result<()> {
        // The bounds are rounded to the type in which the original multiplies.
        let round = |x: f64| f64::from_scalar(U::from_scalar(Scalar::Double(x)).into());
        let uniform = UniformRealDistribution::<f64>::new(round(lower), round(upper))?;
        let [zero, one] = [0, 1].map(|x| T::from_scalar(Scalar::Long(x)));
        let locked = iter.lock()?;
        with_cpu_generator(generator, |generator| {
            cpu_serial_kernel(&locked, |place| {
                // SAFETY: the operands are locked and have this type, and the loops stay inside them.
                unsafe {
                    let x = *place(2).cast::<T>();
                    let (y, factor) = if x <= zero {
                        let r = U::from_scalar(Scalar::Double(uniform.sample(generator)));
                        let y = U::from_scalar(x.into()) * r;
                        (T::from_scalar(y.into()), T::from_scalar(r.into()))
                    } else {
                        (x, one)
                    };
                    place(0).cast::<T>().write(y);
                    place(1).cast::<T>().write(factor);
                }
            });
        })
    }
    let iter = TensorIteratorConfig::new()
        .enforce_linear_iteration(true)
        .add_output(output)
        .add_output(noise)
        .add_const_input(input)
        .build()?;
    match iter.dtype(0) {
        ScalarType::Double => train::<f64, f64>(&iter, (lower, upper), generator),
        ScalarType::BFloat16 => train::<bf16, f32>(&iter, (lower, upper), generator),
        _ => train::<f32, f32>(&iter, (lower, upper), generator),
    }
}
