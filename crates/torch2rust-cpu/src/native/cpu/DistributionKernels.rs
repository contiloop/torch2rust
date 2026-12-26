// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/DistributionKernels.cpp (missing: the paths through MKL)
//   merged  aten/src/ATen/native/cpu/DistributionTemplates.h

//! Fills tensors with random numbers.
//!
//! The numbers come from the generator one after the other, on one thread, in the order in which the
//! elements lie in memory. So a seed gives the numbers of PyTorch on a Mac, to the last bit. What is
//! computed from them afterwards may run on several threads.

use super::loops::{Stored, grain};
use super::vec::{self, Isa, Kernel, Vectorized, with_isa};
use crate::engine::parallel_for_balanced;
use std::mem::MaybeUninit;
use torch2rust_aten::distributions_helper::{
    BernoulliDistribution, NormalDistribution, Real, UniformIntFromToDistribution,
    UniformRealDistribution, uniform_int, uniform_int_full_range,
};
use torch2rust_aten::native::distributions::RandomRange;
use torch2rust_aten::{
    CPUGeneratorImpl, Generator, KernelOperands, LoopNest, Tensor, TensorIterator,
    TensorIteratorConfig, at_dispatch_floating_types, at_dispatch_ordinary_types,
    with_cpu_generator,
};
use torch2rust_c10::type_cast::Cast;
use torch2rust_c10::{Access, Element, MemoryFormat, Result, Scalar, SharedPtr};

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
        return torch2rust_aten::at_dispatch!(iter.dtype(0), "uniform_", [Half: torch2rust_c10::f16, BFloat16: torch2rust_c10::bf16], T => {
            let sample = torch2rust_aten::distributions_helper::uniform_reduced::<T>(from, to)?;
            fill_from(iter, generator, sample)
        });
    }
    at_dispatch_floating_types!(iter.dtype(0), "uniform_kernel_cpu", T => {
        let distribution = UniformRealDistribution::new(from as T, to as T)?;
        fill_from_units::<T, T>(iter, generator, 0.0, |unit| distribution.below(unit))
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
        return torch2rust_aten::at_dispatch!(self_.dtype(), "normal_", [Half: torch2rust_c10::f16, BFloat16: torch2rust_c10::bf16], T => {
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
    if iter.dtype(1) == torch2rust_c10::ScalarType::Double {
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
    law: torch2rust_aten::native::distributions::Distribution,
    generator: Option<&Generator>,
) -> Result<()> {
    use torch2rust_aten::native::distributions::Distribution::*;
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

pub fn poisson_kernel(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    torch2rust_aten::at_dispatch_real_types!(iter.dtype(0), "poisson_cpu", T => {
        let locked = iter.lock()?;
        let mut error = None;
        with_cpu_generator(generator, |g| {
            cpu_serial_kernel(&locked, |place| {
                if error.is_some() {
                    return;
                }
                // SAFETY: the operands are locked, and the loops stay inside them.
                unsafe {
                    let rate = Scalar::from(*place(1).cast::<T>()).to::<f64>().unwrap();
                    match torch2rust_aten::native::distributions::sample_poisson(rate, g) {
                        Ok(v) => place(0).cast::<T>().write(T::from_scalar(Scalar::Double(v as f64))),
                        Err(e) => error = Some(e),
                    }
                }
            });
        })?;
        if let Some(e) = error { Err(e) } else { Ok(()) }
    })
}

pub fn binomial_kernel(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    let is_f32 = iter.dtype(0) == torch2rust_c10::ScalarType::Float;
    at_dispatch_floating_types!(iter.dtype(0), "binomial_cpu", T => {
        let locked = iter.lock()?;
        with_cpu_generator(generator, |g| {
            cpu_serial_kernel(&locked, |place| {
                // SAFETY: the operands are locked, and the loops stay inside them.
                unsafe {
                    let count = (*place(1).cast::<T>()) as f64;
                    let prob = (*place(2).cast::<T>()) as f64;
                    let sample = torch2rust_aten::native::distributions::sample_binomial(count, prob, is_f32, g);
                    place(0).cast::<T>().write(sample as T);
                }
            });
        })
    })
}

pub fn standard_gamma_kernel(
    iter: &mut TensorIterator,
    generator: Option<&Generator>,
) -> Result<()> {
    let is_f32 = iter.dtype(0) == torch2rust_c10::ScalarType::Float;
    at_dispatch_floating_types!(iter.dtype(0), "gamma_cpu", T => {
        let locked = iter.lock()?;
        with_cpu_generator(generator, |g| {
            cpu_serial_kernel(&locked, |place| {
                // SAFETY: the operands are locked, and the loops stay inside them.
                unsafe {
                    let v = if is_f32 {
                        let a = (*place(1).cast::<T>()) as f32;
                        f64::from(f32::MIN_POSITIVE.max(torch2rust_aten::native::distributions::sample_gamma_f32(a, g)))
                    } else {
                        let a = (*place(1).cast::<T>()) as f64;
                        f64::MIN_POSITIVE.max(torch2rust_aten::native::distributions::sample_gamma_f64(a, g))
                    };
                    place(0).cast::<T>().write(v as T);
                }
            });
        })
    })
}

pub fn standard_gamma_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "_standard_gamma_grad_cpu", T => {
        let locked = iter.lock()?;
        cpu_serial_kernel(&locked, |place| {
            // SAFETY: the operands are locked, and the loops stay inside them.
            unsafe {
                let a = (*place(1).cast::<T>()) as f64;
                let o = (*place(2).cast::<T>()) as f64;
                let v = torch2rust_aten::native::distributions::standard_gamma_grad_one(a, o);
                place(0).cast::<T>().write(v as T);
            }
        });
        Ok(())
    })
}

pub fn sample_dirichlet_kernel(
    alpha: &Tensor,
    ret: &Tensor,
    generator: Option<&Generator>,
) -> Result<()> {
    let gamma = torch2rust_aten::ops::zeros::call(
        &alpha.sizes(),
        Some(torch2rust_c10::ScalarType::Double),
        None,
        Some(alpha.device()),
        None,
    )?;
    let iter1 = TensorIteratorConfig::new()
        .add_output(&gamma)
        .add_const_input(alpha)
        .check_all_same_dtype(false)
        .build()?;
    at_dispatch_floating_types!(ret.dtype(), "dirichlet", T => {
        {
            let locked = iter1.lock()?;
            with_cpu_generator(generator, |g| {
                cpu_serial_kernel(&locked, |place| {
                    // SAFETY: the operands are locked, and the loops stay inside them.
                    unsafe {
                        let a = (*place(1).cast::<T>()) as f64;
                        let s = f64::MIN_POSITIVE.max(torch2rust_aten::native::distributions::sample_gamma_f64(a, g));
                        place(0).cast::<f64>().write(s);
                    }
                });
            })?;
        }
        let gamma_sum = torch2rust_aten::ops::sum_dim_intlist::call(&gamma, Some(&[-1]), true, None)?;
        let gamma_sum = torch2rust_aten::ops::expand::call(&gamma_sum, &alpha.sizes(), false)?;
        let iter2 = TensorIteratorConfig::new()
            .add_output(ret)
            .add_const_input(&gamma)
            .add_const_input(&gamma_sum)
            .check_all_same_dtype(false)
            .build()?;
        let is_f32 = ret.dtype() == torch2rust_c10::ScalarType::Float;
        let locked = iter2.lock()?;
        cpu_serial_kernel(&locked, |place| {
            // SAFETY: the operands are locked, and the loops stay inside them.
            unsafe {
                let g = *place(1).cast::<f64>();
                let s = *place(2).cast::<f64>();
                let ratio = g / s;
                let clamped = if is_f32 {
                    let max_val = f32::from_bits(1.0_f32.to_bits() - 1);
                    f64::from((ratio as f32).clamp(f32::MIN_POSITIVE, max_val))
                } else {
                    let max_val = f64::from_bits(1.0_f64.to_bits() - 1);
                    ratio.clamp(f64::MIN_POSITIVE, max_val)
                };
                place(0).cast::<T>().write(clamped as T);
            }
        });
        Ok(())
    })
}

pub fn dirichlet_grad_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "_dirichlet_grad_cpu", T => {
        let locked = iter.lock()?;
        cpu_serial_kernel(&locked, |place| {
            // SAFETY: the operands are locked, and the loops stay inside them.
            unsafe {
                let x = (*place(1).cast::<T>()) as f64;
                let a = (*place(2).cast::<T>()) as f64;
                let t = (*place(3).cast::<T>()) as f64;
                let v = torch2rust_aten::native::distributions::dirichlet_grad_one(x, a, t);
                place(0).cast::<T>().write(v as T);
            }
        });
        Ok(())
    })
}

pub fn rrelu_with_noise_kernel(
    self_: &Tensor,
    noise: &Tensor,
    lower: f64,
    upper: f64,
    generator: Option<&Generator>,
    output: &Tensor,
) -> Result<()> {
    let input = if self_.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous)
        && !self_.is_same(output)
        && !self_.is_same(noise)
    {
        self_.shallow_clone()
    } else {
        torch2rust_aten::ops::clone::call(self_, Some(MemoryFormat::Contiguous))?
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
            Some(MemoryFormat::Contiguous),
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
            Some(MemoryFormat::Contiguous),
        )?
    };
    let n = input.numel() as usize;
    let is_f64 = input.dtype() == torch2rust_c10::ScalarType::Double;
    let (lo, hi) =
        if is_f64 { (lower, upper) } else { (f64::from(lower as f32), f64::from(upper as f32)) };
    let uniform = UniformRealDistribution::<f64>::new(lo, hi)?;
    let operands = KernelOperands::new([
        (&input, Access::Read),
        (&tmp_out, Access::Write),
        (&tmp_noise, Access::Write),
    ]);
    let locked = operands.lock()?;
    let in_ptr = locked.ptr(0).get();
    let out_ptr = locked.ptr(1).get();
    let noise_ptr = locked.ptr(2).get();
    torch2rust_aten::at_dispatch!(
        input.dtype(),
        "rrelu_with_noise_out_cpu",
        [Float: f32, Double: f64, BFloat16: torch2rust_c10::bf16],
        T => {
            with_cpu_generator(generator, |g| {
                for i in 0..n {
                    // SAFETY: all three buffers are contiguous, distinct, and locked with `n` elements.
                    unsafe {
                        let x = Scalar::from(*in_ptr.cast::<T>().add(i)).to::<f64>().unwrap();
                        if x <= 0.0 {
                            let r = if is_f64 { uniform.sample(g) } else { f64::from(uniform.sample(g) as f32) };
                            out_ptr.cast::<T>().add(i).write(T::from_scalar(Scalar::Double(x * r)));
                            noise_ptr.cast::<T>().add(i).write(T::from_scalar(Scalar::Double(r)));
                        } else {
                            out_ptr.cast::<T>().add(i).write(T::from_scalar(Scalar::Double(x)));
                            noise_ptr.cast::<T>().add(i).write(T::from_scalar(Scalar::Double(1.0)));
                        }
                    }
                }
            })
        }
    )?;
    drop(locked);
    if !output.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) {
        torch2rust_aten::ops::copy_::call(output, &tmp_out, false)?;
    }
    if !noise.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) || noise.is_same(&tmp_out) {
        torch2rust_aten::ops::copy_::call(noise, &tmp_noise, false)?;
    }
    Ok(())
}
