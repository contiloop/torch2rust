// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Distributions.cpp (missing: operators outside selection.rs)
//   ported  aten/src/ATen/native/Distributions.h
//   merged  aten/src/ATen/native/DistributionTemplates.h
//
// `sample_poisson` and `sample_gamma` are adapted from NumPy's distributions.c (MIT,
// Copyright 2005 Robert Kern). `stirling_approx_tail`, `binomial_inversion`, and `btrs`
// are adapted from TensorFlow's random_binomial_op.cc (Apache-2.0, Copyright 2019 The
// TensorFlow Authors). `digamma_one` is derived from the Cephes Math Library (BSD-3-Clause).

//! Random numbers in tensors. The checks are here, and backends draw the numbers. The kernels of the
//! CPU find the distributions in [`crate::distributions_helper`].

use crate::distributions_helper::{NormalDistribution, Real};
use crate::expand_utils::infer_size;
use crate::memory_overlap::assert_no_internal_overlap;
use crate::native::resize::resize_output;
use crate::native::unary_ops::empty_out;
use crate::{
    CPUGeneratorImpl, Generator, Tensor, TensorIterator, TensorIteratorConfig, at_dispatch, ops,
};
use torch2rust_c10::{
    MemoryFormat, Result, Scalar, ScalarType, TensorOptions, bf16, convert, f16, torch_check,
    torch_check_not_implemented, torch_check_value,
};

/// Runs a kernel that only writes, unless there is nothing to write.
fn fill(self_: &Tensor, kernel: impl FnOnce(&mut TensorIterator) -> Result<()>) -> Result<Tensor> {
    if self_.numel() != 0 {
        TensorIteratorConfig::nullary_op(self_).build()?.run(kernel)?;
    }
    Ok(self_.shallow_clone())
}

/// An integer as an element of the type, and back.
fn round_trip(value: i64, dtype: ScalarType) -> Result<i64> {
    let types = "random_from_to";
    at_dispatch!(dtype, types, [Half: f16, BFloat16: bf16, Float: f32, Double: f64], T => {
        Ok(convert::<i64, T>(convert::<T, i64>(value)))
    })
}

/// The distance between neighbouring numbers of the size of `value`.
fn spacing(value: i64, digits: u32) -> i64 {
    let bits = value.unsigned_abs().max(1).ilog2();
    1i64.checked_shl((bits + 1).saturating_sub(digits)).unwrap_or(1)
}

/// Raises the lower bound to the next number that the type has.
fn update_from(from: i64, dtype: ScalarType, digits: u32) -> Result<i64> {
    let next = round_trip(from.wrapping_add(1), dtype)?;
    Ok(if next < from { next + spacing(from.wrapping_add(1), digits) } else { from })
}

/// Lowers the upper bound to the number that the type has before it.
fn update_to(to: i64, dtype: ScalarType, digits: u32) -> Result<i64> {
    let previous = round_trip(to.wrapping_sub(1), dtype)?;
    Ok(if previous >= to { previous - spacing(to.wrapping_sub(1), digits) } else { to })
}

fn check_in_range(value: i64, name: &str, dtype: ScalarType) -> Result<()> {
    let fits = match (dtype.float_limits(), dtype.integer_limits()) {
        (Some((_, max)), _) => (value as f64).abs() <= max,
        (_, Some((min, max))) => value >= min && i128::from(value) <= i128::from(max),
        _ => true,
    };
    torch_check!(fits, "{name} is out of bounds for {dtype}");
    Ok(())
}

/// What `random_` draws from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RandomRange {
    /// `range` integers from `base` on ([`crate::distributions_helper::UniformIntFromToDistribution`]).
    FromTo { range: u64, base: i64 },
    /// All of `int64` ([`crate::distributions_helper::uniform_int_full_range`]).
    Full,
    /// What the type holds ([`crate::distributions_helper::uniform_int`]).
    OfType,
}

/// `random_.from` with the kernel of a backend.
pub fn random__from(
    self_: &Tensor,
    from: i64,
    to: Option<i64>,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, RandomRange, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    let dtype = self_.dtype();
    let floating = dtype.float_limits();
    let mut base = from;
    let last = match to {
        Some(mut to) => {
            torch_check!(
                from < to,
                "random_ expects 'from' to be less than 'to', but got from={from} >= to={to}"
            );
            if let Some((digits, _)) = floating {
                base = update_from(from, dtype, digits)?;
                to = update_to(to, dtype, digits)?;
                torch_check!(
                    base < to,
                    "random_ expects 'from' casted to dtype to be less than 'to' casted to dtype, but \
                     got from={base} >= to={to}"
                );
            }
            to - 1
        }
        None if from == i64::MIN => {
            torch_check!(
                matches!(
                    dtype,
                    ScalarType::Long
                        | ScalarType::Double
                        | ScalarType::Float
                        | ScalarType::BFloat16
                ),
                "random_full_64_bits_range handles only int64, double, float and bfloat16"
            );
            return fill(self_, |iter| kernel(iter, RandomRange::Full, generator));
        }
        None => match (floating, dtype.integer_limits()) {
            (Some((digits, _)), _) => {
                base = update_from(from, dtype, digits)?;
                let last = 1 << digits;
                torch_check!(
                    base < last,
                    "random_ expects 'from' casted to dtype to be less than or equal to 'to_inc' \
                     casted to dtype, but got from={base} > to_inc={last}"
                );
                last
            }
            (_, Some((_, max))) => max as i64,
            _ => {
                return Err(crate::dispatch_macros::dtype_not_implemented("random_", dtype));
            }
        },
    };
    check_in_range(base, "from", dtype)?;
    check_in_range(last, "to - 1", dtype)?;
    if let Some((digits, _)) = floating {
        let limit = 1_i64 << digits;
        let ty = match dtype {
            ScalarType::Half => "c10::Half",
            ScalarType::BFloat16 => "c10::BFloat16",
            ScalarType::Float => "float",
            _ => "double",
        };
        for (name, value) in [("from", base), ("to - 1", last)] {
            if !(-limit..=limit).contains(&value) {
                torch2rust_c10::torch_warn!(
                    "{name} is out of bounds [-(2^{digits}), 2^{digits}]. Due to precision \
                     limitations {ty} can support discrete uniform distribution only within this \
                     range. This warning will become an error in version 1.7 release, please fix the \
                     code in advance"
                );
            }
        }
    }
    let range = (last as u64).wrapping_sub(base as u64).wrapping_add(1);
    fill(self_, |iter| kernel(iter, RandomRange::FromTo { range, base }, generator))
}

/// `random_.to` with the kernel of a backend.
pub fn random__to(
    self_: &Tensor,
    to: i64,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, RandomRange, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    random__from(self_, 0, Some(to), generator, kernel)
}

/// `random_` with the kernel of a backend.
pub fn random_(
    self_: &Tensor,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, RandomRange, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    fill(self_, |iter| kernel(iter, RandomRange::OfType, generator))
}

/// `uniform_` with the kernel of a backend, which gets the bounds.
pub fn uniform_(
    self_: &Tensor,
    from: f64,
    to: f64,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, f64, f64, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    let dtype = self_.dtype();
    if self_.is_complex() {
        let parts = ops::view_as_real::call(self_)?;
        ops::uniform_::call(&parts, from, to, generator)?;
        return Ok(self_.shallow_clone());
    }
    let Some((_, max)) = dtype.float_limits() else {
        return Err(crate::dispatch_macros::dtype_not_implemented("check_uniform_bounds", dtype));
    };
    torch_check!(from.abs() <= max, "from is out of bounds for {dtype}");
    torch_check!(to.abs() <= max, "to is out of bounds for {dtype}");
    torch_check!(
        from <= to,
        "uniform_ expects to return a [from, to) range, but found from={from} > to={to}"
    );
    torch_check!(
        to - from <= max,
        "uniform_ expects to-from <= the largest number of {dtype}, but found to={to} and \
         from={from}"
    );
    fill(self_, |iter| kernel(iter, from, to, generator))
}

fn check_std(std: f64) -> Result<()> {
    torch_check!(std >= 0.0, "normal expects std >= 0.0, but found std {std}");
    Ok(())
}

fn check_std_tensor(std: &Tensor) -> Result<()> {
    torch_check!(!std.is_complex(), "normal expects standard deviation to be non-complex");
    if std.numel() == 0 || std.is_meta() {
        return Ok(());
    }
    let smallest: f64 = ops::item::call(&ops::min::call(std)?)?.to()?;
    torch_check!(smallest >= 0.0, "normal expects all elements of std >= 0.0");
    Ok(())
}

/// `normal_` with the kernel of a backend. It gets the tensor itself, because the numbers of the CPU
/// depend on whether that is contiguous ([`crate::distributions_helper::normal_fill`]).
pub fn normal_(
    self_: &Tensor,
    mean: f64,
    std: f64,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&Tensor, f64, f64, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    check_std(std)?;
    if self_.is_complex() {
        kernel(&ops::view_as_real::call(self_)?, mean, std / std::f64::consts::SQRT_2, generator)?;
        return Ok(self_.shallow_clone());
    }
    if self_.numel() != 0 {
        kernel(self_, mean, std, generator)?;
    }
    Ok(self_.shallow_clone())
}

/// `normal.Tensor_float_out` for every backend.
pub fn normal_tensor_float_out(
    mean: &Tensor,
    std: f64,
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<Tensor> {
    check_std(std)?;
    // The shape that `out` has takes part in broadcasting, unlike for the other two.
    resize_output(out, &infer_size(&mean.sizes(), &out.sizes())?)?;
    ops::normal_::call(out, 0.0, std, generator)?;
    ops::add_::call(out, mean, Scalar::Long(1))
}

/// `normal.float_Tensor_out` for every backend.
pub fn normal_float_tensor_out(
    mean: f64,
    std: &Tensor,
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<Tensor> {
    check_std_tensor(std)?;
    resize_output(out, &std.sizes())?;
    ops::normal_::call(out, 0.0, 1.0, generator)?;
    ops::add__scalar::call(&ops::mul_::call(out, std)?, Scalar::Double(mean), Scalar::Long(1))
}

/// `normal.Tensor_Tensor_out` for every backend.
pub fn normal_tensor_tensor_out(
    mean: &Tensor,
    std: &Tensor,
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<Tensor> {
    check_std_tensor(std)?;
    resize_output(out, &infer_size(&mean.sizes(), &std.sizes())?)?;
    ops::normal_::call(out, 0.0, 1.0, generator)?;
    ops::add_::call(&ops::mul_::call(out, std)?, mean, Scalar::Long(1))
}

/// `normal.Tensor_float` for every backend.
pub fn normal_tensor_float(
    mean: &Tensor,
    std: f64,
    generator: Option<&Generator>,
) -> Result<Tensor> {
    check_std(std)?;
    let format = Some(MemoryFormat::Contiguous);
    let out = ops::empty_like::call(mean, None, None, None, None, format)?;
    ops::normal_tensor_float_out::call(mean, std, generator, &out)
}

/// `normal.float_Tensor` for every backend.
pub fn normal_float_tensor(
    mean: f64,
    std: &Tensor,
    generator: Option<&Generator>,
) -> Result<Tensor> {
    let format = Some(MemoryFormat::Contiguous);
    let out = ops::empty_like::call(std, None, None, None, None, format)?;
    ops::normal_float_tensor_out::call(mean, std, generator, &out)
}

/// `normal.Tensor_Tensor` for every backend.
pub fn normal_tensor_tensor(
    mean: &Tensor,
    std: &Tensor,
    generator: Option<&Generator>,
) -> Result<Tensor> {
    ops::normal_tensor_tensor_out::call(mean, std, generator, &empty_out(mean.options())?)
}

pub fn bernoulli(self_: &Tensor, generator: Option<&Generator>) -> Result<Tensor> {
    let format = Some(MemoryFormat::Contiguous);
    let result = ops::empty_like::call(self_, None, None, None, None, format)?;
    ops::bernoulli_::call(&result, self_, generator)
}

pub fn bernoulli_p(self_: &Tensor, p: f64, generator: Option<&Generator>) -> Result<Tensor> {
    let format = Some(MemoryFormat::Contiguous);
    let result = ops::empty_like::call(self_, None, None, None, None, format)?;
    ops::bernoulli__float::call(&result, p, generator)
}

/// `bernoulli.out` for every backend.
pub fn bernoulli_out(
    self_: &Tensor,
    generator: Option<&Generator>,
    out: &Tensor,
) -> Result<Tensor> {
    resize_output(out, &self_.sizes())?;
    ops::bernoulli_::call(out, self_, generator)
}

/// `bernoulli_.float` with the kernel of a backend, which gets the probability.
pub fn bernoulli__float(
    self_: &Tensor,
    p: f64,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, f64, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    torch_check!((0.0..=1.0).contains(&p), "bernoulli_ expects p to be in [0, 1], but got p={p}");
    assert_no_internal_overlap(&self_.meta())?;
    fill(self_, |iter| kernel(iter, p, generator))
}

/// `bernoulli_.Tensor` with the kernel of a backend. The input of the iterator has the
/// probabilities, which the kernel must check, in a type of its own.
pub fn bernoulli_(
    self_: &Tensor,
    p: &Tensor,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    torch_check_not_implemented!(
        p.is_floating_point(),
        "\"bernoulli_tensor_p\" not implemented for '{}'",
        p.dtype()
    );
    assert_no_internal_overlap(&self_.meta())?;
    if self_.numel() != 0 {
        TensorIteratorConfig::new()
            .check_all_same_dtype(false)
            .resize_outputs(false)
            .add_output(self_)
            .add_const_input(p)
            .build()?
            .run(|iter| kernel(iter, generator))?;
    }
    Ok(self_.shallow_clone())
}

/// `multinomial.out` with the kernel of a backend. It gets the probabilities, the number of samples,
/// whether the same category may be drawn again, the generator, and the output.
///
/// Without replacement, and for one sample, the CPU of the original divides each probability by a
/// number from an exponential distribution and takes the largest results.
pub fn multinomial_out(
    self_: &Tensor,
    num_samples: i64,
    replacement: bool,
    generator: Option<&Generator>,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, bool, Option<&Generator>, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(out.device() == self_.device(), "multinomial arguments must have the same device");
    let sizes = self_.sizes();
    torch_check!(matches!(sizes.len(), 1 | 2), "prob_dist must be 1 or 2 dim");
    torch_check!(
        self_.is_floating_point(),
        "multinomial only supports floating-point dtypes for input, got: {}",
        self_.dtype()
    );
    torch_check!(
        out.dtype() == ScalarType::Long,
        "multinomial expects Long tensor out, got: {}",
        out.dtype()
    );
    torch_check!(num_samples > 0, "cannot sample n_sample <= 0 samples");
    let categories = sizes[sizes.len() - 1];
    torch_check!(
        replacement || num_samples <= categories,
        "cannot sample n_sample > prob_dist.size(-1) samples without replacement"
    );
    torch_check!(categories <= 1 << 24, "number of categories cannot exceed 2^24");
    torch_check!(
        categories > 0 || sizes[0] == 0 && sizes.len() == 2,
        "invalid multinomial distribution (there are no categories)"
    );
    let shape = [sizes[0], num_samples];
    ops::resize_::call(out, if sizes.len() == 1 { &shape[1..] } else { &shape }, None)?;
    if out.numel() != 0 {
        kernel(self_, num_samples, replacement, generator, out)?;
    }
    Ok(out.shallow_clone())
}

/// `multinomial` for every backend.
pub fn multinomial(
    self_: &Tensor,
    num_samples: i64,
    replacement: bool,
    generator: Option<&Generator>,
) -> Result<Tensor> {
    let options = TensorOptions { dtype_opt: Some(ScalarType::Long), ..self_.options() };
    let out = empty_out(options)?;
    ops::multinomial_out::call(self_, num_samples, replacement, generator, &out)
}

#[derive(Clone, Copy, Debug)]
pub enum Distribution {
    Cauchy(f64, f64),
    Exponential(f64),
    Geometric(f64),
    LogNormal(f64, f64),
}

pub fn sample_(
    x: &Tensor,
    law: Distribution,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, Distribution, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    use Distribution::*;
    let dtype = x.dtype();
    match law {
        Cauchy(_, sigma) => {
            torch_check!(sigma > 0., "cauchy_ expects sigma > 0.0, but found sigma={sigma}");
            torch_check!(
                dtype.is_floating_type(),
                "Cauchy distribution requires a floating point dtype, got {dtype}"
            );
        }
        Exponential(lambda) => torch_check!(
            lambda > 0.,
            "exponential_ expects lambda > 0.0, but found lambda={lambda}"
        ),
        Geometric(p) => {
            torch_check!(p > 0. && p < 1., "geometric_ expects p to be in (0, 1), but got p={p}")
        }
        LogNormal(_, std) => {
            torch_check!(std > 0., "log_normal_ expects std > 0.0, but found std={std}")
        }
    }
    fill(x, |iter| {
        match law {
            Exponential(_) => torch_check!(
                dtype.is_floating_type(),
                "Exponential distribution requires a floating point dtype, got {dtype}"
            ),
            Geometric(_) => torch_check_not_implemented!(
                dtype.is_floating_type()
                    || (dtype.is_integral_type(false) && !dtype.is_barebones_unsigned_type()),
                "geometric_ not implemented for {dtype}"
            ),
            LogNormal(..) => torch_check_not_implemented!(
                dtype.is_floating_type(),
                "log_normal_ not implemented for {dtype}"
            ),
            Cauchy(..) => {}
        }
        kernel(iter, law, generator)
    })
}

/// Snapshot the weights on the device so validation and sampling see the same
/// values. The kernel may reuse this copy as scratch space between draws.
pub fn multinomial_gpu(
    input: &Tensor,
    samples: i64,
    replacement: bool,
    generator: Option<&Generator>,
    out: &Tensor,
    kernel: impl FnOnce(&Tensor, i64, bool, Option<&Generator>, &Tensor) -> Result<()>,
) -> Result<()> {
    assert_no_internal_overlap(&out.meta())?;
    let x = ops::clone::call(input, Some(MemoryFormat::Contiguous))?;
    let x = if x.dtype().is_reduced_floating_type() { x.try_to(ScalarType::Float)? } else { x };
    let minimum = |t: &Tensor| ops::item::call(&ops::min::call(t)?)?.to::<f64>();
    let max = ops::item::call(&ops::max::call(&x)?)?.to::<f64>()?;
    torch_check!(
        minimum(&x)? >= 0. && max.is_finite(),
        "probability tensor contains either infinity, NaN or element < 0"
    );
    let totals = ops::sum_dim_intlist::call(&x, Some(&[-1]), false, None)?;
    torch_check!(
        minimum(&totals)? > 0.,
        "invalid multinomial distribution (sum of probabilities <= 0)"
    );
    let result = ops::empty::call(
        &out.sizes(),
        Some(ScalarType::Long),
        None,
        Some(out.device()),
        None,
        None,
    )?;
    kernel(&x, samples, replacement, generator, &result)?;
    ops::copy_::call(out, &result, false)?;
    Ok(())
}

/// `ln(Gamma(k + 1))` for non-negative integer `k`.
fn lgamma_nat(k: f64) -> f64 {
    if k < 10.0 {
        let mut fact = 1.0_f64;
        for i in 2..=(k as u64) {
            fact *= i as f64;
        }
        return fact.ln();
    }
    let x = k + 1.0;
    let inv = 1.0 / x;
    let inv2 = inv * inv;
    (x - 0.5) * x.ln() - x
        + 0.5 * (2.0 * std::f64::consts::PI).ln()
        + inv
            * (1.0 / 12.0
                + inv2
                    * (-1.0 / 360.0
                        + inv2 * (1.0 / 1260.0 + inv2 * (-1.0 / 1680.0 + inv2 * (1.0 / 1188.0)))))
}

/// Adapted from NumPy's `distributions.c` (MIT, Copyright 2005 Robert Kern).
pub fn sample_poisson(lambda: f64, generator: &mut CPUGeneratorImpl) -> Result<i64> {
    torch_check!(lambda >= 0.0, "invalid Poisson rate, expected rate to be non-negative");
    if lambda >= 10.0 {
        let slam = lambda.sqrt();
        let loglam = lambda.ln();
        let b = 0.931 + 2.53 * slam;
        let a = -0.059 + 0.02483 * b;
        let invalpha = 1.1239 + 1.1328 / (b - 3.4);
        let vr = 0.9277 - 3.6224 / (b - 2.0);
        loop {
            let u = f64::unit(generator) - 0.5;
            let v = f64::unit(generator);
            let us = 0.5 - u.abs();
            let k = ((2.0 * a / us + b) * u + lambda + 0.43).floor();
            if us >= 0.07 && v <= vr {
                return Ok(k as i64);
            }
            if k < 0.0 || (us < 0.013 && v > us) {
                continue;
            }
            if v.ln() + invalpha.ln() - (a / (us * us) + b).ln()
                <= -lambda + k * loglam - lgamma_nat(k)
            {
                return Ok(k as i64);
            }
        }
    } else if lambda == 0.0 {
        Ok(0)
    } else {
        let enlam = (-lambda).exp();
        let mut x = 0_i64;
        let mut prod = 1.0_f64;
        loop {
            let u = f64::unit(generator);
            prod *= u;
            if prod > enlam {
                x += 1;
            } else {
                return Ok(x);
            }
        }
    }
}

/// Adapted from NumPy's `distributions.c` (MIT, Copyright 2005 Robert Kern).
pub fn sample_gamma_f64(mut alpha: f64, generator: &mut CPUGeneratorImpl) -> f64 {
    let normal = NormalDistribution::<f64>::new(0.0, 1.0);
    let mut scale = 1.0_f64;
    if alpha < 1.0 {
        if alpha == 0.0 {
            return 0.0;
        }
        scale *= (1.0 - f64::unit(generator)).powf(1.0 / alpha);
        alpha += 1.0;
    }
    let d = alpha - f64::from(1.0_f32 / 3.0_f32);
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let (x, y) = loop {
            let x = normal.sample(generator);
            let y = f64::affine(c, x, 1.0);
            if y > 0.0 {
                break (x, y);
            }
        };
        let v = y * y * y;
        let u = 1.0 - f64::unit(generator);
        let xx = x * x;
        if u < f64::affine(-f64::from(0.0331_f32), xx * xx, 1.0) {
            return scale * d * v;
        }
        if u.ln() < f64::affine(d, 1.0 - v + v.ln(), 0.5 * xx) {
            return scale * d * v;
        }
    }
}

/// Same as [`sample_gamma_f64`], matching PyTorch's `sample_gamma<float, double>` rounding.
pub fn sample_gamma_f32(mut alpha: f32, generator: &mut CPUGeneratorImpl) -> f32 {
    let normal = NormalDistribution::<f64>::new(0.0, 1.0);
    let mut scale = 1.0_f64;
    if alpha < 1.0 {
        if alpha == 0.0 {
            return 0.0;
        }
        scale *= (1.0 - f64::unit(generator)).powf(f64::from(1.0_f32 / alpha));
        alpha += 1.0;
    }
    let d = f64::from(alpha - 1.0_f32 / 3.0_f32);
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let (x, y) = loop {
            let x = normal.sample(generator);
            let y = 1.0 + c * x;
            if y > 0.0 {
                break (x, y);
            }
        };
        let v = y * y * y;
        let u = 1.0 - f64::unit(generator);
        let xx = x * x;
        if u < 1.0 - f64::from(0.0331_f32) * xx * xx {
            return (scale * d * v) as f32;
        }
        if u.ln() < 0.5 * xx + d * (1.0 - v + v.ln()) {
            return (scale * d * v) as f32;
        }
    }
}

/// Adapted from TensorFlow's `random_binomial_op.cc` (Apache-2.0, Copyright 2019 The TensorFlow Authors).
fn stirling_approx_tail(k: f64) -> f64 {
    const TAIL_VALUES: [f64; 10] = [
        0.0810614667953272,
        0.0413406959554092,
        0.0276779256849983,
        0.02079067210376509,
        0.0166446911898211,
        0.0138761288230707,
        0.0118967099458917,
        0.0104112652619720,
        0.00925546218271273,
        0.00833056343336287,
    ];
    if k < TAIL_VALUES.len() as f64 {
        return TAIL_VALUES[k as usize];
    }
    let kp1sq = (k + 1.0) * (k + 1.0);
    (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / 1260.0 / kp1sq) / kp1sq) / (k + 1.0)
}

fn binomial_inversion(count: f64, prob: f64, generator: &mut CPUGeneratorImpl) -> f64 {
    let mut geom_sum = 0.0_f64;
    let mut num_geom = 0.0_f64;
    let logprob = (-prob).ln_1p();
    loop {
        let u = f64::unit(generator);
        let geom = (u.ln() / logprob).ceil();
        geom_sum += geom;
        if geom_sum > count {
            break;
        }
        num_geom += 1.0;
    }
    num_geom
}

fn btrs(count: f64, prob: f64, is_f32: bool, generator: &mut CPUGeneratorImpl) -> f64 {
    let stddev = (count * prob * (1.0 - prob)).sqrt();
    let b = 1.15 + 2.53 * stddev;
    let a = -0.0873 + 0.0248 * b + 0.01 * prob;
    let c = count * prob + 0.5;
    let v_r = 0.92 - 4.2 / b;
    let r = prob / (1.0 - prob);
    let alpha = (2.83 + 5.1 / b) * stddev;
    let m = ((count + 1.0) * prob).floor();
    loop {
        let u = f64::unit(generator) - 0.5;
        let v = f64::unit(generator);
        let us = 0.5 - u.abs();
        let k_raw = ((2.0 * a / us + b) * u + c).floor();
        let k = if is_f32 { f64::from(k_raw as f32) } else { k_raw };
        if k < 0.0 || k > count {
            continue;
        }
        if us >= 0.07 && v <= v_r {
            return k;
        }
        let v_log = (v * alpha / (a / (us * us) + b)).ln();
        let upperbound = (m + 0.5) * ((m + 1.0) / (r * (count - m + 1.0))).ln()
            + (count + 1.0) * ((count - m + 1.0) / (count - k + 1.0)).ln()
            + (k + 0.5) * (r * (count - k + 1.0) / (k + 1.0)).ln()
            + stirling_approx_tail(m)
            + stirling_approx_tail(count - m)
            - stirling_approx_tail(k)
            - stirling_approx_tail(count - k);
        if v_log <= upperbound {
            return k;
        }
    }
}

/// Adapted from TensorFlow's `random_binomial_op.cc` (Apache-2.0, Copyright 2019 The TensorFlow Authors).
pub fn sample_binomial(
    count: f64,
    prob: f64,
    is_f32: bool,
    generator: &mut CPUGeneratorImpl,
) -> f64 {
    if count <= 0.0 || prob <= 0.0 {
        0.0
    } else if prob >= 1.0 {
        count
    } else if prob <= 0.5 {
        if count * prob >= 10.0 {
            btrs(count, prob, is_f32, generator)
        } else {
            binomial_inversion(count, prob, generator)
        }
    } else if prob > 0.5 {
        let qprob = if is_f32 { f64::from((1.0 - prob) as f32) } else { 1.0 - prob };
        let sub = if count * qprob >= 10.0 {
            btrs(count, qprob, is_f32, generator)
        } else {
            binomial_inversion(count, qprob, generator)
        };
        count - sub
    } else {
        f64::NAN
    }
}

/// Derived from the Cephes Math Library (3-Clause BSD License).
pub fn digamma_one(mut x: f64) -> f64 {
    const PSI_10: f64 = 2.25175258906672110764;
    if x == 0.0 {
        return f64::INFINITY;
    }
    let mut additional_summand = 0.0_f64;
    let x_is_integer = x == x.floor();
    if x < 0.0 {
        if x_is_integer {
            return f64::INFINITY;
        }
        additional_summand = -std::f64::consts::PI / (std::f64::consts::PI * x).tan();
        x = 1.0 - x;
    }
    let mut result = 0.0_f64;
    while x < 10.0 {
        result -= 1.0 / x;
        x += 1.0;
    }
    if x == 10.0 {
        return result + PSI_10 + additional_summand;
    }
    const A: [f64; 7] = [
        8.33333333333333333333E-2,
        -2.10927960927960927961E-2,
        7.57575757575757575758E-3,
        -4.16666666666666666667E-3,
        3.96825396825396825397E-3,
        -8.33333333333333333333E-3,
        8.33333333333333333333E-2,
    ];
    let mut y = 0.0_f64;
    if x < 1.0e17 {
        let z = 1.0 / (x * x);
        let mut p = A[0];
        for &c in &A[1..] {
            p = p * z + c;
        }
        y = z * p;
    }
    result + x.ln() - (0.5 / x) - y + additional_summand
}

pub fn standard_gamma_grad_one(alpha: f64, x: f64) -> f64 {
    if x < 0.8 {
        let mut numer = 1.0_f64;
        let mut denom = alpha;
        let mut series1 = numer / denom;
        let mut series2 = numer / (denom * denom);
        for i in 1..=5 {
            numer *= -x / i as f64;
            denom += 1.0;
            series1 += numer / denom;
            series2 += numer / (denom * denom);
        }
        let pow_x_alpha = x.powf(alpha);
        let gamma_pdf = x.powf(alpha - 1.0) * (-x).exp();
        let gamma_cdf = pow_x_alpha * series1;
        let gamma_cdf_alpha = (x.ln() - digamma_one(alpha)) * gamma_cdf - pow_x_alpha * series2;
        let result = -gamma_cdf_alpha / gamma_pdf;
        return if result.is_nan() { 0.0 } else { result };
    }
    if alpha > 8.0 {
        if 0.9 * alpha <= x && x <= 1.1 * alpha {
            let numer_1 = 1.0 + 24.0 * alpha * (1.0 + 12.0 * alpha);
            let numer_2 = 1440.0 * (alpha * alpha) + 6.0 * x * (53.0 - 120.0 * x)
                - 65.0 * x * x / alpha
                + alpha * (107.0 + 3600.0 * x);
            let denom = 1244160.0 * (alpha * alpha) * (alpha * alpha);
            return numer_1 * numer_2 / denom;
        }
        let denom = (8.0 * alpha).sqrt();
        let term2 = denom / (alpha - x);
        let term3 = (x - alpha - alpha * (x / alpha).ln()).powf(-1.5);
        let term23 = if x < alpha { term2 - term3 } else { term2 + term3 };
        let term1 = (x / alpha).ln() * term23
            - (2.0 / alpha).sqrt() * (alpha + x) / ((alpha - x) * (alpha - x));
        let stirling = 1.0 + 1.0 / (12.0 * alpha) * (1.0 + 1.0 / (24.0 * alpha));
        let numer = x * term1;
        return -stirling * numer / denom;
    }
    let u = (x / alpha).ln();
    let v = alpha.ln();
    const COEF_UV: [[f64; 8]; 3] = [
        [
            0.16009398,
            -0.094634809,
            0.025146376,
            -0.0030648343,
            1.0,
            0.32668115,
            0.10406089,
            0.0014179084,
        ],
        [
            0.53487893,
            0.1298071,
            0.065735949,
            -0.0015649758,
            0.16639465,
            0.020070113,
            -0.0035938915,
            -0.00058392623,
        ],
        [
            0.040121004,
            -0.0065914022,
            -0.0026286047,
            -0.0013441777,
            0.017050642,
            -0.0021309326,
            0.00085092367,
            -1.5247877e-07,
        ],
    ];
    let mut coef_v = [0.0_f64; 8];
    for i in 0..8 {
        coef_v[i] = COEF_UV[0][i] + u * (COEF_UV[1][i] + u * COEF_UV[2][i]);
    }
    let p = coef_v[0] + v * (coef_v[1] + v * (coef_v[2] + v * coef_v[3]));
    let q = coef_v[4] + v * (coef_v[5] + v * (coef_v[6] + v * coef_v[7]));
    (p / q).exp()
}

fn beta_grad_alpha_small(x: f64, alpha: f64, beta: f64) -> f64 {
    let factor = digamma_one(alpha) - digamma_one(alpha + beta) - x.ln();
    let mut numer = 1.0_f64;
    let mut series = numer / alpha * (factor + 1.0 / alpha);
    for i in 1..=10 {
        let ci = i as f64;
        numer *= (ci - beta) * x / ci;
        let denom = alpha + ci;
        series += numer / denom * (factor + 1.0 / denom);
    }
    let result = x * (1.0 - x).powf(-beta) * series;
    if result.is_nan() { 0.0 } else { result }
}

fn beta_grad_beta_small(x: f64, alpha: f64, beta: f64) -> f64 {
    let factor = digamma_one(alpha + beta) - digamma_one(beta);
    let mut numer = 1.0_f64;
    let mut betas = 1.0_f64;
    let mut dbetas = 0.0_f64;
    let mut series = factor / alpha;
    for i in 1..=8 {
        let ci = i as f64;
        numer *= -x / ci;
        dbetas = dbetas * (beta - ci) + betas;
        betas *= beta - ci;
        series += numer / (alpha + ci) * (dbetas + factor * betas);
    }
    let result = -(1.0 - x).powf(1.0 - beta) * series;
    if result.is_nan() { 0.0 } else { result }
}

fn beta_grad_alpha_mid(x: f64, alpha: f64, beta: f64) -> f64 {
    let total = alpha + beta;
    let mean = alpha / total;
    let std = (alpha * beta / (total + 1.0)).sqrt() / total;
    if mean - 0.1 * std <= x && x <= mean + 0.1 * std {
        let poly = 47.0 * x * (beta * beta) * (beta * beta)
            + alpha
                * ((43.0 + 20.0 * (16.0 + 27.0 * beta) * x) * (beta * beta) * beta
                    + alpha
                        * (3.0 * (59.0 + 180.0 * beta - 90.0 * x) * (beta * beta)
                            + alpha
                                * ((453.0 + 1620.0 * beta * (1.0 - x) - 455.0 * x) * beta
                                    + alpha * (8.0 * (1.0 - x) * (135.0 * beta - 11.0)))));
        let prefactor_num = (1.0 + 12.0 * alpha) * (1.0 + 12.0 * beta) / (total * total);
        let prefactor_den = 12960.0 * alpha * alpha * alpha * beta * beta * (1.0 + 12.0 * total);
        return prefactor_num / (1.0 - x) * poly / prefactor_den;
    }
    let prefactor = -x / (2.0 * alpha * beta / total).sqrt();
    let stirling = (1.0 + 1.0 / (12.0 * alpha) + 1.0 / (288.0 * alpha * alpha))
        * (1.0 + 1.0 / (12.0 * beta) + 1.0 / (288.0 * beta * beta))
        / (1.0 + 1.0 / (12.0 * total) + 1.0 / (288.0 * total * total));
    let term1_num =
        2.0 * (alpha * alpha) * (x - 1.0) + alpha * beta * (x - 1.0) - x * (beta * beta);
    let axbx = alpha * (x - 1.0) + beta * x;
    let term1_den = (2.0 * alpha / beta).sqrt() * total.powf(1.5) * axbx * axbx;
    let term1 = term1_num / term1_den;
    let term2 = 0.5 * (alpha / (total * x)).ln();
    let term3 = (8.0 * alpha * beta / total).sqrt() / (beta * x + alpha * (x - 1.0));
    let term4_base = beta * (beta / (total * (1.0 - x))).ln() + alpha * (alpha / (total * x)).ln();
    let term4 = term4_base.powf(-1.5);
    let term1234 = term1 + term2 * (term3 + if x < mean { term4 } else { -term4 });
    stirling * prefactor * term1234
}

pub fn dirichlet_grad_one(x: f64, alpha: f64, total: f64) -> f64 {
    let beta = total - alpha;
    let boundary = total * x * (1.0 - x);
    if x <= 0.5 && boundary < 2.5 {
        return beta_grad_alpha_small(x, alpha, beta);
    }
    if x >= 0.5 && boundary < 0.75 {
        return -beta_grad_beta_small(1.0 - x, beta, alpha);
    }
    if alpha > 6.0 && beta > 6.0 {
        return beta_grad_alpha_mid(x, alpha, beta);
    }
    const C: [[[[f64; 4]; 3]; 3]; 2] = [
        [
            [
                [1.003668233, -0.01061107488, -0.0657888334, 0.01201642863],
                [0.6336835991, -0.3557432599, 0.05486251648, -0.001465281033],
                [-0.03276231906, 0.004474107445, 0.002429354597, -0.0001557569013],
            ],
            [
                [0.221950385, -0.3187676331, 0.01799915743, 0.01074823814],
                [-0.2951249643, 0.06219954479, 0.01535556598, 0.001550077057],
                [0.02155310298, 0.004170831599, 0.001292462449, 6.976601077e-05],
            ],
            [
                [-0.05980841433, 0.008441916499, 0.01085618172, 0.002319392565],
                [0.02911413504, 0.01400243777, -0.002721828457, 0.000751041181],
                [0.005900514878, -0.001936558688, -9.495446725e-06, 5.385558597e-05],
            ],
        ],
        [
            [
                [1.0, -0.02924021934, -0.04438342661, 0.007285809825],
                [0.6357567472, -0.3473456711, 0.05454656494, -0.002407477521],
                [-0.03301322327, 0.004845219414, 0.00231480583, -0.0002307248149],
            ],
            [
                [0.5925320577, -0.1757678135, 0.01505928619, 0.000564515273],
                [0.1014815858, -0.06589186703, 0.01272886114, -0.0007316646956],
                [-0.007258481865, 0.001096195486, 0.0003934994223, -4.12701925e-05],
            ],
            [
                [0.06469649321, -0.0236701437, 0.002902096474, -5.896963079e-05],
                [0.001925008108, -0.002869809258, 0.0008000589141, -6.063713228e-05],
                [-0.0003477407336, 6.959756487e-05, 1.097287507e-05, -1.650964693e-06],
            ],
        ],
    ];
    let u = x.ln();
    let a = alpha.ln() - u;
    let b = total.ln() - a;
    let pow_u = [1.0, u, u * u];
    let pow_a = [1.0, a, a * a];
    let mut p = 0.0_f64;
    let mut q = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let ua = pow_u[i] * pow_a[j];
            p += ua
                * (C[0][i][j][0] + b * (C[0][i][j][1] + b * (C[0][i][j][2] + b * C[0][i][j][3])));
            q += ua
                * (C[1][i][j][0] + b * (C[1][i][j][1] + b * (C[1][i][j][2] + b * C[1][i][j][3])));
        }
    }
    let approx = x * (digamma_one(total) - digamma_one(alpha)) / beta;
    p / q * approx
}

pub fn poisson(
    self_: &Tensor,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    torch_check_not_implemented!(
        self_.dtype().is_floating_type(),
        "\"poisson\" not implemented for '{}'",
        self_.dtype()
    );
    let ret =
        ops::zeros::call(&self_.sizes(), Some(self_.dtype()), None, Some(self_.device()), None)?;
    if ret.numel() != 0 {
        TensorIteratorConfig::new()
            .add_output(&ret)
            .add_const_input(self_)
            .build()?
            .run(|iter| kernel(iter, generator))?;
    }
    Ok(ret)
}

pub fn binomial(
    count: &Tensor,
    prob: &Tensor,
    generator: Option<&Generator>,
    allow_reduced: bool,
    kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    torch_check_value!(
        count.is_floating_point(),
        "binomial only supports floating-point dtypes for count, got: {}",
        count.dtype()
    );
    torch_check_value!(
        prob.is_floating_point(),
        "binomial only supports floating-point dtypes for prob, got: {}",
        prob.dtype()
    );
    let ret =
        ops::zeros::call(&count.sizes(), Some(count.dtype()), None, Some(count.device()), None)?;
    let mut iter = TensorIteratorConfig::new()
        .add_output(&ret)
        .add_const_input(count)
        .add_const_input(prob)
        .build()?;
    let dtype = iter.dtype(0);
    torch_check_not_implemented!(
        matches!(dtype, ScalarType::Float | ScalarType::Double)
            || (allow_reduced && dtype.is_reduced_floating_type()),
        "\"binomial\" not implemented for '{}'",
        dtype
    );
    if iter.numel() != 0 {
        iter.run(|iter| kernel(iter, generator))?;
    }
    Ok(ret)
}

pub fn standard_gamma(
    self_: &Tensor,
    generator: Option<&Generator>,
    allow_reduced: bool,
    kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    let dtype = self_.dtype();
    torch_check_not_implemented!(
        matches!(dtype, ScalarType::Float | ScalarType::Double)
            || (allow_reduced && dtype.is_reduced_floating_type()),
        "\"_standard_gamma\" not implemented for '{}'",
        dtype
    );
    let ret = ops::zeros::call(&self_.sizes(), Some(dtype), None, Some(self_.device()), None)?;
    if ret.numel() != 0 {
        TensorIteratorConfig::new()
            .add_output(&ret)
            .add_const_input(self_)
            .build()?
            .run(|iter| kernel(iter, generator))?;
    }
    Ok(ret)
}

pub fn standard_gamma_grad(
    self_: &Tensor,
    output: &Tensor,
    allow_reduced: bool,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let ret = ops::empty::call(
        &self_.sizes(),
        Some(self_.dtype()),
        None,
        Some(self_.device()),
        None,
        None,
    )?;
    let mut iter = TensorIteratorConfig::new()
        .add_output(&ret)
        .add_const_input(self_)
        .add_const_input(output)
        .build()?;
    let dtype = iter.dtype(0);
    torch_check_not_implemented!(
        matches!(dtype, ScalarType::Float | ScalarType::Double)
            || (allow_reduced && dtype.is_reduced_floating_type()),
        "\"_standard_gamma_grad\" not implemented for '{}'",
        dtype
    );
    if iter.numel() != 0 {
        iter.run(kernel)?;
    }
    Ok(ret)
}

pub fn sample_dirichlet(
    self_: &Tensor,
    generator: Option<&Generator>,
    allow_reduced: bool,
    kernel: impl FnOnce(&Tensor, &Tensor, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    let dtype = self_.dtype();
    torch_check_not_implemented!(
        matches!(dtype, ScalarType::Float | ScalarType::Double)
            || (allow_reduced && dtype.is_reduced_floating_type()),
        "\"_sample_dirichlet\" not implemented for '{}'",
        dtype
    );
    let ret = ops::zeros::call(&self_.sizes(), Some(dtype), None, Some(self_.device()), None)?;
    if ret.numel() != 0 {
        kernel(self_, &ret, generator)?;
    }
    Ok(ret)
}

pub fn dirichlet_grad(
    x: &Tensor,
    alpha: &Tensor,
    total: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let ret = ops::empty::call(&x.sizes(), Some(x.dtype()), None, Some(x.device()), None, None)?;
    let mut iter = TensorIteratorConfig::new()
        .add_output(&ret)
        .add_const_input(x)
        .add_const_input(alpha)
        .add_const_input(total)
        .build()?;
    let dtype = iter.dtype(0);
    torch_check_not_implemented!(
        matches!(dtype, ScalarType::Float | ScalarType::Double),
        "\"_dirichlet_grad\" not implemented for '{}'",
        dtype
    );
    if iter.numel() != 0 {
        iter.run(kernel)?;
    }
    Ok(ret)
}
