// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Distributions.cpp (missing: operators outside selection.rs)
//   merged  aten/src/ATen/native/DistributionTemplates.h

//! Random numbers in tensors. The checks are here, and backends draw the numbers. The kernels of the
//! CPU find the distributions in [`crate::distributions_helper`].

use crate::expand_utils::infer_size;
use crate::memory_overlap::assert_no_internal_overlap;
use crate::native::resize::resize_output;
use crate::native::unary_ops::empty_out;
use crate::{Generator, Tensor, TensorIterator, TensorIteratorConfig, at_dispatch, ops};
use torch2rust_c10::{
    MemoryFormat, Result, Scalar, ScalarType, TensorOptions, bf16, convert, f16, torch_check,
    torch_check_not_implemented,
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
    input:&Tensor,samples:i64,replacement:bool,generator:Option<&Generator>,out:&Tensor,
    kernel:impl FnOnce(&Tensor,i64,bool,Option<&Generator>,&Tensor)->Result<()>,
)->Result<()>{
    assert_no_internal_overlap(&out.meta())?;
    let x=ops::clone::call(input,Some(MemoryFormat::Contiguous))?;
    let x=if x.dtype().is_reduced_floating_type() { x.try_to(ScalarType::Float)? } else {x};
    let minimum=|t:&Tensor| ops::item::call(&ops::min::call(t)?)?.to::<f64>();
    let max=ops::item::call(&ops::max::call(&x)?)?.to::<f64>()?;
    torch_check!(minimum(&x)? >= 0. && max.is_finite(),"probability tensor contains either infinity, NaN or element < 0");
    let totals=ops::sum_dim_intlist::call(&x,Some(&[-1]),false,None)?;
    torch_check!(minimum(&totals)?>0.,"invalid multinomial distribution (sum of probabilities <= 0)");
    let result=ops::empty::call(&out.sizes(),Some(ScalarType::Long),None,Some(out.device()),None,None)?;
    kernel(&x,samples,replacement,generator,&result)?;
    ops::copy_::call(out,&result,false)?;
    Ok(())
}
