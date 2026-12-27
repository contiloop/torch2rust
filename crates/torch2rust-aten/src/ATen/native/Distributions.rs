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

fn check_dtype(dtype: ScalarType, allow_reduced: bool, name: &str) -> Result<()> {
    torch_check_not_implemented!(
        matches!(dtype, ScalarType::Float | ScalarType::Double)
            || (allow_reduced && dtype.is_reduced_floating_type()),
        "\"{name}\" not implemented for '{dtype}'"
    );
    Ok(())
}

/// Values of `stirling_approx_tail` below 10.
pub const STIRLING_TAIL: &[f64] = &[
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

/// The asymptotic series of the digamma function, from the highest power of `1 / x²` down.
pub const DIGAMMA_SERIES: &[f64] = &[
    8.33333333333333333333E-2,
    -2.10927960927960927961E-2,
    7.57575757575757575758E-3,
    -4.16666666666666666667E-3,
    3.96825396825396825397E-3,
    -8.33333333333333333333E-3,
    8.33333333333333333333E-2,
];

/// Coefficients of the rational function in `standard_gamma_grad_one`. A row belongs to a power of `u`.
/// Its first half is the numerator.
pub const STANDARD_GAMMA_GRAD: [[f64; 8]; 3] = [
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

/// Coefficients of the rational function in `dirichlet_grad_one`: numerator and denominator, then the
/// powers of `u`, `a` and `b`.
pub const DIRICHLET_GRAD: [[[[f64; 4]; 3]; 3]; 2] = [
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

/// `ln(k!)` for an integer `k` that is not negative.
fn ln_factorial(k: f64) -> f64 {
    if k < 10.0 {
        return ((2..=k as u64).product::<u64>() as f64).ln();
    }
    let x = k + 1.0;
    let t = 1.0 / (x * x);
    let series = 1.0 / 12.0
        + t * (-1.0 / 360.0 + t * (1.0 / 1260.0 + t * (-1.0 / 1680.0 + t * (1.0 / 1188.0))));
    (x - 0.5) * x.ln() - x + 0.5 * std::f64::consts::TAU.ln() + series / x
}

/// An integer from the Poisson distribution.
pub fn sample_poisson(lambda: f64, generator: &mut CPUGeneratorImpl) -> Result<f64> {
    torch_check!(lambda >= 0.0, "invalid Poisson rate, expected rate to be non-negative");
    if lambda == 0.0 {
        return Ok(0.0);
    }
    if lambda < 10.0 {
        let enlam = (-lambda).exp();
        let (mut x, mut prod) = (0.0, f64::unit(generator));
        while prod > enlam {
            x += 1.0;
            prod *= f64::unit(generator);
        }
        return Ok(x);
    }
    // The transformed rejection method (Hoermann, 1993).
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
            return Ok(k);
        }
        if k < 0.0 || (us < 0.013 && v > us) {
            continue;
        }
        if v.ln() + invalpha.ln() - (a / (us * us) + b).ln()
            <= -lambda + k * loglam - ln_factorial(k)
        {
            return Ok(k);
        }
    }
}

fn stirling_approx_tail(k: f64) -> f64 {
    if let Some(tail) = STIRLING_TAIL.get(k as usize) {
        return *tail;
    }
    let kp1sq = (k + 1.0) * (k + 1.0);
    (1.0 / 12.0 - (1.0 / 360.0 - 1.0 / 1260.0 / kp1sq) / kp1sq) / (k + 1.0)
}

/// Approximate reparameterized gradient of Beta(x, alpha, beta) by alpha. Assumes that alpha and beta are
/// large, and uses a Rice saddle point expansion.
fn beta_grad_alpha_mid(x: f64, alpha: f64, beta: f64) -> f64 {
    let total = alpha + beta;
    let mean = alpha / total;
    let std = (alpha * beta / (total + 1.0)).sqrt() / total;
    if mean - 0.1 * std <= x && x <= mean + 0.1 * std {
        // Avoid the singularity at x = mean.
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
    let term3 = (8.0 * alpha * beta / total).sqrt() / axbx;
    let term4_base = beta * (beta / (total * (1.0 - x))).ln() + alpha * (alpha / (total * x)).ln();
    let term4 = term4_base.powf(-1.5);
    let term1234 = term1 + term2 * (term3 + if x < mean { term4 } else { -term4 });
    stirling * prefactor * term1234
}

/// The functions of `Distributions.h` for the type of the elements. The original computes some of their
/// steps in that type and others in `f64`, which decides the digits of the results and now and then
/// which number is drawn.
pub trait Sampled: Real + PartialOrd {
    /// The smallest normal number.
    const SMALLEST: Self;

    /// A number from the gamma distribution with the scale 1.
    fn sample_gamma(alpha: Self, generator: &mut CPUGeneratorImpl) -> Self;

    /// How many of `count` trials succeed with the probability `prob`.
    fn sample_binomial(count: Self, prob: Self, generator: &mut CPUGeneratorImpl) -> Self;

    fn digamma_one(x: Self) -> Self;

    /// The reparameterized gradient `-(d/dalpha cdf(x; alpha)) / pdf(x; alpha)` of a number from the
    /// gamma distribution.
    fn standard_gamma_grad_one(alpha: Self, x: Self) -> Self;

    /// The same for a number from a beta distribution, divided by `1 - x`. `total` is `alpha + beta`.
    fn dirichlet_grad_one(x: Self, alpha: Self, total: Self) -> Self;
}

macro_rules! sampled {
    ($($T:ident)*) => { $(
        impl Sampled for $T {
            const SMALLEST: $T = $T::MIN_POSITIVE;

            fn sample_gamma(mut alpha: $T, generator: &mut CPUGeneratorImpl) -> $T {
                let normal = NormalDistribution::<f64>::new(0.0, 1.0);
                let mut scale = 1.0;
                // A larger alpha is accepted more often.
                if alpha < 1.0 {
                    if alpha == 0.0 {
                        return 0.0;
                    }
                    scale *= (1.0 - f64::unit(generator)).powf(f64::from(1.0 / alpha));
                    alpha += 1.0;
                }
                // The acceptance-rejection method of Marsaglia and Tsang (2000).
                let d = f64::from(alpha - $T::from(1.0_f32 / 3.0));
                if d.is_nan() || d < 0.0 {
                    // The original never returns.
                    return $T::NAN;
                }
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
                    if u < f64::affine(-f64::from(0.0331_f32) * xx, xx, 1.0)
                        || u.ln() < f64::affine(0.5, xx, d * (1.0 - v + v.ln()))
                    {
                        return (scale * d * v) as $T;
                    }
                }
            }

            fn sample_binomial(count: $T, prob: $T, generator: &mut CPUGeneratorImpl) -> $T {
                fn binomial_inversion(count: $T, prob: $T, generator: &mut CPUGeneratorImpl) -> $T {
                    let logprob = f64::from((-prob).ln_1p());
                    let (mut geom_sum, mut num_geom) = (0.0, 0.0);
                    loop {
                        geom_sum += (f64::unit(generator).ln() / logprob).ceil();
                        if geom_sum > f64::from(count) {
                            return num_geom;
                        }
                        num_geom += 1.0;
                    }
                }

                fn btrs(count: $T, prob: $T, generator: &mut CPUGeneratorImpl) -> $T {
                    let stddev = f64::from((count * prob * (1.0 - prob)).sqrt());
                    let b = 1.15 + 2.53 * stddev;
                    let a = -0.0873 + 0.0248 * b + 0.01 * f64::from(prob);
                    let c = f64::from(count * prob) + 0.5;
                    let v_r = 0.92 - 4.2 / b;
                    let r = f64::from(prob / (1.0 - prob));
                    let alpha = (2.83 + 5.1 / b) * stddev;
                    let m = f64::from(((count + 1.0) * prob).floor());
                    let n = f64::from(count);
                    loop {
                        let u = f64::unit(generator) - 0.5;
                        let v = f64::unit(generator);
                        let us = 0.5 - u.abs();
                        let k = ((2.0 * a / us + b) * u + c).floor() as $T;
                        if k < 0.0 || k > count {
                            continue;
                        }
                        // Here the box is tight.
                        if us >= 0.07 && v <= v_r {
                            return k;
                        }
                        let v = (v * alpha / (a / (us * us) + b)).ln();
                        let rest = f64::from(count - k + 1.0);
                        let k_ = f64::from(k);
                        let upperbound = (m + 0.5) * ((m + 1.0) / (r * (n - m + 1.0))).ln()
                            + f64::from(count + 1.0) * ((n - m + 1.0) / rest).ln()
                            + (k_ + 0.5) * (r * rest / f64::from(k + 1.0)).ln()
                            + stirling_approx_tail(m)
                            + stirling_approx_tail(n - m)
                            - stirling_approx_tail(k_)
                            - stirling_approx_tail(f64::from(count - k));
                        if v <= upperbound {
                            return k;
                        }
                    }
                }

                let draw = |prob: $T, generator: &mut CPUGeneratorImpl| {
                    if count * prob >= 10.0 {
                        btrs(count, prob, generator)
                    } else {
                        binomial_inversion(count, prob, generator)
                    }
                };
                if count <= 0.0 || prob <= 0.0 {
                    0.0
                } else if prob >= 1.0 {
                    count
                } else if count.is_nan() || prob.is_nan() {
                    // For a count that is not a number, the original never returns.
                    $T::NAN
                } else if prob <= 0.5 {
                    draw(prob, generator)
                } else {
                    count - draw((1.0 - f64::from(prob)) as $T, generator)
                }
            }

            fn digamma_one(mut x: $T) -> $T {
                const PI: $T = std::$T::consts::PI;
                const PSI_10: f64 = 2.25175258906672110764;
                if x == 0.0 || (x < 0.0 && x == x.floor()) {
                    return $T::INFINITY;
                }
                let mut additional_summand = 0.0;
                if x < 0.0 {
                    additional_summand = f64::from(-PI / (PI * x).tan());
                    x = 1.0 - x;
                }
                let mut result = 0.0;
                while x < 10.0 {
                    result -= f64::from(1.0 / x);
                    x += 1.0;
                }
                if x == 10.0 {
                    return (result + PSI_10 + additional_summand) as $T;
                }
                let y = if f64::from(x) < f64::from(1.0e17_f32) {
                    let z = 1.0 / f64::from(x * x);
                    z * DIGAMMA_SERIES.iter().fold(0.0, |sum, c| sum * z + c)
                } else {
                    0.0
                };
                (result + f64::from(x.ln()) - f64::from(0.5 / x) - y + additional_summand) as $T
            }

            fn standard_gamma_grad_one(alpha: $T, x: $T) -> $T {
                let [alpha, x] = [alpha, x].map(f64::from);
                // A Taylor series for small x.
                if x < f64::from(0.8_f32) {
                    let (mut numer, mut denom) = (1.0, alpha);
                    let mut series1 = numer / denom;
                    let mut series2 = numer / (denom * denom);
                    for i in 1..=5 {
                        numer *= -x / f64::from(i);
                        denom += 1.0;
                        series1 += numer / denom;
                        series2 += numer / (denom * denom);
                    }
                    let pow_x_alpha = x.powf(alpha);
                    let gamma_pdf = x.powf(alpha - 1.0) * (-x).exp();
                    let gamma_cdf = pow_x_alpha * series1;
                    let gamma_cdf_alpha =
                        (x.ln() - f64::digamma_one(alpha)) * gamma_cdf - pow_x_alpha * series2;
                    let result = -gamma_cdf_alpha / gamma_pdf;
                    return if result.is_nan() { 0.0 } else { result as $T };
                }
                // A Rice saddle point expansion for large alpha.
                if alpha > 8.0 {
                    if f64::from(0.9_f32) * alpha <= x && x <= f64::from(1.1_f32) * alpha {
                        let numer_1 = 1.0 + 24.0 * alpha * (1.0 + 12.0 * alpha);
                        let numer_2 = 1440.0 * (alpha * alpha) + 6.0 * x * (53.0 - 120.0 * x)
                            - 65.0 * x * x / alpha
                            + alpha * (107.0 + 3600.0 * x);
                        let denom = 1244160.0 * (alpha * alpha) * (alpha * alpha);
                        return (numer_1 * numer_2 / denom) as $T;
                    }
                    let denom = (8.0 * alpha).sqrt();
                    let term2 = denom / (alpha - x);
                    let term3 = (x - alpha - alpha * (x / alpha).ln()).powf(-1.5);
                    let term23 = if x < alpha { term2 - term3 } else { term2 + term3 };
                    let term1 = (x / alpha).ln() * term23
                        - (2.0 / alpha).sqrt() * (alpha + x) / ((alpha - x) * (alpha - x));
                    let stirling = 1.0 + 1.0 / (12.0 * alpha) * (1.0 + 1.0 / (24.0 * alpha));
                    return (-stirling * (x * term1) / denom) as $T;
                }
                // A rational function of two variables.
                let u = (x / alpha).ln();
                let v = alpha.ln();
                let c: [f64; 8] = std::array::from_fn(|i| {
                    let [c0, c1, c2] = STANDARD_GAMMA_GRAD.map(|row| row[i]);
                    c0 + u * (c1 + u * c2)
                });
                let p = c[0] + v * (c[1] + v * (c[2] + v * c[3]));
                let q = c[4] + v * (c[5] + v * (c[6] + v * c[7]));
                (p / q).exp() as $T
            }

            fn dirichlet_grad_one(x: $T, alpha: $T, total: $T) -> $T {
                /// By alpha, for x close to 0, from a Taylor series.
                fn beta_grad_alpha_small(x: $T, alpha: $T, beta: $T) -> $T {
                    let factor = $T::digamma_one(alpha) - $T::digamma_one(alpha + beta) - x.ln();
                    let mut numer = 1.0;
                    let mut series = numer / alpha * (factor + 1.0 / alpha);
                    for i in 1..=10_u8 {
                        let i = $T::from(i);
                        numer *= (i - beta) * x / i;
                        let denom = alpha + i;
                        series += numer / denom * (factor + 1.0 / denom);
                    }
                    let result = x * (1.0 - x).powf(-beta) * series;
                    if result.is_nan() { 0.0 } else { result }
                }

                /// By beta, for x close to 0, from a Taylor series.
                fn beta_grad_beta_small(x: $T, alpha: $T, beta: $T) -> $T {
                    let factor = $T::digamma_one(alpha + beta) - $T::digamma_one(beta);
                    let (mut numer, mut betas, mut dbetas) = (1.0, 1.0, 0.0);
                    let mut series = factor / alpha;
                    for i in 1..=8_u8 {
                        let i = $T::from(i);
                        numer *= -x / i;
                        dbetas = dbetas * (beta - i) + betas;
                        betas *= beta - i;
                        series += numer / (alpha + i) * (dbetas + factor * betas);
                    }
                    let result = -(1.0 - x).powf(1.0 - beta) * series;
                    if result.is_nan() { 0.0 } else { result }
                }

                let beta = total - alpha;
                let boundary = total * x * (1.0 - x);
                if x <= 0.5 && boundary < 2.5 {
                    return beta_grad_alpha_small(x, alpha, beta);
                }
                if x >= 0.5 && boundary < 0.75 {
                    return -beta_grad_beta_small(1.0 - x, beta, alpha);
                }
                let [x_, alpha_, total_] = [x, alpha, total].map(f64::from);
                let beta_ = total_ - alpha_;
                if alpha > 6.0 && beta > 6.0 {
                    return beta_grad_alpha_mid(x_, alpha_, beta_) as $T;
                }
                // A rational correction to an analytic approximation.
                let u = x_.ln();
                let a = alpha_.ln() - u;
                let b = total_.ln() - a;
                let [p, q] = DIRICHLET_GRAD.map(|by_u| {
                    let mut sum = 0.0;
                    for (by_a, pow_u) in by_u.iter().zip([1.0, u, u * u]) {
                        for (c, pow_a) in by_a.iter().zip([1.0, a, a * a]) {
                            sum += pow_u * pow_a * (c[0] + b * (c[1] + b * (c[2] + b * c[3])));
                        }
                    }
                    sum
                });
                let digammas = $T::digamma_one(total) - $T::digamma_one(alpha);
                (p / q * (x_ * f64::from(digammas) / beta_)) as $T
            }
        }
    )* };
}

sampled! { f32 f64 }

/// `poisson` with the kernel of a backend. The input of the iterator has the rates, which the kernel must
/// check.
pub fn poisson(
    self_: &Tensor,
    generator: Option<&Generator>,
    kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    let dtype = self_.dtype();
    check_dtype(dtype, true, "poisson")?;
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

/// Checks the rates of `poisson` before a kernel that has no way to report them.
pub fn check_poisson_rates(rates: &Tensor) -> Result<()> {
    if rates.numel() != 0 {
        let smallest: f64 = ops::item::call(&ops::min::call(rates)?)?.to()?;
        torch_check!(smallest >= 0.0, "invalid Poisson rate, expected rate to be non-negative");
    }
    Ok(())
}

/// `binomial` with the kernel of a backend. The inputs of the iterator are the count and the probability.
pub fn binomial(
    count: &Tensor,
    prob: &Tensor,
    generator: Option<&Generator>,
    allow_reduced: bool,
    kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    for (name, tensor) in [("count", count), ("prob", prob)] {
        torch_check_value!(
            tensor.is_floating_point(),
            "binomial only supports floating-point dtypes for {name}, got: {}",
            tensor.dtype()
        );
    }
    let dtype = count.dtype();
    let ret = ops::zeros::call(&count.sizes(), Some(dtype), None, Some(count.device()), None)?;
    let mut iter = TensorIteratorConfig::new()
        .add_output(&ret)
        .add_const_input(count)
        .add_const_input(prob)
        .build()?;
    check_dtype(dtype, allow_reduced, "binomial")?;
    if iter.numel() != 0 {
        iter.run(|iter| kernel(iter, generator))?;
    }
    Ok(ret)
}

/// `_standard_gamma` with the kernel of a backend. The result of the kernel is at least the smallest
/// normal number of the output's type.
pub fn standard_gamma(
    self_: &Tensor,
    generator: Option<&Generator>,
    allow_reduced: bool,
    kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
) -> Result<Tensor> {
    let dtype = self_.dtype();
    check_dtype(dtype, allow_reduced, "_standard_gamma")?;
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

/// `_sample_dirichlet` with two kernels of a backend: that of [`standard_gamma`], whose output has the type
/// `gamma_dtype`, and one that divides its first input by the second and keeps the ratio between 0 and 1,
/// both excluded.
pub fn sample_dirichlet(
    self_: &Tensor,
    generator: Option<&Generator>,
    allow_reduced: bool,
    gamma_dtype: Option<ScalarType>,
    gamma_kernel: impl FnOnce(&mut TensorIterator, Option<&Generator>) -> Result<()>,
    ratio_kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let (sizes, dtype, device) = (self_.sizes(), self_.dtype(), Some(self_.device()));
    check_dtype(dtype, allow_reduced, "_sample_dirichlet")?;
    let ret = ops::zeros::call(&sizes, Some(dtype), None, device, None)?;
    if ret.numel() == 0 {
        return Ok(ret);
    }
    let gamma = match gamma_dtype {
        Some(gamma_dtype) => ops::zeros::call(&sizes, Some(gamma_dtype), None, device, None)?,
        None => ret.shallow_clone(),
    };
    TensorIteratorConfig::new()
        .check_all_same_dtype(false)
        .add_output(&gamma)
        .add_const_input(self_)
        .build()?
        .run(|iter| gamma_kernel(iter, generator))?;
    let gamma_sum = ops::sum_dim_intlist::call(&gamma, Some(&[-1]), true, None)?;
    TensorIteratorConfig::new()
        .check_all_same_dtype(false)
        .add_output(&ret)
        .add_const_input(&gamma)
        .add_const_input(&gamma_sum)
        .build()?
        .run(ratio_kernel)?;
    Ok(ret)
}

/// Runs a kernel for a result with the shape and the type of the first input.
fn like_first(
    inputs: &[&Tensor],
    allow_reduced: bool,
    name: &str,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    let (sizes, dtype) = (inputs[0].sizes(), inputs[0].dtype());
    let ret = ops::empty::call(&sizes, Some(dtype), None, Some(inputs[0].device()), None, None)?;
    let config = TensorIteratorConfig::new().add_output(&ret);
    let mut iter =
        inputs.iter().fold(config, |config, input| config.add_const_input(input)).build()?;
    check_dtype(dtype, allow_reduced, name)?;
    if iter.numel() != 0 {
        iter.run(kernel)?;
    }
    Ok(ret)
}

/// `_standard_gamma_grad` with the kernel of a backend ([`Sampled::standard_gamma_grad_one`]).
pub fn standard_gamma_grad(
    self_: &Tensor,
    output: &Tensor,
    allow_reduced: bool,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    like_first(&[self_, output], allow_reduced, "_standard_gamma_grad", kernel)
}

/// `_dirichlet_grad` with the kernel of a backend ([`Sampled::dirichlet_grad_one`]).
pub fn dirichlet_grad(
    x: &Tensor,
    alpha: &Tensor,
    total: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator) -> Result<()>,
) -> Result<Tensor> {
    like_first(&[x, alpha, total], false, "_dirichlet_grad", kernel)
}

/// How the keys of the stateless generator become others.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyChange {
    /// Several keys for each one.
    Split,
    /// Another key for each number.
    FoldIn(i64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhiloxLaw {
    Uniform,
    Normal,
}

/// What a kernel fills a tensor with. An element is `x * scale + shift`.
#[derive(Debug, Clone)]
pub struct PhiloxFill {
    pub law: PhiloxLaw,
    /// Contiguous pairs of a seed and an offset.
    pub keys: Tensor,
    /// So many elements after each other, in the order of the dimensions, belong to a key.
    pub elements_per_key: i64,
    pub shift: f64,
    pub scale: f64,
}

fn check_key(key: &Tensor, name: &str) -> Result<()> {
    torch_check!(
        key.dim() >= 1 && key.size(-1) == 2,
        "{name}: key must have shape (*batch, 2), got shape {:?}",
        key.sizes()
    );
    torch_check!(
        key.dtype() == ScalarType::UInt64,
        "{name}: key must have dtype uint64, got {}",
        key.dtype()
    );
    Ok(())
}

fn contiguous_copy(tensor: &Tensor) -> Result<Tensor> {
    ops::clone::call(tensor, Some(MemoryFormat::Contiguous))
}

type KeyKernel = fn(&Tensor, KeyChange, &Tensor) -> Result<()>;

/// `_philox_key_split` with the kernel of a backend, which gets contiguous tensors.
pub fn philox_key_split(key: &Tensor, num_splits: i64, kernel: KeyKernel) -> Result<Tensor> {
    check_key(key, "_philox_key_split")?;
    torch_check!(
        num_splits > 0,
        "_philox_key_split: num_splits must be positive, got {num_splits}"
    );
    let mut sizes = key.sizes().to_vec();
    sizes.insert(0, num_splits);
    let (dtype, device) = (Some(key.dtype()), Some(key.device()));
    let output = ops::empty::call(&sizes, dtype, None, device, None, None)?;
    if key.numel() != 0 {
        kernel(&contiguous_copy(key)?, KeyChange::Split, &output)?;
    }
    Ok(output)
}

/// `_philox_key_fold_in` with the kernel of a backend, which gets contiguous tensors.
pub fn philox_key_fold_in(key: &Tensor, data: i64, kernel: KeyKernel) -> Result<Tensor> {
    check_key(key, "_philox_key_fold_in")?;
    let format = Some(MemoryFormat::Contiguous);
    let output = ops::empty_like::call(key, None, None, None, None, format)?;
    if key.numel() != 0 {
        kernel(&contiguous_copy(key)?, KeyChange::FoldIn(data), &output)?;
    }
    Ok(output)
}

/// `_philox_uniform_` and `_philox_normal_` with the kernel of a backend. `a` and `b` are the bounds, or
/// the mean and the standard deviation.
pub fn philox_fill_(
    self_: &Tensor,
    key: &Tensor,
    law: PhiloxLaw,
    (a, b): (f64, f64),
    kernel: impl FnOnce(&PhiloxFill, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    let name = match law {
        PhiloxLaw::Uniform => "_philox_uniform_",
        PhiloxLaw::Normal => "_philox_normal_",
    };
    let dtype = self_.dtype();
    check_dtype(dtype, true, name)?;
    torch_check!(
        self_.device() == key.device(),
        "{name}: self and key must be on the same device, got {} and {}",
        self_.device(),
        key.device()
    );
    check_key(key, name)?;
    assert_no_internal_overlap(&self_.meta())?;
    let (sizes, key_sizes) = (self_.sizes(), key.sizes());
    let mut batch = key_sizes.to_vec();
    let mut elements_per_key = self_.numel();
    if key.dim() > 1 {
        torch_check!(
            key.dim() == self_.dim() + 1,
            "{name}: batched key must have ndim == output ndim + 1, got key shape {key_sizes:?} with \
             output shape {sizes:?}"
        );
        // A key fills all dimensions at the end in which there is only one.
        let own = sizes.len()
            - key_sizes[..sizes.len()].iter().rev().take_while(|size| **size == 1).count();
        torch_check!(
            (0..own).all(|dim| key_sizes[dim] == 1 || key_sizes[dim] == sizes[dim]),
            "{name}: key batch shape {:?} is not broadcastable with output shape {sizes:?}",
            &key_sizes[..sizes.len()]
        );
        batch[..own].copy_from_slice(&sizes[..own]);
        elements_per_key = sizes[own..].iter().product();
    }
    if self_.numel() == 0 {
        return Ok(self_.shallow_clone());
    }
    let (shift, scale) = match law {
        PhiloxLaw::Normal => (a, b),
        // The original computes the difference of the bounds in the type of the elements as well.
        PhiloxLaw::Uniform => at_dispatch!(
            dtype, name, [Half: f16, BFloat16: bf16, Float: f32, Double: f64], T => {
                let round = |x: f64| convert::<f64, T>(convert::<T, f64>(x));
                Ok((round(a), round(round(b) - round(a))))
            }
        )?,
    };
    let keys = contiguous_copy(&ops::expand::call(key, &batch, false)?)?;
    kernel(&PhiloxFill { law, keys, elements_per_key, shift, scale }, self_)?;
    Ok(self_.shallow_clone())
}

/// `_fill_mem_eff_dropout_mask_` with the kernel of a backend, which gets the seed and the offset.
pub fn fill_mem_eff_dropout_mask_(
    self_: &Tensor,
    seed: i64,
    offset: i64,
    kernel: impl FnOnce(&Tensor, u64, u64) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(
        self_.is_contiguous(MemoryFormat::Contiguous) && self_.dtype() == ScalarType::Float,
        "_fill_mem_eff_dropout_mask_ expects a contiguous tensor of float32"
    );
    torch_check!(self_.dim() == 4, "_fill_mem_eff_dropout_mask_ expects four dimensions");
    if self_.numel() != 0 {
        kernel(self_, seed as u64, offset as u64)?;
    }
    Ok(self_.shallow_clone())
}
