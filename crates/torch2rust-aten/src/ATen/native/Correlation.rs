// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/Correlation.cpp

use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check, torch_warn};

pub fn cov(
    x: &Tensor,
    correction: i64,
    fweights: Option<&Tensor>,
    aweights: Option<&Tensor>,
) -> Result<Tensor> {
    torch_check!(x.dim() <= 2, "cov(): expected input to have two or fewer dimensions");
    torch_check!(x.dtype() != ScalarType::Bool, "cov(): bool dtype is not supported for input");
    let input = if x.dim() < 2 { ops::view::call(x, &[1, -1])? } else { x.shallow_clone() };
    let n = input.try_size(1)?;
    for (name, w) in [("fweights", fweights), ("aweights", aweights)] {
        let Some(w) = w else { continue };
        torch_check!(
            w.dim() <= 1 && w.numel() == n,
            "cov(): expected one {name} value per observation"
        );
        let valid = if name == "fweights" {
            w.dtype().is_integral_type(false)
        } else {
            w.is_floating_point()
        };
        torch_check!(valid, "cov(): invalid dtype for {name}");
        torch_check!(
            n == 0 || ops::item::call(&w.try_min()?.try_ge_scalar(0)?)?.to::<bool>()?,
            "cov(): {name} cannot be negative"
        );
    }
    let w = match (fweights, aweights) {
        (Some(f), Some(a)) => Some(f.try_mul(a)?),
        (Some(v), None) | (None, Some(v)) => Some(v.shallow_clone()),
        _ => None,
    };
    let weighted = |v: &Tensor| match &w {
        Some(w) => v.try_mul(w),
        None => Ok(v.shallow_clone()),
    };
    let scalar = |v: i64| {
        ops::full::call(&[], v.into(), Some(ScalarType::Long), None, Some(x.device()), None)
    };
    let total = if let Some(w) = &w { w.try_sum()? } else { scalar(n)? };
    torch_check!(
        w.is_none() || ops::item::call(&total.try_ne_scalar(0)?)?.to::<bool>()?,
        "cov(): weights sum to zero, can't be normalized"
    );
    let avg =
        ops::sum_dim_intlist::call(&weighted(&input)?, Some(&[1]), false, None)?.try_div(&total)?;
    let factor = match (&w, aweights) {
        (None, _) => scalar(n.wrapping_sub(correction))?,
        _ if correction == 0 => total.shallow_clone(),
        (Some(_), None) => total.try_sub_scalar(correction)?,
        _ if fweights.is_none() && n == 1 && correction == 1 => scalar(0)?,
        (Some(w), Some(a)) => {
            total.try_sub(&w.try_mul(a)?.try_sum()?.try_mul_scalar(correction)?.try_div(&total)?)?
        }
    };
    if ops::item::call(&factor.try_le_scalar(0)?)?.to::<bool>()? {
        torch_warn!(
            "cov(): degrees of freedom is <= 0. Correction should be strictly less than the number of observations."
        );
        ops::zero_::call(&factor)?;
    }
    let centered = if n == 1 && fweights.is_some() != aweights.is_some() {
        ops::zero_::call(&input)?;
        if input.dtype().is_integral_type(false) { input.try_to(ScalarType::Float)? } else { input }
    } else {
        input.try_sub(&avg.try_unsqueeze(1)?)?
    };
    let rhs = ops::conj::call(&ops::t::call(&weighted(&centered)?)?)?;
    let mut c = ops::mm::call(&centered, &rhs)?;
    if c.is_complex() && (centered.try_size(0)? == 1 || n == 1) {
        let real = ops::real::call(&c)?;
        let zero = ops::zeros_like::call(&real, None, None, None, None, None)?;
        c = ops::complex::call(&real, &zero)?;
    }
    c.try_div(&factor)?.try_squeeze()
}

pub fn corrcoef(x: &Tensor) -> Result<Tensor> {
    let c = ops::cov::call(x, 1, None, None)?;
    if c.dim() == 0 {
        return c.try_div(&c);
    }
    let sd = ops::real::call(&ops::diagonal::call(&c, 0, 0, 1)?)?.try_sqrt()?;
    let r =
        c.try_div(&ops::view::call(&sd, &[-1, 1])?)?.try_div(&ops::view::call(&sd, &[1, -1])?)?;
    let clip = |v: &Tensor| ops::clamp::call(v, Some((-1).into()), Some(1.into()));
    if r.is_complex() {
        ops::complex::call(&clip(&ops::real::call(&r)?)?, &clip(&ops::imag::call(&r)?)?)
    } else {
        clip(&r)
    }
}
