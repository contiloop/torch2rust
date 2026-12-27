// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/_lowrank.py (missing: sparse inputs)

//! Randomized SVD and PCA on dense matrices and batches of matrices.

use crate::{Tensor, native::linear_algebra_utils::mh, ops};
use torch2rust_c10::{Result, ScalarType, torch_error};

type Factors = (Tensor, Tensor, Tensor);

/// Rank bound, power iterations and optional broadcastable shift for randomized SVD.
#[derive(Clone, Copy)]
pub struct SvdLowrankOpts<'a> {
    pub q: i64,
    pub niter: i64,
    pub m: Option<&'a Tensor>,
}

impl Default for SvdLowrankOpts<'_> {
    fn default() -> Self {
        Self { q: 6, niter: 2, m: None }
    }
}

/// The default rank is the smallest of six and the last two dimensions.
#[derive(Clone, Copy)]
pub struct PcaLowrankOpts {
    pub q: Option<i64>,
    pub center: bool,
    pub niter: i64,
}

impl Default for PcaLowrankOpts {
    fn default() -> Self {
        Self { q: None, center: true, niter: 2 }
    }
}

fn matrix_size(a: &Tensor) -> Result<(i64, i64)> {
    match a.sizes().as_slice() {
        [.., m, n] => Ok((*m, *n)),
        shape => Err(torch_error!(
            Value,
            "not enough values to unpack (expected 2, got {})",
            shape.len()
        )),
    }
}

// Keep the products separate so the broadcast shift need not be materialized.
fn project(a: &Tensor, shift: Option<&Tensor>, right: &Tensor) -> Result<Tensor> {
    let mut x = ops::matmul::call(a, right)?;
    if let Some(m) = shift {
        x = ops::sub::call(&x, &ops::matmul::call(m, right)?, 1.into())?;
    }
    Ok(ops::linalg_qr::call(&x, "reduced")?.0)
}

fn get_approximate_basis(a: &Tensor, q: i64, niter: i64, shift: Option<&Tensor>) -> Result<Tensor> {
    let dtype = match a.dtype() {
        t @ (ScalarType::Double | ScalarType::Half) => t,
        t if t.is_complex_type() => t,
        _ => ScalarType::Float,
    };
    // The same random matrix is used across every batch.
    let r = ops::randn::call(&[a.try_size(-1)?, q], Some(dtype), None, Some(a.device()), None)?;
    let mut basis = project(a, shift, &r)?;
    for _ in 0..niter {
        basis = project(&mh(a)?, shift.map(mh).transpose()?.as_ref(), &basis)?;
        basis = project(a, shift, &basis)?;
    }
    Ok(basis)
}

/// Returns U, S and V for the approximation U diag(S) Vᴴ of A minus the shift.
pub fn try_svd_lowrank_opts(a: &Tensor, opts: SvdLowrankOpts<'_>) -> Result<Factors> {
    let (m, n) = matrix_size(a)?;
    let mut shift = opts.m.map(|x| ops::expand::call(x, &a.sizes(), false)).transpose()?;
    let tall;
    let a = if m < n {
        tall = mh(a)?;
        shift = shift.as_ref().map(mh).transpose()?;
        &tall
    } else {
        a
    };
    let basis = get_approximate_basis(a, opts.q, opts.niter, shift.as_ref())?;
    let adjoint = mh(&basis)?;
    let mut b = ops::matmul::call(&adjoint, a)?;
    if let Some(shift) = shift {
        b = ops::sub::call(&b, &ops::matmul::call(&adjoint, &shift)?, 1.into())?;
    }
    let (u, s, vh) = ops::linalg_svd::call(&b, false, None)?;
    let u = ops::matmul::call(&basis, &u)?;
    let v = mh(&vh)?;
    Ok(if m < n { (v, s, u) } else { (u, s, v) })
}

/// Returns the low-rank factors after optional column centering.
pub fn try_pca_lowrank_opts(a: &Tensor, opts: PcaLowrankOpts) -> Result<Factors> {
    let (m, n) = matrix_size(a)?;
    let max = m.min(n);
    let q = opts.q.unwrap_or(max.min(6));
    if !(0..=max).contains(&q) {
        return Err(torch_error!(
            Value,
            "q(={q}) must be non-negative integer and not greater than min(m, n)={max}"
        ));
    }
    if opts.niter < 0 {
        return Err(torch_error!(Value, "niter(={}) must be non-negative integer", opts.niter));
    }
    let centered;
    let a = if opts.center {
        let mean = ops::mean_dim::call(a, Some(&[-2]), true, None)?;
        centered = ops::sub::call(a, &mean, 1.into())?;
        &centered
    } else {
        a
    };
    try_svd_lowrank_opts(a, SvdLowrankOpts { q, niter: opts.niter, m: None })
}

macro_rules! lowrank {
    ($plain:ident, $fallible:ident, $with:ident, $try_with:ident, $opts:ty) => {
        pub fn $fallible(a: &Tensor) -> Result<Factors> {
            $try_with(a, Default::default())
        }
        #[track_caller]
        pub fn $plain(a: &Tensor) -> Factors {
            $fallible(a).unwrap_or_else(|error| panic!("{error}"))
        }
        #[track_caller]
        pub fn $with(a: &Tensor, opts: $opts) -> Factors {
            $try_with(a, opts).unwrap_or_else(|error| panic!("{error}"))
        }
    };
}

lowrank!(svd_lowrank, try_svd_lowrank, svd_lowrank_opts, try_svd_lowrank_opts, SvdLowrankOpts<'_>);
lowrank!(pca_lowrank, try_pca_lowrank, pca_lowrank_opts, try_pca_lowrank_opts, PcaLowrankOpts);
