// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/_lobpcg.py (missing: sparse inputs, scripting, mutable tracker parameters)

//! Block preconditioned conjugate gradients for symmetric eigenproblems.

use crate::{
    VariableList,
    custom_function::{Function, FunctionCtx, try_apply},
};
use std::sync::Arc;
use torch2rust_aten::{Generator, GeneratorOpts, Tensor, native::linear_algebra_utils::mt, ops};
use torch2rust_c10::{Result, ScalarType, torch_error};

/// An iteration observed after the residual and search space have been updated.
pub struct LobpcgStep<'a> {
    pub a: &'a Tensor,
    pub b: Option<&'a Tensor>,
    pub ik: Option<&'a Tensor>,
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub end: i64,
    pub niter: i64,
    pub tol: f64,
    pub largest: bool,
    pub method: &'a str,
    pub norms: [f64; 3],
    pub ortho: Option<&'a LobpcgOrthoOpts>,
    pub ortho_iteration: (i64, i64),
    pub ortho_errors: &'a [(String, f64)],
    pub x: &'a Tensor,
    pub e: &'a Tensor,
    pub r: &'a Tensor,
    pub s: &'a Tensor,
    pub rerr: &'a Tensor,
    pub step: i64,
    pub left: i64,
    pub converged: i64,
    pub batch: Option<i64>,
}

type Tracker<'a> = dyn Fn(&LobpcgStep<'_>) -> Result<bool> + Sync + 'a;

/// Optional inputs. A tracker returning true requests early termination.
#[derive(Default)]
pub struct LobpcgOpts<'a> {
    pub k: Option<i64>,
    pub b: Option<&'a Tensor>,
    pub x: Option<&'a Tensor>,
    pub n: Option<i64>,
    pub ik: Option<&'a Tensor>,
    pub niter: Option<i64>,
    pub tol: Option<f64>,
    pub largest: Option<bool>,
    pub method: Option<&'a str>,
    pub tracker: Option<&'a Tracker<'a>>,
    pub ortho_i_max: Option<i64>,
    pub ortho_j_max: Option<i64>,
    pub ortho_tol: Option<f64>,
    pub ortho_tol_drop: Option<f64>,
    pub ortho_tol_replace: Option<f64>,
    pub ortho_use_drop: bool,
}

fn mm(a: Option<&Tensor>, x: &Tensor) -> Result<Tensor> {
    a.map_or_else(|| Ok(x.shallow_clone()), |a| a.try_matmul(x))
}

fn gram(a: Option<&Tensor>, x: &Tensor) -> Result<Tensor> {
    mt(x)?.try_matmul(&mm(a, x)?)
}

fn eig(a: &Tensor, largest: bool) -> Result<(Tensor, Tensor)> {
    let (d, u) = ops::linalg_eigh::call(a, "U")?;
    if largest {
        Ok((ops::flip::call(&d, &[-1])?, ops::flip::call(&u, &[-1])?))
    } else {
        Ok((d, u))
    }
}

fn norm(x: &Tensor) -> Result<f64> {
    ops::linalg_vector_norm::call(x, 2.into(), None, false, None)?.try_item()?.to::<f64>()
}

fn eye(x: &Tensor) -> Result<Tensor> {
    ops::eye::call(x.try_size(-1)?, Some(x.dtype()), None, Some(x.device()), None)
}

fn diagonal(x: &Tensor) -> Result<Tensor> {
    ops::diagonal::call(x, 0, -2, -1)
}
fn embed(x: &Tensor) -> Result<Tensor> {
    ops::diag_embed::call(x, 0, -2, -1)
}
fn col(x: &Tensor) -> Result<Tensor> {
    ops::unsqueeze::call(x, -1)
}
fn take(x: &Tensor, start: i64, count: i64) -> Result<Tensor> {
    ops::narrow::call(x, -1, start, count)
}
fn rest(x: &Tensor, start: i64) -> Result<Tensor> {
    take(x, start, x.try_size(-1)? - start)
}
fn indices(mask: &Tensor) -> Result<Tensor> {
    ops::reshape::call(&ops::nonzero::call(mask)?, &[-1])
}

fn rayleigh_ritz(
    a: &Tensor,
    b: Option<&Tensor>,
    s: &Tensor,
    largest: bool,
) -> Result<(Tensor, Tensor)> {
    let g = gram(b, s)?;
    let d = ops::rsqrt::call(&diagonal(&g)?)?;
    let r = ops::linalg_cholesky::call(&g.try_mul(&d)?.try_mul(&col(&d)?)?, true)?;
    let ri = ops::linalg_solve_triangular::call(&r, &embed(&d)?, true, false, false)?;
    let (e, z) = eig(&gram(Some(&gram(Some(a), s)?), &ri)?, largest)?;
    Ok((e, ri.try_matmul(&z)?))
}

fn svqb(mut u: Tensor, b: Option<&Tensor>, drop: bool, tau: f64) -> Result<Tensor> {
    if u.numel() == 0 {
        return Ok(u);
    }
    let mut g = gram(b, &u)?;
    let mut d = diagonal(&g)?;
    let nz = indices(&ops::ne_scalar::call(&d, 0.into())?)?;
    if nz.numel() != d.numel() {
        u = ops::index_select::call(&u, 1, &nz)?;
        if u.numel() == 0 {
            return Ok(u);
        }
        g = gram(b, &u)?;
        d = diagonal(&g)?;
    }
    let mut scale = ops::rsqrt::call(&d)?;
    let (mut e, mut z) = eig(&g.try_mul(&col(&scale)?)?.try_mul(&scale)?, false)?;
    let threshold = ops::max::call(&e.try_abs()?)?.try_mul_scalar(tau)?;
    if drop {
        let keep = indices(&ops::gt::call(&e, &threshold)?)?;
        e = ops::index_select::call(&e, 0, &keep)?;
        z = ops::index_select::call(&z, 1, &keep)?;
        scale = ops::index_select::call(&scale, 0, &keep)?;
    } else {
        e = ops::maximum::call(&e, &threshold)?;
    }
    u.try_mul(&scale)?.try_matmul(&z.try_mul(&ops::rsqrt::call(&e)?)?)
}

/// Effective orthogonalization parameters observed by a tracker.
pub struct LobpcgOrthoOpts {
    pub i_max: i64,
    pub j_max: i64,
    pub tol: f64,
    pub tol_drop: f64,
    pub tol_replace: f64,
    pub use_drop: bool,
}

#[derive(Default)]
struct Diagnostics {
    iteration: (i64, i64),
    errors: Vec<(String, f64)>,
}

struct Worker<'a> {
    a: &'a Tensor,
    b: Option<&'a Tensor>,
    opts: &'a LobpcgOpts<'a>,
    k: i64,
    n: i64,
    tol: f64,
    batch: Option<i64>,
}

impl Worker<'_> {
    fn ortho(
        &self,
        mut u: Tensor,
        v: &Tensor,
        opts: &LobpcgOrthoOpts,
        diagnostics: &mut Diagnostics,
    ) -> Result<Tensor> {
        let bv_norm = norm(&mm(self.b, v)?)?;
        let vt = mt(v)?;
        for i in 0..opts.i_max {
            diagnostics.iteration.0 = i;
            u = u.try_sub(&v.try_matmul(&vt.try_matmul(&mm(self.b, &u)?)?)?)?;
            for j in 0..opts.j_max {
                diagnostics.iteration.1 = j;
                let tau = if opts.use_drop && j == 0 { opts.tol_drop } else { opts.tol_replace };
                u = svqb(u, self.b, opts.use_drop && j > 0, tau)?;
                if u.numel() == 0 {
                    return Ok(u);
                }
                let bu = mm(self.b, &u)?;
                let g = mt(&u)?.try_matmul(&bu)?;
                let error = norm(&g.try_sub(&eye(&g)?)?)? / (norm(&bu)? * norm(&u)?);
                if self.opts.tracker.is_some() {
                    diagnostics.errors.push((format!("ortho_UBUmI_rerr[{i}, {j}]"), error));
                }
                if error < opts.tol {
                    break;
                }
            }
            let error = norm(&vt.try_matmul(&mm(self.b, &u)?)?)? / (bv_norm * norm(&u)?);
            if self.opts.tracker.is_some() {
                diagnostics.errors.push((format!("ortho_VBU_rerr[{i}]"), error));
            }
            if error < opts.tol {
                break;
            }
            if u.try_size(1)? + v.try_size(1)? > self.a.try_size(0)? {
                if self.b.is_none() {
                    return Err(torch_error!(Assertion, "B must not be None"));
                }
                return Err(torch_error!(
                    Value,
                    "Overdetermined shape of U: #B-cols(={}) >= #U-cols(={}) + #V-cols(={}) must hold",
                    self.a.try_size(0)?,
                    u.try_size(1)?,
                    v.try_size(1)?
                ));
            }
        }
        Ok(u)
    }

    fn run(&self, mut x: Tensor) -> Result<(Tensor, Tensor)> {
        let (a, b, n) = (self.a, self.b, self.n);
        let largest = self.opts.largest.unwrap_or(true);
        let ortho = self.opts.method.unwrap_or("ortho") == "ortho";
        let params = ortho.then(|| LobpcgOrthoOpts {
            i_max: self.opts.ortho_i_max.unwrap_or(3),
            j_max: self.opts.ortho_j_max.unwrap_or(3),
            tol: self.opts.ortho_tol.unwrap_or(self.tol),
            tol_drop: self.opts.ortho_tol_drop.unwrap_or(self.tol),
            tol_replace: self.opts.ortho_tol_replace.unwrap_or(self.tol),
            use_drop: self.opts.ortho_use_drop,
        });
        let xnorm = norm(&x)?;
        if xnorm == 0.0 {
            return Err(torch_error!(Runtime, "zero to a negative power"));
        }
        let anorm = norm(&a.try_matmul(&x)?)? / xnorm;
        let bnorm = norm(&mm(b, &x)?)? / xnorm;
        let mut left = self.opts.niter.unwrap_or(1000);
        let e = ops::zeros::call(&[n], Some(x.dtype()), None, Some(x.device()), None)?;
        let s = ops::zeros::call(
            &[a.try_size(0)?, 3 * n],
            Some(x.dtype()),
            None,
            Some(x.device()),
            None,
        )?;
        let mut end = 0;
        let mut nc = 0;
        let mut step = 0;
        loop {
            let active = if step == 0 { x.shallow_clone() } else { take(&s, nc, end - nc)? };
            let (values, z) = if step == 0 || !ortho {
                rayleigh_ritz(a, b, &active, largest)?
            } else {
                eig(&gram(Some(a), &active)?, largest)?
            };
            let count = n - nc;
            let next = active.try_matmul(&take(&z, 0, count)?)?;
            if step == 0 && ortho {
                // The first ortho residual uses zero Ritz values in PyTorch.
                x = next;
            } else {
                ops::copy_::call(&rest(&x, nc)?, &next, false)?;
                ops::copy_::call(&rest(&e, nc)?, &take(&values, 0, count)?, false)?;
            }
            let p = if step == 0 {
                take(&x, 0, 0)?
            } else if ortho {
                let tail = rest(&z, count)?;
                let top = ops::narrow::call(&tail, 0, 0, count)?;
                let basis = ops::linalg_qr::call(&mt(&top)?, "reduced")?.0;
                active.try_matmul(&tail.try_matmul(&basis)?)?
            } else {
                active.try_matmul(&take(&z, n, count.min(z.try_size(-1)? - n))?)?
            };
            let r = a.try_matmul(&x)?.try_sub(&mm(b, &x)?.try_mul(&e)?)?;
            let norms =
                |t: &Tensor| ops::linalg_vector_norm::call(t, 2.into(), Some(&[0]), false, None);
            let denom = e.try_abs()?.try_mul_scalar(bnorm)?.try_add_scalar(anorm)?;
            let rerr = norms(&r)?.try_div(&norms(&x)?.try_mul(&denom)?)?;
            let prev = nc;
            nc = ops::lt_scalar::call(&rerr, self.tol.into())?
                .try_to_vec::<bool>()?
                .into_iter()
                .take_while(|v| *v)
                .count() as i64;
            if nc < prev {
                return Err(torch_error!(
                    Assertion,
                    "the number of converged eigenpairs (was {prev}, got {nc}) cannot decrease"
                ));
            }
            let np = p.try_size(1)?;
            ops::copy_::call(&take(&s, 0, n)?, &x, false)?;
            ops::copy_::call(&take(&s, n, np)?, &p, false)?;
            let v = take(&s, 0, n + np)?;
            let residual = rest(&r, if step == 0 { 0 } else { nc })?;
            let mut diagnostics = Diagnostics::default();
            let w = if let Some(params) = &params {
                self.ortho(residual, &v, params, &mut diagnostics)?
            } else {
                mm(self.opts.ik, &residual)?
            };
            end = n + np + w.try_size(1)?;
            ops::copy_::call(&take(&s, n + np, end - n - np)?, &w, false)?;
            step += 1;
            left = left.saturating_sub(1);
            if let Some(track) = self.opts.tracker
                && track(&LobpcgStep {
                    a,
                    b,
                    ik: self.opts.ik,
                    m: a.try_size(0)?,
                    n,
                    k: self.k,
                    end,
                    niter: self.opts.niter.unwrap_or(1000),
                    tol: self.tol,
                    largest,
                    method: self.opts.method.unwrap_or("ortho"),
                    norms: [xnorm, anorm, bnorm],
                    ortho: params.as_ref(),
                    ortho_iteration: diagnostics.iteration,
                    ortho_errors: &diagnostics.errors,
                    x: &x,
                    e: &e,
                    r: &r,
                    s: &s,
                    rerr: &rerr,
                    step,
                    left,
                    converged: nc,
                    batch: self.batch,
                })?
            {
                break;
            }
            if left == 0 || nc >= self.k {
                break;
            }
        }
        let k = if self.k < 0 { (n + self.k).max(0) } else { self.k.min(n) };
        Ok((take(&e, 0, k)?, take(&x, 0, k)?))
    }
}

fn solve(a: &Tensor, b: Option<&Tensor>, opts: &LobpcgOpts) -> Result<(Tensor, Tensor)> {
    let shape = a.sizes();
    let [batch @ .., rows, cols] = shape.as_slice() else {
        return Err(torch_error!(Index, "tuple index out of range"));
    };
    let m = *rows;
    if rows != cols {
        return Err(torch_error!(Assertion, "A must be square, got shape torch.Size({shape:?})"));
    }
    if let Some(b) = b
        && b.sizes() != shape
    {
        return Err(torch_error!(
            Assertion,
            "A and B must have same shape, got torch.Size({shape:?}) vs torch.Size({:?})",
            b.sizes()
        ));
    }
    let dtype = match a.dtype() {
        t @ (ScalarType::Double | ScalarType::Half) => t,
        _ => ScalarType::Float,
    };
    let tol = match (opts.tol, dtype) {
        (Some(t), _) => t,
        (_, ScalarType::Half) => return Err(torch_error!(Key, "torch.float16")),
        (_, ScalarType::Double) => 2.23e-16_f64.sqrt(),
        _ => 1.2e-7_f64.sqrt(),
    };
    let width = opts.x.map(|x| x.try_size(-1)).transpose()?;
    let k = opts.k.or(width).unwrap_or(1);
    let n = width.or(opts.n).unwrap_or(k);
    if n > m / 3 {
        return Err(torch_error!(
            Value,
            "LPBPCG algorithm is not applicable when the number of A rows (={m}) is smaller than 3 x the number of requested eigenpairs (={n})"
        ));
    }
    if !batch.is_empty() && (k < 0 || k > n) {
        return Err(torch_error!(Value, "expected 0 < k <= n"));
    }
    let initial = |x: Option<&Tensor>, batch: bool| {
        if let Some(x) = x {
            if x.sizes().as_slice() != [m, n] {
                let label = if batch { "X_" } else { "X" };
                return Err(torch_error!(
                    Assertion,
                    "{label} shape mismatch: got torch.Size({:?}), expected ({m}, {n})",
                    x.sizes()
                ));
            }
            Ok(x.shallow_clone())
        } else {
            ops::randn::call(&[m, n], Some(dtype), None, Some(a.device()), None)
        }
    };
    if batch.is_empty() {
        return Worker { a, b, opts, k, n, tol, batch: None }.run(initial(opts.x, false)?);
    }
    let count = batch
        .iter()
        .try_fold(1_i64, |acc, &len| acc.checked_mul(len))
        .ok_or_else(|| torch_error!(Runtime, "batch size overflow"))?;
    let mut ds = batch.to_vec();
    ds.push(k);
    let mut us = batch.to_vec();
    us.extend([m, k]);
    if count == 0 {
        let empty =
            |dims: &[i64]| ops::zeros::call(dims, Some(dtype), None, Some(a.device()), None);
        return Ok((empty(&ds)?, empty(&us)?));
    }
    let flatten = |x: &Tensor| ops::reshape::call(x, &[count, x.try_size(-2)?, x.try_size(-1)?]);
    let aa = flatten(a)?;
    let bb = b.map(flatten).transpose()?;
    let xx = opts.x.map(flatten).transpose()?;
    let mut values = Vec::new();
    let mut vectors = Vec::new();
    for i in 0..count {
        let select = |x: &Tensor| ops::select::call(x, 0, i);
        let ai = select(&aa)?;
        let bi = bb.as_ref().map(select).transpose()?;
        let xi = xx.as_ref().map(select).transpose()?;
        let worker = Worker { a: &ai, b: bi.as_ref(), opts, k, n, tol, batch: Some(i) };
        let (d, u) = worker.run(initial(xi.as_ref(), true)?)?;
        values.push(d);
        vectors.push(u);
    }
    Ok((
        ops::reshape::call(&ops::stack::call(&values, 0)?, &ds)?,
        ops::reshape::call(&ops::stack::call(&vectors, 0)?, &us)?,
    ))
}

// The derivative is implicit in the eigenproblem. No iteration history is retained.
struct Eigenpairs {
    largest: bool,
}

impl Function for Eigenpairs {
    fn forward(&self, ctx: &mut FunctionCtx, inputs: &VariableList) -> Result<VariableList> {
        let copy = |x: &Option<Tensor>| x.as_ref().map(Tensor::shallow_clone);
        ctx.save_for_backward(inputs.iter().map(copy).collect());
        Ok(inputs[2..].iter().map(copy).collect())
    }
    fn backward(&self, ctx: &FunctionCtx, grads: VariableList) -> Result<VariableList> {
        let [Some(a), b, Some(d), Some(u)] = ctx.saved_tensors() else {
            return Err(torch_error!(Internal, "missing lobpcg factors"));
        };
        if a.is_complex() || b.as_ref().is_some_and(Tensor::is_complex) {
            return Err(torch_error!(
                Value,
                "lobpcg.backward does not support complex input yet.Note that lobpcg.forward does though."
            ));
        }
        if b.is_some() {
            return Err(torch_error!(
                Value,
                "lobpcg.backward does not support backward with B != I yet."
            ));
        }
        let [Some(gd), Some(gu)] = grads.as_slice() else {
            return Err(torch_error!(Internal, "missing lobpcg gradients"));
        };
        let grad = symeig_backward(a, d, u, gd, gu, self.largest)?;
        Ok(vec![Some(grad), None, None, None])
    }
}

fn symeig_backward(
    a: &Tensor,
    d: &Tensor,
    u: &Tensor,
    gd: &Tensor,
    gu: &Tensor,
    largest: bool,
) -> Result<Tensor> {
    let ut = mt(u)?.try_contiguous()?;
    let gaps = ops::unsqueeze::call(d, -2)?.try_sub(&col(d)?)?;
    ops::fill__scalar::call(&diagonal(&gaps)?, f64::INFINITY.into())?;
    let inner = embed(gd)?.try_add(&ut.try_matmul(gu)?.try_div(&gaps)?)?;
    let grad = u.try_matmul(&inner.try_matmul(&ut)?)?;
    let k = d.try_size(-1)?;
    let m = a.try_size(-1)?;
    if k == m {
        return Ok(grad);
    }
    let id = eye(a)?;
    let projection = id.try_sub(&u.try_matmul(&ut)?)?;
    let mut shape = a.sizes();
    *shape.last_mut().expect("square matrix") = m - k;
    let generator = Generator::try_new_opts(GeneratorOpts { device: a.device() })?;
    let random = ops::randn_generator::call(
        &shape,
        Some(&generator),
        Some(a.dtype()),
        None,
        Some(a.device()),
        None,
    )?;
    let complement = projection.try_matmul(&random)?;
    let ct = mt(&complement)?.try_contiguous()?;

    // Evaluate p(A) and its divided differences at each Ritz value together.
    // For p_new(t)=(t-r)p(t), the divided difference is
    // p(A) + (d-r) times the old divided difference.
    let mut poly = id.shallow_clone();
    let mut series = gu.try_mul_scalar(0)?;
    for i in 0..k {
        let root = take(d, i, 1)?;
        series = poly
            .try_matmul(gu)?
            .try_add(&series.try_mul(&ops::unsqueeze::call(&d.try_sub(&root)?, -2)?)?)?;
        poly = a.try_sub(&id.try_mul(&col(&root)?)?)?.try_matmul(&poly)?;
    }
    let sign = if largest && k % 2 == 1 { -1.0 } else { 1.0 };
    let gram = ct.try_matmul(&poly.try_matmul(&complement)?)?.try_mul_scalar(sign)?;
    let l = ops::linalg_cholesky::call(&gram, false)?;
    let solution = ops::cholesky_solve::call(&ct.try_matmul(&series)?, &l, false)?;
    grad.try_sub(&complement.try_matmul(&solution.try_mul_scalar(sign)?)?.try_matmul(&ut)?)
}

pub fn try_lobpcg_opts(a: &Tensor, opts: LobpcgOpts<'_>) -> Result<(Tensor, Tensor)> {
    if !a.requires_grad() && !opts.b.is_some_and(Tensor::requires_grad) {
        return solve(a, opts.b, &opts);
    }
    let sym = |x: &Tensor| x.try_add(&mt(x)?)?.try_div_scalar(2);
    let a = sym(a)?;
    let b = opts.b.map(sym).transpose()?;
    let (d, u) = {
        let _guard = crate::no_grad();
        solve(&a, b.as_ref(), &opts)?
    };
    let result = try_apply(
        Arc::new(Eigenpairs { largest: opts.largest.unwrap_or(true) }),
        vec![Some(a), b, Some(d), Some(u)],
    )?;
    let [Some(d), Some(u)] = result.as_slice() else {
        return Err(torch_error!(Internal, "missing lobpcg outputs"));
    };
    Ok((d.shallow_clone(), u.shallow_clone()))
}

pub fn try_lobpcg(a: &Tensor) -> Result<(Tensor, Tensor)> {
    try_lobpcg_opts(a, LobpcgOpts::default())
}
#[track_caller]
pub fn lobpcg(a: &Tensor) -> (Tensor, Tensor) {
    try_lobpcg(a).unwrap_or_else(|err| panic!("{err}"))
}
#[track_caller]
pub fn lobpcg_opts(a: &Tensor, opts: LobpcgOpts<'_>) -> (Tensor, Tensor) {
    try_lobpcg_opts(a, opts).unwrap_or_else(|err| panic!("{err}"))
}
