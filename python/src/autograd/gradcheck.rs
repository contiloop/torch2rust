// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/autograd/gradcheck.py (missing: sparse inputs, batched gradients, public Jacobian helpers)

use super::functional::{call, unpack, vjp_values, zeros};
use crate::exceptions::without_gil;
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use torch2rust::{Result, Tensor};
use torch2rust_aten::ops;
use torch2rust_autograd::{enable_grad, forward_ad};
use torch2rust_c10::{torch_check, torch_error};

pyo3::create_exception!(torch2rust, GradcheckError, pyo3::exceptions::PyRuntimeError);

struct Options {
    eps: f64,
    atol: f64,
    rtol: f64,
    fast: bool,
    forward: bool,
    backward: bool,
    nondet: f64,
    check_dtype: bool,
    undefined: bool,
    non_contiguous: bool,
}

fn real(x: &Tensor) -> Result<Tensor> {
    if x.is_complex() {
        ops::view_as_real::call(&x.try_resolve_conj()?.try_resolve_neg()?)
    } else {
        Ok(x.shallow_clone())
    }
}

fn directions(x: &Tensor, fast: bool, stream: i64) -> Result<Vec<Tensor>> {
    let r = real(x)?;
    let n = r.numel();
    if n == 0 {
        return Ok(Vec::new());
    }
    let count = if fast { 1 } else { n };
    (0..count)
        .map(|i| {
            let v = if fast {
                let values: Vec<_> =
                    (0..n).map(|j| 0.5 + ((j * 37 + stream) % 97) as f64 / 97.).collect();
                let v = Tensor::try_from_slice(&values, [n])?.try_to((r.dtype(), r.device()))?;
                v.try_div(&v.try_square()?.try_sum()?.try_sqrt()?)?
            } else {
                let flat = ops::zeros::call(&[n], Some(r.dtype()), None, Some(r.device()), None)?;
                flat.try_select(0, i)?.try_fill__scalar(1)?;
                flat
            }
            .try_reshape(&r.sizes()[..])?;
            if x.is_complex() { ops::view_as_complex::call(&v) } else { Ok(v) }
        })
        .collect()
}
fn dot(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    real(a)?.try_mul(&real(b)?)?.try_sum()
}
fn close(a: &Tensor, b: &Tensor, atol: f64, rtol: f64) -> Result<bool> {
    ops::allclose::call(&a.try_to(b.dtype())?, b, rtol, atol, false)
}

fn check(
    func: &Py<PyAny>,
    mut inputs: Vec<Tensor>,
    second: Option<Option<Vec<Tensor>>>,
    o: &Options,
) -> Result<bool> {
    let _record = enable_grad();
    let count = inputs.len();
    let active: Vec<_> =
        inputs.iter().enumerate().filter(|(_, t)| t.requires_grad()).map(|(i, _)| i).collect();
    torch_check!(
        !active.is_empty(),
        "gradcheck expects at least one input tensor to require gradient"
    );
    if let Some(weights) = second {
        let (y, _) = call(func, &inputs)?;
        let weights = match weights {
            Some(w) => w,
            None => y
                .iter()
                .map(|t| ops::rand_like::call(t, None, None, None, None, None))
                .collect::<Result<Vec<_>>>()?,
        };
        for w in weights {
            let w = if o.non_contiguous && w.numel() > 1 {
                ops::stack::call(&[w.shallow_clone(), zeros(&w)?], -1)?.try_select(-1, 0)?
            } else {
                w
            };
            inputs.push(w.try_detach()?.try_requires_grad_()?);
        }
    }
    let evaluate = |xs: &[Tensor]| -> Result<Vec<Tensor>> {
        let (y, _) = call(func, &xs[..count])?;
        if xs.len() == count {
            return Ok(y);
        }
        let x: Vec<_> = active.iter().map(|i| xs[*i].shallow_clone()).collect();
        vjp_values(&y, &x, &xs[count..], true, false)
    };
    let outputs = evaluate(&inputs)?;
    for (i, x) in inputs.iter().enumerate().filter(|(_, x)| x.requires_grad()) {
        torch_check!(
            !x.sizes().iter().zip(x.strides()).any(|(n, s)| *n > 1 && s == 0),
            "gradcheck only supports inputs that are non-overlapping"
        );
        let axes = directions(x, o.fast, 11)?;
        let mut numerical = Vec::new();
        let mut forward = Vec::new();
        for axis in &axes {
            let delta = axis.try_mul_scalar(o.eps)?;
            let samples = |positive: bool| {
                let mut args = inputs.clone();
                args[i] = if positive { x.try_add(&delta)? } else { x.try_sub(&delta)? };
                evaluate(&args)
            };
            let hi = samples(true)?;
            let lo = samples(false)?;
            torch_check!(
                hi.len() == outputs.len() && lo.len() == outputs.len(),
                "function returned a different number of outputs"
            );
            numerical.push(
                hi.iter()
                    .zip(&lo)
                    .map(|(a, b)| a.try_sub(b)?.try_div_scalar(2. * o.eps))
                    .collect::<Result<Vec<_>>>()?,
            );
            if o.forward {
                let _level = forward_ad::try_dual_level()?;
                let mut args = inputs.clone();
                args[i] = forward_ad::try_make_dual(x, axis)?;
                let ys = evaluate(&args)?;
                forward.push(
                    ys.iter()
                        .map(|y| match forward_ad::try_unpack_dual(y)?.1 {
                            Some(v) => Ok(v),
                            None => zeros(y),
                        })
                        .collect::<Result<Vec<_>>>()?,
                );
            }
        }
        for (j, y) in outputs.iter().enumerate() {
            if o.forward {
                for (a, b) in forward.iter().zip(&numerical) {
                    if (o.check_dtype && a[j].dtype() != y.dtype())
                        || !close(&a[j], &b[j], o.atol, o.rtol)?
                    {
                        return Ok(false);
                    }
                }
            }
            if !o.backward {
                continue;
            }
            let grad = |seed: Tensor| -> Result<Tensor> {
                let mut result = vjp_values(
                    std::slice::from_ref(y),
                    std::slice::from_ref(x),
                    &[seed],
                    false,
                    false,
                )?;
                result.pop().ok_or_else(|| torch_error!(Runtime, "missing gradient"))
            };
            for seed in directions(y, o.fast, 61)? {
                let g = grad(seed.shallow_clone())?;
                if o.check_dtype && g.dtype() != x.dtype() {
                    return Ok(false);
                }
                if !close(&g, &grad(seed.shallow_clone())?, o.nondet, 0.)? {
                    return Ok(false);
                }
                for (axis, diff) in axes.iter().zip(&numerical) {
                    if !close(&dot(&g, axis)?, &dot(&diff[j], &seed)?, o.atol, o.rtol)? {
                        return Ok(false);
                    }
                }
            }
            if o.undefined && !close(&grad(zeros(y)?)?, &zeros(x)?, 0., 0.)? {
                return Ok(false);
            }
        }
    }
    Ok(true)
}

fn run(
    func: &Bound<'_, PyAny>,
    inputs: &Bound<'_, PyAny>,
    grad: Option<Option<&Bound<'_, PyAny>>>,
    o: Options,
    raise: bool,
    batched: bool,
) -> PyResult<bool> {
    if batched {
        return Err(PyNotImplementedError::new_err(
            "batched gradcheck requires vmap, which comes later",
        ));
    }
    if !o.forward && !o.backward {
        return Err(PyValueError::new_err("enable at least one gradient mode"));
    }
    let (xs, _) = unpack(inputs)?;
    let weights = grad.map(|g| g.map(|v| unpack(v).map(|x| x.0)).transpose()).transpose()?;
    let f = func.clone().unbind();
    let ok = without_gil(func.py(), move || check(&f, xs, weights, &o))?;
    if !ok && raise {
        return Err(GradcheckError::new_err(
            "Jacobian mismatch between numerical and analytical derivatives",
        ));
    }
    Ok(ok)
}

#[allow(clippy::too_many_arguments)]
#[pyfunction(signature=(func,inputs,*,eps=1e-6,atol=1e-5,rtol=1e-3,raise_exception=true,nondet_tol=0.,check_undefined_grad=true,check_grad_dtypes=false,check_batched_grad=false,check_batched_forward_grad=false,check_forward_ad=false,check_backward_ad=true,fast_mode=false,masked=None))]
fn gradcheck(
    func: &Bound<'_, PyAny>,
    inputs: &Bound<'_, PyAny>,
    eps: f64,
    atol: f64,
    rtol: f64,
    raise_exception: bool,
    nondet_tol: f64,
    check_undefined_grad: bool,
    check_grad_dtypes: bool,
    check_batched_grad: bool,
    check_batched_forward_grad: bool,
    check_forward_ad: bool,
    check_backward_ad: bool,
    fast_mode: bool,
    masked: Option<bool>,
) -> PyResult<bool> {
    let _ = masked;
    run(
        func,
        inputs,
        None,
        Options {
            eps,
            atol,
            rtol,
            fast: fast_mode,
            forward: check_forward_ad,
            backward: check_backward_ad,
            nondet: nondet_tol,
            check_dtype: check_grad_dtypes,
            undefined: check_undefined_grad,
            non_contiguous: false,
        },
        raise_exception,
        check_batched_grad || check_batched_forward_grad,
    )
}
#[allow(clippy::too_many_arguments)]
#[pyfunction(signature=(func,inputs,grad_outputs=None,*,eps=1e-6,atol=1e-5,rtol=1e-3,gen_non_contig_grad_outputs=false,raise_exception=true,nondet_tol=0.,check_undefined_grad=true,check_grad_dtypes=false,check_batched_grad=false,check_fwd_over_rev=false,check_rev_over_rev=true,fast_mode=false,masked=false))]
fn gradgradcheck(
    func: &Bound<'_, PyAny>,
    inputs: &Bound<'_, PyAny>,
    grad_outputs: Option<&Bound<'_, PyAny>>,
    eps: f64,
    atol: f64,
    rtol: f64,
    gen_non_contig_grad_outputs: bool,
    raise_exception: bool,
    nondet_tol: f64,
    check_undefined_grad: bool,
    check_grad_dtypes: bool,
    check_batched_grad: bool,
    check_fwd_over_rev: bool,
    check_rev_over_rev: bool,
    fast_mode: bool,
    masked: bool,
) -> PyResult<bool> {
    let _ = masked;
    run(
        func,
        inputs,
        Some(grad_outputs),
        Options {
            eps,
            atol,
            rtol,
            fast: fast_mode,
            forward: check_fwd_over_rev,
            backward: check_rev_over_rev,
            non_contiguous: gen_non_contig_grad_outputs,
            nondet: nondet_tol,
            check_dtype: check_grad_dtypes,
            undefined: check_undefined_grad,
        },
        raise_exception,
        check_batched_grad,
    )
}
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("GradcheckError", m.py().get_type::<GradcheckError>())?;
    m.add_function(wrap_pyfunction!(gradcheck, m)?)?;
    m.add_function(wrap_pyfunction!(gradgradcheck, m)?)
}
