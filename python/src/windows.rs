// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/signal/windows/windows.py (missing: private docstring decorators)
//   ported torch/signal/windows/__init__.py
//   ported torch/signal/__init__.py

//! The variadic and keyword-only signatures of torch.signal.windows.

use crate::binding::{Binding, Object, binding};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use torch2rust::{Device, Layout, ScalarType};
use torch2rust_aten::{
    native::tensor_factories::{Window, window},
    ops,
};

#[path = "_torch_docs.rs"]
mod docs;

enum Kind {
    Bartlett,
    Cosine,
    General(Vec<f64>),
    Exponential(Option<f64>, f64),
    Gaussian(f64),
    Kaiser(f64),
}

fn run<'py>(r: &PythonArgs<'_, 'py>, i: usize, kind: Kind) -> PyResult<Object<'py>> {
    let n: i64 = r.get(0)?;
    let sym: bool = r.get(i)?;
    let dtype =
        r.get::<Option<ScalarType>>(i + 1)?.unwrap_or_else(torch2rust_c10::get_default_dtype);
    let layout: Option<Layout> = r.get(i + 2)?;
    let device: Option<Device> = r.get(i + 3)?;
    let grad: bool = r.get(i + 4)?;
    if n < 0
        || !matches!(dtype, ScalarType::Float | ScalarType::Double)
        || layout.is_some_and(|l| l != Layout::Strided)
    {
        return Err(PyValueError::new_err(
            "expected a nonnegative length, strided layout and float32 or float64 dtype",
        ));
    }
    let width = if !sym && n > 1 { n } else { n - 1 } as f64;
    match &kind {
        Kind::Exponential(Some(_), _) if sym => {
            return Err(PyValueError::new_err("Center must be None for symmetric windows"));
        }
        Kind::Exponential(_, t) if *t <= 0.0 => {
            return Err(PyValueError::new_err("Tau must be positive"));
        }
        Kind::Gaussian(s) if *s <= 0.0 => {
            return Err(PyValueError::new_err("Standard deviation must be positive"));
        }
        Kind::Kaiser(b) if *b < 0.0 => {
            return Err(PyValueError::new_err("Beta must be non-negative"));
        }
        Kind::General(a) if n > 1 && a.is_empty() => {
            return Err(PyValueError::new_err("Coefficients cannot be empty"));
        }
        _ => {}
    }
    r.call(|| {
        use crate::utils::out_types::with_requires_grad;
        use std::f64::consts::PI;
        let line = |start: f64, step: f64| {
            with_requires_grad(
                ops::linspace::call(
                    start.into(),
                    (start + (n - 1) as f64 * step).into(),
                    n,
                    Some(dtype),
                    layout,
                    device,
                    None,
                )?,
                grad,
            )
        };
        if n == 0
            || (n == 1 && !matches!(kind, Kind::Exponential(..) | Kind::Cosine | Kind::Gaussian(_)))
        {
            return with_requires_grad(
                ops::ones::call(&[n], Some(dtype), layout, device, None)?,
                grad,
            );
        }
        match kind {
            Kind::Bartlett => line(-1.0, 2.0 / width)?.try_abs()?.try_neg()?.try_add_scalar(1.0),
            Kind::Cosine => {
                let step = PI / (width + 1.0);
                line(step * 0.5, step)?.try_sin()
            }
            Kind::Gaussian(std) => {
                let step = 1.0 / (std * 2f64.sqrt());
                line(-width * 0.5 * step, step)?.try_square()?.try_neg()?.try_exp()
            }
            Kind::Exponential(center, tau) => {
                line(-center.unwrap_or(width * 0.5) / tau, 1.0 / tau)?
                    .try_abs()?
                    .try_neg()?
                    .try_exp()
            }
            Kind::Kaiser(beta) => with_requires_grad(
                window(n, !sym, Window::Kaiser(beta), Some(dtype), layout, device, None)?,
                grad,
            ),
            Kind::General(coeffs) => {
                let phase = line(0.0, 2.0 * PI / width)?;
                let mut terms = Vec::with_capacity(coeffs.len());
                for (k, a) in coeffs.into_iter().enumerate() {
                    terms.push(
                        phase
                            .try_mul_scalar(k as i64)?
                            .try_cos()?
                            .try_mul_scalar(if k % 2 == 0 { a } else { -a })?,
                    );
                }
                ops::sum_dim_intlist::call(&ops::stack::call(&terms, 0)?, Some(&[0]), false, None)
            }
        }
    })
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = crate::add_module(module, "_windows")?;
    docs::init(&m)?;
    let functions: Vec<&'static Binding> = vec![
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 1, Kind::Bartlett)
            }
            binding!(
                Torch,
                c"bartlett",
                [
                    "bartlett(int64_t M, *, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 1, Kind::Cosine)
            }
            binding!(
                Torch,
                c"cosine",
                [
                    "cosine(int64_t M, *, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 2, Kind::Gaussian(r.get(1)?))
            }
            binding!(
                Torch,
                c"gaussian",
                [
                    "gaussian(int64_t M, *, double std=1.0, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 3, Kind::Exponential(r.get(1)?, r.get(2)?))
            }
            binding!(
                Torch,
                c"exponential",
                [
                    "exponential(int64_t M, *, double? center=None, double tau=1.0, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 2, Kind::Kaiser(r.get(1)?))
            }
            binding!(
                Torch,
                c"kaiser",
                [
                    "kaiser(int64_t M, *, double beta=12.0, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 2, {
                    let a: f64 = r.get(1)?;
                    Kind::General(vec![a, 1.0 - a])
                })
            }
            binding!(
                Torch,
                c"general_hamming",
                [
                    "general_hamming(int64_t M, *, double alpha=0.54, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(
                    r,
                    2,
                    Kind::General(
                        r.required(1)?
                            .try_iter()?
                            .map(|v| v?.extract())
                            .collect::<PyResult<Vec<f64>>>()?,
                    ),
                )
            }
            binding!(
                Torch,
                c"general_cosine",
                [
                    "general_cosine(int64_t M, *, PyObject* a, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 1, Kind::General(vec![0.54, 0.46]))
            }
            binding!(
                Torch,
                c"hamming",
                [
                    "hamming(int64_t M, *, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 1, Kind::General(vec![0.5, 0.5]))
            }
            binding!(
                Torch,
                c"hann",
                [
                    "hann(int64_t M, *, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 1, Kind::General(vec![0.42, 0.5, 0.08]))
            }
            binding!(
                Torch,
                c"blackman",
                [
                    "blackman(int64_t M, *, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
        {
            fn invoke<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
                run(r, 1, Kind::General(vec![0.3635819, 0.4891775, 0.1365995, 0.0106411]))
            }
            binding!(
                Torch,
                c"nuttall",
                [
                    "nuttall(int64_t M, *, bool sym=True, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool requires_grad=False)"
                ],
                invoke
            )
        },
    ];
    for binding in functions {
        m.add(binding.name(), binding.function(module.py(), "torch2rust.signal.windows.windows")?)?;
    }
    Ok(())
}
