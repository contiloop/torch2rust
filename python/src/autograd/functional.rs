// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/autograd/functional.py (missing: vectorized Jacobians)

use super::python_function::callback;
use crate::binding::Object;
use crate::exceptions::without_gil;
use crate::python_variable::{as_tensor, wrap};
use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use torch2rust::{Result, Tensor};
use torch2rust_aten::ops;
use torch2rust_autograd::{GradOpts, enable_grad, try_grad_opts};
use torch2rust_c10::{torch_check, torch_error};

pub(super) fn unpack(obj: &Bound<'_, PyAny>) -> PyResult<(Vec<Tensor>, bool)> {
    let tensor = |t: &Bound<'_, PyAny>| {
        as_tensor(t)
            .map(Tensor::shallow_clone)
            .ok_or_else(|| PyTypeError::new_err("expected a Tensor or tuple of Tensors"))
    };
    if let Ok(seq) = obj.cast::<PyTuple>() {
        Ok((seq.iter().map(|v| tensor(&v)).collect::<PyResult<_>>()?, true))
    } else {
        Ok((vec![tensor(obj)?], false))
    }
}
fn pack(py: Python<'_>, mut values: Vec<Tensor>, tuple: bool) -> PyResult<Object<'_>> {
    if !tuple {
        return wrap(py, values.remove(0));
    }
    Ok(PyTuple::new(py, values.into_iter().map(|t| wrap(py, t)).collect::<PyResult<Vec<_>>>()?)?
        .into_any())
}
pub(super) fn zeros(t: &Tensor) -> Result<Tensor> {
    ops::zeros_like::call(t, None, None, None, None, None)
}
pub(super) fn ones(t: &Tensor) -> Result<Tensor> {
    ops::ones_like::call(t, None, None, None, None, None)
}
fn prepare(inputs: &[Tensor], create: bool) -> Result<Vec<Tensor>> {
    inputs
        .iter()
        .map(|x| {
            if create && x.requires_grad() {
                x.try_alias()
            } else {
                x.try_detach()?.try_requires_grad_()
            }
        })
        .collect()
}
fn finish(values: Vec<Tensor>, create: bool) -> Result<Vec<Tensor>> {
    if create { Ok(values) } else { values.iter().map(Tensor::try_detach).collect() }
}
pub(super) fn call(func: &Py<PyAny>, x: &[Tensor]) -> Result<(Vec<Tensor>, bool)> {
    callback(|py| {
        let args = x.iter().map(|x| wrap(py, x.shallow_clone())).collect::<PyResult<Vec<_>>>()?;
        unpack(&func.bind(py).call1(PyTuple::new(py, args)?)?)
    })
}
pub(super) fn vjp_values(
    y: &[Tensor],
    x: &[Tensor],
    v: &[Tensor],
    create: bool,
    strict: bool,
) -> Result<Vec<Tensor>> {
    torch_check!(y.len() == v.len(), "Invalid number of vectors");
    let mut roots = Vec::new();
    let mut weights = Vec::new();
    for (output, grad) in y.iter().zip(v) {
        torch_check!(output.sizes() == grad.sizes(), "Invalid size for vector");
        if output.requires_grad() {
            roots.push(output.shallow_clone());
            weights.push(Some(grad.shallow_clone()));
        } else {
            torch_check!(!strict, "Output does not require gradients in strict mode");
        }
    }
    if roots.is_empty() {
        return x.iter().map(zeros).collect();
    }
    let opts = GradOpts {
        grad_outputs: Some(&weights),
        retain_graph: Some(true),
        create_graph: create,
        allow_unused: Some(true),
        ..Default::default()
    };
    let gradients = try_grad_opts(&roots, x, opts)?;
    gradients
        .into_iter()
        .zip(x)
        .map(|(grad, t)| match grad {
            Some(g) => Ok(g),
            None if !strict => zeros(t),
            None => {
                Err(torch_error!(Runtime, "The output is independent of an input in strict mode"))
            }
        })
        .collect()
}
fn jvp_values(
    y: &[Tensor],
    x: &[Tensor],
    v: &[Tensor],
    create: bool,
    strict: bool,
) -> Result<Vec<Tensor>> {
    let seeds = y.iter().map(|y| zeros(y)?.try_requires_grad_()).collect::<Result<Vec<_>>>()?;
    let first = vjp_values(y, x, &seeds, true, strict)?;
    vjp_values(&first, &seeds, v, create, strict)
}
fn scalar_gradient(y: &[Tensor], x: &[Tensor], strict: bool) -> Result<Vec<Tensor>> {
    torch_check!(
        y.len() == 1 && y[0].numel() == 1,
        "The Tensor returned by the function must contain a single element"
    );
    vjp_values(y, x, &[ones(&y[0])?], true, strict)
}

fn product<'py>(
    kind: &str,
    func: &Bound<'py, PyAny>,
    inputs: &Bound<'py, PyAny>,
    v: Option<&Bound<'py, PyAny>>,
    create: bool,
    strict: bool,
) -> PyResult<Object<'py>> {
    let py = func.py();
    let (args, xt) = unpack(inputs)?;
    let vector = v.map(unpack).transpose()?;
    let function = func.clone().unbind();
    let (outputs, yt, values) = without_gil(py, move || {
        let _guard = enable_grad();
        let x = prepare(&args, create)?;
        let (y, yt) = call(&function, &x)?;
        let target = if kind == "vjp" { &y } else { &x };
        let v = if let Some((v, tuple)) = vector {
            torch_check!(
                tuple == if kind == "vjp" { yt } else { xt },
                "The vector must have the same structure as the differentiated arguments"
            );
            finish(v, create)?
        } else {
            torch_check!(
                target.len() == 1 && target[0].numel() == 1,
                "The vector can only be None for a single scalar"
            );
            vec![ones(&target[0])?]
        };
        let result = match kind {
            "vjp" => vjp_values(&y, &x, &v, create, strict)?,
            "jvp" => jvp_values(&y, &x, &v, create, strict)?,
            "hvp" => jvp_values(&scalar_gradient(&y, &x, strict)?, &x, &v, create, strict)?,
            _ => vjp_values(&scalar_gradient(&y, &x, strict)?, &x, &v, create, strict)?,
        };
        Ok((finish(y, create)?, yt, finish(result, create)?))
    })?;
    let result = pack(py, values, if kind == "jvp" { yt } else { xt })?;
    Ok(PyTuple::new(py, [pack(py, outputs, yt)?, result])?.into_any())
}

macro_rules! products{
    ($($name:ident),*)=>{$(
        #[pyfunction(signature=(func,inputs,v=None,create_graph=false,strict=false))]
        fn $name<'py>(func:&Bound<'py,PyAny>,inputs:&Bound<'py,PyAny>,v:Option<&Bound<'py,PyAny>>,create_graph:bool,strict:bool)->PyResult<Object<'py>>{
            product(stringify!($name),func,inputs,v,create_graph,strict)
        }
    )*}
}
products!(vjp, jvp, vhp, hvp);

fn jacobians<'py>(
    func: &Bound<'py, PyAny>,
    inputs: &Bound<'py, PyAny>,
    create: bool,
    strict: bool,
    hessian: bool,
    vectorize: bool,
    strategy: &str,
) -> PyResult<Object<'py>> {
    if vectorize {
        return Err(PyNotImplementedError::new_err(
            "vectorize=True will be supported in a later release",
        ));
    }
    if strategy != "reverse-mode" {
        return Err(PyValueError::new_err("only reverse-mode is available without vectorization"));
    }
    let py = func.py();
    let (args, xt) = unpack(inputs)?;
    let function = func.clone().unbind();
    let (blocks, yt) = without_gil(py, move || {
        let _guard = enable_grad();
        let x = prepare(&args, create)?;
        let (mut y, mut yt) = call(&function, &x)?;
        if hessian {
            y = scalar_gradient(&y, &x, strict)?;
            yt = xt;
        }
        let mut blocks = Vec::new();
        for out in &y {
            let flat = out.try_reshape([-1])?;
            let mut rows: Vec<Vec<Tensor>> = x.iter().map(|_| Vec::new()).collect();
            for i in 0..out.numel() {
                let scalar = flat.try_select(0, i)?;
                let seed = ones(&scalar)?;
                for (row, g) in
                    rows.iter_mut().zip(vjp_values(&[scalar], &x, &[seed], create, strict)?)
                {
                    torch_check!(
                        !strict || !create || g.requires_grad(),
                        "Jacobian is independent of an input in strict mode"
                    );
                    row.push(g);
                }
            }
            let mut block = Vec::new();
            for (input, row) in x.iter().zip(rows) {
                let mut shape = out.sizes();
                shape.extend_from_slice(&input.sizes());
                let value = if row.is_empty() {
                    ops::zeros::call(&shape, Some(input.dtype()), None, Some(input.device()), None)?
                } else {
                    ops::stack::call(&row, 0)?.try_reshape(&shape[..])?
                };
                block.push(value);
            }
            blocks.push(finish(block, create)?);
        }
        Ok((blocks, yt))
    })?;
    let mut values = blocks.into_iter().map(|r| pack(py, r, xt)).collect::<PyResult<Vec<_>>>()?;
    if yt { Ok(PyTuple::new(py, values)?.into_any()) } else { Ok(values.remove(0)) }
}
#[pyfunction(signature=(func,inputs,create_graph=false,strict=false,vectorize=false,strategy="reverse-mode"))]
fn jacobian<'py>(
    func: &Bound<'py, PyAny>,
    inputs: &Bound<'py, PyAny>,
    create_graph: bool,
    strict: bool,
    vectorize: bool,
    strategy: &str,
) -> PyResult<Object<'py>> {
    jacobians(func, inputs, create_graph, strict, false, vectorize, strategy)
}
#[pyfunction(signature=(func,inputs,create_graph=false,strict=false,vectorize=false,outer_jacobian_strategy="reverse-mode"))]
fn hessian<'py>(
    func: &Bound<'py, PyAny>,
    inputs: &Bound<'py, PyAny>,
    create_graph: bool,
    strict: bool,
    vectorize: bool,
    outer_jacobian_strategy: &str,
) -> PyResult<Object<'py>> {
    jacobians(func, inputs, create_graph, strict, true, vectorize, outer_jacobian_strategy)
}
pub fn init(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(vjp, m)?)?;
    m.add_function(wrap_pyfunction!(jvp, m)?)?;
    m.add_function(wrap_pyfunction!(vhp, m)?)?;
    m.add_function(wrap_pyfunction!(hvp, m)?)?;
    m.add_function(wrap_pyfunction!(jacobian, m)?)?;
    m.add_function(wrap_pyfunction!(hessian, m)?)
}

#[pyfunction(signature=(input,*,spacing=None,dim=None,edge_order=1))]
pub(super) fn gradient<'py>(
    input: &Bound<'py, PyAny>,
    spacing: Option<&Bound<'py, PyAny>>,
    dim: Option<&Bound<'py, PyAny>>,
    edge_order: i64,
) -> PyResult<Bound<'py, PyTuple>> {
    use torch2rust_aten::native::reduce_ops::{self, Spacing};
    let x = as_tensor(input).ok_or_else(|| PyTypeError::new_err("expected Tensor"))?;
    let py = input.py();
    let dims = match dim {
        Some(d) => d.extract::<i64>().map(|i| vec![i]).or_else(|_| d.extract::<Vec<i64>>())?,
        None => (0..without_gil(py, || Ok(x.dim()))?).collect(),
    };
    let steps = match spacing {
        None => dims.iter().map(|_| Spacing::Uniform(1.)).collect::<Vec<_>>(),
        Some(v) => {
            if let Ok(h) = v.extract::<f64>() {
                dims.iter().map(|_| Spacing::Uniform(h)).collect()
            } else {
                v.try_iter()?
                    .map(|a| {
                        let a = a?;
                        match as_tensor(&a) {
                            Some(t) => Ok(Spacing::Coordinates(t.shallow_clone())),
                            None => a.extract::<f64>().map(Spacing::Uniform),
                        }
                    })
                    .collect::<PyResult<Vec<_>>>()?
            }
        }
    };
    let values = without_gil(py, || reduce_ops::gradient(x, &dims, &steps, edge_order))?;
    PyTuple::new(py, values.into_iter().map(|t| wrap(py, t)).collect::<PyResult<Vec<_>>>()?)
}
