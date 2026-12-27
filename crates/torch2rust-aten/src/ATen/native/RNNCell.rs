// SPDX-License-Identifier: BSD-3-Clause
//! Gate derivatives shared by the differentiable and saved-workspace paths.

use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check};

pub type Gradients =
    (Option<Tensor>, Option<Tensor>, Option<Tensor>, Option<Tensor>, Option<Tensor>);

fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::add::call(a, b, 1.into())
}
fn biased(x: &Tensor, b: Option<&Tensor>) -> Result<Tensor> {
    match b {
        Some(b) => add(x, b),
        None => Ok(x.shallow_clone()),
    }
}
fn bias_grad(x: &Tensor, has_bias: bool) -> Result<Option<Tensor>> {
    has_bias.then(|| ops::sum_dim_intlist::call(x, Some(&[0]), false, None)).transpose()
}
fn chunks<const N: usize>(x: &Tensor) -> Result<[Tensor; N]> {
    torch_check!(
        x.dim() == 2 && x.try_size(1)? % N as i64 == 0,
        "invalid recurrent gate dimensions"
    );
    let width = x.try_size(1)? / N as i64;
    let mut parts = Vec::with_capacity(N);
    for i in 0..N {
        parts.push(ops::narrow::call(x, 1, i as i64 * width, width)?);
    }
    Ok(parts.try_into().expect("one slice for each gate"))
}

fn lstm_gates(
    input: &Tensor,
    hidden: &Tensor,
    bi: Option<&Tensor>,
    bh: Option<&Tensor>,
) -> Result<[Tensor; 4]> {
    let gates = biased(&biased(&add(input, hidden)?, bi)?, bh)?;
    let [i, f, c, o] = chunks(&gates)?;
    Ok([
        ops::sigmoid::call(&i)?,
        ops::sigmoid::call(&f)?,
        ops::tanh::call(&c)?,
        ops::sigmoid::call(&o)?,
    ])
}

fn lstm_grad(
    hy: Option<&Tensor>,
    cy_grad: Option<&Tensor>,
    cx: &Tensor,
    cy: &Tensor,
    gates: [Tensor; 4],
    has_bias: bool,
) -> Result<Gradients> {
    let [i, f, c, o] = gates;
    let (go, gc) = if let Some(dh) = hy {
        let tanh = ops::tanh::call(cy)?;
        let go = ops::sigmoid_backward::call(&ops::mul::call(dh, &tanh)?, &o)?;
        let gc = ops::tanh_backward::call(&ops::mul::call(dh, &o)?, &tanh)?;
        (go, biased(&gc, cy_grad)?)
    } else if let Some(dc) = cy_grad {
        (
            ops::zeros_like::call(cx, None, None, None, None, Some(MemoryFormat::Contiguous))?,
            dc.shallow_clone(),
        )
    } else {
        return Ok(Default::default());
    };
    let gi = ops::sigmoid_backward::call(&ops::mul::call(&gc, &c)?, &i)?;
    let gf = ops::sigmoid_backward::call(&ops::mul::call(&gc, cx)?, &f)?;
    let gg = ops::tanh_backward::call(&ops::mul::call(&gc, &i)?, &c)?;
    let grad = ops::cat::call(&[gi, gf, gg, go], 1)?;
    let bias = bias_grad(&grad, has_bias)?;
    Ok((Some(grad.shallow_clone()), Some(grad), Some(ops::mul::call(&gc, &f)?), bias.clone(), bias))
}

#[allow(clippy::too_many_arguments)]
pub fn _thnn_differentiable_lstm_cell_backward(
    hy: Option<&Tensor>,
    dc: Option<&Tensor>,
    input: &Tensor,
    hidden: &Tensor,
    bi: Option<&Tensor>,
    bh: Option<&Tensor>,
    cx: &Tensor,
    cy: &Tensor,
) -> Result<Gradients> {
    if hy.is_none() && dc.is_none() {
        return Ok(Default::default());
    }
    lstm_grad(hy, dc, cx, cy, lstm_gates(input, hidden, bi, bh)?, bi.is_some())
}

fn gru_gates(
    input: &Tensor,
    hidden: &Tensor,
    hx: &Tensor,
    bi: Option<&Tensor>,
    bh: Option<&Tensor>,
) -> Result<[Tensor; 5]> {
    let [ir, ii, ig] = chunks(&biased(input, bi)?)?;
    let [hr, hi, hn] = chunks(&biased(hidden, bh)?)?;
    let reset = ops::sigmoid::call(&add(&ir, &hr)?)?;
    let update = ops::sigmoid::call(&add(&ii, &hi)?)?;
    let new = ops::tanh::call(&add(&ig, &ops::mul::call(&reset, &hn)?)?)?;
    Ok([reset, update, new, hx.shallow_clone(), hn])
}

fn gru_grad(grad: &Tensor, gates: [Tensor; 5], has_bias: bool) -> Result<Gradients> {
    let [r, z, n, hx, hn] = gates;
    let ghx = ops::mul::call(grad, &z)?;
    let gz = ops::sigmoid_backward::call(
        &ops::mul::call(grad, &ops::sub::call(&hx, &n, 1.into())?)?,
        &z,
    )?;
    let complement = ops::add_scalar::call(&ops::neg::call(&z)?, 1.into(), 1.into())?;
    let gn = ops::tanh_backward::call(&ops::mul::call(grad, &complement)?, &n)?;
    let ghn = ops::mul::call(&gn, &r)?;
    let gr = ops::sigmoid_backward::call(&ops::mul::call(&gn, &hn)?, &r)?;
    let gi = ops::cat::call(&[gr.shallow_clone(), gz.shallow_clone(), gn], 1)?;
    let gh = ops::cat::call(&[gr, gz, ghn], 1)?;
    let bi = bias_grad(&gi, has_bias)?;
    let bh = bias_grad(&gh, has_bias)?;
    Ok((Some(gi), Some(gh), Some(ghx), bi, bh))
}

pub fn _thnn_differentiable_gru_cell_backward(
    grad: &Tensor,
    input: &Tensor,
    hidden: &Tensor,
    hx: &Tensor,
    bi: Option<&Tensor>,
    bh: Option<&Tensor>,
) -> Result<Gradients> {
    gru_grad(grad, gru_gates(input, hidden, hx, bi, bh)?, bi.is_some())
}
