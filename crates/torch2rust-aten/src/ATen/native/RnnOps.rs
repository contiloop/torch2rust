// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mps/operations/RnnOps.mm (missing: matching random dropout masks)

use super::rnn_cell::{lstm_activations, lstm_grad};
use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check};

type Outputs = (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor);

fn time_major(x: &Tensor, first: bool) -> Result<Tensor> {
    if first { ops::transpose::call(x, 0, 1) } else { Ok(x.shallow_clone()) }
}
fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::add::call(a, b, 1.into())
}
fn select(t: &Tensor, i: i64) -> Result<Tensor> {
    ops::select::call(t, 0, i)
}
fn zeros(t: &Tensor) -> Result<Tensor> {
    ops::zeros_like::call(t, None, None, None, None, None)
}
fn layout(
    input: &Tensor,
    hx: &[Tensor],
    params: &[Tensor],
    bias: bool,
    layers: i64,
    bidir: bool,
) -> Result<(i64, usize)> {
    let directions = if bidir { 2 } else { 1 };
    let stride = if bias { 4 } else { 2 };
    torch_check!(
        input.dim() == 3 && hx.len() == 2 && hx[0].dim() == 3 && hx[1].dim() == 3,
        "expected input and two 3D hidden states"
    );
    torch_check!(
        hx[0].size(2) == hx[1].size(2),
        "LSTM with projections is not currently supported with MPS."
    );
    torch_check!(
        layers > 0
            && layers.checked_mul(directions) == Some(hx[0].size(0))
            && hx[0].sizes() == hx[1].sizes()
            && (hx[0].size(0) as usize).checked_mul(stride) == Some(params.len()),
        "incorrect number of LSTM parameters"
    );
    Ok((directions, stride))
}

#[allow(clippy::too_many_arguments)]
pub fn _lstm_mps(
    input: &Tensor,
    hx: &[Tensor],
    params: &[Tensor],
    bias: bool,
    layers: i64,
    dropout: f64,
    train: bool,
    bidir: bool,
    first: bool,
) -> Result<Outputs> {
    let (directions, stride) = layout(input, hx, params, bias, layers, bidir)?;
    let mut data = time_major(input, first)?;
    let steps = data.size(0);
    torch_check!(steps > 0, "Expected sequence length to be larger than 0 in RNN");
    let (mut hs, mut cs, mut zs, mut cells, mut saved) = (vec![], vec![], vec![], vec![], vec![]);
    for layer in 0..layers {
        let (mut outputs, mut gates, mut history) = (vec![], vec![], vec![]);
        for dir in 0..directions {
            let index = layer * directions + dir;
            let p = &params[index as usize * stride..][..stride];
            let mut h = select(&hx[0], index)?;
            let mut c = select(&hx[1], index)?;
            let (mut ys, mut zt, mut ct) = (vec![], vec![], vec![]);
            for i in 0..steps {
                let t = if dir == 0 { i } else { steps - 1 - i };
                let x = ops::linear::call(&select(&data, t)?, &p[0], p.get(2))?;
                let z = add(&x, &ops::linear::call(&h, &p[1], p.get(3))?)?;
                let [i, f, g, o] = lstm_activations(&z)?;
                c = add(&ops::mul::call(&c, &f)?, &ops::mul::call(&i, &g)?)?;
                h = ops::mul::call(&o, &ops::tanh::call(&c)?)?;
                ys.push(h.shallow_clone());
                ct.push(c.shallow_clone());
                zt.push(z);
            }
            if dir != 0 {
                ys.reverse();
                ct.reverse();
                zt.reverse();
            }
            outputs.push(ops::stack::call(&ys, 0)?);
            gates.push(ops::stack::call(&zt, 0)?);
            history.push(ops::stack::call(&ct, 0)?);
            hs.push(h);
            cs.push(c);
        }
        data = ops::cat::call(&outputs, -1)?;
        zs.push(ops::cat::call(&gates, -1)?);
        cells.push(ops::cat::call(&history, -1)?);
        if layer + 1 < layers {
            saved.push(data.shallow_clone());
            if train && dropout > 0.0 {
                data = ops::dropout::call(&data, dropout, true)?;
            }
        }
    }
    let output = ops::contiguous::call(&time_major(&data, first)?, MemoryFormat::Contiguous)?;
    let inter = if saved.is_empty() {
        ops::zeros::call(&[1], Some(input.dtype()), None, Some(input.device()), None)?
    } else {
        ops::stack::call(&saved, 0)?
    };
    Ok((
        output,
        ops::stack::call(&hs, 0)?,
        ops::stack::call(&cs, 0)?,
        ops::stack::call(&zs, 0)?,
        ops::stack::call(&cells, 0)?,
        inter,
    ))
}

/// Work backwards through each direction using the pre-activation gates and cell history.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn lstm_mps_backward(
    grad_y: Option<&Tensor>,
    grad_h: Option<&Tensor>,
    grad_c: Option<&Tensor>,
    z: &Tensor,
    cells: &Tensor,
    input: &Tensor,
    saved: &Tensor,
    hx: &[Tensor],
    params: &[Tensor],
    bias: bool,
    layers: i64,
    _dropout: f64,
    _train: bool,
    bidir: bool,
    first: bool,
) -> Result<(Tensor, Vec<Tensor>, Vec<Tensor>)> {
    let (directions, stride) = layout(input, hx, params, bias, layers, bidir)?;
    let data = time_major(input, first)?;
    let steps = data.size(0);
    let width = hx[0].size(2);
    torch_check!(steps > 0 && width <= i64::MAX / 8, "invalid LSTM state size");
    let mut dy = if let Some(y) = grad_y {
        time_major(y, first)?
    } else {
        ops::zeros::call(
            &[steps, data.size(1), directions * width],
            Some(input.dtype()),
            None,
            Some(input.device()),
            None,
        )?
    };
    let (mut dh0, mut dc0, mut weights) = (vec![], vec![], vec![]);
    for layer in (0..layers).rev() {
        let x = if layer == 0 { data.shallow_clone() } else { select(saved, layer - 1)? };
        let mut dx = zeros(&x)?;
        for dir in (0..directions).rev() {
            let index = layer * directions + dir;
            let p = &params[index as usize * stride..][..stride];
            let h0 = select(&hx[0], index)?;
            let c0 = select(&hx[1], index)?;
            let mut dh = if let Some(t) = grad_h { select(t, index)? } else { zeros(&h0)? };
            let mut dc = if let Some(t) = grad_c { select(t, index)? } else { zeros(&c0)? };
            let gates = ops::narrow::call(&select(z, layer)?, -1, dir * 4 * width, 4 * width)?;
            let memory = ops::narrow::call(&select(cells, layer)?, -1, dir * width, width)?;
            let out_grad = ops::narrow::call(&dy, -1, dir * width, width)?;
            let (mut inputs, mut hidden, mut deltas) = (vec![], vec![], vec![]);
            for i in (0..steps).rev() {
                let t = if dir == 0 { i } else { steps - 1 - i };
                let (prev_h, prev_c) = if i == 0 {
                    (h0.shallow_clone(), c0.shallow_clone())
                } else {
                    let prev = if dir == 0 { t - 1 } else { t + 1 };
                    let c = select(&memory, prev)?;
                    let o = ops::sigmoid::call(&ops::narrow::call(
                        &select(&gates, prev)?,
                        1,
                        width * 3,
                        width,
                    )?)?;
                    (ops::mul::call(&o, &ops::tanh::call(&c)?)?, c)
                };
                let incoming = add(&dh, &select(&out_grad, t)?)?;
                let (dg, _, cell, _, _) = lstm_grad(
                    Some(&incoming),
                    Some(&dc),
                    &prev_c,
                    &select(&memory, t)?,
                    lstm_activations(&select(&gates, t)?)?,
                    false,
                )?;
                let dg = dg.expect("incoming hidden gradient");
                dc = cell.expect("incoming cell gradient");
                dh = ops::mm::call(&dg, &p[1])?;
                inputs.push(ops::mm::call(&dg, &p[0])?);
                hidden.push(prev_h);
                deltas.push(dg);
            }
            if dir == 0 {
                inputs.reverse();
                hidden.reverse();
                deltas.reverse();
            }
            dx = add(&dx, &ops::stack::call(&inputs, 0)?)?;
            let dg = ops::cat::call(&deltas, 0)?;
            let dt = ops::t::call(&dg)?;
            let dw = ops::mm::call(&dt, &ops::flatten::call(&x, 0, 1)?)?;
            let dr = ops::mm::call(&dt, &ops::cat::call(&hidden, 0)?)?;
            if bias {
                let db = ops::sum_dim_intlist::call(&dg, Some(&[0]), false, None)?;
                weights.push(db.shallow_clone());
                weights.push(db);
            }
            weights.push(dr);
            weights.push(dw);
            dh0.push(dh);
            dc0.push(dc);
        }
        dy = dx;
    }
    weights.reverse();
    dh0.reverse();
    dc0.reverse();
    let dx = ops::contiguous::call(&time_major(&dy, first)?, MemoryFormat::Contiguous)?;
    Ok((dx, vec![ops::stack::call(&dh0, 0)?, ops::stack::call(&dc0, 0)?], weights))
}
