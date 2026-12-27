// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/mkldnn/RNN.cpp (missing: vendor packed weights and workspace format)

//! A single time-major LSTM direction. Layer stacking and batch transposes belong
//! to the caller. Recompute gate histories during backward instead of decoding
//! backend-private workspace bytes.

use super::rnn_ops::{_lstm_mps, lstm_mps_backward};
use crate::{Tensor, ops};
use torch2rust_c10::{GradMode, Result, ScalarType, torch_check};

type Forward = (Tensor, Tensor, Tensor, Option<Tensor>);
pub type Gradients = (
    Option<Tensor>,
    Option<Tensor>,
    Option<Tensor>,
    Option<Tensor>,
    Option<Tensor>,
    Option<Tensor>,
    Option<Tensor>,
);

fn ordered(x: &Tensor, reverse: bool) -> Result<Tensor> {
    if reverse { ops::flip::call(x, &[0]) } else { Ok(x.shallow_clone()) }
}

struct Layer {
    input: Tensor,
    state: [Tensor; 2],
    weights: Vec<Tensor>,
    bias: bool,
}
impl Layer {
    #[allow(clippy::too_many_arguments)]
    fn new(
        x: &Tensor,
        w: &Tensor,
        r: &Tensor,
        bi: &Tensor,
        bh: &Tensor,
        h: &Tensor,
        c: &Tensor,
        reverse: bool,
        mode: i64,
        hidden: i64,
        bias: bool,
        batches: &[i64],
    ) -> Result<Self> {
        torch_check!(mode == 2, "mkldnn_rnn_layer only supports LSTM");
        torch_check!(batches.is_empty(), "mkldnn_rnn doesn't support packed input");
        torch_check!(
            x.dim() == 3 && x.size(0) > 0 && hidden > 0,
            "expected a non-empty time-major LSTM input"
        );
        let batch = x.size(1);
        torch_check!(
            h.sizes() == c.sizes() && h.numel() == batch.checked_mul(hidden).unwrap_or(-1),
            "invalid LSTM state size"
        );
        let gates = hidden
            .checked_mul(4)
            .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "LSTM gate size overflow"))?;
        torch_check!(
            w.sizes()[..] == [gates, x.size(2)] && r.sizes()[..] == [gates, hidden],
            "invalid LSTM weight size"
        );
        let mut weights = vec![w.shallow_clone(), r.shallow_clone()];
        if bias {
            torch_check!(
                bi.sizes()[..] == [gates] && bh.sizes()[..] == [gates],
                "invalid LSTM bias size"
            );
            weights.extend([bi.shallow_clone(), bh.shallow_clone()]);
        }
        let state = |v: &Tensor| ops::reshape::call(v, &[1, batch, hidden]);
        Ok(Self { input: ordered(x, reverse)?, state: [state(h)?, state(c)?], weights, bias })
    }
}

#[allow(clippy::too_many_arguments)]
pub fn mkldnn_rnn_layer(
    x: &Tensor,
    w: &Tensor,
    r: &Tensor,
    bi: &Tensor,
    bh: &Tensor,
    h: &Tensor,
    c: &Tensor,
    reverse: bool,
    batches: &[i64],
    mode: i64,
    hidden: i64,
    _layers: i64,
    bias: bool,
    _bidir: bool,
    _first: bool,
    train: bool,
) -> Result<Forward> {
    let l = Layer::new(x, w, r, bi, bh, h, c, reverse, mode, hidden, bias, batches)?;
    let (y, hy, cy, _, _, _) =
        _lstm_mps(&l.input, &l.state, &l.weights, bias, 1, 0., train, false, false)?;
    let workspace = GradMode::is_enabled()
        .then(|| ops::zeros::call(&[0], Some(ScalarType::Byte), None, Some(x.device()), None))
        .transpose()?;
    Ok((
        ordered(&y, reverse)?,
        ops::reshape::call(&hy, &h.sizes())?,
        ops::reshape::call(&cy, &c.sizes())?,
        workspace,
    ))
}

#[allow(clippy::too_many_arguments)]
pub fn mkldnn_rnn_layer_backward(
    x: &Tensor,
    w: &Tensor,
    r: &Tensor,
    bi: &Tensor,
    bh: &Tensor,
    h: &Tensor,
    c: &Tensor,
    _y: &Tensor,
    _hy: &Tensor,
    _cy: &Tensor,
    dy: Option<&Tensor>,
    dh: Option<&Tensor>,
    dc: Option<&Tensor>,
    reverse: bool,
    mode: i64,
    hidden: i64,
    _layers: i64,
    bias: bool,
    train: bool,
    _bidir: bool,
    batches: &[i64],
    _first: bool,
    _workspace: &Tensor,
) -> Result<Gradients> {
    if dy.is_none() && dh.is_none() && dc.is_none() {
        return Ok(Default::default());
    }
    let mut l = Layer::new(x, w, r, bi, bh, h, c, reverse, mode, hidden, bias, batches)?;
    // Even for bias-free input the ATen backward schema returns both bias gradients.
    if !l.bias {
        let zero = ops::zeros::call(&[w.size(0)], Some(x.dtype()), None, Some(x.device()), None)?;
        l.weights.extend([zero.shallow_clone(), zero]);
    }
    let (_, _, _, z, cells, saved) =
        _lstm_mps(&l.input, &l.state, &l.weights, true, 1, 0., train, false, false)?;
    let dy = dy.map(|t| ordered(t, reverse)).transpose()?;
    let reshape = |t: &Tensor| ops::reshape::call(t, &l.state[0].sizes());
    let dh = dh.map(reshape).transpose()?;
    let dc = dc.map(reshape).transpose()?;
    let (dx, states, params) = lstm_mps_backward(
        dy.as_ref(),
        dh.as_ref(),
        dc.as_ref(),
        &z,
        &cells,
        &l.input,
        &saved,
        &l.state,
        &l.weights,
        true,
        1,
        0.,
        train,
        false,
        false,
    )?;
    let [dw, dr, db, db2]: [Tensor; 4] = params.try_into().expect("one LSTM direction with biases");
    Ok((
        Some(ordered(&dx, reverse)?),
        Some(dw),
        Some(dr),
        Some(db),
        Some(ops::clone::call(&db2, None)?),
        Some(ops::reshape::call(&states[0], &h.sizes())?),
        Some(ops::reshape::call(&states[1], &c.sizes())?),
    ))
}
