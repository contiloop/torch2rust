// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/RNN.h (missing: vendor dispatch stubs)
//   partial aten/src/ATen/native/RNN.cpp (missing: fused and quantized kernels)

//! Composite recurrent cells and time-major or packed sequences.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, torch_check, torch_check_value};

#[derive(Clone, Copy)]
pub enum Mode<'a> {
    Simple(&'a str),
    Gru,
    Lstm,
}

impl Mode<'_> {
    pub fn gates(self) -> i64 {
        match self {
            Self::Simple(_) => 1,
            Self::Gru => 3,
            Self::Lstm => 4,
        }
    }
}

pub struct Weights<'a> {
    pub ih: &'a Tensor,
    pub hh: &'a Tensor,
    pub bi: Option<&'a Tensor>,
    pub bh: Option<&'a Tensor>,
    pub hr: Option<&'a Tensor>,
}

pub type State = (Tensor, Option<Tensor>);

fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::add::call(a, b, 1.into())
}

impl Weights<'_> {
    fn step(
        &self,
        mode: Mode<'_>,
        x: &Tensor,
        h: &Tensor,
        c: Option<&Tensor>,
        projected: bool,
    ) -> Result<State> {
        let i = if projected { x.shallow_clone() } else { ops::linear::call(x, self.ih, self.bi)? };
        let g = ops::linear::call(h, self.hh, self.bh)?;
        let width = self.hh.try_size(0)? / mode.gates();
        let part = |t: &Tensor, k: i64| ops::narrow::call(t, 1, k * width, width);
        let (y, cell) = match mode {
            Mode::Simple(name) => {
                let a = add(&g, &i)?;
                torch_check!(matches!(name, "relu" | "tanh"), "Unknown nonlinearity: {name}");
                (if name == "relu" { ops::relu::call(&a)? } else { ops::tanh::call(&a)? }, None)
            }
            Mode::Gru => {
                let gate = |k| ops::sigmoid::call(&add(&part(&g, k)?, &part(&i, k)?)?);
                let reset = gate(0)?;
                let update = gate(1)?;
                let new =
                    ops::tanh::call(&add(&part(&i, 2)?, &ops::mul::call(&part(&g, 2)?, &reset)?)?)?;
                (add(&ops::mul::call(&ops::sub::call(h, &new, 1.into())?, &update)?, &new)?, None)
            }
            Mode::Lstm => {
                let gates = add(&g, &i)?;
                let gate = |k| ops::sigmoid::call(&part(&gates, k)?);
                let keep = ops::mul::call(
                    &gate(1)?,
                    c.ok_or_else(|| {
                        torch2rust_c10::torch_error!(Runtime, "lstm_cell expects two hidden states")
                    })?,
                )?;
                let write = ops::mul::call(&gate(0)?, &ops::tanh::call(&part(&gates, 2)?)?)?;
                let cell = add(&keep, &write)?;
                let y = ops::mul::call(&gate(3)?, &ops::tanh::call(&cell)?)?;
                (y, Some(cell))
            }
        };
        Ok((if let Some(hr) = self.hr { ops::linear::call(&y, hr, None)? } else { y }, cell))
    }

    pub fn cell(
        &self,
        mode: Mode<'_>,
        name: &str,
        x: &Tensor,
        hx: Option<(&Tensor, Option<&Tensor>)>,
    ) -> Result<State> {
        let check = |t: &Tensor, label: &str| -> Result<()> {
            torch_check_value!(
                matches!(t.dim(), 1 | 2),
                "{name}: Expected {label} to be 1D or 2D, got {}D instead",
                t.dim()
            );
            Ok(())
        };
        check(x, "input")?;
        let single = x.dim() == 1;
        let batch =
            |t: &Tensor| if single { ops::unsqueeze::call(t, 0) } else { Ok(t.shallow_clone()) };
        let x = batch(x)?;
        let n = x.try_size(0)?;
        let size = self.hh.try_size(1)?;
        let (h, c) = if let Some((h, c)) = hx {
            check(h, if c.is_some() { "hx[0]" } else { "hidden" })?;
            if let Some(c) = c {
                check(c, "hx[1]")?;
            }
            (batch(h)?, c.map(batch).transpose()?)
        } else {
            let h = ops::zeros::call(&[n, size], Some(x.dtype()), None, Some(x.device()), None)?;
            let c = matches!(mode, Mode::Lstm).then(|| h.shallow_clone());
            (h, c)
        };
        let (y, c) = self.checked_step(mode, &x, &h, c.as_ref())?;
        if single {
            Ok((
                ops::squeeze_dim::call(&y, 0)?,
                c.map(|t| ops::squeeze_dim::call(&t, 0)).transpose()?,
            ))
        } else {
            Ok((y, c))
        }
    }

    fn checked_step(
        &self,
        mode: Mode<'_>,
        x: &Tensor,
        h: &Tensor,
        c: Option<&Tensor>,
    ) -> Result<State> {
        let n = x.try_size(0)?;
        let size = self.hh.try_size(1)?;
        let got = x.try_size(1)?;
        let expected = self.ih.try_size(1)?;
        torch_check!(
            got == expected,
            "input has inconsistent input_size: got {got} expected {expected}"
        );
        for (label, t) in std::iter::once(h).chain(c).enumerate() {
            let b = t.try_size(0)?;
            torch_check!(b == n, "Input batch size {n} doesn't match hidden{label} batch size {b}");
            let got = t.try_size(1)?;
            torch_check!(
                got == size,
                "hidden{label} has inconsistent hidden_size: got {got}, expected {size}"
            );
        }
        for (label, w) in [("ih", self.ih), ("hh", self.hh)] {
            let got = w.try_size(0)?;
            let gates = mode.gates();
            let expected = gates
                .checked_mul(size)
                .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "RNN gate size overflow"))?;
            torch_check!(
                got == expected,
                "weight_{label} first dim must be {gates} * hidden_size = {expected}, but got {got}"
            );
        }
        self.step(mode, x, h, c, false)
    }
}

pub struct Sequence<'a> {
    pub mode: Mode<'a>,
    pub layers: i64,
    pub bidirectional: bool,
    pub dropout: f64,
    pub train: bool,
}

impl Sequence<'_> {
    // Input is time-major or packed. Callers handle sorting and batch_first.
    pub fn run(
        &self,
        mut data: Tensor,
        h: &Tensor,
        c: Option<&Tensor>,
        weights: &[Weights<'_>],
        ranges: Option<&[(i64, i64)]>,
    ) -> Result<(Tensor, State)> {
        let mode = self.mode;
        let directions = if self.bidirectional { 2 } else { 1 };
        let count = self
            .layers
            .checked_mul(directions)
            .ok_or_else(|| torch2rust_c10::torch_error!(Runtime, "too many RNN layers"))?;
        torch_check!(
            count > 0 && count == h.try_size(0)?,
            "Expected more hidden states in stacked_rnn"
        );
        if let Some(c) = c {
            torch_check!(c.try_size(0)? == count, "Expected more hidden states in stacked_rnn");
        }
        torch_check!(count as usize == weights.len(), "Expected more weights in stacked_rnn");
        let (steps, batch) = if let Some(r) = ranges {
            let first = r.first().ok_or_else(|| {
                torch2rust_c10::torch_error!(Runtime, "invalid packed batch sizes")
            })?;
            (r.len() as i64, first.1)
        } else {
            (data.try_size(0)?, data.try_size(1)?)
        };
        torch_check!(steps > 0, "Expected sequence length to be larger than 0 in RNN");
        let mut hidden = Vec::new();
        let mut cells = Vec::new();
        for layer in 0..self.layers {
            let mut outputs = Vec::new();
            for direction in 0..directions {
                let index = layer * directions + direction;
                let weights = &weights[index as usize];
                // One CPU projection makes the weight gradient a single product
                // over all time steps, including the shrinking packed batches.
                let projected = data.is_cpu();
                let inputs = if projected {
                    ops::linear::call(&data, weights.ih, weights.bi)?
                } else {
                    data.shallow_clone()
                };
                let mut hy = ops::select::call(h, 0, index)?;
                let mut cy = c.map(|t| ops::select::call(t, 0, index)).transpose()?;
                let mut ys = Vec::new();
                let mut finished_h = Vec::new();
                let mut finished_c = Vec::new();
                let mut active = batch;
                for step in 0..steps {
                    let time = if direction == 0 { step } else { steps - 1 - step };
                    let input = if let Some(ranges) = ranges {
                        let (offset, n) = ranges[time as usize];
                        // Preserve the recurrent edge when the batch does not change:
                        // an extra slice changes the accumulation order of GRU gradients.
                        if n < active {
                            let shrink =
                                |t: &Tensor, finished: &mut Vec<Tensor>| -> Result<Tensor> {
                                    if direction == 0 {
                                        finished.push(ops::narrow::call(t, 0, n, active - n)?);
                                    }
                                    ops::narrow::call(t, 0, 0, n)
                                };
                            hy = shrink(&hy, &mut finished_h)?;
                            if let Some(cell) = &cy {
                                cy = Some(shrink(cell, &mut finished_c)?);
                            }
                        } else if n > active {
                            let grow = |t: &Tensor, initial: &Tensor| -> Result<Tensor> {
                                let initial = ops::select::call(initial, 0, index)?;
                                let extra = ops::narrow::call(&initial, 0, active, n - active)?;
                                ops::cat::call(&[t.shallow_clone(), extra], 0)
                            };
                            hy = grow(&hy, h)?;
                            if let (Some(cell), Some(initial)) = (&cy, c) {
                                cy = Some(grow(cell, initial)?);
                            }
                        }
                        active = n;
                        ops::narrow::call(&inputs, 0, offset, n)?
                    } else {
                        ops::select::call(&inputs, 0, time)?
                    };
                    (hy, cy) = weights.step(mode, &input, &hy, cy.as_ref(), projected)?;
                    ys.push(hy.shallow_clone());
                }
                if !finished_h.is_empty() {
                    let finish = |mut parts: Vec<Tensor>, last: Tensor| {
                        parts.push(last);
                        parts.reverse();
                        ops::cat::call(&parts, 0)
                    };
                    hy = finish(finished_h, hy)?;
                    if let Some(cell) = cy {
                        cy = Some(finish(finished_c, cell)?);
                    }
                }
                if direction != 0 {
                    ys.reverse();
                }
                outputs.push(if ranges.is_some() {
                    ops::cat::call(&ys, 0)?
                } else {
                    ops::stack::call(&ys, 0)?
                });
                hidden.push(hy);
                if let Some(t) = cy {
                    cells.push(t);
                }
            }
            data = if directions == 1 { outputs.remove(0) } else { ops::cat::call(&outputs, -1)? };
            if layer + 1 < self.layers && self.train && self.dropout > 0.0 {
                data = ops::dropout::call(&data, self.dropout, true)?;
            }
        }
        let final_h = ops::stack::call(&hidden, 0)?;
        let final_c = c.map(|_| ops::stack::call(&cells, 0)).transpose()?;
        Ok((data, (final_h, final_c)))
    }
}

/// Validate the packed layout before slicing the data into time steps.
pub fn packed_steps(data: &Tensor, batch_sizes: &Tensor) -> Result<Vec<(i64, i64)>> {
    torch_check!(
        batch_sizes.is_cpu() && batch_sizes.dim() == 1,
        "batch_sizes must be a 1D CPU tensor"
    );
    let sizes = batch_sizes.try_to_vec::<i64>()?;
    let rows = data.try_size(0)?;
    let mut offset = 0;
    let mut previous = rows;
    let mut steps = Vec::new();
    for n in sizes {
        torch_check!(n > 0 && n <= previous && n <= rows - offset, "invalid packed batch sizes");
        steps.push((offset, n));
        offset += n;
        previous = n;
    }
    torch_check!(offset == rows && !steps.is_empty(), "invalid packed batch sizes");
    Ok(steps)
}

fn gather_params(params: &[Tensor], bias: bool, projection: bool) -> Result<Vec<Weights<'_>>> {
    let base = if bias { 4 } else { 2 };
    let width = base + usize::from(projection);
    let groups = params.chunks_exact(width);
    torch_check!(groups.remainder().is_empty(), "got an incorrect number of RNN parameters");
    Ok(groups
        .map(|p| Weights {
            ih: &p[0],
            hh: &p[1],
            bi: bias.then(|| &p[2]),
            bh: bias.then(|| &p[3]),
            hr: projection.then(|| &p[base]),
        })
        .collect())
}

impl Sequence<'_> {
    fn forward(
        &self,
        input: &Tensor,
        hx: (&Tensor, Option<&Tensor>),
        params: &[Tensor],
        bias: bool,
        batch_first: bool,
        batch_sizes: Option<&Tensor>,
    ) -> Result<(Tensor, State)> {
        let (h, c) = hx;
        for (kind, t) in std::iter::once(h)
            .chain(c)
            .map(|t| ("hidden", t))
            .chain(params.iter().map(|t| ("parameter", t)))
        {
            torch_check!(
                input.device() == t.device(),
                "Input and {kind} tensors are not at the same device, found input tensor at {} and {kind} tensor at {}",
                input.device(),
                t.device()
            );
        }
        let projection = if let Some(c) = c { h.try_size(2)? != c.try_size(2)? } else { false };
        let weights = gather_params(params, bias, projection)?;
        let ranges = batch_sizes.map(|sizes| packed_steps(input, sizes)).transpose()?;
        let data =
            if batch_first { ops::transpose::call(input, 0, 1)? } else { input.shallow_clone() };
        let (output, state) = self.run(data, h, c, &weights, ranges.as_deref())?;
        // ONE_HIDDEN_RNN transposes in place. LSTM returns a view instead.
        let output = match (batch_first, self.mode) {
            (false, _) => output,
            (true, Mode::Lstm) => ops::transpose::call(&output, 0, 1)?,
            (true, _) => ops::transpose_::call(&output, 0, 1)?,
        };
        Ok((output, state))
    }
}

macro_rules! one_hidden_rnn {
    ($name:ident,$packed:ident,$cell:ident,$mode:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $name(
            input: &Tensor,
            hx: &Tensor,
            params: &[Tensor],
            bias: bool,
            layers: i64,
            dropout: f64,
            train: bool,
            bidirectional: bool,
            batch_first: bool,
        ) -> Result<(Tensor, Tensor)> {
            let seq = Sequence { mode: $mode, layers, dropout, train, bidirectional };
            let (out, (h, _)) = seq.forward(input, (hx, None), params, bias, batch_first, None)?;
            Ok((out, h))
        }

        #[allow(clippy::too_many_arguments)]
        pub fn $packed(
            data: &Tensor,
            batch_sizes: &Tensor,
            hx: &Tensor,
            params: &[Tensor],
            bias: bool,
            layers: i64,
            dropout: f64,
            train: bool,
            bidirectional: bool,
        ) -> Result<(Tensor, Tensor)> {
            let seq = Sequence { mode: $mode, layers, dropout, train, bidirectional };
            let (out, (h, _)) =
                seq.forward(data, (hx, None), params, bias, false, Some(batch_sizes))?;
            Ok((out, h))
        }

        pub fn $cell(
            input: &Tensor,
            hx: &Tensor,
            ih: &Tensor,
            hh: &Tensor,
            bi: Option<&Tensor>,
            bh: Option<&Tensor>,
        ) -> Result<Tensor> {
            let weights = Weights { ih, hh, bi, bh, hr: None };
            Ok(weights.checked_step($mode, input, hx, None)?.0)
        }
    };
}

one_hidden_rnn!(rnn_tanh, rnn_tanh_data, rnn_tanh_cell, Mode::Simple("tanh"));
one_hidden_rnn!(rnn_relu, rnn_relu_data, rnn_relu_cell, Mode::Simple("relu"));
one_hidden_rnn!(gru, gru_data, gru_cell, Mode::Gru);

#[allow(clippy::too_many_arguments)]
pub fn lstm(
    input: &Tensor,
    hx: &[Tensor],
    params: &[Tensor],
    bias: bool,
    layers: i64,
    dropout: f64,
    train: bool,
    bidirectional: bool,
    batch_first: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    let seq = Sequence { mode: Mode::Lstm, layers, dropout, train, bidirectional };
    lstm_impl(seq, input, hx, params, bias, batch_first, None)
}

#[allow(clippy::too_many_arguments)]
pub fn lstm_data(
    data: &Tensor,
    batch_sizes: &Tensor,
    hx: &[Tensor],
    params: &[Tensor],
    bias: bool,
    layers: i64,
    dropout: f64,
    train: bool,
    bidirectional: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    let seq = Sequence { mode: Mode::Lstm, layers, dropout, train, bidirectional };
    lstm_impl(seq, data, hx, params, bias, false, Some(batch_sizes))
}

fn lstm_impl(
    seq: Sequence<'_>,
    input: &Tensor,
    hx: &[Tensor],
    params: &[Tensor],
    bias: bool,
    batch_first: bool,
    batch_sizes: Option<&Tensor>,
) -> Result<(Tensor, Tensor, Tensor)> {
    torch_check!(hx.len() == 2, "lstm expects two hidden states");
    let (out, (h, c)) =
        seq.forward(input, (&hx[0], Some(&hx[1])), params, bias, batch_first, batch_sizes)?;
    Ok((out, h, c.expect("LSTM produces cell state")))
}

pub fn lstm_cell(
    input: &Tensor,
    hx: &[Tensor],
    ih: &Tensor,
    hh: &Tensor,
    bi: Option<&Tensor>,
    bh: Option<&Tensor>,
) -> Result<(Tensor, Tensor)> {
    torch_check!(hx.len() == 2, "lstm_cell expects two hidden states");
    let weights = Weights { ih, hh, bi, bh, hr: None };
    let (h, c) = weights.checked_step(Mode::Lstm, input, &hx[0], Some(&hx[1]))?;
    Ok((h, c.expect("LSTM produces cell state")))
}
