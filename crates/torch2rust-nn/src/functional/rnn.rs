// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/RNN.cpp (missing: fused and quantized kernels)

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, torch_check, torch_check_value};

#[derive(Clone, Copy)]
pub(crate) enum Mode<'a> {
    Simple(&'a str),
    Gru,
    Lstm,
}

impl Mode<'_> {
    pub(crate) fn gates(self) -> i64 {
        match self {
            Self::Simple(_) => 1,
            Self::Gru => 3,
            Self::Lstm => 4,
        }
    }
}

pub(crate) struct Weights<'a> {
    pub ih: &'a Tensor,
    pub hh: &'a Tensor,
    pub bi: Option<&'a Tensor>,
    pub bh: Option<&'a Tensor>,
    pub hr: Option<&'a Tensor>,
}

pub(crate) type State = (Tensor, Option<Tensor>);

fn add(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    ops::add::call(a, b, 1.into())
}

impl Weights<'_> {
    fn step(&self, mode: Mode<'_>, x: &Tensor, h: &Tensor, c: Option<&Tensor>) -> Result<State> {
        let i = ops::linear::call(x, self.ih, self.bi)?;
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
                let keep = ops::mul::call(&gate(1)?, c.expect("LSTM cell state"))?;
                let write = ops::mul::call(&gate(0)?, &ops::tanh::call(&part(&gates, 2)?)?)?;
                let cell = add(&keep, &write)?;
                let y = ops::mul::call(&gate(3)?, &ops::tanh::call(&cell)?)?;
                (y, Some(cell))
            }
        };
        Ok((if let Some(hr) = self.hr { ops::linear::call(&y, hr, None)? } else { y }, cell))
    }

    pub(crate) fn cell(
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
        let got = x.try_size(1)?;
        let expected = self.ih.try_size(1)?;
        torch_check!(
            got == expected,
            "input has inconsistent input_size: got {got} expected {expected}"
        );
        for (label, t) in std::iter::once(&h).chain(c.as_ref()).enumerate() {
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
            let expected = gates * size;
            torch_check!(
                got == expected,
                "weight_{label} first dim must be {gates} * hidden_size = {expected}, but got {got}"
            );
        }
        let (y, c) = self.step(mode, &x, &h, c.as_ref())?;
        if single {
            Ok((
                ops::squeeze_dim::call(&y, 0)?,
                c.map(|t| ops::squeeze_dim::call(&t, 0)).transpose()?,
            ))
        } else {
            Ok((y, c))
        }
    }
}

use crate::RecurrentBase;
use crate::utils::rnn::PackedSequence;

impl RecurrentBase {
    fn weights_for(&self, index: i64) -> Result<Weights<'_>> {
        let group = self.weights.0.get(index as usize);
        let count = if self.bias { 4 } else { 2 };
        torch_check!(
            group.is_some_and(|p| p.len() == count + usize::from(self.proj_size > 0)),
            "incorrect number of RNN parameters"
        );
        let p = group.expect("checked parameter group");
        Ok(Weights {
            ih: &p[0].1,
            hh: &p[1].1,
            bi: self.bias.then(|| &*p[2].1),
            bh: self.bias.then(|| &*p[3].1),
            hr: (self.proj_size > 0).then(|| &*p[count].1),
        })
    }

    pub(crate) fn sequence(
        &self,
        mode: Mode<'_>,
        x: &Tensor,
        h: Option<&Tensor>,
        c: Option<&Tensor>,
        packed: Option<&PackedSequence>,
    ) -> Result<(Tensor, State)> {
        let name = match mode {
            Mode::Lstm => "LSTM",
            Mode::Gru => "GRU",
            Mode::Simple(_) => "RNN",
        };
        let lstm = matches!(mode, Mode::Lstm);
        let suffix = if matches!(mode, Mode::Simple(_)) { " tensor" } else { "" };
        torch_check_value!(
            matches!(x.dim(), 2 | 3),
            "{name}: Expected input to be 2D or 3D, got {}D{suffix} instead",
            x.dim()
        );
        let ranges = packed.map(PackedSequence::steps).transpose()?;
        let single = x.dim() == 2 && packed.is_none();
        if packed.is_none()
            && let Some(h) = h
        {
            let dim = x.dim();
            let kind = if single { "unbatched" } else { "batched" };
            if let Some(c) = c {
                torch_check!(
                    h.dim() == dim && c.dim() == dim,
                    "For {kind} {dim}-D input, hx and cx should also be {dim}-D but got ({}-D, {}-D) tensors",
                    h.dim(),
                    c.dim()
                );
            } else {
                torch_check!(
                    h.dim() == dim,
                    "For {kind} {dim}-D input, hx should also be {dim}-D but got {}-D tensor",
                    h.dim()
                );
            }
        }
        let mut data = if single {
            ops::unsqueeze::call(x, 1)?
        } else if self.batch_first && packed.is_none() {
            ops::transpose::call(x, 0, 1)?
        } else {
            x.shallow_clone()
        };
        let (steps, batch) = if let Some(r) = &ranges {
            torch_check!(data.dim() == 2, "input must have 2 dimensions, got {}", data.dim());
            (r.len() as i64, r[0].1)
        } else {
            (data.try_size(0)?, data.try_size(1)?)
        };
        let width = data.try_size(-1)?;
        let dtype = x.dtype().name();
        let weight = self.weights_for(0)?.ih.dtype().name();
        torch_check_value!(
            dtype == weight,
            "RNN input dtype (torch.{dtype}) does not match weight dtype (torch.{weight}). Convert input: input.to(torch.{weight}), or convert model: model.to(torch.{dtype})"
        );
        torch_check!(
            width == self.input_size,
            "input.size(-1) must be equal to input_size. Expected {}, got {width}",
            self.input_size
        );
        torch_check!(steps > 0, "Expected sequence length to be larger than 0 in RNN");
        let directions = self.directions();
        let count = self.num_layers * directions;
        let initial = |state: Option<&Tensor>, size: i64, label: &str| -> Result<Tensor> {
            if let Some(t) = state {
                let t = if single { ops::unsqueeze::call(t, 1)? } else { t.shallow_clone() };
                let shape = t.shape();
                torch_check!(
                    shape[..] == [count, batch, size],
                    "Expected hidden{label} size ({count}, {batch}, {size}), got {:?}",
                    &shape[..]
                );
                if let Some(idx) = packed.and_then(|p| p.sorted_indices.as_ref()) {
                    ops::index_select::call(&t, 1, idx)
                } else {
                    Ok(t)
                }
            } else {
                ops::zeros::call(
                    &[count, batch, size],
                    Some(x.dtype()),
                    None,
                    Some(x.device()),
                    None,
                )
            }
        };
        let h = initial(h, self.output_size(), if lstm { "[0]" } else { "" })?;
        let c = lstm.then(|| initial(c, self.hidden_size, "[1]")).transpose()?;
        let mut hidden = Vec::new();
        let mut cells = Vec::new();
        for layer in 0..self.num_layers {
            let mut outputs = Vec::new();
            for direction in 0..directions {
                let index = layer * directions + direction;
                let weights = self.weights_for(index)?;
                let mut hy = ops::select::call(&h, 0, index)?;
                let mut cy = c.as_ref().map(|t| ops::select::call(t, 0, index)).transpose()?;
                let mut ys = Vec::new();
                for step in 0..steps {
                    let time = if direction == 0 { step } else { steps - 1 - step };
                    if let Some(ranges) = &ranges {
                        let (offset, n) = ranges[time as usize];
                        let input = ops::narrow::call(&data, 0, offset, n)?;
                        let active = |t: &Tensor| ops::narrow::call(t, 0, 0, n);
                        // The tail holds final states in forward order, initial states in reverse.
                        let restore = |next: Tensor, old: &Tensor| -> Result<Tensor> {
                            if batch == n {
                                Ok(next)
                            } else {
                                ops::cat::call(&[next, ops::narrow::call(old, 0, n, batch - n)?], 0)
                            }
                        };
                        let (next, cell) = weights.step(
                            mode,
                            &input,
                            &active(&hy)?,
                            cy.as_ref().map(active).transpose()?.as_ref(),
                        )?;
                        ys.push(next.shallow_clone());
                        hy = restore(next, &hy)?;
                        if let (Some(next), Some(old)) = (cell, cy.as_ref()) {
                            cy = Some(restore(next, old)?);
                        }
                    } else {
                        let input = ops::select::call(&data, 0, time)?;
                        (hy, cy) = weights.step(mode, &input, &hy, cy.as_ref())?;
                        ys.push(hy.shallow_clone());
                    }
                }
                if direction != 0 {
                    ys.reverse();
                }
                outputs.push(if packed.is_some() {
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
            if layer + 1 < self.num_layers && self.training.get() && self.dropout > 0.0 {
                data = ops::dropout::call(&data, self.dropout, true)?;
            }
        }
        let finish = |values: &[Tensor]| -> Result<Tensor> {
            let t = ops::stack::call(values, 0)?;
            if let Some(idx) = packed.and_then(|p| p.unsorted_indices.as_ref()) {
                ops::index_select::call(&t, 1, idx)
            } else if single {
                ops::squeeze_dim::call(&t, 1)
            } else {
                Ok(t)
            }
        };
        let output = if single {
            ops::squeeze_dim::call(&data, 1)?
        } else if self.batch_first && packed.is_none() {
            ops::transpose::call(&data, 0, 1)?
        } else {
            data
        };
        Ok((output, (finish(&hidden)?, lstm.then(|| finish(&cells)).transpose()?)))
    }
}
