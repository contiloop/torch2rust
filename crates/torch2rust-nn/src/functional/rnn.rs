// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/RNN.cpp (missing: sequence layers, fused and quantized kernels)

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
