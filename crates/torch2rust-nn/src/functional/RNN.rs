// SPDX-License-Identifier: BSD-3-Clause

//! Normalize module inputs and restore the original packed batch order.
use crate::RecurrentBase;
use crate::utils::rnn::PackedSequence;
use torch2rust_aten::native::rnn::Sequence;
pub(crate) use torch2rust_aten::native::rnn::{Mode, State, Weights};
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, torch_check, torch_check_value};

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
        let data = if single {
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
        self.try_check_input(&data, packed.map(|p| &p.batch_sizes))?;
        torch_check!(steps > 0, "Expected sequence length to be larger than 0 in RNN");
        let directions = self.directions();
        let count = self.num_layers * directions;
        let initial = |state: Option<&Tensor>, size: i64, label: &str| -> Result<Tensor> {
            if let Some(t) = state {
                let t = if single { ops::unsqueeze::call(t, 1)? } else { t.shallow_clone() };
                Self::check_state(&t, [count, batch, size], label)?;
                self.try_permute_hidden(&t, packed.and_then(|p| p.sorted_indices.as_ref()))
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

        let weights = (0..count).map(|i| self.weights_for(i)).collect::<Result<Vec<_>>>()?;
        let sequence = Sequence {
            mode,
            layers: self.num_layers,
            bidirectional: self.bidirectional,
            dropout: self.dropout,
            train: self.training.get(),
        };
        let (data, (hidden, cells)) =
            sequence.run(data, &h, c.as_ref(), &weights, ranges.as_deref())?;
        let finish = |t: Tensor| -> Result<Tensor> {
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
        Ok((output, (finish(hidden)?, cells.map(finish).transpose()?)))
    }
}
