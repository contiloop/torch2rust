// SPDX-License-Identifier: BSD-3-Clause

//! The adaptive classifier calls only the projections that have targets in the batch.
use crate::ASMOutput;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::{Result, torch_check, torch_error};

fn rows(mask: &Tensor) -> Result<Tensor> {
    ops::squeeze_dim::call(&ops::nonzero::call(mask)?, 1)
}

fn selected(logits: &Tensor, indices: &Tensor) -> Result<Tensor> {
    let log = ops::log_softmax::call(logits, 1, None)?;
    let column = ops::unsqueeze::call(indices, 1)?;
    ops::squeeze_dim::call(&ops::gather::call(&log, 1, &column, false)?, 1)
}

/// Python owns its child modules and calls them with hooks. Tensor operations run
/// outside the interpreter lock in both cases.
pub trait Projections {
    type Error;
    fn run<T: Send>(&self, f: impl FnOnce() -> Result<T> + Send) -> Result<T, Self::Error>;
    fn head(&self, x: &Tensor) -> Result<Tensor, Self::Error>;
    fn tail(&self, i: usize, x: &Tensor) -> Result<Tensor, Self::Error>;

    fn classify(
        &self,
        input: &Tensor,
        target: &Tensor,
        cutoffs: &[i64],
    ) -> Result<ASMOutput, Self::Error> {
        let (x, y, scalar, mut output, mut indices) = self.run(|| {
            torch_check!(cutoffs.len() >= 2, "Missing cutoffs");
            let scalar = target.dim() == 0;
            match target.dim() {
                1 => {
                    torch_check!(
                        input.try_size(0)? == target.try_size(0)?,
                        "Input and target should have the same size in the batch dimension."
                    );
                    torch_check!(
                        input.dim() == 2,
                        "1D target tensor expects 2D input tensors, but found inputs with size {:?}",
                        input.sizes()
                    );
                }
                0 => {
                    torch_check!(
                        input.dim() == 1,
                        "0D target tensor expects 1D input tensors, but found inputs with size {:?}",
                        input.sizes()
                    );
                }
                _ => return Err(torch_error!(
                    Runtime,
                    "0D or 1D target tensor expected, multi-target not supported"
                )),
            }
            let batch = |t: &Tensor| {
                if scalar { ops::unsqueeze::call(t, 0) } else { Ok(t.shallow_clone()) }
            };
            let y = batch(target)?;
            let output = ops::zeros::call(
                &[y.numel()], Some(input.dtype()), None, Some(input.device()), None
            )?;
            Ok((batch(input)?, y.shallow_clone(), scalar, output, y))
        })?;
        let mut used = 0;
        let mut low = 0_i64;
        for (i, &high) in cutoffs.iter().enumerate() {
            let (ids, count) = self.run(|| {
                let mask = ops::logical_and::call(
                    &ops::ge_scalar::call(&y, low.into())?,
                    &ops::lt_scalar::call(&y, high.into())?,
                )?;
                let ids = rows(&mask)?;
                let count = ids.numel();
                Ok((ids, count))
            })?;
            used += count;
            // The original targets already index the head for the shortlist.
            if i != 0 && count != 0 {
                let subset = self.run(|| ops::index_select::call(&x, 0, &ids))?;
                let logits = self.tail(i - 1, &subset)?;
                (output, indices) = self.run(|| {
                    let relative = ops::sub_scalar::call(
                        &ops::index_select::call(&y, 0, &ids)?,
                        low.into(),
                        1.into(),
                    )?;
                    let local = selected(&logits, &relative)?;
                    let cluster = cutoffs[0] + (i - 1) as i64;
                    Ok((
                        ops::index_copy::call(&output, 0, &ids, &local)?,
                        ops::index_fill::call(&indices, 0, &ids, cluster.into())?,
                    ))
                })?;
            }
            low = high;
        }
        self.run(|| {
            if used != y.numel() {
                let min = ops::min::call(&y)?.try_item()?.to::<i64>()?;
                let max = ops::max::call(&y)?.try_item()?.to::<i64>()?;
                return Err(torch_error!(
                    Runtime,
                    "Target values should be in [0, {}], but values in range [{min}, {max}] were found. ",
                    low - 1
                ));
            }
            Ok(())
        })?;
        let head = self.head(&x)?;
        self.run(|| {
            let output = output.try_add(&selected(&head, &indices)?)?.try_to(output.dtype())?;
            let loss = ops::mean::call(&output.try_neg()?, None)?;
            let output = if scalar { ops::squeeze_dim::call(&output, 0)? } else { output };
            Ok(ASMOutput { output, loss })
        })
    }

    fn full(
        &self,
        input: &Tensor,
        head: &Tensor,
        short: i64,
        clusters: usize,
    ) -> Result<Tensor, Self::Error> {
        let log = self.run(|| ops::log_softmax::call(head, 1, None))?;
        let mut parts = vec![self.run(|| ops::narrow::call(&log, 1, 0, short))?];
        for i in 0..clusters {
            let logits = self.tail(i, input)?;
            parts.push(self.run(|| {
                let prior = ops::narrow::call(&log, 1, short + i as i64, 1)?;
                ops::log_softmax::call(&logits, 1, None)?.try_add(&prior)
            })?);
        }
        self.run(|| ops::cat::call(&parts, 1)?.try_to(input.dtype()))
    }

    fn predictions(
        &self,
        input: &Tensor,
        short: i64,
        clusters: usize,
    ) -> Result<Tensor, Self::Error> {
        let head = self.head(input)?;
        let argmax = |x: &Tensor| ops::argmax::call(x, Some(1), false);
        let (best, ids, count, total) = self.run(|| {
            let best = argmax(&head)?;
            let ids = rows(&ops::ge_scalar::call(&best, short.into())?)?;
            let sizes = (ids.numel(), best.numel());
            Ok((best, ids, sizes.0, sizes.1))
        })?;
        if count == 0 {
            return Ok(best);
        }
        if count == total {
            let scores = self.full(input, &head, short, clusters)?;
            return self.run(|| argmax(&scores));
        }
        let subset = |t: &Tensor| self.run(|| ops::index_select::call(t, 0, &ids));
        let scores = self.full(&subset(input)?, &subset(&head)?, short, clusters)?;
        self.run(|| ops::index_copy::call(&best, 0, &ids, &argmax(&scores)?))
    }
}
