// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/ConvolutionTBC.cpp

//! Time-major convolution. Each kernel tap contracts the channel dimension
//! for its overlapping interval of time steps and every batch member.

use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check, torch_error};

struct Shape {
    time: i64,
    batch: i64,
    cin: i64,
    cout: i64,
    kernel: i64,
    length: i64,
    pad: i64,
}

impl Shape {
    fn new(x: &Tensor, w: &Tensor, b: &Tensor, pad: i64) -> Result<Self> {
        let xs = x.sizes();
        let ws = w.sizes();
        let [time, batch, cin] = xs.as_slice() else {
            return Err(torch_error!(Runtime, "Input must have 3 dims: time, batch, in_channel"));
        };
        let [kernel, channels, cout] = ws.as_slice() else {
            return Err(torch_error!(
                Runtime,
                "Weight tensor must have 3 dims: kernel_width, in_channels, out_channels."
            ));
        };
        torch_check!(b.dim() == 1, "Bias must be 1-D");
        torch_check!(
            cin == channels,
            "Input dim 2 (input channels) is not == dim 1 in the weight tensor"
        );
        torch_check!(
            *cout == b.try_size(0)?,
            "Bias size must equal dim 2 in the weight tensor (output channels)."
        );
        let length =
            i64::try_from(i128::from(*time) - i128::from(*kernel) + 1 + 2 * i128::from(pad))
                .map_err(|_| torch_error!(Runtime, "conv_tbc output size overflow"))?;
        Ok(Self {
            time: *time,
            batch: *batch,
            cin: *cin,
            cout: *cout,
            kernel: *kernel,
            length,
            pad,
        })
    }

    fn taps(&self, mut apply: impl FnMut(i64, i64, i64, i64, i64) -> Result<()>) -> Result<()> {
        for k in 0..self.kernel {
            let delta = i128::from(k) - i128::from(self.pad);
            let input = delta.max(0);
            let output = (-delta).max(0);
            let len = (i128::from(self.time) - input).min(i128::from(self.length) - output);
            if len > 0 {
                let rows = (len as i64)
                    .checked_mul(self.batch)
                    .ok_or_else(|| torch_error!(Runtime, "conv_tbc batch size overflow"))?;
                apply(k, input as i64, output as i64, len as i64, rows)?;
            }
        }
        Ok(())
    }
}

fn block(x: &Tensor, start: i64, len: i64, rows: i64, cols: i64) -> Result<Tensor> {
    ops::view::call(&x.try_narrow(0, start, len)?, &[rows, cols])
}
fn accumulate(out: &Tensor, a: &Tensor, b: &Tensor) -> Result<()> {
    ops::addmm_::call(out, a, b, 1.into(), 1.into())?;
    Ok(())
}
pub fn conv_tbc(x: &Tensor, w: &Tensor, b: &Tensor, pad: i64) -> Result<Tensor> {
    let s = Shape::new(x, w, b, pad)?;
    let out = ops::new_empty::call(x, &[s.length, s.batch, s.cout], None, None, None, None)?;
    ops::copy_::call(&out, b, false)?;
    s.taps(|k, i, o, len, rows| {
        accumulate(
            &block(&out, o, len, rows, s.cout)?,
            &block(x, i, len, rows, s.cin)?,
            &ops::select::call(w, 0, k)?,
        )
    })?;
    Ok(out)
}

pub fn conv_tbc_backward(
    grad: &Tensor,
    x: &Tensor,
    w: &Tensor,
    b: &Tensor,
    pad: i64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let s = Shape::new(x, w, b, pad)?;
    let zeros = |t: &Tensor| {
        ops::zeros_like::call(t, None, None, None, None, Some(MemoryFormat::Contiguous))
    };
    let (dx, dw, db) = (zeros(x)?, zeros(w)?, zeros(b)?);
    s.taps(|k, i, o, len, rows| {
        let dy = block(grad, o, len, rows, s.cout)?;
        accumulate(
            &block(&dx, i, len, rows, s.cin)?,
            &dy,
            &ops::t::call(&ops::select::call(w, 0, k)?)?,
        )?;
        accumulate(
            &ops::select::call(&dw, 0, k)?,
            &ops::t::call(&block(x, i, len, rows, s.cin)?)?,
            &dy,
        )
    })?;
    let sum = |t: &Tensor| ops::sum_dim_intlist::call(t, Some(&[0]), false, None);
    ops::copy_::call(&db, &sum(&sum(grad)?)?, false)?;
    Ok((dx, dw, db))
}
