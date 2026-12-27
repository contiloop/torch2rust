// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/AveragePool3d.cpp

//! Fixed volume averages use the same window iterator as adaptive averages.
use super::pool::{Averages, PoolParams, check_output_size, with_contiguous};
use crate::{StructuredOutputs, Tensor};
use torch2rust_c10::{Result, torch_check};

fn params(
    size: &[i64],
    stride: &[i64],
    padding: &[i64],
    divisor: Option<i64>,
) -> Result<PoolParams<3>> {
    torch_check!(divisor != Some(0), "divisor must be not zero");
    PoolParams::new("avg_pool3d", size, stride, padding, &[1])
}

#[allow(clippy::too_many_arguments)]
pub fn shape(
    outputs: &mut StructuredOutputs,
    x: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    ceil: bool,
    _include: bool,
    divisor: Option<i64>,
) -> Result<()> {
    let size = params(k, s, p, divisor)?.volume_size(x, ceil, true)?;
    outputs.set_output_raw_strided(0, &size, None, x.options())
}

#[allow(clippy::too_many_arguments)]
pub fn backward_shape(
    outputs: &mut StructuredOutputs,
    g: &Tensor,
    x: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    ceil: bool,
    _include: bool,
    divisor: Option<i64>,
) -> Result<()> {
    let size = params(k, s, p, divisor)?.volume_size(x, ceil, true)?;
    check_output_size(g, &size)?;
    torch_check!(
        g.dtype() == x.dtype(),
        "expected dtype {} for gradOutput but got {}",
        x.dtype(),
        g.dtype()
    );
    outputs.set_output_raw_strided(0, &x.sizes(), None, x.options())
}

#[allow(clippy::too_many_arguments)]
pub fn run(
    src: &Tensor,
    k: &[i64],
    s: &[i64],
    p: &[i64],
    include: bool,
    divisor: Option<i64>,
    out: &Tensor,
    kernel: impl FnOnce(&Averages<3>, &Tensor, &Tensor) -> Result<()>,
) -> Result<()> {
    let params = params(k, s, p, divisor)?;
    if out.numel() == 0 {
        return Ok(());
    }
    let avg = Averages::Fixed { params, count_include_pad: include, divisor };
    with_contiguous([src], &[out], |[x], outputs| kernel(&avg, x, outputs[0]))
}
