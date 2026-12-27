// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/PixelShuffle.h
//   ported aten/src/ATen/native/PixelShuffle.cpp
//   replaced aten/src/ATen/native/mps/operations/PixelShuffle.mm

use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, torch_check, torch_error};

pub fn pixel_shuffle(x: &Tensor, factor: i64) -> Result<Tensor> {
    rearrange(x, factor, true)
}
pub fn pixel_unshuffle(x: &Tensor, factor: i64) -> Result<Tensor> {
    rearrange(x, factor, false)
}

fn rearrange(x: &Tensor, f: i64, up: bool) -> Result<Tensor> {
    if x.is_mps() && f == 1 {
        return ops::clone::call(x, None);
    }
    let (name, arg) = if up {
        ("pixel_shuffle", "upscale_factor")
    } else {
        ("pixel_unshuffle", "downscale_factor")
    };
    let shape = x.sizes();
    let [batch @ .., c, h, w] = shape.as_slice() else {
        return Err(torch_error!(
            Runtime,
            "{name} expects input to have at least 3 dimensions, but got input with {} dimension(s)",
            shape.len()
        ));
    };
    torch_check!(f > 0, "{name} expects a positive {arg}, but got {f}");
    let (c, h, w) = (*c, *h, *w);
    let scale = |d: i64| {
        d.checked_mul(f).ok_or_else(|| torch_error!(Runtime, "{name} output size overflow"))
    };
    let (split, order, out) = if up {
        let square = f.checked_mul(f).ok_or_else(|| {
            torch_error!(
                Value,
                "upscale factor is too large, (upscale_factor)^2 overflowed: upscale_factor={f}"
            )
        })?;
        torch_check!(
            c % square == 0,
            "pixel_shuffle expects its input's 'channel' dimension to be divisible by the square of upscale_factor, but input.size(-3)={c} is not divisible by {square}"
        );
        ([c / square, f, f, h, w], [0, 3, 1, 4, 2], [c / square, scale(h)?, scale(w)?])
    } else {
        torch_check!(
            h % f == 0,
            "pixel_unshuffle expects height to be divisible by downscale_factor, but input.size(-2)={h} is not divisible by {f}"
        );
        torch_check!(
            w % f == 0,
            "pixel_unshuffle expects width to be divisible by downscale_factor, but input.size(-1)={w} is not divisible by {f}"
        );
        if x.is_cpu() && x.numel() == 0 {
            return ops::clone::call(x, None);
        }
        ([c, h / f, f, w / f, f], [0, 2, 4, 1, 3], [scale(scale(c)?)?, h / f, w / f])
    };
    let format = if x.is_cpu() { x.suggest_memory_format() } else { MemoryFormat::Contiguous };
    torch_check!(
        x.numel() == 0 || format != MemoryFormat::ChannelsLast3d,
        "Unsupported memory format. Supports only ChannelsLast, Contiguous"
    );
    let n = batch.len() as i64;
    let permutation: Vec<_> = (0..n).chain(order.map(|i| i + n)).collect();
    let split = ops::reshape::call(x, &[batch, &split].concat())?;
    let swapped = ops::permute::call(&split, &permutation)?;
    let result = ops::reshape::call(&swapped, &[batch, &out].concat())?;
    // Even a factor of one must return independent storage.
    ops::clone::call(&result, Some(format))
}
