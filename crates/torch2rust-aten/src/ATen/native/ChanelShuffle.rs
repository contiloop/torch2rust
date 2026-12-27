// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/ChanelShuffle.cpp (missing: named dimensions, XNNPACK)

use crate::{Tensor, ops};
use torch2rust_c10::{Result, torch_check, torch_error};

fn check(x: &Tensor, groups: i64) -> Result<i64> {
    torch_check!(
        x.dim() > 2,
        "channel_shuffle expects input with > 2 dims, but got input with sizes {:?}",
        x.sizes()
    );
    let c = x.try_size(1)?;
    torch_check!(
        groups > 0,
        "Number of groups to divide channels in must be positive. Value of groups:{groups}"
    );
    torch_check!(
        c % groups == 0,
        "Number of channels must be divisible by groups. Got {c} channels and {groups} groups."
    );
    Ok(c / groups)
}

pub fn channel_shuffle(x: &Tensor, groups: i64) -> Result<Tensor> {
    if x.is_mps() {
        return Err(torch_error!(
            NotImplemented,
            "The operator 'aten::channel_shuffle' is not currently implemented for the MPS device."
        ));
    }
    check(x, groups)?;
    if x.numel() == 0 {
        return ops::alias::call(x);
    }
    ops::native_channel_shuffle::call(x, groups)
}

pub fn channel_shuffle_cpu(x: &Tensor, groups: i64) -> Result<Tensor> {
    let width = check(x, groups)?;
    if x.numel() == 0 {
        return ops::alias::call(x);
    }
    let split = ops::reshape::call(x, &[x.try_size(0)?, groups, width, -1])?;
    let swapped = ops::transpose::call(&split, 1, 2)?;
    ops::clone::call(&ops::reshape::call(&swapped, &x.sizes())?, Some(x.suggest_memory_format()))
}

pub fn math_channel_shuffle(x: &Tensor, groups: i64) -> Result<Tensor> {
    let channels = x.try_size(1)?;
    torch_check!(
        groups > 0,
        "Number of groups to divide channels in must be positive. Value of groups:{groups}"
    );
    let split = ops::view::call(x, &[x.try_size(0)?, groups, channels / groups, -1])?;
    let swapped = ops::transpose::call(&split, 1, 2)?.try_contiguous()?;
    ops::reshape::call(&swapped, &x.sizes())
}
