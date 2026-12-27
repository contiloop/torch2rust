// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/Bucketization.cpp
//   replaced aten/src/ATen/native/BucketizationUtils.h
//   replaced aten/src/ATen/native/cuda/Bucketization.cu
//   replaced aten/src/ATen/native/mps/operations/Bucketization.mm

//! Batched binary search with a lower and upper bound per query.

use crate::{Tensor, ops, scalar_ops::wrapped_scalar_tensor_on};
use torch2rust_c10::{Result, Scalar, ScalarType, torch_check, torch_check_not_implemented};

pub fn searchsorted(
    b: &Tensor,
    x: &Tensor,
    small: bool,
    right: bool,
    side: Option<&str>,
    sorter: Option<&Tensor>,
) -> Result<Tensor> {
    let dtype = if small { ScalarType::Int } else { ScalarType::Long };
    let out = ops::empty::call(&[0], Some(dtype), None, Some(x.device()), None, None)?;
    searchsorted_out(b, x, small, right, side, sorter, &out)
}

pub fn searchsorted_out(
    b: &Tensor,
    x: &Tensor,
    small: bool,
    right: bool,
    side: Option<&str>,
    sorter: Option<&Tensor>,
    out: &Tensor,
) -> Result<Tensor> {
    torch_check!(
        matches!(side, None | Some("left" | "right")),
        "torch.searchsorted(): side can only be 'left' or 'right'"
    );
    torch_check!(
        !right || side != Some("left"),
        "torch.searchsorted(): side and right can't be set to opposites"
    );
    let right = right || side == Some("right");
    torch_check!(
        b.device() == x.device() && out.device() == x.device(),
        "torch.searchsorted(): tensors must share a device"
    );
    let shape = b.sizes();
    let queries = x.sizes();
    torch_check!(
        !shape.is_empty(),
        "torch.searchsorted(): boundaries tensor should have positive dimension"
    );
    let n = b.try_size(-1)?;
    torch_check!(
        b.dim() == 1
            || (x.dim() == b.dim() && shape[..shape.len() - 1] == queries[..queries.len() - 1]),
        "torch.searchsorted(): batch dimensions must match"
    );
    let dtype = if small { ScalarType::Int } else { ScalarType::Long };
    torch_check!(
        out.dtype() == dtype && (!small || n < i32::MAX as i64),
        "torch.searchsorted(): invalid output dtype or size"
    );
    let sorted = if let Some(s) = sorter {
        torch_check!(
            s.device() == b.device() && s.sizes() == shape && s.dtype() == ScalarType::Long,
            "torch.searchsorted(): invalid sorter"
        );
        if s.numel() > 0 && !s.is_meta() {
            let (lo, hi) = ops::aminmax::call(s, None, false)?;
            torch_check!(
                ops::item::call(&lo)?.to::<i64>()? >= 0 && ops::item::call(&hi)?.to::<i64>()? < n,
                "torch.searchsorted(): sorter index out of range"
            );
        }
        ops::gather::call(b, -1, s, false)?
    } else {
        b.shallow_clone()
    };
    super::resize::resize_output(out, &queries)?;
    if x.numel() == 0 {
        return Ok(out.shallow_clone());
    }
    macro_rules! warn_layout {
        ($tensor:expr, $name:literal) => {
            if !$tensor.is_contiguous(torch2rust_c10::MemoryFormat::Contiguous) {
                torch2rust_c10::torch_warn_once!("torch.searchsorted(): {} tensor is non-contiguous, this will lower the performance due to extra data copy when converting non-contiguous tensor to contiguous, please use contiguous {} tensor if possible. This message will only appear once per program.", $name, $name);
            }
        };
    }
    warn_layout!(x, "input value");
    warn_layout!(b, "boundary");
    if let Some(s) = sorter {
        warn_layout!(s, "sorter");
    }
    let common = super::type_properties::result_type([b, x])?;
    torch_check_not_implemented!(
        !common.is_complex_type()
            && !common.is_barebones_unsigned_type()
            && common != ScalarType::Bool,
        "searchsorted not implemented for {common} on {}",
        x.device()
    );
    if n == 0 {
        return ops::zero_::call(out);
    }
    let sorted = sorted.try_to(common)?;
    let x = x.try_to(common)?;
    let mut low = ops::zeros::call(&queries, Some(ScalarType::Long), None, Some(x.device()), None)?;
    let mut high =
        ops::full::call(&queries, n.into(), Some(ScalarType::Long), None, Some(x.device()), None)?;
    let mut remaining = n;
    while remaining > 0 {
        let mid = low.try_add(&high.try_sub(&low)?.try_div_scalar_mode(2, Some("floor"))?)?;
        // Finished queries may point one past the last boundary.
        let safe = ops::clamp_max::call(&mid, (n - 1).into())?;
        let key = if b.dim() == 1 {
            let flat = ops::reshape::call(&safe, &[-1])?;
            ops::reshape::call(&ops::index_select::call(&sorted, 0, &flat)?, &queries)?
        } else {
            ops::gather::call(&sorted, -1, &safe, false)?
        };
        let before = if right { key.try_gt(&x)? } else { key.try_ge(&x)? };
        let done = low.try_eq(&high)?;
        low = ops::where_self::call(&before.try_logical_or(&done)?, &low, &mid.try_add_scalar(1)?)?;
        high = ops::where_self::call(&before, &mid, &high)?;
        remaining /= 2;
    }
    ops::copy_::call(out, &low, false)
}

pub fn scalar(
    b: &Tensor,
    x: Scalar,
    small: bool,
    right: bool,
    side: Option<&str>,
    sorter: Option<&Tensor>,
) -> Result<Tensor> {
    searchsorted(b, &wrapped_scalar_tensor_on(x, b.device())?, small, right, side, sorter)
}
pub fn scalar_out(
    b: &Tensor,
    x: Scalar,
    small: bool,
    right: bool,
    side: Option<&str>,
    sorter: Option<&Tensor>,
    out: &Tensor,
) -> Result<Tensor> {
    searchsorted_out(b, &wrapped_scalar_tensor_on(x, b.device())?, small, right, side, sorter, out)
}
pub fn bucketize(x: &Tensor, b: &Tensor, small: bool, right: bool) -> Result<Tensor> {
    torch_check!(b.dim() == 1, "boundaries tensor must be 1 dimension");
    searchsorted(b, x, small, right, None, None)
}
pub fn bucketize_out(
    x: &Tensor,
    b: &Tensor,
    small: bool,
    right: bool,
    out: &Tensor,
) -> Result<Tensor> {
    torch_check!(b.dim() == 1, "boundaries tensor must be 1 dimension");
    searchsorted_out(b, x, small, right, None, None, out)
}
pub fn bucketize_scalar(x: Scalar, b: &Tensor, small: bool, right: bool) -> Result<Tensor> {
    bucketize(&wrapped_scalar_tensor_on(x, b.device())?, b, small, right)
}
