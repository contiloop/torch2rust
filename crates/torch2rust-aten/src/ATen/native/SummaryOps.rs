// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced aten/src/ATen/native/SummaryOps.cpp
//   replaced aten/src/ATen/native/cuda/SummaryOps.cu
//   replaced aten/src/ATen/native/mps/operations/SummaryOps.mm

use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check, torch_check_not_implemented};

pub fn bincount(x: &Tensor, weights: Option<&Tensor>, minlength: i64) -> Result<Tensor> {
    torch_check_not_implemented!(
        x.dtype().is_integral_type(false) && !x.dtype().is_barebones_unsigned_type(),
        "bincount not implemented for {} on {}",
        x.dtype(),
        x.device()
    );
    torch_check!(minlength >= 0, "minlength should be >= 0");
    let zeros = |n, dtype| ops::zeros::call(&[n], Some(dtype), None, Some(x.device()), None);
    if x.dim() == 1 && x.numel() == 0 {
        return zeros(minlength, ScalarType::Long);
    }
    torch_check!(x.dim() == 1, "bincount only supports 1-d non-negative integral inputs.");
    let (lo, hi) = ops::aminmax::call(x, None, false)?;
    torch_check!(
        ops::item::call(&lo)?.to::<i64>()? >= 0,
        "bincount only supports 1-d non-negative integral inputs."
    );
    let max = ops::item::call(&hi)?.to::<i64>()?;
    torch_check!(max < i64::MAX, "maximum value of input overflowed");
    let values = if let Some(w) = weights {
        torch_check!(
            w.dim() == 1 && w.numel() == x.numel(),
            "weights should be 1-d and have the same length as input"
        );
        torch_check!(w.device() == x.device(), "weights must have the same device as input");
        w.try_to(if x.device().is_mps() {
            match w.dtype() {
                ScalarType::Float | ScalarType::Half => w.dtype(),
                // The original cuts these to whole numbers on `mps`, and on no other device.
                ScalarType::BFloat16 => ScalarType::Float,
                _ => ScalarType::Int,
            }
        } else if w.dtype() == ScalarType::Float {
            ScalarType::Float
        } else {
            ScalarType::Double
        })?
    } else {
        ops::ones::call(&x.sizes(), Some(ScalarType::Long), None, Some(x.device()), None)?
    };
    let result = zeros(minlength.max(max + 1), values.dtype())?;
    ops::scatter_add_::call(&result, 0, &x.try_to(ScalarType::Long)?, &values)
}
