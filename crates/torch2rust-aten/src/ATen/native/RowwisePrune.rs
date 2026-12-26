// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/RowwisePrune.cpp
// Copyright 2004-present Facebook. All Rights Reserved.

use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check, torch_check_not_implemented};

pub fn rowwise_prune(
    weight: &Tensor,
    mask: &Tensor,
    dtype: ScalarType,
) -> Result<(Tensor, Tensor)> {
    torch_check!(weight.dim() == 2, "'weights' should have 2 dimensions.");
    torch_check!(
        mask.numel() == weight.size(0),
        "Number of elements in 'mask' should be equivalent to the number of rows in 'weights'."
    );
    torch_check!(
        matches!(dtype, ScalarType::Int | ScalarType::Long),
        "compressed_indices_dtype should be either int(int32) or long(int64)."
    );
    torch_check!(mask.dtype() == ScalarType::Bool, "expected scalar type Bool");
    torch_check!(weight.device() == mask.device(), "weights and mask must be on the same device");
    torch_check_not_implemented!(
        !weight.dtype().is_barebones_unsigned_type()
            && !weight.is_complex()
            && weight.dtype() != ScalarType::Bool,
        "rowwise_prune_helper for {}",
        weight.dtype()
    );
    let mask = mask.try_reshape([-1])?;
    let indices = mask.try_nonzero()?.try_reshape([-1])?;
    let rows = weight.try_detach()?.try_index_select(0, &indices)?;
    let ranks =
        ops::arange::call(indices.numel().into(), Some(dtype), None, Some(weight.device()), None)?;
    let mapping = ops::full::call(
        &[mask.numel()],
        (-1).into(),
        Some(dtype),
        None,
        Some(weight.device()),
        None,
    )?;
    ops::scatter_::call(&mapping, 0, &indices, &ranks)?;
    Ok((rows, mapping))
}
