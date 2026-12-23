// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/InferSize.h (missing: symbolic sizes)

//! The length that `-1` stands for in `view` and `reshape`.

use torch2rust_c10::{DimVector, Result, torch_check};

/// The shape with its one `-1` replaced, so that it has `numel` elements (`infer_size_dv`).
pub fn infer_size(shape: &[i64], numel: i64) -> Result<DimVector> {
    let mut result = DimVector::from_slice(shape);
    let mut inferred = None;
    let mut newsize = 1i64;
    for (dim, length) in shape.iter().enumerate() {
        if *length == -1 {
            torch_check!(inferred.is_none(), "only one dimension can be inferred");
            inferred = Some(dim);
        } else {
            torch_check!(
                *length >= 0,
                "invalid shape dimension {length} at index {dim} of shape {shape:?}"
            );
            newsize = newsize.wrapping_mul(*length);
        }
    }
    let fits = match inferred {
        Some(_) => (newsize > 0 && numel % newsize == 0) || numel == newsize,
        None => numel == newsize,
    };
    torch_check!(fits, "shape '{shape:?}' is invalid for input of size {numel}");
    if let Some(dim) = inferred {
        torch_check!(
            newsize != 0,
            "cannot reshape tensor of 0 elements into shape {shape:?} because the unspecified \
             dimension size -1 can be any value and is ambiguous"
        );
        result[dim] = numel / newsize;
    }
    Ok(result)
}
