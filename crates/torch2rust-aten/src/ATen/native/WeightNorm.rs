// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/WeightNorm.cpp (missing: weight_norm and its backward)

use crate::{Tensor, ops};
use torch2rust_c10::{DimVector, MemoryFormat, Result};

pub fn norm_except_dim(v: &Tensor, pow: i64, dim: i64) -> Result<Tensor> {
    if dim == -1 {
        return ops::norm::call(v, pow.into());
    }
    if dim != 0 && dim != v.dim() - 1 {
        return ops::transpose::call(
            &norm_except_dim(&ops::transpose::call(v, 0, dim)?, pow, 0)?,
            0,
            dim,
        );
    }
    let n = v.try_size(dim)?;
    let mut sizes = DimVector::from_elem(1, v.dim() as usize);
    sizes[dim as usize] = n;
    let (shape, axis) = if dim == 0 { ([n, -1], 1) } else { ([-1, n], 0) };
    let matrix = ops::view::call(&ops::contiguous::call(v, MemoryFormat::Contiguous)?, &shape)?;
    ops::view::call(
        &ops::norm_scalaropt_dim::call(&matrix, Some(pow.into()), &[axis], false)?,
        &sizes,
    )
}
