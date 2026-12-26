// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/Itertools.cpp

use crate::{Tensor, ops};
use torch2rust_c10::{Result, ScalarType, torch_check};

pub fn cartesian_prod(xs: &[Tensor]) -> Result<Tensor> {
    for x in xs {
        torch_check!(x.dim() == 1, "Expect a 1D vector, but got shape {:?}", x.sizes());
    }
    if xs.len() == 1 {
        return Ok(xs[0].shallow_clone());
    }
    let grids = ops::meshgrid_indexing::call(xs, "ij")?;
    let columns = grids.iter().map(|x| ops::flatten::call(x, 0, -1)).collect::<Result<Vec<_>>>()?;
    ops::stack::call(&columns, 1)
}

pub fn combinations(x: &Tensor, r: i64, replacement: bool) -> Result<Tensor> {
    torch_check!(x.dim() == 1, "Expect a 1D vector, but got shape {:?}", x.sizes());
    torch_check!(
        (0..=64).contains(&r),
        "Expect a non-negative number of dimensions up to 64, but got {r}"
    );
    if r == 0 {
        return ops::new_empty::call(x, &[0], None, None, None, None);
    }
    let grids = |x: &Tensor| {
        ops::meshgrid_indexing::call(&(0..r).map(|_| x.shallow_clone()).collect::<Vec<_>>(), "ij")
    };
    let index =
        ops::arange::call(x.numel().into(), Some(ScalarType::Long), None, Some(x.device()), None)?;
    let indices = grids(&index)?;
    let mut mask =
        ops::ones::call(&indices[0].sizes(), Some(ScalarType::Bool), None, Some(x.device()), None)?;
    for pair in indices.windows(2) {
        let ordered = if replacement {
            ops::le::call(&pair[0], &pair[1])?
        } else {
            ops::lt::call(&pair[0], &pair[1])?
        };
        mask = ops::logical_and::call(&mask, &ordered)?;
    }
    let columns =
        grids(x)?.iter().map(|t| ops::masked_select::call(t, &mask)).collect::<Result<Vec<_>>>()?;
    ops::stack::call(&columns, 1)
}
