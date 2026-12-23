// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/WrapDimMinimal.h (missing: maybe_wrap_dim for SymInt)
//   partial c10/core/WrapDimMinimal.cpp (missing: maybe_wrap_dim_slow for SymInt)

//! Negative dimensions, which count from the last one.

use crate::{Result, torch_check_index};

/// Turns `dim` into a number between 0 and `dim_post_expr`, the number of dimensions. With
/// `wrap_scalar`, a tensor without dimensions counts as one with a single dimension.
#[inline]
pub fn maybe_wrap_dim(dim: i64, dim_post_expr: i64, wrap_scalar: bool) -> Result<i64> {
    if -dim_post_expr <= dim && dim < dim_post_expr {
        return Ok(if dim < 0 { dim + dim_post_expr } else { dim });
    }
    maybe_wrap_dim_slow(dim, dim_post_expr, wrap_scalar)
}

#[cold]
fn maybe_wrap_dim_slow(dim: i64, dim_post_expr: i64, wrap_scalar: bool) -> Result<i64> {
    torch_check_index!(dim_post_expr >= 0, "Rank cannot be negative but got {dim_post_expr}");
    if dim_post_expr == 0 {
        torch_check_index!(
            wrap_scalar,
            "Dimension specified as {dim} but tensor has no dimensions"
        );
        return maybe_wrap_dim(dim, 1, false);
    }
    torch_check_index!(
        false,
        "Dimension out of range (expected to be in range of [{}, {}], but got {dim})",
        -dim_post_expr,
        dim_post_expr - 1
    );
    Ok(dim)
}
