// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/ScaledBlas.cpp (missing: _scaled_mm, _choose_scaled_mm_params, _scaled_mm_v2)
//   ported  aten/src/ATen/native/GroupedMMUtils.h

//! Products of groups of rows or columns, each with a matrix of its own.

use crate::{Tensor, ops};
use torch2rust_c10::{DeviceType, Result, ScalarType, torch_check};

fn check_matrix(name: &str, matrix: &Tensor) -> Result<()> {
    torch_check!(
        matches!(matrix.dtype(), ScalarType::BFloat16 | ScalarType::Float | ScalarType::Half),
        "Expected {name} to be Float32, BFloat16 or Float16 matrix, got {}",
        matrix.dtype()
    );
    torch_check!(matches!(matrix.dim(), 2 | 3), "{name} has to be 2 or 3d");
    Ok(())
}

/// The number of elements in 16 bytes, on which the rows of the matrices must begin.
fn alignment(matrix: &Tensor) -> i64 {
    16 / matrix.itemsize() as i64
}

/// The rows or the columns of each matrix must be adjacent and aligned.
fn check_strides(matrix: &Tensor) -> Result<()> {
    let (rows, columns) = (matrix.try_size(-2)?, matrix.try_size(-1)?);
    let (row, column) = (matrix.try_stride(-2)?, matrix.try_stride(-1)?);
    let is_transposed = row == 1 && column >= rows.max(1);
    let is_plain = column == 1 && row >= columns.max(1);
    torch_check!(
        is_transposed || is_plain,
        "Invalid strides/sizes, got {:?} for strides and {:?} for sizes",
        matrix.strides(),
        matrix.sizes()
    );
    torch_check!(
        if is_transposed { column } else { row } % alignment(matrix) == 0,
        "strides should be multiple of 16 bytes"
    );
    Ok(())
}

/// The ends of the groups in `offs` divide the rows of a matrix `mat_a`, the columns of a matrix `mat_b`,
/// or the inner dimension if both are matrices. The other argument has a matrix for each group.
pub fn _grouped_mm(
    mat_a: &Tensor,
    mat_b: &Tensor,
    offs: Option<&Tensor>,
    bias: Option<&Tensor>,
    out_dtype: Option<ScalarType>,
) -> Result<Tensor> {
    check_matrix("mat_a", mat_a)?;
    check_matrix("mat_b", mat_b)?;
    let (a_is_matrix, b_is_matrix) = (mat_a.dim() == 2, mat_b.dim() == 2);
    if !a_is_matrix || !b_is_matrix {
        torch_check!(
            mat_a.try_size(-1)? == mat_b.try_size(-2)?,
            "contraction dimension of mat_a and mat_b must match"
        );
    }
    check_strides(mat_a)?;
    check_strides(mat_b)?;
    torch_check!(
        offs.is_some() == (a_is_matrix || b_is_matrix),
        "Have to provide offsets if there is a 2d matrix, or no offset if both matrices are 3d"
    );
    torch_check!(bias.is_none(), "Bias not supported yet");
    let (rows, columns) = (mat_a.try_size(-2)?, mat_b.try_size(-1)?);
    let alignment = alignment(mat_a);
    let padded = (columns + alignment - 1) / alignment * alignment;
    let new_output = |groups: Option<i64>| {
        torch_check!(
            out_dtype.is_none_or(|dtype| dtype == mat_a.dtype()),
            "Grouped gemm output dtype must match `mat_a` dtype"
        );
        let (sizes, strides) = ([groups.unwrap_or(1), rows, columns], [rows * padded, padded, 1]);
        let first = usize::from(groups.is_none());
        let (dtype, device) = (Some(mat_a.dtype()), Some(mat_a.device()));
        let out = ops::empty_strided::call(
            &sizes[first..],
            &strides[first..],
            dtype,
            None,
            device,
            None,
        )?;
        ops::zero_::call(&out)
    };
    let Some(offs) = offs else {
        let groups = mat_a.try_size(0)?;
        torch_check!(groups == mat_b.try_size(0)?, "batched dimension has to match");
        return ops::bmm_out::call(mat_a, mat_b, &new_output(Some(groups))?);
    };
    torch_check!(offs.dim() == 1, "offs has to be 1D");
    torch_check!(offs.dtype() == ScalarType::Int, "Offsets have to be int32");
    let groups = offs.try_size(0)?;
    let out = if a_is_matrix && b_is_matrix {
        new_output(Some(groups))?
    } else {
        let batch = if a_is_matrix { mat_b } else { mat_a };
        torch_check!(groups == batch.try_size(0)?, "matrix batch sizes have to match");
        new_output(None)?
    };
    let cpu = DeviceType::CPU.into();
    let ends = ops::to_device::call(offs, cpu, ScalarType::Int, false, false, None)?;
    let mut start = 0;
    for (group, end) in ends.try_to_vec::<i32>()?.into_iter().enumerate() {
        let (group, end) = (group as i64, i64::from(end));
        let part = |t: &Tensor, dim: i64| ops::slice::call(t, dim, Some(start), Some(end), 1);
        let (a, b, out) = match (a_is_matrix, b_is_matrix) {
            (true, false) => (part(mat_a, 0)?, mat_b.try_select(0, group)?, part(&out, 0)?),
            (false, true) => (mat_a.try_select(0, group)?, part(mat_b, 1)?, part(&out, 1)?),
            _ => (part(mat_a, 1)?, part(mat_b, 0)?, out.try_select(0, group)?),
        };
        ops::mm_out::call(&a, &b, &out)?;
        start = end;
    }
    Ok(out)
}
