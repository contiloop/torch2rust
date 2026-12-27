// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/FunctionOfAMatrixUtils.cpp
//   merged aten/src/ATen/native/FunctionOfAMatrixUtils.h

//! Sums of tensors with factors, for the polynomials of matrices.

use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, Scalar, torch_check};

/// For coefficients of the shape `[m, n]` and an input `[n, ...]`, the result is `[m, ...]` with
/// `result[i] = sum of coefficients[i, j] * input[j]`. The coefficients of complex tensors are real.
pub fn _compute_linear_combination(input: &Tensor, coefficients: &Tensor) -> Result<Tensor> {
    torch_check!(input.dim() > 0 && input.numel() > 0, "Empty tensor not supported");
    let mut sizes = input.sizes();
    sizes[0] = coefficients.try_size(0)?;
    let output = ops::zeros::call(&sizes, Some(input.dtype()), None, Some(input.device()), None)?;
    _compute_linear_combination_out(input, coefficients, &output)
}

/// Adds the sums to `output`.
pub fn _compute_linear_combination_out(
    input: &Tensor,
    coefficients: &Tensor,
    output: &Tensor,
) -> Result<Tensor> {
    torch_check!(coefficients.dim() == 2, "the coefficients must be a matrix");
    let (rows, terms) = (coefficients.try_size(0)?, coefficients.try_size(1)?);
    let sizes = input.sizes();
    let lines: i64 = sizes[1..].iter().product();
    let flat = ops::narrow::call(input, 0, 0, terms)?;
    let flat = ops::reshape::call(&flat, &[terms, lines])?;
    let sums = if input.is_complex() {
        // Real factors leave the two components of a number apart.
        let parts = ops::contiguous::call(&flat, MemoryFormat::Contiguous)?;
        let parts = ops::reshape::call(&ops::view_as_real::call(&parts)?, &[terms, 2 * lines])?;
        let sums = ops::mm::call(coefficients, &parts)?;
        ops::view_as_complex::call(&ops::reshape::call(&sums, &[rows, lines, 2])?)?
    } else {
        ops::mm::call(
            &ops::to_dtype::call(coefficients, input.dtype(), false, false, None)?,
            &flat,
        )?
    };
    ops::add_::call(output, &ops::reshape::call(&sums, &output.sizes())?, Scalar::Long(1))
}
