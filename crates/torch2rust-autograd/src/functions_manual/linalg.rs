// SPDX-License-Identifier: BSD-3-Clause

// ---------------------------------------------------------------------------------------------------
// Products of matrices

/// Strides are only of interest if there will be a gradient.
pub fn strides_or_error(input: &Tensor, _input_name: &str) -> Result<DimVector> {
    Ok(if input.requires_grad() { input.strides() } else { DimVector::new() })
}

/// Whether the columns of a matrix lie one after the other in memory. Its gradient then gets the same
/// layout.
fn is_column_major(sizes: &[i64], strides: &[i64], layout: Layout) -> bool {
    layout == Layout::Strided && strides[0] == 1 && strides[1] == sizes[0]
}

pub fn mm_mat1_backward(
    grad: &Tensor,
    mat2: &Tensor,
    mat1_sizes: &[i64],
    mat1_strides: &[i64],
    mat1_layout: Layout,
    alpha: Scalar,
) -> Result<Tensor> {
    let mat2 = conj(mat2)?;
    let product = if is_column_major(mat1_sizes, mat1_strides, mat1_layout) {
        ops::t::call(&ops::mm::call(&mat2, &ops::t::call(grad)?)?)?
    } else {
        ops::mm::call(grad, &ops::t::call(&mat2)?)?
    };
    maybe_multiply(&product, alpha.conj())
}

pub fn mm_mat2_backward(
    grad: &Tensor,
    mat1: &Tensor,
    sizes: &[i64],
    strides: &[i64],
    layout: Layout,
    alpha: Scalar,
) -> Result<Tensor> {
    let mat1 = conj(mat1)?;
    let product = if is_column_major(sizes, strides, layout) {
        ops::t::call(&ops::mm::call(&ops::t::call(grad)?, &mat1)?)?
    } else {
        ops::mm::call(&ops::t::call(&mat1)?, grad)?
    };
    maybe_multiply(&product, alpha.conj())
}
