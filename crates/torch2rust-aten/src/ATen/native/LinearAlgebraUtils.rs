// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/LinearAlgebraUtils.h
//   ported  aten/src/ATen/native/TransposeType.h

//! What the operators for matrices have in common: layouts, broadcasting of batches and checks.

use crate::empty_tensor::empty_strided_with_options;
use crate::expand_utils::{expand_size, infer_size};
use crate::native::resize::{resize_impl, resize_output};
use crate::{Tensor, ops};
use torch2rust_c10::strides::contiguous_strides;
use torch2rust_c10::{
    DimVector, MemoryFormat, Result, Scalar, ScalarType, TensorOptions, can_cast, torch_check,
    torch_error,
};

/// Whether a matrix is used as it is, transposed, or transposed and conjugated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransposeType {
    NoTranspose,
    Transpose,
    /// The same as `Transpose` for real numbers.
    ConjTranspose,
}

pub fn is_contiguous(tensor: &Tensor) -> bool {
    tensor.is_contiguous(MemoryFormat::Contiguous)
}

/// Row-major strides for a batch, with column-major matrices if `f_contig`.
pub fn batched_matrix_contiguous_strides(sizes: &[i64], f_contig: bool) -> Result<DimVector> {
    let mut strides = contiguous_strides(sizes)?;
    if let (true, [.., rows, _]) = (f_contig, sizes) {
        let dim = strides.len();
        strides[dim - 1] = (*rows).max(1);
        strides[dim - 2] = 1;
    }
    Ok(strides)
}

pub fn empty_column_major(sizes: &[i64], options: TensorOptions) -> Result<Tensor> {
    empty_strided_with_options(sizes, &batched_matrix_contiguous_strides(sizes, true)?, options)
}

/// `t.mT()`: exchanges the last two dimensions.
pub fn mt(tensor: &Tensor) -> Result<Tensor> {
    ops::transpose::call(tensor, -2, -1)
}

/// `t.mH()`: exchanges the last two dimensions and conjugates.
pub fn mh(tensor: &Tensor) -> Result<Tensor> {
    conj(&mt(tensor)?)
}

pub fn conj(tensor: &Tensor) -> Result<Tensor> {
    if tensor.is_complex() { ops::_conj::call(tensor) } else { Ok(tensor.shallow_clone()) }
}

/// A copy in which each matrix is stored by columns, one after the other.
pub fn clone_batched_column_major(src: &Tensor) -> Result<Tensor> {
    mt(&ops::clone::call(&mt(src)?, Some(MemoryFormat::Contiguous))?)
}

pub fn batch_count(matrices: &Tensor) -> i64 {
    let sizes = matrices.sizes();
    sizes[..sizes.len().saturating_sub(2)].iter().product()
}

pub fn check_is_matrix(a: &Tensor, f_name: &str, arg_name: &str) -> Result<()> {
    torch_check!(
        a.dim() >= 2,
        "{f_name}: The input tensor {arg_name} must have at least 2 dimensions."
    );
    Ok(())
}

pub fn square_check_inputs(a: &Tensor, f_name: &str) -> Result<()> {
    check_is_matrix(a, f_name, "A")?;
    let (rows, columns) = (a.try_size(-2)?, a.try_size(-1)?);
    torch_check!(
        rows == columns,
        "{f_name}: A must be batches of square matrices, but they are {rows} by {columns} matrices"
    );
    Ok(())
}

pub fn check_inputs_solver(a: &Tensor, b: &Tensor, left: bool, f_name: &str) -> Result<()> {
    square_check_inputs(a, f_name)?;
    check_is_matrix(b, f_name, "B")?;
    let (n, rows, columns) = (a.try_size(-1)?, b.try_size(-2)?, b.try_size(-1)?);
    torch_check!(
        n == if left { rows } else { columns },
        "{f_name}: Incompatible shapes of A and B for the equation {} ({n}x{n} and {rows}x{columns})",
        if left { "AX = B" } else { "XA = B" }
    );
    Ok(())
}

pub fn is_row_or_column_contiguous(t: &Tensor) -> Result<bool> {
    Ok(is_contiguous(t) || is_contiguous(&mt(t)?))
}

pub fn get_epsilon(dtype: ScalarType) -> Result<f64> {
    match dtype {
        ScalarType::Float => Ok(f64::from(f32::EPSILON)),
        ScalarType::Double => Ok(f64::EPSILON),
        _ => Err(torch_error!(
            Runtime,
            "This function doesn't handle types other than float and double"
        )),
    }
}

pub fn linear_solve_check_inputs(b: &Tensor, a: &Tensor, name: &str) -> Result<()> {
    torch_check!(
        b.device() == a.device(),
        "Expected b and A to be on the same device, but found b on {} and A on {} instead.",
        b.device(),
        a.device()
    );
    torch_check!(
        b.dtype() == a.dtype(),
        "Expected b and A to have the same dtype, but found b of type {} and A of type {} instead.",
        b.dtype(),
        a.dtype()
    );
    let (m, n) = (a.try_size(-2)?, a.try_size(-1)?);
    torch_check!(m == n, "A must be batches of square matrices, but they are {m} by {n} matrices");
    let (rows, columns) = (b.try_size(-2)?, b.try_size(-1)?);
    torch_check!(
        n == rows,
        "Incompatible matrix sizes for {name}: each A matrix is {n} by {n} but each b matrix is \
         {rows} by {columns}"
    );
    Ok(())
}

pub fn check_floating_or_complex(t: &Tensor, f_name: &str) -> Result<()> {
    let dtype = t.dtype();
    torch_check!(
        dtype.is_floating_type() || dtype.is_complex_type(),
        "{f_name}: Expected a floating point or complex tensor as input. Got {dtype}"
    );
    Ok(())
}

/// Like [`check_floating_or_complex`], for operators that also refuse the reduced types.
pub fn check_full_precision(t: &Tensor, f_name: &str) -> Result<()> {
    check_floating_or_complex(t, f_name)?;
    let dtype = t.dtype();
    torch_check!(
        is_lapack_type(dtype),
        "{f_name}: Low precision dtypes not supported. Got {dtype}"
    );
    Ok(())
}

/// `float32`, `float64` and the complex types made of them.
pub fn is_lapack_type(dtype: ScalarType) -> bool {
    matches!(
        dtype,
        ScalarType::Float
            | ScalarType::Double
            | ScalarType::ComplexFloat
            | ScalarType::ComplexDouble
    )
}

/// The sizes of both tensors after their batch dimensions are broadcast.
pub fn linalg_broadcast_batch_sizes(a: &Tensor, b: &Tensor) -> Result<(DimVector, DimVector)> {
    let (sizes1, sizes2) = (a.sizes(), b.sizes());
    let (batch1, matrix1) = sizes1.split_at(sizes1.len() - 2);
    let (batch2, matrix2) = sizes2.split_at(sizes2.len() - 2);
    let batch = infer_size(batch1, batch2)?;
    let with = |matrix: &[i64]| batch.iter().chain(matrix).copied().collect();
    Ok((with(matrix1), with(matrix2)))
}

pub fn linalg_broadcast_batch_dims(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor)> {
    let (sizes1, sizes2) = linalg_broadcast_batch_sizes(a, b)?;
    Ok((expand_size(a, &sizes1)?, expand_size(b, &sizes2)?))
}

/// Whether to compute Q, and whether it is the reduced one.
pub fn parse_qr_mode(mode: &str) -> Result<(bool, bool)> {
    match mode {
        "reduced" => Ok((true, true)),
        "complete" => Ok((true, false)),
        "r" => Ok((false, true)),
        _ => Err(torch_error!(
            Runtime,
            "qr received unrecognized mode '{mode}' but expected one of 'reduced' (default), 'r', or \
             'complete'"
        )),
    }
}

/// The permutation that moves two dimensions to the end.
pub fn create_dim_backshift_permutation(dim0: i64, dim1: i64, ndim: i64) -> Result<DimVector> {
    let is_valid = |dim: i64| (0..ndim).contains(&dim);
    torch_check!(
        dim0 != dim1 && is_valid(dim0) && is_valid(dim1),
        "duplicate or invalid dimensions"
    );
    Ok((0..ndim).filter(|dim| *dim != dim0 && *dim != dim1).chain([dim0, dim1]).collect())
}

pub fn create_reverse_permutation(permutation: &[i64]) -> DimVector {
    let mut reverse = DimVector::from_elem(0, permutation.len());
    for (i, dim) in permutation.iter().enumerate() {
        reverse[*dim as usize] = i as i64;
    }
    reverse
}

/// Whether the text means the upper triangle.
pub fn check_uplo(uplo: &str) -> Result<bool> {
    match uplo {
        "U" | "u" => Ok(true),
        "L" | "l" => Ok(false),
        _ => Err(torch_error!(Runtime, "Expected UPLO argument to be 'L' or 'U', but got {uplo}")),
    }
}

pub fn check_same_device(f_name: &str, result: &Tensor, input: &Tensor, name: &str) -> Result<()> {
    torch_check!(
        result.device() == input.device(),
        "{f_name}: Expected {name} and input tensors to be on the same device, but got {name} on {} \
         and input on {}",
        result.device(),
        input.device()
    );
    Ok(())
}

pub fn check_linalg_compatible_dtype(
    f_name: &str,
    out: ScalarType,
    result: ScalarType,
    name: &str,
) -> Result<()> {
    torch_check!(
        can_cast(result, out),
        "{f_name}: Expected {name} to be safely castable from {result} dtype, but got {name} with \
         dtype {out}"
    );
    Ok(())
}

/// Both checks for an `out` argument that gets a result of the type of the input.
pub fn check_output(f_name: &str, out: &Tensor, input: &Tensor) -> Result<()> {
    check_same_device(f_name, out, input, "result")?;
    check_linalg_compatible_dtype(f_name, out.dtype(), input.dtype(), "result")
}

pub fn check_not_complex_tolerance(tol: &Tensor, f_name: &str, name: &str) -> Result<()> {
    torch_check!(
        !tol.is_complex(),
        "{f_name}: {name} tensor of complex type is not supported. Got {}",
        tol.dtype()
    );
    Ok(())
}

/// Whether the right-hand side of a system of equations is a vector or a batch of vectors, as in NumPy.
pub fn linalg_solve_is_vector_rhs(a: &Tensor, b: &Tensor) -> bool {
    let sizes = a.sizes();
    b.dim() == 1 || *b.sizes() == sizes[..sizes.len() - 1]
}

/// Puts a finished result into an `out` argument. An empty one gets the layout of the result.
pub fn write_output(out: &Tensor, result: &Tensor) -> Result<()> {
    if out.numel() == 0 && out.dtype() == result.dtype() {
        // A tall least-squares solution keeps the workspace stride between columns
        // and batches. Its storage can therefore span more than numel elements.
        resize_impl(out, &result.sizes(), Some(&result.strides()))?;
    } else {
        resize_output(out, &result.sizes())?;
    }
    ops::copy_::call(out, result, false)?;
    Ok(())
}

/// Like [`write_output`], for operators that always compute a new tensor and copy it.
pub fn copy_output(out: &Tensor, result: &Tensor) -> Result<Tensor> {
    resize_output(out, &result.sizes())?;
    ops::copy_::call(out, result, false)
}

/// The diagonals of a batch of matrices, as a view.
pub fn diagonal(matrices: &Tensor) -> Result<Tensor> {
    ops::diagonal::call(matrices, 0, -2, -1)
}

pub fn fill_with_identity(matrices: &Tensor) -> Result<()> {
    ops::zero_::call(matrices)?;
    ops::fill__scalar::call(&diagonal(matrices)?, Scalar::Double(1.0))?;
    Ok(())
}
