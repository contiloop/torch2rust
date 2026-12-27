// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/BatchLinearAlgebra.cpp (missing: _spsolve, sparse triangular_solve)
//   merged  aten/src/ATen/native/BatchLinearAlgebra.h

//! Factorizations of matrices and what is made of them, for batches.
//!
//! The functions here check arguments, prepare the memory and look at the error codes. The algorithms
//! are functions of a backend ([`LinalgKernels`]).

use super::linear_algebra_utils::*;
use crate::expand_utils::{expand_size, infer_size};
use crate::native::reduce_ops_utils::with_dtype;
use crate::native::resize::resize_output;
use crate::variable_hooks_interface::{get_variable_hooks, has_variable_hooks};
use crate::{StructuredOutputs, Tensor, ops};
use torch2rust_c10::{
    DimVector, GradMode, MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_check_with,
    torch_warn_once,
};

/// How `linalg_lstsq` computes the solution. The names are those of LAPACK.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LstsqDriver {
    /// A QR or LQ factorization, for matrices of full rank.
    Gels,
    /// A complete orthogonal factorization with pivoting.
    Gelsy,
    /// Singular values.
    Gelsd,
    Gelss,
}

impl LstsqDriver {
    pub fn finds_rank(self) -> bool {
        self != LstsqDriver::Gels
    }

    pub fn finds_singular_values(self) -> bool {
        matches!(self, LstsqDriver::Gelsd | LstsqDriver::Gelss)
    }
}

/// The algorithms of a backend for batches of matrices. The matrices that a function changes are stored
/// by columns without gaps, unless its description says otherwise. Those that it only reads can have
/// any strides, also 0 for a batch that was broadcast. `infos` are `int32` numbers, one for each matrix,
/// with the meaning of LAPACK: 0 for success.
pub trait LinalgKernels {
    /// `A = L L^H` or `U^H U` in place, from one triangle, without writing to the other one. `info` is
    /// the order of the first leading minor that is not positive.
    fn cholesky(a: &Tensor, infos: &Tensor, upper: bool) -> Result<()>;

    /// The inverse of the matrix whose factor is `a`, in place, both triangles.
    fn cholesky_inverse(a: &Tensor, infos: &Tensor, upper: bool) -> Result<()>;

    /// `op(A) X = B` or `X op(A) = B` for a triangular `A`, in place of `b`, which has any strides that
    /// keep its elements apart.
    fn triangular_solve(
        a: &Tensor,
        b: &Tensor,
        left: bool,
        upper: bool,
        transpose: TransposeType,
        unitriangular: bool,
    ) -> Result<()>;

    /// `A = P L U` in place, with pivots that count from 1. `info` is the first zero on the diagonal.
    fn lu_factor(a: &Tensor, pivots: &Tensor, infos: &Tensor, pivot: bool) -> Result<()>;

    /// `op(A) X = B` from the result of `lu_factor`, in place of `b`.
    fn lu_solve(lu: &Tensor, pivots: &Tensor, b: &Tensor, transpose: TransposeType) -> Result<()>;

    /// Applies the exchanges of rows to a list of numbers of rows. Both are contiguous.
    fn unpack_pivots(permutation: &Tensor, pivots: &Tensor) -> Result<()>;

    /// `A = L D L^H`, or `L D L^T` if not `hermitian`, in place, from the lower triangle. A pair of equal
    /// negative pivots stands for a block of two rows in `D`.
    fn ldl_factor(a: &Tensor, pivots: &Tensor, infos: &Tensor, hermitian: bool) -> Result<()>;

    fn ldl_solve(ld: &Tensor, pivots: &Tensor, b: &Tensor, hermitian: bool) -> Result<()>;

    /// `A = Q R` in place: `R` above the vectors of the reflectors, whose factors are `tau`.
    fn geqrf(a: &Tensor, tau: &Tensor) -> Result<()>;

    /// The first columns of the product of reflectors, in place of their vectors.
    fn orgqr(a: &Tensor, tau: &Tensor) -> Result<()>;

    /// `C = op(Q) C` or `C op(Q)`, where `reflectors` and `tau` stand for `Q`.
    fn ormqr(
        reflectors: &Tensor,
        tau: &Tensor,
        c: &Tensor,
        left: bool,
        transpose: bool,
    ) -> Result<()>;

    /// Eigenvalues in ascending order of a symmetric or Hermitian matrix, from one triangle of `a`, which
    /// holds the eigenvectors afterwards.
    fn eigh(
        values: &Tensor,
        a: &Tensor,
        infos: &Tensor,
        upper: bool,
        compute_vectors: bool,
    ) -> Result<()>;

    /// Eigenvalues of any matrix. They and the eigenvectors are complex.
    fn eig(values: &Tensor, vectors: Option<&Tensor>, infos: &Tensor, a: &Tensor) -> Result<()>;

    /// `A = U S V^H` with the singular values in descending order. `u` and `vh` are `None` if nobody wants
    /// them, and `vh` may be stored by rows.
    fn svd(
        a: &Tensor,
        u: Option<&Tensor>,
        s: &Tensor,
        vh: Option<&Tensor>,
        infos: &Tensor,
        driver: Option<&str>,
    ) -> Result<()>;

    /// Minimizes `|B - A X|`. `a` is used up, and `b` has the longer length of `a` as its number of rows.
    /// The first ones get the solution and, for a matrix of full rank with more rows than columns, the
    /// squares of the others add up to the residual.
    fn lstsq(
        a: &Tensor,
        b: &Tensor,
        rank: Option<&Tensor>,
        singular_values: Option<&Tensor>,
        infos: &Tensor,
        rcond: f64,
        driver: LstsqDriver,
    ) -> Result<()>;
}

/// For tensors without memory.
pub(crate) struct NoLinalgKernels;

impl LinalgKernels for NoLinalgKernels {
    fn cholesky(_: &Tensor, _: &Tensor, _: bool) -> Result<()> {
        Ok(())
    }
    fn cholesky_inverse(_: &Tensor, _: &Tensor, _: bool) -> Result<()> {
        Ok(())
    }
    fn triangular_solve(
        _: &Tensor,
        _: &Tensor,
        _: bool,
        _: bool,
        _: TransposeType,
        _: bool,
    ) -> Result<()> {
        Ok(())
    }
    fn lu_factor(_: &Tensor, _: &Tensor, _: &Tensor, _: bool) -> Result<()> {
        Ok(())
    }
    fn lu_solve(_: &Tensor, _: &Tensor, _: &Tensor, _: TransposeType) -> Result<()> {
        Ok(())
    }
    fn unpack_pivots(_: &Tensor, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn ldl_factor(_: &Tensor, _: &Tensor, _: &Tensor, _: bool) -> Result<()> {
        Ok(())
    }
    fn ldl_solve(_: &Tensor, _: &Tensor, _: &Tensor, _: bool) -> Result<()> {
        Ok(())
    }
    fn geqrf(_: &Tensor, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn orgqr(_: &Tensor, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn ormqr(_: &Tensor, _: &Tensor, _: &Tensor, _: bool, _: bool) -> Result<()> {
        Ok(())
    }
    fn eigh(_: &Tensor, _: &Tensor, _: &Tensor, _: bool, _: bool) -> Result<()> {
        Ok(())
    }
    fn eig(_: &Tensor, _: Option<&Tensor>, _: &Tensor, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn svd(
        _: &Tensor,
        _: Option<&Tensor>,
        _: &Tensor,
        _: Option<&Tensor>,
        _: &Tensor,
        _: Option<&str>,
    ) -> Result<()> {
        Ok(())
    }
    fn lstsq(
        _: &Tensor,
        _: &Tensor,
        _: Option<&Tensor>,
        _: Option<&Tensor>,
        _: &Tensor,
        _: f64,
        _: LstsqDriver,
    ) -> Result<()> {
        Ok(())
    }
}

const INT: ScalarType = ScalarType::Int;

fn empty(sizes: &[i64], like: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    ops::empty::call(sizes, Some(dtype), None, Some(like.device()), None, None)
}

fn zeros(sizes: &[i64], like: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    ops::zeros::call(sizes, Some(dtype), None, Some(like.device()), None)
}

/// The sizes of the batch, without those of the matrices.
fn batch_sizes(a: &Tensor) -> DimVector {
    let mut sizes = a.sizes();
    sizes.truncate(sizes.len().saturating_sub(2));
    sizes
}

/// The sizes of a batch followed by others.
fn with_batch(batch: &[i64], rest: &[i64]) -> DimVector {
    batch.iter().chain(rest).copied().collect()
}

/// The type of an `out` argument that a kernel would fill directly.
fn check_dtype(out: &Tensor, dtype: ScalarType) -> Result<()> {
    torch_check!(
        out.dtype() == dtype,
        "Expected out tensor to have dtype {dtype}, but got {} instead",
        out.dtype()
    );
    Ok(())
}

// Errors

/// Turns the first error code other than 0 into an error that names the matrix.
pub fn _linalg_check_errors(infos: &Tensor, api_name: &str, is_matrix: bool) -> Result<()> {
    if infos.is_meta() || !ops::any::call(infos)?.try_item()?.to::<bool>()? {
        return Ok(());
    }
    let codes = ops::to_device::call(
        infos,
        torch2rust_c10::DeviceType::CPU.into(),
        INT,
        false,
        false,
        None,
    )?;
    let codes = codes.try_to_vec::<i32>()?;
    let index = codes.iter().position(|code| *code != 0).unwrap_or(0);
    let info = codes[index];
    let place = if is_matrix { String::new() } else { format!(": (Batch element {index})") };
    let has = |part: &str| api_name.contains(part);
    let reason = if info < 0 {
        if !(has("svd") && info == -4) {
            torch_check!(
                false,
                "{api_name}{place}: Argument {} has illegal value. Most certainly there is a bug in \
                 the implementation calling the backend library.",
                -info
            );
        }
        "The algorithm failed to converge because the input matrix contained non-finite values."
            .to_owned()
    } else if has("inv") {
        format!(
            "The diagonal element {info} is zero, the inversion could not be completed because the \
             input matrix is singular."
        )
    } else if has("solve") {
        "The solver failed because the input matrix is singular.".to_owned()
    } else if has("cholesky") {
        format!(
            "The factorization could not be completed because the input is not positive-definite \
             (the leading minor of order {info} is not positive-definite)."
        )
    } else if has("svd") {
        format!(
            "The algorithm failed to converge because the input matrix is ill-conditioned or has too \
             many repeated singular values (error code: {info})."
        )
    } else if has("eig") || has("syevd") {
        format!(
            "The algorithm failed to converge because the input matrix is ill-conditioned or has too \
             many repeated eigenvalues (error code: {info})."
        )
    } else if has("lstsq") {
        format!(
            "The least squares solution could not be computed because the input matrix does not have \
             full rank (error code: {info})."
        )
    } else if has("lu_factor") {
        torch_check!(
            false,
            "{api_name}{place}: U[{info},{info}] is zero and using it on lu_solve would result in a \
             division by zero. If you still want to perform the factorization, consider calling \
             linalg.lu(A, pivot) or linalg.lu_factor_ex(A, pivot)"
        );
        String::new()
    } else {
        torch_check!(false, "{api_name}: Unknown error code: {info}.");
        String::new()
    };
    torch_check_with!(LinAlg, false, "{api_name}{place}: {reason}");
    Ok(())
}

fn check_errors(infos: &Tensor, api_name: &str, a: &Tensor) -> Result<()> {
    ops::_linalg_check_errors::call(infos, api_name, a.dim() == 2)
}

// Inverse

pub fn linalg_inv_ex_shape(outputs: &mut StructuredOutputs, a: &Tensor, _: bool) -> Result<()> {
    square_check_inputs(a, "linalg.inv")?;
    check_full_precision(a, "linalg.inv")?;
    let sizes = a.sizes();
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(0, &sizes, &strides, a.options())?;
    outputs.set_output_contiguous(1, &batch_sizes(a), with_dtype(a, INT))
}

pub fn linalg_inv_ex_out(a: &Tensor, check: bool, result: &Tensor, info: &Tensor) -> Result<()> {
    // `result` is also the right-hand side, so `a` must not share its memory.
    let copy = result.is_alias_of(a).then(|| clone_batched_column_major(a)).transpose()?;
    fill_with_identity(result)?;
    ops::linalg_solve_ex_out::call(copy.as_ref().unwrap_or(a), result, true, false, result, info)?;
    if check { check_errors(info, "linalg.inv_ex", a) } else { Ok(()) }
}

pub fn linalg_inv(a: &Tensor) -> Result<Tensor> {
    let (result, info) = ops::linalg_inv_ex::call(a, false)?;
    check_errors(&info, "linalg.inv", a)?;
    Ok(result)
}

pub fn linalg_inv_out(a: &Tensor, result: &Tensor) -> Result<Tensor> {
    let info = empty(&[0], a, INT)?;
    ops::linalg_inv_ex_inverse::call(a, false, result, &info)?;
    check_errors(&info, "linalg.inv", a)?;
    Ok(result.shallow_clone())
}

pub fn inverse(a: &Tensor) -> Result<Tensor> {
    ops::linalg_inv::call(a)
}

pub fn inverse_out(a: &Tensor, result: &Tensor) -> Result<Tensor> {
    ops::linalg_inv_out::call(a, result)
}

// Cholesky

pub fn _cholesky_solve_helper<K: LinalgKernels>(
    b: &Tensor,
    a: &Tensor,
    upper: bool,
) -> Result<Tensor> {
    let result = clone_batched_column_major(b)?;
    if result.numel() == 0 {
        return Ok(result);
    }
    let (first, second) = if upper {
        (TransposeType::ConjTranspose, TransposeType::NoTranspose)
    } else {
        (TransposeType::NoTranspose, TransposeType::ConjTranspose)
    };
    K::triangular_solve(a, &result, true, upper, first, false)?;
    K::triangular_solve(a, &result, true, upper, second, false)?;
    Ok(result)
}

pub fn cholesky_solve(b: &Tensor, a: &Tensor, upper: bool) -> Result<Tensor> {
    for (tensor, name) in [(b, "b"), (a, "u")] {
        torch_check!(
            tensor.dim() >= 2,
            "{name} should have at least 2 dimensions, but has {} dimensions instead",
            tensor.dim()
        );
    }
    linear_solve_check_inputs(b, a, "cholesky_solve")?;
    let (b, a) = linalg_broadcast_batch_dims(b, a)?;
    ops::_cholesky_solve_helper::call(&b, &a, upper)
}

pub fn cholesky_solve_out(b: &Tensor, a: &Tensor, upper: bool, out: &Tensor) -> Result<Tensor> {
    check_output("cholesky_solve", out, b)?;
    copy_output(out, &ops::cholesky_solve::call(b, a, upper)?)
}

fn warn_cholesky() {
    torch_warn_once!(
        "torch.cholesky is deprecated in favor of torch.linalg.cholesky and will be removed in a \
         future PyTorch release.\nL = torch.cholesky(A)\nshould be replaced with\n\
         L = torch.linalg.cholesky(A)\nand\nU = torch.cholesky(A, upper=True)\nshould be replaced \
         with\nU = torch.linalg.cholesky(A).mH\nThis transform will produce equivalent results for \
         all valid (symmetric positive definite) inputs."
    );
}

pub fn cholesky<K: LinalgKernels>(a: &Tensor, upper: bool) -> Result<Tensor> {
    warn_cholesky();
    if a.numel() == 0 {
        return ops::empty_like::call(a, None, None, None, None, Some(MemoryFormat::Contiguous));
    }
    square_check_inputs(a, "cholesky")?;
    let result = clone_batched_column_major(a)?;
    let info = zeros(&batch_sizes(a), a, INT)?;
    K::cholesky(&result, &info, upper)?;
    check_errors(&info, "cholesky", a)?;
    if upper { ops::triu_::call(&result, 0) } else { ops::tril_::call(&result, 0) }
}

pub fn cholesky_out(a: &Tensor, upper: bool, out: &Tensor) -> Result<Tensor> {
    warn_cholesky();
    check_output("cholesky", out, a)?;
    copy_output(out, &ops::cholesky::call(a, upper)?)
}

pub fn linalg_cholesky_ex_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    _upper: bool,
    _check: bool,
) -> Result<()> {
    square_check_inputs(a, "linalg.cholesky")?;
    check_floating_or_complex(a, "linalg.cholesky")?;
    let sizes = a.sizes();
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(0, &sizes, &strides, a.options())?;
    outputs.set_output_contiguous(1, &batch_sizes(a), with_dtype(a, INT))
}

pub fn linalg_cholesky_ex_out<K: LinalgKernels>(
    a: &Tensor,
    upper: bool,
    check: bool,
    l: &Tensor,
    info: &Tensor,
) -> Result<()> {
    if l.numel() == 0 {
        ops::zero_::call(info)?;
        return Ok(());
    }
    if upper {
        ops::triu_out::call(a, 0, l)?;
    } else {
        ops::tril_out::call(a, 0, l)?;
    }
    K::cholesky(l, info, upper)?;
    if check { check_errors(info, "linalg.cholesky_ex", a) } else { Ok(()) }
}

pub fn linalg_cholesky(a: &Tensor, upper: bool) -> Result<Tensor> {
    let (l, info) = ops::linalg_cholesky_ex::call(a, upper, false)?;
    check_errors(&info, "linalg.cholesky", a)?;
    Ok(l)
}

pub fn linalg_cholesky_out(a: &Tensor, upper: bool, l: &Tensor) -> Result<Tensor> {
    let info = empty(&[0], a, INT)?;
    ops::linalg_cholesky_ex_l::call(a, upper, false, l, &info)?;
    check_errors(&info, "linalg.cholesky", a)?;
    Ok(l.shallow_clone())
}

pub fn cholesky_inverse<K: LinalgKernels>(a: &Tensor, upper: bool) -> Result<Tensor> {
    square_check_inputs(a, "cholesky_inverse")?;
    let result = empty_column_major(&a.sizes(), a.options())?;
    ops::copy_::call(&result, a, false)?;
    if a.numel() == 0 {
        return Ok(result);
    }
    let infos = zeros(&batch_sizes(a), a, INT)?;
    K::cholesky_inverse(&result, &infos, upper)?;
    check_errors(&infos, "cholesky_inverse", a)?;
    Ok(result)
}

pub fn cholesky_inverse_out(a: &Tensor, upper: bool, out: &Tensor) -> Result<Tensor> {
    square_check_inputs(a, "cholesky_inverse")?;
    check_output("cholesky_inverse", out, a)?;
    write_output(out, &ops::cholesky_inverse::call(a, upper)?)?;
    Ok(out.shallow_clone())
}

// Systems of equations

pub fn _linalg_solve_ex_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    b: &Tensor,
    left: bool,
    _check: bool,
) -> Result<()> {
    check_floating_or_complex(a, "linalg.solve")?;
    torch_check!(
        a.dtype() == b.dtype(),
        "linalg.solve: Expected A and B to have the same dtype, but found A of type {} and B of type \
         {} instead",
        a.dtype(),
        b.dtype()
    );
    check_is_matrix(a, "linalg.solve", "A")?;
    let is_vector = linalg_solve_is_vector_rhs(a, b);
    let b_matrix = if is_vector { ops::unsqueeze::call(b, -1)? } else { b.shallow_clone() };
    check_inputs_solver(a, &b_matrix, left, "linalg.solve")?;
    let (mut sizes, _) = linalg_broadcast_batch_sizes(&b_matrix, a)?;
    torch_check!(
        left || !is_vector,
        "linalg.solve: Vector broadcasting of the left hand side is not supported for left=False. In \
         this case linalg.solve is equivalent to B / A.squeeze(-1)"
    );
    if is_vector {
        sizes.pop();
    }
    let strides = batched_matrix_contiguous_strides(&sizes, left)?;
    outputs.set_output_strided(0, &sizes, &strides, b.options())?;
    let sizes = a.sizes();
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(1, &sizes, &strides, a.options())?;
    outputs.set_output_contiguous(2, &sizes[..sizes.len() - 1], with_dtype(a, INT))?;
    outputs.set_output_contiguous(3, &sizes[..sizes.len() - 2], with_dtype(a, INT))
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn _linalg_solve_ex_out(
    a: &Tensor,
    b: &Tensor,
    left: bool,
    check: bool,
    result: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
    info: &Tensor,
) -> Result<()> {
    ops::linalg_lu_factor_ex_out::call(a, true, false, lu, pivots, info)?;
    if check {
        check_errors(info, "torch.linalg.solve_ex", a)?;
    }
    if linalg_solve_is_vector_rhs(lu, b) {
        // For a batch of vectors, the strides of `result` are those of matrices without the last one.
        let result = ops::unsqueeze::call(result, -1)?;
        let solution =
            ops::linalg_lu_solve::call(lu, pivots, &ops::unsqueeze::call(b, -1)?, left, false)?;
        ops::copy_::call(&result, &solution, false)?;
    } else {
        ops::linalg_lu_solve_out::call(lu, pivots, b, left, false, result)?;
    }
    Ok(())
}

pub fn linalg_solve_ex_out(
    a: &Tensor,
    b: &Tensor,
    left: bool,
    check: bool,
    result: &Tensor,
    info: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let lu = empty(&[0], b, b.dtype())?;
    let pivots = empty(&[0], b, INT)?;
    ops::_linalg_solve_ex_result::call(a, b, left, check, result, &lu, &pivots, info)?;
    Ok((result.shallow_clone(), info.shallow_clone()))
}

pub fn linalg_solve_ex(
    a: &Tensor,
    b: &Tensor,
    left: bool,
    check: bool,
) -> Result<(Tensor, Tensor)> {
    let (result, _, _, info) = ops::_linalg_solve_ex::call(a, b, left, check)?;
    Ok((result, info))
}

pub fn linalg_solve_out(a: &Tensor, b: &Tensor, left: bool, result: &Tensor) -> Result<Tensor> {
    let info = empty(&[0], b, INT)?;
    ops::linalg_solve_ex_out::call(a, b, left, false, result, &info)?;
    check_errors(&info, "torch.linalg.solve", a)?;
    Ok(result.shallow_clone())
}

pub fn linalg_solve(a: &Tensor, b: &Tensor, left: bool) -> Result<Tensor> {
    let (result, info) = ops::linalg_solve_ex::call(a, b, left, false)?;
    check_errors(&info, "torch.linalg.solve", a)?;
    Ok(result)
}

// LU

pub fn linalg_lu_factor_ex_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    _pivot: bool,
    _check: bool,
) -> Result<()> {
    let sizes = a.sizes();
    torch_check!(
        sizes.len() >= 2,
        "torch.lu_factor: Expected tensor with 2 or more dimensions. Got size: {sizes:?} instead"
    );
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(0, &sizes, &strides, a.options())?;
    let batch = batch_sizes(a);
    let k = sizes[sizes.len() - 2].min(sizes[sizes.len() - 1]);
    outputs.set_output_contiguous(1, &with_batch(&batch, &[k]), with_dtype(a, INT))?;
    outputs.set_output_contiguous(2, &batch, with_dtype(a, INT))
}

pub fn linalg_lu_factor_ex_out<K: LinalgKernels>(
    a: &Tensor,
    pivot: bool,
    check: bool,
    lu: &Tensor,
    pivots: &Tensor,
    info: &Tensor,
) -> Result<()> {
    if a.numel() == 0 {
        ops::zero_::call(info)?;
        return Ok(());
    }
    if !lu.is_same(a) {
        ops::copy_::call(lu, a, false)?;
    }
    K::lu_factor(lu, pivots, info, pivot)?;
    if check { check_errors(info, "torch.linalg.lu_factor_ex", a) } else { Ok(()) }
}

pub fn linalg_lu_factor_out(
    a: &Tensor,
    pivot: bool,
    lu: &Tensor,
    pivots: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let info = empty(&[0], a, INT)?;
    ops::linalg_lu_factor_ex_out::call(a, pivot, false, lu, pivots, &info)?;
    check_errors(&info, "torch.linalg.lu_factor", a)?;
    Ok((lu.shallow_clone(), pivots.shallow_clone()))
}

pub fn linalg_lu_factor(a: &Tensor, pivot: bool) -> Result<(Tensor, Tensor)> {
    let (lu, pivots, info) = ops::linalg_lu_factor_ex::call(a, pivot, false)?;
    check_errors(&info, "torch.linalg.lu_factor", a)?;
    Ok((lu, pivots))
}

pub fn _lu_with_info(
    a: &Tensor,
    compute_pivots: bool,
    _check: bool,
) -> Result<(Tensor, Tensor, Tensor)> {
    torch_warn_once!(
        "torch.lu is deprecated in favor of torch.linalg.lu_factor / torch.linalg.lu_factor_ex and \
         will be removed in a future PyTorch release.\nLU, pivots = torch.lu(A, compute_pivots)\n\
         should be replaced with\nLU, pivots = torch.linalg.lu_factor(A, compute_pivots)\nand\n\
         LU, pivots, info = torch.lu(A, compute_pivots, get_infos=True)\nshould be replaced with\n\
         LU, pivots, info = torch.linalg.lu_factor_ex(A, compute_pivots)"
    );
    ops::linalg_lu_factor_ex::call(a, compute_pivots, false)
}

pub fn linalg_lu_shape(outputs: &mut StructuredOutputs, a: &Tensor, pivot: bool) -> Result<()> {
    let sizes = a.sizes();
    torch_check!(
        sizes.len() >= 2,
        "linalg.lu: Expected tensor with 2 or more dimensions. Got size: {sizes:?} instead"
    );
    set_unpacked_shapes(outputs, a, true, pivot)
}

fn set_unpacked_shapes(
    outputs: &mut StructuredOutputs,
    lu: &Tensor,
    unpack_data: bool,
    unpack_pivots: bool,
) -> Result<()> {
    let batch = batch_sizes(lu);
    let (m, n) = (lu.try_size(-2)?, lu.try_size(-1)?);
    let k = m.min(n);
    let mut set = |index: usize, is_wanted: bool, rows: i64, columns: i64| {
        let sizes = if is_wanted {
            with_batch(&batch, &[rows, columns])
        } else {
            DimVector::from_elem(0, 1)
        };
        outputs.set_output_raw_strided(index, &sizes, None, lu.options())
    };
    set(0, unpack_pivots, m, m)?;
    set(1, unpack_data, m, k)?;
    set(2, unpack_data, k, n)
}

pub fn linalg_lu_out(a: &Tensor, pivot: bool, p: &Tensor, l: &Tensor, u: &Tensor) -> Result<()> {
    // The one that has the shape of `a` is also the place for the factorization.
    let lu = if a.try_size(-2)? > a.try_size(-1)? { l } else { u };
    let pivots = empty(&[0], a, INT)?;
    let info = empty(&[0], a, INT)?;
    ops::linalg_lu_factor_ex_out::call(a, pivot, false, lu, &pivots, &info)?;
    ops::lu_unpack_out::call(lu, &pivots, true, pivot, p, l, u)?;
    Ok(())
}

pub fn lu_unpack_shape(
    outputs: &mut StructuredOutputs,
    lu: &Tensor,
    pivots: &Tensor,
    unpack_data: bool,
    unpack_pivots: bool,
) -> Result<()> {
    torch_check!(
        lu.dim() >= 2,
        "torch.lu_unpack: Expected tensor with 2 or more dimensions. Got size: {:?} instead",
        lu.sizes()
    );
    torch_check!(
        !unpack_pivots || pivots.dtype() == INT,
        "torch.lu_unpack: LU_pivots is expected to be a contiguous tensor of torch.int32 dtype.\n\
         Note: this function is intended to be used with the output produced by \
         torch.linalg.lu_factor"
    );
    set_unpacked_shapes(outputs, lu, unpack_data, unpack_pivots)
}

pub fn lu_unpack_out<K: LinalgKernels>(
    lu: &Tensor,
    pivots: &Tensor,
    unpack_data: bool,
    unpack_pivots: bool,
    p: &Tensor,
    l: &Tensor,
    u: &Tensor,
) -> Result<()> {
    let (m, n) = (lu.try_size(-2)?, lu.try_size(-1)?);
    let part = |dim: i64, length: i64| {
        if m == n { Ok(lu.shallow_clone()) } else { ops::narrow::call(lu, dim, 0, length) }
    };
    if unpack_data {
        // `lu` may be the same tensor as one of the outputs, which then comes last.
        if m > n || lu.is_same(l) {
            ops::triu_out::call(&part(-2, n)?, 0, u)?;
            ops::tril_out::call(lu, -1, l)?;
            ops::fill__scalar::call(&diagonal(l)?, Scalar::Double(1.0))?;
        } else {
            ops::tril_out::call(&part(-1, m)?, -1, l)?;
            ops::fill__scalar::call(&diagonal(l)?, Scalar::Double(1.0))?;
            ops::triu_out::call(lu, 0, u)?;
        }
    }
    if unpack_pivots {
        let sizes = p.sizes();
        let rows = ops::arange::call(
            Scalar::Long(m),
            Some(ScalarType::Long),
            None,
            Some(pivots.device()),
            None,
        )?;
        let rows = expand_size(&rows, &sizes[..sizes.len() - 1])?;
        let permutation = ops::clone::call(&rows, Some(MemoryFormat::Contiguous))?;
        if permutation.numel() != 0 && pivots.numel() != 0 {
            K::unpack_pivots(
                &permutation,
                &ops::contiguous::call(pivots, MemoryFormat::Contiguous)?,
            )?;
        }
        ops::zero_::call(p)?;
        let index = ops::unsqueeze::call(&permutation, -2)?;
        ops::scatter__value::call(p, -2, &index, Scalar::Double(1.0))?;
    }
    Ok(())
}

pub fn linalg_lu_solve_shape(
    outputs: &mut StructuredOutputs,
    lu: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    left: bool,
    _adjoint: bool,
) -> Result<()> {
    check_floating_or_complex(lu, "torch.linalg.lu_solve")?;
    torch_check!(
        lu.dtype() == b.dtype(),
        "linalg.lu_solve: Expected LU and B to have the same dtype, but found LU of type {} and B of \
         type {} instead",
        lu.dtype(),
        b.dtype()
    );
    torch_check!(
        pivots.dtype() == INT,
        "linalg.lu_solve: pivots should be a Tensor of scalar type torch.int32"
    );
    square_check_inputs(lu, "torch.linalg.lu_solve")?;
    check_inputs_solver(lu, b, left, "linalg.lu_solve")?;
    let sizes = lu.sizes();
    torch_check!(
        pivots.dim() > 0 && sizes[sizes.len() - 1] == pivots.try_size(-1)?,
        "linalg.lu_solve: Number of pivots per batch should be same as the dimension of the matrix"
    );
    torch_check!(
        sizes[..sizes.len() - 1] == *pivots.sizes(),
        "linalg.lu_solve: Expected LU.shape[:-1] and pivots.shape to be the same, but got pivots with \
         shape {:?} instead",
        pivots.sizes()
    );
    let (sizes, _) = linalg_broadcast_batch_sizes(b, lu)?;
    let strides = batched_matrix_contiguous_strides(&sizes, left)?;
    outputs.set_output_strided(0, &sizes, &strides, b.options())
}

pub fn linalg_lu_solve_out<K: LinalgKernels>(
    lu: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    left: bool,
    adjoint: bool,
    result: &Tensor,
) -> Result<()> {
    if result.numel() == 0 {
        return Ok(());
    }
    // `X A = B` is `A^H X^H = B^H`.
    let (x, adjoint) =
        if left { (result.shallow_clone(), adjoint) } else { (mt(result)?, !adjoint) };
    if !x.is_same(b) {
        ops::copy_::call(&x, &if left { b.shallow_clone() } else { mh(b)? }, false)?;
    }
    let transpose = if adjoint { TransposeType::ConjTranspose } else { TransposeType::NoTranspose };
    let batch = batch_sizes(result);
    let n = lu.try_size(-1)?;
    let lu = expand_size(lu, &with_batch(&batch, &[n, n]))?;
    let pivots = expand_size(pivots, &with_batch(&batch, &[n]))?;
    K::lu_solve(&lu, &pivots, &x, transpose)?;
    if !left && result.is_complex() {
        // The memory holds the conjugate of the solution.
        result.as_impl().update_meta(|meta| meta.set_conj(!meta.is_conj()))?;
    }
    Ok(())
}

fn warn_lu_solve() {
    torch_warn_once!(
        "torch.lu_solve is deprecated in favor of torch.linalg.lu_solveand will be removed in a \
         future PyTorch release.\nNote that torch.linalg.lu_solve has its arguments reversed.\n\
         X = torch.lu_solve(B, LU, pivots)\nshould be replaced with\n\
         X = torch.linalg.lu_solve(LU, pivots, B)"
    );
}

pub fn lu_solve(b: &Tensor, lu: &Tensor, pivots: &Tensor) -> Result<Tensor> {
    warn_lu_solve();
    ops::linalg_lu_solve::call(lu, pivots, b, true, false)
}

pub fn lu_solve_out(b: &Tensor, lu: &Tensor, pivots: &Tensor, out: &Tensor) -> Result<Tensor> {
    warn_lu_solve();
    ops::linalg_lu_solve_out::call(lu, pivots, b, true, false, out)
}

// Triangular systems

pub fn triangular_solve_shape(
    outputs: &mut StructuredOutputs,
    b: &Tensor,
    a: &Tensor,
    _upper: bool,
    _transpose: bool,
    _unitriangular: bool,
) -> Result<()> {
    for (tensor, name) in [(b, "b"), (a, "A")] {
        torch_check!(
            tensor.dim() >= 2,
            "torch.triangular_solve: Expected {name} to have at least 2 dimensions, but it has {} \
             dimensions instead",
            tensor.dim()
        );
    }
    linear_solve_check_inputs(b, a, "triangular_solve")?;
    let (b_sizes, a_sizes) = linalg_broadcast_batch_sizes(b, a)?;
    let strides = batched_matrix_contiguous_strides(&b_sizes, true)?;
    outputs.set_output_raw_strided(0, &b_sizes, Some(&strides), b.options())?;
    let strides = batched_matrix_contiguous_strides(&a_sizes, true)?;
    outputs.set_output_raw_strided(1, &a_sizes, Some(&strides), a.options())
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn triangular_solve_out<K: LinalgKernels>(
    b: &Tensor,
    a: &Tensor,
    upper: bool,
    transpose: bool,
    unitriangular: bool,
    result: &Tensor,
    clone_a: &Tensor,
) -> Result<()> {
    torch_warn_once!(
        "torch.triangular_solve is deprecated in favor of torch.linalg.solve_triangularand will be \
         removed in a future PyTorch release.\ntorch.linalg.solve_triangular has its arguments \
         reversed and does not return a copy of one of the inputs.\n\
         X = torch.triangular_solve(B, A).solution\nshould be replaced with\n\
         X = torch.linalg.solve_triangular(A, B)."
    );
    let (b, a) = linalg_broadcast_batch_dims(b, a)?;
    // The outputs may be the inputs, so both are read before the first is written.
    let copy = clone_batched_column_major(&a)?;
    ops::copy_::call(result, &b, false)?;
    ops::copy_::call(clone_a, &copy, false)?;
    if result.numel() == 0 {
        return Ok(());
    }
    let transpose = if transpose { TransposeType::Transpose } else { TransposeType::NoTranspose };
    K::triangular_solve(&copy, result, true, upper, transpose, unitriangular)
}

pub fn linalg_solve_triangular_out<K: LinalgKernels>(
    a: &Tensor,
    b: &Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool,
    out: &Tensor,
) -> Result<Tensor> {
    check_inputs_solver(a, b, left, "linalg.solve_triangular")?;
    let (b, a) = linalg_broadcast_batch_dims(b, a)?;
    if out.numel() == 0 || *out.sizes() != *b.sizes() {
        // Conjugate matrices stored by columns let the original solve the transposed equation.
        let is_row_major = is_contiguous(&mt(&a)?) && a.try_is_conj()?;
        if resize_output(out, &b.sizes())? && !is_row_major {
            let strides = batched_matrix_contiguous_strides(&b.sizes(), true)?;
            crate::native::resize::as_strided_(out, &b.sizes(), &strides, None)?;
        }
    }
    if out.numel() == 0 {
        return Ok(out.shallow_clone());
    }
    // The solution is written in place of B, so A must not share its memory.
    let a = if a.is_alias_of(out) { ops::clone::call(&a, None)? } else { a };
    if !out.is_same(&b) {
        ops::copy_::call(out, &b, false)?;
    }
    // The kernel solves for the elements in memory. If they are conjugated or negated, so is A.
    let out_is_conj = out.try_is_conj()?;
    let a = ops::resolve_neg::call(&a)?;
    let a_is_conj = a.try_is_conj()? != out_is_conj;
    let (a, upper, transpose) = if a_is_conj {
        (mt(&a)?, !upper, TransposeType::ConjTranspose)
    } else {
        (a, upper, TransposeType::NoTranspose)
    };
    K::triangular_solve(&a, out, left, upper, transpose, unitriangular)?;
    Ok(out.shallow_clone())
}

pub fn linalg_solve_triangular(
    a: &Tensor,
    b: &Tensor,
    upper: bool,
    left: bool,
    unitriangular: bool,
) -> Result<Tensor> {
    let out = empty(&[0], a, a.dtype())?;
    ops::linalg_solve_triangular_out::call(a, b, upper, left, unitriangular, &out)
}

// QR

/// The sizes of the factors of the reflectors.
fn tau_sizes(a: &Tensor) -> Result<DimVector> {
    Ok(with_batch(&batch_sizes(a), &[a.try_size(-2)?.min(a.try_size(-1)?)]))
}

pub fn geqrf<K: LinalgKernels>(a: &Tensor) -> Result<(Tensor, Tensor)> {
    torch_check!(a.dim() >= 2, "torch.geqrf: input must have at least 2 dimensions.");
    let qr = empty_column_major(&a.sizes(), a.options())?;
    ops::copy_::call(&qr, a, false)?;
    let tau = empty(&tau_sizes(a)?, a, a.dtype())?;
    K::geqrf(&qr, &tau)?;
    Ok((qr, tau))
}

pub fn geqrf_out(a: &Tensor, qr: &Tensor, tau: &Tensor) -> Result<(Tensor, Tensor)> {
    torch_check!(a.dim() >= 2, "torch.geqrf: input must have at least 2 dimensions.");
    for (out, name) in [(qr, "a"), (tau, "tau")] {
        check_same_device("torch.geqrf", out, a, name)?;
        check_linalg_compatible_dtype("torch.geqrf", out.dtype(), a.dtype(), name)?;
    }
    let (new_qr, new_tau) = ops::geqrf::call(a)?;
    write_output(qr, &new_qr)?;
    write_output(tau, &new_tau)?;
    Ok((qr.shallow_clone(), tau.shallow_clone()))
}

pub fn linalg_qr_shape(outputs: &mut StructuredOutputs, a: &Tensor, mode: &str) -> Result<()> {
    check_is_matrix(a, "linalg.qr", "A")?;
    check_floating_or_complex(a, "linalg.qr")?;
    let (compute_q, reduced) = parse_qr_mode(mode)?;
    let batch = batch_sizes(a);
    let (m, n) = (a.try_size(-2)?, a.try_size(-1)?);
    let k = m.min(n);
    if compute_q {
        let sizes = with_batch(&batch, &[m, if reduced { k } else { m }]);
        let strides = batched_matrix_contiguous_strides(&sizes, true)?;
        outputs.set_output_strided(0, &sizes, &strides, a.options())?;
    } else {
        outputs.set_output_raw_strided(0, &[0], None, a.options())?;
    }
    let sizes = with_batch(&batch, &[if reduced || !compute_q { k } else { m }, n]);
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(1, &sizes, &strides, a.options())
}

pub fn linalg_qr_out<K: LinalgKernels>(
    a: &Tensor,
    mode: &str,
    q: &Tensor,
    r: &Tensor,
) -> Result<()> {
    let (m, n) = (a.try_size(-2)?, a.try_size(-1)?);
    let (compute_q, _) = parse_qr_mode(mode)?;
    let tau = empty(&tau_sizes(a)?, a, a.dtype())?;
    // The factorization needs a place of the shape of A, which one of the outputs may have.
    let qr = if compute_q && q.try_size(-1)? == n {
        q.shallow_clone()
    } else if r.try_size(-2)? == m {
        r.shallow_clone()
    } else {
        empty_column_major(&a.sizes(), a.options())?
    };
    ops::copy_::call(&qr, a, false)?;
    K::geqrf(&qr, &tau)?;
    if qr.is_same(r) {
        if compute_q {
            let k = m.min(n);
            ops::copy_::call(
                &ops::narrow::call(q, -1, 0, k)?,
                &ops::narrow::call(&qr, -1, 0, k)?,
                false,
            )?;
        }
        ops::triu_::call(r, 0)?;
    } else {
        ops::triu_out::call(&ops::narrow::call(&qr, -2, 0, r.try_size(-2)?)?, 0, r)?;
        if compute_q && !qr.is_same(q) {
            // More columns than those of A are wanted.
            ops::copy_::call(&ops::narrow::call(q, -1, 0, n)?, &qr, false)?;
        }
    }
    if compute_q && q.numel() != 0 {
        K::orgqr(q, &tau)?;
    }
    Ok(())
}

fn qr_mode(some: bool) -> &'static str {
    torch_warn_once!(
        "torch.qr is deprecated in favor of torch.linalg.qr and will be removed in a future PyTorch \
         release.\nThe boolean parameter 'some' has been replaced with a string parameter 'mode'.\n\
         Q, R = torch.qr(A, some)\nshould be replaced with\n\
         Q, R = torch.linalg.qr(A, 'reduced' if some else 'complete')"
    );
    if some { "reduced" } else { "complete" }
}

pub fn qr(a: &Tensor, some: bool) -> Result<(Tensor, Tensor)> {
    ops::linalg_qr::call(a, qr_mode(some))
}

pub fn qr_out(a: &Tensor, some: bool, q: &Tensor, r: &Tensor) -> Result<(Tensor, Tensor)> {
    ops::linalg_qr_out::call(a, qr_mode(some), q, r)
}

fn check_householder_product(input: &Tensor, tau: &Tensor) -> Result<()> {
    const NAME: &str = "torch.linalg.householder_product";
    torch_check!(input.dim() >= 2, "{NAME}: input must have at least 2 dimensions.");
    torch_check!(
        input.try_size(-2)? >= input.try_size(-1)?,
        "{NAME}: input.shape[-2] must be greater than or equal to input.shape[-1]"
    );
    torch_check!(
        tau.dim() == 0 || input.try_size(-1)? >= tau.try_size(-1)?,
        "{NAME}: input.shape[-1] must be greater than or equal to tau.shape[-1]"
    );
    torch_check!(
        input.dim() - tau.dim() == 1,
        "{NAME}: Expected tau to have one dimension less than input, but got tau.ndim equal to {} \
         and input.ndim is equal to {}",
        tau.dim(),
        input.dim()
    );
    let batch = &tau.sizes()[..tau.dim() as usize - 1];
    torch_check!(
        *batch == *batch_sizes(input),
        "{NAME}: Expected batch dimensions of tau to be equal to input.shape[:-2], but got {batch:?}"
    );
    torch_check!(
        tau.dtype() == input.dtype(),
        "{NAME}: tau dtype {} does not match input dtype {}",
        tau.dtype(),
        input.dtype()
    );
    check_same_device(NAME, tau, input, "tau")
}

pub fn linalg_householder_product<K: LinalgKernels>(
    input: &Tensor,
    tau: &Tensor,
) -> Result<Tensor> {
    check_householder_product(input, tau)?;
    let result = empty_column_major(&input.sizes(), input.options())?;
    ops::copy_::call(&result, input, false)?;
    if result.numel() != 0 {
        K::orgqr(&result, tau)?;
    }
    Ok(result)
}

pub fn linalg_householder_product_out(
    input: &Tensor,
    tau: &Tensor,
    out: &Tensor,
) -> Result<Tensor> {
    check_householder_product(input, tau)?;
    check_output("torch.linalg.householder_product", out, input)?;
    write_output(out, &ops::linalg_householder_product::call(input, tau)?)?;
    Ok(out.shallow_clone())
}

pub fn orgqr(input: &Tensor, tau: &Tensor) -> Result<Tensor> {
    ops::linalg_householder_product::call(input, tau)
}

pub fn orgqr_out(input: &Tensor, tau: &Tensor, out: &Tensor) -> Result<Tensor> {
    ops::linalg_householder_product_out::call(input, tau, out)
}

fn check_ormqr(input: &Tensor, tau: &Tensor, other: &Tensor, left: bool) -> Result<()> {
    torch_check!(input.dim() >= 2, "torch.ormqr: input must have at least 2 dimensions.");
    torch_check!(other.dim() >= 2, "torch.ormqr: other must have at least 2 dimensions.");
    let dim = if left { -2 } else { -1 };
    let length = other.try_size(dim)?;
    torch_check!(
        length == input.try_size(-2)?,
        "torch.ormqr: other.shape[{dim}] must be equal to input.shape[-2]"
    );
    torch_check!(
        tau.dim() > 0 && length.min(input.try_size(-1)?) == tau.try_size(-1)?,
        "torch.ormqr: tau.shape[-1] must be equal to min(other.shape[{dim}], input.shape[-1])"
    );
    torch_check!(
        input.dim() - tau.dim() == 1,
        "torch.ormqr: Expected tau to have one dimension less than input, but got tau.ndim equal to \
         {} and input.ndim is equal to {}",
        tau.dim(),
        input.dim()
    );
    torch_check!(
        input.dim() == other.dim(),
        "torch.ormqr: Expected other to have the same number of dimensions as input, but got \
         other.ndim equal to {} and input.ndim is equal to {}",
        other.dim(),
        input.dim()
    );
    let expected = batch_sizes(input);
    let tau_batch = &tau.sizes()[..tau.dim() as usize - 1];
    for (batch, name) in [(tau_batch, "tau"), (&batch_sizes(other)[..], "other")] {
        torch_check!(
            *batch == *expected,
            "torch.ormqr: Expected batch dimensions of {name} to be equal to input.shape[:-2], but \
             got {batch:?}"
        );
    }
    for (tensor, name) in [(tau, "tau"), (other, "other")] {
        torch_check!(
            tensor.dtype() == input.dtype(),
            "torch.ormqr: Expected input and {name} to have the same dtype, but input has dtype{} \
             and {name} has dtype {}",
            input.dtype(),
            tensor.dtype()
        );
        check_same_device("torch.ormqr", tensor, input, name)?;
    }
    Ok(())
}

pub fn ormqr<K: LinalgKernels>(
    input: &Tensor,
    tau: &Tensor,
    other: &Tensor,
    left: bool,
    transpose: bool,
) -> Result<Tensor> {
    check_ormqr(input, tau, other, left)?;
    let result = empty_column_major(&other.sizes(), other.options())?;
    ops::copy_::call(&result, other, false)?;
    if result.numel() != 0 && tau.numel() != 0 {
        K::ormqr(input, tau, &result, left, transpose)?;
    }
    Ok(result)
}

pub fn ormqr_out(
    input: &Tensor,
    tau: &Tensor,
    other: &Tensor,
    left: bool,
    transpose: bool,
    out: &Tensor,
) -> Result<Tensor> {
    check_ormqr(input, tau, other, left)?;
    torch_check!(
        out.dtype() == input.dtype(),
        "torch.ormqr: Expected input and result to have the same dtype, but input has dtype{} and \
         result has dtype {}",
        input.dtype(),
        out.dtype()
    );
    check_same_device("torch.ormqr", out, input, "result")?;
    write_output(out, &ops::ormqr::call(input, tau, other, left, transpose)?)?;
    Ok(out.shallow_clone())
}

// Eigenvalues

pub fn _linalg_eigh_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    uplo: &str,
    compute_v: bool,
) -> Result<()> {
    square_check_inputs(a, "linalg.eigh")?;
    check_uplo(uplo)?;
    let sizes = a.sizes();
    if compute_v {
        let strides = batched_matrix_contiguous_strides(&sizes, true)?;
        outputs.set_output_strided(1, &sizes, &strides, a.options())?;
    } else {
        outputs.set_output_raw_strided(1, &[0], None, a.options())?;
    }
    let options = with_dtype(a, a.dtype().to_real_value_type());
    outputs.set_output_contiguous(0, &sizes[..sizes.len() - 1], options)
}

pub fn _linalg_eigh_out<K: LinalgKernels>(
    a: &Tensor,
    uplo: &str,
    compute_v: bool,
    values: &Tensor,
    vectors: &Tensor,
) -> Result<()> {
    if a.numel() == 0 {
        return Ok(());
    }
    let upper = check_uplo(uplo)?;
    let work = if compute_v {
        ops::copy_::call(vectors, a, false)?;
        vectors.shallow_clone()
    } else {
        clone_batched_column_major(a)?
    };
    let info = zeros(&batch_sizes(a), a, INT)?;
    K::eigh(values, &work, &info, upper, compute_v)?;
    check_errors(&info, "linalg.eigh", a)
}

pub fn linalg_eigh(a: &Tensor, uplo: &str) -> Result<(Tensor, Tensor)> {
    ops::_linalg_eigh::call(a, uplo, true)
}

pub fn linalg_eigh_out(
    a: &Tensor,
    uplo: &str,
    values: &Tensor,
    vectors: &Tensor,
) -> Result<(Tensor, Tensor)> {
    ops::_linalg_eigh_eigenvalues::call(a, uplo, true, values, vectors)
}

pub fn linalg_eigvalsh(a: &Tensor, uplo: &str) -> Result<Tensor> {
    // The gradient of the eigenvalues needs the eigenvectors.
    Ok(ops::_linalg_eigh::call(a, uplo, may_require_grad(a))?.0)
}

pub fn linalg_eigvalsh_out(a: &Tensor, uplo: &str, values: &Tensor) -> Result<Tensor> {
    let vectors = empty(&[0], a, a.dtype())?;
    Ok(ops::_linalg_eigh_eigenvalues::call(a, uplo, false, values, &vectors)?.0)
}

/// Eigenvalues, eigenvectors if wanted, and the error codes.
fn eig_with_info<K: LinalgKernels>(
    a: &Tensor,
    compute_vectors: bool,
) -> Result<(Tensor, Option<Tensor>, Tensor)> {
    let dtype = a.dtype().to_complex_type()?;
    let sizes = a.sizes();
    let values = empty(&sizes[..sizes.len() - 1], a, dtype)?;
    let vectors =
        compute_vectors.then(|| empty_column_major(&sizes, with_dtype(a, dtype))).transpose()?;
    let infos = zeros(&batch_sizes(a), a, INT)?;
    if a.numel() != 0 {
        K::eig(&values, vectors.as_ref(), &infos, a)?;
    }
    Ok((values, vectors, infos))
}

fn check_eig(a: &Tensor) -> Result<()> {
    if !a.is_meta() {
        let is_finite = ops::all::call(&ops::isfinite::call(a)?)?;
        torch_check!(
            is_finite.try_item()?.to::<bool>()?,
            "torch.linalg.eig: input tensor should not contain infs or NaNs."
        );
    }
    square_check_inputs(a, "linalg.eig")
}

pub fn linalg_eig<K: LinalgKernels>(a: &Tensor) -> Result<(Tensor, Tensor)> {
    check_eig(a)?;
    let (values, vectors, infos) = eig_with_info::<K>(a, true)?;
    check_errors(&infos, "torch.linalg.eig", a)?;
    Ok((values, vectors.expect("they were asked for")))
}

pub fn linalg_eig_out(a: &Tensor, values: &Tensor, vectors: &Tensor) -> Result<(Tensor, Tensor)> {
    check_eig(a)?;
    let dtype = a.dtype().to_complex_type()?;
    for (out, name) in [(values, "eigenvalues"), (vectors, "eigenvectors")] {
        check_linalg_compatible_dtype("torch.linalg.eig", out.dtype(), dtype, name)?;
        check_same_device("torch.linalg.eig", out, a, name)?;
    }
    let (new_values, new_vectors) = ops::linalg_eig::call(a)?;
    write_output(values, &new_values)?;
    write_output(vectors, &new_vectors)?;
    Ok((values.shallow_clone(), vectors.shallow_clone()))
}

pub fn _linalg_eigvals<K: LinalgKernels>(a: &Tensor) -> Result<Tensor> {
    square_check_inputs(a, "linalg.eigvals")?;
    let (values, _, infos) = eig_with_info::<K>(a, false)?;
    check_errors(&infos, "torch.linalg.eigvals", a)?;
    Ok(values)
}

pub fn linalg_eigvals(a: &Tensor) -> Result<Tensor> {
    if may_require_grad(a) {
        return Ok(ops::linalg_eig::call(a)?.0);
    }
    ops::_linalg_eigvals::call(a)
}

pub fn linalg_eigvals_out(a: &Tensor, values: &Tensor) -> Result<Tensor> {
    square_check_inputs(a, "linalg.eigvals")?;
    let dtype = a.dtype().to_complex_type()?;
    let name = "eigenvalues";
    check_linalg_compatible_dtype("torch.linalg.eigvals", values.dtype(), dtype, name)?;
    check_same_device("torch.linalg.eigvals", values, a, name)?;
    write_output(values, &ops::_linalg_eigvals::call(a)?)?;
    Ok(values.shallow_clone())
}

// Singular values

pub fn _linalg_svd_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    full_matrices: bool,
    compute_uv: bool,
    _driver: Option<&str>,
) -> Result<()> {
    check_is_matrix(a, "linalg.svd", "A")?;
    check_floating_or_complex(a, "linalg.svd")?;
    let batch = batch_sizes(a);
    let (m, n) = (a.try_size(-2)?, a.try_size(-1)?);
    let k = m.min(n);
    if compute_uv {
        let sizes = with_batch(&batch, &[m, if full_matrices { m } else { k }]);
        let strides = batched_matrix_contiguous_strides(&sizes, true)?;
        outputs.set_output_strided(0, &sizes, &strides, a.options())?;
        let sizes = with_batch(&batch, &[if full_matrices { n } else { k }, n]);
        // The library of the original for CUDA computes V instead of its adjoint.
        let strides = batched_matrix_contiguous_strides(&sizes, !a.is_cuda())?;
        outputs.set_output_strided(2, &sizes, &strides, a.options())?;
    } else {
        outputs.set_output_raw_strided(0, &[0], None, a.options())?;
        outputs.set_output_raw_strided(2, &[0], None, a.options())?;
    }
    let options = with_dtype(a, a.dtype().to_real_value_type());
    outputs.set_output_contiguous(1, &with_batch(&batch, &[k]), options)
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn _linalg_svd_out<K: LinalgKernels>(
    a: &Tensor,
    full_matrices: bool,
    compute_uv: bool,
    driver: Option<&str>,
    u: &Tensor,
    s: &Tensor,
    vh: &Tensor,
) -> Result<()> {
    if a.numel() == 0 {
        if compute_uv && full_matrices {
            // The identity is a valid factor of a matrix without elements.
            for factor in [u, vh] {
                if factor.numel() != 0 {
                    fill_with_identity(factor)?;
                }
            }
        }
        return Ok(());
    }
    torch_check!(
        a.is_cuda() || driver.is_none(),
        "torch.linalg.svd: keyword argument `driver=` is only supported on CUDA inputs with cuSOLVER \
         backend."
    );
    let info = zeros(&batch_sizes(a), a, INT)?;
    K::svd(a, compute_uv.then_some(u), s, compute_uv.then_some(vh), &info, driver)?;
    check_errors(&info, "linalg.svd", a)
}

pub fn linalg_svd(
    a: &Tensor,
    full_matrices: bool,
    driver: Option<&str>,
) -> Result<(Tensor, Tensor, Tensor)> {
    ops::_linalg_svd::call(a, full_matrices, true, driver)
}

pub fn linalg_svd_out(
    a: &Tensor,
    full_matrices: bool,
    driver: Option<&str>,
    u: &Tensor,
    s: &Tensor,
    vh: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    ops::_linalg_svd_u::call(a, full_matrices, true, driver, u, s, vh)
}

pub fn linalg_svdvals(a: &Tensor, driver: Option<&str>) -> Result<Tensor> {
    Ok(ops::_linalg_svd::call(a, false, may_require_grad(a), driver)?.1)
}

pub fn linalg_svdvals_out(a: &Tensor, driver: Option<&str>, s: &Tensor) -> Result<Tensor> {
    let u = empty(&[0], a, a.dtype())?;
    let vh = empty(&[0], a, a.dtype())?;
    Ok(ops::_linalg_svd_u::call(a, false, false, driver, &u, s, &vh)?.1)
}

pub fn svd(a: &Tensor, some: bool, compute_uv: bool) -> Result<(Tensor, Tensor, Tensor)> {
    torch_check!(
        a.dim() >= 2,
        "linalg.svd: input should have at least 2 dimensions, but has {} dimensions instead",
        a.dim()
    );
    if compute_uv {
        let (u, s, vh) = ops::linalg_svd::call(a, !some, None)?;
        return Ok((u, s, mh(&vh)?));
    }
    let s = ops::linalg_svdvals::call(a, None)?;
    let (batch, m, n) = (batch_sizes(a), a.try_size(-2)?, a.try_size(-1)?);
    let u = zeros(&with_batch(&batch, &[m, m]), a, a.dtype())?;
    let vh = zeros(&with_batch(&batch, &[n, n]), a, a.dtype())?;
    Ok((u, s, mh(&vh)?))
}

pub fn svd_out(
    a: &Tensor,
    some: bool,
    compute_uv: bool,
    u: &Tensor,
    s: &Tensor,
    v: &Tensor,
) -> Result<(Tensor, Tensor, Tensor)> {
    for out in [u, v] {
        check_dtype(out, a.dtype())?;
    }
    if compute_uv {
        check_dtype(s, a.dtype().to_real_value_type())?;
        let (new_u, new_s, new_vh) = ops::linalg_svd::call(a, !some, None)?;
        write_output(u, &new_u)?;
        write_output(s, &new_s)?;
        write_output(v, &mh(&new_vh)?)?;
    } else {
        ops::linalg_svdvals_out::call(a, None, s)?;
        let (batch, m, n) = (batch_sizes(a), a.try_size(-2)?, a.try_size(-1)?);
        for (out, length) in [(u, m), (v, n)] {
            resize_output(out, &with_batch(&batch, &[length, length]))?;
            ops::zero_::call(out)?;
        }
    }
    Ok((u.shallow_clone(), s.shallow_clone(), v.shallow_clone()))
}

// Least squares

const LSTSQ: &str = "torch.linalg.lstsq";

fn lstsq_driver(driver: Option<&str>, a: &Tensor) -> Result<LstsqDriver> {
    let is_cpu = a.is_cpu() || a.is_meta();
    let Some(name) = driver else {
        return Ok(if is_cpu { LstsqDriver::Gelsy } else { LstsqDriver::Gels });
    };
    let driver = match name.to_ascii_lowercase().as_str() {
        "gels" => Some(LstsqDriver::Gels),
        "gelsy" => Some(LstsqDriver::Gelsy),
        "gelsd" => Some(LstsqDriver::Gelsd),
        "gelss" => Some(LstsqDriver::Gelss),
        _ => None,
    };
    if !is_cpu {
        torch_check!(
            driver == Some(LstsqDriver::Gels),
            "{LSTSQ}: `driver` other than `gels` is not supported on CUDA"
        );
    }
    driver.ok_or_else(|| {
        torch2rust_c10::torch_error!(
            Runtime,
            "{LSTSQ}: parameter `driver` should be one of (gels, gelsy, gelsd, gelss)"
        )
    })
}

pub fn linalg_lstsq(
    a: &Tensor,
    b: &Tensor,
    rcond: Option<f64>,
    driver: Option<&str>,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    let real = a.dtype().to_real_value_type();
    let solution = empty(&[0], a, a.dtype())?;
    let residuals = empty(&[0], a, real)?;
    let rank = empty(&[0], a, ScalarType::Long)?;
    let singular_values = empty(&[0], a, real)?;
    ops::linalg_lstsq_out::call(a, b, rcond, driver, &solution, &residuals, &rank, &singular_values)
}

#[allow(clippy::too_many_arguments, reason = "the operator has them")]
pub fn linalg_lstsq_out<K: LinalgKernels>(
    a: &Tensor,
    b: &Tensor,
    rcond: Option<f64>,
    driver: Option<&str>,
    solution: &Tensor,
    residuals: &Tensor,
    rank: &Tensor,
    singular_values: &Tensor,
) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
    torch_check!(a.dim() >= 2, "{LSTSQ}: input must have at least 2 dimensions.");
    torch_check!(b.dim() >= 1, "{LSTSQ}: other must have at least 1 dimension.");
    torch_check!(
        a.dtype() == b.dtype(),
        "{LSTSQ}: Expected input and other to have the same dtype, but got input's dtype {} and \
         other's dtype {}",
        a.dtype(),
        b.dtype()
    );
    torch_check!(
        (0..=1).contains(&(a.dim() - b.dim())),
        "{LSTSQ}: input.dim() must be greater or equal to other.dim() and (input.dim() - \
         other.dim()) <= 1"
    );
    let is_vector = linalg_solve_is_vector_rhs(a, b);
    let b_matrix = if is_vector { ops::unsqueeze::call(b, -1)? } else { b.shallow_clone() };
    let (m, n) = (a.try_size(-2)?, a.try_size(-1)?);
    torch_check!(
        b_matrix.dim() >= 2 && m == b_matrix.try_size(-2)?,
        "{LSTSQ}: input.size(-2) should match other.size({})",
        if is_vector { -1 } else { -2 }
    );
    let real = a.dtype().to_real_value_type();
    check_same_device(LSTSQ, b, a, "other")?;
    let outputs = [
        (solution, a.dtype(), "solution"),
        (residuals, real, "residuals"),
        (rank, ScalarType::Long, "rank"),
        (singular_values, real, "singular_values"),
    ];
    for (out, dtype, name) in outputs {
        check_same_device(LSTSQ, out, a, name)?;
        check_linalg_compatible_dtype(LSTSQ, out.dtype(), dtype, name)?;
    }
    let driver = lstsq_driver(driver, a)?;
    let rcond = match rcond {
        Some(rcond) => rcond,
        None => get_epsilon(real)? * m.max(n) as f64,
    };

    let batch = batch_sizes(a);
    let columns = b_matrix.try_size(-1)?;
    let x_batch = infer_size(&batch, &batch_sizes(&b_matrix))?;
    let x = empty_column_major(&with_batch(&x_batch, &[m.max(n), columns]), a.options())?;
    if m == 0 {
        ops::zero_::call(&x)?;
    }
    ops::copy_::call(&ops::narrow::call(&x, -2, 0, m)?, &b_matrix, false)?;
    let work = empty_column_major(&with_batch(&x_batch, &[m, n]), a.options())?;
    ops::copy_::call(&work, a, false)?;
    // Each system gets a matrix of its own, whose rank and singular values then come several times.
    let k = m.min(n);
    let x_rank = driver.finds_rank().then(|| zeros(&x_batch, a, ScalarType::Long)).transpose()?;
    let x_values = driver
        .finds_singular_values()
        .then(|| zeros(&with_batch(&x_batch, &[k]), a, real))
        .transpose()?;
    let infos = zeros(&x_batch, a, INT)?;
    if m.max(n) != 0 && x_batch.iter().all(|length| *length != 0) {
        K::lstsq(&work, &x, x_rank.as_ref(), x_values.as_ref(), &infos, rcond, driver)?;
    }

    let first = |tensor: &Tensor, extra: usize| {
        let skipped = x_batch.len() - batch.len();
        let mut tensor = tensor.shallow_clone();
        for (dim, length) in x_batch.iter().enumerate() {
            let is_repeated = dim < skipped || batch[dim - skipped] != *length;
            if is_repeated {
                tensor = ops::narrow::call(&tensor, dim as i64, 0, 1)?;
            }
        }
        let sizes = tensor.sizes();
        let tail = &sizes[sizes.len() - extra..];
        ops::reshape::call(&tensor, &with_batch(&batch, tail))
    };
    if let Some(x_rank) = &x_rank {
        write_output(rank, &first(x_rank, 0)?)?;
    }
    if let Some(x_values) = &x_values {
        write_output(singular_values, &first(x_values, 1)?)?;
    }
    if m > n && driver != LstsqDriver::Gelsy {
        let has_full_rank = match &x_rank {
            Some(x_rank) if !a.is_meta() => {
                let is_full = ops::eq_scalar::call(x_rank, Scalar::Long(n))?;
                ops::all::call(&is_full)?.try_item()?.to::<bool>()?
            }
            _ => true,
        };
        if has_full_rank {
            let rest = ops::abs::call(&ops::narrow::call(&x, -2, n, m - n)?)?;
            let squares = ops::mul::call(&rest, &rest)?;
            let sums = ops::sum_dim_intlist::call(&squares, Some(&[-2]), false, None)?;
            write_output(residuals, &sums)?;
        }
    }
    let mut x = ops::narrow::call(&x, -2, 0, n)?;
    if m == 0 {
        ops::zero_::call(&x)?;
    }
    if is_vector {
        x = ops::squeeze_dim::call(&x, -1)?;
    }
    write_output(solution, &x)?;
    check_errors(&infos, LSTSQ, a)?;
    Ok((
        solution.shallow_clone(),
        residuals.shallow_clone(),
        rank.shallow_clone(),
        singular_values.shallow_clone(),
    ))
}

// LDL

pub fn linalg_ldl_factor_ex_shape(
    outputs: &mut StructuredOutputs,
    a: &Tensor,
    _hermitian: bool,
    _check: bool,
) -> Result<()> {
    square_check_inputs(a, "torch.linalg.ldl_factor_ex")?;
    check_floating_or_complex(a, "torch.linalg.ldl_factor_ex")?;
    let sizes = a.sizes();
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(0, &sizes, &strides, a.options())?;
    outputs.set_output_contiguous(1, &sizes[..sizes.len() - 1], with_dtype(a, INT))?;
    outputs.set_output_contiguous(2, &sizes[..sizes.len() - 2], with_dtype(a, INT))
}

pub fn linalg_ldl_factor_ex_out<K: LinalgKernels>(
    a: &Tensor,
    hermitian: bool,
    check: bool,
    ld: &Tensor,
    pivots: &Tensor,
    info: &Tensor,
) -> Result<()> {
    if a.numel() == 0 {
        ops::zero_::call(info)?;
        return Ok(());
    }
    ops::tril_out::call(a, 0, ld)?;
    K::ldl_factor(ld, pivots, info, hermitian)?;
    if check { check_errors(info, "torch.linalg.ldl_factor_ex", a) } else { Ok(()) }
}

pub fn linalg_ldl_factor_out(
    a: &Tensor,
    hermitian: bool,
    ld: &Tensor,
    pivots: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let info = empty(&[0], a, INT)?;
    ops::linalg_ldl_factor_ex_out::call(a, hermitian, false, ld, pivots, &info)?;
    check_errors(&info, "torch.linalg.ldl_factor", a)?;
    Ok((ld.shallow_clone(), pivots.shallow_clone()))
}

pub fn linalg_ldl_factor(a: &Tensor, hermitian: bool) -> Result<(Tensor, Tensor)> {
    let (ld, pivots, info) = ops::linalg_ldl_factor_ex::call(a, hermitian, false)?;
    check_errors(&info, "torch.linalg.ldl_factor", a)?;
    Ok((ld, pivots))
}

pub fn linalg_ldl_solve_shape(
    outputs: &mut StructuredOutputs,
    ld: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    _hermitian: bool,
) -> Result<()> {
    const NAME: &str = "torch.linalg.ldl_solve";
    square_check_inputs(ld, NAME)?;
    check_floating_or_complex(ld, NAME)?;
    torch_check!(
        b.dim() >= 2,
        "{NAME}: Expected B to have at least 2 dimensions, but it has {} dimensions instead",
        b.dim()
    );
    linear_solve_check_inputs(b, ld, NAME)?;
    let sizes = ld.sizes();
    torch_check!(
        sizes[..sizes.len() - 1] == *pivots.sizes(),
        "{NAME}: Expected LD.shape[:-1] and pivots.shape to be the same, but got pivots with shape \
         {:?} instead",
        pivots.sizes()
    );
    torch_check!(
        pivots.dtype().is_integral_type(false),
        "{NAME}: Expected pivots to be integers. Got {}",
        pivots.dtype()
    );
    let (sizes, _) = linalg_broadcast_batch_sizes(b, ld)?;
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(0, &sizes, &strides, b.options())
}

pub fn linalg_ldl_solve_out<K: LinalgKernels>(
    ld: &Tensor,
    pivots: &Tensor,
    b: &Tensor,
    hermitian: bool,
    result: &Tensor,
) -> Result<()> {
    if ld.numel() == 0 || pivots.numel() == 0 || result.numel() == 0 {
        return Ok(());
    }
    ops::copy_::call(result, b, false)?;
    let batch = batch_sizes(result);
    let n = ld.try_size(-1)?;
    let ld = expand_size(ld, &with_batch(&batch, &[n, n]))?;
    let pivots = ops::to_dtype::call(pivots, INT, false, false, None)?;
    let pivots = expand_size(&pivots, &with_batch(&batch, &[n]))?;
    K::ldl_solve(&ld, &pivots, result, hermitian)
}

// Products of vectors

fn check_vecdot(x: &Tensor, y: &Tensor) -> Result<()> {
    check_floating_or_complex(x, "linalg.vecdot")?;
    torch_check!(
        x.dtype() == y.dtype(),
        "linalg.vecdot: Expected x and y to have the same dtype, but found x of type {} and y of \
         type {} instead",
        x.dtype(),
        y.dtype()
    );
    Ok(())
}

pub fn linalg_vecdot(x: &Tensor, y: &Tensor, dim: i64) -> Result<Tensor> {
    check_vecdot(x, y)?;
    if x.dim() == 1 && y.dim() == 1 {
        return ops::vdot::call(x, y);
    }
    ops::sum_dim_intlist::call(&ops::mul::call(&conj(x)?, y)?, Some(&[dim]), false, None)
}

pub fn linalg_vecdot_out(x: &Tensor, y: &Tensor, dim: i64, out: &Tensor) -> Result<Tensor> {
    check_vecdot(x, y)?;
    torch_check!(
        out.dtype() == x.dtype(),
        "linalg.vecdot: Expected out of dtype{} but found {}",
        x.dtype(),
        out.dtype()
    );
    check_same_device("linalg.vecdot", x, out, "result")?;
    if x.dim() == 1 && y.dim() == 1 {
        return ops::vdot_out::call(x, y, out);
    }
    ops::sum_intlist_out::call(&ops::mul::call(&conj(x)?, y)?, Some(&[dim]), false, None, out)
}

pub fn linalg_vander(x: &Tensor, n: Option<i64>) -> Result<Tensor> {
    let dtype = x.dtype();
    torch_check!(
        is_lapack_type(dtype) || dtype.is_integral_type(false),
        "linalg.vander supports floating point, complex, and integer tensors, but got {dtype}"
    );
    let x = if x.dim() == 0 { ops::unsqueeze::call(x, -1)? } else { x.shallow_clone() };
    let mut sizes = x.sizes();
    let n = n.unwrap_or(sizes[sizes.len() - 1]);
    torch_check!(n > 1, "N must be greater than 1.");
    sizes.push(n - 1);
    let powers = ops::expand::call(&ops::unsqueeze::call(&x, -1)?, &sizes, false)?;
    let powers = ops::cumprod::call(&powers, -1, None)?;
    *sizes.last_mut().expect("it was just added") = 1;
    let ones = ops::ones::call(&sizes, Some(powers.dtype()), None, Some(powers.device()), None)?;
    ops::cat::call(&[ones, powers], -1)
}

/// `_may_require_fw_or_bw_grad`: whether a gradient of the result may be wanted.
fn may_require_grad(a: &Tensor) -> bool {
    (GradMode::is_enabled() && a.requires_grad())
        || (has_variable_hooks()
            && get_variable_hooks().is_ok_and(|hooks| hooks.has_forward_grad(a)))
}
