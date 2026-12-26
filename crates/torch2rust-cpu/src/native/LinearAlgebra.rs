// SPDX-License-Identifier: BSD-3-Clause

//! The kernels of the products of matrices and vectors. The other half of
//! `aten/src/ATen/native/LinearAlgebra.cpp` and `Blas.cpp` is in `torch2rust-aten`.
//!
//! They give the matrices with their strides to [`crate::gemm`], which reads them in place. The
//! original copies operands that BLAS cannot read, and has loops of its own for small matrices.

use crate::gemm::{BatchMut, BatchRef, MatMut, MatRef, Numeric, bmm, gemm};
use torch2rust_aten::native::linear_algebra::expand_addend;
use torch2rust_aten::{KernelOperands, Tensor, at_dispatch_all_types, ops};
use torch2rust_c10::{Access, MemoryFormat, Result, Scalar, TensorMeta, torch_check};

/// The operand itself, or a copy if it shares its memory with the output.
fn apart_from(out: &Tensor, operand: &Tensor) -> Result<Tensor> {
    if operand.is_alias_of(out) {
        return ops::clone::call(operand, Some(MemoryFormat::Contiguous));
    }
    Ok(operand.shallow_clone())
}

/// Writes the addend to the output, if it counts.
fn copy_addend(self_: &Tensor, beta: Scalar, out: &Tensor) -> Result<()> {
    if !beta.equal(0.0) && !self_.is_same(out) {
        ops::copy_::call(out, &expand_addend(self_, out)?, false)?;
    }
    Ok(())
}

/// Writes an addend that is a single row, such as the bias of a linear layer, to every row of the output.
/// Returns whether it did. [`copy_addend`] would take longer than the product of small matrices.
fn copy_row(row: &Tensor, beta: Scalar, out: &Tensor) -> Result<bool> {
    let operands = KernelOperands::new([(out, Access::Write), (row, Access::Read)]);
    let (to, from) = (operands.meta(0), operands.meta(1));
    let is_contiguous = |meta: &TensorMeta| meta.is_contiguous(MemoryFormat::Contiguous);
    let is_row = to.dim() == 2 && from.dim() == 1 && to.sizes()[1] == from.sizes()[0];
    let is_simple = to.dtype() == from.dtype() && is_contiguous(to) && is_contiguous(from);
    if beta.equal(0.0) || !is_row || !is_simple || to.is_empty() || row.is_alias_of(out) {
        return Ok(false);
    }
    let locked = operands.lock()?;
    let row_bytes = from.sizes()[0] as usize * from.itemsize();
    let (to, from) = (locked.ptr(0).get(), locked.ptr(1).get().cast_const());
    for i in 0..operands.meta(0).sizes()[0] as usize {
        // SAFETY: the operands are locked and lie in different storages. Both are contiguous, so that
        // each row of the output has as many bytes as `row`.
        unsafe { to.add(i * row_bytes).copy_from_nonoverlapping(from, row_bytes) };
    }
    Ok(true)
}

/// The last two dimensions of an operand as a matrix, or a vector as a matrix with one column.
///
/// # Safety
/// The matrix is used only while the operands are locked.
unsafe fn matrix<'a, T>(locked: &crate::native::cpu::opmath::MathOperands<'_>, arg: usize, is_vector: bool) -> MatRef<'a, T> {
    let meta = locked.meta(arg);
    let (sizes, strides) = (meta.sizes(), meta.strides());
    let rank = sizes.len();
    let (rows, columns, row_stride, column_stride) = if is_vector {
        (sizes[0], 1, strides[0], 1)
    } else {
        (sizes[rank - 2], sizes[rank - 1], strides[rank - 2], strides[rank - 1])
    };
    // SAFETY: the operands are locked, and locking has checked that the elements are in their
    // storages.
    unsafe {
        MatRef::from_raw(
            locked.ptr(arg).get().cast_const().cast(),
            rows as usize,
            columns as usize,
            row_stride as isize,
            column_stride as isize,
        )
    }
}

/// `out = beta * out`, which is left when the matrices have no inner dimension. This works for types that the
/// products do not have, such as `bool`.
fn scale(beta: Scalar, out: &Tensor) -> Result<()> {
    if beta.equal(0.0) {
        ops::zero_::call(out)?;
    } else {
        ops::mul__scalar::call(out, beta)?;
    }
    Ok(())
}

/// `out = beta * out + alpha * a @ b` for two matrices, or for a matrix and a vector.
fn product(
    a: &Tensor,
    b: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    out: &Tensor,
    name: &str,
) -> Result<()> {
    if out.numel() == 0 {
        return Ok(());
    }
    if a.numel() == 0 {
        return scale(beta, out);
    }
    // MatMut requires distinct addresses even for a non-dense output.
    // A stride-zero view is rejected by copy_, as by the original.
    if !super::cpu::loops::separate_elements(&out.meta()) {
        let temporary = ops::clone::call(out, Some(MemoryFormat::Contiguous))?;
        product(a, b, beta, alpha, &temporary, name)?;
        return ops::copy_::call(out, &temporary, false).map(|_| ());
    }
    let (a, b) = (apart_from(out, a)?, apart_from(out, b)?);
    let operands = [(out, Access::Write), (&a, Access::Read), (&b, Access::Read)];
    let operands = KernelOperands::new(operands);
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    // The kernels read all operands as elements of one type.
    let dtype = operands.meta(0).dtype();
    for arg in [1, 2] {
        let own = operands.meta(arg).dtype();
        torch_check!(own == dtype, "expected scalar type {dtype} but found {own}");
    }
    let is_vector = operands.meta(2).dim() == 1;
    let is_batch = operands.meta(0).dim() == 3;
    at_dispatch_all_types!(crate::native::cpu::opmath::dtype(operands.meta(0).dtype()), name, T => {
        let (alpha, beta): (T, T) = (alpha.to()?, beta.to()?);
        // SAFETY: `locked` lives until the end of this block. The output shares no memory with the
        // others, and the layout check above proves its elements lie apart.
        unsafe {
            let [c, a, b] = [
                matrix::<T>(&locked, 0, is_vector),
                matrix::<T>(&locked, 1, false),
                matrix::<T>(&locked, 2, is_vector),
            ];
            let c = MatMut::from_raw(
                c.as_ptr().cast_mut(), c.rows(), c.columns(), c.row_stride(), c.column_stride(),
            );
            if is_batch {
                let count = operands.meta(0).sizes()[0] as usize;
                let stride = |arg: usize| operands.meta(arg).strides()[0] as isize;
                return bmm(
                    alpha,
                    BatchRef::from_raw(a, count, stride(1)),
                    BatchRef::from_raw(b, count, stride(2)),
                    beta,
                    BatchMut::from_raw(c, count, stride(0)),
                );
            }
            gemm(alpha, a, b, beta, c)
        }
    })
}

pub fn mm_out_cpu(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    let (a_dtype, b_dtype) = (a.dtype(), b.dtype());
    torch_check!(
        a_dtype == b_dtype,
        "expected m1 and m2 to have the same dtype, but got: {a_dtype} != {b_dtype}"
    );
    product(a, b, Scalar::Long(0), Scalar::Long(1), out, "addmm_impl_cpu_")
}

pub fn addmm_out_cpu(
    self_: &Tensor,
    a: &Tensor,
    b: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    out: &Tensor,
) -> Result<()> {
    let (a, b) = (apart_from(out, a)?, apart_from(out, b)?);
    if !copy_row(self_, beta, out)? {
        copy_addend(self_, beta, out)?;
    }
    product(&a, &b, beta, alpha, out, "addmm_impl_cpu_")
}

pub fn bmm_out_cpu(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    product(a, b, Scalar::Long(0), Scalar::Long(1), out, "bmm")
}

pub fn baddbmm_out_cpu(
    self_: &Tensor,
    a: &Tensor,
    b: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    out: &Tensor,
) -> Result<()> {
    let (a, b) = (apart_from(out, a)?, apart_from(out, b)?);
    copy_addend(self_, beta, out)?;
    product(&a, &b, beta, alpha, out, "baddbmm")
}

pub fn addmv_out_cpu(
    self_: &Tensor,
    a: &Tensor,
    b: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    out: &Tensor,
) -> Result<()> {
    let (a, b) = (apart_from(out, a)?, apart_from(out, b)?);
    copy_addend(self_, beta, out)?;
    if a.numel() == 0 && !beta.equal(0.0) {
        // Here the factor first gets the type of the output, so that 0.5 is true for `bool`.
        let beta = ops::scalar_tensor::call(beta, Some(out.dtype()), None, None, None)?;
        return ops::mul_::call(out, &beta).map(|_| ());
    }
    product(&a, &b, beta, alpha, out, "addmv_impl_cpu")
}

pub fn dot_kernel(a: &Tensor, b: &Tensor, out: &Tensor) -> Result<()> {
    let operands = [(out, Access::Write), (a, Access::Read), (b, Access::Read)];
    let operands = KernelOperands::new(operands);
    let locked = crate::native::cpu::opmath::MathOperands::lock(&operands)?;
    at_dispatch_all_types!(crate::native::cpu::opmath::dtype(operands.meta(0).dtype()), "dot", T => {
        // SAFETY: as in `product`. The output is a new tensor with one element.
        unsafe {
            let (a, b) = (matrix::<T>(&locked, 1, true), matrix::<T>(&locked, 2, true));
            let c = MatMut::from_raw(locked.ptr(0).get().cast::<T>(), 1, 1, 1, 1);
            gemm(<T as Numeric>::ONE, a.t(), b, <T as Numeric>::ZERO, c)
        }
    })
}
