// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/LinearAlgebra.h (missing: linalg_vector_norm_scalar_type)
//   partial aten/src/ATen/native/LinearAlgebra.cpp (missing: operators outside selection.rs)
//   merged  aten/src/ATen/native/LinearAlgebraUtils.h
//   partial aten/src/ATen/native/Blas.cpp (missing: gemv, dot_impl, vdot, scaled_dot_product_attention math)

//! Products of matrices and vectors, and vector norms.

use crate::expand_utils::{expand_size, infer_size};
use crate::native::reduce_ops_utils::{
    make_dim_mask, make_reduction, shape_from_dim_mask, with_dtype,
};
use crate::native::resize::resize_output;
use crate::{StructuredOutputs, Tensor, TensorIterator, ops};
use torch2rust_c10::{DimVector, GradMode, MemoryFormat, Result, Scalar, ScalarType, torch_check};

fn check_can_multiply(mat1: &Tensor, mat2: &Tensor) -> Result<[i64; 2]> {
    let (sizes1, sizes2) = (mat1.sizes(), mat2.sizes());
    torch_check!(sizes1.len() == 2, "mat1 must be a matrix, got {}-D tensor", sizes1.len());
    torch_check!(sizes2.len() == 2, "mat2 must be a matrix, got {}-D tensor", sizes2.len());
    torch_check!(
        sizes1[1] == sizes2[0],
        "mat1 and mat2 shapes cannot be multiplied ({}x{} and {}x{})",
        sizes1[0],
        sizes1[1],
        sizes2[0],
        sizes2[1]
    );
    Ok([sizes1[0], sizes2[1]])
}

fn check_same_dtype((a, a_name): (&Tensor, &str), (b, b_name): (&Tensor, &str)) -> Result<()> {
    torch_check!(
        a.dtype() == b.dtype(),
        "{a_name} and {b_name} must have the same dtype, but got {} and {}",
        a.dtype(),
        b.dtype()
    );
    Ok(())
}

/// Kernels see tensors of one device only.
fn check_same_device(tensors: &[&Tensor]) -> Result<()> {
    for tensor in &tensors[1..] {
        torch_check!(
            tensor.device() == tensors[0].device(),
            "Expected all tensors to be on the same device, but found at least two devices, {} and \
             {}!",
            tensors[0].device(),
            tensor.device()
        );
    }
    Ok(())
}

pub fn addmm_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    mat1: &Tensor,
    mat2: &Tensor,
    _beta: Scalar,
    _alpha: Scalar,
) -> Result<()> {
    check_same_dtype((self_, "self"), (mat2, "mat2"))?;
    check_same_dtype((mat1, "mat1"), (mat2, "mat2"))?;
    check_same_device(&[self_, mat1, mat2])?;
    let sizes = check_can_multiply(mat1, mat2)?;
    outputs.set_output_raw_strided(0, &sizes, None, mat1.options())
}

pub fn mm_shape(outputs: &mut StructuredOutputs, self_: &Tensor, mat2: &Tensor) -> Result<()> {
    let sizes = check_can_multiply(self_, mat2)?;
    check_same_device(&[self_, mat2])?;
    outputs.set_output_raw_strided(0, &sizes, None, self_.options())
}

fn batch_shape(
    outputs: &mut StructuredOutputs,
    batch1: &Tensor,
    batch2: &Tensor,
) -> Result<[i64; 3]> {
    let (sizes1, sizes2) = (batch1.sizes(), batch2.sizes());
    torch_check!(sizes1.len() == 3, "batch1 must be a 3D tensor");
    torch_check!(sizes2.len() == 3, "batch2 must be a 3D tensor");
    torch_check!(
        sizes2[0] == sizes1[0] && sizes2[1] == sizes1[2],
        "Expected size for first two dimensions of batch2 tensor to be: [{}, {}] but got: [{}, {}].",
        sizes1[0],
        sizes1[2],
        sizes2[0],
        sizes2[1]
    );
    check_same_device(&[batch1, batch2])?;
    let sizes = [sizes1[0], sizes1[1], sizes2[2]];
    outputs.set_output_raw_strided(0, &sizes, None, batch2.options())?;
    Ok(sizes)
}

pub fn bmm_shape(outputs: &mut StructuredOutputs, self_: &Tensor, mat2: &Tensor) -> Result<()> {
    batch_shape(outputs, self_, mat2).map(|_| ())
}

/// Unlike the original, this does not copy `self` into the output already; the kernel does, with
/// `beta`.
pub fn baddbmm_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    _beta: Scalar,
    _alpha: Scalar,
) -> Result<()> {
    let expected = [batch1.try_size(0)?, batch1.try_size(1)?, batch2.try_size(2)?];
    let expanded = expand_size(self_, &expected)?;
    torch_check!(
        self_.dtype() == batch1.dtype(),
        "Input dtypes must be the same, got: input {}, batch1: {}, batch2: {}",
        self_.dtype(),
        batch1.dtype(),
        batch2.dtype()
    );
    check_same_device(&[self_, batch1])?;
    let sizes = batch_shape(outputs, batch1, batch2)?;
    torch_check!(
        *expanded.sizes() == sizes,
        "Expected an input tensor shape with shape {sizes:?} but got shape: {:?}",
        self_.sizes()
    );
    Ok(())
}

pub fn addmv_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    mat: &Tensor,
    vec: &Tensor,
    _beta: Scalar,
    _alpha: Scalar,
) -> Result<()> {
    torch_check!(
        mat.dim() == 2 && vec.dim() == 1 && self_.dim() <= 1,
        "vector + matrix @ vector expected, got {}, {}, {}",
        self_.dim(),
        mat.dim(),
        vec.dim()
    );
    let sizes = mat.sizes();
    let fits = sizes[1] == vec.numel() && (sizes[0] == self_.numel() || self_.numel() == 1);
    torch_check!(
        fits,
        "size mismatch, got input ({}), mat ({}x{}), vec ({})",
        self_.try_size(0)?,
        sizes[0],
        sizes[1],
        vec.numel()
    );
    torch_check!(
        self_.dtype() == mat.dtype() && mat.dtype() == vec.dtype(),
        "addmv input tensors must have the same dtype, but got {}, {}, and {}",
        self_.dtype(),
        mat.dtype(),
        vec.dtype()
    );
    check_same_device(&[self_, mat, vec])?;
    outputs.set_output_raw_strided(0, &sizes[..1], None, vec.options())
}

pub fn mv(self_: &Tensor, vec: &Tensor) -> Result<Tensor> {
    let (dtype, device) = (Some(vec.dtype()), Some(vec.device()));
    let result = ops::empty::call(&[self_.try_size(0)?], dtype, None, device, None, None)?;
    ops::addmv_::call(&result, self_, vec, Scalar::Long(0), Scalar::Long(1))
}

pub fn mv_out(self_: &Tensor, vec: &Tensor, out: &Tensor) -> Result<Tensor> {
    // `out` cannot be the tensor that `addmv` adds to, because it may still have another shape. What
    // is in that tensor does not matter.
    let (dtype, device) = (Some(vec.dtype()), Some(vec.device()));
    let addend = ops::empty::call(&[self_.try_size(0)?], dtype, None, device, None, None)?;
    ops::addmv_out::call(&addend, self_, vec, Scalar::Long(0), Scalar::Long(1), out)
}

/// `dot` with the kernel of a backend, which gets the two vectors of the same length and the output.
pub fn dot(
    self_: &Tensor,
    tensor: &Tensor,
    kernel: impl FnOnce(&Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    torch_check!(
        self_.dim() == 1 && tensor.dim() == 1,
        "1D tensors expected, but got {}D and {}D tensors",
        self_.dim(),
        tensor.dim()
    );
    torch_check!(
        self_.dtype() == tensor.dtype(),
        "dot : expected both vectors to have same dtype, but found {} and {}",
        self_.dtype(),
        tensor.dtype()
    );
    torch_check!(
        self_.numel() == tensor.numel(),
        "inconsistent tensor size, expected tensor [{}] and src [{}] to have the same number of \
         elements, but got {} and {} elements respectively",
        self_.numel(),
        tensor.numel(),
        self_.numel(),
        tensor.numel()
    );
    check_same_device(&[self_, tensor])?;
    let (dtype, device) = (Some(self_.dtype()), Some(self_.device()));
    let result = ops::empty::call(&[], dtype, None, device, None, None)?;
    kernel(self_, tensor, &result)?;
    Ok(result)
}

pub fn dot_out(self_: &Tensor, tensor: &Tensor, out: &Tensor) -> Result<Tensor> {
    torch_check!(
        out.device() == self_.device() && self_.device() == tensor.device(),
        "dot: Expected the output and input tensors to be on the same device, but got the output \
         tensor on {}, the 'input' tensor on {}, and the 'other' tensor on {}",
        out.device(),
        self_.device(),
        tensor.device()
    );
    resize_output(out, &[])?;
    torch_check!(
        out.dtype() == self_.dtype(),
        "result dtype {} does not match input dtype {}",
        out.dtype(),
        self_.dtype()
    );
    ops::fill_::call(out, &ops::dot::call(self_, tensor)?)
}

fn outer_inputs(self_: &Tensor, vec2: &Tensor) -> Result<Tensor> {
    for (tensor, name) in [(self_, "self"), (vec2, "vec2")] {
        torch_check!(
            tensor.dim() == 1,
            "outer: Expected 1-D argument {name}, but got {}-D",
            tensor.dim()
        );
    }
    ops::reshape::call(self_, &[self_.numel(), 1])
}

pub fn outer(self_: &Tensor, vec2: &Tensor) -> Result<Tensor> {
    ops::mul::call(&outer_inputs(self_, vec2)?, vec2)
}

pub fn outer_out(self_: &Tensor, vec2: &Tensor, out: &Tensor) -> Result<Tensor> {
    ops::mul_out::call(&outer_inputs(self_, vec2)?, vec2, out)
}

/// `t.mT()`: exchanges the last two dimensions.
fn transpose_matrix(tensor: &Tensor) -> Result<Tensor> {
    ops::transpose::call(tensor, -2, -1)
}

/// Whether to join the batch dimensions of the larger tensor with its rows, so that one product of
/// matrices is enough. That is possible when the smaller tensor has no batch dimensions.
fn should_fold(tensor1: &Tensor, tensor2: &Tensor, has_out: bool) -> Result<bool> {
    let is_first_larger = tensor1.dim() >= tensor2.dim();
    let (larger, smaller) = if is_first_larger {
        (tensor1.shallow_clone(), tensor2)
    } else {
        (transpose_matrix(tensor2)?, tensor1)
    };
    if larger.dim() < 3 || smaller.dim() > 2 {
        return Ok(false);
    }
    // The gradient of the smaller tensor would otherwise be summed over a large expanded one.
    if smaller.requires_grad() && !has_out {
        return Ok(true);
    }
    // Folding a product with the smaller matrix on the left needs a transposition of the result.
    if tensor1.dim() == 2 {
        return Ok(false);
    }
    if larger.numel() == 0 {
        return Ok(true);
    }
    // Not when it would copy the larger tensor.
    let (sizes, strides) = (larger.sizes(), larger.strides());
    Ok((0..sizes.len() - 2).all(|i| strides[i] == strides[i + 1] * sizes[i + 1]))
}

pub fn matmul(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    matmul_impl(None, self_, other)
}

pub fn matmul_out(self_: &Tensor, other: &Tensor, out: &Tensor) -> Result<Tensor> {
    matmul_impl(Some(out), self_, other)
}

fn matmul_impl(out: Option<&Tensor>, tensor1: &Tensor, tensor2: &Tensor) -> Result<Tensor> {
    let (dim1, dim2) = (tensor1.dim(), tensor2.dim());
    torch_check!(
        dim1 != 0 && dim2 != 0,
        "both arguments to matmul need to be at least 1D, but they are {dim1}D and {dim2}D"
    );
    if let Some(out) = out {
        let needs_grad = tensor1.requires_grad() || tensor2.requires_grad() || out.requires_grad();
        torch_check!(
            !(needs_grad && GradMode::is_enabled()),
            "matmul(): functions with out=... arguments don't support automatic differentiation, but \
             one of the arguments requires grad."
        );
    }
    match (dim1, dim2) {
        (1, 1) => match out {
            Some(out) => ops::dot_out::call(tensor1, tensor2, out),
            None => ops::dot::call(tensor1, tensor2),
        },
        (2, 1) => match out {
            Some(out) => ops::mv_out::call(tensor1, tensor2, out),
            None => ops::mv::call(tensor1, tensor2),
        },
        (1, 2) => {
            let row = ops::unsqueeze::call(tensor1, 0)?;
            let result = match out {
                Some(out) => ops::mm_out::call(&row, tensor2, out)?,
                None => ops::mm::call(&row, tensor2)?,
            };
            ops::squeeze__dim::call(&result, 0)
        }
        (2, 2) => match out {
            Some(out) => ops::mm_out::call(tensor1, tensor2, out),
            None => ops::mm::call(tensor1, tensor2),
        },
        _ if should_fold(tensor1, tensor2, out.is_some())? => folded_matmul(out, tensor1, tensor2),
        _ => batched_matmul(out, tensor1, tensor2),
    }
}

fn folded_matmul(out: Option<&Tensor>, tensor1: &Tensor, tensor2: &Tensor) -> Result<Tensor> {
    let transpose = tensor2.dim() > tensor1.dim();
    let (t1, t2) = if transpose {
        let t2 = if tensor1.dim() == 2 { ops::t::call(tensor1)? } else { tensor1.shallow_clone() };
        (transpose_matrix(tensor2)?, t2)
    } else {
        (tensor1.shallow_clone(), tensor2.shallow_clone())
    };
    let mut output_shape = t1.sizes();
    let columns = output_shape.pop().unwrap_or(1);
    let folded: i64 = output_shape.iter().product();
    let is_matrix = t2.dim() == 2;
    if is_matrix {
        output_shape.push(t2.try_size(1)?);
    }
    let t1 = ops::reshape::call(&t1, &[folded, columns])?;
    let Some(out) = out else {
        let product = if is_matrix { ops::mm::call(&t1, &t2)? } else { ops::mv::call(&t1, &t2)? };
        let output = ops::_unsafe_view::call(&product, &output_shape)?;
        // The result has the memory layout of a product, not that of a transposed one.
        return if transpose && is_matrix {
            ops::contiguous::call(&transpose_matrix(&output)?, MemoryFormat::Contiguous)
        } else {
            Ok(output)
        };
    };
    resize_output(out, &output_shape)?;
    let reshaped = if is_matrix {
        let reshaped = ops::reshape::call(out, &[folded, t2.try_size(1)?])?;
        ops::mm_out::call(&t1, &t2, &reshaped)?
    } else {
        ops::mv_out::call(&t1, &t2, &ops::reshape::call(out, &[folded])?)?
    };
    copy_back(out, &reshaped)
}

/// `out` could not be reshaped without a copy, so the result is in that copy. The original forgets to
/// restore the shape here and then fails to copy.
fn copy_back(out: &Tensor, reshaped: &Tensor) -> Result<Tensor> {
    if !reshaped.is_alias_of(out) {
        ops::copy_::call(out, &ops::view::call(reshaped, &out.sizes())?, false)?;
    }
    Ok(out.shallow_clone())
}

fn batched_matmul(out: Option<&Tensor>, tensor1: &Tensor, tensor2: &Tensor) -> Result<Tensor> {
    let (sizes1, sizes2) = (tensor1.sizes(), tensor2.sizes());
    let (dim1, dim2) = (sizes1.len(), sizes2.len());
    let n = if dim1 > 1 { sizes1[dim1 - 2] } else { 1 };
    let m1 = sizes1[dim1 - 1];
    let m2 = if dim2 > 1 { sizes2[dim2 - 2] } else { sizes2[0] };
    let p = if dim2 > 1 { sizes2[dim2 - 1] } else { 1 };
    let batch1 = &sizes1[..dim1.saturating_sub(2)];
    let batch2 = &sizes2[..dim2.saturating_sub(2)];

    // Expanding a tensor that needs a gradient would make its gradient large.
    if dim1 == 3 && dim2 == 3 && batch1[0] != batch2[0] {
        if batch1[0] == 1 && tensor1.requires_grad() {
            return matmul_impl(out, &ops::squeeze_dim::call(tensor1, 0)?, tensor2);
        }
        if batch2[0] == 1 && tensor2.requires_grad() {
            return matmul_impl(out, tensor1, &ops::squeeze_dim::call(tensor2, 0)?);
        }
    }

    let mut output_shape = infer_size(batch1, batch2)?;
    let batches: i64 = output_shape.iter().product();
    let expand = |tensor: &Tensor, matrix: &[i64], flat: &[i64]| {
        let sizes: DimVector = output_shape.iter().chain(matrix).copied().collect();
        ops::reshape::call(&ops::expand::call(tensor, &sizes, false)?, flat)
    };
    let expanded1 = expand(tensor1, &[n, m1], &[batches, n, m1])?;
    let is_vector = dim2 == 1;
    let expanded2 = if is_vector {
        ops::unsqueeze::call(&expand(tensor2, &[m2], &[batches, m2])?, 2)?
    } else {
        expand(tensor2, &[m2, p], &[batches, m2, p])?
    };
    if dim1 > 1 {
        output_shape.push(n);
    }
    if dim2 > 1 {
        output_shape.push(p);
    }
    let Some(out) = out else {
        let mut product = ops::bmm::call(&expanded1, &expanded2)?;
        if is_vector {
            product = ops::squeeze_dim::call(&product, -1)?;
        }
        return ops::_unsafe_view::call(&product, &output_shape);
    };
    resize_output(out, &output_shape)?;
    let reshaped = ops::reshape::call(out, &[batches, n, p])?;
    ops::bmm_out::call(&expanded1, &expanded2, &reshaped)?;
    copy_back(out, &reshaped)
}

pub fn linalg_vector_norm_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    ord: Scalar,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<()> {
    let own = self_.dtype();
    torch_check!(
        own.is_floating_type() || own.is_complex_type(),
        "linalg.vector_norm: Expected a floating point or complex tensor as input. Got {own}"
    );
    torch_check!(
        !ord.is_complex(),
        "linalg.vector_norm: Expected a non-complex scalar as the order of norm."
    );
    let order: f64 = ord.to()?;
    let dims = dim.unwrap_or(&[]);
    if self_.numel() == 0 && (order < 0.0 || order == f64::INFINITY) {
        torch_check!(
            !dims.is_empty(),
            "linalg.vector_norm cannot compute the {order} norm on an empty tensor because the \
             operation does not have an identity"
        );
        for dim in dims {
            torch_check!(
                self_.try_size(*dim)? != 0,
                "linalg.vector_norm cannot compute the {order} norm on the dimension {dim} because \
                 this dimension is empty and the operation does not have an identity"
            );
        }
    }
    if let Some(dtype) = dtype {
        torch_check!(
            dtype.is_floating_type() || dtype.is_complex_type(),
            "linalg.vector_norm: dtype should be floating point or complex. Got {dtype}"
        );
        torch_check!(
            own.is_complex_type() == dtype.is_complex_type(),
            "linalg.vector_norm: dtype should be {} for {} inputs. Got {dtype}",
            if own.is_complex_type() { "complex" } else { "real" },
            if own.is_complex_type() { "complex" } else { "real" }
        );
        let promoted = torch2rust_c10::promote_types(own, dtype)?;
        torch_check!(
            promoted == dtype,
            "linalg.vector_norm: the dtype of the input ({own}) should be convertible without \
             narrowing to the specified dtype ({dtype})"
        );
    }
    let mask = make_dim_mask(Some(dims), self_.dim(), false)?;
    let shape = shape_from_dim_mask(self_, mask, keepdim);
    let result = dtype.unwrap_or(own).to_real_value_type();
    outputs.set_output_raw_strided(0, &shape, None, with_dtype(self_, result))
}

/// `linalg_vector_norm.out` with the kernel of a backend, which gets the iterator and the order.
pub fn linalg_vector_norm_out(
    self_: &Tensor,
    ord: Scalar,
    dim: Option<&[i64]>,
    keepdim: bool,
    out: &Tensor,
    kernel: impl FnOnce(&mut TensorIterator, f64) -> Result<()>,
) -> Result<()> {
    if self_.is_complex() {
        let absolute = self_.try_to(out.dtype().to_complex_type()?)?.try_abs()?;
        return linalg_vector_norm_out(&absolute, ord, dim, keepdim, out, kernel);
    }
    let order: f64 = ord.to()?;
    let mut iter = make_reduction(self_, out, dim, keepdim, out.dtype())?;
    if iter.numel() == 0 {
        // Whatever has no identity was refused by the shape function.
        ops::zero_::call(out)?;
        return Ok(());
    }
    iter.run(|iter| kernel(iter, order))
}

/// The input of `addmm`, `baddbmm` and `addmv` in the shape of the result, for their kernels.
pub fn expand_addend(self_: &Tensor, out: &Tensor) -> Result<Tensor> {
    expand_size(self_, &out.sizes())
}

macro_rules! check_frobenius {
    ($x:expr, $dim:expr) => {{
        if !$x.device().is_mps() {
            torch2rust_c10::torch_warn_once!("at::frobenius_norm is deprecated and it is just left for JIT compatibility. It will be removed in a future PyTorch release. Please use `linalg.vector_norm(A, 2., dim, keepdim)` instead");
        }
        torch_check!($dim.len() <= 2, "Expected at most 2 dimensions, but got {} dimensions instead.", $dim.len());
    }};
}

pub fn frobenius_norm(x: &Tensor, dim: &[i64], keepdim: bool) -> Result<Tensor> {
    check_frobenius!(x, dim);
    ops::norm_scalaropt_dim::call(x, Some(2.0.into()), dim, keepdim)
}

pub fn frobenius_norm_out(x: &Tensor, dim: &[i64], keepdim: bool, out: &Tensor) -> Result<Tensor> {
    check_frobenius!(x, dim);
    ops::norm_out::call(x, Some(2.0.into()), dim, keepdim, out)
}
