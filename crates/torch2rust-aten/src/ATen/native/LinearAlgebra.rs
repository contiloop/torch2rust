// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/LinearAlgebra.h (missing: linalg_vector_norm_scalar_type)
//   partial aten/src/ATen/native/LinearAlgebra.cpp (missing: _convert_weight_to_int4pack, _weight_int4pack_mm, _weight_int8pack_mm, _dyn_quant_pack_4bit_weight, _dyn_quant_matmul_4bit)
//   partial aten/src/ATen/native/Blas.cpp (missing: gemv, dot_impl, scaled_dot_product_attention math)

//! Products of matrices and vectors, norms, determinants, powers and exponentials of matrices.

use super::linear_algebra_utils::*;
use crate::expand_utils::{expand_size, infer_size};
use crate::native::reduce_ops_utils::{
    make_dim_mask, make_reduction, shape_from_dim_mask, with_dtype,
};
use crate::native::resize::resize_output;
use crate::{StructuredOutputs, Tensor, TensorIterator, TensorIteratorConfig, ops};
use torch2rust_c10::{
    Complex, DimVector, GradMode, MemoryFormat, Result, Scalar, ScalarType, maybe_wrap_dim,
    promote_types, torch_check, torch_warn_once,
};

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
fn check_one_device(tensors: &[&Tensor]) -> Result<()> {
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
    check_one_device(&[self_, mat1, mat2])?;
    let sizes = check_can_multiply(mat1, mat2)?;
    outputs.set_output_raw_strided(0, &sizes, None, mat1.options())
}

pub fn mm_shape(outputs: &mut StructuredOutputs, self_: &Tensor, mat2: &Tensor) -> Result<()> {
    let sizes = check_can_multiply(self_, mat2)?;
    check_one_device(&[self_, mat2])?;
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
    check_one_device(&[batch1, batch2])?;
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
    check_one_device(&[self_, batch1])?;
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
    check_one_device(&[self_, mat, vec])?;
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

/// `vdot`, which conjugates the first vector, with the kernel of `dot`.
pub fn vdot(
    self_: &Tensor,
    other: &Tensor,
    kernel: impl FnOnce(&Tensor, &Tensor, &Tensor) -> Result<()>,
) -> Result<Tensor> {
    dot(&ops::resolve_conj::call(&conj(self_)?)?, other, kernel)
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
    check_one_device(&[self_, tensor])?;
    let (dtype, device) = (Some(self_.dtype()), Some(self_.device()));
    let result = ops::empty::call(&[], dtype, None, device, None, None)?;
    kernel(self_, tensor, &result)?;
    Ok(result)
}

fn check_dot_output(name: &str, self_: &Tensor, tensor: &Tensor, out: &Tensor) -> Result<()> {
    torch_check!(
        out.device() == self_.device() && self_.device() == tensor.device(),
        "{name}: Expected the output and input tensors to be on the same device, but got the output \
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
    Ok(())
}

pub fn dot_out(self_: &Tensor, tensor: &Tensor, out: &Tensor) -> Result<Tensor> {
    check_dot_output("dot", self_, tensor, out)?;
    ops::fill_::call(out, &ops::dot::call(self_, tensor)?)
}

pub fn vdot_out(self_: &Tensor, tensor: &Tensor, out: &Tensor) -> Result<Tensor> {
    check_dot_output("vdot", self_, tensor, out)?;
    ops::fill_::call(out, &ops::vdot::call(self_, tensor)?)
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

/// Whether to join the batch dimensions of the larger tensor with its rows, so that one product of
/// matrices is enough. That is possible when the smaller tensor has no batch dimensions.
fn should_fold(tensor1: &Tensor, tensor2: &Tensor, has_out: bool) -> Result<bool> {
    let is_first_larger = tensor1.dim() >= tensor2.dim();
    let (larger, smaller) =
        if is_first_larger { (tensor1.shallow_clone(), tensor2) } else { (mt(tensor2)?, tensor1) };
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
        (mt(tensor2)?, t2)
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
            ops::contiguous::call(&mt(&output)?, MemoryFormat::Contiguous)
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

/// The `dtype` argument of a norm must hold the elements without loss.
fn check_linalg_norm_dtype(dtype: Option<ScalarType>, own: ScalarType, name: &str) -> Result<()> {
    let Some(dtype) = dtype else { return Ok(()) };
    torch_check!(
        dtype.is_floating_type() || dtype.is_complex_type(),
        "{name}: dtype should be floating point or complex. Got {dtype}"
    );
    let kind = if own.is_complex_type() { "complex" } else { "real" };
    torch_check!(
        own.is_complex_type() == dtype.is_complex_type(),
        "{name}: dtype should be {kind} for {kind} inputs. Got {dtype}"
    );
    torch_check!(
        promote_types(own, dtype)? == dtype,
        "{name}: the dtype of the input ({own}) should be convertible without narrowing to the \
         specified dtype ({dtype})"
    );
    Ok(())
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
                "linalg.vector_norm cannot compute the {order} norm on the dimension {dim}because \
                 this dimension is empty and the operation does not have an identity"
            );
        }
    }
    check_linalg_norm_dtype(dtype, own, "linalg.vector_norm")?;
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

// More products

pub fn linalg_matmul(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    ops::matmul::call(self_, other)
}

pub fn linalg_matmul_out(self_: &Tensor, other: &Tensor, out: &Tensor) -> Result<Tensor> {
    ops::matmul_out::call(self_, other, out)
}

pub fn linalg_diagonal(a: &Tensor, offset: i64, dim1: i64, dim2: i64) -> Result<Tensor> {
    ops::diagonal::call(a, offset, dim1, dim2)
}

pub fn addmm_activation_shape(
    outputs: &mut StructuredOutputs,
    self_: &Tensor,
    mat1: &Tensor,
    mat2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    _use_gelu: bool,
) -> Result<()> {
    addmm_shape(outputs, self_, mat1, mat2, beta, alpha)
}

/// `_addmm_activation.out` after the product: `gelu` or `relu` in place.
pub fn activate(out: &Tensor, use_gelu: bool) -> Result<()> {
    if use_gelu {
        ops::gelu_::call(out, "none")?;
    } else {
        ops::relu_::call(out)?;
    }
    Ok(())
}

fn is_zero(number: Scalar) -> Result<bool> {
    Ok(number.to::<Complex<f64>>()? == Complex::new(0.0, 0.0))
}

pub fn addbmm_out(
    self_: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    out: &Tensor,
) -> Result<Tensor> {
    let sizes = [batch1.try_size(1)?, batch2.try_size(2)?];
    let self_ = expand_size(self_, &sizes)?;
    torch_check!(batch1.dim() == 3, "batch1 must be a 3D tensor");
    torch_check!(batch2.dim() == 3, "batch2 must be a 3D tensor");
    let (sizes1, sizes2) = (batch1.sizes(), batch2.sizes());
    torch_check!(
        sizes1[0] == sizes2[0],
        "batch1 and batch2 must have same number of batches, got {} and {}",
        sizes1[0],
        sizes2[0]
    );
    torch_check!(
        sizes1[2] == sizes2[1],
        "Incompatible matrix sizes for bmm ({}x{} and {}x{})",
        sizes1[1],
        sizes1[2],
        sizes2[1],
        sizes2[2]
    );
    // In place, the tensor must have the shape of the product already.
    let is_inplace = self_.is_same(out);
    if !is_inplace {
        resize_output(out, &sizes)?;
        if !is_zero(beta)? {
            ops::copy_::call(out, &self_, false)?;
        }
    }
    torch_check!(*out.sizes() == sizes, "self tensor does not match matmul output shape");
    if sizes1[0] == 0 {
        return if is_zero(beta)? {
            ops::zero_::call(out)
        } else {
            ops::mul__scalar::call(out, beta)
        };
    }
    let mut factor = beta;
    for i in 0..sizes1[0] {
        let (a, b) = (batch1.try_select(0, i)?, batch2.try_select(0, i)?);
        ops::addmm_::call(out, &a, &b, factor, alpha)?;
        factor = Scalar::Long(1);
    }
    Ok(out.shallow_clone())
}

pub fn addbmm_(
    self_: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
) -> Result<Tensor> {
    addbmm_out(self_, batch1, batch2, beta, alpha, self_)
}

pub fn addbmm(
    self_: &Tensor,
    batch1: &Tensor,
    batch2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
) -> Result<Tensor> {
    let out = ops::empty::call(&[0], Some(self_.dtype()), None, Some(self_.device()), None, None)?;
    addbmm_out(self_, batch1, batch2, beta, alpha, &out)
}

fn check_1d(t: &Tensor, arg: &str, function: &str) -> Result<()> {
    torch_check!(t.dim() == 1, "{function}: Expected 1-D argument {arg}, but got {}-D", t.dim());
    Ok(())
}

fn check_addr_scalar(dtype: ScalarType, scalar: Scalar, name: &str) -> Result<()> {
    torch_check!(
        !scalar.is_boolean() || dtype == ScalarType::Bool,
        "Boolean {name} only supported for Boolean results."
    );
    torch_check!(
        dtype.is_floating_type() || dtype.is_complex_type() || scalar.is_integral(true),
        "For integral input tensors, argument {name} must not be a floating point number."
    );
    Ok(())
}

pub fn addr(
    self_: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
) -> Result<Tensor> {
    addr_impl(self_, vec1, vec2, (beta, alpha), None)
}

pub fn addr_out(
    self_: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    out: &Tensor,
) -> Result<Tensor> {
    addr_impl(self_, vec1, vec2, (beta, alpha), Some(out))
}

/// `beta * self + alpha * vec1 vec2^T` in the common type of the three tensors.
fn addr_impl(
    self_: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    (beta, alpha): (Scalar, Scalar),
    out: Option<&Tensor>,
) -> Result<Tensor> {
    check_1d(vec1, "vec1", "addr")?;
    check_1d(vec2, "vec2", "addr")?;
    let sizes = [vec1.try_size(0)?, vec2.try_size(0)?];
    let self_ = if out.is_some_and(|out| out.is_same(self_)) {
        self_.shallow_clone()
    } else {
        expand_size(self_, &sizes)?
    };
    torch_check!(self_.dim() == 2, "2D tensor expected, got {}D tensor for input", self_.dim());
    torch_check!(
        *self_.sizes() == sizes,
        "size mismatch, input: {:?}, v1: {:?}, v2: {:?}",
        self_.sizes(),
        vec1.sizes(),
        vec2.sizes()
    );
    let column = ops::reshape::call(vec1, &[sizes[0], 1])?;
    let mut iter = TensorIteratorConfig::new()
        .add_output(out)
        .add_input(&self_)
        .add_input(&column)
        .add_input(vec2)
        .allow_cpu_scalars(true)
        .promote_inputs_to_common_dtype(true)
        .cast_common_dtype_to_outputs(true)
        .enforce_safe_casting_to_output(true)
        .build()?;
    check_addr_scalar(iter.common_dtype(), beta, "beta")?;
    check_addr_scalar(iter.common_dtype(), alpha, "alpha")?;
    iter.run(|iter| {
        let row = ops::unsqueeze::call(iter.input(2), 0)?;
        addr_kernel(iter.input(0), iter.input(1), &row, (beta, alpha), iter.output(0))
    })?;
    Ok(iter.output(0).shallow_clone())
}

/// `self` is a matrix, `column` and `row` have one column and one row. All have the type of `out`.
fn addr_kernel(
    self_: &Tensor,
    column: &Tensor,
    row: &Tensor,
    (beta, alpha): (Scalar, Scalar),
    out: &Tensor,
) -> Result<()> {
    if out.numel() == 0 {
        return Ok(());
    }
    if out.dtype() == ScalarType::Bool {
        let product = ops::mul::call(&ops::logical_and::call(column, row)?, &flag(alpha, out)?)?;
        let kept = ops::logical_and::call(self_, &flag(beta, out)?)?;
        ops::logical_or_out::call(&kept, &product, out)?;
    } else if is_zero(alpha)? {
        // The product still turns infinity and NaN into NaN.
        let product = ops::mul::call(&ops::mul_scalar::call(column, alpha)?, row)?;
        let sum = if is_zero(beta)? {
            product
        } else {
            ops::add::call(&ops::mul_scalar::call(self_, beta)?, &product, Scalar::Long(1))?
        };
        ops::copy_::call(out, &sum, false)?;
    } else {
        ops::addmm_out::call(self_, column, row, beta, alpha, out)?;
    }
    Ok(())
}

fn flag(value: Scalar, like: &Tensor) -> Result<Tensor> {
    let value = Scalar::Bool(value.to()?);
    ops::full::call(&[], value, Some(ScalarType::Bool), None, Some(like.device()), None)
}

/// The same from other operators.
pub fn math_addr(
    self_: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
) -> Result<Tensor> {
    let product = ops::mul_scalar::call(&ops::outer::call(vec1, vec2)?, alpha)?;
    let sum = if is_zero(beta)? {
        product
    } else {
        ops::add::call(&ops::mul_scalar::call(self_, beta)?, &product, Scalar::Long(1))?
    };
    let dtype = promote_types(promote_types(self_.dtype(), vec1.dtype())?, vec2.dtype())?;
    ops::to_dtype::call(&sum, dtype, false, false, None)
}

pub fn math_addr_out(
    self_: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
    out: &Tensor,
) -> Result<Tensor> {
    let result = ops::addr::call(self_, vec1, vec2, beta, alpha)?;
    torch_check!(
        torch2rust_c10::can_cast(result.dtype(), out.dtype()),
        "result type {} can't be cast to the desired output type {}",
        result.dtype(),
        out.dtype()
    );
    copy_output(out, &result)
}

pub fn addr_(
    self_: &Tensor,
    vec1: &Tensor,
    vec2: &Tensor,
    beta: Scalar,
    alpha: Scalar,
) -> Result<Tensor> {
    ops::addr_out::call(self_, vec1, vec2, beta, alpha, self_)
}

fn check_inner(self_: &Tensor, other: &Tensor) -> Result<()> {
    torch_check!(
        self_.try_size(-1)? == other.try_size(-1)?,
        "inner() the last dimension must match on both input tensors but got shapes {:?} and {:?}",
        self_.sizes(),
        other.sizes()
    );
    Ok(())
}

pub fn inner(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    if self_.dim() == 0 || other.dim() == 0 {
        return ops::mul::call(self_, other);
    }
    check_inner(self_, other)?;
    ops::tensordot::call(self_, other, &[-1], &[-1])
}

pub fn inner_out(self_: &Tensor, other: &Tensor, out: &Tensor) -> Result<Tensor> {
    if self_.dim() == 0 || other.dim() == 0 {
        return ops::mul_out::call(self_, other, out);
    }
    check_inner(self_, other)?;
    ops::tensordot_out::call(self_, other, &[-1], &[-1], out)
}

/// Views of both tensors whose product, seen in the last shape, is the Kronecker product. The third
/// shape is that of the product.
fn kron_views(a: &Tensor, b: &Tensor) -> Result<(Tensor, Tensor, DimVector, DimVector)> {
    let ndim = a.sizes().len().max(b.sizes().len());
    let pad = |sizes: &[i64]| {
        let mut padded = DimVector::from_elem(1, ndim - sizes.len());
        padded.extend_from_slice(sizes);
        padded
    };
    let (a_sizes, b_sizes) = (pad(&a.sizes()), pad(&b.sizes()));
    let pairs = || a_sizes.iter().zip(&b_sizes);
    let a_view: DimVector = a_sizes.iter().flat_map(|size| [*size, 1]).collect();
    let b_view: DimVector = b_sizes.iter().flat_map(|size| [1, *size]).collect();
    Ok((
        ops::_unsafe_view::call(a, &a_view)?,
        ops::_unsafe_view::call(b, &b_view)?,
        pairs().flat_map(|(a, b)| [*a, *b]).collect(),
        pairs().map(|(a, b)| a * b).collect(),
    ))
}

pub fn kron(self_: &Tensor, other: &Tensor) -> Result<Tensor> {
    let (a, b, _, sizes) = kron_views(self_, other)?;
    ops::_unsafe_view::call(&ops::mul::call(&a, &b)?, &sizes)
}

pub fn kron_out(self_: &Tensor, other: &Tensor, out: &Tensor) -> Result<Tensor> {
    let (a, b, product_sizes, sizes) = kron_views(self_, other)?;
    resize_output(out, &sizes)?;
    ops::mul_out::call(&a, &b, &ops::_unsafe_view::call(out, &product_sizes)?)?;
    Ok(out.shallow_clone())
}

/// The order in which a chain of matrices needs the fewest multiplications: `order[i][j]` is the last
/// matrix of the first half of the chain from `i` to `j` (Cormen et al., Introduction to Algorithms,
/// third edition, section 15.2).
fn matrix_chain_order(tensors: &[Tensor]) -> Result<Vec<Vec<usize>>> {
    let n = tensors.len();
    let mut lengths = Vec::with_capacity(n + 1);
    for tensor in tensors {
        lengths.push(tensor.try_size(0)?);
    }
    lengths.push(tensors[n - 1].try_size(1)?);
    let mut costs = vec![vec![0_i64; n]; n];
    let mut order = vec![vec![0; n]; n];
    for l in 1..n {
        for i in 0..n - l {
            let j = i + l;
            costs[i][j] = i64::MAX;
            for k in i..j {
                let product = lengths[i] * lengths[k + 1] * lengths[j + 1];
                let cost = costs[i][k] + costs[k + 1][j] + product;
                if cost < costs[i][j] {
                    costs[i][j] = cost;
                    order[i][j] = k;
                }
            }
        }
    }
    Ok(order)
}

fn matrix_chain_multiplication(
    tensors: &[Tensor],
    order: &[Vec<usize>],
    i: usize,
    j: usize,
) -> Result<Tensor> {
    if i == j {
        return Ok(tensors[i].shallow_clone());
    }
    ops::mm::call(
        &matrix_chain_multiplication(tensors, order, i, order[i][j])?,
        &matrix_chain_multiplication(tensors, order, order[i][j] + 1, j)?,
    )
}

fn multi_dot_impl(given: &[Tensor], out: Option<&Tensor>) -> Result<Tensor> {
    let n = given.len();
    torch_check!(n >= 2, "multi_dot(): expected at least 2 tensors but got {n}");
    let mut out_shape = DimVector::new();
    let mut tensors: Vec<Tensor> = given.iter().map(Tensor::shallow_clone).collect();
    for (index, name, new_dim, kept) in [(0, "first", 0, 0), (n - 1, "last", -1, 1)] {
        let dim = given[index].dim();
        torch_check!(
            dim == 1 || dim == 2,
            "multi_dot(): the {name} tensor must be 1D or 2D but got {dim}D"
        );
        if dim == 1 {
            tensors[index] = ops::unsqueeze::call(&given[index], new_dim)?;
        } else {
            out_shape.push(given[index].try_size(kept)?);
        }
    }
    for (i, tensor) in given.iter().enumerate().take(n - 1).skip(1) {
        torch_check!(
            tensor.dim() == 2,
            "multi_dot(): tensor {i} must be 2D but got {}D",
            tensor.dim()
        );
    }
    let (dtype, device) = (tensors[0].dtype(), tensors[0].device());
    for i in 1..n {
        torch_check!(
            tensors[i].dtype() == dtype,
            "multi_dot(): all tensors must have be the same dtype but tensor 0 is {dtype} and tensor \
             {i} {}",
            tensors[i].dtype()
        );
        torch_check!(
            tensors[i].device() == device,
            "multi_dot(): all tensors must be on the same device but tensor 0 is on {device} and \
             tensor {i} on {}",
            tensors[i].device()
        );
        torch_check!(
            tensors[i - 1].try_size(-1)? == tensors[i].try_size(0)?,
            "multi_dot(): tensors {} and {i} with shapes {:?} and {:?} cannot be multiplied",
            i - 1,
            given[i - 1].sizes(),
            given[i].sizes()
        );
    }
    if let Some(out) = out {
        torch_check!(
            dtype == out.dtype(),
            "multi_dot(): expected out tensor to have dtype {dtype} but got {}",
            out.dtype()
        );
        torch_check!(
            device == out.device(),
            "multi_dot(): expected out tensor to be on device {device} but got {}",
            out.device()
        );
    }
    let split = if n == 3 {
        let (a, b) = (tensors[0].try_size(0)?, tensors[1].try_size(0)?);
        let (c, d) = (tensors[2].try_size(0)?, tensors[2].try_size(1)?);
        usize::from((a * c) * (b + d) <= (b * d) * (a + c))
    } else {
        matrix_chain_order(&tensors)?[0][n - 1]
    };
    let order = matrix_chain_order(&tensors)?;
    let left = matrix_chain_multiplication(&tensors, &order, 0, split)?;
    let right = matrix_chain_multiplication(&tensors, &order, split + 1, n - 1)?;
    let Some(out) = out else {
        return ops::view::call(&ops::mm::call(&left, &right)?, &out_shape);
    };
    resize_output(out, &out_shape)?;
    let result = ops::view::call(out, &[tensors[0].try_size(0)?, tensors[n - 1].try_size(-1)?])?;
    ops::mm_out::call(&left, &right, &result)?;
    Ok(out.shallow_clone())
}

pub fn linalg_multi_dot(tensors: &[Tensor]) -> Result<Tensor> {
    multi_dot_impl(tensors, None)
}

pub fn linalg_multi_dot_out(tensors: &[Tensor], out: &Tensor) -> Result<Tensor> {
    multi_dot_impl(tensors, Some(out))
}

fn check_chain(matrices: &[Tensor]) -> Result<()> {
    torch_warn_once!(
        "torch.chain_matmul is deprecated and will be removed in a future PyTorch release. Use \
         torch.linalg.multi_dot instead, which accepts a list of two or more tensors rather than \
         multiple parameters."
    );
    for tensor in matrices {
        torch_check!(
            tensor.dim() == 2,
            "Tensor dimension is {}, expected 2 instead.",
            tensor.dim()
        );
    }
    torch_check!(!matrices.is_empty(), "chain_matmul(): Expected one or more matrices");
    Ok(())
}

pub fn chain_matmul(matrices: &[Tensor]) -> Result<Tensor> {
    check_chain(matrices)?;
    match matrices {
        [only] => only.try_clone(),
        _ => multi_dot_impl(matrices, None),
    }
}

pub fn chain_matmul_out(matrices: &[Tensor], out: &Tensor) -> Result<Tensor> {
    check_chain(matrices)?;
    match matrices {
        [only] => copy_output(out, only),
        _ => multi_dot_impl(matrices, Some(out)),
    }
}

// Powers

pub fn linalg_matrix_power(a: &Tensor, n: i64) -> Result<Tensor> {
    matrix_power_impl(a, n, None)
}

pub fn linalg_matrix_power_out(a: &Tensor, n: i64, out: &Tensor) -> Result<Tensor> {
    matrix_power_impl(a, n, Some(out))
}

fn matrix_power_impl(a: &Tensor, n: i64, out: Option<&Tensor>) -> Result<Tensor> {
    square_check_inputs(a, "linalg.matrix_power")?;
    if let Some(out) = out {
        check_output("matrix_power", out, a)?;
        resize_output(out, &a.sizes())?;
    }
    let product = |left: &Tensor, right: &Tensor, is_last: bool| match out {
        Some(out) if is_last => ops::matmul_out::call(left, right, out),
        _ => ops::matmul::call(left, right),
    };
    let copy = |value: &Tensor| match out {
        Some(out) => ops::copy_::call(out, value, false),
        None => ops::clone::call(value, Some(MemoryFormat::Contiguous)),
    };
    match n {
        0 => {
            let eye =
                ops::eye::call(a.try_size(-2)?, Some(a.dtype()), None, Some(a.device()), None)?;
            return copy(&expand_size(&eye, &a.sizes())?);
        }
        1 => return copy(a),
        -1 => {
            return match out {
                Some(out) => ops::linalg_inv_out::call(a, out),
                None => ops::linalg_inv::call(a),
            };
        }
        _ => {}
    }
    let a = if n < 0 { ops::linalg_inv::call(a)? } else { a.shallow_clone() };
    let mut n = n.unsigned_abs();
    if n == 3 {
        return product(&ops::matmul::call(&a, &a)?, &a, true);
    }
    // Square and multiply.
    let mut square = a;
    let mut result: Option<Tensor> = None;
    loop {
        let is_odd = n % 2 == 1;
        n /= 2;
        if is_odd {
            result = Some(match result {
                Some(result) => product(&result, &square, n == 0)?,
                None if n == 0 => return copy(&square),
                None => square.shallow_clone(),
            });
        }
        if n == 0 {
            return Ok(result.expect("the highest bit is set"));
        }
        // A power of two ends with a square.
        let is_last = n == 1 && result.is_none();
        square = product(&square, &square, is_last)?;
        if is_last {
            return Ok(square);
        }
    }
}

// Determinants

pub fn _linalg_det_shape(outputs: &mut StructuredOutputs, a: &Tensor) -> Result<()> {
    square_check_inputs(a, "linalg.det")?;
    check_floating_or_complex(a, "linalg.det")?;
    let sizes = a.sizes();
    let ndim = sizes.len();
    outputs.set_output_contiguous(0, &sizes[..ndim - 2], a.options())?;
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(1, &sizes, &strides, a.options())?;
    outputs.set_output_contiguous(2, &sizes[..ndim - 1], with_dtype(a, ScalarType::Int))
}

pub fn _linalg_slogdet_shape(outputs: &mut StructuredOutputs, a: &Tensor) -> Result<()> {
    square_check_inputs(a, "linalg.slogdet")?;
    check_full_precision(a, "linalg.slogdet")?;
    let sizes = a.sizes();
    let ndim = sizes.len();
    outputs.set_output_contiguous(0, &sizes[..ndim - 2], a.options())?;
    let real = with_dtype(a, a.dtype().to_real_value_type());
    outputs.set_output_contiguous(1, &sizes[..ndim - 2], real)?;
    let strides = batched_matrix_contiguous_strides(&sizes, true)?;
    outputs.set_output_strided(2, &sizes, &strides, a.options())?;
    outputs.set_output_contiguous(3, &sizes[..ndim - 1], with_dtype(a, ScalarType::Int))
}

/// 1 or -1 for an even or odd number of exchanges.
fn lu_det_p(pivots: &Tensor) -> Result<Tensor> {
    let (dtype, device) = (Some(pivots.dtype()), Some(pivots.device()));
    let end = Scalar::Long(pivots.try_size(-1)? + 1);
    let places = ops::arange_start::call(Scalar::Long(1), end, dtype, None, device, None)?;
    let moved = ops::ne::call(&places, pivots)?;
    let count = ops::sum_dim_intlist::call(&moved, Some(&[-1]), false, Some(ScalarType::Long))?;
    // The remainder modulo 2.
    let half = ops::div_scalar_mode::call(&count, Scalar::Long(2), Some("trunc"))?;
    let rest = ops::sub::call(&count, &half, Scalar::Long(2))?;
    ops::add__scalar::call(
        &ops::mul_scalar::call(&rest, Scalar::Long(-2))?,
        Scalar::Long(1),
        Scalar::Long(1),
    )
}

/// Factors the matrix, or its transpose where that saves a copy.
fn factor_for_det(a: &Tensor, lu: &Tensor, pivots: &Tensor) -> Result<()> {
    let info = ops::empty::call(&[0], Some(ScalarType::Int), None, Some(a.device()), None, None)?;
    let a = if is_contiguous(a) && !a.is_complex() { mt(a)? } else { a.shallow_clone() };
    ops::linalg_lu_factor_ex_out::call(&a, true, false, lu, pivots, &info)?;
    Ok(())
}

pub fn _linalg_det_out(a: &Tensor, result: &Tensor, lu: &Tensor, pivots: &Tensor) -> Result<()> {
    factor_for_det(a, lu, pivots)?;
    let product = ops::prod_dim_int::call(&diagonal(lu)?, -1, false, None)?;
    ops::mul_out::call(&lu_det_p(pivots)?, &product, result)?;
    Ok(())
}

pub fn _linalg_slogdet_out(
    a: &Tensor,
    sign: &Tensor,
    logabsdet: &Tensor,
    lu: &Tensor,
    pivots: &Tensor,
) -> Result<()> {
    factor_for_det(a, lu, pivots)?;
    let diag = diagonal(lu)?;
    let signs = ops::prod_dim_int::call(&ops::sgn::call(&diag)?, -1, false, None)?;
    ops::mul_out::call(&signs, &lu_det_p(pivots)?, sign)?;
    let logs = ops::log_::call(&ops::abs::call(&diag)?)?;
    ops::sum_intlist_out::call(&logs, Some(&[-1]), false, None, logabsdet)?;
    Ok(())
}

fn new_empty(like: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    ops::empty::call(&[0], Some(dtype), None, Some(like.device()), None, None)
}

pub fn linalg_det(a: &Tensor) -> Result<Tensor> {
    Ok(ops::_linalg_det::call(a)?.0)
}

pub fn linalg_det_out(a: &Tensor, out: &Tensor) -> Result<Tensor> {
    let lu = new_empty(a, a.dtype())?;
    let pivots = new_empty(a, ScalarType::Int)?;
    Ok(ops::_linalg_det_result::call(a, out, &lu, &pivots)?.0)
}

pub fn linalg_slogdet(a: &Tensor) -> Result<(Tensor, Tensor)> {
    let (sign, logabsdet, _, _) = ops::_linalg_slogdet::call(a)?;
    Ok((sign, logabsdet))
}

pub fn linalg_slogdet_out(
    a: &Tensor,
    sign: &Tensor,
    logabsdet: &Tensor,
) -> Result<(Tensor, Tensor)> {
    let lu = new_empty(a, a.dtype())?;
    let pivots = new_empty(a, ScalarType::Int)?;
    ops::_linalg_slogdet_sign::call(a, sign, logabsdet, &lu, &pivots)?;
    Ok((sign.shallow_clone(), logabsdet.shallow_clone()))
}

pub fn logdet(a: &Tensor) -> Result<Tensor> {
    square_check_inputs(a, "logdet")?;
    check_full_precision(a, "logdet")?;
    let (sign, logabsdet) = ops::linalg_slogdet::call(a)?;
    if a.is_complex() {
        return ops::add::call(&ops::log::call(&sign)?, &logabsdet, Scalar::Long(1));
    }
    // The logarithm of a negative number.
    let is_negative = ops::eq_scalar::call(&sign, Scalar::Double(-1.0))?;
    ops::where_scalarself::call(&is_negative, Scalar::Double(f64::NAN), &logabsdet)
}

// Pseudoinverse and rank

/// A number as a tensor of the type for tolerances: `float64`, which `mps` lacks.
fn tolerance(input: &Tensor, value: f64) -> Result<Tensor> {
    let dtype = if input.is_mps() { ScalarType::Float } else { ScalarType::Double };
    ops::full::call(&[], Scalar::Double(value), Some(dtype), None, Some(input.device()), None)
}

fn default_rtol(input: &Tensor) -> Result<f64> {
    let longer = input.try_size(-1)?.max(input.try_size(-2)?);
    Ok(get_epsilon(input.dtype().to_real_value_type())? * longer as f64)
}

fn get_atol_rtol(
    input: &Tensor,
    atol: Option<&Tensor>,
    rtol: Option<&Tensor>,
    f_name: &str,
) -> Result<(Tensor, Tensor)> {
    let atol_or_zero = match atol {
        Some(atol) => atol.shallow_clone(),
        None => tolerance(input, 0.0)?,
    };
    check_not_complex_tolerance(&atol_or_zero, f_name, "atol")?;
    let rtol = match (rtol, atol) {
        (Some(rtol), _) => {
            check_not_complex_tolerance(rtol, f_name, "rtol")?;
            rtol.shallow_clone()
        }
        (None, None) => tolerance(input, default_rtol(input)?)?,
        (None, Some(atol)) => {
            let is_given = ops::gt_scalar::call(atol, Scalar::Long(0))?;
            let default = tolerance(input, default_rtol(input)?)?;
            ops::where_self::call(&is_given, &tolerance(input, 0.0)?, &default)?
        }
    };
    Ok((atol_or_zero, rtol))
}

fn get_atol_rtol_float(
    input: &Tensor,
    atol: Option<f64>,
    rtol: Option<f64>,
) -> Result<(Tensor, Tensor)> {
    let rtol = match rtol {
        Some(rtol) => rtol,
        None if atol.is_some_and(|atol| atol > 0.0) => 0.0,
        None => default_rtol(input)?,
    };
    Ok((tolerance(input, atol.unwrap_or(0.0))?, tolerance(input, rtol)?))
}

/// The numbers above which a singular value counts: `max(atol, rtol * largest)`.
fn threshold(atol: &Tensor, rtol: &Tensor, largest: &Tensor) -> Result<Tensor> {
    let relative = ops::mul::call(&ops::unsqueeze::call(rtol, -1)?, largest)?;
    ops::max_other::call(&ops::unsqueeze::call(atol, -1)?, &relative)
}

pub fn linalg_pinv_atol_rtol_tensor(
    input: &Tensor,
    atol: Option<&Tensor>,
    rtol: Option<&Tensor>,
    hermitian: bool,
) -> Result<Tensor> {
    let dtype = input.dtype();
    torch_check!(
        is_lapack_type(dtype) && input.dim() >= 2,
        "linalg.pinv({dtype}{{{:?}}}): expected a tensor with 2 or more dimensions of float, double, \
         cfloat or cdouble types",
        input.sizes()
    );
    let (atol, rtol) = get_atol_rtol(input, atol, rtol, "torch.linalg.pinv")?;
    // Of a Hermitian matrix, the eigenvectors serve on both sides.
    let (u, s, v) = if hermitian && input.numel() != 0 {
        let (s, u) = ops::linalg_eigh::call(input, "L")?;
        let v = u.shallow_clone();
        (u, s, v)
    } else {
        ops::svd::call(input, true, true)?
    };
    let inverse = if input.numel() == 0 {
        ops::reciprocal::call(&s)?
    } else {
        let size = ops::abs::call(&s)?;
        let largest = ops::amax::call(&size, &[-1], true)?;
        let counts = ops::gt::call(&size, &threshold(&atol, &rtol, &largest)?)?;
        let zero = ops::zeros::call(&[], Some(s.dtype()), None, Some(s.device()), None)?;
        let inverse = ops::where_self::call(&counts, &ops::reciprocal::call(&s)?, &zero)?;
        ops::to_dtype::call(&inverse, dtype, false, false, None)?
    };
    ops::matmul::call(&ops::mul::call(&v, &ops::unsqueeze::call(&inverse, -2)?)?, &mh(&u)?)
}

pub fn linalg_pinv_atol_rtol_float(
    input: &Tensor,
    atol: Option<f64>,
    rtol: Option<f64>,
    hermitian: bool,
) -> Result<Tensor> {
    let (atol, rtol) = get_atol_rtol_float(input, atol, rtol)?;
    ops::linalg_pinv_atol_rtol_tensor::call(input, Some(&atol), Some(&rtol), hermitian)
}

pub fn linalg_pinv_rcond_tensor(input: &Tensor, rcond: &Tensor, hermitian: bool) -> Result<Tensor> {
    check_not_complex_tolerance(rcond, "torch.linalg.pinv", "rcond")?;
    let zero = tolerance(input, 0.0)?;
    ops::linalg_pinv_atol_rtol_tensor::call(input, Some(&zero), Some(rcond), hermitian)
}

pub fn linalg_pinv(input: &Tensor, rcond: f64, hermitian: bool) -> Result<Tensor> {
    ops::linalg_pinv_atol_rtol_float::call(input, Some(0.0), Some(rcond), hermitian)
}

pub fn linalg_pinv_atol_rtol_tensor_out(
    input: &Tensor,
    atol: Option<&Tensor>,
    rtol: Option<&Tensor>,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    check_output("linalg.pinv", out, input)?;
    copy_output(out, &ops::linalg_pinv_atol_rtol_tensor::call(input, atol, rtol, hermitian)?)
}

pub fn linalg_pinv_atol_rtol_float_out(
    input: &Tensor,
    atol: Option<f64>,
    rtol: Option<f64>,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    check_output("linalg.pinv", out, input)?;
    copy_output(out, &ops::linalg_pinv_atol_rtol_float::call(input, atol, rtol, hermitian)?)
}

pub fn linalg_pinv_out_rcond_tensor(
    input: &Tensor,
    rcond: &Tensor,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    check_output("linalg.pinv", out, input)?;
    copy_output(out, &ops::linalg_pinv_rcond_tensor::call(input, rcond, hermitian)?)
}

pub fn linalg_pinv_out(
    input: &Tensor,
    rcond: f64,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    check_output("linalg.pinv", out, input)?;
    copy_output(out, &ops::linalg_pinv::call(input, rcond, hermitian)?)
}

pub fn pinverse(self_: &Tensor, rcond: f64) -> Result<Tensor> {
    ops::linalg_pinv::call(self_, rcond, false)
}

const RANK: &str = "torch.linalg.matrix_rank";

fn matrix_rank_impl(
    input: &Tensor,
    atol: Option<&Tensor>,
    rtol: Option<&Tensor>,
    hermitian: bool,
) -> Result<Tensor> {
    check_is_matrix(input, RANK, "input")?;
    let (atol, rtol) = get_atol_rtol(input, atol, rtol, RANK)?;
    check_same_device(RANK, &atol, input, "atol")?;
    check_same_device(RANK, &rtol, input, "rtol")?;
    if input.numel() == 0 {
        let sizes = input.sizes();
        let batch = &sizes[..sizes.len() - 2];
        let (dtype, device) = (Some(ScalarType::Long), Some(input.device()));
        return ops::zeros::call(batch, dtype, None, device, None);
    }
    let s = if hermitian {
        ops::abs::call(&ops::linalg_eigvalsh::call(input, "L")?)?
    } else {
        ops::linalg_svdvals::call(input, None)?
    };
    let largest = ops::amax::call(&s, &[-1], true)?;
    let counts = ops::gt::call(&s, &threshold(&atol, &rtol, &largest)?)?;
    ops::sum_dim_intlist::call(&counts, Some(&[-1]), false, None)
}

fn matrix_rank_out(result: Result<Tensor>, input: &Tensor, out: &Tensor) -> Result<Tensor> {
    check_is_matrix(input, RANK, "input")?;
    check_same_device(RANK, out, input, "result")?;
    check_linalg_compatible_dtype(RANK, out.dtype(), ScalarType::Long, "result")?;
    copy_output(out, &result?)
}

pub fn linalg_matrix_rank_atol_rtol_tensor(
    input: &Tensor,
    atol: Option<&Tensor>,
    rtol: Option<&Tensor>,
    hermitian: bool,
) -> Result<Tensor> {
    matrix_rank_impl(input, atol, rtol, hermitian)
}

pub fn linalg_matrix_rank_atol_rtol_tensor_out(
    input: &Tensor,
    atol: Option<&Tensor>,
    rtol: Option<&Tensor>,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    matrix_rank_out(matrix_rank_impl(input, atol, rtol, hermitian), input, out)
}

pub fn linalg_matrix_rank_atol_rtol_float(
    input: &Tensor,
    atol: Option<f64>,
    rtol: Option<f64>,
    hermitian: bool,
) -> Result<Tensor> {
    check_is_matrix(input, RANK, "input")?;
    let (atol, rtol) = get_atol_rtol_float(input, atol, rtol)?;
    matrix_rank_impl(input, Some(&atol), Some(&rtol), hermitian)
}

pub fn linalg_matrix_rank_atol_rtol_float_out(
    input: &Tensor,
    atol: Option<f64>,
    rtol: Option<f64>,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    let rank = linalg_matrix_rank_atol_rtol_float(input, atol, rtol, hermitian);
    matrix_rank_out(rank, input, out)
}

pub fn linalg_matrix_rank(input: &Tensor, tol: f64, hermitian: bool) -> Result<Tensor> {
    linalg_matrix_rank_atol_rtol_float(input, Some(tol), Some(0.0), hermitian)
}

pub fn linalg_matrix_rank_out(
    input: &Tensor,
    tol: f64,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    matrix_rank_out(linalg_matrix_rank(input, tol, hermitian), input, out)
}

pub fn linalg_matrix_rank_tol_tensor(
    input: &Tensor,
    tol: &Tensor,
    hermitian: bool,
) -> Result<Tensor> {
    let zero = ops::zeros::call(&[], Some(tol.dtype()), None, Some(tol.device()), None)?;
    matrix_rank_impl(input, Some(tol), Some(&zero), hermitian)
}

pub fn linalg_matrix_rank_out_tol_tensor(
    input: &Tensor,
    tol: &Tensor,
    hermitian: bool,
    out: &Tensor,
) -> Result<Tensor> {
    matrix_rank_out(linalg_matrix_rank_tol_tensor(input, tol, hermitian), input, out)
}

// Norms

/// The order of a norm: a number, or a text with its name.
#[derive(Clone, Copy)]
enum Order<'a> {
    Number(f64),
    Name(&'a str),
}

fn matrix_norm_impl(
    a: &Tensor,
    order: Order,
    dims: &[i64],
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    const NAME: &str = "linalg.matrix_norm";
    let (is_supported, needs_values) = match order {
        Order::Number(ord) => (matches!(ord.abs(), 1.0 | 2.0 | f64::INFINITY), ord.abs() == 2.0),
        Order::Name(name) => (matches!(name, "fro" | "nuc"), name == "nuc"),
    };
    match order {
        Order::Number(ord) => {
            torch_check!(is_supported, "{NAME}: Order {ord} not supported.");
        }
        Order::Name(name) => torch_check!(is_supported, "{NAME}: Order {name} not supported."),
    }
    check_is_matrix(a, NAME, "A")?;
    if needs_values {
        check_full_precision(a, NAME)?;
    } else {
        check_floating_or_complex(a, NAME)?;
    }
    torch_check!(dims.len() == 2, "{NAME}: dim must be a 2-tuple. Got {dims:?}");
    let mut dims =
        [maybe_wrap_dim(dims[0], a.dim(), true)?, maybe_wrap_dim(dims[1], a.dim(), true)?];
    torch_check!(
        dims[0] != dims[1],
        "{NAME}: dims must be different. Got ({}, {})",
        dims[0],
        dims[1]
    );
    check_linalg_norm_dtype(dtype, a.dtype(), NAME)?;

    // The largest or smallest number along a dimension.
    let extreme = |values: &Tensor, dim: i64, ord: f64| {
        if values.try_size(dim)? == 0 && ord > 0.0 {
            let mut sizes = values.sizes();
            let dim = maybe_wrap_dim(dim, values.dim(), true)? as usize;
            if keepdim {
                sizes[dim] = 1;
            } else {
                sizes.remove(dim);
            }
            let (dtype, device) = (Some(values.dtype()), Some(values.device()));
            return ops::zeros::call(&sizes, dtype, None, device, None);
        }
        if ord > 0.0 {
            ops::amax::call(values, &[dim], keepdim)
        } else {
            ops::amin::call(values, &[dim], keepdim)
        }
    };
    if needs_values {
        let permutation = create_dim_backshift_permutation(dims[0], dims[1], a.dim())?;
        let a = match dtype {
            Some(dtype) => ops::to_dtype::call(a, dtype, false, false, None)?,
            None => a.shallow_clone(),
        };
        let values = ops::linalg_svdvals::call(&ops::permute::call(&a, &permutation)?, None)?;
        let result = match order {
            Order::Number(ord) => extreme(&values, -1, ord)?,
            Order::Name(_) => ops::sum_dim_intlist::call(&values, Some(&[-1]), keepdim, None)?,
        };
        if !keepdim {
            return Ok(result);
        }
        let result = ops::unsqueeze::call(&result, -1)?;
        return ops::permute::call(&result, &create_reverse_permutation(&permutation));
    }
    let Order::Number(ord) = order else {
        return ops::linalg_vector_norm::call(a, Scalar::Long(2), Some(&dims), keepdim, dtype);
    };
    if ord.abs() == f64::INFINITY {
        dims.swap(0, 1);
    }
    if !keepdim && dims[0] < dims[1] {
        dims[1] -= 1;
    }
    let one = Scalar::Double(1.0);
    let sums = ops::linalg_vector_norm::call(a, one, Some(&dims[..1]), keepdim, dtype)?;
    extreme(&sums, dims[1], ord)
}

fn order_of(ord: Scalar) -> Result<Order<'static>> {
    torch_check!(
        !ord.is_complex(),
        "linalg.matrix_norm: Expected a non-complex scalar as the order of norm."
    );
    Ok(Order::Number(ord.to()?))
}

/// Copies a norm into an `out` argument, which must have its type.
fn norm_out(result: Result<Tensor>, a: &Tensor, name: &str, out: &Tensor) -> Result<Tensor> {
    check_same_device(name, a, out, "result")?;
    let result = result?;
    torch_check!(
        result.dtype() == out.dtype(),
        "{name} expected out tensor dtype {} but got: {}",
        result.dtype(),
        out.dtype()
    );
    copy_output(out, &result)
}

pub fn linalg_matrix_norm(
    a: &Tensor,
    ord: Scalar,
    dim: &[i64],
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    matrix_norm_impl(a, order_of(ord)?, dim, keepdim, dtype)
}

pub fn linalg_matrix_norm_str_ord(
    a: &Tensor,
    ord: &str,
    dim: &[i64],
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    matrix_norm_impl(a, Order::Name(ord), dim, keepdim, dtype)
}

pub fn linalg_matrix_norm_out(
    a: &Tensor,
    ord: Scalar,
    dim: &[i64],
    keepdim: bool,
    dtype: Option<ScalarType>,
    out: &Tensor,
) -> Result<Tensor> {
    let result = ops::linalg_matrix_norm::call(a, ord, dim, keepdim, dtype);
    norm_out(result, a, "linalg.matrix_norm", out)
}

pub fn linalg_matrix_norm_str_ord_out(
    a: &Tensor,
    ord: &str,
    dim: &[i64],
    keepdim: bool,
    dtype: Option<ScalarType>,
    out: &Tensor,
) -> Result<Tensor> {
    let result = ops::linalg_matrix_norm_str_ord::call(a, ord, dim, keepdim, dtype);
    norm_out(result, a, "linalg.matrix_norm", out)
}

fn check_norm_dims(x: &Tensor, dim: Option<&[i64]>, has_order: bool) -> Result<()> {
    match dim {
        Some(dim) => torch_check!(
            dim.len() == 1 || dim.len() == 2,
            "linalg.norm: If dim is specified, it must be of length 1 or 2. Got {dim:?}"
        ),
        None => torch_check!(
            !has_order || x.dim() == 1 || x.dim() == 2,
            "linalg.norm: If dim is not specified but ord is, the input must be 1D or 2D. Got {}D.",
            x.dim()
        ),
    }
    Ok(())
}

pub fn linalg_norm(
    x: &Tensor,
    ord: Option<Scalar>,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    check_norm_dims(x, dim, ord.is_some())?;
    let is_matrix = dim.map_or(x.dim() == 2, |dim| dim.len() == 2);
    match ord {
        Some(ord) if is_matrix => {
            ops::linalg_matrix_norm::call(x, ord, dim.unwrap_or(&[0, 1]), keepdim, dtype)
        }
        _ => {
            let ord = ord.unwrap_or(Scalar::Double(2.0));
            ops::linalg_vector_norm::call(x, ord, dim, keepdim, dtype)
        }
    }
}

pub fn linalg_norm_ord_str(
    x: &Tensor,
    ord: &str,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    check_norm_dims(x, dim, true)?;
    ops::linalg_matrix_norm_str_ord::call(x, ord, dim.unwrap_or(&[0, 1]), keepdim, dtype)
}

pub fn linalg_norm_out(
    x: &Tensor,
    ord: Option<Scalar>,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
    out: &Tensor,
) -> Result<Tensor> {
    norm_out(ops::linalg_norm::call(x, ord, dim, keepdim, dtype), x, "linalg.norm", out)
}

pub fn linalg_norm_ord_str_out(
    x: &Tensor,
    ord: &str,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
    out: &Tensor,
) -> Result<Tensor> {
    norm_out(ops::linalg_norm_ord_str::call(x, ord, dim, keepdim, dtype), x, "linalg.norm", out)
}

fn warn_nuclear_norm() {
    torch_warn_once!(
        "at::nuclear_norm is deprecated and it is just left for JIT compatibility. It will be removed \
         in a future PyTorch release. Please use `linalg.matrix_norm(A, 'nuc', dim, keepdim)` instead"
    );
}

pub fn nuclear_norm(self_: &Tensor, keepdim: bool) -> Result<Tensor> {
    nuclear_norm_dim(self_, &[-2, -1], keepdim)
}

pub fn nuclear_norm_dim(self_: &Tensor, dim: &[i64], keepdim: bool) -> Result<Tensor> {
    warn_nuclear_norm();
    ops::linalg_matrix_norm_str_ord::call(self_, "nuc", dim, keepdim, None)
}

pub fn nuclear_norm_out(self_: &Tensor, keepdim: bool, out: &Tensor) -> Result<Tensor> {
    nuclear_norm_dim_out(self_, &[-2, -1], keepdim, out)
}

pub fn nuclear_norm_dim_out(
    self_: &Tensor,
    dim: &[i64],
    keepdim: bool,
    out: &Tensor,
) -> Result<Tensor> {
    warn_nuclear_norm();
    ops::linalg_matrix_norm_str_ord_out::call(self_, "nuc", dim, keepdim, None, out)
}

/// The sum of `|x|^ord`: `linalg_vector_norm` without the root.
pub fn linalg__powsum(
    self_: &Tensor,
    ord: Scalar,
    dim: Option<&[i64]>,
    keepdim: bool,
    dtype: Option<ScalarType>,
) -> Result<Tensor> {
    let given = self_.dtype();
    let promoted = if given.is_integral_type(true) { ScalarType::Long } else { given };
    let result = dtype.unwrap_or(promoted).to_real_value_type();
    // Reduced types keep the precision of `float32` until the end.
    let work = match dtype.unwrap_or(given) {
        ScalarType::Half | ScalarType::BFloat16 => ScalarType::Float,
        ScalarType::ComplexHalf => ScalarType::ComplexFloat,
        other if other.is_integral_type(true) => promoted,
        other => other,
    };
    let x = ops::abs::call(&ops::to_dtype::call(self_, work, false, false, None)?)?;
    let powers = if ord.equal(2.0) { ops::mul::call(&x, &x)? } else { ops::pow::call(&x, ord)? };
    let sums = ops::sum_dim_intlist::call(&powers, dim, keepdim, None)?;
    ops::to_dtype::call(&sums, result, false, false, None)
}

fn check_cond_order(order: Order) -> Result<()> {
    match order {
        Order::Number(ord) => torch_check!(
            matches!(ord.abs(), 1.0 | 2.0 | f64::INFINITY),
            "linalg.cond got an invalid norm type: {ord}"
        ),
        Order::Name(name) => torch_check!(
            matches!(name, "fro" | "nuc"),
            "linalg.cond got an invalid norm type: {name}"
        ),
    }
    Ok(())
}

/// The product of the norms of the matrix and of its inverse. A singular matrix gives infinity.
fn cond_helper(a: &Tensor, norm: impl Fn(&Tensor) -> Result<Tensor>) -> Result<Tensor> {
    let (inverse, info) = ops::linalg_inv_ex::call(a, false)?;
    let info = ops::unsqueeze::call(&ops::unsqueeze::call(&info, -1)?, -1)?;
    let is_singular = ops::gt_scalar::call(&info, Scalar::Long(0))?;
    let infinity = Scalar::Double(f64::INFINITY);
    let inverse = ops::masked_fill__scalar::call(&inverse, &is_singular, infinity)?;
    let result = ops::mul::call(&norm(a)?, &norm(&inverse)?)?;
    let is_nan = ops::isnan::call(&result)?;
    ops::masked_fill__scalar::call(&result, &is_nan, infinity)
}

fn cond_empty(a: &Tensor, dtype: ScalarType) -> Result<Tensor> {
    let sizes = a.sizes();
    let dtype = Some(dtype.to_real_value_type());
    ops::zeros::call(&sizes[..sizes.len() - 2], dtype, None, Some(a.device()), None)
}

pub fn linalg_cond(a: &Tensor, p: Option<Scalar>) -> Result<Tensor> {
    torch_check!(a.dim() >= 2, "linalg.cond: The input tensor must have at least 2 dimensions.");
    let p = p.unwrap_or(Scalar::Long(2));
    let ord: f64 = p.to()?;
    check_cond_order(Order::Number(ord))?;
    if a.numel() == 0 {
        return cond_empty(a, a.dtype());
    }
    if ord.abs() == 2.0 {
        let values = ops::linalg_svdvals::call(a, None)?;
        let largest = ops::narrow::call(&values, -1, 0, 1)?;
        let smallest = ops::narrow::call(&values, -1, -1, 1)?;
        let result = if ord < 0.0 {
            ops::div::call(&smallest, &largest)?
        } else {
            ops::div::call(&largest, &smallest)?
        };
        return ops::squeeze_dim::call(&result, -1);
    }
    square_check_inputs(a, &format!("linalg.cond(ord={ord})"))?;
    cond_helper(a, |x| ops::linalg_matrix_norm::call(x, p, &[-2, -1], false, None))
}

pub fn linalg_cond_p_str(a: &Tensor, p: &str) -> Result<Tensor> {
    square_check_inputs(a, &format!("linalg.cond(ord={p})"))?;
    check_cond_order(Order::Name(p))?;
    if a.numel() == 0 {
        return cond_empty(a, a.dtype());
    }
    if p == "nuc" {
        let values = ops::linalg_svdvals::call(a, None)?;
        let inverse = ops::reciprocal::call(&values)?;
        return ops::mul::call(
            &ops::sum_dim_intlist::call(&values, Some(&[-1]), false, None)?,
            &ops::sum_dim_intlist::call(&inverse, Some(&[-1]), false, None)?,
        );
    }
    cond_helper(a, |x| ops::linalg_matrix_norm_str_ord::call(x, p, &[-2, -1], false, None))
}

fn check_cond_output(a: &Tensor, out: &Tensor) -> Result<()> {
    check_same_device("linalg.cond", out, a, "result")?;
    let dtype = a.dtype().to_real_value_type();
    check_linalg_compatible_dtype("linalg.cond", out.dtype(), dtype, "result")
}

pub fn linalg_cond_out(a: &Tensor, p: Option<Scalar>, out: &Tensor) -> Result<Tensor> {
    check_cond_output(a, out)?;
    copy_output(out, &ops::linalg_cond::call(a, p)?)
}

pub fn linalg_cond_p_str_out(a: &Tensor, p: &str, out: &Tensor) -> Result<Tensor> {
    check_cond_output(a, out)?;
    copy_output(out, &ops::linalg_cond_p_str::call(a, p)?)
}

// Tensors as matrices

pub fn linalg_tensorinv(a: &Tensor, ind: i64) -> Result<Tensor> {
    torch_check!(ind > 0, "Expected a strictly positive integer for 'ind', but got {ind}");
    let sizes = a.sizes();
    torch_check!(ind as usize <= sizes.len(), "ind must not exceed the number of dimensions");
    let (first, last) = sizes.split_at(ind as usize);
    let (rows, columns): (i64, i64) = (first.iter().product(), last.iter().product());
    torch_check!(
        columns == rows,
        "Expected self to satisfy the requirement prod(self.shape[ind:]) == prod(self.shape[:ind]), \
         but got {columns} != {rows}"
    );
    let (result, info) =
        ops::linalg_inv_ex::call(&ops::reshape::call(a, &[columns, columns])?, false)?;
    ops::_linalg_check_errors::call(&info, "inv", true)?;
    let sizes: DimVector = last.iter().chain(first).copied().collect();
    ops::reshape::call(&result, &sizes)
}

pub fn linalg_tensorinv_out(a: &Tensor, ind: i64, out: &Tensor) -> Result<Tensor> {
    check_output("tensorinv", out, a)?;
    copy_output(out, &ops::linalg_tensorinv::call(a, ind)?)
}

pub fn linalg_tensorsolve(a: &Tensor, b: &Tensor, dims: Option<&[i64]>) -> Result<Tensor> {
    let ndim = a.dim();
    let a = match dims {
        Some(dims) => {
            let last: DimVector = (ndim - dims.len() as i64..ndim).collect();
            ops::movedim::call(a, dims, &last)?
        }
        None => a.shallow_clone(),
    };
    let sizes = a.sizes();
    let skipped = b.sizes().len().min(sizes.len());
    let result_sizes = &sizes[skipped..];
    let columns: i64 = result_sizes.iter().product();
    let rows = b.numel();
    torch_check!(
        columns == rows,
        "Expected self to satisfy the requirement prod(self.shape[other.ndim:]) == \
         prod(self.shape[:other.ndim]), but got {columns} != {rows}"
    );
    let matrix = ops::reshape::call(&a, &[columns, columns])?;
    let result = ops::linalg_solve::call(&matrix, &ops::flatten::call(b, 0, -1)?, true)?;
    ops::reshape::call(&result, result_sizes)
}

pub fn linalg_tensorsolve_out(
    a: &Tensor,
    b: &Tensor,
    dims: Option<&[i64]>,
    out: &Tensor,
) -> Result<Tensor> {
    check_output("tensorsolve", out, a)?;
    copy_output(out, &ops::linalg_tensorsolve::call(a, b, dims)?)
}

// Exponential of a matrix: Taylor polynomials of degree 1 to 18 with few products, and scaling and
// squaring for large norms (Bader, Blanes and Casas, Computing the matrix exponential with an optimized
// Taylor polynomial approximation, 2019).

const NUM_DEGREES: usize = 6;

/// The identity and the first powers of the matrices, stacked in a new first dimension.
fn matrix_powers(a: &Tensor, powers: usize, places: usize) -> Result<Tensor> {
    let mut sizes = a.sizes();
    sizes.insert(0, places as i64);
    let (dtype, device) = (Some(a.dtype()), Some(a.device()));
    let buffer = ops::zeros::call(&sizes, dtype, None, device, None)?;
    ops::fill__scalar::call(&diagonal(&buffer.try_select(0, 0)?)?, Scalar::Double(1.0))?;
    ops::copy_::call(&buffer.try_select(0, 1)?, a, false)?;
    for (power, left, right) in [(2, 1, 1), (3, 1, 2), (4, 3, 3)] {
        if power < powers as i64 {
            store_product(&buffer, power, &buffer, (left, right))?;
        }
    }
    Ok(buffer)
}

/// `to[place] = from[left] @ from[right]`
fn store_product(
    to: &Tensor,
    place: i64,
    from: &Tensor,
    (left, right): (i64, i64),
) -> Result<Tensor> {
    let (left, right) = (from.try_select(0, left)?, from.try_select(0, right)?);
    ops::matmul_out::call(&left, &right, &to.try_select(0, place)?)
}

/// For each row of coefficients, the sum of the tensors along the first dimension times these numbers.
fn combine(t: &Tensor, rows: usize, coefficients: &[f64]) -> Result<Tensor> {
    let dtype = t.dtype().to_real_value_type();
    let columns = coefficients.len() / rows;
    let sizes = [rows as i64, columns as i64];
    let coefficients = if dtype == ScalarType::Double {
        Tensor::try_from_slice(coefficients, &sizes)?
    } else {
        let single: Vec<f32> = coefficients.iter().map(|c| *c as f32).collect();
        Tensor::try_from_slice(&single, &sizes)?
    };
    let coefficients = ops::to_device::call(&coefficients, t.device(), dtype, false, false, None)?;
    ops::_compute_linear_combination::call(t, &coefficients)
}

fn combine_one(t: &Tensor, coefficients: &[f64]) -> Result<Tensor> {
    ops::squeeze_dim::call(&combine(t, 1, coefficients)?, 0)
}

fn compute_t1(a: &Tensor) -> Result<Tensor> {
    combine_one(&matrix_powers(a, 2, 2)?, &[1.0, 1.0])
}

fn compute_t2(a: &Tensor) -> Result<Tensor> {
    combine_one(&matrix_powers(a, 3, 3)?, &[1.0, 1.0, 0.5])
}

fn compute_t4(a: &Tensor) -> Result<Tensor> {
    let powers = matrix_powers(a, 3, 4)?;
    let first = ops::narrow::call(&powers, 0, 0, 3)?;
    let sum = combine_one(&first, &[1.0 / 2.0, 1.0 / 6.0, 1.0 / 24.0])?;
    ops::matmul_out::call(&powers.try_select(0, 2)?, &sum, &powers.try_select(0, 3)?)?;
    combine_one(&powers, &[1.0, 1.0, 0.0, 1.0])
}

fn compute_t8(a: &Tensor) -> Result<Tensor> {
    const SQRT_177: f64 = 0.133_041_346_956_500_707_250_4e+2;
    const X3: f64 = 2. / 3.;
    const X1: f64 = X3 * ((1. + SQRT_177) / 88.);
    const X2: f64 = X3 * ((1. + SQRT_177) / 352.);
    const X4: f64 = (-271. + 29. * SQRT_177) / (315. * X3);
    const X5: f64 = (-11. + 11. * SQRT_177) / (1260. * X3);
    const X6: f64 = (-99. + 11. * SQRT_177) / (5040. * X3);
    const X7: f64 = (89. - SQRT_177) / (5040. * X3);
    const Y2: f64 = (857. - 58. * SQRT_177) / 630.;
    let powers = matrix_powers(a, 3, 5)?;
    let sum = combine_one(&ops::narrow::call(&powers, 0, 1, 2)?, &[X1, X2])?;
    ops::matmul_out::call(&powers.try_select(0, 2)?, &sum, &powers.try_select(0, 3)?)?;
    let left = combine_one(&ops::narrow::call(&powers, 0, 2, 2)?, &[X3, 1.0])?;
    let right = combine_one(&ops::narrow::call(&powers, 0, 0, 4)?, &[X4, X5, X6, X7])?;
    ops::matmul_out::call(&left, &right, &powers.try_select(0, 4)?)?;
    combine_one(&powers, &[1.0, 1.0, Y2, 0.0, 1.0])
}

#[rustfmt::skip]
const T12: [f64; 16] = [
    9.0198e-16, 0.46932117595418237389, -0.20099424927047284052, -0.04623946134063071740,
    5.31597895759871264183, 1.19926790417132231573, 0.01179296240992997031, 0.01108844528519167989,
    0.18188869982170434744, 0.05502798439925399070, 0.09351590770535414968, 0.00610700528898058230,
    -2.0861320e-13, -0.13181061013830184015, -0.02027855540589259079, -0.00675951846863086359,
];

#[rustfmt::skip]
const T18: [f64; 25] = [
    0., -1.00365581030144618291e-01, -8.02924648241156932449e-03, -8.92138498045729985177e-04, 0.,
    0., 3.97849749499645077844e-01, 1.36783778460411720168e+00, 4.98289622525382669416e-01,
    -6.37898194594723280150e-04,
    -1.09676396052962061844e+01, 1.68015813878906206114e+00, 5.71779846478865511061e-02,
    -6.98210122488052056106e-03, 3.34975017086070470649e-05,
    -9.04316832390810593223e-02, -6.76404519071381882256e-02, 6.75961301770459654925e-02,
    2.95552570429315521194e-02, -1.39180257516060693404e-05,
    0., 0., -9.23364619367118555360e-02, -1.69364939002081722752e-02, -1.40086798182036094347e-05,
];

/// `b[to] += b[left] @ b[right]`
fn add_product(b: &Tensor, to: i64, left: i64, right: i64) -> Result<()> {
    let product = ops::matmul::call(&b.try_select(0, left)?, &b.try_select(0, right)?)?;
    ops::add_::call(&b.try_select(0, to)?, &product, Scalar::Long(1))?;
    Ok(())
}

fn compute_t12(a: &Tensor) -> Result<Tensor> {
    let b = combine(&matrix_powers(a, 4, 4)?, 4, &T12)?;
    add_product(&b, 2, 3, 3)?;
    ops::add_::call(&b.try_select(0, 1)?, &b.try_select(0, 2)?, Scalar::Long(1))?;
    add_product(&b, 0, 1, 2)?;
    b.try_select(0, 0)
}

fn compute_t18(a: &Tensor) -> Result<Tensor> {
    let b = combine(&matrix_powers(a, 5, 5)?, 5, &T18)?;
    add_product(&b, 3, 0, 4)?;
    ops::add_::call(&b.try_select(0, 2)?, &b.try_select(0, 3)?, Scalar::Long(1))?;
    add_product(&b, 1, 2, 3)?;
    b.try_select(0, 1)
}

/// Divides the matrices by powers of two until the polynomial is exact enough, and squares the results
/// as often.
fn compute_t18_scale_square(a: &Tensor, norms: &[f64], theta: f64) -> Result<Tensor> {
    let steps: Vec<u32> = norms
        .iter()
        .map(|norm| (norm / theta).log2().ceil().max(0.0))
        // More steps than numbers have exponents change nothing. NaN gives 0.
        .map(|steps| steps.min(1100.0) as u32)
        .collect();
    let scales: Vec<f64> = steps.iter().map(|steps| 0.5_f64.powi(*steps as i32)).collect();
    let factors = numbers_like(&scales, a)?;
    let factors = ops::view::call(&factors, &[-1, 1, 1])?;
    let result = compute_t18(&ops::mul::call(a, &factors)?)?;
    let most = steps.iter().copied().max().unwrap_or(0);
    if steps.iter().all(|own| *own == most) {
        let mut result = result;
        for _ in 0..most {
            result = ops::matmul::call(&result, &result)?;
        }
        return Ok(result);
    }
    for step in 1..=most {
        let rest = steps.iter().enumerate().filter(|(_, own)| **own >= step);
        let rest = indices(rest.map(|(i, _)| i as i64), a)?;
        let part = ops::index_select::call(&result, 0, &rest)?;
        ops::index_put_::call(&result, &[Some(rest)], &ops::matmul::call(&part, &part)?, false)?;
    }
    Ok(result)
}

/// Numbers as a vector of the real type and on the device of a tensor.
fn numbers_like(values: &[f64], like: &Tensor) -> Result<Tensor> {
    let dtype = like.dtype().to_real_value_type();
    let sizes = [values.len() as i64];
    let vector = if dtype == ScalarType::Double {
        Tensor::try_from_slice(values, &sizes)?
    } else {
        let single: Vec<f32> = values.iter().map(|value| *value as f32).collect();
        Tensor::try_from_slice(&single, &sizes)?
    };
    ops::to_device::call(&vector, like.device(), dtype, false, false, None)
}

fn indices(places: impl Iterator<Item = i64>, like: &Tensor) -> Result<Tensor> {
    let places: Vec<i64> = places.collect();
    let vector = Tensor::try_from_slice(&places, &[places.len() as i64])?;
    ops::to_device::call(&vector, like.device(), ScalarType::Long, false, false, None)
}

/// The largest sum of absolute values of a column, for each matrix.
fn operator_1_norm(a: &Tensor) -> Result<Vec<f64>> {
    let sums = ops::sum_dim_intlist::call(&ops::abs::call(a)?, Some(&[-2]), false, None)?;
    let (norms, _) = ops::max_dim::call(&sums, -1, false)?;
    let cpu = torch2rust_c10::DeviceType::CPU.into();
    let norms = ops::to_device::call(&norms, cpu, norms.dtype(), false, false, None)?;
    ops::to_dtype::call(&norms, ScalarType::Double, false, false, None)?.try_to_vec::<f64>()
}

fn mexp(a: &Tensor) -> Result<Tensor> {
    const SINGLE: [f64; NUM_DEGREES] = [
        1.192_092_800_768_788e-07,
        5.978_858_893_805_233e-04,
        5.116_619_363_445_086e-02,
        5.800_524_627_688_768e-01,
        1.461_661_507_209_034e+00,
        3.010_066_362_817_634e+00,
    ];
    const DOUBLE: [f64; NUM_DEGREES] = [
        2.220_446_049_250_313e-16,
        2.580_956_802_971_767e-08,
        3.397_168_839_976_962e-04,
        4.991_228_871_115_323e-02,
        2.996_158_913_811_580e-01,
        1.090_863_719_290_036e+00,
    ];
    let thetas = if a.dtype().to_real_value_type() == ScalarType::Double { DOUBLE } else { SINGLE };
    let n = a.try_size(-1)?;
    let sizes = a.sizes();
    let a = ops::reshape::call(a, &[-1, n, n])?;
    if a.is_meta() {
        return ops::empty_like::call(
            &ops::reshape::call(&a, &sizes)?,
            None,
            None,
            None,
            None,
            None,
        );
    }
    let norms = operator_1_norm(&a)?;
    let polynomials = [compute_t1, compute_t2, compute_t4, compute_t8, compute_t12];
    let degree = polynomials.iter().zip(thetas).position(|(_, theta)| norms[0] <= theta);
    let result = match degree {
        // The degree of a batch must do for each of its matrices.
        Some(degree) if norms.len() == 1 => polynomials[degree](&a)?,
        _ => compute_t18_scale_square(&a, &norms, thetas[NUM_DEGREES - 1])?,
    };
    // T18 selects the second block of its polynomial workspace. PyTorch gathers
    // the result into fresh storage even when no squaring was necessary.
    let result = if result.storage_offset() == 0 { result } else { result.try_clone()? };
    ops::view::call(&result, &sizes)
}

pub fn linalg_matrix_exp(a: &Tensor) -> Result<Tensor> {
    square_check_inputs(a, "linalg.matrix_exp")?;
    check_floating_or_complex(a, "linalg.matrix_exp")?;
    if a.numel() == 0 {
        return a.try_clone();
    }
    if a.try_size(-1)? == 1 { ops::exp::call(a) } else { mexp(a) }
}

/// The gradient of an analytic function of a matrix is a block of the function of a matrix with twice as
/// many rows.
pub fn matrix_exp_backward(self_: &Tensor, grad: &Tensor) -> Result<Tensor> {
    square_check_inputs(self_, "matrix_exp_backward")?;
    let adjoint = mh(self_)?;
    let mut sizes = adjoint.sizes();
    let (n, last) = (adjoint.try_size(-1)?, sizes.len() - 1);
    sizes[last] = 2 * n;
    sizes[last - 1] = 2 * n;
    let (dtype, device) = (Some(grad.dtype()), Some(grad.device()));
    let blocks = ops::zeros::call(&sizes, dtype, None, device, None)?;
    let block = |t: &Tensor, row: i64, column: i64| {
        ops::narrow::call(&ops::narrow::call(t, -2, row, n)?, -1, column, n)
    };
    ops::copy_::call(&block(&blocks, 0, 0)?, &adjoint, false)?;
    ops::copy_::call(&block(&blocks, n, n)?, &adjoint, false)?;
    ops::copy_::call(&block(&blocks, 0, n)?, grad, false)?;
    block(&ops::matrix_exp::call(&blocks)?, 0, n)
}

/// `_int_mm`: the product of 8-bit integers in `int32`.
pub fn _int_mm_out(self_: &Tensor, mat2: &Tensor, out: &Tensor) -> Result<Tensor> {
    const NAME: &str = "int_mm_out_cpu";
    for (tensor, name) in [(self_, "self"), (mat2, "mat2")] {
        torch_check!(
            tensor.dim() == 2,
            "{NAME}: Expected {name} to be of dimension 2 but got {}",
            tensor.dim()
        );
    }
    let (sizes1, sizes2) = (self_.sizes(), mat2.sizes());
    torch_check!(
        sizes1[1] == sizes2[0],
        "{NAME}: self.size(1) needs to match mat2.size(0) but got {} and {}",
        sizes1[1],
        sizes2[0]
    );
    torch_check!(
        matches!(self_.dtype(), ScalarType::Char | ScalarType::Byte),
        "{NAME}: Expected self dtype to be int8 or uint8 but got {}",
        self_.dtype()
    );
    torch_check!(
        mat2.dtype() == ScalarType::Char,
        "{NAME}: Expected mat2 dtype to be of type int8 but got {}",
        mat2.dtype()
    );
    torch_check!(
        out.dtype() == ScalarType::Int,
        "{NAME}: Expected result dtype to be of type kInt but got {}",
        out.dtype()
    );
    torch_check!(
        *out.sizes() == [sizes1[0], sizes2[1]],
        "{NAME}: Expected result to have the size [{}, {}] but got {:?}",
        sizes1[0],
        sizes2[1],
        out.sizes()
    );
    torch_check!(is_contiguous(out), "{NAME}: Expected result to be contiguous.");
    if out.numel() == 0 || sizes1[1] == 0 {
        return ops::zero_::call(out);
    }
    let wide = |t: &Tensor| ops::to_dtype::call(t, ScalarType::Int, false, false, None);
    ops::mm_out::call(&wide(self_)?, &wide(mat2)?, out)
}

pub fn _int_mm(self_: &Tensor, mat2: &Tensor) -> Result<Tensor> {
    let sizes = [self_.try_size(0)?, mat2.try_size(1)?];
    let (dtype, device) = (Some(ScalarType::Int), Some(self_.device()));
    let out = ops::empty::call(&sizes, dtype, None, device, None, None)?;
    ops::_int_mm_out::call(self_, mat2, &out)
}
