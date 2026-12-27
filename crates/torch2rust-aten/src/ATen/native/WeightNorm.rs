// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported aten/src/ATen/native/WeightNorm.cpp
//   replaced aten/src/ATen/native/cpu/WeightNormKernel.cpp
//   replaced aten/src/ATen/native/cpu/WeightNormKernel.h
//   replaced aten/src/ATen/native/cuda/WeightNorm.cu
//   replaced aten/src/ATen/native/mps/operations/WeightNorm.mm

use crate::{Tensor, ops};
use torch2rust_c10::{
    DimVector, MemoryFormat, Result, ScalarType, torch_check, torch_check_not_implemented,
};

pub fn norm_except_dim(v: &Tensor, pow: i64, dim: i64) -> Result<Tensor> {
    if dim == -1 {
        return ops::norm::call(v, pow.into());
    }
    if dim != 0 && dim != v.dim() - 1 {
        return ops::transpose::call(
            &norm_except_dim(&ops::transpose::call(v, 0, dim)?, pow, 0)?,
            0,
            dim,
        );
    }
    let n = v.try_size(dim)?;
    let mut sizes = DimVector::from_elem(1, v.dim() as usize);
    sizes[dim as usize] = n;
    let (shape, axis) = if dim == 0 { ([n, -1], 1) } else { ([-1, n], 0) };
    let matrix = ops::view::call(&ops::contiguous::call(v, MemoryFormat::Contiguous)?, &shape)?;
    ops::view::call(
        &ops::norm_scalaropt_dim::call(&matrix, Some(pow.into()), &[axis], false)?,
        &sizes,
    )
}

pub fn weight_norm(v: &Tensor, g: &Tensor, dim: i64) -> Result<Tensor> {
    torch_check!(
        v.device() == g.device(),
        "weight_norm: expected v_in and g_in to be on the same device, but v_in is on {} and g_in is on {}",
        v.device(),
        g.device()
    );
    let v = v.try_contiguous()?;
    let g = g.try_contiguous()?;
    if dim == 0 || dim == v.dim() - 1 {
        Ok(ops::_weight_norm_interface::call(&v, &g, dim)?.0)
    } else {
        v.try_mul(&g.try_div(&ops::norm_except_dim::call(&v, 2, dim)?)?)
    }
}

/// Unlike the upstream raw pointer loops, validate the number of coefficients
/// before reshaping or reducing, including for a zero-length channel axis.
fn layout(v: &Tensor, g: &Tensor, dim: i64) -> Result<DimVector> {
    let size = v.sizes();
    torch_check!(
        !size.is_empty() && (dim == 0 || dim == size.len() as i64 - 1),
        "fused kernels can only be applied for first or last dim"
    );
    let channels = size[dim as usize];
    torch_check!(
        channels > 0 && g.numel() == channels,
        "weight_norm expected one gain per channel and a nonempty channel axis"
    );
    torch_check!(
        v.device() == g.device() && v.dtype() == g.dtype(),
        "weight_norm expected matching devices and dtypes"
    );
    torch_check_not_implemented!(
        v.is_floating_point(),
        "weight_norm_kernel not implemented for '{:?}'",
        v.dtype()
    );
    let mut shape = DimVector::from_elem(1, size.len());
    shape[dim as usize] = channels;
    Ok(shape)
}

fn accumulate(v: &Tensor) -> ScalarType {
    if v.dtype().is_reduced_floating_type() { ScalarType::Float } else { v.dtype() }
}

// CPU and CUDA keep the high-precision norms for backward. The MPS
// interface returns a tensor with the gain's dtype.
fn saved_type(g: &Tensor) -> ScalarType {
    if g.device().is_mps() { g.dtype() } else { accumulate(g) }
}

pub fn interface(v: &Tensor, g: &Tensor, dim: i64) -> Result<(Tensor, Tensor)> {
    let shape = layout(v, g, dim)?;
    let dtype = accumulate(v);
    let v = v.try_contiguous()?.try_to(dtype)?;
    let norm = norm_except_dim(&v, 2, dim)?;
    let gain = ops::reshape::call(&g.try_to(dtype)?, &shape)?;
    let w = v.try_mul(&gain.try_div(&norm)?)?.try_to(g.dtype())?;
    let norm = ops::reshape::call(&norm.try_to(saved_type(g))?, &g.sizes())?;
    let norm = if g.is_contiguous(MemoryFormat::Contiguous) {
        ops::as_strided::call(&norm, &g.sizes(), &g.strides(), None)?
    } else {
        norm
    };
    Ok((w, norm))
}

fn backward_inputs(
    grad: &Tensor,
    v: &Tensor,
    g: &Tensor,
    norm: &Tensor,
    dim: i64,
) -> Result<DimVector> {
    let shape = layout(v, g, dim)?;
    torch_check!(
        grad.sizes() == v.sizes() && grad.dtype() == v.dtype(),
        "expected grad_w to match saved_v"
    );
    torch_check!(norm.sizes() == g.sizes(), "expected one saved norm per gain");
    for (name, t) in [("saved_v", v), ("saved_g", g), ("saved_norms", norm)] {
        torch_check!(t.is_contiguous(MemoryFormat::Contiguous), "{name} must be contiguous");
    }
    Ok(shape)
}

fn dot(grad: &Tensor, v: &Tensor, shape: &[i64], dim: i64) -> Result<Tensor> {
    let n = shape[dim as usize];
    let (matrix, axis) = if dim == 0 { ([n, -1], 1) } else { ([-1, n], 0) };
    let product = ops::reshape::call(&grad.try_mul(v)?, &matrix)?;
    ops::view::call(&ops::sum_dim_intlist::call(&product, Some(&[axis]), false, None)?, shape)
}

pub fn interface_backward(
    grad: &Tensor,
    v: &Tensor,
    g: &Tensor,
    norm: &Tensor,
    dim: i64,
) -> Result<(Tensor, Tensor)> {
    let shape = backward_inputs(grad, v, g, norm, dim)?;
    let dtype = accumulate(v);
    torch_check!(norm.dtype() == saved_type(g), "unexpected dtype for saved norms");
    let grad = grad.try_contiguous()?.try_to(dtype)?;
    let x = v.try_to(dtype)?;
    let n = ops::view::call(&norm.try_to(dtype)?, &shape)?;
    let dg = dot(&grad, &x, &shape, dim)?.try_div(&n)?;
    let a = ops::view::call(&g.try_to(dtype)?, &shape)?.try_div(&n)?;
    let b = a.try_mul(&dg)?.try_div(&n)?;
    let dv = a.try_mul(&grad)?.try_sub(&b.try_mul(&x)?)?;
    Ok((dv.try_to(v.dtype())?, ops::view::call(&dg.try_to(g.dtype())?, &g.sizes())?))
}

/// When building the backward graph PyTorch casts the saved norm back to
/// the gain dtype and keeps the projection inside the multiplication.
pub fn differentiable_backward(
    grad: &Tensor,
    v: &Tensor,
    g: &Tensor,
    norm: &Tensor,
    dim: i64,
) -> Result<(Tensor, Tensor)> {
    torch_check!(grad.is_contiguous(MemoryFormat::Contiguous), "grad_w must be contiguous");
    let shape = backward_inputs(grad, v, g, norm, dim)?;
    let n = norm.try_to(g.dtype())?;
    let sum = dot(grad, v, &shape, dim)?;
    let projection = v.try_mul(&sum.try_div(&n.try_mul(&n)?)?)?;
    let dv = g.try_div(&n)?.try_mul(&grad.try_sub(&projection)?)?;
    Ok((dv, sum.try_div(&n)?))
}
