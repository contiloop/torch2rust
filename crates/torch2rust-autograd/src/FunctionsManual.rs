// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/FunctionsManual.h (missing: every function that no operator of stage 1 calls)
//   partial torch/csrc/autograd/FunctionsManual.cpp (missing: every function that no operator of stage 1 calls)

//! The formulas that are too long for `derivatives.yaml`.
//!
//! Each family has a file in `functions_manual/`. The generated code says which functions it needs
//! and with which signature.
//!
//! While the graph of a second derivative is recorded ([`GradMode::is_enabled`]), a formula must not
//! change a tensor in place that another step needs.

use crate::function::{IndexRange, VariableList};
use crate::functions::tensor::to_options;
use torch2rust_aten::expand_utils::{infer_size, is_expandable_to};
use torch2rust_aten::native::linear_algebra_utils::{
    get_epsilon, linalg_solve_is_vector_rhs, parse_qr_mode,
};
use torch2rust_aten::native::type_properties::result_type;
use torch2rust_aten::reduction::Reduction;
use torch2rust_aten::wrap_dim_utils::dim_list_to_bitset;
use torch2rust_aten::{Tensor, TensorGeometry, ops};
use torch2rust_c10::{
    Complex, DimVector, GradMode, Layout, MemoryFormat, Result, Scalar, ScalarType, TensorOptions,
    maybe_wrap_dim, torch_check, torch_error,
};

// ---------------------------------------------------------------------------------------------------
// The places of the gradients

/// Counts the inputs of an operator while the generated code assigns them to its arguments.
#[derive(Debug, Default)]
pub struct IndexRangeGenerator {
    next: usize,
}

impl IndexRangeGenerator {
    pub fn range(&mut self, size: usize) -> IndexRange {
        self.next += size;
        IndexRange { start: self.next - size, end: self.next }
    }

    pub fn size(&self) -> usize {
        self.next
    }
}

pub fn copy_range(out: &mut VariableList, range: IndexRange, tensor: impl Into<Option<Tensor>>) {
    out[range.start] = tensor.into();
}

pub fn copy_range_list(out: &mut VariableList, range: IndexRange, tensors: Vec<Tensor>) {
    for (out, tensor) in out[range.start..range.end].iter_mut().zip(tensors) {
        *out = Some(tensor);
    }
}

// ---------------------------------------------------------------------------------------------------
// Helpers

const ONE: Scalar = Scalar::Long(1);

pub fn not_implemented(name: &str, reason: &str) -> Result<Tensor> {
    let space = if reason.is_empty() { "" } else { " " };
    Err(torch_error!(
        NotImplemented,
        "the derivative for '{name}' is not implemented.{space}{reason}"
    ))
}

/// For real numbers, a tensor is its own conjugate, and asking the operator would only cost time.
fn conj(tensor: &Tensor) -> Result<Tensor> {
    if tensor.is_complex() { ops::conj::call(tensor) } else { Ok(tensor.shallow_clone()) }
}

/// No operator computes with complex numbers yet, so a real input never gets a complex gradient.
pub fn handle_r_to_c(self_st: ScalarType, gradient_result: &Tensor) -> Result<Tensor> {
    if !self_st.is_complex_type() && gradient_result.is_complex() {
        return ops::real::call(gradient_result);
    }
    Ok(gradient_result.shallow_clone())
}

pub fn maybe_multiply(t: &Tensor, s: Scalar) -> Result<Tensor> {
    if s.equal(1i64) { Ok(t.shallow_clone()) } else { ops::mul_scalar::call(t, s) }
}

fn scalar_like(value: f64, tensor: &Tensor) -> Result<Tensor> {
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = tensor.options();
    ops::scalar_tensor::call(Scalar::Double(value), dtype_opt, layout_opt, device_opt, None)
}

fn zeros(sizes: &[i64], options: TensorOptions) -> Result<Tensor> {
    let TensorOptions { dtype_opt, layout_opt, device_opt, .. } = options;
    ops::zeros::call(sizes, dtype_opt, layout_opt, device_opt, None)
}

fn zeros_like(tensor: &Tensor) -> Result<Tensor> {
    ops::zeros_like::call(tensor, None, None, None, None, Some(MemoryFormat::Contiguous))
}

/// `grad` where the condition holds and 0 elsewhere.
fn grad_where(condition: &Tensor, grad: &Tensor) -> Result<Tensor> {
    ops::where_self::call(condition, grad, &scalar_like(0.0, grad)?)
}

/// `a * b`. Writes to `a` if nobody can notice.
///
/// The original always does so while no gradients are recorded, and fails if `b` has more elements.
fn mul_reusing(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    if !GradMode::is_enabled() && is_expandable_to(&b.sizes(), &a.sizes()) {
        ops::mul_::call(a, b)
    } else {
        ops::mul::call(a, b)
    }
}

fn sum_dims(tensor: &Tensor, dims: &[i64], keepdim: bool) -> Result<Tensor> {
    ops::sum_dim_intlist::call(tensor, Some(dims), keepdim, None)
}

/// The number of elements that a reduction over `dims` puts together.
fn safe_size(sizes: &[i64], dims: &[i64]) -> Result<i64> {
    if sizes.is_empty() {
        return Ok(1);
    }
    let size = |dim: &i64| Ok(sizes[maybe_wrap_dim(*dim, sizes.len() as i64, true)? as usize]);
    dims.iter().map(size).product()
}

pub fn reverse_list(list: &[i64]) -> Result<DimVector> {
    Ok(list.iter().rev().copied().collect())
}

/// Puts back the dimensions that a reduction has removed. `None` stands for all.
fn unsqueeze_multiple(t: &Tensor, dims: Option<&[i64]>, rank: i64) -> Result<Tensor> {
    if let Some([dim]) = dims {
        return ops::unsqueeze::call(t, *dim);
    }
    let mask = dims.map(|dims| dim_list_to_bitset(dims, rank)).transpose()?;
    let mut result = t.shallow_clone();
    for dim in (0..rank).filter(|dim| mask.is_none_or(|mask| mask.has(*dim as usize))) {
        result = ops::unsqueeze::call(&result, dim)?;
    }
    Ok(result)
}

include!("functions_manual/pointwise.rs");
include!("functions_manual/reductions.rs");
include!("functions_manual/shapes.rs");
include!("functions_manual/random.rs");
include!("functions_manual/linalg.rs");
include!("functions_manual/fft.rs");
include!("functions_manual/convolution.rs");
include!("functions_manual/layers.rs");
include!("functions_manual/loss.rs");
include!("functions_manual/optim.rs");
include!("functions_manual/sparse.rs");
include!("functions_manual/amp.rs");
include!("functions_manual/core.rs");
