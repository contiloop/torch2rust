// SPDX-License-Identifier: BSD-3-Clause

//! The functions that formulas call (`torch/csrc/autograd/FunctionsManual.h`). Those that no test
//! runs come from the generator and return errors.

use super::function::VariableList;
use crate::aten::ops;
use crate::aten::tensor::{Tensor, TensorGeometry};
use torch2rust_c10::{
    DimVector, Layout, Result, Scalar, ScalarType, TensorOptions, torch_check, torch_error,
};

include!(concat!(env!("OUT_DIR"), "/functions_manual.rs"));

// This runtime only has double tensors. Evaluate the generated formula at that precision.
pub fn nll_loss2d_jvp(
    tangent: Tensor,
    weight: Option<&Tensor>,
    _reduction: i64,
    evaluate: impl FnOnce(Tensor, Option<&Tensor>) -> Result<Tensor>,
) -> Result<Tensor> {
    evaluate(tangent, weight)
}

/// The places of the gradients of one argument.
#[derive(Debug, Clone, Copy)]
pub struct IndexRange {
    pub start: usize,
    pub end: usize,
}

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

pub fn handle_r_to_c(_self_st: ScalarType, gradient_result: &Tensor) -> Result<Tensor> {
    Ok(Clone::clone(gradient_result))
}

pub fn maybe_multiply(t: &Tensor, s: Scalar) -> Result<Tensor> {
    if s.equal(1i64) { Ok(Clone::clone(t)) } else { ops::mul_scalar::call(t, s) }
}

pub fn mul_tensor_backward(grad: &Tensor, other: &Tensor, self_st: ScalarType) -> Result<Tensor> {
    handle_r_to_c(self_st, &ops::mul::call(grad, &ops::conj::call(other)?)?)
}

/// Gives the gradient to `self` where it lies between the limits.
pub fn clamp_backward_tensor(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
) -> Result<Tensor> {
    select(grad, self_, min, max, |x, min, max| (min..=max).contains(&x))
}

pub fn clamp_backward_min_max(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
    grad_input_mask: [bool; 2],
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    let for_min = grad_input_mask[0]
        .then(|| select(grad, self_, min, max, |x, min, max| x < min && min < max));
    let for_max = grad_input_mask[1].then(|| select(grad, self_, min, max, |x, _, max| x > max));
    Ok((for_min.transpose()?, for_max.transpose()?))
}

fn select(
    grad: &Tensor,
    self_: &Tensor,
    min: Option<&Tensor>,
    max: Option<&Tensor>,
    is_selected: impl Fn(f64, f64, f64) -> bool,
) -> Result<Tensor> {
    let count = self_.numel() as usize;
    let or = |limit: Option<&Tensor>, default| limit.map_or(vec![default; count], Tensor::to_vec);
    let (min, max) = (or(min, f64::NEG_INFINITY), or(max, f64::INFINITY));
    let (grad, x) = (grad.to_vec(), self_.to_vec());
    torch_check!(grad.len() == count, "the gradient has another size");
    let result = Tensor::new(&self_.sizes())?;
    result.write(|out| {
        for i in 0..count {
            out[i] = if is_selected(x[i], min[i], max[i]) { grad[i] } else { 0.0 };
        }
    })?;
    Ok(result)
}
