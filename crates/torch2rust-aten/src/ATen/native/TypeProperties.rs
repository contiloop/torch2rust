// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/TypeProperties.h
//   partial aten/src/ATen/native/TypeProperties.cpp (missing: is_quantized, is_sparse, is_nested, is_neg, is_conj, _has_compatible_shallow_copy_type, type_as)

//! The type of a result whose inputs have different types.
//!
//! The inputs fall into three groups: tensors with dimensions, tensors without, and numbers. A type
//! from a later group counts only if its category (boolean, integer, floating point, complex) is
//! higher than that of the groups before it.

use crate::Tensor;
use torch2rust_c10::{
    Result, Scalar, ScalarType, TensorMeta, get_default_complex_dtype, get_default_dtype,
};

/// What the inputs so far say about the result.
#[derive(Debug, Clone, Copy)]
pub struct ResultTypeState {
    dim_result: ScalarType,
    zero_result: ScalarType,
    wrapped_result: ScalarType,
}

impl Default for ResultTypeState {
    fn default() -> Self {
        let none = ScalarType::Undefined;
        ResultTypeState { dim_result: none, zero_result: none, wrapped_result: none }
    }
}

fn promote_skip_undefined(a: ScalarType, b: ScalarType) -> Result<ScalarType> {
    match (a, b) {
        (ScalarType::Undefined, other) | (other, ScalarType::Undefined) => Ok(other),
        _ => torch2rust_c10::promote_types(a, b),
    }
}

/// The type that a number stands for, which does not depend on how precise it is.
fn default_of_category(dtype: ScalarType) -> ScalarType {
    if dtype.is_complex_type() {
        get_default_complex_dtype()
    } else if dtype.is_floating_type() {
        get_default_dtype()
    } else {
        dtype
    }
}

fn combine_categories(higher: ScalarType, lower: ScalarType) -> Result<ScalarType> {
    if higher.is_complex_type() {
        Ok(higher)
    } else if lower.is_complex_type() {
        // The precision of a floating point type stays.
        if higher.is_floating_type() { higher.to_complex_type() } else { Ok(lower) }
    } else if higher.is_floating_type() {
        Ok(higher)
    } else if higher == ScalarType::Bool || lower.is_floating_type() {
        promote_skip_undefined(higher, lower)
    } else if higher != ScalarType::Undefined {
        Ok(higher)
    } else {
        Ok(lower)
    }
}

impl ResultTypeState {
    pub fn update(&mut self, meta: &TensorMeta) -> Result<()> {
        let is_number = meta.is_wrapped_number();
        let dtype = if is_number { default_of_category(meta.dtype()) } else { meta.dtype() };
        let group = if meta.dim() > 0 {
            &mut self.dim_result
        } else if is_number {
            &mut self.wrapped_result
        } else {
            &mut self.zero_result
        };
        *group = promote_skip_undefined(*group, dtype)?;
        Ok(())
    }

    pub fn update_scalar(&mut self, scalar: Scalar) -> Result<()> {
        let dtype = default_of_category(scalar.scalar_type());
        self.wrapped_result = promote_skip_undefined(self.wrapped_result, dtype)?;
        Ok(())
    }

    pub fn result_type(&self) -> Result<ScalarType> {
        let low = combine_categories(self.zero_result, self.wrapped_result)?;
        combine_categories(self.dim_result, low)
    }
}

/// An input of [`result_type`].
#[derive(Debug, Clone, Copy)]
pub enum TypeSource<'a> {
    Tensor(&'a Tensor),
    Scalar(Scalar),
}

impl<'a> From<&'a Tensor> for TypeSource<'a> {
    fn from(tensor: &'a Tensor) -> Self {
        TypeSource::Tensor(tensor)
    }
}

impl From<Scalar> for TypeSource<'_> {
    fn from(scalar: Scalar) -> Self {
        TypeSource::Scalar(scalar)
    }
}

/// The type of the result of an operation with these inputs.
pub fn result_type<'a, T: Into<TypeSource<'a>>>(
    inputs: impl IntoIterator<Item = T>,
) -> Result<ScalarType> {
    let mut state = ResultTypeState::default();
    for input in inputs {
        match input.into() {
            TypeSource::Tensor(tensor) => tensor.as_impl().with_meta(|meta| state.update(meta))?,
            TypeSource::Scalar(scalar) => state.update_scalar(scalar)?,
        }
    }
    state.result_type()
}
