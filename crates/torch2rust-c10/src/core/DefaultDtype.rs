// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  c10/core/DefaultDtype.h
//   ported  c10/core/DefaultDtype.cpp

//! The type of floating point tensors that are created without a type.

use crate::{Result, ScalarType, torch_check_type};
use std::sync::atomic::{AtomicI8, Ordering};

static DEFAULT_DTYPE: AtomicI8 = AtomicI8::new(ScalarType::Float as i8);

/// Sets the default for the whole process.
#[track_caller]
pub fn set_default_dtype(dtype: ScalarType) {
    try_set_default_dtype(dtype).unwrap_or_else(|error| panic!("{error}"));
}

/// Like [`set_default_dtype`], but returns the error: `Type` for a type that is no floating point one.
pub fn try_set_default_dtype(dtype: ScalarType) -> Result<()> {
    torch_check_type!(
        dtype.is_floating_type(),
        "only floating-point types are supported as the default type"
    );
    DEFAULT_DTYPE.store(dtype as i8, Ordering::Relaxed);
    Ok(())
}

pub fn get_default_dtype() -> ScalarType {
    ScalarType::from_i8(DEFAULT_DTYPE.load(Ordering::Relaxed)).unwrap_or(ScalarType::Float)
}

/// The complex type that belongs to the default type.
pub fn get_default_complex_dtype() -> ScalarType {
    match get_default_dtype() {
        ScalarType::Half => ScalarType::ComplexHalf,
        ScalarType::Double => ScalarType::ComplexDouble,
        _ => ScalarType::ComplexFloat,
    }
}
