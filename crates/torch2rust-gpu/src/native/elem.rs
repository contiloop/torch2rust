// SPDX-License-Identifier: BSD-3-Clause

//! The types of the elements in memory and in kernels.

use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::prelude::*;
use torch2rust_aten::at_dispatch_stored_types;
use torch2rust_c10::{Result, Scalar, ScalarType, torch_error};

/// A type that tensors on the GPU store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Elem {
    F32,
    F16,
    BF16,
    I64,
    I32,
    U8,
    /// One byte. Memory that was never written can hold any value, and all but 0 mean true.
    Bool,
}

impl Elem {
    /// Any type that can be stored.
    pub fn stored(dtype: ScalarType) -> Result<Elem> {
        Ok(match dtype {
            ScalarType::Float => Elem::F32,
            ScalarType::Half => Elem::F16,
            ScalarType::BFloat16 => Elem::BF16,
            ScalarType::Long => Elem::I64,
            ScalarType::Int => Elem::I32,
            ScalarType::Byte => Elem::U8,
            ScalarType::Bool => Elem::Bool,
            ScalarType::Double => {
                return Err(torch_error!(
                    Type,
                    "The GPU does not support float64. Please use float32 instead."
                ));
            }
            other => {
                return Err(torch_error!(NotImplemented, "the GPU has no kernels for {other}"));
            }
        })
    }

    /// A type that kernels compute with. The types with half precision can only be stored and
    /// converted.
    pub fn computed(dtype: ScalarType, name: &str) -> Result<Elem> {
        match Elem::stored(dtype) {
            Ok(Elem::F16 | Elem::BF16) => Err(torch_error!(
                NotImplemented,
                "\"{name}\" not implemented for '{dtype}' on the GPU"
            )),
            elem => elem,
        }
    }

    /// A type for functions of real numbers.
    pub fn floating(dtype: ScalarType, name: &str) -> Result<Elem> {
        match dtype {
            ScalarType::Float => Ok(Elem::F32),
            _ => Err(torch_error!(
                NotImplemented,
                "\"{name}\" not implemented for '{dtype}' on the GPU"
            )),
        }
    }

    /// How kernels see the bytes. A `bool` is a byte that they compare with 0.
    pub fn ty(self) -> ElemType {
        match self {
            Elem::F32 => ElemType::Float(FloatKind::F32),
            Elem::F16 => ElemType::Float(FloatKind::F16),
            Elem::BF16 => ElemType::Float(FloatKind::BF16),
            Elem::I64 => ElemType::Int(IntKind::I64),
            Elem::I32 => ElemType::Int(IntKind::I32),
            Elem::U8 | Elem::Bool => ElemType::UInt(UIntKind::U8),
        }
    }

    pub fn nbytes(self) -> usize {
        match self {
            Elem::I64 => 8,
            Elem::F32 | Elem::I32 => 4,
            Elem::F16 | Elem::BF16 => 2,
            Elem::U8 | Elem::Bool => 1,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Elem::F32 | Elem::F16 | Elem::BF16)
    }
}

/// The number as an element of the type. Fails if the type has no such number.
pub(crate) fn checked(value: Scalar, dtype: ScalarType) -> Result<Scalar> {
    at_dispatch_stored_types!(dtype, "number", E => value.to::<E>().map(Scalar::from))
}

/// Reads an element as another type. A `bool` is a byte that is not 0.
#[cube]
pub(crate) fn load<E: Numeric, S: Numeric>(
    memory: &[E],
    place: u32,
    #[comptime] is_bool: bool,
) -> S {
    let value = memory[place as usize];
    if is_bool { S::cast_from(value != E::from_int(0)) } else { S::cast_from(value) }
}

/// Whether a number is NaN. Integers never are.
#[cube]
#[allow(clippy::eq_op)]
pub(crate) fn is_nan<S: Numeric>(x: S) -> bool {
    x != x
}
