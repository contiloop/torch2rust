// SPDX-License-Identifier: BSD-3-Clause

//! The types of the elements in memory and in kernels.

use cubecl::ir::{ElemType, FloatKind, IntKind, UIntKind};
use cubecl::prelude::*;
use std::fmt::Display;
use torch2rust_aten::at_dispatch_stored_types;
use torch2rust_c10::{Device, Error, Result, Scalar, ScalarType, torch_error};

/// Device dispatch precedes arithmetic type selection. Empty matrix products
/// that only scale the addend do not enter a matrix kernel.
#[derive(Clone, Copy)]
pub(super) enum Dispatch {
    Product(&'static str),
    Abs,
    ClampScalar,
}

impl Dispatch {
    pub(super) fn check(self, device: Device, dtype: ScalarType) -> Result<()> {
        let name = match self {
            Self::Product(name) if device.is_cuda() && !dtype.is_floating_type() => name,
            Self::Abs if device.is_mps() && dtype == ScalarType::Bool => "abs",
            Self::ClampScalar if device.is_cuda() && dtype == ScalarType::Bool => "clamp",
            _ => return Ok(()),
        };
        Err(torch_error!(NotImplemented, "\"{name}\" not implemented for '{dtype}' on {device}"))
    }
}

/// A type that tensors on the GPU store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Elem {
    F32,
    F16,
    BF16,
    I64,
    I32,
    I16,
    I8,
    U64,
    U32,
    U16,
    U8,
    /// One byte. Memory that was never written can hold any value, and all but 0 mean true.
    Bool,
}

impl Elem {
    /// Any type that can be stored. `name` is that of the operator, for the error.
    pub fn stored(dtype: ScalarType, name: impl Display) -> Result<Elem> {
        Ok(match dtype {
            ScalarType::Float => Elem::F32,
            ScalarType::Half => Elem::F16,
            ScalarType::BFloat16 => Elem::BF16,
            ScalarType::Long => Elem::I64,
            ScalarType::Int => Elem::I32,
            ScalarType::Char => Elem::I8,
            ScalarType::Short => Elem::I16,
            ScalarType::UInt16 => Elem::U16,
            ScalarType::UInt32 => Elem::U32,
            ScalarType::UInt64 => Elem::U64,
            ScalarType::Byte => Elem::U8,
            ScalarType::Bool => Elem::Bool,
            ScalarType::Double => return Err(no_float64(name)),
            other => {
                return Err(torch_error!(
                    NotImplemented,
                    "\"{name}\" not implemented for '{other}' on the GPU"
                ));
            }
        })
    }

    /// The usual arithmetic set. Wide unsigned types have separate dispatch in PyTorch.
    pub fn computed(dtype: ScalarType, name: &str) -> Result<Elem> {
        let elem = Self::stored(dtype, name)?;
        match elem {
            Self::U16 | Self::U32 | Self::U64 => Err(torch_error!(
                NotImplemented,
                "\"{name}\" not implemented for '{dtype}' on the GPU"
            )),
            _ => Ok(elem),
        }
    }

    /// Preserve the storage type for strides and bindings. Widen only intermediate values.
    pub fn opmath(self) -> Self {
        match self {
            Self::F16 | Self::BF16 => Self::F32,
            other => other,
        }
    }

    pub fn real(dtype: ScalarType, name: &str) -> Result<Self> {
        match dtype {
            ScalarType::Half | ScalarType::BFloat16 => Self::stored(dtype, name),
            _ => Self::floating(dtype, name),
        }
    }

    /// A type for functions of real numbers.
    pub fn floating(dtype: ScalarType, name: &str) -> Result<Elem> {
        match dtype {
            ScalarType::Float => Ok(Elem::F32),
            ScalarType::Double => Err(no_float64(name)),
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
            Elem::I8 => ElemType::Int(IntKind::I8),
            Elem::I16 => ElemType::Int(IntKind::I16),
            Elem::U16 => ElemType::UInt(UIntKind::U16),
            Elem::U32 => ElemType::UInt(UIntKind::U32),
            Elem::U64 => ElemType::UInt(UIntKind::U64),
            Elem::U8 | Elem::Bool => ElemType::UInt(UIntKind::U8),
        }
    }

    pub fn nbytes(self) -> usize {
        match self {
            Elem::I64 | Elem::U64 => 8,
            Elem::F32 | Elem::I32 | Elem::U32 => 4,
            Elem::F16 | Elem::BF16 | Elem::I16 | Elem::U16 => 2,
            Elem::U8 | Elem::Bool | Elem::I8 => 1,
        }
    }

    pub fn is_float(self) -> bool {
        matches!(self, Elem::F32 | Elem::F16 | Elem::BF16)
    }
}

/// The error for `float64`, which no kernel has. A Mac has no GPU of NVIDIA, and no other system has `mps`.
#[cold]
fn no_float64(name: impl Display) -> Error {
    if cfg!(target_os = "macos") {
        torch_error!(Type, "The GPU does not support float64. Please use float32 instead.")
    } else {
        no_float64_on_cuda(name)
    }
}

/// GPUs of NVIDIA have the type, but nobody could test kernels for it, and those of `mps` cannot have it.
#[cold]
pub(super) fn no_float64_on_cuda(name: impl Display) -> Error {
    torch_error!(
        NotImplemented,
        "\"{name}\" is not implemented for 'float64' on the device 'cuda' of torch2rust, where no tensor can \
         have this type. Please use float32 instead."
    )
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
