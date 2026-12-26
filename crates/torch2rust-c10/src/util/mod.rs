// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced c10/util/ArrayRef.h
//   replaced c10/util/BFloat16.h
//   replaced c10/util/BFloat16-inl.h
//   replaced c10/util/BFloat16-math.h
//   replaced c10/util/Half.h
//   replaced c10/util/Half-inl.h
//   replaced c10/util/Half.cpp
//   replaced c10/util/Optional.h
//   replaced c10/util/Optional.cpp
//   replaced c10/util/SmallVector.h
//   replaced c10/util/SmallVector.cpp
//   replaced c10/util/intrusive_ptr.h
//   replaced c10/util/intrusive_ptr.cpp
//   replaced c10/util/safe_numerics.h
//   replaced torch/headeronly/util/BFloat16.h
//   replaced torch/headeronly/util/Half.h
//   replaced torch/headeronly/util/HeaderOnlyArrayRef.h

//! `c10/util`.
//!
//! The standard library, `half` and `smallvec` take the place of the files listed above.

pub mod complex;
#[path = "DimVector.rs"]
pub mod dim_vector;
#[path = "Exception.rs"]
pub mod exception;
pub mod first_use;
pub mod fork;
pub mod sin_cos;
pub mod strides;
#[path = "TypeCast.rs"]
pub mod type_cast;
pub mod warnings;
