// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/util/DimVector.h (missing: SymDimVector)

//! A list of sizes or strides that needs no allocation for tensors of few dimensions.

use crate::sizes_and_strides::MAX_INLINE_SIZE;
use smallvec::SmallVec;

pub type DimVector = SmallVec<[i64; MAX_INLINE_SIZE]>;
