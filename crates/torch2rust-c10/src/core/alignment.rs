// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/alignment.h (missing: gPagesize, gAlloc_threshold_thp, hardware_destructive_interference_size)

//! Alignment of tensor memory.

/// Bytes to which the address of every CPU allocation is aligned (`gAlignment`). It is enough for
/// AVX-512, and the original uses it on every desktop and server platform.
pub const ALIGNMENT: usize = 64;
