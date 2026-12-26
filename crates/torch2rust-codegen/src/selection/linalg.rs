// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
mm bmm matmul addmm baddbmm dot mv einsum linear outer addmm_ baddbmm_
";
pub const INTERNAL_OPERATORS: &str = "
addmv addmv_
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (12, 29, 0);
