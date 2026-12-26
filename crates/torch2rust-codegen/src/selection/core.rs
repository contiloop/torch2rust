// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
requires_grad_ detach detach_ to _to_copy item _local_scalar_dense
";
pub const INTERNAL_OPERATORS: &str = "";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &["to"];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (7, 10, 0);
