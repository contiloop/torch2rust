// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "";
pub const INTERNAL_OPERATORS: &str = "
_fused_sgd_ _fused_adam_ _fused_adamw_
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (0, 0, 0);
