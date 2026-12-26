// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
sum mean var std max min amax amin argmax argmin prod cumsum any all norm linalg_vector_norm topk
sort softmax _softmax log_softmax _log_softmax cumsum_
";
pub const INTERNAL_OPERATORS: &str = "
cumprod _safe_softmax
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &["sort", "topk", "cumsum", "cumsum_", "prod", "cumprod"];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (23, 112, 35);
