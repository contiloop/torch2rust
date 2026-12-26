// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
conv1d conv2d _convolution convolution_backward max_pool2d avg_pool2d adaptive_avg_pool2d
";
pub const INTERNAL_OPERATORS: &str = "
max_pool2d_with_indices _adaptive_avg_pool2d convolution _convolution_mode convolution_overrideable
convolution_backward_overrideable
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &["convolution_overrideable", "convolution_backward_overrideable"];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (7, 12, 0);
