// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
rand randn randint randint_like randperm rand_like randn_like uniform_ normal_ bernoulli_ dropout multinomial
bernoulli dropout_ normal normal_functional exponential_ geometric_ cauchy_ log_normal_
";
pub const INTERNAL_OPERATORS: &str = "
random_
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &["multinomial"];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (20, 58, 4);
