// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
rand randn randint randint_like randperm rand_like randn_like uniform_ normal_ bernoulli_ dropout multinomial
bernoulli dropout_ normal normal_functional exponential_ geometric_ cauchy_ log_normal_
poisson binomial _standard_gamma _standard_gamma_grad _sample_dirichlet _dirichlet_grad
rrelu rrelu_ rrelu_with_noise rrelu_with_noise_ rrelu_with_noise_backward _fused_dropout _fill_mem_eff_dropout_mask_
_philox_key_split _philox_key_fold_in _philox_normal_ _philox_uniform_
_sobol_engine_draw _sobol_engine_ff_ _sobol_engine_initialize_state_ _sobol_engine_scramble_
native_dropout native_dropout_backward feature_dropout feature_dropout_ alpha_dropout alpha_dropout_ feature_alpha_dropout feature_alpha_dropout_
";
pub const INTERNAL_OPERATORS: &str = "
random_
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (49, 88, 4);
