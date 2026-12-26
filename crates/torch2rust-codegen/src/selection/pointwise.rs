// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
divide divide_ true_divide true_divide_ floor_divide floor_divide_ fmod fmod_ remainder remainder_ rsub frac frac_ trunc trunc_ fix fix_
add sub mul div neg pow sqrt rsqrt exp log log1p abs sin cos tanh sigmoid relu gelu silu leaky_relu
clamp clamp_min clamp_max reciprocal square sign floor ceil round add_ sub_ mul_ div_ addcmul_
addcdiv_ lerp_ eq ne lt le gt ge logical_and logical_or logical_not where masked_fill masked_fill_
maximum minimum isnan isfinite equal allclose abs_ addcdiv addcmul ceil_ clamp_ clamp_max_
clamp_min_ cos_ eq_ exp_ floor_ ge_ gelu_ gt_ le_ leaky_relu_ lerp log1p_ log_ logical_and_
logical_not_ logical_or_ lt_ ne_ neg_ pow_ reciprocal_ relu_ round_ rsqrt_ sigmoid_ sign_ silu_ sin_
sqrt_ square_ tanh_ real imag resolve_conj resolve_neg is_conj is_neg is_complex isreal complex polar angle conj_physical conj_physical_ sgn_
";
pub const INTERNAL_OPERATORS: &str = "
_conj _conj_physical isclose log_sigmoid log_sigmoid_forward
";
pub const WITHOUT_GPU_KERNEL: &[&str] = &[];
pub const FROM_EVERY_BACKEND: &[&str] = &[];
pub const HAND_WRITTEN_METHODS: &[&str] = &[];

// Public names, overloads and overloads with named dimensions.
#[cfg(test)]
pub const COUNTS: (usize, usize, usize) = (122, 253, 0);
