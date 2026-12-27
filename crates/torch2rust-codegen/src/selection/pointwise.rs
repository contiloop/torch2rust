// SPDX-License-Identifier: BSD-3-Clause

pub const OPERATORS: &str = "
_add_relu _add_relu_ glu glu_backward glu_backward_jvp glu_jvp hardsigmoid hardsigmoid_ hardsigmoid_backward hardswish hardswish_ hardswish_backward hardtanh hardtanh_ hardtanh_backward infinitely_differentiable_gelu_backward mish mish_ mish_backward relu6 relu6_ softplus softplus_backward softshrink softshrink_backward
prelu _prelu_kernel _prelu_kernel_backward hardshrink hardshrink_backward threshold threshold_ celu celu_ selu selu_ elu elu_ elu_backward
special_airy_ai special_bessel_j0 special_bessel_j1 special_bessel_y0 special_bessel_y1 special_modified_bessel_i0 special_modified_bessel_i1 special_modified_bessel_k0 special_modified_bessel_k1 special_scaled_modified_bessel_k0 special_scaled_modified_bessel_k1 special_spherical_bessel_j0
_conj_copy _rowwise_prune frexp isin hash_tensor
digamma digamma_ lgamma lgamma_ mvlgamma mvlgamma_ polygamma polygamma_ igamma igamma_ igammac igammac_ i0 i0_ special_digamma special_psi special_gammaln special_polygamma special_multigammaln special_gammainc special_gammaincc special_i0 special_i0e special_i1 special_i1e special_zeta
copysign copysign_ ldexp ldexp_ nan_to_num nan_to_num_ logaddexp logaddexp2 logit logit_ float_power float_power_ nextafter nextafter_ xlogy xlogy_ special_xlogy special_xlog1py special_logit
erf erf_ erfc erfc_ erfinv erfinv_ special_erf special_erfc special_erfinv special_erfcx special_expit special_expm1 special_exp2 special_sinc special_log1p special_ndtr special_ndtri special_log_ndtr special_entr special_round special_chebyshev_polynomial_t special_chebyshev_polynomial_u special_chebyshev_polynomial_v special_chebyshev_polynomial_w special_hermite_polynomial_h special_hermite_polynomial_he special_laguerre_polynomial_l special_legendre_polynomial_p special_shifted_chebyshev_polynomial_t special_shifted_chebyshev_polynomial_u special_shifted_chebyshev_polynomial_v special_shifted_chebyshev_polynomial_w
acos acos_ asin asin_ atan atan_ acosh acosh_ asinh asinh_ atanh atanh_ sinh sinh_ cosh cosh_ tan tan_ exp2 exp2_ expm1 expm1_ log2 log2_ log10 log10_ sinc sinc_ arccos arccos_ arcsin arcsin_ arctan arctan_ arccosh arccosh_ arcsinh arcsinh_ arctanh arctanh_ arctan2 arctan2_ deg2rad deg2rad_ rad2deg rad2deg_ atan2 atan2_
bitwise_and bitwise_and_ bitwise_or bitwise_or_ bitwise_xor bitwise_xor_ bitwise_not bitwise_not_ logical_xor logical_xor_
bitwise_left_shift bitwise_left_shift_ bitwise_right_shift bitwise_right_shift_ __and__ __iand__ __or__ __ior__ __xor__ __ixor__
__lshift__ __ilshift__ __rshift__ __irshift__
gcd gcd_ lcm lcm_ fmin fmax hypot hypot_ heaviside heaviside_ signbit isinf isposinf isneginf
positive absolute absolute_ negative negative_ multiply multiply_ subtract subtract_ clip clip_ not_equal not_equal_ greater greater_ greater_equal greater_equal_ less less_ less_equal less_equal_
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
pub const COUNTS: (usize, usize, usize) = (362, 767, 0);
