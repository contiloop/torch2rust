// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const ELEMENTWISE: &[Case] = cases! {
    "view_as_complex, conj, view_as_real" [&[3,2]], |x| {
        let z=ops::view_as_complex::call(&x[0])?.try_conj()?;
        ops::view_as_real::call(&z.try_resolve_conj()?)
    };
    "negative view" [M], |x| ops::_neg_view::call(&x[0])?.try_resolve_neg();
    "complex and conjugate" [M,M], |x| {
        let z=ops::complex::call(&x[0],&x[1])?;
        ops::view_as_real::call(&ops::_conj_physical::call(&z)?)
    };
    "conjugate in place" [M,M], |x| {
        let z=ops::complex::call(&x[0],&x[1])?;
        ops::view_as_real::call(&ops::conj_physical_::call(&z)?)
    };
    "angle" [&[3,2]], |x| ops::view_as_complex::call(&x[0])?.try_angle();
    "polar" [M,M], |x| ops::view_as_real::call(&ops::polar::call(&x[0],&x[1])?);
    "add" [M, &[3]], |x| x[0].try_add(&x[1]);
    "add_scalar" [M], |x| x[0].try_add_scalar(1.5);
    "sub" [M, &[2, 1]], |x| x[0].try_sub(&x[1]);
    "sub_scalar" [M], |x| x[0].try_sub_scalar(1.5);
    "mul" [M, &[3]], |x| x[0].try_mul(&x[1]);
    "mul with itself" [M], |x| x[0].try_mul(&x[0]);
    "mul_scalar" [M], |x| x[0].try_mul_scalar(1.5);
    "div" [M, &[1, 3]], |x| x[0].try_div(&x[1]);
    "div_scalar" [M], |x| x[0].try_div_scalar(1.5);
    "neg" [M], |x| x[0].try_neg();
    "abs" [M], |x| x[0].try_sub_scalar(1.013)?.try_abs();
    "sgn" [M], |x| ops::sgn::call(&x[0]);
    "sign" [M], |x| ops::sign::call(&x[0]);
    "square" [M], |x| ops::square::call(&x[0]);
    "sqrt" [M], |x| x[0].try_sqrt();
    "rsqrt" [M], |x| ops::rsqrt::call(&x[0]);
    "reciprocal" [M], |x| ops::reciprocal::call(&x[0]);
    "exp" [M], |x| x[0].try_exp();
    "log" [M], |x| x[0].try_log();
    "log1p" [M], |x| ops::log1p::call(&x[0]);
    "sin" [M], |x| x[0].try_sin();
    "cos" [M], |x| x[0].try_cos();
    "tanh" [M], |x| x[0].try_tanh();
    "sigmoid" [M], |x| x[0].try_sigmoid();
    "glu" [&[2,4]], |x| ops::glu::call(&x[0], -1);
    "glu backward" [&[2,2], &[2,4]], |x| ops::glu_backward::call(&x[0], &x[1], 1);
    "hardsigmoid" [M], |x| ops::hardsigmoid::call(&x[0].try_sub_scalar(1.013)?);
    "hardsigmoid_" [M], |x| ops::hardsigmoid_::call(&x[0].try_sub_scalar(1.013)?);
    "hardswish" [M], |x| ops::hardswish::call(&x[0].try_sub_scalar(1.013)?);
    "hardswish_" [M], |x| ops::hardswish_::call(&x[0].try_sub_scalar(1.013)?);
    "hardswish backward" [M,M], |x| ops::hardswish_backward::call(&x[0], &x[1].try_sub_scalar(1.013)?);
    "hardtanh" [M], |x| ops::hardtanh::call(&x[0].try_sub_scalar(1.013)?, scalar(-0.7), scalar(0.8));
    "hardtanh_" [M], |x| ops::hardtanh_::call(&x[0].try_sub_scalar(1.013)?, scalar(-0.7), scalar(0.8));
    "hardtanh backward" [M,M], |x| ops::hardtanh_backward::call(&x[0], &x[1].try_sub_scalar(1.013)?, scalar(-0.7), scalar(0.8));
    "mish" [M], |x| ops::mish::call(&x[0].try_sub_scalar(1.013)?);
    "mish_" [M], |x| ops::mish_::call(&x[0].try_sub_scalar(1.013)?);
    "softplus" [M], |x| ops::softplus::call(&x[0].try_sub_scalar(1.013)?, scalar(1.5), scalar(2.0));
    "softplus backward" [M,M], |x| ops::softplus_backward::call(&x[0], &x[1].try_sub_scalar(1.013)?, scalar(1.5), scalar(2.0));
    "softshrink" [M], |x| ops::softshrink::call(&x[0].try_sub_scalar(1.013)?, scalar(0.3));
    "softshrink backward" [M,M], |x| ops::softshrink_backward::call(&x[0], &x[1].try_sub_scalar(1.013)?, scalar(0.3));
    "relu6" [M], |x| ops::relu6::call(&x[0].try_sub_scalar(1.013)?);
    "relu6_" [M], |x| ops::relu6_::call(&x[0].try_sub_scalar(1.013)?);
    "prelu" [&[2,3], &[3]], |x| ops::prelu::call(&x[0].try_sub_scalar(1.013)?, &x[1]);
    "prelu backward" [M,M,M], |x| {
        let (a,b) = ops::_prelu_kernel_backward::call(&x[0],&x[1].try_sub_scalar(1.013)?,&x[2])?;
        a.try_add(&b)
    };
    "threshold" [M], |x| ops::threshold::call(&x[0],scalar(1.013),scalar(-1.0));
    "threshold_" [M], |x| on_copy(&x[0], |a| ops::threshold_::call(a,scalar(1.013),scalar(-1.0)));
    "hardshrink" [M], |x| ops::hardshrink::call(&x[0],scalar(1.013));
    "hardshrink backward" [M,M], |x| ops::hardshrink_backward::call(&x[0],&x[1],scalar(1.013));
    "elu" [M], |x| ops::elu::call(&x[0].try_sub_scalar(1.013)?,scalar(1.2),scalar(1.1),scalar(0.8));
    "elu_" [M], |x| on_copy(&x[0].try_sub_scalar(1.013)?, |a| ops::elu_::call(a,scalar(1.2),scalar(1.1),scalar(0.8)));
    "elu backward" [M,M], |x| ops::elu_backward::call(&x[0],scalar(1.2),scalar(1.1),scalar(0.8),false,&x[1].try_sub_scalar(1.013)?);
    "celu" [M], |x| ops::celu::call(&x[0].try_sub_scalar(1.013)?,scalar(1.25));
    "celu_" [M], |x| on_copy(&x[0].try_sub_scalar(1.013)?, |a| ops::celu_::call(a,scalar(1.25)));
    "selu" [M], |x| ops::selu::call(&x[0].try_sub_scalar(1.013)?);
    "selu_" [M], |x| on_copy(&x[0].try_sub_scalar(1.013)?, ops::selu_::call);
    "relu" [M], |x| x[0].try_sub_scalar(1.013)?.try_relu();
    "gelu" [M], |x| ops::gelu::call(&x[0], "none");
    "gelu tanh" [M], |x| ops::gelu::call(&x[0], "tanh");
    "silu" [M], |x| ops::silu::call(&x[0]);
    "leaky_relu" [M], |x| ops::leaky_relu::call(&x[0].try_sub_scalar(1.013)?, scalar(0.1));
    "leaky_relu_" [M], |x| {
        ops::leaky_relu_::call(&x[0].try_sub_scalar(1.013)?, scalar(0.1))
    };
    "log_sigmoid" [M], |x| ops::log_sigmoid::call(&x[0]);
    "pow_scalar" [M], |x| x[0].try_pow(2.5);
    "pow of a scalar" [M], |x| ops::pow_scalar::call(scalar(1.7), &x[0]);
    "pow of tensors" [M, &[3]], |x| ops::pow_tensor_tensor::call(&x[0], &x[1]);
    "trunc" [M], |x| ops::trunc::call(&x[0]);
    "frac" [M], |x| ops::frac::call(&x[0]);
    "rsub" [M, &[3]], |x| ops::rsub::call(&x[0],&x[1],scalar(1.3));
    "rsub_scalar" [M], |x| ops::rsub_scalar::call(&x[0],scalar(2.1),scalar(1.3));
    "remainder" [M, &[3]], |x| ops::remainder::call(&x[0],&x[1]);
    "remainder_scalar" [M], |x| ops::remainder_scalar::call(&x[0],scalar(-1.5));
    "fmod" [M, &[3]], |x| ops::fmod::call(&x[0],&x[1]);
    "fmod_scalar" [M], |x| ops::fmod_scalar::call(&x[0],scalar(-1.5));
    "fmax" [M, &[3]], |x| ops::fmax::call(&x[0],&x[1]);
    "fmin" [M, &[3]], |x| ops::fmin::call(&x[0],&x[1]);
    "hypot" [M, &[3]], |x| ops::hypot::call(&x[0],&x[1]);
    "acos" [M], |x| ops::acos::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "asin" [M], |x| ops::asin::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "atan" [M], |x| ops::atan::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "acosh" [M], |x| ops::acosh::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(2.0)?);
    "asinh" [M], |x| ops::asinh::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "atanh" [M], |x| ops::atanh::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "sinh" [M], |x| ops::sinh::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "cosh" [M], |x| ops::cosh::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "tan" [M], |x| ops::tan::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "exp2" [M], |x| ops::exp2::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "expm1" [M], |x| ops::expm1::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "log2" [M], |x| ops::log2::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "log10" [M], |x| ops::log10::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "sinc" [M], |x| ops::sinc::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "rad2deg" [M], |x| ops::rad2deg::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "deg2rad" [M], |x| ops::deg2rad::call(&x[0].try_mul_scalar(0.23)?.try_add_scalar(0.2)?);
    "atan2" [M,M], |x|ops::atan2::call(&x[0],&x[1]);
    "erf" [M], |x|ops::erf::call(&x[0].try_mul_scalar(0.05)?.try_add_scalar(0.45)?);
    "erfc" [M], |x|ops::erfc::call(&x[0].try_mul_scalar(0.05)?.try_add_scalar(0.45)?);
    "erfinv" [M], |x|ops::erfinv::call(&x[0].try_mul_scalar(0.05)?.try_add_scalar(0.45)?);
    "special_entr" [M], |x|ops::special_entr::call(&x[0].try_mul_scalar(0.05)?.try_add_scalar(0.45)?);
    "special_ndtri" [M], |x|ops::special_ndtri::call(&x[0].try_mul_scalar(0.05)?.try_add_scalar(0.45)?);
    "special_log_ndtr" [M], |x|ops::special_log_ndtr::call(&x[0].try_mul_scalar(0.05)?.try_add_scalar(0.45)?);
    "special_erfcx" [M], |x|ops::special_erfcx::call(&x[0].try_mul_scalar(0.05)?.try_add_scalar(0.45)?);
    "copysign" [M,M], |x|ops::copysign::call(&x[0],&x[1]);
    "copysign scalar" [M], |x|ops::copysign_scalar::call(&x[0],scalar(-1.5));
    "ldexp" [M,M], |x|ops::ldexp::call(&x[0],&x[1]);
    "nan_to_num" [M], |x|ops::nan_to_num::call(&x[0],None,None,None);
    "logaddexp" [M,M], |x|ops::logaddexp::call(&x[0],&x[1]);
    "logaddexp2" [M,M], |x|ops::logaddexp2::call(&x[0],&x[1]);
    "logit" [M], |x|ops::logit::call(&x[0].try_mul_scalar(0.1)?.try_add_scalar(0.5)?,Some(0.01));
    "xlogy" [M,M], |x|ops::xlogy::call(&x[0],&x[1]);
    "xlogy number" [M], |x|ops::xlogy_scalar_self::call(scalar(1.5),&x[0]);
    "xlogy scalar" [M], |x|ops::xlogy_scalar_other::call(&x[0],scalar(1.5));
    "xlog1py" [M,M], |x|ops::special_xlog1py::call(&x[0],&x[1]);
    "xlog1py number" [M], |x|ops::special_xlog1py_self_scalar::call(scalar(1.5),&x[0]);
    "xlog1py scalar" [M], |x|ops::special_xlog1py_other_scalar::call(&x[0],scalar(1.5));
    "digamma" [M], |x|ops::digamma::call(&x[0]);
    "lgamma" [M], |x|ops::lgamma::call(&x[0]);
    "i0" [M], |x|ops::i0::call(&x[0]);
    "special_i0e" [M], |x|ops::special_i0e::call(&x[0]);
    "special_i1" [M], |x|ops::special_i1::call(&x[0]);
    "special_i1e" [M], |x|ops::special_i1e::call(&x[0]);
    "polygamma" [M], |x|ops::polygamma::call(2,&x[0]);
    "polygamma_" [M], |x|on_copy(&x[0],|a|ops::polygamma_::call(a,1));
    "mvlgamma" [M], |x|ops::mvlgamma::call(&x[0].try_add_scalar(1.)?,2);
    "igamma" [M], |x|ops::igamma::call(&Tensor::from_slice(&[2.0f64], [1]),&x[0]);
    "igammac" [M], |x|ops::igammac::call(&Tensor::from_slice(&[2.0f64], [1]),&x[0]);
    "zeta tensor" [M], |x|ops::special_zeta::call(&Tensor::from_slice(&[2.0f64], [1]),&x[0]);
    "zeta" [M], |x|ops::special_zeta_self_scalar::call(scalar(2.),&x[0]);
    "frexp" [M], |x|Ok(ops::frexp::call(&x[0])?.0);
    "floor" [M], |x| ops::floor::call(&x[0]);
    "ceil" [M], |x| ops::ceil::call(&x[0]);
    "round" [M], |x| ops::round::call(&x[0].try_add_scalar(0.21)?);
    "round to a decimal" [M], |x| ops::round_decimals::call(&x[0].try_add_scalar(0.021)?, 1);
    "div floor" [M, M], |x| ops::div_tensor_mode::call(&x[0], &x[1], Some("floor"));
    "div_scalar trunc" [M], |x| ops::div_scalar_mode::call(&x[0], scalar(0.31), Some("trunc"));
    "clamp" [M], |x| ops::clamp::call(&x[0], Some(scalar(0.55)), Some(scalar(1.33)));
    "clamp_min" [M], |x| ops::clamp_min::call(&x[0], scalar(1.013));
    "clamp_max" [M], |x| ops::clamp_max::call(&x[0], scalar(1.013));
    "clamp to tensors" [M, M, M], |x| ops::clamp_tensor::call(&x[0], Some(&x[1]), Some(&x[2]));
    "clamp_min to a tensor" [M, M], |x| ops::clamp_min_tensor::call(&x[0], &x[1]);
    "clamp_max to a tensor" [M, M], |x| ops::clamp_max_tensor::call(&x[0], &x[1]);
    "maximum" [M, M], |x| ops::maximum::call(&x[0], &x[1]);
    "minimum" [M, M], |x| ops::minimum::call(&x[0], &x[1]);
    "where" [M, M], |x| ops::where_self::call(&x[0].try_gt(&x[1])?, &x[0], &x[1]);
    "addcmul" [M, M, &[3]], |x| ops::addcmul::call(&x[0], &x[1], &x[2], scalar(0.5));
    "addcdiv" [M, M, &[3]], |x| ops::addcdiv::call(&x[0], &x[1], &x[2], scalar(0.5));
    "lerp_scalar" [M, M], |x| ops::lerp_scalar::call(&x[0], &x[1], scalar(0.3));
    "lerp" [M, M, M], |x| ops::lerp::call(&x[0], &x[1], &x[2]);
    "masked_fill_scalar" [M], |x| {
        ops::masked_fill_scalar::call(&x[0], &x[0].try_gt_scalar(1.013)?, scalar(2.0))
    };
    "masked_fill" [M, &[]], |x| {
        ops::masked_fill::call(&x[0], &x[0].try_gt_scalar(1.013)?, &x[1])
    };
    "mul_" [M, M], |x| on_copy(&x[0], |y| y.try_mul_(&x[1]));
    "div_" [M, M], |x| on_copy(&x[0], |y| y.try_div_(&x[1]));
    "exp_" [M], |x| on_copy(&x[0], |y| y.try_exp_());
    "tanh_" [M], |x| on_copy(&x[0], |y| y.try_tanh_());
    "comparisons in place" [M, M], |x| on_copy(&x[0], |y| {
        for compare in [
            ops::lt_::call, ops::le_::call, ops::gt_::call, ops::ge_::call, ops::eq_::call,
            ops::ne_::call,
        ] {
            compare(y, &x[1])?;
        }
        Ok(y.shallow_clone())
    });
    "comparisons with a number in place" [M], |x| on_copy(&x[0], |y| {
        for compare in [
            ops::lt__scalar::call, ops::le__scalar::call, ops::gt__scalar::call,
            ops::ge__scalar::call, ops::eq__scalar::call, ops::ne__scalar::call,
        ] {
            compare(y, scalar(0.513))?;
        }
        Ok(y.shallow_clone())
    });
};

tests! { elementwise ELEMENTWISE }

// These nodes only raise the in-place derivative error in derivatives.yaml.
// test_inplace_inverse_hyperbolic checks the errors against PyTorch.
pub(super) const NOT_CHECKED: &[&str] = &[
    "ConjBackward0_copy",
    "SpecialZetaBackward2",
    "NextafterBackward0",
    "AcoshBackward1",
    "AsinhBackward1",
    "AtanhBackward1",
];
