// SPDX-License-Identifier: BSD-3-Clause

#[path = "../Activation.rs"]
mod activation;
#[path = "../BinaryKernel.rs"]
mod binary_kernels;
#[path = "../PointwiseOpsKernel.rs"]
mod pointwise_kernels;
#[path = "../TensorCompare.rs"]
mod tensor_compare_kernels;
#[path = "../UnaryOps.rs"]
mod unary_ops;

#[path = "../UnarySpecialOpsKernel.rs"]
mod bessel;
#[path = "../UnaryGammaKernels.rs"]
mod gamma;

kernel_family! { pointwise
    GpuKernels {
        mish_backward: torch2rust_aten::native::activation::mish_backward,
        glu_backward_grad_input: torch2rust_aten::native::gated_linear_unit::glu_backward_out,
        glu_backward: torch2rust_aten::native::gated_linear_unit::glu_backward,
        glu_jvp: torch2rust_aten::native::gated_linear_unit::glu_jvp,
        glu_backward_jvp: torch2rust_aten::native::gated_linear_unit::glu_backward_jvp,
        hardtanh: torch2rust_aten::native::activation::hardtanh,
        hardtanh_out: torch2rust_aten::native::activation::hardtanh_out,
        hardtanh_: |x,lo,hi| torch2rust_aten::native::activation::hardtanh_out(x,lo,hi,x),
        hardtanh_backward: torch2rust_aten::native::activation::hardtanh_backward,
        hardtanh_backward_grad_input: torch2rust_aten::native::activation::hardtanh_backward_out,
        hardswish: torch2rust_aten::native::activation::hardswish,
        hardswish_: |x| torch2rust_aten::native::activation::hardswish_out(x,x),
        hardswish_out: torch2rust_aten::native::activation::hardswish_out,
        hardswish_backward: torch2rust_aten::native::activation::hardswish_backward,
        glu_out: |it,_,_,_| activation_kernel(it,Activation::Glu,&[]),
        mish_out: |it,_,_| activation_kernel(it,Activation::Mish,&[]),
        hardsigmoid_out: |it,_,_| activation_kernel(it,Activation::HardSigmoid,&[]),
        hardsigmoid_backward_grad_input: |it,_,_,_| activation_kernel(it,Activation::HardSigmoidBackward,&[]),
        softplus_out: |it,_,b,t,_| activation_kernel(it,Activation::Softplus,&[b,t]),
        softplus_backward_grad_input: |it,_,_,b,t,_| activation_kernel(it,Activation::SoftplusBackward,&[b,t]),
        softshrink_out: |it,_,l,_| activation_kernel(it,Activation::Softshrink,&[l]),
        softshrink_backward_grad_input: |it,_,_,l,_| activation_kernel(it,Activation::HardshrinkBackward,&[l]),
        special_airy_ai_out: |it,_,_|bessel::run(it,bessel::Op::AiryAi),
        special_bessel_j0_out: |it,_,_|bessel::run(it,bessel::Op::BesselJ0),
        special_bessel_j1_out: |it,_,_|bessel::run(it,bessel::Op::BesselJ1),
        special_bessel_y0_out: |it,_,_|bessel::run(it,bessel::Op::BesselY0),
        special_bessel_y1_out: |it,_,_|bessel::run(it,bessel::Op::BesselY1),
        special_modified_bessel_i0_out: |it,_,_|bessel::run(it,bessel::Op::ModifiedBesselI0),
        special_modified_bessel_i1_out: |it,_,_|bessel::run(it,bessel::Op::ModifiedBesselI1),
        special_modified_bessel_k0_out: |it,_,_|bessel::run(it,bessel::Op::ModifiedBesselK0),
        special_modified_bessel_k1_out: |it,_,_|bessel::run(it,bessel::Op::ModifiedBesselK1),
        special_scaled_modified_bessel_k0_out: |it,_,_|bessel::run(it,bessel::Op::ScaledModifiedBesselK0),
        special_scaled_modified_bessel_k1_out: |it,_,_|bessel::run(it,bessel::Op::ScaledModifiedBesselK1),
        special_spherical_bessel_j0_out: |it,_,_|bessel::run(it,bessel::Op::SphericalBesselJ0),

        hash_tensor_out: torch2rust_aten::native::reduce_ops::hash_out,
        isin_tensor_tensor_out: torch2rust_aten::native::tensor_compare::isin,
        isin_tensor_scalar_out: torch2rust_aten::native::tensor_compare::isin_ts,
        isin_scalar_tensor_out: torch2rust_aten::native::tensor_compare::isin_st,
        frexp_tensor_out: torch2rust_aten::native::unary_ops::frexp_out,

        mvlgamma_out: aten::unary_ops::mvlgamma_out,
        digamma_out: |it,_,_| gamma::unary(it,gamma::Op::Digamma,0),
        lgamma_out: |it,_,_| gamma::unary(it,gamma::Op::Lgamma,0),
        i0_out: |it,_,_| gamma::unary(it,gamma::Op::I0,0),
        special_i0e_out: |it,_,_| gamma::unary(it,gamma::Op::I0e,0),
        special_i1_out: |it,_,_| gamma::unary(it,gamma::Op::I1,0),
        special_i1e_out: |it,_,_| gamma::unary(it,gamma::Op::I1e,0),
        igamma_out: |it,_,_,_| gamma::binary(it,gamma::Op::Igamma),
        igammac_out: |it,_,_,_| gamma::binary(it,gamma::Op::Igammac),
        special_zeta_out: |it,_,_,_| gamma::binary(it,gamma::Op::Zeta),
        polygamma_out: |it,n,_,_| gamma::unary(it,gamma::Op::Polygamma,n),

        logit: aten::unary_ops::logit,
        logit_: |a,e| torch2rust_aten::ops::logit_out::call(a,e,a),
        logit_out: |a,e,o|aten::unary_ops::logit_out(a,e,o,unary_ops::logit_kernel),
        nan_to_num_out: |a,n,p,m,o|aten::unary_ops::nan_to_num_out(a,n,p,m,o,unary_ops::nan_to_num_kernel),
        copysign_out: |it,_,_,_| binary_kernels::math_kernel(it,RealBinary::CopySign),
        logaddexp_out: |it,_,_,_| binary_kernels::math_kernel(it,RealBinary::LogAddExp),
        logaddexp2_out: |it,_,_,_| binary_kernels::math_kernel(it,RealBinary::LogAddExp2),
        xlogy_outtensor: |it,_,_,_| binary_kernels::math_kernel(it,RealBinary::Xlogy),
        special_xlog1py_out: |it,_,_,_| binary_kernels::math_kernel(it,RealBinary::Xlog1py),
        nextafter_out: |it,_,_,_| binary_kernels::math_kernel(it,RealBinary::NextAfter),
        logit_backward_grad_input: |it,_,_,eps,_|binary_kernels::logit_backward_kernel(it,eps),

        erf_out: |it,_,_| unary_ops::special(it,Real::Erf),
        erfc_out: |it,_,_| unary_ops::special(it,Real::Erfc),
        erfinv_out: |it,_,_| unary_ops::special(it,Real::Erfinv),
        special_entr_out: |it,_,_| unary_ops::special(it,Real::Entr),
        special_ndtri_out: |it,_,_| unary_ops::special(it,Real::Ndtri),
        special_log_ndtr_out: |it,_,_| unary_ops::special(it,Real::LogNdtr),
        special_erfcx_out: |it,_,_| unary_ops::special(it,Real::Erfcx),
        special_chebyshev_polynomial_t_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ChebyshevT),
        special_chebyshev_polynomial_u_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ChebyshevU),
        special_chebyshev_polynomial_v_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ChebyshevV),
        special_chebyshev_polynomial_w_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ChebyshevW),
        special_hermite_polynomial_h_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::HermiteH),
        special_hermite_polynomial_he_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::HermiteHe),
        special_laguerre_polynomial_l_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::LaguerreL),
        special_legendre_polynomial_p_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::LegendreP),
        special_shifted_chebyshev_polynomial_t_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ShiftedChebyshevT),
        special_shifted_chebyshev_polynomial_u_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ShiftedChebyshevU),
        special_shifted_chebyshev_polynomial_v_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ShiftedChebyshevV),
        special_shifted_chebyshev_polynomial_w_out: |it,_,_,_| binary_kernels::polynomial_kernel(it,binary_kernels::Polynomial::ShiftedChebyshevW),

        acos_out: |it,_,_| real_kernel(it,Real::Acos),
        asin_out: |it,_,_| real_kernel(it,Real::Asin),
        atan_out: |it,_,_| real_kernel(it,Real::Atan),
        acosh_out: |it,_,_| real_kernel(it,Real::Acosh),
        asinh_out: |it,_,_| real_kernel(it,Real::Asinh),
        atanh_out: |it,_,_| real_kernel(it,Real::Atanh),
        sinh_out: |it,_,_| real_kernel(it,Real::Sinh),
        cosh_out: |it,_,_| real_kernel(it,Real::Cosh),
        tan_out: |it,_,_| real_kernel(it,Real::Tan),
        exp2_out: |it,_,_| real_kernel(it,Real::Exp2),
        expm1_out: |it,_,_| real_kernel(it,Real::Expm1),
        log2_out: |it,_,_| real_kernel(it,Real::Log2),
        log10_out: |it,_,_| real_kernel(it,Real::Log10),
        sinc_out: |it,_,_| real_kernel(it,Real::Sinc),
        atan2_out: |it,_,_,_| real_binary_kernel(it,RealBinary::Atan2),
        fmax_out: |it,_,_,_| binary_kernel(it,Binary::Fmax),
        fmin_out: |it,_,_,_| binary_kernel(it,Binary::Fmin),
        gcd_out: |it,_,_,_| binary_kernels::gcd_kernel(it,false),
        lcm_out: |it,_,_,_| binary_kernels::gcd_kernel(it,true),
        heaviside_out: |it,_,_,_| binary_kernel(it,Binary::Heaviside),
        hypot_out: |it,_,_,_| real_binary_kernel(it,RealBinary::Hypot),
        signbit_out: |it,_,_| unary_ops::classify(it,None),
        isposinf_out: |it,_,_| unary_ops::classify(it,Some(true)),
        isneginf_out: |it,_,_| unary_ops::classify(it,Some(false)),
        __lshift__: torch2rust_aten::ops::bitwise_left_shift::call,
        __lshift___scalar: torch2rust_aten::ops::bitwise_left_shift_tensor_scalar::call,
        __ilshift__: torch2rust_aten::ops::bitwise_left_shift_::call,
        __ilshift___scalar: torch2rust_aten::ops::bitwise_left_shift__tensor_scalar::call,
        __rshift__: torch2rust_aten::ops::bitwise_right_shift::call,
        __rshift___scalar: torch2rust_aten::ops::bitwise_right_shift_tensor_scalar::call,
        __irshift__: torch2rust_aten::ops::bitwise_right_shift_::call,
        __irshift___scalar: torch2rust_aten::ops::bitwise_right_shift__tensor_scalar::call,
        bitwise_and_tensor_out: |iter,_,_,_| binary_kernels::bits(iter,binary_kernels::Bits::And),
        bitwise_or_tensor_out: |iter,_,_,_| binary_kernels::bits(iter,binary_kernels::Bits::Or),
        bitwise_xor_tensor_out: |iter,_,_,_| binary_kernels::bits(iter,binary_kernels::Bits::Xor),
        bitwise_left_shift_tensor_out: |iter,_,_,_| binary_kernels::bits(iter,binary_kernels::Bits::LeftShift),
        bitwise_right_shift_tensor_out: |iter,_,_,_| binary_kernels::bits(iter,binary_kernels::Bits::RightShift),
        bitwise_not_out: |iter,_,_| binary_kernels::bits(iter,binary_kernels::Bits::Not),

        frac_out: |iter,_,_| real_kernel(iter,Real::Frac),
        trunc_out: |iter,a,out| aten::unary_ops::integer_no_op_out(iter,a,out,|iter| real_kernel(iter,Real::Trunc)),
        remainder_tensor_out: |iter,_,_,_| binary_kernels::remainder_kernel(iter,true),
        fmod_tensor_out: |iter,_,_,_| binary_kernels::remainder_kernel(iter,false),
        floor_divide: aten::binary_ops::floor_divide,
        floor_divide_: aten::binary_ops::floor_divide_,
        floor_divide_out: aten::binary_ops::floor_divide_out,
        remainder_scalar_tensor: aten::binary_ops::remainder_scalar_tensor,
        rsub: aten::binary_ops::rsub,

        angle: aten::unary_ops::angle,
        angle_out: |x,out| aten::unary_ops::angle_out(x,out,|iter|complex::pointwise(iter,complex::Op::Angle,None)),
        complex_out: |a,b,out| tensor_factories::complex_out(a,b,out,|iter|complex::pointwise(iter,complex::Op::Complex,None)),
        polar_out: |a,b,out| tensor_factories::complex_out(a,b,out,|iter|complex::pointwise(iter,complex::Op::Polar,None)),
        conj_physical_out: aten::unary_ops::conj_physical_out,
        abs_out: |self_, out| {
            aten::unary_ops::abs_out(self_, out, |iter| unary_ops::abs_kernel(iter))
        },
        add_out: |iter, _, _, alpha, _| binary_kernels::add_kernel(iter, alpha),
        addcdiv_out: |iter, _, _, _, value, _| pointwise_kernels::addcdiv_kernel(iter, value),
        addcmul_out: |iter, _, _, _, value, _| pointwise_kernels::addcmul_kernel(iter, value),
        ceil_out: |iter, self_, out| {
            aten::unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                real_kernel(iter, Real::Ceil)
            })
        },
        clamp_max_out: |iter, _, max, out| {
            tensor_compare::clamp_out(iter, None, Some(max), out, |iter, _, _| {
                clamp_kernel(iter, &[in_type(max, iter)?], false, true)
            })
        },
        clamp_max_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Minimum),
        clamp_min_out: |iter, _, min, out| {
            tensor_compare::clamp_out(iter, Some(min), None, out, |iter, _, _| {
                clamp_kernel(iter, &[in_type(min, iter)?], true, false)
            })
        },
        clamp_min_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Maximum),
        clamp_out: |iter, _, min, max, out| {
            tensor_compare::clamp_out(iter, min, max, out, |iter, min, max| {
                let limits = min.into_iter().chain(max).map(|limit| in_type(limit, iter));
                let limits = limits.collect::<torch2rust_c10::Result<Vec<_>>>()?;
                clamp_kernel(iter, &limits, min.is_some(), max.is_some())
            })
        },
        clamp_tensor_out: |iter, _, min, max, _| {
            clamp_kernel(iter, &[], min.is_some(), max.is_some())
        },
        cos_out: |iter, _, _| real_kernel(iter, Real::Cos),
        div_out: |iter, _, _, _| real_binary_kernel(iter, RealBinary::Div),
        div_out_mode: |iter, _, _, mode, _| {
            binary_kernels::div_mode_kernel(iter, aten::binary_ops::RoundingMode::parse(mode)?)
        },
        eq_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Eq),
        eq_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Eq),
        exp_out: |iter, _, _| real_kernel(iter, Real::Exp),
        floor_out: |iter, self_, out| {
            aten::unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                real_kernel(iter, Real::Floor)
            })
        },
        ge_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Ge),
        ge_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Ge),
        gelu_backward_grad_input: |iter, _, _, approximate, _| {
            activation::gelu_backward_kernel(iter, approximate)
        },
        gelu_out: |iter, _, approximate, _| activation::gelu_kernel(iter, approximate),
        gt_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Gt),
        gt_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Gt),
        isnan: tensor_compare::isnan,
        le_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Le),
        le_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Le),
        leaky_relu_backward_grad_input: |iter, _, _, slope, _, _| {
            activation_kernel(iter, Activation::LeakyReluBackward, &[slope])
        },
        leaky_relu_out: |iter, _, slope, _| {
            activation_kernel(iter, Activation::LeakyRelu, &[slope])
        },
        lerp_scalar_out: |iter, _, _, weight, _| pointwise_kernels::lerp_kernel(iter, Some(weight)),
        lerp_tensor_out: |iter, _, _, _, _| pointwise_kernels::lerp_kernel(iter, None),
        log1p_out: |iter, _, _| real_kernel(iter, Real::Log1p),
        log_out: |iter, _, _| real_kernel(iter, Real::Log),
        log_sigmoid_backward: aten::activation::log_sigmoid_backward,
        log_sigmoid_backward_grad_input: |grad_output, self_, buffer, grad_input| {
            aten::activation::log_sigmoid_backward_out(
                grad_output,
                self_,
                buffer,
                grad_input,
                |iter| activation_kernel(iter, Activation::LogSigmoidBackward, &[]),
            )
        },
        log_sigmoid_forward: aten::activation::log_sigmoid_forward,
        log_sigmoid_forward_output: |self_, output, buffer| {
            aten::activation::log_sigmoid_forward_out(self_, output, buffer, |iter| {
                activation::log_sigmoid_kernel(iter)
            })
        },
        logical_and_out: |self_, other, out| {
            aten::binary_ops::comparison_op_out(self_, other, out, |iter| {
                binary_kernel(iter, Binary::LogicalAnd)
            })
        },
        logical_not_out: |self_, out| {
            aten::unary_ops::logical_not_out(self_, out, |iter| {
                unary_kernel(iter, Unary::LogicalNot)
            })
        },
        logical_xor_out: |self_, other, out| {
            aten::binary_ops::comparison_op_out(self_, other, out, |iter| {
                binary_kernel(iter, Binary::LogicalXor)
            })
        },
        logical_or_out: |self_, other, out| {
            aten::binary_ops::comparison_op_out(self_, other, out, |iter| {
                binary_kernel(iter, Binary::LogicalOr)
            })
        },
        lt_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Lt),
        lt_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Lt),
        masked_fill_: indexing::masked_fill_,
        masked_fill__scalar: |self_, mask, value| {
            indexing::masked_fill__scalar(self_, mask, value, |iter, value| {
                pointwise_kernels::masked_fill_kernel(iter, value)
            })
        },
        maximum_out: |iter, _, _, _| binary_kernel(iter, Binary::Maximum),
        minimum_out: |iter, _, _, _| binary_kernel(iter, Binary::Minimum),
        mul_out: |iter, _, _, _| binary_kernel(iter, Binary::Mul),
        ne_scalar_out: |iter, _, _, _| binary_kernel(iter, Binary::Ne),
        ne_tensor_out: |iter, _, _, _| binary_kernel(iter, Binary::Ne),
        neg_out: |iter, _, _| unary_kernel(iter, Unary::Neg),
        pow_scalar_out: binary_kernels::pow_scalar_out,
        pow_tensor_scalar_out: |iter, self_, exponent, out| {
            aten::pow::pow_tensor_scalar_out(iter, self_, exponent, out, |iter, exponent| {
                binary_kernels::pow_scalar_kernel(iter, exponent)
            })
        },
        pow_tensor_tensor_out: |iter, _, _, _| binary_kernels::pow_kernel(iter),
        reciprocal_out: |iter, _, _| real_kernel(iter, Real::Reciprocal),
        relu: aten::activation::relu,
        relu_: aten::activation::relu_,
        round_decimals_out: |iter, a, decimals, out| {
            if decimals == 0 {
                aten::unary_ops::integer_no_op_out(iter, a, out, |it| real_kernel(it, Real::Round))
            } else {
                unary_ops::round_decimals_kernel(iter, decimals)
            }
        },
        round_out: |iter, self_, out| {
            aten::unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                real_kernel(iter, Real::Round)
            })
        },
        rsqrt_out: |iter, _, _| real_kernel(iter, Real::Rsqrt),
        sgn_out: |iter, _, _| unary_kernel(iter, Unary::Sign),
        sigmoid_backward_grad_input: |iter, _, _, _| {
            real_binary_kernel(iter, RealBinary::SigmoidBackward)
        },
        sigmoid_out: |iter, _, _| real_kernel(iter, Real::Sigmoid),
        sign_out: |iter, _, _| unary_kernel(iter, Unary::Sign),
        silu_backward_grad_input: |iter, _, _, _| {
            activation_kernel(iter, Activation::SiluBackward, &[])
        },
        silu_out: |iter, _, _| activation_kernel(iter, Activation::Silu, &[]),
        sin_out: |iter, _, _| real_kernel(iter, Real::Sin),
        sqrt_out: |iter, _, _| real_kernel(iter, Real::Sqrt),
        sub_out: |iter, _, _, alpha, _| binary_kernels::add_kernel(iter, alpha.negate()?),
        tanh_backward_grad_input: |iter, _, _, _| {
            real_binary_kernel(iter, RealBinary::TanhBackward)
        },
        tanh_out: |iter, _, _| real_kernel(iter, Real::Tanh),
        _prelu_kernel: torch2rust_aten::native::activation::prelu_kernel,
        _prelu_kernel_backward: torch2rust_aten::native::activation::prelu_kernel_backward,
        threshold_out: |it, _, level, value, _| activation::threshold_kernel(it, level, value),
        hardshrink_out: |it, _, l, _| activation_kernel(it, Activation::Hardshrink, &[l]),
        hardshrink_backward_grad_input: |it, _, _, l, _| activation_kernel(it, Activation::HardshrinkBackward, &[l]),
        elu_out: |it, _, a, s, i, _| activation_kernel(it, Activation::Elu, &[a,s,i]),
        elu_backward_grad_input: |it, _, a, s, i, result, _, _| {
            let op = if result { Activation::EluBackwardResult } else { Activation::EluBackward };
            activation_kernel(it, op, &[a,s,i])
        },
        threshold_backward_grad_input: |iter, _, _, threshold, _| {
            activation::threshold_backward_kernel(iter, threshold)
        },
        where_self: |condition, self_, other| {
            tensor_compare::where_self(condition, self_, other, |iter| {
                tensor_compare_kernels::where_kernel(iter)
            })
        },
        where_self_out: |condition, self_, other, out| {
            tensor_compare::where_self_out(condition, self_, other, out, |iter| {
                tensor_compare_kernels::where_kernel(iter)
            })
        },
        equal: |self_, other| {
            aten::reduce_ops::equal(self_, other, |iter| {
                if iter.common_dtype().is_complex_type() {
                    use torch2rust_aten::ops;
                    let equal=ops::eq::call(self_,other)?;
                    ops::item::call(&ops::all::call(&equal)?)?.to()
                } else {reduce_ops::equal_kernel(iter)}
            })
        },
    }
}
