// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { pointwise
    CpuKernels {
        hash_tensor_out: torch2rust_aten::native::reduce_ops::hash_out,
        isin_tensor_tensor_out: torch2rust_aten::native::tensor_compare::isin,
        isin_tensor_scalar_out: torch2rust_aten::native::tensor_compare::isin_ts,
        isin_scalar_tensor_out: torch2rust_aten::native::tensor_compare::isin_st,
        frexp_tensor_out: torch2rust_aten::native::unary_ops::frexp_out,

        mvlgamma_out: unary_ops::mvlgamma_out,
        digamma_out: |it,_,_| super::cpu::math::unary(it,super::cpu::math::Op::Digamma,0),
        lgamma_out: |it,_,_| super::cpu::math::unary(it,super::cpu::math::Op::Lgamma,0),
        i0_out: |it,_,_| super::cpu::math::unary(it,super::cpu::math::Op::I0,0),
        special_i0e_out: |it,_,_| super::cpu::math::unary(it,super::cpu::math::Op::I0e,0),
        special_i1_out: |it,_,_| super::cpu::math::unary(it,super::cpu::math::Op::I1,0),
        special_i1e_out: |it,_,_| super::cpu::math::unary(it,super::cpu::math::Op::I1e,0),
        igamma_out: |it,_,_,_| super::cpu::math::binary(it,super::cpu::math::Op::Igamma),
        igammac_out: |it,_,_,_| super::cpu::math::binary(it,super::cpu::math::Op::Igammac),
        special_zeta_out: |it,_,_,_| super::cpu::math::binary(it,super::cpu::math::Op::Zeta),
        polygamma_out: |it,n,_,_| super::cpu::math::unary(it,super::cpu::math::Op::Polygamma,n),

        logit: unary_ops::logit,
        logit_: |a,e| torch2rust_aten::ops::logit_out::call(a,e,a),
        logit_out: |a,e,o|unary_ops::logit_out(a,e,o,logit_kernel),
        nan_to_num_out: |a,n,p,m,o|unary_ops::nan_to_num_out(a,n,p,m,o,nan_to_num_kernel),
        copysign_out: |it,_,_,_| copysign_kernel(it),
        logaddexp_out: |it,_,_,_| logaddexp_kernel(it),
        logaddexp2_out: |it,_,_,_| logaddexp2_kernel(it),
        xlogy_outtensor: |it,_,_,_| xlogy_kernel(it),
        special_xlog1py_out: |it,_,_,_| xlog1py_kernel(it),
        nextafter_out: |it,_,_,_| nextafter_kernel(it),
        logit_backward_grad_input: |it,_,_,eps,_|logit_backward_kernel(it,eps),

        erf_out: |it,_,_| erf_kernel(it),
        erfc_out: |it,_,_| erfc_kernel(it),
        erfinv_out: |it,_,_| erfinv_kernel(it),
        special_entr_out: |it,_,_| special_entr_kernel(it),
        special_ndtri_out: |it,_,_| special_ndtri_kernel(it),
        special_log_ndtr_out: |it,_,_| special_log_ndtr_kernel(it),
        special_erfcx_out: |it,_,_| special_erfcx_kernel(it),
        special_chebyshev_polynomial_t_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ChebyshevT),
        special_chebyshev_polynomial_u_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ChebyshevU),
        special_chebyshev_polynomial_v_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ChebyshevV),
        special_chebyshev_polynomial_w_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ChebyshevW),
        special_hermite_polynomial_h_out: |it,_,_,_| polynomial_kernel(it,Polynomial::HermiteH),
        special_hermite_polynomial_he_out: |it,_,_,_| polynomial_kernel(it,Polynomial::HermiteHe),
        special_laguerre_polynomial_l_out: |it,_,_,_| polynomial_kernel(it,Polynomial::LaguerreL),
        special_legendre_polynomial_p_out: |it,_,_,_| polynomial_kernel(it,Polynomial::LegendreP),
        special_shifted_chebyshev_polynomial_t_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ShiftedChebyshevT),
        special_shifted_chebyshev_polynomial_u_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ShiftedChebyshevU),
        special_shifted_chebyshev_polynomial_v_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ShiftedChebyshevV),
        special_shifted_chebyshev_polynomial_w_out: |it,_,_,_| polynomial_kernel(it,Polynomial::ShiftedChebyshevW),

        __lshift__: torch2rust_aten::ops::bitwise_left_shift::call,
        __lshift___scalar: torch2rust_aten::ops::bitwise_left_shift_tensor_scalar::call,
        __ilshift__: torch2rust_aten::ops::bitwise_left_shift_::call,
        __ilshift___scalar: torch2rust_aten::ops::bitwise_left_shift__tensor_scalar::call,
        __rshift__: torch2rust_aten::ops::bitwise_right_shift::call,
        __rshift___scalar: torch2rust_aten::ops::bitwise_right_shift_tensor_scalar::call,
        __irshift__: torch2rust_aten::ops::bitwise_right_shift_::call,
        __irshift___scalar: torch2rust_aten::ops::bitwise_right_shift__tensor_scalar::call,
        bitwise_and_tensor_out: |iter,_,_,_| bitwise_and_kernel(iter),
        bitwise_or_tensor_out: |iter,_,_,_| bitwise_or_kernel(iter),
        bitwise_xor_tensor_out: |iter,_,_,_| bitwise_xor_kernel(iter),
        bitwise_left_shift_tensor_out: |iter,_,_,_| shift_kernel(iter,true),
        bitwise_right_shift_tensor_out: |iter,_,_,_| shift_kernel(iter,false),
        acos_out: |it,_,_| acos_kernel(it),
        asin_out: |it,_,_| asin_kernel(it),
        atan_out: |it,_,_| atan_kernel(it),
        acosh_out: |it,_,_| acosh_kernel(it),
        asinh_out: |it,_,_| asinh_kernel(it),
        atanh_out: |it,_,_| atanh_kernel(it),
        sinh_out: |it,_,_| sinh_kernel(it),
        cosh_out: |it,_,_| cosh_kernel(it),
        tan_out: |it,_,_| tan_kernel(it),
        exp2_out: |it,_,_| exp2_kernel(it),
        expm1_out: |it,_,_| expm1_kernel(it),
        log2_out: |it,_,_| log2_kernel(it),
        log10_out: |it,_,_| log10_kernel(it),
        sinc_out: |it,_,_| sinc_kernel(it),
        atan2_out: |it,_,_,_| atan2_kernel(it),
        fmax_out: |it,_,_,_| fmax_kernel(it),
        fmin_out: |it,_,_,_| fmin_kernel(it),
        gcd_out: |it,_,_,_| gcd_kernel(it,false),
        lcm_out: |it,_,_,_| gcd_kernel(it,true),
        heaviside_out: |it,_,_,_| heaviside_kernel(it),
        hypot_out: |it,_,_,_| hypot_kernel(it),
        signbit_out: |it,_,_| classify_kernel(it,None),
        isposinf_out: |it,_,_| classify_kernel(it,Some(f64::INFINITY)),
        isneginf_out: |it,_,_| classify_kernel(it,Some(f64::NEG_INFINITY)),
        bitwise_not_out: |iter,_,_| bitwise_not_kernel(iter),

        frac_out: |iter,_,_| frac_kernel(iter),
        trunc_out: |iter,a,out| unary_ops::integer_no_op_out(iter,a,out,trunc_kernel),
        remainder_tensor_out: |iter,_,_,_| remainder_kernel(iter,true),
        fmod_tensor_out: |iter,_,_,_| remainder_kernel(iter,false),
        floor_divide: binary_ops::floor_divide,
        floor_divide_: binary_ops::floor_divide_,
        floor_divide_out: binary_ops::floor_divide_out,
        remainder_scalar_tensor: binary_ops::remainder_scalar_tensor,
        rsub: binary_ops::rsub,

        angle: unary_ops::angle,
        angle_out: |x,out| unary_ops::angle_out(x,out,crate::native::cpu::complex_kernel::angle),
        complex_out: |a,b,out| tensor_factories::complex_out(a,b,out,crate::native::cpu::complex_kernel::complex),
        polar_out: |a,b,out| tensor_factories::complex_out(a,b,out,crate::native::cpu::complex_kernel::polar),
        conj_physical_out: unary_ops::conj_physical_out,
        // Elementwise arithmetic, comparison and logic.
        add_out: |iter, _, _, alpha, _| add_kernel(iter, alpha),
        sub_out: |iter, _, _, alpha, _| add_kernel(iter, alpha.negate()?),
        mul_out: |iter, _, _, _| mul_kernel(iter),
        div_out: |iter, _, _, _| div_true_kernel(iter),
        div_out_mode: |iter, _, _, mode, _| div_kernel(iter, RoundingMode::parse(mode)?),
        maximum_out: |iter, _, _, _| maximum_kernel(iter),
        minimum_out: |iter, _, _, _| minimum_kernel(iter),
        eq_tensor_out: |iter, _, _, _| eq_kernel(iter),
        eq_scalar_out: |iter, _, _, _| eq_kernel(iter),
        ne_tensor_out: |iter, _, _, _| ne_kernel(iter),
        ne_scalar_out: |iter, _, _, _| ne_kernel(iter),
        lt_tensor_out: |iter, _, _, _| lt_kernel(iter),
        lt_scalar_out: |iter, _, _, _| lt_kernel(iter),
        le_tensor_out: |iter, _, _, _| le_kernel(iter),
        le_scalar_out: |iter, _, _, _| le_kernel(iter),
        gt_tensor_out: |iter, _, _, _| gt_kernel(iter),
        gt_scalar_out: |iter, _, _, _| gt_kernel(iter),
        ge_tensor_out: |iter, _, _, _| ge_kernel(iter),
        ge_scalar_out: |iter, _, _, _| ge_kernel(iter),
        logical_and_out: |a, b, out| binary_ops::comparison_op_out(a, b, out, logical_and_kernel),
        logical_xor_out: |a, b, out| binary_ops::comparison_op_out(a, b, out, logical_xor_kernel),
        logical_or_out: |a, b, out| binary_ops::comparison_op_out(a, b, out, logical_or_kernel),
        logical_not_out: |a, out| unary_ops::logical_not_out(a, out, logical_not_kernel),
        pow_tensor_tensor_out: |iter, _, _, _| pow_tensor_tensor_kernel(iter),
        pow_tensor_scalar_out: |iter, a, exponent, out| {
            pow::pow_tensor_scalar_out(iter, a, exponent, out, pow_tensor_scalar_kernel)
        },
        pow_scalar_out: pow::pow_scalar_out,
        addcmul_out: |iter, _, _, _, value, _| addcmul_cpu_kernel(iter, value),
        addcdiv_out: |iter, _, _, _, value, _| addcdiv_cpu_kernel(iter, value),
        lerp_scalar_out: |iter, _, _, weight, _| lerp_scalar_kernel(iter, weight),
        lerp_tensor_out: |iter, _, _, _, _| lerp_tensor_kernel(iter),
        clamp_out: |iter, _, min, max, out| {
            tensor_compare::clamp_out(iter, min, max, out, clamp_scalar_kernel_impl)
        },
        clamp_min_out: |iter, _, min, out| {
            tensor_compare::clamp_out(iter, Some(min), None, out, clamp_scalar_kernel_impl)
        },
        clamp_max_out: |iter, _, max, out| {
            tensor_compare::clamp_out(iter, None, Some(max), out, clamp_scalar_kernel_impl)
        },
        clamp_tensor_out: |iter, _, min, max, _| {
            clamp_kernel_impl(iter, min.is_some(), max.is_some())
        },
        clamp_min_tensor_out: |iter, _, _, _| maximum_kernel(iter),
        clamp_max_tensor_out: |iter, _, _, _| minimum_kernel(iter),
        where_self: |condition, a, b| {
            tensor_compare::where_self(condition, a, b, where_kernel_impl)
        },
        where_self_out: |condition, a, b, out| {
            tensor_compare::where_self_out(condition, a, b, out, where_kernel_impl)
        },
        isnan: tensor_compare::isnan,

        // Functions of one operand.
        abs_out: |a, out| unary_ops::abs_out(a, out, abs_kernel),
        neg_out: |iter, _, _| neg_kernel(iter),
        sign_out: |iter, _, _| sign_kernel(iter),
        sgn_out: |iter, _, _| if iter.dtype(1).is_complex_type() { crate::native::cpu::complex_kernel::sgn(iter) } else { sign_kernel(iter) },
        ceil_out: |iter, a, out| unary_ops::integer_no_op_out(iter, a, out, ceil_kernel),
        floor_out: |iter, a, out| unary_ops::integer_no_op_out(iter, a, out, floor_kernel),
        round_out: |iter, a, out| unary_ops::integer_no_op_out(iter, a, out, round_kernel),
        round_decimals_out: |iter, _, decimals, _| round_decimals_kernel(iter, decimals),
        reciprocal_out: |iter, _, _| reciprocal_kernel(iter),
        sqrt_out: |iter, _, _| sqrt_kernel(iter),
        rsqrt_out: |iter, _, _| rsqrt_kernel(iter),
        exp_out: |iter, _, _| exp_kernel(iter),
        log_out: |iter, _, _| log_kernel(iter),
        log1p_out: |iter, _, _| log1p_kernel(iter),
        sin_out: |iter, _, _| sin_kernel(iter),
        cos_out: |iter, _, _| cos_kernel(iter),
        tanh_out: |iter, _, _| tanh_kernel(iter),
        tanh_backward_grad_input: |iter, _, _, _| tanh_backward_kernel(iter),
        sigmoid_out: |iter, _, _| sigmoid_kernel(iter),
        sigmoid_backward_grad_input: |iter, _, _, _| sigmoid_backward_kernel(iter),

        // Activation functions.
        relu: activation::relu,
        relu_: activation::relu_,
        threshold_backward_grad_input: |iter, _, _, threshold, _| {
            threshold_backward_kernel(iter, threshold)
        },
        leaky_relu_out: |iter, _, slope, _| leaky_relu_kernel(iter, slope),
        leaky_relu_backward_grad_input: |iter, _, _, slope, _, _| {
            leaky_relu_backward_kernel(iter, slope)
        },
        gelu_out: |iter, _, approximate, _| gelu_kernel_impl(iter, GeluType::parse(approximate)?),
        gelu_backward_grad_input: |iter, _, _, approximate, _| {
            gelu_backward_kernel_impl(iter, GeluType::parse(approximate)?)
        },
        silu_out: |iter, _, _| silu_kernel(iter),
        silu_backward_grad_input: |iter, _, _, _| silu_backward_kernel(iter),
        log_sigmoid_forward: activation::log_sigmoid_forward,
        log_sigmoid_forward_output: |a, output, buffer| {
            activation::log_sigmoid_forward_out(a, output, buffer, log_sigmoid_cpu_kernel)
        },
        log_sigmoid_backward: activation::log_sigmoid_backward,
        log_sigmoid_backward_grad_input: |grad, a, buffer, out| {
            let kernel = log_sigmoid_backward_cpu_kernel;
            activation::log_sigmoid_backward_out(grad, a, buffer, out, kernel)
        },
        equal: |a, b| reduce_ops::equal(a, b, equal_kernel),
        masked_fill_: indexing::masked_fill_,
        masked_fill__scalar: |a, mask, value| {
            indexing::masked_fill__scalar(a, mask, value, masked_fill_kernel)
        },
    }
}
