// SPDX-License-Identifier: BSD-3-Clause

fn reference_gcd(x: &[Scalar], lcm: bool) -> Scalar {
    let (a, b) = (i64::from_scalar(x[0]) as i128, i64::from_scalar(x[1]) as i128);
    let (mut u, mut v) = (a, b);
    while v != 0 {
        (u, v) = (v, u % v);
    }
    Scalar::Long(if lcm && u != 0 { (a * b / u) as i64 } else { u as i64 }.wrapping_abs())
}

fn reference_remainder(iter: &mut TensorIterator, floor: bool) -> Result<()> {
    let zero = std::cell::Cell::new(false);
    elementwise(iter, |x| {
        arithmetic(
            x[0],
            x[1],
            |a, b| {
                let r = a % b;
                if floor && r != 0.0 && r.is_sign_negative() != b.is_sign_negative() {
                    r + b
                } else {
                    r
                }
            },
            |a, b| {
                if b == 0 {
                    zero.set(true);
                    return 0;
                }
                let r = a.wrapping_rem(b);
                if floor && r != 0 && r.signum() != b.signum() { r + b } else { r }
            },
        )
    })?;
    torch_check!(!zero.get(), "ZeroDivisionError");
    Ok(())
}

kernel_family! { pointwise
    CpuKernels {
        _add_relu: torch2rust_aten::native::binary_ops::add_relu,
        _add_relu_: torch2rust_aten::native::binary_ops::add_relu_inplace,
        _add_relu_out: torch2rust_aten::native::binary_ops::add_relu_out,
        _add_relu_scalar: |x,y,a| torch2rust_aten::native::binary_ops::add_relu_scalar(x,y,a,false),
        _add_relu__scalar: |x,y,a| torch2rust_aten::native::binary_ops::add_relu_scalar(x,y,a,true),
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
        glu_out: |it,_,_,_| elementwise(it,reals(|[a,b]| a*sigmoid(b))),
        mish_out: |it,_,_| elementwise(it,real(|x| x*x.exp().ln_1p().tanh())),
        hardsigmoid_out: |it,_,_| elementwise(it,real(|x| (x+3.).clamp(0.,6.)/6.)),
        hardsigmoid_backward_grad_input: |it,_,_,_| elementwise(it,reals(|[g,x]| if x.abs()<3. {g*f64::from(1.0f32/6.0)} else {0.})),
        softplus_out: |it,_,b,t,_| {
            let [b,t]=[b,t].map(f64::from_scalar);
            elementwise(it,real(|x| if b*x>t {x} else {(b*x).exp().ln_1p()/b}))
        },
        softplus_backward_grad_input: |it,_,_,b,t,_| {
            let [b,t]=[b,t].map(f64::from_scalar);
            elementwise(it,reals(|[g,x]| if b*x>t {g} else {g*sigmoid(b*x)}))
        },
        softshrink_out: |it,_,l,_| {
            let l=f64::from_scalar(l);
            elementwise(it,real(|x| if x.abs()<=l {0.} else if x>l {x-l} else {x+l}))
        },
        softshrink_backward_grad_input: |it,_,_,l,_| {
            let l=f64::from_scalar(l);
            elementwise(it,reals(|[g,x]| if x.abs()<=l {0.} else {g}))
        },
        special_airy_ai_out: |it,_,_|elementwise(it,real(|x|reference_bessel("airy_ai",x))),
        special_bessel_j0_out: |it,_,_|elementwise(it,real(|x|reference_bessel("bessel_j0",x))),
        special_bessel_j1_out: |it,_,_|elementwise(it,real(|x|reference_bessel("bessel_j1",x))),
        special_bessel_y0_out: |it,_,_|elementwise(it,real(|x|reference_bessel("bessel_y0",x))),
        special_bessel_y1_out: |it,_,_|elementwise(it,real(|x|reference_bessel("bessel_y1",x))),
        special_modified_bessel_i0_out: |it,_,_|elementwise(it,real(|x|reference_bessel("modified_bessel_i0",x))),
        special_modified_bessel_i1_out: |it,_,_|elementwise(it,real(|x|reference_bessel("modified_bessel_i1",x))),
        special_modified_bessel_k0_out: |it,_,_|elementwise(it,real(|x|reference_bessel("modified_bessel_k0",x))),
        special_modified_bessel_k1_out: |it,_,_|elementwise(it,real(|x|reference_bessel("modified_bessel_k1",x))),
        special_scaled_modified_bessel_k0_out: |it,_,_|elementwise(it,real(|x|reference_bessel("scaled_modified_bessel_k0",x))),
        special_scaled_modified_bessel_k1_out: |it,_,_|elementwise(it,real(|x|reference_bessel("scaled_modified_bessel_k1",x))),
        special_spherical_bessel_j0_out: |it,_,_|elementwise(it,real(|x|reference_bessel("spherical_bessel_j0",x))),

        hash_tensor_out: torch2rust_aten::native::reduce_ops::hash_out,
        isin_tensor_tensor_out: torch2rust_aten::native::tensor_compare::isin,
        isin_tensor_scalar_out: torch2rust_aten::native::tensor_compare::isin_ts,
        isin_scalar_tensor_out: torch2rust_aten::native::tensor_compare::isin_st,
        frexp_tensor_out: torch2rust_aten::native::unary_ops::frexp_out,

        mvlgamma_out: unary_ops::mvlgamma_out,
        digamma_out: |it,_,_| elementwise(it,real(|x|reference_gamma("Digamma",x,0.0))),
        lgamma_out: |it,_,_| elementwise(it,real(|x|reference_gamma("Lgamma",x,0.0))),
        i0_out: |it,_,_| elementwise(it,real(|x|reference_gamma("I0",x,0.0))),
        special_i0e_out: |it,_,_| {
            let dtype=it.dtype(1);
            elementwise(it,real(|x|reference_i0e(x,dtype)))
        },
        special_i1_out: |it,_,_| elementwise(it,real(|x|reference_gamma("I1",x,0.0))),
        special_i1e_out: |it,_,_| elementwise(it,real(|x|reference_gamma("I1e",x,0.0))),
        igamma_out: |it,_,_,_| elementwise(it,reals(|[a,b]|reference_gamma("Igamma",a,b))),
        igammac_out: |it,_,_,_| elementwise(it,reals(|[a,b]|reference_gamma("Igammac",a,b))),
        special_zeta_out: |it,_,_,_| elementwise(it,reals(|[a,b]|reference_gamma("Zeta",a,b))),
        polygamma_out: |it,n,_,_| elementwise(it,real(|x|reference_gamma("Polygamma",x,n as f64))),

        logit: unary_ops::logit,
        logit_: |a,e| torch2rust_aten::ops::logit_out::call(a,e,a),
        logit_out: |a,e,o|unary_ops::logit_out(a,e,o,reference_logit),
        nan_to_num_out: |a,n,p,m,o|unary_ops::nan_to_num_out(a,n,p,m,o,reference_nan_to_num),
        copysign_out: |it,_,_,_| elementwise(it,reals(|[a,b]|a.copysign(b))),
        logaddexp_out: |it,_,_,_| elementwise(it,reals(|[a,b]|(a.exp()+b.exp()).ln())),
        logaddexp2_out: |it,_,_,_| elementwise(it,reals(|[a,b]|(a.exp2()+b.exp2()).log2())),
        xlogy_outtensor: |it,_,_,_| {
            let dtype=it.common_dtype();
            elementwise(it,reals(|[a,b]|if a==0.0 && !b.is_nan(){0.0}else if dtype==ScalarType::Half{a*in_type(b.ln().into(),dtype).to_double()}else{a*b.ln()}))
        },
        special_xlog1py_out: |it,_,_,_| elementwise(it,reals(|[a,b]|if a==0.0 && !b.is_nan(){0.0}else{a*b.ln_1p()})),
        nextafter_out: |it,_,_,_| elementwise(it,reals(|[a,b]|if a==b{b}else if a<b{a.next_up()}else{a.next_down()})),
        logit_backward_grad_input: |it,_,_,eps,_|reference_logit_backward(it,eps),

        erf_out: |it,_,_| elementwise(it,real(|x|special_value("erf",x))),
        erfc_out: |it,_,_| elementwise(it,real(|x|special_value("erfc",x))),
        erfinv_out: |it,_,_| elementwise(it,real(|x|special_value("erfinv",x))),
        special_entr_out: |it,_,_| elementwise(it,real(|x|special_value("special_entr",x))),
        special_ndtri_out: |it,_,_| elementwise(it,real(|x|special_value("special_ndtri",x))),
        special_log_ndtr_out: |it,_,_| elementwise(it,real(|x|special_value("special_log_ndtr",x))),
        special_erfcx_out: |it,_,_| elementwise(it,real(|x|special_value("special_erfcx",x))),
        special_chebyshev_polynomial_t_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ChebyshevT",x,n))),
        special_chebyshev_polynomial_u_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ChebyshevU",x,n))),
        special_chebyshev_polynomial_v_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ChebyshevV",x,n))),
        special_chebyshev_polynomial_w_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ChebyshevW",x,n))),
        special_hermite_polynomial_h_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("HermiteH",x,n))),
        special_hermite_polynomial_he_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("HermiteHe",x,n))),
        special_laguerre_polynomial_l_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("LaguerreL",x,n))),
        special_legendre_polynomial_p_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("LegendreP",x,n))),
        special_shifted_chebyshev_polynomial_t_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ShiftedChebyshevT",x,n))),
        special_shifted_chebyshev_polynomial_u_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ShiftedChebyshevU",x,n))),
        special_shifted_chebyshev_polynomial_v_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ShiftedChebyshevV",x,n))),
        special_shifted_chebyshev_polynomial_w_out: |it,_,_,_| elementwise(it,reals(|[x,n]|reference_polynomial("ShiftedChebyshevW",x,n))),

        __lshift__: torch2rust_aten::ops::bitwise_left_shift::call,
        __lshift___scalar: torch2rust_aten::ops::bitwise_left_shift_tensor_scalar::call,
        __ilshift__: torch2rust_aten::ops::bitwise_left_shift_::call,
        __ilshift___scalar: torch2rust_aten::ops::bitwise_left_shift__tensor_scalar::call,
        __rshift__: torch2rust_aten::ops::bitwise_right_shift::call,
        __rshift___scalar: torch2rust_aten::ops::bitwise_right_shift_tensor_scalar::call,
        __irshift__: torch2rust_aten::ops::bitwise_right_shift_::call,
        __irshift___scalar: torch2rust_aten::ops::bitwise_right_shift__tensor_scalar::call,
        bitwise_and_tensor_out: |iter,_,_,_| elementwise(iter,|x| {let a=i64::from_scalar(x[0]);let b=i64::from_scalar(x[1]);Scalar::Long(a & b)}),
        bitwise_or_tensor_out: |iter,_,_,_| elementwise(iter,|x| {let a=i64::from_scalar(x[0]);let b=i64::from_scalar(x[1]);Scalar::Long(a | b)}),
        bitwise_xor_tensor_out: |iter,_,_,_| elementwise(iter,|x| {let a=i64::from_scalar(x[0]);let b=i64::from_scalar(x[1]);Scalar::Long(a ^ b)}),
        bitwise_left_shift_tensor_out: |iter,_,_,_| elementwise(iter,|x| {let a=i64::from_scalar(x[0]);let b=i64::from_scalar(x[1]);Scalar::Long(a.checked_shl(b as u32).unwrap_or(0))}),
        bitwise_right_shift_tensor_out: |iter,_,_,_| elementwise(iter,|x| {let a=i64::from_scalar(x[0]);let b=i64::from_scalar(x[1]);Scalar::Long(a.checked_shr(b as u32).unwrap_or(a >> 63))}),
        acos_out: |it,_,_| elementwise(it,real(f64::acos)),
        asin_out: |it,_,_| elementwise(it,real(f64::asin)),
        atan_out: |it,_,_| elementwise(it,real(f64::atan)),
        acosh_out: |it,_,_| elementwise(it,real(f64::acosh)),
        asinh_out: |it,_,_| elementwise(it,real(f64::asinh)),
        atanh_out: |it,_,_| elementwise(it,real(f64::atanh)),
        sinh_out: |it,_,_| elementwise(it,real(f64::sinh)),
        cosh_out: |it,_,_| elementwise(it,real(f64::cosh)),
        tan_out: |it,_,_| elementwise(it,real(f64::tan)),
        exp2_out: |it,_,_| elementwise(it,real(f64::exp2)),
        expm1_out: |it,_,_| elementwise(it,real(f64::exp_m1)),
        log2_out: |it,_,_| elementwise(it,real(f64::log2)),
        log10_out: |it,_,_| elementwise(it,real(f64::log10)),
        sinc_out: |it,_,_| elementwise(it,real(|x|if x==0.0{1.0}else{let y=x*std::f64::consts::PI;y.sin()/y})),
        atan2_out: |it,_,_,_| elementwise(it,reals(|[a,b]|a.atan2(b))),
        fmax_out: |it,_,_,_| elementwise(it,reals(|[a,b]|a.max(b))),
        fmin_out: |it,_,_,_| elementwise(it,reals(|[a,b]|a.min(b))),
        gcd_out: |it,_,_,_| elementwise(it,|x|reference_gcd(x,false)),
        lcm_out: |it,_,_,_| elementwise(it,|x|reference_gcd(x,true)),
        heaviside_out: |it,_,_,_| elementwise(it,reals(|[a,b]|if a==0.0{b}else{f64::from(a>0.0)})),
        hypot_out: |it,_,_,_| elementwise(it,reals(|[a,b]|a.hypot(b))),
        signbit_out: |it,_,_| elementwise(it,|x| x[0].to_double().is_sign_negative().into()),
        isposinf_out: |it,_,_| elementwise(it,|x| (x[0].to_double()==f64::INFINITY).into()),
        isneginf_out: |it,_,_| elementwise(it,|x| (x[0].to_double()==f64::NEG_INFINITY).into()),
        bitwise_not_out: |iter,_,_| if iter.common_dtype()==ScalarType::Bool {elementwise(iter,|x|(!truth(x[0])).into())}else{elementwise(iter,|x| {let a=i64::from_scalar(x[0]);Scalar::Long(!a)})},

        frac_out: |iter,_,_| elementwise(iter,real(|x|x-x.trunc())),
        trunc_out: |iter,a,out| unary_ops::integer_no_op_out(iter,a,out,|it| elementwise(it,real(f64::trunc))),
        remainder_tensor_out: |iter,_,_,_| reference_remainder(iter,true),
        fmod_tensor_out: |iter,_,_,_| reference_remainder(iter,false),
        floor_divide: binary_ops::floor_divide,
        floor_divide_: binary_ops::floor_divide_,
        floor_divide_out: binary_ops::floor_divide_out,
        remainder_scalar_tensor: binary_ops::remainder_scalar_tensor,
        rsub: binary_ops::rsub,

        angle: unary_ops::angle,
        angle_out: |x,out| unary_ops::angle_out(x,out, |it| elementwise(it,|v| {
            let z=v[0].to::<torch2rust_c10::Complex<f64>>().unwrap();
            Scalar::Double(z.im.atan2(z.re))
        })),
        complex_out: |a,b,out| tensor_factories::complex_out(a,b,out,|it| elementwise(it, |v|
            Scalar::from(torch2rust_c10::Complex::new(v[0].to_double(),v[1].to_double())))),
        polar_out: |a,b,out| tensor_factories::complex_out(a,b,out,|it| elementwise(it, |v| {
            let (s,c)=v[1].to_double().sin_cos();
            Scalar::from(torch2rust_c10::Complex::new(v[0].to_double()*c,v[0].to_double()*s))
        })),
        conj_physical_out: unary_ops::conj_physical_out,
        addcdiv_out: |iter, _, _, _, value, _| {
            let value = f64::from_scalar(value);
            elementwise(iter, reals(|[x, a, b]| x + value * a / b))
        },
        addcmul_out: |iter, _, _, _, value, _| {
            let dtype = iter.dtype(0);
            let value = at_dispatch_stored_types!(dtype, "addcmul", T => value.to::<T>().map(Scalar::from))?;
            elementwise(iter, |x| add(x[0], mul(value, mul(x[1], x[2]))))
        },
        ceil_out: |iter, self_, out| {
            unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                elementwise(iter, real(f64::ceil))
            })
        },
        floor_out: |iter, self_, out| {
            unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                elementwise(iter, real(f64::floor))
            })
        },
        ge_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a >= b)),
        gelu_backward_grad_input: |iter, _, _, approximate, _| match GeluType::parse(approximate)? {
            GeluType::None => {
                elementwise(iter, reals(|[grad, x]| grad * (normal_cdf(x) + x * normal_pdf(x))))
            }
            GeluType::Tanh => elementwise(
                iter,
                reals(|[grad, x]| {
                    let (inner, derivative) = gelu_inner(x);
                    let tanh = inner.tanh();
                    grad * 0.5 * (1.0 + tanh + x * (1.0 - tanh * tanh) * derivative)
                }),
            ),
        },
        gelu_out: |iter, _, approximate, _| match GeluType::parse(approximate)? {
            GeluType::None => elementwise(iter, real(|x| x * normal_cdf(x))),
            GeluType::Tanh => elementwise(iter, real(|x| 0.5 * x * (1.0 + gelu_inner(x).0.tanh()))),
        },
        gt_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a > b)),
        le_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a <= b)),
        leaky_relu_backward_grad_input: |iter, _, _, slope, _, _| {
            let slope = f64::from_scalar(slope);
            elementwise(iter, reals(|[x, grad]| if x > 0.0 { grad } else { grad * slope }))
        },
        leaky_relu_out: |iter, _, slope, _| {
            let slope = f64::from_scalar(slope);
            elementwise(iter, real(|x| if x > 0.0 { x } else { x * slope }))
        },
        lerp_scalar_out: |iter, _, _, weight, _| {
            let weight = f64::from_scalar(weight);
            elementwise(iter, reals(|[a, b]| a + weight * (b - a)))
        },
        lerp_tensor_out: |iter, _, _, _, _| elementwise(iter, reals(|[a, b, w]| a + w * (b - a))),
        log1p_out: |iter, _, _| elementwise(iter, real(f64::ln_1p)),
        log_out: |iter, _, _| elementwise(iter, real(f64::ln)),
        log_sigmoid_backward: activation::log_sigmoid_backward,
        log_sigmoid_backward_grad_input: |grad_output, self_, buffer, grad_input| {
            activation::log_sigmoid_backward_out(grad_output, self_, buffer, grad_input, |iter| {
                elementwise(
                    iter,
                    reals(|[x, buffer, grad]| {
                        let rest = buffer / (1.0 + buffer);
                        grad * if x < 0.0 { 1.0 - rest } else { rest }
                    }),
                )
            })
        },
        lt_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a < b)),
        lt_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a < b)),
        maximum_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], Some(x[1]), None)),
        minimum_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], None, Some(x[1]))),
        reciprocal_out: |iter, _, _| elementwise(iter, real(f64::recip)),
        round_decimals_out: |iter, _, decimals, _| {
            let scale = 10f64.powi(decimals as i32);
            elementwise(iter, real(|x| (x * scale).round_ties_even() / scale))
        },
        round_out: |iter, self_, out| {
            unary_ops::integer_no_op_out(iter, self_, out, |iter| {
                elementwise(iter, real(f64::round_ties_even))
            })
        },
        rsqrt_out: |it,_,_| {
            let dtype=it.dtype(1);
            let scalar=cfg!(target_arch="aarch64") || it.shape().first().copied().unwrap_or(1)<32 || it.strides(1).first().is_some_and(|&stride|stride!=2);
            elementwise(it,real(|x|{
                let root=if dtype==ScalarType::Half && scalar { in_type(x.sqrt().into(),dtype).to_double() }else{x.sqrt()};
                1.0/root
            }))
        },
        sgn_out: |iter, _, _| elementwise(iter, |x| match x[0] {
            Scalar::ComplexDouble(z) => {
                let r = z.re.hypot(z.im);
                if r==0.0 { x[0] } else { Complex::new(z.re/r,z.im/r).into() }
            }
            v => sign(f64::from_scalar(v)).into()
        }),
        sigmoid_backward_grad_input: |iter, _, _, _| {
            elementwise(iter, reals(|[grad, y]| grad * (1.0 - y) * y))
        },
        sign_out: |iter, _, _| elementwise(iter, real(sign)),
        silu_backward_grad_input: |iter, _, _, _| {
            elementwise(iter, reals(|[grad, x]| grad * sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x)))))
        },
        silu_out: |iter, _, _| elementwise(iter, real(|x| x * sigmoid(x))),
        sin_out: |iter, _, _| elementwise(iter, real(f64::sin)),
        sqrt_out: |iter, _, _| elementwise(iter, real(f64::sqrt)),
        tanh_backward_grad_input: |iter, _, _, _| {
            elementwise(iter, reals(|[grad, y]| grad * (1.0 - y * y)))
        },
        tanh_out: |iter, _, _| elementwise(iter, real(f64::tanh)),
        _prelu_kernel: torch2rust_aten::native::activation::prelu_kernel,
        _prelu_kernel_backward: torch2rust_aten::native::activation::prelu_kernel_backward,
        threshold_out: |it, _, level, value, _| {
            torch_check_not_implemented!(it.common_dtype() != ScalarType::Bool && !it.common_dtype().is_complex_type(), "unsupported threshold dtype");
            let level = f64::from_scalar(level);
            elementwise(it, |x| if f64::from_scalar(x[0]) <= level { value } else { x[0] })
        },
        hardshrink_out: |it, _, limit, _| {
            let limit = f64::from_scalar(limit);
            elementwise(it, real(|x| if x.abs() <= limit { 0.0 } else { x }))
        },
        hardshrink_backward_grad_input: |it, _, _, limit, _| {
            let limit = f64::from_scalar(limit);
            elementwise(it, reals(|[g,x]| if x.abs() <= limit { 0.0 } else { g }))
        },
        elu_out: |it, _, a, s, i, _| {
            let [a,s,i] = [a,s,i].map(f64::from_scalar);
            elementwise(it, real(|x| s * if x > 0.0 { x } else { a * (x*i).exp_m1() }))
        },
        elu_backward_grad_input: |it, _, a, s, i, result, _, _| {
            let [a,s,i] = [a,s,i].map(f64::from_scalar);
            elementwise(it, reals(|[g,x]| g * if x > 0.0 { s } else if result { i*(x+a*s) } else { i*s*a*(x*i).exp() }))
        },
        threshold_backward_grad_input: |iter, _, _, threshold, _| {
            let threshold = f64::from_scalar(threshold);
            elementwise(iter, reals(|[x, grad]| if x <= threshold { 0.0 } else { grad }))
        },
        abs_out: |self_, out| {
            unary_ops::abs_out(self_, out, |iter| {
                torch_check_not_implemented!(
                    iter.dtype(0) != ScalarType::Bool,
                    "abs is not for bool"
                );
                elementwise(iter, |x| {
                    if let Scalar::ComplexDouble(z)=x[0] {return z.re.hypot(z.im).into();}
                    arithmetic(x[0], x[0], |x, _| x.abs(), |x, _| x.wrapping_abs())
                })
            })
        },
        add_out: |iter, _, _, alpha, _| elementwise(iter, |x| add(x[0], mul(alpha, x[1]))),
        clamp_max_out: |iter, _, max, out| {
            tensor_compare::clamp_out(iter, None, Some(max), out, clamp_kernel)
        },
        clamp_max_tensor_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], None, Some(x[1]))),
        clamp_min_out: |iter, _, min, out| {
            tensor_compare::clamp_out(iter, Some(min), None, out, clamp_kernel)
        },
        clamp_min_tensor_out: |iter, _, _, _| elementwise(iter, |x| clamp(x[0], Some(x[1]), None)),
        clamp_out: |iter, _, min, max, out| {
            tensor_compare::clamp_out(iter, min, max, out, clamp_kernel)
        },
        clamp_tensor_out: |iter, _, min, max, _| {
            // The iterator has only the limits that exist.
            let (has_min, has_max) = (min.is_some(), max.is_some());
            elementwise(iter, |x| {
                let max = has_max.then(|| x[1 + usize::from(has_min)]);
                clamp(x[0], has_min.then(|| x[1]), max)
            })
        },
        cos_out: |iter, _, _| elementwise(iter, real(f64::cos)),
        div_out: |iter, _, _, _| {
            let value = iter.original_cpu_scalar(2)?;
            elementwise(iter, |x| {
                let other=value.unwrap_or(x[1]);
                if x[0].is_complex() || other.is_complex() {
                    (Complex::from_scalar(x[0])/Complex::from_scalar(other)).into()
                } else { Scalar::Double(f64::from_scalar(x[0]) / f64::from_scalar(other)) }
            })
        },
        div_out_mode: |iter, _, _, mode, _| {
            let mode = RoundingMode::parse(mode)?;
            elementwise(iter, |x| {
                let quotient = f64::from_scalar(x[0]) / f64::from_scalar(x[1]);
                Scalar::Double(match mode {
                    RoundingMode::True => quotient,
                    RoundingMode::Trunc => quotient.trunc(),
                    RoundingMode::Floor => quotient.floor(),
                })
            })
        },
        eq_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a == b)),
        eq_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a == b)),
        equal: |self_, other| {
            reduce_ops::equal(self_, other, |iter| {
                let dtype = iter.common_dtype();
                let locked = iter.lock()?;
                let mut is_equal = true;
                each(&locked, |places| {
                    let [a, b] =
                        [places[0], places[1]].map(|place| f64::from_scalar(load(place, dtype)));
                    is_equal &= a == b;
                });
                Ok(is_equal)
            })
        },
        exp_out: |iter, _, _| elementwise(iter, real(f64::exp)),
        ge_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a >= b)),
        gt_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a > b)),
        isnan: tensor_compare::isnan,
        le_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a <= b)),
        log_sigmoid_forward: activation::log_sigmoid_forward,
        log_sigmoid_forward_output: |self_, output, buffer| {
            activation::log_sigmoid_forward_out(self_, output, buffer, |iter| {
                let dtype = iter.dtype(0);
                let locked = iter.lock()?;
                each(&locked, |places| {
                    let x = f64::from_scalar(load(places[2], dtype));
                    let rest = (-x.abs()).exp();
                    store(places[0], dtype, Scalar::Double(x.min(0.0) - rest.ln_1p()));
                    store(places[1], dtype, Scalar::Double(rest));
                });
                Ok(())
            })
        },
        logical_and_out: |self_, other, out| {
            binary_ops::comparison_op_out(self_, other, out, |iter| {
                elementwise(iter, |x| (truth(x[0]) && truth(x[1])).into())
            })
        },
        logical_not_out: |self_, out| {
            unary_ops::logical_not_out(self_, out, |iter| {
                elementwise(iter, |x| (!truth(x[0])).into())
            })
        },
        logical_xor_out: |self_, other, out| {
            binary_ops::comparison_op_out(self_, other, out, |iter| {
                elementwise(iter, |x| (truth(x[0]) ^ truth(x[1])).into())
            })
        },
        logical_or_out: |self_, other, out| {
            binary_ops::comparison_op_out(self_, other, out, |iter| {
                elementwise(iter, |x| (truth(x[0]) || truth(x[1])).into())
            })
        },
        masked_fill_: indexing::masked_fill_,
        masked_fill__scalar: |self_, mask, value| {
            indexing::masked_fill__scalar(self_, mask, value, |iter, value| {
                let dtype = iter.dtype(0);
                // The kernel of the original checks the number even if no element changes.
                torch2rust_aten::at_dispatch_stored_and_complex!(dtype, "masked_fill", T => value.to::<T>().map(|_| ()))?;
                let locked = iter.lock()?;
                each(&locked, |places| {
                    if truth(load(places[1], ScalarType::Bool)) {
                        store(places[0], dtype, value);
                    }
                });
                Ok(())
            })
        },
        mul_out: |iter, _, _, _| {
            let value = iter.original_cpu_scalar(2)?;
            elementwise(iter, |x| mul(x[0], value.unwrap_or(x[1])))
        },
        ne_scalar_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a != b)),
        ne_tensor_out: |iter, _, _, _| elementwise(iter, compare(|a, b| a != b)),
        neg_out: |iter, _, _| elementwise(iter, |x| mul(Scalar::Long(-1), x[0])),
        pow_scalar_out: pow::pow_scalar_out,
        pow_tensor_scalar_out: |iter, self_, exponent, out| {
            pow::pow_tensor_scalar_out(iter, self_, exponent, out, |iter, exponent| {
                elementwise(iter, |x| power(x[0], exponent))
            })
        },
        pow_tensor_tensor_out: |iter, _, _, _| elementwise(iter, |x| power(x[0], x[1])),
        relu: activation::relu,
        relu_: activation::relu_,
        sigmoid_out: |iter, _, _| elementwise(iter, real(sigmoid)),
        sub_out: |iter, _, _, alpha, _| {
            let minus = alpha.negate()?;
            elementwise(iter, |x| add(x[0], mul(minus, x[1])))
        },
        where_self: |condition, self_, other| {
            tensor_compare::where_self(condition, self_, other, |iter| {
                elementwise(iter, |x| if truth(x[0]) { x[1] } else { x[2] })
            })
        },
        where_self_out: |condition, self_, other, out| {
            tensor_compare::where_self_out(condition, self_, other, out, |iter| {
                elementwise(iter, |x| if truth(x[0]) { x[1] } else { x[2] })
            })
        },
    }
}

fn special_value(name: &str, x: f64) -> f64 {
    let cdf = |v: f64| normal_cdf(v);
    match name {
        "erf" => 2. * cdf(x * std::f64::consts::SQRT_2) - 1.,
        "erfc" => 2. * cdf(-x * std::f64::consts::SQRT_2),
        "special_erfcx" => 2. * cdf(-x * std::f64::consts::SQRT_2) * (x * x).exp(),
        "special_log_ndtr" => cdf(x).ln(),
        "special_entr" => {
            if x == 0. {
                0.
            } else if x < 0. {
                f64::NEG_INFINITY
            } else {
                -x * x.ln()
            }
        }
        "erfinv" | "special_ndtri" => {
            let p = if name == "erfinv" { 0.5 * (x + 1.) } else { x };
            if !(0.0..=1.).contains(&p) {
                return f64::NAN;
            }
            if p == 0.0 || p == 1.0 {
                return f64::INFINITY.copysign(p - 0.5);
            }
            let (mut a, mut b) = (-5., 5.);
            for _ in 0..60 {
                let m = (a + b) * 0.5;
                if cdf(m) < p {
                    a = m;
                } else {
                    b = m;
                }
            }
            if name == "erfinv" { a * std::f64::consts::FRAC_1_SQRT_2 } else { a }
        }
        _ => unreachable!(),
    }
}

fn reference_polynomial(kind: &str, x: f64, n: f64) -> f64 {
    if !n.is_finite() || n.trunc() < 0. {
        return 0.;
    }
    let x = if kind.starts_with("Shifted") { 2. * x - 1. } else { x };
    let mut prev = 0.;
    let mut y = 1.;
    for k in 0..n as i64 {
        let d = k as f64;
        let (a, b) = match kind {
            "HermiteH" => (2. * x, 2. * d),
            "HermiteHe" => (x, d),
            "LaguerreL" => ((2. * d + 1. - x) / (d + 1.), d / (d + 1.)),
            "LegendreP" => ((2. * d + 1.) * x / (d + 1.), d / (d + 1.)),
            k if d == 0. && k.ends_with('T') => (x, 0.),
            k if d == 0. && k.ends_with('V') => (2. * x - 1., 0.),
            k if d == 0. && k.ends_with('W') => (2. * x + 1., 0.),
            _ => (2. * x, 1.),
        };
        (prev, y) = (y, a * y - b * prev);
    }
    y
}

fn reference_logit(it: &mut TensorIterator, eps: Option<f64>) -> Result<()> {
    let half = it.common_dtype() == ScalarType::Half;
    let round = |x: f64| if half { in_type(x.into(), ScalarType::Half).to_double() } else { x };
    let e = round(eps.unwrap_or(-1.));
    let upper = round(1. - e);
    elementwise(
        it,
        real(|x| {
            let y = if e < 0. {
                x
            } else if x < e {
                e
            } else if x > upper {
                upper
            } else {
                x
            };
            round(y / round(1. - y)).ln()
        }),
    )
}
fn reference_logit_backward(it: &mut TensorIterator, eps: Option<f64>) -> Result<()> {
    let e = eps.unwrap_or(-1.);
    elementwise(
        it,
        reals(|[g, x]| {
            if x < e.max(0.) || x > 1. - e.max(0.) {
                if e < 0. { f64::NAN } else { 0. }
            } else {
                g / (x * (1. - x))
            }
        }),
    )
}
fn reference_nan_to_num(it: &mut TensorIterator, [nan, pos, neg]: [f64; 3]) -> Result<()> {
    elementwise(
        it,
        real(|x| {
            if x.is_nan() {
                nan
            } else if x == f64::INFINITY {
                pos
            } else if x == f64::NEG_INFINITY {
                neg
            } else {
                x
            }
        }),
    )
}

fn reference_gamma(op: &str, x: f64, y: f64) -> f64 {
    use std::f64::consts::{PI, TAU};
    match op {
        "I0" | "I0e" | "I1" | "I1e" => {
            // Midpoint quadrature of the integral over [0,pi].
            let scaled = op.ends_with('e');
            let first = op.starts_with("I1");
            (0..128)
                .map(|i| {
                    let c = ((f64::from(i) + 0.5) * PI / 128.).cos();
                    (x * c - if scaled { x.abs() } else { 0. }).exp() * if first { c } else { 1. }
                })
                .sum::<f64>()
                / 128.
        }
        "Digamma" | "Polygamma" if y == 0. => {
            let v = x + 64.;
            v.ln()
                - 0.5 / v
                - 1. / (12. * v * v)
                - (0..64).map(|i| 1. / (x + f64::from(i))).sum::<f64>()
        }
        "Polygamma" => {
            let factorial = (1..=y as i32).map(f64::from).product::<f64>();
            let sign = if y % 2. == 0. { -1. } else { 1. };
            sign * factorial * reference_gamma("Zeta", y + 1., x)
        }
        "Zeta" => {
            let v = y + 128.;
            (0..128).map(|i| (y + f64::from(i)).powf(-x)).sum::<f64>()
                + v.powf(-x) * (v / (x - 1.) + 0.5 + x / (12. * v))
        }
        "Lgamma" => {
            let v = x + 64.;
            (v - 0.5) * v.ln() - v + TAU.ln() * 0.5 + 1. / (12. * v)
                - 1. / (360. * v.powi(3))
                - (0..64).map(|i| (x + f64::from(i)).abs().ln()).sum::<f64>()
        }
        "Igamma" | "Igammac" => {
            let mut sum = 1.;
            for i in (1..=100).rev() {
                sum = 1. + sum * y / (x + f64::from(i));
            }
            let p = sum * (x * y.ln() - y - reference_gamma("Lgamma", x + 1., 0.)).exp();
            if op == "Igamma" { p } else { 1. - p }
        }
        _ => unreachable!(),
    }
}

fn reference_bessel(name: &str, x: f64) -> f64 {
    use std::f64::consts::PI;
    if name == "spherical_bessel_j0" {
        return if x == 0. { 1. } else { x.sin() / x };
    }
    if name == "airy_ai" {
        // Power series of y''=x*y with the Airy initial conditions.
        let mut a = 0.355_028_053_887_817_2;
        let mut b = -0.258_819_403_792_806_8 * x;
        for k in (1..30).rev() {
            let n = f64::from(k * 3);
            a = 0.355_028_053_887_817_2 + a * x.powi(3) / (n * (n - 1.));
            b = -0.258_819_403_792_806_8 * x + b * x.powi(3) / (n * (n + 1.));
        }
        return a + b;
    }
    let first = name.ends_with('1');
    if name.contains("bessel_i") {
        return reference_gamma(if first { "I1" } else { "I0" }, x, 0.);
    }
    if name.contains("bessel_k") {
        if x == 0. {
            return f64::INFINITY;
        }
        if x < 0. {
            return f64::NAN;
        }
        let shift = if name.starts_with("scaled") { 1. } else { 0. };
        return (0..512)
            .map(|i| {
                let c = ((f64::from(i) + 0.5) / 32.).cosh();
                (x * (shift - c)).exp() * if first { c } else { 1. }
            })
            .sum::<f64>()
            / 32.;
    }
    let mut j0 = 1.;
    let mut j1 = 0.;
    let mut harmonic = 0.;
    let mut correction = 0.;
    let mut derivative = 0.;
    let mut term = 1.;
    for i in 1..50 {
        let k = f64::from(i);
        term *= -x * x / (4. * k * k);
        j0 += term;
        j1 -= 2. * k * term / x;
        harmonic += 1. / k;
        correction -= term * harmonic;
        derivative -= 2. * k * term * harmonic / x;
    }
    if name.contains("bessel_j") {
        return if first && x != 0. {
            j1
        } else if first {
            0.
        } else {
            j0
        };
    }
    if x == 0. {
        return f64::NEG_INFINITY;
    }
    let c = (x / 2.).ln() - reference_gamma("Digamma", 1., 0.);
    2. / PI * if first { c * j1 - j0 / x - derivative } else { c * j0 + correction }
}

fn reference_i0e(x: f64, dtype: ScalarType) -> f64 {
    use torch2rust_aten::native::math::{I0E_A, I0E_B};
    if !dtype.is_reduced_floating_type() {
        return reference_gamma("I0e", x, 0.);
    }
    let round = |v: f64| in_type(v.into(), dtype).to_double();
    let x = x.abs();
    let (z, c) = if x <= 8. {
        (round(round(x / 2.) - 2.), I0E_A)
    } else {
        (round(round(32. / x) - 2.), I0E_B)
    };
    let mut p = vec![0., 0.];
    for &v in c {
        let i = p.len();
        p.push(round(round(round(z * p[i - 1]) - p[i - 2]) + round(v)));
    }
    let y = round((p[p.len() - 1] - p[p.len() - 3]) * 0.5);
    if x <= 8. { y } else { y / round(x.sqrt()) }
}
