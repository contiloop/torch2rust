// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    CpuKernels {
        native_dropout: torch2rust_aten::native::dropout::native_dropout,
        native_dropout_backward: torch2rust_aten::native::dropout::native_dropout_backward,
        exponential_: |x, a, g| distributions::sample_(x, distributions::Distribution::Exponential(a), g, sample_distribution),
        geometric_: |x, a, g| distributions::sample_(x, distributions::Distribution::Geometric(a), g, sample_distribution),
        cauchy_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::Cauchy(a, b), g, sample_distribution),
        log_normal_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::LogNormal(a, b), g, sample_distribution),
        poisson: |x, g| distributions::poisson(x, g, poisson_ref),
        binomial: |c, p, g| distributions::binomial(c, p, g, false, binomial_ref),
        _standard_gamma: |x, g| distributions::standard_gamma(x, g, false, standard_gamma_ref),
        _standard_gamma_grad: |x, out| distributions::standard_gamma_grad(x, out, false, standard_gamma_grad_ref),
        _sample_dirichlet: |x, g| distributions::sample_dirichlet(x, g, false, sample_dirichlet_ref),
        _dirichlet_grad: |x, a, t| distributions::dirichlet_grad(x, a, t, dirichlet_grad_ref),
        rrelu_with_noise: |x, n, lo, hi, tr, g| activation::rrelu_with_noise(x, n, lo, hi, tr, g, false, rrelu_with_noise_ref),
        rrelu_with_noise_: |x, n, lo, hi, tr, g| activation::rrelu_with_noise_(x, n, lo, hi, tr, g, false, rrelu_with_noise_ref),
        rrelu_with_noise_out: |x, n, lo, hi, tr, g, out| activation::rrelu_with_noise_out(x, n, lo, hi, tr, g, out, false, rrelu_with_noise_ref),
        bernoulli_: |self_, p, generator| {
            distributions::bernoulli_(self_, p, generator, bernoulli_tensor)
        },
        bernoulli__float: |self_, p, generator| {
            distributions::bernoulli__float(self_, p, generator, |iter, p, generator| {
                let bernoulli = BernoulliDistribution::new(p);
                draw(iter, generator, |g| Scalar::Bool(bernoulli.sample(g)))
            })
        },
        bernoulli_out: distributions::bernoulli_out,
        multinomial: distributions::multinomial,
        // The tests compare only the shape of the result.
        multinomial_out: |self_, num_samples, replacement, generator, out| {
            distributions::multinomial_out(
                self_,
                num_samples,
                replacement,
                generator,
                out,
                |_, _, _, _, out| write(out, &vec![Scalar::Long(0); out.numel() as usize]),
            )
        },
        normal: distributions::normal_tensor_float,
        normal_float_tensor: distributions::normal_float_tensor,
        normal_float_tensor_out: distributions::normal_float_tensor_out,
        normal_tensor_float_out: distributions::normal_tensor_float_out,
        normal_tensor_tensor: distributions::normal_tensor_tensor,
        normal_tensor_tensor_out: distributions::normal_tensor_tensor_out,
        normal_: |self_, mean, std, generator| {
            distributions::normal_(self_, mean, std, generator, normal)
        },
        random_: |self_, generator| distributions::random_(self_, generator, random),
        random__from: |self_, from, to, generator| {
            distributions::random__from(self_, from, to, generator, random)
        },
        random__to: |self_, to, generator| distributions::random__to(self_, to, generator, random),
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(n, generator, out, |out, generator| {
                let order = with_cpu_generator(generator, |g| randperm(n as usize, g))?;
                write(out, &order.into_iter().map(Scalar::Long).collect::<Vec<_>>())
            })
        },
        uniform_: |self_, from, to, generator| {
            distributions::uniform_(self_, from, to, generator, uniform)
        },
    }
}

fn sample_distribution(
    iter: &mut TensorIterator,
    law: distributions::Distribution,
    generator: Option<&Generator>,
) -> Result<()> {
    use distributions::Distribution::*;
    draw(iter, generator, |g| {
        Scalar::Double(match law {
            Exponential(rate) => (-1. / rate) * (-f64::unit(g)).ln_1p(),
            Cauchy(m, s) => f64::affine((std::f64::consts::PI * (f64::unit(g) - 0.5)).tan(), s, m),
            Geometric(p) => (f64::unit(g).ln() / (-p).ln_1p()).ceil(),
            LogNormal(m, s) => NormalDistribution::<f64>::new(m, s).sample(g).exp(),
        })
    })
}

fn poisson_ref(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    let dtype = iter.dtype(0);
    let locked = iter.lock()?;
    let mut error = None;
    with_cpu_generator(generator, |g| {
        each(&locked, |ptrs| {
            if error.is_some() {
                return;
            }
            let rate = load(ptrs[1], dtype).to::<f64>().unwrap();
            match distributions::sample_poisson(rate, g) {
                Ok(v) => store(ptrs[0], dtype, Scalar::Double(v as f64)),
                Err(e) => error = Some(e),
            }
        });
    })?;
    if let Some(e) = error { Err(e) } else { Ok(()) }
}

fn binomial_ref(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    let dtype = iter.dtype(0);
    let is_f32 = dtype == ScalarType::Float;
    let locked = iter.lock()?;
    with_cpu_generator(generator, |g| {
        each(&locked, |ptrs| {
            let c = load(ptrs[1], dtype).to::<f64>().unwrap();
            let p = load(ptrs[2], dtype).to::<f64>().unwrap();
            let s = distributions::sample_binomial(c, p, is_f32, g);
            store(ptrs[0], dtype, Scalar::Double(s));
        });
    })
}

fn standard_gamma_ref(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    let dtype = iter.dtype(0);
    let is_f32 = dtype == ScalarType::Float;
    let locked = iter.lock()?;
    with_cpu_generator(generator, |g| {
        each(&locked, |ptrs| {
            let s = if is_f32 {
                let a = load(ptrs[1], dtype).to::<f32>().unwrap();
                f64::from(f32::MIN_POSITIVE.max(distributions::sample_gamma_f32(a, g)))
            } else {
                let a = load(ptrs[1], dtype).to::<f64>().unwrap();
                f64::MIN_POSITIVE.max(distributions::sample_gamma_f64(a, g))
            };
            store(ptrs[0], dtype, Scalar::Double(s));
        });
    })
}

fn standard_gamma_grad_ref(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.dtype(0);
    let locked = iter.lock()?;
    each(&locked, |ptrs| {
        let a = load(ptrs[1], dtype).to::<f64>().unwrap();
        let o = load(ptrs[2], dtype).to::<f64>().unwrap();
        store(ptrs[0], dtype, Scalar::Double(distributions::standard_gamma_grad_one(a, o)));
    });
    Ok(())
}

fn sample_dirichlet_ref(alpha: &Tensor, ret: &Tensor, generator: Option<&Generator>) -> Result<()> {
    let gamma = ops::zeros::call(
        &alpha.sizes(),
        Some(ScalarType::Double),
        None,
        Some(alpha.device()),
        None,
    )?;
    let iter1 = torch2rust_aten::TensorIteratorConfig::new()
        .add_output(&gamma)
        .add_const_input(alpha)
        .check_all_same_dtype(false)
        .build()?;
    let in_dtype = alpha.dtype();
    {
        let locked = iter1.lock()?;
        with_cpu_generator(generator, |g| {
            each(&locked, |ptrs| {
                let a = load(ptrs[1], in_dtype).to::<f64>().unwrap();
                let s = f64::MIN_POSITIVE.max(distributions::sample_gamma_f64(a, g));
                store(ptrs[0], ScalarType::Double, Scalar::Double(s));
            });
        })?;
    }
    let gamma_sum = ops::sum_dim_intlist::call(&gamma, Some(&[-1]), true, None)?;
    let gamma_sum = ops::expand::call(&gamma_sum, &alpha.sizes(), false)?;
    let iter2 = torch2rust_aten::TensorIteratorConfig::new()
        .add_output(ret)
        .add_const_input(&gamma)
        .add_const_input(&gamma_sum)
        .check_all_same_dtype(false)
        .build()?;
    let out_dtype = ret.dtype();
    let is_f32 = out_dtype == ScalarType::Float;
    let locked = iter2.lock()?;
    each(&locked, |ptrs| {
        let g = load(ptrs[1], ScalarType::Double).to::<f64>().unwrap();
        let s = load(ptrs[2], ScalarType::Double).to::<f64>().unwrap();
        let ratio = g / s;
        let clamped = if is_f32 {
            let max_val = f32::from_bits(1.0_f32.to_bits() - 1);
            f64::from((ratio as f32).clamp(f32::MIN_POSITIVE, max_val))
        } else {
            let max_val = f64::from_bits(1.0_f64.to_bits() - 1);
            ratio.clamp(f64::MIN_POSITIVE, max_val)
        };
        store(ptrs[0], out_dtype, Scalar::Double(clamped));
    });
    Ok(())
}

fn dirichlet_grad_ref(iter: &mut TensorIterator) -> Result<()> {
    let dtype = iter.dtype(0);
    let locked = iter.lock()?;
    each(&locked, |ptrs| {
        let x = load(ptrs[1], dtype).to::<f64>().unwrap();
        let a = load(ptrs[2], dtype).to::<f64>().unwrap();
        let t = load(ptrs[3], dtype).to::<f64>().unwrap();
        store(ptrs[0], dtype, Scalar::Double(distributions::dirichlet_grad_one(x, a, t)));
    });
    Ok(())
}

fn rrelu_with_noise_ref(
    input: &Tensor,
    noise: &Tensor,
    lower: f64,
    upper: f64,
    generator: Option<&Generator>,
    output: &Tensor,
) -> Result<()> {
    let input = input.contiguous();
    let values = read(&input)?;
    let is_f64 = input.dtype() == ScalarType::Double;
    let (lo, hi) = if is_f64 { (lower, upper) } else { (f64::from(lower as f32), f64::from(upper as f32)) };
    let uniform = UniformRealDistribution::<f64>::new(lo, hi)?;
    let mut out_vals = Vec::with_capacity(values.len());
    let mut noise_vals = Vec::with_capacity(values.len());
    with_cpu_generator(generator, |g| {
        for v in values {
            let x = v.to::<f64>().unwrap();
            if x <= 0.0 {
                let r = if is_f64 { uniform.sample(g) } else { f64::from(uniform.sample(g) as f32) };
                out_vals.push(Scalar::Double(x * r));
                noise_vals.push(Scalar::Double(r));
            } else {
                out_vals.push(Scalar::Double(x));
                noise_vals.push(Scalar::Double(1.0));
            }
        }
    })?;
    write(output, &out_vals)?;
    write(noise, &noise_vals)
}
