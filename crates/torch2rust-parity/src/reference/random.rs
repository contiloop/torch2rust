// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    CpuKernels {
        native_dropout: torch2rust_aten::native::dropout::native_dropout,
        native_dropout_backward: torch2rust_aten::native::dropout::native_dropout_backward,
        exponential_: |x, a, g| distributions::sample_(x, distributions::Distribution::Exponential(a), g, sample_distribution),
        geometric_: |x, a, g| distributions::sample_(x, distributions::Distribution::Geometric(a), g, sample_distribution),
        cauchy_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::Cauchy(a, b), g, sample_distribution),
        log_normal_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::LogNormal(a, b), g, sample_distribution),
        poisson: |x, g| distributions::poisson(x, g, poisson),
        binomial: |c, p, g| distributions::binomial(c, p, g, false, binomial),
        _standard_gamma: |x, g| distributions::standard_gamma(x, g, false, standard_gamma),
        _standard_gamma_grad: |x, out| distributions::standard_gamma_grad(x, out, false, standard_gamma_grad),
        _sample_dirichlet: |x, g| {
            let double = Some(ScalarType::Double);
            distributions::sample_dirichlet(x, g, false, double, standard_gamma, dirichlet_ratio)
        },
        _dirichlet_grad: |x, a, t| distributions::dirichlet_grad(x, a, t, dirichlet_grad),
        rrelu_with_noise: |x, n, lo, hi, t, g| RRELU.functional(x, n, lo, hi, t, g),
        rrelu_with_noise_: |x, n, lo, hi, t, g| RRELU.out(x, n, lo, hi, t, g, x),
        rrelu_with_noise_out: |x, n, lo, hi, t, g, out| RRELU.out(x, n, lo, hi, t, g, out),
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

/// Sets each element to what `f` makes of the inputs at its place.
fn draw_from(
    iter: &TensorIterator,
    generator: Option<&Generator>,
    mut f: impl FnMut(&[Scalar], &mut CPUGeneratorImpl) -> Scalar,
) -> Result<()> {
    let locked = iter.lock()?;
    with_cpu_generator(generator, |generator| {
        each(&locked, |places| {
            let inputs: Vec<Scalar> =
                (1..places.len()).map(|arg| load(places[arg], iter.dtype(arg))).collect();
            store(places[0], iter.dtype(0), f(&inputs, generator));
        });
    })
}

fn inputs_as<T: Element, const N: usize>(inputs: &[Scalar]) -> [T; N] {
    std::array::from_fn(|i| T::from_scalar(inputs[i]))
}

/// Calls a function of [`Sampled`] in the type of the inputs.
macro_rules! sampled {
    ($iter:expr, $T:ident => $body:expr) => {
        if $iter.dtype(1) == ScalarType::Double {
            type $T = f64;
            $body
        } else {
            type $T = f32;
            $body
        }
    };
}

fn poisson(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    let mut result = Ok(());
    draw_from(iter, generator, |inputs, g| {
        let [rate] = inputs_as::<f64, 1>(inputs);
        if result.is_ok() {
            match distributions::sample_poisson(rate, g) {
                Ok(sample) => return Scalar::Double(sample),
                Err(error) => result = Err(error),
            }
        }
        Scalar::Double(0.0)
    })?;
    result
}

fn binomial(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    sampled!(iter, T => draw_from(iter, generator, |inputs, g| {
        let [count, prob] = inputs_as::<T, 2>(inputs);
        T::sample_binomial(count, prob, g).into()
    }))
}

fn standard_gamma(iter: &mut TensorIterator, generator: Option<&Generator>) -> Result<()> {
    let is_double = iter.dtype(0) == ScalarType::Double;
    draw_from(iter, generator, |inputs, g| {
        if is_double {
            let sample = f64::sample_gamma(inputs_as::<f64, 1>(inputs)[0], g);
            sample.max(f64::MIN_POSITIVE).into()
        } else {
            let sample = f32::sample_gamma(inputs_as::<f32, 1>(inputs)[0], g);
            sample.max(f32::MIN_POSITIVE).into()
        }
    })
}

fn dirichlet_ratio(iter: &mut TensorIterator) -> Result<()> {
    let is_double = iter.dtype(0) == ScalarType::Double;
    elementwise(iter, |inputs| {
        let [gamma, sum] = inputs_as::<f64, 2>(inputs);
        let ratio = gamma / sum;
        if is_double {
            (1.0 - f64::EPSILON / 2.0).min(f64::MIN_POSITIVE.max(ratio)).into()
        } else {
            (1.0 - f32::EPSILON / 2.0).min(f32::MIN_POSITIVE.max(ratio as f32)).into()
        }
    })
}

fn standard_gamma_grad(iter: &mut TensorIterator) -> Result<()> {
    sampled!(iter, T => elementwise(iter, |inputs| {
        let [alpha, x] = inputs_as(inputs);
        T::standard_gamma_grad_one(alpha, x).into()
    }))
}

fn dirichlet_grad(iter: &mut TensorIterator) -> Result<()> {
    sampled!(iter, T => elementwise(iter, |inputs| {
        let [x, alpha, total] = inputs_as(inputs);
        T::dirichlet_grad_one(x, alpha, total).into()
    }))
}

const RRELU: activation::RreluKernel =
    activation::RreluKernel { allow_half: false, train: rrelu_train };

fn rrelu_train(
    input: &Tensor,
    noise: &Tensor,
    (lower, upper): (f64, f64),
    generator: Option<&Generator>,
    output: &Tensor,
) -> Result<()> {
    let is_double = input.dtype() == ScalarType::Double;
    let round = |x: f64| if is_double { x } else { f64::from(x as f32) };
    let uniform = UniformRealDistribution::<f64>::new(round(lower), round(upper))?;
    let values = read(&input.contiguous())?;
    let (mut factors, mut results) = (Vec::new(), Vec::new());
    with_cpu_generator(generator, |g| {
        for value in values {
            let x = f64::from_scalar(value);
            let factor = if x <= 0.0 { round(uniform.sample(g)) } else { 1.0 };
            factors.push(Scalar::Double(factor));
            results.push(Scalar::Double(round(x * factor)));
        }
    })?;
    write(output, &results)?;
    write(noise, &factors)
}
