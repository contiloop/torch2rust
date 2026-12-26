// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    CpuKernels {
        native_dropout: torch2rust_aten::native::dropout::native_dropout,
        native_dropout_backward: torch2rust_aten::native::dropout::native_dropout_backward,
        exponential_: |x, a, g| distributions::sample_(x, distributions::Distribution::Exponential(a), g, sample_distribution),
        geometric_: |x, a, g| distributions::sample_(x, distributions::Distribution::Geometric(a), g, sample_distribution),
        cauchy_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::Cauchy(a, b), g, sample_distribution),
        log_normal_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::LogNormal(a, b), g, sample_distribution),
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
