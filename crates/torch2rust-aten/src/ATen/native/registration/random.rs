// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    ShapeFunctions {
    }
    CompositeImplicitAutogradKernels {
        dropout: dropout::apply::<false, false, false>,
        dropout_: dropout::apply::<false, false, true>,
        feature_dropout: dropout::apply::<true, false, false>,
        feature_dropout_: dropout::apply::<true, false, true>,
        alpha_dropout: dropout::apply::<false, true, false>,
        alpha_dropout_: dropout::apply::<false, true, true>,
        feature_alpha_dropout: dropout::apply::<true, true, false>,
        feature_alpha_dropout_: dropout::apply::<true, true, true>,
        rrelu: activation::rrelu,
        rrelu_: activation::rrelu_,
        _sobol_engine_draw: sobol_engine_ops::_sobol_engine_draw,
        _sobol_engine_ff_: sobol_engine_ops::_sobol_engine_ff_,
        _sobol_engine_scramble_: sobol_engine_ops::_sobol_engine_scramble_,
        _sobol_engine_initialize_state_: sobol_engine_ops::_sobol_engine_initialize_state_,
        rand_generator_out: tensor_factories::rand_generator_out,
        randn_generator_out: tensor_factories::randn_generator_out,
        randn_out: tensor_factories::randn_out,
    }
    CompositeExplicitAutogradKernels {
        bernoulli: distributions::bernoulli,
        bernoulli_p: distributions::bernoulli_p,
        rrelu_with_noise_backward: activation::rrelu_with_noise_backward,
        normal_functional: |x, mean, std, g| crate::ops::normal_::call(&crate::ops::clone::call(x, None)?, mean, std, g),
        normal_float_float: tensor_factories::normal_float_float,
        normal_float_float_out: tensor_factories::normal_float_float_out,
        rand: tensor_factories::rand,
        rand_generator: tensor_factories::rand_generator,
        rand_like: tensor_factories::rand_like,
        rand_like_generator: tensor_factories::rand_like_generator,
        rand_out: tensor_factories::rand_out,
        randint_like: |x, h, t, l, d, p, m| tensor_factories::randint_like(x, 0, h, None, t, l, d, p, m),
        randint_like_generator: |x, h, g, t, l, d, p, m| tensor_factories::randint_like(x, 0, h, g, t, l, d, p, m),
        randint_like_low_dtype: |x, lo, h, t, l, d, p, m| tensor_factories::randint_like(x, lo, h, None, t, l, d, p, m),
        randint_like_low_generator_dtype: tensor_factories::randint_like,
        randint_like_tensor: |x, h, t, l, d, p, m| tensor_factories::randint_like_tensor_generator(x, h, None, t, l, d, p, m),
        randint_like_tensor_generator: tensor_factories::randint_like_tensor_generator,
        randint: tensor_factories::randint,
        randint_generator: tensor_factories::randint_generator,
        randint_generator_out: tensor_factories::randint_generator_out,
        randint_low: tensor_factories::randint_low,
        randint_low_generator: tensor_factories::randint_low_generator,
        randint_low_generator_out: tensor_factories::randint_low_generator_out,
        randint_low_out: tensor_factories::randint_low_out,
        randint_out: tensor_factories::randint_out,
        randn: tensor_factories::randn,
        randn_generator: tensor_factories::randn_generator,
        randn_like: tensor_factories::randn_like,
        randn_like_generator: tensor_factories::randn_like_generator,
        randperm: tensor_factories::randperm,
        randperm_generator: tensor_factories::randperm_generator,
        randperm_out: tensor_factories::randperm_out,
    }
    MetaKernels {
        native_dropout: dropout::native_dropout,
        native_dropout_backward: dropout::native_dropout_backward,
        exponential_: |x, a, g| distributions::sample_(x, distributions::Distribution::Exponential(a), g, |_,_,_| Ok(())),
        geometric_: |x, a, g| distributions::sample_(x, distributions::Distribution::Geometric(a), g, |_,_,_| Ok(())),
        cauchy_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::Cauchy(a, b), g, |_,_,_| Ok(())),
        log_normal_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::LogNormal(a, b), g, |_,_,_| Ok(())),
        poisson: |x, g| distributions::poisson(x, g, |_, _| Ok(())),
        binomial: |c, p, g| distributions::binomial(c, p, g, true, |_, _| Ok(())),
        _standard_gamma: |x, g| distributions::standard_gamma(x, g, true, |_, _| Ok(())),
        _standard_gamma_grad: |x, out| distributions::standard_gamma_grad(x, out, true, |_| Ok(())),
        _sample_dirichlet: |x, g| distributions::sample_dirichlet(x, g, true, |_, _, _| Ok(())),
        _dirichlet_grad: |x, a, t| distributions::dirichlet_grad(x, a, t, |_| Ok(())),
        rrelu_with_noise: |x, n, lo, hi, tr, g| activation::rrelu_with_noise(x, n, lo, hi, tr, g, true, |_, _, _, _, _, _| Ok(())),
        rrelu_with_noise_: |x, n, lo, hi, tr, g| activation::rrelu_with_noise_(x, n, lo, hi, tr, g, true, |_, _, _, _, _, _| Ok(())),
        rrelu_with_noise_out: |x, n, lo, hi, tr, g, out| activation::rrelu_with_noise_out(x, n, lo, hi, tr, g, out, true, |_, _, _, _, _, _| Ok(())),
        bernoulli_: |self_, p, generator| random::bernoulli_(self_, p, generator, |_, _| Ok(())),
        bernoulli__float: |self_, p, generator| {
            random::bernoulli__float(self_, p, generator, |_, _, _| Ok(()))
        },
        bernoulli_out: random::bernoulli_out,
        multinomial: random::multinomial,
        multinomial_out: |self_, num_samples, replacement, generator, out| {
            random::multinomial_out(
                self_,
                num_samples,
                replacement,
                generator,
                out,
                |_, _, _, _, _| Ok(()),
            )
        },
        normal: random::normal_tensor_float,
        normal_: |self_, mean, std, generator| {
            random::normal_(self_, mean, std, generator, |_, _, _, _| Ok(()))
        },
        normal_float_tensor: random::normal_float_tensor,
        normal_float_tensor_out: random::normal_float_tensor_out,
        normal_tensor_float_out: random::normal_tensor_float_out,
        normal_tensor_tensor: random::normal_tensor_tensor,
        normal_tensor_tensor_out: random::normal_tensor_tensor_out,
        random_: |self_, _| Ok(self_.shallow_clone()),
        random__from: |self_, _, _, _| Ok(self_.shallow_clone()),
        random__to: |self_, _, _| Ok(self_.shallow_clone()),
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(n, generator, out, |_, _| Ok(()))
        },
        uniform_: |self_, from, to, generator| {
            random::uniform_(self_, from, to, generator, |_, _, _, _| Ok(()))
        },
    }
}
