// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    CpuKernels {
        native_dropout: torch2rust_aten::native::dropout::native_dropout,
        native_dropout_backward: torch2rust_aten::native::dropout::native_dropout_backward,
        exponential_: |x, a, g| distributions::sample_(x, distributions::Distribution::Exponential(a), g, random::sample_kernel),
        geometric_: |x, a, g| distributions::sample_(x, distributions::Distribution::Geometric(a), g, random::sample_kernel),
        cauchy_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::Cauchy(a, b), g, random::sample_kernel),
        log_normal_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::LogNormal(a, b), g, random::sample_kernel),
        poisson: |x, g| distributions::poisson(x, g, random::poisson_kernel),
        binomial: |c, p, g| distributions::binomial(c, p, g, false, random::binomial_kernel),
        _standard_gamma: |x, g| distributions::standard_gamma(x, g, false, random::standard_gamma_kernel),
        _standard_gamma_grad: |x, out| distributions::standard_gamma_grad(x, out, false, random::standard_gamma_grad_kernel),
        _sample_dirichlet: |x, g| {
            let double = Some(torch2rust_c10::ScalarType::Double);
            distributions::sample_dirichlet(x, g, false, double, random::standard_gamma_kernel, random::dirichlet_ratio_kernel)
        },
        _dirichlet_grad: |x, a, t| distributions::dirichlet_grad(x, a, t, random::dirichlet_grad_kernel),
        rrelu_with_noise: |x, n, lo, hi, t, g| RRELU.functional(x, n, lo, hi, t, g),
        rrelu_with_noise_: |x, n, lo, hi, t, g| RRELU.out(x, n, lo, hi, t, g, x),
        rrelu_with_noise_out: |x, n, lo, hi, t, g, out| RRELU.out(x, n, lo, hi, t, g, out),
        // Random numbers.
        random_: |a, generator| distributions::random_(a, generator, random::random_kernel),
        random__from: |a, from, to, generator| {
            distributions::random__from(a, from, to, generator, random::random_kernel)
        },
        random__to: |a, to, generator| {
            distributions::random__to(a, to, generator, random::random_kernel)
        },
        uniform_: |a, from, to, generator| {
            distributions::uniform_(a, from, to, generator, random::uniform_kernel)
        },
        normal_: |a, mean, std, generator| {
            distributions::normal_(a, mean, std, generator, random::normal_kernel)
        },
        normal: distributions::normal_tensor_float,
        normal_tensor_float_out: distributions::normal_tensor_float_out,
        normal_float_tensor: distributions::normal_float_tensor,
        normal_float_tensor_out: distributions::normal_float_tensor_out,
        normal_tensor_tensor: distributions::normal_tensor_tensor,
        normal_tensor_tensor_out: distributions::normal_tensor_tensor_out,
        bernoulli_: |a, p, generator| {
            distributions::bernoulli_(a, p, generator, random::bernoulli_tensor_kernel)
        },
        bernoulli__float: |a, p, generator| {
            distributions::bernoulli__float(a, p, generator, random::bernoulli_scalar_kernel)
        },
        bernoulli_out: distributions::bernoulli_out,
        multinomial: distributions::multinomial,
        multinomial_out: |a, samples, replacement, generator, out| {
            let kernel = multinomial_kernel;
            distributions::multinomial_out(a, samples, replacement, generator, out, kernel)
        },
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(n, generator, out, random::randperm_kernel)
        },

    }
}

const RRELU: activation::RreluKernel =
    activation::RreluKernel { allow_half: false, train: random::rrelu_train_kernel };
