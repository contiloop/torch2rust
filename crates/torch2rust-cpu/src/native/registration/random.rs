// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    CpuKernels {
        native_dropout: torch2rust_aten::native::dropout::native_dropout,
        native_dropout_backward: torch2rust_aten::native::dropout::native_dropout_backward,
        exponential_: |x, a, g| distributions::sample_(x, distributions::Distribution::Exponential(a), g, random::sample_kernel),
        geometric_: |x, a, g| distributions::sample_(x, distributions::Distribution::Geometric(a), g, random::sample_kernel),
        cauchy_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::Cauchy(a, b), g, random::sample_kernel),
        log_normal_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::LogNormal(a, b), g, random::sample_kernel),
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
