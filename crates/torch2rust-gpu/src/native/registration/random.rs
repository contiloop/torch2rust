// SPDX-License-Identifier: BSD-3-Clause

#[path = "../Distributions.rs"]
mod distribution_kernels;

kernel_family! { random
    GpuKernels {
        multinomial: distributions::multinomial,
        multinomial_out: |x,n,replace,g,out| {
            distributions::multinomial_out(x,n,replace,g,out,|x,n,replace,g,out| {
                distributions::multinomial_gpu(x,n,replace,g,out,distribution_kernels::multinomial_kernel)
            })
        },
        native_dropout: torch2rust_aten::native::dropout::native_dropout,
        native_dropout_backward: torch2rust_aten::native::dropout::native_dropout_backward,
        exponential_: |x, a, g| distributions::sample_(x, distributions::Distribution::Exponential(a), g, distribution_kernels::sample_kernel),
        geometric_: |x, a, g| distributions::sample_(x, distributions::Distribution::Geometric(a), g, distribution_kernels::sample_kernel),
        cauchy_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::Cauchy(a, b), g, distribution_kernels::sample_kernel),
        log_normal_: |x, a, b, g| distributions::sample_(x, distributions::Distribution::LogNormal(a, b), g, distribution_kernels::sample_kernel),
        poisson: |x, g| distributions::poisson(x, g, distribution_kernels::poisson_kernel),
        binomial: |c, p, g| distributions::binomial(c, p, g, true, distribution_kernels::binomial_kernel),
        _standard_gamma: |x, g| distributions::standard_gamma(x, g, true, distribution_kernels::standard_gamma_kernel),
        _standard_gamma_grad: |x, out| distributions::standard_gamma_grad(x, out, true, distribution_kernels::standard_gamma_grad_kernel),
        _sample_dirichlet: |x, g| distributions::sample_dirichlet(x, g, true, distribution_kernels::sample_dirichlet_kernel),
        _dirichlet_grad: |x, a, t| distributions::dirichlet_grad(x, a, t, distribution_kernels::dirichlet_grad_kernel),
        rrelu_with_noise: |x, n, lo, hi, tr, g| torch2rust_aten::native::activation::rrelu_with_noise(x, n, lo, hi, tr, g, true, distribution_kernels::rrelu_with_noise_kernel),
        rrelu_with_noise_: |x, n, lo, hi, tr, g| torch2rust_aten::native::activation::rrelu_with_noise_(x, n, lo, hi, tr, g, true, distribution_kernels::rrelu_with_noise_kernel),
        rrelu_with_noise_out: |x, n, lo, hi, tr, g, out| torch2rust_aten::native::activation::rrelu_with_noise_out(x, n, lo, hi, tr, g, out, true, distribution_kernels::rrelu_with_noise_kernel),
        _fused_dropout: distribution_kernels::fused_dropout_kernel,
        _fill_mem_eff_dropout_mask_: distribution_kernels::fill_mem_eff_dropout_mask_kernel,
        _philox_key_split: distribution_kernels::philox_key_split_kernel,
        _philox_key_fold_in: distribution_kernels::philox_key_fold_in_kernel,
        _philox_uniform_: distribution_kernels::philox_uniform_kernel,
        _philox_normal_: distribution_kernels::philox_normal_kernel,
        bernoulli_out: distributions::bernoulli_out,
        normal: distributions::normal_tensor_float,
        normal_float_tensor: distributions::normal_float_tensor,
        normal_float_tensor_out: distributions::normal_float_tensor_out,
        normal_tensor_float_out: distributions::normal_tensor_float_out,
        normal_tensor_tensor: distributions::normal_tensor_tensor,
        normal_tensor_tensor_out: distributions::normal_tensor_tensor_out,
        bernoulli_: |self_, p, generator| {
            distributions::bernoulli_(self_, p, generator, |iter, generator| {
                distribution_kernels::bernoulli_tensor_kernel(iter, generator)
            })
        },
        bernoulli__float: |self_, p, generator| {
            distributions::bernoulli__float(self_, p, generator, |iter, p, generator| {
                distribution_kernels::bernoulli_kernel(iter, p, generator)
            })
        },
        normal_: |self_, mean, std, generator| {
            distributions::normal_(self_, mean, std, generator, distribution_kernels::normal_kernel)
        },
        random_: |self_, generator| {
            distributions::random_(self_, generator, |iter, range, generator| {
                distribution_kernels::random_kernel(iter, range, generator)
            })
        },
        random__from: |self_, from, to, generator| {
            distributions::random__from(self_, from, to, generator, |iter, range, generator| {
                distribution_kernels::random_kernel(iter, range, generator)
            })
        },
        random__to: |self_, to, generator| {
            distributions::random__to(self_, to, generator, |iter, range, generator| {
                distribution_kernels::random_kernel(iter, range, generator)
            })
        },
        randperm_generator_out: |n, generator, out| {
            tensor_factories::randperm_generator_out(
                n,
                generator,
                out,
                distribution_kernels::randperm_kernel,
            )
        },
        uniform_: |self_, from, to, generator| {
            distributions::uniform_(self_, from, to, generator, |iter, from, to, generator| {
                distribution_kernels::uniform_kernel(iter, from, to, generator)
            })
        },
    }
}
