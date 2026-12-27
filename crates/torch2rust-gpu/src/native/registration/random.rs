// SPDX-License-Identifier: BSD-3-Clause

#[path = "../Distributions.rs"]
mod distribution_kernels;
#[path = "../PhiloxDistribution.rs"]
mod philox;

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
        poisson: |x, g| {
            distributions::check_poisson_rates(x)?;
            distributions::poisson(x, g, distribution_kernels::poisson_kernel)
        },
        binomial: |c, p, g| distributions::binomial(c, p, g, true, distribution_kernels::binomial_kernel),
        _standard_gamma: |x, g| distributions::standard_gamma(x, g, true, distribution_kernels::standard_gamma_kernel),
        _standard_gamma_grad: |x, out| distributions::standard_gamma_grad(x, out, true, distribution_kernels::standard_gamma_grad_kernel),
        _sample_dirichlet: |x, g| {
            let ratio = distribution_kernels::dirichlet_ratio_kernel;
            distributions::sample_dirichlet(x, g, true, None, distribution_kernels::standard_gamma_kernel, ratio)
        },
        _dirichlet_grad: |x, a, t| distributions::dirichlet_grad(x, a, t, distribution_kernels::dirichlet_grad_kernel),
        rrelu_with_noise: |x, n, lo, hi, t, g| RRELU.functional(x, n, lo, hi, t, g),
        rrelu_with_noise_: |x, n, lo, hi, t, g| RRELU.out(x, n, lo, hi, t, g, x),
        rrelu_with_noise_out: |x, n, lo, hi, t, g, out| RRELU.out(x, n, lo, hi, t, g, out),
        _fused_dropout: torch2rust_aten::native::dropout::fused_dropout,
        _fill_mem_eff_dropout_mask_: |x, _, seed, offset| {
            distributions::fill_mem_eff_dropout_mask_(x, seed, offset, philox::mem_eff_dropout_mask_kernel)
        },
        _philox_key_split: |key, n| distributions::philox_key_split(key, n, philox::change_keys_kernel),
        _philox_key_fold_in: |key, data| distributions::philox_key_fold_in(key, data, philox::change_keys_kernel),
        _philox_uniform_: |x, key, low, high| {
            let law = distributions::PhiloxLaw::Uniform;
            distributions::philox_fill_(x, key, law, (low, high), philox::philox_fill_kernel)
        },
        _philox_normal_: |x, key, mean, std| {
            let law = distributions::PhiloxLaw::Normal;
            distributions::philox_fill_(x, key, law, (mean, std), philox::philox_fill_kernel)
        },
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

const RRELU: aten::activation::RreluKernel =
    aten::activation::RreluKernel { allow_half: true, train: aten::activation::rrelu_train };
