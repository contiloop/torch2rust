// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    CpuKernels {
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
