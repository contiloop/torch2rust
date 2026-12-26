// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { random
    ShapeFunctions {
    }
    CompositeImplicitAutogradKernels {
        dropout: dropout::dropout,
        dropout_: dropout::dropout_,
        rand_generator_out: tensor_factories::rand_generator_out,
        randn_generator_out: tensor_factories::randn_generator_out,
        randn_out: tensor_factories::randn_out,
    }
    CompositeExplicitAutogradKernels {
        bernoulli: distributions::bernoulli,
        bernoulli_p: distributions::bernoulli_p,
        normal_float_float: tensor_factories::normal_float_float,
        normal_float_float_out: tensor_factories::normal_float_float_out,
        rand: tensor_factories::rand,
        rand_generator: tensor_factories::rand_generator,
        rand_like: tensor_factories::rand_like,
        rand_like_generator: tensor_factories::rand_like_generator,
        rand_out: tensor_factories::rand_out,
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
