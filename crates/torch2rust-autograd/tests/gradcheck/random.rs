// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const DROPOUT: &[Case] = cases! {
    "native_dropout" [M], |x| Ok(ops::native_dropout::call(&x[0],0.25,Some(false))?.0);
    "native_dropout_backward" [M], |x| {
        let mask=ops::gt_scalar::call(&x[0],scalar(1.013))?;
        ops::native_dropout_backward::call(&x[0],&mask,1.5)
    };
    "rrelu_with_noise_eval" [M], |x| {
        let noise = ops::empty_like::call(&x[0], None, None, None, None, None)?;
        ops::rrelu_with_noise::call(&x[0], &noise, scalar(0.125), scalar(0.3333333333333333), false, None)
    };
    "rrelu_with_noise_inplace" [M], |x| {
        let noise = ops::empty_like::call(&x[0], None, None, None, None, None)?;
        on_copy(&x[0], |input| ops::rrelu_with_noise_::call(input, &noise, scalar(0.125), scalar(0.3), false, None))
    };
    "rrelu_with_noise_backward" [M], |x| {
        let noise = ops::full_like::call(&x[0], scalar(0.2), None, None, None, None, None)?;
        ops::rrelu_with_noise_backward::call(&x[0], &x[0], &noise, scalar(0.125), scalar(0.3333333333333333), true, false)
    };
};

tests! { dropout DROPOUT }

pub(super) const NOT_CHECKED: &[&str] = &[
    // The result is random or a number of its own, and the gradient is zero.
    "BernoulliBackward0",
    "BernoulliBackward1",
    "BernoulliBackward2",
    "NormalBackward0",
    "NormalBackward1",
    "NormalBackward2",
    "NormalBackward3",
    "RandomBackward0",
    "RandomBackward1",
    "RandomBackward2",
    "UniformBackward0",
    "CauchyBackward0",
    "ExponentialBackward0",
    "GeometricBackward0",
    "LogNormalBackward0",
    "PoissonBackward0",
    // Implicit gradients depend on the sample. test_sample_gradients compares them at that sample.
    "StandardGammaBackward0",
    // PyTorch rejects the second derivative. See test_gamma_second_derivative.
    "StandardGammaGradBackward0",
    // GPU-only. test_fused_dropout_gradients replays the observed mask in a PyTorch graph.
    "FusedDropoutBackward0",
];
