// SPDX-License-Identifier: BSD-3-Clause

tests! {}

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
];
