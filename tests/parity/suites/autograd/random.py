# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import T, call


def for_pair(a, _b, _rng):
    yield call("normal_", self=a, mean=0.0, std=1.0)
    yield call("bernoulli_.Tensor", self=a, p=T([], a["dtype"], value=[0.5]))
