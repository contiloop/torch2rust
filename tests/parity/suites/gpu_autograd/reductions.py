# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import call, dtype


def only_here(a):
    for p in [1, 2, 3]:
        yield call("norm.ScalarOpt_dtype", self=a, p=p, dtype=dtype("float32"))
        yield call("norm.ScalarOpt_dim_dtype", self=a, p=p, dim=[0], keepdim=p == 2, dtype=dtype("float32"))
