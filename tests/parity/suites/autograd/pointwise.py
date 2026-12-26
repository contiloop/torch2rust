# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import T, call


def for_pair(a, b, rng):
    yield call("addcdiv_", self=a, tensor1=b, tensor2=T(rng.choice([a["size"], []]), a["dtype"]), value=0.5)
