# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import T, V, call


def more():
    for size, indices, values in [([4], [V([0, 2])], [2]), ([3, 2], [V([0, 2])], [2]), ([3, 2], [None, V([1, 0])], [3, 2])]:
        for accumulate in [False, True]:
            options = {"values": T(values, "float64"), "accumulate": accumulate}
            yield call("_index_put_impl_", self=T(size, "float64"), indices=indices, **options)
