# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import call


def only_here(a):
    for p, train in [(0.0, True), (1.0, True), (0.5, False)]:
        yield call("dropout", input=a, p=p, train=train)
        yield call("dropout_", self=a, p=p, train=train)
