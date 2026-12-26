# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import T, call, dtype


def more():
    # The scalar norm JVP keeps reduced dimensions. A scalar input avoids a shape error.
    yield call("norm.Scalar", self=T([], "float64"), p=2)
    yield call("norm.ScalarOpt_dtype", self=T([], "float32"), p=2, dtype=dtype("float64"))
