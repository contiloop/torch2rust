# SPDX-License-Identifier: BSD-3-Clause
"""Calls with larger tensors than those of ``aten_ops``, for the kernels of a GPU.

A kernel for a GPU divides its work among groups of threads, and has other ways for long and short
lines, for neighbouring and scattered elements, and for matrices that its blocks fit or do not. The
sizes here lie on both sides of these limits. See ``gpu_aten_ops`` for what counts as right.
"""

import random

from suites import aten_ops, gpu_aten_ops, gpu_cuda, operators

from suites.aten_ops import V, call, dtype, strides_of

# Depends on tests/parity/suites/gpu

R = random.Random(12)

SIZES = [1, 31, 32, 33, 1023, 1024, 1025, 4097, 33_000]
LAYOUTS = ["contiguous", "transposed", "stepped"]


def T(size, dtype="float32", layout="contiguous"):
    """A tensor whose elements repeat after 1025 places."""
    size = list(size)
    stride, offset = strides_of(size), 0
    if layout == "transposed" and len(size) > 1:
        inner = strides_of(size[:-2] + [size[-1], size[-2]])
        stride = inner[:-2] + [inner[-1], inner[-2]]
    elif layout == "stepped":
        inner = strides_of(size[:-1] + [2 * size[-1] + 1])
        stride, offset = inner[:-1] + [2], 1
    return {"size": size, "stride": stride, "offset": offset, "dtype": dtype, "period": 1025}


def indices(size, below, unique=False):
    count = 1
    for length in size:
        count *= length
    values = R.sample(range(below), count) if unique else [R.randrange(below) for _ in range(count)]
    return V(values) | {"size": list(size), "stride": strides_of(size)}


def cases():
    if prepared := gpu_cuda.prepared("gpu_ops"):
        yield prepared
        return
    for make in operators.makers("gpu"):
        calls = list(make())
        for item in calls:
            item.pop("device")
        yield gpu_aten_ops.family(make.__name__, calls)


__all__ = ["aten_ops", "call", "cases", "dtype"]
