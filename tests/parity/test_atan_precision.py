# SPDX-License-Identifier: BSD-3-Clause
"""Check the two nearest float32 values around atan(1) with rational arithmetic."""
from fractions import Fraction

import pytest
import torch
from suites import aten_ops


def atan_bounds(q):
    # Alternating series for atan(1/q). Consecutive partial sums enclose it.
    lower = sum(Fraction((-1) ** k, (2 * k + 1) * q ** (2 * k + 1)) for k in range(8))
    return lower, lower + Fraction(1, 17 * q**17)


@pytest.mark.parametrize("dtype", ["bool", "int64"])
def test_atan_of_one_rounds_to_the_closest_float32(dtype):
    x = dict(aten_ops.T([2, 3], dtype), offset=1, stride=[7, 2])
    example = aten_ops.call("atan.out", "cpu", self=x, out=aten_ops.T([2, 3], "float64"))
    original = aten_ops.run_as_it_is(example, "cpu")["results"][0]
    checked = aten_ops.run_on(example, "cpu")["results"][0]
    source = aten_ops.make(x, "cpu").double().flatten()
    assert (source.abs() == 1).any()
    # Machin's identity gives pi/4 = 4 atan(1/5) - atan(1/239).
    a, b = atan_bounds(5)
    c, d = atan_bounds(239)
    lo, hi = 4 * a - d, 4 * b - c
    nearest = torch.atan(torch.ones((), dtype=torch.float64)).float()
    below = torch.nextafter(nearest, torch.zeros_like(nearest))
    assert Fraction(below.item()) < lo < hi < Fraction(nearest.item())
    assert Fraction(nearest.item()) - lo < lo - Fraction(below.item())
    assert checked == original | {"values": checked["values"]}
    for value, raw, actual in zip(source.tolist(), original["values"], checked["values"], strict=True):
        if abs(value) == 1:
            assert actual == value * nearest.item()
        else:
            assert actual == raw
