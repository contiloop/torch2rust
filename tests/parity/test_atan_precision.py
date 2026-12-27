# SPDX-License-Identifier: BSD-3-Clause
"""Check float32 rounding of promoted integer inputs with rational arithmetic."""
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


@pytest.mark.parametrize("op", ["atan2", "arctan2", "asinh", "arcsinh"])
def test_promoted_uint8_out(op):
    # The stepped input gives [[3, 6, 9], [4, 7, 10]]. The second operand
    # broadcasts [11, 14, 0]. Resizing out must retain PyTorch's metadata.
    spec = dict(aten_ops.T([2, 3], "uint8"), offset=3, stride=[6, 1])
    args = {"self": spec, "out": aten_ops.T([3], "float64")}
    x = aten_ops.make(spec, "cpu").double()
    if op.endswith("2"):
        args["other"] = aten_ops.T([3], "uint8")
        y = aten_ops.make(args["other"], "cpu").double()
        nearest = torch.atan2(x, y).float()
        # Linux atan2f(3, 11) returns the next float above the nearest.
        index = 0
        value = nearest.flatten()[index]
        neighbor = torch.nextafter(value, torch.full_like(value, torch.inf))
        assert aten_ops.closer_atan2(3, 11, value.item(), neighbor.item())
        assert not aten_ops.closer_atan2(3, 11, neighbor.item(), value.item())
    else:
        nearest = torch.asinh(x).float()
        # Linux asinhf(10) returns the next float below the nearest.
        index = -1
        value = nearest.flatten()[index]
        neighbor = torch.nextafter(value, torch.zeros_like(value))
        assert aten_ops.closer_asinh(10, value.item(), neighbor.item())
        assert not aten_ops.closer_asinh(10, neighbor.item(), value.item())
    example = aten_ops.call(op + ".out", "cpu", **args)
    original = aten_ops.run_as_it_is(example, "cpu")["results"][0]
    checked = aten_ops.run_on(example, "cpu")["results"][0]
    assert checked == original | {"values": nearest.flatten().tolist()}

    # Exercise the Linux rounding path even where the local libm agrees.
    values = nearest.flatten().tolist()
    values[index] = neighbor.item()
    aten_ops.check_uint8_rounding(example, values)
    assert values == nearest.flatten().tolist()

    # A discrepancy larger than one step must remain visible.
    farther = torch.nextafter(neighbor, 2 * neighbor - value)
    values[index] = farther.item()
    aten_ops.check_uint8_rounding(example, values)
    assert values[index] == farther.item()
