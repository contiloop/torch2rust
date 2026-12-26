# SPDX-License-Identifier: BSD-3-Clause
"""Compare the Python slots as well as the generated operators on each device."""

import operator
import platform

import pytest
import torch

import torch2rust


DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable"))]
INTEGERS = ["uint8", "int8", "int16", "int32", "int64"]
FLOATS = ["float16", "bfloat16", "float32", "float64"]


def compare(run):
    try:
        expected = run(torch)
    except (RuntimeError, TypeError) as error:
        with pytest.raises(type(error)):
            run(torch2rust)
        return
    actual = run(torch2rust)
    assert actual.dtype == getattr(torch2rust, str(expected.dtype).split(".")[-1])
    assert actual.device.type == expected.device.type
    values = torch.tensor(actual.cpu().tolist(), dtype=expected.dtype)
    torch.testing.assert_close(values, expected.cpu(), equal_nan=True)
    if expected.is_floating_point():
        zeros = expected.cpu() == 0
        assert torch.equal(values[zeros].signbit(), expected.cpu()[zeros].signbit())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", INTEGERS + FLOATS)
def test_signed_division(dtype, device):
    if device == "mps" and dtype == "float64":
        pytest.skip("MPS rejects float64")
    if dtype in FLOATS:
        values = [-0.0, 0.0, -5.25, 5.25, -4.0, 4.0, float("inf"), -float("inf"), float("nan")]
    else:
        info = torch.iinfo(getattr(torch, dtype))
        values = [info.min, info.max, 0, 1, 2, 7]
        if dtype != "uint8":
            values.extend([-1, -2, -7])

    def tensor(m):
        return m.tensor(values, dtype=getattr(m, dtype), device=device)

    for divisor in ([2, 0] if dtype == "uint8" else [-2, 2, 0]) + ([float("inf")] if dtype in FLOATS else []):
        for op in (operator.floordiv, operator.mod, operator.ifloordiv, operator.imod):
            def run(m):
                a = tensor(m)
                result = op(a, divisor)
                if op in (operator.ifloordiv, operator.imod):
                    assert result is a
                return result
            compare(run)
        compare(lambda m: m.fmod(tensor(m), divisor))
        for mode in ("trunc", "floor", None):
            compare(lambda m: m.divide(tensor(m), divisor, rounding_mode=mode))
    # On x86 PyTorch's native signed division can trap on MIN / -1.
    if dtype != "uint8" and platform.machine() == "arm64":
        compare(lambda m: tensor(m) // -1)
        compare(lambda m: tensor(m) % -1)
    for op in (operator.floordiv, operator.mod, operator.sub):
        compare(lambda m: op(3, tensor(m)))
    for name in ("frac", "trunc", "fix"):
        compare(lambda m: getattr(m, name)(tensor(m)))
    compare(lambda m: divmod(tensor(m), 2))


def test_cpu_zero_divisors():
    types = INTEGERS + FLOATS + ["uint16", "uint32", "uint64", "bool"]
    for left in types:
        for right in types:
            for op in ("floor_divide", "remainder", "fmod"):
                def run(m):
                    a = m.tensor([1], dtype=getattr(m, left))
                    b = m.tensor([0], dtype=getattr(m, right))
                    return getattr(m, op)(a, b)
                compare(run)
