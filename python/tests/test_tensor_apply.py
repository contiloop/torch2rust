# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

import torch2rust


@pytest.mark.parametrize("count", [0, 1, 2])
@pytest.mark.parametrize("view", ["plain", "transpose", "expanded", "empty", "scalar", "complex", "negative"])
def test_apply(count, view):
    def run(m):
        x = m.tensor([[1.0, 2.0], [3.0, 4.0]])
        if view == "transpose":
            x = x.t()
        elif view == "expanded":
            x = x[:, :1].expand(2, 3)
        elif view == "empty":
            x = x[:0]
        elif view == "scalar":
            x = x[0, 0]
        elif view == "complex":
            x = m.tensor([1 + 2j]).conj()
        elif view == "negative":
            x = x._neg_view()
        args = [m.tensor(2, dtype=x.dtype) for _ in range(count)]
        seen = []

        def update(*values):
            seen.append(values)
            return sum(values) + 1

        result = getattr(x, ["apply_", "map_", "map2_"][count])(*args, update)
        return result is x, x.tolist(), x._version, seen

    assert run(torch2rust) == run(torch)


def test_apply_stops_after_callback_error():
    def run(m):
        a = m.tensor([1, 2, 3])

        def update(value):
            if value == 2:
                raise LookupError(value)
            return value + a[2].item()

        with pytest.raises(LookupError):
            a.apply_(update)
        return a.tolist(), a._version

    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("count", [0, 1, 2])
def test_apply_requires_grad(count):
    for m in [torch, torch2rust]:
        x = m.tensor([1.0], requires_grad=True)
        with pytest.raises(RuntimeError):
            getattr(x, ["apply_", "map_", "map2_"][count])(*([x] * count), lambda *values: 0)
