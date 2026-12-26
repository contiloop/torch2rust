# SPDX-License-Identifier: BSD-3-Clause
import importlib

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoint(reentrant):
    def run(lib):
        checkpoint = importlib.import_module(lib.__name__ + ".utils.checkpoint").checkpoint
        lib.manual_seed(123)
        x = lib.tensor([0.3, 0.1, 0.2], requires_grad=True)
        calls = []
        def f(x):
            calls.append(lib.is_grad_enabled())
            return (x * lib.rand_like(x)).exp()
        y = checkpoint(f, x, use_reentrant=reentrant)
        y.sum().backward()
        return calls, y.tolist(), x.grad.tolist(), lib.rand_like(x).tolist()
    left, right = run(torch2rust), run(torch)
    assert left[0] == right[0]
    for a, b in zip(left[1:], right[1:]):
        assert a == pytest.approx(b, abs=1e-5)


@pytest.mark.parametrize("reentrant", [True, False])
def test_sequential(reentrant):
    def run(lib):
        checkpoint = importlib.import_module(lib.__name__ + ".utils.checkpoint").checkpoint_sequential
        x = lib.tensor([1., 2.], requires_grad=True)
        y = checkpoint([lambda t: t * 2, lambda t: t.square(), lambda t: t + 1], 2, x, use_reentrant=reentrant)
        y.sum().backward()
        return y.tolist(), x.grad.tolist()
    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("reentrant", [True, False])
def test_checkpoint_input_changed(reentrant):
    from torch2rust.utils.checkpoint import checkpoint
    x = torch2rust.tensor([1.0], requires_grad=True)
    y = checkpoint(lambda z: z.square(), x, use_reentrant=reentrant)
    with torch2rust.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        y.sum().backward()
