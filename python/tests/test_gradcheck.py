# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch
import torch2rust


@pytest.mark.parametrize("fast", [True, False])
@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_checks(lib, fast):
    x = lib.tensor([0.7, 1.1], dtype=lib.float64, requires_grad=True)
    fn = lambda t: t.sin() * t
    assert lib.autograd.gradcheck(fn, (x,), fast_mode=fast, check_forward_ad=True)
    assert lib.autograd.gradgradcheck(fn, (x,), fast_mode=fast)
    z = lib.tensor([1.2+0.6j, 1.0-0.4j], dtype=lib.complex128, requires_grad=True)
    assert lib.autograd.gradcheck(lambda t: t * t, (z,), fast_mode=fast)
    class Wrong(lib.autograd.Function):
        @staticmethod
        def forward(ctx, t):
            return t.square()

        @staticmethod
        def backward(ctx, grad):
            return grad

    assert not lib.autograd.gradcheck(Wrong.apply, (x,), fast_mode=fast, raise_exception=False)
