# SPDX-License-Identifier: BSD-3-Clause
"""Native attention operators and special softmax aliases compared with PyTorch."""

import pytest
from compare import same


@pytest.mark.parametrize("name", ["softmax", "log_softmax"])
def test_special_softmax(name):
    def run(m):
        x = m.arange(12, dtype=m.float32).view(3, 4).requires_grad_()
        y = getattr(m.special, name)(x, -1, dtype=m.float64)
        y.square().sum().backward()
        return y, x.grad

    same(run, works=True)


def test_masked_softmax_backward():
    def run(m):
        x = m.arange(6, dtype=m.float64).view(2, 3).requires_grad_()
        mask = m.tensor([[True, True, True], [False, True, False]])
        y = m._masked_softmax(x, mask, -1, 2)
        y[:, 0].sum().backward()
        return y, x.grad

    same(run, works=True)
