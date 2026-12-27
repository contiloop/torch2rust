# SPDX-License-Identifier: BSD-3-Clause
"""CTC alignment and gradients, with invalid indices confined to torch2rust."""

import pytest
import torch


def run_ctc(m, case, reduction, zero, dtype, device, module):
    values = [[[(t * 3 + b * 2 + c * 5) % 7 / 4 for c in range(4)]
               for b in range(2)] for t in range(5)]
    x = m.tensor(values, dtype=getattr(m, dtype), device=device).log_softmax(-1)
    labels = [[1, 1, 2], [2, 1, 0]]
    lengths, sizes = [5, 3], [3, 2]
    blank = 0
    if case == "sentinel":
        assert m is not torch
        labels[1][-1] = 999
    elif case == "packed":
        labels = [1, 1, 2, 2, 1]
        blank = 3
    elif case == "impossible":
        lengths = [3, 4]
    elif case == "empty_targets":
        labels, sizes = [], [0, 0]
    elif case == "zero_time":
        lengths, sizes = [0, 0], [0, 1]
    elif case == "single":
        x, labels, lengths, sizes = x[:, 0].contiguous(), [2, 1], 4, 2
    x = x.detach().requires_grad_()
    target = m.tensor(labels, dtype=m.int32, device=device)
    if case != "packed":
        lengths = m.tensor(lengths, dtype=m.int64, device=device)
        sizes = m.tensor(sizes, dtype=m.int32, device=device)
    opts = dict(blank=blank, reduction=reduction, zero_infinity=zero)
    if module:
        layer = m.nn.CTCLoss(**opts)
        loss = layer(x, target, lengths, sizes)
        state = repr(layer), tuple(layer.state_dict())
    else:
        loss = m.nn.functional.ctc_loss(x, target, lengths, sizes, **opts)
        state = ()
    grad = m.ones_like(loss) * 0.75
    loss.backward(grad)
    return loss, x.grad, state


CASES = ["padded", "packed", "impossible", "empty_targets", "zero_time", "single"]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("dtype,device", [("float32", "cpu"), ("float64", "cpu"), ("float32", "mps")])
@pytest.mark.parametrize("reduction", ["none", "mean", "sum"])
def test_ctc(case, dtype, device, reduction):
    import torch2rust
    from opinfo import check_values
    if device == "mps" and not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    for zero in (False, True):
        for module in (False, True):
            # The PyTorch reference uses its native CPU CTC implementation.
            expected = run_ctc(torch, case, reduction, zero, dtype, "cpu", module)
            if device != "cpu":
                from torch.utils._pytree import tree_map_only
                expected = tree_map_only(torch.Tensor, lambda t: t.to(device), expected)
            check_values(expected, run_ctc(torch2rust, case, reduction, zero, dtype, device, module))


# PyTorch 2.12.1 LossCTC.cpp uses get_target_prime directly as an unchecked
# class index. Never pass malformed labels or lengths to that reference.
@pytest.mark.parametrize("case", [
    "negative", "large", "overflow", "short", "bad_batch", "blank", "negative_length",
    "excess_time", "empty", "floating_length", "floating_target", "boolean", "packed_size",
])
def test_invalid_ctc(case):
    import torch2rust as m
    x = m.ones(3, 1, 3)
    labels, time, size = [[1]], [3], [1]
    if case == "negative":
        labels = [[-1]]
    elif case == "large":
        labels = [[3]]
    elif case == "overflow":
        size = [2**63 - 1]
    elif case == "short":
        size = [2]
    elif case == "bad_batch":
        time = [3, 3]
    elif case == "negative_length":
        size = [-1]
    elif case == "excess_time":
        time = [4]
    elif case == "empty":
        x = m.empty(0, 1, 3)
    elif case == "floating_length":
        time = [2.5]
    elif case == "floating_target":
        labels = [[1.0]]
    elif case == "boolean":
        time = [True]
    elif case == "packed_size":
        labels = [1, 2]
    with pytest.raises(RuntimeError):
        m.nn.CTCLoss(blank=3 if case == "blank" else 0)(
            x, m.tensor(labels), m.tensor(time), m.tensor(size))


def test_ctc_ignores_unused_padding():
    """Only torch2rust receives the out-of-range padding sentinel."""
    import torch2rust as m
    from opinfo import check_values
    expected = run_ctc(torch, "padded", "none", False, "float32", "cpu", True)
    actual = run_ctc(m, "sentinel", "none", False, "float32", "cpu", True)
    check_values(expected, actual)
