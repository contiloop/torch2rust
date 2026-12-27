# SPDX-License-Identifier: BSD-3-Clause
"""Public ATen normalization entry points and running statistics."""

import pytest


def run(m, op, dtype, train, device="cpu"):
    opts = dict(dtype=getattr(m, dtype), device=device)
    x = (m.arange(48, **opts).reshape(2, 3, 8) / 16).transpose(0, 2).requires_grad_()
    mean, var = m.zeros(3, **opts), m.ones(3, **opts)
    if op == "stats":
        return m.batch_norm_update_stats(x.detach(), mean, var, 0.25), mean, var
    if op == "instance":
        w = m.ones(3, **opts).requires_grad_()
        b = m.zeros(3, **opts).requires_grad_()
        y = m.instance_norm(x, w, b, mean, var, train, 0.25, 1e-5, False)
        args = x, w, b
    else:
        w = m.ones((3, 2), **opts).requires_grad_()
        y = m.rms_norm(x, [3, 2], w, 1e-5 if train else None)
        args = x, w
    first = m.autograd.grad(y.square().sum(), args, create_graph=True)
    return y, mean, var, first, m.autograd.grad(first[0].sum(), x)


@pytest.mark.parametrize("op", ["stats", "instance", "rms"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("train", [True, False])
def test_public(op, dtype, train):
    from compare import same
    same(lambda m: run(m, op, dtype, train), works=True)


@pytest.mark.parametrize("shape", [[], [3], [2, 2, 2]])
def test_rms_errors(shape):
    from compare import same
    same(lambda m: m.rms_norm(m.ones(2, 2), shape))


def cuda_batch(m, mask):
    x = (m.arange(48, device="cuda", dtype=m.float32) / 16).reshape(2, 3, 8)
    g = x.square()
    w = m.ones(3, device="cuda")
    mean, inv = m.batch_norm_stats(x, 1e-5)
    y = m.batch_norm_elemt(x, w, None, mean, inv, 1e-5)
    sums = m.batch_norm_backward_reduce(g, x, mean, inv, w, *mask)
    dx = None
    if mask[0]:
        counts = m.tensor([16], device="cuda", dtype=m.int32)
        dx = m.batch_norm_backward_elemt(g, x, mean, inv, w, sums[0], sums[1], counts)
    means = m.stack([mean, mean + 1])
    invs = m.stack([inv, inv])
    rm, rv = m.zeros_like(w), m.ones_like(w)
    equal = m.batch_norm_gather_stats(x, means, invs, rm, rv, 0.1, 1e-5, 16)
    counts = m.tensor([16., 8.], device="cuda")
    mixed = m.batch_norm_gather_stats_with_counts(x, means, invs, rm, rv, 0.1, 1e-5, counts)
    return mean, inv, y, sums, dx, equal, mixed, rm, rv


def cuda_group(m, length):
    # The first shape is the short row that differed on NVIDIA. Both kernels
    # normalize using the mean and inverse deviation after storage in bfloat16.
    x = ((m.arange(8 * length, device="cuda") * 37 + 11) % 1025 - 512) / 256
    x = x.to(m.bfloat16).reshape(2, 4, length)
    return m.native_group_norm(x, None, None, 2, 4, length, 2, 1e-5)


@pytest.mark.parametrize("case", [
    lambda m: cuda_batch(m, (True, True, True)),
    lambda m: cuda_batch(m, (True, False, False)),
    lambda m: cuda_batch(m, (False, True, True)),
    lambda m: cuda_group(m, 5),
    lambda m: cuda_group(m, 300),
])
def test_cuda(case):
    from compare import MODULES, same
    if not all(m.cuda.is_available() for m in MODULES):
        pytest.skip("CUDA unavailable")
    same(case, works=True)
