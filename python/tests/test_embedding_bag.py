# SPDX-License-Identifier: BSD-3-Clause
"""Dense EmbeddingBag, including the gradients of per-sample weights."""

import pytest
import torch


def exercise(m, mode, device, fixed, scale, weighted):
    dtype = m.float64 if device == "cpu" else m.float32

    def data(values):
        return m.tensor(values, dtype=dtype, device=device)

    w = data([[1., 0.], [2., 3.], [2., -1.], [-4., 5.]])
    opts = dict(mode=mode, scale_grad_by_freq=scale, include_last_offset=True, padding_idx=0)
    layer = m.nn.EmbeddingBag.from_pretrained(w, freeze=False, **opts)
    index = m.tensor([1, 1, 0, 2, 3, 2], device=device)
    offsets = m.tensor([0, 2, 2, 3, 6], device=device)
    if fixed:
        index, offsets = index.reshape(2, 3), None
    samples = data([1., 2., 3., 0., -1., 0.5]).reshape(index.shape).requires_grad_() if weighted else None
    out = layer(index, offsets, per_sample_weights=samples)
    other = m.nn.functional.embedding_bag(index, layer.weight, offsets, per_sample_weights=samples, **opts)
    out.backward(m.ones_like(out))
    return out, other, layer.weight.grad, None if samples is None else samples.grad, repr(layer), tuple(layer.state_dict())


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("fixed", [True, False])
@pytest.mark.parametrize("mode,scale,weighted", [
    ("sum", False, False), ("sum", False, True), ("sum", True, False),
    ("mean", True, False), ("mean", False, False), ("max", False, False),
])
def test_embedding_bag(device, fixed, mode, scale, weighted):
    import torch2rust
    from opinfo import check_values
    if device == "mps" and not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")
    args = mode, device, fixed, scale, weighted
    check_values(exercise(torch, *args), exercise(torch2rust, *args))


def settings(m):
    w = m.tensor([[3., 4.], [1., 2.], [-3., 1.]])
    bag = m.nn.EmbeddingBag.from_pretrained(w, max_norm=1.5, padding_idx=-1)
    bag.mode = "sum"
    result = bag(m.tensor([[0, 2], [1, 1]]))
    return result, w, bag.weight.requires_grad, bag.padding_idx, repr(bag)


def test_embedding_bag_settings():
    import torch2rust
    from opinfo import check_values
    check_values(settings(torch), settings(torch2rust))


@pytest.mark.parametrize("case", ["missing_offsets", "two_dimensional", "mode", "weight_shape", "weighted_mean", "scale_max"])
def test_embedding_bag_errors(case):
    import torch2rust

    def run(m):
        x = m.tensor([[1, 2]])
        opts = {
            "missing_offsets": {},
            "two_dimensional": dict(offsets=m.tensor([0])),
            "mode": dict(mode="bad"),
            "weight_shape": dict(mode="sum", per_sample_weights=m.ones(2)),
            "weighted_mean": dict(per_sample_weights=m.ones(1, 2)),
            "scale_max": dict(mode="max", scale_grad_by_freq=True),
        }
        return m.nn.functional.embedding_bag(x.flatten() if case == "missing_offsets" else x, m.ones(3, 2), **opts[case])

    with pytest.raises((ValueError, NotImplementedError)) as expected:
        run(torch)
    with pytest.raises(type(expected.value)):
        run(torch2rust)


def test_embedding_bag_second_derivative_error_priority():
    import torch2rust
    for m in (torch, torch2rust):
        w = m.ones(4, 3, requires_grad=True)
        samples = m.ones(6, requires_grad=True)
        y = m.nn.functional.embedding_bag(
            m.tensor([1, 1, 0, 2, 3, 2]), w, m.tensor([0, 2, 2, 3, 6]),
            mode="sum", per_sample_weights=samples, include_last_offset=True, padding_idx=0)
        first = m.autograd.grad(y.sum(), (w, samples), create_graph=True)
        with pytest.raises(RuntimeError, match="_embedding_bag_per_sample_weights_backward") as error:
            m.autograd.grad(first, (w, samples), [m.ones_like(g) for g in first])
        assert type(error.value) is RuntimeError


@pytest.mark.parametrize("indices", [[1, 1, 0], [], [[-1, 0]]])
@pytest.mark.parametrize("p", [1., 2., 3.])
def test_embedding_renorm_cpu(indices, p):
    import torch2rust
    from opinfo import check_values

    def run(m):
        w = m.tensor([[3., 4.], [2., 3.], [5., 12.]], dtype=m.float64)
        version = w._version
        out = m.embedding_renorm_(w, m.tensor(indices, dtype=m.int32), 1.5, p)
        return w, out is w, w._version - version

    check_values(run(torch), run(torch2rust))
