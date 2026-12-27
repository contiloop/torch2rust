# SPDX-License-Identifier: BSD-3-Clause
"""Seeded draws, generator ownership and the public random APIs."""

import math

import numpy as np
import pytest
import torch
import torch2rust
from compare import same, to_torch


@pytest.mark.parametrize("scramble,seed", [(False, None), (True, 42), (True, None)])
def test_sobol_stream(scramble, seed):
    def run(m):
        engine = m.quasirandom.SobolEngine(7, scramble=scramble, seed=seed)
        first = engine.draw_base2(3, dtype=m.float64)
        out = m.empty(0)
        assert engine.fast_forward(3).draw(5, out=out) is out
        with pytest.raises(ValueError):
            engine.draw_base2(1)
        return repr(engine), first, out, engine.reset().draw(16), m.rand(3)

    same(run, works=True, tolerance=(0, 0))


@pytest.mark.parametrize("dimension", [0, 21202])
def test_sobol_limits(dimension):
    same(lambda m: m.quasirandom.SobolEngine(dimension))


@pytest.mark.parametrize(
    "name",
    [
        "uniform",
        "normal",
        "constant",
        "eye",
        "dirac",
        "xavier_uniform",
        "xavier_normal",
        "kaiming_uniform",
        "kaiming_normal",
        "sparse",
    ],
)
def test_init_alias(name):
    def run(m):
        x = m.empty((4, 3, 3) if name == "dirac" else (4, 3), requires_grad=True)
        args = (0.25,) if name in ("constant", "sparse") else ()
        with pytest.warns(FutureWarning) as warning:
            assert getattr(m.nn.init, name)(x, *args) is x
        return str(warning[0].message), x, m.rand(4)

    same(run, works=True)


@pytest.mark.parametrize(
    "replacement,count", [(False, 1), (False, 3), (True, 1), (True, 25)]
)
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_multinomial_stream(replacement, count, dtype):
    def run(m):
        g = m.Generator().manual_seed(312)
        weights = m.tensor([[0, 2, 1, 3], [4, 1, 2, 0]], dtype=getattr(m, dtype))
        return m.multinomial(weights, count, replacement, generator=g), m.rand(
            8, generator=g
        )

    same(run, works=True)


@pytest.mark.parametrize(
    "name,rank",
    [
        ("dropout1d", 2),
        ("dropout2d", 4),
        ("dropout3d", 4),
        ("alpha_dropout", 3),
        ("feature_alpha_dropout", 3),
        ("rrelu", 3),
    ],
)
@pytest.mark.parametrize("inplace", [False, True])
def test_training_and_evaluation(name, rank, inplace):
    def run(m):
        op = getattr(m.nn.functional, name)
        x = m.randn((3,) * rank, requires_grad=True)
        source = x * 1.0
        y = op(source, training=True, inplace=inplace)
        y.sum().backward()
        return y is source, y, x.grad, op(x, training=False), m.rand(5)

    same(run, works=True)


@pytest.mark.parametrize("enabled", [False, True])
def test_fork_exception(enabled):
    def run(m):
        with (
            pytest.raises(LookupError),
            m.random.fork_rng(devices=iter([]), enabled=enabled),
        ):
            m.rand(7)
            with m.random.fork_rng():
                m.randn(3)
            raise LookupError
        return m.rand(9)

    same(run, works=True)


def test_mps_fork(m):
    if not m.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    m.manual_seed(34)
    cpu = m.get_rng_state()
    gpu = m.mps.get_rng_state()
    with (
        pytest.raises(LookupError),
        m.random.fork_rng(device_type="mps", devices=iter([0])),
    ):
        a, b = m.rand(7), m.rand(7, device="mps")
        raise LookupError
    assert m.equal(cpu, m.get_rng_state())
    assert m.equal(gpu, m.mps.get_rng_state())
    assert m.equal(a, m.rand(7))
    assert m.equal(b, m.rand(7, device="mps"))


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("dtype", ["uint8", "float32"])
def test_bad_state(device, dtype):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS is unavailable")

    def run(m):
        rng = m if device == "cpu" else m.mps
        before = rng.get_rng_state()
        try:
            rng.set_rng_state(m.zeros(3, dtype=getattr(m, dtype)))
        finally:
            assert m.equal(before, rng.get_rng_state())

    same(run)


class RandomDataset:
    def __init__(self, module):
        self.module = module

    def __len__(self):
        return 8

    def __getitem__(self, index):
        generator = self.module.random.thread_safe_generator()
        return generator is None, self.module.rand(3, generator=generator)


@pytest.mark.parametrize("workers", [0, 2])
def test_worker_generator(workers):
    def run(m):
        assert m.random.thread_safe_generator() is None
        opts = {"multiprocessing_context": "fork"} if workers else {}
        loader = m.utils.data.DataLoader(
            RandomDataset(m), batch_size=2, num_workers=workers, **opts
        )
        return list(loader), m.rand(4)

    same(run, works=True)


@pytest.mark.parametrize(
    "name,params",
    [
        ("poisson", (4.0,)),
        ("poisson", (25.0,)),
        ("binomial", (8.0, 0.3)),
        ("binomial", (50.0, 0.7)),
        ("_standard_gamma", (0.5,)),
        ("_standard_gamma", (3.5,)),
        ("_sample_dirichlet", (1.0, 2.0, 5.0)),
    ],
)
def test_mps_distribution(name, params):
    if not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    n = 32768

    def draw(m, device):
        m.manual_seed(1234)
        if name == "_sample_dirichlet":
            args = [m.tensor(params, device=device).expand(n, -1)]
        else:
            args = [m.full((n,), p, device=device) for p in params]
        return to_torch(getattr(m, name)(*args)).numpy().reshape(n, -1)

    reference = draw(torch, "mps" if name == "_standard_gamma" else "cpu")
    sample = draw(torch2rust, "mps")
    np.testing.assert_array_equal(sample, draw(torch2rust, "mps"))
    assert np.isfinite(sample).all()
    # Two independent empirical CDFs. By DKW and a union bound the probability
    # of exceeding twice the single-sample bound is at most 1e-7 per marginal.
    bound = 2 * math.sqrt(math.log(4e7) / (2 * n))
    for a, b in zip(reference.T, sample.T, strict=True):
        points = np.union1d(a, b)
        delta = np.searchsorted(np.sort(a), points, side="right") - np.searchsorted(
            np.sort(b), points, side="right"
        )
        assert np.abs(delta).max() / n <= bound


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_sample_gradients(device):
    if device == "mps" and not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    m = torch2rust
    m.manual_seed(142)
    concentration = m.tensor(
        [[0.5, 2.0, 3.0], [10.0, 3.0, 1.5]], device=device, requires_grad=True
    )
    weight = m.tensor([[0.3, 1.0, -2.0], [1.0, -0.5, 0.7]], device=device)
    gamma = m._standard_gamma(concentration)
    gamma.backward(weight)
    alpha = to_torch(concentration)
    expected = torch._standard_gamma_grad(alpha, to_torch(gamma)) * to_torch(weight)
    options = {"atol": 1e-4, "rtol": 1e-4} if device == "mps" else {}
    torch.testing.assert_close(to_torch(concentration.grad), expected, **options)

    # Compare the implicit gradient at the actual sample, since GPU streams differ.
    alpha_device = concentration.detach()
    sample = m._sample_dirichlet(alpha_device)
    total = alpha_device.sum(-1, True).expand_as(alpha_device)
    grad = m._dirichlet_grad(sample, alpha_device, total)
    actual = grad * (weight - (sample * weight).sum(-1, True))
    expected = torch.distributions.dirichlet._Dirichlet_backward(
        to_torch(sample), alpha, to_torch(weight)
    )
    torch.testing.assert_close(to_torch(actual), expected, **options)


@pytest.mark.parametrize(
    "name",
    [
        "dropout1d",
        "dropout2d",
        "dropout3d",
        "alpha_dropout",
        "feature_alpha_dropout",
        "rrelu",
    ],
)
def test_dropout_derivatives(name):
    def run(m):
        op = getattr(m.nn.functional, name)
        rank = {"dropout1d": 3, "dropout2d": 4, "dropout3d": 5}.get(name, 3)
        x = m.randn((2,) * rank, requires_grad=True)
        direction = m.randn_like(x)
        fw = m.autograd.forward_ad
        with fw.dual_level():
            dual = fw.make_dual(x, direction)
            result = fw.unpack_dual(op(dual, training=True))
            tangent = result.tangent
            (reverse,) = m.autograd.grad(tangent.sum(), x, allow_unused=True)
        out = op(x, training=True)
        (first,) = m.autograd.grad((out * out).sum(), x, create_graph=True)
        (second,) = m.autograd.grad(first.sum(), x)
        return tangent, reverse, first, second

    same(run, works=True)


@pytest.mark.parametrize("name", ["dirac_", "trunc_normal_"])
def test_init_zero_divisor(name):
    def run(m):
        x = m.empty(2, 3, 4)
        if name == "dirac_":
            return m.nn.init.dirac_(x, groups=0)
        return m.nn.init.trunc_normal_(x, std=0)

    same(run)


def test_fused_dropout_gradients():
    if not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    m = torch2rust
    m.manual_seed(149)
    x = m.randn((16, 32), device="mps", requires_grad=True)
    keep = 0.625
    y, mask = m._fused_dropout(x, keep)
    (first,) = m.autograd.grad(y.square().sum(), x, create_graph=True)
    (second,) = m.autograd.grad(first.sum(), x)
    # The fused operation is GPU-only. Replay the same mask in PyTorch's CPU graph.
    source = to_torch(x).requires_grad_()
    out = source * to_torch(mask) / keep
    (expected,) = torch.autograd.grad(out.square().sum(), source, create_graph=True)
    (derivative,) = torch.autograd.grad(expected.sum(), source)
    for actual, reference in [(y, out), (first, expected), (second, derivative)]:
        torch.testing.assert_close(to_torch(actual), reference, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("inplace", [False, True])
def test_mps_rrelu_gradients(inplace):
    if not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    m = torch2rust
    m.manual_seed(42)
    x = m.tensor([-4.0, -2.0, -1.0, 0.5, 1.0, 2.0], device="mps", requires_grad=True)
    y = m.nn.functional.rrelu(x.clone(), 0.1, 0.3, training=True, inplace=inplace)
    noise = y.detach() / x.detach()
    (first,) = m.autograd.grad(y.square().sum(), x, create_graph=True)
    (second,) = m.autograd.grad(first.sum(), x)
    source = to_torch(x).requires_grad_()
    out = source * to_torch(noise)
    (expected,) = torch.autograd.grad(out.square().sum(), source, create_graph=True)
    (derivative,) = torch.autograd.grad(expected.sum(), source)
    for actual, reference in [(y, out), (first, expected), (second, derivative)]:
        torch.testing.assert_close(to_torch(actual), reference, atol=1e-4, rtol=1e-4)


def test_gamma_second_derivative():
    def run(m):
        x = m.ones(4, requires_grad=True)
        y = m._standard_gamma(x)
        (first,) = m.autograd.grad(y.sum(), x, create_graph=True)
        with pytest.raises(NotImplementedError):
            first.sum().backward()

    same(run, works=True)


@pytest.mark.parametrize(
    "name,rank",
    [
        ("dropout1d", 3),
        ("dropout2d", 4),
        ("dropout3d", 5),
        ("alpha_dropout", 3),
        ("feature_alpha_dropout", 3),
    ],
)
def test_mps_dropout_mask(name, rank):
    if not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    shape = (32, 64) + (2,) * (rank - 2)

    def run(m, device):
        m.manual_seed(43)
        x = m.ones(shape, device=device, requires_grad=True)
        y = getattr(m.nn.functional, name)(x, p=0.25, training=True)
        y.sum().backward()
        return to_torch(y), to_torch(x.grad)

    expected, derivative = run(torch, "cpu")
    y, grad = run(torch2rust, "mps")
    again, second = run(torch2rust, "mps")
    assert torch.equal(y, again) and torch.equal(grad, second)
    if name != "alpha_dropout":
        mask = y.flatten(2)
        assert torch.equal(mask, mask[:, :, :1].expand_as(mask))
    # Both output levels and their corresponding gradients must match PyTorch.
    for actual, reference in [(y, expected), (grad, derivative)]:
        torch.testing.assert_close(
            actual.unique(), reference.unique(), atol=1e-4, rtol=1e-4
        )
    assert torch.equal(y == y.max(), grad == grad.max())
    # Compare independent keep fractions using the two-sample Hoeffding bound.
    count = y.numel() if name == "alpha_dropout" else shape[0] * shape[1]
    delta = (y == y.max()).float().mean() - (expected == expected.max()).float().mean()
    assert abs(delta.item()) <= math.sqrt(math.log(2e7) / count)


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 7])
def test_rrelu_training_outputs(monkeypatch, seed):
    import random

    from suites import aten_ops
    from suites.aten.random import dropout_variants

    calls = [c for c in dropout_variants() if c["op"] == "rrelu_with_noise"]
    assert len(calls) == 6
    for c in calls:
        args = c["args"]
        assert args["noise"] == aten_ops.T(args["self"]["size"])

    # variants probes the functional calls. Check every out before dispatching any.
    monkeypatch.setattr(aten_ops, "R", random.Random(seed))
    outputs = [c for c in aten_ops.variants(calls) if c["op"] == "rrelu_with_noise.out"]
    # Evaluation makes the same draws without correcting any shapes.
    state = aten_ops.R.getstate()
    aten_ops.R.seed(seed)
    evaluation = [dict(c, args=dict(c["args"], training=False)) for c in calls]
    baseline = [c for c in aten_ops.variants(evaluation) if c["op"] == "rrelu_with_noise.out"]
    assert aten_ops.R.getstate() == state
    assert len(outputs) == len(baseline) == len(calls)
    for actual, original in zip(outputs, baseline):
        out = original["args"]["out"]
        assert actual["args"]["out"]["dtype"] == out["dtype"]
        if not actual["args"]["training"] or out["size"] == actual["args"]["self"]["size"]:
            assert actual["args"]["out"] == out
    training = [c for c in outputs if c["args"]["training"]]
    assert [c["args"]["self"]["size"] for c in training] == [[2, 3], [0], []]
    for c in training:
        args = c["args"]
        assert args["out"]["size"] == args["self"]["size"]
    for c in training:
        args = c["args"]
        result = aten_ops.run_call(c)
        if args["out"]["dtype"] == args["self"]["dtype"]:
            assert "results" in result
        else:
            assert result["error"] == "RuntimeError"
