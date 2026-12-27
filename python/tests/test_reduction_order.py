# SPDX-License-Identifier: BSD-3-Clause
"""Reduction outputs whose tuple length or permitted indices depend on the call."""

import itertools

import pytest
import torch
import torch2rust
from compare import both_have_mps


@pytest.mark.parametrize("device", ["cpu", "mps"])
@pytest.mark.parametrize("name", ["unique", "unique_consecutive"])
def test_unique_returns(device, name):
    if device == "mps" and not both_have_mps():
        pytest.skip("MPS is unavailable")
    for dim, inv, counts in itertools.product([None, 0, -1], [False, True], [False, True]):
        def run(m):
            x = m.tensor([[3, 3, 2], [1, 1, 0], [3, 3, 2]], device=device)
            kw = dict(dim=dim, return_inverse=inv, return_counts=counts)
            for result in (getattr(m, name)(x, **kw), getattr(m.functional, name)(x, **kw),
                           getattr(x, name)(**kw)):
                parts = result if isinstance(result, tuple) else (result,)
                yield [(str(t.dtype), t.cpu().tolist()) for t in parts]

        assert list(run(torch2rust)) == list(run(torch))


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_order_special_values(device):
    if device == "mps" and not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    data = [float("nan"), -0.0, 0.0, float("-inf"), 3.0, 3.0, float("inf"), float("nan")]
    x = torch2rust.tensor(data, device=device)
    ref = torch.tensor(data)
    for descending in (False, True):
        expected = ref.argsort(stable=True, descending=descending)
        actual = x.argsort(stable=True, descending=descending)
        assert actual.dtype == torch2rust.int64
        assert actual.cpu().tolist() == expected.tolist()
    for name in ("cummax", "cummin"):
        assert getattr(x, name)(0).indices.cpu().tolist() == getattr(ref, name)(0).indices.tolist()
    for name in ("nansum", "nanmean", "nanmedian"):
        actual = getattr(x, name)().item()
        torch.testing.assert_close(torch.tensor(actual), getattr(ref, name)(), equal_nan=True)


@pytest.mark.parametrize("name", ["unique", "unique_consecutive"])
def test_unique_backward(name):
    def backward(m):
        x = m.tensor([1.0, 1.0, 2.0], requires_grad=True)
        getattr(x, name)().sum().backward()

    with pytest.raises(NotImplementedError) as expected:
        backward(torch)
    with pytest.raises(type(expected.value)) as actual:
        backward(torch2rust)
    assert str(actual.value) == str(expected.value)


def test_special_logsumexp():
    def run(m):
        x = m.tensor([[1000.0, 999.0], [-1000.0, -1001.0]])
        out = m.empty(0)
        assert m.special.logsumexp(x, dim=(1,), keepdim=True, out=out) is out
        return out.tolist()

    torch.testing.assert_close(torch.tensor(run(torch2rust)), torch.tensor(run(torch)))


@pytest.mark.parametrize("name", ["quantile", "nanquantile"])
def test_missing_quantiles(name):
    def run(m):
        x = m.tensor([[float("nan"), 1, 2], [float("nan")] * 3])
        return getattr(m, name)(x, m.tensor([0.0, 0.5, 1.0]), dim=-1).tolist()

    torch.testing.assert_close(torch.tensor(run(torch2rust)), torch.tensor(run(torch)), equal_nan=True)


@pytest.mark.parametrize("name", "median nanmedian mode kthvalue cummax cummin aminmax sort topk".split())
def test_named_results_and_out(name):
    def run(m):
        x = m.tensor([[3., 2., 1.], [5., 8., 4.]])
        kwargs = {"dim": 1}
        if name in ("kthvalue", "topk"):
            kwargs["k"] = 2
        op = getattr(m, name)
        result = op(x, **kwargs)
        out = tuple(m.empty_like(t) for t in result)
        written = op(x, **kwargs, out=out)
        assert all(a is b for a, b in zip(out, written))
        for pair in (result, written):
            assert type(pair) is getattr(m.return_types, type(pair).__name__)
            for field, part in zip(("min", "max") if name == "aminmax" else ("values", "indices"), pair):
                assert getattr(pair, field) is part
            yield type(pair).__name__, [(str(t.dtype), t.tolist()) for t in pair]

    assert list(run(torch2rust)) == list(run(torch))


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_lazy_complex_reductions(device):
    if device == "mps" and not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")

    def run(m, where):
        base = m.tensor([[1+2j, 3-4j], [-5j, 6+7j]], device=where)
        x = m._neg_view(base.conj()).t()
        yield x.is_conj(), x.is_neg()
        for result in (x.sum(dim=(0, 1)), x.mean(dim=1), x.prod(dim=0)):
            yield str(result.dtype), result.cpu().tolist()
        yield x.is_conj(), x.is_neg(), base.cpu().tolist()

    assert list(run(torch2rust, device)) == list(run(torch, "cpu"))


def test_million_element_topk():
    if not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    data = ((torch.arange(1_000_000) * 999_983) % 1_000_000).float()
    x = torch2rust.from_numpy(data.numpy()).to("mps")
    for k in (1, 10, 32):
        expected = data.topk(k)
        actual = x.topk(k)
        assert actual.values.cpu().tolist() == expected.values.tolist()
        assert actual.indices.cpu().tolist() == expected.indices.tolist()


@pytest.mark.parametrize("name", ["histogram", "histogramdd"])
def test_histogram_results(name):
    def run(m):
        x = m.tensor([[1., 2.], [2., 4.]])
        result = getattr(m, name)(x, bins=2)
        assert type(result) is getattr(m.return_types, name)
        if name == "histogram":
            out = tuple(m.empty_like(t) for t in result)
            written = m.histogram(x, bins=2, out=out)
            assert type(written) is m.return_types.histogram_out
            assert written.hist is out[0] and written.bin_edges is out[1]
            assert written.hist.tolist() == result.hist.tolist()
            assert written.bin_edges.tolist() == result.bin_edges.tolist()
        edges = result.bin_edges
        return result.hist.tolist(), type(edges).__name__, [t.tolist() for t in edges]

    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("largest", [True, False])
def test_topk_block_ties_and_offset(largest):
    if not torch2rust.backends.mps.is_available():
        pytest.skip("MPS is unavailable")
    row = [1., float("nan"), 3., 3., -0., 0., -1., 2.] * 75
    data = [row, row[::-1]]

    def view(m, device):
        return m._neg_view(m.tensor(data, device=device)[:, 3:598])

    ref = view(torch, "cpu")
    actual = view(torch2rust, "mps").topk(32, dim=1, largest=largest)
    expected = ref.topk(32, dim=1, largest=largest)
    torch.testing.assert_close(torch.tensor(actual.values.cpu().tolist()), expected.values, equal_nan=True)
    # The block kernel uses the original index to break ties, including NaNs.
    order = ref.argsort(dim=1, descending=largest, stable=True)
    assert actual.indices.cpu().tolist() == order[:, :32].tolist()


@pytest.mark.parametrize("threads", [1, 2, 3, 8])
def test_threaded_reductions(threads):
    data = ((torch.arange(131072) % 257) - 128).float().reshape(64, 32, 64)
    original = torch2rust.get_num_threads()
    try:
        torch2rust.set_num_threads(threads)
        x = torch2rust.from_numpy(data.numpy())
        for name in ("sum", "mean", "amax", "amin"):
            actual = getattr(x, name)(dim=(0, 2))
            expected = getattr(data, name)(dim=(0, 2))
            assert str(actual.dtype) == str(expected.dtype)
            assert actual.tolist() == expected.tolist()
        assert x.flatten().argsort(stable=True).tolist() == data.flatten().argsort(stable=True).tolist()
    finally:
        torch2rust.set_num_threads(original)


@pytest.mark.parametrize("name", ["logcumsumexp", "_logcumsumexp"])
@pytest.mark.parametrize("case", ["partial", "expanded", "inplace", "resize", "integer", "empty", "scalar", "invalid_dim"])
def test_log_scan_output(name, case):
    def run(m):
        dtype = m.int64 if case in ("integer", "empty", "scalar", "invalid_dim") else m.float32
        x = m.arange(5, dtype=dtype)
        out = m.empty(0, dtype=dtype)
        if case == "partial":
            x, out = x[:-1], x[1:]
        elif case == "expanded":
            x = out = x[:1].expand(1, 2)
        elif case == "inplace":
            out = x
        elif case == "empty":
            x = x[:0].reshape(0, 1)
        elif case == "scalar":
            x = x[0]
        try:
            getattr(m, name)(x, int(case == "invalid_dim"), out=out)
        except (RuntimeError, IndexError) as error:
            return type(error), tuple(out.shape), None
        return None, tuple(out.shape), out.tolist()

    expected, actual = run(torch), run(torch2rust)
    assert actual[:2] == expected[:2]
    if expected[2] is not None:
        torch.testing.assert_close(torch.tensor(actual[2]), torch.tensor(expected[2]))


@pytest.mark.parametrize("case", ["keys", "indices", "both", "outer", "column", "dense", "separate"])
def test_sort_broadcast_outputs(case):
    def run(m):
        x = m.tensor([[2.], [1.]]).expand(2, 3)
        if case == "outer":
            x = m.tensor([[2., 1., 3.]]).expand(2, 3)
        if case == "column":
            x = x.t()
        values = m.empty(2, 3) if case in ("indices", "dense") else x
        if case == "separate":
            values = m.empty(2, 1).expand(2, 3)
        if case in ("indices", "both"):
            indices = m.empty(2, 1, dtype=m.int64).expand(2, 3)
        else:
            indices = m.empty_like(x, dtype=m.int64)
        try:
            m.sort(x, dim=0 if case == "column" else -1, stable=True, out=(values, indices))
        except RuntimeError as error:
            return type(error)
        return values.tolist(), indices.tolist()

    assert run(torch2rust) == run(torch)


def test_unique_dim_native_binding():
    def run(m):
        assert not hasattr(m, "unique_dim")
        x = m.tensor([[2], [1], [2]])
        native = m._C._VariableFunctions.unique_dim(x, 0, True, True, True)
        public = m.unique(x, dim=0, return_inverse=True, return_counts=True)
        result = [t.tolist() for t in native]
        assert result == [t.tolist() for t in public]
        return result

    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("length", [3, 4, 5, 6, 7, 8, 17, 31, 63, 64])
@pytest.mark.parametrize("largest", [False, True])
def test_topk_expanded_gradient(length, largest):
    # The leaf has a zero stride. Its gradient still has a separate entry for
    # each selected place. Use the local PyTorch build's tie order.
    def run(m):
        x = m.arange(24, dtype=m.float64).reshape(2, 3, 4, 1)
        x = x.expand(2, 3, 4, length).detach().requires_grad_()
        values, indices = x.topk(1, dim=3, largest=largest)
        values.sum().backward()
        return values.tolist(), indices.tolist(), x.grad.tolist()

    assert run(torch2rust) == run(torch)
