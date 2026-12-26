# SPDX-License-Identifier: BSD-3-Clause
"""Device copies of logical values, including views of interleaved storage."""

import pytest
import torch
import torch2rust


@pytest.mark.parametrize("device", ["mps", "cuda"])
@pytest.mark.parametrize("dtype", ["complex32", "complex64", "complex128"])
@pytest.mark.parametrize("conj,neg", [(False, False), (False, True), (True, False), (True, True)])
def test_view_copy(device, dtype, conj, neg):
    if not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")
    if device == "mps" and dtype == "complex128":
        for m in (torch, torch2rust):
            with pytest.raises(TypeError):
                m.empty(2, dtype=m.complex128, device=device)
        return

    def run(m):
        def view(x):
            x = x.conj() if conj else x
            return m._neg_view(x) if neg else x

        x = m.tensor([[1+2j, 3-4j], [-5j, 6+7j]], dtype=getattr(m, dtype))
        y = x.to(device)
        z = m.empty_like(y)
        view(z).copy_(y)
        # The CPU dispatcher rejects combined complex-half views before transfer.
        if dtype == "complex32" and conj and neg:
            with pytest.raises(RuntimeError, match="neg_conj_cpu"):
                view(x).to(device)
            transferred = view(x.to(device)).clone()
        else:
            transferred = view(x).to(device)
        return (view(y).clone().cpu().tolist(), z.cpu().tolist(),
                view(y).cpu().tolist(), transferred.cpu().tolist(),
                view(y).imag.cpu().tolist(), view(y)[0, 1].item())

    # MPS copy ignores the negative bit, even for the imaginary component of
    # a conjugate. Use explicit PyTorch arithmetic on exactly representable
    # Gaussian integers. Negation and conjugation only flip component signs.
    x = torch.tensor([[1+2j, 3-4j], [-5j, 6+7j]], dtype=getattr(torch, dtype))
    if conj:
        x = x.conj_physical()
    if neg:
        x = -x
    expected = x.tolist()
    assert run(torch2rust) == (expected, expected, expected, expected,
                               x.imag.tolist(), x[0, 1].item())


@pytest.mark.parametrize("dtype", ["complex32", "complex64"])
@pytest.mark.parametrize("op", "abs neg sgn angle exp log log1p sqrt rsqrt reciprocal sin cos tanh sigmoid square add sub mul div eq ne where fill_".split())
def test_mps_pointwise(dtype, op):
    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        x = m.tensor([[1+2j, 3-4j], [-5j, 6+7j]], dtype=getattr(m, dtype), device="mps")
        if op == "where":
            y = m.where(x.real > 0, x, x.t())
        elif op == "fill_":
            y = x.fill_(2-3j)
        elif op in ("add", "sub", "mul", "div", "eq", "ne"):
            y = getattr(m, op)(x, x.t())
        else:
            y = getattr(m, op)(x)
        return y.cpu()

    expected = run(torch)
    actual = run(torch2rust)
    assert str(actual.dtype) == str(expected.dtype)
    rtol, atol = (1e-3, 1e-5) if dtype == "complex32" else (1e-4, 1e-4)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=expected.dtype), expected,
                               rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["complex32", "complex64"])
@pytest.mark.parametrize("op", ["mean", "sum", "prod", "mm", "complex", "polar"])
def test_mps_components(dtype, op):
    if not all(m.mps.is_available() for m in (torch, torch2rust)):
        pytest.skip("MPS unavailable")

    def run(m):
        x = m.tensor([[1+2j, 3-4j], [-5j, 6+7j]], dtype=getattr(m, dtype), device="mps")
        if op in ("mean", "sum", "prod"):
            return getattr(m, op)(x.t(), dim=1).cpu()
        if op == "mm":
            return m.mm(x, x.t()).cpu()
        return getattr(m, op)(x.real, x.imag).cpu()

    expected = run(torch)
    actual = run(torch2rust)
    assert str(actual.dtype) == str(expected.dtype)
    rtol, atol = (1e-3, 1e-5) if dtype == "complex32" else (1e-4, 1e-4)
    torch.testing.assert_close(torch.tensor(actual.tolist(), dtype=expected.dtype), expected,
                               rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", ["complex32", "complex64"])
@pytest.mark.parametrize("op", ["scatter_", "index_put_"])
def test_complex_collision(dtype, op):
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    m = torch2rust
    values = [1+7j, 9-4j]
    source = m.tensor(values * 4096, dtype=getattr(m, dtype), device="mps")
    indices = m.zeros(source.numel(), dtype=m.int64, device="mps")
    out = m.zeros(2, dtype=getattr(m, dtype), device="mps")
    if op == "scatter_":
        out.scatter_(0, indices, source)
    else:
        out.index_put_((indices,), source)
    assert out[0].item() in torch.tensor(values, dtype=getattr(torch, dtype)).tolist()
    assert out[1].item() == torch.zeros(1, dtype=getattr(torch, dtype)).item()


@pytest.mark.parametrize("op", "abs sgn angle exp log sqrt sin cos tanh reciprocal".split())
def test_mps_nonfinite(op):
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")
    inf, nan = float("inf"), float("nan")
    numbers = [complex(a, b) for a, b in [(0, inf), (inf, 0), (-inf, 0), (inf, 1), (nan, 0),
                                           (0, nan), (1, nan), (nan, inf), (inf, nan), (1, inf),
                                           (0, 0), (-1, -0.)]]

    def run(m):
        x = m.tensor(numbers, dtype=m.complex64, device="mps")
        y = getattr(m, op)(x)
        return (m.view_as_real(y) if y.is_complex() else y).cpu()

    expected = run(torch)
    torch.testing.assert_close(torch.tensor(run(torch2rust).tolist()), expected,
                               rtol=1e-4, atol=1e-4, equal_nan=True)


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_mps_optimizer(name):
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")

    def run(m):
        x = m.nn.Parameter(m.tensor([1+2j, 3-4j], dtype=m.complex64, device="mps"))
        options = {"momentum": 0.9} if name == "SGD" else {"amsgrad": True}
        opt = getattr(m.optim, name)([x], lr=0.01, weight_decay=0.02, **options)
        for _ in range(3):
            x.grad = x.detach().clone()
            opt.step()
        return x.detach().cpu()

    expected = run(torch)
    torch.testing.assert_close(torch.tensor(run(torch2rust).tolist()), expected,
                               rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", ["complex32", "complex64"])
@pytest.mark.parametrize("op", ["tril", "triu", "nonzero", "linspace", "index_add", "scatter", "equal",
                               "logical_not", "masked_fill", "lerp", "addcmul", "addcdiv", "norm"])
def test_mps_more_ops(dtype, op):
    if not torch2rust.mps.is_available():
        pytest.skip("MPS unavailable")

    def run(m):
        d = getattr(m, dtype)
        x = m.tensor([[1+2j, 2-3j], [-2j, 0]], device="mps", dtype=d)
        y = x + 2
        index = m.tensor([1, 0], device="mps")
        if op == "equal":
            return m.equal(x, x.clone())
        if op == "masked_fill":
            return x.masked_fill(x.real > 0, 1+2j)
        if op in ("addcmul", "addcdiv"):
            return getattr(m, op)(x, y, y)
        if op == "lerp":
            return m.lerp(x, y, 0.5)
        if op == "index_add":
            return x.index_add(0, index, y, alpha=1+2j)
        if op == "scatter":
            return x.scatter(0, index.view(2, 1).expand(2, 2), y, reduce="multiply")
        if op == "linspace":
            return m.linspace(1, 3, 3, dtype=d, device="mps")
        return getattr(m, op)(x)

    expected = run(torch)
    if op == "scatter":
        # MPS multiplies real and imaginary components separately. The first
        # destination must be (1+2i)(2-2i) = (2+4)+(4-2)i. Every intermediate
        # here is an exactly representable integer. Use PyTorch CPU complex
        # multiplication for each destination, retaining the MPS call above.
        x = torch.tensor([[1+2j, 2-3j], [-2j, 0]], dtype=torch.complex64)
        exact = x * (x + 2).flip(0)
        expected = exact.to(getattr(torch, dtype))
    actual = run(torch2rust)
    if isinstance(expected, bool):
        assert actual == expected
    else:
        rtol, atol = (1e-3, 1e-5) if dtype == "complex32" else (1e-4, 1e-4)
        torch.testing.assert_close(torch.tensor(actual.cpu().tolist(), dtype=expected.dtype),
                                   expected.cpu(), rtol=rtol, atol=atol)
