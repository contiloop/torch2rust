# SPDX-License-Identifier: BSD-3-Clause
"""Run with pytest -s to see the separate rounding and order effects for each gradient."""

from fractions import Fraction
from itertools import product
from math import floor, prod

import pytest
import torch
from suites import aten_ops, autograd_ops
from suites.aten import convolution as aten
from suites.gpu import convolution as gpu


def taps(n, m, i, align, cubic, rounded):
    # Evaluate the same map with rational coordinates or a float32 scale and coordinate.
    scale = Fraction(n - 1, max(m - 1, 1)) if align else Fraction(n, m)
    half = 0 if align else Fraction(1, 2)
    if rounded:
        scale = Fraction(torch.tensor(float(scale), dtype=torch.float32).item())
    x = (i + half) * scale - half
    if rounded:
        x = Fraction(torch.tensor(float(x), dtype=torch.float32).item())
    if not cubic:
        x = max(x, 0)
    left = floor(x)
    for k in range(left - 1, left + 3) if cubic else range(left, left + 2):
        d = abs(x - k)
        if not cubic:
            w = 1 - d
        elif d <= 1:
            w = ((5 * d - 9) * d * d + 4) / 4
        else:
            w = -3 * (d - 1) * (d - 2) ** 2 / 4
        yield min(n - 1, max(k, 0)), w


def contributions(args, rounded):
    shape = args["input_size"][2:]
    size = args["output_size"]
    lines = [[] for _ in range(prod(shape))]
    for source, point in enumerate(product(*map(range, size))):
        axes = [taps(n, m, i, args["align_corners"], len(shape) == 2, rounded)
                for n, m, i in zip(shape, size, point, strict=True)]
        for term in product(*axes):
            dest = 0
            for n, (k, _) in zip(shape, term, strict=True):
                dest = dest * n + k
            # Keep duplicate border contributions separate, as in UpSample.metal.
            lines[dest].append((source, prod(w for _, w in term)))
    return lines


def sum_exact(planes, lines):
    return torch.tensor([
        [float(sum(Fraction(plane[i]) * w for i, w in line)) for line in lines]
        for plane in planes.tolist()
    ], dtype=torch.float64)


def rounding_stages(planes, lines):
    # These controlled experiments isolate each operation. They do not
    # assume a particular hardware scheduling order or compiler contraction.
    width = max(map(len, lines))
    padded = [line + [(0, 0)] * (width - len(line)) for line in lines]
    indices = torch.tensor([[i for i, _ in line] for line in padded])
    weights = torch.tensor([[float(w) for _, w in line] for line in padded], dtype=torch.float32)
    terms = planes[:, indices].double() * weights.double()
    yield terms.sum(-1)
    yield terms.float().double().sum(-1)
    reduced = terms.float().to(planes.dtype)
    yield reduced.double().sum(-1)
    for order in (reduced, reduced.flip(-1)):
        total = torch.zeros_like(order[:, :, 0])
        for row in order.unbind(-1):
            total += row
        yield total.double()


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
@pytest.mark.parametrize("family", [aten, gpu])
def test_interpolation_precision(family):
    assert torch.__version__.split("+")[0] == "2.12.1"
    checked = 0
    for index, call in enumerate(family.upsamplings()):
        if call["op"] not in ("upsample_bicubic2d_backward", "upsample_trilinear3d_backward"):
            continue
        args = call["args"]
        spec = args["grad_output"]
        if spec["dtype"] not in ("float16", "bfloat16"):
            continue
        op = getattr(torch.ops.aten, call["op"]).default
        grad = aten_ops.make(spec, "mps")
        assert list(grad.stride()) == spec["stride"] and grad.storage_offset() == spec["offset"]
        planes = grad.cpu().flatten(2).flatten(0, 1)
        exact = sum_exact(planes, contributions(args, False))
        double = op(**(args | {"grad_output": grad.cpu().double()}))
        torch.testing.assert_close(double.reshape_as(exact), exact, rtol=1e-12, atol=1e-12)
        lines = contributions(args, True)
        stages = [exact, sum_exact(planes, lines), *rounding_stages(planes, lines)]
        names = ["coordinate", "weight", "product", "cast", "add", "reverse"]
        changed = {name: int((a.to(grad.dtype) != b.to(grad.dtype)).sum())
                   for name, a, b in zip(names, stages[:-1], stages[1:], strict=True)}
        # Float32 on the same device keeps the original gradient values
        # and geometry, without the reduced casts at each atomic addition.
        wide = op(**(args | {"grad_output": grad.float()})).cpu().reshape_as(exact)
        changed["wide"] = int((wide.to(grad.dtype) != exact.to(grad.dtype)).sum())
        assert ((wide.double() - exact).abs() <= 1e-4 * exact.abs().clamp_min(1)).all()
        results = [op(**(args | {"grad_output": grad})).cpu() for _ in range(8)]
        assert all(t.dtype == grad.dtype and list(t.shape) == args["input_size"] for t in results)
        changed["repeat"] = int((torch.stack(results) != results[0]).any(0).sum())
        print(family.__name__, index, spec["dtype"], call["op"], exact.numel(), changed)
        checked += 1
    assert checked > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("family", [aten, gpu])
def test_cuda_interpolation_repeats(family):
    """Measure CUDA atomic order independently of Rust and the parity verdict."""
    assert torch.__version__.split("+")[0] == "2.12.1"
    checked = set()
    for index, call in enumerate(family.upsamplings()):
        name, args = call["op"], call["args"]
        if not name.endswith("_backward") or not any(
            mode in name for mode in ("linear1d", "bilinear2d", "bicubic2d", "trilinear3d")
        ):
            continue
        spec = args["grad_output"]
        if spec["dtype"] not in ("float16", "bfloat16"):
            continue
        grad = aten_ops.make(spec, "cuda")
        assert list(grad.stride()) == spec["stride"] and grad.storage_offset() == spec["offset"]
        op = getattr(torch.ops.aten, name)
        kwargs = args | {"grad_output": grad}
        results = [op.default(**kwargs) for _ in range(8)]
        # The autograd suite uses a different gradient pattern at the root.
        root = autograd_ops.weight(grad, 19)
        weighted = torch.stack([op.default(**(args | {"grad_output": root})) for _ in range(8)])
        assert weighted.isfinite().all()
        weighted_varied = (weighted != weighted[0]).any(0).sum().item()
        if name == "upsample_trilinear3d_backward":
            # Exercise the same preallocated and resized gradient paths separately.
            strided = grad.new_empty(args["input_size"]).transpose(2, 4).contiguous().transpose(2, 4)
            for out in (grad.new_empty(0), strided):
                stride = out.stride() if out.numel() else None
                assert op.grad_input(**kwargs, grad_input=out) is out
                if stride is not None:
                    assert out.stride() == stride
                results.append(out)
        assert all(t.dtype == grad.dtype and list(t.shape) == args["input_size"] for t in results)
        values = torch.stack(results)
        assert values.isfinite().all()
        varied = (values[:8] != values[0]).any(0).sum().item()
        variants = (values[8:] != values[0]).any(0).sum().item()
        print(family.__name__, index, name, spec["dtype"], args["align_corners"],
              "repeat", varied, "weighted", weighted_varied, "grad_input", variants)
        checked.add(name)
    assert {"upsample_bicubic2d_backward", "upsample_trilinear3d_backward"} <= checked
