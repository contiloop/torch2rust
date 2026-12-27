# SPDX-License-Identifier: BSD-3-Clause
"""Audit captured CUDA scans without changing the operator comparison.

Run with a directory containing cumsum-float16.json and cumsum-bfloat16.json,
each a complete one-dimensional array returned by PyTorch CUDA.
"""

import argparse
import json
from pathlib import Path

import torch
from suites import aten_ops
from suites.gpu import reductions


def scan_input(dtype, device):
    case, = (c for c in reductions.prefix_scans()
             if c["op"] == "cumsum" and c["args"]["self"]["size"] == [1_000_000]
             and c["args"]["self"]["dtype"] == dtype)
    return aten_ops.make(case["args"]["self"], device)


def exact_units(x):
    # Start with the stored input. Generating in double would change bfloat16.
    units = (x.double() * 256).long()
    assert torch.equal(units.double() / 256, x.double())
    assert units.abs().max().item() * x.numel() < 2**63
    prefixes = torch.cumsum(units, 0)
    # scan_pairs combines adjacent intervals. Their sums are differences of
    # prefixes, including zero, so they all fit a float32 significand exactly.
    assert 2 * prefixes.abs().max().item() < 2**24
    return prefixes


def rounded_units(prefixes, dtype):
    # Integers in units of 2^-8. Dropping low bits never reaches the subnormal
    # range. Round to nearest, breaking an exact midpoint toward the even value.
    bits = {torch.float16: 11, torch.bfloat16: 8}[dtype]
    magnitude = prefixes.abs()
    shifts = torch.zeros_like(prefixes)
    for bit in range(bits, magnitude.max().item().bit_length()):
        shifts += magnitude >= 1 << bit
    step = 1 << shifts
    high = magnitude >> shifts
    twice_rest = 2 * (magnitude - high * step)
    up = (twice_rest > step) | ((twice_rest == step) & (high % 2 == 1))
    return prefixes.sign() * (high + up.long()) * step


def audit(x, raw, actual=None):
    assert raw.shape == x.shape and raw.dtype == x.dtype
    exact = exact_units(x)
    rounded = rounded_units(exact, x.dtype)
    if actual is not None:
        assert actual.shape == x.shape and actual.dtype == x.dtype
        assert torch.equal(actual.double() * 256, rounded.double())
    original = raw.double() * 256
    assert torch.isfinite(original).all() and torch.equal(original, original.long().double())
    original = original.long()
    raw_error = (original - exact).abs()
    rounded_error = (rounded - exact).abs()
    assert (rounded_error <= raw_error).all()
    different = original != rounded
    better = rounded_error < raw_error
    tied = different & ~better
    # Do not count an alternative rounding at an exact midpoint as better.
    assert torch.equal((original + rounded)[tied], 2 * exact[tied])
    restarts = torch.where(raw[1:] != raw[:-1] + x[1:])[0] + 1
    return dict(elements=x.numel(), strictly_better=better.sum().item(),
                prefix_restarts=restarts.numel(), outside_30_element_boundary=(restarts % 30 != 0).sum().item(),
                equal_error_different_value=tied.sum().item(), identical=(~different).sum().item(),
                max_original_error=raw_error.max().item() / 256,
                max_rounded_error=rounded_error.max().item() / 256,
                exact_last=exact[-1].item() / 256, raw_last=raw[-1].item())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    opts = parser.parse_args()
    for name in ("float16", "bfloat16"):
        source = scan_input(name, "cpu")
        values = json.loads((opts.folder / f"cumsum-{name}.json").read_text())
        captured = torch.tensor(values, dtype=torch.float64)
        raw = captured.to(source.dtype)
        assert torch.equal(raw.double(), captured)
        print(name, audit(source, raw))
