# SPDX-License-Identifier: BSD-3-Clause
"""Malformed BCE buffers are descriptions only. Never dispatch them to PyTorch."""

import pytest
from suites import aten_ops, gpu_aten_ops, gpu_cuda
from suites.aten.losses import point_losses
from suites.aten_ops import T, call


@pytest.mark.parametrize("op,key", [
    ("binary_cross_entropy.out", "out"),
    ("binary_cross_entropy_backward.grad_input", "grad_input"),
])
@pytest.mark.parametrize("shape", [[], [0], [1, 3], [3, 2]])
def test_bce_rejects_mismatched_views_before_dispatch(op, key, shape):
    x = T([2, 3])
    example = call(op, "cpu", self=x, target=x, reduction=1, **{key: T(shape)})
    for family in (aten_ops.family, gpu_aten_ops.family, gpu_cuda.case):
        with pytest.raises(ValueError, match="must match input shape"):
            family("unsafe", [example])


def test_bce_variants_allocate_for_the_unreduced_input(monkeypatch):
    originals = [c for c in point_losses() if c["op"].startswith("binary_cross_entropy")]
    draws = []

    def small(size, dtypes):
        draws.append(size)
        return T([0], dtypes[0])

    monkeypatch.setattr(aten_ops, "out_for", small)
    variants = list(aten_ops.variants(originals))
    assert len(draws) == len(variants) == len(originals)
    for variant in variants:
        args = variant["args"]
        key = "grad_input" if "grad_input" in args else "out"
        assert args[key]["size"] == args["self"]["size"]
        aten_ops.check_reference_buffers(variant)
