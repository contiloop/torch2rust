# SPDX-License-Identifier: BSD-3-Clause
"""Exercise the upstream examples alongside the handwritten operator suites."""

import pytest
import torch
import torch2rust

from opinfo import arguments, check_values, compare_samples, select


@pytest.mark.parametrize("name", ["floor_divide", "remainder", "nn.functional.pad", "stack", "index_select", "neg"])
@pytest.mark.parametrize("device", ["cpu", "mps", "cuda"])
def test_opinfo(name, device):
    if device != "cpu" and not all(getattr(m, device).is_available() for m in (torch, torch2rust)):
        pytest.skip(f"{device} unavailable")
    for op in select([name]):
        values, errors = compare_samples(op, device, "all" if device == "cpu" else "float32")
        assert values > 0
        if name in {"neg", "index_select", "remainder"}:
            assert errors > 0


def test_variants_and_unknown_names():
    variants = select(["nn.functional.interpolate"])
    assert {op.full_name for op in variants} >= {
        "nn.functional.interpolate.nearest", "nn.functional.interpolate.bicubic",
    }
    assert select(["nn.functional.interpolate.bicubic"]) == [
        op for op in variants if op.full_name == "nn.functional.interpolate.bicubic"
    ]
    with pytest.raises(ValueError, match="unknown"):
        select(["neg", "no_such_op"])


def test_copies_preserve_views_and_aliases():
    original = torch.arange(12, dtype=torch.bfloat16)
    view = original[1::2]
    (x, items), kwargs = arguments((original, [view, view]), {"dtype": original.dtype})
    assert kwargs == {"dtype": torch2rust.bfloat16}
    assert items[0] is items[1]
    assert items[0].stride() == view.stride() and items[0].storage_offset() == view.storage_offset()
    items[0].zero_()
    assert x.tolist() != original.tolist()
    view.zero_()
    assert x.tolist() == original.tolist()


def test_wrong_values_fail_even_with_matching_metadata():
    x = torch.arange(7, dtype=torch.float32)
    (copy,), _ = arguments((x,), {})
    check_values(x, copy)
    with pytest.raises(AssertionError, match="not close"):
        check_values(-x, copy)


def test_empty_and_lazy_views():
    x = torch.randn((3, 2), dtype=torch.complex64)
    views = (torch._neg_view(x.conj().t()), x[:0], torch.empty(0))
    copies, _ = arguments(views, {})
    for original, copy in zip(views, copies, strict=True):
        assert original.is_conj() == copy.is_conj() and original.is_neg() == copy.is_neg()
        check_values(original, copy)
