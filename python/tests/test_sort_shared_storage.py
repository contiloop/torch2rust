# SPDX-License-Identifier: BSD-3-Clause
"""Aliased GPU sort must consume the original keys before changing any view."""

import itertools

import pytest
import torch
import torch2rust

from compare import MODULES, both_have_mps


@pytest.mark.parametrize("device,dtype", [("mps", "float32"), ("cuda", "float32"), ("cuda", "float64")])
def test_shared_storage_sort(device, dtype):
    if device == "mps" and not both_have_mps():
        pytest.skip("requires Metal in both packages")
    if device == "cuda" and not all(m.cuda.is_available() for m in MODULES):
        pytest.skip("requires CUDA in both packages")

    def storage(m):
        data = [((n * 37 + 11) % 17 - 8) / 4 for n in range(60)]
        return m.tensor(data, dtype=getattr(m, dtype), device=device)

    shape = (3, 4)
    for descending, offset, strides in itertools.product((True, False), (0, 1, 20), ((4, 1), (8, 2), (4, 0))):
        original = storage(torch)
        # Never pass overlapping buffers to the reference kernel.
        keys = original.as_strided(shape, strides, offset).clone()
        values, order = torch.sort(keys, dim=-1, stable=True, descending=descending)
        values, order = values.cpu().tolist(), order.cpu().tolist()
        for destination in ((1, 1), (3, 3), (6, 1)):
            backing = storage(torch2rust)
            source = backing.as_strided(shape, strides, offset)
            view = backing.as_strided(shape, destination, 0)
            indices = torch2rust.empty(shape, device=device, dtype=torch2rust.int64)
            result, permutation = torch2rust.sort(
                source, dim=-1, stable=True, descending=descending, out=(view, indices)
            )
            assert result is view and permutation is indices
            assert indices.cpu().tolist() == order
            # Only colliding locations can have multiple valid writers. Each
            # must hold one whole sorted element, and every gap stays intact.
            writers = {}
            for i, row in enumerate(values):
                for j, value in enumerate(row):
                    slot = i * destination[0] + j * destination[1]
                    writers.setdefault(slot, []).append(value)
            for i, (before, after) in enumerate(zip(original.cpu().tolist(), backing.cpu().tolist(), strict=True)):
                assert after in writers.get(i, [before]), (descending, offset, strides, destination, i)
