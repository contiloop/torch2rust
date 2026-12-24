# SPDX-License-Identifier: BSD-3-Clause
"""What default_collate makes of a batch. The Rust test builds the same batches under these names."""

import numpy as np
import torch
from parity import Case
from torch.utils.data import default_collate


def leaves(batch):
    """The tensors in a batch from left to right. Text becomes its bytes."""
    if isinstance(batch, torch.Tensor):
        yield batch
    elif isinstance(batch, (str, bytes)):
        data = batch.encode() if isinstance(batch, str) else batch
        yield torch.tensor(list(data), dtype=torch.uint8)
    else:
        for part in batch.values() if isinstance(batch, dict) else batch:
            yield from leaves(part)


def cases():
    x = torch.arange(6, dtype=torch.float32)
    batches = {
        "tensors": [x[:3], x[3:]],
        "tensors with gaps": [x[::2], x[1::2]],
        "tensors without dimensions": [x[1], x[4]],
        "tensors without elements": [x[:0], x[:0]],
        "tensors of different types": [x[:2], torch.tensor([7, 8])],
        "one tensor": [x],
        "f64": [1.5, -2.0],
        "f32": [np.float32(1.5), np.float32(-2.0)],
        "integers": [3, -4, 2**62],
        "bool": [True, False, True],
        "text": ["a", "", "long"],
        "tuples": [(1, 2.0, True), (3, 4.0, False)],
        "arrays": [[1, 2, 3], [4, 5, 6]],
        "arrays without elements": [[], []],
        "maps": [{"a": 1, "b": 5}, {"a": 2, "b": 6}],
        "maps with more keys later": [{"a": 1}, {"a": 2, "b": 6}],
        "nested": [
            {"image": (x[:2], 1), "names": ["p", "q"]},
            {"image": (x[2:4], 2), "names": ["r", "s"]},
        ],
    }
    for name, batch in batches.items():
        yield Case(name, "collate", lambda batch=batch: list(leaves(default_collate(batch))))

    failures = {
        "nothing": [],
        "tensors of different shapes": [x[:2], x[:3]],
        "lists of different lengths": [[1], [1, 2]],
        "a missing key": [{"a": 1}, {"b": 2}],
        "an integer beyond int64": [1, 2**63],
    }
    for name, batch in failures.items():
        yield Case(name, "error", lambda batch=batch: default_collate(batch), fails=True)
