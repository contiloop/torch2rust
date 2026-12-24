# SPDX-License-Identifier: BSD-3-Clause
"""Items of datasets, and how random_split divides them."""

import warnings

import torch
from parity import Case
from torch.utils.data import Subset, TensorDataset, random_split

THIRD = 1 / 3
LENGTHS = {
    10: [[3, 7], [10, 0], [2, 3, 5], [1], [1, 0], [1.0], [0.3, 0.7], [0.7, 0.2, 0.1], [THIRD] * 3, [0.1] * 10],
    0: [[0, 0], [0.5, 0.5]],
    # Added up one after the other, the fractions in the second and third line give more than 1.
    997: [
        [0.8, 0.1, 0.1],
        [0.33, 0.56, 0.11],
        [0.34, 0.55, 0.11],
        [0.5, 0.5 - 1e-10],
        [0.999, 0.001],
        [0.05] * 20,
    ],
}


def split(n, lengths, seed, own):
    def run(lengths):
        lengths = lengths.tolist()
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed + 1) if own else torch.default_generator
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            subsets = random_split(range(n), lengths, generator)
        indices = [index for subset in subsets for index in subset]
        numbers = [indices, [len(subset) for subset in subsets]]
        results = [torch.tensor(values, dtype=torch.int64) for values in numbers]
        return [*results, torch.get_rng_state(), generator.get_state()]

    return run


def split_case(n, lengths, seed=0, own=False, fails=False):
    # As a tensor, because fractions can change on their way through JSON.
    dtype = torch.float64 if any(isinstance(length, float) for length in lengths) else torch.int64
    inputs = {"lengths": torch.tensor(lengths, dtype=dtype)}
    args = {"n": n, "seed": seed, "own": own}
    name = f"random_split {lengths} {args}"
    return Case(name, "random_split", split(n, lengths, seed, own), inputs, args, fails=fails)


def cases():
    for n, choices in LENGTHS.items():
        for lengths in choices:
            for seed, own in [(0, False), (42, True)]:
                yield split_case(n, lengths, seed, own)
    for lengths in [[3, 8], [0.5, 0.6], [1.5, -0.5], [0.5, 0.5 + 1e-10], [3.0, 7.0], [3.0, 8.0], [float("nan")]]:
        yield split_case(10, lengths, fails=True)

    x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    y = torch.arange(6)
    inputs = {"x": x, "y": y}
    item = lambda x, y: TensorDataset(x, y)[4]
    yield Case("tensor item", "tensor_item", item, inputs, {"index": 4})
    item = lambda x, y: Subset(TensorDataset(x, y), [5, 0, 5])[2]
    yield Case("subset item", "subset_item", item, inputs, {"indices": [5, 0, 5], "index": 2})

    failures = {
        "tensors of different lengths": lambda: TensorDataset(x, y[:5]),
        "tensor without dimensions": lambda: TensorDataset(torch.tensor(1.0)),
        "index after the end": lambda: TensorDataset(x, y)[6],
        "index after the end of a subset": lambda: Subset(TensorDataset(x, y), [1])[1],
        "subset with an index after the end": lambda: Subset(TensorDataset(x, y), [6])[0],
    }
    for name, run in failures.items():
        yield Case(name, "error", run, fails=True)
