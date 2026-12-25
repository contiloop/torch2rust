# SPDX-License-Identifier: BSD-3-Clause
"""``x[index]`` and ``x[index] = value``."""

import random

import numpy as np
import pytest
import torch
import torch2rust
from compare import outcome, same

INDICES = [
    lambda m: 0,
    lambda m: -1,
    lambda m: 5,
    lambda m: np.int64(1),
    lambda m: True,
    lambda m: False,
    lambda m: None,
    lambda m: ...,
    lambda m: slice(None),
    lambda m: slice(1, None),
    lambda m: slice(None, -1),
    lambda m: slice(0, 3, 2),
    lambda m: slice(3, 1),
    lambda m: slice(None, None, -1),
    lambda m: slice(None, None, 0),
    lambda m: slice(m.tensor(1), None),
    lambda m: slice("a", None),
    lambda m: slice(1.5, None),
    lambda m: (0, 1),
    lambda m: (0, slice(None), 1),
    lambda m: (..., 0),
    lambda m: (0, ..., 1),
    lambda m: (None, 0),
    lambda m: (slice(None), None, 1),
    lambda m: (0, 1, 2, 3),
    lambda m: (0, 1, 2),
    lambda m: (),
    lambda m: [0, 1],
    lambda m: [1],
    lambda m: [],
    lambda m: [[0, 1], [1, 0]],
    lambda m: ([0, 1], [1, 0]),
    lambda m: (slice(None), [0, 2]),
    lambda m: ([0, 1], slice(None), [0, 1]),
    lambda m: ([0, 1], slice(None), 1),
    lambda m: ([[0], [1]], [0, 1, 2]),
    lambda m: [True, False],
    lambda m: [True, False, True],
    lambda m: (slice(None), [True, False, True]),
    lambda m: m.tensor(1),
    lambda m: m.tensor([1, 0]),
    lambda m: m.tensor([[1, 0]]),
    lambda m: m.tensor([True, False]),
    lambda m: m.tensor([[True, False, True], [False, False, True]]),
    lambda m: m.tensor(True),
    lambda m: m.tensor([1, 0], dtype=m.int32),
    lambda m: m.tensor([1, 0], dtype=m.uint8),
    lambda m: m.tensor([1.0, 0.0]),
    lambda m: m.tensor([7]),
    lambda m: (m.tensor([0, 1]), m.tensor([1, 2])),
    lambda m: (m.tensor([0, 1]), None, m.tensor([1, 2])),
    lambda m: (0, m.tensor([1, 2])),
    lambda m: (m.tensor([0, 1]), m.tensor([0, 1, 2])),
    lambda m: np.array([1, 0]),
    lambda m: np.array([True, False]),
    lambda m: range(2),
    lambda m: [slice(0, 1), 1],
    lambda m: [None, 0],
    lambda m: "a",
    lambda m: 1.0,
    lambda m: {},
    lambda m: m.Size([0, 1]),
]

VALUES = [
    lambda m, part: 7,
    lambda m, part: 2.5,
    lambda m, part: True,
    lambda m, part: np.float32(1.5),
    lambda m, part: m.tensor(3),
    lambda m, part: m.ones(1),
    lambda m, part: m.zeros(1, 1, 1, 3),
    lambda m, part: part * 2 + 1 if part is not None else 0,
    lambda m, part: m.ones(11),
    lambda m, part: [1, 2],
    lambda m, part: "a",
    lambda m, part: None,
]


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("i", range(len(INDICES)))
def test_reading(i):
    same(lambda m: m.arange(24.0).reshape(2, 3, 4)[INDICES[i](m)])
    same(lambda m: m.tensor(5)[INDICES[i](m)])
    same(lambda m: m.arange(24.0).reshape(2, 3, 4).transpose(0, 2)[INDICES[i](m)])


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("i", range(len(INDICES)))
def test_writing(i):
    is_mask_of_bytes = INDICES[i].__code__.co_consts[-1] == ("dtype",) and "uint8" in INDICES[i].__code__.co_names
    for value in VALUES:

        def write(m):
            x = m.arange(24.0).reshape(2, 3, 4)
            index = INDICES[i](m)
            try:
                part = x[index].clone()
            except Exception:  # noqa: BLE001
                part = None
            x[index] = value(m, part)
            return x

        if is_mask_of_bytes and outcome(write, torch)[1] is not None and "boolean masks" in str(outcome(write, torch)[1]):
            # PyTorch still takes such a mask for tensors, but no longer for numbers. torch2rust takes both.
            assert outcome(write, torch2rust)[1] is None
            continue
        same(write)


@pytest.mark.filterwarnings("ignore")
def test_random_indices():
    rng = random.Random(1)

    def one(size):
        return rng.choice([
            rng.randrange(-size, size),
            slice(rng.choice([None, rng.randrange(-size, size)]), rng.choice([None, rng.randrange(-size, size)]), rng.choice([None, 1, 2])),
            [rng.randrange(-size, size) for _ in range(2)],
            [rng.random() < 0.5 for _ in range(size)],
            None,
        ])  # fmt: skip

    for _ in range(400):
        sizes = [rng.randint(1, 4) for _ in range(rng.randint(1, 4))]
        index = tuple(one(size) for size in sizes[: rng.randint(1, len(sizes))])
        count = int(np.prod(sizes))
        same(lambda m: m.arange(count).reshape(sizes)[index])

        def write(m):
            x = m.arange(count).reshape(sizes)
            x[index] = 100
            return x

        same(write)


def test_a_part_is_a_view(m):
    x = m.arange(6.0).reshape(2, 3)
    x[0][1] = 10
    x[1, :2] += 1
    x[x > 4] = 0
    assert x.tolist() == [[0.0, 0.0, 2.0], [4.0, 0.0, 0.0]]
    y = x[:]
    assert y is not x and y.data_ptr() == x.data_ptr() and x[...]._base is x._base
    with pytest.raises(TypeError):
        del x[0]


def test_gradients():
    def run(m):
        x = m.arange(6.0).reshape(2, 3).requires_grad_()
        y = x[1, 1:] * x[[0, 1], [0, 2]]
        y[0] = 5
        y.sum().backward()
        return x.grad, y

    same(run, works=True)


def test_a_tensor_is_an_index_for_python(m):
    assert [10, 20, 30][m.tensor(1)] == 20 and list(range(m.tensor(3))) == [0, 1, 2]
    with pytest.raises(TypeError):
        [1, 2][m.tensor(1.0)]


def test_the_error_names_the_type():
    with pytest.raises(IndexError, match="got dict"):
        torch2rust.ones(2)[{}]
    with pytest.raises(IndexError):
        torch.ones(2)[{}]
