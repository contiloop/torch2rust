# SPDX-License-Identifier: BSD-3-Clause
"""Strides, contiguity and overlap of many sizes and strides, and version counters."""

import itertools
import random

import torch
from parity import Case

RAISES = -100


def layouts(rank, source):
    """Yields (sizes, strides, offset) of views that a program can produce."""
    values = (0, 1, 2, 3)
    every = list(itertools.product(values, repeat=rank))
    for sizes in every if rank <= 4 else source.sample(every, 250):
        base = torch.empty(sizes)
        yield base
        orders = list(itertools.permutations(range(rank)))
        for order in orders if rank <= 3 else source.sample(orders, 5):
            yield base.permute(order)
        if rank == 4:
            yield base.contiguous(memory_format=torch.channels_last)
        if rank == 5:
            yield base.contiguous(memory_format=torch.channels_last_3d)
        if rank == 0:
            continue
        dim = source.randrange(rank)
        larger = torch.empty([2 * size + 1 if i == dim else size for i, size in enumerate(sizes)])
        yield larger.narrow(dim, 1, sizes[dim])
        step = larger[(slice(None),) * dim + (slice(1, None, 2),)]
        yield step
        yield base.new_empty([1 if i == dim else size for i, size in enumerate(sizes)]).expand(sizes)
        # Strides that no view operation gives, overlapping ones included.
        strides = [source.choice((0, 1, 2, 3, 4, 6, 8, 9)) for _ in sizes]
        yield torch.empty(4096).as_strided(sizes, strides, 3)


def restride(view):
    """The strides for the memory format that the original suggests for ``view``."""
    return torch.empty(0).resize_as_(view, memory_format=torch.preserve_format).stride()


def flags(view):
    rank = view.dim()
    return [
        view.is_contiguous(),
        rank == 4 and view.is_contiguous(memory_format=torch.channels_last),
        rank == 5 and view.is_contiguous(memory_format=torch.channels_last_3d),
        # `empty_like` keeps the strides exactly when they are non-overlapping and dense.
        torch.empty_like(view).stride() == view.stride(),
    ]


def wrap(call):
    try:
        return call()
    except IndexError:
        return RAISES


def versions():
    """Which tensors see an in-place change of ``x`` as a new version."""
    rows = []
    x = torch.zeros(4)
    others = [x.view(2, 2), x.detach(), x.data, x.view(2, 2).t()]
    x.add_(1)
    rows.append([x._version, *(other._version for other in others)])
    others[1].add_(1)
    rows.append([x._version, *(other._version for other in others)])
    others[2].add_(1)
    rows.append([x._version, *(other._version for other in others)])
    # Replacing the data keeps the counter that `x` shares with its views.
    x.data = torch.ones(4)
    x.add_(1)
    rows.append([x._version, *(other._version for other in others)])
    return torch.tensor(rows)


def cases():
    source = random.Random(0)
    for rank in range(7):
        views = list(layouts(rank, source))
        shape = (len(views), rank)
        inputs = {
            "sizes": torch.tensor([list(v.shape) for v in views], dtype=torch.int64).reshape(shape),
            "strides": torch.tensor([list(v.stride()) for v in views], dtype=torch.int64).reshape(shape),
        }

        def run(*_, views=views, shape=shape):
            return [
                torch.tensor([flags(view) for view in views], dtype=torch.int64),
                torch.tensor([list(restride(view)) for view in views], dtype=torch.int64).reshape(shape),
                torch.tensor(
                    [list(torch.empty(view.shape).stride()) for view in views], dtype=torch.int64
                ).reshape(shape),
                torch.tensor([view.numel() for view in views]),
            ]

        yield Case(f"rank {rank}", "geometry", run, inputs)

    for sizes in ([2**62, 4], [2**62, 2], [2**62, 1], [2**63 - 1], [2**62, 4, 0], [0, 2**62, 4],
                  [2**62, 0, 4], [2**31, 2**31], [2**32, 2**31], [4, 0, 2**62]):  # fmt: skip
        # One byte per element and no memory, so that only the number of elements can overflow.
        def huge(sizes=sizes):
            return torch.tensor(torch.empty(sizes, dtype=torch.uint8, device="meta").numel())

        fails = False
        try:
            huge()
        except RuntimeError:
            fails = True
        yield Case(f"huge {sizes}", "huge", huge, args={"sizes": sizes}, fails=fails)

    dims = list(range(-5, 6))
    yield Case(
        "size",
        "size",
        lambda: torch.tensor(
            [[wrap(lambda: torch.empty(list(range(2, 2 + r))).size(d)) for d in dims] for r in range(4)]
        ),
        args={"dims": dims},
    )
    yield Case(
        "wrap_scalar",
        "wrap_scalar",
        lambda: torch.tensor([wrap(lambda: int(torch.softmax(torch.tensor(1.0), d))) for d in dims]),
        args={"dims": dims},
    )
    yield Case("versions", "versions", versions)
