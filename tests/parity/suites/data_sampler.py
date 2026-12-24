# SPDX-License-Identifier: BSD-3-Clause
"""The order of the samplers, and which random numbers they leave to the rest of the program."""

import torch
from parity import Case
from torch.utils.data import (
    BatchSampler,
    RandomSampler,
    SequentialSampler,
    SubsetRandomSampler,
    WeightedRandomSampler,
)

WEIGHTS = [0.1, 0.9, 0.4, 0.7, 3.0, 0.6]


def as_list(step):
    step = step.tolist() if isinstance(step, torch.Tensor) else step
    return step if isinstance(step, list) else [step]


def follow(make, seed, own, epochs=2, stop_after=None):
    """Runs a program that iterates over ``make(generator)`` and draws a number from every generator
    in between, as a model with Dropout does.

    Samplers draw their numbers late and in blocks. The numbers of the program show when. The first
    epoch ends after ``stop_after`` steps.
    """

    def run():
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed + 1) if own else None
        generators = [torch.default_generator, generator] if own else [torch.default_generator]
        iterable = make(generator)
        steps, draws, lengths = [], [], []

        def draw():
            for source in generators:
                draws.append(torch.empty((), dtype=torch.int64).random_(generator=source))

        for epoch in range(epochs):
            iterator, length = iter(iterable), 0
            draw()
            for step in iterator:
                steps.append(as_list(step))
                draw()
                length += 1
                if epoch == 0 and length == stop_after:
                    break
            lengths.append(length)
            del iterator
        indices = [index for step in steps for index in step]
        numbers = [indices, [len(step) for step in steps], lengths]
        results = [torch.tensor(values, dtype=torch.int64) for values in numbers]
        return [*results, torch.stack(draws), *(source.get_state() for source in generators)]

    return run


def case(op, make, seed=0, own=False, **args):
    args |= {"seed": seed, "own": own}
    return Case(f"{op} {args}", op, follow(make, seed, own), args=args)


def cases():
    for n in [0, 1, 10]:
        yield case("sequential", lambda g, n=n: SequentialSampler(range(n)), n=n)

    for seed, own in [(0, False), (42, True)]:
        for n in [1, 2, 10, 100]:
            for count in dict.fromkeys([None, 3, 2 * n + 1]):
                make = lambda g, n=n, count=count: RandomSampler(range(n), num_samples=count, generator=g)
                yield case("random", make, seed, own, n=n, num_samples=count, replacement=False)
        # From 2**28 on, a number takes 64 bits of the generator instead of 32.
        for n in [10, 2**28 + 5]:
            for count in [1, 31, 32, 33, 64, 100]:
                make = lambda g, n=n, count=count: RandomSampler(range(n), True, count, g)
                yield case("random", make, seed, own, n=n, num_samples=count, replacement=True)
        for indices in [[], [5, 3, 8, 1, 1]]:
            make = lambda g, indices=indices: SubsetRandomSampler(indices, g)
            yield case("subset_random", make, seed, own, indices=indices)
        for count, replacement in [(1, True), (5, True), (50, True), (1, False), (6, False)]:
            make = lambda g, c=count, r=replacement: WeightedRandomSampler(WEIGHTS, c, r, g)
            args = {"weights": WEIGHTS, "num_samples": count, "replacement": replacement}
            args["from_mkl"] = (count == 1 or not replacement) and torch.backends.mkl.is_available()
            yield case("weighted_random", make, seed, own, **args)
        for n in [1, 10, 12]:
            for size in [1, 3, 10, 100]:
                for drop_last in [False, True]:
                    make = lambda g, n=n, size=size, drop=drop_last: BatchSampler(
                        RandomSampler(range(n), generator=g), size, drop
                    )
                    yield case("batch", make, seed, own, n=n, batch_size=size, drop_last=drop_last)

    failures = {
        "random of nothing": lambda: RandomSampler([]),
        "no samples": lambda: RandomSampler(range(3), num_samples=0),
        "with replacement from nothing": lambda: list(RandomSampler([], True, 3)),
        "no weighted samples": lambda: WeightedRandomSampler([1.0], 0),
        "too many weighted samples": lambda: list(WeightedRandomSampler([1.0, 2.0], 3, False)),
        "negative weight": lambda: list(WeightedRandomSampler([1.0, -2.0], 3)),
        "no weight": lambda: list(WeightedRandomSampler([0.0, 0.0], 3)),
        "no batch size": lambda: BatchSampler(range(3), 0, False),
    }
    for name, run in failures.items():
        yield Case(name, "error", run, fails=True)
