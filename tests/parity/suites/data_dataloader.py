# SPDX-License-Identifier: BSD-3-Clause
"""The batches of DataLoader, and which random numbers it leaves to the rest of the program."""

import multiprocessing

import torch
from parity import Case
from suites import data_sampler
from torch.utils.data import Dataset, RandomSampler, TensorDataset, get_worker_info

# Workers start as copies of a process that has imported PyTorch, which saves seconds for each.
FORKSERVER = multiprocessing.get_context("forkserver")
FORKSERVER.set_forkserver_preload(["torch.utils.data"])


def DataLoader(dataset, **options):
    if options.get("num_workers"):
        options["multiprocessing_context"] = FORKSERVER
    return torch.utils.data.DataLoader(dataset, **options)


class Workers(Dataset):
    """Items that say which worker fetched them."""

    def __len__(self):
        return 10

    def __getitem__(self, index):
        info = get_worker_info()
        return index, info.id, info.num_workers, info.seed


class Failing(Dataset):
    def __len__(self):
        return 5

    def __getitem__(self, index):
        if index in (0, 2, 4):
            raise ValueError(f"cannot read {index}")
        return index


def worker_info(num_workers):
    def run():
        torch.manual_seed(3)
        loader = DataLoader(Workers(), batch_size=2, num_workers=num_workers)
        columns = [torch.stack(batch) for _ in range(2) for batch in loader]
        return [torch.cat(columns, dim=1), torch.get_rng_state()]

    return run


def failing(num_workers):
    """Every batch, or -1 where an error came, and the first line of the first error."""

    def run():
        iterator, results, message = iter(DataLoader(Failing(), num_workers=num_workers)), [], None
        while True:
            try:
                results.append(next(iterator).item())
            except StopIteration:
                break
            except ValueError as error:
                results.append(-1)
                message = message or str(error).splitlines()[0]
        return [torch.tensor(results), torch.tensor(list(message.encode()), dtype=torch.uint8)]

    return run


def case(n, seed=0, own=False, epochs=2, stop_after=None, **options):
    def make(generator):
        chosen = dict(options)
        if (count := chosen.pop("replacement", None)) is not None:
            chosen["sampler"] = RandomSampler(range(n), True, count, generator)
        return DataLoader(range(n), generator=generator, **chosen)

    args = {"n": n, "seed": seed, "own": own, "epochs": epochs, "stop_after": stop_after, "options": options}
    run = data_sampler.follow(make, seed, own, epochs, stop_after)
    return Case(f"loader {args}", "loader", run, args=args)


def cases():
    yield case(0, batch_size=3)
    for seed, own in [(0, False), (42, True)]:
        for n in [1, 10, 64, 65]:
            for batch_size in [1, 5, 64]:
                for drop_last in [False, True]:
                    for shuffle in [False, True]:
                        options = {"batch_size": batch_size, "drop_last": drop_last, "shuffle": shuffle}
                        yield case(n, seed, own, epochs=3, **options)
        yield case(10, seed, own)
        yield case(10, seed, own, batch_size=None, shuffle=True)
        yield case(10, seed, own, batch_sampler=[[1, 2], [3], [9, 9, 0]])
        yield case(10, seed, own, sampler=[4, 2, 2], batch_size=2)
        yield case(10, seed, own, replacement=70, batch_size=8)
        yield case(10, seed, own, batch_size=3, shuffle=True, stop_after=2)
        # Workers take their batches in advance, which moves when the sampler draws.
        yield case(12, seed, own, batch_size=2, shuffle=True, num_workers=1)
        yield case(12, seed, own, batch_size=2, shuffle=True, num_workers=2, stop_after=1)
        yield case(10, seed, own, replacement=70, batch_size=4, num_workers=2)

    yield Case("worker info", "worker_info", worker_info(3), args={"num_workers": 3})
    for num_workers in [0, 2]:
        name = f"failing items with {num_workers} workers"
        yield Case(name, "failing", failing(num_workers), args={"num_workers": num_workers})

    x = torch.arange(60, dtype=torch.float32).reshape(3, 20).t()
    y = torch.arange(20, dtype=torch.uint8)

    def tensors(x, y):
        torch.manual_seed(5)
        loader = DataLoader(TensorDataset(x, y), batch_size=6, shuffle=True)
        return [tensor for batch in loader for tensor in batch]

    yield Case("tensors", "tensors", tensors, {"x": x, "y": y})

    failures = {
        "sampler and shuffle": {"sampler": [1], "shuffle": True},
        "batch_sampler and batch_size": {"batch_sampler": [[1]], "batch_size": 2},
        "batch_sampler without batch_size": {"batch_sampler": [[1]], "batch_size": None},
        "batch_sampler and shuffle": {"batch_sampler": [[1]], "shuffle": True},
        "batch_sampler and sampler": {"batch_sampler": [[1]], "sampler": [1]},
        "batch_sampler and drop_last": {"batch_sampler": [[1]], "drop_last": True},
        "drop_last without batches": {"batch_size": None, "drop_last": True},
        "empty batch size": {"batch_size": 0},
    }
    for name, options in failures.items():
        yield Case(name, "error", lambda options=options: DataLoader(range(4), **options), args=options, fails=True)
    empty = lambda: DataLoader([], shuffle=True)
    yield Case("shuffle nothing", "error", empty, args={"shuffle": True, "n": 0}, fails=True)
    beyond = lambda: list(DataLoader([1, 2], sampler=[2]))
    yield Case("index after the end", "error", beyond, args={"sampler": [2], "n": 2, "iterate": True}, fails=True)
    empty_batch = lambda: list(DataLoader([1, 2], batch_sampler=[[]]))
    yield Case("batch without items", "error", empty_batch, args={"batch_sampler": [[]], "iterate": True}, fails=True)
