# SPDX-License-Identifier: BSD-3-Clause
"""``torch.utils.data`` without looking at how workers end, which ``test_workers.py`` does: the suites of
``torch2rust-data`` from Python, and datasets as programs write them."""

import collections
import multiprocessing

import numpy as np
import pytest
import torch
import torch2rust
from compare import MODULES, same
from rewrite import load
from suite import compare_all


def test_samplers():
    compare_all("data_sampler")


def test_datasets():
    compare_all("data_dataset")


def test_collate():
    compare_all("data_collate")


def test_dataloader():
    # The classes of the suite have no file that a new process could import for torch2rust.
    for module in MODULES:
        load("tests/parity/suites/data_dataloader.py", module).FORKSERVER = multiprocessing.get_context("fork")
    compare_all("data_dataloader")


# --- Datasets and options as programs have them


class Squares:
    """A dataset that inherits from nothing."""

    def __init__(self, m, n=11):
        self.m, self.n, self.calls = m, n, 0

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        if index >= self.n:
            raise IndexError(index)
        self.calls += 1
        return self.m.full((2, 2), float(index**2)), {"index": index, "name": f"item {index}", "half": index / 2}


def test_own_dataset():
    def run(m):
        data = m.utils.data
        dataset = Squares(m)
        loader = data.DataLoader(dataset, batch_size=4, shuffle=True, drop_last=True)
        epochs = [list(loader) for _ in range(2)]
        assert dataset.calls == 16
        return epochs, len(loader), len(iter(loader)), loader.batch_size, loader.drop_last

    same(run, works=True)


def test_items_of_many_kinds():
    Point = collections.namedtuple("Point", "x y")

    def run(m):
        data = m.utils.data
        items = [
            (np.ones(3, dtype=np.float32) * i, np.int64(i), np.float64(i / 3), Point(i, m.ones(2) * i), f"{i}", b"x", [i, (i, 1.5)], collections.OrderedDict(b=i, a=np.zeros((2, 2))))
            for i in range(4)
        ]
        batches = list(data.DataLoader(items, batch_size=3))
        # Without batches, only arrays change.
        singles = list(data.DataLoader(items, batch_size=None))
        return [describe(m, b) for b in batches + singles]

    def describe(m, value):
        if isinstance(value, m.Tensor):
            return value
        if isinstance(value, dict):
            return type(value).__name__, {k: describe(m, v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value).__name__, [describe(m, v) for v in value]
        return value

    same(run, works=True)


@pytest.mark.parametrize(
    "batch",
    [
        lambda m: [],
        lambda m: [object()],
        lambda m: [None, None],
        lambda m: [np.array(["a", "b"])],
        lambda m: [m.ones(2), m.ones(3)],
        lambda m: [(1, 2), (1,)],
        lambda m: [{"a": 1}, {}],
    ],
)
def test_batches_that_do_not_work(batch):
    same(lambda m: m.utils.data.default_collate(batch(m)))


def test_own_collate():
    def run(m):
        data = m.utils.data

        def pad(batch):
            lengths = m.tensor([len(x) for x in batch])
            padded = m.zeros(len(batch), max(len(x) for x in batch))
            for row, x in zip(padded, batch):
                row[: len(x)] = x
            return padded, lengths

        texts = [m.arange(float(n)) for n in (3, 1, 4, 1, 5)]
        batches = list(data.DataLoader(texts, batch_size=2, collate_fn=pad))
        collate = data._utils.collate

        class Box:
            def __init__(self, value):
                self.value = value

        own = {**collate.default_collate_fn_map, Box: lambda batch, *, collate_fn_map=None: [b.value for b in batch]}
        return batches, collate.collate([(Box(1), 2), (Box(3), 4)], collate_fn_map=own)

    same(run, works=True)


def test_fetching_a_whole_batch():
    def run(m):
        class Table(m.utils.data.Dataset):
            def __len__(self):
                return 7

            def __getitems__(self, indices):
                return [m.tensor(i * 10) for i in indices]

        class Sums(m.utils.data.Subset):
            def __getitem__(self, index):
                return super().__getitem__(index)

        with pytest.raises(NotImplementedError):
            Sums(Table(), [1])
        with pytest.raises(NotImplementedError):
            m.utils.data.Dataset()[0]
        data = m.utils.data
        return list(data.DataLoader(Table(), batch_size=3)), list(data.DataLoader(data.Subset(Table(), [6, 0, 2]), batch_size=2))

    same(run, works=True)


def test_batches_of_tensors():
    """These have a shorter way of their own, which a program must not notice."""

    def run(m):
        data = m.utils.data
        x, y = m.arange(24.0).view(8, 3), m.arange(8)
        dataset = data.TensorDataset(x, y)
        parts = data.random_split(dataset, [0.75, 0.25], generator=m.Generator().manual_seed(1))

        class Doubled(data.TensorDataset):
            def __getitem__(self, index):
                return tuple(t * 2 for t in super().__getitem__(index))

        loaders = [
            data.DataLoader(dataset, batch_size=3),
            data.DataLoader(parts[0], batch_size=4, shuffle=True),
            data.DataLoader(data.Subset(parts[0], [1, -1]), batch_size=2),
            data.DataLoader(dataset, sampler=[-1, 2, -8], batch_size=2),
            data.DataLoader(Doubled(x, y), batch_size=5),
            data.DataLoader(dataset, batch_size=3, collate_fn=len),
            data.DataLoader(dataset, batch_size=None),
        ]
        batches = [list(loader) for loader in loaders]
        batches[0][0][0].zero_()
        assert x[0, 1] == 1.0
        return batches, [len(part) for part in parts], dataset.tensors[1] is y

    same(run, works=True)
    for sampler in ([8], [-9], [0.5]):
        same(lambda m: list(m.utils.data.DataLoader(m.utils.data.TensorDataset(m.ones(8)), sampler=sampler)))


def test_iterable_dataset():
    def run(m):
        data = m.utils.data

        class Stream(data.IterableDataset):
            def __iter__(self):
                return iter(range(7))

        class Sized(Stream):
            def __len__(self):
                return 5

        loaders = [
            data.DataLoader(Stream(), batch_size=3),
            data.DataLoader(Stream(), batch_size=3, drop_last=True),
            data.DataLoader(Stream(), batch_size=None),
            data.DataLoader(Stream(), batch_size=7),
        ]
        assert len(data.DataLoader(Sized(), batch_size=2)) == 3
        sized = data.DataLoader(Sized())
        assert len(sized) == 5
        with pytest.warns(UserWarning, match="was reported to be"):
            more = list(sized)
        return [[list(loader), list(loader)] for loader in loaders], more, len(data.DataLoader(Sized(), batch_size=2, drop_last=True))

    same(run, works=True)


def test_own_sampler():
    def run(m):
        class Buckets(m.utils.data.Sampler[list[int]]):
            def __init__(self, lengths):
                self.lengths = lengths

            def __iter__(self):
                order = sorted(range(len(self.lengths)), key=self.lengths.__getitem__)
                yield from (order[i : i + 2] for i in range(0, len(order), 2))

            def __len__(self):
                return (len(self.lengths) + 1) // 2

        loader = m.utils.data.DataLoader(range(5), batch_sampler=Buckets([3, 1, 2, 9, 4]))
        names = m.utils.data.DataLoader({"a": 1, "b": 2}, sampler=["b", "a"], batch_size=2)
        with pytest.raises(NotImplementedError):
            iter(m.utils.data.Sampler())
        return list(loader), len(loader), list(names), loader.batch_size

    same(run, works=True)


WRONG = [
    dict(num_workers=-1),
    dict(timeout=-1),
    dict(timeout=1),
    dict(prefetch_factor=2),
    dict(num_workers=1, prefetch_factor=-1),
    dict(persistent_workers=True),
    dict(multiprocessing_context="fork"),
    dict(num_workers=1, multiprocessing_context="thread"),
    dict(num_workers=1, multiprocessing_context=3),
    dict(batch_size="a"),
    dict(batch_size=2.5),
    dict(batch_size=True),
    dict(batch_sise=2),
    dict(num_workers="2"),
    dict(generator=3, shuffle=True),
]


@pytest.mark.parametrize("options", WRONG)
def test_errors(options):
    same(lambda m: list(m.utils.data.DataLoader(range(4), **options)))


def test_errors_of_iterable_datasets():
    for options in (dict(shuffle=True), dict(sampler=[1]), dict(batch_sampler=[[1]]), dict(shuffle=False)):

        def run(m, options=options):
            class Stream(m.utils.data.IterableDataset):
                def __iter__(self):
                    return iter(range(3))

            return list(m.utils.data.DataLoader(Stream(), **options))

        same(run)
        same(lambda m: len(m.utils.data.DataLoader(m.utils.data.IterableDataset())))


def test_attributes_of_a_loader():
    def run(m):
        loader = m.utils.data.DataLoader(range(4), batch_size=2, pin_memory=False)
        errors = []
        for name in ("batch_size", "batch_sampler", "sampler", "drop_last", "dataset", "persistent_workers"):
            with pytest.raises(ValueError) as error:
                setattr(loader, name, None)
            errors.append(str(error.value))
        loader.collate_fn = tuple
        loader.own = 3
        types = [type(getattr(loader, name)).__name__ for name in ("sampler", "batch_sampler", "generator", "worker_init_fn")]
        return errors, list(loader), types, loader.num_workers, loader.timeout, loader.prefetch_factor, loader.in_order

    same(run, works=True)


def test_subclass_of_the_loader():
    def run(m):
        class Loader(m.utils.data.DataLoader):
            def __init__(self, *args, limit, **options):
                self.limit = limit
                super().__init__(*args, **options)

            def __iter__(self):
                for i, batch in enumerate(super().__iter__()):
                    if i == self.limit:
                        return
                    yield batch

        return list(Loader(range(9), batch_size=2, limit=3))

    same(run, works=True)


def test_pin_memory_warns():
    with pytest.warns(UserWarning, match="pin_memory"):
        batches = list(torch2rust.utils.data.DataLoader(range(2), pin_memory=True))
    assert [batch.item() for batch in batches] == [0, 1]


def test_names_of_later_stages():
    data = torch2rust.utils.data
    for name in ("ConcatDataset", "StackDataset", "ChainDataset", "DistributedSampler"):
        with pytest.raises(NotImplementedError, match=name):
            getattr(data, name)
    with pytest.raises(NotImplementedError, match="ConcatDataset"):
        data.TensorDataset(torch2rust.ones(1)) + data.TensorDataset(torch2rust.ones(1))


def test_weights():
    same(lambda m: list(m.utils.data.WeightedRandomSampler([0.1, 0.9, 0.0], 20)), works=True)
    for wrong in (dict(num_samples=0), dict(num_samples=2, replacement=1), dict(num_samples=True), dict(num_samples=1, weights=[[1.0]])):
        same(lambda m, wrong=wrong: m.utils.data.WeightedRandomSampler(**{"weights": [1.0], **wrong}))
    for wrong in (dict(replacement=1), dict(num_samples=0), dict(num_samples=1.5), dict(num_samples=-1)):
        same(lambda m, wrong=wrong: m.utils.data.RandomSampler(range(3), **wrong))


def test_is_torch():
    assert torch.utils.data.get_worker_info() is None and torch2rust.utils.data.get_worker_info() is None
