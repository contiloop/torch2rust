# SPDX-License-Identifier: BSD-3-Clause
"""Datasets, samplers and the loader that makes batches of them."""

from ... import _C
from . import _utils, dataloader, dataset, sampler
from .dataloader import DataLoader, default_collate, default_convert, get_worker_info
from .dataset import Dataset, IterableDataset, Subset, TensorDataset, random_split
from .sampler import (
    BatchSampler,
    RandomSampler,
    Sampler,
    SequentialSampler,
    SubsetRandomSampler,
    WeightedRandomSampler,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
