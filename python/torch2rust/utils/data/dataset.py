# SPDX-License-Identifier: BSD-3-Clause
"""Datasets, which give an item for a number or one after the other."""

from ... import _C
from ..._C._data import Dataset, IterableDataset, Subset, TensorDataset, random_split


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
