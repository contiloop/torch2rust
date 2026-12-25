# SPDX-License-Identifier: BSD-3-Clause
"""The order in which the items of a dataset are used."""

from ... import _C
from ..._C._data import (
    BatchSampler,
    RandomSampler,
    Sampler,
    SequentialSampler,
    SubsetRandomSampler,
    WeightedRandomSampler,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
