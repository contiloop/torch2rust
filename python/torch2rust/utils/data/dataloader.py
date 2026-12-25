# SPDX-License-Identifier: BSD-3-Clause
"""The loader, whose worker processes `multiprocessing` starts."""

from ... import _C
from ..._C._data import (
    DataLoader,
    _InfiniteConstantSampler,
    _MultiProcessingDataLoaderIter,
    _SingleProcessDataLoaderIter,
    default_collate,
    default_convert,
    get_worker_info,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
