# SPDX-License-Identifier: BSD-3-Clause
"""Allocator counters for the current accelerator."""
from .. import _C
from .._C._accelerator import (
    empty_cache, get_memory_info, max_memory_allocated, max_memory_reserved, memory_allocated,
    memory_reserved, memory_stats, reset_peak_memory_stats, reset_accumulated_memory_stats,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
