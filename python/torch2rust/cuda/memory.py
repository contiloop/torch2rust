# SPDX-License-Identifier: BSD-3-Clause
"""CUDA allocator statistics for the selected device."""
from .. import _C
from .._C._cuda import (
    empty_cache,
    is_initialized,
    get_per_process_memory_fraction,
    max_memory_allocated,
    mem_get_info,
    memory_allocated,
    memory_reserved,
    memory_stats,
    memory_summary,
    reset_peak_memory_stats, reset_accumulated_memory_stats,
    set_per_process_memory_fraction,
)
from .._C._cuda import get_allocator_backend, memory_stats_as_nested_dict
from .._C._cuda import memory_reserved as memory_cached
from .._C._cuda import reset_peak_memory_stats as reset_max_memory_allocated
from .._C._cuda import reset_peak_memory_stats as reset_max_memory_cached


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
