# SPDX-License-Identifier: BSD-3-Clause
"""The current accelerator and its device selection."""
from .. import _C
from .._C._accelerator import (
    current_accelerator, current_device_index, current_stream, device_count, device_index,
    get_device_capability, is_available, set_device_index, set_stream, synchronize,
)
from .._C._accelerator import current_device_index as current_device_idx
from .._C._accelerator import set_device_index as set_device_idx
from . import memory
from .memory import (
    empty_cache, get_memory_info, max_memory_allocated, max_memory_reserved, memory_allocated,
    memory_reserved, memory_stats, reset_peak_memory_stats, reset_accumulated_memory_stats,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
