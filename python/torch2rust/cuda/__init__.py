# SPDX-License-Identifier: BSD-3-Clause
"""Experimental CUDA support with limited hardware testing.

It is switched off until a program calls ``enable_experimental`` or gets the environment variable
``TORCH2RUST_EXPERIMENTAL_CUDA=1``.
"""

from .. import _C
from .._C import AcceleratorError, OutOfMemoryError
from .._C._cuda import (
    current_device,
    Stream,
    StreamContext,
    Event,
    current_stream,
    default_stream,
    stream,
    set_stream,
    get_device_properties,
    get_device_capability,
    is_bf16_supported,
    is_tf32_supported,
    mem_get_info,
    memory_stats,
    memory_summary,
    set_per_process_memory_fraction,
    get_per_process_memory_fraction,
    device,
    device_count,
    device_of,
    empty_cache,
    enable_experimental,
    get_device_name,
    get_rng_state,
    get_rng_state_all,
    init,
    initial_seed,
    is_available,
    is_initialized,
    manual_seed,
    manual_seed_all,
    max_memory_allocated,
    memory_allocated,
    memory_reserved,
    reset_peak_memory_stats, reset_accumulated_memory_stats,
    seed,
    seed_all,
    set_device,
    set_rng_state,
    set_rng_state_all,
    synchronize,
)

from . import memory, random, streams
from .._C._cuda import get_allocator_backend, memory_stats_as_nested_dict
from .._C._cuda import memory_reserved as memory_cached
from .._C._cuda import reset_peak_memory_stats as reset_max_memory_allocated
from .._C._cuda import reset_peak_memory_stats as reset_max_memory_cached


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
