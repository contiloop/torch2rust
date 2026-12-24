# SPDX-License-Identifier: BSD-3-Clause
"""The experiment with GPUs of NVIDIA, which nobody has run on such a GPU yet.

It is switched off until a program calls ``enable_experimental`` or gets the environment variable
``TORCH2RUST_EXPERIMENTAL_CUDA=1``.
"""

from .. import _C
from .._C import OutOfMemoryError
from .._C._cuda import (
    current_device,
    device_count,
    empty_cache,
    enable_experimental,
    get_device_name,
    get_rng_state,
    init,
    initial_seed,
    is_available,
    is_initialized,
    manual_seed,
    manual_seed_all,
    max_memory_allocated,
    memory_allocated,
    memory_reserved,
    reset_peak_memory_stats,
    seed,
    seed_all,
    set_device,
    set_rng_state,
    synchronize,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
