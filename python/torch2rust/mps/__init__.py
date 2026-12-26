# SPDX-License-Identifier: BSD-3-Clause
"""The GPU of a Mac."""

from .. import _C, Tensor
from .._C._mps import (
    Event,
    set_per_process_memory_fraction,
    current_allocated_memory,
    device_count,
    driver_allocated_memory,
    empty_cache,
    get_rng_state,
    is_available,
    manual_seed,
    recommended_max_memory,
    seed,
    set_rng_state,
    synchronize,
)

from . import event


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
