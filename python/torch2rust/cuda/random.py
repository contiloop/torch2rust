# SPDX-License-Identifier: BSD-3-Clause
"""Per-device random generators on experimental CUDA."""

from .. import Tensor
from .._C._cuda import (
    current_device,
    device_count,
    get_rng_state,
    get_rng_state_all,
    initial_seed,
    is_initialized,
    manual_seed,
    manual_seed_all,
    seed,
    seed_all,
    set_rng_state,
    set_rng_state_all,
)
