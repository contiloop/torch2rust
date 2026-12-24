# SPDX-License-Identifier: BSD-3-Clause
"""The default generator of random numbers."""

from . import _C
from ._C import (
    default_generator,
    get_rng_state,
    initial_seed,
    manual_seed,
    seed,
    set_rng_state,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
