# SPDX-License-Identifier: BSD-3-Clause
"""Functions that fill parameters with their first values."""

from .. import _C
from .._C._nn_init import (
    _calculate_fan_in_and_fan_out,
    calculate_gain,
    constant_,
    kaiming_normal_,
    kaiming_uniform_,
    normal_,
    ones_,
    uniform_,
    xavier_normal_,
    xavier_uniform_,
    zeros_,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
