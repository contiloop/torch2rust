# SPDX-License-Identifier: BSD-3-Clause
"""Logical CUDA streams sharing one queue on each device."""
from .. import _C
from .._C._cuda import Event, Stream


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
