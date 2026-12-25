# SPDX-License-Identifier: BSD-3-Clause
"""Joining dimensions."""

from ... import _C
from ..._C._modules import Flatten


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
