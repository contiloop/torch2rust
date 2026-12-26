# SPDX-License-Identifier: BSD-3-Clause
"""Activation checkpointing."""

from .. import _C
from .._C._autograd import checkpoint, checkpoint_sequential


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
