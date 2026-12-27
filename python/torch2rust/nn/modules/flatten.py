# SPDX-License-Identifier: BSD-3-Clause
"""Joining dimensions."""

from ... import _C, Tensor
from ..._C._modules import Flatten, Unflatten
from .module import Module


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
