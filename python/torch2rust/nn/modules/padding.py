# SPDX-License-Identifier: BSD-3-Clause
"""Padding the last dimensions."""

from ... import _C, Tensor
from .module import Module
from ..._C._modules import (
    ConstantPad1d,
    ReflectionPad1d,
    ReplicationPad1d,
    CircularPad1d,
    ZeroPad1d,
    ConstantPad2d,
    ReflectionPad2d,
    ReplicationPad2d,
    CircularPad2d,
    ZeroPad2d,
    ConstantPad3d,
    ReflectionPad3d,
    ReplicationPad3d,
    CircularPad3d,
    ZeroPad3d,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
