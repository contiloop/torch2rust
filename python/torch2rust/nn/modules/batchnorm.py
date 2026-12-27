# SPDX-License-Identifier: BSD-3-Clause
"""Batch normalization."""

from ... import _C
from ..._C._modules import BatchNorm1d, BatchNorm2d, BatchNorm3d, _BatchNorm, _NormBase
from .lazy import LazyModuleMixin


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
