# SPDX-License-Identifier: BSD-3-Clause
"""Layers that shift and scale their inputs."""

from ... import _C, Size, Tensor
from ..._C._modules import CrossMapLRN2d, GroupNorm, LayerNorm, LocalResponseNorm, RMSNorm
from .module import Module
from ..parameter import Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
