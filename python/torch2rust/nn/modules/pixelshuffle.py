# SPDX-License-Identifier: BSD-3-Clause
"""Channel and spatial rearrangements."""

from ... import Tensor, _C
from .module import Module
from ..._C._modules import PixelShuffle, PixelUnshuffle


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
