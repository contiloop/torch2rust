# SPDX-License-Identifier: BSD-3-Clause
"""Upsampling layers."""

from ... import Tensor, _C
from .module import Module
from ..._C._modules import Upsample, UpsamplingBilinear2d, UpsamplingNearest2d


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
