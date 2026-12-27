# SPDX-License-Identifier: BSD-3-Clause
"""Convolutions."""

from ... import _C
from ..._C._modules import Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d, ConvTranspose3d, LazyConv1d, LazyConv2d, LazyConv3d, LazyConvTranspose1d, LazyConvTranspose2d, LazyConvTranspose3d, _ConvNd, _ConvTransposeNd
from ..parameter import UninitializedParameter
from .lazy import LazyModuleMixin


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
