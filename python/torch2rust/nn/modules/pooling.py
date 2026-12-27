# SPDX-License-Identifier: BSD-3-Clause
"""Layers that make images smaller."""

from ... import _C, Tensor
from .module import Module
from ..._C._modules import (
    AdaptiveAvgPool1d,
    AdaptiveAvgPool2d,
    AdaptiveAvgPool3d,
    AdaptiveMaxPool1d,
    AdaptiveMaxPool2d,
    AdaptiveMaxPool3d,
    AvgPool1d,
    AvgPool2d,
    AvgPool3d,
    LPPool1d,
    LPPool2d,
    LPPool3d,
    MaxPool1d,
    MaxPool2d,
    MaxPool3d,
    FractionalMaxPool2d,
    FractionalMaxPool3d,

    MaxUnpool1d,
    MaxUnpool2d,
    MaxUnpool3d,

    _AdaptiveAvgPoolNd,
    _AdaptiveMaxPoolNd,
    _AvgPoolNd,
    _LPPoolNd,
    _MaxPoolNd,
    _MaxUnpoolNd,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
