# SPDX-License-Identifier: BSD-3-Clause
"""Layers that make images smaller."""

from ... import _C
from ..._C._modules import AdaptiveAvgPool1d, AdaptiveAvgPool3d, AdaptiveMaxPool1d, AdaptiveMaxPool2d, AdaptiveMaxPool3d, AvgPool1d, MaxPool1d, AvgPool3d, MaxPool3d, AdaptiveAvgPool2d, AvgPool2d, MaxPool2d, _AdaptiveMaxPoolNd, _AdaptiveAvgPoolNd, _AvgPoolNd, _MaxPoolNd


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
