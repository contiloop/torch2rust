# SPDX-License-Identifier: BSD-3-Clause
"""Layers that make images smaller."""

from ... import _C
from ..._C._modules import AvgPool1d, MaxPool1d, AdaptiveAvgPool2d, AvgPool2d, MaxPool2d, _AdaptiveAvgPoolNd, _AvgPoolNd, _MaxPoolNd


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
