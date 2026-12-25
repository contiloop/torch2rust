# SPDX-License-Identifier: BSD-3-Clause
"""Convolutions."""

from ... import _C
from ..._C._modules import Conv1d, Conv2d, _ConvNd


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
