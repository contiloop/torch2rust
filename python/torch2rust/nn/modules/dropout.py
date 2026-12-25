# SPDX-License-Identifier: BSD-3-Clause
"""Leaving out random elements during training."""

from ... import _C
from ..._C._modules import Dropout, _DropoutNd


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
