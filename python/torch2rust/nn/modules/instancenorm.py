# SPDX-License-Identifier: BSD-3-Clause
"""Instance normalization."""

from ... import Tensor, _C
from ..._C._modules import InstanceNorm1d, InstanceNorm2d, InstanceNorm3d, LazyInstanceNorm1d, LazyInstanceNorm2d, LazyInstanceNorm3d, _InstanceNorm


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
