# SPDX-License-Identifier: BSD-3-Clause
"""Linear layers."""

from ... import _C, Tensor
from ..._C._modules import Bilinear, Identity, LazyLinear, Linear, NonDynamicallyQuantizableLinear
from ..parameter import UninitializedParameter
from .lazy import LazyModuleMixin
from .module import Module
from ..parameter import Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
