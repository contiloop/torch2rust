# SPDX-License-Identifier: BSD-3-Clause
"""Linear layers."""

from ... import _C
from ..._C._modules import Identity, LazyLinear, Linear, NonDynamicallyQuantizableLinear
from ..parameter import UninitializedParameter
from .lazy import LazyModuleMixin


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
