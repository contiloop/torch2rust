# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``RAdam``."""

from .. import Tensor, _C
from .._C._optim import RAdam, Optimizer, radam


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
