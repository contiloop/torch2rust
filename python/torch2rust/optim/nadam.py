# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``NAdam``."""

from .. import Tensor, _C
from .._C._optim import NAdam, Optimizer, nadam


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
