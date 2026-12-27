# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``RMSprop``."""

from .. import Tensor, _C
from .._C._optim import RMSprop, Optimizer, rmsprop


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
