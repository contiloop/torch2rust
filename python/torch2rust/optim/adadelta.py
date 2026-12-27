# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``Adadelta``."""

from .. import Tensor, _C
from .._C._optim import Adadelta, Optimizer, adadelta


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
