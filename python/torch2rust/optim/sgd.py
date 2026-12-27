# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``SGD``."""

from .. import Tensor, _C
from .._C._optim import SGD, Optimizer, sgd
from .optimizer import DeviceDict


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
