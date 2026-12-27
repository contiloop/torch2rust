# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``Adagrad``."""

from .. import Tensor, _C
from .._C._optim import Adagrad, Optimizer, adagrad
from .optimizer import DeviceDict


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
