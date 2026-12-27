# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``Adagrad``."""

from .. import _C
from .._C._optim import Adagrad
from .optimizer import DeviceDict


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
