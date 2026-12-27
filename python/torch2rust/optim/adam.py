# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``Adam``."""

from .. import Tensor, _C
from .._C._optim import Adam, Optimizer, adam
from .optimizer import DeviceDict, DeviceDtypeDict


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
