# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``RMSprop``."""

from .. import _C
from .._C._optim import RMSprop


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
