# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``Adadelta``."""

from .. import _C
from .._C._optim import Adadelta


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
