# SPDX-License-Identifier: BSD-3-Clause
"""What all optimizers have in common."""

from .. import _C
from .._C._optim import Optimizer, required


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
