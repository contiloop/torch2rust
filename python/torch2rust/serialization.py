# SPDX-License-Identifier: BSD-3-Clause
"""Files with tensors, which PyTorch can read and write too."""

from . import _C
from ._C import load, save


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
