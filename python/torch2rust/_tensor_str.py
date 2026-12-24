# SPDX-License-Identifier: BSD-3-Clause
"""How tensors are printed."""

from . import _C
from ._C import get_printoptions, set_printoptions


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
