# SPDX-License-Identifier: BSD-3-Clause
"""The tensors that a module learns."""

from .. import _C
from .._C import Buffer, Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
