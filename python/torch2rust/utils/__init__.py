# SPDX-License-Identifier: BSD-3-Clause
"""Tools around tensors."""

from .. import _C
from . import checkpoint, data, dlpack, hooks


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
