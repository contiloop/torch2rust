# SPDX-License-Identifier: BSD-3-Clause
"""What all modules can do."""

from ... import _C
from ..._C._modules import Module, _IncompatibleKeys


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
