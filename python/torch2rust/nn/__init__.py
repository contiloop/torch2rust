# SPDX-License-Identifier: BSD-3-Clause
"""Neural networks."""

from .. import _C
from . import parameter
from .parameter import Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
