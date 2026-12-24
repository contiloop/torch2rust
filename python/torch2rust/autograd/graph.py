# SPDX-License-Identifier: BSD-3-Clause
"""The nodes of the graph."""

from .. import _C
from .._C import Node


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
