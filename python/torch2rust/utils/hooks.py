# SPDX-License-Identifier: BSD-3-Clause
"""Handles with which hooks are removed."""

from .. import _C
from .._C import RemovableHandle


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
