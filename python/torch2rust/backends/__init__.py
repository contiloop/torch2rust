# SPDX-License-Identifier: BSD-3-Clause
"""What this build can use."""

from .. import _C
from . import cuda, mps


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
