# SPDX-License-Identifier: BSD-3-Clause
"""Functions of ``torch`` that do more than one operator."""

from . import _C
from ._C._functional import einsum, norm, split, unique, unique_consecutive


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
