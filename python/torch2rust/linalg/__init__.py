# SPDX-License-Identifier: BSD-3-Clause
"""Linear algebra."""

from .. import _C
from .._C._linalg import linalg_vector_norm as vector_norm


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
