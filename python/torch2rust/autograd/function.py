# SPDX-License-Identifier: BSD-3-Clause
"""Custom automatic differentiation functions."""

from .. import _C
from .._C._autograd import Function, FunctionCtx, once_differentiable


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
