# SPDX-License-Identifier: BSD-3-Clause
"""Automatic differentiation."""

from .. import _C
from .._C._autograd import backward, grad
from . import forward_ad, function, grad_mode, graph
from .function import Function
from .grad_mode import enable_grad, inference_mode, no_grad, set_grad_enabled


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
