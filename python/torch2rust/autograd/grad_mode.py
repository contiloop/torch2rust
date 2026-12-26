# SPDX-License-Identifier: BSD-3-Clause
"""Contexts that decide whether gradients are recorded."""

from .. import _C
from .._C._autograd import set_multithreading_enabled
from .._C import enable_grad, inference_mode, no_grad, set_grad_enabled


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
