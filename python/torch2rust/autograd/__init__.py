# SPDX-License-Identifier: BSD-3-Clause
"""Automatic differentiation."""

from .. import _C
from .._C._autograd import backward, grad, is_multithreading_enabled
from . import anomaly_mode, forward_ad, function, functional, grad_mode, graph
from .anomaly_mode import detect_anomaly, set_detect_anomaly
from .function import Function
from .gradcheck import gradcheck, gradgradcheck
from .grad_mode import enable_grad, inference_mode, no_grad, set_grad_enabled, set_multithreading_enabled


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
