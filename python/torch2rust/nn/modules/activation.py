# SPDX-License-Identifier: BSD-3-Clause
"""Activation functions and attention."""

from ... import _C
from ..._C._modules import GELU, LeakyReLU, LogSoftmax, MultiheadAttention, ReLU, Sigmoid, SiLU, Softmax, Tanh


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
