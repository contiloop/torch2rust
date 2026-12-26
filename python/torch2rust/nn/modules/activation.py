# SPDX-License-Identifier: BSD-3-Clause
"""Activation functions and attention."""

from ... import _C
from ..._C._modules import GELU, LeakyReLU, LogSoftmax, MultiheadAttention, ReLU, RReLU, Sigmoid, SiLU, Softmax, Tanh
from ..init import xavier_normal_, xavier_uniform_


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
