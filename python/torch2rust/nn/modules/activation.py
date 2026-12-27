# SPDX-License-Identifier: BSD-3-Clause
"""Activation functions and attention."""

from ... import Tensor, _C
from ..._C._modules import (
    CELU,
    ELU,
    GLU,
    Hardshrink,
    Hardsigmoid,
    Hardswish,
    Hardtanh,
    LogSigmoid,
    Mish,
    PReLU,
    ReLU6,
    SELU,
    Softmax2d,
    Softmin,
    Softplus,
    Softshrink,
    Softsign,
    Tanhshrink,
    Threshold,
    GELU,
    LeakyReLU,
    LogSoftmax,
    MultiheadAttention,
    ReLU,
    RReLU,
    Sigmoid,
    SiLU,
    Softmax,
    Tanh,
)
from ..init import constant_, xavier_normal_, xavier_uniform_
from ..parameter import Parameter
from .linear import NonDynamicallyQuantizableLinear
from .module import Module


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
