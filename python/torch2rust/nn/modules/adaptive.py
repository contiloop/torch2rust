# SPDX-License-Identifier: BSD-3-Clause
"""Adaptive softmax for frequency-ordered classes."""

from collections import namedtuple

from ... import Tensor
from ..._C._modules import AdaptiveLogSoftmaxWithLoss
from .container import ModuleList, Sequential
from .linear import Linear
from .module import Module

__all__ = ["AdaptiveLogSoftmaxWithLoss"]

_ASMoutput = namedtuple("_ASMoutput", ["output", "loss"])
