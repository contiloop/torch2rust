# SPDX-License-Identifier: BSD-3-Clause
"""Adaptive softmax for frequency-ordered classes."""

from collections import namedtuple

from ..._C._modules import AdaptiveLogSoftmaxWithLoss

__all__ = ["AdaptiveLogSoftmaxWithLoss"]

_ASMoutput = namedtuple("_ASMoutput", ["output", "loss"])
