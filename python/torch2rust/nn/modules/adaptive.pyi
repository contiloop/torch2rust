# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from torch2rust._C import Tensor as Tensor
from torch2rust._C._modules import AdaptiveLogSoftmaxWithLoss as AdaptiveLogSoftmaxWithLoss
from torch2rust._C._modules import Linear as Linear
from torch2rust._C._modules import Module as Module
from torch2rust._C._modules import ModuleList as ModuleList
from torch2rust._C._modules import Sequential as Sequential
__all__ = ['AdaptiveLogSoftmaxWithLoss']
class _ASMoutput(_NamedTuple):
    output: Tensor
    loss: Tensor
from collections import namedtuple as namedtuple
from typing import NamedTuple as _NamedTuple
