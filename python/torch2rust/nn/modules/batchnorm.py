# SPDX-License-Identifier: BSD-3-Clause
"""Batch normalization."""

from ... import _C, Tensor
from ..._C._modules import BatchNorm1d, BatchNorm2d, BatchNorm3d, LazyBatchNorm1d, LazyBatchNorm2d, LazyBatchNorm3d, _BatchNorm, _NormBase
from ..parameter import UninitializedBuffer, UninitializedParameter
from .lazy import LazyModuleMixin
from .module import Module
from ..parameter import Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
