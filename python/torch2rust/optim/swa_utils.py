# SPDX-License-Identifier: BSD-3-Clause
"""Stochastic Weight Averaging utilities."""

from .. import Tensor, _C
from ..nn import Module
from .lr_scheduler import LRScheduler
from .._C._optim import SWALR

__all__ = ["SWALR"]


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
