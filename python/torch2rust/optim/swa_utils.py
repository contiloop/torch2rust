# SPDX-License-Identifier: BSD-3-Clause
"""Stochastic Weight Averaging utilities."""

from .. import Tensor, _C
from ..nn import Module
from .lr_scheduler import LRScheduler
from .._C._optim import (
    AveragedModel,
    update_bn,
    SWALR,
    get_ema_multi_avg_fn,
    get_swa_multi_avg_fn,
    get_ema_avg_fn,
    get_swa_avg_fn,
)

__all__ = [
    "AveragedModel",
    "update_bn",
    "SWALR",
    "get_ema_multi_avg_fn",
    "get_swa_multi_avg_fn",
    "get_ema_avg_fn",
    "get_swa_avg_fn",
]


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
