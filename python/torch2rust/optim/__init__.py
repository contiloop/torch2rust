# SPDX-License-Identifier: BSD-3-Clause
"""Optimizers, which update the parameters of a model with their gradients."""

from .. import _C
from . import _adafactor, _muon, lbfgs, lr_scheduler, optimizer, swa_utils
from .._C._optim import ASGD, LBFGS, SGD, Adadelta, Adafactor, Muon, Adagrad, Adam, AdamW, Adamax, NAdam, Optimizer, RAdam, RMSprop, Rprop


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
