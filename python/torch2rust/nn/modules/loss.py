# SPDX-License-Identifier: BSD-3-Clause
"""Losses."""

from ... import _C
from ..._C._modules import BCEWithLogitsLoss, CrossEntropyLoss, L1Loss, MSELoss, NLLLoss, _Loss, _WeightedLoss


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
