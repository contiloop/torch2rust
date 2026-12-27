# SPDX-License-Identifier: BSD-3-Clause
"""The optimizer ``AdamW``."""

from .. import Tensor, _C
from .._C._optim import AdamW, adamw
from .adam import Adam, adam


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
