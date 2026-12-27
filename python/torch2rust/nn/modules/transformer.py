# SPDX-License-Identifier: BSD-3-Clause
"""The encoder of a transformer."""

from ... import _C
from .dropout import Dropout
from ..._C._modules import TransformerEncoder, TransformerEncoderLayer


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
