# SPDX-License-Identifier: BSD-3-Clause
"""Transformer layers and stacks."""

from ... import _C
from .dropout import Dropout
from ..._C._modules import (
    Transformer,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
