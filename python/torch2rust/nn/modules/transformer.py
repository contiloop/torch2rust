# SPDX-License-Identifier: BSD-3-Clause
"""Transformer layers and stacks."""

from ... import _C, Tensor
from .dropout import Dropout
from ..._C._modules import (
    Transformer,
    TransformerDecoder,
    TransformerDecoderLayer,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from .normalization import LayerNorm
from .linear import Linear
from .module import Module
from .container import ModuleList
from .activation import MultiheadAttention
from ..init import xavier_uniform_


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
