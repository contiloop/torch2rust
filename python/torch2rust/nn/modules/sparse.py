# SPDX-License-Identifier: BSD-3-Clause
"""Tables of vectors."""

from ..._C._modules import Embedding, EmbeddingBag
from ... import _C, Tensor
from .module import Module
from ..parameter import Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
