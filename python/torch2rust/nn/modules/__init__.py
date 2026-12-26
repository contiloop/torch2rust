# SPDX-License-Identifier: BSD-3-Clause
"""The layers and losses, in files with the names of those in PyTorch."""

from ... import _C
from . import activation, batchnorm, container, conv, dropout, flatten, linear, loss, module, normalization, pooling, sparse, transformer
from .activation import GELU, LeakyReLU, LogSoftmax, MultiheadAttention, ReLU, RReLU, Sigmoid, SiLU, Softmax, Tanh
from .batchnorm import BatchNorm1d, BatchNorm2d
from .container import ModuleDict, ModuleList, ParameterList, Sequential
from .conv import Conv1d, Conv2d
from .dropout import Dropout, Dropout1d, Dropout2d, Dropout3d, AlphaDropout, FeatureAlphaDropout
from .flatten import Flatten
from .linear import Identity, Linear
from .loss import BCEWithLogitsLoss, CrossEntropyLoss, L1Loss, MSELoss, NLLLoss
from .module import Module
from .normalization import GroupNorm, LayerNorm
from .pooling import AdaptiveAvgPool2d, AvgPool2d, MaxPool2d
from .sparse import Embedding
from .transformer import TransformerEncoder, TransformerEncoderLayer


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
