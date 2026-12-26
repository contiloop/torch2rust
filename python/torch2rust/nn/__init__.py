# SPDX-License-Identifier: BSD-3-Clause
"""Neural networks: the class ``Module``, layers, losses, and the functions behind them."""

from .. import _C
from . import functional, init, modules, parameter, utils
from .modules import (
    AdaptiveAvgPool2d,
    AvgPool2d,
    BatchNorm1d,
    BatchNorm2d,
    BCEWithLogitsLoss,
    Conv1d,
    Conv2d,
    CrossEntropyLoss,
    Dropout,
    Dropout1d,
    Dropout2d,
    Dropout3d,
    AlphaDropout,
    FeatureAlphaDropout,

    Embedding,
    Flatten,
    GELU,
    GroupNorm,
    Identity,
    L1Loss,
    LayerNorm,
    LeakyReLU,
    Linear,
    LogSoftmax,
    MaxPool2d,
    Module,
    ModuleDict,
    ModuleList,
    MSELoss,
    MultiheadAttention,
    NLLLoss,
    ParameterList,
    ReLU,
    RReLU,
    Sequential,
    Sigmoid,
    SiLU,
    Softmax,
    Tanh,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from .parameter import Buffer, Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
