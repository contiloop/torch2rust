# SPDX-License-Identifier: BSD-3-Clause
"""Neural networks: the class ``Module``, layers, losses, and the functions behind them."""

from .. import _C
from .modules.padding import (
    ConstantPad1d,
    ReflectionPad1d,
    ReplicationPad1d,
    CircularPad1d,
    ZeroPad1d,
    ConstantPad2d,
    ReflectionPad2d,
    ReplicationPad2d,
    CircularPad2d,
    ZeroPad2d,
    ConstantPad3d,
    ReflectionPad3d,
    ReplicationPad3d,
    CircularPad3d,
    ZeroPad3d,
)
from . import functional, init, modules, parameter, utils
from .modules import (
    AvgPool1d, MaxPool1d, AdaptiveAvgPool2d,
    AvgPool2d,
    BatchNorm1d,
    BatchNorm2d,
    BCEWithLogitsLoss,
    Conv1d,
    Conv2d,
    Conv3d,
    ConvTranspose1d,
    ConvTranspose2d,
    ConvTranspose3d,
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
    GRU, GRUCell, LSTM, LSTMCell, RNN, RNNBase, RNNCell, RNNCellBase,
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
    Upsample,
    UpsamplingBilinear2d,
    UpsamplingNearest2d,
)
from .parameter import Buffer, Parameter


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
