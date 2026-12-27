# SPDX-License-Identifier: BSD-3-Clause
"""Recurrent layers."""

from ... import _C, Tensor
from ..parameter import Parameter
from ..utils.rnn import PackedSequence
from .module import Module
from ..._C._modules import GRU, GRUCell, LSTM, LSTMCell, RNN, RNNBase, RNNCell, RNNCellBase, apply_permutation


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
