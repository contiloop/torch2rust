# SPDX-License-Identifier: BSD-3-Clause
"""Tools around the parameters of a model."""

from ... import _C
from . import clip_grad, rnn
from .clip_grad import clip_grad_norm_


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
