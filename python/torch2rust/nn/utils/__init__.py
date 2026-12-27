# SPDX-License-Identifier: BSD-3-Clause
"""Tools around the parameters of a model."""

from ... import _C
from . import clip_grad, rnn
from .clip_grad import (
    _clip_grads_with_norm_ as clip_grads_with_norm_,
    _get_total_norm as get_total_norm,
    clip_grad_norm,
    clip_grad_norm_,
    clip_grad_value_,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
