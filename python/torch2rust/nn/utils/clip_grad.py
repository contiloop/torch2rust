# SPDX-License-Identifier: BSD-3-Clause
"""Limiting the length of the gradient."""

from ... import Tensor, _C
from ..._C._nn_init import (
    _clip_grads_with_norm_,
    _get_total_norm,
    clip_grad_norm,
    clip_grad_norm_,
    clip_grad_value_,
)

__all__ = ["clip_grad_norm", "clip_grad_norm_", "clip_grad_value_"]


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
