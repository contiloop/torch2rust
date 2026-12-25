# SPDX-License-Identifier: BSD-3-Clause
"""Limiting the length of the gradient."""

from ... import _C
from ..._C._nn_init import clip_grad_norm_


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
