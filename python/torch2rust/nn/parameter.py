# SPDX-License-Identifier: BSD-3-Clause
"""The tensors that a module learns."""

from .. import _C
from .._C import Buffer, Parameter, UninitializedBuffer, UninitializedParameter, UninitializedTensorMixin, is_lazy


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
