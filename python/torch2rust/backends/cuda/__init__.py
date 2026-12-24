# SPDX-License-Identifier: BSD-3-Clause
"""Whether the experiment with GPUs of NVIDIA is compiled in."""

from ... import _C
from ..._C import _cuda_is_built as is_built


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
