# SPDX-License-Identifier: BSD-3-Clause
"""Whether the experiment with GPUs of NVIDIA is compiled in."""

from ... import _C
from ..._C._attention import (
    SDPAParams,
    SDPBackend,
    can_use_efficient_attention,
    can_use_flash_attention,
    cudnn_sdp_enabled,
    enable_cudnn_sdp,
    enable_flash_sdp,
    enable_math_sdp,
    enable_mem_efficient_sdp,
    flash_sdp_enabled,
    math_sdp_enabled,
    mem_efficient_sdp_enabled,
)
from ..._C import _cuda_is_built as is_built


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
