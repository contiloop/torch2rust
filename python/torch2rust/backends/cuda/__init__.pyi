# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from torch2rust._C import _cuda_is_built as is_built
from torch2rust._C._attention import SDPAParams as SDPAParams
from torch2rust._C._attention import SDPBackend as SDPBackend
from torch2rust._C._attention import can_use_efficient_attention as can_use_efficient_attention
from torch2rust._C._attention import can_use_flash_attention as can_use_flash_attention
from torch2rust._C._attention import cudnn_sdp_enabled as cudnn_sdp_enabled
from torch2rust._C._attention import enable_cudnn_sdp as enable_cudnn_sdp
from torch2rust._C._attention import enable_flash_sdp as enable_flash_sdp
from torch2rust._C._attention import enable_math_sdp as enable_math_sdp
from torch2rust._C._attention import enable_mem_efficient_sdp as enable_mem_efficient_sdp
from torch2rust._C._attention import flash_sdp_enabled as flash_sdp_enabled
from torch2rust._C._attention import math_sdp_enabled as math_sdp_enabled
from torch2rust._C._attention import mem_efficient_sdp_enabled as mem_efficient_sdp_enabled
