# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from torch2rust._C._attention import SDPAParams as SDPAParams
from torch2rust._C._attention import SDPBackend as SDPBackend
from torch2rust._C._attention import activate_flash_attention_impl as activate_flash_attention_impl
from torch2rust._C._attention import can_use_efficient_attention as can_use_efficient_attention
from torch2rust._C._attention import can_use_flash_attention as can_use_flash_attention
from torch2rust._C._attention import current_flash_attention_impl as current_flash_attention_impl
from torch2rust._C._attention import list_flash_attention_impls as list_flash_attention_impls
from torch2rust._C._attention import register_flash_attention_impl as register_flash_attention_impl
from torch2rust._C._attention import restore_flash_attention_impl as restore_flash_attention_impl
from torch2rust._C._attention import sdpa_kernel as sdpa_kernel
WARN_FOR_UNFUSED_KERNELS: bool
__all__ = ['SDPBackend', 'sdpa_kernel', 'WARN_FOR_UNFUSED_KERNELS', 'register_flash_attention_impl', 'activate_flash_attention_impl', 'list_flash_attention_impls', 'current_flash_attention_impl', 'restore_flash_attention_impl']
