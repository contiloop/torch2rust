# SPDX-License-Identifier: BSD-3-Clause
"""Backend selection for scaled dot product attention."""

from ... import _C
from ..._C import _attention as _registry
from ..._C._attention import (
    SDPAParams,
    SDPBackend,
    activate_flash_attention_impl,
    can_use_efficient_attention,
    can_use_flash_attention,
    current_flash_attention_impl,
    list_flash_attention_impls,
    register_flash_attention_impl,
    restore_flash_attention_impl,
    sdpa_kernel,
)

WARN_FOR_UNFUSED_KERNELS = False
__all__ = [
    "SDPBackend",
    "sdpa_kernel",
    "WARN_FOR_UNFUSED_KERNELS",
    "register_flash_attention_impl",
    "activate_flash_attention_impl",
    "list_flash_attention_impls",
    "current_flash_attention_impl",
    "restore_flash_attention_impl",
]


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
