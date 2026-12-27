# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
# mypy: disable-error-code="assignment,misc,overload-cannot-match,overload-overlap,override,type-arg,no-untyped-def"
import os
from builtins import (
    bool as _bool, bytes as _bytes, complex as _complex, float as _float, int as _int, object as _object, str as _str
)
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager
from types import EllipsisType
from typing import Any, Final, Literal, NamedTuple, NoReturn, Protocol, SupportsIndex, TypeAlias, TypeVar, overload

import numpy
from typing_extensions import Self, TypeGuard, TypeIs, disjoint_base, final

from torch2rust import return_types
from torch2rust._C import Generator, Size, Tensor, device as _device, dtype as _dtype, layout as _layout, memory_format
from torch2rust.types import Device, DeviceLikeType, FileLike, Number, _TensorOrOptionalTensors, _TensorOrTensors, _size

@final
class SDPBackend:
    ERROR: Final[SDPBackend]
    MATH: Final[SDPBackend]
    FLASH_ATTENTION: Final[SDPBackend]
    EFFICIENT_ATTENTION: Final[SDPBackend]
    CUDNN_ATTENTION: Final[SDPBackend]
    OVERRIDEABLE: Final[SDPBackend]
    __members__: dict[_str, SDPBackend]
    name: _str
    value: _int
    def __new__(cls, value: _int, /) -> Self: ...
    def __int__(self) -> _int: ...
    def __index__(self) -> _int: ...
@final
class SDPAParams:
    query: Tensor
    key: Tensor
    value: Tensor
    attn_mask: Tensor | None
    dropout: _float
    is_causal: _bool
    enable_gqa: _bool

    def __new__(cls, query: Tensor, key: Tensor, value: Tensor, attn_mask: Tensor | None, dropout: _float, is_causal: _bool, enable_gqa: _bool, /) -> Self:
        ...
_FLASH_ATTENTION_IMPLS: dict[_str, Callable[..., Any] | None]
_FLASH_ATTENTION_ACTIVE: tuple[_str, Any] | None
def sdpa_kernel(backends: list[SDPBackend] | SDPBackend, set_priority: _bool=False) -> AbstractContextManager[dict[Any, Any]]:
    ...
def can_use_flash_attention(params: SDPAParams, debug: _bool=False) -> _bool:
    ...
def can_use_efficient_attention(params: SDPAParams, debug: _bool=False) -> _bool:
    ...
def flash_sdp_enabled():
    ...
def enable_flash_sdp(enabled: _bool):
    ...
def math_sdp_enabled():
    ...
def enable_math_sdp(enabled: _bool):
    ...
def mem_efficient_sdp_enabled():
    ...
def enable_mem_efficient_sdp(enabled: _bool):
    ...
def cudnn_sdp_enabled():
    ...
def enable_cudnn_sdp(enabled: _bool):
    ...
def register_flash_attention_impl(impl: _str, *, register_fn: Callable[..., Any]) -> None:
    ...
def list_flash_attention_impls() -> list[_str]:
    ...
def activate_flash_attention_impl(impl: _str) -> None:
    ...
def current_flash_attention_impl() -> _str | None:
    ...
def restore_flash_attention_impl(_raise_warn: _bool=True) -> None:
    ...
