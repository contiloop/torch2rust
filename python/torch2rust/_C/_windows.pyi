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

def parse_kwargs(desc: _str) -> dict[_str, _str]:
    ...
def merge_dicts(*dicts: dict[Any, Any]) -> dict[Any, Any]:
    ...
common_args: dict[_str, _str]
factory_common_args: dict[_str, _str]
window_common_args: dict[_str, _str]
def bartlett(M: _int, *, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def cosine(M: _int, *, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def gaussian(M: _int, *, std: _float=1.0, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def exponential(M: _int, *, center: _float | None=None, tau: _float=1.0, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def kaiser(M: _int, *, beta: _float=12.0, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def general_hamming(M, *, alpha: _float=0.54, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def general_cosine(M, *, a: Iterable, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def hamming(M: _int, *, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def hann(M: _int, *, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def blackman(M: _int, *, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
def nuttall(M: _int, *, sym: _bool=True, dtype: _dtype | None=None, layout: _layout=..., device: _device | None=None, requires_grad: _bool=False) -> Tensor:
    ...
