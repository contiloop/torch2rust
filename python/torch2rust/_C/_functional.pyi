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

def unique(input: Tensor, sorted: _bool=True, return_inverse: _bool=False, return_counts: _bool=False, dim: _int | None=None) -> Tensor | tuple[Tensor, ...]:
    ...
def unique_consecutive(input: Tensor, return_inverse: _bool=False, return_counts: _bool=False, dim: _int | None=None) -> Tensor | tuple[Tensor, ...]:
    ...
def norm(input: Tensor, p: _float | _str | None='fro', dim: _int | _size | None=None, keepdim: _bool=False, out: Tensor | None=None, dtype: _dtype | None=None) -> Tensor:
    ...
def unravel_index(indices: Tensor, shape: _int | Sequence[_int] | Size) -> tuple[Tensor, ...]:
    ...
def split(tensor: Tensor, split_size_or_sections: _int | list[_int], dim: _int=0) -> tuple[Tensor, ...]:
    ...
@overload
def meshgrid(*tensors: Tensor, indexing: _str | None=None) -> tuple[Tensor, ...]:
    ...
@overload
def meshgrid(tensors: Sequence[Tensor], *, indexing: _str | None=None) -> tuple[Tensor, ...]:
    ...
def cartesian_prod(*tensors: Tensor) -> Tensor:
    ...
def block_diag(*tensors):
    ...
def atleast_1d(*tensors):
    ...
def atleast_2d(*tensors):
    ...
def atleast_3d(*tensors):
    ...
def broadcast_shapes(*shapes):
    ...
def broadcast_tensors(*tensors):
    ...
def einsum(*args: Any) -> Tensor:
    ...
