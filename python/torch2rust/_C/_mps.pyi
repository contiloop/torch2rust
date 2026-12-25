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

def is_available() -> _bool:
    ...
def device_count() -> _int:
    ...
def synchronize() -> None:
    ...
def empty_cache() -> None:
    ...
def manual_seed(seed: _int) -> None:
    ...
def seed() -> None:
    ...
def get_rng_state(device: _int | _str | _device='mps') -> Tensor:
    ...
def set_rng_state(new_state: Tensor, device: _int | _str | _device='mps') -> None:
    ...
def current_allocated_memory() -> _int:
    ...
def driver_allocated_memory() -> _int:
    ...
def recommended_max_memory() -> _int:
    ...
