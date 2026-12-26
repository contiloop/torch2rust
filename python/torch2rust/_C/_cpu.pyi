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
from collections.abc import Mapping

@final
class Stream:
    def __new__(cls, priority: _int=-1) -> Self:
        ...
    def record_event(self, /) -> None:
        ...
    def wait_event(self, event) -> None:
        ...
    def wait_stream(self, stream) -> None:
        ...
@final
class Event:
    def query(self, /) -> _bool:
        ...
    def record(self, stream=None) -> None:
        ...
    def synchronize(self, /) -> None:
        ...
    def wait(self, stream=None) -> None:
        ...
@final
class StreamContext(AbstractContextManager):
    def __enter__(self, /):
        ...
    def __exit__(self, type: Any, value: Any, traceback: Any) -> None:
        ...
    def __new__(cls, stream) -> Self:
        ...
def is_available() -> _bool:
    ...
def device_count() -> _int:
    ...
def current_device() -> _str:
    ...
def current_stream(device: Device=None) -> Stream:
    ...
def synchronize(device: Device=None) -> None:
    ...
def set_device(device: Device) -> None:
    ...
def get_capabilities() -> Mapping[_str, Any]:
    ...
