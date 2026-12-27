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

_NonlinearityType: TypeAlias = Literal["linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d",
    "conv_transpose3d", "sigmoid", "tanh", "relu", "leaky_relu", "selu"]
_FanMode: TypeAlias = Literal["fan_in", "fan_out"]
_tensor_or_tensors: TypeAlias = Tensor | Iterable[Tensor]

def uniform_(tensor: Tensor, a: _float=0.0, b: _float=1.0, generator: Generator | None=None) -> Tensor:
    ...
def normal_(tensor: Tensor, mean: _float=0.0, std: _float=1.0, generator: Generator | None=None) -> Tensor:
    ...
def orthogonal_(tensor: Tensor, gain: _float=1, generator: Generator | None=None) -> Tensor:
    ...
def xavier_uniform_(tensor: Tensor, gain: _float=1.0, generator: Generator | None=None) -> Tensor:
    ...
def xavier_normal_(tensor: Tensor, gain: _float=1.0, generator: Generator | None=None) -> Tensor:
    ...
def kaiming_uniform_(tensor: Tensor, a: _float=0, mode: _FanMode='fan_in', nonlinearity: _NonlinearityType='leaky_relu', generator: Generator | None=None) -> Tensor:
    ...
def kaiming_normal_(tensor: Tensor, a: _float=0, mode: _FanMode='fan_in', nonlinearity: _NonlinearityType='leaky_relu', generator: Generator | None=None) -> Tensor:
    ...
def constant_(tensor: Tensor, val: _float) -> Tensor:
    ...
def ones_(tensor: Tensor) -> Tensor:
    ...
def zeros_(tensor: Tensor) -> Tensor:
    ...
def eye_(tensor: Tensor) -> Tensor:
    ...
def dirac_(tensor: Tensor, groups: _int=1) -> Tensor:
    ...
def sparse_(tensor: Tensor, sparsity: _float, std: _float=0.01, generator: Generator | None=None) -> Tensor:
    ...
def trunc_normal_(tensor: Tensor, mean: _float=0.0, std: _float=1.0, a: _float=-2.0, b: _float=2.0, generator: Generator | None=None) -> Tensor:
    ...
def calculate_gain(nonlinearity: _NonlinearityType, param: _int | _float | None=None) -> _float:
    ...
def _calculate_fan_in_and_fan_out(tensor: Tensor) -> tuple[_int, _int]:
    ...
def clip_grad_norm_(parameters: _tensor_or_tensors, max_norm: _float, norm_type: _float=2.0, error_if_nonfinite: _bool=False, foreach: _bool | None=None) -> Tensor:
    ...
