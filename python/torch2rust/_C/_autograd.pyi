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

def backward(tensors: _TensorOrTensors, grad_tensors: _TensorOrOptionalTensors | None=None, retain_graph: _bool | None=None, create_graph: _bool=False, grad_variables: _TensorOrOptionalTensors | None=None, inputs: _TensorOrTensors | None=None) -> None:
    ...
def grad(outputs: _TensorOrTensors, inputs: _TensorOrTensors, grad_outputs: _TensorOrOptionalTensors | None=None, retain_graph: _bool | None=None, create_graph: _bool=False, only_inputs: _bool=True, allow_unused: _bool | None=None, is_grads_batched: _bool=False, materialize_grads: _bool=False) -> tuple[Tensor, ...]:
    ...
