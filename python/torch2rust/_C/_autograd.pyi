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

class UnpackedDualTensor(NamedTuple):
    primal: Tensor
    tangent: Tensor | None
class dual_level(AbstractContextManager[_int]):

    def clone(self) -> Self:
        ...

    def __call__(self, function: Callable[..., Any]) -> Callable[..., Any]:
        ...

    def __enter__(self) -> _int:
        ...

    def __exit__(self, *args: Any) -> None:
        ...
def make_dual(tensor: Tensor, tangent: Tensor, *, level: _int | None=None) -> Tensor:
    ...
def unpack_dual(tensor: Tensor, *, level: _int | None=None) -> UnpackedDualTensor:
    ...
def enter_dual_level() -> _int:
    ...
def exit_dual_level(*, level: _int | None=None) -> None:
    ...
class saved_tensors_hooks(AbstractContextManager[None]):

    def __init__(self, pack_hook: Callable[[Tensor], Any], unpack_hook: Callable[[Any], Tensor]) -> None:
        ...
class disable_saved_tensors_hooks(AbstractContextManager[None]):

    def __init__(self, error_message: _str) -> None:
        ...
class save_on_cpu(AbstractContextManager[None]):

    def __init__(self, pin_memory: _bool=False, device_type: _str='cuda') -> None:
        ...
class allow_mutation_on_saved_tensors(AbstractContextManager[Any]):
    ...
class GradientEdge(NamedTuple):
    node: Any
    output_nr: _int
    ownership_token: Any = None
def register_multi_grad_hook(tensors: Sequence[Tensor], fn: Callable[..., Any], *, mode: _str='all') -> Any:
    ...
def get_gradient_edge(tensor: Tensor) -> GradientEdge:
    ...
def increment_version(tensor: Tensor | Iterable[Tensor]) -> None:
    ...
class FunctionCtx:
    needs_input_grad: tuple[_bool, ...]
    saved_tensors: tuple[Tensor, ...]

    def save_for_backward(self, *tensors: Tensor | None) -> None:
        ...

    def save_for_forward(self, *tensors: Tensor | None) -> None:
        ...

    def mark_dirty(self, *inputs: Tensor) -> None:
        ...

    def mark_non_differentiable(self, *outputs: Tensor) -> None:
        ...

    def set_materialize_grads(self, value: _bool) -> None:
        ...
class Function(FunctionCtx):
    generate_vmap_rule: _bool

    @classmethod
    def apply(cls, *args: Any, **kwargs: Any) -> Any:
        ...
def once_differentiable(fn_: Callable[..., Any]) -> Callable[..., Any]:
    ...
def backward(tensors: _TensorOrTensors, grad_tensors: _TensorOrOptionalTensors | None=None, retain_graph: _bool | None=None, create_graph: _bool=False, grad_variables: _TensorOrOptionalTensors | None=None, inputs: _TensorOrTensors | None=None) -> None:
    ...
def grad(outputs: _TensorOrTensors, inputs: _TensorOrTensors, grad_outputs: _TensorOrOptionalTensors | None=None, retain_graph: _bool | None=None, create_graph: _bool=False, only_inputs: _bool=True, allow_unused: _bool | None=None, is_grads_batched: _bool=False, materialize_grads: _bool=False) -> tuple[Tensor, ...]:
    ...
