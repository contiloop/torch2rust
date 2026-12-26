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
@final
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
def vjp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]:
    ...
def jvp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]:
    ...
def vhp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]:
    ...
def hvp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]:
    ...
def jacobian(func: Callable[..., Any], inputs: Any, create_graph: _bool=False, strict: _bool=False, vectorize: _bool=False, strategy: _str='reverse-mode') -> Any:
    ...
def hessian(func: Callable[..., Any], inputs: Any, create_graph: _bool=False, strict: _bool=False, vectorize: _bool=False, outer_jacobian_strategy: _str='reverse-mode') -> Any:
    ...
@final
class saved_tensors_hooks(AbstractContextManager[None]):

    def __new__(cls, pack_hook: Callable[[Tensor], Any], unpack_hook: Callable[[Any], Tensor]) -> Self:
        ...
@final
class disable_saved_tensors_hooks(AbstractContextManager[None]):

    def __new__(cls, error_message: _str) -> Self:
        ...
@final
class save_on_cpu(AbstractContextManager[None]):

    def __new__(cls, pin_memory: _bool=False, device_type: _str='cuda') -> Self:
        ...
@final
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
class GradcheckError(RuntimeError):
    ...
def gradcheck(func: Callable[..., Any], inputs: Any, *, eps: _float=1e-06, atol: _float=1e-05, rtol: _float=0.001, raise_exception: _bool=True, nondet_tol: _float=0.0, check_undefined_grad: _bool=True, check_grad_dtypes: _bool=False, check_batched_grad: _bool=False, check_batched_forward_grad: _bool=False, check_forward_ad: _bool=False, check_backward_ad: _bool=True, fast_mode: _bool=False, masked: _bool | None=None) -> _bool:
    ...
def gradgradcheck(func: Callable[..., Any], inputs: Any, grad_outputs: Any=None, *, eps: _float=1e-06, atol: _float=1e-05, rtol: _float=0.001, gen_non_contig_grad_outputs: _bool=False, raise_exception: _bool=True, nondet_tol: _float=0.0, check_undefined_grad: _bool=True, check_grad_dtypes: _bool=False, check_batched_grad: _bool=False, check_fwd_over_rev: _bool=False, check_rev_over_rev: _bool=True, fast_mode: _bool=False, masked: _bool=False) -> _bool:
    ...
def checkpoint(function: Callable[..., Any], *args: Any, use_reentrant: _bool | None=None, preserve_rng_state: _bool=True, **kwargs: Any) -> Any:
    ...
def checkpoint_sequential(functions: Any, segments: _int, input: Tensor, use_reentrant: _bool | None=None, *, preserve_rng_state: _bool=True) -> Tensor:
    ...
def is_multithreading_enabled() -> _bool:
    ...
@final
class detect_anomaly(AbstractContextManager[None]):

    def __new__(cls, check_nan: _bool=True) -> Self:
        ...
@final
class set_detect_anomaly(AbstractContextManager[None]):

    def __new__(cls, mode: _bool, check_nan: _bool=True) -> Self:
        ...
@final
class set_multithreading_enabled(AbstractContextManager[None]):

    def __new__(cls, mode: _bool) -> Self:
        ...

    def clone(self) -> Self:
        ...
@disjoint_base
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
