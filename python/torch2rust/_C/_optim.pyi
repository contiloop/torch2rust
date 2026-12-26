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

from collections import OrderedDict
from torch2rust._C import Parameter, RemovableHandle
_params_t: TypeAlias = Iterable[Tensor] | Iterable[dict[_str, Any]] | Iterable[tuple[_str, Tensor]]
_StateDict: TypeAlias = dict[_str, Any]
_PreHook: TypeAlias = Callable[[Any, tuple[Any, ...], dict[_str, Any]], tuple[tuple[Any, ...], dict[_str, Any]] | None]
_PostHook: TypeAlias = Callable[[Any, tuple[Any, ...], dict[_str, Any]], None]
GlobalOptimizerPreHook: TypeAlias = _PreHook
GlobalOptimizerPostHook: TypeAlias = _PostHook

def register_optimizer_step_pre_hook(hook: GlobalOptimizerPreHook) -> RemovableHandle:
    ...
def register_optimizer_step_post_hook(hook: GlobalOptimizerPostHook) -> RemovableHandle:
    ...
class Optimizer:
    _optimizer_step_pre_hooks: dict[_int, _PreHook]
    _optimizer_step_post_hooks: dict[_int, _PostHook]
    _optimizer_state_dict_pre_hooks: OrderedDict[_int, Callable[[Optimizer], None]]
    _optimizer_state_dict_post_hooks: OrderedDict[_int, Callable[[Optimizer, _StateDict], _StateDict | None]]
    _optimizer_load_state_dict_pre_hooks: OrderedDict[_int, Callable[[Optimizer, _StateDict], _StateDict | None]]
    _optimizer_load_state_dict_post_hooks: OrderedDict[_int, Callable[[Optimizer], None]]
    defaults: dict[_str, Any]
    state: dict[Tensor, Any]
    param_groups: list[dict[_str, Any]]
    def __init__(self, params: _params_t, defaults: dict[_str, Any]) -> None:
        ...
    def __repr__(self) -> _str:
        ...
    def __setstate__(self, state: dict[_str, Any]) -> None:
        ...
    def add_param_group(self, param_group: dict[_str, Any]) -> None:
        ...
    def load_state_dict(self, state_dict: _StateDict) -> None:
        ...
    def register_load_state_dict_post_hook(self, hook: Callable[[Optimizer], None], prepend: _bool=False) -> RemovableHandle:
        ...
    def register_load_state_dict_pre_hook(self, hook: Callable[[Optimizer, _StateDict], _StateDict | None], prepend: _bool=False) -> RemovableHandle:
        ...
    def register_state_dict_post_hook(self, hook: Callable[[Optimizer, _StateDict], _StateDict | None], prepend: _bool=False) -> RemovableHandle:
        ...
    def register_state_dict_pre_hook(self, hook: Callable[[Optimizer], None], prepend: _bool=False) -> RemovableHandle:
        ...
    def register_step_post_hook(self, hook: _PostHook) -> RemovableHandle:
        ...
    def register_step_pre_hook(self, hook: _PreHook) -> RemovableHandle:
        ...
    def state_dict(self) -> _StateDict:
        ...
    @overload
    def step(self, closure: None=None) -> None:
        ...
    @overload
    def step(self, closure: Callable[[], _float]) -> _float:
        ...
    def zero_grad(self, set_to_none: _bool=True) -> None:
        ...
required: Any
class SGD(Optimizer):
    @overload
    @overload
    def step(self, closure: None=None) -> None:
        ...
    @overload
    @overload
    def step(self, closure: Callable[[], _float]) -> _float:
        ...
    def __init__(self, params: _params_t, lr: _float | Tensor=0.001, momentum: _float=0, dampening: _float=0, weight_decay: _float | Tensor=0, nesterov: _bool=False, *, maximize: _bool=False, foreach: _bool | None=None, differentiable: _bool=False, fused: _bool | None=None) -> None:
        ...
    def __setstate__(self, state):
        ...
class Adam(Optimizer):
    @overload
    @overload
    def step(self, closure: None=None) -> None:
        ...
    @overload
    @overload
    def step(self, closure: Callable[[], _float]) -> _float:
        ...
    def __init__(self, params: _params_t, lr: _float | Tensor=0.001, betas: tuple[_float | Tensor, _float | Tensor]=(0.9, 0.999), eps: _float=1e-08, weight_decay: _float=0, amsgrad: _bool=False, *, foreach: _bool | None=None, maximize: _bool=False, capturable: _bool=False, differentiable: _bool=False, fused: _bool | None=None, decoupled_weight_decay: _bool=False) -> None:
        ...
    def __setstate__(self, state):
        ...
class AdamW(Adam):
    @overload
    @overload
    def step(self, closure: None=None) -> None:
        ...
    @overload
    @overload
    def step(self, closure: Callable[[], _float]) -> _float:
        ...
    def __init__(self, params: _params_t, lr: _float | Tensor=0.001, betas: tuple[_float | Tensor, _float | Tensor]=(0.9, 0.999), eps: _float=1e-08, weight_decay: _float=0.01, amsgrad: _bool=False, *, maximize: _bool=False, foreach: _bool | None=None, capturable: _bool=False, differentiable: _bool=False, fused: _bool | None=None) -> None:
        ...
    def __setstate__(self, state):
        ...
