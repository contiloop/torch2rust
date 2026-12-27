# SPDX-License-Identifier: BSD-3-Clause
"""What all optimizers have in common."""

import typing as _typing
from collections.abc import Callable as _Callable

from .. import Tensor as _Tensor, _C, device as _device, dtype as _dtype
from .._C import RemovableHandle
from .._C._optim import Optimizer, required

from .._C._optim import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)


Args = tuple[_typing.Any, ...]
Kwargs = dict[str, _typing.Any]
StateDict = dict[str, _typing.Any]
Indices = list[int]
TensorListList = list[list[_Tensor | None]]
try:
    from typing import Self as _Self
except ImportError:  # Python 3.10
    try:
        from typing_extensions import Self as _Self
    except ImportError:
        _Self = Optimizer

Optimizer.OptimizerPreHook = _Callable[[_Self, Args, Kwargs], tuple[Args, Kwargs] | None]
Optimizer.OptimizerPostHook = _Callable[[_Self, Args, Kwargs], None]
DeviceDict = dict[_device | None, _Tensor]
DeviceDtypeDict = dict[tuple[_device, _dtype] | None, _Tensor]


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
