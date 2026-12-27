# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
Args = tuple[_Any, ...]
from torch2rust._C import RemovableHandle as RemovableHandle
from torch2rust._C import Tensor as _Tensor
from torch2rust._C import device as _device
from torch2rust._C import dtype as _dtype
from torch2rust._C._optim import Optimizer as Optimizer
from torch2rust._C._optim import register_optimizer_step_post_hook as register_optimizer_step_post_hook
from torch2rust._C._optim import register_optimizer_step_pre_hook as register_optimizer_step_pre_hook
from torch2rust._C._optim import required as required
DeviceDict = dict[_device | None, _Tensor]
DeviceDtypeDict = dict[tuple[_device, _dtype] | None, _Tensor]
Indices = list[int]
Kwargs = dict[str, _Any]
StateDict = dict[str, _Any]
TensorListList = list[list[_Tensor | None]]
from typing import Any as _Any
