# SPDX-License-Identifier: BSD-3-Clause
"""What all optimizers have in common."""

from .. import Tensor as _Tensor, _C, device as _device, dtype as _dtype
from .._C._optim import Optimizer, required

from .._C._optim import (
    register_optimizer_step_post_hook,
    register_optimizer_step_pre_hook,
)


DeviceDict = dict[_device | None, _Tensor]
DeviceDtypeDict = dict[tuple[_device, _dtype] | None, _Tensor]


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
