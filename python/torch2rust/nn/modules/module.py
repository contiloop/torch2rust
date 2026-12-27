# SPDX-License-Identifier: BSD-3-Clause
"""What all modules can do."""

from ... import _C, Tensor, device, dtype
from ..._C._modules import Module, _IncompatibleKeys

from ..._C._modules import (
    register_module_backward_hook,
    register_module_buffer_registration_hook,
    register_module_forward_hook,
    register_module_forward_pre_hook,
    register_module_full_backward_hook,
    register_module_full_backward_pre_hook,
    register_module_module_registration_hook,
    register_module_parameter_registration_hook,
)
from ..parameter import Buffer, Parameter
from ..._C import RemovableHandle


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
