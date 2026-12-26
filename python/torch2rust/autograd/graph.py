# SPDX-License-Identifier: BSD-3-Clause
"""The nodes of the graph."""

from .. import _C
from .._C import Node, RemovableHandle
from .._C._autograd import (
    GradientEdge,
    allow_mutation_on_saved_tensors,
    disable_saved_tensors_hooks,
    get_gradient_edge,
    increment_version,
    register_multi_grad_hook,
    save_on_cpu,
    saved_tensors_hooks,
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
