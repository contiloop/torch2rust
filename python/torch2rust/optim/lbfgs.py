# SPDX-License-Identifier: BSD-3-Clause
"""Limited-memory BFGS."""

from .. import Tensor
from .._C._optim import LBFGS, Optimizer

__all__ = ["LBFGS"]
