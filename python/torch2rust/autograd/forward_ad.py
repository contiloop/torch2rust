# SPDX-License-Identifier: BSD-3-Clause
"""Forward-mode automatic differentiation."""

from .._C._autograd import UnpackedDualTensor, dual_level, enter_dual_level, exit_dual_level, make_dual, unpack_dual
