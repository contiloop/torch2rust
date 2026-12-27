# SPDX-License-Identifier: BSD-3-Clause
"""Functions of ``torch`` that do more than one operator."""

from . import _C
from ._C._VariableFunctions import istft as istft, stft as stft
from ._C._functional import atleast_1d, atleast_2d, atleast_3d, broadcast_shapes, broadcast_tensors, block_diag, cartesian_prod, cdist, chain_matmul, lu, meshgrid, einsum, norm, pca_lowrank, svd_lowrank, tensordot, split, unique, unique_consecutive, unravel_index


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
