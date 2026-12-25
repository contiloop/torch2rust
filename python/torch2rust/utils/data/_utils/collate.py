# SPDX-License-Identifier: BSD-3-Clause
"""Turning the items of a batch into tensors."""

from ...._C._data import (
    collate,
    collate_float_fn,
    collate_int_fn,
    collate_str_fn,
    collate_tensor_fn,
    default_collate,
    default_collate_fn_map,
    default_convert,
)
