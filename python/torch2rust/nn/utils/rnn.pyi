# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from torch2rust._C._modules import pack_padded_sequence as pack_padded_sequence
from torch2rust._C._modules import pad_packed_sequence as pad_packed_sequence
from torch2rust._C._modules import pad_sequence as pad_sequence
from torch2rust import Tensor
from typing import NamedTuple as _NamedTuple
class PackedSequence(_NamedTuple):
    data: Tensor
    batch_sizes: Tensor
    sorted_indices: Tensor | None = None
    unsorted_indices: Tensor | None = None
