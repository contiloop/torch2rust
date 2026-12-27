# SPDX-License-Identifier: BSD-3-Clause
"""Variable-length sequences for recurrent layers."""

from collections import namedtuple as _namedtuple

from ... import _C
from ..._C._modules import pack_padded_sequence, pad_packed_sequence, pad_sequence

PackedSequence = _namedtuple(
    "PackedSequence", ("data", "batch_sizes", "sorted_indices", "unsorted_indices"), defaults=(None, None)
)


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
