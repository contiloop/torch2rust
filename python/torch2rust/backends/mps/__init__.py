# SPDX-License-Identifier: BSD-3-Clause
"""Whether the GPU of a Mac can be used."""

from ... import _C
from ..._C import _mps_is_built as is_built
from ..._C._mps import is_available, get_name, get_core_count, is_macos13_or_newer, is_macos_or_newer


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
