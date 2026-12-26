# SPDX-License-Identifier: BSD-3-Clause
"""Synchronous CPU operations."""
from types import MappingProxyType
from .. import _C
from .._C._cpu import (
    Event, Stream, StreamContext, current_device, current_stream, device_count,
    get_capabilities, is_available, set_device, synchronize,
)
from .._C._cpu import is_available as is_initialized
from .._C._cpu import StreamContext as stream

_current_stream = Stream()


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
