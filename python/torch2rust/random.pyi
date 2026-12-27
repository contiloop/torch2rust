# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
def fork_rng(devices: _Iterable[int] | None = None, enabled: bool = True, _caller: str = ..., _devices_kw: str = ..., device_type: str = ...) -> _Context[None]: ...
def thread_safe_generator() -> _Generator | None: ...
from collections.abc import Iterable as _Iterable
from torch2rust._C import Generator as _Generator
from torch2rust._C import default_generator as default_generator
from torch2rust._C import get_rng_state as get_rng_state
from torch2rust._C import initial_seed as initial_seed
from torch2rust._C import manual_seed as manual_seed
from torch2rust._C import seed as seed
from torch2rust._C import set_rng_state as set_rng_state
from contextlib import AbstractContextManager as _Context
