# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
from . import event as event
from torch2rust._C import Tensor as Tensor
from torch2rust._C._mps import Event as Event
from torch2rust._C._mps import current_allocated_memory as current_allocated_memory
from torch2rust._C._mps import device_count as device_count
from torch2rust._C._mps import driver_allocated_memory as driver_allocated_memory
from torch2rust._C._mps import empty_cache as empty_cache
from torch2rust._C._mps import get_rng_state as get_rng_state
from torch2rust._C._mps import is_available as is_available
from torch2rust._C._mps import manual_seed as manual_seed
from torch2rust._C._mps import recommended_max_memory as recommended_max_memory
from torch2rust._C._mps import seed as seed
from torch2rust._C._mps import set_per_process_memory_fraction as set_per_process_memory_fraction
from torch2rust._C._mps import set_rng_state as set_rng_state
from torch2rust._C._mps import synchronize as synchronize
