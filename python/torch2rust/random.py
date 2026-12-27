# SPDX-License-Identifier: BSD-3-Clause
# Python bindings for torch/random.py. The Rust port is in torch2rust-aten/src/random.rs.
"""The default generator of random numbers."""

import contextlib
import warnings

from . import _C
from ._C import (
    default_generator,
    get_rng_state,
    initial_seed,
    manual_seed,
    seed,
    set_rng_state,
)

_fork_rng_warned_already = False


@contextlib.contextmanager
def fork_rng(
    devices=None,
    enabled=True,
    _caller="fork_rng",
    _devices_kw="devices",
    device_type="cuda",
):
    """Forks the RNG, so that when you return, the RNG is reset to the previous state."""
    import torch2rust as torch

    if device_type == "meta":
        yield
        return

    device_type = torch.device(device_type).type
    device_mod = getattr(torch, device_type, None)
    if device_mod is None:
        raise RuntimeError(
            f"torch has no module of `{device_type}`, you should register "
            + "a module by `torch._register_device_module`."
        )
    global _fork_rng_warned_already

    if not enabled:
        yield
        return

    if devices is None:
        num_devices = device_mod.device_count()
        if num_devices > 1 and not _fork_rng_warned_already:
            message = (
                f"{device_type.upper()} reports that you have {num_devices} available devices, and "
                f"you have used {_caller} without explicitly specifying which devices are being used."
            )
            warnings.warn(message, stacklevel=2)
            _fork_rng_warned_already = True
        devices = list(range(num_devices))
    else:
        devices = list(devices)

    cpu_rng_state = get_rng_state()
    device_rng_states = [device_mod.get_rng_state(device) for device in devices]

    try:
        yield
    finally:
        set_rng_state(cpu_rng_state)
        for device, device_rng_state in zip(devices, device_rng_states):
            device_mod.set_rng_state(device_rng_state, device)


def thread_safe_generator():
    """Returns a thread-safe generator in DataLoader thread workers, or None otherwise."""
    from .utils.data import get_worker_info

    worker = get_worker_info()
    if worker is not None and worker.worker_method == "thread" and worker.rng is not None:
        return worker.rng.torch_generator
    return None


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
