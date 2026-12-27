# SPDX-License-Identifier: BSD-3-Clause
"""PyTorch 2.12.1 in pure Rust.

``import torch2rust as torch`` stands where ``import torch`` stood. Everything is implemented in the native
module ``torch2rust._C``; the Python files only say where each name is.
"""

import sys as _sys
from math import e, inf, nan, pi

from . import _C
from ._C import (
    Generator,
    NotInTorch2rust,
    AcceleratorError,
    OutOfMemoryError,
    Size,
    Tensor,
    UntypedStorage,
    __version__,
    can_cast,
    default_generator,
    device,
    dtype,
    enable_grad,
    finfo,
    get_default_dtype,
    get_float32_matmul_precision,
    get_default_device,
    get_device,
    get_device_module,
    get_num_threads,
    get_rng_state,
    iinfo,
    inference_mode,
    initial_seed,
    is_complex,
    is_floating_point,
    is_grad_enabled,
    is_warn_always_enabled,
    is_inference,
    is_anomaly_enabled,
    is_anomaly_check_nan_enabled,
    set_anomaly_enabled,
    is_inference_mode_enabled,
    gradient,
    is_storage,
    is_tensor,
    layout,
    load,
    manual_seed,
    memory_format,
    no_grad,
    promote_types,
    save,
    seed,
    set_default_dtype,
    set_float32_matmul_precision,
    set_default_device,
    set_warn_always,
    set_grad_enabled,
    set_num_threads,
    set_printoptions,
    set_rng_state,
    typename,
)

newaxis = None

# The objects that stand for data types, layouts and memory formats.
for _name, _value in vars(_C).items():
    if isinstance(_value, (dtype, layout, memory_format)):
        globals()[_name] = _value

# The operators, which come from `native_functions.yaml`.
for _name, _value in vars(_C._VariableFunctions).items():
    if not _name.startswith("__") and _name != "unique_dim":
        globals()[_name] = _value

del _name, _value

from .functional import atleast_1d, atleast_2d, atleast_3d, broadcast_shapes, broadcast_tensors, block_diag, cartesian_prod, cdist, chain_matmul, lu, meshgrid, einsum, norm, pca_lowrank, svd_lowrank, tensordot, split, unique, unique_consecutive, unravel_index  # noqa: E402

_sys.meta_path.append(_C._missing_modules)

# The names above are complete before the modules below use them.
from . import (  # noqa: E402
    _tensor_str,
    accelerator,
    cpu,
    autograd,
    backends,
    cuda,
    fft,
    functional,
    linalg,
    mps,
    nn,
    optim,
    quasirandom,
    random,
    return_types,
    safetensors,
    serialization,
    signal,
    special,
    types,
    utils,
)
from .nn.functional import cosine_similarity  # noqa: E402
from .random import thread_safe_generator  # noqa: E402


def __getattr__(name):
    raise _C._missing_attribute(__name__, name)
