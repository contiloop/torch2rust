# SPDX-License-Identifier: BSD-3-Clause
"""Writes the type hints of the package. With ``--check``, it says whether they are current, and lets
``stubtest`` of mypy compare them with the package.

The types come from PyTorch: from its own stubs, and where it has none from the annotations in its Python
files. The package says which names there are, and the documentation of each operator says which of its
overloads. So a program gets the hints that it gets from PyTorch, as far as the names exist here.

``cargo xtask python`` has to build the package before, and ``PYTHONPATH`` has to name its folder.
"""

import ast
import copy
import functools
import importlib.util
import inspect
import os
import re
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import torch2rust
from mypy.stubtest import _is_disjoint_base
from torch2rust import _C

PACKAGE = Path(__file__).resolve().parent.parent / "torch2rust"
TORCH = Path(importlib.util.find_spec("torch").origin).parent
SAFETENSORS = Path(importlib.util.find_spec("safetensors").origin).parent

# PyTorch leaves these operators out of its stubs, because `torch.functional` has other functions with their names.
HIDDEN = {
    "_VariableFunctions": {"einsum", "norm", "split"},
}

# --- Where PyTorch has the type of what

C_STUB, FUNCTIONS_STUB = TORCH / "_C/__init__.pyi", TORCH / "_C/_VariableFunctions.pyi"

NN_FILES = "module linear conv padding pooling batchnorm normalization sparse dropout flatten activation loss container transformer upsampling rnn distance adaptive instancenorm lazy fold pixelshuffle channelshuffle"
NN_FILES = NN_FILES.split()

# For the names of `_C` and its modules: the file of PyTorch, and the names.
SOURCES = {
    "_attention": {C_STUB: "_SDPAParams _SDPBackend", TORCH / "backends/cuda/__init__.py": "*"},
    "": {
        C_STUB: "dtype finfo iinfo layout memory_format device Size Generator TensorBase DisableTorchFunctionSubclass OutOfMemoryError AcceleratorError",
        FUNCTIONS_STUB: "is_floating_point is_complex is_inference get_default_dtype is_grad_enabled is_inference_mode_enabled "
        "promote_types can_cast get_num_threads",
        TORCH / "__init__.py": "is_tensor is_storage typename get_device_module get_default_device set_default_device set_default_dtype get_float32_matmul_precision set_float32_matmul_precision set_warn_always is_warn_always_enabled",
        TORCH / "nn/parameter.py": "UninitializedParameter UninitializedBuffer UninitializedTensorMixin is_lazy",
        TORCH / "random.py": "manual_seed seed initial_seed get_rng_state set_rng_state",
        TORCH / "_tensor_str.py": "get_printoptions set_printoptions",
        TORCH / "serialization.py": "load",
        TORCH / "autograd/grad_mode.py": "no_grad enable_grad set_grad_enabled inference_mode",
        TORCH / "autograd/graph.py": "Node",
        TORCH / "utils/hooks.py": "RemovableHandle",
    },
    "_VariableFunctions": {FUNCTIONS_STUB: "*"},
    "_nn": {TORCH / "_C/_nn.pyi": "*"},
    "_linalg": {},
    "_fft": {},
    "_special": {},
    "_windows": {TORCH / "signal/windows/windows.py": "*"},
    "_functional": {TORCH / "_lowrank.py": "svd_lowrank pca_lowrank", TORCH / "functional.py": "norm split einsum atleast_1d atleast_2d atleast_3d broadcast_shapes broadcast_tensors block_diag cartesian_prod unravel_index"},
    "_autograd": {TORCH / "autograd/__init__.py": "backward grad"},
    "_return_types": {TORCH / "return_types.pyi": "*"},
    "_cpu": {TORCH / "cpu/__init__.py": "*"},
    "_accelerator": {TORCH / "accelerator/__init__.py": "*", TORCH / "accelerator/memory.py": "*"},
    "_mps": {TORCH / "mps/__init__.py": "*", TORCH / "mps/event.py": "*", TORCH / "backends/mps/__init__.py": "get_name get_core_count is_macos13_or_newer is_macos_or_newer"},
    "_cuda": {TORCH / "cuda/__init__.py": "*", TORCH / "cuda/memory.py": "*", TORCH / "cuda/random.py": "*", TORCH / "cuda/streams.py": "*"},
    "_safetensors": {SAFETENSORS / "torch.py": "*"},
    "_modules": {
        path: "*"
        for path in (
            TORCH / "nn/common_types.py",
            TORCH / "nn/utils/rnn.py",
            *(TORCH / "nn/modules" / f"{name}.py" for name in NN_FILES),
        )
    },
    "_nn_functional": {TORCH / "_C/_nn.pyi": "softshrink softplus hardtanh_", FUNCTIONS_STUB: "adaptive_avg_pool1d cosine_similarity", TORCH / "nn/functional.pyi": "threshold fractional_max_pool2d fractional_max_pool3d max_pool1d max_pool2d max_pool3d adaptive_max_pool1d adaptive_max_pool2d adaptive_max_pool3d sigmoid tanh", TORCH / "nn/functional.py": "*"},
    "_nn_init": {TORCH / "nn/init.py": "*", TORCH / "nn/utils/clip_grad.py": "*"},
    "_nn_grad": {TORCH / "nn/grad.py": "*"},
    "_optim": {TORCH / "optim" / f"{name}.py": "*" for name in ("optimizer", "sgd", "adam", "adamw", "adadelta", "adagrad", "adamax", "_adafactor", "_muon", "lbfgs", "nadam", "radam", "asgd", "rprop", "rmsprop", "lr_scheduler", "swa_utils")},
    "_data": {
        TORCH / "utils/data" / f"{name}.py": "*"
        for name in ("dataset", "sampler", "dataloader", "_utils/collate", "_utils/worker")
    },
}

# What the types in these files refer to.
ALIASES = {
    "_attention": "",
    "_cpu": "from collections.abc import Mapping\n",
    "_accelerator": """
from collections import OrderedDict
_device_t: TypeAlias = Device
class _Stream(Protocol):
    @property
    def device(self) -> _device: ...
    def synchronize(self) -> None: ...
    def query(self) -> _bool: ...
""",
    "_cuda": """
class _CudaDeviceProperties(Protocol):
    name: _str
    major: _int
    minor: _int
    total_memory: _int
    multi_processor_count: _int

""",
    "_modules": """
from collections.abc import Mapping, ItemsView, KeysView, ValuesView
from collections import OrderedDict
from torch2rust._C import Parameter, RemovableHandle, UninitializedParameter
from torch2rust.nn.modules.adaptive import _ASMoutput
from torch2rust.nn.utils.rnn import PackedSequence
_grad_t: TypeAlias = tuple[Tensor, ...] | Tensor
_size_1_t: TypeAlias = _int | tuple[_int]
_ratio_2_t: TypeAlias = _float | tuple[_float, _float]
_ratio_3_t: TypeAlias = _float | tuple[_float, _float, _float]
_ratio_any_t: TypeAlias = _float | tuple[_float, ...]
_size_2_t: TypeAlias = _int | tuple[_int, _int]
_size_3_t: TypeAlias = _int | tuple[_int, _int, _int]
_size_4_t: TypeAlias = _int | tuple[_int, _int, _int, _int]
_size_6_t: TypeAlias = _int | tuple[_int, _int, _int, _int, _int, _int]
_size_2_opt_t: TypeAlias = _int | None | tuple[_int | None, _int | None]
_size_3_opt_t: TypeAlias = _int | None | tuple[_int | None, _int | None, _int | None]
_size_any_t: TypeAlias = _int | tuple[_int, ...]
_size_any_opt_t: TypeAlias = _int | None | tuple[_int | None, ...]
_shape_t: TypeAlias = _int | list[_int] | Size
_M = TypeVar("_M", bound=Module)
_Destination = TypeVar("_Destination", bound=dict[_str, Any])
""",
    "_optim": """
from collections import OrderedDict
from typing import SupportsFloat
from torch2rust._C._modules import Module
_ParamList: TypeAlias = tuple[Tensor, ...] | list[Tensor]
from torch2rust._C import Parameter, RemovableHandle
_params_t: TypeAlias = Iterable[Tensor] | Iterable[dict[_str, Any]] | Iterable[tuple[_str, Tensor]]
_StateDict: TypeAlias = dict[_str, Any]
_StepFn = TypeVar("_StepFn", bound=Callable[..., Any])
_PreHook: TypeAlias = Callable[[Any, tuple[Any, ...], dict[_str, Any]], tuple[tuple[Any, ...], dict[_str, Any]] | None]
_PostHook: TypeAlias = Callable[[Any, tuple[Any, ...], dict[_str, Any]], None]
""",
    "_nn_functional": """
_ratio_any_t: TypeAlias = _float | tuple[_float, ...]
class _BroadcastingList:
    def __getitem__(self, types: Any) -> None: ...
""",
    "_nn_init": """
_NonlinearityType: TypeAlias = Literal["linear", "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d",
    "conv_transpose3d", "sigmoid", "tanh", "relu", "leaky_relu", "selu"]
_FanMode: TypeAlias = Literal["fan_in", "fan_out"]
_tensor_or_tensors: TypeAlias = Tensor | Iterable[Tensor]
""",
    "_data": """
from collections.abc import Sized
from typing import Generic
_T = TypeVar("_T")
_T_co = TypeVar("_T_co", covariant=True)
_worker_init_fn_t: TypeAlias = Callable[[_int], None]
_collate_fn_t: TypeAlias = Callable[[list[Any]], Any]
""",
}

# What PyTorch has no type for, or what has another type here.
WRITTEN = {
    "_nn_functional": """
BroadcastingList1: _BroadcastingList
BroadcastingList2: _BroadcastingList
BroadcastingList3: _BroadcastingList
GRID_SAMPLE_INTERPOLATION_MODES: dict[_str, _int]
GRID_SAMPLE_PADDING_MODES: dict[_str, _int]
def logsigmoid(input: Tensor) -> Tensor: ...
""",
    "_windows": """
common_args: dict[_str, _str]
factory_common_args: dict[_str, _str]
window_common_args: dict[_str, _str]
def parse_kwargs(desc: _str) -> dict[_str, _str]: ...
def merge_dicts(*dicts: dict[Any, Any]) -> dict[Any, Any]: ...
""",
    "_attention": """
_FLASH_ATTENTION_IMPLS: dict[_str, Callable[..., Any] | None]
_FLASH_ATTENTION_ACTIVE: tuple[_str, Any] | None
def sdpa_kernel(backends: list[SDPBackend] | SDPBackend, set_priority: _bool = False) -> AbstractContextManager[dict[Any, Any]]: ...
def register_flash_attention_impl(impl: _str, *, register_fn: Callable[..., Any]) -> None: ...
def activate_flash_attention_impl(impl: _str) -> None: ...
def list_flash_attention_impls() -> list[_str]: ...
def current_flash_attention_impl() -> _str | None: ...
def restore_flash_attention_impl(_raise_warn: _bool = True) -> None: ...
""",
    "_VariableFunctions": """
def cdist(x1: Tensor, x2: Tensor, p: _float = 2, compute_mode: _int | None = None) -> Tensor: ...
def chain_matmul(matrices: Sequence[Tensor], *, out: Tensor | None = None) -> Tensor: ...
def tensordot(input: Tensor, other: Tensor, dims_self: _size, dims_other: _size, *, out: Tensor | None = None) -> Tensor: ...
def lobpcg(A: Tensor, k: _int | None = None, B: Tensor | None = None, X: Tensor | None = None,
    n: _int | None = None, iK: Tensor | None = None, niter: _int | None = None, tol: _float | None = None,
    largest: _bool | None = None, method: _str | None = None, tracker: Callable[[Any], None] | None = None,
    ortho_iparams: dict[_str, _int] | None = None, ortho_fparams: dict[_str, _float] | None = None,
    ortho_bparams: dict[_str, _bool] | None = None) -> tuple[Tensor, Tensor]: ...
def eig(self: Tensor, eigenvectors: _bool = False, *, e: Any = None, v: Any = None) -> NoReturn: ...
def symeig(input: Tensor, eigenvectors: _bool = False, upper: _bool = True, *, out: Any = None) -> NoReturn: ...
def solve(input: Tensor, A: Tensor, *, out: Any = None) -> NoReturn: ...
def lstsq(input: Tensor, A: Tensor, *, out: Any = None) -> NoReturn: ...
def matrix_rank(input: Tensor, tol: Any = None, symmetric: _bool = False, *, out: Any = None) -> NoReturn: ...
def unique_consecutive(input: Tensor, return_inverse: _bool = False, return_counts: _bool = False, dim: _int | None = None) -> tuple[Tensor, Tensor, Tensor]: ...
def to_dlpack(data: Tensor, *, dl_device: tuple[_int, _int] | None = None, copy: _bool | None = None) -> Any: ...
def from_dlpack(ext_tensor: Any, *, device: DeviceLikeType | None = None, copy: _bool | None = None) -> Tensor: ...
""",
    "_autograd": """
@final
class detect_anomaly(AbstractContextManager[None]):
    def __new__(cls, check_nan: _bool=True) -> Self: ...
@final
class set_detect_anomaly(AbstractContextManager[None]):
    def __new__(cls, mode: _bool, check_nan: _bool=True) -> Self: ...
@final
class set_multithreading_enabled(AbstractContextManager[None]):
    def __new__(cls, mode: _bool) -> Self: ...
    def clone(self) -> Self: ...
def is_multithreading_enabled() -> _bool: ...
class GradcheckError(RuntimeError): ...
def gradcheck(func: Callable[..., Any], inputs: Any, *, eps: _float=1e-6, atol: _float=1e-5, rtol: _float=1e-3,
    raise_exception: _bool=True, nondet_tol: _float=0., check_undefined_grad: _bool=True, check_grad_dtypes: _bool=False,
    check_batched_grad: _bool=False, check_batched_forward_grad: _bool=False, check_forward_ad: _bool=False,
    check_backward_ad: _bool=True, fast_mode: _bool=False, masked: _bool | None=None) -> _bool: ...
def gradgradcheck(func: Callable[..., Any], inputs: Any, grad_outputs: Any=None, *, eps: _float=1e-6, atol: _float=1e-5, rtol: _float=1e-3,
    gen_non_contig_grad_outputs: _bool=False, raise_exception: _bool=True, nondet_tol: _float=0., check_undefined_grad: _bool=True,
    check_grad_dtypes: _bool=False, check_batched_grad: _bool=False, check_fwd_over_rev: _bool=False, check_rev_over_rev: _bool=True,
    fast_mode: _bool=False, masked: _bool=False) -> _bool: ...
def checkpoint(function: Callable[..., Any], *args: Any, use_reentrant: _bool | None=None, preserve_rng_state: _bool=True, **kwargs: Any) -> Any: ...
def checkpoint_sequential(functions: Any, segments: _int, input: Tensor, use_reentrant: _bool | None=None, *, preserve_rng_state: _bool=True) -> Tensor: ...
def jacobian(func: Callable[..., Any], inputs: Any, create_graph: _bool=False, strict: _bool=False, vectorize: _bool=False, strategy: _str="reverse-mode") -> Any: ...
def hessian(func: Callable[..., Any], inputs: Any, create_graph: _bool=False, strict: _bool=False, vectorize: _bool=False, outer_jacobian_strategy: _str="reverse-mode") -> Any: ...
def vjp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]: ...
def jvp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]: ...
def hvp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]: ...
def vhp(func: Callable[..., Any], inputs: Any, v: Any=None, create_graph: _bool=False, strict: _bool=False) -> tuple[Any, Any]: ...
class GradientEdge(NamedTuple):
    node: Any
    output_nr: _int
    ownership_token: Any = None
@final
class saved_tensors_hooks(AbstractContextManager[None]):
    def __new__(cls, pack_hook: Callable[[Tensor], Any], unpack_hook: Callable[[Any], Tensor]) -> Self: ...
@final
class save_on_cpu(AbstractContextManager[None]):
    def __new__(cls, pin_memory: _bool=False, device_type: _str="cuda") -> Self: ...
@final
class disable_saved_tensors_hooks(AbstractContextManager[None]):
    def __new__(cls, error_message: _str) -> Self: ...
@final
class allow_mutation_on_saved_tensors(AbstractContextManager[Any]): ...
def increment_version(tensor: Tensor | Iterable[Tensor]) -> None: ...
def get_gradient_edge(tensor: Tensor) -> GradientEdge: ...
def register_multi_grad_hook(tensors: Sequence[Tensor], fn: Callable[..., Any], *, mode: _str = "all") -> Any: ...
@disjoint_base
class FunctionCtx:
    needs_input_grad: tuple[_bool, ...]
    saved_tensors: tuple[Tensor, ...]
    def save_for_backward(self, *tensors: Tensor | None) -> None: ...
    def save_for_forward(self, *tensors: Tensor | None) -> None: ...
    def mark_dirty(self, *inputs: Tensor) -> None: ...
    def mark_non_differentiable(self, *outputs: Tensor) -> None: ...
    def set_materialize_grads(self, value: _bool) -> None: ...
class Function(FunctionCtx):
    generate_vmap_rule: _bool
    @classmethod
    def apply(cls, *args: Any, **kwargs: Any) -> Any: ...
def once_differentiable(fn_: Callable[..., Any]) -> Callable[..., Any]: ...
class UnpackedDualTensor(NamedTuple):
    primal: Tensor
    tangent: Tensor | None
@final
class dual_level(AbstractContextManager[_int]):
    def clone(self) -> Self: ...
    def __call__(self, function: Callable[..., Any]) -> Callable[..., Any]: ...
    def __enter__(self) -> _int: ...
    def __exit__(self, *args: Any) -> None: ...
def enter_dual_level() -> _int: ...
def exit_dual_level(*, level: _int | None = None) -> None: ...
def make_dual(tensor: Tensor, tangent: Tensor, *, level: _int | None = None) -> Tensor: ...
def unpack_dual(tensor: Tensor, *, level: _int | None = None) -> UnpackedDualTensor: ...
""",
    "": """
_SDPBackend: TypeAlias = _attention.SDPBackend
_SDPAParams: TypeAlias = _attention.SDPAParams
def _get_sdp_priority_order() -> list[_int]: ...
def factory_kwargs(kwargs: dict[_str, Any] | None) -> dict[_str, Any]: ...
__version__: str
def gradient(input: Tensor, *, spacing: Any=None, dim: _int | Sequence[_int] | None=None, edge_order: _int=1) -> tuple[Tensor, ...]: ...
def is_anomaly_enabled() -> _bool: ...
def is_anomaly_check_nan_enabled() -> _bool: ...
def set_anomaly_enabled(mode: _bool, check_nan: _bool=True) -> None: ...
default_generator: Generator
class NotInTorch2rust(NotImplementedError, AttributeError): ...
class _LinAlgError(RuntimeError): ...
class Tensor(TensorBase):
    __array_priority__: _int
    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any: ...
class Parameter(Tensor):
    def __new__(cls, data: Tensor | None = None, requires_grad: _bool = True) -> Self: ...
    @classmethod
    def __torch_function__(cls, func: Any, types: Any, args: Any = None, kwargs: Any = None) -> Any: ...
class Buffer(Tensor):
    persistent: _bool
    def __new__(cls, data: Tensor | None = None, *, persistent: _bool = True) -> Self: ...
@final
class UntypedStorage:
    @property
    def device(self) -> _device: ...
    @property
    def is_cuda(self) -> _bool: ...
    def data_ptr(self) -> _int: ...
    def nbytes(self) -> _int: ...
    def resizable(self) -> _bool: ...
    def size(self) -> _int: ...
def set_num_threads(num: _int, /) -> None: ...
def set_printoptions(precision: _int | None = None, threshold: _int | None = None, edgeitems: _int | None = None,
    linewidth: _int | None = None, profile: Literal["default", "short", "full"] | None = None,
    sci_mode: _bool | None = None) -> None: ...
def get_device(input: Tensor) -> _int: ...
def _mps_is_built() -> _bool: ...
def _cuda_is_built() -> _bool: ...
def save(obj: _object, f: FileLike, pickle_module: Any = ..., pickle_protocol: _int = 2,
    _use_new_zipfile_serialization: _bool = True) -> None: ...
def _disabled_torch_function_impl(func: Any, types: Any, args: Any = None, kwargs: Any = None) -> Any: ...
def _rebuild_storage(bytes: bytes, device: _str) -> UntypedStorage: ...
def _rebuild_tensor(cls: type[_S], storage: UntypedStorage, dtype: _str, storage_offset: _int, size: tuple[_int, ...],
    stride: tuple[_int, ...], requires_grad: _bool, state: Any) -> _S: ...
def _missing_attribute(module: _str, name: _str) -> AttributeError: ...
_missing_modules: Any
_missing_classes: list[_str]
""",
    "_cuda": """
def enable_experimental() -> None: ...
def init() -> None: ...
def is_initialized() -> _bool: ...
""",
    "_functional": """
common_notes: dict[_str, _str]
def cdist(x1: Tensor, x2: Tensor, p: _float = 2.0, compute_mode: _str = "use_mm_for_euclid_dist_if_necessary") -> Tensor: ...
def chain_matmul(*matrices: Tensor, out: Tensor | None = None) -> Tensor: ...
def tensordot(a: Tensor, b: Tensor, dims: _int | Sequence[Sequence[_int]] | Tensor = 2, out: Tensor | None = None) -> Tensor: ...
def lu(A: Tensor, pivot: _bool = True, get_infos: _bool = False, out: tuple[Tensor, ...] | list[Tensor] | None = None) -> tuple[Tensor, ...] | list[Tensor]: ...
@overload
def meshgrid(*tensors: Tensor, indexing: _str | None = None) -> tuple[Tensor, ...]: ...
@overload
def meshgrid(tensors: Sequence[Tensor], *, indexing: _str | None = None) -> tuple[Tensor, ...]: ...
def unique(input: Tensor, sorted: _bool = True, return_inverse: _bool = False, return_counts: _bool = False, dim: _int | None = None) -> Tensor | tuple[Tensor, ...]: ...
def unique_consecutive(input: Tensor, return_inverse: _bool = False, return_counts: _bool = False, dim: _int | None = None) -> Tensor | tuple[Tensor, ...]: ...
def norm(input: Tensor, p: _float | _str | None = "fro", dim: _int | _size | None = None, keepdim: _bool = False,
    out: Tensor | None = None, dtype: _dtype | None = None) -> Tensor: ...
""",
    "_safetensors": """
def load_metadata(filename: _str | os.PathLike[_str]) -> dict[_str, _str]: ...
def save_file(tensors: dict[_str, Tensor], filename: _str | os.PathLike[_str], metadata: dict[_str, _str] | None = None) -> None: ...
def load_file(filename: _str | os.PathLike[_str], device: _str | _int = "cpu") -> dict[_str, Tensor]: ...
""",
    "_modules": """
class _IncompatibleKeys(NamedTuple):
    missing_keys: list[_str]
    unexpected_keys: list[_str]
""",
    "_optim": "required: Any\nEPOCH_DEPRECATION_WARNING: str",
    "_data": """
default_collate_fn_map: dict[Any, Callable[..., Any]]
def _rebuild_shared(*args: Any) -> Any: ...
@final
class _InfiniteConstantSampler:
    def __new__(cls) -> Self: ...
    def __iter__(self) -> Iterator[None]: ...
@final
class _SingleProcessDataLoaderIter:
    def __iter__(self) -> Self: ...
    def __next__(self) -> Any: ...
    def __len__(self) -> _int: ...
@final
class _MultiProcessingDataLoaderIter:
    _workers: list[Any]
    def __iter__(self) -> Self: ...
    def __next__(self) -> Any: ...
    def __len__(self) -> _int: ...
@final
class WorkerInfo:
    id: _int
    num_workers: _int
    seed: _int
    dataset: Any
    rng: Any
    worker_method: _str | None
""",
}

HEADER = '''\
# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
'''

IMPORTS = """\
# mypy: disable-error-code="assignment,misc,overload-cannot-match,overload-overlap,override,type-arg,no-untyped-def"
import os
from builtins import (
    bool as _bool, bytes as _bytes, complex as _complex, float as _float, int as _int, object as _object, str as _str
)
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager
from types import EllipsisType
from typing import Any, Final, Literal, NamedTuple, NoReturn, Protocol, SupportsIndex, TypeAlias, TypeVar, overload

import numpy
from typing_extensions import Self, TypeGuard, TypeIs, disjoint_base, final
"""

# --- Reading the files of PyTorch

FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)


def members(body):
    """The definitions in a file or a class by their names, with all overloads."""
    found = {}
    for node in body:
        if isinstance(node, (*FUNCTION, ast.ClassDef)):
            found.setdefault(node.name, []).append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            found.setdefault(node.target.id, []).append(node)
    return {name: without_implementation(nodes) for name, nodes in found.items()}


def without_implementation(nodes):
    overloads = [node for node in nodes if is_decorated(node, "overload")]
    return overloads or nodes


def is_decorated(node, name):
    return any(ast.unparse(d).split(".")[-1] == name for d in getattr(node, "decorator_list", []))


@functools.cache
def definitions(path):
    return members(ast.parse(path.read_text()).body)


# --- Types

# Names of PyTorch that have another name here, or that stand for less.
RENAMED = {
    "torch.Tensor": "Tensor",
    "torch.cuda.Stream": "Stream",
    "torch.Stream": "Stream",
    "torch.Event": "Event",
    "torch.device": "_device",
    "torch.dtype": "_dtype",
    "torch.memory_format": "memory_format",
    "torch._C.Generator": "Generator",
    "torch.Generator": "Generator",
    "types.Device": "Device",
    "torch.types.Device": "Device",
    "_Any": "Any",
    "_TypeIs": "TypeIs",
    "_TypeGuard": "TypeGuard",
    "_Node": "Node",
    "Dict": "dict",
    "builtins.bool": "_bool",
    "bool": "_bool",
    "int": "_int",
    "float": "_float",
    "str": "_str",
    "bytes": "_bytes",
    "object": "_object",
    "_TensorOrTensorsOrGradEdge": "_TensorOrTensors",
    "MAP_LOCATION": "_device | _str | None",
    "Storage": "UntypedStorage",
    "F": "_F",
    "S": "_S",
    "_NoParamDecoratorContextManager": "_ContextDecorator",
    "device": "_device",
    "dtype": "_dtype",
    "torch.layout": "_layout",
    "torch.Size": "Size",
    "container_abcs.KeysView": "KeysView",
    "container_abcs.ItemsView": "ItemsView",
    "container_abcs.ValuesView": "ValuesView",
    "PARAM_LIST": "_ParamList",
    "ParamsT": "_params_t",
    "StateDict": "_StateDict",
    "T": "_M",
    "T_destination": "_Destination",
    "GlobalOptimizerPreHook": "_PreHook",
    "GlobalOptimizerPostHook": "_PostHook",
    "OptimizerPreHook": "_PreHook",
    "OptimizerPostHook": "_PostHook",
    "_BaseDataLoaderIter": "_SingleProcessDataLoaderIter | _MultiProcessingDataLoaderIter",
    "DType": "_dtype",
    "_LazyProtocol": "Self",
    "BroadcastingList2[float]": "_float | tuple[_float, _float]",
    "BroadcastingList3[float]": "_float | tuple[_float, _float, _float]",
    "BroadcastingList1[int]": "_int | tuple[_int]",
    "BroadcastingList2[int]": "_int | _size",
    "BroadcastingList3[int]": "_int | tuple[_int | None, _int | None, _int | None]",
}
# These do not exist here, so no argument can have one.
DROPPED = {"SymInt", "SymFloat", "SymBool", "torch.SymInt", "torch.SymFloat", "TypedStorage"}


def parse(text):
    return ast.parse(text, mode="eval").body


def alternatives(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return alternatives(node.left) + alternatives(node.right)
    if isinstance(node, ast.Subscript) and ast.unparse(node.value) in ("Optional", "Union"):
        items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        extra = [ast.Constant(None)] if ast.unparse(node.value) == "Optional" else []
        return [a for item in items for a in alternatives(item)] + extra
    return [node]


def type_text(node):
    """A type of PyTorch with the names of this package."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return type_text(parse(node.value))
    parts = []
    for part in alternatives(node):
        text = ast.unparse(part)
        if text in DROPPED:
            continue
        if text in RENAMED:
            text = RENAMED[text]
        elif isinstance(part, ast.Subscript):
            items = part.slice.elts if isinstance(part.slice, ast.Tuple) else [part.slice]
            name = type_text(part.value)
            is_literal = name.endswith("Literal")
            text = f"{name}[{', '.join(ast.unparse(i) if is_literal else type_text(i) for i in items)}]"
        elif isinstance(part, ast.List):
            text = f"[{', '.join(type_text(item) for item in part.elts)}]"
        elif isinstance(part, ast.Constant) and isinstance(part.value, str):
            text = type_text(part)
        elif text.startswith("torch.return_types."):
            text = text.removeprefix("torch.")
        parts += [p for p in text.split(" | ") if p not in parts] if "[" not in text else [text]
    return " | ".join(dict.fromkeys(parts))


def cleaned(node, keeps_defaults=True):
    """A definition without its body, with the types of this package."""
    node = copy.deepcopy(node)
    if isinstance(node, ast.AnnAssign):
        return ast.AnnAssign(node.target, parse(type_text(node.annotation)), None, 1)
    arguments = node.args
    everything = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]
    for argument in filter(None, everything):
        if argument.annotation is not None:
            argument.annotation = parse(type_text(argument.annotation))
    if node.returns is not None:
        node.returns = parse(type_text(node.returns))

    def default(value):
        # Muon's coefficient defaults refer to constants private to its source module.
        if isinstance(value, ast.Tuple) and any(isinstance(v, ast.Name) for v in value.elts):
            return ast.Constant(...)
        is_plain = value is None or isinstance(value, ast.Constant) or isinstance(value, (ast.UnaryOp, ast.Tuple))
        return value if is_plain else ast.Constant(...)

    arguments.defaults = [default(value) for value in arguments.defaults]
    arguments.kw_defaults = [default(value) for value in arguments.kw_defaults]
    keeps = ("property", "classmethod", "staticmethod", "setter")
    node.decorator_list = [d for d in node.decorator_list if ast.unparse(d).split(".")[-1] in keeps]
    node.body = [ast.Expr(ast.Constant(...))]
    return node


# --- Overloads

# Options that the signatures of both sides name or leave out for reasons of their own.
OPTIONS = {"dtype", "layout", "device", "pin_memory", "requires_grad", "out", "memory_format"}


def signatures(function):
    """The names of the parameters of each overload, and those without a default, from the documentation."""
    result = []
    for line in (function.__doc__ or "").splitlines():
        match = re.fullmatch(r"(\w+)\((.*)\)( \(deprecated\))?", line)
        if not match or match[1] != function.__name__:
            return []
        parameters = [p for p in match[2].split(", ") if p and p != "*"]
        names = [p.partition("=")[0].split(" ")[-1] for p in parameters]
        names = ["input" if name == "self" else name for name in names]
        required = {n for n, p in zip(names, parameters) if "=" not in p}
        result.append((line, set(names) - OPTIONS, required - OPTIONS))
    return result


def parameters_of(node, is_method):
    """The names of the parameters of a definition, and those without a default."""
    arguments = node.args
    positional = [a.arg for a in [*arguments.posonlyargs, *arguments.args]]
    named = [a.arg for a in arguments.kwonlyargs]
    required = positional[: len(positional) - len(arguments.defaults)]
    required += [name for name, default in zip(named, arguments.kw_defaults) if default is None]
    names = [*positional, *named, *([arguments.vararg.arg] if arguments.vararg else [])]
    if is_method and not is_decorated(node, "staticmethod"):
        names, required = names[1:], required[1:]
    same = {"from_": "from", "self": "input"}
    return tuple({same.get(name, name) for name in group} - OPTIONS for group in (names, required))


def is_named(node):
    """Whether a dimension has a name, which nothing here supports."""
    return "EllipsisType" in ast.unparse(node.args) or "names" in {a.arg for a in node.args.kwonlyargs}


# Parameters whose name in the stubs of PyTorch is not the one that PyTorch accepts.
MISNAMED = {"to": ("other", "tensor"), "requires_grad_": ("mode", "requires_grad")}


def overloads_here(nodes, function, is_method):
    """The overloads of PyTorch that ``function`` has, and the signatures without one."""
    ours = signatures(function) if function is not None else []
    if ours and function.__name__ in MISNAMED:
        nodes = copy.deepcopy(nodes)
        wrong, right = MISNAMED[function.__name__]
        for argument in (a for node in nodes for a in node.args.args if a.arg == wrong):
            argument.arg = right
    if not ours:
        return nodes, []
    kept, matched = [], set()
    for node in nodes:
        names, needed = parameters_of(node, is_method)
        fits = [line for line, all_, required in ours if required <= names <= all_]
        # One definition of PyTorch can stand for two of its overloads.
        fits += [line for line, all_, _ in ours if fits and needed <= all_ <= names]
        if fits and not is_named(node):
            kept.append(node)
            matched.update(fits)
    left = [line for line, _, _ in ours if line not in matched and not line.endswith("(deprecated)")]
    return kept, left


# `argument_type_str_pyi` of `torchgen/api/python.py`, for the few operators whose type PyTorch does not tell.
PARSED = {
    "Tensor": "Tensor",
    "Scalar": "Number",
    "ScalarType": "_dtype",
    "Layout": "_layout",
    "Device": "DeviceLikeType",
    "MemoryFormat": "memory_format",
    "int64_t": "_int",
    "SymInt": "_int",
    "double": "_float",
    "bool": "_bool",
    "c10::string_view": "_str",
    "IntArrayRef": "_size",
    "SymIntArrayRef": "_size",
    "TensorList": "tuple[Tensor, ...] | list[Tensor]",
    "Generator": "Generator",
}


def from_signature(line, is_method):
    name, _, parameters = line.removesuffix(")").partition("(")
    result = ["self"] if is_method else []
    for parameter in parameters.split(", "):
        if parameter in ("*", ""):
            result.append(parameter)
            continue
        declaration, _, default = parameter.partition("=")
        kind, parameter_name = declaration.rsplit(" ", 1)
        base, size = re.fullmatch(r"([\w:]+)(\[\d+\])?", kind.removesuffix("?")).groups()
        text = f"_int | {PARSED[base]}" if size and base != "TensorList" else PARSED[base]
        if kind.endswith("?") or (default == "None" and "None" not in text):
            text += " | None"
        plain = default if re.fullmatch(r"None|True|False|-?[\d.e-]+", default) else "..."
        result.append(f"{parameter_name}: {text}" + (f" = {plain}" if default else ""))
    return ast.parse(f"def {name}({', '.join(filter(None, result))}) -> Tensor: ...").body[0]


def function_lines(name, nodes, function, is_method=False):
    nodes, left = overloads_here(nodes, function, is_method)
    nodes = [cleaned(node) for node in nodes]
    for line in left:
        node = from_signature(line, is_method)
        if name.startswith("linalg_") and hasattr(_C._return_types, name):
            # PyTorch 2.12.1 omits these named tuples from return_types.pyi.
            out = next(a for a in node.args.kwonlyargs if a.arg == "out")
            out.annotation = parse("None")
            node.returns = parse(f"return_types.{name}")
            nodes.append(node)
            node = from_signature(line, is_method)
            index = next(i for i, a in enumerate(node.args.kwonlyargs) if a.arg == "out")
            node.args.kw_defaults[index] = None
            node.args.kwonlyargs[index].annotation = parse(PARSED["TensorList"])
            node.returns = parse(f"return_types.{name}_out")
        nodes.append(node)
    if name.startswith("_foreach_") and name.endswith("_"):
        # The native schema says void. The Python wrapper returns its first argument.
        for node in nodes:
            node.returns = copy.deepcopy(node.args.args[0].annotation)
    if is_method and is_positional_only(function):
        for node in nodes:
            node.args.posonlyargs, node.args.args = [*node.args.posonlyargs, *node.args.args], []
    lines = list(dict.fromkeys(ast.unparse(with_name(node, name)) for node in nodes))
    if not lines:
        raise SystemExit(f"nothing says what type {name} has")
    if len(lines) > 1 and not any(line.startswith("@") for line in lines):
        lines = [f"@overload\n{line}" for line in lines]
    return lines


def is_positional_only(function):
    try:
        parameters = inspect.signature(function).parameters.values()
    except (TypeError, ValueError):
        return False
    return all(p.kind is p.POSITIONAL_ONLY for p in parameters)


def with_name(node, name):
    if isinstance(node, FUNCTION):
        node.name = name
    return node


# --- Classes

# Members that every class has, and those of the machinery of Python.
IGNORED = set(dir(object)) | {"__dict__", "__weakref__", "__module__", "__doc__", "__qualname__", "__firstlineno__"}
IGNORED |= {"__static_attributes__", "__annotations__", "__match_args__", "__replace__"}
IGNORED -= {"__reduce_ex__", "__dir__", "__format__", "__repr__"}
IGNORED -= {"__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__"}

# Contexts that are decorators as well, with or without parentheses.
DECORATOR = """
@overload
def __new__(cls, orig_func: _F) -> _F: ...
@overload
def __new__(cls, orig_func: None = None) -> Self: ...
"""

# `Optimizer` has these types, and its subclasses have none.
STEP = """
@overload
def step(self, closure: None = None) -> None: ...
@overload
def step(self, closure: Callable[[], _float]) -> _float: ...
"""

# Members without a type in PyTorch, or with another one here.
MEMBERS = {
    **{f"LazyConv{kind}{n}d": "def initialize_parameters(self, input: Tensor, output_size: _size | None = None) -> None: ..."
       for kind in ("", "Transpose") for n in (1, 2, 3)},
    "Unflatten": "NamedShape: TypeAlias = tuple[tuple[_str, _int]]",
    "UninitializedTensorMixin": """
def __deepcopy__(self, memo: dict[_int, Any]) -> Self: ...
@classmethod
def __torch_function__(cls, func: Any, types: Any, args: Any = None, kwargs: Any = None) -> Any: ...
""",
    "UninitializedParameter": """
cls_to_become: type[Parameter]
def __new__(cls, requires_grad: _bool=True, device: DeviceLikeType=None, dtype: _dtype | None=None) -> Self: ...
""",
    "RNNBase": """
def check_hidden_size(self, hx: Tensor, expected_hidden_size: tuple[_int, _int, _int], msg: _str | None = None) -> None: ...
""",
    "UninitializedBuffer": """
cls_to_become: type[Tensor]
def __new__(cls, requires_grad: _bool=False, device: DeviceLikeType=None, dtype: _dtype | None=None, persistent: _bool=True) -> Self: ...
""",
    "AvgPool1d": """
def __init__(self, kernel_size: _size_1_t, stride: _size_1_t | None = None, padding: _size_1_t = 0,
    ceil_mode: _bool = False, count_include_pad: _bool = True) -> None: ...
""",
    "SobolEngine": """
MAXBIT: _int
MAXDIM: _int
dimension: _int
scramble: _bool
seed: _int | None
num_generated: _int
sobolstate: Tensor
quasi: Tensor
shift: Tensor
def __init__(self, dimension: _int, scramble: _bool = False, seed: _int | None = None) -> None: ...
def reset(self) -> Self: ...
def fast_forward(self, n: _int) -> Self: ...
""",
    "device": "idx: _int",
    "Stream": """
def __new__(cls, device: Device = None, priority: _int = 0) -> Self: ...
device: _device
stream_id: _int
""",
    # TypeInfo.cpp calls the keyword type. The upstream stub spells it dtype.
    "finfo": "def __new__(cls, type: _dtype = ...) -> Self: ...",
    "iinfo": "def __new__(cls, type: _dtype) -> Self: ...",
    "TensorBase": """
name: _str | None
is_xla: _bool
@staticmethod
def _make_subclass(cls: type[_S], data: Tensor, require_grad: _bool = False) -> _S: ...
def cdouble(self, memory_format: memory_format = ...) -> Tensor: ...
def cfloat(self, memory_format: memory_format = ...) -> Tensor: ...
def __deepcopy__(self, memo: dict[_int, Any], /) -> Self: ...
def __array__(self, dtype: Any = None, /) -> Any: ...
def __dlpack__(self, stream: _int | None = None, *, max_version: tuple[_int, _int] | None = None, dl_device: tuple[_int, _int] | None = None, copy: _bool | None = None) -> Any: ...
def __dlpack_device__(self) -> tuple[_int, _int]: ...
def __iter__(self) -> Iterator[Tensor]: ...
def __format__(self, format_spec: _str, /) -> _str: ...
def __len__(self) -> _int: ...
def __pos__(self) -> Tensor: ...
def __pow__(self, other: Tensor | Number | _complex, mod: None = None, /) -> Tensor: ...
def __rpow__(self, other: Tensor | Number | _complex, mod: None = None, /) -> Tensor: ...
def __reversed__(self) -> Tensor: ...
def __rmatmul__(self, other: Tensor, /) -> Tensor: ...
def __ipow__(self, other: Tensor | Number | _complex, /) -> Tensor: ...
def __itruediv__(self, other: Tensor | Number | _complex, /) -> Tensor: ...
def __array_wrap__(self, array: Any, context: Any = None, return_scalar: _bool = False, /) -> Tensor: ...
def backward(self, gradient: Tensor | None = None, retain_graph: _bool | None = None, create_graph: _bool = False,
    inputs: _TensorOrTensors | None = None) -> None: ...
def register_post_accumulate_grad_hook(self, hook: Callable[[Tensor], None]) -> RemovableHandle: ...
def register_hook(self, hook: Callable[[Tensor], Tensor | None]) -> RemovableHandle: ...
def unique(self, sorted: _bool = True, return_inverse: _bool = False, return_counts: _bool = False, dim: _int | None = None) -> Tensor | tuple[Tensor, ...]: ...
def unique_consecutive(self, return_inverse: _bool = False, return_counts: _bool = False, dim: _int | None = None) -> Tensor | tuple[Tensor, ...]: ...
def split(self, split_size: _int | _size, dim: _int = 0) -> tuple[Tensor, ...]: ...
def norm(self, p: _float | _str | None = "fro", dim: _int | _size | None = None, keepdim: _bool = False,
    dtype: _dtype | None = None) -> Tensor: ...
def __dir__(self) -> list[_str]: ...
def __reduce_ex__(self, protocol: SupportsIndex, /) -> tuple[Any, ...]: ...
def __repr__(self, *, tensor_contents: _str | None = None) -> _str: ...
""",
    "Node": """
@property
def metadata(self) -> dict[_str, Any]: ...
def register_hook(self, fn_: Callable[..., Any]) -> RemovableHandle: ...
def register_prehook(self, fn_: Callable[..., Any]) -> RemovableHandle: ...
def __new__(cls, carrier: Any) -> Self: ...
@property
def variable(self) -> Tensor: ...
@property
def requires_grad(self) -> _bool: ...
""",
    "RemovableHandle": """
hooks_dict_ref: Callable[[], Any]
def __getstate__(self) -> tuple[Any, ...]: ...
def __setstate__(self, state: tuple[Any, ...], /) -> None: ...
def __reduce__(self) -> tuple[Any, ...]: ...
""",
    # PyTorch says these where it sets them.
    "Optimizer": """
defaults: dict[_str, Any]
state: dict[Tensor, Any]
param_groups: list[dict[_str, Any]]
OptimizerPreHook: TypeAlias = _PreHook
OptimizerPostHook: TypeAlias = _PostHook
@staticmethod
def profile_hook_step(func: _StepFn) -> _StepFn: ...
""",
    "SGD": STEP,
    "Adadelta": STEP,
    "Adagrad": STEP,
    "Adamax": STEP,
    "Adafactor": STEP,
    "Muon": STEP,
    "LBFGS": "def step(self, closure: Callable[[], Tensor | _float]) -> Tensor | _float: ...",
    "NAdam": STEP,
    "RAdam": STEP,
    "ASGD": STEP,
    "Rprop": STEP,
    "RMSprop": STEP,
    "Adam": STEP,
    "AdamW": STEP,
    # `ConcatDataset`, the result in PyTorch, does not exist here.
    "Dataset": "def __add__(self, other: Dataset[_T_co]) -> NoReturn: ...",
    "no_grad": DECORATOR,
    "enable_grad": DECORATOR,
    "set_grad_enabled": "prev: _bool\nmode: _bool",
    "inference_mode": "mode: _bool",
}


def is_there(cls, name):
    """Whether the class has the member. A name that is missing on purpose is an error to ask for."""
    try:
        getattr(cls, name)
    except AttributeError:
        return False
    return True


def as_new(node):
    node = copy.deepcopy(node)
    (node.args.posonlyargs or node.args.args)[0].arg = "cls"
    node.returns = ast.Name("Self")
    return node


def decorators(cls):
    """Whether Python refuses to inherit from the class, alone or together with others."""
    is_native = not cls.__flags__ & (1 << 9) or cls.__module__.startswith("torch2rust")
    if not cls.__flags__ & (1 << 10):
        return ["final"]
    return ["disjoint_base"] if is_native and _is_disjoint_base(cls) else []


def is_for_programs(cls):
    """Whether Python has made the class, so that it is one like those of PyTorch."""
    return bool(cls.__flags__ & (1 << 9)) and not cls.__flags__ & (1 << 8) and cls.__init__ is not object.__init__


def with_inherited(node, sources):
    """The members of a class and of its bases in the same files. Here they can be in the class itself."""
    found = {}
    for base in reversed(node.bases):
        for definition in sources.get(ast.unparse(base), [])[:1]:
            if isinstance(definition, ast.ClassDef) and definition is not node:
                found |= with_inherited(definition, sources)
    return found | members(node.body)


def program_class_lines(name, node, cls, sources):
    """A class whose attributes programs know from the annotations of PyTorch."""
    theirs, written = with_inherited(node, sources), members(ast.parse(MEMBERS.get(name, "")).body)
    attributes = [n for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)]
    lines = []
    for attribute in attributes:
        place = attribute.target.id
        is_name_of_type = ast.unparse(attribute.annotation) == "TypeAlias"
        if place not in written and place not in vars(cls) and not is_name_of_type:
            lines.append(ast.unparse(cleaned(attribute)))
    for member, nodes in written.items():
        lines += [ast.unparse(n) for n in nodes]
    for member in sorted(vars(cls)):
        if member in written or member in IGNORED - {"__init__"} or not is_there(cls, member):
            continue
        if member in theirs:
            nodes = theirs[member]
            if member == "__init__" and issubclass(cls, torch2rust.nn.RNNBase):
                # RNN constructors have a fixed signature here. PyTorch also accepts untyped *args, **kwargs.
                nodes = [n for n in nodes if ast.unparse(n.args) != "self, *args, **kwargs"]
            lines += [ast.unparse(cleaned(n)) for n in nodes]
        elif not member.startswith("_"):
            raise SystemExit(f"nothing says what type {name}.{member} has")
    # An overload needs its decorator, which `cleaned` leaves out.
    names = [re.search(r"^def (\w+)", line, re.MULTILINE) for line in lines]
    names = [match[1] if match and "@property" not in line and ".setter" not in line else None for match, line in zip(names, lines)]
    lines = [f"@overload\n{line}" if n and names.count(n) > 1 else line for n, line in zip(names, lines)]
    bases = [type_text(base) for base in node.bases]
    if "_LazyConvXdMixin" in bases or "_LazyNormBase" in bases:
        # Our lazy layers inherit their materialized layer and the public mixin directly.
        bases = [base.__name__ for base in cls.__bases__]
    head = f"class {name}({', '.join(bases)}):" if bases else f"class {name}:"
    if not lines:
        return [head + " ..."]
    return [head + "\n" + "\n".join("    " + part for line in lines for part in line.splitlines())]


def class_lines(name, node, cls, sources):
    if is_for_programs(cls):
        return program_class_lines(name, node, cls, sources)
    theirs = members(node.body)
    # CUDA uses a device argument. The synchronous CPU stream takes only a priority.
    overrides = "" if cls.__module__ == "torch2rust.cpu" else MEMBERS.get(name, "")
    written = members(ast.parse(overrides).body)
    if name == "TensorBase":
        theirs = members(definitions(TORCH / "_tensor.py")["Tensor"][0].body) | theirs
    if "__init__" in theirs:
        # The native classes take the arguments in `__new__`.
        theirs["__new__"] = [as_new(node) for node in theirs["__init__"]]
    lines = []
    # PyO3 adds properties in an order that differs from run to run.
    for member in sorted(vars(cls)):
        if member == "__new__" and member in theirs and member not in written:
            lines += function_lines(member, theirs[member], None)
        elif member in written:
            lines += [ast.unparse(node) for node in written[member]]
        elif member in IGNORED or not is_there(cls, member):
            continue
        elif member in theirs:
            nodes = theirs[member]
            if isinstance(nodes[0], FUNCTION) and not is_decorated(nodes[0], "property"):
                lines += function_lines(member, nodes, getattr(cls, member), is_method=True)
            else:
                lines += [ast.unparse(cleaned(n)) for n in nodes[:1]]
        elif not member.startswith("_"):
            raise SystemExit(f"nothing says what type {name}.{member} has")
    bases = [type_text(base) for base in node.bases]
    if name in ("Event", "Stream"):
        bases = []
    if name == "device_of":
        bases = ["device"]  # The CUDA context manager is distinct from torch.device.
    bases = [base for base in bases if base not in ("abc.ABC", "_DecoratorContextManager")]
    if cls.__base__.__name__ == "_ContextDecorator" and not bases:
        bases = ["_ContextDecorator"]
    head = f"class {name}({', '.join(bases)}):" if bases else f"class {name}:"
    head = "".join(f"@{decorator}\n" for decorator in decorators(cls)) + head
    if not lines:
        return [head + " ..."]
    return [head + "\n" + "\n".join("    " + part for line in lines for part in line.splitlines())]


# --- The files

INDEX = """
_S = TypeVar("_S", bound=Tensor)
_F = TypeVar("_F", bound=Callable[..., Any])
class _ContextDecorator:
    def clone(self) -> Self: ...
    def __call__(self, orig_func: _F, /) -> _F: ...
    def __enter__(self) -> None: ...
    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None: ...
_T_co = TypeVar("_T_co", covariant=True)
class _NestedSequence(Protocol[_T_co]):
    def __len__(self, /) -> _int: ...
    def __getitem__(self, index: _int, /) -> _T_co | _NestedSequence[_T_co]: ...
    def __contains__(self, x: _object, /) -> _bool: ...
    def __iter__(self, /) -> Iterator[_T_co | _NestedSequence[_T_co]]: ...
    def __reversed__(self, /) -> Iterator[_T_co | _NestedSequence[_T_co]]: ...
    def count(self, value: Any, /) -> _int: ...
    def index(self, value: Any, /) -> _int: ...
_Index: TypeAlias = SupportsIndex | _bool | _int | slice | EllipsisType | Tensor | None | _NestedSequence[
    _bool | _int | slice | EllipsisType | Tensor | None]
"""


def native_stub(place):
    """The stub of ``_C`` or of a module in it."""
    module = getattr(_C, place) if place else _C
    sources = {}
    for path, names in SOURCES[place].items():
        found = definitions(path)
        wanted = names.split() if names != "*" else list(found)
        for name in wanted:
            sources.setdefault(name, found[name])
    written = members(ast.parse(WRITTEN.get(place, "")).body)
    lines = []
    for name, value in vars(module).items():
        is_private = name.startswith("_") and place == "" and name not in written
        is_private |= name in HIDDEN.get(place, ())
        if isinstance(value, (_C.dtype, _C.layout, _C.memory_format)):
            lines.append(f"{name}: {type(value).__name__}")
        elif (name.startswith("__") and name not in written and not (place == "_VariableFunctions" and callable(value))) or isinstance(value, types.ModuleType) or is_private:
            continue
        elif name in written:
            lines += [ast.unparse(node) for node in written[name]]
        elif (place == "_nn_functional" and name in ("ScalingType", "SwizzleType")) or (
            place == "_attention" and name == "SDPBackend"
        ):
            positional = ", /" if name == "SDPBackend" else ""
            fields = [f"    {key}: Final[{name}]" for key in value.__members__]
            lines += ["@final", f"class {name}:", *fields,
                      f"    __members__: dict[_str, {name}]", "    name: _str", "    value: _int",
                      f"    def __new__(cls, value: _int{positional}) -> Self: ...", "    def __int__(self) -> _int: ...",
                      "    def __index__(self) -> _int: ..."]
        elif place == "_attention" and name == "SDPAParams":
            node = copy.deepcopy(sources["_" + name][0])
            node.name = name
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name == "__init__":
                    method.name = "__new__"
                    method.args.args[0].arg = "cls"
                    method.args.posonlyargs += method.args.args
                    method.args.args = []
                    method.returns = parse("Self")
            lines += ["@final", ast.unparse(node)]
        elif isinstance(value, type):
            # A function that writes its results into `out` has a type of its own, with the same fields.
            if place == "_return_types" and name.startswith("linalg_"):
                lines.append(linalg_return_type(name, value))
                continue
            node = sources[name.removesuffix("_out")][0]
            if place == "_return_types":
                lines.append(ast.unparse(return_type(node, name)))
            elif isinstance(node, ast.ClassDef):
                lines += class_lines(name, node, value, sources)
            else:
                head = "".join(f"@{decorator}\n" for decorator in decorators(value))
                lines.append(f"{head}class {name}(AbstractContextManager[None]): ...")
        else:
            # PyTorch has written these in Python, so they have one signature, with types.
            lines += function_lines(name, sources.get(name, []), None if place in ALIASES else value)
    if place == "_accelerator":
        lines = [re.sub(r"\bStream\b", "_Stream", line) for line in lines]
    needs = ["Device", "DeviceLikeType", "FileLike", "Number", "_TensorOrOptionalTensors", "_TensorOrTensors", "_size"]
    names = ", ".join(needs)
    aliases = "_device: TypeAlias = device\n_dtype: TypeAlias = dtype\n_layout: TypeAlias = layout\n"
    imports = f"from torch2rust.types import {names}\n"
    if place == "":
        children = [child for child in SOURCES if child]
        imports = "".join(f"from . import {child} as {child}\n" for child in children) + imports
        head = IMPORTS + f"\nfrom torch2rust import return_types\n{imports}\n{aliases}{INDEX}"
    else:
        own = "Generator, Size, Tensor, device as _device, dtype as _dtype, layout as _layout, memory_format"
        head = IMPORTS + f"\nfrom torch2rust import return_types\nfrom torch2rust._C import {own}\n{imports}" + ALIASES.get(place, "")
    return HEADER + head + "\n" + "\n".join(lines) + "\n"


def linalg_return_type(name, value):
    """All fields of the linalg struct sequences are tensors, including info and pivots."""
    fields = value.__match_args__
    tensors = ", ".join(["Tensor"] * len(fields))
    lines = [
        "@final",
        f"class {name}(tuple[{tensors}]):",
        f"    __match_args__: Final = {fields!r}",
        f"    def __new__(cls, sequence: tuple[{tensors}]) -> Self: ...",
        f"    n_fields: Final[_int] = {value.n_fields}",
        f"    n_sequence_fields: Final[_int] = {value.n_sequence_fields}",
        f"    n_unnamed_fields: Final[_int] = {value.n_unnamed_fields}",
    ]
    for field in fields:
        lines.extend(["    @property", f"    def {field}(self) -> Tensor: ..."])
    return "\n".join(lines)


def return_type(node, name):
    """A named tuple as PyTorch describes it."""
    node = copy.deepcopy(node)
    node.name = name
    node.bases = [parse(type_text(base)) for base in node.bases]
    body = [n for n in node.body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
    fields = tuple(n.name for n in body if is_decorated(n, "property"))
    match = ast.parse(f"__match_args__: Final = {fields!r}").body
    node.body = match + [cleaned(n) if isinstance(n, FUNCTION) else n for n in body]
    node.body = [n for n in node.body if getattr(n, "name", "") != "__init_subclass__"]
    node.decorator_list = [ast.Name("final")]
    return node


def homes():
    """Where each re-exported object is defined."""
    result = {}
    for place in SOURCES:
        module = getattr(_C, place) if place else _C
        for name, value in vars(module).items():
            if not isinstance(value, types.ModuleType) and not name.startswith("__"):
                result.setdefault(id(value), (f"torch2rust._C.{place}".rstrip("."), name))
    packed = torch2rust.nn.utils.rnn.PackedSequence
    result[id(packed)] = (packed.__module__, packed.__name__)
    return result


def python_stub(module, places):
    """The stub of a Python file, which only says where each name is."""
    if module is torch2rust.quasirandom:
        sources = definitions(TORCH / "quasirandom.py")
        lines = class_lines("SobolEngine", sources["SobolEngine"][0], module.SobolEngine, sources)
        imports = "from torch2rust._C import Tensor, dtype as _dtype\n"
        return HEADER + IMPORTS + imports + "\n".join(lines) + "\n"
    lines = []
    for name, value in vars(module).items():
        if name == "__all__":
            lines.append(f"__all__ = {value!r}")
            continue
        if name.startswith("__") and name != "__version__":
            continue
        if isinstance(value, types.ModuleType):
            is_child = value.__name__ == f"{module.__name__}.{name}"
            lines += [f"from . import {name} as {name}"] if is_child else []
        elif module is torch2rust.nn.modules.adaptive and name == "namedtuple":
            lines.append("from collections import namedtuple as namedtuple")
        elif module is torch2rust.nn.modules.adaptive and name == "_ASMoutput":
            lines.append("from typing import NamedTuple as _NamedTuple")
            lines.append("class _ASMoutput(_NamedTuple):\n    output: Tensor\n    loss: Tensor")
        elif name == "MappingProxyType" and value is types.MappingProxyType:
            lines.append("from types import MappingProxyType as MappingProxyType")
        elif name in ("convolution_notes", "reproducibility_notes", "tf32_notes", "sparse_support_notes") and isinstance(value, dict):
            lines.append(f"{name}: dict[str, str]")
        elif name == "multi_dim_common" and isinstance(value, dict):
            lines.append("multi_dim_common: dict[str, str]")
        elif name == "DLDeviceType" and module.__name__ == "torch2rust.utils.dlpack":
            enum_members = "".join(f"\n    {m.name} = {m.value}" for m in value)
            lines.append("from enum import IntEnum as _IntEnum\n\nclass DLDeviceType(_IntEnum):" + enum_members)
        elif module is torch2rust.random and name == "fork_rng":
            lines.append("from contextlib import AbstractContextManager as _Context")
            lines.append("from collections.abc import Iterable as _Iterable")
            lines.append("def fork_rng(devices: _Iterable[int] | None = None, enabled: bool = True, "
                         "_caller: str = ..., _devices_kw: str = ..., device_type: str = ...) -> _Context[None]: ...")
        elif name == "thread_safe_generator" and module is torch2rust.random:
            lines.append("from torch2rust._C import Generator as _Generator")
            lines.append("def thread_safe_generator() -> _Generator | None: ...")
        elif name == "thread_safe_generator" and module is torch2rust:
            lines.append("from .random import thread_safe_generator as thread_safe_generator")
        elif module is torch2rust.nn.init and inspect.isfunction(value) and not name.startswith("_"):
            # Deprecated initializers forward every argument to the underscored function.
            place, original = places[id(getattr(module, name + "_"))]
            lines.append(f"from {place} import {original} as {name}")
        elif module is torch2rust.nn.utils.rnn and name == "PackedSequence":
            lines.append("from typing import NamedTuple as _NamedTuple")
            lines.append("from torch2rust import Tensor")
        elif module is torch2rust.optim.optimizer and name in ("Args", "Kwargs", "StateDict", "Indices", "TensorListList"):
            lines.append("from typing import Any as _Any")
            target = {"Args": "tuple[_Any, ...]", "Kwargs": "dict[str, _Any]", "StateDict": "dict[str, _Any]",
                      "Indices": "list[int]", "TensorListList": "list[list[_Tensor | None]]"}[name]
            lines.append(f"{name} = {target}")
        elif name in ("DeviceDict", "DeviceDtypeDict") and module.__name__.startswith("torch2rust.optim."):
            if module is torch2rust.optim.optimizer:
                key = "_device" if name == "DeviceDict" else "tuple[_device, _dtype]"
                lines.append(f"{name} = dict[{key} | None, _Tensor]")
            else:
                lines.append(f"from .optimizer import {name} as {name}")
        elif module is torch2rust.nn.attention and name == "WARN_FOR_UNFUSED_KERNELS":
            lines.append("WARN_FOR_UNFUSED_KERNELS: bool")
        elif name == "newaxis":
            lines.append("newaxis: None")
        elif name in ("e", "inf", "nan", "pi"):
            lines.append(f"from math import {name} as {name}")
        elif name == "__version__":
            lines.append("from torch2rust._C import __version__ as __version__")
        elif not name.startswith("_") or id(value) in places:
            place, original = places[id(value)]
            lines.append(f"from {place} import {original} as {name}")
    lines = sorted(set(lines), key=lambda line: ("." not in line, line))
    if module is torch2rust.nn.utils.rnn:
        # Only the named tuple exists here. Use PyTorch's field types and our constructor defaults.
        packed = module.PackedSequence
        fields = members(definitions(TORCH / "nn/utils/rnn.py")["PackedSequence_"][0].body)
        lines.append("class PackedSequence(_NamedTuple):")
        for field in packed._fields:
            annotation = type_text(fields[field][0].annotation)
            default = f" = {packed._field_defaults[field]!r}" if field in packed._field_defaults else ""
            lines.append(f"    {field}: {annotation}{default}")
    return HEADER + "\n".join(lines) + "\n"


def stubs():
    result = {}
    for place in SOURCES:
        path = "_C/__init__.pyi" if place == "" else f"_C/{place}.pyi"
        result[path] = native_stub(place)
    places = homes()
    for name, module in sorted(sys.modules.items()):
        path = getattr(module, "__file__", None)
        is_ours = name.split(".")[0] == "torch2rust" and path and path.endswith(".py")
        if not is_ours or name == "torch2rust.types":
            continue
        folder = name.split(".")[1:]
        is_package = path.endswith("__init__.py")
        file = "/".join([*folder, "__init__.pyi"] if is_package else [*folder[:-1], f"{folder[-1]}.pyi"])
        result[file] = python_stub(module, places)
    result["types.pyi"] = types_stub()
    return result


def types_stub():
    """The file with the types itself, but without the function that names what is missing."""
    file = ast.parse((PACKAGE / "types.py").read_text())
    file.body = [node for node in file.body if not isinstance(node, (*FUNCTION, ast.Expr))]
    return HEADER + ast.unparse(file) + "\n"


def stubtest():
    """Compares the stubs with the package. A name that is missing on purpose exists only to say so."""
    missing = []
    for place in SOURCES:
        module = getattr(_C, place) if place else _C
        for cls in vars(module).values():
            if not isinstance(cls, type):
                continue
            for name in vars(cls):
                if name.startswith("_"):
                    continue
                try:
                    getattr(cls, name)
                except torch2rust.NotInTorch2rust:
                    missing.append(f"{module.__name__}.{cls.__name__}.{name}")
                except AttributeError:
                    pass  # Let stubtest check other descriptors normally.
    folder = Path(torch2rust.__file__).parent.parent
    with tempfile.TemporaryDirectory() as temporary:
        names = Path(temporary) / "missing.txt"
        names.write_text("\n".join(missing))
        lists = [Path(__file__).with_name("stubtest_allowlist.txt"), names]
        options = [option for path in lists for option in ("--allowlist", str(path))]
        environment = {**os.environ, "MYPYPATH": str(folder), "MYPY_CACHE_DIR": temporary}
        command = [sys.executable, "-m", "mypy.stubtest", "torch2rust", "--concise", *options]
        code = subprocess.run(command, env=environment, check=False).returncode
    if code:
        sys.exit("the stubs and the package differ")


def main():
    wrong = []
    current = stubs()
    known = {str(path.relative_to(PACKAGE)) for path in PACKAGE.rglob("*.pyi")}
    for name in sorted(known - set(current)):
        wrong.append(name)
        if "--check" not in sys.argv:
            (PACKAGE / name).unlink()
    for name, text in current.items():
        path = PACKAGE / name
        if not path.exists() or path.read_text() != text:
            wrong.append(name)
            if "--check" not in sys.argv:
                path.parent.mkdir(exist_ok=True)
                path.write_text(text)
    if "--check" in sys.argv:
        if wrong:
            sys.exit(f"these stubs are not current: {', '.join(wrong)}; run python/tools/stubs.py")
        stubtest()
    print(f"{len(current)} stubs, {len(wrong)} of them changed" if wrong else f"{len(current)} stubs are current")


if __name__ == "__main__":
    main()
