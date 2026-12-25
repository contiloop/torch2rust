# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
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

from torch2rust import return_types
from torch2rust._C import Generator, Size, Tensor, device as _device, dtype as _dtype, layout as _layout, memory_format
from torch2rust.types import Device, DeviceLikeType, FileLike, Number, _TensorOrOptionalTensors, _TensorOrTensors, _size

from collections.abc import Sized
from typing import Generic
_T = TypeVar("_T")
_T_co = TypeVar("_T_co", covariant=True)
_worker_init_fn_t: TypeAlias = Callable[[_int], None]
_collate_fn_t: TypeAlias = Callable[[list[Any]], Any]

class Dataset(Generic[_T_co]):
    def __add__(self, other: Dataset[_T_co]) -> NoReturn:
        ...
    def __getitem__(self, index) -> _T_co:
        ...
class IterableDataset(Dataset[_T_co], Iterable[_T_co]): ...
class TensorDataset(Dataset[tuple[Tensor, ...]]):
    tensors: tuple[Tensor, ...]
    def __getitem__(self, index):
        ...
    def __init__(self, *tensors: Tensor) -> None:
        ...
    def __len__(self) -> _int:
        ...
class Subset(Dataset[_T_co]):
    dataset: Dataset[_T_co]
    indices: Sequence[_int]
    def __getitem__(self, idx):
        ...
    def __getitems__(self, indices: list[_int]) -> list[_T_co]:
        ...
    def __init__(self, dataset: Dataset[_T_co], indices: Sequence[_int]) -> None:
        ...
    def __len__(self) -> _int:
        ...
def random_split(dataset: Dataset[_T], lengths: Sequence[_int | _float], generator: Generator | None=...) -> list[Subset[_T]]:
    ...
class Sampler(Generic[_T_co]):
    def __iter__(self, /) -> Iterator[_T_co]:
        ...
class SequentialSampler(Sampler[_int]):
    data_source: Sized
    def __init__(self, data_source: Sized) -> None:
        ...
    def __iter__(self) -> Iterator[_int]:
        ...
    def __len__(self) -> _int:
        ...
class RandomSampler(Sampler[_int]):
    data_source: Sized
    replacement: _bool
    def __init__(self, data_source: Sized, replacement: _bool=False, num_samples: _int | None=None, generator=None) -> None:
        ...
    def __iter__(self) -> Iterator[_int]:
        ...
    def __len__(self) -> _int:
        ...
    @property
    def num_samples(self) -> _int:
        ...
class SubsetRandomSampler(Sampler[_int]):
    indices: Sequence[_int]
    def __init__(self, indices: Sequence[_int], generator=None) -> None:
        ...
    def __iter__(self) -> Iterator[_int]:
        ...
    def __len__(self) -> _int:
        ...
class WeightedRandomSampler(Sampler[_int]):
    weights: Tensor
    num_samples: _int
    replacement: _bool
    def __init__(self, weights: Sequence[_float], num_samples: _int, replacement: _bool=True, generator=None) -> None:
        ...
    def __iter__(self) -> Iterator[_int]:
        ...
    def __len__(self) -> _int:
        ...
class BatchSampler(Sampler[list[_int]]):
    def __init__(self, sampler: Sampler[_int] | Iterable[_int], batch_size: _int, drop_last: _bool) -> None:
        ...
    def __iter__(self) -> Iterator[list[_int]]:
        ...
    def __len__(self) -> _int:
        ...
default_collate: _collate_fn_t
def default_convert(data):
    ...
def collate(batch, *, collate_fn_map: dict[type | tuple[type, ...], Callable] | None=None):
    ...
def collate_tensor_fn(batch, *, collate_fn_map: dict[type | tuple[type, ...], Callable] | None=None):
    ...
def collate_float_fn(batch, *, collate_fn_map: dict[type | tuple[type, ...], Callable] | None=None):
    ...
def collate_int_fn(batch, *, collate_fn_map: dict[type | tuple[type, ...], Callable] | None=None):
    ...
def collate_str_fn(batch, *, collate_fn_map: dict[type | tuple[type, ...], Callable] | None=None):
    ...
default_collate_fn_map: dict[Any, Callable[..., Any]]
def _rebuild_shared(*args: Any) -> Any:
    ...
@final
class WorkerInfo:
    id: _int
    num_workers: _int
    seed: _int
    dataset: Any
    rng: Any
    worker_method: _str | None
def get_worker_info() -> WorkerInfo | None:
    ...
def _worker_loop(dataset_kind, dataset, index_queue, data_queue, done_event, auto_collation, collate_fn, drop_last, base_seed, init_fn, worker_id, num_workers, persistent_workers, shared_seed) -> None:
    ...
@final
class _InfiniteConstantSampler:

    def __new__(cls) -> Self:
        ...

    def __iter__(self) -> Iterator[None]:
        ...
@final
class _SingleProcessDataLoaderIter:

    def __iter__(self) -> Self:
        ...

    def __next__(self) -> Any:
        ...

    def __len__(self) -> _int:
        ...
@final
class _MultiProcessingDataLoaderIter:
    _workers: list[Any]

    def __iter__(self) -> Self:
        ...

    def __next__(self) -> Any:
        ...

    def __len__(self) -> _int:
        ...
class DataLoader(Generic[_T_co]):
    dataset: Dataset[_T_co]
    batch_size: _int | None
    num_workers: _int
    pin_memory: _bool
    drop_last: _bool
    timeout: _float
    sampler: Sampler | Iterable
    pin_memory_device: _str
    prefetch_factor: _int | None
    def __init__(self, dataset: Dataset[_T_co], batch_size: _int | None=1, shuffle: _bool | None=None, sampler: Sampler | Iterable | None=None, batch_sampler: Sampler[list] | Iterable[list] | None=None, num_workers: _int=0, collate_fn: _collate_fn_t | None=None, pin_memory: _bool=False, drop_last: _bool=False, timeout: _float=0, worker_init_fn: _worker_init_fn_t | None=None, multiprocessing_context=None, generator=None, *, prefetch_factor: _int | None=None, persistent_workers: _bool=False, pin_memory_device: _str='', in_order: _bool=True) -> None:
        ...
    def __iter__(self) -> _SingleProcessDataLoaderIter | _MultiProcessingDataLoaderIter:
        ...
    def __len__(self) -> _int:
        ...
    @property
    def _auto_collation(self):
        ...
    def _get_iterator(self) -> _SingleProcessDataLoaderIter | _MultiProcessingDataLoaderIter:
        ...
    @property
    def _index_sampler(self):
        ...
    _iterator: _SingleProcessDataLoaderIter | _MultiProcessingDataLoaderIter | None
    def check_worker_number_rationality(self) -> None:
        ...
    @property
    def multiprocessing_context(self):
        ...
    @multiprocessing_context.setter
    def multiprocessing_context(self, multiprocessing_context) -> None:
        ...
