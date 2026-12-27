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

@final
class aminmax(tuple[Tensor, Tensor]):
    __match_args__: Final = ('min', 'max')

    @property
    def min(self) -> Tensor:
        ...

    @property
    def max(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class cummax(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class cummin(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class frexp(tuple[Tensor, Tensor]):
    __match_args__: Final = ('mantissa', 'exponent')

    @property
    def mantissa(self) -> Tensor:
        ...

    @property
    def exponent(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class histogram(tuple[Tensor, Tensor]):
    __match_args__: Final = ('hist', 'bin_edges')

    @property
    def hist(self) -> Tensor:
        ...

    @property
    def bin_edges(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class kthvalue(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class max(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class median(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class min(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class mode(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class nanmedian(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class sort(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class topk(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class _scaled_dot_product_efficient_attention(tuple[Tensor, Tensor, Tensor, Tensor]):
    __match_args__: Final = ('output', 'log_sumexp', 'philox_seed', 'philox_offset')

    @property
    def output(self) -> Tensor:
        ...

    @property
    def log_sumexp(self) -> Tensor:
        ...

    @property
    def philox_seed(self) -> Tensor:
        ...

    @property
    def philox_offset(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 4
    n_sequence_fields: Final[_int] = 4
    n_unnamed_fields: Final[_int] = 0
@final
class _scaled_dot_product_flash_attention_for_cpu(tuple[Tensor, Tensor]):
    __match_args__: Final = ('output', 'logsumexp')

    @property
    def output(self) -> Tensor:
        ...

    @property
    def logsumexp(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class aminmax_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('min', 'max')

    @property
    def min(self) -> Tensor:
        ...

    @property
    def max(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class cummax_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class cummin_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class frexp_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('mantissa', 'exponent')

    @property
    def mantissa(self) -> Tensor:
        ...

    @property
    def exponent(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class histogram_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('hist', 'bin_edges')

    @property
    def hist(self) -> Tensor:
        ...

    @property
    def bin_edges(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class histogramdd(tuple[Tensor, tuple[Tensor, ...]]):
    __match_args__: Final = ('hist', 'bin_edges')

    @property
    def hist(self) -> Tensor:
        ...

    @property
    def bin_edges(self) -> tuple[Tensor, ...]:
        ...

    def __new__(cls, sequence: tuple[Tensor, tuple[Tensor, ...]]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class kthvalue_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class max_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class median_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class min_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class mode_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class nanmedian_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class sort_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class topk_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('values', 'indices')

    @property
    def values(self) -> Tensor:
        ...

    @property
    def indices(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
