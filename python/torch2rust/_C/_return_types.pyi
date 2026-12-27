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
class geqrf(tuple[Tensor, Tensor]):
    __match_args__: Final = ('a', 'tau')

    @property
    def a(self) -> Tensor:
        ...

    @property
    def tau(self) -> Tensor:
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
class qr(tuple[Tensor, Tensor]):
    __match_args__: Final = ('Q', 'R')

    @property
    def Q(self) -> Tensor:
        ...

    @property
    def R(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class slogdet(tuple[Tensor, Tensor]):
    __match_args__: Final = ('sign', 'logabsdet')

    @property
    def sign(self) -> Tensor:
        ...

    @property
    def logabsdet(self) -> Tensor:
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
class svd(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('U', 'S', 'V')

    @property
    def U(self) -> Tensor:
        ...

    @property
    def S(self) -> Tensor:
        ...

    @property
    def V(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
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
class triangular_solve(tuple[Tensor, Tensor]):
    __match_args__: Final = ('solution', 'cloned_coefficient')

    @property
    def solution(self) -> Tensor:
        ...

    @property
    def cloned_coefficient(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_det(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('result', 'LU', 'pivots')

    @property
    def result(self) -> Tensor:
        ...

    @property
    def LU(self) -> Tensor:
        ...

    @property
    def pivots(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_det_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('result', 'LU', 'pivots')

    @property
    def result(self) -> Tensor:
        ...

    @property
    def LU(self) -> Tensor:
        ...

    @property
    def pivots(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_eigh(tuple[Tensor, Tensor]):
    __match_args__: Final = ('eigenvalues', 'eigenvectors')

    @property
    def eigenvalues(self) -> Tensor:
        ...

    @property
    def eigenvectors(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_eigh_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('eigenvalues', 'eigenvectors')

    @property
    def eigenvalues(self) -> Tensor:
        ...

    @property
    def eigenvectors(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_slogdet(tuple[Tensor, Tensor, Tensor, Tensor]):
    __match_args__: Final = ('sign', 'logabsdet', 'LU', 'pivots')

    @property
    def sign(self) -> Tensor:
        ...

    @property
    def logabsdet(self) -> Tensor:
        ...

    @property
    def LU(self) -> Tensor:
        ...

    @property
    def pivots(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 4
    n_sequence_fields: Final[_int] = 4
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_slogdet_out(tuple[Tensor, Tensor, Tensor, Tensor]):
    __match_args__: Final = ('sign', 'logabsdet', 'LU', 'pivots')

    @property
    def sign(self) -> Tensor:
        ...

    @property
    def logabsdet(self) -> Tensor:
        ...

    @property
    def LU(self) -> Tensor:
        ...

    @property
    def pivots(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 4
    n_sequence_fields: Final[_int] = 4
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_solve_ex(tuple[Tensor, Tensor, Tensor, Tensor]):
    __match_args__: Final = ('result', 'LU', 'pivots', 'info')

    @property
    def result(self) -> Tensor:
        ...

    @property
    def LU(self) -> Tensor:
        ...

    @property
    def pivots(self) -> Tensor:
        ...

    @property
    def info(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 4
    n_sequence_fields: Final[_int] = 4
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_solve_ex_out(tuple[Tensor, Tensor, Tensor, Tensor]):
    __match_args__: Final = ('result', 'LU', 'pivots', 'info')

    @property
    def result(self) -> Tensor:
        ...

    @property
    def LU(self) -> Tensor:
        ...

    @property
    def pivots(self) -> Tensor:
        ...

    @property
    def info(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 4
    n_sequence_fields: Final[_int] = 4
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_svd(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('U', 'S', 'Vh')

    @property
    def U(self) -> Tensor:
        ...

    @property
    def S(self) -> Tensor:
        ...

    @property
    def Vh(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
@final
class _linalg_svd_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('U', 'S', 'Vh')

    @property
    def U(self) -> Tensor:
        ...

    @property
    def S(self) -> Tensor:
        ...

    @property
    def Vh(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
@final
class _lu_with_info(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('LU', 'pivots', 'info')

    @property
    def LU(self) -> Tensor:
        ...

    @property
    def pivots(self) -> Tensor:
        ...

    @property
    def info(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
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
class geqrf_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('a', 'tau')

    @property
    def a(self) -> Tensor:
        ...

    @property
    def tau(self) -> Tensor:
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
class lu_unpack(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('P', 'L', 'U')

    @property
    def P(self) -> Tensor:
        ...

    @property
    def L(self) -> Tensor:
        ...

    @property
    def U(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
@final
class lu_unpack_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('P', 'L', 'U')

    @property
    def P(self) -> Tensor:
        ...

    @property
    def L(self) -> Tensor:
        ...

    @property
    def U(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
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
class qr_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('Q', 'R')

    @property
    def Q(self) -> Tensor:
        ...

    @property
    def R(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class slogdet_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('sign', 'logabsdet')

    @property
    def sign(self) -> Tensor:
        ...

    @property
    def logabsdet(self) -> Tensor:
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
class svd_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('U', 'S', 'V')

    @property
    def U(self) -> Tensor:
        ...

    @property
    def S(self) -> Tensor:
        ...

    @property
    def V(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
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
@final
class triangular_solve_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('solution', 'cloned_coefficient')

    @property
    def solution(self) -> Tensor:
        ...

    @property
    def cloned_coefficient(self) -> Tensor:
        ...

    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self:
        ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
@final
class linalg_cholesky_ex(tuple[Tensor, Tensor]):
    __match_args__: Final = ('L', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def L(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_cholesky_ex_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('L', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def L(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_eig(tuple[Tensor, Tensor]):
    __match_args__: Final = ('eigenvalues', 'eigenvectors')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def eigenvalues(self) -> Tensor: ...
    @property
    def eigenvectors(self) -> Tensor: ...
@final
class linalg_eig_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('eigenvalues', 'eigenvectors')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def eigenvalues(self) -> Tensor: ...
    @property
    def eigenvectors(self) -> Tensor: ...
@final
class linalg_eigh(tuple[Tensor, Tensor]):
    __match_args__: Final = ('eigenvalues', 'eigenvectors')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def eigenvalues(self) -> Tensor: ...
    @property
    def eigenvectors(self) -> Tensor: ...
@final
class linalg_eigh_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('eigenvalues', 'eigenvectors')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def eigenvalues(self) -> Tensor: ...
    @property
    def eigenvectors(self) -> Tensor: ...
@final
class linalg_inv_ex(tuple[Tensor, Tensor]):
    __match_args__: Final = ('inverse', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def inverse(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_inv_ex_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('inverse', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def inverse(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_ldl_factor(tuple[Tensor, Tensor]):
    __match_args__: Final = ('LD', 'pivots')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def LD(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
@final
class linalg_ldl_factor_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('LD', 'pivots')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def LD(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
@final
class linalg_ldl_factor_ex(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('LD', 'pivots', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def LD(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_ldl_factor_ex_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('LD', 'pivots', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def LD(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_lstsq(tuple[Tensor, Tensor, Tensor, Tensor]):
    __match_args__: Final = ('solution', 'residuals', 'rank', 'singular_values')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 4
    n_sequence_fields: Final[_int] = 4
    n_unnamed_fields: Final[_int] = 0
    @property
    def solution(self) -> Tensor: ...
    @property
    def residuals(self) -> Tensor: ...
    @property
    def rank(self) -> Tensor: ...
    @property
    def singular_values(self) -> Tensor: ...
@final
class linalg_lstsq_out(tuple[Tensor, Tensor, Tensor, Tensor]):
    __match_args__: Final = ('solution', 'residuals', 'rank', 'singular_values')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 4
    n_sequence_fields: Final[_int] = 4
    n_unnamed_fields: Final[_int] = 0
    @property
    def solution(self) -> Tensor: ...
    @property
    def residuals(self) -> Tensor: ...
    @property
    def rank(self) -> Tensor: ...
    @property
    def singular_values(self) -> Tensor: ...
@final
class linalg_lu(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('P', 'L', 'U')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def P(self) -> Tensor: ...
    @property
    def L(self) -> Tensor: ...
    @property
    def U(self) -> Tensor: ...
@final
class linalg_lu_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('P', 'L', 'U')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def P(self) -> Tensor: ...
    @property
    def L(self) -> Tensor: ...
    @property
    def U(self) -> Tensor: ...
@final
class linalg_lu_factor(tuple[Tensor, Tensor]):
    __match_args__: Final = ('LU', 'pivots')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def LU(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
@final
class linalg_lu_factor_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('LU', 'pivots')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def LU(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
@final
class linalg_lu_factor_ex(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('LU', 'pivots', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def LU(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_lu_factor_ex_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('LU', 'pivots', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def LU(self) -> Tensor: ...
    @property
    def pivots(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_qr(tuple[Tensor, Tensor]):
    __match_args__: Final = ('Q', 'R')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def Q(self) -> Tensor: ...
    @property
    def R(self) -> Tensor: ...
@final
class linalg_qr_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('Q', 'R')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def Q(self) -> Tensor: ...
    @property
    def R(self) -> Tensor: ...
@final
class linalg_slogdet(tuple[Tensor, Tensor]):
    __match_args__: Final = ('sign', 'logabsdet')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def sign(self) -> Tensor: ...
    @property
    def logabsdet(self) -> Tensor: ...
@final
class linalg_slogdet_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('sign', 'logabsdet')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def sign(self) -> Tensor: ...
    @property
    def logabsdet(self) -> Tensor: ...
@final
class linalg_solve_ex(tuple[Tensor, Tensor]):
    __match_args__: Final = ('result', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def result(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_solve_ex_out(tuple[Tensor, Tensor]):
    __match_args__: Final = ('result', 'info')
    def __new__(cls, sequence: tuple[Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 2
    n_sequence_fields: Final[_int] = 2
    n_unnamed_fields: Final[_int] = 0
    @property
    def result(self) -> Tensor: ...
    @property
    def info(self) -> Tensor: ...
@final
class linalg_svd(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('U', 'S', 'Vh')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def U(self) -> Tensor: ...
    @property
    def S(self) -> Tensor: ...
    @property
    def Vh(self) -> Tensor: ...
@final
class linalg_svd_out(tuple[Tensor, Tensor, Tensor]):
    __match_args__: Final = ('U', 'S', 'Vh')
    def __new__(cls, sequence: tuple[Tensor, Tensor, Tensor]) -> Self: ...
    n_fields: Final[_int] = 3
    n_sequence_fields: Final[_int] = 3
    n_unnamed_fields: Final[_int] = 0
    @property
    def U(self) -> Tensor: ...
    @property
    def S(self) -> Tensor: ...
    @property
    def Vh(self) -> Tensor: ...
