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
from torch2rust._C import Tensor, dtype as _dtype
class SobolEngine:
    MAXBIT: _int
    MAXDIM: _int
    dimension: _int
    scramble: _bool
    seed: _int | None
    num_generated: _int
    sobolstate: Tensor
    quasi: Tensor
    shift: Tensor
    def __init__(self, dimension: _int, scramble: _bool=False, seed: _int | None=None) -> None:
        ...
    def reset(self) -> Self:
        ...
    def fast_forward(self, n: _int) -> Self:
        ...
    def __repr__(self):
        ...
    def _scramble(self):
        ...
    def draw(self, n: _int=1, out: Tensor | None=None, dtype: _dtype | None=None) -> Tensor:
        ...
    def draw_base2(self, m: _int, out: Tensor | None=None, dtype: _dtype | None=None) -> Tensor:
        ...
