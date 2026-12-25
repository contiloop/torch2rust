# SPDX-License-Identifier: BSD-3-Clause
# Written by python/tools/stubs.py from the type hints of PyTorch v2.12.1. Do not change it by hand.
import os
from builtins import bool as _bool, bytes as _bytes, complex as _complex, float as _float, int as _int, str as _str
from collections.abc import Sequence
from typing import IO, TypeAlias
from . import _C
from ._C import Size, Tensor, device as _device, dtype as _dtype, layout as _layout
__all__ = ['Number', 'Device', 'FileLike']
_TensorOrTensors: TypeAlias = Tensor | Sequence[Tensor]
_TensorOrOptionalTensors: TypeAlias = Tensor | Sequence[Tensor | None]
_size: TypeAlias = Size | list[int] | tuple[int, ...]
Number: TypeAlias = int | float | bool
FileLike: TypeAlias = str | os.PathLike[str] | IO[bytes]
Device: TypeAlias = _device | str | int | None
DeviceLikeType: TypeAlias = str | _device | int
