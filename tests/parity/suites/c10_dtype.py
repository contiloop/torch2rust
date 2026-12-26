# SPDX-License-Identifier: BSD-3-Clause
"""Tables of c10/core/ScalarType: numbers, sizes, properties, promotion and casting."""

import math

import torch
from parity import Case

DTYPES = sorted(
    {value for value in vars(torch).values() if isinstance(value, torch.dtype)}, key=str
)
NAMES = [str(dtype).removeprefix("torch.") for dtype in DTYPES]
RAISES = -1


@torch.jit.script
def scalar_type(x: torch.Tensor) -> int:
    """TorchScript represents a dtype by the number of its ScalarType."""
    return x.dtype


NUMBER = {dtype: scalar_type(torch.empty(0, dtype=dtype)) for dtype in DTYPES}


def number(call):
    """The result of ``call`` as a number, or RAISES when it raises a RuntimeError."""
    try:
        result = call()
    except RuntimeError:
        return RAISES
    return NUMBER[result] if isinstance(result, torch.dtype) else int(result)


def table(call):
    return lambda: torch.tensor([number(lambda: call(a)) for a in DTYPES])


def pairs(call):
    return lambda: torch.tensor([[number(lambda: call(a, b)) for b in DTYPES] for a in DTYPES])


def cases():
    args = {"dtypes": NAMES}
    yield Case("number", "number", table(lambda a: a), args=args)
    yield Case("itemsize", "itemsize", table(lambda a: a.itemsize), args=args)
    yield Case("is_signed", "is_signed", table(lambda a: a.is_signed), args=args)
    yield Case("is_floating_point", "is_floating_point", table(lambda a: a.is_floating_point), args=args)
    yield Case("is_complex", "is_complex", table(lambda a: a.is_complex), args=args)
    yield Case("to_complex", "to_complex", table(lambda a: a.to_complex()), args=args)
    yield Case("to_real", "to_real", table(lambda a: a.to_real()), args=args)
    yield Case("promote_types", "promote_types", pairs(torch.promote_types), args=args)
    yield Case("can_cast", "can_cast", pairs(torch.can_cast), args=args)
    limits = {}
    for dtype in DTYPES:
        if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            info = torch.finfo(dtype)
            limits[str(dtype)[6:]] = [round(1 - math.log2(info.eps)), repr(info.max)]
        elif dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
                       torch.uint16, torch.uint32, torch.uint64):
            info = torch.iinfo(dtype)
            limits[str(dtype)[6:]] = [info.min, info.max]
    yield Case("limits", "limits", lambda: torch.tensor(len(limits)), args=limits)
    legacy = {
        name: NAMES[DTYPES.index(value)]
        for name, value in vars(torch).items()
        if isinstance(value, torch.dtype)
    }
    yield Case("names", "names", lambda: torch.tensor(len(legacy)), args={"names": legacy})
