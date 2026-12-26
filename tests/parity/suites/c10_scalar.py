# SPDX-License-Identifier: BSD-3-Clause
"""Conversion of a Scalar to every data type, seen through ``fill_``."""

import math

import torch
from parity import Case

DTYPES = [
    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
    torch.uint16, torch.uint32, torch.uint64, torch.bool,
    torch.float16, torch.bfloat16, torch.float32, torch.float64,
    torch.complex32, torch.complex64, torch.complex128,
]  # fmt: skip
INTEGERS = [
    0, 1, -1, 2, 127, 128, 255, 256, -127, -128, -129, -255, -256, -257, 32767, 32768, -32768,
    -32769, 65535, 65536, -65535, -65536, 2**24 + 1, 2**31 - 1, 2**31, -(2**31), -(2**31) - 1,
    2**32 - 1, 2**32, -(2**32) + 1, -(2**32), 2**53 + 1, 2**63 - 1, -(2**63), 2**63, 2**64 - 1,
]  # fmt: skip
FLOATS = [
    0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 254.9, 255.0, 255.5, 256.0, 300.7, -127.5, -128.5, 1e10, -1e10,
    1e20, 65504.0, 65519.0, 65520.0, 1e-8, 1e-45, 3.4e38, 1e39, -1e39, math.inf, -math.inf, math.nan,
    # Differ when they are rounded to float32 first, which the original does on some processors.
    1.0 + 2**-11 + 2**-30, 1.0 + 2**-8 + 2**-40, 0.1, 1 / 3,
]  # fmt: skip
COMPLEX = [complex(1, 2), complex(3, 0), complex(-1.5, 0), complex(0, 1), complex(1e39, 0), complex(0, 1e39)]


def describe(value):
    """JSON has neither complex numbers nor exact infinities, so the value travels as text."""
    if isinstance(value, bool):
        return {"kind": "bool", "value": str(value).lower()}
    if isinstance(value, int):
        return {"kind": "int", "value": str(value)}
    if isinstance(value, float):
        return {"kind": "float", "value": repr(value)}
    return {"kind": "complex", "re": repr(value.real), "im": repr(value.imag)}


def casts():
    """Conversion between element types. What C++ leaves undefined is left out."""
    values = [0.0, 1.0, 2.0, 100.0, 127.0, 3.75, 0.5]
    negative = [-1.0, -1.5, -100.0]
    for source in DTYPES:
        for target in DTYPES:
            wraps = target.is_signed or target in (torch.uint8, torch.uint16)
            keeps_sign = source.is_signed or source.is_complex
            numbers = values + (negative if wraps and keeps_sign else [])
            tensor = torch.tensor(numbers, dtype=torch.float64).to(source)
            if source.is_complex:
                nonreal = tensor.clone()
                nonreal.imag.copy_(torch.arange(len(numbers)) + 1)
                tensor = torch.cat((tensor, nonreal))

            # One element at a time: the copy kernel converts longer tensors with vector
            # instructions, which turn negative numbers into 0 instead of wrapping for uint8 and uint16.
            def cast(self, target=target):
                return torch.cat([element.to(target) for element in self.split(1)])

            yield Case(f"cast {source} to {target}", "cast", cast, {"self": tensor})


def cases():
    yield from casts()
    for dtype in DTYPES:
        for value in [True, False, *INTEGERS, *FLOATS, *COMPLEX]:
            # Half checks overflow only in the multi-element kernel. ComplexHalf
            # checks it only in the single-element path (the kernel checks complex64).
            def fill(value=value, dtype=dtype):
                if dtype == torch.complex32:
                    return torch.empty(1, dtype=dtype).fill_(value).repeat(2)
                return torch.empty(2, dtype=dtype).fill_(value)

            fails = False
            try:
                fill()
            except RuntimeError:
                fails = True
            name = str(dtype).removeprefix("torch.")
            args = {"dtype": name, **describe(value)}
            yield Case(f"{name} {value!r}", "to", fill, args=args, fails=fails)

    # The CPU fill kernel checks its scalar at complex64 precision before narrowing.
    for value in (1.0 + 2**-11 + 2**-30, 65535.0, 1e39):
        def fill_half(value=value):
            return torch.empty(2, dtype=torch.complex32).fill_(value)

        yield Case(f"complex half fill {value}", "fill_half", fill_half, args=describe(value), fails=value > torch.finfo(torch.float32).max)
