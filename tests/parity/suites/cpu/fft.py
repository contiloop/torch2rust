# SPDX-License-Identifier: BSD-3-Clause

import torch
from suites.cpu_ops import FLOATS, call, numbers, views


def fft_cpu():
    # Cover radices 2, 3, 4, 5, 7, 11, 13, mixed, primes (Bluestein), multi-dim, layouts, conj/neg views.
    lengths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 19, 23, 30, 32, 64, 100, 127, 1009]
    for dtype in FLOATS:
        for n in lengths:
            xr = numbers(n, dtype=dtype)
            xc = torch.complex(numbers(n, dtype=dtype), numbers(n, dtype=dtype))
            for norm in [0, 1, 2]:
                yield call("_fft_r2c", self=xr, dim=[0], normalization=norm, onesided=True)
                yield call("_fft_c2c", self=xc, dim=[0], normalization=norm, forward=True)
                yield call("_fft_c2c", self=xc, dim=[0], normalization=norm, forward=False)
            yield call("_fft_r2c", self=xr, dim=[0], normalization=0, onesided=False)
            half = n // 2 + 1
            xh = torch.complex(numbers(half, dtype=dtype), numbers(half, dtype=dtype))
            yield call("_fft_c2r", self=xh, dim=[0], normalization=2, last_dim_size=n)

        # Conjugate and negative views as input.
        xc = torch.complex(numbers(3, 17, dtype=dtype), numbers(3, 17, dtype=dtype))
        yield call("_fft_c2c", self=xc.conj(), dim=[1], normalization=1, forward=True)
        yield call("_fft_c2c", self=torch._neg_view(xc), dim=[1], normalization=1, forward=False)
        yield call("_fft_c2r", self=xc[:, :9].conj(), dim=[1], normalization=2, last_dim_size=17)
        xr = numbers(3, 17, dtype=dtype)
        yield call("_fft_r2c", self=torch._neg_view(xr), dim=[1], normalization=1, onesided=True)

        # Non-contiguous views and multi-dim transforms.
        xm = numbers(8, 12, dtype=dtype)
        for v in list(views(xm))[:3]:
            yield call("_fft_r2c", self=v, dim=[0, 1], normalization=1, onesided=True)
            yield call("_fft_r2c", self=v, dim=[0, 1], normalization=1, onesided=False)
        cm = torch.complex(numbers(8, 12, dtype=dtype), numbers(8, 12, dtype=dtype))
        for v in list(views(cm))[:3]:
            yield call("_fft_c2c", self=v, dim=[0, 1], normalization=1, forward=True)
            yield call("_fft_c2r", self=v[:, :7], dim=[0, 1], normalization=2, last_dim_size=12)


def fft_lengths():
    for dtype in FLOATS:
        for n in [*range(1, 129), 10007, 16384]:
            real = numbers(n, dtype=dtype)
            z = torch.complex(real, numbers(n, dtype=dtype))
            yield call("_fft_c2c", self=z, dim=[0], normalization=1, forward=True)
            spectrum = torch.fft.rfft(real, norm="ortho")
            yield call("_fft_c2r", self=spectrum, dim=[0], normalization=1, last_dim_size=n)
