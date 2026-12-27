# SPDX-License-Identifier: BSD-3-Clause

import torch
from suites.cpu_ops import FLOATS, Call, call, numbers, views


def fft_cpu():
    # Cover radices 2, 3, 4, 5, 7, 11, 13, mixed, primes (Bluestein), multi-dim, layouts, conj/neg views.
    lengths = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 19, 23, 30, 32, 64, 100, 127, 1009]
    for dtype in FLOATS:
        for n in lengths:
            xr = numbers(n, dtype=dtype)
            xc = torch.complex(numbers(n, dtype=dtype), numbers(n, dtype=dtype))
            for norm in [0, 1, 2]:
                yield transform("_fft_r2c", self=xr, dim=[0], normalization=norm, onesided=True)
                yield transform("_fft_c2c", self=xc, dim=[0], normalization=norm, forward=True)
                yield transform("_fft_c2c", self=xc, dim=[0], normalization=norm, forward=False)
            yield transform("_fft_r2c", self=xr, dim=[0], normalization=0, onesided=False)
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


# Unnormalized 1009-point float32 Bluestein transforms in PyTorch 2.12.1
# can lose more than 1e-5 to cancellation. Keep every raw component unless
# a direct DFT with integer interval arithmetic proves that the PyTorch
# double transform rounded to float32 is the correctly rounded value.
_UNIT = 1 << 100


def _atan_bounds(q):
    # atan(1/q) is between the alternating sums of 24 and 25 terms.
    from fractions import Fraction

    terms = [Fraction((-1) ** j, (2 * j + 1) * q ** (2 * j + 1)) for j in range(25)]
    return sum(terms[:-1]), sum(terms)


def _roots(n):
    # Machin's identity. Reduce angles to [0, pi/2] and bound each positive
    # Taylor term by rounding its recurrence down and up. Consecutive partial
    # sums enclose sin and cos once the remaining terms decrease.
    a, b = _atan_bounds(5)
    c, d = _atan_bounds(239)
    lo = int((16 * a - 4 * d) * _UNIT)
    hi = int((16 * b - 4 * c) * _UNIT) + 1
    roots = []
    for k in range(n):
        quadrant, r = divmod(4 * k, n)
        x = lo * r // (2 * n)
        y = hi * r // (2 * n) + 1
        components = []
        for parity in (0, 1):
            low, high = (x, y) if parity else (_UNIT, _UNIT)
            lower, upper = low, high
            for j in range(1, 17):
                m = 2 * j + parity
                den = m * (m - 1) * _UNIT**2
                low = low * x * x // den
                high = -(-high * y * y // den)
                if j % 2:
                    lower -= high
                    upper -= low
                else:
                    if j < 16:
                        lower += low
                    upper += high
            components.append((lower, upper))
        cosine, sine = components
        for _ in range(quadrant):
            cosine, sine = (-sine[1], -sine[0]), cosine
        roots.append((cosine, sine))
    return roots


def _certify(values, roots, k, part, candidate):
    # Every binary32 is an integer multiple of 2^-149. Accumulate both
    # endpoints exactly, then compare against the two rounding midpoints.
    def units(v):
        return int(v * (1 << 149))

    lower = upper = 0
    for j, z in enumerate(values):
        cosine, sine = roots[j * k % len(roots)]
        a, b = (z.imag, z.real) if part else (z.real, -z.imag)
        for coefficient, (low, high) in ((units(a), cosine), (units(b), sine)):
            first, second = coefficient * low, coefficient * high
            lower += min(first, second)
            upper += max(first, second)
    adjacent = torch.nextafter(candidate, torch.tensor([-torch.inf, torch.inf]))
    left, right = [units(v) + units(candidate.item()) for v in adjacent.tolist()]
    assert left * _UNIT < 2 * lower <= 2 * upper < right * _UNIT


class PrimeTransform(Call):
    def run(self, replace):
        raw, = super().run(replace)
        x = replace(self.arguments["self"])
        widened = x.to(torch.complex128 if x.is_complex() else torch.float64)
        precise, = self.run_as_it_is(lambda _: widened)
        result = torch.view_as_real(raw)
        rounded = torch.view_as_real(precise.to(raw.dtype))
        indices = ((result.double() - rounded.double()).abs() > 1e-5).nonzero().tolist()
        if indices:
            roots = _roots(x.numel())
            values = x.tolist()
            sign = -1 if self.arguments.get("forward", True) else 1
            for k, part in indices:
                _certify(values, roots, sign * k, part, rounded[k, part])
                result[k, part] = rounded[k, part]
        return [raw]


def transform(op, **kwargs):
    x = kwargs["self"]
    if x.numel() == 1009 and kwargs["normalization"] == 0 and x.real.dtype == torch.float32:
        return PrimeTransform(op, kwargs, {})
    return call(op, **kwargs)
