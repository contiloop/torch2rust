# SPDX-License-Identifier: BSD-3-Clause
"""Exact values of elementary functions, to measure the errors of our own.

PyTorch returns results that are rounded already, so the values come from mpmath with 40 digits. Each
is a sum of two numbers of 64 bits: the nearest one, and the rest.
"""

import math
import random

import mpmath
import torch
from parity import Case

R = random.Random(0)


def uniform(low, high, count=1500):
    return [R.uniform(low, high) for _ in range(count)]


def powers(low, high, count=1500):
    """Magnitudes that are spread over the exponents, with both signs."""
    return [R.choice([-1, 1]) * R.uniform(1, 2) * 2.0 ** R.randint(low, high) for _ in range(count)]


# Near these places a result loses digits or the method changes.
def around(*places):
    steps = [2.0**-k for k in range(2, 53, 3)]
    return [p * (1 + s * sign) + (p == 0) * s * sign for p in places for s in steps for sign in (-1, 1)]


PI_MULTIPLES = [math.nextafter(k * math.pi / 2, d) for k in range(-40, 41) for d in (-math.inf, math.inf)]
DOMAINS = {
    "exp": uniform(-745, 709) + uniform(-1, 1) + powers(-40, 2) + around(0, -708.396, 709.78, 0.34657),
    "log": [abs(x) for x in powers(-1074, 1023)] + uniform(0.5, 2) + around(1, 0.70710678, 1.41421356),
    "log1p": uniform(-1, 1) + powers(-60, -1) + [abs(x) for x in powers(0, 1023)] + around(-1, -0.29289, 0.41421),
    "tanh": uniform(-20, 20) + uniform(-1, 1) + powers(-60, 0) + around(0.7, 20),
    "sin": uniform(-10, 10) + uniform(-1e6, 1e6) + powers(-60, 60) + PI_MULTIPLES,
    "cos": uniform(-10, 10) + uniform(-1e6, 1e6) + powers(-60, 60) + PI_MULTIPLES,
    "erf": uniform(-6, 6) + powers(-60, 0) + around(0.84375, 1.25, 1 / 0.35),
}


def cases():
    for name, numbers in DOMAINS.items():
        x = torch.tensor([x for x in numbers if math.isfinite(x)], dtype=torch.float64)
        if name == "log":
            x = x[x > 0]
        if name == "log1p":
            x = x[x > -1]

        def exact(x, function=getattr(mpmath, name)):
            with mpmath.workdps(40):
                results = [function(mpmath.mpf(v)) for v in x.tolist()]
                nearest = [float(r) for r in results]
                rest = [float(r - n) if math.isfinite(n) else 0.0 for r, n in zip(results, nearest)]
            return torch.tensor(nearest, dtype=torch.float64), torch.tensor(rest, dtype=torch.float64)

        yield Case(name, name, exact, {"x": x})
