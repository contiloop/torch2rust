# SPDX-License-Identifier: BSD-3-Clause
"""Reduced precision steps round intermediate results on the reference GPU."""
from suites import gpu_cuda, optim_steps


def cases():
    yield from optim_steps.reduced_steps(gpu_cuda.DEVICE)
