# SPDX-License-Identifier: BSD-3-Clause
"""The calls of ``autograd_ops`` for a GPU, which has no ``float64``.

The reference runs on the CPU, because PyTorch 2.12.1 writes wrong elements for some of these calls on
``mps``; see ``gpu_aten_ops``.
"""

from suites import autograd_ops, gpu_aten_ops


def on_gpu(call):
    return dict(call, args={name: gpu_aten_ops.on_gpu(value) for name, value in call["args"].items()})


def cases():
    yield from autograd_ops.cases(on_gpu)
