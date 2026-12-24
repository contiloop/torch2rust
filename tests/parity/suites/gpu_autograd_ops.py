# SPDX-License-Identifier: BSD-3-Clause
"""The calls of ``autograd_ops`` for a GPU, which has no ``float64``, and some that only a GPU needs.

The reference runs on the CPU, because PyTorch 2.12.1 writes wrong elements for some of these calls on
``mps``; see ``gpu_aten_ops``. Attention consists of other operators, as on ``mps``, instead of the kernel
of the CPU, which has no second derivative.

Only the case ``moves`` runs on ``mps``. Its first output is a JSON list that has for each move the name of
the node and where the gradient is, with which type. The others are the gradients. Without a GPU there is
only an empty list.
"""

import json

import torch
from parity import Case
from suites import aten_ops, autograd_ops, gpu_aten_ops
from suites.aten_ops import T, call, dtype


def on_gpu(call):
    return dict(call, args={name: gpu_aten_ops.on_gpu(value) for name, value in call["args"].items()})


def only_here():
    """Operators whose calls in ``autograd_ops`` ask for ``float64`` or draw random numbers."""
    for size, layout in [([3, 4], "contiguous"), ([2, 3, 4], "permuted"), ([6], "contiguous"), ([0, 3], "contiguous")]:
        a = T(size, "float32", layout)
        for p, train in [(0.0, True), (1.0, True), (0.5, False)]:
            yield call("dropout", input=a, p=p, train=train)
            yield call("dropout_", self=a, p=p, train=train)
        for p in [1, 2, 3]:
            yield call("norm.ScalarOpt_dtype", self=a, p=p, dtype=dtype("float32"))
            yield call("norm.ScalarOpt_dim_dtype", self=a, p=p, dim=[0], keepdim=p == 2, dtype=dtype("float32"))


MOVES = [
    ["mps", "cpu", "float32"],
    ["cpu", "mps", "float32"],
    ["mps", "cpu", "float16"],
    ["cpu", "mps", "float16"],
    ["mps", "mps", "float16"],
]


def moves():
    """The gradient of a tensor that goes from one device to another, by way of a transposed view."""
    if not gpu_aten_ops.HAS_MPS:
        return [torch.frombuffer(bytearray(b"[]"), dtype=torch.uint8)]
    records, grads = [], []
    for start, end, kind in MOVES:
        x = aten_ops.pattern(12, torch.float32, 13).reshape(3, 4).to(start).requires_grad_()
        y = torch.ops.aten.to.device(x.t(), torch.device(end), getattr(torch, kind))
        y.backward(aten_ops.pattern(12, torch.float32, 19).reshape(4, 3).to(y))
        records.append([type(y.grad_fn).__name__, x.grad.device.type, str(x.grad.dtype).removeprefix("torch.")])
        grads.append(x.grad.cpu())
    return [torch.frombuffer(bytearray(json.dumps(records).encode()), dtype=torch.uint8), *grads]


def cases():
    torch.backends.cuda.enable_flash_sdp(False)  # The switch is the same for the CPU.
    yield from autograd_ops.cases(on_gpu)
    yield autograd_ops.family("only_here", only_here())
    yield Case("moves", "to", moves, args={"moves": MOVES})
