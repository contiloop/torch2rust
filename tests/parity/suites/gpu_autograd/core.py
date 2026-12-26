# SPDX-License-Identifier: BSD-3-Clause

import json

import torch
from suites import aten_ops, gpu_aten_ops, gpu_cuda

MOVES = [
    [gpu_cuda.DEVICE, "cpu", "float32"],
    ["cpu", gpu_cuda.DEVICE, "float32"],
    [gpu_cuda.DEVICE, "cpu", "float16"],
    ["cpu", gpu_cuda.DEVICE, "float16"],
    [gpu_cuda.DEVICE, gpu_cuda.DEVICE, "float16"],
]


def moves():
    """The gradient of a tensor that goes from one device to another, by way of a transposed view."""
    if not gpu_cuda.ENABLED and not gpu_aten_ops.HAS_MPS:
        return [torch.frombuffer(bytearray(b"[]"), dtype=torch.uint8)]
    records, grads = [], []
    for start, end, kind in MOVES:
        x = aten_ops.pattern(12, torch.float32, 13).reshape(3, 4).to(start).requires_grad_()
        y = torch.ops.aten.to.device(x.t(), torch.device(end), getattr(torch, kind))
        y.backward(aten_ops.pattern(12, torch.float32, 19).reshape(4, 3).to(y))
        records.append([type(y.grad_fn).__name__, x.grad.device.type, str(x.grad.dtype).removeprefix("torch.")])
        grads.append(x.grad.cpu())
    return [torch.frombuffer(bytearray(json.dumps(records).encode()), dtype=torch.uint8), *grads]
