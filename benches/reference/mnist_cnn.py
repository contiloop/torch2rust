# SPDX-License-Identifier: BSD-3-Clause
"""A training step of the example ``examples/python/mnist_cnn.py`` on the CPU and on ``mps``, with its own
function, and the operators for images. ``crates/torch2rust/benches/mnist_cnn.rs`` does the same with
torch2rust.

PyTorch has several implementations of Adam, and the fastest depends on the machine. ``step`` tries them first,
takes the fastest, and names it on the standard error.
"""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from harness import fastest, serve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/python"))

import mnist_cnn as example  # noqa: E402

# So small that thousands of steps change nothing that matters for the speed.
LR = 1e-9
OPTIMIZERS = {"the default": {}, "foreach": {"foreach": True}, "fused": {"fused": True}}
CONVOLUTIONS = {
    "conv3x3_32_64_26x26": ((64, 32, 26, 26), 64, 3, 0, 1),
    "conv1x1_64_64_26x26": ((64, 64, 26, 26), 64, 1, 0, 1),
    "depthwise3x3_64_26x26": ((64, 64, 26, 26), 64, 3, 1, 64),
    "conv3x3_64_128_56x56": ((64, 64, 56, 56), 128, 3, 1, 1),
}
IMAGES = (64, 64, 24, 24)


def step(device):
    images = torch.rand(64, 784, device=device)
    labels = torch.randint(10, (64,), device=device)

    def make(options):
        model = example.Net().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, **options)
        return lambda: example.train_step(model, optimizer, images, labels)

    return fastest(f"step on {device}", {label: make(options) for label, options in OPTIMIZERS.items()}, 10)


def convolution(settings, device):
    size, channels, kernel, padding, groups = settings
    x = torch.rand(size, device=device)
    weight = torch.rand(channels, size[1] // groups, kernel, kernel, device=device)
    bias = torch.rand(channels, device=device)
    return lambda: F.conv2d(x, weight, bias, padding=padding, groups=groups)


def convolution_backward(settings, device):
    size, channels, kernel, padding, groups = settings
    x = torch.rand(size, device=device)
    weight = torch.rand(channels, size[1] // groups, kernel, kernel, device=device)
    grad = torch.rand_like(F.conv2d(x, weight, padding=padding, groups=groups))
    options = ([1, 1], [padding, padding], [1, 1], False, [0, 0], groups, [True] * 3)
    return lambda: torch.ops.aten.convolution_backward(grad, x, weight, [channels], *options)


def max_pool2d(device):
    x = torch.rand(IMAGES, device=device)
    return lambda: F.max_pool2d(x, 2)


def max_pool2d_backward(device):
    x = torch.rand(IMAGES, device=device)
    out, indices = F.max_pool2d_with_indices(x, 2)
    grad = torch.rand_like(out)
    options = ([2, 2], [2, 2], [0, 0], [1, 1], False, indices)
    return lambda: torch.ops.aten.max_pool2d_with_indices_backward(grad, x, *options)


def avg_pool2d(device):
    x = torch.rand(IMAGES, device=device)
    return lambda: F.avg_pool2d(x, 2)


def batch_norm(device):
    x, stats = torch.rand(IMAGES, device=device), [torch.rand(64, device=device) for _ in range(4)]
    return lambda: torch.native_batch_norm(x, *stats, True, 0.1, 1e-5)


def batch_norm_backward(device):
    x, stats = torch.rand(IMAGES, device=device), [torch.rand(64, device=device) for _ in range(4)]
    out, mean, spread = torch.native_batch_norm(x, *stats, True, 0.1, 1e-5)
    grad = torch.rand_like(out)
    given = (stats[0], stats[2], stats[3], mean, spread, True, 1e-5, [True] * 3)
    return lambda: torch.ops.aten.native_batch_norm_backward(grad, x, *given)


def on_mps(prepare):
    """Four calls, and then the wait for the GPU."""

    def make():
        call = prepare("mps")

        def calls():
            for _ in range(4):
                call()
            torch.mps.synchronize()

        return calls

    return make


def benchmarks():
    functions = {"step": step}
    for name, settings in CONVOLUTIONS.items():
        functions[name] = lambda device, settings=settings: convolution(settings, device)
        functions[f"{name}_backward"] = lambda device, settings=settings: convolution_backward(settings, device)
    for function in [max_pool2d, max_pool2d_backward, avg_pool2d, batch_norm, batch_norm_backward]:
        functions[function.__name__] = function
    on_cpu = {name: lambda prepare=prepare: prepare("cpu") for name, prepare in functions.items()}
    if not torch.backends.mps.is_available():
        return on_cpu
    return on_cpu | {f"{name}_mps_x4": on_mps(prepare) for name, prepare in functions.items()}


if __name__ == "__main__":
    torch.manual_seed(0)
    serve(benchmarks())
