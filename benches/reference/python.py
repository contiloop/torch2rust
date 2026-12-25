# SPDX-License-Identifier: BSD-3-Clause
"""The same Python program with PyTorch and with the Python package of torch2rust, which
``cargo xtask bench`` names in ``BENCH_MODULE``: training steps of the three programs of ``examples/python``,
and calls so small that the way from Python to the operator is most of them. Names with ``gpu_`` compute on
``mps`` and wait for it at the end of a call.

For a step, PyTorch uses the fastest of its implementations of the optimizer. torch2rust has one.
"""

import importlib
import os
import sys
from pathlib import Path

from harness import fastest, serve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/tests"))

from examples import example, network, optimizer_of  # noqa: E402

torch = importlib.import_module(os.environ.get("BENCH_MODULE", "torch"))
IS_PYTORCH = torch.__name__ == "torch"

# So small that thousands of steps change nothing that matters for the speed.
LR = 1e-9
OPTIMIZERS = {"the default": {}, "foreach": {"foreach": True}, "fused": {"fused": True}}
# A step on the GPU is short next to the wait for it.
GPU_STEPS = 8


def inputs(name, device):
    """A new network and one batch."""
    if name == "char_gpt":
        program = example(name, torch)
        text = program.Text(ROOT / "data/tinyshakespeare.txt")
        starts = torch.arange(program.BATCH_SIZE) * 1000
        return program.GPT(len(text.chars)).to(device), *(x.to(device) for x in program.windows(text.train, starts))
    images, labels = torch.rand(64, 784, device=device), torch.randint(10, (64,), device=device)
    return network(name, torch).to(device), images, labels


def step(name, device, count):
    def make(options):
        program = example(name, torch)
        model, x, y = inputs(name, device)
        optimizer = optimizer_of(name, model, torch, lr=LR, **options)

        def call():
            for _ in range(count):
                program.train_step(model, optimizer, x, y)
            if device == "mps":
                torch.mps.synchronize()

        return call

    choices = OPTIMIZERS if IS_PYTORCH else {"the default": {}}
    return lambda: fastest(f"{name} on {device}", {label: make(options) for label, options in choices.items()}, 10)


def small():
    x, y = torch.rand(4), torch.rand(4)
    leaf = torch.rand(4, requires_grad=True)
    layer = torch.nn.Linear(4, 4)
    batch = torch.rand(2, 4)
    items = [torch.rand(3, 32, 32) for _ in range(64)]
    dataset = torch.utils.data.TensorDataset(torch.rand(6400, 16), torch.arange(6400))

    def load():
        for _ in torch.utils.data.DataLoader(dataset, 64, shuffle=True):
            pass

    return {
        "add_4": lambda: x + y,
        "add_scalar_4": lambda: x + 1.5,
        "sum_dim_4": lambda: x.sum(dim=0, keepdim=True),
        "index_4": lambda: x[1:3],
        "item": lambda: x[0].item(),
        "shape": lambda: x.shape[0],
        "add_with_grad_4": lambda: leaf + y,
        "backward_4": lambda: (leaf * y).sum().backward(),
        "linear_4": lambda: layer(batch),
        "stack_64_images": lambda: torch.stack(items),
        "load_100_batches": load,
    }


def benchmarks():
    names = ("mnist_mlp", "mnist_cnn", "char_gpt")
    result = {f"step_{name}": step(name, "cpu", 1) for name in names}
    if torch.backends.mps.is_available():
        result |= {f"gpu_step_{name}_x{GPU_STEPS}": step(name, "mps", GPU_STEPS) for name in names}
    return result | {name: lambda call=call: call for name, call in small().items()}


if __name__ == "__main__":
    torch.manual_seed(0)
    serve(benchmarks())
