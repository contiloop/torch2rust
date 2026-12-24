# SPDX-License-Identifier: BSD-3-Clause
"""The training of the example ``examples/python/mnist_mlp.py``, with its own functions.
``crates/torch2rust/benches/mnist_mlp.rs`` does the same with those of its twin in Rust. Names with
``gpu_`` train on ``mps`` and wait for it at the end of a call.

PyTorch has several implementations of SGD and several ways to load batches, and the fastest depends on the
machine. ``step`` and ``epoch_fastest_loader`` try them first, take the fastest, and name it on the standard
error. ``epoch`` is the program as it is.
"""

import sys
from pathlib import Path

import torch
from harness import fastest, serve
from torch.utils.data import BatchSampler, DataLoader, RandomSampler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples/python"))

import mnist_mlp as example  # noqa: E402

# So small that thousands of epochs change nothing that matters for the speed.
LR = 1e-9
CPU, GPU = torch.device("cpu"), torch.device("mps")
OPTIMIZERS = {"the default": {}, "foreach": {"foreach": True}, "fused": {"fused": True}}


def data():
    return example.read(ROOT / "data/mnist", "train")


def loaders():
    """The loader of the example, the same with two processes, and one that asks the dataset for the images
    of a whole batch, which the documentation of PyTorch recommends for datasets that can do that."""
    dataset = data()
    batches = BatchSampler(RandomSampler(dataset), 64, drop_last=False)
    return {
        "the loader of the example": DataLoader(dataset, 64, shuffle=True),
        "two workers": DataLoader(dataset, 64, shuffle=True, num_workers=2),
        "whole batches": DataLoader(dataset, sampler=batches, batch_size=None),
    }


def step(device, count=1):
    images, labels = (tensor[:64].to(device, copy=True) for tensor in data().tensors)

    def make(options):
        model = example.Net(128).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=LR, **options)

        def call():
            for _ in range(count):
                example.train_step(model, optimizer, images, labels)
            if device == GPU:
                torch.mps.synchronize()

        return call

    return fastest(f"step on {device}", {label: make(options) for label, options in OPTIMIZERS.items()}, 20)


def epoch(loader, device):
    model = example.Net(128).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)
    return lambda: example.train(model, optimizer, loader, device)


def epoch_fastest_loader(device):
    epochs = {label: epoch(loader, device) for label, loader in loaders().items()}
    return fastest(f"epoch_fastest_loader on {device}", epochs, 1)


def benchmarks(prefix, device):
    return {
        f"{prefix}step": lambda: step(device),
        f"{prefix}epoch": lambda: epoch(loaders()["the loader of the example"], device),
        f"{prefix}epoch_fastest_loader": lambda: epoch_fastest_loader(device),
    }


if __name__ == "__main__":
    torch.manual_seed(0)
    all_benchmarks = benchmarks("", CPU)
    if torch.backends.mps.is_available():
        all_benchmarks |= benchmarks("gpu_", GPU) | {"gpu_step_x16": lambda: step(GPU, 16)}
    serve(all_benchmarks)
