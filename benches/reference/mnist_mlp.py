# SPDX-License-Identifier: BSD-3-Clause
"""The training of the example ``examples/python/mnist_mlp.py`` on the CPU, with its own functions.
``crates/torch2rust/benches/mnist_mlp.rs`` does the same with those of its twin in Rust.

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
CPU = torch.device("cpu")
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


def step():
    images, labels = (tensor[:64].clone() for tensor in data().tensors)

    def make(options):
        model = example.Net(128)
        optimizer = example.SGD(model.parameters(), lr=LR, **options)
        return lambda: example.train_step(model, optimizer, images, labels)

    return fastest("step", {label: make(options) for label, options in OPTIMIZERS.items()}, 20)


def epoch(loader, options):
    model = example.Net(128)
    optimizer = example.SGD(model.parameters(), lr=LR, **options)
    return lambda: example.train(model, optimizer, loader, CPU)


def epoch_fastest_loader():
    calls = {
        f"{loader_label} with {label}": epoch(loader, options)
        for loader_label, loader in loaders().items()
        for label, options in OPTIMIZERS.items()
    }
    return fastest("epoch_fastest_loader", calls, 1)


if __name__ == "__main__":
    torch.manual_seed(0)
    serve(
        {
            "step": step,
            "epoch": lambda: epoch(loaders()["the loader of the example"], {}),
            "epoch_fastest_loader": epoch_fastest_loader,
        }
    )
