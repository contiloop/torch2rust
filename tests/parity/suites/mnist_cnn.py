# SPDX-License-Identifier: BSD-3-Clause
"""The example ``examples/python/mnist_cnn.py`` with the real data.

``steps`` has the parameters before the training, the images of 100 batches by their numbers, the gradients of
the first step, and the losses of all steps, computed in ``float64``.

In ``float32``, PyTorch has no single answer to compare with. Adam divides a gradient by its own size, so
rounding errors of gradients close to 0 change the parameters as much as real gradients do, and the losses drift
apart. On an M4 Pro, the greatest relative distances from the losses in ``float64`` over the 100 steps are:

- 1.2e-1 on the CPU, where NNPACK computes the convolutions, with more than 1e-3 from step 9 on,
- 5.3e-3 on the CPU without NNPACK, with more than 1e-3 from step 77 on,
- 1.1e-2 on ``mps``, with more than 1e-3 from step 69 on.
"""

# Depends on examples/python/mnist_cnn.py examples/python/mnist_mlp.py

import sys
from pathlib import Path

import torch
from suites import gpu_cuda
from parity import Case
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/python"))

import mnist_cnn as example  # noqa: E402

DEVICE = torch.device("cuda" if gpu_cuda.ENABLED else "cpu")
SEED = 0
STEPS = 100
BATCH_SIZE = 64


def steps(train_data):
    torch.manual_seed(SEED)
    model = example.Net().to(DEVICE)
    params = [param.detach().clone() for param in model.parameters()]
    batches = torch.randperm(len(train_data))[: STEPS * BATCH_SIZE].reshape(STEPS, BATCH_SIZE)
    model.double()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    grads, losses = [], []
    for images, labels in DataLoader(train_data, batch_sampler=batches.tolist()):
        losses.append(example.train_step(model, optimizer, images.double().to(DEVICE), labels.to(DEVICE)))
        grads = grads or [param.grad.clone() for param in model.parameters()]
    return [*params, batches, *grads, torch.stack(losses)]


def cases():
    train_data = example.read(ROOT / "data/mnist", "train")
    yield Case("steps", "training", lambda: steps(train_data))
