# SPDX-License-Identifier: BSD-3-Clause
"""The example ``examples/python/mnist_mlp.py`` with the real data.

- ``steps`` has the parameters before the training, the images of 100 batches by their numbers, the
  gradients of the first step, and the losses of all steps.
- ``epochs`` has the mean loss and the accuracy after each of three epochs, for the seed 0.
"""

# Depends on examples/python/mnist_mlp.py

import sys
from pathlib import Path

import torch
from suites import gpu_cuda
from parity import Case
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "examples/python"))

import mnist_mlp as example  # noqa: E402

SEED = 0
STEPS = 100
BATCH_SIZE = 64
EPOCHS = 3
DEVICE = torch.device("cuda" if gpu_cuda.ENABLED else "cpu")


def make():
    model = example.Net(128).to(DEVICE)
    return model, torch.optim.SGD(model.parameters(), lr=0.1)


def steps(train_data):
    torch.manual_seed(SEED)
    model, optimizer = make()
    params = [param.detach().clone() for param in model.parameters()]
    batches = torch.randperm(len(train_data))[: STEPS * BATCH_SIZE].reshape(STEPS, BATCH_SIZE)
    grads, losses = [], []
    for images, labels in DataLoader(train_data, batch_sampler=batches.tolist()):
        losses.append(example.train_step(model, optimizer, images.to(DEVICE), labels.to(DEVICE)))
        grads = grads or [param.grad.clone() for param in model.parameters()]
    return [*params, batches, *grads, torch.stack(losses)]


def epochs(train_data, test_data):
    torch.manual_seed(SEED)
    train_loader = DataLoader(train_data, BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, 1000)
    model, optimizer = make()
    results = []
    for _ in range(EPOCHS):
        loss = example.train(model, optimizer, train_loader, DEVICE)
        results.append([loss, example.test(model, test_loader, DEVICE)])
    return torch.tensor(results, dtype=torch.float64)


def cases():
    train_data, test_data = (example.read(ROOT / "data/mnist", part) for part in ["train", "t10k"])
    yield Case("steps", "training", lambda: steps(train_data))
    yield Case("epochs", "training", lambda: epochs(train_data, test_data), args={"seed": SEED})
