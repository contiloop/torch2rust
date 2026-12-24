# SPDX-License-Identifier: BSD-3-Clause
"""The network of the MNIST example, trained for 100 steps on random images.

The case ``data`` has the images and labels of ten batches. The other cases have the gradients of the first
step as their first outputs, in the order of the parameters, and then the losses of all steps.
"""

import torch
from parity import Case
from torch import nn

STEPS = 100
BATCHES = 10
TRAININGS = [
    ("SGD", {"lr": 0.1}),
    ("SGD", {"lr": 0.05, "momentum": 0.9, "weight_decay": 1e-4}),
    ("Adam", {"lr": 1e-3}),
    ("AdamW", {"lr": 1e-3, "weight_decay": 0.05}),
]


def data():
    generator = torch.Generator().manual_seed(4)
    images = torch.rand(BATCHES, 64, 1, 28, 28, generator=generator)
    return images, torch.randint(10, (BATCHES, 64), generator=generator)


IMAGES, LABELS = data()


def train(name, options):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10))
    optimizer = getattr(torch.optim, name)(model.parameters(), **options)
    criterion, grads, losses = nn.CrossEntropyLoss(), [], []
    for step in range(STEPS):
        optimizer.zero_grad()
        loss = criterion(model(IMAGES[step % BATCHES]), LABELS[step % BATCHES])
        loss.backward()
        if step == 0:
            grads = [param.grad.clone() for param in model.parameters()]
        optimizer.step()
        losses.append(loss.detach())
    return [*grads, torch.stack(losses)]


def cases():
    yield Case("data", "data", lambda: [IMAGES, LABELS])
    for name, options in TRAININGS:
        run = lambda name=name, options=options: train(name, options)
        yield Case(f"{name} {options}", "training", run, args={"name": name, "options": options})
