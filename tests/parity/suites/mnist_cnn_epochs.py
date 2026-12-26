# SPDX-License-Identifier: BSD-3-Clause
"""Three epochs of the example ``examples/python/mnist_cnn.py``: the mean loss and the accuracy after each, for
the seed 0. PyTorch needs more than a minute for them, so they are not in the suite ``mnist_cnn``."""

# Depends on examples/python/mnist_cnn.py examples/python/mnist_mlp.py tests/parity/suites/mnist_cnn.py

import torch
from suites import gpu_cuda
from parity import Case
from suites.mnist_cnn import BATCH_SIZE, ROOT, SEED, example
from torch.utils.data import DataLoader

EPOCHS = 3
DEVICE = torch.device("cuda" if gpu_cuda.ENABLED else "cpu")


def epochs(train_data, test_data):
    torch.manual_seed(SEED)
    train_loader = DataLoader(train_data, BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_data, 1000)
    model = example.Net().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    results = []
    for _ in range(EPOCHS):
        loss = example.train(model, optimizer, train_loader, DEVICE)
        results.append([loss, example.test(model, test_loader, DEVICE)])
    return torch.tensor(results, dtype=torch.float64)


def cases():
    train_data, test_data = (example.read(ROOT / "data/mnist", part) for part in ["train", "t10k"])
    yield Case("epochs", "training", lambda: epochs(train_data, test_data), args={"seed": SEED})
