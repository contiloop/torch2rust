# SPDX-License-Identifier: BSD-3-Clause
"""Trains a small network to read the handwritten digits of MNIST.

    cargo xtask data                     # downloads the images, once
    python examples/python/mnist_mlp.py
    python examples/python/mnist_mlp.py --device mps --epochs 5 --save mnist.pt

``examples/rust/mnist_mlp`` is the same program in Rust.
"""

import argparse
from pathlib import Path

import numpy as np
import torch


class Net(torch.nn.Module):
    """Two linear layers with ``width`` numbers between them. The input has 28 * 28 pixels, and the output a
    score for each digit."""

    def __init__(self, width):
        super().__init__()
        self.hidden = torch.nn.Linear(28 * 28, width)
        self.output = torch.nn.Linear(width, 10)

    def forward(self, images):
        x = self.hidden(images).relu()
        return self.output(x)


def read_idx(path):
    """Reads a file in the format IDX: two zeros, the type of the elements, the number of dimensions, the
    size of each as four bytes, and then the elements."""
    data = np.fromfile(path, dtype=np.uint8)
    end = 4 + 4 * int(data[3])
    return torch.from_numpy(data[end:].reshape(data[4:end].view(">u4").tolist()))


def read(folder, part):
    """The images as rows of 784 numbers from 0 to 1, and the digits on them. ``part`` is ``train`` or
    ``t10k``, which has the images for tests."""
    images = read_idx(folder / f"{part}-images-idx3-ubyte")
    labels = read_idx(folder / f"{part}-labels-idx1-ubyte")
    images = images.reshape(-1, 28 * 28).to(torch.float32) / 255
    return torch.utils.data.TensorDataset(images, labels.to(torch.int64))


def train_step(model, optimizer, images, labels):
    """Changes the parameters a little, so that the loss for these images gets smaller. Returns the loss."""
    optimizer.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(images), labels)
    loss.backward()
    optimizer.step()
    return loss.detach()


def train(model, optimizer, loader, device):
    """Trains with every image once. Returns the mean of the losses."""
    model.train()
    # The sum stays on the device, because a GPU has to finish its work before a number can be read.
    total = torch.zeros((), device=device)
    for images, labels in loader:
        total += train_step(model, optimizer, images.to(device), labels.to(device))
    return total.item() / len(loader)


@torch.no_grad()
def test(model, loader, device):
    """The part of the images whose digit the model reads correctly."""
    model.eval()
    correct = torch.zeros((), device=device)
    for images, labels in loader:
        digits = model(images.to(device)).argmax(1)
        correct += digits.eq(labels.to(device)).sum()
    return correct.item() / len(loader.dataset)


def main():
    parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--device", default="cpu", help="where to compute: cpu, mps or cuda")
    parser.add_argument("--epochs", type=int, default=3, help="how often to train with all images")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the random numbers")
    parser.add_argument("--workers", type=int, default=0, help="processes that load the images")
    parser.add_argument("--data", type=Path, default="data/mnist", help="the folder with the files of MNIST")
    parser.add_argument("--load", type=Path, help="start with the parameters in this file")
    parser.add_argument("--save", type=Path, help="save the parameters at the end")
    options = parser.parse_args()
    device = torch.device(options.device)
    torch.manual_seed(options.seed)

    train_loader = torch.utils.data.DataLoader(
        read(options.data, "train"), batch_size=64, shuffle=True, num_workers=options.workers
    )
    test_loader = torch.utils.data.DataLoader(
        read(options.data, "t10k"), batch_size=1000, num_workers=options.workers
    )

    model = Net(128)
    if options.load:
        model.load_state_dict(torch.load(options.load, map_location=device))
    model.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(1, options.epochs + 1):
        loss = train(model, optimizer, train_loader, device)
        accuracy = 100 * test(model, test_loader, device)
        print(f"epoch {epoch}: loss {loss:.4f}, accuracy {accuracy:.2f} %")
    if options.save:
        torch.save(model.state_dict(), options.save)


if __name__ == "__main__":
    main()
