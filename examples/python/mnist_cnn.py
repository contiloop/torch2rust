# SPDX-License-Identifier: BSD-3-Clause
"""Trains a convolutional network to read the handwritten digits of MNIST.

    cargo xtask data                     # downloads the images, once
    python examples/python/mnist_cnn.py
    python examples/python/mnist_cnn.py --device mps --epochs 5 --save mnist.pt

``examples/rust/mnist_cnn`` is the same program in Rust. The function that reads the images is that of the
example ``mnist_mlp``.
"""

import argparse
from pathlib import Path

import torch
from mnist_mlp import read


class Net(torch.nn.Module):
    """Two convolutions, which look at 3 * 3 pixels at a time, and two linear layers. The input has 28 * 28
    pixels, and the output a score for each digit."""

    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(1, 32, 3)
        self.conv2 = torch.nn.Conv2d(32, 64, 3)
        self.pool = torch.nn.MaxPool2d(2)
        # Each convolution takes 2 pixels from the height and the width, and the pooling halves them.
        self.hidden = torch.nn.Linear(64 * 12 * 12, 128)
        self.output = torch.nn.Linear(128, 10)

    def forward(self, images):
        # The images come as rows of 784 numbers, and a convolution wants one channel of 28 * 28.
        x = images.view(-1, 1, 28, 28)
        x = self.conv1(x).relu()
        x = self.conv2(x).relu()
        x = self.pool(x).view(-1, 64 * 12 * 12)
        x = self.hidden(x).relu()
        return self.output(x)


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

    model = Net()
    if options.load:
        model.load_state_dict(torch.load(options.load, map_location=device))
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, options.epochs + 1):
        loss = train(model, optimizer, train_loader, device)
        accuracy = 100 * test(model, test_loader, device)
        print(f"epoch {epoch}: loss {loss:.4f}, accuracy {accuracy:.2f} %")
    if options.save:
        torch.save(model.state_dict(), options.save)


if __name__ == "__main__":
    main()
