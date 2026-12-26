# SPDX-License-Identifier: BSD-3-Clause
"""The programs of ``examples/python`` with both modules, where only the imports differ (``examples.py``): their
first steps, and the whole programs with little data. ``cargo xtask training`` trains with all of it."""

import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch2rust
from compare import MODULES
from examples import example, network, optimizer_of

HERE = Path(__file__).resolve().parent
DEVICES = ["cpu"] + ["mps"] * (torch.backends.mps.is_available() and torch2rust.backends.mps.is_available())
if torch2rust.cuda.is_available() and torch.cuda.is_available():
    DEVICES.append("cuda")
# As in the tests of the examples in Rust.
LOSS_TOLERANCE = 1e-3


def write_images(folder):
    """Files like those of MNIST with fewer images: noise, and a bright square that tells the digit."""
    generator = np.random.default_rng(0)
    for part, count in (("train", 1500), ("t10k", 300)):
        labels = generator.integers(0, 10, count, dtype=np.uint8)
        images = generator.integers(0, 120, (count, 28, 28), dtype=np.uint8)
        for image, label in zip(images, labels):
            row, column = 2 + label // 5 * 13, 1 + label % 5 * 5
            image[row : row + 8, column : column + 5] += 80
        (folder / f"{part}-images-idx3-ubyte").write_bytes(struct.pack(">IIII", 2051, count, 28, 28) + images.tobytes())
        (folder / f"{part}-labels-idx1-ubyte").write_bytes(struct.pack(">II", 2049, count) + labels.tobytes())


@pytest.fixture(scope="module")
def images(tmp_path_factory):
    folder = tmp_path_factory.mktemp("mnist")
    write_images(folder)
    return folder


@pytest.fixture(scope="module")
def text(tmp_path_factory):
    file = tmp_path_factory.mktemp("text") / "text.txt"
    file.write_text((HERE.parent.parent / "examples/python/char_gpt.py").read_text() * 3)
    return file


def losses_of(name, device, steps, images, text, double):
    results = []
    for module in MODULES:
        program = example(name, module)
        module.manual_seed(0)
        if name == "char_gpt":
            data = program.Text(text)
            model = program.GPT(len(data.chars)).to(device)
            starts = module.randint(len(data.train) - program.CONTEXT, (steps, program.BATCH_SIZE))
            batches = [program.windows(data.train, start) for start in starts]
        else:
            data = example("mnist_mlp", module).read(images, "train")
            model = network(name, module).to(device)
            batches = list(module.utils.data.DataLoader(data, 64, shuffle=True))[:steps]
        if double:
            model.double()
            batches = [(x.double(), y) for x, y in batches]
        optimizer = optimizer_of(name, model, module)
        losses = [program.train_step(model, optimizer, x.to(device), y.to(device)) for x, y in batches]
        results.append([loss.item() for loss in losses])
    return results


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("name, steps, double", [("mnist_mlp", 20, False), ("mnist_cnn", 5, False), ("mnist_cnn", 15, True), ("char_gpt", 6, False)])
def test_first_steps(name, steps, double, device, images, text):
    """With Adam, the losses of a network with convolutions drift apart in ``float32`` after a few steps, also
    between the devices of PyTorch (``tests/parity/suites/mnist_cnn.py`` has the numbers)."""
    if double and device != "cpu":
        pytest.skip(f"{device} has no float64 in torch2rust")
    expected, actual = losses_of(name, device, steps, images, text, double)
    assert len(expected) == steps
    np.testing.assert_allclose(actual, expected, rtol=LOSS_TOLERANCE)


def run(module, name, *options):
    command = [sys.executable, str(HERE / "examples.py"), module, name, *map(str, options)]
    done = subprocess.run(command, capture_output=True, text=True, timeout=240, check=False)
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


@pytest.mark.parametrize("device", DEVICES)
def test_programs_for_images(device, images, tmp_path):
    """Each program continues with the parameters that the other module has saved."""
    data = ["--data", images, "--device", device]
    outputs = {}
    for module in ("torch", "torch2rust"):
        outputs[module] = run(module, "mnist_mlp", *data, "--epochs", 2, "--save", tmp_path / f"{module}.pt")
    assert outputs["torch"] == outputs["torch2rust"]
    more = [
        run(module, "mnist_mlp", *data, "--epochs", 1, "--workers", 2, "--load", tmp_path / f"{other}.pt")
        for module, other in (("torch", "torch2rust"), ("torch2rust", "torch"))
    ]
    assert more[0] == more[1] and "epoch 1" in more[0]


def test_program_for_text(text):
    options = ["--data", text, "--steps", 3, "--length", 20]
    assert run("torch", "char_gpt", *options) == run("torch2rust", "char_gpt", *options)
