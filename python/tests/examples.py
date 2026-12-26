# SPDX-License-Identifier: BSD-3-Clause
"""The programs of ``examples/python`` with either module.

    python python/tests/examples.py torch2rust mnist_mlp --epochs 1      # runs an example
    python python/tests/examples.py                                      # compares three epochs

An example imports PyTorch. For torch2rust, only the lines with the imports change (``rewrite.py``), so there
is no second copy of it. Without arguments, this trains the networks for MNIST for three epochs with each
module on each device and compares how many digits they read correctly. ``cargo xtask training`` does that.
"""

import importlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rewrite import ROOT, load  # noqa: E402

SEED = 0
EPOCHS = 3
# R30 of the specification: the accuracies may differ by half a percent.
MOST = 0.005


def example(name, module):
    return load(f"examples/python/{name}.py", module)


def has_data():
    return (ROOT / "data/mnist/train-images-idx3-ubyte").exists() and (ROOT / "data/tinyshakespeare.txt").exists()


def optimizer_of(name, model, torch, **options):
    kind, lr = {"mnist_mlp": ("SGD", 0.1), "mnist_cnn": ("Adam", 1e-3), "char_gpt": ("AdamW", 3e-4)}[name]
    return getattr(torch.optim, kind)(model.parameters(), **{"lr": lr, **options})


def network(name, module):
    program = example(name, module)
    return program.Net(128) if name == "mnist_mlp" else program.Net()


def accuracy(name, module, device):
    """The mean loss of each epoch, and the accuracy at the end."""
    program, reader = example(name, module), example("mnist_mlp", module)
    module.manual_seed(SEED)
    loaders = [
        module.utils.data.DataLoader(reader.read(ROOT / "data/mnist", part), batch_size=size, shuffle=part == "train")
        for part, size in (("train", 64), ("t10k", 1000))
    ]
    model = network(name, module).to(device)
    optimizer = optimizer_of(name, model, module)
    losses = [program.train(model, optimizer, loaders[0], module.device(device)) for _ in range(EPOCHS)]
    return losses, program.test(model, loaders[1], module.device(device))


def compare():
    torch, torch2rust = (importlib.import_module(name) for name in ("torch", "torch2rust"))
    devices = ["cpu"]
    if torch.backends.mps.is_available() and torch2rust.backends.mps.is_available():
        devices.append("mps")
    else:
        print("skipped: there is no device mps")
    if torch2rust.cuda.is_available() and torch.cuda.is_available():
        devices = ["cuda"]
    failed = []
    for name in ("mnist_mlp", "mnist_cnn"):
        for device in devices:
            results = []
            for module in (torch, torch2rust):
                start = time.perf_counter()
                losses, reached = accuracy(name, module, device)
                results.append(reached)
                numbers = " ".join(f"{loss:.4f}" for loss in losses)
                seconds = time.perf_counter() - start
                print(f"{name} {device} {module.__name__:10} losses {numbers}, accuracy {100 * reached:.2f} %, {seconds:.1f} s", flush=True)
            if abs(results[0] - results[1]) > MOST:
                failed.append(f"{name} on {device}")
    if failed:
        sys.exit(f"the accuracies differ by more than {100 * MOST} %: {', '.join(failed)}")


def main():
    if sys.argv[1:] == ["--check"]:
        assert has_data()
        for module in ("torch", "torch2rust"):
            for name in ("mnist_mlp", "mnist_cnn", "char_gpt"):
                example(name, importlib.import_module(module))
        return
    if len(sys.argv) == 1:
        compare()
        return
    module, name = sys.argv[1:3]
    program = example(name, importlib.import_module(module))
    sys.argv = [name, *sys.argv[3:]]
    program.main()


if __name__ == "__main__":
    main()
