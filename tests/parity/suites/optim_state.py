# SPDX-License-Identifier: BSD-3-Clause
"""Trainings that stop in the middle, are saved, and go on.

The first output of a case is the file that ``torch.save`` wrote after ``STEPS`` steps, with the ``state_dict``
of the model and of the optimizer. The parameters after as many steps more follow. ``args["param_groups"]``
is what the file says about the options.

``optim_state.py <folder>`` goes on with every file ``<number of the case>.pt`` in the folder, which torch2rust
wrote, and writes the parameters to ``<number>.out.pt``.
"""

import io
import sys
from pathlib import Path

import torch
from parity import Case
from torch import nn

STEPS = 5
# Each has the options of the groups. A second group has the last layer.
TRAININGS = [
    ("SGD", [{"lr": 0.1}], False),
    ("SGD", [{"lr": 0.1, "momentum": 0.9, "nesterov": True}], True),
    ("SGD", [{"lr": 0.1, "momentum": 0.9, "weight_decay": 0.1}, {"lr": 0.05, "maximize": True}], False),
    ("Adam", [{"lr": 0.1}], False),
    ("Adam", [{"lr": 0.1, "amsgrad": True, "betas": (0.5, 0.9)}, {"lr": 0.01, "weight_decay": 0.1}], True),
    ("Adam", [{"lr": 0.1, "fused": True}], False),
    ("AdamW", [{"lr": 0.1, "foreach": True, "weight_decay": 0.2}], False),
]


def training(number, seed, device="cpu"):
    """A new model with its optimizer."""
    name, groups, is_named = TRAININGS[number]
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 3), nn.Tanh(), nn.Linear(3, 2))
    if device != "cpu":
        model.to(device)
    parts = [model] if len(groups) == 1 else [model[0], model[2]]
    members = [list(part.named_parameters() if is_named else part.parameters()) for part in parts]
    groups = [{"params": params} | group for params, group in zip(members, groups)]
    return model, getattr(torch.optim, name)(groups)


def go_on(model, optimizer):
    x, y = torch.arange(24.0).reshape(6, 4) / 12 - 1, torch.arange(12.0).reshape(6, 2) / 6
    for _ in range(STEPS):
        optimizer.zero_grad()
        nn.functional.mse_loss(model(x), y).backward()
        optimizer.step()
    return [param.detach().clone() for param in model.parameters()]


def cases():
    for number, (name, groups, is_named) in enumerate(TRAININGS):
        model, optimizer = training(number, 1)
        go_on(model, optimizer)
        file = io.BytesIO()
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, file)
        file = torch.frombuffer(bytearray(file.getvalue()), dtype=torch.uint8)
        saved = optimizer.state_dict()["param_groups"]
        args = {"name": name, "groups": groups, "is_named": is_named, "param_groups": saved}
        # Loading, rather than the checkpoint itself, decides where a step
        # tensor lives. Fused Adam restores it on the parameter's device.
        states = {}
        for device in ["cpu"] + ["mps"] * torch.backends.mps.is_available():
            _, restored = training(number, 2, device)
            restored.load_state_dict(optimizer.state_dict())
            states[device] = {
                str(index): {key: value.device.type for key, value in entries.items()}
                for index, entries in restored.state_dict()["state"].items()
            }
        args["state_devices"] = states
        results = go_on(model, optimizer)
        yield Case(f"{number} {name}", "training", lambda file=file, results=results: [file, *results], args=args)


if __name__ == "__main__":
    for path in sorted(Path(sys.argv[1]).glob("?.pt")):
        saved = torch.load(path, weights_only=True)
        model, optimizer = training(int(path.stem), 2)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        torch.save(go_on(model, optimizer), path.with_suffix(".out.pt"))
