# SPDX-License-Identifier: BSD-3-Clause
"""What a type checker says about a program. The types were compared with those that PyTorch gives it."""

import os
import re
import subprocess
import sys
from pathlib import Path

import torch2rust

PROGRAM = """
from typing import Any, assert_type

import numpy
import torch2rust as torch
from torch2rust import Tensor
from torch2rust.nn import Parameter

def f(x: Tensor, n: int) -> Tensor:
    y = x.view(n, -1).sum(dim=0, keepdim=True) + 1
    values, indices = torch.max(y, 1)
    y[0] = 5
    y[:, None, ..., [1, 2]] += 2
    return torch.where(values > 0, y.relu(), torch.zeros_like(y))

x = torch.randn(2, 3, requires_grad=True, dtype=torch.float32)
assert_type(x.shape, torch.Size)
assert_type(torch.max(x, 0).values, Tensor)
assert_type(torch.max(x), Tensor)
assert_type(x.grad, Tensor | None)
assert_type(x.dtype, torch.dtype)
assert_type(x.item(), int | float | bool)
assert_type(x == 1, Tensor)
assert_type(-x @ x, Tensor)
assert_type(x.split(1), tuple[Tensor, ...])
assert_type(torch.nonzero(x, as_tuple=True), tuple[Tensor, ...])
assert_type(torch.nonzero(x), Tensor)
assert_type(x.to("cpu", torch.float64), Tensor)
assert_type(x.size(0), int)
assert_type(Parameter(x), Parameter)
assert_type(torch.autograd.grad(x.sum(), x), tuple[Tensor, ...])
assert_type(torch.load("file"), Any)
assert_type(torch.device("cpu").type, str)
for row in x:
    assert_type(row, Tensor)
with torch.no_grad(), torch.set_grad_enabled(False), torch.inference_mode():
    f(x, 2)

@torch.no_grad()
def g(a: int) -> int:
    return a

assert_type(g(1), int)

class Net(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU())
        self.output = torch.nn.Conv2d(1, 2, kernel_size=(3, 3), padding="same")

    def forward(self, x: Tensor) -> Tensor:
        return torch.nn.functional.softmax(self.layers(x), dim=-1)

class Items(torch.utils.data.Dataset[tuple[Tensor, int]]):
    def __len__(self) -> int:
        return 4

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        return torch.ones(3), index

assert_type(torch.nn.LSTM(2, 2), torch.nn.LSTM)
model = Net().to("cpu").train()
assert_type(model, Net)
assert_type(model.output.out_channels, int)
assert_type(model.output.weight, Tensor)
assert_type(dict(model.named_parameters()), dict[str, Parameter])
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.99))
optimizer.param_groups[0]["lr"] = 0.1
loader = torch.utils.data.DataLoader(Items(), batch_size=2, shuffle=True, num_workers=0)
for images, labels in loader:
    loss = torch.nn.functional.cross_entropy(model(images), labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
assert_type(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0), Tensor)
model.load_state_dict(model.state_dict(), strict=True)
"""

MISTAKES = """
import torch2rust as torch

x = torch.ones(2)
torch.add(x, "a")
x.view("a")
torch.no_such_thing
x.no_such_thing
torch.compile
torch.save({"a": x})
torch.cat(x)
torch.nn.Linear("a", 2)
torch.nn.LSTM("a", 2)
torch.optim.SGD(3)
torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x), batch="a")
"""


def errors(program, tmp_path):
    path = tmp_path / "program.py"
    path.write_text(program)
    command = [sys.executable, "-m", "mypy", "--strict", "--cache-dir", str(tmp_path / "cache"), str(path)]
    environment = {**os.environ, "MYPYPATH": str(Path(torch2rust.__file__).parent.parent)}
    output = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert output.returncode in (0, 1), output.stdout + output.stderr
    lines = output.stdout.splitlines()
    return [int(m[1]) for m in (re.match(r".*program\.py:(\d+): error", line) for line in lines) if m], output.stdout


def test_a_right_program(tmp_path):
    lines, output = errors(PROGRAM, tmp_path)
    assert lines == [] and "Success" in output, output


def test_mistakes(tmp_path):
    lines, output = errors(MISTAKES, tmp_path)
    assert lines == [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], output
