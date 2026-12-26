# Getting started in Python

torch2rust needs Python 3.10 or later, and nothing else:

```sh
pip install torch2rust
```

There are wheels for macOS 14 or later on Apple processors and for Linux on x86-64 with glibc 2.28 or later. On other
systems, `pip` compiles the source, for which it needs [Rust](https://rustup.rs) 1.95 or later. NumPy is optional.
`pip install "torch2rust[numpy]"` installs it as well.

## A first training

```python
import torch2rust as torch
from torch2rust import nn


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(2, 16)
        self.output = nn.Linear(16, 2)

    def forward(self, x):
        return self.output(self.hidden(x).relu())


# Whether a point is inside of a circle.
torch.manual_seed(0)
points = torch.rand(1000, 2) * 2 - 1
labels = (points.square().sum(1) < 0.5).long()

data = torch.utils.data.TensorDataset(points, labels)
loader = torch.utils.data.DataLoader(data, batch_size=50, shuffle=True)
model = Net()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for epoch in range(10):
    for x, y in loader:
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()

with torch.no_grad():
    correct = (model(points).argmax(1) == labels).float().mean()
print(correct > 0.95)  # tensor(True)
```

## A program that was written for PyTorch

Only the lines that import PyTorch change. This does it for a file:

```sh
sed -e 's/^import torch$/import torch2rust as torch/' -e 's/^from torch\([ .]\)/from torch2rust\1/' old.py > new.py
```

`import torch.nn as nn` becomes `import torch2rust.nn as nn`, which you change by hand.

What torch2rust does not have yet raises an error with its name, which is a `NotImplementedError`:

```python
try:
    torch.compile
except NotImplementedError as error:
    print(error)  # torch2rust does not have torch.compile. Compilation, TorchScript and program transformations come after 0.2.0.
```

It is an `AttributeError` as well, so `hasattr(torch, "compile")` is `False`. [Coming from PyTorch](coming-from-pytorch.md)
lists what is missing and what differs.

## The GPU of a Mac

```python
device = "mps" if torch.backends.mps.is_available() else "cpu"
model = model.to(device)
print(model(points.to(device)).shape)  # torch.Size([1000, 2])
```

[Devices and threads](devices-and-threads.md) says more.

## NumPy

`torch.from_numpy(array)` and `tensor.numpy()` share the memory with the array, as in PyTorch:

```python
import numpy as np

array = np.zeros(3, dtype=np.float32)
tensor = torch.from_numpy(array)
tensor += 1
print(array)  # [1. 1. 1.]
```

## Examples

The repository has three programs in [`examples/python`](https://github.com/contiloop/torch2rust/tree/main/examples/python).
They are written for PyTorch, so change their imports as above.

- `mnist_mlp.py`: two linear layers that read digits
- `mnist_cnn.py`: a network with convolutions for the same images
- `char_gpt.py`: a small GPT that learns to write like Shakespeare, one character after the other

They read their data from the folder `data`. In the repository, `cargo xtask data` downloads it.
