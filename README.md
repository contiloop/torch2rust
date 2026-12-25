# torch2rust

PyTorch 2.12.1 ported to pure Rust. The project is in development and has no release yet.

On the CPU, it uses SME2 and NEON on Apple Silicon and AVX2 with FMA on x86-64, where matrix products also use
AVX-512. It looks for these instructions when a program starts, and computes without them on other processors.

The license is BSD-3-Clause, the same as PyTorch. torch2rust is not affiliated with the PyTorch project.

## Python

The package `torch2rust` has the names of PyTorch. A program that uses only the parts listed below trains with it after a change of its imports:

```python
import torch2rust as torch
import torch2rust.nn as nn
import torch2rust.nn.functional as F
from torch2rust.utils.data import DataLoader
```

It is not on PyPI yet. To build it from this repository, you need [Rust](https://rustup.rs) and Python 3.10 or later, on macOS with an Apple processor or on Linux:

```sh
git clone https://github.com/contiloop/torch2rust && cd torch2rust
cargo xtask python
export PYTHONPATH="$PWD/target/python"
python -c "import torch2rust as torch; print(torch.ones(2, 3))"
```

This installs nothing. The package is the folder `target/python/torch2rust`, and `PYTHONPATH` lets Python find it.

- It computes on `cpu` and `mps`, and has tensors, autograd, the usual layers and losses of `nn`, `optim` with `SGD`, `Adam` and `AdamW`, and `utils.data` with worker processes. The three programs in [`examples/python`](examples/python) run with it.
- Much of PyTorch is still missing, such as `torch.compile`, `optim.lr_scheduler`, `nn.LSTM` and mixed precision. Using such a name is an error that says so.
- Files that `torch.save` wrote can be read, and the other way round.
- NumPy is optional. PyTorch does not have to be installed.

## NVIDIA GPUs (experimental)

The kernels for the GPU of a Mac are also compiled for CUDA. **Nobody has run them on an NVIDIA GPU yet, so results can be wrong.** They were checked on a Mac, and a test translates all of them to PTX, the assembly language of NVIDIA, which says nothing about their results there. So the device `cuda` is off until you switch it on in two steps:

1. When you compile, with a Cargo feature: `torch2rust = { git = "https://github.com/contiloop/torch2rust", features = ["cuda"] }`.
2. When the program runs, with the environment variable `TORCH2RUST_EXPERIMENTAL_CUDA=1` or the call `torch::cuda::enable_experimental()`.

Before that, `torch::cuda::is_available()` is `false`, and moving a tensor to `cuda` is an error that says what is missing.

You need:

- Linux on x86-64. Nothing else was compiled so far. The first build downloads LLVM.
- The driver of the GPU.
- The [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). Its file `libdevice.10.bc` has functions such as `exp`, `log` and `tanh`, which `softmax`, `cross_entropy`, `gelu` and `randn` are made of. Without it, they are an error. If the toolkit is not in `/usr/local/cuda`, `/opt/cuda`, `/usr/lib/cuda` or `/usr`, set `CUDA_PATH` to its folder. If `nvcc` is in the `PATH` when you compile, its version has to be one from 11.4 to 13.4.

What differs from PyTorch:

- Only the first GPU is used.
- There is no `float64` on the device. Calls that need it are a `NotImplementedError`.
- Half precision can be stored but not computed with, and random numbers are not those of PyTorch. That is so on `mps` as well.
- One tensor can have at most a quarter of the memory of the GPU.
- It is slower than it could be: no kernel uses the matrix units of these GPUs, and commands are not joined.

To try it, compare more than 40,000 calls on your GPU with PyTorch, and [tell us](https://github.com/contiloop/torch2rust/issues) what comes out, also if everything passes:

```sh
git clone https://github.com/contiloop/torch2rust && cd torch2rust
cargo xtask setup
TORCH2RUST_EXPERIMENTAL_CUDA=1 cargo test -p torch2rust-gpu --features cuda --test ops --test special_values
```
