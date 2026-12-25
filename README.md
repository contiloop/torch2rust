# torch2rust

> **Not released yet.** The commands under [Install](#install) work once version 0.1.0 is published. Until then,
> [build it from the repository](#build-it-from-the-repository).

torch2rust is PyTorch 2.12.1 ported to pure Rust, with packages for Python, Rust and C. It computes with its own
kernels on the CPU and on the GPU of a Mac, and needs neither PyTorch nor a BLAS library.

```python
import torch2rust as torch

torch.manual_seed(0)
x = torch.linspace(-1, 1, 100).unsqueeze(1)
y = x.square()

model = torch.nn.Sequential(torch.nn.Linear(1, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
for step in range(500):
    optimizer.zero_grad()
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
print(f"{loss.item():.4f}")  # 0.0017
```

Names, arguments, defaults and errors are those of PyTorch. So this program prints the same number with
`import torch`.

## What works and what does not

It works in Python, Rust and C:

- tensors with views, broadcasting and indexing, and automatic differentiation
- layers: linear, convolutions over one and two dimensions, pooling over two, normalizations, dropout, embeddings,
  attention and the transformer encoder
- the losses and activations that go with them
- the optimizers SGD, Adam and AdamW
- files in the formats `.pt` and safetensors, also those of PyTorch (only safetensors in C)
- in Python and Rust, datasets and a `DataLoader` with workers

It is missing:

- `torch.compile`, mixed precision and all computation with half precision
- `optim.lr_scheduler` and the other optimizers
- recurrent layers, transposed convolutions, convolutions over three dimensions, pooling over one or three, the
  transformer decoder
- complex, quantized and sparse tensors
- several GPUs and distributed training
- torchvision and other packages that import PyTorch

About a tenth of PyTorch's source files are ported, in whole or in part. A name that is missing raises an error
that says so. [Coming from PyTorch][coming] lists what differs on purpose.

## Install

**Python** 3.10 or later:

```sh
pip install torch2rust
```

NumPy is optional. In a program for PyTorch, change the lines that import it, such as
`import torch2rust as torch`. [More about Python][python]

**Rust** 1.95 or later:

```sh
cargo add torch2rust
```

```rust
use torch2rust as torch;

let x = torch::ones([2, 3]).requires_grad_();
(&x * &x).sum().backward();
assert_eq!(x.grad().unwrap().to_vec::<f32>(), [2.0; 6]);
```

[More about Rust][rust]

**C**: download `torch2rust-c-<version>-<system>.tar.gz` from the [releases][releases]. It has the header, a dynamic
and a static library, and an example with the commands to compile it. [More about C][c]

### Build it from the repository

You need [Rust](https://rustup.rs) and Python 3.10 or later. This installs nothing, but rustup fetches the version of Rust
that the repository names:

```sh
git clone https://github.com/contiloop/torch2rust && cd torch2rust
cargo xtask python
export PYTHONPATH="$PWD/target/python"
python3 -c "import torch2rust as torch; print(torch.ones(2, 3))"
```

`cargo xtask capi` builds the libraries for C into `target/capi`. A program in Rust can depend on
`torch2rust = { git = "https://github.com/contiloop/torch2rust" }`.

## Systems

| system | CPU | GPU |
| --- | --- | --- |
| macOS 14 or later, Apple processor | NEON, and SME2 from the M4 on | `mps`, from macOS 15 on |
| Linux on x86-64, glibc 2.28 or later | AVX2 with FMA, and AVX-512 for products of matrices | `cuda`, an [experiment][cuda] |

The program looks for these instructions when it runs. Without them it computes with plain code, which is much
slower. The packages were tried on macOS 15 and on Linux with glibc 2.28 and newer ones, but not on macOS 14. Windows is
not supported.

## Speed

**These numbers are preliminary.** Other programs were running on the Mac, and the kernels have changed a little since.
Both sides took turns on the same machine. Above 1, torch2rust is faster.

<!-- begin speed -->
| | processor | torch2rust | PyTorch | PyTorch / torch2rust |
| --- | --- | ---: | ---: | ---: |
| A training step of `mnist_mlp` | Mac, CPU | 61.7 µs | 379 µs | 6.14 |
| | Mac, GPU | 149 µs | 578 µs | 3.89 |
| | Linux, CPU | 152 µs | 290 µs | 1.91 |
| A training step of `mnist_cnn` | Mac, CPU | 4.00 ms | 28.6 ms | 7.15 |
| | Mac, GPU, 4 steps | 5.47 ms | 8.71 ms | 1.59 |
| | Linux, CPU | 19.1 ms | 31.8 ms | 1.66 |
| A training step of `char_gpt` | Mac, CPU | 4.75 ms | 17.3 ms | 3.64 |
| | Mac, GPU, 8 steps | 16.8 ms | 31.6 ms | 1.88 |
| | Linux, CPU | 28.4 ms | 28.0 ms | 0.98 |
| A product of two 2048x2048 matrices | Mac, CPU | 5.45 ms | 5.56 ms | 1.02 |
| | Mac, GPU | 3.32 ms | 3.32 ms | 1.00 |
| | Linux, CPU | 46.1 ms | 39.7 ms | 0.86 |
| `gelu` of a million numbers | Mac, CPU | 113 µs | 172 µs | 1.52 |
| | Linux, CPU | 423 µs | 168 µs | 0.40 |

Mac: Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25.
Linux: Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24.
<!-- end speed -->

**On M1 to M3, large products of matrices can be slower than in PyTorch.** These processors have no SME2, which our
fastest kernels need, and PyTorch uses a unit of theirs that Apple does not document. Nobody has measured it.

[All measurements][results], also of what is slower and why.

## Accuracy

The tests make the same calls with PyTorch 2.12.1 and compare numbers, shapes, strides, types and errors. For
`float32`, a result may be off by 1e-5 on the CPU and 1e-4 on a GPU, times its size if that is above 1. After three
epochs of MNIST, the accuracy may differ from PyTorch's by half a percentage point at most. On the CPU, the same seed
gives the same random numbers as in PyTorch.

## NVIDIA GPUs

**CUDA has never run on the hardware, so results can be wrong.** The kernels for the Mac are also compiled for CUDA,
and nobody has tried them on an NVIDIA GPU. The device `cuda` is off until you switch it on. We look for people who
[try it and tell us][cuda] what comes out.

## How the port works, and how to help

Each Rust file names the files of PyTorch from which it comes, and [`port/map.csv`][map] lists the state of all of
them. The operators and their gradients are generated from PyTorch's own definitions, and the tests take their
answers from the real PyTorch. [How the port works][port] explains the parts, and [How to port an operator][operator]
goes through an example.

```sh
cargo xtask setup     # Python, PyTorch and its source, inside of the project folder
cargo xtask verify    # every check
```

Setup needs [uv](https://docs.astral.sh/uv/). Report what goes wrong as an [issue][issues].

## License

BSD-3-Clause, the same as PyTorch, whose [license][license] and [notices][notice] are kept. torch2rust is not
affiliated with the PyTorch project.

[coming]: https://github.com/contiloop/torch2rust/blob/main/docs-site/coming-from-pytorch.md
[python]: https://github.com/contiloop/torch2rust/blob/main/docs-site/getting-started-python.md
[rust]: https://github.com/contiloop/torch2rust/blob/main/docs-site/getting-started-rust.md
[c]: https://github.com/contiloop/torch2rust/blob/main/docs-site/getting-started-c.md
[cuda]: https://github.com/contiloop/torch2rust/blob/main/docs-site/cuda.md
[port]: https://github.com/contiloop/torch2rust/blob/main/docs-site/how-the-port-works.md
[operator]: https://github.com/contiloop/torch2rust/blob/main/docs-site/port-an-operator.md
[results]: https://github.com/contiloop/torch2rust/blob/main/benches/RESULTS.md
[map]: https://github.com/contiloop/torch2rust/blob/main/port/map.csv
[license]: https://github.com/contiloop/torch2rust/blob/main/LICENSE
[notice]: https://github.com/contiloop/torch2rust/blob/main/NOTICE
[releases]: https://github.com/contiloop/torch2rust/releases
[issues]: https://github.com/contiloop/torch2rust/issues
