# How the port works

This page is for people who want to read or change the code.

## One file after the other

A Rust file has the name of the file of PyTorch from which it comes, and says so in its first lines. This is the beginning
of the kernels for activations:

<!-- from crates/torch2rust-cpu/src/native/cpu/Activation.rs -->
```rust
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cpu/Activation.cpp (missing: operators outside selection.rs)
//   ported  aten/src/ATen/native/cpu/Gelu.h
```

- `ported`: everything in the original is here.
- `partial`: what is missing stands behind it.
- `merged`: the content is in this file, together with that of others.
- `replaced`: another solution does the job, such as one kernel in Rust for one in Metal and one in CUDA.

`cargo xtask portmap` collects these lines in
[`port/map.csv`](https://github.com/contiloop/torch2rust/blob/main/port/map.csv), which has every source file of PyTorch.
What nobody has started is `todo` there.

## The crates

| crate | what it has | in PyTorch |
| --- | --- | --- |
| `torch2rust-c10` | storage, data types, devices, errors | `c10/` |
| `torch2rust-aten` | tensors, operators without their kernels, the dispatcher | `aten/src/ATen/` |
| `torch2rust-autograd` | the graph and the backward pass | `torch/csrc/autograd/` |
| `torch2rust-nn`, `torch2rust-optim` | layers, losses, optimizers | `torch/nn/`, `torch/optim/` |
| `torch2rust-cpu` | kernels for the CPU, products of matrices, the threads | `aten/src/ATen/native/cpu/` |
| `torch2rust-gpu` | kernels for `mps`, and for `cuda`, an [experiment](cuda.md) that never ran on the hardware | `aten/src/ATen/native/mps/`, `native/cuda/` |
| `torch2rust-serialize`, `torch2rust-data` | files, datasets and the loader | `torch/serialization.py`, `torch/utils/data/` |
| `torch2rust` | what programs in Rust use | `torch/` |
| `torch2rust-capi`, `python/` | the interface for C and the Python package | |
| `torch2rust-codegen`, `torch2rust-macros` | code that writes code | `torchgen/`, `tools/autograd/` |
| `torch2rust-parity` | helps the tests to compare with PyTorch | |

The first five know no operating system, no files and no GPU library. They say what a backend has to provide, and the
crates for the CPU and the GPU provide it. `cargo xtask deps` checks that.

## Generated code

PyTorch describes its operators in `native_functions.yaml` and their gradients in `derivatives.yaml`. torch2rust has both
files unchanged in `crates/torch2rust-codegen/upstream`. From them, `torch2rust-codegen` writes the methods of `Tensor`,
the dispatch, the nodes of the graph, the functions for C and those for Python, whenever a crate is compiled. The list
`OPERATORS` in each file of `selection/` says for which operators.

## Kernels

A kernel computes one operator for one kind of device. It writes to its outputs and calls no other operator.

- **CPU kernels** are written once for vectors of any length and compiled for NEON, for AVX2 and without special
  instructions. The products of matrices have their own code for SME2 and AVX-512.
- **GPU kernels** are Rust functions with `#[cube]`, which [CubeCL](https://github.com/tracel-ai/cubecl) translates to Metal
  and to PTX for CUDA. [CUDA](cuda.md) is off by default. Hardware comparisons are incomplete.

## Tests

No test has an expected number that somebody typed. A suite in `tests/parity/suites` makes calls with the real PyTorch and
stores what comes out, and a test in Rust makes the same calls and compares. The tests in `python/tests` make each call
with both packages. Where torch2rust differs on purpose, the test says why.

## Commands

```sh
cargo xtask setup      # Python, PyTorch and its source, inside of the project folder
cargo xtask data       # the data of the examples
cargo xtask verify     # every check
cargo xtask            # lists all commands
```

`verify` takes some minutes on a fast machine. For one crate, `cargo test -p torch2rust-cpu` is enough at first.
