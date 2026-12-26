# NVIDIA GPUs, an experiment

**Nobody has run this on an NVIDIA GPU yet, so results can be wrong.** The kernels for the GPU of a Mac are also compiled
for CUDA. They were checked on a Mac, and a test translates all of them to PTX, the assembly language of NVIDIA. That
says nothing about their results there.

## Switching it on

The device `cuda` is off, so that `"cuda" if torch.cuda.is_available() else "cpu"` never chooses untested code without
your knowledge. `is_available()` is `False`, and moving a tensor to `cuda` is an error that says what is missing. To
switch it on, set `TORCH2RUST_EXPERIMENTAL_CUDA=1` or call a function first:

| | compiled in | switched on by |
| --- | --- | --- |
| Python | in the wheel for Linux | `torch.cuda.enable_experimental()` |
| C | in the libraries for Linux | `t2r_cuda_enable_experimental()` |
| Rust | with the feature `cuda`: `cargo add torch2rust --features cuda` | `torch::cuda::enable_experimental()` |

The first use of the device prints a warning.

## What it needs

- Linux on x86-64. Nothing else was compiled so far.
- The driver of the GPU. Without one, `is_available()` stays `False`.
- The [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). Its file `libdevice.10.bc` has functions such as
  `exp`, `log` and `tanh`, of which `softmax`, `cross_entropy`, `gelu` and `randn` are made. Without it, these are an
  error. If the toolkit is not in `/usr/local/cuda`, `/opt/cuda`, `/usr/lib/cuda` or `/usr`, set `CUDA_PATH` to its
  folder.
- In Rust, a connection to the internet for the first build, which downloads an LLVM that needs glibc 2.34 or later. If `nvcc` is in the `PATH` then, its
  version has to be one from 11.4 to 13.4.

## What differs from PyTorch

- Only the first GPU is used.
- There is no `float64` on the device. Calls that need it are a `NotImplementedError`.
- As on `mps`, half precision can be stored but not computed with, and random numbers are not those of PyTorch.
- One tensor can have at most a quarter of the memory of the GPU.
- It is slower than it could be: no kernel uses the matrix units of these GPUs, and commands are not joined.

## Trying it

This compares calls with PyTorch on the same NVIDIA GPU. The second Python environment uses the CUDA 12.6 wheel.
The usual environment stays on the CPU. The experiment is still unverified on NVIDIA hardware.

```sh
git clone https://github.com/contiloop/torch2rust && cd torch2rust
cargo xtask setup
uv sync --locked --project tests/nvidia
TORCH2RUST_EXPERIMENTAL_CUDA=1 cargo test -p torch2rust-gpu --features cuda --test ops --test special_values
TORCH2RUST_EXPERIMENTAL_CUDA=1 cargo test -p torch2rust-autograd -p torch2rust-gpu --features cuda --test gpu
```

[Tell us](https://github.com/contiloop/torch2rust/issues) what comes out, also if everything passes.
