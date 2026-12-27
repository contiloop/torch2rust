# NVIDIA GPUs, an experiment

**CUDA remains experimental and off by default.** Parts of the development version ran on an RTX 3090 and on two
RTX 3060 Ti cards. Tests of device selection and copies between cards passed on a separate build. Some operator
and gradient comparisons failed, and the combined changes still need a hardware run. Other GPU models remain
untested. The [run log](../docs/tracking/nvidia-runs.md) lists the builds and results. The PTX checks on
GitHub compile the kernels without executing them.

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

- Each visible GPU has a queue, allocator and random generator. Indices follow `CUDA_VISIBLE_DEVICES`.
  `cuda` selects the current device of the thread. Use `with torch.cuda.device(1):` to select one temporarily.
  Cross-device copies transfer bytes through host memory. Computation stays on the GPU.
- CUDA supports double precision. Half precision reductions accumulate in float32. Random numbers repeat
  with the same seed but differ from PyTorch's.
- Streams on a device share its queue. A stream query waits for that queue, and recording an event waits
  for completion. Event timing uses a host clock and includes host work between recordings. The same timing
  limitation applies to MPS events. Nonzero priorities and interprocess events are unsupported.
- `memory_stats()` reports current and peak allocated bytes and current reserved bytes. The process memory
  limit applies to live allocations managed by torch2rust. The driver and CubeCL can reserve additional memory.
- One tensor can have at most a quarter of the memory of the GPU.
- It is slower than it could be: no kernel uses the matrix units of these GPUs, and commands are not joined.

## Trying it

This compares calls with PyTorch on the same NVIDIA GPU. Use a Linux x86-64 environment with Python 3.12,
NumPy and PyTorch 2.12.1 built for CUDA 12.6. The second environment below inherits those packages from
the interpreter. The usual development environment keeps the CPU wheel.

```sh
git clone https://github.com/contiloop/torch2rust && cd torch2rust
cargo xtask setup
uv venv --python "$(command -v python3.12)" --system-site-packages tests/nvidia/.venv
uv sync --locked --project tests/nvidia
tests/nvidia/.venv/bin/python -c 'import torch, numpy; assert torch.__version__ == "2.12.1+cu126" and torch.cuda.is_available()'
TORCH2RUST_EXPERIMENTAL_CUDA=1 cargo test -p torch2rust-gpu --features cuda --test ops --test special_values
TORCH2RUST_EXPERIMENTAL_CUDA=1 cargo test -p torch2rust-autograd -p torch2rust-gpu --features cuda --test gpu
```

[Tell us](https://github.com/contiloop/torch2rust/issues) what comes out, also if everything passes.
