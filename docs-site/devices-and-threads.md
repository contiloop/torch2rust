# Devices and threads

## The CPU

torch2rust asks the processor which instructions it has, and uses the best kernels for them:

| processor | instructions |
| --- | --- |
| Apple M4 and later | SME2 for products of matrices, NEON for everything else |
| Apple M1 to M3 | NEON |
| x86-64 | AVX2 with FMA, and AVX-512 for products of matrices |
| any other | none, which is much slower |

On M1 to M3, large products of matrices can be slower than in PyTorch, which uses a unit of these processors that Apple
does not document.

## Threads

Large operators use one thread for each fast core. In Python, `torch.set_num_threads(n)` changes that, in Rust
`torch::set_num_threads(n)` and in C `t2r_set_num_threads(n)`:

```python
import torch2rust as torch

torch.set_num_threads(2)
print(torch.get_num_threads())  # 2
```

Several threads of a program can compute at the same time and share tensors. An operator locks the memory that it uses.
The one exception is memory that a program changes without torch2rust, such as an array of NumPy that shares it. If a
thread gives a tensor other data while an operator of another thread uses it, as `module.to(device)` does, the operator uses
the old data or the new.

## The GPU of a Mac

The device `mps` needs an Apple processor and macOS 15, because the kernels are written in Metal 3.2. On macOS 14,
`torch.backends.mps.is_available()` is `False` and the CPU works.

```python
device = "mps" if torch.backends.mps.is_available() else "cpu"
x = torch.ones(2, 3, device=device)
print((x + 1).sum().item())  # 12.0
```

- **An operator that `mps` lacks is an error.** torch2rust never computes it on the CPU without telling you. These are
  missing: `sort`, `topk`, `cumsum`, `cumprod`, `prod`, `multinomial` and `unfold`.
- **The program does not wait for the GPU** until it reads a number, as with `item()`, or calls
  `torch.mps.synchronize()`. An index that is out of range is reported at that point.
- **The first call of a kernel compiles it**, which takes 10 to 60 ms. A training loop compiles nothing after its first
  steps.
- **There is no `float64`**, as in PyTorch.

## NVIDIA GPUs

[CUDA](cuda.md) is experimental and off by default. Hardware tests have covered only part of the development
version. Some comparisons with PyTorch failed.

## Environment variables

| variable | effect |
| --- | --- |
| `OMP_NUM_THREADS`, `MKL_NUM_THREADS` | the number of threads; the second wins |
| `TORCH2RUST_CPU_CAPABILITY` | uses fewer instructions than the processor has: `default`, `neon`, `sme2`, `avx2` or `avx512` |
| `TORCH2RUST_EXPERIMENTAL_CUDA=1` | switches the device `cuda` on |
| `CUDA_PATH` | the folder of the CUDA Toolkit |
| `CUDA_VISIBLE_DEVICES` | which NVIDIA GPUs are visible and in what order |
