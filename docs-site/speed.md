# Speed

The [README](https://github.com/contiloop/torch2rust#speed) has a short table, and
[`benches/RESULTS.md`](https://github.com/contiloop/torch2rust/blob/main/benches/RESULTS.md) all measurements next to
PyTorch, with the reasons for what is slower and what was tried.

## What to expect

- **Small networks and small operators** are faster than in PyTorch, because a call costs less.
- **Large products of matrices on the M4** take the same time. Both sides use the same units of the processor.
- **Large products of matrices on M1 to M3** can be slower than in PyTorch. These processors have no SME2. Nobody has
  measured it.
- **On x86-64 with AVX-512**, functions of many numbers such as `gelu` are slower, because only the products of matrices
  use the wide vectors here. Large products are slower than those of Intel's MKL on an Intel processor.
- **On `cuda`**, nobody knows.

## Getting the speed

- In Rust, compile with `--release`.
- The first training steps on `mps` take longer, because they compile the kernels. Leave them out of a measurement.
- A GPU works while the program goes on. Call `torch.mps.synchronize()` before you read the clock.
- `item()` waits for the GPU. Add up the losses of an epoch on the device and read the sum at the end, as the examples do.
- A network as small as `mnist_mlp` is not always faster on the GPU. Try both.

## Measuring

In the repository, this compares with PyTorch on your machine. The words choose the measurements:

```sh
cargo xtask setup
cargo xtask bench mnist_mlp matmul/f32
```

The two programs take turns, and the table shows medians of nine rounds.
