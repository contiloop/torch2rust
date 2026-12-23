# Speed next to PyTorch

`cargo xtask bench` measures these tables, and `cargo xtask bench --save` replaces them. Both
programs run on the same machine and take turns, and the tables compare medians. A number above 1 in
the last column means that torch2rust is faster.

**The numbers are preliminary.** Other programs were compiling on the machine during the
measurements, as the load averages show. Taking turns makes that affect both sides, but the tables
have to be measured again when the machine is idle.

## Products of matrices and vectors

The PyTorch side calls `torch.mm`, `torch.bmm`, `torch.mv` and `torch.dot` with a given result
tensor. Our side calls the raw kernels, which know no tensors. So PyTorch's times include Python and
its dispatcher, and ours do not. `f32_1`, a product of two numbers, shows how much that is: about
0.3 µs. It decides the smallest rows of the table and does not matter from `f32_256` on.

`f32_64` is a product of two 64x64 matrices. The rows that begin with `mnist` are the products of a
training step of the MNIST example, in the memory layout that they have there.

<!-- begin matmul -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 7.98 6.73 5.90.

| benchmark             | torch2rust | PyTorch | PyTorch / torch2rust |
| --------------------- | ---------: | ------: | -------------------: |
| f32_1                 |    37.1 ns |  336 ns |                 9.05 |
| f32_16                |     144 ns |  820 ns |                 5.69 |
| f32_32                |     163 ns |  890 ns |                 5.45 |
| f32_64                |     471 ns | 1.41 µs |                 2.98 |
| f32_128               |    2.68 µs | 4.41 µs |                 1.65 |
| f32_256               |    14.6 µs | 25.7 µs |                 1.77 |
| f32_512               |    90.6 µs |  108 µs |                 1.19 |
| f32_1024              |     734 µs |  745 µs |                 1.02 |
| f32_2048              |    5.79 ms | 6.34 ms |                 1.09 |
| f64_64                |    1.36 µs | 2.70 µs |                 1.99 |
| f64_512               |     367 µs |  400 µs |                 1.09 |
| mnist_forward_1       |    10.1 µs | 15.1 µs |                 1.49 |
| mnist_forward_2       |     576 ns | 1.67 µs |                 2.89 |
| mnist_backward_2      |     181 ns |  962 ns |                 5.33 |
| mnist_backward_hidden |     315 ns | 1.13 µs |                 3.60 |
| mnist_backward_1      |    7.55 µs | 10.4 µs |                 1.37 |
| bmm_32x64             |    10.3 µs | 59.1 µs |                 5.72 |
| mv_64                 |     186 ns |  781 ns |                 4.21 |
| mv_512                |    3.11 µs | 4.44 µs |                 1.43 |
| mv_512_transposed     |    1.66 µs | 2.36 µs |                 1.42 |
| mv_2048               |    30.4 µs | 56.4 µs |                 1.85 |
| mv_2048_transposed    |    51.5 µs | 72.0 µs |                 1.40 |
| dot_4096              |     225 ns |  857 ns |                 3.81 |
| dot_1048576           |    7.52 µs | 14.2 µs |                 1.89 |
<!-- end matmul -->

What limits the closest rows:

- **`f32_512`, `f32_1024`, `f32_2048`:** the two matrix units of the performance cores multiply at
  most 3950 GFLOPS, which one kernel per unit reaches when all data is in place. The products run at
  75 to 90 % of that, depending on what else the machine does. The rest goes into writing `C`, into packing, and into moving the operands to
  the second cluster, whose unit does half of the work. PyTorch uses the same units through
  Accelerate, so no large lead is possible.
- **`f64_512`:** the same with a peak of 1000 GFLOPS.
- **Products below about 200x200** run on one thread. A second one would have to use the matrix unit
  of the other cluster, and fetching the operands takes about as long as it saves.

Processors without SME2, such as M1 to M3, use NEON kernels, which reach about 600 GFLOPS on this
machine. Accelerate uses an undocumented matrix unit there, so large products are likely to be slower
than in PyTorch. That has not been measured.

What was tried and did not help:

- Limiting the threads per cluster to one or two for products of 5 to 15 µs. The limit is the
  transfer between the clusters, not the shared unit.
- Longer blocks of `k` than 1024 and shorter ones than 768.
- Packing both operands always. Reading them in place is up to a sixth faster, except when their rows
  are a multiple of 2 KiB apart.
- Other sizes of blocks, tasks and packing limits for `f32_1024`. The last rounds changed its median
  by less than 3 %.
- Leaving the sums of matrix times vector to the core. It waits long for data that the matrix unit
  has just written, so the unit now adds them up itself.

There is no interface for packing an operand once and using it for several products. It would save the
copy of a transposed matrix, about a fifth of `mnist_forward_1`. But an operator gets its weights anew
with every call and cannot know whether they are unchanged, and training changes them in every step.

## Parallel regions

An empty `parallel_for` with one part per thread, next to an empty region of the OpenMP library that
PyTorch uses for its own. `call_overhead` is what calling any function costs in the two languages.

<!-- begin parallel -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 6.99 6.56 5.85.

| benchmark          | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------ | ---------: | ------: | -------------------: |
| empty_parallel_for |     673 ns | 26.9 µs |                39.99 |
| call_overhead      |    2.73 ns |  115 ns |                42.07 |
<!-- end parallel -->
