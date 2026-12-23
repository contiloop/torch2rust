# Speed next to PyTorch

`cargo xtask bench` measures these tables, and `cargo xtask bench --save` replaces them. Both
programs run on the same machine and take turns, and the tables compare medians. A number above 1 in
the last column means that torch2rust is faster.

**The numbers are preliminary.** Other programs kept the machine busy during the measurements, as the
load averages show. Taking turns makes that affect both sides, but not equally: `f64_512` was between
1.07 and 1.12 in five runs at load averages from 4 to 8, and below 1 in the run below. The tables have
to be measured again when the machine is idle.

## Products of matrices and vectors

The PyTorch side calls `torch.mm`, `torch.bmm`, `torch.mv` and `torch.dot` with a given result
tensor. Our side calls the raw kernels, which know no tensors. So PyTorch's times include Python and
its dispatcher, and ours do not. `f32_1`, a product of two numbers, shows how much that is: about
0.3 µs. It decides the smallest rows of the table and does not matter from `f32_256` on.

`f32_64` is a product of two 64x64 matrices. The rows that begin with `mnist` are the products of a
training step of the MNIST example, in the memory layout that they have there.

<!-- begin matmul -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 22.37 23.64 19.32.

| benchmark             | torch2rust | PyTorch | PyTorch / torch2rust |
| --------------------- | ---------: | ------: | -------------------: |
| f32_1                 |    38.2 ns |  334 ns |                 8.75 |
| f32_16                |     146 ns |  814 ns |                 5.59 |
| f32_32                |     162 ns |  863 ns |                 5.33 |
| f32_64                |     459 ns | 1.38 µs |                 3.00 |
| f32_128               |    2.65 µs | 4.31 µs |                 1.63 |
| f32_256               |    14.9 µs | 25.0 µs |                 1.68 |
| f32_512               |    86.6 µs |  107 µs |                 1.23 |
| f32_1024              |     686 µs |  877 µs |                 1.28 |
| f32_2048              |    5.43 ms | 6.26 ms |                 1.15 |
| f64_64                |    1.35 µs | 2.66 µs |                 1.98 |
| f64_512               |     373 µs |  360 µs |                 0.97 |
| mnist_forward_1       |    10.1 µs | 14.6 µs |                 1.45 |
| mnist_forward_2       |     573 ns | 1.69 µs |                 2.94 |
| mnist_backward_2      |     184 ns |  941 ns |                 5.11 |
| mnist_backward_hidden |     300 ns | 1.05 µs |                 3.51 |
| mnist_backward_1      |    7.54 µs | 9.86 µs |                 1.31 |
| bmm_32x64             |    11.2 µs | 55.0 µs |                 4.92 |
| mv_64                 |     180 ns |  738 ns |                 4.10 |
| mv_512                |    2.98 µs | 3.81 µs |                 1.28 |
| mv_512_transposed     |    1.61 µs | 2.27 µs |                 1.40 |
| mv_2048               |    29.4 µs | 65.8 µs |                 2.23 |
| mv_2048_transposed    |    45.5 µs | 75.3 µs |                 1.66 |
| dot_4096              |     219 ns |  872 ns |                 3.98 |
| dot_1048576           |    7.28 µs | 14.0 µs |                 1.92 |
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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 21.32 23.33 19.29.

| benchmark          | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------ | ---------: | ------: | -------------------: |
| empty_parallel_for |     665 ns | 81.2 µs |               122.05 |
| call_overhead      |    3.45 ns |  130 ns |                37.66 |
<!-- end parallel -->
