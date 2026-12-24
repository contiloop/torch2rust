# Speed next to PyTorch

`cargo xtask bench` measures these tables, and `cargo xtask bench --save` replaces them. Both
programs run on the same machine and take turns, and the tables compare medians. A number above 1 in
the last column means that torch2rust is faster.

**The numbers are preliminary.** Other programs were running during the measurements, as the load
averages show. Taking turns makes that affect both sides, but not equally. In seven runs at load
averages from 4 to 22, `f32_1024` lay between 0.87 and 1.28 and `f64_512` between 0.96 and 1.05, so
both should be read as equal to PyTorch. The tables have to be measured again when the machine is
idle.

## Products of matrices and vectors

The PyTorch side calls `torch.mm`, `torch.bmm`, `torch.mv` and `torch.dot` with a given result
tensor. Our side calls the raw kernels, which know no tensors. So PyTorch's times include Python and
its dispatcher, and ours do not. `f32_1`, a product of two numbers, shows how much that is: about
0.3 µs. It decides the smallest rows of the table and does not matter from `f32_256` on.

`f32_64` is a product of two 64x64 matrices. The rows that begin with `mnist` are the products of a
training step of the MNIST example, in the memory layout that they have there.

<!-- begin matmul -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 6.28 9.36 12.04.

| benchmark             | torch2rust | PyTorch | PyTorch / torch2rust |
| --------------------- | ---------: | ------: | -------------------: |
| f32_1                 |    43.3 ns |  428 ns |                 9.88 |
| f32_16                |     141 ns |  755 ns |                 5.35 |
| f32_32                |     158 ns |  825 ns |                 5.22 |
| f32_64                |     452 ns | 1.32 µs |                 2.92 |
| f32_128               |    2.53 µs | 4.21 µs |                 1.66 |
| f32_256               |    14.0 µs | 24.5 µs |                 1.75 |
| f32_512               |    86.4 µs |  103 µs |                 1.19 |
| f32_1024              |     673 µs |  674 µs |                 1.00 |
| f32_2048              |    5.22 ms | 5.69 ms |                 1.09 |
| f64_64                |    1.31 µs | 2.55 µs |                 1.94 |
| f64_512               |     338 µs |  354 µs |                 1.05 |
| mnist_forward_1       |    9.78 µs | 14.0 µs |                 1.43 |
| mnist_forward_2       |     482 ns | 1.52 µs |                 3.15 |
| mnist_backward_2      |     169 ns |  902 ns |                 5.32 |
| mnist_backward_hidden |     288 ns | 1.06 µs |                 3.67 |
| mnist_backward_1      |    7.32 µs | 9.55 µs |                 1.31 |
| bmm_32x64             |    10.8 µs | 55.6 µs |                 5.17 |
| mv_64                 |     177 ns |  737 ns |                 4.17 |
| mv_512                |    2.82 µs | 3.76 µs |                 1.34 |
| mv_512_transposed     |    1.49 µs | 2.18 µs |                 1.46 |
| mv_2048               |    29.0 µs | 50.0 µs |                 1.73 |
| mv_2048_transposed    |    41.4 µs | 64.0 µs |                 1.55 |
| dot_4096              |     215 ns |  861 ns |                 4.01 |
| dot_1048576           |    6.49 µs | 12.8 µs |                 1.97 |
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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 5.62 9.11 11.92.

| benchmark          | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------ | ---------: | ------: | -------------------: |
| empty_parallel_for |     707 ns | 31.2 µs |                44.16 |
| call_overhead      |    2.70 ns |  112 ns |                41.39 |
<!-- end parallel -->

## Operators

The methods of `Tensor` next to those of `torch.Tensor`, which are called from Python. `ops.py` says
what each row does. A name ends with the number of elements or the shape. A `_` at its end means that
the operator writes to its first operand, so that no result has to be allocated.

<!-- begin ops -->
<!-- end ops -->
