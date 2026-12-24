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

## Products on the GPU of a Mac

Both sides make the same calls on `mps`: `torch.mm` and `torch.bmm`, which allocate their results. A
call makes one product, or 16 if the name ends with `x16`, and then waits for the GPU. The wait takes
about 0.1 ms on both sides, as the row `wait` of the next table shows, and it decides the rows with one
small product.

<!-- begin gpu_matmul -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 5.55 7.33 7.44.

| benchmark                 | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------- | ---------: | ------: | -------------------: |
| f32_64_x16                |     151 µs |  447 µs |                 2.97 |
| f32_128_x16               |     147 µs |  348 µs |                 2.36 |
| f32_256_x16               |     257 µs |  386 µs |                 1.50 |
| f32_512                   |     149 µs |  188 µs |                 1.26 |
| f32_1024                  |     505 µs |  555 µs |                 1.10 |
| f32_2048                  |    3.31 ms | 3.33 ms |                 1.01 |
| f32_1000                  |     548 µs |  548 µs |                 1.00 |
| f32_2048_transposed       |    3.36 ms | 3.74 ms |                 1.11 |
| mnist_forward_1_x16       |     193 µs |  562 µs |                 2.92 |
| mnist_forward_2_x16       |     132 µs |  380 µs |                 2.87 |
| mnist_backward_2_x16      |     130 µs |  430 µs |                 3.31 |
| mnist_backward_hidden_x16 |     133 µs |  368 µs |                 2.76 |
| mnist_backward_1_x16      |     212 µs |  346 µs |                 1.63 |
| bmm_32x64_x16             |     217 µs |  334 µs |                 1.54 |
| bmm_256x16_x16            |     142 µs |  324 µs |                 2.27 |
| matrix_vector_x16         |    1.21 ms | 1.31 ms |                 1.09 |
| vector_matrix_x16         |    1.01 ms | 1.23 ms |                 1.22 |
<!-- end gpu_matmul -->

- **Large products** run at 5,200 to 5,300 GFLOPS on the GPU itself, without the wait. The GPU could
  do 6,500 if it did nothing but multiply. Each group of 32 threads computes 32x32 elements and loads
  blocks of 8x8 from the memory of the GPU straight to registers. Copying blocks to threadgroup memory
  first was 5 % slower, and tiles of 40x40 or 32x48 elements were no faster than 32x32.
- **Small products** such as those of the MNIST example do not fill the GPU, so the time that a single
  group needs decides. `mnist_forward_1` took 38 µs while one group computed all 784 steps of an
  element, and takes 6 µs since eight groups of 32 threads share them.
- **Transposed inputs** cost about a tenth more to load. If both are transposed, the kernel multiplies
  them the other way round and transposes the result, which costs nothing for large matrices.

## Operators on the GPU of a Mac

A call runs an operator as often as the name says after the `x`, and then waits for the GPU. `wait` is
one operator on one element. `chain_of_20` adds 20 times, each time to the result before. `item` reads
a number back.

<!-- begin gpu_ops -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 6.80 7.40 7.46.

| benchmark                    | torch2rust | PyTorch | PyTorch / torch2rust |
| ---------------------------- | ---------: | ------: | -------------------: |
| wait                         |     104 µs |  136 µs |                 1.31 |
| add_1_x16                    |     134 µs |  198 µs |                 1.48 |
| add_1000_x16                 |     120 µs |  153 µs |                 1.28 |
| add_100000_x4                |     128 µs |  114 µs |                 0.90 |
| add_1000000_x4               |     201 µs |  238 µs |                 1.18 |
| add_10000000_x4              |    2.17 ms | 2.32 ms |                 1.07 |
| relu_1000000_x4              |     172 µs |  203 µs |                 1.18 |
| gelu_1000000_x4              |     237 µs |  272 µs |                 1.15 |
| sum_1000000_x4               |     174 µs |  273 µs |                 1.56 |
| sum_rows_1000x1000_x4        |     210 µs |  212 µs |                 1.01 |
| softmax_64x10_x16            |     153 µs |  420 µs |                 2.74 |
| softmax_1000x1000_x4         |     223 µs |  365 µs |                 1.63 |
| cross_entropy_64x10_x16      |     289 µs | 1.33 ms |                 4.60 |
| sgd_784x128_x16              |     142 µs |  203 µs |                 1.43 |
| transposed_copy_1000x1000_x4 |     336 µs |  364 µs |                 1.08 |
| convert_1000000_x4           |     231 µs |  298 µs |                 1.29 |
| from_cpu_1000000             |    50.7 µs |  180 µs |                 3.56 |
| to_cpu_1000000               |    53.2 µs |  265 µs |                 4.97 |
| chain_of_20                  |     158 µs |  154 µs |                 0.98 |
| item                         |    96.8 µs |  110 µs |                 1.14 |
<!-- end gpu_ops -->

For operators on a million elements the memory is the limit, so both sides take the same time.

What a command costs decides the rows with small tensors. `mps` encodes its commands itself instead of
using CubeCL's runtime for Metal, which hands every command to another thread. The table shows a sum of
two tensors with 1024 elements, in µs, as medians of 201 runs that took turns at a load average of 3.
A small program outside the repository made the calls to Metal that `mps` makes now, without tensors
on either side:

| commands before the wait | CubeCL: encode one | own: encode one | CubeCL: all | own: all |
| -----------------------: | -----------------: | --------------: | ----------: | -------: |
|                        1 |               15.1 |             3.5 |         117 |      108 |
|                       10 |                3.9 |            0.53 |         143 |      119 |
|                       40 |                2.5 |            0.26 |         254 |      160 |
|                     1000 |                3.3 |            0.21 |        3508 |     1673 |

The first call of a kernel compiles it. That takes about 10 ms, or 60 ms if macOS has not seen the
kernel before. Sizes are no part of a kernel, so a training loop compiles nothing after its first step.
