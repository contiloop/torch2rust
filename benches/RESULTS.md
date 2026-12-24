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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 9.16 9.31 8.57.

| benchmark                 | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------- | ---------: | ------: | -------------------: |
| add_1                     |     487 ns |  594 ns |                 1.22 |
| add_100                   |     436 ns |  730 ns |                 1.67 |
| add_10000                 |    1.02 µs | 1.23 µs |                 1.21 |
| add_1000000               |    19.3 µs | 78.5 µs |                 4.07 |
| add__1                    |     374 ns |  402 ns |                 1.07 |
| add__100                  |     372 ns |  398 ns |                 1.07 |
| add__10000                |     852 ns | 1.00 µs |                 1.18 |
| add__1000000              |    16.8 µs | 46.5 µs |                 2.77 |
| add_scalar_1              |     712 ns | 1.37 µs |                 1.93 |
| add_scalar_100            |     706 ns | 1.39 µs |                 1.98 |
| add_scalar_10000          |    1.27 µs | 1.85 µs |                 1.45 |
| add_scalar_1000000        |    18.6 µs | 70.7 µs |                 3.80 |
| mul_1                     |     446 ns |  595 ns |                 1.34 |
| mul_100                   |     430 ns |  582 ns |                 1.35 |
| mul_10000                 |    1.00 µs | 1.19 µs |                 1.19 |
| mul_1000000               |    20.8 µs | 75.1 µs |                 3.61 |
| mul_scalar__1             |     561 ns | 1.14 µs |                 2.04 |
| mul_scalar__100           |     571 ns | 1.11 µs |                 1.95 |
| mul_scalar__10000         |    1.05 µs | 1.49 µs |                 1.42 |
| mul_scalar__1000000       |    13.8 µs | 41.0 µs |                 2.98 |
| div_100                   |     422 ns |  591 ns |                 1.40 |
| div_10000                 |    1.10 µs | 1.31 µs |                 1.19 |
| div_1000000               |    19.2 µs | 77.8 µs |                 4.06 |
| sqrt_100                  |     392 ns |  497 ns |                 1.27 |
| sqrt_10000                |    1.36 µs | 27.6 µs |                20.33 |
| sqrt_1000000              |    23.7 µs | 79.8 µs |                 3.37 |
| lt_100                    |     455 ns |  541 ns |                 1.19 |
| lt_10000                  |     930 ns | 3.25 µs |                 3.49 |
| lt_1000000                |    14.8 µs | 98.5 µs |                 6.65 |
| relu_1                    |     413 ns |  545 ns |                 1.32 |
| relu_100                  |     406 ns |  544 ns |                 1.34 |
| relu_10000                |     853 ns |  966 ns |                 1.13 |
| relu_1000000              |    17.0 µs | 82.5 µs |                 4.85 |
| exp_1                     |     371 ns |  517 ns |                 1.40 |
| exp_100                   |     413 ns |  592 ns |                 1.43 |
| exp_10000                 |    2.53 µs | 28.8 µs |                11.37 |
| exp_1000000               |    72.1 µs |  242 µs |                 3.36 |
| log_100                   |     433 ns |  638 ns |                 1.47 |
| log_10000                 |    2.76 µs | 29.3 µs |                10.64 |
| log_1000000               |    98.1 µs |  345 µs |                 3.52 |
| tanh_100                  |     429 ns |  756 ns |                 1.76 |
| tanh_10000                |    2.75 µs | 33.1 µs |                12.07 |
| tanh_1000000              |     129 µs |  659 µs |                 5.11 |
| sigmoid_100               |     411 ns |  599 ns |                 1.46 |
| sigmoid_10000             |    2.32 µs | 8.29 µs |                 3.57 |
| sigmoid_1000000           |    75.3 µs |  252 µs |                 3.34 |
| gelu_100                  |     456 ns |  658 ns |                 1.44 |
| gelu_10000                |    3.17 µs | 9.46 µs |                 2.98 |
| gelu_1000000              |     167 µs |  251 µs |                 1.50 |
| gelu_tanh_100             |     455 ns |  839 ns |                 1.84 |
| gelu_tanh_10000           |    3.13 µs | 28.3 µs |                 9.04 |
| gelu_tanh_1000000         |     140 µs |  470 µs |                 3.36 |
| silu_100                  |     411 ns |  654 ns |                 1.59 |
| silu_10000                |    2.44 µs | 8.32 µs |                 3.42 |
| silu_1000000              |    82.8 µs |  214 µs |                 2.58 |
| sin_100                   |     454 ns |  614 ns |                 1.35 |
| sin_10000                 |    3.17 µs | 29.4 µs |                 9.26 |
| sin_1000000               |     137 µs |  251 µs |                 1.83 |
| pow_2_100                 |     415 ns |  754 ns |                 1.81 |
| pow_2_10000               |     873 ns | 1.24 µs |                 1.42 |
| pow_2_1000000             |    18.5 µs | 59.8 µs |                 3.24 |
| pow_1.7_100               |     803 ns | 1.28 µs |                 1.60 |
| pow_1.7_10000             |    7.78 µs | 53.3 µs |                 6.85 |
| pow_1.7_1000000           |     695 µs | 1.10 ms |                 1.59 |
| add_row                   |    18.7 µs | 73.1 µs |                 3.91 |
| add_column                |    20.8 µs | 72.6 µs |                 3.49 |
| add_bias_64x10            |     690 ns |  885 ns |                 1.28 |
| add_transposed            |    72.2 µs |  173 µs |                 2.40 |
| sum_64x10                 |     619 ns |  844 ns |                 1.36 |
| sum_rows_64x10            |     936 ns | 1.14 µs |                 1.22 |
| sum_columns_64x10         |     763 ns | 1.01 µs |                 1.33 |
| mean_64x10                |     625 ns | 1.80 µs |                 2.88 |
| max_64x10                 |     232 ns |  604 ns |                 2.60 |
| max_rows_64x10            |     928 ns | 31.3 µs |                33.75 |
| argmax_rows_64x10         |    1.09 µs | 1.31 µs |                 1.20 |
| argmax_columns_64x10      |     958 ns | 2.06 µs |                 2.15 |
| softmax_64x10             |    1.20 µs | 29.4 µs |                24.45 |
| log_softmax_64x10         |    1.74 µs | 29.7 µs |                17.01 |
| sum_1000x1000             |    9.11 µs | 40.5 µs |                 4.45 |
| sum_rows_1000x1000        |    9.99 µs | 38.9 µs |                 3.89 |
| sum_columns_1000x1000     |    24.4 µs | 42.7 µs |                 1.75 |
| mean_1000x1000            |    9.44 µs | 41.2 µs |                 4.36 |
| max_1000x1000             |    9.36 µs | 60.9 µs |                 6.50 |
| max_rows_1000x1000        |    81.7 µs |  113 µs |                 1.38 |
| argmax_rows_1000x1000     |    80.3 µs |  160 µs |                 1.99 |
| argmax_columns_1000x1000  |    59.2 µs |  393 µs |                 6.63 |
| softmax_1000x1000         |    89.3 µs |  284 µs |                 3.17 |
| log_softmax_1000x1000     |    91.2 µs |  242 µs |                 2.66 |
| softmax_columns_1000x1000 |     138 µs |  388 µs |                 2.81 |
| var_1000x1000             |     179 µs |  245 µs |                 1.37 |
| norm_1000x1000            |    9.58 µs |  178 µs |                18.61 |
| cumsum_1000x1000          |    53.4 µs |  186 µs |                 3.49 |
| nll_loss_64x10            |     533 ns |  917 ns |                 1.72 |
| cross_entropy_64x10       |    2.34 µs | 31.7 µs |                13.53 |
| mse_loss_64x10            |    1.34 µs | 3.52 µs |                 2.62 |
| clone_100                 |     405 ns |  622 ns |                 1.53 |
| copy__100                 |     285 ns |  384 ns |                 1.35 |
| zeros_100                 |     337 ns |  544 ns |                 1.61 |
| fill__100                 |     227 ns |  428 ns |                 1.88 |
| clone_1000000             |    19.1 µs | 84.2 µs |                 4.41 |
| copy__1000000             |    18.1 µs | 41.6 µs |                 2.30 |
| zeros_1000000             |    17.5 µs | 66.4 µs |                 3.80 |
| fill__1000000             |    16.8 µs | 38.1 µs |                 2.26 |
| copy_transposed_1000x1000 |    38.4 µs |  334 µs |                 8.70 |
| copy_transposed_64x784    |    2.56 µs | 17.8 µs |                 6.94 |
| uint8_to_float_64x784     |    2.03 µs | 29.7 µs |                14.63 |
| float_to_double_1000x1000 |    34.2 µs |  240 µs |                 7.01 |
| index_select_rows         |    2.60 µs | 31.4 µs |                12.10 |
| index_select_columns      |    21.8 µs | 30.4 µs |                 1.39 |
| index_rows                |    14.1 µs | 31.9 µs |                 2.27 |
| gather_1000x100           |    14.9 µs | 32.9 µs |                 2.21 |
| scatter_add_1000x100      |    19.2 µs | 36.1 µs |                 1.88 |
| masked_fill_1000x1000     |    43.8 µs |  395 µs |                 9.02 |
| where_1000x1000           |    22.9 µs |  111 µs |                 4.84 |
| sgd_add_784x128           |    6.01 µs | 31.0 µs |                 5.16 |
| adam_lerp_784x128         |    6.68 µs | 34.6 µs |                 5.18 |
| adam_addcmul_784x128      |    5.55 µs | 31.2 µs |                 5.61 |
| adam_addcdiv_784x128      |    5.34 µs | 30.6 µs |                 5.73 |
| cat_4x64x784              |    5.10 µs |  110 µs |                21.65 |
| cat_columns_4x1000x100    |    9.55 µs |  118 µs |                12.37 |
| tril_1000x1000            |    14.1 µs | 89.4 µs |                 6.35 |
| sort_100                  |    1.20 µs | 2.46 µs |                 2.05 |
| sort_10000                |    66.9 µs |  244 µs |                 3.65 |
| sort_1000000              |    7.97 ms | 62.2 ms |                 7.80 |
| topk_10_of_10000          |    7.28 µs | 12.8 µs |                 1.76 |
| rand_64x784               |    35.9 µs | 61.4 µs |                 1.71 |
| randn_64x784              |    75.1 µs |  342 µs |                 4.55 |
| randperm_60000            |    87.4 µs |  133 µs |                 1.52 |
| arange_1000               |     623 ns |  904 ns |                 1.45 |
| view                      |    60.1 ns |  480 ns |                 7.98 |
| item                      |    75.1 ns | 99.6 ns |                 1.33 |
| mm_1x1                    |     338 ns |  589 ns |                 1.74 |
| mnist_linear_64x784x128   |    13.7 µs | 15.4 µs |                 1.13 |
<!-- end ops -->

How to read the table:

- **PyTorch's times include Python.** That is how users call it. For a call with few elements it is a
  large part of the time, so the rows up to 100 elements do not say that its operators in C++ are
  slower.
- **`add__1`, `add__100`:** nearly all of our time goes into preparing the loops and locking the memory.
  The addition itself takes a few nanoseconds.
- **Rows with 10,000 elements of simple arithmetic:** both sides stay on one thread and use the same
  vectors, so only the difference per call is left.
- **Rows where PyTorch takes about 30 µs:** it starts its threads, which takes that long in this
  build. Our pool needs less than 1 µs.
- **Large tensors:** with 8 threads on a machine that others use as well, times of the same program
  differed by a factor of two between runs.

## Gradients

`mul_recorded` is `mul` with tensors that want a gradient, and `mul_no_grad` the same inside
`no_grad()`. `chain_of_100` runs 100 operators on ten elements, forward and backward. The rows that
begin with `mnist` are the network of the MNIST example with a batch of 64 images: 784 inputs, 128
hidden units, `relu`, 10 outputs, cross entropy. `mnist_accumulating` adds to gradients that exist
already, and `mnist_step` also changes the parameters, as plain gradient descent does. The PyTorch
side includes Python, as in the other tables.

<!-- begin autograd -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 3.54 5.55 6.37.

| benchmark              | torch2rust | PyTorch | PyTorch / torch2rust |
| ---------------------- | ---------: | ------: | -------------------: |
| mul_1                  |     470 ns |  599 ns |                 1.27 |
| mul_recorded_1         |     836 ns | 1.22 µs |                 1.46 |
| mul_no_grad_1          |     427 ns | 1.27 µs |                 2.98 |
| mul_10000              |     989 ns | 1.13 µs |                 1.15 |
| mul_recorded_10000     |    1.40 µs | 1.85 µs |                 1.32 |
| mul_no_grad_10000      |     997 ns | 1.99 µs |                 1.99 |
| backward_of_mul_1      |    2.88 µs | 10.8 µs |                 3.74 |
| chain_of_100_forward   |    69.4 µs | 99.9 µs |                 1.44 |
| chain_of_100           |     151 µs |  277 µs |                 1.84 |
| mnist_forward          |    25.2 µs | 75.1 µs |                 2.99 |
| mnist_forward_backward |    50.0 µs |  199 µs |                 3.97 |
| mnist_accumulating     |    54.3 µs |  239 µs |                 4.40 |
| mnist_step             |    56.6 µs |  247 µs |                 4.36 |
<!-- end autograd -->

What our side spends on gradients, for tensors with one element:

- **Recording** a product of two leaves makes six allocations beside the three for the result: the
  node, the metadata of the result, and for each factor a stand-in and the node that will accumulate
  its gradient. The last one is only made if no other graph holds it.
- **Saving** an input needs a stand-in, because a node that owned the tensor itself could form a cycle
  with it. All nodes that save the tensor share one, so `x * x` makes four allocations and not six.
- **The backward pass** of `chain_of_100` spends most of its time in the kernels, above all in setting
  up the iteration over the elements. The engine itself needs little.

## Optimizers and training steps

`step` updates the four parameters of the MNIST example (`mnist`) or 100 tensors with 64 elements
(`100x64`), whose gradients are there already. `zero_grad` gives the 100 tensors their gradients back and
then removes them or fills them with zeros. `train` is a whole step for the MNIST example: `zero_grad`,
the network, the cross entropy, `backward` and `step`, for a batch of 64 images.

PyTorch has three implementations of each optimizer: the default, `foreach` and `fused`. Its side of the
table tries all of them before the measurement and uses the fastest.

<!-- begin optim -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 6.91 7.00 7.00.

| benchmark                 | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------- | ---------: | ------: | -------------------: |
| step_sgd_mnist            |    7.93 µs | 54.4 µs |                 6.86 |
| step_sgd_100x64           |    14.8 µs | 66.1 µs |                 4.47 |
| step_sgd_momentum_mnist   |    15.0 µs |  107 µs |                 7.18 |
| step_sgd_momentum_100x64  |    21.2 µs |  200 µs |                 9.41 |
| step_adam_mnist           |    12.8 µs |  126 µs |                 9.85 |
| step_adam_100x64          |    45.3 µs |  602 µs |                13.30 |
| step_adamw_mnist          |    14.1 µs |  124 µs |                 8.81 |
| step_adamw_100x64         |    44.3 µs |  686 µs |                15.51 |
| zero_grad_100x64          |    2.22 µs | 17.6 µs |                 7.93 |
| zero_grad_to_zeros_100x64 |    26.3 µs | 40.2 µs |                 1.53 |
| train_sgd_mnist           |    59.7 µs |  285 µs |                 4.77 |
| train_adam_mnist          |    67.4 µs |  363 µs |                 5.39 |
<!-- end optim -->

- **PyTorch's side** used `foreach` for all rows with 100 small tensors. For the MNIST example it used
  `fused` for momentum, Adam and AdamW, and the default or `foreach` for plain SGD and
  `train_sgd_mnist`, which take about the same time there.
- **Our side** always makes one pass over a parameter, its gradient and its state, and no temporary
  tensors.

## The MNIST example

The training of `examples/rust/mnist_mlp` next to that of `examples/python/mnist_mlp.py`, with the
functions of the two programs. Names with `gpu_` train on `mps`, the others on the CPU. Both compute the same: 784 inputs, 128 numbers after the first layer, 10
classes, batches of 64 images, SGD.

- `step` is a call of `train_step` for a batch that is there already. PyTorch uses the fastest of its three
  implementations of SGD.
- `epoch` is a call of `train`: 938 steps for 60,000 images in a random order, with the loading of the
  batches and one number read at the end. Both programs are as they are in the repository.
- `epoch_fastest_loader` is the same with the fastest loader. That is two worker threads on our side.
  PyTorch chooses between the loader of the example, two worker processes, and a loader that takes the
  images of a batch at once. For our loader that is the usual way.
- `gpu_step` waits for the GPU after each step, and `gpu_step_x16` after 16. A training loop does not wait
  after a step, so the second one is nearer to it.

<!-- begin mnist_mlp -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 8.96 9.33 10.93.

| benchmark                | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------ | ---------: | ------: | -------------------: |
| step                     |    62.5 µs |  280 µs |                 4.47 |
| epoch                    |    76.5 ms |  402 ms |                 5.26 |
| epoch_fastest_loader     |    68.9 ms |  353 ms |                 5.13 |
| gpu_step                 |     144 µs |  657 µs |                 4.57 |
| gpu_epoch                |    70.7 ms |  944 ms |                13.34 |
| gpu_epoch_fastest_loader |    54.3 ms |  885 ms |                16.31 |
| gpu_step_x16             |     754 µs | 6.79 ms |                 9.00 |
<!-- end mnist_mlp -->

A step on the CPU took 54 µs in a program that measured its parts, as medians of 20,000 steps at a load average
of 12:

| part                                 |    time |
| ------------------------------------ | ------: |
| first layer                          | 16.0 µs |
| `relu`                               |  1.5 µs |
| second layer                         |  2.6 µs |
| cross entropy                        |  3.7 µs |
| `backward`                           | 23.3 µs |
| `optimizer.step`                     |  5.8 µs |
| removing old gradients and the graph |  1.0 µs |

- **Two products** of 64x784x128 are the largest part. The one for the gradient of the first layer takes
  9.0 µs and reads both operands in place. The one in the layer itself takes 12.3 µs, because the matrix
  unit needs its weights and images transposed. The weights change in every step, so nothing of that can
  be kept for the next one.
- **About 30 operators** share the rest, most of it for checks, nodes and the 148 allocations of a step.
  Setting up `TensorIterator` was only 3 % of the samples of a profiler, because five of these operators
  use one.

What was tried after our side was faster than PyTorch, as changes of the whole step:

- Copying the bias to the rows of the output directly instead of with `expand` and `copy_`, and making the
  table of the graph large enough at once: 2 % faster.
- Summing the gradient of a bias without a view of the result: 1 % faster.
- 1, 2, 3, 4 or 7 threads for the update of the parameters. More threads update faster, but then the next
  step has to fetch the weights from the caches of several cores. Between 2 and 7 threads the difference
  was below 2 %, and one thread was 8 % slower. Nothing was changed.

## Products on the GPU of a Mac

Both sides make the same calls on `mps`: `torch.mm` and `torch.bmm`, which allocate their results. A
call makes one product, or 16 if the name ends with `x16`, and then waits for the GPU. The wait takes
about 0.1 ms on both sides, as the row `wait` of the next table shows, and it decides the rows with one
small product.

<!-- begin gpu_matmul -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 7.11 10.28 11.77.

| benchmark                 | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------- | ---------: | ------: | -------------------: |
| f32_64_x16                |     148 µs |  416 µs |                 2.80 |
| f32_128_x16               |     147 µs |  349 µs |                 2.37 |
| f32_256_x16               |     256 µs |  379 µs |                 1.48 |
| f32_512                   |     146 µs |  186 µs |                 1.27 |
| f32_1024                  |     518 µs |  570 µs |                 1.10 |
| f32_2048                  |    3.34 ms | 3.41 ms |                 1.02 |
| f32_1000                  |     526 µs |  548 µs |                 1.04 |
| f32_2048_transposed       |    3.38 ms | 3.86 ms |                 1.14 |
| mnist_forward_1_x16       |     199 µs |  573 µs |                 2.89 |
| mnist_forward_2_x16       |     127 µs |  390 µs |                 3.07 |
| mnist_backward_2_x16      |     130 µs |  425 µs |                 3.27 |
| mnist_backward_hidden_x16 |     131 µs |  375 µs |                 2.86 |
| mnist_backward_1_x16      |     205 µs |  365 µs |                 1.78 |
| bmm_32x64_x16             |     212 µs |  339 µs |                 1.60 |
| bmm_256x16_x16            |     143 µs |  363 µs |                 2.55 |
| matrix_vector_x16         |    1.15 ms | 1.19 ms |                 1.03 |
| vector_matrix_x16         |    1.09 ms | 1.31 ms |                 1.20 |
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
one operator on one element. `chain_of_20` adds 20 times, each time to the result before.
`expression_1000000` is `(x - y) * (x - y) * 0.5 + x` in four operators. `item` reads a number back.

<!-- begin gpu_ops -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 6.08 7.77 9.72.

| benchmark                    | torch2rust | PyTorch | PyTorch / torch2rust |
| ---------------------------- | ---------: | ------: | -------------------: |
| wait                         |    95.9 µs | 97.3 µs |                 1.01 |
| add_1_x16                    |     136 µs |  132 µs |                 0.97 |
| add_1000_x16                 |     127 µs |  128 µs |                 1.00 |
| add_100000_x4                |     111 µs |  108 µs |                 0.97 |
| add_1000000_x4               |     203 µs |  201 µs |                 0.99 |
| add_10000000_x4              |    2.23 ms | 2.24 ms |                 1.00 |
| relu_1000000_x4              |     177 µs |  181 µs |                 1.02 |
| gelu_1000000_x4              |     211 µs |  270 µs |                 1.27 |
| sum_1000000_x4               |     142 µs |  243 µs |                 1.71 |
| sum_rows_1000x1000_x4        |     202 µs |  200 µs |                 0.99 |
| softmax_64x10_x16            |     152 µs |  408 µs |                 2.69 |
| softmax_1000x1000_x4         |     245 µs |  368 µs |                 1.50 |
| cross_entropy_64x10_x16      |     168 µs | 1.18 ms |                 7.04 |
| sgd_784x128_x16              |     111 µs |  162 µs |                 1.46 |
| transposed_copy_1000x1000_x4 |     337 µs |  374 µs |                 1.11 |
| convert_1000000_x4           |     220 µs |  289 µs |                 1.32 |
| from_cpu_1000000             |    50.3 µs |  143 µs |                 2.84 |
| to_cpu_1000000               |    51.1 µs |  151 µs |                 2.95 |
| chain_of_20                  |     129 µs |  139 µs |                 1.08 |
| expression_1000000_x4        |     211 µs |  471 µs |                 2.23 |
| item                         |    89.9 µs |  104 µs |                 1.16 |
<!-- end gpu_ops -->

For operators on a million elements the memory is the limit, so both sides take the same time.

The rows near 1 are equal to PyTorch: in seven runs at load averages from 6 to 32, `add_100000_x4` lay
between 0.91 and 1.02. It consists of 15 µs of work and a wait that is the same for both. With one addition
of 100,000 numbers, the command goes to the GPU after 6 µs, the GPU begins after 43 µs and is done after
49 µs, and the program notices that after 87 µs.

### Joined commands

Commands wait until 16 have come together or somebody waits for a result. Then elementwise commands become
one kernel where nobody can see the results between them any more, and so do the two parts of
`cross_entropy`. Medians of 9 rounds at a load average of 7, with joining turned off and on:

| benchmark               | separate |  joined | PyTorch |
| ----------------------- | -------: | ------: | ------: |
| expression_1000000_x4   |   478 µs |  206 µs |  486 µs |
| cross_entropy_64x10_x16 |   195 µs |  163 µs | 1.18 ms |
| chain_of_20             |   127 µs |  127 µs |  145 µs |

Joining pays where the memory is the limit, or where the GPU would have to finish one small command before
the next. The 20 additions of small tensors are no faster, although they are two kernels then. Besides the
wait, their time is that of 20 operators on the CPU.

Compiling a joined kernel takes 10 to 60 ms, so a thread does that while the program goes on, and only for
a combination that has come up four times. The first 20 steps of the MNIST example, with a wait after each,
took 212 to 229 ms in three runs with joining and 153 to 243 ms without. Nearly all of that is the first
step, which compiles the separate kernels. Four joined kernels were compiled in 2,000 steps, all of them
near the start. Between the steps 20 and 200, the slowest took 331 µs with joining and 406 µs without.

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

## Optimizers and training steps on the GPU of a Mac

The same on `mps`. A call makes one step, or 16 if the name ends with `x16`, and then waits for the GPU.
The wait takes about 0.1 ms, as the row `wait` of the table before shows.

<!-- begin gpu_optim -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 7.17 9.44 11.23.

| benchmark                     | torch2rust | PyTorch | PyTorch / torch2rust |
| ----------------------------- | ---------: | ------: | -------------------: |
| step_sgd_mnist                |     101 µs |  153 µs |                 1.52 |
| step_sgd_100x64               |     130 µs |  230 µs |                 1.76 |
| step_sgd_momentum_mnist       |    92.5 µs |  182 µs |                 1.96 |
| step_sgd_momentum_100x64      |     146 µs |  309 µs |                 2.12 |
| step_adam_mnist               |     108 µs |  427 µs |                 3.95 |
| step_adam_100x64              |     210 µs |  600 µs |                 2.85 |
| step_adamw_mnist              |    98.1 µs |  442 µs |                 4.51 |
| step_adamw_100x64             |     212 µs |  601 µs |                 2.83 |
| zero_grad_100x64              |    2.27 µs | 18.1 µs |                 8.00 |
| zero_grad_to_zeros_100x64     |     177 µs |  317 µs |                 1.78 |
| train_sgd_mnist               |     132 µs |  620 µs |                 4.69 |
| train_adam_mnist              |     136 µs |  874 µs |                 6.43 |
| step_sgd_mnist_x16            |     148 µs |  447 µs |                 3.02 |
| step_sgd_100x64_x16           |    1.08 ms | 1.67 ms |                 1.54 |
| step_sgd_momentum_mnist_x16   |     169 µs |  886 µs |                 5.23 |
| step_sgd_momentum_100x64_x16  |    1.28 ms | 2.52 ms |                 1.97 |
| step_adam_mnist_x16           |     216 µs | 3.59 ms |                16.64 |
| step_adam_100x64_x16          |    1.92 ms | 6.44 ms |                 3.36 |
| step_adamw_mnist_x16          |     214 µs | 3.82 ms |                17.89 |
| step_adamw_100x64_x16         |    2.00 ms | 6.57 ms |                 3.28 |
| zero_grad_100x64_x16          |    36.1 µs |  289 µs |                 8.01 |
| zero_grad_to_zeros_100x64_x16 |    1.93 ms | 2.86 ms |                 1.48 |
| train_sgd_mnist_x16           |     779 µs | 6.70 ms |                 8.60 |
| train_adam_mnist_x16          |     810 µs | 7.85 ms |                 9.69 |
<!-- end gpu_optim -->

- **PyTorch's side** used `fused` for all rows with 100 small tensors, for which the other two take up to
  12 times as long.
- **Our side** makes one command for each parameter. Metal needs about 7 µs to begin and hand over a group
  of commands, which are usually 16. With 100 small tensors that was 40 % of the time, so an optimizer now
  sends the commands of a step together. `step_sgd_100x64_x16` went from 1.74 to 1.07 ms, and from 0.92 to
  1.77 times the speed of PyTorch.

### The training step of the MNIST example

If the program does not wait for each step, the GPU was the limit at first, and now the CPU nearly is. These
are the times for a step when 16 are sent before a wait, as medians of 500 calls in the better two of three runs, at a load average
of 7. *Busy* is the time in which the GPU worked.

| change                                                                     |    busy |   total |
| -------------------------------------------------------------------------- | ------: | ------: |
| before                                                                     | 58.4 µs | 65.3 µs |
| `cross_entropy` is one kernel, and its gradient is one                     | 55.1 µs | 63.3 µs |
| sums load eight elements before they add them, losses are added by planes  | 38.2 µs | 47.8 µs |
| products continue with `relu` and with its gradient                        | 34.3 µs | 46.9 µs |

- **Sums** were the largest part, not the products. The gradient of a bias adds 64 numbers for each of 128
  outputs. One thread did that for each output and waited for every number. On their own, these kernels
  took 20 µs, and now 7.6 µs. The sums are as exact as before.
- **The loss** took 17 to 20 µs for 64 rows, because the threads of a group added their numbers in two
  loops over the memory that they share. The hardware can add up the numbers of 32 threads at once, which
  takes 5 µs with `log_softmax`.

What was tried and brought less than 3 % of the whole step, so that nothing was changed:

- Groups of up to 64 or 128 commands while the GPU is busy: the GPU was busy 7 % less, but the total stayed
  the same, because the CPU is the limit then.
- Seven other sizes of the tiles for the two large products: at most 3 % less on the GPU.
- Leaving out the search for commands to join when there is no chain: less than 1 % of the instructions.

And these did not make the wait shorter by more than the noise:

- Waking the GPU with an empty group of commands as soon as the first command is there.
- Watching a shared event instead of `waitUntilCompleted`: up to 8 µs of 86. The signal takes the same way
  through macOS, and a failed command would be noticed later.
- Sending the very first command alone, instead of the first two.
