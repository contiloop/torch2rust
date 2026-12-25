# Speed next to PyTorch

`cargo xtask bench` measures these tables, and `cargo xtask bench --save` replaces them. Both
programs run on the same machine and take turns, and the tables compare medians. A number above 1 in
the last column means that torch2rust is faster. All tables are from a Mac, except those in the section
[x86-64 Linux](#x86-64-linux).

**The numbers are preliminary.** Other programs were running during the measurements, as the load
averages show. Taking turns makes that affect both sides, but not equally. In seven runs at load
averages from 4 to 22, `f32_1024` lay between 0.87 and 1.28 and `f64_512` between 0.96 and 1.05, so
both should be read as equal to PyTorch. The tables from the Mac are older than the last changes of the
CPU kernels, and nobody has repeated them on an idle machine.

## Products of matrices and vectors

The PyTorch side calls `torch.mm`, `torch.bmm`, `torch.mv` and `torch.dot` with a given result
tensor. Our side calls the raw kernels, which know no tensors. So PyTorch's times include Python and
its dispatcher, and ours do not. `f32_1`, a product of two numbers, shows how much that is: about
0.3 µs. It decides the smallest rows of the table and does not matter from `f32_256` on.

`f32_64` is a product of two 64x64 matrices. The rows that begin with `mnist` are the products of a
training step of the MNIST example, in the memory layout that they have there.

<!-- begin matmul -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 4.81 4.81 5.55.

| benchmark             | torch2rust | PyTorch | PyTorch / torch2rust |
| --------------------- | ---------: | ------: | -------------------: |
| f32_1                 |    47.8 ns |  416 ns |                 8.71 |
| f32_16                |     143 ns |  780 ns |                 5.45 |
| f32_32                |     157 ns |  826 ns |                 5.26 |
| f32_64                |     438 ns | 1.33 µs |                 3.04 |
| f32_128               |    2.53 µs | 4.21 µs |                 1.67 |
| f32_256               |    13.8 µs | 24.5 µs |                 1.78 |
| f32_512               |    87.4 µs |  103 µs |                 1.18 |
| f32_1024              |     679 µs |  679 µs |                 1.00 |
| f32_2048              |    5.45 ms | 5.56 ms |                 1.02 |
| f64_64                |    1.29 µs | 2.53 µs |                 1.95 |
| f64_512               |     357 µs |  349 µs |                 0.98 |
| mnist_forward_1       |    9.58 µs | 14.0 µs |                 1.47 |
| mnist_forward_2       |     490 ns | 1.57 µs |                 3.20 |
| mnist_backward_2      |     165 ns |  867 ns |                 5.25 |
| mnist_backward_hidden |     291 ns | 1.02 µs |                 3.50 |
| mnist_backward_1      |    7.21 µs | 9.52 µs |                 1.32 |
| bmm_32x64             |    10.0 µs | 53.2 µs |                 5.30 |
| mv_64                 |     178 ns |  696 ns |                 3.90 |
| mv_512                |    2.79 µs | 3.70 µs |                 1.33 |
| mv_512_transposed     |    1.57 µs | 2.14 µs |                 1.36 |
| mv_2048               |    28.5 µs | 55.5 µs |                 1.95 |
| mv_2048_transposed    |    39.5 µs | 69.6 µs |                 1.76 |
| dot_4096              |     214 ns |  842 ns |                 3.93 |
| dot_1048576           |    6.63 µs | 12.3 µs |                 1.86 |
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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 4.99 5.78 5.77.

| benchmark          | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------ | ---------: | ------: | -------------------: |
| empty_parallel_for |     705 ns | 26.7 µs |                37.90 |
| call_overhead      |    2.69 ns |  112 ns |                41.82 |
<!-- end parallel -->

## Operators

The methods of `Tensor` next to those of `torch.Tensor`, which are called from Python. `ops.py` says
what each row does. A name ends with the number of elements or the shape. A `_` at its end means that
the operator writes to its first operand, so that no result has to be allocated.

<!-- begin ops -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 5.71 6.01 5.84.

| benchmark                              | torch2rust | PyTorch | PyTorch / torch2rust |
| -------------------------------------- | ---------: | ------: | -------------------: |
| add_1                                  |     500 ns |  703 ns |                 1.41 |
| add_100                                |     429 ns |  570 ns |                 1.33 |
| add_10000                              |    1.02 µs | 1.18 µs |                 1.16 |
| add_1000000                            |    16.8 µs | 54.7 µs |                 3.25 |
| add__1                                 |     359 ns |  391 ns |                 1.09 |
| add__100                               |     367 ns |  396 ns |                 1.08 |
| add__10000                             |     834 ns |  981 ns |                 1.18 |
| add__1000000                           |    14.4 µs | 44.1 µs |                 3.07 |
| add_scalar_1                           |     673 ns | 1.35 µs |                 2.01 |
| add_scalar_100                         |     685 ns | 1.39 µs |                 2.03 |
| add_scalar_10000                       |    1.24 µs | 1.82 µs |                 1.47 |
| add_scalar_1000000                     |    16.2 µs | 46.9 µs |                 2.90 |
| mul_1                                  |     414 ns |  563 ns |                 1.36 |
| mul_100                                |     428 ns |  561 ns |                 1.31 |
| mul_10000                              |     964 ns | 1.18 µs |                 1.22 |
| mul_1000000                            |    16.4 µs | 49.1 µs |                 2.99 |
| mul_scalar__1                          |     549 ns | 1.13 µs |                 2.05 |
| mul_scalar__100                        |     555 ns | 1.14 µs |                 2.06 |
| mul_scalar__10000                      |    1.02 µs | 1.48 µs |                 1.44 |
| mul_scalar__1000000                    |    13.0 µs | 40.8 µs |                 3.13 |
| div_100                                |     430 ns |  565 ns |                 1.32 |
| div_10000                              |    1.01 µs | 1.24 µs |                 1.23 |
| div_1000000                            |    16.5 µs | 46.9 µs |                 2.84 |
| sqrt_100                               |     374 ns |  513 ns |                 1.37 |
| sqrt_10000                             |    1.26 µs | 28.4 µs |                22.57 |
| sqrt_1000000                           |    18.1 µs | 60.6 µs |                 3.35 |
| lt_100                                 |     447 ns |  528 ns |                 1.18 |
| lt_10000                               |     901 ns | 3.03 µs |                 3.36 |
| lt_1000000                             |    12.0 µs | 71.8 µs |                 6.00 |
| relu_1                                 |     394 ns |  521 ns |                 1.32 |
| relu_100                               |     402 ns |  513 ns |                 1.28 |
| relu_10000                             |     866 ns | 1.06 µs |                 1.22 |
| relu_1000000                           |    15.7 µs | 43.1 µs |                 2.73 |
| exp_1                                  |     359 ns |  510 ns |                 1.42 |
| exp_100                                |     395 ns |  566 ns |                 1.43 |
| exp_10000                              |    2.14 µs | 29.7 µs |                13.89 |
| exp_1000000                            |    49.5 µs |  157 µs |                 3.16 |
| log_100                                |     425 ns |  618 ns |                 1.45 |
| log_10000                              |    2.66 µs | 28.6 µs |                10.76 |
| log_1000000                            |    84.3 µs |  214 µs |                 2.54 |
| tanh_100                               |     421 ns |  734 ns |                 1.74 |
| tanh_10000                             |    2.58 µs | 28.0 µs |                10.85 |
| tanh_1000000                           |    85.7 µs |  350 µs |                 4.08 |
| sigmoid_100                            |     402 ns |  581 ns |                 1.45 |
| sigmoid_10000                          |    2.26 µs | 8.04 µs |                 3.56 |
| sigmoid_1000000                        |    61.1 µs |  144 µs |                 2.36 |
| gelu_100                               |     439 ns |  597 ns |                 1.36 |
| gelu_10000                             |    3.20 µs | 9.23 µs |                 2.88 |
| gelu_1000000                           |     113 µs |  172 µs |                 1.52 |
| gelu_tanh_100                          |     445 ns |  796 ns |                 1.79 |
| gelu_tanh_10000                        |    3.11 µs | 27.5 µs |                 8.82 |
| gelu_tanh_1000000                      |     103 µs |  401 µs |                 3.88 |
| silu_100                               |     404 ns |  640 ns |                 1.59 |
| silu_10000                             |    2.36 µs | 8.16 µs |                 3.46 |
| silu_1000000                           |    59.1 µs |  143 µs |                 2.41 |
| sin_100                                |     436 ns |  587 ns |                 1.34 |
| sin_10000                              |    2.91 µs | 29.2 µs |                10.06 |
| sin_1000000                            |     106 µs |  182 µs |                 1.71 |
| pow_2_100                              |     404 ns |  708 ns |                 1.75 |
| pow_2_10000                            |     834 ns | 1.15 µs |                 1.37 |
| pow_2_1000000                          |    15.8 µs | 59.8 µs |                 3.78 |
| pow_1.7_100                            |     777 ns | 1.28 µs |                 1.65 |
| pow_1.7_10000                          |    7.24 µs | 51.9 µs |                 7.16 |
| pow_1.7_1000000                        |     505 µs |  786 µs |                 1.56 |
| add_row                                |    14.6 µs | 57.2 µs |                 3.91 |
| add_column                             |    16.3 µs | 56.9 µs |                 3.49 |
| add_bias_64x10                         |     664 ns |  822 ns |                 1.24 |
| add_transposed                         |    58.4 µs | 87.5 µs |                 1.50 |
| sum_64x10                              |     610 ns |  827 ns |                 1.35 |
| sum_rows_64x10                         |     940 ns | 1.09 µs |                 1.16 |
| sum_columns_64x10                      |     760 ns |  978 ns |                 1.29 |
| mean_64x10                             |     612 ns | 1.70 µs |                 2.78 |
| max_64x10                              |     232 ns |  579 ns |                 2.49 |
| max_rows_64x10                         |     921 ns | 28.8 µs |                31.23 |
| argmax_rows_64x10                      |    1.07 µs | 1.28 µs |                 1.19 |
| argmax_columns_64x10                   |     951 ns | 2.03 µs |                 2.13 |
| softmax_64x10                          |    1.21 µs | 27.7 µs |                22.94 |
| log_softmax_64x10                      |    1.66 µs | 27.7 µs |                16.71 |
| sum_1000x1000                          |    8.70 µs | 39.7 µs |                 4.56 |
| sum_rows_1000x1000                     |    9.23 µs | 38.7 µs |                 4.19 |
| sum_columns_1000x1000                  |    19.7 µs | 42.9 µs |                 2.18 |
| mean_1000x1000                         |    8.10 µs | 40.8 µs |                 5.04 |
| max_1000x1000                          |    6.97 µs | 48.8 µs |                 7.00 |
| max_rows_1000x1000                     |    68.5 µs | 80.1 µs |                 1.17 |
| argmax_rows_1000x1000                  |    69.9 µs |  139 µs |                 1.98 |
| argmax_columns_1000x1000               |    47.1 µs |  309 µs |                 6.55 |
| softmax_1000x1000                      |    80.2 µs |  182 µs |                 2.27 |
| log_softmax_1000x1000                  |    75.2 µs |  167 µs |                 2.22 |
| softmax_columns_1000x1000              |     103 µs |  279 µs |                 2.71 |
| var_1000x1000                          |     113 µs |  194 µs |                 1.72 |
| norm_1000x1000                         |    9.20 µs |  173 µs |                18.84 |
| cumsum_1000x1000                       |    47.6 µs |  164 µs |                 3.46 |
| nll_loss_64x10                         |     516 ns |  920 ns |                 1.78 |
| cross_entropy_64x10                    |    2.29 µs | 30.5 µs |                13.31 |
| mse_loss_64x10                         |    1.33 µs | 3.46 µs |                 2.61 |
| clone_100                              |     394 ns |  586 ns |                 1.49 |
| copy__100                              |     282 ns |  365 ns |                 1.29 |
| zeros_100                              |     345 ns |  492 ns |                 1.43 |
| fill__100                              |     223 ns |  407 ns |                 1.83 |
| clone_1000000                          |    17.6 µs | 48.5 µs |                 2.76 |
| copy__1000000                          |    17.8 µs | 38.7 µs |                 2.18 |
| zeros_1000000                          |    15.8 µs | 45.0 µs |                 2.85 |
| fill__1000000                          |    15.7 µs | 36.3 µs |                 2.32 |
| copy_transposed_1000x1000              |    31.5 µs |  317 µs |                10.08 |
| copy_transposed_64x784                 |    2.52 µs | 17.3 µs |                 6.88 |
| uint8_to_float_64x784                  |    1.83 µs | 29.0 µs |                15.88 |
| float_to_double_1000x1000              |    32.2 µs |  162 µs |                 5.04 |
| index_select_rows                      |    2.36 µs | 30.2 µs |                12.78 |
| index_select_columns                   |    23.0 µs | 29.4 µs |                 1.28 |
| index_rows                             |    12.1 µs | 32.3 µs |                 2.67 |
| gather_1000x100                        |    13.3 µs | 33.3 µs |                 2.50 |
| scatter_add_1000x100                   |    16.9 µs | 37.8 µs |                 2.23 |
| masked_fill_1000x1000                  |    36.9 µs |  331 µs |                 8.95 |
| where_1000x1000                        |    20.8 µs | 91.6 µs |                 4.39 |
| sgd_add_784x128                        |    3.22 µs | 30.1 µs |                 9.34 |
| adam_lerp_784x128                      |    5.92 µs | 30.4 µs |                 5.12 |
| adam_addcmul_784x128                   |    5.40 µs | 30.2 µs |                 5.59 |
| adam_addcdiv_784x128                   |    5.01 µs | 30.5 µs |                 6.08 |
| cat_4x64x784                           |    4.87 µs |  110 µs |                22.63 |
| cat_columns_4x1000x100                 |    8.58 µs |  115 µs |                13.41 |
| tril_1000x1000                         |    12.6 µs | 52.5 µs |                 4.17 |
| sort_100                               |    1.16 µs | 2.36 µs |                 2.04 |
| sort_10000                             |    64.0 µs |  231 µs |                 3.61 |
| sort_1000000                           |    7.17 ms | 60.9 ms |                 8.50 |
| topk_10_of_10000                       |    6.89 µs | 12.4 µs |                 1.81 |
| rand_64x784                            |    34.4 µs | 59.2 µs |                 1.72 |
| randn_64x784                           |    73.1 µs |  338 µs |                 4.63 |
| randperm_60000                         |    80.5 µs |  128 µs |                 1.59 |
| arange_1000                            |     613 ns |  841 ns |                 1.37 |
| view                                   |    59.0 ns |  482 ns |                 8.18 |
| item                                   |    73.1 ns | 99.5 ns |                 1.36 |
| mm_1x1                                 |     330 ns |  574 ns |                 1.74 |
| mnist_linear_64x784x128                |    13.0 µs | 15.2 µs |                 1.17 |
| layer_norm_32x64x128                   |    13.7 µs | 46.9 µs |                 3.43 |
| layer_norm_backward_32x64x128          |    24.7 µs | 80.4 µs |                 3.26 |
| layer_norm_64x512x1024                 |    1.17 ms | 4.45 ms |                 3.81 |
| layer_norm_backward_64x512x1024        |    1.88 ms | 5.43 ms |                 2.88 |
| group_norm_32x64x32x32                 |    56.7 µs |  219 µs |                 3.86 |
| embedding_32x64x128                    |    6.00 µs | 34.2 µs |                 5.69 |
| embedding_backward_32x64x128           |    44.7 µs | 52.9 µs |                 1.18 |
| attention_32x4x64x32                   |     101 µs |  179 µs |                 1.78 |
| attention_backward_32x4x64x32          |     173 µs |  463 µs |                 2.68 |
| attention_causal_32x4x64x32            |     103 µs |  194 µs |                 1.88 |
| attention_backward_causal_32x4x64x32   |     158 µs |  545 µs |                 3.45 |
| attention_1x12x1024x64                 |    2.47 ms | 2.46 ms |                 1.00 |
| attention_backward_1x12x1024x64        |    5.06 ms | 7.32 ms |                 1.45 |
| attention_causal_1x12x1024x64          |    1.43 ms | 2.68 ms |                 1.87 |
| attention_backward_causal_1x12x1024x64 |    2.80 ms | 5.80 ms |                 2.07 |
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
- **`embedding_backward`** adds 2048 rows to a table of 65. PyTorch gives a thread at least 1000 rows of the
  table, so one thread does it. On our side four threads divide the 128 columns. They took twice as long when
  there were eight with 16 columns each, because two of them then shared every cache line.
- **`attention_1x12x1024x64`** has been between equal and 1.13 times as fast. At the speed of large products, its
  products would take 1.1 of the 2.5 ms, and its 12.6 million exponentials another 0.6 ms.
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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 6.13 5.75 6.09.

| benchmark              | torch2rust | PyTorch | PyTorch / torch2rust |
| ---------------------- | ---------: | ------: | -------------------: |
| mul_1                  |     537 ns |  670 ns |                 1.25 |
| mul_recorded_1         |     827 ns | 1.26 µs |                 1.52 |
| mul_no_grad_1          |     413 ns | 1.28 µs |                 3.10 |
| mul_10000              |    1.02 µs | 1.16 µs |                 1.13 |
| mul_recorded_10000     |    1.42 µs | 1.83 µs |                 1.29 |
| mul_no_grad_10000      |     985 ns | 1.93 µs |                 1.96 |
| backward_of_mul_1      |    2.89 µs | 10.7 µs |                 3.70 |
| chain_of_100_forward   |    67.3 µs |  100 µs |                 1.49 |
| chain_of_100           |     148 µs |  283 µs |                 1.90 |
| mnist_forward          |    23.7 µs | 73.7 µs |                 3.10 |
| mnist_forward_backward |    47.7 µs |  193 µs |                 4.05 |
| mnist_accumulating     |    53.4 µs |  229 µs |                 4.29 |
| mnist_step             |    55.1 µs |  234 µs |                 4.24 |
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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 5.53 5.91 5.81.

| benchmark                 | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------- | ---------: | ------: | -------------------: |
| step_sgd_mnist            |    11.7 µs | 49.1 µs |                 4.20 |
| step_sgd_100x64           |    14.6 µs | 64.3 µs |                 4.42 |
| step_sgd_momentum_mnist   |    20.0 µs |  107 µs |                 5.35 |
| step_sgd_momentum_100x64  |    20.6 µs |  196 µs |                 9.50 |
| step_adam_mnist           |    10.7 µs |  121 µs |                11.30 |
| step_adam_100x64          |    43.0 µs |  566 µs |                13.16 |
| step_adamw_mnist          |    11.1 µs |  121 µs |                10.92 |
| step_adamw_100x64         |    43.4 µs |  646 µs |                14.90 |
| zero_grad_100x64          |    2.20 µs | 17.1 µs |                 7.77 |
| zero_grad_to_zeros_100x64 |    25.9 µs | 39.1 µs |                 1.51 |
| train_sgd_mnist           |    61.2 µs |  255 µs |                 4.17 |
| train_adam_mnist          |    60.7 µs |  329 µs |                 5.42 |
<!-- end optim -->

- **PyTorch's side** used `foreach` for all rows with 100 small tensors. For the MNIST example it used
  `fused` for momentum, Adam and AdamW, and the default or `foreach` for plain SGD and
  `train_sgd_mnist`, which take about the same time there.
- **Our side** always makes one pass over a parameter, its gradient and its state, and no temporary
  tensors.

## From Python

The same Python program with PyTorch and with the Python package of torch2rust. The rows that begin with
`step` and `gpu_step` are whole training steps of the programs in `examples/python`. For them, PyTorch uses
the fastest of its implementations of the optimizer. The other rows are calls so small that they show what the
way from Python to an operator costs. `load_100_batches` goes through a `DataLoader` with a `TensorDataset`.

<!-- begin python -->
Not saved yet. `cargo xtask bench python --save` measures this table.
<!-- end python -->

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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 5.20 5.03 5.48.

| benchmark                | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------ | ---------: | ------: | -------------------: |
| step                     |    61.7 µs |  379 µs |                 6.14 |
| epoch                    |    65.3 ms |  419 ms |                 6.42 |
| epoch_fastest_loader     |    62.9 ms |  357 ms |                 5.67 |
| gpu_step                 |     149 µs |  578 µs |                 3.89 |
| gpu_epoch                |    52.8 ms |  797 ms |                15.10 |
| gpu_epoch_fastest_loader |    49.2 ms |  739 ms |                15.02 |
| gpu_step_x16             |     731 µs | 5.47 ms |                 7.47 |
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

## The GPT example

The training of `examples/rust/char_gpt` next to that of `examples/python/char_gpt.py`, with the functions
of the two programs: 2 layers with 128 numbers for each character, 4 heads, texts of 64 characters in
batches of 32, AdamW. The rows that begin with `mps` run on the GPU, 8 times before each wait for it.

- `forward` computes the loss without gradients.
- `step` is a call of `train_step` for a batch that is there already. PyTorch uses the fastest of its three
  implementations of AdamW.

<!-- begin char_gpt -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 6.03 5.78 6.09.

| benchmark      | torch2rust | PyTorch | PyTorch / torch2rust |
| -------------- | ---------: | ------: | -------------------: |
| forward        |    1.72 ms | 5.63 ms |                 3.27 |
| step           |    4.75 ms | 17.3 ms |                 3.64 |
| mps_forward_x8 |    5.33 ms | 9.80 ms |                 1.84 |
| mps_step_x8    |    16.8 ms | 31.6 ms |                 1.88 |
<!-- end char_gpt -->

The parts of a step on the CPU, each measured by itself with its gradients, as the fastest tenth of 210 calls at
load averages from 7 to 11. A step has two layers. The three projections of attention are one product with 384
columns, and their outputs are not copied. Attention stands for its two operators alone.

| part, with gradients                |    time |
| ----------------------------------- | ------: |
| the four linear layers of a layer   | 1030 µs |
| attention of a layer                |  250 µs |
| GELU of a layer                     |  450 µs |
| the two normalizations of a layer   |   64 µs |
| cross entropy                       |   41 µs |
| both tables of numbers              |   74 µs |
| AdamW for the parameters of a layer |   40 µs |

On `mps`, the times are those that the GPU needs for the kernels of a whole step if each runs alone, as means of
640 steps at load averages from 7 to 12. Together that is 2.46 ms. A step takes 2.1 ms, because independent
commands overlap.

| kernels                                     | commands |    time |
| ------------------------------------------- | -------: | ------: |
| products of the linear layers               |       27 | 1345 µs |
| attention and its gradients                 |        6 |  337 µs |
| layer norm and its gradients                |       15 |  203 µs |
| AdamW                                       |       30 |  142 µs |
| GELU and its gradient                       |        3 |  108 µs |
| sums for the gradients of the biases        |       10 |   92 µs |
| cross entropy                               |        3 |   24 µs |
| additions, copies and the tables of numbers |       25 |  211 µs |

- **The products of the linear layers** are the largest part on both devices. On the GPU they run at 3,700 to
  4,700 GFLOPS, where large ones reach 5,200. Thirteen other tiles were tried for each of their sizes, and for
  the large ones none was more than 4 % faster.
- **Attention on the GPU** took 565 µs of a step before its tiles were narrow ([operators on the
  GPU](#operators-on-the-gpu-of-a-mac)). Its products alone would take 90 µs. The rest goes into the
  exponentials, and into waiting between two products, whose scores go through threadgroup memory.
- **GELU on the CPU** is an exponential and two polynomials for each of a million numbers, about 25 cycles
  for 4 of them.

What was tried after our side was faster than PyTorch:

- On the GPU, narrow tiles for attention, sums that load whole rows, 32 rows in each group for layer norm and
  softmax, and the gradient of GELU as the last step of a product. Together they made a step a quarter faster.
- On the CPU, only the visible scores of a causal mask: 40 % less time for the exponentials, about 1 % of a
  step. Sharing the heads in the backward pass so that a thread can take over those of another one: from about
  375 to 160 µs in each layer, about 7 % of a step. The threads share two matrix units, so they do not finish
  at the same time.
- After that, the same for the normalizations, blocks of 32 places of the query instead of 64, and wider
  parts for the gradient of an embedding: below 2 % each. Only the first was kept.

## Convolutions and the example that uses them

`step` is a call of `train_step` of `examples/rust/mnist_cnn` next to that of `examples/python/mnist_cnn.py`,
for a batch of 64 images that is there already. PyTorch uses the fastest of its three implementations of Adam.
The other rows make single calls with 64 images. Their names have the channels before and after, and the height
and the width of an image. `backward` computes the gradients of the input, the weight and the bias at once. The
rows with `mps` make four calls and then wait for the GPU, which takes about 0.1 ms for each row.

<!-- begin mnist_cnn -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 4.51 5.60 9.97.

| benchmark                             | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------------------- | ---------: | ------: | -------------------: |
| step                                  |    4.00 ms | 28.6 ms |                 7.15 |
| conv3x3_32_64_26x26                   |     679 µs | 6.80 ms |                10.01 |
| conv3x3_32_64_26x26_backward          |    1.74 ms | 12.3 ms |                 7.06 |
| conv1x1_64_64_26x26                   |     270 µs | 12.4 ms |                45.79 |
| conv1x1_64_64_26x26_backward          |     592 µs | 7.03 ms |                11.89 |
| depthwise3x3_64_26x26                 |     575 µs |  679 µs |                 1.18 |
| depthwise3x3_64_26x26_backward        |    1.45 ms |  160 ms |               110.27 |
| conv3x3_64_128_56x56                  |    20.4 ms | 52.5 ms |                 2.58 |
| conv3x3_64_128_56x56_backward         |    35.4 ms | 96.5 ms |                 2.72 |
| max_pool2d                            |     524 µs |  783 µs |                 1.50 |
| max_pool2d_backward                   |    50.5 µs |  372 µs |                 7.37 |
| avg_pool2d                            |     229 µs |  399 µs |                 1.74 |
| batch_norm                            |     208 µs |  722 µs |                 3.47 |
| batch_norm_backward                   |     173 µs |  424 µs |                 2.46 |
| step_mps_x4                           |    5.47 ms | 8.71 ms |                 1.59 |
| conv3x3_32_64_26x26_mps_x4            |     799 µs | 1.07 ms |                 1.35 |
| conv3x3_32_64_26x26_backward_mps_x4   |    2.57 ms | 2.63 ms |                 1.02 |
| conv1x1_64_64_26x26_mps_x4            |     557 µs |  652 µs |                 1.17 |
| conv1x1_64_64_26x26_backward_mps_x4   |    1.13 ms | 1.35 ms |                 1.20 |
| depthwise3x3_64_26x26_mps_x4          |     502 µs |  585 µs |                 1.17 |
| depthwise3x3_64_26x26_backward_mps_x4 |     972 µs | 3.07 ms |                 3.16 |
| conv3x3_64_128_56x56_mps_x4           |    14.8 ms | 17.5 ms |                 1.18 |
| conv3x3_64_128_56x56_backward_mps_x4  |    40.1 ms | 43.8 ms |                 1.09 |
| max_pool2d_mps_x4                     |     278 µs |  377 µs |                 1.35 |
| max_pool2d_backward_mps_x4            |     278 µs | 1.55 ms |                 5.58 |
| avg_pool2d_mps_x4                     |     281 µs |  552 µs |                 1.96 |
| batch_norm_mps_x4                     |     647 µs |  729 µs |                 1.13 |
| batch_norm_backward_mps_x4            |     672 µs | 1.07 ms |                 1.59 |
<!-- end mnist_cnn -->

**On the CPU,** a convolution is a product of matrices for the matrix unit. Patches of the image go straight into
the panels that the unit reads, for a part of the image that fits into the cache. PyTorch computes the forward
pass of batches from 16 images on with NNPACK, and has no fast way for the gradients of depthwise convolutions.

What was tried after our side was faster:

- Parts of 32K, 64K, 256K and 512K elements for the patches instead of 128K. None was faster for the step.
- 8 or 32 parts for the gradient of the weight instead of 16. The difference was within the noise.
- A `max_pool2d` that compares a whole row of the output with one element of the kernel at a time, as vector
  instructions would like it. It took 1.5 ms instead of 0.2 ms for these images, whose rows are short.

The method of Winograd is not used here. It would need fewer multiplications, but its results are less exact: NNPACK
uses it, and its gradients are up to 160 times as far from the exact ones as our tolerance for the CPU allows.

**On the GPU,** there are several kernels:

- **Kernels of 3x3** use the method of Winograd, which needs fewer multiplications. With tiles of 4x4 positions,
  a convolution needs a quarter of them, and with tiles of 2x2 four ninths. The longer the sums over the
  channels are, the less exact it gets, so there are 4x4 positions up to 32 channels before the convolution, and
  2x2 with more. The gradient of the weight always has 2x2. PyTorch does not use this method: if one pixel changes, only the 3x3 positions around it change
  there. Its library computes up to 3.7 TMAC/s for 3x3. For other kernels it reaches 2.6, as our products do.
  How it does that is not known.
- **Small kernels with one input channel for each output,** as in depthwise convolutions and for images with one
  channel, have a kernel in which a thread computes four neighbouring positions, whose pixels are mostly the
  same.
- **All others** are products of blocks of 8 channels and 8 neighbouring positions, up to 4x4 blocks at a time.
  Where an image has a padding, another kernel writes it with zeros around it first.

`relu` after a convolution, and its gradient before one, cost no time of their own, because they are the last step
of these kernels ([joined commands](#joined-commands)). For `conv3x3_64_128_56x56` that would be 0.7 ms more.

If each kernel runs alone, the GPU needs 1.30 ms for a step on `mps`: 0.85 for the convolutions and their
gradients, 0.16 for the products of the linear layers, 0.13 for the pooling and 0.14 for Adam. Before these
kernels it was 2.25 ms.

What limits them now:

- **Tiles of 4x4** need 9/4 of the memory of the image for the transformed pixels. Writing them takes a third of
  the time for 32 channels. If all are written before the first is used, they do not fit the cache of the GPU,
  and a large convolution took 6 % longer. So the tiles are computed in parts of 16 MB.
- **Tiles of 2x2** need four times the memory of the image. Up to 64 outputs, each group of threads transforms
  its pixels itself instead, which is a quarter faster. For the gradient of the weight it does so with less than
  6144 pairs of an input and an output channel. Between the steps of a group, all of its threads wait
  for each other. CubeCL also puts a barrier after each block that is stored. The same kernel without these was
  15 % faster for 64 channels.
- **`max_pool2d_backward`** reads and writes at the speed of the memory. The kernel looks only at the windows that
  cover a pixel. That is right for the indices that `max_pool2d` has computed itself and that nobody has changed,
  which the backend checks. For all others, `scatter_add` adds up the elements as before.

**Exactness.** With random numbers, the error of tiles of 4x4 is about twice that of a direct sum in `float32`.
The tests have a harder case: numbers that are multiples of 1/256, for which a direct sum has no error at all.
The errors here are for such numbers, by the measure of the tests, whose tolerance is 1e-4. With 64 channels,
the gradient of the input was up to 2.6e-4 away from the exact one with tiles of 4x4. That is why there are
tiles of 2x2, whose error was 3e-5. PyTorch is not always within the tolerance either: its gradient of the input
on `mps` was 3.0e-4 away with 256 channels, and ours as well.

The gradient of the weight adds up all positions of all images, which makes long sums. So the hardware only adds
up 16 products at a time, or 32 for large weights. These short sums are added up in two numbers, the sum and what
it lost by rounding, until the elements of the weight are known. The largest errors by the measure of the tests,
with tiles of 4x4 and plain sums, with the kernels as they are, and in PyTorch:

| images and size | channels | 4x4, plain sums |    now | PyTorch, `mps` | PyTorch, CPU |
| --------------- | -------- | --------------: | -----: | -------------: | -----------: |
| 3 of 18x19      | 70 to 72 |          1.1e-4 | 3.0e-5 |              0 |       7.2e-4 |
| 16 of 18x19     | 40 to 40 |          7.5e-4 | 1.9e-7 |         3.5e-7 |       2.9e-5 |
| 16 of 18x19     | 40 to 48 |          3.6e-4 | 7.6e-5 |         1.1e-4 |       1.9e-3 |
| 16 of 18x19     | 48 to 48 |          2.4e-5 | 1.8e-7 |         3.4e-7 |       3.0e-5 |
| 64 of 26x26     | 32 to 64 |          1.4e-3 | 4.6e-5 |         3.1e-5 |       1.1e-3 |

For all other sizes of the suite `gpu_ops`, the error is below 1e-6 now. With random numbers it is up to 2.2e-5 for
the sizes of the suite, 3.4e-5 for the 16 images and 1.0e-4 for the 64, where PyTorch has 4.0e-4 on `mps`. This
costs time: `step_mps_x4` takes 1 to 3 % longer than before, `conv3x3_32_64_26x26_backward_mps_x4` 18 %, and
`conv3x3_64_128_56x56_backward_mps_x4` 36 %.

A pixel that is not finite reaches all positions of its tiles, and not only the 9 whose kernel covers it.
PyTorch does the same on the CPU from 16 images on, but not on `mps`.

What was tried:

- The points 0, ±1, ±2 for tiles of 4x4, which are the usual ones: twice the error of 0, ±√2/2, ±√2. A
  search over other points found none that is more than 6 % better.
- Tiles of 4x4 whose pixels are transformed in the kernel for the products: 1.4 to 1.6 times as long for large
  images, because the threads wait for each other twice for every 8 channels.
- More than 20 other numbers of blocks and planes for the products of the transformed tiles of either size. The
  best ones are in use.
- Two buffers for the transformed pixels that take turns, so that the GPU transforms the next part while it
  multiplies the last one: up to 20 % slower, because both have to fit the cache.
- For the gradient of the weight, tiles of 4x4 with short sums of 8 products: up to 6.9e-5 away for the sizes of
  the suite, and hardly faster than now. In a simulation with exact sums, they were still 1e-4 away with 64
  channels, because the numbers are rounded on the way to the points and back.
- For the gradient of the weight, short sums of 64 products: more than a tenth faster than 16, and up to 1e-4 away.
- For the gradient of the weight, groups that evaluate the tiles for 4x2 or 4x4 blocks of the weight instead of
  2x2: mostly a fifth to a third slower, probably because fewer of them run at the same time.

## x86-64 Linux

These were measured on virtual machines of GitHub (`ubuntu-24.04`), which share their processor with others.
Each has two cores with two threads each, and both sides use two threads, one for each core. One gets a
different processor in every run, so there are two summaries. `cargo xtask bench --save` on Linux replaces
the complete tables below them, which are from the Xeon.

- **torch2rust** needs AVX2 and FMA for its fast kernels. Its products of matrices also use AVX-512, and all
  other kernels stay at 256 bits.
- **PyTorch** chose AVX-512 on both machines, for all of its kernels and in MKL and oneDNN.
- **The columns with AVX2** hold both sides to that, as on a processor without AVX-512:
  `TORCH2RUST_CPU_CAPABILITY=avx2` here, and `ATEN_CPU_CAPABILITY=avx2`, `ONEDNN_MAX_CPU_ISA=AVX2` and
  `MKL_ENABLE_INSTRUCTIONS=AVX2` for PyTorch.

A ratio is PyTorch / torch2rust, so above 1 torch2rust is faster. Times of the same program mostly differed by
less than a tenth between runs, and for `mnist_forward_1` by a third.

Intel Xeon 6975P-C:

| benchmark                               | torch2rust | PyTorch | ratio | torch2rust, AVX2 | PyTorch, AVX2 | ratio, AVX2 |
| --------------------------------------- | ---------: | ------: | ----: | ---------------: | ------------: | ----------: |
| mnist_mlp: step                         |     152 µs |  290 µs |  1.91 |           190 µs |        326 µs |        1.72 |
| mnist_mlp: epoch                        |     163 ms |  542 ms |  3.33 |           204 ms |        572 ms |        2.80 |
| mnist_cnn: step                         |    19.1 ms | 31.8 ms |  1.66 |          29.1 ms |       40.9 ms |        1.41 |
| char_gpt: forward                       |    9.53 ms | 8.03 ms |  0.84 |          12.2 ms |       11.9 ms |        0.98 |
| char_gpt: step                          |    28.4 ms | 28.0 ms |  0.98 |          37.1 ms |       46.3 ms |        1.25 |
| mnist_cnn: conv3x3_32_64_26x26          |    3.98 ms | 4.03 ms |  1.01 |          6.54 ms |       6.51 ms |        0.99 |
| mnist_cnn: conv3x3_32_64_26x26_backward |    8.67 ms | 8.22 ms |  0.95 |          14.5 ms |       14.5 ms |        1.01 |
| mnist_cnn: conv3x3_64_128_56x56         |    81.7 ms |  119 ms |  1.46 |           140 ms |        177 ms |        1.26 |
| mnist_cnn: max_pool2d                   |     626 µs | 5.46 ms |  8.72 |           629 µs |       5.46 ms |        8.69 |
| mnist_cnn: batch_norm_backward          |     684 µs |  616 µs |  0.90 |           682 µs |        603 µs |        0.88 |
| matmul: f32_64                          |    2.38 µs | 4.58 µs |  1.93 |          3.22 µs |       4.22 µs |        1.31 |
| matmul: f32_512                         |     733 µs |  652 µs |  0.89 |          1.21 ms |       1.19 ms |        0.98 |
| matmul: f32_2048                        |    46.1 ms | 39.7 ms |  0.86 |          79.5 ms |       74.9 ms |        0.94 |
| matmul: f64_512                         |    1.51 ms | 1.39 ms |  0.91 |          2.57 ms |       2.43 ms |        0.94 |
| matmul: mnist_forward_1                 |    65.6 µs | 46.7 µs |  0.71 |          62.1 µs |       71.7 µs |        1.15 |
| ops: attention_32x4x64x32               |     545 µs |  466 µs |  0.85 |           622 µs |        618 µs |        0.99 |
| ops: softmax_1000x1000                  |     234 µs |  275 µs |  1.18 |           230 µs |        423 µs |        1.84 |
| ops: layer_norm_32x64x128               |    53.4 µs | 62.0 µs |  1.16 |          53.4 µs |       62.1 µs |        1.16 |
| ops: exp_1000000                        |     148 µs |  141 µs |  0.95 |           149 µs |        142 µs |        0.95 |
| ops: gelu_1000000                       |     423 µs |  168 µs |  0.40 |           426 µs |        353 µs |        0.83 |
| ops: sum_columns_1000x1000              |    69.7 µs | 41.3 µs |  0.59 |          69.0 µs |       43.6 µs |        0.63 |
| ops: randn_64x784                       |    72.5 µs |  115 µs |  1.59 |          71.9 µs |        115 µs |        1.60 |
| optim: step_adam_mnist                  |    32.4 µs | 64.5 µs |  1.99 |          32.3 µs |       63.3 µs |        1.96 |

AMD EPYC 9V74:

| benchmark                               | torch2rust | PyTorch | ratio | torch2rust, AVX2 | PyTorch, AVX2 | ratio, AVX2 |
| --------------------------------------- | ---------: | ------: | ----: | ---------------: | ------------: | ----------: |
| mnist_mlp: step                         |     174 µs |  418 µs |  2.41 |           182 µs |        414 µs |        2.28 |
| mnist_mlp: epoch                        |     189 ms |  646 ms |  3.42 |           195 ms |        640 ms |        3.28 |
| mnist_cnn: step                         |    28.2 ms | 40.4 ms |  1.43 |          28.2 ms |       44.1 ms |        1.56 |
| char_gpt: forward                       |    11.6 ms | 12.8 ms |  1.10 |          11.3 ms |       12.0 ms |        1.06 |
| char_gpt: step                          |    34.1 ms | 49.6 ms |  1.46 |          34.1 ms |       40.9 ms |        1.20 |
| mnist_cnn: conv3x3_32_64_26x26          |    6.63 ms | 6.51 ms |  0.98 |          6.96 ms |       6.76 ms |        0.97 |
| mnist_cnn: conv3x3_32_64_26x26_backward |    14.5 ms | 13.8 ms |  0.95 |          14.4 ms |       14.9 ms |        1.03 |
| mnist_cnn: conv3x3_64_128_56x56         |     140 ms |  198 ms |  1.41 |           141 ms |        204 ms |        1.45 |
| mnist_cnn: max_pool2d                   |     579 µs | 6.48 ms | 11.19 |           578 µs |       6.45 ms |       11.17 |
| mnist_cnn: batch_norm_backward          |     771 µs |  677 µs |  0.88 |           678 µs |        621 µs |        0.92 |
| matmul: f32_64                          |    2.94 µs | 8.20 µs |  2.79 |          3.13 µs |       7.81 µs |        2.49 |
| matmul: f32_512                         |    1.20 ms | 1.32 ms |  1.10 |          1.23 ms |       1.32 ms |        1.08 |
| matmul: f32_2048                        |    78.4 ms | 89.3 ms |  1.14 |          78.5 ms |       84.0 ms |        1.07 |
| matmul: f64_512                         |    2.45 ms | 3.35 ms |  1.37 |          2.49 ms |       3.30 ms |        1.32 |
| matmul: mnist_forward_1                 |    63.3 µs | 75.3 µs |  1.19 |          64.0 µs |       74.8 µs |        1.17 |
| ops: attention_32x4x64x32               |     558 µs |  790 µs |  1.41 |           559 µs |        789 µs |        1.41 |
| ops: softmax_1000x1000                  |     210 µs |  290 µs |  1.38 |           211 µs |        422 µs |        2.00 |
| ops: layer_norm_32x64x128               |    50.2 µs | 78.5 µs |  1.57 |          49.3 µs |       78.5 µs |        1.59 |
| ops: exp_1000000                        |     121 µs |  418 µs |  3.46 |           120 µs |        416 µs |        3.47 |
| ops: gelu_1000000                       |     483 µs |  236 µs |  0.49 |           483 µs |        370 µs |        0.77 |
| ops: sum_columns_1000x1000              |    49.0 µs | 33.4 µs |  0.68 |          48.9 µs |       33.3 µs |        0.68 |
| ops: randn_64x784                       |    59.3 µs |  140 µs |  2.36 |          60.7 µs |        140 µs |        2.30 |
| optim: step_adam_mnist                  |    25.4 µs | 63.4 µs |  2.50 |          25.4 µs |       65.2 µs |        2.56 |

On the EPYC, torch2rust is at least as fast in 208 of the 218 benchmarks, and on the Xeon in 183. What is behind,
and why:

- **Functions of many numbers:** on the Xeon `gelu`, `tanh`, `log` and `sin`, on the EPYC `gelu` and `pow`.
  PyTorch computes them with 512-bit vectors and ours have 256 bits. That is also a part of `attention` and
  `char_gpt/forward`. PyTorch's `gelu` is 1.2 to 1.3 times as fast with AVX2 too.
- **Products of matrices on the Xeon:** MKL is 9 to 16 % faster with AVX-512, and at most 6 % for large ones
  with AVX2. In `mnist_forward_1` the weights have to be packed, because they are transposed, which takes a
  large part of the time. There our AVX-512 gains nothing over AVX2.
- **`sum_columns_1000x1000`, `batch_norm_backward`:** the vectors are not the reason, because both sides are as
  fast with AVX2. What is has not been found.
- **`cumsum_1000x1000`, `max_rows_1000x1000`** on the Xeon: not examined.
- **`embedding`, `item`, `zeros_1000000`:** differences of a few nanoseconds for a call, or of the time to copy or
  to fill memory.

What was tried and did not help:

- Two threads for each core. They share its arithmetic units, and products were as fast as with one.
- Tiles written in assembly language for the products. The compiler's were as fast.
- Transposing long rows in parts that fit into the first cache, with and without prefetching.

### Products of matrices and vectors

<!-- begin matmul x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.50, 1.76, 1.97.

| benchmark             | torch2rust | PyTorch | PyTorch / torch2rust |
| --------------------- | ---------: | ------: | -------------------: |
| f32_1                 |    64.0 ns |  692 ns |                10.82 |
| f32_16                |    91.2 ns |  829 ns |                 9.09 |
| f32_32                |     373 ns | 1.17 µs |                 3.12 |
| f32_64                |    2.38 µs | 4.58 µs |                 1.93 |
| f32_128               |    13.0 µs | 14.4 µs |                 1.11 |
| f32_256               |    97.6 µs | 86.8 µs |                 0.89 |
| f32_512               |     733 µs |  652 µs |                 0.89 |
| f32_1024              |    5.85 ms | 5.12 ms |                 0.87 |
| f32_2048              |    46.1 ms | 39.7 ms |                 0.86 |
| f64_64                |    4.11 µs | 6.37 µs |                 1.55 |
| f64_512               |    1.51 ms | 1.39 ms |                 0.91 |
| mnist_forward_1       |    65.6 µs | 46.7 µs |                 0.71 |
| mnist_forward_2       |    1.82 µs | 2.71 µs |                 1.49 |
| mnist_backward_2      |     908 ns | 1.81 µs |                 2.00 |
| mnist_backward_hidden |    1.13 µs | 1.80 µs |                 1.59 |
| mnist_backward_1      |    37.5 µs | 39.4 µs |                 1.05 |
| bmm_32x64             |    52.8 µs | 44.0 µs |                 0.83 |
| mv_64                 |     239 ns |  915 ns |                 3.82 |
| mv_512                |    6.02 µs | 8.80 µs |                 1.46 |
| mv_512_transposed     |    10.9 µs | 8.29 µs |                 0.76 |
| mv_2048               |     287 µs |  293 µs |                 1.02 |
| mv_2048_transposed    |     326 µs |  316 µs |                 0.97 |
| dot_4096              |     219 ns |  840 ns |                 3.83 |
| dot_1048576           |     141 µs |  146 µs |                 1.04 |
<!-- end matmul x86-64 -->

### Operators

<!-- begin ops x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.29, 1.54, 1.80.

| benchmark                              | torch2rust | PyTorch | PyTorch / torch2rust |
| -------------------------------------- | ---------: | ------: | -------------------: |
| add_1                                  |     660 ns |  818 ns |                 1.24 |
| add_100                                |     664 ns |  820 ns |                 1.23 |
| add_10000                              |    1.67 µs | 1.80 µs |                 1.08 |
| add_1000000                            |     206 µs |  210 µs |                 1.02 |
| add__1                                 |     572 ns |  736 ns |                 1.29 |
| add__100                               |     577 ns |  743 ns |                 1.29 |
| add__10000                             |    1.38 µs | 1.53 µs |                 1.10 |
| add__1000000                           |     136 µs |  139 µs |                 1.02 |
| add_scalar_1                           |    1.01 µs | 1.92 µs |                 1.90 |
| add_scalar_100                         |    1.02 µs | 1.85 µs |                 1.82 |
| add_scalar_10000                       |    1.89 µs | 2.72 µs |                 1.44 |
| add_scalar_1000000                     |     136 µs |  144 µs |                 1.06 |
| mul_1                                  |     653 ns |  836 ns |                 1.28 |
| mul_100                                |     655 ns |  850 ns |                 1.30 |
| mul_10000                              |    1.67 µs | 1.87 µs |                 1.12 |
| mul_1000000                            |     206 µs |  211 µs |                 1.02 |
| mul_scalar__1                          |     929 ns | 1.72 µs |                 1.85 |
| mul_scalar__100                        |    1.34 µs | 2.24 µs |                 1.67 |
| mul_scalar__10000                      |    43.0 µs | 43.9 µs |                 1.02 |
| mul_scalar__1000000                    |    42.2 µs | 51.0 µs |                 1.21 |
| div_100                                |     668 ns |  836 ns |                 1.25 |
| div_10000                              |    2.55 µs | 2.54 µs |                 1.00 |
| div_1000000                            |     206 µs |  210 µs |                 1.02 |
| sqrt_100                               |     557 ns |  779 ns |                 1.40 |
| sqrt_10000                             |    2.52 µs | 2.77 µs |                 1.10 |
| sqrt_1000000                           |     136 µs |  141 µs |                 1.04 |
| lt_100                                 |     677 ns |  746 ns |                 1.10 |
| lt_10000                               |    1.53 µs | 6.06 µs |                 3.97 |
| lt_1000000                             |     155 µs |  300 µs |                 1.94 |
| relu_1                                 |     635 ns |  717 ns |                 1.13 |
| relu_100                               |     636 ns |  714 ns |                 1.12 |
| relu_10000                             |    1.48 µs | 1.56 µs |                 1.05 |
| relu_1000000                           |     136 µs |  140 µs |                 1.03 |
| exp_1                                  |     548 ns |  723 ns |                 1.32 |
| exp_100                                |     564 ns |  754 ns |                 1.34 |
| exp_10000                              |    2.76 µs | 2.85 µs |                 1.03 |
| exp_1000000                            |     148 µs |  141 µs |                 0.95 |
| log_100                                |     593 ns |  774 ns |                 1.30 |
| log_10000                              |    3.91 µs | 3.23 µs |                 0.83 |
| log_1000000                            |     250 µs |  142 µs |                 0.57 |
| tanh_100                               |     608 ns |  753 ns |                 1.24 |
| tanh_10000                             |    4.91 µs | 3.43 µs |                 0.70 |
| tanh_1000000                           |     360 µs |  151 µs |                 0.42 |
| sigmoid_100                            |     576 ns |  706 ns |                 1.23 |
| sigmoid_10000                          |    3.07 µs | 4.26 µs |                 1.39 |
| sigmoid_1000000                        |     165 µs |  196 µs |                 1.19 |
| gelu_100                               |     638 ns | 6.35 µs |                 9.95 |
| gelu_10000                             |    6.46 µs | 7.94 µs |                 1.23 |
| gelu_1000000                           |     423 µs |  168 µs |                 0.40 |
| gelu_tanh_100                          |     629 ns |  984 ns |                 1.56 |
| gelu_tanh_10000                        |    6.27 µs | 17.2 µs |                 2.75 |
| gelu_tanh_1000000                      |     419 µs |  840 µs |                 2.01 |
| silu_100                               |     573 ns |  792 ns |                 1.38 |
| silu_10000                             |    3.18 µs | 4.55 µs |                 1.43 |
| silu_1000000                           |     173 µs |  205 µs |                 1.18 |
| sin_100                                |     608 ns |  765 ns |                 1.26 |
| sin_10000                              |    5.05 µs | 4.05 µs |                 0.80 |
| sin_1000000                            |     315 µs |  181 µs |                 0.57 |
| pow_2_100                              |     610 ns | 1.10 µs |                 1.81 |
| pow_2_10000                            |    1.46 µs | 2.03 µs |                 1.40 |
| pow_2_1000000                          |     135 µs |  143 µs |                 1.06 |
| pow_1.7_100                            |     891 ns | 1.42 µs |                 1.60 |
| pow_1.7_10000                          |    13.9 µs | 24.6 µs |                 1.78 |
| pow_1.7_1000000                        |    1.18 ms | 1.22 ms |                 1.04 |
| add_row                                |     137 µs |  141 µs |                 1.03 |
| add_column                             |     135 µs |  141 µs |                 1.04 |
| add_bias_64x10                         |    1.12 µs | 1.19 µs |                 1.07 |
| add_transposed                         |     306 µs |  327 µs |                 1.07 |
| sum_64x10                              |    1000 ns | 1.17 µs |                 1.17 |
| sum_rows_64x10                         |    1.48 µs | 1.71 µs |                 1.15 |
| sum_columns_64x10                      |    1.06 µs | 1.46 µs |                 1.38 |
| mean_64x10                             |    1.03 µs | 2.55 µs |                 2.48 |
| max_64x10                              |     485 ns |  788 ns |                 1.63 |
| max_rows_64x10                         |    1.03 µs | 4.21 µs |                 4.07 |
| argmax_rows_64x10                      |    1.33 µs | 2.09 µs |                 1.57 |
| argmax_columns_64x10                   |    1.52 µs | 3.37 µs |                 2.21 |
| softmax_64x10                          |    2.11 µs | 7.06 µs |                 3.34 |
| log_softmax_64x10                      |    2.70 µs | 6.09 µs |                 2.26 |
| sum_1000x1000                          |    36.8 µs | 36.9 µs |                 1.00 |
| sum_rows_1000x1000                     |    35.9 µs | 36.8 µs |                 1.02 |
| sum_columns_1000x1000                  |    69.7 µs | 41.3 µs |                 0.59 |
| mean_1000x1000                         |    38.8 µs | 36.8 µs |                 0.95 |
| max_1000x1000                          |    42.0 µs | 96.0 µs |                 2.29 |
| max_rows_1000x1000                     |     298 µs |  252 µs |                 0.85 |
| argmax_rows_1000x1000                  |     302 µs |  717 µs |                 2.37 |
| argmax_columns_1000x1000               |     135 µs |  888 µs |                 6.60 |
| softmax_1000x1000                      |     234 µs |  275 µs |                 1.18 |
| log_softmax_1000x1000                  |     248 µs |  312 µs |                 1.26 |
| softmax_columns_1000x1000              |     453 µs |  511 µs |                 1.13 |
| var_1000x1000                          |     148 µs |  328 µs |                 2.21 |
| norm_1000x1000                         |    41.0 µs |  144 µs |                 3.50 |
| cumsum_1000x1000                       |     391 µs |  290 µs |                 0.74 |
| nll_loss_64x10                         |    1.01 µs | 1.18 µs |                 1.17 |
| cross_entropy_64x10                    |    3.86 µs | 7.36 µs |                 1.90 |
| mse_loss_64x10                         |    2.15 µs | 5.34 µs |                 2.48 |
| clone_100                              |     705 ns |  873 ns |                 1.24 |
| copy__100                              |     496 ns |  687 ns |                 1.39 |
| zeros_100                              |     537 ns |  628 ns |                 1.17 |
| fill__100                              |     362 ns |  732 ns |                 2.02 |
| clone_1000000                          |     137 µs |  142 µs |                 1.04 |
| copy__1000000                          |     136 µs |  139 µs |                 1.02 |
| zeros_1000000                          |    44.5 µs | 39.3 µs |                 0.88 |
| fill__1000000                          |    45.3 µs | 47.2 µs |                 1.04 |
| copy_transposed_1000x1000              |     217 µs |  867 µs |                 3.99 |
| copy_transposed_64x784                 |    9.38 µs | 28.9 µs |                 3.08 |
| uint8_to_float_64x784                  |    3.80 µs | 4.49 µs |                 1.18 |
| float_to_double_1000x1000              |     207 µs |  213 µs |                 1.03 |
| index_select_rows                      |    5.10 µs | 5.33 µs |                 1.04 |
| index_select_columns                   |    54.2 µs |  104 µs |                 1.91 |
| index_rows                             |    6.73 µs | 11.9 µs |                 1.76 |
| gather_1000x100                        |    47.8 µs | 54.6 µs |                 1.14 |
| scatter_add_1000x100                   |    54.0 µs | 59.1 µs |                 1.09 |
| masked_fill_1000x1000                  |     208 µs | 1.90 ms |                 9.11 |
| where_1000x1000                        |     225 µs | 1.92 ms |                 8.52 |
| sgd_add_784x128                        |    5.87 µs | 6.26 µs |                 1.07 |
| adam_lerp_784x128                      |    5.98 µs | 9.16 µs |                 1.53 |
| adam_addcmul_784x128                   |    6.50 µs | 7.27 µs |                 1.12 |
| adam_addcdiv_784x128                   |    10.2 µs | 11.0 µs |                 1.08 |
| cat_4x64x784                           |    10.4 µs | 15.3 µs |                 1.48 |
| cat_columns_4x1000x100                 |    28.5 µs | 30.9 µs |                 1.08 |
| tril_1000x1000                         |     125 µs |  275 µs |                 2.20 |
| sort_100                               |    1.79 µs | 3.23 µs |                 1.80 |
| sort_10000                             |    68.3 µs |  473 µs |                 6.93 |
| sort_1000000                           |    15.7 ms | 75.4 ms |                 4.80 |
| topk_10_of_10000                       |    12.4 µs | 17.5 µs |                 1.40 |
| rand_64x784                            |    66.2 µs |  123 µs |                 1.86 |
| randn_64x784                           |    72.5 µs |  115 µs |                 1.59 |
| randperm_60000                         |     165 µs |  296 µs |                 1.79 |
| arange_1000                            |    1.14 µs | 1.34 µs |                 1.17 |
| view                                   |     170 ns |  770 ns |                 4.54 |
| item                                   |     176 ns |  149 ns |                 0.85 |
| mm_1x1                                 |     700 ns |  944 ns |                 1.35 |
| mnist_linear_64x784x128                |    65.2 µs | 52.3 µs |                 0.80 |
| layer_norm_32x64x128                   |    53.4 µs | 62.0 µs |                 1.16 |
| layer_norm_backward_32x64x128          |    58.1 µs |  135 µs |                 2.33 |
| layer_norm_64x512x1024                 |    9.01 ms | 30.3 ms |                 3.36 |
| layer_norm_backward_64x512x1024        |    11.1 ms | 35.8 ms |                 3.23 |
| group_norm_32x64x32x32                 |     348 µs |  337 µs |                 0.97 |
| embedding_32x64x128                    |    17.3 µs | 15.4 µs |                 0.89 |
| embedding_backward_32x64x128           |    28.6 µs |  107 µs |                 3.73 |
| attention_32x4x64x32                   |     545 µs |  466 µs |                 0.85 |
| attention_backward_32x4x64x32          |     876 µs | 1.02 ms |                 1.17 |
| attention_causal_32x4x64x32            |     555 µs |  487 µs |                 0.88 |
| attention_backward_causal_32x4x64x32   |     810 µs | 1.04 ms |                 1.29 |
| attention_1x12x1024x64                 |    12.1 ms | 10.5 ms |                 0.87 |
| attention_backward_1x12x1024x64        |    29.4 ms | 25.2 ms |                 0.86 |
| attention_causal_1x12x1024x64          |    6.66 ms | 8.02 ms |                 1.20 |
| attention_backward_causal_1x12x1024x64 |    15.4 ms | 19.5 ms |                 1.27 |
<!-- end ops x86-64 -->

### Gradients

<!-- begin autograd x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.29, 1.81, 1.99.

| benchmark              | torch2rust | PyTorch | PyTorch / torch2rust |
| ---------------------- | ---------: | ------: | -------------------: |
| mul_1                  |     656 ns |  822 ns |                 1.25 |
| mul_recorded_1         |    1.51 µs | 1.60 µs |                 1.06 |
| mul_no_grad_1          |     659 ns | 1.76 µs |                 2.67 |
| mul_10000              |    1.66 µs | 1.82 µs |                 1.10 |
| mul_recorded_10000     |    2.56 µs | 2.72 µs |                 1.06 |
| mul_no_grad_10000      |    1.66 µs | 2.95 µs |                 1.78 |
| backward_of_mul_1      |    4.58 µs | 16.9 µs |                 3.70 |
| chain_of_100_forward   |     116 µs |  139 µs |                 1.20 |
| chain_of_100           |     242 µs |  418 µs |                 1.73 |
| mnist_forward          |    79.6 µs | 71.8 µs |                 0.90 |
| mnist_forward_backward |     132 µs |  183 µs |                 1.38 |
| mnist_accumulating     |     138 µs |  212 µs |                 1.53 |
| mnist_step             |     139 µs |  229 µs |                 1.64 |
<!-- end autograd x86-64 -->

### Optimizers and training steps

<!-- begin optim x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.28, 1.51, 1.78.

| benchmark                 | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------- | ---------: | ------: | -------------------: |
| step_sgd_mnist            |    6.80 µs | 20.1 µs |                 2.96 |
| step_sgd_100x64           |    32.9 µs | 94.8 µs |                 2.88 |
| step_sgd_momentum_mnist   |    17.2 µs | 29.1 µs |                 1.69 |
| step_sgd_momentum_100x64  |    43.7 µs |  243 µs |                 5.55 |
| step_adam_mnist           |    32.4 µs | 64.5 µs |                 1.99 |
| step_adam_100x64          |    93.9 µs |  423 µs |                 4.51 |
| step_adamw_mnist          |    32.4 µs | 63.6 µs |                 1.96 |
| step_adamw_100x64         |    94.5 µs |  421 µs |                 4.45 |
| zero_grad_100x64          |    12.2 µs | 26.2 µs |                 2.15 |
| zero_grad_to_zeros_100x64 |    55.2 µs | 58.3 µs |                 1.06 |
| train_sgd_mnist           |     137 µs |  295 µs |                 2.15 |
| train_adam_mnist          |     162 µs |  391 µs |                 2.42 |
<!-- end optim x86-64 -->

### Parallel regions

<!-- begin parallel x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.32, 1.51, 1.78.

| benchmark          | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------ | ---------: | ------: | -------------------: |
| empty_parallel_for |     432 ns | 1.24 µs |                 2.88 |
| call_overhead      |    3.76 ns |  179 ns |                47.61 |
<!-- end parallel x86-64 -->

### The MNIST example

<!-- begin mnist_mlp x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.58, 1.71, 1.93.

| benchmark            | torch2rust | PyTorch | PyTorch / torch2rust |
| -------------------- | ---------: | ------: | -------------------: |
| step                 |     152 µs |  290 µs |                 1.91 |
| epoch                |     163 ms |  542 ms |                 3.33 |
| epoch_fastest_loader |     173 ms |  379 ms |                 2.19 |
<!-- end mnist_mlp x86-64 -->

### Convolutions and the example that uses them

<!-- begin mnist_cnn x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.50, 1.72, 1.94.

| benchmark                      | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------------ | ---------: | ------: | -------------------: |
| step                           |    19.1 ms | 31.8 ms |                 1.66 |
| conv3x3_32_64_26x26            |    3.98 ms | 4.03 ms |                 1.01 |
| conv3x3_32_64_26x26_backward   |    8.67 ms | 8.22 ms |                 0.95 |
| conv1x1_64_64_26x26            |    1.38 ms | 8.06 ms |                 5.86 |
| conv1x1_64_64_26x26_backward   |    2.99 ms | 12.9 ms |                 4.32 |
| depthwise3x3_64_26x26          |    1.36 ms | 7.24 ms |                 5.31 |
| depthwise3x3_64_26x26_backward |    2.90 ms | 10.8 ms |                 3.72 |
| conv3x3_64_128_56x56           |    81.7 ms |  119 ms |                 1.46 |
| conv3x3_64_128_56x56_backward  |     178 ms |  234 ms |                 1.31 |
| max_pool2d                     |     626 µs | 5.46 ms |                 8.72 |
| max_pool2d_backward            |     307 µs |  580 µs |                 1.89 |
| avg_pool2d                     |    1.41 ms | 2.24 ms |                 1.59 |
| batch_norm                     |     577 µs | 1.61 ms |                 2.80 |
| batch_norm_backward            |     684 µs |  616 µs |                 0.90 |
<!-- end mnist_cnn x86-64 -->

### The GPT example

<!-- begin char_gpt x86-64 -->
Intel(R) Xeon(R) 6975P-C, Linux 7.0.0-1018-aws, 2 threads, Rust 1.99.1, PyTorch 2.12.1+cpu with AVX512, 2026-12-24. Median of 9 rounds. Load averages afterwards: 1.29, 1.77, 1.98.

| benchmark | torch2rust | PyTorch | PyTorch / torch2rust |
| --------- | ---------: | ------: | -------------------: |
| forward   |    9.53 ms | 8.03 ms |                 0.84 |
| step      |    28.4 ms | 28.0 ms |                 0.98 |
<!-- end char_gpt x86-64 -->

### From Python

<!-- begin python x86-64 -->
Not saved yet. `cargo xtask bench python --save` measures this table.
<!-- end python x86-64 -->

## Products on the GPU of a Mac

Both sides make the same calls on `mps`: `torch.mm` and `torch.bmm`, which allocate their results. A
call makes one product, or 16 if the name ends with `x16`, and then waits for the GPU. The wait takes
about 0.1 ms on both sides, as the row `wait` of the next table shows, and it decides the rows with one
small product.

<!-- begin gpu_matmul -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 4.78 5.49 5.97.

| benchmark                 | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------- | ---------: | ------: | -------------------: |
| f32_64_x16                |     152 µs |  679 µs |                 4.46 |
| f32_128_x16               |     152 µs |  336 µs |                 2.21 |
| f32_256_x16               |     260 µs |  385 µs |                 1.48 |
| f32_512                   |     148 µs |  182 µs |                 1.23 |
| f32_1024                  |     511 µs |  549 µs |                 1.07 |
| f32_2048                  |    3.32 ms | 3.32 ms |                 1.00 |
| f32_1000                  |     531 µs |  548 µs |                 1.03 |
| f32_2048_transposed       |    3.36 ms | 3.74 ms |                 1.11 |
| mnist_forward_1_x16       |     194 µs |  561 µs |                 2.88 |
| mnist_forward_2_x16       |     133 µs |  361 µs |                 2.71 |
| mnist_backward_2_x16      |     133 µs |  407 µs |                 3.05 |
| mnist_backward_hidden_x16 |     134 µs |  350 µs |                 2.60 |
| mnist_backward_1_x16      |     208 µs |  335 µs |                 1.61 |
| bmm_32x64_x16             |     217 µs |  323 µs |                 1.49 |
| bmm_256x16_x16            |     150 µs |  316 µs |                 2.11 |
| matrix_vector_x16         |    1.24 ms | 1.25 ms |                 1.01 |
| vector_matrix_x16         |    1.02 ms | 1.26 ms |                 1.24 |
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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 4.27 5.25 5.84.

| benchmark                                       | torch2rust | PyTorch | PyTorch / torch2rust |
| ----------------------------------------------- | ---------: | ------: | -------------------: |
| wait                                            |     113 µs |  109 µs |                 0.96 |
| add_1_x16                                       |     136 µs |  137 µs |                 1.00 |
| add_1000_x16                                    |     120 µs |  130 µs |                 1.08 |
| add_100000_x4                                   |     107 µs |  109 µs |                 1.02 |
| add_1000000_x4                                  |     206 µs |  207 µs |                 1.00 |
| add_10000000_x4                                 |    2.10 ms | 2.11 ms |                 1.00 |
| relu_1000000_x4                                 |     181 µs |  177 µs |                 0.98 |
| gelu_1000000_x4                                 |     217 µs |  260 µs |                 1.20 |
| sum_1000000_x4                                  |     147 µs |  214 µs |                 1.45 |
| sum_rows_1000x1000_x4                           |     145 µs |  189 µs |                 1.30 |
| softmax_64x10_x16                               |     157 µs |  376 µs |                 2.40 |
| softmax_1000x1000_x4                            |     238 µs |  333 µs |                 1.40 |
| cross_entropy_64x10_x16                         |     165 µs | 1.13 ms |                 6.88 |
| sgd_784x128_x16                                 |     113 µs |  155 µs |                 1.37 |
| transposed_copy_1000x1000_x4                    |     340 µs |  345 µs |                 1.02 |
| convert_1000000_x4                              |     223 µs |  262 µs |                 1.17 |
| from_cpu_1000000                                |    50.8 µs |  149 µs |                 2.93 |
| to_cpu_1000000                                  |    49.0 µs |  153 µs |                 3.13 |
| chain_of_20                                     |     117 µs |  141 µs |                 1.20 |
| expression_1000000_x4                           |     207 µs |  477 µs |                 2.30 |
| item                                            |    93.5 µs |  105 µs |                 1.13 |
| group_norm_32x64x32x32_x4                       |     412 µs | 4.27 ms |                10.36 |
| embedding_32x64x128_x16                         |     252 µs |  405 µs |                 1.61 |
| layer_norm_with_gradients_32x64x128_x16         |     602 µs | 1.91 ms |                 3.18 |
| layer_norm_32x64x128_x16                        |     291 µs |  292 µs |                 1.00 |
| layer_norm_64x512x1024                          |    1.34 ms | 1.45 ms |                 1.08 |
| attention_32x4x64x32_x16                        |     655 µs | 2.05 ms |                 3.14 |
| attention_causal_32x4x64x32_x16                 |     567 µs | 2.10 ms |                 3.71 |
| attention_with_gradients_causal_32x4x64x32_x16  |    2.18 ms | 5.41 ms |                 2.48 |
| attention_1x12x1024x64_x4                       |    4.36 ms | 9.38 ms |                 2.15 |
| attention_causal_1x12x1024x64_x4                |    2.51 ms | 9.53 ms |                 3.79 |
| attention_with_gradients_causal_1x12x1024x64_x4 |    13.4 ms | 22.6 ms |                 1.69 |
<!-- end gpu_ops -->

For operators on a million elements the memory is the limit, so both sides take the same time.
`layer_norm_32x64x128_x16` is equal as well: 0.1 ms of it is the wait, and the rest 12 µs for each call.

The rows with gradients of attention and layer norm run the operator, its backward pass and the engine.
For more than 8 places of the query, `mps` of PyTorch makes the matrix of all scores, so a causal mask
saves it nothing.

What made some operators faster than before:

- **Sums** over the rows or the columns of a matrix: a group of threads works on 32 of them at once, so that the
  threads of a plane always load neighbours in memory. The sum over 2048 rows of 512 numbers took 78 µs with a
  group for each column, and takes 14 now.
- **Attention:** a group computes 8 places of the result and goes through 32 or 64 of the others at a time. With
  32 for both, it needed up to four times the threadgroup memory, and few groups found room on a core. This made
  attention 1.3 to 1.8 times as fast. Of six pairs of sizes these were the best.
- **Layer norm and softmax** of rows with up to 256 elements: a group has 32 rows instead of one, and the threads
  keep their elements in registers.

The rows near 1 are equal to PyTorch: in seven runs at load averages from 6 to 32, `add_100000_x4` lay
between 0.91 and 1.02. It consists of 15 µs of work and a wait that is the same for both. With one addition
of 100,000 numbers, the command goes to the GPU after 6 µs, the GPU begins after 43 µs and is done after
49 µs, and the program notices that after 87 µs.

### Joined commands

Commands wait until 16 have come together or somebody waits for a result. Then elementwise commands become
one kernel where nobody can see the results between them any more, and so do the two parts of
`cross_entropy`. Products, convolutions and the gradient of `max_pool2d` can do one more step for each element
before they write it: `relu`, or the gradient of `relu` or `gelu`. Medians of 9 rounds at a load average of 7, with
joining turned off and on:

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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-25. Median of 9 rounds. Load averages afterwards: 3.20 4.61 5.53.

| benchmark                     | torch2rust | PyTorch | PyTorch / torch2rust |
| ----------------------------- | ---------: | ------: | -------------------: |
| step_sgd_mnist                |     112 µs |  152 µs |                 1.35 |
| step_sgd_100x64               |     136 µs |  215 µs |                 1.58 |
| step_sgd_momentum_mnist       |    94.7 µs |  151 µs |                 1.60 |
| step_sgd_momentum_100x64      |     158 µs |  228 µs |                 1.44 |
| step_adam_mnist               |     102 µs |  320 µs |                 3.15 |
| step_adam_100x64              |     212 µs |  495 µs |                 2.33 |
| step_adamw_mnist              |    97.4 µs |  346 µs |                 3.55 |
| step_adamw_100x64             |     218 µs |  512 µs |                 2.35 |
| zero_grad_100x64              |    2.24 µs | 17.3 µs |                 7.72 |
| zero_grad_to_zeros_100x64     |     179 µs |  282 µs |                 1.58 |
| train_sgd_mnist               |     136 µs |  531 µs |                 3.90 |
| train_adam_mnist              |     140 µs |  678 µs |                 4.83 |
| step_sgd_mnist_x16            |     151 µs |  420 µs |                 2.78 |
| step_sgd_100x64_x16           |    1.07 ms | 1.47 ms |                 1.37 |
| step_sgd_momentum_mnist_x16   |     168 µs |  860 µs |                 5.12 |
| step_sgd_momentum_100x64_x16  |    1.25 ms | 2.57 ms |                 2.07 |
| step_adam_mnist_x16           |     212 µs | 3.41 ms |                16.09 |
| step_adam_100x64_x16          |    1.89 ms | 6.67 ms |                 3.52 |
| step_adamw_mnist_x16          |     214 µs | 3.50 ms |                16.33 |
| step_adamw_100x64_x16         |    1.91 ms | 6.69 ms |                 3.50 |
| zero_grad_100x64_x16          |    35.5 µs |  277 µs |                 7.80 |
| zero_grad_to_zeros_100x64_x16 |    1.76 ms | 2.86 ms |                 1.62 |
| train_sgd_mnist_x16           |     725 µs | 5.77 ms |                 7.96 |
| train_adam_mnist_x16          |     790 µs | 6.92 ms |                 8.76 |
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
