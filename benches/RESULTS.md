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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 13.21 11.18 10.21.

| benchmark                              | torch2rust |  PyTorch | PyTorch / torch2rust |
| -------------------------------------- | ---------: | -------: | -------------------: |
| add_1                                  |     470 ns |   623 ns |                 1.32 |
| add_100                                |     470 ns |   596 ns |                 1.27 |
| add_10000                              |    1.12 µs |  1.37 µs |                 1.22 |
| add_1000000                            |    20.1 µs |  77.9 µs |                 3.87 |
| add__1                                 |     383 ns |   425 ns |                 1.11 |
| add__100                               |     388 ns |   432 ns |                 1.11 |
| add__10000                             |     889 ns |  1.08 µs |                 1.21 |
| add__1000000                           |    18.5 µs |  64.0 µs |                 3.46 |
| add_scalar_1                           |     728 ns |  1.49 µs |                 2.05 |
| add_scalar_100                         |     726 ns |  1.52 µs |                 2.10 |
| add_scalar_10000                       |    1.33 µs |  1.94 µs |                 1.46 |
| add_scalar_1000000                     |    18.3 µs |  72.7 µs |                 3.97 |
| mul_1                                  |     440 ns |   611 ns |                 1.39 |
| mul_100                                |     444 ns |   610 ns |                 1.38 |
| mul_10000                              |    1.08 µs |  1.26 µs |                 1.16 |
| mul_1000000                            |    20.2 µs |  70.9 µs |                 3.50 |
| mul_scalar__1                          |     579 ns |  1.18 µs |                 2.04 |
| mul_scalar__100                        |     585 ns |  1.20 µs |                 2.06 |
| mul_scalar__10000                      |    1.08 µs |  1.54 µs |                 1.43 |
| mul_scalar__1000000                    |    15.6 µs |  49.8 µs |                 3.20 |
| div_100                                |     456 ns |   606 ns |                 1.33 |
| div_10000                              |    1.09 µs |  1.35 µs |                 1.23 |
| div_1000000                            |    18.5 µs |  83.6 µs |                 4.51 |
| sqrt_100                               |     400 ns |   533 ns |                 1.33 |
| sqrt_10000                             |    1.32 µs |  34.3 µs |                25.90 |
| sqrt_1000000                           |    24.2 µs |  88.6 µs |                 3.66 |
| lt_100                                 |     475 ns |   553 ns |                 1.16 |
| lt_10000                               |     960 ns |  3.41 µs |                 3.55 |
| lt_1000000                             |    16.0 µs |   108 µs |                 6.75 |
| relu_1                                 |     425 ns |   531 ns |                 1.25 |
| relu_100                               |     424 ns |   566 ns |                 1.33 |
| relu_10000                             |     970 ns |  1.04 µs |                 1.07 |
| relu_1000000                           |    17.8 µs |  66.3 µs |                 3.73 |
| exp_1                                  |     391 ns |   532 ns |                 1.36 |
| exp_100                                |     432 ns |   595 ns |                 1.38 |
| exp_10000                              |    2.22 µs |  34.9 µs |                15.74 |
| exp_1000000                            |    59.5 µs |   246 µs |                 4.14 |
| log_100                                |     455 ns |   661 ns |                 1.45 |
| log_10000                              |    3.00 µs |  39.2 µs |                13.07 |
| log_1000000                            |     107 µs |   386 µs |                 3.62 |
| tanh_100                               |     446 ns |   796 ns |                 1.79 |
| tanh_10000                             |    2.90 µs |  33.9 µs |                11.70 |
| tanh_1000000                           |    93.0 µs |   582 µs |                 6.26 |
| sigmoid_100                            |     435 ns |   608 ns |                 1.40 |
| sigmoid_10000                          |    2.50 µs |  8.60 µs |                 3.45 |
| sigmoid_1000000                        |    64.5 µs |   248 µs |                 3.85 |
| gelu_100                               |     469 ns |   656 ns |                 1.40 |
| gelu_10000                             |    3.29 µs | 10.00 µs |                 3.04 |
| gelu_1000000                           |     133 µs |   271 µs |                 2.04 |
| gelu_tanh_100                          |     474 ns |   865 ns |                 1.83 |
| gelu_tanh_10000                        |    3.24 µs |  29.1 µs |                 9.01 |
| gelu_tanh_1000000                      |     176 µs |   711 µs |                 4.05 |
| silu_100                               |     428 ns |   700 ns |                 1.64 |
| silu_10000                             |    2.44 µs |  8.91 µs |                 3.66 |
| silu_1000000                           |    78.8 µs |   264 µs |                 3.35 |
| sin_100                                |     452 ns |   647 ns |                 1.43 |
| sin_10000                              |    3.15 µs |  39.2 µs |                12.42 |
| sin_1000000                            |     136 µs |   305 µs |                 2.24 |
| pow_2_100                              |     416 ns |   757 ns |                 1.82 |
| pow_2_10000                            |     893 ns |  1.26 µs |                 1.41 |
| pow_2_1000000                          |    19.5 µs |  71.6 µs |                 3.67 |
| pow_1.7_100                            |     788 ns |  1.34 µs |                 1.70 |
| pow_1.7_10000                          |    7.52 µs |  55.5 µs |                 7.37 |
| pow_1.7_1000000                        |     548 µs |  1.29 ms |                 2.35 |
| add_row                                |    17.3 µs |  81.5 µs |                 4.72 |
| add_column                             |    19.9 µs |  72.3 µs |                 3.63 |
| add_bias_64x10                         |     736 ns |   877 ns |                 1.19 |
| add_transposed                         |    77.1 µs |   220 µs |                 2.85 |
| sum_64x10                              |     652 ns |   862 ns |                 1.32 |
| sum_rows_64x10                         |     963 ns |  1.13 µs |                 1.17 |
| sum_columns_64x10                      |     789 ns |  1.03 µs |                 1.30 |
| mean_64x10                             |     645 ns |  1.79 µs |                 2.77 |
| max_64x10                              |     245 ns |   609 ns |                 2.48 |
| max_rows_64x10                         |     961 ns |  36.5 µs |                37.94 |
| argmax_rows_64x10                      |    1.12 µs |  1.33 µs |                 1.19 |
| argmax_columns_64x10                   |     979 ns |  2.13 µs |                 2.17 |
| softmax_64x10                          |    1.26 µs |  35.8 µs |                28.35 |
| log_softmax_64x10                      |    1.78 µs |  36.0 µs |                20.26 |
| sum_1000x1000                          |    10.8 µs |  53.9 µs |                 4.99 |
| sum_rows_1000x1000                     |    12.2 µs |  52.7 µs |                 4.33 |
| sum_columns_1000x1000                  |    28.4 µs |  55.6 µs |                 1.96 |
| mean_1000x1000                         |    9.93 µs |  49.1 µs |                 4.94 |
| max_1000x1000                          |    8.33 µs |  71.1 µs |                 8.53 |
| max_rows_1000x1000                     |    85.8 µs |   132 µs |                 1.54 |
| argmax_rows_1000x1000                  |    91.3 µs |   177 µs |                 1.94 |
| argmax_columns_1000x1000               |    62.1 µs |   476 µs |                 7.66 |
| softmax_1000x1000                      |    86.7 µs |   316 µs |                 3.64 |
| log_softmax_1000x1000                  |    87.3 µs |   282 µs |                 3.23 |
| softmax_columns_1000x1000              |     154 µs |   405 µs |                 2.64 |
| var_1000x1000                          |     250 µs |   328 µs |                 1.31 |
| norm_1000x1000                         |    9.62 µs |   185 µs |                19.19 |
| cumsum_1000x1000                       |    56.7 µs |   194 µs |                 3.42 |
| nll_loss_64x10                         |     545 ns |   969 ns |                 1.78 |
| cross_entropy_64x10                    |    2.38 µs |  41.0 µs |                17.22 |
| mse_loss_64x10                         |    1.40 µs |  3.59 µs |                 2.56 |
| clone_100                              |     417 ns |   605 ns |                 1.45 |
| copy__100                              |     290 ns |   408 ns |                 1.41 |
| zeros_100                              |     354 ns |   506 ns |                 1.43 |
| fill__100                              |     236 ns |   435 ns |                 1.84 |
| clone_1000000                          |    18.9 µs |  63.6 µs |                 3.36 |
| copy__1000000                          |    18.5 µs |  46.3 µs |                 2.51 |
| zeros_1000000                          |    17.9 µs |  62.4 µs |                 3.49 |
| fill__1000000                          |    17.1 µs |  46.8 µs |                 2.73 |
| copy_transposed_1000x1000              |    41.4 µs |   347 µs |                 8.40 |
| copy_transposed_64x784                 |    2.69 µs |  18.1 µs |                 6.74 |
| uint8_to_float_64x784                  |    2.00 µs |  34.9 µs |                17.44 |
| float_to_double_1000x1000              |    35.7 µs |   275 µs |                 7.71 |
| index_select_rows                      |    2.66 µs |  35.7 µs |                13.41 |
| index_select_columns                   |    20.4 µs |  30.8 µs |                 1.51 |
| index_rows                             |    16.2 µs |  40.9 µs |                 2.52 |
| gather_1000x100                        |    16.7 µs |  40.3 µs |                 2.40 |
| scatter_add_1000x100                   |    24.1 µs |  43.6 µs |                 1.81 |
| masked_fill_1000x1000                  |    58.4 µs |   497 µs |                 8.51 |
| where_1000x1000                        |    29.3 µs |   123 µs |                 4.18 |
| sgd_add_784x128                        |    7.50 µs |  41.0 µs |                 5.47 |
| adam_lerp_784x128                      |    7.57 µs |  38.2 µs |                 5.04 |
| adam_addcmul_784x128                   |    8.24 µs |  35.6 µs |                 4.32 |
| adam_addcdiv_784x128                   |    5.95 µs |  35.6 µs |                 5.98 |
| cat_4x64x784                           |    5.79 µs |   140 µs |                24.11 |
| cat_columns_4x1000x100                 |    10.6 µs |   161 µs |                15.22 |
| tril_1000x1000                         |    15.1 µs |  72.3 µs |                 4.79 |
| sort_100                               |    1.26 µs |  2.47 µs |                 1.95 |
| sort_10000                             |    69.8 µs |   255 µs |                 3.65 |
| sort_1000000                           |    7.93 ms |  63.6 ms |                 8.02 |
| topk_10_of_10000                       |    7.39 µs |  13.1 µs |                 1.78 |
| rand_64x784                            |    36.7 µs |  64.6 µs |                 1.76 |
| randn_64x784                           |    96.1 µs |   346 µs |                 3.60 |
| randperm_60000                         |    92.3 µs |   144 µs |                 1.56 |
| arange_1000                            |     654 ns |   941 ns |                 1.44 |
| view                                   |    65.5 ns |   501 ns |                 7.65 |
| item                                   |    80.3 ns |   106 ns |                 1.31 |
| mm_1x1                                 |     371 ns |   581 ns |                 1.57 |
| mnist_linear_64x784x128                |    13.7 µs |  16.1 µs |                 1.17 |
| layer_norm_32x64x128                   |    19.8 µs |  58.9 µs |                 2.97 |
| layer_norm_backward_32x64x128          |    36.4 µs |   105 µs |                 2.87 |
| layer_norm_64x512x1024                 |    1.68 ms |  5.44 ms |                 3.24 |
| layer_norm_backward_64x512x1024        |    2.77 ms |  7.45 ms |                 2.69 |
| group_norm_32x64x32x32                 |    79.6 µs |   330 µs |                 4.15 |
| embedding_32x64x128                    |    7.26 µs |  41.2 µs |                 5.67 |
| embedding_backward_32x64x128           |    55.8 µs |  56.2 µs |                 1.01 |
| attention_32x4x64x32                   |     132 µs |   236 µs |                 1.79 |
| attention_backward_32x4x64x32          |     203 µs |   641 µs |                 3.15 |
| attention_causal_32x4x64x32            |     130 µs |   313 µs |                 2.41 |
| attention_backward_causal_32x4x64x32   |     211 µs |   679 µs |                 3.22 |
| attention_1x12x1024x64                 |    2.63 ms |  2.97 ms |                 1.13 |
| attention_backward_1x12x1024x64        |    5.28 ms |  8.12 ms |                 1.54 |
| attention_causal_1x12x1024x64          |    1.53 ms |  3.05 ms |                 1.99 |
| attention_backward_causal_1x12x1024x64 |    2.92 ms |  6.52 ms |                 2.24 |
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
  table, so one thread does it. On our side the threads divide the columns, and each goes through all
  2048 rows, which costs about what it saves.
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

## The GPT example

The training of `examples/rust/char_gpt` next to that of `examples/python/char_gpt.py`, with the functions
of the two programs: 2 layers with 128 numbers for each character, 4 heads, texts of 64 characters in
batches of 32, AdamW. The rows that begin with `mps` run on the GPU, 8 times before each wait for it.

- `forward` computes the loss without gradients.
- `step` is a call of `train_step` for a batch that is there already. PyTorch uses the fastest of its three
  implementations of AdamW.

<!-- begin char_gpt -->
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 15.33 10.39 9.76.

| benchmark      | torch2rust | PyTorch | PyTorch / torch2rust |
| -------------- | ---------: | ------: | -------------------: |
| forward        |    2.18 ms | 7.54 ms |                 3.45 |
| step           |    6.64 ms | 24.1 ms |                 3.63 |
| mps_forward_x8 |    6.51 ms | 10.7 ms |                 1.65 |
| mps_step_x8    |    21.5 ms | 34.4 ms |                 1.60 |
<!-- end char_gpt -->

The parts of a step, each measured by itself with its gradients, as the fastest tenth of 210 calls at load
averages from 7 to 11. A step has two layers. The three projections of attention are one product with 384
columns, and their outputs are not copied. Attention on the CPU stands for its two operators alone.

| part, with gradients                |     CPU |     mps |
| ----------------------------------- | ------: | ------: |
| the four linear layers of a layer   | 1030 µs |  680 µs |
| attention of a layer                |  250 µs |  280 µs |
| GELU of a layer                     |  450 µs |   66 µs |
| the two normalizations of a layer   |   64 µs |  107 µs |
| cross entropy                       |   41 µs |  120 µs |
| both tables of numbers              |   74 µs |   46 µs |
| AdamW for the parameters of a layer |   40 µs |   22 µs |

- **The products of the linear layers** are the largest part on both devices. Their 2.4 billion operations
  per layer would take 460 µs at the speed that the GPU reaches for large products.
- **Attention on the GPU** multiplies at 1,000 to 1,500 GFLOPS, where large products reach 5,200. Between two
  products, the scores of a tile go through threadgroup memory, where each thread computes the exponentials
  of a row one by one. Its backward pass needs 7 products for the 2 of the forward pass, and takes 4 times
  as long.
- **GELU on the CPU** is an exponential and two polynomials for each of a million numbers, about 25 cycles
  for 4 of them.

What was tried after our side was faster than PyTorch:

- On the GPU, less threadgroup memory for each group, so that more of them fit on a core: a sixth faster for
  a causal text of 1024 places, and nothing for 64. The gradients of the key and the value in kernels of their
  own for heads with more than 32 elements: 2 to 5 % for long texts. The mean of the gradients in a row
  only once: 7 % for long texts with gradients. With 64 places, each changed attention by less than 3 %, which
  is less than 1 % of a step.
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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 6.72 8.13 11.43.

| benchmark                             | torch2rust | PyTorch | PyTorch / torch2rust |
| ------------------------------------- | ---------: | ------: | -------------------: |
| step                                  |    3.97 ms | 28.8 ms |                 7.25 |
| conv3x3_32_64_26x26                   |     663 µs | 6.75 ms |                10.18 |
| conv3x3_32_64_26x26_backward          |    1.82 ms | 12.2 ms |                 6.68 |
| conv1x1_64_64_26x26                   |     257 µs | 12.3 ms |                47.99 |
| conv1x1_64_64_26x26_backward          |     566 µs | 6.98 ms |                12.33 |
| depthwise3x3_64_26x26                 |     582 µs |  694 µs |                 1.19 |
| depthwise3x3_64_26x26_backward        |    1.43 ms |  153 ms |               107.14 |
| conv3x3_64_128_56x56                  |    19.1 ms | 46.5 ms |                 2.44 |
| conv3x3_64_128_56x56_backward         |    37.6 ms |  101 ms |                 2.69 |
| max_pool2d                            |     524 µs |  832 µs |                 1.59 |
| max_pool2d_backward                   |    58.1 µs |  355 µs |                 6.11 |
| avg_pool2d                            |     245 µs |  350 µs |                 1.43 |
| batch_norm                            |     166 µs |  867 µs |                 5.22 |
| batch_norm_backward                   |     163 µs |  497 µs |                 3.05 |
| step_mps_x4                           |    8.52 ms | 8.76 ms |                 1.03 |
| conv3x3_32_64_26x26_mps_x4            |    1.34 ms | 1.06 ms |                 0.79 |
| conv3x3_32_64_26x26_backward_mps_x4   |    3.77 ms | 2.61 ms |                 0.69 |
| conv1x1_64_64_26x26_mps_x4            |     539 µs |  637 µs |                 1.18 |
| conv1x1_64_64_26x26_backward_mps_x4   |    1.14 ms | 1.32 ms |                 1.16 |
| depthwise3x3_64_26x26_mps_x4          |     920 µs |  560 µs |                 0.61 |
| depthwise3x3_64_26x26_backward_mps_x4 |    2.09 ms | 3.07 ms |                 1.47 |
| conv3x3_64_128_56x56_mps_x4           |    25.3 ms | 17.5 ms |                 0.69 |
| conv3x3_64_128_56x56_backward_mps_x4  |    64.8 ms | 43.9 ms |                 0.68 |
| max_pool2d_mps_x4                     |     366 µs |  346 µs |                 0.94 |
| max_pool2d_backward_mps_x4            |     488 µs | 1.51 ms |                 3.10 |
| avg_pool2d_mps_x4                     |     275 µs |  513 µs |                 1.86 |
| batch_norm_mps_x4                     |     639 µs |  701 µs |                 1.10 |
| batch_norm_backward_mps_x4            |     664 µs | 1.00 ms |                 1.51 |
<!-- end mnist_cnn -->

**On the CPU,** a convolution is a product of matrices for the matrix unit. Patches of the image go straight into
the panels that the unit reads, for a part of the image that fits into the cache. PyTorch computes the forward
pass of batches from 16 images on with NNPACK, and has no fast way for the gradients of depthwise convolutions.

What was tried after our side was faster:

- Parts of 32K, 64K, 256K and 512K elements for the patches instead of 128K. None was faster for the step.
- 8 or 32 parts for the gradient of the weight instead of 16. The difference was within the noise.
- A `max_pool2d` that compares a whole row of the output with one element of the kernel at a time, as vector
  instructions would like it. It took 1.5 ms instead of 0.2 ms for these images, whose rows are short.

The method of Winograd is not used. It would need fewer multiplications, but its results are less exact: NNPACK
uses it, and its gradients are up to 160 times as far from the exact ones as our tolerance allows.

**On the GPU,** a group of 32 threads multiplies blocks of 8 channels and 8 neighbouring positions, up to 4x4 at a
time. Where an image has a padding, another kernel writes it with zeros around it first.

- **Kernels of 3x3** are where PyTorch is faster. Its library for `mps` does something special for them. With 64
  images of 64x58x58 and 128 channels after, it computes 3.5 TMAC/s for a kernel of 3x3, but 2.5 to 2.6 for 4x4, 5x5,
  7x7, for 3x3 with a dilation, and for `torch.mm`. Ours computes 2.5. The GPU could do 3.25 (see below), so the
  library must need fewer multiplications. A method like that of Winograd adds blocks to each other, and CubeCL
  0.11.4 has no additions of blocks for Metal. As products with matrices of ones, the additions would cost about
  as much as they save. That is an estimate from the times of loads and products, and was not measured.
- **Loads** of blocks from memory take a sixth of the time of a large convolution, and the products the rest.
- **The gradient of the bias** costs little, because the kernel for the weight adds it up as well.
- **Depthwise convolutions** compute single elements. With a program for each small kernel, all loads of an element
  start at once, which made them twice as fast.

The step was 2.7 ms at first. Images with their padding instead of blocks that threads collect at the borders made
it 2.25 ms, and the gradient of the bias along with that of the weight 2.16 ms. After that:

- Tiles of 2x4, 4x2, 4x3, 4x5, 4x6, 5x4, 6x4, 8x1, 8x2 and 8x4 blocks. None was faster than 4x4.
- 256, 512, 1024 and 2048 groups for the gradient of the weight. 512 made the step 2 % faster than 1024.
- Weights in an order in which no block has to be transposed when it is loaded: 2 % faster.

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
Apple M4 Pro, macOS 15.7.9, 8 threads, Rust 1.99.1, PyTorch 2.12.1, 2026-12-24. Median of 9 rounds. Load averages afterwards: 12.60 15.70 16.13.

| benchmark                                       | torch2rust | PyTorch | PyTorch / torch2rust |
| ----------------------------------------------- | ---------: | ------: | -------------------: |
| wait                                            |    96.6 µs | 91.0 µs |                 0.94 |
| add_1_x16                                       |     127 µs |  136 µs |                 1.07 |
| add_1000_x16                                    |     126 µs |  130 µs |                 1.03 |
| add_100000_x4                                   |     107 µs |  118 µs |                 1.10 |
| add_1000000_x4                                  |     212 µs |  247 µs |                 1.17 |
| add_10000000_x4                                 |    2.30 ms | 2.24 ms |                 0.97 |
| relu_1000000_x4                                 |     184 µs |  167 µs |                 0.91 |
| gelu_1000000_x4                                 |     211 µs |  255 µs |                 1.21 |
| sum_1000000_x4                                  |     151 µs |  214 µs |                 1.42 |
| sum_rows_1000x1000_x4                           |     199 µs |  202 µs |                 1.01 |
| softmax_64x10_x16                               |     162 µs |  398 µs |                 2.45 |
| softmax_1000x1000_x4                            |     250 µs |  343 µs |                 1.37 |
| cross_entropy_64x10_x16                         |     175 µs | 1.32 ms |                 7.50 |
| sgd_784x128_x16                                 |     108 µs |  158 µs |                 1.47 |
| transposed_copy_1000x1000_x4                    |     345 µs |  345 µs |                 1.00 |
| convert_1000000_x4                              |     224 µs |  278 µs |                 1.24 |
| from_cpu_1000000                                |    53.9 µs |  151 µs |                 2.81 |
| to_cpu_1000000                                  |    55.5 µs |  160 µs |                 2.88 |
| chain_of_20                                     |     132 µs |  140 µs |                 1.06 |
| expression_1000000_x4                           |     207 µs |  476 µs |                 2.30 |
| item                                            |    86.0 µs |  106 µs |                 1.24 |
| group_norm_32x64x32x32_x4                       |     404 µs | 4.47 ms |                11.08 |
| embedding_32x64x128_x16                         |     277 µs |  444 µs |                 1.61 |
| layer_norm_with_gradients_32x64x128_x16         |     894 µs | 2.31 ms |                 2.58 |
| layer_norm_32x64x128_x16                        |     293 µs |  293 µs |                 1.00 |
| layer_norm_64x512x1024                          |    1.40 ms | 1.50 ms |                 1.08 |
| attention_32x4x64x32_x16                        |     857 µs | 2.04 ms |                 2.38 |
| attention_causal_32x4x64x32_x16                 |     838 µs | 2.06 ms |                 2.46 |
| attention_with_gradients_causal_32x4x64x32_x16  |    3.89 ms | 6.34 ms |                 1.63 |
| attention_1x12x1024x64_x4                       |    7.10 ms | 9.93 ms |                 1.40 |
| attention_causal_1x12x1024x64_x4                |    4.35 ms | 10.1 ms |                 2.32 |
| attention_with_gradients_causal_1x12x1024x64_x4 |    22.5 ms | 23.7 ms |                 1.05 |
<!-- end gpu_ops -->

For operators on a million elements the memory is the limit, so both sides take the same time.

The rows with gradients of attention and layer norm run the operator, its backward pass and the engine.
For more than 8 places of the query, `mps` of PyTorch makes the matrix of all scores, so a causal mask
saves it nothing. For a text of 1024 places with gradients both sides are equal. The section about the GPT
example says what limits our side.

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
