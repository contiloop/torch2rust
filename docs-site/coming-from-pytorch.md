# Coming from PyTorch

torch2rust follows PyTorch 2.12.1. This page lists where it does not.

## What is the same

- Names, arguments, defaults and the shapes, types and strides of results
- Errors: the kind and the message
- Which results share memory with their input, and what an in-place change does to a gradient
- The names in a `state_dict`, and the files of `torch.save` and safetensors
- Random numbers on the CPU: `torch.manual_seed(0)` gives the same first weights and the same order of batches
- What `print(tensor)` and `print(model)` show

Results are not equal bit by bit. For `float32`, the tests allow 1e-5 on the CPU and 1e-4 on a GPU, times the size of the
result if that is above 1.

## Division and remainder

Python's `//` rounds down. A nonzero `%` result has the divisor's sign, while `fmod` follows the dividend.
In Rust use `a.floor_divide(&b)` and `&a % &b`. On the CPU an integer divisor of zero raises
`RuntimeError` for these operations. As in PyTorch, use `div(..., rounding_mode="floor")` when a backward
pass needs a zero gradient for the quotient.

`torch.special` includes error functions, gamma functions, Bessel functions and orthogonal polynomials.
On MPS, `airy_ai` runs on the GPU even when PyTorch lacks a Metal kernel. The comparison uses PyTorch on the CPU.

## Sorting and distinct values

Use `torch.sort(x, stable=True)` or `torch.argsort(x, stable=True)` to keep equal elements in input order.
For `torch.topk`, tied elements can have different indices on different devices.

`torch.unique(x, dim=0)` compares whole rows. Use `torch.unique_consecutive(x, dim=0)` to combine only
adjacent equal rows. Both functions also live in `torch.functional` and return the inverse indices and
counts only when requested. PyTorch 2.12.1 has no backward formula for either function.

## Complex tensors

A conjugated matrix shares its storage with the original. For example, assigning to `x.conj().imag` changes
the imaginary part of `x` with the opposite sign. Call `resolve_conj()` or `resolve_neg()` when you need a
copy with the transformation applied. NumPy can share `complex64` and `complex128` arrays. It has no `complex32`.

A real loss can backpropagate through complex operations. For a complex result, supply a gradient of the same
shape, for example `z.backward(torch.ones_like(z))`. Adam and AdamW keep separate moments for the real and
imaginary components. As in PyTorch, many CPU operators reject `complex32`, including matrix multiplication.
MPS supports matrix multiplication with `complex32` and `complex64`. CUDA remains off by default and
complex arithmetic on NVIDIA hardware has not been verified.

## What is missing

A missing name is a `NotImplementedError` that says so. Python turns it into an `ImportError` in
`from torch2rust.nn import LSTM`. The parts that programs use most:

- **Whole areas:** `torch.compile`, `torch.jit`, `torch.func`, `torch.fft`, `torch.distributions`, `torch.distributed`,
  `torch.profiler`, `torch.amp` and `torch.autograd.Function`
- **Numbers:** quantized and sparse tensors
- **Operators:** most of `torch.linalg`. The package already has `vector_norm`.
- **Layers:** recurrent ones, transposed convolutions, convolutions over three dimensions, pooling over one or three
  (`MaxPool1d`, `AvgPool3d`), `AdaptiveMaxPool2d`, `BatchNorm3d`, `InstanceNorm2d`, the transformer decoder,
  `EmbeddingBag`, and activations such as `ELU`, `Mish` and `Softplus`
- **Losses:** `BCELoss`, `SmoothL1Loss`, `HuberLoss`, `KLDivLoss` and others. `BCEWithLogitsLoss` is there.
- **Functions of `nn.functional`:** `interpolate`, `normalize` and the losses for which there is no layer
- **Training:** every optimizer but `SGD`, `Adam` and `AdamW`, `optim.lr_scheduler`, and sparse gradients of embeddings

Packages that import PyTorch, such as torchvision, still use PyTorch. Their tensors come over through NumPy:
`torch2rust.from_numpy(tensor.numpy())`. You can also use `torch2rust.from_dlpack(tensor.detach())` or
`torch.from_dlpack(rust_tensor.detach())` on the CPU. Both packages see writes to the shared memory.
Pass `copy=True` to get independent memory. Use a capsule from `to_dlpack` only once, and only from a trusted
producer. GPU exchange is unavailable because the two runtimes cannot coordinate the lifetime and ordering
of work on the same buffer. Passing tensors directly between ordinary operators raises `TypeError`.

In Rust, the `DataLoader` has no `IterableDataset`, `timeout`, `worker_init_fn`, `prefetch_factor` or
`persistent_workers`. The Python package has them.

## What differs on purpose

- `frombuffer` pins a writable, contiguous Python buffer until the last tensor view is gone. The address
  must be aligned for the requested type. A read-only buffer is copied with a warning because the tensor
  API allows writes. `asarray(..., copy=False)` rejects a read-only buffer when sharing would be unsafe.

**Nothing moves to the CPU without telling you.** An operator that `mps` lacks is an error. PyTorch can compute it on
the CPU instead, if `PYTORCH_ENABLE_MPS_FALLBACK=1` is set.

**CPU number types.** CPU kernels compute with `float16` and `bfloat16`. Support for `uint16`, `uint32` and
`uint64` depends on the operator, as in PyTorch. These additions do not extend the kernels on `mps`.
NumPy shares the memory of the supported real types except `bfloat16`, which it lacks.

**Files cannot run code.** There is no `weights_only=False`, and files from before PyTorch 1.6 are refused.
[Saving and loading](saving-and-loading.md) says why.

**Workers of a `DataLoader`** are processes in Python, as in PyTorch, and threads in Rust.

**An optimizer has one implementation**, which updates a parameter in one pass. It accepts `foreach` and `fused` and
computes the same with either. The learning rate is a number, not a tensor.

**A list that a file contains in several places** becomes several lists in `torch.load`. Tensors stay one.

**Random numbers on a GPU** have the distributions of PyTorch but other values.

**An index that is out of range on a GPU** is reported when the program next waits for the GPU. An index into a tensor
without elements is not looked at there.

**`scaled_dot_product_attention` on a GPU** takes either `attn_mask` or `is_causal=True`. Both together are an error, and
in PyTorch they end the process on `mps`.

## Where PyTorch contradicts itself

The following two cases concern the development version of the CPU linear algebra operators.

- A 2 by 2 matrix of ones has an exact second Cholesky pivot of zero. On x86 Linux, the MKL build of
  PyTorch 2.12.1 can return a small positive pivot. Its LU decomposition still reports a singular matrix.
  torch2rust reports the zero pivot. The test keeps the measured Cholesky result and checks reconstruction
  as well as the independent LU result.
- On a 70 by 70 matrix of ones in float64, PyTorch 2.12.1 on x86 Linux can report convergence error 33
  in `linalg.eig`. Its symmetric solver `linalg.eigvalsh` succeeds. The vector of ones has eigenvalue 70
  and every vector orthogonal to it has eigenvalue zero. The comparison checks that spectrum on the same input.

- For an integer input of 1, the vectorized CPU `atan` in PyTorch can return the float32 below π/4.
  torch2rust returns the nearest float32, which is just above π/4. The C test also checks the value
  after copying it to a float64 output.

- On MPS, PyTorch 2.12.1 returns π for complex `acos(1)` and a value whose sine is 2 for complex
  `asin(-2)`. torch2rust follows the principal branch used on the CPU. The inverse identities are
  checked in `python/tests/test_pointwise_division.py`. For complex `sinc(0)`, torch2rust uses the
  limit of one, as on the CPU. PyTorch on MPS returns zero.

- For the mean of `binary_cross_entropy_with_logits`, the gradient of PyTorch divides by the size of `input`
  or `target` and not by the number of elements in the mean. That is too large by a factor of 24 if an input
  of shape `[1, 1]` meets a target of shape `[2, 3, 4]` and gradients of gradients are recorded. torch2rust
  divides by the number of elements, which agrees with finite differences and with PyTorch for expanded inputs.

- For `as_strided_scatter`, PyTorch 2.12.1 sends the base gradient to the overwritten elements.
  torch2rust sends it to the elements that survived. Replacing positions 1 and 3 of a six-element vector
  makes its sum independent of the original values at 1 and 3. The test changes one element at a time
  and measures the exact change in the sum.

- PyTorch 2.12.1 on CPU can write past the end of `_logcumsumexp.out` when the output has a narrower element type than the input. torch2rust rejects a mismatched type before resizing or writing the output.
- PyTorch 2.12.1 pickles a `complex32` tensor but unpickling fails because `UntypedStorage` has no `dtype`.
  torch2rust preserves the values across a Python pickle round trip. This does not extend the names allowed in `.pt` files.

In these cases PyTorch gives a wrong result, or two of its own paths disagree. torch2rust computes what the documentation
of the operator or the other path says:

- **Attention with a misaligned value tensor on CUDA.** PyTorch 2.12.1 reports a misaligned
  address for some float32 views that begin seven elements into storage. An aligned clone
  with the same values works. torch2rust accepts both layouts.
- **Unreduced spatial NLL loss on CUDA.** PyTorch 2.12.1 leaves the additional scalar
  `total_weight` unwritten in `nll_loss2d_forward`. torch2rust returns zero, like the CPU
  and the equivalent CUDA `nll_loss_forward` on flattened pixels.
- **Complex scatter multiplication on MPS.** PyTorch 2.12.1 multiplies the components separately.
  For instance, `(1+2j) * (2-2j)` gives `2-4j` there. We follow the CPU complex product `6+2j`.
- **`bincount` with `bfloat16` weights on MPS.** PyTorch 2.12.1 cuts the weights to whole numbers there, so
  that 0.5 counts as 0. Its CPU and CUDA keep the fractions. We add them in `float32` on MPS.
- **Negative views on MPS.** PyTorch 2.12.1 can lose the negative bit when copying a view on MPS.
  For example, cloning a negative view of `1+2j` returns `1+2j`. We preserve its logical value `-1-2j`.
- **Complex sign with infinities.** On x86 the vector loop divides each component by the magnitude.
  The scalar loop uses complex division, where multiplying infinity by zero produces an extra NaN.
  As in PyTorch, a vector block and its scalar remainder can differ for the same input.
- **Normalization and pooling on experimental CUDA.** PyTorch 2.12.1 computes the internal channel sums of
  `native_group_norm_backward` in storage order even for channels-last inputs. Its channels-last
  `avg_pool2d_backward` selects windows without adding padding, and `adaptive_avg_pool2d.out` writes
  consecutive elements into a strided three-dimensional output. We follow the contiguous CUDA result
  for the same logical elements. Some empty group and batch normalization calls fail in PyTorch with
  `CUDA error: invalid configuration argument`. We keep the empty-input behavior and report those
  comparisons as skipped. CUDA remains off by default.
- **Half-precision gradients of `tanh`.** PyTorch 2.12.1 on CUDA rounds the square of the saved
  output before subtracting it from one. This can lose precision near either end of the range.
  torch2rust computes the derivative in float32 and rounds the result. For the input −2, the exact
  fraction check in `python/tests/test_gradient_precision.py` shows why the last bits can differ.
  CUDA remains experimental and off by default.
- **SiLU gradients in bfloat16.** With `create_graph=True` PyTorch rounds each intermediate tensor
  in the derivative. With the graph off it rounds the final result. Here each mode follows its own path.
- **Pickling unsigned tensors.** PyTorch 2.12.1 can save uint16, uint32 and uint64 with `torch.save`,
  but Python's `pickle.loads` looks for a dtype on untyped storage. Here both round trips preserve the dtype.
- **Fused SGD on the CPU in float16 and bfloat16.** PyTorch 2.12.1 leaves full vectors of parameters
  unchanged and can read past the momentum buffer. Here every element gets the update specified by SGD.
- **Negative numbers to `uint8` and `uint16`.** On some processors, PyTorch converts -1.0 to 255 or 65535
  in a short tensor and to 0 in a long one. Here both conversions follow the scalar path and keep the low
  bits of the truncated integer. Only the CPU supports `uint16` here.

  ```python
  import torch2rust as torch

  print(torch.full((40,), -1.0).to(torch.uint8)[0].item())  # 255
  ```

- **`scaled_dot_product_attention` with `is_causal=True` and a `scale` of 0 or below.** One path of PyTorch multiplies the
  minus infinity of the mask by the scale and returns NaN.
- **Normalizing with a bias but without a weight**, which no layer does. PyTorch fails in the gradient of `group_norm`, and
  in some gradients of `batch_norm` and `layer_norm`.
- **`clamp` with two tensors as limits**, if the upper one has a larger shape than the input and the lower one. PyTorch
  fails in the gradient.
- **`out` tensors.** PyTorch fails for `matmul` with an `out` that cannot be viewed as a matrix. Its internal
  `native_batch_norm` returns a wrong mean there if the elements of the input are not neighbours in memory.
- **Convolution gradients in float16 and bfloat16.** We follow the native PyTorch CPU kernel, which
  rounds patches before summing them into the input gradient. On x86 the optional oneDNN kernel can
  keep more precision and give a different result.
- **Batch normalization of constant channels.** The result equals the bias. For a channel of threes
  with weight and bias 1 and epsilon 1e-5, the x86 float32 kernel gives 1.000030517578125. Centering
  before scaling gives 1, as in PyTorch with float64.
- **The gradient of `batch_norm` on the CPU** for a `weight` whose elements are not neighbours in memory. PyTorch ignores the
  gaps.
- **The gradient of a `TransformerEncoder` with `norm_first=True`** on `mps`, which is wrong in PyTorch for the first
  normalization.
- **`addmv` with a matrix without elements.** PyTorch gives the result the wrong shape, and its gradient fails.
- **Convolutions with tensors of different types.** PyTorch accepts them on some paths. Here it is always an error.
- **`all` and `any` with an `out` tensor of the type `uint8`.** The CPU of PyTorch turns 0.5 into 0 first, so it is false
  there. Its `mps` and torch2rust take it for true.

The tests name every such case with its reason: `is_known_difference` in `crates/torch2rust-parity/src/calls.rs`,
`known_difference` in `crates/torch2rust-autograd/tests/common/gradients.rs`, and
`crates/torch2rust-gpu/tests/common/calls.rs`.
