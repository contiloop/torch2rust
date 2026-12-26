# Rules of behaviour

What a tensor library compatible with PyTorch must do. Where nothing is said, PyTorch 2.12.1 decides.

## Storage, tensor, view

- A **storage** is contiguous memory on one device. It never changes its device: moving a tensor makes a new storage.
- A **tensor** looks at a storage with a shape, strides, an offset and a type. It must not reach outside the storage.
- A **view** is a tensor that shares the storage of another. `view`, `reshape` where possible, `transpose`, `permute`,
  `t`, `squeeze`, `unsqueeze`, `expand`, `select`, `slice`, `narrow`, `split`, `chunk`, `unbind`, `detach` and
  `as_strided` make views: a change of one is seen in the other. `view` with a shape that the strides cannot express is a
  `RuntimeError` and must not copy. `reshape` copies in that case.
- A view stays valid when its base is dropped. The storage goes back to the allocator with its last tensor. Memory that
  NumPy or C has lent is given back to its owner instead.

## Changes in place

- A version number counts the changes. Views and `detach()` share the number of their base. `x.data` has its own.
- Each in-place operator raises the number by one. Reading does not.
- An in-place change of a leaf with `requires_grad=True` while gradients are recorded is a `RuntimeError` at once.
- An in-place change of a view also updates the `grad_fn` of its base.
- The memory address of a tensor stays the same after an in-place change.

## Automatic differentiation

- An operator with an input that needs a gradient makes a node with its backward function and the values that this needs.
- `backward()` adds to `grad` of the leaves and does not replace it.
- With `retain_graph=False`, saved values are freed after use. Going back a second time is a `RuntimeError`.
- If the version of a saved value has changed, `backward()` is a `RuntimeError`, also if the numbers are equal.
- `no_grad` and `inference_mode` hold for their thread only.
- A result that is broadcast gives its input a gradient in the shape of the input, summed over the added dimensions.
- `create_graph=True` works for the formulas that are ported. Others are a `NotImplementedError` with their name, never a
  wrong second derivative.

## Types and devices

- CPU tensors support `float16`, `bfloat16`, `float32`, `float64`, signed and unsigned 8, 16, 32 and 64 bit
  integers and `bool`. Each kernel follows its PyTorch dispatch set. Few operators accept wide unsigned integers.
  Reduced floats normally use float32 arithmetic and round on store. Sums keep at least float32 precision.
  GPU dispatch depends on the operator. Real types include half precision and signed and unsigned integers.
  The CPU also stores `complex32`, `complex64` and `complex128`. Each complex number stores its real component first.
  A conjugate or negative view shares storage and the version counter. Kernels consume logical values and a write
  through a view applies the inverse transformation. MPS supports `complex32` and `complex64`.
  Experimental CUDA additionally stores `complex128` and stays off by default.
- A complex output needs an explicit complex gradient. For a real loss, gradients use the conjugate Wirtinger
  convention. A real input receives the real component of its gradient.
- Mixed types follow PyTorch's promotion. A plain number does not widen a tensor of the same kind.
- Tensors on different devices in one call are a `RuntimeError`, except a tensor with one number and no dimension on the
  CPU, as in PyTorch.
- An operator that a device lacks is a `NotImplementedError` with the names of both. It is never computed on the CPU
  silently, because the user would search for the lost speed in the wrong place.
- `float64` on `mps` is a `TypeError`. The experimental CUDA backend supports it and stays off by default.

## Order and threads

- Operators have the effect of running one after the other in the order of the calls, also on a GPU.
- Commands on a GPU may be joined only if no program can see the difference: a middle result must have no owner left, and
  a tensor with a hook or `retain_grad` is never joined. Results, errors and version numbers stay the same.
- Several threads may use one tensor. Reads run together, a write runs alone. Which of two writes comes first is open, but
  a half-written element is never seen. This holds for all views of one storage, including memory borrowed from NumPy or C.
  The caller must coordinate direct access and access through separate storages over the same bytes.
- Another thread may give a tensor other data (`x.data = y`, `module.to(..)`, `resize_`) while an operator uses it. The
  operator uses the tensor from before the change or from after it, never a mixture. It is a `RuntimeError` only if the
  operator has already written to an argument, or if the changes go on for a second.
- Using a storage inside `with_data` on it is a `Runtime` error and does not wait.

## Random numbers

- On the CPU, the same seed gives the numbers of PyTorch: integers are equal, floating-point numbers within the tolerance.
- A GPU repeats its own numbers for the same seed. They are not those of PyTorch or of the CPU.
- The default seed is `67280421310721`.

## Modules

- A module is a tree of parameters, buffers and children. A parameter has its path as the name, which is the key in
  `state_dict`. Keys and their order are those of PyTorch, so files work in both directions.
- `parameters()` returns a parameter that two places share once.
- `to(device)` keeps the parameter objects and moves their values. An optimizer that was made before stays valid.
- `train()` and `eval()` change only dropout and batch norm.
- `load_state_dict(strict=True)` names every missing and unexpected key and every wrong shape in one error. What fits has
  been copied by then, as in PyTorch.

## Optimizers

- `step()` skips a parameter without `grad` and records no gradients. It raises the version of the parameters, so a second
  `backward()` through the old graph fails.
- The state of a parameter is made at its first `step()`, on its device.
- `foreach` and `fused` are accepted and give the same result.
- No parameters at all, or a parameter in two groups, is a `ValueError`. The same parameter twice in one group is a `Value`
  error in Rust and C. Python warns and updates it twice, as PyTorch does.

## Data

- Batches come in the same order for any `num_workers`.
- A smaller last batch is returned, or left out with `drop_last=True`.
- An exception of a worker arrives in the main program at the place of its batch, with its message.
- Workers end when the loop ends, also if it is left early.
- A worker makes no GPU tensors: in a forked process, using the GPU is a `RuntimeError`.

## Files

- `.pt` files of version 1.6 or later and safetensors go in both directions between PyTorch and torch2rust.
- A loaded tensor is a copy. The file can be deleted afterwards.
- Tensors that shared a storage when they were saved share one after loading.
- Saving writes a temporary file and renames it. A failure leaves the old file as it was.

## Port map

- `port/map.csv` has a row for each of the 7,685 files. Its state comes from the first lines of our files:
  `todo`, `partial` (names what is missing), `ported`, `merged`, `generated` or `replaced`.
- No state means "will not be ported". The port is complete when no row says `todo` or `partial`.
