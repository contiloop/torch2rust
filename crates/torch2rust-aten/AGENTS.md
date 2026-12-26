# torch2rust-aten

**Owns:** `Tensor`, the dispatcher, the shape part of every operator, `TensorIterator`, views, indexing, random
distributions of the CPU, `IValue` and `Dict`, the interfaces `Backend` and `VariableHooksInterface`. It corresponds to
`aten/src/ATen` without kernels.

**Does not own:** numbers. A loop that computes a result belongs to a backend. Gradients belong to autograd.

**Must hold**
- The shape part has checked sizes, types and overlap before a kernel runs, and made the output. A kernel does not check
  again.
- Kernels get their memory only from `KernelOperands::lock` and `TensorIterator::lock`, which make sure that the shapes are
  still those that were checked. `lock_for_user` is only for closures of the user.
- Operators that consist of others call `ops::*::call` and hold no lock meanwhile.
- Kernels that change a tensor do not raise its version. The kernel for the key `ADInplaceOrView` does, and
  `with_data_mut`.
- `Tensor` has no method written by hand with the name of an operator, except those in `HAND_WRITTEN_METHODS` of codegen.
- An empty tensor, a 0-d tensor and an output that overlaps an input are handled here, once for all devices.

**Patterns:** files have the names of the original. Each file in `src/ATen/native/registration/` maps one family to fields. A missing field fails to compile. `at_dispatch_floating_types!` and its siblings return the right error for other types.

**Tests:** `tests/ops.rs` makes the calls of the suite `aten_ops` and compares shape, strides, offset, type, shared memory
and kind of error, on a backend with plain loops from `torch2rust-parity`. `devices.rs` has a stand-in GPU with opaque
memory. Every test that uses a tensor calls `common::reference::register()` itself.
