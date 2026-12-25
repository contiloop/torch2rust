# How to port an operator

This page follows one operator through the repository: `silu(x)`, which is `x * sigmoid(x)`. It exists already, so you can
look at every step. Yours will need the same ones, and some kinds of operators fewer.

## 1. Choose the operator

Its name goes into the list `OPERATORS` in `crates/torch2rust-codegen/src/selection.rs`. That adds all of its forms:
`silu`, `silu_` and `silu.out`. Now `cargo check` fails and names what is missing.

PyTorch's own definition says what kind of operator it is:

<!-- from crates/torch2rust-codegen/upstream/native_functions.yaml -->
```yaml
- func: silu.out(Tensor self, *, Tensor(a!) out) -> Tensor(a!)
  structured: True
  structured_inherits: TensorIteratorBase
```

A structured operator has two parts. The first checks the arguments and makes the output, for all devices. The second is
the kernel.

## 2. Write the test

The calls go into `tests/parity/suites/aten_ops.py`, a Python program for the real PyTorch. The gradient of `silu` is an
operator of its own and has its own call:

<!-- from tests/parity/suites/aten_ops.py -->
```python
        yield call("silu_backward", grad_output=a, self=b)
```

Cover different shapes and data types, tensors without elements, views, broadcasting and wrong arguments. The tests of
every crate and of the Python package take their calls from here, and `autograd_ops.py` tests the gradients of the same
calls.

## 3. The shape

The first part is in `torch2rust-aten`. For an operator that computes each element from the one at the same place, it exists
already. The table in `crates/torch2rust-aten/src/ATen/native/registration.rs` names it:

<!-- from crates/torch2rust-aten/src/ATen/native/registration.rs -->
```rust
        silu_backward_grad_input: binary_ops::binary_op_shape,
        silu_out: unary_op_shape,
```

The tests of this crate use a backend with plain loops, `crates/torch2rust-parity/src/reference.rs`, so add the operator
there as well:

<!-- from crates/torch2rust-parity/src/reference.rs -->
```rust
        silu_out: |iter, _, _| elementwise(iter, real(|x| x * sigmoid(x))),
```

An operator that consists of others needs no kernel. Its function is in the file with the name of the original, under
`crates/torch2rust-aten/src/ATen/native`.

## 4. The kernel for the CPU

The formula is written once, for vectors of any length. `long` marks one that calls a function such as `exp`:

<!-- from crates/torch2rust-cpu/src/native/cpu/Activation.rs -->
```rust
    Silu: long |[x]| x / ((-x).exp() + V::one());
```

The kernel chooses the data type and runs the formula over all elements, on several threads if there are enough:

<!-- from crates/torch2rust-cpu/src/native/cpu/Activation.rs -->
```rust
pub fn silu_kernel(iter: &mut TensorIterator) -> Result<()> {
    at_dispatch_floating_types!(iter.dtype(0), "silu_cpu", T => {
        cpu_kernel_vec::<T, 1>(iter, grain::FUNCTION, Silu)
    })
}
```

`crates/torch2rust-cpu/src/native/registration.rs` connects it with the operator:

<!-- from crates/torch2rust-cpu/src/native/registration.rs -->
```rust
        silu_out: |iter, _, _| silu_kernel(iter),
```

The documentation at the top of `crates/torch2rust-cpu/src/native/cpu/mod.rs` says what to use for other kinds of kernels,
such as sums over a dimension.

## 5. The kernel for the GPU

The formula is a function with `#[cube]`, which becomes Metal and PTX:

<!-- from crates/torch2rust-gpu/src/native/Activation.rs -->
```rust
#[cube]
fn silu<F: Float>(x: F) -> F {
    x * sigmoid::<F>(x)
}
```

The table is in `crates/torch2rust-gpu/src/native/mod.rs`:

<!-- from crates/torch2rust-gpu/src/native/mod.rs -->
```rust
        silu_out: |iter, _, _| activation_kernel(iter, Activation::Silu, &[]),
```

If the operator gets no kernel for the GPU, add it to `WITHOUT_GPU_KERNEL` in `selection.rs`.

## 6. The gradient

`derivatives.yaml` has the formula, and the generator turns it into a node of the graph:

<!-- from crates/torch2rust-codegen/upstream/derivatives.yaml -->
```yaml
- name: silu(Tensor self) -> Tensor
  self: "GradMode::is_enabled() ? infinitely_differentiable_silu_backward(grad, self) : silu_backward(grad, self)"
```

If it calls a function that does not exist here yet, the compiler says so. Port that function to
`crates/torch2rust-autograd/src/FunctionsManual.rs`:

<!-- from crates/torch2rust-autograd/src/FunctionsManual.rs -->
```rust
pub fn infinitely_differentiable_silu_backward(
    grad_output: &Tensor,
    input: &Tensor,
) -> Result<Tensor> {
```

## 7. The names

The functions for Rust, C and Python are generated. The header of C, the type hints of Python and the list of missing
names are files in the repository, which these commands write:

```sh
cargo xtask header
cargo xtask python --debug
export PYTHONPATH="$PWD/target/python-debug"
.venv/bin/python python/tools/missing_names.py
.venv/bin/python python/tools/stubs.py
```

The layer `nn.SiLU` is written by hand, in `crates/torch2rust-nn/src/modules/activation.rs`, with its function in
`functional.rs`. The bindings for it are in `python/src/nn` and `crates/torch2rust-capi/src/layers.rs`.

## 8. The last steps

Take what you have ported out of the `missing` list in the first lines of each file, and run:

```sh
cargo xtask portmap
cargo xtask verify
```

If the operator should be fast, add it to the benchmarks: `benches/reference/ops.py` for PyTorch and
`crates/torch2rust-cpu/benches/ops.rs` with the same name.
