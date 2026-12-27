# How to port an operator

This page follows one operator through the repository: `silu(x)`, which is `x * sigmoid(x)`. It exists already, so you can
look at every step. Yours will need the same ones, and some kinds of operators fewer.

## 1. Choose the operator

Choose a family once. Use its file at every step, alongside the files named after the PyTorch originals and the
generated files. The families are `pointwise`, `reductions`, `shapes`, `random`, `linalg`, `fft`, `convolution`, `layers`,
`optim`, `sparse`, `amp` and `core`. For example, activations belong to `pointwise`, softmax to `reductions`, indexing to
`shapes`, dropout to `random`, pooling to `convolution`, and normalization and losses to `layers`.

The name of `silu` goes into the list `OPERATORS` in `crates/torch2rust-codegen/src/selection/pointwise.rs`. That adds all of its forms:
`silu`, `silu_` and `silu.out`. Now `cargo check` fails and names what is missing.

The same file lists internal dependencies, GPU exceptions, operators that every backend must provide and methods
written by hand. Update its test counts for public names, overloads and overloads with named dimensions.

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

Start with PyTorch’s own list of examples. After `cargo xtask setup`, the first command shows the types that
PyTorch lists for each device. It works before the new operator exists here. The other commands run PyTorch’s
examples through both Python packages once the binding exists.

```sh
.venv/bin/python python/tests/opinfo.py --list nn.functional.silu
cargo xtask python --debug
PYTHONPATH=target/python-debug .venv/bin/python python/tests/opinfo.py nn.functional.silu --dtype all
```

Omit the names after `--list` for the whole table, or give a variant such as `nn.functional.pad.reflect`.
The comparison defaults to `float32` on the CPU. Use `--device mps` or `--device cuda` on a machine with the
corresponding device enabled. The table describes PyTorch’s tests. Only a comparison on the device tests our code.

The runner checks results and kinds of errors for direct calls on dense tensors. An entry with a custom wrapper,
such as `where`, needs a separate test that reproduces the wrapper. Write explicit tests for random draws,
nonunique results, gradients, aliases of the result and overloads the examples miss. Add representative calls to
`python/tests/test_opinfo.py` to keep running them in `verify`.

The calls go into `tests/parity/suites/aten/pointwise.py`, a Python program for the real PyTorch. The gradient of `silu` is an
operator of its own and has its own call:

<!-- from tests/parity/suites/aten/pointwise.py -->
```python
        yield call("silu_backward", grad_output=a, self=b)
```

Cover different shapes and data types, tensors without elements, views, broadcasting and wrong arguments. The tests of
every crate and of the Python package take their calls from here, and `autograd_ops.py` tests the gradients of the same
calls.

Add cases to an existing generator where possible. Larger CPU and GPU inputs go in `cpu/pointwise.py` and
`gpu/pointwise.py` under `tests/parity/suites`. For a new generator, add one line to `families/pointwise.txt` in that
folder. The three columns give the group, draw order and function name. Use `aten` for shared calls, `metadata` for
shape tests without gradients, `late` for shared calls after the gradient variants, or `cpu` and `gpu` for backend
tests. The order preserves the inputs drawn from seeded generators. Rust reads the same files to make the tests.
A change to a family module invalidates cached results for the suite and the suites that import it.

## 3. The shape

The first part is in `torch2rust-aten`. For an operator that computes each element from the one at the same place, it exists
already. The table in `crates/torch2rust-aten/src/ATen/native/registration/pointwise.rs` names it:

<!-- from crates/torch2rust-aten/src/ATen/native/registration/pointwise.rs -->
```rust
        silu_backward_grad_input: binary_ops::binary_op_shape,
        silu_out: unary_op_shape,
```

The tests of this crate use a backend with plain loops, `crates/torch2rust-parity/src/reference/pointwise.rs`, so add the operator
there as well:

<!-- from crates/torch2rust-parity/src/reference/pointwise.rs -->
```rust
        silu_out: |iter, _, _| elementwise(iter, real(|x| x * sigmoid(x))),
```

If you port a new source file, declare its module in the family file under `native/modules/` or
`native/cpu/modules/`. GPU module declarations go in `native/registration/`. The paths start with `../` because
the original files stay in their native folders. Put any new imports in the family file that uses them.

An operator that consists of others needs no kernel. Its function is in the file with the name of the original, under
`crates/torch2rust-aten/src/ATen/native`.

## 4. The kernel for the CPU

The formula is written once, for vectors of any length. `long` marks one that calls a function such as `exp`:

<!-- from crates/torch2rust-cpu/src/native/cpu/Activation.rs -->
```rust
    Silu: long |[x]| x / ((-x).exp() + V::one());
```

The kernel chooses the arithmetic type. For half and bfloat16, `cpu_kernel_vec` widens each tile to
float32 before applying the formula and rounds it on store. Kernels that need several operands locked
throughout the computation can use `MathOperands`. For operations on storage values, select the
original kernel's dispatch set in `Dispatch.rs`. The CPU table `CPU_TYPES` in
`tests/parity/suites/cpu/core.py` includes the types for which PyTorch raises an error. Use `at_dispatch_complex_types!` for complex64 and complex128.
Use `at_dispatch_ordinary_and_complex!` when the ordinary types and all three complex types work, or
`at_dispatch_stored_and_complex!` when wide unsigned types also work. The CPU suite repeats short complex
inputs as conjugate, negative and combined views.

<!-- from crates/torch2rust-cpu/src/native/cpu/Activation.rs -->
```rust
pub fn silu_kernel(iter: &mut TensorIterator) -> Result<()> {
    if iter.dtype(1).is_complex_type() {
        use super::complex_kernel::{ONE, exp, unary};
        return unary(iter, "silu_cpu", |x| x / (ONE + exp(-x)));
    }
    at_dispatch_opmath!(iter.dtype(0), "silu_cpu", T => {
        cpu_kernel_vec::<T, 1>(iter, grain::FUNCTION, Silu)
    })
}
```

`crates/torch2rust-cpu/src/native/registration/pointwise.rs` connects it with the operator:

<!-- from crates/torch2rust-cpu/src/native/registration/pointwise.rs -->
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

The table is in `crates/torch2rust-gpu/src/native/registration/pointwise.rs`:

<!-- from crates/torch2rust-gpu/src/native/registration/pointwise.rs -->
```rust
        silu_out: |iter, _, _| activation_kernel(iter, Activation::Silu, &[]),
```

If the operator gets no kernel for the GPU, add it to `WITHOUT_GPU_KERNEL` in `selection/pointwise.rs`.

## 6. The gradient

`derivatives.yaml` has the formula, and the generator turns it into a node of the graph:

<!-- from crates/torch2rust-codegen/upstream/derivatives.yaml -->
```yaml
- name: silu(Tensor self) -> Tensor
  self: "GradMode::is_enabled() ? infinitely_differentiable_silu_backward(grad, self) : silu_backward(grad, self)"
```

If it calls a function that does not exist here yet, the compiler says so. Port that function to
`crates/torch2rust-autograd/src/functions_manual/pointwise.rs`:

<!-- from crates/torch2rust-autograd/src/functions_manual/pointwise.rs -->
```rust
pub fn infinitely_differentiable_silu_backward(
    grad_output: &Tensor,
    input: &Tensor,
) -> Result<Tensor> {
```

The same calls check first and second derivatives and the forward tangent against PyTorch.
Include a small nonempty floating-point case with each differentiable input active. For a new
forward helper, follow the signature generated from `FunctionsManual.h` and implement it in
the same family as the backward helper. Run `cargo test -p torch2rust-autograd --test coverage`.
The check names missing comparisons, including formulas whose only examples raised errors.

For a new gradient node, add a numerical check in `crates/torch2rust-autograd/tests/gradcheck/pointwise.rs`.
Additional gradient inputs go in `tests/parity/suites/autograd/pointwise.py` (`more` for an independent generator
or `for_pair` for a pair of inputs), and GPU-only ones in `gpu_autograd/pointwise.py` (`only_here`). Replace
`pointwise` with your family throughout.

## 7. The names

The functions for Rust, C and Python are generated. The header of C, the type hints of Python and the list of missing
names are files in the repository, which these commands write:

```sh
cargo xtask header
cargo xtask names
cargo xtask python --debug
PYTHONPATH="$PWD/target/python-debug" .venv/bin/python python/tools/stubs.py
```

The layer `nn.SiLU` is written by hand, in `crates/torch2rust-nn/src/modules/activation.rs`, with its function in
`crates/torch2rust-nn/src/functional/pointwise.rs`. The bindings for it are in
`python/src/nn/functional/pointwise.rs` and `crates/torch2rust-capi/src/layers.rs`.

## 8. The last steps

Take what you have ported out of the `missing` list in the first lines of each file, and run:

```sh
cargo xtask portmap
cargo xtask verify
```

If the operator should be fast, add it to the benchmarks: `benches/reference/ops.py` for PyTorch and
`crates/torch2rust-cpu/benches/ops.rs` with the same name.
