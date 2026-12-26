# Architecture

The inner crates say what an operator, a gradient or a module is. The outer crates compute, read files and talk to other
languages. An inner crate declares an interface, an outer crate implements it, and only the crate `torch2rust` knows both
sides.

```text
 Python program      Rust program       C program
      │                   │                 │
 python/ (PyO3)           │        torch2rust-capi
      └─────────────┬─────┴─────────────────┘
                torch2rust            registers everything at the first use
      ┌─────────────┼──────────────────────────────────┐
 torch2rust-cpu  torch2rust-gpu   torch2rust-serialize  torch2rust-data      outer crates
      └─────────────┴───────┬──────────────────────────┘
        nn, optim  →  autograd  →  aten  →  c10                              inner crates
                                    ↑
                         torch2rust-codegen (while compiling)
```

An arrow points to the crate that is used.

## Crates

| crate | role | may depend on |
| --- | --- | --- |
| `torch2rust-c10` | storage with its lock and version, data types, devices, dispatch keys, errors, allocators, generators | nothing of ours |
| `torch2rust-aten` | tensors, every operator without its numbers, dispatcher, backend interface | c10, codegen while compiling |
| `torch2rust-autograd` | graph, saved values, backward pass | aten, c10 |
| `torch2rust-nn`, `torch2rust-optim`, `torch2rust-macros` | modules, losses, optimizers | autograd, aten, c10 |
| `torch2rust-cpu` | CPU kernels, matrix products, thread pool | aten, c10 |
| `torch2rust-gpu` | GPU kernels, command queue, Metal and CUDA | aten, c10, CubeCL |
| `torch2rust-serialize`, `torch2rust-data` | files; datasets and loader | aten, c10 |
| `torch2rust` | the names for users, registration | all above |
| `torch2rust-capi`, `python/` | C and Python | `torch2rust` and the crates behind it |
| `torch2rust-codegen` | reads the definitions of PyTorch and writes Rust, C and Python bindings | nothing of ours |
| `torch2rust-parity` | runs PyTorch and compares, for tests | any |

c10, aten, autograd, nn and optim know no GPU library, no file system, no environment and no Python.

## Interfaces between them

| declared in | what | implemented by |
| --- | --- | --- |
| c10 `Allocator` | memory of a device | CPU cache in c10, `mps` and `cuda` in gpu |
| c10 `AutogradMetaInterface` | gradient data of a tensor, which c10 stores without knowing it | autograd |
| aten `Backend` and the kernel structures | copy, synchronize, generators; one field for each operator | cpu, gpu |
| aten `VariableHooksInterface` | `backward`, `grad_fn`, hooks | autograd |
| gpu `CommandStream` | encode and send commands | Metal directly for `mps`, CubeCL's runtime for `cuda` |

A kernel structure has no default for a missing field, so an operator without a kernel does not compile. The original
finds that out when the program runs.

## Registration

Nobody should have to call a function first. So `torch2rust` puts a small function into the section that the loader runs at
the start (`.init_array`, `__mod_init_func`). It only notes the address of `register` in c10, and the first call that looks
for a backend runs that. A linker may drop code that nothing refers to, so `cargo xtask linking` builds a program with fat
LTO and one with a shared library and checks both.
The inner crates do not register anything: their own tests and benchmarks call `register` themselves.

## One training step

`loss = cross_entropy(linear(x), y)`, `loss.backward()`, `optimizer.step()`:

1. **Call.** `x.matmul(&w)` is generated from `native_functions.yaml`. It combines the dispatch keys of its tensors with
   those of the thread, and the dispatcher picks the function of the highest key.
2. **Autograd key.** If an input needs a gradient, the generated function makes a node, saves what its formula in
   `derivatives.yaml` reads, and calls the operator again below the autograd key.
3. **Shape.** The function in aten checks the arguments, promotes the types, and makes the output.
4. **Kernel.** The backend locks all storages of the call at once, checks that no other thread has changed the shape of an
   argument since step 1, and computes. It calls no other operator, so no lock is held across operators.
5. **Backward.** The engine goes from the loss to the leaves, checks that saved values still have their version, sums a
   gradient to the shape of its input where broadcasting has widened it, and adds it to `grad`.
6. **Step.** An optimizer runs one fused operator such as `_fused_sgd_` for its parameters.

On the CPU, step 4 computes at once, on the thread pool if the tensor is large. On a GPU it only makes a command. Commands
wait in one queue for each device, where chains whose middle results nobody can see any more become one kernel. They are
sent in groups of up to 16, and all of them when the program reads a number or synchronizes. An index out of range or a
failure on the GPU therefore appears at the next wait.

## Warnings

c10 buffers warnings for an operator on the calling thread. A retry discards only its own messages. CPU tasks
return pending warnings to that thread before the pool call ends. The outermost scope releases its buffer before
calling user code so that handlers can run operators or replace themselves. C extends this scope across handle
locks. Python collects the messages while detached and applies warning filters after regaining the interpreter.

## Python

The native module `torch2rust._C` has all code. The files in `python/torch2rust` only say where a name is. A call goes
through a parser with PyTorch's signatures, gives up the lock of the interpreter, and calls the same operator as Rust. A
tensor remembers the address of its Python object, so `x.grad is x.grad` holds.

Modules and optimizers differ from the tensors: their state is in Python dictionaries, as in PyTorch, and a layer lends its
attributes to the Rust structure for the length of one call. So there is no second copy that could disagree.

Worker processes of the `DataLoader` get item numbers through a socket and return batches through it. The elements of large
tensors are in shared memory without a name.

## C

Codegen writes one function for each operator, and hand-written Rust adds modules, optimizers and files. The header is
generated from the signatures of these Rust functions. Handles are opaque pointers, errors are status codes, and a panic
stops at the boundary.

## Outside

- **PyTorch 2.12.1** runs in the tests as the reference. No released file contains it or needs it.
- **CubeCL 0.11.4** translates kernels from Rust to Metal and PTX. It is pinned exactly and stays behind gpu.
- **MNIST and Tiny Shakespeare** are downloaded for the examples and checked against SHA-256. They are not in the
  repository.
- The library itself never opens a network connection.
