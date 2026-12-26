# torch2rust-autograd

**Owns:** nodes, the engine, saved values, accumulation, changes of views in place, `no_grad`, `inference_mode`, hooks, and the
formulas that `derivatives.yaml` calls by name (`FunctionsManual.rs` includes each family from `src/functions_manual/`). It corresponds to `torch/csrc/autograd`.

**Does not own:** formulas that the yaml spells out, which codegen writes, or any kernel.

**Must hold**
- A saved value checks its version when it is used. A saved output must not keep its own node alive, or the graph leaks.
- The engine has no recursion: a chain of a million nodes runs and is freed on a small stack.
- Hooks run without a lock of ours, because they may call Python.
- A gradient that is not defined is `None`, and formulas that need it are skipped.
- A formula that is not ported is a `NotImplemented` node with the name of the operator.
- Autograd metadata is attached to a tensor once and stays.

**Patterns:** port a function of `FunctionsManual.cpp` under its name in snake_case; the compiler shows the signature.
Several threads may go back through a shared part of the graph, so nodes have a mutex.

**Tests:** `ops.rs` and `cpu.rs` compare first and second derivatives with PyTorch, `gpu.rs` on `mps`. `tests/gradcheck/` has the numerical checks by family. `programs.rs` runs thousands of random programs with views, changes in place, hooks and errors, and
checks for leaks. `coverage.rs` fails if a formula is compared with nothing.
