# torch2rust-cpu

**Owns:** the thread pool (`engine`), products of matrices (`gemm`), and the kernels (`src/native/cpu`) with their vector layer
(`src/native/cpu/vec`).

**Does not own:** checks of arguments, shapes and types, which aten has done. `gemm` and `engine` know no tensors.

**Must hold**
- A kernel takes its memory from `iter.lock()` or `KernelOperands::lock` and stays inside. It calls no operator.
- Results do not depend on the number of threads.
- Each kernel works without vector instructions. What the processor has is found out at run time (`capability.rs`).
- Closures in vector kernels are written with `inlined!`, or they run without the instructions.
- SME2 code saves `d8` to `d15` and runs only if the vector length is 512 bits.
- Inside of a parallel region, another `parallel_for` runs on the thread that calls it.

**Patterns:** `vec_op!` with `cpu_kernel_vec` for one element at a time, `reduce::reduce` with a `Fold`, `lines::Lines` along a
dimension, `vec::with_isa` for loops of one's own. `loops::grain` says from which size threads pay. Block sizes are in
`src/gemm/tuning.rs` with the processor on which they were measured.

Register kernels by family in `src/native/registration/`.

**Tests:** `aten_ops.rs` and `cpu_ops.rs` compare with PyTorch on each instruction set of the machine and with 1, 2, 3 and 8
threads. `gemm.rs` puts guard pages around the matrices. Speed: the suites `matmul`, `ops`, `parallel`.

**Element types.** Match the dispatch list in the upstream kernel.
`at_dispatch_all_types!` covers signed integers, uint8, float32 and float64.
Append `[Half: f16, BFloat16: bf16]` before `T =>` to add the two reduced types.
`at_dispatch_ordinary_types!` adds those and bool. `at_dispatch_stored_types!` also has uint16 through uint64.
`at_dispatch_opmath!` chooses the arithmetic type. Use it with `cpu_kernel_vec` or `MathOperands`,
which widen the storage first. Never use the arithmetic type to read the original reduced storage.
