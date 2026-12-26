# torch2rust-gpu

**Owns:** kernels in Rust for `mps` and `cuda` (`native`), the queue (`stream.rs`), joining of commands (`joining`), Metal
(`mps`), CUDA with its switch (`cuda`), CubeCL's runtime (`cubecl_stream.rs`).

**Does not own:** checks of arguments. It never computes on the CPU in place of a missing kernel.

**Must hold**
- Two threads never write the same place with ordinary stores. Repeated indices may select any writer,
  but the whole element must come from that writer. Use atomic stores or serialize conflicting writes.
- Kernels run without bounds checks. A kernel compares every index that comes from a tensor and leaves out a wrong one; the
  error appears at the next wait.
- Memory that a waiting command uses is not given to another tensor in between.
- Each written buffer is bound with `.write`. The order of commands is derived from it.
- Two commands become one kernel only if nobody can read the result in between. The result has the same bits either way.
- A kernel with blocks of `f32` has a second one without them, for `cuda` and older GPUs.
- Sizes and numbers belong to the command, types and the number of dimensions to the kernel. Otherwise a training loop
  compiles in each step.
- For `cuda`: the rules at the top of `command.rs`.

**Patterns:** a `#[cube]` function, a small structure with `Kernel`, a `Command`, `queue(device)?.push(command)`. Elementwise
operators are lines in `operations!`. Look up CubeCL in its source under `~/.cargo/registry/src`, version 0.11.4.

Register kernels by family in `src/native/registration/`.

**Tests:** need a Mac with macOS 15; elsewhere they are skipped. `ops.rs` compares with PyTorch, `joining.rs` joined with
separate runs, `special_values.rs` infinity and NaN, `without_matrix_blocks.rs` the kernels that `cuda` gets. With
`--features metal-native`, `mps` runs through the stream of `cuda`. Do not build the feature `cuda` on a Mac: a dependency
downloads LLVM and the build fails.
