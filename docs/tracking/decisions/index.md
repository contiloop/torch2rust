# Decisions

| no. | decision | in short |
| --- | --- | --- |
| [0001](0001-port-file-by-file.md) | Port PyTorch file by file | not a new framework with a similar interface |
| [0002](0002-own-kernels.md) | Write every kernel ourselves | no Accelerate, MPSGraph or BLAS |
| [0003](0003-cubecl-for-gpus.md) | Write GPU kernels in Rust with CubeCL | one kernel for Metal and CUDA |
| [0004](0004-own-metal-stream.md) | Send commands to Metal ourselves | CubeCL translates, but does not run `mps` |
| [0005](0005-lock-every-storage.md) | Lock the storages of each kernel call | stricter than PyTorch |
| [0006](0006-two-forms-of-functions.md) | Two forms of each function in Rust | `f` panics, `try_f` returns the error |
| [0007](0007-cuda-switched-off.md) | Ship `cuda` switched off | untested code never runs unnoticed |
| [0008](0008-python-owns-module-state.md) | Leave the state of modules to Python | no class of PyO3 for `nn.Module` |
| [0009](0009-one-gate-for-fork.md) | Copy the process only while nobody is inside | instead of repairing locks after `fork` |
| [0010](0010-winograd-on-the-gpu.md) | Winograd for 3x3 convolutions on the GPU | with corrected sums for the gradient |
| [0011](0011-no-old-pt-files.md) | Refuse `.pt` files from before 1.6 | an intended difference from PyTorch |
| [0012](0012-own-llvm-for-linux.md) | Compile LLVM for the Linux files | for systems with glibc 2.28 |
