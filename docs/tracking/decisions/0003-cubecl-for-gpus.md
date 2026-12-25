# Write GPU kernels in Rust with CubeCL

**Situation.** Kernels are needed for Metal and for CUDA, in Rust, including the instructions for matrix blocks. No machine
with an NVIDIA GPU is there to test on.

**Decision.** Kernels are `#[cube]` functions of CubeCL 0.11.4, pinned exactly.

**Alternatives.** Metal and CUDA sources would be two versions of each kernel, neither in Rust. NVIDIA's CUDA for Rust runs
only on NVIDIA. For rust-gpu we found no proof that it reaches Metal's matrix blocks.

**Consequences.** What is tested on `mps` is mostly the code that `cuda` gets. The interface of CubeCL changes between small
versions and its documentation has examples that do not compile, so its source is the reference, and only gpu may know it.
CubeCL's optimizer changes some formulas with infinity and NaN. `mps` needs macOS 15, because it writes Metal 3.2.
