# Write every kernel ourselves

**Situation.** PyTorch computes matrix products with Accelerate, MPSGraph, MKL and cuBLAS. They are fast, closed, and bound
to one system each.

**Decision.** All kernels are Rust code of this repository: SME2, NEON, AVX2 and AVX-512 with intrinsics and `asm!`, GPU
kernels with CubeCL.

**Alternatives.** Calling Accelerate would have given the speed of PyTorch at once. But then the framework would be a layer
over the same libraries, on Macs only, and "pure Rust" would be untrue. The kernels of `cubek`, which belongs to CubeCL,
reach half the speed of PyTorch for 2048x2048 on the GPU and serve only for comparison.

**Consequences.** On the M4, products reach the speed of PyTorch, because SME2 drives the same unit as Accelerate. On M1 to
M3 the unit is not documented, so large products are probably slower there. Slower rows are published in
`benches/RESULTS.md`, and must not be repaired by calling a library.
