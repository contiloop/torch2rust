# Winograd for 3x3 convolutions on the GPU

**Situation.** Direct 3x3 convolutions took 1.3 to 1.5 times as long as in PyTorch, which multiplies faster than the
published limit of the GPU. Winograd's method needs fewer products but loses digits.

**Decision.** Winograd with tiles of 4x4 up to 32 input channels and 2x2 beyond, on GPUs with matrix blocks. The gradient of
the weight always uses 2x2 and carries the rounding error of its sums along.

**Alternatives.** Direct products only: exact, and the CNN step only level with PyTorch. 4x4 everywhere: 70 channels missed
the tolerance. Winograd on the CPU: rejected, because the gradients of NNPACK, which does that, are up to 160 times outside
of the tolerance.

**Consequences.** The CNN step is 1.6 times as fast as in PyTorch. An infinite pixel spreads over its tile. A change of the
tile sizes needs a new comparison with exact results (`crates/torch2rust/tests/gpu_convolutions.rs`).
