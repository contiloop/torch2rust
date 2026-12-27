# Changelog

The packages for Python, Rust and C have the same version. While it begins with 0, a new second number can change the
interface. A new third number only corrects mistakes.

## 0.2.0 (not released)

### Changes that break programs

- In Rust, calls to the `scatter.reduce` overload now use `scatter_with_reduce`. In C, replace
  `t2r_scatter_reduce` with `t2r_scatter_with_reduce` and recompile with `T2R_ABI_VERSION` 2.
  The plain name `scatter_reduce` belongs to `scatter_reduce.two`, which Python calls as `x.scatter_reduce(...)`.

### Fixes

- The Python tensor allocator now checks that the requested class inherits from `TensorBase`.
  `Parameter.__new__` raises `TypeError` for an unrelated class before allocating the object.

## 0.1.0

The first release: PyTorch 2.12.1 ported to pure Rust, as far as the training of common small networks needs it.

- Tensors with views, broadcasting, indexing and automatic differentiation
- Layers and losses of `nn`: linear, convolutions over one and two dimensions, pooling over two, normalizations, dropout,
  embeddings, attention, the transformer encoder and activations
- The optimizers SGD, Adam and AdamW
- Files in the formats `.pt` and safetensors, exchanged with PyTorch
- Datasets, samplers and the `DataLoader`, with worker processes in Python and threads in Rust
- Kernels for Apple processors (SME2, NEON), x86-64 (AVX2, AVX-512) and the GPU of a Mac (`mps`)
- Packages: wheels for Python 3.10 and later on macOS and Linux, the crate `torch2rust`, and libraries with a header for C

Known limits:

- Large parts of PyTorch are missing. [Coming from PyTorch](https://github.com/contiloop/torch2rust/blob/main/docs-site/coming-from-pytorch.md)
  lists them.
- The device `cuda` is an experiment that has never run on an NVIDIA GPU. It is switched off.
- Large products of matrices can be slower than in PyTorch on Apple's M1 to M3, and on x86-64.
- macOS 14 is supported but was not tested, only macOS 15.
