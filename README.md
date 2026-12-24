# torch2rust

PyTorch 2.12.1 ported to pure Rust. The project is in development and has no release yet.

On the CPU, it uses SME2 and NEON on Apple Silicon and AVX2 with FMA on x86-64, where matrix products also use
AVX-512. It looks for these instructions when a program starts, and computes without them on other processors.

The license is BSD-3-Clause, the same as PyTorch. torch2rust is not affiliated with the PyTorch project.
