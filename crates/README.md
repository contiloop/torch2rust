# A part of torch2rust

[torch2rust](https://crates.io/crates/torch2rust) is PyTorch 2.12.1 ported to pure Rust. This crate is one of
its parts, and its interface can change with every version. Programs use the crate `torch2rust`, which has
everything that they need:

```sh
cargo add torch2rust
```

| crate | part |
| --- | --- |
| [`torch2rust-c10`](https://docs.rs/torch2rust-c10) | storage, data types, devices and errors |
| [`torch2rust-aten`](https://docs.rs/torch2rust-aten) | tensors, operators and the dispatcher |
| [`torch2rust-autograd`](https://docs.rs/torch2rust-autograd) | automatic differentiation |
| [`torch2rust-nn`](https://docs.rs/torch2rust-nn) | layers, losses and their functions |
| [`torch2rust-optim`](https://docs.rs/torch2rust-optim) | optimizers |
| [`torch2rust-data`](https://docs.rs/torch2rust-data) | datasets, samplers and the loader |
| [`torch2rust-serialize`](https://docs.rs/torch2rust-serialize) | `.pt` and safetensors files |
| [`torch2rust-cpu`](https://docs.rs/torch2rust-cpu) | kernels for the CPU |
| [`torch2rust-gpu`](https://docs.rs/torch2rust-gpu) | kernels for the GPU |
| [`torch2rust-macros`](https://docs.rs/torch2rust-macros) | `#[derive(Module)]` |
| [`torch2rust-codegen`](https://docs.rs/torch2rust-codegen) | code from the operator definitions of PyTorch |

The license is BSD-3-Clause, the same as PyTorch. torch2rust is not affiliated with the PyTorch project.
