# torch2rust

**Owns:** the names that programs use, at the places where Python has them, and the registration of autograd and the
backends. Its documentation is what docs.rs shows first.

**Does not own:** computations. Everything here is a name from another crate or a thin function.

**Must hold**
- A program needs no other crate and calls no function before the first operator.
- The registration survives fat LTO and shared libraries. `cargo xtask linking` shows it.
- `tests/public_names.py` compares the public names with PyTorch. A new name needs its entry there.
- `unsafe` is denied except for the static in `registration.rs`.

**Tests:** the examples `mnist_mlp`, `mnist_cnn` and `char_gpt` are compared with PyTorch step by step, `first_use.rs` starts in
several ways, `cuda.rs` checks that nobody gets `cuda` without the switch. The Rust blocks of the README and the pages for
users run as documentation tests of this crate.
