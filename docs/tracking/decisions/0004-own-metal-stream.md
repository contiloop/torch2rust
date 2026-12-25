# Send commands to Metal ourselves

**Situation.** A training step has hundreds of small commands. CubeCL's runtime needed 2.5 µs to encode one in a group of 40,
PyTorch 2.3 µs.

**Decision.** CubeCL only translates kernels for `mps`. Allocation, encoding and sending are our code (`crates/torch2rust-gpu/src/mps`), which
encodes a command in 0.26 µs. The interface `CommandStream` hides it.

**Alternatives.** Staying with the runtime would have left small networks slower than in PyTorch. Joining more operators
instead does not help where a program can see the results in between.

**Consequences.** `cuda` runs through CubeCL's runtime, so there are two implementations of `CommandStream`. The feature
`metal-native` runs the tests on a Mac through the second one, which is the only way to run it here.
