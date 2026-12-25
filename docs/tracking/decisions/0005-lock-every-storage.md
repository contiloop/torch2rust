# Lock the storages of each kernel call

**Situation.** In PyTorch, writing to a tensor in one thread while another reads it is a mistake of the user. In Rust, safe
code must not be able to cause a data race.

**Decision.** Each storage has a lock for reading and writing. A kernel call takes all of its locks at once, in the order of
the addresses, and only while it touches memory.

**Alternatives.** Making `Tensor` unusable in several threads would forbid data loaders and servers. Marking operators as
`unsafe` would make every program unsafe.

**Shapes.** The lock of a storage does not protect the tensor, which can get another storage meanwhile. So each call notes how
often its arguments have changed, the kernel compares and holds them after it has its locks, and the call starts again if
they differ. Copying all metadata at
the beginning and handing it down was the alternative; it would have changed the signature of every kernel.

**Consequences.** A call costs about 12 ns for one lock and 21 ns for three, and some 20 ns for noting and holding three
tensors. Kernels must not call operators, and
`with_data` must not wait for other threads. Memory of NumPy and C stays without protection from the other side. Locks do not
survive `fork`.
