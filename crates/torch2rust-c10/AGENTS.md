# torch2rust-c10

**Owns:** storages with lock and version, `TensorImpl`, data types and promotion, devices, dispatch keys, `Error` and
`ErrorKind`, the CPU allocator, generators, the gate for `fork`. It corresponds to `c10/`.

**Does not own:** any computation on tensors, any operator, any GPU, reading of files or environment variables.

**Must hold**
- `lock_storages` is the only safe way to the bytes of a storage. It takes all locks of a call at once, by address.
- Whatever changes sizes, strides, type, device or storage of a tensor goes through `update_meta` or `shallow_copy_from`,
  which count it for the calls that use the tensor (`src/core/arguments.rs`).
- Nothing is locked inside of `with_meta` or `update_meta`.
- No function panics because of what a user passed. It returns `Err`.
- The dispatch keys keep the numbers and the order of the original, also those that nothing uses yet.
- `ErrorKind` is the only list of kinds. Numbers are never reused.
- Fresh memory from the CPU allocator holds zeros the first time and old bytes later. Callers may rely on neither.
- The version number is in `TensorImpl`, not in the storage: `x.data` shares memory but not the number. A view needs
  `set_version_counter` of its base.

**Patterns:** `torch_check!(condition, "text")` returns early. An undefined tensor is `None`; there is no type for it.
Extensions from outer crates go through a trait and one registration (`AutogradMetaFactory`, `Allocator`,
`register_on_first_use`).

**Tests:** promotion, casts and dispatch keys are compared with PyTorch for all pairs. A change of the lock needs the test
that breaks: order, read inside write, two threads in `with_data` (`tests/storage_lock.rs`). Memory in a test may be used
memory, so fill it.
