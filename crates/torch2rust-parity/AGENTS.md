# torch2rust-parity

**Owns:** starting the suites in `tests/parity/suites` with the real PyTorch, storing their results in `target/parity`,
making the same calls in Rust, and comparing. `reference` is a CPU backend with plain loops for the tests of aten and
autograd.

**Does not own:** which calls are made. The suites say that. It is not published, and no released crate may need it.

**Must hold**
- Expected values come from PyTorch on the same machine.
- Integers and `bool` are compared exactly, NaN with NaN, and infinity with its sign.
- A known difference is listed with its reason in `is_known_difference` or `accepts`. `calls.rs` holds those of all devices,
  and a backend adds its own.
- The plain loops are simple enough to be right by reading. They must not share code with the kernels that they check.
- Calls that draw random numbers run one at a time.

Add reference kernels in `src/reference/<family>.rs`. The suites and the Rust tests read the same case names from
`tests/parity/suites/families/<family>.txt`. Cache dependencies include each family module.

**Tests:** a mistake here makes everything green. After a change, break a kernel on purpose and see that a test fails.

CPU-only cases for added types go in `tests/parity/suites/cpu`, with a `cpu` entry in the family's text file.
Include unsupported calls so the comparison checks their exception type. Use `Tolerance::cpu` for tensor results
and `cpu_tolerance` for individual numbers. The latter keeps the existing additional cap.
