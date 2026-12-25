# torch2rust-capi

**Owns:** the functions for C, the header `include/torch2rust.h`, `abi.txt`, and the README of the archive for C.

**Does not own:** the names of operators and their arguments, which codegen makes from the yaml.

**Must hold**
- No panic crosses to C. Each function goes through the wrapper in `error.rs`, which also enters the gate for `fork`.
- After an error, results are NULL or 0.
- No function takes over an argument, and each pointer that is given has one function that frees it.
- A required pointer that is NULL, a negative length and an unknown constant are errors.
- A declaration in `abi.txt` that changes or disappears needs a higher `T2R_ABI_VERSION`. `cargo xtask header` refuses it
  otherwise.
- The header is generated. Change the Rust function or its comment.

**Patterns:** functions that change a tensor in place return only the status. More than about three optional settings are in a
structure with an `_init` function, and NULL means the defaults.

**Tests:** C code compiled against the header makes the calls of `aten_ops` and `capi_ops`. `tests/programs` has whole
programs, which run with AddressSanitizer and a check for leaks. `programs.rs` runs the commands of the header.
