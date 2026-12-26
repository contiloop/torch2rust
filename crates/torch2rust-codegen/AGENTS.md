# torch2rust-codegen

**Owns:** reading `native_functions.yaml`, `tags.yaml`, `derivatives.yaml`, choosing operators by family (`src/selection/`), and writing
Rust, C and Python bindings. It corresponds to `torchgen/` and `tools/autograd/`.

**Does not own:** what an operator does. The code that it writes expects names from the crate that includes it; `src/lib.rs`
lists them.

**Must hold**
- The files in `upstream/` are unchanged copies of PyTorch 2.12.1.
- The same input gives the same text. Two operators never get one name; that is an error while compiling.
- The whole yaml is read, not only what is selected, so that a new selection has no surprise.
- Each generated `call` is inside `with_arguments` with all of its tensors, before it reads their keys.
- Formulas are translated from C++ by `src/rust`. An expression that it does not know is an error with the name of the
  operator, never a guess.

**Patterns:** a new language is a module that takes the operators of `Codegen`, as `src/c` does. The header for C is made from
the signatures of the Rust functions.

**Tests:** `torchgen.rs` compares all 2,691 definitions and all derivatives with PyTorch's own torchgen. `tests/fixture` is a
small crate that includes the generated code and runs it.
