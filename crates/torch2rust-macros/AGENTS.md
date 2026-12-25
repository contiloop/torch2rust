# torch2rust-macros

**Owns:** `#[derive(Module)]`. It exists twice with different paths, one for programs that use `torch2rust` and one for
`torch2rust-nn`.

**Does not own:** the behaviour of modules, which is in the trait `Module`. The macro only lists the fields.

**Must hold**
- Generated code names everything by full paths, so it works without imports.
- A field whose type cannot be part of a module is an error at that field, not inside of generated code.
- The order of the fields in the structure is the order of the members.

**Tests:** `crates/torch2rust-nn/tests/derive.rs`, `crates/torch2rust/tests/derive.rs`, and examples in the documentation of
the trait that must not compile. The text of a compile error has no test, so read it after a change.
