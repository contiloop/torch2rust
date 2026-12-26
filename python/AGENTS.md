# Python package

**Owns:** the module `torch2rust._C`, the files in `torch2rust/` that name its parts, the stubs, and the generated error table.

**Does not own:** formulas, defaults and checks of layers and optimizers. They are in the Rust crates.

**Must hold**
- Code that computes, waits or takes a lock runs in `exceptions::without_gil`. Nothing asks for the interpreter while it has a
  lock of ours.
- `.py` files only export names, start workers and print. No computation.
- A tensor has one object as long as that exists (`x.grad is x.grad`).
- The state of modules and optimizers is in their Python dictionaries, and Rust keeps no copy.
- Classes that programs inherit from come from `class.rs`, not from `#[pyclass]`.
- Shared memory for workers has no name, so that nothing can stay behind.
- Only the stable interface of CPython 3.10 (abi3).

**Patterns:** `binding!` with PyTorch's signature for functions by hand; codegen writes the others. After adding a name, remove its
entry in `port/pending/`, run `cargo xtask names`, rebuild and run `tools/stubs.py`. Use missing descriptors for absent
methods so that `hasattr` and the coverage check agree. Deferred errors use the reason from `port/later.txt`.
The wheel reads only the embedded table. `add_missing_members` records the classes that need descriptors so the table
does not repeat members for each alias and subclass.

Bindings written by hand go in the family files under `src/functional/` or `src/nn/functional/`.

**Tests:** `cargo xtask python --debug`, then `PYTHONPATH="$PWD/target/python-debug" .venv/bin/python -m pytest python/tests`. They run
each call with both packages. `test_workers.py` covers `fork`, `spawn` and `forkserver`; run it several times after a change of
locks or threads. `examples.py` runs the example programs with only their imports changed.
