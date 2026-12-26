# Python package

**Owns:** the module `torch2rust._C`, the files in `torch2rust/` that name its parts, the stubs, and the list of missing names.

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

**Patterns:** `binding!` with PyTorch's signature for functions by hand; codegen writes the others. After a new name: build, run
`tools/missing_names.py`, build again, run `tools/stubs.py`.

Bindings written by hand go in the family files under `src/functional/` or `src/nn/functional/`.

**Tests:** `cargo xtask python --debug`, then `PYTHONPATH="$PWD/target/python-debug" .venv/bin/python -m pytest python/tests`. They run
each call with both packages. `test_workers.py` covers `fork`, `spawn` and `forkserver`; run it several times after a change of
locks or threads. `examples.py` runs the example programs with only their imports changed.
