# Port PyTorch file by file

**Situation.** Rust has frameworks of its own, such as Burn and Candle, and bindings to libtorch (tch-rs). None behaves
like PyTorch in views, changes in place, errors and random numbers, which programs rely on.

**Decision.** Each file of PyTorch 2.12.1 becomes a Rust file with the same name and place, and `port/map.csv` lists the
state of all 7,685. The Python side of PyTorch decides names and defaults, because it is what people know. Execution is
eager.

**Alternatives.** A new framework with PyTorch's names would have been smaller, but nobody could say whether it is complete
or right, except by trying programs. A lazy engine would join more operators on a GPU, but errors would appear later than
in PyTorch, and that breaks code that catches them.

**Consequences.** Every behaviour has an answer that can be looked up and tested. The structure of PyTorch stays, also where
Rust would do it another way. The version is fixed: following PyTorch 2.13 means comparing two versions of the original
and changing the files concerned.
