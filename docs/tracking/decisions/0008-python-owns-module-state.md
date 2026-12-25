# Leave the state of modules to Python

**Situation.** Programs change modules in every way that Python allows: tied weights, replaced layers, entries in
`_parameters`, several base classes, `deepcopy`, `pickle`.

**Decision.** `nn.Module` is a class made by Python's `type()` with methods from Rust, and its state is in Python
dictionaries. A layer lends its attributes to the Rust structure for one call. Optimizers work in the same way.

**Alternatives.** A class of PyO3 around a Rust module has its own memory layout, so two cannot be bases of one class, and
each needs its own `pickle`. A copy of the state in Rust would disagree with Python as soon as a program writes an
attribute.

**Consequences.** Formulas, defaults and checks exist only in Rust. Reading and writing attributes costs more than in
PyTorch. The package for C and that for Python do not share the wrapper around modules.
