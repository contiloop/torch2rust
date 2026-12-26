# torch2rust-nn

**Owns:** `Module`, `Parameter`, `Buffer`, containers, layers, losses, `functional`, `init`, `utils::clip_grad_norm_`. It
corresponds to `torch/nn`.

**Does not own:** the state of modules in Python, which lives in the Python package, or operators.

**Must hold**
- Fields are in the order in which Python registers them, because `state_dict` and `parameters()` follow it.
- A computation is in `functional`. A layer only holds settings and parameters and calls it.
- `to` changes the value of a `Parameter`, never the object.
- `load_state_dict` reports all problems in one error with PyTorch's text.
- Random initial weights use the generator in the order of PyTorch, so one seed gives the same weights.
- Versions (`_version`) and `upgrade_state` let old files load. Batch norm needs it for `num_batches_tracked`.

**Patterns:** `#[derive(Module)]`, `#[module(version = 2)]`, `extra_repr`, `Forward<Input>` with `try_forward`; `forward`
comes with it.

The files in `src/functional/` group functions by operator family.

**Tests:** add the options of a layer to `tests/parity/suites/nn_modules.py`. It compares outputs, gradients, `repr` and
errors on the CPU and on `mps`. `nn_state_dict.py` has whole models and wrong files.
