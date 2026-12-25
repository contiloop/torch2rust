# torch2rust-optim

**Owns:** `Optimizer`, parameter groups, the state of parameters, `SGD`, `Adam`, `AdamW`. It corresponds to `torch/optim`.

**Does not own:** the loop over the elements. `_fused_sgd_`, `_fused_adam_` and `_fused_adamw_` are operators with kernels in
the backends.

**Must hold**
- `step` records no gradients and raises the version of each parameter that it changes.
- A parameter without `grad` is skipped, also in its step count.
- The bias correction is computed in `f64` on every device. `step` in the state is on the CPU.
- `state_dict` has numbers in place of parameters, in the order of the groups, as in PyTorch. Loading moves the state to the
  device of the parameter.
- A parameter twice in a group is a `Value` error.

**Patterns:** a new optimizer is a structure with its options, `Algorithm` for it, and a name for `Optimizer<Options>`. On a
GPU, one step sends its commands together.

**Tests:** `optim_steps.py` compares ten steps for combinations of options, `optim_state.py` files in both directions,
`optim_training.py` a hundred steps of a network.
