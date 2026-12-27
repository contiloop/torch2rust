# torch2rust-optim

**Owns:** `Optimizer`, parameter groups, the state of parameters, `SGD`, `Adam`, `AdamW`. It corresponds to `torch/optim`.

**Does not own:** the loop over the elements. `_fused_sgd_`, `_fused_adam_` and `_fused_adamw_` are operators with kernels in
the backends.

**Must hold**
- `step` records no gradients and raises the version of each parameter that it changes.
- A parameter without `grad` is skipped, also in its step count.
- Adam과 AdamW는 기본 설정에서 스텝 수를 CPU에 보관한다. `fused`나 `capturable` 설정을 복원하면 매개변수와 같은 장치에 둔다.
  장치에서 스텝 수를 읽는 경로에서는 갱신할 텐서와 메모리를 공유하는 스칼라를 먼저 복사한다.
- `state_dict` has numbers in place of parameters, in the order of the groups, as in PyTorch. Loading moves the state to the
  device of the parameter.
- A parameter twice in a group is a `Value` error.

**Patterns:** a new optimizer is a structure with its options, `Algorithm` for it, and a name for `Optimizer<Options>`. On a
GPU, one step sends its commands together.

**Tests:** `optim_steps.py` compares ten steps for combinations of options, `optim_state.py` files in both directions,
`optim_training.py` a hundred steps of a network.
