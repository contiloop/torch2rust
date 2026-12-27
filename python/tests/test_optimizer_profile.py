# SPDX-License-Identifier: BSD-3-Clause
"""Optimizer step wrappers, hooks, and compatibility with earlier checkpoints."""

import copy
import inspect
from importlib import import_module

import pytest
import torch


def aliases(m):
    mod = import_module(f"{m.__name__}.optim.optimizer")
    hooks = import_module(f"{m.__name__}.utils.hooks")
    assert mod.RemovableHandle is hooks.RemovableHandle
    types = [mod.Args, mod.Kwargs, mod.StateDict, mod.Indices, mod.TensorListList,
             mod.Optimizer.OptimizerPreHook, mod.Optimizer.OptimizerPostHook]
    return [str(t).replace("torch2rust", "torch") for t in types]


def events(m):
    mod = import_module(f"{m.__name__}.optim.optimizer")
    p = m.ones(2)
    opt = m.optim.SGD([p], lr=0.1)
    log = []

    def event(tag):
        def hook(o, args, kwargs):
            log.append((tag, args[0] is o, len(args), sorted(kwargs)))
        return hook

    handles = [mod.register_optimizer_step_pre_hook(event("global pre")),
               mod.register_optimizer_step_post_hook(event("global post"))]
    try:
        opt.step(closure=lambda: log.append("closure"))
        handles.extend([opt.register_step_pre_hook(event("pre")), opt.register_step_post_hook(event("post"))])
        opt.step()

        def custom(self, x, *, factor=2):
            log.append("body")
            return x * factor

        wrapped = mod.Optimizer.profile_hook_step(custom)
        assert wrapped.__wrapped__ is custom
        assert inspect.signature(wrapped) == inspect.signature(custom)
        handles.append(opt.register_step_pre_hook(lambda o, args, kwargs: ((o, args[1] + 1), {"factor": 3})))
        log.append(wrapped(opt, 5, factor=4))
    finally:
        for handle in handles:
            handle.remove()
    opt.step()
    return log


def restore(m, name):
    p = m.ones(2)
    cls = getattr(m.optim, name)
    opt = cls([p])
    opts = opt.state_dict()
    group = opts["param_groups"][0]
    for key in ("fused", "foreach", "capturable", "differentiable", "maximize", "nesterov",
                "decoupled_weight_decay", "amsgrad"):
        group.pop(key, None)
    seen = []

    def mark(o, data):
        seen.append("pre")
        values = {"step": 2, "nested": [m.ones(2, dtype=m.float64)]}
        if name == "NAdam":
            values["mu_product"] = 0.5
        return dict(data, state={0: values})

    opt.register_load_state_dict_pre_hook(mark)
    opt.register_load_state_dict_pre_hook(lambda o, d: seen.append("first"), prepend=True)
    opt.register_load_state_dict_post_hook(lambda o: seen.append("post"))
    opt.register_step_post_hook(lambda *args: seen.append("step"))
    opt.load_state_dict(opts)
    opt.step()
    twin = copy.deepcopy(opt)
    twin.step()
    return seen, list(group), opt.state_dict(), twin.state_dict()


def test_aliases_and_wrapper():
    import torch2rust

    assert aliases(torch) == aliases(torch2rust)
    assert events(torch) == events(torch2rust)


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSprop"])
def test_restore_hooks(name):
    import torch2rust
    from compare import check

    check(restore(torch, name), restore(torch2rust, name))


def custom_step(m):
    log = []

    class Custom(m.optim.Optimizer):
        def step(self, value):
            log.append(("body", value))
            return value

        def _optimizer_step_code(self):
            log.append("profile")

    opt = Custom([m.ones(1)], {})
    opt.register_step_post_hook(lambda *args: log.append("after"))
    opt.__setstate__(opt.__getstate__())
    assert opt.step(7) == 7
    handle = opt.register_step_pre_hook(lambda *args: "bad result")
    try:
        with pytest.raises(RuntimeError) as exc:
            opt.step(8)
        message = str(exc.value).replace(str(Custom.step.__wrapped__), "step")
    finally:
        handle.remove()
    return log, message, Custom.step.hooked, opt._zero_grad_profile_name


def test_custom_step_after_restore():
    import torch2rust

    assert custom_step(torch) == custom_step(torch2rust)
