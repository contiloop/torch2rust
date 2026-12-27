# SPDX-License-Identifier: BSD-3-Clause
"""Functional optimizer updates on the caller's own tensors."""

import importlib
import os
import subprocess
import sys

import pytest
import torch


def run(m, name, foreach, *, centered=False, momentum=0., fused=False, overflow=False,
        tensor_lr=False, complex_input=False, differentiable=False, device="cpu"):
    file = importlib.import_module(f"{m.__name__}.optim.{name}")
    assert file.Tensor is m.Tensor and file.Optimizer is m.optim.Optimizer
    fn = getattr(file, name)
    p = m.tensor([2., -3.], device=device)
    g = m.tensor([.75, -.25], device=device)
    if complex_input:
        p, g = m.complex(p, g), m.complex(g, p)
    step = m.tensor(0., device=device if fused else "cpu")
    args = [[p], [g], [m.zeros_like(p)]]
    opts = dict(foreach=foreach, weight_decay=.1, maximize=True, eps=1e-5,
                lr=m.tensor(.125) if tensor_lr else .125, has_complex=complex_input,
                differentiable=differentiable)
    if name == "rmsprop":
        args.extend([[m.zeros_like(p)] if centered else [], [m.zeros_like(p)] if momentum else []])
        opts.update(alpha=.8, momentum=momentum, centered=centered)
    elif name == "adadelta":
        args.append([m.zeros_like(p)])
        opts.update(rho=.75)
    else:
        opts.update(lr_decay=.25, fused=fused)
        if fused:
            opts.update(grad_scale=m.tensor(2.), found_inf=m.tensor(float(overflow)))
    args.append([step])
    history = []
    for _ in range(3):
        assert fn(*args, **opts) is None
        history.append([v.clone() for group in args for v in group])
    with pytest.raises(RuntimeError):
        fn(*args[:-1], [1], **opts)
    return history


CASES = [(name, foreach, {}) for name in ("adagrad", "adadelta", "rmsprop")
         for foreach in (None, False, True)]
CASES += [("rmsprop", flag, dict(centered=c, momentum=m))
          for flag in (False, True) for c, m in ((True, 0.), (False, .5), (True, .5))]
CASES += [("adagrad", None, dict(fused=True, overflow=flag)) for flag in (False, True)]
CASES += [(name, False, opts) for name in ("adagrad", "adadelta", "rmsprop")
          for opts in (dict(tensor_lr=True), dict(complex_input=True), dict(differentiable=True))]


@pytest.mark.parametrize("name,foreach,opts", CASES)
def test_function(name, foreach, opts):
    import torch2rust
    from compare import check

    check(run(torch, name, foreach, **opts), run(torch2rust, name, foreach, **opts))


def shared(m):
    p = m.nn.Parameter(m.ones(3))
    opt = m.optim.Adagrad([p], initial_accumulator_value=.25)
    acc = opt.state[p]["sum"]
    view = acc[1:]
    assert opt.share_memory() is None
    assert opt.share_memory() is None
    assert acc is opt.state[p]["sum"]
    pid = os.fork()
    if pid == 0:
        try:
            acc.add_(2)
            opt.state[p]["step"].add_(1)
        except BaseException:
            os._exit(1)
        os._exit(0)
    assert os.waitpid(pid, 0)[1] == 0
    return acc.tolist(), view.tolist(), opt.state[p]["step"].item()


def test_share_memory():
    # Start a fresh interpreter before forking, away from the test runner's threads.
    def probe(name):
        return subprocess.check_output([sys.executable, __file__, name], timeout=30)

    assert probe("torch") == probe("torch2rust")


@pytest.mark.parametrize("name", ["adagrad", "adadelta", "rmsprop"])
@pytest.mark.parametrize("foreach", [False, True])
def test_mps_function(name, foreach):
    import torch2rust
    from compare import both_have_mps, check

    if not both_have_mps():
        pytest.skip("MPS required in both libraries")
    check(run(torch, name, foreach, device="mps"), run(torch2rust, name, foreach, device="mps"))



def test_exported_accumulator_stays_pinned():
    # A live ndarray retains the original address. Never detach it from the owner.
    import torch2rust as m

    p = m.nn.Parameter(m.ones(3))
    opt = m.optim.Adagrad([p])
    acc = opt.state[p]["sum"]
    view = acc.numpy()
    with pytest.raises(RuntimeError, match="non-resizable"):
        opt.share_memory()
    acc.add_(2)
    assert view.tolist() == acc.tolist()


if __name__ == "__main__":
    print(shared(importlib.import_module(sys.argv[1])))
