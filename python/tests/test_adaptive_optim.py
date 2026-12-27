# SPDX-License-Identifier: BSD-3-Clause
"""Dense optimizer updates and two-way checkpoint exchange with PyTorch."""

import inspect
import io
import warnings

import pytest
import torch


OPTIONS = {
    "Adagrad": dict(lr_decay=0.04, initial_accumulator_value=0.2),
    "RMSprop": dict(alpha=0.85, momentum=0.4, centered=True),
    "Adadelta": dict(rho=0.8),
}
MODES = [(name, foreach, False) for name in OPTIONS for foreach in (None, False, True)]
MODES.append(("Adagrad", False, True))


def start(m, name, dtype, foreach, fused):
    params = [m.tensor([0.5, -1.25], dtype=getattr(m, dtype)) for _ in range(2)]
    kwargs = {}
    if foreach is not None:
        kwargs.update(OPTIONS[name], lr=m.tensor(0.03), foreach=foreach, maximize=True, weight_decay=0.02)
    if fused:
        kwargs["fused"] = True
    return params, getattr(m.optim, name)(params, **kwargs)


def advance(m, params, opt, i):
    if i == 4 and isinstance(opt.param_groups[0]["lr"], m.Tensor):
        opt.param_groups[0]["lr"].fill_(0.012)
    for j, p in enumerate(params):
        p.grad = None if j and i % 3 == 0 else m.tensor([0.25 + i / 16, -0.5 + j / 8], dtype=p.dtype)
    opt.step()
    return params, opt.state_dict()


def checkpoint(m, params, opt):
    file = io.BytesIO()
    m.save((params, opt.state_dict()), file)
    return file.getvalue()


def resume(m, name, data, legacy=False):
    params, state = m.load(io.BytesIO(data), weights_only=True)
    if legacy:
        for values in state["state"].values():
            values["step"] = int(values["step"].item())
    opt = getattr(m.optim, name)(params)
    opt.load_state_dict(state)
    return params, opt


@pytest.mark.parametrize("name,foreach,fused", MODES)
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
def test_updates(name, dtype, foreach, fused):
    import torch2rust
    from compare import check

    ref = start(torch, name, dtype, foreach, fused)
    own = start(torch2rust, name, dtype, foreach, fused)
    check(ref[1].state_dict(), own[1].state_dict())
    for i in range(12):
        check(advance(torch, *ref, i), advance(torch2rust, *own, i))
        if i in (5, 8):
            a, b = checkpoint(torch, *ref), checkpoint(torch2rust, *own)
            own = resume(torch2rust, name, a, legacy=i == 8)
            ref = resume(torch, name, b, legacy=i == 8)
            check(ref[1].state_dict(), own[1].state_dict())


def diagnostics(m, name):
    cls = getattr(m.optim, name)
    p = m.tensor([1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cls([p, p])
    errors = []
    cases = [dict(lr=-0.5), dict(eps=-0.5), dict(lr=m.ones(2)), dict(weight_decay=-0.1)]
    cases.extend({key: -0.5} for key in OPTIONS[name] if key != "centered")
    if name == "Adagrad":
        cases.append(dict(fused=True, foreach=True))
    for case in cases:
        try:
            cls([p], **case)
        except Exception as exc:
            errors.append((type(exc).__name__, str(exc)))
        else:
            pytest.fail(f"accepted {case}")
    signature = [(k, v.kind.name, v.default) for k, v in inspect.signature(cls).parameters.items()]
    return signature, [(w.category.__name__, str(w.message)) for w in caught], errors


@pytest.mark.parametrize("name", OPTIONS)
def test_diagnostics(name):
    import torch2rust

    assert diagnostics(torch, name) == diagnostics(torch2rust, name)


def added_group(m):
    first = m.tensor([0.4, 0.5])
    later = m.tensor([0.8, 0.6])
    opt = m.optim.Adagrad([first], initial_accumulator_value=0.25)
    opt.add_param_group({"params": [later], "initial_accumulator_value": 0.75})
    before = list(opt.state_dict()["state"])
    later.grad = m.ones_like(later)
    opt.step()
    return before, later, opt.state_dict()


def test_adagrad_late_group():
    import torch2rust
    from compare import check

    check(added_group(torch), added_group(torch2rust))


def differentiate(m, name):
    x = m.tensor([1.5, -0.5], dtype=m.float64, requires_grad=True)
    p = x.clone()
    grad = m.tensor([0.3, -0.6], dtype=m.float64, requires_grad=True)
    p.grad = grad
    opt = getattr(m.optim, name)([p], differentiable=True, foreach=False, eps=0.1)
    opt.step()
    return p.detach(), m.autograd.grad(p.sum(), (x, grad))


@pytest.mark.parametrize("name", OPTIONS)
def test_differentiable(name):
    import torch2rust
    from compare import check

    check(differentiate(torch, name), differentiate(torch2rust, name))


@pytest.mark.parametrize("name", OPTIONS)
def test_invalid_step_modes(name):
    import torch2rust
    from compare import check

    def run(m, options):
        p = m.tensor([1.0])
        p.grad = m.ones_like(p)
        opt = getattr(m.optim, name)([p], **options)
        with pytest.raises(AssertionError) as error:
            opt.step()
        return str(error.value), p, opt.state_dict()

    cases = [dict(foreach=True, differentiable=True)]
    if name != "Adagrad":
        cases.append(dict(capturable=True))
    for case in cases:
        check(run(torch, case), run(torch2rust, case))


def decay_buffers(m, name, dtype, foreach):
    # With a zero gradient the second step isolates the in-place multiplications.
    p = m.ones(32, dtype=getattr(m, dtype))
    opt = getattr(m.optim, name)([p], foreach=foreach, **OPTIONS[name])
    p.grad = m.ones_like(p)
    opt.step()
    state = opt.state[p]
    keys = ("square_avg", "momentum_buffer" if name == "RMSprop" else "acc_delta")
    for key in keys:
        state[key].copy_(m.tensor([i / 32 for i in range(1, 33)], dtype=p.dtype))
    p.grad = m.zeros_like(p)
    opt.step()
    return [state[key] for key in keys]


@pytest.mark.parametrize("name", ["RMSprop", "Adadelta"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
@pytest.mark.parametrize("foreach", [False, True])
def test_reduced_buffer_decay(name, dtype, foreach):
    import torch2rust
    from compare import check

    expected = decay_buffers(torch, name, dtype, foreach)
    actual = decay_buffers(torch2rust, name, dtype, foreach)
    check(expected, actual, tolerance=(0, 0))
