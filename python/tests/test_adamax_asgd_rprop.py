# SPDX-License-Identifier: BSD-3-Clause
"""Compare complete optimizer states before and after exchanging checkpoints."""

import inspect
import io
import warnings

import pytest
import torch


OPTIONS = {
    "NAdam": dict(betas=(0.81, 0.93), eps=0.002, weight_decay=0.02, momentum_decay=0.03, decoupled_weight_decay=True),
    "RAdam": dict(betas=(0.81, 0.93), eps=0.002, weight_decay=0.02, decoupled_weight_decay=True),
    "Adamax": dict(betas=(0.81, 0.93), eps=0.002, weight_decay=0.02),
    "ASGD": dict(lambd=0.04, alpha=0.6, t0=2.0, weight_decay=0.02),
    "Rprop": dict(etas=(0.4, 1.3), step_sizes=(0.008, 0.04)),
}


def start(m, name, dtype, foreach, checkpoint=None, legacy=False):
    cls = getattr(m.optim, name)
    if checkpoint is None:
        params = [m.tensor([0.5, -1.25], dtype=getattr(m, dtype)) for _ in range(2)]
        opt = cls([params[0]], foreach=foreach)
        opt.add_param_group(dict(params=[params[1]], maximize=True, lr=m.tensor(0.03), **OPTIONS[name]))
    else:
        params, state = m.load(io.BytesIO(checkpoint), weights_only=True)
        if legacy:
            for values in state["state"].values():
                for key in ("step", "eta", "mu", "mu_product"):
                    if key in values:
                        values[key] = values[key].item()
        opt = cls([dict(params=[p]) for p in params])
        opt.load_state_dict(state)
    return params, opt


def advance(m, params, opt, i):
    if i == 4:
        opt.param_groups[1]["lr"].fill_(0.012)
    for j, p in enumerate(params):
        p.grad = None if j and i % 5 == 0 else m.tensor(
            [(-1) ** (i // 3) * (0.25 + i / 16), -0.5 if i % 4 else 0.0], dtype=p.dtype
        )
    opt.step()
    return params, opt.state_dict()


def save(m, params, opt):
    f = io.BytesIO()
    m.save((params, opt.state_dict()), f)
    return f.getvalue()


@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("dtype", ["float32", "float64", "float16", "bfloat16"])
@pytest.mark.parametrize("foreach", [None, False, True])
def test_steps(name, dtype, foreach):
    import torch2rust
    from compare import check

    args = name, dtype, foreach
    ref, own = start(torch, *args), start(torch2rust, *args)
    check(ref[1].state_dict(), own[1].state_dict())
    for i in range(12):
        check(advance(torch, *ref, i), advance(torch2rust, *own, i))
        if i in (5, 8):
            a, b = save(torch, *ref), save(torch2rust, *own)
            ref = start(torch, *args, b, i == 8)
            own = start(torch2rust, *args, a, i == 8)
            check(ref[1].state_dict(), own[1].state_dict())


def diagnostics(m, name):
    cls = getattr(m.optim, name)
    p = m.tensor([1.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cls([p, p])
    invalid = [dict(lr=-0.2), dict(lr=m.ones(2))]
    if name == "Rprop":
        invalid.append(dict(etas=(1.0, 1.1)))
    else:
        invalid.append(dict(weight_decay=-0.1))
    if name in ("Adamax", "NAdam", "RAdam"):
        invalid.extend([dict(eps=-0.2), dict(betas=(0.9, 1.0)), dict(betas=(-0.1, 0.9))])
    if name == "NAdam":
        invalid.append(dict(momentum_decay=-0.1))
    errors = []
    for kwargs in invalid:
        with pytest.raises(ValueError) as exc:
            cls([p], **kwargs)
        errors.append(str(exc.value))
    signature = [(k, v.kind.name, v.default) for k, v in inspect.signature(cls).parameters.items()]
    return signature, cls([p]).defaults, errors, [
        (w.category.__name__, str(w.message)) for w in caught
    ]


@pytest.mark.parametrize("name", OPTIONS)
def test_diagnostics(name):
    import torch2rust

    assert diagnostics(torch, name) == diagnostics(torch2rust, name)


def invalid_mode(m, name, options):
    p = m.ones(2)
    p.grad = m.ones_like(p)
    opt = getattr(m.optim, name)([p], **options)
    with pytest.raises(AssertionError) as exc:
        opt.step()
    return str(exc.value), p, opt.state_dict()


@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("options", [dict(capturable=True), dict(capturable=True, foreach=True),
                                     dict(foreach=True, differentiable=True)])
def test_modes(name, options):
    import torch2rust
    from compare import check

    check(invalid_mode(torch, name, options), invalid_mode(torch2rust, name, options))


def differentiate(m, name):
    x = m.tensor([1.5, -0.5], dtype=m.float64, requires_grad=True)
    p = x.clone()
    g = m.tensor([0.3, -0.6], dtype=m.float64, requires_grad=True)
    p.grad = g
    opt = getattr(m.optim, name)([p], differentiable=True, foreach=False, **OPTIONS[name])
    opt.step()
    return p.detach(), m.autograd.grad(p.sum(), (x, g))


@pytest.mark.parametrize("name", OPTIONS)
def test_differentiable(name):
    import torch2rust
    from compare import check

    check(differentiate(torch, name), differentiate(torch2rust, name))


def functional(m, name, foreach):
    from importlib import import_module

    module = import_module(f"{m.__name__}.optim.{name.lower()}")
    assert module.Optimizer is m.optim.Optimizer and module.Tensor is m.Tensor
    fn = getattr(module, name.lower())
    p = m.tensor([0.5, -1.25])
    p.grad = m.ones_like(p)
    opt = getattr(module, name)([p], **OPTIONS[name])
    opt.step()
    state = opt.state[p]
    options = OPTIONS[name].copy()
    if name in ("Adamax", "NAdam", "RAdam"):
        keys = ["exp_avg", "exp_inf" if name == "Adamax" else "exp_avg_sq"]
        if name == "NAdam":
            keys.append("mu_product")
        options["beta1"], options["beta2"] = options.pop("betas")
        options["lr"] = opt.defaults["lr"]
    elif name == "ASGD":
        keys = ["ax", "mu", "eta"]
        options["lr"] = opt.defaults["lr"]
    else:
        keys = ["prev", "step_size"]
        options["etaminus"], options["etaplus"] = options.pop("etas")
        options["step_size_min"], options["step_size_max"] = options.pop("step_sizes")
    buffers = [[state[key]] for key in keys]
    for i in range(12):
        grad = m.tensor([(-1) ** (i // 3) * 0.25, -0.125 * i])
        assert fn([p], [grad], *buffers, [state["step"]], foreach=foreach, **options) is None
    return p, state, p.grad


@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("foreach", [False, True])
def test_functional(name, foreach):
    import torch2rust
    from compare import check

    check(functional(torch, name, foreach), functional(torch2rust, name, foreach))


def empty_group(m, name):
    p = m.ones(1)
    opt = getattr(m.optim, name)([p], foreach=True, differentiable=True)
    try:
        opt.step()
    except AssertionError as exc:
        return str(exc), opt.state_dict()
    return None, opt.state_dict()


@pytest.mark.parametrize("name", OPTIONS)
def test_empty_group(name):
    import torch2rust
    from compare import check

    check(empty_group(torch, name), empty_group(torch2rust, name))


def complex_updates(m, name, foreach):
    p = m.tensor([0.5 + 0.75j, -1.25 - 0.5j], dtype=m.complex128)
    opt = getattr(m.optim, name)([p], foreach=foreach, **OPTIONS[name])
    for i in range(12):
        p.grad = m.tensor([0.25 + (-1) ** (i // 3) * 0.125j, -0.125 * i + 0.5j], dtype=p.dtype)
        opt.step()
    return m.view_as_real(p), {k: m.view_as_real(v) if v.is_complex() else v for k, v in opt.state[p].items()}


@pytest.mark.parametrize("name", OPTIONS)
@pytest.mark.parametrize("foreach", [False, True])
def test_complex(name, foreach):
    import torch2rust
    from compare import check

    check(complex_updates(torch, name, foreach), complex_updates(torch2rust, name, foreach))


@pytest.mark.parametrize("name", ["NAdam", "RAdam"])
@pytest.mark.parametrize("foreach", [False, True])
def test_capturable_cuda(name, foreach):
    import torch2rust
    from compare import check

    if not torch.cuda.is_available() or not torch2rust.cuda.is_available():
        pytest.skip("CUDA required in both libraries")

    def run(m):
        p = m.tensor([0.5, -1.25], device="cuda")
        lr = m.tensor(0.03, device="cuda")
        opt = getattr(m.optim, name)([p], lr=lr, capturable=True, foreach=foreach,
                                    maximize=True, **OPTIONS[name])
        for i in range(12):
            if i == 4:
                lr.fill_(0.012)
            p.grad = m.tensor([0.25 + i / 16, -0.5], device="cuda")
            opt.step()
            yield p, opt.state[p]

    for ref, own in zip(run(torch), run(torch2rust), strict=True):
        check(ref, own)


def invalid_scalars(m, name, key):
    from importlib import import_module

    fn = getattr(import_module(f"{m.__name__}.optim.{name.lower()}"), name.lower())
    kwargs = OPTIONS[name].copy()
    kwargs["beta1"], kwargs["beta2"] = kwargs.pop("betas")
    kwargs["lr"] = 0.01
    kwargs["state_steps"] = [m.tensor(0.0)]
    if name == "NAdam":
        kwargs["mu_products"] = [m.tensor(1.0)]
    kwargs[key] = [0]
    with pytest.raises(RuntimeError) as exc:
        fn([m.ones(2)], [m.ones(2)], [m.zeros(2)], [m.zeros(2)], **kwargs)
    return str(exc.value)


@pytest.mark.parametrize("name,key", [
    ("NAdam", "mu_products"), ("NAdam", "state_steps"), ("RAdam", "state_steps"),
])
def test_invalid_scalars(name, key):
    import torch2rust

    assert invalid_scalars(torch, name, key) == invalid_scalars(torch2rust, name, key)
