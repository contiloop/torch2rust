# SPDX-License-Identifier: BSD-3-Clause
"""``torch.optim``: the suites of ``torch2rust-optim`` from Python, checkpoints that go from one module to the
other, and what programs do with an optimizer besides."""

import copy
import importlib
import inspect
import io
import pickle

import pytest
import torch
import torch2rust
from compare import MODULES, check, same, to_torch
from rewrite import load
from suite import compare_all, pairs


def test_steps():
    compare_all("optim_steps", lambda case: case.name == "data")


def test_training():
    """Gradients of the first step, and the losses of 100 steps."""
    for expected, actual in list(pairs("optim_training"))[1:]:
        (*grads, losses), (*our_grads, our_losses) = expected.run(), actual.run()
        check(grads, our_grads)
        check(losses, our_losses, tolerance=(1e-3, 0))


STATE = "tests/parity/suites/optim_state.py"


@pytest.mark.parametrize("number", range(7))
def test_checkpoints(number):
    """A training goes on with the same losses, whichever module began it and whichever saved it."""
    suites = [load(STATE, module) for module in MODULES]

    def begin(suite):
        model, optimizer = suite.training(number, 1)
        suite.go_on(model, optimizer)
        file = io.BytesIO()
        suite.torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict()}, file)
        return model, optimizer, file.getvalue()

    begun = [begin(suite) for suite in suites]
    (expected_optimizer, optimizer) = (optimizer.state_dict() for _, optimizer, _ in begun)
    check(expected_optimizer, optimizer)
    assert repr(begun[0][1]) == repr(begun[1][1])
    expected = suites[0].go_on(*begun[0][:2])
    check(expected, suites[1].go_on(*begun[1][:2]))
    for suite in suites:
        for _, _, file in begun:
            saved = suite.torch.load(io.BytesIO(file), weights_only=True)
            model, optimizer = suite.training(number, 2)
            own = {id(p) for group in optimizer.param_groups for p in group["params"]}
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            assert {id(p) for p in optimizer.state} <= own == {id(p) for p in model.parameters()}
            results = suite.go_on(model, optimizer)
            for theirs, ours in zip(expected, results):
                torch.testing.assert_close(to_torch(ours), theirs)


def required(m):
    # PyTorch takes the module out of `torch.optim` again, but `from torch.optim.optimizer import required` works.
    return importlib.import_module(f"{m.__name__}.optim.optimizer").required


def parameters(m):
    m.manual_seed(1)
    return [m.nn.Parameter(m.randn(3, 2)), m.nn.Parameter(m.randn(4))]


def fill(params):
    for i, p in enumerate(params):
        p.grad = p.detach() * (i + 1) + 0.5


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_signature(name):
    """Programs ask ``"fused" in inspect.signature(torch.optim.AdamW).parameters``."""

    def signature(m):
        params = inspect.signature(getattr(m.optim, name)).parameters
        return sorted((p.name, str(p.kind), p.default) for p in params.values() if p.default is not p.empty)

    same(signature, works=True)


def test_groups_that_programs_change():
    def run(m):
        first, second = parameters(m)
        optimizer = m.optim.SGD([{"params": first, "lr": 0.5}, {"params": [second], "name": "second"}], momentum=0.9)
        for step in range(4):
            fill([first, second])
            optimizer.step()
            for group in optimizer.param_groups:
                group["lr"] *= 0.5
            if step == 1:
                optimizer.param_groups[1]["weight_decay"] = 1
                optimizer.param_groups[0]["maximize"] = True
        assert optimizer.state[first]["momentum_buffer"].shape == first.shape
        assert first in optimizer.state and optimizer.param_groups[0]["params"][0] is first
        more = m.nn.Parameter(m.ones(2))
        optimizer.add_param_group({"params": more, "nesterov": True})
        fill([more])
        optimizer.step()
        saved = optimizer.state_dict()
        return repr(optimizer), optimizer.defaults, saved, [first.detach(), second.detach(), more.detach()]

    same(run, works=True)


@pytest.mark.parametrize(
    "make",
    [
        lambda m, p: m.optim.SGD([]),
        lambda m, p: m.optim.SGD(p[0]),
        lambda m, p: m.optim.SGD(3),
        lambda m, p: m.optim.SGD([1.0]),
        lambda m, p: m.optim.SGD({p[0]}),
        lambda m, p: m.optim.SGD([{"params": {p[0]}}]),
        lambda m, p: m.optim.SGD([{"lr": 1.0}]),
        lambda m, p: m.optim.SGD([p[0] * 2]),
        lambda m, p: m.optim.SGD([{"params": p}, {"params": [p[0]]}]),
        lambda m, p: m.optim.SGD([("a", p[0]), p[1]]),
        lambda m, p: m.optim.SGD([{"params": [("a", p[0])]}, {"params": [p[1]]}]),
        lambda m, p: m.optim.SGD(p, 0.1, 0.9, 0, 0, False, True),
        lambda m, p: m.optim.SGD(p, momentun=0.9),
        lambda m, p: m.optim.SGD(p, lr="fast"),
        lambda m, p: m.optim.Adam(p, betas=(0.9, 1.0)),
        lambda m, p: m.optim.Adam(p, betas=0.9),
        lambda m, p: m.optim.Optimizer(p, {}).step(),
        lambda m, p: m.optim.Optimizer(p, {"lr": required(m)}),
        lambda m, p: m.optim.SGD(p).load_state_dict(m.optim.SGD(p[:1]).state_dict()),
        lambda m, p: m.optim.SGD(p).load_state_dict({}),
        lambda m, p: m.optim.Adam(p).step(1, 2),
    ],
)
def test_errors(make):
    same(lambda m: type(make(m, parameters(m))).__name__)


@pytest.mark.parametrize("option", ["capturable", "differentiable"])
def test_options_of_later_stages(option):
    with pytest.raises(NotImplementedError, match=option):
        torch2rust.optim.Adam(parameters(torch2rust), **{option: True})


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
@pytest.mark.parametrize("mode", ["default", "foreach", "fused"])
def test_tensor_as_learning_rate(name, mode):
    def run(m):
        p = m.nn.Parameter(m.ones(3, dtype=m.float64))
        lr = m.tensor(0.125, dtype=m.float64)
        options = {} if mode == "default" else {mode: True}
        opt = getattr(m.optim, name)([p], lr=lr, **options)
        sched = m.optim.lr_scheduler.StepLR(opt, 2, gamma=0.5)
        results = []
        for _ in range(4):
            p.grad = p.detach() * 0.25
            opt.step()
            sched.step()
            assert opt.param_groups[0]["lr"] is lr
            results.append((p.detach().clone(), lr.clone(), sched.get_last_lr()))
        return results, opt.state_dict()

    same(run, works=name == "SGD" or mode != "foreach")


@pytest.mark.parametrize("name", ["SGD", "Adam", "AdamW"])
def test_invalid_tensor_lr(name):
    same(lambda m: getattr(m.optim, name)(parameters(m), lr=m.ones(2)))


@pytest.mark.parametrize("tensor_lr", [False, True])
@pytest.mark.parametrize("skip", [False, True])
def test_fused_adagrad(tensor_lr, skip):
    def run(m):
        params = [m.tensor([1.0, -2.0]), m.tensor([0.25])]
        grads = [p * 0.25 for p in params]
        sums = [m.ones_like(p) for p in params]
        steps = [m.tensor(2.0), m.tensor(4.0)]
        m._fused_adagrad_(
            params, grads, sums, steps, lr=m.tensor(0.125) if tensor_lr else 0.125,
            lr_decay=0.1, weight_decay=0.01, eps=1e-8, maximize=True,
            grad_scale=m.tensor(2.0), found_inf=m.tensor(float(skip)),
        )
        return params, grads, sums, steps

    same(run, works=True)


def test_foreach_optimizer_updates():
    def run(m):
        params = [m.tensor([1.0, -2.0]), m.tensor([0.25])]
        grads = m._foreach_mul(params, [0.125, 0.25])
        sums = [m.ones_like(p) for p in params]
        m._foreach_addcmul_(sums, grads, grads, value=0.5)
        denom = m._foreach_sqrt(sums)
        m._foreach_add_(denom, 1e-6)
        m._foreach_addcdiv_(params, grads, denom, value=-0.01)
        return params, grads, sums, denom

    same(run, works=True)


def test_closure():
    def run(m):
        (p, _), calls = parameters(m), []
        optimizer = m.optim.Adam([p], lr=0.1)

        def closure():
            calls.append(m.is_grad_enabled())
            optimizer.zero_grad()
            loss = p.square().sum()
            loss.backward()
            return loss

        with m.no_grad():
            losses = [optimizer.step(closure).item(), optimizer.step(closure=closure).item()]
        assert optimizer.step() is None
        return calls, losses, p.detach()

    same(run, works=True)


def test_zero_grad():
    def run(m):
        params = parameters(m)
        fill(params)
        optimizer = m.optim.SGD(params)
        grad = params[0].grad
        optimizer.zero_grad(set_to_none=False)
        assert params[0].grad is grad
        zeros = grad.tolist()
        optimizer.zero_grad()
        return zeros, [p.grad for p in params]

    same(run, works=True)


class Lion:
    """An optimizer as people write them."""

    @staticmethod
    def of(m):
        class Lion(m.optim.Optimizer):
            def __init__(self, params, lr=required(m), betas=(0.9, 0.99), weight_decay=0.0):
                if lr is not required(m) and lr <= 0.0:
                    raise ValueError(f"Invalid learning rate: {lr}")
                super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

            @m.no_grad()
            def step(self, closure=None):
                loss = None
                if closure is not None:
                    with m.enable_grad():
                        loss = closure()
                for group in self.param_groups:
                    beta1, beta2 = group["betas"]
                    for p in group["params"]:
                        if p.grad is None:
                            continue
                        state = self.state[p]
                        if len(state) == 0:
                            state["exp_avg"] = m.zeros_like(p)
                            state["count"] = 0
                        state["count"] += 1
                        p.mul_(1 - group["lr"] * group["weight_decay"])
                        update = state["exp_avg"].mul(beta1).add(p.grad, alpha=1 - beta1).sign_()
                        p.add_(update, alpha=-group["lr"])
                        state["exp_avg"].mul_(beta2).add_(p.grad, alpha=1 - beta2)
                return loss

        return Lion


def test_own_optimizer():
    def run(m):
        params, log = parameters(m), []
        optimizer = Lion.of(m)(params, lr=0.01, weight_decay=0.1)
        first = optimizer.register_step_pre_hook(lambda o, args, kwargs: log.append(("before", len(args), kwargs)))
        optimizer.register_step_post_hook(lambda o, args, kwargs: log.append(("after", type(o).__name__)))
        for step in range(3):
            fill(params)
            optimizer.step()
            if step == 1:
                first.remove()
        saved = optimizer.state_dict()
        twin = Lion.of(m)(params, lr=1.0)
        twin.load_state_dict(saved)
        fill(params)
        twin.step()
        return log, repr(twin), twin.state_dict(), [p.detach() for p in params]

    same(run, works=True)
    same(lambda m: Lion.of(m)(parameters(m)))


def test_hooks():
    def run(m):
        params, log = parameters(m), []
        fill(params)
        optimizer = m.optim.SGD(params, lr=0.1)
        optimizer.register_step_pre_hook(lambda o, args, kwargs: log.append(("pre", len(args), kwargs)))
        optimizer.register_step_post_hook(lambda o, args, kwargs: log.append(("post", len(args), kwargs)))
        optimizer.step()
        optimizer.step(lambda: None)
        optimizer.register_state_dict_pre_hook(lambda o: log.append("saving"))
        optimizer.register_state_dict_post_hook(lambda o, state: {**state, "more": 1})
        optimizer.register_load_state_dict_pre_hook(lambda o, state: log.append(sorted(state)))
        optimizer.register_load_state_dict_post_hook(lambda o: log.append("loaded"))
        optimizer.load_state_dict(optimizer.state_dict())
        return log

    same(run, works=True)


def test_copies():
    def run(m):
        params = parameters(m)
        optimizer = m.optim.AdamW(params, lr=0.1)
        fill(params)
        optimizer.step()
        results = []
        for twin in (copy.deepcopy(optimizer), pickle.loads(pickle.dumps(optimizer))):
            own = twin.param_groups[0]["params"]
            assert own[0] is not params[0] and list(twin.state)[0] is own[0]
            fill(own)
            twin.step()
            results += [repr(twin), [p.detach() for p in own], [s["step"].item() for s in twin.state.values()]]
        assert isinstance(optimizer, m.optim.Adam) and isinstance(optimizer, m.optim.Optimizer)
        return results

    same(run, works=True)


def test_state_of_old_files():
    """The number of steps was a number once, and there were fewer options."""

    def run(m):
        params = parameters(m)
        optimizer = m.optim.Adam(params)
        fill(params)
        optimizer.step()
        saved = optimizer.state_dict()
        for state in saved["state"].values():
            state["step"] = 1
        for name in ("amsgrad", "maximize", "foreach", "capturable", "differentiable", "fused", "decoupled_weight_decay"):
            del saved["param_groups"][0][name]
        optimizer = m.optim.Adam(params)
        optimizer.load_state_dict(saved)
        fill(params)
        optimizer.step()
        steps = [state["step"].item() for state in optimizer.state.values()]
        return steps, sorted(optimizer.param_groups[0]), [p.detach() for p in params]

    same(run, works=True)


def test_moving_the_model():
    """A parameter is the same object after ``to``, so an optimizer from before goes on with it."""

    def run(m):
        model = m.nn.Linear(2, 2)
        optimizer = m.optim.SGD(model.parameters(), lr=0.1)
        weight = model.weight
        model.double()
        assert model.weight is weight and weight.dtype == m.float64
        fill(model.parameters())
        before = weight.detach().clone()
        optimizer.step()
        return (weight.detach() - before).abs().sum().item() > 0

    same(run, works=True)


@pytest.mark.parametrize("name", ["Adam", "AdamW"])
def test_foreach_tensor_lr_after_group_edit(name):
    def run(m):
        p = m.nn.Parameter(m.ones(1))
        cls = getattr(m.optim, name)
        lr = m.tensor(0.125)
        with pytest.raises(ValueError) as init_error:
            cls([p], lr=lr, foreach=True)
        opt = cls([p], lr=0.125, foreach=True)
        opt.param_groups[0]["lr"] = lr
        opt.step()
        p.grad = m.ones_like(p)
        with pytest.raises(RuntimeError) as step_error:
            opt.step()
        return str(init_error.value), str(step_error.value)

    same(run, works=True)
