# SPDX-License-Identifier: BSD-3-Clause
"""Gradients, hooks, contexts, and the one object that a tensor has."""

import gc
import threading
import weakref

import pytest
import torch
import torch2rust
from compare import same


def test_backward_and_grad(m):
    x = m.tensor([1.0, 2.0], requires_grad=True)
    y = (x * x).sum()
    assert y.requires_grad and not y.is_leaf and y.grad_fn.name() == "SumBackward0"
    y.backward()
    assert x.grad.tolist() == [2.0, 4.0]
    (x * 3).backward(m.ones(2))
    assert x.grad.tolist() == [5.0, 7.0]
    x.grad = None
    assert x.grad is None
    x.grad = m.ones(2)
    assert x.grad.tolist() == [1.0, 1.0]


ERRORS = [
    lambda m, x: (x * 2).backward(),
    lambda m, x: x.detach().sum().backward(),
    lambda m, x: setattr(x, "grad", m.ones(3)),
    lambda m, x: setattr(x, "grad", 5),
    lambda m, x: setattr(x, "grad", x),
    lambda m, x: setattr(x, "grad", m.ones(2, dtype=m.float64)),
    lambda m, x: setattr(x * 2, "requires_grad", False),
    lambda m, x: setattr(x, "requires_grad", 1),
    lambda m, x: setattr(m.ones(2, dtype=m.int64), "requires_grad", True),
    lambda m, x: setattr(x, "data", 5),
    lambda m, x: x.add_(1),
    lambda m, x: x.detach().register_hook(print),
    lambda m, x: x.detach().retain_grad(),
    lambda m, x: x.numpy(),
    lambda m, x: x.sum().backward(inputs=[]),
    lambda m, x: m.autograd.grad(x.sum(), m.ones(1, requires_grad=True)),
    lambda m, x: m.autograd.grad(x.sum(), m.ones(1, requires_grad=True), allow_unused=True),
    lambda m, x: m.autograd.grad(x.sum(), m.ones(1, requires_grad=True), materialize_grads=True),
    lambda m, x: m.autograd.grad(x.sum(), x),
    lambda m, x: m.autograd.grad([x.sum(), (x * x).sum()], [x]),
    lambda m, x: m.autograd.grad(x * 2, x, grad_outputs=m.ones(2)),
    lambda m, x: m.autograd.grad(outputs=x.sum(), inputs=[x], create_graph=True),
    lambda m, x: m.autograd.grad(x.sum(), 5),
    lambda m, x: m.autograd.backward([x.sum()]),
    lambda m, x: m.autograd.backward(x * 2, grad_tensors=[m.ones(2)]),
    lambda m, x: m.autograd.backward(x * 2, [m.ones(2)], True),
]


@pytest.mark.parametrize("i", range(len(ERRORS)))
def test_calls(i):
    same(lambda m: ERRORS[i](m, m.tensor([1.0, 2.0], requires_grad=True)))


def test_a_second_pass_needs_the_graph(m):
    x = m.ones(2, requires_grad=True)
    y = (x * x).sum()
    y.backward(retain_graph=True)
    y.backward()
    with pytest.raises(RuntimeError, match="second time"):
        y.backward()


def test_second_derivatives(m):
    x = m.tensor(3.0, requires_grad=True)
    (first,) = m.autograd.grad(x**3, x, create_graph=True)
    (second,) = m.autograd.grad(first, x)
    assert (first.item(), second.item()) == (27.0, 18.0)


def test_a_changed_value_is_noticed(m):
    x = m.ones(2, requires_grad=True)
    y = x * 2
    z = (y * y).sum()
    y.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        z.backward()


def test_grad_fn(m):
    x = m.ones(2, requires_grad=True)
    y = x * 2
    node = y.grad_fn
    assert node is y.grad_fn and type(node).__name__ == "MulBackward0"
    assert repr(node).startswith("<MulBackward0 object at 0x")
    ((leaf, number), other) = node.next_functions
    assert leaf.name().endswith("AccumulateGrad") and leaf.variable is x and number == 0 and other == (None, 0)
    assert x.grad_fn is None and isinstance(node, m.autograd.graph.Node)
    assert node._sequence_nr() < (x * 2).grad_fn._sequence_nr()


def test_a_new_tensor_has_no_history():
    """The functions that make tensors do not record where their arguments come from."""
    makers = [
        lambda m: m.linspace(m.tensor(0.0, requires_grad=True), 1.0, 3),
        lambda m: m.ones_like(m.ones(2, requires_grad=True)),
    ]
    for make in makers:
        same(make)


# --- One object for each tensor


def test_identity(m):
    x = m.ones(2, requires_grad=True)
    (x * 2).sum().backward()
    assert x.grad is x.grad
    x.grad.mark = "mine"
    gc.collect()
    assert x.grad.mark == "mine"
    grad = x.grad
    del grad
    assert x.grad.mark == "mine"
    view = x[0:1]
    assert view._base is x
    state = {x: 1}
    assert state[view._base] == 1


def test_the_class_survives(m):
    class Mine(m.Tensor):
        pass

    owner = m.ones(2, requires_grad=True)
    owner.grad = m.ones(2).as_subclass(Mine)
    gc.collect()
    assert type(owner.grad) is Mine
    parameter = m.nn.Parameter(m.ones(2))
    view = parameter.view(2)
    del parameter
    gc.collect()
    assert isinstance(view._base, m.nn.Parameter) and type(view) is m.Tensor
    assert view._base.requires_grad


def test_memory_goes_with_the_last_reference(m):
    x = m.ones(2)
    gone = weakref.ref(x)
    del x
    assert gone() is None


def test_circles_are_collected(m):
    def make(kind):
        x = m.ones(2, requires_grad=True)
        if kind == "attribute":
            x.me = [x]
        elif kind == "hook":
            x.register_hook(lambda grad: x)
        elif kind == "hook of a result":
            y = x * 2
            y.register_hook(lambda grad: y)
            return weakref.ref(y)
        elif kind == "attribute of the gradient":
            (x * 2).sum().backward()
        return weakref.ref(x)

    kinds = ["attribute", "hook", "attribute of the gradient"]
    if m is torch2rust:
        kinds.append("hook of a result")  # PyTorch keeps this one forever.
    for kind in kinds:
        gone = make(kind)
        gc.collect()
        assert gone() is None, kind


def test_a_tensor_in_use_keeps_its_hooks(m):
    """The collector must not take the hooks of a tensor that only a graph still has."""
    seen = []
    x = m.ones(2, requires_grad=True)
    y = x * 2
    y.register_hook(lambda grad: seen.append((grad.tolist(), y is None)))
    y.mark = y
    z = y.sum()
    y = None
    gc.collect()
    z.backward()
    assert seen == [([1.0, 1.0], True)] and x.grad.tolist() == [2.0, 2.0]


# --- Hooks


def test_hooks(m):
    x = m.ones(2, requires_grad=True)
    seen = []
    first = x.register_hook(lambda grad: grad * 2)
    second = x.register_hook(lambda grad: seen.append(grad.tolist()))
    (x * 3).sum().backward()
    assert seen == [[6.0, 6.0]] and x.grad.tolist() == [6.0, 6.0]
    first.remove()
    first.remove()
    x.grad = None
    (x * 3).sum().backward()
    assert seen[1] == [3.0, 3.0] and x.grad.tolist() == [3.0, 3.0]
    with second:
        pass
    (x * 3).sum().backward()
    assert len(seen) == 2


def test_hooks_of_results(m):
    x = m.ones(2, requires_grad=True)
    y = x * 2
    seen = []
    y.register_hook(lambda grad: seen.append(("before", grad.tolist())))
    y.mul_(3)
    y.register_hook(lambda grad: seen.append(("after", grad.tolist())))
    y.sum().backward()
    assert seen == [("after", [1.0, 1.0]), ("before", [3.0, 3.0])]


def test_a_hook_can_use_everything(m):
    """A hook runs while no lock is held, so it can compute, start another pass and wait for a thread."""
    x = m.ones(2, requires_grad=True)
    results = []

    def hook(grad):
        inner = m.ones(2, requires_grad=True)
        with m.enable_grad():
            (inner * grad).sum().backward()
        thread = threading.Thread(target=lambda: results.append((x.detach() + inner.grad).tolist()))
        thread.start()
        thread.join()
        return grad + inner.grad

    x.register_hook(hook)
    (x * 3).sum().backward()
    assert results == [[4.0, 4.0]] and x.grad.tolist() == [6.0, 6.0]


class Mistake(Exception):
    pass


def test_an_exception_in_a_hook_comes_out(m):
    x = m.ones(2, requires_grad=True)

    def hook(grad):
        raise Mistake("in the hook")

    handle = x.register_hook(hook)
    with pytest.raises(Mistake, match="in the hook") as info:
        (x * 2).sum().backward()
    assert info.traceback[-1].name == "hook"
    handle.remove()
    (x * 2).sum().backward()
    assert x.grad.tolist() == [2.0, 2.0]


@pytest.mark.parametrize("result", [5, "text"])
def test_a_hook_returns_a_tensor_or_nothing(result):
    def run(m):
        x = m.ones(2, requires_grad=True)
        x.register_hook(lambda grad: result)
        (x * 2).sum().backward()

    same(run)
    same(lambda m: m.ones(2, requires_grad=True).register_hook(5) and None)


def test_retain_grad(m):
    x = m.ones(2, requires_grad=True)
    y = x * 2
    y.retain_grad()
    assert y.retains_grad
    y.sum().backward()
    assert y.grad.tolist() == [1.0, 1.0] and y.grad is y.grad


@pytest.mark.parametrize("module", [torch, torch2rust])
def test_a_missing_gradient_warns(module):
    y = module.ones(2, requires_grad=True) * 2
    with pytest.warns(UserWarning, match="not a leaf"):
        assert y.grad is None


# --- Contexts


def test_contexts(m):
    x = m.ones(1, requires_grad=True)
    with m.no_grad():
        assert not m.is_grad_enabled() and not (x * 2).requires_grad
        with m.enable_grad():
            assert (x * 2).requires_grad
        with m.set_grad_enabled(True):
            assert m.is_grad_enabled()
        assert not m.is_grad_enabled()
    assert m.is_grad_enabled()
    with m.inference_mode():
        y = x * 2
        assert m.is_inference_mode_enabled() and not y.requires_grad
        with m.inference_mode(False):
            assert not m.is_inference_mode_enabled()
    with pytest.raises(RuntimeError):
        y.add_(1)
    with pytest.raises(KeyError):
        with m.no_grad():
            raise KeyError
    assert m.is_grad_enabled()
    m.set_grad_enabled(False)
    assert not m.is_grad_enabled()
    m.set_grad_enabled(True)


def test_decorators(m):
    @m.no_grad()
    def with_parentheses(a, *, b=1):
        """What it says."""
        return m.is_grad_enabled(), a, b

    @m.no_grad
    def without():
        return m.is_grad_enabled()

    @m.inference_mode()
    def inference():
        return m.is_inference_mode_enabled()

    @m.set_grad_enabled(False)
    def off():
        return m.is_grad_enabled()

    @m.no_grad()
    def steps():
        for _ in range(2):
            got = yield m.is_grad_enabled()
        return got

    class Model:
        @m.no_grad()
        def method(self, value):
            return self, value, m.is_grad_enabled()

    assert with_parentheses(2, b=3) == (False, 2, 3) and with_parentheses.__name__ == "with_parentheses"
    assert with_parentheses.__doc__ == "What it says." and with_parentheses.__wrapped__
    assert without() is False and inference() is True and off() is False and m.is_grad_enabled()
    seen = []
    for value in steps():
        seen.append((value, m.is_grad_enabled()))
    assert seen == [(False, True), (False, True)]
    model = Model()
    assert model.method(5) == (model, 5, False) and Model.method(model, 5)[0] is model


def test_contexts_belong_to_a_thread(m):
    seen = []
    with m.no_grad():
        thread = threading.Thread(target=lambda: seen.append(m.is_grad_enabled()))
        thread.start()
        thread.join()
    assert seen == [True]


# --- Parameters


def test_parameter(m):
    x = m.ones(2)
    p = m.nn.Parameter(x)
    assert p.requires_grad and p.is_leaf and isinstance(p, m.Tensor) and p.data_ptr() == x.data_ptr()
    assert not m.nn.Parameter(x, requires_grad=False).requires_grad
    assert m.nn.Parameter().shape == (0,)
    assert repr(p) == "Parameter containing:\ntensor([1., 1.], requires_grad=True)"
    assert type(p * 2) is m.Tensor and type(p.data) is m.Tensor and type(p.detach()) is m.Tensor
    assert not isinstance(x, m.nn.Parameter)
    with pytest.raises(RuntimeError):
        m.nn.Parameter(m.ones(2, dtype=m.int64))


@pytest.mark.parametrize("cls", [object, int, None])
def test_parameter_rejects_non_tensor_classes(m, cls):
    with pytest.raises(TypeError):
        m.nn.Parameter.__new__(cls, m.ones(2))
    with pytest.raises(TypeError):
        m.ones(2).as_subclass(cls)
    with pytest.raises(TypeError):
        m.Tensor._make_subclass(cls, m.ones(2))


def test_parameter_tensor_subclasses(m):
    class Learned(m.nn.Parameter):
        pass

    x = m.ones(2)
    for cls in (m.Tensor, m.nn.Parameter, Learned):
        p = m.nn.Parameter.__new__(cls, x)
        assert type(p) is cls and p.is_leaf and p.requires_grad
        assert p.data_ptr() == x.data_ptr()
        p.sum().backward()
        assert p.grad.tolist() == x.tolist()


def test_a_subclass_with_its_own_functions(m):
    calls = []

    class Logged(m.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            calls.append(func.__name__)
            return super().__torch_function__(func, types, args, kwargs or {})

    x = m.ones(2).as_subclass(Logged)
    y = m.add(x, 1)
    assert calls == ["add"] and type(y) is Logged and y.tolist() == [2.0, 2.0]
    calls.clear()
    assert type(x.relu()) is Logged and type(m.stack([x, x])) is Logged and calls == ["relu", "stack"]
    assert type(x[0]) is Logged and type(x + m.ones(2)) is Logged and type(m.ones(2) + x) is Logged

    class Plain(m.Tensor):
        pass

    z = Plain([1.0, 2.0])
    assert type(z) is Plain and type(z * 2) is Plain and type(m.max(z, 0).values) is Plain
    assert repr(z) == "Plain([1., 2.])"


def test_an_object_that_takes_the_place_of_a_tensor(m):
    class Stand:
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            return func.__name__, len(args), kwargs

    assert m.add(Stand(), m.ones(1)) == ("add", 2, None)
    assert m.sum(Stand(), dim=0) == ("sum", 1, {"dim": 0})
