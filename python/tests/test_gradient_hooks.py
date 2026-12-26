# SPDX-License-Identifier: BSD-3-Clause
import pytest
import torch
import torch2rust


def saved(lib):
    events = []
    graph = lib.autograd.graph
    x = lib.tensor([1., 2.], requires_grad=True)

    def pack(x):
        events.append("pack")
        return x.detach().clone()

    def unpack(t):
        events.append("unpack")
        with lib.enable_grad():
            a = lib.tensor([2.], requires_grad=True)
            (a * 3).sum().backward()
        return t

    with graph.saved_tensors_hooks(pack, unpack):
        y = x.exp().sum()
    y.backward()
    with graph.disable_saved_tensors_hooks("disabled"), pytest.raises(RuntimeError, match="disabled"):
        with graph.saved_tensors_hooks(pack, unpack):
            pass
    return events, x.grad.tolist()


def test_saved():
    assert saved(torch2rust) == saved(torch)


def hooks(lib):
    x = lib.tensor([2.0], requires_grad=True)
    events = []
    y = x * x
    node = y.grad_fn
    node.metadata["abc"] = 4
    assert y.grad_fn.metadata["abc"] == 4
    edge = lib.autograd.graph.get_gradient_edge(y)
    assert edge.node is node and edge.output_nr == 0
    node.register_prehook(lambda grads: events.append("pre") or (grads[0] * 2,))
    node.register_hook(lambda gi, go: events.append("post") or tuple(g * 3 for g in gi))
    handle = x.register_post_accumulate_grad_hook(lambda t: events.append(t.grad.item()))
    y.sum().backward()
    handle.remove()
    return events


def test_hooks():
    assert hooks(torch2rust) == hooks(torch)


def global_hooks(lib):
    events = []
    mod = lib.nn.modules.module
    import importlib
    opt = importlib.import_module(lib.__name__ + ".optim.optimizer")
    layer = lib.nn.Linear(2, 1)
    optimizer = lib.optim.SGD(layer.parameters(), lr=0.1)
    def event(name):
        return lambda *args: events.append(name)
    with (mod.register_module_forward_pre_hook(event("before")),
          layer.register_forward_pre_hook(event("local before")),
          mod.register_module_forward_hook(event("after"), with_kwargs=True),
          layer.register_forward_hook(event("local after")),
          mod.register_module_full_backward_pre_hook(event("backwards")),
          mod.register_module_full_backward_hook(event("after backwards")),
          opt.register_optimizer_step_pre_hook(event("global pre")),
          opt.register_optimizer_step_post_hook(event("global post")),
          optimizer.register_step_pre_hook(event("pre")),
          optimizer.register_step_post_hook(event("post"))):
        layer(lib.tensor([[1., 2.]], requires_grad=True)).sum().backward()
        optimizer.step()
    return events


def test_global_hooks():
    assert global_hooks(torch2rust) == global_hooks(torch)


@pytest.mark.parametrize("mode", ["any", "all"])
def test_multi(mode):
    def run(lib):
        x, y, unused = (lib.tensor([v], requires_grad=True) for v in [1., 2., 3.])
        events = []
        def receive(grads):
            if mode == "any":
                events.append(grads.item())
            else:
                events.append([None if g is None else g.item() for g in grads])
        handle = lib.autograd.graph.register_multi_grad_hook((x, y, unused), receive, mode=mode)
        (x * y).sum().backward()
        (x + 3).sum().backward()
        handle.remove()
        (x + y).sum().backward()
        return events
    assert run(torch2rust) == run(torch)


def test_handler_removal():
    def run(lib):
        calls = []
        layer = lib.nn.ReLU()
        def first(*args):
            calls.append("first")
            last.remove()
        layer.register_forward_hook(first)
        last = layer.register_forward_hook(lambda *args: calls.append("last"))
        layer(lib.tensor([1.]))
        layer(lib.tensor([1.]))
        return calls
    assert run(torch2rust) == run(torch)


def test_mutation():
    def run(lib):
        x = lib.tensor([1., 2.], requires_grad=True)
        with lib.autograd.graph.allow_mutation_on_saved_tensors():
            z = x.clone()
            y = z.square().sum()
            z.add_(2)
            y.backward()
        return x.grad.tolist()
    assert run(torch2rust) == run(torch)


@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_grad_through_edge(lib):
    x = lib.tensor([2.0], requires_grad=True)
    y = x * x
    edge = lib.autograd.graph.get_gradient_edge(y)
    z = y * y
    actual, = lib.autograd.grad(z.sum(), edge)
    assert actual.tolist() == (2 * y).tolist()


def test_legacy_module_hook():
    def run(lib):
        layer = lib.nn.ReLU()
        observed = []
        def hook(module, inputs, outputs):
            observed.append((inputs[0].tolist(), outputs[0].tolist()))
        with layer.register_backward_hook(hook):
            x = lib.tensor([-1., 2.], requires_grad=True)
            layer(x).sum().backward()
        return observed
    assert run(torch2rust) == run(torch)
