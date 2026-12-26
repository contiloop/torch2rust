# SPDX-License-Identifier: BSD-3-Clause
import gc
import weakref

import pytest
import torch
import torch2rust


def square(lib):
    class Square(lib.autograd.Function):
        @staticmethod
        def forward(ctx, x, scale):
            ctx.scale = scale
            ctx.save_for_backward(x)
            ctx.save_for_forward(x)
            assert ctx.needs_input_grad == (x.requires_grad, False)
            return x * x * scale

        @staticmethod
        def backward(ctx, grad):
            x, = ctx.saved_tensors
            return grad * x * (2 * ctx.scale), None

        @staticmethod
        def jvp(ctx, tangent, _):
            x, = ctx.saved_tensors
            return tangent * x * (2 * ctx.scale)
    return Square


def exercise(lib):
    f = square(lib)
    x = lib.tensor([1., 3.], requires_grad=True)
    y = f.apply(x, 3)
    dx, = lib.autograd.grad(y.sum(), x, create_graph=True)
    ddx, = lib.autograd.grad(dx.sum(), x)
    fw = lib.autograd.forward_ad
    with fw.dual_level():
        dual = fw.make_dual(x, x.detach())
        tangent = fw.unpack_dual(f.apply(dual, 3)).tangent
    with lib.no_grad():
        assert not f.apply(x, 3).requires_grad
    return y.tolist(), dx.tolist(), ddx.tolist(), tangent.tolist()


def test_custom_function():
    assert exercise(torch2rust) == exercise(torch)


@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_saved_variable_version(lib):
    x = lib.tensor([1.], requires_grad=True)
    y = square(lib).apply(x, 2)
    with lib.no_grad():
        x.add_(1)
    with pytest.raises(RuntimeError, match="modified"):
        y.sum().backward()


@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_setup_context(lib):
    seen = []
    class Identity(lib.autograd.Function):
        @staticmethod
        def forward(x):
            return x, x.clone()

        @staticmethod
        def setup_context(ctx, inputs, output):
            ctx.mark_non_differentiable(output[1])
            ctx.set_materialize_grads(False)
            seen.append(weakref.ref(ctx))

        @staticmethod
        def backward(ctx, grad, other):
            assert other is None
            return grad

    x = lib.tensor([1.0], requires_grad=True)
    y, z = Identity.apply(x)
    assert not z.requires_grad and y is not x
    y.sum().backward()
    del y, z
    gc.collect()
    assert seen[0]() is None


@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_context_cycle(lib):
    seen = []

    class Cycle(lib.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.output = x.clone()
            seen.append(weakref.ref(ctx))
            return ctx.output

        @staticmethod
        def backward(ctx, g):
            return g

    output = Cycle.apply(lib.tensor([1.], requires_grad=True))
    del output
    gc.collect()
    assert seen[0]() is None


@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_dirty_and_exceptions(lib):
    class Dirty(lib.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            ctx.mark_dirty(x)
            return x.add_(1)

        @staticmethod
        def backward(ctx, grad):
            raise ArithmeticError("backward failed")

    x = lib.tensor([1.], requires_grad=True)
    with pytest.raises(RuntimeError):
        Dirty.apply(x)
    out = Dirty.apply(x.clone())
    with pytest.raises(ArithmeticError, match="backward failed"):
        out.sum().backward()


class CustomWorkerDataset:
    def __len__(self):
        return 3

    def __getitem__(self, index):
        return square(torch2rust).apply(torch2rust.tensor([float(index)]), 2)


def test_custom_worker():
    from concurrent.futures import ThreadPoolExecutor
    import pickle

    lib = torch2rust
    loader = lib.utils.data.DataLoader(CustomWorkerDataset(), batch_size=3, num_workers=1)
    expected = square(torch).apply(torch.arange(3, dtype=torch.float32), 2).tolist()
    assert next(iter(loader)).flatten().tolist() == expected
    assert pickle.loads(pickle.dumps(lib.autograd.Function)) is lib.autograd.Function

    def compute(index):
        x = lib.tensor([float(index)], requires_grad=True)
        f = square(lib)
        return lib.autograd.grad(f.apply(f.apply(x, 1), 1).sum(), x)[0].item()

    with ThreadPoolExecutor(max_workers=4) as pool:
        actual = list(pool.map(compute, range(12)))
    x = torch.arange(12, dtype=torch.float32, requires_grad=True)
    assert actual == torch.autograd.grad(x.pow(4).sum(), x)[0].tolist()


@pytest.mark.parametrize("lib", [torch, torch2rust])
def test_wrong_arity_and_no_tensors(lib):
    class Wrong(lib.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x * 2

        @staticmethod
        def backward(ctx, grad):
            return grad, grad

    assert Wrong.apply(3) == 6
    with pytest.raises(RuntimeError, match="number of gradients"):
        Wrong.apply(lib.tensor([1.], requires_grad=True)).sum().backward()
